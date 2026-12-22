// =============================================================================
// tests/integration/spatial_index_lifecycle_test.cpp
// =============================================================================
//
// End-to-end Stage 2A integration tests for RockSQL persistent native STR-Tree
// spatial indexes (`USING gist`):
//   1. DDL (`USING gist`, `USING gist ... WITH (node_capacity = 8)`,
//      rejection of removed `USING rtree` with `0A000`,
//      `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED`), explicit-txn
//      `25001` guard, `pg_am` (OID `783`), `pg_get_indexdef`,
//      `pg_class.reloptions`, `pg_catalog.rocksql_spatial_indexes` (19 cols),
//      and `pg_catalog.rocksql_memory_pools` (`"spatial_index"` tier).
//   2. Online backfill & concurrent DML with mixed points, `EMPTY`, `NULL`, and
//      >16 KB `TOAST`ed 1,050-vertex polygons (`cf_blob` externalization),
//      verifying `SpatialIndex::SnapshotForSearch(read_ts)` (`item_count`,
//      `empty_count`, `uniform_srid`, `extent_bbox`, `QueryBBox`,
//      `StrTreeKnnCursor`) matches RocksDB ground truth while `index_bytes`
//      remains ~60-150 B/row (zero WKB bloat).
//   3. MVCC background compaction preserving open `REPEATABLE READ` snapshots
//      versus explicit `VACUUM` (`FlushAll()`) exact RocksDB rebuild restoring
//      `uniform_srid = 4326` and `has_empty_rows = false` after deleting
//      outlier `SRID=3857` / `POINT EMPTY` rows.
//   4. Tight `spatial_index_memory_budget_bytes` LRU eviction (`EVICTED` in
//      `rocksql_spatial_indexes`), single-flight concurrent cold reload
//      (`EnsureResident`), `53200` budget enforcement, and `spatial.*` GUCs.
//   5. DDL rotations (`ALTER TABLE ADD/DROP COLUMN`, `TRUNCATE TABLE`,
//      `DROP INDEX` rollback/commit, `DROP TABLE`) and `DeferredDropQueue`
//      physical `si_<artifact_id>` directory reclamation on `VACUUM`.
//   6. Zero-WAL restart (clean `applied_ts` preservation + unflushed tail delta
//      replay) and simulated crash recovery (stray `.tmp`, orphan `si_99999`,
//      bit-flipped and truncated `tree_<gen>.rtree` checksum rebuild).
// =============================================================================

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "spatial_index/spatial_index.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Builds a closed valid 2D ring with `num_segments + 1` vertices whose trig
// mantissas resist ZSTD/LZ4 compression so `RSG1` (>16 KB at 1,050 segments)
// is guaranteed to externalize into `cf_blob` via TOAST.
std::string MakeLargePolygonEwkt(size_t num_segments, double cx, double cy,
                                 double radius_base = 10.0,
                                 int32_t srid = 4326) {
  constexpr double kTwoPi = 6.28318530717958647692;
  std::string out = fmt::format("SRID={};POLYGON((", srid);
  double first_x = 0.0;
  double first_y = 0.0;
  for (size_t i = 0; i < num_segments; ++i) {
    const double angle =
        (kTwoPi * static_cast<double>(i)) / static_cast<double>(num_segments);
    const double r = radius_base + 0.5 * std::sin(7.0 * angle) +
                     0.001 * static_cast<double>(i % 13);
    const double x = cx + r * std::cos(angle);
    const double y = cy + r * std::sin(angle);
    if (i == 0) {
      first_x = x;
      first_y = y;
    } else {
      out += ", ";
    }
    out += fmt::format("{:.9f} {:.9f}", x, y);
  }
  out += fmt::format(", {:.9f} {:.9f}))", first_x, first_y);
  return out;
}

const IndexCatalogEntry* FindSpatialIndexMeta(const TableCatalogEntry& tbl,
                                              std::string_view idx_name) {
  for (const IndexCatalogEntry& idx : tbl.indexes) {
    if (idx.index_name == idx_name && idx.IsGist()) {
      return &idx;
    }
  }
  return nullptr;
}

struct GroundTruthSpatialState {
  std::map<std::string, std::pair<int32_t, BBox2D>> entries;
  uint64_t empty_count = 0;
  int32_t uniform_srid = 0;
  BBox2D extent_bbox = EmptySpatialBBox();
};

GroundTruthSpatialState CollectRocksGroundTruth(
    Database* db, const TableCatalogEntry& table,
    const IndexCatalogEntry& index_entry, uint64_t read_ts) {
  GroundTruthSpatialState gt;
  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  const uint32_t sid = table.effective_storage_id_for_read_ts(read_ts);
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  std::vector<LogicalType> full_schema;
  full_schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }

  auto iter = db->storage_access()->NewStorageIterator(
      prefix, read_ts, prefix, prefix_end, kOlapScanReadOptions);
  EXPECT_NE(iter, nullptr);
  if (iter == nullptr) {
    return gt;
  }

  const uint64_t toast_ts =
      std::max(read_ts, db->storage_access()->FullHistoryTsLow());
  SnapshotToastResolver toast_resolver(db->storage_access(), toast_ts,
                                       kOlapScanReadOptions);
  const uint32_t proj[1] = {col_idx};

  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    const std::string_view logical_key = iter->Key();
    EXPECT_GE(logical_key.size(), prefix.size());
    if (logical_key.size() < prefix.size()) {
      continue;
    }

    auto row_res = DecodeTableRow(table, iter->Value(), full_schema, proj,
                                  &toast_resolver);
    EXPECT_TRUE(row_res.ok())
        << (row_res.ok() ? "" : row_res.status().message());
    if (!row_res.ok()) {
      continue;
    }

    const Value& cell = row_res.value()[0];
    if (cell.IsNull()) {
      continue;
    }
    auto hdr_res = geometry_codec::ReadHeader(cell.GetGeometryBytes());
    EXPECT_TRUE(hdr_res.ok())
        << (hdr_res.ok() ? "" : hdr_res.status().message());
    if (!hdr_res.ok()) {
      continue;
    }

    const GeometryHeader& hdr = hdr_res.value();
    gt.uniform_srid = CombineSridSummary(gt.uniform_srid, hdr.srid);
    if (hdr.is_empty()) {
      ++gt.empty_count;
      continue;
    }

    gt.extent_bbox = UnionBBox(gt.extent_bbox, hdr.bbox);
    gt.entries.emplace(std::string(logical_key.substr(prefix.size())),
                       std::make_pair(hdr.srid, hdr.bbox));
  }
  EXPECT_TRUE(iter->status().ok())
      << (iter->status().ok() ? "" : iter->status().message());
  return gt;
}

std::map<std::string, BBox2D> AssembleSnapshotEntries(
    const SpatialSearchSnapshot& snap) {
  std::map<std::string, BBox2D> merged;
  for (const StrTreeItem& item : snap.segment->tree().items()) {
    const std::string_view pk = snap.segment->GetPk(item.payload_id);
    if (!snap.superseded_pks.contains(pk)) {
      merged.emplace(std::string(pk), item.bbox);
    }
  }
  for (const SpatialDeltaLiveEntry& d : snap.delta_entries) {
    merged.emplace(d.logical_pk, d.bbox);
  }
  return merged;
}

std::set<std::string> CollectSnapshotBBoxHits(const SpatialSearchSnapshot& snap,
                                              const BBox2D& qbox) {
  std::set<std::string> hits;
  snap.segment->tree().QueryBBox(qbox, [&](uint64_t payload_id) {
    const std::string_view pk = snap.segment->GetPk(payload_id);
    if (!snap.superseded_pks.contains(pk)) {
      hits.emplace(pk);
    }
  });
  for (const SpatialDeltaLiveEntry& d : snap.delta_entries) {
    if (BBoxOverlaps(d.bbox, qbox)) {
      hits.insert(d.logical_pk);
    }
  }
  return hits;
}

std::vector<std::pair<double, std::string>> CollectSnapshotKnnOrder(
    const SpatialSearchSnapshot& snap, const BBox2D& query_bbox) {
  std::vector<std::pair<double, std::string>> delta_sorted;
  delta_sorted.reserve(snap.delta_entries.size());
  for (const SpatialDeltaLiveEntry& d : snap.delta_entries) {
    delta_sorted.emplace_back(BBoxMinDistSq(query_bbox, d.bbox), d.logical_pk);
  }
  std::sort(delta_sorted.begin(), delta_sorted.end());

  StrTreeKnnCursor cursor(&snap.segment->tree(), query_bbox);
  std::optional<std::pair<double, std::string>> next_seg;
  double prev_cursor_dist = -1.0;

  auto advance_seg = [&]() {
    next_seg.reset();
    uint64_t pid = 0;
    double dist_sq = 0.0;
    while (cursor.Next(&pid, &dist_sq)) {
      EXPECT_GE(dist_sq + 1e-12, prev_cursor_dist);
      prev_cursor_dist = dist_sq;
      const std::string_view pk = snap.segment->GetPk(pid);
      if (!snap.superseded_pks.contains(pk)) {
        next_seg.emplace(dist_sq, std::string(pk));
        break;
      }
    }
  };
  advance_seg();

  std::vector<std::pair<double, std::string>> out;
  out.reserve(snap.segment->item_count() + delta_sorted.size());
  size_t di = 0;
  while (next_seg.has_value() || di < delta_sorted.size()) {
    if (next_seg.has_value() && (di >= delta_sorted.size() ||
                                 next_seg->first <= delta_sorted[di].first)) {
      out.push_back(std::move(*next_seg));
      advance_seg();
    } else {
      out.push_back(delta_sorted[di++]);
    }
  }
  return out;
}

void VerifyKnnOrderMatchesGroundTruth(
    const std::vector<std::pair<double, std::string>>& actual,
    const GroundTruthSpatialState& gt, const BBox2D& knn_qbox) {
  std::vector<std::pair<double, std::string>> expected;
  expected.reserve(gt.entries.size());
  for (const auto& [pk, srid_and_bbox] : gt.entries) {
    expected.emplace_back(BBoxMinDistSq(knn_qbox, srid_and_bbox.second), pk);
  }
  std::sort(expected.begin(), expected.end());

  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size();) {
    if (i > 0) {
      EXPECT_LE(actual[i - 1].first, actual[i].first + 1e-12);
    }
    const double d = expected[i].first;
    size_t j = i;
    std::set<std::string> actual_ties;
    std::set<std::string> expected_ties;
    while (j < expected.size() && std::abs(expected[j].first - d) <= 1e-12) {
      EXPECT_NEAR(actual[j].first, d, 1e-12);
      actual_ties.insert(actual[j].second);
      expected_ties.insert(expected[j].second);
      ++j;
    }
    EXPECT_EQ(actual_ties, expected_ties)
        << "KNN tie group mismatch at d=" << d;
    i = j;
  }
}

void VerifySnapshotParity(Database* db, SpatialIndex* sidx,
                          const TableCatalogEntry& table,
                          const IndexCatalogEntry& index_entry,
                          uint64_t read_ts, const BBox2D& qbox,
                          const BBox2D& knn_qbox,
                          bool expect_exact_segment_summary) {
  ASSERT_NE(sidx, nullptr);
  SpatialSearchSnapshot snap;
  ASSERT_TRUE(sidx->SnapshotForSearch(read_ts, &snap));
  ASSERT_NE(snap.segment, nullptr);

  const GroundTruthSpatialState gt =
      CollectRocksGroundTruth(db, table, index_entry, read_ts);
  const std::map<std::string, BBox2D> snap_entries =
      AssembleSnapshotEntries(snap);

  ASSERT_EQ(snap_entries.size(), gt.entries.size());
  for (const auto& [pk, srid_and_bbox] : gt.entries) {
    const auto it = snap_entries.find(pk);
    ASSERT_NE(it, snap_entries.end()) << "Missing pk in SpatialIndex snapshot";
    EXPECT_TRUE(BBoxEquals(it->second, srid_and_bbox.second));
  }

  EXPECT_EQ(snap.has_empty_rows, gt.empty_count > 0);
  if (expect_exact_segment_summary) {
    EXPECT_EQ(snap.segment->item_count(), gt.entries.size());
    EXPECT_EQ(snap.segment->empty_count(), gt.empty_count);
    EXPECT_EQ(snap.segment->uniform_srid(), gt.uniform_srid);
    EXPECT_EQ(snap.snapshot_uniform_srid, gt.uniform_srid);
    EXPECT_TRUE(BBoxEquals(snap.segment->extent_bbox(), gt.extent_bbox));
    EXPECT_TRUE(BBoxEquals(snap.snapshot_extent_bbox, gt.extent_bbox));
  } else {
    // Delta overlay preserves conservative extent containment and SRID summary.
    EXPECT_TRUE(snap.snapshot_uniform_srid == gt.uniform_srid ||
                snap.snapshot_uniform_srid == -1);
    if (!gt.entries.empty()) {
      EXPECT_TRUE(BBoxContains(snap.snapshot_extent_bbox, gt.extent_bbox));
    }
  }

  std::set<std::string> expected_hits;
  for (const auto& [pk, srid_and_bbox] : gt.entries) {
    if (BBoxOverlaps(srid_and_bbox.second, qbox)) {
      expected_hits.insert(pk);
    }
  }
  EXPECT_EQ(CollectSnapshotBBoxHits(snap, qbox), expected_hits);

  const auto actual_knn = CollectSnapshotKnnOrder(snap, knn_qbox);
  VerifyKnnOrderMatchesGroundTruth(actual_knn, gt, knn_qbox);
}

void FlipFileBit(const fs::path& path, size_t byte_offset,
                 uint8_t mask = 0x01u) {
  std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
  ASSERT_TRUE(f.is_open()) << path;
  f.seekg(static_cast<std::streamoff>(byte_offset));
  char b = 0;
  f.read(&b, 1);
  ASSERT_TRUE(f.good());
  b = static_cast<char>(static_cast<uint8_t>(b) ^ mask);
  f.seekp(static_cast<std::streamoff>(byte_offset));
  f.write(&b, 1);
  ASSERT_TRUE(f.good());
}

class SpatialIndexLifecycleTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ =
        fs::temp_directory_path() /
        fmt::format("rocksql_spatial_lifecycle_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
    backup_dir_ = root_dir_ / "backup";
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
  }

  void OpenDb(uint64_t spatial_budget_bytes = 0, bool sync_wal = false) {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = sync_wal;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.spatial_index_memory_budget_bytes = spatial_budget_bytes;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ScalarText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    EXPECT_EQ(qr.rows.size(), 1u) << sql;
    EXPECT_GE(qr.rows[0].size(), 1u) << sql;
    if (qr.rows.empty() || qr.rows[0].empty() || qr.rows[0][0].IsNull()) {
      return {};
    }
    return qr.rows[0][0].ToPgText(sess.effective_timezone().get());
  }

  std::set<std::string> ListLiveBlobKeysForTable(std::string_view table_name) {
    auto tbl_res = db_->catalog()->GetTable("public", table_name);
    EXPECT_TRUE(tbl_res.ok());
    if (!tbl_res.ok()) {
      return {};
    }
    const std::string prefix = KeyCodec::EncodeBlobTablePrefix(
        tbl_res.value()->effective_storage_id());
    const std::string upper = KeyCodec::PrefixUpperBound(prefix);
    const uint64_t read_ts = db_->txn_manager()->CurrentTimestamp();

    std::set<std::string> keys;
    auto it = db_->storage_access()->NewStorageIterator(
        prefix, read_ts, prefix, upper, kOlapScanReadOptions);
    EXPECT_NE(it, nullptr);
    if (it != nullptr) {
      for (it->SeekToFirst(); it->Valid(); it->Next()) {
        keys.emplace(it->Key());
      }
      EXPECT_TRUE(it->status().ok());
    }
    return keys;
  }

  fs::path root_dir_;
  fs::path db_dir_;
  fs::path backup_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. DDL, USING gist, GENERATED STORED, 25001/0A000 Guards & pg_catalog
// =============================================================================

TEST_F(SpatialIndexLifecycleTest,
       DdlGistRtreeGeneratedStoredTxnGuardAndCatalogViews) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE places ("
         "  id INT PRIMARY KEY,"
         "  name TEXT NOT NULL,"
         "  geom GEOMETRY(Geometry, 4326)"
         ")");
  ExecOk(*sess,
         "INSERT INTO places VALUES "
         "(1, 'a', 'SRID=4326;POINT(10 20)'),"
         "(2, 'b', 'SRID=4326;POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))'),"
         "(3, 'empty', 'SRID=4326;POINT EMPTY'),"
         "(4, 'null_pt', NULL)");

  // Online-only guard: explicit transaction block MUST reject `USING gist`
  // with SQLSTATE `25001`.
  ExecOk(*sess, "BEGIN");
  EXPECT_EQ(
      ExecErr(*sess, "CREATE INDEX idx_bad_txn ON places USING gist (geom)")
          .sql_state(),
      SqlState::ACTIVE_SQL_TRANSACTION);
  ExecOk(*sess, "ROLLBACK");

  // Removed legacy SQL alias `USING rtree` MUST fail with SQLSTATE `0A000`.
  EXPECT_EQ(
      ExecErr(*sess, "CREATE INDEX idx_bad_rtree ON places USING rtree (geom)")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);

  // Validation guards: UNIQUE rejected, non-GEOMETRY rejected, invalid
  // `node_capacity` rejected (`22023`), unknown opclass rejected, expression key
  // rejected.
  EXPECT_EQ(
      ExecErr(*sess, "CREATE UNIQUE INDEX idx_u ON places USING gist (geom)")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      ExecErr(*sess, "CREATE INDEX idx_bad_col ON places USING gist (name)")
          .sql_state(),
      SqlState::DATATYPE_MISMATCH);
  EXPECT_EQ(ExecErr(*sess,
                    "CREATE INDEX idx_bad_cap ON places USING gist (geom) "
                    "WITH (node_capacity = 2)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      ExecErr(*sess,
              "CREATE INDEX idx_bad_op ON places USING gist (geom bad_ops)")
          .sql_state(),
      SqlState::UNDEFINED_OBJECT);
  EXPECT_EQ(ExecErr(*sess,
                    "CREATE INDEX idx_bad_expr ON places USING gist "
                    "(ST_Envelope(geom))")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Create default `USING gist (geom)` and custom `USING gist ... WITH
  // (node_capacity = 8)`.
  ExecOk(*sess, "CREATE INDEX idx_places_gist ON places USING gist (geom)");
  ExecOk(*sess,
         "CREATE INDEX idx_places_rtree ON places USING gist "
         "(geom gist_geometry_ops_2d) WITH (node_capacity = 8)");

  // `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` + `USING gist`.
  ExecOk(*sess,
         "CREATE TABLE sensors ("
         "  id INT PRIMARY KEY,"
         "  lon FLOAT8,"
         "  lat FLOAT8,"
         "  g_gen GEOMETRY(Point, 4326) GENERATED ALWAYS AS "
         "    (ST_Point(lon, lat, 4326)) STORED"
         ")");
  ExecOk(*sess,
         "INSERT INTO sensors (id, lon, lat) VALUES "
         "(1, 116.4, 39.9), (2, -73.98, 40.75), (3, NULL, 10.0)");
  ExecOk(*sess, "CREATE INDEX idx_sensors_gen ON sensors USING gist (g_gen)");

  // Live updates to `lon`/`lat` propagate computed `g_gen` points to the
  // spatial index.
  ExecOk(*sess, "INSERT INTO sensors (id, lon, lat) VALUES (4, 2.35, 48.86)");
  ExecOk(*sess, "UPDATE sensors SET lon = 139.69, lat = 35.69 WHERE id = 1");
  ASSERT_TRUE(db_->spatial_index_manager()->SyncAllNow().ok());

  auto sensors_tbl = db_->catalog()->GetTable("public", "sensors").value();
  const IndexCatalogEntry* gen_meta =
      FindSpatialIndexMeta(*sensors_tbl, "idx_sensors_gen");
  ASSERT_NE(gen_meta, nullptr);
  auto gen_sidx = db_->spatial_index_manager()->GetIndex(gen_meta->index_id);
  ASSERT_NE(gen_sidx, nullptr);
  VerifySnapshotParity(db_.get(), gen_sidx.get(), *sensors_tbl, *gen_meta,
                       db_->txn_manager()->CurrentTimestamp(),
                       BBox2D{0.0, 30.0, 150.0, 50.0},
                       BBox2D{140.0, 35.5, 140.0, 35.5},
                       /*expect_exact_segment_summary=*/false);

  // Verify `pg_catalog.pg_am` (`oid = 783`, `amname = 'gist'`).
  QueryResult am_qr = ExecOk(
      *sess,
      "SELECT oid, amname, amtype FROM pg_catalog.pg_am WHERE amname = 'gist'");
  ASSERT_EQ(am_qr.rows.size(), 1u);
  EXPECT_EQ(am_qr.rows[0][0].GetInt8(), 783);
  EXPECT_EQ(am_qr.rows[0][1].GetText(), "gist");
  EXPECT_EQ(am_qr.rows[0][2].GetText(), "i");

  // Verify `pg_get_indexdef` and `pg_class.reloptions`.
  QueryResult def_qr = ExecOk(
      *sess,
      "SELECT c.relname, c.relam, pg_get_indexdef(c.oid), c.reloptions::text "
      "FROM pg_catalog.pg_class c "
      "WHERE c.relname IN ('idx_places_gist', 'idx_places_rtree', "
      "                    'idx_sensors_gen') "
      "ORDER BY c.relname");
  ASSERT_EQ(def_qr.rows.size(), 3u);

  EXPECT_EQ(def_qr.rows[0][0].GetText(), "idx_places_gist");
  EXPECT_EQ(def_qr.rows[0][1].GetInt8(), 783);
  EXPECT_EQ(def_qr.rows[0][2].GetText(),
            "CREATE INDEX idx_places_gist ON public.places USING gist (geom)");
  EXPECT_EQ(def_qr.rows[0][3].GetText(), "{node_capacity=16}");

  EXPECT_EQ(def_qr.rows[1][0].GetText(), "idx_places_rtree");
  EXPECT_EQ(def_qr.rows[1][1].GetInt8(), 783);
  EXPECT_EQ(def_qr.rows[1][2].GetText(),
            "CREATE INDEX idx_places_rtree ON public.places USING gist (geom) "
            "WITH (node_capacity=8)");
  EXPECT_EQ(def_qr.rows[1][3].GetText(), "{node_capacity=8}");

  EXPECT_EQ(def_qr.rows[2][0].GetText(), "idx_sensors_gen");
  EXPECT_EQ(def_qr.rows[2][1].GetInt8(), 783);
  EXPECT_EQ(
      def_qr.rows[2][2].GetText(),
      "CREATE INDEX idx_sensors_gen ON public.sensors USING gist (g_gen)");

  // Verify `pg_catalog.rocksql_spatial_indexes` (19 columns) across all 3
  // indexes.
  QueryResult tel_qr = ExecOk(
      *sess,
      "SELECT table_id, index_id, schema_name, table_name, index_name, "
      "       artifact_id, state, opclass, node_capacity, applied_ts, "
      "       visible_ts, lag_ts, live_items, empty_items, delta_versions, "
      "       index_bytes, uniform_srid, compaction_count, reload_count "
      "FROM pg_catalog.rocksql_spatial_indexes ORDER BY index_name");
  ASSERT_EQ(tel_qr.rows.size(), 3u);
  EXPECT_EQ(tel_qr.rows[0].size(), 19u);

  // idx_places_gist
  EXPECT_GT(tel_qr.rows[0][0].GetInt4(), 0);  // table_id
  EXPECT_GT(tel_qr.rows[0][1].GetInt4(), 0);  // index_id
  EXPECT_EQ(tel_qr.rows[0][2].GetText(), "public");
  EXPECT_EQ(tel_qr.rows[0][3].GetText(), "places");
  EXPECT_EQ(tel_qr.rows[0][4].GetText(), "idx_places_gist");
  EXPECT_GT(tel_qr.rows[0][5].GetInt8(), 0);
  EXPECT_EQ(tel_qr.rows[0][6].GetText(), "READY");
  EXPECT_EQ(tel_qr.rows[0][7].GetText(), "gist_geometry_ops_2d");
  EXPECT_EQ(tel_qr.rows[0][8].GetInt4(), 16);
  EXPECT_GT(tel_qr.rows[0][9].GetInt8(), 0);  // applied_ts
  EXPECT_GE(tel_qr.rows[0][10].GetInt8(), tel_qr.rows[0][9].GetInt8());
  EXPECT_EQ(tel_qr.rows[0][11].GetInt8(), 0);  // lag_ts
  EXPECT_EQ(tel_qr.rows[0][12].GetInt8(), 2);  // live_items
  EXPECT_EQ(tel_qr.rows[0][13].GetInt8(), 1);  // empty_items
  EXPECT_GT(tel_qr.rows[0][15].GetInt8(), 0);  // index_bytes
  EXPECT_EQ(tel_qr.rows[0][16].GetInt4(), 4326);
  EXPECT_EQ(tel_qr.rows[0][18].GetInt8(), 0);  // reload_count

  // idx_places_rtree
  EXPECT_GT(tel_qr.rows[1][0].GetInt4(), 0);
  EXPECT_GT(tel_qr.rows[1][1].GetInt4(), 0);
  EXPECT_EQ(tel_qr.rows[1][4].GetText(), "idx_places_rtree");
  EXPECT_EQ(tel_qr.rows[1][6].GetText(), "READY");
  EXPECT_EQ(tel_qr.rows[1][7].GetText(), "gist_geometry_ops_2d");
  EXPECT_EQ(tel_qr.rows[1][8].GetInt4(), 8);
  EXPECT_GT(tel_qr.rows[1][9].GetInt8(), 0);
  EXPECT_GE(tel_qr.rows[1][10].GetInt8(), tel_qr.rows[1][9].GetInt8());
  EXPECT_EQ(tel_qr.rows[1][11].GetInt8(), 0);
  EXPECT_EQ(tel_qr.rows[1][12].GetInt8(), 2);
  EXPECT_EQ(tel_qr.rows[1][13].GetInt8(), 1);
  EXPECT_GT(tel_qr.rows[1][15].GetInt8(), 0);
  EXPECT_EQ(tel_qr.rows[1][16].GetInt4(), 4326);

  // idx_sensors_gen
  EXPECT_GT(tel_qr.rows[2][0].GetInt4(), 0);
  EXPECT_GT(tel_qr.rows[2][1].GetInt4(), 0);
  EXPECT_EQ(tel_qr.rows[2][3].GetText(), "sensors");
  EXPECT_EQ(tel_qr.rows[2][4].GetText(), "idx_sensors_gen");
  EXPECT_EQ(tel_qr.rows[2][6].GetText(), "READY");
  EXPECT_GT(tel_qr.rows[2][9].GetInt8(), 0);
  EXPECT_GE(tel_qr.rows[2][10].GetInt8(), tel_qr.rows[2][9].GetInt8());
  EXPECT_EQ(tel_qr.rows[2][11].GetInt8(), 0);
  EXPECT_EQ(tel_qr.rows[2][12].GetInt8(), 3);  // live_items
  EXPECT_EQ(tel_qr.rows[2][13].GetInt8(), 0);  // empty_items
  EXPECT_GT(tel_qr.rows[2][15].GetInt8(), 0);
  EXPECT_EQ(tel_qr.rows[2][16].GetInt4(), 4326);

  // Verify `pg_catalog.rocksql_memory_pools` reports `"spatial_index"` usage.
  QueryResult mp_qr = ExecOk(
      *sess,
      "SELECT pool_name, used_bytes, peak_bytes, limit_bytes "
      "FROM pg_catalog.rocksql_memory_pools WHERE pool_name = 'spatial_index'");
  ASSERT_EQ(mp_qr.rows.size(), 1u);
  EXPECT_EQ(mp_qr.rows[0][0].GetText(), "spatial_index");
  EXPECT_GT(mp_qr.rows[0][1].GetInt8(), 0);
  EXPECT_GE(mp_qr.rows[0][2].GetInt8(), mp_qr.rows[0][1].GetInt8());
}

// =============================================================================
// 2. Online Backfill & Concurrent TOASTed Polygons (Review Focus #4)
// =============================================================================

TEST_F(SpatialIndexLifecycleTest, OnlineBackfillAndConcurrentToastedPolygons) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE toast_geo ("
         "  id INT PRIMARY KEY,"
         "  tag TEXT NOT NULL,"
         "  geom GEOMETRY"
         ") WITH (toast_threshold = 2048, toast_compression = 'zstd')");

  // Pre-populate mixed rows: 100 points, 15 EMPTY, 10 NULL, and 25 >16 KB
  // 1,050-vertex TOASTed polygons.
  {
    std::string batch = "INSERT INTO toast_geo VALUES ";
    bool first = true;
    auto append_row = [&](int id, std::string_view tag,
                          std::string_view geom_sql) {
      if (!first) {
        batch += ", ";
      }
      first = false;
      fmt::format_to(std::back_inserter(batch), "({}, '{}', {})", id, tag,
                     geom_sql);
    };
    for (int i = 1; i <= 100; ++i) {
      const double x = static_cast<double>(i % 25) * 4.0 - 50.0;
      const double y = static_cast<double>(i / 25) * 5.0 - 20.0;
      append_row(i, "pt",
                 fmt::format("'SRID=4326;POINT({:.3f} {:.3f})'", x, y));
    }
    for (int i = 101; i <= 115; ++i) {
      append_row(i, "empty",
                 (i % 2 == 0) ? "'SRID=4326;POINT EMPTY'"
                              : "'SRID=4326;POLYGON EMPTY'");
    }
    for (int i = 116; i <= 125; ++i) {
      append_row(i, "null", "NULL");
    }
    for (int i = 126; i <= 150; ++i) {
      const double cx = static_cast<double>(i - 125) * 30.0 - 300.0;
      const double cy = static_cast<double>((i % 5) * 25) - 50.0;
      const std::string poly = MakeLargePolygonEwkt(1050, cx, cy, 10.0, 4326);
      auto rsg1 = geometry_codec::ParseText(poly);
      ASSERT_TRUE(rsg1.ok());
      ASSERT_GT(rsg1.value().size(), 16u * 1024u);
      append_row(i, "toast_poly", fmt::format("'{}'", poly));
    }
    ExecOk(*sess, batch);
  }

  ASSERT_EQ(ListLiveBlobKeysForTable("toast_geo").size(), 25u);

  // Run concurrent DML (including >16 KB TOASTed polygons) while online
  // `CREATE INDEX ... USING gist` builds the initial `.rtree` snapshot.
  // Handshake guarantees the writer is actively executing before DDL begins,
  // and every DML statement's status is checked without silent swallowing.
  std::atomic<bool> writer_ready{false};
  std::atomic<bool> stop_writer{false};
  std::atomic<int> concurrent_ops{0};
  std::atomic<int> ddl_40001_conflicts{0};
  std::mutex writer_err_mu;
  std::vector<std::string> writer_errors;

  std::thread writer([&]() {
    auto ws = db_->CreateSession();
    auto exec_checked = [&](std::string_view op, const std::string& sql) {
      auto res = ws->Execute(sql);
      if (res.ok()) {
        concurrent_ops.fetch_add(1, std::memory_order_release);
        return;
      }
      // Snapshot-isolated (`REPEATABLE READ`) writes whose read snapshot
      // predates `CREATE INDEX` commit cleanly receive `40001` via
      // `CheckTableWriteCompatible`; any other SQLSTATE is unexpected.
      if (res.status().sql_state() == SqlState::SERIALIZATION_FAILURE) {
        ddl_40001_conflicts.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      std::lock_guard<std::mutex> lk(writer_err_mu);
      writer_errors.push_back(fmt::format(
          "{} failed [{}]: {}", op, SqlStateCode(res.status().sql_state()),
          res.status().message()));
    };

    int next_id = 1000;
    while (!stop_writer.load(std::memory_order_acquire)) {
      if (next_id < 1030) {
        const std::string poly = MakeLargePolygonEwkt(
            1050, static_cast<double>(next_id) * 5.0, 120.0, 8.0, 4326);
        exec_checked(
            "concurrent INSERT",
            fmt::format("INSERT INTO toast_geo VALUES ({}, 'live_toast', '{}')",
                        next_id, poly));
      } else {
        exec_checked("concurrent UPDATE (post-insert)",
                     fmt::format("UPDATE toast_geo SET geom = "
                                 "'SRID=4326;POINT(7.5 8.5)' WHERE id = {}",
                                 (next_id % 29) + 2));
      }
      if (next_id % 3 == 0) {
        exec_checked("concurrent UPDATE",
                     fmt::format("UPDATE toast_geo SET geom = "
                                 "'SRID=4326;POINT(7.5 8.5)' WHERE id = {}",
                                 (next_id % 29) + 2));
      }
      if (next_id % 4 == 0 && next_id < 1030) {
        exec_checked("concurrent DELETE",
                     fmt::format("DELETE FROM toast_geo WHERE id = {}",
                                 60 + (next_id % 10)));
      }
      writer_ready.store(true, std::memory_order_release);
      ++next_id;
    }
  });

  while (!writer_ready.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  ExecOk(*sess, "CREATE INDEX idx_toast_gist ON toast_geo USING gist (geom)");
  stop_writer.store(true, std::memory_order_release);
  writer.join();
  ASSERT_TRUE(writer_errors.empty()) << writer_errors.front();
  EXPECT_GT(concurrent_ops.load(std::memory_order_acquire), 0);
  (void)ddl_40001_conflicts.load(std::memory_order_relaxed);

  // Execute further post-DDL INSERT / UPDATE / DELETE of >16 KB TOASTed
  // polygons (including point->TOAST, TOAST->TOAST, TOAST->EMPTY, TOAST->NULL,
  // and DELETE of a TOASTed polygon).
  for (int id = 500; id < 510; ++id) {
    const std::string poly = MakeLargePolygonEwkt(
        1050, static_cast<double>(id - 500) * 40.0 - 150.0, 200.0, 12.0, 4326);
    ExecOk(*sess,
           fmt::format("INSERT INTO toast_geo VALUES ({}, 'post_toast', '{}')",
                       id, poly));
  }
  {
    const std::string upd_poly1 =
        MakeLargePolygonEwkt(1050, -250.0, -250.0, 14.0, 4326);
    const std::string upd_poly2 =
        MakeLargePolygonEwkt(1050, 250.0, 250.0, 11.0, 4326);
    ExecOk(*sess, fmt::format("UPDATE toast_geo SET geom = '{}' WHERE id = 1",
                              upd_poly1));
    ExecOk(*sess, fmt::format("UPDATE toast_geo SET geom = '{}' WHERE id = 126",
                              upd_poly2));
    ExecOk(*sess,
           "UPDATE toast_geo SET geom = 'SRID=4326;POLYGON EMPTY' "
           "WHERE id = 127");
    ExecOk(*sess, "UPDATE toast_geo SET geom = NULL WHERE id = 128");
    ExecOk(*sess, "DELETE FROM toast_geo WHERE id IN (129, 130, 101)");
  }

  // Confirm >16 KB polygons are stored out-of-line in `cf_blob`.
  EXPECT_GE(ListLiveBlobKeysForTable("toast_geo").size(), 30u);

  auto tbl = db_->catalog()->GetTable("public", "toast_geo").value();
  const IndexCatalogEntry* idx_meta =
      FindSpatialIndexMeta(*tbl, "idx_toast_gist");
  ASSERT_NE(idx_meta, nullptr);

  const uint64_t catchup_ts = db_->txn_manager()->CurrentTimestamp();
  auto caught_up = db_->spatial_index_manager()->WaitForVisibleTs(
      idx_meta->index_id, idx_meta->sidecar_artifact_id, catchup_ts, 5000);
  ASSERT_TRUE(caught_up.ok()) << caught_up.status().message();
  ASSERT_TRUE(caught_up.value());

  auto sidx = db_->spatial_index_manager()->GetIndex(idx_meta->index_id);
  ASSERT_NE(sidx, nullptr);

  const BBox2D qbox{-200.0, -60.0, 200.0, 220.0};
  const BBox2D knn_qbox{0.0, 0.0, 0.0, 0.0};
  VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *idx_meta, catchup_ts, qbox,
                       knn_qbox, /*expect_exact_segment_summary=*/false);

  // Verify `index_bytes` stays ~60-150 B/row (nowhere near 16 KB/row!).
  const uint64_t total_live_items =
      CollectRocksGroundTruth(db_.get(), *tbl, *idx_meta, catchup_ts)
          .entries.size();
  ASSERT_GT(total_live_items, 100u);
  const uint64_t tracked_before_flush = sidx->tracked_bytes();
  EXPECT_GT(tracked_before_flush, 0u);
  EXPECT_LT(tracked_before_flush, total_live_items * 200u);
  EXPECT_LT(tracked_before_flush, 64u * 1024u);

  // Flush/compact and re-verify exact compacted `.rtree` segment summary
  // (`item_count`, `empty_count`, `uniform_srid`, `extent_bbox`, `QueryBBox`,
  // `StrTreeKnnCursor`) and compact byte footprint (~50-100 B/row).
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());
  const uint64_t post_flush_ts = db_->txn_manager()->CurrentTimestamp();
  const GroundTruthSpatialState gt_flush =
      CollectRocksGroundTruth(db_.get(), *tbl, *idx_meta, post_flush_ts);
  VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *idx_meta, post_flush_ts,
                       qbox, knn_qbox, /*expect_exact_segment_summary=*/true);

  QueryResult tel_qr =
      ExecOk(*sess,
             "SELECT live_items, empty_items, index_bytes, uniform_srid, "
             "       table_id, index_id, applied_ts "
             "FROM pg_catalog.rocksql_spatial_indexes "
             "WHERE index_name = 'idx_toast_gist'");
  ASSERT_EQ(tel_qr.rows.size(), 1u);
  const int64_t reported_items = tel_qr.rows[0][0].GetInt8();
  const int64_t reported_empty = tel_qr.rows[0][1].GetInt8();
  const int64_t reported_bytes = tel_qr.rows[0][2].GetInt8();
  EXPECT_EQ(static_cast<uint64_t>(reported_items), gt_flush.entries.size());
  EXPECT_EQ(static_cast<uint64_t>(reported_empty), gt_flush.empty_count);
  EXPECT_EQ(tel_qr.rows[0][3].GetInt4(), gt_flush.uniform_srid);
  EXPECT_GT(tel_qr.rows[0][4].GetInt4(), 0);
  EXPECT_GT(tel_qr.rows[0][5].GetInt4(), 0);
  EXPECT_GT(tel_qr.rows[0][6].GetInt8(), 0);
  const double bytes_per_item =
      static_cast<double>(reported_bytes) / static_cast<double>(reported_items);
  EXPECT_GT(bytes_per_item, 30.0);
  EXPECT_LT(bytes_per_item, 150.0);
}

// =============================================================================
// 3. MVCC Background Compaction vs. VACUUM (FlushAll) & Exact Recovery
// =============================================================================

TEST_F(SpatialIndexLifecycleTest,
       MvccBackgroundCompactionVsVacuumExactRecovery) {
  auto sess = db_->CreateSession();
  auto s_rr = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE mvcc_geo ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY"
         ")");
  {
    std::string sql = "INSERT INTO mvcc_geo VALUES ";
    for (int i = 1; i <= 20; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      fmt::format_to(std::back_inserter(sql), "({}, 'SRID=4326;POINT({} {})')",
                     i, i * 2, i * 3);
    }
    ExecOk(*sess, sql);
  }
  ExecOk(*sess, "CREATE INDEX idx_mvcc ON mvcc_geo USING gist (geom)");

  // Commit pre-snapshot delta mutations so `visible_ts > applied_ts` BEFORE
  // opening the `REPEATABLE READ` snapshot; subsequent background compaction
  // advances `applied_ts` up to `rr_read_ts` while keeping post-snapshot deltas.
  ExecOk(*sess, "INSERT INTO mvcc_geo VALUES (21, 'SRID=4326;POINT(100 100)')");
  ExecOk(*sess,
         "UPDATE mvcc_geo SET geom = 'SRID=4326;POINT(-5 -5)' WHERE id = 1");
  ASSERT_TRUE(db_->spatial_index_manager()->SyncAllNow().ok());

  auto tbl = db_->catalog()->GetTable("public", "mvcc_geo").value();
  const IndexCatalogEntry* idx_meta = FindSpatialIndexMeta(*tbl, "idx_mvcc");
  ASSERT_NE(idx_meta, nullptr);
  auto sidx = db_->spatial_index_manager()->GetIndex(idx_meta->index_id);
  ASSERT_NE(sidx, nullptr);

  // Pin an open `REPEATABLE READ` snapshot at `rr_read_ts`.
  ExecOk(*s_rr, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  ASSERT_EQ(ScalarText(*s_rr, "SELECT COUNT(*) FROM mvcc_geo"), "21");
  const uint64_t rr_read_ts = db_->txn_manager()->OldestActiveReadTs();
  const GroundTruthSpatialState gt_rr =
      CollectRocksGroundTruth(db_.get(), *tbl, *idx_meta, rr_read_ts);
  ASSERT_EQ(gt_rr.entries.size(), 21u);

  // Mutate >= 25% of rows (`dirty_ratio >= 0.20`) while `s_rr` remains open.
  const uint64_t old_gen = sidx->active_gen();
  ExecOk(*sess, "DELETE FROM mvcc_geo WHERE id IN (2, 3)");
  ExecOk(*sess,
         "UPDATE mvcc_geo SET geom = 'SRID=4326;POINT(500 500)' "
         "WHERE id IN (4, 5)");
  ExecOk(*sess,
         "INSERT INTO mvcc_geo VALUES "
         "(22, 'SRID=4326;POINT(600 600)'), (23, 'SRID=4326;POINT(700 700)')");
  ASSERT_TRUE(db_->spatial_index_manager()->SyncAllNow().ok());

  // Trigger background compaction (`CompactEligible` / `RunGcNow`) while
  // `s_rr` is still open.
  ASSERT_TRUE(db_->spatial_index_manager()
                  ->CompactEligible(rr_read_ts, /*schedule_async=*/false)
                  .ok());
  EXPECT_GT(sidx->active_gen(), old_gen);
  EXPECT_GE(sidx->compaction_count(), 1u);
  EXPECT_LE(sidx->applied_ts(), rr_read_ts);

  // `SnapshotForSearch(rr_read_ts)` MUST STILL return `true` with exact
  // pre-mutation entries (never kicked to SeqScan!).
  const BBox2D qbox{-10.0, -10.0, 120.0, 120.0};
  const BBox2D knn_qbox{0.0, 0.0, 0.0, 0.0};
  VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *idx_meta, rr_read_ts, qbox,
                       knn_qbox, /*expect_exact_segment_summary=*/false);

  // Latest reader simultaneously observes all post-snapshot mutations.
  const uint64_t latest_ts = db_->txn_manager()->CurrentTimestamp();
  VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *idx_meta, latest_ts,
                       BBox2D{-10.0, -10.0, 800.0, 800.0}, knn_qbox,
                       /*expect_exact_segment_summary=*/false);

  ExecOk(*s_rr, "COMMIT");

  // Part B: Insert outlier `SRID=3857` row and `POINT EMPTY` row -> confirm
  // `snapshot_uniform_srid == -1` and `has_empty_rows == true` -> flush into
  // segment, then DELETE both outlier rows and run `VACUUM` -> confirm
  // `VACUUM` triggers exact RocksDB rebuild restoring `uniform_srid == 4326`
  // and `has_empty_rows == false`, and older pre-`VACUUM` snapshots get
  // `SnapshotForSearch == false`.
  ExecOk(*sess,
         "INSERT INTO mvcc_geo VALUES "
         "(9001, 'SRID=3857;POINT(999 999)'),"
         "(9002, 'SRID=4326;POINT EMPTY')");
  ExecOk(*sess, "VACUUM");

  const uint64_t ts_with_outliers = db_->txn_manager()->CurrentTimestamp();
  {
    SpatialSearchSnapshot snap_out;
    ASSERT_TRUE(sidx->SnapshotForSearch(ts_with_outliers, &snap_out));
    EXPECT_EQ(snap_out.snapshot_uniform_srid, -1);
    EXPECT_TRUE(snap_out.has_empty_rows);
    EXPECT_EQ(snap_out.segment->uniform_srid(), -1);
    EXPECT_EQ(snap_out.segment->empty_count(), 1u);
  }

  ExecOk(*sess, "DELETE FROM mvcc_geo WHERE id IN (9001, 9002)");
  ASSERT_TRUE(db_->spatial_index_manager()->SyncAllNow().ok());
  {
    // Before `VACUUM`, base segment still retains outlier summary
    // conservatively while live entries already exclude deleted rows.
    const uint64_t pre_vac_ts = db_->txn_manager()->CurrentTimestamp();
    SpatialSearchSnapshot snap_pre_vac;
    ASSERT_TRUE(sidx->SnapshotForSearch(pre_vac_ts, &snap_pre_vac));
    EXPECT_EQ(snap_pre_vac.snapshot_uniform_srid, -1);
    EXPECT_TRUE(snap_pre_vac.has_empty_rows);
  }

  // `VACUUM` triggers `FlushAll()` -> `NeedsExactRocksRebuildForCompaction` ->
  // exact `BuildSegmentFromRocksSnapshot` rebuild.
  ExecOk(*sess, "VACUUM");
  const uint64_t post_vac_ts = db_->txn_manager()->CurrentTimestamp();

  VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *idx_meta, post_vac_ts,
                       BBox2D{-10.0, -10.0, 800.0, 800.0}, knn_qbox,
                       /*expect_exact_segment_summary=*/true);
  {
    SpatialSearchSnapshot snap_clean;
    ASSERT_TRUE(sidx->SnapshotForSearch(post_vac_ts, &snap_clean));
    EXPECT_EQ(snap_clean.snapshot_uniform_srid, 4326);
    EXPECT_FALSE(snap_clean.has_empty_rows);
    EXPECT_EQ(snap_clean.segment->uniform_srid(), 4326);
    EXPECT_EQ(snap_clean.segment->empty_count(), 0u);

    // Any older pre-`VACUUM` snapshot MUST cleanly return `false`.
    SpatialSearchSnapshot stale_snap;
    EXPECT_FALSE(sidx->SnapshotForSearch(ts_with_outliers, &stale_snap));
    EXPECT_FALSE(sidx->SnapshotForSearch(rr_read_ts, &stale_snap));
  }
}

// =============================================================================
// 4. Memory Governance, LRU Eviction, Single-Flight Cold Reload & spatial.* GUCs
// =============================================================================

TEST_F(SpatialIndexLifecycleTest,
       MemoryGovernanceLruEvictionSingleFlightReloadAndGucs) {
  // Reopen with tight 18 KiB `spatial_index_memory_budget_bytes`: enough for
  // 1 index of 250 points (~13 KiB), forcing LRU eviction when a 2nd arrives.
  constexpr uint64_t kBudgetBytes = 18ULL * 1024ULL;
  OpenDb(/*spatial_budget_bytes=*/kBudgetBytes, /*sync_wal=*/false);
  auto sess = db_->CreateSession();

  auto create_seeded_table = [&](const std::string& tname,
                                 const std::string& iname, double offset) {
    ExecOk(*sess,
           fmt::format("CREATE TABLE {} (id INT PRIMARY KEY, geom GEOMETRY)",
                       tname));
    std::string sql = fmt::format("INSERT INTO {} VALUES ", tname);
    for (int i = 1; i <= 250; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      fmt::format_to(std::back_inserter(sql),
                     "({}, 'SRID=4326;POINT({:.2f} {:.2f})')", i,
                     offset + static_cast<double>(i),
                     offset + static_cast<double>(i % 50));
    }
    ExecOk(*sess, sql);
    ExecOk(*sess, fmt::format("CREATE INDEX {} ON {} USING gist (geom)", iname,
                              tname));
  };

  create_seeded_table("geo_a", "idx_geo_a", 0.0);
  auto tbl_a = db_->catalog()->GetTable("public", "geo_a").value();
  const IndexCatalogEntry* meta_a = FindSpatialIndexMeta(*tbl_a, "idx_geo_a");
  ASSERT_NE(meta_a, nullptr);
  auto idx_a = db_->spatial_index_manager()->GetIndex(meta_a->index_id);
  ASSERT_NE(idx_a, nullptr);
  EXPECT_EQ(idx_a->state(), SidecarResidencyState::READY);
  const uint64_t idx_a_bytes = idx_a->tracked_bytes();
  ASSERT_GT(idx_a_bytes, kBudgetBytes / 2u);
  ASSERT_LT(idx_a_bytes, kBudgetBytes);

  // Creating `idx_geo_b` triggers clean LRU eviction of `idx_geo_a`.
  create_seeded_table("geo_b", "idx_geo_b", 1000.0);
  auto tbl_b = db_->catalog()->GetTable("public", "geo_b").value();
  const IndexCatalogEntry* meta_b = FindSpatialIndexMeta(*tbl_b, "idx_geo_b");
  ASSERT_NE(meta_b, nullptr);
  auto idx_b = db_->spatial_index_manager()->GetIndex(meta_b->index_id);
  ASSERT_NE(idx_b, nullptr);

  EXPECT_EQ(idx_b->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx_a->state(), SidecarResidencyState::EVICTED);
  EXPECT_GE(idx_a->evict_count(), 1u);
  EXPECT_EQ(idx_a->tracked_bytes(), 0u);
  EXPECT_LE(db_->memory_pool()->SpatialIndexBytes(), kBudgetBytes);

  EXPECT_EQ(ScalarText(*sess,
                       "SELECT state FROM pg_catalog.rocksql_spatial_indexes "
                       "WHERE index_name = 'idx_geo_a'"),
            "EVICTED");
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT state FROM pg_catalog.rocksql_spatial_indexes "
                       "WHERE index_name = 'idx_geo_b'"),
            "READY");

  QueryResult mp_qr = ExecOk(
      *sess,
      "SELECT used_bytes, limit_bytes FROM pg_catalog.rocksql_memory_pools "
      "WHERE pool_name = 'spatial_index'");
  ASSERT_EQ(mp_qr.rows.size(), 1u);
  EXPECT_LE(mp_qr.rows[0][0].GetInt8(), static_cast<int64_t>(kBudgetBytes));
  EXPECT_EQ(mp_qr.rows[0][1].GetInt8(), static_cast<int64_t>(kBudgetBytes));

  // Verify `53200` OUT_OF_MEMORY when an index exceeds the configured budget
  // (and confirm the healthy resident sibling `idx_b` is NOT evicted).
  db_->memory_pool()->SetSpatialIndexMemoryBudget(64u);
  ExecOk(*sess, "CREATE TABLE geo_oom (id INT PRIMARY KEY, geom GEOMETRY)");
  ExecOk(*sess,
         "INSERT INTO geo_oom VALUES (1, 'SRID=4326;POINT(1 2)'), "
         "(2, 'SRID=4326;POINT(3 4)')");
  EXPECT_EQ(ExecErr(*sess, "CREATE INDEX idx_oom ON geo_oom USING gist (geom)")
                .sql_state(),
            SqlState::OUT_OF_MEMORY);
  EXPECT_EQ(idx_b->state(), SidecarResidencyState::READY);
  db_->memory_pool()->SetSpatialIndexMemoryBudget(kBudgetBytes);

  // Commit a post-eviction write on `geo_a`, then fire 4 concurrent threads
  // calling `EnsureResident` + `WaitForVisibleTs` -> single-flight reload!
  ExecOk(*sess, "INSERT INTO geo_a VALUES (251, 'SRID=4326;POINT(-20 -20)')");
  const uint64_t target_ts = db_->txn_manager()->CurrentTimestamp();

  std::atomic<int> ready_threads{0};
  std::atomic<bool> go{false};
  std::atomic<int> resident_ok{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&]() {
      ready_threads.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      auto res = db_->spatial_index_manager()->EnsureResident(
          meta_a->index_id, 5000, meta_a->sidecar_artifact_id);
      if (res.ok() && res.value()) {
        auto vis = db_->spatial_index_manager()->WaitForVisibleTs(
            meta_a->index_id, meta_a->sidecar_artifact_id, target_ts, 5000);
        if (vis.ok() && vis.value()) {
          resident_ok.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  while (ready_threads.load(std::memory_order_acquire) < 4) {
    std::this_thread::yield();
  }
  go.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }
  EXPECT_EQ(resident_ok.load(), 4);
  EXPECT_EQ(idx_a->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx_a->reload_count(), 1u);
  EXPECT_EQ(idx_b->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT state FROM pg_catalog.rocksql_spatial_indexes "
                       "WHERE index_name = 'idx_geo_a'"),
            "READY");
  EXPECT_EQ(
      ScalarText(*sess,
                 "SELECT reload_count FROM pg_catalog.rocksql_spatial_indexes "
                 "WHERE index_name = 'idx_geo_a'"),
      "1");

  VerifySnapshotParity(db_.get(), idx_a.get(), *tbl_a, *meta_a, target_ts,
                       BBox2D{-30.0, -30.0, 50.0, 50.0},
                       BBox2D{-20.0, -20.0, -20.0, -20.0},
                       /*expect_exact_segment_summary=*/false);

  // Verify `spatial.*` GUC defaults, SET / SHOW, SET LOCAL + ROLLBACK, RESET,
  // and invalid-range `22023` errors.
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.enable_indexscan"), "on");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.catchup_timeout_ms"), "200");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.knn_batch_size"), "64");

  ExecOk(*sess, "SET spatial.enable_indexscan = off");
  ExecOk(*sess, "SET spatial.catchup_timeout_ms = 1500");
  ExecOk(*sess, "SET spatial.knn_batch_size = 256");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.enable_indexscan"), "off");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.catchup_timeout_ms"), "1500");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.knn_batch_size"), "256");

  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET LOCAL spatial.enable_indexscan = on");
  ExecOk(*sess, "SET LOCAL spatial.catchup_timeout_ms = 750");
  ExecOk(*sess, "SET LOCAL spatial.knn_batch_size = 128");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.enable_indexscan"), "on");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.catchup_timeout_ms"), "750");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.knn_batch_size"), "128");
  ExecOk(*sess, "ROLLBACK");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.enable_indexscan"), "off");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.catchup_timeout_ms"), "1500");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.knn_batch_size"), "256");

  ExecOk(*sess, "RESET spatial.enable_indexscan");
  ExecOk(*sess, "RESET spatial.catchup_timeout_ms");
  ExecOk(*sess, "RESET spatial.knn_batch_size");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.enable_indexscan"), "on");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.catchup_timeout_ms"), "200");
  EXPECT_EQ(ScalarText(*sess, "SHOW spatial.knn_batch_size"), "64");

  EXPECT_EQ(
      ExecErr(*sess, "SET spatial.catchup_timeout_ms = 60001").sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "SET spatial.knn_batch_size = 0").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "SET spatial.knn_batch_size = 4097").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
}

// =============================================================================
// 5. DDL Rotations & DeferredDropQueue Physical Reclamation
// =============================================================================

TEST_F(SpatialIndexLifecycleTest,
       DdlRotationsAndDeferredDropPhysicalReclamation) {
  auto sess = db_->CreateSession();
  SpatialIndexManager* mgr = db_->spatial_index_manager();
  ASSERT_NE(mgr, nullptr);

  ExecOk(*sess,
         "CREATE TABLE rot_tbl ("
         "  id INT PRIMARY KEY,"
         "  lead_pad INT DEFAULT 0,"
         "  geom GEOMETRY(Geometry, 4326),"
         "  tag TEXT"
         ")");
  ExecOk(*sess,
         "INSERT INTO rot_tbl VALUES "
         "(1, 7, 'SRID=4326;POINT(1 2)', 'a'),"
         "(2, 8, 'SRID=4326;POINT(3 4)', 'b')");
  ExecOk(*sess, "CREATE INDEX idx_rot ON rot_tbl USING gist (geom)");

  auto fetch_meta = [&](std::string_view idx_name) {
    auto tbl = db_->catalog()->GetTable("public", "rot_tbl").value();
    const IndexCatalogEntry* m = FindSpatialIndexMeta(*tbl, idx_name);
    return std::make_pair(
        tbl, m ? std::optional<IndexCatalogEntry>(*m) : std::nullopt);
  };

  uint64_t orig_aid = 0;
  {
    auto [tbl, meta] = fetch_meta("idx_rot");
    ASSERT_TRUE(meta.has_value());
    orig_aid = meta->sidecar_artifact_id;
  }
  const fs::path orig_dir = mgr->ArtifactDirPath(orig_aid);
  EXPECT_TRUE(fs::exists(orig_dir));

  // 5a. O(1) `ALTER TABLE ADD COLUMN` preserves `artifact_id` and syncs new
  //     rows cleanly.
  ExecOk(*sess, "ALTER TABLE rot_tbl ADD COLUMN extra TEXT DEFAULT 'init'");
  ExecOk(*sess,
         "INSERT INTO rot_tbl VALUES "
         "(3, 9, 'SRID=4326;POINT(5 6)', 'c', 'ext')");
  {
    auto [tbl, meta] = fetch_meta("idx_rot");
    ASSERT_TRUE(meta.has_value());
    EXPECT_EQ(meta->sidecar_artifact_id, orig_aid);
  }
  ASSERT_TRUE(mgr->SyncAllNow().ok());

  // 5b. `DROP COLUMN geom` RESTRICT rejects; `ALTER COLUMN geom TYPE TEXT`
  //     rejects (`0A000`).
  EXPECT_EQ(ExecErr(*sess, "ALTER TABLE rot_tbl DROP COLUMN geom").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  EXPECT_EQ(ExecErr(*sess, "ALTER TABLE rot_tbl ALTER COLUMN geom TYPE TEXT")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // 5c. O(1) `DROP COLUMN lead_pad` shifts `geom`'s column slot (`2 -> 1`)
  //     without rotating `artifact_id`, and subsequent DML decodes correctly.
  ExecOk(*sess, "ALTER TABLE rot_tbl DROP COLUMN lead_pad");
  {
    auto [tbl, meta] = fetch_meta("idx_rot");
    ASSERT_TRUE(meta.has_value());
    EXPECT_EQ(meta->sidecar_artifact_id, orig_aid);
  }
  ExecOk(*sess,
         "INSERT INTO rot_tbl VALUES "
         "(4, 'SRID=4326;POINT(7 8)', 'd', 'ext2')");
  ASSERT_TRUE(mgr->SyncAllNow().ok());
  {
    auto [tbl, meta] = fetch_meta("idx_rot");
    ASSERT_TRUE(meta.has_value());
    auto sidx = mgr->GetIndex(meta->index_id);
    ASSERT_NE(sidx, nullptr);
    VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *meta,
                         db_->txn_manager()->CurrentTimestamp(),
                         BBox2D{0.0, 0.0, 10.0, 10.0},
                         BBox2D{7.0, 8.0, 7.0, 8.0},
                         /*expect_exact_segment_summary=*/false);
  }

  // 5d. `TRUNCATE TABLE` rotates `artifact_id`; `VACUUM` physically reclaims
  //     the retired `si_<orig_aid>` directory.
  ExecOk(*sess, "TRUNCATE TABLE rot_tbl");
  uint64_t trunc_aid = 0;
  {
    auto [tbl, meta] = fetch_meta("idx_rot");
    ASSERT_TRUE(meta.has_value());
    trunc_aid = meta->sidecar_artifact_id;
  }
  EXPECT_NE(trunc_aid, orig_aid);
  const fs::path trunc_dir = mgr->ArtifactDirPath(trunc_aid);
  EXPECT_TRUE(fs::exists(trunc_dir));

  ExecOk(*sess,
         "INSERT INTO rot_tbl VALUES "
         "(10, 'SRID=4326;POINT(10 20)', 'fresh', 'x')");
  ASSERT_TRUE(mgr->SyncAllNow().ok());
  {
    auto [tbl, meta] = fetch_meta("idx_rot");
    ASSERT_TRUE(meta.has_value());
    auto sidx = mgr->GetIndex(meta->index_id);
    ASSERT_NE(sidx, nullptr);
    VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *meta,
                         db_->txn_manager()->CurrentTimestamp(),
                         BBox2D{0.0, 0.0, 30.0, 30.0},
                         BBox2D{0.0, 0.0, 0.0, 0.0},
                         /*expect_exact_segment_summary=*/false);
  }
  ExecOk(*sess, "VACUUM");
  EXPECT_FALSE(fs::exists(orig_dir));

  // 5e. `ALTER TABLE DROP COLUMN geom CASCADE` retires `si_<trunc_aid>`,
  //     reclaimed on `VACUUM`.
  ExecOk(*sess, "ALTER TABLE rot_tbl DROP COLUMN geom CASCADE");
  EXPECT_FALSE(fetch_meta("idx_rot").second.has_value());
  EXPECT_EQ(mgr->ActiveCount(), 0u);
  ExecOk(*sess, "VACUUM");
  EXPECT_FALSE(fs::exists(trunc_dir));

  // 5f. Transactional `DROP INDEX` (`ROLLBACK` preserves, `COMMIT` + `VACUUM`
  //     reclaims `si_<aid2>`).
  ExecOk(*sess, "ALTER TABLE rot_tbl ADD COLUMN geom GEOMETRY(Geometry, 4326)");
  ExecOk(*sess,
         "UPDATE rot_tbl SET geom = 'SRID=4326;POINT(11 12)' WHERE id = 10");
  ExecOk(*sess, "CREATE INDEX idx_rot2 ON rot_tbl USING gist (geom)");
  uint64_t aid2 = 0;
  {
    auto [tbl, meta] = fetch_meta("idx_rot2");
    ASSERT_TRUE(meta.has_value());
    aid2 = meta->sidecar_artifact_id;
  }
  const fs::path dir2 = mgr->ArtifactDirPath(aid2);
  EXPECT_TRUE(fs::exists(dir2));

  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "DROP INDEX idx_rot2");
  ExecOk(*sess, "ROLLBACK");
  ASSERT_TRUE(fetch_meta("idx_rot2").second.has_value());
  EXPECT_EQ(mgr->ActiveCount(), 1u);
  EXPECT_TRUE(fs::exists(dir2));

  ExecOk(*sess, "DROP INDEX idx_rot2");
  EXPECT_FALSE(fetch_meta("idx_rot2").second.has_value());
  EXPECT_EQ(mgr->ActiveCount(), 0u);
  ExecOk(*sess, "VACUUM");
  EXPECT_FALSE(fs::exists(dir2));

  // 5g. `DROP TABLE` + `VACUUM` physically reclaims `si_<aid3>` and leaves 0
  //     tracked spatial index bytes.
  ExecOk(*sess, "CREATE INDEX idx_rot3 ON rot_tbl USING gist (geom)");
  uint64_t aid3 = 0;
  {
    auto [tbl, meta] = fetch_meta("idx_rot3");
    ASSERT_TRUE(meta.has_value());
    aid3 = meta->sidecar_artifact_id;
  }
  const fs::path dir3 = mgr->ArtifactDirPath(aid3);
  EXPECT_TRUE(fs::exists(dir3));

  ExecOk(*sess, "DROP TABLE rot_tbl");
  EXPECT_EQ(mgr->ActiveCount(), 0u);
  ExecOk(*sess, "VACUUM");
  EXPECT_FALSE(fs::exists(dir3));
  EXPECT_EQ(db_->memory_pool()->SpatialIndexBytes(), 0u);
}

// =============================================================================
// 6. Zero-WAL Restart, Tail Replay & Simulated Crash Corruption Recovery
// =============================================================================

TEST_F(SpatialIndexLifecycleTest,
       ZeroWalRestartTailReplayAndCrashCorruptionRecovery) {
  OpenDb(/*spatial_budget_bytes=*/0, /*sync_wal=*/true);

  uint32_t index_id = 0;
  uint64_t aid = 0;
  uint64_t gen1 = 0;
  uint64_t ts1 = 0;
  fs::path artifact_dir;

  {
    auto sess = db_->CreateSession();
    ExecOk(*sess,
           "CREATE TABLE crash_tbl ("
           "  id INT PRIMARY KEY,"
           "  geom GEOMETRY"
           ") WITH (toast_threshold = 2048, toast_compression = 'zstd')");
    const std::string poly1 = MakeLargePolygonEwkt(1050, 20.0, 20.0, 8.0, 4326);
    ExecOk(*sess, fmt::format("INSERT INTO crash_tbl VALUES "
                              "(1, 'SRID=4326;POINT(1 2)'),"
                              "(2, 'SRID=4326;POINT(3 4)'),"
                              "(3, 'SRID=4326;POINT EMPTY'),"
                              "(4, NULL),"
                              "(5, '{}')",
                              poly1));
    ExecOk(*sess, "CREATE INDEX idx_crash ON crash_tbl USING gist (geom)");
    ExecOk(*sess, "VACUUM");
    // Flush once more after `VACUUM`'s idle GC bump so `applied_ts` matches
    // `CurrentTimestamp()` before clean close.
    ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());

    auto tbl = db_->catalog()->GetTable("public", "crash_tbl").value();
    const IndexCatalogEntry* meta = FindSpatialIndexMeta(*tbl, "idx_crash");
    ASSERT_NE(meta, nullptr);
    index_id = meta->index_id;
    aid = meta->sidecar_artifact_id;
    auto sidx = db_->spatial_index_manager()->GetIndex(index_id);
    ASSERT_NE(sidx, nullptr);
    gen1 = sidx->active_gen();
    ts1 = sidx->applied_ts();
    artifact_dir = db_->spatial_index_manager()->ArtifactDirPath(aid);

    // Save a copy of the clean `ts1` checkpoint so we can simulate an
    // unflushed crash tail later.
    fs::create_directories(backup_dir_);
    fs::copy(
        artifact_dir, backup_dir_,
        fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  }

  // 6a. Clean close + reopen preserves `applied_ts` and `active_gen` verbatim.
  OpenDb(/*spatial_budget_bytes=*/0, /*sync_wal=*/true);
  {
    auto sidx = db_->spatial_index_manager()->GetIndex(index_id);
    ASSERT_NE(sidx, nullptr);
    EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
    EXPECT_EQ(sidx->applied_ts(), ts1);
    EXPECT_EQ(sidx->active_gen(), gen1);
    auto tbl = db_->catalog()->GetTable("public", "crash_tbl").value();
    const IndexCatalogEntry* meta = FindSpatialIndexMeta(*tbl, "idx_crash");
    ASSERT_NE(meta, nullptr);
    VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *meta,
                         db_->txn_manager()->CurrentTimestamp(),
                         BBox2D{-50.0, -50.0, 50.0, 50.0},
                         BBox2D{0.0, 0.0, 0.0, 0.0},
                         /*expect_exact_segment_summary=*/true);

    // Commit tail mutations (including a >16 KB TOASTed polygon, an UPDATE,
    // and a DELETE) after `ts1`.
    auto sess = db_->CreateSession();
    const std::string poly_tail =
        MakeLargePolygonEwkt(1050, -60.0, 40.0, 9.0, 4326);
    ExecOk(*sess, fmt::format("INSERT INTO crash_tbl VALUES "
                              "(6, '{}'), (7, 'SRID=4326;POINT(9 10)')",
                              poly_tail));
    ExecOk(*sess,
           "UPDATE crash_tbl SET geom = 'SRID=4326;POINT(15 16)' WHERE id = 1");
    ExecOk(*sess, "DELETE FROM crash_tbl WHERE id = 2");
  }

  // 6b. Simulate an abrupt crash before sidecar checkpoint: restore `ts1`
  //     checkpoint files (`manifest.bin` + `tree_<gen1>.rtree`) on disk while
  //     RocksDB durably holds all `> ts1` mutations -> reopen MUST preserve
  //     `applied_ts == ts1` and replay the tail deltas (including TOAST).
  db_.reset();
  fs::remove_all(artifact_dir);
  fs::create_directories(artifact_dir);
  fs::copy(backup_dir_, artifact_dir,
           fs::copy_options::recursive | fs::copy_options::overwrite_existing);

  OpenDb(/*spatial_budget_bytes=*/0, /*sync_wal=*/true);
  {
    auto sidx = db_->spatial_index_manager()->GetIndex(index_id);
    ASSERT_NE(sidx, nullptr);
    EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
    EXPECT_EQ(sidx->applied_ts(), ts1);
    EXPECT_EQ(sidx->active_gen(), gen1);
    EXPECT_GE(sidx->visible_ts(), db_->txn_manager()->CurrentTimestamp());

    auto tbl = db_->catalog()->GetTable("public", "crash_tbl").value();
    const IndexCatalogEntry* meta = FindSpatialIndexMeta(*tbl, "idx_crash");
    ASSERT_NE(meta, nullptr);
    VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *meta,
                         db_->txn_manager()->CurrentTimestamp(),
                         BBox2D{-100.0, -50.0, 100.0, 100.0},
                         BBox2D{-60.0, 40.0, -60.0, 40.0},
                         /*expect_exact_segment_summary=*/false);
  }

  // 6c. Plant stray `.tmp` files, orphan `si_99999` directory, and bit-flip
  //     `tree_<gen>.rtree` -> reopen MUST clean orphans, detect checksum
  //     corruption, rebuild transparently from RocksDB snapshot, and pass
  //     `SnapshotForSearch` parity.
  db_.reset();
  const fs::path spatial_root = db_dir_ / "spatial_index";
  const fs::path orphan_dir = spatial_root / "si_99999";
  const fs::path stray_root_tmp = spatial_root / "stray_build.tmp.1234";
  const fs::path stray_art_tmp = artifact_dir / "tree_99.rtree.tmp.5678";
  fs::create_directories(orphan_dir);
  {
    std::ofstream(orphan_dir / "tree_1.rtree", std::ios::binary) << "orphan";
    std::ofstream(stray_root_tmp, std::ios::binary) << "tmp";
    std::ofstream(stray_art_tmp, std::ios::binary) << "tmp";
  }

  uint64_t gen_before_corrupt = 0;
  {
    auto man = LoadSpatialManifest(artifact_dir);
    ASSERT_TRUE(man.ok()) << man.status().message();
    gen_before_corrupt = man.value().active_gen;
    const fs::path tree_path = artifact_dir / man.value().tree_filename;
    ASSERT_TRUE(fs::exists(tree_path));
    FlipFileBit(tree_path, 48);
  }

  OpenDb(/*spatial_budget_bytes=*/0, /*sync_wal=*/true);
  EXPECT_FALSE(fs::exists(orphan_dir));
  EXPECT_FALSE(fs::exists(stray_root_tmp));
  EXPECT_FALSE(fs::exists(stray_art_tmp));

  uint64_t gen_after_bitflip = 0;
  {
    auto sidx = db_->spatial_index_manager()->GetIndex(index_id);
    ASSERT_NE(sidx, nullptr);
    EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
    gen_after_bitflip = sidx->active_gen();
    EXPECT_GT(gen_after_bitflip, gen_before_corrupt);

    auto tbl = db_->catalog()->GetTable("public", "crash_tbl").value();
    const IndexCatalogEntry* meta = FindSpatialIndexMeta(*tbl, "idx_crash");
    ASSERT_NE(meta, nullptr);
    VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *meta,
                         db_->txn_manager()->CurrentTimestamp(),
                         BBox2D{-100.0, -50.0, 100.0, 100.0},
                         BBox2D{15.0, 16.0, 15.0, 16.0},
                         /*expect_exact_segment_summary=*/true);
  }

  // 6d. Truncate `tree_<gen>.rtree` -> reopen MUST detect truncation and
  //     transparently rebuild from RocksDB snapshot.
  db_.reset();
  {
    auto man = LoadSpatialManifest(artifact_dir);
    ASSERT_TRUE(man.ok()) << man.status().message();
    const fs::path tree_path = artifact_dir / man.value().tree_filename;
    ASSERT_TRUE(fs::exists(tree_path));
    fs::resize_file(tree_path, 40);
  }

  OpenDb(/*spatial_budget_bytes=*/0, /*sync_wal=*/true);
  {
    auto sidx = db_->spatial_index_manager()->GetIndex(index_id);
    ASSERT_NE(sidx, nullptr);
    EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
    EXPECT_GT(sidx->active_gen(), gen_after_bitflip);

    auto tbl = db_->catalog()->GetTable("public", "crash_tbl").value();
    const IndexCatalogEntry* meta = FindSpatialIndexMeta(*tbl, "idx_crash");
    ASSERT_NE(meta, nullptr);
    VerifySnapshotParity(db_.get(), sidx.get(), *tbl, *meta,
                         db_->txn_manager()->CurrentTimestamp(),
                         BBox2D{-100.0, -50.0, 100.0, 100.0},
                         BBox2D{15.0, 16.0, 15.0, 16.0},
                         /*expect_exact_segment_summary=*/true);
  }
}

}  // namespace
}  // namespace rocksql
