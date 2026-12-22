// =============================================================================
// tests/unit/spatial_index_test.cpp — Spatial Segment, Delta & Index Tests
// =============================================================================
//
// Unit tests for persistent spatial index primitives (`src/spatial_index/`):
//   1. `CombineSridSummary` algebraic transitions.
//   2. Review Focus #1: `SpatialSegment` `.rtree` binary save/load round-trip
//      (0, 1, 5,000 items, mixed SRID `-1`, `empty_count > 0`), single-bit flip
//      checksum detection across header/body/trailer, truncation/corruption
//      rejection, and `SpatialManifest` atomic write/load/corruption checks.
//   3. `SpatialDeltaStore` multi-version chains (`PUT`, `EMPTY_VAL`, `NULL_VAL`,
//      `DELETE_ROW`), point-in-time `ResolveVisible` / `CollectVisibleSnapshot`,
//      `SnapshotLatestUpTo`, `HasMutationUpTo`, move semantics, and
//      `PruneAtOrBelow`.
//   4. Review Focus #2: `SpatialIndex::CompactAndCheckpoint` MVCC visibility
//      preservation for active `read_ts == compact_ts` snapshots AND newer
//      concurrent delta versions `> compact_ts`, plus forced flush bumping
//      `min_visible_snapshot_ts_`.
//   5. Review Focus #3: `NeedsExactRocksRebuildForCompaction` trigger on dirty
//      `empty_count > 0` or `uniform_srid == -1` and exact restoration via
//      `prebuilt_exact_segment`, vs pure in-memory merge on homogeneous tables.
//   6. Review Focus #4: `ApplySingleEvent` 40B `RSG1` header extraction from
//      inline rows and >16 KB `TOAST`-externalized polygons via
//      `SnapshotToastResolver`, plus missing-blob (`FullHistoryTsLow` GC) error
//      handling and batch `AdvanceVisibleTs` atomicity.
//   7. `RootMemoryPool::SPATIAL_INDEX` accounting, `SidecarResidencyGate`
//      eviction/reload/resync/drop invariants, `WaitForVisibleTs`, and
//      19-column `BuildTelemetryRow`.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "spatial_index/spatial_delta_store.hpp"
#include "spatial_index/spatial_index.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/change_stream.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view prefix) {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + std::to_string(nonce));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

void FlipFileBit(const std::filesystem::path& path, size_t byte_offset,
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

std::shared_ptr<TableCatalogEntry> MakeSpatialTable(uint32_t table_id = 101) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = table_id;
  tbl->schema_name = "public";
  tbl->table_name = "geo_items";
  tbl->schema_version = 1;
  tbl->columns = {
      ColumnDef(/*id=*/1, "id", LogicalType{TypeId::INT4},
                /*is_nullable=*/false),
      ColumnDef(/*id=*/2, "geom",
                LogicalType::Geometry(GeometrySubtype::ANY, 0),
                /*is_nullable=*/true),
  };
  return tbl;
}

IndexCatalogEntry MakeSpatialIndexEntry(
    uint32_t index_id = 201, uint32_t table_id = 101,
    uint64_t artifact_id = 301,
    uint16_t node_capacity = kDefaultSpatialNodeCapacity) {
  return IndexCatalogEntry(
      index_id, table_id, "public", "idx_geo_items_geom", false,
      {IndexColumnDef{1, false}}, 1, false, IndexAccessMethod::GIST,
      artifact_id,
      std::make_shared<SpatialIndexSpec>(
          SpatialOpClassKind::GIST_GEOMETRY_OPS_2D, node_capacity));
}

Value MakePointGeom(double x, double y, int32_t srid = 4326) {
  auto rsg1 = geometry_codec::EncodePoint(x, y, srid);
  EXPECT_TRUE(rsg1.ok());
  return Value::MakeGeometry(std::move(rsg1).value(), GeometrySubtype::POINT,
                             srid);
}

Value MakeEmptyPointGeom(int32_t srid = 4326) {
  auto rsg1 = geometry_codec::ParseText("POINT EMPTY", srid);
  EXPECT_TRUE(rsg1.ok());
  return Value::MakeGeometry(std::move(rsg1).value(), GeometrySubtype::POINT,
                             srid);
}

Value MakeLargePolygonGeom(size_t vertices, int32_t srid = 4326) {
  std::string wkt = "POLYGON((";
  for (size_t i = 0; i < vertices; ++i) {
    const double angle =
        (2.0 * 3.14159265358979323846 * static_cast<double>(i)) /
        static_cast<double>(vertices);
    const double r = 10.0 + 0.37 * std::sin(angle * 7.0);
    const double x = 100.0 + r * std::cos(angle);
    const double y = 50.0 + r * std::sin(angle);
    if (i > 0) {
      wkt.append(", ");
    }
    wkt.append(std::to_string(x)).append(" ").append(std::to_string(y));
  }
  const double x0 = 100.0 + 10.0;
  const double y0 = 50.0;
  wkt.append(", ")
      .append(std::to_string(x0))
      .append(" ")
      .append(std::to_string(y0));
  wkt.append("))");
  auto rsg1 = geometry_codec::ParseText(wkt, srid);
  EXPECT_TRUE(rsg1.ok()) << rsg1.status().message();
  return Value::MakeGeometry(std::move(rsg1).value(), GeometrySubtype::POLYGON,
                             srid);
}

TEST(SpatialIndexTest, CombineSridSummaryTransitions) {
  EXPECT_EQ(CombineSridSummary(0, 0), 0);
  EXPECT_EQ(CombineSridSummary(0, 4326), 4326);
  EXPECT_EQ(CombineSridSummary(4326, 0), 4326);
  EXPECT_EQ(CombineSridSummary(4326, 4326), 4326);
  EXPECT_EQ(CombineSridSummary(4326, 3857), -1);
  EXPECT_EQ(CombineSridSummary(-1, 0), -1);
  EXPECT_EQ(CombineSridSummary(-1, 4326), -1);
  EXPECT_EQ(CombineSridSummary(0, -1), -1);
  EXPECT_EQ(CombineSridSummary(4326, -1), -1);
  EXPECT_EQ(CombineSridSummary(-1, -1), -1);
}

TEST(SpatialIndexTest, SegmentRoundTripAndCorruptionDetection) {
  ScopedTempDir dir("rocksql_spatial_seg_test");

  // 1. Empty segment (0 items, 0 empties, srid=0).
  {
    auto seg_res = SpatialSegment::BuildFromEntries(16, {}, 0, 0);
    ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
    auto seg = seg_res.value();
    EXPECT_EQ(seg->item_count(), 0u);
    EXPECT_EQ(seg->empty_count(), 0u);
    EXPECT_EQ(seg->uniform_srid(), 0);
    EXPECT_TRUE(std::isinf(seg->extent_bbox().min_x) &&
                seg->extent_bbox().min_x > 0.0);
    EXPECT_TRUE(std::isinf(seg->extent_bbox().max_x) &&
                seg->extent_bbox().max_x < 0.0);

    const auto p = dir.path() / "empty.rtree";
    ASSERT_TRUE(seg->SaveToFile(p).ok());
    EXPECT_EQ(std::filesystem::file_size(p),
              spatial_format::kRtreeHeaderBytes + sizeof(uint32_t) +
                  spatial_format::kRtreeTrailerBytes);

    auto loaded_res = SpatialSegment::LoadFromFile(p);
    ASSERT_TRUE(loaded_res.ok()) << loaded_res.status().message();
    EXPECT_EQ(loaded_res.value()->item_count(), 0u);
    EXPECT_EQ(loaded_res.value()->empty_count(), 0u);
    EXPECT_EQ(loaded_res.value()->uniform_srid(), 0);
    EXPECT_EQ(loaded_res.value()->node_capacity(), 16u);
    EXPECT_TRUE(seg->GetPk(0).empty());
    EXPECT_TRUE(seg->GetPk(std::numeric_limits<uint64_t>::max()).empty());
    EXPECT_TRUE(loaded_res.value()
                    ->GetPk(std::numeric_limits<uint64_t>::max())
                    .empty());
  }

  // 2. Single-item segment with non-zero SRID and empty_count > 0.
  {
    std::vector<SpatialSegmentEntry> entries = {
        SpatialSegmentEntry{"pk_only", BBox2D{-10.5, 20.25, -10.5, 20.25}},
    };
    auto seg_res = SpatialSegment::BuildFromEntries(8, entries, 2, 4326);
    ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
    const auto p = dir.path() / "one.rtree";
    ASSERT_TRUE(seg_res.value()->SaveToFile(p).ok());

    auto loaded_res = SpatialSegment::LoadFromFile(p);
    ASSERT_TRUE(loaded_res.ok()) << loaded_res.status().message();
    auto loaded = loaded_res.value();
    EXPECT_EQ(loaded->item_count(), 1u);
    EXPECT_EQ(loaded->empty_count(), 2u);
    EXPECT_EQ(loaded->uniform_srid(), 4326);
    EXPECT_EQ(loaded->node_capacity(), 8u);
    EXPECT_EQ(loaded->extent_bbox(), (BBox2D{-10.5, 20.25, -10.5, 20.25}));

    std::vector<uint64_t> ids;
    loaded->tree().QueryBBox(BBox2D{-11.0, 20.0, -10.0, 21.0},
                             [&](uint64_t id) { ids.push_back(id); });
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(loaded->GetPk(ids[0]), "pk_only");
    EXPECT_TRUE(loaded->GetPk(1).empty());
    EXPECT_TRUE(loaded->GetPk(std::numeric_limits<uint64_t>::max()).empty());
  }

  // 3. 5,000-item segment with mixed SRID (-1) & corruption checks.
  {
    std::mt19937_64 rng(20261217);
    std::uniform_real_distribution<double> coord(-500.0, 500.0);
    std::uniform_real_distribution<double> span(0.1, 25.0);

    std::vector<SpatialSegmentEntry> entries;
    entries.reserve(5000);
    uint64_t expected_pk_bytes = 0;
    for (size_t i = 0; i < 5000; ++i) {
      const double x = coord(rng);
      const double y = coord(rng);
      std::string pk = "row_" + std::to_string(i);
      expected_pk_bytes += pk.size();
      entries.push_back(SpatialSegmentEntry{
          std::move(pk), BBox2D{x, y, x + span(rng), y + span(rng)}});
    }

    auto seg_res = SpatialSegment::BuildFromEntries(12, entries, 7, -1);
    ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
    auto orig = seg_res.value();

    const auto p = dir.path() / "tree_5000.rtree";
    ASSERT_TRUE(orig->SaveToFile(p).ok());

    const uint64_t file_size = std::filesystem::file_size(p);
    const uint64_t expected_size =
        spatial_format::kRtreeHeaderBytes + orig->tree().node_count() * 40u +
        5000u * 40u + 5001u * 4u + expected_pk_bytes +
        spatial_format::kRtreeTrailerBytes;
    EXPECT_EQ(file_size, expected_size);

    auto loaded_res = SpatialSegment::LoadFromFile(p);
    ASSERT_TRUE(loaded_res.ok()) << loaded_res.status().message();
    auto loaded = loaded_res.value();
    EXPECT_EQ(loaded->item_count(), 5000u);
    EXPECT_EQ(loaded->empty_count(), 7u);
    EXPECT_EQ(loaded->uniform_srid(), -1);
    EXPECT_EQ(loaded->node_capacity(), 12u);
    EXPECT_TRUE(BBoxEquals(loaded->extent_bbox(), orig->extent_bbox()));

    // Query parity check between original and reloaded segment.
    const BBox2D qbox{-50.0, -50.0, 50.0, 50.0};
    std::unordered_set<std::string> orig_pks;
    std::unordered_set<std::string> loaded_pks;
    orig->tree().QueryBBox(
        qbox, [&](uint64_t id) { orig_pks.emplace(orig->GetPk(id)); });
    loaded->tree().QueryBBox(
        qbox, [&](uint64_t id) { loaded_pks.emplace(loaded->GetPk(id)); });
    EXPECT_EQ(loaded_pks, orig_pks);
    EXPECT_FALSE(orig_pks.empty());

    // Single-bit flip in header -> error.
    {
      const auto bad = dir.path() / "bad_hdr.rtree";
      std::filesystem::copy_file(p, bad);
      FlipFileBit(bad, 24);
      EXPECT_FALSE(SpatialSegment::LoadFromFile(bad).ok());
    }

    // Single-bit flip in body -> error.
    {
      const auto bad = dir.path() / "bad_body.rtree";
      std::filesystem::copy_file(p, bad);
      FlipFileBit(bad, spatial_format::kRtreeHeaderBytes + 128);
      EXPECT_FALSE(SpatialSegment::LoadFromFile(bad).ok());
    }

    // Single-bit flip in trailer checksum -> error.
    {
      const auto bad = dir.path() / "bad_trailer_hash.rtree";
      std::filesystem::copy_file(p, bad);
      FlipFileBit(bad, static_cast<size_t>(file_size -
                                           spatial_format::kRtreeTrailerBytes));
      EXPECT_FALSE(SpatialSegment::LoadFromFile(bad).ok());
    }

    // Single-bit flip in frame header magic -> error.
    {
      const auto bad = dir.path() / "bad_header_magic.rtree";
      std::filesystem::copy_file(p, bad);
      FlipFileBit(bad, 2);
      EXPECT_FALSE(SpatialSegment::LoadFromFile(bad).ok());
    }

    // Truncated file -> error.
    {
      const auto trunc = dir.path() / "trunc.rtree";
      std::filesystem::copy_file(p, trunc);
      std::filesystem::resize_file(trunc,
                                   static_cast<uintmax_t>(file_size - 17));
      EXPECT_FALSE(SpatialSegment::LoadFromFile(trunc).ok());
    }

    // Crafted file with valid XXH3 checksum but corrupted non-monotonic
    // pk_offsets -> error (no OOB read).
    {
      const auto crafted = dir.path() / "crafted_offsets.rtree";
      std::filesystem::copy_file(p, crafted);
      std::string bytes;
      {
        std::ifstream ifs(crafted, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(ifs),
                     std::istreambuf_iterator<char>());
      }
      const size_t offsets_pos =
          spatial_format::kRtreeHeaderBytes +
          orig->tree().node_count() * sizeof(StrTreeNode) +
          orig->tree().item_count() * sizeof(StrTreeItem);
      // Set pk_offsets[1] > pk_offsets[2] while keeping endpoint equal.
      binary_codec::EncodeU32Le(999999u, bytes.data() + offsets_pos + 4u);
      const size_t trailer_pos =
          bytes.size() - spatial_format::kRtreeTrailerBytes;
      const uint64_t new_crc =
          HashBytes64(std::string_view(bytes.data(), trailer_pos));
      binary_codec::EncodeU64Le(new_crc, bytes.data() + trailer_pos);
      {
        std::ofstream ofs(crafted, std::ios::binary | std::ios::trunc);
        ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      }
      EXPECT_FALSE(SpatialSegment::LoadFromFile(crafted).ok());
    }
  }

  // 4. SpatialManifest atomic write, load, and corruption rejection.
  {
    const auto mdir = dir.path() / "manifest_dir";
    SpatialManifest man;
    man.applied_ts = 123456;
    man.min_visible_snapshot_ts = 98765;
    man.active_gen = 9;
    man.item_count = 5000;
    man.empty_count = 7;
    man.tree_filename = "tree_9.rtree";

    ASSERT_TRUE(WriteSpatialManifestAtomic(mdir, man).ok());
    auto loaded = LoadSpatialManifest(mdir);
    ASSERT_TRUE(loaded.ok()) << loaded.status().message();
    EXPECT_EQ(loaded.value(), man);
    EXPECT_EQ(loaded.value().min_visible_snapshot_ts, 98765u);

    // Bit flip in manifest -> error.
    const auto mpath = mdir / "manifest.bin";
    FlipFileBit(mpath, 16);
    EXPECT_FALSE(LoadSpatialManifest(mdir).ok());

    // Truncated manifest -> error.
    std::filesystem::resize_file(mpath, 20);
    EXPECT_FALSE(LoadSpatialManifest(mdir).ok());
  }
}

TEST(SpatialIndexTest, DeltaStoreMultiVersionChainsAndPruning) {
  SpatialDeltaStore delta;
  EXPECT_TRUE(delta.Empty());
  EXPECT_EQ(delta.KeyCount(), 0u);
  EXPECT_EQ(delta.VersionCount(), 0u);

  // pk_1 lifecycle: ts=10 PUT(4326) -> ts=20 PUT(4326) -> ts=30 EMPTY(4326)
  // -> ts=40 NULL -> ts=50 DELETE.
  delta.ApplyPut("pk_1", 10, 4326, BBox2D{0, 0, 1, 1});
  delta.ApplyPut("pk_1", 20, 4326, BBox2D{10, 10, 12, 12});
  delta.ApplyEmpty("pk_1", 30, 4326);
  delta.ApplyNull("pk_1", 40);
  delta.ApplyDelete("pk_1", 50);

  // Idempotent duplicate commit_ts overwrite.
  delta.ApplyPut("pk_1", 20, 4326, BBox2D{20, 20, 22, 22});

  // pk_2 introduced at ts=25 with outlier SRID 3857.
  delta.ApplyPut("pk_2", 25, 3857, BBox2D{100, 100, 101, 101});

  EXPECT_EQ(delta.KeyCount(), 2u);
  EXPECT_EQ(delta.VersionCount(), 6u);
  EXPECT_GT(delta.EstimatedMemoryBytes(), 0u);

  EXPECT_EQ(delta.ResolveVisible("pk_1", 5), nullptr);

  const auto* v15 = delta.ResolveVisible("pk_1", 15);
  ASSERT_NE(v15, nullptr);
  EXPECT_EQ(v15->op, SpatialDeltaOp::PUT);
  EXPECT_EQ(v15->srid, 4326);
  EXPECT_EQ(v15->bbox, (BBox2D{0, 0, 1, 1}));

  const auto* v22 = delta.ResolveVisible("pk_1", 22);
  ASSERT_NE(v22, nullptr);
  EXPECT_EQ(v22->op, SpatialDeltaOp::PUT);
  EXPECT_EQ(v22->bbox, (BBox2D{20, 20, 22, 22}));

  const auto* v35 = delta.ResolveVisible("pk_1", 35);
  ASSERT_NE(v35, nullptr);
  EXPECT_EQ(v35->op, SpatialDeltaOp::EMPTY_VAL);
  EXPECT_EQ(v35->srid, 4326);

  const auto* v45 = delta.ResolveVisible("pk_1", 45);
  ASSERT_NE(v45, nullptr);
  EXPECT_EQ(v45->op, SpatialDeltaOp::NULL_VAL);

  const auto* v55 = delta.ResolveVisible("pk_1", 55);
  ASSERT_NE(v55, nullptr);
  EXPECT_EQ(v55->op, SpatialDeltaOp::DELETE_ROW);

  // Snapshot visibility checks.
  {
    std::vector<SpatialDeltaLiveEntry> live;
    SpatialDeltaPkSet superseded;
    bool has_empty = false;
    int32_t srid = 0;
    BBox2D extent = EmptySpatialBBox();

    // At ts=20: only pk_1 PUT(4326) is visible.
    delta.CollectVisibleSnapshot(20, &live, &superseded, &has_empty, &srid,
                                 &extent);
    ASSERT_EQ(live.size(), 1u);
    EXPECT_EQ(live[0].logical_pk, "pk_1");
    EXPECT_EQ(live[0].bbox, (BBox2D{20, 20, 22, 22}));
    EXPECT_FALSE(has_empty);
    EXPECT_EQ(srid, 4326);
    EXPECT_EQ(extent, (BBox2D{20, 20, 22, 22}));
    EXPECT_TRUE(superseded.contains("pk_1"));
    EXPECT_FALSE(superseded.contains("pk_2"));

    // At ts=30: pk_1 is EMPTY(4326) and pk_2 is PUT(3857) -> mixed SRID -1.
    delta.CollectVisibleSnapshot(30, &live, &superseded, &has_empty, &srid,
                                 &extent);
    ASSERT_EQ(live.size(), 1u);
    EXPECT_EQ(live[0].logical_pk, "pk_2");
    EXPECT_TRUE(has_empty);
    EXPECT_EQ(srid, -1);
    EXPECT_EQ(extent, (BBox2D{100, 100, 101, 101}));
    EXPECT_TRUE(superseded.contains("pk_1"));
    EXPECT_TRUE(superseded.contains("pk_2"));

    // At ts=50: pk_1 is DELETE_ROW, pk_2 is PUT(3857) -> homogeneous 3857.
    delta.CollectVisibleSnapshot(50, &live, &superseded, &has_empty, &srid,
                                 &extent);
    ASSERT_EQ(live.size(), 1u);
    EXPECT_EQ(live[0].logical_pk, "pk_2");
    EXPECT_FALSE(has_empty);
    EXPECT_EQ(srid, 3857);
    EXPECT_TRUE(superseded.contains("pk_1"));
  }

  EXPECT_FALSE(delta.HasMutationUpTo(9));
  EXPECT_TRUE(delta.HasMutationUpTo(10));
  EXPECT_TRUE(delta.HasMutationUpTo(25));
  EXPECT_TRUE(delta.HasMutationUpTo(30));

  const auto snap25 = delta.SnapshotLatestUpTo(25);
  EXPECT_EQ(snap25.size(), 2u);

  // Prune <= 30: preserves pk_1@40 and pk_1@50; removes pk_2@25 completely.
  delta.PruneAtOrBelow(30);
  EXPECT_EQ(delta.KeyCount(), 1u);
  EXPECT_EQ(delta.VersionCount(), 2u);
  EXPECT_EQ(delta.ResolveVisible("pk_1", 35), nullptr);
  ASSERT_NE(delta.ResolveVisible("pk_1", 40), nullptr);
  EXPECT_EQ(delta.ResolveVisible("pk_1", 40)->op, SpatialDeltaOp::NULL_VAL);
  EXPECT_EQ(delta.ResolveVisible("pk_2", 100), nullptr);

  // Explicit noexcept move construction & move assignment zero source counters.
  const size_t expected_keys = delta.KeyCount();
  const size_t expected_versions = delta.VersionCount();
  const uint64_t expected_bytes = delta.EstimatedMemoryBytes();
  ASSERT_GT(expected_versions, 0u);
  ASSERT_GT(expected_bytes, 0u);

  SpatialDeltaStore moved(std::move(delta));
  EXPECT_EQ(moved.KeyCount(), expected_keys);
  EXPECT_EQ(moved.VersionCount(), expected_versions);
  EXPECT_EQ(moved.EstimatedMemoryBytes(), expected_bytes);
  EXPECT_TRUE(delta.Empty());
  EXPECT_EQ(delta.KeyCount(), 0u);
  EXPECT_EQ(delta.VersionCount(), 0u);
  EXPECT_EQ(delta.EstimatedMemoryBytes(), 0u);

  SpatialDeltaStore assigned;
  assigned.ApplyPut("temp_pk", 1, 4326, BBox2D{0, 0, 1, 1});
  assigned = std::move(moved);
  EXPECT_EQ(assigned.KeyCount(), expected_keys);
  EXPECT_EQ(assigned.VersionCount(), expected_versions);
  EXPECT_EQ(assigned.EstimatedMemoryBytes(), expected_bytes);
  EXPECT_TRUE(moved.Empty());
  EXPECT_EQ(moved.KeyCount(), 0u);
  EXPECT_EQ(moved.VersionCount(), 0u);
  EXPECT_EQ(moved.EstimatedMemoryBytes(), 0u);
}

TEST(SpatialIndexTest, MvccCompactionPreservesActiveSnapshotAndNewerDeltas) {
  ScopedTempDir dir("rocksql_spatial_mvcc_compact");
  RootMemoryPool pool(/*max_query_memory_bytes=*/0);
  auto tbl = MakeSpatialTable();
  auto idx_entry = MakeSpatialIndexEntry();

  // Base segment at ts=10: pk_1 at (0,0), pk_2 at (10,10), homogeneous SRID 4326.
  std::vector<SpatialSegmentEntry> init_entries = {
      SpatialSegmentEntry{"pk_1", BBox2D{0, 0, 1, 1}},
      SpatialSegmentEntry{"pk_2", BBox2D{10, 10, 11, 11}},
  };
  auto seg_res = SpatialSegment::BuildFromEntries(16, init_entries, 0, 4326);
  ASSERT_TRUE(seg_res.ok());
  ASSERT_TRUE(seg_res.value()->SaveToFile(dir.path() / "tree_1.rtree").ok());

  SpatialIndex sidx(tbl, idx_entry, dir.path(), &pool, seg_res.value(),
                    /*initial_applied_ts=*/10, /*initial_gen=*/1,
                    seg_res.value()->EstimatedMemoryBytes(),
                    ChangeStream::Subscription{});

  auto apply_point = [&](std::string pk, uint64_t ts, double x, double y) {
    ChangeEvent ev;
    ev.table_id = tbl->table_id;
    ev.commit_ts = ts;
    ev.op = ChangeOp::PUT;
    ev.logical_pk = std::move(pk);
    const std::vector<Value> row = {Value::MakeInt4(1),
                                    MakePointGeom(x, y, 4326)};
    ev.row_payload = RowCodec::EncodeLiveRow(1, row);
    ASSERT_TRUE(sidx.ApplySingleEvent(ev).ok());
  };

  // ts=20: update pk_1 -> (2, 2).
  apply_point("pk_1", 20, 2.0, 2.0);
  sidx.AdvanceVisibleTs(20);

  // ts=30: update pk_1 -> (5, 5), delete pk_2, insert pk_3 -> (20, 20).
  apply_point("pk_1", 30, 5.0, 5.0);
  {
    ChangeEvent del_ev;
    del_ev.table_id = tbl->table_id;
    del_ev.commit_ts = 30;
    del_ev.op = ChangeOp::DELETE;
    del_ev.logical_pk = "pk_2";
    ASSERT_TRUE(sidx.ApplySingleEvent(del_ev).ok());
  }
  apply_point("pk_3", 30, 20.0, 20.0);
  sidx.AdvanceVisibleTs(30);

  // Background compaction at compact_ts=20 (simulating active REPEATABLE READ
  // snapshot at read_ts=20), with advance_min_visible_snapshot = false.
  ASSERT_FALSE(sidx.NeedsExactRocksRebuildForCompaction(20));
  ASSERT_TRUE(sidx.CompactAndCheckpoint(/*compact_ts=*/20,
                                        /*advance_min_visible_snapshot=*/false)
                  .ok());
  EXPECT_EQ(sidx.applied_ts(), 20u);
  EXPECT_EQ(sidx.active_gen(), 2u);
  EXPECT_EQ(sidx.min_visible_snapshot_ts(), 0u);
  EXPECT_FALSE(std::filesystem::exists(dir.path() / "tree_1.rtree"));
  EXPECT_TRUE(std::filesystem::exists(dir.path() / "tree_2.rtree"));
  EXPECT_TRUE(std::filesystem::exists(dir.path() / "manifest.bin"));

  // Snapshot at read_ts == 20 MUST remain valid and see pk_1@(2,2) + pk_2@(10,10).
  {
    SpatialSearchSnapshot snap20;
    ASSERT_TRUE(sidx.SnapshotForSearch(20, &snap20));
    EXPECT_TRUE(snap20.delta_entries.empty());
    EXPECT_TRUE(snap20.superseded_pks.empty());
    EXPECT_EQ(snap20.segment->item_count(), 2u);
    EXPECT_EQ(snap20.snapshot_uniform_srid, 4326);
    EXPECT_FALSE(snap20.has_empty_rows);

    std::vector<uint64_t> ids;
    snap20.segment->tree().QueryBBox(BBox2D{1.5, 1.5, 2.5, 2.5},
                                     [&](uint64_t id) { ids.push_back(id); });
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(snap20.segment->GetPk(ids[0]), "pk_1");
  }

  // Snapshot at read_ts == 30 MUST see newer concurrent deltas > compact_ts!
  {
    SpatialSearchSnapshot snap30;
    ASSERT_TRUE(sidx.SnapshotForSearch(30, &snap30));
    EXPECT_TRUE(snap30.superseded_pks.contains("pk_1"));
    EXPECT_TRUE(snap30.superseded_pks.contains("pk_2"));
    EXPECT_TRUE(snap30.superseded_pks.contains("pk_3"));
    ASSERT_EQ(snap30.delta_entries.size(), 2u);
    EXPECT_EQ(snap30.delta_entries[0].logical_pk, "pk_1");
    EXPECT_EQ(snap30.delta_entries[0].bbox, (BBox2D{5, 5, 5, 5}));
    EXPECT_EQ(snap30.delta_entries[1].logical_pk, "pk_3");
    EXPECT_EQ(snap30.delta_entries[1].bbox, (BBox2D{20, 20, 20, 20}));
  }

  // Forced flush up to 30 with advance_min_visible_snapshot = true bumps
  // min_visible_snapshot_ts_ so older snapshots return false.
  ASSERT_TRUE(sidx.CompactAndCheckpoint(/*compact_ts=*/30,
                                        /*advance_min_visible_snapshot=*/true)
                  .ok());
  EXPECT_EQ(sidx.applied_ts(), 30u);
  EXPECT_EQ(sidx.min_visible_snapshot_ts(), 30u);
  EXPECT_EQ(sidx.active_gen(), 3u);
  EXPECT_FALSE(std::filesystem::exists(dir.path() / "tree_2.rtree"));
  EXPECT_TRUE(std::filesystem::exists(dir.path() / "tree_3.rtree"));

  {
    SpatialSearchSnapshot old_snap;
    EXPECT_FALSE(sidx.SnapshotForSearch(20, &old_snap));

    SpatialSearchSnapshot snap30;
    ASSERT_TRUE(sidx.SnapshotForSearch(30, &snap30));
    EXPECT_TRUE(snap30.delta_entries.empty());
    EXPECT_TRUE(snap30.superseded_pks.empty());
    EXPECT_EQ(snap30.segment->item_count(), 2u);
    EXPECT_EQ(snap30.snapshot_uniform_srid, 4326);
  }
}

TEST(SpatialIndexTest, ExactRocksRebuildTriggerRestoresEmptyAndSrid) {
  ScopedTempDir dir("rocksql_spatial_exact_rebuild");
  RootMemoryPool pool(/*max_query_memory_bytes=*/0);
  auto tbl = MakeSpatialTable();
  auto idx_entry = MakeSpatialIndexEntry();

  // Base segment has empty_count=1 and mixed uniform_srid=-1.
  std::vector<SpatialSegmentEntry> dirty_entries = {
      SpatialSegmentEntry{"pk_good", BBox2D{1, 1, 2, 2}},
      SpatialSegmentEntry{"pk_outlier", BBox2D{99, 99, 100, 100}},
  };
  auto dirty_seg =
      SpatialSegment::BuildFromEntries(16, dirty_entries, /*empty_count=*/1,
                                       /*uniform_srid=*/-1);
  ASSERT_TRUE(dirty_seg.ok());

  SpatialIndex sidx(tbl, idx_entry, dir.path(), &pool, dirty_seg.value(),
                    /*initial_applied_ts=*/10, /*initial_gen=*/1,
                    dirty_seg.value()->EstimatedMemoryBytes(),
                    ChangeStream::Subscription{});

  // Before any mutations <= compact_ts, no exact rebuild needed.
  EXPECT_FALSE(sidx.NeedsExactRocksRebuildForCompaction(10));

  // Delete the EMPTY row and outlier row at ts=20.
  for (const char* pk : {"pk_empty", "pk_outlier"}) {
    ChangeEvent del_ev;
    del_ev.table_id = tbl->table_id;
    del_ev.commit_ts = 20;
    del_ev.op = ChangeOp::DELETE;
    del_ev.logical_pk = pk;
    ASSERT_TRUE(sidx.ApplySingleEvent(del_ev).ok());
  }
  sidx.AdvanceVisibleTs(20);

  EXPECT_FALSE(sidx.NeedsExactRocksRebuildForCompaction(15));
  EXPECT_TRUE(sidx.NeedsExactRocksRebuildForCompaction(20));

  // Exact rebuilt segment passed by manager restores empty_count=0 and
  // uniform_srid=4326.
  std::vector<SpatialSegmentEntry> clean_entries = {
      SpatialSegmentEntry{"pk_good", BBox2D{1, 1, 2, 2}},
  };
  auto exact_seg =
      SpatialSegment::BuildFromEntries(16, clean_entries, /*empty_count=*/0,
                                       /*uniform_srid=*/4326);
  ASSERT_TRUE(exact_seg.ok());

  ASSERT_TRUE(sidx.CompactAndCheckpoint(20, true, exact_seg.value()).ok());

  SpatialSearchSnapshot snap;
  ASSERT_TRUE(sidx.SnapshotForSearch(20, &snap));
  EXPECT_FALSE(snap.has_empty_rows);
  EXPECT_EQ(snap.snapshot_uniform_srid, 4326);
  EXPECT_EQ(snap.segment->item_count(), 1u);
  EXPECT_EQ(snap.segment->empty_count(), 0u);
  EXPECT_FALSE(sidx.NeedsExactRocksRebuildForCompaction(25));
}

TEST(SpatialIndexTest, ApplySingleEventInlineAndToastedPolygons) {
  ScopedTempDir db_dir("rocksql_spatial_toast_db");
  ScopedTempDir art_dir("rocksql_spatial_toast_art");

  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(db_dir.path().string(), opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();
  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);

  auto tbl = MakeSpatialTable(/*table_id=*/55);
  auto idx_entry = MakeSpatialIndexEntry(/*index_id=*/505, /*table_id=*/55,
                                         /*artifact_id=*/606);

  RootMemoryPool pool(/*max_query_memory_bytes=*/0);
  auto init_seg = SpatialSegment::BuildFromEntries(16, {}, 0, 0).value();
  ASSERT_TRUE(pool.ReserveSpatialIndex(init_seg->EstimatedMemoryBytes()));
  SpatialIndex sidx(tbl, idx_entry, art_dir.path(), &pool, init_seg,
                    /*initial_applied_ts=*/1, /*initial_gen=*/1,
                    init_seg->EstimatedMemoryBytes(),
                    ChangeStream::Subscription{});

  // 1. Large >16 KB polygon externalized via TOAST into `cf_blob`.
  const Value large_poly =
      MakeLargePolygonGeom(/*vertices=*/1100, /*srid=*/4326);
  ASSERT_GT(large_poly.GetGeometryBytes().size(), 16u * 1024u);

  const uint32_t col_ids[] = {1, 2};
  const std::vector<Value> row_vals = {Value::MakeInt4(1), large_poly};
  ToastStorageOptions toast_opts;
  toast_opts.toast_threshold = 4096;
  toast_opts.compression = ToastCompression::ZSTD;

  auto enc_res = ToastCodec::EncodeRowWithToast(
      /*schema_version=*/1, tbl->table_id, col_ids, row_vals, toast_opts,
      engine.get());
  ASSERT_TRUE(enc_res.ok()) << enc_res.status().message();
  ASSERT_TRUE(RowCodec::HasToastMeta(enc_res.value().encoded_row));
  ASSERT_EQ(enc_res.value().new_blobs.size(), 1u);

  const Value pk1[] = {Value::MakeInt4(1)};
  const std::string row_key1 =
      KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk1);
  uint64_t commit_ts1 = 0;
  {
    auto txn = txn_mgr.Begin();
    ASSERT_TRUE(txn->BufferPut(row_key1, enc_res.value().encoded_row,
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(txn->BufferPut(enc_res.value().new_blobs[0].first,
                               enc_res.value().new_blobs[0].second,
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());
    commit_ts1 = txn_mgr.CurrentTimestamp();
  }

  ChangeEvent toast_ev;
  toast_ev.table_id = tbl->table_id;
  toast_ev.commit_ts = commit_ts1;
  toast_ev.op = ChangeOp::PUT;
  toast_ev.logical_pk = row_key1.substr(6);
  toast_ev.row_payload = enc_res.value().encoded_row;

  // ApplySingleEvent must NOT advance visible_ts_ before AdvanceVisibleTs.
  ASSERT_TRUE(sidx.ApplySingleEvent(toast_ev, engine.get()).ok());
  EXPECT_EQ(sidx.visible_ts(), 1u);

  // Also apply inline EMPTY and NULL events.
  {
    ChangeEvent empty_ev;
    empty_ev.table_id = tbl->table_id;
    empty_ev.commit_ts = commit_ts1 + 1u;
    empty_ev.op = ChangeOp::PUT;
    empty_ev.logical_pk = "pk_empty";
    const std::vector<Value> r = {Value::MakeInt4(2), MakeEmptyPointGeom(4326)};
    empty_ev.row_payload = RowCodec::EncodeLiveRow(1, r);
    ASSERT_TRUE(sidx.ApplySingleEvent(empty_ev, engine.get()).ok());
  }
  {
    ChangeEvent null_ev;
    null_ev.table_id = tbl->table_id;
    null_ev.commit_ts = commit_ts1 + 2u;
    null_ev.op = ChangeOp::PUT;
    null_ev.logical_pk = "pk_null";
    const std::vector<Value> r = {
        Value::MakeInt4(3),
        Value::Null(LogicalType::Geometry(GeometrySubtype::ANY, 0))};
    null_ev.row_payload = RowCodec::EncodeLiveRow(1, r);
    ASSERT_TRUE(sidx.ApplySingleEvent(null_ev, engine.get()).ok());
  }

  sidx.AdvanceVisibleTs(commit_ts1 + 2u);
  EXPECT_EQ(sidx.visible_ts(), commit_ts1 + 2u);

  // Verify delta_ holds ONLY 32B BBox + 4B SRID (not the >16 KB WKB!).
  EXPECT_LT(sidx.tracked_bytes(), 1024u);

  auto expected_hdr = geometry_codec::ReadHeader(large_poly.GetGeometryBytes());
  ASSERT_TRUE(expected_hdr.ok());

  SpatialSearchSnapshot snap;
  ASSERT_TRUE(sidx.SnapshotForSearch(commit_ts1 + 2u, &snap));
  ASSERT_EQ(snap.delta_entries.size(), 1u);
  EXPECT_EQ(snap.delta_entries[0].logical_pk, toast_ev.logical_pk);
  EXPECT_EQ(snap.delta_entries[0].srid, 4326);
  EXPECT_EQ(snap.delta_entries[0].bbox, expected_hdr.value().bbox);
  EXPECT_TRUE(snap.has_empty_rows);
  EXPECT_EQ(snap.snapshot_uniform_srid, 4326);
  EXPECT_TRUE(snap.superseded_pks.contains("pk_null"));
  EXPECT_TRUE(snap.superseded_pks.contains("pk_empty"));

  // Missing/GC-reclaimed TOAST blob (real blob retired via `Delete` +
  // `ReclaimRetiredBlobs`) must return a clean missing-blob error so the sync
  // driver can trigger `RESYNC_REQUIRED` snapshot rebuild.
  {
    {
      auto del_txn = txn_mgr.Begin();
      ASSERT_TRUE(
          del_txn->BufferDelete(enc_res.value().new_blobs[0].first).ok());
      ASSERT_TRUE(del_txn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr.Commit(del_txn.get()).ok());
    }
    auto reclaimed = engine->ReclaimRetiredBlobs(txn_mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value(), 1u);

    ChangeEvent stale_toast_ev = toast_ev;
    stale_toast_ev.commit_ts = commit_ts1;
    stale_toast_ev.logical_pk = "pk_stale_toast";
    const Status st = sidx.ApplySingleEvent(stale_toast_ev, engine.get());
    EXPECT_FALSE(st.ok());
    EXPECT_TRUE(ToastCodec::IsMissingBlobError(st)) << st.message();
  }

  // TRUNCATE resets segment & delta cleanly and advances min_visible_snapshot_ts_.
  {
    const uint64_t trunc_ts = commit_ts1 + 6u;
    ChangeEvent trunc_ev;
    trunc_ev.table_id = tbl->table_id;
    trunc_ev.commit_ts = trunc_ts;
    trunc_ev.op = ChangeOp::TRUNCATE;
    ASSERT_TRUE(sidx.ApplySingleEvent(trunc_ev, engine.get()).ok());
    sidx.AdvanceVisibleTs(trunc_ts);

    EXPECT_GE(sidx.min_visible_snapshot_ts(), trunc_ts);
    SpatialSearchSnapshot pre_trunc;
    EXPECT_FALSE(sidx.SnapshotForSearch(commit_ts1 + 2u, &pre_trunc));
    EXPECT_FALSE(sidx.SnapshotForSearch(trunc_ts - 1u, &pre_trunc));

    SpatialSearchSnapshot after_trunc;
    ASSERT_TRUE(sidx.SnapshotForSearch(trunc_ts, &after_trunc));
    EXPECT_EQ(after_trunc.segment->item_count(), 0u);
    EXPECT_TRUE(after_trunc.delta_entries.empty());
    EXPECT_FALSE(after_trunc.has_empty_rows);
    EXPECT_EQ(after_trunc.snapshot_uniform_srid, 0);
  }
}

TEST(SpatialIndexTest, ResidencyMemoryPoolWaitAndTelemetry) {
  ScopedTempDir dir("rocksql_spatial_residency");
  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  auto tbl = MakeSpatialTable();
  auto idx_entry = MakeSpatialIndexEntry();

  std::vector<SpatialSegmentEntry> entries = {
      SpatialSegmentEntry{"pk_1", BBox2D{1, 2, 3, 4}},
  };
  auto seg = SpatialSegment::BuildFromEntries(16, entries, 1, 4326).value();
  const uint64_t seg_bytes = seg->EstimatedMemoryBytes();
  ASSERT_TRUE(pool.ReserveSpatialIndex(seg_bytes));

  auto sidx = std::make_unique<SpatialIndex>(
      tbl, idx_entry, dir.path(), &pool, seg, /*initial_applied_ts=*/10,
      /*initial_gen=*/1, seg_bytes, ChangeStream::Subscription{});
  EXPECT_EQ(pool.SpatialIndexBytes(), seg_bytes);
  EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);

  // Dirty index refuses EvictIfClean().
  {
    ChangeEvent ev;
    ev.table_id = tbl->table_id;
    ev.commit_ts = 20;
    ev.op = ChangeOp::PUT;
    ev.logical_pk = "pk_2";
    const std::vector<Value> r = {Value::MakeInt4(2),
                                  MakePointGeom(5, 6, 4326)};
    ev.row_payload = RowCodec::EncodeLiveRow(1, r);
    ASSERT_TRUE(sidx->ApplySingleEvent(ev).ok());
    sidx->AdvanceVisibleTs(20);
    EXPECT_TRUE(sidx->IsDirty());
    EXPECT_FALSE(sidx->EvictIfClean());
  }

  // Telemetry snapshot checks all 19 fields.
  {
    const SpatialIndexTelemetryRow row = sidx->BuildTelemetryRow(25);
    EXPECT_EQ(row.table_id, tbl->table_id);
    EXPECT_EQ(row.index_id, idx_entry.index_id);
    EXPECT_EQ(row.schema_name, "public");
    EXPECT_EQ(row.table_name, "geo_items");
    EXPECT_EQ(row.index_name, "idx_geo_items_geom");
    EXPECT_EQ(row.artifact_id, idx_entry.sidecar_artifact_id);
    EXPECT_EQ(row.state, "READY");
    EXPECT_EQ(row.opclass, "gist_geometry_ops_2d");
    EXPECT_EQ(row.node_capacity, 16u);
    EXPECT_EQ(row.applied_ts, 10u);
    EXPECT_EQ(row.visible_ts, 20u);
    EXPECT_EQ(row.lag_ts, 5u);
    EXPECT_EQ(row.live_items, 1u);
    EXPECT_EQ(row.empty_items, 1u);
    EXPECT_EQ(row.delta_versions, 1u);
    EXPECT_EQ(row.index_bytes, sidx->tracked_bytes());
    EXPECT_EQ(row.uniform_srid, 4326);
    EXPECT_EQ(row.compaction_count, 0u);
    EXPECT_EQ(row.reload_count, 0u);
  }

  // Checkpoint makes index clean, so EvictIfClean succeeds and releases 100% RAM.
  ASSERT_TRUE(sidx->CompactAndCheckpoint(20, false).ok());
  EXPECT_FALSE(sidx->IsDirty());
  EXPECT_TRUE(sidx->EvictIfClean());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
  EXPECT_EQ(sidx->tracked_bytes(), 0u);

  SpatialSearchSnapshot snap;
  EXPECT_FALSE(sidx->SnapshotForSearch(20, &snap));

  // Single-flight BeginReload + FinishReload restores READY & increments reload_count.
  uint64_t reload_epoch = 0;
  ASSERT_TRUE(sidx->BeginReload(&reload_epoch));
  EXPECT_EQ(sidx->state(), SidecarResidencyState::RELOADING);
  EXPECT_FALSE(sidx->EvictIfClean());  // Cannot clobber RELOADING.

  ASSERT_TRUE(pool.ReserveSpatialIndex(seg_bytes));
  ASSERT_TRUE(sidx->FinishReload(reload_epoch, seg, SpatialDeltaStore{}, 20, 20,
                                 2, seg_bytes, 0, ChangeStream::Subscription{},
                                 0));
  EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
  EXPECT_EQ(sidx->reload_count(), 1u);
  EXPECT_EQ(pool.SpatialIndexBytes(), seg_bytes);
  EXPECT_TRUE(sidx->SnapshotForSearch(20, &snap));

  // WaitForVisibleTs wake-up and cancellation.
  std::atomic<bool> cancel{false};
  EXPECT_TRUE(sidx->WaitForVisibleTs(20, 50, nullptr, &cancel).value());
  EXPECT_FALSE(sidx->WaitForVisibleTs(100, 0, nullptr, &cancel).value());
  cancel.store(true, std::memory_order_release);
  EXPECT_FALSE(sidx->WaitForVisibleTs(100, 50, nullptr, &cancel).ok());

  cancel.store(false, std::memory_order_release);
  std::thread waker([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    sidx->AdvanceVisibleTs(50);
  });
  auto wait_ok = sidx->WaitForVisibleTs(50, 2000, nullptr, &cancel);
  waker.join();
  ASSERT_TRUE(wait_ok.ok()) << wait_ok.status().message();
  EXPECT_TRUE(wait_ok.value());

  // Dropping state refuses resurrection on FinishReload and frees bytes.
  EXPECT_TRUE(sidx->MarkResyncing());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::RESYNCING);
  sidx->MarkDropping();
  EXPECT_TRUE(sidx->is_dropping());
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);

  ASSERT_TRUE(pool.ReserveSpatialIndex(seg_bytes));
  EXPECT_FALSE(sidx->FinishReload(reload_epoch + 1u, seg, SpatialDeltaStore{},
                                  20, 20, 3, seg_bytes, 0,
                                  ChangeStream::Subscription{}, 0));
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);

  sidx.reset();
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
}

TEST(SpatialIndexTest, ResyncContractUnderCallerSyncMutex) {
  ScopedTempDir dir("rocksql_spatial_resync_contract");
  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  auto tbl = MakeSpatialTable();
  auto idx_entry = MakeSpatialIndexEntry();

  std::vector<SpatialSegmentEntry> entries1 = {
      SpatialSegmentEntry{"pk_1", BBox2D{1, 2, 3, 4}},
  };
  auto seg1 = SpatialSegment::BuildFromEntries(16, entries1, 0, 4326).value();
  const uint64_t seg1_bytes = seg1->EstimatedMemoryBytes();
  ASSERT_TRUE(pool.ReserveSpatialIndex(seg1_bytes));

  auto sidx = std::make_unique<SpatialIndex>(
      tbl, idx_entry, dir.path(), &pool, seg1, /*initial_applied_ts=*/10,
      /*initial_gen=*/1, seg1_bytes, ChangeStream::Subscription{});
  ASSERT_EQ(pool.SpatialIndexBytes(), seg1_bytes);

  // Add one delta mutation so aborting resync proves both segment & delta
  // bytes are cleared under caller-held `sync_mutex()`.
  {
    ChangeEvent ev;
    ev.table_id = tbl->table_id;
    ev.commit_ts = 15;
    ev.op = ChangeOp::PUT;
    ev.logical_pk = "pk_2";
    const std::vector<Value> r = {Value::MakeInt4(2),
                                  MakePointGeom(5, 6, 4326)};
    ev.row_payload = RowCodec::EncodeLiveRow(1, r);
    ASSERT_TRUE(sidx->ApplySingleEvent(ev).ok());
    sidx->AdvanceVisibleTs(15);
    ASSERT_TRUE(sidx->IsDirty());
    EXPECT_GT(pool.SpatialIndexBytes(), seg1_bytes);
  }

  // 1. `MarkResyncing` -> `AbortResyncToEvicted` while holding `sync_mutex()`.
  {
    std::lock_guard<std::mutex> slk(sidx->sync_mutex());
    uint64_t abort_epoch = 0;
    ASSERT_TRUE(sidx->MarkResyncing(&abort_epoch));
    EXPECT_EQ(sidx->state(), SidecarResidencyState::RESYNCING);
    sidx->AbortResyncToEvicted(abort_epoch);
  }
  EXPECT_EQ(sidx->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
  EXPECT_EQ(sidx->tracked_bytes(), 0u);

  SpatialSearchSnapshot snap;
  EXPECT_FALSE(sidx->SnapshotForSearch(15, &snap));

  // 2. `EVICTED` -> `MarkResyncing` -> `FinishResync` under `sync_mutex()`.
  std::vector<SpatialSegmentEntry> entries2 = {
      SpatialSegmentEntry{"pk_1", BBox2D{1, 2, 3, 4}},
      SpatialSegmentEntry{"pk_2", BBox2D{5, 6, 7, 8}},
  };
  auto seg2 = SpatialSegment::BuildFromEntries(16, entries2, 0, 4326).value();
  const uint64_t seg2_bytes = seg2->EstimatedMemoryBytes();
  {
    std::lock_guard<std::mutex> slk(sidx->sync_mutex());
    uint64_t resync_epoch = 0;
    ASSERT_TRUE(sidx->MarkResyncing(&resync_epoch));
    EXPECT_EQ(sidx->state(), SidecarResidencyState::RESYNCING);
    ASSERT_TRUE(pool.ReserveSpatialIndex(seg2_bytes));
    ASSERT_TRUE(sidx->FinishResync(resync_epoch, seg2, /*new_applied_ts=*/30,
                                   /*new_gen=*/2, seg2_bytes,
                                   ChangeStream::Subscription{},
                                   /*new_min_visible_snapshot_ts=*/30));
  }
  EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
  EXPECT_EQ(sidx->applied_ts(), 30u);
  EXPECT_EQ(sidx->visible_ts(), 30u);
  EXPECT_EQ(sidx->active_gen(), 2u);
  EXPECT_EQ(sidx->min_visible_snapshot_ts(), 30u);
  EXPECT_FALSE(sidx->IsDirty());
  EXPECT_EQ(pool.SpatialIndexBytes(), seg2_bytes);
  EXPECT_EQ(sidx->tracked_bytes(), seg2_bytes);
  ASSERT_TRUE(sidx->SnapshotForSearch(30, &snap));
  EXPECT_EQ(snap.segment->item_count(), 2u);

  // 3. `READY` -> `MarkResyncing` -> `FinishResync` under `sync_mutex()`,
  // swapping the resident segment and releasing superseded bytes.
  std::vector<SpatialSegmentEntry> entries3 = {
      SpatialSegmentEntry{"pk_1", BBox2D{1, 2, 3, 4}},
      SpatialSegmentEntry{"pk_2", BBox2D{5, 6, 7, 8}},
      SpatialSegmentEntry{"pk_3", BBox2D{9, 10, 11, 12}},
  };
  auto seg3 = SpatialSegment::BuildFromEntries(16, entries3, 0, 4326).value();
  const uint64_t seg3_bytes = seg3->EstimatedMemoryBytes();
  {
    std::lock_guard<std::mutex> slk(sidx->sync_mutex());
    uint64_t resync_epoch2 = 0;
    ASSERT_TRUE(sidx->MarkResyncing(&resync_epoch2));
    ASSERT_TRUE(pool.ReserveSpatialIndex(seg3_bytes));
    ASSERT_TRUE(sidx->FinishResync(resync_epoch2, seg3, /*new_applied_ts=*/40,
                                   /*new_gen=*/3, seg3_bytes,
                                   ChangeStream::Subscription{},
                                   /*new_min_visible_snapshot_ts=*/40));
  }
  EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
  EXPECT_EQ(sidx->active_gen(), 3u);
  EXPECT_EQ(pool.SpatialIndexBytes(), seg3_bytes);
  EXPECT_EQ(sidx->tracked_bytes(), seg3_bytes);

  // 4. Concurrent `MarkDropping()` while caller holds `sync_mutex()` rejects
  // `FinishResync` and releases `new_tracked_bytes` immediately without
  // deadlocking.
  {
    std::unique_lock<std::mutex> slk(sidx->sync_mutex());
    uint64_t drop_epoch = 0;
    ASSERT_TRUE(sidx->MarkResyncing(&drop_epoch));
    std::thread dropper([&]() { sidx->MarkDropping(); });
    while (!sidx->is_dropping()) {
      std::this_thread::yield();
    }

    ASSERT_TRUE(pool.ReserveSpatialIndex(seg2_bytes));
    EXPECT_EQ(pool.SpatialIndexBytes(), seg3_bytes + seg2_bytes);
    EXPECT_FALSE(sidx->FinishResync(drop_epoch, seg2, /*new_applied_ts=*/50,
                                    /*new_gen=*/4, seg2_bytes,
                                    ChangeStream::Subscription{},
                                    /*new_min_visible_snapshot_ts=*/50));
    EXPECT_EQ(pool.SpatialIndexBytes(), seg3_bytes);

    slk.unlock();
    dropper.join();
  }
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
  EXPECT_EQ(sidx->tracked_bytes(), 0u);

  // 5. `ReleaseResidentForResync()` drops old allocation BEFORE reserving the
  // replacement so >50%-of-budget resyncs never double-count or fail budget.
  {
    RootMemoryPool tight_pool(/*max_query_memory_bytes=*/16ULL << 20,
                              /*oltp_shield_bytes=*/4ULL << 20);
    tight_pool.SetSpatialIndexMemoryBudget(seg3_bytes + 64u);
    ASSERT_TRUE(tight_pool.ReserveSpatialIndex(seg3_bytes));

    auto tight_idx = std::make_unique<SpatialIndex>(
        tbl, idx_entry, dir.path(), &tight_pool, seg3, /*initial_applied_ts=*/1,
        /*initial_gen=*/1, seg3_bytes, ChangeStream::Subscription{});
    {
      std::lock_guard<std::mutex> slk(tight_idx->sync_mutex());
      uint64_t ep = 0;
      ASSERT_TRUE(tight_idx->MarkResyncing(&ep));
      EXPECT_EQ(tight_pool.SpatialIndexBytes(), seg3_bytes);

      tight_idx->ReleaseResidentForResync();
      EXPECT_EQ(tight_pool.SpatialIndexBytes(), 0u);
      EXPECT_EQ(tight_idx->tracked_bytes(), 0u);

      ASSERT_TRUE(tight_pool.ReserveSpatialIndex(seg3_bytes));
      EXPECT_TRUE(tight_idx->FinishResync(ep, seg3, /*new_applied_ts=*/50,
                                          /*new_gen=*/2, seg3_bytes,
                                          ChangeStream::Subscription{}, 50));
    }
    EXPECT_EQ(tight_idx->state(), SidecarResidencyState::READY);
    EXPECT_EQ(tight_pool.SpatialIndexBytes(), seg3_bytes);
    EXPECT_EQ(tight_idx->tracked_bytes(), seg3_bytes);
    tight_idx.reset();
    EXPECT_EQ(tight_pool.SpatialIndexBytes(), 0u);
  }

  sidx.reset();
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
}

TEST(SpatialIndexTest, ManagerReviewFixesIoGateTailReplayAndResyncBudget) {
  ScopedTempDir db_dir("rocksql_spatial_mgr_fixes");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(db_dir.path().string(), opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);
  auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
  auto cat = std::move(cat_res).value();

  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  SpatialIndexManager mgr(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr.RecoverOnOpen().ok());

  auto create_tbl = [&](std::string name) {
    CreateTableRequest req;
    req.table_name = std::move(name);
    req.columns = {
        {0, "id", {TypeId::INT4}, false},
        {1, "geom", LogicalType::Geometry(), true},
    };
    req.pk_column_names = {"id"};
    auto txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    EXPECT_NE(txn, nullptr);
    auto res = cat->CreateTableInTxn(req, txn.get());
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(txn->CommitStatement().ok());
    EXPECT_TRUE(txn_mgr.Commit(txn.get(), cat.get()).ok());
    return res.value();
  };

  auto big_tbl = create_tbl("places_big");
  auto sib_tbl = create_tbl("places_sib");

  auto upsert_point = [&](const TableCatalogEntry& tbl, int32_t id, double x,
                          double y, WriteIntent intent) {
    auto txn = txn_mgr.Begin();
    ASSERT_NE(txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key = KeyCodec::EncodeTableLogicalKey(tbl.table_id, pk);
    const std::vector<Value> row = {Value::MakeInt4(id),
                                    MakePointGeom(x, y, 4326)};
    const std::string val = RowCodec::EncodeLiveRow(tbl.schema_version, row);
    ASSERT_TRUE(txn->BufferPut(key, val, intent).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());
  };

  for (int32_t i = 1; i <= 500; ++i) {
    upsert_point(*big_tbl, i, static_cast<double>(i), static_cast<double>(i),
                 WriteIntent::INSERT);
  }
  for (int32_t i = 1; i <= 100; ++i) {
    upsert_point(*sib_tbl, i, static_cast<double>(i), static_cast<double>(i),
                 WriteIntent::INSERT);
  }

  auto create_gist_index = [&](const std::string& tbl_name,
                               const std::string& idx_name) {
    CreateIndexRequest ireq;
    ireq.table_name = tbl_name;
    ireq.index_name = idx_name;
    ireq.key_columns = {{1, false}};
    ireq.access_method = IndexAccessMethod::GIST;
    ireq.sidecar_artifact_id = cat->AllocateSidecarArtifactId().value();
    ireq.am_spec = std::make_shared<SpatialIndexSpec>();
    auto txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    EXPECT_NE(txn, nullptr);
    auto res = cat->CreateIndexInTxn(ireq, txn.get());
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(txn->CommitStatement().ok());
    EXPECT_TRUE(txn_mgr.Commit(txn.get(), cat.get()).ok());
    return ireq.sidecar_artifact_id;
  };

  const uint64_t aid_big = create_gist_index("places_big", "idx_big_geom");
  const uint64_t aid_sib = create_gist_index("places_sib", "idx_sib_geom");
  big_tbl = cat->GetTable("public", "places_big").value();
  sib_tbl = cat->GetTable("public", "places_sib").value();
  ASSERT_EQ(big_tbl->indexes.size(), 1u);
  ASSERT_EQ(sib_tbl->indexes.size(), 1u);
  const IndexCatalogEntry entry_big = big_tbl->indexes[0];
  const IndexCatalogEntry entry_sib = sib_tbl->indexes[0];

  const uint64_t snap_ts = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(big_tbl, entry_big, snap_ts).ok());
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(sib_tbl, entry_sib, snap_ts).ok());

  ChangeStream::Subscription sub_big =
      txn_mgr.change_stream()->Subscribe({big_tbl->table_id});
  ChangeStream::Subscription sub_sib =
      txn_mgr.change_stream()->Subscribe({sib_tbl->table_id});
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(big_tbl, entry_big, std::move(sub_big),
                                        snap_ts, snap_ts)
                  .ok());
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(sib_tbl, entry_sib, std::move(sub_sib),
                                        snap_ts, snap_ts)
                  .ok());

  auto idx_big = mgr.GetIndex(entry_big.index_id);
  auto idx_sib = mgr.GetIndex(entry_sib.index_id);
  ASSERT_NE(idx_big, nullptr);
  ASSERT_NE(idx_sib, nullptr);
  const uint64_t big_bytes = idx_big->tracked_bytes();
  const uint64_t sib_bytes = idx_sib->tracked_bytes();
  ASSERT_GT(big_bytes, sib_bytes * 2u);

  // Fix 3: Cap budget at `big_bytes + sib_bytes + 4096` (< `2*big_bytes`),
  // inject `RESYNC_REQUIRED`, and confirm `idx_big` resyncs WITHOUT self-
  // aborting or evicting healthy `idx_sib`.
  pool.SetSpatialIndexMemoryBudget(big_bytes + sib_bytes + 4096u);
  const uint64_t min_over = txn_mgr.CurrentTimestamp();
  txn_mgr.change_stream()->PublishOversized(min_over, min_over + 1u);
  ASSERT_TRUE(mgr.SyncIndexNow(entry_big.index_id).ok());
  EXPECT_EQ(idx_big->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx_sib->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx_sib->evict_count(), 0u);
  EXPECT_EQ(pool.SpatialIndexBytes(),
            idx_big->tracked_bytes() + idx_sib->tracked_bytes());

  // Fix 1: First recover `idx_sib`'s subscription from the oversized stream
  // reset above, then commit a delta row (`idx_sib->IsDirty() == true`), reclaim
  // its retired artifact dir via `ArtifactIoGate`, and verify `CompactIndex`
  // skips checkpointing cleanly without recreating `si_<aid_sib>`.
  ASSERT_TRUE(mgr.SyncIndexNow(entry_sib.index_id).ok());
  ASSERT_FALSE(idx_sib->IsDirty());
  upsert_point(*sib_tbl, 101, 50.0, 50.0, WriteIntent::INSERT);
  ASSERT_TRUE(mgr.SyncIndexNow(entry_sib.index_id).ok());
  ASSERT_TRUE(idx_sib->IsDirty());
  mgr.ReclaimRetiredArtifact(aid_sib);
  ASSERT_FALSE(std::filesystem::exists(mgr.ArtifactDirPath(aid_sib)));
  ASSERT_TRUE(mgr.CompactIndex(entry_sib.index_id, 0, /*force=*/true).ok());
  EXPECT_FALSE(std::filesystem::exists(mgr.ArtifactDirPath(aid_sib)));
  mgr.OnIndexDropped(entry_sib.index_id);

  // Fix 2: Online backfill with ring-overflow tail replay (`need_tail_replay`)
  // collapses multiple intermediate commits in `(backfill_ts, tail_end]`, so
  // `min_visible_snapshot_ts_` MUST advance to `>= tail_end`.
  pool.SetSpatialIndexMemoryBudget(0);  // Unbounded for third index.
  const uint64_t aid_tail = create_gist_index("places_big", "idx_big_tail");
  big_tbl = cat->GetTable("public", "places_big").value();
  ASSERT_EQ(big_tbl->indexes.size(), 2u);
  const IndexCatalogEntry entry_tail = big_tbl->indexes[1];
  EXPECT_EQ(entry_tail.sidecar_artifact_id, aid_tail);

  ChangeStream::Subscription pre_sub =
      txn_mgr.change_stream()->Subscribe({big_tbl->table_id});
  const uint64_t backfill_read_ts = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(
      mgr.PrebuildIndexSnapshotToDir(big_tbl, entry_tail, backfill_read_ts)
          .ok());

  upsert_point(*big_tbl, 1, 10.0, 10.0, WriteIntent::UPDATE_OR_DELETE);
  const uint64_t mid_commit_ts = txn_mgr.CurrentTimestamp();
  upsert_point(*big_tbl, 1, 20.0, 20.0, WriteIntent::UPDATE_OR_DELETE);
  const uint64_t commit_ts = txn_mgr.CurrentTimestamp();
  txn_mgr.change_stream()->PublishOversized(backfill_read_ts + 1u, commit_ts);

  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(big_tbl, entry_tail, std::move(pre_sub),
                                        backfill_read_ts, commit_ts)
                  .ok());
  auto idx_tail = mgr.GetIndex(entry_tail.index_id);
  ASSERT_NE(idx_tail, nullptr);
  EXPECT_GE(idx_tail->min_visible_snapshot_ts(), commit_ts);

  SpatialSearchSnapshot old_snap;
  EXPECT_FALSE(idx_tail->SnapshotForSearch(backfill_read_ts, &old_snap));
  EXPECT_FALSE(idx_tail->SnapshotForSearch(mid_commit_ts, &old_snap));

  SpatialSearchSnapshot cur_snap;
  ASSERT_TRUE(idx_tail->SnapshotForSearch(commit_ts, &cur_snap));

  // Suppress unused `aid_big` warning and cleanly stop manager before teardown.
  (void)aid_big;
  mgr.Stop();
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
}

TEST(SpatialIndexTest,
     ManifestPersistsMinVisibleWatermarkAcrossRebuildEvictAndReload) {
  ScopedTempDir db_dir("rocksql_spatial_wm_persist");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(db_dir.path().string(), opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);
  auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
  auto cat = std::move(cat_res).value();

  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  SpatialIndexManager mgr(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr.RecoverOnOpen().ok());

  CreateTableRequest req;
  req.table_name = "places_wm";
  req.columns = {
      {0, "id", {TypeId::INT4}, false},
      {1, "geom", LogicalType::Geometry(), true},
  };
  req.pk_column_names = {"id"};
  {
    auto txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(txn, nullptr);
    ASSERT_TRUE(cat->CreateTableInTxn(req, txn.get()).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get(), cat.get()).ok());
  }
  auto tbl = cat->GetTable("public", "places_wm").value();

  auto insert_point = [&](int32_t id, double x, double y) {
    auto txn = txn_mgr.Begin();
    ASSERT_NE(txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key = KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk);
    const std::vector<Value> row = {Value::MakeInt4(id),
                                    MakePointGeom(x, y, 4326)};
    const std::string val = RowCodec::EncodeLiveRow(tbl->schema_version, row);
    ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());
  };

  for (int32_t i = 1; i <= 50; ++i) {
    insert_point(i, static_cast<double>(i), static_cast<double>(i));
  }

  CreateIndexRequest ireq;
  ireq.table_name = "places_wm";
  ireq.index_name = "idx_wm_geom";
  ireq.key_columns = {{1, false}};
  ireq.access_method = IndexAccessMethod::GIST;
  ireq.sidecar_artifact_id = cat->AllocateSidecarArtifactId().value();
  ireq.am_spec = std::make_shared<SpatialIndexSpec>();
  {
    auto txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(txn, nullptr);
    ASSERT_TRUE(cat->CreateIndexInTxn(ireq, txn.get()).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get(), cat.get()).ok());
  }
  tbl = cat->GetTable("public", "places_wm").value();
  ASSERT_EQ(tbl->indexes.size(), 1u);
  const IndexCatalogEntry entry = tbl->indexes[0];
  const uint64_t aid = entry.sidecar_artifact_id;

  const uint64_t ts_init = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl, entry, ts_init).ok());
  ChangeStream::Subscription pre_sub =
      txn_mgr.change_stream()->Subscribe({tbl->table_id});
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl, entry, std::move(pre_sub), ts_init,
                                        ts_init)
                  .ok());

  auto sidx = mgr.GetIndex(entry.index_id);
  ASSERT_NE(sidx, nullptr);
  EXPECT_EQ(sidx->min_visible_snapshot_ts(), ts_init);

  // Commit a delta at ts_mid and confirm older read_ts == ts_mid is readable
  // prior to rebuild.
  insert_point(51, 51.0, 51.0);
  const uint64_t ts_mid = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.SyncIndexNow(entry.index_id).ok());
  {
    SpatialSearchSnapshot snap_mid;
    ASSERT_TRUE(sidx->SnapshotForSearch(ts_mid, &snap_mid));
  }

  // 1. Trigger `RebuildIndexFromCurrentSnapshot` under tight budget so
  //    `manifest.bin` is persisted at `ts_rebuild` and resync aborts to
  //    `EVICTED`. Both in-memory `min_visible_snapshot_ts()` and disk
  //    `manifest.bin` MUST retain `ts_rebuild`.
  insert_point(52, 52.0, 52.0);
  const uint64_t ts_rebuild_min = txn_mgr.CurrentTimestamp();
  txn_mgr.change_stream()->PublishOversized(ts_mid + 1u, ts_rebuild_min);

  pool.SetSpatialIndexMemoryBudget(64u);
  ASSERT_TRUE(mgr.SyncIndexNow(entry.index_id).ok());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::EVICTED);
  EXPECT_GE(sidx->min_visible_snapshot_ts(), ts_rebuild_min);

  auto man_rebuild = LoadSpatialManifest(mgr.ArtifactDirPath(aid));
  ASSERT_TRUE(man_rebuild.ok()) << man_rebuild.status().message();
  EXPECT_GE(man_rebuild.value().applied_ts, ts_rebuild_min);
  EXPECT_EQ(man_rebuild.value().min_visible_snapshot_ts,
            man_rebuild.value().applied_ts);

  // Lift budget and reload: `SnapshotForSearch(ts_mid)` MUST still return
  // false after reload!
  pool.SetSpatialIndexMemoryBudget(0);
  auto res1 = mgr.EnsureResident(entry.index_id, 5000);
  ASSERT_TRUE(res1.ok()) << res1.status().message();
  ASSERT_TRUE(res1.value());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
  EXPECT_GE(sidx->min_visible_snapshot_ts(),
            man_rebuild.value().min_visible_snapshot_ts);
  {
    SpatialSearchSnapshot stale_snap;
    EXPECT_FALSE(sidx->SnapshotForSearch(ts_mid, &stale_snap));
    SpatialSearchSnapshot cur_snap;
    ASSERT_TRUE(
        sidx->SnapshotForSearch(man_rebuild.value().applied_ts, &cur_snap));
    EXPECT_EQ(cur_snap.segment->item_count(), 52u);
  }

  // 2. Now test `ReloadOneIndex` rebuild-then-evict: compact without advancing
  //    `min_visible_snapshot_ts_`, evict cleanly, corrupt `.rtree`, insert row
  //    53 at `ts_53`, and trigger `ReloadOneIndex` under a 64-byte budget.
  insert_point(53, 53.0, 53.0);
  const uint64_t ts_before_reload_rebuild = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.SyncIndexNow(entry.index_id).ok());
  ASSERT_TRUE(mgr.CompactIndex(entry.index_id, 0, /*force=*/false).ok());
  {
    SpatialSearchSnapshot ok_snap;
    ASSERT_TRUE(sidx->SnapshotForSearch(ts_before_reload_rebuild, &ok_snap));
  }
  ASSERT_TRUE(sidx->EvictIfClean());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::EVICTED);

  auto man_pre_corrupt = LoadSpatialManifest(mgr.ArtifactDirPath(aid));
  ASSERT_TRUE(man_pre_corrupt.ok()) << man_pre_corrupt.status().message();
  FlipFileBit(mgr.ArtifactDirPath(aid) / man_pre_corrupt.value().tree_filename,
              24);

  insert_point(54, 54.0, 54.0);
  const uint64_t ts_new = txn_mgr.CurrentTimestamp();
  pool.SetSpatialIndexMemoryBudget(64u);
  auto res2 = mgr.EnsureResident(entry.index_id, 5000);
  ASSERT_TRUE(res2.ok()) << res2.status().message();
  EXPECT_FALSE(res2.value());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::EVICTED);
  EXPECT_GE(sidx->min_visible_snapshot_ts(), ts_new);

  auto man_post_reload_abort = LoadSpatialManifest(mgr.ArtifactDirPath(aid));
  ASSERT_TRUE(man_post_reload_abort.ok())
      << man_post_reload_abort.status().message();
  EXPECT_GE(man_post_reload_abort.value().applied_ts, ts_new);
  EXPECT_GE(man_post_reload_abort.value().min_visible_snapshot_ts, ts_new);

  // Wait past `kReloadFailBackoffNs` (1s), lift budget, and reload: old
  // snapshot `ts_before_reload_rebuild` MUST remain rejected!
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  pool.SetSpatialIndexMemoryBudget(0);
  auto res3 = mgr.EnsureResident(entry.index_id, 5000);
  ASSERT_TRUE(res3.ok()) << res3.status().message();
  ASSERT_TRUE(res3.value());
  EXPECT_EQ(sidx->state(), SidecarResidencyState::READY);
  EXPECT_GE(sidx->min_visible_snapshot_ts(),
            man_post_reload_abort.value().min_visible_snapshot_ts);
  {
    SpatialSearchSnapshot stale_snap;
    EXPECT_FALSE(
        sidx->SnapshotForSearch(ts_before_reload_rebuild, &stale_snap));
    SpatialSearchSnapshot cur_snap;
    ASSERT_TRUE(sidx->SnapshotForSearch(
        man_post_reload_abort.value().applied_ts, &cur_snap));
    EXPECT_EQ(cur_snap.segment->item_count(), 54u);
  }
  mgr.Stop();

  // 3. Reopen via `RecoverOnOpen` with no new commits (`applied_ts ==
  //    recovered_ts`): `RecoverOnOpen` MUST preserve `disk.min_visible_snapshot_ts`
  //    from `manifest.bin` rather than regressing to `created_commit_ts`.
  SpatialIndexManager mgr2(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr2.RecoverOnOpen().ok());
  auto sidx2 = mgr2.GetIndex(entry.index_id);
  ASSERT_NE(sidx2, nullptr);
  EXPECT_GE(sidx2->min_visible_snapshot_ts(),
            man_post_reload_abort.value().min_visible_snapshot_ts);
  {
    SpatialSearchSnapshot stale_snap;
    EXPECT_FALSE(
        sidx2->SnapshotForSearch(ts_before_reload_rebuild, &stale_snap));
    SpatialSearchSnapshot cur_snap;
    ASSERT_TRUE(sidx2->SnapshotForSearch(
        man_post_reload_abort.value().applied_ts, &cur_snap));
    EXPECT_EQ(cur_snap.segment->item_count(), 54u);
  }
  mgr2.Stop();
  EXPECT_EQ(pool.SpatialIndexBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
