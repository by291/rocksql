// =============================================================================
// tests/integration/geometry_sql_test.cpp — End-to-End Stage 1A Spatial Suite
// =============================================================================
//
// End-to-end SQL integration tests verifying Stage 1A `TypeId::GEOMETRY`:
//   1. DDL typmods (`GEOMETRY`, `GEOMETRY(Point, 4326)`, `GEOMETRY(Polygon,
//      4326)`, `GEOMETRY[]`), `GENERATED ALWAYS AS (ST_Point(...)) STORED`,
//      and live `pg_catalog` introspection (`pg_type`, `pg_attribute`,
//      `format_type`).
//   2. Review Focus #3: strict `SQLSTATE 22023` typmod enforcement across
//      `INSERT`, `UPDATE`, `ON CONFLICT DO UPDATE`, `COPY FROM`, `DEFAULT`, and
//      `CAST` (covering both typed `'...'::geometry` and bare untyped string
//      literals), while permitting `NULL` and `'SRID=4326;POINT EMPTY'`.
//   3. Review Focus #5 (RowStore + TOAST): >16 KB 1,051-vertex polygon
//      externalization into `cf_blob`, projection pruning (`toast_fetches=0`),
//      zero-amplification non-geometry `UPDATE` (point-planner & general scan),
//      geometry overwrite + `VACUUM` reclamation, and database reopen
//      persistence.
//   4. Review Focus #5 (PAX Columnar Replica): mixed points, `EMPTY`, `NULL`,
//      and >16 KB TOASTed polygon flushed into PAX segments, plus post-flush
//      updates and reopen, verifying exact RowStore parity on `ColumnarScan`.
//   5. Review Focus #2 & #5 (`COPY`): `COPY TO` / `COPY FROM` round-trips across
//      `TEXT`, `CSV`, and `JSONL` (including JSONL importing EWKB-hex strings,
//      EWKT strings, raw GeoJSON objects, `EMPTY`, `NULL`, and >10 KB polygons).
//   6. Relational interoperability: `GROUP BY`, `DISTINCT`, `ORDER BY`,
//      `ARRAY_AGG`, hash/merge `JOIN`, B-Tree secondary index lookup, and
//      `ANALYZE` statistics (`avg_width`, `ndv`, `null_frac`).
// =============================================================================

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct Point2D {
  double x;
  double y;
};

// Generates a closed valid 2D ring with `num_segments + 1` vertices whose
// varying trig float64 mantissas prevent ZSTD/LZ4 from shrinking canonical
// `RSG1` below `toast_threshold` (at `num_segments = 1050`, `RSG1` is 16,869 B).
std::vector<Point2D> MakeLargePolygonRing(size_t num_segments) {
  constexpr double kTwoPi = 6.28318530717958647692;
  std::vector<Point2D> ring;
  ring.reserve(num_segments + 1);
  for (size_t i = 0; i < num_segments; ++i) {
    const double angle =
        (kTwoPi * static_cast<double>(i)) / static_cast<double>(num_segments);
    const double radius = 10.0 + 0.5 * std::sin(7.0 * angle) +
                          0.001 * static_cast<double>(i % 13);
    ring.push_back(Point2D{radius * std::cos(angle), radius * std::sin(angle)});
  }
  ring.push_back(ring.front());
  return ring;
}

std::string MakeLargePolygonWkt(size_t num_segments) {
  const std::vector<Point2D> ring = MakeLargePolygonRing(num_segments);
  std::string wkt = "POLYGON((";
  for (size_t i = 0; i < ring.size(); ++i) {
    if (i > 0) {
      wkt += ", ";
    }
    wkt += fmt::format("{:.9f} {:.9f}", ring[i].x, ring[i].y);
  }
  wkt += "))";
  return wkt;
}

std::string MakeLargePolygonGeoJson(size_t num_segments) {
  const std::vector<Point2D> ring = MakeLargePolygonRing(num_segments);
  std::string json = R"({"type":"Polygon","coordinates":[[)";
  for (size_t i = 0; i < ring.size(); ++i) {
    if (i > 0) {
      json.push_back(',');
    }
    json += fmt::format("[{:.9f},{:.9f}]", ring[i].x, ring[i].y);
  }
  json += "]]}";
  return json;
}

class GeometrySqlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ = fs::temp_directory_path() /
                fmt::format("rocksql_geom_sql_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
    copy_dir_ = root_dir_ / "copy_sandbox";
    fs::create_directories(copy_dir_);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
  }

  void OpenDb() {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.copy_allowed_dir = copy_dir_.string();
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure, but succeeded: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ExplainText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  void WriteFile(const fs::path& path, std::string_view content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << path;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ASSERT_TRUE(ofs.good());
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
        prefix, read_ts, prefix, upper, kOltpScanReadOptions);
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
  fs::path copy_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. DDL, Typmods, pg_catalog, GENERATED STORED & ARRAY<GEOMETRY>
// =============================================================================

TEST_F(GeometrySqlTest, DdlTypmodPgCatalogGeneratedStoredAndArrays) {
  auto sess = db_->CreateSession();

  // Invalid DDL typmod names and out-of-range SRIDs must fail with 22023.
  EXPECT_EQ(
      ExecErr(*sess, "CREATE TABLE bad_sub (g GEOMETRY(NotASubtype, 4326))")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "CREATE TABLE bad_srid_neg (g GEOMETRY(Point, -1))")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      ExecErr(*sess, "CREATE TABLE bad_srid_hi (g GEOMETRY(Point, 1000000))")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  ExecOk(*sess,
         "CREATE TABLE geo_catalog_t ("
         "  id INT PRIMARY KEY,"
         "  lon FLOAT8,"
         "  lat FLOAT8,"
         "  g_bare GEOMETRY,"
         "  g_pt GEOMETRY(Point, 4326),"
         "  g_poly GEOMETRY(Polygon, 4326),"
         "  g_line GEOMETRY(LineString),"
         "  g_srid GEOMETRY(Geometry, 4326),"
         "  g_arr GEOMETRY[],"
         "  g_gen GEOMETRY(Point, 4326) GENERATED ALWAYS AS "
         "    (ST_Point(lon, lat, 4326)) STORED"
         ")");

  // Verify `pg_catalog.pg_type` entries for `geometry` (6010) and `_geometry`
  // (6011).
  QueryResult pt = ExecOk(*sess,
                          "SELECT oid, typname, typlen, typbyval, typelem, "
                          "typarray FROM pg_catalog.pg_type "
                          "WHERE oid IN (6010, 6011) ORDER BY oid");
  ASSERT_EQ(pt.rows.size(), 2u);
  EXPECT_EQ(pt.rows[0][0].GetInt8(), 6010);
  EXPECT_EQ(pt.rows[0][1].GetText(), "geometry");
  EXPECT_EQ(pt.rows[0][2].GetInt4(), -1);
  EXPECT_FALSE(pt.rows[0][3].GetBool());
  EXPECT_EQ(pt.rows[0][4].GetInt8(), 0);
  EXPECT_EQ(pt.rows[0][5].GetInt8(), 6011);

  EXPECT_EQ(pt.rows[1][0].GetInt8(), 6011);
  EXPECT_EQ(pt.rows[1][1].GetText(), "_geometry");
  EXPECT_EQ(pt.rows[1][2].GetInt4(), -1);
  EXPECT_FALSE(pt.rows[1][3].GetBool());
  EXPECT_EQ(pt.rows[1][4].GetInt8(), 6010);
  EXPECT_EQ(pt.rows[1][5].GetInt8(), 0);

  // Verify `pg_attribute.atttypid`, `atttypmod`, `attgenerated`, and
  // `format_type(atttypid, atttypmod)` across every column.
  QueryResult attrs =
      ExecOk(*sess,
             "SELECT a.attname, a.atttypid, a.atttypmod, a.attlen, a.attndims, "
             "       a.attgenerated, format_type(a.atttypid, a.atttypmod) "
             "FROM pg_catalog.pg_attribute a "
             "JOIN pg_catalog.pg_class c ON c.oid = a.attrelid "
             "WHERE c.relname = 'geo_catalog_t' "
             "ORDER BY a.attnum");
  ASSERT_EQ(attrs.rows.size(), 10u);

  // g_bare (index 3)
  EXPECT_EQ(attrs.rows[3][0].GetText(), "g_bare");
  EXPECT_EQ(attrs.rows[3][1].GetInt8(), 6010);
  EXPECT_EQ(attrs.rows[3][2].GetInt4(), -1);
  EXPECT_EQ(attrs.rows[3][3].GetInt4(), -1);
  EXPECT_EQ(attrs.rows[3][6].GetText(), "geometry");

  // g_pt (index 4)
  EXPECT_EQ(attrs.rows[4][0].GetText(), "g_pt");
  EXPECT_EQ(attrs.rows[4][1].GetInt8(), 6010);
  EXPECT_EQ(attrs.rows[4][2].GetInt4(),
            EncodeGeometryTypmod(GeometrySubtype::POINT, 4326));
  EXPECT_EQ(attrs.rows[4][6].GetText(), "geometry(Point,4326)");

  // g_poly (index 5)
  EXPECT_EQ(attrs.rows[5][0].GetText(), "g_poly");
  EXPECT_EQ(attrs.rows[5][2].GetInt4(),
            EncodeGeometryTypmod(GeometrySubtype::POLYGON, 4326));
  EXPECT_EQ(attrs.rows[5][6].GetText(), "geometry(Polygon,4326)");

  // g_line (index 6)
  EXPECT_EQ(attrs.rows[6][0].GetText(), "g_line");
  EXPECT_EQ(attrs.rows[6][2].GetInt4(),
            EncodeGeometryTypmod(GeometrySubtype::LINESTRING, 0));
  EXPECT_EQ(attrs.rows[6][6].GetText(), "geometry(LineString)");

  // g_srid (index 7)
  EXPECT_EQ(attrs.rows[7][0].GetText(), "g_srid");
  EXPECT_EQ(attrs.rows[7][2].GetInt4(),
            EncodeGeometryTypmod(GeometrySubtype::ANY, 4326));
  EXPECT_EQ(attrs.rows[7][6].GetText(), "geometry(Geometry,4326)");

  // g_arr (index 8)
  EXPECT_EQ(attrs.rows[8][0].GetText(), "g_arr");
  EXPECT_EQ(attrs.rows[8][1].GetInt8(), 6011);
  EXPECT_EQ(attrs.rows[8][2].GetInt4(), -1);
  EXPECT_EQ(attrs.rows[8][4].GetInt4(), 1);
  EXPECT_EQ(attrs.rows[8][6].GetText(), "geometry[]");

  // g_gen (index 9)
  EXPECT_EQ(attrs.rows[9][0].GetText(), "g_gen");
  EXPECT_EQ(attrs.rows[9][1].GetInt8(), 6010);
  EXPECT_EQ(attrs.rows[9][2].GetInt4(),
            EncodeGeometryTypmod(GeometrySubtype::POINT, 4326));
  EXPECT_EQ(attrs.rows[9][5].GetText(), "s");
  EXPECT_EQ(attrs.rows[9][6].GetText(), "geometry(Point,4326)");

  // Insert rows exercising `GENERATED STORED` and `ARRAY<GEOMETRY>`, including
  // NULL propagation and `EMPTY` elements.
  ExecOk(*sess,
         "INSERT INTO geo_catalog_t "
         "  (id, lon, lat, g_bare, g_pt, g_poly, g_line, g_srid, g_arr) "
         "VALUES "
         "  (1, 116.4, 39.9, 'POINT(1 2)', 'SRID=4326;POINT(116.4 39.9)', "
         "   'SRID=4326;POLYGON((0 0, 2 0, 2 2, 0 0))', "
         "   'LINESTRING(0 0, 3 4)', 'SRID=4326;POINT EMPTY', "
         "   ARRAY['SRID=4326;POINT(1 2)'::geometry, NULL, "
         "         'POLYGON((0 0, 1 0, 1 1, 0 0))'::geometry]),"
         "  (2, NULL, 39.9, NULL, 'SRID=4326;POINT EMPTY', NULL, NULL, NULL, "
         "   ARRAY['POINT EMPTY'::geometry])");

  // Explicit writes to GENERATED ALWAYS AS (...) STORED column must fail
  // with `428C9`.
  EXPECT_EQ(ExecErr(*sess,
                    "INSERT INTO geo_catalog_t (id, lon, lat, g_gen) "
                    "VALUES (3, 1.0, 2.0, 'SRID=4326;POINT(1 2)')")
                .sql_state(),
            SqlState::GENERATED_ALWAYS);
  EXPECT_EQ(ExecErr(*sess,
                    "UPDATE geo_catalog_t SET g_gen = 'SRID=4326;POINT(0 0)' "
                    "WHERE id = 1")
                .sql_state(),
            SqlState::GENERATED_ALWAYS);

  // Updating `lon`/`lat` recomputes `g_gen` cleanly.
  ExecOk(*sess,
         "UPDATE geo_catalog_t SET lon = -73.985, lat = 40.748 WHERE id = 1");

  QueryResult rows =
      ExecOk(*sess,
             "SELECT id, ST_AsEWKT(g_gen), ST_X(g_gen), ST_Y(g_gen), "
             "       array_length(g_arr, 1), ST_AsEWKT(g_arr[1]), "
             "       g_arr[2] IS NULL, ST_AsEWKT(g_arr[3]), ST_IsEmpty(g_pt) "
             "FROM geo_catalog_t ORDER BY id");
  ASSERT_EQ(rows.rows.size(), 2u);

  EXPECT_EQ(rows.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(rows.rows[0][1].GetText(), "SRID=4326;POINT (-73.985 40.748)");
  EXPECT_DOUBLE_EQ(rows.rows[0][2].GetFloat8(), -73.985);
  EXPECT_DOUBLE_EQ(rows.rows[0][3].GetFloat8(), 40.748);
  EXPECT_EQ(rows.rows[0][4].GetInt4(), 3);
  EXPECT_EQ(rows.rows[0][5].GetText(), "SRID=4326;POINT (1 2)");
  EXPECT_TRUE(rows.rows[0][6].GetBool());
  EXPECT_EQ(rows.rows[0][7].GetText(), "POLYGON ((0 0, 1 0, 1 1, 0 0))");
  EXPECT_FALSE(rows.rows[0][8].GetBool());

  EXPECT_EQ(rows.rows[1][0].GetInt4(), 2);
  EXPECT_TRUE(rows.rows[1][1].IsNull());
  EXPECT_EQ(rows.rows[1][4].GetInt4(), 1);
  EXPECT_EQ(rows.rows[1][5].GetText(), "POINT EMPTY");
  EXPECT_TRUE(rows.rows[1][8].GetBool());
}

// =============================================================================
// 2. Review Focus #3: Typmod Enforcement Across All Write & Cast Paths
// =============================================================================

TEST_F(GeometrySqlTest,
       TypmodEnforcementAcrossInsertUpdateOnConflictCopyDefaultAndCast) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE geo_strict ("
         "  id INT PRIMARY KEY,"
         "  tag TEXT NOT NULL,"
         "  pt GEOMETRY(Point, 4326)"
         ")");
  ExecOk(*sess, "CREATE TABLE geo_src (id INT PRIMARY KEY, g GEOMETRY)");

  // Valid values: non-empty point, POINT EMPTY with SRID=4326, and NULL.
  ExecOk(*sess,
         "INSERT INTO geo_strict VALUES "
         "(1, 'seed', 'SRID=4326;POINT(116.4 39.9)'),"
         "(2, 'empty', 'SRID=4326;POINT EMPTY'::geometry),"
         "(3, 'null_row', NULL)");

  ExecOk(*sess,
         "INSERT INTO geo_src VALUES "
         "(1, 'SRID=4326;LINESTRING(0 0, 1 1)'),"
         "(2, 'SRID=3857;POINT(1 2)')");

  // 2a. INSERT VALUES (bare string literals & typed ::geometry casts).
  const char* bad_insert_literals[] = {
      "'LINESTRING(0 0, 1 1)'",
      "'LINESTRING(0 0, 1 1)'::geometry",
      "'SRID=4326;LINESTRING(0 0, 1 1)'",
      "'SRID=4326;LINESTRING(0 0, 1 1)'::geometry",
      "'SRID=3857;POINT(1 2)'",
      "'SRID=3857;POINT(1 2)'::geometry",
      "'POINT(1 2)'",
      "'POINT(1 2)'::geometry",
  };
  for (const char* lit : bad_insert_literals) {
    const std::string sql =
        fmt::format("INSERT INTO geo_strict VALUES (99, 'bad', {})", lit);
    EXPECT_EQ(ExecErr(*sess, sql).sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << sql;
  }

  // INSERT ... SELECT from unconstrained GEOMETRY with wrong subtype/SRID.
  EXPECT_EQ(ExecErr(*sess,
                    "INSERT INTO geo_strict SELECT id + 100, 'sel', g "
                    "FROM geo_src WHERE id = 1")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess,
                    "INSERT INTO geo_strict SELECT id + 100, 'sel', g "
                    "FROM geo_src WHERE id = 2")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // 2b. UPDATE (both PK point-planned and general scan UPDATE).
  for (const char* lit : bad_insert_literals) {
    const std::string point_upd =
        fmt::format("UPDATE geo_strict SET pt = {} WHERE id = 1", lit);
    EXPECT_EQ(ExecErr(*sess, point_upd).sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << point_upd;

    const std::string scan_upd =
        fmt::format("UPDATE geo_strict SET pt = {} WHERE tag = 'seed'", lit);
    EXPECT_EQ(ExecErr(*sess, scan_upd).sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << scan_upd;
  }
  EXPECT_EQ(ExecErr(*sess,
                    "UPDATE geo_strict SET pt = "
                    "  (SELECT g FROM geo_src WHERE id = 1) WHERE id = 1")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Valid UPDATE to POINT EMPTY and NULL succeeds.
  ExecOk(*sess,
         "UPDATE geo_strict SET pt = 'SRID=4326;POINT EMPTY' WHERE id = 1");
  ExecOk(*sess, "UPDATE geo_strict SET pt = NULL WHERE id = 2");

  // 2c. ON CONFLICT DO UPDATE (bare & typed, wrong subtype & wrong SRID).
  for (const char* lit : bad_insert_literals) {
    const std::string upsert_sql = fmt::format(
        "INSERT INTO geo_strict VALUES (1, 'upsert', 'SRID=4326;POINT(0 0)') "
        "ON CONFLICT (id) DO UPDATE SET pt = {}",
        lit);
    EXPECT_EQ(ExecErr(*sess, upsert_sql).sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << upsert_sql;
  }
  // ON CONFLICT DO UPDATE with valid POINT EMPTY succeeds.
  ExecOk(*sess,
         "INSERT INTO geo_strict VALUES (1, 'upsert', 'SRID=4326;POINT(5 6)') "
         "ON CONFLICT (id) DO UPDATE SET pt = 'SRID=4326;POINT EMPTY'");

  // 2d. COPY FROM across TEXT, CSV, and JSONL (including raw GeoJSON objects).
  const fs::path bad_txt = copy_dir_ / "bad_strict.txt";
  WriteFile(bad_txt, "10\tbad_sub\tSRID=4326;LINESTRING(0 0, 1 1)\n");
  EXPECT_EQ(
      ExecErr(*sess, fmt::format("COPY geo_strict FROM '{}'", bad_txt.string()))
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  const fs::path bad_txt_srid = copy_dir_ / "bad_strict_srid.txt";
  WriteFile(bad_txt_srid, "10\tbad_srid\tSRID=3857;POINT(1 2)\n");
  EXPECT_EQ(ExecErr(*sess, fmt::format("COPY geo_strict FROM '{}'",
                                       bad_txt_srid.string()))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  const fs::path bad_csv = copy_dir_ / "bad_strict.csv";
  WriteFile(bad_csv, "10,bad_csv,\"LINESTRING(0 0, 1 1)\"\n");
  EXPECT_EQ(
      ExecErr(*sess, fmt::format("COPY geo_strict FROM '{}'", bad_csv.string()))
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  const fs::path bad_jsonl_str = copy_dir_ / "bad_strict_str.jsonl";
  WriteFile(bad_jsonl_str,
            "{\"id\":10,\"tag\":\"bad\",\"pt\":\"SRID=3857;POINT(1 2)\"}\n");
  EXPECT_EQ(ExecErr(*sess, fmt::format("COPY geo_strict FROM '{}'",
                                       bad_jsonl_str.string()))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  const fs::path bad_jsonl_gj_sub = copy_dir_ / "bad_strict_gj_sub.jsonl";
  WriteFile(bad_jsonl_gj_sub,
            "{\"id\":10,\"tag\":\"bad\",\"pt\":{\"type\":\"LineString\","
            "\"coordinates\":[[0,0],[1,1]]}}\n");
  EXPECT_EQ(ExecErr(*sess, fmt::format("COPY geo_strict FROM '{}'",
                                       bad_jsonl_gj_sub.string()))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Raw GeoJSON has SRID=0, so importing into GEOMETRY(Point, 4326) fails.
  const fs::path bad_jsonl_gj_srid = copy_dir_ / "bad_strict_gj_srid.jsonl";
  WriteFile(bad_jsonl_gj_srid,
            "{\"id\":10,\"tag\":\"bad\",\"pt\":{\"type\":\"Point\","
            "\"coordinates\":[1,2]}}\n");
  EXPECT_EQ(ExecErr(*sess, fmt::format("COPY geo_strict FROM '{}'",
                                       bad_jsonl_gj_srid.string()))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Valid COPY FROM with NULL and SRID=4326;POINT EMPTY succeeds.
  const fs::path good_jsonl = copy_dir_ / "good_strict.jsonl";
  WriteFile(good_jsonl,
            "{\"id\":20,\"tag\":\"copy_null\",\"pt\":null}\n"
            "{\"id\":21,\"tag\":\"copy_empty\","
            "\"pt\":\"SRID=4326;POINT EMPTY\"}\n");
  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_strict FROM '{}'",
                                      good_jsonl.string()))
                .command_tag,
            "COPY 2");

  // 2e. DEFAULT enforcement (both bare literal and typed ::geometry).
  ExecOk(*sess,
         "CREATE TABLE geo_bad_def_bare ("
         "  id INT PRIMARY KEY,"
         "  pt GEOMETRY(Point, 4326) DEFAULT 'LINESTRING(0 0, 1 1)'"
         ")");
  ExecOk(*sess,
         "CREATE TABLE geo_bad_def_typed ("
         "  id INT PRIMARY KEY,"
         "  pt GEOMETRY(Point, 4326) DEFAULT 'SRID=3857;POINT(1 2)'::geometry"
         ")");
  ExecOk(*sess,
         "CREATE TABLE geo_good_def ("
         "  id INT PRIMARY KEY,"
         "  pt GEOMETRY(Point, 4326) DEFAULT 'SRID=4326;POINT EMPTY'"
         ")");

  EXPECT_EQ(ExecErr(*sess, "INSERT INTO geo_bad_def_bare (id) VALUES (1)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "INSERT INTO geo_bad_def_bare VALUES (1, DEFAULT)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "INSERT INTO geo_bad_def_typed (id) VALUES (1)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Also check UPDATE SET pt = DEFAULT and COPY omitting pt on bad_def_bare.
  ExecOk(*sess,
         "INSERT INTO geo_bad_def_bare VALUES (1, 'SRID=4326;POINT(1 1)')");
  EXPECT_EQ(
      ExecErr(*sess, "UPDATE geo_bad_def_bare SET pt = DEFAULT WHERE id = 1")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  const fs::path bad_def_jsonl = copy_dir_ / "bad_def.jsonl";
  WriteFile(bad_def_jsonl, "{\"id\":2}\n");
  EXPECT_EQ(ExecErr(*sess, fmt::format("COPY geo_bad_def_bare FROM '{}'",
                                       bad_def_jsonl.string()))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Valid DEFAULT 'SRID=4326;POINT EMPTY' succeeds cleanly.
  ExecOk(*sess, "INSERT INTO geo_good_def (id) VALUES (1)");
  QueryResult def_ok =
      ExecOk(*sess, "SELECT ST_AsEWKT(pt), ST_IsEmpty(pt) FROM geo_good_def");
  ASSERT_EQ(def_ok.rows.size(), 1u);
  EXPECT_EQ(def_ok.rows[0][0].GetText(), "SRID=4326;POINT EMPTY");
  EXPECT_TRUE(def_ok.rows[0][1].GetBool());

  // 2f. Explicit CAST rejections (`22023`) vs valid EMPTY / NULL casts.
  const char* bad_casts[] = {
      "SELECT 'LINESTRING(0 0, 1 1)'::geometry(Point, 4326)",
      ("SELECT 'SRID=4326;LINESTRING(0 0, 1 1)'::geometry::geometry(Point, "
       "4326)"),
      "SELECT 'SRID=3857;POINT(1 2)'::geometry(Point, 4326)",
      "SELECT 'SRID=3857;POINT(1 2)'::geometry::geometry(Point, 4326)",
      "SELECT CAST('POINT(1 2)' AS GEOMETRY(Point, 4326))",
  };
  for (const char* sql : bad_casts) {
    EXPECT_EQ(ExecErr(*sess, sql).sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << sql;
  }

  QueryResult cast_ok = ExecOk(
      *sess,
      "SELECT ST_AsEWKT('SRID=4326;POINT EMPTY'::geometry::geometry(Point, "
      "4326)), NULL::geometry(Point, 4326) IS NULL");
  ASSERT_EQ(cast_ok.rows.size(), 1u);
  EXPECT_EQ(cast_ok.rows[0][0].GetText(), "SRID=4326;POINT EMPTY");
  EXPECT_TRUE(cast_ok.rows[0][1].GetBool());
}

// =============================================================================
// 3. Review Focus #5: Large Polygon TOAST, Zero-Amplification & Reopen
// =============================================================================

TEST_F(GeometrySqlTest,
       LargePolygonToastZeroAmplificationAndReopenPersistence) {
  const std::string poly1_ewkt = "SRID=4326;" + MakeLargePolygonWkt(1050);
  const std::string poly2_ewkt = "SRID=4326;" + MakeLargePolygonWkt(1100);
  auto poly1_rsg1 = geometry_codec::ParseText(poly1_ewkt);
  ASSERT_TRUE(poly1_rsg1.ok()) << poly1_rsg1.status().message();
  ASSERT_GT(poly1_rsg1.value().size(), 16u * 1024u);

  auto poly2_rsg1 = geometry_codec::ParseText(poly2_ewkt);
  ASSERT_TRUE(poly2_rsg1.ok()) << poly2_rsg1.status().message();
  ASSERT_GT(poly2_rsg1.value().size(), 16u * 1024u);

  {
    auto sess = db_->CreateSession();
    ExecOk(*sess,
           "CREATE TABLE geo_toast ("
           "  id INT PRIMARY KEY,"
           "  tag TEXT NOT NULL,"
           "  poly GEOMETRY(Polygon, 4326)"
           ") WITH (toast_threshold = 2048, toast_compression = 'zstd')");

    ExecOk(*sess, fmt::format("INSERT INTO geo_toast VALUES "
                              "(1, 'p1', '{}'),"
                              "(2, 'empty', 'SRID=4326;POLYGON EMPTY'),"
                              "(3, 'null_p', NULL)",
                              poly1_ewkt));

    // Only row 1 (>16 KB) must be externalized to `cf_blob`.
    const std::set<std::string> initial_blobs =
        ListLiveBlobKeysForTable("geo_toast");
    ASSERT_EQ(initial_blobs.size(), 1u);

    // Non-geometry projection must not touch `cf_blob` (`toast_fetches=0`).
    const std::string meta_plan = ExplainText(
        *sess, "EXPLAIN (ANALYZE, BUFFERS) SELECT id, tag FROM geo_toast");
    EXPECT_EQ(meta_plan.find("toast_fetches="), std::string::npos) << meta_plan;

    // Detoasting scan fetches exactly 1 external blob and round-trips
    // bit-identically.
    const std::string detoast_plan =
        ExplainText(*sess,
                    "EXPLAIN (ANALYZE, BUFFERS) SELECT id, poly FROM geo_toast "
                    "WHERE tag = 'p1'");
    EXPECT_NE(detoast_plan.find("toast_fetches=1"), std::string::npos)
        << detoast_plan;

    QueryResult check1 = ExecOk(
        *sess,
        "SELECT id, ST_NPoints(poly), ST_SRID(poly), ST_IsValid(poly), poly "
        "FROM geo_toast WHERE id = 1");
    ASSERT_EQ(check1.rows.size(), 1u);
    EXPECT_EQ(check1.rows[0][1].GetInt8(), 1051);
    EXPECT_EQ(check1.rows[0][2].GetInt4(), 4326);
    EXPECT_TRUE(check1.rows[0][3].GetBool());
    EXPECT_EQ(check1.rows[0][4].GetGeometryBytes(), poly1_rsg1.value());

    // Zero-amplification non-geometry UPDATE via BOTH point-planner and
    // general scan: 0 blob fetches, exact same `cf_blob` keys preserved.
    const std::string pt_upd_plan = ExplainText(
        *sess,
        "EXPLAIN (ANALYZE, BUFFERS) UPDATE geo_toast SET tag = 'p1-pt' "
        "WHERE id = 1");
    EXPECT_EQ(pt_upd_plan.find("toast_fetches="), std::string::npos)
        << pt_upd_plan;
    EXPECT_EQ(ListLiveBlobKeysForTable("geo_toast"), initial_blobs);

    const std::string scan_upd_plan = ExplainText(
        *sess,
        "EXPLAIN (ANALYZE, BUFFERS) UPDATE geo_toast SET tag = 'p1-scan' "
        "WHERE tag = 'p1-pt'");
    EXPECT_EQ(scan_upd_plan.find("toast_fetches="), std::string::npos)
        << scan_upd_plan;
    EXPECT_EQ(ListLiveBlobKeysForTable("geo_toast"), initial_blobs);

    // Verify the non-geometry updates preserved the untouched TOASTed polygon.
    QueryResult after_tag_upd =
        ExecOk(*sess,
               "SELECT tag, poly, ST_IsValid(poly), ST_NPoints(poly) "
               "FROM geo_toast WHERE id = 1");
    ASSERT_EQ(after_tag_upd.rows.size(), 1u);
    EXPECT_EQ(after_tag_upd.rows[0][0].GetText(), "p1-scan");
    EXPECT_EQ(after_tag_upd.rows[0][1].GetGeometryBytes(), poly1_rsg1.value());
    EXPECT_TRUE(after_tag_upd.rows[0][2].GetBool());
    EXPECT_EQ(after_tag_upd.rows[0][3].GetInt8(), 1051);

    // Geometry UPDATE replaces external blob and `VACUUM` reclaims the old
    // blob cleanly.
    ExecOk(*sess, fmt::format("UPDATE geo_toast SET poly = '{}' WHERE id = 1",
                              poly2_ewkt));
    ExecOk(*sess, "VACUUM");
    const std::set<std::string> after_geom_upd =
        ListLiveBlobKeysForTable("geo_toast");
    EXPECT_EQ(after_geom_upd.size(), 1u);
    EXPECT_NE(after_geom_upd, initial_blobs);
  }

  // Reopen the database cleanly and verify TOASTed geometry + EMPTY + NULL
  // survive restart with bit-identical bytes.
  OpenDb();
  {
    auto sess = db_->CreateSession();
    QueryResult after_reopen = ExecOk(
        *sess,
        "SELECT id, tag, ST_NPoints(poly), ST_SRID(poly), ST_IsEmpty(poly), "
        "       poly "
        "FROM geo_toast ORDER BY id");
    ASSERT_EQ(after_reopen.rows.size(), 3u);

    EXPECT_EQ(after_reopen.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(after_reopen.rows[0][1].GetText(), "p1-scan");
    EXPECT_EQ(after_reopen.rows[0][2].GetInt8(), 1101);
    EXPECT_EQ(after_reopen.rows[0][3].GetInt4(), 4326);
    EXPECT_FALSE(after_reopen.rows[0][4].GetBool());
    EXPECT_EQ(after_reopen.rows[0][5].GetGeometryBytes(), poly2_rsg1.value());

    EXPECT_EQ(after_reopen.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(after_reopen.rows[1][2].GetInt8(), 0);
    EXPECT_EQ(after_reopen.rows[1][3].GetInt4(), 4326);
    EXPECT_TRUE(after_reopen.rows[1][4].GetBool());

    EXPECT_EQ(after_reopen.rows[2][0].GetInt4(), 3);
    EXPECT_TRUE(after_reopen.rows[2][5].IsNull());

    // DELETE + VACUUM reclaims the remaining `cf_blob` key cleanly.
    ExecOk(*sess, "DELETE FROM geo_toast WHERE id = 1");
    ExecOk(*sess, "VACUUM");
    EXPECT_TRUE(ListLiveBlobKeysForTable("geo_toast").empty());
  }
}

// =============================================================================
// 4. Review Focus #5: PAX Columnar Replica Pass-Through & RowStore Parity
// =============================================================================

TEST_F(GeometrySqlTest, PaxColumnarReplicaPassThroughAndParity) {
  const std::string big_poly_ewkt = "SRID=4326;" + MakeLargePolygonWkt(1050);
  auto big_poly_rsg1 = geometry_codec::ParseText(big_poly_ewkt);
  ASSERT_TRUE(big_poly_rsg1.ok()) << big_poly_rsg1.status().message();
  ASSERT_GT(big_poly_rsg1.value().size(), 16u * 1024u);

  {
    auto sess = db_->CreateSession();
    ExecOk(*sess,
           "CREATE TABLE geo_pax ("
           "  id INT PRIMARY KEY,"
           "  grp INT NOT NULL,"
           "  g GEOMETRY"
           ") WITH (columnar_mode = 'replica')");

    // Insert mixed Points, EMPTY geometries, NULLs, LineStrings, MultiPolygons,
    // GeometryCollections, and a 1,051-vertex TOASTed polygon (>16 KB).
    for (int i = 1; i <= 24; ++i) {
      const int grp = i % 4;
      std::string val_sql;
      if (i == 1) {
        val_sql = fmt::format("'{}'", big_poly_ewkt);
      } else if (i % 6 == 0) {
        val_sql = "NULL";
      } else if (i % 5 == 0) {
        val_sql = "'SRID=4326;POINT EMPTY'";
      } else if (i % 4 == 0) {
        val_sql = "'POLYGON EMPTY'";
      } else if (i % 3 == 0) {
        val_sql = fmt::format("'LINESTRING(0 0, {} {})'", i, i * 2);
      } else if (i == 7) {
        val_sql = "'GEOMETRYCOLLECTION(POINT(1 2), LINESTRING(0 0, 3 4))'";
      } else if (i == 11) {
        val_sql =
            "'SRID=4326;MULTIPOLYGON(((0 0, 2 0, 2 2, 0 2, 0 0)), "
            "((3 3, 4 3, 4 4, 3 3)))'";
      } else {
        val_sql = fmt::format("'SRID=4326;POINT({}.5 {}.25)'", i, i + 10);
      }
      ExecOk(*sess, fmt::format("INSERT INTO geo_pax VALUES ({}, {}, {})", i,
                                grp, val_sql));
    }

    ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
    ExecOk(*sess, "ANALYZE geo_pax");

    const auto verify_parity = [&](std::string_view query) -> QueryResult {
      ExecOk(*sess, "SET enable_columnar_scan = off");
      QueryResult row_res = ExecOk(*sess, query);

      ExecOk(*sess, "SET enable_columnar_scan = on");
      const std::string exp =
          ExplainText(*sess, std::string("EXPLAIN ") + std::string(query));
      EXPECT_NE(exp.find("ColumnarScan"), std::string::npos) << exp;

      QueryResult pax_res = ExecOk(*sess, query);
      EXPECT_EQ(pax_res.rows.size(), row_res.rows.size());
      const size_t nrows = std::min(pax_res.rows.size(), row_res.rows.size());
      for (size_t r = 0; r < nrows; ++r) {
        EXPECT_EQ(pax_res.rows[r].size(), row_res.rows[r].size());
        const size_t ncols =
            std::min(pax_res.rows[r].size(), row_res.rows[r].size());
        for (size_t c = 0; c < ncols; ++c) {
          EXPECT_EQ(pax_res.rows[r][c].IsNull(), row_res.rows[r][c].IsNull())
              << "r=" << r << " c=" << c;
          if (!row_res.rows[r][c].IsNull() && !pax_res.rows[r][c].IsNull()) {
            EXPECT_EQ(pax_res.rows[r][c], row_res.rows[r][c])
                << "r=" << r << " c=" << c;
          }
        }
      }
      return pax_res;
    };

    // Full scan parity across all 24 rows (verifying bit-identical RSG1 +
    // ST_AsText / ST_SRID / ST_NPoints).
    QueryResult full = verify_parity(
        "SELECT id, g, ST_AsText(g), ST_SRID(g), ST_NPoints(g), ST_IsEmpty(g) "
        "FROM geo_pax ORDER BY id");
    ASSERT_EQ(full.rows.size(), 24u);
    EXPECT_EQ(full.rows[0][1].GetGeometryBytes(), big_poly_rsg1.value());
    EXPECT_EQ(full.rows[0][3].GetInt4(), 4326);
    EXPECT_EQ(full.rows[0][4].GetInt8(), 1051);

    // Filtered scan with pushed predicate on `grp` (ZoneMap pruning + PAX).
    QueryResult filtered = verify_parity(
        "SELECT id, ST_AsEWKT(g), ST_NPoints(g) "
        "FROM geo_pax WHERE grp = 1 AND g IS NOT NULL ORDER BY id");
    ASSERT_FALSE(filtered.rows.empty());
    EXPECT_EQ(filtered.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(filtered.rows[0][2].GetInt8(), 1051);

    // Post-flush DML: verify PAX segment + delta store + tombstone merge
    // stays bit-identical to RowStore on GEOMETRY.
    ExecOk(*sess,
           "UPDATE geo_pax SET g = 'SRID=4326;POINT EMPTY' WHERE id = 2");
    ExecOk(*sess, "DELETE FROM geo_pax WHERE id = 6");
    ExecOk(*sess,
           "INSERT INTO geo_pax VALUES (25, 1, 'SRID=3857;POINT(10 20)')");
    QueryResult post_dml = verify_parity(
        "SELECT id, g, ST_AsText(g), ST_SRID(g), ST_NPoints(g), ST_IsEmpty(g) "
        "FROM geo_pax ORDER BY id");
    EXPECT_EQ(post_dml.rows.size(), 24u);
  }

  // Reopen DB and verify flushed PAX segments + replayed delta scan
  // identically after restart.
  OpenDb();
  {
    auto sess = db_->CreateSession();
    ExecOk(*sess, "SET enable_columnar_scan = off");
    QueryResult row_res =
        ExecOk(*sess,
               "SELECT id, g, ST_AsText(g), ST_SRID(g), ST_NPoints(g) "
               "FROM geo_pax ORDER BY id");

    ExecOk(*sess, "SET enable_columnar_scan = on");
    const std::string exp =
        ExplainText(*sess,
                    "EXPLAIN SELECT id, g, ST_AsText(g), ST_SRID(g), "
                    "ST_NPoints(g) FROM geo_pax ORDER BY id");
    EXPECT_NE(exp.find("ColumnarScan"), std::string::npos) << exp;

    QueryResult pax_res =
        ExecOk(*sess,
               "SELECT id, g, ST_AsText(g), ST_SRID(g), ST_NPoints(g) "
               "FROM geo_pax ORDER BY id");
    ASSERT_EQ(pax_res.rows.size(), 24u);
    ASSERT_EQ(pax_res.rows.size(), row_res.rows.size());
    for (size_t r = 0; r < row_res.rows.size(); ++r) {
      EXPECT_EQ(pax_res.rows[r], row_res.rows[r]) << "r=" << r;
    }
  }
}

// =============================================================================
// 5. Review Focus #2 & #5: COPY TEXT, CSV & JSONL (Including Raw GeoJSON)
// =============================================================================

TEST_F(GeometrySqlTest, CopyRoundTripTextCsvAndJsonlWithGeoJson) {
  auto sess = db_->CreateSession();

  const std::string big_poly_wkt = MakeLargePolygonWkt(1050);
  const std::string big_poly_ewkt = "SRID=4326;" + big_poly_wkt;
  const std::string big_poly_gj = MakeLargePolygonGeoJson(1050);

  auto big_poly_rsg1 = geometry_codec::ParseText(big_poly_ewkt);
  ASSERT_TRUE(big_poly_rsg1.ok());
  ASSERT_GT(big_poly_rsg1.value().size(), 16u * 1024u);

  auto big_gj_rsg1 = geometry_codec::ParseGeoJsonText(big_poly_gj);
  ASSERT_TRUE(big_gj_rsg1.ok());
  ASSERT_GT(big_gj_rsg1.value().size(), 16u * 1024u);

  ExecOk(*sess,
         "CREATE TABLE geo_copy_src ("
         "  id INT PRIMARY KEY,"
         "  note TEXT,"
         "  g GEOMETRY,"
         "  pt GEOMETRY(Point, 4326)"
         ")");
  ExecOk(*sess,
         "CREATE TABLE geo_copy_dst ("
         "  id INT PRIMARY KEY,"
         "  note TEXT,"
         "  g GEOMETRY,"
         "  pt GEOMETRY(Point, 4326)"
         ")");

  ExecOk(
      *sess,
      fmt::format(
          "INSERT INTO geo_copy_src VALUES "
          "(1, 'pt4326', 'SRID=4326;POINT(116.4 39.9)', "
          " 'SRID=4326;POINT(116.4 39.9)'),"
          "(2, 'empty', 'POLYGON EMPTY', 'SRID=4326;POINT EMPTY'),"
          "(3, 'nulls', NULL, NULL),"
          "(4, 'bigpoly', '{}', 'SRID=4326;POINT(0 0)'),"
          "(5, 'gc', 'GEOMETRYCOLLECTION(POINT(1 2), LINESTRING(0 0, 3 4))', "
          " NULL)",
          big_poly_ewkt));

  const auto verify_dst_matches_src = [&]() {
    QueryResult src = ExecOk(
        *sess,
        "SELECT id, note, g, ST_AsEWKT(g), ST_NPoints(g), ST_IsEmpty(g), "
        "       pt, ST_AsEWKT(pt), ST_IsEmpty(pt) "
        "FROM geo_copy_src ORDER BY id");
    QueryResult dst = ExecOk(
        *sess,
        "SELECT id, note, g, ST_AsEWKT(g), ST_NPoints(g), ST_IsEmpty(g), "
        "       pt, ST_AsEWKT(pt), ST_IsEmpty(pt) "
        "FROM geo_copy_dst ORDER BY id");
    ASSERT_EQ(dst.rows.size(), src.rows.size());
    for (size_t r = 0; r < src.rows.size(); ++r) {
      EXPECT_EQ(dst.rows[r], src.rows[r]) << "row=" << r;
    }
  };

  // 5a. TEXT round-trip.
  const fs::path txt_file = copy_dir_ / "geo.txt";
  EXPECT_EQ(
      ExecOk(*sess, fmt::format("COPY geo_copy_src TO '{}'", txt_file.string()))
          .command_tag,
      "COPY 5");
  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_copy_dst FROM '{}'",
                                      txt_file.string()))
                .command_tag,
            "COPY 5");
  verify_dst_matches_src();

  // 5b. CSV round-trip with HEADER true / HEADER 'match'.
  ExecOk(*sess, "DELETE FROM geo_copy_dst");
  const fs::path csv_file = copy_dir_ / "geo.csv";
  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_copy_src TO '{}' "
                                      "WITH (HEADER true)",
                                      csv_file.string()))
                .command_tag,
            "COPY 5");
  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_copy_dst FROM '{}' "
                                      "WITH (HEADER 'match')",
                                      csv_file.string()))
                .command_tag,
            "COPY 5");
  verify_dst_matches_src();

  // 5c. JSONL round-trip.
  ExecOk(*sess, "DELETE FROM geo_copy_dst");
  const fs::path jsonl_file = copy_dir_ / "geo.jsonl";
  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_copy_src TO '{}'",
                                      jsonl_file.string()))
                .command_tag,
            "COPY 5");
  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_copy_dst FROM '{}'",
                                      jsonl_file.string()))
                .command_tag,
            "COPY 5");
  verify_dst_matches_src();

  // 5d. JSONL mixed input: EWKB hex strings, WKT/EWKT strings, EMPTY, and
  //     raw GeoJSON objects (including >10 KB polygon).
  ExecOk(*sess, "DELETE FROM geo_copy_dst");
  auto ewkb_pt = geometry_codec::FormatEwkbHex(
                     geometry_codec::ParseText("SRID=4326;POINT(9 10)").value())
                     .value();
  const fs::path mixed_jsonl = copy_dir_ / "mixed_geojson.jsonl";
  WriteFile(
      mixed_jsonl,
      fmt::format(
          "{{\"id\":1,\"note\":\"ewkb\",\"g\":\"{}\","
          "\"pt\":\"SRID=4326;POINT(9 10)\"}}\n"
          "{{\"id\":2,\"note\":\"wkt_empty\",\"g\":\"POINT EMPTY\","
          "\"pt\":\"SRID=4326;POINT EMPTY\"}}\n"
          "{{\"id\":3,\"note\":\"geojson_pt\","
          "\"g\":{{\"type\":\"Point\",\"coordinates\":[12.25,-45.5]}},"
          "\"pt\":null}}\n"
          "{{\"id\":4,\"note\":\"geojson_empty\","
          "\"g\":{{\"type\":\"Point\",\"coordinates\":[]}},"
          "\"pt\":null}}\n"
          "{{\"id\":5,\"note\":\"geojson_big_poly\",\"g\":{},\"pt\":null}}\n",
          ewkb_pt, big_poly_gj));

  EXPECT_EQ(ExecOk(*sess, fmt::format("COPY geo_copy_dst FROM '{}'",
                                      mixed_jsonl.string()))
                .command_tag,
            "COPY 5");

  QueryResult mixed_res =
      ExecOk(*sess,
             "SELECT id, note, ST_AsEWKT(g), ST_IsEmpty(g), ST_NPoints(g), "
             "       ST_IsValid(g), g, ST_AsEWKT(pt), ST_IsEmpty(pt) "
             "FROM geo_copy_dst ORDER BY id");
  ASSERT_EQ(mixed_res.rows.size(), 5u);

  EXPECT_EQ(mixed_res.rows[0][2].GetText(), "SRID=4326;POINT (9 10)");
  EXPECT_EQ(mixed_res.rows[0][7].GetText(), "SRID=4326;POINT (9 10)");

  EXPECT_EQ(mixed_res.rows[1][2].GetText(), "POINT EMPTY");
  EXPECT_TRUE(mixed_res.rows[1][3].GetBool());
  EXPECT_EQ(mixed_res.rows[1][7].GetText(), "SRID=4326;POINT EMPTY");
  EXPECT_TRUE(mixed_res.rows[1][8].GetBool());

  EXPECT_EQ(mixed_res.rows[2][2].GetText(), "POINT (12.25 -45.5)");
  EXPECT_FALSE(mixed_res.rows[2][3].GetBool());
  EXPECT_TRUE(mixed_res.rows[2][7].IsNull());

  EXPECT_EQ(mixed_res.rows[3][2].GetText(), "POINT EMPTY");
  EXPECT_TRUE(mixed_res.rows[3][3].GetBool());

  EXPECT_FALSE(mixed_res.rows[4][3].GetBool());
  EXPECT_EQ(mixed_res.rows[4][4].GetInt8(), 1051);
  EXPECT_TRUE(mixed_res.rows[4][5].GetBool());
  EXPECT_EQ(mixed_res.rows[4][6].GetGeometryBytes(), big_gj_rsg1.value());
}

// =============================================================================
// 6. Relational Interop: GROUP BY, DISTINCT, ORDER BY, ARRAY_AGG, B-Tree, ANALYZE
// =============================================================================

TEST_F(GeometrySqlTest,
       RelationalInteropGroupByDistinctOrderByArrayAggBtreeAndAnalyze) {
  auto sess = db_->CreateSession();

  const std::string big_poly_ewkt = "SRID=4326;" + MakeLargePolygonWkt(1050);
  auto big_poly_rsg1 = geometry_codec::ParseText(big_poly_ewkt);
  ASSERT_TRUE(big_poly_rsg1.ok());

  ExecOk(*sess,
         "CREATE TABLE geo_rel ("
         "  id INT PRIMARY KEY,"
         "  grp TEXT NOT NULL,"
         "  g GEOMETRY"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_geo_rel_g ON geo_rel (g)");

  ExecOk(*sess,
         "CREATE TABLE geo_lookup ("
         "  g GEOMETRY PRIMARY KEY,"
         "  tag TEXT NOT NULL"
         ")");

  ExecOk(*sess, fmt::format("INSERT INTO geo_rel VALUES "
                            "(1, 'a', 'SRID=4326;POINT(1 2)'),"
                            "(2, 'a', 'SRID=4326;POINT(1 2)'),"
                            "(3, 'a', 'POINT EMPTY'),"
                            "(4, 'b', 'SRID=3857;POINT(0 0)'),"
                            "(5, 'b', NULL),"
                            "(6, 'b', '{}'),"
                            "(7, 'c', 'POINT EMPTY'),"
                            "(8, 'c', NULL)",
                            big_poly_ewkt));

  ExecOk(*sess,
         "INSERT INTO geo_lookup VALUES "
         "('SRID=4326;POINT(1 2)', 'pt_4326'),"
         "('POINT EMPTY', 'empty_pt'),"
         "('SRID=3857;POINT(0 0)', 'pt_3857')");

  // 1. GROUP BY geom (groups duplicates & NULLs cleanly).
  QueryResult gb = ExecOk(*sess,
                          "SELECT ST_AsEWKT(g), COUNT(*) "
                          "FROM geo_rel "
                          "GROUP BY g "
                          "ORDER BY g NULLS LAST");
  ASSERT_EQ(gb.rows.size(), 5u);
  // Deterministic `(srid, wkb)` order:
  //   0: POINT EMPTY (srid=0, count=2)
  //   1: SRID=3857;POINT (0 0) (srid=3857, count=1)
  //   2: SRID=4326;POINT (1 2) (srid=4326, count=2)
  //   3: SRID=4326;POLYGON (...) (srid=4326, count=1)
  //   4: NULL (count=2)
  EXPECT_EQ(gb.rows[0][0].GetText(), "POINT EMPTY");
  EXPECT_EQ(gb.rows[0][1].GetInt8(), 2);
  EXPECT_EQ(gb.rows[1][0].GetText(), "SRID=3857;POINT (0 0)");
  EXPECT_EQ(gb.rows[1][1].GetInt8(), 1);
  EXPECT_EQ(gb.rows[2][0].GetText(), "SRID=4326;POINT (1 2)");
  EXPECT_EQ(gb.rows[2][1].GetInt8(), 2);
  EXPECT_EQ(gb.rows[3][1].GetInt8(), 1);
  EXPECT_TRUE(gb.rows[4][0].IsNull());
  EXPECT_EQ(gb.rows[4][1].GetInt8(), 2);

  // 2. DISTINCT geom + ORDER BY DESC NULLS FIRST.
  QueryResult dist = ExecOk(*sess,
                            "SELECT DISTINCT g, ST_SRID(g) "
                            "FROM geo_rel "
                            "ORDER BY g DESC NULLS FIRST");
  ASSERT_EQ(dist.rows.size(), 5u);
  EXPECT_TRUE(dist.rows[0][0].IsNull());
  EXPECT_EQ(dist.rows[1][0].GetGeometryBytes(), big_poly_rsg1.value());
  EXPECT_EQ(dist.rows[2][1].GetInt4(), 4326);
  EXPECT_EQ(dist.rows[3][1].GetInt4(), 3857);
  EXPECT_EQ(dist.rows[4][1].GetInt4(), 0);

  // 3. ARRAY_AGG(geom) preserving order, EMPTY, and NULLs.
  QueryResult agg = ExecOk(
      *sess,
      "SELECT grp, ARRAY_AGG(g ORDER BY id), array_length(ARRAY_AGG(g), 1) "
      "FROM geo_rel GROUP BY grp ORDER BY grp");
  ASSERT_EQ(agg.rows.size(), 3u);
  EXPECT_EQ(agg.rows[0][0].GetText(), "a");
  EXPECT_EQ(agg.rows[0][2].GetInt4(), 3);
  const auto& arr_a = agg.rows[0][1].GetArray();
  ASSERT_EQ(arr_a.size(), 3u);
  EXPECT_EQ(arr_a[0], arr_a[1]);
  EXPECT_EQ(
      arr_a[2],
      Value::ParseFromText(LogicalType::Geometry(), "POINT EMPTY").value());

  EXPECT_EQ(agg.rows[1][0].GetText(), "b");
  const auto& arr_b = agg.rows[1][1].GetArray();
  ASSERT_EQ(arr_b.size(), 3u);
  EXPECT_TRUE(arr_b[1].IsNull());
  EXPECT_EQ(arr_b[2].GetGeometryBytes(), big_poly_rsg1.value());

  EXPECT_EQ(agg.rows[2][0].GetText(), "c");
  const auto& arr_c = agg.rows[2][1].GetArray();
  ASSERT_EQ(arr_c.size(), 2u);
  EXPECT_TRUE(arr_c[1].IsNull());

  // 4. Equality JOIN & B-Tree index lookup on GEOMETRY.
  QueryResult joined = ExecOk(*sess,
                              "SELECT r.id, l.tag FROM geo_rel r "
                              "JOIN geo_lookup l ON r.g = l.g "
                              "ORDER BY r.id");
  ASSERT_EQ(joined.rows.size(), 5u);
  EXPECT_EQ(joined.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(joined.rows[0][1].GetText(), "pt_4326");
  EXPECT_EQ(joined.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(joined.rows[1][1].GetText(), "pt_4326");
  EXPECT_EQ(joined.rows[2][0].GetInt4(), 3);
  EXPECT_EQ(joined.rows[2][1].GetText(), "empty_pt");
  EXPECT_EQ(joined.rows[3][0].GetInt4(), 4);
  EXPECT_EQ(joined.rows[3][1].GetText(), "pt_3857");
  EXPECT_EQ(joined.rows[4][0].GetInt4(), 7);
  EXPECT_EQ(joined.rows[4][1].GetText(), "empty_pt");

  ExecOk(*sess, "SET enable_seqscan = off");
  const std::string idx_plan =
      ExplainText(*sess,
                  "EXPLAIN SELECT id FROM geo_rel "
                  "WHERE g = 'SRID=4326;POINT(1 2)'::geometry ORDER BY id");
  EXPECT_NE(idx_plan.find("IndexScan"), std::string::npos) << idx_plan;
  EXPECT_NE(idx_plan.find("idx_geo_rel_g"), std::string::npos) << idx_plan;

  QueryResult idx_lookup = ExecOk(
      *sess,
      "SELECT id FROM geo_rel WHERE g = 'SRID=4326;POINT(1 2)'::geometry "
      "ORDER BY id");
  ExecOk(*sess, "SET enable_seqscan = on");
  ASSERT_EQ(idx_lookup.rows.size(), 2u);
  EXPECT_EQ(idx_lookup.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(idx_lookup.rows[1][0].GetInt4(), 2);

  // 5. ANALYZE populates TableStats cleanly with accurate `avg_width` and zero
  //    crashes on large/empty/NULL GEOMETRY rows.
  ExecOk(*sess, "ANALYZE geo_rel");
  auto tbl = db_->catalog()->GetTable("public", "geo_rel");
  ASSERT_TRUE(tbl.ok());
  auto stats = db_->catalog()->GetTableStats(tbl.value()->table_id);
  ASSERT_NE(stats, nullptr);
  EXPECT_EQ(stats->row_count, 8u);
  ASSERT_EQ(stats->column_stats.size(), 3u);
  const ColumnStats& g_stats = stats->column_stats[2];
  EXPECT_NEAR(g_stats.null_frac, 0.25, 1e-6);
  EXPECT_GE(g_stats.ndv, 4u);
  // 8 rows include one >16 KB polygon -> average width exceeds 2,000 bytes.
  EXPECT_GT(g_stats.avg_width, 2000);
}

}  // namespace
}  // namespace rocksql
