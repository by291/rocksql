// =============================================================================
// tests/integration/spatial_index_scan_integration_test.cpp
// =============================================================================
//
// End-to-end SQL integration, differential fuzzing, fault parity, and HTAP
// concurrency verification suite for Spatial Stage 2B (`SpatialIndexScan`):
//   1. Differential fuzzing across all 12 predicates, AND/OR DNF, TOASTed
//      polygons, EMPTY/NULLs, GENERATED STORED columns (`USING gist`), and
//      Euclidean KNN (`<->` / `ST_Distance`).
//   2. Antimeridian (`±180°`) and polar (`±89.5°`) spherical LBS parity.
//   3. Strict `22023` fault parity (mixed-SRID, lon=200, NaN), no-fault EMPTY/
//      NULL parity, `ST_Equals(EMPTY)`, and `NULLS FIRST` / `NULLS LAST` guards.
//   4. Prepared statements (`$1`/`$2`), Generic Plan adoption/invalidation, and
//      `REPEATABLE READ` snapshot visibility across `CREATE INDEX`.
//   5. HTAP concurrency: RYOW/SAVEPOINT, MVCC compaction/VACUUM, SSI `40001`,
//      `TRUNCATE TABLE` historical fallback, and concurrent OLTP/OLAP workers.
//   6. `EXPLAIN (ANALYZE, BUFFERS)` telemetry, LRU eviction, timeout, and OOM
//      budget fallback.
// =============================================================================

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "spatial_index/spatial_index.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Builds a closed valid 2D polygon ring with `num_segments + 1` vertices whose
// trigonometric mantissas resist ZSTD/LZ4 compression so `RSG1` (>16 KB at
// 1,050 segments) reliably externalizes into `cf_blob` via TOAST.
std::string MakeLargePolygonEwkt(size_t num_segments, double cx, double cy,
                                 double radius_base = 5.0,
                                 int32_t srid = 4326) {
  constexpr double kTwoPi = 6.28318530717958647692;
  std::string out = fmt::format("SRID={};POLYGON((", srid);
  double first_x = 0.0;
  double first_y = 0.0;
  for (size_t i = 0; i < num_segments; ++i) {
    const double angle =
        (kTwoPi * static_cast<double>(i)) / static_cast<double>(num_segments);
    const double r = radius_base + 0.35 * std::sin(7.0 * angle) +
                     0.001 * static_cast<double>(i % 13);
    const double x = cx + r * std::cos(angle);
    const double y = cy + r * std::sin(angle);
    if (i == 0) {
      first_x = x;
      first_y = y;
    } else {
      out += ", ";
    }
    fmt::format_to(std::back_inserter(out), "{:.9f} {:.9f}", x, y);
  }
  fmt::format_to(std::back_inserter(out), ", {:.9f} {:.9f}))", first_x,
                 first_y);
  return out;
}

std::string MakePointEwkt(double x, double y, int32_t srid = 4326) {
  return fmt::format("SRID={};POINT({:.6f} {:.6f})", srid, x, y);
}

std::string MakeBoxEwkt(double min_x, double min_y, double max_x, double max_y,
                        int32_t srid = 4326) {
  return fmt::format(
      "SRID={};POLYGON(({:.6f} {:.6f}, {:.6f} {:.6f}, {:.6f} {:.6f}, "
      "{:.6f} {:.6f}, {:.6f} {:.6f}))",
      srid, min_x, min_y, max_x, min_y, max_x, max_y, min_x, max_y, min_x,
      min_y);
}

std::string MakeLineEwkt(double x1, double y1, double x2, double y2,
                         int32_t srid = 4326) {
  return fmt::format("SRID={};LINESTRING({:.6f} {:.6f}, {:.6f} {:.6f})", srid,
                     x1, y1, x2, y2);
}

std::string CanonicalValueText(const Value& val, const TimeZoneSpec* tz) {
  if (val.IsNull()) {
    return "<NULL>";
  }
  if (val.Type().id == TypeId::FLOAT8) {
    const double d = val.GetFloat8();
    if (std::isnan(d)) {
      return "NaN";
    }
    return fmt::format("{:.9g}", d == 0.0 ? 0.0 : d);
  }
  return val.ToPgText(tz);
}

std::string CanonicalRowText(const std::vector<Value>& row,
                             const TimeZoneSpec* tz) {
  std::string line;
  for (size_t c = 0; c < row.size(); ++c) {
    if (c > 0) {
      line.push_back('|');
    }
    line += CanonicalValueText(row[c], tz);
  }
  return line;
}

std::vector<std::string> CanonicalizeRows(const QueryResult& qr,
                                          const TimeZoneSpec* tz, bool sorted) {
  std::vector<std::string> lines;
  lines.reserve(qr.rows.size());
  for (const auto& row : qr.rows) {
    lines.push_back(CanonicalRowText(row, tz));
  }
  if (sorted) {
    std::sort(lines.begin(), lines.end());
  }
  return lines;
}

std::optional<uint64_t> ParseTelemetryUint64(std::string_view text,
                                             std::string_view key) {
  std::string prefix(key);
  prefix.push_back('=');
  const size_t pos = text.find(prefix);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  const char* begin = text.data() + pos + prefix.size();
  const char* end = text.data() + text.size();
  uint64_t out = 0;
  auto [ptr, ec] = std::from_chars(begin, end, out);
  if (ec != std::errc{}) {
    return std::nullopt;
  }
  return out;
}

class SpatialIndexScanIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ =
        fs::temp_directory_path() /
        fmt::format("rocksql_spatial_scan_integ_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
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

  std::string RunExplainQuery(Session& sess, std::string_view explain_prefix,
                              std::string_view sql) {
    QueryResult qr = ExecOk(sess, fmt::format("{} {}", explain_prefix, sql));
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::string ExplainText(Session& sess, std::string_view sql) {
    return RunExplainQuery(sess, "EXPLAIN", sql);
  }

  std::string ExplainAnalyzeBuffersText(Session& sess, std::string_view sql) {
    return RunExplainQuery(sess, "EXPLAIN (ANALYZE, BUFFERS)", sql);
  }

  std::string ScalarText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    if (qr.rows.size() != 1u) {
      ADD_FAILURE() << "Expected 1 row (got " << qr.rows.size()
                    << ") for SQL:\n  " << sql;
      return {};
    }
    if (qr.rows[0].empty()) {
      ADD_FAILURE() << "Expected >= 1 column for SQL:\n  " << sql;
      return {};
    }
    if (qr.rows[0][0].IsNull()) {
      return {};
    }
    return qr.rows[0][0].ToPgText(sess.effective_timezone().get());
  }

  Result<PortalExecuteResult> RunPreparedRaw(
      Session& sess, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& params = {},
      const std::string& portal_name = "") {
    Status bst = sess.BindText(portal_name, stmt_name, params);
    if (!bst.ok()) {
      return bst;
    }
    auto eres = sess.ExecutePortal(portal_name, /*max_rows=*/0);
    (void)sess.ClosePortal(portal_name);
    sess.Sync();
    return eres;
  }

  PortalExecuteResult RunPreparedOk(
      Session& sess, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& params = {},
      const std::string& portal_name = "") {
    auto res = RunPreparedRaw(sess, stmt_name, params, portal_name);
    EXPECT_TRUE(res.ok()) << "Prepared execution failed (" << stmt_name
                          << "): " << (res.ok() ? "" : res.status().message());
    if (!res.ok()) {
      return PortalExecuteResult{};
    }
    return std::move(res).value();
  }

  std::string PreparedExplainText(
      Session& sess, const std::string& exp_stmt_name,
      const std::vector<std::optional<std::string>>& params = {}) {
    auto res = RunPreparedOk(sess, exp_stmt_name, params);
    std::string out;
    for (const auto& row : res.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  void AssertPreparedPlans(
      Session& sess, const std::string& exp_stmt_name,
      const std::vector<std::optional<std::string>>& params,
      std::string_view expected_substr = {}) {
    ExecOk(sess, "SET spatial.enable_indexscan = on");
    const std::string p_on = PreparedExplainText(sess, exp_stmt_name, params);
    EXPECT_NE(p_on.find("SpatialIndexScan"), std::string::npos) << p_on;
    if (!expected_substr.empty()) {
      EXPECT_NE(p_on.find(expected_substr), std::string::npos) << p_on;
    }
    ExecOk(sess, "SET spatial.enable_indexscan = off");
    const std::string p_off = PreparedExplainText(sess, exp_stmt_name, params);
    EXPECT_EQ(p_off.find("SpatialIndexScan"), std::string::npos) << p_off;
    EXPECT_NE(p_off.find("SeqScan"), std::string::npos) << p_off;
    ExecOk(sess, "SET spatial.enable_indexscan = on");
  }

  void AssertStmtStats(Session& sess, const std::string& stmt_name,
                       bool expect_generic, uint64_t expected_inv,
                       std::optional<uint64_t> expected_gen = std::nullopt) {
    auto st = sess.GetPreparedStatementStats(stmt_name);
    ASSERT_TRUE(st.has_value()) << stmt_name;
    EXPECT_EQ(st->has_cached_generic_plan, expect_generic) << stmt_name;
    EXPECT_EQ(st->cache_invalidations, expected_inv) << stmt_name;
    if (expected_gen.has_value()) {
      EXPECT_EQ(st->generic_plan_executions, *expected_gen) << stmt_name;
    }
  }

  std::set<std::string> ListLiveBlobKeysForTable(std::string_view table_name) {
    auto tbl_res = db_->catalog()->GetTable("public", table_name);
    EXPECT_TRUE(tbl_res.ok());
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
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

  // Executes `sql` with `spatial.enable_indexscan = on` and `off`, verifying:
  //   1. `EXPLAIN` selects `SpatialIndexScan` when `on` (if
  //      `expect_spatial_index == true`) and `SeqScan` when `off`.
  //   2. Unordered row-sets match 100%.
  void AssertFilterParity(Session& sess, std::string_view sql,
                          bool expect_spatial_index = true,
                          std::string_view expected_explain_substr = {}) {
    ExecOk(sess, "SET spatial.enable_indexscan = on");
    const std::string plan_on = ExplainText(sess, sql);
    if (expect_spatial_index) {
      EXPECT_NE(plan_on.find("SpatialIndexScan"), std::string::npos)
          << "Expected SpatialIndexScan for:\n  " << sql << "\nPlan:\n"
          << plan_on;
      if (!expected_explain_substr.empty()) {
        EXPECT_NE(plan_on.find(expected_explain_substr), std::string::npos)
            << "Missing '" << expected_explain_substr << "' in plan for:\n  "
            << sql << "\nPlan:\n"
            << plan_on;
      }
    } else {
      EXPECT_EQ(plan_on.find("SpatialIndexScan"), std::string::npos)
          << "Unexpected SpatialIndexScan for:\n  " << sql << "\nPlan:\n"
          << plan_on;
    }

    QueryResult idx_res = ExecOk(sess, sql);

    ExecOk(sess, "SET spatial.enable_indexscan = off");
    const std::string plan_off = ExplainText(sess, sql);
    EXPECT_EQ(plan_off.find("SpatialIndexScan"), std::string::npos)
        << "Expected SeqScan when spatial.enable_indexscan = off for:\n  "
        << sql << "\nPlan:\n"
        << plan_off;
    EXPECT_NE(plan_off.find("SeqScan"), std::string::npos)
        << "Expected SeqScan when spatial.enable_indexscan = off for:\n  "
        << sql << "\nPlan:\n"
        << plan_off;
    QueryResult seq_res = ExecOk(sess, sql);
    ExecOk(sess, "SET spatial.enable_indexscan = on");

    const TimeZoneSpec* tz = sess.effective_timezone().get();
    EXPECT_EQ(CanonicalizeRows(idx_res, tz, /*sorted=*/true),
              CanonicalizeRows(seq_res, tz, /*sorted=*/true))
        << "Filter parity mismatch for SQL:\n  " << sql << "\nPlan:\n"
        << plan_on;
  }

  // Executes a KNN query `sql` (`SELECT id, ... ORDER BY dist LIMIT k [OFFSET
  // o]`) with `spatial.enable_indexscan = on` and `off`, verifying:
  //   1. `EXPLAIN` selects `SpatialIndexScan` (and `mode=knn` when
  //      `require_knn_mode == true`) when `on` and declines it when `off`.
  //   2. Exact distance-order (`NULLS LAST` or `NULLS FIRST`) and tie-group
  //      parity against `SeqScan + TopN` using `oracle_sql` (`SELECT id,
  //      <dist_expr> AS d FROM ... ORDER BY d, id`).
  void AssertKnnParity(Session& sess, std::string_view sql,
                       std::string_view oracle_sql,
                       std::optional<size_t> dist_col_idx,
                       bool expect_spatial_index = true,
                       std::string_view expected_explain_substr = {},
                       size_t offset = 0, bool nulls_first = false,
                       bool require_knn_mode = true) {
    ExecOk(sess, "SET spatial.enable_indexscan = on");
    const std::string plan_on = ExplainText(sess, sql);
    if (expect_spatial_index) {
      EXPECT_NE(plan_on.find("SpatialIndexScan"), std::string::npos)
          << "Expected SpatialIndexScan for:\n  " << sql << "\nPlan:\n"
          << plan_on;
      if (require_knn_mode) {
        EXPECT_NE(plan_on.find("mode=knn"), std::string::npos)
            << "Expected mode=knn for:\n  " << sql << "\nPlan:\n"
            << plan_on;
      }
      if (!expected_explain_substr.empty()) {
        EXPECT_NE(plan_on.find(expected_explain_substr), std::string::npos)
            << "Missing '" << expected_explain_substr << "' in plan for:\n  "
            << sql << "\nPlan:\n"
            << plan_on;
      }
    } else {
      EXPECT_EQ(plan_on.find("SpatialIndexScan"), std::string::npos)
          << "Unexpected SpatialIndexScan for:\n  " << sql << "\nPlan:\n"
          << plan_on;
    }

    QueryResult idx_res = ExecOk(sess, sql);

    ExecOk(sess, "SET spatial.enable_indexscan = off");
    const std::string plan_off = ExplainText(sess, sql);
    EXPECT_EQ(plan_off.find("SpatialIndexScan"), std::string::npos)
        << "Expected non-spatial fallback when spatial.enable_indexscan = "
           "off:\n  "
        << sql << "\nPlan:\n"
        << plan_off;
    if (expect_spatial_index) {
      EXPECT_NE(plan_off.find("SeqScan"), std::string::npos)
          << "Expected SeqScan+TopN when spatial.enable_indexscan = off:\n  "
          << sql << "\nPlan:\n"
          << plan_off;
    } else {
      EXPECT_TRUE(plan_off.find("SeqScan") != std::string::npos ||
                  plan_off.find("using PRIMARY") != std::string::npos)
          << "Expected SeqScan or PRIMARY scan when spatial.enable_indexscan = "
             "off:\n  "
          << sql << "\nPlan:\n"
          << plan_off;
    }
    QueryResult seq_res = ExecOk(sess, sql);
    ExecOk(sess, "SET spatial.enable_indexscan = on");

    VerifyKnnRowsMatch(sess, idx_res, seq_res, oracle_sql, dist_col_idx, offset,
                       nulls_first, sql, plan_on);
  }

  // Validates KNN distance monotonicity, null ordering, and exact row/tie-group
  // parity using `oracle_sql` (or `oracle_fn`) when tie ordering differs.
  void VerifyKnnRowsMatch(
      Session& sess, const QueryResult& idx_res, const QueryResult& seq_res,
      std::string_view oracle_sql, std::optional<size_t> dist_col_idx,
      size_t offset, bool nulls_first, std::string_view label,
      std::string_view plan_on,
      const std::function<QueryResult()>& custom_oracle = {}) {
    ASSERT_EQ(idx_res.rows.size(), seq_res.rows.size())
        << "KNN row count mismatch for:\n  " << label << "\nPlan:\n"
        << plan_on;

    const TimeZoneSpec* tz = sess.effective_timezone().get();
    if (dist_col_idx.has_value()) {
      const size_t dcol = *dist_col_idx;
      bool seen_null = false;
      bool seen_non_null = false;
      double prev_dist = -1.0;
      for (size_t i = 0; i < idx_res.rows.size(); ++i) {
        const Value& iv = idx_res.rows[i][dcol];
        const Value& sv = seq_res.rows[i][dcol];
        EXPECT_EQ(iv.IsNull(), sv.IsNull())
            << "NULL mismatch at row " << i << " for:\n  " << label;
        if (iv.IsNull()) {
          if (nulls_first) {
            EXPECT_FALSE(seen_non_null)
                << "NULL after non-NULL under NULLS FIRST at row " << i
                << " for:\n  " << label;
          }
          seen_null = true;
        } else {
          if (!nulls_first) {
            EXPECT_FALSE(seen_null)
                << "Non-NULL after NULL at row " << i << " for:\n  " << label;
          }
          const double idist = iv.GetFloat8();
          const double sdist = sv.GetFloat8();
          EXPECT_NEAR(idist, sdist, 1e-7)
              << "Distance mismatch at row " << i << " for:\n  " << label;
          if (seen_non_null) {
            EXPECT_GE(idist + 1e-12, prev_dist)
                << "Non-monotonic distance at row " << i << " for:\n  "
                << label;
          }
          seen_non_null = true;
          prev_dist = idist;
        }
      }
    }

    if (CanonicalizeRows(idx_res, tz, /*sorted=*/false) ==
        CanonicalizeRows(seq_res, tz, /*sorted=*/false)) {
      return;
    }

    // Distance tie-group fallback check against full exact `SeqScan` oracle
    // (`SELECT id, <dist> AS d ... ORDER BY d, id`).
    QueryResult oracle;
    if (custom_oracle) {
      oracle = custom_oracle();
    } else {
      ExecOk(sess, "SET spatial.enable_indexscan = off");
      oracle = ExecOk(sess, oracle_sql);
      ExecOk(sess, "SET spatial.enable_indexscan = on");
    }

    ASSERT_GE(oracle.rows.size(), offset + idx_res.rows.size())
        << "Oracle returned too few rows for:\n  " << label;

    struct OracleDist {
      bool is_null = false;
      double val = 0.0;
    };
    std::unordered_map<int32_t, OracleDist> id_to_dist;
    id_to_dist.reserve(oracle.rows.size());
    for (const auto& r : oracle.rows) {
      ASSERT_GE(r.size(), 2u);
      const bool is_null = r[1].IsNull();
      id_to_dist.emplace(r[0].GetInt4(),
                         OracleDist{is_null, is_null ? 0.0 : r[1].GetFloat8()});
    }
    auto same_bucket = [](const OracleDist& a, const OracleDist& b) noexcept {
      if (a.is_null != b.is_null) {
        return false;
      }
      return a.is_null || std::abs(a.val - b.val) <= 1e-9;
    };

    std::unordered_set<int32_t> seen_ids;
    seen_ids.reserve(idx_res.rows.size());
    for (size_t i = 0; i < idx_res.rows.size(); ++i) {
      const int32_t idx_id = idx_res.rows[i][0].GetInt4();
      EXPECT_TRUE(seen_ids.insert(idx_id).second)
          << "Duplicate id " << idx_id << " in KNN result for:\n  " << label;
      const auto it = id_to_dist.find(idx_id);
      ASSERT_NE(it, id_to_dist.end())
          << "KNN returned row id " << idx_id
          << " that did not satisfy WHERE filter in:\n  " << label;
      const auto& expected_row = oracle.rows[offset + i];
      const OracleDist expected_d{
          expected_row[1].IsNull(),
          expected_row[1].IsNull() ? 0.0 : expected_row[1].GetFloat8()};
      EXPECT_TRUE(same_bucket(it->second, expected_d))
          << "Row id " << idx_id << " at rank " << i << " has wrong distance ("
          << (it->second.is_null ? -1.0 : it->second.val) << " vs "
          << (expected_d.is_null ? -1.0 : expected_d.val) << ") for:\n  "
          << label << "\nPlan:\n"
          << plan_on;
    }
  }

  void AssertFaultParityImpl(Session& sess, std::string_view sql,
                             SqlState expected_state, bool expect_spatial_index,
                             bool use_savepoint) {
    auto run_probe = [&](bool index_on) {
      ExecOk(sess, index_on ? "SET spatial.enable_indexscan = on"
                            : "SET spatial.enable_indexscan = off");
      const std::string plan = ExplainText(sess, sql);
      if (index_on) {
        if (expect_spatial_index) {
          EXPECT_NE(plan.find("SpatialIndexScan"), std::string::npos) << plan;
        }
      } else {
        EXPECT_EQ(plan.find("SpatialIndexScan"), std::string::npos) << plan;
        EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
      }
      if (use_savepoint) {
        ExecOk(sess, "SAVEPOINT sp_fault");
      }
      Status st = ExecErr(sess, sql);
      EXPECT_EQ(st.sql_state(), expected_state)
          << (index_on ? "Index" : "SeqScan") << " wrong SQLSTATE for:\n  "
          << sql << "\n  msg: " << st.message();
      if (use_savepoint) {
        ExecOk(sess, "ROLLBACK TO SAVEPOINT sp_fault");
        ExecOk(sess, "RELEASE SAVEPOINT sp_fault");
      }
    };

    run_probe(/*index_on=*/true);
    run_probe(/*index_on=*/false);
    ExecOk(sess, "SET spatial.enable_indexscan = on");
  }

  void AssertFaultParity(Session& sess, std::string_view sql,
                         SqlState expected_state,
                         bool expect_spatial_index = true) {
    AssertFaultParityImpl(sess, sql, expected_state, expect_spatial_index,
                          /*use_savepoint=*/false);
  }

  void AssertFaultParityInTxn(Session& sess, std::string_view sql,
                              SqlState expected_state,
                              bool expect_spatial_index = true) {
    AssertFaultParityImpl(sess, sql, expected_state, expect_spatial_index,
                          /*use_savepoint=*/true);
  }

  fs::path root_dir_;
  fs::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Differential Fuzzing: All 12 Predicates, AND/OR, TOAST, GENERATED & KNN
// =============================================================================

TEST_F(SpatialIndexScanIntegrationTest,
       DifferentialFuzzAllPredicatesAndFilteredKnn) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE fuzz_geo ("
         "  id INT PRIMARY KEY,"
         "  cat INT NOT NULL,"
         "  score FLOAT8 NOT NULL,"
         "  geom GEOMETRY"
         ") WITH (toast_threshold = 2048, toast_compression = 'zstd')");

  // Populate 320 multi-shape SRID=4326 geometries:
  //   - id 1..150:   Points across [-30, 30] x [-25, 25] including grid
  //                  vertices, polygon boundary contacts, and collocated pairs
  //   - id 151..210: LineStrings (crossers, touches, wide diagonals for disjoint
  //                  AND testing)
  //   - id 211..275: Polygons (rectangles, triangles, polygons with holes,
  //                  overlapping squares, wide spanning strips)
  //   - id 276..295: >16 KB TOASTed 1,050-vertex polygons (`cf_blob`)
  //   - id 296..307: EMPTY geometries (POINT / LINESTRING / POLYGON EMPTY)
  //   - id 308..320: SQL NULL geometries
  {
    std::mt19937 data_rng(20261217);
    std::uniform_real_distribution<double> u_coord(-28.0, 28.0);
    std::string batch = "INSERT INTO fuzz_geo VALUES ";
    bool first = true;
    auto add_row = [&](int id, int cat, double score,
                       std::string_view geom_sql) {
      if (!first) {
        batch += ", ";
      }
      first = false;
      fmt::format_to(std::back_inserter(batch), "({}, {}, {:.3f}, {})", id, cat,
                     score, geom_sql);
    };

    for (int id = 1; id <= 150; ++id) {
      double x = 0.0;
      double y = 0.0;
      if (id <= 40) {
        // Structured integer grid [0..7] x [0..4] for exact boundary/touches/
        // equals hits.
        x = static_cast<double>((id - 1) % 8) * 2.0;
        y = static_cast<double>((id - 1) / 8) * 2.0;
      } else if (id <= 46) {
        // Intentional collocated duplicate cluster at (5.0, 5.0).
        x = 5.0;
        y = 5.0;
      } else {
        x = u_coord(data_rng);
        y = u_coord(data_rng);
      }
      add_row(id, id % 5, static_cast<double>(id % 100),
              fmt::format("'{}'", MakePointEwkt(x, y, 4326)));
    }

    for (int id = 151; id <= 210; ++id) {
      const int idx = id - 151;
      std::string line_wkt;
      if (idx < 10) {
        // Wide lines spanning disjoint left/right boxes [-22,-18] and [18,22].
        const double y = static_cast<double>(idx - 4) * 1.5;
        line_wkt = MakeLineEwkt(-25.0, y, 25.0, y, 4326);
      } else if (idx < 20) {
        // Boundary-touching lines along x = 4.0 and y = 4.0.
        const double d = static_cast<double>(idx - 10);
        line_wkt = MakeLineEwkt(4.0, d, 10.0, d + 2.0, 4326);
      } else {
        const double x1 = u_coord(data_rng);
        const double y1 = u_coord(data_rng);
        const double x2 = std::clamp(x1 + 6.0, -35.0, 35.0);
        const double y2 = std::clamp(y1 + 4.0, -35.0, 35.0);
        line_wkt = MakeLineEwkt(x1, y1, x2, y2, 4326);
      }
      add_row(id, id % 5, static_cast<double>(id % 100),
              fmt::format("'{}'", line_wkt));
    }

    for (int id = 211; id <= 275; ++id) {
      const int idx = id - 211;
      std::string poly_wkt;
      if (idx < 8) {
        // Wide spanning polygons bridging disjoint boxes [-22,-18] and [18,22].
        const double y0 = static_cast<double>(idx) * 2.0 - 8.0;
        poly_wkt = MakeBoxEwkt(-24.0, y0, 24.0, y0 + 1.5, 4326);
      } else if (idx < 14) {
        // Polygons with an interior hole [x+1..x+3] x [y+1..y+3].
        const double x0 = static_cast<double>(idx - 8) * 3.0;
        const double y0 = 0.0;
        poly_wkt = fmt::format(
            "SRID=4326;POLYGON(({0} {1}, {2} {1}, {2} {3}, {0} {3}, {0} {1}), "
            "({4} {5}, {4} {6}, {7} {6}, {7} {5}, {4} {5}))",
            x0, y0, x0 + 6.0, y0 + 6.0, x0 + 1.5, y0 + 1.5, y0 + 4.5, x0 + 4.5);
      } else {
        const double x0 = u_coord(data_rng);
        const double y0 = u_coord(data_rng);
        poly_wkt = MakeBoxEwkt(x0, y0, x0 + 5.0, y0 + 4.0, 4326);
      }
      add_row(id, id % 5, static_cast<double>(id % 100),
              fmt::format("'{}'", poly_wkt));
    }

    for (int id = 276; id <= 295; ++id) {
      const int idx = id - 276;
      const double cx =
          (idx < 4) ? 0.0 : static_cast<double>((idx % 5) - 2) * 25.0;
      const double cy =
          (idx < 4) ? 0.0 : static_cast<double>((idx / 5) - 2) * 15.0;
      const double r = (idx < 4) ? 26.0 : 4.5;
      const std::string poly = MakeLargePolygonEwkt(1050, cx, cy, r, 4326);
      auto rsg1 = geometry_codec::ParseText(poly);
      ASSERT_TRUE(rsg1.ok());
      ASSERT_GT(rsg1.value().size(), 16u * 1024u);
      add_row(id, id % 5, static_cast<double>(id % 100),
              fmt::format("'{}'", poly));
    }

    for (int id = 296; id <= 307; ++id) {
      const char* ewkt = (id % 3 == 0)
                             ? "'SRID=4326;POINT EMPTY'"
                             : ((id % 3 == 1) ? "'SRID=4326;LINESTRING EMPTY'"
                                              : "'SRID=4326;POLYGON EMPTY'");
      add_row(id, id % 5, static_cast<double>(id % 100), ewkt);
    }

    for (int id = 308; id <= 320; ++id) {
      add_row(id, id % 5, static_cast<double>(id % 100), "NULL");
    }

    ExecOk(*sess, batch);
  }

  ASSERT_EQ(ListLiveBlobKeysForTable("fuzz_geo").size(), 20u);
  ExecOk(*sess, "CREATE INDEX idx_fuzz_geom ON fuzz_geo USING gist (geom)");
  ExecOk(*sess, "ANALYZE fuzz_geo");

  // 1a. Deterministic parity across ALL 12 predicates (both arg orders),
  //     pure `&&` zero-column COUNT(*), disjoint AND on polygons/linestrings,
  //     and TOASTed polygon hits.
  AssertFilterParity(
      *sess,
      "SELECT COUNT(*) FROM fuzz_geo "
      "WHERE geom && 'SRID=4326;POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))'",
      /*expect_spatial_index=*/true, "cols=[]");
  AssertFilterParity(*sess,
                     "SELECT COUNT(*) FROM fuzz_geo "
                     "WHERE (geom && 'SRID=4326;POINT(5 5)' AND "
                     "       geom && 'SRID=4326;POINT(4 4)') OR "
                     "      geom && 'SRID=4326;POINT(-20 0)'",
                     /*expect_spatial_index=*/true, "cols=[]");

  // Disjoint AND boxes: [-22,-18] and [18,22] are separated by 36 degrees,
  // yet wide lines, wide strips, and r=26 TOASTed polygons satisfy both!
  AssertFilterParity(
      *sess,
      "SELECT id FROM fuzz_geo "
      "WHERE geom && 'SRID=4326;POLYGON((-22 -2, -18 -2, -18 2, -22 2, -22 "
      "-2))' "
      "  AND geom && 'SRID=4326;POLYGON((18 -2, 22 -2, 22 2, 18 2, 18 -2))'",
      /*expect_spatial_index=*/true);
  AssertFilterParity(*sess,
                     "SELECT id FROM fuzz_geo "
                     "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((-22 -2, "
                     "-18 -2, -18 2, -22 2, -22 -2))') "
                     "  AND ST_Intersects(geom, 'SRID=4326;POLYGON((18 -2, 22 "
                     "-2, 22 2, 18 2, 18 -2))')",
                     /*expect_spatial_index=*/true);

  // Filtered KNN over disjoint AND boxes (2D histogram estimates 0 rows, so
  // CBO legitimately chooses `mode=filter` + `TopN` over KNN heap setup;
  // `emit_dist=true` is exercised extensively by the randomized fuzz queries).
  AssertKnnParity(
      *sess,
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fuzz_geo "
      "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((-22 -2, -18 -2, -18 2, "
      "-22 2, -22 -2))') "
      "  AND geom && 'SRID=4326;POLYGON((18 -2, 22 -2, 22 2, 18 2, 18 -2))' "
      "ORDER BY d LIMIT 8",
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fuzz_geo "
      "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((-22 -2, -18 -2, -18 2, "
      "-22 2, -22 -2))') "
      "  AND geom && 'SRID=4326;POLYGON((18 -2, 22 -2, 22 2, 18 2, 18 -2))' "
      "ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true,
      /*expected_explain_substr=*/{}, /*offset=*/0, /*nulls_first=*/false,
      /*require_knn_mode=*/false);

  // Direct hit on >16 KB TOASTed polygon centered at (50, 15) and KNN touching
  // TOASTed polygons (verifying actual TOAST externalized decode on ST_Area).
  const std::string toast_hit_sql =
      "SELECT id, ST_Area(geom) FROM fuzz_geo "
      "WHERE ST_Contains(geom, 'SRID=4326;POINT(50 15)')";
  AssertFilterParity(*sess, toast_hit_sql, /*expect_spatial_index=*/true);
  {
    QueryResult toast_rows = ExecOk(*sess, toast_hit_sql);
    ASSERT_FALSE(toast_rows.rows.empty());
    bool saw_toasted_row = false;
    for (const auto& r : toast_rows.rows) {
      if (r[0].GetInt4() >= 276 && r[0].GetInt4() <= 295) {
        saw_toasted_row = true;
        EXPECT_GT(r[1].GetFloat8(), 0.0);
      }
    }
    EXPECT_TRUE(saw_toasted_row);
  }
  AssertKnnParity(*sess,
                  "SELECT id, ST_Distance(geom, 'SRID=4326;POINT(50 15)') AS d "
                  "FROM fuzz_geo ORDER BY d LIMIT 6 OFFSET 2",
                  "SELECT id, ST_Distance(geom, 'SRID=4326;POINT(50 15)') AS d "
                  "FROM fuzz_geo ORDER BY d, id",
                  /*dist_col_idx=*/1, /*expect_spatial_index=*/true, "offset=2",
                  /*offset=*/2);

  // 1b. >= 160 deterministic-seed randomized queries across all 12 predicates,
  //     argument symmetry, AND/OR DNF, KNN (<-> & ST_Distance), LIMIT/OFFSET,
  //     WHERE+ORDER BY+LIMIT, COUNT(*), and emit_dist=true.
  std::mt19937 rng(0x5A2B2026u);
  std::uniform_real_distribution<double> q_xy(-26.0, 26.0);
  std::uniform_real_distribution<double> q_size(1.5, 14.0);
  std::uniform_real_distribution<double> q_rad(1.0, 12.0);
  std::uniform_int_distribution<int> cat_dist(0, 4);
  std::uniform_int_distribution<int> limit_dist(1, 20);
  std::uniform_int_distribution<int> offset_dist(0, 6);

  auto rand_pt = [&]() {
    return MakePointEwkt(q_xy(rng), q_xy(rng), 4326);
  };
  auto rand_box = [&]() {
    const double x0 = q_xy(rng);
    const double y0 = q_xy(rng);
    return MakeBoxEwkt(x0, y0, x0 + q_size(rng), y0 + q_size(rng), 4326);
  };
  auto rand_line = [&]() {
    const double x0 = q_xy(rng);
    const double y0 = q_xy(rng);
    return MakeLineEwkt(x0, y0, x0 + q_size(rng), y0 + q_size(rng), 4326);
  };

  auto build_single_pred = [&](int pred_kind, bool flip_args) -> std::string {
    auto fmt_bin = [&](std::string_view fn, std::string_view q) {
      return flip_args ? fmt::format("{}('{}', geom)", fn, q)
                       : fmt::format("{}(geom, '{}')", fn, q);
    };
    auto grid_pt = [&]() {
      return MakePointEwkt(static_cast<double>(rng() % 8) * 2.0,
                           static_cast<double>(rng() % 5) * 2.0, 4326);
    };
    switch (pred_kind) {
      case 0: {
        const std::string q = rand_box();
        return flip_args ? fmt::format("'{}' && geom", q)
                         : fmt::format("geom && '{}'", q);
      }
      case 1:
        return fmt_bin("ST_Intersects", rand_box());
      case 2:
        return fmt_bin("ST_Contains", flip_args ? rand_box() : grid_pt());
      case 3:
        return fmt_bin("ST_Within", flip_args ? grid_pt() : rand_box());
      case 4:
        return fmt_bin("ST_Covers",
                       flip_args ? rand_box() : MakePointEwkt(4.0, 2.0, 4326));
      case 5:
        return fmt_bin("ST_CoveredBy",
                       flip_args ? MakePointEwkt(4.0, 2.0, 4326) : rand_box());
      case 6:
        return fmt_bin("ST_Touches", MakeBoxEwkt(4.0, 0.0, 8.0, 4.0, 4326));
      case 7:
        return fmt_bin("ST_Crosses", rand_line());
      case 8:
        return fmt_bin("ST_Overlaps", rand_box());
      case 9: {
        const std::string q =
            (rng() % 3 == 0)
                ? std::string("SRID=4326;POINT EMPTY")
                : ((rng() % 2 == 0)
                       ? MakePointEwkt(5.0, 5.0, 4326)
                       : MakeBoxEwkt(-24.0, -8.0, 24.0, -6.5, 4326));
        return fmt_bin("ST_Equals", q);
      }
      case 10: {
        const std::string q = rand_pt();
        const double r = q_rad(rng);
        return flip_args ? fmt::format("ST_DWithin('{}', geom, {:.3f})", q, r)
                         : fmt::format("ST_DWithin(geom, '{}', {:.3f})", q, r);
      }
      default: {
        const std::string q = rand_pt();
        const double m = 50000.0 + static_cast<double>(rng() % 450000);
        return flip_args
                   ? fmt::format("ST_DWithinSphere('{}', geom, {:.1f})", q, m)
                   : fmt::format("ST_DWithinSphere(geom, '{}', {:.1f})", q, m);
      }
    }
  };

  int fuzz_queries_run = 0;

  // Phase 1 (48 queries): Every single one of the 12 predicates x 2 arg orders
  // x 2 iterations.
  for (int pred = 0; pred < 12; ++pred) {
    for (int flip = 0; flip < 2; ++flip) {
      for (int iter = 0; iter < 2; ++iter) {
        const std::string cond = build_single_pred(pred, flip == 1);
        const std::string sql =
            (iter == 0 && pred == 0)
                ? fmt::format("SELECT COUNT(*) FROM fuzz_geo WHERE {}", cond)
                : fmt::format("SELECT id, cat FROM fuzz_geo WHERE {}", cond);
        AssertFilterParity(*sess, sql, /*expect_spatial_index=*/true);
        ++fuzz_queries_run;
      }
    }
  }

  // Phase 2 (56 queries): Randomized AND / OR DNF combinations + residual
  // attribute filters + zero-column COUNT(*) on pure && DNF.
  for (int i = 0; i < 56; ++i) {
    const int mode = i % 4;
    std::string sql;
    if (mode == 0) {
      // Multi-predicate AND + attribute filter.
      const std::string p1 = build_single_pred(i % 12, (i % 2) == 1);
      const std::string p2 = build_single_pred((i + 1) % 12, (i % 3) == 0);
      sql = fmt::format(
          "SELECT id, score FROM fuzz_geo WHERE ({}) AND ({}) AND cat >= {}",
          p1, p2, cat_dist(rng) % 3);
    } else if (mode == 1) {
      // Pure OR DNF across 2..4 branches.
      const int branches = 2 + (i % 3);
      std::string cond;
      for (int b = 0; b < branches; ++b) {
        if (b > 0) {
          cond += " OR ";
        }
        cond +=
            "(" + build_single_pred((i + b * 3) % 12, ((i + b) % 2) == 1) + ")";
      }
      sql = fmt::format("SELECT id FROM fuzz_geo WHERE {}", cond);
    } else if (mode == 2) {
      // Pure && AND/OR under COUNT(*) zero-column fast path.
      const std::string b1 = rand_box();
      const std::string b2 = rand_box();
      const std::string b3 = rand_box();
      sql = fmt::format(
          "SELECT COUNT(*) FROM fuzz_geo "
          "WHERE (geom && '{}' AND geom && '{}') OR geom && '{}'",
          b1, b2, b3);
    } else {
      // Disjoint AND boxes on polygons/linestrings + optional cat filter.
      const std::string left_box = MakeBoxEwkt(-23.0, -4.0, -17.0, 4.0, 4326);
      const std::string right_box = MakeBoxEwkt(17.0, -4.0, 23.0, 4.0, 4326);
      sql = fmt::format(
          "SELECT id FROM fuzz_geo "
          "WHERE ST_Intersects(geom, '{}') AND ST_Intersects(geom, '{}') "
          "  AND cat <= {}",
          left_box, right_box, 2 + (i % 3));
    }
    AssertFilterParity(*sess, sql, /*expect_spatial_index=*/true);
    ++fuzz_queries_run;
  }

  // Phase 3 (60 queries): Randomized Euclidean KNN (`<->` and `ST_Distance`),
  // symmetric `(q, geom)`, `LIMIT`/`OFFSET`, `WHERE ... ORDER BY ... LIMIT`,
  // `emit_dist=true`, and compound `ROUND((...)::numeric, 4)` projection.
  for (int i = 0; i < 60; ++i) {
    const std::string q = rand_pt();
    const int k = limit_dist(rng);
    const int off = (i % 3 == 0) ? offset_dist(rng) : 0;
    const bool use_fn = (i % 2 == 1);
    const bool flip = (i % 4 == 3);
    const std::string dist_expr =
        use_fn ? (flip ? fmt::format("ST_Distance('{}', geom)", q)
                       : fmt::format("ST_Distance(geom, '{}')", q))
               : fmt::format("geom <-> '{}'", q);

    std::string where_clause;
    if (i % 5 == 1) {
      where_clause =
          fmt::format("WHERE ST_DWithin(geom, '{}', {:.2f})", q, 18.0);
    } else if (i % 5 == 2) {
      where_clause = fmt::format("WHERE ST_Intersects(geom, '{}') AND cat = {}",
                                 rand_box(), cat_dist(rng));
    } else if (i % 5 == 3) {
      where_clause = fmt::format("WHERE geom && '{}'", rand_box());
    } else if (i % 5 == 4) {
      // Exercises NULLS LAST / EMPTY fallback when ST_Equals matches few/0
      // rows on a nullable column.
      where_clause =
          "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY') OR cat = 1";
    }

    const std::string lim_off = (off > 0)
                                    ? fmt::format("LIMIT {} OFFSET {}", k, off)
                                    : fmt::format("LIMIT {}", k);
    const std::string oracle_sql =
        fmt::format("SELECT id, {} AS d FROM fuzz_geo {} ORDER BY d, id",
                    dist_expr, where_clause);

    std::string sql;
    std::optional<size_t> dcol;
    std::string exp_substr;
    if (i % 3 == 0) {
      // Direct `emit_dist=true` via ORDER BY alias.
      sql = fmt::format("SELECT id, {} AS d FROM fuzz_geo {} ORDER BY d {}",
                        dist_expr, where_clause, lim_off);
      dcol = 1u;
      exp_substr = "emit_dist=true";
    } else if (i % 3 == 1) {
      // `emit_dist=false` (ID-only projection).
      sql = fmt::format("SELECT id FROM fuzz_geo {} ORDER BY {} {}",
                        where_clause, dist_expr, lim_off);
    } else {
      // Compound expression wrapping `emit_dist=true` + `PhysicalProjection`.
      sql = fmt::format(
          "SELECT id, ROUND(({})::numeric, 4) AS rd FROM fuzz_geo {} "
          "ORDER BY {} {}",
          dist_expr, where_clause, dist_expr, lim_off);
      exp_substr = "emit_dist=true";
    }

    const bool require_knn_mode = (i % 5 != 2);
    AssertKnnParity(*sess, sql, oracle_sql, dcol,
                    /*expect_spatial_index=*/true,
                    require_knn_mode ? exp_substr : std::string_view{},
                    static_cast<size_t>(off), /*nulls_first=*/false,
                    require_knn_mode);
    ++fuzz_queries_run;
  }

  ASSERT_GE(fuzz_queries_run, 150);

  // 1c. `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` indexed with
  //     `USING gist` (node_capacity = 8) + live INSERT/UPDATE/DELETE parity.
  ExecOk(*sess,
         "CREATE TABLE gen_places ("
         "  id INT PRIMARY KEY,"
         "  lon FLOAT8,"
         "  lat FLOAT8,"
         "  cat INT NOT NULL,"
         "  geom GEOMETRY(Point, 4326) GENERATED ALWAYS AS "
         "    (ST_Point(lon, lat, 4326)) STORED"
         ")");
  {
    std::string batch = "INSERT INTO gen_places (id, lon, lat, cat) VALUES ";
    for (int id = 1; id <= 250; ++id) {
      if (id > 1) {
        batch += ", ";
      }
      if (id > 240) {
        fmt::format_to(std::back_inserter(batch), "({}, NULL, 10.0, {})", id,
                       id % 4);
      } else {
        const double lon = -120.0 + static_cast<double>(id % 30) * 1.2;
        const double lat = 20.0 + static_cast<double>(id / 30) * 2.5;
        fmt::format_to(std::back_inserter(batch), "({}, {:.4f}, {:.4f}, {})",
                       id, lon, lat, id % 4);
      }
    }
    ExecOk(*sess, batch);
  }
  ExecOk(*sess,
         "CREATE INDEX idx_gen_rtree ON gen_places USING gist (geom) "
         "WITH (node_capacity = 8)");
  ExecOk(*sess, "ANALYZE gen_places");

  // Mutate underlying columns `lon`/`lat` so `GENERATED ALWAYS AS ... STORED`
  // updates propagate into the `USING gist` sidecar.
  ExecOk(*sess,
         "INSERT INTO gen_places (id, lon, lat, cat) "
         "VALUES (251, -100.001, 30.001, 1)");
  ExecOk(*sess,
         "UPDATE gen_places SET lon = -100.002, lat = 30.002 WHERE id = 1");
  ExecOk(*sess, "DELETE FROM gen_places WHERE id = 2");

  AssertFilterParity(
      *sess,
      "SELECT id FROM gen_places "
      "WHERE ST_Within(geom, 'SRID=4326;POLYGON((-102 28, -98 28, -98 32, "
      "-102 32, -102 28))') AND cat = 1",
      /*expect_spatial_index=*/true);
  AssertFilterParity(*sess,
                     "SELECT COUNT(*) FROM gen_places "
                     "WHERE geom && 'SRID=4326;POLYGON((-105 25, -95 25, -95 "
                     "35, -105 35, -105 25))'",
                     /*expect_spatial_index=*/true, "cols=[]");
  AssertFilterParity(
      *sess,
      "SELECT id FROM gen_places "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(-100 30)', 25000.0)",
      /*expect_spatial_index=*/true);
  AssertKnnParity(
      *sess,
      "SELECT id, geom <-> 'SRID=4326;POINT(-100 30)' AS d FROM gen_places "
      "ORDER BY d LIMIT 6",
      "SELECT id, geom <-> 'SRID=4326;POINT(-100 30)' AS d FROM gen_places "
      "ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true, "emit_dist=true");
  AssertKnnParity(
      *sess,
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(-100 30)') AS d "
      "FROM gen_places WHERE cat = 1 ORDER BY d LIMIT 5 OFFSET 1",
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(-100 30)') AS d "
      "FROM gen_places WHERE cat = 1 ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true, "metric=spherical",
      /*offset=*/1);
}

// =============================================================================
// 2. Antimeridian (±180°) & Polar (±89.5°) Spherical LBS Parity
// =============================================================================

TEST_F(SpatialIndexScanIntegrationTest,
       AntimeridianAndPolarSphericalLbsParity) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE globe_lbs ("
         "  id INT PRIMARY KEY,"
         "  region TEXT NOT NULL,"
         "  geom GEOMETRY(Geometry, 4326)"
         ")");

  {
    std::string batch = "INSERT INTO globe_lbs VALUES ";
    bool first = true;
    auto add_row = [&](int id, std::string_view region, std::string_view ewkt) {
      if (!first) {
        batch += ", ";
      }
      first = false;
      fmt::format_to(std::back_inserter(batch), "({}, '{}', {})", id, region,
                     ewkt);
    };

    // Global cities & background grid (ids 1..220).
    for (int id = 1; id <= 220; ++id) {
      const double lon = -170.0 + static_cast<double>((id * 17) % 340);
      const double lat = -75.0 + static_cast<double>((id * 13) % 150);
      add_row(id, "global", fmt::format("'{}'", MakePointEwkt(lon, lat, 4326)));
    }

    // Antimeridian (±180°) Pacific & Bering Strait points + polygons + lines.
    add_row(301, "pacific", "'SRID=4326;POINT(179.95 -16.80)'");   // Taveuni W
    add_row(302, "pacific", "'SRID=4326;POINT(-179.95 -16.80)'");  // Taveuni E
    add_row(303, "pacific", "'SRID=4326;POINT(178.44 -18.14)'");   // Suva, Fiji
    add_row(304, "pacific", "'SRID=4326;POINT(-175.20 -21.14)'");  // Tonga
    add_row(305, "pacific", "'SRID=4326;POINT(-171.76 -13.83)'");  // Samoa
    add_row(306, "bering", "'SRID=4326;POINT(177.50 64.73)'");     // Chukotka
    add_row(307, "bering", "'SRID=4326;POINT(-178.80 51.88)'");    // Aleutians
    add_row(308, "pacific",
            "'SRID=4326;POLYGON((179.80 -17.0, 179.99 -17.0, 179.99 -16.6, "
            "179.80 -16.6, 179.80 -17.0))'");
    add_row(309, "pacific",
            "'SRID=4326;POLYGON((-179.99 -17.0, -179.80 -17.0, -179.80 -16.6, "
            "-179.99 -16.6, -179.99 -17.0))'");
    add_row(310, "pacific",
            "'SRID=4326;LINESTRING(-179.92 -16.85, 179.90 -16.80)'");

    // Near-pole points (±89.5°) and lower-latitude reference points (±88.0°).
    add_row(401, "arctic", "'SRID=4326;POINT(180.0 89.5)'");
    add_row(402, "arctic", "'SRID=4326;POINT(-90.0 89.5)'");
    add_row(403, "arctic", "'SRID=4326;POINT(45.0 89.8)'");
    add_row(404, "arctic", "'SRID=4326;POINT(0.0 88.0)'");
    add_row(405, "arctic",
            "'SRID=4326;POLYGON((120.0 89.4, 150.0 89.4, 150.0 89.6, "
            "120.0 89.6, 120.0 89.4))'");
    add_row(406, "antarctic", "'SRID=4326;POINT(180.0 -89.5)'");
    add_row(407, "antarctic", "'SRID=4326;POINT(-135.0 -89.6)'");
    add_row(408, "antarctic", "'SRID=4326;POINT(0.0 -88.0)'");
    add_row(409, "null_row", "NULL");
    add_row(410, "empty_row", "'SRID=4326;POINT EMPTY'");

    ExecOk(*sess, batch);
  }

  ExecOk(*sess, "CREATE INDEX idx_globe_gist ON globe_lbs USING gist (geom)");
  ExecOk(*sess, "ANALYZE globe_lbs");

  // 2a. Antimeridian `ST_DWithinSphere` (2-box wrap on both +180° and -180°).
  AssertFilterParity(
      *sess,
      "SELECT id, region FROM globe_lbs "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(179.95 -16.80)', 30000.0)",
      /*expect_spatial_index=*/true);
  AssertFilterParity(*sess,
                     "SELECT id, region FROM globe_lbs "
                     "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(-179.95 "
                     "-16.80)', 30000.0)",
                     /*expect_spatial_index=*/true);
  AssertFilterParity(*sess,
                     "SELECT id FROM globe_lbs "
                     "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(179.95 "
                     "-16.80)', 600000.0) "
                     "  AND region = 'pacific'",
                     /*expect_spatial_index=*/true);
  // Antimeridian 2-box `ST_DWithinSphere` AND another spatial box disjoint
  // from one arm (matches cross-arm linestring id=310).
  AssertFilterParity(
      *sess,
      "SELECT id FROM globe_lbs "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(179.95 -16.80)', 30000.0) "
      "  AND ST_Intersects(geom, 'SRID=4326;POLYGON((-179.95 -16.9, -179.88 "
      "-16.9, "
      "-179.88 -16.7, -179.95 -16.7, -179.95 -16.9))')",
      /*expect_spatial_index=*/true);

  // 2b. Polar `ST_DWithinSphere` (±89.5° across 180° longitude separation).
  AssertFilterParity(
      *sess,
      "SELECT id FROM globe_lbs "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(0.0 89.5)', 120000.0)",
      /*expect_spatial_index=*/true);
  AssertFilterParity(
      *sess,
      "SELECT id FROM globe_lbs "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(0.0 -89.5)', 120000.0)",
      /*expect_spatial_index=*/true);

  // 2c. Spherical KNN (`ORDER BY ST_DistanceSphere(...) ASC LIMIT k [OFFSET o]`)
  //     across antimeridian, poles, global cities, and filtered LBS queries.
  struct KnnCase {
    std::string q_ewkt;
    std::string where_sql;
    int limit;
    int offset;
    bool emit_dist;
    bool require_knn_mode;
  };
  const std::vector<KnnCase> kKnnCases = {
      {"SRID=4326;POINT(179.95 -16.80)", "", 8, 0, true, true},
      {"SRID=4326;POINT(-179.95 -16.80)", "", 6, 2, false, true},
      {"SRID=4326;POINT(179.95 -16.80)",
       "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(179.95 -16.80)', "
       "900000.0)",
       5, 1, true, true},
      {"SRID=4326;POINT(179.95 -16.80)",
       "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(179.95 -16.80)', "
       "900000.0) "
       "AND region = 'pacific'",
       5, 1, true, false},
      {"SRID=4326;POINT(0.0 89.5)", "", 5, 0, true, true},
      {"SRID=4326;POINT(0.0 -89.5)", "WHERE region = 'antarctic'", 3, 0, true,
       true},
      {"SRID=4326;POINT(179.0 60.0)",
       "WHERE geom && 'SRID=4326;POLYGON((170 45, 180 45, 180 70, 170 70, 170 "
       "45))'",
       4, 0, false, true},
  };

  for (const KnnCase& kc : kKnnCases) {
    const std::string dist_expr =
        fmt::format("ST_DistanceSphere(geom, '{}')", kc.q_ewkt);
    const std::string lim_off =
        (kc.offset > 0) ? fmt::format("LIMIT {} OFFSET {}", kc.limit, kc.offset)
                        : fmt::format("LIMIT {}", kc.limit);
    const std::string oracle_sql =
        fmt::format("SELECT id, {} AS d FROM globe_lbs {} ORDER BY d, id",
                    dist_expr, kc.where_sql);
    const std::string sql =
        kc.emit_dist
            ? fmt::format("SELECT id, {} AS d FROM globe_lbs {} ORDER BY d {}",
                          dist_expr, kc.where_sql, lim_off)
            : fmt::format("SELECT id FROM globe_lbs {} ORDER BY {} {}",
                          kc.where_sql, dist_expr, lim_off);
    AssertKnnParity(*sess, sql, oracle_sql,
                    kc.emit_dist ? std::optional<size_t>{1u} : std::nullopt,
                    /*expect_spatial_index=*/true,
                    kc.require_knn_mode ? "metric=spherical" : "",
                    static_cast<size_t>(kc.offset), /*nulls_first=*/false,
                    kc.require_knn_mode);
  }
}

// =============================================================================
// 3. Strict Fault Parity: Mixed SRID, Out-of-Range, NaN, EMPTY & NULLS FIRST
// =============================================================================

TEST_F(SpatialIndexScanIntegrationTest,
       StrictFaultParityMixedSridInvalidCoordsNanAndEmptyEquals) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE fault_tbl ("
         "  id INT PRIMARY KEY,"
         "  tag INT NOT NULL,"
         "  geom GEOMETRY"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_fault_gist ON fault_tbl USING gist (geom)");

  // 3a. Empty table (before ANALYZE, default unanalyzed stats pick
  //     SpatialIndexScan): invalid operands (`NaN`, `lon=200`, mixed SRID) MUST
  //     return 0 rows cleanly (no eager `22023`) on both index & seq scan.
  AssertFilterParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(0 0)', 'NaN'::float8)",
      /*expect_spatial_index=*/true);
  AssertFilterParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)', 1000.0)",
      /*expect_spatial_index=*/true);
  AssertFilterParity(
      *sess, "SELECT id FROM fault_tbl WHERE geom && 'SRID=3857;POINT(0 0)'",
      /*expect_spatial_index=*/true);
  AssertKnnParity(
      *sess,
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') AS d "
      "FROM fault_tbl ORDER BY d LIMIT 5",
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') AS d "
      "FROM fault_tbl ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true);

  // 3b. All-NULL column: strict SQL functions return NULL on NULL input
  //     without triggering `22023` on either index or seq scan (tested both
  //     before ANALYZE via SpatialIndexScan and after ANALYZE on 2-row SeqScan).
  ExecOk(*sess, "INSERT INTO fault_tbl VALUES (1, 1, NULL), (2, 1, NULL)");
  AssertFilterParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(0 0)', 'NaN'::float8)",
      /*expect_spatial_index=*/true);
  AssertFilterParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)', 1000.0)",
      /*expect_spatial_index=*/true);
  AssertKnnParity(
      *sess,
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') AS d "
      "FROM fault_tbl ORDER BY d LIMIT 5",
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') AS d "
      "FROM fault_tbl ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true);

  ExecOk(*sess, "ANALYZE fault_tbl");
  AssertFilterParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(0 0)', 'NaN'::float8)",
      /*expect_spatial_index=*/false);
  AssertKnnParity(
      *sess,
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') AS d "
      "FROM fault_tbl ORDER BY d LIMIT 5",
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') AS d "
      "FROM fault_tbl ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/false);

  // Populate 220 clean SRID=4326 rows (with NO EMPTY rows initially) + ANALYZE
  // so CBO selects `SpatialIndexScan`.
  {
    std::string batch = "INSERT INTO fault_tbl VALUES ";
    for (int id = 3; id <= 222; ++id) {
      if (id > 3) {
        batch += ", ";
      }
      const double x = static_cast<double>(id % 25) * 0.5;
      const double y = static_cast<double>(id / 25) * 0.5;
      fmt::format_to(std::back_inserter(batch), "({}, {}, '{}')", id, id % 4,
                     MakePointEwkt(x, y, 4326));
    }
    ExecOk(*sess, batch);
  }
  ExecOk(*sess, "ANALYZE fault_tbl");

  // ST_Equals(geom, 'POINT EMPTY') when table has NO EMPTY rows -> 0 rows
  // cleanly via index path.
  AssertFilterParity(*sess,
                     "SELECT id FROM fault_tbl "
                     "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY')",
                     /*expect_spatial_index=*/true);

  // NULL radius on `ST_DWithinSphere` with out-of-range query point `lon=200`
  // MUST return 0 rows (strict NULL short-circuit, zero 22023).
  AssertFilterParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)', NULL)",
      /*expect_spatial_index=*/true);
  AssertFilterParity(*sess,
                     "SELECT id FROM fault_tbl "
                     "WHERE ST_DWithin(geom, NULL, 'NaN'::float8)",
                     /*expect_spatial_index=*/true);

  // `NaN` radius and invalid geographic query `lon=200` MUST raise `22023`
  // identically on both `SpatialIndexScan` and `SeqScan`.
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(0 0)', 'NaN'::float8)",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(0 0)', 'NaN'::float8)",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)', 1000.0)",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "ORDER BY ST_DistanceSphere(geom, 'SRID=4326;POINT(200 0)') LIMIT 5",
      SqlState::INVALID_PARAMETER_VALUE);

  // 3c. Spatially disjoint `SRID=3857` outlier row MUST raise `22023` across
  //     predicate filters, KNN, AND `SELECT COUNT(*) WHERE geom && ...`.
  ExecOk(*sess,
         "INSERT INTO fault_tbl VALUES "
         "(500, 1, 'SRID=3857;POINT(99999 99999)')");
  AssertFaultParity(
      *sess, "SELECT id FROM fault_tbl WHERE geom && 'SRID=4326;POINT(0 0)'",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT COUNT(*) FROM fault_tbl WHERE geom && 'SRID=4326;POINT(0 0)'",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(*sess,
                    "SELECT id FROM fault_tbl "
                    "WHERE ST_Intersects(geom, 'SRID=4326;POINT(0 0)')",
                    SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl ORDER BY geom <-> 'SRID=4326;POINT(0 0)' "
      "LIMIT 5",
      SqlState::INVALID_PARAMETER_VALUE);

  // Remove outlier and `VACUUM` -> restores homogeneous `uniform_srid = 4326`.
  ExecOk(*sess, "DELETE FROM fault_tbl WHERE id = 500");
  ExecOk(*sess, "VACUUM");
  AssertFilterParity(
      *sess,
      "SELECT COUNT(*) FROM fault_tbl WHERE geom && 'SRID=4326;POINT(0 0)'",
      /*expect_spatial_index=*/true, "cols=[]");

  // 3d. Spatially disjoint `SRID=3857;POINT EMPTY` outlier row parity.
  ExecOk(*sess,
         "INSERT INTO fault_tbl VALUES (501, 1, 'SRID=3857;POINT EMPTY')");
  AssertFaultParity(
      *sess,
      "SELECT COUNT(*) FROM fault_tbl WHERE geom && 'SRID=4326;POINT(0 0)'",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(*sess,
                    "SELECT id FROM fault_tbl "
                    "WHERE ST_Intersects(geom, 'SRID=4326;POINT(0 0)')",
                    SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl ORDER BY geom <-> 'SRID=4326;POINT(0 0)' "
      "LIMIT 5",
      SqlState::INVALID_PARAMETER_VALUE);
  ExecOk(*sess, "DELETE FROM fault_tbl WHERE id = 501");
  ExecOk(*sess, "VACUUM");

  // 3e. Out-of-range coordinate (`lon=200`) in table raises `22023` on
  //     spherical ops while leaving Euclidean `ST_DWithin` healthy & exact.
  ExecOk(*sess,
         "INSERT INTO fault_tbl VALUES (502, 1, 'SRID=4326;POINT(200 0)')");
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(0 0)', 1000.0)",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParity(
      *sess,
      "SELECT id FROM fault_tbl "
      "ORDER BY ST_DistanceSphere(geom, 'SRID=4326;POINT(0 0)') LIMIT 5",
      SqlState::INVALID_PARAMETER_VALUE);
  AssertFilterParity(*sess,
                     "SELECT id FROM fault_tbl "
                     "WHERE ST_DWithin(geom, 'SRID=4326;POINT(0 0)', 1.0)",
                     /*expect_spatial_index=*/true);
  ExecOk(*sess, "DELETE FROM fault_tbl WHERE id = 502");
  ExecOk(*sess, "VACUUM");

  // 3f. `ST_Equals(geom, 'POINT EMPTY')` & `NULLS FIRST` safety parity.
  ExecOk(*sess,
         "INSERT INTO fault_tbl VALUES "
         "(601, 2, 'SRID=4326;POINT EMPTY'), "
         "(602, 2, 'SRID=4326;POLYGON EMPTY')");

  AssertFilterParity(*sess,
                     "SELECT id FROM fault_tbl "
                     "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY')",
                     /*expect_spatial_index=*/true);
  AssertFilterParity(*sess,
                     "SELECT id FROM fault_tbl "
                     "WHERE ST_Equals(geom, 'SRID=4326;POINT(0 0)')",
                     /*expect_spatial_index=*/true);

  // Bare `NULLS FIRST` on nullable column MUST decline `SpatialIndexScan` so
  // `NULL` and `EMPTY` rows sort first.
  {
    const std::string nf_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d "
        "FROM fault_tbl ORDER BY d ASC NULLS FIRST LIMIT 10";
    const std::string nf_plan = ExplainText(*sess, nf_sql);
    EXPECT_EQ(nf_plan.find("SpatialIndexScan"), std::string::npos) << nf_plan;
    QueryResult nf_res = ExecOk(*sess, nf_sql);
    ASSERT_GE(nf_res.rows.size(), 4u);
    for (size_t i = 0; i < 4u; ++i) {
      EXPECT_TRUE(nf_res.rows[i][1].IsNull()) << i;
    }
    AssertKnnParity(*sess, nf_sql,
                    "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d "
                    "FROM fault_tbl ORDER BY d ASC NULLS FIRST, id",
                    /*dist_col_idx=*/1, /*expect_spatial_index=*/false,
                    /*expected_explain_substr=*/{}, /*offset=*/0,
                    /*nulls_first=*/true);
  }

  // `ST_Equals(geom, 'POINT EMPTY')` + `NULLS FIRST` MUST decline KNN_TOPK.
  {
    const std::string eq_nf_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d "
        "FROM fault_tbl WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY') "
        "ORDER BY d ASC NULLS FIRST LIMIT 5";
    const std::string eq_nf_plan = ExplainText(*sess, eq_nf_sql);
    EXPECT_EQ(eq_nf_plan.find("mode=knn"), std::string::npos) << eq_nf_plan;
    AssertKnnParity(
        *sess, eq_nf_sql,
        "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d "
        "FROM fault_tbl WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY') "
        "ORDER BY d ASC NULLS FIRST, id",
        /*dist_col_idx=*/1, /*expect_spatial_index=*/true,
        /*expected_explain_substr=*/{}, /*offset=*/0,
        /*nulls_first=*/true, /*require_knn_mode=*/false);
  }

  // `ST_Intersects(...)` excludes both NULL and EMPTY -> `NULLS FIRST` CAN
  // safely use `SpatialIndexScan` (`mode=knn`).
  AssertKnnParity(
      *sess,
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
      "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((0 0, 3 0, 3 3, 0 3, 0 "
      "0))') "
      "ORDER BY d ASC NULLS FIRST LIMIT 5",
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
      "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((0 0, 3 0, 3 3, 0 3, 0 "
      "0))') "
      "ORDER BY d ASC NULLS FIRST, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true,
      /*expected_explain_substr=*/{}, /*offset=*/0, /*nulls_first=*/true);

  // `NULLS LAST` fallback when `< limit` non-NULL/non-EMPTY rows match.
  AssertKnnParity(
      *sess,
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
      "WHERE tag = 2 AND id IN (1, 601, 602, 222) ORDER BY d LIMIT 10",
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
      "WHERE tag = 2 AND id IN (1, 601, 602, 222) ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/false);
  // Also trigger `NULLS LAST` post-loop fallback on `SpatialIndexScan(mode=knn)`
  // via both `ST_Equals(POINT EMPTY)` AND a selective non-spatial predicate on
  // nullable `geom` returning < limit finite rows (`accepted.size() < target`).
  AssertKnnParity(
      *sess,
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
      "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY') ORDER BY d LIMIT 5",
      "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
      "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY') ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true);
  {
    const std::string nl_knn_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
        "WHERE (id % 200) <= 2 ORDER BY d LIMIT 8";
    const std::string nl_exp = ExplainAnalyzeBuffersText(*sess, nl_knn_sql);
    EXPECT_NE(nl_exp.find("SpatialIndexScan"), std::string::npos) << nl_exp;
    EXPECT_NE(nl_exp.find("mode=knn"), std::string::npos) << nl_exp;
    EXPECT_NE(nl_exp.find("fallback=exact"), std::string::npos) << nl_exp;
    AssertKnnParity(
        *sess, nl_knn_sql,
        "SELECT id, geom <-> 'SRID=4326;POINT(0 0)' AS d FROM fault_tbl "
        "WHERE (id % 200) <= 2 ORDER BY d, id",
        /*dist_col_idx=*/1, /*expect_spatial_index=*/true);
  }
}

// =============================================================================
// 4. Prepared Statements, Generic Plan Caching & MVCC Index Visibility
// =============================================================================

TEST_F(SpatialIndexScanIntegrationTest,
       PreparedStatementsGenericPlanCachingAndMvccIndexVisibility) {
  auto sess = db_->CreateSession();
  auto sess_ddl = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE prep_places ("
         "  id INT PRIMARY KEY,"
         "  cat INT NOT NULL,"
         "  geom GEOMETRY"
         ")");
  {
    std::string batch = "INSERT INTO prep_places VALUES ";
    for (int id = 1; id <= 260; ++id) {
      if (id > 1) {
        batch += ", ";
      }
      if (id == 259) {
        fmt::format_to(std::back_inserter(batch),
                       "({}, 1, 'SRID=4326;POINT EMPTY')", id);
      } else if (id == 260) {
        fmt::format_to(std::back_inserter(batch), "({}, 1, NULL)", id);
      } else {
        const double lon = static_cast<double>((id - 1) % 20) * 0.5;
        const double lat = static_cast<double>((id - 1) / 20) * 0.5;
        fmt::format_to(std::back_inserter(batch), "({}, {}, '{}')", id, id % 4,
                       MakePointEwkt(lon, lat, 4326));
      }
    }
    ExecOk(*sess, batch);
  }
  ExecOk(*sess, "CREATE INDEX idx_prep_gist ON prep_places USING gist (geom)");
  ExecOk(*sess, "ANALYZE prep_places");

  // 4a. Parameterized `$1` geometry + `$2` radius across normal / NULL /
  //     EMPTY / out-of-range parameters under Generic Plan adoption.
  ASSERT_TRUE(sess->Parse("q_sph_param",
                          "SELECT id FROM prep_places "
                          "WHERE ST_DWithinSphere(geom, $1, $2)",
                          {})
                  .ok());
  ASSERT_TRUE(sess->Parse("q_sph_param_exp",
                          "EXPLAIN SELECT id FROM prep_places "
                          "WHERE ST_DWithinSphere(geom, $1, $2)",
                          {})
                  .ok());
  ASSERT_TRUE(sess->Parse("q_knn_param",
                          "SELECT id, geom <-> $1 AS d FROM prep_places "
                          "ORDER BY d LIMIT 5",
                          {})
                  .ok());
  ASSERT_TRUE(
      sess->Parse("q_knn_param_exp",
                  "EXPLAIN SELECT id, geom <-> $1 AS d FROM prep_places "
                  "ORDER BY d LIMIT 5",
                  {})
          .ok());
  ASSERT_TRUE(sess->Parse("q_knn_oracle",
                          "SELECT id, geom <-> $1 AS d FROM prep_places "
                          "ORDER BY d, id",
                          {})
                  .ok());

  auto check_sph_param_parity =
      [&](std::optional<std::string> g, std::optional<std::string> r,
          std::optional<SqlState> expect_err = std::nullopt) {
        ExecOk(*sess, "SET spatial.enable_indexscan = on");
        auto res_on = RunPreparedRaw(*sess, "q_sph_param", {g, r}, "p_on");
        ExecOk(*sess, "SET spatial.enable_indexscan = off");
        auto res_off = RunPreparedRaw(*sess, "q_sph_param", {g, r}, "p_off");
        ExecOk(*sess, "SET spatial.enable_indexscan = on");

        if (expect_err.has_value()) {
          ASSERT_FALSE(res_on.ok());
          ASSERT_FALSE(res_off.ok());
          EXPECT_EQ(res_on.status().sql_state(), *expect_err);
          EXPECT_EQ(res_off.status().sql_state(), *expect_err);
          return;
        }
        ASSERT_TRUE(res_on.ok()) << res_on.status().message();
        ASSERT_TRUE(res_off.ok()) << res_off.status().message();
        QueryResult qr_on;
        qr_on.rows = std::move(res_on.value().rows);
        QueryResult qr_off;
        qr_off.rows = std::move(res_off.value().rows);
        const TimeZoneSpec* tz = sess->effective_timezone().get();
        EXPECT_EQ(CanonicalizeRows(qr_on, tz, /*sorted=*/true),
                  CanonicalizeRows(qr_off, tz, /*sorted=*/true));
      };

  // Warmup `q_sph_param` & `q_knn_param` under `plan_cache_mode = auto` (5
  // custom -> 6th adopts Generic) without GUC toggles resetting warmup counts.
  ExecOk(*sess, "SET spatial.enable_indexscan = on");
  for (int i = 0; i < 6; ++i) {
    const std::string pt = MakePointEwkt(1.0 + 0.5 * i, 1.0, 4326);
    (void)RunPreparedOk(*sess, "q_sph_param", {pt, "80000.0"});
    (void)RunPreparedOk(*sess, "q_knn_param", {pt});
  }
  AssertStmtStats(*sess, "q_sph_param", /*expect_generic=*/true, 0u);
  AssertStmtStats(*sess, "q_knn_param", /*expect_generic=*/true, 0u);

  // Force generic plan explicitly: verify `EXPLAIN` selects `SpatialIndexScan`
  // (`on`) vs `SeqScan` (`off`) for both prepared templates, then test
  // normal / NULL / EMPTY / invalid parameter parity.
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  AssertPreparedPlans(*sess, "q_sph_param_exp",
                      {"SRID=4326;POINT(1.5 1.0)", "80000.0"});
  AssertPreparedPlans(*sess, "q_knn_param_exp", {"SRID=4326;POINT(2 2)"},
                      "mode=knn");

  check_sph_param_parity("SRID=4326;POINT(1.5 1.0)", "80000.0");
  check_sph_param_parity(std::nullopt, "50000.0");
  check_sph_param_parity("SRID=4326;POINT(200 0)", std::nullopt);
  check_sph_param_parity("SRID=4326;POINT EMPTY", "50000.0");
  check_sph_param_parity("SRID=4326;POINT(200 0)", "50000.0",
                         SqlState::INVALID_PARAMETER_VALUE);
  check_sph_param_parity("SRID=4326;POINT(1 1)", "NaN",
                         SqlState::INVALID_PARAMETER_VALUE);

  // Parameterized KNN across normal / NULL / EMPTY with full id & distance
  // parity.
  auto check_knn_param_parity = [&](std::optional<std::string> g) {
    ExecOk(*sess, "SET spatial.enable_indexscan = on");
    const std::string knn_plan =
        PreparedExplainText(*sess, "q_knn_param_exp", {g});
    auto res_on = RunPreparedOk(*sess, "q_knn_param", {g}, "k_on");
    ExecOk(*sess, "SET spatial.enable_indexscan = off");
    auto res_off = RunPreparedOk(*sess, "q_knn_param", {g}, "k_off");
    ExecOk(*sess, "SET spatial.enable_indexscan = on");

    QueryResult qr_on;
    qr_on.rows = std::move(res_on.rows);
    QueryResult qr_off;
    qr_off.rows = std::move(res_off.rows);
    ASSERT_EQ(qr_on.rows.size(), 5u);
    VerifyKnnRowsMatch(
        *sess, qr_on, qr_off, "", /*dist_col_idx=*/1u, /*offset=*/0,
        /*nulls_first=*/false, "q_knn_param", knn_plan, [&]() {
          ExecOk(*sess, "SET spatial.enable_indexscan = off");
          auto ores = RunPreparedOk(*sess, "q_knn_oracle", {g}, "k_oracle");
          ExecOk(*sess, "SET spatial.enable_indexscan = on");
          QueryResult out;
          out.rows = std::move(ores.rows);
          return out;
        });
    if (!g.has_value() || g->find("EMPTY") != std::string::npos) {
      for (size_t i = 0; i < qr_on.rows.size(); ++i) {
        EXPECT_EQ(qr_on.rows[i][0].GetInt4(), qr_off.rows[i][0].GetInt4());
      }
    }
  };
  check_knn_param_parity("SRID=4326;POINT(2.0 2.0)");
  check_knn_param_parity(std::nullopt);
  check_knn_param_parity("SRID=4326;POINT EMPTY");

  // 4b. Generic Plan invalidation on `SET spatial.enable_indexscan = off -> on`,
  //     plus non-invalidation on runtime `spatial.catchup_timeout_ms` /
  //     `spatial.knn_batch_size`.
  ASSERT_TRUE(sess->Parse("q_inv",
                          "SELECT id FROM prep_places "
                          "WHERE ST_Intersects(geom, $1)",
                          {})
                  .ok());
  ASSERT_TRUE(sess->Parse("q_inv_exp",
                          "EXPLAIN SELECT id FROM prep_places "
                          "WHERE ST_Intersects(geom, $1)",
                          {})
                  .ok());

  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ExecOk(*sess, "SET spatial.enable_indexscan = on");

  const std::string box_p = MakeBoxEwkt(0.5, 0.5, 2.5, 2.5, 4326);
  auto r_on1 = RunPreparedOk(*sess, "q_inv", {box_p});
  AssertStmtStats(*sess, "q_inv", /*expect_generic=*/true, 0u, 1u);
  EXPECT_NE(
      PreparedExplainText(*sess, "q_inv_exp", {box_p}).find("SpatialIndexScan"),
      std::string::npos);

  // Runtime GUCs stay outside `OptimizerConfig` -> zero invalidation.
  ExecOk(*sess, "SET spatial.catchup_timeout_ms = 750");
  ExecOk(*sess, "SET spatial.knn_batch_size = 32");
  auto r_on2 = RunPreparedOk(*sess, "q_inv", {box_p});
  AssertStmtStats(*sess, "q_inv", /*expect_generic=*/true, 0u, 2u);
  EXPECT_EQ(r_on1.rows.size(), r_on2.rows.size());
  ExecOk(*sess, "RESET spatial.catchup_timeout_ms");
  ExecOk(*sess, "RESET spatial.knn_batch_size");

  // `SET spatial.enable_indexscan = off` MUST invalidate cached Generic Plan!
  ExecOk(*sess, "SET spatial.enable_indexscan = off");
  auto r_off = RunPreparedOk(*sess, "q_inv", {box_p});
  AssertStmtStats(*sess, "q_inv", /*expect_generic=*/true, 1u);
  {
    const std::string plan_off =
        PreparedExplainText(*sess, "q_inv_exp", {box_p});
    EXPECT_EQ(plan_off.find("SpatialIndexScan"), std::string::npos) << plan_off;
    EXPECT_NE(plan_off.find("SeqScan"), std::string::npos) << plan_off;
  }

  // Switching back `SET spatial.enable_indexscan = on` invalidates again and
  // restores `SpatialIndexScan`.
  ExecOk(*sess, "SET spatial.enable_indexscan = on");
  auto r_on3 = RunPreparedOk(*sess, "q_inv", {box_p});
  AssertStmtStats(*sess, "q_inv", /*expect_generic=*/true, 2u);
  EXPECT_NE(
      PreparedExplainText(*sess, "q_inv_exp", {box_p}).find("SpatialIndexScan"),
      std::string::npos);
  EXPECT_EQ(r_on3.rows.size(), r_off.rows.size());

  // 4c. `REPEATABLE READ` snapshot predating `CREATE INDEX ... USING gist`
  //     must never use or cache the newer index, then adopts it after COMMIT.
  ExecOk(*sess,
         "CREATE TABLE mvcc_vis (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess, "CREATE TABLE mvcc_pin (id INT PRIMARY KEY)");
  ExecOk(*sess, "INSERT INTO mvcc_pin VALUES (1)");
  {
    std::string batch = "INSERT INTO mvcc_vis VALUES ";
    for (int id = 1; id <= 250; ++id) {
      if (id > 1) {
        batch += ", ";
      }
      fmt::format_to(std::back_inserter(batch), "({}, '{}')", id,
                     MakePointEwkt(static_cast<double>(id % 25),
                                   static_cast<double>(id / 25), 4326));
    }
    ExecOk(*sess, batch);
  }
  ExecOk(*sess, "ANALYZE mvcc_vis");

  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ExecOk(*sess, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  // Pin `sess`'s snapshot `read_ts` on `mvcc_pin` so zero MDL blocks `CREATE
  // INDEX` on `mvcc_vis`.
  EXPECT_EQ(ScalarText(*sess, "SELECT COUNT(*) FROM mvcc_pin"), "1");

  ExecOk(*sess_ddl,
         "CREATE INDEX idx_mvcc_vis_gist ON mvcc_vis USING gist (geom)");

  // Within `sess`'s older REPEATABLE READ snapshot: both filter and KNN plans
  // MUST decline `idx_mvcc_vis_gist` and execute cleanly without poisoning the
  // generic plan cache.
  const std::string exp_old_f =
      ExplainText(*sess,
                  "SELECT id FROM mvcc_vis "
                  "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((0 0, 2 0, 2 "
                  "2, 0 2, 0 0))')");
  EXPECT_EQ(exp_old_f.find("SpatialIndexScan"), std::string::npos) << exp_old_f;
  const std::string exp_old_k =
      ExplainText(*sess,
                  "SELECT id FROM mvcc_vis ORDER BY geom <-> "
                  "'SRID=4326;POINT(0 0)' LIMIT 5");
  EXPECT_EQ(exp_old_k.find("SpatialIndexScan"), std::string::npos) << exp_old_k;

  ASSERT_TRUE(
      sess->Parse("q_rr_vis",
                  "SELECT id FROM mvcc_vis WHERE ST_DWithin(geom, $1, 0.5)", {})
          .ok());
  ASSERT_TRUE(
      sess->Parse(
              "q_rr_vis_exp",
              "EXPLAIN SELECT id FROM mvcc_vis WHERE ST_DWithin(geom, $1, 0.5)",
              {})
          .ok());
  {
    const std::string exp_rr_old_dw =
        PreparedExplainText(*sess, "q_rr_vis_exp", {"SRID=4326;POINT(1 0)"});
    EXPECT_EQ(exp_rr_old_dw.find("SpatialIndexScan"), std::string::npos)
        << exp_rr_old_dw;
    EXPECT_NE(exp_rr_old_dw.find("SeqScan"), std::string::npos)
        << exp_rr_old_dw;
  }
  auto rr_old_res = RunPreparedOk(*sess, "q_rr_vis", {"SRID=4326;POINT(1 0)"});
  ASSERT_EQ(rr_old_res.rows.size(), 1u);
  EXPECT_EQ(rr_old_res.rows[0][0].GetInt4(), 1);
  AssertStmtStats(*sess, "q_rr_vis", /*expect_generic=*/false, 0u);

  ExecOk(*sess, "COMMIT");

  // Post-COMMIT transaction now sees `idx_mvcc_vis_gist` and caches Generic.
  const std::string exp_new_f =
      ExplainText(*sess,
                  "SELECT id FROM mvcc_vis "
                  "WHERE ST_Intersects(geom, 'SRID=4326;POLYGON((0 0, 2 0, 2 "
                  "2, 0 2, 0 0))')");
  EXPECT_NE(exp_new_f.find("SpatialIndexScan"), std::string::npos) << exp_new_f;
  AssertPreparedPlans(*sess, "q_rr_vis_exp", {"SRID=4326;POINT(2 0)"});
  auto rr_new_res = RunPreparedOk(*sess, "q_rr_vis", {"SRID=4326;POINT(2 0)"});
  ASSERT_EQ(rr_new_res.rows.size(), 1u);
  EXPECT_EQ(rr_new_res.rows[0][0].GetInt4(), 2);
  AssertStmtStats(*sess, "q_rr_vis", /*expect_generic=*/true, 0u);
}

// =============================================================================
// 5. HTAP Concurrency: RYOW, MVCC Snapshot + VACUUM, SSI 40001 & TRUNCATE
// =============================================================================

TEST_F(SpatialIndexScanIntegrationTest,
       HtapConcurrencyMvccRyowSsiAndTruncateFallback) {
  auto s1 = db_->CreateSession();
  auto s2 = db_->CreateSession();
  auto s_admin = db_->CreateSession();

  ExecOk(*s1,
         "CREATE TABLE htap_geo ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  geom GEOMETRY NOT NULL"
         ")");
  ExecOk(*s1, "CREATE TABLE htap_pin (id INT PRIMARY KEY)");
  ExecOk(*s1, "INSERT INTO htap_pin VALUES (1)");
  {
    std::string batch = "INSERT INTO htap_geo VALUES ";
    for (int id = 1; id <= 250; ++id) {
      if (id > 1) {
        batch += ", ";
      }
      const double x = static_cast<double>(id % 25) * 1.0;
      const double y = static_cast<double>(id / 25) * 1.0;
      fmt::format_to(std::back_inserter(batch), "({}, {}, '{}')", id, id % 4,
                     MakePointEwkt(x, y, 4326));
    }
    ExecOk(*s1, batch);
  }
  ExecOk(*s1, "CREATE INDEX idx_htap_gist ON htap_geo USING gist (geom)");
  ExecOk(*s1, "ANALYZE htap_geo");

  // 5a. Uncommitted RYOW (INSERT, UPDATE, DELETE, SAVEPOINT + mixed-SRID
  //     22023 + ROLLBACK TO SAVEPOINT + ROLLBACK).
  const std::string q_pt = "SRID=4326;POINT(10 4)";  // id=110 is at (10, 4).
  const std::string ryow_knn_sql = fmt::format(
      "SELECT id, geom <-> '{}' AS d FROM htap_geo ORDER BY d LIMIT 3", q_pt);
  const std::string ryow_knn_oracle = fmt::format(
      "SELECT id, geom <-> '{}' AS d FROM htap_geo ORDER BY d, id", q_pt);
  const std::string ryow_filt_sql = fmt::format(
      "SELECT id FROM htap_geo WHERE ST_DWithin(geom, '{}', 1.2)", q_pt);
  const std::string ryow_cnt_sql =
      fmt::format("SELECT COUNT(*) FROM htap_geo WHERE geom && '{}'", q_pt);

  QueryResult baseline_knn = ExecOk(*s1, ryow_knn_sql);
  ASSERT_EQ(baseline_knn.rows.size(), 3u);
  EXPECT_EQ(baseline_knn.rows[0][0].GetInt4(), 110);

  ExecOk(*s1, "BEGIN");
  ExecOk(*s1,
         "INSERT INTO htap_geo VALUES (9001, 1, 'SRID=4326;POINT(10.01 4.0)')");
  ExecOk(*s1,
         "UPDATE htap_geo SET geom = 'SRID=4326;POINT(170 80)' WHERE id = 110");
  ExecOk(*s1, "DELETE FROM htap_geo WHERE id = 109");  // (9, 4)

  AssertFilterParity(*s1, ryow_filt_sql, /*expect_spatial_index=*/true);
  AssertFilterParity(*s1, ryow_cnt_sql, /*expect_spatial_index=*/true,
                     "cols=[]");
  AssertKnnParity(*s1, ryow_knn_sql, ryow_knn_oracle, /*dist_col_idx=*/1,
                  /*expect_spatial_index=*/true);
  QueryResult ryow_top = ExecOk(*s1, ryow_knn_sql);
  EXPECT_EQ(ryow_top.rows[0][0].GetInt4(), 9001);

  // Uncommitted mixed-SRID `SRID=3857` behind `SAVEPOINT sp1` MUST raise
  // `22023` identically across `SpatialIndexScan` and `SeqScan`.
  ExecOk(*s1, "SAVEPOINT sp1");
  ExecOk(*s1,
         "INSERT INTO htap_geo VALUES (9002, 1, 'SRID=3857;POINT(999 999)')");
  AssertFaultParityInTxn(*s1, ryow_cnt_sql, SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParityInTxn(*s1, ryow_filt_sql, SqlState::INVALID_PARAMETER_VALUE);
  AssertFaultParityInTxn(*s1, ryow_knn_sql, SqlState::INVALID_PARAMETER_VALUE);

  ExecOk(*s1, "ROLLBACK TO SAVEPOINT sp1");
  AssertFilterParity(*s1, ryow_cnt_sql, /*expect_spatial_index=*/true,
                     "cols=[]");
  AssertKnnParity(*s1, ryow_knn_sql, ryow_knn_oracle, /*dist_col_idx=*/1,
                  /*expect_spatial_index=*/true);

  ExecOk(*s1, "ROLLBACK");
  QueryResult after_rb = ExecOk(*s1, ryow_knn_sql);
  EXPECT_EQ(after_rb.rows[0][0].GetInt4(), 110);

  // 5b. `REPEATABLE READ` snapshot isolation across concurrent updates +
  //     MVCC background compaction (`CompactEligible`) + `VACUUM`.
  ExecOk(*s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  const QueryResult rr_snap_before = ExecOk(*s2, ryow_knn_sql);
  ASSERT_EQ(rr_snap_before.rows.size(), 3u);
  EXPECT_EQ(rr_snap_before.rows[0][0].GetInt4(), 110);

  ExecOk(*s1, "INSERT INTO htap_geo VALUES (9100, 2, 'SRID=4326;POINT(10 4)')");
  ExecOk(
      *s1,
      "UPDATE htap_geo SET geom = 'SRID=4326;POINT(-150 -70)' WHERE id = 110");
  ExecOk(*s1, "DELETE FROM htap_geo WHERE id = 111");
  // Mutate >20% of distant rows so `CompactEligible` triggers an active MVCC
  // compaction up to `OldestActiveReadTs()` while `s2` stays open.
  ExecOk(*s1,
         "UPDATE htap_geo SET geom = 'SRID=4326;POINT(-160 -75)' "
         "WHERE id >= 1 AND id <= 60");
  ASSERT_TRUE(db_->spatial_index_manager()->SyncAllNow().ok());
  ASSERT_TRUE(db_->spatial_index_manager()
                  ->CompactEligible(db_->txn_manager()->OldestActiveReadTs(),
                                    /*schedule_async=*/false)
                  .ok());

  // During snapshot-gated MVCC compaction, `s2` MUST still observe `(110, ...)`
  // via `SpatialIndexScan` (`fallback=exact` must NOT appear).
  const std::string exp_rr_during =
      ExplainAnalyzeBuffersText(*s2, ryow_knn_sql);
  EXPECT_NE(exp_rr_during.find("SpatialIndexScan"), std::string::npos)
      << exp_rr_during;
  EXPECT_EQ(exp_rr_during.find("fallback=exact"), std::string::npos)
      << exp_rr_during;

  const QueryResult rr_snap_during = ExecOk(*s2, ryow_knn_sql);
  EXPECT_EQ(CanonicalizeRows(rr_snap_during, s2->effective_timezone().get(),
                             /*sorted=*/false),
            CanonicalizeRows(rr_snap_before, s2->effective_timezone().get(),
                             /*sorted=*/false));

  // Explicit `VACUUM` (`FlushAll`, force=true) while `s2` is still open
  // advances `min_visible_snapshot_ts_`: `s2` transparently falls back
  // (`fallback=exact`) and STILL preserves exact `REPEATABLE READ` snapshot
  // isolation!
  ExecOk(*s_admin, "VACUUM");
  const std::string exp_rr_after_vac =
      ExplainAnalyzeBuffersText(*s2, ryow_knn_sql);
  EXPECT_NE(exp_rr_after_vac.find("SpatialIndexScan"), std::string::npos)
      << exp_rr_after_vac;
  EXPECT_NE(exp_rr_after_vac.find("fallback=exact"), std::string::npos)
      << exp_rr_after_vac;
  const QueryResult rr_snap_after_vac = ExecOk(*s2, ryow_knn_sql);
  EXPECT_EQ(CanonicalizeRows(rr_snap_after_vac, s2->effective_timezone().get(),
                             /*sorted=*/false),
            CanonicalizeRows(rr_snap_before, s2->effective_timezone().get(),
                             /*sorted=*/false));

  // Meanwhile `s1` immediately sees post-mutation `(9100)` via index!
  const QueryResult s1_after = ExecOk(*s1, ryow_knn_sql);
  EXPECT_EQ(s1_after.rows[0][0].GetInt4(), 9100);

  ExecOk(*s2, "COMMIT");
  ExecOk(*s_admin, "VACUUM");
  const QueryResult s2_post_commit = ExecOk(*s2, ryow_knn_sql);
  EXPECT_EQ(s2_post_commit.rows[0][0].GetInt4(), 9100);

  // 5c. `SERIALIZABLE` write-skew `40001` detection via SSI prefix lock.
  ExecOk(*s1,
         "CREATE TABLE ssi_geo_a (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*s1,
         "CREATE TABLE ssi_geo_b (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  {
    std::string ba = "INSERT INTO ssi_geo_a VALUES ";
    std::string bb = "INSERT INTO ssi_geo_b VALUES ";
    for (int id = 1; id <= 220; ++id) {
      if (id > 1) {
        ba += ", ";
        bb += ", ";
      }
      const std::string p = MakePointEwkt(static_cast<double>(id % 20),
                                          static_cast<double>(id / 20), 4326);
      fmt::format_to(std::back_inserter(ba), "({}, '{}')", id, p);
      fmt::format_to(std::back_inserter(bb), "({}, '{}')", id, p);
    }
    ExecOk(*s1, ba);
    ExecOk(*s1, bb);
  }
  ExecOk(*s1, "CREATE INDEX idx_ssi_a ON ssi_geo_a USING gist (geom)");
  ExecOk(*s1, "CREATE INDEX idx_ssi_b ON ssi_geo_b USING gist (geom)");
  ExecOk(*s1, "ANALYZE ssi_geo_a");
  ExecOk(*s1, "ANALYZE ssi_geo_b");

  // Confirm both SSI read queries execute through `SpatialIndexScan`.
  const std::string ssi_read_a =
      "SELECT COUNT(*) FROM ssi_geo_a "
      "WHERE geom && 'SRID=4326;POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'";
  const std::string ssi_read_b =
      "SELECT id FROM ssi_geo_b ORDER BY geom <-> 'SRID=4326;POINT(0 0)' LIMIT "
      "3";
  EXPECT_NE(ExplainText(*s1, ssi_read_a).find("SpatialIndexScan"),
            std::string::npos);
  EXPECT_NE(ExplainText(*s2, ssi_read_b).find("SpatialIndexScan"),
            std::string::npos);

  // Two-table write-skew via SpatialIndexScan prefix SIRead locks:
  ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  (void)ExecOk(*s1, ssi_read_a);
  (void)ExecOk(*s2, ssi_read_b);
  ExecOk(*s1, "INSERT INTO ssi_geo_b VALUES (1001, 'SRID=4326;POINT(0 0)')");
  ExecOk(*s2, "INSERT INTO ssi_geo_a VALUES (1001, 'SRID=4326;POINT(1 1)')");

  ExecOk(*s1, "COMMIT");
  Status ssi_err = ExecErr(*s2, "COMMIT");
  EXPECT_EQ(ssi_err.sql_state(), SqlState::SERIALIZATION_FAILURE);
  (void)s2->Execute("ROLLBACK");

  // Single-table phantom write-skew across disjoint spatial search windows:
  const std::string ssi_win_left =
      "SELECT id FROM ssi_geo_a "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(0 0)', 1.5)";
  const std::string ssi_win_right =
      "SELECT id FROM ssi_geo_a "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(18 10)', 1.5)";
  EXPECT_NE(ExplainText(*s1, ssi_win_left).find("SpatialIndexScan"),
            std::string::npos);
  EXPECT_NE(ExplainText(*s2, ssi_win_right).find("SpatialIndexScan"),
            std::string::npos);

  ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  (void)ExecOk(*s1, ssi_win_left);
  (void)ExecOk(*s2, ssi_win_right);
  ExecOk(*s1, "INSERT INTO ssi_geo_a VALUES (1002, 'SRID=4326;POINT(18 10)')");
  ExecOk(*s2, "INSERT INTO ssi_geo_a VALUES (1003, 'SRID=4326;POINT(0 0)')");
  ExecOk(*s1, "COMMIT");
  Status single_ssi_err = ExecErr(*s2, "COMMIT");
  EXPECT_EQ(single_ssi_err.sql_state(), SqlState::SERIALIZATION_FAILURE);
  (void)s2->Execute("ROLLBACK");

  // 5d. `REPEATABLE READ` historical `TRUNCATE TABLE` snapshot fallback.
  // Pin `s2`'s snapshot on unrelated `htap_pin` so `TRUNCATE TABLE htap_geo`
  // does not wait on MDL, then verify `s2` still reads pre-truncate rows
  // cleanly via `fallback=exact` while `s_admin` reads post-truncate rows via
  // the newly rotated spatial index!
  ExecOk(*s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(ScalarText(*s2, "SELECT COUNT(*) FROM htap_pin"), "1");

  ExecOk(*s_admin, "TRUNCATE TABLE htap_geo");
  ExecOk(*s_admin,
         "INSERT INTO htap_geo VALUES (777, 0, 'SRID=4326;POINT(10 4)')");

  const std::string exp_hist_filt =
      ExplainAnalyzeBuffersText(*s2, ryow_filt_sql);
  EXPECT_NE(exp_hist_filt.find("SpatialIndexScan"), std::string::npos)
      << exp_hist_filt;
  EXPECT_NE(exp_hist_filt.find("fallback=exact"), std::string::npos)
      << exp_hist_filt;
  AssertFilterParity(*s2, ryow_filt_sql, /*expect_spatial_index=*/true);

  const std::string exp_hist_knn = ExplainAnalyzeBuffersText(*s2, ryow_knn_sql);
  EXPECT_NE(exp_hist_knn.find("fallback=exact"), std::string::npos)
      << exp_hist_knn;
  QueryResult hist_top = ExecOk(*s2, ryow_knn_sql);
  ASSERT_EQ(hist_top.rows.size(), 3u);
  EXPECT_EQ(hist_top.rows[0][0].GetInt4(), 9100);
  ExecOk(*s2, "COMMIT");

  const std::string exp_post_trunc =
      ExplainAnalyzeBuffersText(*s_admin, ryow_filt_sql);
  EXPECT_NE(exp_post_trunc.find("SpatialIndexScan"), std::string::npos)
      << exp_post_trunc;
  EXPECT_EQ(exp_post_trunc.find("fallback=exact"), std::string::npos)
      << exp_post_trunc;
  QueryResult post_trunc_res = ExecOk(*s_admin, ryow_filt_sql);
  ASSERT_EQ(post_trunc_res.rows.size(), 1u);
  EXPECT_EQ(post_trunc_res.rows[0][0].GetInt4(), 777);

  // 5e. Multi-threaded HTAP concurrent OLTP writes alongside spatial filter +
  //     KNN index scans on `ssi_geo_a`.
  std::atomic<bool> stop_htap{false};
  std::mutex err_mu;
  std::vector<std::string> conc_errors;
  auto record_err = [&](std::string msg) {
    std::lock_guard<std::mutex> lk(err_mu);
    conc_errors.push_back(std::move(msg));
  };

  std::vector<std::thread> workers;
  for (int w = 0; w < 2; ++w) {
    workers.emplace_back([&, w]() {
      auto ws = db_->CreateSession();
      for (int iter = 0; iter < 30; ++iter) {
        const int pk = 2000 + w * 100 + iter;
        const double x = static_cast<double>((pk % 15));
        const double y = static_cast<double>((iter % 10));
        auto ins =
            ws->Execute(fmt::format("INSERT INTO ssi_geo_a VALUES ({}, '{}')",
                                    pk, MakePointEwkt(x, y, 4326)));
        if (!ins.ok()) {
          record_err("writer insert: " + ins.status().message());
          return;
        }
        auto upd = ws->Execute(
            fmt::format("UPDATE ssi_geo_a SET geom = '{}' WHERE id = {}",
                        MakePointEwkt(x + 0.1, y + 0.1, 4326), pk));
        if (!upd.ok()) {
          record_err("writer update: " + upd.status().message());
          return;
        }
      }
    });
  }
  for (int r = 0; r < 2; ++r) {
    workers.emplace_back([&, r]() {
      auto rs = db_->CreateSession();
      while (!stop_htap.load(std::memory_order_acquire)) {
        const std::string q =
            (r == 0) ? "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(5 "
                       "5)') AS d "
                       "FROM ssi_geo_a ORDER BY d LIMIT 5"
                     : "SELECT id FROM ssi_geo_a "
                       "WHERE ST_DWithin(geom, 'SRID=4326;POINT(5 5)', 3.0)";
        auto res = rs->Execute(q);
        if (!res.ok() || res.value().empty()) {
          record_err("reader query failed");
          return;
        }
        if (r == 0) {
          const auto& rows = res.value()[0].rows;
          if (rows.size() != 5u) {
            record_err("reader KNN size != 5");
            return;
          }
          for (size_t i = 1; i < rows.size(); ++i) {
            if (rows[i][1].GetFloat8() + 1e-12 < rows[i - 1][1].GetFloat8()) {
              record_err("reader KNN distance non-monotonic");
              return;
            }
          }
        }
      }
    });
  }

  // Wait for both writer threads first, then stop readers.
  workers[0].join();
  workers[1].join();
  stop_htap.store(true, std::memory_order_release);
  workers[2].join();
  workers[3].join();
  ASSERT_TRUE(conc_errors.empty()) << conc_errors.front();
  AssertFilterParity(*s1,
                     "SELECT id FROM ssi_geo_a "
                     "WHERE ST_DWithin(geom, 'SRID=4326;POINT(5 5)', 3.0)",
                     /*expect_spatial_index=*/true);
  AssertKnnParity(
      *s1,
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(5 5)') AS d "
      "FROM ssi_geo_a ORDER BY d LIMIT 5",
      "SELECT id, ST_DistanceSphere(geom, 'SRID=4326;POINT(5 5)') AS d "
      "FROM ssi_geo_a ORDER BY d, id",
      /*dist_col_idx=*/1, /*expect_spatial_index=*/true, "metric=spherical");
}

// =============================================================================
// 6. EXPLAIN (ANALYZE, BUFFERS) Telemetry, LRU Eviction & Timeout Fallback
// =============================================================================

TEST_F(SpatialIndexScanIntegrationTest,
       ExplainAnalyzeBuffersTelemetryAndEvictionTimeoutFallback) {
  // Tight 18 KiB budget fits one 250-point spatial index (~13 KiB) and
  // triggers LRU eviction when a second index arrives.
  constexpr uint64_t kBudgetBytes = 18ULL * 1024ULL;
  OpenDb(/*spatial_budget_bytes=*/kBudgetBytes, /*sync_wal=*/false);
  auto sess = db_->CreateSession();

  auto populate_geo = [&](std::string_view tname, std::string_view iname,
                          double offset) {
    ExecOk(*sess, fmt::format("CREATE TABLE {} ("
                              "  id INT PRIMARY KEY,"
                              "  geom GEOMETRY NOT NULL"
                              ")",
                              tname));
    std::string sql = fmt::format("INSERT INTO {} VALUES ", tname);
    for (int id = 1; id <= 250; ++id) {
      if (id > 1) {
        sql += ", ";
      }
      const double x = offset + static_cast<double>((id - 1) % 25);
      const double y = offset + static_cast<double>((id - 1) / 25);
      fmt::format_to(std::back_inserter(sql), "({}, '{}')", id,
                     MakePointEwkt(x, y, 4326));
    }
    ExecOk(*sess, sql);
    ExecOk(*sess, fmt::format("CREATE INDEX {} ON {} USING gist (geom)", iname,
                              tname));
    ExecOk(*sess, fmt::format("ANALYZE {}", tname));
  };

  populate_geo("geo_a", "idx_geo_a", 0.0);

  auto tbl_a_res = db_->catalog()->GetTable("public", "geo_a");
  ASSERT_TRUE(tbl_a_res.ok()) << tbl_a_res.status().message();
  auto tbl_a = std::move(tbl_a_res).value();
  ASSERT_NE(tbl_a, nullptr);
  uint32_t idx_a_id = 0;
  for (const auto& idx : tbl_a->indexes) {
    if (idx.index_name == "idx_geo_a") {
      idx_a_id = idx.index_id;
    }
  }
  ASSERT_GT(idx_a_id, 0u);
  auto idx_a = db_->spatial_index_manager()->GetIndex(idx_a_id);
  ASSERT_NE(idx_a, nullptr);
  ASSERT_EQ(idx_a->state(), SidecarResidencyState::READY);
  ASSERT_GT(idx_a->tracked_bytes(), kBudgetBytes / 2u);
  ASSERT_LT(idx_a->tracked_bytes(), kBudgetBytes);

  // Add one post-backfill delta row so `delta_scanned > 0` is observable
  // alongside `refine_rejected > 0` (via a rotated diamond whose BBox corners
  // hit points like (0, 0) outside the diamond!).
  ExecOk(*sess, "INSERT INTO geo_a VALUES (251, 'SRID=4326;POINT(2.0 2.0)')");

  const std::string diamond_sql =
      "SELECT id FROM geo_a "
      "WHERE ST_Intersects(geom, "
      "  'SRID=4326;POLYGON((2 0, 4 2, 2 4, 0 2, 2 0))')";
  const std::string knn_sql =
      "SELECT id, geom <-> 'SRID=4326;POINT(2.1 2.1)' AS d "
      "FROM geo_a ORDER BY d LIMIT 5";
  const std::string knn_oracle =
      "SELECT id, geom <-> 'SRID=4326;POINT(2.1 2.1)' AS d "
      "FROM geo_a ORDER BY d, id";

  // 6a. `EXPLAIN (ANALYZE, BUFFERS)` telemetry on resident index path.
  {
    const std::string exp_filt = ExplainAnalyzeBuffersText(*sess, diamond_sql);
    EXPECT_NE(exp_filt.find("SpatialIndexScan on geo_a using idx_geo_a"),
              std::string::npos)
        << exp_filt;
    EXPECT_NE(exp_filt.find("(storage:"), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("multiget="), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("(spatial:"), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("rtree_nodes="), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("bbox_candidates="), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("delta_scanned="), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("mvcc_filtered="), std::string::npos) << exp_filt;
    EXPECT_NE(exp_filt.find("refine_rejected="), std::string::npos) << exp_filt;
    EXPECT_EQ(exp_filt.find("fallback=exact"), std::string::npos) << exp_filt;

    EXPECT_GT(ParseTelemetryUint64(exp_filt, "rtree_nodes").value_or(0), 0u)
        << exp_filt;
    EXPECT_GT(ParseTelemetryUint64(exp_filt, "bbox_candidates").value_or(0), 0u)
        << exp_filt;
    EXPECT_GT(ParseTelemetryUint64(exp_filt, "delta_scanned").value_or(0), 0u)
        << exp_filt;
    EXPECT_GT(ParseTelemetryUint64(exp_filt, "refine_rejected").value_or(0), 0u)
        << exp_filt;

    const std::string exp_knn = ExplainAnalyzeBuffersText(*sess, knn_sql);
    EXPECT_NE(exp_knn.find("SpatialIndexScan on geo_a using idx_geo_a"),
              std::string::npos)
        << exp_knn;
    EXPECT_NE(exp_knn.find("mode=knn, metric=euclidean, limit=5"),
              std::string::npos)
        << exp_knn;
    EXPECT_NE(exp_knn.find("emit_dist=true"), std::string::npos) << exp_knn;
    EXPECT_NE(exp_knn.find("(storage:"), std::string::npos) << exp_knn;
    EXPECT_NE(exp_knn.find("multiget="), std::string::npos) << exp_knn;
    EXPECT_NE(exp_knn.find("(spatial: rtree_nodes="), std::string::npos)
        << exp_knn;
    EXPECT_EQ(exp_knn.find("fallback=exact"), std::string::npos) << exp_knn;
  }

  // Flush `geo_a` clean so creating `idx_geo_b` triggers clean LRU eviction of
  // `idx_geo_a`.
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());
  populate_geo("geo_b", "idx_geo_b", 500.0);

  auto tbl_b_res = db_->catalog()->GetTable("public", "geo_b");
  ASSERT_TRUE(tbl_b_res.ok()) << tbl_b_res.status().message();
  auto tbl_b = std::move(tbl_b_res).value();
  ASSERT_NE(tbl_b, nullptr);
  uint32_t idx_b_id = 0;
  for (const auto& idx : tbl_b->indexes) {
    if (idx.index_name == "idx_geo_b") {
      idx_b_id = idx.index_id;
    }
  }
  ASSERT_GT(idx_b_id, 0u);
  auto idx_b = db_->spatial_index_manager()->GetIndex(idx_b_id);
  ASSERT_NE(idx_b, nullptr);

  EXPECT_EQ(idx_b->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx_a->state(), SidecarResidencyState::EVICTED);

  // 6b. With `idx_geo_a` cold/EVICTED and `SET spatial.catchup_timeout_ms = 0`,
  //     both filter and KNN emit `fallback=exact` while returning 100%
  //     identical results against `spatial.enable_indexscan = off`.
  ExecOk(*sess, "INSERT INTO geo_a VALUES (252, 'SRID=4326;POINT(2.05 2.05)')");
  ExecOk(*sess, "SET spatial.catchup_timeout_ms = 0");

  const std::string exp_evicted_f =
      ExplainAnalyzeBuffersText(*sess, diamond_sql);
  EXPECT_NE(exp_evicted_f.find("SpatialIndexScan"), std::string::npos)
      << exp_evicted_f;
  EXPECT_NE(exp_evicted_f.find("fallback=exact"), std::string::npos)
      << exp_evicted_f;
  AssertFilterParity(*sess, diamond_sql, /*expect_spatial_index=*/true);

  // `exp_evicted_f` / `AssertFilterParity` triggered background cold reload of
  // `idx_geo_a`; wait for any in-flight `RELOADING` state to settle cleanly
  // before flushing and re-evicting `idx_geo_a` deterministically via `geo_b`.
  ExecOk(*sess, "SET spatial.catchup_timeout_ms = 5000");
  auto settle_res =
      db_->spatial_index_manager()->EnsureResident(idx_a_id, 5000);
  ASSERT_TRUE(settle_res.ok()) << settle_res.status().message();
  ASSERT_NE(idx_a->state(), SidecarResidencyState::RELOADING);
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());
  (void)ExecOk(*sess,
               "SELECT id FROM geo_b "
               "WHERE ST_DWithin(geom, 'SRID=4326;POINT(502 502)', 2.5)");
  ASSERT_EQ(idx_a->state(), SidecarResidencyState::EVICTED);
  ExecOk(*sess, "SET spatial.catchup_timeout_ms = 0");

  const std::string exp_evicted_k = ExplainAnalyzeBuffersText(*sess, knn_sql);
  EXPECT_NE(exp_evicted_k.find("fallback=exact"), std::string::npos)
      << exp_evicted_k;
  AssertKnnParity(*sess, knn_sql, knn_oracle, /*dist_col_idx=*/1,
                  /*expect_spatial_index=*/true, "emit_dist=true");

  // 6c. Restore generous catch-up timeout: `geo_a` cold-reloads (LRU-evicting
  //     `idx_geo_b`) and resumes fast index execution (`fallback=exact` gone).
  ExecOk(*sess, "SET spatial.catchup_timeout_ms = 5000");
  const std::string exp_reloaded_k = ExplainAnalyzeBuffersText(*sess, knn_sql);
  EXPECT_NE(exp_reloaded_k.find("SpatialIndexScan"), std::string::npos)
      << exp_reloaded_k;
  EXPECT_EQ(exp_reloaded_k.find("fallback=exact"), std::string::npos)
      << exp_reloaded_k;
  EXPECT_EQ(idx_a->state(), SidecarResidencyState::READY);
  EXPECT_GE(idx_a->reload_count(), 1u);
  EXPECT_EQ(idx_b->state(), SidecarResidencyState::EVICTED);
  AssertKnnParity(*sess, knn_sql, knn_oracle, /*dist_col_idx=*/1,
                  /*expect_spatial_index=*/true);

  // 6d. Budget-cap abort fallback (default timeout, `idx_geo_b` evicted and
  //     budget shrunk below `idx_geo_b` size): `geo_b` falls back cleanly to
  //     `fallback=exact` with identical rows without evicting sibling `idx_a`.
  ExecOk(*sess, "RESET spatial.catchup_timeout_ms");
  db_->memory_pool()->SetSpatialIndexMemoryBudget(64u);
  const std::string geo_b_sql =
      "SELECT id FROM geo_b "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(502 502)', 2.5)";
  const std::string exp_b_oom = ExplainAnalyzeBuffersText(*sess, geo_b_sql);
  EXPECT_NE(exp_b_oom.find("SpatialIndexScan"), std::string::npos) << exp_b_oom;
  EXPECT_NE(exp_b_oom.find("fallback=exact"), std::string::npos) << exp_b_oom;
  EXPECT_EQ(idx_b->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(idx_a->state(), SidecarResidencyState::READY);
  AssertFilterParity(*sess, geo_b_sql, /*expect_spatial_index=*/true);
}

}  // namespace
}  // namespace rocksql
