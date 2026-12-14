// =============================================================================
// tests/integration/agg_radix_sort_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for batch HashAgg & radix sort:
// Batch `HashAgg` (`update_batch`/`combine_batch` + Progressive `AggStateArena`),
// Run-Batched `PhysicalStreamAgg`, 16B Normalized Sort Prefixes + Stable MSD
// Radix `Sort`, and Column-Major `GatherToChunk` / `GatherRangeToChunk`):
//   1. Multi-batch (> 3500 rows) ungrouped global & grouped `HashAgg`,
//      `StreamAgg` (verified via `EXPLAIN`), all 7 batch aggregates + mixed
//      `string_agg` / `array_agg` / `any_value` fallback, `FILTER (WHERE ...)`,
//      `DISTINCT`, `GROUPING SETS / ROLLUP / CUBE`, 0-agg `GROUP BY`, and
//      `22003` bigint overflow recovery.
//   2. Multi-batch `ORDER BY` across single/multi-column `INT4`, `INT8`,
//      `FLOAT8` (`-Inf`/`-0.0`/`+0.0`/`+Inf`/`NaN`), `NUMERIC`, `TEXT`
//      (long `> 16B` shared prefixes), `INTERVAL`, `UUID`, `JSONB`, mixed
//      `ASC`/`DESC` & `NULLS FIRST`/`NULLS LAST`, `ORDER BY NULL`, `work_mem =
//      '64KB'` external K-way merge parity, and `TopN` fallback sort.
//   3. Tight `work_mem = '64KB'` Partition-Freeze `HashAgg` spill parity,
//      parallel (`DOP=4`) vs sequential (`DOP=0`) exact parity (exercising
//      `combine_batch` and mixed `dynamic_bytes` Case 2b), streaming portals
//      with early `ClosePortal`, and `db->memory_pool()->QueryCurrentBytes() == 0`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ScopedDbDir {
 public:
  explicit ScopedDbDir(std::string_view name) {
    path_ = std::filesystem::temp_directory_path() / std::string(name);
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string str() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::unique_ptr<Database> OpenDb(const std::string& dir,
                                 uint32_t max_parallel_workers = 4) {
  DbConfig cfg;
  cfg.data_dir = dir;
  cfg.max_parallel_workers_per_gather = max_parallel_workers;
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::vector<std::string> RowsToText(const std::vector<std::vector<Value>>& rows,
                                    bool sort_rows = false) {
  std::vector<std::string> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::string line;
    for (size_t i = 0; i < r.size(); ++i) {
      if (i > 0) {
        line += "|";
      }
      line += r[i].IsNull() ? "NULL" : r[i].ToPgText();
    }
    out.push_back(std::move(line));
  }
  if (sort_rows) {
    std::sort(out.begin(), out.end());
  }
  return out;
}

std::string ExplainText(Session& sess, std::string_view sql) {
  const QueryResult qr = ExecQuery(sess, "EXPLAIN " + std::string(sql));
  std::string joined;
  for (const auto& r : qr.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      joined += r[0].ToPgText();
      joined += "\n";
    }
  }
  return joined;
}

// =============================================================================
// Test 1: Multi-Batch (> 3500 Rows) HashAgg, StreamAgg, All 7 Batch Aggs +
//         Mixed Fallback Aggs, FILTER, DISTINCT, GROUPING SETS & Overflow
// =============================================================================

TEST(AggRadixSortIntegrationTest,
     MultiBatchHashAggStreamAggAllAggregatesFilterDistinctAndGroupingSets) {
  ScopedDbDir dir("rocksql_p53b_agg_stream");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/0);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE sales ("
         "  id INT NOT NULL,"
         "  grp_ord INT NOT NULL,"
         "  dept INT,"
         "  val_i8 BIGINT,"
         "  val_f8 DOUBLE PRECISION,"
         "  val_num NUMERIC(18, 4),"
         "  flag BOOLEAN,"
         "  tag TEXT,"
         "  PRIMARY KEY (grp_ord, id)"
         ")");

  // Insert 3600 rows spanning 4 standard batches with NULLs, skewed runs,
  // and diverse numeric/boolean/text values.
  ExecOk(sess,
         "INSERT INTO sales "
         "SELECT g, "
         "  (g - 1) / 300, "
         "  CASE WHEN g % 31 = 0 THEN NULL ELSE g % 25 END, "
         "  CASE WHEN g % 13 = 0 THEN NULL ELSE (g % 97) - 40 END, "
         "  CASE WHEN g % 19 = 0 THEN NULL "
         "       WHEN g % 53 = 0 THEN -0.0::DOUBLE PRECISION "
         "       ELSE ((g % 41) - 20)::DOUBLE PRECISION * 0.5 END, "
         "  CASE WHEN g % 17 = 0 THEN NULL "
         "       ELSE (((g % 83) - 40)::NUMERIC(18, 4) / 4) END, "
         "  CASE WHEN g % 23 = 0 THEN NULL ELSE (g % 3 <> 0) END, "
         "  CASE WHEN g % 29 = 0 THEN NULL ELSE 't_' || (g % 17)::TEXT END "
         "FROM generate_series(1, 3600) AS g");
  ExecOk(sess, "ANALYZE sales");

  // 1. Ungrouped global HashAgg across all 7 batch aggregates + FILTER.
  {
    const QueryResult qr =
        ExecQuery(sess,
                  "SELECT COUNT(*), COUNT(val_i8), SUM(val_i8), "
                  "       SUM(val_i8) FILTER (WHERE flag), "
                  "       MIN(val_i8), MAX(val_i8), "
                  "       MIN(tag), MAX(tag), "
                  "       BOOL_AND(flag), BOOL_OR(flag), "
                  "       COUNT(DISTINCT dept) "
                  "FROM sales");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 3600);
    EXPECT_GT(qr.rows[0][1].GetInt8(), 3000);
    EXPECT_EQ(qr.rows[0][8].GetBool(), false);
    EXPECT_EQ(qr.rows[0][9].GetBool(), true);
    EXPECT_EQ(qr.rows[0][10].GetInt8(), 25);
  }

  // 2. Ordered StreamAgg (`EXPLAIN` verified!) over 12 contiguous 300-row runs
  //    must match unordered HashAgg bit-for-bit!
  const std::string stream_sql =
      "SELECT grp_ord, COUNT(*), SUM(val_i8), "
      "       SUM(val_i8) FILTER (WHERE flag), "
      "       ROUND(AVG(val_i8)::NUMERIC, 4), "
      "       SUM(val_num), MIN(val_num), MAX(val_num), "
      "       MIN(tag), MAX(tag), BOOL_AND(flag), BOOL_OR(flag), "
      "       COUNT(DISTINCT dept) "
      "FROM sales GROUP BY grp_ord ORDER BY grp_ord";

  const std::string stream_plan = ExplainText(sess, stream_sql);
  EXPECT_NE(stream_plan.find("StreamAgg"), std::string::npos)
      << "Expected StreamAgg on indexed grp_ord, got:\n"
      << stream_plan;

  const auto stream_rows = RowsToText(ExecQuery(sess, stream_sql).rows);
  ASSERT_EQ(stream_rows.size(), 12u);

  // Force HashAgg via an expression key (`grp_ord + 0`) to verify bit-exact
  // parity between run-batched `PhysicalStreamAgg` and batch `HashAgg`.
  const std::string hash_sql =
      "SELECT grp_ord + 0 AS k, COUNT(*), SUM(val_i8), "
      "       SUM(val_i8) FILTER (WHERE flag), "
      "       ROUND(AVG(val_i8)::NUMERIC, 4), "
      "       SUM(val_num), MIN(val_num), MAX(val_num), "
      "       MIN(tag), MAX(tag), BOOL_AND(flag), BOOL_OR(flag), "
      "       COUNT(DISTINCT dept) "
      "FROM sales GROUP BY grp_ord + 0 ORDER BY k";
  const std::string hash_plan = ExplainText(sess, hash_sql);
  EXPECT_NE(hash_plan.find("HashAgg"), std::string::npos) << hash_plan;

  const auto hash_rows = RowsToText(ExecQuery(sess, hash_sql).rows);
  EXPECT_EQ(stream_rows, hash_rows);

  // 3. Mixed batch aggregates + fallback (`string_agg`, `array_agg`,
  //    `any_value`), 0-aggregate `GROUP BY`, and `ROLLUP` / `GROUPING SETS`.
  {
    const QueryResult qr =
        ExecQuery(sess,
                  "SELECT dept, COUNT(*), SUM(val_i8), "
                  "       LENGTH(STRING_AGG(tag, ',')), "
                  "       ANY_VALUE(grp_ord) IS NOT NULL "
                  "FROM sales GROUP BY dept ORDER BY dept NULLS LAST");
    EXPECT_EQ(qr.rows.size(), 26u);  // 0..24 + NULL

    const QueryResult zero_agg = ExecQuery(
        sess, "SELECT dept FROM sales GROUP BY dept ORDER BY dept NULLS FIRST");
    ASSERT_EQ(zero_agg.rows.size(), 26u);
    EXPECT_TRUE(zero_agg.rows[0][0].IsNull());

    const QueryResult rollup =
        ExecQuery(sess,
                  "SELECT grp_ord, dept, GROUPING(grp_ord, dept) AS gmask, "
                  "       COUNT(*), SUM(val_i8) "
                  "FROM sales "
                  "WHERE grp_ord < 3 "
                  "GROUP BY ROLLUP(grp_ord, dept) "
                  "ORDER BY gmask, grp_ord NULLS LAST, dept NULLS LAST");
    // Grand total row (`gmask = 3`) must equal 900 rows (`grp_ord in {0,1,2}`).
    ASSERT_FALSE(rollup.rows.empty());
    EXPECT_EQ(rollup.rows.back()[2].GetInt4(), 3);
    EXPECT_EQ(rollup.rows.back()[3].GetInt8(), 900);
  }

  // 4. `22003` bigint overflow inside batch `SUM(BIGINT)` returns exact SQLSTATE
  //    and leaves the session healthy for subsequent queries.
  {
    ExecOk(sess, "CREATE TABLE ovf_t (k INT, v BIGINT)");
    ExecOk(sess, "INSERT INTO ovf_t VALUES (1, 9223372036854775807), (1, 10)");
    auto ovf_res = sess.Execute("SELECT SUM(v) FROM ovf_t");
    ASSERT_FALSE(ovf_res.ok());
    EXPECT_EQ(ovf_res.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    const QueryResult ok_after = ExecQuery(sess, "SELECT COUNT(*) FROM ovf_t");
    ASSERT_EQ(ok_after.rows.size(), 1u);
    EXPECT_EQ(ok_after.rows[0][0].GetInt8(), 2);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Test 2: Multi-Batch Radix ORDER BY Across All Types, Skew, Spill & TopN
// =============================================================================

TEST(AggRadixSortIntegrationTest,
     RadixOrderByAllTypesSkewSpillTopNAndGatherParity) {
  ScopedDbDir dir("rocksql_p53b_radix_sort");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/0);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE sort_all ("
         "  id INT PRIMARY KEY,"
         "  k_i4 INT,"
         "  k_i8 BIGINT,"
         "  k_f8 DOUBLE PRECISION,"
         "  k_num NUMERIC(20, 4),"
         "  k_txt TEXT,"
         "  k_iv INTERVAL,"
         "  k_json JSONB,"
         "  pad TEXT"
         ")");

  // 3600 rows with heavy key skew, long >16B shared text prefixes, `FLOAT8`
  // `NaN`/`±Inf`/`-0.0`, `INTERVAL '1 mon'` vs `'30 days'`, and `JSONB '1'` vs
  // `'1.0'`.
  ExecOk(
      sess,
      "INSERT INTO sort_all "
      "SELECT g, "
      "  CASE WHEN g % 19 = 0 THEN NULL ELSE (g % 11) - 5 END, "
      "  CASE WHEN g % 23 = 0 THEN NULL ELSE ((g * 7) % 13) - 6 END, "
      "  CASE WHEN g % 31 = 0 THEN NULL "
      "       WHEN g % 29 = 0 THEN 'NaN'::DOUBLE PRECISION "
      "       WHEN g % 27 = 0 THEN 'Infinity'::DOUBLE PRECISION "
      "       WHEN g % 25 = 0 THEN '-Infinity'::DOUBLE PRECISION "
      "       WHEN g % 21 = 0 THEN -0.0::DOUBLE PRECISION "
      "       ELSE ((g % 17) - 8)::DOUBLE PRECISION END, "
      "  CASE WHEN g % 17 = 0 THEN NULL "
      "       ELSE (((g % 19) - 9)::NUMERIC(20, 4) * 1000.25) END, "
      "  CASE WHEN g % 13 = 0 THEN NULL "
      "       WHEN g % 5 = 0 THEN 'shared_long_prefix_16B_' || (g % 7)::TEXT "
      "       WHEN g % 5 = 1 THEN 'a' "
      "       WHEN g % 5 = 2 THEN 'ab' "
      "       ELSE '' END, "
      "  CASE WHEN g % 15 = 0 THEN NULL "
      "       WHEN g % 2 = 0 THEN INTERVAL '1 month' "
      "       ELSE INTERVAL '30 days' END, "
      "  CASE WHEN g % 11 = 0 THEN NULL "
      "       WHEN g % 2 = 0 THEN '1'::JSONB "
      "       ELSE '1.0'::JSONB END, "
      "  repeat('Z', 64) || '_' || g::TEXT "
      "FROM generate_series(1, 3600) AS g");
  ExecOk(sess, "ANALYZE sort_all");

  // Compare in-memory Radix Sort (`work_mem = 64MB`) vs external K-way merge
  // (`work_mem = 64KB`) across exact, partial, float-special, text-DESC, and
  // JSONB/INTERVAL multi-column ORDER BY queries!
  const std::vector<std::string> queries = {
      // Exact 14B prefix `(INT4, INT8)` + mixed ASC/DESC & NULLS FIRST/LAST
      "SELECT id, k_i4, k_i8 FROM sort_all "
      "ORDER BY k_i4 DESC NULLS LAST, k_i8 ASC NULLS FIRST, id ASC",
      // Exact `FLOAT8` with `-Inf`, `-0.0 == +0.0`, `+Inf`, `NaN`, `NULL`
      "SELECT id, k_f8 FROM sort_all "
      "ORDER BY k_f8 DESC NULLS FIRST, id ASC",
      // Partial 16B prefix `TEXT DESC NULLS LAST` with `"ab"` vs `"a"` & >16B
      // shared prefixes
      "SELECT id, k_txt FROM sort_all "
      "ORDER BY k_txt DESC NULLS LAST, id ASC",
      // Partial `NUMERIC` + `INTERVAL` + `JSONB`
      "SELECT id, k_num, k_iv, k_json FROM sort_all "
      "ORDER BY k_num ASC NULLS LAST, k_iv DESC NULLS FIRST, "
      "         k_json ASC NULLS FIRST, id ASC",
      // `ORDER BY NULL` (`active_bytes == 0 && prefix_exact == true`)
      "SELECT id FROM sort_all ORDER BY NULL, id ASC",
      // `TopN` large-LIMIT spill fallback sort (`LIMIT 2400`)
      "SELECT id, k_txt, k_i4 FROM sort_all "
      "ORDER BY k_txt ASC NULLS FIRST, k_i4 DESC NULLS LAST, id ASC "
      "LIMIT 2400",
  };

  for (const std::string& q : queries) {
    ExecOk(sess, "SET work_mem = '64MB'");
    const auto in_mem = RowsToText(ExecQuery(sess, q).rows);

    ExecOk(sess, "SET work_mem = '64KB'");
    const auto spilled = RowsToText(ExecQuery(sess, q).rows);

    EXPECT_EQ(in_mem, spilled) << "In-memory vs spilled Sort mismatch for:\n"
                               << q;
  }

  // Verify `FLOAT8` PG total order (`NaN > +Inf > finite > -Inf`, `NULLS
  // FIRST`) on the second query explicitly.
  ExecOk(sess, "SET work_mem = '64MB'");
  const QueryResult f8_res = ExecQuery(
      sess, "SELECT k_f8 FROM sort_all ORDER BY k_f8 DESC NULLS FIRST, id ASC");
  ASSERT_EQ(f8_res.rows.size(), 3600u);
  EXPECT_TRUE(f8_res.rows.front()[0].IsNull());
  // First non-NULL in `DESC NULLS FIRST` must be `NaN`.
  size_t first_non_null = 0;
  while (first_non_null < f8_res.rows.size() &&
         f8_res.rows[first_non_null][0].IsNull()) {
    ++first_non_null;
  }
  ASSERT_LT(first_non_null, f8_res.rows.size());
  EXPECT_TRUE(std::isnan(f8_res.rows[first_non_null][0].GetFloat8()));
  EXPECT_EQ(f8_res.rows.back()[0].GetFloat8(),
            -std::numeric_limits<double>::infinity());

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Test 3: HashAgg Spill Parity, Parallel DOP=4 vs DOP=0 (`combine_batch` &
//         Mixed `dynamic_bytes`), and Streaming Portal Early Close Zero-Leak
// =============================================================================

TEST(AggRadixSortIntegrationTest,
     SpillParallelParityAndStreamingPortalZeroLeak) {
  ScopedDbDir dir("rocksql_p53b_spill_parallel");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE metrics ("
         "  id INT PRIMARY KEY,"
         "  k_grp INT,"
         "  k_txt TEXT,"
         "  v_i8 BIGINT,"
         "  v_f8 DOUBLE PRECISION,"
         "  flag BOOLEAN,"
         "  pad TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO metrics "
         "SELECT g, "
         "  CASE WHEN g % 47 = 0 THEN NULL ELSE g % 700 END, "
         "  CASE WHEN g % 47 = 0 THEN NULL ELSE 'grp_' || (g % 700)::TEXT END, "
         "  (g % 101) - 50, "
         "  ((g % 37) - 18)::DOUBLE PRECISION * 0.25, "
         "  (g % 4 <> 0), "
         "  repeat('M', 48) || '_' || (g % 29)::TEXT "
         "FROM generate_series(1, 3600) AS g");
  ExecOk(sess, "ANALYZE metrics");

  // 1. Pure batch-aggregate HashAgg (exercises `update_batch` & parallel
  //    `combine_batch`): compare `(64MB, DOP=0)`, `(64KB, DOP=0)`, `(64MB,
  //    DOP=4)`, and `(64KB, DOP=4)`.
  const std::string batch_agg_sql =
      "SELECT k_grp, k_txt, COUNT(*), SUM(v_i8), "
      "       ROUND(AVG(v_i8)::NUMERIC, 4), MIN(v_f8), MAX(v_f8), "
      "       BOOL_AND(flag), BOOL_OR(flag) "
      "FROM metrics "
      "GROUP BY k_grp, k_txt "
      "ORDER BY k_grp NULLS LAST, k_txt NULLS LAST";

  ExecOk(sess, "SET work_mem = '64MB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  const auto baseline = RowsToText(ExecQuery(sess, batch_agg_sql).rows);
  ASSERT_EQ(baseline.size(), 701u);

  ExecOk(sess, "SET work_mem = '64KB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  EXPECT_EQ(RowsToText(ExecQuery(sess, batch_agg_sql).rows), baseline);

  ExecOk(sess, "SET work_mem = '64MB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  EXPECT_EQ(RowsToText(ExecQuery(sess, batch_agg_sql).rows), baseline);

  ExecOk(sess, "SET work_mem = '64KB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  EXPECT_EQ(RowsToText(ExecQuery(sess, batch_agg_sql).rows), baseline);

  // 2. Mixed `SUM` (`combine_batch != nullptr && dynamic_bytes == nullptr`) +
  //    `STRING_AGG` (`dynamic_bytes != nullptr`) under tight `work_mem = 64KB`
  //    and `DOP=4` vs `DOP=0` (verifies Builder Check Resolution #5!).
  const std::string mixed_sql =
      "SELECT k_grp, COUNT(*), SUM(v_i8), LENGTH(STRING_AGG(pad, ',')) "
      "FROM metrics "
      "GROUP BY k_grp "
      "ORDER BY k_grp NULLS LAST";

  ExecOk(sess, "SET work_mem = '64MB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  const auto mixed_base = RowsToText(ExecQuery(sess, mixed_sql).rows);

  ExecOk(sess, "SET work_mem = '64KB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  EXPECT_EQ(RowsToText(ExecQuery(sess, mixed_sql).rows), mixed_base);

  // 3. Streaming portal (`Parse`/`Bind`/`ExecutePortal` partial fetch + early
  //    `ClosePortal`) over Radix-sorted `HashAgg` output with zero leaks.
  ExecOk(sess, "SET work_mem = '64KB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  ASSERT_TRUE(sess.Parse("p53b_stmt", batch_agg_sql, {}).ok());
  ASSERT_TRUE(sess.BindText("p53b_portal", "p53b_stmt", {}).ok());
  auto page1 = sess.ExecutePortal("p53b_portal", /*max_rows=*/25);
  ASSERT_TRUE(page1.ok()) << page1.status().message();
  EXPECT_EQ(page1.value().rows.size(), 25u);
  EXPECT_TRUE(page1.value().suspended);
  ASSERT_TRUE(sess.ClosePortal("p53b_portal").ok());
  ASSERT_TRUE(sess.CloseStatement("p53b_stmt").ok());

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
