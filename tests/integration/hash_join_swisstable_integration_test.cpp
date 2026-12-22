// =============================================================================
// tests/integration/hash_join_swisstable_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for SwissTable vectorized HashJoin:
// 16B SwissTable SIMD Hash Table & Vectorized HashJoin Probe / Prefetching):
//   1. Multi-batch (> 3000 rows) SQL queries across ALL 8 join types (`INNER`,
//      `LEFT`, `RIGHT`, `FULL`, `SEMI`/`IN`, `ANTI`/`NOT IN` with NULLs,
//      `MARK`/`EXISTS` + 3VL `IN` in `SELECT`, and `SINGLE` scalar subquery)
//      over composite multi-column keys (`INT4`, `TEXT`, `NUMERIC`, `FLOAT8`
//      `NaN`/`-0.0`), `IS NOT DISTINCT FROM` null-safe joins, wide
//      `TEXT`/`JSONB`/`ARRAY` probe payload columns (verifying zero-copy
//      `ReferenceAndSlice` CoW safety across downstream `Projection`/`Filter`/
//      `Sort`/`HashAgg`), residual filters, and high duplicate fan-out
//      (`HAVE_MORE_OUTPUT`).
//   2. Grace-Hash spill under tight `work_mem = 64KB` (including recursive
//      skew splitting and `LEFT`/`FULL` unmatched build draining), verifying
//      bit-exact hash parity between in-memory and spilled runs.
//   3. Parallel (`max_parallel_workers_per_gather = 4`) vs sequential (`0`)
//      exact parity, streaming portals (`Parse`/`Bind`/`ExecutePortal` + early
//      `ClosePortal`), and zero `RootMemoryPool` leaks (`QueryCurrentBytes() == 0`).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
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

// =============================================================================
// Test 1: Multi-Batch (> 3000 Rows) All 8 Join Types, Composite Keys,
//         Null-Safe Joins, Wide Probe Columns & High Fan-Out
// =============================================================================

TEST(HashJoinSwissTableIntegrationTest,
     MultiBatchAllEightJoinTypesCompositeKeysWidePayloadAndFanOut) {
  ScopedDbDir dir("rocksql_p53a_all_joins");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/0);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Build table (`dim_b`, 1200 rows) and probe table (`fact_p`, 3200 rows)
  // spanning multiple standard 1024-row chunks with NULL keys, composite
  // (`INT4`, `TEXT`, `NUMERIC`, `FLOAT8`) keys, and wide `TEXT`/`JSONB`/`ARRAY`
  // probe columns.
  ExecOk(sess,
         "CREATE TABLE dim_b ("
         "  id INT PRIMARY KEY,"
         "  k_int INT,"
         "  k_txt TEXT,"
         "  k_num NUMERIC(10, 2),"
         "  k_flt DOUBLE PRECISION,"
         "  b_val INT NOT NULL,"
         "  b_tag TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO dim_b "
         "SELECT g, "
         "  CASE WHEN g % 40 = 0 THEN NULL ELSE g % 250 END, "
         "  CASE WHEN g % 40 = 0 THEN NULL ELSE 'k_' || (g % 250)::TEXT END, "
         "  CASE WHEN g % 40 = 0 THEN NULL ELSE ((g % 250)::NUMERIC(10, 2) / "
         "2.00::NUMERIC(10, 2)) END, "
         "  CASE WHEN g % 100 = 0 THEN 'NaN'::DOUBLE PRECISION "
         "       WHEN g % 50 = 0 THEN (-0.0)::DOUBLE PRECISION "
         "       ELSE (g % 250)::DOUBLE PRECISION END, "
         "  g * 3, "
         "  'build_wide_payload_' || repeat('B', 24) || '_' || g::TEXT "
         "FROM generate_series(1, 1200) AS g");

  ExecOk(sess,
         "CREATE TABLE fact_p ("
         "  id INT PRIMARY KEY,"
         "  k_int INT,"
         "  k_txt TEXT,"
         "  k_num NUMERIC(10, 2),"
         "  k_flt DOUBLE PRECISION,"
         "  p_val INT NOT NULL,"
         "  p_wide TEXT,"
         "  p_json JSONB,"
         "  p_arr INT[]"
         ")");
  ExecOk(sess,
         "INSERT INTO fact_p "
         "SELECT g, "
         "  CASE WHEN g % 37 = 0 THEN NULL ELSE g % 300 END, "
         "  CASE WHEN g % 37 = 0 THEN NULL ELSE 'k_' || (g % 300)::TEXT END, "
         "  CASE WHEN g % 37 = 0 THEN NULL ELSE ((g % 300)::NUMERIC(10, 2) / "
         "2.00::NUMERIC(10, 2)) END, "
         "  CASE WHEN g % 100 = 0 THEN 'NaN'::DOUBLE PRECISION "
         "       WHEN g % 50 = 0 THEN (0.0)::DOUBLE PRECISION "
         "       ELSE (g % 300)::DOUBLE PRECISION END, "
         "  g * 2, "
         "  'probe_wide_zero_copy_' || repeat('P', 32) || '_' || g::TEXT, "
         "  ('{\"id\":' || g::TEXT || ',\"grp\":' || (g % 10)::TEXT || "
         "'}')::JSONB, "
         "  ARRAY[g, g + 1, g % 7] "
         "FROM generate_series(1, 3200) AS g");

  // Unique lookup table for scalar subquery (`SINGLE` join).
  ExecOk(sess,
         "CREATE TABLE dim_uniq ("
         "  k INT PRIMARY KEY,"
         "  label TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO dim_uniq "
         "SELECT g, 'uniq_' || g::TEXT FROM generate_series(0, 199) AS g");

  ExecOk(sess, "ANALYZE dim_b");
  ExecOk(sess, "ANALYZE fact_p");
  ExecOk(sess, "ANALYZE dim_uniq");

  // Confirm the physical optimizer chooses `Hash Join` on our composite-key
  // and `IS NOT DISTINCT FROM` queries (not NestedLoop / MergeJoin fallback).
  {
    auto exp = ExecQuery(sess,
                         "EXPLAIN SELECT COUNT(*) FROM fact_p p "
                         "INNER JOIN dim_b b "
                         "  ON p.k_int = b.k_int AND p.k_txt = b.k_txt "
                         " AND p.k_num = b.k_num AND p.k_flt = b.k_flt");
    std::string plan_text;
    for (const auto& row : exp.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        plan_text += row[0].ToPgText() + "\n";
      }
    }
    EXPECT_NE(plan_text.find("HashJoin"), std::string::npos) << plan_text;

    auto exp_ns =
        ExecQuery(sess,
                  "EXPLAIN SELECT COUNT(*) FROM fact_p p JOIN dim_b b "
                  "  ON p.k_int IS NOT DISTINCT FROM b.k_int");
    std::string ns_plan;
    for (const auto& row : exp_ns.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        ns_plan += row[0].ToPgText() + "\n";
      }
    }
    EXPECT_NE(ns_plan.find("HashJoin"), std::string::npos) << ns_plan;
  }

  // 1. INNER + composite keys (INT4, TEXT, NUMERIC, FLOAT8 NaN/-0.0) +
  //    residual filter + downstream Projection/Sort/HashAgg over wide columns.
  {
    auto r = ExecQuery(
        sess,
        "SELECT COUNT(*), SUM(p.p_val + b.b_val), MIN(p.p_wide), MAX(b.b_tag) "
        "FROM fact_p p "
        "INNER JOIN dim_b b "
        "  ON p.k_int = b.k_int "
        " AND p.k_txt = b.k_txt "
        " AND p.k_num = b.k_num "
        " AND p.k_flt = b.k_flt "
        "WHERE p.p_val > b.b_val "
        "  AND p.p_arr[1] = p.id");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_GT(r.rows[0][0].GetInt8(), 500);
    EXPECT_FALSE(r.rows[0][2].IsNull());
    EXPECT_FALSE(r.rows[0][3].IsNull());
  }

  // 2. LEFT, RIGHT, FULL outer joins with residual predicate & unmatched
  //    `Drain()` emission, verified against exact `FULL = INNER + LEFT_ONLY +
  //    RIGHT_ONLY` set identity.
  {
    auto r_inner = ExecQuery(sess,
                             "SELECT COUNT(*) FROM dim_b b INNER JOIN fact_p p "
                             "  ON b.k_int = p.k_int AND b.b_val < p.p_val");
    auto r_left = ExecQuery(
        sess,
        "SELECT COUNT(*), COUNT(p.id) FROM dim_b b LEFT JOIN fact_p p "
        "  ON b.k_int = p.k_int AND b.b_val < p.p_val");
    auto r_right = ExecQuery(
        sess,
        "SELECT COUNT(*), COUNT(b.id) FROM dim_b b RIGHT JOIN fact_p p "
        "  ON b.k_int = p.k_int AND b.b_val < p.p_val");
    auto r_full = ExecQuery(sess,
                            "SELECT COUNT(*), COUNT(b.id), COUNT(p.id) FROM "
                            "dim_b b FULL JOIN fact_p p "
                            "  ON b.k_int = p.k_int AND b.b_val < p.p_val");

    const int64_t inner_cnt = r_inner.rows[0][0].GetInt8();
    const int64_t left_total = r_left.rows[0][0].GetInt8();
    const int64_t left_matched = r_left.rows[0][1].GetInt8();
    const int64_t right_total = r_right.rows[0][0].GetInt8();
    const int64_t right_matched = r_right.rows[0][1].GetInt8();
    const int64_t full_total = r_full.rows[0][0].GetInt8();

    EXPECT_GT(inner_cnt, 1000);
    EXPECT_EQ(left_matched, inner_cnt);
    EXPECT_EQ(right_matched, inner_cnt);
    const int64_t left_only = left_total - inner_cnt;
    const int64_t right_only = right_total - inner_cnt;
    EXPECT_GT(left_only, 0);
    EXPECT_GT(right_only, 0);
    EXPECT_EQ(full_total, inner_cnt + left_only + right_only);
  }

  // 3. Null-safe `IS NOT DISTINCT FROM` join verifying NULL == NULL matches.
  {
    auto r_ns = ExecQuery(sess,
                          "SELECT COUNT(*) FROM fact_p p JOIN dim_b b "
                          "  ON p.k_int IS NOT DISTINCT FROM b.k_int "
                          "WHERE p.k_int IS NULL AND b.k_int IS NULL");
    // fact_p has floor(3200 / 37) = 86 NULLs; dim_b has 1200 / 40 = 30 NULLs.
    EXPECT_EQ(r_ns.rows[0][0].GetInt8(), 86 * 30);
  }

  // 4. SEMI (`IN`), ANTI (`NOT EXISTS`), MARK (3VL `IN` in SELECT list with
  //    NULLs in both sides + correlated `EXISTS`), and SINGLE (scalar subquery).
  {
    auto r_semi = ExecQuery(sess,
                            "SELECT COUNT(*) FROM fact_p p "
                            "WHERE p.k_int IN (SELECT b.k_int FROM dim_b b "
                            "WHERE b.k_int IS NOT NULL)");
    auto r_anti = ExecQuery(sess,
                            "SELECT COUNT(*) FROM fact_p p "
                            "WHERE NOT EXISTS ("
                            "  SELECT 1 FROM dim_b b "
                            "  WHERE b.k_int = p.k_int AND b.b_val > p.p_val"
                            ")");
    EXPECT_GT(r_semi.rows[0][0].GetInt8(), 2000);
    EXPECT_GT(r_anti.rows[0][0].GetInt8(), 500);

    // 3VL MARK (`IN` with NULLs present in dim_b -> unmatched non-NULL probe
    // rows yield NULL, matched yield TRUE, NULL probe yields NULL).
    auto r_mark_3vl = ExecQuery(
        sess,
        "SELECT "
        "  COUNT(*) FILTER (WHERE m = TRUE), "
        "  COUNT(*) FILTER (WHERE m = FALSE), "
        "  COUNT(*) FILTER (WHERE m IS NULL) "
        "FROM ("
        "  SELECT p.id, (p.k_int IN (SELECT b.k_int FROM dim_b b)) AS m "
        "  FROM fact_p p"
        ") t");
    ASSERT_EQ(r_mark_3vl.rows.size(), 1u);
    const int64_t t_cnt = r_mark_3vl.rows[0][0].GetInt8();
    const int64_t f_cnt = r_mark_3vl.rows[0][1].GetInt8();
    const int64_t n_cnt = r_mark_3vl.rows[0][2].GetInt8();
    EXPECT_EQ(t_cnt, r_semi.rows[0][0].GetInt8());
    EXPECT_EQ(f_cnt, 0);  // Because dim_b contains NULLs!
    EXPECT_EQ(t_cnt + n_cnt, 3200);

    // 3VL MARK without NULLs in build -> unmatched non-NULL yield FALSE,
    // NULL probe still yields NULL!
    auto r_mark_clean = ExecQuery(sess,
                                  "SELECT "
                                  "  COUNT(*) FILTER (WHERE m = TRUE), "
                                  "  COUNT(*) FILTER (WHERE m = FALSE), "
                                  "  COUNT(*) FILTER (WHERE m IS NULL) "
                                  "FROM ("
                                  "  SELECT p.id, "
                                  "         (p.k_int IN (SELECT b.k_int FROM "
                                  "dim_b b WHERE b.k_int IS NOT NULL)) AS m "
                                  "  FROM fact_p p"
                                  ") t");
    EXPECT_EQ(r_mark_clean.rows[0][0].GetInt8(), t_cnt);
    EXPECT_GT(r_mark_clean.rows[0][1].GetInt8(), 400);
    EXPECT_EQ(r_mark_clean.rows[0][2].GetInt8(), 86);  // Exact NULL probe count

    // SINGLE scalar subquery join (`LEFT`-like NULL padding on miss).
    auto r_single = ExecQuery(
        sess,
        "SELECT COUNT(*), COUNT(lbl) "
        "FROM ("
        "  SELECT p.id, "
        "         (SELECT u.label FROM dim_uniq u WHERE u.k = p.k_int) AS lbl "
        "  FROM fact_p p"
        ") s");
    EXPECT_EQ(r_single.rows[0][0].GetInt8(), 3200);
    EXPECT_GT(r_single.rows[0][1].GetInt8(), 1800);
    EXPECT_LT(r_single.rows[0][1].GetInt8(), 3200);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Test 2: Grace-Hash Spill Under Tight `work_mem = 64KB`, Parallel vs
//         Sequential Parity, Streaming Portals & Zero Memory Leaks
// =============================================================================

TEST(HashJoinSwissTableIntegrationTest,
     GraceHashSpillParityParallelVsSequentialAndStreamingPortal) {
  ScopedDbDir dir("rocksql_p53a_spill_par");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE hj_left ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  tag TEXT,"
         "  payload TEXT"
         ")");
  // Include intentional heavy skew on key=1 (200 duplicate rows) alongside
  // 2200 distributed rows + NULLs to trigger recursive Grace-Hash splitting.
  ExecOk(sess,
         "INSERT INTO hj_left "
         "SELECT g, "
         "  CASE WHEN g <= 200 THEN 1 "
         "       WHEN g % 45 = 0 THEN NULL "
         "       ELSE (g % 600) + 2 END, "
         "  'L_' || (g % 17)::TEXT, "
         "  repeat('X', 96) || '_' || g::TEXT "
         "FROM generate_series(1, 2400) AS g");

  ExecOk(sess,
         "CREATE TABLE hj_right ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  tag TEXT,"
         "  payload TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO hj_right "
         "SELECT g, "
         "  CASE WHEN g <= 25 THEN 1 "
         "       WHEN g % 53 = 0 THEN NULL "
         "       ELSE (g % 700) + 2 END, "
         "  'R_' || (g % 19)::TEXT, "
         "  repeat('Y', 96) || '_' || g::TEXT "
         "FROM generate_series(1, 2600) AS g");
  ExecOk(sess, "ANALYZE hj_left");
  ExecOk(sess, "ANALYZE hj_right");

  const std::string full_join_sql =
      "SELECT COUNT(*), COUNT(l.id), COUNT(r.id), "
      "       COALESCE(SUM(l.id), 0), COALESCE(SUM(r.id), 0) "
      "FROM hj_left l FULL OUTER JOIN hj_right r "
      "  ON l.k = r.k AND l.id % 5 <> r.id % 5";

  const std::string left_join_sql =
      "SELECT l.k, COUNT(*), COUNT(r.id), MIN(l.payload), MAX(r.payload) "
      "FROM hj_left l LEFT JOIN hj_right r ON l.k = r.k "
      "GROUP BY l.k ORDER BY l.k NULLS LAST";

  // 1. In-memory sequential baseline (`work_mem = 64MB`, `DOP = 0`).
  ExecOk(sess, "SET work_mem = '64MB'");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  auto seq_full = ExecQuery(sess, full_join_sql);
  auto seq_left = ExecQuery(sess, left_join_sql);
  ASSERT_EQ(seq_full.rows.size(), 1u);
  EXPECT_GT(seq_full.rows[0][0].GetInt8(), 8000);

  // 2. Parallel in-memory (`work_mem = 64MB`, `DOP = 4`) exact parity.
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  auto par_full = ExecQuery(sess, full_join_sql);
  auto par_left = ExecQuery(sess, left_join_sql);
  EXPECT_EQ(RowsToText(par_full.rows), RowsToText(seq_full.rows));
  EXPECT_EQ(RowsToText(par_left.rows), RowsToText(seq_left.rows));

  // 3. Tight `work_mem = 64KB` Grace-Hash spill (including recursive skew
  //    splitting on key=1 + unmatched build `EMIT_UNMATCHED_BUILD` drain) must
  //    match in-memory baseline bit-for-bit!
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  ExecOk(sess, "SET work_mem = '64KB'");
  auto spill_full = ExecQuery(sess, full_join_sql);
  auto spill_left = ExecQuery(sess, left_join_sql);
  EXPECT_EQ(RowsToText(spill_full.rows), RowsToText(seq_full.rows));
  EXPECT_EQ(RowsToText(spill_left.rows), RowsToText(seq_left.rows));

  // Restore generous `work_mem` and verify streaming portal pagination + early
  // `ClosePortal` leaves zero leaked bytes in `RootMemoryPool`.
  ExecOk(sess, "SET work_mem = '16MB'");
  const std::string portal_sql =
      "SELECT l.id, r.id, l.payload, r.payload "
      "FROM hj_left l LEFT JOIN hj_right r ON l.k = r.k "
      "ORDER BY l.id, r.id NULLS LAST";

  ASSERT_TRUE(sess.Parse("p53a_stmt", portal_sql, {}).ok());
  ASSERT_TRUE(sess.BindText("p53a_portal", "p53a_stmt", {}).ok());

  auto p1 = sess.ExecutePortal("p53a_portal", /*max_rows=*/40);
  ASSERT_TRUE(p1.ok()) << p1.status().message();
  EXPECT_EQ(p1.value().rows.size(), 40u);
  EXPECT_TRUE(p1.value().suspended);

  auto p2 = sess.ExecutePortal("p53a_portal", /*max_rows=*/40);
  ASSERT_TRUE(p2.ok()) << p2.status().message();
  EXPECT_EQ(p2.value().rows.size(), 40u);
  EXPECT_TRUE(p2.value().suspended);

  ASSERT_TRUE(sess.ClosePortal("p53a_portal").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(HashJoinSwissTableIntegrationTest,
     DuplicateHeavySemiAntiBuildDeduplicationAndSpillAvoidance) {
  ScopedDbDir dir("rocksql_semi_anti_dedup");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/0);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Larger outer probe table (4,000 rows) vs duplicate-heavy inner build
  // table (3,000 rows across only 50 distinct keys + NULLs, ~260B payload ->
  // ~820 KiB raw build, which exceeds `256kB` work_mem if duplicates are
  // stored in `TupleDataCollection`).
  ExecOk(sess,
         "CREATE TABLE dedup_outer ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  v INT NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO dedup_outer "
         "SELECT g, CASE WHEN g % 100 = 0 THEN NULL ELSE (g % 120) + 1 END, "
         "       g % 7 "
         "FROM generate_series(1, 4000) AS g");

  ExecOk(sess,
         "CREATE TABLE dedup_inner ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  v INT NOT NULL,"
         "  pad TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO dedup_inner "
         "SELECT g, "
         "  CASE WHEN g % 60 = 0 THEN NULL ELSE (g % 50) + 1 END, "
         "  g % 7, "
         "  repeat('D', 260) || '_' || (g % 3)::TEXT "
         "FROM generate_series(1, 3000) AS g");

  ExecOk(sess, "ANALYZE dedup_outer");
  ExecOk(sess, "ANALYZE dedup_inner");

  const std::string semi_sql =
      "SELECT COUNT(*), COALESCE(SUM(o.id), 0) "
      "FROM dedup_outer o "
      "WHERE EXISTS (SELECT 1 FROM dedup_inner i WHERE i.k = o.k)";

  const std::string anti_sql =
      "SELECT COUNT(*), COALESCE(SUM(o.id), 0) "
      "FROM dedup_outer o "
      "WHERE NOT EXISTS (SELECT 1 FROM dedup_inner i WHERE i.k = o.k)";

  const std::string semi_res_sql =
      "SELECT COUNT(*), COALESCE(SUM(o.id), 0) "
      "FROM dedup_outer o "
      "WHERE EXISTS (SELECT 1 FROM dedup_inner i "
      "              WHERE i.k = o.k AND i.v < o.v AND length(i.pad) > 0)";

  // Non-HashJoin reference baseline (`MergeJoin` / `NestedLoop`).
  ExecOk(sess, "SET enable_hashjoin = false");
  auto ref_semi = ExecQuery(sess, semi_sql);
  auto ref_anti = ExecQuery(sess, anti_sql);
  auto ref_semi_res = ExecQuery(sess, semi_res_sql);

  // In-memory HashJoin baseline under generous `work_mem = '64MB'`.
  ExecOk(sess, "SET enable_hashjoin = true");
  ExecOk(sess, "SET work_mem = '64MB'");
  auto mem_semi_res = ExecQuery(sess, semi_res_sql);

  // HashJoin under tight `work_mem = '256kB'`: pure SEMI/ANTI deduplicate down
  // to 50 distinct build keys and execute strictly in-memory (`spill=` absent),
  // while residual SEMI disables dedup (`spill=` present) and matches `64MB`.
  ExecOk(sess, "SET work_mem = '256kB'");
  auto hj_semi = ExecQuery(sess, semi_sql);
  auto hj_anti = ExecQuery(sess, anti_sql);
  auto hj_semi_res = ExecQuery(sess, semi_res_sql);

  EXPECT_EQ(RowsToText(hj_semi.rows), RowsToText(ref_semi.rows));
  EXPECT_EQ(RowsToText(hj_anti.rows), RowsToText(ref_anti.rows));
  EXPECT_EQ(RowsToText(hj_semi_res.rows), RowsToText(ref_semi_res.rows));
  EXPECT_EQ(RowsToText(hj_semi_res.rows), RowsToText(mem_semi_res.rows));

  auto check_hj_spill = [&](const std::string& sql, const char* label,
                            bool expect_spill) {
    auto exp = ExecQuery(sess, "EXPLAIN ANALYZE " + sql);
    std::string plan;
    for (const auto& row : exp.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        plan += row[0].ToPgText() + "\n";
      }
    }
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << label << "\n"
                                                        << plan;
    if (expect_spill) {
      EXPECT_NE(plan.find("spill="), std::string::npos) << label << "\n"
                                                        << plan;
    } else {
      EXPECT_EQ(plan.find("spill="), std::string::npos) << label << "\n"
                                                        << plan;
    }
  };
  check_hj_spill(semi_sql, "SEMI", /*expect_spill=*/false);
  check_hj_spill(anti_sql, "ANTI", /*expect_spill=*/false);
  check_hj_spill(semi_res_sql, "SEMI_RESIDUAL", /*expect_spill=*/true);

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(HashJoinSwissTableIntegrationTest,
     RightSemiAndRightAntiCboFlipParityRfParallelSpillAndTpchQ4Plan) {
  ScopedDbDir dir("rocksql_right_semi_anti_e2e");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Outer (`small_outer`, 350 rows with duplicate keys, NULL keys, and narrow +
  // wide payload columns) << Inner (`big_inner`, 9,000 rows across 450 distinct
  // keys + NULLs), so CBO flips HashJoin to `RIGHT_SEMI` / `RIGHT_ANTI`.
  ExecOk(sess,
         "CREATE TABLE small_outer ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  v INT NOT NULL,"
         "  pad TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO small_outer "
         "SELECT g, "
         "  CASE WHEN g % 35 = 0 THEN NULL ELSE (g % 180) + 1 END, "
         "  g % 9, "
         "  repeat('O', 240) || '_' || g::TEXT "
         "FROM generate_series(1, 350) AS g");

  ExecOk(sess,
         "CREATE TABLE big_inner ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  v INT NOT NULL,"
         "  pad TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO big_inner "
         "SELECT g, "
         "  CASE WHEN g % 45 = 0 THEN NULL ELSE (g % 120) + 1 END, "
         "  g % 7, "
         "  repeat('I', 48) || '_' || (g % 11)::TEXT "
         "FROM generate_series(1, 9000) AS g");

  ExecOk(sess, "CREATE TABLE empty_outer (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(sess, "CREATE TABLE empty_inner (id INT PRIMARY KEY, k INT, v INT)");

  ExecOk(sess, "ANALYZE small_outer");
  ExecOk(sess, "ANALYZE big_inner");
  ExecOk(sess, "ANALYZE empty_outer");
  ExecOk(sess, "ANALYZE empty_inner");

  const std::vector<std::string> flipped_queries = {
      // 1. Correlated EXISTS (`RIGHT_SEMI`), preserving outer multiplicity &
      //    dropping NULL outer keys.
      "SELECT o.id, o.k, length(o.pad) FROM small_outer o "
      "WHERE EXISTS (SELECT 1 FROM big_inner i WHERE i.k = o.k) "
      "ORDER BY o.id",

      // 2. Uncorrelated IN (`RIGHT_SEMI`).
      "SELECT o.id, o.k FROM small_outer o "
      "WHERE o.k IN (SELECT i.k FROM big_inner i) "
      "ORDER BY o.id",

      // 3. Correlated NOT EXISTS (`RIGHT_ANTI`), preserving outer multiplicity
      //    and NULL outer keys.
      "SELECT o.id, o.k, length(o.pad) FROM small_outer o "
      "WHERE NOT EXISTS (SELECT 1 FROM big_inner i WHERE i.k = o.k) "
      "ORDER BY o.id",

      // 4. Residual non-equi predicates (`RIGHT_SEMI` & `RIGHT_ANTI`).
      "SELECT o.id, o.k FROM small_outer o "
      "WHERE EXISTS (SELECT 1 FROM big_inner i "
      "              WHERE i.k = o.k AND o.v < i.v) "
      "ORDER BY o.id",

      "SELECT o.id, o.k FROM small_outer o "
      "WHERE NOT EXISTS (SELECT 1 FROM big_inner i "
      "                  WHERE i.k = o.k AND o.v > i.v) "
      "ORDER BY o.id",

      // 5. Empty outer / empty inner boundary cases.
      "SELECT COUNT(*) FROM empty_outer e "
      "WHERE EXISTS (SELECT 1 FROM big_inner i WHERE i.k = e.k)",

      "SELECT COUNT(*) FROM small_outer o "
      "WHERE EXISTS (SELECT 1 FROM empty_inner i WHERE i.k = o.k)",

      "SELECT COUNT(*) FROM small_outer o "
      "WHERE NOT EXISTS (SELECT 1 FROM empty_inner i WHERE i.k = o.k)",
  };

  auto explain_text = [&](const std::string& sql, bool analyze = false) {
    auto exp =
        ExecQuery(sess, (analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ") + sql);
    std::string plan;
    for (const auto& row : exp.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        plan += row[0].ToPgText() + "\n";
      }
    }
    return plan;
  };

  // Verify plans pick `RIGHT_SEMI` / `RIGHT_ANTI` with RF pushed to `big_inner`.
  {
    const std::string p_semi = explain_text(flipped_queries[0]);
    EXPECT_NE(p_semi.find("HashJoin [RIGHT_SEMI]"), std::string::npos)
        << p_semi;
    EXPECT_NE(p_semi.find("build_first=true"), std::string::npos) << p_semi;
    EXPECT_NE(p_semi.find("rf_build=[rf#"), std::string::npos) << p_semi;
    EXPECT_NE(p_semi.find("rf=[rf#"), std::string::npos) << p_semi;

    const std::string p_anti = explain_text(flipped_queries[2]);
    EXPECT_NE(p_anti.find("HashJoin [RIGHT_ANTI]"), std::string::npos)
        << p_anti;
    EXPECT_NE(p_anti.find("build_first=true"), std::string::npos) << p_anti;
    EXPECT_NE(p_anti.find("rf_build=[rf#"), std::string::npos) << p_anti;
    EXPECT_NE(p_anti.find("rf=[rf#"), std::string::npos) << p_anti;

    const std::string p_res = explain_text(flipped_queries[3]);
    EXPECT_NE(p_res.find("HashJoin [RIGHT_SEMI]"), std::string::npos) << p_res;
    EXPECT_EQ(p_res.find("?col"), std::string::npos) << p_res;
  }

  // Reference baseline with `enable_hashjoin = false` vs:
  //   (a) Sequential in-memory HashJoin (`DOP = 0`, `64MB`)
  //   (b) Parallel in-memory HashJoin (`DOP = 4`, `64MB`)
  //   (c) Sequential forced Grace-Hash spill (`DOP = 0`, `work_mem = 64kB`)
  //   (d) Parallel forced Grace-Hash spill (`DOP = 4`, `work_mem = 64kB`)
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  ExecOk(sess, "SET work_mem = '64MB'");
  ExecOk(sess, "SET enable_hashjoin = false");
  std::vector<std::vector<std::string>> baselines;
  baselines.reserve(flipped_queries.size());
  for (const std::string& q : flipped_queries) {
    baselines.push_back(RowsToText(ExecQuery(sess, q).rows));
  }

  struct RunMode {
    const char* name;
    int dop;
    const char* work_mem;
    bool expect_spill;
  };
  const std::vector<RunMode> modes = {
      {"seq_mem", 0, "64MB", false},
      {"par_mem", 4, "64MB", false},
      {"seq_spill", 0, "64kB", true},
      {"par_spill", 4, "64kB", true},
  };

  ExecOk(sess, "SET enable_hashjoin = true");
  for (const RunMode& m : modes) {
    SCOPED_TRACE(m.name);
    ExecOk(sess,
           "SET max_parallel_workers_per_gather = " + std::to_string(m.dop));
    ExecOk(sess, std::string("SET work_mem = '") + m.work_mem + "'");
    for (size_t qi = 0; qi < flipped_queries.size(); ++qi) {
      EXPECT_EQ(RowsToText(ExecQuery(sess, flipped_queries[qi]).rows),
                baselines[qi])
          << "query=" << qi;
    }
    if (m.expect_spill) {
      const std::string sp_semi =
          explain_text(flipped_queries[0], /*analyze=*/true);
      const std::string sp_anti =
          explain_text(flipped_queries[2], /*analyze=*/true);
      EXPECT_NE(sp_semi.find("spill="), std::string::npos) << sp_semi;
      EXPECT_NE(sp_anti.find("spill="), std::string::npos) << sp_anti;
    }
  }

  // Synthetic TPC-H Q4 with columnar replicas: verifies `HashJoin [RIGHT_SEMI]`
  // building `orders` (`o_orderdate` selective window), RF pushed to `lineitem`,
  // zero spill at default `work_mem`, and Row vs Columnar vs `enable_hashjoin=false`
  // exact parity!
  ExecOk(sess, "RESET work_mem");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  ExecOk(sess,
         "CREATE TABLE q4_orders ("
         "  o_orderkey BIGINT PRIMARY KEY,"
         "  o_orderdate DATE NOT NULL,"
         "  o_orderpriority TEXT NOT NULL"
         ") WITH (columnar_mode = 'replica')");
  ExecOk(sess,
         "CREATE TABLE q4_lineitem ("
         "  l_orderkey BIGINT NOT NULL,"
         "  l_linenumber INT NOT NULL,"
         "  l_commitdate DATE NOT NULL,"
         "  l_receiptdate DATE NOT NULL,"
         "  PRIMARY KEY (l_orderkey, l_linenumber)"
         ") WITH (columnar_mode = 'replica')");
  ExecOk(sess,
         "INSERT INTO q4_orders "
         "SELECT CAST(g AS BIGINT), "
         "       DATE '1993-01-01' + CAST(g % 365 AS INT), "
         "       CASE (g % 5) "
         "         WHEN 0 THEN '1-URGENT' "
         "         WHEN 1 THEN '2-HIGH' "
         "         WHEN 2 THEN '3-MEDIUM' "
         "         WHEN 3 THEN '4-NOT SPECIFIED' "
         "         ELSE '5-LOW' "
         "       END "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(sess,
         "INSERT INTO q4_lineitem "
         "SELECT CAST(o_key AS BIGINT), CAST(ln AS INT), "
         "       DATE '1993-01-01' + CAST((o_key + ln) % 365 AS INT), "
         "       DATE '1993-01-01' + CAST((o_key + ln) % 365 AS INT) + "
         "         CASE WHEN (o_key + ln) % 3 = 0 THEN 5 ELSE -1 END "
         "FROM (SELECT g AS o_key FROM generate_series(1, 2000) AS g) o "
         "CROSS JOIN (SELECT ln FROM generate_series(1, 6) AS ln) l");
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(sess, "ANALYZE q4_orders");
  ExecOk(sess, "ANALYZE q4_lineitem");

  const std::string q4_sql =
      "SELECT o.o_orderpriority, COUNT(*) AS order_count "
      "FROM q4_orders o "
      "WHERE o.o_orderdate >= DATE '1993-07-01' "
      "  AND o.o_orderdate < DATE '1993-10-01' "
      "  AND EXISTS ("
      "    SELECT 1 FROM q4_lineitem l "
      "    WHERE l.l_orderkey = o.o_orderkey "
      "      AND l.l_commitdate < l.l_receiptdate"
      "  ) "
      "GROUP BY o.o_orderpriority "
      "ORDER BY o.o_orderpriority ASC";

  ExecOk(sess, "SET enable_columnar_scan = on");
  const std::string q4_col_plan = explain_text(q4_sql, /*analyze=*/true);
  EXPECT_NE(q4_col_plan.find("HashJoin [RIGHT_SEMI]"), std::string::npos)
      << q4_col_plan;
  EXPECT_NE(q4_col_plan.find("rf_build=[rf#"), std::string::npos)
      << q4_col_plan;
  EXPECT_NE(q4_col_plan.find("rf=[rf#"), std::string::npos) << q4_col_plan;
  EXPECT_EQ(q4_col_plan.find("spill="), std::string::npos) << q4_col_plan;
  auto q4_col_res = ExecQuery(sess, q4_sql);

  ExecOk(sess, "SET enable_columnar_scan = off");
  auto q4_row_res = ExecQuery(sess, q4_sql);

  ExecOk(sess, "SET enable_hashjoin = false");
  auto q4_nl_res = ExecQuery(sess, q4_sql);

  EXPECT_EQ(RowsToText(q4_col_res.rows), RowsToText(q4_row_res.rows));
  EXPECT_EQ(RowsToText(q4_col_res.rows), RowsToText(q4_nl_res.rows));

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
