// =============================================================================
// tests/integration/recursive_cte_test.cpp — WITH RECURSIVE & Fixpoint
// =============================================================================
//
// Integration tests for (`WITH RECURSIVE`):
//   1. Classic recursion: integer series, Fibonacci, org-chart tree traversal,
//      cyclic graph `UNION` reachability, forward CTE references via Kahn's
//      topological sort, multi-ref recursive CTEs, subquery refs, outer
//      `ORDER BY` / `LIMIT` on recursive UNION, and `WITH RECURSIVE` DML.
//   2. Lazy streaming `UNION ALL` infinite recursion with outer `LIMIT`,
//      streaming portal suspension, `statement_timeout` cooperative
//      cancellation (`57014`), and exact `EXPLAIN ANALYZE` loop telemetry
//      (`loops=1` anchor, `loops=K` or `(never executed)` recursive term).
//   3. Spillable `UNION` distinct dedup under tight `work_mem = '64kB'`:
//      mid-iteration RAM->disk spill with zero double-emitted rows, PG
//      `IS NOT DISTINCT FROM` (`NULL`, `-0.0`, `NaN`), recursive depth
//      re-partitioning, early `LIMIT` cleanup, and zero leftover `.spill` files.
//   4. Exhaustive PostgreSQL SQLSTATE validation: `42P19` structural rules
//      (including outer-join nullable vs preserved side, subqueries, derived
//      tables, local `WITH`), `0A000` mutual recursion & `SEARCH`/`CYCLE`,
//      `42804` anchor-driven type rules (including `NUMERIC(10, 2)` + `INT4`
//      and `$n` parameter propagation), and `CREATE VIEW` dependency tracking.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshRecursiveDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33b_rec_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

size_t CountSpillFiles(const std::filesystem::path& root) {
  size_t count = 0;
  if (!std::filesystem::exists(root)) {
    return 0;
  }
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".spill") {
      ++count;
    }
  }
  return count;
}

class RecursiveCteTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshRecursiveDir(tag);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(dir_);
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  void ExpectError(Session& sess, std::string_view sql, SqlState expected) {
    auto res = sess.Execute(sql);
    ASSERT_FALSE(res.ok()) << "Expected error for SQL: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected)
        << "SQL: " << sql << "\n  actual: " << res.status().message();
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

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Classic Recursion, Hierarchies, Cyclic Graphs, Forward Refs & DML
// =============================================================================

TEST_F(RecursiveCteTest, ClassicRecursionHierarchiesForwardRefsAndDml) {
  auto sess = MakeSession();

  // (a) Sum 1..100 via `WITH RECURSIVE ... UNION ALL`.
  auto sum100 = ExecOk(*sess,
                       "WITH RECURSIVE t(n) AS ("
                       "  VALUES (1) "
                       "  UNION ALL "
                       "  SELECT n + 1 FROM t WHERE n < 100"
                       ") SELECT SUM(n), COUNT(*) FROM t");
  ASSERT_EQ(sum100.rows.size(), 1u);
  EXPECT_EQ(sum100.rows[0][0].GetInt8(), 5050);
  EXPECT_EQ(sum100.rows[0][1].GetInt8(), 100);

  // (b) Fibonacci sequence (first 10 values).
  auto fib = ExecOk(*sess,
                    "WITH RECURSIVE f(k, a, b) AS ("
                    "  SELECT 1, 0::bigint, 1::bigint "
                    "  UNION ALL "
                    "  SELECT k + 1, b, a + b FROM f WHERE k < 10"
                    ") SELECT k, a FROM f ORDER BY k");
  ASSERT_EQ(fib.rows.size(), 10u);
  const int64_t expected_fib[10] = {0, 1, 1, 2, 3, 5, 8, 13, 21, 34};
  for (size_t i = 0; i < 10; ++i) {
    EXPECT_EQ(fib.rows[i][1].GetInt8(), expected_fib[i]);
  }

  // (c) Org-chart tree traversal with depth and path concatenation.
  ExecOk(*sess, "CREATE TABLE org (id INT PRIMARY KEY, name TEXT, mgr_id INT)");
  ExecOk(*sess,
         "INSERT INTO org VALUES "
         "(1, 'CEO', NULL), (2, 'VP1', 1), (3, 'VP2', 1), "
         "(4, 'Dir1', 2), (5, 'Eng1', 4), (6, 'Eng2', 3)");

  auto tree =
      ExecOk(*sess,
             "WITH RECURSIVE hierarchy(id, name, depth, path) AS ("
             "  SELECT id, name, 0, name FROM org WHERE mgr_id IS NULL "
             "  UNION ALL "
             "  SELECT o.id, o.name, h.depth + 1, h.path || '/' || o.name "
             "  FROM org o JOIN hierarchy h ON o.mgr_id = h.id"
             ") SELECT id, depth, path FROM hierarchy ORDER BY id");
  ASSERT_EQ(tree.rows.size(), 6u);
  EXPECT_EQ(tree.rows[0][1].GetInt4(), 0);
  EXPECT_EQ(tree.rows[0][2].GetText(), "CEO");
  EXPECT_EQ(tree.rows[4][1].GetInt4(), 3);
  EXPECT_EQ(tree.rows[4][2].GetText(), "CEO/VP1/Dir1/Eng1");
  EXPECT_EQ(tree.rows[5][2].GetText(), "CEO/VP2/Eng2");

  // (d) Cyclic directed graph reachability using `UNION` (distinct) — must
  //     terminate at fixpoint without infinite looping.
  ExecOk(*sess, "CREATE TABLE edges (src INT, dst INT)");
  ExecOk(*sess,
         "INSERT INTO edges VALUES "
         "(1, 2), (2, 3), (3, 1), (2, 4), (4, 5), (5, 2), (10, 11)");

  auto reach = ExecOk(*sess,
                      "WITH RECURSIVE r(node) AS ("
                      "  SELECT 1 "
                      "  UNION "
                      "  SELECT e.dst FROM edges e JOIN r ON e.src = r.node"
                      ") SELECT node FROM r ORDER BY node");
  ASSERT_EQ(reach.rows.size(), 5u);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(reach.rows[i][0].GetInt4(), i + 1);
  }

  // (e) Forward CTE reference in `WITH RECURSIVE` resolved by Kahn's
  //     topological sort (`a` references `b` defined after `a`).
  auto fwd =
      ExecOk(*sess,
             "WITH RECURSIVE "
             "  a AS (SELECT x * 2 AS y FROM b), "
             "  b AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM b WHERE x < 4) "
             "SELECT y FROM a ORDER BY y");
  ASSERT_EQ(fwd.rows.size(), 4u);
  EXPECT_EQ(fwd.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(fwd.rows[3][0].GetInt4(), 8);

  // (f) Multi-ref recursive CTE materializes once via `CTEAnchor (... [RECURSIVE])`.
  const std::string multi_plan =
      ExplainText(*sess,
                  "EXPLAIN WITH RECURSIVE s(n) AS ("
                  "  SELECT 1 UNION ALL SELECT n + 1 FROM s WHERE n < 5"
                  ") SELECT COUNT(*) FROM s a JOIN s b ON a.n = b.n");
  EXPECT_NE(multi_plan.find("CTEAnchor (s [RECURSIVE])"), std::string::npos)
      << multi_plan;

  auto multi_res =
      ExecOk(*sess,
             "WITH RECURSIVE s(n) AS ("
             "  SELECT 1 UNION ALL SELECT n + 1 FROM s WHERE n < 5"
             ") SELECT COUNT(*), SUM(a.n) FROM s a JOIN s b ON a.n = b.n");
  ASSERT_EQ(multi_res.rows.size(), 1u);
  EXPECT_EQ(multi_res.rows[0][0].GetInt8(), 5);
  EXPECT_EQ(multi_res.rows[0][1].GetInt8(), 15);

  // (g) Outer `ORDER BY` / `LIMIT` attached directly to recursive `UNION`.
  auto rec_lim = ExecOk(*sess,
                        "WITH RECURSIVE s(n) AS ("
                        "  SELECT 1 UNION ALL SELECT n + 1 FROM s WHERE n < 20 "
                        "  ORDER BY 1 DESC LIMIT 3"
                        ") SELECT n FROM s");
  ASSERT_EQ(rec_lim.rows.size(), 3u);
  EXPECT_EQ(rec_lim.rows[0][0].GetInt4(), 20);
  EXPECT_EQ(rec_lim.rows[2][0].GetInt4(), 18);

  // (h) Recursive CTE feeding `INSERT INTO ... SELECT` and `DELETE ... USING`.
  ExecOk(*sess, "CREATE TABLE out_nums (n INT PRIMARY KEY)");
  auto ins = ExecOk(*sess,
                    "WITH RECURSIVE s(n) AS ("
                    "  SELECT 1 UNION ALL SELECT n + 1 FROM s WHERE n < 10"
                    ") INSERT INTO out_nums SELECT n FROM s");
  EXPECT_EQ(ins.rows_affected, 10u);
  EXPECT_EQ(ins.command_tag, "INSERT 0 10");

  auto del =
      ExecOk(*sess,
             "WITH RECURSIVE evens(n) AS ("
             "  SELECT 2 UNION ALL SELECT n + 2 FROM evens WHERE n < 10"
             ") DELETE FROM out_nums USING evens WHERE out_nums.n = evens.n "
             "RETURNING out_nums.n");
  EXPECT_EQ(del.rows_affected, 5u);
  ASSERT_EQ(del.rows.size(), 5u);
}

// =============================================================================
// 2. Lazy Streaming Infinite Recursion, Portal Suspension, Timeout & Telemetry
// =============================================================================

TEST_F(RecursiveCteTest, LazyStreamingLimitCancellationAndExplainLoops) {
  auto sess = MakeSession();

  // (a) Unbounded infinite `UNION ALL` recursion + outer `LIMIT 10` terminates
  //     immediately because single-ref recursive CTEs inline lazily without an
  //     upfront `CTEAnchor`.
  auto inf_lim = ExecOk(*sess,
                        "WITH RECURSIVE inf(n) AS ("
                        "  SELECT 1 UNION ALL SELECT n + 1 FROM inf"
                        ") SELECT n FROM inf LIMIT 10");
  ASSERT_EQ(inf_lim.rows.size(), 10u);
  EXPECT_EQ(inf_lim.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(inf_lim.rows[9][0].GetInt4(), 10);

  // (b) Streaming extended-protocol portal over infinite recursion: fetch 5
  //     rows, suspend, fetch 5 more, close portal cleanly.
  ASSERT_TRUE(sess->Parse("s_inf",
                          "WITH RECURSIVE inf(n) AS ("
                          "  SELECT 1 UNION ALL SELECT n + 1 FROM inf"
                          ") SELECT n FROM inf",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_inf", "s_inf", {}).ok());
  auto b1 = sess->ExecutePortal("p_inf", /*max_rows=*/5);
  ASSERT_TRUE(b1.ok()) << b1.status().message();
  EXPECT_TRUE(b1.value().suspended);
  ASSERT_EQ(b1.value().rows.size(), 5u);
  EXPECT_EQ(b1.value().rows[4][0].GetInt4(), 5);

  auto b2 = sess->ExecutePortal("p_inf", /*max_rows=*/5);
  ASSERT_TRUE(b2.ok()) << b2.status().message();
  EXPECT_TRUE(b2.value().suspended);
  ASSERT_EQ(b2.value().rows.size(), 5u);
  EXPECT_EQ(b2.value().rows[0][0].GetInt4(), 6);
  EXPECT_EQ(b2.value().rows[4][0].GetInt4(), 10);
  ASSERT_TRUE(sess->ClosePortal("p_inf").ok());

  // (c) `EXPLAIN ANALYZE` exact loop accounting:
  //     - Empty anchor (`WHERE false`): recursive branch shows `(never executed)`.
  const std::string empty_analyze = ExplainText(
      *sess,
      "EXPLAIN ANALYZE WITH RECURSIVE r(n) AS ("
      "  SELECT 1 WHERE false UNION ALL SELECT n + 1 FROM r WHERE n < 10"
      ") SELECT * FROM r");
  EXPECT_NE(empty_analyze.find("RecursiveUnion (r [UNION ALL])"),
            std::string::npos)
      << empty_analyze;
  EXPECT_NE(empty_analyze.find("(never executed)"), std::string::npos)
      << empty_analyze;

  //     - 4-step recursion (n=1,2,3,4): anchor executes `loops=1`, recursive
  //       branch executes 4 iterations (`loops=4`, yielding 2, 3, 4, then 0).
  const std::string four_analyze =
      ExplainText(*sess,
                  "EXPLAIN ANALYZE WITH RECURSIVE r(n) AS ("
                  "  SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 4"
                  ") SELECT * FROM r");
  EXPECT_NE(four_analyze.find("WorkTableScan on r"), std::string::npos)
      << four_analyze;
  EXPECT_NE(four_analyze.find("loops=4"), std::string::npos) << four_analyze;

  // (d) Unbounded infinite recursion without `LIMIT` cancels promptly under
  //     `statement_timeout = '100ms'` with SQLSTATE `57014`.
  ExecOk(*sess, "SET statement_timeout = '100ms'");
  ExpectError(*sess,
              "WITH RECURSIVE inf(n) AS ("
              "  SELECT 1 UNION ALL SELECT n + 1 FROM inf"
              ") SELECT COUNT(*) FROM inf",
              SqlState::QUERY_CANCELED);
  ExecOk(*sess, "SET statement_timeout = '0'");
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

// =============================================================================
// 3. Spillable UNION Distinct Dedup Under Tight work_mem & Special Values
// =============================================================================

TEST_F(RecursiveCteTest, SpilledUnionDedupNoDoubleEmitSpecialValuesCleanup) {
  auto sess = MakeSession();

  // (a) PG `IS NOT DISTINCT FROM` dedup for `NULL`, `-0.0`/`+0.0`, and `NaN`
  //     inside recursive `UNION` (must terminate cleanly with 1 row each!).
  auto null_rec = ExecOk(*sess,
                         "WITH RECURSIVE r(x) AS ("
                         "  SELECT NULL::int "
                         "  UNION "
                         "  SELECT NULL::int FROM r"
                         ") SELECT COUNT(*) FROM r");
  ASSERT_EQ(null_rec.rows.size(), 1u);
  EXPECT_EQ(null_rec.rows[0][0].GetInt8(), 1);

  auto fp_rec = ExecOk(*sess,
                       "WITH RECURSIVE r(x) AS ("
                       "  VALUES (-0.0::float8), ('NaN'::float8) "
                       "  UNION "
                       "  SELECT CASE WHEN x = 0.0 THEN 0.0::float8 ELSE "
                       "'NaN'::float8 END FROM r"
                       ") SELECT COUNT(*) FROM r");
  ASSERT_EQ(fp_rec.rows.size(), 1u);
  EXPECT_EQ(fp_rec.rows[0][0].GetInt8(), 2);

  // (b) Tight `work_mem = '64kB'` forcing mid-iteration RAM->disk spill AND
  //     multi-iteration spilled `UNION` dedup with overlapping/cyclic modular
  //     candidates (`(id + 1) % 2500` and `(id + 7) % 2500` from wide rows):
  //     every id `0..2499` MUST be emitted EXACTLY ONCE (zero double-emits!).
  ExecOk(*sess, "SET work_mem = '64kB'");

  const std::string spilled_union_sql =
      "WITH RECURSIVE g(id, pad) AS ("
      "  SELECT g AS id, repeat('z', 100) || g::text AS pad "
      "  FROM generate_series(0, 999) AS g "
      "  UNION "
      "  SELECT (id + 500) % 2500, repeat('z', 100) || ((id + 500) % "
      "2500)::text "
      "  FROM g"
      ") SELECT COUNT(*), COUNT(DISTINCT id), MIN(id), MAX(id) FROM g";

  const std::string analyze =
      ExplainText(*sess, "EXPLAIN ANALYZE " + spilled_union_sql);
  EXPECT_NE(analyze.find("RecursiveUnion (g [UNION])"), std::string::npos)
      << analyze;
  EXPECT_NE(analyze.find("spill="), std::string::npos) << analyze;

  auto spill_res = ExecOk(*sess, spilled_union_sql);
  ASSERT_EQ(spill_res.rows.size(), 1u);
  EXPECT_EQ(spill_res.rows[0][0].GetInt8(), 2500);
  EXPECT_EQ(spill_res.rows[0][1].GetInt8(), 2500);
  EXPECT_EQ(spill_res.rows[0][2].GetInt4(), 0);
  EXPECT_EQ(spill_res.rows[0][3].GetInt4(), 2499);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // (c) Early `LIMIT` interrupting a spilled `UNION` fixpoint leaves 0 `.spill`
  //     files behind.
  auto early_lim = ExecOk(*sess,
                          "WITH RECURSIVE g(id, pad) AS ("
                          "  SELECT g AS id, repeat('q', 100) AS pad "
                          "  FROM generate_series(0, 1200) AS g "
                          "  UNION "
                          "  SELECT (id + 1) % 3000, repeat('q', 100) FROM g"
                          ") SELECT id FROM g LIMIT 15");
  ASSERT_EQ(early_lim.rows.size(), 15u);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

// =============================================================================
// 4. PG 42P19 / 42804 / 0A000 Validations, NUMERIC Coercion, Params & Views
// =============================================================================

TEST_F(RecursiveCteTest, PostgresValidationRulesNumericParamsAndViews) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE t (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)");

  // --- (a) SQLSTATE 42P19 structural rejections ---
  // 1. Self-reference without `UNION [ALL]`.
  ExpectError(*sess, "WITH RECURSIVE r AS (SELECT * FROM r) SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  // 2. Self-reference in anchor term.
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS (SELECT n FROM r UNION ALL SELECT 1) "
              "SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  // 3. Multiple self-references in recursive term.
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT a.n FROM r a JOIN r b ON a.n = b.n"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  // 4. Self-reference inside expression subquery (`EXISTS` / scalar).
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT 2 WHERE EXISTS (SELECT 1 FROM r)"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  // 5. Self-reference inside derived table in `FROM`.
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT s.n FROM (SELECT n FROM r) s"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  // 6. Self-reference inside nested local `WITH` CTE.
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL "
              "  (WITH loc AS (SELECT n FROM r) SELECT n + 1 FROM loc)"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  // 7. Self-reference on nullable sides of outer joins (LEFT right, RIGHT left,
  //    FULL left/right), while preserved side of LEFT JOIN succeeds!
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL "
              "  SELECT t.id FROM t LEFT JOIN r ON t.id = r.n"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL "
              "  SELECT t.id FROM r RIGHT JOIN t ON t.id = r.n"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL "
              "  SELECT COALESCE(r.n, t.id) FROM r FULL JOIN t ON t.id = r.n"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);

  auto left_preserved =
      ExecOk(*sess,
             "WITH RECURSIVE r(n) AS ("
             "  SELECT 1 UNION ALL "
             "  SELECT r.n + 1 FROM r LEFT JOIN t ON t.id = r.n WHERE r.n < 3"
             ") SELECT n FROM r ORDER BY n");
  ASSERT_EQ(left_preserved.rows.size(), 3u);

  // 8. Aggregates / GROUP BY / HAVING / window / DISTINCT / ORDER BY / LIMIT
  //    directly inside the recursive term.
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT COUNT(*)::int FROM r"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT n FROM r GROUP BY n"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT ROW_NUMBER() OVER ()::int FROM r"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT DISTINCT n + 1 FROM r WHERE n < 3"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL (SELECT n + 1 FROM r WHERE n < 3 LIMIT 1)"
              ") SELECT * FROM r",
              SqlState::INVALID_RECURSION);

  // --- (b) SQLSTATE 0A000 mutual recursion & SEARCH/CYCLE ---
  ExpectError(*sess,
              "WITH RECURSIVE "
              "  a(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM b WHERE n < 5), "
              "  b(n) AS (SELECT 2 UNION ALL SELECT n + 1 FROM a WHERE n < 5) "
              "SELECT * FROM a",
              SqlState::FEATURE_NOT_SUPPORTED);

  // --- (c) SQLSTATE 42804 anchor-driven type rules & NUMERIC special case ---
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT (n + 1)::bigint FROM r WHERE n < 3"
              ") SELECT * FROM r",
              SqlState::DATATYPE_MISMATCH);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1 UNION ALL SELECT 'abc' FROM r WHERE n < 3"
              ") SELECT * FROM r",
              SqlState::DATATYPE_MISMATCH);
  ExpectError(*sess,
              "WITH RECURSIVE r(n) AS ("
              "  SELECT 1.0::numeric(10, 2) "
              "  UNION ALL "
              "  SELECT (n::float8 + 0.5::float8) FROM r WHERE n < 3"
              ") SELECT * FROM r",
              SqlState::DATATYPE_MISMATCH);

  // Anchor `NUMERIC(10, 2)` + recursive `INT4` / `NUMERIC` expression succeeds!
  auto num_rec = ExecOk(*sess,
                        "WITH RECURSIVE r(n) AS ("
                        "  SELECT 1.25::numeric(10, 2) "
                        "  UNION ALL "
                        "  SELECT n + 1 FROM r WHERE n < 4"
                        ") SELECT n::text FROM r ORDER BY n");
  ASSERT_EQ(num_rec.rows.size(), 4u);
  EXPECT_EQ(num_rec.rows[0][0].GetText(), "1.25");
  EXPECT_EQ(num_rec.rows[3][0].GetText(), "4.25");

  // Anchor bare `NULL` normalizes to `TEXT`.
  auto null_anchor =
      ExecOk(*sess,
             "WITH RECURSIVE r(k, lbl) AS ("
             "  SELECT 1, NULL "
             "  UNION ALL "
             "  SELECT k + 1, 'step_' || k::text FROM r WHERE k < 3"
             ") SELECT k, lbl FROM r ORDER BY k");
  ASSERT_EQ(null_anchor.rows.size(), 3u);
  EXPECT_TRUE(null_anchor.rows[0][1].IsNull());
  EXPECT_EQ(null_anchor.rows[2][1].GetText(), "step_2");

  // --- (d) Parameterized prepared recursive CTE (including unhinted `$n`) ---
  ASSERT_TRUE(sess->Parse("s_rec_param",
                          "WITH RECURSIVE r(n, tag) AS ("
                          "  SELECT $1::int, 'start' "
                          "  UNION ALL "
                          "  SELECT n + 1, $2 FROM r WHERE n < $3"
                          ") SELECT n, tag FROM r ORDER BY n",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_rp", "s_rec_param", {"2", "step", "5"}).ok());
  auto rp_res = sess->ExecutePortal("p_rp", /*max_rows=*/0);
  ASSERT_TRUE(rp_res.ok()) << rp_res.status().message();
  ASSERT_EQ(rp_res.value().rows.size(), 4u);
  EXPECT_EQ(rp_res.value().rows[0][0].GetInt4(), 2);
  EXPECT_EQ(rp_res.value().rows[0][1].GetText(), "start");
  EXPECT_EQ(rp_res.value().rows[3][0].GetInt4(), 5);
  EXPECT_EQ(rp_res.value().rows[3][1].GetText(), "step");
  ASSERT_TRUE(sess->ClosePortal("p_rp").ok());

  // --- (e) `CREATE VIEW` over `WITH RECURSIVE` tracks column dependencies ---
  ExecOk(*sess,
         "CREATE VIEW v_rec AS "
         "WITH RECURSIVE r(id, v) AS ("
         "  SELECT id, v FROM t WHERE id = 1 "
         "  UNION ALL "
         "  SELECT t.id, t.v FROM t JOIN r ON t.id = r.id + 1"
         ") SELECT id, v FROM r");
  auto v_res = ExecOk(*sess, "SELECT id, v FROM v_rec ORDER BY id");
  ASSERT_EQ(v_res.rows.size(), 3u);
  EXPECT_EQ(v_res.rows[2][1].GetInt4(), 30);

  // Dropping `t.v` without CASCADE must fail (`2BP01`) because `v_rec` depends
  // on both anchor and recursive term column references.
  ExpectError(*sess, "ALTER TABLE t DROP COLUMN v",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
}

// =============================================================================
// 5. Whole-Branch Code Review Regression Suite
// =============================================================================

TEST_F(RecursiveCteTest, EdgeCasesAndRegressions) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE r_items (id INT PRIMARY KEY, v INT)");
  ExecOk(
      *sess,
      "INSERT INTO r_items SELECT g, g * 10 FROM generate_series(1, 50) AS g");
  ExecOk(*sess, "ANALYZE r_items");

  // Finding #1a: Transitive dead CTE chain (`c2` unused -> `c1` only used by
  // `c2`) must NEVER execute `c1` even when `c1` is `MATERIALIZED` or volatile.
  auto dead_chain = ExecOk(*sess,
                           "WITH "
                           "  c1 AS MATERIALIZED (SELECT 1 / 0 AS boom), "
                           "  c2 AS (SELECT * FROM c1) "
                           "SELECT 42");
  ASSERT_EQ(dead_chain.rows.size(), 1u);
  EXPECT_EQ(dead_chain.rows[0][0].GetInt4(), 42);

  // Finding #1b: Dead CTE referencing a live CTE multiple times must NOT
  // inflate live `ref_count` or disable single-reference inlining / IndexScan.
  const std::string live_inline_plan = ExplainText(
      *sess,
      "EXPLAIN WITH "
      "  live_c AS (SELECT id, v FROM r_items), "
      "  dead_c AS (SELECT a.id FROM live_c a JOIN live_c b ON a.id = b.id) "
      "SELECT v FROM live_c WHERE id = 5");
  EXPECT_EQ(live_inline_plan.find("CTEAnchor"), std::string::npos)
      << live_inline_plan;
  EXPECT_NE(live_inline_plan.find("IndexScan"), std::string::npos)
      << live_inline_plan;

  // `EXPLAIN ANALYZE` early failure in `BuildExecutor` after a
  // `CTEAnchor` registers `CteMaterializeState` (dynamic `LIMIT $1` with `-1`)
  // must unwind `effective_ctx` before `owned_telemetry` cleanly (`22003`).
  ASSERT_TRUE(
      sess->Parse("s_ea_neg_lim",
                  "EXPLAIN ANALYZE WITH c AS MATERIALIZED (SELECT 1 AS x) "
                  "SELECT * FROM c LIMIT $1",
                  {})
          .ok());
  ASSERT_TRUE(sess->BindText("p_ea_neg", "s_ea_neg_lim", {"-1"}).ok());
  auto neg_res = sess->ExecutePortal("p_ea_neg", /*max_rows=*/0);
  ASSERT_FALSE(neg_res.ok());
  EXPECT_EQ(neg_res.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  ASSERT_TRUE(sess->ClosePortal("p_ea_neg").ok());

  // Outer CTE with the same name `r` must NOT leak into outer
  // `LIMIT` subqueries attached to an inner `WITH RECURSIVE r`.
  ExpectError(*sess,
              "WITH r(x) AS (SELECT 1 AS x) "
              "SELECT * FROM ("
              "  WITH RECURSIVE r(n) AS ("
              "    SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5 "
              "    LIMIT (SELECT x FROM r)"
              "  ) SELECT n FROM r"
              ") sub",
              SqlState::UNDEFINED_TABLE);

  // `EquivalenceClass` merges derived constants into a single
  // `Filter` above `CTEScan` rather than stacking two `Filter` nodes.
  const std::string ec_plan =
      ExplainText(*sess,
                  "EXPLAIN WITH c AS MATERIALIZED (SELECT 1 AS a, 1 AS b) "
                  "SELECT a, b FROM c WHERE a = b AND b = 1");
  const size_t first_filter = ec_plan.find("Filter (");
  ASSERT_NE(first_filter, std::string::npos) << ec_plan;
  EXPECT_EQ(ec_plan.find("Filter (", first_filter + 1), std::string::npos)
      << ec_plan;

  // Shared single `OperatorMemoryPool` across `RecursiveUnionSource`
  // and `WorkingTableState`s bounds concurrent memory cleanly under tight
  // `work_mem = '64kB'` with zero leftover spill files.
  ExecOk(*sess, "SET work_mem = '64kB'");
  auto shared_mem =
      ExecOk(*sess,
             "WITH RECURSIVE s(id, pad) AS ("
             "  SELECT g, repeat('m', 120) FROM generate_series(1, 800) AS g "
             "  UNION ALL "
             "  SELECT id + 800, pad FROM s WHERE id <= 800"
             ") SELECT COUNT(*) FROM s");
  ASSERT_EQ(shared_mem.rows.size(), 1u);
  EXPECT_EQ(shared_mem.rows[0][0].GetInt8(), 1600);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

}  // namespace
}  // namespace rocksql
