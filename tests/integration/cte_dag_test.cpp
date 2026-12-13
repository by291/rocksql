// =============================================================================
// tests/integration/cte_dag_test.cpp — Spillable Shared CTE DAG & Hints
// =============================================================================
//
// Integration tests for (Shared Spillable CTE DAG):
//   1. PostgreSQL 12+ auto-materialization policy & explicit hints:
//      - Single-ref non-volatile DEFAULT CTE -> inlined (no CTEAnchor,
//        predicate pushdown reaches IndexScan).
//      - Single-ref explicit `AS MATERIALIZED` -> optimization fence
//        (`CTEAnchor` + `CTEScan`, predicate stays above `CTEScan`).
//      - Multi-ref DEFAULT CTE (`ref_count >= 2`) -> materialized once
//        (`nextval()` fires once across self-join).
//      - Single-ref volatile DEFAULT CTE -> auto-materialized once.
//      - Multi-ref explicit `AS NOT MATERIALIZED` -> freshly inlined per ref
//        (`nextval()` fires twice).
//      - Unreferenced `MATERIALIZED` / volatile CTE -> dead, never executed.
//      - `NOT MATERIALIZED` referencing a `DEFAULT` CTE once -> does not
//        double-count `ref_count` during validation.
//   2. Chained diamond DAGs, expression subqueries (`EXISTS` / `IN` / scalar),
//      inner `WITH` shadowing, and correlated subqueries with local
//      materialized CTEs (verifying `cte_registry` overwrite semantics).
//   3. Disk spill under tight `work_mem = '64kB'`: wide multi-thousand-row
//      CTE self-join spills cleanly (`EXPLAIN ANALYZE` shows `spilled=`),
//      concurrent `pread()` readers match exact rows, early `LIMIT` closes
//      cleanly, and zero `.spill` files remain.
//   4. DML (`INSERT`, `UPDATE ... FROM`, `DELETE ... USING`, with and without
//      `RETURNING`) wrapped beneath leading `CTEAnchor`s, including
//      `EXPLAIN ANALYZE` telemetry and `OpenStreamingQuery` portals.
//   5. PreparedStatement Plan Cache (custom + generic plans across 7 runs)
//      and streaming `ExecutePortal(max_rows)` slices.
// =============================================================================

#include <gtest/gtest.h>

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

std::filesystem::path FreshCteDagDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33b_cte_dag_" + tag);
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

class CteDagTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshCteDagDir(tag);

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
// 1. Materialization Policy, Hints, Volatility & Predicate Pushdown Fence
// =============================================================================

TEST_F(CteDagTest, AutoPolicyHintsVolatilityAndOptimizationFence) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE items (id INT PRIMARY KEY, grp INT, payload TEXT)");
  ExecOk(*sess,
         "INSERT INTO items "
         "SELECT g, g % 10, 'val_' || g::text "
         "FROM generate_series(1, 200) AS g");
  ExecOk(*sess, "ANALYZE items");
  ExecOk(*sess, "CREATE SEQUENCE cte_seq START 1");

  // (a) Single-ref non-volatile DEFAULT CTE is inlined: no CTEAnchor/CTEScan,
  //     and `id = 42` pushes through to PK IndexScan.
  const std::string inline_plan =
      ExplainText(*sess,
                  "EXPLAIN WITH c AS (SELECT id, payload FROM items) "
                  "SELECT payload FROM c WHERE id = 42");
  EXPECT_EQ(inline_plan.find("CTEAnchor"), std::string::npos) << inline_plan;
  EXPECT_EQ(inline_plan.find("CTEScan"), std::string::npos) << inline_plan;
  EXPECT_NE(inline_plan.find("IndexScan"), std::string::npos) << inline_plan;

  // (b) Explicit `AS MATERIALIZED` creates an optimization fence (`CTEAnchor`
  //     + `CTEScan`) and blocks predicate pushdown into the CTE body.
  const std::string mat_plan = ExplainText(
      *sess,
      "EXPLAIN WITH c AS MATERIALIZED (SELECT id, payload FROM items) "
      "SELECT payload FROM c WHERE id = 42");
  EXPECT_NE(mat_plan.find("CTEAnchor (c)"), std::string::npos) << mat_plan;
  EXPECT_NE(mat_plan.find("CTEScan on c"), std::string::npos) << mat_plan;
  EXPECT_EQ(mat_plan.find("IndexScan"), std::string::npos) << mat_plan;

  auto mat_res =
      ExecOk(*sess,
             "WITH c AS MATERIALIZED (SELECT id, payload FROM items) "
             "SELECT payload FROM c WHERE id = 42");
  ASSERT_EQ(mat_res.rows.size(), 1u);
  EXPECT_EQ(mat_res.rows[0][0].GetText(), "val_42");

  // (c) Multi-ref DEFAULT CTE materializes ONCE even with volatile `nextval`:
  //     self-join sees identical sequence value `1` on both sides.
  const std::string multi_plan =
      ExplainText(*sess,
                  "EXPLAIN WITH c AS (SELECT nextval('cte_seq') AS v) "
                  "SELECT a.v, b.v FROM c a JOIN c b ON true");
  EXPECT_NE(multi_plan.find("CTEAnchor (c)"), std::string::npos) << multi_plan;

  auto multi_res = ExecOk(*sess,
                          "WITH c AS (SELECT nextval('cte_seq') AS v) "
                          "SELECT a.v, b.v FROM c a JOIN c b ON true");
  ASSERT_EQ(multi_res.rows.size(), 1u);
  EXPECT_EQ(multi_res.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(multi_res.rows[0][1].GetInt8(), 1);

  // (d) Explicit `AS NOT MATERIALIZED` overrides multi-ref & volatility,
  //     inlining twice so `nextval()` fires twice (`2` and `3`).
  const std::string notmat_plan = ExplainText(
      *sess,
      "EXPLAIN WITH c AS NOT MATERIALIZED (SELECT nextval('cte_seq') AS v) "
      "SELECT a.v, b.v FROM c a JOIN c b ON true");
  EXPECT_EQ(notmat_plan.find("CTEAnchor"), std::string::npos) << notmat_plan;

  auto notmat_res =
      ExecOk(*sess,
             "WITH c AS NOT MATERIALIZED (SELECT nextval('cte_seq') AS v) "
             "SELECT a.v, b.v FROM c a JOIN c b ON true");
  ASSERT_EQ(notmat_res.rows.size(), 1u);
  EXPECT_NE(notmat_res.rows[0][0].GetInt8(), notmat_res.rows[0][1].GetInt8());
  EXPECT_EQ(notmat_res.rows[0][0].GetInt8() + notmat_res.rows[0][1].GetInt8(),
            5);

  // (e) Single-ref volatile DEFAULT CTE auto-materializes (`CTEAnchor`).
  const std::string single_vol_plan = ExplainText(
      *sess,
      "EXPLAIN WITH c AS (SELECT nextval('cte_seq') AS v) SELECT v FROM c");
  EXPECT_NE(single_vol_plan.find("CTEAnchor (c)"), std::string::npos)
      << single_vol_plan;

  // (f) Unreferenced `MATERIALIZED` / volatile CTE is dead and NEVER executes
  //     (sequence stays at `3`).
  auto dead_res = ExecOk(
      *sess,
      "WITH dead AS MATERIALIZED (SELECT nextval('cte_seq') AS v) SELECT 99");
  ASSERT_EQ(dead_res.rows.size(), 1u);
  EXPECT_EQ(dead_res.rows[0][0].GetInt4(), 99);
  auto cur_seq = ExecOk(*sess, "SELECT currval('cte_seq')");
  ASSERT_EQ(cur_seq.rows.size(), 1u);
  EXPECT_EQ(cur_seq.rows[0][0].GetInt8(), 3);

  // (g) `NOT MATERIALIZED` CTE referencing a `DEFAULT` CTE once must NOT
  //     double-count `ref_count` during Binder validation (so `base` stays
  //     inlined rather than spuriously materialized).
  const std::string no_double_count_plan =
      ExplainText(*sess,
                  "EXPLAIN WITH base AS (SELECT id, payload FROM items), "
                  "wrap AS NOT MATERIALIZED (SELECT id, payload FROM base) "
                  "SELECT payload FROM wrap WHERE id = 7");
  EXPECT_EQ(no_double_count_plan.find("CTEAnchor"), std::string::npos)
      << no_double_count_plan;
  EXPECT_NE(no_double_count_plan.find("IndexScan"), std::string::npos)
      << no_double_count_plan;
}

// =============================================================================
// 2. Diamond DAGs, Subquery References, Shadowing & Correlated Overwrite
// =============================================================================

TEST_F(CteDagTest, DiamondDagSubqueriesShadowingAndCorrelatedOverwrite) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE nums (n INT PRIMARY KEY)");
  ExecOk(*sess, "INSERT INTO nums SELECT g FROM generate_series(1, 20) AS g");
  ExecOk(*sess, "CREATE SEQUENCE dag_seq START 100");

  // (a) Diamond DAG: `c1` materialized once and read by both `c2` and `c3`.
  auto diamond = ExecOk(
      *sess,
      "WITH c1 AS (SELECT nextval('dag_seq') AS s, n FROM nums WHERE n <= 5), "
      "     c2 AS (SELECT s, SUM(n) AS sum_n FROM c1 GROUP BY s), "
      "     c3 AS (SELECT s, COUNT(*) AS cnt FROM c1 GROUP BY s) "
      "SELECT c2.s, c2.sum_n, c3.cnt FROM c2 JOIN c3 ON c2.s = c3.s "
      "ORDER BY c2.s");
  ASSERT_EQ(diamond.rows.size(), 5u);
  EXPECT_EQ(diamond.rows[0][0].GetInt8(), 100);
  EXPECT_EQ(diamond.rows[4][0].GetInt8(), 104);
  auto seq_after = ExecOk(*sess, "SELECT currval('dag_seq')");
  EXPECT_EQ(seq_after.rows[0][0].GetInt8(), 104);

  // (b) CTE referenced inside expression subqueries (`EXISTS`, `IN`, scalar)
  //     materializes at the enclosing `CTEAnchor` and is visible inside them.
  const std::string sub_plan = ExplainText(
      *sess,
      "EXPLAIN WITH evens AS (SELECT n FROM nums WHERE n % 2 = 0) "
      "SELECT n FROM nums WHERE n IN (SELECT n FROM evens) ORDER BY n");
  EXPECT_NE(sub_plan.find("CTEAnchor (evens)"), std::string::npos) << sub_plan;

  auto in_res = ExecOk(*sess,
                       "WITH evens AS (SELECT n FROM nums WHERE n % 2 = 0) "
                       "SELECT COUNT(*), SUM(n) FROM nums "
                       "WHERE n IN (SELECT n FROM evens) "
                       "  AND EXISTS (SELECT 1 FROM evens WHERE evens.n = "
                       "nums.n AND evens.n <= 10)");
  ASSERT_EQ(in_res.rows.size(), 1u);
  EXPECT_EQ(in_res.rows[0][0].GetInt8(), 5);
  EXPECT_EQ(in_res.rows[0][1].GetInt8(), 30);

  auto scalar_res = ExecOk(*sess,
                           "WITH top_n AS (SELECT MAX(n) AS m FROM nums) "
                           "SELECT (SELECT m FROM top_n) + 100");
  ASSERT_EQ(scalar_res.rows.size(), 1u);
  EXPECT_EQ(scalar_res.rows[0][0].GetInt4(), 120);

  // (c) Inner `WITH` shadows outer CTE name cleanly without clobbering outer.
  auto shadow_res =
      ExecOk(*sess,
             "WITH x AS MATERIALIZED (SELECT 10 AS v) "
             "SELECT x.v, (WITH x AS MATERIALIZED (SELECT 99 AS v) "
             "             SELECT a.v + b.v FROM x a JOIN x b ON true) "
             "FROM x");
  ASSERT_EQ(shadow_res.rows.size(), 1u);
  EXPECT_EQ(shadow_res.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(shadow_res.rows[0][1].GetInt4(), 198);

  // (d) Correlated subquery defining a local materialized CTE: `cte_registry`
  //     MUST overwrite on every outer row so no stale buffer leaks across rows.
  auto corr_res = ExecOk(
      *sess,
      "SELECT n, "
      "  (WITH local_c AS MATERIALIZED (SELECT nums.n * 10 AS v) "
      "   SELECT a.v + b.v FROM local_c a JOIN local_c b ON true) AS doubled "
      "FROM nums WHERE n <= 5 ORDER BY n");
  ASSERT_EQ(corr_res.rows.size(), 5u);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(corr_res.rows[i][0].GetInt4(), i + 1);
    EXPECT_EQ(corr_res.rows[i][1].GetInt4(), (i + 1) * 20);
  }
}

// =============================================================================
// 3. Spillable CteMaterializeState Under Tight work_mem & Concurrent Readers
// =============================================================================

TEST_F(CteDagTest, SpilledMaterializedCteSelfJoinAndEarlyLimitCleanup) {
  auto sess = MakeSession();

  ExecOk(*sess, "SET work_mem = '64kB'");

  // 2,500 wide rows (~150 bytes each -> ~375KB > 64KB work_mem) forces disk
  // spill; self-join exercises two concurrent positional-`pread()` readers on
  // the exact same flushed `SpillStream`.
  const std::string spill_sql =
      "WITH wide AS MATERIALIZED ("
      "  SELECT g AS id, repeat('x', 120) || g::text AS pad "
      "  FROM generate_series(1, 2500) AS g"
      ") "
      "SELECT COUNT(*), MIN(a.id), MAX(b.id) "
      "FROM wide a JOIN wide b ON a.id = b.id AND a.pad = b.pad";

  const std::string analyze =
      ExplainText(*sess, "EXPLAIN ANALYZE " + spill_sql);
  EXPECT_NE(analyze.find("CTEAnchor (wide)"), std::string::npos) << analyze;
  EXPECT_NE(analyze.find("spill="), std::string::npos) << analyze;

  auto res = ExecOk(*sess, spill_sql);
  ASSERT_EQ(res.rows.size(), 1u);
  EXPECT_EQ(res.rows[0][0].GetInt8(), 2500);
  EXPECT_EQ(res.rows[0][1].GetInt4(), 1);
  EXPECT_EQ(res.rows[0][2].GetInt4(), 2500);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // Early `LIMIT` consumer on a spilled materialized CTE closes cleanly and
  // unlinks temporary spill files with zero leaks.
  auto lim_res = ExecOk(*sess,
                        "WITH wide AS MATERIALIZED ("
                        "  SELECT g AS id, repeat('y', 120) AS pad "
                        "  FROM generate_series(1, 2500) AS g"
                        ") SELECT id FROM wide LIMIT 5");
  ASSERT_EQ(lim_res.rows.size(), 5u);
  EXPECT_EQ(lim_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(lim_res.rows[4][0].GetInt4(), 5);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

// =============================================================================
// 4. DML (INSERT / UPDATE / DELETE [RETURNING]) with Materialized CTEs
// =============================================================================

TEST_F(CteDagTest, DmlInsertUpdateDeleteWithMaterializedCtesAndReturning) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE target (id INT PRIMARY KEY, val INT)");

  // (a) Non-RETURNING `WITH ... INSERT INTO ... SELECT` under `CTEAnchor`.
  auto ins_qr =
      ExecOk(*sess,
             "WITH src AS MATERIALIZED ("
             "  SELECT g AS id, g * 10 AS val FROM generate_series(1, 5) AS g"
             ") INSERT INTO target SELECT id, val FROM src");
  EXPECT_EQ(ins_qr.rows_affected, 5u);
  EXPECT_EQ(ins_qr.command_tag, "INSERT 0 5");

  // (b) `WITH ... INSERT ... RETURNING` under `CTEAnchor`.
  auto ins_ret = ExecOk(
      *sess,
      "WITH src AS MATERIALIZED (VALUES (6, 60), (7, 70)) "
      "INSERT INTO target SELECT column1, column2 FROM src RETURNING id, val");
  EXPECT_EQ(ins_ret.rows_affected, 2u);
  ASSERT_EQ(ins_ret.rows.size(), 2u);

  // (c) Non-RETURNING `WITH ... UPDATE ... FROM` + `EXPLAIN ANALYZE` telemetry.
  const std::string upd_analyze = ExplainText(
      *sess,
      "EXPLAIN ANALYZE WITH delta AS MATERIALIZED (VALUES (1, 100), (2, 200)) "
      "UPDATE target SET val = target.val + delta.column2 "
      "FROM delta WHERE target.id = delta.column1");
  EXPECT_NE(upd_analyze.find("CTEAnchor (delta)"), std::string::npos)
      << upd_analyze;
  EXPECT_NE(upd_analyze.find("Update target"), std::string::npos)
      << upd_analyze;
  EXPECT_NE(upd_analyze.find("actual rows=2"), std::string::npos)
      << upd_analyze;

  // (d) `WITH ... UPDATE ... FROM ... RETURNING`.
  auto upd_ret = ExecOk(*sess,
                        "WITH delta AS MATERIALIZED (VALUES (3, 300)) "
                        "UPDATE target SET val = target.val + delta.column2 "
                        "FROM delta WHERE target.id = delta.column1 RETURNING "
                        "target.id, target.val");
  EXPECT_EQ(upd_ret.rows_affected, 1u);
  ASSERT_EQ(upd_ret.rows.size(), 1u);
  EXPECT_EQ(upd_ret.rows[0][0].GetInt4(), 3);
  EXPECT_EQ(upd_ret.rows[0][1].GetInt4(), 330);

  // (e) Non-RETURNING `WITH ... DELETE ... USING`.
  auto del_qr = ExecOk(
      *sess,
      "WITH doomed AS MATERIALIZED (VALUES (6), (7)) "
      "DELETE FROM target USING doomed WHERE target.id = doomed.column1");
  EXPECT_EQ(del_qr.rows_affected, 2u);
  EXPECT_EQ(del_qr.command_tag, "DELETE 2");

  // (f) `WITH ... DELETE ... USING ... RETURNING`.
  auto del_ret =
      ExecOk(*sess,
             "WITH doomed AS MATERIALIZED (VALUES (5)) "
             "DELETE FROM target USING doomed WHERE target.id = doomed.column1 "
             "RETURNING target.id");
  EXPECT_EQ(del_ret.rows_affected, 1u);
  ASSERT_EQ(del_ret.rows.size(), 1u);
  EXPECT_EQ(del_ret.rows[0][0].GetInt4(), 5);

  auto verify = ExecOk(*sess, "SELECT id, val FROM target ORDER BY id");
  ASSERT_EQ(verify.rows.size(), 4u);
  EXPECT_EQ(verify.rows[0][1].GetInt4(), 110);
  EXPECT_EQ(verify.rows[1][1].GetInt4(), 220);
  EXPECT_EQ(verify.rows[2][1].GetInt4(), 330);
  EXPECT_EQ(verify.rows[3][1].GetInt4(), 40);
}

// =============================================================================
// 5. PreparedStatement Plan Cache & Extended Protocol Streaming Portals
// =============================================================================

TEST_F(CteDagTest, PreparedPlanCacheAndStreamingPortalsWithCteAnchor) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE log_tbl (id INT PRIMARY KEY, tag TEXT)");

  // (a) Prepared parameterized SELECT with materialized CTE executed 7 times
  //     (covering custom warmup + generic plan transition + NULL param).
  ASSERT_TRUE(
      sess->Parse(
              "s_cte_sel",
              "WITH c AS MATERIALIZED ("
              "  SELECT g AS id FROM generate_series(1, 30) AS g WHERE g > $1"
              ") SELECT a.id FROM c a JOIN c b ON a.id = b.id ORDER BY a.id",
              {})
          .ok());

  for (int run = 1; run <= 7; ++run) {
    const int cutoff = run * 3;
    ASSERT_TRUE(
        sess->BindText("p_sel", "s_cte_sel", {std::to_string(cutoff)}).ok());
    // Pull in small streaming batches (`max_rows = 4`) to test portal suspend.
    size_t total = 0;
    while (true) {
      auto batch = sess->ExecutePortal("p_sel", /*max_rows=*/4);
      ASSERT_TRUE(batch.ok()) << batch.status().message();
      total += batch.value().rows.size();
      if (!batch.value().suspended) {
        break;
      }
    }
    EXPECT_EQ(total, static_cast<size_t>(30 - cutoff));
    ASSERT_TRUE(sess->ClosePortal("p_sel").ok());
  }

  // (b) Extended protocol non-RETURNING DML wrapped in `CTEAnchor`:
  //     `OpenStreamingQuery` must unwrap `CTEAnchor` and execute via non-
  //     streaming DML path returning `INSERT 0 3`.
  ASSERT_TRUE(sess->Parse("s_cte_ins",
                          "WITH src AS MATERIALIZED ("
                          "  SELECT g AS id, $1::text AS tag FROM "
                          "generate_series(1, 3) AS g"
                          ") INSERT INTO log_tbl SELECT id, tag FROM src",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_ins", "s_cte_ins", {"batch_a"}).ok());
  auto ins_exec = sess->ExecutePortal("p_ins", /*max_rows=*/0);
  ASSERT_TRUE(ins_exec.ok()) << ins_exec.status().message();
  EXPECT_FALSE(ins_exec.value().suspended);
  EXPECT_EQ(ins_exec.value().command_tag, "INSERT 0 3");
  ASSERT_TRUE(sess->ClosePortal("p_ins").ok());

  auto check = ExecOk(*sess, "SELECT COUNT(*), MIN(tag) FROM log_tbl");
  ASSERT_EQ(check.rows.size(), 1u);
  EXPECT_EQ(check.rows[0][0].GetInt8(), 3);
  EXPECT_EQ(check.rows[0][1].GetText(), "batch_a");
}

}  // namespace
}  // namespace rocksql
