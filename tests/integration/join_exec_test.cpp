// =============================================================================
// Integration tests for RockSQL join execution:
//   - `PhysicalHashJoin` (INNER / LEFT / RIGHT / FULL, CBO build-side flip with
//     `output_build_first == false`, NULL key non-matching + outer preservation,
//     residual non-equi conditions, composite keys, FLOAT8 -0.0/NaN, > 1024
//     many-to-many probe fan-out, empty sides)
//   - `PhysicalNestedLoopJoin` (CROSS / INNER / LEFT / RIGHT / FULL, non-equi
//     predicates, 0-column pruned sides, > 1024 Cartesian fan-out, empty sides)
//   - Multi-way, bushy, and self-joins, plus unmatched build rows flowing into
//     downstream Projection / Filter / HashAgg / Sort / Limit / Distinct / Join
//   - `EXPLAIN ANALYZE` telemetry accounting across join phases
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct ExecutedJoinQuery {
  std::vector<std::vector<Value>> rows;
  std::vector<OperatorTelemetry> telemetry;
  std::string explain_analyze;
  std::unique_ptr<PhysicalPlanNode> phys;
};

Result<ExecutedJoinQuery> RunJoinQuery(Database* db, const char* sql,
                                       bool collect_telemetry = true) {
  auto stmts = Parser::Parse(sql);
  if (!stmts.ok())
    return stmts.status();
  if (stmts.value().empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "expected one statement");
  }

  auto bound = Binder::Bind(*stmts.value()[0], db->catalog()->View());
  if (!bound.ok())
    return bound.status();

  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  auto log = Planner::OptimizeLogicalPlan(
      Planner::CreateLogicalPlan(*bound.value()).value(), opt_ctx);
  auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx);
  if (!phys.ok())
    return phys.status();

  auto txn = db->txn_manager()->Begin();
  auto exec = PipelineBuilder::BuildExecutor(*phys.value(), txn.get(),
                                             db->catalog(), collect_telemetry);
  if (!exec.ok()) {
    db->txn_manager()->Abort(txn.get());
    return exec.status();
  }

  Status st = exec.value()->Execute();
  if (!st.ok()) {
    db->txn_manager()->Abort(txn.get());
    return st;
  }

  ExecutedJoinQuery out;
  out.rows = exec.value()->TakeResultRows();
  out.telemetry = exec.value()->telemetry();
  if (collect_telemetry) {
    out.explain_analyze = Planner::FormatExplain(*phys.value(), &out.telemetry);
  }
  out.phys = std::move(phys.value());

  db->txn_manager()->Abort(txn.get());
  return out;
}

const PhysicalPlanNode* FindPlanNode(const PhysicalPlanNode* node,
                                     PhysicalPlanKind kind) {
  if (node == nullptr) {
    return nullptr;
  }
  if (node->kind == kind) {
    return node;
  }
  for (const auto& child : node->children) {
    if (const auto* found = FindPlanNode(child.get(), kind)) {
      return found;
    }
  }
  return nullptr;
}

}  // namespace

TEST(JoinExecTest, InnerLeftRightFullCrossNonEquiNullKeysAndMultiWayJoins) {
  ScopedTempDir tmp("rocksql_m3_join_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE a (id INT PRIMARY KEY, k INT, aval TEXT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE b (id INT PRIMARY KEY, k INT, bval TEXT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE c (id INT PRIMARY KEY, bid INT, cval TEXT)")
          .ok());

  ASSERT_TRUE(
      s->Execute(
           "INSERT INTO a VALUES (1, 10, 'a1'), (2, 20, 'a2'), (3, NULL, 'a3')")
          .ok());
  ASSERT_TRUE(s->Execute("INSERT INTO b VALUES (1, 10, 'b1'), (2, 10, 'b1b'), "
                         "(3, 30, 'b3'), (4, NULL, 'b4')")
                  .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO c VALUES (1, 1, 'c1'), (2, 3, 'c3')").ok());

  auto q = [&](const char* sql) {
    auto res = RunJoinQuery(db.get(), sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    return res.ok() ? std::move(res.value().rows)
                    : std::vector<std::vector<Value>>{};
  };

  // INNER JOIN: k=10 matches 2 rows; NULL never matches NULL.
  auto ij =
      q("SELECT a.id, b.id FROM a INNER JOIN b ON a.k = b.k ORDER BY b.id");
  ASSERT_EQ(ij.size(), 2u);
  EXPECT_EQ(ij[0][0].GetInt4(), 1);
  EXPECT_EQ(ij[0][1].GetInt4(), 1);
  EXPECT_EQ(ij[1][0].GetInt4(), 1);
  EXPECT_EQ(ij[1][1].GetInt4(), 2);

  // LEFT JOIN: a1->b1, a1->b1b, a2->NULL, a3(NULL)->NULL => 4 rows.
  auto lj =
      q("SELECT a.id, b.bval FROM a LEFT JOIN b ON a.k = b.k ORDER BY a.id, "
        "b.id");
  ASSERT_EQ(lj.size(), 4u);
  EXPECT_EQ(lj[0][0].GetInt4(), 1);
  EXPECT_EQ(lj[0][1].GetText(), "b1");
  EXPECT_EQ(lj[1][0].GetInt4(), 1);
  EXPECT_EQ(lj[1][1].GetText(), "b1b");
  EXPECT_EQ(lj[2][0].GetInt4(), 2);
  EXPECT_TRUE(lj[2][1].IsNull());
  EXPECT_EQ(lj[3][0].GetInt4(), 3);
  EXPECT_TRUE(lj[3][1].IsNull());

  // RIGHT JOIN: b1->a1, b1b->a1, b3->NULL, b4(NULL)->NULL => 4 rows.
  auto rj =
      q("SELECT a.aval, b.id FROM a RIGHT JOIN b ON a.k = b.k ORDER BY b.id");
  ASSERT_EQ(rj.size(), 4u);
  EXPECT_EQ(rj[0][0].GetText(), "a1");
  EXPECT_EQ(rj[0][1].GetInt4(), 1);
  EXPECT_EQ(rj[1][0].GetText(), "a1");
  EXPECT_EQ(rj[1][1].GetInt4(), 2);
  EXPECT_TRUE(rj[2][0].IsNull());
  EXPECT_EQ(rj[2][1].GetInt4(), 3);
  EXPECT_TRUE(rj[3][0].IsNull());
  EXPECT_EQ(rj[3][1].GetInt4(), 4);

  // FULL OUTER JOIN: 2 matched + 2 unmatched a + 2 unmatched b => 6 rows.
  auto fj =
      q("SELECT a.id, b.id FROM a FULL OUTER JOIN b ON a.k = b.k "
        "ORDER BY a.id ASC NULLS LAST, b.id ASC NULLS LAST");
  ASSERT_EQ(fj.size(), 6u);
  EXPECT_EQ(fj[0][0].GetInt4(), 1);
  EXPECT_EQ(fj[0][1].GetInt4(), 1);
  EXPECT_EQ(fj[1][0].GetInt4(), 1);
  EXPECT_EQ(fj[1][1].GetInt4(), 2);
  EXPECT_EQ(fj[2][0].GetInt4(), 2);
  EXPECT_TRUE(fj[2][1].IsNull());
  EXPECT_EQ(fj[3][0].GetInt4(), 3);
  EXPECT_TRUE(fj[3][1].IsNull());
  EXPECT_TRUE(fj[4][0].IsNull());
  EXPECT_EQ(fj[4][1].GetInt4(), 3);
  EXPECT_TRUE(fj[5][0].IsNull());
  EXPECT_EQ(fj[5][1].GetInt4(), 4);

  // Non-equi NestedLoopJoin + CROSS JOIN.
  EXPECT_EQ(q("SELECT a.id, b.id FROM a CROSS JOIN b").size(), 12u);
  auto ne = q(
      "SELECT a.id, b.id FROM a INNER JOIN b ON a.k < b.k ORDER BY a.id, b.id");
  ASSERT_EQ(ne.size(), 2u);  // (10<30, 20<30)
  EXPECT_EQ(ne[0][0].GetInt4(), 1);
  EXPECT_EQ(ne[0][1].GetInt4(), 3);
  EXPECT_EQ(ne[1][0].GetInt4(), 2);
  EXPECT_EQ(ne[1][1].GetInt4(), 3);

  // Multi-way joins: left-deep, right-deep outer, and self-join.
  auto mw1 =
      q("SELECT a.id, b.id, c.cval "
        "FROM a JOIN b ON a.k = b.k JOIN c ON b.id = c.bid "
        "ORDER BY a.id, b.id, c.id");
  ASSERT_EQ(mw1.size(), 1u);
  EXPECT_EQ(mw1[0][0].GetInt4(), 1);
  EXPECT_EQ(mw1[0][1].GetInt4(), 1);
  EXPECT_EQ(mw1[0][2].GetText(), "c1");

  auto mw2 =
      q("SELECT a.id, b.id, c.cval "
        "FROM a LEFT JOIN (b JOIN c ON b.id = c.bid) ON a.k = b.k "
        "ORDER BY a.id, b.id");
  ASSERT_EQ(mw2.size(), 3u);
  EXPECT_EQ(mw2[0][0].GetInt4(), 1);
  EXPECT_EQ(mw2[0][1].GetInt4(), 1);
  EXPECT_EQ(mw2[0][2].GetText(), "c1");
  EXPECT_EQ(mw2[1][0].GetInt4(), 2);
  EXPECT_TRUE(mw2[1][1].IsNull());
  EXPECT_EQ(mw2[2][0].GetInt4(), 3);
  EXPECT_TRUE(mw2[2][2].IsNull());

  // Self-join on `a`.
  auto sj = q(
      "SELECT a1.id, a2.id FROM a a1 JOIN a a2 ON a1.k = a2.k ORDER BY a1.id");
  ASSERT_EQ(sj.size(), 2u);
  EXPECT_EQ(sj[0][0].GetInt4(), 1);
  EXPECT_EQ(sj[0][1].GetInt4(), 1);
  EXPECT_EQ(sj[1][0].GetInt4(), 2);
  EXPECT_EQ(sj[1][1].GetInt4(), 2);
}

TEST(JoinExecTest, ResidualFiltersCboBuildFlipEmptyTablesAndSpecialKeys) {
  ScopedTempDir tmp("rocksql_m3_join_edge_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE big_l (id INT PRIMARY KEY, k INT, tag TEXT)")
          .ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE small_r (id INT PRIMARY KEY, k INT, tag TEXT)")
          .ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY, k INT)").ok());

  ASSERT_TRUE(
      s->Execute("INSERT INTO big_l VALUES "
                 "(1, 10, 'l1'), (2, 10, 'l2'), (3, 20, 'l3'), (4, NULL, 'l4')")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO small_r VALUES "
                 "(2, 10, 'r2'), (3, 10, 'r3'), (5, 30, 'r5'), (6, NULL, 'r6')")
          .ok());

  // Force CBO to choose `small_r` as build (`children[0]`) and `big_l` as probe
  // (`children[1]`), setting `output_build_first == false` on LEFT/RIGHT/FULL!
  auto big_t = db->catalog()->GetTable("public", "big_l").value();
  auto small_t = db->catalog()->GetTable("public", "small_r").value();
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(TableStats{
                      .table_id = big_t->table_id,
                      .row_count = 1000,
                      .column_stats = {ColumnStats{
                          .col_id = 0, .null_frac = 0.0, .ndv = 1000}}})
                  .ok());
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      TableStats{.table_id = small_t->table_id,
                                 .row_count = 4,
                                 .column_stats = {ColumnStats{
                                     .col_id = 0, .null_frac = 0.0, .ndv = 4}}})
                  .ok());

  // 1. Swapped LEFT JOIN (`output_build_first == false`, phys `RIGHT`) with
  //    residual filter `big_l.id < small_r.id`:
  //    - big_l(1,10) matches small_r(2,10) and small_r(3,10) -> 2 rows
  //    - big_l(2,10) matches small_r(3,10) (fails small_r(2,10)!) -> 1 row
  //    - big_l(3,20) unmatched -> NULL-padded
  //    - big_l(4,NULL) unmatched -> NULL-padded
  {
    auto res =
        RunJoinQuery(db.get(),
                     "SELECT big_l.id, small_r.id "
                     "FROM big_l LEFT JOIN small_r "
                     "  ON big_l.k = small_r.k AND big_l.id < small_r.id "
                     "ORDER BY big_l.id ASC, small_r.id ASC NULLS LAST");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto* hj = static_cast<const PhysicalHashJoinNode*>(
        FindPlanNode(res.value().phys.get(), PhysicalPlanKind::HASH_JOIN));
    ASSERT_NE(hj, nullptr);
    EXPECT_FALSE(hj->output_build_first);
    EXPECT_EQ(hj->join_type, JoinType::RIGHT);
    EXPECT_NE(hj->residual_condition, nullptr);

    const auto& rows = res.value().rows;
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[0][1].GetInt4(), 2);
    EXPECT_EQ(rows[1][0].GetInt4(), 1);
    EXPECT_EQ(rows[1][1].GetInt4(), 3);
    EXPECT_EQ(rows[2][0].GetInt4(), 2);
    EXPECT_EQ(rows[2][1].GetInt4(), 3);
    EXPECT_EQ(rows[3][0].GetInt4(), 3);
    EXPECT_TRUE(rows[3][1].IsNull());
    EXPECT_EQ(rows[4][0].GetInt4(), 4);
    EXPECT_TRUE(rows[4][1].IsNull());
  }

  // 2. Swapped RIGHT JOIN (`output_build_first == false`, phys `LEFT`, so
  //    build side `small_r` is outer-preserved!) with residual filter
  //    `big_l.id > small_r.id`:
  //    - big_l(2,10) vs small_r(2,10): fails -> small_r(2,10) is UNMATCHED!
  //    - big_l(2,10) vs small_r(3,10): fails -> small_r(3,10) is UNMATCHED!
  //    - big_l(1,10) vs small_r(2,10), (3,10): fails -> ALL small_r unmatched!
  //    So all 4 small_r rows emit NULL-padded on big_l!
  {
    auto res =
        RunJoinQuery(db.get(),
                     "SELECT big_l.id, small_r.id "
                     "FROM big_l RIGHT JOIN small_r "
                     "  ON big_l.k = small_r.k AND big_l.id > small_r.id "
                     "ORDER BY small_r.id ASC");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto* hj = static_cast<const PhysicalHashJoinNode*>(
        FindPlanNode(res.value().phys.get(), PhysicalPlanKind::HASH_JOIN));
    ASSERT_NE(hj, nullptr);
    EXPECT_FALSE(hj->output_build_first);
    EXPECT_EQ(hj->join_type, JoinType::LEFT);

    const auto& rows = res.value().rows;
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_TRUE(rows[0][0].IsNull());
    EXPECT_EQ(rows[0][1].GetInt4(), 2);
    EXPECT_TRUE(rows[1][0].IsNull());
    EXPECT_EQ(rows[1][1].GetInt4(), 3);
    EXPECT_TRUE(rows[2][0].IsNull());
    EXPECT_EQ(rows[2][1].GetInt4(), 5);
    EXPECT_TRUE(rows[3][0].IsNull());
    EXPECT_EQ(rows[3][1].GetInt4(), 6);
  }

  // 3. Swapped FULL JOIN with residual filter `big_l.id = small_r.id`:
  //    Only (2, 10) <-> (2, 10) matches!
  //    Unmatched big_l: (1), (3), (4) => 3 rows
  //    Unmatched small_r: (3), (5), (6) => 3 rows
  //    Total = 1 + 3 + 3 = 7 rows!
  {
    auto res = RunJoinQuery(
        db.get(),
        "SELECT big_l.id, small_r.id "
        "FROM big_l FULL OUTER JOIN small_r "
        "  ON big_l.k = small_r.k AND big_l.id = small_r.id "
        "ORDER BY big_l.id ASC NULLS LAST, small_r.id ASC NULLS LAST");
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 7u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 1);
    EXPECT_TRUE(res.value().rows[0][1].IsNull());
    EXPECT_EQ(res.value().rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.value().rows[1][1].GetInt4(), 2);
    EXPECT_TRUE(res.value().rows[4][0].IsNull());
    EXPECT_EQ(res.value().rows[4][1].GetInt4(), 3);
  }

  // 4. Empty left / empty right / both empty across HashJoin and NestedLoopJoin.
  EXPECT_TRUE(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM empty_t INNER JOIN small_r ON empty_t.k = small_r.k")
          .value()
          .rows.empty());
  EXPECT_TRUE(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM empty_t LEFT JOIN small_r ON empty_t.k = small_r.k")
          .value()
          .rows.empty());
  EXPECT_EQ(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM empty_t RIGHT JOIN small_r ON empty_t.k = small_r.k")
          .value()
          .rows.size(),
      4u);
  EXPECT_EQ(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM empty_t FULL JOIN small_r ON empty_t.k = small_r.k")
          .value()
          .rows.size(),
      4u);
  EXPECT_EQ(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM small_r LEFT JOIN empty_t ON small_r.k = empty_t.k")
          .value()
          .rows.size(),
      4u);
  EXPECT_TRUE(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM small_r RIGHT JOIN empty_t ON small_r.k = empty_t.k")
          .value()
          .rows.empty());
  EXPECT_EQ(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM small_r FULL JOIN empty_t ON small_r.k = empty_t.k")
          .value()
          .rows.size(),
      4u);
  EXPECT_TRUE(
      RunJoinQuery(
          db.get(),
          "SELECT * FROM empty_t e1 FULL JOIN empty_t e2 ON e1.k = e2.k")
          .value()
          .rows.empty());
  EXPECT_TRUE(RunJoinQuery(db.get(), "SELECT * FROM empty_t CROSS JOIN small_r")
                  .value()
                  .rows.empty());
  EXPECT_TRUE(RunJoinQuery(db.get(), "SELECT * FROM small_r CROSS JOIN empty_t")
                  .value()
                  .rows.empty());

  // Non-equi NestedLoopJoin OUTER joins with empty / unmatched cases.
  EXPECT_EQ(
      RunJoinQuery(db.get(),
                   "SELECT big_l.id, small_r.id FROM big_l LEFT JOIN small_r "
                   "ON big_l.id > 100 + small_r.id")
          .value()
          .rows.size(),
      4u);
  EXPECT_EQ(
      RunJoinQuery(db.get(),
                   "SELECT big_l.id, small_r.id FROM big_l RIGHT JOIN small_r "
                   "ON big_l.id > 100 + small_r.id")
          .value()
          .rows.size(),
      4u);
  EXPECT_EQ(
      RunJoinQuery(db.get(),
                   "SELECT big_l.id, small_r.id FROM big_l FULL JOIN small_r "
                   "ON big_l.id > 100 + small_r.id")
          .value()
          .rows.size(),
      8u);
  EXPECT_EQ(
      RunJoinQuery(db.get(),
                   "SELECT big_l.id, empty_t.id FROM empty_t RIGHT JOIN big_l "
                   "ON empty_t.id < big_l.id")
          .value()
          .rows.size(),
      4u);

  // 5. Mixed-type equi-keys (INT4 vs BIGINT), composite keys with partial NULLs,
  //    and FLOAT8 canonical equality (-0.0 == +0.0, NaN == NaN).
  ASSERT_TRUE(
      s->Execute("CREATE TABLE fk_l (id INT PRIMARY KEY, k1 INT, k2 INT, "
                 "f DOUBLE PRECISION)")
          .ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE fk_r (id INT PRIMARY KEY, k1 BIGINT, k2 INT, "
                 "f DOUBLE PRECISION)")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO fk_l VALUES "
                 "(1, 10, NULL, -0.0), (2, 10, 20, 'NaN'::DOUBLE PRECISION)")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO fk_r VALUES "
                 "(10, 10, NULL, 0.0), (20, 10, 20, '-NaN'::DOUBLE PRECISION)")
          .ok());

  auto comp = RunJoinQuery(db.get(),
                           "SELECT fk_l.id, fk_r.id FROM fk_l JOIN fk_r "
                           "ON fk_l.k1 = fk_r.k1 AND fk_l.k2 = fk_r.k2");
  ASSERT_TRUE(comp.ok()) << comp.status().message();
  ASSERT_EQ(comp.value().rows.size(), 1u);
  EXPECT_EQ(comp.value().rows[0][0].GetInt4(), 2);
  EXPECT_EQ(comp.value().rows[0][1].GetInt4(), 20);

  auto flt = RunJoinQuery(
      db.get(),
      "SELECT fk_l.id, fk_r.id FROM fk_l JOIN fk_r ON fk_l.f = fk_r.f "
      "ORDER BY fk_l.id");
  ASSERT_TRUE(flt.ok()) << flt.status().message();
  ASSERT_EQ(flt.value().rows.size(), 2u);
  EXPECT_EQ(flt.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(flt.value().rows[0][1].GetInt4(), 10);
  EXPECT_EQ(flt.value().rows[1][0].GetInt4(), 2);
  EXPECT_EQ(flt.value().rows[1][1].GetInt4(), 20);
}

TEST(JoinExecTest, LargeFanOutDownstreamOperatorsZeroColAndTelemetry) {
  ScopedTempDir tmp("rocksql_m3_join_fanout_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE lhs (id INT PRIMARY KEY, k INT, v INT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE rhs (id INT PRIMARY KEY, k INT, v INT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE extra (id INT PRIMARY KEY, tag TEXT)").ok());

  // 40 lhs rows with k=1 + 2 unmatched lhs rows (k=2, k=3).
  {
    std::string sql = "INSERT INTO lhs VALUES ";
    for (int i = 1; i <= 40; ++i) {
      if (i > 1)
        sql += ",";
      sql += "(" + std::to_string(i) + ", 1, " + std::to_string(i) + ")";
    }
    sql += ", (41, 2, 41), (42, 3, 42)";
    ASSERT_TRUE(s->Execute(sql).ok());
  }

  // 40 rhs rows with k=1 + 3 unmatched rhs rows (k=4, k=5, k=6).
  {
    std::string sql = "INSERT INTO rhs VALUES ";
    for (int i = 1; i <= 40; ++i) {
      if (i > 1)
        sql += ",";
      sql += "(" + std::to_string(i) + ", 1, " + std::to_string(i) + ")";
    }
    sql += ", (41, 4, 41), (42, 5, 42), (43, 6, 43)";
    ASSERT_TRUE(s->Execute(sql).ok());
  }

  ASSERT_TRUE(
      s->Execute("INSERT INTO extra VALUES (41, 'e41'), (43, 'e43'), (1, 'e1')")
          .ok());

  // 1. Many-to-many HashJoin > kStandardVectorSize (40 * 40 = 1600 matched +
  //    2 unmatched lhs + 3 unmatched rhs = 1605 rows total!), flowing into
  //    HashAgg, Sort, Limit, Distinct, and EXPLAIN ANALYZE telemetry!
  {
    auto full_res = RunJoinQuery(
        db.get(),
        "SELECT lhs.id, rhs.id FROM lhs FULL OUTER JOIN rhs ON lhs.k = rhs.k");
    ASSERT_TRUE(full_res.ok()) << full_res.status().message();
    EXPECT_EQ(full_res.value().rows.size(), 1605u);
    EXPECT_NE(full_res.value().explain_analyze.find("HashJoin"),
              std::string::npos);
    EXPECT_NE(full_res.value().explain_analyze.find("actual rows=1605 "),
              std::string::npos);

    // Residual filter over > 1024 bucket candidates for a single probe row:
    // 40 * 40 = 1600 candidates where `lhs.v = rhs.v` -> 40 matches + 2
    // unmatched lhs + 3 unmatched rhs = 45 rows!
    auto res_filt =
        RunJoinQuery(db.get(),
                     "SELECT lhs.id, rhs.id FROM lhs FULL OUTER JOIN rhs "
                     "ON lhs.k = rhs.k AND lhs.v = rhs.v");
    ASSERT_TRUE(res_filt.ok()) << res_filt.status().message();
    EXPECT_EQ(res_filt.value().rows.size(), 45u);
  }

  // 2. Unmatched build-side rows flowing to downstream Filter, Projection,
  //    HashAgg, Sort, Limit, Distinct, and another parent Join!
  {
    // Unmatched rhs (build) rows filtered via `WHERE lhs.id IS NULL` -> 3 rows.
    auto filt =
        RunJoinQuery(db.get(),
                     "SELECT rhs.id FROM lhs RIGHT JOIN rhs ON lhs.k = rhs.k "
                     "WHERE lhs.id IS NULL ORDER BY rhs.id");
    ASSERT_TRUE(filt.ok()) << filt.status().message();
    ASSERT_EQ(filt.value().rows.size(), 3u);
    EXPECT_EQ(filt.value().rows[0][0].GetInt4(), 41);
    EXPECT_EQ(filt.value().rows[1][0].GetInt4(), 42);
    EXPECT_EQ(filt.value().rows[2][0].GetInt4(), 43);

    // HashAgg over FULL OUTER JOIN output (counting NULL vs non-NULL keys).
    auto agg =
        RunJoinQuery(db.get(),
                     "SELECT COALESCE(lhs.k, rhs.k) AS key_val, COUNT(*) "
                     "FROM lhs FULL OUTER JOIN rhs ON lhs.k = rhs.k "
                     "GROUP BY COALESCE(lhs.k, rhs.k) "
                     "ORDER BY key_val");
    ASSERT_TRUE(agg.ok()) << agg.status().message();
    ASSERT_EQ(agg.value().rows.size(), 6u);
    EXPECT_EQ(agg.value().rows[0][0].GetInt4(), 1);
    EXPECT_EQ(agg.value().rows[0][1].GetInt8(), 1600);
    EXPECT_EQ(agg.value().rows[1][0].GetInt4(), 2);
    EXPECT_EQ(agg.value().rows[1][1].GetInt8(), 1);
    EXPECT_EQ(agg.value().rows[5][0].GetInt4(), 6);
    EXPECT_EQ(agg.value().rows[5][1].GetInt8(), 1);

    // Limit & Distinct over RIGHT JOIN (1603 rows -> DISTINCT rhs.k = 4).
    auto dist = RunJoinQuery(
        db.get(),
        "SELECT DISTINCT rhs.k FROM lhs RIGHT JOIN rhs ON lhs.k = rhs.k "
        "ORDER BY rhs.k LIMIT 2 OFFSET 1");
    ASSERT_TRUE(dist.ok()) << dist.status().message();
    ASSERT_EQ(dist.value().rows.size(), 2u);
    EXPECT_EQ(dist.value().rows[0][0].GetInt4(), 4);
    EXPECT_EQ(dist.value().rows[1][0].GetInt4(), 5);

    // Outer join feeding directly into a parent HashJoin (both probe side
    // and build side) plus bushy 4-table join!
    auto parent_j = RunJoinQuery(db.get(),
                                 "SELECT DISTINCT rhs.id, extra.tag "
                                 "FROM (lhs RIGHT JOIN rhs ON lhs.k = rhs.k) "
                                 "JOIN extra ON rhs.id = extra.id "
                                 "ORDER BY rhs.id");
    ASSERT_TRUE(parent_j.ok()) << parent_j.status().message();
    ASSERT_EQ(parent_j.value().rows.size(), 3u);
    EXPECT_EQ(parent_j.value().rows[0][0].GetInt4(), 1);
    EXPECT_EQ(parent_j.value().rows[0][1].GetText(), "e1");
    EXPECT_EQ(parent_j.value().rows[1][0].GetInt4(), 41);
    EXPECT_EQ(parent_j.value().rows[1][1].GetText(), "e41");
    EXPECT_EQ(parent_j.value().rows[2][0].GetInt4(), 43);
    EXPECT_EQ(parent_j.value().rows[2][1].GetText(), "e43");

    // Outer join on right side of another LEFT JOIN (build-side nested join)
    // plus guaranteed bushy `(lhs RIGHT JOIN rhs) JOIN (extra LEFT JOIN extra)`!
    auto nested_right_outer = RunJoinQuery(
        db.get(),
        "SELECT extra.id, rhs.id "
        "FROM extra LEFT JOIN (lhs RIGHT JOIN rhs ON lhs.k = rhs.k) "
        "  ON extra.id = rhs.id "
        "WHERE extra.id IN (41, 43) "
        "ORDER BY extra.id, rhs.id");
    ASSERT_TRUE(nested_right_outer.ok())
        << nested_right_outer.status().message();
    ASSERT_EQ(nested_right_outer.value().rows.size(), 2u);
    EXPECT_EQ(nested_right_outer.value().rows[0][0].GetInt4(), 41);
    EXPECT_EQ(nested_right_outer.value().rows[0][1].GetInt4(), 41);
    EXPECT_EQ(nested_right_outer.value().rows[1][0].GetInt4(), 43);
    EXPECT_EQ(nested_right_outer.value().rows[1][1].GetInt4(), 43);

    // Project `e2.tag` (preventing redundant `LEFT JOIN`
    // elimination) and reference both nullable and preserved sides in the top
    // equi-join predicate (`COALESCE(lhs.k, rhs.id) = COALESCE(e2.id, e1.id)`)
    // so DPhyp outer-join reordering cannot legally flatten the
    // two outer joins, guaranteeing a genuine bushy execution tree.
    auto bushy = RunJoinQuery(
        db.get(),
        "SELECT rhs.id, e1.tag, e2.tag "
        "FROM (lhs RIGHT JOIN rhs ON lhs.k = rhs.k) "
        "JOIN (extra e1 LEFT JOIN extra e2 ON e1.id = e2.id AND e2.id > 100) "
        "  ON COALESCE(lhs.k, rhs.id) = COALESCE(e2.id, e1.id) "
        "WHERE rhs.id IN (41, 43) "
        "ORDER BY rhs.id");
    ASSERT_TRUE(bushy.ok()) << bushy.status().message();
    const auto is_equi_join = [](PhysicalPlanKind k) {
      return k == PhysicalPlanKind::HASH_JOIN ||
             k == PhysicalPlanKind::MERGE_JOIN;
    };
    const auto unwrap_sort = [](const PhysicalPlanNode* n) {
      return (n != nullptr && n->kind == PhysicalPlanKind::SORT &&
              !n->children.empty())
                 ? n->children[0].get()
                 : n;
    };
    // Find the topmost equi-join node (whether HashJoin or MergeJoin) rather
    // than preferring a deeper MergeJoin child over a root HashJoin.
    std::function<const PhysicalPlanNode*(const PhysicalPlanNode*)>
        find_top_equi_join =
            [&](const PhysicalPlanNode* n) -> const PhysicalPlanNode* {
      if (n == nullptr) {
        return nullptr;
      }
      if (is_equi_join(n->kind)) {
        return n;
      }
      for (const auto& ch : n->children) {
        if (const PhysicalPlanNode* found = find_top_equi_join(ch.get());
            found != nullptr) {
          return found;
        }
      }
      return nullptr;
    };
    const PhysicalPlanNode* top_join =
        find_top_equi_join(bushy.value().phys.get());
    ASSERT_NE(top_join, nullptr);
    const PhysicalPlanNode* left_branch =
        unwrap_sort(top_join->children[0].get());
    const PhysicalPlanNode* right_branch =
        unwrap_sort(top_join->children[1].get());
    ASSERT_NE(left_branch, nullptr);
    ASSERT_NE(right_branch, nullptr);
    EXPECT_TRUE(is_equi_join(left_branch->kind));
    EXPECT_TRUE(is_equi_join(right_branch->kind));
    ASSERT_EQ(bushy.value().rows.size(), 2u);
    EXPECT_EQ(bushy.value().rows[0][0].GetInt4(), 41);
    EXPECT_EQ(bushy.value().rows[0][1].GetText(), "e41");
    EXPECT_EQ(bushy.value().rows[1][0].GetInt4(), 43);
    EXPECT_EQ(bushy.value().rows[1][1].GetText(), "e43");

    // Join condition runtime error propagates cleanly via Status.
    auto div_zero = RunJoinQuery(
        db.get(),
        "SELECT extra.id FROM extra JOIN lhs ON extra.id = lhs.id / 0");
    EXPECT_FALSE(div_zero.ok());
    EXPECT_EQ(div_zero.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 3. Single-probe-row > 1024 build-bucket fan-out (1 * 1500 = 1500 rows) +
  //    NestedLoopJoin > 1024 Cartesian fan-out + 0-column pruned join sides!
  {
    ASSERT_TRUE(
        s->Execute("CREATE TABLE one_row (id INT PRIMARY KEY, k INT)").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE many_rows (id INT PRIMARY KEY, k INT)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO one_row VALUES (1, 9)").ok());
    for (int base = 0; base < 1500; base += 250) {
      std::string sql = "INSERT INTO many_rows VALUES ";
      for (int i = 0; i < 250; ++i) {
        if (i > 0)
          sql += ",";
        sql += "(" + std::to_string(base + i) + ", 9)";
      }
      ASSERT_TRUE(s->Execute(sql).ok());
    }

    auto big_fan = RunJoinQuery(
        db.get(),
        "SELECT one_row.id, many_rows.id FROM one_row JOIN many_rows "
        "ON one_row.k = many_rows.k");
    ASSERT_TRUE(big_fan.ok()) << big_fan.status().message();
    EXPECT_EQ(big_fan.value().rows.size(), 1500u);

    // NestedLoopJoin > 1024 rows (`42 * 43 = 1806`) + telemetry verification.
    auto cross_mb =
        RunJoinQuery(db.get(), "SELECT lhs.id, rhs.id FROM lhs CROSS JOIN rhs");
    ASSERT_TRUE(cross_mb.ok()) << cross_mb.status().message();
    EXPECT_EQ(cross_mb.value().rows.size(), 42u * 43u);
    EXPECT_NE(cross_mb.value().explain_analyze.find("NestedLoopJoin"),
              std::string::npos);
    EXPECT_NE(cross_mb.value().explain_analyze.find("actual rows=1806 "),
              std::string::npos);

    // Zero-column pruned join input (`SELECT COUNT(*) FROM lhs CROSS JOIN rhs`
    // prunes ALL columns from both `lhs` and `rhs`!).
    auto zero_col_cross =
        RunJoinQuery(db.get(), "SELECT COUNT(*) FROM lhs CROSS JOIN rhs");
    ASSERT_TRUE(zero_col_cross.ok()) << zero_col_cross.status().message();
    ASSERT_EQ(zero_col_cross.value().rows.size(), 1u);
    EXPECT_EQ(zero_col_cross.value().rows[0][0].GetInt8(), 42 * 43);

    // One-sided 0-column pruned CROSS JOIN (`SELECT rhs.id FROM lhs CROSS JOIN rhs`).
    auto one_side_zero =
        RunJoinQuery(db.get(), "SELECT rhs.id FROM lhs CROSS JOIN rhs");
    ASSERT_TRUE(one_side_zero.ok()) << one_side_zero.status().message();
    EXPECT_EQ(one_side_zero.value().rows.size(), 42u * 43u);

    // Multi-batch unmatched build-side pass (> 1024 unmatched build rows):
    // `m1` (1500 rows) is chosen as build (`build_outer == true`), expression
    // equi-key `m1.id = -m2.id - 1` yields 0 matches in O(N), and
    // `HashJoinUnmatchedSource` emits 1500 NULL-padded rows across 2 batches
    // (1024 + 476).
    auto multi_unmatched = RunJoinQuery(
        db.get(),
        "SELECT m1.id, m2.id FROM many_rows m1 LEFT JOIN many_rows m2 "
        "ON m1.id = -m2.id - 1");
    ASSERT_TRUE(multi_unmatched.ok()) << multi_unmatched.status().message();
    ASSERT_EQ(multi_unmatched.value().rows.size(), 1500u);
    EXPECT_TRUE(multi_unmatched.value().rows[0][1].IsNull());
    EXPECT_TRUE(multi_unmatched.value().rows[1499][1].IsNull());
  }
}
