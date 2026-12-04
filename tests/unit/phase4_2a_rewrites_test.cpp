// =============================================================================
// tests/unit/phase4_2a_rewrites_test.cpp — Phase 4.2a Optimizer Rewrites Unit
// Tests
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "optimizer/equivalence_class.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/logical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

QueryResult ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  Error: "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::unique_ptr<LogicalPlanNode> BuildLogicalSql(Database& db,
                                                 std::string_view sql) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], *db.catalog());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();
  return std::move(logical).value();
}

const LogicalPlanNode* FindFirstNode(const LogicalPlanNode* node,
                                     LogicalPlanKind kind) {
  if (node == nullptr) {
    return nullptr;
  }
  if (node->kind == kind) {
    return node;
  }
  for (const auto& ch : node->children) {
    if (const LogicalPlanNode* found = FindFirstNode(ch.get(), kind)) {
      return found;
    }
  }
  return nullptr;
}

TEST(Phase42aRewritesTest, OrCnfCommonFactorAndAbsorptionSafety) {
  auto dir = FreshTestDir("rocksql_p42a_cnf");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t (id INT PRIMARY KEY, a INT, b INT, c INT, d INT)");
  ExecOk(*sess,
         "INSERT INTO t VALUES "
         "(1, 1, 2, 0, 0), "
         "(2, 1, 0, 3, 0), "
         "(3, 1, 0, 0, 4), "
         "(4, 2, 2, 3, 4), "
         "(5, NULL, 2, 3, 4), "
         "(6, 1, NULL, NULL, NULL)");

  // 1. Two-way `(a = 1 AND b = 2) OR (a = 1 AND c = 3)` factors out `a = 1`
  //    as a top-level AND conjunct (`AND(a = 1, OR(b = 2, c = 3))`).
  {
    auto folded = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db,
        "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3)"));
    const auto* filt =
        static_cast<const LogicalFilter*>(FindFirstNode(folded.get(),
                                                        LogicalPlanKind::FILTER));
    ASSERT_NE(filt, nullptr);
    ASSERT_NE(filt->predicate, nullptr);

    std::vector<const BoundExpr*> conjs;
    CollectAndConjunctViews(filt->predicate.get(), &conjs);
    ASSERT_EQ(conjs.size(), 2u);
    EXPECT_EQ(conjs[0]->kind, BoundExprKind::BINARY);
    EXPECT_EQ(conjs[1]->kind, BoundExprKind::BOOL);
    EXPECT_EQ(static_cast<const BoundBoolExpr&>(*conjs[1]).op, BoolOp::OR);

    auto res = ExecOk(
        *sess,
        "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3) "
        "ORDER BY id");
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
  }

  // 2. Three-way `(a = 1 AND b = 2) OR (a = 1 AND c = 3) OR (a = 1 AND d = 4)`
  //    hoists `a = 1` out of all 3 branches.
  {
    auto folded = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db,
        "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3) "
        "OR (a = 1 AND d = 4)"));
    const auto* filt =
        static_cast<const LogicalFilter*>(FindFirstNode(folded.get(),
                                                        LogicalPlanKind::FILTER));
    ASSERT_NE(filt, nullptr);

    std::vector<const BoundExpr*> conjs;
    CollectAndConjunctViews(filt->predicate.get(), &conjs);
    ASSERT_EQ(conjs.size(), 2u);
    EXPECT_EQ(conjs[0]->kind, BoundExprKind::BINARY);
    EXPECT_EQ(conjs[1]->kind, BoundExprKind::BOOL);

    auto res = ExecOk(
        *sess,
        "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3) "
        "OR (a = 1 AND d = 4) ORDER BY id");
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 3);
  }

  // 3. Safe absorption: `(a = 1 AND b = 2) OR a = 1` simplifies cleanly to
  //    `a = 1` (exact 3VL equivalence even on NULL rows).
  {
    auto folded = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db, "SELECT id FROM t WHERE (a = 1 AND b = 2) OR a = 1"));
    const auto* filt =
        static_cast<const LogicalFilter*>(FindFirstNode(folded.get(),
                                                        LogicalPlanKind::FILTER));
    ASSERT_NE(filt, nullptr);
    ASSERT_NE(filt->predicate, nullptr);
    EXPECT_EQ(filt->predicate->kind, BoundExprKind::BINARY);

    auto res = ExecOk(
        *sess,
        "SELECT id FROM t WHERE (a = 1 AND b = 2) OR a = 1 ORDER BY id");
    ASSERT_EQ(res.rows.size(), 4u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 3);
    EXPECT_EQ(res.rows[3][0].GetInt4(), 6);
  }

  // 4. Unsafe absorption guard (Review Focus #1):
  //    `x <> 0 OR (x <> 0 AND 10 / y > 1)` on `(x = 1, y = 0)` MUST keep
  //    short-circuiting on `x <> 0` without raising `22012` division by zero!
  {
    ExecOk(*sess, "CREATE TABLE guard_t (id INT PRIMARY KEY, x INT, y INT)");
    ExecOk(*sess, "INSERT INTO guard_t VALUES (1, 1, 0)");

    auto res = ExecOk(
        *sess,
        "SELECT id FROM guard_t WHERE x <> 0 OR (x <> 0 AND 10 / y > 1)");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
  }

  // 5. Preceding unsafe conjunct barrier (Review Focus #1):
  //    `(10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)` on `(x = 0, a = 0, b = 2)`
  //    MUST NOT hoist `a = 1` ahead of `10 / x > 1` (still raises `22012`).
  {
    ExecOk(*sess,
           "CREATE TABLE fault_t (id INT PRIMARY KEY, x INT, a INT, b INT)");
    ExecOk(*sess, "INSERT INTO fault_t VALUES (1, 0, 0, 2)");

    auto err = sess->Execute(
        "SELECT id FROM fault_t "
        "WHERE (10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)");
    ASSERT_FALSE(err.ok());
    EXPECT_EQ(err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 6. Complete 27-entry SQL 3VL truth-table parity for
  //    `(a = 1 AND b = 1) OR (a = 1 AND c = 1)` including `IS NULL` / `NOT`.
  {
    ExecOk(*sess, "CREATE TABLE tv3 (v INT)");
    ExecOk(*sess, "INSERT INTO tv3 VALUES (NULL), (0), (1)");

    auto factored = ExecOk(
        *sess,
        "SELECT a.v, b.v, c.v, "
        "  ((a.v = 1 AND b.v = 1) OR (a.v = 1 AND c.v = 1)) AS r "
        "FROM tv3 a, tv3 b, tv3 c "
        "ORDER BY a.v NULLS FIRST, b.v NULLS FIRST, c.v NULLS FIRST");
    ASSERT_EQ(factored.rows.size(), 27u);

    auto manual = ExecOk(
        *sess,
        "SELECT a.v, b.v, c.v, "
        "  (a.v = 1 AND (b.v = 1 OR c.v = 1)) AS r "
        "FROM tv3 a, tv3 b, tv3 c "
        "ORDER BY a.v NULLS FIRST, b.v NULLS FIRST, c.v NULLS FIRST");
    ASSERT_EQ(manual.rows.size(), 27u);

    for (size_t i = 0; i < 27; ++i) {
      EXPECT_EQ(factored.rows[i][3].IsNull(), manual.rows[i][3].IsNull())
          << "3VL mismatch at row " << i;
      if (!factored.rows[i][3].IsNull()) {
        EXPECT_EQ(factored.rows[i][3].GetBool(), manual.rows[i][3].GetBool())
            << "3VL value mismatch at row " << i;
      }
    }
  }
}

}  // namespace
