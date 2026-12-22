// =============================================================================
// Unit tests for RockSQL
//   Sound 3VL Null-Rejection Analysis & EquivalenceClassSet Union-Find
// =============================================================================

#include <gtest/gtest.h>

#include <ankerl/unordered_dense.h>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/analysis/equivalence_class.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/planner.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshEcDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

// Walks a logical plan looking for the top-level `LogicalFilter` above a join
// and returns `(predicate_ptr, right_table_bindings)`.
struct BoundWhereContext {
  std::unique_ptr<LogicalPlanNode> plan;
  const BoundExpr* where_pred = nullptr;
  ankerl::unordered_dense::set<ColumnBinding> right_bindings;
};

BoundWhereContext BindWhereOverLeftJoin(const Catalog& catalog,
                                        const std::string& where_sql) {
  const std::string sql =
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE " + where_sql;
  auto stmts = Parser::Parse(sql);
  EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
  auto bound = Binder::Bind(*stmts.value()[0], catalog.View());
  EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();

  BoundWhereContext ctx;
  ctx.plan = std::move(logical).value();

  // Plan shape: Projection -> Filter -> Join(Get(a), Get(b))
  const LogicalPlanNode* cur = ctx.plan.get();
  while (cur != nullptr && cur->kind != LogicalPlanKind::FILTER) {
    cur = cur->children.empty() ? nullptr : cur->children[0].get();
  }
  EXPECT_NE(cur, nullptr) << "Expected LogicalFilter for: " << where_sql;
  if (cur != nullptr) {
    const auto& filter = static_cast<const LogicalFilter&>(*cur);
    ctx.where_pred = filter.predicate.get();

    const LogicalPlanNode* join_node =
        filter.children.empty() ? nullptr : filter.children[0].get();
    EXPECT_NE(join_node, nullptr);
    if (join_node != nullptr && join_node->kind == LogicalPlanKind::JOIN &&
        join_node->children.size() >= 2) {
      for (const ColumnBinding& cb : join_node->children[1]->bindings) {
        ctx.right_bindings.insert(cb);
      }
    }
  }
  return ctx;
}

// =============================================================================
// 1. Exhaustive 3VL Null-Rejection Truth-Table Tests (on Real Bound ASTs)
// =============================================================================

TEST(EcOuterJoinUnitTest, NullRejectionExact3vlTruthTable) {
  const auto dir = FreshEcDir("rocksql_p3_2a_null_reject_unit");
  auto engine = RocksEngine::Open(dir.string()).value();
  auto catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();

  ASSERT_TRUE(test_helpers::TestCreateTable(
                  catalog.get(), engine.get(),
                  CreateTableRequest(
                      "public", "a",
                      {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
                       ColumnDef{1, "x", LogicalType{TypeId::INT4}, true}},
                      {"id"}))
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateTable(
                  catalog.get(), engine.get(),
                  CreateTableRequest(
                      "public", "b",
                      {ColumnDef{0, "aid", LogicalType{TypeId::INT4}, false},
                       ColumnDef{1, "x", LogicalType{TypeId::INT4}, true},
                       ColumnDef{2, "s", LogicalType{TypeId::TEXT}, true}},
                      {"aid"}))
                  .ok());

  // --- Positive null-rejecting predicates (MUST return `RejectsNulls == true`) ---
  const std::vector<std::string> must_reject = {
      "b.x = 5",
      "b.x <> 5",
      "b.x < 5",
      "b.x <= 5",
      "b.x > 5",
      "b.x >= 5",
      "b.x IS NOT NULL",
      "NOT (b.x IS NULL)",
      "a.x = 1 AND b.x = 2",
      "b.x = 1 OR b.x = 2",
      "b.x BETWEEN 1 AND 10",
      "5 BETWEEN b.x AND 10",
      "b.x IN (1, 2, 3)",
      "b.x NOT IN (1, 2, 3)",
      "abs(b.x) > 0",
      "lower(b.s) = 'abc'",
      "length(b.s) = 3",
      "CAST(b.x AS BIGINT) = 1",
      "b.s LIKE 'abc%'",
  };
  for (const std::string& expr_sql : must_reject) {
    BoundWhereContext ctx = BindWhereOverLeftJoin(*catalog, expr_sql);
    ASSERT_NE(ctx.where_pred, nullptr) << expr_sql;
    EXPECT_TRUE(RejectsNulls(*ctx.where_pred, ctx.right_bindings))
        << "Expected RejectsNulls == true for: " << expr_sql;
  }

  // Verify `IsGuaranteedNullWhenNull` distinguishes strict NULL-returning
  // predicates (`b.x = 5`) from FALSE-returning predicates (`b.x IS NOT NULL`).
  {
    BoundWhereContext eq_ctx = BindWhereOverLeftJoin(*catalog, "b.x = 5");
    ASSERT_NE(eq_ctx.where_pred, nullptr);
    EXPECT_TRUE(
        IsGuaranteedNullWhenNull(*eq_ctx.where_pred, eq_ctx.right_bindings));

    BoundWhereContext inn_ctx =
        BindWhereOverLeftJoin(*catalog, "b.x IS NOT NULL");
    ASSERT_NE(inn_ctx.where_pred, nullptr);
    EXPECT_FALSE(
        IsGuaranteedNullWhenNull(*inn_ctx.where_pred, inn_ctx.right_bindings));
    EXPECT_TRUE(RejectsNulls(*inn_ctx.where_pred, inn_ctx.right_bindings));
  }

  // --- Negative (NON-null-rejecting) 3VL predicates (MUST return `false`) ---
  const std::vector<std::string> must_not_reject = {
      "b.x IS NULL",
      "NOT (b.x IS NOT NULL)",
      "b.x IS DISTINCT FROM 1",
      "b.x IS NOT DISTINCT FROM NULL",
      "b.x = 1 OR a.x = 2",
      "COALESCE(b.x, 0) = 0",
      "NULLIF(1, b.x) = 1",
      "CONCAT(b.s, 'x') = 'x'",
      "CONCAT_WS(',', b.s, 'x') = 'x'",
      "GREATEST(b.x, 5) = 5",
      "LEAST(b.x, 5) = 5",
      // Tricky 3VL: `5 >= NULL AND 5 <= 3` is FALSE, so `NOT FALSE` is TRUE!
      "NOT (5 BETWEEN b.x AND 3)",
      // Empty array `ALL` yields TRUE even for NULL!
      "b.x = ALL(ARRAY[]::INT[])",
      "CASE WHEN b.x IS NULL THEN 1 ELSE b.x END = 1",
  };
  for (const std::string& expr_sql : must_not_reject) {
    BoundWhereContext ctx = BindWhereOverLeftJoin(*catalog, expr_sql);
    ASSERT_NE(ctx.where_pred, nullptr) << expr_sql;
    EXPECT_FALSE(RejectsNulls(*ctx.where_pred, ctx.right_bindings))
        << "Expected RejectsNulls == false for: " << expr_sql;
  }

  catalog.reset();
  engine.reset();
  std::filesystem::remove_all(dir);
}

// =============================================================================
// 2. EquivalenceClassSet Union-Find, Exact Type Identity & Contradictions
// =============================================================================

TEST(EcOuterJoinUnitTest,
     EquivalenceClassSetTransitivityTypeIsolationAndContradictions) {
  EquivalenceClassSet ec;

  const ColumnBinding a{1, 0};
  const ColumnBinding b{2, 0};
  const ColumnBinding c{3, 0};
  const ColumnBinding d_i8{4, 0};
  const ColumnBinding n_s2{5, 0};
  const ColumnBinding n_s4{6, 0};

  // Transitive chain `a = b`, `b = c`, `a = 42`.
  EXPECT_TRUE(ec.AddColumnEquality(a, LogicalType{TypeId::INT4}, "a.k", b,
                                   LogicalType{TypeId::INT4}, "b.k"));
  EXPECT_TRUE(ec.AddColumnEquality(b, LogicalType{TypeId::INT4}, "b.k", c,
                                   LogicalType{TypeId::INT4}, "c.k"));
  EXPECT_TRUE(ec.AddConstantEquality(a, LogicalType{TypeId::INT4}, "a.k",
                                     Value::MakeInt4(42)));

  EXPECT_TRUE(ec.AreEquivalent(a, c));
  EXPECT_FALSE(ec.HasAnyContradiction());

  const auto cid = ec.FindClassId(c);
  ASSERT_TRUE(cid.has_value());
  const EquivalenceClass* cls = ec.GetClass(*cid);
  ASSERT_NE(cls, nullptr);
  ASSERT_EQ(cls->constants.size(), 1u);
  EXPECT_EQ(cls->constants[0], Value::MakeInt4(42));

  // Redundant identical constant `c = 42` does NOT cause contradiction.
  EXPECT_TRUE(ec.AddConstantEquality(c, LogicalType{TypeId::INT4}, "c.k",
                                     Value::MakeInt4(42)));
  EXPECT_FALSE(ec.HasAnyContradiction());

  // NULL constants are ignored and never pinned or marked contradictory.
  EXPECT_FALSE(ec.AddConstantEquality(c, LogicalType{TypeId::INT4}, "c.k",
                                      Value::Null(TypeId::INT4)));
  EXPECT_FALSE(ec.HasAnyContradiction());

  // Strict exact-type invariant: INT4 vs INT8 and NUMERIC(10,2) vs
  // NUMERIC(10,4) MUST NOT merge!
  EXPECT_FALSE(ec.AddColumnEquality(a, LogicalType{TypeId::INT4}, "a.k", d_i8,
                                    LogicalType{TypeId::INT8}, "d.k"));
  EXPECT_FALSE(ec.AreEquivalent(a, d_i8));

  EXPECT_FALSE(ec.AddColumnEquality(n_s2, LogicalType::Numeric(10, 2), "n2",
                                    n_s4, LogicalType::Numeric(10, 4), "n4"));
  EXPECT_FALSE(ec.AreEquivalent(n_s2, n_s4));

  // Conflicting constant on any transitive member (`c = 99`) triggers
  // contradiction immediately.
  EXPECT_TRUE(ec.AddConstantEquality(c, LogicalType{TypeId::INT4}, "c.k",
                                     Value::MakeInt4(99)));
  EXPECT_TRUE(ec.HasAnyContradiction());
}

}  // namespace
}  // namespace rocksql
