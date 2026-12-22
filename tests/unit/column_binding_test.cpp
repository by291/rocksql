// =============================================================================
// tests/unit/column_binding_test.cpp — ColumnBinding IR, Binder & Lowering Tests
// =============================================================================
//
// Verifies the stable `ColumnBinding` architecture across:
//   - `ColumnBinding` primitive, `AllocateTableIndex()`, and `std::hash`
//   - Fail-fast `kInvalidSlot` guard when un-lowered logical column refs hit
//     `ExpressionExecutor`
//   - Scoped `TableIndexEnv` alpha-equivalence in `BoundExprEquals` /
//     `BoundSelectEquals`
// =============================================================================

#include <gtest/gtest.h>

#include <ankerl/unordered_dense.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "function/function_registry.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"

namespace rocksql {
namespace {

// Lightweight temporary RocksEngine + Catalog test fixture with standard
// tables `t(id INT4 PK, val TEXT)`, `u(id INT4 PK, v INT4)`, and keyless
// `keyless_t(val INT4)` for Binder/Planner/Optimizer ColumnBinding tests.
struct ColumnBindingTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<Catalog> catalog;

  explicit ColumnBindingTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() /
            ("rocksql_cb_test_" + name)) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();

    EXPECT_TRUE(
        test_helpers::TestCreateTable(catalog.get(), engine.get(),
                                      {"public",
                                       "t",
                                       {{0, "id", {TypeId::INT4}, false},
                                        {1, "val", {TypeId::TEXT}, true}},
                                       {"id"},
                                       false})
            .ok());
    EXPECT_TRUE(
        test_helpers::TestCreateTable(
            catalog.get(), engine.get(),
            {"public",
             "u",
             {{0, "id", {TypeId::INT4}, false}, {1, "v", {TypeId::INT4}, true}},
             {"id"},
             false})
            .ok());
    EXPECT_TRUE(
        test_helpers::TestCreateTable(catalog.get(), engine.get(),
                                      {"public",
                                       "keyless_t",
                                       {{0, "val", {TypeId::INT4}, true}},
                                       {},
                                       false})
            .ok());
  }

  ~ColumnBindingTestEnv() {
    catalog.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  Result<std::unique_ptr<BoundStatement>> BindSql(std::string_view sql) const {
    auto parsed = Parser::Parse(sql);
    if (!parsed.ok()) {
      return parsed.status();
    }
    return Binder::Bind(*parsed.value()[0], catalog->View());
  }
};

TEST(ColumnBindingTest, AllocatorAndHash) {
  const uint64_t t1 = AllocateTableIndex();
  const uint64_t t2 = AllocateTableIndex();

  EXPECT_GE(t1, 1u);
  EXPECT_GT(t2, t1);

  const ColumnBinding invalid{};
  EXPECT_FALSE(invalid.IsValid());

  const ColumnBinding b1{t1, 0};
  const ColumnBinding b2{t1, 1};
  const ColumnBinding b3{t2, 0};

  EXPECT_TRUE(b1.IsValid());
  EXPECT_EQ(b1, (ColumnBinding{t1, 0}));
  EXPECT_NE(b1, b2);
  EXPECT_LT(b1, b2);
  EXPECT_LT(b2, b3);

  ankerl::unordered_dense::set<ColumnBinding> seen;
  EXPECT_TRUE(seen.insert(b1).second);
  EXPECT_FALSE(seen.insert(ColumnBinding{t1, 0}).second);
  EXPECT_TRUE(seen.insert(b2).second);
  EXPECT_TRUE(seen.insert(b3).second);
  EXPECT_EQ(seen.size(), 3u);
}

TEST(ColumnBindingTest, LogicalRefFailsFastInExpressionExecutor) {
  // Construct a purely logical column reference with valid `ColumnBinding` and
  // no physical slot resolved yet (`kInvalidSlot`).
  const BoundColumnRefExpr logical_ref(ColumnBinding{10, 0},
                                       LogicalType{TypeId::INT4}, "a");

  EXPECT_TRUE(logical_ref.binding.IsValid());
  EXPECT_EQ(logical_ref.col_idx, BoundColumnRefExpr::kInvalidSlot);

  // Build a valid 1-column DataChunk and evaluate a `PhysicalColumnRefExpr`
  // carrying `kInvalidSlot` so only the sentinel/out-of-bounds slot guard
  // rejects evaluation (never silently reading physical slot 0).
  const PhysicalColumnRefExpr invalid_phys_ref(BoundColumnRefExpr::kInvalidSlot,
                                               LogicalType{TypeId::INT4});
  DataChunk chunk;
  const std::vector<LogicalType> types{LogicalType{TypeId::INT4}};
  chunk.Initialize(types, /*capacity=*/1);
  chunk.data(0).SetInt4(0, 42);
  chunk.SetCardinality(1);

  Vector out(LogicalType{TypeId::INT4}, 1);
  const Status st = ExpressionExecutor::Evaluate(invalid_phys_ref, chunk, &out);

  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(ColumnBindingTest, BoundExprEqualsBindingAndAlphaEquivalence) {
  const LogicalType int4{TypeId::INT4};

  const BoundColumnRefExpr ref_a(ColumnBinding{10, 0}, int4, "a");
  const BoundColumnRefExpr ref_a_same(ColumnBinding{10, 0}, int4, "alias_a");
  const BoundColumnRefExpr ref_b(ColumnBinding{11, 0}, int4, "b");
  const BoundColumnRefExpr phys_zero(uint32_t{0}, int4, "a");

  // Free logical bindings must compare strictly by `(table_index, column_index)`.
  EXPECT_TRUE(BoundExprEquals(ref_a, ref_a_same));
  EXPECT_FALSE(BoundExprEquals(ref_a, ref_b));
  EXPECT_FALSE(BoundExprEquals(ref_a, phys_zero));

  // Physical-only refs continue to compare by `col_idx`.
  const BoundColumnRefExpr phys_zero_2(uint32_t{0}, int4, "x");
  const BoundColumnRefExpr phys_one(uint32_t{1}, int4, "y");
  EXPECT_TRUE(BoundExprEquals(phys_zero, phys_zero_2));
  EXPECT_FALSE(BoundExprEquals(phys_zero, phys_one));

  // Outer column refs compare both `outer_depth` and `binding`.
  const BoundOuterColRefExpr outer_1(1, ColumnBinding{10, 2}, int4, "c");
  const BoundOuterColRefExpr outer_1_same(1, ColumnBinding{10, 2}, int4, "c2");
  const BoundOuterColRefExpr outer_2(2, ColumnBinding{10, 2}, int4, "c");
  const BoundOuterColRefExpr outer_diff(1, ColumnBinding{11, 2}, int4, "c");

  EXPECT_TRUE(BoundExprEquals(outer_1, outer_1_same));
  EXPECT_FALSE(BoundExprEquals(outer_1, outer_2));
  EXPECT_FALSE(BoundExprEquals(outer_1, outer_diff));

  // Lowered constructors and `Clone()` preserve both logical binding and
  // resolved physical slot metadata.
  const BoundColumnRefExpr lowered_ref(ColumnBinding{10, 2}, uint32_t{1}, int4,
                                       "c");
  auto cloned_ref_base = lowered_ref.Clone();
  const auto& cloned_ref =
      static_cast<const BoundColumnRefExpr&>(*cloned_ref_base);
  EXPECT_EQ(cloned_ref.binding, (ColumnBinding{10, 2}));
  EXPECT_EQ(cloned_ref.col_idx, 1u);

  const BoundOuterColRefExpr lowered_outer(2, ColumnBinding{10, 3}, uint32_t{0},
                                           int4, "d");
  auto cloned_outer_base = lowered_outer.Clone();
  const auto& cloned_outer =
      static_cast<const BoundOuterColRefExpr&>(*cloned_outer_base);
  EXPECT_EQ(cloned_outer.outer_depth, 2u);
  EXPECT_EQ(cloned_outer.binding, (ColumnBinding{10, 3}));
  EXPECT_EQ(cloned_outer.outer_col_idx, 0u);
}

TEST(ColumnBindingTest, BinderAssignsUniqueTableIndicesAndBindings) {
  ColumnBindingTestEnv env("binder_join");

  auto bound_res =
      env.BindSql("SELECT a.id, b.val FROM t a JOIN t b ON a.id = b.id");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();

  const auto& sel = static_cast<const BoundSelect&>(*bound_res.value());
  ASSERT_NE(sel.from_ref, nullptr);
  ASSERT_EQ(sel.from_ref->kind, BoundTableRefKind::JOIN);

  const auto& join = static_cast<const BoundJoinRef&>(*sel.from_ref);
  ASSERT_EQ(join.left->kind, BoundTableRefKind::BASE_TABLE);
  ASSERT_EQ(join.right->kind, BoundTableRefKind::BASE_TABLE);

  const uint64_t a_idx =
      static_cast<const BoundBaseTableRef&>(*join.left).table_index;
  const uint64_t b_idx =
      static_cast<const BoundBaseTableRef&>(*join.right).table_index;
  EXPECT_GE(a_idx, 1u);
  EXPECT_GE(b_idx, 1u);
  EXPECT_NE(a_idx, b_idx);

  ASSERT_EQ(sel.select_list.size(), 2u);
  const auto& item0 =
      static_cast<const BoundColumnRefExpr&>(*sel.select_list[0].expr);
  const auto& item1 =
      static_cast<const BoundColumnRefExpr&>(*sel.select_list[1].expr);
  EXPECT_EQ(item0.binding, (ColumnBinding{a_idx, 0}));
  EXPECT_EQ(item1.binding, (ColumnBinding{b_idx, 1}));

  ASSERT_EQ(join.condition->kind, BoundExprKind::BINARY);
  const auto& on_eq = static_cast<const BoundBinaryExpr&>(*join.condition);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*on_eq.left).binding,
            (ColumnBinding{a_idx, 0}));
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*on_eq.right).binding,
            (ColumnBinding{b_idx, 0}));
}

TEST(ColumnBindingTest, BinderSelfJoinedCteGetsDistinctTableIndices) {
  ColumnBindingTestEnv env("binder_cte");

  // Default multi-ref CTE binds to shared `BoundCteDef` with two
  // `BoundCteScanRef` leaves carrying distinct `table_index`es.
  auto bound_res = env.BindSql(
      "WITH c AS (SELECT id FROM t) "
      "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();

  const auto& sel = static_cast<const BoundSelect&>(*bound_res.value());
  ASSERT_EQ(sel.ctes.size(), 1u);
  EXPECT_EQ(sel.ctes[0]->ref_count, 2u);

  const auto& join = static_cast<const BoundJoinRef&>(*sel.from_ref);
  ASSERT_EQ(join.left->kind, BoundTableRefKind::CTE_SCAN);
  ASSERT_EQ(join.right->kind, BoundTableRefKind::CTE_SCAN);
  const auto& c1 = static_cast<const BoundCteScanRef&>(*join.left);
  const auto& c2 = static_cast<const BoundCteScanRef&>(*join.right);

  EXPECT_EQ(c1.cte_id, sel.ctes[0]->cte_id);
  EXPECT_EQ(c2.cte_id, sel.ctes[0]->cte_id);
  EXPECT_NE(c1.table_index, c2.table_index);

  EXPECT_EQ(
      static_cast<const BoundColumnRefExpr&>(*sel.select_list[0].expr).binding,
      (ColumnBinding{c1.table_index, 0}));
  EXPECT_EQ(
      static_cast<const BoundColumnRefExpr&>(*sel.select_list[1].expr).binding,
      (ColumnBinding{c2.table_index, 0}));

  // Explicit `AS NOT MATERIALIZED` forces fresh inlining into two distinct
  // `BoundSubqueryTableRef` trees with 4 distinct `table_index`es.
  auto inlined_res = env.BindSql(
      "WITH c AS NOT MATERIALIZED (SELECT id FROM t) "
      "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id");
  ASSERT_TRUE(inlined_res.ok()) << inlined_res.status().message();

  const auto& isel = static_cast<const BoundSelect&>(*inlined_res.value());
  const auto& ijoin = static_cast<const BoundJoinRef&>(*isel.from_ref);
  ASSERT_EQ(ijoin.left->kind, BoundTableRefKind::SUBQUERY);
  ASSERT_EQ(ijoin.right->kind, BoundTableRefKind::SUBQUERY);
  const auto& ic1 = static_cast<const BoundSubqueryTableRef&>(*ijoin.left);
  const auto& ic2 = static_cast<const BoundSubqueryTableRef&>(*ijoin.right);
  const auto& ic1_inner_t =
      static_cast<const BoundBaseTableRef&>(*ic1.subquery->from_ref);
  const auto& ic2_inner_t =
      static_cast<const BoundBaseTableRef&>(*ic2.subquery->from_ref);

  ankerl::unordered_dense::set<uint64_t> indices{
      ic1.table_index,
      ic2.table_index,
      ic1_inner_t.table_index,
      ic2_inner_t.table_index,
  };
  EXPECT_EQ(indices.size(), 4u);
}

TEST(ColumnBindingTest, BinderUnionValuesAndDmlAssignTableIndices) {
  ColumnBindingTestEnv env("binder_union_dml");

  // UNION with ORDER BY output column.
  auto union_res =
      env.BindSql("SELECT id FROM t UNION ALL SELECT id FROM u ORDER BY 1");
  ASSERT_TRUE(union_res.ok()) << union_res.status().message();
  const auto& union_sel = static_cast<const BoundSelect&>(*union_res.value());
  EXPECT_NE(union_sel.output_table_index, ColumnBinding::kInvalidTableIndex);
  EXPECT_EQ(
      static_cast<const BoundColumnRefExpr&>(*union_sel.select_list[0].expr)
          .binding,
      (ColumnBinding{union_sel.output_table_index, 0}));
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*union_sel.order_by[0].expr)
                .binding,
            (ColumnBinding{union_sel.output_table_index, 0}));

  // Standalone VALUES with ORDER BY.
  auto values_res = env.BindSql("VALUES (1, 'a'), (2, 'b') ORDER BY 1");
  ASSERT_TRUE(values_res.ok()) << values_res.status().message();
  const auto& values_sel = static_cast<const BoundSelect&>(*values_res.value());
  EXPECT_NE(values_sel.output_table_index, ColumnBinding::kInvalidTableIndex);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*values_sel.order_by[0].expr)
                .binding,
            (ColumnBinding{values_sel.output_table_index, 0}));

  // UPDATE / DELETE / SELECT FOR UPDATE.
  auto upd_res = env.BindSql("UPDATE t SET val = 'x' WHERE id = 1");
  ASSERT_TRUE(upd_res.ok()) << upd_res.status().message();
  const auto& upd = static_cast<const BoundUpdate&>(*upd_res.value());
  EXPECT_NE(upd.table_index, ColumnBinding::kInvalidTableIndex);
  const auto& upd_eq = static_cast<const BoundBinaryExpr&>(*upd.where_expr);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*upd_eq.left).binding,
            (ColumnBinding{upd.table_index, 0}));

  auto del_res = env.BindSql("DELETE FROM t WHERE id = 2");
  ASSERT_TRUE(del_res.ok()) << del_res.status().message();
  const auto& del = static_cast<const BoundDelete&>(*del_res.value());
  EXPECT_NE(del.table_index, ColumnBinding::kInvalidTableIndex);
  const auto& del_eq = static_cast<const BoundBinaryExpr&>(*del.where_expr);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*del_eq.left).binding,
            (ColumnBinding{del.table_index, 0}));

  auto lock_res = env.BindSql("SELECT val FROM keyless_t FOR UPDATE");
  ASSERT_TRUE(lock_res.ok()) << lock_res.status().message();
  const auto& lock_sel = static_cast<const BoundSelect&>(*lock_res.value());
  ASSERT_EQ(lock_sel.row_locks.size(), 1u);
  const uint64_t k_idx =
      static_cast<const BoundBaseTableRef&>(*lock_sel.from_ref).table_index;
  EXPECT_EQ(lock_sel.row_locks[0].table_index, k_idx);
}

TEST(ColumnBindingTest, BinderCorrelatedSubqueryOuterBindings) {
  ColumnBindingTestEnv env("binder_corr");

  auto bound_res = env.BindSql(
      "SELECT t.id FROM t "
      "WHERE EXISTS ("
      "  SELECT 1 FROM u "
      "  WHERE EXISTS (SELECT 1 FROM keyless_t k WHERE k.val = t.id AND u.v = "
      "k.val)"
      ")");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();

  const auto& outer_sel = static_cast<const BoundSelect&>(*bound_res.value());
  const uint64_t t_idx =
      static_cast<const BoundBaseTableRef&>(*outer_sel.from_ref).table_index;

  const auto& sub1 =
      static_cast<const BoundSubqueryExpr&>(*outer_sel.where_expr);
  EXPECT_TRUE(sub1.is_correlated);
  ASSERT_EQ(sub1.outer_col_bindings.size(), 1u);
  EXPECT_EQ(sub1.outer_col_bindings[0], (ColumnBinding{t_idx, 0}));

  const uint64_t u_idx =
      static_cast<const BoundBaseTableRef&>(*sub1.subquery->from_ref)
          .table_index;
  const auto& sub2 =
      static_cast<const BoundSubqueryExpr&>(*sub1.subquery->where_expr);
  EXPECT_TRUE(sub2.is_correlated);
  ASSERT_EQ(sub2.outer_col_bindings.size(), 1u);
  EXPECT_EQ(sub2.outer_col_bindings[0], (ColumnBinding{u_idx, 1}));
}

TEST(ColumnBindingTest, BinderRepeatedSubqueryAlphaEquivalence) {
  ColumnBindingTestEnv env("binder_alpha_eq");

  // Identical correlated scalar subquery in SELECT and GROUP BY must match
  // via scoped `TableIndexEnv` alpha-equivalence despite distinct inner
  // `table_index` allocations.
  auto grouped_res = env.BindSql(
      "SELECT (SELECT u.v FROM u WHERE u.id = t.id), COUNT(*) "
      "FROM t "
      "GROUP BY (SELECT u.v FROM u WHERE u.id = t.id)");
  EXPECT_TRUE(grouped_res.ok()) << grouped_res.status().message();

  // Identical uncorrelated scalar subquery in SELECT DISTINCT and ORDER BY.
  auto distinct_res = env.BindSql(
      "SELECT DISTINCT (SELECT MAX(v) FROM u) "
      "FROM t "
      "ORDER BY (SELECT MAX(v) FROM u)");
  EXPECT_TRUE(distinct_res.ok()) << distinct_res.status().message();

  // Identical correlated scalar subquery inside an aggregate repeated across
  // SELECT, HAVING, and ORDER BY must deduplicate into a single BoundAggExpr.
  auto agg_sub_res = env.BindSql(
      "SELECT SUM((SELECT u.v FROM u WHERE u.id = t.id)) "
      "FROM t "
      "HAVING SUM((SELECT u.v FROM u WHERE u.id = t.id)) > 0 "
      "ORDER BY SUM((SELECT u.v FROM u WHERE u.id = t.id))");
  ASSERT_TRUE(agg_sub_res.ok()) << agg_sub_res.status().message();
  const auto& agg_sel = static_cast<const BoundSelect&>(*agg_sub_res.value());
  EXPECT_EQ(agg_sel.aggregates.size(), 1u);

  // Subqueries referencing DIFFERENT outer tables (`t1.id` vs `t2.id`) have
  // distinct free outer `ColumnBinding`s and MUST NOT match (`42803`).
  auto mismatch_res = env.BindSql(
      "SELECT (SELECT u.v FROM u WHERE u.id = t1.id), COUNT(*) "
      "FROM t t1 JOIN t t2 ON t1.id = t2.id "
      "GROUP BY (SELECT u.v FROM u WHERE u.id = t2.id)");
  EXPECT_FALSE(mismatch_res.ok());
  EXPECT_EQ(mismatch_res.status().sql_state(), SqlState::GROUPING_ERROR);
}

// Recursively checks the global LogicalPlanNode invariants:
//   1. `node.bindings.size() == node.schema.size()`
//   2. Every `ColumnBinding` in `node.bindings` is valid.
//   3. Every local `BoundColumnRefExpr` referenced by an operator exists in its
//      direct child's `bindings` (or `left->bindings U right->bindings` for
//      `LogicalJoin`).
void AssertLogicalPlanBindingsInvariant(const LogicalPlanNode& node) {
  EXPECT_EQ(node.bindings.size(), node.schema.size());
  for (const ColumnBinding& b : node.bindings) {
    EXPECT_TRUE(b.IsValid());
  }

  for (const auto& child : node.children) {
    ASSERT_NE(child, nullptr);
    AssertLogicalPlanBindingsInvariant(*child);
  }

  auto make_set = [](const std::vector<ColumnBinding>& vec) {
    return ankerl::unordered_dense::set<ColumnBinding>(vec.begin(), vec.end());
  };

  auto check_expr =
      [&](const BoundExpr* expr,
          const ankerl::unordered_dense::set<ColumnBinding>& available) {
        if (expr == nullptr) {
          return;
        }
        ankerl::unordered_dense::set<ColumnBinding> refs;
        CollectReferencedBindings(expr, &refs);
        for (const ColumnBinding& b : refs) {
          EXPECT_TRUE(b.IsValid());
          EXPECT_TRUE(available.contains(b))
              << "missing binding (" << b.table_index << ", " << b.column_index
              << ")";
        }
      };

  switch (node.kind) {
    case LogicalPlanKind::FILTER: {
      const auto& f = static_cast<const LogicalFilter&>(node);
      check_expr(f.predicate.get(), make_set(f.children[0]->bindings));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const LogicalProjection&>(node);
      const auto avail = make_set(p.children[0]->bindings);
      for (const auto& e : p.expressions) {
        check_expr(e.get(), avail);
      }
      break;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      const auto avail = make_set(agg.children[0]->bindings);
      for (const auto& gb : agg.group_by) {
        check_expr(gb.get(), avail);
      }
      for (const auto& a : agg.aggregates) {
        check_expr(a.get(), avail);
      }
      break;
    }

    case LogicalPlanKind::SORT: {
      const auto& s = static_cast<const LogicalSort&>(node);
      const auto avail = make_set(s.children[0]->bindings);
      for (const auto& ob : s.order_by) {
        check_expr(ob.expr.get(), avail);
      }
      break;
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(node);
      auto avail = make_set(j.children[0]->bindings);
      avail.insert(j.children[1]->bindings.begin(),
                   j.children[1]->bindings.end());
      check_expr(j.condition.get(), avail);
      break;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const LogicalLockRows&>(node);
      const auto avail = make_set(lr.children[0]->bindings);
      for (const LogicalRowLockTarget& lt : lr.logical_targets) {
        for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
          EXPECT_TRUE(avail.contains(pk_b));
        }
      }
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& u = static_cast<const LogicalUpdate&>(node);
      const auto avail = make_set(u.children[0]->bindings);
      for (const auto& assign : u.assignments) {
        check_expr(assign.value.get(), avail);
      }
      check_expr(u.where_predicate.get(), avail);
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& d = static_cast<const LogicalDelete&>(node);
      check_expr(d.where_predicate.get(), make_set(d.children[0]->bindings));
      break;
    }

    default:
      break;
  }
}

TEST(ColumnBindingTest, LogicalPlanBindingsInvariant) {
  ColumnBindingTestEnv env("logical_plan_bindings");

  const std::vector<std::string_view> queries = {
      "SELECT id, val FROM t WHERE id > 1 ORDER BY val",
      "SELECT a.id, b.v FROM t a JOIN u b ON a.id = b.id WHERE b.v > 10",
      "SELECT t.id, COUNT(u.v) FROM t JOIN u ON t.id = u.id "
      "GROUP BY t.id HAVING COUNT(u.v) > 1 ORDER BY t.id DESC",
      "SELECT val FROM t ORDER BY id DESC",
      "SELECT id FROM t UNION ALL SELECT id FROM u ORDER BY 1",
      "VALUES (1, 'a'), (2, 'b') ORDER BY 1",
      "WITH c AS (SELECT id, val FROM t) SELECT c.val FROM c WHERE c.id = 1",
      "SELECT val FROM keyless_t WHERE val > 1 ORDER BY val LIMIT 1 FOR UPDATE",
      "UPDATE t SET val = 'ok' WHERE id = 1",
      "DELETE FROM t WHERE id = 2",
  };

  for (std::string_view sql : queries) {
    auto bound_res = env.BindSql(sql);
    ASSERT_TRUE(bound_res.ok()) << sql << ": " << bound_res.status().message();

    auto plan_res = Planner::CreateLogicalPlan(*bound_res.value());
    ASSERT_TRUE(plan_res.ok()) << sql << ": " << plan_res.status().message();
    AssertLogicalPlanBindingsInvariant(*plan_res.value());
  }
}

TEST(ColumnBindingTest, CostModelLogicalBindingSelectivity) {
  ColumnBindingTestEnv env("cost_model_bindings");

  auto tbl = env.catalog->GetTable("public", "u").value();
  TableStats stats;
  stats.table_id = tbl->table_id;
  stats.row_count = 1000;
  stats.column_stats.push_back(ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 1000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(1000)});
  stats.column_stats.push_back(ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(0),
                                           .max_val = Value::MakeInt4(100)});
  ASSERT_TRUE(env.catalog->UpdateTableStats(stats).ok());

  auto bound_res = env.BindSql("SELECT u.id FROM u WHERE u.v = 50");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();
  auto plan_res = Planner::CreateLogicalPlan(*bound_res.value());
  ASSERT_TRUE(plan_res.ok()) << plan_res.status().message();

  // Plan shape: Projection -> Filter(u.v = 50) -> Get(u).
  const auto& filter =
      static_cast<const LogicalFilter&>(*plan_res.value()->children[0]);
  const auto stat_map = CostModel::ResolveLogicalColumnStatMap(
      *filter.children[0], env.catalog->View());

  // `u.v` has ndv = 10 -> equality selectivity should be 1 / 10 = 0.1.
  const double sel =
      CostModel::EstimateLogicalSelectivity(filter.predicate.get(), stat_map);
  EXPECT_NEAR(sel, 0.1, 1e-6);
}

TEST(ColumnBindingTest, PhysicalPlanFailsFastOnUnresolvedBinding) {
  ColumnBindingTestEnv env("phys_unresolved");

  auto tbl = env.catalog->GetTable("public", "t").value();
  auto get =
      std::make_unique<LogicalGet>(tbl, std::vector<uint32_t>{0, 1},
                                   std::vector<ColumnSchema>{
                                       {"id", LogicalType{TypeId::INT4}},
                                       {"val", LogicalType{TypeId::TEXT}},
                                   },
                                   AllocateTableIndex());

  // Deliberately reference an unproduced `ColumnBinding{999999, 0}` inside a
  // `LogicalFilter` above `LogicalGet(t)`. Physical lowering MUST reject it
  // with `SqlState::INTERNAL_ERROR` instead of silently emitting a bad slot.
  auto dangling_pred = std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{999999, 0}, LogicalType{TypeId::BOOLEAN}, "dangling");
  auto filter =
      std::make_unique<LogicalFilter>(std::move(dangling_pred), std::move(get));

  OptimizerContext opt_ctx;
  opt_ctx.catalog = env.catalog->View();
  auto phys_res = Planner::CreatePhysicalPlan(*filter, opt_ctx);
  EXPECT_FALSE(phys_res.ok());
  EXPECT_EQ(phys_res.status().sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(ColumnBindingTest, PhysicalPlanFailsFastOnDuplicateOutputBinding) {
  ColumnBindingTestEnv env("phys_dup_binding");

  // Hand-build a logical producer emitting duplicate `ColumnBinding{42, 0}` in
  // two different output slots. `BuildSlotMap` MUST fail fast with
  // `SqlState::INTERNAL_ERROR` rather than silently overwriting the first slot.
  const ColumnBinding dup{42, 0};
  auto vals = std::make_unique<LogicalValues>(
      std::vector<ColumnSchema>{
          {"a", LogicalType{TypeId::INT4}},
          {"b", LogicalType{TypeId::INT4}},
      },
      std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
      AllocateTableIndex(), std::vector<ColumnBinding>{dup, dup});
  auto pred = std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
  auto filter =
      std::make_unique<LogicalFilter>(std::move(pred), std::move(vals));

  OptimizerContext opt_ctx;
  opt_ctx.catalog = env.catalog->View();
  auto phys_res = Planner::CreatePhysicalPlan(*filter, opt_ctx);
  EXPECT_FALSE(phys_res.ok());
  EXPECT_EQ(phys_res.status().sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(ColumnBindingTest, WhereFalseShortCircuitPreservesBindings) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_cb_test_where_false";
  std::filesystem::remove_all(tmp);

  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE t (id INT PRIMARY KEY, a INT)").ok());
  ASSERT_TRUE(s->Execute("INSERT INTO t VALUES (1, 10), (2, 20)").ok());

  const std::vector<std::pair<std::string_view, size_t>> queries = {
      {"SELECT a + 1 FROM t WHERE FALSE", 0u},
      {"SELECT t1.a FROM t t1 JOIN t t2 ON t1.id = t2.id WHERE FALSE", 0u},
      {"SELECT a, COUNT(*) FROM t WHERE FALSE GROUP BY a", 0u},
      {"SELECT COUNT(*) FROM t WHERE FALSE", 1u},
  };

  for (const auto& [sql, expected_rows] : queries) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto optimized = Planner::OptimizeLogicalPlan(std::move(logical), opt_ctx);

    AssertLogicalPlanBindingsInvariant(*optimized);

    // Confirm constant folding actually short-circuited `WHERE FALSE` into an
    // empty 0-row `LogicalValues` node (never leaving a full table scan).
    bool found_empty_values = false;
    bool found_get = false;
    std::function<void(const LogicalPlanNode*)> inspect =
        [&](const LogicalPlanNode* node) {
          if (node == nullptr)
            return;
          if (node->kind == LogicalPlanKind::VALUES &&
              static_cast<const LogicalValues*>(node)->rows.empty()) {
            found_empty_values = true;
          } else if (node->kind == LogicalPlanKind::GET) {
            found_get = true;
          }
          for (const auto& ch : node->children) {
            inspect(ch.get());
          }
        };
    inspect(optimized.get());
    EXPECT_TRUE(found_empty_values) << sql;
    EXPECT_FALSE(found_get) << sql;

    auto phys = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
    ASSERT_TRUE(phys.ok()) << sql << ": " << phys.status().message();

    auto exec_res = s->Execute(sql);
    ASSERT_TRUE(exec_res.ok()) << sql << ": " << exec_res.status().message();
    ASSERT_EQ(exec_res.value().size(), 1u) << sql;
    EXPECT_EQ(exec_res.value()[0].rows.size(), expected_rows) << sql;
    if (expected_rows == 1u) {
      EXPECT_EQ(exec_res.value()[0].rows[0][0].GetInt8(), 0) << sql;
    }
  }

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(ColumnBindingTest, MultiLevelCorrelatedSubqueryWithJoinReorderAndPruning) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_cb_test_multilevel_corr";
  std::filesystem::remove_all(tmp);

  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE big (id INT PRIMARY KEY, pad1 INT, k INT, tag INT)")
          .ok());
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE med (id INT PRIMARY KEY, pad2 INT, bk INT, k INT)")
          .ok());
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE small (id INT PRIMARY KEY, pad3 INT, mk INT, v INT)")
          .ok());
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE inner1 (id INT PRIMARY KEY, b_tag INT, u_val INT)")
          .ok());
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE inner2 (id INT PRIMARY KEY, s_v INT, i1_val INT)")
          .ok());

  // Seed skewed table statistics so Subset DP reorders `big JOIN med JOIN
  // small` into `(small JOIN med) JOIN big` while ColumnPruning drops the
  // unused `pad1`, `pad2`, `pad3` columns from each scan.
  auto big_t = db->catalog()->GetTable("public", "big").value();
  auto med_t = db->catalog()->GetTable("public", "med").value();
  auto small_t = db->catalog()->GetTable("public", "small").value();
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = big_t->table_id,
              .row_count = 50000,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 50000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(50000)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 50000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(50000)},
                               ColumnStats{.col_id = 2,
                                           .null_frac = 0.0,
                                           .ndv = 50000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(50000)},
                               ColumnStats{.col_id = 3,
                                           .null_frac = 0.0,
                                           .ndv = 100,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(100)}}})
          .ok());
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = med_t->table_id,
              .row_count = 500,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)},
                               ColumnStats{.col_id = 2,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)},
                               ColumnStats{.col_id = 3,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)}}})
          .ok());
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = small_t->table_id,
              .row_count = 10,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10)},
                               ColumnStats{.col_id = 2,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10)},
                               ColumnStats{.col_id = 3,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10)}}})
          .ok());

  ASSERT_TRUE(
      s->Execute("INSERT INTO big VALUES (1, 901, 10, 7), (2, 902, 20, 8)")
          .ok());
  ASSERT_TRUE(
      s->Execute(
           "INSERT INTO med VALUES (10, 801, 10, 100), (20, 802, 20, 200)")
          .ok());
  ASSERT_TRUE(
      s->Execute(
           "INSERT INTO small VALUES (100, 701, 100, 7), (200, 702, 200, 9)")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO inner1 VALUES (1, 7, 42), (2, 8, 99)").ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO inner2 VALUES (1, 7, 42), (2, 7, 50), (3, 9, 10)")
          .ok());

  // Outer 3-way join (reordered + pruned) with:
  //   - A correlated scalar subquery in SELECT referencing `small.v` (depth 1).
  //   - A 2-level correlated EXISTS referencing BOTH grandparent `big.tag`
  //     (`outer_depth == 2`) AND immediate parent `inner1.u_val` (`depth == 1`).
  // Only `big.id = 1` (tag = 7) satisfies the nested EXISTS (`inner1(7, 42)`
  // matches `inner2(7, 42)`), and its scalar subquery returns `MAX(i1_val) = 50`.
  constexpr std::string_view kSql =
      "SELECT big.id, small.id, "
      "       (SELECT MAX(inner2.i1_val) FROM inner2 WHERE inner2.s_v = "
      "small.v) "
      "FROM big, med, small "
      "WHERE big.k = med.bk "
      "  AND med.k = small.mk "
      "  AND EXISTS ("
      "    SELECT 1 FROM inner1 "
      "    WHERE inner1.b_tag = big.tag "
      "      AND EXISTS ("
      "        SELECT 1 FROM inner2 "
      "        WHERE inner2.i1_val = inner1.u_val "
      "          AND inner2.s_v = big.tag"
      "      )"
      "  ) "
      "ORDER BY big.id";

  auto stmts = Parser::Parse(kSql).value();
  auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
  auto logical = Planner::CreateLogicalPlan(*bound).value();
  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  auto optimized = Planner::OptimizeLogicalPlan(std::move(logical), opt_ctx);

  AssertLogicalPlanBindingsInvariant(*optimized);

  auto phys = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
  ASSERT_TRUE(phys.ok()) << phys.status().message();

  // Verify join reordering actually placed `big` above `(small JOIN med)` and
  // column pruning actually dropped `pad1`/`pad2`/`pad3` (col index 1 on each
  // table) from every outer scan.
  bool saw_pruned_big = false;
  bool saw_pruned_med = false;
  bool saw_pruned_small = false;
  bool saw_reordered_hash_join = false;
  std::function<void(const PhysicalPlanNode*)> inspect_phys =
      [&](const PhysicalPlanNode* node) {
        if (node == nullptr)
          return;
        if (node->kind == PhysicalPlanKind::SEQ_SCAN) {
          const auto& sc = static_cast<const PhysicalSeqScanNode&>(*node);
          const auto& cols = sc.projected_col_indices;
          const bool has_pad =
              std::find(cols.begin(), cols.end(), 1u) != cols.end();
          if (sc.table->table_name == "big") {
            EXPECT_FALSE(has_pad);
            saw_pruned_big = true;
          } else if (sc.table->table_name == "med") {
            EXPECT_FALSE(has_pad);
            saw_pruned_med = true;
          } else if (sc.table->table_name == "small") {
            EXPECT_FALSE(has_pad);
            saw_pruned_small = true;
          }
        } else if (node->kind == PhysicalPlanKind::HASH_JOIN &&
                   node->children.size() == 2) {
          // `PredicatePushdown` pushes `EXISTS(... big.tag ...)` directly onto
          // `big`, so the reordered probe input is `Filter(SeqScan(big))` (or
          // `SeqScan(big)`), while the build input is `HashJoin(small, med)`.
          const PhysicalPlanNode* probe = node->children[1].get();
          while (probe != nullptr && probe->kind == PhysicalPlanKind::FILTER &&
                 !probe->children.empty()) {
            probe = probe->children[0].get();
          }
          if (node->children[0]->kind == PhysicalPlanKind::HASH_JOIN &&
              probe != nullptr && probe->kind == PhysicalPlanKind::SEQ_SCAN &&
              static_cast<const PhysicalSeqScanNode*>(probe)
                      ->table->table_name == "big") {
            saw_reordered_hash_join = true;
          }
        }
        for (const auto& ch : node->children) {
          inspect_phys(ch.get());
        }
      };
  inspect_phys(phys.value().get());
  EXPECT_TRUE(saw_pruned_big);
  EXPECT_TRUE(saw_pruned_med);
  EXPECT_TRUE(saw_pruned_small);
  EXPECT_TRUE(saw_reordered_hash_join);

  auto exec_res = s->Execute(kSql);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  ASSERT_EQ(exec_res.value().size(), 1u);
  const auto& rows = exec_res.value()[0].rows;
  ASSERT_EQ(rows.size(), 1u);
  EXPECT_EQ(rows[0][0].GetInt4(), 1);
  EXPECT_EQ(rows[0][1].GetInt4(), 100);
  EXPECT_EQ(rows[0][2].GetInt4(), 50);

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(ColumnBindingTest, KeylessForUpdateOrderByLimitAndEpq) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_cb_test_keyless_lock";
  std::filesystem::remove_all(tmp);

  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE keyless_t (pad INT, val INT)").ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO keyless_t VALUES (100, 5), (200, 1), (300, 3)")
          .ok());

  constexpr std::string_view kSql =
      "SELECT val FROM keyless_t WHERE val > 1 ORDER BY val LIMIT 1 FOR UPDATE";

  auto stmts = Parser::Parse(kSql).value();
  auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
  auto logical = Planner::CreateLogicalPlan(*bound).value();
  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  auto optimized = Planner::OptimizeLogicalPlan(std::move(logical), opt_ctx);

  AssertLogicalPlanBindingsInvariant(*optimized);

  // Locate `LogicalLockRows` and `LogicalGet` in the optimized logical plan.
  const LogicalLockRows* lock_rows = nullptr;
  const LogicalGet* scan = nullptr;
  std::function<void(const LogicalPlanNode*)> find_nodes =
      [&](const LogicalPlanNode* node) {
        if (node == nullptr)
          return;
        if (node->kind == LogicalPlanKind::LOCK_ROWS) {
          lock_rows = static_cast<const LogicalLockRows*>(node);
        } else if (node->kind == LogicalPlanKind::GET) {
          scan = static_cast<const LogicalGet*>(node);
        }
        for (const auto& ch : node->children) {
          find_nodes(ch.get());
        }
      };
  find_nodes(optimized.get());

  ASSERT_NE(lock_rows, nullptr);
  ASSERT_NE(scan, nullptr);
  ASSERT_EQ(lock_rows->logical_targets.size(), 1u);
  ASSERT_EQ(lock_rows->logical_targets[0].pk_col_bindings.size(), 1u);
  // Hidden `_rowid` sits at base column index 2 (after `pad=0`, `val=1`).
  EXPECT_EQ(lock_rows->logical_targets[0].pk_col_bindings[0],
            (ColumnBinding{scan->table_index, 2}));
  // Column pruning drops unused `pad(0)` while preserving `val(1)` and
  // `_rowid(2)`.
  EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{1, 2}));

  auto phys_res = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
  ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();

  const PhysicalLockRowsNode* phys_lock = nullptr;
  std::function<void(const PhysicalPlanNode*)> find_phys_lock =
      [&](const PhysicalPlanNode* node) {
        if (node == nullptr)
          return;
        if (node->kind == PhysicalPlanKind::LOCK_ROWS) {
          phys_lock = static_cast<const PhysicalLockRowsNode*>(node);
          return;
        }
        for (const auto& ch : node->children) {
          find_phys_lock(ch.get());
        }
      };
  find_phys_lock(phys_res.value().get());

  ASSERT_NE(phys_lock, nullptr);
  ASSERT_EQ(phys_lock->targets.size(), 1u);
  // After pruning `pad(0)`, child outputs `[val(0), _rowid(1)]`.
  EXPECT_EQ(phys_lock->targets[0].pk_col_positions, (std::vector<uint32_t>{1}));
  EXPECT_EQ(phys_lock->epq_base_col_map,
            (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {1, 2}}));
  // `epq_filter_predicate` (`val > 1`) must be lowered against the full base
  // table schema `(pad=0, val=1, _rowid=2)`, giving `col_idx == 1`.
  ASSERT_NE(phys_lock->epq_filter_predicate, nullptr);
  ASSERT_EQ(phys_lock->epq_filter_predicate->kind, PhysicalExprKind::BINARY);
  const auto& epq_cmp =
      static_cast<const PhysicalBinaryExpr&>(*phys_lock->epq_filter_predicate);
  ASSERT_EQ(epq_cmp.left->kind, PhysicalExprKind::COLUMN_REF);
  EXPECT_EQ(static_cast<const PhysicalColumnRefExpr&>(*epq_cmp.left).col_idx,
            1u);

  auto exec_res = s->Execute(kSql);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  ASSERT_EQ(exec_res.value().size(), 1u);
  ASSERT_EQ(exec_res.value()[0].rows.size(), 1u);
  EXPECT_EQ(exec_res.value()[0].rows[0][0].GetInt4(), 3);

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

void AssertExprSlotsUnsetRecursive(const BoundExpr* expr);

void AssertSelectSlotsUnsetRecursive(const BoundSelect& sel) {
  VisitBoundSelectExprs(
      sel, [](const BoundExpr& expr) { AssertExprSlotsUnsetRecursive(&expr); });
}

void AssertExprSlotsUnsetRecursive(const BoundExpr* expr) {
  if (expr == nullptr) {
    return;
  }
  VisitBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
      EXPECT_TRUE(ref.binding.IsValid()) << ref.col_name;
      EXPECT_EQ(ref.col_idx, BoundColumnRefExpr::kInvalidSlot) << ref.col_name;
    } else if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
      EXPECT_TRUE(oref.binding.IsValid()) << oref.col_name;
      EXPECT_EQ(oref.outer_col_idx, BoundOuterColRefExpr::kInvalidSlot)
          << oref.col_name;
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        AssertSelectSlotsUnsetRecursive(*sub.subquery);
      }
    }
  });
}

void AssertLogicalPlanSlotsUnset(const LogicalPlanNode& node) {
  for (const auto& ch : node.children) {
    ASSERT_NE(ch, nullptr);
    AssertLogicalPlanSlotsUnset(*ch);
  }

  switch (node.kind) {
    case LogicalPlanKind::FILTER:
      AssertExprSlotsUnsetRecursive(
          static_cast<const LogicalFilter&>(node).predicate.get());
      break;
    case LogicalPlanKind::PROJECTION:
      for (const auto& e :
           static_cast<const LogicalProjection&>(node).expressions) {
        AssertExprSlotsUnsetRecursive(e.get());
      }
      break;
    case LogicalPlanKind::JOIN:
      AssertExprSlotsUnsetRecursive(
          static_cast<const LogicalJoin&>(node).condition.get());
      break;
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      for (const auto& gb : agg.group_by)
        AssertExprSlotsUnsetRecursive(gb.get());
      for (const auto& a : agg.aggregates)
        AssertExprSlotsUnsetRecursive(a.get());
      break;
    }
    case LogicalPlanKind::SORT:
      for (const auto& ob : static_cast<const LogicalSort&>(node).order_by) {
        AssertExprSlotsUnsetRecursive(ob.expr.get());
      }
      break;
    case LogicalPlanKind::LOCK_ROWS:
      AssertExprSlotsUnsetRecursive(
          static_cast<const LogicalLockRows&>(node).epq_filter_predicate.get());
      break;
    case LogicalPlanKind::UPDATE: {
      const auto& u = static_cast<const LogicalUpdate&>(node);
      for (const auto& a : u.assignments)
        AssertExprSlotsUnsetRecursive(a.value.get());
      AssertExprSlotsUnsetRecursive(u.where_predicate.get());
      break;
    }
    case LogicalPlanKind::DELETE:
      AssertExprSlotsUnsetRecursive(
          static_cast<const LogicalDelete&>(node).where_predicate.get());
      break;
    case LogicalPlanKind::VALUES:
      for (const auto& row : static_cast<const LogicalValues&>(node).rows) {
        for (const auto& cell : row)
          AssertExprSlotsUnsetRecursive(cell.get());
      }
      break;
    case LogicalPlanKind::TABLE_FUNC:
      for (const auto& arg : static_cast<const LogicalTableFunc&>(node).args) {
        AssertExprSlotsUnsetRecursive(arg.get());
      }
      break;
    default:
      break;
  }
}

void AssertPhysicalPlanSlotsResolved(const PhysicalPlanNode& node);

void AssertPhysicalExprSlotsResolved(const PhysicalExpr* expr) {
  if (expr == nullptr) {
    return;
  }
  VisitPhysicalExpr(*expr, [](const PhysicalExpr& node) {
    if (node.kind == PhysicalExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const PhysicalColumnRefExpr&>(node);
      EXPECT_NE(ref.col_idx, BoundColumnRefExpr::kInvalidSlot);
    } else if (node.kind == PhysicalExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const PhysicalOuterColRefExpr&>(node);
      EXPECT_NE(oref.outer_col_idx, BoundOuterColRefExpr::kInvalidSlot);
    } else if (node.kind == PhysicalExprKind::SUBQUERY) {
      const auto& sub = static_cast<const PhysicalSubqueryExpr&>(node);
      EXPECT_NE(sub.compiled_plan, nullptr);
      if (sub.compiled_plan != nullptr) {
        AssertPhysicalPlanSlotsResolved(*sub.compiled_plan);
      }
    }
  });
}

void AssertPhysicalPlanSlotsResolved(const PhysicalPlanNode& node) {
  for (const auto& ch : node.children) {
    ASSERT_NE(ch, nullptr);
    AssertPhysicalPlanSlotsResolved(*ch);
  }

  switch (node.kind) {
    case PhysicalPlanKind::FILTER:
      AssertPhysicalExprSlotsResolved(
          static_cast<const PhysicalFilterNode&>(node).predicate.get());
      break;
    case PhysicalPlanKind::PROJECTION:
      for (const auto& e :
           static_cast<const PhysicalProjectionNode&>(node).expressions) {
        AssertPhysicalExprSlotsResolved(e.get());
      }
      break;
    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      for (const auto& k : hj.build_keys)
        AssertPhysicalExprSlotsResolved(k.get());
      for (const auto& k : hj.probe_keys)
        AssertPhysicalExprSlotsResolved(k.get());
      AssertPhysicalExprSlotsResolved(hj.residual_condition.get());
      break;
    }
    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      for (const auto& k : mj.left_keys)
        AssertPhysicalExprSlotsResolved(k.get());
      for (const auto& k : mj.right_keys)
        AssertPhysicalExprSlotsResolved(k.get());
      AssertPhysicalExprSlotsResolved(mj.residual_condition.get());
      break;
    }
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
      AssertPhysicalExprSlotsResolved(
          static_cast<const PhysicalNestedLoopJoinNode&>(node).condition.get());
      break;
    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      for (const auto& gb : agg.group_by)
        AssertPhysicalExprSlotsResolved(gb.get());
      for (const auto& a : agg.aggregates) {
        for (const auto& arg : a.args)
          AssertPhysicalExprSlotsResolved(arg.get());
        AssertPhysicalExprSlotsResolved(a.filter_expr.get());
      }
      break;
    }
    case PhysicalPlanKind::SORT:
      for (const auto& ob :
           static_cast<const PhysicalSortNode&>(node).order_by) {
        AssertPhysicalExprSlotsResolved(ob.expr.get());
      }
      break;
    case PhysicalPlanKind::TOP_N: {
      const auto& topn = static_cast<const PhysicalTopNNode&>(node);
      for (const auto& ob : topn.order_by) {
        AssertPhysicalExprSlotsResolved(ob.expr.get());
      }
      AssertPhysicalExprSlotsResolved(topn.limit.get());
      AssertPhysicalExprSlotsResolved(topn.offset.get());
      break;
    }
    case PhysicalPlanKind::LOCK_ROWS:
      AssertPhysicalExprSlotsResolved(
          static_cast<const PhysicalLockRowsNode&>(node)
              .epq_filter_predicate.get());
      break;
    default:
      break;
  }
}

TEST(ColumnBindingTest, LogicalIrStrictlyLeavesPhysicalSlotsUnset) {
  ColumnBindingTestEnv env("strict_k_invalid_slot");

  const std::vector<std::string_view> queries = {
      "SELECT t.id, COUNT(u.v), "
      "       (SELECT MAX(k.val) FROM keyless_t k WHERE k.val = t.id) "
      "FROM t JOIN u ON t.id = u.id "
      "WHERE EXISTS (SELECT 1 FROM keyless_t k2 WHERE k2.val = u.v) "
      "GROUP BY t.id HAVING COUNT(u.v) > 0 ORDER BY t.id",
      "SELECT val FROM keyless_t WHERE val > 1 ORDER BY val LIMIT 1 FOR UPDATE",
  };

  for (std::string_view sql : queries) {
    auto bound_res = env.BindSql(sql);
    ASSERT_TRUE(bound_res.ok()) << sql << ": " << bound_res.status().message();
    const auto& sel = static_cast<const BoundSelect&>(*bound_res.value());
    AssertSelectSlotsUnsetRecursive(sel);

    auto logical_res = Planner::CreateLogicalPlan(sel);
    ASSERT_TRUE(logical_res.ok())
        << sql << ": " << logical_res.status().message();
    AssertLogicalPlanSlotsUnset(*logical_res.value());

    OptimizerContext opt_ctx;
    opt_ctx.catalog = env.catalog->View();
    auto opt_plan =
        Planner::OptimizeLogicalPlan(std::move(logical_res.value()), opt_ctx);
    AssertLogicalPlanSlotsUnset(*opt_plan);

    auto phys_res = Planner::CreatePhysicalPlan(*opt_plan, opt_ctx);
    ASSERT_TRUE(phys_res.ok()) << sql << ": " << phys_res.status().message();
    AssertPhysicalPlanSlotsResolved(*phys_res.value());
  }
}

TEST(ColumnBindingTest, ProjectionPruningDropsPureUnusedExprsAndKeepsUnsafe) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_cb_test_proj_pruning";
  std::filesystem::remove_all(tmp);

  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  // 1. TPC-H Q17-shaped correlated subquery on a 16-column `lineitem` table:
  //    inner `l2` scan must project only `[l_partkey, l_quantity]` (2 cols),
  //    and every `lineitem` scan must project `<= 3` columns.
  ASSERT_TRUE(s->Execute("CREATE TABLE part ("
                         "  p_partkey     BIGINT PRIMARY KEY,"
                         "  p_name        TEXT NOT NULL,"
                         "  p_mfgr        TEXT NOT NULL,"
                         "  p_brand       TEXT NOT NULL,"
                         "  p_type        TEXT NOT NULL,"
                         "  p_size        INT NOT NULL,"
                         "  p_container   TEXT NOT NULL,"
                         "  p_retailprice NUMERIC(12, 2) NOT NULL,"
                         "  p_comment     TEXT NOT NULL"
                         ")")
                  .ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE lineitem ("
                         "  l_orderkey      BIGINT NOT NULL,"
                         "  l_partkey       BIGINT NOT NULL,"
                         "  l_suppkey       BIGINT NOT NULL,"
                         "  l_linenumber    INT NOT NULL,"
                         "  l_quantity      NUMERIC(10, 2) NOT NULL,"
                         "  l_extendedprice NUMERIC(12, 2) NOT NULL,"
                         "  l_discount      NUMERIC(4, 2) NOT NULL,"
                         "  l_tax           NUMERIC(4, 2) NOT NULL,"
                         "  l_returnflag    TEXT NOT NULL,"
                         "  l_linestatus    TEXT NOT NULL,"
                         "  l_shipdate      DATE NOT NULL,"
                         "  l_commitdate    DATE NOT NULL,"
                         "  l_receiptdate   DATE NOT NULL,"
                         "  l_shipinstruct  TEXT NOT NULL,"
                         "  l_shipmode      TEXT NOT NULL,"
                         "  l_comment       TEXT NOT NULL,"
                         "  PRIMARY KEY (l_orderkey, l_linenumber)"
                         ")")
                  .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO part VALUES "
                 "(1, 'Part_1', 'Manufacturer#1', 'Brand#23', 'STANDARD', 10, "
                 "'MED BOX', 100.00, 'c')")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO lineitem VALUES "
                 "(1, 1, 1, 1, 1.00, 70.00, 0.00, 0.00, 'N', 'O', "
                 " DATE '1995-01-01', DATE '1995-01-01', DATE '1995-01-01', "
                 " 'NONE', 'AIR', 'c1'), "
                 "(2, 1, 1, 1, 99.00, 700.00, 0.00, 0.00, 'N', 'O', "
                 " DATE '1995-01-01', DATE '1995-01-01', DATE '1995-01-01', "
                 " 'NONE', 'AIR', 'c2')")
          .ok());

  constexpr std::string_view kQ17Sql =
      "SELECT SUM(l.l_extendedprice) / 7.0 "
      "FROM lineitem l "
      "JOIN part p ON p.p_partkey = l.l_partkey "
      "WHERE p.p_brand = 'Brand#23' "
      "  AND p.p_container = 'MED BOX' "
      "  AND l.l_quantity < ("
      "    SELECT 0.2 * AVG(l2.l_quantity) "
      "    FROM lineitem l2 "
      "    WHERE l2.l_partkey = p.p_partkey"
      "  )";

  auto q17_stmts = Parser::Parse(kQ17Sql).value();
  auto q17_bound = Binder::Bind(*q17_stmts[0], db->catalog()->View()).value();
  auto q17_logical = Planner::CreateLogicalPlan(*q17_bound).value();
  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  auto q17_opt = Planner::OptimizeLogicalPlan(std::move(q17_logical), opt_ctx);
  AssertLogicalPlanBindingsInvariant(*q17_opt);

  auto q17_phys = Planner::CreatePhysicalPlan(*q17_opt, opt_ctx);
  ASSERT_TRUE(q17_phys.ok()) << q17_phys.status().message();

  std::vector<std::vector<uint32_t>> lineitem_scans;
  std::function<void(const PhysicalPlanNode*)> collect_lineitem_scans =
      [&](const PhysicalPlanNode* node) {
        if (node == nullptr) {
          return;
        }
        if (node->kind == PhysicalPlanKind::SEQ_SCAN) {
          const auto& sc = static_cast<const PhysicalSeqScanNode&>(*node);
          if (sc.table != nullptr && sc.table->table_name == "lineitem") {
            lineitem_scans.push_back(sc.projected_col_indices);
          }
        }
        for (const auto& ch : node->children) {
          collect_lineitem_scans(ch.get());
        }
      };
  collect_lineitem_scans(q17_phys.value().get());

  ASSERT_GE(lineitem_scans.size(), 2u);
  bool found_inner_two_col_scan = false;
  for (const auto& cols : lineitem_scans) {
    EXPECT_LE(cols.size(), 3u);
    if (cols == std::vector<uint32_t>{1u, 4u}) {
      found_inner_two_col_scan = true;
    }
  }
  EXPECT_TRUE(found_inner_two_col_scan);

  auto q17_exec = s->Execute(kQ17Sql);
  ASSERT_TRUE(q17_exec.ok()) << q17_exec.status().message();
  ASSERT_EQ(q17_exec.value().size(), 1u);
  ASSERT_EQ(q17_exec.value()[0].rows.size(), 1u);

  // 2. Intermediate `LogicalProjection` with safe-to-prune and unsafe unused
  //    expressions below a 1-column root `LogicalProjection`.
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE prune_t (c0 INT PRIMARY KEY, c1 INT, c2 INT, c3 INT)")
          .ok());
  auto prune_tbl = db->catalog()->GetTable("public", "prune_t").value();
  const LogicalType int4{TypeId::INT4};
  const LogicalType bool_t{TypeId::BOOLEAN};
  const LogicalType float8{TypeId::FLOAT8};

  const uint64_t get_tbl = AllocateTableIndex();
  auto get = std::make_unique<LogicalGet>(prune_tbl,
                                          std::vector<uint32_t>{0u, 1u, 2u, 3u},
                                          std::vector<ColumnSchema>{
                                              {"c0", int4},
                                              {"c1", int4},
                                              {"c2", int4},
                                              {"c3", int4},
                                          },
                                          get_tbl);
  LogicalGet* get_ptr = get.get();

  const ScalarFunction* random_fn =
      FunctionRegistry::Instance().LookupScalar("random");
  ASSERT_NE(random_fn, nullptr);

  std::vector<std::unique_ptr<BoundExpr>> mid_exprs;
  // [0] needed COLUMN_REF (c0)
  mid_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{get_tbl, 0}, int4, "c0"));
  // [1] unused COLUMN_REF (c1) -> pruned
  mid_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{get_tbl, 1}, int4, "c1"));
  // [2] unused CONSTANT (true) -> pruned
  mid_exprs.push_back(
      std::make_unique<BoundConstantExpr>(Value::MakeBool(true)));
  // [3] unused PARAM ($1) -> pruned
  mid_exprs.push_back(std::make_unique<BoundParamExpr>(1u, int4));
  // [4] unused pure NULL_TEST (c2 IS NULL) -> pruned
  mid_exprs.push_back(std::make_unique<BoundNullTestExpr>(
      NullTestOp::IS_NULL, std::make_unique<BoundColumnRefExpr>(
                               ColumnBinding{get_tbl, 2}, int4, "c2")));
  // [5] unused pure comparison/boolean (c2 = 1 AND true) -> pruned
  mid_exprs.push_back(std::make_unique<BoundBoolExpr>(
      BoolOp::AND,
      std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, bool_t,
          std::make_unique<BoundColumnRefExpr>(ColumnBinding{get_tbl, 2}, int4,
                                               "c2"),
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(1))),
      std::make_unique<BoundConstantExpr>(Value::MakeBool(true))));
  // [6] unused VOLATILE (random()) -> KEPT
  mid_exprs.push_back(std::make_unique<BoundScalarFuncExpr>(
      random_fn, float8, std::vector<std::unique_ptr<BoundExpr>>{}));
  // [7] unused kExprPropMayFaultCore (1 / 0) -> KEPT
  mid_exprs.push_back(std::make_unique<BoundBinaryExpr>(
      BinaryOp::DIV, int4,
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(0))));
  // [8] unused kExprPropMayFaultCore (c3 + 1) -> KEPT (also keeps c3 live)
  mid_exprs.push_back(std::make_unique<BoundBinaryExpr>(
      BinaryOp::ADD, int4,
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{get_tbl, 3}, int4,
                                           "c3"),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1))));

  std::vector<ColumnSchema> mid_schema{
      {"c0", int4},    {"c1", int4},        {"k_true", bool_t},
      {"p1", int4},    {"is_null", bool_t}, {"cmp_and", bool_t},
      {"rnd", float8}, {"div0", int4},      {"add1", int4},
  };
  const uint64_t mid_tbl = AllocateTableIndex();
  auto mid_proj = std::make_unique<LogicalProjection>(
      std::move(mid_exprs), std::move(mid_schema), std::move(get), mid_tbl);
  LogicalProjection* mid_proj_ptr = mid_proj.get();

  std::vector<std::unique_ptr<BoundExpr>> root_exprs;
  root_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{mid_tbl, 0}, int4, "c0"));
  std::vector<ColumnSchema> root_schema{{"c0", int4}};
  auto root_proj = std::make_unique<LogicalProjection>(
      std::move(root_exprs), std::move(root_schema), std::move(mid_proj));

  AssertLogicalPlanBindingsInvariant(*root_proj);
  PruneColumnsInPlan(root_proj.get(), db->catalog()->View());
  AssertLogicalPlanBindingsInvariant(*root_proj);

  ASSERT_EQ(mid_proj_ptr->expressions.size(), 4u);
  ASSERT_EQ(mid_proj_ptr->schema.size(), 4u);
  ASSERT_EQ(mid_proj_ptr->bindings.size(), 4u);
  EXPECT_EQ(mid_proj_ptr->bindings[0], (ColumnBinding{mid_tbl, 0}));
  EXPECT_EQ(mid_proj_ptr->bindings[1], (ColumnBinding{mid_tbl, 6}));
  EXPECT_EQ(mid_proj_ptr->bindings[2], (ColumnBinding{mid_tbl, 7}));
  EXPECT_EQ(mid_proj_ptr->bindings[3], (ColumnBinding{mid_tbl, 8}));
  EXPECT_EQ(mid_proj_ptr->expressions[0]->kind, BoundExprKind::COLUMN_REF);
  EXPECT_EQ(mid_proj_ptr->expressions[1]->kind, BoundExprKind::SCALAR_FUNC);
  EXPECT_EQ(mid_proj_ptr->expressions[2]->kind, BoundExprKind::BINARY);
  EXPECT_EQ(
      static_cast<const BoundBinaryExpr&>(*mid_proj_ptr->expressions[2]).op,
      BinaryOp::DIV);
  EXPECT_EQ(mid_proj_ptr->expressions[3]->kind, BoundExprKind::BINARY);
  EXPECT_EQ(
      static_cast<const BoundBinaryExpr&>(*mid_proj_ptr->expressions[3]).op,
      BinaryOp::ADD);
  EXPECT_EQ(get_ptr->projected_col_indices, (std::vector<uint32_t>{0u, 3u}));

  // 3. Zero-column compaction: intermediate `LogicalProjection` whose columns
  //    are all unused and safe-to-prune compacts cleanly to 0 columns below
  //    `COUNT(*)` without crashing physical lowering.
  const uint64_t get2_tbl = AllocateTableIndex();
  auto get2 = std::make_unique<LogicalGet>(
      prune_tbl, std::vector<uint32_t>{0u, 1u},
      std::vector<ColumnSchema>{{"c0", int4}, {"c1", int4}}, get2_tbl);
  LogicalGet* get2_ptr = get2.get();

  std::vector<std::unique_ptr<BoundExpr>> zero_exprs;
  zero_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{get2_tbl, 0}, int4, "c0"));
  zero_exprs.push_back(
      std::make_unique<BoundConstantExpr>(Value::MakeBool(true)));
  zero_exprs.push_back(std::make_unique<BoundNullTestExpr>(
      NullTestOp::IS_NULL, std::make_unique<BoundColumnRefExpr>(
                               ColumnBinding{get2_tbl, 1}, int4, "c1")));
  auto zero_proj = std::make_unique<LogicalProjection>(
      std::move(zero_exprs),
      std::vector<ColumnSchema>{
          {"c0", int4}, {"k_true", bool_t}, {"is_null", bool_t}},
      std::move(get2));
  LogicalProjection* zero_proj_ptr = zero_proj.get();

  const AggregateFunction* count_fn =
      FunctionRegistry::Instance().LookupAggregate("count");
  ASSERT_NE(count_fn, nullptr);
  const LogicalType int8{TypeId::INT8};

  std::vector<std::unique_ptr<BoundAggExpr>> aggs;
  aggs.push_back(std::make_unique<BoundAggExpr>(
      count_fn, int8, std::vector<std::unique_ptr<BoundExpr>>{},
      /*star=*/true));
  const uint64_t agg_tbl = AllocateTableIndex();
  auto agg_node = std::make_unique<LogicalAggregate>(
      std::vector<std::unique_ptr<BoundExpr>>{}, std::move(aggs),
      std::vector<ColumnSchema>{{"count", int8}}, std::move(zero_proj),
      agg_tbl);

  std::vector<std::unique_ptr<BoundExpr>> count_root_exprs;
  count_root_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{agg_tbl, 0}, int8, "count"));
  auto count_root_proj = std::make_unique<LogicalProjection>(
      std::move(count_root_exprs), std::vector<ColumnSchema>{{"count", int8}},
      std::move(agg_node));

  AssertLogicalPlanBindingsInvariant(*count_root_proj);
  PruneColumnsInPlan(count_root_proj.get(), db->catalog()->View());
  AssertLogicalPlanBindingsInvariant(*count_root_proj);

  EXPECT_TRUE(zero_proj_ptr->expressions.empty());
  EXPECT_TRUE(zero_proj_ptr->schema.empty());
  EXPECT_TRUE(zero_proj_ptr->bindings.empty());
  EXPECT_TRUE(get2_ptr->projected_col_indices.empty());

  auto phys_zero = Planner::CreatePhysicalPlan(*count_root_proj, opt_ctx);
  ASSERT_TRUE(phys_zero.ok()) << phys_zero.status().message();

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

}  // namespace
}  // namespace rocksql
