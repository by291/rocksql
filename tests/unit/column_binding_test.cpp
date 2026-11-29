// =============================================================================
// tests/unit/column_binding_test.cpp — ColumnBinding IR, Binder & Lowering Tests
// =============================================================================
//
// Verifies the P1.1 (R1) stable `ColumnBinding` architecture across:
//   - `ColumnBinding` primitive, `AllocateTableIndex()`, and `std::hash`
//   - Fail-fast `kInvalidSlot` guard when un-lowered logical column refs hit
//     `ExpressionExecutor`
//   - Scoped `TableIndexEnv` alpha-equivalence in `BoundExprEquals` /
//     `BoundSelectEquals`
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"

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

    EXPECT_TRUE(catalog
                    ->CreateTable({"public",
                                   "t",
                                   {{0, "id", {TypeId::INT4}, false},
                                    {1, "val", {TypeId::TEXT}, true}},
                                   {"id"},
                                   false})
                    .ok());
    EXPECT_TRUE(catalog
                    ->CreateTable({"public",
                                   "u",
                                   {{0, "id", {TypeId::INT4}, false},
                                    {1, "v", {TypeId::INT4}, true}},
                                   {"id"},
                                   false})
                    .ok());
    EXPECT_TRUE(catalog
                    ->CreateTable({"public",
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
    return Binder::Bind(*parsed.value()[0], *catalog);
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

  std::unordered_set<ColumnBinding> seen;
  EXPECT_TRUE(seen.insert(b1).second);
  EXPECT_FALSE(seen.insert(ColumnBinding{t1, 0}).second);
  EXPECT_TRUE(seen.insert(b2).second);
  EXPECT_TRUE(seen.insert(b3).second);
  EXPECT_EQ(seen.size(), 3u);
}

TEST(ColumnBindingTest, LogicalRefFailsFastInExpressionExecutor) {
  // Construct a purely logical column reference with valid `ColumnBinding` and
  // no physical slot resolved yet (`kInvalidSlot`).
  const BoundColumnRefExpr logical_ref(
      ColumnBinding{10, 0}, LogicalType{TypeId::INT4}, "a");

  EXPECT_TRUE(logical_ref.binding.IsValid());
  EXPECT_EQ(logical_ref.col_idx, BoundColumnRefExpr::kInvalidSlot);

  // Build a valid 1-column DataChunk so only the sentinel slot guard can reject
  // evaluation (never silently reading physical slot 0).
  DataChunk chunk;
  const std::vector<LogicalType> types{LogicalType{TypeId::INT4}};
  chunk.Initialize(types, /*capacity=*/1);
  chunk.data(0).SetInt4(0, 42);
  chunk.SetCardinality(1);

  Vector out(LogicalType{TypeId::INT4}, 1);
  const Status st = ExpressionExecutor::Evaluate(logical_ref, chunk, &out);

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

  auto bound_res = env.BindSql("SELECT a.id, b.val FROM t a JOIN t b ON a.id = b.id");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();

  const auto& sel = static_cast<const BoundSelect&>(*bound_res.value());
  ASSERT_NE(sel.from_ref, nullptr);
  ASSERT_EQ(sel.from_ref->kind, BoundTableRefKind::JOIN);

  const auto& join = static_cast<const BoundJoinRef&>(*sel.from_ref);
  ASSERT_EQ(join.left->kind, BoundTableRefKind::BASE_TABLE);
  ASSERT_EQ(join.right->kind, BoundTableRefKind::BASE_TABLE);

  const uint64_t a_idx = static_cast<const BoundBaseTableRef&>(*join.left).table_index;
  const uint64_t b_idx = static_cast<const BoundBaseTableRef&>(*join.right).table_index;
  EXPECT_GE(a_idx, 1u);
  EXPECT_GE(b_idx, 1u);
  EXPECT_NE(a_idx, b_idx);

  ASSERT_EQ(sel.select_list.size(), 2u);
  const auto& item0 = static_cast<const BoundColumnRefExpr&>(*sel.select_list[0].expr);
  const auto& item1 = static_cast<const BoundColumnRefExpr&>(*sel.select_list[1].expr);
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

  auto bound_res = env.BindSql(
      "WITH c AS (SELECT id FROM t) "
      "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();

  const auto& sel = static_cast<const BoundSelect&>(*bound_res.value());
  const auto& join = static_cast<const BoundJoinRef&>(*sel.from_ref);
  const auto& c1 = static_cast<const BoundSubqueryTableRef&>(*join.left);
  const auto& c2 = static_cast<const BoundSubqueryTableRef&>(*join.right);

  const auto& c1_inner_t =
      static_cast<const BoundBaseTableRef&>(*c1.subquery->from_ref);
  const auto& c2_inner_t =
      static_cast<const BoundBaseTableRef&>(*c2.subquery->from_ref);

  std::unordered_set<uint64_t> indices{
      c1.table_index,
      c2.table_index,
      c1_inner_t.table_index,
      c2_inner_t.table_index,
  };
  EXPECT_EQ(indices.size(), 4u);

  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*sel.select_list[0].expr).binding,
            (ColumnBinding{c1.table_index, 0}));
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*sel.select_list[1].expr).binding,
            (ColumnBinding{c2.table_index, 0}));
}

TEST(ColumnBindingTest, BinderUnionValuesAndDmlAssignTableIndices) {
  ColumnBindingTestEnv env("binder_union_dml");

  // UNION with ORDER BY output column.
  auto union_res = env.BindSql("SELECT id FROM t UNION ALL SELECT id FROM u ORDER BY 1");
  ASSERT_TRUE(union_res.ok()) << union_res.status().message();
  const auto& union_sel = static_cast<const BoundSelect&>(*union_res.value());
  EXPECT_NE(union_sel.output_table_index, ColumnBinding::kInvalidTableIndex);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*union_sel.select_list[0].expr).binding,
            (ColumnBinding{union_sel.output_table_index, 0}));
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*union_sel.order_by[0].expr).binding,
            (ColumnBinding{union_sel.output_table_index, 0}));

  // Standalone VALUES with ORDER BY.
  auto values_res = env.BindSql("VALUES (1, 'a'), (2, 'b') ORDER BY 1");
  ASSERT_TRUE(values_res.ok()) << values_res.status().message();
  const auto& values_sel = static_cast<const BoundSelect&>(*values_res.value());
  EXPECT_NE(values_sel.output_table_index, ColumnBinding::kInvalidTableIndex);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr&>(*values_sel.order_by[0].expr).binding,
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
      "  WHERE EXISTS (SELECT 1 FROM keyless_t k WHERE k.val = t.id AND u.v = k.val)"
      ")");
  ASSERT_TRUE(bound_res.ok()) << bound_res.status().message();

  const auto& outer_sel = static_cast<const BoundSelect&>(*bound_res.value());
  const uint64_t t_idx =
      static_cast<const BoundBaseTableRef&>(*outer_sel.from_ref).table_index;

  const auto& sub1 = static_cast<const BoundSubqueryExpr&>(*outer_sel.where_expr);
  EXPECT_TRUE(sub1.is_correlated);
  ASSERT_EQ(sub1.outer_col_bindings.size(), 1u);
  EXPECT_EQ(sub1.outer_col_bindings[0], (ColumnBinding{t_idx, 0}));

  const uint64_t u_idx =
      static_cast<const BoundBaseTableRef&>(*sub1.subquery->from_ref).table_index;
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

  // Subqueries referencing DIFFERENT outer tables (`t1.id` vs `t2.id`) have
  // distinct free outer `ColumnBinding`s and MUST NOT match (`42803`).
  auto mismatch_res = env.BindSql(
      "SELECT (SELECT u.v FROM u WHERE u.id = t1.id), COUNT(*) "
      "FROM t t1 JOIN t t2 ON t1.id = t2.id "
      "GROUP BY (SELECT u.v FROM u WHERE u.id = t2.id)");
  EXPECT_FALSE(mismatch_res.ok());
  EXPECT_EQ(mismatch_res.status().sql_state(), SqlState::GROUPING_ERROR);
}

}  // namespace
}  // namespace rocksql
