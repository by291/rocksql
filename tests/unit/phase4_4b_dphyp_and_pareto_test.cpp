// =============================================================================
// tests/unit/phase4_4b_dphyp_and_pareto_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.4b (DPhyp Hypergraph Join Reordering & Property-Aware
// Pareto DP):
//   - Task 1: `JoinHypergraph`, Moerkotte–Neumann CD-C conflict truth tables
//     (MN13 Tables 2–4), degenerate/faulting guards, scoped `InnerEcGroup`,
//     lossless `RIGHT -> LEFT` tagging, and UB-free `uint64_t` bit helpers.
//   - Task 2: True DPhyp enumeration, cross-outer/semi/anti reordering,
//     15–20 table scalability, and GOO + Linearized DP fallback.
//   - Task 3: `(subset, interesting_order)` multi-column Pareto frontier and
//     Stage 3 `SelectIndexesInPlan` / `PhysicalOptimizer` alignment.
//   - Task 4: Expected Runtime Filter pruning benefit in join ordering and
//     Build/Probe orientation.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "optimizer/join_hypergraph.hpp"
#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {
namespace {

using optimizer_detail::ApplicableSplit;
using optimizer_detail::FullNodeMask;
using optimizer_detail::IsJoinAssociative;
using optimizer_detail::IsJoinLeftAsscom;
using optimizer_detail::IsJoinRightAsscom;
using optimizer_detail::JoinHypergraph;
using optimizer_detail::LowerBitsInclusive;
using optimizer_detail::NodeSet;
using optimizer_detail::SingleBit;

std::shared_ptr<TableCatalogEntry> MakeTestTable(uint32_t tid,
                                                 std::string name) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = tid;
  tbl->table_name = std::move(name);
  tbl->columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, /*nullable=*/false},
      ColumnDef{2, "k", LogicalType{TypeId::INT4}, /*nullable=*/true},
      ColumnDef{3, "v", LogicalType{TypeId::INT4}, /*nullable=*/true},
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;
  return tbl;
}

std::unique_ptr<LogicalGet> MakeGet(std::shared_ptr<TableCatalogEntry> tbl,
                                    uint64_t tbl_idx) {
  std::vector<uint32_t> cols = {0, 1, 2};
  std::vector<ColumnSchema> schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"k", LogicalType{TypeId::INT4}},
      ColumnSchema{"v", LogicalType{TypeId::INT4}},
  };
  return std::make_unique<LogicalGet>(std::move(tbl), std::move(cols),
                                      std::move(schema), tbl_idx);
}

std::unique_ptr<BoundExpr> MakeColEq(uint64_t t1, uint32_t c1, uint64_t t2,
                                     uint32_t c2,
                                     BinaryOp op = BinaryOp::EQ) {
  return std::make_unique<BoundBinaryExpr>(
      op, LogicalType{TypeId::BOOLEAN},
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{t1, c1},
                                           LogicalType{TypeId::INT4}, "c"),
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{t2, c2},
                                           LogicalType{TypeId::INT4}, "c"));
}

// =============================================================================
// Task 1: Moerkotte–Neumann CD-C Truth Tables & `JoinHypergraph`
// =============================================================================

TEST(Phase44bDphypAndParetoTest,
     BitsetHelpersAndMn13ConflictTruthTablesExactness) {
  // 1. UB-free `uint64_t` bit helpers including boundary `i = 63` / `n = 64`.
  EXPECT_EQ(FullNodeMask(0), 0ULL);
  EXPECT_EQ(FullNodeMask(1), 1ULL);
  EXPECT_EQ(FullNodeMask(64), ~0ULL);
  EXPECT_EQ(LowerBitsInclusive(0), 1ULL);
  EXPECT_EQ(LowerBitsInclusive(3), 0xFULL);
  EXPECT_EQ(LowerBitsInclusive(63), ~0ULL);

  // 2. Associativity (MN13 Table 2):
  //    - `(INNER, INNER/LEFT/SEMI/ANTI)` = true; `(INNER, FULL)` = false.
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::INNER, false, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::LEFT, false, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::SEMI, false, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::ANTI, false, false));
  EXPECT_FALSE(IsJoinAssociative(JoinType::INNER, JoinType::FULL, true, true));

  //    - `(LEFT, LEFT)` = `rej_op2_middle`; `(LEFT, FULL)` = ALWAYS false!
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::LEFT, true, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::LEFT, JoinType::LEFT, false, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::FULL, true, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::INNER, true, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::SEMI, true, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::ANTI, true, true));

  //    - `(FULL, LEFT)` = `rej_op2_middle`; `(FULL, FULL)` = both reject!
  EXPECT_FALSE(IsJoinAssociative(JoinType::FULL, JoinType::LEFT, true, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::FULL, JoinType::LEFT, false, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::FULL, JoinType::FULL, true, false));
  EXPECT_FALSE(IsJoinAssociative(JoinType::FULL, JoinType::FULL, false, true));
  EXPECT_TRUE(IsJoinAssociative(JoinType::FULL, JoinType::FULL, true, true));

  // 3. Left-Asscom (MN13 Table 3):
  //    - `(LEFT, INNER)` = true, `(LEFT, LEFT)` = true, `(SEMI/ANTI, INNER/LEFT)` = true.
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::INNER, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::LEFT, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::SEMI, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::SEMI, JoinType::INNER, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::ANTI, JoinType::LEFT, false, false));

  //    - CRITICAL MN13 Table 3 distinction:
  //      `(FULL, LEFT)` requires `rej_op2_left` (NOT `rej_op1_left`),
  //      `(LEFT, FULL)` requires `rej_op1_left` (NOT `rej_op2_left`)!
  EXPECT_FALSE(IsJoinLeftAsscom(JoinType::FULL, JoinType::LEFT, true, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::FULL, JoinType::LEFT, false, true));
  EXPECT_FALSE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::FULL, false, true));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::FULL, true, false));
  EXPECT_FALSE(IsJoinLeftAsscom(JoinType::FULL, JoinType::FULL, true, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::FULL, JoinType::FULL, true, true));

  // 4. Right-Asscom (MN13 Table 4):
  EXPECT_TRUE(IsJoinRightAsscom(JoinType::INNER, JoinType::INNER, false, false));
  EXPECT_FALSE(IsJoinRightAsscom(JoinType::LEFT, JoinType::LEFT, true, true));
  EXPECT_FALSE(IsJoinRightAsscom(JoinType::FULL, JoinType::FULL, true, false));
  EXPECT_TRUE(IsJoinRightAsscom(JoinType::FULL, JoinType::FULL, true, true));
}

TEST(Phase44bDphypAndParetoTest,
     HypergraphCdcConflictRulesScopedEcAndSafetyGuards) {
  OptimizerContext ctx;
  auto ta = MakeTestTable(1, "a");
  auto tb = MakeTestTable(2, "b");
  auto tc = MakeTestTable(3, "c");

  // 1. `(A LEFT B ON a.k = b.k) INNER C ON a.k = c.k`:
  //    Legal l-asscom reordering `(A INNER C) LEFT B` MUST be valid, while
  //    `(B INNER C)` and `(A LEFT C)` MUST be blocked!
  {
    auto ab = std::make_unique<LogicalJoin>(
        JoinType::LEFT, MakeColEq(10, 1, 20, 1), MakeGet(ta, 10),
        MakeGet(tb, 20));
    auto abc = std::make_unique<LogicalJoin>(
        JoinType::INNER, MakeColEq(10, 1, 30, 1), std::move(ab),
        MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    ASSERT_EQ(hg.leaves.size(), 3u);
    ASSERT_EQ(hg.edges.size(), 2u);

    const NodeSet A = SingleBit(0);
    const NodeSet B = SingleBit(1);
    const NodeSet C = SingleBit(2);

    // `(A, C)` is legally joinable as `INNER`!
    const ApplicableSplit ac = hg.FindApplicableEdges(A, C);
    EXPECT_TRUE(ac.valid);
    EXPECT_EQ(ac.join_type, JoinType::INNER);

    // Then `({A, C}, B)` is legally joinable as `LEFT`!
    const ApplicableSplit ac_b = hg.FindApplicableEdges(A | C, B);
    EXPECT_TRUE(ac_b.valid);
    EXPECT_EQ(ac_b.join_type, JoinType::LEFT);

    // Reversed `(B, A | C)` for directed `LEFT` MUST be rejected!
    EXPECT_FALSE(hg.FindApplicableEdges(B, A | C).valid);
    // Unconnected `(B, C)` MUST be rejected!
    EXPECT_FALSE(hg.FindApplicableEdges(B, C).valid);
  }

  // 2. Non-null-rejecting `(A LEFT B ON a.k = b.k) LEFT C ON b.k IS NOT
  //    DISTINCT FROM c.k`: `ass(LEFT, LEFT)` MUST be blocked so `(B LEFT C)`
  //    is forbidden before `A`!
  {
    auto ab = std::make_unique<LogicalJoin>(
        JoinType::LEFT, MakeColEq(10, 1, 20, 1), MakeGet(ta, 10),
        MakeGet(tb, 20));
    auto abc = std::make_unique<LogicalJoin>(
        JoinType::LEFT,
        MakeColEq(20, 1, 30, 1, BinaryOp::IS_NOT_DISTINCT_FROM), std::move(ab),
        MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    const NodeSet A = SingleBit(0);
    const NodeSet B = SingleBit(1);
    const NodeSet C = SingleBit(2);

    // `(B, C)` MUST be blocked (`tes` absorbed `A` via `!IsJoinAssociative`).
    EXPECT_FALSE(hg.FindApplicableEdges(B, C).valid);
    // Original order `(A, B)` then `(A | B, C)` MUST stay valid.
    EXPECT_TRUE(hg.FindApplicableEdges(A, B).valid);
    EXPECT_TRUE(hg.FindApplicableEdges(A | B, C).valid);
  }

  // 3. Pure `INNER` chain `(A INNER B ON a.k = b.k) INNER C ON b.k = c.k`:
  //    Scoped `InnerEcGroup` unlocks transitive `(A, C)` edge `a.k = c.k`!
  //    Meanwhile adding a faulting `1 / b.v = 1` on `(A INNER B)` blocks
  //    `InnerEcGroup` so `(A, C)` CANNOT bypass the faulting predicate!
  {
    auto ab = std::make_unique<LogicalJoin>(
        JoinType::INNER, MakeColEq(10, 1, 20, 1), MakeGet(ta, 10),
        MakeGet(tb, 20));
    auto abc = std::make_unique<LogicalJoin>(
        JoinType::INNER, MakeColEq(20, 1, 30, 1), std::move(ab),
        MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    EXPECT_EQ(hg.ec_groups.size(), 1u);
    const NodeSet A = SingleBit(0);
    const NodeSet C = SingleBit(2);
    const ApplicableSplit ac = hg.FindApplicableEdges(A, C);
    EXPECT_TRUE(ac.valid);
    EXPECT_EQ(ac.join_type, JoinType::INNER);
    EXPECT_EQ(ac.ec_group_ids.size(), 1u);
  }
  {
    // Unsafe `1 / b.v = 1` on `(A INNER B)` MUST prevent `(A, C)` bypass!
    auto div_expr = std::make_unique<BoundBinaryExpr>(
        BinaryOp::DIV, LogicalType{TypeId::INT4},
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)),
        std::make_unique<BoundColumnRefExpr>(ColumnBinding{20, 2},
                                             LogicalType{TypeId::INT4}, "v"));
    auto fault_pred = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, std::move(div_expr),
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)));
    auto ab_cond = std::make_unique<BoundBoolExpr>(
        BoolOp::AND, MakeColEq(10, 1, 20, 1), std::move(fault_pred));
    auto ab = std::make_unique<LogicalJoin>(
        JoinType::INNER, std::move(ab_cond), MakeGet(ta, 10), MakeGet(tb, 20));
    auto abc = std::make_unique<LogicalJoin>(
        JoinType::INNER, MakeColEq(20, 1, 30, 1), std::move(ab),
        MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    const NodeSet A = SingleBit(0);
    const NodeSet B = SingleBit(1);
    const NodeSet C = SingleBit(2);
    EXPECT_FALSE(hg.FindApplicableEdges(A, C).valid);
    EXPECT_FALSE(hg.FindApplicableEdges(B, C).valid);
    EXPECT_TRUE(hg.FindApplicableEdges(A, B).valid);
    EXPECT_TRUE(hg.FindApplicableEdges(A | B, C).valid);
  }

  // 4. Lossless `RIGHT JOIN` tagging: `A RIGHT B` normalizes internally to
  //    `B LEFT A` with `originally_right_join == true`.
  {
    auto ab = std::make_unique<LogicalJoin>(
        JoinType::RIGHT, MakeColEq(10, 1, 20, 1), MakeGet(ta, 10),
        MakeGet(tb, 20));
    JoinHypergraph hg = JoinHypergraph::Build(std::move(ab), nullptr, ctx);
    ASSERT_EQ(hg.edges.size(), 1u);
    EXPECT_EQ(hg.edges[0].join_type, JoinType::LEFT);
    EXPECT_TRUE(hg.edges[0].originally_right_join);
    // Leaf 0 is `B` (preserved), Leaf 1 is `A` (nullable).
    const ApplicableSplit ba =
        hg.FindApplicableEdges(SingleBit(0), SingleBit(1));
    EXPECT_TRUE(ba.valid);
    EXPECT_TRUE(ba.originally_right_join);
    EXPECT_FALSE(hg.FindApplicableEdges(SingleBit(1), SingleBit(0)).valid);
  }
}

}  // namespace
}  // namespace rocksql
