#pragma once

// =============================================================================
// optimizer/analysis/correl_analysis.hpp — Subquery Correlation Analysis & Rewrite Utils
// =============================================================================
//
// Private to `src/optimizer/`. Houses depth-aware outer-reference inspection,
// outer-binding rewriting, fault-safety & at-most-one-row cardinality proofs,
// and binding-preserving plan construction helpers shared by
// `subquery_decorrelate.cpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "common/types/type.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql::optimizer_detail {

struct ColumnRefTemplate {
  ColumnBinding binding;
  LogicalType type;
  std::string name;
};

using OuterBindingMap =
    ankerl::unordered_dense::map<ColumnBinding, ColumnRefTemplate>;

// Negates a SQL comparison operator for De Morgan's law on `ALL`:
//   `x op ALL (S)`  <=>  `NOT (x neg_op ANY (S))`
[[nodiscard]] BinaryOp NegateComparisonOp(BinaryOp op) noexcept;

[[nodiscard]] bool ContainsSubqueryExpr(const BoundExpr* expr) noexcept;

// Visits every `BoundOuterColRefExpr` inside `expr` (including inside nested
// `BoundSubqueryExpr::subquery` trees, incrementing depth across subquery and
// `LATERAL` boundaries) and invokes `fn(oref, relative_depth)` where
// `relative_depth == oref.outer_depth - depth_offset`.
template <typename Fn>
void VisitOuterRefsInExpr(const BoundExpr* expr, uint32_t depth_offset,
                          Fn&& fn) {
  if (expr == nullptr) {
    return;
  }

  VisitBoundExpr(*expr, [&](const BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
      if (oref.outer_depth > depth_offset) {
        fn(oref, oref.outer_depth - depth_offset);
      }
      return VisitControl::CONTINUE;
    }

    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        VisitBoundSelectAtDepth(
            *sub.subquery, depth_offset + 1,
            [&](const BoundExpr& inner_e, uint32_t cur_offset) {
              VisitBoundExpr(
                  inner_e, [&](const BoundExpr& inner_node) -> VisitControl {
                    if (inner_node.kind == BoundExprKind::OUTER_COLUMN_REF) {
                      const auto& oref =
                          static_cast<const BoundOuterColRefExpr&>(inner_node);
                      if (oref.outer_depth > cur_offset) {
                        fn(oref, oref.outer_depth - cur_offset);
                      }
                      return VisitControl::CONTINUE;
                    }
                    if (inner_node.kind == BoundExprKind::SUBQUERY) {
                      const auto& nested =
                          static_cast<const BoundSubqueryExpr&>(inner_node);
                      if (nested.test_expr != nullptr) {
                        VisitOuterRefsInExpr(nested.test_expr.get(), cur_offset,
                                             fn);
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    return VisitControl::CONTINUE;
                  });
            });
      }
      if (sub.test_expr != nullptr) {
        VisitOuterRefsInExpr(sub.test_expr.get(), depth_offset, fn);
      }
      return VisitControl::SKIP_CHILDREN;
    }

    return VisitControl::CONTINUE;
  });
}

[[nodiscard]] bool ExprHasOuterRefAtDepth(const BoundExpr* expr,
                                          uint32_t target_depth) noexcept;

[[nodiscard]] bool ExprHasOuterRefAtMinDepth(const BoundExpr* expr,
                                             uint32_t min_depth) noexcept;

[[nodiscard]] std::vector<ColumnBinding> CollectOrderedOuterBindingsAtDepth(
    const LogicalPlanNode* node, uint32_t target_depth);

[[nodiscard]] bool PlanHasOuterRefAtDepth(const LogicalPlanNode* node,
                                          uint32_t target_depth);

[[nodiscard]] bool PlanHasOuterRefAtMinDepth(const LogicalPlanNode* node,
                                             uint32_t min_depth);

void RewriteOuterRefsInExprImpl(std::unique_ptr<BoundExpr>& expr,
                                uint32_t target_depth,
                                const OuterBindingMap* corr_map,
                                bool decrement_deeper);

void RewriteOuterRefsInExpr(std::unique_ptr<BoundExpr>& expr,
                            const OuterBindingMap& corr_map,
                            bool decrement_deeper = true);

// Canonical PostgreSQL As-Of `LATERAL ... LIMIT 1` pattern extracted from a
// `LogicalDependentJoin` (`INNER` or `LEFT` with `condition == nullptr` or
// constant `true`). Shared between `subquery_decorrelate.cpp` (which keeps the
// `LogicalDependentJoin` intact instead of running quadratic Neumann-Kemper
// domain unnesting) and `physical_optimizer.cpp` (which lowers it into
// streaming `PhysicalAsOfJoinNode`).
struct AsOfLateralPattern {
  JoinType join_type = JoinType::LEFT;
  BinaryOp asof_op =
      BinaryOp::LTE;  // Always `right_asof_key <op> left_asof_key`
  std::vector<std::unique_ptr<BoundExpr>>
      left_equi_keys;  // Rewritten to left bindings
  std::vector<std::unique_ptr<BoundExpr>>
      right_equi_keys;                        // Over `base_rhs` bindings
  std::unique_ptr<BoundExpr> left_asof_key;   // Rewritten to left bindings
  std::unique_ptr<BoundExpr> right_asof_key;  // Over `base_rhs` bindings
  std::vector<BoundOrderByItem>
      right_tie_breakers;  // Secondary ORDER BY items over `base_rhs`
  std::vector<std::unique_ptr<BoundExpr>>
      pure_rhs_filters;  // Uncorrelated RHS filter conjuncts
  const LogicalPlanNode* base_rhs =
      nullptr;  // Uncorrelated RHS plan below filters
  bool needs_projection = false;
  std::vector<std::unique_ptr<BoundExpr>>
      final_rhs_exprs;  // Output RHS exprs over `base_rhs`
};

// Recognizes canonical PostgreSQL As-Of `LATERAL ... LIMIT 1` joins:
//   `LogicalSubquery* -> LogicalLimit(1, offset==null) ->
//    [optional StripProjection] -> LogicalSort(r_asof DESC|ASC, ties...) ->
//    [optional InnerProjection] -> LogicalFilter*(equi & asof & rhs_only) ->
//    <uncorrelated base_rhs>`
// Returns `std::nullopt` if `dj` does not match all safety & monotonicity rules.
[[nodiscard]] std::optional<AsOfLateralPattern> ExtractAsOfLateralPattern(
    const LogicalDependentJoin& dj);

void DecrementOuterDepthsInPlan(LogicalPlanNode* node, uint32_t min_depth);

void RewriteLocalColumnRefs(
    std::unique_ptr<BoundExpr>& expr,
    const ankerl::unordered_dense::map<ColumnBinding, ColumnRefTemplate>&
        local_map);

[[nodiscard]] std::optional<int64_t> ExtractConstantNonNegativeLimit(
    const BoundExpr* expr) noexcept;

[[nodiscard]] bool TableRefHasTableFunc(const BoundTableRef* ref) noexcept;

[[nodiscard]] bool SubqueryMayRaiseRuntimeError(const BoundSelect& sel);

[[nodiscard]] bool IsGuaranteedAtMostOneRow(const BoundSelect& sel) noexcept;

[[nodiscard]] bool IsGuaranteedAtMostOneRowPlan(
    const LogicalPlanNode* node) noexcept;

[[nodiscard]] bool IsUnsafeToSubstituteExpr(const BoundExpr* expr) noexcept;

[[nodiscard]] std::unique_ptr<BoundExpr> BuildNotDistinctJoinCondition(
    const std::vector<ColumnBinding>& lhs_bindings,
    const std::vector<ColumnSchema>& lhs_schema,
    const std::vector<ColumnBinding>& rhs_bindings,
    const std::vector<ColumnSchema>& rhs_schema);

[[nodiscard]] std::unique_ptr<BoundExpr> CombineTwoPredicates(
    std::unique_ptr<BoundExpr> a, std::unique_ptr<BoundExpr> b);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> MakeSelectBindingsProjection(
    std::unique_ptr<LogicalPlanNode> child,
    const std::vector<ColumnSchema>& out_schema,
    const std::vector<ColumnBinding>& out_bindings);

}  // namespace rocksql::optimizer_detail
