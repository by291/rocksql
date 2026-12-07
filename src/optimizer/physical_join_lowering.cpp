// =============================================================================
// optimizer/physical_join_lowering.cpp — Physical Join Algorithm Selection
// =============================================================================
//
// Competes `PhysicalHashJoinNode`, streaming `PhysicalMergeJoinNode`, and
// `PhysicalNestedLoopJoinNode` under required output ordering and enclosing
// LIMIT bounds.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical_optimizer_internal.hpp"
#include "optimizer/physical_properties.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "optimizer/physical_expr_lowering.hpp"
#include "optimizer/physical_lowering_helpers.hpp"
#include "planner/physical_expr.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using optimizer_detail::ExprHasVolatileOrSubquery;
using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

JoinType FlipOuterJoinType(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::LEFT:
      return JoinType::RIGHT;
    case JoinType::RIGHT:
      return JoinType::LEFT;
    case JoinType::INNER:
    case JoinType::FULL:
    case JoinType::CROSS:
    case JoinType::SEMI:
    case JoinType::ANTI:
    case JoinType::MARK:
    case JoinType::SINGLE:
      return jt;
  }
  return jt;
}

// Returns true iff `expr` references at least one binding and all referenced
// bindings belong exclusively to `allowed_slots`.
bool ExprUsesOnlyBindings(const BoundExpr* expr, const SlotMap& allowed_slots) {
  std::unordered_set<ColumnBinding> refs;
  CollectReferencedBindings(expr, &refs);
  if (refs.empty()) {
    return false;
  }
  for (const ColumnBinding& b : refs) {
    if (!allowed_slots.contains(b)) {
      return false;
    }
  }
  return true;
}

// Returns the underlying `BoundColumnRefExpr` if `expr` is either a direct
// `BoundColumnRefExpr` with a valid `ColumnBinding` or a strictly
// order-preserving lossless widening cast (`INT4 -> INT8`).
const BoundColumnRefExpr* AsOrderPreservingColRef(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return nullptr;
  }
  if (expr->kind == BoundExprKind::COLUMN_REF) {
    const auto* ref = static_cast<const BoundColumnRefExpr*>(expr);
    return ref->binding.IsValid() ? ref : nullptr;
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.return_type.id == TypeId::INT8 && cast.arg != nullptr &&
        cast.arg->return_type.id == TypeId::INT4 &&
        cast.arg->kind == BoundExprKind::COLUMN_REF) {
      const auto* ref = static_cast<const BoundColumnRefExpr*>(cast.arg.get());
      return ref->binding.IsValid() ? ref : nullptr;
    }
  }
  return nullptr;
}

// Wraps `child` in an explicit `PhysicalSortNode` over resolved `key_exprs`
// and `key_order_specs` and annotates its CBO cost.
std::unique_ptr<PhysicalPlanNode> WrapChildWithMergeSort(
    std::unique_ptr<PhysicalPlanNode> child,
    const std::vector<std::unique_ptr<PhysicalExpr>>& resolved_keys,
    const std::vector<MergeKeyOrder>& key_order_specs,
    const LowerContext& lctx) {
  std::vector<PhysicalOrderByItem> sort_items;
  sort_items.reserve(resolved_keys.size());
  for (size_t i = 0; i < resolved_keys.size(); ++i) {
    sort_items.push_back(PhysicalOrderByItem{
        resolved_keys[i] ? resolved_keys[i]->Clone() : nullptr,
        key_order_specs[i].is_desc, key_order_specs[i].nulls_first});
  }
  auto sort_node =
      std::make_unique<PhysicalSortNode>(std::move(sort_items), std::move(child));
  AnnotateNodeCost(sort_node.get(), lctx);
  return sort_node;
}

// Returns true iff `id` is an ordered scalar type supported by
// `PhysicalRangeJoin`'s sorted / Max-Hi interval index.
bool IsRangeJoinOrderedType(TypeId id) noexcept {
  switch (id) {
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::TEXT:
    case TypeId::UUID:
      return true;
    default:
      return false;
  }
}

bool IsInequalityOp(BinaryOp op) noexcept {
  return op == BinaryOp::LT || op == BinaryOp::LTE || op == BinaryOp::GT ||
         op == BinaryOp::GTE;
}

BinaryOp FlipInequalityOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

bool IsLowerBoundOp(BinaryOp op) noexcept {
  return op == BinaryOp::GTE || op == BinaryOp::GT;
}

bool IsUpperBoundOp(BinaryOp op) noexcept {
  return op == BinaryOp::LTE || op == BinaryOp::LT;
}

// Extracted logical RangeJoin specification prior to physical slot resolution.
struct ExtractedRangeSpec {
  RangeJoinMode mode = RangeJoinMode::SINGLE_INEQ;
  bool build_is_left = false;
  std::unique_ptr<BoundExpr> probe_range_key;
  std::unique_ptr<BoundExpr> build_lo_key;
  std::unique_ptr<BoundExpr> build_hi_key;
  BinaryOp lo_op = BinaryOp::LT;
  BinaryOp hi_op = BinaryOp::LTE;
  std::vector<std::unique_ptr<BoundExpr>> remaining_residual;
};

// Scans `conjuncts` for an `INTERVAL` (`p >=/> b_lo AND p <=/< b_hi`, priority
// 1) or `SINGLE_INEQ` (`p <op> b_lo`, priority 2) range predicate between
// `left_slots` and `right_slots`. For `SEMI`/`ANTI`, logical right is strictly
// pinned as Build (`build_is_left = false`).
std::optional<ExtractedRangeSpec> TryExtractRangeJoinSpec(
    JoinType join_type, const SlotMap& left_slots, const SlotMap& right_slots,
    const std::vector<const BoundExpr*>& conjuncts, double left_rows,
    double right_rows) {
  if (join_type != JoinType::INNER && join_type != JoinType::LEFT &&
      join_type != JoinType::RIGHT && join_type != JoinType::FULL &&
      join_type != JoinType::SEMI && join_type != JoinType::ANTI) {
    return std::nullopt;
  }

  const bool right_build_pinned =
      (join_type == JoinType::SEMI || join_type == JoinType::ANTI);

  // Normalized inequality conjunct: `left_expr <op_l_to_r> right_expr`.
  struct NormIneq {
    size_t conjunct_idx = 0;
    const BoundExpr* left_expr = nullptr;
    const BoundExpr* right_expr = nullptr;
    BinaryOp op_l_to_r = BinaryOp::LT;
  };

  std::vector<NormIneq> ineqs;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    const BoundExpr* c = conjuncts[i];
    if (c == nullptr || c->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
    if (!IsInequalityOp(bin.op) || bin.left == nullptr ||
        bin.right == nullptr ||
        bin.left->return_type != bin.right->return_type ||
        !IsRangeJoinOrderedType(bin.left->return_type.id) ||
        ExprHasVolatileOrSubquery(bin.left.get()) ||
        ExprHasVolatileOrSubquery(bin.right.get())) {
      continue;
    }

    if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
        ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
      ineqs.push_back(NormIneq{i, bin.left.get(), bin.right.get(), bin.op});
    } else if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
               ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
      ineqs.push_back(NormIneq{i, bin.right.get(), bin.left.get(),
                               FlipInequalityOp(bin.op)});
    }
  }

  if (ineqs.empty()) {
    return std::nullopt;
  }

  auto build_residual_except = [&](size_t skip_a, size_t skip_b) {
    std::vector<std::unique_ptr<BoundExpr>> rem;
    rem.reserve(conjuncts.size());
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (i == skip_a || i == skip_b || conjuncts[i] == nullptr) {
        continue;
      }
      rem.push_back(conjuncts[i]->Clone());
    }
    return rem;
  };

  // Priority 1a: INTERVAL with Probe = logical Left, Build = logical Right
  // (`left_expr >=/> right_lo AND left_expr <=/< right_hi`). Allowed for ALL 6
  // join types including `SEMI`/`ANTI`.
  for (size_t i = 0; i < ineqs.size(); ++i) {
    if (!IsLowerBoundOp(ineqs[i].op_l_to_r)) {
      continue;
    }
    for (size_t j = 0; j < ineqs.size(); ++j) {
      if (i == j || !IsUpperBoundOp(ineqs[j].op_l_to_r)) {
        continue;
      }
      if (BoundExprEquals(*ineqs[i].left_expr, *ineqs[j].left_expr)) {
        ExtractedRangeSpec spec;
        spec.mode = RangeJoinMode::INTERVAL;
        spec.build_is_left = false;
        spec.probe_range_key = ineqs[i].left_expr->Clone();
        spec.build_lo_key = ineqs[i].right_expr->Clone();
        spec.build_hi_key = ineqs[j].right_expr->Clone();
        spec.lo_op = ineqs[i].op_l_to_r;
        spec.hi_op = ineqs[j].op_l_to_r;
        spec.remaining_residual =
            build_residual_except(ineqs[i].conjunct_idx, ineqs[j].conjunct_idx);
        return spec;
      }
    }
  }

  // Priority 1b: INTERVAL with Probe = logical Right, Build = logical Left
  // (`right_expr >=/> left_lo AND right_expr <=/< left_hi`), when not pinned.
  if (!right_build_pinned) {
    for (size_t i = 0; i < ineqs.size(); ++i) {
      const BinaryOp r_lo_op = FlipInequalityOp(ineqs[i].op_l_to_r);
      if (!IsLowerBoundOp(r_lo_op)) {
        continue;
      }
      for (size_t j = 0; j < ineqs.size(); ++j) {
        if (i == j) {
          continue;
        }
        const BinaryOp r_hi_op = FlipInequalityOp(ineqs[j].op_l_to_r);
        if (!IsUpperBoundOp(r_hi_op)) {
          continue;
        }
        if (BoundExprEquals(*ineqs[i].right_expr, *ineqs[j].right_expr)) {
          ExtractedRangeSpec spec;
          spec.mode = RangeJoinMode::INTERVAL;
          spec.build_is_left = true;
          spec.probe_range_key = ineqs[i].right_expr->Clone();
          spec.build_lo_key = ineqs[i].left_expr->Clone();
          spec.build_hi_key = ineqs[j].left_expr->Clone();
          spec.lo_op = r_lo_op;
          spec.hi_op = r_hi_op;
          spec.remaining_residual = build_residual_except(
              ineqs[i].conjunct_idx, ineqs[j].conjunct_idx);
          return spec;
        }
      }
    }
  }

  // Priority 2: SINGLE_INEQ on the first eligible inequality conjunct, choosing
  // the smaller estimated side as Build (or logical right for `SEMI`/`ANTI`).
  const NormIneq& chosen = ineqs.front();
  const bool build_is_left =
      right_build_pinned ? false : (left_rows <= right_rows);

  ExtractedRangeSpec spec;
  spec.mode = RangeJoinMode::SINGLE_INEQ;
  spec.build_is_left = build_is_left;
  if (build_is_left) {
    spec.probe_range_key = chosen.right_expr->Clone();
    spec.build_lo_key = chosen.left_expr->Clone();
    spec.lo_op = FlipInequalityOp(chosen.op_l_to_r);
  } else {
    spec.probe_range_key = chosen.left_expr->Clone();
    spec.build_lo_key = chosen.right_expr->Clone();
    spec.lo_op = chosen.op_l_to_r;
  }
  spec.remaining_residual =
      build_residual_except(chosen.conjunct_idx, std::numeric_limits<size_t>::max());
  return spec;
}

// Helper materializing a `PhysicalRangeJoinNode` from an `ExtractedRangeSpec`,
// optional logical equi keys, and lowered logical left/right children.
Result<std::unique_ptr<PhysicalRangeJoinNode>> BuildPhysicalRangeJoinNode(
    const LogicalJoin& join, ExtractedRangeSpec spec,
    const std::vector<std::unique_ptr<BoundExpr>>& logical_left_keys,
    const std::vector<std::unique_ptr<BoundExpr>>& logical_right_keys,
    const SlotMap& left_slots, const SlotMap& right_slots,
    const SlotMap& combined_slots, std::unique_ptr<PhysicalPlanNode> left_phys,
    std::unique_ptr<PhysicalPlanNode> right_phys, const LowerContext& lctx) {
  const bool is_right_build_pinned =
      (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);
  const bool build_is_left =
      is_right_build_pinned ? false : spec.build_is_left;

  const SlotMap& build_slots = build_is_left ? left_slots : right_slots;
  const SlotMap& probe_slots = build_is_left ? right_slots : left_slots;

  auto build_equi_res = LowerBoundExprListToPhysical(
      build_is_left ? logical_left_keys : logical_right_keys, build_slots, lctx);
  if (!build_equi_res.ok()) {
    return build_equi_res.status();
  }
  auto probe_equi_res = LowerBoundExprListToPhysical(
      build_is_left ? logical_right_keys : logical_left_keys, probe_slots, lctx);
  if (!probe_equi_res.ok()) {
    return probe_equi_res.status();
  }
  auto probe_range_res = LowerBoundExprToPhysical(spec.probe_range_key.get(),
                                                  probe_slots, lctx);
  if (!probe_range_res.ok()) {
    return probe_range_res.status();
  }
  auto build_lo_res =
      LowerBoundExprToPhysical(spec.build_lo_key.get(), build_slots, lctx);
  if (!build_lo_res.ok()) {
    return build_lo_res.status();
  }
  std::unique_ptr<PhysicalExpr> build_hi_phys;
  if (spec.build_hi_key != nullptr) {
    auto build_hi_res =
        LowerBoundExprToPhysical(spec.build_hi_key.get(), build_slots, lctx);
    if (!build_hi_res.ok()) {
      return build_hi_res.status();
    }
    build_hi_phys = std::move(build_hi_res).value();
  }
  auto residual_res = LowerBoundExprListToPhysical(spec.remaining_residual,
                                                   combined_slots, lctx);
  if (!residual_res.ok()) {
    return residual_res.status();
  }

  JoinType phys_jt = join.join_type;
  bool output_build_first = true;
  std::unique_ptr<PhysicalPlanNode> build_child;
  std::unique_ptr<PhysicalPlanNode> probe_child;

  if (build_is_left) {
    build_child = std::move(left_phys);
    probe_child = std::move(right_phys);
    output_build_first = true;
  } else {
    build_child = std::move(right_phys);
    probe_child = std::move(left_phys);
    phys_jt = is_right_build_pinned ? join.join_type
                                    : FlipOuterJoinType(join.join_type);
    output_build_first = false;
  }

  auto rj_node = std::make_unique<PhysicalRangeJoinNode>(
      phys_jt, spec.mode, std::move(build_equi_res).value(),
      std::move(probe_equi_res).value(), std::move(probe_range_res).value(),
      std::move(build_lo_res).value(), std::move(build_hi_phys), spec.lo_op,
      spec.hi_op, CombinePhysicalAndConjuncts(std::move(residual_res).value()),
      output_build_first, join.schema, std::move(build_child),
      std::move(probe_child));
  AnnotateNodeCost(rj_node.get(), lctx);
  return rj_node;
}

}  // namespace

// Lowers a `LogicalJoin` into the lowest-cost physical operator among:
//   - `PhysicalNestedLoopJoinNode` (for `CROSS` and pure non-equi joins),
//   - `PhysicalHashJoinNode` (with build/probe orientation chosen by cardinality),
//   - Streaming `PhysicalMergeJoinNode` (eligible for all 6 join types whenever
//     typed equi-keys exist, aligning key order with `required_order` and
//     factoring in downstream Sort-avoidance & `enclosing_limit_rows`).
Result<LoweredPlan> LowerJoinNode(const LogicalJoin& join,
                                  const OrderSpec& required_order,
                                  std::optional<double> enclosing_limit_rows,
                                  const LowerContext& lctx) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalJoin expected 2 children");
  }

  auto left_slots_res =
      BuildSlotMap(join.children[0]->bindings, "LogicalJoin.left");
  if (!left_slots_res.ok()) {
    return left_slots_res.status();
  }
  auto right_slots_res =
      BuildSlotMap(join.children[1]->bindings, "LogicalJoin.right");
  if (!right_slots_res.ok()) {
    return right_slots_res.status();
  }

  const SlotMap& left_slots = left_slots_res.value();
  const SlotMap& right_slots = right_slots_res.value();

  // Residual conditions and NestedLoopJoin predicates ALWAYS evaluate over
  // `logical_left || logical_right`, independent of Build/Probe flip or
  // `SEMI`/`ANTI` output truncation.
  std::vector<ColumnBinding> combined_bindings = join.children[0]->bindings;
  combined_bindings.insert(combined_bindings.end(),
                           join.children[1]->bindings.begin(),
                           join.children[1]->bindings.end());
  auto combined_slots_res =
      BuildSlotMap(combined_bindings, "LogicalJoin.combined");
  if (!combined_slots_res.ok()) {
    return combined_slots_res.status();
  }
  const SlotMap& combined_slots = combined_slots_res.value();

  // Partition `ON` conjuncts into logical equi-join `(left_key, right_key)`
  // pairs (`=` with `null_safe = false`, or `IS NOT DISTINCT FROM` with
  // `null_safe = true`) vs residual non-equi filter predicates using stable
  // `ColumnBinding`s.
  std::vector<std::unique_ptr<BoundExpr>> logical_left_keys;
  std::vector<std::unique_ptr<BoundExpr>> logical_right_keys;
  std::vector<bool> logical_null_safe_keys;
  std::vector<std::unique_ptr<BoundExpr>> logical_residual;
  bool mark_uncorrelated_equi = false;

  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(join.condition.get(), &conjuncts);

    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        const bool is_eq = (bin.op == BinaryOp::EQ);
        const bool is_ndf = (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM);
        if ((is_eq || is_ndf) && bin.left != nullptr && bin.right != nullptr &&
            bin.left->return_type == bin.right->return_type) {
          if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
            logical_left_keys.push_back(bin.left->Clone());
            logical_right_keys.push_back(bin.right->Clone());
            logical_null_safe_keys.push_back(is_ndf);
            continue;
          }
          if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
            logical_left_keys.push_back(bin.right->Clone());
            logical_right_keys.push_back(bin.left->Clone());
            logical_null_safe_keys.push_back(is_ndf);
            continue;
          }
        }
      }
      logical_residual.push_back(c->Clone());
    }
  }

  // Fast path for uncorrelated `IN` / `NOT IN` / `= ANY` `MARK` joins:
  // when `condition == nullptr` and `mark_test_expr` is a single pure `EQ`
  // comparison `(left_expr = right_expr)`, promote it into a `HashJoin [MARK]`
  // key with `mark_uncorrelated_equi = true` (O(1) probe + Grace Hash spill +
  // exact 3VL via `build_row_count` / `build_has_null_key`).
  if (join.join_type == JoinType::MARK && join.condition == nullptr &&
      join.mark_null_aware && join.mark_test_expr != nullptr &&
      join.mark_test_expr->kind == BoundExprKind::BINARY) {
    const auto& bin = static_cast<const BoundBinaryExpr&>(*join.mark_test_expr);
    if (bin.op == BinaryOp::EQ && bin.left != nullptr && bin.right != nullptr &&
        bin.left->return_type == bin.right->return_type) {
      if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
          ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
        logical_left_keys.push_back(bin.left->Clone());
        logical_right_keys.push_back(bin.right->Clone());
        logical_null_safe_keys.push_back(false);
        mark_uncorrelated_equi = true;
      } else if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
                 ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
        logical_left_keys.push_back(bin.right->Clone());
        logical_right_keys.push_back(bin.left->Clone());
        logical_null_safe_keys.push_back(false);
        mark_uncorrelated_equi = true;
      }
    }
  }

  // Lower unordered baseline children once (used by NLJ, HashJoin, and fast
  // pre-sorted checks for MergeJoin).
  auto left_base_res =
      LowerLogicalNode(*join.children[0], OrderSpec{}, std::nullopt, lctx);
  if (!left_base_res.ok()) {
    return left_base_res.status();
  }
  auto right_base_res =
      LowerLogicalNode(*join.children[1], OrderSpec{}, std::nullopt, lctx);
  if (!right_base_res.ok()) {
    return right_base_res.status();
  }

  LoweredPlan left_base = std::move(left_base_res).value();
  LoweredPlan right_base = std::move(right_base_res).value();

  if (logical_left_keys.empty()) {
    // Pure non-equi joins: attempt to lower into `PhysicalRangeJoinNode`
    // (`INTERVAL` or `SINGLE_INEQ`) and compete on cost against
    // `PhysicalNestedLoopJoinNode`.
    if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
      std::vector<const BoundExpr*> all_conjuncts;
      CollectAndConjunctViews(join.condition.get(), &all_conjuncts);

      if (auto range_spec = TryExtractRangeJoinSpec(
              join.join_type, left_slots, right_slots, all_conjuncts,
              left_base.node->estimated_rows, right_base.node->estimated_rows);
          range_spec.has_value()) {
        // Estimate baseline NLJ cost before transferring child ownership.
        const CostEstimate l_est{left_base.node->estimated_rows,
                                 left_base.node->estimated_cost,
                                 left_base.node->estimated_startup_cost};
        const CostEstimate r_est{right_base.node->estimated_rows,
                                 right_base.node->estimated_cost,
                                 right_base.node->estimated_startup_cost};
        const LogicalColumnStatMap stat_map = [&]() {
          LogicalColumnStatMap m = CostModel::ResolveLogicalColumnStatMap(
              *join.children[0], lctx.opt_ctx);
          LogicalColumnStatMap rm = CostModel::ResolveLogicalColumnStatMap(
              *join.children[1], lctx.opt_ctx);
          for (auto& [k, v] : rm) {
            m.emplace(k, std::move(v));
          }
          return m;
        }();
        const CostEstimate nlj_est = CostModel::EstimateLogicalJoinStep(
            join.join_type, l_est, r_est, join.condition.get(), stat_map,
            /*is_hash_join=*/false, lctx.opt_ctx.config.cost,
            SelectivityConfigFrom(lctx.opt_ctx));

        auto rj_res = BuildPhysicalRangeJoinNode(
            join, std::move(*range_spec), /*logical_left_keys=*/{},
            /*logical_right_keys=*/{}, left_slots, right_slots, combined_slots,
            std::move(left_base.node), std::move(right_base.node), lctx);
        if (!rj_res.ok()) {
          return rj_res.status();
        }
        auto rj_node = std::move(rj_res).value();
        if (rj_node->estimated_cost <= nlj_est.cost) {
          return LoweredPlan{std::move(rj_node), PhysicalProperties{}};
        }

        // RangeJoin lost on cost (e.g., degenerate tiny input): recover
        // original logical left/right children for NLJ fallback.
        if (rj_node->output_build_first) {
          left_base.node = std::move(rj_node->children[0]);
          right_base.node = std::move(rj_node->children[1]);
        } else {
          left_base.node = std::move(rj_node->children[1]);
          right_base.node = std::move(rj_node->children[0]);
        }
      }
    }

    auto nlj_cond_res =
        LowerBoundExprToPhysical(join.condition.get(), combined_slots, lctx);
    if (!nlj_cond_res.ok()) {
      return nlj_cond_res.status();
    }
    auto nlj_mark_test_res = LowerBoundExprToPhysical(join.mark_test_expr.get(),
                                                      combined_slots, lctx);
    if (!nlj_mark_test_res.ok()) {
      return nlj_mark_test_res.status();
    }
    auto nlj_node = std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, std::move(nlj_cond_res).value(),
        std::move(left_base.node), std::move(right_base.node), join.schema,
        std::move(nlj_mark_test_res).value(), join.mark_null_aware);
    AnnotateNodeCost(nlj_node.get(), lctx);
    return LoweredPlan{std::move(nlj_node), PhysicalProperties{}};
  }

  // Align equi-join key permutation and per-key `{is_desc, nulls_first}` specs
  // with `required_order` when the join type preserves that side's key order.
  const size_t n_keys = logical_left_keys.size();
  std::vector<size_t> key_perm;
  std::vector<MergeKeyOrder> aligned_order_specs;
  key_perm.reserve(n_keys);
  aligned_order_specs.reserve(n_keys);
  std::vector<bool> key_used(n_keys, false);

  const bool left_preserved =
      (join.join_type == JoinType::INNER || join.join_type == JoinType::LEFT ||
       join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);
  const bool right_preserved =
      (join.join_type == JoinType::INNER || join.join_type == JoinType::RIGHT);

  for (const OrderKey& req : required_order.keys) {
    // Skip constant keys on the preserved side(s) (`WHERE a.k = 5 ORDER BY
    // a.k ASC, a.y DESC`) instead of prematurely terminating alignment.
    const bool req_is_const =
        (left_preserved &&
         IsBindingConstantInProps(left_base.props, req.binding)) ||
        (right_preserved &&
         IsBindingConstantInProps(right_base.props, req.binding));
    if (req_is_const) {
      continue;
    }

    bool matched = false;
    for (size_t i = 0; i < n_keys; ++i) {
      if (key_used[i]) {
        continue;
      }
      const auto* l_ref = AsOrderPreservingColRef(logical_left_keys[i].get());
      const auto* r_ref = AsOrderPreservingColRef(logical_right_keys[i].get());
      const bool hit_left =
          left_preserved && l_ref != nullptr && l_ref->binding == req.binding;
      const bool hit_right =
          right_preserved && r_ref != nullptr && r_ref->binding == req.binding;
      if (hit_left || hit_right) {
        key_used[i] = true;
        key_perm.push_back(i);
        aligned_order_specs.push_back(
            MergeKeyOrder{req.is_desc, req.nulls_first});
        matched = true;
        break;
      }
    }
    if (!matched) {
      break;
    }
  }
  for (size_t i = 0; i < n_keys; ++i) {
    if (!key_used[i]) {
      key_perm.push_back(i);
      aligned_order_specs.push_back(
          MergeKeyOrder{/*is_desc=*/false, /*nulls_first=*/false});
    }
  }

  // Reorder logical keys to match `key_perm` and construct child `OrderSpec`s
  // for pure `BoundColumnRefExpr` or lossless `INT4 -> INT8` widening-cast key
  // lists (arbitrary expressions always receive an explicit `PhysicalSortNode`).
  std::vector<std::unique_ptr<BoundExpr>> aligned_left_logical;
  std::vector<std::unique_ptr<BoundExpr>> aligned_right_logical;
  aligned_left_logical.reserve(n_keys);
  aligned_right_logical.reserve(n_keys);

  OrderSpec left_merge_req;
  OrderSpec right_merge_req;
  bool left_all_direct_cols = true;
  bool right_all_direct_cols = true;
  bool merge_keys_have_volatile = false;

  for (size_t k = 0; k < n_keys; ++k) {
    const size_t idx = key_perm[k];
    aligned_left_logical.push_back(logical_left_keys[idx]->Clone());
    aligned_right_logical.push_back(logical_right_keys[idx]->Clone());

    if (ExprHasVolatileOrSubquery(aligned_left_logical.back().get()) ||
        ExprHasVolatileOrSubquery(aligned_right_logical.back().get())) {
      merge_keys_have_volatile = true;
    }

    if (const auto* l_ref =
            AsOrderPreservingColRef(aligned_left_logical.back().get())) {
      left_merge_req.keys.push_back(OrderKey{
          l_ref->binding, aligned_order_specs[k].is_desc,
          aligned_order_specs[k].nulls_first});
    } else {
      left_all_direct_cols = false;
    }
    if (const auto* r_ref =
            AsOrderPreservingColRef(aligned_right_logical.back().get())) {
      right_merge_req.keys.push_back(OrderKey{
          r_ref->binding, aligned_order_specs[k].is_desc,
          aligned_order_specs[k].nulls_first});
    } else {
      right_all_direct_cols = false;
    }
  }
  if (!left_all_direct_cols) {
    left_merge_req.keys.clear();
  }
  if (!right_all_direct_cols) {
    right_merge_req.keys.clear();
  }

  // Lower keys and residual predicate for HashJoin.
  auto hash_left_keys_res =
      LowerBoundExprListToPhysical(logical_left_keys, left_slots, lctx);
  if (!hash_left_keys_res.ok()) {
    return hash_left_keys_res.status();
  }
  auto hash_right_keys_res =
      LowerBoundExprListToPhysical(logical_right_keys, right_slots, lctx);
  if (!hash_right_keys_res.ok()) {
    return hash_right_keys_res.status();
  }
  auto hash_residual_res =
      LowerBoundExprListToPhysical(logical_residual, combined_slots, lctx);
  if (!hash_residual_res.ok()) {
    return hash_residual_res.status();
  }
  auto hash_left_keys = std::move(hash_left_keys_res).value();
  auto hash_right_keys = std::move(hash_right_keys_res).value();
  auto hash_residual = std::move(hash_residual_res).value();

  // ---------------------------------------------------------------------------
  // Global Effective-Cost Pricing Across Join Candidates
  // ---------------------------------------------------------------------------
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;

  const CostEstimate l_base_est{left_base.node->estimated_rows,
                                left_base.node->estimated_cost,
                                left_base.node->estimated_startup_cost};
  const CostEstimate r_base_est{right_base.node->estimated_rows,
                                right_base.node->estimated_cost,
                                right_base.node->estimated_startup_cost};

  const auto combined_stat_map = [&]() {
    LogicalColumnStatMap m = CostModel::ResolveLogicalColumnStatMap(
        *join.children[0], lctx.opt_ctx);
    LogicalColumnStatMap rm = CostModel::ResolveLogicalColumnStatMap(
        *join.children[1], lctx.opt_ctx);
    for (auto& [k, v] : rm) {
      m.emplace(k, std::move(v));
    }
    return m;
  }();

  const double left_row_width =
      (left_base.node->estimated_row_width_bytes > 0.0)
          ? left_base.node->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                left_base.node->schema,
                CostModel::ResolvePhysicalColumnSources(*left_base.node,
                                                        lctx.opt_ctx));
  const double right_row_width =
      (right_base.node->estimated_row_width_bytes > 0.0)
          ? right_base.node->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                right_base.node->schema,
                CostModel::ResolvePhysicalColumnSources(*right_base.node,
                                                        lctx.opt_ctx));
  const double join_out_width = std::max(
      CostModel::kTupleHeaderOverheadBytes,
      left_row_width + right_row_width - CostModel::kTupleHeaderOverheadBytes);
  const bool unsafe_join_expr =
      CostModel::ExprHasUnsafeParallel(join.condition.get()) ||
      CostModel::ExprHasUnsafeParallel(join.mark_test_expr.get());
  const bool left_par_eligible =
      !unsafe_join_expr &&
      CostModel::PhysicalSubtreeHasParallelSource(*left_base.node, &lctx.opt_ctx);
  const bool right_par_eligible =
      !unsafe_join_expr && CostModel::PhysicalSubtreeHasParallelSource(
                               *right_base.node, &lctx.opt_ctx);

  auto effective_join_cost = [&](const CostEstimate& est, bool satisfies,
                                 bool output_parallel_eligible) -> double {
    if (!required_order.Empty()) {
      if (satisfies) {
        return enclosing_limit_rows.has_value()
                   ? CostModel::EstimateBoundedLimitCost(est,
                                                         *enclosing_limit_rows)
                         .cost
                   : est.cost;
      }
      return enclosing_limit_rows.has_value()
                 ? CostModel::EstimateTopNHeapCost(
                       est, *enclosing_limit_rows, cost_params, join_out_width,
                       lctx.opt_ctx.config.work_mem_bytes,
                       lctx.opt_ctx.config.max_parallel_workers,
                       output_parallel_eligible)
                       .cost
                 : CostModel::EstimateSortCost(
                       est, cost_params, join_out_width,
                       lctx.opt_ctx.config.work_mem_bytes,
                       lctx.opt_ctx.config.max_parallel_workers,
                       output_parallel_eligible)
                       .cost;
    }
    return enclosing_limit_rows.has_value()
               ? CostModel::EstimateBoundedLimitCost(est, *enclosing_limit_rows)
                     .cost
               : est.cost;
  };

  auto seqscan_penalty = [&](const PhysicalPlanNode* node) noexcept -> double {
    if (toggles.enable_seqscan || node == nullptr) {
      return 0.0;
    }
    return static_cast<double>(CountPhysicalSeqScans(node)) *
           cost_params.disable_cost;
  };
  const double base_seqscan_penalty =
      seqscan_penalty(left_base.node.get()) +
      seqscan_penalty(right_base.node.get());

  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx);
  JoinCostContext join_ctx;
  join_ctx.catalog = lctx.opt_ctx.catalog;
  join_ctx.snapshot_read_ts = lctx.opt_ctx.snapshot_read_ts;
  join_ctx.work_mem_bytes = lctx.opt_ctx.config.work_mem_bytes;
  join_ctx.max_parallel_workers = lctx.opt_ctx.config.max_parallel_workers;
  join_ctx.left_width_bytes = left_row_width;
  join_ctx.right_width_bytes = right_row_width;
  join_ctx.left_parallel_eligible = left_par_eligible;
  join_ctx.right_parallel_eligible = right_par_eligible;
  const CostEstimate hash_est = CostModel::EstimateLogicalJoinStep(
      join.join_type, l_base_est, r_base_est, join.condition.get(),
      combined_stat_map, /*is_hash_join=*/true, cost_params, sel_cfg,
      &join_ctx);
  bool hash_build_is_left = true;
  bool hash_spilled = false;
  // Honor DPhyp's Runtime Filter Build/Probe orientation & savings credit when
  // `PREFER_HASH_WITH_RF` is active and `enable_runtime_filter` is enabled.
  std::optional<bool> forced_rf_build;
  if (toggles.enable_runtime_filter &&
      join.order_hint == LogicalJoin::JoinOrderHint::PREFER_HASH_WITH_RF) {
    if (join.join_type == JoinType::INNER || join.join_type == JoinType::LEFT) {
      forced_rf_build = true;
    } else if (join.join_type == JoinType::SEMI ||
               join.join_type == JoinType::RIGHT) {
      forced_rf_build = false;
    }
  }
  const CostEstimate hash_step_est = CostModel::EstimateHashJoinStepCost(
      join.join_type, l_base_est, r_base_est, hash_est.rows, cost_params,
      &join_ctx, forced_rf_build, &hash_build_is_left, &hash_spilled);
  const CostEstimate eff_hash_est =
      forced_rf_build.has_value() ? hash_step_est : hash_est;
  const bool hash_build_outer =
      (join.join_type == JoinType::FULL) ||
      (join.join_type == JoinType::LEFT && hash_build_is_left) ||
      (join.join_type == JoinType::RIGHT && !hash_build_is_left);
  const bool hash_probe_par =
      !hash_build_outer && !hash_spilled &&
      (hash_build_is_left ? right_par_eligible : left_par_eligible);
  const double rf_credit =
      (toggles.enable_runtime_filter &&
       join.order_hint == LogicalJoin::JoinOrderHint::PREFER_HASH_WITH_RF)
          ? std::max(0.0, join.order_hint_credit)
          : 0.0;
  const double hash_eff_cost =
      std::max(0.01,
               effective_join_cost(eff_hash_est, /*satisfies=*/false,
                                   hash_probe_par) -
                   rf_credit) +
      base_seqscan_penalty +
      (toggles.enable_hashjoin ? 0.0 : cost_params.disable_cost);

  // ---------------------------------------------------------------------------
  // Candidate 1: Evaluate Streaming `PhysicalMergeJoinNode`
  // ---------------------------------------------------------------------------
  // Disqualify `MergeJoin` when any join key contains a `VOLATILE` function or
  // subquery, since `WrapChildWithMergeSort` + `MergeJoinSource` would evaluate
  // the key expression twice per row and break sortedness / side effects.
  const bool left_base_ordered =
      left_all_direct_cols && OrderSatisfies(left_base.props, left_merge_req);
  const bool right_base_ordered =
      right_all_direct_cols && OrderSatisfies(right_base.props, right_merge_req);

  // Determine whether we should probe ordered child plans for MergeJoin.
  // Leaf-only children (no nested `LogicalJoin`) are O(1) to probe; nested
  // join children use `lctx.merge_explore_budget` to bound total work to O(N).
  auto can_probe_ordered_child = [&](const LogicalPlanNode& child) -> bool {
    if (!SubtreeContainsJoin(&child)) {
      return true;
    }
    if (lctx.merge_explore_budget != nullptr && *lctx.merge_explore_budget > 0) {
      --(*lctx.merge_explore_budget);
      return true;
    }
    return false;
  };

  bool has_null_safe_key = false;
  for (bool ns : logical_null_safe_keys) {
    if (ns) {
      has_null_safe_key = true;
      break;
    }
  }
  const bool merge_eligible =
      (!merge_keys_have_volatile && !has_null_safe_key &&
       join.join_type != JoinType::MARK && join.join_type != JoinType::SINGLE);
  // Skip MergeJoin child-order probing when `enable_mergejoin == false` while
  // at least one other join operator is enabled (conserving
  // `merge_explore_budget` and avoiding wasted lowering).
  const bool eval_merge_candidate =
      merge_eligible &&
      (toggles.enable_mergejoin ||
       (!toggles.enable_hashjoin && !toggles.enable_nestloop));

  struct MergeCandidateState {
    double eff_cost = std::numeric_limits<double>::infinity();
    std::optional<LoweredPlan> mj_left;
    std::optional<LoweredPlan> mj_right;
    bool l_needs_sort = false;
    bool r_needs_sort = false;
    std::vector<std::unique_ptr<PhysicalExpr>> left_keys;
    std::vector<std::unique_ptr<PhysicalExpr>> right_keys;
    std::vector<std::unique_ptr<PhysicalExpr>> residual;
    PhysicalProperties props;
  };
  std::optional<MergeCandidateState> merge_state;

  if (eval_merge_candidate) {
    auto merge_left_keys_res =
        LowerBoundExprListToPhysical(aligned_left_logical, left_slots, lctx);
    if (!merge_left_keys_res.ok()) {
      return merge_left_keys_res.status();
    }
    auto merge_right_keys_res =
        LowerBoundExprListToPhysical(aligned_right_logical, right_slots, lctx);
    if (!merge_right_keys_res.ok()) {
      return merge_right_keys_res.status();
    }
    auto merge_residual_res =
        LowerBoundExprListToPhysical(logical_residual, combined_slots, lctx);
    if (!merge_residual_res.ok()) {
      return merge_residual_res.status();
    }
    auto merge_left_keys = std::move(merge_left_keys_res).value();
    auto merge_right_keys = std::move(merge_right_keys_res).value();
    auto merge_residual = std::move(merge_residual_res).value();

    std::optional<LoweredPlan> mj_left;
    std::optional<LoweredPlan> mj_right;

    const bool force_probe_left =
        !toggles.enable_seqscan && toggles.enable_indexscan &&
        CountPhysicalSeqScans(left_base.node.get()) > 0;
    const bool force_probe_right =
        !toggles.enable_seqscan && toggles.enable_indexscan &&
        CountPhysicalSeqScans(right_base.node.get()) > 0;

    const bool probe_left =
        (!left_base_ordered || force_probe_left) && !left_merge_req.Empty() &&
        can_probe_ordered_child(*join.children[0]);
    const bool probe_right =
        (!right_base_ordered || force_probe_right) &&
        !right_merge_req.Empty() && can_probe_ordered_child(*join.children[1]);

    if (probe_left) {
      auto l_ord = LowerLogicalNode(*join.children[0], left_merge_req,
                                    std::nullopt, lctx);
      if (!l_ord.ok()) {
        return l_ord.status();
      }
      mj_left = std::move(l_ord).value();
    }
    if (probe_right) {
      auto r_ord = LowerLogicalNode(*join.children[1], right_merge_req,
                                    std::nullopt, lctx);
      if (!r_ord.ok()) {
        return r_ord.status();
      }
      mj_right = std::move(r_ord).value();
    }

    const PhysicalPlanNode& l_ref_node =
        mj_left.has_value() ? *mj_left->node : *left_base.node;
    const PhysicalProperties& l_ref_props =
        mj_left.has_value() ? mj_left->props : left_base.props;
    const PhysicalPlanNode& r_ref_node =
        mj_right.has_value() ? *mj_right->node : *right_base.node;
    const PhysicalProperties& r_ref_props =
        mj_right.has_value() ? mj_right->props : right_base.props;

    const bool l_needs_sort =
        !left_all_direct_cols || !OrderSatisfies(l_ref_props, left_merge_req);
    const bool r_needs_sort =
        !right_all_direct_cols || !OrderSatisfies(r_ref_props, right_merge_req);

    const bool l_ref_par =
        CostModel::PhysicalSubtreeHasParallelSource(l_ref_node, &lctx.opt_ctx);
    const bool r_ref_par =
        CostModel::PhysicalSubtreeHasParallelSource(r_ref_node, &lctx.opt_ctx);
    const CostEstimate l_mj_est =
        l_needs_sort ? CostModel::EstimateSortCost(
                           CostEstimate{l_ref_node.estimated_rows,
                                        l_ref_node.estimated_cost,
                                        l_ref_node.estimated_startup_cost},
                           cost_params, left_row_width,
                           lctx.opt_ctx.config.work_mem_bytes,
                           lctx.opt_ctx.config.max_parallel_workers, l_ref_par)
                     : CostEstimate{l_ref_node.estimated_rows,
                                    l_ref_node.estimated_cost,
                                    l_ref_node.estimated_startup_cost};
    const CostEstimate r_mj_est =
        r_needs_sort ? CostModel::EstimateSortCost(
                           CostEstimate{r_ref_node.estimated_rows,
                                        r_ref_node.estimated_cost,
                                        r_ref_node.estimated_startup_cost},
                           cost_params, right_row_width,
                           lctx.opt_ctx.config.work_mem_bytes,
                           lctx.opt_ctx.config.max_parallel_workers, r_ref_par)
                     : CostEstimate{r_ref_node.estimated_rows,
                                    r_ref_node.estimated_cost,
                                    r_ref_node.estimated_startup_cost};

    const CostEstimate mj_est = CostModel::EstimateMergeJoinCost(
        l_mj_est, r_mj_est, hash_est.rows, cost_params);
    PhysicalProperties mj_props = PropagateMergeJoinProperties(
        join.join_type, l_ref_props, r_ref_props, aligned_left_logical,
        aligned_right_logical, aligned_order_specs);
    const bool mj_satisfies =
        required_order.Empty() || OrderSatisfies(mj_props, required_order);

    const double merge_eff_cost =
        effective_join_cost(mj_est, mj_satisfies,
                            /*output_parallel_eligible=*/false) +
        seqscan_penalty(&l_ref_node) + seqscan_penalty(&r_ref_node) +
        (toggles.enable_mergejoin ? 0.0 : cost_params.disable_cost);

    merge_state.emplace(MergeCandidateState{
        merge_eff_cost, std::move(mj_left), std::move(mj_right), l_needs_sort,
        r_needs_sort, std::move(merge_left_keys), std::move(merge_right_keys),
        std::move(merge_residual), std::move(mj_props)});
  }

  // ---------------------------------------------------------------------------
  // Candidate 3: Evaluate `PhysicalNestedLoopJoinNode` Fallback (only when
  // `enable_hashjoin == false`, preserving exact default tiny-table HashJoin)
  // ---------------------------------------------------------------------------
  double nlj_eff_cost = std::numeric_limits<double>::infinity();
  if (!toggles.enable_hashjoin) {
    const CostEstimate nlj_est = CostModel::EstimateLogicalJoinStep(
        join.join_type, l_base_est, r_base_est, join.condition.get(),
        combined_stat_map, /*is_hash_join=*/false, cost_params, sel_cfg,
        &join_ctx);
    nlj_eff_cost =
        effective_join_cost(nlj_est, /*satisfies=*/false,
                            /*output_parallel_eligible=*/false) +
        base_seqscan_penalty +
        (toggles.enable_nestloop ? 0.0 : cost_params.disable_cost);
  }

  // ---------------------------------------------------------------------------
  // Candidate 4: Evaluate Equi + Band `PhysicalRangeJoinNode`
  // ---------------------------------------------------------------------------
  // Eligible when there is at least one non-null-safe equi-key AND at least one
  // band/inequality predicate in `logical_residual`. Wins over `HashJoin` when
  // low-NDV equi buckets force `HashJoin` to evaluate the band residual across
  // large colliding chains (`O(N * M / ndv)` vs RangeJoin's `O((N+M) log M)`).
  std::optional<ExtractedRangeSpec> equi_band_spec;
  double range_eff_cost = std::numeric_limits<double>::infinity();
  double hash_band_collision_extra = 0.0;

  if (!has_null_safe_key && !logical_residual.empty()) {
    std::vector<const BoundExpr*> residual_views;
    residual_views.reserve(logical_residual.size());
    for (const auto& e : logical_residual) {
      residual_views.push_back(e.get());
    }

    equi_band_spec = TryExtractRangeJoinSpec(
        join.join_type, left_slots, right_slots, residual_views,
        left_base.node->estimated_rows, right_base.node->estimated_rows);

    if (equi_band_spec.has_value()) {
      // Estimate equi-only join selectivity so we know the expected build-side
      // bucket chain length (`build_rows * equi_sel`) scanned by `HashJoin`.
      std::vector<std::unique_ptr<BoundExpr>> equi_only_conjs;
      equi_only_conjs.reserve(logical_left_keys.size());
      for (size_t i = 0; i < logical_left_keys.size(); ++i) {
        equi_only_conjs.push_back(std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            logical_left_keys[i]->Clone(), logical_right_keys[i]->Clone()));
      }
      auto equi_only_expr = CombineAndConjuncts(std::move(equi_only_conjs));
      const CostEstimate equi_only_est = CostModel::EstimateLogicalJoinStep(
          JoinType::INNER, l_base_est, r_base_est, equi_only_expr.get(),
          combined_stat_map, /*is_hash_join=*/true, cost_params, sel_cfg,
          &join_ctx);
      const double denom =
          std::max(1.0, l_base_est.rows * r_base_est.rows);
      const double equi_sel = std::clamp(equi_only_est.rows / denom, 0.0, 1.0);

      const double hj_build_rows =
          hash_build_is_left ? l_base_est.rows : r_base_est.rows;
      const double hj_probe_rows =
          hash_build_is_left ? r_base_est.rows : l_base_est.rows;
      const double avg_bucket_chain = std::max(1.0, hj_build_rows * equi_sel);
      if (avg_bucket_chain > 4.0) {
        // Charge HashJoin for per-probe residual band scans across colliding
        // bucket entries (`O(N * M / ndv)`).
        hash_band_collision_extra =
            hj_probe_rows * avg_bucket_chain * cost_params.nlj_pair_cost;
      }

      // Compute RangeJoin candidate effective cost using identical build/probe
      // cost formulas as `CostModel::EstimatePhysicalNode(RANGE_JOIN)`.
      const bool rj_build_left =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI)
              ? false
              : equi_band_spec->build_is_left;
      const CostEstimate& rj_b_est = rj_build_left ? l_base_est : r_base_est;
      const CostEstimate& rj_p_est = rj_build_left ? r_base_est : l_base_est;
      const double rj_b_rows = std::max(0.0, rj_b_est.rows);
      const double rj_p_rows = std::max(0.0, rj_p_est.rows);
      const double rj_b_w = rj_build_left ? left_row_width : right_row_width;
      const double rj_p_w = rj_build_left ? right_row_width : left_row_width;
      const double log_m = std::log2(std::max(2.0, rj_b_rows));
      const double log_g = std::log2(std::max(2.0, rj_b_rows * equi_sel));
      const double overhead =
          (equi_band_spec->mode == RangeJoinMode::INTERVAL) ? 24.0 : 8.0;
      const double build_mem = rj_b_rows * (std::max(0.0, rj_b_w) + overhead);
      const double spill_limit =
          (lctx.opt_ctx.config.work_mem_bytes > 0)
              ? std::max(1.0,
                         static_cast<double>(lctx.opt_ctx.config.work_mem_bytes) *
                             0.5)
              : 0.0;
      const bool rj_spilled = (spill_limit > 0.0 && build_mem > spill_limit);
      const double num_blocks =
          rj_spilled
              ? std::max(2.0, std::ceil(build_mem / (spill_limit * 0.5)))
              : 1.0;

      const double rj_build_cpu =
          rj_b_rows *
          (cost_params.hash_build_row_cost +
           (log_m +
            (equi_band_spec->mode == RangeJoinMode::INTERVAL ? 2.0 : 1.0)) *
               cost_params.sort_comparison_cost);
      const double rj_probe_cpu =
          rj_p_rows * (cost_params.hash_probe_row_cost +
                       (log_g * num_blocks) * cost_params.sort_comparison_cost) +
          hash_est.rows * cost_params.join_output_row_cost;
      const double rj_spill_io =
          rj_spilled
              ? (rj_b_rows * (rj_b_w / 64.0) * 2.0 +
                 rj_p_rows * (rj_p_w / 64.0) * num_blocks * 0.1) *
                    cost_params.spill_io_penalty
              : 0.0;
      const CostEstimate rj_est{
          hash_est.rows,
          rj_b_est.cost + rj_p_est.cost + rj_build_cpu + rj_probe_cpu +
              rj_spill_io,
          rj_b_est.cost + rj_build_cpu + rj_p_est.startup_cost};
      const bool rj_build_outer =
          (join.join_type == JoinType::FULL) ||
          (join.join_type == JoinType::LEFT && rj_build_left) ||
          (join.join_type == JoinType::RIGHT && !rj_build_left);
      const bool rj_probe_par =
          !rj_build_outer && !rj_spilled &&
          (rj_build_left ? right_par_eligible : left_par_eligible);
      range_eff_cost =
          effective_join_cost(rj_est, /*satisfies=*/false, rj_probe_par) +
          base_seqscan_penalty;
    }
  }

  // Global minimum winner selection across eligible candidates:
  //   - When `enable_hashjoin == true`: `MergeJoin` or `RangeJoin` wins iff
  //     strictly cheaper than `HashJoin` (accounting for equi-bucket band
  //     collision cost when Candidate 4 applies).
  //   - When `enable_hashjoin == false`: pick lowest penalized cost among
  //     `{MergeJoin, RangeJoin, NestedLoopJoin, HashJoin}`.
  enum class JoinWinner { HASH, MERGE, NLJ, RANGE };
  JoinWinner winner = JoinWinner::HASH;
  if (toggles.enable_hashjoin) {
    double best_eff = hash_eff_cost;
    if (merge_state.has_value() && merge_state->eff_cost < best_eff) {
      best_eff = merge_state->eff_cost;
      winner = JoinWinner::MERGE;
    }
    if (equi_band_spec.has_value() &&
        range_eff_cost < hash_eff_cost + hash_band_collision_extra &&
        (!merge_state.has_value() ||
         range_eff_cost <
             merge_state->eff_cost + hash_band_collision_extra)) {
      winner = JoinWinner::RANGE;
    }
  } else {
    double best_eff = hash_eff_cost + hash_band_collision_extra;
    if (nlj_eff_cost <= best_eff) {
      best_eff = nlj_eff_cost;
      winner = JoinWinner::NLJ;
    }
    if (equi_band_spec.has_value() && range_eff_cost < best_eff) {
      best_eff = range_eff_cost;
      winner = JoinWinner::RANGE;
    }
    if (merge_state.has_value() && merge_state->eff_cost <= best_eff) {
      best_eff = merge_state->eff_cost;
      winner = JoinWinner::MERGE;
    }
  }

  if (winner == JoinWinner::RANGE) {
    auto rj_res = BuildPhysicalRangeJoinNode(
        join, std::move(*equi_band_spec), logical_left_keys, logical_right_keys,
        left_slots, right_slots, combined_slots, std::move(left_base.node),
        std::move(right_base.node), lctx);
    if (!rj_res.ok()) {
      return rj_res.status();
    }
    return LoweredPlan{std::move(rj_res).value(), PhysicalProperties{}};
  }

  if (winner == JoinWinner::MERGE) {
    std::unique_ptr<PhysicalPlanNode> final_left =
        merge_state->mj_left.has_value() ? std::move(merge_state->mj_left->node)
                                         : std::move(left_base.node);
    std::unique_ptr<PhysicalPlanNode> final_right =
        merge_state->mj_right.has_value()
            ? std::move(merge_state->mj_right->node)
            : std::move(right_base.node);

    if (merge_state->l_needs_sort) {
      final_left = WrapChildWithMergeSort(
          std::move(final_left), merge_state->left_keys, aligned_order_specs,
          lctx);
    } else {
      MarkSubtreePreserveOrder(final_left.get());
    }
    if (merge_state->r_needs_sort) {
      final_right = WrapChildWithMergeSort(
          std::move(final_right), merge_state->right_keys, aligned_order_specs,
          lctx);
    } else {
      MarkSubtreePreserveOrder(final_right.get());
    }

    auto mj_node = std::make_unique<PhysicalMergeJoinNode>(
        join.join_type, std::move(merge_state->left_keys),
        std::move(merge_state->right_keys), std::move(aligned_order_specs),
        CombinePhysicalAndConjuncts(std::move(merge_state->residual)),
        join.schema, std::move(final_left), std::move(final_right));
    AnnotateNodeCost(mj_node.get(), lctx);
    return LoweredPlan{std::move(mj_node), std::move(merge_state->props)};
  }

  if (winner == JoinWinner::NLJ) {
    // Lower ORIGINAL complete `join.condition` and `join.mark_test_expr`
    // (NOT `logical_residual`, which stripped equi-keys) against
    // `combined_slots` for `PhysicalNestedLoopJoinNode`.
    auto nlj_cond_res =
        LowerBoundExprToPhysical(join.condition.get(), combined_slots, lctx);
    if (!nlj_cond_res.ok()) {
      return nlj_cond_res.status();
    }
    auto nlj_mark_test_res = LowerBoundExprToPhysical(join.mark_test_expr.get(),
                                                      combined_slots, lctx);
    if (!nlj_mark_test_res.ok()) {
      return nlj_mark_test_res.status();
    }
    auto nlj_node = std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, std::move(nlj_cond_res).value(),
        std::move(left_base.node), std::move(right_base.node), join.schema,
        std::move(nlj_mark_test_res).value(), join.mark_null_aware);
    AnnotateNodeCost(nlj_node.get(), lctx);
    return LoweredPlan{std::move(nlj_node), PhysicalProperties{}};
  }

  // ---------------------------------------------------------------------------
  // Candidate 2: Build `PhysicalHashJoinNode` (baseline)
  // ---------------------------------------------------------------------------
  auto left_phys = std::move(left_base.node);
  auto right_phys = std::move(right_base.node);

  const bool is_right_build_pinned =
      (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI ||
       join.join_type == JoinType::MARK || join.join_type == JoinType::SINGLE);

  // For `SEMI` / `ANTI` / `MARK` / `SINGLE`, `children[0]` is ALWAYS Build
  // (subquery / logical right), `children[1]` is ALWAYS Probe (outer / logical
  // left), and `output_build_first = false`.
  // For `INNER` / `OUTER`, use the width- and `work_mem`-aware build
  // orientation chosen by `EstimateHashJoinStepCost` (which naturally falls
  // back to `left_rows <= right_rows` when both sides fit in memory).
  const bool build_is_left =
      is_right_build_pinned ? false : hash_build_is_left;

  JoinType phys_jt = join.join_type;
  bool output_build_first = true;
  std::unique_ptr<PhysicalPlanNode> build_child;
  std::unique_ptr<PhysicalPlanNode> probe_child;
  std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;

  if (build_is_left) {
    build_child = std::move(left_phys);
    probe_child = std::move(right_phys);
    build_keys = std::move(hash_left_keys);
    probe_keys = std::move(hash_right_keys);
    output_build_first = true;
  } else {
    build_child = std::move(right_phys);
    probe_child = std::move(left_phys);
    build_keys = std::move(hash_right_keys);
    probe_keys = std::move(hash_left_keys);
    phys_jt = is_right_build_pinned ? join.join_type
                                    : FlipOuterJoinType(join.join_type);
    output_build_first = false;
  }

  std::unique_ptr<PhysicalExpr> hash_mark_test;
  if (join.join_type == JoinType::MARK && !mark_uncorrelated_equi &&
      join.mark_test_expr != nullptr) {
    auto hash_mark_test_res = LowerBoundExprToPhysical(
        join.mark_test_expr.get(), combined_slots, lctx);
    if (!hash_mark_test_res.ok()) {
      return hash_mark_test_res.status();
    }
    hash_mark_test = std::move(hash_mark_test_res).value();
  }

  auto hj_node = std::make_unique<PhysicalHashJoinNode>(
      phys_jt, std::move(build_keys), std::move(probe_keys),
      CombinePhysicalAndConjuncts(std::move(hash_residual)), output_build_first,
      join.schema, std::move(build_child), std::move(probe_child),
      std::move(logical_null_safe_keys), std::move(hash_mark_test),
      join.mark_null_aware, mark_uncorrelated_equi);
  AnnotateNodeCost(hj_node.get(), lctx);
  return LoweredPlan{std::move(hj_node), PhysicalProperties{}};
}


}  // namespace rocksql::physical_opt_detail
