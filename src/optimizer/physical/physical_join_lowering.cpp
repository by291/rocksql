// =============================================================================
// optimizer/physical/physical_join_lowering.cpp — Physical Join Algorithm Selection
// =============================================================================
//
// Competes `PhysicalHashJoinNode`, streaming `PhysicalMergeJoinNode`,
// `PhysicalRangeJoinNode`, `PhysicalIndexNestedLoopJoinNode`, and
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
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/base/index_enums.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/index_selection_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/physical/physical_optimizer_internal.hpp"
#include "optimizer/planner_internal.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using optimizer_detail::ExprHasVolatileOrSubquery;
using planner_detail::AnnotateInljInnerScanCost;
using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LookupLogicalProps;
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
  ankerl::unordered_dense::set<ColumnBinding> refs;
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
  auto sort_node = std::make_unique<PhysicalSortNode>(std::move(sort_items),
                                                      std::move(child));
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
                               optimizer_detail::FlipComparisonOp(bin.op)});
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
      const BinaryOp r_lo_op =
          optimizer_detail::FlipComparisonOp(ineqs[i].op_l_to_r);
      if (!IsLowerBoundOp(r_lo_op)) {
        continue;
      }
      for (size_t j = 0; j < ineqs.size(); ++j) {
        if (i == j) {
          continue;
        }
        const BinaryOp r_hi_op =
            optimizer_detail::FlipComparisonOp(ineqs[j].op_l_to_r);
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
    spec.lo_op = optimizer_detail::FlipComparisonOp(chosen.op_l_to_r);
  } else {
    spec.probe_range_key = chosen.left_expr->Clone();
    spec.build_lo_key = chosen.right_expr->Clone();
    spec.lo_op = chosen.op_l_to_r;
  }
  spec.remaining_residual = build_residual_except(
      chosen.conjunct_idx, std::numeric_limits<size_t>::max());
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
  const bool build_is_left = is_right_build_pinned ? false : spec.build_is_left;

  const SlotMap& build_slots = build_is_left ? left_slots : right_slots;
  const SlotMap& probe_slots = build_is_left ? right_slots : left_slots;

  auto build_equi_res = LowerBoundExprListToPhysical(
      build_is_left ? logical_left_keys : logical_right_keys, build_slots,
      lctx);
  if (!build_equi_res.ok()) {
    return build_equi_res.status();
  }
  auto probe_equi_res = LowerBoundExprListToPhysical(
      build_is_left ? logical_right_keys : logical_left_keys, probe_slots,
      lctx);
  if (!probe_equi_res.ok()) {
    return probe_equi_res.status();
  }
  auto probe_range_res =
      LowerBoundExprToPhysical(spec.probe_range_key.get(), probe_slots, lctx);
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
  AnnotateNodeCost(rj_node.get(), lctx, LookupLogicalProps(join, lctx));
  return rj_node;
}

// -----------------------------------------------------------------------------
// SpatialJoin Extraction, Orientation Pricing & Materialization Helpers
// -----------------------------------------------------------------------------

// Unwraps identity or unconstrained widening `GEOMETRY -> GEOMETRY` casts
// while preserving narrowing typmod casts that enforce runtime checks.
[[nodiscard]] const BoundExpr* StripIdentityGeometryCast(
    const BoundExpr* expr) noexcept {
  while (expr != nullptr && expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.arg != nullptr && cast.arg->return_type.id == TypeId::GEOMETRY &&
        cast.return_type.id == TypeId::GEOMETRY &&
        (cast.return_type == cast.arg->return_type ||
         (cast.return_type.GeomSubtype() == GeometrySubtype::ANY &&
          cast.return_type.GeomSrid() == 0))) {
      expr = cast.arg.get();
    } else {
      break;
    }
  }
  return expr;
}

[[nodiscard]] double SpatialJoinRefineMult(SpatialPredKind kind) noexcept {
  if (kind == SpatialPredKind::BBOX_OVERLAPS) {
    return 1.5;
  }
  if (kind == SpatialPredKind::DWITHIN_SPHERE) {
    return 10.0;
  }
  return 6.0;
}

// Extracted logical SpatialJoin specification prior to physical lowering.
struct ExtractedSpatialSpec {
  bool allow_left_build = true;
  bool allow_right_build = true;
  bool arg0_is_left = true;
  SpatialPredKind fwd_kind = SpatialPredKind::INTERSECTS;
  SpatialPredKind rev_kind = SpatialPredKind::INTERSECTS;
  std::unique_ptr<BoundExpr> left_geom_expr;
  std::unique_ptr<BoundExpr> right_geom_expr;
  std::unique_ptr<BoundExpr> radius_expr;  // CONST, LEFT_ONLY, or RIGHT_ONLY
  std::vector<std::unique_ptr<BoundExpr>> remaining_residual;
};

// Scans `conjuncts` for the highest-priority extractable spatial join
// predicate across all 12 spatial predicates, enforcing:
//   - strict opposite-side column references on `arg0`/`arg1`
//   - volatility and subquery freedom on `arg0`/`arg1`/`arg2`
//   - single-side or constant `arg2` radius for `DWITHIN`/`DWITHIN_SPHERE`,
//     rejecting `RIGHT_ONLY` radius on right-build-pinned `SEMI`/`ANTI`.
// Keeps every non-extracted conjunct (equi-keys, additional spatial checks,
// non-spatial filters) intact in `remaining_residual`.
std::optional<ExtractedSpatialSpec> TryExtractSpatialJoinSpec(
    JoinType join_type, const SlotMap& left_slots, const SlotMap& right_slots,
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& combined_stat_map, SelectivityConfig sel_cfg) {
  if (join_type != JoinType::INNER && join_type != JoinType::LEFT &&
      join_type != JoinType::RIGHT && join_type != JoinType::FULL &&
      join_type != JoinType::SEMI && join_type != JoinType::ANTI) {
    return std::nullopt;
  }

  const bool right_build_pinned =
      (join_type == JoinType::SEMI || join_type == JoinType::ANTI);

  struct SpatialCandidate {
    size_t conjunct_idx = 0;
    bool allow_left_build = true;
    bool allow_right_build = true;
    bool arg0_is_left = true;
    SpatialPredKind fwd_kind = SpatialPredKind::INTERSECTS;
    SpatialPredKind rev_kind = SpatialPredKind::INTERSECTS;
    const BoundExpr* left_geom = nullptr;
    const BoundExpr* right_geom = nullptr;
    const BoundExpr* radius_expr = nullptr;
    double est_sel = 1.0;
  };
  std::optional<SpatialCandidate> best;

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    const BoundExpr* c = conjuncts[i];
    if (c == nullptr || c->kind != BoundExprKind::SCALAR_FUNC) {
      continue;
    }
    const auto& sf = static_cast<const BoundScalarFuncExpr&>(*c);
    if (sf.func == nullptr ||
        sf.func->volatility == FunctionVolatility::VOLATILE) {
      continue;
    }
    const SpatialPredSpec* spec =
        LookupSpatialPredSpec(sf.func->name, sf.args.size());
    if (spec == nullptr || sf.args.size() != spec->arity) {
      continue;
    }

    const BoundExpr* arg0 = StripIdentityGeometryCast(sf.args[0].get());
    const BoundExpr* arg1 = StripIdentityGeometryCast(sf.args[1].get());
    if (arg0 == nullptr || arg1 == nullptr ||
        arg0->return_type.id != TypeId::GEOMETRY ||
        arg1->return_type.id != TypeId::GEOMETRY ||
        ExprHasVolatileOrSubquery(arg0) || ExprHasVolatileOrSubquery(arg1)) {
      continue;
    }

    const bool a0_left = ExprUsesOnlyBindings(arg0, left_slots);
    const bool a0_right = !a0_left && ExprUsesOnlyBindings(arg0, right_slots);
    const bool a1_left = ExprUsesOnlyBindings(arg1, left_slots);
    const bool a1_right = !a1_left && ExprUsesOnlyBindings(arg1, right_slots);
    if (!((a0_left && a1_right) || (a0_right && a1_left))) {
      continue;
    }

    bool allow_left_build = !right_build_pinned;
    bool allow_right_build = true;
    const BoundExpr* radius_expr = nullptr;
    if (spec->arity == 3u) {
      radius_expr = sf.args[2].get();
      if (radius_expr == nullptr || ExprHasVolatileOrSubquery(radius_expr)) {
        continue;
      }
      ankerl::unordered_dense::set<ColumnBinding> radius_refs;
      CollectReferencedBindings(radius_expr, &radius_refs);
      if (radius_refs.empty()) {
        // Constant or parameter radius: either legal orientation works.
      } else if (ExprUsesOnlyBindings(radius_expr, left_slots)) {
        // Left-only radius pins left as Probe (right as Build).
        allow_left_build = false;
        allow_right_build = true;
      } else if (ExprUsesOnlyBindings(radius_expr, right_slots)) {
        // Right-only radius pins right as Probe (left as Build); incompatible
        // with right-build-pinned `SEMI` / `ANTI`.
        if (right_build_pinned) {
          continue;
        }
        allow_left_build = true;
        allow_right_build = false;
      } else {
        continue;
      }
    }

    if (!allow_left_build && !allow_right_build) {
      continue;
    }

    const double est_sel =
        CostModel::EstimateLogicalSelectivity(c, combined_stat_map, sel_cfg);
    SpatialCandidate cand{
        i,
        allow_left_build,
        allow_right_build,
        a0_left,
        spec->fwd_kind,
        spec->rev_kind,
        a0_left ? arg0 : arg1,
        a0_left ? arg1 : arg0,
        radius_expr,
        est_sel,
    };
    const bool better = !best.has_value() ||
                        cand.est_sel + 1e-12 < best->est_sel ||
                        (std::abs(cand.est_sel - best->est_sel) <= 1e-12 &&
                         best->fwd_kind == SpatialPredKind::BBOX_OVERLAPS &&
                         cand.fwd_kind != SpatialPredKind::BBOX_OVERLAPS);
    if (better) {
      best = cand;
    }
  }

  if (!best.has_value()) {
    return std::nullopt;
  }

  ExtractedSpatialSpec out;
  out.allow_left_build = best->allow_left_build;
  out.allow_right_build = best->allow_right_build;
  out.arg0_is_left = best->arg0_is_left;
  out.fwd_kind = best->fwd_kind;
  out.rev_kind = best->rev_kind;
  out.left_geom_expr = best->left_geom->Clone();
  out.right_geom_expr = best->right_geom->Clone();
  if (best->radius_expr != nullptr) {
    out.radius_expr = best->radius_expr->Clone();
  }
  out.remaining_residual.reserve(conjuncts.size());
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (i == best->conjunct_idx || conjuncts[i] == nullptr) {
      continue;
    }
    out.remaining_residual.push_back(conjuncts[i]->Clone());
  }
  return out;
}

struct SpatialCandidateEval {
  ExtractedSpatialSpec spec;
  bool build_is_left = false;
  SpatialPredKind pred_kind = SpatialPredKind::INTERSECTS;
  double eff_cost = std::numeric_limits<double>::infinity();
};

template <typename EffectiveCostFn>
SpatialCandidateEval EvaluateSpatialJoinOrientations(
    JoinType join_type, ExtractedSpatialSpec spec,
    const CostEstimate& l_base_est, const CostEstimate& r_base_est,
    double out_rows, double left_row_width, double right_row_width,
    bool left_par_eligible, bool right_par_eligible,
    const CostParameters& cost_params, const OptimizerConfig& opt_cfg,
    double base_seqscan_penalty, const EffectiveCostFn& effective_join_cost) {
  const bool default_first_left = (l_base_est.rows <= r_base_est.rows);
  SpatialCandidateEval eval;
  eval.spec = std::move(spec);

  for (bool cand_build_left : {default_first_left, !default_first_left}) {
    if (cand_build_left && !eval.spec.allow_left_build) {
      continue;
    }
    if (!cand_build_left && !eval.spec.allow_right_build) {
      continue;
    }
    const CostEstimate& b_est = cand_build_left ? l_base_est : r_base_est;
    const CostEstimate& p_est = cand_build_left ? r_base_est : l_base_est;
    const double b_w = cand_build_left ? left_row_width : right_row_width;
    const double p_w = cand_build_left ? right_row_width : left_row_width;
    const bool build_outer = (join_type == JoinType::FULL) ||
                             (join_type == JoinType::LEFT && cand_build_left) ||
                             (join_type == JoinType::RIGHT && !cand_build_left);
    const bool probe_par_cand =
        cand_build_left ? right_par_eligible : left_par_eligible;
    const SpatialPredKind cand_kind =
        eval.spec.arg0_is_left
            ? (cand_build_left ? eval.spec.fwd_kind : eval.spec.rev_kind)
            : (cand_build_left ? eval.spec.rev_kind : eval.spec.fwd_kind);

    bool cand_spilled = false;
    const CostEstimate cand_est = CostModel::EstimateSpatialJoinCost(
        build_outer, cand_kind, b_est, p_est, out_rows, cost_params, b_w, p_w,
        opt_cfg.work_mem_bytes, opt_cfg.max_parallel_workers, probe_par_cand,
        &cand_spilled);
    const bool cand_probe_par = !build_outer && !cand_spilled && probe_par_cand;
    const double cand_eff =
        effective_join_cost(cand_est, /*satisfies=*/false, cand_probe_par) +
        base_seqscan_penalty;
    if (cand_eff < eval.eff_cost) {
      eval.eff_cost = cand_eff;
      eval.build_is_left = cand_build_left;
      eval.pred_kind = cand_kind;
    }
  }
  return eval;
}

// Materializes a `PhysicalSpatialJoinNode`, applying `FlipOuterJoinType` when
// logical right is placed on `children[0]` (`output_build_first == false`)
// and keeping `residual_condition` oriented to logical `left || right`.
Result<std::unique_ptr<PhysicalSpatialJoinNode>> BuildPhysicalSpatialJoinNode(
    const LogicalJoin& join, SpatialCandidateEval eval,
    const SlotMap& left_slots, const SlotMap& right_slots,
    const SlotMap& combined_slots, std::unique_ptr<PhysicalPlanNode> left_phys,
    std::unique_ptr<PhysicalPlanNode> right_phys, const LowerContext& lctx) {
  const bool is_right_build_pinned =
      (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);
  const bool build_is_left = is_right_build_pinned ? false : eval.build_is_left;

  const SlotMap& build_slots = build_is_left ? left_slots : right_slots;
  const SlotMap& probe_slots = build_is_left ? right_slots : left_slots;

  auto build_geom_res =
      LowerBoundExprToPhysical(build_is_left ? eval.spec.left_geom_expr.get()
                                             : eval.spec.right_geom_expr.get(),
                               build_slots, lctx);
  if (!build_geom_res.ok()) {
    return build_geom_res.status();
  }
  auto probe_geom_res =
      LowerBoundExprToPhysical(build_is_left ? eval.spec.right_geom_expr.get()
                                             : eval.spec.left_geom_expr.get(),
                               probe_slots, lctx);
  if (!probe_geom_res.ok()) {
    return probe_geom_res.status();
  }

  std::unique_ptr<PhysicalExpr> probe_radius_phys;
  if (eval.spec.radius_expr != nullptr) {
    auto radius_res = LowerBoundExprToPhysical(eval.spec.radius_expr.get(),
                                               probe_slots, lctx);
    if (!radius_res.ok()) {
      return radius_res.status();
    }
    probe_radius_phys = std::move(radius_res).value();
  }

  auto residual_res = LowerBoundExprListToPhysical(eval.spec.remaining_residual,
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

  auto sj_node = std::make_unique<PhysicalSpatialJoinNode>(
      phys_jt, eval.pred_kind, std::move(build_geom_res).value(),
      std::move(probe_geom_res).value(), std::move(probe_radius_phys),
      CombinePhysicalAndConjuncts(std::move(residual_res).value()),
      output_build_first, join.schema, std::move(build_child),
      std::move(probe_child));
  AnnotateNodeCost(sj_node.get(), lctx, LookupLogicalProps(join, lctx));
  return sj_node;
}

// -----------------------------------------------------------------------------
// Failed-Order Probe Cache Helpers
// -----------------------------------------------------------------------------

bool IsFailedOrderProbeCached(const LogicalPlanNode* node, const OrderSpec& req,
                              std::optional<double> limit_rows,
                              const LowerContext& lctx) noexcept {
  if (lctx.failed_order_probes == nullptr || node == nullptr || req.Empty()) {
    return false;
  }
  const planner_detail::OrderProbeKey key{node, req, limit_rows.value_or(-1.0)};
  return lctx.failed_order_probes->contains(key);
}

void RecordFailedOrderProbe(const LogicalPlanNode* node, const OrderSpec& req,
                            std::optional<double> limit_rows,
                            const LowerContext& lctx) {
  if (lctx.failed_order_probes == nullptr || node == nullptr || req.Empty()) {
    return;
  }
  lctx.failed_order_probes->emplace(
      planner_detail::OrderProbeKey{node, req, limit_rows.value_or(-1.0)});
}

// -----------------------------------------------------------------------------
// Unified INLJ Candidate Search & Materialization (Equi + Non-Equi Joins)
// -----------------------------------------------------------------------------

struct InljCandidateState {
  double eff_cost = std::numeric_limits<double>::infinity();
  bool outer_is_left = true;
  bool use_probed_outer = false;
  bool satisfies = false;
  index_selection_detail::InljInnerSnapshot inner_snap;
  index_selection_detail::InljCandidateResult cand;
  std::optional<LoweredPlan> probed_outer;
  PhysicalProperties props;
};

template <typename EffectiveCostFn, typename SeqPenaltyFn, typename CanProbeFn>
Result<std::optional<InljCandidateState>> EvaluateBestInljForJoin(
    const LogicalJoin& join, const LoweredPlan& left_base,
    const LoweredPlan& right_base, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    std::optional<double> override_out_rows, const LowerContext& lctx,
    const EffectiveCostFn& effective_join_cost,
    const SeqPenaltyFn& seqscan_penalty,
    const CanProbeFn& can_probe_ordered_child) {
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const JoinType jt = join.join_type;
  const bool inlj_allowed = toggles.enable_inlj && toggles.enable_nestloop &&
                            toggles.enable_indexscan && jt != JoinType::CROSS &&
                            jt != JoinType::FULL && jt != JoinType::MARK &&
                            jt != JoinType::SINGLE && join.condition != nullptr;
  if (!inlj_allowed) {
    return std::optional<InljCandidateState>{std::nullopt};
  }

  const bool allow_lr = (jt == JoinType::INNER || jt == JoinType::LEFT ||
                         jt == JoinType::SEMI || jt == JoinType::ANTI);
  const bool allow_rl = (jt == JoinType::INNER || jt == JoinType::RIGHT);

  std::optional<InljCandidateState> best;

  auto consider_orientation = [&](bool outer_is_left, JoinType eff_jt,
                                  bool output_outer_first) -> Status {
    const LogicalPlanNode* outer_logical =
        outer_is_left ? join.children[0].get() : join.children[1].get();
    const LogicalPlanNode* inner_logical =
        outer_is_left ? join.children[1].get() : join.children[0].get();
    const LoweredPlan& outer_base = outer_is_left ? left_base : right_base;

    auto snap_opt =
        index_selection_detail::TrySnapshotInljInner(*inner_logical);
    if (!snap_opt.has_value()) {
      return Status::Ok();
    }

    // Authoritative PAX tables (e.g., `TIERED` `COLD` partitions) cannot run
    // `PhysicalIndexScan` BKA/INLJ probes directly against `cf_data`
    // (`S_patch` only); lower cleanly to HashJoin + `ColumnarScanSession`.
    if (snap_opt->table != nullptr && snap_opt->table->IsAuthoritativePax()) {
      return Status::Ok();
    }

    // For `SEMI`/`ANTI`, zero inner columns are projected above the join; for
    // other join types, `snap_opt->projected_col_indices` is already pruned.
    std::set<uint32_t> parent_needed_inner_cols;
    if (eff_jt != JoinType::SEMI && eff_jt != JoinType::ANTI) {
      for (uint32_t c : snap_opt->projected_col_indices) {
        parent_needed_inner_cols.insert(c);
      }
    }

    const ankerl::unordered_dense::set<ColumnBinding> outer_binding_set(
        outer_logical->bindings.begin(), outer_logical->bindings.end());

    const OrderSpec outer_req = MapRequiredOrderThroughInljOuter(
        required_order, outer_logical->bindings);
    const std::optional<double> outer_limit =
        (eff_jt == JoinType::LEFT) ? enclosing_limit_rows : std::nullopt;

    auto eval_outer_variant = [&](const PhysicalPlanNode& outer_node,
                                  const PhysicalProperties& outer_props,
                                  bool is_probed,
                                  std::optional<LoweredPlan>* probed_storage) {
      const CostEstimate outer_est{outer_node.estimated_rows,
                                   outer_node.estimated_cost,
                                   outer_node.estimated_startup_cost};
      auto cand_opt = index_selection_detail::BuildBestInljCandidate(
          eff_jt, output_outer_first, outer_est, outer_binding_set, *snap_opt,
          join.condition.get(), parent_needed_inner_cols, lctx.opt_ctx,
          override_out_rows);
      if (!cand_opt.has_value()) {
        return;
      }

      PhysicalProperties inlj_props =
          PropagateInljProperties(outer_props, eff_jt);
      const bool satisfies =
          required_order.Empty() || OrderSatisfies(inlj_props, required_order);
      const CostEstimate inlj_est{cand_opt->estimated_out_rows,
                                  cand_opt->estimated_cost,
                                  outer_est.startup_cost};
      const double eff_cost =
          effective_join_cost(inlj_est, satisfies,
                              /*output_parallel_eligible=*/false) +
          seqscan_penalty(&outer_node);

      if (!best.has_value() || eff_cost < best->eff_cost) {
        InljCandidateState st;
        st.eff_cost = eff_cost;
        st.outer_is_left = outer_is_left;
        st.use_probed_outer = is_probed;
        st.satisfies = satisfies;
        st.inner_snap.table = snap_opt->table;
        st.inner_snap.table_index = snap_opt->table_index;
        st.inner_snap.projected_col_indices = snap_opt->projected_col_indices;
        st.inner_snap.schema = snap_opt->schema;
        st.cand = std::move(*cand_opt);
        if (is_probed && probed_storage != nullptr) {
          st.probed_outer = std::move(*probed_storage);
        }
        st.props = std::move(inlj_props);
        best = std::move(st);
      }
    };

    // 1. Evaluate INLJ over the already-lowered unordered `outer_base`.
    eval_outer_variant(*outer_base.node, outer_base.props,
                       /*is_probed=*/false, nullptr);

    // 2. When `outer_req` is non-empty and either `outer_base` does not satisfy
    //    `outer_req` or `enable_seqscan` is OFF with a baseline `SeqScan` on
    //    `outer_base`, probe an ordered outer plan (mirroring MergeJoin's
    //    `force_probe` rule and `failed_order_probes` memoization).
    const bool outer_base_satisfies =
        !outer_req.Empty() && OrderSatisfies(outer_base.props, outer_req);
    const bool force_probe_outer =
        !toggles.enable_seqscan && toggles.enable_indexscan &&
        CountPhysicalSeqScans(outer_base.node.get()) > 0;
    if (!outer_req.Empty() && (!outer_base_satisfies || force_probe_outer) &&
        !IsFailedOrderProbeCached(outer_logical, outer_req, outer_limit,
                                  lctx) &&
        can_probe_ordered_child(*outer_logical)) {
      auto probed_res =
          LowerLogicalNode(*outer_logical, outer_req, outer_limit, lctx);
      if (!probed_res.ok()) {
        return probed_res.status();
      }
      if (!OrderSatisfies(probed_res.value().props, outer_req)) {
        RecordFailedOrderProbe(outer_logical, outer_req, outer_limit, lctx);
      } else {
        std::optional<LoweredPlan> probed_opt = std::move(probed_res).value();
        eval_outer_variant(*probed_opt->node, probed_opt->props,
                           /*is_probed=*/true, &probed_opt);
      }
    }

    return Status::Ok();
  };

  if (allow_lr) {
    Status st = consider_orientation(/*outer_is_left=*/true, jt,
                                     /*output_outer_first=*/true);
    if (!st.ok()) {
      return st;
    }
  }
  if (allow_rl) {
    const JoinType flipped_jt =
        (jt == JoinType::RIGHT) ? JoinType::LEFT : JoinType::INNER;
    Status st = consider_orientation(/*outer_is_left=*/false, flipped_jt,
                                     /*output_outer_first=*/false);
    if (!st.ok()) {
      return st;
    }
  }

  return best;
}

// Materializes a winning `InljCandidateState` into a
// `PhysicalIndexNestedLoopJoinNode`, preserving outer order when adopted to
// satisfy `required_order` and shrinking `SEMI`/`ANTI` inner scans to zero
// columns when no residuals remain.
Result<LoweredPlan> MaterializeInljWinner(
    const LogicalJoin& join, InljCandidateState state,
    const OrderSpec& required_order, const SlotMap& left_slots,
    const SlotMap& right_slots, LoweredPlan& left_base, LoweredPlan& right_base,
    const LowerContext& lctx) {
  const LogicalPlanNode* outer_logical =
      state.outer_is_left ? join.children[0].get() : join.children[1].get();
  const SlotMap& outer_slots = state.outer_is_left ? left_slots : right_slots;

  std::unique_ptr<PhysicalPlanNode> outer_phys =
      state.use_probed_outer
          ? std::move(state.probed_outer->node)
          : std::move(state.outer_is_left ? left_base.node : right_base.node);

  // Retroactively mark `preserve_order = true` along the outer pipeline when
  // an unordered `outer_base` was adopted for its native ordering so parallel
  // scan workers never scramble output order after Sort elimination.
  if (!required_order.Empty() && state.satisfies) {
    MarkSubtreePreserveOrder(outer_phys.get());
  }

  // Construct final inner projected columns, schema, and `ColumnBinding`s.
  // For `SEMI`/`ANTI` with zero residuals, shrink to 0 columns so any
  // secondary index executes as a zero-lookup covering probe.
  std::vector<uint32_t> final_inner_proj_cols;
  std::vector<ColumnSchema> final_inner_schema;
  std::vector<ColumnBinding> inner_bindings;
  const bool shrink_semi_anti =
      (state.cand.effective_join_type == JoinType::SEMI ||
       state.cand.effective_join_type == JoinType::ANTI) &&
      state.cand.inner_residual_filter == nullptr &&
      state.cand.residual_condition == nullptr;
  if (!shrink_semi_anti) {
    final_inner_proj_cols = std::move(state.inner_snap.projected_col_indices);
    final_inner_schema = std::move(state.inner_snap.schema);
    inner_bindings.reserve(final_inner_proj_cols.size());
    for (uint32_t c : final_inner_proj_cols) {
      inner_bindings.push_back(ColumnBinding{state.inner_snap.table_index, c});
    }
  }

  state.cand.inner_spec.is_covering = optimizer_detail::ComputeIsCovering(
      *state.inner_snap.table, state.cand.inner_spec, final_inner_proj_cols);

  auto phys_spec_res =
      LowerIndexScanSpec(state.cand.inner_spec, outer_slots, lctx);
  if (!phys_spec_res.ok()) {
    return phys_spec_res.status();
  }

  auto inner_phys = std::make_unique<PhysicalIndexScanNode>(
      state.inner_snap.table, std::move(phys_spec_res).value(),
      std::move(final_inner_proj_cols), std::move(final_inner_schema));
  if (inner_phys->table != nullptr) {
    AnnotateInljInnerScanCost(inner_phys.get(), state.cand.per_probe_rows,
                              lctx);
  }

  auto inner_slots_res = BuildSlotMap(inner_bindings, "INLJ.inner");
  if (!inner_slots_res.ok()) {
    return inner_slots_res.status();
  }
  const SlotMap& inner_slots = inner_slots_res.value();

  auto phys_inner_filter_res = LowerBoundExprToPhysical(
      state.cand.inner_residual_filter.get(), inner_slots, lctx);
  if (!phys_inner_filter_res.ok()) {
    return phys_inner_filter_res.status();
  }

  std::unique_ptr<PhysicalExpr> phys_residual;
  if (state.cand.residual_condition != nullptr) {
    std::vector<ColumnBinding> outer_inner_bindings = outer_logical->bindings;
    outer_inner_bindings.insert(outer_inner_bindings.end(),
                                inner_bindings.begin(), inner_bindings.end());
    auto combined_inlj_slots_res =
        BuildSlotMap(outer_inner_bindings, "INLJ.outer_inner");
    if (!combined_inlj_slots_res.ok()) {
      return combined_inlj_slots_res.status();
    }
    auto res_cond =
        LowerBoundExprToPhysical(state.cand.residual_condition.get(),
                                 combined_inlj_slots_res.value(), lctx);
    if (!res_cond.ok()) {
      return res_cond.status();
    }
    phys_residual = std::move(res_cond).value();
  }

  // Snapshot active session cost GUCs onto the physical INLJ node so AQE-2
  // (`AdaptiveInljProbeOp`) honors custom cost parameters at runtime without
  // depending on `src/optimizer/`.
  const CostParameters& cp = lctx.opt_ctx.config.cost;
  AdaptiveJoinCostSpec adaptive_cost_spec;
  adaptive_cost_spec.default_table_rows = CostModel::kDefaultTableRows;
  adaptive_cost_spec.seq_page_cost = cp.seq_page_cost;
  adaptive_cost_spec.random_page_cost = cp.random_page_cost;
  adaptive_cost_spec.index_covering_row_cost = cp.index_covering_row_cost;
  adaptive_cost_spec.inlj_probe_setup_cost = cp.inlj_probe_setup_cost;
  adaptive_cost_spec.inlj_range_probe_setup_cost =
      cp.inlj_range_probe_setup_cost;
  adaptive_cost_spec.hash_build_row_cost = cp.hash_build_row_cost;
  adaptive_cost_spec.hash_probe_row_cost = cp.hash_probe_row_cost;
  adaptive_cost_spec.spill_io_penalty = cp.spill_io_penalty;

  auto inlj_node = std::make_unique<PhysicalIndexNestedLoopJoinNode>(
      state.cand.effective_join_type, state.cand.output_outer_first,
      std::move(phys_inner_filter_res).value(), std::move(phys_residual),
      join.schema, std::move(outer_phys), std::move(inner_phys),
      adaptive_cost_spec);
  AnnotateNodeCost(inlj_node.get(), lctx, LookupLogicalProps(join, lctx));
  return LoweredPlan{std::move(inlj_node), std::move(state.props)};
}

}  // namespace

// Lowers a `LogicalJoin` into the lowest-cost physical operator among:
//   - `PhysicalHashJoinNode` (both legal build/probe orientations + native RF),
//   - Streaming `PhysicalMergeJoinNode` (eligible for all 6 join types whenever
//     typed equi-keys exist, aligning key order with `required_order` and
//     factoring in downstream Sort-avoidance & `enclosing_limit_rows`),
//   - `PhysicalRangeJoinNode` (band/interval/single-ineq range joins),
//   - `PhysicalIndexNestedLoopJoinNode` (equi and non-equi index probes),
//   - `PhysicalNestedLoopJoinNode` (fallback for `CROSS` and non-equi joins).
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
    CollectAndConjuncts(join.condition.get(), &conjuncts);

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

  // Shared cost / width / parallelism / probe helpers used across both the
  // non-equi (`{RangeJoin, INLJ, NLJ}`) and equi (`{Hash, Merge, Range, INLJ,
  // NLJ}`) competition paths.
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx);

  const CostEstimate l_base_est{left_base.node->estimated_rows,
                                left_base.node->estimated_cost,
                                left_base.node->estimated_startup_cost};
  const CostEstimate r_base_est{right_base.node->estimated_rows,
                                right_base.node->estimated_cost,
                                right_base.node->estimated_startup_cost};

  const LogicalColumnStatMap left_stat_map =
      CostModel::ResolveLogicalColumnStatMap(*join.children[0], lctx.opt_ctx);
  const LogicalColumnStatMap right_stat_map =
      CostModel::ResolveLogicalColumnStatMap(*join.children[1], lctx.opt_ctx);
  LogicalColumnStatMap combined_stat_map = left_stat_map;
  for (const auto& [k, v] : right_stat_map) {
    combined_stat_map.emplace(k, v);
  }

  const double left_row_width =
      (left_base.node->estimated_row_width_bytes > 0.0)
          ? left_base.node->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                left_base.node->schema, CostModel::ResolvePhysicalColumnSources(
                                            *left_base.node, lctx.opt_ctx));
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
      !unsafe_join_expr && CostModel::PhysicalSubtreeHasParallelSource(
                               *left_base.node, &lctx.opt_ctx);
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
  const double base_seqscan_penalty = seqscan_penalty(left_base.node.get()) +
                                      seqscan_penalty(right_base.node.get());

  // Leaf-only children (no nested `LogicalJoin`) are O(1) to probe; nested
  // join children use `lctx.merge_explore_budget` to bound total work to O(N).
  auto can_probe_ordered_child = [&](const LogicalPlanNode& child) -> bool {
    if (!SubtreeContainsJoin(&child)) {
      return true;
    }
    if (lctx.merge_explore_budget != nullptr &&
        *lctx.merge_explore_budget > 0) {
      --(*lctx.merge_explore_budget);
      return true;
    }
    return false;
  };

  const LogicalProperties* join_lp = LookupLogicalProps(join, lctx);
  const std::optional<double> join_override_rows =
      (join_lp != nullptr) ? std::optional<double>{join_lp->estimated_rows}
                           : std::nullopt;

  if (logical_left_keys.empty()) {
    // Pure non-equi / cross joins: compete 4-way `{NLJ, RANGE, SPATIAL, INLJ}`
    // strictly on effective cost without moving children until the winner is
    // chosen.
    CostEstimate nlj_est = CostModel::EstimateLogicalJoinStep(
        join.join_type, l_base_est, r_base_est, join.condition.get(),
        combined_stat_map, /*is_hash_join=*/false, cost_params, sel_cfg);
    if (join_override_rows.has_value()) {
      nlj_est.rows = *join_override_rows;
    }
    const double nlj_eff_cost =
        effective_join_cost(nlj_est, /*satisfies=*/false,
                            /*output_parallel_eligible=*/false) +
        base_seqscan_penalty +
        (toggles.enable_nestloop ? 0.0 : cost_params.disable_cost);

    std::optional<ExtractedRangeSpec> non_equi_range_spec;
    double non_equi_range_eff_cost = std::numeric_limits<double>::infinity();
    std::optional<SpatialCandidateEval> non_equi_spatial_eval;
    if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
      std::vector<const BoundExpr*> all_conjuncts;
      CollectAndConjuncts(join.condition.get(), &all_conjuncts);

      non_equi_range_spec = TryExtractRangeJoinSpec(
          join.join_type, left_slots, right_slots, all_conjuncts,
          left_base.node->estimated_rows, right_base.node->estimated_rows);
      if (non_equi_range_spec.has_value()) {
        const bool rj_build_left = (join.join_type == JoinType::SEMI ||
                                    join.join_type == JoinType::ANTI)
                                       ? false
                                       : non_equi_range_spec->build_is_left;
        const CostEstimate& rj_b_est = rj_build_left ? l_base_est : r_base_est;
        const CostEstimate& rj_p_est = rj_build_left ? r_base_est : l_base_est;
        const double rj_b_w = rj_build_left ? left_row_width : right_row_width;
        const double rj_p_w = rj_build_left ? right_row_width : left_row_width;
        const bool rj_build_outer =
            (join.join_type == JoinType::FULL) ||
            (join.join_type == JoinType::LEFT && rj_build_left) ||
            (join.join_type == JoinType::RIGHT && !rj_build_left);
        const bool rj_probe_par_cand =
            rj_build_left ? right_par_eligible : left_par_eligible;
        bool rj_spilled = false;
        const double rj_out_rows = join_override_rows.value_or(nlj_est.rows);
        const CostEstimate rj_est = CostModel::EstimateRangeJoinCost(
            rj_build_outer, non_equi_range_spec->mode, rj_b_est, rj_p_est,
            rj_out_rows, /*equi_sel=*/1.0, cost_params, rj_b_w, rj_p_w,
            lctx.opt_ctx.config.work_mem_bytes,
            lctx.opt_ctx.config.max_parallel_workers, rj_probe_par_cand,
            &rj_spilled);
        const bool rj_probe_par =
            !rj_build_outer && !rj_spilled && rj_probe_par_cand;
        non_equi_range_eff_cost =
            effective_join_cost(rj_est, /*satisfies=*/false, rj_probe_par) +
            base_seqscan_penalty;
      }

      if (toggles.enable_spatial_join) {
        if (auto sp_spec = TryExtractSpatialJoinSpec(
                join.join_type, left_slots, right_slots, all_conjuncts,
                combined_stat_map, sel_cfg);
            sp_spec.has_value()) {
          const double sj_out_rows = join_override_rows.value_or(nlj_est.rows);
          non_equi_spatial_eval = EvaluateSpatialJoinOrientations(
              join.join_type, std::move(*sp_spec), l_base_est, r_base_est,
              sj_out_rows, left_row_width, right_row_width, left_par_eligible,
              right_par_eligible, cost_params, lctx.opt_ctx.config,
              base_seqscan_penalty, effective_join_cost);
        }
      }
    }

    auto non_equi_inlj_res = EvaluateBestInljForJoin(
        join, left_base, right_base, required_order, enclosing_limit_rows,
        join_override_rows.has_value() ? join_override_rows
                                       : std::optional<double>{nlj_est.rows},
        lctx, effective_join_cost, seqscan_penalty, can_probe_ordered_child);
    if (!non_equi_inlj_res.ok()) {
      return non_equi_inlj_res.status();
    }
    std::optional<InljCandidateState> non_equi_inlj =
        std::move(non_equi_inlj_res).value();

    enum class NonEquiWinner { NLJ, RANGE, SPATIAL, INLJ };
    NonEquiWinner ne_winner = NonEquiWinner::NLJ;
    double ne_best_cost = nlj_eff_cost;
    if (non_equi_range_spec.has_value() &&
        non_equi_range_eff_cost <= ne_best_cost) {
      ne_best_cost = non_equi_range_eff_cost;
      ne_winner = NonEquiWinner::RANGE;
    }
    if (non_equi_spatial_eval.has_value() &&
        non_equi_spatial_eval->eff_cost < ne_best_cost) {
      ne_best_cost = non_equi_spatial_eval->eff_cost;
      ne_winner = NonEquiWinner::SPATIAL;
    }
    if (non_equi_inlj.has_value() && non_equi_inlj->eff_cost < ne_best_cost) {
      ne_winner = NonEquiWinner::INLJ;
    }

    if (ne_winner == NonEquiWinner::INLJ) {
      return MaterializeInljWinner(join, std::move(*non_equi_inlj),
                                   required_order, left_slots, right_slots,
                                   left_base, right_base, lctx);
    }

    if (ne_winner == NonEquiWinner::SPATIAL) {
      auto sj_res = BuildPhysicalSpatialJoinNode(
          join, std::move(*non_equi_spatial_eval), left_slots, right_slots,
          combined_slots, std::move(left_base.node), std::move(right_base.node),
          lctx);
      if (!sj_res.ok()) {
        return sj_res.status();
      }
      return LoweredPlan{std::move(sj_res).value(), PhysicalProperties{}};
    }

    if (ne_winner == NonEquiWinner::RANGE) {
      auto rj_res = BuildPhysicalRangeJoinNode(
          join, std::move(*non_equi_range_spec), /*logical_left_keys=*/{},
          /*logical_right_keys=*/{}, left_slots, right_slots, combined_slots,
          std::move(left_base.node), std::move(right_base.node), lctx);
      if (!rj_res.ok()) {
        return rj_res.status();
      }
      return LoweredPlan{std::move(rj_res).value(), PhysicalProperties{}};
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
    AnnotateNodeCost(nlj_node.get(), lctx, LookupLogicalProps(join, lctx));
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
      left_merge_req.keys.push_back(
          OrderKey{l_ref->binding, aligned_order_specs[k].is_desc,
                   aligned_order_specs[k].nulls_first});
    } else {
      left_all_direct_cols = false;
    }
    if (const auto* r_ref =
            AsOrderPreservingColRef(aligned_right_logical.back().get())) {
      right_merge_req.keys.push_back(
          OrderKey{r_ref->binding, aligned_order_specs[k].is_desc,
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
  // Candidate 1: `PhysicalHashJoinNode` (Both Legal Orientations + Native RF)
  // ---------------------------------------------------------------------------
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

  const bool hash_right_build_pinned =
      (join.join_type == JoinType::MARK || join.join_type == JoinType::SINGLE);

  // Determine the default build orientation first so tie-breaks remain
  // deterministic, then compete both legal orientations (`left=build` and
  // `right=build`) with native physical Runtime Filter savings! Only `MARK` and
  // `SINGLE` stay pinned to right=build; `SEMI` and `ANTI` also consider
  // left=build (`RIGHT_SEMI` / `RIGHT_ANTI`).
  bool default_build_is_left = false;
  bool default_spilled = false;
  (void)CostModel::EstimateHashJoinStepCost(
      join.join_type, l_base_est, r_base_est, hash_est.rows, cost_params,
      &join_ctx, /*forced_left_is_build=*/std::nullopt, &default_build_is_left,
      &default_spilled);

  std::vector<bool> legal_hash_orientations;
  if (hash_right_build_pinned) {
    legal_hash_orientations.push_back(false);
  } else {
    legal_hash_orientations.push_back(default_build_is_left);
    legal_hash_orientations.push_back(!default_build_is_left);
  }

  bool hash_build_is_left = default_build_is_left;
  double hash_eff_cost = std::numeric_limits<double>::infinity();

  for (bool cand_build_is_left : legal_hash_orientations) {
    bool actual_build_is_left = cand_build_is_left;
    bool cand_spilled = false;
    const CostEstimate cand_step_est = CostModel::EstimateHashJoinStepCost(
        join.join_type, l_base_est, r_base_est, hash_est.rows, cost_params,
        &join_ctx, std::optional<bool>{cand_build_is_left},
        &actual_build_is_left, &cand_spilled);

    const JoinType cand_phys_jt =
        actual_build_is_left
            ? join.join_type
            : (hash_right_build_pinned ? join.join_type
                                       : FlipOuterJoinType(join.join_type));
    const PhysicalPlanNode& cand_build_node =
        actual_build_is_left ? *left_base.node : *right_base.node;
    const PhysicalPlanNode& cand_probe_node =
        actual_build_is_left ? *right_base.node : *left_base.node;
    const auto& cand_build_keys =
        actual_build_is_left ? logical_left_keys : logical_right_keys;
    const auto& cand_probe_keys =
        actual_build_is_left ? logical_right_keys : logical_left_keys;
    const SlotMap& cand_probe_slots =
        actual_build_is_left ? right_slots : left_slots;
    const LogicalColumnStatMap& cand_build_stats =
        actual_build_is_left ? left_stat_map : right_stat_map;
    const LogicalColumnStatMap& cand_probe_stats =
        actual_build_is_left ? right_stat_map : left_stat_map;

    // Discount RF probe savings BEFORE `effective_join_cost(...)` so bounded
    // `LIMIT` proration (`EstimateBoundedLimitCost`) preserves mandatory
    // hash-table build `startup_cost` instead of subtracting unprorated probe
    // savings from an already-prorated limit cost.
    //
    // Note: For build-drain joins (`LEFT` with left-build, `RIGHT` with
    // right-build, `FULL`, `RIGHT_SEMI`, `RIGHT_ANTI`),
    // `cand_step_est.startup_cost == cand_step_est.cost` because build rows
    // emit only after probing finishes. Floor those against
    // `cand_build_node.estimated_cost + 0.01` and keep
    // `rf_step_est.startup_cost == rf_step_est.cost` so RF reduces the probe
    // phase while `LIMIT` still preserves the full blocking cost.
    const bool cand_build_drain =
        (join.join_type == JoinType::FULL) ||
        (join.join_type == JoinType::LEFT && actual_build_is_left) ||
        (join.join_type == JoinType::RIGHT && !actual_build_is_left) ||
        ((join.join_type == JoinType::SEMI ||
          join.join_type == JoinType::ANTI) &&
         actual_build_is_left);
    const double raw_rf_savings = EstimatePhysicalHashJoinRfSavings(
        cand_phys_jt, /*output_build_first=*/actual_build_is_left, cand_spilled,
        cand_build_node, cand_probe_node, cand_build_keys, cand_probe_keys,
        cand_probe_slots, logical_null_safe_keys, cand_build_stats,
        cand_probe_stats, lctx.opt_ctx);
    const double min_total_cost =
        (cand_build_drain ? cand_build_node.estimated_cost
                          : std::max(cand_step_est.startup_cost,
                                     cand_build_node.estimated_cost)) +
        0.01;
    const double max_deductible =
        std::max(0.0, cand_step_est.cost - min_total_cost);
    const double applied_rf = std::min(raw_rf_savings, max_deductible);
    CostEstimate rf_step_est = cand_step_est;
    rf_step_est.cost =
        std::max(min_total_cost, cand_step_est.cost - applied_rf);
    if (cand_build_drain) {
      rf_step_est.startup_cost = rf_step_est.cost;
    }

    const bool cand_probe_par =
        !cand_build_drain && !cand_spilled &&
        (actual_build_is_left ? right_par_eligible : left_par_eligible);

    const double cand_eff_cost =
        effective_join_cost(rf_step_est, /*satisfies=*/false, cand_probe_par) +
        base_seqscan_penalty +
        (toggles.enable_hashjoin ? 0.0 : cost_params.disable_cost);

    if (cand_eff_cost < hash_eff_cost) {
      hash_eff_cost = cand_eff_cost;
      hash_build_is_left = actual_build_is_left;
    }
  }

  // ---------------------------------------------------------------------------
  // Candidate 2: Evaluate Streaming `PhysicalMergeJoinNode`
  // ---------------------------------------------------------------------------
  // Disqualify `MergeJoin` when any join key contains a `VOLATILE` function or
  // subquery, since `WrapChildWithMergeSort` + `MergeJoinSource` would evaluate
  // the key expression twice per row and break sortedness / side effects.
  const bool left_base_ordered =
      left_all_direct_cols && OrderSatisfies(left_base.props, left_merge_req);
  const bool right_base_ordered =
      right_all_direct_cols &&
      OrderSatisfies(right_base.props, right_merge_req);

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
        !IsFailedOrderProbeCached(join.children[0].get(), left_merge_req,
                                  std::nullopt, lctx) &&
        can_probe_ordered_child(*join.children[0]);
    const bool probe_right =
        (!right_base_ordered || force_probe_right) &&
        !right_merge_req.Empty() &&
        !IsFailedOrderProbeCached(join.children[1].get(), right_merge_req,
                                  std::nullopt, lctx) &&
        can_probe_ordered_child(*join.children[1]);

    if (probe_left) {
      auto l_ord = LowerLogicalNode(*join.children[0], left_merge_req,
                                    std::nullopt, lctx);
      if (!l_ord.ok()) {
        return l_ord.status();
      }
      if (!OrderSatisfies(l_ord.value().props, left_merge_req)) {
        RecordFailedOrderProbe(join.children[0].get(), left_merge_req,
                               std::nullopt, lctx);
      }
      mj_left = std::move(l_ord).value();
    }
    if (probe_right) {
      auto r_ord = LowerLogicalNode(*join.children[1], right_merge_req,
                                    std::nullopt, lctx);
      if (!r_ord.ok()) {
        return r_ord.status();
      }
      if (!OrderSatisfies(r_ord.value().props, right_merge_req)) {
        RecordFailedOrderProbe(join.children[1].get(), right_merge_req,
                               std::nullopt, lctx);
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
        l_needs_sort
            ? CostModel::EstimateSortCost(
                  CostEstimate{l_ref_node.estimated_rows,
                               l_ref_node.estimated_cost,
                               l_ref_node.estimated_startup_cost},
                  cost_params, left_row_width,
                  lctx.opt_ctx.config.work_mem_bytes,
                  lctx.opt_ctx.config.max_parallel_workers, l_ref_par)
            : CostEstimate{l_ref_node.estimated_rows, l_ref_node.estimated_cost,
                           l_ref_node.estimated_startup_cost};
    const CostEstimate r_mj_est =
        r_needs_sort
            ? CostModel::EstimateSortCost(
                  CostEstimate{r_ref_node.estimated_rows,
                               r_ref_node.estimated_cost,
                               r_ref_node.estimated_startup_cost},
                  cost_params, right_row_width,
                  lctx.opt_ctx.config.work_mem_bytes,
                  lctx.opt_ctx.config.max_parallel_workers, r_ref_par)
            : CostEstimate{r_ref_node.estimated_rows, r_ref_node.estimated_cost,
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
    nlj_eff_cost = effective_join_cost(nlj_est, /*satisfies=*/false,
                                       /*output_parallel_eligible=*/false) +
                   base_seqscan_penalty +
                   (toggles.enable_nestloop ? 0.0 : cost_params.disable_cost);
  }

  // ---------------------------------------------------------------------------
  // Candidate 4: Evaluate Equi + Band `PhysicalRangeJoinNode` & Equi + Spatial
  // `PhysicalSpatialJoinNode`
  // ---------------------------------------------------------------------------
  // Eligible when equi-keys coexist with a band/inequality or spatial residual.
  // Wins over `HashJoin`/`MergeJoin` when low-NDV equi buckets force scanning
  // wide colliding chains (`O(N * M / ndv)` vs `O((N + M) log M)`).
  std::optional<ExtractedRangeSpec> equi_band_spec;
  double range_eff_cost = std::numeric_limits<double>::infinity();
  double hash_band_collision_extra = 0.0;
  std::optional<SpatialCandidateEval> equi_spatial_eval;
  double hash_spatial_collision_extra = 0.0;

  if (!logical_residual.empty()) {
    std::optional<double> cached_equi_sel;
    auto compute_equi_sel = [&]() -> double {
      if (cached_equi_sel.has_value()) {
        return *cached_equi_sel;
      }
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
      const double denom = std::max(1.0, l_base_est.rows * r_base_est.rows);
      cached_equi_sel = std::clamp(equi_only_est.rows / denom, 0.0, 1.0);
      return *cached_equi_sel;
    };

    const double hj_build_rows =
        hash_build_is_left ? l_base_est.rows : r_base_est.rows;
    const double hj_probe_rows =
        hash_build_is_left ? r_base_est.rows : l_base_est.rows;

    if (!has_null_safe_key) {
      std::vector<const BoundExpr*> residual_views;
      residual_views.reserve(logical_residual.size());
      for (const auto& e : logical_residual) {
        residual_views.push_back(e.get());
      }

      equi_band_spec = TryExtractRangeJoinSpec(
          join.join_type, left_slots, right_slots, residual_views,
          left_base.node->estimated_rows, right_base.node->estimated_rows);

      if (equi_band_spec.has_value()) {
        const double equi_sel = compute_equi_sel();
        const double avg_bucket_chain = std::max(1.0, hj_build_rows * equi_sel);
        if (avg_bucket_chain > 4.0) {
          // Charge HashJoin for per-probe residual band scans across colliding
          // bucket entries (`O(N * M / ndv)`).
          hash_band_collision_extra =
              hj_probe_rows * avg_bucket_chain * cost_params.nlj_pair_cost;
        }

        const bool rj_build_left = (join.join_type == JoinType::SEMI ||
                                    join.join_type == JoinType::ANTI)
                                       ? false
                                       : equi_band_spec->build_is_left;
        const CostEstimate& rj_b_est = rj_build_left ? l_base_est : r_base_est;
        const CostEstimate& rj_p_est = rj_build_left ? r_base_est : l_base_est;
        const double rj_b_w = rj_build_left ? left_row_width : right_row_width;
        const double rj_p_w = rj_build_left ? right_row_width : left_row_width;
        const bool rj_build_outer =
            (join.join_type == JoinType::FULL) ||
            (join.join_type == JoinType::LEFT && rj_build_left) ||
            (join.join_type == JoinType::RIGHT && !rj_build_left);
        const bool rj_probe_par_cand =
            rj_build_left ? right_par_eligible : left_par_eligible;
        bool rj_spilled = false;
        const CostEstimate rj_est = CostModel::EstimateRangeJoinCost(
            rj_build_outer, equi_band_spec->mode, rj_b_est, rj_p_est,
            hash_est.rows, equi_sel, cost_params, rj_b_w, rj_p_w,
            lctx.opt_ctx.config.work_mem_bytes,
            lctx.opt_ctx.config.max_parallel_workers, rj_probe_par_cand,
            &rj_spilled);
        const bool rj_probe_par =
            !rj_build_outer && !rj_spilled && rj_probe_par_cand;
        range_eff_cost =
            effective_join_cost(rj_est, /*satisfies=*/false, rj_probe_par) +
            base_seqscan_penalty;
      }
    }

    if (toggles.enable_spatial_join && join.condition != nullptr) {
      // Pass ALL original conjuncts so equi-keys remain preserved in
      // `PhysicalSpatialJoinNode::residual_condition`.
      std::vector<const BoundExpr*> all_conjuncts;
      CollectAndConjuncts(join.condition.get(), &all_conjuncts);
      if (auto sp_spec = TryExtractSpatialJoinSpec(join.join_type, left_slots,
                                                   right_slots, all_conjuncts,
                                                   combined_stat_map, sel_cfg);
          sp_spec.has_value()) {
        const double equi_sel = compute_equi_sel();
        const double avg_bucket_chain = std::max(1.0, hj_build_rows * equi_sel);
        const double sj_out_rows = join_override_rows.value_or(hash_est.rows);
        equi_spatial_eval = EvaluateSpatialJoinOrientations(
            join.join_type, std::move(*sp_spec), l_base_est, r_base_est,
            sj_out_rows, left_row_width, right_row_width, left_par_eligible,
            right_par_eligible, cost_params, lctx.opt_ctx.config,
            base_seqscan_penalty, effective_join_cost);
        if (avg_bucket_chain > 4.0) {
          // Charge HashJoin/MergeJoin for evaluating the expensive spatial
          // predicate across colliding equi-bucket chains.
          const double spatial_refine_cost =
              std::max(cost_params.nlj_pair_cost,
                       SpatialJoinRefineMult(equi_spatial_eval->pred_kind) *
                           0.10 * cost_params.seq_page_cost);
          hash_spatial_collision_extra =
              hj_probe_rows * avg_bucket_chain * spatial_refine_cost;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Candidate 5: Evaluate `PhysicalIndexNestedLoopJoinNode` (`INLJ`)
  // ---------------------------------------------------------------------------
  auto inlj_res = EvaluateBestInljForJoin(
      join, left_base, right_base, required_order, enclosing_limit_rows,
      join_override_rows.has_value() ? join_override_rows
                                     : std::optional<double>{hash_est.rows},
      lctx, effective_join_cost, seqscan_penalty, can_probe_ordered_child);
  if (!inlj_res.ok()) {
    return inlj_res.status();
  }
  std::optional<InljCandidateState> inlj_state = std::move(inlj_res).value();

  // Global minimum 6-way winner selection across all eligible candidates:
  // `{HASH, MERGE, RANGE, SPATIAL, INLJ, NLJ}`.
  enum class JoinWinner { HASH, MERGE, NLJ, RANGE, SPATIAL, INLJ };
  JoinWinner winner = JoinWinner::HASH;
  if (toggles.enable_hashjoin) {
    double best_eff = hash_eff_cost;
    if (merge_state.has_value() && merge_state->eff_cost < best_eff) {
      best_eff = merge_state->eff_cost;
      winner = JoinWinner::MERGE;
    }
    if (inlj_state.has_value() && inlj_state->eff_cost < best_eff) {
      best_eff = inlj_state->eff_cost;
      winner = JoinWinner::INLJ;
    }
    const bool range_beats_equi =
        equi_band_spec.has_value() &&
        range_eff_cost < hash_eff_cost + hash_band_collision_extra &&
        (!merge_state.has_value() ||
         range_eff_cost < merge_state->eff_cost + hash_band_collision_extra) &&
        (!inlj_state.has_value() || range_eff_cost < inlj_state->eff_cost);
    const bool spatial_beats_equi =
        equi_spatial_eval.has_value() &&
        equi_spatial_eval->eff_cost <
            hash_eff_cost + hash_spatial_collision_extra &&
        (!merge_state.has_value() ||
         equi_spatial_eval->eff_cost <
             merge_state->eff_cost + hash_spatial_collision_extra) &&
        (!inlj_state.has_value() ||
         equi_spatial_eval->eff_cost < inlj_state->eff_cost);
    if (range_beats_equi && spatial_beats_equi) {
      winner = (equi_spatial_eval->eff_cost < range_eff_cost)
                   ? JoinWinner::SPATIAL
                   : JoinWinner::RANGE;
    } else if (spatial_beats_equi) {
      winner = JoinWinner::SPATIAL;
    } else if (range_beats_equi) {
      winner = JoinWinner::RANGE;
    }
  } else {
    const double hash_extra =
        std::max(hash_band_collision_extra, hash_spatial_collision_extra);
    double best_eff = hash_eff_cost + hash_extra;
    if (nlj_eff_cost <= best_eff) {
      best_eff = nlj_eff_cost;
      winner = JoinWinner::NLJ;
    }
    if (equi_band_spec.has_value() && range_eff_cost < best_eff) {
      best_eff = range_eff_cost;
      winner = JoinWinner::RANGE;
    }
    if (equi_spatial_eval.has_value() &&
        equi_spatial_eval->eff_cost < best_eff) {
      best_eff = equi_spatial_eval->eff_cost;
      winner = JoinWinner::SPATIAL;
    }
    if (merge_state.has_value()) {
      const double merge_penalty =
          (winner == JoinWinner::RANGE)
              ? hash_band_collision_extra
              : ((winner == JoinWinner::SPATIAL) ? hash_spatial_collision_extra
                                                 : 0.0);
      if (merge_state->eff_cost + merge_penalty <= best_eff) {
        best_eff = merge_state->eff_cost;
        winner = JoinWinner::MERGE;
      }
    }
    if (inlj_state.has_value() && inlj_state->eff_cost < best_eff) {
      winner = JoinWinner::INLJ;
    }
  }

  if (winner == JoinWinner::INLJ) {
    return MaterializeInljWinner(join, std::move(*inlj_state), required_order,
                                 left_slots, right_slots, left_base, right_base,
                                 lctx);
  }

  if (winner == JoinWinner::SPATIAL) {
    auto sj_res = BuildPhysicalSpatialJoinNode(
        join, std::move(*equi_spatial_eval), left_slots, right_slots,
        combined_slots, std::move(left_base.node), std::move(right_base.node),
        lctx);
    if (!sj_res.ok()) {
      return sj_res.status();
    }
    return LoweredPlan{std::move(sj_res).value(), PhysicalProperties{}};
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
      final_left =
          WrapChildWithMergeSort(std::move(final_left), merge_state->left_keys,
                                 aligned_order_specs, lctx);
    } else {
      MarkSubtreePreserveOrder(final_left.get());
    }
    if (merge_state->r_needs_sort) {
      final_right = WrapChildWithMergeSort(std::move(final_right),
                                           merge_state->right_keys,
                                           aligned_order_specs, lctx);
    } else {
      MarkSubtreePreserveOrder(final_right.get());
    }

    auto mj_node = std::make_unique<PhysicalMergeJoinNode>(
        join.join_type, std::move(merge_state->left_keys),
        std::move(merge_state->right_keys), std::move(aligned_order_specs),
        CombinePhysicalAndConjuncts(std::move(merge_state->residual)),
        join.schema, std::move(final_left), std::move(final_right));
    AnnotateNodeCost(mj_node.get(), lctx, LookupLogicalProps(join, lctx));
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
    AnnotateNodeCost(nlj_node.get(), lctx, LookupLogicalProps(join, lctx));
    return LoweredPlan{std::move(nlj_node), PhysicalProperties{}};
  }

  // ---------------------------------------------------------------------------
  // Candidate 1 Winner: Build `PhysicalHashJoinNode`
  // ---------------------------------------------------------------------------
  auto left_phys = std::move(left_base.node);
  auto right_phys = std::move(right_base.node);

  // `MARK` / `SINGLE` pin `children[0]` = right (`output_build_first = false`).
  // `SEMI` / `ANTI` and `INNER` / `OUTER` use the width-, `work_mem`-, and
  // Runtime-Filter-aware build orientation chosen in Candidate 1 above.
  const bool build_is_left =
      hash_right_build_pinned ? false : hash_build_is_left;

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
    phys_jt = hash_right_build_pinned ? join.join_type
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
  AnnotateNodeCost(hj_node.get(), lctx, LookupLogicalProps(join, lctx));
  return LoweredPlan{std::move(hj_node), PhysicalProperties{}};
}

}  // namespace rocksql::physical_opt_detail
