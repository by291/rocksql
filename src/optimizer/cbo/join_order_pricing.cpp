// =============================================================================
// optimizer/cbo/join_order_pricing.cpp — Pareto Frontier, Leaf Seeding & Join Costing
// =============================================================================
//
// Implements base-leaf inspection, Runtime Filter benefit estimation, Pareto
// frontier insertion/dominance pruning, base-leaf access-path seeding (PK
// SeqScan, Columnar PAX, and order-providing IndexScan candidates), and join
// algorithm costing (`HashJoin`, `MergeJoin`, `INLJ`, `NestedLoopJoin`) for
// `HypergraphDpSolver`.
// =============================================================================

#include "optimizer/cbo/join_order_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/index_enums.hpp"
#include "common/obs/logging.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/join_hypergraph.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::join_order_detail {
namespace {

using optimizer_detail::ExprHasVolatileOrSubquery;
using optimizer_detail::HyperLeaf;
using optimizer_detail::IsSubset;
using optimizer_detail::MinBitIndex;
using optimizer_detail::SingleBit;

// =============================================================================
// Helpers for Leaf Inspection, Stats Collection & Equi-Join Key Extraction
// =============================================================================

struct ExtractedLeafGet {
  const LogicalGet* get = nullptr;
  const BoundExpr* filter_pred = nullptr;
};

ExtractedLeafGet TryExtractLeafGet(const LogicalPlanNode* node) noexcept {
  ExtractedLeafGet res;
  if (node == nullptr) {
    return res;
  }
  if (node->kind == LogicalPlanKind::GET) {
    res.get = static_cast<const LogicalGet*>(node);
    return res;
  }
  if (node->kind == LogicalPlanKind::FILTER && !node->children.empty() &&
      node->children[0] != nullptr &&
      node->children[0]->kind == LogicalPlanKind::GET) {
    const auto& flt = static_cast<const LogicalFilter&>(*node);
    res.get = static_cast<const LogicalGet*>(flt.children[0].get());
    res.filter_pred = flt.predicate.get();
    return res;
  }
  return res;
}

PhysicalProperties DeriveExistingLeafProperties(
    const LogicalPlanNode* node,
    StorageFormat scan_format = StorageFormat::ROW_ROCKSDB) {
  if (node == nullptr) {
    return {};
  }
  if (node->kind == LogicalPlanKind::GET) {
    return DeriveSeqScanProperties(static_cast<const LogicalGet&>(*node),
                                   scan_format);
  }
  if (node->kind == LogicalPlanKind::FILTER && !node->children.empty() &&
      node->children[0] != nullptr) {
    const auto& flt = static_cast<const LogicalFilter&>(*node);
    const PhysicalProperties ch =
        DeriveExistingLeafProperties(flt.children[0].get(), scan_format);
    return PropagateFilterProperties(ch, flt.predicate.get());
  }
  return {};
}

ankerl::unordered_dense::set<ColumnBinding> CollectVisibleBindings(
    const JoinHypergraph& hg, NodeSet visible_leaves) {
  ankerl::unordered_dense::set<ColumnBinding> out;
  NodeSet m = visible_leaves;
  while (m != 0) {
    const size_t lid = MinBitIndex(m);
    const auto& leaf_bindings = hg.leaves[lid].bindings;
    out.insert(leaf_bindings.begin(), leaf_bindings.end());
    m &= (m - 1);
  }
  return out;
}

// Unwraps identity or unconstrained widening `GEOMETRY -> GEOMETRY` casts.
[[nodiscard]] const BoundExpr* StripIdentityGeometryCastForPricing(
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

[[nodiscard]] bool BindingsAreSubsetOfLeaves(const BoundExpr* expr,
                                             const JoinHypergraph& hg,
                                             NodeSet allowed_leaves,
                                             bool* out_non_empty) {
  ankerl::unordered_dense::set<ColumnBinding> refs;
  CollectReferencedBindings(expr, &refs);
  *out_non_empty = !refs.empty();
  for (const ColumnBinding& b : refs) {
    const auto it = hg.binding_to_leaf.find(b);
    if (it == hg.binding_to_leaf.end() ||
        (allowed_leaves & SingleBit(it->second)) == 0) {
      return false;
    }
  }
  return true;
}

struct PricingSpatialJoinSpec {
  bool allow_left_build = true;
  bool allow_right_build = true;
  bool arg0_is_left = true;
  SpatialPredKind fwd_kind = SpatialPredKind::INTERSECTS;
  SpatialPredKind rev_kind = SpatialPredKind::INTERSECTS;
  double est_sel = 1.0;
};

[[nodiscard]] std::optional<PricingSpatialJoinSpec>
TryExtractPricingSpatialJoinSpec(
    JoinType join_type, const std::vector<std::unique_ptr<BoundExpr>>& conds,
    const JoinHypergraph& hg, NodeSet left_vis, NodeSet right_vis,
    const LogicalColumnStatMap& combined_stats, SelectivityConfig sel_cfg) {
  if (join_type != JoinType::INNER && join_type != JoinType::LEFT &&
      join_type != JoinType::RIGHT && join_type != JoinType::FULL &&
      join_type != JoinType::SEMI && join_type != JoinType::ANTI) {
    return std::nullopt;
  }

  const bool right_build_pinned =
      (join_type == JoinType::SEMI || join_type == JoinType::ANTI);
  std::optional<PricingSpatialJoinSpec> best;

  for (const auto& pred_uptr : conds) {
    const BoundExpr* pred = pred_uptr.get();
    if (pred == nullptr || pred->kind != BoundExprKind::SCALAR_FUNC) {
      continue;
    }
    const auto& sf = static_cast<const BoundScalarFuncExpr&>(*pred);
    if (sf.func == nullptr ||
        sf.func->volatility == FunctionVolatility::VOLATILE) {
      continue;
    }
    const SpatialPredSpec* spec =
        LookupSpatialPredSpec(sf.func->name, sf.args.size());
    if (spec == nullptr || sf.args.size() != spec->arity) {
      continue;
    }

    const BoundExpr* arg0 =
        StripIdentityGeometryCastForPricing(sf.args[0].get());
    const BoundExpr* arg1 =
        StripIdentityGeometryCastForPricing(sf.args[1].get());
    if (arg0 == nullptr || arg1 == nullptr ||
        arg0->return_type.id != TypeId::GEOMETRY ||
        arg1->return_type.id != TypeId::GEOMETRY ||
        ExprHasVolatileOrSubquery(arg0) || ExprHasVolatileOrSubquery(arg1)) {
      continue;
    }

    bool a0_non_empty = false;
    bool a1_non_empty = false;
    const bool a0_left =
        BindingsAreSubsetOfLeaves(arg0, hg, left_vis, &a0_non_empty) &&
        a0_non_empty;
    const bool a0_right =
        !a0_left &&
        BindingsAreSubsetOfLeaves(arg0, hg, right_vis, &a0_non_empty) &&
        a0_non_empty;
    const bool a1_left =
        BindingsAreSubsetOfLeaves(arg1, hg, left_vis, &a1_non_empty) &&
        a1_non_empty;
    const bool a1_right =
        !a1_left &&
        BindingsAreSubsetOfLeaves(arg1, hg, right_vis, &a1_non_empty) &&
        a1_non_empty;
    if (!((a0_left && a1_right) || (a0_right && a1_left))) {
      continue;
    }

    bool allow_left_build = !right_build_pinned;
    bool allow_right_build = true;
    if (spec->arity == 3u) {
      const BoundExpr* arg2 = sf.args[2].get();
      if (arg2 == nullptr || ExprHasVolatileOrSubquery(arg2)) {
        continue;
      }
      bool r_non_empty = false;
      const bool r_left =
          BindingsAreSubsetOfLeaves(arg2, hg, left_vis, &r_non_empty);
      if (!r_non_empty) {
        // Constant/parameter radius: either legal orientation works.
      } else if (r_left) {
        allow_left_build = false;
        allow_right_build = true;
      } else if (BindingsAreSubsetOfLeaves(arg2, hg, right_vis, &r_non_empty)) {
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
        CostModel::EstimateLogicalSelectivity(pred, combined_stats, sel_cfg);
    PricingSpatialJoinSpec cand{allow_left_build, allow_right_build, a0_left,
                                spec->fwd_kind,   spec->rev_kind,    est_sel};
    const bool better = !best.has_value() ||
                        cand.est_sel + 1e-12 < best->est_sel ||
                        (std::abs(cand.est_sel - best->est_sel) <= 1e-12 &&
                         best->fwd_kind == SpatialPredKind::BBOX_OVERLAPS &&
                         cand.fwd_kind != SpatialPredKind::BBOX_OVERLAPS);
    if (better) {
      best = cand;
    }
  }

  return best;
}

// Extracts same-type non-volatile `MergeJoin` equi-join key pairs
// `(left_keys[i] = right_keys[i])` where `left_keys[i]` references strictly
// `left_visible` and `right_keys[i]` references strictly `right_visible`.
void ExtractMergeJoinKeys(
    const std::vector<std::unique_ptr<BoundExpr>>& cond_exprs,
    const JoinHypergraph& hg, NodeSet left_visible, NodeSet right_visible,
    std::vector<std::unique_ptr<BoundExpr>>* out_left_keys,
    std::vector<std::unique_ptr<BoundExpr>>* out_right_keys) {
  for (const auto& pred : cond_exprs) {
    if (pred == nullptr || pred->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*pred);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr ||
        bin.left->return_type != bin.right->return_type) {
      continue;
    }
    if (ExprHasVolatileOrSubquery(bin.left.get()) ||
        ExprHasVolatileOrSubquery(bin.right.get())) {
      continue;
    }

    ankerl::unordered_dense::set<ColumnBinding> l_refs;
    ankerl::unordered_dense::set<ColumnBinding> r_refs;
    CollectReferencedBindings(bin.left.get(), &l_refs);
    CollectReferencedBindings(bin.right.get(), &r_refs);
    if (l_refs.empty() || r_refs.empty()) {
      continue;
    }

    auto mask_of = [&](const ankerl::unordered_dense::set<ColumnBinding>& refs,
                       NodeSet* out_m) -> bool {
      NodeSet acc = 0;
      for (const ColumnBinding& b : refs) {
        const auto it = hg.binding_to_leaf.find(b);
        if (it == hg.binding_to_leaf.end()) {
          return false;
        }
        acc |= SingleBit(it->second);
      }
      *out_m = acc;
      return acc != 0;
    };

    NodeSet lm = 0;
    NodeSet rm = 0;
    if (!mask_of(l_refs, &lm) || !mask_of(r_refs, &rm)) {
      continue;
    }

    if (IsSubset(lm, left_visible) && IsSubset(rm, right_visible)) {
      out_left_keys->push_back(bin.left->Clone());
      out_right_keys->push_back(bin.right->Clone());
    } else if (IsSubset(rm, left_visible) && IsSubset(lm, right_visible)) {
      out_left_keys->push_back(bin.right->Clone());
      out_right_keys->push_back(bin.left->Clone());
    }
  }
}

const BoundColumnRefExpr* AsOrderPreservingKeyColRef(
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

OrderSpec BuildOrderSpecFromKeyExprs(
    const std::vector<std::unique_ptr<BoundExpr>>& keys,
    const std::vector<size_t>& perm, bool is_desc) {
  OrderSpec spec;
  spec.keys.reserve(perm.size());
  for (size_t idx : perm) {
    const auto* cref = AsOrderPreservingKeyColRef(keys[idx].get());
    if (cref == nullptr) {
      return {};  // Non-order-preserving join expression requires explicit Sort.
    }
    spec.keys.push_back(OrderKey{cref->binding, is_desc,
                                 /*nulls_first=*/is_desc});
  }
  return spec;
}

// =============================================================================
// Expected Runtime Filter Pruning Benefit (`TraceProbeColumnToScans`-Aligned)
// =============================================================================

constexpr double kRfSavingsWeight = 0.5;
constexpr double kRfMinSelectivity = 0.05;
constexpr double kRfMaxBeneficialSelectivity = 0.85;
// Minimum probe-side cardinality before crediting Runtime Filter Bloom/MinMax
// pruning (avoids overriding OLTP point-lookup `INLJ` plans on tiny probes).
constexpr double kRfMinProbeRows = 256.0;

struct RfBenefitResult {
  double savings = 0.0;
  size_t target_leaf = 0;
  double rf_sel = 1.0;
  bool active = false;
};

double EstimateExprDistinctCount(const BoundExpr* expr, double side_rows,
                                 const LogicalColumnStatMap& stats) noexcept {
  const double clamped_rows = std::max(1.0, side_rows);
  if (expr != nullptr && expr->kind == BoundExprKind::COLUMN_REF) {
    const auto& cref = static_cast<const BoundColumnRefExpr&>(*expr);
    const auto it = stats.find(cref.binding);
    if (it != stats.end() && it->second.col_stats != nullptr &&
        it->second.col_stats->ndv > 0) {
      return std::min(clamped_rows,
                      static_cast<double>(it->second.col_stats->ndv));
    }
  }
  return clamped_rows;
}

// Estimates expected Runtime Filter Bloom/MinMax pruning benefit for one
// `HashJoin` orientation (`build_entry` -> `probe_entry`), strictly matching:
//   - `runtime_filter_pushdown.cpp` (`INNER`, `SEMI` right-build, and
//     Build-outer `LEFT`; direct non-volatile same-type `BoundColumnRefExpr`
//     probe key; non-null-safe `BinaryOp::EQ`);
//   - `runtime_filter.cpp` (`work_mem_bytes`-aware Bloom saturation gate:
//     `max_bloom_bits = min(2 MiB, max(64 KiB, work_mem / 4)) * 8`, active
//     only when `build_rows <= max_bloom_bits / 2`);
//   - `TraceProbeColumnToScans` (`probe_entry.rf_traceable_leaves`), scoping
//     savings strictly to the targeted probe leaf's remaining scan cost plus
//     hash-probe CPU cost.
RfBenefitResult EstimateRuntimeFilterBenefit(
    JoinType join_type, bool left_is_build, bool spilled,
    const DpPlanEntry& build_entry, const DpPlanEntry& probe_entry,
    const std::vector<std::unique_ptr<BoundExpr>>& cond_exprs,
    const JoinHypergraph& hg, const LogicalColumnStatMap& combined_stats,
    const OptimizerContext& ctx) {
  RfBenefitResult best;
  if (!ctx.config.toggles.enable_runtime_filter ||
      !ctx.config.toggles.enable_hashjoin || spilled) {
    return best;
  }

  // Strictly eligible physical HashJoin types:
  //   - `INNER` (either orientation)
  //   - `SEMI` (either orientation: right-build filters outer probe;
  //     `RIGHT_SEMI` filters inner probe)
  //   - `RIGHT_ANTI` (`ANTI && left_is_build` filters inner probe)
  //   - Build-outer `LEFT` (`left_is_build`: filtering Probe-side right rows
  //     is sound; filtering Probe-side left rows in physical `RIGHT` is NOT!)
  const bool eligible_join = (join_type == JoinType::INNER) ||
                             (join_type == JoinType::SEMI) ||
                             (join_type == JoinType::ANTI && left_is_build) ||
                             (join_type == JoinType::LEFT && left_is_build);
  if (!eligible_join || probe_entry.rf_traceable_leaves.empty() ||
      build_entry.est.rows <= 0.0 || probe_entry.est.rows < kRfMinProbeRows) {
    return best;
  }

  // Bloom non-saturation gate matching `src/execution/runtime_filter.cpp:428`.
  const size_t max_bloom_bytes = std::min<size_t>(
      2ULL * 1024ULL * 1024ULL,
      std::max<size_t>(64ULL * 1024ULL,
                       static_cast<size_t>(ctx.config.work_mem_bytes / 4ULL)));
  const double max_bloom_bits = static_cast<double>(max_bloom_bytes) * 8.0;
  if (build_entry.est.rows > max_bloom_bits / 2.0) {
    return best;
  }

  auto side_mask_of = [&](const BoundExpr* e, NodeSet* out_m) -> bool {
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(e, &refs);
    if (refs.empty()) {
      return false;
    }
    NodeSet acc = 0;
    for (const ColumnBinding& b : refs) {
      const auto it = hg.binding_to_leaf.find(b);
      if (it == hg.binding_to_leaf.end()) {
        return false;
      }
      acc |= SingleBit(it->second);
    }
    *out_m = acc;
    return acc != 0;
  };

  for (const auto& pred : cond_exprs) {
    if (pred == nullptr || pred->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*pred);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
      continue;
    }
    if (bin.left->return_type.id == TypeId::SQL_NULL ||
        bin.left->return_type.id == TypeId::INVALID ||
        bin.left->return_type != bin.right->return_type) {
      continue;
    }
    if (ExprHasVolatileOrSubquery(bin.left.get()) ||
        ExprHasVolatileOrSubquery(bin.right.get())) {
      continue;
    }

    NodeSet lm = 0;
    NodeSet rm = 0;
    if (!side_mask_of(bin.left.get(), &lm) ||
        !side_mask_of(bin.right.get(), &rm)) {
      continue;
    }

    const BoundExpr* build_expr = nullptr;
    const BoundExpr* probe_expr = nullptr;
    if (IsSubset(lm, build_entry.visible_leaves) &&
        IsSubset(rm, probe_entry.visible_leaves)) {
      build_expr = bin.left.get();
      probe_expr = bin.right.get();
    } else if (IsSubset(rm, build_entry.visible_leaves) &&
               IsSubset(lm, probe_entry.visible_leaves)) {
      build_expr = bin.right.get();
      probe_expr = bin.left.get();
    } else {
      continue;
    }

    // `AttachRuntimeFiltersRec` requires a direct `BoundColumnRefExpr` on the
    // probe side tracing cleanly to an RF-eligible base scan leaf.
    if (probe_expr->kind != BoundExprKind::COLUMN_REF) {
      continue;
    }
    const auto& p_col = static_cast<const BoundColumnRefExpr&>(*probe_expr);
    const auto leaf_it = hg.binding_to_leaf.find(p_col.binding);
    if (leaf_it == hg.binding_to_leaf.end()) {
      continue;
    }
    const size_t target_lid = leaf_it->second;
    const auto trace_it = probe_entry.rf_traceable_leaves.find(target_lid);
    if (trace_it == probe_entry.rf_traceable_leaves.end() ||
        trace_it->second <= 0.0) {
      continue;
    }

    const double build_ndv = EstimateExprDistinctCount(
        build_expr, build_entry.est.rows, combined_stats);
    const double probe_ndv = EstimateExprDistinctCount(
        probe_expr, probe_entry.est.rows, combined_stats);
    const double rf_sel = std::clamp(build_ndv / std::max(1.0, probe_ndv),
                                     kRfMinSelectivity, 1.0);
    if (rf_sel >= kRfMaxBeneficialSelectivity) {
      continue;
    }

    const double reducible_cost =
        trace_it->second +
        probe_entry.est.rows * ctx.config.cost.hash_probe_row_cost;
    const double cand_savings =
        reducible_cost * (1.0 - rf_sel) * kRfSavingsWeight;
    if (cand_savings > best.savings) {
      best.savings = cand_savings;
      best.target_leaf = target_lid;
      best.rf_sel = rf_sel;
      best.active = true;
    }
  }

  return best;
}

}  // namespace

LogicalColumnStatMap CollectVisibleStats(const JoinHypergraph& hg,
                                         NodeSet visible_leaves) {
  LogicalColumnStatMap stats;
  NodeSet m = visible_leaves;
  while (m != 0) {
    const size_t lid = MinBitIndex(m);
    for (const auto& [b, src] : hg.leaves[lid].stat_map) {
      stats.emplace(b, src);
    }
    m &= (m - 1);
  }
  return stats;
}

// Inserts `cand` into `dp[cand.mask]` enforcing exact Pareto dominance and
// cross-order sort pruning (`<= kMaxParetoPlansPerSubset`).
void HypergraphDpSolver::InsertParetoPlan(DpPlanEntry cand) {
  const NodeSet subset_mask = cand.mask;
  auto& bucket = dp[subset_mask];
  if (bucket.empty()) {
    const size_t idx = pool.size();
    pool.push_back(std::move(cand));
    bucket.push_back(idx);
    return;
  }

  const DpPlanEntry& cur_best = pool[bucket[0]];
  if (cand.est.cost < cur_best.est.cost) {
    // `cand` becomes the new globally cheapest plan (`bucket[0]`).
    const size_t old_best_idx = bucket[0];
    const double new_sort_thresh = SortThresholdFor(cand);
    const uint32_t new_mask = cand.satisfied_order_mask;
    const size_t new_idx = pool.size();
    pool.push_back(std::move(cand));

    std::vector<size_t> next_bucket;
    next_bucket.reserve(kMaxParetoPlansPerSubset);
    next_bucket.push_back(new_idx);

    auto maybe_keep = [&](size_t e_idx) {
      const DpPlanEntry& e = pool[e_idx];
      if (e.satisfied_order_mask == 0) {
        return;
      }
      if ((new_mask & e.satisfied_order_mask) == e.satisfied_order_mask) {
        return;  // Strictly dominated by cheaper `new_idx`.
      }
      if (e.est.cost >= new_sort_thresh) {
        return;  // Cheaper to sort `new_idx`.
      }
      next_bucket.push_back(e_idx);
    };

    maybe_keep(old_best_idx);
    for (size_t i = 1; i < bucket.size(); ++i) {
      maybe_keep(bucket[i]);
    }
    bucket = std::move(next_bucket);
  } else {
    // `cand` is NOT cheaper than `bucket[0]`: only keep if it provides a
    // non-empty interesting order cheaper than sorting `bucket[0]` and not
    // dominated by any existing plan in `bucket`.
    if (cand.satisfied_order_mask == 0) {
      return;
    }
    const double sort_thresh = SortThresholdFor(cur_best);
    if (cand.est.cost >= sort_thresh) {
      return;
    }
    for (size_t e_idx : bucket) {
      const DpPlanEntry& e = pool[e_idx];
      if ((e.satisfied_order_mask & cand.satisfied_order_mask) ==
              cand.satisfied_order_mask &&
          e.est.cost <= cand.est.cost) {
        return;  // Dominated by `e`.
      }
    }

    // Prune any existing non-best entries dominated by `cand`.
    std::vector<size_t> next_bucket;
    next_bucket.reserve(bucket.size() + 1);
    next_bucket.push_back(bucket[0]);
    for (size_t i = 1; i < bucket.size(); ++i) {
      const DpPlanEntry& e = pool[bucket[i]];
      if ((cand.satisfied_order_mask & e.satisfied_order_mask) ==
              e.satisfied_order_mask &&
          cand.est.cost <= e.est.cost) {
        continue;
      }
      next_bucket.push_back(bucket[i]);
    }

    const size_t new_idx = pool.size();
    pool.push_back(std::move(cand));
    next_bucket.push_back(new_idx);
    bucket = std::move(next_bucket);
  }

  // Enforce bounded frontier size `<= kMaxParetoPlansPerSubset`: retain
  // `bucket[0]`, prioritize plans satisfying parent `required_order` (bit 0),
  // then lowest cost.
  if (bucket.size() > kMaxParetoPlansPerSubset) {
    const size_t orig_size = bucket.size();
    std::sort(bucket.begin() + 1, bucket.end(), [&](size_t a, size_t b) {
      const bool a_req = order_cat.has_parent_required &&
                         ((pool[a].satisfied_order_mask & 1u) != 0);
      const bool b_req = order_cat.has_parent_required &&
                         ((pool[b].satisfied_order_mask & 1u) != 0);
      if (a_req != b_req) {
        return a_req;
      }
      return pool[a].est.cost < pool[b].est.cost;
    });
    bucket.resize(kMaxParetoPlansPerSubset);

    RSQL_LOG(OPTIMIZER, DEBUG, "join_order_pareto_truncated",
             KV("subset_mask", subset_mask), KV("before", orig_size),
             KV("max_plans", kMaxParetoPlansPerSubset));
  }
}

// Seeds every base leaf with its baseline access path (`SeqScan` / barrier)
// AND any order-providing or filter-selective `IndexScan` candidates (`PK` +
// MVCC-visible secondary indexes in `FORWARD` / `BACKWARD` directions).
void HypergraphDpSolver::SeedLeaves() {
  pool.reserve(hg.leaves.size() * 8);
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(ctx);

  for (size_t i = 0; i < hg.leaves.size(); ++i) {
    const HyperLeaf& leaf = hg.leaves[i];

    // 1. Baseline sequential scan leaf plan(s). For base tables with a ready
    //    columnar replica (`enable_columnar_scan == true`), seed BOTH
    //    `ROW_ROCKSDB` (carrying PK ascending `OrderSpec`) and `COLUMNAR_PAX`
    //    (empty `OrderSpec`, projected column width cost) into `dp[SingleBit(i)]`
    //    so DPhyp can keep columnar for unordered HashJoins while retaining
    //    PK-ordered RowStore for MergeJoins and sort elimination.
    const ExtractedLeafGet ext = TryExtractLeafGet(leaf.node.get());
    double winning_seq_cost = leaf.est.cost;

    const bool is_auth_pax = (ext.get != nullptr && ext.get->table != nullptr &&
                              ext.get->table->IsAuthoritativePax());
    if (ext.get != nullptr && ext.get->table != nullptr &&
        (is_auth_pax || (ext.get->table->HasReadyColumnarReplica() &&
                         ctx.config.toggles.enable_columnar_scan))) {
      const LogicalGet& get = *ext.get;
      const TableCatalogEntry& tbl = *get.table;
      const LiveTableStatsView live_stats =
          ctx.catalog ? ctx.catalog.GetLiveTableStats(tbl.table_id)
                      : LiveTableStatsView{};
      const std::shared_ptr<const TableStats>& tbl_stats = live_stats.base;
      const double base_rows =
          (tbl_stats != nullptr)
              ? std::max(1.0,
                         static_cast<double>(live_stats.EffectiveRowCount()))
              : CostModel::kDefaultTableRows;
      const double filter_cpu =
          (ext.filter_pred != nullptr) ? (base_rows * 0.1) : 0.0;
      const double seq_penalty = ctx.config.toggles.enable_seqscan
                                     ? 0.0
                                     : ctx.config.cost.disable_cost;

      auto seed_seq_variant = [&](StorageFormat fmt) -> double {
        PhysicalProperties props =
            DeriveExistingLeafProperties(leaf.node.get(), fmt);
        const uint32_t sat_mask = order_cat.ComputeSatisfiedMask(
            props, /*use_region_ec=*/true, hg, SingleBit(i));
        const bool supports_parallel =
            (fmt == StorageFormat::COLUMNAR_PAX || sat_mask == 0);
        const StorageAccessPath path = CostModel::BuildSeqScanAccessPath(
            tbl, get.projected_col_indices, base_rows, tbl_stats,
            supports_parallel, /*zone_map_skip_ratio=*/0.0, fmt);
        CostEstimate est = CostModel::EstimateAccessPathCost(
            path, ctx.config.cost,
            supports_parallel ? ctx.config.max_parallel_workers : 1u);
        est.rows = leaf.est.rows;
        est.cost += filter_cpu + seq_penalty;

        DpPlanEntry seq_e;
        seq_e.mask = SingleBit(i);
        seq_e.visible_leaves = SingleBit(i);
        seq_e.is_leaf = true;
        seq_e.leaf_id = i;
        seq_e.algo = DpJoinAlgo::LEAF;
        seq_e.est = est;
        seq_e.row_width_bytes = std::max(4.0, leaf.row_width_bytes);
        seq_e.parallel_eligible = supports_parallel && leaf.parallel_eligible;
        seq_e.props = std::move(props);
        seq_e.satisfied_order_mask = sat_mask;
        if (leaf.rf_eligible && est.cost > 0.0) {
          seq_e.rf_traceable_leaves[i] = est.cost;
        }
        InsertParetoPlan(std::move(seq_e));
        return est.cost;
      };

      if (is_auth_pax) {
        winning_seq_cost = seed_seq_variant(StorageFormat::COLUMNAR_PAX);
      } else {
        const double row_cost = seed_seq_variant(StorageFormat::ROW_ROCKSDB);
        const double col_cost = seed_seq_variant(StorageFormat::COLUMNAR_PAX);
        winning_seq_cost = std::min(row_cost, col_cost);
      }
    } else {
      DpPlanEntry base_e;
      base_e.mask = SingleBit(i);
      base_e.visible_leaves = SingleBit(i);
      base_e.is_leaf = true;
      base_e.leaf_id = i;
      base_e.algo = DpJoinAlgo::LEAF;
      base_e.est = leaf.est;
      base_e.row_width_bytes = std::max(4.0, leaf.row_width_bytes);
      base_e.parallel_eligible = leaf.parallel_eligible;
      base_e.props = DeriveExistingLeafProperties(leaf.node.get(),
                                                  StorageFormat::ROW_ROCKSDB);
      base_e.satisfied_order_mask = order_cat.ComputeSatisfiedMask(
          base_e.props, /*use_region_ec=*/true, hg, SingleBit(i));
      if (leaf.rf_eligible && leaf.base_scan_cost > 0.0) {
        base_e.rf_traceable_leaves[i] = leaf.base_scan_cost;
      }
      InsertParetoPlan(std::move(base_e));
    }

    // 2. Order-providing / selective `IndexScan` candidates for `LogicalGet`
    //    (with optional `LogicalFilter`).
    if (!ctx.config.toggles.enable_indexscan) {
      continue;
    }
    if (ext.get == nullptr || ext.get->table == nullptr) {
      continue;
    }
    const LogicalGet& get = *ext.get;
    const TableCatalogEntry& tbl = *get.table;

    std::vector<std::optional<IndexCatalogEntry>> candidate_indexes;
    if (!tbl.has_hidden_rowid && !tbl.pk_col_indices.empty()) {
      candidate_indexes.emplace_back(std::nullopt);  // Primary Key
    }
    for (const IndexCatalogEntry& idx : tbl.indexes) {
      // Strictly enforce MVCC index visibility (`created_commit_ts <=
      // snapshot_read_ts`).
      if (idx.IsPlainBtree() && idx.created_commit_ts <= ctx.snapshot_read_ts) {
        candidate_indexes.emplace_back(idx);
      }
    }

    for (const auto& idx_opt : candidate_indexes) {
      // Include `BACKWARD` whenever either any interesting order requests
      // `DESC` OR the candidate index itself has any `DESC` key column (so a
      // `(k DESC)` index can satisfy `ORDER BY k ASC` via `BACKWARD` scan!).
      bool idx_has_desc_col = false;
      if (idx_opt.has_value()) {
        for (const IndexColumnDef& kc : idx_opt->key_columns) {
          if (kc.is_desc) {
            idx_has_desc_col = true;
            break;
          }
        }
      }
      std::vector<ScanDirection> dirs = {ScanDirection::FORWARD};
      if (order_cat.any_desc_requested || idx_has_desc_col) {
        dirs.push_back(ScanDirection::BACKWARD);
      }

      // For 1-column `UNIQUE` indexes, evaluate both `unique_nulls_first`
      // partition orders (`false`, `true`) matching `PhysicalOptimizer` so
      // `NULLS FIRST` / `NULLS LAST` variants are never missed.
      std::vector<std::optional<bool>> null_variants;
      if (idx_opt.has_value() && idx_opt->is_unique &&
          idx_opt->key_columns.size() == 1) {
        null_variants = {false, true};
      } else {
        null_variants = {std::nullopt};
      }

      for (ScanDirection dir : dirs) {
        for (const std::optional<bool>& unique_nulls_first : null_variants) {
          auto cand_opt = BuildIndexCandidateForOrder(
              get, ext.filter_pred, idx_opt, dir, unique_nulls_first,
              ctx.catalog, ctx.config.cost, sel_cfg);
          if (!cand_opt.has_value()) {
            continue;
          }

          PhysicalProperties cand_props = DeriveIndexScanProperties(
              tbl, cand_opt->spec, get.projected_col_indices, get.bindings);
          if (ext.filter_pred != nullptr) {
            cand_props = PropagateFilterProperties(cand_props, ext.filter_pred);
          }
          const uint32_t sat_mask = order_cat.ComputeSatisfiedMask(
              cand_props, /*use_region_ec=*/true, hg, SingleBit(i));

          // Skip unconstrained full-index scans that provide zero interesting
          // orders (they can never beat `SeqScan` or supply useful ordering).
          if (sat_mask == 0 && cand_opt->spec.IsFullIndexScan()) {
            continue;
          }

          // Zero-allocation leaf index pricing via `StorageAccessPath`
          // (avoiding per-candidate scan node + `LogicalPropertyDeriver`
          // allocations while matching `PhysicalOptimizer`'s
          // `preserve_order = (sat_mask != 0)` cost).
          const LiveTableStatsView live_stats =
              ctx.catalog ? ctx.catalog.GetLiveTableStats(tbl.table_id)
                          : LiveTableStatsView{};
          const std::shared_ptr<const TableStats>& tbl_stats = live_stats.base;
          const double base_rows =
              (tbl_stats != nullptr)
                  ? std::max(1.0, static_cast<double>(
                                      live_stats.EffectiveRowCount()))
                  : CostModel::kDefaultTableRows;
          double scan_rows = 0.0;
          if (cand_opt->residual_predicate == nullptr &&
              ext.filter_pred != nullptr) {
            // When the index consumes 100% of the leaf filter, use the
            // logical leaf cardinality directly so extended stats (MCVs /
            // functional dependencies) and `known_empty` stay consistent
            // across SeqScan and IndexScan DP entries.
            scan_rows = leaf.est.rows;
          } else {
            const double spec_sel = CostModel::EstimateIndexSpecSelectivity(
                tbl, cand_opt->spec, ctx.catalog, sel_cfg);
            scan_rows = base_rows * spec_sel;
          }
          if (cand_opt->spec.AllPointLookups()) {
            scan_rows = std::min(
                scan_rows, static_cast<double>(cand_opt->spec.ranges.size()));
          }
          const StorageAccessPath path = CostModel::BuildIndexScanAccessPath(
              tbl, cand_opt->spec, scan_rows, tbl_stats,
              /*preserve_order=*/(sat_mask != 0));
          CostEstimate cand_est = CostModel::EstimateAccessPathCost(
              path, ctx.config.cost, ctx.config.max_parallel_workers);
          if (cand_opt->residual_predicate != nullptr) {
            cand_est.rows = leaf.est.rows;
            cand_est.cost += scan_rows * 0.1;
          } else if (ext.filter_pred != nullptr) {
            cand_est.rows = leaf.est.rows;
          }

          // Only seed ordered index candidates that either satisfy an
          // interesting order or strictly beat the winning sequential scan
          // cost (`min(ROW_ROCKSDB, COLUMNAR_PAX)`).
          if (sat_mask == 0 && cand_est.cost >= winning_seq_cost) {
            continue;
          }

          DpPlanEntry idx_e;
          idx_e.mask = SingleBit(i);
          idx_e.visible_leaves = SingleBit(i);
          idx_e.is_leaf = true;
          idx_e.leaf_id = i;
          idx_e.algo = DpJoinAlgo::LEAF;
          idx_e.est = cand_est;
          idx_e.row_width_bytes = leaf.row_width_bytes;
          // Match `PhysicalIndexScan::SupportsParallel()` when
          // `!preserve_order` (`sat_mask == 0`).
          idx_e.parallel_eligible =
              (sat_mask == 0 && path.supports_parallel &&
               ctx.config.max_parallel_workers > 1 &&
               cand_est.rows >=
                   static_cast<double>(ctx.config.cost.min_parallel_rows));
          idx_e.props = std::move(cand_props);
          idx_e.satisfied_order_mask = sat_mask;
          if (leaf.rf_eligible && cand_est.cost > 0.0) {
            idx_e.rf_traceable_leaves[i] = cand_est.cost;
          }
          InsertParetoPlan(std::move(idx_e));
        }
      }
    }
  }
}

// Evaluates ALL enabled join algorithms (`HashJoin`, `MergeJoin`, `INLJ`,
// `NestedLoopJoin`) for one directed split `(s1, s2)` under `split` across
// the Pareto frontiers `dp[s1]` x `dp[s2]`, inserting non-dominated results
// into `dp[s1 | s2]`.
void HypergraphDpSolver::ApplySplitOrientation(NodeSet s1, NodeSet s2,
                                               const ApplicableSplit& split) {
  const auto it1 = dp.find(s1);
  const auto it2 = dp.find(s2);
  if (it1 == dp.end() || it2 == dp.end() || it1->second.empty() ||
      it2->second.empty()) {
    return;
  }

  // Copy indices because `InsertParetoPlan` may append to `pool` (never
  // mutating `dp[s1]` or `dp[s2]` since `s1 | s2` is strictly larger).
  const std::vector<size_t> left_bucket = it1->second;
  const std::vector<size_t> right_bucket = it2->second;
  const size_t l_best_idx = left_bucket[0];
  const size_t r_best_idx = right_bucket[0];

  const NodeSet left_vis = pool[l_best_idx].visible_leaves;
  const NodeSet right_vis = pool[r_best_idx].visible_leaves;
  const NodeSet out_vis =
      (split.join_type == JoinType::SEMI || split.join_type == JoinType::ANTI)
          ? left_vis
          : (left_vis | right_vis);
  const double out_width =
      (split.join_type == JoinType::SEMI || split.join_type == JoinType::ANTI)
          ? pool[l_best_idx].row_width_bytes
          : std::max(CostModel::kTupleHeaderOverheadBytes,
                     pool[l_best_idx].row_width_bytes +
                         pool[r_best_idx].row_width_bytes -
                         CostModel::kTupleHeaderOverheadBytes);

  // Precompute predicates, stats, cardinality, and merge keys ONCE per split.
  bool any_equi = false;
  bool any_null_safe_equi = false;
  auto cond_exprs = hg.CollectSplitPredicates(
      split, s1, s2, left_vis, right_vis, &any_equi, &any_null_safe_equi);
  std::vector<std::unique_ptr<BoundExpr>> merge_left_keys;
  std::vector<std::unique_ptr<BoundExpr>> merge_right_keys;
  if (any_equi && !any_null_safe_equi && ctx.config.toggles.enable_mergejoin &&
      split.join_type != JoinType::CROSS) {
    ExtractMergeJoinKeys(cond_exprs, hg, left_vis, right_vis, &merge_left_keys,
                         &merge_right_keys);
  }

  // Retain cloned conjuncts for Runtime Filter analysis before combining
  // `cond_exprs` into `combined_cond`.
  std::vector<std::unique_ptr<BoundExpr>> rf_cond_exprs;
  if (any_equi && ctx.config.toggles.enable_runtime_filter &&
      split.join_type != JoinType::CROSS && split.join_type != JoinType::FULL) {
    rf_cond_exprs = CloneExprList(cond_exprs);
  }

  const LogicalColumnStatMap combined_stats =
      CollectVisibleStats(hg, left_vis | right_vis);
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(ctx);
  std::optional<PricingSpatialJoinSpec> spatial_spec;
  if (!any_equi && ctx.config.toggles.enable_spatial_join &&
      split.join_type != JoinType::CROSS) {
    spatial_spec = TryExtractPricingSpatialJoinSpec(split.join_type, cond_exprs,
                                                    hg, left_vis, right_vis,
                                                    combined_stats, sel_cfg);
  }

  auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));
  const bool unsafe_cond =
      CostModel::ExprHasUnsafeParallel(combined_cond.get());

  const CostEstimate card_probe = CostModel::EstimateLogicalJoinStep(
      split.join_type, pool[l_best_idx].est, pool[r_best_idx].est,
      combined_cond.get(), combined_stats, /*is_hash_join=*/true,
      ctx.config.cost, sel_cfg);
  const double out_rows = card_probe.rows;

  auto make_base_entry = [&](size_t li, size_t ri,
                             DpJoinAlgo algo) -> DpPlanEntry {
    DpPlanEntry e;
    e.mask = s1 | s2;
    e.visible_leaves = out_vis;
    e.is_leaf = false;
    e.left_idx = static_cast<int>(li);
    e.right_idx = static_cast<int>(ri);
    e.algo = algo;
    e.join_type = split.join_type;
    e.originally_right_join = split.originally_right_join;
    e.split = split;
    e.row_width_bytes = out_width;
    return e;
  };

  // -------------------------------------------------------------------------
  // 1. HashJoin (+ Expected Runtime Filter Pruning Benefit)
  // -------------------------------------------------------------------------
  if (any_equi && split.join_type != JoinType::CROSS) {
    const DpPlanEntry& l_best = pool[l_best_idx];
    const DpPlanEntry& r_best = pool[r_best_idx];

    JoinCostContext join_ctx;
    join_ctx.catalog = ctx.catalog;
    join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
    join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
    join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
    join_ctx.left_width_bytes = l_best.row_width_bytes;
    join_ctx.right_width_bytes = r_best.row_width_bytes;
    join_ctx.left_parallel_eligible = !unsafe_cond && l_best.parallel_eligible;
    join_ctx.right_parallel_eligible = !unsafe_cond && r_best.parallel_eligible;

    // Test eligible build orientations so RF pruning benefit can guide
    // Build/Probe selection (e.g. picking a selective dimension as Build to
    // Bloom-prune a large fact scan on Probe).
    std::vector<std::optional<bool>> orient_candidates;
    if (split.join_type == JoinType::SEMI ||
        split.join_type == JoinType::ANTI ||
        split.join_type == JoinType::INNER ||
        split.join_type == JoinType::LEFT) {
      orient_candidates.emplace_back(false);
      orient_candidates.emplace_back(true);
    } else {
      orient_candidates.emplace_back(std::nullopt);
    }

    CostEstimate best_hj_est{};
    best_hj_est.cost = std::numeric_limits<double>::infinity();
    bool best_left_is_build = true;
    bool best_spilled = false;
    RfBenefitResult best_rf{};

    for (const std::optional<bool>& forced_build : orient_candidates) {
      bool left_is_build = true;
      bool spilled = false;
      CostEstimate hj_est = CostModel::EstimateHashJoinStepCost(
          split.join_type, l_best.est, r_best.est, out_rows, ctx.config.cost,
          &join_ctx, forced_build, &left_is_build, &spilled);

      const DpPlanEntry& build_e = left_is_build ? l_best : r_best;
      const DpPlanEntry& probe_e = left_is_build ? r_best : l_best;
      RfBenefitResult rf = EstimateRuntimeFilterBenefit(
          split.join_type, left_is_build, spilled, build_e, probe_e,
          rf_cond_exprs, hg, combined_stats, ctx);

      double applied_savings = 0.0;
      if (rf.active && rf.savings > 0.0) {
        const double min_cost = build_e.est.cost + 0.01;
        const double max_deductible = std::max(0.0, hj_est.cost - min_cost);
        applied_savings = std::min(rf.savings, max_deductible);
        hj_est.cost -= applied_savings;
        hj_est.startup_cost = std::min(hj_est.startup_cost, hj_est.cost);
        rf.savings = applied_savings;
      }

      if (!ctx.config.toggles.enable_hashjoin) {
        hj_est.cost += ctx.config.cost.disable_cost;
        hj_est.startup_cost += ctx.config.cost.disable_cost;
      }

      if (hj_est.cost < best_hj_est.cost) {
        best_hj_est = hj_est;
        best_left_is_build = left_is_build;
        best_spilled = spilled;
        best_rf = rf;
      }
    }

    DpPlanEntry hj =
        make_base_entry(l_best_idx, r_best_idx, DpJoinAlgo::HASH_JOIN);
    hj.est = best_hj_est;
    if (IsInnerOrCrossJoin(split.join_type)) {
      hj.flip_children = !best_left_is_build;
    }
    const bool is_flipped_semi_anti = ((split.join_type == JoinType::SEMI ||
                                        split.join_type == JoinType::ANTI) &&
                                       best_left_is_build);
    const bool probe_par = best_left_is_build ? r_best.parallel_eligible
                                              : l_best.parallel_eligible;
    hj.parallel_eligible =
        !unsafe_cond && !best_spilled && !is_flipped_semi_anti && probe_par;

    // Propagate `rf_traceable_leaves` strictly matching
    // `TraceProbeColumnToScans` (`runtime_filter_pushdown.cpp`):
    //   - `INNER`: both sides propagate
    //   - `LEFT` / `SEMI` / `ANTI`: ONLY preserved left side propagates
    //   - `FULL`: cleared (empty)
    if (split.join_type == JoinType::INNER) {
      hj.rf_traceable_leaves = l_best.rf_traceable_leaves;
      for (const auto& [lid, cost] : r_best.rf_traceable_leaves) {
        hj.rf_traceable_leaves[lid] = cost;
      }
    } else if (split.join_type == JoinType::LEFT ||
               split.join_type == JoinType::SEMI ||
               split.join_type == JoinType::ANTI) {
      hj.rf_traceable_leaves = l_best.rf_traceable_leaves;
    }
    // Discount the targeted leaf's remaining scan cost proportionally so
    // stacked runtime filters on the same base table model diminishing
    // returns rather than double-counting 100% scan savings.
    if (best_rf.active) {
      if (auto it = hj.rf_traceable_leaves.find(best_rf.target_leaf);
          it != hj.rf_traceable_leaves.end()) {
        it->second *= best_rf.rf_sel;
      }
    }

    // HashJoin destroys input ordering (`satisfied_order_mask = 0`).
    InsertParetoPlan(std::move(hj));
  }

  // -------------------------------------------------------------------------
  // 2. NestedLoopJoin (explicit non-hash pricing — NEVER
  //    `EstimateLogicalJoinBaseline` which returns HashJoin on equi-joins!)
  // -------------------------------------------------------------------------
  {
    const DpPlanEntry& l_best = pool[l_best_idx];
    const DpPlanEntry& r_best = pool[r_best_idx];
    CostEstimate nlj_est = CostModel::EstimateLogicalJoinStep(
        split.join_type, l_best.est, r_best.est, combined_cond.get(),
        combined_stats, /*is_hash_join=*/false, ctx.config.cost,
        SelectivityConfigFrom(ctx));
    if (!ctx.config.toggles.enable_nestloop) {
      nlj_est.cost += ctx.config.cost.disable_cost;
      nlj_est.startup_cost += ctx.config.cost.disable_cost;
    }
    DpPlanEntry nlj =
        make_base_entry(l_best_idx, r_best_idx, DpJoinAlgo::NESTED_LOOP);
    nlj.est = nlj_est;
    nlj.parallel_eligible = false;
    InsertParetoPlan(std::move(nlj));

    // When `enable_spatial_join` is on and a pure non-equi split carries an
    // extractable spatial predicate, price `EstimateSpatialJoinCost` across
    // legal Build/Probe orientations alongside `NLJ` and keep the minimum cost.
    if (spatial_spec.has_value()) {
      const bool default_first_left = (l_best.est.rows <= r_best.est.rows);
      CostEstimate best_sj_est{};
      best_sj_est.cost = std::numeric_limits<double>::infinity();
      bool best_sj_build_left = false;
      bool best_sj_spilled = false;
      bool best_sj_build_outer = false;
      bool best_sj_probe_par = false;

      for (bool cand_build_left : {default_first_left, !default_first_left}) {
        if (cand_build_left && !spatial_spec->allow_left_build) {
          continue;
        }
        if (!cand_build_left && !spatial_spec->allow_right_build) {
          continue;
        }
        const CostEstimate& b_est = cand_build_left ? l_best.est : r_best.est;
        const CostEstimate& p_est = cand_build_left ? r_best.est : l_best.est;
        const double b_w =
            cand_build_left ? l_best.row_width_bytes : r_best.row_width_bytes;
        const double p_w =
            cand_build_left ? r_best.row_width_bytes : l_best.row_width_bytes;
        const bool build_outer =
            (split.join_type == JoinType::FULL) ||
            (split.join_type == JoinType::LEFT && cand_build_left) ||
            (split.join_type == JoinType::RIGHT && !cand_build_left);
        const bool probe_par_cand =
            !unsafe_cond && (cand_build_left ? r_best.parallel_eligible
                                             : l_best.parallel_eligible);
        const SpatialPredKind pred_kind =
            spatial_spec->arg0_is_left
                ? (cand_build_left ? spatial_spec->fwd_kind
                                   : spatial_spec->rev_kind)
                : (cand_build_left ? spatial_spec->rev_kind
                                   : spatial_spec->fwd_kind);
        bool cand_spilled = false;
        const CostEstimate cand_est = CostModel::EstimateSpatialJoinCost(
            build_outer, pred_kind, b_est, p_est, out_rows, ctx.config.cost,
            b_w, p_w, ctx.config.work_mem_bytes,
            ctx.config.max_parallel_workers, probe_par_cand, &cand_spilled);
        if (cand_est.cost < best_sj_est.cost) {
          best_sj_est = cand_est;
          best_sj_build_left = cand_build_left;
          best_sj_spilled = cand_spilled;
          best_sj_build_outer = build_outer;
          best_sj_probe_par = probe_par_cand;
        }
      }

      if (best_sj_est.cost < nlj_est.cost) {
        DpPlanEntry sj =
            make_base_entry(l_best_idx, r_best_idx, DpJoinAlgo::NESTED_LOOP);
        sj.est = best_sj_est;
        if (IsInnerOrCrossJoin(split.join_type)) {
          sj.flip_children = !best_sj_build_left;
        }
        sj.parallel_eligible = !unsafe_cond && !best_sj_spilled &&
                               !best_sj_build_outer && best_sj_probe_par;
        InsertParetoPlan(std::move(sj));
      }
    }
  }

  // -------------------------------------------------------------------------
  // 3. MergeJoin across Pareto entries (`dp[s1] x dp[s2]`)
  // -------------------------------------------------------------------------
  if (ctx.config.toggles.enable_mergejoin && !merge_left_keys.empty() &&
      !any_null_safe_equi && !unsafe_cond &&
      split.join_type != JoinType::CROSS) {
    const size_t nk = merge_left_keys.size();
    std::vector<std::vector<size_t>> key_perms;
    std::vector<size_t> id_perm(nk);
    for (size_t i = 0; i < nk; ++i) {
      id_perm[i] = i;
    }
    key_perms.push_back(id_perm);
    if (nk == 2) {
      key_perms.push_back({1, 0});
    } else if (nk >= 3 && order_cat.has_parent_required &&
               !order_cat.orders.empty()) {
      // Align `nk >= 3` merge keys to parent `required_order` prefix when
      // direct column bindings match.
      std::vector<size_t> aligned;
      std::vector<bool> used(nk, false);
      for (const OrderKey& req_k : order_cat.orders[0].keys) {
        for (size_t i = 0; i < nk; ++i) {
          if (used[i]) {
            continue;
          }
          const auto* l_ref =
              AsOrderPreservingKeyColRef(merge_left_keys[i].get());
          const auto* r_ref =
              AsOrderPreservingKeyColRef(merge_right_keys[i].get());
          const bool match_l =
              l_ref != nullptr && (l_ref->binding == req_k.binding ||
                                   order_cat.pure_inner_ec.AreEquivalent(
                                       l_ref->binding, req_k.binding));
          const bool match_r =
              r_ref != nullptr && (r_ref->binding == req_k.binding ||
                                   order_cat.pure_inner_ec.AreEquivalent(
                                       r_ref->binding, req_k.binding));
          if (match_l || match_r) {
            used[i] = true;
            aligned.push_back(i);
            break;
          }
        }
      }
      for (size_t i = 0; i < nk; ++i) {
        if (!used[i]) {
          aligned.push_back(i);
        }
      }
      if (aligned != id_perm) {
        key_perms.push_back(std::move(aligned));
      }
    }

    std::vector<bool> dirs = {false};
    if (order_cat.any_desc_requested) {
      dirs.push_back(true);
    }

    for (const auto& perm : key_perms) {
      std::vector<std::unique_ptr<BoundExpr>> perm_l;
      std::vector<std::unique_ptr<BoundExpr>> perm_r;
      perm_l.reserve(nk);
      perm_r.reserve(nk);
      for (size_t idx : perm) {
        perm_l.push_back(merge_left_keys[idx]->Clone());
        perm_r.push_back(merge_right_keys[idx]->Clone());
      }

      for (bool is_desc : dirs) {
        const OrderSpec l_req =
            BuildOrderSpecFromKeyExprs(merge_left_keys, perm, is_desc);
        const OrderSpec r_req =
            BuildOrderSpecFromKeyExprs(merge_right_keys, perm, is_desc);
        const bool can_check_order = !l_req.Empty() && !r_req.Empty();

        std::vector<MergeKeyOrder> mj_orders(
            nk, MergeKeyOrder{is_desc, /*nulls_first=*/is_desc});

        for (size_t li : left_bucket) {
          const DpPlanEntry& lp = pool[li];
          const bool l_sorted =
              can_check_order && OrderSatisfies(lp.props, l_req);
          // If `li != l_best_idx` and `lp` does NOT avoid sorting on the
          // left side, it is strictly dominated by `(l_best_idx, *)`!
          if (li != l_best_idx && !l_sorted) {
            continue;
          }
          const CostEstimate l_in =
              l_sorted
                  ? lp.est
                  : CostModel::EstimateSortCost(
                        lp.est, ctx.config.cost, lp.row_width_bytes,
                        ctx.config.work_mem_bytes,
                        ctx.config.max_parallel_workers, lp.parallel_eligible);

          for (size_t ri : right_bucket) {
            const DpPlanEntry& rp = pool[ri];
            const bool r_sorted =
                can_check_order && OrderSatisfies(rp.props, r_req);
            if (ri != r_best_idx && !r_sorted) {
              continue;
            }
            const CostEstimate r_in =
                r_sorted ? rp.est
                         : CostModel::EstimateSortCost(
                               rp.est, ctx.config.cost, rp.row_width_bytes,
                               ctx.config.work_mem_bytes,
                               ctx.config.max_parallel_workers,
                               rp.parallel_eligible);

            const CostEstimate mj_est = CostModel::EstimateMergeJoinCost(
                l_in, r_in, out_rows, ctx.config.cost);

            PhysicalProperties mj_props = PropagateMergeJoinProperties(
                split.join_type, lp.props, rp.props, perm_l, perm_r, mj_orders);
            const uint32_t sat_mask = order_cat.ComputeSatisfiedMask(
                mj_props, /*use_region_ec=*/true, hg, s1 | s2);

            DpPlanEntry mj = make_base_entry(li, ri, DpJoinAlgo::MERGE_JOIN);
            mj.est = mj_est;
            mj.parallel_eligible = false;
            mj.props = std::move(mj_props);
            mj.satisfied_order_mask = sat_mask;
            InsertParetoPlan(std::move(mj));
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. INLJ across Pareto outer entries (preserving outer `PhysicalProperties`
  //    via `PropagateInljProperties`!)
  // -------------------------------------------------------------------------
  const bool inlj_allowed =
      ctx.config.toggles.enable_inlj && ctx.config.toggles.enable_nestloop &&
      ctx.config.toggles.enable_indexscan &&
      (split.join_type == JoinType::INNER ||
       split.join_type == JoinType::LEFT || split.join_type == JoinType::SEMI ||
       split.join_type == JoinType::ANTI);
  if (inlj_allowed) {
    if (pool[r_best_idx].is_leaf &&
        hg.leaves[pool[r_best_idx].leaf_id].node != nullptr) {
      const auto outer_bindings = CollectVisibleBindings(hg, left_vis);
      const LogicalPlanNode& inner_leaf =
          *hg.leaves[pool[r_best_idx].leaf_id].node;
      for (size_t li : left_bucket) {
        const DpPlanEntry& lp = pool[li];
        if (auto inlj_cost = optimizer_detail::EstimateBestInljJoinCost(
                split.join_type, lp.est, outer_bindings, inner_leaf,
                combined_cond.get(), out_rows, ctx);
            inlj_cost.has_value()) {
          PhysicalProperties inlj_props =
              PropagateInljProperties(lp.props, split.join_type);
          // Pass `use_region_ec=false` (and `s1 | s2` mask) so INLJ never
          // falsely claims cross-side EC order it does not expose in
          // `PhysicalOptimizer` (preventing INLJ from pruning zero-sort
          // `MergeJoin` on `ORDER BY inner_col`).
          const uint32_t sat_mask = order_cat.ComputeSatisfiedMask(
              inlj_props, /*use_region_ec=*/false, hg, s1 | s2);

          DpPlanEntry inlj = make_base_entry(li, r_best_idx, DpJoinAlgo::INLJ);
          inlj.est = CostEstimate{out_rows, *inlj_cost, lp.est.startup_cost};
          inlj.flip_children = false;
          inlj.parallel_eligible = false;
          inlj.props = std::move(inlj_props);
          inlj.satisfied_order_mask = sat_mask;
          InsertParetoPlan(std::move(inlj));
        }
      }
    }

    if (split.join_type == JoinType::INNER && pool[l_best_idx].is_leaf &&
        hg.leaves[pool[l_best_idx].leaf_id].node != nullptr) {
      const auto outer_bindings = CollectVisibleBindings(hg, right_vis);
      const LogicalPlanNode& inner_leaf =
          *hg.leaves[pool[l_best_idx].leaf_id].node;
      for (size_t ri : right_bucket) {
        const DpPlanEntry& rp = pool[ri];
        if (auto inlj_cost = optimizer_detail::EstimateBestInljJoinCost(
                JoinType::INNER, rp.est, outer_bindings, inner_leaf,
                combined_cond.get(), out_rows, ctx);
            inlj_cost.has_value()) {
          PhysicalProperties inlj_props =
              PropagateInljProperties(rp.props, JoinType::INNER);
          const uint32_t sat_mask = order_cat.ComputeSatisfiedMask(
              inlj_props, /*use_region_ec=*/false, hg, s1 | s2);

          DpPlanEntry inlj = make_base_entry(l_best_idx, ri, DpJoinAlgo::INLJ);
          inlj.est = CostEstimate{out_rows, *inlj_cost, rp.est.startup_cost};
          inlj.flip_children = true;
          inlj.parallel_eligible = false;
          inlj.props = std::move(inlj_props);
          inlj.satisfied_order_mask = sat_mask;
          InsertParetoPlan(std::move(inlj));
        }
      }
    }
  }
}

// Tests `(s1, s2)` (and `(s2, s1)` when `(s1, s2)` is not a valid symmetric
// split) against CD-C conflict rules and populates `dp[s1 | s2]`.
void HypergraphDpSolver::TryJoinSubsets(NodeSet s1, NodeSet s2) {
  const ApplicableSplit fwd = hg.FindApplicableEdges(s1, s2);
  if (fwd.valid) {
    ApplySplitOrientation(s1, s2, fwd);
    if (IsSymmetricJoin(fwd.join_type)) {
      return;
    }
  }
  const ApplicableSplit rev = hg.FindApplicableEdges(s2, s1);
  if (rev.valid) {
    ApplySplitOrientation(s2, s1, rev);
  }
}

}  // namespace rocksql::join_order_detail

namespace rocksql::cost_detail {

CostEstimate EstimatePartitionAppendCost(
    const PhysicalPartitionAppendNode& pa,
    const LogicalProperties* logical_props,
    uint32_t max_parallel_workers) noexcept {
  double total_rows = 0.0;
  double total_cost = 0.0;
  double first_startup = 0.0;
  bool saw_child = false;
  for (const auto& ch : pa.children) {
    if (ch == nullptr) {
      continue;
    }
    if (!saw_child) {
      first_startup = ch->estimated_startup_cost;
      saw_child = true;
    }
    total_rows += ch->estimated_rows;
    total_cost += ch->estimated_cost;
  }

  // Discount generic cached `WHERE part_key = $1` plans whose equality dynamic
  // prune clauses cover all partition keys (~1 active partition at runtime).
  if (!pa.dynamic_prune_clauses.empty() && pa.parent_table != nullptr &&
      pa.parent_table->partition_spec.has_value() && pa.children.size() > 1) {
    const size_t arity = pa.parent_table->partition_spec->key_col_ids.size();
    size_t mask = 0;
    for (const DynamicPruneClause& c : pa.dynamic_prune_clauses) {
      if (!c.is_null_test && !c.is_in_list && c.op == BinaryOp::EQ &&
          c.part_key_ordinal < 64u) {
        mask |= (size_t{1} << c.part_key_ordinal);
      }
    }
    if (arity > 0 && arity < 64u &&
        (mask & ((size_t{1} << arity) - 1u)) == ((size_t{1} << arity) - 1u)) {
      const double inv_k = 1.0 / static_cast<double>(pa.children.size());
      total_rows = std::max(1.0, total_rows * inv_k);
      total_cost = std::max(first_startup, total_cost * inv_k);
    }
  }

  if (pa.row_limit_hint > 0 &&
      total_rows > static_cast<double>(pa.row_limit_hint)) {
    const double frac =
        static_cast<double>(pa.row_limit_hint) / std::max(1.0, total_rows);
    total_rows = static_cast<double>(pa.row_limit_hint);
    total_cost =
        first_startup + std::max(0.0, total_cost - first_startup) * frac;
  }

  if (!pa.preserve_order && pa.children.size() > 1 &&
      max_parallel_workers > 1) {
    const double dop = static_cast<double>(
        std::min<size_t>(max_parallel_workers, pa.children.size()));
    total_cost = first_startup + std::max(0.0, total_cost - first_startup) /
                                     (1.0 + 0.65 * (dop - 1.0));
  }

  const double out_rows =
      (logical_props != nullptr) ? logical_props->estimated_rows : total_rows;
  return CostEstimate{out_rows, total_cost + total_rows * 0.02, first_startup};
}

}  // namespace rocksql::cost_detail
