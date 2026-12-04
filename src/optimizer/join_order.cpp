// =============================================================================
// optimizer/join_order.cpp — DPhyp Hypergraph Join Ordering & GOO+Linearized DP
// =============================================================================
//
// Optimizes maximal join hypergraph regions spanning `INNER`, `CROSS`, `LEFT`,
// `RIGHT` (internally normalized to flipped `LEFT` with lossless `RIGHT`
// reconstruction), `FULL`, `SEMI`, and `ANTI` joins using Moerkotte–Neumann
// CD-C conflict rules (`src/optimizer/join_hypergraph.{hpp,cpp}`):
//
//   - Partition leaves into connected components using ALL hyperedges
//     (including `CROSS` and degenerate edges so `(A CROSS C) FULL B` stays one
//     connected component). Truly disconnected components are combined in
//     ascending estimated cardinality order via `CROSS JOIN`.
//   - For each component with `n <= kMaxDphypNodes (20)`: runs exact DPhyp
//     over sparse `std::unordered_map<NodeSet, std::vector<size_t>>` DP tables
//     (`EmitCsg`, `EmitCsgCmp`, `EnumerateCsgRec`, `EnumerateCmpRec`), recursing
//     on `S | D` even when intermediate subsets are conflict-blocked and
//     gating only `EmitCsg`/`EmitCsgCmp` on non-empty DP states.
//   - For `n > kMaxDphypNodes` or when `csg_cmp_count` exceeds
//     `ctx.config.max_dphyp_csg_cmp_pairs` (default 10,000): cleanly clears
//     non-leaf DP entries, records `ctx.stats->join_dp_used_fallback = true`,
//     and runs GOO (Greedy Operator Ordering) + Linearized DP (`O(n^3)`) over
//     contiguous leaf intervals (falling back to AST leaf order if GOO encounters
//     a conflict deadlock, guaranteeing a conflict-legal plan).
//   - Stable `ColumnBinding` Identity: because every logical expression refers
//     to columns by `(table_index, column_index)` rather than tuple position,
//     reordering leaves requires ZERO coordinate encoding, ZERO edge decoding,
//     and ZERO parent `Filter` / `Projection` / `Aggregate` / `Sort` /
//     `LockRows` remapping.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "optimizer/cost_model.hpp"
#include "optimizer/join_hypergraph.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/selectivity_estimator.hpp"

namespace rocksql {
namespace {

using optimizer_detail::ApplicableSplit;
using optimizer_detail::HyperLeaf;
using optimizer_detail::IsHypergraphJoinType;
using optimizer_detail::IsSubset;
using optimizer_detail::JoinHypergraph;
using optimizer_detail::LowerBitsInclusive;
using optimizer_detail::MinBitIndex;
using optimizer_detail::NodeSet;
using optimizer_detail::PopCount;
using optimizer_detail::SingleBit;

constexpr size_t kMaxDphypNodes = 20;

inline bool IsInnerOrCrossJoin(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS;
}

inline bool IsSymmetricJoin(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS || jt == JoinType::FULL;
}

// Forward declaration for mutual recursion across optimization barriers.
std::unique_ptr<LogicalPlanNode> OptimizeNode(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx);

// =============================================================================
// DP State Representation (Pool-Indexed Sparse Frontier)
// =============================================================================

struct DpPlanEntry {
  NodeSet mask = 0;
  // Leaves whose columns survive in the output schema of this subplan (`SEMI`
  // and `ANTI` drop the RHS leaves so downstream cardinality, row width, and
  // `LogicalColumnStatMap` never see discarded columns).
  NodeSet visible_leaves = 0;

  bool is_leaf = true;
  size_t leaf_id = 0;

  int left_idx = -1;
  int right_idx = -1;
  JoinType join_type = JoinType::INNER;
  bool originally_right_join = false;
  // True for symmetric `INNER`/`CROSS` joins when width-aware HashJoin build
  // selection or INLJ prefers placing `right_idx` on `children[0]`.
  bool flip_children = false;
  ApplicableSplit split;

  CostEstimate est;
  double row_width_bytes = 64.0;
  bool parallel_eligible = false;
};

struct EvaluatedSplit {
  CostEstimate est;
  bool flip_children = false;
  bool parallel_eligible = false;
};

// Collects `LogicalColumnStatMap` strictly over `visible_leaves`.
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

std::unordered_set<ColumnBinding> CollectVisibleBindings(
    const JoinHypergraph& hg, NodeSet visible_leaves) {
  std::unordered_set<ColumnBinding> out;
  NodeSet m = visible_leaves;
  while (m != 0) {
    const size_t lid = MinBitIndex(m);
    const auto& leaf_bindings = hg.leaves[lid].bindings;
    out.insert(leaf_bindings.begin(), leaf_bindings.end());
    m &= (m - 1);
  }
  return out;
}

// Evaluates the lowest-cost join plan (HashJoin / MergeJoin / NLJ / INLJ) for
// joining `left` and `right` across `split`.
EvaluatedSplit EvaluateHyperJoinSplit(const JoinHypergraph& hg,
                                      const DpPlanEntry& left,
                                      const DpPlanEntry& right,
                                      const ApplicableSplit& split,
                                      const OptimizerContext& ctx) {
  EvaluatedSplit out;

  bool any_equi = false;
  bool any_null_safe_equi = false;
  auto cond_exprs = hg.CollectSplitPredicates(
      split, left.mask, right.mask, left.visible_leaves, right.visible_leaves,
      &any_equi, &any_null_safe_equi);
  auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));

  const LogicalColumnStatMap combined_stats =
      CollectVisibleStats(hg, left.visible_leaves | right.visible_leaves);

  JoinCostContext join_ctx;
  join_ctx.catalog = ctx.catalog;
  join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
  join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
  join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
  join_ctx.left_width_bytes = left.row_width_bytes;
  join_ctx.right_width_bytes = right.row_width_bytes;
  join_ctx.left_parallel_eligible = left.parallel_eligible;
  join_ctx.right_parallel_eligible = right.parallel_eligible;

  const bool unsafe_cond =
      CostModel::ExprHasUnsafeParallel(combined_cond.get());
  if (unsafe_cond) {
    join_ctx.left_parallel_eligible = false;
    join_ctx.right_parallel_eligible = false;
  }

  out.est = CostModel::EstimateLogicalJoinBaseline(
      split.join_type, left.est, right.est, combined_cond.get(), combined_stats,
      any_equi, ctx.config, any_null_safe_equi, &join_ctx);

  // Align logical child orientation (for symmetric `INNER` joins) and
  // downstream probe-pipeline parallelism with width-/spill-aware HashJoin
  // build selection.
  if (any_equi && ctx.config.toggles.enable_hashjoin &&
      split.join_type != JoinType::CROSS) {
    bool left_is_build = true;
    bool spilled = false;
    std::optional<bool> forced_build;
    if (split.join_type == JoinType::SEMI ||
        split.join_type == JoinType::ANTI) {
      forced_build = false;  // Right side is always Build for SEMI/ANTI.
    }
    (void)CostModel::EstimateHashJoinStepCost(
        split.join_type, left.est, right.est, out.est.rows, ctx.config.cost,
        &join_ctx, forced_build, &left_is_build, &spilled);
    if (IsInnerOrCrossJoin(split.join_type)) {
      out.flip_children = !left_is_build;
    }
    const bool probe_par =
        left_is_build ? right.parallel_eligible : left.parallel_eligible;
    out.parallel_eligible = !unsafe_cond && !spilled && probe_par;
  }

  const bool inlj_allowed =
      ctx.config.toggles.enable_inlj && ctx.config.toggles.enable_nestloop &&
      ctx.config.toggles.enable_indexscan &&
      (split.join_type == JoinType::INNER ||
       split.join_type == JoinType::LEFT ||
       split.join_type == JoinType::SEMI ||
       split.join_type == JoinType::ANTI);
  if (!inlj_allowed) {
    return out;
  }

  // Evaluate INLJ when the inner side is a single base-table leaf (and for
  // symmetric `INNER` joins, also when the left side is a single leaf).
  if (right.is_leaf && hg.leaves[right.leaf_id].node != nullptr) {
    const auto outer_bindings =
        CollectVisibleBindings(hg, left.visible_leaves);
    if (auto inlj_cost = optimizer_detail::EstimateBestInljJoinCost(
            split.join_type, left.est, outer_bindings,
            *hg.leaves[right.leaf_id].node, combined_cond.get(), out.est.rows,
            ctx);
        inlj_cost.has_value() && *inlj_cost < out.est.cost) {
      out.est.cost = *inlj_cost;
      out.flip_children = false;
      out.parallel_eligible = false;
    }
  }

  if (split.join_type == JoinType::INNER && left.is_leaf &&
      hg.leaves[left.leaf_id].node != nullptr) {
    const auto outer_bindings =
        CollectVisibleBindings(hg, right.visible_leaves);
    if (auto inlj_cost = optimizer_detail::EstimateBestInljJoinCost(
            JoinType::INNER, right.est, outer_bindings,
            *hg.leaves[left.leaf_id].node, combined_cond.get(), out.est.rows,
            ctx);
        inlj_cost.has_value() && *inlj_cost < out.est.cost) {
      out.est.cost = *inlj_cost;
      out.flip_children = true;
      out.parallel_eligible = false;
    }
  }

  return out;
}

// =============================================================================
// Component Solver: Exact DPhyp + GOO & Linearized DP (`O(n^3)`) Fallback
// =============================================================================

struct HypergraphDpSolver {
  const JoinHypergraph& hg;
  const OptimizerContext& ctx;

  std::vector<DpPlanEntry> pool;
  std::unordered_map<NodeSet, std::vector<size_t>> dp;

  uint32_t csg_cmp_count = 0;
  uint64_t subset_visit_count = 0;
  uint64_t max_subset_visits = 0;
  bool budget_exceeded = false;
  bool used_fallback = false;

  void SeedLeaves() {
    pool.reserve(hg.leaves.size() * 4);
    for (size_t i = 0; i < hg.leaves.size(); ++i) {
      DpPlanEntry leaf_e;
      leaf_e.mask = SingleBit(i);
      leaf_e.visible_leaves = SingleBit(i);
      leaf_e.is_leaf = true;
      leaf_e.leaf_id = i;
      leaf_e.est = hg.leaves[i].est;
      leaf_e.row_width_bytes = hg.leaves[i].row_width_bytes;
      leaf_e.parallel_eligible = hg.leaves[i].parallel_eligible;
      const size_t idx = pool.size();
      pool.push_back(std::move(leaf_e));
      dp[SingleBit(i)].push_back(idx);
    }
  }

  // Inserts `cand` into `dp[cand.mask]`, retaining the strictly cheapest entry.
  void InsertPlan(DpPlanEntry cand) {
    auto& bucket = dp[cand.mask];
    if (bucket.empty()) {
      const size_t idx = pool.size();
      pool.push_back(std::move(cand));
      bucket.push_back(idx);
      return;
    }
    const size_t cur_idx = bucket[0];
    if (cand.est.cost < pool[cur_idx].est.cost) {
      const size_t idx = pool.size();
      pool.push_back(std::move(cand));
      bucket[0] = idx;
    }
  }

  // Evaluates a single directed orientation `(s1, s2)` under `split` and
  // inserts any improving candidate into `dp[s1 | s2]`.
  void ApplySplitOrientation(NodeSet s1, NodeSet s2,
                             const ApplicableSplit& split) {
    const auto it1 = dp.find(s1);
    const auto it2 = dp.find(s2);
    if (it1 == dp.end() || it2 == dp.end() || it1->second.empty() ||
        it2->second.empty()) {
      return;
    }

    const size_t l_idx = it1->second[0];
    const size_t r_idx = it2->second[0];
    const DpPlanEntry& left = pool[l_idx];
    const DpPlanEntry& right = pool[r_idx];

    const EvaluatedSplit ev =
        EvaluateHyperJoinSplit(hg, left, right, split, ctx);

    DpPlanEntry combined;
    combined.mask = s1 | s2;
    combined.is_leaf = false;
    combined.left_idx = static_cast<int>(l_idx);
    combined.right_idx = static_cast<int>(r_idx);
    combined.join_type = split.join_type;
    combined.originally_right_join = split.originally_right_join;
    combined.flip_children = ev.flip_children;
    combined.split = split;
    combined.est = ev.est;
    combined.parallel_eligible = ev.parallel_eligible;

    if (split.join_type == JoinType::SEMI ||
        split.join_type == JoinType::ANTI) {
      combined.visible_leaves = left.visible_leaves;
      combined.row_width_bytes = left.row_width_bytes;
    } else {
      combined.visible_leaves = left.visible_leaves | right.visible_leaves;
      combined.row_width_bytes = std::max(
          CostModel::kTupleHeaderOverheadBytes,
          left.row_width_bytes + right.row_width_bytes -
              CostModel::kTupleHeaderOverheadBytes);
    }

    InsertPlan(std::move(combined));
  }

  // Tests `(s1, s2)` (and `(s2, s1)` when `(s1, s2)` is not a valid symmetric
  // split) against CD-C conflict rules and populates `dp[s1 | s2]`.
  void TryJoinSubsets(NodeSet s1, NodeSet s2) {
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

  // ---------------------------------------------------------------------------
  // Exact DPhyp Enumeration (Moerkotte & Neumann 2008)
  // ---------------------------------------------------------------------------

  void EmitCsgCmp(NodeSet s1, NodeSet s2) {
    if (budget_exceeded) {
      return;
    }
    ++csg_cmp_count;
    if (csg_cmp_count > ctx.config.max_dphyp_csg_cmp_pairs) {
      budget_exceeded = true;
      return;
    }
    TryJoinSubsets(s1, s2);
  }

  void EnumerateCmpRec(NodeSet s1, NodeSet s2, NodeSet excluded) {
    if (budget_exceeded) {
      return;
    }
    const NodeSet n_mask = hg.Neighborhood(s2, excluded);
    if (n_mask == 0) {
      return;
    }

    // Phase 1: emit every valid `(s1, s2 | D)` in ascending subset order.
    {
      NodeSet d = 0;
      do {
        d = (d - n_mask) & n_mask;
        if (d == 0) {
          break;
        }
        if (++subset_visit_count > max_subset_visits) {
          budget_exceeded = true;
          return;
        }
        const NodeSet s2_ext = s2 | d;
        const auto it = dp.find(s2_ext);
        if (it != dp.end() && !it->second.empty()) {
          EmitCsgCmp(s1, s2_ext);
          if (budget_exceeded) {
            return;
          }
        }
      } while (d != n_mask);
    }

    // Phase 2: ALWAYS recurse on `s2 | D` even when `dp[s2 | D]` is empty,
    // because CD-C conflict rules can block an intermediate subset while its
    // superset is conflict-legal!
    const NodeSet next_excluded = excluded | n_mask;
    {
      NodeSet d = 0;
      do {
        d = (d - n_mask) & n_mask;
        if (d == 0) {
          break;
        }
        if (++subset_visit_count > max_subset_visits) {
          budget_exceeded = true;
          return;
        }
        EnumerateCmpRec(s1, s2 | d, next_excluded);
        if (budget_exceeded) {
          return;
        }
      } while (d != n_mask);
    }
  }

  void EmitCsg(NodeSet s1, NodeSet comp_mask, NodeSet outside_comp) {
    if (budget_exceeded) {
      return;
    }
    const auto it1 = dp.find(s1);
    if (it1 == dp.end() || it1->second.empty()) {
      return;
    }

    const size_t min_v = MinBitIndex(s1);
    const NodeSet x =
        outside_comp | s1 | (LowerBitsInclusive(min_v) & comp_mask);
    const NodeSet n_mask = hg.Neighborhood(s1, x);
    if (n_mask == 0) {
      return;
    }

    // Collect neighbor bits and iterate in descending vertex index order per
    // DPhyp's canonical partition invariant.
    std::vector<size_t> nbr_bits;
    NodeSet tmp = n_mask;
    while (tmp != 0) {
      nbr_bits.push_back(MinBitIndex(tmp));
      tmp &= (tmp - 1);
    }

    for (auto rit = nbr_bits.rbegin(); rit != nbr_bits.rend(); ++rit) {
      const size_t v = *rit;
      const NodeSet s2 = SingleBit(v);
      const auto it2 = dp.find(s2);
      if (it2 != dp.end() && !it2->second.empty()) {
        EmitCsgCmp(s1, s2);
        if (budget_exceeded) {
          return;
        }
      }
      const NodeSet rec_x = x | (LowerBitsInclusive(v) & n_mask);
      EnumerateCmpRec(s1, s2, rec_x);
      if (budget_exceeded) {
        return;
      }
    }
  }

  void EnumerateCsgRec(NodeSet s1, NodeSet excluded, NodeSet comp_mask,
                       NodeSet outside_comp) {
    if (budget_exceeded) {
      return;
    }
    const NodeSet n_mask = hg.Neighborhood(s1, excluded);
    if (n_mask == 0) {
      return;
    }

    // Phase 1: emit `S1 | D` whenever `dp[S1 | D]` is populated, in ascending
    // subset order.
    {
      NodeSet d = 0;
      do {
        d = (d - n_mask) & n_mask;
        if (d == 0) {
          break;
        }
        if (++subset_visit_count > max_subset_visits) {
          budget_exceeded = true;
          return;
        }
        const NodeSet s1_ext = s1 | d;
        const auto it = dp.find(s1_ext);
        if (it != dp.end() && !it->second.empty()) {
          EmitCsg(s1_ext, comp_mask, outside_comp);
          if (budget_exceeded) {
            return;
          }
        }
      } while (d != n_mask);
    }

    // Phase 2: ALWAYS recurse on `S1 | D` even when `dp[S1 | D]` is empty!
    const NodeSet next_excluded = excluded | n_mask;
    {
      NodeSet d = 0;
      do {
        d = (d - n_mask) & n_mask;
        if (d == 0) {
          break;
        }
        if (++subset_visit_count > max_subset_visits) {
          budget_exceeded = true;
          return;
        }
        EnumerateCsgRec(s1 | d, next_excluded, comp_mask, outside_comp);
        if (budget_exceeded) {
          return;
        }
      } while (d != n_mask);
    }
  }

  // ---------------------------------------------------------------------------
  // Graceful Fallback: GOO + Linearized DP (`O(n^3)`)
  // ---------------------------------------------------------------------------

  void ClearNonLeafDpForComponent(NodeSet comp_mask) {
    for (auto it = dp.begin(); it != dp.end();) {
      if (IsSubset(it->first, comp_mask) && PopCount(it->first) > 1) {
        it = dp.erase(it);
      } else {
        ++it;
      }
    }
  }

  std::vector<size_t> BuildGooLeafOrder(NodeSet comp_mask) {
    struct ActiveNode {
      NodeSet mask = 0;
      size_t plan_idx = 0;
      std::vector<size_t> leaf_order;
    };

    std::vector<ActiveNode> active;
    NodeSet tmp = comp_mask;
    while (tmp != 0) {
      const size_t lid = MinBitIndex(tmp);
      const NodeSet bit = SingleBit(lid);
      active.push_back(ActiveNode{bit, dp[bit][0], {lid}});
      tmp &= (tmp - 1);
    }

    bool deadlock = false;
    while (active.size() > 1) {
      double best_cost = std::numeric_limits<double>::infinity();
      size_t best_i = 0;
      size_t best_j = 0;
      bool best_rev = false;
      ApplicableSplit best_split;
      EvaluatedSplit best_ev;
      bool found = false;

      for (size_t i = 0; i < active.size(); ++i) {
        for (size_t j = i + 1; j < active.size(); ++j) {
          const NodeSet si = active[i].mask;
          const NodeSet sj = active[j].mask;

          const ApplicableSplit fwd = hg.FindApplicableEdges(si, sj);
          if (fwd.valid) {
            const EvaluatedSplit ev = EvaluateHyperJoinSplit(
                hg, pool[active[i].plan_idx], pool[active[j].plan_idx], fwd,
                ctx);
            if (ev.est.cost < best_cost) {
              best_cost = ev.est.cost;
              best_i = i;
              best_j = j;
              best_rev = false;
              best_split = fwd;
              best_ev = ev;
              found = true;
            }
          }

          if (!fwd.valid || !IsSymmetricJoin(fwd.join_type)) {
            const ApplicableSplit rev = hg.FindApplicableEdges(sj, si);
            if (rev.valid) {
              const EvaluatedSplit ev = EvaluateHyperJoinSplit(
                  hg, pool[active[j].plan_idx], pool[active[i].plan_idx], rev,
                  ctx);
              if (ev.est.cost < best_cost) {
                best_cost = ev.est.cost;
                best_i = i;
                best_j = j;
                best_rev = true;
                best_split = rev;
                best_ev = ev;
                found = true;
              }
            }
          }
        }
      }

      if (!found) {
        deadlock = true;
        break;
      }

      const size_t l_pos = best_rev ? best_j : best_i;
      const size_t r_pos = best_rev ? best_i : best_j;
      const DpPlanEntry& l_plan = pool[active[l_pos].plan_idx];
      const DpPlanEntry& r_plan = pool[active[r_pos].plan_idx];

      DpPlanEntry combined;
      combined.mask = active[l_pos].mask | active[r_pos].mask;
      combined.is_leaf = false;
      combined.left_idx = static_cast<int>(active[l_pos].plan_idx);
      combined.right_idx = static_cast<int>(active[r_pos].plan_idx);
      combined.join_type = best_split.join_type;
      combined.originally_right_join = best_split.originally_right_join;
      combined.flip_children = best_ev.flip_children;
      combined.split = best_split;
      combined.est = best_ev.est;
      combined.parallel_eligible = best_ev.parallel_eligible;
      if (best_split.join_type == JoinType::SEMI ||
          best_split.join_type == JoinType::ANTI) {
        combined.visible_leaves = l_plan.visible_leaves;
        combined.row_width_bytes = l_plan.row_width_bytes;
      } else {
        combined.visible_leaves =
            l_plan.visible_leaves | r_plan.visible_leaves;
        combined.row_width_bytes = std::max(
            CostModel::kTupleHeaderOverheadBytes,
            l_plan.row_width_bytes + r_plan.row_width_bytes -
                CostModel::kTupleHeaderOverheadBytes);
      }

      const size_t new_idx = pool.size();
      pool.push_back(std::move(combined));

      ActiveNode merged;
      merged.mask = active[l_pos].mask | active[r_pos].mask;
      merged.plan_idx = new_idx;
      merged.leaf_order = active[l_pos].leaf_order;
      merged.leaf_order.insert(merged.leaf_order.end(),
                               active[r_pos].leaf_order.begin(),
                               active[r_pos].leaf_order.end());

      // Erase higher index first so lower index remains valid.
      active.erase(active.begin() + static_cast<ptrdiff_t>(best_j));
      active.erase(active.begin() + static_cast<ptrdiff_t>(best_i));
      active.push_back(std::move(merged));
    }

    if (!deadlock && active.size() == 1) {
      return active[0].leaf_order;
    }

    // Fall back to the original AST in-order leaf sequence restricted to this
    // component, which is mathematically guaranteed to admit at least one
    // conflict-legal contiguous interval parenthesization.
    std::vector<size_t> ast_order;
    for (size_t lid : hg.ast_leaf_order) {
      if ((comp_mask & SingleBit(lid)) != 0) {
        ast_order.push_back(lid);
      }
    }
    return ast_order;
  }

  void RunLinearizedDp(const std::vector<size_t>& order, NodeSet comp_mask) {
    ClearNonLeafDpForComponent(comp_mask);
    const size_t k = order.size();
    if (k <= 1) {
      return;
    }

    // Precompute `interval_mask[lo][hi]` for `0 <= lo <= hi < k`.
    std::vector<std::vector<NodeSet>> interval_mask(
        k, std::vector<NodeSet>(k, 0));
    for (size_t lo = 0; lo < k; ++lo) {
      NodeSet acc = 0;
      for (size_t hi = lo; hi < k; ++hi) {
        acc |= SingleBit(order[hi]);
        interval_mask[lo][hi] = acc;
      }
    }

    for (size_t len = 2; len <= k; ++len) {
      for (size_t lo = 0; lo + len <= k; ++lo) {
        const size_t hi = lo + len - 1;
        for (size_t mid = lo; mid < hi; ++mid) {
          const NodeSet s1 = interval_mask[lo][mid];
          const NodeSet s2 = interval_mask[mid + 1][hi];
          const auto it1 = dp.find(s1);
          const auto it2 = dp.find(s2);
          if (it1 == dp.end() || it2 == dp.end() || it1->second.empty() ||
              it2->second.empty()) {
            continue;
          }
          TryJoinSubsets(s1, s2);
        }
      }
    }
  }

  size_t SolveComponent(NodeSet comp_mask) {
    const size_t k = PopCount(comp_mask);
    assert(k >= 1);
    if (k == 1) {
      return dp[comp_mask][0];
    }

    if (k <= kMaxDphypNodes) {
      budget_exceeded = false;
      subset_visit_count = 0;
      max_subset_visits =
          std::max<uint64_t>(256, uint64_t{ctx.config.max_dphyp_csg_cmp_pairs} * 16);

      std::vector<size_t> comp_nodes;
      comp_nodes.reserve(k);
      NodeSet tmp = comp_mask;
      while (tmp != 0) {
        comp_nodes.push_back(MinBitIndex(tmp));
        tmp &= (tmp - 1);
      }

      const NodeSet outside_comp = ~comp_mask;
      for (size_t rev_p = k; rev_p > 0 && !budget_exceeded; --rev_p) {
        const size_t v = comp_nodes[rev_p - 1];
        const NodeSet s1 = SingleBit(v);
        const NodeSet b_v = outside_comp | (LowerBitsInclusive(v) & comp_mask);
        EmitCsg(s1, comp_mask, outside_comp);
        if (!budget_exceeded) {
          EnumerateCsgRec(s1, b_v, comp_mask, outside_comp);
        }
      }

      if (!budget_exceeded) {
        const auto it = dp.find(comp_mask);
        if (it != dp.end() && !it->second.empty()) {
          return it->second[0];
        }
      }
    }

    // Fallback: GOO + Linearized DP (`O(n^3)`).
    used_fallback = true;
    ClearNonLeafDpForComponent(comp_mask);
    const std::vector<size_t> goo_order = BuildGooLeafOrder(comp_mask);
    RunLinearizedDp(goo_order, comp_mask);

    auto it = dp.find(comp_mask);
    if (it == dp.end() || it->second.empty()) {
      // Final mathematical safety guarantee: AST in-order leaf sequence.
      std::vector<size_t> ast_order;
      for (size_t lid : hg.ast_leaf_order) {
        if ((comp_mask & SingleBit(lid)) != 0) {
          ast_order.push_back(lid);
        }
      }
      RunLinearizedDp(ast_order, comp_mask);
      it = dp.find(comp_mask);
    }

    assert(it != dp.end() && !it->second.empty());
    return it->second[0];
  }
};

// =============================================================================
// LogicalPlan Reconstruction from Selected DP Tree
// =============================================================================

std::unique_ptr<LogicalPlanNode> BuildLogicalPlanFromDp(
    size_t plan_idx, const std::vector<DpPlanEntry>& pool,
    JoinHypergraph* hg) {
  const DpPlanEntry& e = pool[plan_idx];
  if (e.is_leaf) {
    return std::move(hg->leaves[e.leaf_id].node);
  }

  const DpPlanEntry& l_entry = pool[static_cast<size_t>(e.left_idx)];
  const DpPlanEntry& r_entry = pool[static_cast<size_t>(e.right_idx)];

  bool any_equi = false;
  bool any_null_safe = false;
  auto cond_exprs = hg->CollectSplitPredicates(
      e.split, l_entry.mask, r_entry.mask, l_entry.visible_leaves,
      r_entry.visible_leaves, &any_equi, &any_null_safe);
  auto cond = CombineAndConjuncts(std::move(cond_exprs));

  auto left_node =
      BuildLogicalPlanFromDp(static_cast<size_t>(e.left_idx), pool, hg);
  auto right_node =
      BuildLogicalPlanFromDp(static_cast<size_t>(e.right_idx), pool, hg);

  // Lossless `RIGHT JOIN` reconstruction: flip back to `JoinType::RIGHT` so
  // downstream `SelectIndexesInPlan` / `PhysicalOptimizer` preserve expected
  // `MergeJoin [RIGHT]` and `IndexNestedLoopJoin [LEFT] (outer_first=false)`
  // shapes.
  if (e.originally_right_join && e.join_type == JoinType::LEFT) {
    return std::make_unique<LogicalJoin>(JoinType::RIGHT, std::move(cond),
                                         std::move(right_node),
                                         std::move(left_node));
  }

  if (e.flip_children && IsInnerOrCrossJoin(e.join_type)) {
    return std::make_unique<LogicalJoin>(e.join_type, std::move(cond),
                                         std::move(right_node),
                                         std::move(left_node));
  }

  return std::make_unique<LogicalJoin>(e.join_type, std::move(cond),
                                       std::move(left_node),
                                       std::move(right_node));
}

std::unique_ptr<LogicalPlanNode> OptimizeJoinHypergraphRegion(
    std::unique_ptr<LogicalPlanNode> root, const OptimizerContext& ctx) {
  const optimizer_detail::OptimizeBarrierFn barrier_fn =
      [&ctx](std::unique_ptr<LogicalPlanNode> sub) {
        return OptimizeNode(std::move(sub), ctx);
      };

  JoinHypergraph hg = JoinHypergraph::Build(std::move(root), barrier_fn, ctx);
  if (hg.leaves.empty()) {
    return nullptr;
  }
  if (hg.leaves.size() == 1) {
    return std::move(hg.leaves[0].node);
  }

  HypergraphDpSolver solver{hg, ctx, {}, {}, 0, 0, 0, false, false};
  solver.SeedLeaves();

  const std::vector<NodeSet> components = hg.ConnectedComponents();
  std::vector<size_t> comp_roots;
  comp_roots.reserve(components.size());
  for (NodeSet comp_mask : components) {
    comp_roots.push_back(solver.SolveComponent(comp_mask));
  }

  if (ctx.stats != nullptr) {
    ctx.stats->join_dp_csg_cmp_pairs += solver.csg_cmp_count;
    ctx.stats->join_dp_used_fallback =
        ctx.stats->join_dp_used_fallback || solver.used_fallback;
  }

  if (comp_roots.size() == 1) {
    return BuildLogicalPlanFromDp(comp_roots[0], solver.pool, &hg);
  }

  // Combine genuinely disconnected components via smallest-first `CROSS JOIN`.
  std::sort(comp_roots.begin(), comp_roots.end(), [&](size_t a, size_t b) {
    const double ra = solver.pool[a].est.rows;
    const double rb = solver.pool[b].est.rows;
    if (ra != rb) {
      return ra < rb;
    }
    return solver.pool[a].mask < solver.pool[b].mask;
  });

  auto combined_plan = BuildLogicalPlanFromDp(comp_roots[0], solver.pool, &hg);
  for (size_t i = 1; i < comp_roots.size(); ++i) {
    auto next_plan = BuildLogicalPlanFromDp(comp_roots[i], solver.pool, &hg);
    combined_plan = std::make_unique<LogicalJoin>(
        JoinType::CROSS, nullptr, std::move(combined_plan),
        std::move(next_plan));
  }
  return combined_plan;
}

// =============================================================================
// Top-Down Plan Tree Traversal
// =============================================================================

std::unique_ptr<LogicalPlanNode> OptimizeNode(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
      return node;

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2) {
        if (anc.children[0] != nullptr) {
          const std::vector<ColumnBinding> orig_bindings =
              anc.children[0]->bindings;
          const std::vector<ColumnSchema> orig_schema =
              anc.children[0]->schema;
          anc.children[0] = OptimizeNode(std::move(anc.children[0]), ctx);
          if (anc.children[0] != nullptr &&
              anc.children[0]->bindings != orig_bindings &&
              orig_bindings.size() == orig_schema.size()) {
            std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
            proj_exprs.reserve(orig_bindings.size());
            for (size_t i = 0; i < orig_bindings.size(); ++i) {
              proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
                  orig_bindings[i], orig_schema[i].type, orig_schema[i].name));
            }
            anc.children[0] = std::make_unique<LogicalProjection>(
                std::move(proj_exprs), orig_schema,
                std::move(anc.children[0]), AllocateTableIndex());
          }
        }
        if (anc.children[1] != nullptr) {
          CteLogicalPropertiesMap scoped_ctes;
          if (ctx.cte_props != nullptr) {
            scoped_ctes = *ctx.cte_props;
          }
          if (anc.children[0] != nullptr) {
            LogicalPropertyDeriver prod_deriver(
                ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props,
                SelectivityConfigFrom(ctx.config));
            scoped_ctes.cte_producers[anc.cte_id] = CteProducerProperties{
                prod_deriver.Derive(*anc.children[0]),
                anc.children[0]->bindings};
          }
          OptimizerContext cons_ctx = ctx;
          cons_ctx.cte_props = &scoped_ctes;
          cons_ctx.logical_props = nullptr;
          anc.children[1] = OptimizeNode(std::move(anc.children[1]), cons_ctx);
          anc.schema = anc.children[1]->schema;
          anc.bindings = anc.children[1]->bindings;
        }
      }
      return node;
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION: {
      CteLogicalPropertiesMap scoped_rec_ctes;
      OptimizerContext branch_ctx = ctx;

      for (size_t idx = 0; idx < node->children.size(); ++idx) {
        auto& child = node->children[idx];
        if (child == nullptr) {
          continue;
        }

        // Union branches must preserve positional column alignment with
        // `LogicalUnion::schema`. Record the branch's original bindings before
        // join reordering; if a bare join branch was permuted without an
        // enclosing projection, restore positional order via a lightweight
        // `LogicalProjection`.
        const std::vector<ColumnBinding> orig_bindings = child->bindings;
        const std::vector<ColumnSchema> orig_schema = child->schema;

        child = OptimizeNode(std::move(child), branch_ctx);

        if (child != nullptr && child->bindings != orig_bindings &&
            orig_bindings.size() == node->schema.size() &&
            orig_schema.size() == node->schema.size()) {
          std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
          proj_exprs.reserve(orig_bindings.size());
          for (size_t i = 0; i < orig_bindings.size(); ++i) {
            proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
                orig_bindings[i], orig_schema[i].type, node->schema[i].name));
          }
          child = std::make_unique<LogicalProjection>(
              std::move(proj_exprs), node->schema, std::move(child),
              AllocateTableIndex());
        }

        // After finalizing the anchor term (`idx == 0`) of `RECURSIVE_UNION`,
        // expose its working-table properties to the recursive term (`idx == 1`).
        if (node->kind == LogicalPlanKind::RECURSIVE_UNION && idx == 0 &&
            child != nullptr) {
          const auto& ru = static_cast<const LogicalRecursiveUnion&>(*node);
          if (ctx.cte_props != nullptr) {
            scoped_rec_ctes = *ctx.cte_props;
          }
          LogicalPropertyDeriver anc_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                             ctx.cte_props,
                                             SelectivityConfigFrom(ctx.config));
          const LogicalProperties& anc_props = anc_deriver.Derive(*child);
          LogicalProperties wt_props;
          wt_props.estimated_rows = anc_props.estimated_rows;
          wt_props.known_empty = anc_props.known_empty;
          wt_props.column_stats = anc_props.column_stats;
          optimizer_detail::ClearPinnedConstantsLogical(&wt_props.column_stats);
          scoped_rec_ctes.work_table_producers[ru.cte_id] =
              CteProducerProperties{std::move(wt_props), child->bindings};
          branch_ctx.cte_props = &scoped_rec_ctes;
          branch_ctx.logical_props = nullptr;
        }
      }
      return node;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (IsHypergraphJoinType(join.join_type)) {
        return OptimizeJoinHypergraphRegion(std::move(node), ctx);
      }

      // Non-hypergraph joins (e.g. `MARK`) act as strict barriers: optimize
      // left and right subtrees independently and refresh output schema +
      // bindings.
      join.children[0] = OptimizeNode(std::move(join.children[0]), ctx);
      join.children[1] = OptimizeNode(std::move(join.children[1]), ctx);
      join.schema = LogicalJoin::JoinOutputSchema(
          join.join_type, join.children[0]->schema, join.children[1]->schema,
          join.mark_col_name);
      join.bindings = LogicalJoin::JoinOutputBindings(
          join.join_type, join.children[0]->bindings,
          join.children[1]->bindings, join.mark_binding);
      return node;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() >= 2 && dj.children[0] != nullptr &&
          dj.children[1] != nullptr) {
        dj.children[0] = OptimizeNode(std::move(dj.children[0]), ctx);
        dj.children[1] = OptimizeNode(std::move(dj.children[1]), ctx);
        dj.schema = LogicalJoin::JoinOutputSchema(
            dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
            dj.mark_col_name);
        dj.bindings = LogicalJoin::JoinOutputBindings(
            dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
            dj.mark_binding);
      }
      return node;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = OptimizeNode(std::move(node->children[0]), ctx);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return node;
      }

      // Preserve 1:1 positional alignment between `sub.bindings` and
      // `sub.children[0]->bindings`: if join reordering inside a projectionless
      // derived table permuted child bindings, permute `sub.schema` and
      // `sub.bindings` identically so outer references remain invariant.
      const std::vector<ColumnBinding> orig_child_bindings =
          sub.children[0]->bindings;
      sub.children[0] = OptimizeNode(std::move(sub.children[0]), ctx);

      const auto& new_child_bindings = sub.children[0]->bindings;
      if (orig_child_bindings != new_child_bindings &&
          orig_child_bindings.size() == sub.bindings.size() &&
          new_child_bindings.size() == sub.bindings.size()) {
        std::unordered_map<ColumnBinding, size_t> orig_pos;
        orig_pos.reserve(orig_child_bindings.size());
        for (size_t i = 0; i < orig_child_bindings.size(); ++i) {
          orig_pos.emplace(orig_child_bindings[i], i);
        }

        std::vector<ColumnSchema> reordered_schema;
        std::vector<ColumnBinding> reordered_bindings;
        reordered_schema.reserve(sub.schema.size());
        reordered_bindings.reserve(sub.bindings.size());

        bool all_found = true;
        for (const ColumnBinding& nb : new_child_bindings) {
          const auto it = orig_pos.find(nb);
          if (it == orig_pos.end()) {
            all_found = false;
            break;
          }
          reordered_schema.push_back(sub.schema[it->second]);
          reordered_bindings.push_back(sub.bindings[it->second]);
        }

        if (all_found) {
          sub.schema = std::move(reordered_schema);
          sub.bindings = std::move(reordered_bindings);
        }
      }
      return node;
    }

    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = OptimizeNode(std::move(node->children[0]), ctx);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (!win.children.empty() && win.children[0] != nullptr) {
        win.children[0] = OptimizeNode(std::move(win.children[0]), ctx);
        // Preserve trailing window output columns while refreshing pass-through
        // prefix `schema` and `bindings` after any join reordering below.
        const size_t win_count = win.windows.size();
        const size_t old_prefix =
            (win.schema.size() >= win_count) ? (win.schema.size() - win_count)
                                             : 0;
        std::vector<ColumnSchema> new_schema = win.children[0]->schema;
        std::vector<ColumnBinding> new_bindings = win.children[0]->bindings;
        for (size_t i = old_prefix; i < win.schema.size(); ++i) {
          new_schema.push_back(std::move(win.schema[i]));
        }
        for (size_t i = old_prefix; i < win.bindings.size(); ++i) {
          new_bindings.push_back(win.bindings[i]);
        }
        win.schema = std::move(new_schema);
        win.bindings = std::move(new_bindings);
      }
      return node;
    }

    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = OptimizeNode(std::move(node->children[0]), ctx);
      }
      return node;
    }
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> ReorderJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  return OptimizeNode(std::move(plan), ctx);
}

std::unique_ptr<LogicalPlanNode> ReorderJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  return ReorderJoinsInPlan(std::move(plan), ctx);
}

}  // namespace rocksql
