// =============================================================================
// optimizer/cbo/join_order_internal.hpp — Private DPhyp Join Ordering State
// =============================================================================
//
// Private implementation header shared exclusively by the two join-order
// translation units (`join_order_pricing.cpp` and `join_order_dphyp.cpp`).
// Enforced by `scripts/check_layer_deps.py` Rule 2ac.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/join_hypergraph.hpp"
#include "optimizer/optimizer.hpp"

namespace rocksql::join_order_detail {

using optimizer_detail::ApplicableSplit;
using optimizer_detail::JoinHypergraph;
using optimizer_detail::NodeSet;

constexpr size_t kMaxDphypNodes = 20;
constexpr size_t kMaxInterestingOrders = 16;
constexpr size_t kMaxParetoPlansPerSubset = 6;

inline bool IsInnerOrCrossJoin(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS;
}

inline bool IsSymmetricJoin(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS ||
         jt == JoinType::FULL;
}

// -----------------------------------------------------------------------------
// Multi-Column Interesting Order Catalog
// -----------------------------------------------------------------------------

struct InterestingOrderCatalog {
  std::vector<OrderSpec> orders;
  bool has_parent_required = false;
  bool any_desc_requested = false;
  // Pure-inner equivalence classes across the region (NEVER crossing outer /
  // semi / anti boundaries) used solely to recognize that an inner leaf's
  // ordering on `b.k` can later satisfy an interesting order on `a.k` once
  // joined via `MergeJoin`.
  EquivalenceClassSet pure_inner_ec;

  void AddOrder(OrderSpec spec);

  // Returns a bitmask of all interesting orders (`0 .. orders.size() - 1`)
  // satisfied by `props`. When `use_region_ec` is true, merges pure-inner EC
  // equalities ONLY across `(in_mask, outside_mask)` boundaries (NEVER faking
  // an EC between two columns already inside `already_in_mask` that an operator
  // like `INLJ` failed to equate!).
  [[nodiscard]] uint32_t ComputeSatisfiedMask(
      const PhysicalProperties& props, bool use_region_ec,
      const JoinHypergraph& hg, NodeSet already_in_mask = 0) const;
};

[[nodiscard]] InterestingOrderCatalog BuildInterestingOrderCatalog(
    const JoinHypergraph& hg, const OrderSpec& required_order);

[[nodiscard]] LogicalColumnStatMap CollectVisibleStats(
    const JoinHypergraph& hg, NodeSet visible_leaves);

// =============================================================================
// DP State Representation (Pool-Indexed Property-Aware Pareto Frontier)
// =============================================================================

enum class DpJoinAlgo : uint8_t {
  LEAF = 0,
  HASH_JOIN = 1,
  MERGE_JOIN = 2,
  INLJ = 3,
  NESTED_LOOP = 4,
};

struct DpPlanEntry {
  NodeSet mask = 0;
  // Leaves whose columns survive in the output schema of this subplan (`SEMI`
  // and `ANTI` drop the RHS leaves so downstream cardinality, row width, and
  // `LogicalColumnStatMap` never see discarded columns).
  NodeSet visible_leaves = 0;

  bool is_leaf = true;
  size_t leaf_id = 0;

  DpJoinAlgo algo = DpJoinAlgo::LEAF;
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

  // Bottom-up physical properties (`OrderSpec`, ECs, constants, non-NULLs)
  // plus bitmask of all interesting orders (`0 .. K-1`) satisfied by `props`.
  PhysicalProperties props;
  uint32_t satisfied_order_mask = 0;

  // Base scan leaves reachable from this subplan's output strictly through
  // RF-propagating `HASH_JOIN` pipelines (matching `TraceProbeColumnToScans`
  // in `runtime_filter_pushdown.cpp`), mapped to their remaining reducible
  // scan cost. Cleared on `MERGE_JOIN`, `INLJ`, `NESTED_LOOP`, and `FULL`.
  ankerl::unordered_dense::map<size_t, double> rf_traceable_leaves;
};


// -----------------------------------------------------------------------------
// Component Solver: Property-Aware Pareto DPhyp + GOO & Linearized DP Fallback
// -----------------------------------------------------------------------------

struct HypergraphDpSolver {
  const JoinHypergraph& hg;
  const InterestingOrderCatalog& order_cat;
  const OptimizerContext& ctx;

  std::vector<DpPlanEntry> pool;
  // Invariant: whenever `dp[mask]` is non-empty, `dp[mask][0]` is ALWAYS the
  // globally lowest-cost plan for `mask`, followed by up to
  // `kMaxParetoPlansPerSubset - 1` strictly distinct non-dominated ordered
  // plans whose cost is cheaper than sorting `dp[mask][0]`.
  ankerl::unordered_dense::map<NodeSet, std::vector<size_t>> dp;

  uint32_t csg_cmp_count = 0;
  uint64_t subset_visit_count = 0;
  uint64_t max_subset_visits = 0;
  bool budget_exceeded = false;
  bool used_fallback = false;

  // Exact cross-order sort threshold: `CostModel::EstimateSortCost` ALREADY
  // includes `base.est.cost` (NEVER add `base.est.cost` twice!).
  [[nodiscard]] double SortThresholdFor(const DpPlanEntry& base) const noexcept {
    return CostModel::EstimateSortCost(
               base.est, ctx.config.cost, base.row_width_bytes,
               ctx.config.work_mem_bytes, ctx.config.max_parallel_workers,
               base.parallel_eligible)
        .cost;
  }

  // Pareto frontier maintenance, base-leaf access-path seeding, and join-split
  // algorithm pricing (`join_order_pricing.cpp`).
  void InsertParetoPlan(DpPlanEntry cand);
  void SeedLeaves();
  void ApplySplitOrientation(NodeSet s1, NodeSet s2,
                             const ApplicableSplit& split);
  void TryJoinSubsets(NodeSet s1, NodeSet s2);

  // Exact DPhyp enumeration and GOO + Linearized DP fallback
  // (`join_order_dphyp.cpp`).
  void MarkBudgetExceeded(const char* reason);
  void EmitCsgCmp(NodeSet s1, NodeSet s2);
  void EnumerateCmpRec(NodeSet s1, NodeSet s2, NodeSet excluded);
  void EmitCsg(NodeSet s1, NodeSet comp_mask, NodeSet outside_comp);
  void EnumerateCsgRec(NodeSet s1, NodeSet excluded, NodeSet comp_mask,
                       NodeSet outside_comp);
  void ClearNonLeafDpForComponent(NodeSet comp_mask);
  [[nodiscard]] double QuickEstimateGooPairCost(const DpPlanEntry& left,
                                                const DpPlanEntry& right,
                                                const ApplicableSplit& split)
      const;
  [[nodiscard]] std::vector<size_t> BuildGooLeafOrder(NodeSet comp_mask);
  void RunLinearizedDp(const std::vector<size_t>& order, NodeSet comp_mask);
  const std::vector<size_t>& SolveComponent(NodeSet comp_mask);
};

}  // namespace rocksql::join_order_detail
