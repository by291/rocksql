// =============================================================================
// optimizer/cbo/join_order_dphyp.cpp — DPhyp Enumeration, GOO Fallback & Plan Rebuild
// =============================================================================
//
// Implements:
//   - Multi-column Interesting Order Catalog construction
//   - Moerkotte-Neumann exact DPhyp hypergraph enumeration with subset/pair
//     budgets
//   - Greedy Operator Ordering (GOO) + Linearized DP (`O(n^3)`) and AST-order
//     fallbacks
//   - Pure logical plan reconstruction (`BuildLogicalPlanFromDp`) and top-down
//     optimization-barrier traversal (`ReorderJoinsInPlan`)
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/join_hypergraph.hpp"
#include "optimizer/cbo/join_order_internal.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::join_order_detail {

using optimizer_detail::HyperEdge;
using optimizer_detail::InnerEcGroup;
using optimizer_detail::IsSubset;
using optimizer_detail::LowerBitsInclusive;
using optimizer_detail::MinBitIndex;
using optimizer_detail::PopCount;
using optimizer_detail::SingleBit;

// =============================================================================
// Multi-Column Interesting Order Catalog
// =============================================================================

void InterestingOrderCatalog::AddOrder(OrderSpec spec) {
  if (spec.Empty()) {
    return;
  }
  if (orders.size() >= kMaxInterestingOrders) {
    RSQL_LOG(OPTIMIZER, DEBUG, "join_order_interesting_orders_capped",
             KV("max_orders", kMaxInterestingOrders));
    return;
  }
  for (const OrderKey& k : spec.keys) {
    if (k.is_desc) {
      any_desc_requested = true;
    }
  }
  // Deduplicate identical specs (modulo `pure_inner_ec` equivalence).
  for (const OrderSpec& existing : orders) {
    if (existing.keys.size() != spec.keys.size() ||
        existing.strict_prefix_count != spec.strict_prefix_count) {
      continue;
    }
    bool same = true;
    for (size_t i = 0; i < existing.keys.size(); ++i) {
      const OrderKey& a = existing.keys[i];
      const OrderKey& b = spec.keys[i];
      const bool same_b = (a.binding == b.binding) ||
                          pure_inner_ec.AreEquivalent(a.binding, b.binding);
      if (!same_b || a.is_desc != b.is_desc || a.nulls_first != b.nulls_first) {
        same = false;
        break;
      }
    }
    if (same) {
      return;
    }
  }
  orders.push_back(std::move(spec));
}

// Returns a bitmask of all interesting orders (`0 .. orders.size() - 1`)
// satisfied by `props`. When `use_region_ec` is true, merges pure-inner EC
// equalities ONLY across `(in_mask, outside_mask)` boundaries (NEVER faking
// an EC between two columns already inside `already_in_mask` that an operator
// like `INLJ` failed to equate!).
[[nodiscard]] uint32_t InterestingOrderCatalog::ComputeSatisfiedMask(
    const PhysicalProperties& props, bool use_region_ec,
    const JoinHypergraph& hg, NodeSet already_in_mask) const {
  if (orders.empty() || props.order.Empty()) {
    return 0;
  }
  const PhysicalProperties* eval_props = &props;
  PhysicalProperties augmented;
  if (use_region_ec && !pure_inner_ec.Empty()) {
    augmented = props;
    for (size_t cid : pure_inner_ec.ActiveClassIds()) {
      const EquivalenceClass* cls = pure_inner_ec.GetClass(cid);
      if (cls == nullptr || cls->members.size() < 2) {
        continue;
      }
      // Only link an in-mask column to out-of-mask EC peers so partial
      // subplans retain useful join/output orders for future joins without
      // falsely equating two already-joined leaves (I1 guard).
      for (size_t a = 0; a < cls->members.size(); ++a) {
        const ColumnBinding ba = cls->members[a];
        const auto ita = hg.binding_to_leaf.find(ba);
        if (ita == hg.binding_to_leaf.end()) {
          continue;
        }
        const bool a_in = (already_in_mask & SingleBit(ita->second)) != 0;
        if (!a_in) {
          continue;
        }
        std::string a_name;
        if (const auto nit = cls->member_names.find(ba);
            nit != cls->member_names.end()) {
          a_name = nit->second;
        }
        for (size_t b = 0; b < cls->members.size(); ++b) {
          if (a == b) {
            continue;
          }
          const ColumnBinding bb = cls->members[b];
          const auto itb = hg.binding_to_leaf.find(bb);
          if (itb == hg.binding_to_leaf.end()) {
            continue;
          }
          const bool b_in = (already_in_mask & SingleBit(itb->second)) != 0;
          if (b_in) {
            continue;  // Both leaves already in `already_in_mask`: do not fake EC!
          }
          std::string b_name;
          if (const auto nit = cls->member_names.find(bb);
              nit != cls->member_names.end()) {
            b_name = nit->second;
          }
          (void)augmented.eq_classes.AddColumnEquality(
              ba, cls->member_type, a_name, bb, cls->member_type, b_name);
        }
      }
    }
    eval_props = &augmented;
  }

  uint32_t mask = 0;
  for (size_t i = 0; i < orders.size(); ++i) {
    if (OrderSatisfies(*eval_props, orders[i])) {
      mask |= (uint32_t{1} << i);
    }
  }
  return mask;
}

InterestingOrderCatalog BuildInterestingOrderCatalog(
    const JoinHypergraph& hg, const OrderSpec& required_order) {
  InterestingOrderCatalog cat;

  // Populate `pure_inner_ec` strictly from scoped pure-inner `InnerEcGroup`s.
  for (const InnerEcGroup& grp : hg.ec_groups) {
    for (size_t cid : grp.ec_set.ActiveClassIds()) {
      const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
      if (cls == nullptr || cls->members.size() < 2) {
        continue;
      }
      const ColumnBinding first = cls->members[0];
      std::string first_name;
      if (const auto it = cls->member_names.find(first);
          it != cls->member_names.end()) {
        first_name = it->second;
      }
      for (size_t j = 1; j < cls->members.size(); ++j) {
        std::string j_name;
        if (const auto it = cls->member_names.find(cls->members[j]);
            it != cls->member_names.end()) {
          j_name = it->second;
        }
        (void)cat.pure_inner_ec.AddColumnEquality(first, cls->member_type,
                                                  first_name, cls->members[j],
                                                  cls->member_type, j_name);
      }
    }
  }

  // 1. Register top-down parent `required_order` as slot 0 (plus non-empty
  //    prefixes so partial-subset leaf/join orders survive Pareto pruning to
  //    feed composite `ORDER BY` / `INLJ` / `MergeJoin` chains).
  if (!required_order.Empty()) {
    bool all_in_region = true;
    for (const OrderKey& k : required_order.keys) {
      if (!hg.binding_to_leaf.contains(k.binding)) {
        all_in_region = false;
        break;
      }
    }
    if (all_in_region) {
      cat.has_parent_required = true;
      cat.AddOrder(required_order);

      // Register leading prefixes of multi-column required orders.
      for (size_t len = 1; len < required_order.keys.size(); ++len) {
        OrderSpec pref;
        pref.keys.assign(
            required_order.keys.begin(),
            required_order.keys.begin() + static_cast<ptrdiff_t>(len));
        pref.strict_prefix_count =
            std::min(required_order.strict_prefix_count, len);
        cat.AddOrder(std::move(pref));
      }

      // If `required_order` is a 2-key unordered grouping requirement
      // (`GROUP BY (a, b)`), also register `[b, a]` so either index order works.
      if (required_order.keys.size() == 2 &&
          required_order.strict_prefix_count == 0) {
        OrderSpec swapped;
        swapped.keys = {required_order.keys[1], required_order.keys[0]};
        swapped.strict_prefix_count = 0;
        cat.AddOrder(std::move(swapped));
      }
    }
  }

  // 2. Register equi-join key orders from pure-inner EC cliques and explicit
  //    hyperedges (both composite multi-key prefixes and leading 1-key orders).
  for (const InnerEcGroup& grp : hg.ec_groups) {
    // Also check if multiple EC classes connect the same leaf pair -> register
    // composite join key order (e.g. `p.k1 = q.k1 AND p.k2 = q.k2`).
    std::vector<ColumnBinding> class_reps;
    for (size_t cid : grp.ec_set.ActiveClassIds()) {
      const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
      if (cls == nullptr || cls->members.size() < 2) {
        continue;
      }
      class_reps.push_back(cls->members[0]);
    }
    if (class_reps.size() >= 2 && class_reps.size() <= 4) {
      OrderSpec comp_asc;
      for (const ColumnBinding& rep : class_reps) {
        comp_asc.keys.push_back(OrderKey{rep, /*is_desc=*/false,
                                         /*nulls_first=*/false});
      }
      cat.AddOrder(std::move(comp_asc));
    }
    for (const ColumnBinding& rep : class_reps) {
      OrderSpec single_asc;
      single_asc.keys.push_back(OrderKey{rep, /*is_desc=*/false,
                                         /*nulls_first=*/false});
      cat.AddOrder(std::move(single_asc));
    }
  }

  for (const HyperEdge& e : hg.edges) {
    if (e.is_pure_inner_free && e.predicates.empty()) {
      continue;
    }
    std::vector<ColumnBinding> lhs_cols;
    std::vector<ColumnBinding> rhs_cols;
    for (const auto& pred : e.predicates) {
      if (pred == nullptr || pred->kind != BoundExprKind::BINARY) {
        continue;
      }
      const auto& bin = static_cast<const BoundBinaryExpr&>(*pred);
      if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
          bin.right == nullptr) {
        continue;
      }
      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF &&
          bin.left->return_type == bin.right->return_type) {
        const auto& l = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& r = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (hg.binding_to_leaf.contains(l.binding) &&
            hg.binding_to_leaf.contains(r.binding)) {
          lhs_cols.push_back(l.binding);
          rhs_cols.push_back(r.binding);
        }
      }
    }
    if (lhs_cols.size() >= 2 && lhs_cols.size() <= 4) {
      OrderSpec l_comp;
      OrderSpec r_comp;
      for (size_t i = 0; i < lhs_cols.size(); ++i) {
        l_comp.keys.push_back(OrderKey{lhs_cols[i], false, false});
        r_comp.keys.push_back(OrderKey{rhs_cols[i], false, false});
      }
      cat.AddOrder(std::move(l_comp));
      cat.AddOrder(std::move(r_comp));
    }
    for (size_t i = 0; i < lhs_cols.size(); ++i) {
      OrderSpec l_one;
      l_one.keys.push_back(OrderKey{lhs_cols[i], false, false});
      cat.AddOrder(std::move(l_one));
      OrderSpec r_one;
      r_one.keys.push_back(OrderKey{rhs_cols[i], false, false});
      cat.AddOrder(std::move(r_one));
    }
  }

  return cat;
}

// ---------------------------------------------------------------------------
// Exact DPhyp Enumeration (Moerkotte & Neumann 2008)
// ---------------------------------------------------------------------------

// Transitions `budget_exceeded` once per solver invocation and emits a
// structured diagnostic + Flight Recorder event explaining why exact DPhyp
// aborted early in favor of GOO + Linearized DP.
void HypergraphDpSolver::MarkBudgetExceeded(const char* reason) {
  if (budget_exceeded) {
    return;
  }
  budget_exceeded = true;

  RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::DPHYP_BUDGET_EXCEEDED,
                    static_cast<int64_t>(csg_cmp_count),
                    static_cast<int64_t>(subset_visit_count),
                    static_cast<int64_t>(hg.leaves.size()));
  RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "dphyp_budget_exceeded",
                      KV("reason", reason), KV("csg_cmp_count", csg_cmp_count),
                      KV("subset_visits", subset_visit_count),
                      KV("leaves", hg.leaves.size()));
}

void HypergraphDpSolver::EmitCsgCmp(NodeSet s1, NodeSet s2) {
  if (budget_exceeded) {
    return;
  }
  ++csg_cmp_count;
  if (csg_cmp_count > ctx.config.max_dphyp_csg_cmp_pairs) {
    MarkBudgetExceeded("csg_cmp_pairs");
    return;
  }
  TryJoinSubsets(s1, s2);
}

void HypergraphDpSolver::EnumerateCmpRec(NodeSet s1, NodeSet s2,
                                         NodeSet excluded) {
  if (budget_exceeded) {
    return;
  }
  const NodeSet n_mask = hg.Neighborhood(s2, excluded);
  if (n_mask == 0) {
    return;
  }

  {
    NodeSet d = 0;
    do {
      d = (d - n_mask) & n_mask;
      if (d == 0) {
        break;
      }
      if (++subset_visit_count > max_subset_visits) {
        MarkBudgetExceeded("subset_visits");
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

  // ALWAYS recurse on `s2 | D` even when `dp[s2 | D]` is empty (conflict
  // rules may block intermediate subsets while supersets are legal).
  const NodeSet next_excluded = excluded | n_mask;
  {
    NodeSet d = 0;
    do {
      d = (d - n_mask) & n_mask;
      if (d == 0) {
        break;
      }
      if (++subset_visit_count > max_subset_visits) {
        MarkBudgetExceeded("subset_visits");
        return;
      }
      EnumerateCmpRec(s1, s2 | d, next_excluded);
      if (budget_exceeded) {
        return;
      }
    } while (d != n_mask);
  }
}

void HypergraphDpSolver::EmitCsg(NodeSet s1, NodeSet comp_mask,
                                 NodeSet outside_comp) {
  if (budget_exceeded) {
    return;
  }
  const auto it1 = dp.find(s1);
  if (it1 == dp.end() || it1->second.empty()) {
    return;
  }

  const size_t min_v = MinBitIndex(s1);
  const NodeSet x = outside_comp | s1 | (LowerBitsInclusive(min_v) & comp_mask);
  const NodeSet n_mask = hg.Neighborhood(s1, x);
  if (n_mask == 0) {
    return;
  }

  std::vector<size_t> nbr_bits;
  NodeSet tmp = n_mask;
  while (tmp != 0) {
    nbr_bits.push_back(MinBitIndex(tmp));
    tmp &= (tmp - 1);
  }

  for (unsigned long v : std::views::reverse(nbr_bits)) {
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

void HypergraphDpSolver::EnumerateCsgRec(NodeSet s1, NodeSet excluded,
                                         NodeSet comp_mask,
                                         NodeSet outside_comp) {
  if (budget_exceeded) {
    return;
  }
  const NodeSet n_mask = hg.Neighborhood(s1, excluded);
  if (n_mask == 0) {
    return;
  }

  {
    NodeSet d = 0;
    do {
      d = (d - n_mask) & n_mask;
      if (d == 0) {
        break;
      }
      if (++subset_visit_count > max_subset_visits) {
        MarkBudgetExceeded("subset_visits");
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

  const NodeSet next_excluded = excluded | n_mask;
  {
    NodeSet d = 0;
    do {
      d = (d - n_mask) & n_mask;
      if (d == 0) {
        break;
      }
      if (++subset_visit_count > max_subset_visits) {
        MarkBudgetExceeded("subset_visits");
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

void HypergraphDpSolver::ClearNonLeafDpForComponent(NodeSet comp_mask) {
  for (auto it = dp.begin(); it != dp.end();) {
    if (IsSubset(it->first, comp_mask) && PopCount(it->first) > 1) {
      it = dp.erase(it);
    } else {
      ++it;
    }
  }
}

double HypergraphDpSolver::QuickEstimateGooPairCost(
    const DpPlanEntry& left, const DpPlanEntry& right,
    const ApplicableSplit& split) const {
  bool any_equi = false;
  bool any_null_safe = false;
  auto cond_exprs = hg.CollectSplitPredicates(
      split, left.mask, right.mask, left.visible_leaves, right.visible_leaves,
      &any_equi, &any_null_safe);
  auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));
  const LogicalColumnStatMap combined_stats =
      CollectVisibleStats(hg, left.visible_leaves | right.visible_leaves);

  JoinCostContext jctx;
  jctx.catalog = ctx.catalog;
  jctx.snapshot_read_ts = ctx.snapshot_read_ts;
  jctx.work_mem_bytes = ctx.config.work_mem_bytes;
  jctx.max_parallel_workers = ctx.config.max_parallel_workers;
  jctx.left_width_bytes = left.row_width_bytes;
  jctx.right_width_bytes = right.row_width_bytes;
  jctx.left_parallel_eligible = left.parallel_eligible;
  jctx.right_parallel_eligible = right.parallel_eligible;

  return CostModel::EstimateLogicalJoinBaseline(
             split.join_type, left.est, right.est, combined_cond.get(),
             combined_stats, any_equi, ctx.config, any_null_safe, &jctx,
             SelectivityConfigFrom(ctx))
      .cost;
}

std::vector<size_t> HypergraphDpSolver::BuildGooLeafOrder(NodeSet comp_mask) {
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
    bool found = false;

    for (size_t i = 0; i < active.size(); ++i) {
      for (size_t j = i + 1; j < active.size(); ++j) {
        const NodeSet si = active[i].mask;
        const NodeSet sj = active[j].mask;

        const ApplicableSplit fwd = hg.FindApplicableEdges(si, sj);
        if (fwd.valid) {
          const double c = QuickEstimateGooPairCost(
              pool[active[i].plan_idx], pool[active[j].plan_idx], fwd);
          if (c < best_cost) {
            best_cost = c;
            best_i = i;
            best_j = j;
            best_rev = false;
            best_split = fwd;
            found = true;
          }
        }

        if (!fwd.valid || !IsSymmetricJoin(fwd.join_type)) {
          const ApplicableSplit rev = hg.FindApplicableEdges(sj, si);
          if (rev.valid) {
            const double c = QuickEstimateGooPairCost(
                pool[active[j].plan_idx], pool[active[i].plan_idx], rev);
            if (c < best_cost) {
              best_cost = c;
              best_i = i;
              best_j = j;
              best_rev = true;
              best_split = rev;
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

    bool any_equi = false;
    bool any_null_safe = false;
    auto cond_exprs = hg.CollectSplitPredicates(
        best_split, l_plan.mask, r_plan.mask, l_plan.visible_leaves,
        r_plan.visible_leaves, &any_equi, &any_null_safe);
    auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));
    const LogicalColumnStatMap combined_stats =
        CollectVisibleStats(hg, l_plan.visible_leaves | r_plan.visible_leaves);
    JoinCostContext jctx;
    jctx.catalog = ctx.catalog;
    jctx.snapshot_read_ts = ctx.snapshot_read_ts;
    jctx.work_mem_bytes = ctx.config.work_mem_bytes;
    jctx.max_parallel_workers = ctx.config.max_parallel_workers;
    jctx.left_width_bytes = l_plan.row_width_bytes;
    jctx.right_width_bytes = r_plan.row_width_bytes;
    jctx.left_parallel_eligible = l_plan.parallel_eligible;
    jctx.right_parallel_eligible = r_plan.parallel_eligible;
    const CostEstimate est = CostModel::EstimateLogicalJoinBaseline(
        best_split.join_type, l_plan.est, r_plan.est, combined_cond.get(),
        combined_stats, any_equi, ctx.config, any_null_safe, &jctx,
        SelectivityConfigFrom(ctx));

    DpPlanEntry combined;
    combined.mask = active[l_pos].mask | active[r_pos].mask;
    combined.is_leaf = false;
    combined.join_type = best_split.join_type;
    combined.est = est;
    if (best_split.join_type == JoinType::SEMI ||
        best_split.join_type == JoinType::ANTI) {
      combined.visible_leaves = l_plan.visible_leaves;
      combined.row_width_bytes = l_plan.row_width_bytes;
    } else {
      combined.visible_leaves = l_plan.visible_leaves | r_plan.visible_leaves;
      combined.row_width_bytes =
          std::max(CostModel::kTupleHeaderOverheadBytes,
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

    active.erase(active.begin() + static_cast<ptrdiff_t>(best_j));
    active.erase(active.begin() + static_cast<ptrdiff_t>(best_i));
    active.push_back(std::move(merged));
  }

  if (!deadlock && active.size() == 1) {
    return active[0].leaf_order;
  }

  std::vector<size_t> ast_order;
  for (size_t lid : hg.ast_leaf_order) {
    if ((comp_mask & SingleBit(lid)) != 0) {
      ast_order.push_back(lid);
    }
  }
  return ast_order;
}

void HypergraphDpSolver::RunLinearizedDp(const std::vector<size_t>& order,
                                         NodeSet comp_mask) {
  ClearNonLeafDpForComponent(comp_mask);
  const size_t k = order.size();
  if (k <= 1) {
    return;
  }

  std::vector<std::vector<NodeSet>> interval_mask(k,
                                                  std::vector<NodeSet>(k, 0));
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

// Solves `comp_mask` and returns the full winning Pareto frontier
// `dp[comp_mask]`.
const std::vector<size_t>& HypergraphDpSolver::SolveComponent(
    NodeSet comp_mask) {
  const size_t k = PopCount(comp_mask);
  assert(k >= 1);
  if (k == 1) {
    return dp[comp_mask];
  }

  if (k <= kMaxDphypNodes) {
    budget_exceeded = false;
    subset_visit_count = 0;
    max_subset_visits = std::max<uint64_t>(
        256, uint64_t{ctx.config.max_dphyp_csg_cmp_pairs} * 16);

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
        return it->second;
      }
    }
  }

  // Fallback: GOO + Linearized DP (`O(n^3)`).
  used_fallback = true;
  RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::JOIN_GOO_FALLBACK,
                    static_cast<int64_t>(k), budget_exceeded ? 1 : 0,
                    static_cast<int64_t>(csg_cmp_count));
  RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "join_order_goo_fallback",
                      KV("component_size", k),
                      KV("max_dphyp_nodes", kMaxDphypNodes),
                      KV("budget_exceeded", budget_exceeded),
                      KV("csg_cmp_count", csg_cmp_count));

  ClearNonLeafDpForComponent(comp_mask);
  const std::vector<size_t> goo_order = BuildGooLeafOrder(comp_mask);
  RunLinearizedDp(goo_order, comp_mask);

  auto it = dp.find(comp_mask);
  if (it == dp.end() || it->second.empty()) {
    // GOO leaf ordering could not satisfy all CD-C conflict rules; fall back
    // to the user's original AST leaf order so every legal plan still builds.
    RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::JOIN_AST_FALLBACK,
                      static_cast<int64_t>(k));
    RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "join_order_ast_fallback",
                        KV("component_size", k));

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
  return it->second;
}

}  // namespace rocksql::join_order_detail

namespace rocksql {
namespace {

using join_order_detail::BuildInterestingOrderCatalog;
using join_order_detail::DpPlanEntry;
using join_order_detail::HypergraphDpSolver;
using join_order_detail::InterestingOrderCatalog;
using join_order_detail::IsInnerOrCrossJoin;
using optimizer_detail::IsHypergraphJoinType;
using optimizer_detail::JoinHypergraph;
using optimizer_detail::NodeSet;

// Forward declaration for mutual recursion across optimization barriers.
std::unique_ptr<LogicalPlanNode> OptimizeNode(
    std::unique_ptr<LogicalPlanNode> node, const OrderSpec& required_order,
    const OptimizerContext& ctx);

// =============================================================================
// Pure Logical Plan Reconstruction
// =============================================================================

std::unique_ptr<LogicalPlanNode> BuildLogicalPlanFromDp(
    size_t plan_idx, const HypergraphDpSolver& solver, JoinHypergraph* hg) {
  const std::vector<DpPlanEntry>& pool = solver.pool;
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
      BuildLogicalPlanFromDp(static_cast<size_t>(e.left_idx), solver, hg);
  auto right_node =
      BuildLogicalPlanFromDp(static_cast<size_t>(e.right_idx), solver, hg);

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
    std::unique_ptr<LogicalPlanNode> root, const OrderSpec& required_order,
    const OptimizerContext& ctx) {
  const optimizer_detail::OptimizeBarrierFn barrier_fn =
      [&ctx](std::unique_ptr<LogicalPlanNode> sub) {
        return OptimizeNode(std::move(sub), OrderSpec{}, ctx);
      };

  JoinHypergraph hg = JoinHypergraph::Build(std::move(root), barrier_fn, ctx);
  if (hg.leaves.empty()) {
    return nullptr;
  }
  if (hg.leaves.size() == 1) {
    return std::move(hg.leaves[0].node);
  }

  const InterestingOrderCatalog order_cat =
      BuildInterestingOrderCatalog(hg, required_order);

  HypergraphDpSolver solver{hg, order_cat, ctx, {}, {}, 0, 0, 0, false, false};
  solver.SeedLeaves();

  const std::vector<NodeSet> components = hg.ConnectedComponents();
  std::vector<size_t> comp_roots;
  comp_roots.reserve(components.size());

  for (NodeSet comp_mask : components) {
    const std::vector<size_t>& frontier = solver.SolveComponent(comp_mask);
    size_t picked = frontier[0];

    // When there is a single connected component and a top-down
    // `required_order`, score every Pareto entry INCLUDING any downstream
    // `Sort` cost required if it does not satisfy `required_order`!
    if (components.size() == 1 && !required_order.Empty()) {
      double best_eff_cost = std::numeric_limits<double>::infinity();
      for (size_t idx : frontier) {
        const DpPlanEntry& cand = solver.pool[idx];
        const bool satisfies = OrderSatisfies(cand.props, required_order);
        const double sort_cost = solver.SortThresholdFor(cand);
        const double eff_cost = satisfies ? cand.est.cost : sort_cost;
        if (eff_cost < best_eff_cost) {
          best_eff_cost = eff_cost;
          picked = idx;
        }
      }
    }

    comp_roots.push_back(picked);
  }

  if (ctx.stats != nullptr) {
    ctx.stats->join_dp_csg_cmp_pairs += solver.csg_cmp_count;
    ctx.stats->join_dp_used_fallback =
        ctx.stats->join_dp_used_fallback || solver.used_fallback;
  }

  if (comp_roots.size() == 1) {
    return BuildLogicalPlanFromDp(comp_roots[0], solver, &hg);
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

  auto combined_plan = BuildLogicalPlanFromDp(comp_roots[0], solver, &hg);
  for (size_t i = 1; i < comp_roots.size(); ++i) {
    auto next_plan = BuildLogicalPlanFromDp(comp_roots[i], solver, &hg);
    combined_plan = std::make_unique<LogicalJoin>(JoinType::CROSS, nullptr,
                                                  std::move(combined_plan),
                                                  std::move(next_plan));
  }
  return combined_plan;
}

// =============================================================================
// Top-Down Plan Tree Traversal (Propagating `required_order`)
// =============================================================================

std::unique_ptr<LogicalPlanNode> OptimizeNode(
    std::unique_ptr<LogicalPlanNode> node, const OrderSpec& required_order,
    const OptimizerContext& ctx) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::VALUES:
      return node;

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2) {
        if (anc.children[0] != nullptr) {
          const std::vector<ColumnBinding> orig_bindings =
              anc.children[0]->bindings;
          const std::vector<ColumnSchema> orig_schema = anc.children[0]->schema;
          anc.children[0] =
              OptimizeNode(std::move(anc.children[0]), OrderSpec{}, ctx);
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
                std::move(proj_exprs), orig_schema, std::move(anc.children[0]),
                AllocateTableIndex());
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
                SelectivityConfigFrom(ctx));
            scoped_ctes.cte_producers[anc.cte_id] =
                CteProducerProperties{prod_deriver.Derive(*anc.children[0]),
                                      anc.children[0]->bindings};
          }
          OptimizerContext cons_ctx = ctx;
          cons_ctx.cte_props = &scoped_ctes;
          cons_ctx.logical_props = nullptr;
          anc.children[1] = OptimizeNode(std::move(anc.children[1]),
                                         required_order, cons_ctx);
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

        const std::vector<ColumnBinding> orig_bindings = child->bindings;
        const std::vector<ColumnSchema> orig_schema = child->schema;

        child = OptimizeNode(std::move(child), OrderSpec{}, branch_ctx);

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

        if (node->kind == LogicalPlanKind::RECURSIVE_UNION && idx == 0 &&
            child != nullptr) {
          const auto& ru = static_cast<const LogicalRecursiveUnion&>(*node);
          if (ctx.cte_props != nullptr) {
            scoped_rec_ctes = *ctx.cte_props;
          }
          LogicalPropertyDeriver anc_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                             ctx.cte_props,
                                             SelectivityConfigFrom(ctx));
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
        return OptimizeJoinHypergraphRegion(std::move(node), required_order,
                                            ctx);
      }

      join.children[0] =
          OptimizeNode(std::move(join.children[0]), OrderSpec{}, ctx);
      join.children[1] =
          OptimizeNode(std::move(join.children[1]), OrderSpec{}, ctx);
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
        dj.children[0] =
            OptimizeNode(std::move(dj.children[0]), OrderSpec{}, ctx);
        dj.children[1] =
            OptimizeNode(std::move(dj.children[1]), OrderSpec{}, ctx);
        dj.schema = LogicalJoin::JoinOutputSchema(
            dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
            dj.mark_col_name);
        dj.bindings = LogicalJoin::JoinOutputBindings(
            dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
            dj.mark_binding);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return node;
      }

      const OrderSpec child_req =
          MapRequiredOrderThroughSubquery(sub, required_order);
      const std::vector<ColumnBinding> orig_child_bindings =
          sub.children[0]->bindings;
      sub.children[0] =
          OptimizeNode(std::move(sub.children[0]), child_req, ctx);

      const auto& new_child_bindings = sub.children[0]->bindings;
      if (orig_child_bindings != new_child_bindings &&
          orig_child_bindings.size() == sub.bindings.size() &&
          new_child_bindings.size() == sub.bindings.size()) {
        ankerl::unordered_dense::map<ColumnBinding, size_t> orig_pos;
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

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (!sort.children.empty() && sort.children[0] != nullptr) {
        OrderSpec child_req;
        if (auto spec = OrderSpecFromOrderByItems(sort.order_by);
            spec.has_value()) {
          child_req = std::move(*spec);
        }
        sort.children[0] =
            OptimizeNode(std::move(sort.children[0]), child_req, ctx);
        sort.schema = sort.children[0]->schema;
        sort.bindings = sort.children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        const OrderSpec child_req =
            BuildDistinctRequiredOrder(node->bindings, required_order);
        node->children[0] =
            OptimizeNode(std::move(node->children[0]), child_req, ctx);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::LOCK_ROWS: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] =
            OptimizeNode(std::move(node->children[0]), required_order, ctx);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::GAPFILL: {
      auto& gf = static_cast<LogicalGapfill&>(*node);
      if (!gf.children.empty() && gf.children[0] != nullptr) {
        gf.children[0] =
            OptimizeNode(std::move(gf.children[0]), OrderSpec{}, ctx);
        const size_t fill_count = gf.fill_specs.size();
        const size_t old_prefix = (gf.schema.size() >= fill_count)
                                      ? (gf.schema.size() - fill_count)
                                      : 0;
        std::vector<ColumnSchema> new_schema = gf.children[0]->schema;
        std::vector<ColumnBinding> new_bindings = gf.children[0]->bindings;
        for (size_t i = old_prefix; i < gf.schema.size(); ++i) {
          new_schema.push_back(std::move(gf.schema[i]));
        }
        for (size_t i = old_prefix; i < gf.bindings.size(); ++i) {
          new_bindings.push_back(gf.bindings[i]);
        }
        gf.schema = std::move(new_schema);
        gf.bindings = std::move(new_bindings);
      }
      return node;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (!win.children.empty() && win.children[0] != nullptr) {
        const OrderSpec child_req = BuildWindowRequiredOrder(
            win.table_index, win.partition_by, win.order_by, required_order);
        win.children[0] =
            OptimizeNode(std::move(win.children[0]), child_req, ctx);
        const size_t win_count = win.windows.size();
        const size_t old_prefix = (win.schema.size() >= win_count)
                                      ? (win.schema.size() - win_count)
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

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(*node);
      if (!ptn.children.empty() && ptn.children[0] != nullptr) {
        const OrderSpec child_req =
            !ptn.partition_by.empty()
                ? BuildWindowRequiredOrder(ptn.table_index, ptn.partition_by,
                                           ptn.order_by, required_order)
                : OrderSpec{};
        ptn.children[0] =
            OptimizeNode(std::move(ptn.children[0]), child_req, ctx);
        if (!ptn.schema.empty() && !ptn.bindings.empty()) {
          ColumnSchema rank_sch = ptn.schema.back();
          ColumnBinding rank_b = ptn.bindings.back();
          ptn.schema = ptn.children[0]->schema;
          ptn.bindings = ptn.children[0]->bindings;
          ptn.schema.push_back(std::move(rank_sch));
          ptn.bindings.push_back(rank_b);
        }
      }
      return node;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        const OrderSpec child_req =
            MapRequiredOrderThroughProjection(proj, required_order);
        proj.children[0] =
            OptimizeNode(std::move(proj.children[0]), child_req, ctx);
      }
      return node;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        const OrderSpec child_req =
            BuildGroupByRequiredOrder(agg, required_order);
        agg.children[0] =
            OptimizeNode(std::move(agg.children[0]), child_req, ctx);
      }
      return node;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] =
            OptimizeNode(std::move(node->children[0]), OrderSpec{}, ctx);
      }
      return node;
    }
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> ReorderJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  return OptimizeNode(std::move(plan), OrderSpec{}, ctx);
}

}  // namespace rocksql
