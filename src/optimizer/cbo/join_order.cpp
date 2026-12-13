// =============================================================================
// optimizer/join_order.cpp — DPhyp Hypergraph Join Ordering, Property-Aware
//                            Pareto DP & GOO + Linearized DP Fallback
// =============================================================================
//
// Optimizes maximal join hypergraph regions spanning `INNER`, `CROSS`, `LEFT`,
// `RIGHT` (internally normalized to flipped `LEFT` with lossless `RIGHT`
// reconstruction), `FULL`, `SEMI`, and `ANTI` joins using Moerkotte–Neumann
// CD-C conflict rules (`src/optimizer/join_hypergraph.{hpp,cpp}`):
//
//   - Connected Components: partitions leaves using ALL hyperedges (including
//     `CROSS` and degenerate edges so `(A CROSS C) FULL B` stays one connected
//     component), combining truly disconnected components smallest-first via
//     `CROSS JOIN`.
//   - Exact DPhyp (`n <= kMaxDphypNodes = 20`) over sparse hash-map Pareto
//     frontiers `dp[mask]` (`<= kMaxParetoPlansPerSubset = 6` plans per subset:
//     globally cheapest entry at `dp[mask][0]` plus up to 5 non-dominated
//     ordered entries pruned strictly against `CostModel::EstimateSortCost`).
//   - Multi-Column Interesting Orders (`<= kMaxInterestingOrders = 16`):
//     top-down `required_order` from `Sort` / `Aggregate` / `Distinct` /
//     `Window` (mapped through `Projection` / `Subquery`) plus composite and
//     leading equi-join keys. Each DP entry tracks a bitmask of ALL satisfied
//     interesting orders so a 1-column order never prunes a 2-column composite
//     order.
//   - Base Leaf Access-Path Seeding: evaluates PK-ordered `SeqScan` alongside
//     order-providing `FORWARD`/`BACKWARD` `IndexScan`s via zero-allocation
//     `StorageAccessPath` costing, competing `HashJoin`, `MergeJoin`, `INLJ`,
//     and `NestedLoopJoin`, and emits strictly pure logical IR (`LogicalGet`,
//     `LogicalFilter`, `LogicalJoin`) with zero physical hints for
//     `PhysicalOptimizer` to lower holistically.
//   - Graceful Fallback (`n > 20` or `csg_cmp_count > max_dphyp_csg_cmp_pairs`):
//     runs GOO (Greedy Operator Ordering) + Linearized DP (`O(n^3)`) reusing
//     the exact same Pareto frontier and CD-C conflict validator.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/flight_recorder.hpp"
#include "common/logging.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/join_hypergraph.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"

namespace rocksql {
namespace {

using optimizer_detail::ApplicableSplit;
using optimizer_detail::ExprHasVolatileOrSubquery;
using optimizer_detail::HyperEdge;
using optimizer_detail::HyperLeaf;
using optimizer_detail::InnerEcGroup;
using optimizer_detail::IsHypergraphJoinType;
using optimizer_detail::IsSubset;
using optimizer_detail::JoinHypergraph;
using optimizer_detail::LowerBitsInclusive;
using optimizer_detail::MinBitIndex;
using optimizer_detail::NodeSet;
using optimizer_detail::PopCount;
using optimizer_detail::SingleBit;

constexpr size_t kMaxDphypNodes = 20;
constexpr size_t kMaxInterestingOrders = 16;
constexpr size_t kMaxParetoPlansPerSubset = 6;

inline bool IsInnerOrCrossJoin(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS;
}

inline bool IsSymmetricJoin(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS || jt == JoinType::FULL;
}

// Forward declaration for mutual recursion across optimization barriers.
std::unique_ptr<LogicalPlanNode> OptimizeNode(
    std::unique_ptr<LogicalPlanNode> node, const OrderSpec& required_order,
    const OptimizerContext& ctx);

// =============================================================================
// Multi-Column Interesting Order Catalog
// =============================================================================

struct InterestingOrderCatalog {
  std::vector<OrderSpec> orders;
  bool has_parent_required = false;
  bool any_desc_requested = false;
  // Pure-inner equivalence classes across the region (NEVER crossing outer /
  // semi / anti boundaries) used solely to recognize that an inner leaf's
  // ordering on `b.k` can later satisfy an interesting order on `a.k` once
  // joined via `MergeJoin`.
  EquivalenceClassSet pure_inner_ec;

  void AddOrder(OrderSpec spec) {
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
        const bool same_b =
            (a.binding == b.binding) ||
            pure_inner_ec.AreEquivalent(a.binding, b.binding);
        if (!same_b || a.is_desc != b.is_desc ||
            a.nulls_first != b.nulls_first) {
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
  [[nodiscard]] uint32_t ComputeSatisfiedMask(
      const PhysicalProperties& props, bool use_region_ec,
      const JoinHypergraph& hg, NodeSet already_in_mask = 0) const {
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
};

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
        (void)cat.pure_inner_ec.AddColumnEquality(
            first, cls->member_type, first_name, cls->members[j],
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
        pref.keys.assign(required_order.keys.begin(),
                         required_order.keys.begin() +
                             static_cast<ptrdiff_t>(len));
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
    if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
        bin.right == nullptr ||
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

OrderSpec BuildOrderSpecFromKeyExprs(
    const std::vector<std::unique_ptr<BoundExpr>>& keys,
    const std::vector<size_t>& perm, bool is_desc) {
  OrderSpec spec;
  spec.keys.reserve(perm.size());
  for (size_t idx : perm) {
    const BoundExpr* expr = keys[idx].get();
    if (expr == nullptr || expr->kind != BoundExprKind::COLUMN_REF) {
      return {};  // Non-column join expression requires explicit Sort.
    }
    const auto& cref = static_cast<const BoundColumnRefExpr&>(*expr);
    if (!cref.binding.IsValid()) {
      return {};
    }
    spec.keys.push_back(OrderKey{cref.binding, is_desc,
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
  const bool eligible_join =
      (join_type == JoinType::INNER) ||
      (join_type == JoinType::SEMI) ||
      (join_type == JoinType::ANTI && left_is_build) ||
      (join_type == JoinType::LEFT && left_is_build);
  if (!eligible_join || probe_entry.rf_traceable_leaves.empty() ||
      build_entry.est.rows <= 0.0 ||
      probe_entry.est.rows < kRfMinProbeRows) {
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
    if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
        bin.right == nullptr) {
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
    const double rf_sel = std::clamp(
        build_ndv / std::max(1.0, probe_ndv), kRfMinSelectivity, 1.0);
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

// =============================================================================
// Component Solver: Property-Aware Pareto DPhyp + GOO & Linearized DP Fallback
// =============================================================================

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

  // Inserts `cand` into `dp[cand.mask]` enforcing exact Pareto dominance and
  // cross-order sort pruning (`<= kMaxParetoPlansPerSubset`).
  void InsertParetoPlan(DpPlanEntry cand) {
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
  void SeedLeaves() {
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

      if (ext.get != nullptr && ext.get->table != nullptr &&
          ext.get->table->HasReadyColumnarReplica() &&
          ctx.config.toggles.enable_columnar_scan) {
        const LogicalGet& get = *ext.get;
        const TableCatalogEntry& tbl = *get.table;
        const LiveTableStatsView live_stats =
            ctx.catalog ? ctx.catalog.GetLiveTableStats(tbl.table_id)
                        : LiveTableStatsView{};
        const std::shared_ptr<const TableStats>& tbl_stats = live_stats.base;
        const double base_rows =
            (tbl_stats != nullptr)
                ? std::max(1.0, static_cast<double>(
                                    live_stats.EffectiveRowCount()))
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

        const double row_cost = seed_seq_variant(StorageFormat::ROW_ROCKSDB);
        const double col_cost = seed_seq_variant(StorageFormat::COLUMNAR_PAX);
        winning_seq_cost = std::min(row_cost, col_cost);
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
        candidate_indexes.push_back(std::nullopt);  // Primary Key
      }
      for (const IndexCatalogEntry& idx : tbl.indexes) {
        // Strictly enforce MVCC index visibility (`created_commit_ts <=
        // snapshot_read_ts`).
        if (idx.created_commit_ts <= ctx.snapshot_read_ts) {
          candidate_indexes.push_back(idx);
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
              cand_props =
                  PropagateFilterProperties(cand_props, ext.filter_pred);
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
            const std::shared_ptr<const TableStats>& tbl_stats =
                live_stats.base;
            const double base_rows =
                (tbl_stats != nullptr)
                    ? std::max(1.0,
                               static_cast<double>(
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
                  scan_rows,
                  static_cast<double>(cand_opt->spec.ranges.size()));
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
  void ApplySplitOrientation(NodeSet s1, NodeSet s2,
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
    const NodeSet out_vis = (split.join_type == JoinType::SEMI ||
                             split.join_type == JoinType::ANTI)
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
    if (any_equi && !any_null_safe_equi &&
        ctx.config.toggles.enable_mergejoin &&
        split.join_type != JoinType::CROSS) {
      ExtractMergeJoinKeys(cond_exprs, hg, left_vis, right_vis,
                           &merge_left_keys, &merge_right_keys);
    }

    // Retain cloned conjuncts for Runtime Filter analysis before combining
    // `cond_exprs` into `combined_cond`.
    std::vector<std::unique_ptr<BoundExpr>> rf_cond_exprs;
    if (any_equi && ctx.config.toggles.enable_runtime_filter &&
        split.join_type != JoinType::CROSS &&
        split.join_type != JoinType::FULL) {
      rf_cond_exprs = CloneExprList(cond_exprs);
    }

    auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));
    const LogicalColumnStatMap combined_stats =
        CollectVisibleStats(hg, left_vis | right_vis);
    const bool unsafe_cond =
        CostModel::ExprHasUnsafeParallel(combined_cond.get());

    const CostEstimate card_probe = CostModel::EstimateLogicalJoinStep(
        split.join_type, pool[l_best_idx].est, pool[r_best_idx].est,
        combined_cond.get(), combined_stats, /*is_hash_join=*/true,
        ctx.config.cost, SelectivityConfigFrom(ctx));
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
      join_ctx.right_parallel_eligible =
          !unsafe_cond && r_best.parallel_eligible;

      // Test eligible build orientations so RF pruning benefit can guide
      // Build/Probe selection (e.g. picking a selective dimension as Build to
      // Bloom-prune a large fact scan on Probe).
      std::vector<std::optional<bool>> orient_candidates;
      if (split.join_type == JoinType::SEMI ||
          split.join_type == JoinType::ANTI ||
          split.join_type == JoinType::INNER ||
          split.join_type == JoinType::LEFT) {
        orient_candidates.push_back(false);
        orient_candidates.push_back(true);
      } else {
        orient_candidates.push_back(std::nullopt);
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
      const bool is_flipped_semi_anti =
          ((split.join_type == JoinType::SEMI ||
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
            const bool match_l =
                merge_left_keys[i]->kind == BoundExprKind::COLUMN_REF &&
                (static_cast<const BoundColumnRefExpr&>(*merge_left_keys[i])
                         .binding == req_k.binding ||
                 order_cat.pure_inner_ec.AreEquivalent(
                     static_cast<const BoundColumnRefExpr&>(*merge_left_keys[i])
                         .binding,
                     req_k.binding));
            const bool match_r =
                merge_right_keys[i]->kind == BoundExprKind::COLUMN_REF &&
                (static_cast<const BoundColumnRefExpr&>(*merge_right_keys[i])
                         .binding == req_k.binding ||
                 order_cat.pure_inner_ec.AreEquivalent(
                     static_cast<const BoundColumnRefExpr&>(
                         *merge_right_keys[i])
                         .binding,
                     req_k.binding));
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
                          ctx.config.max_parallel_workers,
                          lp.parallel_eligible);

            for (size_t ri : right_bucket) {
              const DpPlanEntry& rp = pool[ri];
              const bool r_sorted =
                  can_check_order && OrderSatisfies(rp.props, r_req);
              if (ri != r_best_idx && !r_sorted) {
                continue;
              }
              const CostEstimate r_in =
                  r_sorted
                      ? rp.est
                      : CostModel::EstimateSortCost(
                            rp.est, ctx.config.cost, rp.row_width_bytes,
                            ctx.config.work_mem_bytes,
                            ctx.config.max_parallel_workers,
                            rp.parallel_eligible);

              const CostEstimate mj_est = CostModel::EstimateMergeJoinCost(
                  l_in, r_in, out_rows, ctx.config.cost);

              PhysicalProperties mj_props = PropagateMergeJoinProperties(
                  split.join_type, lp.props, rp.props, perm_l, perm_r,
                  mj_orders);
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
         split.join_type == JoinType::LEFT ||
         split.join_type == JoinType::SEMI ||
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

            DpPlanEntry inlj =
                make_base_entry(li, r_best_idx, DpJoinAlgo::INLJ);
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

            DpPlanEntry inlj =
                make_base_entry(l_best_idx, ri, DpJoinAlgo::INLJ);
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

  // Transitions `budget_exceeded` once per solver invocation and emits a
  // structured diagnostic + Flight Recorder event explaining why exact DPhyp
  // aborted early in favor of GOO + Linearized DP.
  void MarkBudgetExceeded(const char* reason) {
    if (budget_exceeded) {
      return;
    }
    budget_exceeded = true;

    RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::DPHYP_BUDGET_EXCEEDED,
                      static_cast<int64_t>(csg_cmp_count),
                      static_cast<int64_t>(subset_visit_count),
                      static_cast<int64_t>(hg.leaves.size()));
    RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "dphyp_budget_exceeded",
                        KV("reason", reason),
                        KV("csg_cmp_count", csg_cmp_count),
                        KV("subset_visits", subset_visit_count),
                        KV("leaves", hg.leaves.size()));
  }

  void EmitCsgCmp(NodeSet s1, NodeSet s2) {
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

  void EnumerateCmpRec(NodeSet s1, NodeSet s2, NodeSet excluded) {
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

  void ClearNonLeafDpForComponent(NodeSet comp_mask) {
    for (auto it = dp.begin(); it != dp.end();) {
      if (IsSubset(it->first, comp_mask) && PopCount(it->first) > 1) {
        it = dp.erase(it);
      } else {
        ++it;
      }
    }
  }

  double QuickEstimateGooPairCost(const DpPlanEntry& left,
                                  const DpPlanEntry& right,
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
      const LogicalColumnStatMap combined_stats = CollectVisibleStats(
          hg, l_plan.visible_leaves | r_plan.visible_leaves);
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

  void RunLinearizedDp(const std::vector<size_t>& order, NodeSet comp_mask) {
    ClearNonLeafDpForComponent(comp_mask);
    const size_t k = order.size();
    if (k <= 1) {
      return;
    }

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

  // Solves `comp_mask` and returns the full winning Pareto frontier
  // `dp[comp_mask]`.
  const std::vector<size_t>& SolveComponent(NodeSet comp_mask) {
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
};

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
    combined_plan = std::make_unique<LogicalJoin>(
        JoinType::CROSS, nullptr, std::move(combined_plan),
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
                SelectivityConfigFrom(ctx));
            scoped_ctes.cte_producers[anc.cte_id] = CteProducerProperties{
                prod_deriver.Derive(*anc.children[0]),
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

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (!win.children.empty() && win.children[0] != nullptr) {
        const OrderSpec child_req = BuildWindowRequiredOrder(
            win.table_index, win.partition_by, win.order_by, required_order);
        win.children[0] =
            OptimizeNode(std::move(win.children[0]), child_req, ctx);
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
