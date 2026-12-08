#pragma once

// =============================================================================
// optimizer/join_hypergraph.hpp — Join Hypergraph & Moerkotte–Neumann CD-C
// =============================================================================
//
// Builds a sound join hypergraph over maximal contiguous subtrees of
// `LogicalJoin` operators spanning `{INNER, CROSS, LEFT, RIGHT, FULL, SEMI,
// ANTI}` (normalizing `RIGHT` internally to flipped `LEFT` while tagging
// `originally_right_join` for lossless plan reconstruction).
//
// Core Guarantees (Moerkotte & Neumann 2013 — CD-C Conflict Detection):
//   - Computes exact Syntactic Eligibility Sets (`ses`), Total Eligibility
//     Sets (`tes`), hyperedge endpoints `(left_endpoint, right_endpoint)`, and
//     pairwise `ConflictRule`s (`from -> to`) using syntactic 3VL null
//     rejection (`RejectsNulls`), degenerate predicate guards, and strict
//     `VOLATILE` / `SUBQUERY` / `MayRaiseRuntimeError` isolation.
//   - Restricts `InnerEcGroup` transitive equality cliques strictly to pure,
//     conflict-free `INNER` edges so EC edges can never bypass outer/semi/anti
//     or unsafe-expression conflict rules.
//   - Guarantees `1 <= leaves.size() <= 64` via recursive barrier splitting and
//     uses UB-free `uint64_t` bitset helpers across `[0 .. 63]`.
// =============================================================================

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/equivalence_class.hpp"
#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql::optimizer_detail {

// -----------------------------------------------------------------------------
// Bitset Primitives (`uint64_t`, UB-Free for All `0 <= i < 64`)
// -----------------------------------------------------------------------------

using NodeSet = uint64_t;
inline constexpr size_t kMaxHypergraphNodes = 64;

[[nodiscard]] inline constexpr NodeSet SingleBit(size_t i) noexcept {
  assert(i < kMaxHypergraphNodes);
  return NodeSet{1} << i;
}

[[nodiscard]] inline constexpr NodeSet FullNodeMask(size_t n) noexcept {
  if (n == 0) {
    return 0;
  }
  if (n >= kMaxHypergraphNodes) {
    return ~NodeSet{0};
  }
  return (NodeSet{1} << n) - 1;
}

// Returns bitmask `{0, 1, ..., i}` (`B_i` in DPhyp) without shifting by 64.
[[nodiscard]] inline constexpr NodeSet LowerBitsInclusive(size_t i) noexcept {
  assert(i < kMaxHypergraphNodes);
  return (~NodeSet{0}) >> (63 - i);
}

[[nodiscard]] inline constexpr bool IsSubset(NodeSet sub,
                                             NodeSet sup) noexcept {
  return (sub & sup) == sub;
}

[[nodiscard]] inline size_t MinBitIndex(NodeSet s) noexcept {
  assert(s != 0);
  return static_cast<size_t>(std::countr_zero(s));
}

[[nodiscard]] inline size_t PopCount(NodeSet s) noexcept {
  return static_cast<size_t>(std::popcount(s));
}

// -----------------------------------------------------------------------------
// Moerkotte–Neumann Algebraic Reorderability Predicates (MN13 Tables 2–4)
// -----------------------------------------------------------------------------
//
// Operates on normalized join types (`INNER`, `CROSS`, `LEFT`, `FULL`, `SEMI`,
// `ANTI` — `RIGHT` is normalized to flipped `LEFT` prior to invocation).
//
//   - `IsJoinAssociative(op1, op2, rej_op1_middle, rej_op2_middle)`:
//       `(e1 op1 e2) op2 e3 == e1 op1 (e2 op2 e3)`
//   - `IsJoinLeftAsscom(op1, op2, rej_op1_left, rej_op2_left)`:
//       `(e1 op1 e2) op2 e3 == (e1 op2 e3) op1 e2`
//   - `IsJoinRightAsscom(op_upper, op_lower, rej_upper_right, rej_lower_right)`:
//       `e1 op_upper (e2 op_lower e3) == e2 op_lower (e1 op_upper e3)`

[[nodiscard]] bool IsJoinAssociative(JoinType op1, JoinType op2,
                                     bool rej_op1_middle,
                                     bool rej_op2_middle) noexcept;

[[nodiscard]] bool IsJoinLeftAsscom(JoinType op1, JoinType op2,
                                    bool rej_op1_left,
                                    bool rej_op2_left) noexcept;

[[nodiscard]] bool IsJoinRightAsscom(JoinType op_upper, JoinType op_lower,
                                     bool rej_upper_right,
                                     bool rej_lower_right) noexcept;

// Returns true iff `jt` is part of the hypergraph-reorderable join alphabet.
[[nodiscard]] bool IsHypergraphJoinType(JoinType jt) noexcept;

// -----------------------------------------------------------------------------
// Hypergraph Data Structures
// -----------------------------------------------------------------------------

// Conflict rule `from -> to`: whenever a combined join subset `U = S1 | S2`
// intersects `from` (`(U & from) != 0`), it must contain all of `to`
// (`IsSubset(to, U)`).
struct ConflictRule {
  NodeSet from = 0;
  NodeSet to = 0;
};

struct HyperLeaf {
  std::unique_ptr<LogicalPlanNode> node;
  ankerl::unordered_dense::set<ColumnBinding> bindings;
  CostEstimate est;
  LogicalColumnStatMap stat_map;
  double row_width_bytes = 64.0;
  bool parallel_eligible = false;
  // True iff this leaf is a `LogicalGet` or `LogicalIndexScan` (with optional
  // non-volatile `LogicalFilter`) eligible to receive a Runtime Filter probe.
  bool rf_eligible = false;
  double base_scan_cost = 0.0;
};

struct EcOriginalEdge {
  size_t class_id = 0;
  size_t leaf_a = 0;
  size_t leaf_b = 0;
  std::unique_ptr<BoundExpr> expr;
};

// Equivalence-class transitive clique scoped strictly to a contiguous pure,
// conflict-free `INNER` sub-region (never crossing outer/semi/anti or unsafe
// expression boundaries).
struct InnerEcGroup {
  NodeSet member_leaves = 0;
  EquivalenceClassSet ec_set;
  std::vector<EcOriginalEdge> original_edges;
  ankerl::unordered_dense::map<ColumnBinding, size_t> binding_to_leaf;
};

struct HyperEdge {
  size_t id = 0;
  // Normalized join type (`RIGHT` is stored as `LEFT` with
  // `originally_right_join = true`).
  JoinType join_type = JoinType::INNER;
  bool originally_right_join = false;

  // Non-EC-absorbed predicates belonging to this operator. For pure inner edges
  // absorbed into an `InnerEcGroup`, direct same-type column equalities move to
  // `ec_groups[inner_ec_group_id]` while any residual conjuncts remain here.
  std::vector<std::unique_ptr<BoundExpr>> predicates;

  // Subtree leaf masks in the original AST (after `RIGHT -> LEFT` swap).
  NodeSet left_subtree = 0;
  NodeSet right_subtree = 0;

  // Syntactic & Total Eligibility Sets computed over ALL original conjuncts
  // before any EC absorption.
  NodeSet ses = 0;
  NodeSet tes = 0;

  // Non-empty disjoint hyperedge endpoints (`left_endpoint <= left_subtree`,
  // `right_endpoint <= right_subtree`).
  NodeSet left_endpoint = 0;
  NodeSet right_endpoint = 0;

  std::vector<ConflictRule> conflict_rules;
  bool is_degenerate = false;
  bool has_unsafe_expr = false;
  bool has_unsafe_descendant = false;
  // True when any conjunct on this edge references 0 leaves (constant/param) or
  // unmapped outer bindings (e.g. correlated reference), or when a descendant
  // carries a pinned/non-empty-degenerate predicate that must remain atomic.
  bool has_pinned_conjunct = false;
  bool has_pinned_descendant = false;
  bool has_non_inner_descendant = false;
  // True for pure, conflict-free `INNER` edges whose non-EC residual conjuncts
  // may fire symmetrically across any split `(s1, s2)` uniting `tes` (and
  // whose empty-predicate originals are skipped once represented by `ec_groups`
  // or split per-conjunct edges).
  bool is_pure_inner_free = false;
  int inner_ec_group_id = -1;
};

// Result of validating which hyperedges and pure inner EC groups fire across a
// proposed split `(s1, s2)` (where `s1` is the left/preserved input and `s2` is
// the right/nullable/filter input).
struct ApplicableSplit {
  bool valid = false;
  JoinType join_type = JoinType::INNER;
  bool originally_right_join = false;
  std::vector<size_t> edge_ids;
  std::vector<int> ec_group_ids;
  bool touches_both = false;
};

// Callback used when encountering hard barriers or `> 64`-leaf subtrees so
// sub-regions are recursively optimized before becoming opaque hypergraph
// leaves.
using OptimizeBarrierFn = std::function<std::unique_ptr<LogicalPlanNode>(
    std::unique_ptr<LogicalPlanNode>)>;

struct JoinHypergraph {
  std::vector<HyperLeaf> leaves;
  ankerl::unordered_dense::map<ColumnBinding, size_t> binding_to_leaf;
  std::vector<HyperEdge> edges;
  std::vector<InnerEcGroup> ec_groups;

  // In-order traversal of the original AST leaf indices (`0 .. n - 1`).
  // Mathematically guaranteed to admit at least one conflict-valid contiguous
  // interval parenthesization for Linearized DP fallback.
  std::vector<size_t> ast_leaf_order;

  // Extracts a sound join hypergraph rooted at `root` (caller guarantees `root`
  // is a `LogicalJoin` of a hypergraph-eligible type). Subtrees exceeding
  // `kMaxHypergraphNodes (64)` leaves or non-hypergraph barriers are optimized
  // via `optimize_barrier_fn` and folded into opaque leaves.
  [[nodiscard]] static JoinHypergraph Build(
      std::unique_ptr<LogicalPlanNode> root,
      const OptimizeBarrierFn& optimize_barrier_fn,
      const OptimizerContext& ctx);

  // Validates whether `(s1, s2)` (`s1 & s2 == 0`, both non-empty) can legally
  // be joined in orientation `(left = s1, right = s2)` under all CD-C conflict
  // rules and strict non-inner isolation.
  [[nodiscard]] ApplicableSplit FindApplicableEdges(NodeSet s1,
                                                    NodeSet s2) const;

  // Returns undirected hyperedge-connected components partitioning
  // `FullNodeMask(leaves.size())` (retaining `CROSS` and degenerate edges in
  // the component graph so `(A CROSS C) FULL B` remains one component).
  [[nodiscard]] std::vector<NodeSet> ConnectedComponents() const;

  // Returns the DPhyp hyperedge neighborhood mask `N(s, excluded)`: the union
  // of `SingleBit(MinBitIndex(other_endpoint))` over all hyperedges (both
  // directions) and pure inner EC cliques bridging `s` to `~(s | excluded)`.
  [[nodiscard]] NodeSet Neighborhood(NodeSet s, NodeSet excluded) const;

  // Clones all predicates fired by a validated `split` over `(s1, s2)` (at most
  // one canonical equality per spanning `InnerEcGroup` equivalence class,
  // preferring surviving `visible_s1` / `visible_s2` bindings).
  [[nodiscard]] std::vector<std::unique_ptr<BoundExpr>> CollectSplitPredicates(
      const ApplicableSplit& split, NodeSet s1, NodeSet s2,
      NodeSet visible_s1, NodeSet visible_s2, bool* out_has_equi,
      bool* out_has_null_safe_equi) const;
};

}  // namespace rocksql::optimizer_detail
