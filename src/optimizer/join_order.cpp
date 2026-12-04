// =============================================================================
// optimizer/join_order.cpp — Selinger Subset DP & Greedy Join Ordering
// =============================================================================
//
// Optimizes maximal connected subtrees of `INNER` / `CROSS` `LogicalJoin`
// operators while preserving outer joins (`LEFT`, `RIGHT`, `FULL`) and
// semi/anti joins (`SEMI`, `ANTI`) as strict optimization barriers (optimizing
// their left and right subtrees independently):
//
//   - For `2 <= n <= 8` leaf relations: runs subset DP over bitmasks
//     `mask in [1 .. (1 << n) - 1]`. Every split `mask = sub | (mask ^ sub)`
//     combines two sub-plans using `CostModel::EstimateLogicalJoinStep` over
//     all join edges spanned by `(sub, other)`. Connected splits are strictly
//     preferred over Cartesian cross-product splits unless no connected split
//     exists for `mask`.
//   - For `n > 8` leaf relations: runs deterministic greedy pair-merging with
//     the same connectivity preference and cost function.
//   - Stable `ColumnBinding` Identity: because every logical expression refers
//     to columns by `(table_index, column_index)` rather than tuple position,
//     reordering leaves requires ZERO coordinate encoding, ZERO edge decoding,
//     and ZERO parent `Filter` / `Projection` / `Aggregate` / `Sort` /
//     `LockRows` remapping.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "optimizer/cost_model.hpp"
#include "optimizer/equivalence_class.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/selectivity_estimator.hpp"

namespace rocksql {
namespace {

constexpr size_t kMaxDpRelations = 8;

struct JoinEdge {
  std::unique_ptr<BoundExpr> expr;
  std::set<size_t> touched_leaves;
  bool is_equi = false;
};

// Direct same-type cross-leaf equality edge managed by `region_ec` so DP and
// Greedy emit at most ONE canonical equi-join edge per equivalence class per
// split (preventing selectivity squaring and redundant hash-join keys while
// unlocking transitive join edges like `a.k = c.k` from `a.k = b.k, b.k = c.k`).
struct EcOriginalEdge {
  size_t class_id = 0;
  size_t leaf_a = 0;
  size_t leaf_b = 0;
  std::unique_ptr<BoundExpr> expr;
};

struct RegionEcInfo {
  EquivalenceClassSet ec_set;
  std::vector<EcOriginalEdge> original_edges;
  std::unordered_map<ColumnBinding, size_t> binding_to_leaf;
};

// Synthesizes (or clones a preferred original) canonical `col_l = col_r` edge
// for every equivalence class in `ec_info` that spans both `left_leaves` and
// `right_leaves`, emitting AT MOST ONE edge per class.
void AppendSpanningEcEdges(const RegionEcInfo& ec_info,
                           const std::set<size_t>& left_leaves,
                           const std::set<size_t>& right_leaves,
                           std::vector<std::unique_ptr<BoundExpr>>* out_conds,
                           bool* out_any_equi, bool* out_touches_both) {
  for (size_t cid : ec_info.ec_set.ActiveClassIds()) {
    const EquivalenceClass* cls = ec_info.ec_set.GetClass(cid);
    if (cls == nullptr || cls->members.size() < 2) {
      continue;
    }

    // Locate deterministic representative members on `left_leaves` and
    // `right_leaves`.
    std::optional<ColumnBinding> left_rep;
    std::optional<ColumnBinding> right_rep;
    for (const ColumnBinding& b : cls->members) {
      const auto lit = ec_info.binding_to_leaf.find(b);
      if (lit == ec_info.binding_to_leaf.end()) {
        continue;
      }
      if (!left_rep.has_value() && left_leaves.contains(lit->second)) {
        left_rep = b;
      } else if (!right_rep.has_value() && right_leaves.contains(lit->second)) {
        right_rep = b;
      }
    }

    if (!left_rep.has_value() || !right_rep.has_value()) {
      continue;
    }

    *out_touches_both = true;
    *out_any_equi = true;

    // Prefer an original user-written equality edge spanning `(left, right)`
    // if one exists for this class; otherwise synthesize the transitive edge.
    const BoundExpr* chosen_orig = nullptr;
    for (const EcOriginalEdge& oe : ec_info.original_edges) {
      if (oe.class_id != cid || oe.expr == nullptr) {
        continue;
      }
      const bool spans =
          (left_leaves.contains(oe.leaf_a) &&
           right_leaves.contains(oe.leaf_b)) ||
          (left_leaves.contains(oe.leaf_b) && right_leaves.contains(oe.leaf_a));
      if (spans) {
        chosen_orig = oe.expr.get();
        break;
      }
    }

    if (chosen_orig != nullptr) {
      out_conds->push_back(chosen_orig->Clone());
    } else {
      std::string l_name;
      std::string r_name;
      if (const auto it = cls->member_names.find(*left_rep);
          it != cls->member_names.end()) {
        l_name = it->second;
      }
      if (const auto it = cls->member_names.find(*right_rep);
          it != cls->member_names.end()) {
        r_name = it->second;
      }
      out_conds->push_back(std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(*left_rep, cls->member_type,
                                               std::move(l_name)),
          std::make_unique<BoundColumnRefExpr>(*right_rep, cls->member_type,
                                               std::move(r_name))));
    }
  }
}

struct LeafEntry {
  std::unique_ptr<LogicalPlanNode> node;
  CostEstimate est;
  LogicalColumnStatMap stat_map;
  double row_width_bytes = 64.0;
  bool parallel_eligible = false;
};

struct PlanTreeShape {
  bool is_leaf = true;
  bool is_connected = true;
  size_t leaf_id = 0;
  int left_idx = -1;
  int right_idx = -1;
  std::vector<size_t> leaf_order;
  std::set<size_t> leaf_set;
  CostEstimate est;
  double row_width_bytes = 64.0;
  bool parallel_eligible = false;
};

// Forward declaration for mutual recursion across optimization barriers.
std::unique_ptr<LogicalPlanNode> OptimizeNode(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx);

// Returns true when `expr` is an equality comparison `lhs = rhs` whose LHS and
// RHS reference non-empty, disjoint sets of leaf relations inside the current
// `INNER` / `CROSS` join region.
bool IsEquiJoinEdge(
    const BoundExpr& expr,
    const std::unordered_map<ColumnBinding, size_t>& binding_to_leaf) noexcept {
  if (expr.kind != BoundExprKind::BINARY) {
    return false;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  std::unordered_set<ColumnBinding> l_bindings;
  std::unordered_set<ColumnBinding> r_bindings;
  CollectReferencedBindings(bin.left.get(), &l_bindings);
  CollectReferencedBindings(bin.right.get(), &r_bindings);
  if (l_bindings.empty() || r_bindings.empty()) {
    return false;
  }

  auto resolve_leaves = [&](const std::unordered_set<ColumnBinding>& bindings,
                            std::set<size_t>* out_leaves) -> bool {
    for (const ColumnBinding& b : bindings) {
      const auto it = binding_to_leaf.find(b);
      if (it == binding_to_leaf.end()) {
        return false;
      }
      out_leaves->insert(it->second);
    }
    return !out_leaves->empty();
  };

  std::set<size_t> l_leaves;
  std::set<size_t> r_leaves;
  if (!resolve_leaves(l_bindings, &l_leaves) ||
      !resolve_leaves(r_bindings, &r_leaves)) {
    return false;
  }

  // Disjoint leaf sets on LHS and RHS mean each side evaluates cleanly on one
  // join input when separated across a hash join.
  for (size_t lid : l_leaves) {
    if (r_leaves.contains(lid)) {
      return false;
    }
  }
  return true;
}

// Recursively flattens a maximal contiguous tree of `INNER` / `CROSS` joins
// into `leaves` and `raw_edges`, indexing each leaf's output `ColumnBinding`s
// directly in `binding_to_leaf`.
void CollectInnerJoinRegion(
    std::unique_ptr<LogicalPlanNode> node, std::vector<LeafEntry>* leaves,
    std::vector<std::unique_ptr<BoundExpr>>* raw_edges,
    std::unordered_map<ColumnBinding, size_t>* binding_to_leaf,
    const OptimizerContext& ctx) {
  if (node->kind == LogicalPlanKind::JOIN) {
    auto join = std::unique_ptr<LogicalJoin>(
        static_cast<LogicalJoin*>(node.release()));
    if (join->join_type == JoinType::INNER ||
        join->join_type == JoinType::CROSS) {
      CollectInnerJoinRegion(std::move(join->children[0]), leaves, raw_edges,
                             binding_to_leaf, ctx);
      CollectInnerJoinRegion(std::move(join->children[1]), leaves, raw_edges,
                             binding_to_leaf, ctx);

      if (join->condition != nullptr) {
        FlattenAndConjuncts(std::move(join->condition), raw_edges);
      }
      return;
    }

    // Outer and semi/anti joins act as optimization barriers: optimize their
    // subtrees independently and register the barrier as one opaque leaf.
    node = std::move(join);
  }

  std::unique_ptr<LogicalPlanNode> opt_leaf =
      OptimizeNode(std::move(node), ctx);
  const size_t leaf_id = leaves->size();

  for (const ColumnBinding& b : opt_leaf->bindings) {
    (*binding_to_leaf)[b] = leaf_id;
  }

  LeafEntry entry;
  LogicalPropertyDeriver leaf_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                      ctx.cte_props,
                                      SelectivityConfigFrom(ctx.config));
  (void)leaf_deriver.Derive(*opt_leaf);
  OptimizerContext leaf_ctx = ctx;
  leaf_ctx.logical_props = &leaf_deriver;
  entry.est = CostModel::EstimateLogicalPlan(*opt_leaf, leaf_ctx);
  entry.stat_map = leaf_deriver.Derive(*opt_leaf).column_stats;
  entry.row_width_bytes = CostModel::EstimateSchemaRowWidthBytes(
      opt_leaf->schema, opt_leaf->bindings, entry.stat_map);
  entry.parallel_eligible =
      CostModel::LogicalSubtreeHasParallelSource(*opt_leaf, &leaf_ctx);
  entry.node = std::move(opt_leaf);
  leaves->push_back(std::move(entry));
}

// Computes the best join cost (minimum of baseline HashJoin/MergeJoin/NLJ and
// INLJ when enabled and either side is a single indexable base-table leaf) for
// joining `left` and `right` across all newly satisfied join edges. Sets
// `*out_flip_children = true` when width-aware HashJoin build-side orientation
// or INLJ prefers placing `right` on `children[0]`, and reports whether the
// resulting join node's probe pipeline remains parallel-eligible.
CostEstimate EvaluateJoinSplit(const PlanTreeShape& left,
                               const PlanTreeShape& right,
                               const std::vector<LeafEntry>& leaves,
                               const std::vector<JoinEdge>& edges,
                               const RegionEcInfo& ec_info,
                               const OptimizerContext& ctx, bool* out_connected,
                               bool* out_flip_children,
                               bool* out_parallel_eligible) {
  *out_flip_children = false;
  if (out_parallel_eligible != nullptr) {
    *out_parallel_eligible = false;
  }

  std::set<size_t> union_leaves = left.leaf_set;
  union_leaves.insert(right.leaf_set.begin(), right.leaf_set.end());

  LogicalColumnStatMap combined_stats;
  for (size_t lid : left.leaf_order) {
    for (const auto& [b, src] : leaves[lid].stat_map) {
      combined_stats.emplace(b, src);
    }
  }
  for (size_t lid : right.leaf_order) {
    for (const auto& [b, src] : leaves[lid].stat_map) {
      combined_stats.emplace(b, src);
    }
  }

  std::vector<std::unique_ptr<BoundExpr>> cond_exprs;
  bool any_equi = false;
  bool any_null_safe_equi = false;
  bool touches_both = false;

  // 1. Collect all non-EC join edges newly spanned by `(left, right)`.
  for (const JoinEdge& edge : edges) {
    if (edge.touched_leaves.empty()) {
      continue;
    }

    const bool in_union = std::all_of(
        edge.touched_leaves.begin(), edge.touched_leaves.end(),
        [&](size_t lid) { return union_leaves.contains(lid); });
    if (!in_union) {
      continue;
    }

    const bool all_left = std::all_of(
        edge.touched_leaves.begin(), edge.touched_leaves.end(),
        [&](size_t lid) { return left.leaf_set.contains(lid); });
    const bool all_right = std::all_of(
        edge.touched_leaves.begin(), edge.touched_leaves.end(),
        [&](size_t lid) { return right.leaf_set.contains(lid); });
    if (all_left || all_right) {
      continue;
    }

    touches_both = true;
    if (edge.is_equi) {
      any_equi = true;
      if (edge.expr != nullptr && edge.expr->kind == BoundExprKind::BINARY &&
          static_cast<const BoundBinaryExpr&>(*edge.expr).op ==
              BinaryOp::IS_NOT_DISTINCT_FROM) {
        any_null_safe_equi = true;
      }
    }
    cond_exprs.push_back(edge.expr->Clone());
  }

  // 2. Append at most ONE canonical equi-join edge per equivalence class
  //    spanning `(left, right)`.
  AppendSpanningEcEdges(ec_info, left.leaf_set, right.leaf_set, &cond_exprs,
                        &any_equi, &touches_both);

  JoinCostContext join_ctx;
  join_ctx.catalog = ctx.catalog;
  join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
  join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
  join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
  join_ctx.left_width_bytes = left.row_width_bytes;
  join_ctx.right_width_bytes = right.row_width_bytes;
  join_ctx.left_parallel_eligible = left.parallel_eligible;
  join_ctx.right_parallel_eligible = right.parallel_eligible;

  *out_connected = touches_both;
  if (!touches_both) {
    return CostModel::EstimateLogicalJoinBaseline(
        JoinType::CROSS, left.est, right.est, nullptr, combined_stats,
        /*has_equi=*/false, ctx.config, /*has_null_safe_equi=*/false,
        &join_ctx);
  }

  auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));
  const bool unsafe_cond =
      CostModel::ExprHasUnsafeParallel(combined_cond.get());
  if (unsafe_cond) {
    join_ctx.left_parallel_eligible = false;
    join_ctx.right_parallel_eligible = false;
  }
  CostEstimate best_est = CostModel::EstimateLogicalJoinBaseline(
      JoinType::INNER, left.est, right.est, combined_cond.get(), combined_stats,
      any_equi, ctx.config, any_null_safe_equi, &join_ctx);

  // Align logical child orientation and downstream probe-pipeline parallelism
  // with width-/spill-aware HashJoin build selection.
  if (any_equi && ctx.config.toggles.enable_hashjoin) {
    bool left_is_build = true;
    bool spilled = false;
    (void)CostModel::EstimateHashJoinStepCost(
        JoinType::INNER, left.est, right.est, best_est.rows, ctx.config.cost,
        &join_ctx, std::nullopt, &left_is_build, &spilled);
    *out_flip_children = !left_is_build;
    if (out_parallel_eligible != nullptr) {
      const bool probe_par =
          left_is_build ? right.parallel_eligible : left.parallel_eligible;
      *out_parallel_eligible = !unsafe_cond && !spilled && probe_par;
    }
  }

  const bool inlj_allowed = ctx.config.toggles.enable_inlj &&
                            ctx.config.toggles.enable_nestloop &&
                            ctx.config.toggles.enable_indexscan;
  if (!inlj_allowed) {
    return best_est;
  }

  // Evaluate INLJ when either side is a single base-table leaf so Subset DP
  // and Greedy naturally choose selective-anchor -> indexed-FK/PK join chains.
  auto collect_shape_bindings = [&](const PlanTreeShape& shape) {
    std::unordered_set<ColumnBinding> bindings;
    for (size_t lid : shape.leaf_order) {
      for (const ColumnBinding& b : leaves[lid].node->bindings) {
        bindings.insert(b);
      }
    }
    return bindings;
  };

  if (right.is_leaf && leaves[right.leaf_id].node != nullptr) {
    const auto outer_bindings = collect_shape_bindings(left);
    if (auto inlj_cost = optimizer_detail::EstimateBestInljJoinCost(
            JoinType::INNER, left.est, outer_bindings,
            *leaves[right.leaf_id].node, combined_cond.get(), best_est.rows,
            ctx);
        inlj_cost.has_value() && *inlj_cost < best_est.cost) {
      best_est.cost = *inlj_cost;
      *out_flip_children = false;
      if (out_parallel_eligible != nullptr) {
        *out_parallel_eligible = false;
      }
    }
  }

  if (left.is_leaf && leaves[left.leaf_id].node != nullptr) {
    const auto outer_bindings = collect_shape_bindings(right);
    if (auto inlj_cost = optimizer_detail::EstimateBestInljJoinCost(
            JoinType::INNER, right.est, outer_bindings,
            *leaves[left.leaf_id].node, combined_cond.get(), best_est.rows,
            ctx);
        inlj_cost.has_value() && *inlj_cost < best_est.cost) {
      best_est.cost = *inlj_cost;
      *out_flip_children = true;
      if (out_parallel_eligible != nullptr) {
        *out_parallel_eligible = false;
      }
    }
  }

  return best_est;
}

// Reconstructs the concrete `LogicalJoin` tree from the chosen `PlanTreeShape`
// pool, attaching each satisfied non-EC join edge and exactly one canonical
// edge per spanning equivalence class directly without coordinate decoding.
std::unique_ptr<LogicalPlanNode> BuildLogicalJoinFromShape(
    size_t shape_idx, const std::vector<PlanTreeShape>& shapes,
    std::vector<LeafEntry>* leaves, std::vector<JoinEdge>* edges,
    std::vector<bool>* edge_used, const RegionEcInfo& ec_info) {
  const PlanTreeShape& s = shapes[shape_idx];
  if (s.is_leaf) {
    return std::move((*leaves)[s.leaf_id].node);
  }

  auto left_node = BuildLogicalJoinFromShape(
      static_cast<size_t>(s.left_idx), shapes, leaves, edges, edge_used,
      ec_info);
  auto right_node = BuildLogicalJoinFromShape(
      static_cast<size_t>(s.right_idx), shapes, leaves, edges, edge_used,
      ec_info);

  const PlanTreeShape& left_shape = shapes[static_cast<size_t>(s.left_idx)];
  const PlanTreeShape& right_shape = shapes[static_cast<size_t>(s.right_idx)];

  std::set<size_t> union_leaves = left_shape.leaf_set;
  union_leaves.insert(right_shape.leaf_set.begin(),
                      right_shape.leaf_set.end());

  std::vector<std::unique_ptr<BoundExpr>> conds;
  for (size_t ei = 0; ei < edges->size(); ++ei) {
    if ((*edge_used)[ei] || (*edges)[ei].touched_leaves.empty()) {
      continue;
    }

    const bool covered = std::all_of(
        (*edges)[ei].touched_leaves.begin(), (*edges)[ei].touched_leaves.end(),
        [&](size_t lid) { return union_leaves.contains(lid); });
    if (covered) {
      (*edge_used)[ei] = true;
      conds.push_back(std::move((*edges)[ei].expr));
    }
  }

  bool ec_equi = false;
  bool ec_bridges = false;
  AppendSpanningEcEdges(ec_info, left_shape.leaf_set, right_shape.leaf_set,
                        &conds, &ec_equi, &ec_bridges);

  const JoinType jt = conds.empty() ? JoinType::CROSS : JoinType::INNER;
  auto cond_expr = CombineAndConjuncts(std::move(conds));
  return std::make_unique<LogicalJoin>(jt, std::move(cond_expr),
                                       std::move(left_node),
                                       std::move(right_node));
}

std::unique_ptr<LogicalPlanNode> OptimizeInnerJoinRegion(
    std::unique_ptr<LogicalPlanNode> root, const OptimizerContext& ctx) {
  std::vector<LeafEntry> leaves;
  std::vector<std::unique_ptr<BoundExpr>> raw_edges;
  std::unordered_map<ColumnBinding, size_t> binding_to_leaf;

  CollectInnerJoinRegion(std::move(root), &leaves, &raw_edges, &binding_to_leaf,
                         ctx);

  // Partition `raw_edges` into:
  //   1. Direct same-type cross-leaf column equalities -> `ec_info` (enabling
  //      transitive DP edges like `a.k = c.k` without selectivity squaring);
  //   2. All other edges (`a.x + 1 = b.y`, `CAST(a.x AS INT8) = b.y`,
  //      non-equality residuals, 0-leaf constants) -> `edges` verbatim.
  RegionEcInfo ec_info;
  ec_info.binding_to_leaf = binding_to_leaf;

  struct PendingEcEdge {
    ColumnBinding a;
    size_t leaf_a = 0;
    size_t leaf_b = 0;
    std::unique_ptr<BoundExpr> expr;
  };
  std::vector<PendingEcEdge> pending_ec_edges;

  const size_t n = leaves.size();
  std::vector<JoinEdge> edges;
  edges.reserve(raw_edges.size());
  for (auto& e : raw_edges) {
    if (e != nullptr && e->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*e);
      if (bin.op == BinaryOp::EQ && bin.left != nullptr &&
          bin.right != nullptr &&
          bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& l = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& r = static_cast<const BoundColumnRefExpr&>(*bin.right);
        const auto lit = binding_to_leaf.find(l.binding);
        const auto rit = binding_to_leaf.find(r.binding);
        if (lit != binding_to_leaf.end() && rit != binding_to_leaf.end() &&
            lit->second != rit->second &&
            ec_info.ec_set.AddColumnEquality(l.binding, l.return_type,
                                             l.col_name, r.binding,
                                             r.return_type, r.col_name)) {
          pending_ec_edges.push_back(PendingEcEdge{
              l.binding, lit->second, rit->second, std::move(e)});
          continue;
        }
      }
    }

    std::unordered_set<ColumnBinding> refs;
    CollectReferencedBindings(e.get(), &refs);

    JoinEdge edge;
    for (const ColumnBinding& b : refs) {
      const auto it = binding_to_leaf.find(b);
      if (it != binding_to_leaf.end()) {
        edge.touched_leaves.insert(it->second);
      }
    }
    edge.is_equi = IsEquiJoinEdge(*e, binding_to_leaf);
    edge.expr = std::move(e);
    edges.push_back(std::move(edge));
  }

  // Finalize root class IDs on `original_edges` now that all Union-Find merges
  // are complete.
  ec_info.original_edges.reserve(pending_ec_edges.size());
  for (PendingEcEdge& pe : pending_ec_edges) {
    const auto cid = ec_info.ec_set.FindClassId(pe.a);
    if (cid.has_value()) {
      ec_info.original_edges.push_back(
          EcOriginalEdge{*cid, pe.leaf_a, pe.leaf_b, std::move(pe.expr)});
    }
  }

  // Induction base-case invariant: if an equivalence class has `>= 2` distinct
  // column members belonging to the SAME leaf `L` (e.g. `a.x = b.x AND
  // a.y = b.x`), attach `m_0 = m_j` directly onto `leaves[L]` so all members
  // of `cid ∩ L` are guaranteed equal before emitting a single cross-leaf edge.
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> intra_leaf_preds(n);
  for (size_t cid : ec_info.ec_set.ActiveClassIds()) {
    const EquivalenceClass* cls = ec_info.ec_set.GetClass(cid);
    if (cls == nullptr || cls->members.size() < 2) {
      continue;
    }
    std::unordered_map<size_t, std::vector<ColumnBinding>> by_leaf;
    for (const ColumnBinding& b : cls->members) {
      if (const auto it = binding_to_leaf.find(b);
          it != binding_to_leaf.end()) {
        by_leaf[it->second].push_back(b);
      }
    }
    for (const auto& [lid, cols] : by_leaf) {
      if (cols.size() < 2) {
        continue;
      }
      std::string first_name;
      if (const auto nit = cls->member_names.find(cols[0]);
          nit != cls->member_names.end()) {
        first_name = nit->second;
      }
      for (size_t j = 1; j < cols.size(); ++j) {
        std::string j_name;
        if (const auto nit = cls->member_names.find(cols[j]);
            nit != cls->member_names.end()) {
          j_name = nit->second;
        }
        intra_leaf_preds[lid].push_back(std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<BoundColumnRefExpr>(cols[0], cls->member_type,
                                                 first_name),
            std::make_unique<BoundColumnRefExpr>(cols[j], cls->member_type,
                                                 std::move(j_name))));
      }
    }
  }
  for (size_t lid = 0; lid < n; ++lid) {
    if (!intra_leaf_preds[lid].empty()) {
      // Merge into an existing leaf `LogicalFilter` rather than stacking
      // `LogicalFilter(LogicalFilter(...))` so downstream passes see a clean
      // canonical single-filter shape.
      if (leaves[lid].node->kind == LogicalPlanKind::FILTER) {
        auto& existing = static_cast<LogicalFilter&>(*leaves[lid].node);
        std::vector<std::unique_ptr<BoundExpr>> merged;
        if (existing.predicate != nullptr) {
          merged.push_back(std::move(existing.predicate));
        }
        for (auto& p : intra_leaf_preds[lid]) {
          merged.push_back(std::move(p));
        }
        existing.predicate = CombineAndConjuncts(std::move(merged));
      } else {
        leaves[lid].node = std::make_unique<LogicalFilter>(
            CombineAndConjuncts(std::move(intra_leaf_preds[lid])),
            std::move(leaves[lid].node));
      }
      // Leaf was mutated in place: construct a fresh uncached deriver (preserving
      // `ctx.cte_props`) so neither cost nor column stats read stale entries.
      LogicalPropertyDeriver fresh_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                           ctx.cte_props,
                                           SelectivityConfigFrom(ctx.config));
      (void)fresh_deriver.Derive(*leaves[lid].node);
      OptimizerContext fresh_ctx = ctx;
      fresh_ctx.logical_props = &fresh_deriver;
      leaves[lid].est = CostModel::EstimateLogicalPlan(*leaves[lid].node, fresh_ctx);
      leaves[lid].stat_map = fresh_deriver.Derive(*leaves[lid].node).column_stats;
      leaves[lid].row_width_bytes = CostModel::EstimateSchemaRowWidthBytes(
          leaves[lid].node->schema, leaves[lid].node->bindings,
          leaves[lid].stat_map);
      leaves[lid].parallel_eligible =
          CostModel::LogicalSubtreeHasParallelSource(*leaves[lid].node,
                                                     &fresh_ctx);
    }
  }

  std::vector<PlanTreeShape> shapes;
  size_t root_shape_idx = 0;

  if (n <= kMaxDpRelations) {
    // -------------------------------------------------------------------------
    // Subset DP over bitmasks `1 .. (1 << n) - 1`
    // -------------------------------------------------------------------------
    const uint32_t full_mask = (1u << n) - 1u;
    std::vector<int> dp_shape(full_mask + 1u, -1);

    for (size_t i = 0; i < n; ++i) {
      PlanTreeShape leaf_s;
      leaf_s.is_leaf = true;
      leaf_s.leaf_id = i;
      leaf_s.leaf_order = {i};
      leaf_s.leaf_set = {i};
      leaf_s.est = leaves[i].est;
      leaf_s.row_width_bytes = leaves[i].row_width_bytes;
      leaf_s.parallel_eligible = leaves[i].parallel_eligible;
      shapes.push_back(std::move(leaf_s));
      dp_shape[1u << i] = static_cast<int>(shapes.size() - 1);
    }

    for (uint32_t mask = 1; mask <= full_mask; ++mask) {
      if ((mask & (mask - 1u)) == 0) {
        continue;  // Single-relation base case.
      }

      // First pass: evaluate connected splits where BOTH sub-plans are already
      // connected and at least one join edge spans `(left, right)`.
      // Second pass (fallback only if `mask` has no fully connected split):
      // minimize total cost across all splits, avoiding premature cross
      // products inside an otherwise connected join tree.
      for (int pass = 0; pass < 2 && dp_shape[mask] < 0; ++pass) {
        const bool require_connected = (pass == 0);
        double best_cost = std::numeric_limits<double>::infinity();
        int best_left = -1;
        int best_right = -1;
        bool best_connected = false;
        bool best_parallel_eligible = false;
        CostEstimate best_est{};

        for (uint32_t sub = (mask - 1u) & mask; sub > 0;
             sub = (sub - 1u) & mask) {
          const uint32_t other = mask ^ sub;
          if (sub > other) {
            continue;  // Deduplicate commutative pairs.
          }
          if (dp_shape[sub] < 0 || dp_shape[other] < 0) {
            continue;
          }

          int l_idx = dp_shape[sub];
          int r_idx = dp_shape[other];
          // Canonical tie-break ordering before evaluating both build
          // orientations inside `EvaluateJoinSplit`.
          if (shapes[static_cast<size_t>(r_idx)].est.rows <
              shapes[static_cast<size_t>(l_idx)].est.rows) {
            std::swap(l_idx, r_idx);
          }

          const PlanTreeShape& l_shape = shapes[static_cast<size_t>(l_idx)];
          const PlanTreeShape& r_shape = shapes[static_cast<size_t>(r_idx)];
          bool edge_bridges = false;
          bool flip_children = false;
          bool split_par = false;
          const CostEstimate join_est = EvaluateJoinSplit(
              l_shape, r_shape, leaves, edges, ec_info, ctx, &edge_bridges,
              &flip_children, &split_par);
          const bool split_connected =
              l_shape.is_connected && r_shape.is_connected && edge_bridges;
          if (require_connected && !split_connected) {
            continue;
          }

          if (join_est.cost < best_cost) {
            best_cost = join_est.cost;
            best_left = flip_children ? r_idx : l_idx;
            best_right = flip_children ? l_idx : r_idx;
            best_connected = split_connected;
            best_parallel_eligible = split_par;
            best_est = join_est;
          }
        }

        if (best_left >= 0 && best_right >= 0) {
          const PlanTreeShape& bl = shapes[static_cast<size_t>(best_left)];
          const PlanTreeShape& br = shapes[static_cast<size_t>(best_right)];
          PlanTreeShape combined;
          combined.is_leaf = false;
          combined.is_connected = best_connected;
          combined.left_idx = best_left;
          combined.right_idx = best_right;
          combined.est = best_est;
          combined.row_width_bytes = std::max(
              CostModel::kTupleHeaderOverheadBytes,
              bl.row_width_bytes + br.row_width_bytes -
                  CostModel::kTupleHeaderOverheadBytes);
          combined.parallel_eligible = best_parallel_eligible;
          combined.leaf_order = bl.leaf_order;
          combined.leaf_order.insert(combined.leaf_order.end(),
                                     br.leaf_order.begin(),
                                     br.leaf_order.end());
          combined.leaf_set = bl.leaf_set;
          combined.leaf_set.insert(br.leaf_set.begin(), br.leaf_set.end());
          shapes.push_back(std::move(combined));
          dp_shape[mask] = static_cast<int>(shapes.size() - 1);
        }
      }
    }

    root_shape_idx = static_cast<size_t>(dp_shape[full_mask]);
  } else {
    // -------------------------------------------------------------------------
    // Greedy Fallback for `n > 8` Relations
    // -------------------------------------------------------------------------
    std::vector<size_t> active;
    active.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      PlanTreeShape leaf_s;
      leaf_s.is_leaf = true;
      leaf_s.leaf_id = i;
      leaf_s.leaf_order = {i};
      leaf_s.leaf_set = {i};
      leaf_s.est = leaves[i].est;
      leaf_s.row_width_bytes = leaves[i].row_width_bytes;
      leaf_s.parallel_eligible = leaves[i].parallel_eligible;
      shapes.push_back(std::move(leaf_s));
      active.push_back(shapes.size() - 1);
    }

    while (active.size() > 1) {
      double best_connected_cost = std::numeric_limits<double>::infinity();
      double best_any_cost = std::numeric_limits<double>::infinity();
      size_t best_ci = 0;
      size_t best_cj = 0;
      size_t best_ai = 0;
      size_t best_aj = 0;
      size_t best_c_left = 0;
      size_t best_c_right = 0;
      size_t best_a_left = 0;
      size_t best_a_right = 0;
      bool best_c_par = false;
      bool best_a_par = false;
      bool found_connected = false;
      CostEstimate best_c_est{};
      CostEstimate best_a_est{};

      for (size_t i = 0; i < active.size(); ++i) {
        for (size_t j = i + 1; j < active.size(); ++j) {
          size_t li = active[i];
          size_t rj = active[j];
          if (shapes[rj].est.rows < shapes[li].est.rows) {
            std::swap(li, rj);
          }

          bool edge_bridges = false;
          bool flip_children = false;
          bool split_par = false;
          const CostEstimate je = EvaluateJoinSplit(
              shapes[li], shapes[rj], leaves, edges, ec_info, ctx,
              &edge_bridges, &flip_children, &split_par);
          const size_t oriented_left = flip_children ? rj : li;
          const size_t oriented_right = flip_children ? li : rj;
          const bool split_connected =
              shapes[li].is_connected && shapes[rj].is_connected && edge_bridges;

          if (split_connected && je.cost < best_connected_cost) {
            found_connected = true;
            best_connected_cost = je.cost;
            best_ci = i;
            best_cj = j;
            best_c_left = oriented_left;
            best_c_right = oriented_right;
            best_c_par = split_par;
            best_c_est = je;
          }
          if (je.cost < best_any_cost) {
            best_any_cost = je.cost;
            best_ai = i;
            best_aj = j;
            best_a_left = oriented_left;
            best_a_right = oriented_right;
            best_a_par = split_par;
            best_a_est = je;
          }
        }
      }

      const size_t pick_i = found_connected ? best_ci : best_ai;
      const size_t pick_j = found_connected ? best_cj : best_aj;
      const CostEstimate pick_est = found_connected ? best_c_est : best_a_est;

      // Preserve the exact driver/inner orientation chosen by
      // `EvaluateJoinSplit` (avoiding a post-selection row-count swap that
      // would clobber width-aware HashJoin or INLJ orientation).
      const size_t li = found_connected ? best_c_left : best_a_left;
      const size_t rj = found_connected ? best_c_right : best_a_right;

      PlanTreeShape combined;
      combined.is_leaf = false;
      combined.is_connected = found_connected;
      combined.left_idx = static_cast<int>(li);
      combined.right_idx = static_cast<int>(rj);
      combined.est = pick_est;
      combined.row_width_bytes = std::max(
          CostModel::kTupleHeaderOverheadBytes,
          shapes[li].row_width_bytes + shapes[rj].row_width_bytes -
              CostModel::kTupleHeaderOverheadBytes);
      combined.parallel_eligible = found_connected ? best_c_par : best_a_par;
      combined.leaf_order = shapes[li].leaf_order;
      combined.leaf_order.insert(combined.leaf_order.end(),
                                 shapes[rj].leaf_order.begin(),
                                 shapes[rj].leaf_order.end());
      combined.leaf_set = shapes[li].leaf_set;
      combined.leaf_set.insert(shapes[rj].leaf_set.begin(),
                               shapes[rj].leaf_set.end());
      shapes.push_back(std::move(combined));

      active.erase(active.begin() + static_cast<ptrdiff_t>(pick_j));
      active.erase(active.begin() + static_cast<ptrdiff_t>(pick_i));
      active.push_back(shapes.size() - 1);
    }

    root_shape_idx = active[0];
  }

  std::vector<bool> edge_used(edges.size(), false);
  auto new_root = BuildLogicalJoinFromShape(root_shape_idx, shapes, &leaves,
                                            &edges, &edge_used, ec_info);

  // Any 0-leaf constant conjuncts (e.g. `1 = 1` or `1 / 0 = 1`) not attached to
  // an internal join edge stay directly above the join region in a LogicalFilter.
  std::vector<std::unique_ptr<BoundExpr>> leftover_const_preds;
  for (size_t ei = 0; ei < edges.size(); ++ei) {
    if (!edge_used[ei] && edges[ei].expr != nullptr) {
      leftover_const_preds.push_back(std::move(edges[ei].expr));
    }
  }
  if (!leftover_const_preds.empty()) {
    new_root = std::make_unique<LogicalFilter>(
        CombineAndConjuncts(std::move(leftover_const_preds)),
        std::move(new_root));
  }

  return new_root;
}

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
      if (join.join_type == JoinType::INNER ||
          join.join_type == JoinType::CROSS) {
        return OptimizeInnerJoinRegion(std::move(node), ctx);
      }

      // Outer joins (`LEFT`, `RIGHT`, `FULL`) and semi/anti joins (`SEMI`,
      // `ANTI`) are optimization barriers: optimize left and right subtrees
      // independently and refresh output schema + bindings.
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
