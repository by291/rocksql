// =============================================================================
// optimizer/join_order.cpp — Selinger Subset DP & Greedy Join Ordering
// =============================================================================
//
// Optimizes maximal connected subtrees of `INNER` / `CROSS` `LogicalJoin`
// operators while preserving outer joins (`LEFT`, `RIGHT`, `FULL`) as strict
// optimization barriers (optimizing their left and right subtrees independently):
//
//   - For `2 <= n <= 8` leaf relations: runs subset DP over bitmasks
//     `mask in [1 .. (1 << n) - 1]`. Every split `mask = sub | (mask ^ sub)`
//     combines two sub-plans using `CostModel::EstimateJoinStep` over all
//     join edges spanned by `(sub, other)`. Connected splits are strictly
//     preferred over Cartesian cross-product splits unless no connected split
//     exists for `mask`.
//   - For `n > 8` leaf relations: runs deterministic greedy pair-merging with
//     the same connectivity preference and cost function.
//   - Column-Index Tracking: each conjunct inside the `INNER`/`CROSS` region
//     is rewritten to `(leaf_id, local_col)` coordinates before permutation. As
//     the chosen join tree is reconstructed, every leaf's new offset in
//     `L->schema || R->schema` is computed and a full `old_col -> new_col`
//     permutation is returned upward to remap parent `Filter`, `Aggregate`,
//     `Projection`, `Sort`, and enclosing `Join` expressions cleanly.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "optimizer/cost_model.hpp"

namespace rocksql {
namespace {

constexpr size_t kMaxDpRelations = 8;

struct LeafSlotMapping {
  size_t leaf_id = 0;
  uint32_t local_col = 0;
};

// Rewrites every `BoundColumnRefExpr::col_idx` in `expr` using a lookup
// function `uint32_t(uint32_t old_col)` so expressions can switch between
// region-flat indices, `(leaf_id, local_col)` tags, and reordered schemas.
template <typename Fn>
void RewriteExprColRefs(BoundExpr* expr, const Fn& map_fn) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return;

    case BoundExprKind::COLUMN_REF: {
      auto& ref = static_cast<BoundColumnRefExpr&>(*expr);
      ref.col_idx = map_fn(ref.col_idx);
      return;
    }

    case BoundExprKind::UNARY:
      RewriteExprColRefs(static_cast<BoundUnaryExpr&>(*expr).arg.get(), map_fn);
      return;

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      RewriteExprColRefs(b.left.get(), map_fn);
      RewriteExprColRefs(b.right.get(), map_fn);
      return;
    }

    case BoundExprKind::BOOL:
      for (auto& a : static_cast<BoundBoolExpr&>(*expr).args) {
        RewriteExprColRefs(a.get(), map_fn);
      }
      return;

    case BoundExprKind::NULL_TEST:
      RewriteExprColRefs(static_cast<BoundNullTestExpr&>(*expr).arg.get(),
                         map_fn);
      return;

    case BoundExprKind::CAST:
      RewriteExprColRefs(static_cast<BoundCastExpr&>(*expr).arg.get(), map_fn);
      return;

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        RewriteExprColRefs(w.cond.get(), map_fn);
        RewriteExprColRefs(w.result.get(), map_fn);
      }
      RewriteExprColRefs(cs.else_expr.get(), map_fn);
      return;
    }

    case BoundExprKind::COALESCE:
      for (auto& a : static_cast<BoundCoalesceExpr&>(*expr).args) {
        RewriteExprColRefs(a.get(), map_fn);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (auto& a : static_cast<BoundScalarFuncExpr&>(*expr).args) {
        RewriteExprColRefs(a.get(), map_fn);
      }
      return;

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      RewriteExprColRefs(agg.arg.get(), map_fn);
      RewriteExprColRefs(agg.delim.get(), map_fn);
      return;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      RewriteExprColRefs(sub.test_expr.get(), map_fn);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteSelectOuterColRefs(
            sub.subquery.get(), /*target_depth=*/1,
            [&map_fn](uint32_t old_idx) -> uint32_t {
              return map_fn(old_idx);
            });
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return;
    }
  }
}

struct JoinEdge {
  std::unique_ptr<BoundExpr> expr;
  std::set<size_t> touched_leaves;
  bool is_equi = false;
};

// Rewrites `expr` into encoded column indices `(leaf_id << 16) | local_col`
// so `JoinEdge` remains completely invariant to leaf permutations!
void EncodeLeafSlotCoords(BoundExpr* expr,
                          const std::vector<LeafSlotMapping>& flat_to_leaf) {
  RewriteExprColRefs(expr, [&](uint32_t old_col) -> uint32_t {
    const LeafSlotMapping& m = flat_to_leaf[old_col];
    return static_cast<uint32_t>((m.leaf_id << 16) | m.local_col);
  });
}

std::unique_ptr<BoundExpr> DecodeAndMaterializeEdgeExpr(
    const BoundExpr& encoded_expr,
    const std::vector<uint32_t>& leaf_offsets) {
  std::unique_ptr<BoundExpr> cloned = encoded_expr.Clone();
  RewriteExprColRefs(cloned.get(), [&](uint32_t encoded) -> uint32_t {
    const size_t leaf_id = static_cast<size_t>(encoded >> 16);
    const uint32_t local_col = encoded & 0xFFFFu;
    return leaf_offsets[leaf_id] + local_col;
  });
  return cloned;
}

bool IsEquiJoinEdge(const BoundExpr& encoded_expr) noexcept {
  if (encoded_expr.kind != BoundExprKind::BINARY) {
    return false;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(encoded_expr);
  if (bin.op != BinaryOp::EQ) {
    return false;
  }
  std::set<uint32_t> lcols;
  std::set<uint32_t> rcols;
  CollectReferencedColumns(bin.left.get(), &lcols);
  CollectReferencedColumns(bin.right.get(), &rcols);
  if (lcols.empty() || rcols.empty()) {
    return false;
  }
  auto leaf_set_of = [](const std::set<uint32_t>& cols) {
    std::set<size_t> ls;
    for (uint32_t enc : cols) {
      ls.insert(static_cast<size_t>(enc >> 16));
    }
    return ls;
  };
  const auto l_leaves = leaf_set_of(lcols);
  const auto r_leaves = leaf_set_of(rcols);
  // Disjoint leaf sets on LHS and RHS mean each side evaluates cleanly on one
  // join input if those sides are separated across the join!
  for (size_t lid : l_leaves) {
    if (r_leaves.contains(lid)) {
      return false;
    }
  }
  return true;
}

struct ReorderResult {
  std::unique_ptr<LogicalPlanNode> node;
  std::vector<uint32_t> old_to_new;
};

std::vector<uint32_t> IdentityPerm(size_t n) {
  std::vector<uint32_t> p(n);
  for (size_t i = 0; i < n; ++i) {
    p[i] = static_cast<uint32_t>(i);
  }
  return p;
}

// Forward declaration for mutual recursion across optimization barriers.
ReorderResult OptimizeNodeWithRemap(std::unique_ptr<LogicalPlanNode> node,
                                    const Catalog* catalog);

struct LeafEntry {
  std::unique_ptr<LogicalPlanNode> node;
  std::vector<uint32_t> internal_remap;
  uint32_t orig_width = 0;
  CostEstimate est;
  std::vector<ColumnStatSource> col_sources;
};

// Recursively flattens a maximal contiguous tree of `INNER` / `CROSS` joins
// into `leaves` and `raw_edges`, returning the flat `old_to_internal` column
// mapping for each leaf's original columns `[0 .. total_orig_width - 1]`.
void CollectInnerJoinRegion(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<LeafEntry>* leaves,
    std::vector<std::unique_ptr<BoundExpr>>* raw_edges,
    std::vector<LeafSlotMapping>* flat_to_leaf,
    const Catalog* catalog) {
  if (node->kind == LogicalPlanKind::JOIN) {
    auto join = std::unique_ptr<LogicalJoin>(
        static_cast<LogicalJoin*>(node.release()));
    if (join->join_type == JoinType::INNER ||
        join->join_type == JoinType::CROSS) {
      const size_t base_flat = flat_to_leaf->size();
      CollectInnerJoinRegion(std::move(join->children[0]), leaves, raw_edges,
                             flat_to_leaf, catalog);
      CollectInnerJoinRegion(std::move(join->children[1]), leaves, raw_edges,
                             flat_to_leaf, catalog);

      if (join->condition != nullptr) {
        std::vector<std::unique_ptr<BoundExpr>> conjuncts;
        FlattenAndConjuncts(std::move(join->condition), &conjuncts);
        for (auto& c : conjuncts) {
          // Shift condition indices from region-local `[0..]` into global
          // flat `[base_flat..]` BEFORE encoding `(leaf_id, local_col)`!
          ShiftColumnIndices(c.get(), static_cast<int32_t>(base_flat));
          raw_edges->push_back(std::move(c));
        }
      }
      return;
    }

    // Outer join acts as a barrier: optimize it independently and register it
    // as a single opaque leaf of the surrounding INNER/CROSS region.
    ReorderResult inner_res = OptimizeNodeWithRemap(std::move(join), catalog);
    const size_t leaf_id = leaves->size();
    const uint32_t w = static_cast<uint32_t>(inner_res.node->schema.size());
    for (uint32_t c = 0; c < w; ++c) {
      const uint32_t mapped =
          (c < inner_res.old_to_new.size()) ? inner_res.old_to_new[c] : c;
      flat_to_leaf->push_back(LeafSlotMapping{leaf_id, mapped});
    }
    LeafEntry entry;
    entry.est = CostModel::EstimateLogicalPlan(*inner_res.node, catalog);
    entry.col_sources =
        CostModel::ResolveLogicalColumnSources(*inner_res.node, catalog);
    entry.node = std::move(inner_res.node);
    entry.internal_remap = std::move(inner_res.old_to_new);
    entry.orig_width = w;
    leaves->push_back(std::move(entry));
    return;
  }

  // Non-join leaf (Scan, Filter, Projection, Aggregate, etc.): optimize any
  // nested joins inside its descendants, then register as a leaf.
  ReorderResult leaf_res = OptimizeNodeWithRemap(std::move(node), catalog);
  const size_t leaf_id = leaves->size();
  const uint32_t w = static_cast<uint32_t>(leaf_res.node->schema.size());
  for (uint32_t c = 0; c < w; ++c) {
    const uint32_t mapped =
        (c < leaf_res.old_to_new.size()) ? leaf_res.old_to_new[c] : c;
    flat_to_leaf->push_back(LeafSlotMapping{leaf_id, mapped});
  }
  LeafEntry entry;
  entry.est = CostModel::EstimateLogicalPlan(*leaf_res.node, catalog);
  entry.col_sources =
      CostModel::ResolveLogicalColumnSources(*leaf_res.node, catalog);
  entry.node = std::move(leaf_res.node);
  entry.internal_remap = std::move(leaf_res.old_to_new);
  entry.orig_width = w;
  leaves->push_back(std::move(entry));
}

struct PlanTreeShape {
  bool is_leaf = true;
  bool is_connected = true;
  size_t leaf_id = 0;
  int left_idx = -1;
  int right_idx = -1;
  std::vector<size_t> leaf_order;
  std::set<size_t> leaf_set;
  CostEstimate est;
};

// Computes `EstimateJoinStep` for joining two sub-plans (`left`, `right`)
// using all `edges` newly satisfied by `left.leaf_set U right.leaf_set`
// (and not yet completely inside `left` or `right`).
CostEstimate EvaluateJoinSplit(
    const PlanTreeShape& left, const PlanTreeShape& right,
    const std::vector<LeafEntry>& leaves, const std::vector<JoinEdge>& edges,
    bool* out_connected) {
  std::set<size_t> union_leaves = left.leaf_set;
  union_leaves.insert(right.leaf_set.begin(), right.leaf_set.end());

  std::vector<uint32_t> leaf_offsets(leaves.size(), 0);
  std::vector<ColumnStatSource> combined_srcs;
  uint32_t cursor = 0;
  for (size_t lid : left.leaf_order) {
    leaf_offsets[lid] = cursor;
    cursor += static_cast<uint32_t>(leaves[lid].node->schema.size());
    combined_srcs.insert(combined_srcs.end(), leaves[lid].col_sources.begin(),
                         leaves[lid].col_sources.end());
  }
  for (size_t lid : right.leaf_order) {
    leaf_offsets[lid] = cursor;
    cursor += static_cast<uint32_t>(leaves[lid].node->schema.size());
    combined_srcs.insert(combined_srcs.end(), leaves[lid].col_sources.begin(),
                         leaves[lid].col_sources.end());
  }

  std::vector<std::unique_ptr<BoundExpr>> cond_exprs;
  bool any_equi = false;
  bool touches_both = false;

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
    }
    cond_exprs.push_back(
        DecodeAndMaterializeEdgeExpr(*edge.expr, leaf_offsets));
  }

  *out_connected = touches_both;
  if (!touches_both) {
    return CostModel::EstimateJoinStep(JoinType::CROSS, left.est, right.est,
                                       nullptr, combined_srcs, false);
  }

  auto combined_cond = CombineAndConjuncts(std::move(cond_exprs));
  return CostModel::EstimateJoinStep(JoinType::INNER, left.est, right.est,
                                     combined_cond.get(), combined_srcs,
                                     any_equi);
}

// Reconstructs the concrete `LogicalJoin` tree from the chosen `PlanTreeShape`
// pool, assigning decoded `BoundExpr` join conditions at each internal node and
// returning the ordered list of leaf IDs + final region permutation.
std::unique_ptr<LogicalPlanNode> BuildLogicalJoinFromShape(
    size_t shape_idx, const std::vector<PlanTreeShape>& shapes,
    std::vector<LeafEntry>* leaves, const std::vector<JoinEdge>& edges,
    std::vector<bool>* edge_used, std::vector<uint32_t>* out_leaf_offsets) {
  const PlanTreeShape& s = shapes[shape_idx];
  if (s.is_leaf) {
    return std::move((*leaves)[s.leaf_id].node);
  }

  auto left_node = BuildLogicalJoinFromShape(
      static_cast<size_t>(s.left_idx), shapes, leaves, edges, edge_used,
      out_leaf_offsets);
  auto right_node = BuildLogicalJoinFromShape(
      static_cast<size_t>(s.right_idx), shapes, leaves, edges, edge_used,
      out_leaf_offsets);

  const uint32_t left_w = static_cast<uint32_t>(left_node->schema.size());
  const PlanTreeShape& left_shape = shapes[static_cast<size_t>(s.left_idx)];
  const PlanTreeShape& right_shape = shapes[static_cast<size_t>(s.right_idx)];

  // Track exact offsets in `left_node || right_node`: `left_shape`'s leaves
  // keep their offsets `[0 .. left_w - 1]`, while `right_shape`'s leaves shift
  // by `+ left_w`.
  for (size_t lid : right_shape.leaf_order) {
    (*out_leaf_offsets)[lid] += left_w;
  }

  std::set<size_t> union_leaves = left_shape.leaf_set;
  union_leaves.insert(right_shape.leaf_set.begin(),
                      right_shape.leaf_set.end());

  std::vector<std::unique_ptr<BoundExpr>> conds;
  for (size_t ei = 0; ei < edges.size(); ++ei) {
    if ((*edge_used)[ei] || edges[ei].touched_leaves.empty()) {
      continue;
    }
    const bool covered = std::all_of(
        edges[ei].touched_leaves.begin(), edges[ei].touched_leaves.end(),
        [&](size_t lid) { return union_leaves.contains(lid); });
    if (covered) {
      (*edge_used)[ei] = true;
      conds.push_back(
          DecodeAndMaterializeEdgeExpr(*edges[ei].expr, *out_leaf_offsets));
    }
  }

  const JoinType jt = conds.empty() ? JoinType::CROSS : JoinType::INNER;
  auto cond_expr = CombineAndConjuncts(std::move(conds));
  return std::make_unique<LogicalJoin>(jt, std::move(cond_expr),
                                       std::move(left_node),
                                       std::move(right_node));
}

ReorderResult OptimizeInnerJoinRegion(std::unique_ptr<LogicalPlanNode> root,
                                      const Catalog* catalog) {
  std::vector<LeafEntry> leaves;
  std::vector<std::unique_ptr<BoundExpr>> raw_edges;
  std::vector<LeafSlotMapping> flat_to_leaf;

  CollectInnerJoinRegion(std::move(root), &leaves, &raw_edges, &flat_to_leaf,
                         catalog);

  const size_t n = leaves.size();
  std::vector<JoinEdge> edges;
  edges.reserve(raw_edges.size());
  for (auto& e : raw_edges) {
    EncodeLeafSlotCoords(e.get(), flat_to_leaf);
    std::set<uint32_t> enc_cols;
    CollectReferencedColumns(e.get(), &enc_cols);
    JoinEdge edge;
    for (uint32_t enc : enc_cols) {
      const size_t lid = static_cast<size_t>(enc >> 16);
      edge.touched_leaves.insert(lid);
    }
    edge.is_equi = IsEquiJoinEdge(*e);
    edge.expr = std::move(e);
    edges.push_back(std::move(edge));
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
          // Orient smaller estimated cardinality on left (`children[0]`) so
          // DP plans match HashJoin build-side orientation deterministically.
          if (shapes[static_cast<size_t>(r_idx)].est.rows <
              shapes[static_cast<size_t>(l_idx)].est.rows) {
            std::swap(l_idx, r_idx);
          }

          const PlanTreeShape& l_shape = shapes[static_cast<size_t>(l_idx)];
          const PlanTreeShape& r_shape = shapes[static_cast<size_t>(r_idx)];
          bool edge_bridges = false;
          const CostEstimate join_est = EvaluateJoinSplit(
              l_shape, r_shape, leaves, edges, &edge_bridges);
          const bool split_connected =
              l_shape.is_connected && r_shape.is_connected && edge_bridges;
          if (require_connected && !split_connected) {
            continue;
          }

          if (join_est.cost < best_cost) {
            best_cost = join_est.cost;
            best_left = l_idx;
            best_right = r_idx;
            best_connected = split_connected;
            best_est = join_est;
          }
        }

        if (best_left >= 0 && best_right >= 0) {
          PlanTreeShape combined;
          combined.is_leaf = false;
          combined.is_connected = best_connected;
          combined.left_idx = best_left;
          combined.right_idx = best_right;
          combined.est = best_est;
          combined.leaf_order =
              shapes[static_cast<size_t>(best_left)].leaf_order;
          const auto& r_ord = shapes[static_cast<size_t>(best_right)].leaf_order;
          combined.leaf_order.insert(combined.leaf_order.end(), r_ord.begin(),
                                     r_ord.end());
          combined.leaf_set = shapes[static_cast<size_t>(best_left)].leaf_set;
          combined.leaf_set.insert(
              shapes[static_cast<size_t>(best_right)].leaf_set.begin(),
              shapes[static_cast<size_t>(best_right)].leaf_set.end());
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
      shapes.push_back(std::move(leaf_s));
      active.push_back(shapes.size() - 1);
    }

    while (active.size() > 1) {
      double best_connected_cost = std::numeric_limits<double>::infinity();
      double best_any_cost = std::numeric_limits<double>::infinity();
      size_t best_ci = 0, best_cj = 0;
      size_t best_ai = 0, best_aj = 0;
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
          const CostEstimate je = EvaluateJoinSplit(
              shapes[li], shapes[rj], leaves, edges, &edge_bridges);
          const bool split_connected =
              shapes[li].is_connected && shapes[rj].is_connected && edge_bridges;
          if (split_connected && je.cost < best_connected_cost) {
            found_connected = true;
            best_connected_cost = je.cost;
            best_ci = i;
            best_cj = j;
            best_c_est = je;
          }
          if (je.cost < best_any_cost) {
            best_any_cost = je.cost;
            best_ai = i;
            best_aj = j;
            best_a_est = je;
          }
        }
      }

      const size_t pick_i = found_connected ? best_ci : best_ai;
      const size_t pick_j = found_connected ? best_cj : best_aj;
      const CostEstimate pick_est = found_connected ? best_c_est : best_a_est;

      size_t li = active[pick_i];
      size_t rj = active[pick_j];
      if (shapes[rj].est.rows < shapes[li].est.rows) {
        std::swap(li, rj);
      }

      PlanTreeShape combined;
      combined.is_leaf = false;
      combined.is_connected = found_connected;
      combined.left_idx = static_cast<int>(li);
      combined.right_idx = static_cast<int>(rj);
      combined.est = pick_est;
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
  std::vector<uint32_t> new_leaf_offsets(n, 0);
  auto new_root = BuildLogicalJoinFromShape(
      root_shape_idx, shapes, &leaves, edges, &edge_used, &new_leaf_offsets);

  // Any 0-leaf constant conjuncts (e.g. `1 = 1` or `1 / 0 = 1`) not attached to
  // an internal join edge stay directly above the join region in a LogicalFilter.
  std::vector<std::unique_ptr<BoundExpr>> leftover_const_preds;
  for (size_t ei = 0; ei < edges.size(); ++ei) {
    if (!edge_used[ei]) {
      leftover_const_preds.push_back(
          DecodeAndMaterializeEdgeExpr(*edges[ei].expr, new_leaf_offsets));
    }
  }
  if (!leftover_const_preds.empty()) {
    new_root = std::make_unique<LogicalFilter>(
        CombineAndConjuncts(std::move(leftover_const_preds)),
        std::move(new_root));
  }

  // Compute exact flat `old_col -> new_col` permutation across the entire region.
  std::vector<uint32_t> old_to_new(flat_to_leaf.size(), 0);
  for (size_t old_col = 0; old_col < flat_to_leaf.size(); ++old_col) {
    const LeafSlotMapping& m = flat_to_leaf[old_col];
    old_to_new[old_col] = new_leaf_offsets[m.leaf_id] + m.local_col;
  }

  return ReorderResult{std::move(new_root), std::move(old_to_new)};
}

ReorderResult OptimizeNodeWithRemap(std::unique_ptr<LogicalPlanNode> node,
                                    const Catalog* catalog) {
  if (node == nullptr) {
    return ReorderResult{nullptr, {}};
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES: {
      const size_t w = node->schema.size();
      return ReorderResult{std::move(node), IdentityPerm(w)};
    }

    case LogicalPlanKind::UNION: {
      for (auto& child : node->children) {
        if (child != nullptr) {
          auto c_res = OptimizeNodeWithRemap(std::move(child), catalog);

          // Union branches must preserve the positional output schema expected
          // by `LogicalUnion`. If inner join reordering permuted a branch
          // without an enclosing projection, restore column positions via a
          // lightweight projection wrapper.
          bool identity = (c_res.old_to_new.size() == node->schema.size());
          for (size_t i = 0; identity && i < c_res.old_to_new.size(); ++i) {
            if (c_res.old_to_new[i] != i) {
              identity = false;
            }
          }
          if (!identity && c_res.old_to_new.size() == node->schema.size() &&
              c_res.node != nullptr) {
            std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
            proj_exprs.reserve(node->schema.size());
            for (size_t i = 0; i < node->schema.size(); ++i) {
              const uint32_t mapped_col = c_res.old_to_new[i];
              proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
                  mapped_col, c_res.node->schema[mapped_col].type,
                  node->schema[i].name));
            }
            c_res.node = std::make_unique<LogicalProjection>(
                std::move(proj_exprs), node->schema, std::move(c_res.node));
          }
          child = std::move(c_res.node);
        }
      }

      const size_t w = node->schema.size();
      return ReorderResult{std::move(node), IdentityPerm(w)};
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.join_type == JoinType::INNER ||
          join.join_type == JoinType::CROSS) {
        return OptimizeInnerJoinRegion(std::move(node), catalog);
      }

      // Outer joins (`LEFT`, `RIGHT`, `FULL`) and semi/anti joins (`SEMI`,
      // `ANTI`) are optimization barriers: optimize left and right subtrees
      // independently and propagate column permutations upward.
      auto l_res = OptimizeNodeWithRemap(std::move(join.children[0]), catalog);
      auto r_res = OptimizeNodeWithRemap(std::move(join.children[1]), catalog);

      const uint32_t left_w = static_cast<uint32_t>(l_res.node->schema.size());
      const size_t right_w = r_res.node->schema.size();

      std::vector<uint32_t> cond_remap(left_w + right_w, 0);
      for (size_t i = 0; i < left_w && i < l_res.old_to_new.size(); ++i) {
        cond_remap[i] = l_res.old_to_new[i];
      }
      for (size_t j = 0; j < right_w && j < r_res.old_to_new.size(); ++j) {
        cond_remap[left_w + j] = left_w + r_res.old_to_new[j];
      }

      join.children[0] = std::move(l_res.node);
      join.children[1] = std::move(r_res.node);
      join.schema = LogicalJoin::JoinOutputSchema(
          join.join_type, join.children[0]->schema, join.children[1]->schema);
      RemapColumnIndices(join.condition.get(), cond_remap);
      if (join.join_type == JoinType::SEMI ||
          join.join_type == JoinType::ANTI) {
        return ReorderResult{std::move(node), std::move(l_res.old_to_new)};
      }
      return ReorderResult{std::move(node), std::move(cond_remap)};
    }

    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        const size_t w = node->schema.size();
        return ReorderResult{std::move(node), IdentityPerm(w)};
      }
      auto c_res =
          OptimizeNodeWithRemap(std::move(filter.children[0]), catalog);
      filter.children[0] = std::move(c_res.node);
      filter.schema = filter.children[0]->schema;
      RemapColumnIndices(filter.predicate.get(), c_res.old_to_new);
      return ReorderResult{std::move(node), std::move(c_res.old_to_new)};
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        auto c_res =
            OptimizeNodeWithRemap(std::move(proj.children[0]), catalog);
        proj.children[0] = std::move(c_res.node);
        for (auto& e : proj.expressions) {
          RemapColumnIndices(e.get(), c_res.old_to_new);
        }
      }
      const size_t w = proj.schema.size();
      return ReorderResult{std::move(node), IdentityPerm(w)};
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        const size_t w = sub.schema.size();
        return ReorderResult{std::move(node), IdentityPerm(w)};
      }

      // Optimize any joins inside the derived table / CTE independently while
      // presenting the subquery itself as an opaque leaf relation to enclosing
      // join-ordering passes.
      auto c_res = OptimizeNodeWithRemap(std::move(sub.children[0]), catalog);
      sub.children[0] = std::move(c_res.node);

      const size_t w = sub.children[0]->schema.size();
      if (c_res.old_to_new.size() == sub.schema.size() &&
          sub.schema.size() == w) {
        std::vector<ColumnSchema> new_schema(w);
        for (size_t i = 0; i < w; ++i) {
          new_schema[c_res.old_to_new[i]] = sub.schema[i];
        }
        sub.schema = std::move(new_schema);
        return ReorderResult{std::move(node), std::move(c_res.old_to_new)};
      }
      const size_t sub_w = sub.schema.size();
      return ReorderResult{std::move(node), IdentityPerm(sub_w)};
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        auto c_res = OptimizeNodeWithRemap(std::move(agg.children[0]), catalog);
        agg.children[0] = std::move(c_res.node);
        for (auto& gb : agg.group_by) {
          RemapColumnIndices(gb.get(), c_res.old_to_new);
        }
        for (auto& a : agg.aggregates) {
          RemapColumnIndices(a.get(), c_res.old_to_new);
        }
      }
      const size_t w = agg.schema.size();
      return ReorderResult{std::move(node), IdentityPerm(w)};
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        const size_t w = node->schema.size();
        return ReorderResult{std::move(node), IdentityPerm(w)};
      }
      auto c_res = OptimizeNodeWithRemap(std::move(sort.children[0]), catalog);
      sort.children[0] = std::move(c_res.node);
      sort.schema = sort.children[0]->schema;
      for (auto& ob : sort.order_by) {
        RemapColumnIndices(ob.expr.get(), c_res.old_to_new);
      }
      return ReorderResult{std::move(node), std::move(c_res.old_to_new)};
    }

    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        const size_t w = node->schema.size();
        return ReorderResult{std::move(node), IdentityPerm(w)};
      }
      auto c_res = OptimizeNodeWithRemap(std::move(node->children[0]), catalog);
      node->children[0] = std::move(c_res.node);
      node->schema = node->children[0]->schema;
      return ReorderResult{std::move(node), std::move(c_res.old_to_new)};
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        auto c_res =
            OptimizeNodeWithRemap(std::move(node->children[0]), catalog);
        node->children[0] = std::move(c_res.node);
      }
      return ReorderResult{std::move(node), {}};
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(*node);
      if (!upd.children.empty() && upd.children[0] != nullptr) {
        auto c_res = OptimizeNodeWithRemap(std::move(upd.children[0]), catalog);
        upd.children[0] = std::move(c_res.node);
        for (auto& assign : upd.assignments) {
          RemapColumnIndices(assign.value.get(), c_res.old_to_new);
        }
      }
      return ReorderResult{std::move(node), {}};
    }
  }

  return ReorderResult{std::move(node), {}};
}

}  // namespace

std::unique_ptr<LogicalPlanNode> ReorderJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog) {
  return OptimizeNodeWithRemap(std::move(plan), catalog).node;
}

}  // namespace rocksql
