// =============================================================================
// optimizer/cbo/join_hypergraph.cpp — Join Hypergraph & Moerkotte–Neumann CD-C
// =============================================================================

#include "optimizer/cbo/join_hypergraph.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/index_enums.hpp"
#include "common/obs/logging.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"

namespace rocksql::optimizer_detail {
namespace {

bool IsInnerOrCross(JoinType jt) noexcept {
  return jt == JoinType::INNER || jt == JoinType::CROSS;
}

bool IsSemiOrAnti(JoinType jt) noexcept {
  return jt == JoinType::SEMI || jt == JoinType::ANTI;
}

// Returns true iff `pred` is a spatial join predicate guaranteed never to raise
// SQLSTATE `22023` (or any other runtime error) on `INNER`/`CROSS` edges:
//   1. Non-volatile `LookupSpatialPredSpec` match with `kind != DWITHIN_SPHERE`
//      (spherical functions can still fault on out-of-range coordinates even
//      under typmod `4326`).
//   2. Both geometry operands are fault-free / non-volatile and enforce
//      identical non-zero typmod SRIDs (`GeomSrid() > 0`).
//   3. For `DWITHIN`, the radius argument is a `BoundConstantExpr` holding
//      `NULL` or a numeric/float value converting to a non-`NaN` `double`.
//
// Scoped strictly to `join_hypergraph.cpp` (preserving `expr_properties.cpp`
// fault-isolation guarantees across filter/projection pushdown, AQE, and
// PAX ZoneMaps).
[[nodiscard]] bool IsProvablyFaultFreeSpatialJoinPred(
    const BoundExpr* pred) noexcept {
  if (pred == nullptr || pred->kind != BoundExprKind::SCALAR_FUNC) {
    return false;
  }
  const auto& sf = static_cast<const BoundScalarFuncExpr&>(*pred);
  if (sf.func == nullptr ||
      sf.func->volatility == FunctionVolatility::VOLATILE) {
    return false;
  }
  const SpatialPredSpec* spec =
      LookupSpatialPredSpec(sf.func->name, sf.args.size());
  if (spec == nullptr || spec->fwd_kind == SpatialPredKind::DWITHIN_SPHERE ||
      sf.args.size() != spec->arity) {
    return false;
  }

  const BoundExpr* arg0 = sf.args[0].get();
  const BoundExpr* arg1 = sf.args[1].get();
  if (arg0 == nullptr || arg1 == nullptr ||
      ExprHasVolatileOrSubquery(arg0) || MayRaiseRuntimeError(arg0) ||
      ExprHasVolatileOrSubquery(arg1) || MayRaiseRuntimeError(arg1)) {
    return false;
  }
  if (arg0->return_type.id != TypeId::GEOMETRY ||
      arg1->return_type.id != TypeId::GEOMETRY) {
    return false;
  }
  const int32_t srid0 = arg0->return_type.GeomSrid();
  if (srid0 <= 0 || srid0 != arg1->return_type.GeomSrid()) {
    return false;
  }

  if (spec->fwd_kind == SpatialPredKind::DWITHIN) {
    if (sf.args.size() != 3u || sf.args[2] == nullptr ||
        sf.args[2]->kind != BoundExprKind::CONSTANT) {
      return false;
    }
    const Value& rv = static_cast<const BoundConstantExpr&>(*sf.args[2]).value;
    if (rv.IsNull()) {
      return true;
    }
    double radius = 0.0;
    switch (rv.Type().id) {
      case TypeId::FLOAT8:
        radius = rv.GetFloat8();
        break;
      case TypeId::INT4:
        radius = static_cast<double>(rv.GetInt4());
        break;
      case TypeId::INT8:
        radius = static_cast<double>(rv.GetInt8());
        break;
      case TypeId::NUMERIC: {
        const double denom = std::pow(10.0, static_cast<int>(rv.Type().scale));
        if (denom <= 0.0 || !std::isfinite(denom)) {
          return false;
        }
        radius = static_cast<double>(rv.GetNumeric()) / denom;
        break;
      }
      default:
        return false;
    }
    return !std::isnan(radius);
  }

  return true;
}

// Returns true iff `node` is an RF-eligible base scan leaf (`GET` or
// `INDEX_SCAN`, optionally wrapped in a non-volatile `LogicalFilter`).
bool IsRfEligibleBaseLeaf(const LogicalPlanNode* node) noexcept {
  while (node != nullptr && node->kind == LogicalPlanKind::FILTER) {
    const auto& filt = static_cast<const LogicalFilter&>(*node);
    if (ExprHasVolatileOrSubquery(filt.predicate.get())) {
      return false;
    }
    if (filt.children.size() != 1) {
      return false;
    }
    node = filt.children[0].get();
  }
  return node != nullptr && node->kind == LogicalPlanKind::GET;
}

// Counts leaves in the contiguous hypergraph-eligible join region rooted at
// `node` (capped at `kMaxHypergraphNodes + 1` to avoid overflow).
size_t CountRegionLeaves(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return 0;
  }
  if (node->kind == LogicalPlanKind::JOIN) {
    const auto& join = static_cast<const LogicalJoin&>(*node);
    if (IsHypergraphJoinType(join.join_type) && join.children.size() == 2 &&
        join.children[0] != nullptr && join.children[1] != nullptr) {
      const size_t l = CountRegionLeaves(join.children[0].get());
      const size_t r = CountRegionLeaves(join.children[1].get());
      return std::min(kMaxHypergraphNodes + 1, l + r);
    }
  }
  return 1;
}

// Checks whether ANY conjunct in `conjuncts` syntactically rejects NULLs on
// `target_bindings` (using `RejectsNulls`, which does not assume catalog
// `NOT NULL` behind outer joins).
bool AnyConjunctRejectsNulls(
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const ankerl::unordered_dense::set<ColumnBinding>& target_bindings) {
  if (target_bindings.empty()) {
    return false;
  }
  for (const auto& c : conjuncts) {
    if (c != nullptr && RejectsNulls(*c, target_bindings)) {
      return true;
    }
  }
  return false;
}

ankerl::unordered_dense::set<ColumnBinding> CollectBindingsForMask(
    const std::vector<HyperLeaf>& leaves, NodeSet mask) {
  ankerl::unordered_dense::set<ColumnBinding> out;
  for (size_t i = 0; i < leaves.size(); ++i) {
    if ((mask & SingleBit(i)) != 0) {
      out.insert(leaves[i].bindings.begin(), leaves[i].bindings.end());
    }
  }
  return out;
}

// Returns true iff `expr` is a direct same-type equality `col_a = col_b`
// spanning two distinct leaves inside `binding_to_leaf` (eligible for a pure
// `InnerEcGroup` transitive equality clique).
bool TryExtractDirectSameTypeEquality(
    const BoundExpr& expr,
    const ankerl::unordered_dense::map<ColumnBinding, size_t>& binding_to_leaf,
    const BoundColumnRefExpr** out_lhs, const BoundColumnRefExpr** out_rhs,
    size_t* out_leaf_a, size_t* out_leaf_b) noexcept {
  if (expr.kind != BoundExprKind::BINARY) {
    return false;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
    return false;
  }
  if (bin.left->kind != BoundExprKind::COLUMN_REF ||
      bin.right->kind != BoundExprKind::COLUMN_REF) {
    return false;
  }
  const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
  const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
  if (!lref.binding.IsValid() || !rref.binding.IsValid() ||
      lref.return_type != rref.return_type) {
    return false;
  }
  const auto lit = binding_to_leaf.find(lref.binding);
  const auto rit = binding_to_leaf.find(rref.binding);
  if (lit == binding_to_leaf.end() || rit == binding_to_leaf.end() ||
      lit->second == rit->second) {
    return false;
  }
  *out_lhs = &lref;
  *out_rhs = &rref;
  *out_leaf_a = lit->second;
  *out_leaf_b = rit->second;
  return true;
}

bool IsEquiJoinConjunct(
    const BoundExpr& expr,
    const ankerl::unordered_dense::map<ColumnBinding, size_t>& binding_to_leaf,
    NodeSet s1, NodeSet s2, bool* out_is_null_safe) noexcept {
  if (expr.kind != BoundExprKind::BINARY) {
    return false;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
    return false;
  }
  if (bin.left == nullptr || bin.right == nullptr ||
      bin.left->return_type.id == TypeId::SQL_NULL ||
      bin.left->return_type.id == TypeId::INVALID ||
      bin.left->return_type != bin.right->return_type) {
    return false;
  }

  ankerl::unordered_dense::set<ColumnBinding> lb;
  ankerl::unordered_dense::set<ColumnBinding> rb;
  CollectReferencedBindings(bin.left.get(), &lb);
  CollectReferencedBindings(bin.right.get(), &rb);
  if (lb.empty() || rb.empty()) {
    return false;
  }

  auto side_mask = [&](const ankerl::unordered_dense::set<ColumnBinding>& bs,
                       NodeSet* out_m) -> bool {
    NodeSet m = 0;
    for (const ColumnBinding& b : bs) {
      const auto it = binding_to_leaf.find(b);
      if (it == binding_to_leaf.end()) {
        return false;
      }
      m |= SingleBit(it->second);
    }
    *out_m = m;
    return m != 0;
  };

  NodeSet lm = 0;
  NodeSet rm = 0;
  if (!side_mask(lb, &lm) || !side_mask(rb, &rm)) {
    return false;
  }

  const bool spans = (IsSubset(lm, s1) && IsSubset(rm, s2)) ||
                     (IsSubset(lm, s2) && IsSubset(rm, s1));
  if (!spans) {
    return false;
  }
  if (out_is_null_safe != nullptr && bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    *out_is_null_safe = true;
  }
  return true;
}

// Temporary operator metadata recorded during bottom-up AST extraction for
// pairwise Moerkotte–Neumann CD-C conflict generation.
struct ExtractedOpMeta {
  size_t edge_id = 0;
  JoinType join_type = JoinType::INNER;
  NodeSet left_subtree = 0;
  NodeSet right_subtree = 0;
  NodeSet total_subtree = 0;
  bool has_unsafe_expr = false;
  bool is_degenerate = false;
  bool is_pinned_atomic = false;
};

struct HypergraphBuilder {
  JoinHypergraph hg;
  const OptimizeBarrierFn& optimize_barrier_fn;
  const OptimizerContext& ctx;
  std::vector<ExtractedOpMeta> all_ops;

  // Extracts `node` into the hypergraph respecting `max_leaves` budget
  // (`<= 64`). Returns the leaf `NodeSet` covered by `node` and populates
  // `out_desc_ops` with all operator IDs created inside `node`.
  NodeSet ExtractNode(std::unique_ptr<LogicalPlanNode> node, size_t max_leaves,
                      std::vector<size_t>* out_desc_ops,
                      bool* out_has_non_inner, bool* out_has_unsafe,
                      bool* out_has_pinned) {
    if (node != nullptr && node->kind == LogicalPlanKind::JOIN) {
      auto& join_ref = static_cast<LogicalJoin&>(*node);
      if (IsHypergraphJoinType(join_ref.join_type) &&
          join_ref.children.size() == 2 && join_ref.children[0] != nullptr &&
          join_ref.children[1] != nullptr && max_leaves >= 2) {
        auto join = std::unique_ptr<LogicalJoin>(
            static_cast<LogicalJoin*>(node.release()));

        // Normalize `RIGHT JOIN` internally to flipped `LEFT JOIN` while
        // preserving `originally_right_join = true` for lossless reconstruction.
        bool orig_right = false;
        JoinType norm_jt = join->join_type;
        if (norm_jt == JoinType::RIGHT) {
          norm_jt = JoinType::LEFT;
          orig_right = true;
          std::swap(join->children[0], join->children[1]);
        }

        // Recursively enforce the `<= 64`-leaf bitset limit by budgeting left
        // and right children whenever their combined leaf count exceeds
        // `max_leaves`.
        const size_t raw_l = CountRegionLeaves(join->children[0].get());
        const size_t raw_r = CountRegionLeaves(join->children[1].get());
        size_t budget_l = max_leaves - 1;
        size_t budget_r = max_leaves - 1;
        if (raw_l + raw_r <= max_leaves) {
          budget_l = raw_l;
          budget_r = raw_r;
        } else {
          // Hypergraph leaf count exceeded the 64-bit `NodeSet` ceiling; fold
          // the larger child into an opaque independently optimized leaf.
          RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "join_hypergraph_folded",
                              KV("raw_left", raw_l), KV("raw_right", raw_r),
                              KV("max_leaves", max_leaves));

          if (raw_l >= raw_r) {
            // Fold the larger left child into a single optimized opaque leaf
            // and give remaining budget to right.
            budget_l = 1;
            budget_r = max_leaves - 1;
          } else {
            budget_r = 1;
            budget_l = max_leaves - 1;
          }
        }

        std::vector<size_t> left_desc_ops;
        std::vector<size_t> right_desc_ops;
        bool left_has_non_inner = false;
        bool right_has_non_inner = false;
        bool left_has_unsafe = false;
        bool right_has_unsafe = false;
        bool left_has_pinned = false;
        bool right_has_pinned = false;

        const NodeSet left_mask = ExtractNode(
            std::move(join->children[0]), budget_l, &left_desc_ops,
            &left_has_non_inner, &left_has_unsafe, &left_has_pinned);
        const NodeSet right_mask = ExtractNode(
            std::move(join->children[1]), budget_r, &right_desc_ops,
            &right_has_non_inner, &right_has_unsafe, &right_has_pinned);

        const size_t edge_id = hg.edges.size();
        HyperEdge edge;
        edge.id = edge_id;
        edge.join_type = norm_jt;
        edge.originally_right_join = orig_right;
        edge.left_subtree = left_mask;
        edge.right_subtree = right_mask;
        edge.has_unsafe_descendant = left_has_unsafe || right_has_unsafe;
        edge.has_pinned_descendant = left_has_pinned || right_has_pinned;
        edge.has_non_inner_descendant =
            left_has_non_inner || right_has_non_inner;

        if (join->condition != nullptr) {
          FlattenAndConjuncts(std::move(join->condition), &edge.predicates);
        }

        // Compute `ses`, `is_degenerate`, `has_pinned_conjunct`, and
        // `has_unsafe_expr` over ALL original conjuncts BEFORE any
        // `InnerEcGroup` partitioning.
        NodeSet ses = 0;
        bool touches_unmapped = false;
        for (const auto& pred : edge.predicates) {
          if (pred == nullptr) {
            continue;
          }
          if (ExprHasVolatileOrSubquery(pred.get()) ||
              (MayRaiseRuntimeError(pred.get()) &&
               !(IsInnerOrCross(norm_jt) &&
                 IsProvablyFaultFreeSpatialJoinPred(pred.get())))) {
            edge.has_unsafe_expr = true;
          }
          ankerl::unordered_dense::set<ColumnBinding> refs;
          CollectReferencedBindings(pred.get(), &refs);
          NodeSet pred_mask = 0;
          bool pred_unmapped = false;
          for (const ColumnBinding& b : refs) {
            const auto it = hg.binding_to_leaf.find(b);
            if (it != hg.binding_to_leaf.end()) {
              pred_mask |= SingleBit(it->second);
            } else {
              touches_unmapped = true;
              pred_unmapped = true;
            }
          }
          ses |= pred_mask;
          if (pred_unmapped || pred_mask == 0) {
            edge.has_pinned_conjunct = true;
          }
        }
        edge.ses = ses;

        const bool touches_left = (ses & left_mask) != 0;
        const bool touches_right = (ses & right_mask) != 0;
        edge.is_degenerate = edge.predicates.empty() || !touches_left ||
                             !touches_right || touches_unmapped;
        const bool is_pinned_atomic =
            edge.has_unsafe_expr || edge.has_pinned_conjunct ||
            (edge.is_degenerate && !edge.predicates.empty());

        NodeSet tes = ses;
        if (is_pinned_atomic) {
          tes = left_mask | right_mask;
        } else if (edge.is_degenerate) {
          // Pure empty `CROSS` without non-inner descendants keeps `tes = 0`;
          // empty non-inner edges stay pinned to their full subtree.
          const bool pure_empty_cross = IsInnerOrCross(norm_jt) &&
                                        edge.predicates.empty() &&
                                        !edge.has_non_inner_descendant;
          if (!pure_empty_cross) {
            tes = left_mask | right_mask;
          }
        }

        auto add_rule = [&](NodeSet from, NodeSet to) {
          // A rule `from -> to` is trivial ONLY when `from` is a single leaf
          // and `to == from` (since `(U & from) != 0` then already implies
          // `to <= U`). When `PopCount(from) >= 2`, `from -> from` is a real
          // atomic-subtree barrier requiring all of `from` to be present if
          // any leaf of `from` is touched!
          if (from == 0 || to == 0 || (PopCount(from) == 1 && to == from)) {
            return;
          }
          for (const ConflictRule& existing : edge.conflict_rules) {
            if (existing.from == from && existing.to == to) {
              return;
            }
          }
          edge.conflict_rules.push_back(ConflictRule{from, to});
        };

        // Pairwise Moerkotte–Neumann CD-C conflict detection against every
        // descendant operator inside `left_subtree` and `right_subtree`.
        for (size_t desc_id : left_desc_ops) {
          const ExtractedOpMeta& oa = all_ops[desc_id];
          if (is_pinned_atomic || oa.is_pinned_atomic) {
            add_rule(oa.total_subtree, oa.total_subtree);
            continue;
          }
          // Left child shape: `(e_a1 op_a e_a2) op_b e_3`.
          const auto ea1_bindings =
              CollectBindingsForMask(hg.leaves, oa.left_subtree);
          const auto ea2_bindings =
              CollectBindingsForMask(hg.leaves, oa.right_subtree);
          const bool rej_oa_ea1 = AnyConjunctRejectsNulls(
              hg.edges[oa.edge_id].predicates, ea1_bindings);
          const bool rej_oa_ea2 = AnyConjunctRejectsNulls(
              hg.edges[oa.edge_id].predicates, ea2_bindings);
          const bool rej_ob_ea1 =
              AnyConjunctRejectsNulls(edge.predicates, ea1_bindings);
          const bool rej_ob_ea2 =
              AnyConjunctRejectsNulls(edge.predicates, ea2_bindings);

          if (!IsJoinAssociative(oa.join_type, norm_jt, rej_oa_ea2,
                                 rej_ob_ea2)) {
            add_rule(oa.right_subtree, oa.left_subtree);
          }
          if (!IsJoinLeftAsscom(oa.join_type, norm_jt, rej_oa_ea1,
                                rej_ob_ea1)) {
            add_rule(oa.left_subtree, oa.right_subtree);
          }
        }

        for (size_t desc_id : right_desc_ops) {
          const ExtractedOpMeta& oa = all_ops[desc_id];
          if (is_pinned_atomic || oa.is_pinned_atomic) {
            add_rule(oa.total_subtree, oa.total_subtree);
            continue;
          }
          // Right child shape: `e_1 op_b (e_a1 op_a e_a2)`.
          // Associativity checks `(e_1 op_b e_a1) op_a e_a2` (`middle = e_a1`).
          // Right-asscom checks `e_a1 op_a (e_1 op_b e_a2)` (`right = e_a2`).
          const auto ea1_bindings =
              CollectBindingsForMask(hg.leaves, oa.left_subtree);
          const auto ea2_bindings =
              CollectBindingsForMask(hg.leaves, oa.right_subtree);
          const bool rej_ob_ea1 =
              AnyConjunctRejectsNulls(edge.predicates, ea1_bindings);
          const bool rej_oa_ea1 = AnyConjunctRejectsNulls(
              hg.edges[oa.edge_id].predicates, ea1_bindings);
          const bool rej_ob_ea2 =
              AnyConjunctRejectsNulls(edge.predicates, ea2_bindings);
          const bool rej_oa_ea2 = AnyConjunctRejectsNulls(
              hg.edges[oa.edge_id].predicates, ea2_bindings);

          if (!IsJoinAssociative(norm_jt, oa.join_type, rej_ob_ea1,
                                 rej_oa_ea1)) {
            add_rule(oa.left_subtree, oa.right_subtree);
          }
          if (!IsJoinRightAsscom(norm_jt, oa.join_type, rej_ob_ea2,
                                 rej_oa_ea2)) {
            add_rule(oa.right_subtree, oa.left_subtree);
          }
        }

        // Fixed-point rule absorption into `tes`: whenever `from` already
        // intersects `tes`, `to` MUST be present in `tes` so absorb `to` and
        // discard the redundant rule.
        bool changed = true;
        while (changed) {
          changed = false;
          for (auto it = edge.conflict_rules.begin();
               it != edge.conflict_rules.end();) {
            if ((it->from & tes) != 0) {
              if (!IsSubset(it->to, tes)) {
                tes |= it->to;
                changed = true;
              }
              it = edge.conflict_rules.erase(it);
            } else {
              ++it;
            }
          }
        }

        edge.tes = tes;
        edge.left_endpoint = (tes & left_mask) ? (tes & left_mask) : left_mask;
        edge.right_endpoint =
            (tes & right_mask) ? (tes & right_mask) : right_mask;

        hg.edges.push_back(std::move(edge));

        ExtractedOpMeta meta;
        meta.edge_id = edge_id;
        meta.join_type = norm_jt;
        meta.left_subtree = left_mask;
        meta.right_subtree = right_mask;
        meta.total_subtree = left_mask | right_mask;
        meta.has_unsafe_expr = hg.edges.back().has_unsafe_expr;
        meta.is_degenerate = hg.edges.back().is_degenerate;
        meta.is_pinned_atomic = is_pinned_atomic;
        all_ops.push_back(meta);

        out_desc_ops->insert(out_desc_ops->end(), left_desc_ops.begin(),
                             left_desc_ops.end());
        out_desc_ops->insert(out_desc_ops->end(), right_desc_ops.begin(),
                             right_desc_ops.end());
        out_desc_ops->push_back(edge_id);

        *out_has_non_inner = left_has_non_inner || right_has_non_inner ||
                             !IsInnerOrCross(norm_jt);
        *out_has_unsafe =
            left_has_unsafe || right_has_unsafe || meta.has_unsafe_expr;
        *out_has_pinned =
            left_has_pinned || right_has_pinned || is_pinned_atomic;
        return left_mask | right_mask;
      }
    }

    // Opaque leaf or hard optimization barrier: recursively optimize children
    // first, then register as one hypergraph leaf.
    std::unique_ptr<LogicalPlanNode> opt_leaf =
        optimize_barrier_fn ? optimize_barrier_fn(std::move(node))
                            : std::move(node);
    const size_t lid = hg.leaves.size();

    HyperLeaf leaf;
    leaf.rf_eligible = IsRfEligibleBaseLeaf(opt_leaf.get());
    if (opt_leaf != nullptr) {
      leaf.est = CostModel::EstimateLogicalPlan(*opt_leaf, ctx);
      leaf.base_scan_cost = leaf.est.cost;
      LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts,
                                     ctx.cte_props, SelectivityConfigFrom(ctx));
      const LogicalProperties& lp = deriver.Derive(*opt_leaf);
      leaf.stat_map = lp.column_stats;
      leaf.row_width_bytes = std::max(
          4.0, CostModel::EstimateSchemaRowWidthBytes(
                   opt_leaf->schema, opt_leaf->bindings, leaf.stat_map));
      leaf.parallel_eligible =
          CostModel::LogicalSubtreeHasParallelSource(*opt_leaf, &ctx);

      for (const ColumnBinding& b : opt_leaf->bindings) {
        if (b.IsValid()) {
          leaf.bindings.insert(b);
          hg.binding_to_leaf[b] = lid;
        }
      }
    }
    leaf.node = std::move(opt_leaf);
    hg.leaves.push_back(std::move(leaf));
    hg.ast_leaf_order.push_back(lid);
    *out_has_non_inner = false;
    *out_has_unsafe = false;
    *out_has_pinned = false;
    return SingleBit(lid);
  }

  // Builds scoped `InnerEcGroup` transitive equality cliques strictly over
  // connected pure, conflict-free `INNER` edges (zero non-inner descendants,
  // zero unsafe/pinned descendants, zero constant/unmapped conjuncts, zero
  // absorbed or remaining conflict rules, zero unsafe/degenerate predicates).
  void BuildScopedInnerEcGroups() {
    const size_t m = hg.edges.size();
    std::vector<size_t> pure_edges;
    for (size_t i = 0; i < m; ++i) {
      const HyperEdge& e = hg.edges[i];
      if (e.join_type == JoinType::INNER && !e.is_degenerate &&
          !e.has_unsafe_expr && !e.has_unsafe_descendant &&
          !e.has_pinned_conjunct && !e.has_pinned_descendant &&
          !e.has_non_inner_descendant && e.conflict_rules.empty() &&
          e.tes == e.ses) {
        pure_edges.push_back(i);
      }
    }
    if (pure_edges.empty()) {
      return;
    }

    // Group pure inner edges that share leaf masks into connected pure-inner
    // cliques via union-find.
    std::vector<size_t> parent(pure_edges.size());
    for (size_t i = 0; i < pure_edges.size(); ++i) {
      parent[i] = i;
    }
    auto find = [&](size_t x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };
    auto unite = [&](size_t a, size_t b) {
      a = find(a);
      b = find(b);
      if (a != b) {
        parent[a] = b;
      }
    };

    for (size_t i = 0; i < pure_edges.size(); ++i) {
      const NodeSet mi = hg.edges[pure_edges[i]].left_endpoint |
                         hg.edges[pure_edges[i]].right_endpoint;
      for (size_t j = i + 1; j < pure_edges.size(); ++j) {
        const NodeSet mj = hg.edges[pure_edges[j]].left_endpoint |
                           hg.edges[pure_edges[j]].right_endpoint;
        if ((mi & mj) != 0) {
          unite(i, j);
        }
      }
    }

    ankerl::unordered_dense::map<size_t, std::vector<size_t>> comps;
    for (size_t i = 0; i < pure_edges.size(); ++i) {
      comps[find(i)].push_back(pure_edges[i]);
    }

    // Sort components deterministically by smallest edge_id.
    std::vector<std::vector<size_t>> sorted_comps;
    sorted_comps.reserve(comps.size());
    for (auto& [root_id, list] : comps) {
      std::sort(list.begin(), list.end());
      sorted_comps.push_back(std::move(list));
    }
    std::sort(
        sorted_comps.begin(), sorted_comps.end(),
        [](const auto& a, const auto& b) { return a.front() < b.front(); });

    for (const auto& edge_ids : sorted_comps) {
      InnerEcGroup grp;
      grp.binding_to_leaf = hg.binding_to_leaf;
      bool added_any_ec = false;

      for (size_t eid : edge_ids) {
        HyperEdge& e = hg.edges[eid];
        grp.member_leaves |= (e.left_endpoint | e.right_endpoint);

        std::vector<std::unique_ptr<BoundExpr>> remaining_preds;
        remaining_preds.reserve(e.predicates.size());
        for (auto& pred : e.predicates) {
          const BoundColumnRefExpr* lhs = nullptr;
          const BoundColumnRefExpr* rhs = nullptr;
          size_t la = 0;
          size_t lb = 0;
          if (pred != nullptr &&
              TryExtractDirectSameTypeEquality(*pred, hg.binding_to_leaf, &lhs,
                                               &rhs, &la, &lb) &&
              grp.ec_set.AddColumnEquality(lhs->binding, lhs->return_type,
                                           lhs->col_name, rhs->binding,
                                           rhs->return_type, rhs->col_name)) {
            const auto cid = grp.ec_set.FindClassId(lhs->binding);
            grp.original_edges.push_back(
                EcOriginalEdge{cid.value_or(0), la, lb, std::move(pred)});
            added_any_ec = true;
          } else {
            remaining_preds.push_back(std::move(pred));
          }
        }
        e.predicates = std::move(remaining_preds);
      }

      if (added_any_ec) {
        // Refresh canonical root class IDs after all merges in this group.
        for (EcOriginalEdge& oe : grp.original_edges) {
          if (oe.expr != nullptr && oe.expr->kind == BoundExprKind::BINARY) {
            const auto& bin = static_cast<const BoundBinaryExpr&>(*oe.expr);
            if (bin.left != nullptr &&
                bin.left->kind == BoundExprKind::COLUMN_REF) {
              const auto cid = grp.ec_set.FindClassId(
                  static_cast<const BoundColumnRefExpr&>(*bin.left).binding);
              if (cid.has_value()) {
                oe.class_id = *cid;
              }
            }
          }
        }
        const int gid = static_cast<int>(hg.ec_groups.size());
        for (size_t eid : edge_ids) {
          hg.edges[eid].inner_ec_group_id = gid;
        }
        hg.ec_groups.push_back(std::move(grp));
      }
    }

    // Attach intra-leaf EC equalities (`>= 2` columns of the same leaf in one
    // equivalence class) directly onto their leaf so single-edge-per-class
    // emission never drops `a.x = b.x AND a.y = b.x`, and split remaining
    // pure conflict-free `INNER` residual predicates into per-conjunct free
    // hyperedges (2+ leaves) or leaf filters (1 leaf) so multi-leaf pure inner
    // residuals (e.g. `a.x + b.x = c.x`) fire under any join tree order.
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> leaf_extra_preds(
        hg.leaves.size());
    for (const InnerEcGroup& grp : hg.ec_groups) {
      for (size_t cid : grp.ec_set.ActiveClassIds()) {
        const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
        if (cls == nullptr || cls->members.size() < 2) {
          continue;
        }
        ankerl::unordered_dense::map<size_t, std::vector<ColumnBinding>>
            by_leaf;
        for (const ColumnBinding& b : cls->members) {
          if (const auto it = grp.binding_to_leaf.find(b);
              it != grp.binding_to_leaf.end()) {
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
            leaf_extra_preds[lid].push_back(std::make_unique<BoundBinaryExpr>(
                BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
                std::make_unique<BoundColumnRefExpr>(cols[0], cls->member_type,
                                                     first_name),
                std::make_unique<BoundColumnRefExpr>(cols[j], cls->member_type,
                                                     std::move(j_name))));
          }
        }
      }
    }

    std::vector<HyperEdge> split_free_edges;
    for (size_t eid : pure_edges) {
      HyperEdge& e = hg.edges[eid];
      bool produced_free_edge = false;
      std::vector<std::unique_ptr<BoundExpr>> pinned_const_preds;
      for (auto& pred : e.predicates) {
        if (pred == nullptr) {
          continue;
        }
        ankerl::unordered_dense::set<ColumnBinding> refs;
        CollectReferencedBindings(pred.get(), &refs);
        NodeSet p_mask = 0;
        bool unmapped = false;
        for (const ColumnBinding& b : refs) {
          const auto it = hg.binding_to_leaf.find(b);
          if (it != hg.binding_to_leaf.end()) {
            p_mask |= SingleBit(it->second);
          } else {
            unmapped = true;
          }
        }
        const size_t pc = PopCount(p_mask);
        if (!unmapped && pc >= 2) {
          HyperEdge free_e;
          free_e.join_type = JoinType::INNER;
          free_e.left_subtree = p_mask;
          free_e.right_subtree = p_mask;
          free_e.ses = p_mask;
          free_e.tes = p_mask;
          free_e.left_endpoint = p_mask;
          free_e.right_endpoint = p_mask;
          free_e.is_pure_inner_free = true;
          free_e.predicates.push_back(std::move(pred));
          split_free_edges.push_back(std::move(free_e));
          produced_free_edge = true;
        } else if (!unmapped && pc == 1) {
          leaf_extra_preds[MinBitIndex(p_mask)].push_back(std::move(pred));
        } else {
          pinned_const_preds.push_back(std::move(pred));
        }
      }
      e.predicates = std::move(pinned_const_preds);
      if (e.predicates.empty()) {
        if (e.inner_ec_group_id >= 0 || produced_free_edge) {
          // Every conjunct moved into `ec_groups` or `split_free_edges`; mark
          // as empty free edge so `FindApplicableEdges` skips it.
          e.is_pure_inner_free = true;
        } else {
          // Only single-leaf conjuncts existed; retain a `CROSS` connectivity
          // edge between `left_subtree` and `right_subtree`.
          e.join_type = JoinType::CROSS;
          e.tes = 0;
          e.left_endpoint = e.left_subtree;
          e.right_endpoint = e.right_subtree;
          e.is_pure_inner_free = false;
        }
      } else {
        // Keep constant/unmapped conjuncts pinned to the original subtree.
        e.tes = e.left_subtree | e.right_subtree;
        e.left_endpoint = e.left_subtree;
        e.right_endpoint = e.right_subtree;
        e.is_pure_inner_free = false;
      }
    }

    for (HyperEdge& fe : split_free_edges) {
      fe.id = hg.edges.size();
      hg.edges.push_back(std::move(fe));
    }

    for (size_t lid = 0; lid < hg.leaves.size(); ++lid) {
      if (leaf_extra_preds[lid].empty() || hg.leaves[lid].node == nullptr) {
        continue;
      }
      if (hg.leaves[lid].node->kind == LogicalPlanKind::FILTER) {
        auto& existing = static_cast<LogicalFilter&>(*hg.leaves[lid].node);
        std::vector<std::unique_ptr<BoundExpr>> merged;
        if (existing.predicate != nullptr) {
          merged.push_back(std::move(existing.predicate));
        }
        for (auto& p : leaf_extra_preds[lid]) {
          merged.push_back(std::move(p));
        }
        existing.predicate = CombineAndConjuncts(std::move(merged));
      } else {
        hg.leaves[lid].node = std::make_unique<LogicalFilter>(
            CombineAndConjuncts(std::move(leaf_extra_preds[lid])),
            std::move(hg.leaves[lid].node));
      }

      // Refresh mutated leaf properties and costs cleanly without stale cache.
      LogicalPropertyDeriver fresh_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                           ctx.cte_props,
                                           SelectivityConfigFrom(ctx));
      (void)fresh_deriver.Derive(*hg.leaves[lid].node);
      OptimizerContext fresh_ctx = ctx;
      fresh_ctx.logical_props = &fresh_deriver;
      hg.leaves[lid].est =
          CostModel::EstimateLogicalPlan(*hg.leaves[lid].node, fresh_ctx);
      hg.leaves[lid].base_scan_cost = hg.leaves[lid].est.cost;
      hg.leaves[lid].rf_eligible =
          IsRfEligibleBaseLeaf(hg.leaves[lid].node.get());
      hg.leaves[lid].stat_map =
          fresh_deriver.Derive(*hg.leaves[lid].node).column_stats;
      hg.leaves[lid].row_width_bytes = std::max(
          4.0, CostModel::EstimateSchemaRowWidthBytes(
                   hg.leaves[lid].node->schema, hg.leaves[lid].node->bindings,
                   hg.leaves[lid].stat_map));
      hg.leaves[lid].parallel_eligible =
          CostModel::LogicalSubtreeHasParallelSource(*hg.leaves[lid].node,
                                                     &fresh_ctx);
    }
  }
};

bool EcGroupSpansSplit(const InnerEcGroup& grp, NodeSet s1,
                       NodeSet s2) noexcept {
  for (size_t cid : grp.ec_set.ActiveClassIds()) {
    const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
    if (cls == nullptr || cls->members.size() < 2) {
      continue;
    }
    bool in_s1 = false;
    bool in_s2 = false;
    for (const ColumnBinding& b : cls->members) {
      const auto it = grp.binding_to_leaf.find(b);
      if (it == grp.binding_to_leaf.end()) {
        continue;
      }
      const NodeSet bit = SingleBit(it->second);
      if ((s1 & bit) != 0) {
        in_s1 = true;
      } else if ((s2 & bit) != 0) {
        in_s2 = true;
      }
      if (in_s1 && in_s2) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

// =============================================================================
// Algebraic Reorderability Predicates (Moerkotte & Neumann 2013, Tables 2–4)
// =============================================================================

bool IsHypergraphJoinType(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::INNER:
    case JoinType::CROSS:
    case JoinType::LEFT:
    case JoinType::RIGHT:
    case JoinType::FULL:
    case JoinType::SEMI:
    case JoinType::ANTI:
      return true;
    case JoinType::MARK:
    case JoinType::SINGLE:
      return false;
  }
  return false;
}

bool IsJoinAssociative(JoinType op1, JoinType op2, bool rej_op1_middle,
                       bool rej_op2_middle) noexcept {
  if (IsInnerOrCross(op1)) {
    return IsInnerOrCross(op2) || op2 == JoinType::LEFT || IsSemiOrAnti(op2);
  }
  if (op1 == JoinType::LEFT) {
    // `(e1 LEFT e2) LEFT e3 == e1 LEFT (e2 LEFT e3)` iff `p_2` rejects NULLs
    // on `e2`. Note `(LEFT, FULL)` is strictly FALSE because unmatched `e3`
    // rows would be dropped by `LEFT`!
    return (op2 == JoinType::LEFT) ? rej_op2_middle : false;
  }
  if (op1 == JoinType::FULL) {
    if (op2 == JoinType::LEFT) {
      return rej_op2_middle;
    }
    if (op2 == JoinType::FULL) {
      return rej_op1_middle && rej_op2_middle;
    }
    return false;
  }
  // `SEMI`/`ANTI` project away `e2`, so associativity is always false.
  return false;
}

bool IsJoinLeftAsscom(JoinType op1, JoinType op2, bool rej_op1_left,
                      bool rej_op2_left) noexcept {
  if (IsInnerOrCross(op1)) {
    return IsInnerOrCross(op2) || op2 == JoinType::LEFT || IsSemiOrAnti(op2);
  }
  if (op1 == JoinType::LEFT) {
    if (IsInnerOrCross(op2) || op2 == JoinType::LEFT || IsSemiOrAnti(op2)) {
      return true;
    }
    if (op2 == JoinType::FULL) {
      // MN13 Table 3: `(e1 LEFT_{p1} e2) FULL_{p2} e3 == (e1 FULL_{p2} e3)
      // LEFT_{p1} e2` requires `Rej(p1, e1)` so NULL-padded `e1` from `FULL`
      // never matches `e2`.
      return rej_op1_left;
    }
    return false;
  }
  if (op1 == JoinType::FULL) {
    if (op2 == JoinType::LEFT) {
      // MN13 Table 3: `(e1 FULL_{p1} e2) LEFT_{p2} e3 == (e1 LEFT_{p2} e3)
      // FULL_{p1} e2` requires `Rej(p2, e1)` so NULL-padded `e1` from `FULL`
      // never matches `e3`.
      return rej_op2_left;
    }
    if (op2 == JoinType::FULL) {
      return rej_op1_left && rej_op2_left;
    }
    return false;
  }
  if (IsSemiOrAnti(op1)) {
    return IsInnerOrCross(op2) || op2 == JoinType::LEFT || IsSemiOrAnti(op2);
  }
  return false;
}

bool IsJoinRightAsscom(JoinType op_upper, JoinType op_lower,
                       bool rej_upper_right, bool rej_lower_right) noexcept {
  if (IsInnerOrCross(op_upper) && IsInnerOrCross(op_lower)) {
    return true;
  }
  if (op_upper == JoinType::FULL && op_lower == JoinType::FULL) {
    return rej_upper_right && rej_lower_right;
  }
  return false;
}

// =============================================================================
// JoinHypergraph Implementation
// =============================================================================

JoinHypergraph JoinHypergraph::Build(
    std::unique_ptr<LogicalPlanNode> root,
    const OptimizeBarrierFn& optimize_barrier_fn, const OptimizerContext& ctx) {
  HypergraphBuilder builder{JoinHypergraph{}, optimize_barrier_fn, ctx, {}};
  std::vector<size_t> root_desc_ops;
  bool root_has_non_inner = false;
  bool root_has_unsafe = false;
  bool root_has_pinned = false;
  (void)builder.ExtractNode(std::move(root), kMaxHypergraphNodes,
                            &root_desc_ops, &root_has_non_inner,
                            &root_has_unsafe, &root_has_pinned);
  builder.BuildScopedInnerEcGroups();
  return std::move(builder.hg);
}

ApplicableSplit JoinHypergraph::FindApplicableEdges(NodeSet s1,
                                                    NodeSet s2) const {
  ApplicableSplit res;
  if (s1 == 0 || s2 == 0 || (s1 & s2) != 0) {
    return res;
  }

  const NodeSet u = s1 | s2;

  auto rules_satisfied = [&](const HyperEdge& e) noexcept -> bool {
    if (!IsSubset(e.tes, u)) {
      return false;
    }
    for (const ConflictRule& rule : e.conflict_rules) {
      if ((u & rule.from) != 0 && !IsSubset(rule.to, u)) {
        return false;
      }
    }
    return true;
  };

  std::vector<size_t> inner_edges;
  std::vector<size_t> non_inner_edges;

  for (const HyperEdge& e : edges) {
    if (e.is_pure_inner_free) {
      if (e.predicates.empty()) {
        continue;
      }
      if (IsSubset(e.tes, u) && (e.tes & s1) != 0 && (e.tes & s2) != 0) {
        inner_edges.push_back(e.id);
      }
      continue;
    }

    const bool forward_spans =
        IsSubset(e.left_endpoint, s1) && IsSubset(e.right_endpoint, s2);
    const bool reverse_spans =
        IsSubset(e.left_endpoint, s2) && IsSubset(e.right_endpoint, s1);

    if (IsInnerOrCross(e.join_type) || e.join_type == JoinType::FULL) {
      if (!forward_spans && !reverse_spans) {
        continue;
      }
      if (!rules_satisfied(e)) {
        // Any bridged edge with a violated conflict rule invalidates this split.
        return res;
      }
      if (e.join_type == JoinType::FULL) {
        non_inner_edges.push_back(e.id);
      } else {
        inner_edges.push_back(e.id);
      }
    } else {
      // Directed edge (`LEFT`, `SEMI`, `ANTI`): only legal in `(s1 -> s2)`.
      if (forward_spans) {
        if (!rules_satisfied(e)) {
          return res;
        }
        non_inner_edges.push_back(e.id);
      } else if (reverse_spans) {
        // Bridging a directed edge in reverse orientation is illegal in this
        // orientation (caller tests swapped `(s2, s1)` separately).
        return res;
      }
    }
  }

  // Identify pure inner EC groups spanned by `(s1, s2)`.
  std::vector<int> spanned_ec_groups;
  for (size_t gid = 0; gid < ec_groups.size(); ++gid) {
    if (EcGroupSpansSplit(ec_groups[gid], s1, s2)) {
      spanned_ec_groups.push_back(static_cast<int>(gid));
    }
  }

  // Strict non-inner isolation: a `LEFT`/`FULL`/`SEMI`/`ANTI` edge must be the
  // SOLE operator fired at `(s1, s2)` (never combined with another edge or EC
  // equality).
  if (!non_inner_edges.empty()) {
    if (non_inner_edges.size() != 1 || !inner_edges.empty() ||
        !spanned_ec_groups.empty()) {
      return res;
    }
    const HyperEdge& ne = edges[non_inner_edges[0]];
    res.valid = true;
    res.join_type = ne.join_type;
    res.originally_right_join = ne.originally_right_join;
    res.edge_ids.push_back(ne.id);
    res.touches_both = true;
    return res;
  }

  if (inner_edges.empty() && spanned_ec_groups.empty()) {
    return res;
  }

  bool any_non_empty_pred = !spanned_ec_groups.empty();
  for (size_t eid : inner_edges) {
    if (!edges[eid].predicates.empty() || edges[eid].inner_ec_group_id >= 0) {
      any_non_empty_pred = true;
    }
  }

  res.valid = true;
  res.join_type = any_non_empty_pred ? JoinType::INNER : JoinType::CROSS;
  res.edge_ids = std::move(inner_edges);
  res.ec_group_ids = std::move(spanned_ec_groups);
  res.touches_both = any_non_empty_pred;
  return res;
}

std::vector<NodeSet> JoinHypergraph::ConnectedComponents() const {
  const size_t n = leaves.size();
  if (n == 0) {
    return {};
  }

  // Build undirected leaf adjacency over ALL hyperedges (including `CROSS` and
  // degenerate edges so `(A CROSS C) FULL B` remains one connected component)
  // plus pure inner EC cliques.
  std::vector<NodeSet> adj(n, 0);
  auto link_sets = [&](NodeSet a, NodeSet b) {
    const NodeSet both = a | b;
    NodeSet tmp = both;
    while (tmp != 0) {
      const size_t i = MinBitIndex(tmp);
      adj[i] |= (both & ~SingleBit(i));
      tmp &= (tmp - 1);
    }
  };

  for (const HyperEdge& e : edges) {
    if (e.is_pure_inner_free) {
      if (!e.predicates.empty()) {
        link_sets(e.tes, 0);
      }
      continue;
    }
    link_sets(e.left_endpoint, e.right_endpoint);
  }
  for (const InnerEcGroup& grp : ec_groups) {
    for (size_t cid : grp.ec_set.ActiveClassIds()) {
      const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
      if (cls == nullptr || cls->members.size() < 2) {
        continue;
      }
      NodeSet cls_mask = 0;
      for (const ColumnBinding& b : cls->members) {
        const auto it = grp.binding_to_leaf.find(b);
        if (it != grp.binding_to_leaf.end()) {
          cls_mask |= SingleBit(it->second);
        }
      }
      link_sets(cls_mask, 0);
    }
  }

  std::vector<NodeSet> comps;
  NodeSet visited = 0;
  for (size_t i = 0; i < n; ++i) {
    if ((visited & SingleBit(i)) != 0) {
      continue;
    }
    NodeSet comp = 0;
    std::queue<size_t> q;
    q.push(i);
    visited |= SingleBit(i);
    comp |= SingleBit(i);
    while (!q.empty()) {
      const size_t cur = q.front();
      q.pop();
      NodeSet nbrs = adj[cur] & ~visited;
      while (nbrs != 0) {
        const size_t nxt = MinBitIndex(nbrs);
        visited |= SingleBit(nxt);
        comp |= SingleBit(nxt);
        q.push(nxt);
        nbrs &= (nbrs - 1);
      }
    }
    comps.push_back(comp);
  }
  return comps;
}

NodeSet JoinHypergraph::Neighborhood(NodeSet s, NodeSet excluded) const {
  const NodeSet forbidden = s | excluded;
  NodeSet nbr = 0;

  for (const HyperEdge& e : edges) {
    if (e.is_pure_inner_free) {
      if (e.predicates.empty()) {
        continue;
      }
      // Note: DPhyp callers satisfy `s <= excluded`, so test only the external
      // remainder `rem = e.tes & ~s` against `excluded` (never `e.tes` itself).
      if ((e.tes & s) != 0) {
        const NodeSet rem = e.tes & ~s;
        if (rem != 0 && (rem & excluded) == 0) {
          nbr |= SingleBit(MinBitIndex(rem));
        }
      }
      continue;
    }
    if (IsSubset(e.left_endpoint, s) && (e.right_endpoint & forbidden) == 0) {
      nbr |= SingleBit(MinBitIndex(e.right_endpoint));
    }
    if (IsSubset(e.right_endpoint, s) && (e.left_endpoint & forbidden) == 0) {
      nbr |= SingleBit(MinBitIndex(e.left_endpoint));
    }
  }

  // Include transitive neighbors from pure inner EC cliques.
  for (const InnerEcGroup& grp : ec_groups) {
    if ((grp.member_leaves & s) == 0) {
      continue;
    }
    for (size_t cid : grp.ec_set.ActiveClassIds()) {
      const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
      if (cls == nullptr || cls->members.size() < 2) {
        continue;
      }
      bool has_in_s = false;
      NodeSet external_members = 0;
      for (const ColumnBinding& b : cls->members) {
        const auto it = grp.binding_to_leaf.find(b);
        if (it == grp.binding_to_leaf.end()) {
          continue;
        }
        const NodeSet bit = SingleBit(it->second);
        if ((s & bit) != 0) {
          has_in_s = true;
        } else if ((forbidden & bit) == 0) {
          external_members |= bit;
        }
      }
      if (has_in_s) {
        nbr |= external_members;
      }
    }
  }

  return nbr & ~forbidden;
}

std::vector<std::unique_ptr<BoundExpr>> JoinHypergraph::CollectSplitPredicates(
    const ApplicableSplit& split, NodeSet s1, NodeSet s2, NodeSet visible_s1,
    NodeSet visible_s2, bool* out_has_equi,
    bool* out_has_null_safe_equi) const {
  std::vector<std::unique_ptr<BoundExpr>> conds;
  bool any_equi = false;
  bool any_null_safe = false;

  for (size_t eid : split.edge_ids) {
    const HyperEdge& e = edges[eid];
    for (const auto& pred : e.predicates) {
      if (pred == nullptr) {
        continue;
      }
      if (IsEquiJoinConjunct(*pred, binding_to_leaf, s1, s2, &any_null_safe)) {
        any_equi = true;
      }
      conds.push_back(pred->Clone());
    }
  }

  for (int gid : split.ec_group_ids) {
    if (gid < 0 || static_cast<size_t>(gid) >= ec_groups.size()) {
      continue;
    }
    const InnerEcGroup& grp = ec_groups[static_cast<size_t>(gid)];
    for (size_t cid : grp.ec_set.ActiveClassIds()) {
      const EquivalenceClass* cls = grp.ec_set.GetClass(cid);
      if (cls == nullptr || cls->members.size() < 2) {
        continue;
      }

      // Prefer representatives from `visible_s1` / `visible_s2` so columns
      // hidden behind a `SEMI`/`ANTI` RHS are never referenced.
      std::optional<ColumnBinding> left_rep;
      std::optional<ColumnBinding> right_rep;
      for (const ColumnBinding& b : cls->members) {
        const auto it = grp.binding_to_leaf.find(b);
        if (it == grp.binding_to_leaf.end()) {
          continue;
        }
        const NodeSet bit = SingleBit(it->second);
        if (!left_rep.has_value() && (visible_s1 & bit) != 0) {
          left_rep = b;
        } else if (!right_rep.has_value() && (visible_s2 & bit) != 0) {
          right_rep = b;
        }
      }
      if (!left_rep.has_value() || !right_rep.has_value()) {
        continue;
      }

      any_equi = true;

      // Prefer an original user-written equality edge spanning `(visible_s1,
      // visible_s2)` if one exists for this class.
      const BoundExpr* chosen_orig = nullptr;
      for (const EcOriginalEdge& oe : grp.original_edges) {
        if (oe.class_id != cid || oe.expr == nullptr) {
          continue;
        }
        const NodeSet ba = SingleBit(oe.leaf_a);
        const NodeSet bb = SingleBit(oe.leaf_b);
        const bool spans =
            (((visible_s1 & ba) != 0 && (visible_s2 & bb) != 0) ||
             ((visible_s1 & bb) != 0 && (visible_s2 & ba) != 0));
        if (spans) {
          chosen_orig = oe.expr.get();
          break;
        }
      }

      if (chosen_orig != nullptr) {
        conds.push_back(chosen_orig->Clone());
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
        conds.push_back(std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<BoundColumnRefExpr>(*left_rep, cls->member_type,
                                                 std::move(l_name)),
            std::make_unique<BoundColumnRefExpr>(*right_rep, cls->member_type,
                                                 std::move(r_name))));
      }
    }
  }

  if (out_has_equi != nullptr) {
    *out_has_equi = any_equi;
  }
  if (out_has_null_safe_equi != nullptr) {
    *out_has_null_safe_equi = any_null_safe;
  }
  return conds;
}

}  // namespace rocksql::optimizer_detail
