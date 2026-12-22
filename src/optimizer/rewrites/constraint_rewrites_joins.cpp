// =============================================================================
// optimizer/rewrites/constraint_rewrites_joins.cpp — Constraint Join Elimination
// =============================================================================
//
// Implements Stage 2 constraint-driven join elimination rules:
//   - Rewrite 1: Redundant `LEFT` & symmetric `RIGHT JOIN` elimination
//     (`TryEliminateOuterJoin`)
//   - Rewrite 2: Redundant `INNER JOIN` elimination via `FK + NOT NULL`
//     (`TryEliminateFkInnerJoin`)
// =============================================================================

#include "optimizer/rewrites/constraint_rewrites_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "function/aggregate_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::constraint_rewrites_detail {
namespace {

// -----------------------------------------------------------------------------
// Rewrite 1 Helpers: Outer Join Subtree Purity & Safety Checks
// -----------------------------------------------------------------------------

// Returns true iff `agg_expr` cannot overflow or raise a runtime error during
// accumulation/finalization (`min`, `max`, `bool_and`, `bool_or`, `any_value`).
// `SUM`, `AVG`, `COUNT`, `STRING_AGG`, and `ARRAY_AGG` are excluded because
// they may throw `22003 NUMERIC_OUT_OF_RANGE` or allocate unboundedly.
bool AggExprIsNonOverflowingAndPure(const BoundAggExpr* agg) noexcept {
  if (agg == nullptr || agg->func == nullptr) {
    return false;
  }

  const std::string_view name = agg->func->name;
  const bool safe_fn = (name == "min" || name == "max" || name == "bool_and" ||
                        name == "bool_or" || name == "any_value");
  if (!safe_fn) {
    return false;
  }

  if (!ExprIsPureAndFaultFree(agg->filter_expr.get())) {
    return false;
  }
  for (const auto& arg : agg->args) {
    if (!ExprIsPureAndFaultFree(arg.get())) {
      return false;
    }
  }
  for (const auto& ob : agg->order_by) {
    if (!ExprIsPureAndFaultFree(ob.expr.get())) {
      return false;
    }
  }
  return true;
}

// Returns true iff dropping `node` (the nullable side of a `LEFT`/`RIGHT`
// join) cannot suppress any runtime error (`22012`, `22003`, `21000`, invalid
// cast, or MVCC schema-rewrite `40001 SERIALIZATION_FAILURE`) or alter
// `VOLATILE` side-effect invocation counts (`nextval()`).
bool SubtreeIsPureAndFaultFreeForJoinElim(const LogicalPlanNode* node,
                                          uint64_t snapshot_read_ts) noexcept {
  if (node == nullptr) {
    return false;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(*node);

      // Eliminating a base-table scan removes the execution-time
      // `Catalog::CheckTableSnapshotCompatible` check. Refuse elimination when
      // a post-snapshot schema rewrite exists so `40001` is never bypassed.
      if (get.table == nullptr ||
          get.table->min_compatible_read_ts > snapshot_read_ts) {
        return false;
      }
      break;
    }

    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::JOIN:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
      break;

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      for (const auto& gb : agg.group_by) {
        if (!ExprIsPureAndFaultFree(gb.get())) {
          return false;
        }
      }
      for (const auto& a : agg.aggregates) {
        if (!AggExprIsNonOverflowingAndPure(a.get())) {
          return false;
        }
      }
      for (const auto& ch : agg.children) {
        if (!SubtreeIsPureAndFaultFreeForJoinElim(ch.get(), snapshot_read_ts)) {
          return false;
        }
      }
      return true;
    }

    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return false;
  }

  bool ok = true;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (ok && !ExprIsPureAndFaultFree(&expr)) {
      ok = false;
    }
  });
  if (!ok) {
    return false;
  }

  for (const auto& ch : node->children) {
    if (!SubtreeIsPureAndFaultFreeForJoinElim(ch.get(), snapshot_read_ts)) {
      return false;
    }
  }
  return true;
}

// -----------------------------------------------------------------------------
// Rewrite 2 Helpers: Unfiltered Parent Scan & Base-Column Origin Tracers
// -----------------------------------------------------------------------------

struct UnfilteredParentScan {
  const TableCatalogEntry* table = nullptr;
  // Maps output `ColumnBinding` of `R` -> parent `ColumnDef::col_id`, strictly
  // for direct `BoundColumnRefExpr` passthrough columns (no casts/expressions).
  ankerl::unordered_dense::map<ColumnBinding, uint32_t> binding_to_col_id;
};

// Verifies that `node` is an unfiltered, pure, fault-free base-table scan
// (`LogicalGet`, optionally wrapped only by passthrough `LogicalSubquery` /
// `LogicalProjection` whose expressions are ALL pure & fault-free).
std::optional<UnfilteredParentScan> TraceUnfilteredParentBaseScan(
    const LogicalPlanNode* node) {
  if (node == nullptr) {
    return std::nullopt;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(*node);
      if (get.table == nullptr) {
        return std::nullopt;
      }
      UnfilteredParentScan out;
      out.table = get.table.get();
      for (size_t i = 0;
           i < get.bindings.size() && i < get.projected_col_indices.size();
           ++i) {
        const uint32_t col_idx = get.projected_col_indices[i];
        if (col_idx < get.table->columns.size()) {
          out.binding_to_col_id.emplace(get.bindings[i],
                                        get.table->columns[col_idx].col_id);
        }
      }
      return out;
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return std::nullopt;
      }
      auto inner = TraceUnfilteredParentBaseScan(node->children[0].get());
      if (!inner.has_value()) {
        return std::nullopt;
      }
      const auto& inner_b = node->children[0]->bindings;
      if (node->bindings.size() != inner_b.size()) {
        return std::nullopt;
      }

      UnfilteredParentScan out;
      out.table = inner->table;
      for (size_t i = 0; i < node->bindings.size(); ++i) {
        if (const auto it = inner->binding_to_col_id.find(inner_b[i]);
            it != inner->binding_to_col_id.end()) {
          out.binding_to_col_id.emplace(node->bindings[i], it->second);
        }
      }
      return out;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return std::nullopt;
      }
      // Every expression in the wrapper projection — including currently
      // unreferenced columns (since Stage 2 precedes Stage 4 `ColumnPruner`)
      // — MUST be pure, non-volatile, subquery-free, and fault-free.
      for (const auto& e : proj.expressions) {
        if (!ExprIsPureAndFaultFree(e.get())) {
          return std::nullopt;
        }
      }
      auto inner = TraceUnfilteredParentBaseScan(proj.children[0].get());
      if (!inner.has_value()) {
        return std::nullopt;
      }

      UnfilteredParentScan out;
      out.table = inner->table;
      for (size_t i = 0;
           i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
        const BoundExpr* e = proj.expressions[i].get();
        if (e != nullptr && e->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
          if (const auto it = inner->binding_to_col_id.find(ref.binding);
              it != inner->binding_to_col_id.end()) {
            out.binding_to_col_id.emplace(proj.bindings[i], it->second);
          }
        }
      }
      return out;
    }

    default:
      return std::nullopt;
  }
}

struct BaseColumnOrigin {
  const TableCatalogEntry* table = nullptr;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  uint32_t col_id = 0;
};

// Traces an output `ColumnBinding` on `node` directly through
// `BoundColumnRefExpr` passthroughs to its originating base `LogicalGet` and
// persistent `ColumnDef::col_id`.
std::optional<BaseColumnOrigin> TraceBaseColumnOrigin(
    const LogicalPlanNode* node, ColumnBinding target) {
  if (node == nullptr || !target.IsValid()) {
    return std::nullopt;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(*node);
      if (get.table == nullptr || target.table_index != get.table_index) {
        return std::nullopt;
      }
      if (target.column_index >= get.table->columns.size()) {
        return std::nullopt;
      }
      return BaseColumnOrigin{get.table.get(), get.table_index,
                              get.table->columns[target.column_index].col_id};
    }

    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(*node);
      if (gf.children.empty()) {
        return std::nullopt;
      }
      for (const ColumnBinding& gb : gf.group_key_bindings) {
        if (gb == target) {
          return TraceBaseColumnOrigin(gf.children[0].get(), target);
        }
      }
      return std::nullopt;
    }

    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::LOCK_ROWS:
      return !node->children.empty()
                 ? TraceBaseColumnOrigin(node->children[0].get(), target)
                 : std::nullopt;

    case LogicalPlanKind::SUBQUERY: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return std::nullopt;
      }
      const auto& inner_b = node->children[0]->bindings;
      for (size_t i = 0; i < node->bindings.size() && i < inner_b.size(); ++i) {
        if (node->bindings[i] == target) {
          return TraceBaseColumnOrigin(node->children[0].get(), inner_b[i]);
        }
      }
      return std::nullopt;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return std::nullopt;
      }
      for (size_t i = 0;
           i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
        if (proj.bindings[i] == target) {
          const BoundExpr* e = proj.expressions[i].get();
          if (e != nullptr && e->kind == BoundExprKind::COLUMN_REF) {
            return TraceBaseColumnOrigin(
                proj.children[0].get(),
                static_cast<const BoundColumnRefExpr&>(*e).binding);
          }
          return std::nullopt;
        }
      }
      return std::nullopt;
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (j.children.size() < 2) {
        return std::nullopt;
      }
      if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
        if (auto l = TraceBaseColumnOrigin(j.children[0].get(), target);
            l.has_value()) {
          return l;
        }
        return TraceBaseColumnOrigin(j.children[1].get(), target);
      }
      if (j.join_type == JoinType::LEFT || j.join_type == JoinType::SEMI ||
          j.join_type == JoinType::ANTI || j.join_type == JoinType::MARK ||
          j.join_type == JoinType::SINGLE) {
        return TraceBaseColumnOrigin(j.children[0].get(), target);
      }
      if (j.join_type == JoinType::RIGHT) {
        return TraceBaseColumnOrigin(j.children[1].get(), target);
      }
      return std::nullopt;
    }

    case LogicalPlanKind::CTE_ANCHOR:
      return (node->children.size() >= 2)
                 ? TraceBaseColumnOrigin(node->children[1].get(), target)
                 : std::nullopt;

    default:
      return std::nullopt;
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Rewrite 1: Redundant `LEFT` & Symmetric `RIGHT JOIN` Elimination
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> TryEliminateOuterJoin(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, const CteLogicalPropertiesMap& cte_props) {
  if (node == nullptr || node->kind != LogicalPlanKind::JOIN || preserve_all ||
      parent_requires_positional_order) {
    return node;
  }

  auto& join = static_cast<LogicalJoin&>(*node);
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return node;
  }
  if (join.join_type != JoinType::LEFT && join.join_type != JoinType::RIGHT) {
    return node;
  }

  const size_t preserved_idx = (join.join_type == JoinType::LEFT) ? 0 : 1;
  const size_t nullable_idx = 1 - preserved_idx;
  const LogicalPlanNode* preserved = join.children[preserved_idx].get();
  const LogicalPlanNode* nullable = join.children[nullable_idx].get();

  // Precondition 1: Zero nullable-side bindings referenced above `join`.
  for (const ColumnBinding& nb : nullable->bindings) {
    if (needed_above.contains(nb)) {
      return node;
    }
  }

  // Precondition 2: Join condition and nullable subtree are completely pure,
  // non-volatile, subquery-free, fault-free, and snapshot-compatible.
  if (!ExprIsPureAndFaultFree(join.condition.get()) ||
      !SubtreeIsPureAndFaultFreeForJoinElim(nullable, ctx.snapshot_read_ts)) {
    return node;
  }

  // Precondition 3: Nullable side matches AT MOST ONE row per preserved row
  // (`max_one_row` OR equi-join on a `UniqueKey` — including PG `NULLS
  // DISTINCT` unique keys under SQL `=`, since NULL never matches under `=`).
  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));
  const LogicalProperties& n_props = deriver.Derive(*nullable);

  if (n_props.max_one_row) {
    return std::move(join.children[preserved_idx]);
  }

  const BindingSet p_bindings(preserved->bindings.begin(),
                              preserved->bindings.end());
  const BindingSet n_bindings(nullable->bindings.begin(),
                              nullable->bindings.end());

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(join.condition.get(), &conjuncts);

  BindingSet matched_eq_n_cols;
  BindingSet matched_indf_n_cols;

  auto expr_is_p_only_or_const = [&](const BoundExpr* e) -> bool {
    if (e == nullptr || !ExprIsPureAndFaultFree(e)) {
      return false;
    }
    BindingSet refs;
    CollectReferencedBindings(e, &refs);
    for (const ColumnBinding& r : refs) {
      if (n_bindings.contains(r) || !p_bindings.contains(r)) {
        return false;
      }
    }
    return true;
  };

  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr || conj->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
    if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
      continue;
    }

    auto try_extract = [&](const BoundExpr* n_side,
                           const BoundExpr* p_side) -> bool {
      if (n_side == nullptr || n_side->kind != BoundExprKind::COLUMN_REF) {
        return false;
      }
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*n_side);
      if (!n_bindings.contains(ref.binding) ||
          !expr_is_p_only_or_const(p_side)) {
        return false;
      }
      if (bin.op == BinaryOp::EQ) {
        matched_eq_n_cols.insert(ref.binding);
      }
      matched_indf_n_cols.insert(ref.binding);
      return true;
    };

    if (!try_extract(bin.left.get(), bin.right.get())) {
      (void)try_extract(bin.right.get(), bin.left.get());
    }
  }

  if (n_props.HasUniqueKeySubsetOf(matched_eq_n_cols,
                                   /*require_strict=*/false) ||
      n_props.HasUniqueKeySubsetOf(matched_indf_n_cols,
                                   /*require_strict=*/true)) {
    return std::move(join.children[preserved_idx]);
  }

  return node;
}

// -----------------------------------------------------------------------------
// Rewrite 2: Redundant `INNER JOIN` Elimination (`FK + NOT NULL`)
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> TryEliminateFkInnerJoin(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    const BindingSet& non_substitutable, bool block_all_substitutions,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, const CteLogicalPropertiesMap& cte_props,
    BindingReplacementMap* out_subs) {
  if (node == nullptr || node->kind != LogicalPlanKind::JOIN || preserve_all ||
      parent_requires_positional_order) {
    return node;
  }

  auto& join = static_cast<LogicalJoin&>(*node);
  if (join.join_type != JoinType::INNER || join.children.size() < 2 ||
      join.children[0] == nullptr || join.children[1] == nullptr ||
      join.condition == nullptr) {
    return node;
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(join.condition.get(), &conjuncts);
  if (conjuncts.empty()) {
    return node;
  }

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));

  // Try both orientations: `(child=left, parent=right)` and
  // `(child=right, parent=left)`.
  for (size_t parent_idx : {size_t{1}, size_t{0}}) {
    const size_t child_idx = 1 - parent_idx;
    const LogicalPlanNode* child_side = join.children[child_idx].get();
    const LogicalPlanNode* parent_side = join.children[parent_idx].get();

    // 1. Parent side `R` MUST be an unfiltered, pure, fault-free base scan
    //    whose `min_compatible_read_ts` is visible to `ctx.snapshot_read_ts`.
    auto parent_scan = TraceUnfilteredParentBaseScan(parent_side);
    if (!parent_scan.has_value() || parent_scan->table == nullptr ||
        parent_scan->table->min_compatible_read_ts > ctx.snapshot_read_ts) {
      continue;
    }

    const BindingSet c_bindings(child_side->bindings.begin(),
                                child_side->bindings.end());
    const BindingSet r_bindings(parent_side->bindings.begin(),
                                parent_side->bindings.end());

    // 2. Every single conjunct in `J.condition` MUST be a direct
    //    `BoundColumnRefExpr` strict `=` equality between `C` and `R` with
    //    exact identical `LogicalType` (zero casts, zero residual filters).
    struct EquiPair {
      ColumnBinding c_bind;
      ColumnBinding r_bind;
      LogicalType type;
      std::string c_name;
      uint32_t r_col_id = 0;
      BaseColumnOrigin c_origin;
    };

    std::vector<EquiPair> pairs;
    pairs.reserve(conjuncts.size());
    bool all_exact_fk_eq = true;

    for (const BoundExpr* conj : conjuncts) {
      if (conj == nullptr || conj->kind != BoundExprKind::BINARY) {
        all_exact_fk_eq = false;
        break;
      }
      const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
      if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
          bin.right == nullptr || bin.left->kind != BoundExprKind::COLUMN_REF ||
          bin.right->kind != BoundExprKind::COLUMN_REF) {
        all_exact_fk_eq = false;
        break;
      }

      const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
      const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
      if (lref.return_type != rref.return_type) {
        all_exact_fk_eq = false;
        break;
      }

      const BoundColumnRefExpr* c_ref = nullptr;
      const BoundColumnRefExpr* r_ref = nullptr;
      if (c_bindings.contains(lref.binding) &&
          r_bindings.contains(rref.binding)) {
        c_ref = &lref;
        r_ref = &rref;
      } else if (c_bindings.contains(rref.binding) &&
                 r_bindings.contains(lref.binding)) {
        c_ref = &rref;
        r_ref = &lref;
      } else {
        all_exact_fk_eq = false;
        break;
      }

      const auto r_cid_it = parent_scan->binding_to_col_id.find(r_ref->binding);
      if (r_cid_it == parent_scan->binding_to_col_id.end()) {
        all_exact_fk_eq = false;
        break;
      }

      auto c_orig = TraceBaseColumnOrigin(child_side, c_ref->binding);
      if (!c_orig.has_value() || c_orig->table == nullptr) {
        all_exact_fk_eq = false;
        break;
      }

      pairs.push_back(EquiPair{c_ref->binding, r_ref->binding,
                               c_ref->return_type, c_ref->col_name,
                               r_cid_it->second, *c_orig});
    }

    if (!all_exact_fk_eq || pairs.empty()) {
      continue;
    }

    // All equi-join child columns MUST come from the same base scan instance
    // (`(child_table, child_table_index)`).
    const TableCatalogEntry* child_table = pairs[0].c_origin.table;
    const uint64_t child_tbl_idx = pairs[0].c_origin.table_index;
    bool same_child_scan = true;
    for (const EquiPair& ep : pairs) {
      if (ep.c_origin.table != child_table ||
          ep.c_origin.table_index != child_tbl_idx) {
        same_child_scan = false;
        break;
      }
    }
    if (!same_child_scan || child_table->foreign_keys.empty()) {
      continue;
    }

    // 3. Match against a snapshot-visible validated `ForeignKeyConstraintDef`.
    const LogicalProperties& c_props = deriver.Derive(*child_side);
    const LogicalProperties& r_props = deriver.Derive(*parent_side);

    for (const ForeignKeyConstraintDef& fk : child_table->foreign_keys) {
      if (fk.created_commit_ts > ctx.snapshot_read_ts ||
          fk.ref_table_id != parent_scan->table->table_id ||
          fk.col_ids.empty() || fk.col_ids.size() != fk.ref_col_ids.size() ||
          fk.col_ids.size() != pairs.size()) {
        continue;
      }

      // Verify exact 1:1 correspondence between `pairs` and `(fk.col_ids,
      // fk.ref_col_ids)`, plus `IsNonNull(c_bind)` for every FK column.
      ankerl::unordered_dense::map<ColumnBinding, const EquiPair*> r_to_pair;
      BindingSet matched_r_cols;
      bool fk_matched = true;

      for (size_t k = 0; k < fk.col_ids.size(); ++k) {
        const EquiPair* hit = nullptr;
        for (const EquiPair& ep : pairs) {
          if (ep.c_origin.col_id == fk.col_ids[k] &&
              ep.r_col_id == fk.ref_col_ids[k]) {
            hit = &ep;
            break;
          }
        }
        if (hit == nullptr || !c_props.IsNonNull(hit->c_bind)) {
          fk_matched = false;
          break;
        }
        r_to_pair.emplace(hit->r_bind, hit);
        matched_r_cols.insert(hit->r_bind);
      }
      if (!fk_matched) {
        continue;
      }

      // Defense-in-depth: parent join columns MUST form a unique key of `R`.
      if (!r_props.HasUniqueKeySubsetOf(matched_r_cols,
                                        /*require_strict=*/false)) {
        continue;
      }

      // 4. Verify every referenced `R` binding is a matched FK key column that
      //    is safe to substitute (`IsExactFdType`, not blocked by `RETURNING` /
      //    `DEPENDENT_JOIN` / `BoundSubqueryExpr`).
      BindingReplacementMap pending_subs;
      bool refs_ok = true;
      for (const ColumnBinding& rb : parent_side->bindings) {
        if (!needed_above.contains(rb)) {
          continue;
        }
        const auto pit = r_to_pair.find(rb);
        if (pit == r_to_pair.end()) {
          // Non-key parent column is referenced above -> cannot eliminate.
          refs_ok = false;
          break;
        }
        if (block_all_substitutions || non_substitutable.contains(rb) ||
            !IsExactFdType(pit->second->type)) {
          refs_ok = false;
          break;
        }
        pending_subs.emplace(
            rb, BindingReplacement{pit->second->c_bind, pit->second->type,
                                   pit->second->c_name});
      }
      if (!refs_ok) {
        continue;
      }

      for (auto& [k, v] : pending_subs) {
        out_subs->emplace(k, std::move(v));
      }
      return std::move(join.children[child_idx]);
    }
  }

  return node;
}

}  // namespace rocksql::constraint_rewrites_detail
