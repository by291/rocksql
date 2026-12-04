// =============================================================================
// optimizer/constraint_rewrites.cpp — Phase 4.2b Constraint-Driven Rewrites
// =============================================================================
//
// Stage 2 semantic optimization pass driven by Phase 4.1b's MVCC-aware
// `LogicalProperties` and catalog constraints (`PK`, `UNIQUE`, `FK`,
// `NOT NULL`, `CHECK`):
//
//   - Top-down demand analysis computes `needed_above` (including `CTE_SCAN`
//     multi-consumer demand, `LOCK_ROWS` PK bindings, `LogicalDependentJoin`
//     correlated bindings, `LogicalUpdate`/`LogicalDelete` target & `RETURNING`
//     bindings, and conservative `BoundSubqueryExpr` protection), plus
//     `preserve_all`, `parent_requires_positional_order`, and
//     `non_substitutable` binding barriers.
//   - Scoped `CteLogicalPropertiesMap` tracks `CTE_ANCHOR -> CTE_SCAN` and
//     `RECURSIVE_UNION -> WORK_TABLE_SCAN` producer properties across every
//     local `LogicalPropertyDeriver` invocation so mutated subtrees never
//     consult stale cached properties.
//   - Rewrites are strictly monotone-decreasing in operator/key count, ensuring
//     Stage 2's bounded fixed-point loop converges cleanly without oscillation.
// =============================================================================

#include "optimizer/constraint_rewrites.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace {

using BindingSet = std::unordered_set<ColumnBinding>;

// Maps an eliminated parent key binding (`r_bind`) to its replacement child FK
// column reference (`c_bind`, type, name) for upward expression substitution.
struct BindingReplacement {
  ColumnBinding target_binding;
  LogicalType type;
  std::string col_name;
};
using BindingReplacementMap =
    std::unordered_map<ColumnBinding, BindingReplacement>;

// -----------------------------------------------------------------------------
// Shared Expression Safety, Substitution & Binding Collection Helpers
// -----------------------------------------------------------------------------

bool ExprContainsSubquery(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::SUBQUERY;
         });
}

bool ExprContainsVolatile(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           if (node.kind == BoundExprKind::SCALAR_FUNC) {
             const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
             return sf.func != nullptr &&
                    sf.func->volatility == FunctionVolatility::VOLATILE;
           }
           return false;
         });
}

bool ExprIsPureAndFaultFree(const BoundExpr* expr) noexcept {
  return expr == nullptr ||
         (!ExprContainsVolatile(expr) && !ExprContainsSubquery(expr) &&
          !optimizer_detail::MayRaiseRuntimeError(expr));
}

// Conservative check: returns true iff `node` or any descendant owns a
// surviving `BoundSubqueryExpr`. Used to prevent pruning CTE producer columns
// or substituting join bindings that an un-decorrelated subquery might read
// via `BoundOuterColRefExpr`.
bool SubtreeHasSubqueryExpr(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (!found && ExprContainsSubquery(&expr)) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (const auto& ch : node->children) {
    if (SubtreeHasSubqueryExpr(ch.get())) {
      return true;
    }
  }
  return false;
}

// Applies `replacements` to every `BoundExpr` owned by `node` in place using
// `optimizer_detail::SubstituteColumnBindings`.
void ApplyBindingReplacementsToNode(LogicalPlanNode* node,
                                    const BindingReplacementMap& replacements) {
  if (node == nullptr || replacements.empty()) {
    return;
  }

  std::vector<std::unique_ptr<BoundExpr>> ref_holders;
  ref_holders.reserve(replacements.size());
  std::unordered_map<ColumnBinding, const BoundExpr*> sub_map;
  sub_map.reserve(replacements.size());

  for (const auto& [old_b, rep] : replacements) {
    ref_holders.push_back(std::make_unique<BoundColumnRefExpr>(
        rep.target_binding, rep.type, rep.col_name));
    sub_map.emplace(old_b, ref_holders.back().get());
  }

  ForEachLogicalNodeExprMut(*node, [&](std::unique_ptr<BoundExpr>& expr) {
    if (expr != nullptr) {
      expr = optimizer_detail::SubstituteColumnBindings(std::move(expr),
                                                        sub_map);
    }
  });
}

// Collects all `LogicalCteScan` consumer column positions needed for
// `target_cte_id` inside `node`. If any consumer sits inside a subtree with a
// surviving `BoundSubqueryExpr`, marks ALL producer positions as needed.
void CollectCteConsumerNeededPositions(const LogicalPlanNode* node,
                                       uint64_t target_cte_id,
                                       const BindingSet& needed_above,
                                       bool preserve_all,
                                       std::unordered_set<size_t>* out_cols) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    const auto& scan = static_cast<const LogicalCteScan&>(*node);
    if (scan.cte_id == target_cte_id) {
      for (size_t i = 0; i < scan.bindings.size(); ++i) {
        if (preserve_all || needed_above.contains(scan.bindings[i])) {
          out_cols->insert(i);
        }
      }
    }
    return;
  }

  BindingSet child_needed = needed_above;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    CollectReferencedBindings(&expr, &child_needed);
  });

  bool child_preserve = preserve_all;
  if (node->kind == LogicalPlanKind::DISTINCT ||
      node->kind == LogicalPlanKind::UNION ||
      node->kind == LogicalPlanKind::SET_OP ||
      node->kind == LogicalPlanKind::RECURSIVE_UNION) {
    child_preserve = true;
  } else if (node->kind == LogicalPlanKind::DEPENDENT_JOIN) {
    const auto& dj = static_cast<const LogicalDependentJoin&>(*node);
    for (const ColumnBinding& cb : dj.correlated_bindings) {
      child_needed.insert(cb);
    }
  } else if (node->kind == LogicalPlanKind::LOCK_ROWS) {
    const auto& lr = static_cast<const LogicalLockRows&>(*node);
    for (const LogicalRowLockTarget& t : lr.logical_targets) {
      for (const ColumnBinding& pk : t.pk_col_bindings) {
        child_needed.insert(pk);
      }
    }
  } else if (node->kind == LogicalPlanKind::SUBQUERY) {
    const auto& sub = static_cast<const LogicalSubquery&>(*node);
    if (!sub.children.empty() && sub.children[0] != nullptr) {
      const auto& inner_b = sub.children[0]->bindings;
      for (size_t i = 0; i < sub.bindings.size() && i < inner_b.size(); ++i) {
        if (preserve_all || needed_above.contains(sub.bindings[i])) {
          child_needed.insert(inner_b[i]);
        }
      }
    }
  } else if (node->kind == LogicalPlanKind::INSERT ||
             node->kind == LogicalPlanKind::UPDATE ||
             node->kind == LogicalPlanKind::DELETE) {
    child_preserve = true;
  }

  for (const auto& ch : node->children) {
    CollectCteConsumerNeededPositions(ch.get(), target_cte_id, child_needed,
                                      child_preserve, out_cols);
  }
}

// -----------------------------------------------------------------------------
// Rewrite 1: Redundant `LEFT` & Symmetric `RIGHT JOIN` Elimination
// -----------------------------------------------------------------------------
//
// Returns true iff `agg_expr` cannot overflow or raise a runtime error during
// accumulation/finalization (`min`, `max`, `bool_and`, `bool_or`, `any_value`).
// `SUM`, `AVG`, `COUNT`, `STRING_AGG`, and `ARRAY_AGG` are excluded because
// they may throw `22003 NUMERIC_OUT_OF_RANGE` or allocate unboundedly.
bool AggExprIsNonOverflowingAndPure(const BoundAggExpr* agg) noexcept {
  if (agg == nullptr || agg->func == nullptr) {
    return false;
  }

  const std::string_view name = agg->func->name;
  const bool safe_fn = (name == "min" || name == "max" ||
                        name == "bool_and" || name == "bool_or" ||
                        name == "any_value");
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
  return true;
}

// Returns true iff dropping `node` (the nullable side of a `LEFT`/`RIGHT`
// join) cannot suppress any runtime error (`22012`, `22003`, `21000`, invalid
// cast, or MVCC schema-rewrite `40001 SERIALIZATION_FAILURE`) or alter
// `VOLATILE` side-effect invocation counts (`nextval()`).
bool SubtreeIsPureAndFaultFreeForJoinElim(
    const LogicalPlanNode* node, uint64_t snapshot_read_ts) noexcept {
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

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(*node);

      if (scan.table == nullptr ||
          scan.table->min_compatible_read_ts > snapshot_read_ts) {
        return false;
      }
      if (scan.spec.index.has_value() &&
          scan.spec.index->created_commit_ts > snapshot_read_ts) {
        return false;
      }
      break;
    }

    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalMultiIndexScan&>(*node);
      if (scan.table == nullptr ||
          scan.table->min_compatible_read_ts > snapshot_read_ts) {
        return false;
      }
      for (const IndexScanSpec& br : scan.branches) {
        if (br.index.has_value() &&
            br.index->created_commit_ts > snapshot_read_ts) {
          return false;
        }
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
        if (!SubtreeIsPureAndFaultFreeForJoinElim(ch.get(),
                                                  snapshot_read_ts)) {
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
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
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
  CollectAndConjunctViews(join.condition.get(), &conjuncts);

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

struct UnfilteredParentScan {
  const TableCatalogEntry* table = nullptr;
  // Maps output `ColumnBinding` of `R` -> parent `ColumnDef::col_id`, strictly
  // for direct `BoundColumnRefExpr` passthrough columns (no casts/expressions).
  std::unordered_map<ColumnBinding, uint32_t> binding_to_col_id;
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
      for (size_t i = 0; i < get.bindings.size() &&
                         i < get.projected_col_indices.size();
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
      return BaseColumnOrigin{
          get.table.get(), get.table_index,
          get.table->columns[target.column_index].col_id};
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
  CollectAndConjunctViews(join.condition.get(), &conjuncts);
  if (conjuncts.empty()) {
    return node;
  }

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));

  // Try both orientations: `(child=left, parent=right)` and
  // `(child=right, parent=left)`.
  for (size_t parent_idx = 1; parent_idx < 2 || parent_idx == 0;
       parent_idx = (parent_idx == 1) ? 0 : 2) {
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
          bin.right == nullptr ||
          bin.left->kind != BoundExprKind::COLUMN_REF ||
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
      std::unordered_map<ColumnBinding, const EquiPair*> r_to_pair;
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

// -----------------------------------------------------------------------------
// Rewrite 3: Redundant `DISTINCT` Elimination
// -----------------------------------------------------------------------------
//
// Eliminates `LogicalDistinct` when its child's `LogicalProperties` proves
// strict `IS NOT DISTINCT FROM` uniqueness (`!nulls_distinct`) over
// `node->bindings` (or `max_one_row == true`). PG `NULLS DISTINCT` unique keys
// with nullable columns (`nulls_distinct == true`) are NEVER eliminated,
// because multiple NULL tuples must still collapse into one NULL row.

std::unique_ptr<LogicalPlanNode> TryEliminateRedundantDistinct(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx,
    const CteLogicalPropertiesMap& cte_props) {
  if (node == nullptr || node->kind != LogicalPlanKind::DISTINCT ||
      node->children.empty() || node->children[0] == nullptr) {
    return node;
  }

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));
  const LogicalProperties& child_props = deriver.Derive(*node->children[0]);

  const BindingSet out_set(node->bindings.begin(), node->bindings.end());
  if (child_props.HasUniqueKeySubsetOf(out_set, /*require_strict=*/true)) {
    return std::move(node->children[0]);
  }

  return node;
}

// -----------------------------------------------------------------------------
// Rewrite 4: `GROUP BY` Functional-Dependency Key Pruning (via `any_value`)
// -----------------------------------------------------------------------------
//
// For standard single-set `LogicalAggregate` (`grouping_sets.empty()` and
// `grouping_func_args.empty()`, `group_by.size() >= 2`):
//   - Greedily tests direct `BoundColumnRefExpr` grouping keys from right to
//     left while always preserving at least ONE grouping key (never reducing a
//     grouped aggregate to an ungrouped `GROUP BY ()`, which synthesizes 1 row
//     on empty input!).
//   - Drops a redundant key if it is a duplicate of an earlier kept key OR
//     `child_props.Determines(remaining_keys, b_j, child->bindings)` holds.
//   - Pruned keys still referenced above `LogicalAggregate` (`needed_above`)
//     are converted into O(1) `ANY_VALUE(col)` aggregates carrying the exact
//     original `ColumnBinding` and `ColumnSchema` (zero parent remapping!).
//   - Pruned keys unreferenced above `LogicalAggregate` are dropped outright.
//   - If `parent_requires_positional_order == true` (root, `SUBQUERY`,
//     `UNION`, `SET_OP`, `DISTINCT`, `CTE_ANCHOR`, `RECURSIVE_UNION`), wraps
//     the pruned `LogicalAggregate` in a passthrough `LogicalProjection`
//     restoring the exact original `(schema, bindings)` column order.

std::unique_ptr<LogicalPlanNode> TryPruneGroupByFunctionalDeps(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, const CteLogicalPropertiesMap& cte_props) {
  if (node == nullptr || node->kind != LogicalPlanKind::AGGREGATE) {
    return node;
  }

  auto& agg = static_cast<LogicalAggregate&>(*node);
  if (agg.children.empty() || agg.children[0] == nullptr ||
      !agg.grouping_sets.empty() || !agg.grouping_func_args.empty() ||
      agg.group_by.size() < 2) {
    return node;
  }

  const size_t g_cnt = agg.group_by.size();
  const size_t a_cnt = agg.aggregates.size();
  if (agg.schema.size() != g_cnt + a_cnt ||
      agg.bindings.size() != g_cnt + a_cnt) {
    return node;
  }

  const AggregateFunction* any_val_fn =
      FunctionRegistry::Instance().LookupAggregate("any_value");
  if (any_val_fn == nullptr) {
    return node;
  }

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));
  const LogicalProperties& child_props = deriver.Derive(*agg.children[0]);

  std::vector<std::optional<ColumnBinding>> gb_col_bindings(g_cnt);
  for (size_t i = 0; i < g_cnt; ++i) {
    const BoundExpr* e = agg.group_by[i].get();
    if (e != nullptr && e->kind == BoundExprKind::COLUMN_REF &&
        ExprIsPureAndFaultFree(e)) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
      if (ref.binding.IsValid()) {
        gb_col_bindings[i] = ref.binding;
      }
    }
  }

  std::vector<bool> kept(g_cnt, true);
  size_t kept_count = g_cnt;

  for (size_t rev = g_cnt; rev > 0; --rev) {
    const size_t j = rev - 1;
    if (kept_count <= 1 || !gb_col_bindings[j].has_value()) {
      continue;
    }

    const ColumnBinding target_b = *gb_col_bindings[j];
    BindingSet remaining_cols;
    bool duplicate_of_kept = false;

    for (size_t i = 0; i < g_cnt; ++i) {
      if (i == j || !kept[i] || !gb_col_bindings[i].has_value()) {
        continue;
      }
      if (*gb_col_bindings[i] == target_b) {
        duplicate_of_kept = true;
        break;
      }
      remaining_cols.insert(*gb_col_bindings[i]);
    }

    if (duplicate_of_kept ||
        (!remaining_cols.empty() &&
         child_props.Determines(remaining_cols, target_b,
                                agg.children[0]->bindings))) {
      kept[j] = false;
      --kept_count;
    }
  }

  if (kept_count == g_cnt) {
    return node;
  }

  const std::vector<ColumnSchema> orig_schema = agg.schema;
  const std::vector<ColumnBinding> orig_bindings = agg.bindings;

  std::vector<std::unique_ptr<BoundExpr>> new_group_by;
  std::vector<ColumnSchema> new_gb_schema;
  std::vector<ColumnBinding> new_gb_bindings;
  new_group_by.reserve(kept_count);
  new_gb_schema.reserve(kept_count);
  new_gb_bindings.reserve(kept_count);

  std::vector<std::unique_ptr<BoundAggExpr>> new_aggs;
  std::vector<ColumnSchema> new_agg_schema;
  std::vector<ColumnBinding> new_agg_bindings;
  new_aggs.reserve(a_cnt + (g_cnt - kept_count));
  new_agg_schema.reserve(a_cnt + (g_cnt - kept_count));
  new_agg_bindings.reserve(a_cnt + (g_cnt - kept_count));

  for (size_t i = 0; i < a_cnt; ++i) {
    new_aggs.push_back(std::move(agg.aggregates[i]));
    new_agg_schema.push_back(std::move(agg.schema[g_cnt + i]));
    new_agg_bindings.push_back(agg.bindings[g_cnt + i]);
  }

  for (size_t i = 0; i < g_cnt; ++i) {
    if (kept[i]) {
      new_group_by.push_back(std::move(agg.group_by[i]));
      new_gb_schema.push_back(std::move(agg.schema[i]));
      new_gb_bindings.push_back(agg.bindings[i]);
      continue;
    }

    const bool still_needed = preserve_all || parent_requires_positional_order ||
                              needed_above.contains(agg.bindings[i]);
    if (!still_needed) {
      continue;
    }

    const LogicalType ret_type = agg.group_by[i]->return_type;
    std::vector<std::unique_ptr<BoundExpr>> av_args;
    av_args.push_back(std::move(agg.group_by[i]));
    auto av_agg = std::make_unique<BoundAggExpr>(
        any_val_fn, ret_type, std::move(av_args), /*star=*/false,
        /*distinct=*/false, /*filter=*/nullptr);

    new_aggs.push_back(std::move(av_agg));
    new_agg_schema.push_back(std::move(agg.schema[i]));
    new_agg_bindings.push_back(agg.bindings[i]);
  }

  agg.group_by = std::move(new_group_by);
  agg.aggregates = std::move(new_aggs);

  agg.schema.clear();
  agg.bindings.clear();
  agg.schema.reserve(new_gb_schema.size() + new_agg_schema.size());
  agg.bindings.reserve(new_gb_bindings.size() + new_agg_bindings.size());
  for (size_t i = 0; i < new_gb_schema.size(); ++i) {
    agg.schema.push_back(std::move(new_gb_schema[i]));
    agg.bindings.push_back(new_gb_bindings[i]);
  }
  for (size_t i = 0; i < new_agg_schema.size(); ++i) {
    agg.schema.push_back(std::move(new_agg_schema[i]));
    agg.bindings.push_back(new_agg_bindings[i]);
  }

  if (!parent_requires_positional_order) {
    return node;
  }

  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  proj_exprs.reserve(orig_bindings.size());
  for (size_t i = 0; i < orig_bindings.size(); ++i) {
    proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        orig_bindings[i], orig_schema[i].type, orig_schema[i].name));
  }
  return std::make_unique<LogicalProjection>(
      std::move(proj_exprs), orig_schema, std::move(node),
      AllocateTableIndex(), orig_bindings);
}

// -----------------------------------------------------------------------------
// Rewrite 5: 3VL `CHECK`-Constraint Contradiction Pruning
// -----------------------------------------------------------------------------
//
// In SQL 3VL, a row satisfies `CHECK (E)` iff `E` evaluates to `TRUE` OR
// `UNKNOWN` (`NULL`); a row is rejected ONLY when `E` evaluates to `FALSE`.
// Consequently, a base-table scan `LogicalFilter(..., LogicalGet(tbl))` may be
// folded to empty `LogicalValues` ONLY when:
//   1. `tbl->min_compatible_read_ts <= ctx.snapshot_read_ts` (so older
//      `REPEATABLE READ` snapshots still hit `PhysicalSeqScan` and raise
//      `40001 SERIALIZATION_FAILURE` on row-layout-rewritten tables).
//   2. Only conjuncts in the left-to-right **safe prefix** (before any
//      `MayRaiseRuntimeError`, `VOLATILE`, or `SUBQUERY` conjunct) are used,
//      preserving exact runtime error and volatile side-effect semantics.
//   3. Either the safe prefix contradicts MVCC-visible schema `NOT NULL`
//      constraints, OR some MVCC-visible (`created_commit_ts <=
//      snapshot_read_ts`), pure, param-free `CHECK` constraint is provably
//      `FALSE` (never `TRUE` and never `UNKNOWN`) under the safe prefix.

constexpr size_t kMaxGeneralOrBranchesForCheckPruning = 32;

bool IsFloatNanValue(const Value& v) noexcept {
  return !v.IsNull() && v.Type().id == TypeId::FLOAT8 &&
         std::isnan(v.GetFloat8());
}

bool ExprContainsParam(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::PARAM;
         });
}

bool IsComparisonBinaryOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::NEQ || op == BinaryOp::LT ||
         op == BinaryOp::LTE || op == BinaryOp::GT || op == BinaryOp::GTE;
}

BinaryOp FlipComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

bool EvalNonNullCmp(BinaryOp op, const Value& a, const Value& b) noexcept {
  const int cmp = CompareNonNullSqlValues(a, b);
  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    default:
      return false;
  }
}

struct ValueBound {
  Value val;
  bool inclusive = false;
};

struct ColumnFacts {
  bool is_known_null = false;
  bool is_known_not_null = false;
  std::optional<Value> eq_const;
  std::vector<Value> neq_consts;
  std::optional<ValueBound> lower;
  std::optional<ValueBound> upper;
  std::optional<std::vector<Value>> in_set;

  void TightenLower(const Value& v, bool inc) {
    if (!lower.has_value()) {
      lower = ValueBound{v, inc};
      return;
    }
    const int cmp = CompareNonNullSqlValues(v, lower->val);
    if (cmp > 0 || (cmp == 0 && !inc)) {
      lower = ValueBound{v, inc};
    }
  }

  void TightenUpper(const Value& v, bool inc) {
    if (!upper.has_value()) {
      upper = ValueBound{v, inc};
      return;
    }
    const int cmp = CompareNonNullSqlValues(v, upper->val);
    if (cmp < 0 || (cmp == 0 && !inc)) {
      upper = ValueBound{v, inc};
    }
  }

  [[nodiscard]] bool ValueSatisfiesBounds(const Value& v) const noexcept {
    if (eq_const.has_value() && CompareNonNullSqlValues(v, *eq_const) != 0) {
      return false;
    }
    for (const Value& neq : neq_consts) {
      if (CompareNonNullSqlValues(v, neq) == 0) {
        return false;
      }
    }
    if (lower.has_value()) {
      const int c = CompareNonNullSqlValues(v, lower->val);
      if (c < 0 || (c == 0 && !lower->inclusive)) {
        return false;
      }
    }
    if (upper.has_value()) {
      const int c = CompareNonNullSqlValues(v, upper->val);
      if (c > 0 || (c == 0 && !upper->inclusive)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool IsContradicted() const noexcept {
    if (is_known_null && is_known_not_null) {
      return true;
    }
    if (lower.has_value() && upper.has_value()) {
      const int cmp = CompareNonNullSqlValues(lower->val, upper->val);
      if (cmp > 0 || (cmp == 0 && (!lower->inclusive || !upper->inclusive))) {
        return true;
      }
    }
    if (eq_const.has_value() && !ValueSatisfiesBounds(*eq_const)) {
      return true;
    }
    if (in_set.has_value()) {
      bool any_viable = false;
      for (const Value& v : *in_set) {
        if (ValueSatisfiesBounds(v)) {
          any_viable = true;
          break;
        }
      }
      if (!any_viable) {
        return true;
      }
    }
    return false;
  }
};

struct PairColRel {
  ColumnBinding lhs;
  ColumnBinding rhs;
  BinaryOp op;
};

// Extracts all flattened `OR` disjunct views without cloning.
void CollectOrDisjunctViews(const BoundExpr* expr,
                            std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        CollectOrDisjunctViews(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Recognizes a homogeneous `OR` chain `[col = c1, col = c2, ...]` (the exact
// AST produced by RockSQL's parser for `col IN (c1, ..., ck)`) of arbitrary
// length with zero NULL/NaN literals.
bool TryExtractHomogeneousInOr(const BoundExpr* expr, ColumnBinding* out_col,
                               std::vector<Value>* out_vals) {
  std::vector<const BoundExpr*> branches;
  CollectOrDisjunctViews(expr, &branches);
  if (branches.size() < 2) {
    return false;
  }

  ColumnBinding common_col;
  LogicalType common_type{TypeId::INVALID};
  std::vector<Value> vals;
  vals.reserve(branches.size());

  for (const BoundExpr* br : branches) {
    if (br == nullptr || br->kind != BoundExprKind::BINARY) {
      return false;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*br);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
      return false;
    }

    const BoundColumnRefExpr* col_ref = nullptr;
    const BoundConstantExpr* c_expr = nullptr;
    if (bin.left->kind == BoundExprKind::COLUMN_REF &&
        bin.right->kind == BoundExprKind::CONSTANT) {
      col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
      c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
    } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
               bin.left->kind == BoundExprKind::CONSTANT) {
      col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
      c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    } else {
      return false;
    }

    if (!col_ref->binding.IsValid() || c_expr->value.IsNull() ||
        IsFloatNanValue(c_expr->value) ||
        col_ref->return_type != c_expr->value.Type()) {
      return false;
    }

    if (!common_col.IsValid()) {
      common_col = col_ref->binding;
      common_type = col_ref->return_type;
    } else if (col_ref->binding != common_col ||
               col_ref->return_type != common_type) {
      return false;
    }

    vals.push_back(c_expr->value);
  }

  *out_col = common_col;
  *out_vals = std::move(vals);
  return true;
}

struct ScanFactBase {
  std::unordered_map<ColumnBinding, ColumnFacts> cols;
  std::vector<PairColRel> pair_rels;
  std::vector<const BoundExpr*> general_or_conjuncts;

  void IngestExpr(const BoundExpr* expr, bool record_general_or) {
    if (expr == nullptr) {
      return;
    }

    if (expr->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          IngestExpr(arg.get(), record_general_or);
        }
        return;
      }
      if (b.op == BoolOp::OR) {
        ColumnBinding in_col;
        std::vector<Value> in_vals;
        if (TryExtractHomogeneousInOr(expr, &in_col, &in_vals)) {
          ColumnFacts& cf = cols[in_col];
          cf.is_known_not_null = true;
          if (!cf.in_set.has_value()) {
            cf.in_set = std::move(in_vals);
          } else {
            // Intersect with existing `in_set`.
            std::vector<Value> inter;
            for (const Value& v : *cf.in_set) {
              for (const Value& u : in_vals) {
                if (CompareNonNullSqlValues(v, u) == 0) {
                  inter.push_back(v);
                  break;
                }
              }
            }
            cf.in_set = std::move(inter);
          }
        } else if (record_general_or) {
          general_or_conjuncts.push_back(expr);
        }
        return;
      }
      if (b.op == BoolOp::NOT && b.args.size() == 1 && b.args[0] != nullptr) {
        // Normalize simple negated comparisons (`NOT (x = 5)` -> `x != 5`,
        // `NOT (x IS NULL)` -> `x IS NOT NULL`).
        const BoundExpr* inner = b.args[0].get();
        if (inner->kind == BoundExprKind::NULL_TEST) {
          const auto& nt = static_cast<const BoundNullTestExpr&>(*inner);
          if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF) {
            const auto& ref = static_cast<const BoundColumnRefExpr&>(*nt.arg);
            if (ref.binding.IsValid()) {
              if (nt.op == NullTestOp::IS_NULL) {
                cols[ref.binding].is_known_not_null = true;
              } else {
                cols[ref.binding].is_known_null = true;
              }
            }
          }
        }
        return;
      }
      return;
    }

    if (expr->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*nt.arg);
        if (ref.binding.IsValid()) {
          if (nt.op == NullTestOp::IS_NULL) {
            cols[ref.binding].is_known_null = true;
          } else {
            cols[ref.binding].is_known_not_null = true;
          }
        }
      }
      return;
    }

    if (expr->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
      if (!IsComparisonBinaryOp(bin.op) || bin.left == nullptr ||
          bin.right == nullptr) {
        return;
      }

      // Column vs Constant (or Constant vs Column).
      const BoundColumnRefExpr* col_ref = nullptr;
      const BoundConstantExpr* c_expr = nullptr;
      BinaryOp norm_op = bin.op;

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
      } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                 bin.left->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        norm_op = FlipComparisonOp(bin.op);
      }

      if (col_ref != nullptr && c_expr != nullptr) {
        if (!col_ref->binding.IsValid() || c_expr->value.IsNull() ||
            IsFloatNanValue(c_expr->value) ||
            col_ref->return_type != c_expr->value.Type()) {
          return;
        }
        ColumnFacts& cf = cols[col_ref->binding];
        cf.is_known_not_null = true;
        switch (norm_op) {
          case BinaryOp::EQ:
            if (!cf.eq_const.has_value()) {
              cf.eq_const = c_expr->value;
            } else if (CompareNonNullSqlValues(*cf.eq_const, c_expr->value) !=
                       0) {
              // Conflicting equalities -> record tight contradictory bounds.
              cf.neq_consts.push_back(*cf.eq_const);
            }
            cf.TightenLower(c_expr->value, /*inc=*/true);
            cf.TightenUpper(c_expr->value, /*inc=*/true);
            break;
          case BinaryOp::NEQ:
            cf.neq_consts.push_back(c_expr->value);
            break;
          case BinaryOp::GT:
            cf.TightenLower(c_expr->value, /*inc=*/false);
            break;
          case BinaryOp::GTE:
            cf.TightenLower(c_expr->value, /*inc=*/true);
            break;
          case BinaryOp::LT:
            cf.TightenUpper(c_expr->value, /*inc=*/false);
            break;
          case BinaryOp::LTE:
            cf.TightenUpper(c_expr->value, /*inc=*/true);
            break;
          default:
            break;
        }
        return;
      }

      // Column vs Column (exact same type).
      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (lref.binding.IsValid() && rref.binding.IsValid() &&
            lref.return_type == rref.return_type) {
          cols[lref.binding].is_known_not_null = true;
          cols[rref.binding].is_known_not_null = true;
          pair_rels.push_back(PairColRel{lref.binding, rref.binding, bin.op});
          pair_rels.push_back(
              PairColRel{rref.binding, lref.binding, FlipComparisonOp(bin.op)});
        }
        return;
      }

      // Any other strict comparison on a direct column ref (e.g. `col = $1`)
      // still guarantees the column is non-NULL for rows passing the filter.
      if (bin.left->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        if (ref.binding.IsValid()) {
          cols[ref.binding].is_known_not_null = true;
        }
      }
      if (bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (ref.binding.IsValid()) {
          cols[ref.binding].is_known_not_null = true;
        }
      }
    }
  }

  [[nodiscard]] const ColumnFacts* FindCol(ColumnBinding b) const noexcept {
    const auto it = cols.find(b);
    return (it == cols.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] bool IsContradicted() const noexcept {
    for (const auto& [b, cf] : cols) {
      if (cf.IsContradicted()) {
        return true;
      }
    }
    return false;
  }
};

// Forward declarations for mutually recursive 3VL refutation predicates.
bool IsGuaranteedTrue(const BoundExpr& expr, const ScanFactBase& facts) noexcept;
bool IsGuaranteedFalse(const BoundExpr& expr,
                       const ScanFactBase& facts) noexcept;

// Checks whether `col_val op c_val` is provably FALSE for every value admitted
// by `cf` (caller has already verified `cf.is_known_not_null == true`).
bool ColCmpConstGuaranteedFalse(BinaryOp op, const ColumnFacts& cf,
                                const Value& c_val) noexcept {
  if (cf.eq_const.has_value()) {
    return !EvalNonNullCmp(op, *cf.eq_const, c_val);
  }
  if (cf.in_set.has_value()) {
    for (const Value& v : *cf.in_set) {
      if (cf.ValueSatisfiesBounds(v) && EvalNonNullCmp(op, v, c_val)) {
        return false;
      }
    }
    return true;
  }

  switch (op) {
    case BinaryOp::EQ:
      // `col = c` is guaranteed FALSE if `c` itself violates `cf`'s bounds or
      // appears in `cf.neq_consts`.
      return !cf.ValueSatisfiesBounds(c_val);

    case BinaryOp::NEQ:
      // `col != c` is guaranteed FALSE only if `col` is pinned to `c`.
      if (cf.lower.has_value() && cf.upper.has_value() &&
          cf.lower->inclusive && cf.upper->inclusive &&
          CompareNonNullSqlValues(cf.lower->val, c_val) == 0 &&
          CompareNonNullSqlValues(cf.upper->val, c_val) == 0) {
        return true;
      }
      return false;

    case BinaryOp::GT:
      // `col > c` is guaranteed FALSE when `upper <= c` (whether inclusive or
      // exclusive: if `col <= c`, `col > c` is always FALSE).
      return cf.upper.has_value() &&
             CompareNonNullSqlValues(cf.upper->val, c_val) <= 0;

    case BinaryOp::GTE:
      // `col >= c` is guaranteed FALSE when `upper < c` or (`upper == c` and
      // exclusive).
      if (cf.upper.has_value()) {
        const int cmp = CompareNonNullSqlValues(cf.upper->val, c_val);
        return cmp < 0 || (cmp == 0 && !cf.upper->inclusive);
      }
      return false;

    case BinaryOp::LT:
      // `col < c` is guaranteed FALSE when `lower >= c`.
      return cf.lower.has_value() &&
             CompareNonNullSqlValues(cf.lower->val, c_val) >= 0;

    case BinaryOp::LTE:
      // `col <= c` is guaranteed FALSE when `lower > c` or (`lower == c` and
      // exclusive).
      if (cf.lower.has_value()) {
        const int cmp = CompareNonNullSqlValues(cf.lower->val, c_val);
        return cmp > 0 || (cmp == 0 && !cf.lower->inclusive);
      }
      return false;

    default:
      return false;
  }
}

// Checks whether `col_val op c_val` is provably TRUE for every value admitted
// by `cf` (caller has already verified `cf.is_known_not_null == true`).
bool ColCmpConstGuaranteedTrue(BinaryOp op, const ColumnFacts& cf,
                               const Value& c_val) noexcept {
  if (cf.eq_const.has_value()) {
    return EvalNonNullCmp(op, *cf.eq_const, c_val);
  }
  if (cf.in_set.has_value()) {
    bool any_viable = false;
    for (const Value& v : *cf.in_set) {
      if (!cf.ValueSatisfiesBounds(v)) {
        continue;
      }
      any_viable = true;
      if (!EvalNonNullCmp(op, v, c_val)) {
        return false;
      }
    }
    return any_viable;
  }

  switch (op) {
    case BinaryOp::EQ:
      return cf.lower.has_value() && cf.upper.has_value() &&
             cf.lower->inclusive && cf.upper->inclusive &&
             CompareNonNullSqlValues(cf.lower->val, c_val) == 0 &&
             CompareNonNullSqlValues(cf.upper->val, c_val) == 0;

    case BinaryOp::NEQ:
      return !cf.ValueSatisfiesBounds(c_val);

    case BinaryOp::GT:
      if (cf.lower.has_value()) {
        const int cmp = CompareNonNullSqlValues(cf.lower->val, c_val);
        return cmp > 0 || (cmp == 0 && !cf.lower->inclusive);
      }
      return false;

    case BinaryOp::GTE:
      return cf.lower.has_value() &&
             CompareNonNullSqlValues(cf.lower->val, c_val) >= 0;

    case BinaryOp::LT:
      if (cf.upper.has_value()) {
        const int cmp = CompareNonNullSqlValues(cf.upper->val, c_val);
        return cmp < 0 || (cmp == 0 && !cf.upper->inclusive);
      }
      return false;

    case BinaryOp::LTE:
      return cf.upper.has_value() &&
             CompareNonNullSqlValues(cf.upper->val, c_val) <= 0;

    default:
      return false;
  }
}

// Checks whether a direct relation `fact_op` (`a fact_op b`) proves `chk_op`
// (`a chk_op b`) is strictly FALSE (both operands non-NULL).
bool PairRelRefutes(BinaryOp fact_op, BinaryOp chk_op) noexcept {
  switch (chk_op) {
    case BinaryOp::LT:
      return fact_op == BinaryOp::EQ || fact_op == BinaryOp::GT ||
             fact_op == BinaryOp::GTE;
    case BinaryOp::LTE:
      return fact_op == BinaryOp::GT;
    case BinaryOp::GT:
      return fact_op == BinaryOp::EQ || fact_op == BinaryOp::LT ||
             fact_op == BinaryOp::LTE;
    case BinaryOp::GTE:
      return fact_op == BinaryOp::LT;
    case BinaryOp::EQ:
      return fact_op == BinaryOp::NEQ || fact_op == BinaryOp::LT ||
             fact_op == BinaryOp::GT;
    case BinaryOp::NEQ:
      return fact_op == BinaryOp::EQ;
    default:
      return false;
  }
}

bool PairRelImplies(BinaryOp fact_op, BinaryOp chk_op) noexcept {
  switch (chk_op) {
    case BinaryOp::EQ:
      return fact_op == BinaryOp::EQ;
    case BinaryOp::NEQ:
      return fact_op == BinaryOp::NEQ || fact_op == BinaryOp::LT ||
             fact_op == BinaryOp::GT;
    case BinaryOp::LT:
      return fact_op == BinaryOp::LT;
    case BinaryOp::LTE:
      return fact_op == BinaryOp::LT || fact_op == BinaryOp::LTE ||
             fact_op == BinaryOp::EQ;
    case BinaryOp::GT:
      return fact_op == BinaryOp::GT;
    case BinaryOp::GTE:
      return fact_op == BinaryOp::GT || fact_op == BinaryOp::GTE ||
             fact_op == BinaryOp::EQ;
    default:
      return false;
  }
}

bool IsGuaranteedFalse(const BoundExpr& expr,
                       const ScanFactBase& facts) noexcept {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      return !c.value.IsNull() && c.value.Type().id == TypeId::BOOLEAN &&
             !c.value.GetBool();
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      if (b.op == BoolOp::AND) {
        // SQL 3VL: `FALSE AND anything == FALSE`.
        for (const auto& arg : b.args) {
          if (arg != nullptr && IsGuaranteedFalse(*arg, facts)) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::OR) {
        // SQL 3VL: `OR` is `FALSE` iff EVERY disjunct is provably `FALSE`.
        if (b.args.empty()) {
          return false;
        }
        for (const auto& arg : b.args) {
          if (arg == nullptr || !IsGuaranteedFalse(*arg, facts)) {
            return false;
          }
        }
        return true;
      }
      if (b.op == BoolOp::NOT) {
        return b.args.size() == 1 && b.args[0] != nullptr &&
               IsGuaranteedTrue(*b.args[0], facts);
      }
      return false;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      if (nt.arg == nullptr || nt.arg->kind != BoundExprKind::COLUMN_REF) {
        return false;
      }
      const ColumnFacts* cf =
          facts.FindCol(static_cast<const BoundColumnRefExpr&>(*nt.arg).binding);
      if (cf == nullptr) {
        return false;
      }
      return (nt.op == NullTestOp::IS_NOT_NULL) ? cf->is_known_null
                                                : cf->is_known_not_null;
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      if (!IsComparisonBinaryOp(bin.op) || bin.left == nullptr ||
          bin.right == nullptr) {
        return false;
      }

      // Column op Constant (or flipped).
      const BoundColumnRefExpr* col_ref = nullptr;
      const BoundConstantExpr* c_expr = nullptr;
      BinaryOp norm_op = bin.op;

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
      } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                 bin.left->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        norm_op = FlipComparisonOp(bin.op);
      }

      if (col_ref != nullptr && c_expr != nullptr) {
        if (c_expr->value.IsNull() || IsFloatNanValue(c_expr->value) ||
            col_ref->return_type != c_expr->value.Type()) {
          return false;
        }
        const ColumnFacts* cf = facts.FindCol(col_ref->binding);
        if (cf == nullptr || !cf->is_known_not_null) {
          // Nullable column could evaluate to `UNKNOWN`, which passes CHECK!
          return false;
        }
        return ColCmpConstGuaranteedFalse(norm_op, *cf, c_expr->value);
      }

      // Cross-column comparison (`a < b`, `a <= b`, `a = b`, `a != b`, ...).
      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (lref.return_type != rref.return_type) {
          return false;
        }
        const ColumnFacts* lf = facts.FindCol(lref.binding);
        const ColumnFacts* rf = facts.FindCol(rref.binding);
        if (lf == nullptr || rf == nullptr || !lf->is_known_not_null ||
            !rf->is_known_not_null) {
          return false;
        }

        // Direct pair facts.
        for (const PairColRel& pr : facts.pair_rels) {
          if (pr.lhs == lref.binding && pr.rhs == rref.binding &&
              PairRelRefutes(pr.op, bin.op)) {
            return true;
          }
        }

        // Cross-column interval bounds (e.g. `a >= 10` and `b <= 5` refutes
        // `a < b`, `a <= b`, and `a = b`).
        if (lf->lower.has_value() && rf->upper.has_value()) {
          const int cmp =
              CompareNonNullSqlValues(lf->lower->val, rf->upper->val);
          const bool strict_gt =
              cmp > 0 ||
              (cmp == 0 && (!lf->lower->inclusive || !rf->upper->inclusive));
          if (bin.op == BinaryOp::LT && cmp >= 0) {
            return true;
          }
          if ((bin.op == BinaryOp::LTE || bin.op == BinaryOp::EQ) &&
              strict_gt) {
            return true;
          }
        }
        if (lf->upper.has_value() && rf->lower.has_value()) {
          const int cmp =
              CompareNonNullSqlValues(lf->upper->val, rf->lower->val);
          const bool strict_lt =
              cmp < 0 ||
              (cmp == 0 && (!lf->upper->inclusive || !rf->lower->inclusive));
          if (bin.op == BinaryOp::GT && cmp <= 0) {
            return true;
          }
          if ((bin.op == BinaryOp::GTE || bin.op == BinaryOp::EQ) &&
              strict_lt) {
            return true;
          }
        }
      }
      return false;
    }

    default:
      return false;
  }
}

bool IsGuaranteedTrue(const BoundExpr& expr,
                      const ScanFactBase& facts) noexcept {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      return !c.value.IsNull() && c.value.Type().id == TypeId::BOOLEAN &&
             c.value.GetBool();
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      if (b.op == BoolOp::AND) {
        if (b.args.empty()) {
          return false;
        }
        for (const auto& arg : b.args) {
          if (arg == nullptr || !IsGuaranteedTrue(*arg, facts)) {
            return false;
          }
        }
        return true;
      }
      if (b.op == BoolOp::OR) {
        for (const auto& arg : b.args) {
          if (arg != nullptr && IsGuaranteedTrue(*arg, facts)) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::NOT) {
        return b.args.size() == 1 && b.args[0] != nullptr &&
               IsGuaranteedFalse(*b.args[0], facts);
      }
      return false;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      if (nt.arg == nullptr || nt.arg->kind != BoundExprKind::COLUMN_REF) {
        return false;
      }
      const ColumnFacts* cf =
          facts.FindCol(static_cast<const BoundColumnRefExpr&>(*nt.arg).binding);
      if (cf == nullptr) {
        return false;
      }
      return (nt.op == NullTestOp::IS_NULL) ? cf->is_known_null
                                            : cf->is_known_not_null;
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      if (!IsComparisonBinaryOp(bin.op) || bin.left == nullptr ||
          bin.right == nullptr) {
        return false;
      }

      const BoundColumnRefExpr* col_ref = nullptr;
      const BoundConstantExpr* c_expr = nullptr;
      BinaryOp norm_op = bin.op;

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
      } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                 bin.left->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        norm_op = FlipComparisonOp(bin.op);
      }

      if (col_ref != nullptr && c_expr != nullptr) {
        if (c_expr->value.IsNull() || IsFloatNanValue(c_expr->value) ||
            col_ref->return_type != c_expr->value.Type()) {
          return false;
        }
        const ColumnFacts* cf = facts.FindCol(col_ref->binding);
        if (cf == nullptr || !cf->is_known_not_null) {
          return false;
        }
        return ColCmpConstGuaranteedTrue(norm_op, *cf, c_expr->value);
      }

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (lref.return_type != rref.return_type) {
          return false;
        }
        const ColumnFacts* lf = facts.FindCol(lref.binding);
        const ColumnFacts* rf = facts.FindCol(rref.binding);
        if (lf == nullptr || rf == nullptr || !lf->is_known_not_null ||
            !rf->is_known_not_null) {
          return false;
        }
        for (const PairColRel& pr : facts.pair_rels) {
          if (pr.lhs == lref.binding && pr.rhs == rref.binding &&
              PairRelImplies(pr.op, bin.op)) {
            return true;
          }
        }
      }
      return false;
    }

    default:
      return false;
  }
}

bool FactsContradictAnyCheck(
    const ScanFactBase& facts,
    const std::vector<const BoundExpr*>& eligible_checks) noexcept {
  if (facts.IsContradicted()) {
    return true;
  }
  for (const BoundExpr* chk_expr : eligible_checks) {
    if (chk_expr != nullptr && IsGuaranteedFalse(*chk_expr, facts)) {
      return true;
    }
  }
  return false;
}

std::unique_ptr<LogicalPlanNode> TryPruneFilterOverGetByCheckConstraints(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx) {
  if (node == nullptr || node->kind != LogicalPlanKind::FILTER) {
    return node;
  }

  // Walk down consecutive `LogicalFilter` nodes to locate a direct leaf
  // `LogicalGet`, collecting predicates in execution order (innermost first,
  // outermost last).
  std::vector<const LogicalFilter*> filter_chain;
  const LogicalPlanNode* cur = node.get();
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* f = static_cast<const LogicalFilter*>(cur);
    filter_chain.push_back(f);
    cur = f->children.empty() ? nullptr : f->children[0].get();
  }
  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return node;
  }

  const auto& get = static_cast<const LogicalGet&>(*cur);
  if (get.table == nullptr ||
      get.table->min_compatible_read_ts > ctx.snapshot_read_ts) {
    return node;
  }

  // Collect MVCC-visible, pure, subquery-free, param-free CHECK expressions.
  std::vector<const BoundExpr*> eligible_checks;
  eligible_checks.reserve(get.check_constraints.size());
  for (const BoundCheckConstraint& chk : get.check_constraints) {
    if (chk.created_commit_ts <= ctx.snapshot_read_ts && chk.expr != nullptr &&
        !ExprContainsVolatile(chk.expr.get()) &&
        !ExprContainsSubquery(chk.expr.get()) &&
        !ExprContainsParam(chk.expr.get())) {
      eligible_checks.push_back(chk.expr.get());
    }
  }

  // Seed `ScanFactBase` with MVCC-visible schema `NOT NULL` columns.
  ScanFactBase facts;
  for (uint32_t col_idx : get.projected_col_indices) {
    if (col_idx < get.table->columns.size()) {
      const ColumnDef& col = get.table->columns[col_idx];
      if (!col.nullable && col.not_null_commit_ts <= ctx.snapshot_read_ts) {
        facts.cols[ColumnBinding{get.table_index, col_idx}].is_known_not_null =
            true;
      }
    }
  }

  // Ingest ONLY the left-to-right **safe prefix** of filter conjuncts (in
  // execution order, innermost filter first) until the FIRST potentially
  // faulting, volatile, or subquery conjunct.
  bool stop_at_unsafe = false;
  for (auto it = filter_chain.rbegin();
       it != filter_chain.rend() && !stop_at_unsafe; ++it) {
    std::vector<const BoundExpr*> conjs;
    CollectAndConjunctViews((*it)->predicate.get(), &conjs);
    for (const BoundExpr* conj : conjs) {
      if (conj == nullptr) {
        continue;
      }
      if (!ExprIsPureAndFaultFree(conj)) {
        stop_at_unsafe = true;
        break;
      }
      facts.IngestExpr(conj, /*record_general_or=*/true);
    }
  }

  bool refuted = FactsContradictAnyCheck(facts, eligible_checks);

  // If the conjunction alone did not refute, test general `OR` disjuncts in
  // the safe prefix (`m <= 32`): if EVERY disjunct is refuted, the scan is
  // provably empty!
  if (!refuted) {
    for (const BoundExpr* or_expr : facts.general_or_conjuncts) {
      std::vector<const BoundExpr*> branches;
      CollectOrDisjunctViews(or_expr, &branches);
      if (branches.empty() ||
          branches.size() > kMaxGeneralOrBranchesForCheckPruning) {
        continue;
      }

      bool all_branches_refuted = true;
      for (const BoundExpr* br : branches) {
        ScanFactBase branch_facts = facts;
        branch_facts.general_or_conjuncts.clear();
        branch_facts.IngestExpr(br, /*record_general_or=*/false);
        if (!FactsContradictAnyCheck(branch_facts, eligible_checks)) {
          all_branches_refuted = false;
          break;
        }
      }
      if (all_branches_refuted) {
        refuted = true;
        break;
      }
    }
  }

  if (!refuted) {
    return node;
  }

  // Fold the provably unsatisfiable scan to an empty `LogicalValues` preserving
  // exact `(schema, bindings)` for parent joins, aggregates, and DML sinks.
  return std::make_unique<LogicalValues>(
      node->schema, std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
      AllocateTableIndex(), node->bindings);
}

// -----------------------------------------------------------------------------
// Recursive Top-Down + Bottom-Up Driver
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> RewriteNode(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    const BindingSet& non_substitutable, bool block_all_substitutions,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, CteLogicalPropertiesMap* cte_props,
    BindingReplacementMap* out_subs) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      BindingSet child_needed;
      bool has_subq = false;
      const size_t n = std::min(proj.expressions.size(), proj.bindings.size());
      for (size_t i = 0; i < n; ++i) {
        const BoundExpr* e = proj.expressions[i].get();
        if (ExprContainsSubquery(e)) {
          has_subq = true;
        }
        // Only demand child columns for outputs actually needed above this
        // projection (or when `preserve_all` is set, or when the expression is
        // volatile/faulting/subquery so its side effects cannot be dropped).
        // This allows views (`LogicalSubquery(LogicalProjection(Joins))`) to
        // shed unused joined tables cleanly.
        if (preserve_all || needed_above.contains(proj.bindings[i]) ||
            !ExprIsPureAndFaultFree(e)) {
          CollectReferencedBindings(e, &child_needed);
        }
      }
      for (size_t i = n; i < proj.expressions.size(); ++i) {
        CollectReferencedBindings(proj.expressions[i].get(), &child_needed);
        if (ExprContainsSubquery(proj.expressions[i].get())) {
          has_subq = true;
        }
      }

      if (!proj.children.empty() && proj.children[0] != nullptr) {
        BindingReplacementMap child_subs;
        proj.children[0] = RewriteNode(
            std::move(proj.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs);
        ApplyBindingReplacementsToNode(&proj, child_subs);

        // If an unreferenced pure output expression referenced a binding from
        // an eliminated join child, replace that unused slot with a typed NULL
        // constant so positional `(schema, bindings)` remain valid until Stage
        // 4 `ColumnPruning` strips unused derived-table columns.
        const BindingSet live_child_bindings(
            proj.children[0]->bindings.begin(),
            proj.children[0]->bindings.end());
        for (size_t i = 0; i < n && i < proj.schema.size(); ++i) {
          if (preserve_all || needed_above.contains(proj.bindings[i]) ||
              !ExprIsPureAndFaultFree(proj.expressions[i].get())) {
            continue;
          }
          BindingSet refs;
          CollectReferencedBindings(proj.expressions[i].get(), &refs);
          bool dangling = false;
          for (const ColumnBinding& r : refs) {
            if (!live_child_bindings.contains(r)) {
              dangling = true;
              break;
            }
          }
          if (dangling) {
            proj.expressions[i] = std::make_unique<BoundConstantExpr>(
                Value::Null(proj.schema[i].type));
          }
        }
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto& filt = static_cast<LogicalFilter&>(*node);
      BindingSet child_needed = needed_above;
      CollectReferencedBindings(filt.predicate.get(), &child_needed);
      const bool has_subq = ExprContainsSubquery(filt.predicate.get());

      if (!filt.children.empty() && filt.children[0] != nullptr) {
        BindingReplacementMap child_subs;
        filt.children[0] = RewriteNode(
            std::move(filt.children[0]), child_needed, non_substitutable,
            block_all_substitutions || has_subq, preserve_all || has_subq,
            parent_requires_positional_order, ctx, cte_props, &child_subs);
        ApplyBindingReplacementsToNode(&filt, child_subs);
        filt.schema = filt.children[0]->schema;
        filt.bindings = filt.children[0]->bindings;
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      return TryPruneFilterOverGetByCheckConstraints(std::move(node), ctx);
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT: {
      BindingSet child_needed = needed_above;
      bool has_subq = false;
      ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprContainsSubquery(&expr)) {
          has_subq = true;
        }
      });

      if (!node->children.empty() && node->children[0] != nullptr) {
        BindingReplacementMap child_subs;
        node->children[0] = RewriteNode(
            std::move(node->children[0]), child_needed, non_substitutable,
            block_all_substitutions || has_subq, preserve_all || has_subq,
            parent_requires_positional_order, ctx, cte_props, &child_subs);
        ApplyBindingReplacementsToNode(node.get(), child_subs);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      return node;
    }

    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      LogicalPlanNode& win = *node;
      BindingSet child_needed = needed_above;
      bool has_subq = false;
      ForEachLogicalNodeExpr(win, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprContainsSubquery(&expr)) {
          has_subq = true;
        }
      });

      if (!win.children.empty() && win.children[0] != nullptr) {
        const size_t old_child_cols = win.children[0]->bindings.size();
        std::vector<ColumnSchema> win_schemas;
        std::vector<ColumnBinding> win_bindings;
        if (win.schema.size() >= old_child_cols &&
            win.bindings.size() >= old_child_cols) {
          win_schemas.assign(win.schema.begin() + old_child_cols,
                             win.schema.end());
          win_bindings.assign(win.bindings.begin() + old_child_cols,
                              win.bindings.end());
        }

        BindingReplacementMap child_subs;
        win.children[0] = RewriteNode(
            std::move(win.children[0]), child_needed, non_substitutable,
            block_all_substitutions || has_subq, preserve_all || has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs);
        ApplyBindingReplacementsToNode(&win, child_subs);

        win.schema = win.children[0]->schema;
        win.bindings = win.children[0]->bindings;
        win.schema.insert(win.schema.end(), win_schemas.begin(),
                          win_schemas.end());
        win.bindings.insert(win.bindings.end(), win_bindings.begin(),
                            win_bindings.end());
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (!sub.children.empty() && sub.children[0] != nullptr) {
        BindingSet child_needed;
        const auto& inner_b = sub.children[0]->bindings;
        for (size_t i = 0; i < sub.bindings.size() && i < inner_b.size(); ++i) {
          if (preserve_all || needed_above.contains(sub.bindings[i])) {
            child_needed.insert(inner_b[i]);
          }
        }
        BindingReplacementMap child_subs;
        sub.children[0] = RewriteNode(
            std::move(sub.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/false, preserve_all,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &child_subs);
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        BindingSet child_needed(node->bindings.begin(), node->bindings.end());
        BindingReplacementMap child_subs;
        node->children[0] = RewriteNode(
            std::move(node->children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &child_subs);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return TryEliminateRedundantDistinct(std::move(node), ctx, *cte_props);
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      BindingSet child_needed;
      bool has_subq = false;
      ForEachLogicalNodeExpr(agg, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprContainsSubquery(&expr)) {
          has_subq = true;
        }
      });

      if (!agg.children.empty() && agg.children[0] != nullptr) {
        BindingReplacementMap child_subs;
        agg.children[0] = RewriteNode(
            std::move(agg.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs);
        ApplyBindingReplacementsToNode(&agg, child_subs);
      }
      return TryPruneGroupByFunctionalDeps(
          std::move(node), needed_above, preserve_all,
          parent_requires_positional_order, ctx, *cte_props);
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      BindingSet child_needed = needed_above;
      bool has_subq = false;
      ForEachLogicalNodeExpr(join, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprContainsSubquery(&expr)) {
          has_subq = true;
        }
      });

      BindingReplacementMap child_subs;
      for (auto& ch : join.children) {
        if (ch != nullptr) {
          ch = RewriteNode(std::move(ch), child_needed, non_substitutable,
                           block_all_substitutions || has_subq,
                           preserve_all || has_subq,
                           /*parent_requires_positional_order=*/false, ctx,
                           cte_props, &child_subs);
        }
      }
      ApplyBindingReplacementsToNode(&join, child_subs);

      if (join.children.size() >= 2 && join.children[0] != nullptr &&
          join.children[1] != nullptr) {
        join.schema = LogicalJoin::JoinOutputSchema(
            join.join_type, join.children[0]->schema, join.children[1]->schema,
            join.mark_col_name);
        join.bindings = LogicalJoin::JoinOutputBindings(
            join.join_type, join.children[0]->bindings,
            join.children[1]->bindings, join.mark_binding);
      }

      // Attempt Rewrite 1 (`LEFT` / `RIGHT` elimination) and Rewrite 2
      // (`FK + NOT NULL` `INNER` elimination) after children have been
      // simplified.
      BindingReplacementMap self_subs;
      std::unique_ptr<LogicalPlanNode> out = TryEliminateOuterJoin(
          std::move(node), needed_above, preserve_all,
          parent_requires_positional_order, ctx, *cte_props);
      if (out != nullptr && out->kind == LogicalPlanKind::JOIN) {
        out = TryEliminateFkInnerJoin(
            std::move(out), needed_above, non_substitutable,
            block_all_substitutions, preserve_all,
            parent_requires_positional_order, ctx, *cte_props, &self_subs);
      }

      // Compose transitive substitutions: if `child_subs` mapped `a -> b` and
      // `self_subs` mapped `b -> c`, resolve `a -> c`.
      for (auto& [old_b, rep] : child_subs) {
        if (const auto it = self_subs.find(rep.target_binding);
            it != self_subs.end()) {
          rep = it->second;
        }
        out_subs->emplace(old_b, std::move(rep));
      }
      for (auto& [old_b, rep] : self_subs) {
        out_subs->emplace(old_b, std::move(rep));
      }
      return out;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      BindingSet child_needed = needed_above;
      BindingSet child_non_sub = non_substitutable;
      bool has_subq = false;
      ForEachLogicalNodeExpr(dj, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprContainsSubquery(&expr)) {
          has_subq = true;
        }
      });
      // `dj.correlated_bindings` are read by `dj.children[1]` via
      // `BoundOuterColRefExpr`: mark them needed AND non-substitutable so
      // join elimination never breaks `LATERAL` outer references.
      for (const ColumnBinding& cb : dj.correlated_bindings) {
        child_needed.insert(cb);
        child_non_sub.insert(cb);
      }

      if (dj.children.size() >= 2) {
        BindingReplacementMap child_subs;
        if (dj.children[0] != nullptr) {
          dj.children[0] = RewriteNode(
              std::move(dj.children[0]), child_needed, child_non_sub,
              block_all_substitutions || has_subq, preserve_all || has_subq,
              /*parent_requires_positional_order=*/false, ctx, cte_props,
              &child_subs);
        }
        if (dj.children[1] != nullptr) {
          BindingReplacementMap rhs_subs;
          dj.children[1] = RewriteNode(
              std::move(dj.children[1]), child_needed, child_non_sub,
              /*block_all_substitutions=*/true, /*preserve_all=*/true,
              /*parent_requires_positional_order=*/false, ctx, cte_props,
              &rhs_subs);
        }
        ApplyBindingReplacementsToNode(&dj, child_subs);
        if (dj.children[0] != nullptr && dj.children[1] != nullptr) {
          dj.schema = LogicalJoin::JoinOutputSchema(
              dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
              dj.mark_col_name);
          dj.bindings = LogicalJoin::JoinOutputBindings(
              dj.join_type, dj.children[0]->bindings,
              dj.children[1]->bindings, dj.mark_binding);
        }
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      return node;
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2 && anc.children[0] != nullptr &&
          anc.children[1] != nullptr) {
        std::unordered_set<size_t> prod_needed_pos;
        const bool body_has_subq = SubtreeHasSubqueryExpr(anc.children[1].get());
        CollectCteConsumerNeededPositions(anc.children[1].get(), anc.cte_id,
                                          needed_above,
                                          preserve_all || body_has_subq,
                                          &prod_needed_pos);

        BindingSet prod_needed;
        for (size_t pos : prod_needed_pos) {
          if (pos < anc.children[0]->bindings.size()) {
            prod_needed.insert(anc.children[0]->bindings[pos]);
          }
        }

        BindingReplacementMap prod_subs;
        anc.children[0] = RewriteNode(
            std::move(anc.children[0]), prod_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/body_has_subq,
            preserve_all || body_has_subq,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &prod_subs);

        auto prev_it = cte_props->cte_producers.find(anc.cte_id);
        std::optional<CteProducerProperties> saved_prev;
        if (prev_it != cte_props->cte_producers.end()) {
          saved_prev = prev_it->second;
        }

        LogicalPropertyDeriver prod_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                            cte_props,
                                            SelectivityConfigFrom(ctx.config));
        cte_props->cte_producers[anc.cte_id] = CteProducerProperties{
            prod_deriver.Derive(*anc.children[0]), anc.children[0]->bindings};

        anc.children[1] = RewriteNode(
            std::move(anc.children[1]), needed_above, non_substitutable,
            block_all_substitutions, preserve_all,
            parent_requires_positional_order, ctx, cte_props, out_subs);

        if (saved_prev.has_value()) {
          cte_props->cte_producers[anc.cte_id] = std::move(*saved_prev);
        } else {
          cte_props->cte_producers.erase(anc.cte_id);
        }

        anc.schema = anc.children[1]->schema;
        anc.bindings = anc.children[1]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      auto& ru = static_cast<LogicalRecursiveUnion&>(*node);
      if (ru.children.size() >= 2 && ru.children[0] != nullptr &&
          ru.children[1] != nullptr) {
        BindingSet base_needed(ru.children[0]->bindings.begin(),
                               ru.children[0]->bindings.end());
        BindingReplacementMap dummy_subs;
        ru.children[0] = RewriteNode(
            std::move(ru.children[0]), base_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &dummy_subs);

        auto prev_it = cte_props->work_table_producers.find(ru.cte_id);
        std::optional<CteProducerProperties> saved_prev;
        if (prev_it != cte_props->work_table_producers.end()) {
          saved_prev = prev_it->second;
        }

        LogicalPropertyDeriver base_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                            cte_props,
                                            SelectivityConfigFrom(ctx.config));
        LogicalProperties wt_props = base_deriver.Derive(*ru.children[0]);
        wt_props.unique_keys.clear();
        wt_props.functional_dependencies.clear();
        wt_props.max_one_row = false;
        cte_props->work_table_producers[ru.cte_id] = CteProducerProperties{
            std::move(wt_props), ru.children[0]->bindings};

        BindingSet rec_needed(ru.children[1]->bindings.begin(),
                              ru.children[1]->bindings.end());
        ru.children[1] = RewriteNode(
            std::move(ru.children[1]), rec_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &dummy_subs);

        if (saved_prev.has_value()) {
          cte_props->work_table_producers[ru.cte_id] = std::move(*saved_prev);
        } else {
          cte_props->work_table_producers.erase(ru.cte_id);
        }
      }
      return node;
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          BindingSet ch_needed(ch->bindings.begin(), ch->bindings.end());
          BindingReplacementMap dummy_subs;
          ch = RewriteNode(std::move(ch), ch_needed, /*non_substitutable=*/{},
                           /*block_all_substitutions=*/true,
                           /*preserve_all=*/true,
                           /*parent_requires_positional_order=*/true, ctx,
                           cte_props, &dummy_subs);
        }
      }
      return node;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      BindingSet child_needed = needed_above;
      for (const LogicalRowLockTarget& t : lr.logical_targets) {
        for (const ColumnBinding& pk : t.pk_col_bindings) {
          child_needed.insert(pk);
        }
      }
      if (!lr.children.empty() && lr.children[0] != nullptr) {
        // Conservatively protect locked tables (`preserve_all = true`) so row
        // locks are never silently dropped by join elimination.
        BindingReplacementMap dummy_subs;
        lr.children[0] = RewriteNode(
            std::move(lr.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            parent_requires_positional_order, ctx, cte_props, &dummy_subs);
        lr.schema = lr.children[0]->schema;
        lr.bindings = lr.children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(*node);
      if (upd.children.empty() || upd.children[0] == nullptr ||
          upd.table == nullptr) {
        return node;
      }

      const size_t user_cols = upd.table->has_hidden_rowid
                                   ? (upd.table->columns.size() - 1)
                                   : upd.table->columns.size();

      // Target table columns (including hidden `_rowid`) are always needed and
      // never eliminable/substitutable.
      BindingSet child_needed;
      BindingSet child_non_sub;
      for (size_t c = 0; c < upd.table->columns.size(); ++c) {
        const ColumnBinding tb{upd.table_index, static_cast<uint32_t>(c)};
        child_needed.insert(tb);
        child_non_sub.insert(tb);
      }

      // Collect bindings referenced by `SET` assignments and EPQ `WHERE`.
      bool has_subq = ExprContainsSubquery(upd.where_predicate.get());
      CollectReferencedBindings(upd.where_predicate.get(), &child_needed);
      for (const BoundUpdateAssignment& a : upd.assignments) {
        CollectReferencedBindings(a.value.get(), &child_needed);
        if (ExprContainsSubquery(a.value.get())) {
          has_subq = true;
        }
      }

      // For `UPDATE ... FROM ... RETURNING`: `PhysicalUpdate` emits post-`SET`
      // `new_row` for `[0..user_cols)` while `extra_returning_bindings`
      // (`bindings[user_cols..]`) emits pre-update `FROM` rows. Therefore, any
      // `extra_returning_binding` referenced by `RETURNING` (`needed_above`)
      // MUST be marked both needed AND non-substitutable (blocking `p.id ->
      // c.pid` substitution into `RETURNING`!).
      if (upd.has_from_clause && upd.has_returning &&
          upd.bindings.size() > user_cols) {
        for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
          if (needed_above.contains(upd.bindings[i])) {
            child_needed.insert(upd.bindings[i]);
            child_non_sub.insert(upd.bindings[i]);
          }
        }
      }

      BindingReplacementMap child_subs;
      upd.children[0] = RewriteNode(
          std::move(upd.children[0]), child_needed, child_non_sub,
          /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
          /*parent_requires_positional_order=*/false, ctx, cte_props,
          &child_subs);
      ApplyBindingReplacementsToNode(&upd, child_subs);

      // Compact `LogicalUpdate::bindings`/`schema` suffix (`[user_cols..]`) so
      // `PhysicalPlanner` never looks up an eliminated `FROM` binding in
      // `extra_returning_bindings`.
      if (upd.has_from_clause && upd.has_returning &&
          upd.bindings.size() > user_cols &&
          upd.schema.size() == upd.bindings.size()) {
        const BindingSet live_child_bindings(
            upd.children[0]->bindings.begin(), upd.children[0]->bindings.end());
        std::vector<ColumnSchema> new_schema(upd.schema.begin(),
                                             upd.schema.begin() + user_cols);
        std::vector<ColumnBinding> new_bindings(
            upd.bindings.begin(), upd.bindings.begin() + user_cols);
        for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
          if (live_child_bindings.contains(upd.bindings[i])) {
            new_schema.push_back(upd.schema[i]);
            new_bindings.push_back(upd.bindings[i]);
          }
        }
        upd.schema = std::move(new_schema);
        upd.bindings = std::move(new_bindings);
      }
      return node;
    }

    case LogicalPlanKind::DELETE: {
      auto& del = static_cast<LogicalDelete&>(*node);
      if (del.children.empty() || del.children[0] == nullptr ||
          del.table == nullptr) {
        return node;
      }

      const size_t user_cols = del.table->has_hidden_rowid
                                   ? (del.table->columns.size() - 1)
                                   : del.table->columns.size();

      BindingSet child_needed;
      BindingSet child_non_sub;
      for (size_t c = 0; c < del.table->columns.size(); ++c) {
        const ColumnBinding tb{del.table_index, static_cast<uint32_t>(c)};
        child_needed.insert(tb);
        child_non_sub.insert(tb);
      }

      const bool has_subq = ExprContainsSubquery(del.where_predicate.get());
      CollectReferencedBindings(del.where_predicate.get(), &child_needed);

      if (del.has_from_clause && del.has_returning &&
          del.bindings.size() > user_cols) {
        for (size_t i = user_cols; i < del.bindings.size(); ++i) {
          if (needed_above.contains(del.bindings[i])) {
            child_needed.insert(del.bindings[i]);
            child_non_sub.insert(del.bindings[i]);
          }
        }
      }

      BindingReplacementMap child_subs;
      del.children[0] = RewriteNode(
          std::move(del.children[0]), child_needed, child_non_sub,
          /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
          /*parent_requires_positional_order=*/false, ctx, cte_props,
          &child_subs);
      ApplyBindingReplacementsToNode(&del, child_subs);

      if (del.has_from_clause && del.has_returning &&
          del.bindings.size() > user_cols &&
          del.schema.size() == del.bindings.size()) {
        const BindingSet live_child_bindings(
            del.children[0]->bindings.begin(), del.children[0]->bindings.end());
        std::vector<ColumnSchema> new_schema(del.schema.begin(),
                                             del.schema.begin() + user_cols);
        std::vector<ColumnBinding> new_bindings(
            del.bindings.begin(), del.bindings.begin() + user_cols);
        for (size_t i = user_cols; i < del.bindings.size(); ++i) {
          if (live_child_bindings.contains(del.bindings[i])) {
            new_schema.push_back(del.schema[i]);
            new_bindings.push_back(del.bindings[i]);
          }
        }
        del.schema = std::move(new_schema);
        del.bindings = std::move(new_bindings);
      }
      return node;
    }

    case LogicalPlanKind::INSERT: {
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          BindingReplacementMap dummy_subs;
          ch = RewriteNode(std::move(ch), child_needed, /*non_substitutable=*/{},
                           /*block_all_substitutions=*/true,
                           /*preserve_all=*/true,
                           /*parent_requires_positional_order=*/true, ctx,
                           cte_props, &dummy_subs);
        }
      }
      return node;
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::MULTI_INDEX_SCAN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return node;
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Root query output requires all root bindings in exact positional order.
  BindingSet root_needed(plan->bindings.begin(), plan->bindings.end());
  CteLogicalPropertiesMap cte_props;
  BindingReplacementMap root_subs;
  return RewriteNode(std::move(plan), root_needed, /*non_substitutable=*/{},
                     /*block_all_substitutions=*/false, /*preserve_all=*/false,
                     /*parent_requires_positional_order=*/true, ctx, &cte_props,
                     &root_subs);
}

}  // namespace rocksql
