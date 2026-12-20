// =============================================================================
// optimizer/rewrites/outer_join_simplify.cpp — 3VL Null-Rejection & Outer Join Reduction
// =============================================================================
//
// Walks a logical plan tree top-down maintaining a read-only set of cloned
// predicates (`above_preds`) known to hold (`TRUE`) above the current operator.
// Crucially, `above_preds` is strictly read-only analysis context — this pass
// NEVER attaches physical `LogicalFilter` nodes onto children; Pass 4
// (`predicate_pushdown`) immediately follows and pushes filters through any
// newly simplified `INNER` / `LEFT` / `RIGHT` joins.
// =============================================================================

#include "optimizer/rewrites/outer_join_simplify.hpp"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace {

// Returns `true` iff `expr` contains a VOLATILE scalar function, aggregate, or
// subquery that makes substituting it across a projection unsafe for static
// null-rejection propagation.
bool HasUnsafeProjectionExprForNullAnalysis(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropAggregate);
}

// Returns `true` iff `sub` (the child of a `LogicalSubquery`) contains a
// barrier (`LIMIT`, `AGGREGATE`, `DISTINCT`, `UNION`, `LOCK_ROWS`) that
// prevents mapping outer null-rejection predicates directly into the subquery.
bool SubqueryHasSimplificationBarrier(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return true;
  }
  switch (node->kind) {
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return true;
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::SUBQUERY:
      return node->children.empty() ||
             SubqueryHasSimplificationBarrier(node->children[0].get());
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::JOIN:
    case LogicalPlanKind::DEPENDENT_JOIN:
      return false;
  }
  return true;
}

// Checks whether ANY predicate in `preds` rejects NULLs on `side_bindings`.
bool AnyPredicateRejectsNulls(
    const std::vector<std::unique_ptr<BoundExpr>>& preds,
    const ankerl::unordered_dense::set<ColumnBinding>& side_bindings) noexcept {
  if (side_bindings.empty()) {
    return false;
  }
  for (const auto& p : preds) {
    if (p != nullptr && RejectsNulls(*p, side_bindings)) {
      return true;
    }
  }
  return false;
}

// Clones predicates from `preds` whose local column references lie entirely
// inside `allowed_bindings` (used when pushing read-only context into the
// preserved side of a `LEFT` / `RIGHT` / `SEMI` / `ANTI` join).
std::vector<std::unique_ptr<BoundExpr>> FilterContextBySide(
    const std::vector<std::unique_ptr<BoundExpr>>& preds,
    const ankerl::unordered_dense::set<ColumnBinding>& allowed_bindings) {
  std::vector<std::unique_ptr<BoundExpr>> out;
  for (const auto& p : preds) {
    if (p == nullptr) {
      continue;
    }
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(p.get(), &refs);
    if (refs.empty()) {
      continue;
    }
    const bool all_in = std::all_of(
        refs.begin(), refs.end(),
        [&](const ColumnBinding& b) { return allowed_bindings.contains(b); });
    if (all_in) {
      out.push_back(p->Clone());
    }
  }
  return out;
}

// Top-down recursive outer-join simplifier. `above_preds` holds read-only
// flattened AND conjuncts known to evaluate to `TRUE` above `node`.
void SimplifyRecursive(LogicalPlanNode* node,
                       std::vector<std::unique_ptr<BoundExpr>> above_preds,
                       bool* changed) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (filter.predicate != nullptr) {
        std::vector<const BoundExpr*> views;
        CollectAndConjunctViews(filter.predicate.get(), &views);
        for (const BoundExpr* v : views) {
          if (v != nullptr) {
            above_preds.push_back(v->Clone());
          }
        }
      }
      if (!filter.children.empty()) {
        SimplifyRecursive(filter.children[0].get(), std::move(above_preds),
                          changed);
      }
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return;
      }

      // Build full `proj_binding -> proj_expr` map so BOTH strict expressions
      // (`b.x + 1 > 0` -> rejects NULLs) and non-strict expressions
      // (`COALESCE(b.x, 0) > 0` -> does NOT reject NULLs) are analyzed
      // accurately against the underlying join bindings.
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> proj_map;
      proj_map.reserve(proj.bindings.size());
      for (size_t i = 0;
           i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
        if (proj.expressions[i] != nullptr &&
            !HasUnsafeProjectionExprForNullAnalysis(
                proj.expressions[i].get())) {
          proj_map.emplace(proj.bindings[i], proj.expressions[i].get());
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> mapped_preds;
      for (const auto& p : above_preds) {
        if (p == nullptr) {
          continue;
        }
        ankerl::unordered_dense::set<ColumnBinding> refs;
        CollectReferencedBindings(p.get(), &refs);
        const bool all_mapped =
            !refs.empty() &&
            std::all_of(refs.begin(), refs.end(), [&](const ColumnBinding& b) {
              return proj_map.contains(b);
            });
        if (!all_mapped) {
          continue;
        }

        auto subst =
            optimizer_detail::SubstituteColumnBindings(p->Clone(), proj_map);
        if (subst != nullptr) {
          FlattenAndConjuncts(std::move(subst), &mapped_preds);
        }
      }

      SimplifyRecursive(proj.children[0].get(), std::move(mapped_preds),
                        changed);
      return;
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }
      LogicalPlanNode* inner = node->children[0].get();
      if (SubqueryHasSimplificationBarrier(inner)) {
        SimplifyRecursive(inner, {}, changed);
        return;
      }

      // Map outer subquery output bindings 1:1 onto `inner->bindings`.
      std::vector<std::unique_ptr<BoundExpr>> inner_col_refs;
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> sub_map;
      const size_t n = std::min(node->bindings.size(), inner->bindings.size());
      inner_col_refs.reserve(n);
      sub_map.reserve(n);
      for (size_t i = 0; i < n && i < inner->schema.size(); ++i) {
        inner_col_refs.push_back(std::make_unique<BoundColumnRefExpr>(
            inner->bindings[i], inner->schema[i].type, inner->schema[i].name));
        sub_map.emplace(node->bindings[i], inner_col_refs.back().get());
      }

      std::vector<std::unique_ptr<BoundExpr>> mapped_preds;
      for (const auto& p : above_preds) {
        if (p == nullptr) {
          continue;
        }
        ankerl::unordered_dense::set<ColumnBinding> refs;
        CollectReferencedBindings(p.get(), &refs);
        const bool all_mapped =
            !refs.empty() &&
            std::all_of(refs.begin(), refs.end(), [&](const ColumnBinding& b) {
              return sub_map.contains(b);
            });
        if (!all_mapped) {
          continue;
        }
        auto subst =
            optimizer_detail::SubstituteColumnBindings(p->Clone(), sub_map);
        if (subst != nullptr) {
          FlattenAndConjuncts(std::move(subst), &mapped_preds);
        }
      }

      SimplifyRecursive(inner, std::move(mapped_preds), changed);
      return;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return;
      }

      const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const ankerl::unordered_dense::set<ColumnBinding> right_bindings(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());

      const bool rejects_left =
          AnyPredicateRejectsNulls(above_preds, left_bindings);
      const bool rejects_right =
          AnyPredicateRejectsNulls(above_preds, right_bindings);

      // Apply sound outer-join downgrades based on null-rejection above `join`.
      const JoinType prev_type = join.join_type;
      if (join.join_type == JoinType::LEFT && rejects_right) {
        join.join_type = JoinType::INNER;
      } else if (join.join_type == JoinType::RIGHT && rejects_left) {
        join.join_type = JoinType::INNER;
      } else if (join.join_type == JoinType::FULL) {
        if (rejects_left && rejects_right) {
          join.join_type = JoinType::INNER;
        } else if (rejects_left) {
          // Rejecting NULLs on the left discards unmatched right rows (whose
          // left columns are NULL) while preserving unmatched left rows.
          join.join_type = JoinType::LEFT;
        } else if (rejects_right) {
          // Rejecting NULLs on the right discards unmatched left rows (whose
          // right columns are NULL) while preserving unmatched right rows.
          join.join_type = JoinType::RIGHT;
        }
      }
      if (join.join_type != prev_type && changed != nullptr) {
        *changed = true;
      }

      // Collect read-only flattened `ON` conjuncts for cascading into children.
      std::vector<std::unique_ptr<BoundExpr>> on_preds;
      if (join.condition != nullptr) {
        std::vector<const BoundExpr*> views;
        CollectAndConjunctViews(join.condition.get(), &views);
        for (const BoundExpr* v : views) {
          if (v != nullptr) {
            on_preds.push_back(v->Clone());
          }
        }
      }

      // Propagate read-only null-rejection context downward to enable cascading
      // simplification across stacked outer joins (e.g., `(A LEFT B) LEFT C`).
      if (join.join_type == JoinType::INNER ||
          join.join_type == JoinType::CROSS) {
        std::vector<std::unique_ptr<BoundExpr>> left_ctx;
        std::vector<std::unique_ptr<BoundExpr>> right_ctx;
        left_ctx.reserve(above_preds.size() + on_preds.size());
        right_ctx.reserve(above_preds.size() + on_preds.size());
        for (const auto& p : above_preds) {
          left_ctx.push_back(p->Clone());
          right_ctx.push_back(p->Clone());
        }
        for (const auto& p : on_preds) {
          left_ctx.push_back(p->Clone());
          right_ctx.push_back(p->Clone());
        }
        SimplifyRecursive(join.children[0].get(), std::move(left_ctx), changed);
        SimplifyRecursive(join.children[1].get(), std::move(right_ctx),
                          changed);
      } else if (join.join_type == JoinType::LEFT ||
                 join.join_type == JoinType::SEMI ||
                 join.join_type == JoinType::ANTI) {
        // Left is preserved: only left-only `above_preds` hold on `left`.
        // Right is matched against `ON`: any inner outer-join NULL-padded row
        // in `right` that causes `ON` to evaluate to NULL/FALSE contributes
        // zero matches to the outer `LEFT`/`SEMI`/`ANTI` join, so `on_preds`
        // is sound read-only null-rejection context for `right`!
        auto left_ctx = FilterContextBySide(above_preds, left_bindings);
        SimplifyRecursive(join.children[0].get(), std::move(left_ctx), changed);
        SimplifyRecursive(join.children[1].get(), std::move(on_preds), changed);
      } else if (join.join_type == JoinType::RIGHT) {
        // Symmetric mirror of `LEFT`.
        auto right_ctx = FilterContextBySide(above_preds, right_bindings);
        SimplifyRecursive(join.children[0].get(), std::move(on_preds), changed);
        SimplifyRecursive(join.children[1].get(), std::move(right_ctx),
                          changed);
      } else if (join.join_type == JoinType::MARK ||
                 join.join_type == JoinType::SINGLE) {
        // NEVER downgrade `MARK` or `SINGLE` to `INNER`: `MARK` preserves all
        // left rows with a 2VL/3VL flag and `SINGLE` enforces SQLSTATE `21000`.
        auto left_ctx = FilterContextBySide(above_preds, left_bindings);
        SimplifyRecursive(join.children[0].get(), std::move(left_ctx), changed);
        SimplifyRecursive(join.children[1].get(), {}, changed);
      } else {
        // Remaining `FULL` join: neither side's NULL-padded rows can be dropped.
        SimplifyRecursive(join.children[0].get(), {}, changed);
        SimplifyRecursive(join.children[1].get(), {}, changed);
      }
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() >= 2 && dj.children[0] != nullptr &&
          dj.children[1] != nullptr) {
        const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
            dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
        auto left_ctx = FilterContextBySide(above_preds, left_bindings);
        SimplifyRecursive(dj.children[0].get(), std::move(left_ctx), changed);
        SimplifyRecursive(dj.children[1].get(), {}, changed);
      }
      return;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS:
      if (!node->children.empty()) {
        SimplifyRecursive(node->children[0].get(), std::move(above_preds),
                          changed);
      }
      return;

    case LogicalPlanKind::CTE_ANCHOR:
      if (node->children.size() >= 2) {
        SimplifyRecursive(node->children[0].get(), {}, changed);
        SimplifyRecursive(node->children[1].get(), std::move(above_preds),
                          changed);
      }
      return;

    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      for (const auto& ch : node->children) {
        SimplifyRecursive(ch.get(), {}, changed);
      }
      return;

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
      return;
  }
}

}  // namespace

bool IsGuaranteedNullWhenNull(const BoundExpr& expr,
                              const ankerl::unordered_dense::set<ColumnBinding>&
                                  target_bindings) noexcept {
  if (target_bindings.empty()) {
    return false;
  }

  switch (expr.kind) {
    case BoundExprKind::COLUMN_REF: {
      const auto& col = static_cast<const BoundColumnRefExpr&>(expr);
      return col.binding.IsValid() && target_bindings.contains(col.binding);
    }

    case BoundExprKind::CAST: {
      const auto& cast = static_cast<const BoundCastExpr&>(expr);
      return cast.arg != nullptr &&
             IsGuaranteedNullWhenNull(*cast.arg, target_bindings);
    }

    case BoundExprKind::UNARY: {
      const auto& unary = static_cast<const BoundUnaryExpr&>(expr);
      return unary.arg != nullptr &&
             IsGuaranteedNullWhenNull(*unary.arg, target_bindings);
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      // `IS [NOT] DISTINCT FROM` treats NULL as a comparable value and NEVER
      // evaluates to SQL NULL. Every other `BinaryOp` in RockSQL is strictly
      // NULL-propagating (`expression_executor.cpp`).
      if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
          bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
        return false;
      }
      return (bin.left != nullptr &&
              IsGuaranteedNullWhenNull(*bin.left, target_bindings)) ||
             (bin.right != nullptr &&
              IsGuaranteedNullWhenNull(*bin.right, target_bindings));
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      // Allowlist-only (`is_strict` defaults to `false`): explicitly excludes
      // `__array_op_all` (`NULL = ALL(ARRAY[])` is `TRUE`), `concat`,
      // `concat_ws`, `greatest`, `least`, `format_type`, etc.
      if (sf.func == nullptr || !sf.func->is_strict) {
        return false;
      }
      for (const auto& arg : sf.args) {
        if (arg != nullptr && IsGuaranteedNullWhenNull(*arg, target_bindings)) {
          return true;
        }
      }
      return false;
    }

    case BoundExprKind::JSON_EXPR: {
      const auto& je = static_cast<const BoundJsonExpr&>(expr);
      // `JSON_EXISTS`, `JSON_VALUE`, and `JSON_QUERY` strictly propagate SQL
      // NULL from `context_expr` and `path_expr` regardless of `ON EMPTY` /
      // `ON ERROR` clauses.
      return (je.context_expr != nullptr &&
              IsGuaranteedNullWhenNull(*je.context_expr, target_bindings)) ||
             (je.path_expr != nullptr &&
              IsGuaranteedNullWhenNull(*je.path_expr, target_bindings));
    }

    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::BOOL:
    case BoundExprKind::NULL_TEST:
    case BoundExprKind::CASE:
    case BoundExprKind::COALESCE:
    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::GAPFILL_FUNC:
    case BoundExprKind::WINDOW:
    case BoundExprKind::SUBQUERY:
      return false;
  }

  return false;
}

bool RejectsNulls(const BoundExpr& expr,
                  const ankerl::unordered_dense::set<ColumnBinding>&
                      target_bindings) noexcept {
  if (target_bindings.empty()) {
    return false;
  }

  switch (expr.kind) {
    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          if (arg != nullptr && RejectsNulls(*arg, target_bindings)) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::OR) {
        if (b.args.empty()) {
          return false;
        }
        for (const auto& arg : b.args) {
          if (arg == nullptr || !RejectsNulls(*arg, target_bindings)) {
            return false;
          }
        }
        return true;
      }
      if (b.op == BoolOp::NOT) {
        if (b.args.empty() || b.args[0] == nullptr) {
          return false;
        }
        const BoundExpr& inner = *b.args[0];
        // `NOT(NULL)` is `NULL` (rejects NULLs), and `NOT(x IS NULL)` is
        // `FALSE` when `x` is guaranteed NULL (also rejects NULLs).
        // Never recurse through `RejectsNulls(inner)` because `NOT(FALSE) ==
        // TRUE`!
        if (IsGuaranteedNullWhenNull(inner, target_bindings)) {
          return true;
        }
        if (inner.kind == BoundExprKind::NULL_TEST) {
          const auto& nt = static_cast<const BoundNullTestExpr&>(inner);
          return nt.op == NullTestOp::IS_NULL && nt.arg != nullptr &&
                 IsGuaranteedNullWhenNull(*nt.arg, target_bindings);
        }
        return false;
      }
      return false;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      return nt.op == NullTestOp::IS_NOT_NULL && nt.arg != nullptr &&
             IsGuaranteedNullWhenNull(*nt.arg, target_bindings);
    }

    default:
      return IsGuaranteedNullWhenNull(expr, target_bindings);
  }
}

std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  return SimplifyOuterJoinsInPlan(std::move(plan), nullptr);
}

std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Walk the top-level logical plan tree top-down; nested subqueries inside
  // `BoundSubqueryExpr` are optimized independently when compiled.
  SimplifyRecursive(plan.get(), {}, changed);
  return plan;
}

}  // namespace rocksql
