// =============================================================================
// optimizer/rewrites/predicate_pushdown.cpp — Conjunct Utilities & Predicate Pushdown
// =============================================================================
//
// Implements Pass 3 (`PushDownPredicatesInPlan`) along with the shared
// `BoolOp::AND` conjunct utilities (`FlattenAndConjuncts`,
// `CollectAndConjunctViews`, `CombineAndConjuncts`) and correlation-safe
// column substitution (`optimizer_detail::SubstituteColumnRefs`).
//
// Outer-Join & Semi/Anti Pushdown Safety Invariants:
//   - `INNER` / `CROSS`: both `WHERE` conjuncts and `ON` conjuncts commute
//     freely. Left-only -> push to left child; right-only -> shift `col_idx`
//     by `-= left_cols` and push to right child; cross-side -> attach to
//     `LogicalJoin::condition`, upgrading `CROSS` -> `INNER`.
//   - `LEFT`:
//       * `WHERE` left-only -> push to left child.
//       * `WHERE` right-only (e.g. `WHERE right.id IS NULL`) or cross-side ->
//         MUST STAY ABOVE the `LEFT JOIN`, because pushing into `right` filters
//         before NULL-padding and alters unmatched left rows.
//       * `ON` right-only -> safe to push into `right` (nullable side).
//       * `ON` left-only / cross-side -> MUST STAY in `ON`.
//   - `RIGHT`: symmetric mirror of `LEFT` (`WHERE` right-only -> push to right;
//     `WHERE` left-only / cross-side -> stay above; `ON` left-only -> push to
//     left; `ON` right-only / cross-side -> stay in `ON`).
//   - `SEMI` / `ANTI`: output schema exposes left columns ONLY; `WHERE`
//     left-only -> push to `left` (never `right`), while `ON` right-only ->
//     push into `right` (shrinking the hash build input before matching).
//   - `FULL`: ALL `WHERE` conjuncts stay above; ALL `ON` conjuncts stay in `ON`.
//   - `SUBQUERY` (derived tables / CTEs): outer predicates push through only
//     when no blocking operator (`LIMIT`, `DISTINCT`, `AGGREGATE`, `UNION`) lies
//     in the top SPJ pipeline inside the subquery.
// =============================================================================

#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"

namespace rocksql {

// =============================================================================
// Shared Conjunct Splitting & Combining Utilities
// =============================================================================

void FlattenAndConjuncts(std::unique_ptr<BoundExpr> expr,
                         std::vector<std::unique_ptr<BoundExpr>>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    auto& b = static_cast<BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (auto& arg : b.args) {
        FlattenAndConjuncts(std::move(arg), out);
      }
      return;
    }
  }
  out->push_back(std::move(expr));
}

void CollectAndConjunctViews(const BoundExpr* expr,
                             std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        CollectAndConjunctViews(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

std::unique_ptr<BoundExpr> CombineAndConjuncts(
    std::vector<std::unique_ptr<BoundExpr>> conjuncts) {
  if (conjuncts.empty()) {
    return nullptr;
  }
  if (conjuncts.size() == 1) {
    return std::move(conjuncts[0]);
  }
  return std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(conjuncts));
}

// =============================================================================
// Correlation-Safe Column Substitution Through Projections
// =============================================================================

namespace {

void ShiftOuterDepthsInSelect(BoundSelect* sel, uint32_t min_depth,
                              uint32_t depth_delta) {
  if (sel == nullptr) {
    return;
  }

  VisitBoundSelectAtDepthMut(
      *sel, min_depth,
      [depth_delta](std::unique_ptr<BoundExpr>& expr, uint32_t cur_min_depth) {
        if (expr == nullptr) {
          return;
        }
        VisitBoundExprMut(*expr, [cur_min_depth, depth_delta](BoundExpr& node) {
          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            auto& oref = static_cast<BoundOuterColRefExpr&>(node);
            if (oref.outer_depth >= cur_min_depth) {
              oref.outer_depth += depth_delta;
            }
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            auto& sub = static_cast<BoundSubqueryExpr&>(node);
            if (sub.subquery != nullptr) {
              ShiftOuterDepthsInSelect(sub.subquery.get(), cur_min_depth + 1,
                                       depth_delta);
            }
          }
        });
      });
}

std::unique_ptr<BoundExpr> LiftExprForOuterDepth(const BoundExpr& expr,
                                                 uint32_t target_depth) {
  std::unique_ptr<BoundExpr> copy = expr.Clone();
  TransformBoundExpr(copy, [target_depth](std::unique_ptr<BoundExpr>& slot) {
    if (slot->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*slot);
      slot = std::make_unique<BoundOuterColRefExpr>(
          target_depth, ref.binding, ref.return_type, ref.col_name);
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
      static_cast<BoundOuterColRefExpr&>(*slot).outer_depth += target_depth;
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
      if (sub.subquery != nullptr) {
        ShiftOuterDepthsInSelect(sub.subquery.get(), /*min_depth=*/1,
                                 target_depth);
      }
      RefreshSubqueryOuterRefs(&sub);
      sub.ReassignSubqueryId();
    }

    return VisitControl::CONTINUE;
  });
  return copy;
}

std::unique_ptr<BoundExpr> SubstituteSubqueryOuterBindings(
    std::unique_ptr<BoundExpr> expr, uint32_t target_depth,
    const ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>&
        mapping);

void SubstituteSelectOuterBindings(
    BoundSelect* sel, uint32_t target_depth,
    const ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>&
        mapping) {
  if (sel == nullptr) {
    return;
  }

  VisitBoundSelectAtDepthMut(
      *sel, target_depth,
      [&mapping](std::unique_ptr<BoundExpr>& expr, uint32_t cur_depth) {
        expr = SubstituteSubqueryOuterBindings(std::move(expr), cur_depth,
                                               mapping);
      });
}

std::unique_ptr<BoundExpr> SubstituteSubqueryOuterBindings(
    std::unique_ptr<BoundExpr> expr, uint32_t target_depth,
    const ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>&
        mapping) {
  TransformBoundExpr(
      expr, [target_depth, &mapping](std::unique_ptr<BoundExpr>& slot) {
        if (slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
          const auto& oref = static_cast<const BoundOuterColRefExpr&>(*slot);
          if (oref.outer_depth == target_depth && oref.binding.IsValid()) {
            const auto it = mapping.find(oref.binding);
            if (it != mapping.end() && it->second != nullptr) {
              slot = LiftExprForOuterDepth(*it->second, target_depth);
            }
          }
          // Never descend into the freshly lifted substitution subtree.
          return VisitControl::SKIP_CHILDREN;
        }

        if (slot->kind == BoundExprKind::SUBQUERY) {
          auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
          if (sub.is_correlated && sub.subquery != nullptr) {
            SubstituteSelectOuterBindings(sub.subquery.get(), target_depth + 1,
                                          mapping);
            RefreshSubqueryOuterRefs(&sub);
            sub.ReassignSubqueryId();
          }
        }

        return VisitControl::CONTINUE;
      });
  return expr;
}

}  // namespace

namespace optimizer_detail {

std::unique_ptr<BoundExpr> SubstituteColumnBindings(
    std::unique_ptr<BoundExpr> expr,
    const ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>&
        mapping) {
  TransformBoundExpr(expr, [&mapping](std::unique_ptr<BoundExpr>& slot) {
    if (slot->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*slot);
      if (ref.binding.IsValid()) {
        const auto it = mapping.find(ref.binding);
        if (it != mapping.end() && it->second != nullptr) {
          slot = it->second->Clone();
        }
      }
      // Never descend into the replacement subtree (prevents double remapping).
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
      if (sub.is_correlated && sub.subquery != nullptr) {
        SubstituteSelectOuterBindings(sub.subquery.get(), /*target_depth=*/1,
                                      mapping);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
    }

    return VisitControl::CONTINUE;
  });
  return expr;
}

}  // namespace optimizer_detail

// =============================================================================
// Pass 3: Predicate Pushdown Across Projections, Subqueries & Joins
// =============================================================================

namespace {

// Classifies which join inputs (`left_bindings`, `right_bindings`) are
// referenced by `expr` using stable `ColumnBinding` identity.
std::pair<bool, bool> ClassifySides(
    const BoundExpr* expr,
    const ankerl::unordered_dense::set<ColumnBinding>& left_bindings,
    const ankerl::unordered_dense::set<ColumnBinding>& right_bindings) {
  ankerl::unordered_dense::set<ColumnBinding> refs;
  CollectReferencedBindings(expr, &refs);

  bool uses_left = false;
  bool uses_right = false;
  for (const ColumnBinding& b : refs) {
    if (left_bindings.contains(b)) {
      uses_left = true;
    } else if (right_bindings.contains(b)) {
      uses_right = true;
    }
  }
  return {uses_left, uses_right};
}

bool ProjectionContainsVolatile(const LogicalProjection& proj) noexcept {
  for (const auto& expr : proj.expressions) {
    if (optimizer_detail::ExprHasVolatile(expr.get())) {
      return true;
    }
  }
  return false;
}

// Forward to `optimizer_detail::IsCongruentForSqlEquality`.
bool IsCongruentForSqlEquality(
    const BoundExpr* expr, const ankerl::unordered_dense::set<ColumnBinding>&
                               non_exact_bindings) noexcept {
  return optimizer_detail::IsCongruentForSqlEquality(expr, non_exact_bindings);
}

bool HasSubqueryPushdownBarrier(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return true;
  }

  switch (node->kind) {
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::LOCK_ROWS:
      return true;

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (ProjectionContainsVolatile(proj)) {
        return true;
      }
      for (const auto& child : node->children) {
        if (HasSubqueryPushdownBarrier(child.get())) {
          return true;
        }
      }
      return false;
    }

    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(*node);
      for (const LogicalGapfillFillSpec& fs : gf.fill_specs) {
        if (optimizer_detail::ExprHasVolatile(fs.input_expr.get())) {
          return true;
        }
      }
      for (const auto& child : node->children) {
        if (HasSubqueryPushdownBarrier(child.get())) {
          return true;
        }
      }
      return false;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(*node);
      for (const auto& p : win.partition_by) {
        if (optimizer_detail::ExprHasVolatile(p.get()))
          return true;
      }
      for (const auto& ob : win.order_by) {
        if (optimizer_detail::ExprHasVolatile(ob.expr.get()))
          return true;
      }
      for (const auto& w : win.windows) {
        if (optimizer_detail::ExprHasVolatile(w.get()))
          return true;
      }
      for (const auto& child : node->children) {
        if (HasSubqueryPushdownBarrier(child.get())) {
          return true;
        }
      }
      return false;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(*node);
      for (const auto& p : ptn.partition_by) {
        if (optimizer_detail::ExprHasVolatile(p.get()))
          return true;
      }
      for (const auto& ob : ptn.order_by) {
        if (optimizer_detail::ExprHasVolatile(ob.expr.get()))
          return true;
      }
      for (const auto& child : node->children) {
        if (HasSubqueryPushdownBarrier(child.get())) {
          return true;
        }
      }
      return false;
    }

    case LogicalPlanKind::SUBQUERY:
      // Stop inspecting at nested subquery boundaries; each LogicalSubquery
      // decides independently when `PushDownRecursive` reaches it.
      return false;

    default:
      for (const auto& child : node->children) {
        if (HasSubqueryPushdownBarrier(child.get())) {
          return true;
        }
      }
      return false;
  }
}

// Returns true iff `node` (within the current derived-table scope, stopping at
// nested `LogicalSubquery`) contains a cross-boundary operator where outer
// `VOLATILE`, `SUBQUERY`, or 0-binding predicates must stay above the subquery.
bool SubtreeContainsCrossBoundaryOp(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }

  switch (node->kind) {
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::CTE_ANCHOR:
      return true;

    case LogicalPlanKind::SUBQUERY:
      return false;

    default:
      for (const auto& child : node->children) {
        if (SubtreeContainsCrossBoundaryOp(child.get())) {
          return true;
        }
      }
      return false;
  }
}

// Returns true if `node` (a CTE producer plan) evaluates any `VOLATILE` scalar
// function anywhere in its expressions. Filtering a volatile CTE producer could
// change how many times side-effecting calls like `nextval()` fire.
bool ExprContainsVolatileRecursive(const BoundExpr* expr) noexcept;

bool BoundSelectContainsVolatile(const BoundSelect* sel) noexcept {
  if (sel == nullptr) {
    return false;
  }
  bool found = false;
  VisitBoundSelectExprs(*sel, [&](const BoundExpr& expr) {
    if (found) {
      return false;
    }
    if (ExprContainsVolatileRecursive(&expr)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

bool ExprContainsVolatileRecursive(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      return BoundSelectContainsVolatile(sub.subquery.get());
    }
    return false;
  });
}

// Returns true if `node` (a CTE producer plan) evaluates any `VOLATILE` scalar
// function anywhere in its expressions (including inside un-decorrelated
// `BoundSubqueryExpr`s). Filtering a volatile CTE producer could change how
// many times side-effecting calls like `nextval()` fire.
bool PlanContainsVolatileForCtePushdown(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (!found && ExprContainsVolatileRecursive(&expr)) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (const auto& child : node->children) {
    if (PlanContainsVolatileForCtePushdown(child.get())) {
      return true;
    }
  }
  return false;
}

bool BoundSelectReferencesCte(const BoundSelect* sel,
                              uint64_t target_cte_id) noexcept;

bool BoundTableRefReferencesCte(const BoundTableRef* ref,
                                uint64_t target_cte_id) noexcept {
  if (ref == nullptr) {
    return false;
  }

  switch (ref->kind) {
    case BoundTableRefKind::CTE_SCAN:
      return static_cast<const BoundCteScanRef&>(*ref).cte_id == target_cte_id;

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return BoundTableRefReferencesCte(j.left.get(), target_cte_id) ||
             BoundTableRefReferencesCte(j.right.get(), target_cte_id);
    }

    case BoundTableRefKind::SUBQUERY: {
      const auto& sq = static_cast<const BoundSubqueryTableRef&>(*ref);
      return BoundSelectReferencesCte(sq.subquery.get(), target_cte_id);
    }

    default:
      return false;
  }
}

bool BoundSelectReferencesCte(const BoundSelect* sel,
                              uint64_t target_cte_id) noexcept {
  if (sel == nullptr) {
    return false;
  }

  if (BoundTableRefReferencesCte(sel->from_ref.get(), target_cte_id)) {
    return true;
  }
  if (BoundSelectReferencesCte(sel->set_left.get(), target_cte_id) ||
      BoundSelectReferencesCte(sel->set_right.get(), target_cte_id)) {
    return true;
  }

  for (const auto& cte : sel->ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (BoundSelectReferencesCte(cte->query.get(), target_cte_id) ||
        BoundSelectReferencesCte(cte->anchor_query.get(), target_cte_id) ||
        BoundSelectReferencesCte(cte->recursive_query.get(), target_cte_id)) {
      return true;
    }
  }

  bool found = false;
  VisitBoundSelectExprs(*sel, [&](const BoundExpr& expr) {
    if (found) {
      return false;
    }
    if (AnyBoundExpr(expr, [&](const BoundExpr& n) {
          if (n.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(n);
            return BoundSelectReferencesCte(sub.subquery.get(), target_cte_id);
          }
          return false;
        })) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

// Returns true iff ANY un-decorrelated `BoundSubqueryExpr` anywhere inside
// `node` references `target_cte_id` via `BoundCteScanRef`. When true, the
// enclosing `LogicalCteAnchor` cannot assume top-level `LogicalCteScan` nodes
// represent all live consumers of `target_cte_id`.
bool PlanHasSubqueryCteRef(const LogicalPlanNode* node,
                           uint64_t target_cte_id) noexcept {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (found) {
      return;
    }
    if (AnyBoundExpr(expr, [&](const BoundExpr& n) {
          if (n.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(n);
            return BoundSelectReferencesCte(sub.subquery.get(), target_cte_id);
          }
          return false;
        })) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (const auto& child : node->children) {
    if (PlanHasSubqueryCteRef(child.get(), target_cte_id)) {
      return true;
    }
  }
  return false;
}

// Tracks one consumer scan site for `target_cte_id` inside `CTE_ANCHOR`'s
// consumer subtree, together with the slot owning its immediately enclosing
// `LogicalFilter` (or `nullptr` if the `LogicalCteScan` is unfiltered).
struct CteConsumerSite {
  const LogicalCteScan* scan = nullptr;
  std::unique_ptr<LogicalPlanNode>* filter_slot = nullptr;
};

void CollectCteConsumerSites(std::unique_ptr<LogicalPlanNode>* slot,
                             uint64_t target_cte_id, bool inside_dependent_rhs,
                             std::vector<CteConsumerSite>* out) {
  if (slot == nullptr || *slot == nullptr) {
    return;
  }

  LogicalPlanNode* node = slot->get();
  if (node->kind == LogicalPlanKind::FILTER && !node->children.empty() &&
      node->children[0] != nullptr &&
      node->children[0]->kind == LogicalPlanKind::CTE_SCAN) {
    const auto* scan =
        static_cast<const LogicalCteScan*>(node->children[0].get());
    if (scan->cte_id == target_cte_id) {
      // Never hoist predicates out of a `LogicalDependentJoin` RHS scope: they
      // may depend on `BoundOuterColRefExpr` frames absent at `CTE_ANCHOR`.
      out->push_back(
          CteConsumerSite{scan, inside_dependent_rhs ? nullptr : slot});
      return;
    }
  }

  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    const auto* scan = static_cast<const LogicalCteScan*>(node);
    if (scan->cte_id == target_cte_id) {
      out->push_back(CteConsumerSite{scan, nullptr});
      return;
    }
  }

  if (node->kind == LogicalPlanKind::DEPENDENT_JOIN &&
      node->children.size() >= 2) {
    CollectCteConsumerSites(&node->children[0], target_cte_id,
                            inside_dependent_rhs, out);
    CollectCteConsumerSites(&node->children[1], target_cte_id,
                            /*inside_dependent_rhs=*/true, out);
    return;
  }

  for (auto& ch : node->children) {
    CollectCteConsumerSites(&ch, target_cte_id, inside_dependent_rhs, out);
  }
}

// Deduplicates structurally identical non-volatile, subquery-free AND-conjuncts
// in-place (preserving original left-to-right order). In SQL 3VL, `x AND x` is
// identical to `x` (including runtime faults on the same rows) whenever `x` is
// deterministic and side-effect free. Returns true iff at least one duplicate
// conjunct was removed.
bool DeduplicateSafeConjuncts(std::vector<std::unique_ptr<BoundExpr>>* preds) {
  if (preds == nullptr || preds->size() <= 1) {
    return false;
  }

  std::vector<std::unique_ptr<BoundExpr>> unique_preds;
  unique_preds.reserve(preds->size());
  bool removed_dup = false;

  for (auto& p : *preds) {
    if (p == nullptr) {
      continue;
    }
    const bool safe_to_dedup = !optimizer_detail::ExprHasVolatile(p.get()) &&
                               !optimizer_detail::ExprHasSubquery(p.get());
    bool is_dup = false;
    if (safe_to_dedup) {
      for (const auto& existing : unique_preds) {
        if (existing != nullptr && BoundExprEquals(*existing, *p)) {
          is_dup = true;
          break;
        }
      }
    }
    if (!is_dup) {
      unique_preds.push_back(std::move(p));
    } else {
      removed_dup = true;
    }
  }
  *preds = std::move(unique_preds);
  return removed_dup;
}

inline void MarkChanged(bool* changed) noexcept {
  if (changed != nullptr) {
    *changed = true;
  }
}

// Single-pass safety check for predicate pushdown guards (volatile function,
// nested subquery, or potentially faulting scalar/operator/param expression).
inline bool IsUnsafePushdownExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

std::unique_ptr<LogicalPlanNode> WrapWithFilterIfNonEmpty(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> preds, bool* changed = nullptr) {
  if (preds.empty() || node == nullptr) {
    return node;
  }
  if (DeduplicateSafeConjuncts(&preds)) {
    MarkChanged(changed);
  }
  if (preds.empty()) {
    return node;
  }
  return std::make_unique<LogicalFilter>(CombineAndConjuncts(std::move(preds)),
                                         std::move(node));
}

std::unique_ptr<LogicalPlanNode> PushDownRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard = false, bool* changed = nullptr);

std::unique_ptr<LogicalPlanNode> PushDownIntoJoin(
    std::unique_ptr<LogicalJoin> join,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  if (join->children.size() < 2 || join->children[0] == nullptr ||
      join->children[1] == nullptr) {
    return WrapWithFilterIfNonEmpty(std::move(join), std::move(incoming_preds),
                                    changed);
  }

  const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
      join->children[0]->bindings.begin(), join->children[0]->bindings.end());
  const ankerl::unordered_dense::set<ColumnBinding> right_bindings(
      join->children[1]->bindings.begin(), join->children[1]->bindings.end());
  const bool had_on_cond = (join->condition != nullptr);
  const JoinType prev_join_type = join->join_type;
  const size_t orig_in_count = incoming_preds.size();

  std::vector<std::unique_ptr<BoundExpr>> on_preds;
  FlattenAndConjuncts(std::move(join->condition), &on_preds);
  const size_t orig_on_count = on_preds.size();

  std::vector<std::unique_ptr<BoundExpr>> left_push;
  std::vector<std::unique_ptr<BoundExpr>> right_push;
  std::vector<std::unique_ptr<BoundExpr>> new_on_preds;
  std::vector<std::unique_ptr<BoundExpr>> stay_above;
  bool moved_between_where_and_on = false;

  if (join->join_type == JoinType::INNER ||
      join->join_type == JoinType::CROSS) {
    // Combine WHERE and ON conjuncts freely for INNER/CROSS joins. Because
    // expressions carry stable `ColumnBinding`s, right-only predicates push
    // directly into `children[1]` with zero column-index shifting. Classify
    // `incoming_preds` and `on_preds` separately so swapping equal counts of
    // WHERE <-> ON conjuncts is still detected as a real mutation.
    auto route_inner_pred = [&](std::unique_ptr<BoundExpr> p, bool from_where) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (uses_left && !uses_right) {
        left_push.push_back(std::move(p));
      } else if (!uses_left && uses_right) {
        right_push.push_back(std::move(p));
      } else if (uses_left && uses_right) {
        if (from_where) {
          moved_between_where_and_on = true;
        }
        new_on_preds.push_back(std::move(p));
      } else {
        if (!from_where) {
          moved_between_where_and_on = true;
        }
        stay_above.push_back(std::move(p));
      }
    };

    for (auto& p : incoming_preds) {
      route_inner_pred(std::move(p), /*from_where=*/true);
    }
    for (auto& p : on_preds) {
      route_inner_pred(std::move(p), /*from_where=*/false);
    }

    if (!new_on_preds.empty()) {
      join->join_type = JoinType::INNER;
    }
  } else if (join->join_type == JoinType::LEFT) {
    // WHERE predicates: ONLY left-only may push down; right-only or cross-side
    // MUST stay above the LEFT join.
    for (auto& p : incoming_preds) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (uses_left && !uses_right) {
        left_push.push_back(std::move(p));
      } else {
        stay_above.push_back(std::move(p));
      }
    }

    // ON predicates: right-only (nullable side) may push into right;
    // left-only, cross-side, or constant stay in ON.
    for (auto& p : on_preds) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (!uses_left && uses_right) {
        right_push.push_back(std::move(p));
      } else {
        new_on_preds.push_back(std::move(p));
      }
    }
  } else if (join->join_type == JoinType::RIGHT) {
    // Symmetric mirror of LEFT: WHERE right-only pushes into right;
    // WHERE left-only/cross-side/constant stays above.
    for (auto& p : incoming_preds) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (!uses_left && uses_right) {
        right_push.push_back(std::move(p));
      } else {
        stay_above.push_back(std::move(p));
      }
    }

    // ON predicates: left-only (nullable side) may push into left;
    // right-only, cross-side, or constant stay in ON.
    for (auto& p : on_preds) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (uses_left && !uses_right) {
        left_push.push_back(std::move(p));
      } else {
        new_on_preds.push_back(std::move(p));
      }
    }
  } else if (join->join_type == JoinType::SEMI ||
             join->join_type == JoinType::ANTI ||
             join->join_type == JoinType::MARK ||
             join->join_type == JoinType::SINGLE) {
    // SEMI / ANTI / MARK / SINGLE preserve `left` rows:
    //   - WHERE predicates referencing strictly `left` columns (never `right`
    //     or `mark_binding`) push safely into `left` ONLY when pure,
    //     fault-free, non-volatile, subquery-free, and not preceded by an
    //     unsafe or mark-testing guard. Pushing a faulting/volatile predicate
    //     below `SEMI`/`ANTI` would evaluate it on rows rejected by the join
    //     (e.g. `EXISTS (... FALSE) AND 10 / u.id > 1`).
    //   - ON predicates referencing strictly `right` columns filter candidate
    //     right matches (note: `mark_test_expr` is kept untouched on `MARK`).
    const ColumnBinding mark_b = join->mark_binding;
    bool saw_unsafe = has_above_guard;
    for (auto& p : incoming_preds) {
      if (p == nullptr) {
        continue;
      }
      const bool p_unsafe = IsUnsafePushdownExpr(p.get());
      ankerl::unordered_dense::set<ColumnBinding> refs;
      CollectReferencedBindings(p.get(), &refs);
      const bool uses_mark = (join->join_type == JoinType::MARK &&
                              mark_b.IsValid() && refs.contains(mark_b));
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (!saw_unsafe && !p_unsafe && uses_left && !uses_right && !uses_mark) {
        left_push.push_back(std::move(p));
      } else {
        stay_above.push_back(std::move(p));
        if (p_unsafe || uses_mark) {
          saw_unsafe = true;
        }
      }
    }

    for (auto& p : on_preds) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (!uses_left && uses_right) {
        right_push.push_back(std::move(p));
      } else {
        new_on_preds.push_back(std::move(p));
      }
    }
  } else {
    // JoinType::FULL: neither WHERE nor ON predicates may drop rows before the
    // outer join runs.
    for (auto& p : incoming_preds) {
      stay_above.push_back(std::move(p));
    }
    for (auto& p : on_preds) {
      new_on_preds.push_back(std::move(p));
    }
  }

  // Report mutation iff any predicate moved across the join boundary (into
  // left/right children, from WHERE into ON, or from ON into stay_above) or
  // `CROSS` was upgraded to `INNER`.
  if (!left_push.empty() || !right_push.empty() || moved_between_where_and_on ||
      new_on_preds.size() != orig_on_count ||
      stay_above.size() != orig_in_count || join->join_type != prev_join_type) {
    MarkChanged(changed);
  }

  auto has_unsafe_pred =
      [](const std::vector<std::unique_ptr<BoundExpr>>& preds) {
        for (const auto& p : preds) {
          if (IsUnsafePushdownExpr(p.get())) {
            return true;
          }
        }
        return false;
      };
  const bool child_guard = has_above_guard || has_unsafe_pred(stay_above) ||
                           has_unsafe_pred(new_on_preds);
  join->children[0] = PushDownRecursive(
      std::move(join->children[0]), std::move(left_push), child_guard, changed);
  join->children[1] =
      PushDownRecursive(std::move(join->children[1]), std::move(right_push),
                        child_guard, changed);
  join->schema = LogicalJoin::JoinOutputSchema(
      join->join_type, join->children[0]->schema, join->children[1]->schema,
      join->mark_col_name);
  join->bindings = LogicalJoin::JoinOutputBindings(
      join->join_type, join->children[0]->bindings, join->children[1]->bindings,
      join->mark_binding);

  join->condition = CombineAndConjuncts(std::move(new_on_preds));
  if (join->condition == nullptr && had_on_cond &&
      join->join_type != JoinType::CROSS) {
    // Preserve non-null ON condition on outer joins when all ON predicates
    // pushed into the nullable side (`LEFT JOIN ... ON TRUE`).
    join->condition =
        std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
  }

  return WrapWithFilterIfNonEmpty(std::move(join), std::move(stay_above),
                                  changed);
}

// Pushes outer predicates through a `LogicalSubquery` boundary when no hard
// barrier (`LIMIT`, `RECURSIVE_UNION`, `LOCK_ROWS`, volatile projection/window)
// blocks forwarding, preserving exact fault/volatility order across
// cross-boundary operators (`AGGREGATE`/`UNION`/`SET_OP`/`DISTINCT`/`CTE`).
std::unique_ptr<LogicalPlanNode> PushDownIntoSubquery(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  auto sub = std::unique_ptr<LogicalSubquery>(
      static_cast<LogicalSubquery*>(node.release()));
  if (sub->children.empty() || sub->children[0] == nullptr) {
    return WrapWithFilterIfNonEmpty(std::move(sub), std::move(incoming_preds),
                                    changed);
  }

  // Push outer predicates into the subquery ONLY when no hard barrier
  // (`LIMIT`, `RECURSIVE_UNION`, `LOCK_ROWS`, volatile projection/window)
  // lies inside its top pipeline and outer bindings map 1:1 onto inner
  // output bindings.
  const auto& inner_bindings = sub->children[0]->bindings;
  const auto& inner_schema = sub->children[0]->schema;
  if (incoming_preds.empty() ||
      HasSubqueryPushdownBarrier(sub->children[0].get()) ||
      sub->bindings.size() != inner_bindings.size() ||
      inner_schema.size() != inner_bindings.size()) {
    const bool child_guard = has_above_guard || !incoming_preds.empty();
    sub->children[0] = PushDownRecursive(std::move(sub->children[0]), {},
                                         child_guard, changed);
    return WrapWithFilterIfNonEmpty(std::move(sub), std::move(incoming_preds),
                                    changed);
  }

  const bool has_cross_boundary =
      SubtreeContainsCrossBoundaryOp(sub->children[0].get());

  std::vector<std::unique_ptr<BoundExpr>> to_forward;
  std::vector<std::unique_ptr<BoundExpr>> stay_above;

  if (!has_cross_boundary) {
    // Plain SPJ derived table: preserve existing full-forwarding behavior.
    to_forward = std::move(incoming_preds);
  } else {
    // Cross-boundary derived table (`AGGREGATE`/`UNION`/`SET_OP`/
    // `DISTINCT`/`CTE_ANCHOR`): single left-to-right pass preserving exact
    // fault, volatility, and subquery guard order.
    const ankerl::unordered_dense::set<ColumnBinding> sub_binding_set(
        sub->bindings.begin(), sub->bindings.end());
    bool saw_unsafe = has_above_guard;

    for (auto& p : incoming_preds) {
      if (p == nullptr) {
        continue;
      }
      const bool p_unsafe = IsUnsafePushdownExpr(p.get());
      if (saw_unsafe || p_unsafe) {
        stay_above.push_back(std::move(p));
        if (p_unsafe) {
          saw_unsafe = true;
        }
        continue;
      }

      ankerl::unordered_dense::set<ColumnBinding> refs;
      CollectReferencedBindings(p.get(), &refs);
      bool all_local = !refs.empty();
      for (const ColumnBinding& b : refs) {
        if (!sub_binding_set.contains(b)) {
          all_local = false;
          break;
        }
      }
      if (!all_local) {
        stay_above.push_back(std::move(p));
      } else {
        to_forward.push_back(std::move(p));
      }
    }
  }

  if (to_forward.empty()) {
    // Inner filters inside `sub->children[0]` always execute before
    // `stay_above`, so `stay_above` does not guard internal child pushdown.
    sub->children[0] = PushDownRecursive(std::move(sub->children[0]), {},
                                         has_above_guard, changed);
    return WrapWithFilterIfNonEmpty(std::move(sub), std::move(stay_above),
                                    changed);
  }

  MarkChanged(changed);

  // Translate outer references to `sub->bindings[i]` into inner references
  // targeting `inner_bindings[i]` (also lifting any depth-1 outer refs
  // inside correlated subqueries appearing in `to_forward`).
  std::vector<std::unique_ptr<BoundExpr>> inner_col_refs;
  inner_col_refs.reserve(inner_bindings.size());
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> sub_map;
  sub_map.reserve(sub->bindings.size());

  for (size_t i = 0; i < sub->bindings.size(); ++i) {
    inner_col_refs.push_back(std::make_unique<BoundColumnRefExpr>(
        inner_bindings[i], inner_schema[i].type, inner_schema[i].name));
    sub_map.emplace(sub->bindings[i], inner_col_refs.back().get());
  }

  std::vector<std::unique_ptr<BoundExpr>> rewritten_preds;
  rewritten_preds.reserve(to_forward.size());
  for (auto& p : to_forward) {
    rewritten_preds.push_back(
        optimizer_detail::SubstituteColumnBindings(std::move(p), sub_map));
  }

  // Every conjunct in `to_forward` appeared strictly BEFORE any unsafe
  // conjunct retained in `stay_above`, so propagate `has_above_guard`
  // without poisoning child cross-boundary pushdown via trailing
  // `stay_above` predicates (e.g. `WHERE sub.a = 1 AND sub.s > 10`).
  sub->children[0] =
      PushDownRecursive(std::move(sub->children[0]), std::move(rewritten_preds),
                        has_above_guard, changed);
  return WrapWithFilterIfNonEmpty(std::move(sub), std::move(stay_above),
                                  changed);
}

// Pushes pure, fault-free, SQL-equality-congruent predicates below
// `LogicalDistinct`, `LogicalWindow`, or `LogicalPartitionedTopN` when they
// constrain only whole partitions or exact-equality output columns.
std::unique_ptr<LogicalPlanNode> PushDownIntoDistinctOrWindow(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  switch (node->kind) {
    case LogicalPlanKind::DISTINCT: {
      // Single left-to-right pass: push only pure, fault-free, non-volatile,
      // subquery-free, SQL-equality-congruent conjuncts below `LogicalDistinct`
      // and never push later predicates past an earlier unsafe guard.
      ankerl::unordered_dense::set<ColumnBinding> non_exact_cols;
      for (size_t i = 0; i < node->bindings.size() && i < node->schema.size();
           ++i) {
        if (!IsExactFdType(node->schema[i].type)) {
          non_exact_cols.insert(node->bindings[i]);
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> push_down;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;
      bool saw_unsafe = has_above_guard;

      for (auto& p : incoming_preds) {
        if (p == nullptr) {
          continue;
        }
        const bool p_unsafe = IsUnsafePushdownExpr(p.get());
        if (saw_unsafe || p_unsafe ||
            !IsCongruentForSqlEquality(p.get(), non_exact_cols)) {
          keep_above.push_back(std::move(p));
          if (p_unsafe) {
            saw_unsafe = true;
          }
        } else {
          push_down.push_back(std::move(p));
        }
      }

      if (!push_down.empty()) {
        MarkChanged(changed);
      }

      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] =
            PushDownRecursive(std::move(node->children[0]),
                              std::move(push_down), has_above_guard, changed);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                      changed);
    }

    case LogicalPlanKind::GAPFILL: {
      auto& gf = static_cast<LogicalGapfill&>(*node);

      // Push a conjunct below `LogicalGapfill` ONLY when:
      //   1. `group_key_bindings` is non-empty (filtering whole device/entity
      //      groups never alters synthetic gap rows of surviving groups),
      //   2. no earlier unsafe/kept guard precedes it (`!saw_unsafe`) and the
      //      conjunct itself is fault-free, non-volatile, and subquery-free,
      //   3. its referenced columns are non-empty and strictly a subset of
      //      `group_key_bindings` (blocks pushing bucket predicates, gapfilled
      //      predicates, aggregate predicates, and constant `HAVING FALSE`
      //      when ungrouped!), AND
      //   4. it is SQL-equality congruent over any non-exact group key types
      //      (`FLOAT8`, `INTERVAL`, `JSONB`).
      ankerl::unordered_dense::set<ColumnBinding> key_bindings(
          gf.group_key_bindings.begin(), gf.group_key_bindings.end());
      ankerl::unordered_dense::set<ColumnBinding> non_exact_keys;
      for (size_t i = 0; i < gf.bindings.size() && i < gf.schema.size(); ++i) {
        if (key_bindings.contains(gf.bindings[i]) &&
            !IsExactFdType(gf.schema[i].type)) {
          non_exact_keys.insert(gf.bindings[i]);
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> push_down;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;
      bool saw_unsafe = has_above_guard;

      for (auto& pred : incoming_preds) {
        if (pred == nullptr) {
          continue;
        }
        const bool p_unsafe = IsUnsafePushdownExpr(pred.get());
        bool can_push = !saw_unsafe && !p_unsafe && !key_bindings.empty();
        if (can_push) {
          ankerl::unordered_dense::set<ColumnBinding> refs;
          CollectReferencedBindings(pred.get(), &refs);
          if (refs.empty()) {
            can_push = false;
          } else {
            for (const ColumnBinding& b : refs) {
              if (!key_bindings.contains(b)) {
                can_push = false;
                break;
              }
            }
          }
          if (can_push &&
              !IsCongruentForSqlEquality(pred.get(), non_exact_keys)) {
            can_push = false;
          }
        }
        if (can_push) {
          push_down.push_back(std::move(pred));
        } else {
          keep_above.push_back(std::move(pred));
          if (p_unsafe) {
            saw_unsafe = true;
          }
        }
      }

      if (!push_down.empty()) {
        MarkChanged(changed);
      }

      if (!gf.children.empty() && gf.children[0] != nullptr) {
        const bool child_guard = has_above_guard || !keep_above.empty();
        gf.children[0] = PushDownRecursive(std::move(gf.children[0]),
                                           std::move(push_down), child_guard,
                                           changed);
      }
      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                      changed);
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);

      // Push a conjunct below `LogicalWindow` ONLY when:
      //   1. `partition_by` is non-empty (filtering whole partitions never
      //      alters window results of surviving partitions),
      //   2. the conjunct is non-volatile and contains no subqueries, AND
      //   3. every column referenced by the conjunct is a direct column ref in
      //      `partition_by` (and at least one column is referenced).
      ankerl::unordered_dense::set<ColumnBinding> part_bindings;
      for (const auto& p : win.partition_by) {
        if (p != nullptr && p->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*p);
          if (ref.binding.IsValid()) {
            part_bindings.insert(ref.binding);
          }
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> push_down;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;

      for (auto& pred : incoming_preds) {
        bool can_push = !part_bindings.empty() && pred != nullptr &&
                        !optimizer_detail::ExprHasVolatile(pred.get()) &&
                        !optimizer_detail::ExprHasSubquery(pred.get());
        if (can_push) {
          ankerl::unordered_dense::set<ColumnBinding> refs;
          VisitBoundExpr(*pred, [&](const BoundExpr& n) {
            if (n.kind == BoundExprKind::COLUMN_REF) {
              refs.insert(static_cast<const BoundColumnRefExpr&>(n).binding);
            }
            return true;
          });
          if (refs.empty()) {
            can_push = false;
          } else {
            for (const ColumnBinding& b : refs) {
              if (!part_bindings.contains(b)) {
                can_push = false;
                break;
              }
            }
          }
        }
        if (can_push) {
          push_down.push_back(std::move(pred));
        } else {
          keep_above.push_back(std::move(pred));
        }
      }

      if (!push_down.empty()) {
        MarkChanged(changed);
      }

      if (!win.children.empty() && win.children[0] != nullptr) {
        const bool child_guard = has_above_guard || !keep_above.empty();
        win.children[0] =
            PushDownRecursive(std::move(win.children[0]), std::move(push_down),
                              child_guard, changed);
      }
      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                      changed);
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(*node);

      // Identical partition-boundary rule to `LogicalWindow`: only non-volatile
      // subquery-free predicates referencing strictly `partition_by` columns
      // (and SQL-equality-congruent for non-exact types) may push below.
      ankerl::unordered_dense::set<ColumnBinding> part_bindings;
      ankerl::unordered_dense::set<ColumnBinding> non_exact_part;
      for (const auto& p : ptn.partition_by) {
        if (p != nullptr && p->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*p);
          if (ref.binding.IsValid()) {
            part_bindings.insert(ref.binding);
            if (!IsExactFdType(ref.return_type)) {
              non_exact_part.insert(ref.binding);
            }
          }
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> push_down;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;

      for (auto& pred : incoming_preds) {
        bool can_push = !part_bindings.empty() && pred != nullptr &&
                        !optimizer_detail::ExprHasVolatile(pred.get()) &&
                        !optimizer_detail::ExprHasSubquery(pred.get());
        if (can_push) {
          ankerl::unordered_dense::set<ColumnBinding> refs;
          VisitBoundExpr(*pred, [&](const BoundExpr& n) {
            if (n.kind == BoundExprKind::COLUMN_REF) {
              refs.insert(static_cast<const BoundColumnRefExpr&>(n).binding);
            }
            return true;
          });
          if (refs.empty()) {
            can_push = false;
          } else {
            for (const ColumnBinding& b : refs) {
              if (!part_bindings.contains(b)) {
                can_push = false;
                break;
              }
            }
          }
          if (can_push &&
              !IsCongruentForSqlEquality(pred.get(), non_exact_part)) {
            can_push = false;
          }
        }
        if (can_push) {
          push_down.push_back(std::move(pred));
        } else {
          keep_above.push_back(std::move(pred));
        }
      }

      if (!push_down.empty()) {
        MarkChanged(changed);
      }

      if (!ptn.children.empty() && ptn.children[0] != nullptr) {
        const bool child_guard = has_above_guard || !keep_above.empty();
        ptn.children[0] =
            PushDownRecursive(std::move(ptn.children[0]), std::move(push_down),
                              child_guard, changed);
      }
      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                      changed);
    }

    default:
      return WrapWithFilterIfNonEmpty(std::move(node),
                                      std::move(incoming_preds), changed);
  }
}

// Pushes `HAVING` predicates referencing strictly common `GROUP BY` columns
// (present in EVERY grouping set) below `LogicalAggregate`.
std::unique_ptr<LogicalPlanNode> PushDownIntoAggregate(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  auto& agg = static_cast<LogicalAggregate&>(*node);
  if (agg.children.empty() || agg.children[0] == nullptr) {
    return WrapWithFilterIfNonEmpty(std::move(node), std::move(incoming_preds),
                                    changed);
  }

  // Compute the intersection of `group_by` indices active in EVERY
  // grouping set. A column omitted by any grouping set (e.g. `()` in
  // `ROLLUP`) receives NULL-padded summary rows and MUST NOT have filters
  // pushed below `LogicalAggregate`.
  ankerl::unordered_dense::set<size_t> common_gb_indices;
  if (agg.grouping_sets.empty()) {
    for (size_t i = 0; i < agg.group_by.size(); ++i) {
      common_gb_indices.insert(i);
    }
  } else {
    common_gb_indices.insert(agg.grouping_sets[0].begin(),
                             agg.grouping_sets[0].end());
    for (size_t s = 1; s < agg.grouping_sets.size(); ++s) {
      ankerl::unordered_dense::set<size_t> cur(agg.grouping_sets[s].begin(),
                                               agg.grouping_sets[s].end());
      for (auto it = common_gb_indices.begin();
           it != common_gb_indices.end();) {
        if (!cur.contains(*it)) {
          it = common_gb_indices.erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  // Map eligible common `group_by` output bindings -> child expressions,
  // tracking non-exact types (`FLOAT8`, `INTERVAL`, `JSONB`) separately so
  // representation-sensitive predicates stay above `LogicalAggregate`.
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> gb_map;
  ankerl::unordered_dense::set<ColumnBinding> non_exact_gb;

  for (size_t idx : common_gb_indices) {
    if (idx >= agg.group_by.size() || idx >= agg.bindings.size()) {
      continue;
    }
    const BoundExpr* gb_expr = agg.group_by[idx].get();
    if (gb_expr == nullptr || optimizer_detail::ExprHasVolatile(gb_expr) ||
        optimizer_detail::ExprHasSubquery(gb_expr)) {
      continue;
    }
    gb_map.emplace(agg.bindings[idx], gb_expr);
    if (!IsExactFdType(gb_expr->return_type)) {
      non_exact_gb.insert(agg.bindings[idx]);
    }
  }

  std::vector<std::unique_ptr<BoundExpr>> push_down;
  std::vector<std::unique_ptr<BoundExpr>> keep_above;
  bool saw_unsafe = has_above_guard;

  for (auto& pred : incoming_preds) {
    if (pred == nullptr) {
      continue;
    }

    const bool p_unsafe = IsUnsafePushdownExpr(pred.get());

    // Strict soundness checks (single left-to-right pass):
    //   1. Never push past an earlier unsafe conjunct (`saw_unsafe`), and
    //      keep faulting/volatile/subquery conjuncts above `Aggregate`.
    //   2. Non-empty `refs` (blocks pushing `HAVING FALSE` below global /
    //      `ROLLUP` aggregates, which synthesize 1 row on empty input!).
    //   3. Every referenced binding lies in `gb_map`.
    //   4. SQL-equality congruent over any non-exact grouping columns.
    bool can_push = !saw_unsafe && !p_unsafe && !gb_map.empty();
    if (can_push) {
      ankerl::unordered_dense::set<ColumnBinding> refs;
      CollectReferencedBindings(pred.get(), &refs);
      if (refs.empty()) {
        can_push = false;
      } else {
        for (const ColumnBinding& b : refs) {
          if (!gb_map.contains(b)) {
            can_push = false;
            break;
          }
        }
      }
      if (can_push && !IsCongruentForSqlEquality(pred.get(), non_exact_gb)) {
        can_push = false;
      }
    }

    if (can_push) {
      auto rewritten = FoldConstantExpr(
          optimizer_detail::SubstituteColumnBindings(std::move(pred), gb_map));
      push_down.push_back(std::move(rewritten));
    } else {
      keep_above.push_back(std::move(pred));
      if (p_unsafe) {
        saw_unsafe = true;
      }
    }
  }

  if (!push_down.empty()) {
    MarkChanged(changed);
  }

  agg.children[0] =
      PushDownRecursive(std::move(agg.children[0]), std::move(push_down),
                        has_above_guard, changed);
  return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                  changed);
}

// Pushes pure, fault-free, left-only predicates below the left input of a
// `LogicalDependentJoin` while keeping mark-testing and RHS predicates above.
std::unique_ptr<LogicalPlanNode> PushDownIntoDependentJoin(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  auto& dj = static_cast<LogicalDependentJoin&>(*node);
  if (dj.children.size() < 2 || dj.children[0] == nullptr ||
      dj.children[1] == nullptr) {
    return WrapWithFilterIfNonEmpty(std::move(node), std::move(incoming_preds),
                                    changed);
  }

  const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
      dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
  const ankerl::unordered_dense::set<ColumnBinding> right_bindings(
      dj.children[1]->bindings.begin(), dj.children[1]->bindings.end());

  std::vector<std::unique_ptr<BoundExpr>> left_push;
  std::vector<std::unique_ptr<BoundExpr>> stay_above;
  bool saw_unsafe = has_above_guard;
  for (auto& p : incoming_preds) {
    if (p == nullptr) {
      continue;
    }
    const bool p_unsafe = IsUnsafePushdownExpr(p.get());
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(p.get(), &refs);
    const bool uses_mark =
        (dj.join_type == JoinType::MARK && dj.mark_binding.IsValid() &&
         refs.contains(dj.mark_binding));
    const auto [uses_left, uses_right] =
        ClassifySides(p.get(), left_bindings, right_bindings);
    if (!saw_unsafe && !p_unsafe && uses_left && !uses_right && !uses_mark) {
      left_push.push_back(std::move(p));
    } else {
      stay_above.push_back(std::move(p));
      if (p_unsafe || uses_mark) {
        saw_unsafe = true;
      }
    }
  }

  if (!left_push.empty()) {
    MarkChanged(changed);
  }

  dj.children[0] =
      PushDownRecursive(std::move(dj.children[0]), std::move(left_push),
                        has_above_guard, changed);
  dj.children[1] = PushDownRecursive(std::move(dj.children[1]), {},
                                     /*has_above_guard=*/true, changed);
  dj.schema =
      LogicalJoin::JoinOutputSchema(dj.join_type, dj.children[0]->schema,
                                    dj.children[1]->schema, dj.mark_col_name);
  dj.bindings = LogicalJoin::JoinOutputBindings(
      dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
      dj.mark_binding);
  return WrapWithFilterIfNonEmpty(std::move(node), std::move(stay_above),
                                  changed);
}

// Pushes outer predicates into `CTE_ANCHOR`'s consumer and hoists safe
// conjuncts common to ALL consumer `LogicalCteScan` sites into the producer.
std::unique_ptr<LogicalPlanNode> PushDownIntoCteAnchor(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  auto& anc = static_cast<LogicalCteAnchor&>(*node);
  if (anc.children.size() < 2 || anc.children[0] == nullptr ||
      anc.children[1] == nullptr) {
    return WrapWithFilterIfNonEmpty(std::move(node), std::move(incoming_preds),
                                    changed);
  }

  if (!incoming_preds.empty()) {
    MarkChanged(changed);
  }

  // Step 1: Push outer predicates into the consumer first so every
  // consumer-local predicate targeting `LogicalCteScan(anc.cte_id)` lands
  // in a `LogicalFilter` directly atop its `LogicalCteScan`.
  anc.children[1] =
      PushDownRecursive(std::move(anc.children[1]), std::move(incoming_preds),
                        has_above_guard, changed);

  // Step 2: Hoist safe predicates from consumer `LogicalCteScan` sites
  // into `producer` ONLY for auto-materialized, non-recursive,
  // non-volatile CTEs with zero hidden references inside un-decorrelated
  // `BoundSubqueryExpr`s. Explicit `AS MATERIALIZED` stays a strict fence!
  std::vector<std::unique_ptr<BoundExpr>> hoisted_preds;
  const LogicalPlanNode* prod = anc.children[0].get();

  const bool cte_eligible =
      !anc.is_recursive && !anc.explicit_materialized &&
      !PlanContainsVolatileForCtePushdown(prod) &&
      !PlanHasSubqueryCteRef(anc.children[1].get(), anc.cte_id);

  if (cte_eligible) {
    std::vector<CteConsumerSite> sites;
    CollectCteConsumerSites(&anc.children[1], anc.cte_id,
                            /*inside_dependent_rhs=*/false, &sites);

    bool all_sites_filtered_and_aligned = !sites.empty();
    for (const CteConsumerSite& site : sites) {
      if (site.scan == nullptr || site.filter_slot == nullptr ||
          *site.filter_slot == nullptr ||
          site.scan->bindings.size() != prod->bindings.size() ||
          site.scan->schema.size() != prod->schema.size()) {
        all_sites_filtered_and_aligned = false;
        break;
      }
      for (size_t i = 0; i < prod->schema.size(); ++i) {
        if (site.scan->schema[i].type != prod->schema[i].type) {
          all_sites_filtered_and_aligned = false;
          break;
        }
      }
      if (!all_sites_filtered_and_aligned) {
        break;
      }
    }

    if (all_sites_filtered_and_aligned) {
      // Prepare reusable producer column ref targets for positional remap.
      std::vector<std::unique_ptr<BoundExpr>> prod_refs;
      prod_refs.reserve(prod->bindings.size());
      for (size_t i = 0; i < prod->bindings.size() && i < prod->schema.size();
           ++i) {
        prod_refs.push_back(std::make_unique<BoundColumnRefExpr>(
            prod->bindings[i], prod->schema[i].type, prod->schema[i].name));
      }

      // For each consumer site, flatten its enclosing `LogicalFilter`,
      // extract safe prefix conjuncts (stopping before any volatile,
      // subquery, or potentially faulting conjunct to preserve order), and
      // remap them to producer bindings.
      struct SiteRemapped {
        std::vector<std::unique_ptr<BoundExpr>> raw_conjs;
        std::vector<std::unique_ptr<BoundExpr>> remapped_safe;
        std::vector<size_t> safe_raw_indices;
      };
      std::vector<SiteRemapped> site_info(sites.size());

      for (size_t s = 0; s < sites.size(); ++s) {
        auto& filter = static_cast<LogicalFilter&>(*(*sites[s].filter_slot));
        FlattenAndConjuncts(
            filter.predicate ? filter.predicate->Clone() : nullptr,
            &site_info[s].raw_conjs);

        ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>
            scan_to_prod;
        const ankerl::unordered_dense::set<ColumnBinding> scan_binding_set(
            sites[s].scan->bindings.begin(), sites[s].scan->bindings.end());
        scan_to_prod.reserve(prod_refs.size());
        for (size_t i = 0; i < prod_refs.size(); ++i) {
          scan_to_prod.emplace(sites[s].scan->bindings[i], prod_refs[i].get());
        }

        for (size_t ci = 0; ci < site_info[s].raw_conjs.size(); ++ci) {
          const BoundExpr* c = site_info[s].raw_conjs[ci].get();
          if (c == nullptr) {
            continue;
          }
          if (IsUnsafePushdownExpr(c)) {
            // Stop scanning past the first unsafe conjunct so hoisting
            // never reorders a safe predicate ahead of a volatile/faulting
            // conjunct.
            break;
          }
          if (optimizer_detail::ExprHasOuterRef(c)) {
            // Never lift an outer-correlated predicate outside its
            // enclosing correlated scope into `CTE_ANCHOR`'s producer.
            continue;
          }

          ankerl::unordered_dense::set<ColumnBinding> refs;
          CollectReferencedBindings(c, &refs);
          bool all_scan_cols = !refs.empty();
          for (const ColumnBinding& b : refs) {
            if (!scan_binding_set.contains(b)) {
              all_scan_cols = false;
              break;
            }
          }
          if (!all_scan_cols) {
            continue;
          }

          auto remapped =
              FoldConstantExpr(optimizer_detail::SubstituteColumnBindings(
                  c->Clone(), scan_to_prod));
          if (remapped != nullptr) {
            site_info[s].remapped_safe.push_back(std::move(remapped));
            site_info[s].safe_raw_indices.push_back(ci);
          }
        }
      }

      // Intersect remapped safe conjuncts across ALL consumer sites:
      //   - `sites.size() == 1` -> hoists every safe conjunct on the sole scan
      //   - `sites.size() >= 2` -> hoists conjuncts common to ALL scans
      for (size_t j = 0; j < site_info[0].remapped_safe.size(); ++j) {
        const BoundExpr* cand = site_info[0].remapped_safe[j].get();

        bool already_hoisted = false;
        for (const auto& prev : hoisted_preds) {
          if (BoundExprEquals(*prev, *cand)) {
            already_hoisted = true;
            break;
          }
        }
        if (already_hoisted) {
          continue;
        }

        bool in_all = true;
        for (size_t s = 1; s < sites.size(); ++s) {
          bool found = false;
          for (const auto& other : site_info[s].remapped_safe) {
            if (BoundExprEquals(*other, *cand)) {
              found = true;
              break;
            }
          }
          if (!found) {
            in_all = false;
            break;
          }
        }
        if (in_all) {
          hoisted_preds.push_back(cand->Clone());
        }
      }

      // Move hoisted conjuncts out of each consumer's `LogicalFilter` so
      // they are evaluated once in the producer and Stage 2 converges
      // cleanly without re-hoisting on the next iteration.
      if (!hoisted_preds.empty()) {
        MarkChanged(changed);
        for (size_t s = 0; s < sites.size(); ++s) {
          ankerl::unordered_dense::set<size_t> remove_indices;
          for (size_t k = 0; k < site_info[s].remapped_safe.size(); ++k) {
            const BoundExpr* rem = site_info[s].remapped_safe[k].get();
            for (const auto& h : hoisted_preds) {
              if (BoundExprEquals(*rem, *h)) {
                remove_indices.insert(site_info[s].safe_raw_indices[k]);
                break;
              }
            }
          }

          std::vector<std::unique_ptr<BoundExpr>> remaining;
          for (size_t ci = 0; ci < site_info[s].raw_conjs.size(); ++ci) {
            if (!remove_indices.contains(ci)) {
              remaining.push_back(std::move(site_info[s].raw_conjs[ci]));
            }
          }

          auto& filter = static_cast<LogicalFilter&>(*(*sites[s].filter_slot));
          if (remaining.empty()) {
            *sites[s].filter_slot = std::move(filter.children[0]);
          } else {
            filter.predicate = CombineAndConjuncts(std::move(remaining));
          }
        }
      }
    }
  }

  anc.children[0] =
      PushDownRecursive(std::move(anc.children[0]), std::move(hoisted_preds),
                        /*has_above_guard=*/true, changed);
  return node;
}

// Pushes safe predicates via positional binding remapping into every branch of
// `LogicalUnion` (`UNION ALL`) or `LogicalSetOp` (`INTERSECT`/`EXCEPT`).
std::unique_ptr<LogicalPlanNode> PushDownIntoSetOpOrUnion(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  switch (node->kind) {
    case LogicalPlanKind::UNION: {
      // Push safe conjuncts into EVERY branch of `LogicalUnion` (`UNION ALL`)
      // via positional `ColumnBinding` remapping when all branches match arity
      // and exact column types.
      bool aligned = !node->children.empty();
      for (const auto& ch : node->children) {
        if (ch == nullptr || ch->bindings.size() != node->bindings.size() ||
            ch->schema.size() != node->schema.size()) {
          aligned = false;
          break;
        }
        for (size_t i = 0; i < node->schema.size(); ++i) {
          if (ch->schema[i].type != node->schema[i].type) {
            aligned = false;
            break;
          }
        }
        if (!aligned) {
          break;
        }
      }

      if (!aligned || incoming_preds.empty()) {
        const bool child_guard = has_above_guard || !incoming_preds.empty();
        for (auto& ch : node->children) {
          if (ch != nullptr) {
            ch = PushDownRecursive(std::move(ch), {}, child_guard, changed);
          }
        }
        return WrapWithFilterIfNonEmpty(std::move(node),
                                        std::move(incoming_preds), changed);
      }

      const ankerl::unordered_dense::set<ColumnBinding> out_binding_set(
          node->bindings.begin(), node->bindings.end());
      std::vector<std::unique_ptr<BoundExpr>> pushable;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;
      bool saw_unsafe = has_above_guard;

      // Single left-to-right pass preserving exact fault/volatility order.
      for (auto& p : incoming_preds) {
        if (p == nullptr) {
          continue;
        }
        const bool p_unsafe = IsUnsafePushdownExpr(p.get());
        if (saw_unsafe || p_unsafe) {
          keep_above.push_back(std::move(p));
          if (p_unsafe) {
            saw_unsafe = true;
          }
          continue;
        }

        ankerl::unordered_dense::set<ColumnBinding> refs;
        CollectReferencedBindings(p.get(), &refs);
        bool all_local = !refs.empty();
        for (const ColumnBinding& b : refs) {
          if (!out_binding_set.contains(b)) {
            all_local = false;
            break;
          }
        }
        if (!all_local) {
          keep_above.push_back(std::move(p));
        } else {
          pushable.push_back(std::move(p));
        }
      }

      if (!pushable.empty()) {
        MarkChanged(changed);
      }

      for (auto& ch : node->children) {
        std::vector<std::unique_ptr<BoundExpr>> branch_preds;
        if (!pushable.empty()) {
          std::vector<std::unique_ptr<BoundExpr>> ch_refs;
          ch_refs.reserve(ch->bindings.size());
          ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> remap;
          remap.reserve(node->bindings.size());
          for (size_t i = 0; i < node->bindings.size(); ++i) {
            ch_refs.push_back(std::make_unique<BoundColumnRefExpr>(
                ch->bindings[i], ch->schema[i].type, ch->schema[i].name));
            remap.emplace(node->bindings[i], ch_refs.back().get());
          }
          branch_preds.reserve(pushable.size());
          for (const auto& p : pushable) {
            branch_preds.push_back(FoldConstantExpr(
                optimizer_detail::SubstituteColumnBindings(p->Clone(), remap)));
          }
        }
        ch = PushDownRecursive(std::move(ch), std::move(branch_preds),
                               has_above_guard, changed);
      }

      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                      changed);
    }

    case LogicalPlanKind::SET_OP: {
      // Push safe, fault-free, SQL-equality-congruent conjuncts into BOTH
      // children of `INTERSECT [ALL]` and `EXCEPT [ALL]`.
      //   - `!MayRaiseRuntimeError` is unconditionally required so unmatched
      //     rows in either branch (e.g., RHS of `EXCEPT`) never raise spurious
      //     errors.
      //   - `IsCongruentForSqlEquality` is required so non-exact types
      //     (`-0.0`/`+0.0`, `'1 day'`/`'24 hours'`) preserve exact matching.
      bool aligned =
          (node->children.size() == 2 && node->children[0] != nullptr &&
           node->children[1] != nullptr);
      if (aligned) {
        for (const auto& ch : node->children) {
          if (ch->bindings.size() != node->bindings.size() ||
              ch->schema.size() != node->schema.size()) {
            aligned = false;
            break;
          }
          for (size_t i = 0; i < node->schema.size(); ++i) {
            if (ch->schema[i].type != node->schema[i].type) {
              aligned = false;
              break;
            }
          }
          if (!aligned) {
            break;
          }
        }
      }

      if (!aligned || incoming_preds.empty()) {
        const bool child_guard = has_above_guard || !incoming_preds.empty();
        for (auto& ch : node->children) {
          if (ch != nullptr) {
            ch = PushDownRecursive(std::move(ch), {}, child_guard, changed);
          }
        }
        return WrapWithFilterIfNonEmpty(std::move(node),
                                        std::move(incoming_preds), changed);
      }

      const ankerl::unordered_dense::set<ColumnBinding> out_binding_set(
          node->bindings.begin(), node->bindings.end());
      ankerl::unordered_dense::set<ColumnBinding> non_exact_cols;
      for (size_t i = 0; i < node->bindings.size() && i < node->schema.size();
           ++i) {
        if (!IsExactFdType(node->schema[i].type)) {
          non_exact_cols.insert(node->bindings[i]);
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> pushable;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;
      bool saw_unsafe = has_above_guard;

      for (auto& p : incoming_preds) {
        if (p == nullptr) {
          continue;
        }
        const bool p_unsafe = IsUnsafePushdownExpr(p.get());
        bool can_push = !saw_unsafe && !p_unsafe &&
                        IsCongruentForSqlEquality(p.get(), non_exact_cols);
        if (can_push) {
          ankerl::unordered_dense::set<ColumnBinding> refs;
          CollectReferencedBindings(p.get(), &refs);
          if (refs.empty()) {
            can_push = false;
          } else {
            for (const ColumnBinding& b : refs) {
              if (!out_binding_set.contains(b)) {
                can_push = false;
                break;
              }
            }
          }
        }

        if (can_push) {
          pushable.push_back(std::move(p));
        } else {
          keep_above.push_back(std::move(p));
          if (p_unsafe) {
            saw_unsafe = true;
          }
        }
      }

      if (!pushable.empty()) {
        MarkChanged(changed);
      }

      for (auto& ch : node->children) {
        std::vector<std::unique_ptr<BoundExpr>> branch_preds;
        if (!pushable.empty()) {
          std::vector<std::unique_ptr<BoundExpr>> ch_refs;
          ch_refs.reserve(ch->bindings.size());
          ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> remap;
          remap.reserve(node->bindings.size());
          for (size_t i = 0; i < node->bindings.size(); ++i) {
            ch_refs.push_back(std::make_unique<BoundColumnRefExpr>(
                ch->bindings[i], ch->schema[i].type, ch->schema[i].name));
            remap.emplace(node->bindings[i], ch_refs.back().get());
          }
          branch_preds.reserve(pushable.size());
          for (const auto& p : pushable) {
            branch_preds.push_back(FoldConstantExpr(
                optimizer_detail::SubstituteColumnBindings(p->Clone(), remap)));
          }
        }
        ch = PushDownRecursive(std::move(ch), std::move(branch_preds),
                               has_above_guard, changed);
      }

      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above),
                                      changed);
    }

    default:
      return WrapWithFilterIfNonEmpty(std::move(node),
                                      std::move(incoming_preds), changed);
  }
}

std::unique_ptr<LogicalPlanNode> PushDownRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds,
    bool has_above_guard, bool* changed) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      auto filter = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      if (filter->children.empty() || filter->children[0] == nullptr) {
        return filter;
      }

      // Preserve `Filter(TRUE, Values)` for table-less `SELECT ... WHERE TRUE`
      // tests when there are no additional incoming predicates.
      if (filter->children[0]->kind == LogicalPlanKind::VALUES &&
          incoming_preds.empty() && filter->predicate != nullptr &&
          filter->predicate->kind == BoundExprKind::CONSTANT) {
        return filter;
      }

      const bool merged_filters =
          !incoming_preds.empty() || filter->predicate == nullptr;
      std::vector<std::unique_ptr<BoundExpr>> merged;
      FlattenAndConjuncts(std::move(filter->predicate), &merged);
      for (auto& p : incoming_preds) {
        FlattenAndConjuncts(std::move(p), &merged);
      }
      const bool deduped = DeduplicateSafeConjuncts(&merged);
      if (merged_filters || deduped) {
        MarkChanged(changed);
      }
      return PushDownRecursive(std::move(filter->children[0]),
                               std::move(merged), has_above_guard, changed);
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        // Never push predicates below a `LogicalProjection` that evaluates any
        // `VOLATILE` scalar function (e.g. `nextval('s')`): substituting and
        // pushing would either duplicate the volatile call or alter how many
        // rows invoke it.
        if (ProjectionContainsVolatile(proj)) {
          const bool child_guard = has_above_guard || !incoming_preds.empty();
          proj.children[0] = PushDownRecursive(std::move(proj.children[0]), {},
                                               child_guard, changed);
          return WrapWithFilterIfNonEmpty(std::move(node),
                                          std::move(incoming_preds), changed);
        }

        if (!incoming_preds.empty()) {
          MarkChanged(changed);
        }

        ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> proj_map;
        proj_map.reserve(proj.bindings.size());
        for (size_t i = 0;
             i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
          proj_map.emplace(proj.bindings[i], proj.expressions[i].get());
        }

        std::vector<std::unique_ptr<BoundExpr>> pushed;
        pushed.reserve(incoming_preds.size());
        for (auto& p : incoming_preds) {
          auto sub =
              FoldConstantExpr(optimizer_detail::SubstituteColumnBindings(
                  std::move(p), proj_map));
          pushed.push_back(std::move(sub));
        }

        proj.children[0] =
            PushDownRecursive(std::move(proj.children[0]), std::move(pushed),
                              has_above_guard, changed);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY:
      return PushDownIntoSubquery(std::move(node), std::move(incoming_preds),
                                  has_above_guard, changed);

    case LogicalPlanKind::SORT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        if (!incoming_preds.empty()) {
          MarkChanged(changed);
        }
        node->children[0] = PushDownRecursive(std::move(node->children[0]),
                                              std::move(incoming_preds),
                                              has_above_guard, changed);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
      return PushDownIntoDistinctOrWindow(
          std::move(node), std::move(incoming_preds), has_above_guard, changed);

    case LogicalPlanKind::AGGREGATE:
      return PushDownIntoAggregate(std::move(node), std::move(incoming_preds),
                                   has_above_guard, changed);

    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::LOCK_ROWS: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        const bool child_guard = has_above_guard || !incoming_preds.empty();
        node->children[0] = PushDownRecursive(std::move(node->children[0]), {},
                                              child_guard, changed);
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                      std::move(incoming_preds), changed);
    }

    case LogicalPlanKind::JOIN: {
      auto join = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      return PushDownIntoJoin(std::move(join), std::move(incoming_preds),
                              has_above_guard, changed);
    }

    case LogicalPlanKind::DEPENDENT_JOIN:
      return PushDownIntoDependentJoin(
          std::move(node), std::move(incoming_preds), has_above_guard, changed);

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::VALUES:
      return WrapWithFilterIfNonEmpty(std::move(node),
                                      std::move(incoming_preds), changed);

    case LogicalPlanKind::CTE_ANCHOR:
      return PushDownIntoCteAnchor(std::move(node), std::move(incoming_preds),
                                   has_above_guard, changed);

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
      return PushDownIntoSetOpOrUnion(
          std::move(node), std::move(incoming_preds), has_above_guard, changed);

    case LogicalPlanKind::RECURSIVE_UNION: {
      const bool child_guard = has_above_guard || !incoming_preds.empty();
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          ch = PushDownRecursive(std::move(ch), {}, child_guard, changed);
        }
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                      std::move(incoming_preds), changed);
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] =
            PushDownRecursive(std::move(node->children[0]), {},
                              /*has_above_guard=*/false, changed);
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                      std::move(incoming_preds), changed);
  }

  return node;
}

}  // namespace

namespace optimizer_detail {

bool IsCongruentForSqlEquality(
    const BoundExpr* expr, const ankerl::unordered_dense::set<ColumnBinding>&
                               non_exact_bindings) noexcept {
  if (expr == nullptr || non_exact_bindings.empty()) {
    return true;
  }

  auto references_non_exact = [&](const BoundExpr* sub) noexcept {
    if (sub == nullptr) {
      return false;
    }
    return AnyBoundExpr(*sub, [&](const BoundExpr& n) {
      if (n.kind == BoundExprKind::COLUMN_REF) {
        return non_exact_bindings.contains(
            static_cast<const BoundColumnRefExpr&>(n).binding);
      }
      return false;
    });
  };

  if (!references_non_exact(expr)) {
    return true;
  }

  switch (expr->kind) {
    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      for (const auto& arg : b.args) {
        if (!IsCongruentForSqlEquality(arg.get(), non_exact_bindings)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF) {
        return true;
      }
      return IsCongruentForSqlEquality(nt.arg.get(), non_exact_bindings);
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
      const bool is_sql_cmp =
          (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
           bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
           bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE ||
           bin.op == BinaryOp::IS_DISTINCT_FROM ||
           bin.op == BinaryOp::IS_NOT_DISTINCT_FROM);
      if (!is_sql_cmp) {
        return false;
      }

      auto operand_ok = [&](const BoundExpr* side) noexcept {
        if (side == nullptr) {
          return false;
        }
        if (side->kind == BoundExprKind::COLUMN_REF) {
          return true;
        }
        return !references_non_exact(side);
      };
      return operand_ok(bin.left.get()) && operand_ok(bin.right.get());
    }

    default:
      return false;
  }
}

}  // namespace optimizer_detail

std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed) {
  return PushDownRecursive(std::move(plan), {}, /*has_above_guard=*/false,
                           changed);
}

std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  return PushDownPredicatesInPlan(std::move(plan), nullptr);
}

}  // namespace rocksql
