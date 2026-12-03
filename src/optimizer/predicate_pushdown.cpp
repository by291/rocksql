// =============================================================================
// optimizer/predicate_pushdown.cpp — Conjunct Utilities & Predicate Pushdown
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

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"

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
        VisitBoundExprMut(
            *expr, [cur_min_depth, depth_delta](BoundExpr& node) {
              if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
                auto& oref = static_cast<BoundOuterColRefExpr&>(node);
                if (oref.outer_depth >= cur_min_depth) {
                  oref.outer_depth += depth_delta;
                }
              } else if (node.kind == BoundExprKind::SUBQUERY) {
                auto& sub = static_cast<BoundSubqueryExpr&>(node);
                if (sub.subquery != nullptr) {
                  ShiftOuterDepthsInSelect(sub.subquery.get(),
                                           cur_min_depth + 1, depth_delta);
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
    const std::unordered_map<ColumnBinding, const BoundExpr*>& mapping);

void SubstituteSelectOuterBindings(
    BoundSelect* sel, uint32_t target_depth,
    const std::unordered_map<ColumnBinding, const BoundExpr*>& mapping) {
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
    const std::unordered_map<ColumnBinding, const BoundExpr*>& mapping) {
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
    const std::unordered_map<ColumnBinding, const BoundExpr*>& mapping) {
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
    const std::unordered_set<ColumnBinding>& left_bindings,
    const std::unordered_set<ColumnBinding>& right_bindings) {
  std::unordered_set<ColumnBinding> refs;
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

// Returns true when `expr` contains a `FunctionVolatility::VOLATILE` scalar
// function (e.g. `nextval`, `setval`, `pg_sleep`) whose evaluation count or
// side effects must NEVER be duplicated or altered by pushing predicates
// across a `LogicalProjection` / `LogicalSubquery`.
bool ExprContainsVolatileScalar(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return false;
  });
}

bool ProjectionContainsVolatile(const LogicalProjection& proj) noexcept {
  for (const auto& expr : proj.expressions) {
    if (ExprContainsVolatileScalar(expr.get())) {
      return true;
    }
  }
  return false;
}

bool HasSubqueryPushdownBarrier(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return true;
  }

  switch (node->kind) {
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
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

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(*node);
      for (const auto& p : win.partition_by) {
        if (ExprContainsVolatileScalar(p.get())) return true;
      }
      for (const auto& ob : win.order_by) {
        if (ExprContainsVolatileScalar(ob.expr.get())) return true;
      }
      for (const auto& w : win.windows) {
        if (ExprContainsVolatileScalar(w.get())) return true;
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

// Deduplicates structurally identical non-volatile, subquery-free AND-conjuncts
// in-place (preserving original left-to-right order). In SQL 3VL, `x AND x` is
// identical to `x` (including runtime faults on the same rows) whenever `x` is
// deterministic and side-effect free.
void DeduplicateSafeConjuncts(std::vector<std::unique_ptr<BoundExpr>>* preds) {
  if (preds == nullptr || preds->size() <= 1) {
    return;
  }

  std::vector<std::unique_ptr<BoundExpr>> unique_preds;
  unique_preds.reserve(preds->size());
  for (auto& p : *preds) {
    if (p == nullptr) {
      continue;
    }
    const bool safe_to_dedup =
        !ExprContainsVolatileScalar(p.get()) &&
        !AnyBoundExpr(*p, [](const BoundExpr& n) {
          return n.kind == BoundExprKind::SUBQUERY;
        });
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
    }
  }
  *preds = std::move(unique_preds);
}

std::unique_ptr<LogicalPlanNode> WrapWithFilterIfNonEmpty(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> preds) {
  if (preds.empty() || node == nullptr) {
    return node;
  }
  DeduplicateSafeConjuncts(&preds);
  if (preds.empty()) {
    return node;
  }
  return std::make_unique<LogicalFilter>(CombineAndConjuncts(std::move(preds)),
                                         std::move(node));
}

std::unique_ptr<LogicalPlanNode> PushDownRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds);

std::unique_ptr<LogicalPlanNode> PushDownIntoJoin(
    std::unique_ptr<LogicalJoin> join,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds) {
  if (join->children.size() < 2 || join->children[0] == nullptr ||
      join->children[1] == nullptr) {
    return WrapWithFilterIfNonEmpty(std::move(join), std::move(incoming_preds));
  }

  const std::unordered_set<ColumnBinding> left_bindings(
      join->children[0]->bindings.begin(), join->children[0]->bindings.end());
  const std::unordered_set<ColumnBinding> right_bindings(
      join->children[1]->bindings.begin(), join->children[1]->bindings.end());
  const bool had_on_cond = (join->condition != nullptr);

  std::vector<std::unique_ptr<BoundExpr>> on_preds;
  FlattenAndConjuncts(std::move(join->condition), &on_preds);

  std::vector<std::unique_ptr<BoundExpr>> left_push;
  std::vector<std::unique_ptr<BoundExpr>> right_push;
  std::vector<std::unique_ptr<BoundExpr>> new_on_preds;
  std::vector<std::unique_ptr<BoundExpr>> stay_above;

  if (join->join_type == JoinType::INNER ||
      join->join_type == JoinType::CROSS) {
    // Combine WHERE and ON conjuncts freely for INNER/CROSS joins. Because
    // expressions carry stable `ColumnBinding`s, right-only predicates push
    // directly into `children[1]` with zero column-index shifting.
    std::vector<std::unique_ptr<BoundExpr>> all_preds;
    all_preds.reserve(incoming_preds.size() + on_preds.size());
    for (auto& p : incoming_preds) all_preds.push_back(std::move(p));
    for (auto& p : on_preds) all_preds.push_back(std::move(p));

    for (auto& p : all_preds) {
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (uses_left && !uses_right) {
        left_push.push_back(std::move(p));
      } else if (!uses_left && uses_right) {
        right_push.push_back(std::move(p));
      } else if (uses_left && uses_right) {
        new_on_preds.push_back(std::move(p));
      } else {
        stay_above.push_back(std::move(p));
      }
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
    //     or `mark_binding`) push safely into `left`.
    //   - ON predicates referencing strictly `right` columns filter candidate
    //     right matches (note: `mark_test_expr` is kept untouched on `MARK`).
    const ColumnBinding mark_b = join->mark_binding;
    for (auto& p : incoming_preds) {
      std::unordered_set<ColumnBinding> refs;
      CollectReferencedBindings(p.get(), &refs);
      const bool uses_mark =
          (join->join_type == JoinType::MARK && mark_b.IsValid() &&
           refs.contains(mark_b));
      const auto [uses_left, uses_right] =
          ClassifySides(p.get(), left_bindings, right_bindings);
      if (uses_left && !uses_right && !uses_mark) {
        left_push.push_back(std::move(p));
      } else {
        stay_above.push_back(std::move(p));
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

  join->children[0] =
      PushDownRecursive(std::move(join->children[0]), std::move(left_push));
  join->children[1] =
      PushDownRecursive(std::move(join->children[1]), std::move(right_push));
  join->schema = LogicalJoin::JoinOutputSchema(
      join->join_type, join->children[0]->schema, join->children[1]->schema,
      join->mark_col_name);
  join->bindings = LogicalJoin::JoinOutputBindings(
      join->join_type, join->children[0]->bindings,
      join->children[1]->bindings, join->mark_binding);

  join->condition = CombineAndConjuncts(std::move(new_on_preds));
  if (join->condition == nullptr && had_on_cond &&
      join->join_type != JoinType::CROSS) {
    // Preserve non-null ON condition on outer joins when all ON predicates
    // pushed into the nullable side (`LEFT JOIN ... ON TRUE`).
    join->condition =
        std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
  }

  return WrapWithFilterIfNonEmpty(std::move(join), std::move(stay_above));
}

std::unique_ptr<LogicalPlanNode> PushDownRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds) {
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

      std::vector<std::unique_ptr<BoundExpr>> merged;
      FlattenAndConjuncts(std::move(filter->predicate), &merged);
      for (auto& p : incoming_preds) {
        FlattenAndConjuncts(std::move(p), &merged);
      }
      DeduplicateSafeConjuncts(&merged);
      return PushDownRecursive(std::move(filter->children[0]),
                               std::move(merged));
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        // Never push predicates below a `LogicalProjection` that evaluates any
        // `VOLATILE` scalar function (e.g. `nextval('s')`): substituting and
        // pushing would either duplicate the volatile call or alter how many
        // rows invoke it.
        if (ProjectionContainsVolatile(proj)) {
          proj.children[0] =
              PushDownRecursive(std::move(proj.children[0]), {});
          return WrapWithFilterIfNonEmpty(std::move(node),
                                           std::move(incoming_preds));
        }

        std::unordered_map<ColumnBinding, const BoundExpr*> proj_map;
        proj_map.reserve(proj.bindings.size());
        for (size_t i = 0;
             i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
          proj_map.emplace(proj.bindings[i], proj.expressions[i].get());
        }

        std::vector<std::unique_ptr<BoundExpr>> pushed;
        pushed.reserve(incoming_preds.size());
        for (auto& p : incoming_preds) {
          auto sub = FoldConstantExpr(
              optimizer_detail::SubstituteColumnBindings(std::move(p),
                                                         proj_map));
          pushed.push_back(std::move(sub));
        }

        proj.children[0] =
            PushDownRecursive(std::move(proj.children[0]), std::move(pushed));
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto sub = std::unique_ptr<LogicalSubquery>(
          static_cast<LogicalSubquery*>(node.release()));
      if (sub->children.empty() || sub->children[0] == nullptr) {
        return WrapWithFilterIfNonEmpty(std::move(sub),
                                         std::move(incoming_preds));
      }

      // Push outer predicates into the subquery ONLY when no blocking operator
      // (`LIMIT`, `DISTINCT`, `AGGREGATE`, `UNION`, `LOCK_ROWS`) lies inside
      // its top SPJ pipeline, and when outer subquery bindings map 1:1 onto
      // the inner root's output bindings.
      const auto& inner_bindings = sub->children[0]->bindings;
      const auto& inner_schema = sub->children[0]->schema;
      if (incoming_preds.empty() ||
          HasSubqueryPushdownBarrier(sub->children[0].get()) ||
          sub->bindings.size() != inner_bindings.size() ||
          inner_schema.size() != inner_bindings.size()) {
        sub->children[0] =
            PushDownRecursive(std::move(sub->children[0]), {});
        return WrapWithFilterIfNonEmpty(std::move(sub),
                                         std::move(incoming_preds));
      }

      // Translate outer references to `sub->bindings[i]` into inner references
      // targeting `inner_bindings[i]` (also lifting any depth-1 outer refs
      // inside correlated subqueries appearing in `incoming_preds`).
      std::vector<std::unique_ptr<BoundExpr>> inner_col_refs;
      inner_col_refs.reserve(inner_bindings.size());
      std::unordered_map<ColumnBinding, const BoundExpr*> sub_map;
      sub_map.reserve(sub->bindings.size());

      for (size_t i = 0; i < sub->bindings.size(); ++i) {
        inner_col_refs.push_back(std::make_unique<BoundColumnRefExpr>(
            inner_bindings[i], inner_schema[i].type, inner_schema[i].name));
        sub_map.emplace(sub->bindings[i], inner_col_refs.back().get());
      }

      std::vector<std::unique_ptr<BoundExpr>> rewritten_preds;
      rewritten_preds.reserve(incoming_preds.size());
      for (auto& p : incoming_preds) {
        rewritten_preds.push_back(
            optimizer_detail::SubstituteColumnBindings(std::move(p), sub_map));
      }

      sub->children[0] = PushDownRecursive(std::move(sub->children[0]),
                                           std::move(rewritten_preds));
      return sub;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = PushDownRecursive(std::move(node->children[0]),
                                              std::move(incoming_preds));
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);

      // Push a conjunct below `LogicalWindow` ONLY when:
      //   1. `partition_by` is non-empty (filtering whole partitions never
      //      alters window results of surviving partitions),
      //   2. the conjunct is non-volatile and contains no subqueries, AND
      //   3. every column referenced by the conjunct is a direct column ref in
      //      `partition_by` (and at least one column is referenced).
      std::unordered_set<ColumnBinding> part_bindings;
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
                        !ExprContainsVolatileScalar(pred.get()) &&
                        !AnyBoundExpr(*pred, [](const BoundExpr& n) {
                          return n.kind == BoundExprKind::SUBQUERY;
                        });
        if (can_push) {
          std::unordered_set<ColumnBinding> refs;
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

      if (!win.children.empty() && win.children[0] != nullptr) {
        win.children[0] = PushDownRecursive(std::move(win.children[0]),
                                            std::move(push_down));
      }
      return WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above));
    }

    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::LOCK_ROWS: {
      // Aggregate, Limit, and LockRows act as unconditional predicate pushdown
      // barriers. In particular, keeping `LogicalAggregate` as a hard barrier
      // guarantees rolled-up NULL rows and `GROUPING(...)` bitmasks from
      // `GROUPING SETS / ROLLUP / CUBE` are never lost to unsafe pushdown; any
      // future cross-Aggregate pushdown must restrict itself strictly to
      // `group_by` slots present in *every* grouping set.
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = PushDownRecursive(std::move(node->children[0]), {});
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));
    }

    case LogicalPlanKind::JOIN: {
      auto join = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      return PushDownIntoJoin(std::move(join), std::move(incoming_preds));
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return WrapWithFilterIfNonEmpty(std::move(node),
                                         std::move(incoming_preds));
      }

      const std::unordered_set<ColumnBinding> left_bindings(
          dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_bindings(
          dj.children[1]->bindings.begin(), dj.children[1]->bindings.end());

      std::vector<std::unique_ptr<BoundExpr>> left_push;
      std::vector<std::unique_ptr<BoundExpr>> stay_above;
      for (auto& p : incoming_preds) {
        if (p == nullptr) {
          continue;
        }
        std::unordered_set<ColumnBinding> refs;
        CollectReferencedBindings(p.get(), &refs);
        const bool uses_mark =
            (dj.join_type == JoinType::MARK && dj.mark_binding.IsValid() &&
             refs.contains(dj.mark_binding));
        const auto [uses_left, uses_right] =
            ClassifySides(p.get(), left_bindings, right_bindings);
        if (uses_left && !uses_right && !uses_mark) {
          left_push.push_back(std::move(p));
        } else {
          stay_above.push_back(std::move(p));
        }
      }

      dj.children[0] =
          PushDownRecursive(std::move(dj.children[0]), std::move(left_push));
      dj.children[1] = PushDownRecursive(std::move(dj.children[1]), {});
      dj.schema = LogicalJoin::JoinOutputSchema(
          dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
          dj.mark_col_name);
      dj.bindings = LogicalJoin::JoinOutputBindings(
          dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
          dj.mark_binding);
      return WrapWithFilterIfNonEmpty(std::move(node), std::move(stay_above));
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node->children.size() >= 2) {
        if (node->children[0] != nullptr) {
          node->children[0] = PushDownRecursive(std::move(node->children[0]), {});
        }
        if (node->children[1] != nullptr) {
          node->children[1] = PushDownRecursive(std::move(node->children[1]),
                                                std::move(incoming_preds));
          return node;
        }
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          ch = PushDownRecursive(std::move(ch), {});
        }
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = PushDownRecursive(std::move(node->children[0]), {});
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  return PushDownRecursive(std::move(plan), {});
}

}  // namespace rocksql
