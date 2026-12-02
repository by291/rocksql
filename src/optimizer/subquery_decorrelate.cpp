// =============================================================================
// optimizer/subquery_decorrelate.cpp — General Subquery & LATERAL Decorrelation
// =============================================================================
//
// Implements Neumann & Kemper (BTW 2015) general subquery and `LATERAL`
// decorrelation (Pass 2 of `kOptimizerPipeline`) in two structured phases:
//
//   Pre-Pass (`PushLocalFiltersIntoDependentJoinLeft`):
//     Pushes pure `left`-only `WHERE` conjuncts into `LogicalDependentJoin`
//     left inputs BEFORE unnesting so `__decorr_outer` materializes only
//     filtered rows and downstream index selection can apply point/range scans.
//
//   Phase A (`ExtractFilterSubqueries` / `ExtractProjectionSubqueries`):
//     Extracts eligible `EXISTS`, `NOT EXISTS`, `IN`, `NOT IN`, `op ANY`,
//     `op ALL`, and `SCALAR` `BoundSubqueryExpr`s from `LogicalFilter` and
//     `LogicalProjection` into `LogicalDependentJoin` (`SEMI`, `ANTI`, `MARK`,
//     `SINGLE`) nodes, enforcing:
//       - Pure local `WHERE` conjuncts evaluated FIRST below hoisted joins.
//       - Left-to-right sequential wrapping of non-direct subquery conjuncts so
//         earlier predicates filter rows before subsequent `SINGLE` joins run.
//       - Fault-safety & short-circuit guards (`IsHoistSafe`) preventing
//         spurious runtime errors or `21000` cardinality errors in conditional
//         branches (`CASE`, `COALESCE`, `OR`) or eager Build pipelines.
//       - Output schema/binding invariance: `LogicalFilter` always restores its
//         original `(schema, bindings)` when temporary `MARK` / `SINGLE` columns
//         are introduced, keeping single-table DML (`UPDATE`/`DELETE`) intact.
//
//   Phase B (`UnnestDependentJoin`):
//     Eliminates every unnestable `LogicalDependentJoin(T1, T2)` bottom-up:
//       - Case 0 (`corr.empty()`): Decrements `outer_depth >= 2` by 1 and
//         converts directly to `LogicalJoin` (`SINGLE -> LEFT` when proven
//         <= 1 row).
//       - Case 1 (Fast Path, zero Domain CTE): When depth-1 correlations reside
//         solely in `LogicalFilter` conjuncts (optionally beneath
//         `LogicalSubquery -> LogicalProjection`), pulls them directly into a
//         single `LogicalJoin` while preserving NULL-padding semantics on
//         `LEFT`/`SINGLE` joins.
//       - Case 2 (General Domain Unnesting): Materializes `T1` once into a
//         spillable `LogicalCteAnchor`, derives `D = DISTINCT(corr_cols)`,
//         pushes `D` through `Filter`, `Projection`, `Subquery`, `Aggregate`
//         (using `D LEFT JOIN inner(+__present)` + `FILTER (__present IS NOT
//         NULL)` for ungrouped aggregates — Count-Bug & fault free!),
//         `Distinct`, `Window`, `Join` (non-`FULL`), `Union`, `SetOp`,
//         constant `Limit` (`ROW_NUMBER()` with optional `StripProjection ->
//         Sort` unwrapping), and nested `CteAnchor`/`CteScan`, then joins back
//         with `IS NOT DISTINCT FROM` and strips `d_bindings` via
//         binding-preserving `LogicalProjection`.
//       - Un-unnestable `LATERAL` `LogicalDependentJoin`s (e.g. `LATERAL` TVFs
//         or dynamic `LIMIT $1`/`OFFSET`) remain as `LogicalDependentJoin` and
//         lower to streaming `PhysicalDependentJoinNode`.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "function/scalar_function.hpp"
#include "planner/planner.hpp"

namespace rocksql {
namespace {

// =============================================================================
// 1. Depth-Aware Outer-Reference Inspection & Rewriting
// =============================================================================

struct ColumnRefTemplate {
  ColumnBinding binding;
  LogicalType type;
  std::string name;
};

using OuterBindingMap = std::unordered_map<ColumnBinding, ColumnRefTemplate>;

// Negates a SQL comparison operator for De Morgan's law on `ALL`:
//   `x op ALL (S)`  <=>  `NOT (x neg_op ANY (S))`
// Exact across SQL 3-valued logic (including empty `S`, NULL `x`, NULL rhs).
[[nodiscard]] BinaryOp NegateComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return BinaryOp::NEQ;
    case BinaryOp::NEQ:
      return BinaryOp::EQ;
    case BinaryOp::LT:
      return BinaryOp::GTE;
    case BinaryOp::LTE:
      return BinaryOp::GT;
    case BinaryOp::GT:
      return BinaryOp::LTE;
    case BinaryOp::GTE:
      return BinaryOp::LT;
    default:
      return op;
  }
}

[[nodiscard]] bool ContainsSubqueryExpr(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::SUBQUERY;
         });
}

// Visits every `BoundOuterColRefExpr` inside `expr` (including inside nested
// `BoundSubqueryExpr::subquery` trees, incrementing depth across subquery and
// `LATERAL` boundaries) and invokes `fn(oref, relative_depth)` where
// `relative_depth == oref.outer_depth - depth_offset`.
template <typename Fn>
void VisitOuterRefsInExpr(const BoundExpr* expr, uint32_t depth_offset,
                          Fn&& fn) {
  if (expr == nullptr) {
    return;
  }

  VisitBoundExpr(*expr, [&](const BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
      if (oref.outer_depth > depth_offset) {
        fn(oref, oref.outer_depth - depth_offset);
      }
      return VisitControl::CONTINUE;
    }

    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        VisitBoundSelectAtDepth(
            *sub.subquery, depth_offset + 1,
            [&](const BoundExpr& inner_e, uint32_t cur_offset) {
              VisitBoundExpr(
                  inner_e, [&](const BoundExpr& inner_node) -> VisitControl {
                    if (inner_node.kind == BoundExprKind::OUTER_COLUMN_REF) {
                      const auto& oref =
                          static_cast<const BoundOuterColRefExpr&>(inner_node);
                      if (oref.outer_depth > cur_offset) {
                        fn(oref, oref.outer_depth - cur_offset);
                      }
                      return VisitControl::CONTINUE;
                    }
                    if (inner_node.kind == BoundExprKind::SUBQUERY) {
                      // `VisitBoundSelectAtDepth` already recurses into nested
                      // `BoundSubqueryExpr::subquery` with `cur_offset + 1`; do
                      // not double-visit `subquery` here, only `test_expr`.
                      const auto& nested =
                          static_cast<const BoundSubqueryExpr&>(inner_node);
                      if (nested.test_expr != nullptr) {
                        VisitOuterRefsInExpr(nested.test_expr.get(), cur_offset,
                                             fn);
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    return VisitControl::CONTINUE;
                  });
            });
      }
      // Still visit `sub.test_expr` at `depth_offset`.
      if (sub.test_expr != nullptr) {
        VisitOuterRefsInExpr(sub.test_expr.get(), depth_offset, fn);
      }
      return VisitControl::SKIP_CHILDREN;
    }

    return VisitControl::CONTINUE;
  });
}

[[nodiscard]] bool ExprHasOuterRefAtDepth(const BoundExpr* expr,
                                          uint32_t target_depth) noexcept {
  if (expr == nullptr) {
    return false;
  }
  bool found = false;
  VisitOuterRefsInExpr(
      expr, /*depth_offset=*/0,
      [&](const BoundOuterColRefExpr&, uint32_t rel_depth) {
        if (rel_depth == target_depth) {
          found = true;
        }
      });
  return found;
}

[[nodiscard]] bool ExprHasOuterRefAtMinDepth(const BoundExpr* expr,
                                             uint32_t min_depth) noexcept {
  if (expr == nullptr) {
    return false;
  }
  bool found = false;
  VisitOuterRefsInExpr(
      expr, /*depth_offset=*/0,
      [&](const BoundOuterColRefExpr&, uint32_t rel_depth) {
        if (rel_depth >= min_depth) {
          found = true;
        }
      });
  return found;
}

// Visits every `BoundExpr` directly attached to `node` (not its children).
template <typename Fn>
void VisitNodeDirectExprs(const LogicalPlanNode& node, Fn&& fn) {
  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::INSERT:
      return;

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& idx = static_cast<const LogicalIndexScan&>(node);
      for (const IndexScanRange& r : idx.spec.ranges) {
        for (const auto& e : r.eq_prefix_exprs) {
          fn(e.get());
        }
        if (r.range_low.has_value()) {
          fn(r.range_low->expr.get());
        }
        if (r.range_high.has_value()) {
          fn(r.range_high->expr.get());
        }
      }
      return;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(node);
      for (const auto& arg : tf.args) {
        fn(arg.get());
      }
      return;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(node);
      for (const auto& row : vals.rows) {
        for (const auto& cell : row) {
          fn(cell.get());
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER:
      fn(static_cast<const LogicalFilter&>(node).predicate.get());
      return;

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      for (const auto& e : proj.expressions) {
        fn(e.get());
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(node);
      fn(j.condition.get());
      fn(j.mark_test_expr.get());
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      fn(dj.condition.get());
      fn(dj.mark_test_expr.get());
      return;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      fn(inlj.inner_residual_filter.get());
      fn(inlj.residual_condition.get());
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      for (const auto& gb : agg.group_by) {
        fn(gb.get());
      }
      for (const auto& a : agg.aggregates) {
        fn(a.get());
      }
      return;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      for (const auto& pb : win.partition_by) {
        fn(pb.get());
      }
      for (const BoundOrderByItem& ob : win.order_by) {
        fn(ob.expr.get());
      }
      for (const auto& w : win.windows) {
        fn(w.get());
      }
      return;
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(node);
      for (const BoundOrderByItem& ob : sort.order_by) {
        fn(ob.expr.get());
      }
      return;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      fn(lim.limit.get());
      fn(lim.offset.get());
      return;
    }

    case LogicalPlanKind::LOCK_ROWS:
      fn(static_cast<const LogicalLockRows&>(node).epq_filter_predicate.get());
      return;

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(node);
      for (const BoundUpdateAssignment& a : upd.assignments) {
        fn(a.value.get());
      }
      fn(upd.where_predicate.get());
      return;
    }

    case LogicalPlanKind::DELETE:
      fn(static_cast<const LogicalDelete&>(node).where_predicate.get());
      return;
  }
}

// Mutable version visiting every `std::unique_ptr<BoundExpr>&` slot directly
// attached to `node` (not its children).
template <typename Fn>
void VisitNodeDirectExprsMut(LogicalPlanNode& node, Fn&& fn) {
  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::INSERT:
      return;

    case LogicalPlanKind::INDEX_SCAN: {
      auto& idx = static_cast<LogicalIndexScan&>(node);
      for (IndexScanRange& r : idx.spec.ranges) {
        for (auto& e : r.eq_prefix_exprs) {
          fn(e);
        }
        if (r.range_low.has_value()) {
          fn(r.range_low->expr);
        }
        if (r.range_high.has_value()) {
          fn(r.range_high->expr);
        }
      }
      return;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      auto& tf = static_cast<LogicalTableFunc&>(node);
      for (auto& arg : tf.args) {
        fn(arg);
      }
      return;
    }

    case LogicalPlanKind::VALUES: {
      auto& vals = static_cast<LogicalValues&>(node);
      for (auto& row : vals.rows) {
        for (auto& cell : row) {
          fn(cell);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER:
      fn(static_cast<LogicalFilter&>(node).predicate);
      return;

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(node);
      for (auto& e : proj.expressions) {
        fn(e);
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      auto& j = static_cast<LogicalJoin&>(node);
      fn(j.condition);
      fn(j.mark_test_expr);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(node);
      fn(dj.condition);
      fn(dj.mark_test_expr);
      return;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      auto& inlj = static_cast<LogicalIndexNestedLoopJoin&>(node);
      fn(inlj.inner_residual_filter);
      fn(inlj.residual_condition);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(node);
      for (auto& gb : agg.group_by) {
        fn(gb);
      }
      for (auto& a : agg.aggregates) {
        if (a == nullptr) {
          continue;
        }
        for (auto& arg : a->args) {
          fn(arg);
        }
        fn(a->filter_expr);
      }
      return;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(node);
      for (auto& pb : win.partition_by) {
        fn(pb);
      }
      for (BoundOrderByItem& ob : win.order_by) {
        fn(ob.expr);
      }
      for (auto& w : win.windows) {
        if (w == nullptr) {
          continue;
        }
        for (auto& arg : w->args) {
          fn(arg);
        }
        fn(w->filter_expr);
        for (auto& pb : w->partition_by) {
          fn(pb);
        }
        for (BoundOrderByItem& ob : w->order_by) {
          fn(ob.expr);
        }
        fn(w->frame.start.offset);
        fn(w->frame.end.offset);
      }
      return;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(node);
      for (BoundOrderByItem& ob : sort.order_by) {
        fn(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::LIMIT: {
      auto& lim = static_cast<LogicalLimit&>(node);
      fn(lim.limit);
      fn(lim.offset);
      return;
    }

    case LogicalPlanKind::LOCK_ROWS:
      fn(static_cast<LogicalLockRows&>(node).epq_filter_predicate);
      return;

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(node);
      for (BoundUpdateAssignment& a : upd.assignments) {
        fn(a.value);
      }
      fn(upd.where_predicate);
      return;
    }

    case LogicalPlanKind::DELETE:
      fn(static_cast<LogicalDelete&>(node).where_predicate);
      return;
  }
}

void CollectOrderedOuterBindingsAtDepthImpl(
    const LogicalPlanNode* node, uint32_t target_depth,
    std::unordered_set<ColumnBinding>* seen,
    std::vector<ColumnBinding>* ordered) {
  if (node == nullptr) {
    return;
  }

  VisitNodeDirectExprs(*node, [&](const BoundExpr* expr) {
    VisitOuterRefsInExpr(
        expr, /*depth_offset=*/0,
        [&](const BoundOuterColRefExpr& oref, uint32_t rel_depth) {
          if (rel_depth == target_depth && seen->insert(oref.binding).second) {
            ordered->push_back(oref.binding);
          }
        });
  });

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_depth =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (target_depth + 1)
            : target_depth;
    CollectOrderedOuterBindingsAtDepthImpl(node->children[ci].get(),
                                           child_depth, seen, ordered);
  }
}

[[nodiscard]] std::vector<ColumnBinding> CollectOrderedOuterBindingsAtDepth(
    const LogicalPlanNode* node, uint32_t target_depth) {
  std::unordered_set<ColumnBinding> seen;
  std::vector<ColumnBinding> ordered;
  CollectOrderedOuterBindingsAtDepthImpl(node, target_depth, &seen, &ordered);
  return ordered;
}

[[nodiscard]] bool PlanHasOuterRefAtDepth(const LogicalPlanNode* node,
                                          uint32_t target_depth) {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  VisitNodeDirectExprs(*node, [&](const BoundExpr* expr) {
    if (!found && ExprHasOuterRefAtDepth(expr, target_depth)) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_depth =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (target_depth + 1)
            : target_depth;
    if (PlanHasOuterRefAtDepth(node->children[ci].get(), child_depth)) {
      return true;
    }
  }
  return false;
}

// Rewrites `BoundOuterColRefExpr`s inside `expr` relative to `target_depth`:
//   - If `oref.outer_depth == target_depth`:
//       - When `target_depth == 1` and `corr_map != nullptr`: replaces with a
//         local `BoundColumnRefExpr(mapped)` (binding to `T1` or `D`).
//       - When `target_depth > 1` (inside a nested `BoundSubqueryExpr`) and
//         `corr_map != nullptr`: rewrites to `BoundOuterColRefExpr(target_depth
//         - 1, mapped)` because `D` now resides one scope closer (local to
//         `T2`).
//   - If `decrement_deeper && oref.outer_depth > target_depth`:
//       decrements `oref.outer_depth` by 1 (the dependent-join scope frame is
//       removed).
// Always calls `RefreshSubqueryOuterRefs` on every traversed
// `BoundSubqueryExpr`.
void RewriteOuterRefsInExprImpl(std::unique_ptr<BoundExpr>& expr,
                                uint32_t target_depth,
                                const OuterBindingMap* corr_map,
                                bool decrement_deeper) {
  if (expr == nullptr) {
    return;
  }

  TransformBoundExpr(expr, [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot == nullptr) {
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
      auto& oref = static_cast<BoundOuterColRefExpr&>(*slot);
      if (oref.outer_depth == target_depth && corr_map != nullptr) {
        const auto it = corr_map->find(oref.binding);
        if (it != corr_map->end()) {
          if (target_depth == 1) {
            slot = std::make_unique<BoundColumnRefExpr>(
                it->second.binding, it->second.type, it->second.name);
          } else {
            oref.outer_depth = target_depth - 1;
            oref.binding = it->second.binding;
            oref.return_type = it->second.type;
            oref.col_name = it->second.name;
          }
        }
      } else if (decrement_deeper && oref.outer_depth > target_depth) {
        oref.outer_depth -= 1;
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
      if (sub.test_expr != nullptr) {
        RewriteOuterRefsInExprImpl(sub.test_expr, target_depth, corr_map,
                                   decrement_deeper);
      }
      if (sub.subquery != nullptr) {
        VisitBoundSelectAtDepthMut(
            *sub.subquery, target_depth + 1,
            [&](std::unique_ptr<BoundExpr>& inner_e, uint32_t cur_depth) {
              if (inner_e == nullptr) {
                return;
              }
              TransformBoundExpr(
                  inner_e, [&](std::unique_ptr<BoundExpr>& inner_slot) {
                    if (inner_slot == nullptr) {
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
                      auto& oref =
                          static_cast<BoundOuterColRefExpr&>(*inner_slot);
                      if (oref.outer_depth == cur_depth &&
                          corr_map != nullptr) {
                        const auto it = corr_map->find(oref.binding);
                        if (it != corr_map->end()) {
                          oref.outer_depth = cur_depth - 1;
                          oref.binding = it->second.binding;
                          oref.return_type = it->second.type;
                          oref.col_name = it->second.name;
                        }
                      } else if (decrement_deeper &&
                                 oref.outer_depth > cur_depth) {
                        oref.outer_depth -= 1;
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::SUBQUERY) {
                      // `VisitBoundSelectAtDepthMut` recurses into `subquery`
                      // separately; only rewrite `test_expr` at `cur_depth`.
                      auto& nested =
                          static_cast<BoundSubqueryExpr&>(*inner_slot);
                      if (nested.test_expr != nullptr) {
                        RewriteOuterRefsInExprImpl(nested.test_expr, cur_depth,
                                                   corr_map, decrement_deeper);
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    return VisitControl::CONTINUE;
                  });
            });
        // Refresh `outer_col_bindings` / `is_correlated` for all nested
        // subqueries bottom-up, then for `sub` itself.
        VisitBoundSelectAtDepthMut(
            *sub.subquery, 1,
            [](std::unique_ptr<BoundExpr>& inner_e, uint32_t) {
              if (inner_e == nullptr) {
                return;
              }
              TransformBoundExpr(inner_e, [](std::unique_ptr<BoundExpr>& s) {
                if (s != nullptr && s->kind == BoundExprKind::SUBQUERY) {
                  RefreshSubqueryOuterRefs(
                      static_cast<BoundSubqueryExpr*>(s.get()));
                }
                return VisitControl::CONTINUE;
              });
            });
        RefreshSubqueryOuterRefs(&sub);
      }
      return VisitControl::SKIP_CHILDREN;
    }

    return VisitControl::CONTINUE;
  });
}

void RewriteOuterRefsInExpr(std::unique_ptr<BoundExpr>& expr,
                            const OuterBindingMap& corr_map,
                            bool decrement_deeper = true) {
  RewriteOuterRefsInExprImpl(expr, /*target_depth=*/1, &corr_map,
                             decrement_deeper);
}

// Decrements every `BoundOuterColRefExpr` with `outer_depth >= min_depth` by 1
// across `node` and its descendants (depth-aware across nested
// `LogicalDependentJoin` and `BoundSubqueryExpr`).
void DecrementOuterDepthsInPlan(LogicalPlanNode* node, uint32_t min_depth) {
  if (node == nullptr) {
    return;
  }

  VisitNodeDirectExprsMut(*node, [&](std::unique_ptr<BoundExpr>& expr) {
    // Decrementing `outer_depth >= min_depth` is equivalent to
    // `decrement_deeper = true` with `target_depth = min_depth - 1` and
    // `corr_map = nullptr`.
    RewriteOuterRefsInExprImpl(expr, /*target_depth=*/min_depth - 1,
                               /*corr_map=*/nullptr,
                               /*decrement_deeper=*/true);
  });

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_min =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (min_depth + 1)
            : min_depth;
    DecrementOuterDepthsInPlan(node->children[ci].get(), child_min);
  }
}

void RewriteLocalColumnRefs(
    std::unique_ptr<BoundExpr>& expr,
    const std::unordered_map<ColumnBinding, ColumnRefTemplate>& local_map) {
  if (expr == nullptr || local_map.empty()) {
    return;
  }

  TransformBoundExpr(expr, [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot == nullptr) {
      return VisitControl::SKIP_CHILDREN;
    }
    if (slot->kind == BoundExprKind::COLUMN_REF) {
      const auto& col = static_cast<const BoundColumnRefExpr&>(*slot);
      const auto it = local_map.find(col.binding);
      if (it != local_map.end()) {
        slot = std::make_unique<BoundColumnRefExpr>(
            it->second.binding, it->second.type, it->second.name);
      }
      return VisitControl::SKIP_CHILDREN;
    }
    if (slot->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
      if (sub.test_expr != nullptr) {
        RewriteLocalColumnRefs(sub.test_expr, local_map);
      }
      if (sub.subquery != nullptr) {
        // Depth-1 outer refs inside a nested subquery point to this scope's
        // local columns; remap their binding (including inside nested
        // `BoundSubqueryExpr::test_expr`) if replaced.
        std::function<void(std::unique_ptr<BoundExpr>&, uint32_t)>
            remap_outer_at_depth = [&](std::unique_ptr<BoundExpr>& target,
                                       uint32_t cur_depth) {
              if (target == nullptr) {
                return;
              }
              TransformBoundExpr(
                  target, [&](std::unique_ptr<BoundExpr>& inner_slot) {
                    if (inner_slot == nullptr) {
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
                      auto& oref =
                          static_cast<BoundOuterColRefExpr&>(*inner_slot);
                      if (oref.outer_depth == cur_depth) {
                        const auto it = local_map.find(oref.binding);
                        if (it != local_map.end()) {
                          oref.binding = it->second.binding;
                          oref.return_type = it->second.type;
                          oref.col_name = it->second.name;
                        }
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::SUBQUERY) {
                      auto& nested =
                          static_cast<BoundSubqueryExpr&>(*inner_slot);
                      if (nested.test_expr != nullptr) {
                        remap_outer_at_depth(nested.test_expr, cur_depth);
                      }
                      RefreshSubqueryOuterRefs(&nested);
                      return VisitControl::SKIP_CHILDREN;
                    }
                    return VisitControl::CONTINUE;
                  });
            };

        VisitBoundSelectAtDepthMut(
            *sub.subquery, 1,
            [&](std::unique_ptr<BoundExpr>& inner_e, uint32_t cur_depth) {
              remap_outer_at_depth(inner_e, cur_depth);
            });
        RefreshSubqueryOuterRefs(&sub);
      }
      return VisitControl::SKIP_CHILDREN;
    }
    return VisitControl::CONTINUE;
  });
}

// =============================================================================
// 2. Fault Safety & Cardinality Proofs (`IsHoistSafe`, `AtMostOneRow`)
// =============================================================================

[[nodiscard]] std::optional<int64_t> ExtractConstantNonNegativeLimit(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }
  const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return std::nullopt;
  }
  if (v.Type().id == TypeId::INT8) {
    const int64_t k = v.GetInt8();
    return (k >= 0) ? std::optional<int64_t>(k) : std::nullopt;
  }
  if (v.Type().id == TypeId::INT4) {
    const int64_t k = v.GetInt4();
    return (k >= 0) ? std::optional<int64_t>(k) : std::nullopt;
  }
  return std::nullopt;
}

[[nodiscard]] bool TableRefHasTableFunc(const BoundTableRef* ref) noexcept {
  if (ref == nullptr) {
    return false;
  }
  switch (ref->kind) {
    case BoundTableRefKind::TABLE_FUNC:
      return true;
    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(*ref);
      return sub.subquery != nullptr &&
             TableRefHasTableFunc(sub.subquery->from_ref.get());
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return TableRefHasTableFunc(j.left.get()) ||
             TableRefHasTableFunc(j.right.get());
    }
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return false;
  }
  return false;
}

// Conservative runtime-fault detector for conditional-branch hoisting.
// Returns `true` if evaluating `sel` could raise a runtime error (division by
// zero, overflow, bad cast, volatile/table function error, invalid negative
// LIMIT/OFFSET, window frame error, or nested subquery error).
[[nodiscard]] bool SubqueryMayRaiseRuntimeError(const BoundSelect& sel) {
  if (sel.set_left != nullptr && SubqueryMayRaiseRuntimeError(*sel.set_left)) {
    return true;
  }
  if (sel.set_right != nullptr &&
      SubqueryMayRaiseRuntimeError(*sel.set_right)) {
    return true;
  }
  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->is_recursive) {
      return true;
    }
    if (cte->query != nullptr && SubqueryMayRaiseRuntimeError(*cte->query)) {
      return true;
    }
  }
  if (TableRefHasTableFunc(sel.from_ref.get())) {
    return true;
  }
  if (!sel.windows.empty()) {
    return true;
  }
  if (sel.limit != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.limit.get()).has_value()) {
    return true;
  }
  if (sel.offset != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.offset.get()).has_value()) {
    return true;
  }

  bool may_raise = false;
  VisitBoundSelectExprs(sel, [&](const BoundExpr& expr) -> bool {
    if (optimizer_detail::MayRaiseRuntimeError(&expr)) {
      may_raise = true;
      return false;
    }
    return true;
  });
  return may_raise;
}

// Returns `true` iff `sel` is statically guaranteed to produce at most 1 row
// per outer correlation tuple (preventing SQLSTATE `21000` in conditional
// scalar subquery positions).
[[nodiscard]] bool IsGuaranteedAtMostOneRow(const BoundSelect& sel) noexcept {
  if (sel.set_op != ast::SetOpKind::NONE) {
    const auto lim = ExtractConstantNonNegativeLimit(sel.limit.get());
    return lim.has_value() && *lim <= 1;
  }
  if (const auto lim = ExtractConstantNonNegativeLimit(sel.limit.get());
      lim.has_value() && *lim <= 1) {
    return true;
  }
  if (sel.group_by.empty() && sel.grouping_sets.empty() &&
      !sel.aggregates.empty()) {
    return true;
  }
  if (sel.from_ref == nullptr && sel.values_rows.size() <= 1) {
    return true;
  }
  return false;
}

// Plan-level counterpart used to safely downgrade `JoinType::SINGLE` to
// `JoinType::LEFT` when `T2` produces at most 1 row per outer tuple.
[[nodiscard]] bool IsGuaranteedAtMostOneRowPlan(
    const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  switch (node->kind) {
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      return agg.group_by.empty() && agg.grouping_sets.empty();
    }
    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(*node);
      if (const auto k = ExtractConstantNonNegativeLimit(lim.limit.get());
          k.has_value() && *k <= 1) {
        return true;
      }
      return !lim.children.empty() &&
             IsGuaranteedAtMostOneRowPlan(lim.children[0].get());
    }
    case LogicalPlanKind::VALUES:
      return static_cast<const LogicalValues&>(*node).rows.size() <= 1;
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
      return !node->children.empty() &&
             IsGuaranteedAtMostOneRowPlan(node->children[0].get());
    case LogicalPlanKind::CTE_ANCHOR:
      return node->children.size() >= 2 &&
             IsGuaranteedAtMostOneRowPlan(node->children[1].get());
    default:
      return false;
  }
}

[[nodiscard]] bool IsUnsafeToSubstituteExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY ||
        node.kind == BoundExprKind::AGGREGATE ||
        node.kind == BoundExprKind::WINDOW ||
        node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      return true;
    }
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func == nullptr ||
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return false;
  });
}

// =============================================================================
// 3. Binding-Preserving Plan Construction Helpers
// =============================================================================

[[nodiscard]] std::unique_ptr<BoundExpr> BuildNotDistinctJoinCondition(
    const std::vector<ColumnBinding>& lhs_bindings,
    const std::vector<ColumnSchema>& lhs_schema,
    const std::vector<ColumnBinding>& rhs_bindings,
    const std::vector<ColumnSchema>& rhs_schema) {
  std::vector<std::unique_ptr<BoundExpr>> eqs;
  eqs.reserve(lhs_bindings.size());
  for (size_t i = 0; i < lhs_bindings.size(); ++i) {
    auto lhs_ref = std::make_unique<BoundColumnRefExpr>(
        lhs_bindings[i], lhs_schema[i].type, lhs_schema[i].name);
    auto rhs_ref = std::make_unique<BoundColumnRefExpr>(
        rhs_bindings[i], rhs_schema[i].type, rhs_schema[i].name);
    eqs.push_back(std::make_unique<BoundBinaryExpr>(
        BinaryOp::IS_NOT_DISTINCT_FROM, LogicalType{TypeId::BOOLEAN},
        std::move(lhs_ref), std::move(rhs_ref)));
  }
  return CombineAndConjuncts(std::move(eqs));
}

[[nodiscard]] std::unique_ptr<BoundExpr> CombineTwoPredicates(
    std::unique_ptr<BoundExpr> a, std::unique_ptr<BoundExpr> b) {
  if (a == nullptr) {
    return b;
  }
  if (b == nullptr) {
    return a;
  }
  std::vector<std::unique_ptr<BoundExpr>> parts;
  parts.push_back(std::move(a));
  parts.push_back(std::move(b));
  return CombineAndConjuncts(std::move(parts));
}

// Wraps `child` in a `LogicalProjection` projecting the exact requested
// `(out_schema, out_bindings)` directly from `child` (preserving bindings via
// `explicit_bindings`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> MakeSelectBindingsProjection(
    std::unique_ptr<LogicalPlanNode> child,
    const std::vector<ColumnSchema>& out_schema,
    const std::vector<ColumnBinding>& out_bindings) {
  std::vector<std::unique_ptr<BoundExpr>> exprs;
  exprs.reserve(out_bindings.size());
  for (size_t i = 0; i < out_bindings.size(); ++i) {
    exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        out_bindings[i], out_schema[i].type, out_schema[i].name));
  }
  return std::make_unique<LogicalProjection>(
      std::move(exprs), out_schema, std::move(child), AllocateTableIndex(),
      out_bindings);
}

// =============================================================================
// 4. Phase B: Dependent Join Unnesting (Case 0, Case 1 Fast Path, Case 2 N-K)
// =============================================================================

struct DomainPlan {
  std::unique_ptr<LogicalPlanNode> plan;
  std::vector<ColumnSchema> schema;
  std::vector<ColumnBinding> bindings;
};

using DomainFactory = std::function<DomainPlan()>;

struct CteDomainInfo {
  std::vector<ColumnSchema> d_schema;
};

using CteDomainMap = std::unordered_map<uint64_t, CteDomainInfo>;

struct PushedPlan {
  std::unique_ptr<LogicalPlanNode> plan;
  std::vector<ColumnBinding> d_bindings;
  std::vector<ColumnSchema> d_schema;
};

[[nodiscard]] bool SubtreeUsesCteDomain(const LogicalPlanNode* node,
                                        const CteDomainMap& cte_domains) {
  if (node == nullptr || cte_domains.empty()) {
    return false;
  }
  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    return cte_domains.contains(
        static_cast<const LogicalCteScan&>(*node).cte_id);
  }
  for (const auto& child : node->children) {
    if (SubtreeUsesCteDomain(child.get(), cte_domains)) {
      return true;
    }
  }
  return false;
}

// Checks whether `node` can be unnested by `PushDependentJoin` (Case 2).
// Uncorrelated subtrees are always pushable (via `CROSS JOIN D`).
[[nodiscard]] bool CanPushDependentJoin(
    const LogicalPlanNode* node,
    const std::unordered_set<uint64_t>& widened_ctes) {
  if (node == nullptr) {
    return false;
  }

  const bool has_d1 = PlanHasOuterRefAtDepth(node, /*target_depth=*/1);
  if (!has_d1) {
    // Check if any CTE_SCAN inside references a widened CTE from an enclosing
    // correlated CTE_ANCHOR inside `T2`.
    bool uses_widened = false;
    std::function<void(const LogicalPlanNode*)> check_cte =
        [&](const LogicalPlanNode* n) {
          if (n == nullptr || uses_widened) {
            return;
          }
          if (n->kind == LogicalPlanKind::CTE_SCAN &&
              widened_ctes.contains(
                  static_cast<const LogicalCteScan&>(*n).cte_id)) {
            uses_widened = true;
            return;
          }
          for (const auto& c : n->children) {
            check_cte(c.get());
          }
        };
    if (!widened_ctes.empty()) {
      check_cte(node);
    }
    if (!uses_widened) {
      return true;
    }
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::WINDOW:
      return !node->children.empty() &&
             CanPushDependentJoin(node->children[0].get(), widened_ctes);

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      if (!agg.grouping_sets.empty()) {
        return false;
      }
      return !agg.children.empty() &&
             CanPushDependentJoin(agg.children[0].get(), widened_ctes);
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (j.join_type == JoinType::FULL) {
        return false;
      }
      return j.children.size() == 2 &&
             CanPushDependentJoin(j.children[0].get(), widened_ctes) &&
             CanPushDependentJoin(j.children[1].get(), widened_ctes);
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
      return node->children.size() == 2 &&
             CanPushDependentJoin(node->children[0].get(), widened_ctes) &&
             CanPushDependentJoin(node->children[1].get(), widened_ctes);

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(*node);
      if (lim.offset != nullptr) {
        return false;
      }
      if (lim.limit != nullptr &&
          !ExtractConstantNonNegativeLimit(lim.limit.get()).has_value()) {
        return false;
      }
      return !lim.children.empty() &&
             CanPushDependentJoin(lim.children[0].get(), widened_ctes);
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const LogicalCteAnchor&>(*node);
      if (anc.is_recursive || anc.children.size() < 2) {
        return false;
      }
      const bool prod_corr =
          PlanHasOuterRefAtDepth(anc.children[0].get(), 1) ||
          (!widened_ctes.empty() &&
           [&]() {
             bool u = false;
             std::function<void(const LogicalPlanNode*)> f =
                 [&](const LogicalPlanNode* n) {
                   if (n == nullptr || u) return;
                   if (n->kind == LogicalPlanKind::CTE_SCAN &&
                       widened_ctes.contains(
                           static_cast<const LogicalCteScan&>(*n).cte_id)) {
                     u = true;
                     return;
                   }
                   for (const auto& c : n->children) f(c.get());
                 };
             f(anc.children[0].get());
             return u;
           }());
      if (!CanPushDependentJoin(anc.children[0].get(), widened_ctes)) {
        return false;
      }
      if (prod_corr) {
        std::unordered_set<uint64_t> next_widened = widened_ctes;
        next_widened.insert(anc.cte_id);
        return CanPushDependentJoin(anc.children[1].get(), next_widened);
      }
      return CanPushDependentJoin(anc.children[1].get(), widened_ctes);
    }

    case LogicalPlanKind::CTE_SCAN: {
      const auto& scan = static_cast<const LogicalCteScan&>(*node);
      return widened_ctes.contains(scan.cte_id);
    }

    // Correlated leaves or non-unnestable operators fall back to
    // `PhysicalDependentJoinNode` (for `LATERAL`) or `SubqueryExecutor`.
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return false;
  }
  return false;
}

[[nodiscard]] OuterBindingMap BuildCorrMap(
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnBinding>& d_bindings,
    const std::vector<ColumnSchema>& d_schema) {
  OuterBindingMap m;
  m.reserve(corr.size());
  for (size_t i = 0; i < corr.size(); ++i) {
    m.emplace(corr[i],
              ColumnRefTemplate{d_bindings[i], d_schema[i].type,
                                d_schema[i].name});
  }
  return m;
}

// Neumann-Kemper recursive `PushDependentJoin(D, node)`:
// Returns `PushedPlan{plan, d_bindings, d_schema}` where `plan->bindings`
// ALWAYS begins with `d_bindings` (indices `0 .. corr.size()-1`) followed by
// the exact original `node->bindings` (preserving all original bindings via
// `explicit_bindings`).
PushedPlan PushDependentJoin(std::unique_ptr<LogicalPlanNode> node,
                             const DomainFactory& make_domain,
                             const std::vector<ColumnBinding>& corr,
                             const std::vector<ColumnSchema>& corr_schema,
                             const CteDomainMap& cte_domains) {
  // Handle widened `LogicalCteScan` before the uncorrelated base check.
  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    auto scan = std::unique_ptr<LogicalCteScan>(
        static_cast<LogicalCteScan*>(node.release()));
    const auto it = cte_domains.find(scan->cte_id);
    if (it != cte_domains.end()) {
      const auto& d_schema = it->second.d_schema;
      const uint64_t d_tbl = AllocateTableIndex();
      std::vector<ColumnBinding> fresh_d =
          LogicalPlanNode::MakeSequentialBindings(d_tbl, d_schema.size());

      std::vector<ColumnSchema> new_schema = d_schema;
      new_schema.insert(new_schema.end(), scan->schema.begin(),
                        scan->schema.end());

      std::vector<ColumnBinding> new_bindings = fresh_d;
      new_bindings.insert(new_bindings.end(), scan->bindings.begin(),
                          scan->bindings.end());

      auto widened = std::make_unique<LogicalCteScan>(
          scan->cte_id, std::move(scan->cte_name), std::move(scan->alias),
          std::move(new_schema), scan->table_index, std::move(new_bindings));
      return PushedPlan{std::move(widened), std::move(fresh_d), d_schema};
    }
    // Unwidened CTE scan falls through to uncorrelated base case below.
    node = std::move(scan);
  }

  // Base case: completely uncorrelated subtree with no widened CTE scans.
  if (!PlanHasOuterRefAtDepth(node.get(), /*target_depth=*/1) &&
      !SubtreeUsesCteDomain(node.get(), cte_domains)) {
    DecrementOuterDepthsInPlan(node.get(), /*min_depth=*/2);
    DomainPlan d = make_domain();
    auto crossed = std::make_unique<LogicalJoin>(
        JoinType::CROSS, nullptr, std::move(d.plan), std::move(node));
    return PushedPlan{std::move(crossed), std::move(d.bindings),
                      std::move(d.schema)};
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      auto filter = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      PushedPlan child = PushDependentJoin(std::move(filter->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);
      RewriteOuterRefsInExpr(filter->predicate, cmap,
                             /*decrement_deeper=*/true);
      auto out = std::make_unique<LogicalFilter>(std::move(filter->predicate),
                                                 std::move(child.plan));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::PROJECTION: {
      auto proj = std::unique_ptr<LogicalProjection>(
          static_cast<LogicalProjection*>(node.release()));
      PushedPlan child = PushDependentJoin(std::move(proj->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);

      std::vector<std::unique_ptr<BoundExpr>> new_exprs;
      std::vector<ColumnSchema> new_schema;
      std::vector<ColumnBinding> new_bindings;
      const size_t total = child.d_bindings.size() + proj->expressions.size();
      new_exprs.reserve(total);
      new_schema.reserve(total);
      new_bindings.reserve(total);

      for (size_t i = 0; i < child.d_bindings.size(); ++i) {
        new_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            child.d_bindings[i], child.d_schema[i].type,
            child.d_schema[i].name));
        new_schema.push_back(child.d_schema[i]);
        new_bindings.push_back(child.d_bindings[i]);
      }

      for (size_t i = 0; i < proj->expressions.size(); ++i) {
        RewriteOuterRefsInExpr(proj->expressions[i], cmap,
                               /*decrement_deeper=*/true);
        new_exprs.push_back(std::move(proj->expressions[i]));
        new_schema.push_back(std::move(proj->schema[i]));
        new_bindings.push_back(proj->bindings[i]);
      }

      auto out = std::make_unique<LogicalProjection>(
          std::move(new_exprs), std::move(new_schema), std::move(child.plan),
          proj->table_index, std::move(new_bindings));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::SUBQUERY: {
      auto sub = std::unique_ptr<LogicalSubquery>(
          static_cast<LogicalSubquery*>(node.release()));
      PushedPlan child = PushDependentJoin(std::move(sub->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);

      std::vector<ColumnSchema> new_schema = child.d_schema;
      new_schema.insert(new_schema.end(), sub->schema.begin(),
                        sub->schema.end());

      std::vector<ColumnBinding> new_bindings = child.d_bindings;
      new_bindings.insert(new_bindings.end(), sub->bindings.begin(),
                          sub->bindings.end());

      auto out = std::make_unique<LogicalSubquery>(
          std::move(sub->alias), std::move(new_schema), std::move(child.plan),
          sub->table_index, std::move(new_bindings));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::DISTINCT: {
      auto dist = std::unique_ptr<LogicalDistinct>(
          static_cast<LogicalDistinct*>(node.release()));
      PushedPlan child = PushDependentJoin(std::move(dist->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
      auto out = std::make_unique<LogicalDistinct>(std::move(child.plan));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::SORT: {
      auto sort = std::unique_ptr<LogicalSort>(
          static_cast<LogicalSort*>(node.release()));
      PushedPlan child = PushDependentJoin(std::move(sort->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);
      for (BoundOrderByItem& ob : sort->order_by) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }
      auto out = std::make_unique<LogicalSort>(std::move(sort->order_by),
                                               std::move(child.plan));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::AGGREGATE: {
      auto agg = std::unique_ptr<LogicalAggregate>(
          static_cast<LogicalAggregate*>(node.release()));

      if (!agg->group_by.empty()) {
        // Grouped aggregate: prepend `d_bindings` to `group_by` and preserve
        // original output bindings via `explicit_bindings`.
        PushedPlan child = PushDependentJoin(std::move(agg->children[0]),
                                             make_domain, corr, corr_schema,
                                             cte_domains);
        const OuterBindingMap cmap =
            BuildCorrMap(corr, child.d_bindings, child.d_schema);

        std::vector<std::unique_ptr<BoundExpr>> new_gb;
        new_gb.reserve(child.d_bindings.size() + agg->group_by.size());
        for (size_t i = 0; i < child.d_bindings.size(); ++i) {
          new_gb.push_back(std::make_unique<BoundColumnRefExpr>(
              child.d_bindings[i], child.d_schema[i].type,
              child.d_schema[i].name));
        }
        for (auto& g : agg->group_by) {
          RewriteOuterRefsInExpr(g, cmap, /*decrement_deeper=*/true);
          new_gb.push_back(std::move(g));
        }

        for (auto& a : agg->aggregates) {
          if (a == nullptr) {
            continue;
          }
          for (auto& arg : a->args) {
            RewriteOuterRefsInExpr(arg, cmap, /*decrement_deeper=*/true);
          }
          RewriteOuterRefsInExpr(a->filter_expr, cmap,
                                 /*decrement_deeper=*/true);
        }

        // Shift any `GROUPING(...)` group_by slot references by `d.size()`.
        const size_t d_offset = child.d_bindings.size();
        for (auto& gfunc : agg->grouping_func_args) {
          for (size_t& slot_idx : gfunc) {
            slot_idx += d_offset;
          }
        }

        std::vector<ColumnSchema> new_schema = child.d_schema;
        new_schema.insert(new_schema.end(), agg->schema.begin(),
                          agg->schema.end());

        std::vector<ColumnBinding> new_bindings = child.d_bindings;
        new_bindings.insert(new_bindings.end(), agg->bindings.begin(),
                            agg->bindings.end());

        auto out = std::make_unique<LogicalAggregate>(
            std::move(new_gb), std::move(agg->aggregates),
            std::move(new_schema), std::move(child.plan), agg->table_index,
            std::move(agg->grouping_sets), std::move(agg->grouping_func_args),
            std::move(new_bindings));
        return PushedPlan{std::move(out), std::move(child.d_bindings),
                          std::move(child.d_schema)};
      }

      // Ungrouped aggregate (empty `group_by`) — Count-Bug & Fault Free!
      //   1. Push `D` into `child` and append non-NULL `__present = TRUE`.
      //   2. `D_outer LEFT JOIN inner_marked ON (d_outer IS NOT DISTINCT FROM
      //      d_inner)` so every domain value produces >= 1 group row, with
      //      `__present IS NULL` on empty groups.
      //   3. Group by `d_outer` and prepend `__present IS NOT NULL` to every
      //      aggregate's `filter_expr` so filter-first `HashAgg` skips args on
      //      NULL-padded empty-group rows and emits the exact empty identity
      //      (`COUNT(*) = 0`, `SUM(COALESCE(v,1)) = NULL`, etc.).
      PushedPlan inner = PushDependentJoin(std::move(agg->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);

      const uint64_t present_tbl = AllocateTableIndex();
      const ColumnBinding present_binding{present_tbl, 0};

      std::vector<std::unique_ptr<BoundExpr>> mark_exprs;
      std::vector<ColumnSchema> mark_schema = inner.plan->schema;
      std::vector<ColumnBinding> mark_bindings = inner.plan->bindings;
      mark_exprs.reserve(mark_bindings.size() + 1);
      for (size_t i = 0; i < mark_bindings.size(); ++i) {
        mark_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            mark_bindings[i], mark_schema[i].type, mark_schema[i].name));
      }
      mark_exprs.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeBool(true)));
      mark_schema.push_back(
          ColumnSchema{"__present", LogicalType{TypeId::BOOLEAN}});
      mark_bindings.push_back(present_binding);

      auto inner_marked = std::make_unique<LogicalProjection>(
          std::move(mark_exprs), std::move(mark_schema), std::move(inner.plan),
          AllocateTableIndex(), std::move(mark_bindings));

      DomainPlan d_outer = make_domain();
      auto lj_cond = BuildNotDistinctJoinCondition(
          d_outer.bindings, d_outer.schema, inner.d_bindings, inner.d_schema);
      auto left_joined = std::make_unique<LogicalJoin>(
          JoinType::LEFT, std::move(lj_cond), std::move(d_outer.plan),
          std::move(inner_marked));

      // Map outer correlation refs to `d_outer` (never NULL-padded!).
      const OuterBindingMap cmap =
          BuildCorrMap(corr, d_outer.bindings, d_outer.schema);

      std::vector<std::unique_ptr<BoundExpr>> new_gb;
      new_gb.reserve(d_outer.bindings.size());
      for (size_t i = 0; i < d_outer.bindings.size(); ++i) {
        new_gb.push_back(std::make_unique<BoundColumnRefExpr>(
            d_outer.bindings[i], d_outer.schema[i].type,
            d_outer.schema[i].name));
      }

      for (auto& a : agg->aggregates) {
        if (a == nullptr) {
          continue;
        }
        for (auto& arg : a->args) {
          RewriteOuterRefsInExpr(arg, cmap, /*decrement_deeper=*/true);
        }
        RewriteOuterRefsInExpr(a->filter_expr, cmap, /*decrement_deeper=*/true);

        auto present_ok = std::make_unique<BoundNullTestExpr>(
            NullTestOp::IS_NOT_NULL,
            std::make_unique<BoundColumnRefExpr>(
                present_binding, LogicalType{TypeId::BOOLEAN}, "__present"));
        if (a->filter_expr == nullptr) {
          a->filter_expr = std::move(present_ok);
        } else {
          // Place `present_ok` FIRST so `EvalBool` lazy active-row slicing
          // short-circuits `a->filter_expr` on NULL-padded empty-group rows.
          a->filter_expr = std::make_unique<BoundBoolExpr>(
              BoolOp::AND, std::move(present_ok), std::move(a->filter_expr));
        }
      }

      std::vector<ColumnSchema> new_schema = d_outer.schema;
      new_schema.insert(new_schema.end(), agg->schema.begin(),
                        agg->schema.end());

      std::vector<ColumnBinding> new_bindings = d_outer.bindings;
      new_bindings.insert(new_bindings.end(), agg->bindings.begin(),
                          agg->bindings.end());

      auto out = std::make_unique<LogicalAggregate>(
          std::move(new_gb), std::move(agg->aggregates), std::move(new_schema),
          std::move(left_joined), agg->table_index,
          std::vector<std::vector<size_t>>{},
          std::vector<std::vector<size_t>>{}, std::move(new_bindings));
      return PushedPlan{std::move(out), std::move(d_outer.bindings),
                        std::move(d_outer.schema)};
    }

    case LogicalPlanKind::WINDOW: {
      auto win = std::unique_ptr<LogicalWindow>(
          static_cast<LogicalWindow*>(node.release()));
      PushedPlan child = PushDependentJoin(std::move(win->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);

      std::vector<std::unique_ptr<BoundExpr>> new_part;
      new_part.reserve(child.d_bindings.size() + win->partition_by.size());
      for (size_t i = 0; i < child.d_bindings.size(); ++i) {
        new_part.push_back(std::make_unique<BoundColumnRefExpr>(
            child.d_bindings[i], child.d_schema[i].type,
            child.d_schema[i].name));
      }
      for (auto& pb : win->partition_by) {
        RewriteOuterRefsInExpr(pb, cmap, /*decrement_deeper=*/true);
        new_part.push_back(std::move(pb));
      }

      for (BoundOrderByItem& ob : win->order_by) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }

      // Prepend `d_bindings` to BOTH `LogicalWindow::partition_by` AND every
      // `BoundWindowExpr::partition_by` so physical lowering and column pruning
      // stay completely synchronized.
      for (auto& w : win->windows) {
        if (w == nullptr) {
          continue;
        }
        for (auto& arg : w->args) {
          RewriteOuterRefsInExpr(arg, cmap, /*decrement_deeper=*/true);
        }
        RewriteOuterRefsInExpr(w->filter_expr, cmap, /*decrement_deeper=*/true);

        std::vector<std::unique_ptr<BoundExpr>> w_part;
        w_part.reserve(child.d_bindings.size() + w->partition_by.size());
        for (size_t i = 0; i < child.d_bindings.size(); ++i) {
          w_part.push_back(std::make_unique<BoundColumnRefExpr>(
              child.d_bindings[i], child.d_schema[i].type,
              child.d_schema[i].name));
        }
        for (auto& pb : w->partition_by) {
          RewriteOuterRefsInExpr(pb, cmap, /*decrement_deeper=*/true);
          w_part.push_back(std::move(pb));
        }
        w->partition_by = std::move(w_part);

        for (BoundOrderByItem& ob : w->order_by) {
          RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
        }
        RewriteOuterRefsInExpr(w->frame.start.offset, cmap,
                               /*decrement_deeper=*/true);
        RewriteOuterRefsInExpr(w->frame.end.offset, cmap,
                               /*decrement_deeper=*/true);
      }

      const size_t num_wins = win->windows.size();
      std::vector<ColumnSchema> win_schemas(
          win->schema.end() - static_cast<std::ptrdiff_t>(num_wins),
          win->schema.end());

      auto out = std::make_unique<LogicalWindow>(
          std::move(new_part), std::move(win->order_by),
          std::move(win->windows), std::move(win_schemas),
          std::move(child.plan), win->table_index);
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::LIMIT: {
      auto lim = std::unique_ptr<LogicalLimit>(
          static_cast<LogicalLimit*>(node.release()));
      if (lim->limit == nullptr) {
        return PushDependentJoin(std::move(lim->children[0]), make_domain, corr,
                                 corr_schema, cte_domains);
      }

      const int64_t k = *ExtractConstantNonNegativeLimit(lim->limit.get());
      if (k == 0) {
        // `LIMIT 0`: emit an empty `LogicalValues` preserving
        // `d_bindings || lim->bindings` (zero scans executed).
        const uint64_t d_tbl = AllocateTableIndex();
        std::vector<ColumnBinding> d_bindings =
            LogicalPlanNode::MakeSequentialBindings(d_tbl, corr_schema.size());

        std::vector<ColumnSchema> out_schema = corr_schema;
        out_schema.insert(out_schema.end(), lim->schema.begin(),
                          lim->schema.end());

        std::vector<ColumnBinding> out_bindings = d_bindings;
        out_bindings.insert(out_bindings.end(), lim->bindings.begin(),
                            lim->bindings.end());

        auto empty_vals = std::make_unique<LogicalValues>(
            std::move(out_schema),
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
            AllocateTableIndex(), std::move(out_bindings));
        return PushedPlan{std::move(empty_vals), std::move(d_bindings),
                          corr_schema};
      }

      // Unwrap optional `StripProjection -> LogicalSort` so `ORDER BY` on an
      // unprojected column remains available to `ROW_NUMBER()`.
      std::unique_ptr<LogicalProjection> strip_proj;
      std::vector<BoundOrderByItem> sort_items;
      std::unique_ptr<LogicalPlanNode> body = std::move(lim->children[0]);

      if (body->kind == LogicalPlanKind::PROJECTION &&
          !body->children.empty() &&
          body->children[0]->kind == LogicalPlanKind::SORT) {
        strip_proj = std::unique_ptr<LogicalProjection>(
            static_cast<LogicalProjection*>(body.release()));
        auto sort_node = std::unique_ptr<LogicalSort>(
            static_cast<LogicalSort*>(strip_proj->children[0].release()));
        sort_items = std::move(sort_node->order_by);
        body = std::move(sort_node->children[0]);
      } else if (body->kind == LogicalPlanKind::SORT) {
        auto sort_node = std::unique_ptr<LogicalSort>(
            static_cast<LogicalSort*>(body.release()));
        sort_items = std::move(sort_node->order_by);
        body = std::move(sort_node->children[0]);
      }

      PushedPlan pushed_body = PushDependentJoin(std::move(body), make_domain,
                                                 corr, corr_schema,
                                                 cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, pushed_body.d_bindings, pushed_body.d_schema);

      for (BoundOrderByItem& ob : sort_items) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }

      std::vector<std::unique_ptr<BoundExpr>> part_by;
      std::vector<std::unique_ptr<BoundExpr>> win_part_by;
      part_by.reserve(pushed_body.d_bindings.size());
      win_part_by.reserve(pushed_body.d_bindings.size());
      for (size_t i = 0; i < pushed_body.d_bindings.size(); ++i) {
        part_by.push_back(std::make_unique<BoundColumnRefExpr>(
            pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
            pushed_body.d_schema[i].name));
        win_part_by.push_back(std::make_unique<BoundColumnRefExpr>(
            pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
            pushed_body.d_schema[i].name));
      }

      std::vector<BoundOrderByItem> win_ord_by;
      win_ord_by.reserve(sort_items.size());
      for (const BoundOrderByItem& ob : sort_items) {
        win_ord_by.push_back(BoundOrderByItem{
            ob.expr ? ob.expr->Clone() : nullptr, ob.is_desc, ob.nulls_first});
      }

      BoundWindowFrame rn_frame;
      rn_frame.mode = WindowFrameMode::RANGE;
      rn_frame.start.kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
      rn_frame.end.kind = WindowFrameBoundKind::CURRENT_ROW;

      std::vector<std::unique_ptr<BoundWindowExpr>> win_exprs;
      win_exprs.push_back(std::make_unique<BoundWindowExpr>(
          WindowFuncKind::ROW_NUMBER, nullptr, LogicalType{TypeId::INT8},
          std::vector<std::unique_ptr<BoundExpr>>{}, false, nullptr,
          std::move(win_part_by), std::move(win_ord_by), std::move(rn_frame)));

      const uint64_t win_tbl = AllocateTableIndex();
      const ColumnBinding rn_binding{win_tbl, 0};

      auto win_node = std::make_unique<LogicalWindow>(
          std::move(part_by), std::move(sort_items), std::move(win_exprs),
          std::vector<ColumnSchema>{{"__rn", LogicalType{TypeId::INT8}}},
          std::move(pushed_body.plan), win_tbl);

      auto rn_filter_pred = std::make_unique<BoundBinaryExpr>(
          BinaryOp::LTE, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(
              rn_binding, LogicalType{TypeId::INT8}, "__rn"),
          std::make_unique<BoundConstantExpr>(Value::MakeInt8(k)));

      auto filtered = std::make_unique<LogicalFilter>(std::move(rn_filter_pred),
                                                      std::move(win_node));

      // Strip `__rn` and re-apply `strip_proj` (if unwrapped) while preserving
      // `pushed_body.d_bindings || lim->bindings`.
      std::vector<std::unique_ptr<BoundExpr>> out_exprs;
      std::vector<ColumnSchema> out_schema;
      std::vector<ColumnBinding> out_bindings;

      if (strip_proj != nullptr) {
        const size_t total =
            pushed_body.d_bindings.size() + strip_proj->expressions.size();
        out_exprs.reserve(total);
        out_schema.reserve(total);
        out_bindings.reserve(total);

        for (size_t i = 0; i < pushed_body.d_bindings.size(); ++i) {
          out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
              pushed_body.d_schema[i].name));
          out_schema.push_back(pushed_body.d_schema[i]);
          out_bindings.push_back(pushed_body.d_bindings[i]);
        }
        for (size_t i = 0; i < strip_proj->expressions.size(); ++i) {
          RewriteOuterRefsInExpr(strip_proj->expressions[i], cmap,
                                 /*decrement_deeper=*/true);
          out_exprs.push_back(std::move(strip_proj->expressions[i]));
          out_schema.push_back(std::move(strip_proj->schema[i]));
          out_bindings.push_back(strip_proj->bindings[i]);
        }
      } else {
        const size_t total = pushed_body.d_bindings.size() + lim->bindings.size();
        out_exprs.reserve(total);
        out_schema.reserve(total);
        out_bindings.reserve(total);

        for (size_t i = 0; i < pushed_body.d_bindings.size(); ++i) {
          out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
              pushed_body.d_schema[i].name));
          out_schema.push_back(pushed_body.d_schema[i]);
          out_bindings.push_back(pushed_body.d_bindings[i]);
        }
        for (size_t i = 0; i < lim->bindings.size(); ++i) {
          out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              lim->bindings[i], lim->schema[i].type, lim->schema[i].name));
          out_schema.push_back(lim->schema[i]);
          out_bindings.push_back(lim->bindings[i]);
        }
      }

      auto final_proj = std::make_unique<LogicalProjection>(
          std::move(out_exprs), std::move(out_schema), std::move(filtered),
          AllocateTableIndex(), std::move(out_bindings));
      return PushedPlan{std::move(final_proj), std::move(pushed_body.d_bindings),
                        std::move(pushed_body.d_schema)};
    }

    case LogicalPlanKind::JOIN: {
      auto j = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      const std::vector<ColumnSchema> orig_schema = j->schema;
      const std::vector<ColumnBinding> orig_bindings = j->bindings;

      const bool left_corr =
          PlanHasOuterRefAtDepth(j->children[0].get(), 1) ||
          SubtreeUsesCteDomain(j->children[0].get(), cte_domains);
      const bool right_corr =
          PlanHasOuterRefAtDepth(j->children[1].get(), 1) ||
          SubtreeUsesCteDomain(j->children[1].get(), cte_domains);

      const JoinType jt = j->join_type;

      // For `LEFT`/`SEMI`/`ANTI`/`SINGLE`/`MARK`, left is the preserved side
      // so `D` MUST always be pushed into left (avoiding NULL-padded `d`).
      if (jt == JoinType::LEFT || jt == JoinType::SEMI ||
          jt == JoinType::ANTI || jt == JoinType::SINGLE ||
          jt == JoinType::MARK) {
        PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                         corr, corr_schema, cte_domains);
        const OuterBindingMap cmap =
            BuildCorrMap(corr, l.d_bindings, l.d_schema);
        RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
        RewriteOuterRefsInExpr(j->mark_test_expr, cmap,
                               /*decrement_deeper=*/true);

        std::unique_ptr<LogicalPlanNode> r_plan;
        bool need_strip_r_d = false;
        if (right_corr) {
          PushedPlan r = PushDependentJoin(std::move(j->children[1]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
          auto d_eq = BuildNotDistinctJoinCondition(
              l.d_bindings, l.d_schema, r.d_bindings, r.d_schema);
          j->condition =
              CombineTwoPredicates(std::move(d_eq), std::move(j->condition));
          r_plan = std::move(r.plan);
          need_strip_r_d = (jt == JoinType::LEFT || jt == JoinType::SINGLE);
        } else {
          DecrementOuterDepthsInPlan(j->children[1].get(), /*min_depth=*/2);
          r_plan = std::move(j->children[1]);
        }

        std::unique_ptr<LogicalPlanNode> out = std::make_unique<LogicalJoin>(
            jt, std::move(j->condition), std::move(l.plan), std::move(r_plan),
            j->mark_binding, std::move(j->mark_col_name),
            std::move(j->mark_test_expr), j->mark_null_aware);

        if (need_strip_r_d) {
          std::vector<ColumnSchema> keep_schema = l.d_schema;
          keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                             orig_schema.end());
          std::vector<ColumnBinding> keep_bindings = l.d_bindings;
          keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                               orig_bindings.end());
          out = MakeSelectBindingsProjection(std::move(out), keep_schema,
                                             keep_bindings);
        }

        return PushedPlan{std::move(out), std::move(l.d_bindings),
                          std::move(l.d_schema)};
      }

      // For `RIGHT`, right is the preserved side so `D` MUST always be pushed
      // into right; reorder `d_R` to the front via thin projection.
      if (jt == JoinType::RIGHT) {
        PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain,
                                         corr, corr_schema, cte_domains);
        const OuterBindingMap cmap =
            BuildCorrMap(corr, r.d_bindings, r.d_schema);
        RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);

        std::unique_ptr<LogicalPlanNode> l_plan;
        if (left_corr) {
          PushedPlan l = PushDependentJoin(std::move(j->children[0]),
                                           make_domain, corr, corr_schema,
                                           cte_domains);
          auto d_eq = BuildNotDistinctJoinCondition(
              l.d_bindings, l.d_schema, r.d_bindings, r.d_schema);
          j->condition =
              CombineTwoPredicates(std::move(d_eq), std::move(j->condition));
          l_plan = std::move(l.plan);
        } else {
          DecrementOuterDepthsInPlan(j->children[0].get(), /*min_depth=*/2);
          l_plan = std::move(j->children[0]);
        }

        std::unique_ptr<LogicalPlanNode> joined = std::make_unique<LogicalJoin>(
            JoinType::RIGHT, std::move(j->condition), std::move(l_plan),
            std::move(r.plan));

        std::vector<ColumnSchema> keep_schema = r.d_schema;
        keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                           orig_schema.end());
        std::vector<ColumnBinding> keep_bindings = r.d_bindings;
        keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                             orig_bindings.end());
        auto out = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                                keep_bindings);
        return PushedPlan{std::move(out), std::move(r.d_bindings),
                          std::move(r.d_schema)};
      }

      // `INNER` or `CROSS`:
      if (left_corr && !right_corr) {
        PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                         corr, corr_schema, cte_domains);
        DecrementOuterDepthsInPlan(j->children[1].get(), /*min_depth=*/2);
        const OuterBindingMap cmap =
            BuildCorrMap(corr, l.d_bindings, l.d_schema);
        RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
        auto out = std::make_unique<LogicalJoin>(
            jt, std::move(j->condition), std::move(l.plan),
            std::move(j->children[1]));
        return PushedPlan{std::move(out), std::move(l.d_bindings),
                          std::move(l.d_schema)};
      }

      if (!left_corr && right_corr) {
        DecrementOuterDepthsInPlan(j->children[0].get(), /*min_depth=*/2);
        PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain,
                                         corr, corr_schema, cte_domains);
        const OuterBindingMap cmap =
            BuildCorrMap(corr, r.d_bindings, r.d_schema);
        RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
        auto joined = std::make_unique<LogicalJoin>(
            jt, std::move(j->condition), std::move(j->children[0]),
            std::move(r.plan));

        // Move `d_R` to front `[d_R..., L..., R...]`.
        std::vector<ColumnSchema> keep_schema = r.d_schema;
        keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                           orig_schema.end());
        std::vector<ColumnBinding> keep_bindings = r.d_bindings;
        keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                             orig_bindings.end());
        auto out = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                                keep_bindings);
        return PushedPlan{std::move(out), std::move(r.d_bindings),
                          std::move(r.d_schema)};
      }

      if (!left_corr && !right_corr) {
        // Correlation appears solely in `j->condition`; push `D` into left.
        PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                         corr, corr_schema, cte_domains);
        DecrementOuterDepthsInPlan(j->children[1].get(), /*min_depth=*/2);
        const OuterBindingMap cmap =
            BuildCorrMap(corr, l.d_bindings, l.d_schema);
        RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
        auto out = std::make_unique<LogicalJoin>(
            jt, std::move(j->condition), std::move(l.plan),
            std::move(j->children[1]));
        return PushedPlan{std::move(out), std::move(l.d_bindings),
                          std::move(l.d_schema)};
      }

      // Both sides correlated: push `D` into both and equate `d_L` and `d_R`.
      PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                       corr, corr_schema, cte_domains);
      PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain,
                                       corr, corr_schema, cte_domains);
      const OuterBindingMap cmap = BuildCorrMap(corr, l.d_bindings, l.d_schema);
      RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
      auto d_eq = BuildNotDistinctJoinCondition(l.d_bindings, l.d_schema,
                                                r.d_bindings, r.d_schema);
      j->condition =
          CombineTwoPredicates(std::move(d_eq), std::move(j->condition));
      const JoinType out_jt =
          (jt == JoinType::CROSS) ? JoinType::INNER : jt;
      auto joined = std::make_unique<LogicalJoin>(
          out_jt, std::move(j->condition), std::move(l.plan),
          std::move(r.plan));

      std::vector<ColumnSchema> keep_schema = l.d_schema;
      keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                         orig_schema.end());
      std::vector<ColumnBinding> keep_bindings = l.d_bindings;
      keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                           orig_bindings.end());
      auto out = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                              keep_bindings);
      return PushedPlan{std::move(out), std::move(l.d_bindings),
                        std::move(l.d_schema)};
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP: {
      const bool is_union = (node->kind == LogicalPlanKind::UNION);
      const ast::SetOpKind set_op_kind =
          is_union ? ast::SetOpKind::UNION_ALL
                   : static_cast<const LogicalSetOp&>(*node).op;
      std::vector<ColumnSchema> orig_schema = node->schema;
      std::vector<ColumnBinding> orig_bindings = node->bindings;

      PushedPlan l = PushDependentJoin(std::move(node->children[0]),
                                       make_domain, corr, corr_schema,
                                       cte_domains);
      PushedPlan r = PushDependentJoin(std::move(node->children[1]),
                                       make_domain, corr, corr_schema,
                                       cte_domains);

      std::vector<ColumnSchema> combined_schema = l.d_schema;
      combined_schema.insert(combined_schema.end(), orig_schema.begin(),
                             orig_schema.end());

      std::unique_ptr<LogicalPlanNode> combined;
      if (is_union) {
        combined = std::make_unique<LogicalUnion>(
            combined_schema, std::move(l.plan), std::move(r.plan),
            AllocateTableIndex());
      } else {
        combined = std::make_unique<LogicalSetOp>(
            set_op_kind, combined_schema, std::move(l.plan), std::move(r.plan),
            AllocateTableIndex());
      }

      // `LogicalUnion` / `LogicalSetOp` assign fresh sequential bindings;
      // preserve `orig_bindings` via a thin binding-preserving projection.
      const size_t d_count = l.d_schema.size();
      std::vector<ColumnBinding> new_d(
          combined->bindings.begin(),
          combined->bindings.begin() + static_cast<std::ptrdiff_t>(d_count));

      std::vector<std::unique_ptr<BoundExpr>> exprs;
      std::vector<ColumnBinding> out_bindings;
      exprs.reserve(combined->bindings.size());
      out_bindings.reserve(combined->bindings.size());
      for (size_t i = 0; i < combined->bindings.size(); ++i) {
        exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            combined->bindings[i], combined->schema[i].type,
            combined->schema[i].name));
        out_bindings.push_back(i < d_count ? combined->bindings[i]
                                           : orig_bindings[i - d_count]);
      }

      auto out = std::make_unique<LogicalProjection>(
          std::move(exprs), std::move(combined_schema), std::move(combined),
          AllocateTableIndex(), std::move(out_bindings));
      return PushedPlan{std::move(out), std::move(new_d),
                        std::move(l.d_schema)};
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      auto anc = std::unique_ptr<LogicalCteAnchor>(
          static_cast<LogicalCteAnchor*>(node.release()));
      const bool prod_corr =
          PlanHasOuterRefAtDepth(anc->children[0].get(), 1) ||
          SubtreeUsesCteDomain(anc->children[0].get(), cte_domains);

      if (prod_corr) {
        PushedPlan prod = PushDependentJoin(std::move(anc->children[0]),
                                            make_domain, corr, corr_schema,
                                            cte_domains);
        CteDomainMap next_domains = cte_domains;
        next_domains.emplace(anc->cte_id, CteDomainInfo{prod.d_schema});

        PushedPlan cons = PushDependentJoin(std::move(anc->children[1]),
                                            make_domain, corr, corr_schema,
                                            next_domains);
        auto out = std::make_unique<LogicalCteAnchor>(
            anc->cte_id, std::move(anc->cte_name), anc->is_recursive,
            std::move(prod.plan), std::move(cons.plan));
        return PushedPlan{std::move(out), std::move(cons.d_bindings),
                          std::move(cons.d_schema)};
      }

      // Uncorrelated producer: keep producer unchanged (decrementing depth>=2)
      // and push `D` only into the correlated consumer.
      DecrementOuterDepthsInPlan(anc->children[0].get(), /*min_depth=*/2);
      PushedPlan cons = PushDependentJoin(std::move(anc->children[1]),
                                          make_domain, corr, corr_schema,
                                          cte_domains);
      auto out = std::make_unique<LogicalCteAnchor>(
          anc->cte_id, std::move(anc->cte_name), anc->is_recursive,
          std::move(anc->children[0]), std::move(cons.plan));
      return PushedPlan{std::move(out), std::move(cons.d_bindings),
                        std::move(cons.d_schema)};
    }

    default: {
      // Unreachable when guarded by `CanPushDependentJoin`.
      DomainPlan d = make_domain();
      auto crossed = std::make_unique<LogicalJoin>(
          JoinType::CROSS, nullptr, std::move(d.plan), std::move(node));
      return PushedPlan{std::move(crossed), std::move(d.bindings),
                        std::move(d.schema)};
    }
  }
}

// Checks whether Case 1 (Zero-Domain Fast Path) can directly pull all depth-1
// correlated predicates out of `T2` into a single `LogicalJoin`.
[[nodiscard]] bool TryFastPathUnnest(
    std::unique_ptr<LogicalDependentJoin>& dj,
    std::unique_ptr<LogicalPlanNode>* out_plan) {
  LogicalPlanNode* cur = dj->children[1].get();
  if (cur == nullptr) {
    return false;
  }

  // Optionally peel `LogicalSubquery` and/or `LogicalProjection` at the top of
  // `T2`.
  LogicalSubquery* sub_node = nullptr;
  if (cur->kind == LogicalPlanKind::SUBQUERY && !cur->children.empty()) {
    sub_node = static_cast<LogicalSubquery*>(cur);
    cur = cur->children[0].get();
  }

  LogicalProjection* proj_node = nullptr;
  if (cur != nullptr && cur->kind == LogicalPlanKind::PROJECTION &&
      !cur->children.empty()) {
    proj_node = static_cast<LogicalProjection*>(cur);
    cur = cur->children[0].get();
  }

  // Peel one or more consecutive `LogicalFilter` nodes.
  std::vector<LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER &&
         !cur->children.empty()) {
    filters.push_back(static_cast<LogicalFilter*>(cur));
    cur = cur->children[0].get();
  }

  // Everything below the peeled filters MUST have zero depth-1 outer refs.
  if (cur == nullptr || PlanHasOuterRefAtDepth(cur, /*target_depth=*/1)) {
    return false;
  }

  const bool proj_has_d1 =
      (proj_node != nullptr) &&
      std::any_of(proj_node->expressions.begin(), proj_node->expressions.end(),
                  [](const std::unique_ptr<BoundExpr>& e) {
                    return ExprHasOuterRefAtDepth(e.get(), /*target_depth=*/1);
                  });

  const JoinType jt = dj->join_type;

  // Build `OuterBindingMap` mapping depth-1 refs directly to `T1` local
  // bindings.
  OuterBindingMap t1_map;
  t1_map.reserve(dj->children[0]->bindings.size());
  for (size_t i = 0; i < dj->children[0]->bindings.size(); ++i) {
    t1_map.emplace(
        dj->children[0]->bindings[i],
        ColumnRefTemplate{dj->children[0]->bindings[i],
                          dj->children[0]->schema[i].type,
                          dj->children[0]->schema[i].name});
  }

  // Verify every depth-1 ref in `filters` (and `proj` if `INNER`/`CROSS`)
  // resolves in `T1`.
  auto all_d1_in_t1 = [&](const BoundExpr* expr) -> bool {
    bool ok = true;
    VisitOuterRefsInExpr(
        expr, /*depth_offset=*/0,
        [&](const BoundOuterColRefExpr& oref, uint32_t rel_depth) {
          if (rel_depth == 1 && !t1_map.contains(oref.binding)) {
            ok = false;
          }
        });
    return ok;
  };

  for (LogicalFilter* f : filters) {
    if (!all_d1_in_t1(f->predicate.get())) {
      return false;
    }
  }
  if (proj_has_d1) {
    // Only `INNER`/`CROSS` can safely re-apply a correlated projection above
    // the join; `LEFT`/`SINGLE` would break NULL-padding (I2).
    if (jt != JoinType::INNER && jt != JoinType::CROSS) {
      return false;
    }
    for (const auto& e : proj_node->expressions) {
      if (!all_d1_in_t1(e.get())) {
        return false;
      }
    }
  }

  // Validate per-join-type projection handling BEFORE mutating `dj`:
  const bool drop_proj_for_exists =
      (jt == JoinType::SEMI || jt == JoinType::ANTI ||
       (jt == JoinType::MARK && !dj->mark_null_aware)) &&
      dj->condition == nullptr && dj->mark_test_expr == nullptr;

  const bool inline_single_proj_col =
      !drop_proj_for_exists &&
      (jt == JoinType::SEMI || (jt == JoinType::MARK && dj->mark_null_aware)) &&
      proj_node != nullptr && proj_node->expressions.size() == 1 &&
      !IsUnsafeToSubstituteExpr(proj_node->expressions[0].get()) &&
      !optimizer_detail::MayRaiseRuntimeError(proj_node->expressions[0].get());

  if ((jt == JoinType::SEMI || jt == JoinType::ANTI || jt == JoinType::MARK) &&
      proj_node != nullptr && !drop_proj_for_exists &&
      !inline_single_proj_col) {
    return false;
  }

  // For `LEFT`/`SINGLE`: keeping `proj_node` BELOW the join would evaluate
  // `proj_node->expressions` on every right-table row BEFORE correlated filters
  // (`pulled_pred`) run or even when `T1` is empty. Decline Case 1 when any
  // projection expression may fault so Case 2 evaluates `proj_node` ABOVE
  // `D JOIN base`.
  if ((jt == JoinType::LEFT || jt == JoinType::SINGLE) &&
      proj_node != nullptr) {
    for (const auto& e : proj_node->expressions) {
      if (optimizer_detail::MayRaiseRuntimeError(e.get())) {
        return false;
      }
    }
  }

  // For `EXISTS`/`NOT EXISTS`/`MARK(!mark_null_aware)`: ensure dropping
  // `proj_node` cannot suppress a runtime fault in `proj_node`.
  if (drop_proj_for_exists && proj_node != nullptr) {
    for (const auto& e : proj_node->expressions) {
      if (optimizer_detail::MayRaiseRuntimeError(e.get())) {
        return false;
      }
    }
  }

  // Partition filter conjuncts into pure-inner vs depth-1 correlated.
  std::vector<std::unique_ptr<BoundExpr>> pure_inner;
  std::vector<std::unique_ptr<BoundExpr>> pulled_corr;
  for (LogicalFilter* f : filters) {
    std::vector<std::unique_ptr<BoundExpr>> conjs;
    FlattenAndConjuncts(std::move(f->predicate), &conjs);
    for (auto& c : conjs) {
      if (c == nullptr) {
        continue;
      }
      if (ExprHasOuterRefAtDepth(c.get(), /*target_depth=*/1)) {
        pulled_corr.push_back(std::move(c));
      } else {
        pure_inner.push_back(std::move(c));
      }
    }
  }

  // Extract the unwrapped `base` plan (below all peeled filters).
  std::unique_ptr<LogicalPlanNode> base;
  if (!filters.empty()) {
    base = std::move(filters.back()->children[0]);
  } else if (proj_node != nullptr) {
    base = std::move(proj_node->children[0]);
  } else if (sub_node != nullptr) {
    base = std::move(sub_node->children[0]);
  } else {
    base = std::move(dj->children[1]);
  }

  // Rebuild pure-inner filter on `base` (if any) and decrement depth >= 2.
  if (!pure_inner.empty()) {
    base = std::make_unique<LogicalFilter>(
        CombineAndConjuncts(std::move(pure_inner)), std::move(base));
  }
  DecrementOuterDepthsInPlan(base.get(), /*min_depth=*/2);

  // Rewrite pulled correlated predicates (depth-1 -> T1 local, depth>=2 -= 1).
  for (auto& c : pulled_corr) {
    RewriteOuterRefsInExpr(c, t1_map, /*decrement_deeper=*/true);
  }
  std::unique_ptr<BoundExpr> pulled_pred =
      CombineAndConjuncts(std::move(pulled_corr));

  // Case 1A: `SEMI` / `ANTI` / `MARK` — `proj` dropped or single expr inlined.
  if (jt == JoinType::SEMI || jt == JoinType::ANTI || jt == JoinType::MARK) {
    if (inline_single_proj_col) {
      const ColumnBinding exposed_b =
          (sub_node != nullptr) ? sub_node->bindings[0] : proj_node->bindings[0];
      std::unique_ptr<BoundExpr> expr_clone = proj_node->expressions[0]->Clone();
      RewriteOuterRefsInExprImpl(expr_clone, /*target_depth=*/1,
                                 /*corr_map=*/nullptr,
                                 /*decrement_deeper=*/true);
      std::unordered_map<ColumnBinding, const BoundExpr*> sub_map;
      sub_map.emplace(exposed_b, expr_clone.get());
      if (dj->condition != nullptr) {
        dj->condition = optimizer_detail::SubstituteColumnBindings(
            std::move(dj->condition), sub_map);
      }
      if (dj->mark_test_expr != nullptr) {
        dj->mark_test_expr = optimizer_detail::SubstituteColumnBindings(
            std::move(dj->mark_test_expr), sub_map);
      }
    }

    auto full_cond =
        CombineTwoPredicates(std::move(pulled_pred), std::move(dj->condition));
    *out_plan = std::make_unique<LogicalJoin>(
        jt, std::move(full_cond), std::move(dj->children[0]), std::move(base),
        dj->mark_binding, std::move(dj->mark_col_name),
        std::move(dj->mark_test_expr), dj->mark_null_aware);
    return true;
  }

  // Case 1B: `INNER` / `CROSS` — re-apply `proj_node` above the join!
  if (jt == JoinType::INNER || jt == JoinType::CROSS) {
    const std::vector<ColumnSchema> t1_schema = dj->children[0]->schema;
    const std::vector<ColumnBinding> t1_bindings = dj->children[0]->bindings;
    const std::vector<ColumnSchema> t2_schema = dj->children[1]->schema;
    const std::vector<ColumnBinding> t2_bindings = dj->children[1]->bindings;

    if (proj_node == nullptr && sub_node == nullptr) {
      auto full_cond =
          CombineTwoPredicates(std::move(pulled_pred), std::move(dj->condition));
      const JoinType out_jt =
          (full_cond != nullptr) ? JoinType::INNER : JoinType::CROSS;
      *out_plan = std::make_unique<LogicalJoin>(
          out_jt, std::move(full_cond), std::move(dj->children[0]),
          std::move(base));
      return true;
    }

    const JoinType join_jt =
        (pulled_pred != nullptr) ? JoinType::INNER : JoinType::CROSS;
    std::unique_ptr<LogicalPlanNode> joined = std::make_unique<LogicalJoin>(
        join_jt, std::move(pulled_pred), std::move(dj->children[0]),
        std::move(base));

    std::vector<std::unique_ptr<BoundExpr>> out_exprs;
    std::vector<ColumnSchema> out_schema;
    std::vector<ColumnBinding> out_bindings;
    out_exprs.reserve(t1_bindings.size() + t2_bindings.size());
    out_schema.reserve(t1_schema.size() + t2_schema.size());
    out_bindings.reserve(t1_bindings.size() + t2_bindings.size());

    for (size_t i = 0; i < t1_bindings.size(); ++i) {
      out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          t1_bindings[i], t1_schema[i].type, t1_schema[i].name));
      out_schema.push_back(t1_schema[i]);
      out_bindings.push_back(t1_bindings[i]);
    }

    if (proj_node != nullptr) {
      for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
        RewriteOuterRefsInExpr(proj_node->expressions[i], t1_map,
                               /*decrement_deeper=*/true);
        out_exprs.push_back(std::move(proj_node->expressions[i]));
        out_schema.push_back(t2_schema[i]);
        out_bindings.push_back(t2_bindings[i]);
      }
    } else {
      // Only `sub_node` wrapped `base`: pass through `base` columns under
      // `sub_node`'s original bindings.
      const auto& base_bindings = joined->children[1]->bindings;
      const auto& base_schema = joined->children[1]->schema;
      for (size_t i = 0; i < base_bindings.size(); ++i) {
        out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            base_bindings[i], base_schema[i].type, base_schema[i].name));
        out_schema.push_back(t2_schema[i]);
        out_bindings.push_back(t2_bindings[i]);
      }
    }

    std::unique_ptr<LogicalPlanNode> result =
        std::make_unique<LogicalProjection>(
            std::move(out_exprs), std::move(out_schema), std::move(joined),
            AllocateTableIndex(), std::move(out_bindings));

    if (dj->condition != nullptr) {
      result = std::make_unique<LogicalFilter>(std::move(dj->condition),
                                               std::move(result));
    }

    *out_plan = std::move(result);
    return true;
  }

  // Case 1C: `LEFT` / `SINGLE` — keep `proj_node` (and `sub_node`) BELOW the
  // join so NULL-padding on unmatched rows is 100% preserved even for constant
  // or `COALESCE` projections! Widen `proj_node` with any inner columns needed
  // by `pulled_pred`, then strip those extra columns above the join.
  if (jt == JoinType::LEFT || jt == JoinType::SINGLE) {
    const JoinType final_jt =
        (jt == JoinType::SINGLE && IsGuaranteedAtMostOneRowPlan(base.get()))
            ? JoinType::LEFT
            : jt;

    if (proj_node == nullptr && sub_node == nullptr) {
      auto full_cond =
          CombineTwoPredicates(std::move(pulled_pred), std::move(dj->condition));
      *out_plan = std::make_unique<LogicalJoin>(
          final_jt, std::move(full_cond), std::move(dj->children[0]),
          std::move(base));
      return true;
    }

    // Collect `base` bindings referenced in `pulled_pred`.
    std::unordered_set<ColumnBinding> base_binding_set(base->bindings.begin(),
                                                       base->bindings.end());
    std::unordered_map<ColumnBinding, ColumnSchema> base_schema_map;
    for (size_t i = 0; i < base->bindings.size(); ++i) {
      base_schema_map.emplace(base->bindings[i], base->schema[i]);
    }

    std::unordered_set<ColumnBinding> pulled_refs;
    CollectReferencedBindings(pulled_pred.get(), &pulled_refs);

    std::vector<ColumnBinding> needed_base_cols;
    for (const ColumnBinding& b : base->bindings) {
      if (pulled_refs.contains(b)) {
        needed_base_cols.push_back(b);
      }
    }

    const std::vector<ColumnSchema> t1_schema = dj->children[0]->schema;
    const std::vector<ColumnBinding> t1_bindings = dj->children[0]->bindings;
    const std::vector<ColumnSchema> orig_t2_schema = dj->children[1]->schema;
    const std::vector<ColumnBinding> orig_t2_bindings =
        dj->children[1]->bindings;

    std::unordered_map<ColumnBinding, ColumnRefTemplate> inner_remap;
    bool added_extra_cols = false;

    std::unique_ptr<LogicalPlanNode> right_below;
    if (proj_node != nullptr) {
      std::vector<std::unique_ptr<BoundExpr>> new_exprs;
      std::vector<ColumnSchema> new_schema = proj_node->schema;
      std::vector<ColumnBinding> new_bindings = proj_node->bindings;
      new_exprs.reserve(proj_node->expressions.size() + needed_base_cols.size());

      // Check which `needed_base_cols` are already directly exposed by `proj`.
      std::unordered_map<ColumnBinding, size_t> direct_exposed_pos;
      for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
        RewriteOuterRefsInExprImpl(proj_node->expressions[i], /*target_depth=*/1,
                                   /*corr_map=*/nullptr,
                                   /*decrement_deeper=*/true);
        if (proj_node->expressions[i] != nullptr &&
            proj_node->expressions[i]->kind == BoundExprKind::COLUMN_REF) {
          const auto& cr = static_cast<const BoundColumnRefExpr&>(
              *proj_node->expressions[i]);
          direct_exposed_pos.try_emplace(cr.binding, i);
        }
        new_exprs.push_back(std::move(proj_node->expressions[i]));
      }

      const uint64_t extra_tbl = AllocateTableIndex();
      uint32_t next_extra = 0;
      for (const ColumnBinding& b : needed_base_cols) {
        const auto pos_it = direct_exposed_pos.find(b);
        if (pos_it != direct_exposed_pos.end()) {
          const size_t idx = pos_it->second;
          const ColumnBinding exposed_b =
              (sub_node != nullptr) ? sub_node->bindings[idx]
                                    : proj_node->bindings[idx];
          const ColumnSchema& exposed_s =
              (sub_node != nullptr) ? sub_node->schema[idx]
                                    : proj_node->schema[idx];
          inner_remap.emplace(
              b, ColumnRefTemplate{exposed_b, exposed_s.type, exposed_s.name});
        } else {
          const ColumnSchema& bs = base_schema_map.at(b);
          const ColumnBinding extra_b{extra_tbl, next_extra++};
          new_exprs.push_back(
              std::make_unique<BoundColumnRefExpr>(b, bs.type, bs.name));
          new_schema.push_back(bs);
          new_bindings.push_back(extra_b);
          inner_remap.emplace(b,
                              ColumnRefTemplate{extra_b, bs.type, bs.name});
          added_extra_cols = true;
        }
      }

      right_below = std::make_unique<LogicalProjection>(
          std::move(new_exprs), std::move(new_schema), std::move(base),
          proj_node->table_index, std::move(new_bindings));

      if (sub_node != nullptr) {
        std::vector<ColumnSchema> sub_schema = sub_node->schema;
        std::vector<ColumnBinding> sub_bindings = sub_node->bindings;
        for (size_t i = sub_node->bindings.size();
             i < right_below->bindings.size(); ++i) {
          sub_schema.push_back(right_below->schema[i]);
          sub_bindings.push_back(right_below->bindings[i]);
        }
        right_below = std::make_unique<LogicalSubquery>(
            std::move(sub_node->alias), std::move(sub_schema),
            std::move(right_below), sub_node->table_index,
            std::move(sub_bindings));
      }
    } else {
      // Only `sub_node` wrapped `base`: `sub_node->bindings[i]` aligns 1:1
      // with `base->bindings[i]`.
      for (size_t i = 0; i < base->bindings.size(); ++i) {
        inner_remap.emplace(
            base->bindings[i],
            ColumnRefTemplate{sub_node->bindings[i], sub_node->schema[i].type,
                              sub_node->schema[i].name});
      }
      right_below = std::make_unique<LogicalSubquery>(
          std::move(sub_node->alias), sub_node->schema, std::move(base),
          sub_node->table_index, sub_node->bindings);
    }

    RewriteLocalColumnRefs(pulled_pred, inner_remap);
    auto full_cond =
        CombineTwoPredicates(std::move(pulled_pred), std::move(dj->condition));

    std::unique_ptr<LogicalPlanNode> joined = std::make_unique<LogicalJoin>(
        final_jt, std::move(full_cond), std::move(dj->children[0]),
        std::move(right_below));

    if (added_extra_cols) {
      std::vector<ColumnSchema> keep_schema = t1_schema;
      keep_schema.insert(keep_schema.end(), orig_t2_schema.begin(),
                         orig_t2_schema.end());
      std::vector<ColumnBinding> keep_bindings = t1_bindings;
      keep_bindings.insert(keep_bindings.end(), orig_t2_bindings.begin(),
                           orig_t2_bindings.end());
      joined = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                            keep_bindings);
    }

    *out_plan = std::move(joined);
    return true;
  }

  return false;
}

// Checks whether a `LogicalDependentJoin(left, right)` can be eliminated
// without mutating `left` or `right` (used by Phase A so un-unnestable
// expression subqueries stay cleanly on `SubqueryExecutor`).
[[nodiscard]] bool CanUnnestDependentJoin(const LogicalDependentJoin& dj) {
  const LogicalPlanNode* t1 = dj.children[0].get();
  const LogicalPlanNode* t2 = dj.children[1].get();
  if (t1 == nullptr || t2 == nullptr) {
    return false;
  }

  const std::vector<ColumnBinding> corr =
      CollectOrderedOuterBindingsAtDepth(t2, /*target_depth=*/1);
  if (corr.empty()) {
    return true;
  }

  std::unordered_set<ColumnBinding> t1_set(t1->bindings.begin(),
                                           t1->bindings.end());
  for (const ColumnBinding& b : corr) {
    if (!t1_set.contains(b)) {
      return false;
    }
  }

  if (CanPushDependentJoin(t2, /*widened_ctes=*/{})) {
    return true;
  }

  // Even if `t2` contains an operator outside `CanPushDependentJoin` below a
  // `LogicalFilter` (e.g. an uncorrelated `TableFunc`), Case 1 Fast Path can
  // still unnest it as long as correlation is restricted to top-level filters.
  const LogicalPlanNode* cur = t2;
  if (cur->kind == LogicalPlanKind::SUBQUERY && !cur->children.empty()) {
    cur = cur->children[0].get();
  }
  if (cur != nullptr && cur->kind == LogicalPlanKind::PROJECTION &&
      !cur->children.empty()) {
    const auto* proj = static_cast<const LogicalProjection*>(cur);
    const bool proj_has_d1 = std::any_of(
        proj->expressions.begin(), proj->expressions.end(),
        [](const std::unique_ptr<BoundExpr>& e) {
          return ExprHasOuterRefAtDepth(e.get(), /*target_depth=*/1);
        });
    if (proj_has_d1 && dj.join_type != JoinType::INNER &&
        dj.join_type != JoinType::CROSS) {
      return false;
    }
    cur = cur->children[0].get();
  }
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER &&
         !cur->children.empty()) {
    cur = cur->children[0].get();
  }
  return cur != nullptr && !PlanHasOuterRefAtDepth(cur, /*target_depth=*/1);
}

// Phase B entry point: eliminates `dj` into standard relational joins (and
// optional `LogicalCteAnchor` + domain `D`), or returns `dj` untouched when
// `!CanPushDependentJoin` (so un-unnestable `LATERAL` lowers to
// `PhysicalDependentJoinNode`).
std::unique_ptr<LogicalPlanNode> UnnestDependentJoin(
    std::unique_ptr<LogicalDependentJoin> dj) {
  if (dj == nullptr || dj->children.size() < 2 || dj->children[0] == nullptr ||
      dj->children[1] == nullptr) {
    return dj;
  }

  // Recompute exact depth-1 correlated bindings from `T2` after bottom-up
  // child decorrelation.
  const std::vector<ColumnBinding> corr =
      CollectOrderedOuterBindingsAtDepth(dj->children[1].get(),
                                         /*target_depth=*/1);
  dj->correlated_bindings = corr;

  // Case 0: Zero depth-1 references to `T1` -> direct `LogicalJoin`.
  if (corr.empty()) {
    DecrementOuterDepthsInPlan(dj->children[1].get(), /*min_depth=*/2);

    JoinType final_jt = dj->join_type;
    if (final_jt == JoinType::SINGLE &&
        IsGuaranteedAtMostOneRowPlan(dj->children[1].get())) {
      final_jt = JoinType::LEFT;
    } else if (final_jt == JoinType::INNER && dj->condition == nullptr) {
      final_jt = JoinType::CROSS;
    }

    return std::make_unique<LogicalJoin>(
        final_jt, std::move(dj->condition), std::move(dj->children[0]),
        std::move(dj->children[1]), dj->mark_binding,
        std::move(dj->mark_col_name), std::move(dj->mark_test_expr),
        dj->mark_null_aware);
  }

  // Verify every depth-1 correlation binding exists in `T1->bindings`.
  std::unordered_map<ColumnBinding, size_t> t1_pos;
  t1_pos.reserve(dj->children[0]->bindings.size());
  for (size_t i = 0; i < dj->children[0]->bindings.size(); ++i) {
    t1_pos.emplace(dj->children[0]->bindings[i], i);
  }
  std::vector<size_t> corr_positions;
  std::vector<ColumnSchema> corr_schemas;
  corr_positions.reserve(corr.size());
  corr_schemas.reserve(corr.size());
  for (const ColumnBinding& b : corr) {
    const auto it = t1_pos.find(b);
    if (it == t1_pos.end()) {
      return dj;
    }
    corr_positions.push_back(it->second);
    corr_schemas.push_back(dj->children[0]->schema[it->second]);
  }

  // Case 1: Zero-Domain Fast Path (filter-only correlation).
  std::unique_ptr<LogicalPlanNode> fast_out;
  if (TryFastPathUnnest(dj, &fast_out)) {
    return fast_out;
  }

  // Case 2: General Neumann-Kemper Domain Unnesting (`D = DISTINCT(corr)`).
  if (!CanPushDependentJoin(dj->children[1].get(), /*widened_ctes=*/{})) {
    // Keep as `LogicalDependentJoin` -> lowers to `PhysicalDependentJoinNode`.
    return dj;
  }

  const bool t2_at_most_one_row =
      IsGuaranteedAtMostOneRowPlan(dj->children[1].get());

  const uint64_t outer_cte_id = AllocateCteId();
  const std::string outer_cte_name =
      "__decorr_outer_" + std::to_string(outer_cte_id);

  const std::vector<ColumnSchema> t1_schema = dj->children[0]->schema;
  const std::vector<ColumnBinding> t1_bindings = dj->children[0]->bindings;
  const std::vector<ColumnSchema> t2_orig_schema = dj->children[1]->schema;
  const std::vector<ColumnBinding> t2_orig_bindings = dj->children[1]->bindings;

  auto outer_scan = std::make_unique<LogicalCteScan>(
      outer_cte_id, outer_cte_name, outer_cte_name, t1_schema,
      AllocateTableIndex(), t1_bindings);

  DomainFactory make_domain = [outer_cte_id, outer_cte_name, t1_schema,
                               corr_positions, corr_schemas]() -> DomainPlan {
    const uint64_t scan_tbl = AllocateTableIndex();
    auto cte_scan = std::make_unique<LogicalCteScan>(
        outer_cte_id, outer_cte_name, outer_cte_name, t1_schema, scan_tbl);

    std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
    proj_exprs.reserve(corr_positions.size());
    for (size_t i = 0; i < corr_positions.size(); ++i) {
      const size_t pos = corr_positions[i];
      proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          ColumnBinding{scan_tbl, static_cast<uint32_t>(pos)},
          t1_schema[pos].type, t1_schema[pos].name));
    }

    auto proj = std::make_unique<LogicalProjection>(
        std::move(proj_exprs), corr_schemas, std::move(cte_scan),
        AllocateTableIndex());
    auto dist = std::make_unique<LogicalDistinct>(std::move(proj));
    std::vector<ColumnBinding> d_bindings = dist->bindings;
    return DomainPlan{std::move(dist), corr_schemas, std::move(d_bindings)};
  };

  PushedPlan pushed_t2 = PushDependentJoin(std::move(dj->children[1]),
                                           make_domain, corr, corr_schemas,
                                           /*cte_domains=*/{});

  auto equi_cond = BuildNotDistinctJoinCondition(
      corr, corr_schemas, pushed_t2.d_bindings, pushed_t2.d_schema);
  auto full_cond =
      CombineTwoPredicates(std::move(equi_cond), std::move(dj->condition));

  JoinType final_jt = dj->join_type;
  if (final_jt == JoinType::SINGLE && t2_at_most_one_row) {
    final_jt = JoinType::LEFT;
  } else if (final_jt == JoinType::CROSS) {
    final_jt = JoinType::INNER;
  }

  std::unique_ptr<LogicalPlanNode> consumer = std::make_unique<LogicalJoin>(
      final_jt, std::move(full_cond), std::move(outer_scan),
      std::move(pushed_t2.plan), dj->mark_binding, std::move(dj->mark_col_name),
      std::move(dj->mark_test_expr), dj->mark_null_aware);

  // Strip `d_bindings` for joins that expose right-side columns so output
  // schema & bindings match `LogicalDependentJoin` identically (C1).
  if (final_jt == JoinType::INNER || final_jt == JoinType::LEFT ||
      final_jt == JoinType::SINGLE) {
    std::vector<ColumnSchema> keep_schema = t1_schema;
    keep_schema.insert(keep_schema.end(), t2_orig_schema.begin(),
                       t2_orig_schema.end());
    std::vector<ColumnBinding> keep_bindings = t1_bindings;
    keep_bindings.insert(keep_bindings.end(), t2_orig_bindings.begin(),
                         t2_orig_bindings.end());
    consumer = MakeSelectBindingsProjection(std::move(consumer), keep_schema,
                                            keep_bindings);
  }

  return std::make_unique<LogicalCteAnchor>(
      outer_cte_id, outer_cte_name, /*is_recursive=*/false,
      /*producer=*/std::move(dj->children[0]),
      /*consumer=*/std::move(consumer));
}

// =============================================================================
// 5. Phase A: Expression Subquery Extraction (`Filter` & `Projection`)
// =============================================================================

std::unique_ptr<LogicalPlanNode> DecorrelateBottomUp(
    std::unique_ptr<LogicalPlanNode> plan);

// Pre-pass (M2): pushes pure `left`-only `WHERE` conjuncts into
// `LogicalDependentJoin::children[0]` BEFORE bottom-up unnesting so
// `__decorr_outer` materializes only filtered rows.
std::unique_ptr<LogicalPlanNode> PushLocalFiltersIntoDependentJoinLeft(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }

  if (plan->kind == LogicalPlanKind::FILTER && !plan->children.empty() &&
      plan->children[0] != nullptr &&
      plan->children[0]->kind == LogicalPlanKind::DEPENDENT_JOIN) {
    auto filter = std::unique_ptr<LogicalFilter>(
        static_cast<LogicalFilter*>(plan.release()));
    auto* dj = static_cast<LogicalDependentJoin*>(filter->children[0].get());

    if (dj->join_type != JoinType::RIGHT && dj->join_type != JoinType::FULL &&
        !dj->children.empty() && dj->children[0] != nullptr) {
      std::unordered_set<ColumnBinding> left_bindings(
          dj->children[0]->bindings.begin(), dj->children[0]->bindings.end());

      std::vector<std::unique_ptr<BoundExpr>> conjs;
      FlattenAndConjuncts(std::move(filter->predicate), &conjs);

      std::vector<std::unique_ptr<BoundExpr>> push_to_left;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;

      for (auto& c : conjs) {
        if (c == nullptr) {
          continue;
        }
        if (!ContainsSubqueryExpr(c.get()) &&
            !ExprHasOuterRefAtMinDepth(c.get(), /*min_depth=*/1)) {
          std::unordered_set<ColumnBinding> refs;
          CollectReferencedBindings(c.get(), &refs);
          if (!refs.empty() &&
              std::all_of(refs.begin(), refs.end(), [&](const ColumnBinding& b) {
                return left_bindings.contains(b);
              })) {
            push_to_left.push_back(std::move(c));
            continue;
          }
        }
        keep_above.push_back(std::move(c));
      }

      if (!push_to_left.empty()) {
        dj->children[0] = std::make_unique<LogicalFilter>(
            CombineAndConjuncts(std::move(push_to_left)),
            std::move(dj->children[0]));
        dj->children[0] =
            PushLocalFiltersIntoDependentJoinLeft(std::move(dj->children[0]));
      }

      if (keep_above.empty()) {
        plan = std::move(filter->children[0]);
      } else {
        filter->predicate = CombineAndConjuncts(std::move(keep_above));
        plan = std::move(filter);
      }
    } else {
      plan = std::move(filter);
    }
  }

  for (auto& child : plan->children) {
    child = PushLocalFiltersIntoDependentJoinLeft(std::move(child));
  }
  return plan;
}

[[nodiscard]] bool IsLosslessCast(const BoundCastExpr& cast) noexcept {
  if (cast.arg == nullptr) {
    return false;
  }
  const TypeId src = cast.arg->return_type.id;
  const TypeId dst = cast.return_type.id;
  if (src == dst && cast.arg->return_type == cast.return_type) {
    return true;
  }
  if (src == TypeId::SQL_NULL) {
    return true;
  }
  if (dst == TypeId::TEXT) {
    return true;
  }
  if (src == TypeId::INT4 &&
      (dst == TypeId::INT8 || dst == TypeId::FLOAT8)) {
    return true;
  }
  if (src == TypeId::INT8 && dst == TypeId::FLOAT8) {
    return true;
  }
  if (src == TypeId::DATE && dst == TypeId::TIMESTAMP) {
    return true;
  }
  return false;
}

[[nodiscard]] bool IsTotalNonFaultingScalarFunc(
    const ScalarFunction* fn) noexcept {
  if (fn == nullptr || fn->volatility == FunctionVolatility::VOLATILE) {
    return false;
  }
  const std::string_view n = fn->name;
  return n == "length" || n == "char_length" || n == "character_length" ||
         n == "octet_length" || n == "lower" || n == "upper" || n == "trim" ||
         n == "btrim" || n == "ltrim" || n == "rtrim" || n == "concat" ||
         n == "concat_ws" || n == "reverse" || n == "strpos" ||
         n == "starts_with";
}

// Like `optimizer_detail::MayRaiseRuntimeError`, except standalone bound
// `$n` parameters, lossless widening casts (e.g. `INT4 -> INT8`), and total
// non-faulting string functions (e.g. `LENGTH(text)`) cannot fault at runtime.
[[nodiscard]] bool ExprMayFaultInBuild(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      return true;
    }
    if (node.kind == BoundExprKind::CAST) {
      return !IsLosslessCast(static_cast<const BoundCastExpr&>(node));
    }
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      return !IsTotalNonFaultingScalarFunc(
          static_cast<const BoundScalarFuncExpr&>(node).func);
    }
    if (node.kind == BoundExprKind::UNARY) {
      return static_cast<const BoundUnaryExpr&>(node).op == UnaryOp::MINUS;
    }
    if (node.kind == BoundExprKind::BINARY) {
      const BinaryOp op = static_cast<const BoundBinaryExpr&>(node).op;
      return op == BinaryOp::ADD || op == BinaryOp::SUB ||
             op == BinaryOp::MUL || op == BinaryOp::DIV ||
             op == BinaryOp::MOD || op == BinaryOp::REGEX_MATCH ||
             op == BinaryOp::REGEX_NOT_MATCH ||
             op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH ||
             op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
             op == BinaryOp::JSON_EXISTS_ANY ||
             op == BinaryOp::JSON_EXISTS_ALL ||
             op == BinaryOp::JSON_DELETE_PATH;
    }
    return false;
  });
}

// Returns `true` if any expression in `sel` could execute eagerly on the Build
// side of a decorrelated join even when the outer relation `T1` (and domain
// `D`) produces 0 rows:
//   - Pure-inner (non-correlated) `WHERE` conjuncts pushed onto the base table
//   - `FROM` table functions, join `ON` clauses, or derived tables
//   - `VALUES` cells or non-constant `LIMIT`/`OFFSET`
[[nodiscard]] bool SubqueryMayRaiseInEagerBuild(const BoundSelect& sel) {
  if (sel.set_left != nullptr && SubqueryMayRaiseInEagerBuild(*sel.set_left)) {
    return true;
  }
  if (sel.set_right != nullptr &&
      SubqueryMayRaiseInEagerBuild(*sel.set_right)) {
    return true;
  }
  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->is_recursive) {
      return true;
    }
    if (cte->query != nullptr && SubqueryMayRaiseInEagerBuild(*cte->query)) {
      return true;
    }
  }
  if (TableRefHasTableFunc(sel.from_ref.get())) {
    return true;
  }
  if (sel.from_ref != nullptr) {
    bool from_faults = false;
    VisitBoundTableRefExprs(*sel.from_ref, [&](const BoundExpr& expr) -> bool {
      if (ExprMayFaultInBuild(&expr)) {
        from_faults = true;
        return false;
      }
      return true;
    });
    if (from_faults) {
      return true;
    }
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      if (ExprMayFaultInBuild(cell.get())) {
        return true;
      }
    }
  }
  if (sel.limit != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.limit.get()).has_value()) {
    return true;
  }
  if (sel.offset != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.offset.get()).has_value()) {
    return true;
  }
  if (sel.where_expr != nullptr) {
    std::vector<const BoundExpr*> where_views;
    CollectAndConjunctViews(sel.where_expr.get(), &where_views);
    for (const BoundExpr* v : where_views) {
      if (v != nullptr && !ExprHasOuterRefAtMinDepth(v, /*min_depth=*/1) &&
          ExprMayFaultInBuild(v)) {
        return true;
      }
    }
  }
  return false;
}

// Determines whether a `BoundSubqueryExpr` is eligible and fault-safe to hoist.
[[nodiscard]] bool IsHoistSafe(const BoundSubqueryExpr& sub,
                               bool in_conditional,
                               bool after_prior_filter) {
  if (sub.subquery == nullptr || sub.sub_kind == SubqueryKind::ARRAY) {
    return false;
  }

  const bool is_quantified = (sub.sub_kind == SubqueryKind::IN_SUBQUERY ||
                              sub.sub_kind == SubqueryKind::ANY_SUBQUERY ||
                              sub.sub_kind == SubqueryKind::ALL_SUBQUERY);

  if (is_quantified) {
    if (sub.test_expr == nullptr || sub.subquery->select_list.size() != 1 ||
        ContainsSubqueryExpr(sub.test_expr.get())) {
      return false;
    }
    const LogicalType lhs_type = sub.test_expr->return_type;
    if (lhs_type.id == TypeId::SQL_NULL || lhs_type.id == TypeId::INVALID) {
      return false;
    }
  } else if (sub.sub_kind == SubqueryKind::SCALAR) {
    if (sub.subquery->select_list.size() != 1) {
      return false;
    }
  }

  // Keep uncorrelated `SCALAR`, uncorrelated `EXISTS`, and constant-LHS
  // uncorrelated `IN`/`ANY`/`ALL` (e.g., `1 IN (SELECT ...)` or `WHERE id =
  // (SELECT MIN(id) FROM u)`) on the O(1) cached `InitPlan` so PK/index bounds
  // and zero-join caching are preserved.
  const bool is_uncorrelated =
      (!sub.is_correlated && sub.outer_col_bindings.empty());
  if (is_uncorrelated) {
    if (sub.sub_kind == SubqueryKind::SCALAR ||
        sub.sub_kind == SubqueryKind::EXISTS) {
      return false;
    }
    std::unordered_set<ColumnBinding> test_refs;
    CollectReferencedBindings(sub.test_expr.get(), &test_refs);
    if (test_refs.empty() &&
        !ExprHasOuterRefAtMinDepth(sub.test_expr.get(), /*min_depth=*/1)) {
      return false;
    }
  }

  // Row-level conditional branches (`CASE`, `COALESCE[1..]`, `OR[1..]`):
  // rows skipping the branch still flow into the hoisted join, so require full
  // fault-freedom AND static <=1-row guarantee for `SCALAR`.
  if (in_conditional) {
    if (is_quantified &&
        optimizer_detail::MayRaiseRuntimeError(sub.test_expr.get())) {
      return false;
    }
    if (SubqueryMayRaiseRuntimeError(*sub.subquery)) {
      return false;
    }
    if (sub.sub_kind == SubqueryKind::SCALAR &&
        !IsGuaranteedAtMostOneRow(*sub.subquery)) {
      return false;
    }
  } else {
    // Even outside `CASE`/`OR`, an outer table or prior `WHERE` filter may
    // yield 0 rows while an eager `HashJoin` Build pipeline still scans `right`:
    //   - Uncorrelated subqueries run their entire plan (including
    //     `select_list`) on the Build side.
    //   - Correlated subqueries may push pure-inner `WHERE` / `FROM` / `VALUES`
    //     expressions onto the Build side (while `select_list` / `agg->args`
    //     only run above `D JOIN` in Case 2 and receive 0 rows when `D` is
    //     empty).
    if (is_uncorrelated &&
        (SubqueryMayRaiseInEagerBuild(*sub.subquery) ||
         (is_quantified &&
          ExprMayFaultInBuild(sub.subquery->select_list[0].expr.get())))) {
      return false;
    }
    if (SubqueryMayRaiseInEagerBuild(*sub.subquery)) {
      return false;
    }
    (void)after_prior_filter;
  }

  return true;
}

// Plans, folds, and recursively decorrelates `sub.subquery` before unnesting.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> BuildDecorrelatedInnerPlan(
    const BoundSelect& subquery) {
  auto plan_res = Planner::CreateLogicalPlan(subquery);
  if (!plan_res.ok() || plan_res.value() == nullptr) {
    return nullptr;
  }
  std::unique_ptr<LogicalPlanNode> right_plan = std::move(plan_res.value());
  right_plan = FoldConstantsAndSimplifyPlan(std::move(right_plan));
  right_plan = DecorrelateBottomUp(
      PushLocalFiltersIntoDependentJoinLeft(std::move(right_plan)));
  return right_plan;
}

// Attempts to hoist `dj` and immediately unnest it. If `!CanUnnestDependentJoin`,
// restores `left` untouched and returns `false` (keeping the expression
// subquery on `SubqueryExecutor`).
[[nodiscard]] bool TryCommitDependentJoin(
    std::unique_ptr<LogicalPlanNode>* current, JoinType jt,
    std::unique_ptr<BoundExpr> cond, std::unique_ptr<LogicalPlanNode> right,
    ColumnBinding mark_binding = {}, std::string mark_col_name = "__mark",
    std::unique_ptr<BoundExpr> mark_test_expr = nullptr,
    bool mark_null_aware = false) {
  auto dj = std::make_unique<LogicalDependentJoin>(
      jt, std::vector<ColumnBinding>{}, std::move(cond), std::move(*current),
      std::move(right), mark_binding, std::move(mark_col_name),
      std::move(mark_test_expr), mark_null_aware);

  if (!CanUnnestDependentJoin(*dj)) {
    *current = std::move(dj->children[0]);
    return false;
  }

  *current = UnnestDependentJoin(std::move(dj));
  return true;
}

// Recursively walks an arbitrary expression in post-order, hoisting every
// `IsHoistSafe` `BoundSubqueryExpr` into `current` (`SCALAR -> SINGLE`,
// `EXISTS -> MARK(2VL)`, `IN/ANY -> MARK(3VL)`, `ALL -> NOT MARK(3VL)`),
// replacing hoisted subqueries with `BoundColumnRefExpr`s.
void HoistSubqueriesInExpr(std::unique_ptr<BoundExpr>& expr,
                           std::unique_ptr<LogicalPlanNode>* current,
                           bool in_conditional, bool after_prior_filter) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::GROUPING_FUNC:
      return;

    case BoundExprKind::UNARY:
      HoistSubqueriesInExpr(static_cast<BoundUnaryExpr&>(*expr).arg, current,
                            in_conditional, after_prior_filter);
      return;

    case BoundExprKind::BINARY: {
      auto& bin = static_cast<BoundBinaryExpr&>(*expr);
      HoistSubqueriesInExpr(bin.left, current, in_conditional,
                            after_prior_filter);
      HoistSubqueriesInExpr(bin.right, current, in_conditional,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::NULL_TEST:
      HoistSubqueriesInExpr(static_cast<BoundNullTestExpr&>(*expr).arg, current,
                            in_conditional, after_prior_filter);
      return;

    case BoundExprKind::CAST:
      HoistSubqueriesInExpr(static_cast<BoundCastExpr&>(*expr).arg, current,
                            in_conditional, after_prior_filter);
      return;

    case BoundExprKind::BOOL: {
      auto& b = static_cast<BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::NOT) {
        if (!b.args.empty()) {
          HoistSubqueriesInExpr(b.args[0], current, in_conditional,
                                after_prior_filter);
        }
        return;
      }
      // `AND` and `OR`: args `[1..]` are short-circuited conditional branches!
      for (size_t i = 0; i < b.args.size(); ++i) {
        const bool arg_cond = in_conditional || (i > 0);
        HoistSubqueriesInExpr(b.args[i], current, arg_cond, after_prior_filter);
      }
      return;
    }

    case BoundExprKind::CASE: {
      auto& c = static_cast<BoundCaseExpr&>(*expr);
      for (size_t i = 0; i < c.whens.size(); ++i) {
        HoistSubqueriesInExpr(c.whens[i].cond, current,
                              in_conditional || (i > 0), after_prior_filter);
        HoistSubqueriesInExpr(c.whens[i].result, current, /*in_conditional=*/true,
                              after_prior_filter);
      }
      HoistSubqueriesInExpr(c.else_expr, current, /*in_conditional=*/true,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::COALESCE: {
      auto& coal = static_cast<BoundCoalesceExpr&>(*expr);
      for (size_t i = 0; i < coal.args.size(); ++i) {
        HoistSubqueriesInExpr(coal.args[i], current, in_conditional || (i > 0),
                              after_prior_filter);
      }
      return;
    }

    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      for (auto& a : sf.args) {
        HoistSubqueriesInExpr(a, current, in_conditional, after_prior_filter);
      }
      return;
    }

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      for (auto& a : agg.args) {
        HoistSubqueriesInExpr(a, current, in_conditional, after_prior_filter);
      }
      HoistSubqueriesInExpr(agg.filter_expr, current, in_conditional,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::WINDOW: {
      auto& win = static_cast<BoundWindowExpr&>(*expr);
      for (auto& a : win.args) {
        HoistSubqueriesInExpr(a, current, in_conditional, after_prior_filter);
      }
      HoistSubqueriesInExpr(win.filter_expr, current, in_conditional,
                            after_prior_filter);
      for (auto& pb : win.partition_by) {
        HoistSubqueriesInExpr(pb, current, in_conditional, after_prior_filter);
      }
      for (BoundOrderByItem& ob : win.order_by) {
        HoistSubqueriesInExpr(ob.expr, current, in_conditional,
                              after_prior_filter);
      }
      return;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);

      // Post-order: first hoist any subqueries nested inside `sub.test_expr`.
      if (sub.test_expr != nullptr) {
        HoistSubqueriesInExpr(sub.test_expr, current, in_conditional,
                              after_prior_filter);
      }

      if (!IsHoistSafe(sub, in_conditional, after_prior_filter)) {
        return;
      }

      std::unique_ptr<LogicalPlanNode> right =
          BuildDecorrelatedInnerPlan(*sub.subquery);
      if (right == nullptr) {
        return;
      }

      if (sub.sub_kind == SubqueryKind::SCALAR) {
        if (right->schema.size() != 1 || right->bindings.size() != 1 ||
            !right->bindings[0].IsValid()) {
          return;
        }
        const ColumnBinding rhs_b = right->bindings[0];
        const ColumnSchema rhs_s = right->schema[0];

        if (!TryCommitDependentJoin(current, JoinType::SINGLE, nullptr,
                                    std::move(right))) {
          return;
        }

        expr = std::make_unique<BoundColumnRefExpr>(rhs_b, rhs_s.type,
                                                    rhs_s.name);
        return;
      }

      if (sub.sub_kind == SubqueryKind::EXISTS) {
        const ColumnBinding mark_b{AllocateTableIndex(), 0};
        if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                                    std::move(right), mark_b, "__mark", nullptr,
                                    /*mark_null_aware=*/false)) {
          return;
        }

        expr = std::make_unique<BoundColumnRefExpr>(
            mark_b, LogicalType{TypeId::BOOLEAN}, "__mark");
        return;
      }

      // `IN_SUBQUERY` / `ANY_SUBQUERY` / `ALL_SUBQUERY`:
      if (right->schema.size() != 1 || right->bindings.size() != 1 ||
          !right->bindings[0].IsValid()) {
        return;
      }

      const bool is_all = (sub.sub_kind == SubqueryKind::ALL_SUBQUERY);
      const BinaryOp test_op =
          is_all ? NegateComparisonOp(sub.compare_op)
                 : (sub.sub_kind == SubqueryKind::IN_SUBQUERY ? BinaryOp::EQ
                                                              : sub.compare_op);

      std::unique_ptr<BoundExpr> rhs_expr =
          std::make_unique<BoundColumnRefExpr>(
              right->bindings[0], right->schema[0].type, right->schema[0].name);
      if (rhs_expr->return_type != sub.test_expr->return_type) {
        rhs_expr = std::make_unique<BoundCastExpr>(
            std::move(rhs_expr), sub.test_expr->return_type);
      }
      auto mark_test = std::make_unique<BoundBinaryExpr>(
          test_op, LogicalType{TypeId::BOOLEAN}, sub.test_expr->Clone(),
          std::move(rhs_expr));

      const ColumnBinding mark_b{AllocateTableIndex(), 0};
      if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                                  std::move(right), mark_b, "__mark",
                                  std::move(mark_test),
                                  /*mark_null_aware=*/true)) {
        return;
      }

      std::unique_ptr<BoundExpr> mark_ref =
          std::make_unique<BoundColumnRefExpr>(
              mark_b, LogicalType{TypeId::BOOLEAN}, "__mark");
      if (is_all) {
        expr = std::make_unique<BoundBoolExpr>(BoolOp::NOT,
                                               std::move(mark_ref));
      } else {
        expr = std::move(mark_ref);
      }
      return;
    }
  }
}

// Attempts direct top-level `WHERE` conjunct lowering (`EXISTS -> SEMI`,
// `NOT EXISTS -> ANTI`, `x IN / op ANY -> SEMI`, `NOT (x IN / op ANY) ->
// MARK + Filter(NOT mark)`, `x op ALL -> MARK + Filter(NOT mark)`,
// `NOT (x op ALL) -> SEMI(neg_op)`).
// Returns `true` if `conj` was fully consumed into `current`.
[[nodiscard]] bool TryLowerDirectFilterConjunct(
    std::unique_ptr<BoundExpr>& conj, std::unique_ptr<LogicalPlanNode>* current,
    bool after_prior_filter) {
  bool negated = false;
  BoundSubqueryExpr* sub = nullptr;

  if (conj->kind == BoundExprKind::SUBQUERY) {
    sub = static_cast<BoundSubqueryExpr*>(conj.get());
  } else if (conj->kind == BoundExprKind::BOOL) {
    auto& b = static_cast<BoundBoolExpr&>(*conj);
    if (b.op == BoolOp::NOT && b.args.size() == 1 && b.args[0] != nullptr &&
        b.args[0]->kind == BoundExprKind::SUBQUERY) {
      negated = true;
      sub = static_cast<BoundSubqueryExpr*>(b.args[0].get());
    }
  }

  if (sub == nullptr || sub->sub_kind == SubqueryKind::SCALAR ||
      sub->sub_kind == SubqueryKind::ARRAY) {
    return false;
  }

  // First hoist any subqueries nested inside `sub->test_expr` (e.g.
  // `(SELECT ...) IN (SELECT ...)`).
  if (sub->test_expr != nullptr) {
    HoistSubqueriesInExpr(sub->test_expr, current, /*in_conditional=*/false,
                          after_prior_filter);
  }

  if (!IsHoistSafe(*sub, /*in_conditional=*/false, after_prior_filter)) {
    return false;
  }

  std::unique_ptr<LogicalPlanNode> right =
      BuildDecorrelatedInnerPlan(*sub->subquery);
  if (right == nullptr) {
    return false;
  }

  // `EXISTS` -> `SEMI`; `NOT EXISTS` -> `ANTI`.
  if (sub->sub_kind == SubqueryKind::EXISTS) {
    return TryCommitDependentJoin(
        current, negated ? JoinType::ANTI : JoinType::SEMI, nullptr,
        std::move(right));
  }

  // `IN_SUBQUERY` / `ANY_SUBQUERY` / `ALL_SUBQUERY`:
  if (right->schema.size() != 1 || right->bindings.size() != 1 ||
      !right->bindings[0].IsValid()) {
    return false;
  }

  auto make_cmp = [&](BinaryOp op) {
    std::unique_ptr<BoundExpr> rhs_expr = std::make_unique<BoundColumnRefExpr>(
        right->bindings[0], right->schema[0].type, right->schema[0].name);
    if (rhs_expr->return_type != sub->test_expr->return_type) {
      rhs_expr = std::make_unique<BoundCastExpr>(
          std::move(rhs_expr), sub->test_expr->return_type);
    }
    return std::make_unique<BoundBinaryExpr>(
        op, LogicalType{TypeId::BOOLEAN}, sub->test_expr->Clone(),
        std::move(rhs_expr));
  };

  if (sub->sub_kind == SubqueryKind::IN_SUBQUERY ||
      sub->sub_kind == SubqueryKind::ANY_SUBQUERY) {
    const BinaryOp op = (sub->sub_kind == SubqueryKind::IN_SUBQUERY)
                            ? BinaryOp::EQ
                            : sub->compare_op;
    auto cmp_expr = make_cmp(op);
    if (!negated) {
      // Positive `x IN / op ANY (sub)` in filter context -> `SEMI`.
      return TryCommitDependentJoin(current, JoinType::SEMI,
                                    std::move(cmp_expr), std::move(right));
    }

    // `NOT (x IN / op ANY (sub))` -> 3VL `MARK` + `Filter(NOT mark)`.
    const ColumnBinding mark_b{AllocateTableIndex(), 0};
    if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                                std::move(right), mark_b, "__mark",
                                std::move(cmp_expr),
                                /*mark_null_aware=*/true)) {
      return false;
    }

    auto not_mark = std::make_unique<BoundBoolExpr>(
        BoolOp::NOT, std::make_unique<BoundColumnRefExpr>(
                         mark_b, LogicalType{TypeId::BOOLEAN}, "__mark"));
    *current = std::make_unique<LogicalFilter>(std::move(not_mark),
                                               std::move(*current));
    return true;
  }

  // `ALL_SUBQUERY`:
  const BinaryOp neg_op = NegateComparisonOp(sub->compare_op);
  auto neg_cmp_expr = make_cmp(neg_op);
  if (negated) {
    // `NOT (x op ALL (sub))` in filter context <=> `x neg_op ANY (sub)` ->
    // `SEMI`.
    return TryCommitDependentJoin(current, JoinType::SEMI,
                                  std::move(neg_cmp_expr), std::move(right));
  }

  // `x op ALL (sub)` -> 3VL `MARK(neg_op)` + `Filter(NOT mark)`.
  const ColumnBinding mark_b{AllocateTableIndex(), 0};
  if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                              std::move(right), mark_b, "__mark",
                              std::move(neg_cmp_expr),
                              /*mark_null_aware=*/true)) {
    return false;
  }

  auto not_mark = std::make_unique<BoundBoolExpr>(
      BoolOp::NOT, std::make_unique<BoundColumnRefExpr>(
                       mark_b, LogicalType{TypeId::BOOLEAN}, "__mark"));
  *current = std::make_unique<LogicalFilter>(std::move(not_mark),
                                             std::move(*current));
  return true;
}

std::unique_ptr<LogicalPlanNode> ExtractFilterSubqueries(
    std::unique_ptr<LogicalFilter> filter) {
  if (filter == nullptr || filter->children.empty() ||
      filter->children[0] == nullptr || filter->predicate == nullptr) {
    return filter;
  }

  if (!ContainsSubqueryExpr(filter->predicate.get())) {
    return filter;
  }

  const std::vector<ColumnSchema> orig_schema = filter->children[0]->schema;
  const std::vector<ColumnBinding> orig_bindings =
      filter->children[0]->bindings;

  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  FlattenAndConjuncts(std::move(filter->predicate), &conjuncts);

  std::vector<std::unique_ptr<BoundExpr>> local_conjs;
  std::vector<std::unique_ptr<BoundExpr>> sub_conjs;
  for (auto& c : conjuncts) {
    if (c == nullptr) {
      continue;
    }
    if (ContainsSubqueryExpr(c.get())) {
      sub_conjs.push_back(std::move(c));
    } else {
      local_conjs.push_back(std::move(c));
    }
  }

  std::unique_ptr<LogicalPlanNode> current = std::move(filter->children[0]);
  bool has_prior_filter = false;

  // Apply ALL pure local conjuncts FIRST below any hoisted joins (preserving
  // guard predicates such as `WHERE a.x > 0 AND ...`).
  if (!local_conjs.empty()) {
    current = std::make_unique<LogicalFilter>(
        CombineAndConjuncts(std::move(local_conjs)), std::move(current));
    has_prior_filter = true;
  }

  // Process subquery conjuncts strictly left-to-right, wrapping each
  // non-direct conjunct's `LogicalFilter` immediately above its join(s) so
  // filtered rows never reach subsequent joins (C7).
  for (auto& conj : sub_conjs) {
    if (TryLowerDirectFilterConjunct(conj, &current, has_prior_filter)) {
      has_prior_filter = true;
      continue;
    }

    HoistSubqueriesInExpr(conj, &current, /*in_conditional=*/false,
                          has_prior_filter);
    current =
        std::make_unique<LogicalFilter>(std::move(conj), std::move(current));
    has_prior_filter = true;
  }

  // Restore exact original `(schema, bindings)` if temporary `MARK` / `SINGLE`
  // columns were introduced so upstream DML (`UPDATE`/`DELETE`), `UNION`, and
  // `DISTINCT` nodes never see widened schemas.
  if (current->bindings != orig_bindings) {
    current = MakeSelectBindingsProjection(std::move(current), orig_schema,
                                           orig_bindings);
  }

  return current;
}

std::unique_ptr<LogicalPlanNode> ExtractProjectionSubqueries(
    std::unique_ptr<LogicalProjection> proj) {
  if (proj == nullptr || proj->children.empty() ||
      proj->children[0] == nullptr) {
    return proj;
  }

  bool any_subquery = false;
  for (const auto& e : proj->expressions) {
    if (ContainsSubqueryExpr(e.get())) {
      any_subquery = true;
      break;
    }
  }
  if (!any_subquery) {
    return proj;
  }

  std::unique_ptr<LogicalPlanNode> current = std::move(proj->children[0]);
  for (auto& e : proj->expressions) {
    HoistSubqueriesInExpr(e, &current, /*in_conditional=*/false,
                          /*after_prior_filter=*/true);
  }
  proj->children[0] = std::move(current);
  return proj;
}

std::unique_ptr<LogicalPlanNode> DecorrelateBottomUp(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }

  for (auto& child : plan->children) {
    child = DecorrelateBottomUp(std::move(child));
  }

  if (plan->kind == LogicalPlanKind::FILTER) {
    return ExtractFilterSubqueries(std::unique_ptr<LogicalFilter>(
        static_cast<LogicalFilter*>(plan.release())));
  }

  if (plan->kind == LogicalPlanKind::PROJECTION) {
    return ExtractProjectionSubqueries(std::unique_ptr<LogicalProjection>(
        static_cast<LogicalProjection*>(plan.release())));
  }

  if (plan->kind == LogicalPlanKind::DEPENDENT_JOIN) {
    return UnnestDependentJoin(std::unique_ptr<LogicalDependentJoin>(
        static_cast<LogicalDependentJoin*>(plan.release())));
  }

  return plan;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> Optimizer::DecorrelateSubqueries(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }
  plan = PushLocalFiltersIntoDependentJoinLeft(std::move(plan));
  return DecorrelateBottomUp(std::move(plan));
}

}  // namespace rocksql
