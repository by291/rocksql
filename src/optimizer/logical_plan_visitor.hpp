#pragma once

// =============================================================================
// optimizer/logical_plan_visitor.hpp — LogicalPlanNode Visitors & Transformers
// =============================================================================
//
// Centralizes exhaustive traversal over `LogicalPlanNode` trees and their owned
// `BoundExpr` slots (matching `binder/bound_expr_visitor.hpp` conventions):
//   - `ForEachLogicalNodeExpr` / `ForEachLogicalNodeExprMut`: exhaustively
//     visits every owned `BoundExpr` directly attached to one node (enforced at
//     compile time via `-Wswitch` with no `default:` label).
//   - `VisitLogicalPlan` / `VisitLogicalPlanMut`: pre-order tree walk over
//     `node` and `node.children`, supporting `void`, `bool`, or `VisitControl`
//     callbacks.
//   - `AnyLogicalPlanNode`: short-circuiting predicate over a logical subtree.
//   - `TransformLogicalPlanBottomUp`: bottom-up recursive tree rewriter.
// =============================================================================

#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql {

// Exhaustively visits every owned `std::unique_ptr<BoundExpr>` slot on `node`
// (without descending into `node.children`).
template <typename Fn>
void ForEachLogicalNodeExprMut(LogicalPlanNode& node, Fn&& fn) {
  auto visit = [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr) {
      fn(slot);
    }
  };

  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
      return;

    case LogicalPlanKind::TABLE_FUNC: {
      for (auto& arg : static_cast<LogicalTableFunc&>(node).args) {
        visit(arg);
      }
      return;
    }

    case LogicalPlanKind::JSON_TABLE: {
      auto& jt = static_cast<LogicalJsonTable&>(node);
      visit(jt.context_expr);
      for (BoundJsonPassingArg& p : jt.passing) {
        visit(p.expr);
      }
      auto walk_plan = [&](auto& self, BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (BoundJsonTableColumn& col : plan->columns) {
          visit(col.on_empty_expr);
          visit(col.on_error_expr);
        }
        for (auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      return;
    }

    case LogicalPlanKind::VALUES: {
      for (auto& row : static_cast<LogicalValues&>(node).rows) {
        for (auto& cell : row) {
          visit(cell);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      visit(static_cast<LogicalFilter&>(node).predicate);
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      for (auto& expr : static_cast<LogicalProjection&>(node).expressions) {
        visit(expr);
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(node);
      visit(join.condition);
      visit(join.mark_test_expr);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(node);
      visit(dj.condition);
      visit(dj.mark_test_expr);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(node);
      for (auto& gb : agg.group_by) {
        visit(gb);
      }
      for (auto& a : agg.aggregates) {
        if (a == nullptr)
          continue;
        for (auto& arg : a->args) {
          visit(arg);
        }
        visit(a->filter_expr);
        for (auto& ob : a->order_by) {
          visit(ob.expr);
        }
      }
      return;
    }

    case LogicalPlanKind::GAPFILL: {
      auto& gf = static_cast<LogicalGapfill&>(node);
      visit(gf.width_expr);
      visit(gf.start_expr);
      visit(gf.finish_expr);
      visit(gf.origin_expr);
      visit(gf.offset_expr);
      visit(gf.timezone_expr);
      for (LogicalGapfillFillSpec& fs : gf.fill_specs) {
        visit(fs.input_expr);
      }
      return;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(node);
      for (auto& p : win.partition_by) {
        visit(p);
      }
      for (auto& ob : win.order_by) {
        visit(ob.expr);
      }
      for (auto& w : win.windows) {
        if (w == nullptr)
          continue;
        for (auto& arg : w->args) {
          visit(arg);
        }
        visit(w->filter_expr);
        for (auto& p : w->partition_by) {
          visit(p);
        }
        for (auto& ob : w->order_by) {
          visit(ob.expr);
        }
        visit(w->frame.start.offset);
        visit(w->frame.end.offset);
      }
      return;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(node);
      for (auto& p : ptn.partition_by) {
        visit(p);
      }
      for (auto& ob : ptn.order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::SORT: {
      for (auto& ob : static_cast<LogicalSort&>(node).order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::LIMIT: {
      auto& lim = static_cast<LogicalLimit&>(node);
      visit(lim.limit);
      visit(lim.offset);
      return;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      visit(static_cast<LogicalLockRows&>(node).epq_filter_predicate);
      return;
    }

    case LogicalPlanKind::INSERT: {
      auto& ins = static_cast<LogicalInsert&>(node);
      if (ins.on_conflict.has_value()) {
        for (BoundUpdateAssignment& assign : ins.on_conflict->assignments) {
          visit(assign.value);
        }
        visit(ins.on_conflict->where_expr);
      }
      for (BoundCheckConstraint& chk : ins.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(node);
      for (BoundUpdateAssignment& assign : upd.assignments) {
        visit(assign.value);
      }
      visit(upd.where_predicate);
      for (BoundCheckConstraint& chk : upd.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::DELETE: {
      visit(static_cast<LogicalDelete&>(node).where_predicate);
      return;
    }
  }
}

template <typename Fn>
void ForEachLogicalNodeExpr(const LogicalPlanNode& node, Fn&& fn) {
  auto visit = [&](const std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr) {
      fn(*slot);
    }
  };

  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
      return;

    case LogicalPlanKind::TABLE_FUNC: {
      for (const auto& arg : static_cast<const LogicalTableFunc&>(node).args) {
        visit(arg);
      }
      return;
    }

    case LogicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const LogicalJsonTable&>(node);
      visit(jt.context_expr);
      for (const BoundJsonPassingArg& p : jt.passing) {
        visit(p.expr);
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          visit(col.on_empty_expr);
          visit(col.on_error_expr);
        }
        for (const auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      return;
    }

    case LogicalPlanKind::VALUES: {
      for (const auto& row : static_cast<const LogicalValues&>(node).rows) {
        for (const auto& cell : row) {
          visit(cell);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      visit(static_cast<const LogicalFilter&>(node).predicate);
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      for (const auto& expr :
           static_cast<const LogicalProjection&>(node).expressions) {
        visit(expr);
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      visit(join.condition);
      visit(join.mark_test_expr);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      visit(dj.condition);
      visit(dj.mark_test_expr);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      for (const auto& gb : agg.group_by) {
        visit(gb);
      }
      for (const auto& a : agg.aggregates) {
        if (a == nullptr)
          continue;
        for (const auto& arg : a->args) {
          visit(arg);
        }
        visit(a->filter_expr);
        for (const auto& ob : a->order_by) {
          visit(ob.expr);
        }
      }
      return;
    }

    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(node);
      visit(gf.width_expr);
      visit(gf.start_expr);
      visit(gf.finish_expr);
      visit(gf.origin_expr);
      visit(gf.offset_expr);
      visit(gf.timezone_expr);
      for (const LogicalGapfillFillSpec& fs : gf.fill_specs) {
        visit(fs.input_expr);
      }
      return;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      for (const auto& p : win.partition_by) {
        visit(p);
      }
      for (const auto& ob : win.order_by) {
        visit(ob.expr);
      }
      for (const auto& w : win.windows) {
        if (w == nullptr)
          continue;
        for (const auto& arg : w->args) {
          visit(arg);
        }
        visit(w->filter_expr);
        for (const auto& p : w->partition_by) {
          visit(p);
        }
        for (const auto& ob : w->order_by) {
          visit(ob.expr);
        }
        visit(w->frame.start.offset);
        visit(w->frame.end.offset);
      }
      return;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      for (const auto& p : ptn.partition_by) {
        visit(p);
      }
      for (const auto& ob : ptn.order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::SORT: {
      for (const auto& ob : static_cast<const LogicalSort&>(node).order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      visit(lim.limit);
      visit(lim.offset);
      return;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      visit(static_cast<const LogicalLockRows&>(node).epq_filter_predicate);
      return;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(node);
      if (ins.on_conflict.has_value()) {
        for (const BoundUpdateAssignment& assign :
             ins.on_conflict->assignments) {
          visit(assign.value);
        }
        visit(ins.on_conflict->where_expr);
      }
      for (const BoundCheckConstraint& chk : ins.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(node);
      for (const BoundUpdateAssignment& assign : upd.assignments) {
        visit(assign.value);
      }
      visit(upd.where_predicate);
      for (const BoundCheckConstraint& chk : upd.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::DELETE: {
      visit(static_cast<const LogicalDelete&>(node).where_predicate);
      return;
    }
  }
}

// Pre-order traversal over a `LogicalPlanNode` tree. Callback `fn(const
// LogicalPlanNode&)` may return `void`, `bool` (`false` stops), or
// `VisitControl` (`CONTINUE`, `SKIP_CHILDREN`, `STOP`).
template <typename Fn>
bool VisitLogicalPlan(const LogicalPlanNode& node, Fn&& fn) {
  const VisitControl ctrl = detail::InvokeVisitControl(fn, node);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN) {
    return true;
  }
  for (const auto& child : node.children) {
    if (child != nullptr && !VisitLogicalPlan(*child, fn)) {
      return false;
    }
  }
  return true;
}

// Mutable pre-order traversal over a `LogicalPlanNode` tree.
template <typename Fn>
bool VisitLogicalPlanMut(LogicalPlanNode& node, Fn&& fn) {
  const VisitControl ctrl = detail::InvokeVisitControl(fn, node);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN) {
    return true;
  }
  for (auto& child : node.children) {
    if (child != nullptr && !VisitLogicalPlanMut(*child, fn)) {
      return false;
    }
  }
  return true;
}

// Returns true iff `pred(const LogicalPlanNode&)` holds for any node in `root`.
template <typename Pred>
[[nodiscard]] bool AnyLogicalPlanNode(const LogicalPlanNode& root,
                                      Pred&& pred) {
  bool found = false;
  VisitLogicalPlan(root, [&](const LogicalPlanNode& node) -> VisitControl {
    if (pred(node)) {
      found = true;
      return VisitControl::STOP;
    }
    return VisitControl::CONTINUE;
  });
  return found;
}

// Bottom-up recursive rewriter: transforms every non-null child first, then
// invokes `fn(std::unique_ptr<LogicalPlanNode>) -> std::unique_ptr<LogicalPlanNode>`.
template <typename Fn>
[[nodiscard]] std::unique_ptr<LogicalPlanNode> TransformLogicalPlanBottomUp(
    std::unique_ptr<LogicalPlanNode> node, Fn&& fn) {
  if (node == nullptr) {
    return nullptr;
  }
  for (auto& child : node->children) {
    if (child != nullptr) {
      child = TransformLogicalPlanBottomUp(std::move(child), fn);
    }
  }
  return fn(std::move(node));
}

}  // namespace rocksql
