// =============================================================================
// optimizer/rewrites/param_substitution.cpp — Custom-Plan Parameter Substitution &
//                                    Bound Statement Table Dependency Collector
// =============================================================================
//
// Implements two complementary bound-IR passes backing `Session`'s PostgreSQL-
// style `PreparedStatement` plan cache:
//
//   1. `SubstituteParamsInBoundStatement(stmt, params)`:
//      Walks every expression and nested `BoundSelect` slot in `stmt` and
//      replaces each 1-based `BoundParamExpr` (`$n`) with a typed
//      `BoundConstantExpr` carrying `params[n - 1]`. Running this pass after
//      `Binder::BindWithParams` and before `Planner::CreateLogicalPlan` unlocks
//      full Custom Plan optimization:
//        - Constant folding & dead-branch elimination (`WHERE $1 = 1 AND ...`)
//        - Exact `IN ($1, $2)` constant range deduplication
//        - Prefix `LIKE $1` range index scan extraction (`'abc%'` -> IndexScan)
//        - Histogram / `[min, max]` range selectivity interpolation
//
//   2. `CollectBoundStatementTables(stmt)`:
//      Collects all base `TableCatalogEntry` references directly from the
//      pre-optimization `BoundStatement` (sorted & deduplicated by `table_id`).
//      Inspecting the bound tree rather than only surviving `PhysicalPlanNode`s
//      guarantees that tables pruned away by constant folding during warmup
//      still invalidate cached warmup statistics when `ANALYZE` runs on them.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Parameter Substitution Helpers
// -----------------------------------------------------------------------------

Status SubstituteInSelect(BoundSelect& sel, std::span<const Value> params);

// Substitutes every `BoundParamExpr` in `*expr_slot` and recursively descends
// into every nested `BoundSubqueryExpr::subquery` (since `TransformBoundExpr`
// intentionally stops at subquery scope boundaries).
Status SubstituteInExprSlot(std::unique_ptr<BoundExpr>& expr_slot,
                            std::span<const Value> params) {
  if (expr_slot == nullptr) {
    return Status::Ok();
  }

  Status first_err = Status::Ok();

  TransformBoundExpr(
      expr_slot, [&](std::unique_ptr<BoundExpr>& node) -> VisitControl {
        if (!first_err.ok()) {
          return VisitControl::STOP;
        }
        if (node == nullptr) {
          return VisitControl::SKIP_CHILDREN;
        }

        if (node->kind == BoundExprKind::PARAM) {
          const auto& param = static_cast<const BoundParamExpr&>(*node);

          // `BoundParamExpr::param_idx` is 1-based (`$1` -> `params[0]`).
          if (param.param_idx == 0 || param.param_idx > params.size()) {
            first_err = Status::Errorf(
                SqlState::PROTOCOL_VIOLATION,
                "parameter ${} index out of bounds (bound {} parameter(s))",
                param.param_idx, params.size());
            return VisitControl::STOP;
          }

          const Value& raw_val = params[param.param_idx - 1];

          // Preserve the bound parameter's resolved SQL type for NULL values
          // so downstream type checks and operators see exact `return_type`.
          if (raw_val.IsNull()) {
            node = std::make_unique<BoundConstantExpr>(
                Value::Null(param.return_type));
            return VisitControl::SKIP_CHILDREN;
          }

          // Mirror `EvalParam` (`expression_executor.cpp`): rescale `NUMERIC`
          // precision/scale via `CastTo` (propagating `22003` overflow cleanly)
          // and reject any other unexpected type mismatch.
          if (raw_val.Type() != param.return_type) {
            if (raw_val.Type().id == TypeId::NUMERIC &&
                param.return_type.id == TypeId::NUMERIC) {
              auto rescaled = raw_val.CastTo(param.return_type);
              if (!rescaled.ok()) {
                first_err = rescaled.status();
                return VisitControl::STOP;
              }
              node = std::make_unique<BoundConstantExpr>(
                  std::move(rescaled).value());
              return VisitControl::SKIP_CHILDREN;
            }

            first_err = Status::Errorf(
                SqlState::DATATYPE_MISMATCH,
                "parameter ${} expected type {}, got {}", param.param_idx,
                param.return_type.Name(), raw_val.Type().Name());
            return VisitControl::STOP;
          }

          node = std::make_unique<BoundConstantExpr>(raw_val);
          return VisitControl::SKIP_CHILDREN;
        }

        if (node->kind == BoundExprKind::SUBQUERY) {
          auto& sub = static_cast<BoundSubqueryExpr&>(*node);
          if (sub.subquery != nullptr) {
            Status sub_st = SubstituteInSelect(*sub.subquery, params);
            if (!sub_st.ok()) {
              first_err = std::move(sub_st);
              return VisitControl::STOP;
            }
          }
          // Return `CONTINUE` so `TransformBoundExpr` still visits
          // `sub.test_expr` in the enclosing query scope.
          return VisitControl::CONTINUE;
        }

        return VisitControl::CONTINUE;
      });

  return first_err;
}

Status SubstituteInTableRef(BoundTableRef& ref, std::span<const Value> params) {
  Status first_err = Status::Ok();
  VisitBoundTableRefExprsMut(ref, [&](std::unique_ptr<BoundExpr>& slot) {
    Status st = SubstituteInExprSlot(slot, params);
    if (!st.ok()) {
      first_err = std::move(st);
      return false;
    }
    return true;
  });
  return first_err;
}

Status SubstituteInSelect(BoundSelect& sel, std::span<const Value> params) {
  Status first_err = Status::Ok();
  VisitBoundSelectExprsMut(sel, [&](std::unique_ptr<BoundExpr>& slot) {
    Status st = SubstituteInExprSlot(slot, params);
    if (!st.ok()) {
      first_err = std::move(st);
      return false;
    }
    return true;
  });
  return first_err;
}

Status SubstituteInCtes(std::vector<std::unique_ptr<BoundCteDef>>& ctes,
                        std::span<const Value> params) {
  for (auto& cte : ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr) {
      if (Status st = SubstituteInSelect(*cte->query, params); !st.ok()) {
        return st;
      }
    }
    if (cte->anchor_query != nullptr) {
      if (Status st = SubstituteInSelect(*cte->anchor_query, params);
          !st.ok()) {
        return st;
      }
    }
    if (cte->recursive_query != nullptr) {
      if (Status st = SubstituteInSelect(*cte->recursive_query, params);
          !st.ok()) {
        return st;
      }
    }
    for (BoundOrderByItem& ob : cte->recursive_order_by) {
      if (Status st = SubstituteInExprSlot(ob.expr, params); !st.ok()) {
        return st;
      }
    }
    if (Status st = SubstituteInExprSlot(cte->recursive_limit, params);
        !st.ok()) {
      return st;
    }
    if (Status st = SubstituteInExprSlot(cte->recursive_offset, params);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status SubstituteInSelectItems(std::vector<BoundSelectItem>& items,
                               std::span<const Value> params) {
  for (BoundSelectItem& item : items) {
    if (Status st = SubstituteInExprSlot(item.expr, params); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status SubstituteInAssignments(std::vector<BoundUpdateAssignment>& assigns,
                               std::span<const Value> params) {
  for (BoundUpdateAssignment& assign : assigns) {
    if (Status st = SubstituteInExprSlot(assign.value, params); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status SubstituteInCheckConstraints(std::vector<BoundCheckConstraint>& checks,
                                    std::span<const Value> params) {
  for (BoundCheckConstraint& chk : checks) {
    if (Status st = SubstituteInExprSlot(chk.expr, params); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Bound Statement Table Dependency Collector Helpers
// -----------------------------------------------------------------------------

using TableByIdMap =
    ankerl::unordered_dense::map<uint32_t,
                                 std::shared_ptr<const TableCatalogEntry>>;
using TableIdSet = ankerl::unordered_dense::set<uint32_t>;

struct TableCollectSink {
  TableByIdMap* tables = nullptr;
  TableIdSet* func_table_ids = nullptr;
};

void RecordTable(const std::shared_ptr<const TableCatalogEntry>& tbl,
                 TableCollectSink* out) {
  if (out->tables != nullptr && tbl != nullptr) {
    out->tables->try_emplace(tbl->table_id, tbl);
  }
}

void RecordFuncTableIds(std::span<const uint32_t> tids, TableCollectSink* out) {
  if (out->func_table_ids == nullptr) {
    return;
  }
  for (uint32_t tid : tids) {
    if (tid != 0u) {
      out->func_table_ids->insert(tid);
    }
  }
}

void CollectTablesInSelect(const BoundSelect& sel, TableCollectSink* out);

void CollectTablesInExpr(const BoundExpr* expr, TableCollectSink* out) {
  if (expr == nullptr) {
    return;
  }

  VisitBoundExpr(*expr, [&](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        CollectTablesInSelect(*sub.subquery, out);
      }
    } else if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(node);
      RecordFuncTableIds(fn.referenced_table_ids, out);
    }
  });
}

void CollectTablesInTableRef(const BoundTableRef* ref, TableCollectSink* out) {
  if (ref == nullptr) {
    return;
  }

  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
      RecordTable(static_cast<const BoundBaseTableRef&>(*ref).table, out);
      return;

    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return;

    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (sub.subquery != nullptr) {
        CollectTablesInSelect(*sub.subquery, out);
      }
      return;
    }

    case BoundTableRefKind::JOIN: {
      const auto& join = static_cast<const BoundJoinRef&>(*ref);
      CollectTablesInTableRef(join.left.get(), out);
      CollectTablesInTableRef(join.right.get(), out);
      CollectTablesInExpr(join.condition.get(), out);
      return;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      RecordFuncTableIds(tf.referenced_table_ids, out);
      for (const auto& arg : tf.args) {
        CollectTablesInExpr(arg.get(), out);
      }
      return;
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(*ref);
      CollectTablesInExpr(jt.context_expr.get(), out);
      for (const BoundJsonPassingArg& p : jt.passing) {
        CollectTablesInExpr(p.expr.get(), out);
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          CollectTablesInExpr(col.on_empty_expr.get(), out);
          CollectTablesInExpr(col.on_error_expr.get(), out);
        }
        for (const auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      return;
    }
  }
}

void CollectTablesInCtes(const std::vector<std::unique_ptr<BoundCteDef>>& ctes,
                         TableCollectSink* out) {
  for (const auto& cte : ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr) {
      CollectTablesInSelect(*cte->query, out);
    }
    if (cte->anchor_query != nullptr) {
      CollectTablesInSelect(*cte->anchor_query, out);
    }
    if (cte->recursive_query != nullptr) {
      CollectTablesInSelect(*cte->recursive_query, out);
    }
    for (const BoundOrderByItem& ob : cte->recursive_order_by) {
      CollectTablesInExpr(ob.expr.get(), out);
    }
    CollectTablesInExpr(cte->recursive_limit.get(), out);
    CollectTablesInExpr(cte->recursive_offset.get(), out);
  }
}

void CollectTablesInSelect(const BoundSelect& sel, TableCollectSink* out) {
  CollectTablesInCtes(sel.ctes, out);

  if (sel.set_left != nullptr) {
    CollectTablesInSelect(*sel.set_left, out);
  }
  if (sel.set_right != nullptr) {
    CollectTablesInSelect(*sel.set_right, out);
  }

  RecordTable(sel.table, out);
  CollectTablesInTableRef(sel.from_ref.get(), out);

  // Visit every expression attached to `sel` to catch nested scalar / EXISTS /
  // IN subqueries inside `WHERE`, `SELECT`, `HAVING`, `ORDER BY`, `VALUES`,
  // `GROUP BY`, `LIMIT`, and `OFFSET`.
  VisitBoundSelectExprs(
      sel, [&](const BoundExpr& expr) { CollectTablesInExpr(&expr, out); });
}

void CollectTablesInStatement(const BoundStatement& stmt,
                              TableCollectSink* out) {
  switch (stmt.kind) {
    case BoundStmtKind::SELECT:
      CollectTablesInSelect(static_cast<const BoundSelect&>(stmt), out);
      return;

    case BoundStmtKind::INSERT: {
      const auto& ins = static_cast<const BoundInsert&>(stmt);
      CollectTablesInCtes(ins.ctes, out);
      RecordTable(ins.table, out);
      for (const auto& row : ins.rows) {
        for (const auto& cell : row) {
          CollectTablesInExpr(cell.get(), out);
        }
      }
      if (ins.source_query != nullptr) {
        CollectTablesInSelect(*ins.source_query, out);
      }
      for (const auto& expr : ins.select_col_exprs) {
        CollectTablesInExpr(expr.get(), out);
      }
      if (ins.on_conflict.has_value()) {
        for (const BoundUpdateAssignment& assign :
             ins.on_conflict->assignments) {
          CollectTablesInExpr(assign.value.get(), out);
        }
        CollectTablesInExpr(ins.on_conflict->where_expr.get(), out);
      }
      for (const BoundCheckConstraint& chk : ins.check_constraints) {
        CollectTablesInExpr(chk.expr.get(), out);
      }
      for (const BoundSelectItem& item : ins.returning_list) {
        CollectTablesInExpr(item.expr.get(), out);
      }
      return;
    }

    case BoundStmtKind::UPDATE: {
      const auto& upd = static_cast<const BoundUpdate&>(stmt);
      CollectTablesInCtes(upd.ctes, out);
      RecordTable(upd.table, out);
      CollectTablesInTableRef(upd.from_ref.get(), out);
      for (const BoundUpdateAssignment& assign : upd.assignments) {
        CollectTablesInExpr(assign.value.get(), out);
      }
      CollectTablesInExpr(upd.where_expr.get(), out);
      for (const BoundCheckConstraint& chk : upd.check_constraints) {
        CollectTablesInExpr(chk.expr.get(), out);
      }
      for (const BoundSelectItem& item : upd.returning_list) {
        CollectTablesInExpr(item.expr.get(), out);
      }
      return;
    }

    case BoundStmtKind::DELETE: {
      const auto& del = static_cast<const BoundDelete&>(stmt);
      CollectTablesInCtes(del.ctes, out);
      RecordTable(del.table, out);
      CollectTablesInTableRef(del.using_ref.get(), out);
      CollectTablesInExpr(del.where_expr.get(), out);
      for (const BoundSelectItem& item : del.returning_list) {
        CollectTablesInExpr(item.expr.get(), out);
      }
      return;
    }

    case BoundStmtKind::EXPLAIN: {
      const auto& exp = static_cast<const BoundExplain&>(stmt);
      if (exp.inner != nullptr) {
        CollectTablesInStatement(*exp.inner, out);
      }
      return;
    }

    default:
      return;
  }
}

}  // namespace

Status SubstituteParamsInBoundStatement(BoundStatement* stmt,
                                        std::span<const Value> params) {
  if (stmt == nullptr) {
    return Status::Ok();
  }

  switch (stmt->kind) {
    case BoundStmtKind::SELECT:
      return SubstituteInSelect(static_cast<BoundSelect&>(*stmt), params);

    case BoundStmtKind::INSERT: {
      auto& ins = static_cast<BoundInsert&>(*stmt);
      if (Status st = SubstituteInCtes(ins.ctes, params); !st.ok()) {
        return st;
      }
      for (auto& row : ins.rows) {
        for (auto& cell : row) {
          if (Status st = SubstituteInExprSlot(cell, params); !st.ok()) {
            return st;
          }
        }
      }
      if (ins.source_query != nullptr) {
        if (Status st = SubstituteInSelect(*ins.source_query, params);
            !st.ok()) {
          return st;
        }
      }
      for (auto& expr : ins.select_col_exprs) {
        if (Status st = SubstituteInExprSlot(expr, params); !st.ok()) {
          return st;
        }
      }
      if (ins.on_conflict.has_value()) {
        if (Status st =
                SubstituteInAssignments(ins.on_conflict->assignments, params);
            !st.ok()) {
          return st;
        }
        if (Status st =
                SubstituteInExprSlot(ins.on_conflict->where_expr, params);
            !st.ok()) {
          return st;
        }
      }
      if (Status st =
              SubstituteInCheckConstraints(ins.check_constraints, params);
          !st.ok()) {
        return st;
      }
      return SubstituteInSelectItems(ins.returning_list, params);
    }

    case BoundStmtKind::UPDATE: {
      auto& upd = static_cast<BoundUpdate&>(*stmt);
      if (Status st = SubstituteInCtes(upd.ctes, params); !st.ok()) {
        return st;
      }
      if (upd.from_ref != nullptr) {
        if (Status st = SubstituteInTableRef(*upd.from_ref, params); !st.ok()) {
          return st;
        }
      }
      if (Status st = SubstituteInAssignments(upd.assignments, params);
          !st.ok()) {
        return st;
      }
      if (Status st = SubstituteInExprSlot(upd.where_expr, params); !st.ok()) {
        return st;
      }
      if (Status st =
              SubstituteInCheckConstraints(upd.check_constraints, params);
          !st.ok()) {
        return st;
      }
      return SubstituteInSelectItems(upd.returning_list, params);
    }

    case BoundStmtKind::DELETE: {
      auto& del = static_cast<BoundDelete&>(*stmt);
      if (Status st = SubstituteInCtes(del.ctes, params); !st.ok()) {
        return st;
      }
      if (del.using_ref != nullptr) {
        if (Status st = SubstituteInTableRef(*del.using_ref, params);
            !st.ok()) {
          return st;
        }
      }
      if (Status st = SubstituteInExprSlot(del.where_expr, params); !st.ok()) {
        return st;
      }
      return SubstituteInSelectItems(del.returning_list, params);
    }

    case BoundStmtKind::EXPLAIN: {
      auto& exp = static_cast<BoundExplain&>(*stmt);
      return SubstituteParamsInBoundStatement(exp.inner.get(), params);
    }

    default:
      return Status::Ok();
  }
}

std::vector<std::shared_ptr<const TableCatalogEntry>>
CollectBoundStatementTables(const BoundStatement& stmt) {
  TableByIdMap by_id;
  TableCollectSink sink{.tables = &by_id, .func_table_ids = nullptr};
  CollectTablesInStatement(stmt, &sink);

  std::vector<std::shared_ptr<const TableCatalogEntry>> out;
  out.reserve(by_id.size());
  for (auto& [table_id, tbl] : by_id) {
    (void)table_id;
    out.push_back(std::move(tbl));
  }

  std::sort(out.begin(), out.end(),
            [](const std::shared_ptr<const TableCatalogEntry>& a,
               const std::shared_ptr<const TableCatalogEntry>& b) {
              return a->table_id < b->table_id;
            });
  return out;
}

std::vector<uint32_t> CollectBoundFunctionTableIds(const BoundStatement& stmt) {
  TableIdSet ids;
  TableCollectSink sink{.tables = nullptr, .func_table_ids = &ids};
  CollectTablesInStatement(stmt, &sink);

  std::vector<uint32_t> out(ids.begin(), ids.end());
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace rocksql
