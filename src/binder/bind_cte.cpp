// =============================================================================
// binder/bind_cte.cpp — CTE Scopes, WITH RECURSIVE, Windows & Row Locking
// =============================================================================
//
// Implements:
//   - `WITH` and `WITH RECURSIVE` AST dependency scanning, WorkTable
//     restriction checks, and `BuildLocalCteScope`.
//   - Named `WINDOW` clause inheritance & cycle validation (`ResolveNamedWindows`).
//   - `FOR UPDATE` / `FOR SHARE` row-locking clause binding (`BindLockingClauses`).
// =============================================================================

#include "binder/binder_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "parser/ast_visitor.hpp"

namespace rocksql::binder_detail {
namespace {

// -----------------------------------------------------------------------------
// WITH RECURSIVE AST Dependency Scanner & WorkTable Validation Helpers
// -----------------------------------------------------------------------------

void CollectAstUnqualifiedRefsInSelect(
    const ast::SelectStmt& sel, const std::unordered_set<std::string>& shadowed,
    std::unordered_set<std::string>* out_refs);

void CollectAstUnqualifiedRefsInExpr(
    const ast::Expr* expr, const std::unordered_set<std::string>& shadowed,
    std::unordered_set<std::string>* out_refs) {
  ast::WalkExprPreOrder(expr, [&](const ast::Expr& node) {
    if (node.kind == ast::ExprKind::SUBQUERY) {
      const auto& sub = static_cast<const ast::SubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        CollectAstUnqualifiedRefsInSelect(*sub.subquery, shadowed, out_refs);
      }
    }
  });
}

void CollectAstUnqualifiedRefsInTableExpr(
    const ast::TableExpr* node, const std::unordered_set<std::string>& shadowed,
    std::unordered_set<std::string>* out_refs) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case ast::TableExprKind::TABLE_REF: {
      const auto& tr = static_cast<const ast::TableRefExpr&>(*node).ref;
      if (tr.schema_name.empty() && !tr.table_name.empty() &&
          !shadowed.contains(tr.table_name)) {
        out_refs->insert(tr.table_name);
      }
      return;
    }

    case ast::TableExprKind::SUBQUERY: {
      const auto& sub = static_cast<const ast::SubqueryTableExpr&>(*node);
      if (sub.query != nullptr) {
        CollectAstUnqualifiedRefsInSelect(*sub.query, shadowed, out_refs);
      }
      return;
    }

    case ast::TableExprKind::TABLE_FUNC: {
      const auto& tf = static_cast<const ast::TableFuncExpr&>(*node);
      for (const auto& a : tf.args) {
        CollectAstUnqualifiedRefsInExpr(a.get(), shadowed, out_refs);
      }
      return;
    }

    case ast::TableExprKind::JSON_TABLE: {
      const auto& jt = static_cast<const ast::JsonTableExpr&>(*node);
      CollectAstUnqualifiedRefsInExpr(jt.context_expr.get(), shadowed,
                                      out_refs);
      for (const ast::JsonPassingArg& p : jt.passing) {
        CollectAstUnqualifiedRefsInExpr(p.expr.get(), shadowed, out_refs);
      }
      auto walk_cols = [&](auto& self,
                           const std::vector<ast::JsonTableColumnDef>& cols)
          -> void {
        for (const ast::JsonTableColumnDef& col : cols) {
          CollectAstUnqualifiedRefsInExpr(col.on_empty.default_expr.get(),
                                          shadowed, out_refs);
          CollectAstUnqualifiedRefsInExpr(col.on_error.default_expr.get(),
                                          shadowed, out_refs);
          self(self, col.nested_columns);
        }
      };
      walk_cols(walk_cols, jt.columns);
      return;
    }

    case ast::TableExprKind::JOIN: {
      const auto& j = static_cast<const ast::JoinTableExpr&>(*node);
      CollectAstUnqualifiedRefsInTableExpr(j.left.get(), shadowed, out_refs);
      CollectAstUnqualifiedRefsInTableExpr(j.right.get(), shadowed, out_refs);
      CollectAstUnqualifiedRefsInExpr(j.condition.get(), shadowed, out_refs);
      return;
    }
  }
}

void CollectAstUnqualifiedRefsInSelect(
    const ast::SelectStmt& sel, const std::unordered_set<std::string>& shadowed,
    std::unordered_set<std::string>* out_refs) {
  // Inner `WITH` CTE definitions shadow identically named outer CTEs.
  std::unordered_set<std::string> inner_shadowed = shadowed;
  if (!sel.ctes.empty()) {
    if (sel.with_recursive) {
      for (const ast::CteDef& c : sel.ctes) {
        inner_shadowed.insert(c.name);
      }
      for (const ast::CteDef& c : sel.ctes) {
        if (c.query != nullptr) {
          CollectAstUnqualifiedRefsInSelect(*c.query, inner_shadowed, out_refs);
        }
      }
    } else {
      for (const ast::CteDef& c : sel.ctes) {
        if (c.query != nullptr) {
          CollectAstUnqualifiedRefsInSelect(*c.query, inner_shadowed, out_refs);
        }
        inner_shadowed.insert(c.name);
      }
    }
  }

  if (sel.set_left != nullptr) {
    CollectAstUnqualifiedRefsInSelect(*sel.set_left, inner_shadowed, out_refs);
  }
  if (sel.set_right != nullptr) {
    CollectAstUnqualifiedRefsInSelect(*sel.set_right, inner_shadowed, out_refs);
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      CollectAstUnqualifiedRefsInExpr(cell.get(), inner_shadowed, out_refs);
    }
  }

  if (sel.from_expr != nullptr) {
    CollectAstUnqualifiedRefsInTableExpr(sel.from_expr.get(), inner_shadowed,
                                         out_refs);
  } else if (sel.from_table.has_value() &&
             sel.from_table->schema_name.empty() &&
             !sel.from_table->table_name.empty() &&
             !inner_shadowed.contains(sel.from_table->table_name)) {
    out_refs->insert(sel.from_table->table_name);
  }

  CollectAstUnqualifiedRefsInExpr(sel.where_clause.get(), inner_shadowed,
                                  out_refs);
  for (const ast::TargetEntry& t : sel.targets) {
    CollectAstUnqualifiedRefsInExpr(t.expr.get(), inner_shadowed, out_refs);
  }
  for (const auto& gb : sel.group_by) {
    CollectAstUnqualifiedRefsInExpr(gb.get(), inner_shadowed, out_refs);
  }
  std::function<void(const ast::GroupingSetItem&)> scan_gs =
      [&](const ast::GroupingSetItem& item) {
        for (const auto& e : item.exprs) {
          CollectAstUnqualifiedRefsInExpr(e.get(), inner_shadowed, out_refs);
        }
        for (const ast::GroupingSetItem& ch : item.children) {
          scan_gs(ch);
        }
      };
  for (const ast::GroupingSetItem& gs : sel.grouping_sets) {
    scan_gs(gs);
  }
  CollectAstUnqualifiedRefsInExpr(sel.having.get(), inner_shadowed, out_refs);
  for (const ast::WindowDef& wd : sel.window_clause) {
    for (const auto& p : wd.partition_by) {
      CollectAstUnqualifiedRefsInExpr(p.get(), inner_shadowed, out_refs);
    }
    for (const ast::OrderByItem& ob : wd.order_by) {
      CollectAstUnqualifiedRefsInExpr(ob.expr.get(), inner_shadowed, out_refs);
    }
    if (wd.frame.has_value()) {
      CollectAstUnqualifiedRefsInExpr(wd.frame->start.offset.get(),
                                      inner_shadowed, out_refs);
      CollectAstUnqualifiedRefsInExpr(wd.frame->end.offset.get(),
                                      inner_shadowed, out_refs);
    }
  }
  for (const ast::OrderByItem& ob : sel.order_by) {
    CollectAstUnqualifiedRefsInExpr(ob.expr.get(), inner_shadowed, out_refs);
  }
  CollectAstUnqualifiedRefsInExpr(sel.limit.get(), inner_shadowed, out_refs);
  CollectAstUnqualifiedRefsInExpr(sel.offset.get(), inner_shadowed, out_refs);
}

// Counts `BoundWorkTableRef` nodes referencing `cte_id` inside `ref`.
size_t CountWorkTableRefs(const BoundTableRef* ref, uint64_t cte_id) noexcept {
  if (ref == nullptr) {
    return 0;
  }
  switch (ref->kind) {
    case BoundTableRefKind::WORK_TABLE:
      return (static_cast<const BoundWorkTableRef&>(*ref).cte_id == cte_id)
                 ? 1u
                 : 0u;
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return CountWorkTableRefs(j.left.get(), cte_id) +
             CountWorkTableRefs(j.right.get(), cte_id);
    }
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::SUBQUERY:
    case BoundTableRefKind::TABLE_FUNC:
    case BoundTableRefKind::JSON_TABLE:
    case BoundTableRefKind::CTE_SCAN:
      return 0;
  }
  return 0;
}

// Binds a self-referencing recursive CTE (`WITH RECURSIVE name AS (anchor
// UNION [ALL] recursive)`), enforcing PostgreSQL `42P19` structural rules and
// `42804` anchor-driven type compatibility.
Result<std::unique_ptr<BoundCteDef>> BindRecursiveCte(
    const ast::CteDef& cte, const CatalogView& catalog, ParamBindState* params,
    const std::shared_ptr<CteScope>& cte_visible_scope,
    const BindContext* parent_ctx, uint32_t def_depth,
    ViewExpandState* view_state) {
  const ast::SelectStmt& q = *cte.query;

  // 1. Root of a recursive CTE must be `UNION` or `UNION ALL`.
  if (q.set_op != ast::SetOpKind::UNION &&
      q.set_op != ast::SetOpKind::UNION_ALL) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "recursive query \"" + cte.name +
            "\" does not have the form non-recursive-term UNION [ALL] "
            "recursive-term");
  }
  if (q.set_left == nullptr || q.set_right == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Binder: recursive UNION missing anchor or recursive branch");
  }

  // 2. Non-recursive (anchor) term MUST NOT reference the CTE itself (`42P19`).
  std::unordered_set<std::string> anchor_refs;
  CollectAstUnqualifiedRefsInSelect(*q.set_left, {}, &anchor_refs);
  if (anchor_refs.contains(cte.name)) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "recursive reference to query \"" + cte.name +
            "\" must not appear within its non-recursive term");
  }

  // 3. Recursive term cannot be a nested set operation (`UNION`/`INTERSECT`/
  //    `EXCEPT`) containing a recursive reference (`42P19`).
  if (q.set_right->set_op != ast::SetOpKind::NONE) {
    std::unordered_set<std::string> rec_refs;
    CollectAstUnqualifiedRefsInSelect(*q.set_right, {}, &rec_refs);
    if (rec_refs.contains(cte.name)) {
      return Status::Error(
          SqlState::INVALID_RECURSION,
          "recursive reference to query \"" + cte.name +
              "\" must not appear within EXCEPT, INTERSECT, or parenthesized "
              "UNION");
    }
  }

  // 4. Bind the non-recursive anchor term (strictly without `cte.name` in
  //    scope) to establish output column count, names, and anchor-driven types.
  CteScope anchor_scope = *cte_visible_scope;
  anchor_scope.entries.erase(cte.name);
  auto anchor_res =
      BindSelectNode(*q.set_left, catalog, params, &anchor_scope, parent_ctx,
                     /*fallback_col_types=*/{}, view_state);
  if (!anchor_res.ok()) {
    return anchor_res.status();
  }
  std::unique_ptr<BoundSelect> anchor_bound = std::move(anchor_res.value());

  if (view_state != nullptr && view_state->collect_deps &&
      view_state->depth == 0) {
    CollectViewSelectDeps(*anchor_bound, *view_state,
                          &view_state->cte_dep_table_cols,
                          &view_state->dep_type_ids);
  }

  auto cols_res = BuildSubqueryOutputColumns(*anchor_bound, cte.col_aliases,
                                             cte.name, /*is_cte=*/true);
  if (!cols_res.ok()) {
    return cols_res.status();
  }
  auto [rel_cols, col_names] = std::move(cols_res.value());

  const size_t ncols = rel_cols.size();
  std::vector<LogicalType> col_types;
  col_types.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    LogicalType t = rel_cols[i].type;
    // PostgreSQL normalizes bare untyped `NULL` literals in the anchor term
    // to `TEXT`, while leaving unresolved `$n` params as `SQL_NULL` so
    // `BindWithParams` reports `42P18` unless hinted.
    if (t.id == TypeId::SQL_NULL &&
        !ContainsUnresolvedParam(*anchor_bound->select_list[i].expr)) {
      t = LogicalType{TypeId::TEXT};
      anchor_bound->select_list[i].expr =
          EnsureCast(std::move(anchor_bound->select_list[i].expr), t);
    }
    col_types.push_back(t);
  }

  auto bound_cte = std::make_unique<BoundCteDef>();
  bound_cte->cte_id = AllocateCteId();
  bound_cte->name = cte.name;
  bound_cte->materialize = cte.materialize;
  bound_cte->col_names = std::move(col_names);
  bound_cte->col_types = col_types;
  bound_cte->is_recursive = true;
  bound_cte->union_all = (q.set_op == ast::SetOpKind::UNION_ALL);

  // 5. Bind the recursive term with `cte.name` registered as the active
  //    `is_work_table` entry. `ForbidWorkTablesInScope` automatically rejects
  //    illegal references inside subqueries, derived tables, local `WITH`, and
  //    nullable sides of outer joins with SQLSTATE `42P19`.
  CteScope rec_scope = *cte_visible_scope;
  rec_scope.entries[cte.name] = CteBindingEntry{
      &cte,
      bound_cte.get(),
      cte_visible_scope,
      def_depth,
      /*is_work_table=*/true,
      /*work_table_forbid_msg=*/{},
  };

  auto rec_res = BindSelectNode(*q.set_right, catalog, params, &rec_scope,
                                parent_ctx, col_types, view_state);
  if (!rec_res.ok()) {
    return rec_res.status();
  }
  std::unique_ptr<BoundSelect> rec_bound = std::move(rec_res.value());

  if (view_state != nullptr && view_state->collect_deps &&
      view_state->depth == 0) {
    CollectViewSelectDeps(*rec_bound, *view_state,
                          &view_state->cte_dep_table_cols,
                          &view_state->dep_type_ids);
  }

  // 6. Post-bind PostgreSQL `42P19` structural checks on the recursive term.
  if (CountWorkTableRefs(rec_bound->from_ref.get(), bound_cte->cte_id) > 1) {
    return Status::Error(SqlState::INVALID_RECURSION,
                         "recursive reference to query \"" + cte.name +
                             "\" must not appear more than once");
  }
  if (!rec_bound->aggregates.empty() || !rec_bound->group_by.empty() ||
      !rec_bound->grouping_sets.empty() || rec_bound->having_expr != nullptr) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "aggregate functions, GROUP BY, and HAVING are not allowed in a "
        "recursive query's recursive term");
  }
  if (!rec_bound->windows.empty()) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "window functions are not allowed in a recursive query's recursive "
        "term");
  }
  if (rec_bound->is_distinct) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "DISTINCT is not allowed in a recursive query's recursive term");
  }
  if (!rec_bound->order_by.empty()) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "ORDER BY is not allowed in a recursive query's recursive term");
  }
  if (rec_bound->limit != nullptr || rec_bound->offset != nullptr) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "LIMIT and OFFSET are not allowed in a recursive query's recursive "
        "term");
  }
  if (!rec_bound->row_locks.empty()) {
    return Status::Error(
        SqlState::INVALID_RECURSION,
        "FOR UPDATE/SHARE is not allowed in a recursive query's recursive "
        "term");
  }

  // 7. Column count (`42601`) and anchor-driven type compatibility (`42804`).
  if (rec_bound->select_list.size() != ncols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "each UNION query must have the same number of columns");
  }

  for (size_t i = 0; i < ncols; ++i) {
    const LogicalType& anchor_t = col_types[i];
    const LogicalType rec_t = rec_bound->select_list[i].expr->return_type;

    if (rec_t.id == TypeId::SQL_NULL) {
      // Propagate anchor type into unhinted `$n` params BEFORE inserting cast
      // so `BindWithParams` converges without failing `42P18`.
      PropagateParamType(rec_bound->select_list[i].expr.get(), anchor_t, params,
                         /*allow_widen=*/true);
      rec_bound->select_list[i].expr =
          EnsureCast(std::move(rec_bound->select_list[i].expr), anchor_t);
      continue;
    }

    if (!bound_cte->union_all && anchor_t.id != TypeId::SQL_NULL &&
        !anchor_t.IsHashable()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "could not identify an equality operator for type " +
              anchor_t.Name());
    }

    if (rec_t == anchor_t) {
      continue;
    }

    // Special-case `NUMERIC`: `CommonSuperType(INT4, NUMERIC(10, 2))` widens
    // precision to `NUMERIC(12, 2) != NUMERIC(10, 2)`, so accept exact integer
    // / numeric recursive expressions via `EnsureCast(..., anchor_t)` while
    // rejecting `FLOAT8` and non-numeric types with `42804`.
    if (anchor_t.id == TypeId::NUMERIC) {
      if (rec_t.id == TypeId::INT4 || rec_t.id == TypeId::INT8 ||
          rec_t.id == TypeId::NUMERIC) {
        rec_bound->select_list[i].expr =
            EnsureCast(std::move(rec_bound->select_list[i].expr), anchor_t);
        continue;
      }
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "recursive query \"{}\" column {} has type {} in non-recursive term "
          "but type {} overall",
          cte.name, i + 1, anchor_t.Name(), rec_t.Name());
    }

    const LogicalType super_t = CommonSuperType(anchor_t, rec_t);
    if (super_t == anchor_t) {
      rec_bound->select_list[i].expr =
          EnsureCast(std::move(rec_bound->select_list[i].expr), anchor_t);
      continue;
    }

    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "recursive query \"{}\" column {} has type {} in non-recursive term "
        "but type {} overall",
        cte.name, i + 1, anchor_t.Name(), rec_t.Name());
  }

  // 8. Bind any outer `ORDER BY` / `LIMIT` / `OFFSET` attached directly to
  //    the recursive `UNION` AST node (referencing `recursive_output_table_index`).
  bound_cte->recursive_output_table_index = AllocateTableIndex();
  if (!q.order_by.empty() || q.limit != nullptr || q.offset != nullptr) {
    BoundSelect shell;
    shell.output_table_index = bound_cte->recursive_output_table_index;
    shell.select_list.reserve(ncols);
    for (size_t i = 0; i < ncols; ++i) {
      shell.select_list.push_back(BoundSelectItem{
          bound_cte->col_names[i],
          std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{shell.output_table_index, static_cast<uint32_t>(i)},
              col_types[i], bound_cte->col_names[i]),
      });
    }

    // Use `anchor_scope` (which strips `cte.name`) so an identically named
    // outer CTE cannot leak into `ORDER BY` / `LIMIT` / `OFFSET` subqueries
    // attached to the inner recursive `UNION` AST node.
    BindContext outer_ctx;
    outer_ctx.params = params;
    outer_ctx.parent = parent_ctx;
    outer_ctx.cte_scope = &anchor_scope;
    outer_ctx.catalog = catalog;
    outer_ctx.view_expand_state = view_state;

    if (Status st = BindSetOrderAndLimit(q, outer_ctx, &shell); !st.ok()) {
      return st;
    }
    bound_cte->recursive_order_by = std::move(shell.order_by);
    bound_cte->recursive_limit = std::move(shell.limit);
    bound_cte->recursive_offset = std::move(shell.offset);
  }

  bound_cte->contains_volatile = ContainsVolatileSelect(*anchor_bound) ||
                                 ContainsVolatileSelect(*rec_bound);
  bound_cte->anchor_query = std::move(anchor_bound);
  bound_cte->recursive_query = std::move(rec_bound);
  return bound_cte;
}

// -----------------------------------------------------------------------------
// Row Locking Clause (`FOR UPDATE / FOR SHARE`) Validation & Binding
// -----------------------------------------------------------------------------

struct FromLockLeaf {
  std::string effective_name;
  bool is_base_table = false;
  bool is_nullable_outer_side = false;
  const BoundBaseTableRef* base_ref = nullptr;
};

// Recursively collects every leaf relation in `ref`, tracking whether each leaf
// sits on the nullable side of any enclosing outer join (`LEFT` marks right
// subtree nullable, `RIGHT` marks left subtree nullable, `FULL` marks both).
// PostgreSQL rejects locking nullable-side rows because NULL-padded tuples have
// no underlying storage row key to lock.
void CollectFromLockLeaves(const BoundTableRef& ref,
                           bool is_nullable_outer_side,
                           std::vector<FromLockLeaf>* out) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& b = static_cast<const BoundBaseTableRef&>(ref);
      std::string eff =
          !b.alias.empty()
              ? b.alias
              : (b.table != nullptr ? b.table->table_name : std::string{});
      out->push_back(FromLockLeaf{
          std::move(eff),
          /*is_base_table=*/true,
          is_nullable_outer_side,
          &b,
      });
      return;
    }

    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& v = static_cast<const BoundVirtualTableRef&>(ref);
      std::string eff = !v.alias.empty() ? v.alias : v.table_name;
      out->push_back(FromLockLeaf{
          std::move(eff),
          /*is_base_table=*/false,
          is_nullable_outer_side,
          nullptr,
      });
      return;
    }

    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(ref);
      out->push_back(FromLockLeaf{
          s.alias,
          /*is_base_table=*/false,
          is_nullable_outer_side,
          nullptr,
      });
      return;
    }

    case BoundTableRefKind::CTE_SCAN: {
      const auto& c = static_cast<const BoundCteScanRef&>(ref);
      out->push_back(FromLockLeaf{
          !c.alias.empty() ? c.alias : c.cte_name,
          /*is_base_table=*/false,
          is_nullable_outer_side,
          nullptr,
      });
      return;
    }

    case BoundTableRefKind::WORK_TABLE: {
      const auto& w = static_cast<const BoundWorkTableRef&>(ref);
      out->push_back(FromLockLeaf{
          !w.alias.empty() ? w.alias : w.cte_name,
          /*is_base_table=*/false,
          is_nullable_outer_side,
          nullptr,
      });
      return;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
      const std::string fn_label =
          (tf.func != nullptr) ? std::string(tf.func->name) : std::string{};
      std::string eff = !tf.alias.empty() ? tf.alias : fn_label;
      out->push_back(FromLockLeaf{
          std::move(eff),
          /*is_base_table=*/false,
          is_nullable_outer_side,
          nullptr,
      });
      return;
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(ref);
      std::string eff = !jt.alias.empty() ? jt.alias : std::string("json_table");
      out->push_back(FromLockLeaf{
          std::move(eff),
          /*is_base_table=*/false,
          is_nullable_outer_side,
          nullptr,
      });
      return;
    }

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(ref);
      const bool left_nullable =
          is_nullable_outer_side ||
          (j.join_type == JoinType::RIGHT || j.join_type == JoinType::FULL);
      const bool right_nullable =
          is_nullable_outer_side ||
          (j.join_type == JoinType::LEFT || j.join_type == JoinType::FULL);
      if (j.left != nullptr) {
        CollectFromLockLeaves(*j.left, left_nullable, out);
      }
      if (j.right != nullptr) {
        CollectFromLockLeaves(*j.right, right_nullable, out);
      }
      return;
    }
  }
}

uint8_t LockWaitPolicyRank(LockWaitPolicy policy) noexcept {
  switch (policy) {
    case LockWaitPolicy::BLOCK:
      return 0;
    case LockWaitPolicy::SKIP_LOCKED:
      return 1;
    case LockWaitPolicy::NOWAIT:
      return 2;
  }
  return 0;
}

}  // namespace

CteScope ForbidWorkTablesInScope(const CteScope& scope,
                                 std::string_view reason) {
  CteScope copy = scope;
  for (auto& [name, entry] : copy.entries) {
    if (entry.is_work_table && entry.work_table_forbid_msg.empty()) {
      entry.work_table_forbid_msg = "recursive reference to query \"" + name +
                                    "\" must not appear within " +
                                    std::string(reason);
    }
  }
  return copy;
}

uint32_t SubqueryNestingDepth(const BindContext* parent_ctx) noexcept {
  uint32_t depth = 0;
  for (const BindContext* cur = parent_ctx; cur != nullptr; cur = cur->parent) {
    ++depth;
  }
  return depth;
}

Status BuildLocalCteScope(const std::vector<ast::CteDef>& ctes,
                          bool with_recursive, const CatalogView& catalog,
                          ParamBindState* params,
                          const CteScope* outer_cte_scope,
                          const BindContext* parent_ctx, CteScope* out_scope,
                          std::vector<std::unique_ptr<BoundCteDef>>* out_ctes,
                          ViewExpandState* view_state) {
  if (outer_cte_scope != nullptr) {
    *out_scope = *outer_cte_scope;
  }
  if (ctes.empty()) {
    return Status::Ok();
  }

  const uint32_t def_depth = SubqueryNestingDepth(parent_ctx);
  const size_t n = ctes.size();

  // 1. Reject duplicate CTE names in the same `WITH` list (`42712`) and build
  //    a name -> index map for `WITH RECURSIVE` dependency resolution.
  std::unordered_map<std::string_view, size_t> name_to_idx;
  name_to_idx.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (!name_to_idx.emplace(ctes[i].name, i).second) {
      return Status::Error(
          SqlState::DUPLICATE_ALIAS,
          "WITH query name \"" + ctes[i].name + "\" specified more than once");
    }
    if (ctes[i].query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: CteDef missing query");
    }
  }

  // 2. Determine binding order:
  //    - Plain `WITH`: strict SQL definition order `[0 .. n-1]`.
  //    - `WITH RECURSIVE`: scan unqualified references to local CTE names
  //      (respecting inner `WITH` shadowing), identify self-recursive CTEs,
  //      and run Kahn's topological sort (min-heap on index to preserve SQL
  //      order for independent CTEs). Any remaining cycle is mutual recursion
  //      and fails cleanly with SQLSTATE `0A000`.
  std::vector<size_t> bind_order;
  bind_order.reserve(n);
  std::vector<bool> is_self_recursive(n, false);

  if (!with_recursive) {
    for (size_t i = 0; i < n; ++i) {
      bind_order.push_back(i);
    }
  } else {
    std::vector<std::vector<size_t>> adj(n);
    std::vector<size_t> indegree(n, 0);

    for (size_t i = 0; i < n; ++i) {
      std::unordered_set<std::string> refs;
      CollectAstUnqualifiedRefsInSelect(*ctes[i].query, {}, &refs);
      for (const std::string& ref_name : refs) {
        const auto it = name_to_idx.find(ref_name);
        if (it == name_to_idx.end()) {
          continue;
        }
        const size_t dep = it->second;
        if (dep == i) {
          is_self_recursive[i] = true;
        } else {
          adj[dep].push_back(i);
          ++indegree[i];
        }
      }
    }

    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>>
        ready;
    for (size_t i = 0; i < n; ++i) {
      if (indegree[i] == 0) {
        ready.push(i);
      }
    }

    while (!ready.empty()) {
      const size_t u = ready.top();
      ready.pop();
      bind_order.push_back(u);
      for (size_t v : adj[u]) {
        if (--indegree[v] == 0) {
          ready.push(v);
        }
      }
    }

    if (bind_order.size() < n) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "mutual recursion between WITH items is not implemented");
    }
  }

  // 3. Bind each CTE in topological order.
  for (size_t idx : bind_order) {
    const ast::CteDef& cte = ctes[idx];

    // Forbid referencing any enclosing recursive work table inside a nested
    // local `WITH` CTE definition (`42P19`), while keeping outer work-table
    // permissions intact for the enclosing query's own `FROM` clause.
    auto cte_visible_scope = std::make_shared<CteScope>(
        ForbidWorkTablesInScope(*out_scope, "a subquery"));

    if (is_self_recursive[idx]) {
      auto rec_res = BindRecursiveCte(cte, catalog, params, cte_visible_scope,
                                      parent_ctx, def_depth, view_state);
      if (!rec_res.ok()) {
        return rec_res.status();
      }
      std::unique_ptr<BoundCteDef> bound_cte = std::move(rec_res.value());
      BoundCteDef* raw_cte = bound_cte.get();
      if (out_ctes != nullptr) {
        out_ctes->push_back(std::move(bound_cte));
      }

      out_scope->entries[cte.name] = CteBindingEntry{
          &cte,
          raw_cte,
          std::move(cte_visible_scope),
          def_depth,
          /*is_work_table=*/false,
          /*work_table_forbid_msg=*/{},
      };
      continue;
    }

    // For explicit `AS NOT MATERIALIZED` non-recursive CTEs, the validation
    // bind below is discarded once validated because each reference freshly
    // inlines the AST. Snapshot and restore earlier CTEs' `ref_count` /
    // `referenced_in_subquery` so validation does not double-count or
    // artificially keep dead CTEs alive.
    std::vector<std::pair<uint32_t, bool>> saved_cte_usage;
    if (cte.materialize == ast::CteMaterialize::NOT_MATERIALIZED &&
        out_ctes != nullptr) {
      saved_cte_usage.reserve(out_ctes->size());
      for (const auto& prev : *out_ctes) {
        saved_cte_usage.emplace_back(prev->ref_count,
                                     prev->referenced_in_subquery);
      }
    }

    auto cte_bound_res = BindSelectNode(*cte.query, catalog, params,
                                        cte_visible_scope.get(), parent_ctx,
                                        /*fallback_col_types=*/{}, view_state);
    if (!cte_bound_res.ok()) {
      return cte_bound_res.status();
    }
    if (!saved_cte_usage.empty() && out_ctes != nullptr) {
      for (size_t i = 0; i < saved_cte_usage.size(); ++i) {
        (*out_ctes)[i]->ref_count = saved_cte_usage[i].first;
        (*out_ctes)[i]->referenced_in_subquery = saved_cte_usage[i].second;
      }
    }
    std::unique_ptr<BoundSelect> bound_query = std::move(cte_bound_res.value());

    // Record direct depth-0 column dependencies from every CTE definition
    // (including unreferenced CTEs) when binding a `CREATE VIEW` query so
    // `ALTER TABLE DROP/RENAME/TYPE COLUMN` cannot break stored CTE SQL.
    if (view_state != nullptr && view_state->collect_deps &&
        view_state->depth == 0) {
      CollectViewSelectDeps(*bound_query, *view_state,
                            &view_state->cte_dep_table_cols,
                            &view_state->dep_type_ids);
    }

    auto cols_res = BuildSubqueryOutputColumns(*bound_query, cte.col_aliases,
                                               cte.name, /*is_cte=*/true);
    if (!cols_res.ok()) {
      return cols_res.status();
    }
    auto [rel_cols, col_names] = std::move(cols_res.value());

    auto bound_cte = std::make_unique<BoundCteDef>();
    bound_cte->cte_id = AllocateCteId();
    bound_cte->name = cte.name;
    bound_cte->materialize = cte.materialize;
    bound_cte->col_names = std::move(col_names);
    bound_cte->col_types.reserve(rel_cols.size());
    for (const BoundRelationColumn& col : rel_cols) {
      bound_cte->col_types.push_back(col.type);
    }
    bound_cte->contains_volatile = ContainsVolatileSelect(*bound_query);
    bound_cte->query = std::move(bound_query);

    BoundCteDef* raw_cte = bound_cte.get();
    if (out_ctes != nullptr) {
      out_ctes->push_back(std::move(bound_cte));
    }

    out_scope->entries[cte.name] = CteBindingEntry{
        &cte,
        raw_cte,
        std::move(cte_visible_scope),
        def_depth,
        /*is_work_table=*/false,
        /*work_table_forbid_msg=*/{},
    };
  }
  return Status::Ok();
}

Status BindLockingClauses(const std::vector<ast::LockingClause>& clauses,
                          const BoundSelect& bound, bool has_window_clause,
                          std::vector<BoundRowLockTarget>* out_targets) {
  if (!bound.group_by.empty() || !bound.grouping_sets.empty() ||
      !bound.aggregates.empty() || !bound.grouping_funcs.empty() ||
      bound.gapfill_spec.has_value() || !bound.windows.empty() ||
      has_window_clause ||
      bound.having_expr != nullptr || bound.is_distinct ||
      bound.set_op != ast::SetOpKind::NONE) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "FOR UPDATE/SHARE is not allowed with GROUP BY, HAVING, DISTINCT, "
        "aggregates, window functions, or set operations");
  }

  if (bound.from_ref == nullptr) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "FOR UPDATE/SHARE is not allowed without a FROM clause");
  }

  std::vector<FromLockLeaf> leaves;
  CollectFromLockLeaves(*bound.from_ref, /*is_nullable_outer_side=*/false,
                        &leaves);

  // Deduplicate multiple locking clauses targeting the same base table
  // (`table_index`): keep the stronger `RowLockMode` (`EXCLUSIVE > SHARE`) and
  // the strictest `LockWaitPolicy` (`NOWAIT > SKIP_LOCKED > BLOCK`).
  auto add_or_merge_target = [&](const BoundBaseTableRef& base_ref,
                                 RowLockMode mode, LockWaitPolicy wait_policy) {
    for (BoundRowLockTarget& existing : *out_targets) {
      if (existing.table_index == base_ref.table_index) {
        if (static_cast<uint8_t>(mode) > static_cast<uint8_t>(existing.mode)) {
          existing.mode = mode;
        }
        if (LockWaitPolicyRank(wait_policy) >
            LockWaitPolicyRank(existing.wait_policy)) {
          existing.wait_policy = wait_policy;
        }
        return;
      }
    }
    out_targets->push_back(BoundRowLockTarget{
        base_ref.table,
        mode,
        wait_policy,
        base_ref.table_index,
    });
  };

  for (const ast::LockingClause& clause : clauses) {
    if (clause.locked_rels.empty()) {
      for (const FromLockLeaf& leaf : leaves) {
        if (!leaf.is_base_table) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "FOR UPDATE/SHARE cannot be applied to non-table relation \"" +
                  leaf.effective_name + "\"");
        }
        if (leaf.is_nullable_outer_side) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "FOR UPDATE/SHARE cannot be applied to the nullable side of an "
              "outer join");
        }
        if (leaf.base_ref != nullptr && leaf.base_ref->table != nullptr &&
            leaf.base_ref->table->EffectiveColumnarMode() ==
                ColumnarStorageMode::APPEND_ONLY) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "FOR UPDATE/SHARE is not supported on append_only (USING pax) "
              "tables");
        }
      }
      for (const FromLockLeaf& leaf : leaves) {
        add_or_merge_target(*leaf.base_ref, clause.mode, clause.wait_policy);
      }
      continue;
    }

    for (const std::string& rel_name : clause.locked_rels) {
      std::vector<const FromLockLeaf*> matches;
      for (const FromLockLeaf& leaf : leaves) {
        if (leaf.effective_name == rel_name) {
          matches.push_back(&leaf);
        }
      }

      if (matches.empty()) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + rel_name +
                "\" in FOR UPDATE/SHARE clause not found in FROM clause");
      }
      if (matches.size() > 1) {
        return Status::Error(SqlState::AMBIGUOUS_COLUMN,
                             "relation reference \"" + rel_name +
                                 "\" in FOR UPDATE/SHARE clause is ambiguous");
      }

      const FromLockLeaf& leaf = *matches[0];
      if (!leaf.is_base_table) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "FOR UPDATE/SHARE cannot be applied to non-table relation \"" +
                rel_name + "\"");
      }
      if (leaf.is_nullable_outer_side) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "FOR UPDATE/SHARE cannot be applied to the nullable side of an "
            "outer join");
      }
      if (leaf.base_ref != nullptr && leaf.base_ref->table != nullptr &&
          leaf.base_ref->table->EffectiveColumnarMode() ==
              ColumnarStorageMode::APPEND_ONLY) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "FOR UPDATE/SHARE is not supported on append_only (USING pax) "
            "tables");
      }

      add_or_merge_target(*leaf.base_ref, clause.mode, clause.wait_policy);
    }
  }

  return Status::Ok();
}

// Resolves named `WINDOW w1 AS (...), w2 AS (w1 ...)` definitions into a flat
// non-owning lookup map, rejecting duplicate names (`42P20`), unknown
// references (`42704`), inheritance cycles (`42P20`), and illegal overrides
// (`42P20`).
Result<std::unordered_map<std::string, ResolvedWindowSpec>> ResolveNamedWindows(
    const std::vector<ast::WindowDef>& raw_windows) {
  std::unordered_map<std::string, const ast::WindowDef*> by_name;
  for (const ast::WindowDef& wd : raw_windows) {
    if (wd.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "WINDOW clause entry missing window name");
    }
    if (!by_name.emplace(wd.name, &wd).second) {
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "window \"" + wd.name + "\" is already defined");
    }
  }

  std::unordered_map<std::string, ResolvedWindowSpec> resolved;
  std::unordered_set<std::string> visiting;

  std::function<Result<ResolvedWindowSpec>(const std::string&)> resolve_one =
      [&](const std::string& name) -> Result<ResolvedWindowSpec> {
    if (auto it = resolved.find(name); it != resolved.end()) {
      return it->second;
    }
    auto raw_it = by_name.find(name);
    if (raw_it == by_name.end()) {
      return Status::Error(SqlState::UNDEFINED_OBJECT,
                           "window \"" + name + "\" does not exist");
    }
    if (!visiting.insert(name).second) {
      return Status::Error(
          SqlState::WINDOWING_ERROR,
          "cyclic window definition for window \"" + name + "\"");
    }

    const ast::WindowDef& raw = *raw_it->second;
    ResolvedWindowSpec flat;

    if (!raw.ref_name.empty()) {
      auto parent_res = resolve_one(raw.ref_name);
      if (!parent_res.ok()) {
        return parent_res.status();
      }
      const ResolvedWindowSpec& parent = parent_res.value();

      if (!raw.partition_by.empty()) {
        return Status::Error(
            SqlState::WINDOWING_ERROR,
            "cannot override PARTITION BY clause of window \"" + raw.ref_name +
                "\"");
      }
      if (parent.order_by != nullptr && !parent.order_by->empty() &&
          !raw.order_by.empty()) {
        return Status::Error(SqlState::WINDOWING_ERROR,
                             "cannot override ORDER BY clause of window \"" +
                                 raw.ref_name + "\"");
      }
      if (parent.frame != nullptr && !parent.frame->is_default) {
        return Status::Error(SqlState::WINDOWING_ERROR,
                             "cannot copy window \"" + raw.ref_name +
                                 "\" because it has a frame clause");
      }

      flat.partition_by = parent.partition_by;
      flat.order_by = !raw.order_by.empty() ? &raw.order_by : parent.order_by;
      flat.frame = (raw.frame.has_value() && !raw.frame->is_default)
                       ? &(*raw.frame)
                       : parent.frame;
    } else {
      flat.partition_by = &raw.partition_by;
      flat.order_by = &raw.order_by;
      flat.frame = raw.frame.has_value() ? &(*raw.frame) : nullptr;
    }

    visiting.erase(name);
    resolved.emplace(name, flat);
    return flat;
  };

  for (const ast::WindowDef& wd : raw_windows) {
    auto res = resolve_one(wd.name);
    if (!res.ok()) {
      return res.status();
    }
  }
  return resolved;
}

}  // namespace rocksql::binder_detail
