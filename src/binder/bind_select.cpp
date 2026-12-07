// =============================================================================
// binder/bind_select.cpp — Relational SELECT, FROM/JOIN, CTE & Grouping Binder
// =============================================================================
//
// Implements relational binding for `SelectStmt` and `TableExpr`:
//   - Lexical `WITH` CTE scope construction (chained & shadowed CTEs)
//   - `FROM` relations: persistent `Catalog` tables, virtual `pg_catalog`
//     metadata tables, derived subqueries, registered table-valued functions,
//     and `JOIN` trees with `ON` scoping and `USING` column coalescing
//   - `UNION` / `UNION ALL` set operations and standalone `VALUES` queries
//   - PostgreSQL clause pipeline: `WHERE` -> `SELECT` (`*`/`t.*` expansion) ->
//     `GROUP BY` (ordinals/aliases) -> `HAVING` -> `ORDER BY` (ordinals/aliases)
//     -> grouped-query completeness validation -> constant `LIMIT` / `OFFSET`
// =============================================================================

#include "binder/binder_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "function/function_registry.hpp"
#include "parser/parser.hpp"

namespace rocksql::binder_detail {
namespace {

// RAII guard tracking recursive view expansion depth and active `view_id` set
// so errors or nested expansions always unwind cleanly.
struct ScopedViewRecursionGuard {
  ViewExpandState* state = nullptr;
  uint32_t view_id = 0;

  ScopedViewRecursionGuard(ViewExpandState* s, uint32_t vid)
      : state(s), view_id(vid) {
    if (state != nullptr) {
      ++state->depth;
      state->active_view_ids.insert(view_id);
    }
  }
  ~ScopedViewRecursionGuard() {
    if (state != nullptr) {
      state->active_view_ids.erase(view_id);
      --state->depth;
    }
  }
};

// -----------------------------------------------------------------------------
// Expression Inspection & Output Naming Helpers
// -----------------------------------------------------------------------------

std::vector<BoundRelationColumn> MakeVirtualTableColumns(
    const VirtualTable* table) {
  std::vector<BoundRelationColumn> cols;
  if (table == nullptr) {
    return cols;
  }
  cols.reserve(table->columns.size());
  for (const VirtualColumnDef& col : table->columns) {
    cols.push_back(BoundRelationColumn{std::string(col.name), col.type});
  }
  return cols;
}

bool ContainsAggregate(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::AGGREGATE;
         });
}

bool ContainsWindow(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::WINDOW;
         });
}

// Returns true when a `LIMIT` / `OFFSET` expression illegally references local
// `FROM` columns, enclosing outer columns, or a correlated subquery.
// Uncorrelated scalar subqueries (e.g. `LIMIT (SELECT MAX(n) FROM cfg)`) are
// permitted because they evaluate once independently of input rows.
bool ContainsDisallowedLimitVar(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           if (node.kind == BoundExprKind::COLUMN_REF ||
               node.kind == BoundExprKind::OUTER_COLUMN_REF) {
             return true;
           }
           if (node.kind == BoundExprKind::SUBQUERY) {
             return static_cast<const BoundSubqueryExpr&>(node).is_correlated;
           }
           return false;
         });
}

bool ContainsParam(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::PARAM;
         });
}

// Returns true if `sel` (or any nested CTE / subquery expression inside `sel`)
// invokes a `FunctionVolatility::VOLATILE` scalar function such as `nextval()`,
// `random()`, `clock_timestamp()`, or `gen_random_uuid()`.
// Used to trigger PostgreSQL 12+ auto-materialization for non-recursive CTEs.
bool ContainsVolatileSelect(const BoundSelect& sel);

bool ContainsVolatileExpr(const BoundExpr& root) {
  return AnyBoundExpr(root, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      return sub.subquery != nullptr && ContainsVolatileSelect(*sub.subquery);
    }
    return false;
  });
}

bool ContainsVolatileSelect(const BoundSelect& sel) {
  bool found = false;
  VisitBoundSelectExprs(sel, [&](const BoundExpr& expr) {
    if (ContainsVolatileExpr(expr)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

// -----------------------------------------------------------------------------
// FROM Relation, Table Function & Join Binders
// -----------------------------------------------------------------------------

// Resolves effective `(name, type)` output columns for a bound derived table or
// CTE, applying optional `col_aliases` overrides and rejecting excess aliases
// with SQLSTATE `42601`.
Result<std::pair<std::vector<BoundRelationColumn>, std::vector<std::string>>>
BuildSubqueryOutputColumns(const BoundSelect& sub,
                           const std::vector<std::string>& col_aliases,
                           std::string_view rel_label, bool is_cte) {
  if (col_aliases.size() > sub.select_list.size()) {
    const std::string kind = is_cte ? "WITH query" : "table";
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        kind + " \"" + std::string(rel_label) + "\" has " +
            std::to_string(sub.select_list.size()) +
            " columns available but " + std::to_string(col_aliases.size()) +
            " columns specified");
  }

  std::vector<BoundRelationColumn> rel_cols;
  std::vector<std::string> col_names;
  rel_cols.reserve(sub.select_list.size());
  col_names.reserve(sub.select_list.size());

  for (size_t i = 0; i < sub.select_list.size(); ++i) {
    std::string name =
        (i < col_aliases.size()) ? col_aliases[i] : sub.select_list[i].name;
    rel_cols.push_back(
        BoundRelationColumn{name, sub.select_list[i].expr->return_type});
    col_names.push_back(std::move(name));
  }

  return std::pair{std::move(rel_cols), std::move(col_names)};
}

// Binds an unqualified CTE reference or derived table into a fresh
// `BoundSubqueryTableRef` with a unique `table_index` and registers its
// columns into `out_ctx`.
Result<std::unique_ptr<BoundSubqueryTableRef>> BindSubqueryRelation(
    const ast::SelectStmt& query, const std::vector<std::string>& col_aliases,
    std::string alias, std::string_view err_label, bool is_cte,
    const CatalogView& catalog, ParamBindState* params, const CteScope* scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    ViewExpandState* view_state) {
  auto sub_res = BindSelectNode(query, catalog, params, scope, parent_ctx,
                                /*fallback_col_types=*/{}, view_state);
  if (!sub_res.ok()) {
    return sub_res.status();
  }
  std::unique_ptr<BoundSelect> sub = std::move(sub_res.value());

  auto cols_res =
      BuildSubqueryOutputColumns(*sub, col_aliases, err_label, is_cte);
  if (!cols_res.ok()) {
    return cols_res.status();
  }
  auto [rel_cols, col_names] = std::move(cols_res.value());

  const uint64_t table_index = AllocateTableIndex();

  Status st = AddRelationBinding(
      out_ctx,
      TableBinding{"", "", alias, std::move(rel_cols), table_index});
  if (!st.ok()) {
    return st;
  }

  return std::make_unique<BoundSubqueryTableRef>(
      std::move(sub), std::move(alias), std::move(col_names), table_index);
}

// Binds an unqualified reference to a lexical CTE entry in `FROM`, `JOIN`, or
// the `from_table` fallback:
//   - Active recursive working table (`entry.is_work_table`): validates
//     `work_table_forbid_msg` (`42P19`) and emits `BoundWorkTableRef`.
//   - Explicit `AS NOT MATERIALIZED` non-recursive CTE: inlines a fresh
//     `BoundSubqueryTableRef` via `BindSubqueryRelation` (matching PostgreSQL
//     12+ forced-inlining semantics even across multiple references or
//     expression subqueries).
//   - Otherwise: increments `bound_cte->ref_count`, marks
//     `referenced_in_subquery` when crossing an expression-subquery boundary,
//     and emits `BoundCteScanRef` with a fresh `table_index`.
Result<std::unique_ptr<BoundTableRef>> BindCteReference(
    const CteBindingEntry& entry, const std::string& raw_table_name,
    const std::string& raw_alias, const CatalogView& catalog,
    ParamBindState* params, const BindContext* parent_ctx,
    BindContext* out_ctx, ViewExpandState* view_state) {
  std::string eff_alias = !raw_alias.empty() ? raw_alias : raw_table_name;

  if (entry.is_work_table) {
    if (!entry.work_table_forbid_msg.empty()) {
      return Status::Error(SqlState::INVALID_RECURSION,
                           entry.work_table_forbid_msg);
    }
    if (entry.bound_cte == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: recursive work table missing BoundCteDef");
    }

    const BoundCteDef& cte_def = *entry.bound_cte;
    std::vector<BoundRelationColumn> rel_cols;
    rel_cols.reserve(cte_def.col_names.size());
    for (size_t i = 0; i < cte_def.col_names.size(); ++i) {
      rel_cols.push_back(
          BoundRelationColumn{cte_def.col_names[i], cte_def.col_types[i]});
    }

    const uint64_t table_index = AllocateTableIndex();
    Status st = AddRelationBinding(
        out_ctx,
        TableBinding{"", "", eff_alias, std::move(rel_cols), table_index});
    if (!st.ok()) {
      return st;
    }

    return std::make_unique<BoundWorkTableRef>(
        cte_def.cte_id, cte_def.name, std::move(eff_alias), cte_def.col_names,
        cte_def.col_types, table_index);
  }

  if (entry.def == nullptr || entry.bound_cte == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: CteBindingEntry missing definition");
  }

  if (entry.def->materialize == ast::CteMaterialize::NOT_MATERIALIZED &&
      !entry.bound_cte->is_recursive) {
    auto sub_res = BindSubqueryRelation(
        *entry.def->query, entry.def->col_aliases, std::move(eff_alias),
        entry.def->name, /*is_cte=*/true, catalog, params,
        entry.visible_scope.get(), parent_ctx, out_ctx, view_state);
    if (!sub_res.ok()) {
      return sub_res.status();
    }
    return std::move(sub_res.value());
  }

  BoundCteDef& cte_def = *entry.bound_cte;
  ++cte_def.ref_count;
  if (SubqueryNestingDepth(parent_ctx) > entry.defined_subquery_depth) {
    cte_def.referenced_in_subquery = true;
  }

  std::vector<BoundRelationColumn> rel_cols;
  rel_cols.reserve(cte_def.col_names.size());
  for (size_t i = 0; i < cte_def.col_names.size(); ++i) {
    rel_cols.push_back(
        BoundRelationColumn{cte_def.col_names[i], cte_def.col_types[i]});
  }

  const uint64_t table_index = AllocateTableIndex();
  Status st = AddRelationBinding(
      out_ctx,
      TableBinding{"", "", eff_alias, std::move(rel_cols), table_index});
  if (!st.ok()) {
    return st;
  }

  return std::make_unique<BoundCteScanRef>(
      cte_def.cte_id, cte_def.name, std::move(eff_alias), cte_def.col_names,
      cte_def.col_types, table_index);
}

// Resolves a FROM relation reference via `CatalogView::ResolveRelation`
// (honoring `catalog`'s explicit `search_path` and `pg_catalog` ordering):
//   - Base table -> `BoundBaseTableRef`
//   - Read-only `VIEW` -> inline expansion into `BoundSubqueryTableRef` under
//     `catalog.WithSearchPath(view->created_search_path)` with isolated CTE,
//     parent,
//     and parameter scopes (`cte_scope = nullptr`, `parent_ctx = nullptr`,
//     `params = nullptr`), registering `TableBinding{schema, view_name, alias}`
//     so unaliased `SELECT s.v.*` and `SELECT s.v.col` work cleanly.
//   - Virtual `pg_catalog` relation -> `BoundVirtualTableRef`
//   - Sequence -> rejected with `42809 WRONG_OBJECT_TYPE`
Result<std::unique_ptr<BoundTableRef>> BindCatalogOrVirtualTable(
    const ast::TableRef& tr, const CatalogView& catalog, BindContext* out_ctx,
    std::shared_ptr<const TableCatalogEntry>* out_base_tbl,
    ViewExpandState* view_state) {
  const uint64_t table_index = AllocateTableIndex();

  auto bind_virtual =
      [&](const VirtualTable* vtable) -> Result<std::unique_ptr<BoundTableRef>> {
    Status st = AddRelationBinding(
        out_ctx,
        TableBinding{"pg_catalog", std::string(vtable->name), tr.alias,
                     MakeVirtualTableColumns(vtable), table_index});
    if (!st.ok()) {
      return st;
    }
    if (out_base_tbl != nullptr) {
      *out_base_tbl = nullptr;
    }
    return std::make_unique<BoundVirtualTableRef>(
        vtable, std::string(vtable->name), tr.alias, table_index);
  };

  auto rel_res = catalog.ResolveRelation(tr.schema_name, tr.table_name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();

  if (rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    const VirtualTable* vtable = LookupVirtualCatalogTable(tr.table_name);
    if (vtable == nullptr) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"pg_catalog." + tr.table_name + "\" does not exist");
    }
    return bind_virtual(vtable);
  }

  if (rel.kind == ResolvedRelationKind::TABLE && rel.table != nullptr) {
    std::shared_ptr<const TableCatalogEntry> table = rel.table;
    Status st = AddRelationBinding(
        out_ctx, TableBinding{table->schema_name, table->table_name, tr.alias,
                              MakeBaseTableColumns(*table), table_index});
    if (!st.ok()) {
      return st;
    }

    // Record direct depth-0 base tables during `CREATE [OR REPLACE] VIEW`
    // binding so `BindCreateView` can map bound column refs to `(table_id,
    // col_id)`.
    if (view_state != nullptr && view_state->collect_deps &&
        view_state->depth == 0) {
      view_state->direct_base_tables.emplace(table_index, table);
      view_state->direct_dep_table_ids.push_back(table->table_id);
    }

    std::vector<BoundCheckConstraint> bound_checks;
    if (!table->check_constraints.empty()) {
      auto checks_res =
          BindTableCheckConstraints(*table, table_index, catalog);
      if (!checks_res.ok()) {
        return checks_res.status();
      }
      bound_checks = std::move(checks_res).value();
    }

    if (out_base_tbl != nullptr) {
      *out_base_tbl = table;
    }
    return std::make_unique<BoundBaseTableRef>(
        std::move(table), tr.alias, table_index, std::move(bound_checks));
  }

  if (rel.kind == ResolvedRelationKind::VIEW && rel.view != nullptr) {
    const std::shared_ptr<const ViewCatalogEntry>& view = rel.view;

    // Ensure a local `ViewExpandState` exists even when `BindSelect` was
    // invoked directly in a unit test without going through `Binder::Bind`.
    ViewExpandState fallback_state;
    ViewExpandState* vs = (view_state != nullptr) ? view_state : &fallback_state;

    if (vs->active_view_ids.contains(view->view_id)) {
      return Status::Error(
          SqlState::INVALID_TABLE_DEFINITION,
          "infinite recursion detected in rules for relation \"" +
              view->view_name + "\"");
    }
    if (vs->depth >= ViewExpandState::kMaxDepth) {
      return Status::Error(
          SqlState::STATEMENT_TOO_COMPLEX,
          "view expansion depth limit (" +
              std::to_string(ViewExpandState::kMaxDepth) +
              ") exceeded for view \"" + view->view_name + "\"");
    }

    if (vs->collect_deps && vs->depth == 0) {
      vs->direct_dep_view_ids.push_back(view->view_id);
      vs->nested_view_table_indices.insert(table_index);
    }

    // Expand the stored view query under its creation-time `search_path` and
    // completely isolated from outer CTEs, correlated parent columns, and
    // query parameters (`$n`).
    auto parsed_res = Parser::Parse(view->query_sql);
    if (!parsed_res.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "failed to parse stored view \"" + view->view_name +
              "\": " + parsed_res.status().message());
    }
    if (parsed_res.value().size() != 1 ||
        parsed_res.value()[0]->kind != ast::StmtKind::SELECT) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "stored view \"" + view->view_name + "\" is not a SELECT query");
    }

    const auto& inner_sel =
        static_cast<const ast::SelectStmt&>(*parsed_res.value()[0]);

    std::unique_ptr<BoundSelect> bound_sub;
    {
      const CatalogView view_catalog =
          catalog.WithSearchPath(view->created_search_path);
      ScopedViewRecursionGuard rec_guard(vs, view->view_id);
      auto sub_res = BindSelectNode(inner_sel, view_catalog, /*params=*/nullptr,
                                    /*cte_scope=*/nullptr,
                                    /*parent_ctx=*/nullptr,
                                    /*fallback_col_types=*/{}, vs);
      if (!sub_res.ok()) {
        return sub_res.status();
      }
      bound_sub = std::move(sub_res.value());
    }

    if (bound_sub->select_list.size() != view->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "expanded view \"" + view->view_name +
              "\" column count diverged from catalog definition");
    }

    std::vector<BoundRelationColumn> rel_cols;
    std::vector<std::string> col_names;
    rel_cols.reserve(view->columns.size());
    col_names.reserve(view->columns.size());
    for (size_t i = 0; i < view->columns.size(); ++i) {
      // Align untyped `SQL_NULL` projections with the persisted view column
      // type (e.g., `CREATE VIEW v AS SELECT NULL AS x` persisted as `TEXT`).
      if (bound_sub->select_list[i].expr->return_type != view->columns[i].type) {
        bound_sub->select_list[i].expr = EnsureCast(
            std::move(bound_sub->select_list[i].expr), view->columns[i].type);
      }
      rel_cols.push_back(
          BoundRelationColumn{view->columns[i].name, view->columns[i].type});
      col_names.push_back(view->columns[i].name);
    }

    // Preserve `schema_name`, `view_name`, and raw `tr.alias` (empty when
    // unaliased) on `TableBinding` so `SELECT s.v.*` and `SELECT s.v.col`
    // match via `MatchesTableQualifier`.
    Status st = AddRelationBinding(
        out_ctx, TableBinding{view->schema_name, view->view_name, tr.alias,
                              std::move(rel_cols), table_index});
    if (!st.ok()) {
      return st;
    }

    if (out_base_tbl != nullptr) {
      *out_base_tbl = nullptr;
    }

    const std::string sub_alias =
        tr.alias.empty() ? view->view_name : tr.alias;
    return std::make_unique<BoundSubqueryTableRef>(
        std::move(bound_sub), sub_alias, std::move(col_names), table_index);
  }

  if (rel.kind == ResolvedRelationKind::SEQUENCE) {
    return Status::Error(
        SqlState::WRONG_OBJECT_TYPE,
        "cannot select from sequence \"" + tr.table_name + "\"");
  }

  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "relation \"" +
          (tr.schema_name.empty()
               ? tr.table_name
               : (tr.schema_name + "." + tr.table_name)) +
          "\" does not exist");
}

// Decrements every `BoundOuterColRefExpr::outer_depth >= min_depth` by `1`
// inside `expr` (depth-aware across nested `BoundSubqueryExpr`s and `LATERAL`
// table refs). Used when a `LATERAL` derived table or table function binds
// against a sibling `lateral_ctx` frame without actually referencing any
// sibling columns, collapsing the unused frame so ancestor depths stay exact.
void DecrementOuterDepthsInSelect(BoundSelect* sel, uint32_t min_depth);

void DecrementOuterDepthsInExpr(BoundExpr* expr, uint32_t min_depth) {
  if (expr == nullptr) {
    return;
  }

  VisitBoundExprMut(*expr, [min_depth](BoundExpr& node) {
    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      auto& oref = static_cast<BoundOuterColRefExpr&>(node);
      if (oref.outer_depth >= min_depth) {
        --oref.outer_depth;
      }
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        DecrementOuterDepthsInSelect(sub.subquery.get(), min_depth + 1);
      }
    }
  });
}

void DecrementOuterDepthsInSelect(BoundSelect* sel, uint32_t min_depth) {
  if (sel == nullptr) {
    return;
  }

  VisitBoundSelectAtDepthMut(
      *sel, min_depth,
      [](std::unique_ptr<BoundExpr>& expr, uint32_t cur_min_depth) {
        DecrementOuterDepthsInExpr(expr.get(), cur_min_depth);
      });
}

// Collects `BoundOuterColRefExpr::binding` values at `target_depth` inside an
// expression (including nested subqueries at `target_depth + 1`).
void CollectExprOuterBindingsAtDepth(const BoundExpr* expr,
                                     uint32_t target_depth,
                                     std::set<ColumnBinding>* out_bindings) {
  if (expr == nullptr || out_bindings == nullptr) {
    return;
  }

  VisitBoundExpr(*expr, [target_depth, out_bindings](const BoundExpr& node) {
    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
      if (oref.outer_depth == target_depth && oref.binding.IsValid()) {
        out_bindings->insert(oref.binding);
      }
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        bool ignored = false;
        CollectSelectOuterBindings(*sub.subquery, target_depth + 1,
                                   out_bindings, &ignored);
      }
    }
  });
}

// Returns true iff `err` is an unresolved table/column error (`42P01` or
// `42703`) that could stem from referencing a sibling relation forbidden by a
// `RIGHT` / `FULL` join boundary.
bool IsLateralScopeMissingError(const Status& err) noexcept {
  return err.sql_state() == SqlState::UNDEFINED_TABLE ||
         err.sql_state() == SqlState::UNDEFINED_COLUMN;
}

Status MakeForbiddenLateralJoinError() {
  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "invalid reference to FROM-clause entry (the combining JOIN type must be "
      "INNER or LEFT for a LATERAL reference)");
}

// Copies all table bindings and visible columns from `src` into `dst` (used to
// construct `rhs_lateral_ctx` / `rhs_forbidden_ctx` preserving `USING`
// coalescing and unqualified column visibility).
void AppendLateralScopeBindings(const BindContext& src, BindContext* dst) {
  for (const TableBinding& tbl : src.tables) {
    dst->tables.push_back(tbl);
  }
  for (const OutputColumnBinding& col : src.columns) {
    dst->columns.push_back(col);
  }
}

Result<std::unique_ptr<BoundTableRef>> BindTableFuncExpr(
    const ast::TableFuncExpr& tf, const CatalogView& catalog, ParamBindState* params,
    const CteScope* cte_scope, const BindContext* parent_ctx,
    BindContext* out_ctx, const BindContext* lateral_ctx = nullptr,
    const BindContext* forbidden_lateral_ctx = nullptr,
    ViewExpandState* view_state = nullptr) {
  const TableFunction* fn =
      FunctionRegistry::Instance().LookupTable(tf.func_name);
  if (fn == nullptr) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: table function '" + tf.func_name + "'");
  }
  if (fn->bind == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TableFunction '" + std::string(fn->name) +
                             "' missing bind handler");
  }

  // Enforce declared argument count bounds centrally before invoking the
  // function-specific binder so custom TVFs cannot accidentally accept invalid
  // arities.
  if (tf.args.size() < fn->min_args || tf.args.size() > fn->max_args) {
    std::string expected =
        (fn->min_args == fn->max_args)
            ? std::to_string(fn->min_args)
            : (std::to_string(fn->min_args) + " to " +
               std::to_string(fn->max_args));
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(fn->name) + " expects " + expected +
            " argument(s), got " + std::to_string(tf.args.size()));
  }

  // Table functions in `FROM` are implicitly `LATERAL` per PostgreSQL whenever
  // preceding sibling `FROM` relations are in scope (`lateral_ctx != nullptr`).
  const bool has_lateral_scope =
      (lateral_ctx != nullptr && !lateral_ctx->tables.empty());
  BindContext arg_ctx;
  arg_ctx.params = params;
  arg_ctx.parent = has_lateral_scope ? lateral_ctx : parent_ctx;
  arg_ctx.cte_scope = cte_scope;
  arg_ctx.catalog = catalog;
  arg_ctx.view_expand_state = view_state;

  auto bind_res = fn->bind(*fn, tf, arg_ctx);
  if (!bind_res.ok()) {
    if (forbidden_lateral_ctx != nullptr &&
        !forbidden_lateral_ctx->tables.empty() &&
        IsLateralScopeMissingError(bind_res.status())) {
      // Probe against `forbidden_lateral_ctx` to confirm whether the reference
      // actually targeted a forbidden `RIGHT` / `FULL` LHS sibling relation.
      BindContext probe_ctx;
      probe_ctx.params = params;
      probe_ctx.parent = parent_ctx;
      probe_ctx.cte_scope = cte_scope;
      probe_ctx.catalog = catalog;
      probe_ctx.view_expand_state = view_state;
      if (has_lateral_scope) {
        AppendLateralScopeBindings(*lateral_ctx, &probe_ctx);
      }
      AppendLateralScopeBindings(*forbidden_lateral_ctx, &probe_ctx);

      BindContext probe_arg_ctx;
      probe_arg_ctx.params = params;
      probe_arg_ctx.parent = &probe_ctx;
      probe_arg_ctx.view_expand_state = view_state;
      probe_arg_ctx.cte_scope = cte_scope;
      probe_arg_ctx.catalog = catalog;
      if (fn->bind(*fn, tf, probe_arg_ctx).ok()) {
        return MakeForbiddenLateralJoinError();
      }
    }
    return bind_res.status();
  }
  TableFuncBindResult bound = std::move(bind_res.value());
  if (bound.columns.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TableFunction '" + std::string(fn->name) +
            "' returned an empty output column schema");
  }

  // Check whether any bound argument actually referenced a depth-1 sibling
  // column from `lateral_ctx`. If not, collapse the unused lateral depth frame
  // so any references to enclosing queries stay at exact `outer_depth`.
  bool eff_is_lateral = false;
  std::vector<ColumnBinding> lateral_outer_bindings;
  if (has_lateral_scope) {
    std::set<ColumnBinding> lat_set;
    for (const auto& arg : bound.bound_args) {
      CollectExprOuterBindingsAtDepth(arg.get(), /*target_depth=*/1, &lat_set);
    }
    if (!lat_set.empty()) {
      eff_is_lateral = true;
      lateral_outer_bindings.assign(lat_set.begin(), lat_set.end());
    } else {
      for (auto& arg : bound.bound_args) {
        DecrementOuterDepthsInExpr(arg.get(), /*min_depth=*/2);
      }
    }
  }

  const std::string eff_alias =
      !tf.alias.empty() ? tf.alias : std::string(fn->name);

  if (tf.col_aliases.size() > bound.columns.size()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "table \"" + eff_alias + "\" has " +
            std::to_string(bound.columns.size()) + " columns available but " +
            std::to_string(tf.col_aliases.size()) + " columns specified");
  }

  // Apply explicit `AS alias(c1, c2, ...)` column renames. For single-column
  // table functions with a table alias and no column list (`FROM
  // generate_series(1, 5) AS g`), PostgreSQL aliases the single column to `g`.
  if (!tf.col_aliases.empty()) {
    for (size_t i = 0; i < tf.col_aliases.size(); ++i) {
      bound.columns[i].name = tf.col_aliases[i];
    }
  } else if (bound.columns.size() == 1 && !tf.alias.empty()) {
    bound.columns[0].name = eff_alias;
  }

  std::vector<BoundRelationColumn> rel_cols;
  rel_cols.reserve(bound.columns.size());
  for (const TableFuncColumn& col : bound.columns) {
    rel_cols.push_back(BoundRelationColumn{col.name, col.type});
  }

  const uint64_t table_index = AllocateTableIndex();
  TableBinding binding{
      "pg_catalog",
      std::string(fn->name),
      eff_alias,
      std::move(rel_cols),
      table_index,
  };
  if (Status st = AddRelationBinding(out_ctx, std::move(binding)); !st.ok()) {
    return st;
  }

  return std::make_unique<BoundTableFuncRef>(
      fn, std::move(bound.bound_args), std::move(bound.bind_data), eff_alias,
      std::move(bound.columns), table_index, eff_is_lateral,
      std::move(lateral_outer_bindings));
}

// Desugars `JOIN ... USING (c1, c2, ...)` into `left.c1 = right.c1 AND ...`
// and coalesces common columns in `join_ctx->columns` per PostgreSQL rules:
//   1. `c1, c2, ...` in listed `USING` order (`left` for INNER/LEFT,
//      `right` for RIGHT, `COALESCE(left, right)` for FULL, cast to the
//      common supertype when operand types differ)
//   2. Remaining non-USING columns from `left_ctx.columns`
//   3. Remaining non-USING columns from `right_ctx.columns`
Result<std::unique_ptr<BoundExpr>> BindJoinUsingClause(
    JoinType join_type, const std::vector<std::string>& using_cols,
    const BindContext& left_ctx, const BindContext& right_ctx,
    BindContext* join_ctx) {
  std::vector<std::unique_ptr<BoundExpr>> eqs;
  eqs.reserve(using_cols.size());
  std::vector<OutputColumnBinding> coalesced_cols;
  coalesced_cols.reserve(using_cols.size());
  std::unordered_set<std::string_view> using_set;
  using_set.reserve(using_cols.size());

  for (const std::string& col_name : using_cols) {
    if (!using_set.insert(col_name).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column name \"" + col_name +
              "\" appears more than once in USING clause");
    }

    const ast::ColumnRefExpr ref(col_name);
    auto l_col = ResolveColumnRef(ref, left_ctx);
    if (!l_col.ok()) {
      return l_col.status();
    }
    auto r_col = ResolveColumnRef(ref, right_ctx);
    if (!r_col.ok()) {
      return r_col.status();
    }

    std::unique_ptr<BoundExpr> l_expr = std::move(l_col.value());
    std::unique_ptr<BoundExpr> r_expr = std::move(r_col.value());

    const LogicalType common_type =
        CommonSuperType(l_expr->return_type, r_expr->return_type);
    std::unique_ptr<BoundExpr> merged_expr;
    if (common_type.id != TypeId::INVALID) {
      if (join_type == JoinType::FULL) {
        std::vector<std::unique_ptr<BoundExpr>> coalesce_args;
        coalesce_args.reserve(2);
        coalesce_args.push_back(EnsureCast(l_expr->Clone(), common_type));
        coalesce_args.push_back(EnsureCast(r_expr->Clone(), common_type));
        merged_expr = std::make_unique<BoundCoalesceExpr>(
            common_type, std::move(coalesce_args));
      } else if (join_type == JoinType::RIGHT) {
        merged_expr = EnsureCast(r_expr->Clone(), common_type);
      } else {
        merged_expr = EnsureCast(l_expr->Clone(), common_type);
      }
    }

    auto eq_res = BindComparisonPair(BinaryOp::EQ, "=", std::move(l_expr),
                                     std::move(r_expr), nullptr, nullptr,
                                     nullptr);
    if (!eq_res.ok()) {
      return eq_res.status();
    }
    eqs.push_back(std::move(eq_res.value()));
    coalesced_cols.push_back(OutputColumnBinding{
        col_name, std::shared_ptr<const BoundExpr>(std::move(merged_expr))});
  }

  join_ctx->columns.clear();
  for (OutputColumnBinding& c : coalesced_cols) {
    join_ctx->columns.push_back(std::move(c));
  }
  for (const OutputColumnBinding& c : left_ctx.columns) {
    if (!using_set.contains(c.name)) {
      join_ctx->columns.push_back(c);
    }
  }
  for (const OutputColumnBinding& c : right_ctx.columns) {
    if (!using_set.contains(c.name)) {
      join_ctx->columns.push_back(c);
    }
  }

  if (eqs.size() == 1) {
    return std::move(eqs[0]);
  }
  return std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(eqs));
}

Result<std::unique_ptr<BoundTableRef>> BindJoinTableExpr(
    const ast::JoinTableExpr& join, const CatalogView& catalog,
    ParamBindState* params, const CteScope* cte_scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    const BindContext* lateral_ctx = nullptr,
    const BindContext* forbidden_lateral_ctx = nullptr,
    ViewExpandState* view_state = nullptr) {
  if (join.left == nullptr || join.right == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: JoinTableExpr missing left or right child");
  }

  // Enforce PostgreSQL `42P19`: a recursive self-reference must not appear on
  // the nullable side of an outer join (`RIGHT`/`FULL` left child, `LEFT`/`FULL`
  // right child).
  CteScope left_cte_scope;
  const CteScope* left_cte_ptr = cte_scope;
  if (cte_scope != nullptr &&
      (join.join_type == JoinType::RIGHT || join.join_type == JoinType::FULL)) {
    left_cte_scope = ForbidWorkTablesInScope(*cte_scope, "an outer join");
    left_cte_ptr = &left_cte_scope;
  }

  CteScope right_cte_scope;
  const CteScope* right_cte_ptr = cte_scope;
  if (cte_scope != nullptr &&
      (join.join_type == JoinType::LEFT || join.join_type == JoinType::FULL)) {
    right_cte_scope = ForbidWorkTablesInScope(*cte_scope, "an outer join");
    right_cte_ptr = &right_cte_scope;
  }

  // Bind left subtree first; every leaf allocates a fresh globally unique
  // `table_index`. Any enclosing `lateral_ctx` remains visible to `join.left`.
  BindContext left_ctx;
  left_ctx.params = params;
  left_ctx.parent = parent_ctx;
  left_ctx.cte_scope = left_cte_ptr;
  left_ctx.catalog = catalog;
  left_ctx.view_expand_state = view_state;
  auto left_res = BindTableExpr(*join.left, catalog, params, left_cte_ptr,
                                parent_ctx, &left_ctx, lateral_ctx,
                                forbidden_lateral_ctx, view_state);
  if (!left_res.ok()) {
    return left_res.status();
  }

  // Build the lateral scope visible to `join.right`:
  //   - `CROSS` / `INNER` / `LEFT`: `left_ctx` is legally visible to `LATERAL`
  //     subqueries and (implicitly `LATERAL`) table functions on `join.right`.
  //   - `RIGHT` / `FULL`: `left_ctx` is FORBIDDEN to `join.right` (`42P01`).
  const bool allow_lateral_from_left =
      (join.join_type == JoinType::CROSS || join.join_type == JoinType::INNER ||
       join.join_type == JoinType::LEFT);

  BindContext rhs_lateral_ctx;
  rhs_lateral_ctx.params = params;
  rhs_lateral_ctx.parent = parent_ctx;
  rhs_lateral_ctx.cte_scope = right_cte_ptr;
  rhs_lateral_ctx.catalog = catalog;
  rhs_lateral_ctx.view_expand_state = view_state;

  BindContext rhs_forbidden_ctx;
  rhs_forbidden_ctx.params = params;
  rhs_forbidden_ctx.parent = parent_ctx;
  rhs_forbidden_ctx.cte_scope = right_cte_ptr;
  rhs_forbidden_ctx.catalog = catalog;
  rhs_forbidden_ctx.view_expand_state = view_state;

  if (lateral_ctx != nullptr) {
    AppendLateralScopeBindings(*lateral_ctx, &rhs_lateral_ctx);
  }
  if (forbidden_lateral_ctx != nullptr) {
    AppendLateralScopeBindings(*forbidden_lateral_ctx, &rhs_forbidden_ctx);
  }

  if (allow_lateral_from_left) {
    AppendLateralScopeBindings(left_ctx, &rhs_lateral_ctx);
  } else {
    AppendLateralScopeBindings(left_ctx, &rhs_forbidden_ctx);
  }

  const BindContext* rhs_lat_ptr =
      rhs_lateral_ctx.tables.empty() ? nullptr : &rhs_lateral_ctx;
  const BindContext* rhs_forb_ptr =
      rhs_forbidden_ctx.tables.empty() ? nullptr : &rhs_forbidden_ctx;

  BindContext right_ctx;
  right_ctx.params = params;
  right_ctx.parent = parent_ctx;
  right_ctx.cte_scope = right_cte_ptr;
  right_ctx.catalog = catalog;
  right_ctx.view_expand_state = view_state;
  auto right_res = BindTableExpr(*join.right, catalog, params, right_cte_ptr,
                                 parent_ctx, &right_ctx, rhs_lat_ptr,
                                 rhs_forb_ptr, view_state);
  if (!right_res.ok()) {
    return right_res.status();
  }

  // Build the local join scope containing only `left_ctx` + `right_ctx` so
  // `ON` predicates cannot reference sibling tables outside this join subtree
  // (matching PostgreSQL scoping) and duplicate table/alias names fail (42712).
  BindContext join_ctx;
  join_ctx.allow_aggregates = false;
  join_ctx.params = params;
  join_ctx.parent = parent_ctx;
  join_ctx.cte_scope = cte_scope;
  join_ctx.catalog = catalog;
  join_ctx.view_expand_state = view_state;
  for (const TableBinding& b : left_ctx.tables) {
    Status st = AddTableBinding(&join_ctx, b);
    if (!st.ok()) {
      return st;
    }
  }
  for (const TableBinding& b : right_ctx.tables) {
    Status st = AddTableBinding(&join_ctx, b);
    if (!st.ok()) {
      return st;
    }
  }

  // Default visible column list for `ON` / `CROSS` joins (and during `ON`
  // predicate binding): left output columns followed by right output columns.
  join_ctx.columns.reserve(left_ctx.columns.size() + right_ctx.columns.size());
  for (const OutputColumnBinding& c : left_ctx.columns) {
    join_ctx.columns.push_back(c);
  }
  for (const OutputColumnBinding& c : right_ctx.columns) {
    join_ctx.columns.push_back(c);
  }

  std::unique_ptr<BoundExpr> bound_cond;
  if (join.condition != nullptr) {
    auto cond_res =
        BindBooleanPredicate(join.condition.get(), join_ctx, "JOIN/ON");
    if (!cond_res.ok()) {
      return cond_res.status();
    }
    bound_cond = std::move(cond_res.value());
  } else if (!join.using_cols.empty()) {
    auto cond_res = BindJoinUsingClause(join.join_type, join.using_cols,
                                        left_ctx, right_ctx, &join_ctx);
    if (!cond_res.ok()) {
      return cond_res.status();
    }
    bound_cond = std::move(cond_res.value());
  }

  // Merge all validated bindings and visible output columns into `out_ctx`.
  for (const TableBinding& b : join_ctx.tables) {
    Status st = AddTableBinding(out_ctx, b);
    if (!st.ok()) {
      return st;
    }
  }
  for (OutputColumnBinding& c : join_ctx.columns) {
    out_ctx->columns.push_back(std::move(c));
  }

  return std::make_unique<BoundJoinRef>(
      join.join_type, std::move(left_res.value()), std::move(right_res.value()),
      std::move(bound_cond));
}

// -----------------------------------------------------------------------------
// Grouping Completeness, Constant LIMIT/OFFSET & Alias Lookup Helpers
// -----------------------------------------------------------------------------

Status ValidateGroupedExpr(
    const BoundExpr* expr,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by);

Status ValidateGroupedSubquerySelect(
    const BoundSelect& sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  Status st = Status::Ok();
  VisitBoundSelectAtDepth(
      sel, target_depth, [&](const BoundExpr& expr, uint32_t cur_depth) -> bool {
        VisitBoundExpr(expr, [&](const BoundExpr& node) -> bool {
          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
            if (oref.outer_depth == cur_depth) {
              const BoundColumnRefExpr as_local(oref.binding, oref.return_type,
                                                oref.col_name);
              st = ValidateGroupedExpr(&as_local, group_by);
            }
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
            if (sub.subquery != nullptr) {
              st = ValidateGroupedSubquerySelect(*sub.subquery, cur_depth + 1,
                                                 group_by);
            }
          }
          return st.ok();
        });
        return st.ok();
      });
  return st;
}

// Validates that every non-aggregated sub-expression in `expr` appears
// structurally in `group_by` (checked via `BoundExprEquals`) rather than
// referencing an ungrouped `BoundColumnRefExpr`. For nested `BoundSubqueryExpr`,
// validates `test_expr` normally and checks any `BoundOuterColRefExpr` whose
// `outer_depth == target_depth` against `group_by`.
Status ValidateGroupedExpr(
    const BoundExpr* expr,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  if (expr == nullptr || expr->kind == BoundExprKind::AGGREGATE ||
      expr->kind == BoundExprKind::GROUPING_FUNC) {
    return Status::Ok();
  }

  for (const auto& gb : group_by) {
    if (gb != nullptr && BoundExprEquals(*expr, *gb)) {
      return Status::Ok();
    }
  }

  if (expr->kind == BoundExprKind::COLUMN_REF) {
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
    return Status::Error(
        SqlState::GROUPING_ERROR,
        "column \"" + ref.col_name +
            "\" must appear in the GROUP BY clause or be used in an "
            "aggregate function");
  }

  Status st = Status::Ok();
  ForEachChildExpr(*expr, [&](const BoundExpr& child) -> bool {
    st = ValidateGroupedExpr(&child, group_by);
    return st.ok();
  });
  if (!st.ok()) {
    return st;
  }

  if (expr->kind == BoundExprKind::SUBQUERY) {
    const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
    if (sub.subquery != nullptr) {
      return ValidateGroupedSubquerySelect(*sub.subquery, /*target_depth=*/1,
                                           group_by);
    }
  }

  return Status::Ok();
}

// Evaluates a constant integer `BoundExpr` for `LIMIT` / `OFFSET`, returning
// `std::nullopt` for SQL `NULL` (`LIMIT ALL` / `LIMIT NULL` / `OFFSET NULL`).
Result<std::optional<Value>> EvalConstantLimitExpr(const BoundExpr& expr) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
      return static_cast<const BoundConstantExpr&>(expr).value;

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      auto v_res = EvalConstantLimitExpr(*u.arg);
      if (!v_res.ok()) {
        return v_res.status();
      }
      if (!v_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      const Value& v = *v_res.value();
      if (v.IsNull()) {
        return Value::Null(u.return_type);
      }
      if (u.op == UnaryOp::PLUS) {
        return v;
      }
      if (v.Type().id == TypeId::INT4) {
        const int32_t x = v.GetInt4();
        if (x == std::numeric_limits<int32_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(-x);
      }
      if (v.Type().id == TypeId::INT8) {
        const int64_t x = v.GetInt8();
        if (x == std::numeric_limits<int64_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Value::MakeInt8(-x);
      }
      return std::optional<Value>{std::nullopt};
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      auto l_res = EvalConstantLimitExpr(*b.left);
      if (!l_res.ok()) {
        return l_res.status();
      }
      auto r_res = EvalConstantLimitExpr(*b.right);
      if (!r_res.ok()) {
        return r_res.status();
      }
      if (!l_res.value().has_value() || !r_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      const Value& lv = *l_res.value();
      const Value& rv = *r_res.value();
      if (lv.IsNull() || rv.IsNull()) {
        return Value::Null(b.return_type);
      }
      if (b.return_type.id != TypeId::INT4 &&
          b.return_type.id != TypeId::INT8) {
        return std::optional<Value>{std::nullopt};
      }
      const int64_t l =
          (lv.Type().id == TypeId::INT4) ? lv.GetInt4() : lv.GetInt8();
      const int64_t r =
          (rv.Type().id == TypeId::INT4) ? rv.GetInt4() : rv.GetInt8();
      int64_t res = 0;
      switch (b.op) {
        case BinaryOp::ADD:
          if (__builtin_add_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::SUB:
          if (__builtin_sub_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::MUL:
          if (__builtin_mul_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::DIV:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero");
          }
          if (l == std::numeric_limits<int64_t>::min() && r == -1) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          res = l / r;
          break;
        case BinaryOp::MOD:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero");
          }
          res =
              (l == std::numeric_limits<int64_t>::min() && r == -1) ? 0
                                                                    : (l % r);
          break;
        default:
          return std::optional<Value>{std::nullopt};
      }
      if (b.return_type.id == TypeId::INT4) {
        if (res < std::numeric_limits<int32_t>::min() ||
            res > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(res));
      }
      return Value::MakeInt8(res);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      auto v_res = EvalConstantLimitExpr(*c.arg);
      if (!v_res.ok()) {
        return v_res.status();
      }
      if (!v_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      auto cast_res = v_res.value()->CastTo(c.return_type);
      if (!cast_res.ok()) {
        return cast_res.status();
      }
      return cast_res.value();
    }

    default:
      return std::optional<Value>{std::nullopt};
  }
}

// Binds an optional `LIMIT` or `OFFSET` clause into an `INT8`-typed `BoundExpr`
// (or `nullptr` when omitted / folded from `LIMIT ALL` / `NULL`).
//
// Rules:
//   - Parameters (`$1`) receive `LogicalType{TypeId::INT8}` as their expected
//     type hint so prepared statements infer `INT8` automatically.
//   - Local columns, outer column references, aggregates, and correlated
//     subqueries are rejected at bind time.
//   - Compile-time constant expressions are eagerly folded and validated here
//     so `LIMIT -1` / `OFFSET -5` still fail fast during `Binder::Bind`, while
//     `LIMIT NULL` / `OFFSET NULL` normalize to `nullptr`.
//   - Dynamic integer expressions (parameters, `COALESCE($1, 2)`, uncorrelated
//     scalar subqueries, etc.) are coerced to `INT8` and evaluated once at
//     pipeline startup.
Result<std::unique_ptr<BoundExpr>> BindLimitOrOffset(
    const ast::Expr* expr, const BindContext& base_ctx,
    std::string_view clause_name) {
  if (expr == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }

  BindContext lim_ctx = base_ctx;
  lim_ctx.allow_aggregates = false;
  lim_ctx.inside_aggregate = false;
  lim_ctx.collected_aggs = nullptr;

  auto bound_res = BindExpr(*expr, lim_ctx, LogicalType{TypeId::INT8});
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  std::unique_ptr<BoundExpr> bound_expr = std::move(bound_res.value());

  if (ContainsDisallowedLimitVar(bound_expr.get())) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: non-constant " + std::string(clause_name));
  }

  const TypeId tid = bound_expr->return_type.id;
  if (tid != TypeId::INT4 && tid != TypeId::INT8 && tid != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "argument of " + std::string(clause_name) +
            " must be type bigint, not type " + bound_expr->return_type.Name());
  }

  // Eagerly evaluate pure compile-time constant arithmetic/casts so invalid
  // literals (`LIMIT -1`, `LIMIT 1 / 0`) fail at bind time and `LIMIT 2 + 3`
  // normalizes to a single `INT8` constant node.
  if (!ContainsParam(bound_expr.get())) {
    auto val_res = EvalConstantLimitExpr(*bound_expr);
    if (!val_res.ok()) {
      return val_res.status();
    }
    if (val_res.value().has_value()) {
      const Value& v = *val_res.value();
      if (v.IsNull()) {
        return std::unique_ptr<BoundExpr>{nullptr};
      }

      const int64_t n =
          (v.Type().id == TypeId::INT4) ? static_cast<int64_t>(v.GetInt4())
                                        : v.GetInt8();
      if (n < 0) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             std::string(clause_name) + " must not be negative");
      }

      return std::make_unique<BoundConstantExpr>(Value::MakeInt8(n));
    }
  }

  return EnsureCast(std::move(bound_expr), LogicalType{TypeId::INT8});
}

// Looks up a unique `select_list` expression matching `alias_name` (excluding
// synthetic `"?column?"` names). Returns `nullptr` if absent, or `42702`
// (`AMBIGUOUS_COLUMN`) if multiple distinct expressions share the same name.
Result<const BoundExpr*> FindUniqueSelectAliasExpr(
    const std::vector<BoundSelectItem>& select_list,
    std::string_view alias_name, std::string_view clause_name) {
  std::optional<size_t> alias_match;
  for (size_t i = 0; i < select_list.size(); ++i) {
    if (select_list[i].name != "?column?" &&
        select_list[i].name == alias_name) {
      if (alias_match.has_value() &&
          !BoundExprEquals(*select_list[*alias_match].expr,
                           *select_list[i].expr)) {
        return Status::Error(
            SqlState::AMBIGUOUS_COLUMN,
            std::string(clause_name) + " \"" + std::string(alias_name) +
                "\" is ambiguous");
      }
      alias_match = i;
    }
  }
  return alias_match.has_value() ? select_list[*alias_match].expr.get()
                                 : nullptr;
}

// -----------------------------------------------------------------------------
// SelectStmt Binding Phases
// -----------------------------------------------------------------------------

// Forward declaration so `BindRecursiveCte` can bind outer `ORDER BY` /
// `LIMIT` / `OFFSET` attached to a top-level recursive `UNION` AST node.
Status BindSetOrderAndLimit(const ast::SelectStmt& stmt, const BindContext& ctx,
                            BoundSelect* bound);

// -----------------------------------------------------------------------------
// WITH RECURSIVE AST Dependency Scanner & WorkTable Validation Helpers
// -----------------------------------------------------------------------------

void CollectAstUnqualifiedRefsInSelect(
    const ast::SelectStmt& sel,
    const std::unordered_set<std::string>& shadowed,
    std::unordered_set<std::string>* out_refs);

void CollectAstUnqualifiedRefsInExpr(
    const ast::Expr* expr, const std::unordered_set<std::string>& shadowed,
    std::unordered_set<std::string>* out_refs) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case ast::ExprKind::LITERAL:
    case ast::ExprKind::PARAM:
    case ast::ExprKind::COLUMN_REF:
    case ast::ExprKind::STAR:
    case ast::ExprKind::DEFAULT_VALUE:
      return;

    case ast::ExprKind::UNARY_OP:
      CollectAstUnqualifiedRefsInExpr(
          static_cast<const ast::UnaryOpExpr&>(*expr).arg.get(), shadowed,
          out_refs);
      return;

    case ast::ExprKind::BINARY_OP: {
      const auto& bin = static_cast<const ast::BinaryOpExpr&>(*expr);
      CollectAstUnqualifiedRefsInExpr(bin.left.get(), shadowed, out_refs);
      CollectAstUnqualifiedRefsInExpr(bin.right.get(), shadowed, out_refs);
      return;
    }

    case ast::ExprKind::BOOL_OP:
      for (const auto& a : static_cast<const ast::BoolOpExpr&>(*expr).args) {
        CollectAstUnqualifiedRefsInExpr(a.get(), shadowed, out_refs);
      }
      return;

    case ast::ExprKind::NULL_TEST:
      CollectAstUnqualifiedRefsInExpr(
          static_cast<const ast::NullTestExpr&>(*expr).arg.get(), shadowed,
          out_refs);
      return;

    case ast::ExprKind::TYPE_CAST:
      CollectAstUnqualifiedRefsInExpr(
          static_cast<const ast::TypeCastExpr&>(*expr).arg.get(), shadowed,
          out_refs);
      return;

    case ast::ExprKind::CASE: {
      const auto& cs = static_cast<const ast::CaseExpr&>(*expr);
      CollectAstUnqualifiedRefsInExpr(cs.arg.get(), shadowed, out_refs);
      for (const ast::CaseWhen& w : cs.whens) {
        CollectAstUnqualifiedRefsInExpr(w.cond.get(), shadowed, out_refs);
        CollectAstUnqualifiedRefsInExpr(w.result.get(), shadowed, out_refs);
      }
      CollectAstUnqualifiedRefsInExpr(cs.else_expr.get(), shadowed, out_refs);
      return;
    }

    case ast::ExprKind::COALESCE:
      for (const auto& a : static_cast<const ast::CoalesceExpr&>(*expr).args) {
        CollectAstUnqualifiedRefsInExpr(a.get(), shadowed, out_refs);
      }
      return;

    case ast::ExprKind::FUNC_CALL: {
      const auto& fc = static_cast<const ast::FuncCallExpr&>(*expr);
      for (const auto& a : fc.args) {
        CollectAstUnqualifiedRefsInExpr(a.get(), shadowed, out_refs);
      }
      CollectAstUnqualifiedRefsInExpr(fc.agg_filter.get(), shadowed, out_refs);
      if (fc.over != nullptr) {
        for (const auto& p : fc.over->partition_by) {
          CollectAstUnqualifiedRefsInExpr(p.get(), shadowed, out_refs);
        }
        for (const ast::OrderByItem& ob : fc.over->order_by) {
          CollectAstUnqualifiedRefsInExpr(ob.expr.get(), shadowed, out_refs);
        }
        if (fc.over->frame.has_value()) {
          CollectAstUnqualifiedRefsInExpr(fc.over->frame->start.offset.get(),
                                          shadowed, out_refs);
          CollectAstUnqualifiedRefsInExpr(fc.over->frame->end.offset.get(),
                                          shadowed, out_refs);
        }
      }
      return;
    }

    case ast::ExprKind::GROUPING_FUNC:
      for (const auto& a :
           static_cast<const ast::GroupingFuncExpr&>(*expr).args) {
        CollectAstUnqualifiedRefsInExpr(a.get(), shadowed, out_refs);
      }
      return;

    case ast::ExprKind::SUBQUERY: {
      const auto& sub = static_cast<const ast::SubqueryExpr&>(*expr);
      CollectAstUnqualifiedRefsInExpr(sub.test_expr.get(), shadowed, out_refs);
      if (sub.subquery != nullptr) {
        CollectAstUnqualifiedRefsInSelect(*sub.subquery, shadowed, out_refs);
      }
      return;
    }
  }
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
    const ast::SelectStmt& sel,
    const std::unordered_set<std::string>& shadowed,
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
  } else if (sel.from_table.has_value() && sel.from_table->schema_name.empty() &&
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
  auto anchor_res = BindSelectNode(*q.set_left, catalog, params, &anchor_scope,
                                   parent_ctx, /*fallback_col_types=*/{},
                                   view_state);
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
    return Status::Error(
        SqlState::INVALID_RECURSION,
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
    const LogicalType anchor_t = col_types[i];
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

}  // namespace

CteScope ForbidWorkTablesInScope(const CteScope& scope,
                                 std::string_view reason) {
  CteScope copy = scope;
  for (auto& [name, entry] : copy.entries) {
    if (entry.is_work_table && entry.work_table_forbid_msg.empty()) {
      entry.work_table_forbid_msg =
          "recursive reference to query \"" + name +
          "\" must not appear within " + std::string(reason);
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

    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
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

namespace {

// Binds output-column `ORDER BY` items and `LIMIT` / `OFFSET` for `UNION` and
// standalone `VALUES` queries (where arbitrary FROM expressions are disallowed).
Status BindSetOrderAndLimit(const ast::SelectStmt& stmt, const BindContext& ctx,
                            BoundSelect* bound) {
  bound->order_by.reserve(stmt.order_by.size());
  for (const ast::OrderByItem& ob : stmt.order_by) {
    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;

    if (ob.expr->kind == ast::ExprKind::LITERAL) {
      const Value& lit_val =
          static_cast<const ast::LiteralExpr&>(*ob.expr).value;
      if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                lit_val.Type().id == TypeId::INT8)) {
        const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                ? static_cast<int64_t>(lit_val.GetInt4())
                                : lit_val.GetInt8();
        if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "ORDER BY position " + std::to_string(pos) +
                  " is not in select list");
        }
        const uint32_t slot = static_cast<uint32_t>(pos - 1);
        const auto& col = bound->select_list[slot];
        bound->order_by.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(
                ColumnBinding{bound->output_table_index, slot},
                col.expr->return_type, col.name),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    if (ob.expr->kind == ast::ExprKind::COLUMN_REF) {
      const auto& cr = static_cast<const ast::ColumnRefExpr&>(*ob.expr);
      if (cr.schema_name.empty() && cr.table_name.empty()) {
        std::optional<uint32_t> matched;
        for (uint32_t i = 0; i < bound->select_list.size(); ++i) {
          if (bound->select_list[i].name == cr.column_name) {
            if (matched.has_value()) {
              return Status::Error(
                  SqlState::AMBIGUOUS_COLUMN,
                  "ORDER BY \"" + cr.column_name + "\" is ambiguous");
            }
            matched = i;
          }
        }
        if (!matched.has_value()) {
          return Status::Error(
              SqlState::UNDEFINED_COLUMN,
              "column \"" + cr.column_name + "\" does not exist");
        }
        const auto& col = bound->select_list[*matched];
        bound->order_by.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(
                ColumnBinding{bound->output_table_index, *matched},
                col.expr->return_type, col.name),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "ORDER BY in UNION / VALUES must reference output columns");
  }

  auto lim_res = BindLimitOrOffset(stmt.limit.get(), ctx, "LIMIT");
  if (!lim_res.ok()) {
    return lim_res.status();
  }
  bound->limit = std::move(lim_res.value());

  auto off_res = BindLimitOrOffset(stmt.offset.get(), ctx, "OFFSET");
  if (!off_res.ok()) {
    return off_res.status();
  }
  bound->offset = std::move(off_res.value());
  return Status::Ok();
}

Result<std::unique_ptr<BoundSelect>> BindUnionSelect(
    const ast::SelectStmt& stmt, const CatalogView& catalog, ParamBindState* params,
    const CteScope* local_cte_scope, const BindContext* parent_ctx,
    const BindContext& ctx, std::unique_ptr<BoundSelect> bound,
    std::span<const LogicalType> fallback_col_types,
    ViewExpandState* view_state) {
  if (stmt.set_left == nullptr || stmt.set_right == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: UNION SelectStmt missing left or right");
  }

  auto left_res = BindSelectNode(*stmt.set_left, catalog, params,
                                 local_cte_scope, parent_ctx,
                                 fallback_col_types, view_state);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = BindSelectNode(*stmt.set_right, catalog, params,
                                  local_cte_scope, parent_ctx,
                                  fallback_col_types, view_state);
  if (!right_res.ok()) {
    return right_res.status();
  }

  bound->set_op = stmt.set_op;
  bound->set_left = std::move(left_res.value());
  bound->set_right = std::move(right_res.value());
  bound->output_table_index = AllocateTableIndex();

  const size_t ncols = bound->set_left->select_list.size();
  if (bound->set_right->select_list.size() != ncols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "each UNION query must have the same number of columns");
  }

  bound->select_list.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    const LogicalType lt = bound->set_left->select_list[i].expr->return_type;
    const LogicalType rt = bound->set_right->select_list[i].expr->return_type;
    LogicalType common{TypeId::SQL_NULL};
    if (lt.id == TypeId::SQL_NULL && rt.id == TypeId::SQL_NULL) {
      common = (i < fallback_col_types.size() &&
                fallback_col_types[i].id != TypeId::SQL_NULL)
                   ? fallback_col_types[i]
                   : LogicalType{TypeId::TEXT};
    } else if (lt.id == TypeId::SQL_NULL) {
      common = rt;
    } else if (rt.id == TypeId::SQL_NULL) {
      common = lt;
    } else if (lt == rt) {
      common = lt;
    } else {
      common = CommonSuperType(lt, rt);
      if (common.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "UNION types " + lt.Name() + " and " + rt.Name() +
                " cannot be matched");
      }
    }

    // Propagate the resolved UNION column type down into uncast/unhinted
    // `$1..$n` parameter expressions on either side so fixed-point binding
    // converges without leaving `SQL_NULL` parameters (`42P18`).
    if (common.id != TypeId::SQL_NULL) {
      PropagateParamType(bound->set_left->select_list[i].expr.get(), common,
                         params, /*allow_widen=*/true);
      PropagateParamType(bound->set_right->select_list[i].expr.get(), common,
                         params, /*allow_widen=*/true);
    }

    const uint32_t col_slot = static_cast<uint32_t>(i);
    const std::string& col_name = bound->set_left->select_list[i].name;
    bound->select_list.push_back(BoundSelectItem{
        col_name,
        std::make_unique<BoundColumnRefExpr>(
            ColumnBinding{bound->output_table_index, col_slot}, common,
            col_name),
    });
  }

  if (Status st = BindSetOrderAndLimit(stmt, ctx, bound.get()); !st.ok()) {
    return st;
  }
  if (!stmt.locking_clauses.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "FOR UPDATE/SHARE is not allowed with UNION");
  }
  return bound;
}

Result<std::unique_ptr<BoundSelect>> BindValuesSelect(
    const ast::SelectStmt& stmt, ParamBindState* params, const BindContext& ctx,
    std::unique_ptr<BoundSelect> bound,
    std::span<const LogicalType> fallback_col_types) {
  const size_t ncols = stmt.values_rows[0].size();
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> bound_rows;
  std::vector<std::vector<const ast::Expr*>> ast_cols(ncols);
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> col_exprs(ncols);

  for (const auto& row : stmt.values_rows) {
    if (row.size() != ncols) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "VALUES lists must all be the same length");
    }
    for (size_t c = 0; c < ncols; ++c) {
      const LogicalType expected =
          (c < fallback_col_types.size()) ? fallback_col_types[c]
                                          : LogicalType{TypeId::SQL_NULL};
      auto cell_res = BindExpr(*row[c], ctx, expected);
      if (!cell_res.ok()) {
        return cell_res.status();
      }
      col_exprs[c].push_back(std::move(cell_res.value()));
      ast_cols[c].push_back(row[c].get());
    }
  }

  std::vector<LogicalType> col_types(ncols, LogicalType{TypeId::TEXT});
  for (size_t c = 0; c < ncols; ++c) {
    const LogicalType fallback =
        (c < fallback_col_types.size()) ? fallback_col_types[c]
                                        : LogicalType{TypeId::SQL_NULL};
    auto common_res = ResolveCommonBranchType(
        &col_exprs[c], ast_cols[c], "VALUES", params, fallback);
    if (!common_res.ok()) {
      return common_res.status();
    }
    col_types[c] = (common_res.value().id == TypeId::SQL_NULL)
                       ? LogicalType{TypeId::TEXT}
                       : common_res.value();
    for (auto& ce : col_exprs[c]) {
      PropagateParamType(ce.get(), col_types[c], params, /*allow_widen=*/false);
      ce = EnsureCast(std::move(ce), col_types[c]);
    }
  }

  bound_rows.resize(stmt.values_rows.size());
  for (size_t r = 0; r < stmt.values_rows.size(); ++r) {
    bound_rows[r].reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) {
      bound_rows[r].push_back(std::move(col_exprs[c][r]));
    }
  }
  bound->values_rows = std::move(bound_rows);
  bound->output_table_index = AllocateTableIndex();

  bound->select_list.reserve(ncols);
  for (size_t c = 0; c < ncols; ++c) {
    const uint32_t col_slot = static_cast<uint32_t>(c);
    const std::string col_name = "column" + std::to_string(c + 1);
    bound->select_list.push_back(BoundSelectItem{
        col_name,
        std::make_unique<BoundColumnRefExpr>(
            ColumnBinding{bound->output_table_index, col_slot}, col_types[c],
            col_name),
    });
  }

  if (Status st = BindSetOrderAndLimit(stmt, ctx, bound.get()); !st.ok()) {
    return st;
  }
  if (!stmt.locking_clauses.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "FOR UPDATE/SHARE is not allowed with VALUES");
  }
  return bound;
}

Status BindSelectFromClause(const ast::SelectStmt& stmt, const CatalogView& catalog,
                            ParamBindState* params,
                            const CteScope& local_cte_scope,
                            const BindContext* parent_ctx, BindContext* ctx,
                            BoundSelect* bound, ViewExpandState* view_state) {
  if (stmt.from_expr != nullptr) {
    auto from_res = BindTableExpr(*stmt.from_expr, catalog, params,
                                  &local_cte_scope, parent_ctx, ctx,
                                  /*lateral_ctx=*/nullptr,
                                  /*forbidden_lateral_ctx=*/nullptr,
                                  view_state);
    if (!from_res.ok()) {
      return from_res.status();
    }
    bound->from_ref = std::move(from_res.value());
    if (bound->from_ref->kind == BoundTableRefKind::BASE_TABLE) {
      bound->table =
          static_cast<const BoundBaseTableRef&>(*bound->from_ref).table;
    }
    return Status::Ok();
  }

  if (stmt.from_table.has_value()) {
    // Fallback for any AST constructed programmatically with `from_table` only.
    if (stmt.from_table->schema_name.empty()) {
      const auto it = local_cte_scope.entries.find(stmt.from_table->table_name);
      if (it != local_cte_scope.entries.end()) {
        auto cte_ref_res = BindCteReference(
            it->second, stmt.from_table->table_name, stmt.from_table->alias,
            catalog, params, parent_ctx, ctx, view_state);
        if (!cte_ref_res.ok()) {
          return cte_ref_res.status();
        }
        bound->from_ref = std::move(cte_ref_res.value());
      }
    }

    if (bound->from_ref == nullptr) {
      std::shared_ptr<const TableCatalogEntry> tbl;
      auto tbl_ref_res = BindCatalogOrVirtualTable(*stmt.from_table, catalog,
                                                   ctx, &tbl, view_state);
      if (!tbl_ref_res.ok()) {
        return tbl_ref_res.status();
      }
      bound->table = std::move(tbl);
      bound->from_ref = std::move(tbl_ref_res.value());
    }
  }
  return Status::Ok();
}

Status BindSelectTargets(const std::vector<ast::TargetEntry>& targets,
                         const BindContext& ctx, BoundSelect* bound,
                         std::vector<bool>* select_has_explicit_alias,
                         std::span<const LogicalType> fallback_col_types = {}) {
  bool seen_star = false;
  for (size_t idx = 0; idx < targets.size(); ++idx) {
    const ast::TargetEntry& target = targets[idx];
    auto expanded = TryExpandStarTarget(
        target, ctx, /*allow_no_tables=*/false, &bound->select_list,
        select_has_explicit_alias);
    if (!expanded.ok()) {
      return expanded.status();
    }
    if (expanded.value()) {
      seen_star = true;
      continue;
    }

    const LogicalType expected_type =
        (!seen_star && targets.size() == fallback_col_types.size())
            ? fallback_col_types[idx]
            : LogicalType{TypeId::SQL_NULL};
    auto bound_expr = BindExpr(*target.expr, ctx, expected_type);
    if (!bound_expr.ok()) {
      return bound_expr.status();
    }

    bound->select_list.push_back(BoundSelectItem{
        InferOutputColumnName(target),
        std::move(bound_expr.value()),
    });
    select_has_explicit_alias->push_back(!target.alias.empty());
  }
  return Status::Ok();
}

constexpr size_t kMaxExpandedGroupingSets = 4096;

// Binds one `GROUP BY` expression, resolving PostgreSQL integer ordinals
// (`1..select_list.size()`) and fallback SELECT output aliases cleanly.
Result<std::unique_ptr<BoundExpr>> BindSingleGroupByExpr(
    const ast::Expr& gb_ast, const BindContext& ctx, const BoundSelect& bound) {
  if (gb_ast.kind == ast::ExprKind::LITERAL) {
    const Value& lit_val = static_cast<const ast::LiteralExpr&>(gb_ast).value;
    if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                              lit_val.Type().id == TypeId::INT8)) {
      const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                              ? static_cast<int64_t>(lit_val.GetInt4())
                              : lit_val.GetInt8();
      if (pos < 1 || static_cast<size_t>(pos) > bound.select_list.size()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "GROUP BY position " + std::to_string(pos) +
                " is not in select list");
      }
      const BoundExpr* target_expr =
          bound.select_list[static_cast<size_t>(pos - 1)].expr.get();
      if (ContainsAggregate(target_expr)) {
        return Status::Error(
            SqlState::GROUPING_ERROR,
            "aggregate functions are not allowed in GROUP BY");
      }
      if (ContainsWindow(target_expr)) {
        return Status::Error(
            SqlState::WINDOWING_ERROR,
            "window functions are not allowed in GROUP BY");
      }
      return target_expr->Clone();
    }
  }

  auto gb_res = BindExpr(gb_ast, ctx);
  if (!gb_res.ok() &&
      gb_res.status().sql_state() == SqlState::UNDEFINED_COLUMN &&
      gb_ast.kind == ast::ExprKind::COLUMN_REF) {
    const auto& cr = static_cast<const ast::ColumnRefExpr&>(gb_ast);
    if (cr.schema_name.empty() && cr.table_name.empty()) {
      auto alias_res = FindUniqueSelectAliasExpr(
          bound.select_list, cr.column_name, "GROUP BY");
      if (!alias_res.ok()) {
        return alias_res.status();
      }
      if (alias_res.value() != nullptr) {
        if (ContainsAggregate(alias_res.value())) {
          return Status::Error(
              SqlState::GROUPING_ERROR,
              "aggregate functions are not allowed in GROUP BY");
        }
        if (ContainsWindow(alias_res.value())) {
          return Status::Error(
              SqlState::WINDOWING_ERROR,
              "window functions are not allowed in GROUP BY");
        }
        return alias_res.value()->Clone();
      }
    }
  }
  return gb_res;
}

// Interns a bound grouping expression into `bound->group_by` (deduplicating via
// `BoundExprEquals`) and returns its 0-based slot index.
size_t InternGroupByExpr(std::unique_ptr<BoundExpr> expr, BoundSelect* bound) {
  for (size_t i = 0; i < bound->group_by.size(); ++i) {
    if (bound->group_by[i] != nullptr &&
        BoundExprEquals(*bound->group_by[i], *expr)) {
      return i;
    }
  }
  const size_t idx = bound->group_by.size();
  bound->group_by.push_back(std::move(expr));
  return idx;
}

// Computes the sorted, deduplicated union of two grouping-set index vectors.
std::vector<size_t> UnionGroupingIndexSets(const std::vector<size_t>& a,
                                           const std::vector<size_t>& b) {
  std::vector<size_t> out;
  out.reserve(a.size() + b.size());
  out.insert(out.end(), a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// Cartesian product of two lists of expanded grouping sets with strict
// `kMaxExpandedGroupingSets` (4096) overflow protection (`54000`).
Result<std::vector<std::vector<size_t>>> CartesianProductGroupingSets(
    const std::vector<std::vector<size_t>>& lhs,
    const std::vector<std::vector<size_t>>& rhs) {
  if (!lhs.empty() && rhs.size() > kMaxExpandedGroupingSets / lhs.size()) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "number of grouping sets exceeds maximum (4096)");
  }

  std::vector<std::vector<size_t>> out;
  out.reserve(lhs.size() * rhs.size());
  for (const auto& a : lhs) {
    for (const auto& b : rhs) {
      out.push_back(UnionGroupingIndexSets(a, b));
    }
  }
  return out;
}

// Recursively expands one `ast::GroupingSetItem` into a list of canonical
// grouping-set index vectors referencing `bound->group_by`.
Result<std::vector<std::vector<size_t>>> ExpandGroupingSetItem(
    const ast::GroupingSetItem& item, const BindContext& ctx,
    BoundSelect* bound) {
  switch (item.kind) {
    case ast::GroupingSetKind::EMPTY:
      return std::vector<std::vector<size_t>>{{}};

    case ast::GroupingSetKind::SIMPLE: {
      std::vector<size_t> set;
      set.reserve(item.exprs.size());
      for (const auto& expr_ast : item.exprs) {
        auto gb_res = BindSingleGroupByExpr(*expr_ast, ctx, *bound);
        if (!gb_res.ok()) {
          return gb_res.status();
        }
        set.push_back(InternGroupByExpr(std::move(gb_res.value()), bound));
      }
      std::sort(set.begin(), set.end());
      set.erase(std::unique(set.begin(), set.end()), set.end());
      return std::vector<std::vector<size_t>>{std::move(set)};
    }

    case ast::GroupingSetKind::ROLLUP: {
      // `ROLLUP(c_0, ..., c_{k-1})` produces `k + 1` prefix unions from
      // `c_0 ∪ ... ∪ c_{k-1}` down to `{}`.
      std::vector<std::vector<std::vector<size_t>>> child_expansions;
      child_expansions.reserve(item.children.size());
      for (const ast::GroupingSetItem& child : item.children) {
        auto c_res = ExpandGroupingSetItem(child, ctx, bound);
        if (!c_res.ok()) {
          return c_res.status();
        }
        child_expansions.push_back(std::move(c_res.value()));
      }

      // Build cumulative prefix products: `prefixes[p]` = product of `0..p-1`.
      std::vector<std::vector<std::vector<size_t>>> prefixes;
      prefixes.reserve(child_expansions.size() + 1);
      prefixes.push_back(std::vector<std::vector<size_t>>{{}});
      for (const auto& c_exp : child_expansions) {
        auto prod_res = CartesianProductGroupingSets(prefixes.back(), c_exp);
        if (!prod_res.ok()) {
          return prod_res.status();
        }
        prefixes.push_back(std::move(prod_res.value()));
      }

      std::vector<std::vector<size_t>> out;
      for (size_t p = prefixes.size(); p > 0; --p) {
        if (out.size() + prefixes[p - 1].size() > kMaxExpandedGroupingSets) {
          return Status::Error(
              SqlState::PROGRAM_LIMIT_EXCEEDED,
              "number of grouping sets exceeds maximum (4096)");
        }
        for (auto& s : prefixes[p - 1]) {
          out.push_back(std::move(s));
        }
      }
      return out;
    }

    case ast::GroupingSetKind::CUBE: {
      // `CUBE(c_0, ..., c_{k-1})` produces the Cartesian product of
      // `(c_i, {})` for each element `c_i` (`2^k` subsets).
      if (item.children.size() > 12) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "number of grouping sets exceeds maximum (4096)");
      }
      std::vector<std::vector<size_t>> out{{}};
      for (const ast::GroupingSetItem& child : item.children) {
        auto c_res = ExpandGroupingSetItem(child, ctx, bound);
        if (!c_res.ok()) {
          return c_res.status();
        }
        std::vector<std::vector<size_t>> with_empty = std::move(c_res.value());
        with_empty.push_back(std::vector<size_t>{});
        auto prod_res = CartesianProductGroupingSets(out, with_empty);
        if (!prod_res.ok()) {
          return prod_res.status();
        }
        out = std::move(prod_res.value());
      }
      return out;
    }

    case ast::GroupingSetKind::SETS: {
      std::vector<std::vector<size_t>> out;
      for (const ast::GroupingSetItem& child : item.children) {
        auto c_res = ExpandGroupingSetItem(child, ctx, bound);
        if (!c_res.ok()) {
          return c_res.status();
        }
        if (out.size() + c_res.value().size() > kMaxExpandedGroupingSets) {
          return Status::Error(
              SqlState::PROGRAM_LIMIT_EXCEEDED,
              "number of grouping sets exceeds maximum (4096)");
        }
        for (auto& s : c_res.value()) {
          out.push_back(std::move(s));
        }
      }
      return out;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown GroupingSetKind");
}

Status BindGroupByClause(const ast::SelectStmt& stmt, const BindContext& ctx,
                         BoundSelect* bound) {
  if (!stmt.grouping_sets.empty()) {
    std::vector<std::vector<size_t>> expanded{{}};
    for (const ast::GroupingSetItem& item : stmt.grouping_sets) {
      auto item_res = ExpandGroupingSetItem(item, ctx, bound);
      if (!item_res.ok()) {
        return item_res.status();
      }
      auto prod_res = CartesianProductGroupingSets(expanded, item_res.value());
      if (!prod_res.ok()) {
        return prod_res.status();
      }
      expanded = std::move(prod_res.value());
    }

    if (stmt.group_by_distinct) {
      std::vector<std::vector<size_t>> deduped;
      deduped.reserve(expanded.size());
      for (auto& s : expanded) {
        bool seen = false;
        for (const auto& existing : deduped) {
          if (existing == s) {
            seen = true;
            break;
          }
        }
        if (!seen) {
          deduped.push_back(std::move(s));
        }
      }
      expanded = std::move(deduped);
    }

    bound->grouping_sets = std::move(expanded);
    return Status::Ok();
  }

  bound->group_by.reserve(stmt.group_by.size());
  for (const auto& gb_ast : stmt.group_by) {
    auto gb_res = BindSingleGroupByExpr(*gb_ast, ctx, *bound);
    if (!gb_res.ok()) {
      return gb_res.status();
    }
    bound->group_by.push_back(std::move(gb_res.value()));
  }
  return Status::Ok();
}

// Validates and binds `group_by_indices` on every `BoundGroupingExpr` in
// `select_list`, `having_expr`, and `order_by` (stopping at nested subqueries)
// and collects the deduplicated set into `bound->grouping_funcs`.
Status ResolveAndValidateGroupingFuncs(BoundSelect* bound) {
  Status err = Status::Ok();

  auto process_expr = [&](std::unique_ptr<BoundExpr>& root) {
    if (!err.ok() || root == nullptr) {
      return;
    }
    TransformBoundExpr(root, [&](std::unique_ptr<BoundExpr>& node) {
      if (!err.ok()) {
        return VisitControl::STOP;
      }
      if (node->kind != BoundExprKind::GROUPING_FUNC) {
        return VisitControl::CONTINUE;
      }

      auto& gf = static_cast<BoundGroupingExpr&>(*node);
      gf.group_by_indices.clear();
      gf.group_by_indices.reserve(gf.args.size());

      for (const auto& arg : gf.args) {
        size_t match_idx = bound->group_by.size();
        for (size_t i = 0; i < bound->group_by.size(); ++i) {
          if (bound->group_by[i] != nullptr && arg != nullptr &&
              BoundExprEquals(*arg, *bound->group_by[i])) {
            match_idx = i;
            break;
          }
        }
        if (match_idx == bound->group_by.size()) {
          err = Status::Error(
              SqlState::GROUPING_ERROR,
              "arguments to GROUPING must be grouping expressions of the "
              "associated query level");
          return VisitControl::STOP;
        }
        gf.group_by_indices.push_back(match_idx);
      }

      bool already_recorded = false;
      for (const auto& existing : bound->grouping_funcs) {
        if (existing != nullptr && BoundExprEquals(*existing, gf)) {
          already_recorded = true;
          break;
        }
      }
      if (!already_recorded) {
        bound->grouping_funcs.push_back(gf.CloneGrouping());
      }
      return VisitControl::SKIP_CHILDREN;
    });
  };

  for (BoundSelectItem& item : bound->select_list) {
    process_expr(item.expr);
  }
  process_expr(bound->having_expr);
  for (BoundOrderByItem& ob : bound->order_by) {
    process_expr(ob.expr);
  }
  for (std::unique_ptr<BoundWindowExpr>& w : bound->windows) {
    if (w == nullptr || !err.ok()) {
      continue;
    }
    for (auto& a : w->args) process_expr(a);
    process_expr(w->filter_expr);
    for (auto& p : w->partition_by) process_expr(p);
    for (auto& ob : w->order_by) process_expr(ob.expr);
    process_expr(w->frame.start.offset);
    process_expr(w->frame.end.offset);
  }
  return err;
}

// Binds `ORDER BY`:
//   - Integer constant literal `1..select_list.size()` -> ordinal clone.
//   - Bare unqualified identifier matching `select_list` output name ->
//     alias clone (`42702` if multiple distinct expressions share the alias).
//   - Otherwise bind in `FROM` scope (allowing aggregates).
//   - Resolve PostgreSQL default `nulls_first`: `is_desc ? true : false`.
Status BindOrderByClause(const std::vector<ast::OrderByItem>& order_by,
                         const BindContext& ctx,
                         const std::vector<bool>& select_has_explicit_alias,
                         BoundSelect* bound) {
  bound->order_by.reserve(order_by.size());
  for (const ast::OrderByItem& ob : order_by) {
    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;

    if (ob.expr->kind == ast::ExprKind::LITERAL) {
      const Value& lit_val =
          static_cast<const ast::LiteralExpr&>(*ob.expr).value;
      if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                lit_val.Type().id == TypeId::INT8)) {
        const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                ? static_cast<int64_t>(lit_val.GetInt4())
                                : lit_val.GetInt8();
        if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "ORDER BY position " + std::to_string(pos) +
                  " is not in select list");
        }
        bound->order_by.push_back(BoundOrderByItem{
            bound->select_list[static_cast<size_t>(pos - 1)].expr->Clone(),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    if (ob.expr->kind == ast::ExprKind::COLUMN_REF) {
      const auto& cr = static_cast<const ast::ColumnRefExpr&>(*ob.expr);
      if (cr.schema_name.empty() && cr.table_name.empty()) {
        auto alias_res = FindUniqueSelectAliasExpr(
            bound->select_list, cr.column_name, "ORDER BY");
        if (alias_res.ok()) {
          if (alias_res.value() != nullptr) {
            bound->order_by.push_back(BoundOrderByItem{
                alias_res.value()->Clone(),
                ob.is_desc,
                nulls_first,
            });
            continue;
          }
        } else {
          // If inferred target names collide without explicit `AS` aliases
          // (e.g. `SELECT id, a.id, b.id FROM a FULL JOIN b USING (id) ORDER BY id`),
          // allow unambiguous `FROM`-scope column resolution to disambiguate.
          bool any_explicit_alias = false;
          for (size_t i = 0; i < bound->select_list.size(); ++i) {
            if (bound->select_list[i].name == cr.column_name &&
                select_has_explicit_alias[i]) {
              any_explicit_alias = true;
              break;
            }
          }
          if (any_explicit_alias) {
            return alias_res.status();
          }
          auto from_col = BindExpr(*ob.expr, ctx);
          if (!from_col.ok()) {
            return alias_res.status();
          }
          bound->order_by.push_back(BoundOrderByItem{
              std::move(from_col.value()),
              ob.is_desc,
              nulls_first,
          });
          continue;
        }
      }
    }

    auto ob_res = BindExpr(*ob.expr, ctx);
    if (!ob_res.ok()) {
      return ob_res.status();
    }
    bound->order_by.push_back(BoundOrderByItem{
        std::move(ob_res.value()),
        ob.is_desc,
        nulls_first,
    });
  }
  return Status::Ok();
}

Status ValidateGroupedSelect(const BoundSelect& bound) {
  const bool is_agg_query = !bound.group_by.empty() ||
                            !bound.grouping_sets.empty() ||
                            !bound.aggregates.empty() ||
                            !bound.grouping_funcs.empty() ||
                            bound.having_expr != nullptr;
  if (!is_agg_query) {
    return Status::Ok();
  }

  for (const BoundSelectItem& item : bound.select_list) {
    Status st = ValidateGroupedExpr(item.expr.get(), bound.group_by);
    if (!st.ok()) {
      return st;
    }
  }
  Status hst = ValidateGroupedExpr(bound.having_expr.get(), bound.group_by);
  if (!hst.ok()) {
    return hst;
  }
  for (const BoundOrderByItem& ob : bound.order_by) {
    Status ost = ValidateGroupedExpr(ob.expr.get(), bound.group_by);
    if (!ost.ok()) {
      return ost;
    }
  }
  return Status::Ok();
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

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(ref);
      const bool left_nullable =
          is_nullable_outer_side || (j.join_type == JoinType::RIGHT ||
                                     j.join_type == JoinType::FULL);
      const bool right_nullable =
          is_nullable_outer_side || (j.join_type == JoinType::LEFT ||
                                     j.join_type == JoinType::FULL);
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

Status BindLockingClauses(const std::vector<ast::LockingClause>& clauses,
                          const BoundSelect& bound, bool has_window_clause,
                          std::vector<BoundRowLockTarget>* out_targets) {
  if (!bound.group_by.empty() || !bound.grouping_sets.empty() ||
      !bound.aggregates.empty() || !bound.grouping_funcs.empty() ||
      !bound.windows.empty() || has_window_clause ||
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
                                 RowLockMode mode,
                                 LockWaitPolicy wait_policy) {
    for (BoundRowLockTarget& existing : *out_targets) {
      if (existing.table_index == base_ref.table_index) {
        if (static_cast<uint8_t>(mode) >
            static_cast<uint8_t>(existing.mode)) {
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
        return Status::Error(
            SqlState::AMBIGUOUS_COLUMN,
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

      add_or_merge_target(*leaf.base_ref, clause.mode, clause.wait_policy);
    }
  }

  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Cross-Module Table & Select Entry Points
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundTableRef>> BindTableExpr(
    const ast::TableExpr& node, const CatalogView& catalog, ParamBindState* params,
    const CteScope* cte_scope, const BindContext* parent_ctx,
    BindContext* out_ctx, const BindContext* lateral_ctx,
    const BindContext* forbidden_lateral_ctx, ViewExpandState* view_state) {
  out_ctx->params = params;
  out_ctx->parent = parent_ctx;
  out_ctx->cte_scope = cte_scope;
  out_ctx->catalog = catalog;
  out_ctx->view_expand_state = view_state;

  if (node.kind == ast::TableExprKind::TABLE_REF) {
    const auto& tr = static_cast<const ast::TableRefExpr&>(node).ref;

    // Unqualified table references check lexical CTE scope first so CTEs
    // shadow base and virtual tables while explicit `schema.tbl` bypasses
    // CTE scope and targets catalog tables directly (matching PostgreSQL).
    if (tr.schema_name.empty() && cte_scope != nullptr) {
      const auto it = cte_scope->entries.find(tr.table_name);
      if (it != cte_scope->entries.end()) {
        return BindCteReference(it->second, tr.table_name, tr.alias, catalog,
                                params, parent_ctx, out_ctx, view_state);
      }
    }

    return BindCatalogOrVirtualTable(tr, catalog, out_ctx, nullptr, view_state);
  }

  if (node.kind == ast::TableExprKind::SUBQUERY) {
    const auto& sub_ast = static_cast<const ast::SubqueryTableExpr&>(node);
    if (sub_ast.alias.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "subquery in FROM must have an alias");
    }
    if (sub_ast.query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: SubqueryTableExpr missing query");
    }

    // Derived tables in `FROM` count as subqueries for PostgreSQL `42P19`
    // recursive-reference checks.
    CteScope sub_cte_scope;
    const CteScope* sub_cte_ptr = cte_scope;
    if (cte_scope != nullptr) {
      sub_cte_scope = ForbidWorkTablesInScope(*cte_scope, "a subquery");
      sub_cte_ptr = &sub_cte_scope;
    }

    // Only `LATERAL` derived tables see sibling `FROM` relations (`lateral_ctx`).
    const bool use_lateral_scope =
        (sub_ast.is_lateral && lateral_ctx != nullptr &&
         !lateral_ctx->tables.empty());
    const BindContext* sub_parent = use_lateral_scope ? lateral_ctx : parent_ctx;

    auto sub_res = BindSubqueryRelation(
        *sub_ast.query, sub_ast.col_aliases, sub_ast.alias, sub_ast.alias,
        /*is_cte=*/false, catalog, params, sub_cte_ptr, sub_parent, out_ctx,
        view_state);
    if (!sub_res.ok()) {
      if (sub_ast.is_lateral && forbidden_lateral_ctx != nullptr &&
          !forbidden_lateral_ctx->tables.empty() &&
          IsLateralScopeMissingError(sub_res.status())) {
        BindContext probe_ctx;
        probe_ctx.params = params;
        probe_ctx.parent = parent_ctx;
        probe_ctx.cte_scope = sub_cte_ptr;
        probe_ctx.catalog = catalog;
        probe_ctx.view_expand_state = view_state;
        if (use_lateral_scope) {
          AppendLateralScopeBindings(*lateral_ctx, &probe_ctx);
        }
        AppendLateralScopeBindings(*forbidden_lateral_ctx, &probe_ctx);
        BindContext dummy_out;
        if (BindSubqueryRelation(*sub_ast.query, sub_ast.col_aliases,
                                 sub_ast.alias, sub_ast.alias, /*is_cte=*/false,
                                 catalog, params, sub_cte_ptr, &probe_ctx,
                                 &dummy_out, view_state)
                .ok()) {
          return MakeForbiddenLateralJoinError();
        }
      }
      return sub_res.status();
    }

    std::unique_ptr<BoundSubqueryTableRef> bound_sub_ref =
        std::move(sub_res.value());
    if (use_lateral_scope && bound_sub_ref->subquery != nullptr) {
      std::set<ColumnBinding> lat_bindings;
      bool any_outer = false;
      CollectSelectOuterBindings(*bound_sub_ref->subquery, /*target_depth=*/1,
                                 &lat_bindings, &any_outer);
      if (!lat_bindings.empty()) {
        bound_sub_ref->is_lateral = true;
        bound_sub_ref->lateral_outer_bindings.assign(lat_bindings.begin(),
                                                     lat_bindings.end());
      } else {
        // Redundant `LATERAL`: collapse the unused sibling frame so any outer
        // query references remain at exact `outer_depth`.
        DecrementOuterDepthsInSelect(bound_sub_ref->subquery.get(),
                                     /*min_depth=*/2);
        bound_sub_ref->is_lateral = false;
      }
    }

    return std::move(bound_sub_ref);
  }

  if (node.kind == ast::TableExprKind::TABLE_FUNC) {
    return BindTableFuncExpr(static_cast<const ast::TableFuncExpr&>(node),
                             catalog, params, cte_scope, parent_ctx, out_ctx,
                             lateral_ctx, forbidden_lateral_ctx, view_state);
  }

  return BindJoinTableExpr(static_cast<const ast::JoinTableExpr&>(node),
                           catalog, params, cte_scope, parent_ctx, out_ctx,
                           lateral_ctx, forbidden_lateral_ctx, view_state);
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
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "cyclic window definition for window \"" + name +
                               "\"");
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
        return Status::Error(SqlState::WINDOWING_ERROR,
                             "cannot override PARTITION BY clause of window \"" +
                                 raw.ref_name + "\"");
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
      flat.order_by =
          !raw.order_by.empty() ? &raw.order_by : parent.order_by;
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

Result<std::unique_ptr<BoundSelect>> BindSelectNode(
    const ast::SelectStmt& stmt, const CatalogView& catalog, ParamBindState* params,
    const CteScope* outer_cte_scope, const BindContext* parent_ctx,
    std::span<const LogicalType> fallback_col_types,
    ViewExpandState* view_state) {
  auto bound = std::make_unique<BoundSelect>();
  bound->is_distinct = stmt.distinct;

  CteScope local_cte_scope;
  if (Status st = BuildLocalCteScope(stmt.ctes, stmt.with_recursive, catalog,
                                     params, outer_cte_scope, parent_ctx,
                                     &local_cte_scope, &bound->ctes,
                                     view_state);
      !st.ok()) {
    return st;
  }

  BindContext ctx;
  ctx.params = params;
  ctx.parent = parent_ctx;
  ctx.cte_scope = &local_cte_scope;
  ctx.catalog = catalog;
  ctx.view_expand_state = view_state;

  if (stmt.set_op != ast::SetOpKind::NONE) {
    return BindUnionSelect(stmt, catalog, params, &local_cte_scope, parent_ctx,
                           ctx, std::move(bound), fallback_col_types,
                           view_state);
  }

  if (!stmt.values_rows.empty()) {
    return BindValuesSelect(stmt, params, ctx, std::move(bound),
                            fallback_col_types);
  }

  if (Status st = BindSelectFromClause(stmt, catalog, params, local_cte_scope,
                                       parent_ctx, &ctx, bound.get(),
                                       view_state);
      !st.ok()) {
    return st;
  }

  // 1. Bind `WHERE` before target expressions, disallowing aggregates (42803)
  //    and window functions (42P20).
  ctx.allow_aggregates = false;
  ctx.allow_windows = false;
  ctx.collected_aggs = nullptr;
  ctx.collected_windows = nullptr;
  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  // 1b. Resolve named `WINDOW` definitions for `SELECT` and `ORDER BY`.
  std::unordered_map<std::string, ResolvedWindowSpec> resolved_windows;
  if (!stmt.window_clause.empty()) {
    auto nw_res = ResolveNamedWindows(stmt.window_clause);
    if (!nw_res.ok()) {
      return nw_res.status();
    }
    resolved_windows = std::move(nw_res.value());
    ctx.named_windows = &resolved_windows;
  }

  // 2. Bind `SELECT` target list and expand `*` / `t.*` / `s.t.*` in FROM
  //    order (excluding hidden `_rowid`, and coalescing `USING` columns in
  //    unqualified `*`), collecting aggregates and window functions.
  ctx.allow_aggregates = true;
  ctx.allow_windows = true;
  ctx.collected_aggs = &bound->aggregates;
  ctx.collected_windows = &bound->windows;
  std::vector<bool> select_has_explicit_alias;
  if (Status st = BindSelectTargets(stmt.targets, ctx, bound.get(),
                                    &select_has_explicit_alias,
                                    fallback_col_types);
      !st.ok()) {
    return st;
  }

  // 3. Bind `GROUP BY` / `GROUPING SETS` / `ROLLUP` / `CUBE` (disallowing
  //    aggregates and window functions; resolving integer ordinals and aliases).
  ctx.allow_aggregates = false;
  ctx.allow_windows = false;
  ctx.collected_aggs = nullptr;
  ctx.collected_windows = nullptr;
  if (Status st = BindGroupByClause(stmt, ctx, bound.get()); !st.ok()) {
    return st;
  }

  // 4. Bind `HAVING` (aggregates & `GROUPING(...)` allowed; windows rejected).
  ctx.allow_aggregates = true;
  ctx.allow_windows = false;
  ctx.collected_aggs = &bound->aggregates;
  ctx.collected_windows = nullptr;
  auto having_res = BindBooleanPredicate(stmt.having.get(), ctx, "HAVING");
  if (!having_res.ok()) {
    return having_res.status();
  }
  bound->having_expr = std::move(having_res.value());

  // 5. Bind `ORDER BY` (aggregates, `GROUPING(...)`, and windows allowed).
  ctx.allow_windows = true;
  ctx.collected_windows = &bound->windows;
  if (Status st = BindOrderByClause(stmt.order_by, ctx,
                                    select_has_explicit_alias, bound.get());
      !st.ok()) {
    return st;
  }

  // 5b. Validate & collect `GROUPING(...)` expressions against `bound->group_by`.
  if (Status st = ResolveAndValidateGroupingFuncs(bound.get()); !st.ok()) {
    return st;
  }

  // 6. Validate grouping completeness whenever the query uses `GROUP BY`,
  //    aggregates, or `HAVING`.
  if (Status st = ValidateGroupedSelect(*bound); !st.ok()) {
    return st;
  }

  // 7. Bind & validate `LIMIT` and `OFFSET` expressions (coerced to `INT8`;
  //    no aggregates or windows permitted).
  ctx.allow_aggregates = false;
  ctx.allow_windows = false;
  ctx.collected_aggs = nullptr;
  ctx.collected_windows = nullptr;
  auto lim_res = BindLimitOrOffset(stmt.limit.get(), ctx, "LIMIT");
  if (!lim_res.ok()) {
    return lim_res.status();
  }
  bound->limit = std::move(lim_res.value());

  auto off_res = BindLimitOrOffset(stmt.offset.get(), ctx, "OFFSET");
  if (!off_res.ok()) {
    return off_res.status();
  }
  bound->offset = std::move(off_res.value());

  // 8. Validate and bind optional `FOR UPDATE / FOR SHARE` locking clauses.
  if (!stmt.locking_clauses.empty()) {
    if (Status lc_st = BindLockingClauses(stmt.locking_clauses, *bound,
                                          !stmt.window_clause.empty(),
                                          &bound->row_locks);
        !lc_st.ok()) {
      return lc_st;
    }
  }

  return bound;
}

Result<std::unique_ptr<BoundStatement>> BindSelect(
    const ast::SelectStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, ViewExpandState* view_state) {
  auto res = BindSelectNode(stmt, catalog, params, /*outer_cte_scope=*/nullptr,
                            /*parent_ctx=*/nullptr, /*fallback_col_types=*/{},
                            view_state);
  if (!res.ok()) {
    return res.status();
  }
  return std::move(res.value());
}

std::string InferOutputColumnName(const ast::TargetEntry& target) {
  if (!target.alias.empty()) {
    return target.alias;
  }

  const ast::Expr* cur = target.expr.get();
  while (cur != nullptr && cur->kind == ast::ExprKind::TYPE_CAST) {
    cur = static_cast<const ast::TypeCastExpr*>(cur)->arg.get();
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COLUMN_REF) {
    return static_cast<const ast::ColumnRefExpr*>(cur)->column_name;
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::CASE) {
    return "case";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COALESCE) {
    return "coalesce";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::FUNC_CALL) {
    return static_cast<const ast::FuncCallExpr*>(cur)->func_name;
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::GROUPING_FUNC) {
    return "grouping";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::SUBQUERY) {
    return (static_cast<const ast::SubqueryExpr*>(cur)->sub_kind ==
            ast::SubqueryKind::EXISTS)
               ? "exists"
               : "?column?";
  }
  return "?column?";
}

}  // namespace rocksql::binder_detail
