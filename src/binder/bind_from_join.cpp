// =============================================================================
// binder/bind_from_join.cpp — FROM Relations, Views, TVFs & Join Trees
// =============================================================================
//
// Implements `FROM`-clause binding for persistent `Catalog` tables, virtual
// `pg_catalog` tables, expanded views (with recursion guard), derived
// subqueries, CTE references, table-valued functions (`LATERAL` scoping),
// and `JOIN ... ON / USING` trees (`BindTableExpr`).
// =============================================================================

#include "binder/binder_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/types/timezone.hpp"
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

}  // namespace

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
            std::to_string(sub.select_list.size()) + " columns available but " +
            std::to_string(col_aliases.size()) + " columns specified");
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
static Result<std::unique_ptr<BoundSubqueryTableRef>> BindSubqueryRelation(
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
      out_ctx, TableBinding{"", "", alias, std::move(rel_cols), table_index});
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
    ParamBindState* params, const BindContext* parent_ctx, BindContext* out_ctx,
    ViewExpandState* view_state) {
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

  auto bind_virtual = [&](const VirtualTable* vtable)
      -> Result<std::unique_ptr<BoundTableRef>> {
    Status st = AddRelationBinding(
        out_ctx, TableBinding{"pg_catalog", std::string(vtable->name), tr.alias,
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
    const bool allow_internal =
        (view_state != nullptr && view_state->allow_internal_backing_access);
    if (!allow_internal &&
        (table->is_internal_backing ||
         table->schema_name == Catalog::kInternalSchemaName)) {
      return Status::Error(SqlState::INSUFFICIENT_PRIVILEGE,
                           "permission denied for internal relation \"" +
                               table->schema_name + "." + table->table_name +
                               "\"");
    }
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
      auto checks_res = BindTableCheckConstraints(*table, table_index, catalog);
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
    ViewExpandState* vs =
        (view_state != nullptr) ? view_state : &fallback_state;

    if (vs->active_view_ids.contains(view->view_id)) {
      return Status::Error(
          SqlState::INVALID_TABLE_DEFINITION,
          "infinite recursion detected in rules for relation \"" +
              view->view_name + "\"");
    }
    if (vs->depth >= ViewExpandState::kMaxDepth) {
      return Status::Error(SqlState::STATEMENT_TOO_COMPLEX,
                           "view expansion depth limit (" +
                               std::to_string(ViewExpandState::kMaxDepth) +
                               ") exceeded for view \"" + view->view_name +
                               "\"");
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
      return Status::Error(SqlState::INTERNAL_ERROR,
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
                                    /*outer_cte_scope=*/nullptr,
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
      if (bound_sub->select_list[i].expr->return_type !=
          view->columns[i].type) {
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

    const std::string sub_alias = tr.alias.empty() ? view->view_name : tr.alias;
    return std::make_unique<BoundSubqueryTableRef>(
        std::move(bound_sub), sub_alias, std::move(col_names), table_index);
  }

  if (rel.kind == ResolvedRelationKind::MATVIEW && rel.matview != nullptr) {
    const std::shared_ptr<const MaterializedViewCatalogEntry>& mv = rel.matview;
    ViewExpandState fallback_state;
    ViewExpandState* vs =
        (view_state != nullptr) ? view_state : &fallback_state;

    if (vs->collect_deps && vs->depth == 0) {
      vs->direct_dep_matview_ids.push_back(mv->matview_id);
      vs->nested_view_table_indices.insert(table_index);
    }

    auto make_watermark_value = [&]() -> Value {
      if (mv->bucket_spec.ts_type_id == TypeId::TIMESTAMPTZ) {
        return Value::MakeTimestampTz(mv->materialized_watermark);
      }
      if (mv->bucket_spec.ts_type_id == TypeId::INT8) {
        return Value::MakeInt8(mv->materialized_watermark);
      }
      return Value::MakeTimestamp(mv->materialized_watermark);
    };

    // Case 1: `realtime = off` -> read directly from the materialized backing
    // table (rejecting unpopulated MVs with SQLSTATE `55000`).
    if (!mv->policy.realtime) {
      if (!mv->is_populated) {
        return Status::Errorf(SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
                              "materialized view \"{}\" has not been populated",
                              mv->view_name);
      }
      auto backing_res = catalog.GetTableById(mv->backing_table_id);
      if (!backing_res.ok() || backing_res.value() == nullptr) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "backing table {} for materialized view \"{}\" is missing",
            mv->backing_table_id, mv->view_name);
      }
      const std::shared_ptr<const TableCatalogEntry>& backing_tbl =
          backing_res.value();

      Status st = AddRelationBinding(
          out_ctx,
          TableBinding{mv->schema_name, mv->view_name, tr.alias,
                       MakeBaseTableColumns(*backing_tbl), table_index});
      if (!st.ok()) {
        return st;
      }
      if (out_base_tbl != nullptr) {
        *out_base_tbl = nullptr;
      }
      return std::make_unique<BoundBaseTableRef>(
          backing_tbl, tr.alias.empty() ? mv->view_name : tr.alias,
          table_index);
    }

    // Parse and bind the defining `SELECT` query over `source_table` using
    // `mv->source_schema_name` as the isolated search_path.
    auto bind_live_defining_query =
        [&]() -> Result<std::unique_ptr<BoundSelect>> {
      auto parsed_res = Parser::Parse(mv->query_sql);
      if (!parsed_res.ok() || parsed_res.value().size() != 1 ||
          parsed_res.value()[0]->kind != ast::StmtKind::SELECT) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "failed to parse defining query of materialized view \"{}\"",
            mv->view_name);
      }
      const auto& inner_sel =
          static_cast<const ast::SelectStmt&>(*parsed_res.value()[0]);

      const std::vector<std::string> src_sp = {mv->source_schema_name};
      const CatalogView src_catalog = catalog.WithSearchPath(src_sp);
      ViewExpandState inner_vs;
      inner_vs.depth = vs->depth + 1;
      auto live_res = BindSelectNode(inner_sel, src_catalog, /*params=*/nullptr,
                                     /*outer_cte_scope=*/nullptr,
                                     /*parent_ctx=*/nullptr,
                                     /*fallback_col_types=*/{}, &inner_vs);
      if (!live_res.ok()) {
        return live_res.status();
      }
      std::unique_ptr<BoundSelect> live = std::move(live_res).value();
      if (live->select_list.size() != mv->columns.size()) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "defining query of materialized view \"{}\" diverged from catalog "
            "schema",
            mv->view_name);
      }
      for (size_t i = 0; i < mv->columns.size(); ++i) {
        if (live->select_list[i].expr->return_type != mv->columns[i].type) {
          live->select_list[i].expr = EnsureCast(
              std::move(live->select_list[i].expr), mv->columns[i].type);
        }
        live->select_list[i].name = mv->columns[i].name;
      }
      return live;
    };

    std::vector<BoundRelationColumn> rel_cols;
    std::vector<std::string> col_names;
    rel_cols.reserve(mv->columns.size());
    col_names.reserve(mv->columns.size());
    for (const ViewColumnDef& col : mv->columns) {
      rel_cols.push_back(BoundRelationColumn{col.name, col.type});
      col_names.push_back(col.name);
    }

    // Case 2: `realtime = on` and no materialized watermark yet -> execute
    // defining query live over `source_table`.
    if (!mv->has_materialized_watermark) {
      auto live_res = bind_live_defining_query();
      if (!live_res.ok()) {
        return live_res.status();
      }

      Status st = AddRelationBinding(
          out_ctx, TableBinding{mv->schema_name, mv->view_name, tr.alias,
                                std::move(rel_cols), table_index});
      if (!st.ok()) {
        return st;
      }
      if (out_base_tbl != nullptr) {
        *out_base_tbl = nullptr;
      }
      const std::string sub_alias = tr.alias.empty() ? mv->view_name : tr.alias;
      return std::make_unique<BoundSubqueryTableRef>(
          std::move(live_res.value()), sub_alias, std::move(col_names),
          table_index);
    }

    // Case 3: `realtime = on` with materialized watermark `W` -> strict
    // single-watermark fusion:
    //   `backing_table (bucket < W) UNION ALL live_source (ts >= W)`
    // (with `-26h` padding + exact `bucket >= W` for DST-capable timezones).
    auto backing_res = catalog.GetTableById(mv->backing_table_id);
    if (!backing_res.ok() || backing_res.value() == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "backing table {} for materialized view \"{}\" is missing",
          mv->backing_table_id, mv->view_name);
    }
    const std::shared_ptr<const TableCatalogEntry>& backing_tbl =
        backing_res.value();

    const Value w_val = make_watermark_value();

    // Build Left Branch: `SELECT col_0..col_{k-1} FROM backing_table WHERE
    // bucket < W`.
    const uint64_t left_tbl_idx = AllocateTableIndex();
    auto left_sel = std::make_unique<BoundSelect>();
    left_sel->table = backing_tbl;
    left_sel->from_ref = std::make_unique<BoundBaseTableRef>(
        backing_tbl, backing_tbl->table_name, left_tbl_idx);
    left_sel->select_list.reserve(mv->columns.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(mv->columns.size()); ++i) {
      left_sel->select_list.push_back(BoundSelectItem{
          mv->columns[i].name,
          std::make_unique<BoundColumnRefExpr>(ColumnBinding{left_tbl_idx, i},
                                               mv->columns[i].type,
                                               mv->columns[i].name),
      });
    }
    const uint32_t b_idx = mv->bucket_spec.bucket_col_idx;
    left_sel->where_expr = std::make_unique<BoundBinaryExpr>(
        BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(ColumnBinding{left_tbl_idx, b_idx},
                                             mv->columns[b_idx].type,
                                             mv->columns[b_idx].name),
        std::make_unique<BoundConstantExpr>(w_val));

    // Build Right Branch: defining query with `ts_col >= W` (or DST-padded
    // `ts_col >= W - 26h AND bucket_expr >= W`) conjoined onto `WHERE`.
    auto live_res = bind_live_defining_query();
    if (!live_res.ok()) {
      return live_res.status();
    }
    std::unique_ptr<BoundSelect> right_sel = std::move(live_res).value();
    if (right_sel->from_ref == nullptr ||
        right_sel->from_ref->kind != BoundTableRefKind::BASE_TABLE ||
        right_sel->table == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "materialized view \"{}\" live branch missing base source table",
          mv->view_name);
    }
    const auto& src_ref =
        static_cast<const BoundBaseTableRef&>(*right_sel->from_ref);
    const auto ts_col_opt =
        right_sel->table->FindColumnIndex(mv->bucket_spec.ts_col_name);
    if (!ts_col_opt.has_value()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "time column \"{}\" missing from source table of materialized view "
          "\"{}\"",
          mv->bucket_spec.ts_col_name, mv->view_name);
    }
    const uint32_t ts_col_idx = *ts_col_opt;
    const LogicalType ts_type = right_sel->table->columns[ts_col_idx].type;

    bool needs_dst_pad = false;
    if (!mv->bucket_spec.timezone_name.empty() &&
        mv->bucket_spec.ts_type_id == TypeId::TIMESTAMPTZ) {
      auto tz_res = ResolveTimeZone(mv->bucket_spec.timezone_name);
      if (tz_res.ok() && tz_res.value() != nullptr &&
          !tz_res.value()->is_fixed()) {
        needs_dst_pad = true;
      }
    }

    std::unique_ptr<BoundExpr> tail_pred;
    if (needs_dst_pad) {
      constexpr int64_t kDstPadUsecs = 26LL * 3600LL * 1'000'000LL;
      const int64_t padded_w =
          (mv->materialized_watermark >
           std::numeric_limits<int64_t>::min() + kDstPadUsecs)
              ? (mv->materialized_watermark - kDstPadUsecs)
              : std::numeric_limits<int64_t>::min();
      auto ts_ge_pad = std::make_unique<BoundBinaryExpr>(
          BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{src_ref.table_index, ts_col_idx}, ts_type,
              mv->bucket_spec.ts_col_name),
          std::make_unique<BoundConstantExpr>(
              Value::MakeTimestampTz(padded_w)));
      auto bucket_ge_w = std::make_unique<BoundBinaryExpr>(
          BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
          right_sel->select_list[b_idx].expr->Clone(),
          std::make_unique<BoundConstantExpr>(w_val));
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(std::move(ts_ge_pad));
      args.push_back(std::move(bucket_ge_w));
      tail_pred = std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(args));
    } else {
      tail_pred = std::make_unique<BoundBinaryExpr>(
          BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{src_ref.table_index, ts_col_idx}, ts_type,
              mv->bucket_spec.ts_col_name),
          std::make_unique<BoundConstantExpr>(w_val));
    }

    if (right_sel->where_expr != nullptr) {
      std::vector<std::unique_ptr<BoundExpr>> conj;
      conj.push_back(std::move(right_sel->where_expr));
      conj.push_back(std::move(tail_pred));
      right_sel->where_expr =
          std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(conj));
    } else {
      right_sel->where_expr = std::move(tail_pred);
    }

    // Combine Left and Right into `UNION ALL`.
    const uint64_t union_tbl_idx = AllocateTableIndex();
    auto union_sel = std::make_unique<BoundSelect>();
    union_sel->set_op = ast::SetOpKind::UNION_ALL;
    union_sel->set_left = std::move(left_sel);
    union_sel->set_right = std::move(right_sel);
    union_sel->select_list.reserve(mv->columns.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(mv->columns.size()); ++i) {
      union_sel->select_list.push_back(BoundSelectItem{
          mv->columns[i].name,
          std::make_unique<BoundColumnRefExpr>(ColumnBinding{union_tbl_idx, i},
                                               mv->columns[i].type,
                                               mv->columns[i].name),
      });
    }

    Status st = AddRelationBinding(
        out_ctx, TableBinding{mv->schema_name, mv->view_name, tr.alias,
                              std::move(rel_cols), table_index});
    if (!st.ok()) {
      return st;
    }
    if (out_base_tbl != nullptr) {
      *out_base_tbl = nullptr;
    }
    const std::string sub_alias = tr.alias.empty() ? mv->view_name : tr.alias;
    return std::make_unique<BoundSubqueryTableRef>(
        std::move(union_sel), sub_alias, std::move(col_names), table_index);
  }

  if (rel.kind == ResolvedRelationKind::SEQUENCE) {
    return Status::Error(
        SqlState::WRONG_OBJECT_TYPE,
        "cannot select from sequence \"" + tr.table_name + "\"");
  }

  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "relation \"" +
          (tr.schema_name.empty() ? tr.table_name
                                  : (tr.schema_name + "." + tr.table_name)) +
          "\" does not exist");
}

// Decrements every `BoundOuterColRefExpr::outer_depth >= min_depth` by `1`
// inside `expr` (depth-aware across nested `BoundSubqueryExpr`s and `LATERAL`
// table refs). Used when a `LATERAL` derived table, table function, or
// `JSON_TABLE` binds against a sibling `lateral_ctx` frame without actually
// referencing any sibling columns, collapsing the unused frame so ancestor
// depths stay exact.
namespace {
void DecrementOuterDepthsInSelect(BoundSelect* sel, uint32_t min_depth);
}  // namespace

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

namespace {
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
}  // namespace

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

namespace {

Result<std::unique_ptr<BoundTableRef>> BindTableFuncExpr(
    const ast::TableFuncExpr& tf, const CatalogView& catalog,
    ParamBindState* params, const CteScope* cte_scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    const BindContext* lateral_ctx = nullptr,
    const BindContext* forbidden_lateral_ctx = nullptr,
    ViewExpandState* view_state = nullptr) {
  const TableFunction* fn =
      FunctionRegistry::Instance().LookupTable(tf.func_name);
  if (fn == nullptr) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: table function '" + tf.func_name + "'");
  }
  if (fn->resolve == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TableFunction '" + std::string(fn->name) +
                             "' missing resolve handler");
  }

  if (!tf.col_defs.empty() && !fn->accepts_coldeflist) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "a column definition list is only allowed for functions returning "
        "\"record\"");
  }

  // Resolve any `AS alias(c1 t1, ...)` column definitions upfront against the
  // catalog so every `resolve` invocation sees concrete `LogicalType`s,
  // rejecting duplicate column names with PostgreSQL `42701`.
  std::vector<BoundColDef> resolved_col_defs;
  resolved_col_defs.reserve(tf.col_defs.size());
  std::unordered_set<std::string_view> seen_coldef_names;
  seen_coldef_names.reserve(tf.col_defs.size());
  for (const ast::TableFuncColDef& cd : tf.col_defs) {
    if (!seen_coldef_names.insert(cd.name).second) {
      return Status::Error(
          SqlState::DUPLICATE_COLUMN,
          "column name \"" + cd.name +
              "\" specified more than once in column definition list");
    }
    auto resolved_t = Binder::ResolveTypeRef(cd.type_ref, catalog);
    if (!resolved_t.ok()) {
      return resolved_t.status();
    }
    resolved_col_defs.push_back(
        BoundColDef{cd.name, std::move(resolved_t.value())});
  }

  struct BoundTableFuncOutcome {
    std::vector<std::unique_ptr<BoundExpr>> bound_args;
    std::vector<TableFuncColumn> columns;
    std::shared_ptr<const TableFuncBindData> bind_data;
    std::vector<uint32_t> referenced_table_ids;
  };

  // Binds `tf.args` and resolves `TableFunction` via its AST-free `resolve`
  // callback.
  auto invoke_table_bind =
      [fn, &tf, &catalog, &resolved_col_defs](
          const BindContext& target_ctx) -> Result<BoundTableFuncOutcome> {
    const size_t nargs = tf.args.size();
    std::vector<std::unique_ptr<BoundExpr>> bound_args(nargs);

    FunctionBindInput input;
    input.func_name = tf.func_name;
    input.catalog = &catalog;
    input.col_defs = resolved_col_defs;
    input.args.resize(nargs);

    for (size_t i = 0; i < nargs; ++i) {
      const LogicalType hint =
          (fn->arg_hint != nullptr)
              ? fn->arg_hint(i, nargs, input.args, LogicalType{TypeId::INVALID})
              : LogicalType{TypeId::INVALID};

      auto arg_res = BindExpr(*tf.args[i], target_ctx, hint);
      if (!arg_res.ok()) {
        return arg_res.status();
      }

      std::unique_ptr<BoundExpr> bound = std::move(arg_res.value());
      input.args[i] = BuildBoundArgInfo(*tf.args[i], *bound);
      bound_args[i] = std::move(bound);
    }

    auto resolved_res = fn->resolve(*fn, input);
    if (!resolved_res.ok()) {
      return resolved_res.status();
    }
    TableFuncResolveResult resolved = std::move(resolved_res.value());

    if (Status st = ApplyBoundArgActions(&bound_args, resolved.arg_actions,
                                         target_ctx.params);
        !st.ok()) {
      return st;
    }

    BoundTableFuncOutcome out;
    out.bound_args = std::move(bound_args);
    out.columns = std::move(resolved.columns);
    out.bind_data = std::move(resolved.bind_data);
    out.referenced_table_ids = std::move(resolved.referenced_table_ids);
    return out;
  };

  // Enforce declared argument count bounds centrally before invoking the
  // function-specific binder so custom TVFs cannot accidentally accept invalid
  // arities.
  if (tf.args.size() < fn->min_args || tf.args.size() > fn->max_args) {
    std::string expected = (fn->min_args == fn->max_args)
                               ? std::to_string(fn->min_args)
                               : (std::to_string(fn->min_args) + " to " +
                                  std::to_string(fn->max_args));
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + std::string(fn->name) + " expects " +
                             expected + " argument(s), got " +
                             std::to_string(tf.args.size()));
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

  auto bind_res = invoke_table_bind(arg_ctx);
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
      if (invoke_table_bind(probe_arg_ctx).ok()) {
        return MakeForbiddenLateralJoinError();
      }
    }
    return bind_res.status();
  }
  BoundTableFuncOutcome bound = std::move(bind_res.value());
  if (bound.columns.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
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

  // When `WITH ORDINALITY` is requested, append the synthetic 1-based `INT8`
  // `"ordinality"` column BEFORE applying `AS alias(c1, c2, ...)` renames so
  // callers can alias both the base columns and the ordinality column per PG.
  if (tf.with_ordinality) {
    bound.columns.push_back(
        TableFuncColumn{"ordinality", LogicalType{TypeId::INT8}});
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
  } else if (bound.columns.size() == 1 && !tf.alias.empty() &&
             tf.col_defs.empty()) {
    bound.columns[0].name = eff_alias;
  }

  std::vector<BoundRelationColumn> rel_cols;
  rel_cols.reserve(bound.columns.size());
  for (const TableFuncColumn& col : bound.columns) {
    rel_cols.push_back(BoundRelationColumn{col.name, col.type});
  }

  const uint64_t table_index = AllocateTableIndex();
  TableBinding binding{
      "pg_catalog",        std::string(fn->name), eff_alias,
      std::move(rel_cols), table_index,
  };
  if (Status st = AddRelationBinding(out_ctx, std::move(binding)); !st.ok()) {
    return st;
  }

  if (view_state != nullptr && view_state->collect_deps &&
      view_state->depth == 0) {
    for (uint32_t tid : bound.referenced_table_ids) {
      if (tid != 0u) {
        view_state->direct_dep_table_ids.push_back(tid);
      }
    }
  }

  return std::make_unique<BoundTableFuncRef>(
      fn, std::move(bound.bound_args), std::move(bound.bind_data), eff_alias,
      std::move(bound.columns), table_index, eff_is_lateral,
      std::move(lateral_outer_bindings), std::move(bound.referenced_table_ids),
      tf.with_ordinality);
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
      return Status::Error(SqlState::SYNTAX_ERROR,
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

    auto eq_res =
        BindComparisonPair(BinaryOp::EQ, "=", std::move(l_expr),
                           std::move(r_expr), nullptr, nullptr, nullptr);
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
  auto left_res =
      BindTableExpr(*join.left, catalog, params, left_cte_ptr, parent_ctx,
                    &left_ctx, lateral_ctx, forbidden_lateral_ctx, view_state);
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
  auto right_res =
      BindTableExpr(*join.right, catalog, params, right_cte_ptr, parent_ctx,
                    &right_ctx, rhs_lat_ptr, rhs_forb_ptr, view_state);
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

}  // namespace

Result<std::unique_ptr<BoundTableRef>> BindTableExpr(
    const ast::TableExpr& node, const CatalogView& catalog,
    ParamBindState* params, const CteScope* cte_scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    const BindContext* lateral_ctx, const BindContext* forbidden_lateral_ctx,
    ViewExpandState* view_state) {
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
    const BindContext* sub_parent =
        use_lateral_scope ? lateral_ctx : parent_ctx;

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

  if (node.kind == ast::TableExprKind::JSON_TABLE) {
    return BindJsonTableExpr(static_cast<const ast::JsonTableExpr&>(node),
                             catalog, params, cte_scope, parent_ctx, out_ctx,
                             lateral_ctx, forbidden_lateral_ctx, view_state);
  }

  return BindJoinTableExpr(static_cast<const ast::JoinTableExpr&>(node),
                           catalog, params, cte_scope, parent_ctx, out_ctx,
                           lateral_ctx, forbidden_lateral_ctx, view_state);
}

}  // namespace rocksql::binder_detail
