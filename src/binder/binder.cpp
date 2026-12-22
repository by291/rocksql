// =============================================================================
// binder/binder.cpp — Statement Binding Driver & Relation Scope Management
// =============================================================================
//
// Houses:
//   - Public `Binder::Bind` and `Binder::BindWithParams` entry points (running
//     fixed-point `$1..$n` positional parameter inference and validation)
//   - Top-level statement dispatch (`BindStatement`):
//       - DDL (`CREATE`/`DROP TABLE`, `CREATE`/`DROP INDEX`)
//       - DML (`INSERT`, `UPDATE`, `DELETE`)
//       - Utility & transaction control (`BEGIN`, `COMMIT`, `ROLLBACK`,
//         `EXPLAIN`, `VACUUM`, `ANALYZE`)
//   - Shared `BindContext` relation-binding and qualifier-resolution helpers
//     declared in `src/binder/binder_internal.hpp`
//
// Expression binding lives in `src/binder/bind_expr.cpp`, built-in/`pg_catalog`
// function dispatch in `src/binder/bind_functions.cpp`, and relational `SELECT`
// binding in `src/binder/bind_select.cpp`.
// =============================================================================

#include "binder/binder.hpp"
#include "binder/binder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "binder/parsed_expr_cache.hpp"
#include "catalog/partition_directory.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "function/function_registry.hpp"
#include "parser/parser.hpp"

namespace rocksql {

namespace binder_detail {
namespace {

// Checks whether a `[schema_qual.]table_qual` qualifier matches `binding`
// following PostgreSQL scoping:
//   - When `binding` has an alias `AS a`, ONLY `a.col` (with NO schema prefix)
//     matches; the underlying table name and `schema.a` are shadowed.
//   - Otherwise, `table_qual` must match `binding.table_name` and optional
//     `schema_qual` must match `binding.schema_name`.
bool MatchesTableQualifier(std::string_view schema_qual,
                           std::string_view table_qual,
                           const TableBinding& binding) noexcept {
  if (!binding.alias.empty()) {
    return schema_qual.empty() && table_qual == binding.alias;
  }
  if (table_qual != binding.table_name) {
    return false;
  }
  return schema_qual.empty() || schema_qual == binding.schema_name;
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Relation Scope & Catalog Helpers
// -----------------------------------------------------------------------------

uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

std::string NormalizeSchemaName(std::string_view schema) {
  return schema.empty() ? std::string(Catalog::kDefaultSchema)
                        : std::string(schema);
}

std::string_view EffectiveBindingName(const TableBinding& binding) noexcept {
  return !binding.alias.empty() ? std::string_view(binding.alias)
                                : std::string_view(binding.table_name);
}

std::vector<BoundRelationColumn> MakeBaseTableColumns(
    const TableCatalogEntry& table) {
  const uint32_t user_col_count = UserColumnCount(table);
  std::vector<BoundRelationColumn> cols;
  cols.reserve(user_col_count);
  for (uint32_t i = 0; i < user_col_count; ++i) {
    cols.push_back(
        BoundRelationColumn{table.columns[i].name, table.columns[i].type});
  }
  return cols;
}

Status RejectVirtualCatalogWrite(const CatalogView& catalog,
                                 std::string_view schema,
                                 std::string_view table_name,
                                 std::string_view action) {
  if (schema == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot " + std::string(action) +
                             " system catalog relation \"pg_catalog." +
                             std::string(table_name) + "\"");
  }
  if (schema.empty()) {
    auto rel_res = catalog.ResolveRelation("", table_name);
    if (rel_res.ok() &&
        rel_res.value().kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot " + std::string(action) +
                               " system catalog relation \"" +
                               std::string(table_name) + "\"");
    }
  }
  return Status::Ok();
}

Status AddTableBinding(BindContext* ctx, TableBinding binding) {
  const std::string_view eff_name = EffectiveBindingName(binding);
  for (const TableBinding& existing : ctx->tables) {
    if (EffectiveBindingName(existing) == eff_name) {
      return Status::Error(SqlState::DUPLICATE_ALIAS,
                           "table name \"" + std::string(eff_name) +
                               "\" specified more than once");
    }
  }
  ctx->tables.push_back(std::move(binding));
  return Status::Ok();
}

Status AddRelationBinding(BindContext* ctx, TableBinding binding) {
  std::vector<OutputColumnBinding> out_cols;
  out_cols.reserve(binding.columns.size());
  for (uint32_t i = 0; i < static_cast<uint32_t>(binding.columns.size()); ++i) {
    const BoundRelationColumn& col = binding.columns[i];
    out_cols.push_back(OutputColumnBinding{
        col.name,
        std::make_shared<BoundColumnRefExpr>(
            ColumnBinding{binding.table_index, i}, col.type, col.name),
    });
  }

  Status st = AddTableBinding(ctx, std::move(binding));
  if (!st.ok()) {
    return st;
  }

  for (OutputColumnBinding& col : out_cols) {
    ctx->columns.push_back(std::move(col));
  }
  return Status::Ok();
}

Result<const TableBinding*> ResolveTableBinding(std::string_view schema_qual,
                                                std::string_view table_qual,
                                                const BindContext& ctx) {
  const std::string ref_name =
      schema_qual.empty()
          ? std::string(table_qual)
          : std::string(schema_qual) + "." + std::string(table_qual);

  const TableBinding* match = nullptr;
  for (const TableBinding& b : ctx.tables) {
    if (MatchesTableQualifier(schema_qual, table_qual, b)) {
      if (match != nullptr) {
        return Status::Error(
            SqlState::DUPLICATE_ALIAS,
            "table reference \"" + ref_name + "\" is ambiguous");
      }
      match = &b;
    }
  }

  if (match == nullptr) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "missing FROM-clause entry for table \"" + ref_name + "\"");
  }
  return match;
}

// Returns true when `expr` contains a subquery node (`0A000` in `DEFAULT` and
// `CHECK` expressions).
bool ExprContainsSubquery(const BoundExpr& expr) noexcept {
  return AnyBoundExpr(expr, [](const BoundExpr& node) {
    return node.kind == BoundExprKind::SUBQUERY;
  });
}

// Returns true when `expr` contains a positional `$n` parameter (`42601` in
// `CREATE TABLE` `DEFAULT` and `CHECK` expressions).
bool ExprContainsParam(const BoundExpr& expr) noexcept {
  return AnyBoundExpr(expr, [](const BoundExpr& node) {
    return node.kind == BoundExprKind::PARAM;
  });
}

// Synthesizes a bound expression evaluating the default value for `col`:
//   - `IDENTITY` columns invoke `nextval(INT8(PgSequenceOid(identity_seq_id)))`
//     (cast to `INT4` for 32-bit integer columns), avoiding string-lookup
//     overhead and remaining resilient across future sequence renames.
//   - Columns with persisted `default_expr_sql` (including `SERIAL` columns)
//     re-parse via `Parser::ParseExpr`, bind in an empty `BindContext`, and
//     coerce to `col.type`.
//   - Columns with neither yield typed SQL `NULL`.
Result<std::unique_ptr<BoundExpr>> BindColumnDefaultExprInternal(
    const ColumnDef& col, const CatalogView& catalog) {
  if (col.identity != IdentityKind::NONE) {
    const ScalarFunction* nextval_fn =
        FunctionRegistry::Instance().LookupScalar("nextval");
    if (nextval_fn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: missing built-in nextval() function");
    }

    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::make_unique<BoundConstantExpr>(
        Value::MakeInt8(PgSequenceOid(col.identity_seq_id))));
    std::unique_ptr<BoundExpr> call = std::make_unique<BoundScalarFuncExpr>(
        nextval_fn, LogicalType{TypeId::INT8}, std::move(args));
    if (col.type.id != TypeId::INT8) {
      call = std::make_unique<BoundCastExpr>(std::move(call), col.type);
    }
    return call;
  }

  if (col.default_expr_sql.has_value()) {
    auto parsed_res =
        ParsedExprCache::Instance().GetOrParseExpr(*col.default_expr_sql);
    if (!parsed_res.ok()) {
      return parsed_res.status();
    }

    BindContext empty_ctx;
    empty_ctx.allow_aggregates = false;
    empty_ctx.catalog = catalog;

    auto bound_res = BindExpr(*parsed_res.value(), empty_ctx, col.type);
    if (!bound_res.ok()) {
      return bound_res.status();
    }

    return CoerceForAssignment(std::move(bound_res.value()),
                               *parsed_res.value(), col.type);
  }

  return std::unique_ptr<BoundExpr>(
      std::make_unique<BoundConstantExpr>(Value::Null(col.type)));
}

// Re-parses and binds every table-level / column-level `CHECK` constraint
// persisted on `table` against `table`'s user-visible columns under
// `table_index`.
Result<std::vector<BoundCheckConstraint>> BindTableCheckConstraints(
    const TableCatalogEntry& table, uint64_t table_index,
    const CatalogView& catalog, bool include_child_local) {
  std::vector<BoundCheckConstraint> out;

  auto bind_checks_for_relation = [&](const TableCatalogEntry& rel,
                                      bool only_non_inherited,
                                      uint32_t target_tid) -> Status {
    if (rel.check_constraints.empty()) {
      return Status::Ok();
    }

    BindContext chk_ctx;
    chk_ctx.allow_aggregates = false;
    chk_ctx.catalog = catalog;
    if (Status st = AddRelationBinding(
            &chk_ctx, TableBinding{rel.schema_name, rel.table_name, "",
                                   MakeBaseTableColumns(rel), table_index});
        !st.ok()) {
      return st;
    }

    for (const CheckConstraintDef& def : rel.check_constraints) {
      if (only_non_inherited && def.is_inherited) {
        continue;
      }
      auto parsed_res =
          ParsedExprCache::Instance().GetOrParseExpr(def.expr_sql);
      if (!parsed_res.ok()) {
        return parsed_res.status();
      }

      auto bound_res =
          BindExpr(*parsed_res.value(), chk_ctx, LogicalType{TypeId::BOOLEAN});
      if (!bound_res.ok()) {
        return bound_res.status();
      }

      std::unique_ptr<BoundExpr> expr = std::move(bound_res.value());
      if (expr->return_type.id != TypeId::BOOLEAN &&
          expr->return_type.id != TypeId::SQL_NULL) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "argument of CHECK must be type boolean, not type {}",
            expr->return_type.Name());
      }
      if (expr->return_type.id == TypeId::SQL_NULL) {
        expr = binder_detail::EnsureCast(std::move(expr),
                                         LogicalType{TypeId::BOOLEAN});
      }

      out.push_back(BoundCheckConstraint{def.name, std::move(expr),
                                         def.created_commit_ts, target_tid});
    }
    return Status::Ok();
  };

  if (Status st = bind_checks_for_relation(table, /*only_non_inherited=*/false,
                                           /*target_tid=*/0u);
      !st.ok()) {
    return st;
  }

  // For partitioned parent DML (`INSERT`/`UPDATE`), also bind child-local
  // (`!is_inherited`) CHECK constraints tagged with each child's `table_id` so
  // `PhysicalPartitionInsert` / `PhysicalPartitionUpdate` enforce them on
  // routed rows (omitted for `SELECT` contradiction pruning where a single
  // child's local CHECK does not hold across sibling partitions).
  if (include_child_local && table.IsPartitionedParent()) {
    if (auto dir = catalog.GetPartitionDirectory(table.table_id);
        dir != nullptr) {
      for (uint32_t child_tid : dir->all_child_ids()) {
        auto child_res = catalog.GetTableById(child_tid);
        if (!child_res.ok() || child_res.value() == nullptr) {
          continue;
        }
        if (Status st = bind_checks_for_relation(
                *child_res.value(), /*only_non_inherited=*/true, child_tid);
            !st.ok()) {
          return st;
        }
      }
    }
  }

  return out;
}

// Resolves a DML or `ANALYZE` target relation through `Catalog::ResolveRelation`:
//   - Base table -> returns `TableCatalogEntry`
//   - View -> `0A000 FEATURE_NOT_SUPPORTED` ("cannot <action> view")
//   - Virtual `pg_catalog` -> `0A000 FEATURE_NOT_SUPPORTED`
//   - Sequence -> `42809 WRONG_OBJECT_TYPE`
//   - Missing -> `42P01 UNDEFINED_TABLE` (or `3F000` if explicit schema absent)
Result<std::shared_ptr<const TableCatalogEntry>> ResolveDmlTargetTable(
    const CatalogView& catalog, std::string_view schema,
    std::string_view table_name, std::string_view action,
    bool allow_internal_backing) {
  if (Status st =
          RejectVirtualCatalogWrite(catalog, schema, table_name, action);
      !st.ok()) {
    return st;
  }

  auto rel_res = catalog.ResolveRelation(schema, table_name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();

  if (rel.kind == ResolvedRelationKind::TABLE && rel.table != nullptr) {
    if (!allow_internal_backing &&
        (rel.table->is_internal_backing ||
         rel.table->schema_name == Catalog::kInternalSchemaName)) {
      return Status::Error(SqlState::INSUFFICIENT_PRIVILEGE,
                           "permission denied for internal relation \"" +
                               rel.table->schema_name + "." +
                               rel.table->table_name + "\"");
    }
    return rel.table;
  }
  if (rel.kind == ResolvedRelationKind::VIEW) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot " + std::string(action) + " view \"" +
                             std::string(table_name) + "\"");
  }
  if (rel.kind == ResolvedRelationKind::MATVIEW) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "cannot " + std::string(action) +
                             " materialized view \"" + std::string(table_name) +
                             "\"");
  }
  if (rel.kind == ResolvedRelationKind::SEQUENCE) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + std::string(table_name) + "\" is not a table");
  }
  if (rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot " + std::string(action) +
                             " system catalog relation \"" +
                             std::string(table_name) + "\"");
  }

  return Status::Error(SqlState::UNDEFINED_TABLE,
                       "relation \"" +
                           (schema.empty() ? std::string(table_name)
                                           : (std::string(schema) + "." +
                                              std::string(table_name))) +
                           "\" does not exist");
}

// Binds `ANALYZE [table]`, validating the target table if specified (`42P01`).
}  // namespace binder_detail

namespace {

using namespace binder_detail;

Result<std::unique_ptr<BoundStatement>> BindAnalyze(
    const ast::AnalyzeStmt& stmt, const CatalogView& catalog) {
  if (!stmt.table.has_value()) {
    return std::make_unique<BoundAnalyze>();
  }

  auto table_res = ResolveDmlTargetTable(catalog, stmt.table->schema_name,
                                         stmt.table->table_name, "analyze");
  if (!table_res.ok()) {
    return table_res.status();
  }
  return std::make_unique<BoundAnalyze>(std::move(table_res.value()));
}

// -----------------------------------------------------------------------------
// Schema & View DDL Binders + Exact Direct Column Dependency Extraction
// -----------------------------------------------------------------------------

void CollectViewSelectDepsImpl(
    const BoundSelect& sel, const binder_detail::ViewExpandState& view_state,
    std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
    std::vector<uint32_t>* out_type_ids);

// Recursively walks a bound scalar expression tree inside a `CREATE VIEW`
// query, recording `(table_id, col_id)` for every `BoundColumnRefExpr` or
// `BoundOuterColRefExpr` whose `table_index` belongs to a depth-0 base table
// referenced directly by the view definition.
void CollectViewExprDeps(const BoundExpr* expr,
                         const binder_detail::ViewExpandState& view_state,
                         std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
                         std::vector<uint32_t>* out_type_ids = nullptr) {
  if (expr == nullptr) {
    return;
  }
  CollectTypeOidsFromType(expr->return_type, out_type_ids);

  auto record_binding = [&](const ColumnBinding& binding) {
    const auto it = view_state.direct_base_tables.find(binding.table_index);
    if (it == view_state.direct_base_tables.end() || it->second == nullptr) {
      return;
    }
    const TableCatalogEntry& tbl = *it->second;
    if (binding.column_index < tbl.columns.size()) {
      out_cols->emplace_back(tbl.table_id,
                             tbl.columns[binding.column_index].col_id);
    }
  };

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
      return;

    case BoundExprKind::COLUMN_REF:
      record_binding(static_cast<const BoundColumnRefExpr&>(*expr).binding);
      return;

    case BoundExprKind::OUTER_COLUMN_REF:
      record_binding(static_cast<const BoundOuterColRefExpr&>(*expr).binding);
      return;

    case BoundExprKind::UNARY:
      CollectViewExprDeps(static_cast<const BoundUnaryExpr&>(*expr).arg.get(),
                          view_state, out_cols, out_type_ids);
      return;

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
      CollectViewExprDeps(bin.left.get(), view_state, out_cols, out_type_ids);
      CollectViewExprDeps(bin.right.get(), view_state, out_cols, out_type_ids);
      return;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      for (const auto& a : b.args) {
        CollectViewExprDeps(a.get(), view_state, out_cols, out_type_ids);
      }
      return;
    }

    case BoundExprKind::NULL_TEST:
      CollectViewExprDeps(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), view_state,
          out_cols, out_type_ids);
      return;

    case BoundExprKind::CAST:
      CollectViewExprDeps(static_cast<const BoundCastExpr&>(*expr).arg.get(),
                          view_state, out_cols, out_type_ids);
      return;

    case BoundExprKind::CASE: {
      const auto& c = static_cast<const BoundCaseExpr&>(*expr);
      for (const BoundCaseWhen& w : c.whens) {
        CollectViewExprDeps(w.cond.get(), view_state, out_cols, out_type_ids);
        CollectViewExprDeps(w.result.get(), view_state, out_cols, out_type_ids);
      }
      CollectViewExprDeps(c.else_expr.get(), view_state, out_cols,
                          out_type_ids);
      return;
    }

    case BoundExprKind::COALESCE: {
      const auto& c = static_cast<const BoundCoalesceExpr&>(*expr);
      for (const auto& a : c.args) {
        CollectViewExprDeps(a.get(), view_state, out_cols, out_type_ids);
      }
      return;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(*expr);
      for (const auto& a : fn.args) {
        CollectViewExprDeps(a.get(), view_state, out_cols, out_type_ids);
      }
      return;
    }

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      for (const auto& a : agg.args) {
        CollectViewExprDeps(a.get(), view_state, out_cols, out_type_ids);
      }
      for (const BoundOrderByItem& ob : agg.order_by) {
        CollectViewExprDeps(ob.expr.get(), view_state, out_cols, out_type_ids);
      }
      CollectViewExprDeps(agg.filter_expr.get(), view_state, out_cols,
                          out_type_ids);
      return;
    }

    case BoundExprKind::GROUPING_FUNC: {
      const auto& gf = static_cast<const BoundGroupingExpr&>(*expr);
      for (const auto& a : gf.args) {
        CollectViewExprDeps(a.get(), view_state, out_cols, out_type_ids);
      }
      return;
    }

    case BoundExprKind::GAPFILL_FUNC: {
      const auto& gf = static_cast<const BoundGapfillExpr&>(*expr);
      CollectViewExprDeps(gf.arg.get(), view_state, out_cols, out_type_ids);
      return;
    }

    case BoundExprKind::WINDOW: {
      const auto& w = static_cast<const BoundWindowExpr&>(*expr);
      for (const auto& a : w.args) {
        CollectViewExprDeps(a.get(), view_state, out_cols, out_type_ids);
      }
      CollectViewExprDeps(w.filter_expr.get(), view_state, out_cols,
                          out_type_ids);
      for (const auto& p : w.partition_by) {
        CollectViewExprDeps(p.get(), view_state, out_cols, out_type_ids);
      }
      for (const BoundOrderByItem& ob : w.order_by) {
        CollectViewExprDeps(ob.expr.get(), view_state, out_cols, out_type_ids);
      }
      CollectViewExprDeps(w.frame.start.offset.get(), view_state, out_cols,
                          out_type_ids);
      CollectViewExprDeps(w.frame.end.offset.get(), view_state, out_cols,
                          out_type_ids);
      return;
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      CollectViewExprDeps(sub.test_expr.get(), view_state, out_cols,
                          out_type_ids);
      if (sub.subquery != nullptr) {
        CollectViewSelectDepsImpl(*sub.subquery, view_state, out_cols,
                                  out_type_ids);
      }
      return;
    }

    case BoundExprKind::JSON_EXPR: {
      const auto& je = static_cast<const BoundJsonExpr&>(*expr);
      CollectViewExprDeps(je.context_expr.get(), view_state, out_cols,
                          out_type_ids);
      CollectViewExprDeps(je.path_expr.get(), view_state, out_cols,
                          out_type_ids);
      for (const auto& p : je.passing) {
        CollectViewExprDeps(p.expr.get(), view_state, out_cols, out_type_ids);
      }
      CollectViewExprDeps(je.on_empty_expr.get(), view_state, out_cols,
                          out_type_ids);
      CollectViewExprDeps(je.on_error_expr.get(), view_state, out_cols,
                          out_type_ids);
      return;
    }
  }
}

// Walks a `BoundTableRef` tree while stopping at `BoundSubqueryTableRef` nodes
// representing expanded child views (`nested_view_table_indices`) so an outer
// view records dependencies on the child view rather than duplicating the
// child view's transitive base-table columns.
void CollectViewTableRefDeps(
    const BoundTableRef* ref, const binder_detail::ViewExpandState& view_state,
    std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
    std::vector<uint32_t>* out_type_ids) {
  if (ref == nullptr) {
    return;
  }

  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return;

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      CollectViewTableRefDeps(j.left.get(), view_state, out_cols, out_type_ids);
      CollectViewTableRefDeps(j.right.get(), view_state, out_cols,
                              out_type_ids);
      CollectViewExprDeps(j.condition.get(), view_state, out_cols,
                          out_type_ids);
      return;
    }

    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (view_state.nested_view_table_indices.contains(sub.table_index)) {
        return;
      }
      if (sub.subquery != nullptr) {
        CollectViewSelectDepsImpl(*sub.subquery, view_state, out_cols,
                                  out_type_ids);
      }
      return;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& arg : tf.args) {
        CollectViewExprDeps(arg.get(), view_state, out_cols, out_type_ids);
      }
      return;
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(*ref);
      CollectViewExprDeps(jt.context_expr.get(), view_state, out_cols,
                          out_type_ids);
      for (const BoundJsonPassingArg& p : jt.passing) {
        CollectViewExprDeps(p.expr.get(), view_state, out_cols, out_type_ids);
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          binder_detail::CollectTypeOidsFromType(col.type, out_type_ids);
          CollectViewExprDeps(col.on_empty_expr.get(), view_state, out_cols,
                              out_type_ids);
          CollectViewExprDeps(col.on_error_expr.get(), view_state, out_cols,
                              out_type_ids);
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

void CollectViewSelectDepsImpl(
    const BoundSelect& sel, const binder_detail::ViewExpandState& view_state,
    std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
    std::vector<uint32_t>* out_type_ids) {
  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr) {
      CollectViewSelectDepsImpl(*cte->query, view_state, out_cols,
                                out_type_ids);
    }
    if (cte->anchor_query != nullptr) {
      CollectViewSelectDepsImpl(*cte->anchor_query, view_state, out_cols,
                                out_type_ids);
    }
    if (cte->recursive_query != nullptr) {
      CollectViewSelectDepsImpl(*cte->recursive_query, view_state, out_cols,
                                out_type_ids);
    }
    for (const BoundOrderByItem& ob : cte->recursive_order_by) {
      CollectViewExprDeps(ob.expr.get(), view_state, out_cols, out_type_ids);
    }
    CollectViewExprDeps(cte->recursive_limit.get(), view_state, out_cols,
                        out_type_ids);
    CollectViewExprDeps(cte->recursive_offset.get(), view_state, out_cols,
                        out_type_ids);
  }

  if (sel.set_left != nullptr) {
    CollectViewSelectDepsImpl(*sel.set_left, view_state, out_cols,
                              out_type_ids);
  }
  if (sel.set_right != nullptr) {
    CollectViewSelectDepsImpl(*sel.set_right, view_state, out_cols,
                              out_type_ids);
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      CollectViewExprDeps(cell.get(), view_state, out_cols, out_type_ids);
    }
  }

  CollectViewTableRefDeps(sel.from_ref.get(), view_state, out_cols,
                          out_type_ids);

  for (const BoundSelectItem& item : sel.select_list) {
    CollectViewExprDeps(item.expr.get(), view_state, out_cols, out_type_ids);
  }
  CollectViewExprDeps(sel.where_expr.get(), view_state, out_cols, out_type_ids);
  for (const auto& gb : sel.group_by) {
    CollectViewExprDeps(gb.get(), view_state, out_cols, out_type_ids);
  }
  for (const auto& agg : sel.aggregates) {
    CollectViewExprDeps(agg.get(), view_state, out_cols, out_type_ids);
  }
  CollectViewExprDeps(sel.having_expr.get(), view_state, out_cols,
                      out_type_ids);
  for (const BoundOrderByItem& ob : sel.order_by) {
    CollectViewExprDeps(ob.expr.get(), view_state, out_cols, out_type_ids);
  }
  CollectViewExprDeps(sel.limit.get(), view_state, out_cols, out_type_ids);
  CollectViewExprDeps(sel.offset.get(), view_state, out_cols, out_type_ids);
}

Result<std::unique_ptr<BoundStatement>> BindStatement(
    const ast::Statement& stmt, const CatalogView& catalog,
    ParamBindState* params, binder_detail::ViewExpandState* view_state);

// Binds `EXPLAIN [ANALYZE] <inner>` and verifies `inner` is one of `SELECT`,
// `INSERT`, `UPDATE`, or `DELETE`.
Result<std::unique_ptr<BoundStatement>> BindExplain(
    const ast::ExplainStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, binder_detail::ViewExpandState* view_state) {
  if (stmt.inner == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: ExplainStmt missing inner statement");
  }

  auto inner_res = BindStatement(*stmt.inner, catalog, params, view_state);
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  const BoundStmtKind k = inner_res.value()->kind;
  if (k != BoundStmtKind::SELECT && k != BoundStmtKind::INSERT &&
      k != BoundStmtKind::UPDATE && k != BoundStmtKind::DELETE) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: EXPLAIN for non-query/non-DML statement");
  }

  return std::make_unique<BoundExplain>(std::move(inner_res.value()),
                                        stmt.analyze, stmt.buffers);
}

Result<std::unique_ptr<BoundStatement>> BindStatement(
    const ast::Statement& stmt, const CatalogView& catalog,
    ParamBindState* params, binder_detail::ViewExpandState* view_state) {
  switch (stmt.kind) {
    case ast::StmtKind::CREATE_TABLE:
      return BindCreateTable(static_cast<const ast::CreateTableStmt&>(stmt),
                             catalog);

    case ast::StmtKind::TRUNCATE:
      return BindTruncate(static_cast<const ast::TruncateStmt&>(stmt), catalog);

    case ast::StmtKind::CREATE_TABLE_AS:
    case ast::StmtKind::ALTER_TABLE:
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "statement executes directly in Session");

    case ast::StmtKind::DROP_TABLE:
      return BindDropTable(static_cast<const ast::DropTableStmt&>(stmt),
                           catalog);

    case ast::StmtKind::INSERT:
      return BindInsert(static_cast<const ast::InsertStmt&>(stmt), catalog,
                        params, view_state);

    case ast::StmtKind::SELECT:
      return BindSelect(static_cast<const ast::SelectStmt&>(stmt), catalog,
                        params, view_state);

    case ast::StmtKind::BEGIN: {
      const auto& begin_stmt = static_cast<const ast::BeginStmt&>(stmt);
      return std::make_unique<BoundBegin>(begin_stmt.isolation_level,
                                          begin_stmt.access_mode,
                                          begin_stmt.deferrable);
    }

    case ast::StmtKind::COMMIT:
      return std::make_unique<BoundCommit>(
          static_cast<const ast::CommitStmt&>(stmt).chain);

    case ast::StmtKind::ROLLBACK:
      return std::make_unique<BoundRollback>(
          static_cast<const ast::RollbackStmt&>(stmt).chain);

    case ast::StmtKind::SAVEPOINT:
      return std::make_unique<BoundSavepoint>(
          static_cast<const ast::SavepointStmt&>(stmt).name);

    case ast::StmtKind::ROLLBACK_TO_SAVEPOINT:
      return std::make_unique<BoundRollbackToSavepoint>(
          static_cast<const ast::RollbackToSavepointStmt&>(stmt).name);

    case ast::StmtKind::RELEASE_SAVEPOINT:
      return std::make_unique<BoundReleaseSavepoint>(
          static_cast<const ast::ReleaseSavepointStmt&>(stmt).name);

    case ast::StmtKind::SET_TRANSACTION: {
      const auto& set_txn = static_cast<const ast::SetTransactionStmt&>(stmt);
      return std::make_unique<BoundSetTransaction>(
          set_txn.isolation_level, set_txn.access_mode, set_txn.deferrable);
    }

    case ast::StmtKind::SET_SESSION_CHARACTERISTICS: {
      const auto& set_sess =
          static_cast<const ast::SetSessionCharacteristicsStmt&>(stmt);
      return std::make_unique<BoundSetSessionCharacteristics>(
          set_sess.isolation_level, set_sess.access_mode, set_sess.deferrable);
    }

    case ast::StmtKind::SET_GUC:
    case ast::StmtKind::SHOW_GUC:
    case ast::StmtKind::LISTEN:
    case ast::StmtKind::UNLISTEN:
    case ast::StmtKind::NOTIFY:
    case ast::StmtKind::COPY:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "SET/SHOW/RESET/LISTEN/UNLISTEN/NOTIFY/COPY statements are executed "
          "directly by Session and cannot be bound");

    case ast::StmtKind::CREATE_INDEX:
      return BindCreateIndex(static_cast<const ast::CreateIndexStmt&>(stmt),
                             catalog);

    case ast::StmtKind::DROP_INDEX:
      return BindDropIndex(static_cast<const ast::DropIndexStmt&>(stmt),
                           catalog);

    case ast::StmtKind::CREATE_SEQUENCE:
      return BindCreateSequence(
          static_cast<const ast::CreateSequenceStmt&>(stmt), catalog);

    case ast::StmtKind::ALTER_SEQUENCE:
      return BindAlterSequence(static_cast<const ast::AlterSequenceStmt&>(stmt),
                               catalog);

    case ast::StmtKind::DROP_SEQUENCE:
      return BindDropSequence(static_cast<const ast::DropSequenceStmt&>(stmt),
                              catalog);

    case ast::StmtKind::CREATE_SCHEMA:
      return BindCreateSchema(static_cast<const ast::CreateSchemaStmt&>(stmt));

    case ast::StmtKind::DROP_SCHEMA:
      return BindDropSchema(static_cast<const ast::DropSchemaStmt&>(stmt));

    case ast::StmtKind::ALTER_SCHEMA:
      return BindAlterSchema(static_cast<const ast::AlterSchemaStmt&>(stmt));

    case ast::StmtKind::CREATE_TYPE:
      return BindCreateType(static_cast<const ast::CreateTypeStmt&>(stmt),
                            catalog);

    case ast::StmtKind::DROP_TYPE:
      return BindDropType(static_cast<const ast::DropTypeStmt&>(stmt), catalog);

    case ast::StmtKind::CREATE_VIEW:
      return BindCreateView(static_cast<const ast::CreateViewStmt&>(stmt),
                            catalog);

    case ast::StmtKind::DROP_VIEW:
      return BindDropView(static_cast<const ast::DropViewStmt&>(stmt), catalog);
    case ast::StmtKind::CREATE_STATISTICS:
      return BindCreateStatistics(
          static_cast<const ast::CreateStatisticsStmt&>(stmt), catalog);
    case ast::StmtKind::DROP_STATISTICS:
      return BindDropStatistics(
          static_cast<const ast::DropStatisticsStmt&>(stmt), catalog);

    case ast::StmtKind::ALTER_VIEW:
      return BindAlterView(static_cast<const ast::AlterViewStmt&>(stmt),
                           catalog);

    case ast::StmtKind::CREATE_MATERIALIZED_VIEW:
      return BindCreateMaterializedView(
          static_cast<const ast::CreateMaterializedViewStmt&>(stmt), catalog);

    case ast::StmtKind::REFRESH_MATERIALIZED_VIEW:
      return BindRefreshMaterializedView(
          static_cast<const ast::RefreshMaterializedViewStmt&>(stmt), catalog);

    case ast::StmtKind::ALTER_MATERIALIZED_VIEW:
      return BindAlterMaterializedView(
          static_cast<const ast::AlterMaterializedViewStmt&>(stmt), catalog);

    case ast::StmtKind::RENAME_MATERIALIZED_VIEW:
      return BindRenameMaterializedView(
          static_cast<const ast::RenameMaterializedViewStmt&>(stmt), catalog);

    case ast::StmtKind::DROP_MATERIALIZED_VIEW:
      return BindDropMaterializedView(
          static_cast<const ast::DropMaterializedViewStmt&>(stmt), catalog);

    case ast::StmtKind::UPDATE:
      return BindUpdate(static_cast<const ast::UpdateStmt&>(stmt), catalog,
                        params, view_state);

    case ast::StmtKind::DELETE:
      return BindDelete(static_cast<const ast::DeleteStmt&>(stmt), catalog,
                        params, view_state);

    case ast::StmtKind::EXPLAIN:
      return BindExplain(static_cast<const ast::ExplainStmt&>(stmt), catalog,
                         params, view_state);

    case ast::StmtKind::VACUUM:
      return std::make_unique<BoundVacuum>();

    case ast::StmtKind::ANALYZE:
      return BindAnalyze(static_cast<const ast::AnalyzeStmt&>(stmt), catalog);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::StmtKind");
}

}  // namespace

namespace binder_detail {

void CollectTypeOidsFromType(const LogicalType& t,
                             std::vector<uint32_t>* out_type_ids) {
  if (out_type_ids == nullptr)
    return;
  if (t.id == TypeId::ARRAY) {
    CollectTypeOidsFromType(t.ArrayElemType(), out_type_ids);
  } else if (t.id == TypeId::STRUCT) {
    const auto* si = t.GetStructInfo();
    if (si != nullptr) {
      if (si->type_oid != 0) {
        out_type_ids->push_back(si->type_oid);
      }
      for (const StructField& f : si->fields) {
        CollectTypeOidsFromType(f.type, out_type_ids);
      }
    }
  }
}

void CollectViewSelectDeps(const BoundSelect& sel,
                           const ViewExpandState& view_state,
                           std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
                           std::vector<uint32_t>* out_type_ids) {
  CollectViewSelectDepsImpl(sel, view_state, out_cols, out_type_ids);
}

}  // namespace binder_detail

// -----------------------------------------------------------------------------
// Public Binder Entry Points
// -----------------------------------------------------------------------------

Result<LogicalType> Binder::ResolveTypeRef(const ast::TypeRef& ref,
                                           const CatalogView& catalog) {
  if (ref.IsResolved()) {
    if (ref.resolved->NestingDepth() > LogicalType::kMaxNestingDepth) {
      return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                            "type nesting depth exceeds maximum {}",
                            LogicalType::kMaxNestingDepth);
    }
    return *ref.resolved;
  }

  if (ref.type_name.empty()) {
    return Status::Error(SqlState::UNDEFINED_OBJECT,
                         "type name cannot be empty");
  }

  auto ct_res = catalog.ResolveCompositeType(ref.schema_name, ref.type_name);
  if (!ct_res.ok() || ct_res.value() == nullptr) {
    if (ref.schema_name.empty()) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "type \"{}\" does not exist", ref.type_name);
    }
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "type \"{}.{}\" does not exist", ref.schema_name,
                          ref.type_name);
  }

  LogicalType resolved = ct_res.value()->ToLogicalType();
  for (uint8_t d = 0; d < ref.array_dims; ++d) {
    resolved = LogicalType::Array(std::move(resolved));
  }
  if (resolved.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "type nesting depth exceeds maximum {}",
                          LogicalType::kMaxNestingDepth);
  }
  return resolved;
}

Result<std::unique_ptr<BoundStatement>> Binder::Bind(
    const ast::Statement& stmt, const CatalogView& catalog,
    bool allow_internal_backing) {
  std::vector<LogicalType> inferred_params;
  auto res = BindWithParams(stmt, catalog, {}, &inferred_params,
                            allow_internal_backing);
  if (!res.ok()) {
    return res.status();
  }
  if (!inferred_params.empty()) {
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "there is no parameter $1");
  }
  return res;
}

Result<std::unique_ptr<BoundStatement>> Binder::BindWithParams(
    const ast::Statement& stmt, const CatalogView& catalog,
    const std::vector<LogicalType>& param_type_hints,
    std::vector<LogicalType>* out_param_types, bool allow_internal_backing) {
  ParamBindState state;
  state.param_types.reserve(param_type_hints.size());
  state.hinted.reserve(param_type_hints.size());

  for (size_t i = 0; i < param_type_hints.size(); ++i) {
    const LogicalType& hint = param_type_hints[i];
    if (hint.id == TypeId::INVALID) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "unsupported parameter data type for parameter $" +
                               std::to_string(i + 1));
    }
    state.param_types.push_back(hint);
    state.hinted.push_back(hint.id != TypeId::SQL_NULL);
  }

  // Fixed-point binding loop: whenever an unhinted parameter adopts a context
  // type or widens via CommonSuperType, re-bind so every site (and any parent
  // casts/schemas) reflects the converged final parameter types.
  constexpr int kMaxBindPasses = 8;
  std::unique_ptr<BoundStatement> bound;

  for (int pass = 0; pass < kMaxBindPasses; ++pass) {
    state.needs_rebind = false;
    state.referenced.assign(state.param_types.size(), false);

    binder_detail::ViewExpandState view_state;
    view_state.allow_internal_backing_access = allow_internal_backing;

    auto bound_res = BindStatement(stmt, catalog, &state, &view_state);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    bound = std::move(bound_res).value();

    if (!state.needs_rebind) {
      break;
    }
  }

  if (state.needs_rebind) {
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "could not resolve parameter data types");
  }

  const size_t total_params = std::max(
      param_type_hints.size(), static_cast<size_t>(state.max_referenced_idx));
  for (size_t i = 0; i < total_params; ++i) {
    const LogicalType t = (i < state.param_types.size())
                              ? state.param_types[i]
                              : LogicalType{TypeId::SQL_NULL};
    if (t.id == TypeId::SQL_NULL || t.id == TypeId::INVALID) {
      return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                           "could not determine data type of parameter $" +
                               std::to_string(i + 1));
    }
  }

  if (out_param_types != nullptr) {
    out_param_types->assign(
        state.param_types.begin(),
        state.param_types.begin() + static_cast<ptrdiff_t>(total_params));
  }

  return bound;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindTableColumnDefault(
    const ColumnDef& col, const CatalogView& catalog) {
  return binder_detail::BindColumnDefaultExprInternal(col, catalog);
}

}  // namespace rocksql
