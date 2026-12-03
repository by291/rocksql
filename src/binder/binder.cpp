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

Status RejectVirtualCatalogWrite(const Catalog& catalog,
                                 std::string_view schema,
                                 std::string_view table_name,
                                 std::string_view action) {
  if (schema == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot " + std::string(action) +
            " system catalog relation \"pg_catalog." + std::string(table_name) +
            "\"");
  }
  if (schema.empty()) {
    auto rel_res = catalog.ResolveRelation("", table_name);
    if (rel_res.ok() &&
        rel_res.value().kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot " + std::string(action) + " system catalog relation \"" +
              std::string(table_name) + "\"");
    }
  }
  return Status::Ok();
}

Status AddTableBinding(BindContext* ctx, TableBinding binding) {
  const std::string_view eff_name = EffectiveBindingName(binding);
  for (const TableBinding& existing : ctx->tables) {
    if (EffectiveBindingName(existing) == eff_name) {
      return Status::Error(
          SqlState::DUPLICATE_ALIAS,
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

}  // namespace binder_detail

namespace {

using binder_detail::AddRelationBinding;
using binder_detail::BindBooleanPredicate;
using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::BindSelect;
using binder_detail::CoerceForAssignment;
using binder_detail::MakeBaseTableColumns;
using binder_detail::NormalizeSchemaName;
using binder_detail::ParamBindState;
using binder_detail::RejectVirtualCatalogWrite;
using binder_detail::TableBinding;
using binder_detail::UserColumnCount;

// -----------------------------------------------------------------------------
// DDL, DML & Utility Statement Binders
// -----------------------------------------------------------------------------

Result<CreateSequenceRequest> BuildCreateSequenceRequest(
    const std::string& schema_name, const std::string& seq_name,
    bool if_not_exists, const ast::SequenceOptions& opts,
    LogicalType default_type);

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
Result<std::unique_ptr<BoundExpr>> BindColumnDefaultExpr(
    const ColumnDef& col, const Catalog& catalog) {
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
    auto parsed_res = Parser::ParseExpr(*col.default_expr_sql);
    if (!parsed_res.ok()) {
      return parsed_res.status();
    }

    BindContext empty_ctx;
    empty_ctx.allow_aggregates = false;
    empty_ctx.catalog = &catalog;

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
    const Catalog& catalog) {
  std::vector<BoundCheckConstraint> out;
  if (table.check_constraints.empty()) {
    return out;
  }

  BindContext chk_ctx;
  chk_ctx.allow_aggregates = false;
  chk_ctx.catalog = &catalog;
  if (Status st = AddRelationBinding(
          &chk_ctx, TableBinding{table.schema_name, table.table_name, "",
                                 MakeBaseTableColumns(table), table_index});
      !st.ok()) {
    return st;
  }

  out.reserve(table.check_constraints.size());
  for (const CheckConstraintDef& def : table.check_constraints) {
    auto parsed_res = Parser::ParseExpr(def.expr_sql);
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

    out.push_back(BoundCheckConstraint{def.name, std::move(expr)});
  }

  return out;
}

Result<std::unique_ptr<BoundStatement>> BindCreateTable(
    const ast::CreateTableStmt& stmt, const Catalog& catalog) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "table \"" + stmt.table_name + "\" must have at least one column");
  }

  CreateTableRequest req;
  // Resolve target creation schema via `ScopedSearchPath` (validating explicit
  // schema existence `3F000` and rejecting `pg_catalog` with `0A000`).
  auto sch_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!sch_res.ok()) {
    return sch_res.status();
  }
  req.schema_name = std::move(sch_res).value();
  req.table_name = stmt.table_name;
  req.if_not_exists = stmt.if_not_exists;
  req.require_schema_exists = true;
  req.columns.reserve(stmt.columns.size());

  std::unordered_map<std::string_view, uint32_t> col_indices;
  col_indices.reserve(stmt.columns.size());

  // 1. Validate column definitions, `SERIAL`/`IDENTITY` rules, and `DEFAULT`
  //    expressions (empty scope; no columns, aggregates, subqueries, or `$n`).
  for (size_t i = 0; i < stmt.columns.size(); ++i) {
    const ast::ColumnSpec& spec = stmt.columns[i];
    if (spec.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column name cannot be empty");
    }

    if (spec.is_serial &&
        (spec.default_expr != nullptr || spec.identity != IdentityKind::NONE)) {
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "multiple default values specified for column \"{}\" of table \"{}\"",
          spec.name, stmt.table_name);
    }
    if (spec.identity != IdentityKind::NONE && spec.default_expr != nullptr) {
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "both default and identity specified for column \"{}\" of table "
          "\"{}\"",
          spec.name, stmt.table_name);
    }
    auto col_type_res = Binder::ResolveTypeRef(spec.type_ref, catalog);
    if (!col_type_res.ok()) {
      return col_type_res.status();
    }
    const LogicalType col_type = std::move(col_type_res).value();

    if (spec.identity != IdentityKind::NONE && col_type.id != TypeId::INT4 &&
        col_type.id != TypeId::INT8) {
      return Status::Error(
          SqlState::DATATYPE_MISMATCH,
          "identity column type must be smallint, integer, or bigint");
    }

    const uint32_t idx = static_cast<uint32_t>(i);
    ColumnDef col_def(idx, spec.name, col_type, spec.nullable);
    if (spec.is_serial || spec.identity != IdentityKind::NONE) {
      col_def.nullable = false;
    }
    col_def.identity = spec.identity;

    if (spec.default_expr != nullptr) {
      BindContext default_ctx;
      default_ctx.allow_aggregates = false;
      default_ctx.catalog = &catalog;

      auto bound_def = BindExpr(*spec.default_expr, default_ctx, col_type);
      if (!bound_def.ok()) {
        return bound_def.status();
      }
      if (ExprContainsSubquery(*bound_def.value())) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot use subquery in column default expression");
      }
      if (ExprContainsParam(*bound_def.value())) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "cannot use parameter in column default expression");
      }

      auto coerced_def = CoerceForAssignment(std::move(bound_def.value()),
                                             *spec.default_expr, col_type);
      if (!coerced_def.ok()) {
        return coerced_def.status();
      }
      col_def.default_expr_sql = spec.default_expr_sql;
    }

    req.columns.push_back(std::move(col_def));

    if (!col_indices.emplace(req.columns.back().name, idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column \"" + spec.name + "\" specified more than once");
    }

    if (spec.is_primary_key) {
      req.columns.back().nullable = false;
      req.pk_column_names.push_back(spec.name);
      if (!spec.pk_constraint_name.empty()) {
        req.pk_constraint_name = spec.pk_constraint_name;
      }
    }

    if (spec.is_serial) {
      CreateSequenceRequest seq_req;
      seq_req.schema_name = req.schema_name;
      seq_req.data_type = col_type;
      req.auto_sequences.push_back(
          CreateTableAutoSeqSpec{idx, /*is_identity=*/false,
                                 std::move(seq_req)});
    } else if (spec.identity != IdentityKind::NONE) {
      ast::SequenceOptions id_opts =
          spec.identity_options.value_or(ast::SequenceOptions{});
      auto seq_req_res = BuildCreateSequenceRequest(
          req.schema_name, /*seq_name=*/"", /*if_not_exists=*/false, id_opts,
          spec.type);
      if (!seq_req_res.ok()) {
        return seq_req_res.status();
      }
      req.auto_sequences.push_back(
          CreateTableAutoSeqSpec{idx, /*is_identity=*/true,
                                 std::move(seq_req_res.value())});
    }
  }

  // 2. Validate PRIMARY KEY columns.
  if (!stmt.table_pk_cols.empty()) {
    if (!stmt.pk_constraint_name.empty()) {
      req.pk_constraint_name = stmt.pk_constraint_name;
    }
    std::unordered_set<uint32_t> seen_pk;
    for (const std::string& pk_name : stmt.table_pk_cols) {
      const auto it = col_indices.find(pk_name);
      if (it == col_indices.end()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + pk_name + "\" named in key does not exist");
      }
      if (!seen_pk.insert(it->second).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + pk_name +
                "\" appears twice in primary key constraint");
      }
      req.columns[it->second].nullable = false;
      req.pk_column_names.push_back(pk_name);
    }
  }

  if (req.pk_column_names.empty() &&
      col_indices.find(Catalog::kHiddenRowIdColumnName) != col_indices.end()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "column name \"_rowid\" conflicts with internal row identifier");
  }

  // 3. Validate column-level and table-level `UNIQUE` constraints and enforce
  //    one shared per-table constraint-name namespace across PRIMARY KEY
  //    (`pk_constraint_name` or `<table>_pkey`), UNIQUE, CHECK, and FOREIGN KEY
  //    constraints (`42710` on duplicates).
  std::unordered_set<std::string> used_constraint_names;
  if (!req.pk_column_names.empty()) {
    used_constraint_names.insert(req.pk_constraint_name.empty()
                                     ? (req.table_name + "_pkey")
                                     : req.pk_constraint_name);
  }

  for (const ast::ColumnSpec& spec : stmt.columns) {
    if (spec.is_unique) {
      if (!spec.unique_constraint_name.empty() &&
          !used_constraint_names.insert(spec.unique_constraint_name).second) {
        return Status::Errorf(
            SqlState::DUPLICATE_OBJECT,
            "duplicate constraint name \"{}\" on table \"{}\"",
            spec.unique_constraint_name, req.table_name);
      }
      req.unique_constraints.push_back(
          CreateTableUniqueSpec{spec.unique_constraint_name, {spec.name}});
    }
  }
  for (const ast::UniqueConstraintSpec& uq : stmt.unique_constraints) {
    if (uq.columns.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "UNIQUE constraint must specify at least one column");
    }
    if (!uq.name.empty() && !used_constraint_names.insert(uq.name).second) {
      return Status::Errorf(
          SqlState::DUPLICATE_OBJECT,
          "duplicate constraint name \"{}\" on table \"{}\"", uq.name,
          req.table_name);
    }
    std::unordered_set<uint32_t> seen_uq_cols;
    for (const std::string& col_name : uq.columns) {
      const auto it = col_indices.find(col_name);
      if (it == col_indices.end()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" named in key does not exist");
      }
      if (!seen_uq_cols.insert(it->second).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name +
                "\" appears twice in unique constraint");
      }
    }
    req.unique_constraints.push_back(CreateTableUniqueSpec{uq.name, uq.columns});
  }

  // 4. Validate column-level and table-level `CHECK` constraints in a single-
  //    table `BindContext` (no aggregates `42803`, no subqueries `0A000`, no
  //    params `42601`, boolean result `42804`), auto-naming unnamed checks.
  std::vector<binder_detail::BoundRelationColumn> temp_cols;
  temp_cols.reserve(req.columns.size());
  for (const ColumnDef& c : req.columns) {
    temp_cols.push_back(binder_detail::BoundRelationColumn{c.name, c.type});
  }

  BindContext check_ctx;
  check_ctx.allow_aggregates = false;
  check_ctx.catalog = &catalog;
  if (Status st = AddRelationBinding(
          &check_ctx, TableBinding{req.schema_name, req.table_name, "",
                                   std::move(temp_cols), AllocateTableIndex()});
      !st.ok()) {
    return st;
  }

  auto add_check_constraint = [&](const ast::CheckConstraintSpec& chk,
                                  const std::string& auto_base) -> Status {
    if (chk.expr == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "CHECK constraint missing expression");
    }

    auto bound_res =
        BindExpr(*chk.expr, check_ctx, LogicalType{TypeId::BOOLEAN});
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    if (ExprContainsSubquery(*bound_res.value())) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot use subquery in check constraint");
    }
    if (ExprContainsParam(*bound_res.value())) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot use parameter in check constraint");
    }

    const TypeId ret_id = bound_res.value()->return_type.id;
    if (ret_id != TypeId::BOOLEAN && ret_id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "argument of CHECK must be type boolean, not type {}",
          bound_res.value()->return_type.Name());
    }

    std::string final_name = chk.name;
    if (!final_name.empty()) {
      if (!used_constraint_names.insert(final_name).second) {
        return Status::Errorf(
            SqlState::DUPLICATE_OBJECT,
            "duplicate constraint name \"{}\" on table \"{}\"",
            final_name, req.table_name);
      }
    } else {
      final_name = auto_base;
      for (uint32_t suffix = 1;
           !used_constraint_names.insert(final_name).second; ++suffix) {
        final_name = auto_base + std::to_string(suffix);
      }
    }

    req.check_constraints.push_back(
        CheckConstraintDef{std::move(final_name), chk.expr_sql});
    return Status::Ok();
  };

  for (const ast::ColumnSpec& spec : stmt.columns) {
    const std::string col_base = req.table_name + "_" + spec.name + "_check";
    for (const ast::CheckConstraintSpec& chk : spec.checks) {
      if (Status st = add_check_constraint(chk, col_base); !st.ok()) {
        return st;
      }
    }
  }
  const std::string tbl_base = req.table_name + "_check";
  for (const ast::CheckConstraintSpec& chk : stmt.check_constraints) {
    if (Status st = add_check_constraint(chk, tbl_base); !st.ok()) {
      return st;
    }
  }

  // 5. Validate column-level and table-level `FOREIGN KEY` constraints
  //    (supporting both external parents and self-referencing FKs against the
  //    table currently being created).
  auto add_foreign_key = [&](const ast::ForeignKeySpec& fk) -> Status {
    if (fk.columns.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "FOREIGN KEY constraint must specify columns");
    }

    // Validate local child columns.
    std::vector<LogicalType> child_types;
    child_types.reserve(fk.columns.size());
    std::unordered_set<std::string_view> seen_child_cols;
    for (const std::string& cname : fk.columns) {
      const auto cit = col_indices.find(cname);
      if (cit == col_indices.end()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + cname +
                "\" referenced in foreign key constraint does not exist");
      }
      if (!seen_child_cols.insert(cname).second) {
        return Status::Error(
            SqlState::INVALID_FOREIGN_KEY,
            "column \"" + cname +
                "\" appears twice in foreign key constraint");
      }
      child_types.push_back(req.columns[cit->second].type);
    }

    if (fk.ref_schema == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot create foreign key referencing system catalog relation "
          "\"pg_catalog." +
              fk.ref_table + "\"");
    }

    const bool is_self_ref =
        (fk.ref_table == req.table_name) &&
        (fk.ref_schema.empty() ? stmt.schema_name.empty()
                               : (fk.ref_schema == req.schema_name));
    std::string ref_schema =
        is_self_ref ? req.schema_name : fk.ref_schema;
    std::vector<std::string> resolved_ref_cols = fk.ref_columns;
    std::vector<LogicalType> parent_types;

    if (is_self_ref) {
      if (resolved_ref_cols.empty()) {
        if (req.pk_column_names.empty()) {
          return Status::Error(
              SqlState::INVALID_FOREIGN_KEY,
              "there is no primary key for referenced table \"" +
                  req.table_name + "\"");
        }
        resolved_ref_cols = req.pk_column_names;
      }

      if (resolved_ref_cols.size() != fk.columns.size()) {
        return Status::Error(
            SqlState::INVALID_FOREIGN_KEY,
            "number of referencing and referenced columns for foreign key "
            "disagree");
      }

      std::vector<std::string> sorted_ref = resolved_ref_cols;
      std::sort(sorted_ref.begin(), sorted_ref.end());
      if (std::adjacent_find(sorted_ref.begin(), sorted_ref.end()) !=
          sorted_ref.end()) {
        return Status::Error(
            SqlState::INVALID_FOREIGN_KEY,
            "referenced column list in foreign key contains duplicates");
      }

      parent_types.reserve(resolved_ref_cols.size());
      for (const std::string& rcol : resolved_ref_cols) {
        const auto rit = col_indices.find(rcol);
        if (rit == col_indices.end()) {
          return Status::Error(
              SqlState::UNDEFINED_COLUMN,
              "column \"" + rcol + "\" referenced in foreign key constraint "
                                   "does not exist");
        }
        parent_types.push_back(req.columns[rit->second].type);
      }

      // Verify `sorted_ref` matches either the table's PK or one of its
      // declared `UNIQUE` constraints.
      bool has_unique_match = false;
      if (!req.pk_column_names.empty()) {
        std::vector<std::string> sorted_pk = req.pk_column_names;
        std::sort(sorted_pk.begin(), sorted_pk.end());
        if (sorted_pk == sorted_ref) {
          has_unique_match = true;
        }
      }
      for (const CreateTableUniqueSpec& uq : req.unique_constraints) {
        if (has_unique_match) break;
        std::vector<std::string> sorted_uq = uq.col_names;
        std::sort(sorted_uq.begin(), sorted_uq.end());
        if (sorted_uq == sorted_ref) {
          has_unique_match = true;
        }
      }
      if (!has_unique_match) {
        return Status::Error(
            SqlState::INVALID_FOREIGN_KEY,
            "there is no unique constraint matching given keys for referenced "
            "table \"" +
                req.table_name + "\"");
      }
    } else {
      auto parent_res = catalog.ResolveTable(fk.ref_schema, fk.ref_table);
      if (!parent_res.ok()) {
        return parent_res.status();
      }
      const TableCatalogEntry& parent = *parent_res.value();
      ref_schema = parent.schema_name;

      if (resolved_ref_cols.empty()) {
        if (parent.has_hidden_rowid || parent.pk_col_indices.empty()) {
          return Status::Error(
              SqlState::INVALID_FOREIGN_KEY,
              "there is no primary key for referenced table \"" +
                  parent.table_name + "\"");
        }
        resolved_ref_cols.reserve(parent.pk_col_indices.size());
        for (uint32_t pk_idx : parent.pk_col_indices) {
          resolved_ref_cols.push_back(parent.columns[pk_idx].name);
        }
      }

      if (resolved_ref_cols.size() != fk.columns.size()) {
        return Status::Error(
            SqlState::INVALID_FOREIGN_KEY,
            "number of referencing and referenced columns for foreign key "
            "disagree");
      }

      std::vector<uint32_t> ref_col_ids;
      ref_col_ids.reserve(resolved_ref_cols.size());
      parent_types.reserve(resolved_ref_cols.size());
      std::unordered_set<uint32_t> seen_ref_ids;
      for (const std::string& rcol : resolved_ref_cols) {
        const auto ridx = parent.FindColumnIndex(rcol);
        if (!ridx.has_value() ||
            (parent.has_hidden_rowid && *ridx + 1 == parent.columns.size())) {
          return Status::Error(
              SqlState::UNDEFINED_COLUMN,
              "column \"" + rcol + "\" referenced in foreign key constraint "
                                   "does not exist");
        }
        const uint32_t rcid = parent.columns[*ridx].col_id;
        if (!seen_ref_ids.insert(rcid).second) {
          return Status::Error(
              SqlState::INVALID_FOREIGN_KEY,
              "referenced column list in foreign key contains duplicates");
        }
        ref_col_ids.push_back(rcid);
        parent_types.push_back(parent.columns[*ridx].type);
      }

      if (!Catalog::HasCoveringUniqueKey(parent, ref_col_ids)) {
        return Status::Error(
            SqlState::INVALID_FOREIGN_KEY,
            "there is no unique constraint matching given keys for referenced "
            "table \"" +
                parent.table_name + "\"");
      }
    }

    // Verify every `(child_type, parent_type)` pair shares a valid
    // `CommonSuperType` (matching PostgreSQL's equality-comparable FK rule).
    for (size_t i = 0; i < child_types.size(); ++i) {
      if (CommonSuperType(child_types[i], parent_types[i]).id ==
          TypeId::INVALID) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "foreign key constraint cannot be implemented: key columns \"{}\" "
            "and \"{}\" are of incompatible types: {} and {}",
            fk.columns[i], resolved_ref_cols[i], child_types[i].Name(),
            parent_types[i].Name());
      }
    }

    std::string final_name = fk.name;
    if (!final_name.empty()) {
      if (!used_constraint_names.insert(final_name).second) {
        return Status::Errorf(
            SqlState::DUPLICATE_OBJECT,
            "duplicate constraint name \"{}\" on table \"{}\"", final_name,
            req.table_name);
      }
    } else {
      std::string base = req.table_name;
      for (const std::string& cn : fk.columns) {
        base += "_" + cn;
      }
      base += "_fkey";
      final_name = base;
      for (uint32_t suffix = 1;
           !used_constraint_names.insert(final_name).second; ++suffix) {
        final_name = base + std::to_string(suffix);
      }
    }

    req.foreign_keys.push_back(CreateTableForeignKeySpec{
        std::move(final_name),
        fk.columns,
        ref_schema,
        fk.ref_table,
        std::move(resolved_ref_cols),
        fk.on_delete,
        fk.on_update,
    });
    return Status::Ok();
  };

  for (const ast::ColumnSpec& spec : stmt.columns) {
    for (const ast::ForeignKeySpec& fk : spec.foreign_keys) {
      if (Status st = add_foreign_key(fk); !st.ok()) {
        return st;
      }
    }
  }
  for (const ast::ForeignKeySpec& fk : stmt.foreign_keys) {
    if (Status st = add_foreign_key(fk); !st.ok()) {
      return st;
    }
  }

  return std::make_unique<BoundCreateTable>(std::move(req));
}

// Resolves a DML or `ANALYZE` target relation through `Catalog::ResolveRelation`:
//   - Base table -> returns `TableCatalogEntry`
//   - View -> `0A000 FEATURE_NOT_SUPPORTED` ("cannot <action> view")
//   - Virtual `pg_catalog` -> `0A000 FEATURE_NOT_SUPPORTED`
//   - Sequence -> `42809 WRONG_OBJECT_TYPE`
//   - Missing -> `42P01 UNDEFINED_TABLE` (or `3F000` if explicit schema absent)
Result<std::shared_ptr<const TableCatalogEntry>> ResolveDmlTargetTable(
    const Catalog& catalog, std::string_view schema,
    std::string_view table_name, std::string_view action) {
  if (Status st = RejectVirtualCatalogWrite(catalog, schema, table_name, action);
      !st.ok()) {
    return st;
  }

  auto rel_res = catalog.ResolveRelation(schema, table_name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();

  if (rel.kind == ResolvedRelationKind::TABLE && rel.table != nullptr) {
    return rel.table;
  }
  if (rel.kind == ResolvedRelationKind::VIEW) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot " + std::string(action) + " view \"" + std::string(table_name) +
            "\"");
  }
  if (rel.kind == ResolvedRelationKind::SEQUENCE) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + std::string(table_name) + "\" is not a table");
  }
  if (rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot " + std::string(action) + " system catalog relation \"" +
            std::string(table_name) + "\"");
  }

  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "relation \"" +
          (schema.empty() ? std::string(table_name)
                          : (std::string(schema) + "." + std::string(table_name))) +
          "\" does not exist");
}

Result<std::unique_ptr<BoundStatement>> BindDropTable(
    const ast::DropTableStmt& stmt, const Catalog& catalog) {
  std::vector<ast::TableRef> refs = stmt.targets;
  if (refs.empty() && !stmt.table_name.empty()) {
    refs.push_back(ast::TableRef{stmt.schema_name, stmt.table_name, {}});
  }
  if (refs.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }

  std::vector<std::pair<std::string, std::string>> targets;
  targets.reserve(refs.size());
  for (const ast::TableRef& ref : refs) {
    if (ref.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
    }
    if (ref.schema_name == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot drop system catalog relation \"pg_catalog." + ref.table_name +
              "\"");
    }

    auto rel_res = catalog.ResolveRelation(ref.schema_name, ref.table_name);
    if (!rel_res.ok()) {
      if (stmt.if_exists &&
          rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
        targets.emplace_back(ref.schema_name, ref.table_name);
        continue;
      }
      return rel_res.status();
    }
    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind == ResolvedRelationKind::VIEW ||
        rel.kind == ResolvedRelationKind::SEQUENCE ||
        rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + ref.table_name + "\" is not a table");
    }

    std::string resolved_schema =
        (rel.kind == ResolvedRelationKind::TABLE)
            ? rel.schema_name
            : (ref.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                                       : ref.schema_name);
    targets.emplace_back(std::move(resolved_schema), ref.table_name);
  }

  return std::make_unique<BoundDropTable>(std::move(targets), stmt.if_exists,
                                          stmt.cascade);
}

Result<std::unique_ptr<BoundStatement>> BindTruncate(
    const ast::TruncateStmt& stmt, const Catalog& catalog) {
  if (stmt.targets.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "TRUNCATE requires at least one table");
  }

  std::vector<std::pair<std::string, std::string>> targets;
  targets.reserve(stmt.targets.size());
  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
    }
    auto tbl_res =
        ResolveDmlTargetTable(catalog, ref.schema_name, ref.table_name,
                              "truncate");
    if (!tbl_res.ok()) {
      return tbl_res.status();
    }
    targets.emplace_back(tbl_res.value()->schema_name,
                         tbl_res.value()->table_name);
  }

  return std::make_unique<BoundTruncate>(
      std::move(targets), stmt.restart_identity, stmt.cascade);
}

// Translates parsed `ast::SequenceOptions` into a `CreateSequenceRequest` (also
// reused by `CREATE TABLE` `IDENTITY` columns in Task 4).
Result<CreateSequenceRequest> BuildCreateSequenceRequest(
    const std::string& schema_name, const std::string& seq_name,
    bool if_not_exists, const ast::SequenceOptions& opts,
    LogicalType default_type) {
  CreateSequenceRequest req;
  req.schema_name = schema_name;
  req.seq_name = seq_name;
  req.if_not_exists = if_not_exists;
  req.data_type = opts.data_type.value_or(default_type);
  if (req.data_type.id != TypeId::INT4 && req.data_type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "sequence type must be smallint, integer, or bigint");
  }

  if (opts.increment.has_value()) {
    req.increment = *opts.increment;
  }
  if (!opts.no_min_value) {
    req.min_value = opts.min_value;
  }
  if (!opts.no_max_value) {
    req.max_value = opts.max_value;
  }
  if (opts.start_value.has_value()) {
    req.start_value = opts.start_value;
  }
  if (opts.cache_size.has_value()) {
    req.cache_size = *opts.cache_size;
  }
  if (opts.cycle.has_value()) {
    req.cycle = *opts.cycle;
  }

  if (opts.has_owned_by && !opts.owned_by_none) {
    req.owned_by_schema = opts.owned_by_schema.empty()
                              ? schema_name
                              : NormalizeSchemaName(opts.owned_by_schema);
    req.owned_by_table = opts.owned_by_table;
    req.owned_by_col = opts.owned_by_col;
  }

  return req;
}

Result<std::unique_ptr<BoundStatement>> BindCreateSequence(
    const ast::CreateSequenceStmt& stmt, const Catalog& catalog) {
  if (stmt.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }

  auto sch_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!sch_res.ok()) {
    return sch_res.status();
  }
  std::string schema = std::move(sch_res).value();

  auto req_res = BuildCreateSequenceRequest(
      schema, stmt.seq_name, stmt.if_not_exists, stmt.options,
      LogicalType{TypeId::INT8});
  if (!req_res.ok()) {
    return req_res.status();
  }

  req_res.value().require_schema_exists = true;
  return std::make_unique<BoundCreateSequence>(std::move(req_res.value()));
}

Result<std::unique_ptr<BoundStatement>> BindAlterSequence(
    const ast::AlterSequenceStmt& stmt, const Catalog& catalog) {
  if (stmt.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }

  if (stmt.schema_name == "pg_catalog") {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot alter system catalog sequence \"pg_catalog.{}\"",
        stmt.seq_name);
  }

  std::string schema = stmt.schema_name;
  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.seq_name);
  if (!rel_res.ok()) {
    if (!stmt.if_exists ||
        rel_res.status().sql_state() != SqlState::INVALID_SCHEMA_NAME) {
      return rel_res.status();
    }
  } else {
    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind == ResolvedRelationKind::TABLE ||
        rel.kind == ResolvedRelationKind::VIEW) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + stmt.seq_name + "\" is not a sequence");
    }
    if (rel.kind == ResolvedRelationKind::SEQUENCE) {
      schema = rel.schema_name;
    } else if (schema.empty()) {
      schema = std::string(Catalog::kDefaultSchema);
    }
  }

  AlterSequenceRequest req;
  req.schema_name = std::move(schema);
  req.seq_name = stmt.seq_name;
  req.if_exists = stmt.if_exists;
  req.data_type = stmt.options.data_type;
  if (req.data_type.has_value() && req.data_type->id != TypeId::INT4 &&
      req.data_type->id != TypeId::INT8) {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "sequence type must be smallint, integer, or bigint");
  }

  req.increment = stmt.options.increment;
  req.min_value = stmt.options.min_value;
  req.no_min_value = stmt.options.no_min_value;
  req.max_value = stmt.options.max_value;
  req.no_max_value = stmt.options.no_max_value;
  req.start_value = stmt.options.start_value;
  req.has_restart = stmt.options.has_restart;
  req.restart_value = stmt.options.restart_value;
  req.cache_size = stmt.options.cache_size;
  req.cycle = stmt.options.cycle;
  req.has_owned_by = stmt.options.has_owned_by;
  req.owned_by_none = stmt.options.owned_by_none;
  if (stmt.options.has_owned_by && !stmt.options.owned_by_none) {
    req.owned_by_schema = stmt.options.owned_by_schema.empty()
                              ? req.schema_name
                              : NormalizeSchemaName(
                                    stmt.options.owned_by_schema);
    req.owned_by_table = stmt.options.owned_by_table;
    req.owned_by_col = stmt.options.owned_by_col;
  }

  return std::make_unique<BoundAlterSequence>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropSequence(
    const ast::DropSequenceStmt& stmt, const Catalog& catalog) {
  if (stmt.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }

  if (stmt.schema_name == "pg_catalog") {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system catalog sequence \"pg_catalog.{}\"",
        stmt.seq_name);
  }

  std::string schema = stmt.schema_name;
  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.seq_name);
  if (!rel_res.ok()) {
    if (!stmt.if_exists ||
        rel_res.status().sql_state() != SqlState::INVALID_SCHEMA_NAME) {
      return rel_res.status();
    }
  } else {
    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind == ResolvedRelationKind::TABLE ||
        rel.kind == ResolvedRelationKind::VIEW) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + stmt.seq_name + "\" is not a sequence");
    }
    if (rel.kind == ResolvedRelationKind::SEQUENCE) {
      schema = rel.schema_name;
    } else if (schema.empty()) {
      schema = std::string(Catalog::kDefaultSchema);
    }
  }

  return std::make_unique<BoundDropSequence>(std::move(schema), stmt.seq_name,
                                             stmt.if_exists);
}

// Propagates target column type `target_type` down into unresolved `$n`
// parameters sitting at output position `col_idx` of an `INSERT ... SELECT`
// source query (including across `UNION` branches and standalone `VALUES`),
// enabling contextual parameter inference such as `INSERT INTO t (id) SELECT $1`.
void PropagateInsertSelectParamType(BoundSelect* sel, size_t col_idx,
                                    LogicalType target_type,
                                    ParamBindState* params) {
  if (sel == nullptr || params == nullptr) {
    return;
  }

  if (sel->set_op != ast::SetOpKind::NONE) {
    PropagateInsertSelectParamType(sel->set_left.get(), col_idx, target_type,
                                   params);
    PropagateInsertSelectParamType(sel->set_right.get(), col_idx, target_type,
                                   params);
  }

  if (!sel->values_rows.empty()) {
    for (auto& row : sel->values_rows) {
      if (col_idx < row.size() && row[col_idx] != nullptr) {
        PropagateParamType(row[col_idx].get(), target_type, params,
                           /*allow_widen=*/false);
      }
    }
  }

  if (col_idx < sel->select_list.size() &&
      sel->select_list[col_idx].expr != nullptr) {
    PropagateParamType(sel->select_list[col_idx].expr.get(), target_type,
                       params, /*allow_widen=*/false);
    // When `UNION` or `VALUES` wrapped an untyped parameter in a synthetic
    // output `BoundColumnRef` with `SQL_NULL`, synchronize its output type to
    // the propagated target type so downstream validation and planning match.
    if ((!sel->values_rows.empty() || sel->set_op != ast::SetOpKind::NONE) &&
        sel->select_list[col_idx].expr->return_type.id == TypeId::SQL_NULL) {
      sel->select_list[col_idx].expr->return_type = target_type;
    }
  }
}

// Returns true when output column `col_idx` of `q` is composed solely of bare
// SQL string literals (or `NULL` literals) across plain `SELECT`, standalone
// `VALUES ... ORDER BY / LIMIT`, and recursive `UNION` branches — matching
// PostgreSQL's `unknown` literal assignment coercion (e.g. `'2025-01-01'` ->
// `DATE`) without allowing arbitrary typed `TEXT` columns to coerce implicitly.
bool IsBareStringLiteralOrNull(const ast::Expr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  if (binder_detail::IsStringLiteral(*expr)) {
    return true;
  }
  return expr->kind == ast::ExprKind::LITERAL &&
         static_cast<const ast::LiteralExpr&>(*expr).value.IsNull();
}

bool IsBareStringLiteralQueryColumn(const ast::SelectStmt& q,
                                    size_t col_idx) noexcept {
  if (q.set_op != ast::SetOpKind::NONE) {
    return q.set_left != nullptr && q.set_right != nullptr &&
           IsBareStringLiteralQueryColumn(*q.set_left, col_idx) &&
           IsBareStringLiteralQueryColumn(*q.set_right, col_idx);
  }

  if (!q.values_rows.empty()) {
    for (const auto& row : q.values_rows) {
      if (col_idx >= row.size() || !IsBareStringLiteralOrNull(row[col_idx].get())) {
        return false;
      }
    }
    return true;
  }

  if (col_idx >= q.targets.size()) {
    return false;
  }
  for (size_t i = 0; i <= col_idx; ++i) {
    if (q.targets[i].expr == nullptr ||
        q.targets[i].expr->kind == ast::ExprKind::STAR) {
      return false;
    }
  }
  return IsBareStringLiteralOrNull(q.targets[col_idx].expr.get());
}

// Validates that an `INSERT ... SELECT` source column type `src_type` can be
// assigned to `target_col` following the same rules as `CoerceForAssignment`.
Status ValidateInsertSelectAssignmentType(const ColumnDef& target_col,
                                          LogicalType src_type,
                                          bool is_bare_string_literal) {
  const LogicalType target_type = target_col.type;
  if (binder_detail::IsAssignmentCoercible(src_type, target_type) ||
      (src_type.id == TypeId::TEXT && is_bare_string_literal)) {
    return Status::Ok();
  }

  const SqlState err_state =
      (src_type.IsComposite() || target_type.IsComposite())
          ? SqlState::DATATYPE_MISMATCH
          : SqlState::UNDEFINED_FUNCTION;
  return Status::Error(err_state,
                       "column \"" + target_col.name + "\" is of type " +
                           target_type.Name() + " but expression is of type " +
                           src_type.Name());
}

// Binds a DML `RETURNING` target list (`*`, `alias.*`, arbitrary expressions,
// and scalar/correlated subqueries) against the target table's binding context.
//
// Aggregates are unconditionally forbidden in `RETURNING` (`42803` /
// `GROUPING_ERROR`), matching PostgreSQL semantics. Keyless tables' hidden
// `_rowid` column is already excluded by `MakeBaseTableColumns(*table)`.
Status BindReturningClause(const std::vector<ast::TargetEntry>& returning_ast,
                           const BindContext& base_ctx,
                           std::vector<BoundSelectItem>* out) {
  if (returning_ast.empty()) {
    return Status::Ok();
  }

  BindContext ret_ctx = base_ctx;
  ret_ctx.allow_aggregates = false;
  ret_ctx.inside_aggregate = false;
  ret_ctx.collected_aggs = nullptr;

  out->reserve(returning_ast.size());

  for (const ast::TargetEntry& target : returning_ast) {
    if (target.expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: RETURNING target missing expression");
    }

    auto expanded = binder_detail::TryExpandStarTarget(
        target, ret_ctx, /*allow_no_tables=*/true, out);
    if (!expanded.ok()) {
      return expanded.status();
    }
    if (expanded.value()) {
      continue;
    }

    auto bound_expr = BindExpr(*target.expr, ret_ctx);
    if (!bound_expr.ok()) {
      return bound_expr.status();
    }

    out->push_back(BoundSelectItem{
        binder_detail::InferOutputColumnName(target),
        std::move(bound_expr.value()),
    });
  }

  return Status::Ok();
}

// Binds an `INSERT ... ON CONFLICT` clause against `table`:
//   - Resolves the arbiter specification:
//       * Omitted arbiter (permitted for `DO NOTHING` only; `42601` for
//         `DO UPDATE`) -> `ANY_UNIQUE`.
//       * `ON CONSTRAINT <name>` -> matches `<table>_pkey` (for keyed tables)
//         or any unique secondary index by name (`42704` if missing).
//       * `ON CONFLICT (c1, c2, ...)` -> order-insensitive set match against
//         PK or any unique secondary index (`42P10` if no unique constraint
//         matches; `42703` for unknown/`_rowid` col; `42601` for duplicates).
//   - For `DO UPDATE`, constructs `conflict_ctx` containing BOTH the target
//     table (respecting `target_alias`) and the `EXCLUDED` pseudo-relation so
//     unqualified columns present in both fail with `42702` (matching PG),
//     target aliased `"excluded"` fails with `42712`, and `SET` / `WHERE`
//     expressions (including subqueries) bind cleanly.
Result<BoundOnConflict> BindOnConflictClause(
    const ast::OnConflictClause& oc, const TableCatalogEntry& table,
    std::string_view target_alias, uint64_t target_table_index,
    const Catalog& catalog, ParamBindState* params,
    const binder_detail::CteScope* cte_scope) {
  const uint32_t user_col_count = UserColumnCount(table);

  BoundOnConflict out;
  out.action = oc.action;

  const bool has_conname = !oc.constraint_name.empty();
  const bool has_cols = !oc.arbiter_columns.empty();

  if (oc.action == ast::OnConflictAction::DO_UPDATE && !has_conname &&
      !has_cols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "ON CONFLICT DO UPDATE requires inference specification or constraint "
        "name");
  }

  if (has_conname && has_cols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "ON CONFLICT cannot specify both constraint name and column list");
  }

  if (!has_conname && !has_cols) {
    out.arbiter_kind = OnConflictArbiterKind::ANY_UNIQUE;
  } else if (has_conname) {
    const std::string pkey_name = table.EffectivePkName();
    if (!pkey_name.empty() && oc.constraint_name == pkey_name) {
      out.arbiter_kind = OnConflictArbiterKind::PRIMARY_KEY;
    } else {
      bool matched = false;
      for (const IndexCatalogEntry& idx : table.indexes) {
        if (idx.is_unique && idx.index_name == oc.constraint_name) {
          out.arbiter_kind = OnConflictArbiterKind::UNIQUE_INDEX;
          out.arbiter_index_id = idx.index_id;
          matched = true;
          break;
        }
      }
      if (!matched) {
        return Status::Error(
            SqlState::UNDEFINED_OBJECT,
            "constraint \"" + oc.constraint_name + "\" for table \"" +
                table.table_name + "\" does not exist");
      }
    }
  } else {
    // Resolve column names to an unordered set of user-visible column indices.
    std::unordered_set<uint32_t> arbiter_set;
    arbiter_set.reserve(oc.arbiter_columns.size());
    for (const std::string& col_name : oc.arbiter_columns) {
      const std::optional<uint32_t> col_idx = table.FindColumnIndex(col_name);
      if (!col_idx.has_value() || *col_idx >= user_col_count) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" of relation \"" + table.table_name +
                "\" does not exist");
      }
      if (!arbiter_set.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "ON CONFLICT arbiter specifies column \"" + col_name +
                "\" more than once");
      }
    }

    bool matched = false;

    // 1. Check explicit PRIMARY KEY (ignoring hidden `_rowid` on keyless tables).
    if (!table.has_hidden_rowid &&
        table.pk_col_indices.size() == arbiter_set.size()) {
      bool pk_match = true;
      for (uint32_t pk_col : table.pk_col_indices) {
        if (!arbiter_set.contains(pk_col)) {
          pk_match = false;
          break;
        }
      }
      if (pk_match) {
        out.arbiter_kind = OnConflictArbiterKind::PRIMARY_KEY;
        matched = true;
      }
    }

    // 2. Otherwise search unique secondary indexes by column-index set.
    if (!matched) {
      for (const IndexCatalogEntry& idx : table.indexes) {
        if (!idx.is_unique || idx.key_columns.size() != arbiter_set.size()) {
          continue;
        }
        bool idx_match = true;
        for (const IndexColumnDef& kc : idx.key_columns) {
          if (!arbiter_set.contains(kc.col_idx)) {
            idx_match = false;
            break;
          }
        }
        if (idx_match) {
          out.arbiter_kind = OnConflictArbiterKind::UNIQUE_INDEX;
          out.arbiter_index_id = idx.index_id;
          matched = true;
          break;
        }
      }
    }

    if (!matched) {
      return Status::Error(
          SqlState::INVALID_COLUMN_REFERENCE,
          "there is no unique or exclusion constraint matching the ON CONFLICT "
          "specification");
    }
  }

  if (oc.action == ast::OnConflictAction::DO_NOTHING) {
    return out;
  }

  // Build `DO UPDATE` binding scope exposing BOTH the target table (with
  // optional alias) and the `EXCLUDED` pseudo-table.
  out.excluded_table_index = AllocateTableIndex();

  BindContext conflict_ctx;
  conflict_ctx.allow_aggregates = false;
  conflict_ctx.params = params;
  conflict_ctx.cte_scope = cte_scope;
  conflict_ctx.catalog = &catalog;

  if (Status st = AddRelationBinding(
          &conflict_ctx,
          TableBinding{table.schema_name, table.table_name,
                       std::string(target_alias), MakeBaseTableColumns(table),
                       target_table_index});
      !st.ok()) {
    return st;
  }

  if (Status st = AddRelationBinding(
          &conflict_ctx,
          TableBinding{"", "excluded", "excluded", MakeBaseTableColumns(table),
                       out.excluded_table_index});
      !st.ok()) {
    return st;
  }

  out.assignments.reserve(oc.assignments.size());
  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(oc.assignments.size());

  for (const ast::UpdateAssignment& assign : oc.assignments) {
    const std::optional<uint32_t> col_idx =
        table.FindColumnIndex(assign.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + assign.col_name + "\" of relation \"" +
              table.table_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "multiple assignments to same column \"" + assign.col_name + "\"");
    }

    const ColumnDef& target_col = table.columns[*col_idx];
    std::unique_ptr<BoundExpr> coerced_rhs;
    if (assign.value->kind == ast::ExprKind::DEFAULT_VALUE) {
      auto def_res = BindColumnDefaultExpr(target_col, catalog);
      if (!def_res.ok()) {
        return def_res.status();
      }
      coerced_rhs = std::move(def_res.value());
    } else if (target_col.identity == IdentityKind::ALWAYS) {
      return Status::Errorf(
          SqlState::GENERATED_ALWAYS,
          "column \"{}\" can only be updated to DEFAULT", target_col.name);
    } else {
      auto rhs_res = BindExpr(*assign.value, conflict_ctx, target_col.type);
      if (!rhs_res.ok()) {
        return rhs_res.status();
      }

      auto coerced_res = CoerceForAssignment(
          std::move(rhs_res.value()), *assign.value, target_col.type);
      if (!coerced_res.ok()) {
        return coerced_res.status();
      }
      coerced_rhs = std::move(coerced_res.value());
    }

    out.assignments.push_back(
        BoundUpdateAssignment{*col_idx, std::move(coerced_rhs)});
  }

  auto where_res =
      BindBooleanPredicate(oc.where_clause.get(), conflict_ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  out.where_expr = std::move(where_res.value());

  return out;
}

Result<std::unique_ptr<BoundStatement>> BindInsert(const ast::InsertStmt& stmt,
                                                   const Catalog& catalog,
                                                   ParamBindState* params) {
  auto table_res = ResolveDmlTargetTable(catalog, stmt.schema_name,
                                         stmt.table_name, "insert into");
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());

  const uint32_t user_col_count = UserColumnCount(*table);
  std::vector<uint32_t> target_col_indices;

  if (stmt.columns.empty()) {
    target_col_indices.reserve(user_col_count);
    for (uint32_t i = 0; i < user_col_count; ++i) {
      target_col_indices.push_back(i);
    }
  } else {
    target_col_indices.reserve(stmt.columns.size());
    std::unordered_set<uint32_t> seen_cols;
    for (const std::string& col_name : stmt.columns) {
      const std::optional<uint32_t> col_idx = table->FindColumnIndex(col_name);
      if (!col_idx.has_value() || *col_idx >= user_col_count) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" of relation \"" + table->table_name +
                "\" does not exist");
      }
      if (!seen_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name + "\" specified more than once");
      }
      target_col_indices.push_back(*col_idx);
    }
  }

  auto bound = std::make_unique<BoundInsert>();
  bound->table = table;
  bound->table_index = AllocateTableIndex();
  bound->column_indices = target_col_indices;

  // Build top-level `WITH [RECURSIVE]` CTE scope when `WITH ... INSERT INTO`
  // is used, storing the bound CTE definitions directly on `bound->ctes`.
  binder_detail::CteScope insert_cte_scope;
  const binder_detail::CteScope* cte_scope_ptr = nullptr;
  if (!stmt.ctes.empty()) {
    if (Status cte_st = BuildLocalCteScope(
            stmt.ctes, stmt.with_recursive, catalog, params, nullptr, nullptr,
            &insert_cte_scope, &bound->ctes);
        !cte_st.ok()) {
      return cte_st;
    }
    cte_scope_ptr = &insert_cte_scope;
  }

  // Branch 0: `INSERT INTO t DEFAULT VALUES [ON CONFLICT ...] [RETURNING ...]`.
  if (stmt.default_values) {
    if (!stmt.columns.empty()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "INSERT ... DEFAULT VALUES cannot specify a column list");
    }

    std::vector<std::unique_ptr<BoundExpr>> default_row;
    default_row.reserve(user_col_count);
    for (uint32_t c = 0; c < user_col_count; ++c) {
      auto def_res = BindColumnDefaultExpr(table->columns[c], catalog);
      if (!def_res.ok()) {
        return def_res.status();
      }
      default_row.push_back(std::move(def_res.value()));
    }
    bound->rows.push_back(std::move(default_row));
  } else if (stmt.query != nullptr) {
    // Branch A: `INSERT INTO t [(cols...)] <SelectStmt>` (including `WITH`,
    // `UNION`, and `VALUES ... ORDER BY / LIMIT`).
    std::vector<LogicalType> target_col_types;
    target_col_types.reserve(target_col_indices.size());
    for (uint32_t col_idx : target_col_indices) {
      target_col_types.push_back(table->columns[col_idx].type);
    }

    auto src_res = BindSelectNode(*stmt.query, catalog, params, cte_scope_ptr,
                                  /*parent_ctx=*/nullptr, target_col_types);
    if (!src_res.ok()) {
      return src_res.status();
    }
    std::unique_ptr<BoundSelect> src_bound = std::move(src_res.value());

    if (src_bound->select_list.size() != target_col_indices.size()) {
      const std::string msg =
          src_bound->select_list.size() > target_col_indices.size()
              ? "INSERT has more expressions than target columns"
              : "INSERT has more target columns than expressions";
      return Status::Error(SqlState::SYNTAX_ERROR, msg);
    }

    bound->select_col_exprs.resize(user_col_count);
    std::vector<bool> targeted(user_col_count, false);

    for (size_t i = 0; i < target_col_indices.size(); ++i) {
      const uint32_t col_idx = target_col_indices[i];
      const ColumnDef& target_col = table->columns[col_idx];
      targeted[col_idx] = true;

      if (target_col.identity == IdentityKind::ALWAYS) {
        if (stmt.overriding == ast::OverridingKind::NONE) {
          return Status::Errorf(
              SqlState::GENERATED_ALWAYS,
              "cannot insert a non-DEFAULT value into column \"{}\"",
              target_col.name);
        }
        if (stmt.overriding == ast::OverridingKind::USER_VALUE) {
          auto def_res = BindColumnDefaultExpr(target_col, catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          bound->select_col_exprs[col_idx] = std::move(def_res.value());
        }
      } else if (target_col.identity == IdentityKind::BY_DEFAULT &&
                 stmt.overriding == ast::OverridingKind::USER_VALUE) {
        auto def_res = BindColumnDefaultExpr(target_col, catalog);
        if (!def_res.ok()) {
          return def_res.status();
        }
        bound->select_col_exprs[col_idx] = std::move(def_res.value());
      }

      PropagateInsertSelectParamType(src_bound.get(), i, target_col.type,
                                     params);

      const LogicalType src_type =
          src_bound->select_list[i].expr != nullptr
              ? src_bound->select_list[i].expr->return_type
              : LogicalType{TypeId::SQL_NULL};
      const bool is_str_lit = IsBareStringLiteralQueryColumn(*stmt.query, i);

      if (Status type_st = ValidateInsertSelectAssignmentType(
              target_col, src_type, is_str_lit);
          !type_st.ok()) {
        return type_st;
      }
    }

    // Populate default/identity expressions for every omitted user column so
    // `LogicalPlanner::BuildInsertPlan` evaluates them per input row.
    for (uint32_t c = 0; c < user_col_count; ++c) {
      if (!targeted[c]) {
        auto def_res = BindColumnDefaultExpr(table->columns[c], catalog);
        if (!def_res.ok()) {
          return def_res.status();
        }
        bound->select_col_exprs[c] = std::move(def_res.value());
      }
    }

    bound->source_query = std::move(src_bound);
  } else {
    // Branch B: plain `INSERT INTO t [(cols...)] VALUES (...), ...`.
    if (stmt.values_rows.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "INSERT VALUES must contain at least one row");
    }

    bound->rows.reserve(stmt.values_rows.size());

    // VALUES rows have no FROM table in scope; any ColumnRef fails with 42703.
    BindContext empty_ctx{};
    empty_ctx.params = params;
    empty_ctx.cte_scope = cte_scope_ptr;
    empty_ctx.catalog = &catalog;

    for (const auto& ast_row : stmt.values_rows) {
      if (ast_row.size() != target_col_indices.size()) {
        const std::string msg =
            ast_row.size() > target_col_indices.size()
                ? "INSERT has more expressions than target columns"
                : "INSERT has more target columns than expressions";
        return Status::Error(SqlState::SYNTAX_ERROR, msg);
      }

      std::vector<std::unique_ptr<BoundExpr>> aligned_row(user_col_count);
      for (size_t i = 0; i < target_col_indices.size(); ++i) {
        const uint32_t col_idx = target_col_indices[i];
        const ColumnDef& target_col = table->columns[col_idx];

        if (ast_row[i]->kind == ast::ExprKind::DEFAULT_VALUE) {
          auto def_res = BindColumnDefaultExpr(target_col, catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          aligned_row[col_idx] = std::move(def_res.value());
          continue;
        }

        if (target_col.identity == IdentityKind::ALWAYS) {
          if (stmt.overriding == ast::OverridingKind::NONE) {
            return Status::Errorf(
                SqlState::GENERATED_ALWAYS,
                "cannot insert a non-DEFAULT value into column \"{}\"",
                target_col.name);
          }
          if (stmt.overriding == ast::OverridingKind::USER_VALUE) {
            auto def_res = BindColumnDefaultExpr(target_col, catalog);
            if (!def_res.ok()) {
              return def_res.status();
            }
            aligned_row[col_idx] = std::move(def_res.value());
            continue;
          }
        } else if (target_col.identity == IdentityKind::BY_DEFAULT &&
                   stmt.overriding == ast::OverridingKind::USER_VALUE) {
          auto def_res = BindColumnDefaultExpr(target_col, catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          aligned_row[col_idx] = std::move(def_res.value());
          continue;
        }

        auto expr_res = BindExpr(*ast_row[i], empty_ctx, target_col.type);
        if (!expr_res.ok()) {
          return expr_res.status();
        }

        auto coerced_res = CoerceForAssignment(
            std::move(expr_res.value()), *ast_row[i], target_col.type);
        if (!coerced_res.ok()) {
          return coerced_res.status();
        }
        aligned_row[col_idx] = std::move(coerced_res.value());
      }

      // Fill any omitted columns with their `IDENTITY` / `DEFAULT` expression
      // (or typed NULL if none), evaluated per row in `VALUES`.
      for (uint32_t c = 0; c < user_col_count; ++c) {
        if (aligned_row[c] == nullptr) {
          auto def_res = BindColumnDefaultExpr(table->columns[c], catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          aligned_row[c] = std::move(def_res.value());
        }
      }

      bound->rows.push_back(std::move(aligned_row));
    }
  }

  // Bind table `CHECK` constraints for proposed-row & `DO UPDATE` enforcement.
  auto checks_res =
      BindTableCheckConstraints(*table, bound->table_index, catalog);
  if (!checks_res.ok()) {
    return checks_res.status();
  }
  bound->check_constraints = std::move(checks_res.value());

  // Bind optional `ON CONFLICT` clause before `RETURNING` (`EXCLUDED` is only
  // visible inside `DO UPDATE`, never inside `RETURNING`).
  if (stmt.on_conflict.has_value()) {
    auto oc_res = BindOnConflictClause(*stmt.on_conflict, *table, stmt.alias,
                                       bound->table_index, catalog, params,
                                       cte_scope_ptr);
    if (!oc_res.ok()) {
      return oc_res.status();
    }
    bound->on_conflict = std::move(oc_res.value());
  }

  // Bind optional `RETURNING` clause against the target relation (including
  // optional `AS alias` and any top-level `WITH` CTEs).
  if (!stmt.returning.empty()) {
    BindContext ret_ctx;
    ret_ctx.params = params;
    ret_ctx.cte_scope = cte_scope_ptr;
    ret_ctx.catalog = &catalog;
    Status ret_ctx_st = AddRelationBinding(
        &ret_ctx, TableBinding{table->schema_name, table->table_name,
                               stmt.alias, MakeBaseTableColumns(*table),
                               bound->table_index});
    if (!ret_ctx_st.ok()) {
      return ret_ctx_st;
    }

    if (Status ret_st = BindReturningClause(stmt.returning, ret_ctx,
                                            &bound->returning_list);
        !ret_st.ok()) {
      return ret_st;
    }
  }

  return bound;
}

// Binds `CREATE [UNIQUE] INDEX` against `catalog`:
//   - Resolves target table (`42P01` if absent).
//   - Resolves every index column name to a 0-based user column index,
//     rejecting unknown columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate column names within a single index definition (`42601`).
Result<std::unique_ptr<BoundStatement>> BindCreateIndex(
    const ast::CreateIndexStmt& stmt, const Catalog& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + stmt.index_name + "\" must specify at least one column");
  }

  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.schema_name,
                                            stmt.table_name, "create index on");
      !st.ok()) {
    return st;
  }

  auto table_res = catalog.ResolveTable(stmt.schema_name, stmt.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& table = table_res.value();
  const uint32_t user_col_count = UserColumnCount(*table);

  CreateIndexRequest req;
  req.schema_name = table->schema_name;
  req.index_name = stmt.index_name;
  req.table_name = table->table_name;
  req.is_unique = stmt.is_unique;
  req.if_not_exists = stmt.if_not_exists;
  req.key_columns.reserve(stmt.columns.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.columns.size());

  for (const ast::IndexColumnSpec& col : stmt.columns) {
    const std::optional<uint32_t> col_idx =
        table->FindColumnIndex(col.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + col.col_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "index \"" + stmt.index_name + "\" contains duplicate column \"" +
              col.col_name + "\"");
    }
    req.key_columns.push_back(IndexColumnDef{*col_idx, col.is_desc});
  }

  return std::make_unique<BoundCreateIndex>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropIndex(
    const ast::DropIndexStmt& stmt, const Catalog& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system catalog index \"pg_catalog." + stmt.index_name +
            "\"");
  }

  std::string schema = stmt.schema_name;
  if (schema.empty()) {
    if (auto idx_res = catalog.ResolveIndex("", stmt.index_name); idx_res.ok()) {
      schema = idx_res.value().schema_name;
    } else {
      schema = std::string(Catalog::kDefaultSchema);
    }
  }
  return std::make_unique<BoundDropIndex>(std::move(schema), stmt.index_name,
                                          stmt.if_exists, stmt.cascade);
}

// Binds `UPDATE [schema.]table [AS alias] SET ... [WHERE ...]`:
//   - Resolves target table (`42P01`) and establishes `BindContext` with alias
//     so both `SET` RHS expressions and `WHERE` follow PostgreSQL scoping.
//   - Rejects unknown target columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate assignments to the same column (`42601`).
//   - Coerces each RHS expression to the target column's `LogicalType` using
//     `CoerceForAssignment`.
Result<std::unique_ptr<BoundStatement>> BindUpdate(const ast::UpdateStmt& stmt,
                                                   const Catalog& catalog,
                                                   ParamBindState* params) {
  if (stmt.assignments.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "UPDATE must specify at least one assignment");
  }

  auto table_res = ResolveDmlTargetTable(
      catalog, stmt.target.schema_name, stmt.target.table_name, "update");
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());
  const uint32_t user_col_count = UserColumnCount(*table);

  const uint64_t target_table_index = AllocateTableIndex();

  auto bound = std::make_unique<BoundUpdate>();
  bound->table = table;
  bound->table_index = target_table_index;

  // Build optional top-level `WITH [RECURSIVE]` CTE scope visible across
  // `FROM`, `SET`, `WHERE`, and `RETURNING` subqueries.
  binder_detail::CteScope update_cte_scope;
  const binder_detail::CteScope* cte_scope_ptr = nullptr;
  if (!stmt.ctes.empty()) {
    if (Status cte_st = BuildLocalCteScope(
            stmt.ctes, stmt.with_recursive, catalog, params, nullptr, nullptr,
            &update_cte_scope, &bound->ctes);
        !cte_st.ok()) {
      return cte_st;
    }
    cte_scope_ptr = &update_cte_scope;
  }

  BindContext ctx;
  ctx.params = params;
  ctx.cte_scope = cte_scope_ptr;
  ctx.catalog = &catalog;
  Status ctx_st = AddRelationBinding(
      &ctx, TableBinding{table->schema_name, table->table_name,
                         stmt.target.alias, MakeBaseTableColumns(*table),
                         target_table_index});
  if (!ctx_st.ok()) {
    return ctx_st;
  }

  // Bind optional `FROM` table expression and merge its relation bindings and
  // output columns (preserving `JOIN ... USING` coalesced expressions) into
  // `ctx`, rejecting duplicate effective table/alias names with `42712`.
  if (stmt.from_expr != nullptr) {
    BindContext from_ctx;
    auto from_res =
        BindTableExpr(*stmt.from_expr, catalog, params, cte_scope_ptr,
                      /*parent_ctx=*/nullptr, &from_ctx);
    if (!from_res.ok()) {
      return from_res.status();
    }
    bound->from_ref = std::move(from_res.value());

    for (const TableBinding& b : from_ctx.tables) {
      if (Status dup_st = AddTableBinding(&ctx, b); !dup_st.ok()) {
        return dup_st;
      }
    }
    for (const binder_detail::OutputColumnBinding& col : from_ctx.columns) {
      ctx.columns.push_back(binder_detail::OutputColumnBinding{
          col.name, col.expr->Clone()});
    }
  }

  bound->assignments.reserve(stmt.assignments.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.assignments.size());

  for (const ast::UpdateAssignment& assign : stmt.assignments) {
    const std::optional<uint32_t> col_idx =
        table->FindColumnIndex(assign.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + assign.col_name + "\" of relation \"" +
              table->table_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "multiple assignments to same column \"" + assign.col_name + "\"");
    }

    const ColumnDef& target_col = table->columns[*col_idx];
    std::unique_ptr<BoundExpr> coerced_rhs;
    if (assign.value->kind == ast::ExprKind::DEFAULT_VALUE) {
      auto def_res = BindColumnDefaultExpr(target_col, catalog);
      if (!def_res.ok()) {
        return def_res.status();
      }
      coerced_rhs = std::move(def_res.value());
    } else if (target_col.identity == IdentityKind::ALWAYS) {
      return Status::Errorf(
          SqlState::GENERATED_ALWAYS,
          "column \"{}\" can only be updated to DEFAULT", target_col.name);
    } else {
      auto rhs_res = BindExpr(*assign.value, ctx, target_col.type);
      if (!rhs_res.ok()) {
        return rhs_res.status();
      }

      auto coerced_res = CoerceForAssignment(
          std::move(rhs_res.value()), *assign.value, target_col.type);
      if (!coerced_res.ok()) {
        return coerced_res.status();
      }
      coerced_rhs = std::move(coerced_res.value());
    }

    bound->assignments.push_back(
        BoundUpdateAssignment{*col_idx, std::move(coerced_rhs)});
  }

  auto checks_res =
      BindTableCheckConstraints(*table, bound->table_index, catalog);
  if (!checks_res.ok()) {
    return checks_res.status();
  }
  bound->check_constraints = std::move(checks_res.value());

  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  if (Status ret_st =
          BindReturningClause(stmt.returning, ctx, &bound->returning_list);
      !ret_st.ok()) {
    return ret_st;
  }

  return bound;
}

// Binds `DELETE FROM [schema.]table [AS alias] [WHERE ...] [RETURNING ...]`.
Result<std::unique_ptr<BoundStatement>> BindDelete(const ast::DeleteStmt& stmt,
                                                   const Catalog& catalog,
                                                   ParamBindState* params) {
  auto table_res = ResolveDmlTargetTable(
      catalog, stmt.target.schema_name, stmt.target.table_name, "delete from");
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());

  const uint64_t target_table_index = AllocateTableIndex();

  auto bound = std::make_unique<BoundDelete>();
  bound->table = table;
  bound->table_index = target_table_index;

  // Build optional top-level `WITH [RECURSIVE]` CTE scope visible across
  // `USING`, `WHERE`, and `RETURNING` subqueries.
  binder_detail::CteScope delete_cte_scope;
  const binder_detail::CteScope* cte_scope_ptr = nullptr;
  if (!stmt.ctes.empty()) {
    if (Status cte_st = BuildLocalCteScope(
            stmt.ctes, stmt.with_recursive, catalog, params, nullptr, nullptr,
            &delete_cte_scope, &bound->ctes);
        !cte_st.ok()) {
      return cte_st;
    }
    cte_scope_ptr = &delete_cte_scope;
  }

  BindContext ctx;
  ctx.params = params;
  ctx.cte_scope = cte_scope_ptr;
  ctx.catalog = &catalog;
  Status ctx_st = AddRelationBinding(
      &ctx, TableBinding{table->schema_name, table->table_name,
                         stmt.target.alias, MakeBaseTableColumns(*table),
                         target_table_index});
  if (!ctx_st.ok()) {
    return ctx_st;
  }

  // Bind optional `USING` table expression and merge its relation bindings and
  // output columns into `ctx` (rejecting duplicate effective names with `42712`).
  if (stmt.using_expr != nullptr) {
    BindContext using_ctx;
    auto using_res =
        BindTableExpr(*stmt.using_expr, catalog, params, cte_scope_ptr,
                      /*parent_ctx=*/nullptr, &using_ctx);
    if (!using_res.ok()) {
      return using_res.status();
    }
    bound->using_ref = std::move(using_res.value());

    for (const TableBinding& b : using_ctx.tables) {
      if (Status dup_st = AddTableBinding(&ctx, b); !dup_st.ok()) {
        return dup_st;
      }
    }
    for (const binder_detail::OutputColumnBinding& col : using_ctx.columns) {
      ctx.columns.push_back(binder_detail::OutputColumnBinding{
          col.name, col.expr->Clone()});
    }
  }

  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  if (Status ret_st =
          BindReturningClause(stmt.returning, ctx, &bound->returning_list);
      !ret_st.ok()) {
    return ret_st;
  }

  return bound;
}

// Binds `ANALYZE [table]`, validating the target table if specified (`42P01`).
Result<std::unique_ptr<BoundStatement>> BindAnalyze(
    const ast::AnalyzeStmt& stmt, const Catalog& catalog) {
  if (!stmt.table.has_value()) {
    return std::make_unique<BoundAnalyze>();
  }

  auto table_res = ResolveDmlTargetTable(
      catalog, stmt.table->schema_name, stmt.table->table_name, "analyze");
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
// Recursively collects all user composite type OIDs referenced inside `t`.
void CollectTypeOidsFromType(const LogicalType& t,
                             std::vector<uint32_t>* out_type_ids) {
  if (out_type_ids == nullptr) return;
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

void CollectViewExprDeps(
    const BoundExpr* expr, const binder_detail::ViewExpandState& view_state,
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

// Binds `CREATE SCHEMA [IF NOT EXISTS] schema_name`.
Result<std::unique_ptr<BoundStatement>> BindCreateSchema(
    const ast::CreateSchemaStmt& stmt) {
  if (stmt.schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "schema name cannot be empty");
  }
  if (stmt.schema_name.starts_with("pg_")) {
    return Status::Errorf(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"{}\": the prefix \"pg_\" is reserved for "
        "system schemas",
        stmt.schema_name);
  }

  return std::make_unique<BoundCreateSchema>(stmt.schema_name,
                                             stmt.if_not_exists);
}

// Binds `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`.
Result<std::unique_ptr<BoundStatement>> BindDropSchema(
    const ast::DropSchemaStmt& stmt) {
  if (stmt.schema_names.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "DROP SCHEMA requires at least one schema name");
  }
  for (const std::string& name : stmt.schema_names) {
    if (name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "schema name cannot be empty");
    }
    if (name == "pg_catalog" || name.starts_with("pg_")) {
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "cannot drop system schema \"{}\"", name);
    }
  }

  return std::make_unique<BoundDropSchema>(stmt.schema_names, stmt.if_exists,
                                           stmt.cascade);
}

// Binds `ALTER SCHEMA old_name RENAME TO new_name`.
Result<std::unique_ptr<BoundStatement>> BindAlterSchema(
    const ast::AlterSchemaStmt& stmt) {
  if (stmt.old_name.empty() || stmt.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "schema name cannot be empty");
  }
  if (stmt.old_name == "pg_catalog" || stmt.old_name.starts_with("pg_")) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "cannot alter system schema \"{}\"", stmt.old_name);
  }
  if (stmt.new_name.starts_with("pg_")) {
    return Status::Errorf(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"{}\": the prefix \"pg_\" is reserved for "
        "system schemas",
        stmt.new_name);
  }

  return std::make_unique<BoundAlterSchema>(stmt.old_name, stmt.new_name);
}

// Binds `CREATE [OR REPLACE] VIEW [schema.]view_name [(cols...)] AS <query>`:
//   - Resolves target schema via `Catalog::ResolveCreationSchema`.
//   - Binds `stmt.query` under a dedicated `ViewExpandState{collect_deps=true}`
//     with `params = nullptr` (rejecting `$n` parameters).
//   - Pre-seeds `active_view_ids` with the existing `view_id` on `OR REPLACE`
//     so direct and indirect self-referential redefinitions fail immediately
//     with `42P16` (matching PostgreSQL).
//   - Resolves output column names/types (coercing untyped `SQL_NULL` to `TEXT`
//     and rejecting excess aliases `42601` or duplicate names `42701`).
//   - Extracts sorted, deduplicated direct `dep_table_ids`, `dep_view_ids`, and
//     exact column-level `dep_table_cols`.
Result<std::unique_ptr<BoundStatement>> BindCreateView(
    const ast::CreateViewStmt& stmt, const Catalog& catalog) {
  if (stmt.view_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (stmt.query == nullptr) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE VIEW missing defining SELECT query");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create view in system schema \"pg_catalog\"");
  }

  auto schema_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!schema_res.ok()) {
    return schema_res.status();
  }
  const std::string resolved_schema = std::move(schema_res).value();

  // Set up an isolated dependency-collection `ViewExpandState`. On
  // `CREATE OR REPLACE VIEW`, pre-seed the existing view's ID so self-recursion
  // (`v -> v` or `v -> v2 -> v`) is rejected deterministically before commit.
  binder_detail::ViewExpandState view_state;
  view_state.collect_deps = true;
  if (stmt.or_replace) {
    if (auto existing_v = catalog.GetView(resolved_schema, stmt.view_name);
        existing_v.ok() && existing_v.value() != nullptr) {
      view_state.active_view_ids.insert(existing_v.value()->view_id);
    }
  }
  binder_detail::ScopedViewExpandState view_guard(&view_state);

  auto query_res = BindSelect(*stmt.query, catalog, /*params=*/nullptr);
  if (!query_res.ok()) {
    return query_res.status();
  }
  const auto& bound_select =
      static_cast<const BoundSelect&>(*query_res.value());

  if (stmt.col_names.size() > bound_select.select_list.size()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE VIEW specifies more column names than columns");
  }

  std::vector<ViewColumnDef> columns;
  columns.reserve(bound_select.select_list.size());
  std::unordered_set<std::string_view> seen_cols;
  seen_cols.reserve(bound_select.select_list.size());

  for (size_t i = 0; i < bound_select.select_list.size(); ++i) {
    std::string col_name =
        (i < stmt.col_names.size() && !stmt.col_names[i].empty())
            ? stmt.col_names[i]
            : bound_select.select_list[i].name;
    if (col_name.empty()) {
      col_name = "?column?";
    }

    LogicalType col_type = bound_select.select_list[i].expr->return_type;
    if (col_type.id == TypeId::SQL_NULL) {
      // PostgreSQL resolves untyped `NULL` / `unknown` view output columns to
      // `text` so the persisted view schema always carries concrete types.
      col_type = LogicalType{TypeId::TEXT};
    }

    columns.push_back(ViewColumnDef{std::move(col_name), col_type});
    if (!seen_cols.insert(columns.back().name).second) {
      return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                            "column \"{}\" specified more than once",
                            columns.back().name);
    }
  }

  std::vector<std::pair<uint32_t, uint32_t>> dep_cols =
      std::move(view_state.cte_dep_table_cols);
  std::vector<uint32_t> dep_type_ids = std::move(view_state.dep_type_ids);
  binder_detail::CollectViewSelectDeps(bound_select, view_state, &dep_cols,
                                       &dep_type_ids);
  for (const ViewColumnDef& vc : columns) {
    CollectTypeOidsFromType(vc.type, &dep_type_ids);
  }

  auto dedup_sort = [](auto& vec) {
    std::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
  };
  dedup_sort(view_state.direct_dep_table_ids);
  dedup_sort(view_state.direct_dep_view_ids);
  dedup_sort(dep_cols);
  dedup_sort(dep_type_ids);

  CreateViewRequest req;
  req.schema_name = resolved_schema;
  req.view_name = stmt.view_name;
  req.or_replace = stmt.or_replace;
  req.query_sql = stmt.query_sql;
  req.dep_type_ids = std::move(dep_type_ids);
  req.columns = std::move(columns);
  req.created_search_path = ScopedSearchPath::Current();
  req.dep_table_ids = std::move(view_state.direct_dep_table_ids);
  req.dep_view_ids = std::move(view_state.direct_dep_view_ids);
  req.dep_table_cols = std::move(dep_cols);

  return std::make_unique<BoundCreateView>(std::move(req));
}

// Binds `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`.
Result<std::unique_ptr<BoundStatement>> BindDropView(
    const ast::DropViewStmt& stmt, const Catalog& catalog) {
  if (stmt.targets.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }

  std::vector<std::pair<std::string, std::string>> targets;
  targets.reserve(stmt.targets.size());
  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
    }
    if (ref.schema_name == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot drop system catalog relation \"pg_catalog." + ref.table_name +
              "\"");
    }

    auto rel_res = catalog.ResolveRelation(ref.schema_name, ref.table_name);
    if (!rel_res.ok()) {
      if (stmt.if_exists &&
          rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
        targets.emplace_back(ref.schema_name, ref.table_name);
        continue;
      }
      return rel_res.status();
    }

    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind == ResolvedRelationKind::TABLE ||
        rel.kind == ResolvedRelationKind::SEQUENCE ||
        rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + ref.table_name + "\" is not a view");
    }

    std::string resolved_schema =
        (rel.kind == ResolvedRelationKind::VIEW)
            ? rel.schema_name
            : (ref.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                                       : ref.schema_name);
    targets.emplace_back(std::move(resolved_schema), ref.table_name);
  }

  return std::make_unique<BoundDropView>(std::move(targets), stmt.if_exists,
                                         stmt.cascade);
}

// Binds `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`.
Result<std::unique_ptr<BoundStatement>> BindAlterView(
    const ast::AlterViewStmt& stmt, const Catalog& catalog) {
  if (stmt.view_name.empty() || stmt.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot alter system catalog relation \"pg_catalog." + stmt.view_name +
            "\"");
  }

  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.view_name);
  if (!rel_res.ok()) {
    if (stmt.if_exists &&
        rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
      return std::make_unique<BoundAlterView>(stmt.schema_name, stmt.view_name,
                                              stmt.if_exists, stmt.new_name);
    }
    return rel_res.status();
  }

  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::TABLE ||
      rel.kind == ResolvedRelationKind::SEQUENCE ||
      rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + stmt.view_name + "\" is not a view");
  }

  std::string resolved_schema =
      (rel.kind == ResolvedRelationKind::VIEW)
          ? rel.schema_name
          : (stmt.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                                      : stmt.schema_name);
  return std::make_unique<BoundAlterView>(std::move(resolved_schema),
                                          stmt.view_name, stmt.if_exists,
                                          stmt.new_name);
}

Result<std::unique_ptr<BoundStatement>> BindCreateType(
    const ast::CreateTypeStmt& stmt, const Catalog& catalog) {
  if (stmt.type_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "type name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create type in system schema \"pg_catalog\"");
  }
  auto sch_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!sch_res.ok()) {
    return sch_res.status();
  }

  CreateCompositeTypeRequest req;
  req.schema_name = std::move(sch_res).value();
  req.type_name = stmt.type_name;
  req.fields.reserve(stmt.fields.size());

  std::unordered_set<std::string_view> seen;
  for (const ast::TypeFieldSpec& f : stmt.fields) {
    if (f.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "composite type attribute name cannot be empty");
    }
    auto ft_res = Binder::ResolveTypeRef(f.type_ref, catalog);
    if (!ft_res.ok()) {
      return ft_res.status();
    }
    if (ft_res.value().NestingDepth() + 1 > LogicalType::kMaxNestingDepth) {
      return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                            "composite type nesting depth exceeds maximum {}",
                            LogicalType::kMaxNestingDepth);
    }
    req.fields.push_back(StructField{f.name, std::move(ft_res).value()});
    if (!seen.insert(req.fields.back().name).second) {
      return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                            "column \"{}\" specified more than once", f.name);
    }
  }
  return std::make_unique<BoundCreateType>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropType(
    const ast::DropTypeStmt& stmt, const Catalog& catalog) {
  std::vector<BoundDropType::Target> targets;
  targets.reserve(stmt.targets.size());
  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.schema_name == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot drop system type in schema \"pg_catalog\"");
    }
    std::string sch = ref.schema_name;
    if (sch.empty()) {
      auto resolved = catalog.ResolveCompositeType("", ref.table_name);
      if (resolved.ok() && resolved.value() != nullptr) {
        sch = resolved.value()->schema_name;
      } else {
        auto create_res = catalog.ResolveCreationSchema("");
        sch = create_res.ok() ? create_res.value()
                              : std::string(Catalog::kDefaultSchema);
      }
    }
    targets.push_back(BoundDropType::Target{std::move(sch), ref.table_name});
  }
  return std::make_unique<BoundDropType>(std::move(targets), stmt.if_exists,
                                         stmt.cascade);
}

Result<std::unique_ptr<BoundStatement>> BindStatement(
    const ast::Statement& stmt, const Catalog& catalog, ParamBindState* params);

// Binds `EXPLAIN [ANALYZE] <inner>` and verifies `inner` is one of `SELECT`,
// `INSERT`, `UPDATE`, or `DELETE`.
Result<std::unique_ptr<BoundStatement>> BindExplain(
    const ast::ExplainStmt& stmt, const Catalog& catalog,
    ParamBindState* params) {
  if (stmt.inner == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: ExplainStmt missing inner statement");
  }

  auto inner_res = BindStatement(*stmt.inner, catalog, params);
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
                                        stmt.analyze);
}

Result<std::unique_ptr<BoundStatement>> BindStatement(
    const ast::Statement& stmt, const Catalog& catalog,
    ParamBindState* params) {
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
                        params);

    case ast::StmtKind::SELECT:
      return BindSelect(static_cast<const ast::SelectStmt&>(stmt), catalog,
                        params);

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
          set_sess.isolation_level, set_sess.access_mode,
          set_sess.deferrable);
    }

    case ast::StmtKind::SET_GUC:
    case ast::StmtKind::SHOW_GUC:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "SET/SHOW/RESET GUC statements are executed directly by Session and "
          "cannot be bound");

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
      return BindAlterSequence(
          static_cast<const ast::AlterSequenceStmt&>(stmt), catalog);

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

    case ast::StmtKind::ALTER_VIEW:
      return BindAlterView(static_cast<const ast::AlterViewStmt&>(stmt),
                           catalog);

    case ast::StmtKind::UPDATE:
      return BindUpdate(static_cast<const ast::UpdateStmt&>(stmt), catalog,
                        params);

    case ast::StmtKind::DELETE:
      return BindDelete(static_cast<const ast::DeleteStmt&>(stmt), catalog,
                        params);

    case ast::StmtKind::EXPLAIN:
      return BindExplain(static_cast<const ast::ExplainStmt&>(stmt), catalog,
                         params);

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

void CollectViewSelectDeps(
    const BoundSelect& sel, const ViewExpandState& view_state,
    std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
    std::vector<uint32_t>* out_type_ids) {
  CollectViewSelectDepsImpl(sel, view_state, out_cols, out_type_ids);
}

}  // namespace binder_detail

// -----------------------------------------------------------------------------
// Public Binder Entry Points
// -----------------------------------------------------------------------------

Result<LogicalType> Binder::ResolveTypeRef(const ast::TypeRef& ref,
                                           const Catalog& catalog) {
  if (ref.IsResolved()) {
    if (ref.resolved->NestingDepth() > LogicalType::kMaxNestingDepth) {
      return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                            "type nesting depth exceeds maximum {}",
                            LogicalType::kMaxNestingDepth);
    }
    return *ref.resolved;
  }

  if (ref.type_name.empty()) {
    return Status::Error(SqlState::UNDEFINED_OBJECT, "type name cannot be empty");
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

Result<std::unique_ptr<BoundStatement>> Binder::Bind(const ast::Statement& stmt,
                                                     const Catalog& catalog) {
  std::vector<LogicalType> inferred_params;
  auto res = BindWithParams(stmt, catalog, {}, &inferred_params);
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
    const ast::Statement& stmt, const Catalog& catalog,
    const std::vector<LogicalType>& param_type_hints,
    std::vector<LogicalType>* out_param_types) {
  ParamBindState state;
  state.param_types.reserve(param_type_hints.size());
  state.hinted.reserve(param_type_hints.size());

  for (size_t i = 0; i < param_type_hints.size(); ++i) {
    const LogicalType hint = param_type_hints[i];
    if (hint.id == TypeId::INVALID) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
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
    binder_detail::ScopedViewExpandState view_guard(&view_state);

    auto bound_res = BindStatement(stmt, catalog, &state);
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

  const size_t total_params =
      std::max(param_type_hints.size(),
               static_cast<size_t>(state.max_referenced_idx));
  for (size_t i = 0; i < total_params; ++i) {
    const LogicalType t = (i < state.param_types.size())
                              ? state.param_types[i]
                              : LogicalType{TypeId::SQL_NULL};
    if (t.id == TypeId::SQL_NULL || t.id == TypeId::INVALID) {
      return Status::Error(
          SqlState::INDETERMINATE_DATATYPE,
          "could not determine data type of parameter $" +
              std::to_string(i + 1));
    }
  }

  if (out_param_types != nullptr) {
    out_param_types->assign(state.param_types.begin(),
                            state.param_types.begin() +
                                static_cast<ptrdiff_t>(total_params));
  }

  return bound;
}

Result<ForeignKeyConstraintDef> Binder::ValidateAndBuildAlterForeignKey(
    const TableCatalogEntry& child_table, const ast::ForeignKeySpec& spec,
    const Catalog& catalog) {
  if (spec.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "FOREIGN KEY constraint must specify columns");
  }

  const uint32_t child_user_cols =
      (child_table.has_hidden_rowid && !child_table.columns.empty())
          ? static_cast<uint32_t>(child_table.columns.size() - 1)
          : static_cast<uint32_t>(child_table.columns.size());

  std::vector<uint32_t> child_col_ids;
  std::vector<LogicalType> child_types;
  child_col_ids.reserve(spec.columns.size());
  child_types.reserve(spec.columns.size());
  std::unordered_set<uint32_t> seen_child_ids;
  for (const std::string& cname : spec.columns) {
    const auto idx = child_table.FindColumnIndex(cname);
    if (!idx.has_value() || *idx >= child_user_cols) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + cname +
              "\" referenced in foreign key constraint does not exist");
    }
    const uint32_t cid = child_table.columns[*idx].col_id;
    if (!seen_child_ids.insert(cid).second) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "column \"" + cname + "\" appears twice in foreign key constraint");
    }
    child_col_ids.push_back(cid);
    child_types.push_back(child_table.columns[*idx].type);
  }

  if (spec.ref_schema == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create foreign key referencing system catalog relation "
        "\"pg_catalog." +
            spec.ref_table + "\"");
  }

  const TableCatalogEntry* parent_ptr = nullptr;
  std::shared_ptr<const TableCatalogEntry> parent_holder;
  if (!spec.ref_schema.empty() &&
      spec.ref_schema == child_table.schema_name &&
      spec.ref_table == child_table.table_name) {
    parent_ptr = &child_table;
  } else {
    auto parent_res = catalog.ResolveTable(spec.ref_schema, spec.ref_table);
    if (!parent_res.ok()) {
      return parent_res.status();
    }
    if (parent_res.value()->table_id == child_table.table_id) {
      parent_ptr = &child_table;
    } else {
      parent_holder = std::move(parent_res).value();
      parent_ptr = parent_holder.get();
    }
  }
  const TableCatalogEntry& parent = *parent_ptr;

  const uint32_t parent_user_cols =
      (parent.has_hidden_rowid && !parent.columns.empty())
          ? static_cast<uint32_t>(parent.columns.size() - 1)
          : static_cast<uint32_t>(parent.columns.size());

  std::vector<std::string> resolved_ref_cols = spec.ref_columns;
  if (resolved_ref_cols.empty()) {
    if (parent.has_hidden_rowid || parent.pk_col_indices.empty()) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "there is no primary key for referenced table \"" +
              parent.table_name + "\"");
    }
    resolved_ref_cols.reserve(parent.pk_col_indices.size());
    for (uint32_t pk_idx : parent.pk_col_indices) {
      resolved_ref_cols.push_back(parent.columns[pk_idx].name);
    }
  }

  if (resolved_ref_cols.size() != spec.columns.size()) {
    return Status::Error(
        SqlState::INVALID_FOREIGN_KEY,
        "number of referencing and referenced columns for foreign key "
        "disagree");
  }

  std::vector<uint32_t> ref_col_ids;
  std::vector<LogicalType> parent_types;
  ref_col_ids.reserve(resolved_ref_cols.size());
  parent_types.reserve(resolved_ref_cols.size());
  std::unordered_set<uint32_t> seen_ref_ids;
  for (const std::string& rcol : resolved_ref_cols) {
    const auto ridx = parent.FindColumnIndex(rcol);
    if (!ridx.has_value() || *ridx >= parent_user_cols) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + rcol +
              "\" referenced in foreign key constraint does not exist");
    }
    const uint32_t rcid = parent.columns[*ridx].col_id;
    if (!seen_ref_ids.insert(rcid).second) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "referenced column list in foreign key contains duplicates");
    }
    ref_col_ids.push_back(rcid);
    parent_types.push_back(parent.columns[*ridx].type);
  }

  if (!Catalog::HasCoveringUniqueKey(parent, ref_col_ids)) {
    return Status::Error(
        SqlState::INVALID_FOREIGN_KEY,
        "there is no unique constraint matching given keys for referenced "
        "table \"" +
            parent.table_name + "\"");
  }

  for (size_t i = 0; i < child_types.size(); ++i) {
    if (CommonSuperType(child_types[i], parent_types[i]).id ==
        TypeId::INVALID) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "foreign key constraint cannot be implemented: key columns \"{}\" "
          "and \"{}\" are of incompatible types: {} and {}",
          spec.columns[i], resolved_ref_cols[i], child_types[i].Name(),
          parent_types[i].Name());
    }
  }

  // Collect the table's unified constraint namespace (PK, UNIQUE, CHECK, FK).
  std::unordered_set<std::string> used_names;
  const std::string pk_name = child_table.EffectivePkName();
  if (!pk_name.empty()) {
    used_names.insert(pk_name);
  }
  for (const IndexCatalogEntry& idx : child_table.indexes) {
    if (idx.is_constraint) {
      used_names.insert(idx.index_name);
    }
  }
  for (const CheckConstraintDef& chk : child_table.check_constraints) {
    used_names.insert(chk.name);
  }
  for (const ForeignKeyConstraintDef& existing_fk : child_table.foreign_keys) {
    used_names.insert(existing_fk.name);
  }

  std::string final_name = spec.name;
  if (!final_name.empty()) {
    if (!used_names.insert(final_name).second) {
      return Status::Errorf(
          SqlState::DUPLICATE_OBJECT,
          "constraint \"{}\" for relation \"{}\" already exists", final_name,
          child_table.table_name);
    }
  } else {
    std::string base = child_table.table_name;
    for (const std::string& cn : spec.columns) {
      base += "_" + cn;
    }
    base += "_fkey";
    final_name = base;
    for (uint32_t suffix = 1; !used_names.insert(final_name).second; ++suffix) {
      final_name = base + std::to_string(suffix);
    }
  }

  ForeignKeyConstraintDef out;
  out.fk_id = child_table.next_fk_id;
  out.name = std::move(final_name);
  out.col_ids = std::move(child_col_ids);
  out.ref_table_id = parent.table_id;
  out.ref_col_ids = std::move(ref_col_ids);
  out.on_delete = spec.on_delete;
  out.on_update = spec.on_update;
  return out;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindColumnDefaultExpr(
    const ast::Expr& expr, LogicalType target_type, const Catalog& catalog) {
  BindContext empty_ctx;
  empty_ctx.allow_aggregates = false;
  empty_ctx.catalog = &catalog;

  auto bound_res = BindExpr(expr, empty_ctx, target_type);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (ExprContainsSubquery(*bound_res.value())) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot use subquery in DEFAULT expression");
  }
  if (ExprContainsParam(*bound_res.value())) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot use parameter in DEFAULT expression");
  }

  return CoerceForAssignment(std::move(bound_res.value()), expr, target_type);
}

Result<std::unique_ptr<BoundExpr>> Binder::BindTableCheckExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const Catalog& catalog) {
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());

  std::vector<binder_detail::BoundRelationColumn> cols;
  cols.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    cols.push_back(binder_detail::BoundRelationColumn{table.columns[c].name,
                                                      table.columns[c].type});
  }

  BindContext ctx;
  ctx.allow_aggregates = false;
  ctx.catalog = &catalog;
  if (Status st = AddRelationBinding(
          &ctx, TableBinding{table.schema_name, table.table_name, "",
                             std::move(cols), AllocateTableIndex()});
      !st.ok()) {
    return st;
  }

  auto bound_res = BindExpr(expr, ctx, LogicalType{TypeId::BOOLEAN});
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (ExprContainsSubquery(*bound_res.value())) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot use subquery in check constraint");
  }
  if (ExprContainsParam(*bound_res.value())) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot use parameter in check constraint");
  }

  const TypeId ret_id = bound_res.value()->return_type.id;
  if (ret_id != TypeId::BOOLEAN && ret_id != TypeId::SQL_NULL) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "argument of CHECK must be type boolean, not type {}",
        bound_res.value()->return_type.Name());
  }

  std::unique_ptr<BoundExpr> result = std::move(bound_res.value());
  if (ret_id == TypeId::SQL_NULL) {
    result = binder_detail::EnsureCast(std::move(result),
                                       LogicalType{TypeId::BOOLEAN});
  }

  // Resolve physical `col_idx = binding.column_index` so callers can pass a
  // 1-row `DataChunk` matching `table`'s user columns directly to
  // `ExpressionExecutor::Evaluate`.
  TransformBoundExpr(result, [](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(*slot);
      ref.col_idx = ref.binding.column_index;
    }
    return VisitControl::CONTINUE;
  });

  return result;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindAlterColumnUsingExpr(
    const TableCatalogEntry& table, uint32_t target_col_idx,
    LogicalType new_type, const ast::Expr* using_expr,
    const Catalog& catalog) {
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());
  if (target_col_idx >= user_cols) {
    return Status::Error(SqlState::UNDEFINED_COLUMN,
                         "column index out of range in ALTER COLUMN TYPE");
  }

  std::unique_ptr<BoundExpr> result;
  if (using_expr != nullptr) {
    std::vector<binder_detail::BoundRelationColumn> cols;
    cols.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      cols.push_back(binder_detail::BoundRelationColumn{table.columns[c].name,
                                                        table.columns[c].type});
    }
    BindContext ctx;
    ctx.allow_aggregates = false;
    ctx.catalog = &catalog;
    if (Status st = AddRelationBinding(
            &ctx, TableBinding{table.schema_name, table.table_name, "",
                               std::move(cols), AllocateTableIndex()});
        !st.ok()) {
      return st;
    }

    auto bound_res = BindExpr(*using_expr, ctx, new_type);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    if (ExprContainsSubquery(*bound_res.value())) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot use subquery in USING expression");
    }
    if (ExprContainsParam(*bound_res.value())) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot use parameter in USING expression");
    }

    const LogicalType src_type = bound_res.value()->return_type;
    if (src_type != new_type) {
      if (!binder_detail::IsExplicitCastSupported(src_type, new_type)) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "result of USING expression of type {} cannot be cast to type {}",
            src_type.Name(), new_type.Name());
      }
      result = std::make_unique<BoundCastExpr>(std::move(bound_res.value()),
                                               new_type);
    } else {
      result = std::move(bound_res.value());
    }
  } else {
    const ColumnDef& col = table.columns[target_col_idx];
    auto col_ref = std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{0, target_col_idx}, target_col_idx, col.type, col.name);
    if (col.type != new_type) {
      if (!binder_detail::IsExplicitCastSupported(col.type, new_type)) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "column \"{}\" cannot be cast automatically to type {}", col.name,
            new_type.Name());
      }
      result = std::make_unique<BoundCastExpr>(std::move(col_ref), new_type);
    } else {
      result = std::move(col_ref);
    }
  }

  TransformBoundExpr(result, [](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(*slot);
      ref.col_idx = ref.binding.column_index;
    }
    return VisitControl::CONTINUE;
  });

  return result;
}

}  // namespace rocksql
