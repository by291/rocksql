// =============================================================================
// binder/bind_ddl.cpp — DDL, Constraint, Sequence, View & Composite Type Binder
// =============================================================================
//
// Binds all DDL statements (`CREATE/DROP TABLE`, `TRUNCATE`, `CREATE/ALTER/DROP
// SEQUENCE`, `CREATE/DROP INDEX`, `CREATE/DROP/ALTER SCHEMA`, `CREATE/DROP/ALTER
// VIEW`, `CREATE/DROP TYPE`) as well as `ALTER TABLE` constraint/default/USING
// validation entry points on `Binder`.
// =============================================================================

#include "binder/binder_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <charconv>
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
#include "catalog/index_am.hpp"
#include "common/base/text_utils.hpp"
#include "parser/ast_visitor.hpp"
#include "parser/parser.hpp"

namespace rocksql {
namespace binder_detail {

// -----------------------------------------------------------------------------
// DDL, DML & Utility Statement Binders
// -----------------------------------------------------------------------------

Result<CreateSequenceRequest> BuildCreateSequenceRequest(
    const std::string& schema_name, const std::string& seq_name,
    bool if_not_exists, const ast::SequenceOptions& opts,
    const LogicalType& default_type);

Result<std::unique_ptr<BoundStatement>> BindCreateTable(
    const ast::CreateTableStmt& stmt, const CatalogView& catalog) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "table \"" + stmt.table_name + "\" must have at least one column");
  }

  CreateTableRequest req;
  // Resolve target creation schema via `catalog`'s explicit `search_path`
  // (validating explicit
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
      default_ctx.catalog = catalog;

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
      col_def.default_seq_refs =
          Binder::ExtractDefaultSequenceRefs(*spec.default_expr, catalog);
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
      req.auto_sequences.push_back(CreateTableAutoSeqSpec{
          idx, /*is_identity=*/false, std::move(seq_req)});
    } else if (spec.identity != IdentityKind::NONE) {
      ast::SequenceOptions id_opts =
          spec.identity_options.value_or(ast::SequenceOptions{});
      auto seq_req_res = BuildCreateSequenceRequest(
          req.schema_name, /*seq_name=*/"", /*if_not_exists=*/false, id_opts,
          spec.type);
      if (!seq_req_res.ok()) {
        return seq_req_res.status();
      }
      req.auto_sequences.push_back(CreateTableAutoSeqSpec{
          idx, /*is_identity=*/true, std::move(seq_req_res.value())});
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
        return Status::Error(SqlState::SYNTAX_ERROR,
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
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "UNIQUE constraint must specify at least one column");
    }
    if (!uq.name.empty() && !used_constraint_names.insert(uq.name).second) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "duplicate constraint name \"{}\" on table \"{}\"",
                            uq.name, req.table_name);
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
            "column \"" + col_name + "\" appears twice in unique constraint");
      }
    }
    req.unique_constraints.push_back(
        CreateTableUniqueSpec{uq.name, uq.columns});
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
  check_ctx.catalog = catalog;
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
            "duplicate constraint name \"{}\" on table \"{}\"", final_name,
            req.table_name);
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
            "column \"" + cname + "\" appears twice in foreign key constraint");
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
    std::string ref_schema = is_self_ref ? req.schema_name : fk.ref_schema;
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
          return Status::Error(SqlState::UNDEFINED_COLUMN,
                               "column \"" + rcol +
                                   "\" referenced in foreign key constraint "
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
        if (has_unique_match)
          break;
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
          return Status::Error(SqlState::UNDEFINED_COLUMN,
                               "column \"" + rcol +
                                   "\" referenced in foreign key constraint "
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

  // 6. Validate optional `WITH (...)` table storage parameters.
  if (!stmt.storage_options.empty()) {
    auto opts_res = Binder::BindTableStorageOptions(stmt.storage_options,
                                                    /*is_reset=*/false);
    if (!opts_res.ok()) {
      return opts_res.status();
    }
    const BoundTableStorageOptions& opts = opts_res.value();
    const bool enable_replica = opts.columnar_replica.value_or(false);
    if (!enable_replica) {
      if (opts.columnar_compression.has_value() ||
          opts.columnar_row_group_rows.has_value()) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "cannot set columnar_compression or columnar_row_group_rows "
            "without columnar_replica = on");
      }
    } else {
      ColumnarReplicaSpec spec;
      spec.replica_id = 0;  // Allocated atomically in `CreateTableInTxn`.
      spec.state = ColumnarReplicaState::READY;
      spec.row_group_target_rows =
          opts.columnar_row_group_rows.value_or(65536u);
      spec.compression =
          opts.columnar_compression.value_or(ColumnarCompression::ZSTD);
      spec.auto_managed = false;
      req.columnar_replica = spec;
    }
  }

  return std::make_unique<BoundCreateTable>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropTable(
    const ast::DropTableStmt& stmt, const CatalogView& catalog) {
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
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "table name cannot be empty");
    }
    if (ref.schema_name == "pg_catalog") {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot drop system catalog relation \"pg_catalog." +
                               ref.table_name + "\"");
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
    const ast::TruncateStmt& stmt, const CatalogView& catalog) {
  if (stmt.targets.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "TRUNCATE requires at least one table");
  }

  std::vector<std::pair<std::string, std::string>> targets;
  targets.reserve(stmt.targets.size());
  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "table name cannot be empty");
    }
    auto tbl_res = ResolveDmlTargetTable(catalog, ref.schema_name,
                                         ref.table_name, "truncate");
    if (!tbl_res.ok()) {
      return tbl_res.status();
    }
    targets.emplace_back(tbl_res.value()->schema_name,
                         tbl_res.value()->table_name);
  }

  return std::make_unique<BoundTruncate>(std::move(targets),
                                         stmt.restart_identity, stmt.cascade);
}

// Translates parsed `ast::SequenceOptions` into a `CreateSequenceRequest` (also
// reused by `CREATE TABLE` `IDENTITY` columns in Task 4).
Result<CreateSequenceRequest> BuildCreateSequenceRequest(
    const std::string& schema_name, const std::string& seq_name,
    bool if_not_exists, const ast::SequenceOptions& opts,
    const LogicalType& default_type) {
  CreateSequenceRequest req;
  req.schema_name = schema_name;
  req.seq_name = seq_name;
  req.if_not_exists = if_not_exists;
  req.data_type = opts.data_type.value_or(default_type);
  if (req.data_type.id != TypeId::INT4 && req.data_type.id != TypeId::INT8) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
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
    const ast::CreateSequenceStmt& stmt, const CatalogView& catalog) {
  if (stmt.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }

  auto sch_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!sch_res.ok()) {
    return sch_res.status();
  }
  std::string schema = std::move(sch_res).value();

  auto req_res =
      BuildCreateSequenceRequest(schema, stmt.seq_name, stmt.if_not_exists,
                                 stmt.options, LogicalType{TypeId::INT8});
  if (!req_res.ok()) {
    return req_res.status();
  }

  req_res.value().require_schema_exists = true;
  return std::make_unique<BoundCreateSequence>(std::move(req_res.value()));
}

Result<std::unique_ptr<BoundStatement>> BindAlterSequence(
    const ast::AlterSequenceStmt& stmt, const CatalogView& catalog) {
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
    req.owned_by_schema =
        stmt.options.owned_by_schema.empty()
            ? req.schema_name
            : NormalizeSchemaName(stmt.options.owned_by_schema);
    req.owned_by_table = stmt.options.owned_by_table;
    req.owned_by_col = stmt.options.owned_by_col;
  }

  return std::make_unique<BoundAlterSequence>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropSequence(
    const ast::DropSequenceStmt& stmt, const CatalogView& catalog) {
  if (stmt.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }

  if (stmt.schema_name == "pg_catalog") {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system catalog sequence \"pg_catalog.{}\"", stmt.seq_name);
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

// Binds `CREATE [UNIQUE] INDEX` against `catalog`:
//   - Resolves target table (`42P01` if absent).
//   - Resolves every index column name to a 0-based user column index,
//     rejecting unknown columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate column names within a single index definition (`42601`).
Result<std::unique_ptr<BoundStatement>> BindCreateIndex(
    const ast::CreateIndexStmt& stmt, const CatalogView& catalog) {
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

  std::string am_lower = stmt.access_method;
  std::transform(
      am_lower.begin(), am_lower.end(), am_lower.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const bool is_hnsw = (am_lower == "hnsw");
  const bool is_bm25 = (am_lower == "bm25");
  const bool is_trigram = (am_lower == "trigram");
  if (!am_lower.empty() && am_lower != "btree" && !is_hnsw && !is_bm25 &&
      !is_trigram) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "access method \"{}\" is not supported",
                          stmt.access_method);
  }

  CreateIndexRequest req;
  req.schema_name = table->schema_name;
  req.index_name = stmt.index_name;
  req.table_name = table->table_name;
  req.is_unique = stmt.is_unique;
  req.if_not_exists = stmt.if_not_exists;
  req.access_method = is_hnsw
                          ? IndexAccessMethod::HNSW
                          : (is_bm25 ? IndexAccessMethod::BM25
                                     : (is_trigram ? IndexAccessMethod::TRIGRAM
                                                   : IndexAccessMethod::BTREE));
  req.key_columns.reserve(stmt.columns.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.columns.size());

  for (const ast::IndexColumnSpec& col : stmt.columns) {
    const std::optional<uint32_t> col_idx =
        table->FindColumnIndex(col.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column \"" + col.col_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "index \"" + stmt.index_name +
                               "\" contains duplicate column \"" +
                               col.col_name + "\"");
    }
    req.key_columns.push_back(IndexColumnDef{*col_idx, col.is_desc});
  }

  if (is_hnsw) {
    if (stmt.is_unique) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "HNSW indexes do not support UNIQUE");
    }
    if (stmt.columns.size() != 1u) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "HNSW indexes support exactly one VECTOR column");
    }
    const ColumnDef& target_col = table->columns[req.key_columns[0].col_idx];
    if (target_col.type.id != TypeId::VECTOR ||
        target_col.type.vector_dim == 0) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "HNSW index requires a fixed-dimension VECTOR(dim) column (column "
          "\"{}\" has type {})",
          target_col.name, target_col.type.Name());
    }

    HnswIndexSpec spec;
    std::string opclass = stmt.columns[0].opclass;
    std::transform(
        opclass.begin(), opclass.end(), opclass.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    constexpr std::string_view kPgCatalogPrefix = "pg_catalog.";
    if (opclass.starts_with(kPgCatalogPrefix)) {
      opclass.erase(0, kPgCatalogPrefix.size());
    }
    if (opclass.empty() || opclass == "vector_l2_ops") {
      spec.metric = VectorDistanceMetric::L2;
    } else if (opclass == "vector_cosine_ops") {
      spec.metric = VectorDistanceMetric::COSINE;
    } else if (opclass == "vector_ip_ops") {
      spec.metric = VectorDistanceMetric::IP;
    } else {
      return Status::Errorf(
          SqlState::UNDEFINED_OBJECT,
          "operator class \"{}\" does not exist for access method \"hnsw\"",
          stmt.columns[0].opclass);
    }

    for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
      std::string k = opt_key_raw;
      std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });

      // Handle string-valued HNSW options before integer parsing.
      if (k == "quantization") {
        std::string v = opt_val;
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });
        if (v == "none" || v == "f32" || v == "float32") {
          spec.quantization = VectorQuantization::NONE;
        } else if (v == "fp16" || v == "f16") {
          spec.quantization = VectorQuantization::FP16;
        } else if (v == "sq8" || v == "int8") {
          spec.quantization = VectorQuantization::SQ8;
        } else if (v == "bq" || v == "binary") {
          spec.quantization = VectorQuantization::BQ;
        } else {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for HNSW option \"quantization\" "
              "(expected none, fp16, sq8, or bq)",
              opt_val);
        }
        continue;
      }

      if (k != "m" && k != "ef_construction") {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "unrecognized HNSW index option \"{}\"",
                              opt_key_raw);
      }

      int64_t parsed = 0;
      const auto [ptr, ec] = std::from_chars(
          opt_val.data(), opt_val.data() + opt_val.size(), parsed);
      if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size()) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid integer value \"{}\" for HNSW option "
                              "\"{}\"",
                              opt_val, opt_key_raw);
      }
      if (k == "m") {
        if (parsed < 2 || parsed > 100) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "HNSW option \"m\" must be between 2 and 100 "
                                "(got {})",
                                parsed);
        }
        spec.m = static_cast<uint16_t>(parsed);
      } else {
        if (parsed < 4 || parsed > 1000) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "HNSW option \"ef_construction\" must be "
                                "between 4 and 1000 (got {})",
                                parsed);
        }
        spec.ef_construction = static_cast<uint16_t>(parsed);
      }
    }

    req.am_spec = std::make_shared<HnswIndexSpec>(spec);
  } else if (is_bm25) {
    if (stmt.is_unique) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "BM25 indexes do not support UNIQUE");
    }
    if (stmt.columns.empty() || stmt.columns.size() > 8u) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "BM25 indexes support between 1 and 8 TEXT/VARCHAR "
                           "columns");
    }
    for (size_t i = 0; i < stmt.columns.size(); ++i) {
      if (stmt.columns[i].is_desc) {
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "BM25 indexes do not support DESC column order");
      }
      if (!stmt.columns[i].opclass.empty()) {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "operator class \"{}\" does not exist for access method \"bm25\"",
            stmt.columns[i].opclass);
      }
      const ColumnDef& target_col = table->columns[req.key_columns[i].col_idx];
      if (target_col.type.id != TypeId::TEXT) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "BM25 index requires TEXT or VARCHAR columns (column \"{}\" has "
            "type {})",
            target_col.name, target_col.type.Name());
      }
    }

    Bm25IndexSpec spec;
    spec.field_weights.assign(stmt.columns.size(), 1.0f);
    bool weights_specified = false;

    for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
      std::string k = opt_key_raw;
      std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });

      if (k == "tokenizer") {
        if (!ParseTextTokenizerKind(opt_val, &spec.tokenizer)) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for BM25 option \"tokenizer\" "
              "(expected standard, english, simple, or jieba)",
              opt_val);
        }
        continue;
      }

      if (k == "k1" || k == "b") {
        double parsed = 0.0;
        const auto [ptr, ec] = std::from_chars(
            opt_val.data(), opt_val.data() + opt_val.size(), parsed);
        if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size() ||
            !std::isfinite(parsed)) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid floating-point value \"{}\" for BM25 option \"{}\"",
              opt_val, opt_key_raw);
        }
        if (k == "k1") {
          if (parsed < 0.0 || parsed > 10.0) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "BM25 option \"k1\" must be between 0.0 and 10.0 (got {})",
                opt_val);
          }
          spec.k1 = static_cast<float>(parsed);
        } else {
          if (parsed < 0.0 || parsed > 1.0) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "BM25 option \"b\" must be between 0.0 and 1.0 (got {})",
                opt_val);
          }
          spec.b = static_cast<float>(parsed);
        }
        continue;
      }

      if (k == "weights") {
        std::vector<float> parsed_weights;
        size_t pos = 0;
        while (pos <= opt_val.size()) {
          const size_t comma = opt_val.find(',', pos);
          std::string_view token =
              (comma == std::string::npos)
                  ? std::string_view(opt_val).substr(pos)
                  : std::string_view(opt_val).substr(pos, comma - pos);
          while (!token.empty() &&
                 std::isspace(static_cast<unsigned char>(token.front())) != 0) {
            token.remove_prefix(1);
          }
          while (!token.empty() &&
                 std::isspace(static_cast<unsigned char>(token.back())) != 0) {
            token.remove_suffix(1);
          }
          double w = 0.0;
          const auto [ptr, ec] =
              std::from_chars(token.data(), token.data() + token.size(), w);
          const float wf = static_cast<float>(w);
          if (token.empty() || ec != std::errc{} ||
              ptr != token.data() + token.size() || !std::isfinite(w) ||
              w <= 0.0 || w > 100.0 || !std::isfinite(wf) || !(wf > 0.0f) ||
              wf > 100.0f) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid weight \"{}\" in BM25 option \"weights\" "
                "(must be in (0.0, 100.0])",
                token);
          }
          parsed_weights.push_back(wf);
          if (comma == std::string::npos) {
            break;
          }
          pos = comma + 1;
        }
        if (parsed_weights.size() != stmt.columns.size()) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "BM25 option \"weights\" count ({}) must match indexed column "
              "count ({})",
              parsed_weights.size(), stmt.columns.size());
        }
        spec.field_weights = std::move(parsed_weights);
        weights_specified = true;
        continue;
      }

      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "unrecognized BM25 index option \"{}\"",
                            opt_key_raw);
    }
    (void)weights_specified;

    // Tokenizer plan invariance: forbid two BM25 indexes on the exact same
    // ordered column list with conflicting tokenizers so non-BM25 fallback
    // plans (`SeqScan`, `B-Tree + Filter`) always agree identically with
    // `Bm25IndexScan`.
    for (const IndexCatalogEntry& existing : table->indexes) {
      const Bm25IndexSpec* existing_spec = existing.SpecAs<Bm25IndexSpec>();
      if (existing_spec == nullptr || existing.key_columns != req.key_columns) {
        continue;
      }
      if (existing_spec->tokenizer != spec.tokenizer) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot create BM25 index \"{}\" with tokenizer '{}' because "
            "existing BM25 index \"{}\" on the same column list uses "
            "tokenizer '{}'",
            stmt.index_name, TextTokenizerName(spec.tokenizer),
            existing.index_name, TextTokenizerName(existing_spec->tokenizer));
      }
    }

    req.am_spec = std::make_shared<Bm25IndexSpec>(std::move(spec));
  } else if (is_trigram) {
    if (stmt.is_unique) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "trigram indexes do not support UNIQUE");
    }
    if (stmt.columns.size() != 1u) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "trigram indexes support exactly one TEXT column");
    }
    if (stmt.columns[0].is_desc) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "trigram indexes do not support DESC column order");
    }
    if (!stmt.columns[0].opclass.empty()) {
      return Status::Errorf(
          SqlState::UNDEFINED_OBJECT,
          "operator class \"{}\" does not exist for access method \"trigram\"",
          stmt.columns[0].opclass);
    }

    const ColumnDef& target_col = table->columns[req.key_columns[0].col_idx];
    if (target_col.type.id != TypeId::TEXT) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "trigram index requires a TEXT or VARCHAR column (column \"{}\" has "
          "type {})",
          target_col.name, target_col.type.Name());
    }

    TrigramIndexSpec spec;
    bool cjk_bigram_specified = false;
    bool cjk_bigram_val = true;

    for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
      std::string k = opt_key_raw;
      std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });

      if (k == "gram_size") {
        int64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(
            opt_val.data(), opt_val.data() + opt_val.size(), parsed);
        if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size() ||
            (parsed != 2 && parsed != 3)) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "trigram option \"gram_size\" must be 2 or 3 (got \"{}\")",
              opt_val);
        }
        spec.gram_size = static_cast<uint8_t>(parsed);
        continue;
      }

      if (k == "cjk_bigram") {
        std::string v = opt_val;
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });
        if (v == "true" || v == "on" || v == "1" || v == "t" || v == "yes") {
          cjk_bigram_val = true;
        } else if (v == "false" || v == "off" || v == "0" || v == "f" ||
                   v == "no") {
          cjk_bigram_val = false;
        } else {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid boolean value \"{}\" for trigram option \"cjk_bigram\"",
              opt_val);
        }
        cjk_bigram_specified = true;
        continue;
      }

      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "unrecognized trigram index option \"{}\"",
                            opt_key_raw);
    }

    if (spec.gram_size == 2u) {
      if (cjk_bigram_specified && cjk_bigram_val) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "trigram option \"cjk_bigram\" is redundant when gram_size = 2");
      }
      spec.cjk_bigram = false;
    } else {
      spec.cjk_bigram = cjk_bigram_specified ? cjk_bigram_val : true;
    }

    req.am_spec = std::make_shared<TrigramIndexSpec>(spec);
  } else if (!stmt.with_options.empty()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "WITH options are not supported for B-Tree indexes");
  }

  return std::make_unique<BoundCreateIndex>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropIndex(
    const ast::DropIndexStmt& stmt, const CatalogView& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot drop system catalog index \"pg_catalog." +
                             stmt.index_name + "\"");
  }

  std::string schema = stmt.schema_name;
  if (schema.empty()) {
    if (auto idx_res = catalog.ResolveIndex("", stmt.index_name);
        idx_res.ok()) {
      schema = idx_res.value().schema_name;
    } else {
      schema = std::string(Catalog::kDefaultSchema);
    }
  }
  return std::make_unique<BoundDropIndex>(std::move(schema), stmt.index_name,
                                          stmt.if_exists, stmt.cascade);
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
    const ast::CreateViewStmt& stmt, const CatalogView& catalog) {
  if (stmt.view_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (stmt.query == nullptr) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE VIEW missing defining SELECT query");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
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

  auto query_res =
      BindSelect(*stmt.query, catalog, /*params=*/nullptr, &view_state);
  if (!query_res.ok()) {
    return query_res.status();
  }
  const auto& bound_select =
      static_cast<const BoundSelect&>(*query_res.value());

  if (stmt.col_names.size() > bound_select.select_list.size()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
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
  req.created_search_path.assign(catalog.search_path().begin(),
                                 catalog.search_path().end());
  req.dep_table_ids = std::move(view_state.direct_dep_table_ids);
  req.dep_view_ids = std::move(view_state.direct_dep_view_ids);
  req.dep_table_cols = std::move(dep_cols);

  return std::make_unique<BoundCreateView>(std::move(req));
}

// Binds `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`.
Result<std::unique_ptr<BoundStatement>> BindDropView(
    const ast::DropViewStmt& stmt, const CatalogView& catalog) {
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
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot drop system catalog relation \"pg_catalog." +
                               ref.table_name + "\"");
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

// Binds `CREATE STATISTICS [IF NOT EXISTS] [[schema.]stat_name] [(kinds)] ON
// col1, col2 [, ...] FROM [schema.]table_name`.
Result<std::unique_ptr<BoundStatement>> BindCreateStatistics(
    const ast::CreateStatisticsStmt& stmt, const CatalogView& catalog) {
  // 1. Validate statistics kind list (default: all three kinds when omitted).
  uint8_t kinds = kExtStatNone;
  if (stmt.stat_types.empty()) {
    kinds = kExtStatAll;
  } else {
    for (const std::string& k : stmt.stat_types) {
      if (k == "ndistinct") {
        kinds |= kExtStatNdistinct;
      } else if (k == "dependencies") {
        kinds |= kExtStatDependencies;
      } else if (k == "mcv") {
        kinds |= kExtStatMcv;
      } else {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "unrecognized statistics kind \"{}\"", k);
      }
    }
  }

  // 2. Validate column count (`2..8`, exact PG `STATS_MAX_DIMENSIONS`).
  if (stmt.column_names.size() < 2) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "extended statistics require at least 2 columns");
  }
  if (stmt.column_names.size() > kMaxExtendedStatColumns) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "cannot have more than {} columns in statistics",
                          kMaxExtendedStatColumns);
  }

  // 3. Resolve target table (reject `pg_catalog`, views, sequences, missing).
  if (stmt.table_schema == Catalog::kPgCatalogSchema) {
    return Status::Error(SqlState::RESERVED_NAME,
                         "cannot create statistics on system catalog relation");
  }
  auto rel_res = catalog.ResolveRelation(stmt.table_schema, stmt.table_name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "relation \"{}\" does not exist", stmt.table_name);
  }
  if (rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Error(SqlState::RESERVED_NAME,
                         "cannot create statistics on system catalog relation");
  }
  if (rel.kind != ResolvedRelationKind::TABLE || rel.table == nullptr) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE, "\"{}\" is not a table",
                          stmt.table_name);
  }
  const TableCatalogEntry& tbl = *rel.table;

  // 4. Resolve statistics schema & name (or synthesize anonymous name in the
  //    target table's schema under the held `TABLE EX` + `STATISTIC EX` MDL).
  std::string target_schema;
  std::string target_name = stmt.stat_name;
  if (target_name.empty()) {
    target_schema = tbl.schema_name;
    target_name = catalog.SynthesizeAnonymousStatName(
        target_schema, tbl.table_name, stmt.column_names);
  } else {
    if (stmt.schema_name == Catalog::kPgCatalogSchema ||
        stmt.schema_name.starts_with("pg_")) {
      return Status::Error(
          SqlState::RESERVED_NAME,
          "permission denied to create statistics in system schema");
    }
    auto sch_res = catalog.ResolveCreationSchema(stmt.schema_name);
    if (!sch_res.ok()) {
      return sch_res.status();
    }
    target_schema = std::move(sch_res).value();
    if (target_schema == Catalog::kPgCatalogSchema ||
        target_schema.starts_with("pg_")) {
      return Status::Error(
          SqlState::RESERVED_NAME,
          "permission denied to create statistics in system schema");
    }
  }

  // 5. Validate column existence, reject hidden `_rowid` and duplicates, and
  //    canonicalize `col_ids` in ascending `ColumnDef::col_id` order.
  const size_t user_col_cnt = (tbl.has_hidden_rowid && !tbl.columns.empty())
                                  ? (tbl.columns.size() - 1)
                                  : tbl.columns.size();

  std::vector<uint32_t> col_ids;
  col_ids.reserve(stmt.column_names.size());
  std::unordered_set<uint32_t> seen_cids;

  for (const std::string& col_name : stmt.column_names) {
    if (col_name == Catalog::kHiddenRowIdColumnName) {
      return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                            "column \"{}\" of relation \"{}\" does not exist",
                            col_name, tbl.table_name);
    }
    const auto idx_opt = tbl.FindColumnIndex(col_name);
    if (!idx_opt.has_value() || *idx_opt >= user_col_cnt) {
      return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                            "column \"{}\" of relation \"{}\" does not exist",
                            col_name, tbl.table_name);
    }
    const uint32_t cid = tbl.columns[*idx_opt].col_id;
    if (!seen_cids.insert(cid).second) {
      return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                            "duplicate column name \"{}\" in statistics",
                            col_name);
    }
    col_ids.push_back(cid);
  }
  std::sort(col_ids.begin(), col_ids.end());

  CreateExtendedStatRequest req;
  req.schema_name = std::move(target_schema);
  req.stat_name = std::move(target_name);
  req.table_id = tbl.table_id;
  req.col_ids = std::move(col_ids);
  req.kinds = kinds;
  req.if_not_exists = stmt.if_not_exists;
  req.require_schema_exists = true;

  return std::make_unique<BoundCreateStatistics>(std::move(req));
}

// Binds `DROP STATISTICS [IF EXISTS] [schema.]s1 [, s2 ...] [RESTRICT|CASCADE]`.
Result<std::unique_ptr<BoundStatement>> BindDropStatistics(
    const ast::DropStatisticsStmt& stmt, const CatalogView& catalog) {
  std::vector<std::pair<std::string, std::string>> targets;
  targets.reserve(stmt.targets.size());

  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "statistics object name cannot be empty");
    }
    if (ref.schema_name == Catalog::kPgCatalogSchema) {
      return Status::Error(
          SqlState::RESERVED_NAME,
          "permission denied to drop statistics in \"pg_catalog\"");
    }

    auto resolved =
        catalog.ResolveExtendedStat(ref.schema_name, ref.table_name);
    if (!resolved.ok()) {
      if (stmt.if_exists) {
        std::string fallback_sch = ref.schema_name.empty()
                                       ? std::string(Catalog::kDefaultSchema)
                                       : ref.schema_name;
        targets.emplace_back(std::move(fallback_sch), ref.table_name);
        continue;
      }
      return resolved.status();
    }

    targets.emplace_back(resolved.value().def.schema_name,
                         resolved.value().def.stat_name);
  }

  return std::make_unique<BoundDropStatistics>(std::move(targets),
                                               stmt.if_exists, stmt.cascade);
}

// Binds `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`.
Result<std::unique_ptr<BoundStatement>> BindAlterView(
    const ast::AlterViewStmt& stmt, const CatalogView& catalog) {
  if (stmt.view_name.empty() || stmt.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot alter system catalog relation \"pg_catalog." +
                             stmt.view_name + "\"");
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
    const ast::CreateTypeStmt& stmt, const CatalogView& catalog) {
  if (stmt.type_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "type name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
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
    const ast::DropTypeStmt& stmt, const CatalogView& catalog) {
  std::vector<BoundDropType::Target> targets;
  targets.reserve(stmt.targets.size());
  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.schema_name == "pg_catalog") {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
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

}  // namespace binder_detail

using namespace binder_detail;

Result<ForeignKeyConstraintDef> Binder::ValidateAndBuildAlterForeignKey(
    const TableCatalogEntry& child_table, const ast::ForeignKeySpec& spec,
    const CatalogView& catalog) {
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
  if (!spec.ref_schema.empty() && spec.ref_schema == child_table.schema_name &&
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
      return Status::Error(SqlState::INVALID_FOREIGN_KEY,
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
    const ast::Expr& expr, const LogicalType& target_type,
    const CatalogView& catalog) {
  BindContext empty_ctx;
  empty_ctx.allow_aggregates = false;
  empty_ctx.catalog = catalog;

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

namespace {

// Parses a static `[schema.]sequence_name` literal from `nextval('...')`,
// `currval('...')`, or `setval('...', ...)` (mirroring `mdl_extractor.cpp`
// identifier trimming, unquoting, and ASCII lowercasing for unquoted segments).
bool ParseDefaultSeqLiteralName(std::string_view raw, std::string* schema_out,
                                std::string* name_out) {
  auto trim = [](std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
      sv.remove_suffix(1);
    }
    return sv;
  };

  auto unquote = [](std::string_view seg) -> std::string {
    if (seg.size() >= 2 && seg.front() == '"' && seg.back() == '"') {
      seg.remove_prefix(1);
      seg.remove_suffix(1);
      std::string out;
      out.reserve(seg.size());
      for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '"' && i + 1 < seg.size() && seg[i + 1] == '"') {
          out.push_back('"');
          ++i;
        } else {
          out.push_back(seg[i]);
        }
      }
      return out;
    }
    std::string out(seg);
    for (char& ch : out) {
      if (ch >= 'A' && ch <= 'Z') {
        ch = static_cast<char>(ch - 'A' + 'a');
      }
    }
    return out;
  };

  raw = trim(raw);
  if (raw.empty()) {
    return false;
  }

  bool in_quotes = false;
  size_t dot_pos = std::string_view::npos;
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '"') {
      if (in_quotes && i + 1 < raw.size() && raw[i + 1] == '"') {
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (raw[i] == '.' && !in_quotes) {
      if (dot_pos != std::string_view::npos) {
        return false;
      }
      dot_pos = i;
    }
  }

  if (dot_pos == std::string_view::npos) {
    schema_out->clear();
    *name_out = unquote(raw);
  } else {
    *schema_out = unquote(trim(raw.substr(0, dot_pos)));
    *name_out = unquote(trim(raw.substr(dot_pos + 1)));
  }
  return !name_out->empty();
}

// Extracts a static sequence string literal from `'seq'` or `'seq'::regclass`.
bool TryExtractDefaultStaticSeqLiteral(const ast::Expr* arg,
                                       std::string* schema_out,
                                       std::string* name_out) {
  if (arg == nullptr) {
    return false;
  }

  const ast::Expr* inner = arg;
  if (inner->kind == ast::ExprKind::TYPE_CAST) {
    const auto& tc = static_cast<const ast::TypeCastExpr&>(*inner);
    if (!tc.is_regclass) {
      return false;
    }
    inner = tc.arg.get();
    if (inner == nullptr) {
      return false;
    }
  }

  if (inner->kind != ast::ExprKind::LITERAL) {
    return false;
  }
  const auto& lit = static_cast<const ast::LiteralExpr&>(*inner);
  if (lit.value.Type().id != TypeId::TEXT || lit.value.IsNull()) {
    return false;
  }
  return ParseDefaultSeqLiteralName(lit.value.GetText(), schema_out, name_out);
}

void WalkDefaultExprForSeqRefs(const ast::Expr* expr,
                               const CatalogView& catalog,
                               std::vector<DefaultSequenceRef>* out) {
  if (expr == nullptr || expr->kind == ast::ExprKind::SUBQUERY) {
    return;
  }

  if (expr->kind == ast::ExprKind::FUNC_CALL) {
    const auto& f = static_cast<const ast::FuncCallExpr&>(*expr);
    if (!f.args.empty() &&
        (f.func_name == "nextval" || f.func_name == "currval" ||
         f.func_name == "setval")) {
      std::string seq_schema;
      std::string seq_name;
      if (TryExtractDefaultStaticSeqLiteral(f.args[0].get(), &seq_schema,
                                            &seq_name)) {
        DefaultSequenceRef ref;
        if (auto resolved = catalog.ResolveSequence(seq_schema, seq_name);
            resolved.ok()) {
          ref.seq_id = resolved.value().seq_id;
          ref.schema_name = resolved.value().schema_name;
          ref.seq_name = resolved.value().seq_name;
        } else {
          ref.seq_id = 0;
          // Leave `schema_name` empty when unqualified and unresolved at DDL
          // bind time so runtime MDL extraction resolves through the active
          // `search_path` instead of hardcoding `"public"`.
          ref.schema_name = std::move(seq_schema);
          ref.seq_name = std::move(seq_name);
        }

        const bool duplicate = std::any_of(
            out->begin(), out->end(), [&](const DefaultSequenceRef& existing) {
              return existing.seq_id == ref.seq_id &&
                     existing.schema_name == ref.schema_name &&
                     existing.seq_name == ref.seq_name;
            });
        if (!duplicate) {
          out->push_back(std::move(ref));
        }
      }
    }
  }

  ast::ForEachChildExpr(*expr, [&](const ast::Expr* child) {
    WalkDefaultExprForSeqRefs(child, catalog, out);
  });
}

}  // namespace

std::vector<DefaultSequenceRef> Binder::ExtractDefaultSequenceRefs(
    const ast::Expr& expr, const CatalogView& catalog) {
  std::vector<DefaultSequenceRef> refs;
  WalkDefaultExprForSeqRefs(&expr, catalog, &refs);
  return refs;
}

namespace {

Result<std::unique_ptr<BoundExpr>> BindTableRowPredicateExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const CatalogView& catalog, std::string_view context_lower,
    std::string_view context_upper) {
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

  binder_detail::BindContext ctx;
  ctx.allow_aggregates = false;
  ctx.catalog = catalog;
  if (Status st = binder_detail::AddRelationBinding(
          &ctx,
          binder_detail::TableBinding{table.schema_name, table.table_name, "",
                                      std::move(cols), AllocateTableIndex()});
      !st.ok()) {
    return st;
  }

  auto bound_res =
      binder_detail::BindExpr(expr, ctx, LogicalType{TypeId::BOOLEAN});
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (binder_detail::ExprContainsSubquery(*bound_res.value())) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "cannot use subquery in {}", context_lower);
  }
  if (binder_detail::ExprContainsParam(*bound_res.value())) {
    return Status::Errorf(SqlState::SYNTAX_ERROR, "cannot use parameter in {}",
                          context_lower);
  }

  const TypeId ret_id = bound_res.value()->return_type.id;
  if (ret_id != TypeId::BOOLEAN && ret_id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "argument of {} must be type boolean, not type {}",
                          context_upper, bound_res.value()->return_type.Name());
  }

  std::unique_ptr<BoundExpr> result = std::move(bound_res.value());
  if (ret_id == TypeId::SQL_NULL) {
    result = binder_detail::EnsureCast(std::move(result),
                                       LogicalType{TypeId::BOOLEAN});
  }

  // Resolve physical `col_idx = binding.column_index` so callers can pass a
  // `DataChunk` matching `table`'s user columns directly to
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

}  // namespace

Result<std::unique_ptr<BoundExpr>> Binder::BindTableCheckExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const CatalogView& catalog) {
  return BindTableRowPredicateExpr(table, expr, catalog, "check constraint",
                                   "CHECK");
}

Result<std::unique_ptr<BoundExpr>> Binder::BindCopyWhereExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const CatalogView& catalog) {
  return BindTableRowPredicateExpr(table, expr, catalog, "COPY WHERE clause",
                                   "COPY WHERE");
}

Result<std::unique_ptr<BoundExpr>> Binder::BindAlterColumnUsingExpr(
    const TableCatalogEntry& table, uint32_t target_col_idx,
    const LogicalType& new_type, const ast::Expr* using_expr,
    const CatalogView& catalog) {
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
    ctx.catalog = catalog;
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

Result<BoundTableStorageOptions> Binder::BindTableStorageOptions(
    const ast::TableStorageOptions& options, bool is_reset) {
  constexpr int64_t kMinRowGroupRows = 1024;
  constexpr int64_t kMaxRowGroupRows = 1048576;
  constexpr uint32_t kDefaultRowGroupRows = 65536;

  auto to_lower_ascii = [](std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
      out.push_back(text_utils::ToLowerAscii(ch));
    }
    return out;
  };

  BoundTableStorageOptions out;
  std::unordered_set<std::string> seen_keys;
  seen_keys.reserve(options.size());

  for (const ast::TableStorageOption& opt : options) {
    const std::string key = to_lower_ascii(opt.key);
    if (!seen_keys.insert(key).second) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "parameter \"{}\" specified more than once", key);
    }

    if (key == "columnar_replica") {
      if (is_reset) {
        out.columnar_replica = false;
        continue;
      }

      switch (opt.value_kind) {
        case ast::TableStorageOption::ValueKind::NONE:
          out.columnar_replica = true;
          break;
        case ast::TableStorageOption::ValueKind::BOOLEAN:
          out.columnar_replica = opt.bool_val;
          break;
        case ast::TableStorageOption::ValueKind::INTEGER:
          if (opt.int_val == 1) {
            out.columnar_replica = true;
          } else if (opt.int_val == 0) {
            out.columnar_replica = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for boolean parameter \"{}\"",
                opt.int_val, key);
          }
          break;
        case ast::TableStorageOption::ValueKind::STRING: {
          const std::string val = to_lower_ascii(opt.str_val);
          if (val == "on" || val == "true" || val == "1") {
            out.columnar_replica = true;
          } else if (val == "off" || val == "false" || val == "0") {
            out.columnar_replica = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for boolean parameter \"{}\"",
                opt.str_val, key);
          }
          break;
        }
        case ast::TableStorageOption::ValueKind::FLOAT:
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for boolean parameter \"{}\"", opt.str_val,
              key);
      }
      continue;
    }

    if (key == "columnar_compression") {
      if (is_reset) {
        out.columnar_compression = ColumnarCompression::ZSTD;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected 'zstd', 'lz4', or "
            "'none'",
            key);
      }
      const std::string val = to_lower_ascii(opt.str_val);
      if (val == "zstd") {
        out.columnar_compression = ColumnarCompression::ZSTD;
      } else if (val == "lz4") {
        out.columnar_compression = ColumnarCompression::LZ4;
      } else if (val == "none") {
        out.columnar_compression = ColumnarCompression::NONE;
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value \"{}\" for parameter \"{}\": expected 'zstd', "
            "'lz4', or 'none'",
            opt.str_val, key);
      }
      continue;
    }

    if (key == "columnar_row_group_rows") {
      if (is_reset) {
        out.columnar_row_group_rows = kDefaultRowGroupRows;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::INTEGER) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid value for integer parameter \"{}\"",
                              key);
      }
      if (opt.int_val < kMinRowGroupRows || opt.int_val > kMaxRowGroupRows) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "value {} for parameter \"{}\" is out of range [{}, {}]",
            opt.int_val, key, kMinRowGroupRows, kMaxRowGroupRows);
      }
      out.columnar_row_group_rows = static_cast<uint32_t>(opt.int_val);
      continue;
    }

    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unrecognized parameter \"{}\"", key);
  }

  return out;
}

}  // namespace rocksql
