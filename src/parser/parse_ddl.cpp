// =============================================================================
// parser/parse_ddl.cpp — Protobuf-C DDL Statement Converters
// =============================================================================
//
// Translates PostgreSQL `libpg-query` DDL statement nodes into RockSQL AST:
//   - `CREATE/ALTER/DROP SEQUENCE`, `CREATE/DROP/ALTER TABLE`, `TRUNCATE`,
//     `CREATE TABLE AS`, `CREATE/DROP INDEX`, `CREATE/DROP/ALTER SCHEMA`,
//     `CREATE/DROP/ALTER VIEW`, `CREATE/DROP TYPE`, and `RENAME` statements.
// =============================================================================

#include "parser/parser_internal.hpp"

#include <pg_query.h>

#include <charconv>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"

namespace rocksql::parser_detail {

namespace {

// -----------------------------------------------------------------------------
// DDL (`CREATE/ALTER/DROP SEQUENCE`, `CREATE/DROP TABLE`, `CREATE/DROP INDEX`)
// -----------------------------------------------------------------------------

// Parses a signed 64-bit integer value from a PostgreSQL `DefElem.arg` node
// (`Integer` for 32-bit values, `Float` with pure integer string for 64-bit or
// negative values).
Result<int64_t> ParseSequenceInt64(const PgQuery__Node* arg,
                                   std::string_view opt_name) {
  if (arg == nullptr) {
    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "sequence option '{}' requires an integer value",
                          opt_name);
  }
  if (arg->node_case == PG_QUERY__NODE__NODE_INTEGER &&
      arg->integer != nullptr) {
    return static_cast<int64_t>(arg->integer->ival);
  }
  if (arg->node_case == PG_QUERY__NODE__NODE_FLOAT && arg->float_ != nullptr) {
    const std::string_view raw = PbStr(arg->float_->fval);
    int64_t parsed = 0;
    const auto [ptr, ec] =
        std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
    if (ec == std::errc{} && ptr == raw.data() + raw.size()) {
      return parsed;
    }
    if (ec == std::errc::result_out_of_range) {
      return Status::Errorf(SqlState::NUMERIC_OUT_OF_RANGE,
                            "value \"{}\" is out of range for bigint", raw);
    }
  }
  return Status::Errorf(SqlState::SYNTAX_ERROR,
                        "sequence option '{}' must be an integer", opt_name);
}

// Parses a list of `DefElem` sequence options shared by `CREATE SEQUENCE`,
// `ALTER SEQUENCE`, and `GENERATED ... AS IDENTITY (<options>)`.
Status ParseSequenceOptions(std::span<PgQuery__Node* const> opt_nodes,
                            bool allow_restart, bool allow_owned_by,
                            ast::SequenceOptions* out) {
  bool seen_as = false;
  bool seen_inc = false;
  bool seen_min = false;
  bool seen_max = false;
  bool seen_start = false;
  bool seen_restart = false;
  bool seen_cache = false;
  bool seen_cycle = false;
  bool seen_owned = false;

  for (const PgQuery__Node* node : opt_nodes) {
    if (node == nullptr || node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        node->def_elem == nullptr) {
      return Unsupported("unexpected sequence option node");
    }

    const PgQuery__DefElem& de = *node->def_elem;
    const std::string opt_name = ToLowerAscii(PbStr(de.defname));

    if (opt_name == "as") {
      if (seen_as) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence AS options");
      }
      seen_as = true;
      if (de.arg == nullptr ||
          de.arg->node_case != PG_QUERY__NODE__NODE_TYPE_NAME ||
          de.arg->type_name == nullptr) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "AS option requires a type name");
      }
      auto dt = ParseTypeName(*de.arg->type_name);
      if (!dt.ok())
        return dt.status();
      if (dt.value().id != TypeId::INT4 && dt.value().id != TypeId::INT8) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "sequence type must be integer or bigint");
      }
      out->data_type = dt.value();
    } else if (opt_name == "increment") {
      if (seen_inc) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence INCREMENT options");
      }
      seen_inc = true;
      auto val = ParseSequenceInt64(de.arg, "INCREMENT");
      if (!val.ok())
        return val.status();
      out->increment = val.value();
    } else if (opt_name == "minvalue") {
      if (seen_min) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence MINVALUE options");
      }
      seen_min = true;
      if (de.arg == nullptr) {
        out->no_min_value = true;
      } else {
        auto val = ParseSequenceInt64(de.arg, "MINVALUE");
        if (!val.ok())
          return val.status();
        out->min_value = val.value();
      }
    } else if (opt_name == "maxvalue") {
      if (seen_max) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence MAXVALUE options");
      }
      seen_max = true;
      if (de.arg == nullptr) {
        out->no_max_value = true;
      } else {
        auto val = ParseSequenceInt64(de.arg, "MAXVALUE");
        if (!val.ok())
          return val.status();
        out->max_value = val.value();
      }
    } else if (opt_name == "start") {
      if (seen_start) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence START options");
      }
      seen_start = true;
      auto val = ParseSequenceInt64(de.arg, "START");
      if (!val.ok())
        return val.status();
      out->start_value = val.value();
    } else if (opt_name == "restart") {
      if (!allow_restart) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "RESTART option is not allowed in CREATE SEQUENCE");
      }
      if (seen_restart) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence RESTART options");
      }
      seen_restart = true;
      out->has_restart = true;
      if (de.arg != nullptr) {
        auto val = ParseSequenceInt64(de.arg, "RESTART");
        if (!val.ok())
          return val.status();
        out->restart_value = val.value();
      }
    } else if (opt_name == "cache") {
      if (seen_cache) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence CACHE options");
      }
      seen_cache = true;
      auto val = ParseSequenceInt64(de.arg, "CACHE");
      if (!val.ok())
        return val.status();
      out->cache_size = val.value();
    } else if (opt_name == "cycle") {
      if (seen_cycle) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence CYCLE options");
      }
      seen_cycle = true;
      if (de.arg == nullptr ||
          de.arg->node_case != PG_QUERY__NODE__NODE_BOOLEAN ||
          de.arg->boolean == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: CYCLE option missing boolean arg");
      }
      out->cycle = (de.arg->boolean->boolval != 0);
    } else if (opt_name == "owned_by") {
      if (!allow_owned_by) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "OWNED BY is not allowed inside GENERATED AS IDENTITY options");
      }
      if (seen_owned) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence OWNED BY options");
      }
      seen_owned = true;
      out->has_owned_by = true;
      if (de.arg == nullptr || de.arg->node_case != PG_QUERY__NODE__NODE_LIST ||
          de.arg->list == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: OWNED BY option missing list arg");
      }
      const auto parts = PbNodes(de.arg->list->items, de.arg->list->n_items);
      if (parts.size() == 1) {
        auto s0 = ExtractPgStringNode(parts[0]);
        if (!s0.ok())
          return s0.status();
        if (ToLowerAscii(s0.value()) != "none") {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "invalid OWNED BY specification (expected table.column or NONE)");
        }
        out->owned_by_none = true;
      } else if (parts.size() == 2) {
        auto tbl = ExtractPgStringNode(parts[0]);
        if (!tbl.ok())
          return tbl.status();
        auto col = ExtractPgStringNode(parts[1]);
        if (!col.ok())
          return col.status();
        out->owned_by_table = std::move(tbl.value());
        out->owned_by_col = std::move(col.value());
      } else if (parts.size() == 3) {
        auto sch = ExtractPgStringNode(parts[0]);
        if (!sch.ok())
          return sch.status();
        auto tbl = ExtractPgStringNode(parts[1]);
        if (!tbl.ok())
          return tbl.status();
        auto col = ExtractPgStringNode(parts[2]);
        if (!col.ok())
          return col.status();
        out->owned_by_schema = std::move(sch.value());
        out->owned_by_table = std::move(tbl.value());
        out->owned_by_col = std::move(col.value());
      } else {
        return Unsupported("cross-database OWNED BY target in sequence");
      }
    } else {
      return Unsupported(fmt::format("sequence option '{}'", opt_name));
    }
  }
  return Status::Ok();
}

}  // namespace

Result<std::unique_ptr<ast::Statement>> ParseCreateSeqStmt(
    const PgQuery__CreateSeqStmt& stmt) {
  if (stmt.sequence == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateSeqStmt missing sequence");
  }
  auto rel = ParseRangeVar(*stmt.sequence, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  auto out = std::make_unique<ast::CreateSequenceStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->seq_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);

  if (Status st = ParseSequenceOptions(PbNodes(stmt.options, stmt.n_options),
                                       /*allow_restart=*/false,
                                       /*allow_owned_by=*/true, &out->options);
      !st.ok()) {
    return st;
  }
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseAlterSeqStmt(
    const PgQuery__AlterSeqStmt& stmt) {
  if (stmt.sequence == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AlterSeqStmt missing sequence");
  }
  auto rel = ParseRangeVar(*stmt.sequence, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  auto out = std::make_unique<ast::AlterSequenceStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->seq_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  if (Status st = ParseSequenceOptions(PbNodes(stmt.options, stmt.n_options),
                                       /*allow_restart=*/true,
                                       /*allow_owned_by=*/true, &out->options);
      !st.ok()) {
    return st;
  }
  return out;
}

namespace {

// Translates PostgreSQL's 1-character `fk_del_action` / `fk_upd_action` code
// (`""` or `"a"`, `"r"`, `"c"`, `"n"`, `"d"`) into `ForeignKeyAction`.
Result<ForeignKeyAction> ParseFkActionCode(std::string_view code) {
  if (code.empty() || code == "a")
    return ForeignKeyAction::NO_ACTION;
  if (code == "r")
    return ForeignKeyAction::RESTRICT;
  if (code == "c")
    return ForeignKeyAction::CASCADE;
  if (code == "n")
    return ForeignKeyAction::SET_NULL;
  if (code == "d")
    return ForeignKeyAction::SET_DEFAULT;
  return Unsupported(fmt::format("FOREIGN KEY action '{}'", code));
}

// Parses a `CONSTR_FOREIGN` node into `ast::ForeignKeySpec`. When
// `inline_col_name` is non-empty, populates `spec.columns = {inline_col_name}`
// (column-level `REFERENCES`); otherwise reads `constraint.fk_attrs`.
Result<ast::ForeignKeySpec> ParseForeignKeyConstraint(
    const PgQuery__Constraint& constraint, std::string_view inline_col_name) {
  if (constraint.deferrable || constraint.initdeferred) {
    return Unsupported("DEFERRABLE foreign key constraint");
  }
  if (constraint.skip_validation) {
    return Unsupported("NOT VALID foreign key constraint");
  }
  if (!PbNodes(constraint.fk_del_set_cols, constraint.n_fk_del_set_cols)
           .empty()) {
    return Unsupported("ON DELETE SET NULL/DEFAULT (column_list)");
  }
  if (constraint.fk_with_period || constraint.pk_with_period) {
    return Unsupported("PERIOD foreign key constraint");
  }

  const std::string_view match_type = PbStr(constraint.fk_matchtype);
  if (!match_type.empty() && match_type != "s") {
    return Unsupported("FOREIGN KEY MATCH FULL / MATCH PARTIAL");
  }

  if (constraint.pktable == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CONSTR_FOREIGN missing pktable");
  }
  auto ref_rel = ParseRangeVar(*constraint.pktable, /*allow_alias=*/false);
  if (!ref_rel.ok())
    return ref_rel.status();

  auto on_del = ParseFkActionCode(PbStr(constraint.fk_del_action));
  if (!on_del.ok())
    return on_del.status();
  auto on_upd = ParseFkActionCode(PbStr(constraint.fk_upd_action));
  if (!on_upd.ok())
    return on_upd.status();

  ast::ForeignKeySpec spec;
  spec.name = std::string(PbStr(constraint.conname));
  spec.ref_schema = std::move(ref_rel.value().schema_name);
  spec.ref_table = std::move(ref_rel.value().table_name);
  spec.on_delete = on_del.value();
  spec.on_update = on_upd.value();

  if (!inline_col_name.empty()) {
    spec.columns.emplace_back(inline_col_name);
  } else {
    const auto fk_nodes = PbNodes(constraint.fk_attrs, constraint.n_fk_attrs);
    if (fk_nodes.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: table FOREIGN KEY missing fk_attrs");
    }
    spec.columns.reserve(fk_nodes.size());
    for (const PgQuery__Node* n : fk_nodes) {
      auto col_name = ExtractPgStringNode(n);
      if (!col_name.ok())
        return col_name.status();
      spec.columns.push_back(std::move(col_name.value()));
    }
  }

  const auto pk_nodes = PbNodes(constraint.pk_attrs, constraint.n_pk_attrs);
  spec.ref_columns.reserve(pk_nodes.size());
  for (const PgQuery__Node* n : pk_nodes) {
    auto col_name = ExtractPgStringNode(n);
    if (!col_name.ok())
      return col_name.status();
    spec.ref_columns.push_back(std::move(col_name.value()));
  }

  return spec;
}

// Applies a single column-level `Constraint` (`PRIMARY KEY`, `NOT NULL`,
// `NULL`, `DEFAULT`, `IDENTITY`, `CHECK`, `UNIQUE`, `REFERENCES`) onto `col`.
Status ApplyColumnConstraint(const PgQuery__Constraint& constraint,
                             ast::ColumnSpec* col, bool* saw_null,
                             bool* saw_not_null) {
  if (constraint.deferrable || constraint.initdeferred) {
    return Unsupported("DEFERRABLE column constraint");
  }

  switch (constraint.contype) {
    case PG_QUERY__CONSTR_TYPE__CONSTR_PRIMARY:
      if (!PbNodes(constraint.keys, constraint.n_keys).empty() ||
          !PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr) {
        return Unsupported("primary key options on column constraint");
      }
      col->is_primary_key = true;
      col->nullable = false;
      if (!PbStr(constraint.conname).empty()) {
        col->pk_constraint_name = std::string(PbStr(constraint.conname));
      }
      return Status::Ok();

    case PG_QUERY__CONSTR_TYPE__CONSTR_NOTNULL:
      if (constraint.is_no_inherit) {
        return Unsupported("NO INHERIT NOT NULL constraint");
      }
      if (*saw_null) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "conflicting NULL/NOT NULL declarations for column \"{}\"",
            col->name);
      }
      *saw_not_null = true;
      col->nullable = false;
      return Status::Ok();

    case PG_QUERY__CONSTR_TYPE__CONSTR_NULL:
      if (*saw_not_null || col->is_primary_key ||
          col->identity != IdentityKind::NONE || col->is_serial) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "conflicting NULL/NOT NULL declarations for column \"{}\"",
            col->name);
      }
      *saw_null = true;
      col->nullable = true;
      return Status::Ok();

    case PG_QUERY__CONSTR_TYPE__CONSTR_DEFAULT: {
      if (col->default_expr != nullptr || col->is_serial) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "multiple default values specified for column \"{}\"", col->name);
      }
      if (col->identity != IdentityKind::NONE) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "both default and identity specified for column \"{}\"", col->name);
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: DEFAULT constraint missing raw_expr");
      }
      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok())
        return expr.status();
      col->default_expr_sql = ast::FormatExpr(*expr.value());
      col->default_expr = std::move(expr.value());
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_IDENTITY: {
      if (col->identity != IdentityKind::NONE) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "multiple identity specifications for column \"{}\"", col->name);
      }
      if (col->default_expr != nullptr || col->is_serial) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "both default and identity specified for column \"{}\"", col->name);
      }
      if (*saw_null) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "conflicting NULL/NOT NULL declarations for column \"{}\"",
            col->name);
      }
      const std::string_view when = PbStr(constraint.generated_when);
      if (when == "a") {
        col->identity = IdentityKind::ALWAYS;
      } else if (when == "d") {
        col->identity = IdentityKind::BY_DEFAULT;
      } else {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: CONSTR_IDENTITY has invalid generated_when");
      }
      col->nullable = false;
      *saw_not_null = true;

      const auto opts = PbNodes(constraint.options, constraint.n_options);
      if (!opts.empty()) {
        ast::SequenceOptions seq_opts;
        if (Status st =
                ParseSequenceOptions(opts, /*allow_restart=*/false,
                                     /*allow_owned_by=*/false, &seq_opts);
            !st.ok()) {
          return st;
        }
        col->identity_options = std::move(seq_opts);
      }
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_CHECK: {
      if (constraint.is_no_inherit) {
        return Unsupported("NO INHERIT CHECK constraint");
      }
      if (constraint.skip_validation) {
        return Unsupported("NOT VALID CHECK constraint");
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: CHECK constraint missing raw_expr");
      }
      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok())
        return expr.status();
      std::string expr_sql = ast::FormatExpr(*expr.value());
      col->checks.push_back(ast::CheckConstraintSpec{
          std::string(PbStr(constraint.conname)),
          std::move(expr.value()),
          std::move(expr_sql),
      });
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_UNIQUE: {
      if (constraint.nulls_not_distinct) {
        return Unsupported("UNIQUE NULLS NOT DISTINCT constraint");
      }
      if (!PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr ||
          !PbStr(constraint.indexspace).empty()) {
        return Unsupported(
            "UNIQUE constraint INCLUDE/WHERE/TABLESPACE options");
      }
      col->is_unique = true;
      if (!PbStr(constraint.conname).empty()) {
        col->unique_constraint_name = std::string(PbStr(constraint.conname));
      }
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN: {
      auto fk_res = ParseForeignKeyConstraint(constraint, col->name);
      if (!fk_res.ok())
        return fk_res.status();
      col->foreign_keys.push_back(std::move(fk_res.value()));
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_GENERATED: {
      if (col->generated_kind != GeneratedKind::NONE) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "multiple generation clauses specified for column \"" + col->name +
                "\"");
      }
      if (col->default_expr != nullptr || col->identity != IdentityKind::NONE ||
          col->is_serial) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "cannot combine GENERATED ALWAYS AS (...) with DEFAULT or "
            "IDENTITY on column \"" +
                col->name + "\"");
      }

      // PostgreSQL 18 defaults omitted storage mode on `GENERATED ALWAYS AS`
      // to `VIRTUAL` (`generated_kind == "v"` or empty). Stage 2A supports
      // strictly `STORED` (`generated_kind == "s"`).
      const std::string_view gkind = PbStr(constraint.generated_kind);
      if (gkind != "s") {
        return Unsupported(
            "GENERATED ALWAYS AS (...) VIRTUAL columns (specify STORED)");
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: GENERATED constraint missing raw_expr");
      }

      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok()) {
        return expr.status();
      }
      col->generated_kind = GeneratedKind::STORED;
      col->generated_expr_sql = ast::FormatExpr(*expr.value());
      col->generated_expr = std::move(expr.value());
      return Status::Ok();
    }

    default:
      return Unsupported(fmt::format(
          "column constraint '{}'",
          PbEnumName(pg_query__constr_type__descriptor, constraint.contype)));
  }
}

// Applies a table-level `PRIMARY KEY`, `UNIQUE`, `CHECK`, or `FOREIGN KEY`
// constraint onto `out`.
Status ApplyTableConstraint(const PgQuery__Constraint& constraint,
                            ast::CreateTableStmt* out) {
  if (constraint.deferrable || constraint.initdeferred) {
    return Unsupported("DEFERRABLE table constraint");
  }

  switch (constraint.contype) {
    case PG_QUERY__CONSTR_TYPE__CONSTR_PRIMARY: {
      if (!out->table_pk_cols.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "multiple primary keys for table are not allowed");
      }
      if (!PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr) {
        return Unsupported("primary key INCLUDE or WHERE clause");
      }

      const auto key_nodes = PbNodes(constraint.keys, constraint.n_keys);
      if (key_nodes.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: PRIMARY KEY constraint missing keys");
      }

      if (!PbStr(constraint.conname).empty()) {
        out->pk_constraint_name = std::string(PbStr(constraint.conname));
      }
      for (const PgQuery__Node* key_node : key_nodes) {
        auto col_name = ExtractPgStringNode(key_node);
        if (!col_name.ok())
          return col_name.status();
        out->table_pk_cols.push_back(std::move(col_name.value()));
      }
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_UNIQUE: {
      if (constraint.nulls_not_distinct) {
        return Unsupported("UNIQUE NULLS NOT DISTINCT constraint");
      }
      if (!PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr ||
          !PbStr(constraint.indexspace).empty()) {
        return Unsupported(
            "UNIQUE constraint INCLUDE/WHERE/TABLESPACE options");
      }

      const auto key_nodes = PbNodes(constraint.keys, constraint.n_keys);
      if (key_nodes.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: UNIQUE constraint missing keys");
      }

      ast::UniqueConstraintSpec uq;
      uq.name = std::string(PbStr(constraint.conname));
      uq.columns.reserve(key_nodes.size());
      for (const PgQuery__Node* key_node : key_nodes) {
        auto col_name = ExtractPgStringNode(key_node);
        if (!col_name.ok())
          return col_name.status();
        uq.columns.push_back(std::move(col_name.value()));
      }
      out->unique_constraints.push_back(std::move(uq));
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_CHECK: {
      if (constraint.is_no_inherit) {
        return Unsupported("NO INHERIT CHECK constraint");
      }
      if (constraint.skip_validation) {
        return Unsupported("NOT VALID CHECK constraint");
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: CHECK constraint missing raw_expr");
      }
      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok())
        return expr.status();
      std::string expr_sql = ast::FormatExpr(*expr.value());
      out->check_constraints.push_back(ast::CheckConstraintSpec{
          std::string(PbStr(constraint.conname)),
          std::move(expr.value()),
          std::move(expr_sql),
      });
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN: {
      auto fk_res =
          ParseForeignKeyConstraint(constraint, /*inline_col_name=*/"");
      if (!fk_res.ok())
        return fk_res.status();
      out->foreign_keys.push_back(std::move(fk_res.value()));
      return Status::Ok();
    }

    default:
      return Unsupported(fmt::format(
          "table constraint '{}'",
          PbEnumName(pg_query__constr_type__descriptor, constraint.contype)));
  }
}

// Inspects `type_name` for PostgreSQL `SERIAL` pseudo-types (`serial`,
// `serial4`, `smallserial`, `serial2` -> `INT4`; `bigserial`, `serial8` ->
// `INT8`), returning `std::nullopt` for regular SQL types.
Result<std::optional<LogicalType>> TryParseSerialPseudoType(
    const PgQuery__TypeName& type_name) {
  const auto names = PbNodes(type_name.names, type_name.n_names);
  if (names.empty()) {
    return std::optional<LogicalType>{std::nullopt};
  }
  auto qname = ExtractPgQualifiedName(names, "qualified serial type name");
  if (!qname.ok())
    return qname.status();
  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return std::optional<LogicalType>{std::nullopt};
  }

  const std::string lower = ToLowerAscii(qname.value().name);
  LogicalType serial_type;
  if (lower == "serial" || lower == "serial4" || lower == "smallserial" ||
      lower == "serial2") {
    serial_type = LogicalType{TypeId::INT4};
  } else if (lower == "bigserial" || lower == "serial8") {
    serial_type = LogicalType{TypeId::INT8};
  } else {
    return std::optional<LogicalType>{std::nullopt};
  }

  if (!PbNodes(type_name.typmods, type_name.n_typmods).empty() ||
      !PbNodes(type_name.array_bounds, type_name.n_array_bounds).empty()) {
    return Unsupported("type modifiers or array bounds on SERIAL column");
  }
  return std::optional<LogicalType>{serial_type};
}

Result<ast::ColumnSpec> ParseColumnDef(const PgQuery__ColumnDef& col_def,
                                       bool allow_missing_type = false) {
  if (col_def.raw_default != nullptr || col_def.cooked_default != nullptr) {
    return Unsupported("column raw/cooked default outside constraint list");
  }
  if (col_def.coll_clause != nullptr) {
    return Unsupported("column COLLATE clause");
  }
  if (!PbStr(col_def.identity).empty()) {
    return Unsupported("direct ColumnDef.identity attribute");
  }
  if (!PbStr(col_def.generated).empty()) {
    return Unsupported("GENERATED ALWAYS AS columns");
  }
  if (!PbNodes(col_def.fdwoptions, col_def.n_fdwoptions).empty()) {
    return Unsupported("FDW column options");
  }

  const std::string_view colname = PbStr(col_def.colname);
  if (colname.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnDef missing colname");
  }

  ast::ColumnSpec spec;
  spec.name = std::string(colname);

  if (col_def.type_name == nullptr) {
    if (!allow_missing_type) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: ColumnDef missing typeName");
    }
    // `CREATE TABLE child PARTITION OF parent (col WITH OPTIONS ...)` omits
    // the type because it is inherited from the partitioned parent table.
    spec.type = LogicalType{TypeId::INVALID};
    spec.nullable = !col_def.is_not_null;
  } else {
    auto serial_res = TryParseSerialPseudoType(*col_def.type_name);
    if (!serial_res.ok()) {
      return serial_res.status();
    }
    if (serial_res.value().has_value()) {
      spec.type = *serial_res.value();
      spec.type_ref = ast::TypeRef::FromResolved(*serial_res.value());
      spec.is_serial = true;
      spec.nullable = false;
    } else {
      auto col_tref = ParseTypeRef(*col_def.type_name);
      if (!col_tref.ok()) {
        return col_tref.status();
      }
      spec.type_ref = std::move(col_tref.value());
      spec.type = spec.type_ref.resolved.value_or(LogicalType{TypeId::INVALID});
      spec.nullable = !col_def.is_not_null;
    }
  }

  bool saw_null = false;
  bool saw_not_null = (col_def.is_not_null != 0) || spec.is_serial;

  for (const PgQuery__Node* c_node :
       PbNodes(col_def.constraints, col_def.n_constraints)) {
    if (c_node == nullptr ||
        c_node->node_case != PG_QUERY__NODE__NODE_CONSTRAINT ||
        c_node->constraint == nullptr) {
      return Unsupported("unexpected column constraint node");
    }
    Status st = ApplyColumnConstraint(*c_node->constraint, &spec, &saw_null,
                                      &saw_not_null);
    if (!st.ok())
      return st;
  }

  return spec;
}

// Parses a PostgreSQL `DefElem` list for table storage options (`CREATE TABLE
// ... WITH (...)`, `ALTER TABLE ... SET (...)`, and `ALTER TABLE ... RESET
// (...)`), decoding every `DefElem.arg` node shape produced by `libpg-query`
// (`String`, `Integer`, `Float`, `Boolean`, `A_Const`, and `arg == nullptr`).
Result<ast::TableStorageOptions> ParseTableStorageOptions(
    std::span<PgQuery__Node* const> opt_nodes, bool is_reset) {
  ast::TableStorageOptions out;
  out.reserve(opt_nodes.size());

  auto parse_float_or_int = [](std::string_view raw,
                               ast::TableStorageOption* opt) {
    int64_t parsed = 0;
    const auto [ptr, ec] =
        std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
    if (ec == std::errc{} && ptr == raw.data() + raw.size()) {
      opt->value_kind = ast::TableStorageOption::ValueKind::INTEGER;
      opt->int_val = parsed;
    } else {
      opt->value_kind = ast::TableStorageOption::ValueKind::FLOAT;
      opt->str_val = std::string(raw);
    }
  };

  for (const PgQuery__Node* node : opt_nodes) {
    if (node == nullptr || node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        node->def_elem == nullptr) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "unexpected table storage option node");
    }

    const PgQuery__DefElem& de = *node->def_elem;
    const std::string_view raw_ns = PbStr(de.defnamespace);
    const std::string_view raw_name = PbStr(de.defname);
    if (raw_name.empty()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "table storage option name cannot be empty");
    }

    ast::TableStorageOption opt;
    if (!raw_ns.empty()) {
      opt.key = ToLowerAscii(raw_ns) + "." + ToLowerAscii(raw_name);
    } else {
      opt.key = ToLowerAscii(raw_name);
    }

    if (de.arg == nullptr) {
      opt.value_kind = ast::TableStorageOption::ValueKind::NONE;
      out.push_back(std::move(opt));
      continue;
    }

    if (is_reset) {
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "RESET must not include values for parameters (\"{}\")", opt.key);
    }

    const PgQuery__Node* arg = de.arg;
    switch (arg->node_case) {
      case PG_QUERY__NODE__NODE_STRING: {
        if (arg->string == nullptr) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid string value for parameter \"{}\"",
                                opt.key);
        }
        opt.value_kind = ast::TableStorageOption::ValueKind::STRING;
        opt.str_val = std::string(PbStr(arg->string->sval));
        break;
      }

      case PG_QUERY__NODE__NODE_INTEGER: {
        if (arg->integer == nullptr) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid integer value for parameter \"{}\"",
                                opt.key);
        }
        opt.value_kind = ast::TableStorageOption::ValueKind::INTEGER;
        opt.int_val = static_cast<int64_t>(arg->integer->ival);
        break;
      }

      case PG_QUERY__NODE__NODE_FLOAT: {
        if (arg->float_ == nullptr) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid numeric value for parameter \"{}\"",
                                opt.key);
        }
        parse_float_or_int(PbStr(arg->float_->fval), &opt);
        break;
      }

      case PG_QUERY__NODE__NODE_BOOLEAN: {
        if (arg->boolean == nullptr) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid boolean value for parameter \"{}\"",
                                opt.key);
        }
        opt.value_kind = ast::TableStorageOption::ValueKind::BOOLEAN;
        opt.bool_val = (arg->boolean->boolval != 0);
        break;
      }

      case PG_QUERY__NODE__NODE_A_CONST: {
        if (arg->a_const == nullptr || arg->a_const->isnull) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid value for parameter \"{}\"", opt.key);
        }
        const PgQuery__AConst& c = *arg->a_const;
        if (c.val_case == PG_QUERY__A__CONST__VAL_SVAL && c.sval != nullptr) {
          opt.value_kind = ast::TableStorageOption::ValueKind::STRING;
          opt.str_val = std::string(PbStr(c.sval->sval));
        } else if (c.val_case == PG_QUERY__A__CONST__VAL_IVAL &&
                   c.ival != nullptr) {
          opt.value_kind = ast::TableStorageOption::ValueKind::INTEGER;
          opt.int_val = static_cast<int64_t>(c.ival->ival);
        } else if (c.val_case == PG_QUERY__A__CONST__VAL_FVAL &&
                   c.fval != nullptr) {
          parse_float_or_int(PbStr(c.fval->fval), &opt);
        } else if (c.val_case == PG_QUERY__A__CONST__VAL_BOOLVAL &&
                   c.boolval != nullptr) {
          opt.value_kind = ast::TableStorageOption::ValueKind::BOOLEAN;
          opt.bool_val = (c.boolval->boolval != 0);
        } else {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid value for parameter \"{}\"", opt.key);
        }
        break;
      }

      case PG_QUERY__NODE__NODE_TYPE_NAME: {
        // PostgreSQL's `def_arg` grammar parses unquoted non-reserved words
        // (such as `off`, `zstd`, `lz4`, `none`) as a single-identifier
        // `TypeName` node (mirroring PostgreSQL's `defGetString` handling).
        if (arg->type_name == nullptr ||
            !PbNodes(arg->type_name->array_bounds,
                     arg->type_name->n_array_bounds)
                 .empty() ||
            !PbNodes(arg->type_name->typmods, arg->type_name->n_typmods)
                 .empty()) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid value for parameter \"{}\"", opt.key);
        }
        const auto names =
            PbNodes(arg->type_name->names, arg->type_name->n_names);
        if (names.size() != 1) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid value for parameter \"{}\"", opt.key);
        }
        auto ident_res = ExtractPgStringNode(names[0]);
        if (!ident_res.ok()) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid value for parameter \"{}\"", opt.key);
        }
        opt.value_kind = ast::TableStorageOption::ValueKind::STRING;
        opt.str_val = std::move(ident_res).value();
        break;
      }

      default:
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid value for parameter \"{}\"", opt.key);
    }

    out.push_back(std::move(opt));
  }

  return out;
}

}  // namespace

Result<std::unique_ptr<ast::Statement>> ParseCreateStmt(
    const PgQuery__CreateStmt& stmt) {
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateStmt missing relation");
  }

  const auto inh_rels = PbNodes(stmt.inh_relations, stmt.n_inh_relations);
  if (stmt.partbound != nullptr && stmt.partspec != nullptr) {
    return Unsupported("multi-level subpartitioning");
  }
  if (stmt.partbound == nullptr && !inh_rels.empty()) {
    return Unsupported("table inheritance (INHERITS)");
  }
  if (stmt.of_typename != nullptr) {
    return Unsupported("CREATE TABLE ... OF type");
  }
  if (!PbNodes(stmt.nnconstraints, stmt.n_nnconstraints).empty()) {
    return Unsupported("table-level NOT NULL constraints");
  }
  if (stmt.oncommit != PG_QUERY__ON_COMMIT_ACTION__ON_COMMIT_ACTION_UNDEFINED &&
      stmt.oncommit != PG_QUERY__ON_COMMIT_ACTION__ONCOMMIT_NOOP) {
    return Unsupported("ON COMMIT actions");
  }
  if (!PbStr(stmt.tablespacename).empty()) {
    return Unsupported("TABLESPACE clause");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) {
    return rel.status();
  }

  auto out = std::make_unique<ast::CreateTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);

  if (const std::string_view am = PbStr(stmt.access_method); !am.empty()) {
    out->access_method = ToLowerAscii(am);
  }

  if (stmt.partspec != nullptr) {
    auto ps_res = ParsePartitionSpec(*stmt.partspec);
    if (!ps_res.ok()) {
      return ps_res.status();
    }
    out->partition_spec = std::move(ps_res).value();
  }

  if (stmt.partbound != nullptr) {
    if (inh_rels.size() != 1 || inh_rels[0] == nullptr ||
        inh_rels[0]->node_case != PG_QUERY__NODE__NODE_RANGE_VAR ||
        inh_rels[0]->range_var == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: PARTITION OF missing single parent RangeVar");
    }
    auto parent_ref =
        ParseRangeVar(*inh_rels[0]->range_var, /*allow_alias=*/false);
    if (!parent_ref.ok()) {
      return parent_ref.status();
    }
    auto bound_res = ParsePartitionBoundSpec(*stmt.partbound);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    out->partition_of_parent = std::move(parent_ref).value();
    out->partition_bound = std::move(bound_res).value();
  }

  const auto opt_nodes = PbNodes(stmt.options, stmt.n_options);
  if (!opt_nodes.empty()) {
    auto opts_res = ParseTableStorageOptions(opt_nodes, /*is_reset=*/false);
    if (!opts_res.ok())
      return opts_res.status();
    out->storage_options = std::move(opts_res).value();
  }

  size_t inline_pk_count = 0;

  for (const PgQuery__Node* elt : PbNodes(stmt.table_elts, stmt.n_table_elts)) {
    if (elt == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: null table element in CreateStmt");
    }

    if (elt->node_case == PG_QUERY__NODE__NODE_COLUMN_DEF &&
        elt->column_def != nullptr) {
      auto spec_res = ParseColumnDef(
          *elt->column_def,
          /*allow_missing_type=*/out->partition_of_parent.has_value());
      if (!spec_res.ok()) {
        return spec_res.status();
      }
      if (spec_res.value().is_primary_key) {
        ++inline_pk_count;
      }
      out->columns.push_back(std::move(spec_res.value()));
    } else if (elt->node_case == PG_QUERY__NODE__NODE_CONSTRAINT &&
               elt->constraint != nullptr) {
      // PostgreSQL places table-level `PRIMARY KEY`, `UNIQUE`, and `CHECK`
      // constraints inside `table_elts` as `Constraint` nodes.
      Status st = ApplyTableConstraint(*elt->constraint, out.get());
      if (!st.ok())
        return st;
    } else {
      return Unsupported(
          fmt::format("table element '{}'", PbNodeTypeName(elt)));
    }
  }

  for (const PgQuery__Node* c_node :
       PbNodes(stmt.constraints, stmt.n_constraints)) {
    if (c_node == nullptr ||
        c_node->node_case != PG_QUERY__NODE__NODE_CONSTRAINT ||
        c_node->constraint == nullptr) {
      return Unsupported("unexpected table constraint node");
    }
    Status st = ApplyTableConstraint(*c_node->constraint, out.get());
    if (!st.ok())
      return st;
  }

  if (inline_pk_count > 1 ||
      (inline_pk_count > 0 && !out->table_pk_cols.empty())) {
    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "multiple primary keys for table \"{}\" are not "
                          "allowed",
                          out->table_name);
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseCompositeTypeStmt(
    const PgQuery__CompositeTypeStmt& stmt) {
  if (stmt.typevar == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CompositeTypeStmt missing typevar");
  }
  const PgQuery__RangeVar& rv = *stmt.typevar;
  if (!PbStr(rv.catalogname).empty()) {
    return Unsupported("cross-database type reference");
  }
  const std::string_view rel_name = PbStr(rv.relname);
  if (rel_name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CompositeTypeStmt missing type name");
  }

  auto out = std::make_unique<ast::CreateTypeStmt>();
  out->schema_name = std::string(PbStr(rv.schemaname));
  out->type_name = std::string(rel_name);

  const auto cols = PbNodes(stmt.coldeflist, stmt.n_coldeflist);
  out->fields.reserve(cols.size());
  for (const PgQuery__Node* c_node : cols) {
    if (c_node == nullptr ||
        c_node->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
        c_node->column_def == nullptr) {
      return Unsupported("unexpected attribute node in CREATE TYPE");
    }
    const PgQuery__ColumnDef& cdef = *c_node->column_def;
    if (cdef.coll_clause != nullptr) {
      return Unsupported("COLLATE on composite type attribute");
    }
    if (!PbNodes(cdef.constraints, cdef.n_constraints).empty()) {
      return Unsupported("constraints on composite type attribute");
    }
    const std::string_view fname = PbStr(cdef.colname);
    if (fname.empty() || cdef.type_name == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CREATE TYPE attribute missing name/type");
    }
    auto tref = ParseTypeRef(*cdef.type_name);
    if (!tref.ok())
      return tref.status();
    out->fields.push_back(
        ast::TypeFieldSpec{std::string(fname), std::move(tref.value())});
  }
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseDropStmt(
    const PgQuery__DropStmt& stmt) {
  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_MATVIEW) {
    return ParseDropMaterializedViewStmt(stmt);
  }
  if (stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_INDEX &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_SEQUENCE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_VIEW &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TYPE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_STATISTIC_EXT) {
    return Unsupported(fmt::format(
        "DROP {}",
        PbEnumName(pg_query__object_type__descriptor, stmt.remove_type)));
  }

  const bool is_cascade =
      (stmt.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);
  if (stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_BEHAVIOR_UNDEFINED &&
      stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_RESTRICT &&
      stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE) {
    return Unsupported("DROP behavior");
  }
  if (is_cascade &&
      stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_SEQUENCE) {
    return Unsupported("DROP SEQUENCE ... CASCADE");
  }
  if (stmt.concurrent) {
    return Unsupported("DROP CONCURRENTLY");
  }

  const auto objects = PbNodes(stmt.objects, stmt.n_objects);
  if (objects.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DropStmt missing objects");
  }
  if (objects.size() != 1 &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_VIEW &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TYPE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_STATISTIC_EXT) {
    return Unsupported("dropping multiple objects in one DROP statement");
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_TYPE) {
    auto out = std::make_unique<ast::DropTypeStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr ||
          target->node_case != PG_QUERY__NODE__NODE_TYPE_NAME ||
          target->type_name == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: expected TypeName in DROP TYPE");
      }
      const PgQuery__TypeName& tn = *target->type_name;
      if (!PbNodes(tn.array_bounds, tn.n_array_bounds).empty() ||
          !PbNodes(tn.typmods, tn.n_typmods).empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "cannot drop array or modified type directly");
      }
      const auto items = PbNodes(tn.names, tn.n_names);
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP TYPE");
      if (!qname.ok())
        return qname.status();
      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA) {
    auto out = std::make_unique<ast::DropSchemaStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->schema_names.reserve(objects.size());

    // For `OBJECT_SCHEMA`, `libpg-query` stores each schema name directly as a
    // `NODE_STRING` inside `DropStmt.objects` (not wrapped in a `NODE_LIST`).
    for (const PgQuery__Node* target : objects) {
      auto sname = ExtractPgStringNode(target);
      if (!sname.ok())
        return sname.status();
      if (sname.value().empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "schema name cannot be empty");
      }
      out->schema_names.push_back(std::move(sname.value()));
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_STATISTIC_EXT) {
    auto out = std::make_unique<ast::DropStatisticsStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
          target->list == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: expected List in DROP STATISTICS objects");
      }
      const auto items = PbNodes(target->list->items, target->list->n_items);
      if (items.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: empty object name list in DROP STATISTICS");
      }
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP STATISTICS");
      if (!qname.ok()) {
        return qname.status();
      }
      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_VIEW) {
    auto out = std::make_unique<ast::DropViewStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
          target->list == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: expected List in DropStmt.objects");
      }
      const auto items = PbNodes(target->list->items, target->list->n_items);
      if (items.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: empty object name list in DropStmt");
      }
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP");
      if (!qname.ok())
        return qname.status();

      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    auto out = std::make_unique<ast::DropTableStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
          target->list == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: expected List in DropStmt.objects");
      }
      const auto items = PbNodes(target->list->items, target->list->n_items);
      if (items.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: empty object name list in DropStmt");
      }
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP");
      if (!qname.ok())
        return qname.status();

      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }

    // Mirror the first target into legacy single-table fields for callers.
    out->schema_name = out->targets[0].schema_name;
    out->table_name = out->targets[0].table_name;
    return out;
  }

  // Single-object `DROP INDEX` / `DROP SEQUENCE`.
  const PgQuery__Node* target = objects[0];
  if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
      target->list == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected List in DropStmt.objects");
  }

  const auto items = PbNodes(target->list->items, target->list->n_items);
  if (items.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: empty object name list in DropStmt");
  }

  auto qname = ExtractPgQualifiedName(
      items, "cross-database catalog qualification in DROP");
  if (!qname.ok())
    return qname.status();

  std::string schema_name = std::move(qname.value().schema);
  std::string obj_name = std::move(qname.value().name);

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_INDEX) {
    auto out = std::make_unique<ast::DropIndexStmt>();
    out->schema_name = std::move(schema_name);
    out->index_name = std::move(obj_name);
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    return out;
  }

  auto out = std::make_unique<ast::DropSequenceStmt>();
  out->schema_name = std::move(schema_name);
  out->seq_name = std::move(obj_name);
  out->if_exists = (stmt.missing_ok != 0);
  return out;
}

// Parses `ALTER TABLE [IF EXISTS] [schema.]table <cmd> [, <cmd> ...]`.
Result<std::unique_ptr<ast::Statement>> ParseAlterTableStmt(
    const PgQuery__AlterTableStmt& stmt) {
  if (stmt.objtype == PG_QUERY__OBJECT_TYPE__OBJECT_MATVIEW) {
    return ParseAlterMaterializedViewStmt(stmt);
  }
  if (stmt.objtype != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    return Unsupported(fmt::format(
        "ALTER {}",
        PbEnumName(pg_query__object_type__descriptor, stmt.objtype)));
  }
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AlterTableStmt missing relation");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  auto out = std::make_unique<ast::AlterTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  const auto cmds = PbNodes(stmt.cmds, stmt.n_cmds);
  if (cmds.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "ALTER TABLE requires at least one action");
  }
  out->actions.reserve(cmds.size());

  for (const PgQuery__Node* cmd_node : cmds) {
    if (cmd_node == nullptr ||
        cmd_node->node_case != PG_QUERY__NODE__NODE_ALTER_TABLE_CMD ||
        cmd_node->alter_table_cmd == nullptr) {
      return Unsupported("unexpected node in AlterTableStmt.cmds");
    }
    const PgQuery__AlterTableCmd& cmd = *cmd_node->alter_table_cmd;
    ast::AlterTableAction action;
    action.if_exists = (cmd.missing_ok != 0);
    action.if_not_exists = (cmd.missing_ok != 0);
    action.cascade = (cmd.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);

    switch (cmd.subtype) {
      case PG_QUERY__ALTER_TABLE_TYPE__AT_AddColumn: {
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
            cmd.def->column_def == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_AddColumn missing ColumnDef");
        }
        auto col_res = ParseColumnDef(*cmd.def->column_def);
        if (!col_res.ok())
          return col_res.status();
        action.kind = ast::AlterTableActionKind::ADD_COLUMN;
        action.column_spec = std::move(col_res.value());
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropColumn: {
        action.kind = ast::AlterTableActionKind::DROP_COLUMN;
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_DropColumn missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_ColumnDefault: {
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_ColumnDefault missing column name");
        }
        if (cmd.def == nullptr) {
          action.kind = ast::AlterTableActionKind::DROP_DEFAULT;
        } else {
          auto expr = ParseExpr(cmd.def);
          if (!expr.ok())
            return expr.status();
          action.kind = ast::AlterTableActionKind::SET_DEFAULT;
          action.default_expr_sql = ast::FormatExpr(*expr.value());
          action.default_expr = std::move(expr.value());
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropExpression: {
        action.kind = ast::AlterTableActionKind::DROP_EXPRESSION;
        action.col_name = std::string(PbStr(cmd.name));
        action.if_exists = (cmd.missing_ok != 0);
        if (action.col_name.empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Parser: AT_DropExpression missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_SetNotNull: {
        action.kind = ast::AlterTableActionKind::SET_NOT_NULL;
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_SetNotNull missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropNotNull: {
        action.kind = ast::AlterTableActionKind::DROP_NOT_NULL;
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_DropNotNull missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_AlterColumnType: {
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
            cmd.def->column_def == nullptr ||
            cmd.def->column_def->type_name == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_AlterColumnType missing type_name");
        }
        const PgQuery__ColumnDef& cdef = *cmd.def->column_def;
        if (cdef.coll_clause != nullptr) {
          return Unsupported("COLLATE in ALTER COLUMN TYPE");
        }
        auto new_tref = ParseTypeRef(*cdef.type_name);
        if (!new_tref.ok())
          return new_tref.status();

        action.kind = ast::AlterTableActionKind::ALTER_COLUMN_TYPE;
        action.col_name = std::string(PbStr(cmd.name));
        action.new_type_ref = std::move(new_tref.value());
        action.new_type =
            action.new_type_ref.resolved.value_or(LogicalType{TypeId::INVALID});
        if (cdef.raw_default != nullptr) {
          auto using_res = ParseExpr(cdef.raw_default);
          if (!using_res.ok())
            return using_res.status();
          action.using_expr = std::move(using_res.value());
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_AddConstraint: {
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_CONSTRAINT ||
            cmd.def->constraint == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_AddConstraint missing Constraint");
        }
        const PgQuery__Constraint& con = *cmd.def->constraint;
        if (con.deferrable || con.initdeferred) {
          return Unsupported("DEFERRABLE constraint in ALTER TABLE");
        }
        if (con.skip_validation) {
          return Unsupported("NOT VALID constraint in ALTER TABLE");
        }

        switch (con.contype) {
          case PG_QUERY__CONSTR_TYPE__CONSTR_PRIMARY: {
            if (!PbNodes(con.including, con.n_including).empty() ||
                con.where_clause != nullptr) {
              return Unsupported("PRIMARY KEY INCLUDE/WHERE in ALTER TABLE");
            }
            const auto keys = PbNodes(con.keys, con.n_keys);
            if (keys.empty()) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "Parser: ADD PRIMARY KEY missing keys");
            }
            action.kind = ast::AlterTableActionKind::ADD_PRIMARY_KEY;
            action.constraint_name = std::string(PbStr(con.conname));
            action.pk_columns.reserve(keys.size());
            for (const PgQuery__Node* k : keys) {
              auto cn = ExtractPgStringNode(k);
              if (!cn.ok())
                return cn.status();
              action.pk_columns.push_back(std::move(cn.value()));
            }
            break;
          }

          case PG_QUERY__CONSTR_TYPE__CONSTR_UNIQUE: {
            if (con.nulls_not_distinct) {
              return Unsupported("UNIQUE NULLS NOT DISTINCT in ALTER TABLE");
            }
            if (!PbNodes(con.including, con.n_including).empty() ||
                con.where_clause != nullptr || !PbStr(con.indexspace).empty()) {
              return Unsupported(
                  "UNIQUE INCLUDE/WHERE/TABLESPACE in ALTER TABLE");
            }
            const auto keys = PbNodes(con.keys, con.n_keys);
            if (keys.empty()) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "Parser: ADD UNIQUE missing keys");
            }
            action.kind = ast::AlterTableActionKind::ADD_UNIQUE;
            action.unique_spec.name = std::string(PbStr(con.conname));
            action.unique_spec.columns.reserve(keys.size());
            for (const PgQuery__Node* k : keys) {
              auto cn = ExtractPgStringNode(k);
              if (!cn.ok())
                return cn.status();
              action.unique_spec.columns.push_back(std::move(cn.value()));
            }
            break;
          }

          case PG_QUERY__CONSTR_TYPE__CONSTR_CHECK: {
            if (con.is_no_inherit) {
              return Unsupported("NO INHERIT CHECK constraint in ALTER TABLE");
            }
            if (con.raw_expr == nullptr) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "Parser: ADD CHECK missing raw_expr");
            }
            auto expr = ParseExpr(con.raw_expr);
            if (!expr.ok())
              return expr.status();
            action.kind = ast::AlterTableActionKind::ADD_CHECK;
            action.check_spec.name = std::string(PbStr(con.conname));
            action.check_spec.expr_sql = ast::FormatExpr(*expr.value());
            action.check_spec.expr = std::move(expr.value());
            break;
          }

          case PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN: {
            auto fk_res =
                ParseForeignKeyConstraint(con, /*inline_col_name=*/"");
            if (!fk_res.ok())
              return fk_res.status();
            action.kind = ast::AlterTableActionKind::ADD_FOREIGN_KEY;
            action.fk_spec = std::move(fk_res.value());
            break;
          }

          default:
            return Unsupported(fmt::format(
                "ALTER TABLE ADD constraint '{}'",
                PbEnumName(pg_query__constr_type__descriptor, con.contype)));
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropConstraint: {
        action.kind = ast::AlterTableActionKind::DROP_CONSTRAINT;
        action.constraint_name = std::string(PbStr(cmd.name));
        if (action.constraint_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_DropConstraint missing name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_SetRelOptions:
      case PG_QUERY__ALTER_TABLE_TYPE__AT_ResetRelOptions: {
        const bool is_reset =
            (cmd.subtype == PG_QUERY__ALTER_TABLE_TYPE__AT_ResetRelOptions);
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_LIST ||
            cmd.def->list == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_SetRelOptions/AT_ResetRelOptions "
                               "missing option list");
        }
        const auto items =
            PbNodes(cmd.def->list->items, cmd.def->list->n_items);
        if (items.empty()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "ALTER TABLE SET/RESET requires at least one storage parameter");
        }
        auto opts_res = ParseTableStorageOptions(items, is_reset);
        if (!opts_res.ok())
          return opts_res.status();

        action.kind = is_reset ? ast::AlterTableActionKind::RESET_RELOPTIONS
                               : ast::AlterTableActionKind::SET_RELOPTIONS;
        action.storage_options = std::move(opts_res).value();
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_AttachPartition: {
        if (Status st = ParseAttachDetachPartitionAction(
                cmd, /*is_attach=*/true, &action);
            !st.ok()) {
          return st;
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DetachPartition: {
        if (Status st = ParseAttachDetachPartitionAction(
                cmd, /*is_attach=*/false, &action);
            !st.ok()) {
          return st;
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DetachPartitionFinalize:
        return Unsupported("ALTER TABLE ... DETACH PARTITION ... FINALIZE");

      default:
        return Unsupported(fmt::format(
            "ALTER TABLE action '{}'",
            PbEnumName(pg_query__alter_table_type__descriptor, cmd.subtype)));
    }

    out->actions.push_back(std::move(action));
  }

  return out;
}

// Canonically deparses a `PgQuery__Node` (e.g. `ViewStmt.query` or
// `CreateTableAsStmt.query`) back into valid PostgreSQL SQL via `libpg_query`'s
// built-in protobuf deparser so persisted view definitions never depend on
// fragile raw SQL string slicing.
Result<std::string> DeparseQueryNode(PgQuery__Node* query_node) {
  if (query_node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null query node for deparse");
  }

  PgQuery__RawStmt raw = PG_QUERY__RAW_STMT__INIT;
  raw.stmt = query_node;

  PgQuery__RawStmt* stmts[1] = {&raw};
  PgQuery__ParseResult pr = PG_QUERY__PARSE_RESULT__INIT;
  pr.version = PG_VERSION_NUM;
  pr.n_stmts = 1;
  pr.stmts = stmts;

  const size_t packed_size = pg_query__parse_result__get_packed_size(&pr);
  std::vector<uint8_t> buf(packed_size);
  pg_query__parse_result__pack(&pr, buf.data());

  PgQueryProtobuf pb{};
  pb.len = buf.size();
  pb.data = reinterpret_cast<char*>(buf.data());

  struct DeparseGuard {
    PgQueryDeparseResult res;
    ~DeparseGuard() { pg_query_free_deparse_result(res); }
  } guard{pg_query_deparse_protobuf(pb)};

  if (guard.res.error != nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Parser: failed to deparse view query: ") +
            (guard.res.error->message != nullptr ? guard.res.error->message
                                                 : "unknown error"));
  }
  if (guard.res.query == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: deparsed view query is null");
  }
  return std::string(guard.res.query);
}

// Parses `CREATE SCHEMA [IF NOT EXISTS] schema_name`. Rejects `AUTHORIZATION`
// roles and inline schema element lists with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseCreateSchemaStmt(
    const PgQuery__CreateSchemaStmt& stmt) {
  if (stmt.authrole != nullptr) {
    return Unsupported("CREATE SCHEMA ... AUTHORIZATION");
  }
  if (!PbNodes(stmt.schema_elts, stmt.n_schema_elts).empty()) {
    return Unsupported("CREATE SCHEMA with inline schema elements");
  }

  const std::string_view schema_name = PbStr(stmt.schemaname);
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE SCHEMA requires a schema name");
  }

  auto out = std::make_unique<ast::CreateSchemaStmt>();
  out->schema_name = std::string(schema_name);
  out->if_not_exists = (stmt.if_not_exists != 0);
  return out;
}

// Parses `CREATE [OR REPLACE] VIEW [schema.]v [(col1, ...)] AS <SelectStmt>`.
// Rejects `TEMP`/`UNLOGGED` views, `WITH (...)` options, and `WITH CHECK OPTION`
// with `0A000`, and canonically deparses `stmt.query` into `query_sql`.
Result<std::unique_ptr<ast::Statement>> ParseViewStmt(
    const PgQuery__ViewStmt& stmt) {
  if (stmt.view == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ViewStmt missing view RangeVar");
  }
  const std::string_view persistence = PbStr(stmt.view->relpersistence);
  if (persistence == "t") {
    return Unsupported("TEMPORARY VIEW");
  }
  if (persistence == "u") {
    return Unsupported("UNLOGGED VIEW");
  }
  if (!PbNodes(stmt.options, stmt.n_options).empty()) {
    return Unsupported("VIEW WITH (...) storage options");
  }
  if (stmt.with_check_option !=
          PG_QUERY__VIEW_CHECK_OPTION__VIEW_CHECK_OPTION_UNDEFINED &&
      stmt.with_check_option != PG_QUERY__VIEW_CHECK_OPTION__NO_CHECK_OPTION) {
    return Unsupported("WITH CHECK OPTION on VIEW");
  }

  auto rel = ParseRangeVar(*stmt.view, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  if (stmt.query == nullptr ||
      stmt.query->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      stmt.query->select_stmt == nullptr) {
    return Unsupported("non-SELECT query in CREATE VIEW");
  }

  auto parsed_query = ParseSelectStmtNode(*stmt.query->select_stmt,
                                          /*allow_locking_clause=*/false);
  if (!parsed_query.ok())
    return parsed_query.status();

  auto deparsed_sql = DeparseQueryNode(stmt.query);
  if (!deparsed_sql.ok())
    return deparsed_sql.status();

  auto out = std::make_unique<ast::CreateViewStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->view_name = std::move(rel.value().table_name);
  out->or_replace = (stmt.replace != 0);
  out->query = std::move(parsed_query.value());
  out->query_sql = std::move(deparsed_sql.value());

  const auto alias_nodes = PbNodes(stmt.aliases, stmt.n_aliases);
  out->col_names.reserve(alias_nodes.size());
  for (const PgQuery__Node* a_node : alias_nodes) {
    auto col_name = ExtractPgStringNode(a_node);
    if (!col_name.ok())
      return col_name.status();
    out->col_names.push_back(std::move(col_name.value()));
  }

  return out;
}

// Parses `ALTER SCHEMA old RENAME TO new`, `ALTER VIEW [IF EXISTS] v RENAME TO
// new`, `ALTER TABLE [IF EXISTS] t RENAME TO t2`, and
// `ALTER TABLE [IF EXISTS] t RENAME [COLUMN] c1 TO c2`.
Result<std::unique_ptr<ast::Statement>> ParseRenameStmt(
    const PgQuery__RenameStmt& stmt) {
  const std::string_view new_name = PbStr(stmt.newname);
  if (new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "RENAME missing new name");
  }

  // Note: for `OBJECT_SCHEMA`, `libpg-query` leaves `stmt.relation == nullptr`
  // and stores the old schema name in `stmt.subname` — handle BEFORE the
  // `relation == nullptr` guard below.
  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA) {
    const std::string_view old_schema = PbStr(stmt.subname);
    if (old_schema.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "ALTER SCHEMA RENAME missing source schema name");
    }
    auto out = std::make_unique<ast::AlterSchemaStmt>();
    out->old_name = std::string(old_schema);
    out->new_name = std::string(new_name);
    return out;
  }

  if (stmt.relation == nullptr) {
    return Unsupported("RENAME statement without table relation");
  }

  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_MATVIEW) {
    return ParseRenameMaterializedViewStmt(stmt);
  }

  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_VIEW) {
    auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
    if (!rel.ok())
      return rel.status();
    auto out = std::make_unique<ast::AlterViewStmt>();
    out->schema_name = std::move(rel.value().schema_name);
    out->view_name = std::move(rel.value().table_name);
    out->if_exists = (stmt.missing_ok != 0);
    out->new_name = std::string(new_name);
    return out;
  }

  if (stmt.rename_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE &&
      (stmt.rename_type != PG_QUERY__OBJECT_TYPE__OBJECT_COLUMN ||
       stmt.relation_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE)) {
    return Unsupported(fmt::format(
        "RENAME {}",
        PbEnumName(pg_query__object_type__descriptor, stmt.rename_type)));
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  auto out = std::make_unique<ast::AlterTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  ast::AlterTableAction action;
  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    action.kind = ast::AlterTableActionKind::RENAME_TABLE;
    action.new_name = std::string(new_name);
  } else {
    const std::string_view old_col = PbStr(stmt.subname);
    if (old_col.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "RENAME COLUMN missing source column name");
    }
    action.kind = ast::AlterTableActionKind::RENAME_COLUMN;
    action.col_name = std::string(old_col);
    action.new_name = std::string(new_name);
  }
  out->actions.push_back(std::move(action));
  return out;
}

// Parses `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY]
// [RESTRICT|CASCADE]`.
Result<std::unique_ptr<ast::Statement>> ParseTruncateStmt(
    const PgQuery__TruncateStmt& stmt) {
  const auto rels = PbNodes(stmt.relations, stmt.n_relations);
  if (rels.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "TRUNCATE requires at least one table");
  }

  auto out = std::make_unique<ast::TruncateStmt>();
  out->restart_identity = (stmt.restart_seqs != 0);
  out->cascade = (stmt.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);
  out->targets.reserve(rels.size());

  for (const PgQuery__Node* r_node : rels) {
    if (r_node == nullptr ||
        r_node->node_case != PG_QUERY__NODE__NODE_RANGE_VAR ||
        r_node->range_var == nullptr) {
      return Unsupported("unexpected node in TruncateStmt.relations");
    }
    auto ref = ParseRangeVar(*r_node->range_var, /*allow_alias=*/false);
    if (!ref.ok())
      return ref.status();
    out->targets.push_back(std::move(ref.value()));
  }
  return out;
}

// Parses `CREATE TABLE [IF NOT EXISTS] t [(c1, ...)] AS <SelectStmt>
// [WITH [NO] DATA]`. Rejects `CREATE MATERIALIZED VIEW` and `SELECT ... INTO`.
Result<std::unique_ptr<ast::Statement>> ParseCreateTableAsStmt(
    const PgQuery__CreateTableAsStmt& stmt) {
  if (stmt.is_select_into) {
    return Unsupported("SELECT ... INTO");
  }
  if (stmt.objtype == PG_QUERY__OBJECT_TYPE__OBJECT_MATVIEW) {
    return ParseCreateMaterializedViewStmt(stmt);
  }
  if (stmt.objtype != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    return Unsupported(fmt::format(
        "CREATE {} AS",
        PbEnumName(pg_query__object_type__descriptor, stmt.objtype)));
  }
  if (stmt.into == nullptr || stmt.into->rel == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateTableAsStmt missing into clause");
  }
  const PgQuery__IntoClause& into = *stmt.into;
  if (!PbStr(into.access_method).empty()) {
    return Unsupported("USING access method in CREATE TABLE AS");
  }
  if (!PbNodes(into.options, into.n_options).empty()) {
    return Unsupported("WITH storage options in CREATE TABLE AS");
  }
  if (into.on_commit !=
          PG_QUERY__ON_COMMIT_ACTION__ON_COMMIT_ACTION_UNDEFINED &&
      into.on_commit != PG_QUERY__ON_COMMIT_ACTION__ONCOMMIT_NOOP) {
    return Unsupported("ON COMMIT actions in CREATE TABLE AS");
  }
  if (!PbStr(into.table_space_name).empty()) {
    return Unsupported("TABLESPACE in CREATE TABLE AS");
  }

  auto rel = ParseRangeVar(*into.rel, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  if (stmt.query == nullptr ||
      stmt.query->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      stmt.query->select_stmt == nullptr) {
    return Unsupported("non-SELECT query in CREATE TABLE AS");
  }
  auto bound_query = ParseSelectStmtNode(*stmt.query->select_stmt,
                                         /*allow_locking_clause=*/false);
  if (!bound_query.ok())
    return bound_query.status();

  auto out = std::make_unique<ast::CreateTableAsStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);
  out->skip_data = (into.skip_data != 0);
  out->query = std::move(bound_query.value());

  const auto cnames = PbNodes(into.col_names, into.n_col_names);
  out->col_names.reserve(cnames.size());
  for (const PgQuery__Node* cn : cnames) {
    auto s = ExtractPgStringNode(cn);
    if (!s.ok())
      return s.status();
    out->col_names.push_back(std::move(s.value()));
  }

  return out;
}

// Parses `IndexStmt` (`CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table
// (...)`):
//   - Requires explicit non-empty `idxname` (`0A000` for unnamed indexes).
//   - Allows omitted or `"btree"` `access_method`; rejects `"hash"`/`"gin"`/etc.
//   - Rejects partial `where_clause`, `CONCURRENTLY`, `INCLUDE` columns, `WITH`
//     options, `TABLESPACE`, `NULLS NOT DISTINCT`, and exclusion options.
//   - Rejects expression `IndexElem.expr`, explicit `nulls_ordering`,
//     collation, and custom opclasses (`0A000`).
Result<std::unique_ptr<ast::Statement>> ParseIndexStmt(
    const PgQuery__IndexStmt& stmt) {
  const std::string_view idxname = PbStr(stmt.idxname);
  if (idxname.empty()) {
    return Unsupported("unnamed index (explicit index name required)");
  }

  const std::string access_method = ToLowerAscii(PbStr(stmt.access_method));
  if (!access_method.empty() && access_method != "btree" &&
      access_method != "hnsw" && access_method != "bm25" &&
      access_method != "trigram" && access_method != "graph" &&
      access_method != "gin" && access_method != "gist" &&
      access_method != "rtree") {
    return Unsupported(fmt::format("index access method '{}'", access_method));
  }
  const bool is_hnsw = (access_method == "hnsw");
  const bool is_bm25 = (access_method == "bm25");
  const bool is_trigram = (access_method == "trigram");
  const bool is_graph = (access_method == "graph");
  const bool is_gin = (access_method == "gin");
  const bool is_gist =
      (access_method == "gist" || access_method == "rtree");

  if (!PbStr(stmt.table_space).empty()) {
    return Unsupported("TABLESPACE in CREATE INDEX");
  }
  if (!PbNodes(stmt.index_including_params, stmt.n_index_including_params)
           .empty()) {
    return Unsupported("INCLUDE columns in CREATE INDEX");
  }

  const auto with_nodes = PbNodes(stmt.options, stmt.n_options);
  if (!with_nodes.empty() && !is_hnsw && !is_bm25 && !is_trigram &&
      !is_graph && !is_gist) {
    return Unsupported("WITH storage options in CREATE INDEX");
  }

  std::unique_ptr<ast::Expr> parsed_where;
  if (stmt.where_clause != nullptr) {
    auto w = ParseExpr(stmt.where_clause);
    if (!w.ok()) {
      return w.status();
    }
    parsed_where = std::move(w).value();
  }
  if (!PbNodes(stmt.exclude_op_names, stmt.n_exclude_op_names).empty()) {
    return Unsupported("exclusion index operators");
  }
  if (stmt.nulls_not_distinct) {
    return Unsupported("NULLS NOT DISTINCT in CREATE INDEX");
  }
  if (stmt.concurrent) {
    return Unsupported("CREATE INDEX CONCURRENTLY");
  }
  if (stmt.deferrable || stmt.initdeferred) {
    return Unsupported("DEFERRABLE index");
  }
  if (stmt.iswithoutoverlaps) {
    return Unsupported("WITHOUT OVERLAPS in CREATE INDEX");
  }

  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: IndexStmt missing relation");
  }
  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok())
    return rel.status();

  const auto params = PbNodes(stmt.index_params, stmt.n_index_params);
  if (params.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE INDEX must specify at least one column");
  }

  auto out = std::make_unique<ast::CreateIndexStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->index_name = std::string(idxname);
  out->access_method =
      access_method.empty() ? std::string("btree") : access_method;
  out->is_unique = (stmt.unique != 0);
  out->if_not_exists = (stmt.if_not_exists != 0);
  out->where_clause = std::move(parsed_where);
  out->columns.reserve(params.size());

  for (const PgQuery__Node* opt_node : with_nodes) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected WITH option node in CREATE INDEX");
    }
    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string key = ToLowerAscii(PbStr(de.defname));
    std::string val;
    if (de.arg != nullptr) {
      if (de.arg->node_case == PG_QUERY__NODE__NODE_INTEGER &&
          de.arg->integer != nullptr) {
        val = std::to_string(de.arg->integer->ival);
      } else if (de.arg->node_case == PG_QUERY__NODE__NODE_STRING &&
                 de.arg->string != nullptr) {
        val = PbStr(de.arg->string->sval);
      } else if (de.arg->node_case == PG_QUERY__NODE__NODE_TYPE_NAME &&
                 de.arg->type_name != nullptr) {
        // PostgreSQL `reloptions` parses unquoted identifiers (e.g.
        // `WITH (quantization = sq8)`) as a single-element `TypeName`.
        const auto name_nodes =
            PbNodes(de.arg->type_name->names, de.arg->type_name->n_names);
        if (name_nodes.size() == 1 && name_nodes[0] != nullptr &&
            name_nodes[0]->node_case == PG_QUERY__NODE__NODE_STRING &&
            name_nodes[0]->string != nullptr) {
          val = PbStr(name_nodes[0]->string->sval);
        } else {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid value for index option \"{}\"", key);
        }
      } else if (de.arg->node_case == PG_QUERY__NODE__NODE_BOOLEAN &&
                 de.arg->boolean != nullptr) {
        val = de.arg->boolean->boolval ? "true" : "false";
      } else if (de.arg->node_case == PG_QUERY__NODE__NODE_FLOAT &&
                 de.arg->float_ != nullptr) {
        val = PbStr(de.arg->float_->fval);
      } else {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid value for index option \"{}\"", key);
      }
    }
    out->with_options.emplace_back(key, std::move(val));
  }

  for (const PgQuery__Node* param_node : params) {
    if (param_node == nullptr ||
        param_node->node_case != PG_QUERY__NODE__NODE_INDEX_ELEM ||
        param_node->index_elem == nullptr) {
      return Unsupported("unexpected node in IndexStmt.indexParams");
    }
    const PgQuery__IndexElem& elem = *param_node->index_elem;

    if (!PbNodes(elem.collation, elem.n_collation).empty()) {
      return Unsupported("COLLATE in CREATE INDEX");
    }
    if (!PbNodes(elem.opclassopts, elem.n_opclassopts).empty()) {
      return Unsupported("operator class options in CREATE INDEX");
    }

    const auto opclass_nodes = PbNodes(elem.opclass, elem.n_opclass);
    std::string opclass_name;
    if (!opclass_nodes.empty()) {
      if (!is_hnsw && !is_gin && !is_gist) {
        return Unsupported("custom operator class in CREATE INDEX");
      }
      if (opclass_nodes.size() > 2) {
        return Unsupported("invalid operator class in CREATE INDEX");
      }
      if (opclass_nodes.size() == 2) {
        const auto* sch_node = opclass_nodes[0];
        if (sch_node == nullptr ||
            sch_node->node_case != PG_QUERY__NODE__NODE_STRING ||
            sch_node->string == nullptr ||
            ToLowerAscii(PbStr(sch_node->string->sval)) != "pg_catalog") {
          return Unsupported("custom schema-qualified operator class");
        }
      }
      const auto* name_node = opclass_nodes.back();
      if (name_node == nullptr ||
          name_node->node_case != PG_QUERY__NODE__NODE_STRING ||
          name_node->string == nullptr) {
        return Unsupported("invalid operator class name in CREATE INDEX");
      }
      opclass_name = ToLowerAscii(PbStr(name_node->string->sval));
    }

    std::string col_name(PbStr(elem.name));
    std::unique_ptr<ast::Expr> key_expr;
    if (elem.expr != nullptr) {
      auto e = ParseExpr(elem.expr);
      if (!e.ok()) {
        return e.status();
      }
      key_expr = std::move(e).value();

      // Normalize bare unqualified column reference `(col)` to plain column
      // key so `(col)` and `col` produce identical plain B-Tree metadata.
      if (key_expr != nullptr && key_expr->kind == ast::ExprKind::COLUMN_REF) {
        const auto& cref = static_cast<const ast::ColumnRefExpr&>(*key_expr);
        if (cref.schema_name.empty() && cref.table_name.empty() &&
            !cref.column_name.empty()) {
          col_name = cref.column_name;
          key_expr.reset();
        }
      }
    }

    if (col_name.empty() && key_expr == nullptr) {
      return Unsupported("unnamed column in CREATE INDEX");
    }

    bool is_desc = false;
    switch (elem.ordering) {
      case PG_QUERY__SORT_BY_DIR__SORTBY_DESC:
        if (is_bm25) {
          return Unsupported("DESC ordering in BM25 index");
        }
        is_desc = true;
        break;
      case PG_QUERY__SORT_BY_DIR__SORT_BY_DIR_UNDEFINED:
      case PG_QUERY__SORT_BY_DIR__SORTBY_ASC:
      case PG_QUERY__SORT_BY_DIR__SORTBY_DEFAULT:
        is_desc = false;
        break;
      default:
        return Unsupported("custom USING sort operator in CREATE INDEX");
    }

    if (elem.nulls_ordering !=
            PG_QUERY__SORT_BY_NULLS__SORT_BY_NULLS_UNDEFINED &&
        elem.nulls_ordering != PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_DEFAULT) {
      return Unsupported("explicit NULLS FIRST/LAST ordering in CREATE INDEX");
    }

    ast::IndexColumnSpec spec;
    spec.col_name = std::move(col_name);
    spec.expr = std::move(key_expr);
    spec.is_desc = is_desc;
    spec.opclass = std::move(opclass_name);
    out->columns.push_back(std::move(spec));
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseCreateStatsStmt(
    const PgQuery__CreateStatsStmt& stmt) {
  auto out = std::make_unique<ast::CreateStatisticsStmt>();
  out->if_not_exists = (stmt.if_not_exists != 0);

  // Optional `[schema.]stat_name` (empty for anonymous `CREATE STATISTICS ON
  // col1, col2 FROM tbl`).
  const auto defnames = PbNodes(stmt.defnames, stmt.n_defnames);
  if (!defnames.empty()) {
    auto qname = ExtractPgQualifiedName(
        defnames, "cross-database catalog qualification in CREATE STATISTICS");
    if (!qname.ok()) {
      return qname.status();
    }
    out->schema_name = std::move(qname.value().schema);
    out->stat_name = std::move(qname.value().name);
  }

  // Optional statistics kind list `(ndistinct, dependencies, mcv)`.
  const auto stat_types = PbNodes(stmt.stat_types, stmt.n_stat_types);
  out->stat_types.reserve(stat_types.size());
  for (const PgQuery__Node* kind_node : stat_types) {
    auto kind_str = ExtractPgStringNode(kind_node);
    if (!kind_str.ok()) {
      return kind_str.status();
    }
    std::string lower = std::move(kind_str).value();
    for (char& ch : lower) {
      if (ch >= 'A' && ch <= 'Z') {
        ch = static_cast<char>(ch - 'A' + 'a');
      }
    }
    out->stat_types.push_back(std::move(lower));
  }

  // Target column list (`StatsElem`: simple column names only; expressions are
  // cleanly rejected with `0A000 FEATURE_NOT_SUPPORTED`).
  const auto exprs = PbNodes(stmt.exprs, stmt.n_exprs);
  out->column_names.reserve(exprs.size());
  for (const PgQuery__Node* elem_node : exprs) {
    if (elem_node == nullptr ||
        elem_node->node_case != PG_QUERY__NODE__NODE_STATS_ELEM ||
        elem_node->stats_elem == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: expected StatsElem in CREATE STATISTICS");
    }
    const PgQuery__StatsElem& se = *elem_node->stats_elem;
    if (se.expr != nullptr) {
      return Unsupported("extended statistics on expressions");
    }
    const std::string_view col_name = PbStr(se.name);
    if (col_name.empty()) {
      return Unsupported("extended statistics on expressions");
    }
    out->column_names.emplace_back(col_name);
  }

  // Single target relation (`FROM [schema.]table_name`).
  const auto rels = PbNodes(stmt.relations, stmt.n_relations);
  if (rels.size() != 1 || rels[0] == nullptr ||
      rels[0]->node_case != PG_QUERY__NODE__NODE_RANGE_VAR ||
      rels[0]->range_var == nullptr) {
    return Unsupported("CREATE STATISTICS on multiple or non-table relations");
  }
  auto rel_ref = ParseRangeVar(*rels[0]->range_var, /*allow_alias=*/false);
  if (!rel_ref.ok()) {
    return rel_ref.status();
  }
  out->table_schema = std::move(rel_ref.value().schema_name);
  out->table_name = std::move(rel_ref.value().table_name);

  return out;
}

}  // namespace rocksql::parser_detail
