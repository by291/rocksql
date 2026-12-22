// =============================================================================
// parser/parse_ddl_matview.cpp — Continuous Aggregate Materialized View Parser
// =============================================================================
//
// Translates PostgreSQL `libpg-query` materialized-view DDL parse nodes into
// RockSQL's internal AST:
//   - `CREATE MATERIALIZED VIEW [IF NOT EXISTS] [schema.]mv [(cols...)]
//      [WITH (...)] AS <SelectStmt> [WITH [NO] DATA]`
//   - `REFRESH MATERIALIZED VIEW [CONCURRENTLY] [schema.]mv [WITH [NO] DATA]`
//   - `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv SET (...) / RESET (...)`
//   - `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv RENAME TO new_name`
//   - `DROP MATERIALIZED VIEW [IF EXISTS] [schema.]mv [, ...] [CASCADE|RESTRICT]`
//
// Semantic validation of reloption keys/values and defining-query restrictions
// lives strictly in `Binder` (`src/binder/bind_ddl.cpp`).
// =============================================================================

#include "parser/parser_internal.hpp"

#include <fmt/format.h>

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql::parser_detail {
namespace {

// Extracts a raw string value from a `PgQuery__DefElem` option node in
// `CREATE MATERIALIZED VIEW ... WITH (...)` or `ALTER MATERIALIZED VIEW SET`.
// Handles booleans (`on`/`off`/`true`/`false`), identifiers (`TypeName`),
// quoted strings, integers, floats, and bare flag options (`WITH (continuous)`
// -> `"true"`).
Result<std::pair<std::string, std::string>> ParseMatviewOptionElem(
    const PgQuery__Node* opt_node, bool is_reset) {
  if (opt_node == nullptr ||
      opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
      opt_node->def_elem == nullptr) {
    return Unsupported("unexpected option node in MATERIALIZED VIEW");
  }

  const PgQuery__DefElem& de = *opt_node->def_elem;
  const std::string key = ToLowerAscii(PbStr(de.defname));
  if (key.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "materialized view option name cannot be empty");
  }

  if (is_reset) {
    if (de.arg != nullptr) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "RESET option \"{}\" must not specify a value",
                            key);
    }
    return std::pair<std::string, std::string>{key, std::string{}};
  }

  if (de.arg == nullptr) {
    return std::pair<std::string, std::string>{key, std::string("true")};
  }

  switch (de.arg->node_case) {
    case PG_QUERY__NODE__NODE_STRING:
      if (de.arg->string != nullptr) {
        return std::pair<std::string, std::string>{
            key, std::string(PbStr(de.arg->string->sval))};
      }
      break;

    case PG_QUERY__NODE__NODE_INTEGER:
      if (de.arg->integer != nullptr) {
        return std::pair<std::string, std::string>{
            key, std::to_string(de.arg->integer->ival)};
      }
      break;

    case PG_QUERY__NODE__NODE_FLOAT:
      if (de.arg->float_ != nullptr) {
        return std::pair<std::string, std::string>{
            key, std::string(PbStr(de.arg->float_->fval))};
      }
      break;

    case PG_QUERY__NODE__NODE_BOOLEAN:
      if (de.arg->boolean != nullptr) {
        return std::pair<std::string, std::string>{
            key, de.arg->boolean->boolval ? "true" : "false"};
      }
      break;

    case PG_QUERY__NODE__NODE_TYPE_NAME:
      if (de.arg->type_name != nullptr) {
        // PostgreSQL parses bare identifiers in `WITH (continuous = on)` or
        // `WITH (realtime = off)` as single-element `TypeName` nodes.
        const auto names =
            PbNodes(de.arg->type_name->names, de.arg->type_name->n_names);
        if (names.size() == 1 && names[0] != nullptr &&
            names[0]->node_case == PG_QUERY__NODE__NODE_STRING &&
            names[0]->string != nullptr) {
          return std::pair<std::string, std::string>{
              key, std::string(PbStr(names[0]->string->sval))};
        }
      }
      break;

    default:
      break;
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "invalid value for materialized view option \"{}\"",
                        key);
}

}  // namespace

Result<std::unique_ptr<ast::Statement>> ParseCreateMaterializedViewStmt(
    const PgQuery__CreateTableAsStmt& stmt) {
  if (stmt.into == nullptr || stmt.into->rel == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: CREATE MATERIALIZED VIEW missing into clause");
  }

  const PgQuery__IntoClause& into = *stmt.into;
  if (!PbStr(into.access_method).empty()) {
    return Unsupported("USING access method in CREATE MATERIALIZED VIEW");
  }
  if (into.on_commit !=
          PG_QUERY__ON_COMMIT_ACTION__ON_COMMIT_ACTION_UNDEFINED &&
      into.on_commit != PG_QUERY__ON_COMMIT_ACTION__ONCOMMIT_NOOP) {
    return Unsupported("ON COMMIT actions in CREATE MATERIALIZED VIEW");
  }
  if (!PbStr(into.table_space_name).empty()) {
    return Unsupported("TABLESPACE in CREATE MATERIALIZED VIEW");
  }

  const std::string_view persistence = PbStr(into.rel->relpersistence);
  if (persistence == "t") {
    return Unsupported("TEMPORARY MATERIALIZED VIEW");
  }
  if (persistence == "u") {
    return Unsupported("UNLOGGED MATERIALIZED VIEW");
  }

  auto rel = ParseRangeVar(*into.rel, /*allow_alias=*/false);
  if (!rel.ok()) {
    return rel.status();
  }

  if (stmt.query == nullptr ||
      stmt.query->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      stmt.query->select_stmt == nullptr) {
    return Unsupported("non-SELECT query in CREATE MATERIALIZED VIEW");
  }

  auto parsed_query = ParseSelectStmtNode(*stmt.query->select_stmt,
                                          /*allow_locking_clause=*/false);
  if (!parsed_query.ok()) {
    return parsed_query.status();
  }

  auto deparsed_sql = DeparseQueryNode(stmt.query);
  if (!deparsed_sql.ok()) {
    return deparsed_sql.status();
  }

  auto out = std::make_unique<ast::CreateMaterializedViewStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->mv_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);
  out->skip_data = (into.skip_data != 0);
  out->query = std::move(parsed_query.value());
  out->query_sql = std::move(deparsed_sql.value());

  const auto cnames = PbNodes(into.col_names, into.n_col_names);
  out->col_names.reserve(cnames.size());
  for (const PgQuery__Node* cn : cnames) {
    auto s = ExtractPgStringNode(cn);
    if (!s.ok()) {
      return s.status();
    }
    out->col_names.push_back(std::move(s.value()));
  }

  const auto opts = PbNodes(into.options, into.n_options);
  out->with_options.reserve(opts.size());
  for (const PgQuery__Node* opt_node : opts) {
    auto parsed_opt = ParseMatviewOptionElem(opt_node, /*is_reset=*/false);
    if (!parsed_opt.ok()) {
      return parsed_opt.status();
    }
    out->with_options.push_back(std::move(parsed_opt.value()));
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseRefreshMatViewStmt(
    const PgQuery__RefreshMatViewStmt& stmt) {
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: REFRESH MATERIALIZED VIEW missing relation");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) {
    return rel.status();
  }

  auto out = std::make_unique<ast::RefreshMaterializedViewStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->mv_name = std::move(rel.value().table_name);
  out->concurrent = (stmt.concurrent != 0);
  out->skip_data = (stmt.skip_data != 0);
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseAlterMaterializedViewStmt(
    const PgQuery__AlterTableStmt& stmt) {
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ALTER MATERIALIZED VIEW missing relation");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) {
    return rel.status();
  }

  const auto cmds = PbNodes(stmt.cmds, stmt.n_cmds);
  if (cmds.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "ALTER MATERIALIZED VIEW requires at least one action");
  }

  auto out = std::make_unique<ast::AlterMaterializedViewStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->mv_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  for (const PgQuery__Node* cmd_node : cmds) {
    if (cmd_node == nullptr ||
        cmd_node->node_case != PG_QUERY__NODE__NODE_ALTER_TABLE_CMD ||
        cmd_node->alter_table_cmd == nullptr) {
      return Unsupported("unexpected node in ALTER MATERIALIZED VIEW");
    }

    const PgQuery__AlterTableCmd& cmd = *cmd_node->alter_table_cmd;
    if (cmd.subtype != PG_QUERY__ALTER_TABLE_TYPE__AT_SetRelOptions &&
        cmd.subtype != PG_QUERY__ALTER_TABLE_TYPE__AT_ResetRelOptions) {
      return Unsupported(fmt::format(
          "ALTER MATERIALIZED VIEW action '{}'",
          PbEnumName(pg_query__alter_table_type__descriptor, cmd.subtype)));
    }

    const bool is_reset =
        (cmd.subtype == PG_QUERY__ALTER_TABLE_TYPE__AT_ResetRelOptions);
    if (cmd.def == nullptr || cmd.def->node_case != PG_QUERY__NODE__NODE_LIST ||
        cmd.def->list == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: ALTER MATERIALIZED VIEW SET/RESET missing "
                           "option list");
    }

    const auto items = PbNodes(cmd.def->list->items, cmd.def->list->n_items);
    if (items.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "ALTER MATERIALIZED VIEW SET/RESET requires at "
                           "least one option");
    }

    for (const PgQuery__Node* item : items) {
      auto parsed_opt = ParseMatviewOptionElem(item, is_reset);
      if (!parsed_opt.ok()) {
        return parsed_opt.status();
      }
      if (is_reset) {
        out->reset_options.push_back(std::move(parsed_opt.value().first));
      } else {
        out->set_options.push_back(std::move(parsed_opt.value()));
      }
    }
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseRenameMaterializedViewStmt(
    const PgQuery__RenameStmt& stmt) {
  const std::string_view new_name = PbStr(stmt.newname);
  if (new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "ALTER MATERIALIZED VIEW RENAME missing new name");
  }
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RENAME MATERIALIZED VIEW missing relation");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) {
    return rel.status();
  }

  auto out = std::make_unique<ast::RenameMaterializedViewStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->mv_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);
  out->new_name = std::string(new_name);
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseDropMaterializedViewStmt(
    const PgQuery__DropStmt& stmt) {
  if (stmt.concurrent) {
    return Unsupported("DROP MATERIALIZED VIEW CONCURRENTLY");
  }
  if (stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_BEHAVIOR_UNDEFINED &&
      stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_RESTRICT &&
      stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE) {
    return Unsupported("DROP MATERIALIZED VIEW behavior");
  }

  const auto objects = PbNodes(stmt.objects, stmt.n_objects);
  if (objects.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DROP MATERIALIZED VIEW missing objects");
  }

  auto out = std::make_unique<ast::DropMaterializedViewStmt>();
  out->if_exists = (stmt.missing_ok != 0);
  out->cascade = (stmt.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);
  out->targets.reserve(objects.size());

  for (const PgQuery__Node* target : objects) {
    if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
        target->list == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: expected List in DROP MATERIALIZED VIEW objects");
    }
    const auto items = PbNodes(target->list->items, target->list->n_items);
    if (items.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: empty object name list in DROP MATERIALIZED VIEW");
    }
    auto qname = ExtractPgQualifiedName(
        items, "cross-database catalog qualification in DROP");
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

}  // namespace rocksql::parser_detail
