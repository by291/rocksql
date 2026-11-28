// =============================================================================
// server/session_extended.cpp — PostgreSQL v3 Extended Query Protocol Handlers
// =============================================================================
//
// Implements `Session`'s stateful PostgreSQL v3 Extended Query operations
// (keeping Simple Query execution, transaction state machine transitions, DDL,
// `ANALYZE`, and `EXPLAIN` in `src/server/session.cpp`):
//   - `Parse`: parses SQL, rejects multi-command strings (`42601`), binds with
//     parameter type OID hints (`Binder::BindWithParams`) under shared
//     `schema_lock_` (without re-locking when inside `IN_TXN`), and records
//     prepared statement metadata.
//   - `Bind`: validates PG v3 parameter/result format codes (`0` text only;
//     `1` binary rejects cleanly with `0A000`), parses text parameters via
//     `Value::ParseFromText`, and snapshots SQL/metadata into a named or
//     unnamed `Portal`.
//   - `DescribeStatement` & `DescribePortal`: return parameter OIDs and
//     `RowDescription` column schemas (`StatementDescription`).
//   - `ExecutePortal`: lazily re-parses and re-binds on first execution under
//     current `schema_lock_` (preventing stale catalog pointers across concurrent
//     DDL) and slices materialized rows across `max_rows` cursor calls.
//   - `CloseStatement`, `ClosePortal`, `Sync`, and `OnProtocolError`.
// =============================================================================

#include "server/session.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "execution/exec_context.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"

namespace rocksql {
namespace {

Status ValidateWireFormatCodes(const std::vector<int16_t>& formats,
                               size_t expected_count,
                               std::string_view kind_name) {
  // PG v3 format code rules:
  //   - 0 entries: default text (0) for all items
  //   - 1 entry:   broadcast format code to all items
  //   - N entries: 1:1 per item
  if (formats.size() > 1 && formats.size() != expected_count) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "bind message has " + std::to_string(formats.size()) + " " +
            std::string(kind_name) + " format codes but expected " +
            std::to_string(expected_count));
  }

  for (int16_t fmt : formats) {
    if (fmt == 1) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "binary " + std::string(kind_name) + " format is not supported");
    }
    if (fmt != 0) {
      return Status::Error(
          SqlState::PROTOCOL_VIOLATION,
          "unsupported " + std::string(kind_name) +
              " format code: " + std::to_string(fmt));
    }
  }

  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Extended Query Lifecycle & Wire Protocol State Helpers
// -----------------------------------------------------------------------------

void Session::OnProtocolError() noexcept {
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  }
}

Status Session::Parse(const std::string& stmt_name, std::string_view sql,
                      const std::vector<uint32_t>& param_oids) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Parse called on uninitialized Database");
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    // Do not clobber a previously active unnamed statement when `25P02`
    // rejects a command in an already-aborted transaction block.
    if (stmt_name.empty() &&
        err.sql_state() != SqlState::IN_FAILED_SQL_TRANSACTION) {
      prepared_statements_.erase("");
    }
    return err;
  }

  const auto& stmts = parsed_res.value();
  if (stmts.size() > 1) {
    if (stmt_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      prepared_statements_.erase("");
    }
    return FailInTxn(Status::Error(
        SqlState::SYNTAX_ERROR,
        "cannot insert multiple commands into a prepared statement"));
  }

  if (txn_state_ == TxnState::FAILED_TXN && !stmts.empty() &&
      stmts[0] != nullptr && !IsTxnEndStatement(*stmts[0])) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  // Unnamed prepared statement is replaced even if subsequent binding fails,
  // deferred until after the `FAILED_TXN` guard so `25P02` cannot clobber it.
  if (stmt_name.empty()) {
    prepared_statements_.erase("");
  }

  // Named statements cannot be silently overwritten without Close ('C').
  if (!stmt_name.empty() && prepared_statements_.contains(stmt_name)) {
    return FailInTxn(Status::Error(
        SqlState::DUPLICATE_PREPARED_STATEMENT,
        "prepared statement \"" + stmt_name + "\" already exists"));
  }

  std::vector<LogicalType> param_hints;
  param_hints.reserve(param_oids.size());
  for (size_t i = 0; i < param_oids.size(); ++i) {
    const LogicalType t = LogicalType::FromPgOid(param_oids[i]);
    if (t.id == TypeId::INVALID) {
      return FailInTxn(Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported PostgreSQL parameter type OID " +
              std::to_string(param_oids[i]) + " for parameter $" +
              std::to_string(i + 1)));
    }
    param_hints.push_back(t);
  }

  PreparedStatement entry;
  entry.sql = std::string(sql);
  entry.param_oids = param_oids;

  if (stmts.empty()) {
    for (size_t i = 0; i < param_hints.size(); ++i) {
      if (param_hints[i].id == TypeId::SQL_NULL) {
        return FailInTxn(Status::Error(
            SqlState::INDETERMINATE_DATATYPE,
            "could not determine data type of parameter $" +
                std::to_string(i + 1)));
      }
    }
    entry.param_types = std::move(param_hints);
    entry.is_empty = true;
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  if (stmts[0] == nullptr) {
    return FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::Parse encountered null parsed statement"));
  }

  // Acquire shared `schema_lock_` only when IDLE; inside IN_TXN (or FAILED_TXN)
  // `txn_schema_lock_` is already held and std::shared_mutex is non-reentrant.
  Catalog* catalog = db_->catalog();
  std::shared_lock<std::shared_mutex> parse_schema_lock;
  if (!txn_schema_lock_.owns_lock()) {
    parse_schema_lock = catalog->AcquireSchemaSharedLock();
  }

  std::vector<LogicalType> resolved_params;
  auto bound_res = Binder::BindWithParams(*stmts[0], *catalog, param_hints,
                                          &resolved_params);
  if (!bound_res.ok()) {
    return FailInTxn(bound_res.status());
  }

  const BoundStatement& bound = *bound_res.value();
  entry.param_types = std::move(resolved_params);
  entry.is_txn_end = IsTxnEndStatement(*stmts[0]);

  if (bound.kind == BoundStmtKind::SELECT) {
    auto logical_res = Planner::CreateLogicalPlan(bound);
    if (!logical_res.ok()) {
      return FailInTxn(logical_res.status());
    }
    entry.columns = logical_res.value()->schema;
    entry.returns_rows = true;
  } else if (bound.kind == BoundStmtKind::EXPLAIN) {
    entry.columns = {ColumnSchema{"QUERY PLAN", LogicalType{TypeId::TEXT}}};
    entry.returns_rows = true;
  }

  prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
  return Status::Ok();
}

Status Session::Bind(
    const std::string& portal_name, const std::string& stmt_name,
    const std::vector<int16_t>& param_formats,
    const std::vector<std::optional<std::string>>& param_values,
    const std::vector<int16_t>& result_formats) {
  if (db_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Bind called on uninitialized Database");
  }

  const auto stmt_it = prepared_statements_.find(stmt_name);
  if (stmt_it == prepared_statements_.end()) {
    if (portal_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      portals_.erase("");
    }
    return FailInTxn(Status::Error(
        SqlState::INVALID_SQL_STATEMENT_NAME,
        "prepared statement \"" + stmt_name + "\" does not exist"));
  }
  const PreparedStatement& stmt = stmt_it->second;

  if (txn_state_ == TxnState::FAILED_TXN && !stmt.is_empty &&
      !stmt.is_txn_end) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  // Defer clearing any active unnamed portal until after the `FAILED_TXN`
  // guard so `25P02` errors cannot clobber it.
  if (portal_name.empty()) {
    portals_.erase("");
  }

  if (param_values.size() != stmt.param_types.size()) {
    return FailInTxn(Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "bind message supplies " + std::to_string(param_values.size()) +
            " parameters, but prepared statement \"" + stmt_name +
            "\" requires " + std::to_string(stmt.param_types.size())));
  }

  if (Status st = ValidateWireFormatCodes(param_formats, param_values.size(),
                                          "parameter");
      !st.ok()) {
    return FailInTxn(std::move(st));
  }

  if (Status st = ValidateWireFormatCodes(result_formats, stmt.columns.size(),
                                          "result");
      !st.ok()) {
    return FailInTxn(std::move(st));
  }

  std::vector<Value> bound_params;
  bound_params.reserve(param_values.size());
  for (size_t i = 0; i < param_values.size(); ++i) {
    if (!param_values[i].has_value()) {
      bound_params.push_back(Value::Null(stmt.param_types[i]));
      continue;
    }

    auto parsed_val =
        Value::ParseFromText(stmt.param_types[i], *param_values[i]);
    if (!parsed_val.ok()) {
      return FailInTxn(parsed_val.status());
    }
    bound_params.push_back(std::move(parsed_val).value());
  }

  // Snapshot SQL and type metadata onto the portal so closing `stmt_name`
  // after Bind cannot invalidate an already-bound portal.
  Portal portal;
  portal.stmt_name = stmt_name;
  portal.sql = stmt.sql;
  portal.param_types = stmt.param_types;
  portal.columns = stmt.columns;
  portal.bound_params = std::move(bound_params);
  portal.is_empty = stmt.is_empty;
  portal.returns_rows = stmt.returns_rows;
  portal.is_txn_end = stmt.is_txn_end;

  portals_.insert_or_assign(portal_name, std::move(portal));
  return Status::Ok();
}

Result<StatementDescription> Session::DescribeStatement(
    const std::string& stmt_name) {
  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return FailInTxn(Status::Error(
        SqlState::INVALID_SQL_STATEMENT_NAME,
        "prepared statement \"" + stmt_name + "\" does not exist"));
  }

  StatementDescription desc;
  desc.param_types = it->second.param_types;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<StatementDescription> Session::DescribePortal(
    const std::string& portal_name) {
  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    return FailInTxn(Status::Error(
        SqlState::INVALID_CURSOR_NAME,
        "cursor \"" + portal_name + "\" does not exist"));
  }

  StatementDescription desc;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<PortalExecuteResult> Session::ExecutePortal(
    const std::string& portal_name, uint32_t max_rows) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecutePortal called on uninitialized Database");
  }

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    return FailInTxn(Status::Error(
        SqlState::INVALID_CURSOR_NAME,
        "cursor \"" + portal_name + "\" does not exist"));
  }
  Portal& portal = it->second;

  if (portal.is_empty) {
    portal.executed = true;
    return PortalExecuteResult{.empty_query = true};
  }

  if (txn_state_ == TxnState::FAILED_TXN && !portal.is_txn_end) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  if (!portal.executed) {
    // Re-parse and re-bind from `portal.sql` under `schema_lock_` on first
    // execution so any concurrent DDL (e.g. `DROP TABLE`) between `Parse` and
    // `Execute` fails cleanly with `42P01` and never touches stale catalog
    // pointers. Copy metadata locally because `COMMIT`/`ROLLBACK` clears
    // `portals_`, destroying `portal`.
    const std::string sql = portal.sql;
    const std::vector<LogicalType> param_types = portal.param_types;
    const std::vector<Value> bound_params = portal.bound_params;
    const bool is_txn_end = portal.is_txn_end;

    auto parsed_res = Parser::Parse(sql);
    if (!parsed_res.ok()) {
      return FailInTxn(parsed_res.status());
    }
    const auto& stmts = parsed_res.value();
    if (stmts.empty()) {
      portal.executed = true;
      return PortalExecuteResult{.empty_query = true};
    }
    if (stmts.size() > 1 || stmts[0] == nullptr) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecutePortal encountered invalid prepared statement AST"));
    }

    ExecContext exec_ctx;
    exec_ctx.params = &bound_params;

    auto exec_res = ExecuteStatement(*stmts[0], &param_types, &exec_ctx);
    if (!exec_res.ok()) {
      return exec_res.status();
    }

    if (is_txn_end) {
      // `COMMIT` / `ROLLBACK` cleared `portals_`, including this entry.
      PortalExecuteResult out;
      out.command_tag = std::move(exec_res.value().command_tag);
      out.suspended = false;
      return out;
    }

    portal.materialized_result = std::move(exec_res).value();
    portal.executed = true;
    portal.row_cursor = 0;
  }

  const auto& all_rows = portal.materialized_result.rows;
  const size_t total = all_rows.size();
  const size_t start = std::min(portal.row_cursor, total);
  const size_t remaining = total - start;
  const size_t count =
      (max_rows == 0) ? remaining : std::min<size_t>(max_rows, remaining);
  const size_t end = start + count;

  PortalExecuteResult out;
  out.columns = portal.materialized_result.columns;
  out.rows.reserve(count);
  for (size_t i = start; i < end; ++i) {
    out.rows.push_back(all_rows[i]);
  }

  portal.row_cursor = end;
  out.suspended = (portal.row_cursor < total);
  if (!out.suspended) {
    out.command_tag = portal.materialized_result.command_tag;
  }

  return out;
}

Status Session::CloseStatement(const std::string& stmt_name) {
  prepared_statements_.erase(stmt_name);
  return Status::Ok();
}

Status Session::ClosePortal(const std::string& portal_name) {
  portals_.erase(portal_name);
  return Status::Ok();
}

void Session::Sync() {
  // Auto-commit transactions already complete per statement in `ExecutePortal`,
  // while explicit transactions, prepared statements, and suspended portals
  // persist across `Sync` per PG v3 semantics.
}

}  // namespace rocksql
