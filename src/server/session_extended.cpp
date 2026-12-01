// =============================================================================
// server/session_extended.cpp — PostgreSQL v3 Extended Query Protocol Handlers
// =============================================================================
//
// Implements `Session`'s stateful PostgreSQL v3 Extended Query operations
// (keeping Simple Query execution and txn state transitions in `session.cpp`,
// GUCs in `session_guc.cpp`, and MDL/DDL/`ANALYZE`/`EXPLAIN` in
// `session_ddl.cpp`):
//   - `Parse`: parses SQL, rejects multi-command strings (`42601`), installs
//     `ScopedCatalogTxnView` when `IN_TXN`, acquires transient `SHARE` MDL
//     (never `EXCLUSIVE` at prepare time, and never leaking locks across
//     `Parse` return), binds with parameter type OID hints
//     (`Binder::BindWithParams`), and records prepared statement metadata.
//   - `Bind`: validates PG v3 parameter/result format codes (`0` text only;
//     `1` binary rejects cleanly with `0A000`), parses text parameters via
//     `Value::ParseFromText`, and snapshots SQL/metadata into a named or
//     unnamed `Portal`.
//   - `DescribeStatement` & `DescribePortal`: return parameter OIDs and
//     `RowDescription` column schemas (`StatementDescription`).
//   - `ExecutePortal`: lazily re-parses and re-binds on first execution under
//     full statement Table-Level MDL (`ExecuteStatement`), preventing stale
//     catalog pointers across concurrent DDL, and slices materialized rows
//     across `max_rows` cursor calls.
//   - `CloseStatement`, `ClosePortal`, `Sync`, and `OnProtocolError`.
// =============================================================================

#include "server/session.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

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
    return Status::Errorf(
        SqlState::PROTOCOL_VIOLATION,
        "bind message has {} {} format codes but expected {}", formats.size(),
        kind_name, expected_count);
  }

  for (int16_t fmt : formats) {
    if (fmt == 1) {
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "binary {} format is not supported", kind_name);
    }
    if (fmt != 0) {
      return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                            "unsupported {} format code: {}", kind_name, fmt);
    }
  }

  return Status::Ok();
}

template <typename Fn>
struct ScopeExit {
  Fn fn;
  ~ScopeExit() { fn(); }
};

template <typename Fn>
ScopeExit(Fn) -> ScopeExit<Fn>;

}  // namespace

// -----------------------------------------------------------------------------
// Extended Query Lifecycle & Wire Protocol State Helpers
// -----------------------------------------------------------------------------

void Session::OnProtocolError() noexcept {
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
    OnNonQueryProtocolStepEnd();
  }
}

Status Session::Parse(const std::string& stmt_name, std::string_view sql,
                      const std::vector<uint32_t>& param_oids) {
  const auto started_at = std::chrono::steady_clock::now();
  const uint64_t txn_id = active_txn_ ? active_txn_->txn_id() : 0;

  auto fail = [&](Status st) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started_at)
                          .count();
    LogQueryError("extended_parse", sql, txn_id, st, ms);
    return st;
  };

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return fail(Status::Error(SqlState::INTERNAL_ERROR,
                              "Session::Parse called on uninitialized Database"));
  }

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return fail(std::move(alive_st));
  }

  // Arm statement timeout & `pg_stat_activity` state around `Parse` so
  // transient `SHARE` MDL acquisition wakes promptly on timeout/cancel/terminate.
  ScopedStatementActivity stmt_guard(this, sql);
  ScopedSearchPath search_path_guard(gucs_.effective.search_path);

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    // Do not clobber a previously active unnamed statement when `25P02`
    // rejects a command in an already-aborted transaction block.
    if (stmt_name.empty() &&
        err.sql_state() != SqlState::IN_FAILED_SQL_TRANSACTION) {
      prepared_statements_.erase("");
    }
    return fail(std::move(err));
  }

  auto& stmts = parsed_res.value();
  if (stmts.size() > 1) {
    if (stmt_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      prepared_statements_.erase("");
    }
    return fail(FailInTxn(Status::Error(
        SqlState::SYNTAX_ERROR,
        "cannot insert multiple commands into a prepared statement")));
  }

  if (txn_state_ == TxnState::FAILED_TXN && !stmts.empty() &&
      stmts[0] != nullptr && !IsTxnEndStatement(*stmts[0]) &&
      !IsRollbackToSavepointStatement(*stmts[0])) {
    return fail(Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block"));
  }

  // Unnamed prepared statement is replaced even if subsequent binding fails,
  // deferred until after the `FAILED_TXN` guard so `25P02` cannot clobber it.
  if (stmt_name.empty()) {
    prepared_statements_.erase("");
  }

  // Named statements cannot be silently overwritten without Close ('C').
  if (!stmt_name.empty() && prepared_statements_.contains(stmt_name)) {
    return fail(FailInTxn(Status::Errorf(
        SqlState::DUPLICATE_PREPARED_STATEMENT,
        "prepared statement \"{}\" already exists", stmt_name)));
  }

  std::vector<LogicalType> param_hints;
  param_hints.reserve(param_oids.size());
  for (size_t i = 0; i < param_oids.size(); ++i) {
    const LogicalType t = LogicalType::FromPgOid(param_oids[i]);
    if (t.id == TypeId::INVALID) {
      return fail(FailInTxn(Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported PostgreSQL parameter type OID {} for parameter ${}",
          param_oids[i], i + 1)));
    }
    param_hints.push_back(t);
  }

  PreparedStatement entry;
  entry.sql = std::string(sql);
  entry.param_oids = param_oids;

  if (stmts.empty()) {
    for (size_t i = 0; i < param_hints.size(); ++i) {
      if (param_hints[i].id == TypeId::SQL_NULL) {
        return fail(FailInTxn(Status::Errorf(
            SqlState::INDETERMINATE_DATATYPE,
            "could not determine data type of parameter ${}", i + 1)));
      }
    }
    entry.param_types = std::move(param_hints);
    entry.is_empty = true;
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  if (stmts[0] == nullptr) {
    return fail(FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::Parse encountered null parsed statement")));
  }

  // Snapshot the parsed immutable AST and allocate a fresh `PlanCacheState`
  // immediately BEFORE any early-return branch (`SET_GUC`, `SHOW_GUC`,
  // `ALTER_TABLE`, `CREATE_TABLE_AS`) so every non-empty `PreparedStatement`
  // carries a non-null `parsed_ast` and `ExecutePortal` never re-parses SQL.
  entry.parsed_ast =
      std::shared_ptr<const ast::Statement>(std::move(stmts[0]));
  entry.plan_cache = std::make_shared<PlanCacheState>();

  if (entry.parsed_ast->kind == ast::StmtKind::SET_GUC ||
      entry.parsed_ast->kind == ast::StmtKind::SHOW_GUC ||
      entry.parsed_ast->kind == ast::StmtKind::ALTER_TABLE ||
      entry.parsed_ast->kind == ast::StmtKind::CREATE_TABLE_AS) {
    for (size_t i = 0; i < param_hints.size(); ++i) {
      if (param_hints[i].id == TypeId::SQL_NULL) {
        return fail(FailInTxn(Status::Errorf(
            SqlState::INDETERMINATE_DATATYPE,
            "could not determine data type of parameter ${}", i + 1)));
      }
    }

    entry.param_types = std::move(param_hints);
    if (entry.parsed_ast->kind == ast::StmtKind::SHOW_GUC) {
      const auto& show_stmt =
          static_cast<const ast::ShowGucStmt&>(*entry.parsed_ast);
      entry.columns = {ColumnSchema{show_stmt.name, LogicalType{TypeId::TEXT}}};
      entry.returns_rows = true;
    }
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  // Expose `active_txn_`'s catalog overlay BEFORE extracting/acquiring MDL and
  // binding when preparing inside `IN_TXN`.
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  ScopedCatalogTxnView catalog_view(active_txn_ ? active_txn_->txn_id() : 0);

  // `Parse` only validates/binds metadata and `ExecutePortal` re-parses and
  // re-binds on first execution. Therefore `Parse` NEVER acquires `EXCLUSIVE`
  // DDL locks at prepare time (`force_share = true`), and acquires `SHARE` MDL
  // strictly transiently for the duration of `Parse`:
  //   - `IDLE`: under a temporary `owner_id` released on scope exit.
  //   - `IN_TXN`: under `active_txn_->txn_id()` wrapped in `CaptureUndoMark` /
  //     `RollbackToUndoMark` so pre-existing locks held by `active_txn_` stay
  //     intact while `Parse`-only locks release immediately upon `Parse` return
  //     (guaranteeing `DEFERRABLE` holds zero MDL before `EnsureSafeSnapshot`).
  ScopedLockOwnerGuard idle_parse_guard(
      txn_mgr->lock_manager(),
      active_txn_ ? 0 : txn_mgr->AllocateLockOwnerId());
  const uint64_t mdl_owner_id =
      active_txn_ ? active_txn_->txn_id() : idle_parse_guard.owner_id();
  std::optional<size_t> in_txn_parse_undo_mark;
  if (active_txn_ && txn_mgr->lock_manager() != nullptr) {
    in_txn_parse_undo_mark =
        txn_mgr->lock_manager()->CaptureUndoMark(mdl_owner_id);
  }
  ScopeExit release_in_txn_parse_mdl{[&]() {
    if (in_txn_parse_undo_mark.has_value() && active_txn_ &&
        txn_mgr->lock_manager() != nullptr) {
      txn_mgr->lock_manager()->RollbackToUndoMark(mdl_owner_id,
                                                  *in_txn_parse_undo_mark);
    }
  }};

  if (Status mdl_st = AcquireStatementMdl(mdl_owner_id, *entry.parsed_ast,
                                          /*force_share=*/true);
      !mdl_st.ok()) {
    if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    return fail(FailInTxn(std::move(mdl_st)));
  }

  std::vector<LogicalType> resolved_params;
  auto bound_res = Binder::BindWithParams(*entry.parsed_ast, *catalog,
                                          param_hints, &resolved_params);
  if (!bound_res.ok()) {
    return fail(FailInTxn(bound_res.status()));
  }

  const BoundStatement& bound = *bound_res.value();
  entry.param_types = std::move(resolved_params);
  entry.is_txn_end = IsTxnEndStatement(*entry.parsed_ast);
  entry.is_rollback_to_savepoint =
      IsRollbackToSavepointStatement(*entry.parsed_ast);

  const bool dml_has_returning =
      (bound.kind == BoundStmtKind::INSERT &&
       !static_cast<const BoundInsert&>(bound).returning_list.empty()) ||
      (bound.kind == BoundStmtKind::UPDATE &&
       !static_cast<const BoundUpdate&>(bound).returning_list.empty()) ||
      (bound.kind == BoundStmtKind::DELETE &&
       !static_cast<const BoundDelete&>(bound).returning_list.empty());

  if (bound.kind == BoundStmtKind::SELECT || dml_has_returning) {
    auto logical_res = Planner::CreateLogicalPlan(bound);
    if (!logical_res.ok()) {
      return fail(FailInTxn(logical_res.status()));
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
  const uint64_t txn_id = active_txn_ ? active_txn_->txn_id() : 0;

  auto fail = [&](std::string_view sql_ctx, Status st) {
    LogQueryError("extended_bind", sql_ctx, txn_id, st, 0.0);
    return st;
  };

  if (db_ == nullptr) {
    return fail(stmt_name,
                Status::Error(SqlState::INTERNAL_ERROR,
                              "Session::Bind called on uninitialized Database"));
  }

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return fail(stmt_name, std::move(alive_st));
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto stmt_it = prepared_statements_.find(stmt_name);
  if (stmt_it == prepared_statements_.end()) {
    if (portal_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      portals_.erase("");
    }
    return fail(stmt_name,
                FailInTxn(Status::Errorf(
                    SqlState::INVALID_SQL_STATEMENT_NAME,
                    "prepared statement \"{}\" does not exist", stmt_name)));
  }
  const PreparedStatement& stmt = stmt_it->second;

  if (txn_state_ == TxnState::FAILED_TXN && !stmt.is_empty &&
      !stmt.is_txn_end && !stmt.is_rollback_to_savepoint) {
    return fail(stmt.sql,
                Status::Error(
                    SqlState::IN_FAILED_SQL_TRANSACTION,
                    "current transaction is aborted, commands ignored until "
                    "end of transaction block"));
  }

  // Defer clearing any active unnamed portal until after the `FAILED_TXN`
  // guard so `25P02` errors cannot clobber it.
  if (portal_name.empty()) {
    portals_.erase("");
  }

  if (param_values.size() != stmt.param_types.size()) {
    return fail(
        stmt.sql,
        FailInTxn(Status::Errorf(
            SqlState::PROTOCOL_VIOLATION,
            "bind message supplies {} parameters, but prepared statement \"{}\" "
            "requires {}",
            param_values.size(), stmt_name, stmt.param_types.size())));
  }

  if (Status st = ValidateWireFormatCodes(param_formats, param_values.size(),
                                          "parameter");
      !st.ok()) {
    return fail(stmt.sql, FailInTxn(std::move(st)));
  }

  if (Status st = ValidateWireFormatCodes(result_formats, stmt.columns.size(),
                                          "result");
      !st.ok()) {
    return fail(stmt.sql, FailInTxn(std::move(st)));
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
      return fail(stmt.sql, FailInTxn(parsed_val.status()));
    }
    bound_params.push_back(std::move(parsed_val).value());
  }

  // Snapshot SQL, parsed AST, PlanCacheState, and type metadata onto the
  // portal so closing or overwriting `stmt_name` after Bind never aliases or
  // invalidates an already-bound portal.
  Portal portal;
  portal.stmt_name = stmt_name;
  portal.sql = stmt.sql;
  portal.parsed_ast = stmt.parsed_ast;
  portal.plan_cache = stmt.plan_cache;
  portal.param_types = stmt.param_types;
  portal.columns = stmt.columns;
  portal.bound_params = std::move(bound_params);
  portal.is_empty = stmt.is_empty;
  portal.returns_rows = stmt.returns_rows;
  portal.is_txn_end = stmt.is_txn_end;
  portal.is_rollback_to_savepoint = stmt.is_rollback_to_savepoint;
  portal.created_at_savepoint_depth =
      active_txn_ ? active_txn_->savepoint_depth() : 0;

  portals_.insert_or_assign(portal_name, std::move(portal));
  return Status::Ok();
}

Result<StatementDescription> Session::DescribeStatement(
    const std::string& stmt_name) {
  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("extended_describe", stmt_name,
                  active_txn_ ? active_txn_->txn_id() : 0, alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    Status err = FailInTxn(Status::Errorf(
        SqlState::INVALID_SQL_STATEMENT_NAME,
        "prepared statement \"{}\" does not exist", stmt_name));
    LogQueryError("extended_describe", stmt_name,
                  active_txn_ ? active_txn_->txn_id() : 0, err, 0.0);
    return err;
  }

  StatementDescription desc;
  desc.param_types = it->second.param_types;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<StatementDescription> Session::DescribePortal(
    const std::string& portal_name) {
  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("extended_describe", portal_name,
                  active_txn_ ? active_txn_->txn_id() : 0, alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    Status err = FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                          "cursor \"{}\" does not exist",
                                          portal_name));
    LogQueryError("extended_describe", portal_name,
                  active_txn_ ? active_txn_->txn_id() : 0, err, 0.0);
    return err;
  }

  StatementDescription desc;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<PortalExecuteResult> Session::ExecutePortal(
    const std::string& portal_name, uint32_t max_rows) {
  const uint64_t current_txn_id = active_txn_ ? active_txn_->txn_id() : 0;

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    Status err = Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecutePortal called on uninitialized Database");
    LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("extended", portal_name, current_txn_id, alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    Status err = FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                          "cursor \"{}\" does not exist",
                                          portal_name));
    LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }
  Portal& portal = it->second;

  if (portal.is_empty) {
    portal.executed = true;
    return PortalExecuteResult{.empty_query = true};
  }

  if (txn_state_ == TxnState::FAILED_TXN && !portal.is_txn_end &&
      !portal.is_rollback_to_savepoint) {
    Status err = Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
    LogQueryError("extended", portal.sql, current_txn_id, err, 0.0);
    return err;
  }

  if (!portal.executed) {
    const auto started_at = std::chrono::steady_clock::now();
    last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

    auto elapsed_ms = [&started_at]() {
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - started_at)
          .count();
    };

    // Execute using the immutable `parsed_ast` and `plan_cache` snapshotted
    // onto `portal` at `Bind` time (avoiding re-parsing on every execution
    // while still acquiring full Table-Level MDL and validating catalog epochs
    // inside `ExecuteStatement` / `ExecutePlanInTxn`). Copy local handles
    // before executing because `COMMIT`/`ROLLBACK` clears all `portals_`, and
    // `ROLLBACK TO SAVEPOINT` can erase this very portal if it was bound after
    // the target savepoint — touching `portal` afterwards would be UAF.
    const std::string sql = portal.sql;
    const std::shared_ptr<const ast::Statement> parsed_ast = portal.parsed_ast;
    const std::shared_ptr<PlanCacheState> plan_cache = portal.plan_cache;
    const std::vector<LogicalType> param_types = portal.param_types;
    const std::vector<Value> bound_params = portal.bound_params;
    const bool is_txn_end = portal.is_txn_end;
    const bool is_rollback_to_savepoint = portal.is_rollback_to_savepoint;

    ScopedStatementActivity stmt_guard(this, sql);

    if (parsed_ast == nullptr) {
      Status err = FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecutePortal encountered null prepared statement AST"));
      LogQueryError("extended", sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    ExecContext exec_ctx;
    exec_ctx.params = &bound_params;
    exec_ctx.activity = activity_.get();
    exec_ctx.session_registry = db_->session_registry();
    exec_ctx.lock_timeout_ms = gucs_.effective.lock_timeout_ms;
    exec_ctx.seq_state = &seq_state_;

    auto exec_res = ExecuteStatement(*parsed_ast, &param_types, &exec_ctx,
                                     plan_cache.get());
    if (!exec_res.ok()) {
      LogQueryError("extended", sql, last_txn_id_, exec_res.status(),
                    elapsed_ms());
      return exec_res.status();
    }

    const QueryResult& result = exec_res.value();
    const uint64_t rows = !result.rows.empty()
                              ? static_cast<uint64_t>(result.rows.size())
                              : result.rows_affected;
    LogQueryComplete("extended", sql, last_txn_id_, result.command_tag, rows,
                     elapsed_ms());

    if (is_txn_end || is_rollback_to_savepoint) {
      // `COMMIT` / `ROLLBACK` (`AND CHAIN` or plain) destroyed `portals_`, and
      // `ROLLBACK TO SAVEPOINT` may have erased `portal` itself if bound inside
      // the unwound savepoint scope. Never touch the old `portal` reference;
      // if a `ROLLBACK TO` portal happened to be bound before the target
      // savepoint and still exists, re-lookup to mark it executed.
      std::string tag = std::move(exec_res.value().command_tag);
      if (is_rollback_to_savepoint) {
        if (auto surviving = portals_.find(portal_name);
            surviving != portals_.end()) {
          surviving->second.executed = true;
          surviving->second.materialized_result.command_tag = tag;
        }
      }

      PortalExecuteResult out;
      out.command_tag = std::move(tag);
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
  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return alive_st;
  }
  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};
  prepared_statements_.erase(stmt_name);
  return Status::Ok();
}

Status Session::ClosePortal(const std::string& portal_name) {
  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return alive_st;
  }
  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};
  portals_.erase(portal_name);
  return Status::Ok();
}

std::optional<PreparedStatementStats> Session::GetPreparedStatementStats(
    const std::string& stmt_name) const {
  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return std::nullopt;
  }

  PreparedStatementStats stats;
  if (const auto& cache = it->second.plan_cache; cache != nullptr) {
    stats.custom_plan_executions = cache->total_custom_executions;
    stats.generic_plan_executions = cache->total_generic_executions;
    stats.cache_invalidations = cache->total_invalidations;
    stats.has_cached_generic_plan = cache->generic_plan.has_value();

    if (cache->custom_plan_count > 0) {
      stats.avg_custom_cost =
          cache->total_custom_cost /
          static_cast<double>(cache->custom_plan_count);
    }

    if (cache->generic_plan.has_value()) {
      stats.cached_generic_cost = cache->generic_plan->estimated_cost;
    }
  }
  return stats;
}

void Session::Sync() {
  // Auto-commit transactions already complete per statement in `ExecutePortal`,
  // while explicit transactions, prepared statements, and suspended portals
  // persist across `Sync` per PG v3 semantics.
  RefreshIdleInTxnTimer();
}

}  // namespace rocksql
