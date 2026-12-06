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
#include "server/session_internal.hpp"
#include "execution/olap_admission_gate.hpp"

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
#include "execution/tuple_utils.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "server/wire/wire_codec.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

bool SupportsBinaryParamType(TypeId id) noexcept {
  return id == TypeId::BYTEA || id == TypeId::UUID || id == TypeId::JSONB ||
         id == TypeId::TIMESTAMPTZ || id == TypeId::INTERVAL;
}

uint32_t ReadBeU32(const char* p) noexcept {
  const auto* u = reinterpret_cast<const uint8_t*>(p);
  return (static_cast<uint32_t>(u[0]) << 24) |
         (static_cast<uint32_t>(u[1]) << 16) |
         (static_cast<uint32_t>(u[2]) << 8) | static_cast<uint32_t>(u[3]);
}

uint64_t ReadBeU64(const char* p) noexcept {
  return (static_cast<uint64_t>(ReadBeU32(p)) << 32) |
         static_cast<uint64_t>(ReadBeU32(p + 4));
}

Status ValidateWireFormatCodes(
    const std::vector<int16_t>& formats, size_t expected_count,
    std::string_view kind_name,
    const std::vector<LogicalType>* param_types = nullptr) {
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

  for (size_t i = 0; i < formats.size(); ++i) {
    const int16_t fmt = formats[i];
    if (fmt == 1) {
      // Allow PostgreSQL binary wire parameter format (`1`) for `BYTEA`,
      // `UUID`, and `JSONB` parameters (sent by default by drivers such as
      // `psycopg` for `%s` placeholders). Reject binary format for all other
      // types and results.
      bool allowed_binary = false;
      if (param_types != nullptr && expected_count > 0) {
        if (formats.size() == 1) {
          allowed_binary = true;
          for (const LogicalType& pt : *param_types) {
            if (!SupportsBinaryParamType(pt.id)) {
              allowed_binary = false;
              break;
            }
          }
        } else {
          allowed_binary = SupportsBinaryParamType((*param_types)[i].id);
        }
      }
      if (!allowed_binary) {
        return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                              "binary {} format is not supported", kind_name);
      }
      continue;
    }
    if (fmt != 0) {
      return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                            "unsupported {} format code: {}", kind_name, fmt);
    }
  }

  return Status::Ok();
}

LogicalType ResolvePgParamOid(const Catalog* catalog, uint32_t oid) {
  LogicalType t = LogicalType::FromPgOid(oid);
  if (t.id == TypeId::INVALID && catalog != nullptr &&
      oid >= Catalog::kFirstUserTypeId) {
    auto res = catalog->GetCompositeTypeByOid(oid);
    if (res.ok() && res.value() != nullptr) {
      return res.value()->ToLogicalType();
    }
  }
  return t;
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
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);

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
    const LogicalType t = ResolvePgParamOid(db_->catalog(), param_oids[i]);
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

  const uint64_t parse_ddl_epoch = catalog->ddl_epoch();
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

  // Retain the validated `BoundStatement` inside `PlanCacheState` for single-use
  // reuse on run #1 / one-shot unnamed statements (Phase 6.2 H6.2), skipping
  // redundant `Binder::BindWithParams` when DDL epoch / `search_path` /
  // `timezone` / `param_types` remain unchanged and no overlay is active.
  const bool bind_cacheable =
      (bound.kind == BoundStmtKind::SELECT ||
       bound.kind == BoundStmtKind::INSERT ||
       bound.kind == BoundStmtKind::UPDATE ||
       bound.kind == BoundStmtKind::DELETE) &&
      !catalog->HasActiveTxnOverlay(active_txn_ ? active_txn_->txn_id() : 0);
  if (bind_cacheable && entry.plan_cache != nullptr) {
    entry.plan_cache->cached_parse_bind = PlanCacheState::CachedParseBind{
        std::move(bound_res).value(), parse_ddl_epoch,
        gucs_.effective.search_path, gucs_.effective.timezone,
        entry.param_types};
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
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);

  const auto stmt_it = prepared_statements_.find(stmt_name);
  if (stmt_it == prepared_statements_.end()) {
    if (portal_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      if (auto old_it = portals_.find(""); old_it != portals_.end()) {
        (void)CloseOrAbortPortalStream(&old_it->second);
        portals_.erase(old_it);
      }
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

  // Cleanly close or abort any existing portal being overwritten (unnamed `""`
  // or a re-bound named portal) strictly BEFORE erasing it so no live
  // `TxnIterator` or auto-commit `owned_txn` is abandoned silently.
  if (auto old_it = portals_.find(portal_name); old_it != portals_.end()) {
    Status close_st = CloseOrAbortPortalStream(&old_it->second);
    portals_.erase(old_it);
    if (!close_st.ok()) {
      return fail(stmt.sql, FailInTxn(std::move(close_st)));
    }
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
                                          "parameter", &stmt.param_types);
      !st.ok()) {
    return fail(stmt.sql, FailInTxn(std::move(st)));
  }

  if (Status st = ValidateWireFormatCodes(result_formats, stmt.columns.size(),
                                          "result");
      !st.ok()) {
    return fail(stmt.sql, FailInTxn(std::move(st)));
  }

  auto param_is_binary = [&](size_t idx) noexcept -> bool {
    if (param_formats.empty()) {
      return false;
    }
    if (param_formats.size() == 1) {
      return param_formats[0] == 1;
    }
    return param_formats[idx] == 1;
  };

  std::vector<Value> bound_params;
  bound_params.reserve(param_values.size());
  for (size_t i = 0; i < param_values.size(); ++i) {
    if (!param_values[i].has_value()) {
      bound_params.push_back(Value::Null(stmt.param_types[i]));
      continue;
    }

    if (param_is_binary(i)) {
      const std::string& raw = *param_values[i];
      const TypeId pt_id = stmt.param_types[i].id;
      if (pt_id == TypeId::BYTEA) {
        bound_params.push_back(Value::MakeBytea(raw));
        continue;
      }
      if (pt_id == TypeId::UUID) {
        if (raw.size() != 16) {
          return fail(
              stmt.sql,
              FailInTxn(Status::Error(
                  SqlState::INVALID_TEXT_REPRESENTATION,
                  "invalid binary uuid parameter length (expected 16 bytes)")));
        }
        PgUuid u{};
        std::memcpy(u.bytes.data(), raw.data(), 16);
        bound_params.push_back(Value::MakeUuid(u));
        continue;
      }
      if (pt_id == TypeId::JSONB) {
        if (raw.empty() || static_cast<uint8_t>(raw[0]) != 1u) {
          return fail(stmt.sql,
                      FailInTxn(Status::Error(
                          SqlState::INVALID_TEXT_REPRESENTATION,
                          "unsupported jsonb binary format version")));
        }
        auto parsed_jsonb = Value::ParseFromText(
            stmt.param_types[i], std::string_view(raw.data() + 1, raw.size() - 1));
        if (!parsed_jsonb.ok()) {
          return fail(stmt.sql, FailInTxn(parsed_jsonb.status()));
        }
        bound_params.push_back(std::move(parsed_jsonb).value());
        continue;
      }
      if (pt_id == TypeId::TIMESTAMPTZ) {
        if (raw.size() != 8) {
          return fail(
              stmt.sql,
              FailInTxn(Status::Error(
                  SqlState::INVALID_TEXT_REPRESENTATION,
                  "invalid binary timestamptz parameter length (expected 8 "
                  "bytes)")));
        }
        const int64_t pg_usecs = static_cast<int64_t>(ReadBeU64(raw.data()));
        // Enforce PostgreSQL's documented timestamp range (`4713 BC` ..
        // `294276 AD`) so timezone offset adjustments never overflow `int64_t`.
        constexpr int64_t kMinPgTimestampUsecs = -210'866'803'200'000'000LL;
        constexpr int64_t kMaxPgTimestampUsecs = 9'223'371'331'200'000'000LL;
        if (pg_usecs < kMinPgTimestampUsecs ||
            pg_usecs > kMaxPgTimestampUsecs) {
          return fail(
              stmt.sql,
              FailInTxn(Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                                      "timestamp out of range")));
        }
        bound_params.push_back(Value::MakeTimestampTz(pg_usecs));
        continue;
      }
      if (pt_id == TypeId::INTERVAL) {
        if (raw.size() != 16) {
          return fail(
              stmt.sql,
              FailInTxn(Status::Error(
                  SqlState::INVALID_TEXT_REPRESENTATION,
                  "invalid binary interval parameter length (expected 16 "
                  "bytes)")));
        }
        PgInterval iv;
        iv.usecs = static_cast<int64_t>(ReadBeU64(raw.data()));
        iv.days = static_cast<int32_t>(ReadBeU32(raw.data() + 8));
        iv.months = static_cast<int32_t>(ReadBeU32(raw.data() + 12));
        bound_params.push_back(Value::MakeInterval(iv));
        continue;
      }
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

  // Snapshot SQL text locally BEFORE any call that may trigger
  // `AbortForTermination()` (which clears `portals_` and frees `portal`).
  const std::string portal_sql = portal.sql;

  // A portal whose streaming execution or materialization previously failed
  // latches its failure status so re-`Execute` never falls through to an empty
  // or partial `materialized_result` with `CommandComplete("")`.
  if (portal.failed_status.has_value()) {
    Status err = FailInTxn(*portal.failed_status);
    LogQueryError("extended", portal_sql, current_txn_id, err, 0.0);
    return err;
  }

  bool opened_this_call = false;
  if (!portal.executed && portal.stream == nullptr) {
    opened_this_call = true;
    const auto started_at = std::chrono::steady_clock::now();
    last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

    auto elapsed_ms = [&started_at]() {
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - started_at)
          .count();
    };

    // Copy immutable handles locally BEFORE execution because `COMMIT` /
    // `ROLLBACK` clears `portals_` and `ROLLBACK TO SAVEPOINT` can erase this
    // portal if bound after the target savepoint — touching `portal` afterwards
    // would be UAF.
    const std::string& sql = portal_sql;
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

    // Materialize any OTHER suspended portal on this session before opening a
    // new non-txn-control portal, preserving snapshot isolation and avoiding
    // same-session lock/iterator conflicts (skipped for `COMMIT`/`ROLLBACK`/
    // `ROLLBACK TO SAVEPOINT` which discard or handle portals directly).
    if (!is_txn_end && !is_rollback_to_savepoint) {
      Status mat_st = (txn_state_ == TxnState::IN_TXN)
                          ? MaterializeSuspendedInTxnPortals(&portal_name)
                          : MaterializeSuspendedIdlePortals(&portal_name);
      if (!mat_st.ok()) {
        LogQueryError("extended", sql, last_txn_id_, mat_st, elapsed_ms());
        return mat_st;
      }
    }

    bool is_streamable = false;
    QueryResult non_streaming;
    auto open_res = OpenStreamingQuery(*parsed_ast, sql, &param_types,
                                       &bound_params, plan_cache.get(),
                                       &is_streamable, &non_streaming);
    if (!open_res.ok()) {
      LogQueryError("extended", sql, last_txn_id_, open_res.status(),
                    elapsed_ms());
      return open_res.status();
    }

    if (!is_streamable) {
      const uint64_t n = non_streaming.TotalRowCount();
      const uint64_t rows = (n > 0) ? n : non_streaming.rows_affected;
      LogQueryComplete("extended", sql, last_txn_id_, non_streaming.command_tag,
                       rows, elapsed_ms());

      if (is_txn_end || is_rollback_to_savepoint) {
        std::string tag = std::move(non_streaming.command_tag);
        if (is_rollback_to_savepoint) {
          if (auto surviving = portals_.find(portal_name);
              surviving != portals_.end()) {
            surviving->second.ResetMaterializedState();
            surviving->second.executed = true;
            surviving->second.materialized_result.command_tag = tag;
          }
        }

        PortalExecuteResult out;
        out.command_tag = std::move(tag);
        out.suspended = false;
        return out;
      }

      portal.ResetMaterializedState();
      // Account resident non-streaming portal payloads (`SHOW` / `EXPLAIN` /
      // chunk results) inside `portal.materialized_tracker` until EOF or close.
      uint64_t mat_bytes = EstimateRowsMemoryBytes(non_streaming.rows);
      for (const DataChunk& c : non_streaming.chunks) {
        mat_bytes += EstimateChunkMemoryBytes(c);
      }
      if (mat_bytes > 0 && db_ != nullptr && db_->memory_manager() != nullptr) {
        auto mat_tracker = std::make_unique<MemoryTracker>(
            db_->memory_manager(), /*work_mem_bytes=*/0,
            MemoryClass::OLTP_SHIELDED);
        if (!mat_tracker->TryReserveNonSpillable(mat_bytes)) {
          Status err = FailInTxn(Status::Error(
              SqlState::OUT_OF_MEMORY,
              "materialized portal buffer exceeded max_query_memory_bytes"));
          portal.failed_status = err;
          LogQueryError("extended", sql, last_txn_id_, err, elapsed_ms());
          return err;
        }
        portal.materialized_tracker = std::move(mat_tracker);
      }
      portal.materialized_result = std::move(non_streaming);
      portal.executed = true;
    } else {
      portal.stream = std::move(open_res).value();
      portal.columns = portal.stream->columns;
      portal.executed = true;
    }
  }

  // ---------------------------------------------------------------------------
  // Lazy Streaming Fetch Path (`portal.stream != nullptr`)
  // ---------------------------------------------------------------------------
  if (portal.stream != nullptr) {
    const auto exec_started_at = std::chrono::steady_clock::now();
    auto elapsed_ms = [&exec_started_at]() {
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - exec_started_at)
          .count();
    };

    ScopedStatementActivity stmt_guard(this, portal_sql);

    // Ensure no OTHER suspended portal holds open iterators/locks if the
    // caller switched back to this portal (both `IN_TXN` and `IDLE` modes).
    if (!opened_this_call) {
      Status mat_st = (txn_state_ == TxnState::IN_TXN)
                          ? MaterializeSuspendedInTxnPortals(&portal_name)
                          : MaterializeSuspendedIdlePortals(&portal_name);
      if (!mat_st.ok()) {
        LogQueryError("extended", portal_sql, last_txn_id_, mat_st,
                      elapsed_ms());
        return mat_st;
      }
    }

    StreamingQueryState* st = portal.stream.get();
    ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
    ScopedCatalogTxnView catalog_view(
        (st->is_idle_autocommit || st->txn == nullptr) ? 0
                                                       : st->txn->txn_id());

    PortalExecuteResult out;
    out.columns = st->columns;

    // Hold `OlapAdmissionGuard` strictly for this active chunk-pull burst (both
    // main batch pulls AND the chunk-boundary lookahead peek) and release it
    // BEFORE `AbortStreamingState`, `FinishStreamingState`, or returning
    // `PortalSuspended` (or EOF).
    OlapAdmissionGuard olap_burst_guard;

    auto fail_portal_stream = [&](Status err) -> Status {
      olap_burst_guard.Release();
      std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
      AbortStreamingState(owned_st.get(),
                          /*fail_in_txn=*/!owned_st->is_idle_autocommit);
      owned_st.reset();
      portal.ResetMaterializedState();
      portal.failed_status = err;
      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        // Call LAST: `AbortForTermination()` clears `portals_` and frees
        // `portal`. Log using local `portal_sql` only.
        AbortForTermination();
      }
      LogQueryError("extended", portal_sql, last_txn_id_, err, elapsed_ms());
      return err;
    };

    auto ensure_olap_slot = [&]() -> Status {
      if (!olap_burst_guard.holds_slot() && st->executor != nullptr &&
          st->executor->is_heavy_olap() && db_ != nullptr &&
          db_->olap_gate() != nullptr) {
        auto guard_res =
            db_->olap_gate()->Acquire(st->executor->shared_exec_ctx());
        if (!guard_res.ok()) {
          return guard_res.status();
        }
        olap_burst_guard = std::move(guard_res).value();
      }
      return Status::Ok();
    };

    while (max_rows == 0 || out.rows.size() < static_cast<size_t>(max_rows)) {
      if (st->chunk_cursor >= st->current_chunk.size()) {
        if (st->stream_exhausted || st->executor == nullptr) {
          st->stream_exhausted = true;
          break;
        }

        if (Status slot_st = ensure_olap_slot(); !slot_st.ok()) {
          return fail_portal_stream(slot_st);
        }

        auto pull_res = st->executor->PullNextChunk(&st->current_chunk);
        if (!pull_res.ok()) {
          return fail_portal_stream(pull_res.status());
        }

        st->chunk_cursor = 0;
        if (pull_res.value() == SourceResult::FINISHED) {
          st->stream_exhausted = true;
          break;
        }
      }

      const size_t avail = st->current_chunk.size() - st->chunk_cursor;
      const size_t take =
          (max_rows == 0)
              ? avail
              : std::min(avail, static_cast<size_t>(max_rows) - out.rows.size());

      out.rows.reserve(out.rows.size() + take);
      for (size_t i = 0; i < take; ++i) {
        out.rows.push_back(
            ExtractChunkRow(st->current_chunk, st->chunk_cursor + i, {}));
      }
      st->chunk_cursor += take;
      st->total_rows_emitted += take;

      if (st->chunk_cursor >= st->current_chunk.size()) {
        st->current_chunk.Clear();
        st->chunk_cursor = 0;
      }
    }

    // 1-chunk lookahead when `max_rows` was reached exactly at a chunk boundary
    // so `PortalSuspended` ('s') vs `CommandComplete` ('C') matches exact EOF.
    bool has_more = false;
    if (st->chunk_cursor < st->current_chunk.size()) {
      has_more = true;
    } else if (!st->stream_exhausted && st->executor != nullptr) {
      if (Status slot_st = ensure_olap_slot(); !slot_st.ok()) {
        return fail_portal_stream(slot_st);
      }
      auto peek_res = st->executor->PullNextChunk(&st->current_chunk);
      if (!peek_res.ok()) {
        return fail_portal_stream(peek_res.status());
      }
      st->chunk_cursor = 0;
      if (peek_res.value() == SourceResult::FINISHED) {
        st->stream_exhausted = true;
        has_more = false;
      } else {
        has_more = (st->current_chunk.size() > 0);
      }
    }

    // Release the analytical slot immediately after chunk pulling / lookahead
    // finishes, BEFORE returning `PortalSuspended` or tearing down the stream.
    olap_burst_guard.Release();

    if (has_more) {
      out.suspended = true;
      LogQueryComplete("extended", portal_sql, last_txn_id_, "PORTAL SUSPENDED",
                       static_cast<uint64_t>(out.rows.size()), elapsed_ms());
      return out;
    }

    std::vector<ColumnSchema> cols = st->columns;
    std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
    auto fin_res = FinishStreamingState(owned_st.get());
    owned_st.reset();
    if (!fin_res.ok()) {
      Status err = fin_res.status();
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.failed_status = err;
      }
      LogQueryError("extended", portal_sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    const std::string tag = std::move(fin_res).value();
    portal.ResetMaterializedState();
    portal.materialized_result.columns = std::move(cols);
    portal.materialized_result.command_tag = tag;
    portal.executed = true;
    portal.failed_status.reset();

    out.command_tag = tag;
    out.suspended = false;
    LogQueryComplete("extended", portal_sql, last_txn_id_, tag,
                     static_cast<uint64_t>(out.rows.size()), elapsed_ms());
    return out;
  }

  // ---------------------------------------------------------------------------
  // Materialized / Exhausted Portal Fallback Path
  // ---------------------------------------------------------------------------
  PortalExecuteResult out;
  out.columns = portal.materialized_result.columns;

  if (!portal.materialized_result.chunks.empty()) {
    const auto& chunks = portal.materialized_result.chunks;

    while (portal.chunk_cursor < chunks.size() &&
           (max_rows == 0 || out.rows.size() < static_cast<size_t>(max_rows))) {
      const DataChunk& chunk = chunks[portal.chunk_cursor];
      if (portal.row_in_chunk_cursor >= chunk.size()) {
        ++portal.chunk_cursor;
        portal.row_in_chunk_cursor = 0;
        continue;
      }

      const size_t avail = chunk.size() - portal.row_in_chunk_cursor;
      const size_t take =
          (max_rows == 0)
              ? avail
              : std::min(avail,
                         static_cast<size_t>(max_rows) - out.rows.size());
      out.rows.reserve(out.rows.size() + take);
      for (size_t i = 0; i < take; ++i) {
        out.rows.push_back(
            ExtractChunkRow(chunk, portal.row_in_chunk_cursor + i, {}));
      }

      portal.row_in_chunk_cursor += take;
      if (portal.row_in_chunk_cursor >= chunk.size()) {
        ++portal.chunk_cursor;
        portal.row_in_chunk_cursor = 0;
      }
    }

    while (portal.chunk_cursor < chunks.size() &&
           chunks[portal.chunk_cursor].size() == 0) {
      ++portal.chunk_cursor;
    }

    out.suspended = (portal.chunk_cursor < chunks.size());
    if (!out.suspended) {
      out.command_tag = portal.materialized_result.command_tag;
      // Immediately free resident materialized chunks & `MemoryTracker` at EOF
      // while retaining `columns` + `command_tag` for PG re-execute semantics.
      portal.ReleaseMaterializedPayload();
    }
    return out;
  }

  const auto& all_rows = portal.materialized_result.rows;
  const size_t total = all_rows.size();
  const size_t start = std::min(portal.row_cursor, total);
  const size_t remaining = total - start;
  const size_t count =
      (max_rows == 0) ? remaining : std::min<size_t>(max_rows, remaining);
  const size_t end = start + count;

  out.rows.reserve(count);
  for (size_t i = start; i < end; ++i) {
    out.rows.push_back(all_rows[i]);
  }

  portal.row_cursor = end;
  out.suspended = (portal.row_cursor < total);
  if (!out.suspended) {
    out.command_tag = portal.materialized_result.command_tag;
    // Release both resident row payload and `materialized_tracker` at EOF while
    // retaining `columns` + `command_tag` for PG re-execute semantics.
    portal.ReleaseMaterializedPayload();
  }

  return out;
}

Result<WireStreamBatch> Session::FetchPortalWireBatch(
    const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
    uint64_t* rows_fetched_this_execute) {
  const uint64_t current_txn_id = active_txn_ ? active_txn_->txn_id() : 0;

  auto elapsed_ms = [this]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - active_portal_exec_started_at_)
        .count();
  };

  auto disarm_activity = [this]() noexcept {
    if (active_portal_exec_armed_) {
      EndStreamingStatementActivity();
      active_portal_exec_armed_ = false;
    }
    OnNonQueryProtocolStepEnd();
  };

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    Status err = Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::FetchPortalWireBatch called on uninitialized Database");
    LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }

  if (is_first_batch) {
    if (rows_fetched_this_execute != nullptr) {
      *rows_fetched_this_execute = 0;
    }
    active_portal_exec_started_at_ = std::chrono::steady_clock::now();

    if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
      LogQueryError("extended", portal_name, current_txn_id, alive_st, 0.0);
      return alive_st;
    }
  }

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    Status err = FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                          "cursor \"{}\" does not exist",
                                          portal_name));
    disarm_activity();
    LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }
  Portal& portal = it->second;

  if (portal.is_empty) {
    portal.executed = true;
    disarm_activity();
    return WireStreamBatch{.finished = true, .empty_query = true};
  }

  if (txn_state_ == TxnState::FAILED_TXN && !portal.is_txn_end &&
      !portal.is_rollback_to_savepoint) {
    Status err = Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
    disarm_activity();
    LogQueryError("extended", portal.sql, current_txn_id, err, 0.0);
    return err;
  }

  // Snapshot SQL text locally BEFORE any call that may trigger
  // `AbortForTermination()` (which clears `portals_` and frees `portal`).
  const std::string portal_sql = portal.sql;
  ScopedTimeZone outer_tz_guard(gucs_.effective.timezone_spec);

  // Reject re-execution of a portal whose prior streaming or materialization
  // attempt failed rather than returning a bogus empty `CommandComplete`.
  if (portal.failed_status.has_value()) {
    Status err = FailInTxn(*portal.failed_status);
    disarm_activity();
    LogQueryError("extended", portal_sql, current_txn_id, err, 0.0);
    return err;
  }

  // Arm `statement_timeout` and `pg_stat_activity` ONCE on the first batch of
  // this `Execute` message so multi-batch streaming honors the original command
  // deadline instead of resetting it per batch.
  if (is_first_batch) {
    BeginStreamingStatementActivity(portal_sql);
    active_portal_exec_armed_ = true;
  }

  bool opened_this_call = false;
  if (!portal.executed && portal.stream == nullptr) {
    opened_this_call = true;
    last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

    const std::string& sql = portal_sql;
    const std::shared_ptr<const ast::Statement> parsed_ast = portal.parsed_ast;
    const std::shared_ptr<PlanCacheState> plan_cache = portal.plan_cache;
    const std::vector<LogicalType> param_types = portal.param_types;
    const std::vector<Value> bound_params = portal.bound_params;
    const bool is_txn_end = portal.is_txn_end;
    const bool is_rollback_to_savepoint = portal.is_rollback_to_savepoint;

    if (parsed_ast == nullptr) {
      Status err = FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::FetchPortalWireBatch encountered null prepared AST"));
      disarm_activity();
      LogQueryError("extended", sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    if (!is_txn_end && !is_rollback_to_savepoint) {
      Status mat_st = (txn_state_ == TxnState::IN_TXN)
                          ? MaterializeSuspendedInTxnPortals(&portal_name)
                          : MaterializeSuspendedIdlePortals(&portal_name);
      if (!mat_st.ok()) {
        disarm_activity();
        LogQueryError("extended", sql, last_txn_id_, mat_st, elapsed_ms());
        return mat_st;
      }
    }

    bool is_streamable = false;
    QueryResult non_streaming;
    auto open_res = OpenStreamingQuery(*parsed_ast, sql, &param_types,
                                       &bound_params, plan_cache.get(),
                                       &is_streamable, &non_streaming);
    if (!open_res.ok()) {
      disarm_activity();
      LogQueryError("extended", sql, last_txn_id_, open_res.status(),
                    elapsed_ms());
      return open_res.status();
    }

    if (!is_streamable) {
      const uint64_t n = non_streaming.TotalRowCount();
      const uint64_t rows = (n > 0) ? n : non_streaming.rows_affected;
      LogQueryComplete("extended", sql, last_txn_id_, non_streaming.command_tag,
                       rows, elapsed_ms());

      if (is_txn_end || is_rollback_to_savepoint) {
        std::string tag = std::move(non_streaming.command_tag);
        if (is_rollback_to_savepoint) {
          if (auto surviving = portals_.find(portal_name);
              surviving != portals_.end()) {
            surviving->second.ResetMaterializedState();
            surviving->second.executed = true;
            surviving->second.materialized_result.command_tag = tag;
          }
        }

        wire_detail::PacketBuffer pkt;
        wire_detail::AppendCommandComplete(&pkt, tag);
        disarm_activity();
        return WireStreamBatch{.wire_bytes = pkt.TakeData(), .finished = true};
      }

      portal.ResetMaterializedState();
      uint64_t mat_bytes = EstimateRowsMemoryBytes(non_streaming.rows);
      for (const DataChunk& c : non_streaming.chunks) {
        mat_bytes += EstimateChunkMemoryBytes(c);
      }
      if (mat_bytes > 0 && db_ != nullptr && db_->memory_manager() != nullptr) {
        auto mat_tracker = std::make_unique<MemoryTracker>(
            db_->memory_manager(), /*work_mem_bytes=*/0,
            MemoryClass::OLTP_SHIELDED);
        if (!mat_tracker->TryReserveNonSpillable(mat_bytes)) {
          Status err = FailInTxn(Status::Error(
              SqlState::OUT_OF_MEMORY,
              "materialized portal buffer exceeded max_query_memory_bytes"));
          portal.failed_status = err;
          disarm_activity();
          LogQueryError("extended", sql, last_txn_id_, err, elapsed_ms());
          return err;
        }
        portal.materialized_tracker = std::move(mat_tracker);
      }
      portal.materialized_result = std::move(non_streaming);
      portal.executed = true;
    } else {
      portal.stream = std::move(open_res).value();
      portal.columns = portal.stream->columns;
      portal.executed = true;
    }
  }

  uint64_t fetched_so_far =
      (rows_fetched_this_execute != nullptr) ? *rows_fetched_this_execute : 0;

  // ---------------------------------------------------------------------------
  // Direct Columnar `DataChunk` -> Wire Streaming Path (`portal.stream`)
  // ---------------------------------------------------------------------------
  if (portal.stream != nullptr) {
    if (is_first_batch && !opened_this_call) {
      Status mat_st = (txn_state_ == TxnState::IN_TXN)
                          ? MaterializeSuspendedInTxnPortals(&portal_name)
                          : MaterializeSuspendedIdlePortals(&portal_name);
      if (!mat_st.ok()) {
        disarm_activity();
        LogQueryError("extended", portal_sql, last_txn_id_, mat_st,
                      elapsed_ms());
        return mat_st;
      }
    }

    StreamingQueryState* st = portal.stream.get();
    ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
    ScopedCatalogTxnView catalog_view(
        (st->is_idle_autocommit || st->txn == nullptr) ? 0
                                                       : st->txn->txn_id());

    // Hold `OlapAdmissionGuard` strictly for this active chunk-pull burst (both
    // main batch pulls AND the chunk-boundary lookahead peek) and release it
    // BEFORE `AbortStreamingState`, `FinishStreamingState`, or returning
    // `PortalSuspended` (or EOF) to Asio so idle client think-time and stream
    // teardown never pin an analytical slot.
    OlapAdmissionGuard olap_burst_guard;

    auto fail_portal_stream = [&](Status err) -> Status {
      olap_burst_guard.Release();
      std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
      AbortStreamingState(owned_st.get(),
                          /*fail_in_txn=*/!owned_st->is_idle_autocommit);
      owned_st.reset();
      portal.ResetMaterializedState();
      portal.failed_status = err;
      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        // Call LAST: `AbortForTermination()` clears `portals_` and frees
        // `portal`. Log using local `portal_sql` only.
        AbortForTermination();
      }
      disarm_activity();
      LogQueryError("extended", portal_sql, last_txn_id_, err, elapsed_ms());
      return err;
    };

    wire_detail::PacketBuffer pkt;
    pkt.Reserve(4096);
    size_t batch_rows = 0;

    auto ensure_olap_slot = [&]() -> Status {
      if (!olap_burst_guard.holds_slot() && st->executor != nullptr &&
          st->executor->is_heavy_olap() && db_ != nullptr &&
          db_->olap_gate() != nullptr) {
        auto guard_res =
            db_->olap_gate()->Acquire(st->executor->shared_exec_ctx());
        if (!guard_res.ok()) {
          return guard_res.status();
        }
        olap_burst_guard = std::move(guard_res).value();
      }
      return Status::Ok();
    };

    while (batch_rows < session_detail::kWireStreamBatchMaxRows &&
           pkt.size() < session_detail::kWireStreamBatchTargetBytes &&
           (max_rows == 0 || fetched_so_far < static_cast<uint64_t>(max_rows))) {
      if (st->chunk_cursor >= st->current_chunk.size()) {
        if (st->stream_exhausted || st->executor == nullptr) {
          st->stream_exhausted = true;
          break;
        }

        if (Status slot_st = ensure_olap_slot(); !slot_st.ok()) {
          return fail_portal_stream(slot_st);
        }

        auto pull_res = st->executor->PullNextChunk(&st->current_chunk);
        if (!pull_res.ok()) {
          return fail_portal_stream(pull_res.status());
        }

        st->chunk_cursor = 0;
        if (pull_res.value() == SourceResult::FINISHED) {
          st->stream_exhausted = true;
          break;
        }
      }

      const size_t avail = st->current_chunk.size() - st->chunk_cursor;
      size_t limit_rows =
          session_detail::kWireStreamBatchMaxRows - batch_rows;
      if (max_rows > 0) {
        const size_t rem_for_exec =
            static_cast<size_t>(static_cast<uint64_t>(max_rows) - fetched_so_far);
        limit_rows = std::min(limit_rows, rem_for_exec);
      }

      const size_t take = std::min(avail, limit_rows);
      wire_detail::AppendDataChunkRows(&pkt, st->current_chunk,
                                       st->chunk_cursor,
                                       st->chunk_cursor + take);
      st->chunk_cursor += take;
      st->total_rows_emitted += take;
      batch_rows += take;
      fetched_so_far += take;

      if (st->chunk_cursor >= st->current_chunk.size()) {
        st->current_chunk.Clear();
        st->chunk_cursor = 0;
      }
    }

    if (rows_fetched_this_execute != nullptr) {
      *rows_fetched_this_execute = fetched_so_far;
    }

    const bool hit_max_rows =
        (max_rows > 0 && fetched_so_far >= static_cast<uint64_t>(max_rows));
    const bool at_eof =
        (st->stream_exhausted && st->chunk_cursor >= st->current_chunk.size());

    if (!at_eof && !hit_max_rows) {
      // Mid-stream batch yield: return encoded wire bytes for TCP backpressure
      // while keeping `statement_timeout` armed for the next batch.
      return WireStreamBatch{.wire_bytes = pkt.TakeData(), .finished = false};
    }

    // Either EOF reached or `max_rows` satisfied: perform 1-chunk lookahead
    // when `hit_max_rows` landed on a chunk boundary to distinguish
    // `PortalSuspended` ('s') from `CommandComplete` ('C').
    bool has_more = false;
    if (st->chunk_cursor < st->current_chunk.size()) {
      has_more = true;
    } else if (!st->stream_exhausted && st->executor != nullptr) {
      if (Status slot_st = ensure_olap_slot(); !slot_st.ok()) {
        return fail_portal_stream(slot_st);
      }
      auto peek_res = st->executor->PullNextChunk(&st->current_chunk);
      if (!peek_res.ok()) {
        return fail_portal_stream(peek_res.status());
      }
      st->chunk_cursor = 0;
      if (peek_res.value() == SourceResult::FINISHED) {
        st->stream_exhausted = true;
        has_more = false;
      } else {
        has_more = (st->current_chunk.size() > 0);
      }
    }

    // Release the analytical slot immediately after chunk pulling / lookahead
    // finishes, BEFORE returning `PortalSuspended` or tearing down the stream.
    olap_burst_guard.Release();

    if (has_more) {
      wire_detail::AppendPortalSuspended(&pkt);
      LogQueryComplete("extended", portal_sql, last_txn_id_, "PORTAL SUSPENDED",
                       fetched_so_far, elapsed_ms());
      disarm_activity();
      return WireStreamBatch{
          .wire_bytes = pkt.TakeData(), .finished = true, .suspended = true};
    }

    std::vector<ColumnSchema> cols = st->columns;
    std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
    auto fin_res = FinishStreamingState(owned_st.get());
    owned_st.reset();
    if (!fin_res.ok()) {
      Status err = fin_res.status();
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.failed_status = err;
      }
      disarm_activity();
      LogQueryError("extended", portal_sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    const std::string tag = std::move(fin_res).value();
    portal.ResetMaterializedState();
    portal.materialized_result.columns = std::move(cols);
    portal.materialized_result.command_tag = tag;
    portal.executed = true;
    portal.failed_status.reset();

    wire_detail::AppendCommandComplete(&pkt, tag);
    LogQueryComplete("extended", portal_sql, last_txn_id_, tag, fetched_so_far,
                     elapsed_ms());
    disarm_activity();
    return WireStreamBatch{
        .wire_bytes = pkt.TakeData(), .finished = true, .suspended = false};
  }

  // ---------------------------------------------------------------------------
  // Materialized / Exhausted Portal Wire-Batched Fallback Path
  // ---------------------------------------------------------------------------
  wire_detail::PacketBuffer pkt;
  pkt.Reserve(256);
  size_t batch_rows = 0;
  bool at_eof = false;

  if (!portal.materialized_result.chunks.empty()) {
    // Zero-copy columnar wire batching over materialized portal chunks.
    const auto& chunks = portal.materialized_result.chunks;

    while (portal.chunk_cursor < chunks.size() &&
           batch_rows < session_detail::kWireStreamBatchMaxRows &&
           pkt.size() < session_detail::kWireStreamBatchTargetBytes &&
           (max_rows == 0 || fetched_so_far < static_cast<uint64_t>(max_rows))) {
      const DataChunk& chunk = chunks[portal.chunk_cursor];
      if (portal.row_in_chunk_cursor >= chunk.size()) {
        ++portal.chunk_cursor;
        portal.row_in_chunk_cursor = 0;
        continue;
      }

      const size_t avail = chunk.size() - portal.row_in_chunk_cursor;
      size_t limit_rows =
          session_detail::kWireStreamBatchMaxRows - batch_rows;
      if (max_rows > 0) {
        const size_t rem_for_exec = static_cast<size_t>(
            static_cast<uint64_t>(max_rows) - fetched_so_far);
        limit_rows = std::min(limit_rows, rem_for_exec);
      }

      const size_t take = std::min(avail, limit_rows);
      wire_detail::AppendDataChunkRows(
          &pkt, chunk, portal.row_in_chunk_cursor,
          portal.row_in_chunk_cursor + take,
          gucs_.effective.timezone_spec.get());

      portal.row_in_chunk_cursor += take;
      batch_rows += take;
      fetched_so_far += take;

      if (portal.row_in_chunk_cursor >= chunk.size()) {
        ++portal.chunk_cursor;
        portal.row_in_chunk_cursor = 0;
      }
    }

    while (portal.chunk_cursor < chunks.size() &&
           chunks[portal.chunk_cursor].size() == 0) {
      ++portal.chunk_cursor;
    }
    at_eof = (portal.chunk_cursor >= chunks.size());
  } else {
    const auto& all_rows = portal.materialized_result.rows;
    const size_t total = all_rows.size();

    while (portal.row_cursor < total &&
           batch_rows < session_detail::kWireStreamBatchMaxRows &&
           pkt.size() < session_detail::kWireStreamBatchTargetBytes &&
           (max_rows == 0 || fetched_so_far < static_cast<uint64_t>(max_rows))) {
      wire_detail::AppendDataRow(&pkt, all_rows[portal.row_cursor],
                                 gucs_.effective.timezone_spec.get());
      ++portal.row_cursor;
      ++batch_rows;
      ++fetched_so_far;
    }

    at_eof = (portal.row_cursor >= total);
  }

  if (rows_fetched_this_execute != nullptr) {
    *rows_fetched_this_execute = fetched_so_far;
  }

  const bool hit_max_rows =
      (max_rows > 0 && fetched_so_far >= static_cast<uint64_t>(max_rows));

  if (!at_eof && !hit_max_rows) {
    return WireStreamBatch{.wire_bytes = pkt.TakeData(), .finished = false};
  }

  if (!at_eof) {
    wire_detail::AppendPortalSuspended(&pkt);
    disarm_activity();
    return WireStreamBatch{
        .wire_bytes = pkt.TakeData(), .finished = true, .suspended = true};
  }

  const std::string tag = portal.materialized_result.command_tag;
  // Release resident chunks & `MemoryTracker` immediately on EOF while keeping
  // `columns` + `command_tag` so subsequent re-executions return 0 rows + tag.
  portal.ReleaseMaterializedPayload();

  wire_detail::AppendCommandComplete(&pkt, tag);
  disarm_activity();
  return WireStreamBatch{
      .wire_bytes = pkt.TakeData(), .finished = true, .suspended = false};
}

void Session::AbortActivePortalExecute(const std::string& portal_name) noexcept {
  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    if (it->second.stream != nullptr) {
      std::unique_ptr<StreamingQueryState> owned_st =
          std::move(it->second.stream);
      AbortStreamingState(owned_st.get(), /*fail_in_txn=*/false);
      owned_st.reset();
      it->second.ResetMaterializedState();
      it->second.failed_status = Status::Error(
          SqlState::QUERY_CANCELED, "portal execution aborted");
    }
  }
  if (active_portal_exec_armed_) {
    EndStreamingStatementActivity();
    active_portal_exec_armed_ = false;
  }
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

  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    Status close_st = CloseOrAbortPortalStream(&it->second);
    portals_.erase(it);
    if (!close_st.ok()) {
      return FailInTxn(std::move(close_st));
    }
  }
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

    stats.psp_enabled_for_stmt =
        cache->psp_profile_computed && cache->psp_profile.is_sensitive;
    stats.psp_variant_count = cache->psp_variants.size();
    stats.psp_cache_hits = cache->total_psp_hits;
    stats.psp_cache_misses = cache->total_psp_misses;
    stats.parse_bind_reuses = cache->total_parse_bind_reuses;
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
