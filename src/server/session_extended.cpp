// =============================================================================
// server/session_extended.cpp — PostgreSQL v3 Extended Query Protocol Handlers
// =============================================================================
//
// Implements `Session`'s stateful PostgreSQL v3 Extended Query operations
// (keeping Simple Query execution and txn state transitions in `session.cpp`,
// GUCs in `guc_registry.cpp` / `session_config.hpp`, and DDL/`ANALYZE`/`EXPLAIN`
// in `session_utility.cpp`):
//   - `Parse`: parses SQL, rejects multi-command strings (`42601`), builds an
//     explicit `CatalogView` bound to `active_txn_` when `IN_TXN`, acquires
//     transient `SHARE` MDL
//     (never `EXCLUSIVE` at prepare time, and never leaking locks across
//     `Parse` return), binds with parameter type OID hints
//     (`Binder::BindWithParams`), and records prepared statement metadata.
//   - `BindWithDecoder` / `BindValues` / `BindText`: protocol-agnostic portal
//     binding invoking a caller-supplied decoder (e.g., PG v3
//     `wire_detail::DecodeBindParams` in `PgConnection`) with the session's
//     effective `TimeZoneSpec*`, then snapshotting SQL/metadata into a `Portal`.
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
#include "common/base/scope_exit.hpp"
#include "common/obs/logging.hpp"
#include "execution/exec_context.hpp"
#include "execution/tuple_utils.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

LogicalType ResolvePgParamOid(const CatalogView& catalog, uint32_t oid) {
  LogicalType t = LogicalType::FromPgOid(oid);
  if (t.id == TypeId::INVALID && catalog && oid >= Catalog::kFirstUserTypeId) {
    auto res = catalog.GetCompositeTypeByOid(oid);
    if (res.ok() && res.value() != nullptr) {
      return res.value()->ToLogicalType();
    }
  }
  return t;
}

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

void Session::RemovePreparedFromPlanCacheLru(
    PreparedStatement* entry) noexcept {
  if (entry == nullptr || !entry->in_plan_cache_lru) {
    return;
  }
  plan_cache_bytes_ -= std::min(plan_cache_bytes_, entry->cached_plan_bytes);
  plan_cache_lru_.erase(entry->plan_cache_lru_it);
  entry->in_plan_cache_lru = false;
  entry->cached_plan_bytes = 0;
}

void Session::ErasePreparedStatement(const std::string& stmt_name) noexcept {
  if (auto it = prepared_statements_.find(stmt_name);
      it != prepared_statements_.end()) {
    RemovePreparedFromPlanCacheLru(&it->second);
    prepared_statements_.erase(it);
  }
}

void Session::EvictPlanCacheLruIfNeeded(
    std::string_view protect_stmt_name) noexcept {
  const uint32_t max_plans =
      (db_ != nullptr) ? db_->config().max_cached_plans_per_session : 256u;
  const uint64_t max_bytes =
      (db_ != nullptr) ? db_->config().max_plan_cache_bytes_per_session
                       : (8ULL * 1024ULL * 1024ULL);

  while (!plan_cache_lru_.empty()) {
    const bool over_count =
        (max_plans > 0 && plan_cache_lru_.size() > max_plans);
    const bool over_bytes = (max_bytes > 0 && plan_cache_bytes_ > max_bytes);
    if (!over_count && !over_bytes) {
      break;
    }

    const std::string victim_name = plan_cache_lru_.back();
    if (victim_name == protect_stmt_name && plan_cache_lru_.size() == 1) {
      break;
    }

    if (auto it = prepared_statements_.find(victim_name);
        it != prepared_statements_.end()) {
      RemovePreparedFromPlanCacheLru(&it->second);
      if (it->second.plan_cache != nullptr) {
        it->second.plan_cache->EvictCachedPlans();
      }
    } else {
      plan_cache_lru_.pop_back();
    }

    RSQL_LOG(OPTIMIZER, DEBUG, "session_plan_cache_lru_evicted",
             KV("stmt", victim_name),
             KV("cached_plans", plan_cache_lru_.size()),
             KV("cached_bytes", plan_cache_bytes_),
             KV("over_count", over_count), KV("over_bytes", over_bytes));
  }
}

void Session::SyncPreparedPlanCacheLru(const std::string& stmt_name,
                                       bool move_to_front) {
  auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return;
  }

  PreparedStatement& entry = it->second;
  if (entry.plan_cache == nullptr || !entry.plan_cache->HasCachedPayloads()) {
    RemovePreparedFromPlanCacheLru(&entry);
    return;
  }

  const uint64_t new_bytes = entry.plan_cache->EstimatedBytes();
  if (entry.in_plan_cache_lru) {
    plan_cache_bytes_ -= std::min(plan_cache_bytes_, entry.cached_plan_bytes);
    entry.cached_plan_bytes = new_bytes;
    plan_cache_bytes_ += new_bytes;
    if (move_to_front) {
      plan_cache_lru_.splice(plan_cache_lru_.begin(), plan_cache_lru_,
                             entry.plan_cache_lru_it);
    }
  } else {
    plan_cache_lru_.push_front(stmt_name);
    entry.plan_cache_lru_it = plan_cache_lru_.begin();
    entry.in_plan_cache_lru = true;
    entry.cached_plan_bytes = new_bytes;
    plan_cache_bytes_ += new_bytes;
  }

  EvictPlanCacheLruIfNeeded(stmt_name);
}

Status Session::Parse(const std::string& stmt_name, std::string_view sql,
                      const std::vector<uint32_t>& param_oids) {
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(active_query_id_));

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
    return fail(
        Status::Error(SqlState::INTERNAL_ERROR,
                      "Session::Parse called on uninitialized Database"));
  }

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return fail(std::move(alive_st));
  }

  // Arm statement timeout & `pg_stat_activity` state around `Parse` so
  // transient `SHARE` MDL acquisition wakes promptly on timeout/cancel/terminate.
  ScopedStatementActivity stmt_guard(this, sql);

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    // Do not clobber a previously active unnamed statement when `25P02`
    // rejects a command in an already-aborted transaction block.
    if (stmt_name.empty() &&
        err.sql_state() != SqlState::IN_FAILED_SQL_TRANSACTION) {
      ErasePreparedStatement("");
    }
    return fail(std::move(err));
  }

  auto& stmts = parsed_res.value();
  if (stmts.size() > 1) {
    if (stmt_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      ErasePreparedStatement("");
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
    ErasePreparedStatement("");
  }

  // Named statements cannot be silently overwritten without Close ('C').
  if (!stmt_name.empty() && prepared_statements_.contains(stmt_name)) {
    return fail(FailInTxn(
        Status::Errorf(SqlState::DUPLICATE_PREPARED_STATEMENT,
                       "prepared statement \"{}\" already exists", stmt_name)));
  }

  const bool parse_use_latest =
      active_txn_ != nullptr &&
      active_txn_->isolation_level() == IsolationLevel::READ_COMMITTED;
  const CatalogView parse_cat_view =
      parse_use_latest
          ? MakeCatalogView(active_txn_.get()).WithLatestCommitted()
          : MakeCatalogView(active_txn_.get());
  std::vector<LogicalType> param_hints;
  param_hints.reserve(param_oids.size());
  for (size_t i = 0; i < param_oids.size(); ++i) {
    const LogicalType t = ResolvePgParamOid(parse_cat_view, param_oids[i]);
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
    return fail(FailInTxn(
        Status::Error(SqlState::INTERNAL_ERROR,
                      "Session::Parse encountered null parsed statement")));
  }

  // Snapshot the parsed immutable AST and allocate a fresh `PlanCacheState`
  // immediately BEFORE any early-return branch (`SET_GUC`, `SHOW_GUC`,
  // `ALTER_TABLE`, `CREATE_TABLE_AS`) so every non-empty `PreparedStatement`
  // carries a non-null `parsed_ast` and `ExecutePortal` never re-parses SQL.
  entry.parsed_ast = std::shared_ptr<const ast::Statement>(std::move(stmts[0]));
  entry.plan_cache = std::make_shared<PlanCacheState>();

  if (entry.parsed_ast->kind == ast::StmtKind::SET_GUC ||
      entry.parsed_ast->kind == ast::StmtKind::SHOW_GUC ||
      entry.parsed_ast->kind == ast::StmtKind::LISTEN ||
      entry.parsed_ast->kind == ast::StmtKind::UNLISTEN ||
      entry.parsed_ast->kind == ast::StmtKind::NOTIFY ||
      entry.parsed_ast->kind == ast::StmtKind::COPY ||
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

  TxnManager* txn_mgr = db_->txn_manager();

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

  if (Status mdl_st = AcquireStatementMdl(
          mdl_owner_id, *entry.parsed_ast,
          BuildMdlExecContext(active_txn_.get(), parse_use_latest),
          /*force_share=*/true);
      !mdl_st.ok()) {
    if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    return fail(FailInTxn(std::move(mdl_st)));
  }

  std::vector<LogicalType> resolved_params;
  auto bound_res = Binder::BindWithParams(*entry.parsed_ast, parse_cat_view,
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
  // reuse on run #1 / one-shot unnamed statements, skipping redundant
  // `Binder::BindWithParams` when per-table dependencies / `search_path` /
  // `timezone` / `param_types` remain unchanged and no overlay is active.
  const bool bind_cacheable =
      (bound.kind == BoundStmtKind::SELECT ||
       bound.kind == BoundStmtKind::INSERT ||
       bound.kind == BoundStmtKind::UPDATE ||
       bound.kind == BoundStmtKind::DELETE) &&
      (active_txn_ == nullptr || (!active_txn_->HasMetaWrites() &&
                                  !parse_cat_view.IsHistoricalSnapshot()));
  if (bind_cacheable && entry.plan_cache != nullptr) {
    PlanDependencySet bind_deps = PlanCacheManager::BuildPlanDependencySet(
        *entry.parsed_ast, bound_res.value().get(), parse_cat_view);
    entry.plan_cache->cached_parse_bind = PlanCacheState::CachedParseBind{
        std::move(bound_res).value(), std::move(bind_deps),
        config_.effective().search_path, config_.effective().timezone,
        entry.param_types};
  }

  ErasePreparedStatement(stmt_name);
  prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
  SyncPreparedPlanCacheLru(stmt_name, /*move_to_front=*/true);
  return Status::Ok();
}

Status Session::BindWithDecoder(const std::string& portal_name,
                                const std::string& stmt_name,
                                const BindParamDecoder& decode_fn) {
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(active_query_id_));

  const uint64_t txn_id = active_txn_ ? active_txn_->txn_id() : 0;

  auto fail = [&](std::string_view sql_ctx, Status st) {
    LogQueryError("extended_bind", sql_ctx, txn_id, st, 0.0);
    return st;
  };

  if (db_ == nullptr) {
    return fail(
        stmt_name,
        Status::Error(
            SqlState::INTERNAL_ERROR,
            "Session::BindWithDecoder called on uninitialized Database"));
  }

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return fail(stmt_name, std::move(alive_st));
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto stmt_it = prepared_statements_.find(stmt_name);
  if (stmt_it == prepared_statements_.end()) {
    if (portal_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      if (auto old_it = portals_.find(""); old_it != portals_.end()) {
        (void)CloseOrAbortPortalStream(&old_it->second);
        // Use key-based erase: `CloseOrAbortPortalStream` may trigger
        // `AbortForTermination()` on `57P01`, which clears `portals_` and
        // invalidates `old_it`.
        portals_.erase("");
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
    return fail(
        stmt.sql,
        Status::Error(SqlState::IN_FAILED_SQL_TRANSACTION,
                      "current transaction is aborted, commands ignored until "
                      "end of transaction block"));
  }

  // Cleanly close or abort any existing portal being overwritten (unnamed `""`
  // or a re-bound named portal) strictly BEFORE erasing it so no live
  // `TxnIterator` or auto-commit `owned_txn` is abandoned silently.
  if (auto old_it = portals_.find(portal_name); old_it != portals_.end()) {
    Status close_st = CloseOrAbortPortalStream(&old_it->second);
    // Key-based erase avoids iterator invalidation if `ADMIN_SHUTDOWN` cleared
    // `portals_` inside `CloseOrAbortPortalStream`.
    portals_.erase(portal_name);
    if (!close_st.ok()) {
      return fail(stmt.sql, FailInTxn(std::move(close_st)));
    }
  }

  if (!decode_fn) {
    return fail(stmt.sql,
                FailInTxn(Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Session::BindWithDecoder called with empty decoder")));
  }

  auto decoded_res = decode_fn(stmt.param_types, stmt.columns.size(),
                               config_.effective().timezone_spec.get());
  if (!decoded_res.ok()) {
    return fail(stmt.sql, FailInTxn(decoded_res.status()));
  }

  std::vector<Value> bound_params = std::move(decoded_res).value();
  if (bound_params.size() != stmt.param_types.size()) {
    return fail(
        stmt.sql,
        FailInTxn(Status::Errorf(
            SqlState::PROTOCOL_VIOLATION,
            "bind supplies {} parameters, but prepared statement \"{}\" "
            "requires {}",
            bound_params.size(), stmt_name, stmt.param_types.size())));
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

Status Session::BindValues(const std::string& portal_name,
                           const std::string& stmt_name,
                           std::vector<Value> bound_params) {
  return BindWithDecoder(
      portal_name, stmt_name,
      [&bound_params, &stmt_name](
          std::span<const LogicalType> param_types,
          size_t /*result_column_count*/,
          const TimeZoneSpec* /*tz*/) -> Result<std::vector<Value>> {
        if (bound_params.size() != param_types.size()) {
          return Status::Errorf(
              SqlState::PROTOCOL_VIOLATION,
              "bind supplies {} parameters, but prepared statement \"{}\" "
              "requires {}",
              bound_params.size(), stmt_name, param_types.size());
        }

        for (size_t i = 0; i < bound_params.size(); ++i) {
          if (bound_params[i].IsNull()) {
            bound_params[i] = Value::Null(param_types[i]);
            continue;
          }
          if (param_types[i].id != TypeId::SQL_NULL &&
              bound_params[i].Type() != param_types[i]) {
            return Status::Errorf(
                SqlState::DATATYPE_MISMATCH,
                "parameter ${} type mismatch: expected {}, got {}", i + 1,
                param_types[i].Name(), bound_params[i].Type().Name());
          }
        }
        return std::move(bound_params);
      });
}

Status Session::BindText(
    const std::string& portal_name, const std::string& stmt_name,
    const std::vector<std::optional<std::string>>& text_params) {
  return BindWithDecoder(
      portal_name, stmt_name,
      [&text_params, &stmt_name](
          std::span<const LogicalType> param_types,
          size_t /*result_column_count*/,
          const TimeZoneSpec* tz) -> Result<std::vector<Value>> {
        if (text_params.size() != param_types.size()) {
          return Status::Errorf(
              SqlState::PROTOCOL_VIOLATION,
              "bind supplies {} parameters, but prepared statement \"{}\" "
              "requires {}",
              text_params.size(), stmt_name, param_types.size());
        }

        std::vector<Value> out;
        out.reserve(text_params.size());
        for (size_t i = 0; i < text_params.size(); ++i) {
          if (!text_params[i].has_value()) {
            out.push_back(Value::Null(param_types[i]));
            continue;
          }
          auto parsed =
              Value::ParseFromText(param_types[i], *text_params[i], tz);
          if (!parsed.ok()) {
            return parsed.status();
          }
          out.push_back(std::move(parsed).value());
        }
        return out;
      });
}

Result<StatementDescription> Session::DescribeStatement(
    const std::string& stmt_name) {
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(active_query_id_));

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("extended_describe", stmt_name,
                  active_txn_ ? active_txn_->txn_id() : 0, alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    Status err = FailInTxn(
        Status::Errorf(SqlState::INVALID_SQL_STATEMENT_NAME,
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
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(active_query_id_));

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("extended_describe", portal_name,
                  active_txn_ ? active_txn_->txn_id() : 0, alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    Status err =
        FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                 "cursor \"{}\" does not exist", portal_name));
    LogQueryError("extended_describe", portal_name,
                  active_txn_ ? active_txn_->txn_id() : 0, err, 0.0);
    return err;
  }

  StatementDescription desc;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

namespace {

// Converts legacy row-major non-streaming results (`SHOW` / `EXPLAIN`) into
// owned columnar `DataChunk`s so `Portal` materialization stays 100%
// `DataChunk`-only with zero dual `chunks` vs `rows` cursor logic.
std::vector<DataChunk> MaterializeRowsToChunks(
    const std::vector<ColumnSchema>& columns,
    const std::vector<std::vector<Value>>& rows) {
  if (rows.empty()) {
    return {};
  }

  std::vector<LogicalType> col_types;
  col_types.reserve(columns.size());
  for (const ColumnSchema& col : columns) {
    col_types.push_back(col.type);
  }

  std::vector<DataChunk> chunks;
  size_t offset = 0;
  while (offset < rows.size()) {
    const size_t batch =
        std::min<size_t>(kStandardVectorSize, rows.size() - offset);
    DataChunk chunk;
    chunk.Initialize(col_types, batch);
    for (size_t r = 0; r < batch; ++r) {
      const auto& row = rows[offset + r];
      for (size_t c = 0; c < col_types.size() && c < row.size(); ++c) {
        chunk.data(c).SetValue(r, row[c]);
      }
    }
    chunk.SetCardinality(batch);
    chunks.push_back(std::move(chunk));
    offset += batch;
  }
  return chunks;
}

// Protocol-agnostic `ResultBatchSink` that materializes boxed `Value` rows for
// embedded C++ `Session::ExecutePortal` callers without yielding mid-batch.
class RowMaterializingSink final : public ResultBatchSink {
 public:
  explicit RowMaterializingSink(PortalExecuteResult* out) noexcept
      : out_(out) {}

  void ConsumeChunkSlice(const DataChunk& chunk, size_t start_row,
                         size_t row_count,
                         const TimeZoneSpec* /*tz*/) override {
    out_->rows.reserve(out_->rows.size() + row_count);
    for (size_t i = 0; i < row_count; ++i) {
      out_->rows.push_back(ExtractChunkRow(chunk, start_row + i, {}));
    }
  }

  void ConsumeSingleRow(std::span<const Value> row,
                        const TimeZoneSpec* /*tz*/) override {
    out_->rows.emplace_back(row.begin(), row.end());
  }

  void OnCommandComplete(std::string_view command_tag) override {
    out_->command_tag.assign(command_tag.data(), command_tag.size());
  }

 private:
  PortalExecuteResult* out_ = nullptr;
};

}  // namespace

Result<PortalExecuteResult> Session::ExecutePortal(
    const std::string& portal_name, uint32_t max_rows) {
  PortalExecuteResult out;
  RowMaterializingSink sink(&out);
  uint64_t rows_fetched = 0;

  auto status_res =
      ExecutePortalWithSink(portal_name, max_rows, /*is_first_batch=*/true,
                            &rows_fetched, sink, &out.columns);
  if (!status_res.ok()) {
    return status_res.status();
  }

  const StreamBatchStatus& status = status_res.value();
  out.suspended = status.suspended;
  out.empty_query = status.empty_query;
  return out;
}

Result<StreamBatchStatus> Session::ExecutePortalBatch(
    const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
    uint64_t* rows_fetched_this_execute, ResultBatchSink& sink) {
  return ExecutePortalWithSink(portal_name, max_rows, is_first_batch,
                               rows_fetched_this_execute, sink,
                               /*out_columns=*/nullptr);
}

Result<StreamBatchStatus> Session::ExecutePortalWithSink(
    const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
    uint64_t* rows_fetched_this_execute, ResultBatchSink& sink,
    std::vector<ColumnSchema>* out_columns) {
  if (is_first_batch || active_query_id_ == 0) {
    active_query_id_ = NextQueryId();
  }
  ScopedLogContext log_ctx_guard(MakeLogContext(
      active_query_id_, WorkloadTierName(PortalWorkloadTier(portal_name))));

  const uint64_t current_txn_id = active_txn_ ? active_txn_->txn_id() : 0;

  auto elapsed_ms = [this]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() -
               active_portal_exec_started_at_)
        .count();
  };

  auto disarm_activity = [this]() noexcept {
    if (active_portal_exec_armed_) {
      EndStreamingStatementActivity();
      active_portal_exec_armed_ = false;
    } else {
      OnNonQueryProtocolStepEnd();
    }
  };

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    Status err = Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecutePortalBatch called on uninitialized Database");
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
    Status err =
        FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                 "cursor \"{}\" does not exist", portal_name));
    disarm_activity();
    LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }
  Portal& portal = it->second;

  if (portal.is_empty) {
    portal.executed = true;
    disarm_activity();
    return StreamBatchStatus{.finished = true, .empty_query = true};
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

    // Copy immutable handles locally BEFORE execution because `COMMIT` /
    // `ROLLBACK` clears `portals_` and `ROLLBACK TO SAVEPOINT` can erase this
    // portal if bound after the target savepoint — touching `portal` afterwards
    // would be UAF.
    const std::string& sql = portal_sql;
    const std::string stmt_name_snapshot = portal.stmt_name;
    const std::shared_ptr<const ast::Statement> parsed_ast = portal.parsed_ast;
    const std::shared_ptr<PlanCacheState> plan_cache = portal.plan_cache;
    const std::vector<LogicalType> param_types = portal.param_types;
    const std::vector<Value> bound_params = portal.bound_params;
    const bool is_txn_end = portal.is_txn_end;
    const bool is_rollback_to_savepoint = portal.is_rollback_to_savepoint;

    // Keep per-session plan-cache LRU accounting synchronized after execution
    // (checking `PlanCacheState` pointer identity so a closed-and-reprepared
    // statement sharing `stmt_name_snapshot` is never confused with an older
    // portal).
    ScopeExit sync_lru_guard{[this, &stmt_name_snapshot, &plan_cache]() {
      if (plan_cache == nullptr) {
        return;
      }
      auto stmt_it = prepared_statements_.find(stmt_name_snapshot);
      if (stmt_it != prepared_statements_.end() &&
          stmt_it->second.plan_cache == plan_cache) {
        SyncPreparedPlanCacheLru(stmt_name_snapshot, /*move_to_front=*/true);
      }
    }};

    if (parsed_ast == nullptr) {
      Status err = FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecutePortalBatch encountered null prepared AST"));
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
    uint64_t point_rows = 0;
    std::vector<ColumnSchema> point_cols;
    std::string point_tag;
    PointDirectSink point_direct{
        .sink = &sink,
        .rows_fetched_out = &point_rows,
        .columns_out = &point_cols,
        .command_tag_out = &point_tag,
        .executed = false,
    };
    auto open_res = OpenStreamingQuery(
        *parsed_ast, sql, &param_types, &bound_params, plan_cache.get(),
        &is_streamable, &non_streaming, &point_direct);
    if (!open_res.ok()) {
      disarm_activity();
      LogQueryError("extended", sql, last_txn_id_, open_res.status(),
                    elapsed_ms());
      return open_res.status();
    }

    // Zero-pipeline `PointPlan` fast path already committed its transaction
    // scope and emitted directly into `sink` (0 or 1 rows + `CommandComplete`),
    // finishing in 1 step for any `max_rows >= 0` with zero `StreamingQueryState`
    // or `DataChunk` allocation.
    if (point_direct.executed) {
      if (rows_fetched_this_execute != nullptr) {
        *rows_fetched_this_execute = point_rows;
      }
      if (out_columns != nullptr) {
        *out_columns = point_cols;
      }
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.columns = point_cols;
        live->second.materialized_columns = std::move(point_cols);
        live->second.materialized_command_tag = point_tag;
        live->second.executed = true;
        live->second.failed_status.reset();
      }
      LogQueryComplete("extended", sql, last_txn_id_, point_tag, point_rows,
                       elapsed_ms());
      disarm_activity();
      return StreamBatchStatus{.finished = true, .suspended = false};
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
            surviving->second.materialized_command_tag = tag;
          }
        }

        sink.OnCommandComplete(tag);
        disarm_activity();
        return StreamBatchStatus{.finished = true};
      }

      // Normalize all non-streaming portal payloads (`SHOW`, `EXPLAIN`, etc.)
      // into owned columnar `DataChunk`s tracked by `materialized_pool`.
      portal.ResetMaterializedState();
      std::vector<DataChunk> mat_chunks =
          !non_streaming.chunks.empty()
              ? std::move(non_streaming.chunks)
              : MaterializeRowsToChunks(non_streaming.columns,
                                        non_streaming.rows);
      uint64_t mat_bytes = 0;
      for (const DataChunk& c : mat_chunks) {
        mat_bytes += EstimateChunkMemoryBytes(c);
      }
      if (mat_bytes > 0 && db_ != nullptr && db_->memory_pool() != nullptr) {
        auto mat_qp = std::make_shared<QueryMemoryPool>(
            db_->memory_pool(), MemoryClass::OLTP_SHIELDED);
        auto mat_pool = std::make_unique<OperatorMemoryPool>(
            mat_qp, /*work_mem_bytes=*/0, /*is_spillable=*/false);
        if (!mat_pool->TryReserveNonSpillable(mat_bytes)) {
          Status err = FailInTxn(Status::Error(
              SqlState::OUT_OF_MEMORY,
              "materialized portal buffer exceeded max_query_memory_bytes"));
          portal.failed_status = err;
          disarm_activity();
          LogQueryError("extended", sql, last_txn_id_, err, elapsed_ms());
          return err;
        }
        portal.materialized_query_pool = std::move(mat_qp);
        portal.materialized_pool = std::move(mat_pool);
      }
      portal.materialized_columns = std::move(non_streaming.columns);
      portal.materialized_chunks = std::move(mat_chunks);
      portal.materialized_command_tag = std::move(non_streaming.command_tag);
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
  // Live Streaming Portal Path (`portal.stream != nullptr`)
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
    if (out_columns != nullptr) {
      *out_columns = st->columns;
    }

    auto fail_portal_stream = [&](Status err) -> Status {
      std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
      AbortStreamingState(owned_st.get(),
                          /*fail_in_txn=*/!owned_st->is_idle_autocommit());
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

    auto pull_res = PullStreamingBatch(st, max_rows, /*is_portal=*/true,
                                       &fetched_so_far, sink);
    if (!pull_res.ok()) {
      return fail_portal_stream(pull_res.status());
    }

    if (rows_fetched_this_execute != nullptr) {
      *rows_fetched_this_execute = fetched_so_far;
    }

    if (pull_res.value() == StreamPullOutcome::YIELD_BATCH) {
      // Mid-stream batch yield: return control to caller for backpressure
      // while keeping `statement_timeout` armed for the next batch.
      return StreamBatchStatus{.finished = false};
    }

    if (pull_res.value() == StreamPullOutcome::PORTAL_SUSPENDED) {
      sink.OnPortalSuspended();
      LogQueryComplete("extended", portal_sql, last_txn_id_, "PORTAL SUSPENDED",
                       fetched_so_far, elapsed_ms());
      disarm_activity();
      return StreamBatchStatus{.finished = true, .suspended = true};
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
    portal.materialized_columns = std::move(cols);
    portal.materialized_command_tag = tag;
    portal.executed = true;
    portal.failed_status.reset();

    sink.OnCommandComplete(tag);
    LogQueryComplete("extended", portal_sql, last_txn_id_, tag, fetched_so_far,
                     elapsed_ms());
    disarm_activity();
    return StreamBatchStatus{.finished = true, .suspended = false};
  }

  // ---------------------------------------------------------------------------
  // Materialized / Exhausted Portal Path (`DataChunk`-Only)
  // ---------------------------------------------------------------------------
  if (out_columns != nullptr) {
    *out_columns = portal.materialized_columns;
  }

  const auto& chunks = portal.materialized_chunks;
  const TimeZoneSpec* const tz = config_.effective().timezone_spec.get();

  while (portal.chunk_cursor < chunks.size() && !sink.ShouldYieldBatch() &&
         (max_rows == 0 || fetched_so_far < static_cast<uint64_t>(max_rows))) {
    const DataChunk& chunk = chunks[portal.chunk_cursor];
    if (portal.row_in_chunk_cursor >= chunk.size()) {
      ++portal.chunk_cursor;
      portal.row_in_chunk_cursor = 0;
      continue;
    }

    const size_t avail = chunk.size() - portal.row_in_chunk_cursor;
    size_t limit_rows = std::min(avail, sink.MaxRowsRemaining());
    if (max_rows > 0) {
      const size_t rem_for_exec =
          static_cast<size_t>(static_cast<uint64_t>(max_rows) - fetched_so_far);
      limit_rows = std::min(limit_rows, rem_for_exec);
    }
    if (limit_rows == 0) {
      break;
    }

    sink.ConsumeChunkSlice(chunk, portal.row_in_chunk_cursor, limit_rows, tz);
    portal.row_in_chunk_cursor += limit_rows;
    fetched_so_far += limit_rows;

    if (portal.row_in_chunk_cursor >= chunk.size()) {
      ++portal.chunk_cursor;
      portal.row_in_chunk_cursor = 0;
    }
  }

  while (portal.chunk_cursor < chunks.size() &&
         chunks[portal.chunk_cursor].size() == 0) {
    ++portal.chunk_cursor;
  }

  if (rows_fetched_this_execute != nullptr) {
    *rows_fetched_this_execute = fetched_so_far;
  }

  const bool at_eof = (portal.chunk_cursor >= chunks.size());
  const bool hit_max_rows =
      (max_rows > 0 && fetched_so_far >= static_cast<uint64_t>(max_rows));

  if (!at_eof && !hit_max_rows) {
    return StreamBatchStatus{.finished = false};
  }

  if (!at_eof) {
    sink.OnPortalSuspended();
    disarm_activity();
    return StreamBatchStatus{.finished = true, .suspended = true};
  }

  const std::string tag = portal.materialized_command_tag;
  // Release resident chunks & `OperatorMemoryPool` immediately on EOF while
  // keeping `materialized_columns` + `materialized_command_tag` so subsequent
  // re-executions return 0 rows + tag.
  portal.ReleaseMaterializedPayload();

  sink.OnCommandComplete(tag);
  disarm_activity();
  return StreamBatchStatus{.finished = true, .suspended = false};
}

void Session::AbortActivePortalExecute(
    const std::string& portal_name) noexcept {
  if (!active_copy_from_simple_stream_ &&
      active_copy_portal_name_ == portal_name) {
    AbortActiveCopy(/*fail_in_txn=*/false);
  }
  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    if (it->second.stream != nullptr) {
      std::unique_ptr<StreamingQueryState> owned_st =
          std::move(it->second.stream);
      AbortStreamingState(owned_st.get(), /*fail_in_txn=*/false);
      owned_st.reset();
      it->second.ResetMaterializedState();
      it->second.failed_status =
          Status::Error(SqlState::QUERY_CANCELED, "portal execution aborted");
    }
  }
  if (active_portal_exec_armed_) {
    EndStreamingStatementActivity();
    active_portal_exec_armed_ = false;
  }
}

bool Session::IsPreparedStatementCopy(std::string_view stmt_name) const {
  auto it = prepared_statements_.find(std::string(stmt_name));
  if (it == prepared_statements_.end()) {
    return false;
  }
  return !it->second.is_empty && it->second.parsed_ast != nullptr &&
         it->second.parsed_ast->kind == ast::StmtKind::COPY;
}

bool Session::IsPortalCopy(std::string_view portal_name) const {
  auto it = portals_.find(std::string(portal_name));
  if (it == portals_.end() || it->second.is_empty || it->second.executed ||
      it->second.parsed_ast == nullptr ||
      it->second.parsed_ast->kind != ast::StmtKind::COPY) {
    return false;
  }
  const auto& copy_stmt =
      static_cast<const ast::CopyStmt&>(*it->second.parsed_ast);
  return !copy_stmt.filename.has_value();
}

Result<copy::CopyStartInfo> Session::StartPortalCopy(
    const std::string& portal_name) {
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(active_query_id_));

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return alive_st;
  }

  auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    return FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                    "portal \"{}\" does not exist",
                                    portal_name));
  }

  Portal& portal = it->second;
  if (portal.is_empty || portal.parsed_ast == nullptr ||
      portal.parsed_ast->kind != ast::StmtKind::COPY) {
    return FailInTxn(Status::Error(SqlState::PROTOCOL_VIOLATION,
                                   "portal is not a COPY statement"));
  }

  if (txn_state_ == TxnState::FAILED_TXN) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  const auto& copy_stmt = static_cast<const ast::CopyStmt&>(*portal.parsed_ast);
  const std::string sql = portal.sql;
  const auto started_at = std::chrono::steady_clock::now();

  BeginStreamingStatementActivity(sql);
  active_portal_exec_armed_ = true;

  copy::CopyStartInfo info;
  if (copy_stmt.is_from) {
    auto open_res =
        copy::CopyInSession::Open(this, copy_stmt, /*allow_wire_stdin=*/true);
    if (!open_res.ok()) {
      EndStreamingStatementActivity();
      active_portal_exec_armed_ = false;
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started_at)
                            .count();
      LogQueryError("extended", sql, last_txn_id_, open_res.status(), ms);
      return open_res.status();
    }
    info = open_res.value()->StartInfo();
    active_copy_in_ = std::move(open_res).value();
  } else {
    auto open_res =
        copy::CopyOutSession::Open(this, copy_stmt, /*allow_wire_stdout=*/true);
    if (!open_res.ok()) {
      EndStreamingStatementActivity();
      active_portal_exec_armed_ = false;
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started_at)
                            .count();
      LogQueryError("extended", sql, last_txn_id_, open_res.status(), ms);
      return open_res.status();
    }
    info = open_res.value()->StartInfo();
    active_copy_out_ = std::move(open_res).value();
  }

  active_copy_from_simple_stream_ = false;
  active_copy_sql_ = sql;
  active_copy_portal_name_ = portal_name;
  active_copy_started_at_ = started_at;
  portal.executed = true;
  return info;
}

Status Session::CloseStatement(const std::string& stmt_name) {
  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return alive_st;
  }
  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};
  ErasePreparedStatement(stmt_name);
  return Status::Ok();
}

Status Session::ClosePortal(const std::string& portal_name) {
  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return alive_st;
  }
  ScopeExit refresh_guard{[this]() { OnNonQueryProtocolStepEnd(); }};

  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    Status close_st = CloseOrAbortPortalStream(&it->second);
    // Key-based erase avoids iterator invalidation if `ADMIN_SHUTDOWN` cleared
    // `portals_` inside `CloseOrAbortPortalStream`.
    portals_.erase(portal_name);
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
      stats.avg_custom_cost = cache->total_custom_cost /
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
    stats.point_plan_executions = cache->total_point_plan_executions;
    stats.mdl_cache_hits = cache->total_mdl_cache_hits;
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
