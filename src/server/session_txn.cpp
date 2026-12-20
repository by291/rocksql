// =============================================================================
// server/session_txn.cpp — Explicit Transaction, MDL & Savepoint Controller
// =============================================================================
//
// Implements `SessionTxnController`:
//   - PostgreSQL transaction block state machine (`IDLE` / `IN_TXN` /
//     `FAILED_TXN`) and `ReadyForQuery` status reporting,
//   - Lock-free admin SELECT classification (zero-MDL & `DEFERRABLE` bypass)
//     and `READ ONLY` transaction write rejection (`25006`),
//   - Statement & post-bind sequence MDL coordination via
//     `MetadataLockPlanner`,
//   - `SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot negotiation,
//   - Explicit `BEGIN` / `COMMIT` / `ROLLBACK` / `AND CHAIN` / `SAVEPOINT` /
//     `RELEASE SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `SET TRANSACTION`,
//   - Deterministic reverse-order teardown (`copy_coord_` -> `simple_stream_`
//     -> streaming `portals_` -> `active_txn_`), idle-in-transaction timeout,
//     and administrator termination cleanup (`57P01`).
// =============================================================================

#include "server/session_txn.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "function/function_registry.hpp"
#include "function/graph_query_provider.hpp"
#include "parser/ast.hpp"
#include "parser/ast_visitor.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/session_config.hpp"
#include "server/session_internal.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string_view StmtBlockRejectionName(ast::StmtKind kind) noexcept {
  switch (kind) {
    case ast::StmtKind::CREATE_SCHEMA:
      return "CREATE SCHEMA";
    case ast::StmtKind::DROP_SCHEMA:
      return "DROP SCHEMA";
    case ast::StmtKind::ALTER_SCHEMA:
      return "ALTER SCHEMA";
    case ast::StmtKind::CREATE_TYPE:
      return "CREATE TYPE";
    case ast::StmtKind::DROP_TYPE:
      return "DROP TYPE";
    case ast::StmtKind::CREATE_VIEW:
      return "CREATE VIEW";
    case ast::StmtKind::DROP_VIEW:
      return "DROP VIEW";
    case ast::StmtKind::ALTER_VIEW:
      return "ALTER VIEW";
    case ast::StmtKind::CREATE_MATERIALIZED_VIEW:
      return "CREATE MATERIALIZED VIEW";
    case ast::StmtKind::REFRESH_MATERIALIZED_VIEW:
      return "REFRESH MATERIALIZED VIEW";
    case ast::StmtKind::ALTER_MATERIALIZED_VIEW:
    case ast::StmtKind::RENAME_MATERIALIZED_VIEW:
      return "ALTER MATERIALIZED VIEW";
    case ast::StmtKind::DROP_MATERIALIZED_VIEW:
      return "DROP MATERIALIZED VIEW";
    case ast::StmtKind::CREATE_STATISTICS:
      return "CREATE STATISTICS";
    case ast::StmtKind::DROP_STATISTICS:
      return "DROP STATISTICS";
    case ast::StmtKind::CREATE_TABLE:
      return "CREATE TABLE";
    case ast::StmtKind::CREATE_TABLE_AS:
      return "CREATE TABLE AS";
    case ast::StmtKind::ALTER_TABLE:
      return "ALTER TABLE";
    case ast::StmtKind::DROP_TABLE:
      return "DROP TABLE";
    case ast::StmtKind::TRUNCATE:
      return "TRUNCATE";
    case ast::StmtKind::CREATE_INDEX:
      return "CREATE INDEX";
    case ast::StmtKind::DROP_INDEX:
      return "DROP INDEX";
    case ast::StmtKind::CREATE_SEQUENCE:
      return "CREATE SEQUENCE";
    case ast::StmtKind::ALTER_SEQUENCE:
      return "ALTER SEQUENCE";
    case ast::StmtKind::DROP_SEQUENCE:
      return "DROP SEQUENCE";
    case ast::StmtKind::VACUUM:
      return "VACUUM";
    case ast::StmtKind::ANALYZE:
      return "ANALYZE";
    default:
      return "statement";
  }
}

// -----------------------------------------------------------------------------
// Lock-Free Admin SELECT Classification (Zero-MDL & DEFERRABLE Bypass Safety)
// -----------------------------------------------------------------------------
//
// Pure monitoring/admin SELECTs (`SELECT pg_cancel_backend(...)`,
// `SELECT pg_terminate_backend(...)`, `SELECT * FROM pg_catalog.pg_locks`,
// `SELECT * FROM pg_catalog.pg_stat_activity`) must never stall behind blocked
// table MDL writers or `SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot waits
// so operators can always inspect lock chains and cancel/terminate blocked
// sessions.
//
// Strict Safety Invariants (ZERO TOCTOU):
//   1. Table references may ONLY name an in-scope CTE or explicitly
//      schema-qualified `pg_catalog.pg_stat_activity` / `pg_catalog.pg_locks` /
//      `pg_catalog.rocksql_*_stats` / `pg_catalog.rocksql_flight_recorder`.
//      Unqualified names are intentionally excluded here because a concurrent
//      `CREATE TABLE public.pg_stat_activity` (or `public.pg_locks`) could
//      shadow them between this pre-check and `Binder::Bind`, causing a
//      user-table scan to bypass `DEFERRABLE` safe-snapshot waits.
//   2. `::regclass` casts and any scalar function marked
//      `FunctionVolatility::CATALOG_DEPENDENT` (e.g. `pg_get_indexdef`,
//      `pg_relation_is_publishable`) consult `Catalog` user-table metadata, so
//      they are rejected unconditionally.
//   3. CTE bodies are validated BEFORE inserting `cte.name` into `ctes` so
//      lexical scoping matches PostgreSQL and unreferenced CTEs referencing
//      user tables are also caught.
bool IsLockFreeSelectNode(
    const ast::SelectStmt& sel,
    const std::unordered_set<std::string_view>& outer_ctes);

bool IsLockFreeExpr(const ast::Expr* expr,
                    const std::unordered_set<std::string_view>& ctes) {
  return ast::WalkExprPreOrder(expr, [&](const ast::Expr& node) -> bool {
    if (node.kind == ast::ExprKind::TYPE_CAST) {
      // `'t'::regclass` resolves user tables via `Catalog::GetTable`.
      return !static_cast<const ast::TypeCastExpr&>(node).is_regclass;
    }

    if (node.kind == ast::ExprKind::FUNC_CALL) {
      const auto& fc = static_cast<const ast::FuncCallExpr&>(node);
      // Sequence manipulation functions read/mutate persistent Catalog sequence
      // state and require MDL / read-only transaction enforcement, so they
      // must never take the lock-free admin fast path.
      if (fc.func_name == "nextval" || fc.func_name == "currval" ||
          fc.func_name == "setval" || fc.func_name == "lastval" ||
          fc.func_name == "rocksql_refresh_continuous_aggregate" ||
          IsGraphQueryBuiltinName(fc.func_name)) {
        return false;
      }

      // Reject any `CATALOG_DEPENDENT` function dynamically via
      // `FunctionRegistry` so newly added catalog-reading functions/aliases
      // can never silently bypass `DEFERRABLE` checks.
      const ScalarFunction* fn =
          FunctionRegistry::Instance().LookupScalar(fc.func_name);
      return fn == nullptr ||
             fn->volatility != FunctionVolatility::CATALOG_DEPENDENT;
    }

    if (node.kind == ast::ExprKind::SUBQUERY) {
      const auto& sub = static_cast<const ast::SubqueryExpr&>(node);
      return sub.subquery != nullptr &&
             IsLockFreeSelectNode(*sub.subquery, ctes);
    }

    return true;
  });
}

bool IsLockFreeTableRef(const ast::TableRef& tr,
                        const std::unordered_set<std::string_view>& ctes) {
  if (tr.schema_name.empty() && ctes.contains(tr.table_name)) {
    return true;
  }

  // Only explicitly schema-qualified lock-free live diagnostic views are
  // guaranteed by `BindCatalogOrVirtualTable` to bypass `public.*` lookup and
  // resolve strictly to thread-safe live virtual snapshots without touching
  // persistent user-table metadata — letting operators inspect blocking lock
  // chains, logging counters, and Flight Recorder traces immediately without
  // waiting on MDL or `DEFERRABLE`.
  return tr.schema_name == "pg_catalog" &&
         (tr.table_name == "pg_stat_activity" || tr.table_name == "pg_locks" ||
          tr.table_name == "rocksql_notify_stats" ||
          tr.table_name == "rocksql_copy_stats" ||
          tr.table_name == "rocksql_log_stats" ||
          tr.table_name == "rocksql_flight_recorder");
}

bool IsLockFreeTableExpr(const ast::TableExpr* te,
                         const std::unordered_set<std::string_view>& ctes) {
  if (te == nullptr) {
    return true;
  }

  switch (te->kind) {
    case ast::TableExprKind::TABLE_REF:
      return IsLockFreeTableRef(static_cast<const ast::TableRefExpr&>(*te).ref,
                                ctes);

    case ast::TableExprKind::SUBQUERY: {
      const auto& sub = static_cast<const ast::SubqueryTableExpr&>(*te);
      return sub.query != nullptr && IsLockFreeSelectNode(*sub.query, ctes);
    }

    case ast::TableExprKind::JOIN: {
      const auto& j = static_cast<const ast::JoinTableExpr&>(*te);
      return IsLockFreeTableExpr(j.left.get(), ctes) &&
             IsLockFreeTableExpr(j.right.get(), ctes) &&
             IsLockFreeExpr(j.condition.get(), ctes);
    }

    case ast::TableExprKind::TABLE_FUNC: {
      const auto& tf = static_cast<const ast::TableFuncExpr&>(*te);
      // Native graph table functions read persistent user graph indexes and
      // require `(SCHEMA, TABLE, INDEX)` `ACCESS_SHARE` MDL + `DEFERRABLE`
      // safe snapshots.
      if (IsGraphQueryBuiltinName(tf.func_name)) {
        return false;
      }
      for (const auto& arg : tf.args) {
        if (!IsLockFreeExpr(arg.get(), ctes)) {
          return false;
        }
      }
      return true;
    }

    case ast::TableExprKind::JSON_TABLE: {
      const auto& jt = static_cast<const ast::JsonTableExpr&>(*te);
      if (!IsLockFreeExpr(jt.context_expr.get(), ctes)) {
        return false;
      }
      for (const ast::JsonPassingArg& p : jt.passing) {
        if (!IsLockFreeExpr(p.expr.get(), ctes)) {
          return false;
        }
      }
      auto check_cols = [&](auto& self,
                            const std::vector<ast::JsonTableColumnDef>& cols)
          -> bool {
        for (const ast::JsonTableColumnDef& col : cols) {
          if (!IsLockFreeExpr(col.on_empty.default_expr.get(), ctes) ||
              !IsLockFreeExpr(col.on_error.default_expr.get(), ctes) ||
              !self(self, col.nested_columns)) {
            return false;
          }
        }
        return true;
      };
      return check_cols(check_cols, jt.columns);
    }
  }
  return false;
}

bool IsLockFreeSelectNode(
    const ast::SelectStmt& sel,
    const std::unordered_set<std::string_view>& outer_ctes) {
  if (!sel.locking_clauses.empty()) {
    return false;
  }

  std::unordered_set<std::string_view> ctes = outer_ctes;
  if (sel.with_recursive) {
    for (const ast::CteDef& cte : sel.ctes) {
      if (!cte.name.empty()) {
        ctes.insert(cte.name);
      }
    }
  }
  for (const ast::CteDef& cte : sel.ctes) {
    if (cte.query == nullptr || !IsLockFreeSelectNode(*cte.query, ctes)) {
      return false;
    }
    ctes.insert(cte.name);
  }

  for (const auto& ob : sel.order_by) {
    if (!IsLockFreeExpr(ob.expr.get(), ctes)) {
      return false;
    }
  }
  if (!IsLockFreeExpr(sel.limit.get(), ctes) ||
      !IsLockFreeExpr(sel.offset.get(), ctes)) {
    return false;
  }

  if (sel.set_op != ast::SetOpKind::NONE) {
    return sel.set_left != nullptr &&
           IsLockFreeSelectNode(*sel.set_left, ctes) &&
           sel.set_right != nullptr &&
           IsLockFreeSelectNode(*sel.set_right, ctes);
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& expr : row) {
      if (!IsLockFreeExpr(expr.get(), ctes)) {
        return false;
      }
    }
  }

  for (const auto& t : sel.targets) {
    if (!IsLockFreeExpr(t.expr.get(), ctes)) {
      return false;
    }
  }

  if (sel.from_expr != nullptr) {
    if (!IsLockFreeTableExpr(sel.from_expr.get(), ctes)) {
      return false;
    }
  } else if (sel.from_table.has_value()) {
    // Defense-in-depth for callers constructing ASTs directly via `from_table`
    // without populating `from_expr` (mirrors `BindSelectFromClause`).
    if (!IsLockFreeTableRef(*sel.from_table, ctes)) {
      return false;
    }
  }

  if (!IsLockFreeExpr(sel.where_clause.get(), ctes) ||
      !IsLockFreeExpr(sel.having.get(), ctes)) {
    return false;
  }

  for (const auto& g : sel.group_by) {
    if (!IsLockFreeExpr(g.get(), ctes)) {
      return false;
    }
  }

  std::function<bool(const ast::GroupingSetItem&)> is_lock_free_gs =
      [&](const ast::GroupingSetItem& item) -> bool {
    for (const auto& e : item.exprs) {
      if (!IsLockFreeExpr(e.get(), ctes)) {
        return false;
      }
    }
    for (const auto& c : item.children) {
      if (!is_lock_free_gs(c)) {
        return false;
      }
    }
    return true;
  };
  for (const auto& gs : sel.grouping_sets) {
    if (!is_lock_free_gs(gs)) {
      return false;
    }
  }

  for (const auto& wd : sel.window_clause) {
    for (const auto& p : wd.partition_by) {
      if (!IsLockFreeExpr(p.get(), ctes)) {
        return false;
      }
    }
    for (const auto& ob : wd.order_by) {
      if (!IsLockFreeExpr(ob.expr.get(), ctes)) {
        return false;
      }
    }
    if (wd.frame.has_value()) {
      if (!IsLockFreeExpr(wd.frame->start.offset.get(), ctes) ||
          !IsLockFreeExpr(wd.frame->end.offset.get(), ctes)) {
        return false;
      }
    }
  }

  return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// Lifecycle & State Accessors
// -----------------------------------------------------------------------------

SessionTxnController::SessionTxnController(Catalog* catalog,
                                           LockManager* lock_manager) noexcept
    : mdl_planner_(catalog, lock_manager) {}

SessionTxnController::~SessionTxnController() = default;

uint64_t SessionTxnController::active_txn_id() const noexcept {
  return active_txn_ ? active_txn_->txn_id() : 0;
}

char SessionTxnController::TransactionStatusChar() const noexcept {
  switch (txn_state_) {
    case TxnState::IDLE:
      return 'I';
    case TxnState::IN_TXN:
      return 'T';
    case TxnState::FAILED_TXN:
      return 'E';
  }
  return 'I';
}

std::string_view SessionTxnController::IdleStateName() const noexcept {
  switch (txn_state_) {
    case TxnState::IDLE:
      return "idle";
    case TxnState::IN_TXN:
      return "idle in transaction";
    case TxnState::FAILED_TXN:
      return "idle in transaction (aborted)";
  }
  return "idle";
}

// -----------------------------------------------------------------------------
// Static Statement Classifiers & Read-Only Enforcement
// -----------------------------------------------------------------------------

bool SessionTxnController::IsTxnEndStatement(
    const ast::Statement& stmt) noexcept {
  return stmt.kind == ast::StmtKind::COMMIT ||
         stmt.kind == ast::StmtKind::ROLLBACK;
}

bool SessionTxnController::IsRollbackToSavepointStatement(
    const ast::Statement& stmt) noexcept {
  return stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT;
}

bool SessionTxnController::IsLockFreeAdminSelect(const ast::Statement& stmt) {
  if (stmt.kind != ast::StmtKind::SELECT) {
    return false;
  }
  const std::unordered_set<std::string_view> empty_ctes;
  return IsLockFreeSelectNode(static_cast<const ast::SelectStmt&>(stmt),
                              empty_ctes);
}

Status SessionTxnController::CheckReadOnlyReject(const ast::Statement& stmt,
                                                 AccessMode mode) {
  if (mode != AccessMode::READ_ONLY) {
    return Status::Ok();
  }

  switch (stmt.kind) {
    case ast::StmtKind::SELECT: {
      const auto& sel = static_cast<const ast::SelectStmt&>(stmt);
      if (!sel.locking_clauses.empty()) {
        return Status::Error(
            SqlState::READ_ONLY_SQL_TRANSACTION,
            "cannot execute SELECT FOR UPDATE/SHARE in a read-only "
            "transaction");
      }
      return Status::Ok();
    }
    case ast::StmtKind::INSERT:
      return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                           "cannot execute INSERT in a read-only transaction");
    case ast::StmtKind::UPDATE:
      return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                           "cannot execute UPDATE in a read-only transaction");
    case ast::StmtKind::DELETE:
      return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                           "cannot execute DELETE in a read-only transaction");
    case ast::StmtKind::COPY: {
      const auto& copy = static_cast<const ast::CopyStmt&>(stmt);
      if (copy.is_from) {
        return Status::Error(
            SqlState::READ_ONLY_SQL_TRANSACTION,
            "cannot execute COPY FROM in a read-only transaction");
      }
      if (copy.query != nullptr) {
        return CheckReadOnlyReject(*copy.query, mode);
      }
      return Status::Ok();
    }
    case ast::StmtKind::CREATE_SCHEMA:
    case ast::StmtKind::DROP_SCHEMA:
    case ast::StmtKind::ALTER_SCHEMA:
    case ast::StmtKind::CREATE_TYPE:
    case ast::StmtKind::DROP_TYPE:
    case ast::StmtKind::CREATE_VIEW:
    case ast::StmtKind::DROP_VIEW:
    case ast::StmtKind::ALTER_VIEW:
    case ast::StmtKind::CREATE_MATERIALIZED_VIEW:
    case ast::StmtKind::REFRESH_MATERIALIZED_VIEW:
    case ast::StmtKind::ALTER_MATERIALIZED_VIEW:
    case ast::StmtKind::RENAME_MATERIALIZED_VIEW:
    case ast::StmtKind::DROP_MATERIALIZED_VIEW:
    case ast::StmtKind::CREATE_TABLE:
    case ast::StmtKind::CREATE_TABLE_AS:
    case ast::StmtKind::ALTER_TABLE:
    case ast::StmtKind::DROP_TABLE:
    case ast::StmtKind::TRUNCATE:
    case ast::StmtKind::CREATE_INDEX:
    case ast::StmtKind::DROP_INDEX:
    case ast::StmtKind::CREATE_SEQUENCE:
    case ast::StmtKind::ALTER_SEQUENCE:
    case ast::StmtKind::DROP_SEQUENCE:
    case ast::StmtKind::CREATE_STATISTICS:
    case ast::StmtKind::DROP_STATISTICS:
      return Status::Errorf(SqlState::READ_ONLY_SQL_TRANSACTION,
                            "cannot execute {} in a read-only transaction",
                            StmtBlockRejectionName(stmt.kind));
    case ast::StmtKind::EXPLAIN: {
      // Plain `EXPLAIN <DML>` only builds and prints the physical plan without
      // mutating storage, so PostgreSQL permits it even in `READ ONLY`.
      // `EXPLAIN ANALYZE <DML>` executes the plan and must fail with `25006`,
      // whereas `EXPLAIN ANALYZE SELECT` remains permitted.
      const auto& exp = static_cast<const ast::ExplainStmt&>(stmt);
      if (exp.analyze && exp.inner != nullptr) {
        return CheckReadOnlyReject(*exp.inner, mode);
      }
      return Status::Ok();
    }
    default:
      return Status::Ok();
  }
}

// -----------------------------------------------------------------------------
// Error Transitions & Safe-Snapshot Negotiation
// -----------------------------------------------------------------------------

Status SessionTxnController::FailInTxn(Status err) noexcept {
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  }
  return err;
}

Status SessionTxnController::HandleParseError(Status err) {
  // PostgreSQL aborts an active transaction block even on syntax (`42601`),
  // unsupported-feature (`0A000`), or parse-time numeric overflow (`22003`)
  // failures.
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  } else if (txn_state_ == TxnState::FAILED_TXN &&
             (err.sql_state() == SqlState::FEATURE_NOT_SUPPORTED ||
              err.sql_state() == SqlState::NUMERIC_OUT_OF_RANGE)) {
    // Valid PostgreSQL SQL that RockSQL rejects at parse time with `0A000`
    // or `22003` would be ignored with `25P02` in an already-failed
    // transaction block.
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }
  return err;
}

bool SessionTxnController::NeedsSafeSnapshot(
    const Session& session, const Transaction* txn) const noexcept {
  return txn != nullptr && session.db_ != nullptr &&
         session.db_->txn_manager() != nullptr &&
         txn->isolation_level() == IsolationLevel::SERIALIZABLE &&
         txn->is_read_only() && txn->is_deferrable() &&
         !txn->safe_snapshot_exempt();
}

Status SessionTxnController::EnsureSafeSnapshot(Session& session,
                                                Transaction* txn) {
  if (!NeedsSafeSnapshot(session, txn)) {
    return Status::Ok();
  }

  // Callers MUST invoke `EnsureSafeSnapshot()` strictly BEFORE acquiring any
  // MDL locks for the statement (and before any prior query has acquired MDL)
  // so sleeping on `SsiManager::State::cv` holds zero MDL locks and cannot
  // deadlock against concurrent RW transactions running DDL before committing.
  return session.db_->txn_manager()->AcquireSafeSnapshot(
      txn, session.activity_.get());
}

// -----------------------------------------------------------------------------
// Statement & Post-Bind MDL Acquisition
// -----------------------------------------------------------------------------

MdlExecContext SessionTxnController::BuildMdlExecContext(
    const Session& session, Transaction* viewer_txn,
    bool use_latest_committed) const noexcept {
  Transaction* effective_txn =
      (viewer_txn != nullptr) ? viewer_txn : active_txn_.get();
  CatalogView view = session.MakeCatalogView(effective_txn);
  if (use_latest_committed) {
    view = view.WithLatestCommitted();
  }
  return MdlExecContext{
      .activity = session.activity_.get(),
      .session_pid = session.conn_id_,
      .lock_timeout_ms = session.config_.effective().lock_timeout_ms,
      .catalog_view = view,
  };
}

Status SessionTxnController::AcquireMdlTargets(
    const Session& session, uint64_t owner_id,
    const std::vector<MdlLockTarget>& targets) {
  return mdl_planner_.AcquireMdlTargets(owner_id, targets,
                                        BuildMdlExecContext(session));
}

Status SessionTxnController::AcquireStatementMdl(
    const Session& session, uint64_t owner_id, const ast::Statement& stmt,
    const MdlExecContext& mdl_ctx, bool force_share,
    std::vector<MdlLockTarget>* out_locked, uint64_t* out_verified_ddl_epoch) {
  (void)session;
  return mdl_planner_.AcquireStatementMdl(owner_id, stmt, mdl_ctx, force_share,
                                          out_locked, out_verified_ddl_epoch);
}

Status SessionTxnController::AcquireStatementMdl(
    const Session& session, uint64_t owner_id, const ast::Statement& stmt,
    bool force_share, std::vector<MdlLockTarget>* out_locked,
    uint64_t* out_verified_ddl_epoch) {
  return mdl_planner_.AcquireStatementMdl(
      owner_id, stmt, BuildMdlExecContext(session), force_share, out_locked,
      out_verified_ddl_epoch);
}

Status SessionTxnController::AcquirePostBindDmlSequenceMdl(
    const Session& session, uint64_t owner_id, const BoundStatement& bound,
    std::vector<MdlLockTarget>* out_seq_targets) {
  return mdl_planner_.AcquirePostBindDmlSequenceMdl(
      owner_id, bound, BuildMdlExecContext(session), out_seq_targets);
}

// -----------------------------------------------------------------------------
// Explicit Transaction & Savepoint Lifecycle
// -----------------------------------------------------------------------------

void SessionTxnController::AbortAndResetExplicitTxn(Session* session,
                                                    std::string_view reason) {
  // Always close and abort any active wire COPY session, Simple Query stream,
  // and all streaming portals (both `IN_TXN` and `IDLE`) strictly BEFORE
  // aborting/destroying `active_txn_` so zero `TxnIterator`s outlive their
  // owning `Transaction`.
  session->copy_coord_.AbortActiveCopy(session, /*fail_in_txn=*/false);
  session->stream_runner_.AbortSimpleQueryStream();
  (void)session->extended_reg_.CloseAllStreamingPortals(/*abort_txns=*/true);

  if (active_txn_) {
    const uint64_t txn_id = active_txn_->txn_id();

    if (session->db_ != nullptr && session->db_->txn_manager() != nullptr) {
      session->db_->txn_manager()->Abort(active_txn_.get());
    }
    RSQL_LOG(TXN, DEBUG, "txn_rollback", KV("conn_id", session->conn_id_),
             KV("txn_id", txn_id), KV("reason", reason));
    active_txn_.reset();
  }

  // Restore transactional GUC, session-default, and `LISTEN / NOTIFY` staging
  // snapshots captured at `BEGIN` so aborted transactions leave zero leaked
  // mutations or phantom notifications.
  session->config_.OnRollback();
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnRollback();
  }
  session->SyncApplicationName();

  txn_state_ = TxnState::IDLE;
  idle_in_txn_since_ns_ = 0;
  SyncActivityTxnState(session);
  session->extended_reg_.ClearPortals();
}

Result<QueryResult> SessionTxnController::BeginExplicitTxn(
    Session* session, const ast::BeginStmt& stmt) {
  TxnManager* const txn_mgr = session->db_->txn_manager();
  const TxnCharacteristics& def_chars = session->config_.default_txn_chars();
  const IsolationLevel iso =
      stmt.isolation_level.value_or(def_chars.isolation_level);
  const AccessMode mode = stmt.access_mode.value_or(def_chars.access_mode);
  const bool deferrable = stmt.deferrable.value_or(def_chars.deferrable);

  if (session->activity_) {
    if (Status st = session->activity_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // Lazy per-statement MDL: `BEGIN` acquires ZERO metadata locks so long-lived
  // explicit transactions touching `t1` never block DDL on unrelated tables.
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(iso, mode, deferrable, session->conn_id_);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute failed to begin transaction");
  }

  active_txn_ = std::move(txn);
  txn_state_ = TxnState::IN_TXN;
  session->config_.OnBegin();
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnBegin();
  }
  session->last_txn_id_ = active_txn_->txn_id();
  SyncActivityTxnState(session);

  RSQL_LOG(TXN, DEBUG, "txn_begin", KV("conn_id", session->conn_id_),
           KV("txn_id", active_txn_->txn_id()),
           KV("read_ts", active_txn_->read_ts()),
           KV("isolation", session_detail::IsolationLevelName(
                               active_txn_->isolation_level())),
           KV("access_mode",
              session_detail::AccessModeName(active_txn_->access_mode())),
           KV("deferrable", active_txn_->is_deferrable()));
  return QueryResult{.command_tag = "BEGIN"};
}

Status SessionTxnController::BeginChainedTxn(Session* session,
                                             TxnCharacteristics chars) {
  TxnManager* const txn_mgr = session->db_->txn_manager();

  // Lazy per-statement MDL: chained transactions start with ZERO MDL locks so
  // unrelated tables never contend across transaction boundaries.
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(chars.isolation_level, chars.access_mode, chars.deferrable,
                     session->conn_id_);
  if (!txn) {
    txn_state_ = TxnState::IDLE;
    idle_in_txn_since_ns_ = 0;
    SyncActivityTxnState(session);
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session failed to begin chained transaction");
  }

  active_txn_ = std::move(txn);
  txn_state_ = TxnState::IN_TXN;
  session->config_.OnBegin();
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnBegin();
  }
  session->last_txn_id_ = active_txn_->txn_id();
  SyncActivityTxnState(session);

  RSQL_LOG(TXN, DEBUG, "txn_begin", KV("conn_id", session->conn_id_),
           KV("txn_id", active_txn_->txn_id()),
           KV("read_ts", active_txn_->read_ts()),
           KV("isolation", session_detail::IsolationLevelName(
                               active_txn_->isolation_level())),
           KV("access_mode",
              session_detail::AccessModeName(active_txn_->access_mode())),
           KV("deferrable", active_txn_->is_deferrable()), KV("chained", true));
  return Status::Ok();
}

Result<QueryResult> SessionTxnController::ExecuteCommitExplicitTxn(
    Session* session, const ast::CommitStmt& stmt) {
  TxnManager* const txn_mgr = session->db_->txn_manager();

  if (!active_txn_) {
    AbortAndResetExplicitTxn(session, "missing_active_txn");
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session missing active transaction on COMMIT");
  }

  const uint64_t txn_id = active_txn_->txn_id();
  const TxnCharacteristics prev_chars = active_txn_->characteristics();
  session->last_txn_id_ = txn_id;

  // Close and finalize any suspended `IN_TXN` streaming portals (releasing
  // all open `TxnIterator`s and committing their statement locks/writes)
  // strictly BEFORE `TxnManager::Commit()` runs.
  if (Status close_st =
          session->extended_reg_.CloseAllStreamingPortals(/*abort_txns=*/false);
      !close_st.ok()) {
    AbortAndResetExplicitTxn(session, "commit_failed");
    return close_st;
  }

  const size_t write_count = active_txn_->write_count();

  // Attempt atomic MVCC + transactional catalog commit BEFORE
  // `CompleteCommittedTransaction()` releases MDL/row locks in `LockManager`.
  // Regardless of whether Commit succeeds or fails (e.g. `40001` / `23505`),
  // PostgreSQL ends the transaction block, clears open portals, and restores
  // `'I'` (without chaining on commit failure).
  Status commit_st = txn_mgr->Commit(active_txn_.get(), session->db_->catalog(),
                                     session->activity_.get());
  if (!commit_st.ok()) {
    AbortAndResetExplicitTxn(session, "commit_failed");
    return commit_st;
  }

  RSQL_LOG(TXN, DEBUG, "txn_commit", KV("conn_id", session->conn_id_),
           KV("txn_id", txn_id), KV("writes", write_count),
           KV("global_ts", txn_mgr->CurrentTimestamp()));

  active_txn_.reset();

  // Commit persists `SET` mutations into `session`, discards `SET LOCAL`
  // overrides (`effective = session`), and commits staged `LISTEN / NOTIFY`
  // ops strictly AFTER RocksDB MVCC commit succeeds so awakened listeners
  // immediately observe all committed writes.
  session->config_.OnCommit();
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnCommit();
  }
  session->SyncApplicationName();
  session->extended_reg_.ClearPortals();

  if (stmt.chain) {
    SyncActivityTxnState(session);
    if (Status chain_st = BeginChainedTxn(session, prev_chars);
        !chain_st.ok()) {
      return chain_st;
    }
    return QueryResult{.command_tag = "COMMIT"};
  }

  txn_state_ = TxnState::IDLE;
  idle_in_txn_since_ns_ = 0;
  SyncActivityTxnState(session);
  return QueryResult{.command_tag = "COMMIT"};
}

Result<QueryResult> SessionTxnController::ExecuteAbortOrRollback(
    Session* session, bool chain, std::string_view reason) {
  const TxnCharacteristics prev_chars =
      active_txn_ ? active_txn_->characteristics()
                  : session->config_.default_txn_chars();

  AbortAndResetExplicitTxn(session, reason);

  if (chain) {
    if (Status st = BeginChainedTxn(session, prev_chars); !st.ok()) {
      return st;
    }
  }

  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<QueryResult> SessionTxnController::ExecuteSavepoint(
    Session* session, const ast::SavepointStmt& stmt) {
  if (!active_txn_) {
    return FailInTxn(
        Status::Error(SqlState::INTERNAL_ERROR,
                      "Session missing active transaction on SAVEPOINT"));
  }

  // Keep `SessionConfig`'s and `SessionNotifyState`'s savepoint stacks
  // strictly parallel to `active_txn_`'s savepoint stack so `ROLLBACK TO`
  // restores pre-savepoint defaults, GUCs, staged notifications, and DDLs.
  session->config_.OnSavepoint();
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnSavepoint();
  }
  active_txn_->Savepoint(stmt.name);
  assert(session->config_.savepoint_depth() == active_txn_->savepoint_depth());
  if (session->notify_state_ != nullptr) {
    assert(session->notify_state_->savepoint_depth() ==
           active_txn_->savepoint_depth());
  }

  RSQL_LOG(TXN, DEBUG, "txn_savepoint", KV("conn_id", session->conn_id_),
           KV("txn_id", active_txn_->txn_id()), KV("savepoint", stmt.name),
           KV("depth", active_txn_->savepoint_depth()));
  return QueryResult{.command_tag = "SAVEPOINT"};
}

Result<QueryResult> SessionTxnController::ExecuteReleaseSavepoint(
    Session* session, const ast::ReleaseSavepointStmt& stmt) {
  if (!active_txn_) {
    return FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session missing active transaction on RELEASE SAVEPOINT"));
  }

  const std::optional<size_t> target_idx =
      active_txn_->FindSavepointIndex(stmt.name);
  if (!target_idx.has_value()) {
    return FailInTxn(Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                                    "savepoint \"{}\" does not exist",
                                    stmt.name));
  }

  if (Status st = active_txn_->ReleaseSavepoint(stmt.name); !st.ok()) {
    return FailInTxn(std::move(st));
  }

  // Truncate `SessionConfig`'s and `SessionNotifyState`'s savepoint stacks
  // without reverting live values so changes made inside the released
  // savepoint persist into the enclosing scope.
  session->config_.OnReleaseSavepoint(*target_idx);
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnReleaseSavepoint(*target_idx);
    assert(session->notify_state_->savepoint_depth() ==
           active_txn_->savepoint_depth());
  }
  assert(session->config_.savepoint_depth() == active_txn_->savepoint_depth());

  // Clamp surviving portals' depths down to `target_idx` so rolling back a
  // future sibling savepoint at `target_idx` will not mistakenly drop portals
  // created before that sibling savepoint.
  session->extended_reg_.ClampPortalSavepointDepths(*target_idx);

  RSQL_LOG(TXN, DEBUG, "txn_release_savepoint",
           KV("conn_id", session->conn_id_),
           KV("txn_id", active_txn_->txn_id()), KV("savepoint", stmt.name),
           KV("depth", active_txn_->savepoint_depth()));
  return QueryResult{.command_tag = "RELEASE"};
}

Result<QueryResult> SessionTxnController::ExecuteRollbackToSavepoint(
    Session* session, std::string_view name) {
  if (!active_txn_) {
    return FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session missing active transaction on ROLLBACK TO SAVEPOINT"));
  }

  // Resolve the savepoint's stack index BEFORE unwinding `active_txn_` so we
  // know the exact index into our parallel `SessionConfig`, `SessionNotifyState`,
  // and `Catalog` overlay savepoint stacks, and which portals (created strictly
  // after that savepoint) must be closed.
  const std::optional<size_t> target_idx =
      active_txn_->FindSavepointIndex(name);
  if (!target_idx.has_value()) {
    return FailInTxn(Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                                    "savepoint \"{}\" does not exist", name));
  }

  // Enforce `active_iterators_ == 0` strictly BEFORE `RollbackToSavepoint`
  // (abort post-savepoint streaming portals and materialize or reset surviving
  // pre-savepoint streams depending on `FAILED_TXN` vs `IN_TXN`).
  if (Status prep_st =
          session->extended_reg_.PreparePortalsForRollbackToSavepoint(
              *target_idx, txn_state_ == TxnState::FAILED_TXN);
      !prep_st.ok()) {
    return prep_st;
  }

  if (Status st = active_txn_->RollbackToSavepoint(name); !st.ok()) {
    return FailInTxn(std::move(st));
  }

  // Unwind `SessionConfig`'s and `SessionNotifyState`'s parallel savepoint
  // stacks to `target_idx`, keeping the target savepoint's snapshot alive so
  // repeated `ROLLBACK TO` calls remain idempotent.
  session->config_.OnRollbackToSavepoint(*target_idx);
  if (session->notify_state_ != nullptr) {
    session->notify_state_->OnRollbackToSavepoint(*target_idx);
    assert(session->notify_state_->savepoint_depth() ==
           active_txn_->savepoint_depth());
  }
  session->SyncApplicationName();
  assert(session->config_.savepoint_depth() == active_txn_->savepoint_depth());

  // Close portals bound strictly after the target savepoint while preserving
  // portals created at or before it (`created_at_savepoint_depth <= target_idx`).
  session->extended_reg_.PrunePortalsAfterSavepoint(*target_idx);

  // `ROLLBACK TO SAVEPOINT` recovers an aborted (`FAILED_TXN` / `'E'`) block
  // back to active `IN_TXN` (`'T'`) while keeping pre-savepoint MDL/row locks.
  txn_state_ = TxnState::IN_TXN;

  RSQL_LOG(TXN, DEBUG, "txn_rollback_to_savepoint",
           KV("conn_id", session->conn_id_),
           KV("txn_id", active_txn_->txn_id()), KV("savepoint", name),
           KV("depth", active_txn_->savepoint_depth()));
  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<QueryResult> SessionTxnController::ExecuteSetTransaction(
    Session* session, const ast::SetTransactionStmt& stmt) {
  if (!active_txn_) {
    return FailInTxn(
        Status::Error(SqlState::INTERNAL_ERROR,
                      "Session missing active transaction on SET TRANSACTION"));
  }

  TxnManager* const txn_mgr = session->db_->txn_manager();
  if (Status st = txn_mgr->SetTransactionCharacteristics(
          active_txn_.get(), stmt.isolation_level, stmt.access_mode,
          stmt.deferrable);
      !st.ok()) {
    return FailInTxn(std::move(st));
  }
  return QueryResult{.command_tag = "SET"};
}

// -----------------------------------------------------------------------------
// Idle-In-Transaction Timeout, Termination & `pg_stat_activity` Sync
// -----------------------------------------------------------------------------

void SessionTxnController::SyncActivityTxnState(Session* session) noexcept {
  const uint64_t cur_txn_id = active_txn_ ? active_txn_->txn_id() : 0;
  ScopedLogContext::SetTxnId(cur_txn_id);

  if (!session->activity_) {
    return;
  }

  // Update `xact_start` / `backend_xid` / `backend_xmin` ONLY when the active
  // explicit transaction ID actually changes so statements inside `IN_TXN`
  // preserve the original `BEGIN` timestamp in `pg_stat_activity.xact_start`.
  // When `active_txn_` is unchanged, still refresh `backend_xmin` in case
  // `READ COMMITTED` or `SET TRANSACTION` updated `read_ts()`.
  if (cur_txn_id == activity_txn_id_) {
    if (active_txn_) {
      session->activity_->SetBackendXmin(active_txn_->read_ts());
    }
    return;
  }

  activity_txn_id_ = cur_txn_id;
  if (cur_txn_id != 0) {
    session->activity_->OnTransactionStart(cur_txn_id, active_txn_->read_ts());
  } else {
    session->activity_->OnTransactionEnd();
  }
}

void SessionTxnController::RefreshIdleInTxnTimer() noexcept {
  idle_in_txn_since_ns_ = (txn_state_ != TxnState::IDLE) ? NowSteadyNs() : 0;
}

void SessionTxnController::OnNonQueryProtocolStepEnd(
    Session* session) noexcept {
  if (session->activity_) {
    session->activity_->SetWorkloadTier(nullptr);
    session->activity_->UpdateStateAndQuery(IdleStateName(), std::nullopt,
                                            /*update_query_start=*/false);
  }
  RefreshIdleInTxnTimer();
}

void SessionTxnController::OnIdleInTransactionTimeout(Session* session) {
  AbortAndResetExplicitTxn(session, "idle_in_transaction_timeout");
  if (session->activity_) {
    session->activity_->MarkTerminated();
    session->activity_->SetWorkloadTier(nullptr);
    session->activity_->UpdateStateAndQuery("idle", std::nullopt,
                                            /*update_query_start=*/false);
  }
}

void SessionTxnController::AbortForTermination(Session* session) {
  AbortAndResetExplicitTxn(session, "terminated");
  if (session->activity_) {
    if (!session->activity_->IsTerminated()) {
      session->activity_->MarkTerminated();
    }
    session->activity_->SetWorkloadTier(nullptr);
    session->activity_->UpdateStateAndQuery("idle", std::nullopt,
                                            /*update_query_start=*/false);
  }
}

Status SessionTxnController::CheckSessionAliveAndIdleTimeout(Session* session) {
  if (session->activity_ && session->activity_->IsTerminated()) {
    AbortForTermination(session);
    return Status::Error(SqlState::ADMIN_SHUTDOWN,
                         "terminating connection due to administrator command");
  }

  if (txn_state_ != TxnState::IDLE &&
      session->config_.effective().idle_in_txn_timeout_ms > 0 &&
      idle_in_txn_since_ns_ != 0) {
    constexpr uint64_t kMaxTimeoutNs =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
        1'000'000ULL;
    const uint64_t clamped_ms = std::min(
        session->config_.effective().idle_in_txn_timeout_ms, kMaxTimeoutNs);
    const int64_t timeout_ns = static_cast<int64_t>(clamped_ms * 1'000'000ULL);

    if ((NowSteadyNs() - idle_in_txn_since_ns_) >= timeout_ns) {
      OnIdleInTransactionTimeout(session);
      return Status::Error(
          SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
          "terminating connection due to idle-in-transaction timeout");
    }
  }

  return Status::Ok();
}

}  // namespace rocksql
