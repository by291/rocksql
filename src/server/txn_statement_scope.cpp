// =============================================================================
// server/txn_statement_scope.cpp — Moveable RAII Statement Transaction Scope
// =============================================================================

#include "server/txn_statement_scope.hpp"

#include <utility>

#include "catalog/catalog.hpp"
#include "common/session_activity.hpp"
#include "parser/ast.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {

TxnStatementScope::TxnStatementScope(Session* session, Mode mode,
                                     Transaction* txn,
                                     std::unique_ptr<Transaction> owned_txn,
                                     bool commit_catalog) noexcept
    : session_(session),
      mode_(mode),
      txn_(txn),
      owned_txn_(std::move(owned_txn)),
      commit_catalog_(commit_catalog),
      armed_(txn != nullptr) {}

TxnStatementScope::~TxnStatementScope() noexcept {
  Abort(/*fail_in_txn=*/false);
}

TxnStatementScope::TxnStatementScope(TxnStatementScope&& other) noexcept
    : session_(std::exchange(other.session_, nullptr)),
      mode_(std::exchange(other.mode_, Mode::NONE)),
      txn_(std::exchange(other.txn_, nullptr)),
      owned_txn_(std::move(other.owned_txn_)),
      commit_catalog_(std::exchange(other.commit_catalog_, false)),
      armed_(std::exchange(other.armed_, false)) {}

TxnStatementScope& TxnStatementScope::operator=(
    TxnStatementScope&& other) noexcept {
  if (this != &other) {
    Abort(/*fail_in_txn=*/false);
    session_ = std::exchange(other.session_, nullptr);
    mode_ = std::exchange(other.mode_, Mode::NONE);
    txn_ = std::exchange(other.txn_, nullptr);
    owned_txn_ = std::move(other.owned_txn_);
    commit_catalog_ = std::exchange(other.commit_catalog_, false);
    armed_ = std::exchange(other.armed_, false);
  }
  return *this;
}

Result<TxnStatementScope> TxnStatementScope::BeginForStatement(
    Session* session, const ast::Statement& stmt,
    const TxnScopeOptions& opts) {
  if (session == nullptr || session->db_ == nullptr ||
      session->db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnStatementScope::BeginForStatement called on uninitialized Session");
  }

  TxnManager* const txn_mgr = session->db_->txn_manager();

  // ---------------------------------------------------------------------------
  // Case 1: IDLE Autocommit Statement (Query, DML, or Autocommit DDL)
  // ---------------------------------------------------------------------------
  if (session->txn_state_ == Session::TxnState::IDLE) {
    const TxnCharacteristics& def_chars =
        session->config_.default_txn_chars();
    if (opts.check_read_only) {
      if (Status ro_st =
              Session::CheckReadOnlyReject(stmt, def_chars.access_mode);
          !ro_st.ok()) {
        return ro_st;
      }
    }

    // Pre-allocate `owner_id` so MDL locks and any row locks acquired inside
    // the implicit `Transaction` share the exact same `LockManager` owner ID.
    const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

    if (opts.is_ddl) {
      if (Status mdl_st = session->AcquireStatementMdl(owner_id, stmt);
          !mdl_st.ok()) {
        if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          session->AbortForTermination();
        }
        return mdl_st;
      }

      // Every autocommit DDL runs through an implicit `READ_COMMITTED` /
      // `READ_WRITE` transaction adopting `owner_id`, unifying standalone and
      // explicit-transaction DDL on the same `cf_meta` + `TxnDdlJournal` path.
      std::unique_ptr<Transaction> owned_txn = txn_mgr->Begin(
          IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE,
          /*deferrable=*/false, session->conn_id_, owner_id);
      if (!owned_txn) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "TxnStatementScope failed to begin implicit DDL transaction");
      }
      owner_guard.Disarm();
      session->last_txn_id_ = owned_txn->txn_id();
      Transaction* raw_txn = owned_txn.get();
      if (session->activity_) {
        session->activity_->OnTransactionStart(raw_txn->txn_id(),
                                               raw_txn->read_ts());
      }
      return TxnStatementScope(session, Mode::IDLE_AUTOCOMMIT, raw_txn,
                               std::move(owned_txn), /*commit_catalog=*/true);
    }

    const bool lock_free_admin =
        opts.allow_lock_free_admin && Session::IsLockFreeAdminSelect(stmt);
    const bool defer_mdl =
        !lock_free_admin &&
        def_chars.isolation_level == IsolationLevel::SERIALIZABLE &&
        def_chars.access_mode == AccessMode::READ_ONLY && def_chars.deferrable;

    // For `SERIALIZABLE READ ONLY DEFERRABLE`, start `Transaction` and finish
    // `EnsureSafeSnapshot()` FIRST before acquiring MDL so sleeping on
    // `SsiManager::State::cv` holds zero MDL locks and cannot deadlock against
    // concurrent RW DDL. For all other modes, acquire MDL strictly BEFORE
    // `Begin(..., owner_id)` so `read_ts_` observes all committed DDL.
    if (lock_free_admin || defer_mdl) {
      if (session->activity_) {
        if (Status st = session->activity_->CheckCancelled(); !st.ok()) {
          if (st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            session->AbortForTermination();
          }
          return st;
        }
      }
    } else {
      if (Status mdl_st = session->AcquireStatementMdl(owner_id, stmt);
          !mdl_st.ok()) {
        if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          session->AbortForTermination();
        }
        return mdl_st;
      }
    }

    std::unique_ptr<Transaction> owned_txn = txn_mgr->Begin(
        def_chars.isolation_level, def_chars.access_mode, def_chars.deferrable,
        session->conn_id_, owner_id);
    if (!owned_txn) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnStatementScope failed to begin autocommit transaction");
    }
    owner_guard.Disarm();
    session->last_txn_id_ = owned_txn->txn_id();
    Transaction* raw_txn = owned_txn.get();
    if (session->activity_) {
      session->activity_->OnTransactionStart(raw_txn->txn_id(),
                                             raw_txn->read_ts());
    }

    TxnStatementScope scope(session, Mode::IDLE_AUTOCOMMIT, raw_txn,
                            std::move(owned_txn), /*commit_catalog=*/false);

    if (!lock_free_admin) {
      if (Status safe_st = session->EnsureSafeSnapshot(scope.txn());
          !safe_st.ok()) {
        return scope.Fail(std::move(safe_st));
      }
      if (session->activity_) {
        session->activity_->SetBackendXmin(scope.txn()->read_ts());
      }

      if (defer_mdl) {
        if (Status mdl_st =
                session->AcquireStatementMdl(scope.txn()->txn_id(), stmt);
            !mdl_st.ok()) {
          return scope.Fail(std::move(mdl_st));
        }
      }
    }

    return scope;
  }

  // ---------------------------------------------------------------------------
  // Case 2: Explicit Transaction Block (`IN_TXN`)
  // ---------------------------------------------------------------------------
  if (!session->active_txn_) {
    session->txn_state_ = Session::TxnState::FAILED_TXN;
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session missing active transaction");
  }

  Transaction* const active_txn = session->active_txn_.get();

  if (opts.check_read_only) {
    if (Status ro_st =
            Session::CheckReadOnlyReject(stmt, active_txn->access_mode());
        !ro_st.ok()) {
      return session->FailInTxn(std::move(ro_st));
    }
  }

  // Acquire a provably safe snapshot on the first snapshot-consuming query of
  // a `SERIALIZABLE READ ONLY DEFERRABLE` transaction strictly BEFORE
  // acquiring statement MDL so sleeping on `SsiManager::State::cv` holds zero
  // MDL locks and cannot deadlock against concurrent RW DDL.
  if (Status safe_st = session->EnsureSafeSnapshot(active_txn); !safe_st.ok()) {
    if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      session->AbortForTermination();
      return safe_st;
    }
    return session->FailInTxn(std::move(safe_st));
  }

  if (Status mdl_st = session->AcquireStatementMdl(active_txn->txn_id(), stmt);
      !mdl_st.ok()) {
    active_txn->RollbackStatement();
    if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      session->AbortForTermination();
      return mdl_st;
    }
    return session->FailInTxn(std::move(mdl_st));
  }

  // Mark snapshot/catalog consumption (forbidding subsequent `SET TRANSACTION`
  // with `25001`) and refresh `READ COMMITTED` statement `read_ts_` strictly
  // AFTER acquiring statement MDL so scans/backfills observe committed DDL.
  active_txn->MarkQueryExecuted();
  txn_mgr->BeginStatement(active_txn);
  if (session->activity_) {
    session->activity_->SetBackendXmin(active_txn->read_ts());
  }
  session->last_txn_id_ = active_txn->txn_id();

  return TxnStatementScope(session, Mode::EXPLICIT_IN_TXN, active_txn,
                           /*owned_txn=*/nullptr, /*commit_catalog=*/false);
}

Status TxnStatementScope::Commit() {
  if (!armed_ || txn_ == nullptr) {
    armed_ = false;
    return Status::Ok();
  }

  // Snapshot all needed state onto the stack and disarm `*this` strictly BEFORE
  // any path that may invoke `Session::AbortForTermination()` (which clears
  // `portals_` and `simple_stream_` and can destroy an enclosing
  // `StreamingQueryState` owning `*this`).
  armed_ = false;
  Session* const sess = session_;
  TxnManager* const txn_mgr = (sess != nullptr && sess->db_ != nullptr)
                                  ? sess->db_->txn_manager()
                                  : nullptr;
  Catalog* const catalog =
      (commit_catalog_ && sess != nullptr && sess->db_ != nullptr)
          ? sess->db_->catalog()
          : nullptr;
  Transaction* const raw_txn = txn_;
  std::unique_ptr<Transaction> local_owned = std::move(owned_txn_);
  const bool is_idle = (mode_ == Mode::IDLE_AUTOCOMMIT);
  txn_ = nullptr;

  if (Status stmt_st = raw_txn->CommitStatement(); !stmt_st.ok()) {
    raw_txn->RollbackStatement();
    if (is_idle && local_owned) {
      if (txn_mgr != nullptr) {
        txn_mgr->Abort(local_owned.get());
      }
      local_owned.reset();
      if (sess != nullptr && sess->activity_) {
        sess->activity_->OnTransactionEnd();
      }
    }
    if (sess != nullptr) {
      if (stmt_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        sess->AbortForTermination();
      } else if (!is_idle) {
        sess->txn_state_ = Session::TxnState::FAILED_TXN;
      }
    }
    return stmt_st;
  }

  if (is_idle && local_owned && txn_mgr != nullptr) {
    SessionActivity* const activity =
        (sess != nullptr) ? sess->activity_.get() : nullptr;
    if (Status commit_st = txn_mgr->Commit(local_owned.get(), catalog, activity);
        !commit_st.ok()) {
      txn_mgr->Abort(local_owned.get());
      local_owned.reset();
      if (activity != nullptr) {
        activity->OnTransactionEnd();
      }
      if (sess != nullptr &&
          commit_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        sess->AbortForTermination();
      }
      return commit_st;
    }
    local_owned.reset();
    if (activity != nullptr) {
      activity->OnTransactionEnd();
    }
  }

  return Status::Ok();
}

void TxnStatementScope::Abort(bool fail_in_txn) noexcept {
  if (!armed_ || txn_ == nullptr) {
    armed_ = false;
    return;
  }

  armed_ = false;
  Session* const sess = session_;
  Transaction* const raw_txn = txn_;
  std::unique_ptr<Transaction> local_owned = std::move(owned_txn_);
  const bool is_idle = (mode_ == Mode::IDLE_AUTOCOMMIT);
  txn_ = nullptr;

  raw_txn->RollbackStatement();

  if (is_idle && local_owned) {
    if (sess != nullptr && sess->db_ != nullptr &&
        sess->db_->txn_manager() != nullptr) {
      sess->db_->txn_manager()->Abort(local_owned.get());
    }
    local_owned.reset();
    if (sess != nullptr && sess->activity_) {
      sess->activity_->OnTransactionEnd();
    }
  } else if (!is_idle && fail_in_txn && sess != nullptr &&
             sess->txn_state_ == Session::TxnState::IN_TXN) {
    sess->txn_state_ = Session::TxnState::FAILED_TXN;
  }
}

Status TxnStatementScope::Fail(Status err) noexcept {
  if (err.ok()) {
    return err;
  }

  const bool is_admin_shutdown =
      (err.sql_state() == SqlState::ADMIN_SHUTDOWN);
  Session* const sess = session_;

  // Roll back and disarm `*this` strictly BEFORE `AbortForTermination()` can
  // destroy an enclosing `StreamingQueryState`.
  Abort(/*fail_in_txn=*/!is_admin_shutdown);

  if (is_admin_shutdown && sess != nullptr) {
    sess->AbortForTermination();
  }
  return err;
}

}  // namespace rocksql
