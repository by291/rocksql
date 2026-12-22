// =============================================================================
// server/txn_statement_scope.cpp — Moveable RAII Statement Transaction Scope
// =============================================================================

#include "server/txn_statement_scope.hpp"

#include <utility>

#include "catalog/catalog.hpp"
#include "common/obs/session_activity.hpp"
#include "parser/ast.hpp"
#include "server/database.hpp"
#include "server/plan_cache_manager.hpp"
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
      armed_(txn != nullptr) {
  if (armed_ && session_ != nullptr && session_->notify_state_ != nullptr) {
    session_->notify_state_->BeginStatement();
  }
}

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
    Session* session, const ast::Statement& stmt, const TxnScopeOptions& opts) {
  if (session == nullptr || session->db_ == nullptr ||
      session->db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnStatementScope::BeginForStatement called on uninitialized Session");
  }

  TxnManager* const txn_mgr = session->db_->txn_manager();
  Catalog* const catalog = session->db_->catalog();

  // Acquires statement MDL, reusing `opts.plan_cache->cached_stmt_mdl` when
  // eligible (`!is_ddl`, `!IsHistoricalSnapshot`, `!HasMetaWrites`, valid
  // `search_path`, and valid per-table `PlanDependencySet`) with a
  // 1-atomic-load post-lock check so concurrent DDL cannot slip in while
  // waiting for lock grants.
  auto acquire_stmt_mdl = [&](uint64_t owner_id, Transaction* viewer_txn,
                              const MdlExecContext& mdl_ctx,
                              uint64_t* out_verified_ddl_epoch =
                                  nullptr) -> Status {
    const CatalogView& cat_view = mdl_ctx.catalog_view;
    const bool mdl_cache_eligible =
        opts.plan_cache != nullptr && !opts.is_ddl &&
        !cat_view.IsHistoricalSnapshot() &&
        (viewer_txn == nullptr || !viewer_txn->HasMetaWrites()) &&
        (stmt.kind == ast::StmtKind::SELECT ||
         stmt.kind == ast::StmtKind::INSERT ||
         stmt.kind == ast::StmtKind::UPDATE ||
         stmt.kind == ast::StmtKind::DELETE);
    if (!mdl_cache_eligible) {
      return session->AcquireStatementMdl(owner_id, stmt, mdl_ctx,
                                          /*force_share=*/false,
                                          /*out_locked=*/nullptr,
                                          out_verified_ddl_epoch);
    }

    const std::vector<std::string>& cur_search_path =
        session->config_.effective().search_path;

    if (opts.plan_cache->cached_stmt_mdl.has_value()) {
      CachedStmtMdl& cached = *opts.plan_cache->cached_stmt_mdl;
      if (cached.search_path == cur_search_path &&
          PlanCacheManager::ValidateDependencies(cat_view, &cached.deps)) {
        LockManager* const lm = txn_mgr->lock_manager();
        const size_t undo_mark =
            (lm != nullptr) ? lm->CaptureUndoMark(owner_id) : 0;

        if (Status acq_st = session->txn_ctrl_.mdl_planner().AcquireMdlTargets(
                owner_id, cached.targets, mdl_ctx, &cached.encoded_keys);
            !acq_st.ok()) {
          return acq_st;
        }

        // Post-lock verification (1 atomic load on the uncontended path):
        // sample `verified_ddl_epoch` strictly BEFORE `ValidateDependencies`
        // so any concurrent DDL committing during or after verification is
        // caught by the caller's post-snapshot epoch check.
        const uint64_t verified_ddl_epoch = cat_view.ddl_epoch();
        if (verified_ddl_epoch == cached.deps.validated_ddl_epoch ||
            PlanCacheManager::ValidateDependencies(cat_view, &cached.deps)) {
          if (out_verified_ddl_epoch != nullptr) {
            *out_verified_ddl_epoch = verified_ddl_epoch;
          }
          ++opts.plan_cache->total_mdl_cache_hits;
          return Status::Ok();
        }

        if (lm != nullptr) {
          lm->RollbackToUndoMark(owner_id, undo_mark);
        }
        opts.plan_cache->cached_stmt_mdl.reset();
      } else {
        opts.plan_cache->cached_stmt_mdl.reset();
      }
    }

    const uint64_t pre_lock_ddl_epoch = cat_view.ddl_epoch();
    std::vector<MdlLockTarget> locked_targets;
    if (Status mdl_st = session->AcquireStatementMdl(
            owner_id, stmt, mdl_ctx, /*force_share=*/false, &locked_targets,
            out_verified_ddl_epoch);
        !mdl_st.ok()) {
      return mdl_st;
    }

    // Only populate `cached_stmt_mdl` when no concurrent DDL committed while
    // acquiring statement MDL or while building the MDL dependency fingerprint.
    // Checking `deps->validated_ddl_epoch == pre_lock_ddl_epoch` AND
    // `cat_view.ddl_epoch() == pre_lock_ddl_epoch` closes the pre-walk,
    // mid-walk, and post-walk TOCTOU windows where an unqualified table/view
    // could become shadowed in an earlier `search_path` schema between
    // `AcquireStatementMdl` and `TryBuildMdlDependencySet`.
    if (cat_view.ddl_epoch() == pre_lock_ddl_epoch) {
      if (auto deps = PlanCacheManager::TryBuildMdlDependencySet(
              stmt, locked_targets, cat_view);
          deps.has_value() && deps->validated_ddl_epoch == pre_lock_ddl_epoch &&
          cat_view.ddl_epoch() == pre_lock_ddl_epoch) {
        std::vector<std::string> encoded_keys;
        encoded_keys.reserve(locked_targets.size());
        for (const MdlLockTarget& target : locked_targets) {
          encoded_keys.push_back(
              MetadataLockPlanner::EncodeMdlTargetKey(target));
        }
        opts.plan_cache->cached_stmt_mdl = CachedStmtMdl{
            std::move(locked_targets),
            std::move(encoded_keys),
            std::move(*deps),
            cur_search_path,
        };
      }
    }
    return Status::Ok();
  };

  // ---------------------------------------------------------------------------
  // Case 1: IDLE Autocommit Statement (Query, DML, or Autocommit DDL)
  // ---------------------------------------------------------------------------
  if (session->txn_ctrl_.txn_state() == Session::TxnState::IDLE) {
    const TxnCharacteristics& def_chars = session->config_.default_txn_chars();
    if (opts.check_read_only) {
      if (Status ro_st =
              Session::CheckReadOnlyReject(stmt, def_chars.access_mode);
          !ro_st.ok()) {
        return ro_st;
      }
    }

    const int64_t stmt_start_pg_usecs = session->active_stmt_start_pg_usecs_;
    if (opts.is_ddl) {
      constexpr int kMaxDdlRecheckRetries = 8;
      std::unique_ptr<Transaction> owned_txn;

      for (int attempt = 0; attempt <= kMaxDdlRecheckRetries; ++attempt) {
        const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
        ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

        const MdlExecContext mdl_ctx = session->BuildMdlExecContext(
            /*viewer_txn=*/nullptr, /*use_latest_committed=*/true);
        uint64_t verified_ddl_epoch = 0;
        if (Status mdl_st = session->AcquireStatementMdl(
                owner_id, stmt, mdl_ctx, /*force_share=*/false,
                /*out_locked=*/nullptr, &verified_ddl_epoch);
            !mdl_st.ok()) {
          if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            session->AbortForTermination();
          }
          return mdl_st;
        }

        // Every autocommit DDL runs through an implicit `READ_COMMITTED` /
        // `READ_WRITE` transaction adopting `owner_id`, unifying standalone and
        // explicit-transaction DDL on the same `cf_meta` + `TxnDdlJournal` path.
        owned_txn = txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                                   AccessMode::READ_WRITE,
                                   /*deferrable=*/false, session->conn_id_,
                                   owner_id, stmt_start_pg_usecs);
        if (!owned_txn) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "TxnStatementScope failed to begin implicit DDL transaction");
        }
        owner_guard.Disarm();

        // Compare against `verified_ddl_epoch` (sampled strictly BEFORE the
        // post-lock verification pass inside `AcquireClosureMdl`) so any DDL
        // committing during or after verification triggers a clean retry
        // without starving waiters unblocked by a committing DDL.
        if (catalog == nullptr || catalog->ddl_epoch() == verified_ddl_epoch) {
          break;
        }

        txn_mgr->Abort(owned_txn.get());
        owned_txn.reset();
      }

      if (!owned_txn) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent DDL");
      }

      session->last_txn_id_ = owned_txn->txn_id();
      Transaction* raw_txn = owned_txn.get();
      if (session->activity_) {
        session->activity_->OnTransactionStart(
            raw_txn->txn_id(), raw_txn->read_ts(), raw_txn->start_pg_usecs());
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
    // `Begin(..., owner_id)` inside a bounded `verified_ddl_epoch` recheck loop
    // so `read_ts_` and MDL targets stay consistent across concurrent DDL.
    std::unique_ptr<Transaction> owned_txn;
    if (lock_free_admin || defer_mdl) {
      if (session->activity_) {
        if (Status st = session->activity_->CheckCancelled(); !st.ok()) {
          if (st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            session->AbortForTermination();
          }
          return st;
        }
      }

      const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);
      owned_txn =
          txn_mgr->Begin(def_chars.isolation_level, def_chars.access_mode,
                         def_chars.deferrable, session->conn_id_, owner_id,
                         stmt_start_pg_usecs);
      if (!owned_txn) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "TxnStatementScope failed to begin autocommit transaction");
      }
      owner_guard.Disarm();
    } else {
      constexpr int kMaxDdlRecheckRetries = 8;
      for (int attempt = 0; attempt <= kMaxDdlRecheckRetries; ++attempt) {
        const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
        ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

        const MdlExecContext mdl_ctx = session->BuildMdlExecContext(
            /*viewer_txn=*/nullptr, /*use_latest_committed=*/true);
        uint64_t verified_ddl_epoch = 0;
        if (Status mdl_st = acquire_stmt_mdl(owner_id, /*viewer_txn=*/nullptr,
                                             mdl_ctx, &verified_ddl_epoch);
            !mdl_st.ok()) {
          if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            session->AbortForTermination();
          }
          return mdl_st;
        }

        owned_txn =
            txn_mgr->Begin(def_chars.isolation_level, def_chars.access_mode,
                           def_chars.deferrable, session->conn_id_, owner_id,
                           stmt_start_pg_usecs);
        if (!owned_txn) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "TxnStatementScope failed to begin autocommit transaction");
        }
        owner_guard.Disarm();

        if (catalog == nullptr || catalog->ddl_epoch() == verified_ddl_epoch) {
          break;
        }

        txn_mgr->Abort(owned_txn.get());
        owned_txn.reset();
        if (opts.plan_cache != nullptr) {
          opts.plan_cache->cached_stmt_mdl.reset();
        }
      }

      if (!owned_txn) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent DDL");
      }
    }

    session->last_txn_id_ = owned_txn->txn_id();
    Transaction* raw_txn = owned_txn.get();
    if (session->activity_) {
      session->activity_->OnTransactionStart(
          raw_txn->txn_id(), raw_txn->read_ts(), raw_txn->start_pg_usecs());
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
        const MdlExecContext mdl_ctx = session->BuildMdlExecContext(
            scope.txn(), /*use_latest_committed=*/false);
        if (Status mdl_st =
                acquire_stmt_mdl(scope.txn()->txn_id(), scope.txn(), mdl_ctx);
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
  Transaction* const active_txn = session->txn_ctrl_.active_txn();
  if (active_txn == nullptr) {
    session->txn_ctrl_.set_txn_state(Session::TxnState::FAILED_TXN);
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session missing active transaction");
  }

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

  // Preserve `READ COMMITTED` ordering (acquire MDL strictly BEFORE
  // `BeginStatement()` so any statement waiting behind DDL refreshes `read_ts_`
  // past that DDL) wrapped in a bounded lock-and-recheck loop. Because
  // `active_txn->read_ts_` still holds the previous statement's timestamp prior
  // to `BeginStatement()`, resolve MDL targets and `cached_stmt_mdl`
  // dependencies against `LatestSnapshotWithRyow(active_txn)`.
  if (active_txn->isolation_level() == IsolationLevel::READ_COMMITTED) {
    LockManager* const lm = txn_mgr->lock_manager();
    constexpr int kMaxDdlRecheckRetries = 8;
    bool acquired = false;

    for (int attempt = 0; attempt <= kMaxDdlRecheckRetries; ++attempt) {
      const size_t stmt_mdl_undo_mark =
          (lm != nullptr) ? lm->CaptureUndoMark(active_txn->txn_id()) : 0;

      const MdlExecContext mdl_ctx = session->BuildMdlExecContext(
          active_txn, /*use_latest_committed=*/true);
      uint64_t verified_ddl_epoch = 0;
      if (Status mdl_st = acquire_stmt_mdl(active_txn->txn_id(), active_txn,
                                           mdl_ctx, &verified_ddl_epoch);
          !mdl_st.ok()) {
        active_txn->RollbackStatement();
        if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          session->AbortForTermination();
          return mdl_st;
        }
        return session->FailInTxn(std::move(mdl_st));
      }

      active_txn->MarkQueryExecuted();
      txn_mgr->BeginStatement(active_txn);

      if (catalog == nullptr || catalog->ddl_epoch() == verified_ddl_epoch) {
        acquired = true;
        break;
      }

      // Concurrent DDL committed between MDL grant and `BeginStatement()`
      // (e.g., a newly created shadowing table in `search_path`): roll back
      // only this statement's MDL locks and retry against the fresh catalog.
      if (lm != nullptr) {
        lm->RollbackToUndoMark(active_txn->txn_id(), stmt_mdl_undo_mark);
      }
      if (opts.plan_cache != nullptr) {
        opts.plan_cache->cached_stmt_mdl.reset();
      }
    }

    if (!acquired) {
      active_txn->RollbackStatement();
      return session->FailInTxn(
          Status::Error(SqlState::SERIALIZATION_FAILURE,
                        "could not serialize access due to concurrent DDL"));
    }
  } else {
    // `REPEATABLE READ` / `SERIALIZABLE`: `active_txn->read_ts_` is pinned for
    // the transaction; resolve MDL against the transaction's visible snapshot
    // (with historical `RENAME` dual-locking in `MetadataLockPlanner`).
    const MdlExecContext mdl_ctx = session->BuildMdlExecContext(
        active_txn, /*use_latest_committed=*/false);
    if (Status mdl_st =
            acquire_stmt_mdl(active_txn->txn_id(), active_txn, mdl_ctx);
        !mdl_st.ok()) {
      active_txn->RollbackStatement();
      if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        session->AbortForTermination();
        return mdl_st;
      }
      return session->FailInTxn(std::move(mdl_st));
    }

    active_txn->MarkQueryExecuted();
    txn_mgr->BeginStatement(active_txn);
  }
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
    if (sess != nullptr && sess->notify_state_ != nullptr) {
      sess->notify_state_->RollbackStatement();
    }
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
        sess->txn_ctrl_.set_txn_state(Session::TxnState::FAILED_TXN);
      }
    }
    return stmt_st;
  }

  if (is_idle && local_owned && txn_mgr != nullptr) {
    SessionActivity* const activity =
        (sess != nullptr) ? sess->activity_.get() : nullptr;
    if (Status commit_st =
            txn_mgr->Commit(local_owned.get(), catalog, activity);
        !commit_st.ok()) {
      if (sess != nullptr && sess->notify_state_ != nullptr) {
        sess->notify_state_->RollbackStatement();
      }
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
    if (sess != nullptr && sess->notify_state_ != nullptr) {
      sess->notify_state_->OnCommit();
    }
  } else if (sess != nullptr && sess->notify_state_ != nullptr) {
    sess->notify_state_->CommitStatement();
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
  if (sess != nullptr && sess->notify_state_ != nullptr) {
    sess->notify_state_->RollbackStatement();
  }

  if (is_idle && local_owned) {
    if (sess != nullptr && sess->db_ != nullptr &&
        sess->db_->txn_manager() != nullptr) {
      sess->db_->txn_manager()->Abort(local_owned.get());
    }
    local_owned.reset();
    if (sess != nullptr && sess->activity_) {
      sess->activity_->OnTransactionEnd();
    }
  } else if (!is_idle && fail_in_txn && sess != nullptr) {
    sess->txn_ctrl_.MarkFailedIfActive();
  }
}

Status TxnStatementScope::Fail(Status err) noexcept {
  if (err.ok()) {
    return err;
  }

  const bool is_admin_shutdown = (err.sql_state() == SqlState::ADMIN_SHUTDOWN);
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
