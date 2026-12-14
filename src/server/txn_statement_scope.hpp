#pragma once

// =============================================================================
// server/txn_statement_scope.hpp — Moveable RAII Statement Transaction Scope
// =============================================================================
//
// Unifies the statement-level transaction, Metadata Lock (MDL), and
// `SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot lifecycle across all
// `Session` execution paths:
//   - `Session::ExecuteInIdleState` (auto-commit DML / `SELECT`)
//   - `Session::ExecuteInActiveTxnState` (transactional DDL & DML / `SELECT`)
//   - `Session::ExecuteDdl` (auto-commit DDL with catalog commit)
//   - `Session::OpenStreamingQuery` / `FinishStreamingState` /
//     `AbortStreamingState` (moved directly into `StreamingQueryState`)
//
// Ordering & Lifetime Invariants:
//   1. `SERIALIZABLE READ ONLY DEFERRABLE` ALWAYS executes
//      `EnsureSafeSnapshot()` strictly BEFORE acquiring statement MDL so
//      sleeping on `SsiManager::State::cv` holds zero MDL locks and cannot
//      deadlock against concurrent RW DDL.
//   2. Lock-free admin `SELECT`s (`pg_locks`, `pg_stat_activity`, `pg_sleep`,
//      `pg_cancel_backend`, etc.) bypass MDL and `EnsureSafeSnapshot()` in
//      `IDLE` autocommit mode so monitoring never stalls.
//   3. Inside `StreamingQueryState`, `TxnStatementScope` MUST be declared
//      strictly BEFORE `std::unique_ptr<PipelineExecutor> executor` so C++
//      reverse-order destruction closes all `TxnIterator`s before the owning
//      `Transaction` commits or aborts.
//   4. On `SqlState::ADMIN_SHUTDOWN` (`57P01`), `Commit()` and `Fail()` copy
//      all needed pointers to the stack and disarm `*this` strictly BEFORE
//      invoking `Session::AbortForTermination()`, which may erase `portals_`
//      or `simple_stream_` and destroy the enclosing `StreamingQueryState`.
// =============================================================================

#include <memory>

#include "common/base/status.hpp"

namespace rocksql {

struct PlanCacheState;
class Session;
class Transaction;

namespace ast {
struct Statement;
}  // namespace ast

// Configuration flags selecting autocommit DDL vs query/DML lifecycle nuances.
struct TxnScopeOptions {
  // When true in `IDLE` state, opens a `READ_COMMITTED` / `READ_WRITE`
  // autocommit transaction and commits with `Database::catalog()`.
  bool is_ddl = false;

  // When true in `IDLE` state, allows `Session::IsLockFreeAdminSelect` queries
  // to skip MDL and `EnsureSafeSnapshot()`.
  bool allow_lock_free_admin = true;

  // When true, validates `Session::CheckReadOnlyReject` upfront before
  // acquiring any MDL locks or safe snapshots.
  bool check_read_only = true;

  // Optional prepared-statement `PlanCacheState` enabling per-table validated
  // reuse of canonicalized statement MDL targets (`cached_stmt_mdl`).
  PlanCacheState* plan_cache = nullptr;
};

// Move-only RAII scope managing a single statement's transaction/MDL lifecycle.
class TxnStatementScope {
 public:
  enum class Mode {
    NONE,
    IDLE_AUTOCOMMIT,
    EXPLICIT_IN_TXN,
  };

  TxnStatementScope() noexcept = default;
  ~TxnStatementScope() noexcept;

  TxnStatementScope(const TxnStatementScope&) = delete;
  TxnStatementScope& operator=(const TxnStatementScope&) = delete;

  TxnStatementScope(TxnStatementScope&& other) noexcept;
  TxnStatementScope& operator=(TxnStatementScope&& other) noexcept;

  // Enters a statement transaction scope for `stmt` on `session` (dispatching
  // on `session->txn_state()` between `IDLE_AUTOCOMMIT` and `EXPLICIT_IN_TXN`).
  // Handles read-only rejection, safe-snapshot-before-MDL ordering, MDL
  // acquisition, `MarkQueryExecuted()`, and `BeginStatement()`.
  [[nodiscard]] static Result<TxnStatementScope> BeginForStatement(
      Session* session, const ast::Statement& stmt,
      const TxnScopeOptions& opts = {});

  // Commits the statement (`txn->CommitStatement()`) and, in `IDLE_AUTOCOMMIT`,
  // commits the owned transaction (`TxnManager::Commit`, passing `catalog` for
  // DDL). Disarms `*this` strictly before any `ADMIN_SHUTDOWN` termination.
  [[nodiscard]] Status Commit();

  // Aborts the statement (`txn->RollbackStatement()`) and, in
  // `IDLE_AUTOCOMMIT`, aborts and releases the owned transaction. In
  // `EXPLICIT_IN_TXN`, transitions `IN_TXN -> FAILED_TXN` iff `fail_in_txn` is
  // true. Safe to call repeatedly; no-op when already disarmed.
  void Abort(bool fail_in_txn) noexcept;

  // Convenience failure path for statement errors while armed: aborts the
  // statement (and triggers `Session::AbortForTermination()` on
  // `ADMIN_SHUTDOWN` strictly after disarming `*this`), returning `err`.
  [[nodiscard]] Status Fail(Status err) noexcept;

  // Disarms an `EXPLICIT_IN_TXN` scope without dereferencing `txn_` when the
  // owning `Session`'s `active_txn_` was already aborted and destroyed by an
  // earlier `ADMIN_SHUTDOWN` termination (e.g. in `CloseAllStreamingPortals`).
  void DisarmAfterExternalAbort() noexcept {
    armed_ = false;
    txn_ = nullptr;
  }

  [[nodiscard]] Transaction* txn() const noexcept { return txn_; }
  [[nodiscard]] bool is_idle_autocommit() const noexcept {
    return mode_ == Mode::IDLE_AUTOCOMMIT;
  }
  [[nodiscard]] bool is_armed() const noexcept { return armed_; }
  [[nodiscard]] Mode mode() const noexcept { return mode_; }

 private:
  TxnStatementScope(Session* session, Mode mode, Transaction* txn,
                    std::unique_ptr<Transaction> owned_txn,
                    bool commit_catalog) noexcept;

  Session* session_ = nullptr;
  Mode mode_ = Mode::NONE;
  Transaction* txn_ = nullptr;
  std::unique_ptr<Transaction> owned_txn_;
  bool commit_catalog_ = false;
  bool armed_ = false;
};

}  // namespace rocksql
