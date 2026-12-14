#pragma once

// =============================================================================
// server/session_txn.hpp — Explicit Transaction, MDL & Savepoint Controller
// =============================================================================
//
// Encapsulates the per-session transaction block state machine (`IDLE` /
// `IN_TXN` / `FAILED_TXN`), active explicit `Transaction` ownership, Metadata
// Lock (MDL) planning/acquisition, `SERIALIZABLE READ ONLY DEFERRABLE` safe-
// snapshot waiting, savepoint lifecycle, idle-in-transaction timeout tracking,
// and administrator-initiated termination cleanup.
//
// Header Firewall Invariant:
//   This header NEVER includes `txn/txn.hpp`, `server/session_internal.hpp`,
//   `server/session.hpp`, or `server/wire/*`. `Transaction` is forward-declared
//   and destroyed out-of-line in `session_txn.cpp`.
//
// Reverse-Order Teardown Invariant:
//   Inside `Session`, `txn_ctrl_` is declared STRICTLY AFTER `activity_` and
//   `notify_state_`, and STRICTLY BEFORE `extended_reg_`, `stream_runner_`,
//   and `copy_coord_`. Both explicit `AbortAndResetExplicitTxn()` and C++
//   member destruction therefore tear down every wire COPY handle, Simple Query
//   stream, and streaming `Portal` strictly BEFORE aborting or destroying
//   `active_txn_`, ensuring zero `TxnIterator`s ever outlive their owning
//   `Transaction`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "common/base/sql_enums.hpp"
#include "common/base/status.hpp"
#include "server/metadata_lock_planner.hpp"

namespace rocksql {

struct BoundStatement;
class Catalog;
class LockManager;
struct QueryResult;
class Session;
class Transaction;

namespace ast {
struct BeginStmt;
struct CommitStmt;
struct ReleaseSavepointStmt;
struct SavepointStmt;
struct SetTransactionStmt;
struct Statement;
}  // namespace ast

// Per-session coordinator for explicit transactions, savepoints, MDL locking,
// safe snapshots, idle-in-transaction timeout enforcement, and termination.
class SessionTxnController {
 public:
  // PostgreSQL v3 ReadyForQuery transaction block state (`'I'`, `'T'`, `'E'`).
  enum class TxnState {
    IDLE,
    IN_TXN,
    FAILED_TXN,
  };

  SessionTxnController(Catalog* catalog, LockManager* lock_manager) noexcept;
  ~SessionTxnController();

  SessionTxnController(const SessionTxnController&) = delete;
  SessionTxnController& operator=(const SessionTxnController&) = delete;
  SessionTxnController(SessionTxnController&&) = delete;
  SessionTxnController& operator=(SessionTxnController&&) = delete;

  // ---------------------------------------------------------------------------
  // State Accessors & Protocol Status Reporting
  // ---------------------------------------------------------------------------

  [[nodiscard]] TxnState txn_state() const noexcept { return txn_state_; }
  void set_txn_state(TxnState state) noexcept { txn_state_ = state; }
  void MarkFailedIfActive() noexcept {
    if (txn_state_ == TxnState::IN_TXN) {
      txn_state_ = TxnState::FAILED_TXN;
    }
  }

  [[nodiscard]] Transaction* active_txn() const noexcept {
    return active_txn_.get();
  }
  [[nodiscard]] uint64_t active_txn_id() const noexcept;

  [[nodiscard]] MetadataLockPlanner& mdl_planner() noexcept {
    return mdl_planner_;
  }
  [[nodiscard]] const MetadataLockPlanner& mdl_planner() const noexcept {
    return mdl_planner_;
  }

  // Returns PostgreSQL v3 `ReadyForQuery` status byte: `'I'`, `'T'`, or `'E'`.
  [[nodiscard]] char TransactionStatusChar() const noexcept;

  // Returns `pg_stat_activity.state` string for non-active idle states.
  [[nodiscard]] std::string_view IdleStateName() const noexcept;

  // ---------------------------------------------------------------------------
  // Static Statement Classifiers & Read-Only Enforcement
  // ---------------------------------------------------------------------------

  [[nodiscard]] static bool IsTxnEndStatement(
      const ast::Statement& stmt) noexcept;
  [[nodiscard]] static bool IsRollbackToSavepointStatement(
      const ast::Statement& stmt) noexcept;
  [[nodiscard]] static bool IsLockFreeAdminSelect(const ast::Statement& stmt);
  [[nodiscard]] static Status CheckReadOnlyReject(const ast::Statement& stmt,
                                                  AccessMode mode);

  // ---------------------------------------------------------------------------
  // Error Transitions & Safe-Snapshot Negotiation
  // ---------------------------------------------------------------------------

  [[nodiscard]] Status FailInTxn(Status err) noexcept;
  [[nodiscard]] Status HandleParseError(Status err);

  [[nodiscard]] bool NeedsSafeSnapshot(const Session& session,
                                       const Transaction* txn) const noexcept;
  [[nodiscard]] Status EnsureSafeSnapshot(Session& session, Transaction* txn);

  // ---------------------------------------------------------------------------
  // Statement & Post-Bind MDL Acquisition
  // ---------------------------------------------------------------------------

  [[nodiscard]] MdlExecContext BuildMdlExecContext(
      const Session& session, Transaction* viewer_txn = nullptr,
      bool use_latest_committed = false) const noexcept;

  [[nodiscard]] Status AcquireMdlTargets(
      const Session& session, uint64_t owner_id,
      const std::vector<MdlLockTarget>& targets);

  [[nodiscard]] Status AcquireStatementMdl(
      const Session& session, uint64_t owner_id, const ast::Statement& stmt,
      const MdlExecContext& mdl_ctx, bool force_share = false,
      std::vector<MdlLockTarget>* out_locked = nullptr,
      uint64_t* out_verified_ddl_epoch = nullptr);

  [[nodiscard]] Status AcquireStatementMdl(
      const Session& session, uint64_t owner_id, const ast::Statement& stmt,
      bool force_share = false,
      std::vector<MdlLockTarget>* out_locked = nullptr,
      uint64_t* out_verified_ddl_epoch = nullptr);

  [[nodiscard]] Status AcquirePostBindDmlSequenceMdl(
      const Session& session, uint64_t owner_id, const BoundStatement& bound,
      std::vector<MdlLockTarget>* out_seq_targets = nullptr);

  // ---------------------------------------------------------------------------
  // Explicit Transaction & Savepoint Lifecycle
  // ---------------------------------------------------------------------------

  [[nodiscard]] Result<QueryResult> BeginExplicitTxn(
      Session* session, const ast::BeginStmt& stmt);

  [[nodiscard]] Status BeginChainedTxn(Session* session,
                                       TxnCharacteristics chars);

  [[nodiscard]] Result<QueryResult> ExecuteCommitExplicitTxn(
      Session* session, const ast::CommitStmt& stmt);

  [[nodiscard]] Result<QueryResult> ExecuteAbortOrRollback(
      Session* session, bool chain, std::string_view reason);

  [[nodiscard]] Result<QueryResult> ExecuteSavepoint(
      Session* session, const ast::SavepointStmt& stmt);

  [[nodiscard]] Result<QueryResult> ExecuteReleaseSavepoint(
      Session* session, const ast::ReleaseSavepointStmt& stmt);

  [[nodiscard]] Result<QueryResult> ExecuteRollbackToSavepoint(
      Session* session, std::string_view name);

  [[nodiscard]] Result<QueryResult> ExecuteSetTransaction(
      Session* session, const ast::SetTransactionStmt& stmt);

  void AbortAndResetExplicitTxn(Session* session,
                                std::string_view reason = "rollback");

  // ---------------------------------------------------------------------------
  // Idle-In-Transaction Timeout, Termination & `pg_stat_activity` Sync
  // ---------------------------------------------------------------------------

  void OnIdleInTransactionTimeout(Session* session);
  void AbortForTermination(Session* session);
  [[nodiscard]] Status CheckSessionAliveAndIdleTimeout(Session* session);
  void RefreshIdleInTxnTimer() noexcept;
  void SyncActivityTxnState(Session* session) noexcept;
  void OnNonQueryProtocolStepEnd(Session* session) noexcept;

 private:
  // Per-statement Metadata Lock (MDL) acquisition coordinator.
  MetadataLockPlanner mdl_planner_{nullptr, nullptr};

  // Active explicit transaction (`nullptr` in `IDLE`; non-null in `IN_TXN` and
  // `FAILED_TXN` until `COMMIT` / `ROLLBACK` / termination).
  std::unique_ptr<Transaction> active_txn_;
  TxnState txn_state_ = TxnState::IDLE;

  // Steady-clock timestamp (ns) when the session last finished work while
  // `txn_state_ != IDLE` (`0` when `IDLE`), used for embedded lazy
  // `idle_in_transaction_session_timeout` enforcement.
  int64_t idle_in_txn_since_ns_ = 0;

  // Last explicit transaction ID published to `SessionActivity`, used to avoid
  // overwriting `pg_stat_activity.xact_start` between statements of the same
  // transaction block.
  uint64_t activity_txn_id_ = 0;
};

}  // namespace rocksql
