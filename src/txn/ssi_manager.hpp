#pragma once

// =============================================================================
// txn/ssi_manager.hpp — Serializable Snapshot Isolation (SSI) Manager
// =============================================================================
//
// Coordinates PostgreSQL-compatible Serializable Snapshot Isolation (Cahill et
// al. / Ports & Grittner, VLDB 2012) over RockSQL's single-node MVCC +
// MemComparable LSM keyspace:
//
//   1. Non-Blocking Byte-Range SIRead Predicate Locks:
//        - Recorded at RockSQL's universal MVCC read funnel (`OnReadPoint`
//          and `OnReadRange`) ONLY for active non-exempt `SERIALIZABLE`
//          transactions (zero overhead for `READ COMMITTED` / `REPEATABLE READ`).
//        - Point keys and half-open `[start_key, end_key)` byte ranges are
//          bucketed by `table_id` (via `DecodeKeyTableId`). Full table prefix
//          scans (`PhysicalSeqScan`) acquire an O(1) table-level lock directly,
//          and per-table predicate locks automatically escalate to a single
//          table lock once `point_keys.size() + ranges.size() >=
//          max_pred_locks_per_table_` (default 256) to strictly bound memory.
//        - Per PostgreSQL semantics, SIRead locks are NEVER released on
//          statement rollback or `ROLLBACK TO SAVEPOINT`, because the outer
//          transaction already observed those values.
//
//   2. `rw-antidependency` & Dangerous-Structure Detection (`40001`):
//        - Tracks `rw-antidependency` edges (`T_reader --rw--> T_writer`)
//          between concurrent `SERIALIZABLE` transactions across reads and
//          two-phase read-write commits (`ValidateCommit` -> RocksDB WAL batch
//          -> `global_ts_` store -> `FinalizeCommit`).
//        - `ValidateCommit` is strictly pure on failure: returning SQLSTATE
//          `40001` leaves `state_->txns` and all surviving peers' conflict edges
//          completely untouched.
//        - Detects all three dangerous-structure patterns (`T1 --rw--> T2
//          --rw--> T3`, covering 2-txn Write Skew when `T1 == T3`, 3-txn
//          cycles in all commit orders, and Fekete's 3-txn Read-Only Anomaly),
//          applying the exact read-only optimization (`IsReadOnly(T1) &&
//          T1.read_ts < T3.commit_ts` cannot close a cycle) to eliminate false
//          positives on older read-only snapshots.
//
//   3. Zero-Polling `READ ONLY DEFERRABLE` Safe Snapshot (`AcquireSafeSnapshot`):
//        - Samples candidate snapshot `S` via `pin_snapshot_fn()` under
//          `state_->mu`, collects the `wait_set` of concurrent `ACTIVE`
//          read-write `SERIALIZABLE` transactions, and waits on `state_->cv`
//          with an RAII waiter pin guard and `ScopedWaitCancelCallback`
//          registered strictly outside `state_->mu` (honor `57P01` > `57014`).
//        - Retries with a fresh `S` if any waited-on RW transaction committed
//          with `min_committed_out_ts <= S`. Once safe, marks the reader exempt
//          and removes it from SSI tracking.
//
//   4. Deterministic Post-Commit Retention & Pruning (`CleanupCommittedLocked`):
//        - Retains committed `SsiTxn` records ONLY while an active non-exempt
//          `SERIALIZABLE` transaction can overlap them (`finished_at_global_ts >
//          min_active_read_ts`) or while an in-flight `AcquireSafeSnapshot`
//          waiter is inspecting its `wait_set`, automatically pruning back to 0
//          entries when idle.
//
// Global Engine Lock Hierarchy (Strict DAG — Zero Nesting Cycles):
//   `LockManager` MDL -> `Catalog::cache_mu_` -> `[TxnManager Active Leader Role]` ->
//   `SsiManager::State::mu` -> `ActiveTxnRegistry::mu` (leaf).
//   `LockManager::State::mu` and `SessionActivity::mu_` are never held together
//   with `SsiManager::State::mu`.
// =============================================================================

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/session_activity.hpp"
#include "common/status.hpp"

namespace rocksql {

// Point-in-time snapshot entry representing one active or post-commit-retained
// SIRead predicate lock for `pg_catalog.pg_locks` (`mode = 'SIReadLock'`).
struct SsiLockSnapshotEntry {
  uint64_t txn_id = 0;
  uint32_t session_pid = 0;  // 0 (rendered NULL) once committed & retained
  uint32_t table_id = 0;
  bool is_tuple_granularity = false;  // true -> "tuple"; false -> "relation"
};

// Pure validation output produced by `SsiManager::ValidateCommit` before
// submitting RocksDB mutations, and applied atomically by `FinalizeCommit`
// (or `FinalizeCommitBatch`) after `WriteBatch` succeeds and timestamps are
// published.
struct SsiPreparedCommit {
  std::vector<uint64_t> new_in_conflicts;
  std::vector<uint64_t> txns_to_doom;
};

// Input payload describing one accepted `SERIALIZABLE` read-write transaction
// inside a coalesced group-commit batch, finalized atomically in ascending
// `commit_ts` order by `SsiManager::FinalizeCommitBatch`.
struct SsiBatchCommitItem {
  uint64_t txn_id = 0;
  uint64_t commit_ts = 0;
  std::unordered_map<uint32_t, std::vector<std::string>>
      written_keys_by_table;
  SsiPreparedCommit prepared;
  std::unordered_set<uint32_t> dropped_table_ids;
};

class SsiManager {
 public:
  static constexpr size_t kDefaultMaxPredLocksPerTable = 256;

  explicit SsiManager(
      size_t max_pred_locks_per_table = kDefaultMaxPredLocksPerTable);
  ~SsiManager() = default;

  SsiManager(const SsiManager&) = delete;
  SsiManager& operator=(const SsiManager&) = delete;
  SsiManager(SsiManager&&) = delete;
  SsiManager& operator=(SsiManager&&) = delete;

  // Extracts the big-endian `table_id` from a `KeyCodec`-encoded table row
  // (`[0x01][table_id:4B]...`) or index (`[0x02][table_id:4B]...`) logical key,
  // returning `0` for synthetic keys that do not carry a valid codec prefix.
  [[nodiscard]] static uint32_t DecodeKeyTableId(
      std::string_view logical_key) noexcept;

  // Registers an active `SERIALIZABLE` transaction with an already-sampled
  // `read_ts`.
  void RegisterTxn(uint64_t txn_id, uint32_t session_pid, uint64_t read_ts,
                   bool declared_read_only, bool deferrable);

  // Atomically samples `read_ts` via `sample_read_ts_fn()` while holding
  // `state_->mu` (enforcing `SsiManager::State::mu -> ActiveTxnRegistry::mu`
  // ordering to eliminate Begin/Commit snapshot races) and registers `txn_id`.
  void RegisterTxnWithSnapshot(
      uint64_t txn_id, uint32_t session_pid, bool declared_read_only,
      bool deferrable, const std::function<uint64_t()>& sample_read_ts_fn);

  // Updates `declared_read_only` / `deferrable` for an active `SERIALIZABLE`
  // transaction prior to its first query. When transitioning `READ_ONLY ->
  // READ_WRITE`, callers pass `refresh_read_ts_fn` so `read_ts_` is refreshed
  // atomically under `state_->mu -> registry_->mu`; transitioning `READ_WRITE ->
  // READ_ONLY` wakes any `DEFERRABLE` waiters after releasing `state_->mu`.
  void UpdateTxnModes(
      uint64_t txn_id, bool declared_read_only, bool deferrable,
      const std::function<uint64_t()>* refresh_read_ts_fn = nullptr);

  // Records a point SIRead lock on `logical_key` and checks concurrent
  // committed RW transactions (`Tw.commit_ts > Tr.read_ts`) for `Tr --rw--> Tw`
  // conflicts and immediate Pattern B dangerous structures (`40001`).
  [[nodiscard]] Status OnReadPoint(uint64_t txn_id,
                                   std::string_view logical_key);

  // Records a half-open byte-range `[start_key, end_key)` SIRead lock (or O(1)
  // table lock for full-table scans) and checks concurrent committed RW
  // transactions for `Tr --rw--> Tw` conflicts and immediate Pattern B (`40001`).
  [[nodiscard]] Status OnReadRange(uint64_t txn_id, std::string_view start_key,
                                   std::string_view end_key);

  // Validates and transitions a `SERIALIZABLE` transaction committing with zero
  // buffered writes (`write_buffer_.Empty()`). Checks `doomed` and Pattern B,
  // retains `SsiTxn` (with `committed_read_only = true`) while overlapping
  // active `SERIALIZABLE` transactions exist, runs pruning, and wakes waiters.
  [[nodiscard]] Status OnReadOnlyCommit(uint64_t txn_id,
                                        uint64_t current_global_ts);

  // Pure Phase-1 read-write commit validation under `[TxnManager Active Leader
  // Role]` BEFORE writing RocksDB. Discovers `R --rw--> T` edges and checks Patterns
  // A, B, and C (including table-level conflicts when `dropped_table_ids`
  // removes tables observed by `R`). If returning `40001`, performs ZERO
  // mutations to `state_->txns` or any peer's conflict edges.
  [[nodiscard]] Status ValidateCommit(
      uint64_t txn_id, uint64_t candidate_commit_ts,
      const std::unordered_map<uint32_t, std::vector<std::string>>&
          written_keys_by_table,
      SsiPreparedCommit* prepared,
      const std::unordered_set<uint32_t>& dropped_table_ids = {});

  // Phase-2 commit publication called strictly AFTER RocksDB `WriteBatch`
  // succeeds and `global_ts_` is published. Applies `prepared` edges/dooms,
  // reconciles any concurrent active reader arriving between `ValidateCommit`
  // and `FinalizeCommit`, transitions `T` to `COMMITTED`, stores
  // `written_keys_by_table` and `dropped_table_ids`, prunes obsolete records,
  // and notifies `cv`.
  void FinalizeCommit(
      uint64_t txn_id, uint64_t commit_ts,
      std::unordered_map<uint32_t, std::vector<std::string>>
          written_keys_by_table,
      const SsiPreparedCommit& prepared,
      const std::unordered_set<uint32_t>& dropped_table_ids = {});

  // Phase-2 batch commit publication called strictly AFTER a coalesced RocksDB
  // `WriteBatch` succeeds and the batch's commit timestamps are published.
  // Acquires `state_->mu` once, finalizes all items in ascending `commit_ts`
  // order via `FinalizeCommitLocked`, runs `CleanupCommittedLocked` once,
  // unlocks `state_->mu`, and notifies `cv` once.
  void FinalizeCommitBatch(std::vector<SsiBatchCommitItem> items);

  // Aborts and cleans up every uncommitted transaction in `txn_ids` (e.g.,
  // after a coalesced `WriteBatch` I/O failure), clearing any pending commit
  // fields, erasing incident conflict edges, pruning obsolete committed
  // records, and waking `DEFERRABLE` waiters strictly outside `state_->mu`.
  void CancelPendingCommits(const std::vector<uint64_t>& txn_ids);

  // Removes an aborted transaction and its incident edges from `state_->txns`,
  // prunes obsolete committed records, and notifies `DEFERRABLE` waiters.
  void OnAbort(uint64_t txn_id);

  // Zero-polling safe-snapshot acquisition for `SERIALIZABLE READ ONLY
  // DEFERRABLE`. Repeatedly samples & pins `S` via `pin_snapshot_fn()` under
  // `state_->mu`, waits on `state_->cv` until every active RW `SERIALIZABLE`
  // transaction in `wait_set` finishes or becomes `READ_ONLY`, and retries with
  // a new `S` if any waited-on RW transaction committed with
  // `min_committed_out_ts <= S`. On success, removes `txn_id` (marking it
  // SSI-exempt); honors `57P01` > `57014` cancellation and `statement_timeout`.
  [[nodiscard]] Status AcquireSafeSnapshot(
      uint64_t txn_id, SessionActivity* activity,
      const std::function<uint64_t()>& pin_snapshot_fn);

  // Returns a deterministic snapshot of all held SIRead predicate locks on
  // `table_id != 0` across active and post-commit-retained `SERIALIZABLE`
  // transactions, sorted by `(txn_id, table_id, is_tuple_granularity)`.
  [[nodiscard]] std::vector<SsiLockSnapshotEntry> Snapshot() const;

  // Returns the number of currently tracked (`ACTIVE` + retained `COMMITTED`)
  // transactions in `state_->txns` (primarily for unit tests verifying cleanup).
  [[nodiscard]] size_t TrackedTxnCount() const;

  // Returns the number of `READ ONLY DEFERRABLE` sessions currently inside
  // `AcquireSafeSnapshot()` (having already acquired `state_->mu`, pinned their
  // candidate snapshot `S`, built `wait_set`, and entered the wait loop).
  // Provides an exact happens-before signal for deterministic concurrency tests
  // without relying on fixed-duration sleeps.
  [[nodiscard]] size_t DeferrableWaiterCount() const;

 private:
  struct KeyRange {
    std::string start;
    std::string end;  // Empty denotes an unbounded upper end.

    [[nodiscard]] bool Contains(std::string_view key) const noexcept {
      return key >= start && (end.empty() || key < end);
    }
  };

  struct TablePredLocks {
    bool table_lock = false;
    std::unordered_set<std::string> point_keys;
    std::vector<KeyRange> ranges;
  };

  struct SsiTxn {
    enum class State { ACTIVE, COMMITTED, ABORTED };

    uint64_t txn_id = 0;
    uint32_t session_pid = 0;
    uint64_t read_ts = 0;
    uint64_t commit_ts = 0;
    uint64_t finished_at_global_ts = 0;
    bool declared_read_only = false;
    bool committed_read_only = false;
    bool deferrable = false;
    bool safe_snapshot_exempt = false;
    bool doomed = false;
    bool committing = false;
    State state = State::ACTIVE;
    uint64_t pending_commit_ts = 0;

    std::unordered_map<uint32_t, TablePredLocks> pred_locks;
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table;
    std::unordered_map<uint32_t, std::vector<std::string>>
        pending_written_keys_by_table;
    std::unordered_set<uint32_t> dropped_table_ids;
    std::unordered_set<uint32_t> pending_dropped_table_ids;
    std::vector<uint64_t> pending_new_in_conflicts;
    std::vector<uint64_t> pending_txns_to_doom;
    uint64_t pending_min_committed_out_ts =
        std::numeric_limits<uint64_t>::max();

    // `in_conflicts`:  T_in  --rw--> this
    // `out_conflicts`: this  --rw--> T_out
    std::unordered_set<uint64_t> in_conflicts;
    std::unordered_set<uint64_t> out_conflicts;

    // Persistent dangerous-structure summaries preserved across pruning of far-
    // older committed peers:
    //   - `min_committed_out_ts`: earliest `commit_ts` of any COMMITTED RW
    //     `T_out` where `this --rw--> T_out` (`UINT64_MAX` if none).
    //   - `has_committed_rw_in_conflict`: true iff some COMMITTED RW `T_in`
    //     has `T_in --rw--> this`.
    uint64_t min_committed_out_ts = std::numeric_limits<uint64_t>::max();
    bool has_committed_rw_in_conflict = false;
  };

  // Shared state owned via `std::shared_ptr` so `ScopedWaitCancelCallback`
  // captures `std::weak_ptr<State>` safely across `SsiManager` teardown.
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    std::unordered_map<uint64_t, SsiTxn> txns;
    uint32_t active_deferrable_waiters = 0;
  };

  [[nodiscard]] static bool IsReadOnly(const SsiTxn& txn) noexcept {
    return txn.declared_read_only ||
           (txn.state == SsiTxn::State::COMMITTED && txn.committed_read_only);
  }

  [[nodiscard]] static bool IsFullTablePrefixRange(uint32_t table_id,
                                                   std::string_view start_key,
                                                   std::string_view end_key);

  [[nodiscard]] static bool HasPredicateOverlap(
      const SsiTxn& reader,
      const std::unordered_map<uint32_t, std::vector<std::string>>&
          written_keys_by_table,
      const std::unordered_set<uint32_t>& dropped_table_ids = {});

  static void ClearPendingFieldsLocked(SsiTxn& txn) noexcept;
  [[nodiscard]] static bool HasPendingEdgeToCommittingPeerLocked(
      const SsiTxn& reader, const SsiTxn& committing_writer);
  [[nodiscard]] static uint64_t EffectiveMinOutTsLocked(const State& state,
                                                          const SsiTxn& target);
  static void FinalizeCommitLocked(
      State& state, uint64_t txn_id, uint64_t commit_ts,
      std::unordered_map<uint32_t, std::vector<std::string>>
          written_keys_by_table,
      const SsiPreparedCommit& prepared,
      const std::unordered_set<uint32_t>& dropped_table_ids);

  static void EraseTxnAndCleanEdgesLocked(State& state, uint64_t txn_id);
  static void CleanupCommittedLocked(State& state);

  [[nodiscard]] Status CheckReadConflictsLocked(SsiTxn& reader,
                                                uint32_t table_id,
                                                std::string_view point_key,
                                                std::string_view range_start,
                                                std::string_view range_end,
                                                bool is_range);

  const size_t max_pred_locks_per_table_;
  std::shared_ptr<State> state_;
};

}  // namespace rocksql
