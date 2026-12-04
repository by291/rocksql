#pragma once

// =============================================================================
// txn/lock_manager.hpp — Zero-Polling Pessimistic Row-Level Lock Manager
// =============================================================================
//
// Coordinates pessimistic row-level concurrency across `SELECT ... FOR UPDATE`,
// `SELECT ... FOR SHARE`, `UPDATE`, and `DELETE`, keyed by clustered
// MemComparable row logical key (`KeyCodec::EncodeTableLogicalKey`).
//
// Key Architectural Properties:
//   1. Two Core Lock Modes (`SHARE`, `EXCLUSIVE`):
//        - `SHARE` (`FOR SHARE`, `FOR KEY SHARE`) allows concurrent readers but
//          blocks writers.
//        - `EXCLUSIVE` (`FOR UPDATE`, `FOR NO KEY UPDATE`, `UPDATE`, `DELETE`)
//          grants exclusive row access and supports atomic upgrade from `SHARE`.
//        - Re-entrancy: a transaction already holding `>= mode` succeeds
//          immediately with zero overhead and no duplicate undo entry.
//        - Writer-fair queueing: incoming non-holder `SHARE` requests queue
//          behind pending `EXCLUSIVE` waiters so continuous readers cannot
//          starve writers, while `SHARE -> EXCLUSIVE` upgrades take priority
//          ahead of newly queued non-holder waiters.
//   2. Zero-Polling Interruptible Waits & Lifetime Safety:
//        Synchronization state (`mu`, `cv`, lock buckets, wait-for graph) lives
//        inside `struct State` owned via `std::shared_ptr<State> state_`.
//        Blocked waiters register a `ScopedWaitCancelCallback` capturing
//        `std::weak_ptr<State>` strictly BEFORE locking `state_->mu`:
//          - Zero nested locks (`SessionActivity::mu_` and `state_->mu` are
//            strict leaf locks, never held simultaneously).
//          - Zero lost wakeups and 0% idle CPU via `cv.wait` / `cv.wait_until`.
//          - Supports `lock_timeout` (`55P03`), `statement_timeout` (`57014`),
//            `CancelRequest`/`pg_cancel_backend` (`57014`), and
//            `pg_terminate_backend`/shutdown (`57P01`).
//   3. Immediate Wait-For-Graph Deadlock Detection (`40P01`):
//        Tracks `wait_for_[waiter_txn_id] -> {blocker_txn_ids}` across both
//        conflicting holders and earlier conflicting queued waiters, running
//        iterative DFS cycle detection BEFORE sleeping and on every wakeup to
//        catch both static AB-BA cycles and dynamic upgrade deadlocks.
//   4. Statement & Savepoint Undo Log + `pg_locks` Observability:
//        Maintains per-transaction `undo_log`, `stmt_undo_mark`, and
//        `savepoint_undo_marks` so statement rollbacks and `ROLLBACK TO
//        SAVEPOINT` cleanly release new locks and downgrade `SHARE ->
//        EXCLUSIVE` upgrades back to `SHARE`, while `Snapshot()` exports a
//        deterministic lock table view for `pg_catalog.pg_locks`.
// =============================================================================

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/session_activity.hpp"
#include "common/status.hpp"

namespace rocksql {

// Row-level and metadata lock strength. Ordered so numeric comparison (`>=`)
// encodes mode dominance (`EXCLUSIVE > SHARE`).
enum class RowLockMode : uint8_t {
  SHARE = 1,
  EXCLUSIVE = 2,
};

// Resource granularity / category managed by `LockManager` and projected into
// `pg_catalog.pg_locks.locktype`. Ordered canonically for `Snapshot()` sorting.
enum class LockResourceKind : uint8_t {
  TUPLE = 0,
  RELATION = 1,
  OBJECT = 2,
};

// PostgreSQL lock wait conflict policy for row-level lock acquisition.
enum class LockWaitPolicy : uint8_t {
  BLOCK = 0,
  NOWAIT = 1,
  SKIP_LOCKED = 2,
};

// Outcome returned by `LockManager::Acquire` and `Transaction::AcquireRowLock`.
enum class LockAcquireOutcome : uint8_t {
  ACQUIRED = 0,
  SKIPPED = 1,
};

// Point-in-time immutable snapshot of one held or waiting lock for
// `pg_catalog.pg_locks`.
struct LockSnapshotEntry {
  uint32_t table_id = 0;
  uint64_t txn_id = 0;
  uint32_t session_pid = 0;
  RowLockMode mode = RowLockMode::SHARE;
  bool granted = true;
  std::optional<int64_t> wait_start_pg_usecs;
  LockResourceKind kind = LockResourceKind::TUPLE;
};

class LockManager {
 public:
  LockManager() : state_(std::make_shared<State>()) {}
  ~LockManager() = default;

  LockManager(const LockManager&) = delete;
  LockManager& operator=(const LockManager&) = delete;
  LockManager(LockManager&&) = delete;
  LockManager& operator=(LockManager&&) = delete;

  // Encodes a canonical table-level Metadata Lock (MDL) key:
  // `"\x00mdl:tbl:" + norm_schema + "\x00" + table_name`.
  //
  // The leading NUL byte keeps the MDL namespace strictly disjoint from
  // `KeyCodec::kTablePrefix (0x01)` and `KeyCodec::kIndexPrefix (0x02)` KV
  // keys, while the embedded NUL separator prevents schema/name boundary
  // ambiguity (e.g., `("a:b", "c")` vs `("a", "b:c")`).
  [[nodiscard]] static std::string EncodeTableMdlKey(
      std::string_view norm_schema, std::string_view table_name);

  // Encodes a canonical index-name MDL key:
  // `"\x00mdl:idx:" + norm_schema + "\x00" + index_name`.
  //
  // Disjoint from both KV row keys and table MDL keys so an index and table
  // sharing the same name never contend inside `LockManager`.
  [[nodiscard]] static std::string EncodeIndexMdlKey(
      std::string_view norm_schema, std::string_view index_name);

  // Encodes a canonical sequence-name MDL key:
  // `"\x00mdl:seq:" + norm_schema + "\x00" + seq_name`.
  //
  // Disjoint from KV row keys, table MDL keys, and index MDL keys.
  [[nodiscard]] static std::string EncodeSequenceMdlKey(
      std::string_view norm_schema, std::string_view seq_name);

  // Encodes a canonical user-defined composite type MDL key:
  // `"\x00mdl:typ:" + norm_schema + "\x00" + type_name`.
  [[nodiscard]] static std::string EncodeTypeMdlKey(
      std::string_view norm_schema, std::string_view type_name);

  [[nodiscard]] static std::string EncodeStatisticMdlKey(
      std::string_view norm_schema, std::string_view stat_name);

  // Encodes a canonical schema-level MDL key:
  // `"\x00mdl:sch:" + schema_name`.
  //
  // Disjoint from KV row keys and all table/index/sequence MDL keys; acquired
  // strictly ahead of `TABLE < INDEX < SEQUENCE` so `DROP/ALTER SCHEMA`
  // serializes cleanly against concurrent object DDL and queries.
  [[nodiscard]] static std::string EncodeSchemaMdlKey(
      std::string_view schema_name);

  // Acquires a row or metadata lock in `mode` on `logical_key` (belonging to
  // `table_id`, or `0` for not-yet-resolved/not-yet-created MDL targets) on
  // behalf of `txn_id`.
  //
  // Behavior under conflict depends on `wait_policy`:
  //   - `NOWAIT`: immediately returns `55P03` (`LOCK_NOT_AVAILABLE`).
  //   - `SKIP_LOCKED`: immediately returns `LockAcquireOutcome::SKIPPED`.
  //   - `BLOCK`: checks Wait-For-Graph for deadlocks (`40P01`) and sleeps
  //     without polling until granted, cancelled/terminated (`57014`/`57P01`),
  //     timed out on `lock_timeout_ms` (`55P03`), or dynamically deadlocked.
  [[nodiscard]] Result<LockAcquireOutcome> Acquire(
      uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
      std::string_view logical_key, RowLockMode mode,
      LockWaitPolicy wait_policy, SessionActivity* activity = nullptr,
      uint64_t lock_timeout_ms = 0,
      LockResourceKind kind = LockResourceKind::TUPLE);

  // Advances `stmt_undo_mark` to the current end of `undo_log` (reclaiming
  // `undo_log` memory immediately when no savepoints are active).
  void CommitStatement(uint64_t txn_id);

  // Undoes all row locks/upgrades acquired since `stmt_undo_mark` and wakes
  // any unblocked waiters.
  void RollbackStatement(uint64_t txn_id);

  // Records a savepoint mark at the current `undo_log` position (keeping
  // savepoint indices in 1:1 lockstep with `TxnWriteBuffer`).
  void Savepoint(uint64_t txn_id);

  // Unwinds `undo_log` back to `savepoint_undo_marks[target_depth]`, keeps that
  // savepoint mark active while discarding inner marks, resets
  // `stmt_undo_mark`, and wakes any unblocked waiters.
  void RollbackToSavepoint(uint64_t txn_id, size_t target_depth);

  // Discards savepoint marks at and above `target_depth` without releasing any
  // held row locks.
  void ReleaseSavepoint(uint64_t txn_id, size_t target_depth);

  // Rolls back the most recent uncommitted statement lock entry iff its key
  // matches `logical_key` and it sits above `stmt_undo_mark` (used when EPQ or
  // multi-table `SKIP LOCKED` discards a candidate row without disturbing locks
  // retained from earlier statements or earlier rows).
  void RollbackUncommittedLock(uint64_t txn_id, std::string_view logical_key);

  // Captures the current `undo_log` depth for `txn_id` (used before acquiring
  // per-row locks across one or more target tables so a partial `SKIP LOCKED`
  // or EPQ rejection unwinds ONLY newly added locks/upgrades for that row,
  // preserving re-entrant locks already held from earlier rows or statements).
  [[nodiscard]] size_t CaptureUndoMark(uint64_t txn_id) const;

  // Unwinds `undo_log` back to `std::max(mark, stmt_undo_mark)` and wakes any
  // unblocked waiters outside `state_->mu`.
  void RollbackToUndoMark(uint64_t txn_id, size_t mark);

  // Releases every lock held by `txn_id`, cleans up empty buckets and wait-for
  // entries, and wakes any unblocked waiters.
  void ReleaseAll(uint64_t txn_id);

  // Returns a deterministic snapshot of all currently granted holders and active
  // waiters, sorted by `(txn_id, kind, table_id, !granted)`.
  [[nodiscard]] std::vector<LockSnapshotEntry> Snapshot() const;

  // Returns true iff at least one transaction is currently queued waiting on
  // `logical_key` (enables deterministic concurrency tests without sleeps).
  [[nodiscard]] bool HasWaiterOnKey(std::string_view logical_key) const;

  // Returns true iff any currently blocked waiter in the Wait-For Graph has a
  // direct or transitive path reaching `holder_txn_id` (excluding
  // `holder_txn_id` itself).
  [[nodiscard]] bool HasWaiterForHolder(uint64_t holder_txn_id) const;

 private:
  struct TransparentStringHash {
    using is_transparent = void;

    size_t operator()(std::string_view sv) const noexcept {
      return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
      return std::hash<std::string_view>{}(s);
    }
  };

  struct WaitEntry {
    uint64_t txn_id = 0;
    uint32_t session_pid = 0;
    RowLockMode requested_mode = RowLockMode::SHARE;
    int64_t wait_start_pg_usecs = 0;
  };

  struct LockBucket {
    uint32_t table_id = 0;
    LockResourceKind kind = LockResourceKind::TUPLE;
    std::unordered_map<uint64_t, RowLockMode> holders;
    std::vector<WaitEntry> waiters;
  };

  struct LockUndoEntry {
    std::string key;
    std::optional<RowLockMode> prev_mode;
  };

  struct TxnLockState {
    uint32_t session_pid = 0;
    std::unordered_map<std::string, RowLockMode, TransparentStringHash,
                       std::equal_to<>>
        held_locks;
    std::vector<LockUndoEntry> undo_log;
    size_t stmt_undo_mark = 0;
    std::vector<size_t> savepoint_undo_marks;

    // Populated strictly while this transaction is blocked inside `Acquire()`
    // so `HasWaiterForHolder()` can traverse live Wait-For edges directly from
    // `state_->table` buckets.
    std::string waiting_key;
    RowLockMode waiting_mode = RowLockMode::SHARE;
  };

  struct State {
    std::mutex mu;
    std::condition_variable cv;
    std::unordered_map<std::string, LockBucket, TransparentStringHash,
                       std::equal_to<>>
        table;
    std::unordered_map<uint64_t, TxnLockState> txns;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> wait_for;
  };

  [[nodiscard]] static bool CanGrantLocked(const LockBucket& bucket,
                                           uint64_t txn_id, RowLockMode mode);

  [[nodiscard]] static std::unordered_set<uint64_t> ComputeDirectBlockersLocked(
      const LockBucket& bucket, uint64_t txn_id, RowLockMode mode);

  [[nodiscard]] static bool BlockersMatchLocked(
      const LockBucket& bucket, uint64_t txn_id, RowLockMode mode,
      const std::unordered_set<uint64_t>& recorded);

  [[nodiscard]] static bool HasCycleLocked(
      const State& state, uint64_t start_waiter,
      const std::unordered_set<uint64_t>& direct_blockers);

  static void GrantLockLocked(State& state, LockBucket& bucket, uint64_t txn_id,
                              uint32_t session_pid, uint32_t table_id,
                              LockResourceKind kind,
                              std::string_view logical_key, RowLockMode mode);

  [[nodiscard]] static bool UndoEntryLocked(State& state, TxnLockState& txn,
                                            uint64_t txn_id,
                                            const LockUndoEntry& entry);

  [[nodiscard]] static bool RollbackToUndoMarkLocked(State& state,
                                                     uint64_t txn_id,
                                                     size_t mark);

  std::shared_ptr<State> state_;
};

}  // namespace rocksql
