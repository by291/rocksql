#pragma once

// =============================================================================
// txn/lock_manager.hpp — Striped 64-Shard Pessimistic Row & Metadata Lock Manager
// =============================================================================
//
// Coordinates pessimistic row-level concurrency (`SELECT ... FOR UPDATE/SHARE`,
// `UPDATE`, `DELETE`) and PostgreSQL-compatible 6-mode table/object Metadata
// Locks (MDL) across a unified namespace (`0x01`/`0x02` KV keys vs leading-NUL
// `"\x00mdl:..."` keys).
//
// Key Architectural Properties:
//   1. PostgreSQL 6-Mode Multi-Granularity Matrix + Backward-Compatible Aliases:
//        - `ACCESS_SHARE` (`AccessShareLock`; `TUPLE`: `ShareLock`, alias `SHARE`)
//        - `ROW_EXCLUSIVE` (`RowExclusiveLock`: DML target & cascading FK child)
//        - `SHARE_UPDATE_EXCLUSIVE` (`ShareUpdateExclusiveLock`: ANALYZE,
//          AUTO-ANALYZE, CREATE/DROP STATISTICS — concurrent with SELECT & DML)
//        - `SHARE_LOCK` (`ShareLock`: self-compatible read-only schema lock)
//        - `SHARE_ROW_EXCLUSIVE` (`ShareRowExclusiveLock`: CREATE INDEX, FK
//          parent DDL — concurrent with SELECT while serializing writes/DDL)
//        - `ACCESS_EXCLUSIVE` (`AccessExclusiveLock`; `TUPLE`: `ExclusiveLock`,
//          alias `EXCLUSIVE`)
//        - Per-holder 1-byte mode bitmasks (`HolderInfo::mode_mask`) match
//          PostgreSQL `PROCLOCK.holdMask`, preserving exact multi-mode
//          re-entrancy and savepoint downgrades without losing prior modes.
//        - Conflict-aware fairness: incoming non-holder requesters queue behind
//          earlier *conflicting* waiters only (a queued `ShareRowExclusiveLock`
//          or `ShareUpdateExclusiveLock` never stalls incoming `AccessShareLock`
//          readers), while existing-holder upgrades take priority ahead of
//          non-holder waiters to prevent false self-deadlocks.
//   2. Striped 64-Shard Locking & Zero-Thundering-Herd Wakeups:
//        - Replaces single global `mu`/`cv` with 64 cache-line-aligned
//          `TxnShard`s (L1) and 64 cache-line-aligned `KeyShard`s (L2, each with
//          its own `mu` + `cv`), plus a cold-path `wfg_mu` (L0) touched ONLY
//          during blocking contention, contended WFG refreshes, and
//          `HasWaiterForHolder()`.
//        - Strict 3-level lock DAG (zero mutex cycles):
//            `wfg_mu` (L0) -> `TxnShard[0..63]` (L1, asc) -> `KeyShard[0..63]` (L2, asc)
//        - Uncontended `Acquire`, `CommitStatement`, `Savepoint`,
//          `ReleaseSavepoint`, `CaptureUndoMark`, and uncontended `ReleaseAll` /
//          `Rollback*` never touch `wfg_mu` or any global lock.
//   3. Zero-Polling Interruptible Waits & Cross-Layer Deadlock Detection:
//        - `ScopedWaitCancelCallback` is registered strictly outside all
//          `LockManager` mutexes, capturing `std::weak_ptr<State>` and the
//          target `key_shard_idx` so cancellation wakes only that shard's CV.
//        - `Acquire()` evaluates `wake_pred` against a stack-local
//          `recorded_blockers` set under `KeyShard::mu` (zero data races on
//          `state->wait_for`) and runs full cross-layer `RowLock <-> MDL` DFS
//          cycle detection under `wfg_mu`.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/config.hpp"
#include "common/hash_utils.hpp"
#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "txn/lock_mode.hpp"

namespace rocksql {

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

// Point-in-time telemetry snapshot of `LockManager` fast-path activity, live
// row-lock memory footprint, and row-to-table escalation counters.
struct LockManagerStats {
  uint64_t fast_path_acquires = 0;
  uint64_t fast_path_transfers = 0;
  uint64_t row_lock_count = 0;
  uint64_t row_lock_memory_bytes = 0;
  uint64_t row_lock_escalations = 0;
  uint64_t row_lock_escalation_skips = 0;
};

class LockManager {
 public:
  static constexpr size_t kNumKeyShards = 64;
  static constexpr size_t kNumTxnShards = 64;

  explicit LockManager(LockManagerConfig config = {})
      : state_(std::make_shared<State>(config)) {}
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
  [[nodiscard]] static std::string EncodeIndexMdlKey(
      std::string_view norm_schema, std::string_view index_name);

  // Encodes a canonical sequence-name MDL key:
  // `"\x00mdl:seq:" + norm_schema + "\x00" + seq_name`.
  [[nodiscard]] static std::string EncodeSequenceMdlKey(
      std::string_view norm_schema, std::string_view seq_name);

  // Encodes a canonical user-defined composite type MDL key:
  // `"\x00mdl:typ:" + norm_schema + "\x00" + type_name`.
  [[nodiscard]] static std::string EncodeTypeMdlKey(
      std::string_view norm_schema, std::string_view type_name);

  // Encodes a canonical extended-statistics MDL key:
  // `"\x00mdl:stx:" + norm_schema + "\x00" + stat_name`.
  [[nodiscard]] static std::string EncodeStatisticMdlKey(
      std::string_view norm_schema, std::string_view stat_name);

  // Encodes a canonical schema-level MDL key:
  // `"\x00mdl:sch:" + schema_name`.
  [[nodiscard]] static std::string EncodeSchemaMdlKey(
      std::string_view schema_name);

  // Encodes a canonical internal table data-lock key used for row-lock intent
  // tracking and row-to-table escalation:
  // `"\x00row:tbl:" + 4-byte big-endian table_id`.
  //
  // Strictly disjoint from `KeyCodec::kTablePrefix (0x01)`,
  // `KeyCodec::kIndexPrefix (0x02)`, and `"\x00mdl:..."` metadata lock keys.
  [[nodiscard]] static std::string EncodeTableDataLockKey(uint32_t table_id);

  // Returns true iff `key` was encoded by `EncodeTableDataLockKey`.
  [[nodiscard]] static bool IsTableDataLockKey(std::string_view key) noexcept;

  // Returns a lock-free telemetry snapshot of fast-path, row-lock accounting,
  // and row-to-table escalation counters.
  [[nodiscard]] LockManagerStats GetStats() const noexcept;

  // Acquires a row or metadata lock in `mode` on `logical_key` (belonging to
  // `table_id`, or `0` for not-yet-resolved/not-yet-created MDL targets) on
  // behalf of `txn_id`.
  [[nodiscard]] Result<LockAcquireOutcome> Acquire(
      uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
      std::string_view logical_key, RowLockMode mode,
      LockWaitPolicy wait_policy, SessionActivity* activity = nullptr,
      uint64_t lock_timeout_ms = 0,
      LockResourceKind kind = LockResourceKind::TUPLE);

  // Advances `stmt_undo_mark` to the current end of `undo_log` (reclaiming
  // `undo_log` memory immediately when no savepoints are active).
  void CommitStatement(uint64_t txn_id);

  // Undoes all locks/upgrades acquired since `stmt_undo_mark`, refreshes WFG
  // edges for any contended buckets, and wakes only the affected key shards.
  void RollbackStatement(uint64_t txn_id);

  // Records a savepoint mark at the current `undo_log` position (keeping
  // savepoint indices in 1:1 lockstep with `TxnWriteBuffer`).
  void Savepoint(uint64_t txn_id);

  // Unwinds `undo_log` back to `savepoint_undo_marks[target_depth]`, keeps that
  // savepoint mark active while discarding inner marks, resets
  // `stmt_undo_mark`, and wakes any unblocked waiters.
  void RollbackToSavepoint(uint64_t txn_id, size_t target_depth);

  // Discards savepoint marks at and above `target_depth` without releasing any
  // held locks.
  void ReleaseSavepoint(uint64_t txn_id, size_t target_depth);

  // Rolls back the most recent uncommitted statement lock entry iff its key
  // matches `logical_key` and it sits above `stmt_undo_mark`.
  void RollbackUncommittedLock(uint64_t txn_id, std::string_view logical_key);

  // Captures the current `undo_log` depth for `txn_id`.
  [[nodiscard]] size_t CaptureUndoMark(uint64_t txn_id) const;

  // Unwinds `undo_log` back to `std::max(mark, stmt_undo_mark)` and wakes any
  // unblocked waiters outside all internal mutexes.
  void RollbackToUndoMark(uint64_t txn_id, size_t mark);

  // Releases every lock held by `txn_id`, cleans up empty buckets, refreshes
  // WFG edges for any contended buckets, and wakes only those key shards.
  void ReleaseAll(uint64_t txn_id);

  // Returns a deterministic snapshot of all currently granted holders and active
  // waiters, sorted by `(txn_id, kind, table_id, !granted, mode)`.
  [[nodiscard]] std::vector<LockSnapshotEntry> Snapshot() const;

  // Returns true iff at least one transaction is currently queued waiting on
  // `logical_key` (enables deterministic concurrency tests without sleeps).
  [[nodiscard]] bool HasWaiterOnKey(std::string_view logical_key) const;

  // Returns true iff any currently blocked waiter in the Wait-For Graph has a
  // direct or transitive path reaching `holder_txn_id` (excluding
  // `holder_txn_id` itself).
  [[nodiscard]] bool HasWaiterForHolder(uint64_t holder_txn_id) const;

 private:
  using TxnIdSet = ankerl::unordered_dense::set<uint64_t>;

  struct HolderInfo {
    uint8_t mode_mask = 0;
    uint32_t session_pid = 0;
  };

  struct WaitEntry {
    uint64_t txn_id = 0;
    uint32_t session_pid = 0;
    RowLockMode requested_mode = RowLockMode::ACCESS_SHARE;
    int64_t wait_start_pg_usecs = 0;
  };

  struct LockBucket {
    uint32_t table_id = 0;
    LockResourceKind kind = LockResourceKind::TUPLE;
    ankerl::unordered_dense::map<uint64_t, HolderInfo> holders;
    std::vector<WaitEntry> waiters;
  };

  struct LockUndoEntry {
    std::string key;
    uint8_t prev_mask = 0;  // 0 => newly acquired lock; non-zero => downgrade
  };

  struct TxnLockState {
    uint32_t session_pid = 0;
    ankerl::unordered_dense::map<std::string, uint8_t, TransparentStringHash,
                                 std::equal_to<>>
        held_locks;
    std::vector<LockUndoEntry> undo_log;
    size_t stmt_undo_mark = 0;
    std::vector<size_t> savepoint_undo_marks;

    // Populated strictly while this transaction is blocked inside `Acquire()`
    // so `HasWaiterForHolder()` can traverse live Wait-For edges directly from
    // `KeyShard::table` buckets.
    std::string waiting_key;
    RowLockMode waiting_mode = RowLockMode::ACCESS_SHARE;
  };

  struct ContendedKeyRef {
    std::string key;
    size_t shard_idx = 0;
  };

  struct alignas(64) TxnShard {
    mutable std::mutex mu;
    ankerl::unordered_dense::map<uint64_t, TxnLockState> txns;
  };

  struct alignas(64) KeyShard {
    mutable std::mutex mu;
    std::condition_variable cv;
    ankerl::unordered_dense::map<std::string, LockBucket, TransparentStringHash,
                                 std::equal_to<>>
        table;
  };

  // Shared state owned via `std::shared_ptr` so `ScopedWaitCancelCallback`
  // captures `std::weak_ptr<State>` safely across `LockManager` teardown.
  //
  // Strict 3-Level Lock Hierarchy (NEVER invert):
  //   `wfg_mu` (L0) -> `txn_shards[0..63].mu` (L1, asc) -> `key_shards[0..63].mu` (L2, asc)
  struct State {
    explicit State(LockManagerConfig cfg = {}) : config(cfg) {}

    LockManagerConfig config;

    std::atomic<uint64_t> stat_fast_path_acquires{0};
    std::atomic<uint64_t> stat_fast_path_transfers{0};
    std::atomic<uint64_t> stat_row_lock_count{0};
    std::atomic<uint64_t> stat_row_lock_memory_bytes{0};
    std::atomic<uint64_t> stat_row_lock_escalations{0};
    std::atomic<uint64_t> stat_row_lock_escalation_skips{0};

    mutable std::mutex wfg_mu;
    ankerl::unordered_dense::map<uint64_t, TxnIdSet> wait_for;

    std::array<TxnShard, kNumTxnShards> txn_shards;
    std::array<KeyShard, kNumKeyShards> key_shards;
  };

  [[nodiscard]] static size_t KeyShardIndex(std::string_view key) noexcept {
    return static_cast<size_t>(HashBytes64(key)) & (kNumKeyShards - 1);
  }

  [[nodiscard]] static size_t TxnShardIndex(uint64_t txn_id) noexcept {
    return static_cast<size_t>((txn_id ^ (txn_id >> 6)) & (kNumTxnShards - 1));
  }

  [[nodiscard]] static bool CanGrantLocked(const LockBucket& bucket,
                                           uint64_t txn_id, RowLockMode mode);

  [[nodiscard]] static TxnIdSet ComputeDirectBlockersLocked(
      const LockBucket& bucket, uint64_t txn_id, RowLockMode mode);

  [[nodiscard]] static bool BlockersMatchLocked(const LockBucket& bucket,
                                                uint64_t txn_id,
                                                RowLockMode mode,
                                                const TxnIdSet& recorded);

  [[nodiscard]] static bool HasCycleLocked(const State& state,
                                           uint64_t start_waiter,
                                           const TxnIdSet& direct_blockers);

  // Grants `mode` into `bucket` and `txn_state` (caller holds `TxnShard::mu`
  // and `KeyShard::mu`). Returns `true` iff an existing holder expanded its
  // held `mode_mask` while `bucket.waiters` was non-empty (requiring a WFG
  // refresh and shard CV wakeup so queued waiters observe any new conflict).
  [[nodiscard]] static bool GrantLockLocked(
      TxnShard& txn_shard, LockBucket& bucket, uint64_t txn_id,
      uint32_t session_pid, uint32_t table_id, LockResourceKind kind,
      std::string_view logical_key, RowLockMode mode);

  // Refreshes `state.wait_for[w.txn_id]` for every waiter currently queued on
  // `bucket` (caller holds `wfg_mu` and `KeyShard::mu`).
  static void RefreshBucketWaitersWfgLocked(State& state,
                                            const LockBucket& bucket);

  // Acquires `wfg_mu` -> each distinct contended `KeyShard::mu` in ascending
  // order to refresh WFG edges for remaining waiters on `contended_keys`,
  // unlocks all locks, and calls `cv.notify_all()` on those shards only.
  void RefreshWfgAndNotifyContended(
      std::vector<ContendedKeyRef> contended_keys) const;

  // Undoes a single `LockUndoEntry` while caller holds `TxnShard::mu` (acquires
  // and releases the entry's `KeyShard::mu` internally). Appends to
  // `*contended_keys` iff the bucket has waiting transactions that may be
  // unblocked or whose WFG blockers changed.
  static void UndoEntryLocked(State& state, TxnLockState& txn, uint64_t txn_id,
                              const LockUndoEntry& entry,
                              std::vector<ContendedKeyRef>* contended_keys);

  static void RollbackToUndoMarkLocked(
      State& state, TxnShard& txn_shard, uint64_t txn_id, size_t mark,
      std::vector<ContendedKeyRef>* contended_keys);

  std::shared_ptr<State> state_;
};

}  // namespace rocksql
