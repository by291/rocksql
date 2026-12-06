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

// Row-level and PostgreSQL-compatible 6-mode metadata lock strength.
//
// `TUPLE` row locks restrict themselves to `SHARE` (`ACCESS_SHARE`) and
// `EXCLUSIVE` (`ACCESS_EXCLUSIVE`), whose conflict bitmasks reproduce the exact
// 2-mode row-lock compatibility matrix.
enum class RowLockMode : uint8_t {
  ACCESS_SHARE = 1,            // PG AccessShareLock       (TUPLE: ShareLock)
  ROW_EXCLUSIVE = 2,           // PG RowExclusiveLock      (DML target/FK child)
  SHARE_UPDATE_EXCLUSIVE = 3,  // PG ShareUpdateExclusiveLock (ANALYZE/STATS)
  SHARE_LOCK = 4,              // PG ShareLock             (self-compatible)
  SHARE_ROW_EXCLUSIVE = 5,     // PG ShareRowExclusiveLock (CREATE INDEX/FK)
  ACCESS_EXCLUSIVE = 6,        // PG AccessExclusiveLock   (TUPLE: ExclusiveLock)

  // Backward-compatible aliases for TUPLE row locks and 2-mode callers.
  SHARE = ACCESS_SHARE,
  EXCLUSIVE = ACCESS_EXCLUSIVE,
};

// Returns the single bitmask bit representing `mode` (bits 1..6 fit in uint8_t).
[[nodiscard]] constexpr uint8_t LockModeBit(RowLockMode mode) noexcept {
  return static_cast<uint8_t>(1u << static_cast<uint8_t>(mode));
}

// Symmetric conflict bitmask for `mode` across all 6 lock strengths:
//   - ACCESS_SHARE (1)           conflicts with {6}
//   - ROW_EXCLUSIVE (2)          conflicts with {4, 5, 6}
//   - SHARE_UPDATE_EXCLUSIVE (3) conflicts with {3, 4, 5, 6}
//   - SHARE_LOCK (4)             conflicts with {2, 3, 5, 6}
//   - SHARE_ROW_EXCLUSIVE (5)    conflicts with {2, 3, 4, 5, 6}
//   - ACCESS_EXCLUSIVE (6)       conflicts with {1, 2, 3, 4, 5, 6}
[[nodiscard]] constexpr uint8_t LockConflictMask(RowLockMode mode) noexcept {
  constexpr uint8_t kB1 = LockModeBit(RowLockMode::ACCESS_SHARE);
  constexpr uint8_t kB2 = LockModeBit(RowLockMode::ROW_EXCLUSIVE);
  constexpr uint8_t kB3 = LockModeBit(RowLockMode::SHARE_UPDATE_EXCLUSIVE);
  constexpr uint8_t kB4 = LockModeBit(RowLockMode::SHARE_LOCK);
  constexpr uint8_t kB5 = LockModeBit(RowLockMode::SHARE_ROW_EXCLUSIVE);
  constexpr uint8_t kB6 = LockModeBit(RowLockMode::ACCESS_EXCLUSIVE);

  constexpr std::array<uint8_t, 7> kTable = {
      0u,
      kB6,
      static_cast<uint8_t>(kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB3 | kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB2 | kB3 | kB5 | kB6),
      static_cast<uint8_t>(kB2 | kB3 | kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB1 | kB2 | kB3 | kB4 | kB5 | kB6),
  };

  const uint8_t idx = static_cast<uint8_t>(mode);
  return (idx < kTable.size()) ? kTable[idx] : kTable[6];
}

// Bitmask of held modes that dominate `mode` for re-entrancy checks (i.e., if
// `(held_mask & LockDominatedByMask(mode)) != 0`, the transaction already holds
// `mode` or a strictly stronger mode covering all its conflicts).
[[nodiscard]] constexpr uint8_t LockDominatedByMask(RowLockMode mode) noexcept {
  constexpr uint8_t kB1 = LockModeBit(RowLockMode::ACCESS_SHARE);
  constexpr uint8_t kB2 = LockModeBit(RowLockMode::ROW_EXCLUSIVE);
  constexpr uint8_t kB3 = LockModeBit(RowLockMode::SHARE_UPDATE_EXCLUSIVE);
  constexpr uint8_t kB4 = LockModeBit(RowLockMode::SHARE_LOCK);
  constexpr uint8_t kB5 = LockModeBit(RowLockMode::SHARE_ROW_EXCLUSIVE);
  constexpr uint8_t kB6 = LockModeBit(RowLockMode::ACCESS_EXCLUSIVE);

  constexpr std::array<uint8_t, 7> kTable = {
      0u,
      static_cast<uint8_t>(kB1 | kB2 | kB3 | kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB2 | kB3 | kB5 | kB6),
      static_cast<uint8_t>(kB3 | kB5 | kB6),
      static_cast<uint8_t>(kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB5 | kB6),
      kB6,
  };

  const uint8_t idx = static_cast<uint8_t>(mode);
  return (idx < kTable.size()) ? kTable[idx] : kTable[6];
}

// Returns true iff lock modes `a` and `b` conflict with each other.
[[nodiscard]] constexpr bool LockModesConflict(RowLockMode a,
                                               RowLockMode b) noexcept {
  return (LockConflictMask(a) & LockModeBit(b)) != 0;
}

// Lattice join (`lub(a, b)`) for merging two MDL requests targeting the same
// object within a single statement (`CanonicalizeMdlTargets`):
//   - `(ROW_EXCLUSIVE, SHARE_LOCK)` and `(SHARE_UPDATE_EXCLUSIVE, SHARE_LOCK)`
//     are incomparable in the PostgreSQL lock lattice and promote cleanly to
//     `SHARE_ROW_EXCLUSIVE` (their exact conflict-set union).
//   - All other pairs are totally ordered and return `std::max(a, b)`.
[[nodiscard]] constexpr RowLockMode MergeLockMode(RowLockMode a,
                                                  RowLockMode b) noexcept {
  if ((a == RowLockMode::SHARE_LOCK &&
       (b == RowLockMode::ROW_EXCLUSIVE ||
        b == RowLockMode::SHARE_UPDATE_EXCLUSIVE)) ||
      (b == RowLockMode::SHARE_LOCK &&
       (a == RowLockMode::ROW_EXCLUSIVE ||
        a == RowLockMode::SHARE_UPDATE_EXCLUSIVE))) {
    return RowLockMode::SHARE_ROW_EXCLUSIVE;
  }
  return static_cast<uint8_t>(a) >= static_cast<uint8_t>(b) ? a : b;
}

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
  static constexpr size_t kNumKeyShards = 64;
  static constexpr size_t kNumTxnShards = 64;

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
  struct TransparentStringHash {
    using is_transparent = void;

    size_t operator()(std::string_view sv) const noexcept {
      return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
      return std::hash<std::string_view>{}(s);
    }
  };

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
    std::unordered_map<uint64_t, HolderInfo> holders;
    std::vector<WaitEntry> waiters;
  };

  struct LockUndoEntry {
    std::string key;
    uint8_t prev_mask = 0;  // 0 => newly acquired lock; non-zero => downgrade
  };

  struct TxnLockState {
    uint32_t session_pid = 0;
    std::unordered_map<std::string, uint8_t, TransparentStringHash,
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
    std::unordered_map<uint64_t, TxnLockState> txns;
  };

  struct alignas(64) KeyShard {
    mutable std::mutex mu;
    std::condition_variable cv;
    std::unordered_map<std::string, LockBucket, TransparentStringHash,
                       std::equal_to<>>
        table;
  };

  // Shared state owned via `std::shared_ptr` so `ScopedWaitCancelCallback`
  // captures `std::weak_ptr<State>` safely across `LockManager` teardown.
  //
  // Strict 3-Level Lock Hierarchy (NEVER invert):
  //   `wfg_mu` (L0) -> `txn_shards[0..63].mu` (L1, asc) -> `key_shards[0..63].mu` (L2, asc)
  struct State {
    mutable std::mutex wfg_mu;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> wait_for;

    std::array<TxnShard, kNumTxnShards> txn_shards;
    std::array<KeyShard, kNumKeyShards> key_shards;
  };

  [[nodiscard]] static size_t KeyShardIndex(std::string_view key) noexcept {
    return std::hash<std::string_view>{}(key) & (kNumKeyShards - 1);
  }

  [[nodiscard]] static size_t TxnShardIndex(uint64_t txn_id) noexcept {
    return static_cast<size_t>((txn_id ^ (txn_id >> 6)) & (kNumTxnShards - 1));
  }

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
