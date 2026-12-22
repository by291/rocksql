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
//   2. Striped 64-Shard Locking, Fast-Path Weak Locks & Zero-Thundering-Herd:
//        - Replaces single global `mu`/`cv` with 64 cache-line-aligned
//          `TxnShard`s (L1) and 64 cache-line-aligned `KeyShard`s (L2, each with
//          its own `mu` + `cv`), plus a cold-path `wfg_mu` (L0) touched ONLY
//          during blocking contention, contended WFG refreshes, and
//          `HasWaiterForHolder()`.
//        - Unified PostgreSQL-style `FastPathStrongRelationLocks` (`1024`
//          atomic strong-lock buckets + `16` per-transaction fast-path slots)
//          serves weak `RELATION` and `OBJECT` metadata locks (`ACCESS_SHARE`,
//          `ROW_EXCLUSIVE`) and internal table data-lock intents strictly under
//          `TxnShard::mu` (L1) with ZERO `KeyShard::mu` contention when no
//          strong locker is active.
//        - Strong `RELATION` and `OBJECT` lockers (`SHARE_LOCK`,
//          `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE`) increment
//          `strong_lock_counts_[b]` (`seq_cst`) and lazily transfer matching
//          fast-path slots from `TxnShard[0..63]` (ascending L1) into
//          `KeyShard[ks]` (L2) before entering the normal conflict/wait/WFG
//          path.
//        - Strict 3-level lock DAG (zero mutex cycles):
//            `wfg_mu` (L0) -> `TxnShard[0..63]` (L1, asc) -> `KeyShard[0..63]` (L2, asc)
//   3. Non-Blocking Row-to-Table Lock Escalation & Non-Destructive Undo:
//        - `TUPLE` row locks (with `table_id != 0` when escalation is enabled)
//          pair with an internal table data-lock intent on
//          `EncodeTableDataLockKey(table_id)` (`"\x00row:tbl:" + 4B BE tid`),
//          recorded via the fast path once per `(txn, table)`.
//        - When a transaction's held tuple count on `table_id` reaches
//          `row_lock_escalation_threshold`, `TryEscalateTableDataLock()`
//          attempts a non-blocking upgrade (`ACCESS_EXCLUSIVE` for write
//          intents, `SHARE_LOCK` for read-only intents) obeying strict multi-
//          pass `L1(asc) -> L2(asc)` locking: if contended it skips without
//          waiting (zero deadlock risk) and retries after the next threshold
//          interval; if uncontended it grants the table data lock, marks
//          replaced tuple undo entries `skipped = true` in-place (preserving
//          all `stmt_undo_mark` / `savepoint_undo_marks` / `CaptureUndoMark`
//          offsets), and releases all individual tuple locks to bound memory.
//   4. Zero-Polling Interruptible Waits & Cross-Layer Deadlock Detection:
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
#include <cassert>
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

#include "common/base/config.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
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
  static constexpr size_t kStrongLockBuckets = 1024;
  static constexpr size_t kFastPathSlots = 16;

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
  //
  // When `delegating_owner_id != 0` (used by autonomous short DDL transactions
  // spawned synchronously on behalf of an active caller transaction, such as
  // on-demand auto-partition creation), Wait-For Graph cycle detection treats
  // the synchronous delegation edge `delegating_owner_id -> txn_id` as active
  // so both direct self-conflicts and multi-hop cross-owner FIFO deadlocks
  // fail immediately with `40P01 DEADLOCK_DETECTED`.
  [[nodiscard]] Result<LockAcquireOutcome> Acquire(
      uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
      std::string_view logical_key, RowLockMode mode,
      LockWaitPolicy wait_policy, SessionActivity* activity = nullptr,
      uint64_t lock_timeout_ms = 0,
      LockResourceKind kind = LockResourceKind::TUPLE,
      uint64_t delegating_owner_id = 0);

  // Returns true iff `owner_id` currently holds any lock mode on `logical_key`
  // (in either fast-path `fp_slots_` or materialized `held_locks`) that
  // conflicts with `requested_mode`. Acquires only `TxnShard::mu` (L1).
  [[nodiscard]] bool OwnerHoldsConflictingMode(
      uint64_t owner_id, LockResourceKind kind, std::string_view logical_key,
      RowLockMode requested_mode) const;

  // Atomically downgrades `from_owner_id`'s existing `ACCESS_EXCLUSIVE` lock on
  // `logical_key` to weak `co_mode` (`ACCESS_SHARE` or `ROW_EXCLUSIVE`) and
  // co-grants `co_mode` to `to_owner_id` inside one strict `L1(asc) -> L2`
  // critical section (with undo entry recorded on `to_owner_id`). Never blocks
  // and never deadlocks regardless of alphabetical lock ordering.
  [[nodiscard]] Status DowngradeAndCoGrant(
      uint64_t from_owner_id, uint64_t to_owner_id, uint32_t to_session_pid,
      uint32_t table_id, LockResourceKind kind, std::string_view logical_key,
      RowLockMode co_mode);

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

  struct FastPathSlot {
    std::string key;
    uint32_t table_id = 0;
    LockResourceKind kind = LockResourceKind::RELATION;
    uint8_t mode_mask = 0;
  };

  struct HeldLockEntry {
    uint8_t mode_mask = 0;
    LockResourceKind kind = LockResourceKind::TUPLE;
    bool has_strong_ref = false;
    uint32_t table_id = 0;
  };

  struct TableRowLockInfo {
    uint32_t count = 0;
    uint32_t committed_stmt_count = 0;
    uint32_t next_retry_at = 0;
    uint8_t intent_mask = 0;
    uint8_t escalated_mode_mask = 0;
    bool retain_escalated_for_txn = false;
    bool has_stmt_escalation = false;
    size_t stmt_escalation_base_mark = 0;
  };

  static constexpr uint8_t kNoFastPathSlot = UINT8_MAX;
  static constexpr size_t kInlineUndoCap = 4;

  struct LockUndoEntry {
    std::string key;
    uint8_t prev_mask = 0;  // 0 => newly acquired lock; non-zero => downgrade
    uint8_t fp_slot_idx =
        kNoFastPathSlot;   // Non-sentinel => key aliases `fp_slots_[idx].key`
    bool skipped = false;  // Marked in-place when replaced by escalation
    uint32_t tuple_table_id = 0;   // Non-zero for TUPLE row-lock entries
    uint32_t intent_table_id = 0;  // Table whose intent changed on acquire
    uint8_t prev_intent_mask = 0;  // Prior `TableRowLockInfo::intent_mask`
  };

  // Inline-buffered undo log eliminating heap allocations for autocommit and
  // small OLTP transactions holding `<= 4` locks (`SCHEMA` + `TABLE` MDL, etc.)
  // while spilling transparently to `std::vector` for larger transactions.
  struct SmallUndoLog {
    std::array<LockUndoEntry, kInlineUndoCap> inline_entries{};
    std::vector<LockUndoEntry> overflow;
    uint8_t inline_size = 0;

    [[nodiscard]] size_t size() const noexcept {
      return static_cast<size_t>(inline_size) + overflow.size();
    }

    [[nodiscard]] bool empty() const noexcept {
      return inline_size == 0 && overflow.empty();
    }

    [[nodiscard]] LockUndoEntry& operator[](size_t idx) noexcept {
      assert(idx < size());
      return (idx < kInlineUndoCap) ? inline_entries[idx]
                                    : overflow[idx - kInlineUndoCap];
    }

    [[nodiscard]] const LockUndoEntry& operator[](size_t idx) const noexcept {
      assert(idx < size());
      return (idx < kInlineUndoCap) ? inline_entries[idx]
                                    : overflow[idx - kInlineUndoCap];
    }

    [[nodiscard]] LockUndoEntry& back() noexcept {
      assert(!empty());
      return !overflow.empty() ? overflow.back()
                               : inline_entries[inline_size - 1];
    }

    [[nodiscard]] const LockUndoEntry& back() const noexcept {
      assert(!empty());
      return !overflow.empty() ? overflow.back()
                               : inline_entries[inline_size - 1];
    }

    void push_back(LockUndoEntry&& entry) {
      if (inline_size < kInlineUndoCap) {
        inline_entries[inline_size++] = std::move(entry);
      } else {
        overflow.push_back(std::move(entry));
      }
    }

    void pop_back() noexcept {
      assert(!empty());
      if (!overflow.empty()) {
        overflow.pop_back();
      } else {
        inline_entries[--inline_size] = LockUndoEntry{};
      }
    }

    void clear() noexcept {
      for (uint8_t i = 0; i < inline_size; ++i) {
        inline_entries[i] = LockUndoEntry{};
      }
      inline_size = 0;
      overflow.clear();
    }
  };

  struct TxnLockState {
    uint32_t session_pid = 0;
    ankerl::unordered_dense::map<std::string, HeldLockEntry,
                                 TransparentStringHash, std::equal_to<>>
        held_locks;
    std::array<FastPathSlot, kFastPathSlots> fp_slots_{};
    uint8_t fp_count_ = 0;
    ankerl::unordered_dense::map<size_t, uint32_t> strong_bucket_counts;
    ankerl::unordered_dense::map<uint32_t, TableRowLockInfo> row_locks_by_table;
    SmallUndoLog undo_log;
    size_t stmt_undo_mark = 0;
    std::vector<size_t> savepoint_undo_marks;

    // Populated strictly while this transaction is blocked inside `Acquire()`
    // so `HasWaiterForHolder()` can traverse live Wait-For edges directly from
    // `KeyShard::table` buckets.
    std::string waiting_key;
    RowLockMode waiting_mode = RowLockMode::ACCESS_SHARE;

    [[nodiscard]] std::string_view UndoEntryKey(
        const LockUndoEntry& entry) const noexcept {
      if (entry.fp_slot_idx != kNoFastPathSlot) {
        assert(entry.fp_slot_idx < fp_count_);
        return fp_slots_[entry.fp_slot_idx].key;
      }
      return entry.key;
    }

    [[nodiscard]] std::optional<size_t> FindFastPathSlotIndex(
        std::string_view key) const noexcept {
      for (size_t i = 0; i < fp_count_; ++i) {
        if (fp_slots_[i].key == key) {
          return i;
        }
      }
      return std::nullopt;
    }

    // Erases `fp_slots_[idx]` via swap-with-last while keeping every
    // `LockUndoEntry::fp_slot_idx` in `undo_log` valid: entries referencing
    // `idx` materialize their key string before `fp_slots_[idx]` is moved out,
    // and entries referencing the swapped tail slot are rewritten to `idx`.
    void EraseFastPathSlotAndPatchUndo(size_t idx, bool materialize_removed,
                                       FastPathSlot* out_removed = nullptr) {
      assert(idx < fp_count_);
      const size_t last_idx = static_cast<size_t>(fp_count_ - 1);
      if (materialize_removed) {
        const std::string& removed_key = fp_slots_[idx].key;
        for (size_t i = 0; i < undo_log.size(); ++i) {
          LockUndoEntry& ue = undo_log[i];
          if (ue.fp_slot_idx == idx) {
            ue.key = removed_key;
            ue.fp_slot_idx = kNoFastPathSlot;
          }
        }
      }
      if (out_removed != nullptr) {
        *out_removed = std::move(fp_slots_[idx]);
      }
      if (idx != last_idx) {
        fp_slots_[idx] = std::move(fp_slots_[last_idx]);
        for (size_t i = 0; i < undo_log.size(); ++i) {
          LockUndoEntry& ue = undo_log[i];
          if (ue.fp_slot_idx == last_idx) {
            ue.fp_slot_idx = static_cast<uint8_t>(idx);
          }
        }
      }
      fp_slots_[last_idx] = FastPathSlot{};
      --fp_count_;
    }

    [[nodiscard]] bool IsEmpty() const noexcept {
      return held_locks.empty() && fp_count_ == 0 &&
             savepoint_undo_marks.empty() && undo_log.empty() &&
             waiting_key.empty();
    }
  };

  struct ContendedKeyRef {
    std::string key;
    size_t shard_idx = 0;
  };

  struct alignas(64) TxnShard {
    mutable std::mutex mu;
    ankerl::unordered_dense::map<uint64_t, TxnLockState> txns;

    // Single-writer per-shard telemetry counters: every mutation occurs strictly
    // while holding `mu`, allowing relaxed non-RMW load+store updates without
    // cross-core cache-line bouncing while `GetStats()` sums lock-free.
    std::atomic<uint64_t> stat_fast_path_acquires{0};
    std::atomic<uint64_t> stat_fast_path_transfers{0};
    std::atomic<uint64_t> stat_row_lock_count{0};
    std::atomic<uint64_t> stat_row_lock_memory_bytes{0};
    std::atomic<uint64_t> stat_row_lock_escalations{0};
    std::atomic<uint64_t> stat_row_lock_escalation_skips{0};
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
    explicit State(LockManagerConfig cfg = {}) : config(cfg) {
      for (auto& c : strong_lock_counts_) {
        c.store(0, std::memory_order_relaxed);
      }
    }

    LockManagerConfig config;

    // Isolate read-mostly strong-lock buckets from `config` and `wfg_mu`.
    alignas(64) std::array<std::atomic<uint32_t>,
                           kStrongLockBuckets> strong_lock_counts_{};

    alignas(64) mutable std::mutex wfg_mu;
    ankerl::unordered_dense::map<uint64_t, TxnIdSet> wait_for;

    std::array<TxnShard, kNumTxnShards> txn_shards;
    std::array<KeyShard, kNumKeyShards> key_shards;
  };

  // RAII guard holding one in-flight strong-lock reference in
  // `State::strong_lock_counts_[bucket]` across fast-path transfer and lock
  // acquisition. Ownership transfers to `HeldLockEntry::has_strong_ref` via
  // `Disarm()` on grant; any error/timeout/skip path decrements automatically.
  class ScopedStrongBucketGuard {
   public:
    ScopedStrongBucketGuard(State& state, size_t bucket) noexcept
        : state_(&state), bucket_(bucket), armed_(true) {
      state_->strong_lock_counts_[bucket_].fetch_add(1,
                                                     std::memory_order_seq_cst);
    }

    ~ScopedStrongBucketGuard() {
      if (armed_ && state_ != nullptr) {
        state_->strong_lock_counts_[bucket_].fetch_sub(
            1, std::memory_order_seq_cst);
      }
    }

    ScopedStrongBucketGuard(const ScopedStrongBucketGuard&) = delete;
    ScopedStrongBucketGuard& operator=(const ScopedStrongBucketGuard&) = delete;

    [[nodiscard]] bool IsArmed() const noexcept { return armed_; }
    [[nodiscard]] size_t bucket() const noexcept { return bucket_; }
    void Disarm() noexcept { armed_ = false; }

   private:
    State* state_ = nullptr;
    size_t bucket_ = 0;
    bool armed_ = false;
  };

  struct GrantContext {
    ScopedStrongBucketGuard* strong_guard = nullptr;
    bool record_undo = true;
    uint32_t intent_table_id = 0;
    uint8_t prev_intent_mask = 0;
    bool* should_escalate_out = nullptr;
    RowLockMode* escalate_target_out = nullptr;
  };

  [[nodiscard]] static size_t KeyShardIndex(std::string_view key) noexcept {
    return static_cast<size_t>(HashBytes64(key)) & (kNumKeyShards - 1);
  }

  [[nodiscard]] static size_t TxnShardIndex(uint64_t txn_id) noexcept {
    return static_cast<size_t>((txn_id ^ (txn_id >> 6)) & (kNumTxnShards - 1));
  }

  [[nodiscard]] static size_t StrongLockBucketIndex(
      std::string_view key) noexcept {
    return static_cast<size_t>(HashBytes64(key)) & (kStrongLockBuckets - 1);
  }

  [[nodiscard]] static constexpr bool IsFastPathMdlKind(
      LockResourceKind kind) noexcept {
    return kind == LockResourceKind::RELATION ||
           kind == LockResourceKind::OBJECT;
  }

  [[nodiscard]] static constexpr bool IsWeakFastPathMode(
      RowLockMode mode) noexcept {
    return mode == RowLockMode::ACCESS_SHARE ||
           mode == RowLockMode::ROW_EXCLUSIVE;
  }

  [[nodiscard]] static constexpr bool IsStrongFastPathMode(
      RowLockMode mode) noexcept {
    return mode == RowLockMode::SHARE_LOCK ||
           mode == RowLockMode::SHARE_ROW_EXCLUSIVE ||
           mode == RowLockMode::ACCESS_EXCLUSIVE;
  }

  [[nodiscard]] static constexpr uint8_t StrongFastPathModeMask() noexcept {
    return static_cast<uint8_t>(LockModeBit(RowLockMode::SHARE_LOCK) |
                                LockModeBit(RowLockMode::SHARE_ROW_EXCLUSIVE) |
                                LockModeBit(RowLockMode::ACCESS_EXCLUSIVE));
  }

  [[nodiscard]] static constexpr bool IsEscalatedTableMode(
      RowLockMode mode) noexcept {
    return mode == RowLockMode::SHARE_LOCK ||
           mode == RowLockMode::ACCESS_EXCLUSIVE;
  }

  // Deterministic memory-footprint estimate for a single held `TUPLE` row lock
  // based purely on `key_len` so increments and decrements cancel out to exact
  // zero regardless of `std::string::capacity()` reallocations.
  [[nodiscard]] static constexpr uint64_t EstimateRowLockBytes(
      size_t key_len) noexcept {
    constexpr uint64_t kFixedOverheadBytes = 128;
    return kFixedOverheadBytes + 2u * static_cast<uint64_t>(key_len);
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
                                           const TxnIdSet& direct_blockers,
                                           uint64_t delegating_owner_id = 0);

  // Moves one fast-path slot belonging to `txn` into `txn.held_locks` and
  // `key_shard.table` (caller holds `TxnShard::mu` L1 and `KeyShard::mu` L2).
  static void TransferSingleFastPathSlotLocked(TxnShard& txn_shard,
                                               TxnLockState& txn,
                                               uint64_t txn_id, size_t fp_idx,
                                               KeyShard& key_shard);

  // Sweeps `txn_shards[0..63]` in strictly ascending L1 order, transferring
  // every fast-path slot matching `key` into `key_shards[KeyShardIndex(key)]`
  // (caller holds NO internal mutexes).
  static void TransferFastPathLocksForKey(State& state, std::string_view key);

  // Decrements `txn.strong_bucket_counts[bucket]` and appends `bucket` to
  // `*strong_decrements` so `strong_lock_counts_[bucket]` is decremented
  // strictly AFTER releasing `KeyShard::mu` and `TxnShard::mu`.
  static void RecordStrongBucketDecrementLocked(
      TxnLockState& txn, size_t bucket, std::vector<size_t>* strong_decrements);

  static void ApplyStrongBucketDecrements(
      State& state, const std::vector<size_t>& strong_decrements) noexcept;

  // Restores `EncodeTableDataLockKey(table_id)` back to
  // `prev_intent_mask | info.escalated_mode_mask` while caller holds
  // `TxnShard::mu` (L1). Acquires `KeyShard::mu` (L2) only if the intent key
  // was already materialized in `held_locks`.
  static void RestoreTableDataIntentLocked(
      State& state, TxnLockState& txn, uint64_t txn_id, uint32_t table_id,
      uint8_t prev_intent_mask, std::vector<ContendedKeyRef>* contended_keys,
      std::vector<size_t>* strong_decrements);

  // Releases a non-retained single-statement escalated table data lock on
  // `table_id` while caller holds `TxnShard::mu` (L1), queuing any strong-lock
  // bucket decrement and contended-waiter notification for execution after L1
  // unlocks.
  static void ReleaseEscalatedTableLockLocked(
      State& state, TxnLockState& txn, uint64_t txn_id, uint32_t table_id,
      std::vector<ContendedKeyRef>* contended_keys,
      std::vector<size_t>* strong_decrements);

  // Grants `mode` into `bucket` and `txn_state` (caller holds `TxnShard::mu`
  // and `KeyShard::mu`). Returns `true` iff an existing holder expanded its
  // held `mode_mask` while `bucket.waiters` was non-empty (requiring a WFG
  // refresh and shard CV wakeup so queued waiters observe any new conflict).
  [[nodiscard]] static bool GrantLockLocked(
      State& state, TxnShard& txn_shard, LockBucket& bucket, uint64_t txn_id,
      uint32_t session_pid, uint32_t table_id, LockResourceKind kind,
      std::string_view logical_key, RowLockMode mode, const GrantContext& ctx);

  // Core lock acquisition path supporting fast-path weak `RELATION` / `OBJECT`
  // MDL locks, strong MDL lazy transfers, and full L0 -> L1 -> L2 blocking
  // waits.
  [[nodiscard]] Result<LockAcquireOutcome> AcquireInternal(
      uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
      std::string_view logical_key, RowLockMode mode,
      LockWaitPolicy wait_policy, SessionActivity* activity,
      uint64_t lock_timeout_ms, LockResourceKind kind, bool record_undo,
      uint32_t intent_table_id, uint8_t prev_intent_mask,
      bool* should_escalate_out, RowLockMode* escalate_target_out,
      uint64_t delegating_owner_id = 0);

  // Attempts a non-blocking row-to-table data-lock escalation for
  // `(txn_id, table_id)` strictly obeying multi-pass `L1(asc) -> L2(asc)`
  // ordering (caller holds NO internal mutexes).
  void TryEscalateTableDataLock(uint64_t txn_id, uint32_t session_pid,
                                uint32_t table_id, RowLockMode target_mode);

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
  // and releases the entry's `KeyShard::mu` internally when not on the fast
  // path). Appends to `*contended_keys` iff the bucket has waiting transactions
  // that may be unblocked or whose WFG blockers changed.
  static void UndoEntryLocked(State& state, TxnShard& txn_shard,
                              TxnLockState& txn, uint64_t txn_id,
                              const LockUndoEntry& entry,
                              std::vector<ContendedKeyRef>* contended_keys,
                              std::vector<size_t>* strong_decrements);

  static void RollbackToUndoMarkLocked(
      State& state, TxnShard& txn_shard, uint64_t txn_id, size_t mark,
      std::vector<ContendedKeyRef>* contended_keys,
      std::vector<size_t>* strong_decrements);

  std::shared_ptr<State> state_;
};

}  // namespace rocksql
