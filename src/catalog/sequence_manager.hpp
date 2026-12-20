#pragma once

// =============================================================================
// catalog/sequence_manager.hpp — Monotonic Object IDs, `_rowid` & SEQUENCE Runtime
// =============================================================================
//
// Owns all non-transactional monotonic counter and sequence runtime state in
// non-UDT `cf_sys`:
//   1. Seven chunk-allocated monotonic object ID counters (`kIdChunkSize = 64`):
//      `seq:next_table_id`, `seq:next_index_id`, `seq:next_seq_id`,
//      `seq:next_schema_id`, `seq:next_view_id`, `seq:next_type_id`,
//      `seq:next_stat_id`. Chunk rollover persists directly to `cf_sys` so
//      IDs survive aborted DDL and crashes without `meta_seq_persist_mu_`.
//   2. Per-table `_rowid` allocators (`cf_sys["seq:rowid:<tid>"]`, chunk 64),
//      plus uncommitted keyless-table `_rowid` staging inside
//      `Transaction::ddl_journal()`.
//   3. User `SEQUENCE` runtime slots (`cf_sys["seq_val:<sid>"]`, Protobuf
//      `SequenceValueStatePb`) using overflow-safe `__int128` stepping, plus
//      uncommitted sequence runtime staging inside `Transaction::ddl_journal()`.
//
// Acyclic Lock Hierarchy (Zero `pending_ddl_barriers`, Zero `ddl_cv`):
//   - `id_mu_` (leaf): guards the 7 chunked object-ID allocators.
//   - `rowid_shards_[tid & 63].mu` / `seq_shards_[sid & 63].mu`
//       (`std::shared_mutex`, 64 cache-line-aligned shards)
//       -> `AtomicRowIdSlot::refill_mu` (ascending `table_id`)
//       -> `AtomicSeqSlot::refill_mu` (ascending `seq_id`):
//       * Hot `NextValFastById` / `AllocateRowIdFastById` acquire ONLY a
//         `shared_lock` on 1 of 64 shards to fetch the `shared_ptr` slot, then
//         allocate via a single lock-free 64-bit packed CAS on `lease_state`
//         (`[version:32 | remaining:31 | active:1]`) — ZERO mutexes and ZERO
//         RocksDB writes within a durable lease!
//       * Cold lease refills, `SetVal`, and `TxnManager::ExecuteBarrierDdlCommit`
//         (`AcquireCommitLocks`) lock `slot->refill_mu` and atomically
//         invalidate `lease_state` (`active = 0, version + 1`) before mutating
//         or dropping the slot.
//     Because `SequenceManager` never acquires `TxnManager`, `LockManager`, or
//     `CatalogStore` locks, `[Active Leader Role] -> shard.mu -> refill_mu` is
//     100% acyclic.
// =============================================================================

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;
class Transaction;
class TxnDdlJournal;

class SequenceManager {
 public:
  static constexpr size_t kNumSlotShards = 64;
  static constexpr uint32_t kIdChunkSize = 64;
  static constexpr int64_t kRowIdLeaseBatch = 1024;
  static constexpr int64_t kRowIdChunkSize = kRowIdLeaseBatch;
  static constexpr int64_t kDefaultSeqLeaseBatch = 256;
  static constexpr int64_t kMinSeqChunkSteps = kDefaultSeqLeaseBatch;
  static constexpr uint32_t kMaxLeaseBatch = (1u << 30);

  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kNextIndexIdKey = "seq:next_index_id";
  static constexpr const char* kNextSeqIdKey = "seq:next_seq_id";
  static constexpr const char* kNextSchemaIdKey = "seq:next_schema_id";
  static constexpr const char* kNextViewIdKey = "seq:next_view_id";
  static constexpr const char* kNextMatviewIdKey = "seq:next_matview_id";
  static constexpr const char* kNextTypeIdKey = "seq:next_type_id";
  static constexpr const char* kNextStatIdKey = "seq:next_stat_id";
  static constexpr const char* kNextPaxSegmentIdKey = "seq:next_pax_segment_id";
  static constexpr const char* kRowIdSeqKeyPrefix = "seq:rowid:";
  static constexpr const char* kSeqValKeyPrefix = "seq_val:";

  SequenceManager(RocksEngine* engine, bool sync_wal) noexcept
      : engine_(engine), sync_wal_(sync_wal) {}

  SequenceManager(const SequenceManager&) = delete;
  SequenceManager& operator=(const SequenceManager&) = delete;
  SequenceManager(SequenceManager&&) = delete;
  SequenceManager& operator=(SequenceManager&&) = delete;

  [[nodiscard]] static std::string RowIdKey(uint32_t table_id);
  [[nodiscard]] static std::string SeqValKey(uint32_t seq_id);

  // Validates a sequence definition's type bounds, increment, min/max, start,
  // and cache settings per PostgreSQL rules.
  [[nodiscard]] static Status ValidateSequenceEntry(
      const SequenceCatalogEntry& entry);

  // Normalizes defaults and validates a `CreateSequenceRequest`.
  [[nodiscard]] static Status BuildValidatedSequenceEntry(
      const CreateSequenceRequest& req, SequenceCatalogEntry* out_entry);

  // Applies an `AlterSequenceRequest` against `base` and `(cur_val, is_called)`,
  // returning the updated definition and `(new_val, new_is_called)`.
  [[nodiscard]] static Status ApplyAlterSequenceOptions(
      const SequenceCatalogEntry& base, const AlterSequenceRequest& req,
      int64_t cur_val, bool is_called, SequenceCatalogEntry* out_entry,
      int64_t* out_new_val, bool* out_new_is_called);

  // Recovers all 7 object-ID watermarks, `seq:rowid:*`, and `seq_val:*` from
  // `cf_sys` on startup, harmonizing watermarks against maximum loaded object
  // IDs so crashes never cause ID reuse.
  struct LoadedIdFloors {
    uint32_t max_table_id = 0;
    uint32_t max_index_id = 0;
    uint32_t max_seq_id = 0;
    uint32_t max_schema_id = 1;  // `public` occupies fixed `schema_id = 1`
    uint32_t max_view_id = 0;
    uint32_t max_matview_id = 0;
    uint32_t max_type_id = 0;
    uint32_t max_stat_id = 0;
  };

  [[nodiscard]] Status LoadFromDisk(
      const LoadedIdFloors& floors,
      const ankerl::unordered_dense::map<uint32_t, SequenceCatalogEntry>&
          committed_sequences,
      const ankerl::unordered_dense::set<uint32_t>& committed_table_ids);

  // --- Chunked Monotonic Object-ID Allocators (`cf_sys`, chunk 64) ---------

  [[nodiscard]] Result<uint32_t> AllocateTableId();
  [[nodiscard]] Result<uint32_t> AllocateIndexId();
  [[nodiscard]] Result<uint32_t> AllocateSeqId();
  [[nodiscard]] Result<uint32_t> AllocateSchemaId();
  [[nodiscard]] Result<uint32_t> AllocateViewId();
  [[nodiscard]] Result<uint32_t> AllocateMatviewId();
  [[nodiscard]] Result<uint32_t> AllocateTypeId();
  [[nodiscard]] Result<uint32_t> AllocateStatId();

  // Allocates the next globally monotonic 64-bit PAX ledger segment ID
  // (persisted in `cf_sys["seq:next_pax_segment_id"]` in chunks of 64).
  [[nodiscard]] Result<uint64_t> AllocatePaxSegmentId();

  // Ensures the in-memory `seq:next_pax_segment_id` floor is strictly above
  // `max_existing_segment_id` recovered from `PaxSegmentLedger::Load()`.
  void HarmonizePaxSegmentIdFloor(uint64_t max_existing_segment_id) noexcept;

  // --- Runtime Operations (`NextVal`, `SetVal`, `AllocateRowId`) -----------

  // Reads current `(cur_val, is_called)` for `ALTER SEQUENCE` validation.
  [[nodiscard]] std::pair<int64_t, bool> InspectSequenceRuntime(
      uint32_t seq_id, const SequenceCatalogEntry& visible_def,
      const Transaction* viewer_txn) const;

  // Fast path for committed sequences when the caller has no uncommitted DDL
  // overlay (`txn == nullptr || (!txn->HasMetaWrites() &&
  // txn->ddl_journal().Empty())`), bypassing `CatalogStore::snapshot_mu_` and
  // advancing via the lock-free packed-CAS atomic lease.
  [[nodiscard]] Result<int64_t> NextValFastById(uint32_t seq_id);

  // Advances `seq_id` atomically (using `viewer_txn->ddl_journal()` when
  // staged in the active transaction, otherwise advancing committed
  // `AtomicSeqSlot` via lock-free packed-CAS atomic leases with chunked
  // `cf_sys["seq_val:<sid>"]` rollover).
  [[nodiscard]] Result<int64_t> NextVal(uint32_t seq_id,
                                        const SequenceCatalogEntry& visible_def,
                                        bool exists_committed,
                                        Transaction* viewer_txn);

  // Sets `seq_id`'s runtime value to `(val, is_called)`.
  [[nodiscard]] Status SetVal(uint32_t seq_id,
                              const SequenceCatalogEntry& visible_def,
                              bool exists_committed, int64_t val,
                              bool is_called, Transaction* viewer_txn);

  // Fast path for committed tables whose `AtomicRowIdSlot` is eagerly
  // registered in `rowid_shards_` on load / `CREATE TABLE` commit and erased on
  // `DROP TABLE` commit (bypasses `CatalogStore::snapshot_mu_` with zero lazy
  // slot resurrection). Returns `SqlState::UNDEFINED_TABLE` (`42P01`) if the
  // table does not exist or has been dropped.
  [[nodiscard]] Result<int64_t> AllocateRowIdFastById(uint32_t table_id);

  // Allocates the next monotonic `_rowid` for `table_id` (staging in
  // `viewer_txn->ddl_journal()` for uncommitted tables, or advancing the
  // eagerly registered committed `AtomicRowIdSlot` with chunk-1024
  // `cf_sys["seq:rowid:<tid>"]` rollover).
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id,
                                              bool exists_committed,
                                              Transaction* viewer_txn);

  // Allocates a contiguous monotonic range `[base, base + count)` of hidden
  // `_rowid`s in a single batched `AtomicRowIdSlot` / `cf_sys` HWM update.
  [[nodiscard]] Result<int64_t> AllocateRowIdRangeFastById(uint32_t table_id,
                                                           uint64_t count);
  [[nodiscard]] Result<int64_t> AllocateRowIdRange(uint32_t table_id,
                                                   uint64_t count,
                                                   bool exists_committed,
                                                   Transaction* viewer_txn);

  // --- Barrier DDL Commit Coordination (Sorted Slot Locks) -----------------

 private:
  // Single-word packed lease state layout:
  //   [version: 32 bits (63..32) | remaining: 31 bits (31..1) | active: 1 bit (0)]
  [[nodiscard]] static constexpr uint64_t PackLease(uint32_t version,
                                                    uint32_t remaining,
                                                    bool active) noexcept {
    return (static_cast<uint64_t>(version) << 32) |
           ((static_cast<uint64_t>(remaining) & 0x7FFFFFFFull) << 1) |
           (active ? 1ull : 0ull);
  }
  [[nodiscard]] static constexpr uint32_t LeaseVersion(
      uint64_t state) noexcept {
    return static_cast<uint32_t>(state >> 32);
  }
  [[nodiscard]] static constexpr uint32_t LeaseRemaining(
      uint64_t state) noexcept {
    return static_cast<uint32_t>((state >> 1) & 0x7FFFFFFFull);
  }
  [[nodiscard]] static constexpr bool IsLeaseActive(uint64_t state) noexcept {
    return (state & 1ull) != 0ull;
  }

  [[nodiscard]] static constexpr size_t SlotShardIndex(uint32_t id) noexcept {
    return static_cast<size_t>(id & (kNumSlotShards - 1));
  }

  struct ChunkedIdCounter {
    const char* sys_key = nullptr;
    uint32_t next_id = 1;
    uint32_t persisted_hwm = 0;
  };

  struct ChunkedIdCounter64 {
    const char* sys_key = nullptr;
    uint64_t next_id = 1;
    uint64_t persisted_hwm = 0;
  };

  struct alignas(64) AtomicRowIdSlot {
    // Single-word packed lease state: `[version:32 | remaining:31 | active:1]`.
    std::atomic<uint64_t> lease_state{0};

    // Immutable for a given `(version, active=1)` epoch (`increment == +1`).
    // Stored as relaxed atomics so concurrent lock-free CAS readers and cold
    // refill writers have zero C++ data races under TSan.
    std::atomic<int64_t> lease_base{1};
    std::atomic<uint32_t> lease_total{0};

    // Cold-path mutex acquired strictly on lease refill or `DROP TABLE`.
    mutable std::mutex refill_mu;

    bool dropped = false;
    bool exhausted = false;
    int64_t next_id = 1;
    int64_t persisted_hwm = 0;

    AtomicRowIdSlot(int64_t next, int64_t hwm,
                    bool is_exhausted = false) noexcept
        : exhausted(is_exhausted), next_id(next), persisted_hwm(hwm) {}
  };

  struct SeqRuntimeState {
    int64_t cur_val = 1;
    bool is_called = false;
    int64_t persisted_hwm = 1;
    bool persisted_is_called = false;
  };

  struct alignas(64) AtomicSeqSlot {
    // Single-word packed lease state: `[version:32 | remaining:31 | active:1]`.
    std::atomic<uint64_t> lease_state{0};

    // Immutable for a given `(version, active=1)` epoch. Stored as relaxed
    // atomics to guarantee zero C++ data races under ThreadSanitizer.
    std::atomic<int64_t> lease_base{0};
    std::atomic<int64_t> lease_increment{1};
    std::atomic<uint32_t> lease_total{0};

    // Cold-path mutex acquired strictly on lease refill, `SetVal`,
    // `InspectSequenceRuntime`, `ALTER SEQUENCE`, `DROP SEQUENCE`, and
    // `AcquireCommitLocks`.
    mutable std::mutex refill_mu;

    bool dropped = false;
    SequenceCatalogEntry def;
    SeqRuntimeState rt;

    AtomicSeqSlot(SequenceCatalogEntry d, SeqRuntimeState r)
        : def(std::move(d)), rt(r) {}
  };

  struct alignas(64) RowIdShard {
    mutable std::shared_mutex mu;
    ankerl::unordered_dense::map<uint32_t, std::shared_ptr<AtomicRowIdSlot>>
        slots;
  };

  struct alignas(64) SeqShard {
    mutable std::shared_mutex mu;
    ankerl::unordered_dense::map<uint32_t, std::shared_ptr<AtomicSeqSlot>>
        slots;
  };

  // Attempts to claim one value from `slot`'s active packed atomic lease
  // without taking any mutex. Returns `true` and populates `*out` on success.
  [[nodiscard]] static bool TryClaimSeqLeaseFast(AtomicSeqSlot* slot,
                                                 int64_t* out) noexcept;
  [[nodiscard]] static bool TryClaimRowIdLeaseFast(AtomicRowIdSlot* slot,
                                                   int64_t* out) noexcept;

  // Atomically invalidates any active lease (`active = 0, version + 1`) and
  // reconciles all fast-path values consumed prior to invalidation into
  // `slot->rt` / `slot->next_id`. Caller MUST hold `slot->refill_mu`.
  static void InvalidateAndSyncSeqSlotLocked(AtomicSeqSlot* slot) noexcept;
  static void InvalidateAndSyncRowIdSlotLocked(AtomicRowIdSlot* slot) noexcept;

  // Allocates one value from an existing committed `AtomicSeqSlot` using the
  // lock-free fast path first and falling back to `slot->refill_mu` on cold
  // lease refill, `CYCLE` wrap, or exhaustion.
  [[nodiscard]] Result<int64_t> AllocateFromCommittedSeqSlot(
      uint32_t seq_id, const std::shared_ptr<AtomicSeqSlot>& slot);
  [[nodiscard]] Result<int64_t> AllocateFromCommittedRowIdSlot(
      uint32_t table_id, const std::shared_ptr<AtomicRowIdSlot>& slot);

 public:
  // Holds sorted `RowIdSlot::mu` and `SeqSlot::mu` locks across DDL validation,
  // `WriteBatch`, `watermark_->Complete()`, and in-memory slot publication.
  class CommitLockGuard {
   public:
    CommitLockGuard() = default;
    ~CommitLockGuard() = default;

    CommitLockGuard(const CommitLockGuard&) = delete;
    CommitLockGuard& operator=(const CommitLockGuard&) = delete;
    CommitLockGuard(CommitLockGuard&&) = default;
    CommitLockGuard& operator=(CommitLockGuard&&) = default;

    // Validates committed `ALTER SEQUENCE` without `RESTART` against locked
    // live `cur_val`, and stages all `cf_sys["seq_val:<sid>"]` and
    // `cf_sys["seq:rowid:<tid>"]` puts/deletes into `batch`.
    struct SeqCommitOp {
      uint32_t seq_id = 0;
      bool is_delete = false;
      bool existed_committed = false;
      SequenceCatalogEntry new_def;
      SequenceCatalogEntry prev_def;
      bool has_staged_runtime = false;
      int64_t staged_last_val = 0;
      bool staged_is_called = false;
    };

    [[nodiscard]] Status ValidateAndStageSysWrites(
        const std::vector<SeqCommitOp>& seq_ops,
        const std::vector<uint32_t>& dropped_committed_table_ids,
        const std::vector<std::pair<uint32_t, int64_t>>& surviving_rowid_hwms,
        const std::vector<uint32_t>& new_committed_table_ids,
        StorageWriteBatch* batch);

    // Applies committed sequence and `_rowid` slot mutations in memory while
    // STILL holding the sorted slot locks (called strictly after `WriteBatch`
    // and `watermark_->Complete()` succeed).
    void ApplyCommitted();

   private:
    friend class SequenceManager;

    SequenceManager* mgr_ = nullptr;
    std::vector<std::pair<uint32_t, std::shared_ptr<AtomicRowIdSlot>>>
        locked_rowid_slots_;
    std::vector<std::unique_lock<std::mutex>> rowid_locks_;
    std::vector<std::pair<uint32_t, std::shared_ptr<AtomicSeqSlot>>>
        locked_seq_slots_;
    std::vector<std::unique_lock<std::mutex>> seq_locks_;

    // Prepared in-memory post-commit state computed during
    // `ValidateAndStageSysWrites()`.
    struct PreparedSeqApply {
      uint32_t seq_id = 0;
      bool is_delete = false;
      SequenceCatalogEntry new_def;
      bool update_rt = false;
      int64_t new_cur_val = 0;
      bool new_is_called = false;
      int64_t new_hwm = 0;
      bool new_persisted_is_called = false;
    };
    struct PreparedNewRowId {
      uint32_t table_id = 0;
      int64_t next_id = 1;
      int64_t persisted_hwm = 0;
    };
    std::vector<PreparedSeqApply> prepared_seq_applies_;
    std::vector<uint32_t> prepared_dropped_rowids_;
    std::vector<PreparedNewRowId> prepared_new_rowids_;
  };

  // Acquires sorted `RowIdSlot::mu` (for `dropped_committed_table_ids`) and
  // sorted `SeqSlot::mu` (for all committed `seq_id`s in `seq_ops`) in a single
  // lock-ordered pass.
  [[nodiscard]] CommitLockGuard AcquireCommitLocks(
      const std::vector<CommitLockGuard::SeqCommitOp>& seq_ops,
      const std::vector<uint32_t>& dropped_committed_table_ids);

 private:
  [[nodiscard]] Result<uint32_t> AllocateFromCounter(ChunkedIdCounter* counter);

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;

  std::mutex id_mu_;
  ChunkedIdCounter table_id_counter_{kNextTableIdKey, 1, 0};
  ChunkedIdCounter index_id_counter_{kNextIndexIdKey, 1, 0};
  ChunkedIdCounter seq_id_counter_{kNextSeqIdKey, 1, 0};
  ChunkedIdCounter schema_id_counter_{kNextSchemaIdKey, 2, 0};
  ChunkedIdCounter view_id_counter_{kNextViewIdKey, 1, 0};
  ChunkedIdCounter matview_id_counter_{kNextMatviewIdKey, 1, 0};
  ChunkedIdCounter type_id_counter_{kNextTypeIdKey, 20000, 0};
  ChunkedIdCounter stat_id_counter_{kNextStatIdKey, 1, 0};
  ChunkedIdCounter64 pax_segment_id_counter_{kNextPaxSegmentIdKey, 1, 0};

  std::array<RowIdShard, kNumSlotShards> rowid_shards_;
  std::array<SeqShard, kNumSlotShards> seq_shards_;
};

}  // namespace rocksql
