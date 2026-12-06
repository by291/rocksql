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
//   - `mu_` -> `slot->mu` (in strictly ascending ID order):
//       * `NextVal` / `SetVal` / `AllocateRowId` look up (or lazily create) a
//         slot under `mu_`, release `mu_`, and then lock `slot->mu` across
//         optional `cf_sys` rollover I/O.
//       * `TxnManager::ExecuteBarrierDdlCommit` (holding `[Active Leader Role]`)
//         acquires affected committed `RowIdSlot::mu` and `SeqSlot::mu` locks
//         in strictly ascending ID order via `AcquireCommitLocks(...)`, holding
//         them across `ALTER SEQUENCE` re-validation, `WriteBatch`,
//         `watermark_->Complete()`, and in-memory slot update/drop.
//     Because `SequenceManager` never acquires `TxnManager`, `LockManager`, or
//     `CatalogStore` locks, `[Active Leader Role] -> mu_ -> slot->mu` is 100%
//     acyclic and completely eliminates `pending_ddl_barriers` / `ddl_cv`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/status.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;
class Transaction;
class TxnDdlJournal;

class SequenceManager {
 public:
  static constexpr uint32_t kIdChunkSize = 64;
  static constexpr int64_t kRowIdChunkSize = 64;
  static constexpr int64_t kMinSeqChunkSteps = 32;

  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kNextIndexIdKey = "seq:next_index_id";
  static constexpr const char* kNextSeqIdKey = "seq:next_seq_id";
  static constexpr const char* kNextSchemaIdKey = "seq:next_schema_id";
  static constexpr const char* kNextViewIdKey = "seq:next_view_id";
  static constexpr const char* kNextTypeIdKey = "seq:next_type_id";
  static constexpr const char* kNextStatIdKey = "seq:next_stat_id";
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
    uint32_t max_type_id = 0;
    uint32_t max_stat_id = 0;
  };

  [[nodiscard]] Status LoadFromDisk(
      const LoadedIdFloors& floors,
      const ankerl::unordered_dense::map<uint32_t, SequenceCatalogEntry>&
          committed_sequences);

  // --- Chunked Monotonic Object-ID Allocators (`cf_sys`, chunk 64) ---------

  [[nodiscard]] Result<uint32_t> AllocateTableId();
  [[nodiscard]] Result<uint32_t> AllocateIndexId();
  [[nodiscard]] Result<uint32_t> AllocateSeqId();
  [[nodiscard]] Result<uint32_t> AllocateSchemaId();
  [[nodiscard]] Result<uint32_t> AllocateViewId();
  [[nodiscard]] Result<uint32_t> AllocateTypeId();
  [[nodiscard]] Result<uint32_t> AllocateStatId();

  // --- Runtime Operations (`NextVal`, `SetVal`, `AllocateRowId`) -----------

  // Reads current `(cur_val, is_called)` for `ALTER SEQUENCE` validation.
  [[nodiscard]] std::pair<int64_t, bool> InspectSequenceRuntime(
      uint32_t seq_id, const SequenceCatalogEntry& visible_def,
      const Transaction* viewer_txn) const;

  // Advances `seq_id` atomically (using `viewer_txn->ddl_journal()` when
  // staged in the active transaction, otherwise advancing committed `SeqSlot`
  // with chunked `cf_sys["seq_val:<sid>"]` rollover).
  [[nodiscard]] Result<int64_t> NextVal(
      uint32_t seq_id, const SequenceCatalogEntry& visible_def,
      bool exists_committed, Transaction* viewer_txn);

  // Sets `seq_id`'s runtime value to `(val, is_called)`.
  [[nodiscard]] Status SetVal(uint32_t seq_id,
                              const SequenceCatalogEntry& visible_def,
                              bool exists_committed, int64_t val,
                              bool is_called, Transaction* viewer_txn);

  // Allocates the next monotonic `_rowid` for `table_id` (staging in
  // `viewer_txn->ddl_journal()` for uncommitted tables, or advancing committed
  // `RowIdSlot` with chunk-64 `cf_sys["seq:rowid:<tid>"]` rollover).
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id,
                                              bool exists_committed,
                                              Transaction* viewer_txn);

  // --- Barrier DDL Commit Coordination (Sorted Slot Locks) -----------------

 private:
  struct ChunkedIdCounter {
    const char* sys_key = nullptr;
    uint32_t next_id = 1;
    uint32_t persisted_hwm = 0;
  };

  struct RowIdSlot {
    std::mutex mu;
    bool dropped = false;
    int64_t next_id = 1;
    int64_t persisted_hwm = 0;

    RowIdSlot(int64_t next, int64_t hwm) noexcept
        : next_id(next), persisted_hwm(hwm) {}
  };

  struct SeqRuntimeState {
    int64_t cur_val = 1;
    bool is_called = false;
    int64_t persisted_hwm = 1;
    bool persisted_is_called = false;
  };

  struct SeqSlot {
    std::mutex mu;
    bool dropped = false;
    SequenceCatalogEntry def;
    SeqRuntimeState rt;

    SeqSlot(SequenceCatalogEntry d, SeqRuntimeState r)
        : def(std::move(d)), rt(r) {}
  };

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
        StorageWriteBatch* batch);

    // Applies committed sequence and `_rowid` slot mutations in memory while
    // STILL holding the sorted slot locks (called strictly after `WriteBatch`
    // and `watermark_->Complete()` succeed).
    void ApplyCommitted();

   private:
    friend class SequenceManager;

    SequenceManager* mgr_ = nullptr;
    std::vector<std::pair<uint32_t, std::shared_ptr<RowIdSlot>>>
        locked_rowid_slots_;
    std::vector<std::unique_lock<std::mutex>> rowid_locks_;
    std::vector<std::pair<uint32_t, std::shared_ptr<SeqSlot>>>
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
  ChunkedIdCounter type_id_counter_{kNextTypeIdKey, 20000, 0};
  ChunkedIdCounter stat_id_counter_{kNextStatIdKey, 1, 0};

  mutable std::mutex mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<RowIdSlot>>
      rowid_slots_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<SeqSlot>> seq_slots_;
};

}  // namespace rocksql
