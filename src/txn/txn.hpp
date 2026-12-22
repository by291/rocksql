#pragma once

// =============================================================================
// txn/txn.hpp — MVCC Transaction Handle & Write-Buffer / Savepoint Facade
// =============================================================================
//
// Defines the per-transaction MVCC state, isolation/access-mode characteristics,
// statement-level write buffering, savepoint lifecycle, and snapshot read API
// consumed by query execution operators and managed by `TxnManager`.
//
// Two-Tier Write Buffering (Halloween Problem & Atomic Statement Rollback):
//   1. All in-memory mutation staging, committed-statement buffering,
//      READ COMMITTED per-key conflict timestamps, and undo-log savepoints are
//      delegated to `TxnWriteBuffer` (`write_buffer_`).
//   2. Reads (`Get()`, `ScanPrefix()`, and `ScanRange()`) inspect ONLY:
//        `(RocksDB cf_data @ read_ts_) MERGE write_buffer_.committed_`
//      They NEVER observe in-flight `stmt_write_set_` entries. Consequently, a
//      statement like `UPDATE t SET k = k + 1` scans a stable statement-start
//      snapshot, eliminating the Halloween Problem, while `RollbackStatement()`
//      discards failed partial statement writes without harming earlier
//      statements or active savepoints in the same transaction.
//
// MVCC Visibility Rules:
//   - A committed version in RocksDB `cf_data` is visible iff its commit
//     timestamp satisfies `commit_ts <= read_ts_`.
//   - For any logical key present in `write_buffer_.committed_`, the
//     transaction's own prior buffered write (Put or Delete tombstone) shadows
//     RocksDB unconditionally (Read-Your-Own-Writes).
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "storage/scan_options.hpp"
#include "storage/toast_codec.hpp"
#include "txn/commit_watermark_tracker.hpp"
#include "txn/lock_mode.hpp"
#include "txn/txn_cagg_dirty_tracker.hpp"
#include "txn/txn_ddl_journal.hpp"
#include "txn/txn_pax_write_buffer.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {

class LockManager;
class RocksEngine;
class SessionActivity;
class SsiManager;
class StorageAccess;
class TxnIterator;
class TxnManager;

namespace detail {
struct ActiveTxnRegistry;

// Thread-safe holder for the optional post-abort callback invoked strictly when
// a transaction with uncommitted `0x03` metadata writes aborts (explicitly via
// `TxnManager::Abort()` or via RAII `~Transaction()`). Shared via `shared_ptr`
// so `~Transaction()` never dangles if the callback is detached during shutdown.
struct PostAbortCallbackSlot {
  mutable std::mutex mu;
  std::function<void(uint64_t)> cb;

  void Invoke(uint64_t txn_id) const noexcept {
    std::function<void(uint64_t)> local_cb;
    {
      std::lock_guard<std::mutex> lock(mu);
      local_cb = cb;
    }
    if (local_cb) {
      local_cb(txn_id);
    }
  }
};

// Thread-safe holder for best-effort cleanup of uncommitted `.pax` staging
// files discarded by `RollbackStatement()`, `RollbackToSavepoint()`,
// `TxnManager::Abort()`, `~Transaction()`, or same-txn table drops.
struct PaxOrphanCleanupSlot {
  mutable std::mutex mu;
  std::function<void(std::span<const std::string>)> cb;

  void Invoke(std::span<const std::string> orphan_paths) const noexcept;
};
}  // namespace detail

// Lightweight thread-safe per-table high-water commit-timestamp tracker shared
// between `TxnManager` and active `Transaction`s.
//
// Updated strictly BEFORE `watermark_->Complete()` for every committed table
// row write (`KeyCodec::kTablePrefix`), `TRUNCATE`, or destructive table
// rewrite (`ALTER TABLE`). Enables O(1) concurrent-write detection in
// `Catalog::CreateIndexInTxn` and `Catalog::HasPostSnapshotCommittedWrites`
// (including post-snapshot `DELETE`s) without scanning RocksDB.
class TableWriteTsTracker {
 public:
  void RecordTableWrite(uint32_t table_id, uint64_t commit_ts) {
    if (table_id == 0 || commit_ts == 0) {
      return;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto& slot = last_write_ts_[table_id];
    if (commit_ts > slot) {
      slot = commit_ts;
    }
  }

  [[nodiscard]] uint64_t MaxWriteTs(uint32_t table_id) const {
    if (table_id == 0) {
      return 0;
    }
    std::shared_lock<std::shared_mutex> lock(mu_);
    const auto it = last_write_ts_.find(table_id);
    return (it != last_write_ts_.end()) ? it->second : 0;
  }

  [[nodiscard]] bool HasWritesAfter(uint32_t table_id, uint64_t read_ts) const {
    if (table_id == 0) {
      return false;
    }
    std::shared_lock<std::shared_mutex> lock(mu_);
    const auto it = last_write_ts_.find(table_id);
    return it != last_write_ts_.end() && it->second > read_ts;
  }

 private:
  mutable std::shared_mutex mu_;
  ankerl::unordered_dense::map<uint32_t, uint64_t> last_write_ts_;
};

// Active MVCC transaction handle owned by callers via `std::unique_ptr`.
// Must not outlive the `RocksEngine` passed to `TxnManager`.
class Transaction {
 public:
  enum class State {
    ACTIVE,
    COMMITTED,
    ABORTED,
  };

  ~Transaction();

  Transaction(const Transaction&) = delete;
  Transaction& operator=(const Transaction&) = delete;
  Transaction(Transaction&&) = delete;
  Transaction& operator=(Transaction&&) = delete;

  [[nodiscard]] uint64_t txn_id() const noexcept { return txn_id_; }
  [[nodiscard]] uint64_t read_ts() const noexcept { return read_ts_; }

  // Returns the highest durably published commit timestamp visible to new
  // snapshots (`watermark_->VisibleTs()`, or `UINT64_MAX` when no watermark
  // tracker is attached). Enables O(1) conflict-free short-circuiting after
  // row-lock acquisition when `VisibleTs() <= read_ts()`.
  [[nodiscard]] uint64_t VisibleTs() const noexcept {
    return watermark_ ? watermark_->VisibleTs()
                      : std::numeric_limits<uint64_t>::max();
  }
  [[nodiscard]] int64_t start_pg_usecs() const noexcept {
    return start_pg_usecs_;
  }
  [[nodiscard]] IsolationLevel isolation_level() const noexcept {
    return isolation_level_;
  }
  [[nodiscard]] AccessMode access_mode() const noexcept { return access_mode_; }
  [[nodiscard]] bool is_read_only() const noexcept {
    return access_mode_ == AccessMode::READ_ONLY;
  }
  [[nodiscard]] bool is_deferrable() const noexcept { return deferrable_; }
  [[nodiscard]] bool safe_snapshot_exempt() const noexcept {
    return safe_snapshot_exempt_;
  }
  [[nodiscard]] TxnCharacteristics characteristics() const noexcept {
    return TxnCharacteristics{isolation_level_, access_mode_, deferrable_};
  }
  [[nodiscard]] State state() const noexcept { return state_; }
  [[nodiscard]] RocksEngine* engine() const noexcept { return engine_; }
  [[nodiscard]] StorageAccess* storage_access() const noexcept;

  // Tracks whether any snapshot-consuming query or DML statement has executed
  // in this transaction (`SET TRANSACTION` rejects characteristic changes once
  // `query_executed()` becomes true).
  [[nodiscard]] bool query_executed() const noexcept { return query_executed_; }
  void MarkQueryExecuted() noexcept { query_executed_ = true; }

  // --- Statement-Level Write Buffering -------------------------------------

  // Buffers an encoded row or index mutation in `write_buffer_`'s statement
  // tier. Invisible to `Get()`, `ScanPrefix()`, and `ScanRange()` until
  // `CommitStatement()`. Defense-in-depth rejects `READ_ONLY` mode (25006)
  // and enforces `txn_max_write_bytes` (53400).
  [[nodiscard]] Status BufferPut(std::string logical_key,
                                 std::string encoded_value, WriteIntent intent);

  // Buffers a tombstone deletion marker in `write_buffer_`'s statement tier.
  // Invisible to committed reads until `CommitStatement()`. Defense-in-depth
  // rejects `READ_ONLY` mode (25006) and enforces `txn_max_write_bytes`
  // (53400).
  [[nodiscard]] Status BufferDelete(std::string logical_key);

  // --- Transactional Catalog Metadata (`0x03`) & DDL Side-Effect Journal ---

  // Applies a `KeyCodec::kMetaPrefix (0x03)` catalog Put or Delete directly
  // into `write_buffer_`'s committed tier (with automatic savepoint undo
  // recording). Rejects `READ_ONLY` transactions with SQLSTATE 25006.
  [[nodiscard]] Status ApplyMetaPut(const std::string& logical_key,
                                    std::string encoded_value);
  [[nodiscard]] Status ApplyMetaDelete(const std::string& logical_key);

  [[nodiscard]] bool HasMetaWrites() const noexcept {
    return write_buffer_.HasMetaWrites();
  }

  [[nodiscard]] uint64_t MetaMutationEpoch() const noexcept {
    return write_buffer_.MetaMutationEpoch();
  }

  [[nodiscard]] Status ForEachMetaWriteIncludingStatement(
      const std::function<bool(std::string_view, const WriteEntry&)>& fn)
      const {
    return write_buffer_.ForEachMetaWriteIncludingStatement(fn);
  }

  [[nodiscard]] TxnDdlJournal& ddl_journal() noexcept { return ddl_journal_; }
  [[nodiscard]] const TxnDdlJournal& ddl_journal() const noexcept {
    return ddl_journal_;
  }

  // --- Non-Barrier Authoritative PAX Segment Staging (Stage 2A) ------------
  // Stages a pre-written, fsync'd `.pax` segment `REGISTER_SEGMENT` op in the
  // active statement tier so pure DML commits coalesce inside
  // `ExecuteDmlGroupBatch()` without triggering a global DDL barrier. Rejects
  // `READ_ONLY` transactions with SQLSTATE 25006.
  [[nodiscard]] Status StagePaxSegmentOp(StagedPaxSegmentOp op);

  [[nodiscard]] TxnPaxWriteBuffer& pax_write_buffer() noexcept {
    return pax_write_buffer_;
  }
  [[nodiscard]] const TxnPaxWriteBuffer& pax_write_buffer() const noexcept {
    return pax_write_buffer_;
  }

  // --- Continuous Aggregate Dirty-Bucket Tracking (Stage 3C) ---------------
  // Records touched source timestamps or `full_resync` markers into the
  // savepoint-aware statement tier, persisted atomically to
  // `cf_sys["cagg_dirty:<cagg_id>:<commit_ts>"]` across all 3 commit paths.
  [[nodiscard]] TxnCaggDirtyTracker& cagg_dirty_tracker() noexcept {
    return cagg_dirty_tracker_;
  }
  [[nodiscard]] const TxnCaggDirtyTracker& cagg_dirty_tracker() const noexcept {
    return cagg_dirty_tracker_;
  }

  // --- Adopted Autonomous Auto-Partitions (Stage 1C) -------------------------
  // Records a child partition `table_id` created (or discovered post-snapshot)
  // via autonomous on-demand auto-partitioning so this transaction's
  // `CatalogStore::VisibleSnapshot()` overlays that partition across subsequent
  // statements under `REPEATABLE READ` / `SERIALIZABLE` WITHOUT setting
  // `HasMetaWrites()` or entering the global DDL commit barrier.
  void RecordAdoptedAutoPartition(uint32_t child_table_id) {
    if (child_table_id == 0) {
      return;
    }
    std::lock_guard<std::mutex> lock(adopted_partitions_mu_);
    for (uint32_t existing : adopted_auto_partition_ids_) {
      if (existing == child_table_id) {
        return;
      }
    }
    adopted_auto_partition_ids_.push_back(child_table_id);
    adopted_partition_epoch_.fetch_add(1, std::memory_order_release);
  }

  [[nodiscard]] bool HasAdoptedAutoPartitions() const noexcept {
    return adopted_partition_epoch_.load(std::memory_order_acquire) != 0;
  }

  [[nodiscard]] uint64_t AdoptedPartitionEpoch() const noexcept {
    return adopted_partition_epoch_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::vector<uint32_t> CopyAdoptedAutoPartitionIds() const {
    if (!HasAdoptedAutoPartitions()) {
      return {};
    }
    std::lock_guard<std::mutex> lock(adopted_partitions_mu_);
    return adopted_auto_partition_ids_;
  }

  // Promotes all writes in the statement tier into `write_buffer_`'s committed
  // state and clears the statement tier. Preserves write-intent conflict
  // semantics across sequential statements (e.g., DELETE followed by INSERT on
  // the same key) and snapshots undo records when savepoints are active.
  [[nodiscard]] Status CommitStatement();

  // Discards all buffered mutations from the current statement without
  // modifying committed-statement writes or active savepoints.
  void RollbackStatement();

  // Returns true iff `logical_key` has already been buffered in the active
  // statement write set (used by PhysicalInsert to detect duplicate PKs within
  // a single multi-row INSERT statement).
  [[nodiscard]] Result<bool> HasPendingStatementWrite(
      std::string_view logical_key) const;

  // Returns whether `logical_key` currently has a pending `PUT`, a pending
  // `DELETE` tombstone, or `NONE` in the active statement write set.
  [[nodiscard]] Result<PendingWriteKind> GetPendingStatementWriteState(
      std::string_view logical_key) const;

  // Returns the number of distinct logical keys currently buffered across
  // completed statements in this transaction (excluding rolled-back savepoints).
  [[nodiscard]] size_t write_count() const noexcept {
    return write_buffer_.CommittedCount();
  }

  // Returns true iff this transaction has at least one live committed-statement
  // write whose logical key starts with `prefix`. O(1) when no writes exist.
  [[nodiscard]] Result<bool> HasWritesInPrefix(std::string_view prefix) const {
    return write_buffer_.HasWritesInPrefix(prefix);
  }

  // Returns true iff `write_buffer_` holds at least one committed-statement
  // non-`0x03` data or index mutation (`live_committed_count_ >
  // committed_meta_write_count_`), returning `false` for read-only and
  // `0x03`-only DDL transactions.
  [[nodiscard]] bool HasCommittedDataWrites() const noexcept {
    return write_buffer_.HasCommittedDataWrites();
  }

  // Opens a forward-only iterator over this transaction's committed-statement
  // mutations across BOTH `committed_mem_` and `committed_spill_` in
  // `[start_key, end_key)` (empty `end_key` denotes unbounded). Strictly
  // excludes in-flight `stmt_` writes to preserve Halloween immunity.
  [[nodiscard]] std::unique_ptr<TxnWriteBuffer::CommittedIterator>
  NewCommittedDataIterator(std::string_view start_key,
                           std::string_view end_key) const {
    return std::make_unique<TxnWriteBuffer::CommittedIterator>(
        write_buffer_.NewCommittedIterator(start_key, end_key,
                                           ScanDirection::FORWARD));
  }

  // Returns true iff the current active statement has buffered mutations that
  // have not yet been promoted by `CommitStatement()`.
  [[nodiscard]] bool has_uncommitted_statement_writes() const noexcept {
    return write_buffer_.HasUncommittedStatementWrites() ||
           pax_write_buffer_.HasUncommittedStatementOps() ||
           cagg_dirty_tracker_.HasUncommittedStatementEntries();
  }

  [[nodiscard]] const TxnBufferConfig& spill_config() const noexcept {
    return write_buffer_.config();
  }

  [[nodiscard]] SpillEngine* spill_engine() const noexcept {
    return write_buffer_.spill_engine();
  }

  // --- Physical `storage_id` -> Logical `table_id` Mapping -----------------
  //
  // Tables that have undergone O(1) `TRUNCATE TABLE` store their physical KV
  // keys under a monotonic `storage_id != table_id`. Callers accessing a
  // physical prefix register `(storage_id -> table_id)` once so `SsiManager`,
  // `TableWriteTsTracker`, `AUTO-ANALYZE`, and `ChangeStream` always key by
  // logical `table_id`. Zero-overhead no-op when `storage_id == table_id` and
  // thread-safe for parallel workers sharing one `Transaction*`.
  void RecordStorageTableMapping(uint32_t storage_id, uint32_t table_id) const;

  [[nodiscard]] uint32_t ResolveLogicalTableId(uint32_t raw_id) const noexcept;

  // Returns all distinct rotated `storage_id`s (`storage_id != table_id`) that
  // were recorded against `table_id` during this transaction, sorted ascending.
  // Used by `ColumnarScanSession::OpenAppendOnly` to surface cross-swap
  // same-txn RYOW writes when a background `FlushStagingToPax` rotated
  // `storage_id` after `read_ts_`.
  [[nodiscard]] std::vector<uint32_t> GetWrittenStorageIdsForTable(
      uint32_t table_id) const;

  // Streams all committed-statement non-delete local puts in `write_buffer_`
  // whose logical key begins with `prefix` (strictly excluding `stmt_write_set_`
  // and performing ZERO RocksDB reads). Used by `OpenAppendOnly` Layer 3.
  [[nodiscard]] Status ForEachCommittedLocalWriteInPrefix(
      std::string_view prefix,
      const std::function<Status(std::string_view key, std::string_view value)>&
          cb) const;

  [[nodiscard]] size_t write_buffer_estimated_bytes() const noexcept {
    return write_buffer_.EstimatedWriteBytes();
  }

  [[nodiscard]] TxnBufferStats write_buffer_stats() const noexcept {
    return write_buffer_.GetStats();
  }

  // --- Savepoint Lifecycle -------------------------------------------------

  // Pushes a named savepoint onto the undo stack; duplicate names shadow
  // earlier savepoints of the same name per PostgreSQL semantics.
  void Savepoint(std::string name);

  // Rolls back committed-statement writes to the topmost savepoint matching
  // `name` (keeping that savepoint active and discarding inner savepoints).
  // Returns SQLSTATE 3B001 if no matching savepoint exists.
  [[nodiscard]] Status RollbackToSavepoint(std::string_view name);

  // Destroys the topmost savepoint matching `name` and all inner savepoints
  // without undoing any mutations. Returns SQLSTATE 3B001 if not found.
  [[nodiscard]] Status ReleaseSavepoint(std::string_view name);

  [[nodiscard]] size_t savepoint_depth() const noexcept {
    return write_buffer_.SavepointDepth();
  }

  // Returns the 0-based stack index (from outermost) of the topmost savepoint
  // matching `name`, or `std::nullopt` if absent.
  [[nodiscard]] std::optional<size_t> FindSavepointIndex(
      std::string_view name) const;

  // --- Pessimistic Row Locking & EPQ Support -------------------------------

  // Result of inspecting the newest committed and durably published MVCC
  // version (`commit_ts <= watermark_->VisibleTs()`) of `logical_key` in
  // RocksDB `cf_data` regardless of `read_ts_` (used after acquiring a row
  // lock to detect concurrent updates under REPEATABLE READ / READ COMMITTED).
  struct LatestCommittedRow {
    bool exists = false;
    bool is_tombstone = false;
    uint64_t commit_ts = 0;
    std::string value;
  };

  // Acquires a row-level lock on `logical_key` (table `table_id`) via
  // `LockManager::Acquire`, automatically forwarding `activity->pid()` when
  // `activity` is non-null.
  [[nodiscard]] Result<LockAcquireOutcome> AcquireRowLock(
      std::string_view logical_key, uint32_t table_id, RowLockMode mode,
      LockWaitPolicy wait_policy, SessionActivity* activity = nullptr,
      uint64_t lock_timeout_ms = 0);

  // Rolls back the last uncommitted row-lock undo entry for `logical_key` if
  // acquired during the current statement (used when EPQ or multi-table
  // `SKIP LOCKED` skips a row without losing locks held by earlier rows or
  // earlier statements).
  void ReleaseLastRowLockIfNew(std::string_view logical_key);

  // Captures the current lock undo-log mark before locking a candidate row
  // across one or more target tables so any newly added locks/upgrades for
  // that row can be rolled back atomically via `RollbackLocksToMark(mark)`
  // without touching re-entrant locks already held from earlier rows.
  [[nodiscard]] size_t CaptureLockUndoMark() const;
  void RollbackLocksToMark(size_t mark);

  // Fetches the newest committed and durably published version
  // (`commit_ts <= watermark_->VisibleTs()`, live row or tombstone) of
  // `logical_key` from RocksDB `cf_data` regardless of `read_ts_`.
  [[nodiscard]] Result<LatestCommittedRow> GetLatestCommittedRow(
      std::string_view logical_key) const;

  // Returns true iff `logical_key` already has a committed-statement mutation
  // in `write_buffer_` (meaning this transaction already holds its EXCLUSIVE
  // lock and no concurrent writer could have modified it since).
  [[nodiscard]] Result<bool> HasLocalWrite(std::string_view logical_key) const;

  // Records a per-key `READ COMMITTED` conflict-timestamp floor observed during
  // EPQ re-read of a concurrently committed row so `CommitStatement()` advances
  // the committed entry's `conflict_ts` and `Commit()` passes
  // First-Committer-Wins cleanly.
  [[nodiscard]] Status RecordReadCommittedConflictTs(
      std::string_view logical_key, uint64_t conflict_ts);

  // --- Snapshot Reads ------------------------------------------------------

  // Point-reads `logical_key` from `(RocksDB @ read_ts_) MERGE write_buffer_`,
  // applying cache hints from `read_opts`. Tombstones (either in
  // `write_buffer_` or as the newest visible RocksDB version) are suppressed
  // and return `std::nullopt`.
  [[nodiscard]] Result<std::optional<std::string>> Get(
      std::string_view logical_key,
      ScanReadOptions read_opts = kOltpScanReadOptions) const;

  // Batched point-read of `logical_keys` from `(RocksDB @ read_ts_) MERGE
  // write_buffer_`, applying cache hints from `read_opts`. Returns a vector
  // aligned 1-to-1 with `logical_keys` (`out[i]` is `std::nullopt` when
  // `logical_keys[i]` is absent or shadowed by a tombstone). Preserves
  // identical MVCC, RYOW, and `SERIALIZABLE` SSI semantics to calling
  // `Get(logical_keys[i])` for every key, while amortizing RocksDB lookup
  // overhead, exploiting sorted SST block locality, and probing `cf_data` /
  // `cf_index` Whole-Key Full Bloom Filters via native `DB::MultiGet`.
  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGet(
      std::span<const std::string_view> logical_keys,
      ScanReadOptions read_opts = kOltpScanReadOptions) const;

  // --- Out-of-Line TOAST Blob Reads (`cf_blob`, `0x04` prefix) -------------
  //
  // Reads `0x04`-prefixed `cf_blob` entries with RYOW + MVCC snapshot
  // visibility while deliberately bypassing `SsiManager` (blob keys are
  // single-owner and protected by their owning `0x01` row's SIRead/FCW locks).
  // When `include_statement == false` (default), excludes in-flight `stmt_`
  // entries to preserve Halloween immunity; set `include_statement == true`
  // strictly for in-flight statement self-reads before `CommitStatement()`.
  [[nodiscard]] Result<std::optional<std::string>> GetBlob(
      std::string_view blob_key, bool include_statement = false,
      ScanReadOptions read_opts = kOltpScanReadOptions) const;

  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGetBlobs(
      std::span<const std::string_view> blob_keys,
      bool include_statement = false,
      ScanReadOptions read_opts = kOltpScanReadOptions) const;

  // Opens a two-way merge iterator over `(RocksDB @ read_ts_) MERGE
  // write_buffer_` for all logical keys in the half-open range
  // `[start_key, end_key)` in `dir` (`FORWARD` ascending or `BACKWARD`
  // descending) order. An empty `end_key` denotes an unbounded upper end.
  // Callers must ensure `this` outlives the returned iterator and must not call
  // `CommitStatement()` or `RollbackToSavepoint()` while the iterator is
  // active.
  [[nodiscard]] std::unique_ptr<TxnIterator> ScanRange(
      std::string_view start_key, std::string_view end_key,
      ScanDirection dir = ScanDirection::FORWARD,
      ScanReadOptions read_opts = kOltpScanReadOptions,
      const SessionActivity* activity = nullptr) const;

  // Registers a single half-open `[start_key, end_key)` SIRead range lock for
  // `SERIALIZABLE` transactions (`!safe_snapshot_exempt_`) without opening an
  // iterator. Used by parallel scan coordinators so the full table prefix is
  // registered once before dispatching lock-free worker sub-range iterators.
  [[nodiscard]] Status RecordSsiReadRange(std::string_view start_key,
                                          std::string_view end_key) const;

  // Identical to `ScanRange` except that SSI range-lock registration is skipped
  // because the caller has already registered an enclosing SIRead range via
  // `RecordSsiReadRange`. Thread-safe for concurrent read-only workers.
  [[nodiscard]] std::unique_ptr<TxnIterator> ScanRangeNoSsi(
      std::string_view start_key, std::string_view end_key,
      ScanDirection dir = ScanDirection::FORWARD,
      ScanReadOptions read_opts = kOltpScanReadOptions,
      const SessionActivity* activity = nullptr) const;

  // Opens a two-way merge iterator over `(RocksDB @ read_ts_) MERGE
  // write_buffer_` for all logical keys beginning with `prefix`, delegating
  // to `ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix))`.
  [[nodiscard]] std::unique_ptr<TxnIterator> ScanPrefix(
      std::string_view prefix, ScanReadOptions read_opts = kOltpScanReadOptions,
      const SessionActivity* activity = nullptr) const;

  // --- Foreign-Key Enforcement Reads (Statement-Inclusive / Latest MVCC) ---

  // Zero-copy live entry view yielded by `ForEachPrefixIncludingLatest`,
  // recording whether the entry originated from a post-snapshot committed write
  // by another transaction (`commit_ts > read_ts_`).
  struct LatestMergedEntryView {
    std::string_view logical_key;
    std::string_view value;
    bool from_post_snapshot_commit = false;
    uint64_t commit_ts = 0;
  };

  // Point-reads `logical_key` from `(RocksDB @ read_ts_) MERGE committed_
  // MERGE stmt_write_set_`. Tombstones in any overriding tier return
  // `std::nullopt`. Used strictly by end-of-statement FK verification so
  // multi-row self-referencing statements observe their own buffered writes.
  [[nodiscard]] Result<std::optional<std::string>> GetIncludingStatement(
      std::string_view logical_key) const;

  // Streams all live entries beginning with `prefix` in O(1) RAM by merging:
  //   RocksDB newest committed version (`commit_ts <= watermark_->VisibleTs()`)
  //     <- `committed_`
  //     <- `stmt_write_set_`
  // Invokes `callback(entry)` for each live entry in ascending logical-key
  // order; returning `false` stops the scan immediately (e.g., on first parent
  // match or first violation). Callers must not mutate `write_buffer_`
  // (`BufferPut`, `BufferDelete`, `CommitStatement`, or `RollbackToSavepoint`)
  // from inside `callback`. Used by `FkEnforcer` to detect both local
  // uncommitted child rows AND post-snapshot committed child rows.
  [[nodiscard]] Status ForEachPrefixIncludingLatest(
      std::string_view prefix,
      const std::function<Result<bool>(const LatestMergedEntryView&)>& callback,
      ScanReadOptions read_opts = kOltpScanReadOptions,
      const SessionActivity* activity = nullptr) const;

  // Returns true iff any transaction committed a table row write, `TRUNCATE`,
  // or destructive table rewrite on `table_id` with `commit_ts > read_ts_`.
  [[nodiscard]] bool HasTableWritesAfter(uint32_t table_id) const;

 private:
  friend class TxnManager;

  Transaction(
      uint64_t txn_id, uint64_t read_ts, IsolationLevel isolation_level,
      AccessMode access_mode, bool deferrable, uint32_t session_pid,
      RocksEngine* engine, std::shared_ptr<CommitWatermarkTracker> watermark,
      std::shared_ptr<detail::ActiveTxnRegistry> registry,
      std::shared_ptr<LockManager> lock_manager,
      std::shared_ptr<SsiManager> ssi_manager,
      std::shared_ptr<TableWriteTsTracker> table_write_ts_tracker = nullptr,
      std::shared_ptr<detail::PostAbortCallbackSlot> post_abort_cb = nullptr,
      std::shared_ptr<detail::PaxOrphanCleanupSlot> pax_orphan_cb = nullptr,
      TxnBufferConfig txn_buffer_config = {},
      RootMemoryPool* memory_pool = nullptr,
      SpillEngine* spill_engine = nullptr, int64_t start_pg_usecs = 0);

  void CleanupOrphanPaxFiles(
      std::span<const std::string> orphan_paths) const noexcept;

  uint64_t txn_id_ = 0;
  uint64_t read_ts_ = 0;
  int64_t start_pg_usecs_ = 0;
  IsolationLevel isolation_level_ = IsolationLevel::REPEATABLE_READ;
  AccessMode access_mode_ = AccessMode::READ_WRITE;
  bool deferrable_ = false;
  bool safe_snapshot_exempt_ = false;
  bool query_executed_ = false;
  uint32_t session_pid_ = 0;
  RocksEngine* engine_ = nullptr;
  std::shared_ptr<CommitWatermarkTracker> watermark_;
  std::shared_ptr<detail::ActiveTxnRegistry> registry_;
  std::shared_ptr<LockManager> lock_manager_;
  std::shared_ptr<SsiManager> ssi_manager_;
  std::shared_ptr<TableWriteTsTracker> table_write_ts_tracker_;
  std::shared_ptr<detail::PostAbortCallbackSlot> post_abort_cb_;
  std::shared_ptr<detail::PaxOrphanCleanupSlot> pax_orphan_cb_;
  State state_ = State::ACTIVE;

  TxnWriteBuffer write_buffer_;
  TxnDdlJournal ddl_journal_;
  TxnPaxWriteBuffer pax_write_buffer_;
  TxnCaggDirtyTracker cagg_dirty_tracker_;

  // Thread-safe physical `storage_id` -> logical `table_id` map populated
  // lazily only when this transaction touches a truncated table
  // (`storage_id != table_id`). Fast-path readers inspect
  // `has_storage_table_mappings_` with a single acquire load.
  mutable std::atomic<bool> has_storage_table_mappings_{false};
  mutable std::shared_mutex storage_table_map_mu_;
  mutable ankerl::unordered_dense::map<uint32_t, uint32_t> storage_to_table_id_;

  // Thread-safe set of autonomously created / post-snapshot child partition
  // `table_id`s adopted by this transaction for `REPEATABLE READ` RYOW
  // visibility. Fast-path readers pay only one acquire load of `0`.
  std::atomic<uint64_t> adopted_partition_epoch_{0};
  mutable std::mutex adopted_partitions_mu_;
  std::vector<uint32_t> adopted_auto_partition_ids_;

  // Set right before submitting this transaction's PAX ledger mutations into
  // RocksDB's `WriteBatch` / WAL. Once set, a subsequent `Abort()` or
  // `~Transaction()` after a `WriteBatch` / `SyncWAL()` error MUST NOT unlink
  // staged `.pax` files directly (since WAL bytes may have entered OS page
  // cache and replay on restart); `ColumnarManager::RecoverOnOpen()` Step C
  // reconciles them safely against durable `cf_sys` state.
  std::atomic<bool> pax_submitted_to_wal_{false};
};

// Transaction-scoped `ToastResolver` supporting RYOW + MVCC snapshot blob
// lookups with optional statement-tier visibility (`include_statement == true`
// for in-flight self-reads before `CommitStatement()`) and lightweight local
// fetch telemetry counters for `EXPLAIN (ANALYZE, BUFFERS)`.
class TxnToastResolver final : public ToastResolver {
 public:
  explicit TxnToastResolver(const Transaction* txn,
                            bool include_statement = false,
                            ScanReadOptions scan_opts = kOltpScanReadOptions)
      : txn_(txn),
        include_statement_(include_statement),
        scan_opts_(scan_opts) {}

  [[nodiscard]] Result<std::optional<std::string>> GetBlob(
      std::string_view blob_key) const override;

  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGetBlobs(
      std::span<const std::string_view> blob_keys) const override;

  void RecordToastFetch(uint64_t fetches,
                        uint64_t bytes) const noexcept override {
    toast_fetches_ += fetches;
    toast_bytes_ += bytes;
  }

  [[nodiscard]] uint64_t toast_fetches() const noexcept {
    return toast_fetches_;
  }
  [[nodiscard]] uint64_t toast_bytes() const noexcept { return toast_bytes_; }
  void ResetTelemetry() const noexcept {
    toast_fetches_ = 0;
    toast_bytes_ = 0;
  }

 private:
  const Transaction* txn_ = nullptr;
  bool include_statement_ = false;
  ScanReadOptions scan_opts_ = kOltpScanReadOptions;
  mutable uint64_t toast_fetches_ = 0;
  mutable uint64_t toast_bytes_ = 0;
};

}  // namespace rocksql
