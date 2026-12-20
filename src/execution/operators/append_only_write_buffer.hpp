#pragma once

// =============================================================================
// execution/operators/append_only_write_buffer.hpp — Adaptive Dual-Path Write
//                                                    Buffer for `USING pax`
// =============================================================================
//
// Embedded inside `PhysicalInsert` for concrete `APPEND_ONLY` (`USING pax`)
// tables (and shared automatically across `INSERT VALUES`, `INSERT ... SELECT`,
// `PhysicalPartitionInsert`, and `CopyExecutor` `COPY FROM`):
//
//   - Path A (`total_rows < pax_direct_write_min_rows`, default 4,096):
//     Buffers validated user-width rows under `OperatorMemoryPool` and flushes
//     them on `Finalize()` (or early on memory pressure) to the latest active
//     RocksDB staging prefix `S_stage` (`Catalog::CurrentActiveStorageId`),
//     acquiring zero row locks and writing zero secondary index entries.
//   - Path B (`total_rows >= pax_direct_write_min_rows`, or `0` to force
//     immediate Direct-to-PAX):
//     Promotes seamlessly into a streaming `AppendOnlySegmentStream` writing
//     immutable `.pax` files (`uses_ledger_commit_ts = true`), `fsync`ing file
//     and directory metadata, and staging `REGISTER_SEGMENT` records in
//     `TxnPaxWriteBuffer` for lock-free non-barrier Group Commit with **zero**
//     RocksDB `cf_data` writes.
//
// Safe on error / statement abort / `ROLLBACK TO SAVEPOINT`: destructor and
// `Abort()` unlink any unfinished `.pax` stream files and release 100% of
// tracked `OperatorMemoryPool` bytes.
// =============================================================================

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

class AppendOnlySegmentStream;
class Catalog;
struct ExecContext;
struct TableCatalogEntry;
class Transaction;

class AppendOnlyWriteBuffer {
 public:
  AppendOnlyWriteBuffer(std::shared_ptr<const TableCatalogEntry> table,
                        Transaction* txn, Catalog* catalog,
                        const ExecContext* exec_ctx = nullptr);
  ~AppendOnlyWriteBuffer() noexcept;

  AppendOnlyWriteBuffer(const AppendOnlyWriteBuffer&) = delete;
  AppendOnlyWriteBuffer& operator=(const AppendOnlyWriteBuffer&) = delete;
  AppendOnlyWriteBuffer(AppendOnlyWriteBuffer&&) = delete;
  AppendOnlyWriteBuffer& operator=(AppendOnlyWriteBuffer&&) = delete;

  // Appends one already-validated user-width row (post-`GENERATED STORED`,
  // `NOT NULL`, `CHECK`, and `partition_bound` checks; excludes hidden
  // `_rowid`). Automatically promotes from `BUFFERING` to `DIRECT_PAX` once
  // `total_rows_ >= direct_write_min_rows_`, or flushes buffered rows to
  // `S_stage` if resident buffer memory exceeds its soft byte ceiling.
  [[nodiscard]] Status AppendValidatedRow(std::span<const Value> user_row);

  // Flushes any rows currently held in `BUFFERING` mode into the table's
  // active RocksDB `S_stage` prefix and releases their tracked memory.
  // No-op when already in `DIRECT_PAX` mode or when no rows are buffered.
  [[nodiscard]] Status FlushToStageIfBuffering();

  // Completes the statement write: flushes remaining `BUFFERING` rows to
  // `S_stage`, or finishes & `fsync`s all Direct-to-PAX `.pax` segments and
  // stages their `REGISTER_SEGMENT` records into `TxnPaxWriteBuffer`.
  [[nodiscard]] Status Finalize();

  // Discards any buffered rows, unlinks unfinished Direct-to-PAX `.pax` files,
  // and releases all tracked memory. Idempotent.
  void Abort() noexcept;

  [[nodiscard]] uint64_t buffered_bytes() const noexcept {
    return buffered_bytes_;
  }
  [[nodiscard]] uint64_t total_rows() const noexcept { return total_rows_; }
  [[nodiscard]] bool promoted_to_direct_pax() const noexcept {
    return mode_ == Mode::DIRECT_PAX || did_promote_to_direct_pax_;
  }

 private:
  enum class Mode : uint8_t {
    BUFFERING = 0,
    DIRECT_PAX = 1,
    FINALIZED = 2,
    ABORTED = 3,
  };

  [[nodiscard]] Status PromoteToDirectPax();
  [[nodiscard]] Status AppendRowToDirectStream(
      std::span<const Value> user_row);
  [[nodiscard]] Result<int64_t> NextBatchedRowId();
  [[nodiscard]] uint32_t ResolveActiveStageStorageId() const noexcept;
  void ReleaseBufferedRows() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;

  OperatorMemoryPool mem_tracker_;
  uint64_t direct_write_min_rows_ = 0;
  uint64_t stage_flush_byte_cap_ = 0;

  Mode mode_ = Mode::BUFFERING;
  bool did_promote_to_direct_pax_ = false;

  // Buffered user-width rows held while `mode_ == Mode::BUFFERING`.
  std::vector<std::vector<Value>> buffered_rows_;
  uint64_t buffered_bytes_ = 0;
  uint64_t tracked_bytes_ = 0;
  uint64_t total_rows_ = 0;

  // Precomputed full-table column IDs (including hidden `_rowid`) for TOAST
  // encoding during `S_stage` flushes.
  std::vector<uint32_t> full_col_ids_;

  // Active Direct-to-PAX segment stream (populated only once promoted).
  std::unique_ptr<AppendOnlySegmentStream> stream_;

  // Local monotonic `_rowid` batch cursor refilled via
  // `Catalog::AllocateRowIdRange` while streaming in `DIRECT_PAX` mode.
  int64_t rowid_cursor_ = 0;
  int64_t rowid_end_ = 0;
};

}  // namespace rocksql
