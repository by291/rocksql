#pragma once

// =============================================================================
// txn/txn_iterator.hpp — Two-Way MVCC Merge Iterator (RocksDB-Free Header)
// =============================================================================
//
// `TxnIterator` presents a unified, sorted, tombstone-free logical-key scan over:
//   1. The transaction's committed-statement write buffer via
//      `TxnWriteBuffer::Iterator` (storage-decoupled cursor over `[start_key,
//      end_key)`).
//   2. Storage (`cf_data` or `cf_index` via `StorageIterator`), natively
//      filtered by RocksDB User-Defined Timestamps to the newest live version
//      with `commit_ts <= read_ts` inside `[start_key, end_key)` (empty
//      `end_key` denotes an unbounded upper end).
//
// Two-Way Merge & Visibility Invariants:
//   - Because RocksDB UDT resolves snapshot visibility (`commit_ts <= read_ts`)
//     and suppresses deletion tombstones natively in both `FORWARD` and
//     `BACKWARD` directions, `TxnIterator` performs a pure zero-copy 2-way
//     merge between `mem_iter_` and `db_iter_`.
//   - When both `mem_iter_` and `db_iter_` contain the same logical key,
//     `mem_iter_` unconditionally wins (Read-Your-Own-Writes). If the
//     write-buffer entry is a delete (`is_delete == true`), it suppresses the
//     live storage version underneath as well.
//   - `stmt_write_set_` is intentionally excluded by `TxnWriteBuffer`'s
//     committed iterator to prevent the Halloween Problem during DML scans.
//
// Compile-Firewall Invariant:
//   ZERO `<rocksdb/...>` includes in this header so `execution/` never
//   transitively imports RocksDB headers.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {

class RocksEngine;
class SessionActivity;

// MVCC snapshot range iterator yielding live `(LogicalKey, Value)` pairs in
// ascending (`FORWARD`) or descending (`BACKWARD`) logical-key byte order over
// `[start_key, end_key)`.
class TxnIterator {
 public:
  // Callers must ensure the underlying `TxnWriteBuffer` backing `mem_iter`
  // outlives this `TxnIterator` and is not mutated while scanning. When
  // `activity` is non-null, checks cooperative query cancellation every 1,024
  // skipped versions/tombstones and surfaces `SqlState::QUERY_CANCELED`.
  TxnIterator(const RocksEngine* engine, TxnWriteBuffer::Iterator mem_iter,
              uint64_t read_ts, std::string_view start_key,
              std::string_view end_key,
              ScanDirection dir = ScanDirection::FORWARD,
              ScanReadOptions scan_read_opts = kOltpScanReadOptions,
              const SessionActivity* activity = nullptr);

  // Attaches or replaces the cooperative cancellation handle checked during
  // tombstone-heavy scan loops.
  void SetActivity(const SessionActivity* activity) noexcept {
    activity_ = activity;
  }

  // Constructs a failed iterator holding `err` without allocating a storage
  // iterator (`Valid()` returns `false`, `Next()` is a no-op, and `status()`
  // returns `err`). Used by `Transaction::ScanRange` to propagate immediate SSI
  // serialization failures (`40001`).
  [[nodiscard]] static std::unique_ptr<TxnIterator> FromError(Status err);

  ~TxnIterator() = default;

  TxnIterator(const TxnIterator&) = delete;
  TxnIterator& operator=(const TxnIterator&) = delete;
  TxnIterator(TxnIterator&&) = delete;
  TxnIterator& operator=(TxnIterator&&) = delete;

  // True iff positioned on a valid live entry and no error has occurred.
  [[nodiscard]] bool Valid() const noexcept;

  // Advances to the next live logical key inside `[start_key_, end_key_)`.
  void Next();

  // Forward-only monotonic seek to the first live logical key `>= target_key`
  // inside `[start_key_, end_key_)`. No-op if `!Valid()` or
  // `target_key <= LogicalKey()`. Preserves full RYOW and SSI range coverage.
  void Seek(std::string_view target_key);

  // Returns the current logical key.
  // Precondition: `Valid()` is true. View remains valid until `Next()`.
  [[nodiscard]] std::string_view LogicalKey() const;

  // Returns the encoded row/index payload of the current live entry.
  // Precondition: `Valid()` is true. View remains valid until `Next()`.
  [[nodiscard]] std::string_view Value() const;

  // Returns any storage, spill-read, or SSI error encountered during iteration.
  [[nodiscard]] const Status& status() const noexcept { return status_; }

 private:
  enum class Source {
    NONE,
    WRITE_SET,
    WRITE_SET_OVERRIDING_DB,
    STORAGE,
  };

  // Private error-only constructor backing `FromError()`.
  explicit TxnIterator(Status err);

  // Advances `db_iter_` by one live key in `dir_` and captures storage errors.
  void StepDbIterator();

  // Checks `activity_->CheckCancelled()` every 1,024 skipped versions or
  // tombstones. Returns true iff the iterator was cancelled (`status_` set to
  // `QUERY_CANCELED` and `active_source_` cleared).
  [[nodiscard]] bool CheckCancelledOnSkip();

  // Executes the two-way merge step between `mem_iter_` and `db_iter_`,
  // suppressing write-buffer deletes until a live entry or EOF is reached.
  // Leaves active cursors parked on the yielded entry so `LogicalKey()` and
  // `Value()` remain strictly zero-copy.
  void PositionToNextLiveEntry();

  TxnWriteBuffer::Iterator mem_iter_;

  ScanDirection dir_ = ScanDirection::FORWARD;
  std::string start_key_;
  std::string end_key_;

  std::unique_ptr<StorageIterator> db_iter_;
  const SessionActivity* activity_ = nullptr;
  uint64_t skipped_entries_ = 0;

  Source active_source_ = Source::NONE;
  Status status_ = Status::Ok();
};

}  // namespace rocksql
