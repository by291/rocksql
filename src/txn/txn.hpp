#pragma once

// =============================================================================
// txn/txn.hpp — MVCC Transaction Handle & Two-Tier Statement Write Buffer
// =============================================================================
//
// Defines the per-transaction MVCC state, isolation levels, write intents, and
// read/write buffering API consumed by query execution operators and managed by
// `TxnManager`.
//
// Two-Tier Write Buffering (Halloween Problem & Atomic Statement Rollback):
//   1. `stmt_write_set_` holds mutations buffered by the currently executing
//      DML statement (`BufferPut` / `BufferDelete`).
//   2. `txn_write_set_` holds mutations from statements that already succeeded
//      within this transaction (`CommitStatement()`).
//   3. All reads (`Get()`, `ScanPrefix()`, and `ScanRange()`) inspect ONLY:
//        `(RocksDB cf_data @ read_ts_) MERGE txn_write_set_`
//      They NEVER observe in-flight `stmt_write_set_` entries. Consequently, a
//      statement like `UPDATE t SET k = k + 1` scans a stable statement-start
//      snapshot, eliminating the Halloween Problem, while `RollbackStatement()`
//      discards failed partial statement writes without harming earlier
//      statements in the same transaction.
//
// MVCC Visibility Rules:
//   - A committed version in RocksDB `cf_data` is visible iff its commit
//     timestamp satisfies `commit_ts <= read_ts_`.
//   - For any logical key present in `txn_write_set_`, the transaction's own
//     prior buffered write (Put or Delete tombstone) shadows RocksDB
//     unconditionally (Read-Your-Own-Writes).
// =============================================================================

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "common/status.hpp"

namespace rocksql {

class RocksEngine;
class TxnIterator;
class TxnManager;

namespace detail {
struct ActiveTxnRegistry;
}  // namespace detail

// Supported SQL transaction isolation levels.
//   - REPEATABLE_READ: Snapshot Isolation; `read_ts_` is pinned at Begin() and
//     held for the lifetime of the transaction.
//   - READ_COMMITTED: Statement-level snapshots; `read_ts_` may be refreshed
//     at statement boundaries via `TxnManager::BeginStatement()`.
enum class IsolationLevel {
  REPEATABLE_READ,
  READ_COMMITTED,
};

// Distinguishes pure inserts (which enforce uniqueness against concurrent
// writers) from updates/deletes (which enforce First-Committer-Wins snapshot
// serialization).
enum class WriteIntent {
  INSERT,
  UPDATE_OR_DELETE,
};

// Buffered mutation entry in `stmt_write_set_` or `txn_write_set_`, keyed by
// logical key (without the trailing 8-byte MVCC `~commit_ts` suffix).
struct WriteEntry {
  bool is_delete = false;
  WriteIntent intent = WriteIntent::UPDATE_OR_DELETE;
  std::string value;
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
  [[nodiscard]] IsolationLevel isolation_level() const noexcept {
    return isolation_level_;
  }
  [[nodiscard]] State state() const noexcept { return state_; }

  // --- Statement-Level Write Buffering -------------------------------------

  // Buffers an encoded row or index mutation in `stmt_write_set_`.
  // Invisible to `Get()`, `ScanPrefix()`, and `ScanRange()` until
  // `CommitStatement()`.
  void BufferPut(std::string logical_key, std::string encoded_value,
                 WriteIntent intent);

  // Buffers a tombstone deletion marker in `stmt_write_set_`.
  // Invisible to `Get()`, `ScanPrefix()`, and `ScanRange()` until
  // `CommitStatement()`.
  void BufferDelete(std::string logical_key);

  // Promotes all writes in `stmt_write_set_` into `txn_write_set_` and clears
  // `stmt_write_set_`. Preserves write-intent conflict semantics across
  // sequential statements (e.g., DELETE followed by INSERT on the same key).
  void CommitStatement();

  // Discards all buffered mutations from the current statement without
  // modifying `txn_write_set_`.
  void RollbackStatement();

  // Returns true iff `logical_key` has already been buffered in the active
  // `stmt_write_set_` (used by PhysicalInsert to detect duplicate PKs within
  // a single multi-row INSERT statement).
  [[nodiscard]] bool HasPendingStatementWrite(
      std::string_view logical_key) const;

  [[nodiscard]] const std::map<std::string, WriteEntry>& stmt_write_set()
      const noexcept {
    return stmt_write_set_;
  }

  [[nodiscard]] const std::map<std::string, WriteEntry>& txn_write_set()
      const noexcept {
    return txn_write_set_;
  }

  // --- Snapshot Reads ------------------------------------------------------

  // Point-reads `logical_key` from `(RocksDB @ read_ts_) MERGE txn_write_set_`.
  // Tombstones (either in `txn_write_set_` or as the newest visible RocksDB
  // version) are suppressed and return `std::nullopt`.
  [[nodiscard]] Result<std::optional<std::string>> Get(
      std::string_view logical_key) const;

  // Opens a two-way merge iterator over `(RocksDB @ read_ts_) MERGE
  // txn_write_set_` for all logical keys in the half-open range
  // `[start_key, end_key)`. An empty `end_key` denotes an unbounded upper end.
  // Callers must ensure `this` outlives the returned iterator and must not call
  // `CommitStatement()` while the iterator is active.
  [[nodiscard]] std::unique_ptr<TxnIterator> ScanRange(
      std::string_view start_key, std::string_view end_key) const;

  // Opens a two-way merge iterator over `(RocksDB @ read_ts_) MERGE
  // txn_write_set_` for all logical keys beginning with `prefix`, delegating
  // to `ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix))`.
  [[nodiscard]] std::unique_ptr<TxnIterator> ScanPrefix(
      std::string_view prefix) const;

 private:
  friend class TxnManager;

  Transaction(uint64_t txn_id, uint64_t read_ts, IsolationLevel isolation_level,
              RocksEngine* engine,
              std::shared_ptr<detail::ActiveTxnRegistry> registry);

  uint64_t txn_id_ = 0;
  uint64_t read_ts_ = 0;
  IsolationLevel isolation_level_ = IsolationLevel::REPEATABLE_READ;
  RocksEngine* engine_ = nullptr;
  std::shared_ptr<detail::ActiveTxnRegistry> registry_;
  State state_ = State::ACTIVE;

  std::map<std::string, WriteEntry> txn_write_set_;
  std::map<std::string, WriteEntry> stmt_write_set_;

  // Tracks the snapshot `read_ts_` active when each key in `txn_write_set_`
  // was buffered (relevant for READ_COMMITTED where `read_ts_` advances across
  // statements, per Spec Section 8.3).
  std::map<std::string, uint64_t> write_conflict_ts_;

  // Earliest snapshot `read_ts_` at which any key in `txn_write_set_` was
  // buffered (`max()` while no writes have been promoted). Used by
  // `TxnManager::BeginStatement()` under `READ_COMMITTED` so advancing
  // `read_ts_` never pushes `OldestActiveReadTs()` past concurrent tombstones
  // required for First-Committer-Wins conflict detection.
  uint64_t min_write_conflict_ts_ = std::numeric_limits<uint64_t>::max();
};

}  // namespace rocksql
