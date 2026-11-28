#pragma once

// =============================================================================
// txn/txn_write_buffer.hpp — Two-Tier Write Buffer & Undo-Log Savepoint Stack
// =============================================================================
//
// Encapsulates RockSQL's per-transaction in-memory write state:
//   1. `stmt_write_set_`: mutations staged by the currently executing DML
//      statement (`BufferPut` / `BufferDelete`). Reads never inspect this map so
//      DML scans observe a stable pre-statement snapshot (Halloween Problem
//      immunity) and failed statements discard partial writes cleanly via
//      `RollbackStatement()`.
//   2. `committed_`: mutations promoted by succeeded statements within the
//      transaction (`CommitStatement()`). Visible to subsequent reads inside
//      the same transaction (Read-Your-Own-Writes) and flushed atomically at
//      transaction commit.
//   3. `savepoints_` + `undo_log_`: an append-only undo stack enabling nested
//      and shadowed PostgreSQL savepoints (`SAVEPOINT`, `ROLLBACK TO SAVEPOINT`,
//      `RELEASE SAVEPOINT`) with:
//        - Zero overhead when no savepoints are active (`undo_log_` stays empty).
//        - Exact restoration of MVCC `WriteIntent` transition invariants.
//        - Exact restoration of `READ COMMITTED` per-key conflict timestamps
//          and the transaction's GC watermark (`min_write_conflict_ts_`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"

namespace rocksql {

// Supported SQL transaction isolation levels.
//   - REPEATABLE_READ: Snapshot Isolation; `read_ts_` is pinned at Begin() and
//     held for the lifetime of the transaction.
//   - READ_COMMITTED: Statement-level snapshots; `read_ts_` may be refreshed
//     at statement boundaries via `TxnManager::BeginStatement()`.
//   - SERIALIZABLE: Serializable Snapshot Isolation (SSI); pins `read_ts_`
//     at Begin() and tracks byte-range SIRead predicate locks and
//     rw-antidependencies via `SsiManager` to prevent all serialization
//     anomalies (SQLSTATE 40001).
enum class IsolationLevel {
  REPEATABLE_READ,
  READ_COMMITTED,
  SERIALIZABLE,
};

// Supported SQL transaction access modes (SQL: READ WRITE / READ ONLY).
// Enforced across DML and write-bearing DDL operations at the Session/Transaction
// boundary (SQLSTATE 25006 on writes inside a READ_ONLY transaction).
enum class AccessMode {
  READ_WRITE,
  READ_ONLY,
};

// Bundle of transaction characteristics parsed from `BEGIN` /
// `START TRANSACTION` / `SET TRANSACTION` statements.
struct TxnCharacteristics {
  IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ;
  AccessMode access_mode = AccessMode::READ_WRITE;
  bool deferrable = false;

  bool operator==(const TxnCharacteristics&) const = default;
};

// Distinguishes pure inserts (which enforce uniqueness against concurrent
// writers, raising 23505) from updates/deletes (which enforce First-Committer-Wins
// snapshot serialization, raising 40001).
enum class WriteIntent {
  INSERT,
  UPDATE_OR_DELETE,
};

// Buffered mutation entry in `stmt_write_set_` or `committed_`, keyed by
// logical key (without the trailing 8-byte MVCC `~commit_ts` suffix).
struct WriteEntry {
  bool is_delete = false;
  WriteIntent intent = WriteIntent::UPDATE_OR_DELETE;
  std::string value;
};

// Per-transaction write buffer managing statement staging, committed-statement
// mutations, MVCC write-intent merging, READ COMMITTED conflict timestamps, and
// undo-log-backed savepoints.
class TxnWriteBuffer {
 public:
  using WriteMap = std::map<std::string, WriteEntry, std::less<>>;
  using ConflictTsMap = std::map<std::string, uint64_t, std::less<>>;

  // Forward-only read cursor over `committed_` restricted to `[start_key, end_key)`
  // (where an empty `end_key` denotes an unbounded upper limit). Hides the
  // underlying ordered container so `TxnIterator` stays decoupled from storage
  // layout choices inside `TxnWriteBuffer`.
  class Iterator {
   public:
    Iterator() = default;

    [[nodiscard]] bool Valid() const noexcept;
    void Next();

    // Returns the current logical key. Precondition: `Valid()` is true.
    [[nodiscard]] std::string_view Key() const;

    // Returns the current buffered entry (may be a tombstone with
    // `is_delete == true`). Precondition: `Valid()` is true.
    [[nodiscard]] const WriteEntry& Entry() const;

   private:
    friend class TxnWriteBuffer;

    Iterator(WriteMap::const_iterator cur, WriteMap::const_iterator end,
             std::string end_key);

    WriteMap::const_iterator cur_{};
    WriteMap::const_iterator end_{};
    std::string end_key_;
  };

  TxnWriteBuffer() = default;
  ~TxnWriteBuffer() = default;

  TxnWriteBuffer(const TxnWriteBuffer&) = delete;
  TxnWriteBuffer& operator=(const TxnWriteBuffer&) = delete;
  TxnWriteBuffer(TxnWriteBuffer&&) = default;
  TxnWriteBuffer& operator=(TxnWriteBuffer&&) = default;

  // --- Statement-Level Staging ---------------------------------------------

  // Buffers an encoded row or index mutation in `stmt_write_set_`.
  // Invisible to `FindCommitted()` and `NewCommittedIterator()` until
  // `CommitStatement()`.
  void BufferPut(std::string logical_key, std::string encoded_value,
                 WriteIntent intent);

  // Buffers a deletion tombstone in `stmt_write_set_`.
  // Invisible to committed reads until `CommitStatement()`.
  void BufferDelete(std::string logical_key);

  // Returns true iff `logical_key` has already been buffered in the active
  // `stmt_write_set_` (used to catch duplicate PKs within a single INSERT).
  [[nodiscard]] bool HasPendingStatementWrite(
      std::string_view logical_key) const;

  // Returns true iff any mutation is staged in `stmt_write_set_`.
  [[nodiscard]] bool HasUncommittedStatementWrites() const noexcept {
    return !stmt_write_set_.empty();
  }

  // Records a per-key conflict-timestamp floor (`std::max`) observed after
  // `READ COMMITTED` EPQ re-reads of a concurrently committed row so
  // `CommitStatement()` promotes `std::max(stmt_read_ts, conflict_ts)` into
  // `write_conflict_ts_` and subsequent `Commit()` validation succeeds cleanly.
  void RecordReadCommittedConflictTs(std::string_view logical_key,
                                     uint64_t conflict_ts);

  // Promotes all staged writes in `stmt_write_set_` into `committed_`, merges
  // MVCC `WriteIntent` state, updates `READ_COMMITTED` conflict timestamps and
  // the GC watermark (`min_write_conflict_ts_`), and clears `stmt_write_set_`.
  // When `savepoints_` is empty, takes the zero-overhead fast path without
  // writing to `undo_log_`.
  void CommitStatement(uint64_t stmt_read_ts, IsolationLevel iso);

  // Discards all staged writes from the current statement without modifying
  // `committed_`, savepoints, or undo state.
  void RollbackStatement();

  // --- Savepoint Stack & Undo Log ------------------------------------------

  // Pushes a named savepoint onto the stack at the current undo-log position.
  // Duplicate names are permitted and shadow earlier savepoints of the same
  // name per PostgreSQL semantics.
  void Savepoint(std::string name);

  // Rolls back committed-statement mutations to the topmost savepoint matching
  // `name`, discarding any inner savepoints created after it while keeping the
  // target savepoint itself active for future rollbacks. Also clears any
  // staged `stmt_write_set_` writes. Returns SQLSTATE 3B001 if not found.
  [[nodiscard]] Status RollbackToSavepoint(std::string_view name);

  // Destroys the topmost savepoint matching `name` and all savepoints created
  // after it WITHOUT rolling back any mutations. Reclaims `undo_log_` memory
  // immediately once no savepoints remain active. Returns SQLSTATE 3B001 if not
  // found.
  [[nodiscard]] Status ReleaseSavepoint(std::string_view name);

  [[nodiscard]] size_t SavepointDepth() const noexcept {
    return savepoints_.size();
  }

  // Returns the stack index (0-based from outermost) of the topmost savepoint
  // matching `name`, or `std::nullopt` if none exists.
  [[nodiscard]] std::optional<size_t> FindSavepointIndex(
      std::string_view name) const;

  // --- Committed-State Inspection & Iteration ------------------------------

  // Looks up `logical_key` in `committed_` (returns nullptr if absent; returns
  // the tombstone `WriteEntry` when `is_delete == true`).
  [[nodiscard]] const WriteEntry* FindCommitted(
      std::string_view logical_key) const;

  // Returns a sorted iterator over `committed_` keys in `[start_key, end_key)`.
  // An empty `end_key` denotes an unbounded upper limit. Entries include
  // tombstones so two-way MVCC merges can suppress older RocksDB versions.
  [[nodiscard]] Iterator NewCommittedIterator(std::string_view start_key,
                                              std::string_view end_key) const;

  // True iff no committed-statement writes are buffered (read-only fast path).
  [[nodiscard]] bool Empty() const noexcept { return committed_.empty(); }

  [[nodiscard]] size_t CommittedCount() const noexcept {
    return committed_.size();
  }

  // O(1) estimated RocksDB key+value payload bytes for all entries currently
  // buffered in `committed_` (`sum of logical_key.size() + value.size() +
  // sizeof(uint64_t)`), used by Group Commit batch-byte sizing.
  [[nodiscard]] size_t EstimatedWriteBytes() const noexcept {
    return committed_bytes_;
  }

  // Earliest `stmt_read_ts` at which any active key in `committed_` was first
  // modified (`UINT64_MAX` when empty or rolled back before first write).
  [[nodiscard]] uint64_t MinWriteConflictTs() const noexcept {
    return min_write_conflict_ts_;
  }

  // Returns the earliest conflict-check `read_ts` recorded for `logical_key`
  // under `READ_COMMITTED`, or `std::nullopt` if none is recorded.
  [[nodiscard]] std::optional<uint64_t> LookupWriteConflictTs(
      std::string_view logical_key) const;

  // Visits every entry in `committed_` in ascending logical-key order until
  // `fn` returns `false` or all entries are visited.
  void ForEachCommittedWrite(
      const std::function<bool(std::string_view, const WriteEntry&)>& fn) const;

  // Returns the number of undo records currently retained in `undo_log_`
  // (primarily for verifying zero-overhead fast path and memory reclamation).
  [[nodiscard]] size_t UndoLogSize() const noexcept { return undo_log_.size(); }

  // Resets all staged writes, committed writes, conflict timestamps, savepoints,
  // and undo records back to an empty initial state.
  void Clear();

 private:
  struct UndoRecord {
    std::string key;
    std::optional<WriteEntry> prev_entry;
    std::optional<uint64_t> prev_conflict_ts;
    uint64_t prev_min_write_conflict_ts =
        std::numeric_limits<uint64_t>::max();
  };

  struct SavepointEntry {
    std::string name;
    size_t undo_pos = 0;
    uint64_t saved_min_write_conflict_ts =
        std::numeric_limits<uint64_t>::max();
  };

  WriteMap stmt_write_set_;
  ConflictTsMap stmt_conflict_ts_overrides_;
  WriteMap committed_;
  size_t committed_bytes_ = 0;
  ConflictTsMap write_conflict_ts_;
  uint64_t min_write_conflict_ts_ = std::numeric_limits<uint64_t>::max();

  std::vector<UndoRecord> undo_log_;
  std::vector<SavepointEntry> savepoints_;
};

}  // namespace rocksql
