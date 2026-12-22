#pragma once

// =============================================================================
// txn/txn_write_buffer.hpp — Two-Tier Spillable Write Buffer & Savepoint Stack
// =============================================================================
//
// Encapsulates RockSQL's per-transaction write state with bounded resident
// memory via phase-restricted spill-to-disk:
//   1. `stmt_mem_` + `stmt_spill_`: mutations staged by the currently executing
//      DML statement (`BufferPut` / `BufferDelete`), plus `READ COMMITTED`
//      EPQ conflict-timestamp overrides (`stmt_conflict_ts_overrides_` +
//      `stmt_override_spill_`). Reads never inspect statement tiers so DML
//      scans observe a stable pre-statement snapshot (Halloween immunity) and
//      failed statements discard partial writes cleanly via
//      `RollbackStatement()`.
//   2. `committed_mem_` + `committed_spill_`: mutations promoted by succeeded
//      statements within the transaction (`CommitStatement()`), embedding
//      per-key `READ COMMITTED` conflict timestamps directly inside each entry.
//      Visible to subsequent reads inside the same transaction (Read-Your-Own-
//      Writes) and flushed atomically at transaction commit.
//   3. `savepoints_` + `undo_mem_` + `undo_spill_`: an append-only LIFO undo
//      stack enabling nested and shadowed PostgreSQL savepoints (`SAVEPOINT`,
//      `ROLLBACK TO SAVEPOINT`, `RELEASE SAVEPOINT`) with zero overhead when
//      no savepoints are active and exact restoration of `WriteIntent`,
//      `READ COMMITTED` conflict timestamps, `EstimatedWriteBytes()`, and the
//      GC watermark (`min_write_conflict_ts_`).
//
// Phase-Restricted Spilling Invariant (Iterator Safety):
//   During statement execution (`BufferPut` / `BufferDelete` /
//   `RecordReadCommittedConflictTs`), live `TxnIterator` cursors may be
//   actively reading `committed_mem_` and `committed_spill_`. Therefore,
//   statement calls ONLY spill statement tiers (`stmt_mem_` /
//   `stmt_conflict_ts_overrides_`) and NEVER flush `committed_mem_` or compact
//   `committed_spill_`. Committed/undo spilling occurs strictly at statement
//   boundaries (`CommitStatement` / `RollbackToSavepoint`), where
//   `active_iterators_ == 0` is enforced.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/sql_enums.hpp"
#include "common/base/status.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {

// Classification of a logical key inside the active uncommitted statement
// buffer (`stmt_mem_` / `stmt_spill_`), allowing cross-partition DML and
// `ON CONFLICT` inserts to distinguish a freshly vacated `DELETE` tombstone
// from a live intra-statement `PUT`.
enum class PendingWriteKind : uint8_t {
  NONE = 0,
  PUT = 1,
  DELETE = 2,
};

// Distinguishes pure inserts (which enforce uniqueness against concurrent
// writers, raising 23505), updates/deletes (which enforce First-Committer-Wins
// snapshot serialization, raising 40001), and `TIERED` `COLD` partition
// 2-byte cold-tombstone puts (`{0x00, 0x00}` into `S_patch`):
//   - `COLD_DELETE`: masks a pre-existing live row (from cold `.pax` or
//     committed `S_patch`); decrements `net_row_delta` by 1 at commit.
//   - `COLD_DELETE_NEW`: masks a key newly inserted earlier in this same
//     transaction; persists `{0x00, 0x00}` so any older committed cold
//     tombstone underneath cannot resurrect a cold `.pax` row, while keeping
//     `net_row_delta == 0` at commit.
enum class WriteIntent : uint8_t {
  INSERT = 0,
  UPDATE_OR_DELETE = 1,
  COLD_DELETE = 2,
  COLD_DELETE_NEW = 3,
};

[[nodiscard]] constexpr bool IsColdDeleteIntent(WriteIntent intent) noexcept {
  return intent == WriteIntent::COLD_DELETE ||
         intent == WriteIntent::COLD_DELETE_NEW;
}

// Buffered mutation entry exposed by `TxnWriteBuffer` lookups and iterators,
// keyed by logical key (without the trailing 8-byte MVCC `~commit_ts` suffix).
struct WriteEntry {
  bool is_delete = false;
  WriteIntent intent = WriteIntent::UPDATE_OR_DELETE;
  std::string value;
};

// Point-in-time memory & spill observability snapshot for a `TxnWriteBuffer`.
struct TxnBufferStats {
  size_t resident_mem_bytes = 0;
  size_t spilled_disk_bytes = 0;
  size_t spill_count = 0;
  size_t committed_count = 0;
  size_t estimated_write_bytes = 0;
  bool has_spilled = false;
};

namespace txn_write_buffer_detail {
struct TxnWriteBufferCodec;
}  // namespace txn_write_buffer_detail

// Per-transaction write buffer managing statement staging, committed-statement
// mutations, MVCC write-intent merging, embedded READ COMMITTED conflict
// timestamps, spill-to-disk tiers, and undo-log-backed savepoints.
class TxnWriteBuffer {
 public:
  // Conservative per-node heap overhead estimate (`std::map` RB-tree node +
  // allocator metadata) so many small keys still trigger spilling before RSS
  // grows unboundedly.
  static constexpr size_t kMapNodeOverheadBytes = 64;

 private:
  friend struct txn_write_buffer_detail::TxnWriteBufferCodec;

  enum class CommittedEntryKind : uint8_t {
    PUT = 0,     // Live row/index mutation (`is_delete = false`)
    DELETE = 1,  // MVCC deletion tombstone (`is_delete = true`)
    ERASED = 2,  // Shadows an older spilled run after `ROLLBACK TO SAVEPOINT`
                 // unwound a key with no pre-savepoint entry; hidden from all
                 // reads, iterators, and `Commit()`.
  };

  struct InternalCommittedEntry {
    CommittedEntryKind kind = CommittedEntryKind::PUT;
    std::optional<uint64_t> conflict_ts;  // Populated under READ_COMMITTED
    WriteEntry write_entry;
  };

  using StmtMap = std::map<std::string, WriteEntry, std::less<>>;
  using CommittedMap =
      std::map<std::string, InternalCommittedEntry, std::less<>>;
  using ConflictTsMap = std::map<std::string, uint64_t, std::less<>>;

 public:
  // Forward-only read cursor over committed entries restricted to
  // `[start_key, end_key)` (empty `end_key` denotes an unbounded upper limit).
  // Uses a zero-allocation `CommittedMap::const_iterator` fast path when
  // `committed_spill_` has no runs, and a positional-`pread()` K-Way merge
  // across `committed_mem_` + `committed_spill_` runs when spilled.
  class Iterator {
   public:
    Iterator() noexcept;
    ~Iterator() noexcept;

    Iterator(const Iterator&) = delete;
    Iterator& operator=(const Iterator&) = delete;
    Iterator(Iterator&& other) noexcept;
    Iterator& operator=(Iterator&& other) noexcept;

    [[nodiscard]] bool Valid() const noexcept;
    void Next();

    // Forward-only monotonic seek to the first non-erased entry with
    // `Key() >= target_key` inside `[start_key, end_key)`.
    // Precondition: iterator was constructed with `ScanDirection::FORWARD`.
    void Seek(std::string_view target_key);

    // Returns the current logical key. Precondition: `Valid()` is true.
    [[nodiscard]] std::string_view Key() const;

    // Returns the current buffered entry (may be a tombstone with
    // `is_delete == true`). Precondition: `Valid()` is true.
    [[nodiscard]] const WriteEntry& Entry() const;

    // Returns any spill read/decode error latched during construction or
    // `Next()`.
    [[nodiscard]] const Status& status() const noexcept { return status_; }

   private:
    friend class TxnWriteBuffer;

    struct MergeState;

    explicit Iterator(const TxnWriteBuffer* owner) noexcept;
    Iterator(const TxnWriteBuffer* owner, CommittedMap::const_iterator cur,
             CommittedMap::const_iterator end, std::string end_key);
    Iterator(const TxnWriteBuffer* owner,
             CommittedMap::const_reverse_iterator rcur,
             CommittedMap::const_reverse_iterator rend);
    Iterator(const TxnWriteBuffer* owner, std::string_view start_key,
             std::string_view end_key, ScanDirection dir);

    void AdvanceMemoryPastErased();
    void AdvanceMemoryBackwardPastErased();
    void AdvanceMerge();
    [[nodiscard]] std::optional<uint64_t> ConflictTs() const noexcept;

    const TxnWriteBuffer* owner_ = nullptr;
    ScanDirection dir_ = ScanDirection::FORWARD;
    CommittedMap::const_iterator cur_;
    CommittedMap::const_iterator end_;
    CommittedMap::const_reverse_iterator rcur_;
    CommittedMap::const_reverse_iterator rend_;
    std::string end_key_;
    std::unique_ptr<MergeState> merge_;
    bool valid_ = false;
    Status status_;
  };

  using CommittedIterator = Iterator;

  // O(1)-RAM streaming forward iterator over effective local mutations
  // (`stmt_mem_` > `stmt_spill_` > `committed_`) in ascending logical-key order
  // across `[start_key, end_key)`. Includes deletion tombstones so callers
  // (`Transaction::ForEachPrefixIncludingLatest`) suppress underlying RocksDB
  // versions without materializing an unbounded `std::map`.
  class IncludingStatementIterator {
   public:
    IncludingStatementIterator() noexcept;
    ~IncludingStatementIterator() noexcept;

    IncludingStatementIterator(const IncludingStatementIterator&) = delete;
    IncludingStatementIterator& operator=(const IncludingStatementIterator&) =
        delete;
    IncludingStatementIterator(IncludingStatementIterator&& other) noexcept;
    IncludingStatementIterator& operator=(
        IncludingStatementIterator&& other) noexcept;

    [[nodiscard]] bool Valid() const noexcept;
    void Next();
    [[nodiscard]] std::string_view Key() const noexcept;
    [[nodiscard]] const WriteEntry& Entry() const noexcept;
    [[nodiscard]] const Status& status() const noexcept { return status_; }

   private:
    friend class TxnWriteBuffer;

    IncludingStatementIterator(const TxnWriteBuffer* owner,
                               std::string_view start_key,
                               std::string_view end_key);

    void Advance();

    Iterator committed_it_;
    std::map<std::string, WriteEntry, std::less<>>::const_iterator stmt_cur_;
    std::map<std::string, WriteEntry, std::less<>>::const_iterator stmt_end_;
    std::unique_ptr<SpillMergeCursor> stmt_spill_cur_;
    std::string end_key_;

    std::string cur_key_;
    WriteEntry cur_entry_;
    bool valid_ = false;
    Status status_;
  };

  explicit TxnWriteBuffer(uint64_t txn_id = 0, TxnBufferConfig config = {},
                          RootMemoryPool* root_pool = nullptr,
                          SpillEngine* spill_engine = nullptr);
  ~TxnWriteBuffer() noexcept;

  TxnWriteBuffer(const TxnWriteBuffer&) = delete;
  TxnWriteBuffer& operator=(const TxnWriteBuffer&) = delete;
  TxnWriteBuffer(TxnWriteBuffer&& other) noexcept;
  TxnWriteBuffer& operator=(TxnWriteBuffer&& other) noexcept;

  // --- Statement-Level Staging ---------------------------------------------

  // Buffers an encoded row or index mutation in the statement tier, enforcing
  // `max_write_bytes` (53400) and phase-restricted statement spilling.
  // Invisible to `FindCommitted()` and `NewCommittedIterator()` until
  // `CommitStatement()`.
  [[nodiscard]] Status BufferPut(std::string logical_key,
                                 std::string encoded_value, WriteIntent intent);

  // Buffers a deletion tombstone in the statement tier, enforcing
  // `max_write_bytes` (53400) and phase-restricted statement spilling.
  // Invisible to committed reads until `CommitStatement()`.
  [[nodiscard]] Status BufferDelete(std::string logical_key);

  // --- Transactional Catalog Metadata (`0x03` Prefix) ----------------------

  // Immediately promotes a `KeyCodec::kMetaPrefix (0x03)` metadata Put or
  // Delete into `committed_` (recording an undo entry whenever savepoints are
  // active) without mutating `min_write_conflict_ts_` or disturbing any
  // in-flight DML statement writes. Precondition: `logical_key[0] == 0x03` and
  // `active_iterators_ == 0`.
  [[nodiscard]] Status ApplyMetaPut(const std::string& logical_key,
                                    std::string encoded_value);
  [[nodiscard]] Status ApplyMetaDelete(const std::string& logical_key);

  // True iff any `0x03` metadata key is currently staged in `committed_` or
  // `stmt_`.
  [[nodiscard]] bool HasMetaWrites() const noexcept {
    return committed_meta_write_count_ > 0 || stmt_has_meta_writes_;
  }

  // True iff `committed_` contains at least one non-`0x03` data or index
  // mutation (`0x01`/`0x02`), returning `false` for pure DDL transactions
  // whose only committed writes are `0x03` catalog metadata keys.
  [[nodiscard]] bool HasCommittedDataWrites() const noexcept {
    return live_committed_count_ > committed_meta_write_count_;
  }

  // Monotonically incremented whenever any `0x03` metadata key is written,
  // rolled back, or unwound via savepoint (used by `CatalogStore` to validate
  // its per-txn RYOW snapshot cache in O(1)).
  [[nodiscard]] uint64_t MetaMutationEpoch() const noexcept {
    return meta_mutation_epoch_;
  }

  // Streams all effective `0x03` metadata mutations (`stmt_` overlaid on
  // `committed_`, including deletion tombstones) in ascending logical-key order
  // over `[0x03, 0x04)`. Used by `CatalogStore` so multi-action DDL observes
  // its own uncommitted catalog mutations even prior to `CommitStatement()`.
  [[nodiscard]] Status ForEachMetaWriteIncludingStatement(
      const std::function<bool(std::string_view, const WriteEntry&)>& fn) const;

  // Returns true iff `logical_key` has already been buffered in the active
  // statement tier (`stmt_mem_` or `stmt_spill_`).
  [[nodiscard]] Result<bool> HasPendingStatementWrite(
      std::string_view logical_key) const;

  // Returns the exact pending mutation kind (`NONE`, `PUT`, or `DELETE`) for
  // `logical_key` in the active statement tier (`stmt_mem_` overlaid on
  // `stmt_spill_`).
  [[nodiscard]] Result<PendingWriteKind> GetPendingStatementWriteState(
      std::string_view logical_key) const;

  // Returns true iff any mutation is staged in `stmt_mem_` or `stmt_spill_`.
  [[nodiscard]] bool HasUncommittedStatementWrites() const noexcept {
    return !stmt_mem_.empty() || stmt_spill_.HasRuns();
  }

  // Records a per-key conflict-timestamp floor (`std::max`) observed after
  // `READ COMMITTED` EPQ re-reads of a concurrently committed row so
  // `CommitStatement()` promotes `std::max(stmt_read_ts, conflict_ts)` into
  // the committed entry's `conflict_ts`.
  [[nodiscard]] Status RecordReadCommittedConflictTs(
      std::string_view logical_key, uint64_t conflict_ts);

  // Atomically promotes all staged writes from `stmt_mem_` / `stmt_spill_`
  // into `committed_`, merges MVCC `WriteIntent` state, updates embedded
  // `READ_COMMITTED` conflict timestamps and `min_write_conflict_ts_`, spills
  // `{committed_mem_, undo_mem_}` if over `spill_bytes`, and clears the
  // statement tier. When savepoints are active, any spill I/O error or undo
  // cap (`2 * max_write_bytes`) unwinds committed state atomically back to its
  // exact pre-statement state.
  [[nodiscard]] Status CommitStatement(uint64_t stmt_read_ts,
                                       IsolationLevel iso);

  // Discards all staged writes and EPQ overrides from the current statement
  // (including unlinking any statement spill files) without modifying
  // committed state, savepoints, or undo state.
  void RollbackStatement() noexcept;

  // --- Savepoint Stack & Undo Log ------------------------------------------

  // Pushes a named savepoint onto the stack at the current undo-log position.
  // Duplicate names are permitted and shadow earlier savepoints of the same
  // name per PostgreSQL semantics.
  void Savepoint(std::string name);

  // Rolls back committed-statement mutations to the topmost savepoint matching
  // `name`, discarding inner savepoints while keeping the target savepoint
  // active. Also discards any staged statement writes. Returns SQLSTATE 3B001
  // if not found.
  [[nodiscard]] Status RollbackToSavepoint(std::string_view name);

  // Destroys the topmost savepoint matching `name` and all savepoints created
  // after it WITHOUT rolling back any mutations. Reclaims `undo_mem_` and
  // unlinks `undo_spill_` immediately once no savepoints remain active. Returns
  // SQLSTATE 3B001 if not found.
  [[nodiscard]] Status ReleaseSavepoint(std::string_view name);

  [[nodiscard]] size_t SavepointDepth() const noexcept {
    return savepoints_.size();
  }

  // Returns the stack index (0-based from outermost) of the topmost savepoint
  // matching `name`, or `std::nullopt` if none exists.
  [[nodiscard]] std::optional<size_t> FindSavepointIndex(
      std::string_view name) const;

  // --- Committed-State Inspection & Iteration ------------------------------

  // Looks up `logical_key` in `committed_` (`committed_mem_` +
  // `committed_spill_`), returning `std::nullopt` if absent or `ERASED`, or
  // the `WriteEntry` (including `is_delete == true` tombstones).
  [[nodiscard]] Result<std::optional<WriteEntry>> FindCommitted(
      std::string_view logical_key) const;

  // Looks up `logical_key` across BOTH the active statement tier (`stmt_mem_` +
  // `stmt_spill_`) and the committed tier (`committed_`), with statement writes
  // taking precedence. Used strictly by end-of-statement foreign-key checks so
  // normal `FindCommitted` / `NewCommittedIterator` remain Halloween-safe.
  [[nodiscard]] Result<std::optional<WriteEntry>> FindIncludingStatement(
      std::string_view logical_key) const;

  // Returns an O(1)-RAM streaming forward iterator over all effective local
  // mutations (`stmt_` overlaid on top of `committed_`, preserving deletion
  // tombstones so callers can suppress older RocksDB versions) in ascending key
  // order over `[start_key, end_key)`.
  [[nodiscard]] IncludingStatementIterator NewIncludingStatementIterator(
      std::string_view start_key, std::string_view end_key) const;

  // Returns true iff `logical_key` has a live (`PUT` or `DELETE`, non-`ERASED`)
  // committed entry without copying its value payload.
  [[nodiscard]] Result<bool> HasCommitted(std::string_view logical_key) const;

  // Returns true iff `committed_` contains at least one live (`PUT` or
  // `DELETE`, non-`ERASED`) entry whose logical key begins with `prefix`.
  // Runs in O(1) when the buffer is empty, O(log M) in memory, and checks at
  // most one merged entry when spilled.
  [[nodiscard]] Result<bool> HasWritesInPrefix(std::string_view prefix) const;

  // Streams all committed-statement (`committed_mem_` + `committed_spill_`,
  // strictly excluding `stmt_write_set_` for Halloween safety) live entries
  // whose logical key begins with `prefix` in ascending key order.
  [[nodiscard]] Status ForEachCommittedInPrefix(
      std::string_view prefix,
      const std::function<Status(std::string_view key,
                                 const WriteEntry& entry)>& cb) const;

  // Returns a sorted iterator over live committed keys in `[start_key,
  // end_key)` (empty `end_key` = unbounded) in either `FORWARD` or `BACKWARD`
  // order. Includes tombstones so two-way MVCC merges suppress older RocksDB
  // versions; excludes `ERASED` markers.
  [[nodiscard]] Iterator NewCommittedIterator(
      std::string_view start_key, std::string_view end_key,
      ScanDirection dir = ScanDirection::FORWARD) const;

  // True iff no live committed-statement writes are buffered (read-only fast
  // path).
  [[nodiscard]] bool Empty() const noexcept {
    return live_committed_count_ == 0;
  }

  [[nodiscard]] size_t CommittedCount() const noexcept {
    return live_committed_count_;
  }

  // O(1) estimated RocksDB key+value payload bytes for all live entries
  // currently in `committed_` (`sum of logical_key.size() + value.size() +
  // sizeof(uint64_t)`), used for `max_write_bytes` and Group Commit sizing.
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
  [[nodiscard]] Result<std::optional<uint64_t>> LookupWriteConflictTs(
      std::string_view logical_key) const;

  // Visits every live committed entry in ascending logical-key order, passing
  // `(logical_key, write_entry, conflict_ts)` until `fn` returns `false` or all
  // entries are visited.
  [[nodiscard]] Status ForEachCommittedWrite(
      const std::function<bool(std::string_view, const WriteEntry&,
                               std::optional<uint64_t>)>& fn) const;

  // Convenience 2-arg overload omitting `conflict_ts`.
  [[nodiscard]] Status ForEachCommittedWrite(
      const std::function<bool(std::string_view, const WriteEntry&)>& fn) const;

  // Returns total undo records currently retained across `undo_mem_` and
  // `undo_spill_`.
  [[nodiscard]] size_t UndoLogSize() const noexcept {
    return undo_mem_.size() + undo_spill_.TotalRecordCount();
  }

  [[nodiscard]] bool HasSpilledData() const noexcept {
    return stmt_spill_.HasRuns() || stmt_override_spill_.HasRuns() ||
           committed_spill_.HasRuns() || !undo_spill_.Empty();
  }

  [[nodiscard]] TxnBufferStats GetStats() const noexcept;

  [[nodiscard]] const TxnBufferConfig& config() const noexcept {
    return config_;
  }

  [[nodiscard]] SpillEngine* spill_engine() const noexcept {
    return spill_engine_;
  }

  // Returns true iff the four spill stores have been lazily configured on
  // first spill (false for all read-only and non-spilling OLTP transactions).
  [[nodiscard]] bool spill_stores_configured() const noexcept {
    return spill_stores_configured_;
  }

  // Resets all staged writes, committed writes, conflict timestamps, savepoints,
  // undo records, and spill files back to an empty initial state.
  void Clear() noexcept;

 private:
  struct UndoRecord {
    std::string key;
    std::optional<InternalCommittedEntry> prev_entry;
    uint64_t prev_min_write_conflict_ts = std::numeric_limits<uint64_t>::max();
  };

  struct SavepointEntry {
    std::string name;
    size_t undo_pos = 0;
    uint64_t saved_min_write_conflict_ts = std::numeric_limits<uint64_t>::max();
  };

  void EnsureSpillStoresConfigured() noexcept;

  [[nodiscard]] Status CheckMaxWriteCap(size_t base_stmt_bytes,
                                        size_t new_entry_bytes) const;

  [[nodiscard]] Status MaybeSpillStatement();
  [[nodiscard]] Status MaybeSpillBoundary();
  [[nodiscard]] Status FlushStmt();
  [[nodiscard]] Status FlushStmtOverrides();
  [[nodiscard]] Status FlushCommitted();
  [[nodiscard]] Status FlushUndo();
  [[nodiscard]] Status PopUndoChunk();

  [[nodiscard]] Result<std::optional<InternalCommittedEntry>>
  FindCommittedInternal(std::string_view logical_key) const;

  [[nodiscard]] Status PromoteStatementEntry(
      const std::string& key, WriteEntry entry,
      std::optional<uint64_t> override_ts, uint64_t stmt_read_ts,
      IsolationLevel iso, uint64_t pre_stmt_min_ts);

  [[nodiscard]] Status UnwindUndoTo(size_t target_undo_pos);
  [[nodiscard]] uint64_t EffectiveSpillThresholdBytes() const noexcept;
  void SyncGlobalMemoryAccounting() noexcept;

  uint64_t txn_id_ = 0;
  TxnBufferConfig config_{};
  RootMemoryPool* root_pool_ = nullptr;
  SpillEngine* spill_engine_ = nullptr;
  size_t tracked_resident_bytes_ = 0;

  StmtMap stmt_mem_;
  size_t stmt_mem_bytes_ = 0;
  SortedSpillFile stmt_spill_;
  size_t stmt_payload_bytes_ = 0;

  ConflictTsMap stmt_conflict_ts_overrides_;
  size_t stmt_override_mem_bytes_ = 0;
  SortedSpillFile stmt_override_spill_;

  CommittedMap committed_mem_;
  size_t committed_mem_bytes_ = 0;
  SortedSpillFile committed_spill_;
  size_t live_committed_count_ = 0;
  size_t committed_bytes_ = 0;
  uint64_t min_write_conflict_ts_ = std::numeric_limits<uint64_t>::max();

  std::vector<UndoRecord> undo_mem_;
  size_t undo_mem_bytes_ = 0;
  size_t undo_total_bytes_ = 0;
  UndoSpillLog undo_spill_;
  std::vector<SavepointEntry> savepoints_;

  size_t spill_count_ = 0;
  bool spill_stores_configured_ = false;
  bool stmt_has_meta_writes_ = false;
  uint32_t committed_meta_write_count_ = 0;
  uint64_t meta_mutation_epoch_ = 0;

  // Tracks active `TxnWriteBuffer::Iterator` instances so statement-boundary
  // mutations/spills (`CommitStatement`, `RollbackToSavepoint`, `Clear`,
  // `FlushCommitted`) assert `== 0` in debug builds.
  mutable std::atomic<size_t> active_iterators_{0};
};

}  // namespace rocksql
