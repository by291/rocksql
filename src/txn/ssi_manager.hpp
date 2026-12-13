#pragma once

// =============================================================================
// txn/ssi_manager.hpp — Table-Sharded Serializable Snapshot Isolation Manager
// =============================================================================
//
// Coordinates PostgreSQL-compatible Serializable Snapshot Isolation (Cahill et
// al. / Ports & Grittner, VLDB 2012) over RockSQL's single-node MVCC +
// MemComparable LSM keyspace with table-sharded read concurrency and bounded
// memory under long-running `SERIALIZABLE` OLAP scans:
//
//   1. Table-Sharded Non-Blocking SIRead Predicate Locks & Batch `MultiGet`:
//        - `graph_mu` (`std::shared_mutex`) allows concurrent cross-table
//          `OnReadPoint`, `OnReadPoints` (single-round-trip `MultiGet` batch),
//          and `OnReadRange` readers to execute under `shared_lock(graph_mu)`
//          while locking ONLY their target `TableSsiShard` (`table_id & 63`,
//          sorted & deduplicated in ascending shard index order).
//        - Per-table predicate locks escalate to `table_lock = true` at
//          `max_pred_locks_per_table_` (default 256).
//   2. Bounded Write-Set Escalation & O(1) Inverted Indexes:
//        - Committed RW write sets escalate per table to `table_write_lock =
//          true` at `max_write_locks_per_table_` (default 256) in BOTH
//          `ValidateCommit` and `FinalizeCommitLocked`, bounding retained RAM
//          to O(1) per `(txn, table)` even when a long OLAP scan pins pruning.
//        - Non-escalated committed write sets store keys in an `unordered_set`
//          inside `TableSsiShard::writers_by_table[table_id]` for O(1) point
//          conflict lookups, and `ValidateCommit` / `FinalizeCommitLocked`
//          probe ONLY `readers_by_table[table_id]` instead of scanning all txns.
//   3. Separated Lifecycle & O(1) Lazy Min-Heap Pruning:
//        - Separates `active_txns`, `committed_txns`, and `committing_txn_ids`,
//          tracking `min_active_read_ts` in O(1) via `active_read_ts_counts`
//          and popping obsolete committed txns lazily from `cleanup_min_heap`.
//   4. Zero-Polling `READ ONLY DEFERRABLE` Safe Snapshot (`AcquireSafeSnapshot`):
//        - Uses `std::condition_variable_any` on `unique_lock<std::shared_mutex>`
//          with `ScopedWaitCancelCallback` registered strictly outside locks
//          and `ScopedBlockingWait` strictly around CV sleeps.
//
// Global Engine Lock Hierarchy (Strict DAG — Zero Nesting Cycles):
//   `LockManager` MDL -> `Catalog::cache_mu_` -> `[TxnManager Active Leader Role]`
//     -> `SsiManager::graph_mu` (SSI-L0, `std::shared_mutex`)
//       -> `SsiManager::table_shards[0..63].mu` (SSI-L1, sorted deduplicated asc)
//         -> `SsiTxn::touched_tables_mu` (SSI-L2, leaf)
//       -> `ActiveTxnRegistry::Shard[0..63].mu` / `publish_mu` (leaf)
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "runtime/observability/session_activity.hpp"

namespace rocksql {

// Point-in-time snapshot entry representing one active or post-commit-retained
// SIRead predicate lock for `pg_catalog.pg_locks` (`mode = 'SIReadLock'`).
struct SsiLockSnapshotEntry {
  uint64_t txn_id = 0;
  uint32_t session_pid = 0;  // 0 (rendered NULL) once committed & retained
  uint32_t table_id = 0;
  bool is_tuple_granularity = false;  // true -> "tuple"; false -> "relation"
};

// Pure validation output produced by `SsiManager::ValidateCommit` before
// submitting RocksDB mutations, and applied atomically by `FinalizeCommit`
// (or `FinalizeCommitBatch`) after `WriteBatch` succeeds and timestamps are
// published.
struct SsiPreparedCommit {
  std::vector<uint64_t> new_in_conflicts;
  std::vector<uint64_t> txns_to_doom;
};

// Input payload describing one accepted `SERIALIZABLE` read-write transaction
// inside a coalesced group-commit batch, finalized atomically in ascending
// `commit_ts` order by `SsiManager::FinalizeCommitBatch`.
struct SsiBatchCommitItem {
  uint64_t txn_id = 0;
  uint64_t commit_ts = 0;
  std::unordered_map<uint32_t, std::vector<std::string>>
      written_keys_by_table;
  SsiPreparedCommit prepared;
  std::unordered_set<uint32_t> dropped_table_ids;
  std::unordered_set<uint32_t> escalated_write_tables = {};
};

class SsiManager {
 public:
  static constexpr size_t kNumTableShards = 64;
  static constexpr size_t kDefaultMaxPredLocksPerTable = 256;
  static constexpr size_t kDefaultMaxWriteLocksPerTable = 256;

  explicit SsiManager(
      size_t max_pred_locks_per_table = kDefaultMaxPredLocksPerTable,
      size_t max_write_locks_per_table = kDefaultMaxWriteLocksPerTable);
  ~SsiManager() = default;

  SsiManager(const SsiManager&) = delete;
  SsiManager& operator=(const SsiManager&) = delete;
  SsiManager(SsiManager&&) = delete;
  SsiManager& operator=(SsiManager&&) = delete;

  // Extracts the big-endian `table_id` from a `KeyCodec`-encoded table row
  // (`[0x01][table_id:4B]...`) or index (`[0x02][table_id:4B]...`) logical key,
  // returning `0` for synthetic keys that do not carry a valid codec prefix.
  [[nodiscard]] static uint32_t DecodeKeyTableId(
      std::string_view logical_key) noexcept;

  // Returns the per-table write-key threshold at which write tracking
  // escalates to a table-level write lock (`O(1)` RAM per table). Used by
  // `TxnManager` Pass 1 validation to bound memory before calling
  // `ValidateCommit`.
  [[nodiscard]] size_t max_write_locks_per_table() const noexcept {
    return max_write_locks_per_table_;
  }

  // Registers an active `SERIALIZABLE` transaction with an already-sampled
  // `read_ts`.
  void RegisterTxn(uint64_t txn_id, uint32_t session_pid, uint64_t read_ts,
                   bool declared_read_only, bool deferrable);

  // Atomically samples `read_ts` via `sample_read_ts_fn()` while holding
  // `unique_lock(graph_mu)` (enforcing `SsiManager::graph_mu ->
  // ActiveTxnRegistry::Shard::mu` ordering) and registers `txn_id`.
  void RegisterTxnWithSnapshot(
      uint64_t txn_id, uint32_t session_pid, bool declared_read_only,
      bool deferrable, const std::function<uint64_t()>& sample_read_ts_fn);

  // Updates `declared_read_only` / `deferrable` for an active `SERIALIZABLE`
  // transaction prior to its first query, refreshing `read_ts` and
  // `active_read_ts_counts` atomically when `refresh_read_ts_fn` is provided.
  void UpdateTxnModes(
      uint64_t txn_id, bool declared_read_only, bool deferrable,
      const std::function<uint64_t()>* refresh_read_ts_fn = nullptr);

  // Records a single point SIRead lock on `logical_key` under
  // `shared_lock(graph_mu)` + single `TableSsiShard::mu`, promoting to
  // `unique_lock(graph_mu)` only when a concurrent committed write matches.
  // When `logical_table_id != 0`, keys SSI tracking by `logical_table_id`
  // (normalizing bytes `[1..4]` when physical `storage_id != logical_table_id`);
  // `0` falls back to `DecodeKeyTableId(logical_key)`.
  [[nodiscard]] Status OnReadPoint(uint64_t txn_id,
                                   std::string_view logical_key,
                                   uint32_t logical_table_id = 0);

  // Batch variant of `OnReadPoint` for `Transaction::MultiGet`: groups keys by
  // logical `table_id`, locks distinct `TableSsiShard`s in sorted deduplicated
  // ascending order in one `shared_lock(graph_mu)` round-trip. When
  // `logical_table_ids` is non-empty, element `i` overrides `DecodeKeyTableId`
  // for `logical_keys[i]` whenever non-zero.
  [[nodiscard]] Status OnReadPoints(
      uint64_t txn_id, std::span<const std::string_view> logical_keys,
      std::span<const uint32_t> logical_table_ids = {});

  // Records a half-open byte-range `[start_key, end_key)` SIRead lock (or O(1)
  // table lock for full-table scans) under `shared_lock(graph_mu)` + single
  // `TableSsiShard::mu`. When `logical_table_id != 0`, keys SSI tracking by
  // `logical_table_id` (normalizing range endpoints when physical `storage_id
  // != logical_table_id`); `0` falls back to `DecodeKeyTableId(start_key)`.
  [[nodiscard]] Status OnReadRange(uint64_t txn_id, std::string_view start_key,
                                   std::string_view end_key,
                                   uint32_t logical_table_id = 0);

  // Validates and transitions a `SERIALIZABLE` transaction committing with zero
  // buffered writes (`write_buffer_.Empty()`).
  [[nodiscard]] Status OnReadOnlyCommit(uint64_t txn_id,
                                        uint64_t current_global_ts);

  // Pure Phase-1 read-write commit validation under `[TxnManager Active Leader
  // Role]` BEFORE writing RocksDB. Strictly pure on `40001` failure.
  // Any table listed in `escalated_write_tables` is treated as a table-level
  // write lock (`table_write_lock = true`) without requiring individual keys.
  [[nodiscard]] Status ValidateCommit(
      uint64_t txn_id, uint64_t candidate_commit_ts,
      const std::unordered_map<uint32_t, std::vector<std::string>>&
          written_keys_by_table,
      SsiPreparedCommit* prepared,
      const std::unordered_set<uint32_t>& dropped_table_ids = {},
      const std::unordered_set<uint32_t>& escalated_write_tables = {});

  // Phase-2 single-transaction commit publication strictly AFTER `WriteBatch`
  // succeeds and `visible_ts_` is published.
  void FinalizeCommit(
      uint64_t txn_id, uint64_t commit_ts,
      std::unordered_map<uint32_t, std::vector<std::string>>
          written_keys_by_table,
      const SsiPreparedCommit& prepared,
      const std::unordered_set<uint32_t>& dropped_table_ids = {},
      const std::unordered_set<uint32_t>& escalated_write_tables = {});

  // Phase-2 batch commit publication in ascending `commit_ts` order under a
  // single `unique_lock(graph_mu)`.
  void FinalizeCommitBatch(std::vector<SsiBatchCommitItem> items);

  // Aborts and cleans up uncommitted batch peers after a `WriteBatch` failure.
  void CancelPendingCommits(const std::vector<uint64_t>& txn_ids);

  // Removes an aborted transaction and its incident edges & shard entries.
  void OnAbort(uint64_t txn_id);

  // Zero-polling safe-snapshot acquisition for `SERIALIZABLE READ ONLY
  // DEFERRABLE`.
  [[nodiscard]] Status AcquireSafeSnapshot(
      uint64_t txn_id, SessionActivity* activity,
      const std::function<uint64_t()>& pin_snapshot_fn);

  // Returns a deterministic snapshot of all held SIRead predicate locks on
  // `table_id != 0`, sorted by `(txn_id, table_id, is_tuple_granularity)`.
  [[nodiscard]] std::vector<SsiLockSnapshotEntry> Snapshot() const;

  // Returns the number of currently tracked (`ACTIVE` + retained `COMMITTED`)
  // transactions.
  [[nodiscard]] size_t TrackedTxnCount() const;

  // Returns the number of `READ ONLY DEFERRABLE` sessions currently inside
  // `AcquireSafeSnapshot()`'s wait loop.
  [[nodiscard]] size_t DeferrableWaiterCount() const;

  // Returns true if `txn_id` is currently active and has been promoted to
  // `RO_SAFE` (provably exempt from all future SSI conflict checks and
  // `SIRead` predicate locks).
  [[nodiscard]] bool IsReadOnlySafe(uint64_t txn_id) const;

  // Cumulative count of `SERIALIZABLE READ ONLY` transactions promoted to
  // `RO_SAFE` (either immediately upon registration or once all overlapping
  // active RW transactions finished harmlessly).
  [[nodiscard]] uint64_t ro_safe_promotions() const noexcept {
    return ro_safe_promotions_.load(std::memory_order_relaxed);
  }

  // Test-only introspection helper returning the total number of distinct
  // `(table_id, key)` entries plus escalated table-writer entries currently
  // retained in the per-key committed-writer secondary indexes across all 64
  // shards (asserts zero index leakage after lazy pruning).
  [[nodiscard]] size_t IndexedWriterKeyCountForTest() const;

 private:
  using KeySet =
      ankerl::unordered_dense::set<std::string, TransparentStringHash,
                                   std::equal_to<>>;
  using TxnIdSet = ankerl::unordered_dense::set<uint64_t>;
  using TableIdSet = ankerl::unordered_dense::set<uint32_t>;

  struct KeyRange {
    std::string start;
    std::string end;  // Empty denotes an unbounded upper end.

    [[nodiscard]] bool Contains(std::string_view key) const noexcept {
      return key >= start && (end.empty() || key < end);
    }
  };

  struct TablePredLocks {
    bool table_lock = false;
    KeySet point_keys;
    std::vector<KeyRange> ranges;
  };

  // Escalated or exact per-table write set used consistently across
  // `ValidateCommit`, `pending_written_by_table`, and `CommittedTableWrite`.
  struct TableWriteSet {
    bool table_write_lock = false;
    KeySet keys;
  };

  struct CommittedTableWrite {
    uint64_t txn_id = 0;
    uint64_t commit_ts = 0;
    TableWriteSet writes;
  };

  // Compact secondary-index entry mapping a written key (or escalated table
  // write) directly to its committing transaction and timestamp for O(1)
  // point-read rw-antidependency probes.
  struct CommittedKeyWriter {
    uint64_t txn_id = 0;
    uint64_t commit_ts = 0;
  };

  struct DroppedTableWrite {
    uint64_t txn_id = 0;
    uint64_t commit_ts = 0;
  };

  struct CleanupHeapEntry {
    uint64_t finished_ts = 0;
    uint64_t txn_id = 0;

    bool operator>(const CleanupHeapEntry& other) const noexcept {
      if (finished_ts != other.finished_ts) {
        return finished_ts > other.finished_ts;
      }
      return txn_id > other.txn_id;
    }
  };

  struct SsiTxn {
    enum class State { ACTIVE, COMMITTED, ABORTED };

    uint64_t txn_id = 0;
    uint32_t session_pid = 0;
    uint64_t read_ts = 0;
    uint64_t commit_ts = 0;
    uint64_t finished_at_global_ts = 0;
    bool declared_read_only = false;
    bool committed_read_only = false;
    bool deferrable = false;
    bool safe_snapshot_exempt = false;
    bool ro_safe = false;
    bool ro_safe_eligible = false;
    bool has_unsafe_committed_rw = false;
    bool pinned_in_active_read_ts = true;
    bool doomed = false;
    bool committing = false;
    State state = State::ACTIVE;
    uint64_t pending_commit_ts = 0;

    // For eligible active `READ ONLY` transactions: active RW transactions
    // whose eventual commit could establish an `out_conflict` <= `read_ts`
    // and prevent `RO_SAFE` promotion.
    TxnIdSet possible_unsafe_rw_txns;

    // For active RW transactions: active `READ ONLY` transactions currently
    // tracking this RW transaction in `possible_unsafe_rw_txns` (O(1) lookup
    // for promotion notification on commit, abort, or RW -> RO mode switch).
    TxnIdSet ro_dependents;

    // Tables where this transaction inserted a `TablePredLocks` entry in
    // `TableSsiShard::readers_by_table`. Guarded by leaf `touched_tables_mu`
    // because concurrent `shared_lock(graph_mu)` read paths may append to it.
    mutable std::mutex touched_tables_mu;
    TableIdSet touched_read_tables;

    // Tables where this committed RW transaction inserted a
    // `CommittedTableWrite` or `DroppedTableWrite` entry (mutated only under
    // `unique_lock(graph_mu)`).
    TableIdSet touched_write_tables;
    TableIdSet dropped_table_ids;

    // Pending group-commit validation window (`ValidateCommit -> Finalize`).
    ankerl::unordered_dense::map<uint32_t, TableWriteSet>
        pending_written_by_table;
    TableIdSet pending_dropped_table_ids;
    std::vector<uint64_t> pending_new_in_conflicts;
    std::vector<uint64_t> pending_txns_to_doom;
    uint64_t pending_min_committed_out_ts =
        std::numeric_limits<uint64_t>::max();

    // `in_conflicts`:  T_in  --rw--> this
    // `out_conflicts`: this  --rw--> T_out
    TxnIdSet in_conflicts;
    TxnIdSet out_conflicts;

    uint64_t min_committed_out_ts = std::numeric_limits<uint64_t>::max();
    bool has_committed_rw_in_conflict = false;
  };

  using PerKeyWriterMap =
      ankerl::unordered_dense::map<std::string, std::vector<CommittedKeyWriter>,
                                   TransparentStringHash, std::equal_to<>>;

  struct alignas(64) TableSsiShard {
    mutable std::mutex mu;
    ankerl::unordered_dense::map<
        uint32_t, ankerl::unordered_dense::map<uint64_t, TablePredLocks>>
        readers_by_table;
    // Monotonic `commit_ts`-ordered deque of committed writers per table, used
    // by range reads (`OnReadRange`) and escalated table-locked readers.
    ankerl::unordered_dense::map<uint32_t, std::deque<CommittedTableWrite>>
        writers_by_table;
    // O(1) point-read secondary index over non-escalated committed writers.
    ankerl::unordered_dense::map<uint32_t, PerKeyWriterMap>
        writers_by_key_by_table;
    // Compact secondary index over escalated bulk writers
    // (`table_write_lock == true` with empty `keys` set) so non-escalated point
    // reads never scan non-escalated writers while never missing bulk conflicts.
    ankerl::unordered_dense::map<uint32_t, std::vector<CommittedKeyWriter>>
        table_lock_writers_by_table;
    ankerl::unordered_dense::map<uint32_t, std::vector<DroppedTableWrite>>
        dropped_by_table;
  };

  // Shared state owned via `std::shared_ptr` so `ScopedWaitCancelCallback`
  // captures `std::weak_ptr<State>` safely across `SsiManager` teardown.
  struct State {
    mutable std::shared_mutex graph_mu;
    std::condition_variable_any cv;

    // Pointer-stable lifecycle maps (`std::unique_ptr<SsiTxn>` keeps `SsiTxn*`
    // addresses stable across flat-table rehashes).
    ankerl::unordered_dense::map<uint64_t, std::unique_ptr<SsiTxn>>
        active_txns;
    ankerl::unordered_dense::map<uint64_t, std::unique_ptr<SsiTxn>>
        committed_txns;
    TxnIdSet committing_txn_ids;

    // Ordered multiset of `read_ts` over all `ACTIVE` transactions whose
    // `pinned_in_active_read_ts == true` for O(1) `min_active_read_ts` lookup.
    std::map<uint64_t, uint32_t> active_read_ts_counts;

    // Ordered multiset of candidate snapshot timestamps `candidate_s` held by
    // `READ ONLY DEFERRABLE` sessions currently sleeping in
    // `AcquireSafeSnapshot()`. Constrains `CleanupCommittedLocked()`'s prune
    // floor without globally halting pruning of older committed records.
    std::map<uint64_t, uint32_t> deferrable_waiter_read_ts_counts;

    // Reference-counted set of `wait_set` transaction IDs currently pinned by
    // sleeping `AcquireSafeSnapshot()` waiters so a waited-on RW transaction
    // that commits with `commit_ts <= candidate_s` under pipelined commit
    // publication is never prematurely pruned before the waiter inspects it.
    ankerl::unordered_dense::map<uint64_t, uint32_t>
        deferrable_wait_pinned_txns;

    // Lazy min-heap of `(finished_at_global_ts, txn_id)` for O(1) pruning exit.
    std::priority_queue<CleanupHeapEntry, std::vector<CleanupHeapEntry>,
                        std::greater<CleanupHeapEntry>>
        cleanup_min_heap;

    // 64 table-sharded inverted predicate/writer indexes (`table_id & 63`).
    std::array<TableSsiShard, kNumTableShards> table_shards;
  };

  [[nodiscard]] static size_t TableShardIndex(uint32_t table_id) noexcept {
    return static_cast<size_t>(table_id & (kNumTableShards - 1));
  }

  [[nodiscard]] static bool IsReadOnly(const SsiTxn& txn) noexcept {
    return txn.declared_read_only ||
           (txn.state == SsiTxn::State::COMMITTED && txn.committed_read_only);
  }

  [[nodiscard]] static bool IsFullTablePrefixRange(uint32_t table_id,
                                                   std::string_view start_key,
                                                   std::string_view end_key);

  [[nodiscard]] static SsiTxn* FindTxnLocked(State& state,
                                             uint64_t txn_id) noexcept;
  [[nodiscard]] static const SsiTxn* FindTxnLocked(const State& state,
                                                   uint64_t txn_id) noexcept;

  static void TrackActiveReadTsLocked(State& state, uint64_t read_ts);
  static void UntrackActiveReadTsLocked(State& state, uint64_t read_ts);

  // Immediately removes all `SIRead` predicate locks held by `txn` across the
  // `TableSsiShard`s it touched (caller holds `unique_lock(graph_mu)` with
  // ZERO `TableSsiShard` locks held).
  static void ReleasePredLocksForTxnLocked(State& state, SsiTxn& txn);

  // Promotes an eligible active `SERIALIZABLE READ ONLY` transaction `r` to
  // `RO_SAFE`: sheds all `SIRead` predicate locks and `out_conflicts`,
  // unpins `r.read_ts` from `active_read_ts_counts`, and bumps
  // `ro_safe_promotions_` (caller holds `unique_lock(graph_mu)` with ZERO
  // `TableSsiShard` locks held).
  void PromoteReadOnlySafeLocked(State& state, SsiTxn& r);

  // Detaches an active `READ ONLY` transaction from every RW transaction's
  // `ro_dependents` set and clears `r.possible_unsafe_rw_txns`.
  static void DetachFromPossibleUnsafeRwLocked(State& state, SsiTxn& r);

  // Evaluates `RO_SAFE` eligibility for an active `READ ONLY` transaction `r`
  // against current `committed_txns` and `active_txns`, promoting `r`
  // immediately if no unsafe committed RW exists and no RW txns are active.
  void InitializeReadOnlySafetyLocked(State& state, SsiTxn& r);

  // Registers a new active `SERIALIZABLE` transaction under
  // `unique_lock(graph_mu)` and runs `RO_SAFE` initialization when
  // `declared_read_only == true`.
  void RegisterTxnLocked(State& state, uint64_t txn_id, uint32_t session_pid,
                         uint64_t read_ts, bool declared_read_only,
                         bool deferrable);

  // Notifies all active `READ ONLY` dependents of an RW transaction `w` that
  // `w` finished harmlessly (aborted, committed read-only, or switched to
  // `READ ONLY`), promoting any dependent whose `possible_unsafe_rw_txns`
  // becomes empty. Returns true if at least one dependent was promoted.
  bool NotifyRoDependentsHarmlessLocked(State& state, uint64_t w_id,
                                        std::vector<uint64_t> dependents);

  // Sorts and deduplicates `shard_indices` and locks each `TableSsiShard::mu`
  // in strictly ascending index order (preventing same-shard self-deadlocks).
  [[nodiscard]] static std::vector<std::unique_lock<std::mutex>>
  LockTableShards(State& state, std::vector<size_t> shard_indices);

  // Converts raw per-table write vectors and pre-escalated table IDs into
  // deduplicated `TableWriteSet`s, escalating any table with
  // `>= max_write_locks_per_table_` keys (or listed in
  // `escalated_write_tables`) to `table_write_lock = true`.
  [[nodiscard]] ankerl::unordered_dense::map<uint32_t, TableWriteSet>
  BuildWriteSets(
      const std::unordered_map<uint32_t, std::vector<std::string>>&
          written_keys_by_table,
      const std::unordered_set<uint32_t>& escalated_write_tables) const;

  // Tests whether `reader`'s predicates in already-locked `table_shards`
  // overlap `written_by_table` or `dropped_table_ids`.
  [[nodiscard]] static bool HasPredicateOverlapShardedLocked(
      const State& state, uint64_t reader_id,
      const ankerl::unordered_dense::map<uint32_t, TableWriteSet>&
          written_by_table,
      const TableIdSet& dropped_table_ids);

  static void ClearPendingFieldsLocked(State& state, SsiTxn& txn) noexcept;

  [[nodiscard]] static bool HasPendingEdgeToCommittingPeerLocked(
      const State& state, const SsiTxn& reader,
      const SsiTxn& committing_writer);

  [[nodiscard]] static uint64_t EffectiveMinOutTsLocked(const State& state,
                                                        const SsiTxn& target);

  // Records newly discovered `reader --rw--> tw` edges under
  // `unique_lock(graph_mu)` and checks immediate Pattern B (`40001`).
  [[nodiscard]] Status RecordReadMatchesAndCheckPatternB(
      uint64_t reader_id, std::vector<uint64_t> matched_writers);

  // Finalizes one RW commit (caller holds `unique_lock(graph_mu)` with ZERO
  // `TableSsiShard` locks held on entry; acquires/releases only the shards
  // needed for this commit internally).
  void FinalizeCommitLocked(
      State& state, uint64_t txn_id, uint64_t commit_ts,
      std::unordered_map<uint32_t, std::vector<std::string>>
          written_keys_by_table,
      const SsiPreparedCommit& prepared,
      const std::unordered_set<uint32_t>& dropped_table_ids,
      const std::unordered_set<uint32_t>& escalated_write_tables);

  // Erases `txn_id` from `active_txns` or `committed_txns`, cleans incident
  // conflict edges, and removes its predicate/writer entries from the touched
  // `TableSsiShard`s (caller holds `unique_lock(graph_mu)` with ZERO
  // `TableSsiShard` locks held on entry).
  void EraseTxnAndCleanEdgesLocked(State& state, uint64_t txn_id);

  // O(1)-fast-exit lazy pruning of unpinned committed records whose
  // `finished_at_global_ts <= min(min_active_read_ts, min_deferrable_wait_ts)`
  // (caller holds `unique_lock(graph_mu)` with ZERO `TableSsiShard` locks held
  // on entry).
  void CleanupCommittedLocked(State& state);

  size_t max_pred_locks_per_table_ = kDefaultMaxPredLocksPerTable;
  size_t max_write_locks_per_table_ = kDefaultMaxWriteLocksPerTable;
  std::atomic<uint64_t> ro_safe_promotions_{0};
  std::shared_ptr<State> state_;
};

}  // namespace rocksql
