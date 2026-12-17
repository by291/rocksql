#pragma once

// =============================================================================
// vector_index/vector_index.hpp — Per-Index Multi-Version HNSW Runtime State
// =============================================================================
//
// Encapsulates the runtime state of one persistent HNSW vector index:
//   - Immutable `std::shared_ptr<const HnswGraph>` snapshot (`graph_`) swapped
//     atomically on checkpoint/compaction so concurrent searches run lock-free
//     with zero graph mutation contention.
//   - Multi-version `VectorDeltaStore` (`delta_`) buffering recent committed
//     post-checkpoint mutations (`PUT`, `NULL`, `DELETE`) with per-PK version
//     chains so older `REPEATABLE READ` / `SERIALIZABLE` snapshots see exact
//     pre-mutation vectors.
//   - `RootMemoryPool::VECTOR_INDEX` budget accounting with RAII cleanup and
//     graceful `EVICTED` transition under memory pressure (never failing
//     committed OLTP writes).
//   - Crash-safe `CompactAndCheckpoint(safe_gc_ts)` writing `graph_<gen>.hnsw`
//     and atomic `manifest.bin`, pruning only `delta_` versions `<= compact_ts`
//     so concurrent `ChangeStream` deltas arriving during off-lock compaction
//     are never lost.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "txn/change_stream.hpp"
#include "vector_index/hnsw_graph.hpp"
#include "vector_index/vector_delta_store.hpp"

namespace rocksql {

class RootMemoryPool;
class SessionActivity;

enum class VectorIndexState : uint8_t {
  READY = 0,
  RESYNCING = 1,
  EVICTED = 2,
  DROPPING = 3,
  RELOADING = 4,
};

// Lock-free read snapshot returned by `VectorIndex::SnapshotForSearch`.
struct VectorIndexSearchSnapshot {
  std::shared_ptr<const HnswGraph> graph;
  std::vector<VectorDeltaCandidate> delta_candidates;
  VectorDeltaPkSet superseded_pks;
  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  uint16_t dim = 0;
  uint32_t indexed_col_idx = 0;
};

class StorageAccess;

class VectorIndex {
 public:
  VectorIndex(std::shared_ptr<const TableCatalogEntry> table,
              IndexCatalogEntry index_entry, uint16_t dim,
              std::filesystem::path artifact_dir, RootMemoryPool* memory_pool,
              std::shared_ptr<const HnswGraph> initial_graph,
              uint64_t initial_applied_ts, uint64_t initial_gen,
              uint64_t initial_tracked_bytes,
              ChangeStream::Subscription subscription,
              uint64_t initial_min_visible_snapshot_ts = 0);

  ~VectorIndex() noexcept;

  VectorIndex(const VectorIndex&) = delete;
  VectorIndex& operator=(const VectorIndex&) = delete;
  VectorIndex(VectorIndex&&) = delete;
  VectorIndex& operator=(VectorIndex&&) = delete;

  // --- Metadata & Atomic State Accessors -----------------------------------

  [[nodiscard]] uint32_t table_id() const noexcept { return table_id_; }
  [[nodiscard]] uint32_t index_id() const noexcept { return index_id_; }
  [[nodiscard]] uint64_t artifact_id() const noexcept { return artifact_id_; }
  [[nodiscard]] uint32_t indexed_col_idx() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return col_idx_;
  }
  [[nodiscard]] uint16_t dim() const noexcept { return dim_; }
  [[nodiscard]] const HnswIndexSpec& hnsw_spec() const noexcept {
    return spec_;
  }
  [[nodiscard]] const std::filesystem::path& artifact_dir() const noexcept {
    return artifact_dir_;
  }
  [[nodiscard]] std::shared_ptr<const TableCatalogEntry> table() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return table_;
  }
  [[nodiscard]] VectorIndexState state() const noexcept {
    return state_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t visible_ts() const noexcept {
    return visible_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t applied_ts() const noexcept {
    return applied_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t active_gen() const noexcept {
    return active_gen_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t min_visible_snapshot_ts() const noexcept {
    return min_visible_snapshot_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t last_access_ns() const noexcept {
    return last_access_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t tracked_bytes() const noexcept {
    return tracked_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t reload_count() const noexcept {
    return reload_count_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool IsDirty() const noexcept {
    return visible_ts() > applied_ts();
  }

  // --- Search & Bounded Catch-Up -------------------------------------------

  // Captures a consistent lock-free search snapshot (`graph` + visible delta
  // candidates + superseded PKs at `read_ts`). Returns `false` if this index
  // is `EVICTED`, `RESYNCING`, or `DROPPING` (caller falls back to exact scan).
  [[nodiscard]] bool SnapshotForSearch(uint64_t read_ts,
                                       std::span<const float> query,
                                       VectorIndexSearchSnapshot* out) const;

  // Waits up to `timeout_ms` (under `ScopedBlockingWait` + cancellation checks)
  // for `visible_ts() >= target_ts`. Returns `true` if caught up, `false` if
  // timed out / evicted / resyncing / dropping, or error on cancellation.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // --- ChangeStream Delta Application & Compaction -------------------------

  // Applies one decoded `ChangeEvent` into `delta_` without advancing
  // `visible_ts_`. Callers MUST invoke `AdvanceVisibleTs(...)` strictly AFTER
  // applying all events belonging to a `ChangeBatch` / transaction so readers
  // in `WaitForVisibleTs()` never observe a half-applied multi-row commit.
  [[nodiscard]] Status ApplySingleEvent(const ChangeEvent& ev,
                                        const StorageAccess* storage = nullptr);

  // Advances `visible_ts_` monotonically to at least `ts` and wakes any
  // threads blocked in `WaitForVisibleTs`.
  void AdvanceVisibleTs(uint64_t ts) noexcept;

  // Returns true iff `delta_` size or tombstone ratio warrants background
  // compaction at `safe_gc_ts`.
  [[nodiscard]] bool NeedsCompaction(size_t delta_merge_threshold,
                                     double delete_ratio_threshold) const;

  // Rebuilds a clean compacted `HnswGraph` off-lock (purging tombstones with
  // `delete_ts <= safe_gc_ts` and folding all `delta_` versions `<= compact_ts`),
  // writes `graph_<next_gen>.hnsw` + atomic `manifest.bin`, and atomically
  // swaps `graph_` + prunes folded delta versions.
  [[nodiscard]] Status CompactAndCheckpoint(uint64_t safe_gc_ts,
                                            bool force = false);

  // Evicts the in-memory graph and delta buffers to free `VECTOR_INDEX` memory
  // under budget pressure, transitioning state to `EVICTED` and releasing all
  // tracked bytes. Never fails committed writes.
  void EvictFromMemory() noexcept;

  // Marks this index `DROPPING`, closes its `ChangeStream` subscription, wakes
  // all waiters, and releases tracked memory.
  void MarkDroppingAndClose() noexcept;

  // Transitions to `RESYNCING` (e.g., on `ChangeStream` overflow) and wakes
  // waiters so queries fall back cleanly to exact scan until resync finishes.
  void MarkResyncing() noexcept;

  // Atomically transitions `EVICTED -> RELOADING` for single-flight on-demand
  // cold-index reload. Returns `false` if another caller already won reload,
  // the index is not `EVICTED`, or the anti-thrash backoff window is active.
  [[nodiscard]] bool TryBeginReload() noexcept;

  // Reverts a failed or budget-rejected `RELOADING` attempt cleanly back to
  // `EVICTED` (never resurrecting `DROPPING`), arms an optional cooldown
  // backoff, and wakes all waiters so queries fall back cleanly to exact scan.
  void AbortReloadToEvicted(uint64_t backoff_ns) noexcept;

  // Atomically installs a reloaded graph, off-lock replayed delta store, and
  // Dekker-fenced `ChangeStream` subscription under `sync_mu_ -> mu_`,
  // transitioning `RELOADING -> READY` and incrementing `reload_count_`.
  // Returns `false` if the index transitioned to `DROPPING` concurrently (in
  // which case `new_sub` is closed and `new_graph_bytes + new_delta_bytes` are
  // released from `memory_pool_`).
  [[nodiscard]] bool InstallReloadedGraph(
      std::shared_ptr<const HnswGraph> new_graph, VectorDeltaStore new_delta,
      uint64_t new_applied_ts, uint64_t new_visible_ts, uint64_t new_gen,
      uint64_t new_graph_bytes, uint64_t new_delta_bytes,
      ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts);

  // Replaces graph/subscription after a full resync rebuild from RocksDB.
  // Returns `false` if this index transitioned to `DROPPING` concurrently (in
  // which case `new_sub` is closed and `new_tracked_bytes` is released).
  [[nodiscard]] bool InstallResyncedGraph(
      std::shared_ptr<const HnswGraph> new_graph, uint64_t new_applied_ts,
      uint64_t new_gen, uint64_t new_tracked_bytes,
      ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts);

  // Refreshes the cached table schema pointer and indexed column slot after
  // non-destructive DDL (including O(1) `ALTER TABLE DROP COLUMN` shifts).
  void RefreshTable(std::shared_ptr<const TableCatalogEntry> table,
                    uint32_t new_col_idx);

  // Accesses the underlying `ChangeStream::Subscription` strictly under
  // `sync_mu_`.
  [[nodiscard]] std::mutex& sync_mutex() noexcept { return sync_mu_; }
  [[nodiscard]] ChangeStream::Subscription& subscription() noexcept {
    return sub_;
  }

  // Produces one row for `pg_catalog.rocksql_vector_indexes`.
  [[nodiscard]] VectorIndexTelemetryRow GetTelemetryRow(
      uint64_t current_global_ts) const;

 private:
  void ReleaseTrackedBytesLocked(uint64_t bytes) noexcept;
  void NotifyWaiters() noexcept;
  static uint64_t SteadyNowNs() noexcept;

  const uint32_t table_id_ = 0;
  const uint32_t index_id_ = 0;
  const uint64_t artifact_id_ = 0;
  const uint16_t dim_ = 0;
  const HnswIndexSpec spec_;
  const std::string schema_name_;
  const std::string table_name_;
  const std::string index_name_;
  const std::filesystem::path artifact_dir_;
  RootMemoryPool* const memory_pool_ = nullptr;

  std::atomic<VectorIndexState> state_{VectorIndexState::READY};
  std::atomic<uint64_t> visible_ts_{0};
  std::atomic<uint64_t> applied_ts_{0};
  std::atomic<uint64_t> active_gen_{0};
  std::atomic<uint64_t> min_visible_snapshot_ts_{0};
  std::atomic<uint64_t> compaction_count_{0};
  std::atomic<uint64_t> reload_count_{0};
  std::atomic<uint64_t> reload_backoff_until_ns_{0};
  mutable std::atomic<uint64_t> last_access_ns_{0};
  std::atomic<uint64_t> tracked_bytes_{0};

  // Protects `table_`, `col_idx_`, `full_schema_`, `graph_`, `delta_`, and
  // tracked byte breakdown. Never held across disk I/O or HNSW construction.
  mutable std::shared_mutex mu_;
  std::shared_ptr<const TableCatalogEntry> table_;
  uint32_t col_idx_ = 0;
  std::vector<LogicalType> full_schema_;
  std::shared_ptr<const HnswGraph> graph_;
  VectorDeltaStore delta_;
  uint64_t tracked_graph_bytes_ = 0;
  uint64_t tracked_delta_bytes_ = 0;

  // Serializes `ChangeStream` polling, delta replay, and compaction per index.
  std::mutex sync_mu_;
  ChangeStream::Subscription sub_;

  // Leaf mutex + CV solely for `WaitForVisibleTs` wakeups.
  mutable std::mutex wait_mu_;
  std::condition_variable wait_cv_;
};

}  // namespace rocksql
