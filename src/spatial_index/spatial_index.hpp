#pragma once

// =============================================================================
// spatial_index/spatial_index.hpp — Per-Index Multi-Version Spatial Runtime
// =============================================================================
//
// Encapsulates the runtime state of one persistent native STR-Tree spatial
// index (`CREATE INDEX ... USING gist`):
//   - Immutable `std::shared_ptr<const SpatialSegment>` snapshot (`segment_`)
//     swapped atomically on checkpoint/compaction so concurrent searches run
//     lock-free.
//   - Multi-version `SpatialDeltaStore` (`delta_`) storing ONLY 32B `BBox2D` +
//     4B `srid` per committed mutation so older `REPEATABLE READ` /
//     `SERIALIZABLE` snapshots see exact pre-mutation bounding boxes, `EMPTY`
//     presence, and SRID summaries.
//   - `SidecarResidencyGate` integration for epoch-guarded clean LRU eviction,
//     single-flight cold reload, anti-thrash backoff, resync transitions, and
//     `RootMemoryPool::SPATIAL_INDEX` accounting.
//   - Crash-safe `CompactAndCheckpoint` supporting both fast off-lock
//     in-memory merge and prebuilt exact RocksDB-snapshot segment replacement
//     (recovering exact `empty_count` and homogeneous `uniform_srid` after
//     deletions/updates of `EMPTY` or mixed-SRID rows), while pruning ONLY
//     delta versions `<= compact_ts`.
//
// Lock Hierarchy (strictly enforced to guarantee zero deadlocks):
//   `sync_mu_` -> `mu_` -> `{residency_gate_.mu_ (leaf), wait_mu_ (leaf)}`.
//   Neither `mu_` nor `sync_mu_` is ever held across blocking waits.
//
// Dependency Invariant (Rule 3k):
//   Depends ONLY on `common/`, `runtime/`, `catalog/`, `storage/storage_access.hpp`,
//   `storage/toast_codec.hpp`, `txn/change_stream.hpp`, and `spatial_index/`.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/types/geometry_types.hpp"
#include "runtime/sidecar_residency.hpp"
#include "spatial_index/spatial_delta_store.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class RootMemoryPool;
class SessionActivity;
class StorageAccess;

// Lock-free point-in-time read snapshot returned by
// `SpatialIndex::SnapshotForSearch`.
struct SpatialSearchSnapshot {
  std::shared_ptr<const SpatialSegment> segment;
  std::vector<SpatialDeltaLiveEntry> delta_entries;
  SpatialDeltaPkSet superseded_pks;
  bool has_empty_rows = false;
  int32_t snapshot_uniform_srid = 0;
  BBox2D snapshot_extent_bbox = EmptySpatialBBox();
  uint32_t indexed_col_idx = 0;
};

// Runtime owner of one persistent native STR-Tree spatial index.
class SpatialIndex {
 public:
  SpatialIndex(std::shared_ptr<const TableCatalogEntry> table,
               IndexCatalogEntry index_entry,
               std::filesystem::path artifact_dir, RootMemoryPool* memory_pool,
               std::shared_ptr<const SpatialSegment> initial_segment,
               uint64_t initial_applied_ts, uint64_t initial_gen,
               uint64_t initial_tracked_bytes,
               ChangeStream::Subscription subscription,
               uint64_t initial_min_visible_snapshot_ts = 0,
               bool start_evicted = false, uint64_t initial_visible_ts = 0,
               uint64_t initial_item_count = 0,
               uint64_t initial_empty_count = 0,
               int32_t initial_uniform_srid = 0);

  ~SpatialIndex() noexcept;

  SpatialIndex(const SpatialIndex&) = delete;
  SpatialIndex& operator=(const SpatialIndex&) = delete;
  SpatialIndex(SpatialIndex&&) = delete;
  SpatialIndex& operator=(SpatialIndex&&) = delete;

  // --- Metadata & Atomic State Accessors -----------------------------------

  [[nodiscard]] uint32_t table_id() const noexcept { return table_id_; }
  [[nodiscard]] uint32_t index_id() const noexcept { return index_id_; }
  [[nodiscard]] uint64_t artifact_id() const noexcept { return artifact_id_; }
  [[nodiscard]] uint32_t indexed_col_idx() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return col_idx_;
  }
  [[nodiscard]] const SpatialIndexSpec& spec() const noexcept { return spec_; }
  [[nodiscard]] uint16_t node_capacity() const noexcept {
    return spec_.node_capacity;
  }
  [[nodiscard]] const std::filesystem::path& artifact_dir() const noexcept {
    return artifact_dir_;
  }
  [[nodiscard]] std::shared_ptr<const TableCatalogEntry> table() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return table_;
  }

  [[nodiscard]] bool is_dropping() const noexcept {
    return dropping_.load(std::memory_order_acquire);
  }
  [[nodiscard]] SidecarResidencyState state() const noexcept {
    return residency_gate_.state();
  }
  [[nodiscard]] SidecarResidencyGate& residency_gate() noexcept {
    return residency_gate_;
  }
  [[nodiscard]] const SidecarResidencyGate& residency_gate() const noexcept {
    return residency_gate_;
  }
  [[nodiscard]] uint64_t residency_epoch() const noexcept {
    return residency_gate_.current_epoch();
  }
  [[nodiscard]] uint64_t visible_ts() const noexcept {
    return visible_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t applied_ts() const noexcept {
    return applied_ts_.load(std::memory_order_acquire);
  }
  // Uniform CRTP accessor matching `SidecarIndexManagerBase` (`durable ==
  // applied` for multi-version spatial indexes).
  [[nodiscard]] uint64_t durable_applied_ts() const noexcept {
    return applied_ts();
  }
  [[nodiscard]] uint64_t active_gen() const noexcept {
    return active_gen_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t min_visible_snapshot_ts() const noexcept {
    return min_visible_snapshot_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t last_access_ns() const noexcept {
    return residency_gate_.last_access_ns();
  }
  [[nodiscard]] uint64_t tracked_bytes() const noexcept {
    return tracked_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t evict_count() const noexcept {
    return residency_gate_.evict_count();
  }
  [[nodiscard]] uint64_t reload_count() const noexcept {
    return residency_gate_.reload_count();
  }
  [[nodiscard]] uint64_t compaction_count() const noexcept {
    return compaction_count_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool IsDirty() const noexcept {
    return visible_ts() > applied_ts();
  }

  // --- Search & Bounded Catch-Up -------------------------------------------

  // Captures a consistent lock-free search snapshot (`segment` + visible delta
  // entries + `superseded_pks` + conservative `has_empty_rows`,
  // `snapshot_uniform_srid`, and `snapshot_extent_bbox`). Returns `false` if
  // dropping, not `READY`, or `read_ts < min_visible_snapshot_ts()`.
  [[nodiscard]] bool SnapshotForSearch(uint64_t read_ts,
                                       SpatialSearchSnapshot* out) const;

  // Blocks cooperatively (via `ScopedBlockingWait`) up to `timeout_ms` until
  // `visible_ts() >= target_ts`. Returns `true` if caught up, `false` if
  // timed out / evicted / resyncing / dropping, or `QUERY_CANCELED` on
  // cancellation.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // --- ChangeStream Delta Application & Compaction -------------------------

  // Decodes strictly the indexed `GEOMETRY` column (resolving `TOAST`ed
  // blobs via `SnapshotToastResolver` and inspecting ONLY the 40B `RSG1`
  // header) and records `PUT` / `EMPTY_VAL` / `NULL_VAL` / `DELETE_ROW` into
  // `delta_` without advancing `visible_ts_`. Callers MUST invoke
  // `AdvanceVisibleTs(batch_max_ts)` strictly after all events in a batch.
  [[nodiscard]] Status ApplySingleEvent(const ChangeEvent& ev,
                                        const StorageAccess* storage = nullptr);

  // Advances `visible_ts_` monotonically to at least `ts` and wakes waiters.
  void AdvanceVisibleTs(uint64_t ts) noexcept;

  // Advances `min_visible_snapshot_ts_` monotonically to at least `ts` so
  // historical readers below `ts` fall back cleanly (e.g., after range-
  // collapsed tail replay).
  void AdvanceMinVisibleSnapshotTs(uint64_t ts) noexcept;

  // Discards buffered delta mutations and releases tracked delta memory.
  void ClearDeltaForReplay() noexcept;

  // Returns true iff pending delta version count or dirty PK ratio warrants
  // background compaction.
  [[nodiscard]] bool NeedsCompaction(size_t delta_merge_threshold,
                                     double dirty_ratio_threshold) const;

  // Returns true iff `(segment_->empty_count() > 0 || segment_->uniform_srid()
  // == -1)` and `delta_` holds at least one mutation with `commit_ts <=
  // compact_ts`, indicating that an exact RocksDB snapshot rebuild is needed
  // to recover exact `empty_count` and homogeneous `uniform_srid`.
  [[nodiscard]] bool NeedsExactRocksRebuildForCompaction(
      uint64_t compact_ts) const;

  // Compacts `segment_ + delta_` up to `compact_ts` (or installs a caller-
  // supplied `prebuilt_exact_segment`), persists `tree_<next_gen>.rtree` and
  // atomic `manifest.bin`, prunes ONLY delta versions `<= compact_ts` (keeping
  // newer concurrent deltas `> compact_ts`), updates `applied_ts_` (and
  // `min_visible_snapshot_ts_` when `advance_min_visible_snapshot` is true),
  // swaps `segment_`, updates `RootMemoryPool::SPATIAL_INDEX` bytes, and
  // unlinks obsolete `.rtree` files. Callers serialize generation transitions
  // with `ChangeStream` polling and resyncs via `sync_mutex()`.
  [[nodiscard]] Status CompactAndCheckpoint(
      uint64_t compact_ts, bool advance_min_visible_snapshot,
      std::shared_ptr<SpatialSegment> prebuilt_exact_segment = nullptr);

  // --- SidecarResidency & Lifecycle Hooks ----------------------------------

  // Evicts in-memory buffers ONLY if `!IsDirty()` and `delta_.Empty()`,
  // releasing tracked `SPATIAL_INDEX` bytes cleanly.
  [[nodiscard]] bool EvictIfClean() noexcept;
  [[nodiscard]] bool TryEvictIfClean(uint64_t expected_epoch) noexcept;
  // Uniform CRTP adapter delegating to `TryEvictIfClean(expected_epoch)`.
  [[nodiscard]] bool TryEvictFromMemory(uint64_t expected_epoch) noexcept {
    return TryEvictIfClean(expected_epoch);
  }

  // Single-flight reload ownership (`EVICTED -> RELOADING`).
  [[nodiscard]] bool BeginReload(
      uint64_t* reload_epoch_out = nullptr) noexcept;
  // Uniform CRTP adapter delegating to `BeginReload(reload_epoch_out)`.
  [[nodiscard]] bool TryBeginReload(
      uint64_t* reload_epoch_out = nullptr) noexcept {
    return BeginReload(reload_epoch_out);
  }

  void AbortReloadToEvicted(uint64_t reload_epoch, uint64_t backoff_ns,
                            std::string err = {}) noexcept;

  // Atomically installs a reloaded segment, replayed delta store, and
  // Dekker-fenced `ChangeStream` subscription under `sync_mu_ -> mu_`.
  // Releases newly reserved bytes and closes `new_sub` if rejected.
  [[nodiscard]] bool FinishReload(
      uint64_t reload_epoch, std::shared_ptr<const SpatialSegment> new_segment,
      SpatialDeltaStore new_delta, uint64_t new_applied_ts,
      uint64_t new_visible_ts, uint64_t new_gen, uint64_t new_segment_bytes,
      uint64_t new_delta_bytes, ChangeStream::Subscription new_sub,
      uint64_t new_min_visible_snapshot_ts);

  // Resync lifecycle (`READY | EVICTED -> RESYNCING -> READY | EVICTED`):
  // Callers MUST hold `sync_mutex()` across `MarkResyncing` through
  // `FinishResync` / `AbortResyncToEvicted` to serialize `active_gen_`
  // progression, `.rtree` / `manifest.bin` persistence, and `sub_` replacement
  // against concurrent compaction and `ChangeStream` polling.

  // Transitions `READY | EVICTED -> RESYNCING` and wakes waiters.
  // Caller MUST hold `sync_mutex()`.
  [[nodiscard]] bool MarkResyncing(
      uint64_t* resync_epoch_out = nullptr) noexcept;

  // Releases resident segment and delta buffers while `RESYNCING` so the
  // caller can reserve replacement memory without double-counting stale
  // bytes. Caller MUST hold `sync_mutex()`.
  void ReleaseResidentForResync() noexcept;

  // Aborts an active resync back to `EVICTED`, closing `sub_` and clearing any
  // resident state under `mu_`. Caller MUST hold `sync_mutex()`.
  void AbortResyncToEvicted(uint64_t resync_epoch) noexcept;

  // Atomically installs a freshly rebuilt segment after `RESYNC_REQUIRED` iff
  // `!dropping_` and `residency_gate_.CompleteResync(resync_epoch)` succeeds,
  // clearing delta state and updating `RootMemoryPool::SPATIAL_INDEX`. Caller
  // MUST hold `sync_mutex()`. Releases newly reserved bytes and closes
  // `new_sub` on rejection.
  [[nodiscard]] bool FinishResync(
      uint64_t resync_epoch, std::shared_ptr<const SpatialSegment> new_segment,
      uint64_t new_applied_ts, uint64_t new_gen, uint64_t new_tracked_bytes,
      ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts);

  // Permanently marks this index `DROPPING`, closes its subscription, wakes
  // waiters, and releases all tracked `SPATIAL_INDEX` memory.
  void MarkDropping() noexcept;
  // Uniform CRTP adapter delegating to `MarkDropping()`.
  void MarkDroppingAndClose() noexcept { MarkDropping(); }

  // Updates the monotonic LRU last-access timestamp.
  void TouchAccess() const noexcept;

  // Refreshes cached table schema & column slot after non-destructive DDL.
  void RefreshTable(std::shared_ptr<const TableCatalogEntry> table,
                    uint32_t new_col_idx);

  [[nodiscard]] std::mutex& sync_mutex() noexcept { return sync_mu_; }
  [[nodiscard]] ChangeStream::Subscription& subscription() noexcept {
    return sub_;
  }

  // Produces one 19-column row for `pg_catalog.rocksql_spatial_indexes`.
  [[nodiscard]] SpatialIndexTelemetryRow BuildTelemetryRow(
      uint64_t current_global_ts) const;

  [[nodiscard]] static uint64_t SteadyNowNs() noexcept;

 private:
  void ReleaseTrackedBytesLocked(uint64_t bytes) noexcept;
  void ClearResidentStateLocked() noexcept;
  void EvictSelfUnderLockLocked() noexcept;
  void InstallSegmentLocked(std::shared_ptr<const SpatialSegment> new_segment,
                            SpatialDeltaStore new_delta,
                            uint64_t new_applied_ts, uint64_t new_visible_ts,
                            uint64_t new_gen, uint64_t new_segment_bytes,
                            uint64_t new_delta_bytes,
                            ChangeStream::Subscription new_sub,
                            uint64_t new_min_visible_snapshot_ts) noexcept;
  void NotifyWaiters() noexcept;

  const uint32_t table_id_ = 0;
  const uint32_t index_id_ = 0;
  const uint64_t artifact_id_ = 0;
  const SpatialIndexSpec spec_;
  const std::string schema_name_;
  const std::string table_name_;
  const std::string index_name_;
  const std::filesystem::path artifact_dir_;
  RootMemoryPool* const memory_pool_ = nullptr;

  std::atomic<bool> dropping_{false};
  mutable SidecarResidencyGate residency_gate_;

  std::atomic<uint64_t> visible_ts_{0};
  std::atomic<uint64_t> applied_ts_{0};
  std::atomic<uint64_t> active_gen_{0};
  std::atomic<uint64_t> min_visible_snapshot_ts_{0};
  std::atomic<uint64_t> compaction_count_{0};
  std::atomic<uint64_t> tracked_bytes_{0};

  // Protects `table_`, `col_idx_`, `full_schema_`, `segment_`, `delta_`,
  // cached telemetry counts, and tracked byte breakdown. Never held across disk
  // I/O or STR-Tree construction.
  mutable std::shared_mutex mu_;
  std::shared_ptr<const TableCatalogEntry> table_;
  uint32_t col_idx_ = 0;
  std::vector<LogicalType> full_schema_;
  std::shared_ptr<const SpatialSegment> segment_;
  SpatialDeltaStore delta_;
  uint64_t tracked_segment_bytes_ = 0;
  uint64_t tracked_delta_bytes_ = 0;

  // Last-known segment stats preserved for telemetry while `EVICTED`.
  uint64_t last_item_count_ = 0;
  uint64_t last_empty_count_ = 0;
  int32_t last_uniform_srid_ = 0;

  // Serializes `ChangeStream` polling, delta replay, and compaction per index.
  std::mutex sync_mu_;
  ChangeStream::Subscription sub_;

  // Leaf mutex + CV solely for `WaitForVisibleTs` wakeups.
  mutable std::mutex wait_mu_;
  std::condition_variable wait_cv_;
};

}  // namespace rocksql
