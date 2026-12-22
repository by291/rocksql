#pragma once

// =============================================================================
// columnar/columnar_replica.hpp — Live Per-Table PAX Columnar Replica Runtime
// =============================================================================
//
// Encapsulates the runtime state of one active per-table native PAX columnar
// replica:
//   - Immutable `ReplicaSnapshot` pinned via `std::shared_ptr<const>` for the
//     entire lifetime of every `ColumnarScanSession`.
//   - `LiveSegment` RAII file-unlink lifecycle: obsolete `.pax` / `.del` files
//     retired by compaction, `TRUNCATE`, or `RESYNC_REQUIRED` are marked
//     `unlink_on_destroy` and physically removed ONLY when the last active
//     `ReplicaSnapshot` referencing them drops to refcount 0.
//   - Per-replica `ChangeStream::Subscription`, `DeltaStore`, `SegmentDeleteMap`
//     updates, flush-to-PAX, snapshot rebuild, and cooperative compaction.
//
// Lock Hierarchy Invariant:
//   `mutate_mu_` -> `snapshot_mu_` (strictly one direction).
//   `snapshot_mu_` is a pure leaf mutex never held across disk I/O or
//   `ChangeStream` calls; readers only acquire `snapshot_mu_` briefly to copy
//   the active `std::shared_ptr<const ReplicaSnapshot>` or wait on
//   `visible_ts_cv_`.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/columnar_manifest.hpp"
#include "columnar/delta_store.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/segment_delete_map.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "runtime/memory_pool.hpp"
#include "sidecar/artifact_io_gate.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class CooperativeScheduler;
class SessionActivity;
class StorageAccess;

// Live immutable `.pax` segment paired with its timestamped `SegmentDeleteMap`.
// When retired by compaction, `TRUNCATE`, or `RESYNC_REQUIRED`, setting
// `unlink_on_destroy = true` defers physical file deletion until the final
// `ReplicaSnapshot` referencing this segment is destroyed.
struct LiveSegment {
  uint64_t segment_id = 0;
  std::string pax_filename;
  std::string del_filename;
  std::string pax_path;
  std::string del_path;

  std::shared_ptr<PaxSegmentReader> reader;
  std::shared_ptr<SegmentDeleteMap> delete_map;

  uint64_t row_count = 0;
  uint64_t file_size_bytes = 0;
  uint64_t uncompressed_bytes = 0;
  uint64_t min_commit_ts = 0;
  uint64_t max_commit_ts = 0;

  std::atomic<bool> unlink_on_destroy{false};

  ~LiveSegment() noexcept;
};

// Immutable point-in-time view of a replica's active segments and `DeltaStore`,
// pinned by `ColumnarScanSession` for zero-lock parallel RowGroup execution.
struct ReplicaSnapshot {
  uint64_t replica_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  ColumnarStorageOptions options;
  std::vector<std::shared_ptr<LiveSegment>> segments;
  std::shared_ptr<DeltaStore> delta_store;
  uint64_t visible_ts = 0;
  uint64_t applied_ts = 0;
  uint64_t generation = 0;
  // Minimum MVCC `read_ts` safely servable by this snapshot. Advanced to
  // `ev.commit_ts` on `ChangeOp::TRUNCATE` and to `snapshot_ts` on full
  // `RESYNC_REQUIRED` storage rebuilds so older historical `REPEATABLE READ` /
  // `SERIALIZABLE` transactions fall back cleanly to `RowStoreScanSession`.
  uint64_t min_visible_snapshot_ts = 0;
};

// Computes the sum of uncompressed Mini-Block payload bytes recorded in a
// `.pax` segment footer (used for compression-ratio telemetry).
[[nodiscard]] uint64_t ComputeSegmentUncompressedBytes(
    const PaxSegmentFooter& footer) noexcept;

// Formats canonical segment and delete-map filenames (`seg_<id>.pax`,
// `seg_<id>.del`).
[[nodiscard]] std::string FormatPaxFilename(uint64_t segment_id);
[[nodiscard]] std::string FormatDelFilename(uint64_t segment_id);

class ColumnarReplica {
 public:
  ColumnarReplica(ColumnarReplicaRuntime runtime, uint32_t table_id,
                  uint32_t storage_id, std::string schema_name,
                  std::string table_name, std::string replica_dir,
                  ColumnarStorageOptions options,
                  std::vector<std::shared_ptr<LiveSegment>> initial_segments,
                  std::shared_ptr<DeltaStore> initial_delta,
                  uint64_t applied_ts, uint64_t visible_ts,
                  uint64_t next_segment_id, uint64_t generation,
                  ChangeStream::Subscription sub, RootMemoryPool* memory_pool,
                  const std::atomic<bool>* enable_ts_codecs = nullptr,
                  std::shared_ptr<ArtifactIoGate> io_gate = nullptr);

  ~ColumnarReplica() noexcept;

  ColumnarReplica(const ColumnarReplica&) = delete;
  ColumnarReplica& operator=(const ColumnarReplica&) = delete;
  ColumnarReplica(ColumnarReplica&&) = delete;
  ColumnarReplica& operator=(ColumnarReplica&&) = delete;

  // --- Lock-Free Identity & Lifecycle Accessors -----------------------------

  [[nodiscard]] uint64_t replica_id() const noexcept { return replica_id_; }
  [[nodiscard]] uint32_t table_id() const noexcept { return table_id_; }
  [[nodiscard]] uint32_t storage_id() const noexcept { return storage_id_; }
  [[nodiscard]] const std::string& replica_dir() const noexcept {
    return replica_dir_;
  }
  [[nodiscard]] const ColumnarStorageOptions& options() const noexcept {
    return options_;
  }
  [[nodiscard]] ColumnarReplicaState state() const noexcept {
    return state_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_resyncing() const noexcept {
    return resyncing_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsReadyForScan() const noexcept {
    return state_.load(std::memory_order_acquire) ==
               ColumnarReplicaState::READY &&
           !resyncing_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t visible_ts() const noexcept {
    return visible_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t applied_ts() const noexcept {
    return applied_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t compaction_count() const noexcept {
    return compaction_count_.load(std::memory_order_acquire);
  }

  // --- Snapshot Pinning & Bounded Catch-Up Wait -----------------------------

  // Atomically pins the current immutable `ReplicaSnapshot`.
  [[nodiscard]] std::shared_ptr<const ReplicaSnapshot> PinSnapshot() const;

  // Waits up to `timeout_ms` (under `ScopedBlockingWait`) for `visible_ts() >=
  // target_ts` while remaining `READY` and not resyncing. Returns `true` if
  // caught up, `false` on timeout / dropping / resyncing, or an error `Status`
  // if cancelled via `activity` or `cancel_flag`.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr) const;

  // Transitions replica to `DROPPING` and wakes all `WaitForVisibleTs` callers.
  void MarkDropping() noexcept;

  // Marks or clears transient `RESYNCING` state and notifies waiters.
  void SetResyncing(bool resyncing) noexcept;

  // Overrides replica lifecycle state (strictly for white-box unit tests).
  void SetStateForTest(ColumnarReplicaState state) noexcept {
    state_.store(state, std::memory_order_release);
    { std::lock_guard<std::mutex> lock(snapshot_mu_); }
    visible_ts_cv_.notify_all();
  }

  // Attaches a pre-drained `ChangeStream::Subscription` directly onto this
  // replica under `mutate_mu_` (used by `ColumnarManager::ActivatePrebuiltReplica`
  // so `next_segment_id_`, `min_visible_snapshot_ts_`, and `structural_epoch_`
  // are preserved verbatim without reconstructing the replica).
  void AttachChangeSubscription(ChangeStream::Subscription sub) noexcept;

  // Unsubscribes this replica's `ChangeStream::Subscription` under `mutate_mu_`
  // and releases pinned segment/delta handles during shutdown.
  void StopAndDetach() noexcept;

  // --- Serialized Mutation, Flush, Rebuild & Compaction ---------------------

  // Acquires `mutate_mu_` and polls `change_stream` non-blockingly, applying
  // `PUT`/`DELETE`/`TRUNCATE` events, triggering full rebuild on
  // `RESYNC_REQUIRED`, advancing `visible_ts_` cleanly when no newer table
  // writes exist, and auto-flushing `DeltaStore` when thresholds are exceeded.
  [[nodiscard]] Status SyncFromChangeStream(
      ChangeStream* change_stream, StorageAccess* storage,
      const std::shared_ptr<const TableCatalogEntry>& table,
      const std::function<uint64_t()>& sample_current_ts,
      const std::function<bool(uint64_t)>& has_table_writes_after,
      uint64_t delta_flush_bytes, const std::atomic<bool>* stop_flag = nullptr);

  // Applies a single `ChangeEvent` directly and advances `visible_ts_`
  // immediately. Strictly for offline pre-registration callers (startup tail
  // replay, prebuilt activation) and unit tests; live `SyncFromChangeStream()`
  // always applies whole batches atomically via `ApplyEvents()`. Caller does
  // NOT hold `mutate_mu_`.
  [[nodiscard]] Status ApplySingleEvent(const ChangeEvent& ev);

  // Advances `visible_ts_` monotonically to at least `new_visible_ts` and wakes
  // waiting scan sessions.
  void AdvanceVisibleTs(uint64_t new_visible_ts);

  // Flushes buffered `DeltaStore` puts to a new immutable `.pax` segment,
  // persists all dirty `.del` maps, writes atomic `manifest.pb` with
  // `applied_ts = visible_ts_`, and atomically swaps in a fresh `DeltaStore`
  // (leaving the previous `DeltaStore` intact for any pinned older readers).
  [[nodiscard]] Status FlushDelta(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const StorageAccess* storage = nullptr);

  // Rebuilds this replica's `.pax` segments cleanly from live RocksDB `cf_data`
  // at `snapshot_ts`, writes atomic `manifest.pb`, retires old segments via
  // `unlink_on_destroy`, and swaps the active `ReplicaSnapshot`.
  [[nodiscard]] Status RebuildFromStorage(
      const std::shared_ptr<const TableCatalogEntry>& table,
      StorageAccess* storage, uint64_t snapshot_ts,
      const std::atomic<bool>* stop_flag = nullptr);

  // Returns true iff this replica meets compaction thresholds (`segment_count >=
  // min_segments`, reclaimable deleted rows at `<= safe_gc_ts` reach
  // `delete_ratio_threshold`, or any active segment is unsorted / sorted by a
  // stale `columnar_order_by` relative to `live_options`).
  [[nodiscard]] bool IsCompactionEligible(
      uint64_t safe_gc_ts, uint32_t min_segments, double delete_ratio_threshold,
      const ColumnarStorageOptions* live_options = nullptr) const;

  // Cooperatively merges current `.pax` segments into one clean segment
  // (physically purging deleted rows strictly where `delete_ts <= safe_gc_ts`
  // while preserving rows with `delete_ts > safe_gc_ts` for active historical
  // snapshots). Compaction I/O and cooperative scheduler yields execute
  // strictly OUTSIDE `mutate_mu_` so concurrent `ReplicaSyncWorker` updates,
  // `SegmentDeleteMap` mutations, and flushes proceed unobstructed; concurrent
  // deletes arriving during compaction are carried over atomically before
  // publishing the new `ReplicaSnapshot`, and concurrent `ADD/DROP COLUMN`
  // schema evolutions (`schema_version` change) or `TRUNCATE`/`RESYNC` races
  // abort cleanly.
  [[nodiscard]] Status Compact(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const std::function<std::shared_ptr<const TableCatalogEntry>()>&
          fetch_latest_table,
      uint64_t safe_gc_ts, uint32_t min_segments, double delete_ratio_threshold,
      bool force, CooperativeScheduler* scheduler = nullptr,
      const std::atomic<bool>* stop_flag = nullptr,
      const std::function<void()>& after_phase2_hook_for_test = nullptr);

  // Produces one telemetry row for `pg_catalog.rocksql_columnar_replicas`.
  [[nodiscard]] ColumnarReplicaTelemetryRow BuildTelemetryRow(
      uint64_t current_db_ts,
      const std::shared_ptr<const TableCatalogEntry>& latest_table =
          nullptr) const;

  // Static helper building clean `.pax` segment(s) from a RocksDB `cf_data`
  // snapshot at `snapshot_ts` into `replica_dir`, writing atomic `manifest.pb`,
  // and returning the opened `LiveSegment` vector. Optional `scheduler` and
  // `cancel_check` enable cooperative `L2_OLAP` yielding and statement
  // cancellation during online `ALTER TABLE` backfill.
  [[nodiscard]] static Result<std::vector<std::shared_ptr<LiveSegment>>>
  BuildSnapshotSegmentsToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      StorageAccess* storage, const std::string& replica_dir,
      uint64_t replica_id, uint64_t snapshot_ts, uint64_t* next_segment_id_io,
      uint64_t generation, RootMemoryPool* memory_pool,
      const std::atomic<bool>* stop_flag = nullptr,
      CooperativeScheduler* scheduler = nullptr,
      const std::function<Status()>& cancel_check = nullptr,
      bool enable_ts_codecs = true);

 private:
  [[nodiscard]] Status ApplyEventLocked(const ChangeEvent& ev);
  [[nodiscard]] Status FlushDeltaLocked(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t flush_applied_ts, const StorageAccess* storage = nullptr);
  [[nodiscard]] Status RebuildFromStorageLocked(
      const std::shared_ptr<const TableCatalogEntry>& table,
      StorageAccess* storage, uint64_t snapshot_ts,
      const std::atomic<bool>* stop_flag);
  [[nodiscard]] ColumnarManifest BuildManifestFromSegmentsLocked(
      const std::vector<std::shared_ptr<LiveSegment>>& segments,
      uint64_t new_applied_ts, uint64_t new_generation) const;
  void PublishSnapshotLocked(std::vector<std::shared_ptr<LiveSegment>> segments,
                             std::shared_ptr<DeltaStore> delta_store,
                             uint64_t new_visible_ts, uint64_t new_applied_ts,
                             uint64_t new_generation);
  void AdvanceVisibleTsLocked(uint64_t new_visible_ts);

  [[nodiscard]] bool IsTsCodecsEnabled() const noexcept {
    return (enable_ts_codecs_ == nullptr)
               ? true
               : enable_ts_codecs_->load(std::memory_order_relaxed);
  }

  const uint64_t replica_id_;
  const uint32_t table_id_;
  const uint32_t storage_id_;
  const std::string schema_name_;
  const std::string table_name_;
  const std::string replica_dir_;
  const ColumnarStorageOptions options_;
  RootMemoryPool* memory_pool_ = nullptr;
  const std::atomic<bool>* enable_ts_codecs_ = nullptr;
  std::shared_ptr<ArtifactIoGate> io_gate_;

  std::atomic<ColumnarReplicaState> state_{ColumnarReplicaState::READY};
  std::atomic<bool> resyncing_{false};
  std::atomic<uint64_t> visible_ts_{0};
  std::atomic<uint64_t> applied_ts_{0};
  std::atomic<uint64_t> compaction_count_{0};

  // Serializes all stream polling, delta mutations, flushes, rebuilds, and
  // compaction commit phases for this replica. Lock order: `mutate_mu_ ->
  // snapshot_mu_`. Compaction I/O runs strictly OUTSIDE `mutate_mu_`.
  mutable std::mutex mutate_mu_;
  ChangeStream::Subscription sub_;
  uint64_t next_segment_id_ = 1;
  uint64_t generation_ = 0;
  uint64_t min_visible_snapshot_ts_ = 0;
  uint64_t structural_epoch_ = 0;
  bool compacting_ = false;

  // Leaf mutex guarding `current_snapshot_` and `visible_ts_cv_`.
  mutable std::mutex snapshot_mu_;
  mutable std::condition_variable visible_ts_cv_;
  std::shared_ptr<const ReplicaSnapshot> current_snapshot_;
};

}  // namespace rocksql
