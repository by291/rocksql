#pragma once

// =============================================================================
// vector_index/vector_index_manager.hpp — Per-Database HNSW Vector Index Mgr
// =============================================================================
//
// Mirrors `ColumnarManager` for persistent multi-version HNSW vector indexes:
//   - Registry (`index_id -> std::shared_ptr<VectorIndex>`) with O(1) lookup
//   - Cooperative `VectorSyncWorker` scheduled on `CooperativeScheduler` at
//     `WorkloadTier::L1_INTERACTIVE` consuming `TxnManager::change_stream()`
//   - Bounded `WaitForVisibleTs` catch-up with `ScopedBlockingWait` and
//     cancellation checks
//   - Online non-blocking `CREATE INDEX ... USING hnsw` pre-build
//     (`PrebuildIndexSnapshotToDir`) + post-commit activation
//     (`ActivatePrebuiltIndex`) with `RootMemoryPool::VECTOR_INDEX` sub-cap
//     enforcement and LRU eviction of clean cold indexes
//   - Zero-WAL startup recovery (`RecoverOnOpen`) using `manifest.bin` +
//     `graph_<gen>.hnsw` + `StorageAccess::ForEachRawDataDeltaInRange`
//   - Cooperative `L2_OLAP` background compaction (`CompactEligibleIndexes`)
//     physically purging deleted nodes strictly where `delete_ts <= safe_gc_ts`
//   - `MinDurableAppliedTs()` for MVCC GC watermark coordination and
//     `GetTelemetryRows()` for `pg_catalog.rocksql_vector_indexes`.
//
// Layer Boundary Invariant:
//   Depends strictly on `common/`, `storage/storage_access.hpp`,
//   `storage/key_codec.hpp`, `txn/change_stream.hpp`, `txn/txn_manager.hpp`,
//   and `catalog/` (zero `execution/`, `optimizer/`, `parser/`, `binder/`,
//   `ddl/`, `server/`, `storage/rocks_engine.hpp`, or `<rocksdb/...>`).
// =============================================================================

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "runtime/sidecar_sync_driver.hpp"
#include "sidecar/sidecar_engine.hpp"
#include "txn/change_stream.hpp"
#include "vector_index/vector_index.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
class SessionActivity;
class StorageAccess;
class TxnManager;

struct VectorIndexManagerConfig {
  // Fold `VectorDeltaStore` into a compacted `.hnsw` checkpoint once a vector
  // index accumulates at least this many post-checkpoint delta versions.
  size_t delta_merge_threshold = 2048;

  // Trigger background compaction once deleted nodes (`delete_ts <= safe_gc_ts`)
  // reach this fraction of total graph nodes.
  double compaction_delete_ratio_threshold = 0.20;
};

class VectorIndexManager final : public SidecarEngine {
 public:
  VectorIndexManager(StorageAccess* storage, TxnManager* txn_mgr,
                     Catalog* catalog, RootMemoryPool* memory_pool,
                     CooperativeScheduler* scheduler,
                     VectorIndexManagerConfig config = {});

  ~VectorIndexManager() noexcept override;

  VectorIndexManager(const VectorIndexManager&) = delete;
  VectorIndexManager& operator=(const VectorIndexManager&) = delete;
  VectorIndexManager(VectorIndexManager&&) = delete;
  VectorIndexManager& operator=(VectorIndexManager&&) = delete;

  // --- SidecarEngine Interface ---------------------------------------------

  [[nodiscard]] SidecarKind kind() const noexcept override {
    return SidecarKind::VECTOR_INDEX;
  }

  // --- Directory Paths -----------------------------------------------------

  // Returns `<data_dir>/vector_index`.
  [[nodiscard]] std::filesystem::path VectorRootDir() const;

  // Returns `<data_dir>/vector_index/v_<artifact_id>`.
  [[nodiscard]] std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const override;

  // --- Startup Recovery & Shutdown -----------------------------------------

  // Performs Zero-WAL startup recovery:
  //   1. Removes stray `.tmp*` files and unowned `v_<id>` directories under
  //      `<data_dir>/vector_index/`.
  //   2. For every committed HNSW index in `Catalog`: subscribes `ChangeStream`
  //      strictly BEFORE sampling `recovered_ts` (Dekker fence), loads and
  //      verifies `manifest.bin` + `graph_<gen>.hnsw`, replays `(applied_ts,
  //      recovered_ts]` via `ForEachRawDataDeltaInRange` when `applied_ts + 1
  //      >= FullHistoryTsLow()`, or rebuilds cleanly from live RocksDB
  //      snapshot at `recovered_ts` otherwise.
  [[nodiscard]] Status RecoverOnOpen() override;

  // Halts new cooperative sync/compaction scheduling, waits for any in-flight
  // background tasks, unsubscribes all live indexes, and releases tracked
  // `VECTOR_INDEX` bytes cleanly. Idempotent.
  void Stop() noexcept override;

  // --- Registry & Online DDL Lifecycle Hooks -------------------------------

  [[nodiscard]] std::shared_ptr<VectorIndex> GetIndex(uint32_t index_id) const;

  [[nodiscard]] size_t ActiveCount() const noexcept override {
    return active_index_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] size_t ActiveIndexCount() const noexcept {
    return ActiveCount();
  }

  // Applies all post-commit `VECTOR_INDEX` DDL transitions from one committed
  // transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                         uint64_t commit_ts) override;

  // Pre-builds `graph_1.hnsw` + atomic `manifest.bin` (`applied_ts =
  // snapshot_ts`) into `<data_dir>/vector_index/v_<artifact_id>/` from a
  // committed RocksDB snapshot at `snapshot_ts` for online non-blocking
  // `CREATE INDEX ... USING hnsw`. Enforces `RootMemoryPool::VECTOR_INDEX`
  // sub-cap (LRU-evicting clean cold indexes before failing with `53200
  // OUT_OF_MEMORY`) and removes partial staging files on error/cancellation.
  [[nodiscard]] Status PrebuildIndexSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = {}) override;

  // Activates an HNSW index whose initial snapshot was pre-built into
  // `v_<artifact_id>/`, draining `(backfill_read_ts, commit_ts]` from
  // `pre_backfill_sub` (falling back to `ForEachRawDataDeltaInRange` on
  // `RESYNC_REQUIRED`).
  [[nodiscard]] Status ActivatePrebuiltIndex(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  // Dispatches post-commit activation for a prebuilt HNSW index, falling back
  // to `OnTableCommitted()` on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr) override;

  // Refreshes or re-initializes HNSW indexes attached to `table` after
  // `TRUNCATE TABLE`, O(1) `DROP COLUMN`, instant `ALTER TABLE`, or full-table
  // rewrite commits (rotating to any newly allocated `artifact_id`s and
  // detaching retired ones). When `commit_ts > 0`, surviving metadata-only DDL
  // indexes also sync any same-transaction DML and advance `visible_ts` past
  // `commit_ts` so immediate ANN queries never stall on `TableWriteTsTracker`.
  [[nodiscard]] Status OnTableCommitted(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t commit_ts = 0);

  // Detaches and closes a dropped HNSW index without unlinking its on-disk
  // directory (which is deferred to `ReclaimRetiredArtifactDir` via
  // `DeferredDropQueue` once `oldest_active_read_ts >= drop_ts`).
  void OnIndexDropped(uint32_t index_id);

  // Detaches all HNSW indexes belonging to a dropped table.
  void OnTableDropped(uint32_t table_id);

  // Physically removes `<data_dir>/vector_index/v_<artifact_id>/` once
  // `DeferredDropQueue::Reclaim` confirms all older snapshots have finished.
  void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept override;

  void ReclaimRetiredArtifactDir(uint64_t artifact_id) noexcept {
    ReclaimRetiredArtifact(artifact_id);
  }

  // --- Cooperative Async Sync, Catch-Up & Compaction -----------------------

  // Coalesced, non-blocking wake-up scheduling an `L1_INTERACTIVE` sync pass.
  void WakeSync() noexcept override;

  // Synchronously polls `ChangeStream` and updates every active vector index.
  [[nodiscard]] Status SyncAllNow();

  // Synchronously polls `ChangeStream` and updates one specific vector index.
  [[nodiscard]] Status SyncIndexNow(uint32_t index_id);

  // Wakes `VectorSyncWorker` and waits up to `timeout_ms` for `index_id`
  // (`expected_artifact_id`) to reach `visible_ts() >= target_ts`.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
      uint64_t timeout_ms, const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // Compacts and checkpoints all active indexes meeting delta/tombstone
  // thresholds. When `schedule_async` is true and a `CooperativeScheduler` is
  // attached, schedules one coalesced `L2_OLAP` background task.
  [[nodiscard]] Status CompactEligible(uint64_t safe_gc_ts,
                                       bool schedule_async = false) override;

  [[nodiscard]] Status CompactEligibleIndexes(uint64_t safe_gc_ts,
                                              bool schedule_async = false) {
    return CompactEligible(safe_gc_ts, schedule_async);
  }

  // Compacts and checkpoints one specific index (`force = true` bypasses
  // delta/delete-ratio thresholds).
  [[nodiscard]] Status CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                    bool force = false);

  // Syncs and durably checkpoints every active vector index (used by `VACUUM`,
  // shutdown, and tests).
  [[nodiscard]] Status FlushAll() override;

  [[nodiscard]] Status FlushAllIndexes() { return FlushAll(); }

  // --- Watermark & Telemetry -----------------------------------------------

  // Returns the minimum durable `applied_ts` across all active `READY`
  // vector indexes, or `UINT64_MAX` when none exist.
  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept override;

  // Returns deterministic `index_id`-sorted rows backing
  // `pg_catalog.rocksql_vector_indexes`.
  [[nodiscard]] std::vector<VectorIndexTelemetryRow> GetTelemetryRows() const;

 private:
  [[nodiscard]] std::vector<std::shared_ptr<VectorIndex>> SnapshotAllIndexes()
      const;
  [[nodiscard]] Result<HnswGraph> BuildGraphFromSnapshot(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      uint16_t dim, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check) const;
  [[nodiscard]] Status ReplayDeltaTailIntoIndex(
      const std::shared_ptr<VectorIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts) const;
  [[nodiscard]] Status ReplayDeltaTailIntoDeltaStore(
      const std::shared_ptr<VectorIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint32_t col_idx,
      uint64_t min_ts, uint64_t max_ts, VectorDeltaStore* out_delta) const;
  [[nodiscard]] Status SyncOneIndex(const std::shared_ptr<VectorIndex>& idx);
  [[nodiscard]] Status RebuildIndexFromCurrentSnapshot(
      const std::shared_ptr<VectorIndex>& idx);
  void TriggerReloadIfEvicted(const std::shared_ptr<VectorIndex>& idx);
  void ReloadOneIndex(const std::shared_ptr<VectorIndex>& idx);
  [[nodiscard]] bool TryReserveWithLruEviction(uint64_t bytes,
                                               uint32_t exclude_index_id);
  void RegisterIndex(std::shared_ptr<VectorIndex> idx);

  StorageAccess* storage_ = nullptr;
  TxnManager* txn_mgr_ = nullptr;
  Catalog* catalog_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  CooperativeScheduler* scheduler_ = nullptr;
  VectorIndexManagerConfig config_;

  mutable std::shared_mutex registry_mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<VectorIndex>> indexes_;
  std::atomic<size_t> active_index_count_{0};

  static constexpr uint64_t kSyncFairKey = 0x56454353594E4301ULL;  // "VECSYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x564543434D504301ULL;  // "VECCMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x56454352454C4401ULL;  // "VECRELD1"

  // Declared last so background sync/compaction/reload tasks always drain
  // before any manager registry or service pointers tear down.
  SidecarSyncDriver sync_driver_;
};

}  // namespace rocksql
