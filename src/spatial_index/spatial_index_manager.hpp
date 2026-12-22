#pragma once

// =============================================================================
// spatial_index/spatial_index_manager.hpp — Per-Database STR-Tree Sidecar Mgr
// =============================================================================
//
// Coordinates all persistent native STR-Tree spatial indexes (`USING gist`)
// within one RockSQL `Database` instance:
//   - Implements `SidecarEngine` (`SidecarKind::SPATIAL_INDEX`) so
//     `SidecarCoordinator` drives startup recovery, shutdown, post-commit DDL
//     fan-out, `VACUUM` flushes, background compaction, MVCC GC watermark
//     reporting, and `DeferredDropQueue` physical reclamation uniformly.
//   - Reuses `SidecarSyncDriver` for coalesced cooperative `ChangeStream` sync
//     (`L1_INTERACTIVE`) and background STR-Tree compaction (`L2_OLAP`).
//   - Reuses `SelectLruEvictionVictims` and epoch-checked
//     `SpatialIndex::TryEvictIfClean(expected_epoch)` to enforce
//     `RootMemoryPool::SPATIAL_INDEX` with zero stale-eviction races.
//   - Reuses `atomic_file::{SweepOrphanPrefixDirs, SweepTempFiles}` for
//     crash-safe startup orphan cleanup (retaining both live catalog artifacts
//     and pending `DeferredDropQueue` artifacts).
//   - Shares one `BuildSegmentFromRocksSnapshot()` builder across online
//     backfill (`PrebuildIndexSnapshotToDir`), startup recovery, `RESYNC_REQUIRED`
//     rebuilds, and exact RocksDB-snapshot compaction rebuilds.
//
// Lock Hierarchy (strictly enforced):
//   Never hold `registry_mu_` across disk I/O,
//   `StorageAccess::ForEachRawDataDeltaInRange`, `SpatialIndex::sync_mutex()`,
//   `SpatialIndex::MarkDropping()`, `ScopedBlockingWait`, or
//   `CooperativeScheduler::Schedule`.
//
// Layer Boundary Invariant (Rule 3k):
//   Depends strictly on `common/`, `runtime/`, `storage/{storage_access,
//   key_codec,row_codec}.hpp`, `txn/{change_stream,txn_manager}.hpp`,
//   `catalog/`, and `spatial_index/`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <span>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "runtime/sidecar_sync_driver.hpp"
#include "sidecar/sidecar_engine.hpp"
#include "spatial_index/spatial_index.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
class SessionActivity;
class StorageAccess;
class TxnManager;

struct SpatialIndexManagerConfig {
  // Fold `SpatialDeltaStore` into a compacted `.rtree` checkpoint once a
  // spatial index accumulates at least this many post-checkpoint delta versions.
  size_t delta_merge_threshold = 4096;

  // Trigger background STR-Tree compaction once dirty PKs reach this fraction of
  // base segment items.
  double compaction_dirty_ratio_threshold = 0.20;
};

class SpatialIndexManager final : public SidecarEngine {
 public:
  SpatialIndexManager(StorageAccess* storage, TxnManager* txn_mgr,
                      Catalog* catalog, RootMemoryPool* memory_pool,
                      CooperativeScheduler* scheduler,
                      SpatialIndexManagerConfig config = {});

  ~SpatialIndexManager() noexcept override;

  SpatialIndexManager(const SpatialIndexManager&) = delete;
  SpatialIndexManager& operator=(const SpatialIndexManager&) = delete;
  SpatialIndexManager(SpatialIndexManager&&) = delete;
  SpatialIndexManager& operator=(SpatialIndexManager&&) = delete;

  // --- SidecarEngine Interface ---------------------------------------------

  [[nodiscard]] SidecarKind kind() const noexcept override {
    return SidecarKind::SPATIAL_INDEX;
  }

  // --- Directory Paths -----------------------------------------------------

  // Returns `<data_dir>/spatial_index`.
  [[nodiscard]] std::filesystem::path SpatialRootDir() const;

  // Returns `<data_dir>/spatial_index/si_<artifact_id>`.
  [[nodiscard]] std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const override;

  // --- Startup Recovery & Shutdown -----------------------------------------

  // Sweeps orphan `si_*` directories (retaining live catalog and pending
  // `DeferredDropQueue` artifacts) and stray `.tmp*` files, then recovers each
  // live spatial index via `manifest.bin` + `tree_<gen>.rtree` + Dekker-fenced
  // raw delta tail replay (falling back to live-snapshot rebuild on missing,
  // corrupt, ahead-of-WAL, or GC-pruned files).
  [[nodiscard]] Status RecoverOnOpen() override;

  // Halts background scheduling, drains in-flight tasks, unsubscribes all live
  // spatial indexes, and releases tracked `SPATIAL_INDEX` bytes cleanly.
  // Idempotent.
  void Stop() noexcept override;

  // --- Registry & Online DDL Lifecycle Hooks -------------------------------

  [[nodiscard]] std::shared_ptr<SpatialIndex> GetIndex(uint32_t index_id) const;

  [[nodiscard]] size_t ActiveCount() const noexcept override {
    return active_index_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] size_t ActiveIndexCount() const noexcept {
    return ActiveCount();
  }

  // Delivers post-commit `SPATIAL_INDEX` DDL transitions from one committed
  // transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                         uint64_t commit_ts) override;

  // Pre-builds `tree_1.rtree` + atomic `manifest.bin` into
  // `<data_dir>/spatial_index/si_<artifact_id>/` from a committed RocksDB
  // snapshot at `snapshot_ts` for online non-blocking `CREATE INDEX ... USING
  // gist`. Enforces `RootMemoryPool::SPATIAL_INDEX` sub-cap before
  // persisting (LRU-evicting clean cold indexes before returning `53200`).
  [[nodiscard]] Status PrebuildIndexSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = {}) override;

  // Activates a pre-built spatial index after DDL commit, draining concurrent
  // OLTP DML in `(backfill_read_ts, commit_ts]` from `pre_backfill_sub`
  // (falling back to Dekker-fenced `ForEachRawDataDeltaInRange` on overflow).
  [[nodiscard]] Status ActivatePrebuiltIndex(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  // Dispatches post-commit activation for a prebuilt spatial index, falling
  // back to `OnTableCommitted()` on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr) override;

  // Refreshes surviving spatial indexes (e.g., O(1) `ALTER TABLE
  // ADD/DROP/RENAME COLUMN`) or initializes newly rotated ones (`TRUNCATE
  // TABLE` / full-table rewrite). Advances `visible_ts` past `commit_ts` on
  // surviving indexes once same-txn DML is synced so immediate queries never
  // stall.
  [[nodiscard]] Status OnTableCommitted(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t commit_ts = 0);

  void OnIndexDropped(uint32_t index_id);
  void OnTableDropped(uint32_t table_id);

  // Physically removes `<data_dir>/spatial_index/si_<artifact_id>/` strictly
  // after `DeferredDropQueue::Reclaim` confirms all older snapshots finished.
  void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept override;

  // --- Cooperative Sync, Residency & Bounded Catch-Up ----------------------

  void WakeSync() noexcept override;
  [[nodiscard]] Status SyncAllNow();
  [[nodiscard]] Status SyncIndexNow(uint32_t index_id);

  // Ensures `index_id` (optionally matching `expected_artifact_id` when != 0)
  // is resident (`READY`), triggering single-flight cold reload if `EVICTED`
  // and waiting cooperatively up to `timeout_ms`.
  [[nodiscard]] Result<bool> EnsureResident(
      uint32_t index_id, uint64_t timeout_ms = 5000,
      uint64_t expected_artifact_id = 0,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // Wakes live sync (or triggers single-flight cold reload if `EVICTED`) and
  // waits up to `timeout_ms` for `index_id` (`expected_artifact_id`) to reach
  // `visible_ts() >= target_ts`.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
      uint64_t timeout_ms, const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // --- Compaction, Flush, Watermark & Telemetry ----------------------------

  [[nodiscard]] Status CompactEligible(uint64_t safe_gc_ts,
                                       bool schedule_async = false) override;

  // Compacts and checkpoints a single spatial index after syncing pending
  // `ChangeStream` deltas. `safe_gc_ts` is retained for uniform sidecar
  // signature parity and is intentionally unused because
  // `CompactOneIndexLocked` derives `compact_ts` directly from
  // `std::min(visible_ts(), OldestActiveReadTs())` (or `visible_ts()` when
  // `force == true`).
  [[nodiscard]] Status CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                    bool force = false);

  [[nodiscard]] Status FlushAll() override;

  // Returns the minimum durable `applied_ts` across all non-dropping,
  // non-`FAILED` spatial indexes (`READY`, `EVICTED`, `RELOADING`,
  // `RESYNCING`), or `UINT64_MAX` when none exist.
  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept override;

  // Returns deterministic `index_id`-sorted rows backing
  // `pg_catalog.rocksql_spatial_indexes`.
  [[nodiscard]] std::vector<SpatialIndexTelemetryRow> GetTelemetryRows() const;

 private:
  struct ArtifactIoGate;

  void RetireAndDrop(std::span<const std::shared_ptr<SpatialIndex>> dropped) noexcept;

  [[nodiscard]] bool FetchLiveTableAndEntry(
      uint32_t table_id, uint32_t index_id, uint64_t artifact_id,
      std::shared_ptr<const TableCatalogEntry>* table_out,
      const IndexCatalogEntry** entry_out,
      const SpatialIndexSpec** spec_out = nullptr) const;

  [[nodiscard]] uint64_t SubscribeWithDekkerTs(
      uint32_t table_id, ChangeStream::Subscription* sub_out) const;

  [[nodiscard]] Result<bool> AwaitIndexState(
      uint32_t index_id, uint64_t expected_artifact_id,
      bool require_exact_artifact, uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity, const std::atomic<bool>* cancel_flag);

  [[nodiscard]] std::vector<std::shared_ptr<SpatialIndex>> SnapshotAllIndexes()
      const;

  [[nodiscard]] Result<std::shared_ptr<SpatialSegment>>
  BuildSegmentFromRocksSnapshot(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      uint64_t snapshot_ts, const std::function<Status()>& cancel_check) const;

  [[nodiscard]] Result<std::shared_ptr<SpatialSegment>>
  BuildAndPersistNextGenSegment(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& entry, uint64_t snap_ts, uint64_t next_gen,
      uint64_t prev_gen_to_unlink, bool unlink_prev_now,
      uint64_t min_visible_snapshot_ts,
      const std::function<Status()>& cancel_check, bool* io_retired_out);

  [[nodiscard]] std::shared_ptr<SpatialIndex> ReserveAndCreateIndex(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      std::shared_ptr<const SpatialSegment> segment, uint64_t applied_ts,
      uint64_t active_gen, ChangeStream::Subscription sub,
      uint64_t min_vis_snap_ts, bool* reserved_out);

  [[nodiscard]] Status ReplayTableDeltaRange(
      const std::shared_ptr<SpatialIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts, bool abort_if_not_reloading,
      const std::function<Status(std::string_view logical_pk, uint64_t commit_ts,
                                 bool is_delete, std::string_view value)>&
          visitor) const;

  [[nodiscard]] Status ReplayDeltaTailIntoIndex(
      const std::shared_ptr<SpatialIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts) const;

  [[nodiscard]] Status ApplyEventWithCatalogRefresh(
      const std::shared_ptr<SpatialIndex>& idx, const ChangeEvent& ev);

  [[nodiscard]] Status DrainStreamBatchesLocked(
      ChangeStream* cs, const std::shared_ptr<SpatialIndex>& idx,
      uint64_t min_commit_ts, bool clear_delta_on_error,
      bool* needs_resync_out);

  [[nodiscard]] Status SyncOneIndex(const std::shared_ptr<SpatialIndex>& idx);

  // Caller MUST hold `idx->sync_mutex()` continuously (including across any
  // preceding `DrainStreamBatchesLocked` call) so concurrent syncs cannot
  // advance `visible_ts` past a skipped event during resync.
  [[nodiscard]] Status RebuildIndexFromCurrentSnapshotLocked(
      const std::shared_ptr<SpatialIndex>& idx);

  [[nodiscard]] Status CompactOneIndex(
      const std::shared_ptr<SpatialIndex>& idx, bool force);

  [[nodiscard]] Status CompactOneIndexLocked(
      const std::shared_ptr<SpatialIndex>& idx, bool force);

  void TriggerReloadIfEvicted(const std::shared_ptr<SpatialIndex>& idx);
  void ReloadOneIndex(const std::shared_ptr<SpatialIndex>& idx,
                      uint64_t reload_epoch);

  // Attempts to reserve `bytes` from `RootMemoryPool::SPATIAL_INDEX`, invoking
  // `SelectLruEvictionVictims` and epoch-checked `TryEvictIfClean` outside
  // `registry_mu_` when the sub-cap is tight. Fails fast without evicting any
  // healthy sibling when `bytes` cannot fit even after evicting all eligible
  // candidates.
  [[nodiscard]] bool TryReserveWithLruEviction(uint64_t bytes,
                                               uint32_t exclude_index_id);

  // Publishes `idx` into `indexes_` ONLY if its `(index_id, table_id,
  // artifact_id)` has not been concurrently dropped, retired, or superseded by
  // a newer artifact in `Catalog` or drop tombstones. On rejection, immediately
  // calls `idx->MarkDropping()` so tracked memory and subscriptions never leak.
  [[nodiscard]] bool RegisterIndexIfLive(std::shared_ptr<SpatialIndex> idx);

  StorageAccess* storage_ = nullptr;
  TxnManager* txn_mgr_ = nullptr;
  Catalog* catalog_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  CooperativeScheduler* scheduler_ = nullptr;
  SpatialIndexManagerConfig config_;

  std::unique_ptr<ArtifactIoGate> artifact_io_gate_;

  mutable std::shared_mutex registry_mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<SpatialIndex>>
      indexes_;
  ankerl::unordered_dense::set<uint32_t> dropped_index_ids_;
  ankerl::unordered_dense::set<uint32_t> dropped_table_ids_;
  ankerl::unordered_dense::set<uint64_t> retired_artifact_ids_;
  ankerl::unordered_dense::map<uint32_t, uint64_t> latest_artifact_by_index_;
  std::atomic<size_t> active_index_count_{0};

  static constexpr uint64_t kSyncFairKey =
      0x53504153594E4301ULL;  // "SPASYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x535041434D504301ULL;  // "SPACMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x53504152454C4401ULL;  // "SPARELD1"

  // Declared last so background sync/compaction/reload tasks drain completely
  // before registry or service pointers tear down.
  SidecarSyncDriver sync_driver_;
};

}  // namespace rocksql
