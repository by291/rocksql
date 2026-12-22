#pragma once

// =============================================================================
// graph_index/graph_index_manager.hpp — Per-Database Native Graph Index Manager
// =============================================================================
//
// Coordinates all persistent native CSR/CSC graph indexes (`USING graph`)
// within one RockSQL `Database` instance:
//   - Implements `SidecarEngine` (`SidecarKind::GRAPH_INDEX`) so
//     `SidecarCoordinator` drives startup recovery, shutdown, post-commit DDL
//     fan-out, `VACUUM` flushes, background compaction, MVCC GC watermark
//     reporting, and `DeferredDropQueue` physical reclamation uniformly.
//   - Reuses `SidecarSyncDriver` for coalesced cooperative `ChangeStream` sync
//     (`L1_INTERACTIVE`) and background CSR/CSC compaction (`L2_OLAP`).
//   - Reuses `SelectLruEvictionVictims` and epoch-checked
//     `GraphIndex::TryEvictFromMemory(expected_epoch)` to enforce
//     `RootMemoryPool::GRAPH_INDEX` with zero stale-eviction races.
//   - Reuses `atomic_file::{SweepOrphanPrefixDirs, SweepTempFiles}` for
//     crash-safe startup orphan cleanup (retaining both live catalog artifacts
//     and pending `DeferredDropQueue` artifacts).
//   - Provides `BuildEphemeralSegmentAtSnapshot()` for Stage 3's query-scoped
//     MVCC fallback when `read_ts < min_visible_snapshot_ts()` or the sidecar
//     is unavailable/timed out.
//
// Lock Hierarchy (strictly enforced):
//   Never hold `registry_mu_` across disk I/O,
//   `StorageAccess::ForEachRawDataDeltaInRange`, `GraphIndex::sync_mutex()`,
//   `ScopedBlockingWait`, or `CooperativeScheduler::Schedule`.
//
// Layer Boundary Invariant (Rule 3j):
//   Depends strictly on `common/`, `runtime/`,
//   `storage/{storage_access,key_codec,row_codec}.hpp`,
//   `txn/{change_stream,txn_manager}.hpp`, `catalog/`, and `graph_index/`.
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
#include "graph_index/graph_index.hpp"
#include "runtime/sidecar_sync_driver.hpp"
#include "sidecar/sidecar_engine.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class OperatorMemoryPool;
class RootMemoryPool;
class SessionActivity;
class StorageAccess;
class TxnManager;

struct GraphIndexManagerConfig {
  // Fold `GraphDeltaStore` into a compacted `.graph` checkpoint once a graph
  // index accumulates at least this many post-checkpoint delta mutations +
  // tombstones.
  size_t delta_merge_threshold = 4096;

  // Trigger background CSR/CSC compaction once deleted base edges reach this
  // fraction of total segment edges.
  double compaction_delete_ratio_threshold = 0.20;
};

class GraphIndexManager final : public SidecarEngine {
 public:
  GraphIndexManager(StorageAccess* storage, TxnManager* txn_mgr,
                    Catalog* catalog, RootMemoryPool* memory_pool,
                    CooperativeScheduler* scheduler,
                    GraphIndexManagerConfig config = {});

  ~GraphIndexManager() noexcept override;

  GraphIndexManager(const GraphIndexManager&) = delete;
  GraphIndexManager& operator=(const GraphIndexManager&) = delete;
  GraphIndexManager(GraphIndexManager&&) = delete;
  GraphIndexManager& operator=(GraphIndexManager&&) = delete;

  // --- SidecarEngine Interface ---------------------------------------------

  [[nodiscard]] SidecarKind kind() const noexcept override {
    return SidecarKind::GRAPH_INDEX;
  }

  // --- Directory Paths -----------------------------------------------------

  // Returns `<data_dir>/graph_index`.
  [[nodiscard]] std::filesystem::path GraphRootDir() const;

  // Returns `<data_dir>/graph_index/g_<artifact_id>`.
  [[nodiscard]] std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const override;

  // --- Startup Recovery & Shutdown -----------------------------------------

  // Sweeps orphan `g_*` directories (retaining live catalog and pending
  // `DeferredDropQueue` artifacts) and stray `.tmp*` files, then recovers each
  // live graph index via `manifest.bin` + `seg_<gen>.graph` + Dekker-fenced
  // raw delta tail replay (falling back to live-snapshot rebuild on missing or
  // corrupt files).
  [[nodiscard]] Status RecoverOnOpen() override;

  // Halts background scheduling, drains in-flight tasks, unsubscribes all live
  // graph indexes, and releases tracked `GRAPH_INDEX` bytes cleanly.
  // Idempotent.
  void Stop() noexcept override;

  // --- Registry & Online DDL Lifecycle Hooks -------------------------------

  [[nodiscard]] std::shared_ptr<GraphIndex> GetIndex(uint32_t index_id) const;

  [[nodiscard]] size_t ActiveCount() const noexcept override {
    return active_index_count_.load(std::memory_order_acquire);
  }

  // Delivers post-commit `GRAPH_INDEX` DDL transitions from one committed
  // transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                         uint64_t commit_ts) override;

  // Pre-builds `seg_1.graph` + atomic `manifest.bin` into
  // `<data_dir>/graph_index/g_<artifact_id>/` from a committed RocksDB snapshot
  // at `snapshot_ts` for online non-blocking `CREATE INDEX ... USING graph`.
  [[nodiscard]] Status PrebuildIndexSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = {}) override;

  // Activates a pre-built graph index after DDL commit, draining concurrent
  // OLTP DML in `(backfill_read_ts, commit_ts]` from `pre_backfill_sub`
  // (falling back to Dekker-fenced `ForEachRawDataDeltaInRange` on ring
  // overflow).
  [[nodiscard]] Status ActivatePrebuiltIndex(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  // Dispatches post-commit activation for a prebuilt graph index, falling back
  // to `OnTableCommitted()` on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr) override;

  // Refreshes surviving graph indexes (e.g., O(1) `ALTER TABLE ADD/DROP/RENAME
  // COLUMN`) or initializes newly rotated ones (`TRUNCATE TABLE` / full-table
  // rewrite). Advances `visible_ts` past `commit_ts` on surviving indexes once
  // same-txn DML is synced so immediate queries never stall.
  [[nodiscard]] Status OnTableCommitted(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t commit_ts = 0);

  void OnIndexDropped(uint32_t index_id);
  void OnTableDropped(uint32_t table_id);

  // Physically removes `<data_dir>/graph_index/g_<artifact_id>/` strictly after
  // `DeferredDropQueue::Reclaim` confirms all older MVCC snapshots finished.
  void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept override;

  // --- Cooperative Sync, Bounded Catch-Up & Ephemeral Fallback -------------

  void WakeSync() noexcept override;
  [[nodiscard]] Status SyncAllNow();
  [[nodiscard]] Status SyncIndexNow(uint32_t index_id);

  // Wakes live sync (or triggers single-flight cold reload if `EVICTED`) and
  // waits up to `timeout_ms` for `index_id` (`expected_artifact_id`) to reach
  // `visible_ts() >= target_ts`.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
      uint64_t timeout_ms, const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // Builds a query-scoped immutable `GraphSegment` directly from RocksDB at
  // `read_ts` (honoring `table.effective_storage_id_for_read_ts(read_ts)` across
  // O(1) `TRUNCATE` generations) with memory accounted against `memory_pool`
  // until the returned `std::shared_ptr` is destroyed.
  [[nodiscard]] Result<std::shared_ptr<const GraphSegment>>
  BuildEphemeralSegmentAtSnapshot(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      uint64_t read_ts, OperatorMemoryPool* memory_pool = nullptr,
      const std::function<Status()>& cancel_check = nullptr) const;

  // --- Compaction, Flush, Watermark & Telemetry ----------------------------

  [[nodiscard]] Status CompactEligible(uint64_t safe_gc_ts,
                                       bool schedule_async = false) override;

  [[nodiscard]] Status CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                    bool force = false);

  [[nodiscard]] Status FlushAll() override;

  // Returns the minimum `durable_applied_ts` across all non-dropping,
  // non-`FAILED` graph indexes (`READY`, `EVICTED`, `RELOADING`, `RESYNCING`),
  // or `UINT64_MAX` if none. Including `EVICTED` and `RELOADING` indexes pins
  // RocksDB's `FullHistoryTsLow()` so concurrent `VACUUM` cannot prune the raw
  // delta tail mid-reload (bounded upstream by `kColumnarGcLagGuardTs`).
  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept override;

  [[nodiscard]] std::vector<GraphIndexTelemetryRow> GetTelemetryRows() const;

 private:
  [[nodiscard]] std::vector<std::shared_ptr<GraphIndex>> SnapshotAllIndexes()
      const;

  [[nodiscard]] Result<GraphSegment> BuildSegmentFromSnapshot(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      uint64_t snapshot_ts, const std::function<Status()>& cancel_check,
      OperatorMemoryPool* ephemeral_pool = nullptr) const;

  [[nodiscard]] Status ReplayDeltaTailIntoDeltaStore(
      const TableCatalogEntry& table, const GraphEdgeRowDecoder& decoder,
      uint64_t min_ts, uint64_t max_ts, GraphDeltaStore* out_delta) const;

  [[nodiscard]] Status ReplayDeltaTailIntoIndex(
      const std::shared_ptr<GraphIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts) const;

  [[nodiscard]] Status ApplyEventWithCatalogRefresh(
      const std::shared_ptr<GraphIndex>& idx, const ChangeEvent& ev);

  [[nodiscard]] Status SyncOneIndex(const std::shared_ptr<GraphIndex>& idx);

  [[nodiscard]] Status RebuildIndexFromCurrentSnapshot(
      const std::shared_ptr<GraphIndex>& idx);

  void TriggerReloadIfEvicted(const std::shared_ptr<GraphIndex>& idx);
  void ReloadOneIndex(const std::shared_ptr<GraphIndex>& idx,
                      uint64_t reload_epoch);

  // Attempts to reserve `bytes` from `RootMemoryPool::GRAPH_INDEX`, invoking
  // `SelectLruEvictionVictims` and epoch-checked `TryEvictFromMemory` outside
  // `registry_mu_` when the sub-cap is tight. Fails fast without evicting any
  // healthy sibling when `bytes` cannot fit even after evicting all eligible
  // candidates.
  [[nodiscard]] bool TryReserveWithLruEviction(uint64_t bytes,
                                               uint32_t exclude_index_id);

  // Publishes `idx` into `indexes_` ONLY if its `(index_id, table_id,
  // artifact_id)` has not been concurrently dropped, retired, or superseded by
  // a newer artifact in `Catalog` / drop tombstones. On rejection, immediately
  // calls `idx->MarkDroppingAndClose()` so tracked memory and subscriptions are
  // never leaked.
  bool RegisterIndexIfLive(std::shared_ptr<GraphIndex> idx);

  StorageAccess* storage_ = nullptr;
  TxnManager* txn_mgr_ = nullptr;
  Catalog* catalog_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  CooperativeScheduler* scheduler_ = nullptr;
  GraphIndexManagerConfig config_;

  std::shared_ptr<GraphArtifactIoGate> artifact_io_gate_ =
      std::make_shared<GraphArtifactIoGate>();

  mutable std::shared_mutex registry_mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<GraphIndex>> indexes_;
  ankerl::unordered_dense::set<uint32_t> dropped_index_ids_;
  ankerl::unordered_dense::set<uint32_t> dropped_table_ids_;
  ankerl::unordered_dense::set<uint64_t> retired_artifact_ids_;
  ankerl::unordered_dense::map<uint32_t, uint64_t> latest_artifact_by_index_;
  std::atomic<size_t> active_index_count_{0};

  static constexpr uint64_t kSyncFairKey = 0x47525053594E4301ULL;  // "GRPSYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x475250434D504301ULL;  // "GRPCMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x47525052454C4401ULL;  // "GRPRELD1"

  // Declared last so background sync/compaction/reload tasks drain completely
  // before registry or service pointers tear down.
  SidecarSyncDriver sync_driver_;
};

}  // namespace rocksql
