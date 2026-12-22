#pragma once

// =============================================================================
// text_index/text_index_manager.hpp — Per-Database BM25 Full-Text Index Mgr
// =============================================================================
//
// Mirrors `VectorIndexManager` and `ColumnarManager` for persistent native
// BM25/BM25F full-text inverted indexes:
//   - Registry (`index_id -> std::shared_ptr<TextIndex>`) with O(1) lookup
//   - Cooperative `TextSyncWorker` scheduled on `CooperativeScheduler` at
//     `WorkloadTier::L1_INTERACTIVE` consuming `TxnManager::change_stream()`
//   - Bounded `WaitForVisibleTs` catch-up with `ScopedBlockingWait`,
//     cancellation checks, and single-flight on-demand cold-index reload
//     (`EVICTED -> RELOADING -> READY`)
//   - Online non-blocking `CREATE INDEX ... USING bm25` pre-build
//     (`PrebuildIndexSnapshotToDir`) + post-commit activation
//     (`ActivatePrebuiltIndex`) with `RootMemoryPool::TEXT_INDEX` sub-cap
//     enforcement and LRU eviction of clean cold indexes
//   - Zero-WAL startup recovery (`RecoverOnOpen`) using `manifest.bin` +
//     `seg_<gen>.bm25` + `StorageAccess::ForEachRawDataDeltaInRange`
//   - Cooperative `L2_OLAP` background zero-retokenization compaction
//     (`CompactEligibleIndexes`) purging deleted docs strictly where
//     `delete_ts <= safe_gc_ts`
//   - `MinDurableAppliedTs()` for MVCC GC watermark coordination and
//     `GetTelemetryRows()` for `pg_catalog.rocksql_text_indexes`.
//
// Layer Boundary Invariant (Rule 3e):
//   Depends strictly on `common/`, `storage/storage_access.hpp`,
//   `storage/key_codec.hpp`, `txn/change_stream.hpp`, `txn/txn_manager.hpp`,
//   and `catalog/` (zero `execution/`, `optimizer/`, `parser/`, `binder/`,
//   `ddl/`, `server/`, `columnar/`, `vector_index/`,
//   `storage/rocks_engine.hpp`, or `<rocksdb/...>`).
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
#include "text_index/text_index.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
class SessionActivity;
class StorageAccess;
class TxnManager;

struct TextIndexManagerConfig {
  // Fold `TextDeltaStore` into a compacted `.bm25` checkpoint once a text
  // index accumulates at least this many post-checkpoint delta versions.
  size_t delta_merge_threshold = 2048;

  // Trigger background compaction once deleted docs (`delete_ts <= safe_gc_ts`)
  // reach this fraction of total segment docs.
  double compaction_delete_ratio_threshold = 0.20;
};

class TextIndexManager final : public SidecarEngine {
 public:
  TextIndexManager(StorageAccess* storage, TxnManager* txn_mgr,
                   Catalog* catalog, RootMemoryPool* memory_pool,
                   CooperativeScheduler* scheduler,
                   TextIndexManagerConfig config = {});

  ~TextIndexManager() noexcept override;

  TextIndexManager(const TextIndexManager&) = delete;
  TextIndexManager& operator=(const TextIndexManager&) = delete;
  TextIndexManager(TextIndexManager&&) = delete;
  TextIndexManager& operator=(TextIndexManager&&) = delete;

  // --- SidecarEngine Interface ---------------------------------------------

  [[nodiscard]] SidecarKind kind() const noexcept override {
    return SidecarKind::TEXT_INDEX;
  }

  // --- Directory Paths -----------------------------------------------------

  // Returns `<data_dir>/text_index`.
  [[nodiscard]] std::filesystem::path TextRootDir() const;

  // Returns `<data_dir>/text_index/t_<artifact_id>`.
  [[nodiscard]] std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const override;

  // --- Startup Recovery & Shutdown -----------------------------------------

  [[nodiscard]] Status RecoverOnOpen() override;

  // Halts new cooperative sync/compaction/reload scheduling, drains in-flight
  // background tasks, unsubscribes all live indexes, and releases tracked
  // `TEXT_INDEX` bytes cleanly. Idempotent.
  void Stop() noexcept override;

  // --- Registry & Online DDL Lifecycle Hooks -------------------------------

  [[nodiscard]] std::shared_ptr<TextIndex> GetIndex(uint32_t index_id) const;

  [[nodiscard]] size_t ActiveCount() const noexcept override {
    return active_index_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] size_t ActiveIndexCount() const noexcept {
    return ActiveCount();
  }

  // Applies all post-commit `TEXT_INDEX` DDL transitions from one committed
  // transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                         uint64_t commit_ts) override;

  // Pre-builds `seg_1.bm25` + atomic `manifest.bin` (`applied_ts =
  // snapshot_ts`) into `<data_dir>/text_index/t_<artifact_id>/` from a
  // committed RocksDB snapshot at `snapshot_ts` for online non-blocking
  // `CREATE INDEX ... USING bm25`.
  [[nodiscard]] Status PrebuildIndexSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = {}) override;

  // Activates a BM25 index whose initial snapshot was pre-built into
  // `t_<artifact_id>/`, draining `(backfill_read_ts, commit_ts]` from
  // `pre_backfill_sub` (falling back to `ForEachRawDataDeltaInRange` on
  // `RESYNC_REQUIRED`).
  [[nodiscard]] Status ActivatePrebuiltIndex(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  // Dispatches post-commit activation for a prebuilt text index, falling back
  // to `OnTableCommitted()` on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr) override;

  // Refreshes or re-initializes BM25/trigram indexes attached to `table` after
  // `TRUNCATE TABLE`, O(1) `DROP COLUMN`, or full-table rewrite commits. When
  // `commit_ts > 0`, surviving metadata-only DDL indexes also advance
  // `visible_ts` past `commit_ts` once same-txn DML is synced so immediate
  // queries never stall on the DDL's `TableWriteTsTracker` timestamp.
  [[nodiscard]] Status OnTableCommitted(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t commit_ts = 0);

  void OnIndexDropped(uint32_t index_id);
  void OnTableDropped(uint32_t table_id);

  // Physically removes `<data_dir>/text_index/t_<artifact_id>/` strictly after
  // `DeferredDropQueue::Reclaim` confirms all older snapshots finished.
  void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept override;

  void ReclaimRetiredArtifactDir(uint64_t artifact_id) noexcept {
    ReclaimRetiredArtifact(artifact_id);
  }

  // --- Cooperative Async Sync, Catch-Up & Compaction -----------------------

  void WakeSync() noexcept override;
  [[nodiscard]] Status SyncAllNow();
  [[nodiscard]] Status SyncIndexNow(uint32_t index_id);

  // Wakes `TextSyncWorker` (or triggers single-flight cold reload if `EVICTED`)
  // and waits up to `timeout_ms` for `index_id` (`expected_artifact_id`) to
  // reach `visible_ts() >= target_ts`.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
      uint64_t timeout_ms, const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  [[nodiscard]] Status CompactEligible(uint64_t safe_gc_ts,
                                       bool schedule_async = false) override;

  [[nodiscard]] Status CompactEligibleIndexes(uint64_t safe_gc_ts,
                                              bool schedule_async = false) {
    return CompactEligible(safe_gc_ts, schedule_async);
  }

  [[nodiscard]] Status CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                    bool force = false);

  [[nodiscard]] Status FlushAll() override;

  [[nodiscard]] Status FlushAllIndexes() { return FlushAll(); }

  // --- Watermark & Telemetry -----------------------------------------------

  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept override;
  [[nodiscard]] std::vector<TextIndexTelemetryRow> GetTelemetryRows() const;

 private:
  [[nodiscard]] std::vector<std::shared_ptr<TextIndex>> SnapshotAllIndexes()
      const;
  [[nodiscard]] Result<Bm25Segment> BuildSegmentFromSnapshot(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      uint64_t snapshot_ts, const std::function<Status()>& cancel_check) const;
  [[nodiscard]] Status ReplayDeltaTailIntoIndex(
      const std::shared_ptr<TextIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts) const;
  [[nodiscard]] Status ReplayDeltaTailIntoDeltaStore(
      const std::shared_ptr<TextIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table,
      std::span<const uint32_t> col_indices, uint64_t min_ts, uint64_t max_ts,
      TextDeltaStore* out_delta) const;
  [[nodiscard]] Status SyncOneIndex(const std::shared_ptr<TextIndex>& idx);
  [[nodiscard]] Status RebuildIndexFromCurrentSnapshot(
      const std::shared_ptr<TextIndex>& idx);
  void TriggerReloadIfEvicted(const std::shared_ptr<TextIndex>& idx);
  void ReloadOneIndex(const std::shared_ptr<TextIndex>& idx);
  [[nodiscard]] bool TryReserveWithLruEviction(uint64_t bytes,
                                               uint32_t exclude_index_id);
  void RegisterIndex(std::shared_ptr<TextIndex> idx);

  StorageAccess* storage_ = nullptr;
  TxnManager* txn_mgr_ = nullptr;
  Catalog* catalog_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  CooperativeScheduler* scheduler_ = nullptr;
  TextIndexManagerConfig config_;

  mutable std::shared_mutex registry_mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<TextIndex>> indexes_;
  std::atomic<size_t> active_index_count_{0};

  static constexpr uint64_t kSyncFairKey = 0x54585453594E4301ULL;  // "TXTSYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x545854434D504301ULL;  // "TXTCMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x54585452454C4401ULL;  // "TXTRELD1"

  // Declared last so background sync/compaction/reload tasks always drain
  // before any manager registry or service pointers tear down.
  SidecarSyncDriver sync_driver_;
};

}  // namespace rocksql
