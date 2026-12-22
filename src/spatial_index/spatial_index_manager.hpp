#pragma once

// =============================================================================
// spatial_index/spatial_index_manager.hpp — Per-Database STR-Tree Sidecar Mgr
// =============================================================================
//
// Coordinates all persistent native STR-Tree spatial indexes (`USING gist`)
// within one RockSQL `Database` instance by inheriting the shared CRTP
// control-plane base `SidecarIndexManagerBase<SpatialIndexManager,
// SpatialIndex>`:
//   - All registry locking, tombstone fencing, `ArtifactIoGate` reclamation,
//     LRU memory eviction, cooperative `ChangeStream` batch drain, single-
//     flight reload, `EnsureResident` / `WaitForVisibleTs`, `RecoverOnOpen`
//     orphan sweeping, `CompactEligible` / `FlushAll`, and
//     `MinDurableAppliedTs()` live once in `SidecarIndexManagerBase`.
//   - This class provides strictly the spatial domain hooks: STR-Tree snapshot
//     building, `.rtree` / `manifest.bin` persistence, `GEOMETRY` delta tail
//     decoding, exact RocksDB-snapshot compaction rebuilds, and
//     `SpatialIndexTelemetryRow` projection.
//
// Layer Boundary Invariant (Rule 3k):
//   Depends strictly on `common/`, `runtime/`, `sidecar/`,
//   `storage/{storage_access,key_codec,row_codec,toast_codec}.hpp`,
//   `txn/{change_stream,txn_manager}.hpp`, `catalog/`, and `spatial_index/`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "sidecar/sidecar_index_manager_base.hpp"
#include "spatial_index/spatial_index.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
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

class SpatialIndexManager final
    : public SidecarIndexManagerBase<SpatialIndexManager, SpatialIndex> {
  using Base = SidecarIndexManagerBase<SpatialIndexManager, SpatialIndex>;
  friend class SidecarIndexManagerBase<SpatialIndexManager, SpatialIndex>;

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

  // Returns `<data_dir>/spatial_index`.
  [[nodiscard]] std::filesystem::path SpatialRootDir() const {
    return RootDir();
  }

  // Returns deterministic `index_id`-sorted rows backing
  // `pg_catalog.rocksql_spatial_indexes`.
  [[nodiscard]] std::vector<SpatialIndexTelemetryRow> GetTelemetryRows() const;

 private:
  // --- CRTP Traits Required by SidecarIndexManagerBase ---------------------

  static constexpr SidecarKind kSidecarKind = SidecarKind::SPATIAL_INDEX;
  static constexpr std::string_view kArtifactRootSubdir = "spatial_index";
  static constexpr std::string_view kArtifactDirPrefix = "si_";
  static constexpr MemoryPoolKind kMemoryPoolKind =
      MemoryPoolKind::SPATIAL_INDEX;
  static constexpr std::string_view kManagerName = "SpatialIndexManager";
  static constexpr std::string_view kLogPrefix = "spatial_index";
  static constexpr uint64_t kSyncFairKey = 0x53504153594E4301ULL;  // "SPASYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x535041434D504301ULL;  // "SPACMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x53504152454C4401ULL;  // "SPARELD1"
  static constexpr bool kSyncBeforeCompactIndex = true;
  static constexpr bool kForceCompactOnFlush = true;

  // --- CRTP Domain Hooks ---------------------------------------------------

  [[nodiscard]] bool MatchesIndexEntry(
      const IndexCatalogEntry& entry) const noexcept;
  [[nodiscard]] bool IsValidIndexEntry(
      const TableCatalogEntry& table,
      const IndexCatalogEntry& entry) const noexcept;

  [[nodiscard]] Status DoPrebuildSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check);

  [[nodiscard]] Result<std::shared_ptr<SpatialIndex>> DoOpenOrRecoverIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts, bool is_prebuilt_activation);

  [[nodiscard]] Result<std::shared_ptr<SpatialIndex>> DoBuildFreshIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription sub, uint64_t snap_ts);

  void DoOnIndexActivated(const std::shared_ptr<SpatialIndex>& idx);

  [[nodiscard]] Status DoApplyEvent(const std::shared_ptr<SpatialIndex>& idx,
                                    const ChangeEvent& ev);

  void DoRefreshTableSchema(
      const std::shared_ptr<SpatialIndex>& idx,
      std::shared_ptr<const TableCatalogEntry> latest_table);

  [[nodiscard]] bool DoShouldCompactEligible(
      const std::shared_ptr<SpatialIndex>& idx, uint64_t safe_gc_ts) const;

  void DoMaybeScheduleCompaction(const std::shared_ptr<SpatialIndex>& idx);

  [[nodiscard]] Status DoCompactOne(const std::shared_ptr<SpatialIndex>& idx,
                                    uint64_t safe_gc_ts, bool force);

  [[nodiscard]] Status DoReloadOne(const std::shared_ptr<SpatialIndex>& idx,
                                   uint64_t reload_epoch);

  // Precondition: caller holds `idx->sync_mutex()`.
  [[nodiscard]] Status DoResyncOne(const std::shared_ptr<SpatialIndex>& idx);

  // --- Spatial-Specific Snapshot Build & Delta Tail Helpers ----------------

  [[nodiscard]] Result<std::shared_ptr<SpatialIndex>> ActivatePrebuiltInternal(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  [[nodiscard]] Result<std::shared_ptr<SpatialIndex>> RecoverSingleIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription sub, uint64_t recovered_ts);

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
      const std::function<Status(std::string_view logical_pk,
                                 uint64_t commit_ts, bool is_delete,
                                 std::string_view value)>& visitor) const;

  [[nodiscard]] Status ReplayDeltaTailIntoIndex(
      const std::shared_ptr<SpatialIndex>& idx,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts) const;

  SpatialIndexManagerConfig config_;
};

}  // namespace rocksql
