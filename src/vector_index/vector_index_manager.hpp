#pragma once

// =============================================================================
// vector_index/vector_index_manager.hpp — Per-Database HNSW Vector Index Mgr
// =============================================================================
//
// Coordinates all persistent multi-version HNSW vector indexes (`USING hnsw`)
// within one RockSQL `Database` instance by inheriting the shared CRTP
// control-plane base `SidecarIndexManagerBase<VectorIndexManager,
// VectorIndex>`:
//   - All registry locking, tombstone fencing, `ArtifactIoGate` reclamation,
//     LRU memory eviction, cooperative `ChangeStream` batch drain, single-
//     flight reload, `EnsureResident` / `WaitForVisibleTs`, `RecoverOnOpen`
//     orphan sweeping, `CompactEligible` / `FlushAll`, and
//     `MinDurableAppliedTs()` live once in `SidecarIndexManagerBase`.
//   - This class provides strictly the HNSW domain hooks: quantization/metric
//     manifest validation, snapshot graph building, `.hnsw` / `manifest.bin`
//     persistence, delta tail decoding, and `VectorIndexTelemetryRow`
//     projection.
//
// Layer Boundary Invariant:
//   Depends strictly on `common/`, `runtime/`, `sidecar/`,
//   `storage/{storage_access,key_codec,toast_codec}.hpp`,
//   `txn/change_stream.hpp`, `catalog/`, and `vector_index/` (zero
//   `execution/`, `ddl/`, `server/`, or RocksDB headers).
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
#include "txn/change_stream.hpp"
#include "vector_index/vector_index.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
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

class VectorIndexManager final
    : public SidecarIndexManagerBase<VectorIndexManager, VectorIndex> {
  using Base = SidecarIndexManagerBase<VectorIndexManager, VectorIndex>;
  friend class SidecarIndexManagerBase<VectorIndexManager, VectorIndex>;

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

  // Returns `<data_dir>/vector_index`.
  [[nodiscard]] std::filesystem::path VectorRootDir() const {
    return RootDir();
  }

  // Exposes the shared `ArtifactIoGate` for white-box concurrency tests.
  [[nodiscard]] const std::shared_ptr<ArtifactIoGate>& artifact_io_gate()
      const noexcept {
    return artifact_io_gate_;
  }

  // Returns deterministic `index_id`-sorted rows backing
  // `pg_catalog.rocksql_vector_indexes`.
  [[nodiscard]] std::vector<VectorIndexTelemetryRow> GetTelemetryRows() const;

 private:
  // --- CRTP Traits Required by SidecarIndexManagerBase ---------------------

  static constexpr SidecarKind kSidecarKind = SidecarKind::VECTOR_INDEX;
  static constexpr std::string_view kArtifactRootSubdir = "vector_index";
  static constexpr std::string_view kArtifactDirPrefix = "v_";
  static constexpr MemoryPoolKind kMemoryPoolKind =
      MemoryPoolKind::VECTOR_INDEX;
  static constexpr std::string_view kManagerName = "VectorIndexManager";
  static constexpr std::string_view kLogPrefix = "vector_index";
  static constexpr uint64_t kSyncFairKey = 0x56454353594E4301ULL;  // "VECSYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x564543434D504301ULL;  // "VECCMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x56454352454C4401ULL;  // "VECRELD1"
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

  [[nodiscard]] Result<std::shared_ptr<VectorIndex>> DoOpenOrRecoverIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts, bool is_prebuilt_activation);

  [[nodiscard]] Result<std::shared_ptr<VectorIndex>> DoBuildFreshIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription sub, uint64_t snap_ts);

  void DoOnIndexActivated(const std::shared_ptr<VectorIndex>& idx);

  [[nodiscard]] Status DoApplyEvent(const std::shared_ptr<VectorIndex>& idx,
                                    const ChangeEvent& ev);

  void DoRefreshTableSchema(
      const std::shared_ptr<VectorIndex>& idx,
      std::shared_ptr<const TableCatalogEntry> latest_table);

  [[nodiscard]] bool DoShouldCompactEligible(
      const std::shared_ptr<VectorIndex>& idx, uint64_t safe_gc_ts) const;

  void DoMaybeScheduleCompaction(const std::shared_ptr<VectorIndex>& idx);

  [[nodiscard]] Status DoCompactOne(const std::shared_ptr<VectorIndex>& idx,
                                    uint64_t safe_gc_ts, bool force);

  [[nodiscard]] Status DoReloadOne(const std::shared_ptr<VectorIndex>& idx,
                                   uint64_t reload_epoch);

  // Precondition: caller holds `idx->sync_mutex()`.
  [[nodiscard]] Status DoResyncOne(const std::shared_ptr<VectorIndex>& idx);

  // --- Vector-Specific Snapshot Build & Delta Tail Helpers -----------------

  [[nodiscard]] Result<std::shared_ptr<VectorIndex>> ActivatePrebuiltInternal(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  [[nodiscard]] Result<std::shared_ptr<VectorIndex>> RecoverSingleIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription sub, uint64_t recovered_ts);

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

  VectorIndexManagerConfig config_;
};

}  // namespace rocksql
