#pragma once

// =============================================================================
// graph_index/graph_index_manager.hpp — Per-Database Native Graph Index Manager
// =============================================================================
//
// Coordinates all persistent native CSR/CSC graph indexes (`USING graph`)
// within one RockSQL `Database` instance by inheriting the shared CRTP
// control-plane base `SidecarIndexManagerBase<GraphIndexManager, GraphIndex>`:
//   - All registry locking, tombstone fencing, `ArtifactIoGate` reclamation,
//     LRU memory eviction, cooperative `ChangeStream` batch drain, single-
//     flight reload, `EnsureResident` / `WaitForVisibleTs`, `RecoverOnOpen`
//     orphan sweeping, `CompactEligible` / `FlushAll`, and
//     `MinDurableAppliedTs()` live once in `SidecarIndexManagerBase`.
//   - This class provides strictly the graph domain hooks: CSR/CSC snapshot
//     building, `graph_format` persistence, `GraphEdgeRowDecoder` schema
//     refresh, `BuildEphemeralSegmentAtSnapshot()`, and
//     `GraphIndexTelemetryRow` projection.
//
// Layer Boundary Invariant (Rule 3j):
//   Depends strictly on `common/`, `runtime/`, `sidecar/`,
//   `storage/{storage_access,key_codec,row_codec,toast_codec}.hpp`,
//   `txn/{change_stream,txn_manager}.hpp`, `catalog/`, and `graph_index/`.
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
#include "graph_index/graph_index.hpp"
#include "sidecar/sidecar_index_manager_base.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class OperatorMemoryPool;
class RootMemoryPool;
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

class GraphIndexManager final
    : public SidecarIndexManagerBase<GraphIndexManager, GraphIndex> {
  using Base = SidecarIndexManagerBase<GraphIndexManager, GraphIndex>;
  friend class SidecarIndexManagerBase<GraphIndexManager, GraphIndex>;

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

  // Returns `<data_dir>/graph_index`.
  [[nodiscard]] std::filesystem::path GraphRootDir() const { return RootDir(); }

  // Builds a query-scoped immutable `GraphSegment` directly from RocksDB at
  // `read_ts` (honoring `table.effective_storage_id_for_read_ts(read_ts)` across
  // O(1) `TRUNCATE` generations) with memory accounted against `memory_pool`
  // until the returned `std::shared_ptr` is destroyed.
  [[nodiscard]] Result<std::shared_ptr<const GraphSegment>>
  BuildEphemeralSegmentAtSnapshot(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      uint64_t read_ts, OperatorMemoryPool* memory_pool = nullptr,
      const std::function<Status()>& cancel_check = nullptr) const;

  // Returns deterministic `index_id`-sorted rows backing
  // `pg_catalog.rocksql_graph_indexes`.
  [[nodiscard]] std::vector<GraphIndexTelemetryRow> GetTelemetryRows() const;

 private:
  // --- CRTP Traits Required by SidecarIndexManagerBase ---------------------

  static constexpr SidecarKind kSidecarKind = SidecarKind::GRAPH_INDEX;
  static constexpr std::string_view kArtifactRootSubdir = "graph_index";
  static constexpr std::string_view kArtifactDirPrefix = "g_";
  static constexpr MemoryPoolKind kMemoryPoolKind = MemoryPoolKind::GRAPH_INDEX;
  static constexpr std::string_view kManagerName = "GraphIndexManager";
  static constexpr std::string_view kLogPrefix = "graph_index";
  static constexpr uint64_t kSyncFairKey = 0x47525053594E4301ULL;  // "GRPSYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x475250434D504301ULL;  // "GRPCMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x47525052454C4401ULL;  // "GRPRELD1"
  static constexpr bool kSyncBeforeCompactIndex = false;
  static constexpr bool kForceCompactOnFlush = false;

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

  [[nodiscard]] Result<std::shared_ptr<GraphIndex>> DoOpenOrRecoverIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts, bool is_prebuilt_activation);

  [[nodiscard]] Result<std::shared_ptr<GraphIndex>> DoBuildFreshIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription sub, uint64_t snap_ts);

  [[nodiscard]] Status DoApplyEvent(const std::shared_ptr<GraphIndex>& idx,
                                    const ChangeEvent& ev);

  void DoRefreshTableSchema(
      const std::shared_ptr<GraphIndex>& idx,
      std::shared_ptr<const TableCatalogEntry> latest_table);

  [[nodiscard]] bool DoShouldCompactEligible(
      const std::shared_ptr<GraphIndex>& idx, uint64_t safe_gc_ts) const;

  void DoMaybeScheduleCompaction(const std::shared_ptr<GraphIndex>& idx);

  [[nodiscard]] Status DoCompactOne(const std::shared_ptr<GraphIndex>& idx,
                                    uint64_t safe_gc_ts, bool force);

  [[nodiscard]] Status DoReloadOne(const std::shared_ptr<GraphIndex>& idx,
                                   uint64_t reload_epoch);

  // Precondition: caller holds `idx->sync_mutex()`.
  [[nodiscard]] Status DoResyncOne(const std::shared_ptr<GraphIndex>& idx);

  // --- Graph-Specific Snapshot Build & Delta Tail Helpers ------------------

  [[nodiscard]] Result<std::shared_ptr<GraphIndex>> ActivatePrebuiltInternal(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  [[nodiscard]] Result<std::shared_ptr<GraphIndex>> RecoverSingleIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription sub, uint64_t recovered_ts);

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

  GraphIndexManagerConfig config_;
};

}  // namespace rocksql
