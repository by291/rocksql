#pragma once

// =============================================================================
// text_index/text_index_manager.hpp — Per-Database BM25/Trigram Index Manager
// =============================================================================
//
// Coordinates all persistent native BM25/BM25F and trigram full-text inverted
// indexes within one RockSQL `Database` instance by inheriting the shared CRTP
// control-plane base `SidecarIndexManagerBase<TextIndexManager, TextIndex>`:
//   - All registry locking, tombstone fencing, `ArtifactIoGate` reclamation,
//     LRU memory eviction, cooperative `ChangeStream` batch drain, single-
//     flight reload, `EnsureResident` / `WaitForVisibleTs`, `RecoverOnOpen`
//     orphan sweeping, `CompactEligible` / `FlushAll`, and
//     `MinDurableAppliedTs()` live once in `SidecarIndexManagerBase`.
//   - This class provides strictly the dual `BM25` + `TRIGRAM` domain hooks:
//     column/manifest/segment validation, inverted segment building, `.bm25` /
//     `manifest.bin` persistence, delta tail decoding, and
//     `TextIndexTelemetryRow` projection.
//
// Layer Boundary Invariant (Rule 3e):
//   Depends strictly on `common/`, `runtime/`, `sidecar/`,
//   `storage/{storage_access,key_codec,toast_codec}.hpp`,
//   `txn/change_stream.hpp`, `catalog/`, and `text_index/` (zero
//   `execution/`, `ddl/`, `server/`, `columnar/`, `vector_index/`, or
//   RocksDB headers).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "sidecar/sidecar_index_manager_base.hpp"
#include "text_index/text_index.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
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

class TextIndexManager final
    : public SidecarIndexManagerBase<TextIndexManager, TextIndex> {
  using Base = SidecarIndexManagerBase<TextIndexManager, TextIndex>;
  friend class SidecarIndexManagerBase<TextIndexManager, TextIndex>;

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

  // Returns `<data_dir>/text_index`.
  [[nodiscard]] std::filesystem::path TextRootDir() const { return RootDir(); }

  // Exposes the shared `ArtifactIoGate` for white-box concurrency tests.
  [[nodiscard]] const std::shared_ptr<ArtifactIoGate>& artifact_io_gate()
      const noexcept {
    return artifact_io_gate_;
  }

  // Returns deterministic `index_id`-sorted rows backing
  // `pg_catalog.rocksql_text_indexes`.
  [[nodiscard]] std::vector<TextIndexTelemetryRow> GetTelemetryRows() const;

 private:
  // --- CRTP Traits Required by SidecarIndexManagerBase ---------------------

  static constexpr SidecarKind kSidecarKind = SidecarKind::TEXT_INDEX;
  static constexpr std::string_view kArtifactRootSubdir = "text_index";
  static constexpr std::string_view kArtifactDirPrefix = "t_";
  static constexpr MemoryPoolKind kMemoryPoolKind = MemoryPoolKind::TEXT_INDEX;
  static constexpr std::string_view kManagerName = "TextIndexManager";
  static constexpr std::string_view kLogPrefix = "text_index";
  static constexpr uint64_t kSyncFairKey = 0x54585453594E4301ULL;  // "TXTSYNC1"
  static constexpr uint64_t kCompactFairKey =
      0x545854434D504301ULL;  // "TXTCMPC1"
  static constexpr uint64_t kReloadFairKey =
      0x54585452454C4401ULL;  // "TXTRELD1"
  static constexpr bool kSyncBeforeCompactIndex = false;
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

  [[nodiscard]] Result<std::shared_ptr<TextIndex>> DoOpenOrRecoverIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts, bool is_prebuilt_activation);

  [[nodiscard]] Result<std::shared_ptr<TextIndex>> DoBuildFreshIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
      ChangeStream::Subscription sub, uint64_t snap_ts);

  [[nodiscard]] Status DoApplyEvent(const std::shared_ptr<TextIndex>& idx,
                                    const ChangeEvent& ev);

  void DoRefreshTableSchema(
      const std::shared_ptr<TextIndex>& idx,
      std::shared_ptr<const TableCatalogEntry> latest_table);

  [[nodiscard]] bool DoShouldCompactEligible(
      const std::shared_ptr<TextIndex>& idx, uint64_t safe_gc_ts) const;

  void DoMaybeScheduleCompaction(const std::shared_ptr<TextIndex>& idx);

  [[nodiscard]] Status DoCompactOne(const std::shared_ptr<TextIndex>& idx,
                                    uint64_t safe_gc_ts, bool force);

  [[nodiscard]] Status DoReloadOne(const std::shared_ptr<TextIndex>& idx,
                                   uint64_t reload_epoch);

  // Precondition: caller holds `idx->sync_mutex()`.
  [[nodiscard]] Status DoResyncOne(const std::shared_ptr<TextIndex>& idx);

  // --- Text-Specific Snapshot Build & Delta Tail Helpers -------------------

  [[nodiscard]] Result<std::shared_ptr<TextIndex>> ActivatePrebuiltInternal(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  [[nodiscard]] Result<std::shared_ptr<TextIndex>> RecoverSingleIndex(
      std::shared_ptr<const TableCatalogEntry> table,
      const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
      ChangeStream::Subscription sub, uint64_t recovered_ts);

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

  TextIndexManagerConfig config_;
};

}  // namespace rocksql
