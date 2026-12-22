// =============================================================================
// spatial_index/spatial_index_manager.cpp — Per-Database STR-Tree Sidecar Mgr
// =============================================================================

#include "spatial_index/spatial_index_manager.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kYieldEveryRows = 1024;

[[nodiscard]] bool ValidateSpatialIndexColumns(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry) {
  if (!index_entry.IsGist() || index_entry.key_columns.empty()) {
    return false;
  }
  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  return col_idx < table.columns.size() &&
         table.columns[col_idx].type.id == TypeId::GEOMETRY;
}

struct DecodedGeometryCell {
  bool is_null = false;
  GeometryHeader header{};
};

[[nodiscard]] std::vector<LogicalType> BuildFullSchema(
    const TableCatalogEntry& table) {
  std::vector<LogicalType> full_schema;
  full_schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }
  return full_schema;
}

[[nodiscard]] Result<DecodedGeometryCell> DecodeGeometryCell(
    const StorageAccess* storage, const TableCatalogEntry& table,
    const std::vector<LogicalType>& full_schema, uint32_t col_idx,
    std::string_view row_value, uint64_t snapshot_ts,
    const char* context_label) {
  const uint32_t proj[1] = {col_idx};
  SnapshotToastResolver toast_resolver(storage, snapshot_ts,
                                       kOlapScanReadOptions);
  auto row_res = DecodeTableRow(table, row_value, full_schema, proj,
                                storage != nullptr ? &toast_resolver : nullptr);
  if (!row_res.ok()) {
    return row_res.status();
  }
  const Value& cell = row_res.value()[0];
  if (cell.IsNull()) {
    return DecodedGeometryCell{.is_null = true};
  }
  if (cell.Type().id != TypeId::GEOMETRY) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "{}: expected GEOMETRY column, got {}", context_label,
                          cell.Type().Name());
  }
  auto hdr_res = geometry_codec::ReadHeader(cell.GetGeometryBytes());
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  return DecodedGeometryCell{.is_null = false, .header = hdr_res.value()};
}

[[nodiscard]] Status DecodeDeltaCellIntoStore(
    const StorageAccess* storage, const TableCatalogEntry& table,
    const std::vector<LogicalType>& full_schema, uint32_t col_idx,
    std::string_view pk, uint64_t commit_ts, bool is_delete,
    std::string_view value, SpatialDeltaStore* out_delta) {
  if (is_delete) {
    out_delta->ApplyDelete(pk, commit_ts);
    return Status::Ok();
  }
  const uint64_t snap_ts = std::max(
      commit_ts, storage != nullptr ? storage->FullHistoryTsLow() : 0u);
  auto cell_res = DecodeGeometryCell(storage, table, full_schema, col_idx,
                                     value, snap_ts, "Spatial index reload");
  if (!cell_res.ok()) {
    return cell_res.status();
  }
  const DecodedGeometryCell& cell = cell_res.value();
  if (cell.is_null) {
    out_delta->ApplyNull(pk, commit_ts);
  } else if (cell.header.is_empty()) {
    out_delta->ApplyEmpty(pk, commit_ts, cell.header.srid);
  } else {
    out_delta->ApplyPut(pk, commit_ts, cell.header.srid, cell.header.bbox);
  }
  return Status::Ok();
}

void RemoveTreeFileQuietly(const std::filesystem::path& dir,
                           uint64_t gen) noexcept {
  if (gen != 0u) {
    std::error_code ec;
    std::filesystem::remove(spatial_format::TreeFilePath(dir, gen), ec);
  }
}

[[nodiscard]] Status SaveSegmentAndManifest(const std::filesystem::path& dir,
                                            const SpatialSegment& seg,
                                            uint64_t gen, uint64_t applied_ts,
                                            uint64_t min_visible_snapshot_ts) {
  if (Status st = seg.SaveToFile(spatial_format::TreeFilePath(dir, gen));
      !st.ok()) {
    return st;
  }
  SpatialManifest man;
  man.applied_ts = applied_ts;
  man.min_visible_snapshot_ts = min_visible_snapshot_ts;
  man.active_gen = gen;
  man.item_count = seg.item_count();
  man.empty_count = seg.empty_count();
  man.tree_filename = spatial_format::TreeFileName(gen);
  if (Status st = WriteSpatialManifestAtomic(dir, man); !st.ok()) {
    RemoveTreeFileQuietly(dir, gen);
    return st;
  }
  return Status::Ok();
}

struct LoadedDiskSnapshot {
  std::shared_ptr<const SpatialSegment> segment;
  uint64_t applied_ts = 0;
  uint64_t min_visible_snapshot_ts = 0;
  uint64_t disk_gen = 0;
  bool loaded = false;
};

[[nodiscard]] LoadedDiskSnapshot TryLoadValidDiskSnapshot(
    const std::filesystem::path& dir, uint64_t artifact_id, uint32_t index_id,
    const SpatialIndexSpec& spec, uint64_t recovered_ts, uint64_t history_low,
    const char* warn_event) {
  LoadedDiskSnapshot out;
  auto man_res = LoadSpatialManifest(dir);
  if (!man_res.ok()) {
    return out;
  }

  const SpatialManifest& man = man_res.value();
  out.disk_gen = man.active_gen;
  const bool meta_ok =
      man.active_gen > 0u &&
      man.tree_filename == spatial_format::TreeFileName(man.active_gen);
  // Reject checkpoints ahead of the recovered RocksDB timeline
  // (`sync_wal=false`) and require MVCC history across `(applied_ts,
  // recovered_ts]`.
  const bool history_ok = (man.applied_ts <= recovered_ts) &&
                          ((man.applied_ts == recovered_ts) ||
                           (man.applied_ts + 1u >= history_low));
  if (!meta_ok || !history_ok) {
    return out;
  }

  auto seg_res = SpatialSegment::LoadFromFile(dir / man.tree_filename);
  if (seg_res.ok() && seg_res.value()->node_capacity() == spec.node_capacity &&
      seg_res.value()->item_count() == man.item_count &&
      seg_res.value()->empty_count() == man.empty_count) {
    out.segment = std::move(seg_res).value();
    out.applied_ts = man.applied_ts;
    out.min_visible_snapshot_ts = man.min_visible_snapshot_ts;
    out.loaded = true;
    return out;
  }

  RSQL_LOG(OPS, WARN, warn_event, KV("index_id", index_id),
           KV("artifact_id", artifact_id),
           KV("err", seg_res.ok() ? "manifest/rtree metadata mismatch"
                                  : seg_res.status().message()));
  return out;
}

}  // namespace

// =============================================================================
// Construction & Destruction
// =============================================================================

SpatialIndexManager::SpatialIndexManager(StorageAccess* storage,
                                         TxnManager* txn_mgr, Catalog* catalog,
                                         RootMemoryPool* memory_pool,
                                         CooperativeScheduler* scheduler,
                                         SpatialIndexManagerConfig config)
    : Base(storage, txn_mgr, catalog, memory_pool, scheduler),
      config_(config) {}

SpatialIndexManager::~SpatialIndexManager() noexcept {
  // Drain background tasks before `config_` tears down.
  Stop();
}

// =============================================================================
// CRTP Entry Validation & Simple Domain Hooks
// =============================================================================

bool SpatialIndexManager::MatchesIndexEntry(
    const IndexCatalogEntry& entry) const noexcept {
  return entry.IsGist();
}

bool SpatialIndexManager::IsValidIndexEntry(
    const TableCatalogEntry& table,
    const IndexCatalogEntry& entry) const noexcept {
  return entry.SpecAs<SpatialIndexSpec>() != nullptr &&
         ValidateSpatialIndexColumns(table, entry);
}

void SpatialIndexManager::DoOnIndexActivated(
    const std::shared_ptr<SpatialIndex>& idx) {
  if (idx != nullptr && idx->state() == SidecarResidencyState::READY &&
      idx->IsDirty()) {
    // Tail replay already advanced `min_visible_snapshot_ts_` to `visible_ts_`,
    // whereas clean stream draining keeps `min_visible_snapshot_ts_ <
    // visible_ts_`.
    const bool force_compact =
        idx->min_visible_snapshot_ts() >= idx->visible_ts();
    (void)CompactOneIndex(idx, /*safe_gc_ts=*/0u, force_compact);
  }
}

Status SpatialIndexManager::DoApplyEvent(
    const std::shared_ptr<SpatialIndex>& idx, const ChangeEvent& ev) {
  return idx->ApplySingleEvent(ev, storage_);
}

void SpatialIndexManager::DoRefreshTableSchema(
    const std::shared_ptr<SpatialIndex>& idx,
    std::shared_ptr<const TableCatalogEntry> latest_table) {
  if (idx == nullptr || latest_table == nullptr) {
    return;
  }

  for (const IndexCatalogEntry& e : latest_table->indexes) {
    if (e.index_id == idx->index_id() && e.IsGist() &&
        e.sidecar_artifact_id == idx->artifact_id() && !e.key_columns.empty()) {
      const uint32_t col_idx = e.key_columns[0].col_idx;
      idx->RefreshTable(std::move(latest_table), col_idx);
      return;
    }
  }
}

bool SpatialIndexManager::DoShouldCompactEligible(
    const std::shared_ptr<SpatialIndex>& idx, uint64_t safe_gc_ts) const {
  const uint64_t oldest_active =
      (txn_mgr_ != nullptr) ? txn_mgr_->OldestActiveReadTs() : safe_gc_ts;
  return idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_dirty_ratio_threshold) &&
         std::min(idx->visible_ts(), oldest_active) > idx->applied_ts();
}

void SpatialIndexManager::DoMaybeScheduleCompaction(
    const std::shared_ptr<SpatialIndex>& idx) {
  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_dirty_ratio_threshold)) {
    const uint64_t oldest_active = txn_mgr_->OldestActiveReadTs();
    if (std::min(idx->visible_ts(), oldest_active) > idx->applied_ts()) {
      (void)CompactEligible(oldest_active, /*schedule_async=*/true);
    }
  }
}

Status SpatialIndexManager::DoCompactOne(
    const std::shared_ptr<SpatialIndex>& idx, uint64_t /*safe_gc_ts*/,
    bool force) {
  uint64_t compact_ts = idx->visible_ts();
  if (!force) {
    const uint64_t oldest_active = (txn_mgr_ != nullptr)
                                       ? txn_mgr_->OldestActiveReadTs()
                                       : std::numeric_limits<uint64_t>::max();
    compact_ts = std::min(compact_ts, oldest_active);
    if (compact_ts <= idx->applied_ts()) {
      return Status::Ok();
    }
  }

  const bool advance_min_vis = force;
  std::shared_ptr<SpatialSegment> exact_seg;
  if (idx->NeedsExactRocksRebuildForCompaction(compact_ts)) {
    const uint64_t history_low =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    std::shared_ptr<const TableCatalogEntry> tbl;
    const IndexCatalogEntry* entry = nullptr;
    if (compact_ts >= history_low && storage_ != nullptr &&
        FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                               idx->artifact_id(), &tbl, &entry)) {
      auto seg_res = BuildSegmentFromRocksSnapshot(
          *tbl, *entry, compact_ts, [this, &idx]() -> Status {
            return (sync_driver_.IsStopped() || idx->is_dropping())
                       ? Status::Error(SqlState::QUERY_CANCELED,
                                       "spatial index compaction aborted")
                       : Status::Ok();
          });
      if (!seg_res.ok()) {
        return seg_res.status();
      }
      exact_seg = std::move(seg_res).value();
    } else if (compact_ts < history_low) {
      // Exact RocksDB snapshot rebuild cannot read below `FullHistoryTsLow()`;
      // fall back conservatively to fast in-memory merge so `empty_count` /
      // `uniform_srid` stay sound until the next full rebuild.
      RSQL_LOG(OPS, WARN, "spatial_index_compact_exact_rebuild_skipped",
               KV("index_id", idx->index_id()),
               KV("artifact_id", idx->artifact_id()),
               KV("compact_ts", compact_ts), KV("history_low", history_low));
    }
  }

  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(idx->artifact_id());
  if (!io_guard || idx->is_dropping()) {
    return Status::Ok();
  }

  return idx->CompactAndCheckpoint(compact_ts, advance_min_vis,
                                   std::move(exact_seg));
}

std::vector<SpatialIndexTelemetryRow> SpatialIndexManager::GetTelemetryRows()
    const {
  return CollectTelemetryRows<SpatialIndexTelemetryRow>(
      [](const SpatialIndex& idx, uint64_t cur_ts) {
        return idx.BuildTelemetryRow(cur_ts);
      });
}

// =============================================================================
// Shared Snapshot Builder, Persistence & Delta Tail Replay
// =============================================================================

Result<std::shared_ptr<SpatialSegment>>
SpatialIndexManager::BuildSegmentFromRocksSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint64_t snapshot_ts, const std::function<Status()>& cancel_check) const {
  if (storage_ == nullptr || !ValidateSpatialIndexColumns(table, index_entry)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpatialIndexManager::BuildSegmentFromRocksSnapshot invalid arguments");
  }
  const SpatialIndexSpec* spec = index_entry.SpecAs<SpatialIndexSpec>();
  if (spec == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "BuildSegmentFromRocksSnapshot missing SpatialIndexSpec");
  }
  if (cancel_check) {
    if (Status st = cancel_check(); !st.ok()) {
      return st;
    }
  }

  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  const uint32_t sid = table.effective_storage_id_for_read_ts(snapshot_ts);
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);
  const std::vector<LogicalType> full_schema = BuildFullSchema(table);

  auto iter = storage_->NewStorageIterator(prefix, snapshot_ts, prefix,
                                           prefix_end, kOlapScanReadOptions);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpatialIndexManager: null StorageIterator");
  }

  std::vector<SpatialSegmentEntry> entries;
  uint64_t empty_count = 0;
  int32_t uniform_srid = 0;
  uint64_t scanned = 0;

  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if ((++scanned % kYieldEveryRows) == 0u) {
      if (cancel_check) {
        if (Status st = cancel_check(); !st.ok()) {
          return st;
        }
      }
      if (scheduler_ != nullptr &&
          scheduler_->ShouldYieldFast(WorkloadTier::L2_OLAP)) {
        scheduler_->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP);
      }
    }

    const std::string_view logical_key = iter->Key();
    if (logical_key.size() < prefix.size()) {
      continue;
    }

    auto cell_res =
        DecodeGeometryCell(storage_, table, full_schema, col_idx, iter->Value(),
                           snapshot_ts, "Spatial index build");
    if (!cell_res.ok()) {
      return cell_res.status();
    }
    const DecodedGeometryCell& cell = cell_res.value();
    if (cell.is_null) {
      continue;
    }
    uniform_srid = CombineSridSummary(uniform_srid, cell.header.srid);
    if (cell.header.is_empty()) {
      ++empty_count;
      continue;
    }
    entries.push_back(SpatialSegmentEntry{
        .logical_pk = std::string(logical_key.substr(prefix.size())),
        .bbox = cell.header.bbox,
    });
  }

  if (Status st = iter->status(); !st.ok()) {
    return st;
  }
  if (cancel_check) {
    if (Status st = cancel_check(); !st.ok()) {
      return st;
    }
  }
  return SpatialSegment::BuildFromEntries(
      spec->node_capacity, std::move(entries), empty_count, uniform_srid);
}

Result<std::shared_ptr<SpatialSegment>>
SpatialIndexManager::BuildAndPersistNextGenSegment(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& entry, uint64_t snap_ts, uint64_t next_gen,
    uint64_t prev_gen_to_unlink, bool unlink_prev_now,
    uint64_t min_visible_snapshot_ts,
    const std::function<Status()>& cancel_check, bool* io_retired_out) {
  if (io_retired_out != nullptr) {
    *io_retired_out = false;
  }
  auto built =
      BuildSegmentFromRocksSnapshot(*table, entry, snap_ts, cancel_check);
  if (!built.ok()) {
    return built.status();
  }

  const uint64_t artifact_id = entry.sidecar_artifact_id;
  const std::filesystem::path dir = ArtifactDirPath(artifact_id);
  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(artifact_id);
  if (!io_guard) {
    if (io_retired_out != nullptr) {
      *io_retired_out = true;
    }
    return std::shared_ptr<SpatialSegment>{};
  }
  if (cancel_check) {
    if (Status st = cancel_check(); !st.ok()) {
      return st;
    }
  }
  if (Status st = SaveSegmentAndManifest(dir, *built.value(), next_gen, snap_ts,
                                         min_visible_snapshot_ts);
      !st.ok()) {
    return st;
  }
  if (unlink_prev_now && prev_gen_to_unlink != next_gen) {
    RemoveTreeFileQuietly(dir, prev_gen_to_unlink);
  }
  return std::move(built).value();
}

std::shared_ptr<SpatialIndex> SpatialIndexManager::ReserveAndCreateIndex(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    std::shared_ptr<const SpatialSegment> segment, uint64_t applied_ts,
    uint64_t active_gen, ChangeStream::Subscription sub,
    uint64_t min_vis_snap_ts, bool* reserved_out) {
  const uint64_t seg_bytes =
      (segment != nullptr) ? segment->EstimatedMemoryBytes() : 0u;
  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }
  if (reserved_out != nullptr) {
    *reserved_out = reserved;
  }
  return std::make_shared<SpatialIndex>(
      table, index_entry, dir, memory_pool_, reserved ? segment : nullptr,
      applied_ts, active_gen, reserved ? seg_bytes : 0u, std::move(sub),
      min_vis_snap_ts, /*start_evicted=*/!reserved, applied_ts,
      segment ? segment->item_count() : 0u,
      segment ? segment->empty_count() : 0u,
      segment ? segment->uniform_srid() : 0);
}

Status SpatialIndexManager::ReplayTableDeltaRange(
    const std::shared_ptr<SpatialIndex>& idx,
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
    uint64_t max_ts, bool abort_if_not_reloading,
    const std::function<Status(std::string_view logical_pk, uint64_t commit_ts,
                               bool is_delete, std::string_view value)>&
        visitor) const {
  if (min_ts > max_ts || storage_ == nullptr || table == nullptr) {
    return Status::Ok();
  }

  const std::string prefix =
      KeyCodec::EncodeTablePrefix(table->effective_storage_id());
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);
  uint64_t scanned = 0;

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if ((++scanned % kYieldEveryRows) == 0u) {
          if (sync_driver_.IsStopped() ||
              (idx != nullptr &&
               (idx->is_dropping() ||
                (abort_if_not_reloading &&
                 idx->state() != SidecarResidencyState::RELOADING)))) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "spatial delta replay aborted");
          }
          if (scheduler_ != nullptr &&
              scheduler_->ShouldYieldFast(WorkloadTier::L1_INTERACTIVE)) {
            scheduler_->YieldIfHigherPriorityWaiting(
                WorkloadTier::L1_INTERACTIVE);
          }
        }
        if (logical_key.size() < prefix.size()) {
          return Status::Ok();
        }
        return visitor(logical_key.substr(prefix.size()), commit_ts, is_delete,
                       value);
      });
}

Status SpatialIndexManager::ReplayDeltaTailIntoIndex(
    const std::shared_ptr<SpatialIndex>& idx,
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
    uint64_t max_ts) const {
  if (idx == nullptr || table == nullptr) {
    return Status::Ok();
  }
  return ReplayTableDeltaRange(
      idx, table, min_ts, max_ts, /*abort_if_not_reloading=*/false,
      [&](std::string_view pk, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        ChangeEvent ev;
        ev.table_id = table->table_id;
        ev.commit_ts = commit_ts;
        ev.op = is_delete ? ChangeOp::DELETE : ChangeOp::PUT;
        ev.logical_pk.assign(pk.data(), pk.size());
        if (!is_delete) {
          ev.row_payload.assign(value.data(), value.size());
        }
        return idx->ApplySingleEvent(ev, storage_);
      });
}

// =============================================================================
// Prebuild, Open / Recovery, Fresh Build & Prebuilt Activation
// =============================================================================

Status SpatialIndexManager::DoPrebuildSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  const std::filesystem::path dir =
      ArtifactDirPath(index_entry.sidecar_artifact_id);
  auto cleanup_dir = [&]() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  };

  auto built = BuildSegmentFromRocksSnapshot(*table, index_entry, snapshot_ts,
                                             cancel_check);
  if (!built.ok()) {
    cleanup_dir();
    return built.status();
  }

  // Enforce `RootMemoryPool::SPATIAL_INDEX` sub-cap BEFORE persisting/committing
  // so `CREATE INDEX ... USING gist` fails cleanly with `53200`.
  const uint64_t seg_bytes = built.value()->EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(seg_bytes, index_entry.index_id)) {
    cleanup_dir();
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "spatial index exceeds spatial_index_memory_budget_bytes");
  }
  ScopedSidecarReservation guard(memory_pool_, seg_bytes);

  if (Status st =
          SaveSegmentAndManifest(dir, *built.value(), /*gen=*/1u, snapshot_ts,
                                 /*min_visible_snapshot_ts=*/snapshot_ts);
      !st.ok()) {
    cleanup_dir();
    return st;
  }
  return Status::Ok();
}

Result<std::shared_ptr<SpatialIndex>> SpatialIndexManager::DoOpenOrRecoverIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
    ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts, bool is_prebuilt_activation) {
  const std::filesystem::path dir(artifact_dir);
  if (is_prebuilt_activation) {
    return ActivatePrebuiltInternal(std::move(table), index_entry, dir,
                                    std::move(pre_sub), backfill_read_ts,
                                    commit_ts);
  }
  return RecoverSingleIndex(std::move(table), index_entry, dir,
                            std::move(pre_sub), backfill_read_ts);
}

Result<std::shared_ptr<SpatialIndex>> SpatialIndexManager::RecoverSingleIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription sub, uint64_t recovered_ts) {
  const SpatialIndexSpec* spec = index_entry.SpecAs<SpatialIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpatialIndexManager::RecoverSingleIndex invalid");
  }

  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const uint64_t history_low = storage_->FullHistoryTsLow();

  LoadedDiskSnapshot disk = TryLoadValidDiskSnapshot(
      dir, artifact_id, index_entry.index_id, *spec, recovered_ts, history_low,
      "spatial_index_recover_corrupt_snapshot_rebuild");

  uint64_t min_vis_snap_ts =
      std::max(index_entry.created_commit_ts, disk.min_visible_snapshot_ts);
  std::shared_ptr<const SpatialSegment> seg_ptr = std::move(disk.segment);
  uint64_t applied_ts = disk.applied_ts;
  uint64_t active_gen = (disk.disk_gen > 0u) ? disk.disk_gen : 1u;

  if (!disk.loaded) {
    const uint64_t next_gen = (disk.disk_gen > 0u) ? (disk.disk_gen + 1u) : 1u;
    min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
    bool io_retired = false;
    auto built = BuildAndPersistNextGenSegment(
        table, index_entry, recovered_ts, next_gen, disk.disk_gen,
        /*unlink_prev_now=*/true, min_vis_snap_ts, nullptr, &io_retired);
    if (!built.ok()) {
      sub.Close();
      return built.status();
    }
    if (io_retired || built.value() == nullptr) {
      sub.Close();
      return std::shared_ptr<SpatialIndex>{};
    }
    seg_ptr = std::move(built).value();
    applied_ts = recovered_ts;
    active_gen = next_gen;
  } else if (applied_ts < recovered_ts) {
    // `ForEachRawDataDeltaInRange` collapses multiple versions per key in
    // `(applied_ts, recovered_ts]`.
    min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
  }

  bool reserved = false;
  auto sidx = ReserveAndCreateIndex(table, index_entry, dir, std::move(seg_ptr),
                                    applied_ts, active_gen, std::move(sub),
                                    min_vis_snap_ts, &reserved);

  if (reserved && disk.loaded && applied_ts < recovered_ts) {
    Status st =
        ReplayDeltaTailIntoIndex(sidx, table, applied_ts + 1u, recovered_ts);
    if (!st.ok()) {
      if (ToastCodec::IsMissingBlobError(st)) {
        // Release the partial pre-rebuild index before rebuilding cleanly from
        // a fresh Dekker-fenced snapshot so no half-recovered state is exposed.
        RSQL_LOG(OPS, WARN, "spatial_index_recovery_tail_blob_gc_rebuild",
                 KV("index_id", index_entry.index_id),
                 KV("artifact_id", artifact_id), KV("err", st.message()));
        sidx->MarkDroppingAndClose();

        ChangeStream::Subscription fresh_sub;
        const uint64_t rebuild_ts =
            SubscribeWithDekkerTs(table->table_id, &fresh_sub);
        const uint64_t next_gen = active_gen + 1u;
        min_vis_snap_ts = std::max(min_vis_snap_ts, rebuild_ts);
        bool io_retired = false;
        auto built = BuildAndPersistNextGenSegment(
            table, index_entry, rebuild_ts, next_gen, active_gen,
            /*unlink_prev_now=*/true, min_vis_snap_ts, nullptr, &io_retired);
        if (!built.ok()) {
          fresh_sub.Close();
          return built.status();
        }
        if (io_retired || built.value() == nullptr) {
          fresh_sub.Close();
          return std::shared_ptr<SpatialIndex>{};
        }
        return ReserveAndCreateIndex(
            table, index_entry, dir, std::move(built).value(), rebuild_ts,
            next_gen, std::move(fresh_sub), min_vis_snap_ts, nullptr);
      }
      sidx->MarkDroppingAndClose();
      return st;
    }

    if (sidx->state() == SidecarResidencyState::EVICTED) {
      std::lock_guard<std::mutex> slk(sidx->sync_mutex());
      sidx->subscription().Close();
    } else {
      sidx->AdvanceVisibleTs(recovered_ts);
    }
  }

  return sidx;
}

Result<std::shared_ptr<SpatialIndex>>
SpatialIndexManager::ActivatePrebuiltInternal(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  const SpatialIndexSpec* spec = index_entry.SpecAs<SpatialIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid spatial index");
  }

  LoadedDiskSnapshot disk = TryLoadValidDiskSnapshot(
      dir, index_entry.sidecar_artifact_id, index_entry.index_id, *spec,
      backfill_read_ts, /*history_low=*/0u,
      "spatial_index_activate_corrupt_snapshot");
  if (!disk.loaded || disk.segment == nullptr) {
    pre_backfill_sub.Close();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ActivatePrebuiltIndex: missing or invalid prebuilt spatial artifact");
  }

  const uint64_t initial_min_vis =
      std::max(backfill_read_ts, disk.min_visible_snapshot_ts);
  bool reserved = false;
  auto sidx = ReserveAndCreateIndex(
      table, index_entry, dir, std::move(disk.segment), backfill_read_ts,
      disk.disk_gen, std::move(pre_backfill_sub), initial_min_vis, &reserved);
  if (!reserved) {
    return sidx;
  }

  // Drain concurrent commits in `(backfill_read_ts, commit_ts]` from
  // `pre_backfill_sub`, falling back to Dekker-fenced RocksDB tail replay.
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  bool need_tail_replay = false;
  if (cs != nullptr && sidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(sidx->sync_mutex());
    (void)DrainStreamBatchesLocked(cs, sidx, backfill_read_ts,
                                   /*clear_delta_on_error=*/true,
                                   &need_tail_replay);
  } else {
    need_tail_replay = (commit_ts > backfill_read_ts);
  }

  if (need_tail_replay) {
    // Dekker fence: subscribe strictly BEFORE fetching live `TableCatalogEntry`
    // so concurrent `ALTER TABLE` + `INSERT` commits cannot outpace the
    // fetched schema version during tail replay (matching `DoResyncOne` /
    // `DoReloadOne`).
    ChangeStream::Subscription fresh_sub;
    uint64_t tail_end = commit_ts;
    if (cs != nullptr) {
      const uint64_t attached =
          SubscribeWithDekkerTs(table->table_id, &fresh_sub);
      tail_end = std::max(commit_ts, attached);
    }

    std::shared_ptr<const TableCatalogEntry> replay_tbl;
    const IndexCatalogEntry* e = nullptr;
    if (FetchLiveTableAndEntry(table->table_id, index_entry.index_id,
                               index_entry.sidecar_artifact_id, &replay_tbl,
                               &e)) {
      sidx->RefreshTable(replay_tbl, e->key_columns[0].col_idx);
    } else {
      replay_tbl = table;
    }

    std::unique_lock<std::mutex> slk(sidx->sync_mutex());
    if (cs != nullptr) {
      sidx->subscription().Close();
      sidx->subscription() = std::move(fresh_sub);
    }
    if (tail_end > backfill_read_ts) {
      if (storage_ == nullptr ||
          backfill_read_ts + 1u < storage_->FullHistoryTsLow()) {
        slk.unlock();
        sidx->MarkDroppingAndClose();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "spatial activation tail history pruned; caller must fall back to "
            "post-commit rebuild");
      }
      if (Status st = ReplayDeltaTailIntoIndex(sidx, replay_tbl,
                                               backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        slk.unlock();
        sidx->MarkDroppingAndClose();
        return st;
      }
    }
    if (sidx->state() == SidecarResidencyState::EVICTED) {
      sidx->subscription().Close();
    } else if (tail_end > backfill_read_ts) {
      // `ReplayDeltaTailIntoIndex` collapses multiple versions per key in
      // `(backfill_read_ts, tail_end]`, so older snapshots must fall back.
      sidx->AdvanceMinVisibleSnapshotTs(tail_end);
      sidx->AdvanceVisibleTs(tail_end);
    }
  } else if (sidx->state() == SidecarResidencyState::READY &&
             commit_ts > sidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             sidx->visible_ts()))) {
    sidx->AdvanceVisibleTs(commit_ts);
  }

  return sidx;
}

Result<std::shared_ptr<SpatialIndex>> SpatialIndexManager::DoBuildFreshIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
    ChangeStream::Subscription sub, uint64_t snap_ts) {
  bool io_retired = false;
  auto built = BuildAndPersistNextGenSegment(
      table, index_entry, snap_ts, /*next_gen=*/1u, /*prev_gen_to_unlink=*/0u,
      /*unlink_prev_now=*/false, /*min_visible_snapshot_ts=*/snap_ts, nullptr,
      &io_retired);
  if (!built.ok()) {
    sub.Close();
    return built.status();
  }
  if (io_retired || built.value() == nullptr) {
    sub.Close();
    return std::shared_ptr<SpatialIndex>{};
  }

  return ReserveAndCreateIndex(
      table, index_entry, std::filesystem::path(artifact_dir),
      std::move(built).value(), snap_ts,
      /*active_gen=*/1u, std::move(sub), snap_ts, nullptr);
}

// =============================================================================
// Resync Rebuild & Single-Flight Cold Reload
// =============================================================================

Status SpatialIndexManager::DoResyncOne(
    const std::shared_ptr<SpatialIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->is_dropping()) {
    return Status::Ok();
  }

  // Precondition: caller holds `idx->sync_mutex()` continuously across
  // `DrainStreamBatchesLocked` through `FinishResync` / `AbortResyncToEvicted`.
  uint64_t resync_epoch = 0;
  if (!idx->MarkResyncing(&resync_epoch)) {
    return Status::Ok();
  }
  struct ResyncGuard {
    std::shared_ptr<SpatialIndex> target;
    uint64_t epoch = 0;
    bool committed = false;
    ~ResyncGuard() noexcept {
      if (!committed && target != nullptr) {
        target->AbortResyncToEvicted(epoch);
      }
    }
  } resync_guard{idx, resync_epoch, false};

  // Dekker fence: subscribe BEFORE fetching live `TableCatalogEntry`.
  ChangeStream::Subscription new_sub;
  const uint64_t snap_ts = SubscribeWithDekkerTs(idx->table_id(), &new_sub);

  std::shared_ptr<const TableCatalogEntry> table;
  const IndexCatalogEntry* entry = nullptr;
  if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                              idx->artifact_id(), &table, &entry)) {
    new_sub.Close();
    return Status::Ok();
  }
  idx->RefreshTable(table, entry->key_columns[0].col_idx);

  const uint64_t old_gen = idx->active_gen();
  const uint64_t new_gen = old_gen + 1u;
  const uint64_t new_min_vis_ts =
      std::max(idx->min_visible_snapshot_ts(), snap_ts);

  bool io_retired = false;
  auto built = BuildAndPersistNextGenSegment(
      table, *entry, snap_ts, new_gen, old_gen, /*unlink_prev_now=*/false,
      new_min_vis_ts,
      [this, &idx]() -> Status {
        return (sync_driver_.IsStopped() || idx->is_dropping())
                   ? Status::Error(SqlState::QUERY_CANCELED,
                                   "spatial index resync aborted")
                   : Status::Ok();
      },
      &io_retired);
  if (!built.ok()) {
    new_sub.Close();
    return built.status();
  }
  if (io_retired) {
    new_sub.Close();
    return Status::Ok();
  }

  // `manifest.bin` is now durably committed on disk at `snap_ts`. Advance
  // `min_visible_snapshot_ts_` immediately BEFORE budget reservation checks so
  // even an `EVICTED` abort retains the watermark floor across future reloads.
  idx->AdvanceMinVisibleSnapshotTs(new_min_vis_ts);
  if (idx->is_dropping()) {
    new_sub.Close();
    return Status::Ok();
  }

  const std::shared_ptr<const SpatialSegment> seg_ptr =
      std::move(built).value();
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();

  // Release stale `RESYNCING` resident buffers before reserving `seg_bytes` so
  // large indexes (>50% sub-cap) do not double-count old + new allocations.
  idx->ReleaseResidentForResync();
  if (!TryReserveWithLruEviction(seg_bytes, idx->index_id())) {
    new_sub.Close();
    if (old_gen != new_gen) {
      RemoveTreeFileQuietly(idx->artifact_dir(), old_gen);
    }
    return Status::Ok();
  }

  resync_guard.committed = true;
  if (idx->FinishResync(resync_epoch, std::move(seg_ptr), snap_ts, new_gen,
                        seg_bytes, std::move(new_sub), new_min_vis_ts) &&
      old_gen != new_gen) {
    RemoveTreeFileQuietly(idx->artifact_dir(), old_gen);
  }
  return Status::Ok();
}

Status SpatialIndexManager::DoReloadOne(
    const std::shared_ptr<SpatialIndex>& idx, uint64_t reload_epoch) {
  auto reload_aborted = [&]() noexcept {
    return sync_driver_.IsStopped() || idx == nullptr || idx->is_dropping() ||
           idx->state() != SidecarResidencyState::RELOADING;
  };
  if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping() ||
      storage_ == nullptr || txn_mgr_ == nullptr || catalog_ == nullptr) {
    if (idx != nullptr) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    }
    return Status::Ok();
  }

  // Dekker fence: subscribe strictly BEFORE fetching live `TableCatalogEntry`.
  ChangeStream::Subscription new_sub;
  const uint64_t recovered_ts =
      SubscribeWithDekkerTs(idx->table_id(), &new_sub);
  if (txn_mgr_->change_stream() != nullptr && !new_sub.is_open()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }
  struct SubGuard {
    ChangeStream::Subscription* sub = nullptr;
    ~SubGuard() noexcept {
      if (sub != nullptr) {
        sub->Close();
      }
    }
  } sub_guard{&new_sub};

  std::shared_ptr<const TableCatalogEntry> table;
  const IndexCatalogEntry* entry = nullptr;
  if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                              idx->artifact_id(), &table, &entry)) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }
  const SpatialIndexSpec* spec = entry->SpecAs<SpatialIndexSpec>();
  idx->RefreshTable(table, entry->key_columns[0].col_idx);

  const uint64_t artifact_id = entry->sidecar_artifact_id;
  const std::filesystem::path& dir = idx->artifact_dir();

  LoadedDiskSnapshot disk =
      TryLoadValidDiskSnapshot(dir, artifact_id, idx->index_id(), *spec,
                               recovered_ts, storage_->FullHistoryTsLow(),
                               "spatial_index_reload_corrupt_snapshot_rebuild");

  std::shared_ptr<const SpatialSegment> seg_ptr = std::move(disk.segment);
  uint64_t disk_applied_ts = disk.applied_ts;
  uint64_t disk_gen = (disk.disk_gen > 0u) ? disk.disk_gen : 1u;
  uint64_t min_vis_ts =
      std::max(idx->min_visible_snapshot_ts(), disk.min_visible_snapshot_ts);
  bool loaded_from_disk = disk.loaded;
  if (loaded_from_disk && disk.min_visible_snapshot_ts > 0u) {
    idx->AdvanceMinVisibleSnapshotTs(min_vis_ts);
  }

  auto rebuild_and_persist_snapshot = [&]() -> bool {
    const uint64_t prev_gen = std::max(idx->active_gen(), disk.disk_gen);
    const uint64_t next_gen = prev_gen + 1u;
    const uint64_t persisted_min_vis_ts = std::max(min_vis_ts, recovered_ts);
    bool io_retired = false;
    auto built = BuildAndPersistNextGenSegment(
        table, *entry, recovered_ts, next_gen, prev_gen,
        /*unlink_prev_now=*/true, persisted_min_vis_ts,
        [&]() -> Status {
          return reload_aborted()
                     ? Status::Error(SqlState::QUERY_CANCELED,
                                     "spatial index reload aborted")
                     : Status::Ok();
        },
        &io_retired);
    if (!built.ok() || io_retired) {
      if (io_retired) {
        idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      } else {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  built.status().message());
      }
      return false;
    }

    // `manifest.bin` is now durably committed on disk at `recovered_ts`.
    // Advance `min_visible_snapshot_ts_` immediately BEFORE budget checks so
    // any `EVICTED` abort retains the watermark floor.
    min_vis_ts = persisted_min_vis_ts;
    idx->AdvanceMinVisibleSnapshotTs(min_vis_ts);
    if (reload_aborted()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      return false;
    }

    seg_ptr = std::move(built).value();
    disk_applied_ts = recovered_ts;
    disk_gen = next_gen;
    loaded_from_disk = false;
    return true;
  };

  if (!loaded_from_disk && !rebuild_and_persist_snapshot()) {
    return Status::Ok();
  }

  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->SpatialIndexLimitBytes() : 0u;
  auto exceeds_budget = [&](uint64_t seg_b, uint64_t delta_b,
                            const char* msg) -> bool {
    if (budget_limit > 0u && (seg_b + delta_b) > budget_limit) {
      RSQL_LOG(OPS, WARN, "spatial_index_reload_exceeds_budget",
               KV("index_id", idx->index_id()), KV("segment_bytes", seg_b),
               KV("delta_bytes", delta_b), KV("limit_bytes", budget_limit));
      idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs, msg);
      return true;
    }
    return false;
  };

  uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  if (exceeds_budget(seg_bytes, 0u, "spatial segment exceeds memory limit")) {
    return Status::Ok();
  }

  SpatialDeltaStore local_delta;
  if (disk_applied_ts < recovered_ts) {
    const std::vector<LogicalType> full_schema = BuildFullSchema(*table);
    const uint32_t col_idx = entry->key_columns[0].col_idx;
    Status st = ReplayTableDeltaRange(
        idx, table, disk_applied_ts + 1u, recovered_ts,
        /*abort_if_not_reloading=*/true,
        [&](std::string_view pk, uint64_t commit_ts, bool is_delete,
            std::string_view value) -> Status {
          return DecodeDeltaCellIntoStore(storage_, *table, full_schema,
                                          col_idx, pk, commit_ts, is_delete,
                                          value, &local_delta);
        });
    if (!st.ok()) {
      if (!loaded_from_disk ||
          (!ToastCodec::IsMissingBlobError(st) &&
           storage_->FullHistoryTsLow() <= disk_applied_ts + 1u)) {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return Status::Ok();
      }
      RSQL_LOG(OPS, WARN, "spatial_index_reload_tail_pruned_rebuild",
               KV("index_id", idx->index_id()), KV("artifact_id", artifact_id),
               KV("disk_applied_ts", disk_applied_ts),
               KV("history_low", storage_->FullHistoryTsLow()));
      if (!rebuild_and_persist_snapshot()) {
        return Status::Ok();
      }
      seg_bytes = seg_ptr->EstimatedMemoryBytes();
      if (exceeds_budget(seg_bytes, 0u,
                         "spatial segment exceeds memory limit")) {
        return Status::Ok();
      }
      local_delta.Clear();
    } else if (!local_delta.Empty()) {
      min_vis_ts = std::max(min_vis_ts, recovered_ts);
    }
  }

  const uint64_t delta_bytes = local_delta.EstimatedMemoryBytes();
  const uint64_t total_bytes = seg_bytes + delta_bytes;
  if (exceeds_budget(seg_bytes, delta_bytes,
                     "spatial segment + delta exceeds memory limit")) {
    return Status::Ok();
  }
  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "spatial_index memory pool exhausted");
    return Status::Ok();
  }
  ScopedSidecarReservation bytes_guard(memory_pool_, total_bytes);
  if (reload_aborted()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }

  bytes_guard.Disarm();
  sub_guard.sub = nullptr;
  if (idx->FinishReload(reload_epoch, std::move(seg_ptr),
                        std::move(local_delta), disk_applied_ts, recovered_ts,
                        disk_gen, seg_bytes, delta_bytes, std::move(new_sub),
                        min_vis_ts)) {
    RSQL_LOG(OPS, INFO, "spatial_index_reloaded",
             KV("index_id", idx->index_id()), KV("artifact_id", artifact_id),
             KV("loaded_from_disk", loaded_from_disk),
             KV("applied_ts", disk_applied_ts), KV("visible_ts", recovered_ts),
             KV("segment_bytes", seg_bytes), KV("delta_bytes", delta_bytes),
             KV("reload_count", idx->reload_count()));
    WakeSync();
  }
  return Status::Ok();
}

}  // namespace rocksql
