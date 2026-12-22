// =============================================================================
// spatial_index/spatial_index_manager.cpp — Per-Database STR-Tree Sidecar Mgr
// =============================================================================

#include "spatial_index/spatial_index_manager.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/atomic_file.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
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
constexpr uint64_t kReloadFailBackoffNs = 1'000'000'000ULL;

[[nodiscard]] const IndexCatalogEntry* FindMatchingSpatialEntry(
    const TableCatalogEntry& table, uint32_t index_id,
    uint64_t artifact_id) noexcept {
  for (const IndexCatalogEntry& e : table.indexes) {
    if (e.index_id == index_id && e.IsGist() &&
        e.sidecar_artifact_id == artifact_id && !e.key_columns.empty()) {
      return &e;
    }
  }
  return nullptr;
}

[[nodiscard]] bool ValidateSpatialIndexColumns(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry) {
  if (!index_entry.IsGist() || index_entry.key_columns.empty()) return false;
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
  for (const ColumnDef& col : table.columns) full_schema.push_back(col.type);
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
  if (!row_res.ok()) return row_res.status();
  const Value& cell = row_res.value()[0];
  if (cell.IsNull()) return DecodedGeometryCell{.is_null = true};
  if (cell.Type().id != TypeId::GEOMETRY) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "{}: expected GEOMETRY column, got {}", context_label,
                          cell.Type().Name());
  }
  auto hdr_res = geometry_codec::ReadHeader(cell.GetGeometryBytes());
  if (!hdr_res.ok()) return hdr_res.status();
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
  const uint64_t snap_ts =
      std::max(commit_ts, storage != nullptr ? storage->FullHistoryTsLow() : 0u);
  auto cell_res = DecodeGeometryCell(storage, table, full_schema, col_idx,
                                     value, snap_ts, "Spatial index reload");
  if (!cell_res.ok()) return cell_res.status();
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

[[nodiscard]] Status SaveSegmentAndManifest(
    const std::filesystem::path& dir, const SpatialSegment& seg,
    uint64_t gen, uint64_t applied_ts, uint64_t min_visible_snapshot_ts) {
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
  if (!man_res.ok()) return out;

  const SpatialManifest& man = man_res.value();
  out.disk_gen = man.active_gen;
  const bool meta_ok =
      man.active_gen > 0u &&
      man.tree_filename == spatial_format::TreeFileName(man.active_gen);
  // Reject checkpoints ahead of recovered RocksDB timeline (`sync_wal=false`)
  // and require MVCC history across `(applied_ts, recovered_ts]`.
  const bool history_ok = (man.applied_ts <= recovered_ts) &&
                          ((man.applied_ts == recovered_ts) ||
                           (man.applied_ts + 1u >= history_low));
  if (!meta_ok || !history_ok) return out;

  auto seg_res = SpatialSegment::LoadFromFile(dir / man.tree_filename);
  if (seg_res.ok() &&
      seg_res.value()->node_capacity() == spec.node_capacity &&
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
// ArtifactIoGate — Coordinates Disk Writers Against Deferred Drop Reclamation
// =============================================================================

struct SpatialIndexManager::ArtifactIoGate {
  struct WriteGuard {
    WriteGuard(ArtifactIoGate* gate, uint64_t artifact_id)
        : gate_((gate != nullptr && gate->TryBegin(artifact_id)) ? gate
                                                                 : nullptr),
          artifact_id_(artifact_id) {}
    ~WriteGuard() noexcept {
      if (gate_ != nullptr) gate_->EndWrite(artifact_id_);
    }
    WriteGuard(const WriteGuard&) = delete;
    WriteGuard& operator=(const WriteGuard&) = delete;
    [[nodiscard]] explicit operator bool() const noexcept {
      return gate_ != nullptr;
    }
    ArtifactIoGate* gate_ = nullptr;
    uint64_t artifact_id_ = 0;
  };

  void MarkRetired(uint64_t aid) {
    if (aid == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    retired_.insert(aid);
  }
  void MarkRetiredAndWait(uint64_t aid) {
    if (aid == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    retired_.insert(aid);
    cv_.wait(lk, [&]() {
      const auto it = active_writers_.find(aid);
      return it == active_writers_.end() || it->second == 0u;
    });
  }

 private:
  [[nodiscard]] bool TryBegin(uint64_t aid) {
    std::lock_guard<std::mutex> lk(mu_);
    if (retired_.contains(aid)) return false;
    ++active_writers_[aid];
    return true;
  }
  void EndWrite(uint64_t aid) noexcept {
    bool notify = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (const auto it = active_writers_.find(aid); it != active_writers_.end()) {
        if (it->second <= 1u) {
          active_writers_.erase(it);
          notify = true;
        } else {
          --it->second;
        }
      }
    }
    if (notify) cv_.notify_all();
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_set<uint64_t> retired_;
  std::unordered_map<uint64_t, uint32_t> active_writers_;
};

// =============================================================================
// Construction, Destruction & Directory Paths
// =============================================================================

SpatialIndexManager::SpatialIndexManager(StorageAccess* storage,
                                         TxnManager* txn_mgr, Catalog* catalog,
                                         RootMemoryPool* memory_pool,
                                         CooperativeScheduler* scheduler,
                                         SpatialIndexManagerConfig config)
    : storage_(storage),
      txn_mgr_(txn_mgr),
      catalog_(catalog),
      memory_pool_(memory_pool),
      scheduler_(scheduler),
      config_(config),
      artifact_io_gate_(std::make_unique<ArtifactIoGate>()),
      sync_driver_(
          scheduler, kSyncFairKey, kCompactFairKey,
          [this]() { (void)SyncAllNow(); },
          [this](uint64_t safe_gc_ts) {
            (void)CompactEligible(safe_gc_ts, /*schedule_async=*/false);
          }) {}

SpatialIndexManager::~SpatialIndexManager() noexcept {
  Stop();
}

std::filesystem::path SpatialIndexManager::SpatialRootDir() const {
  if (storage_ == nullptr) {
    return {};
  }
  return std::filesystem::path(storage_->data_dir()) / "spatial_index";
}

std::filesystem::path SpatialIndexManager::ArtifactDirPath(
    uint64_t artifact_id) const {
  return SpatialRootDir() / ("si_" + std::to_string(artifact_id));
}

void SpatialIndexManager::Stop() noexcept {
  sync_driver_.StopAndDrain();

  std::vector<std::shared_ptr<SpatialIndex>> all;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    all.reserve(indexes_.size());
    for (auto& [iid, idx] : indexes_) {
      (void)iid;
      all.push_back(std::move(idx));
    }
    indexes_.clear();
    active_index_count_.store(0u, std::memory_order_release);
  }

  for (const auto& idx : all) {
    if (idx != nullptr) {
      idx->MarkDropping();
    }
  }
}

// =============================================================================
// Registry Lookup & Publication
// =============================================================================

std::shared_ptr<SpatialIndex> SpatialIndexManager::GetIndex(
    uint32_t index_id) const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  const auto it = indexes_.find(index_id);
  return (it != indexes_.end()) ? it->second : nullptr;
}

std::vector<std::shared_ptr<SpatialIndex>>
SpatialIndexManager::SnapshotAllIndexes() const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  std::vector<std::shared_ptr<SpatialIndex>> out;
  out.reserve(indexes_.size());
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr) {
      out.push_back(idx);
    }
  }
  return out;
}

bool SpatialIndexManager::FetchLiveTableAndEntry(
    uint32_t table_id, uint32_t index_id, uint64_t artifact_id,
    std::shared_ptr<const TableCatalogEntry>* table_out,
    const IndexCatalogEntry** entry_out,
    const SpatialIndexSpec** spec_out) const {
  if (catalog_ == nullptr || table_out == nullptr || entry_out == nullptr) {
    return false;
  }
  auto tbl_res = catalog_->GetTableById(table_id);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return false;
  }
  *table_out = std::move(tbl_res).value();
  *entry_out = FindMatchingSpatialEntry(**table_out, index_id, artifact_id);
  if (*entry_out == nullptr ||
      !ValidateSpatialIndexColumns(**table_out, **entry_out)) {
    return false;
  }
  const SpatialIndexSpec* spec = (*entry_out)->SpecAs<SpatialIndexSpec>();
  if (spec == nullptr) {
    return false;
  }
  if (spec_out != nullptr) {
    *spec_out = spec;
  }
  return true;
}

uint64_t SpatialIndexManager::SubscribeWithDekkerTs(
    uint32_t table_id, ChangeStream::Subscription* sub_out) const {
  ChangeStream* cs = (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  if (cs != nullptr && sub_out != nullptr) {
    *sub_out = cs->Subscribe({table_id});
    return sub_out->attached_visible_ts();
  }
  if (sub_out != nullptr) {
    sub_out->Close();
  }
  return (txn_mgr_ != nullptr) ? txn_mgr_->CurrentTimestamp() : 0u;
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
  ArtifactIoGate::WriteGuard io_guard(artifact_io_gate_.get(), artifact_id);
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

void SpatialIndexManager::RetireAndDrop(
    std::span<const std::shared_ptr<SpatialIndex>> dropped) noexcept {
  for (const auto& d : dropped) {
    if (d != nullptr) {
      artifact_io_gate_->MarkRetired(d->artifact_id());
      d->MarkDropping();
    }
  }
}

bool SpatialIndexManager::RegisterIndexIfLive(std::shared_ptr<SpatialIndex> idx) {
  if (idx == nullptr) {
    return false;
  }

  // Verify `(index_id, artifact_id)` still exists in live `Catalog` BEFORE
  // taking `registry_mu_` (preserving lock order).
  if (catalog_ != nullptr) {
    std::shared_ptr<const TableCatalogEntry> live_tbl;
    const IndexCatalogEntry* live_entry = nullptr;
    if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                                idx->artifact_id(), &live_tbl, &live_entry)) {
      idx->MarkDropping();
      return false;
    }
  }

  std::shared_ptr<SpatialIndex> replaced;
  bool rejected = false;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    const uint32_t iid = idx->index_id();
    const uint32_t tid = idx->table_id();
    const uint64_t aid = idx->artifact_id();

    if (dropped_index_ids_.contains(iid) || dropped_table_ids_.contains(tid) ||
        retired_artifact_ids_.contains(aid)) {
      rejected = true;
    } else if (const auto latest_it = latest_artifact_by_index_.find(iid);
               latest_it != latest_artifact_by_index_.end() &&
               latest_it->second > aid) {
      rejected = true;
    } else {
      auto it = indexes_.find(iid);
      if (it != indexes_.end()) {
        if (it->second != nullptr && it->second->artifact_id() > aid) {
          rejected = true;
        } else {
          replaced = std::move(it->second);
          it->second = std::move(idx);
          latest_artifact_by_index_[iid] = aid;
        }
      } else {
        indexes_.emplace(iid, std::move(idx));
        latest_artifact_by_index_[iid] = aid;
      }
      active_index_count_.store(indexes_.size(), std::memory_order_release);
    }
  }

  if (rejected) {
    idx->MarkDropping();
    return false;
  }
  if (replaced != nullptr) {
    artifact_io_gate_->MarkRetired(replaced->artifact_id());
    replaced->MarkDropping();
  }
  return true;
}

// =============================================================================
// Memory Budget & Deterministic LRU Eviction
// =============================================================================

bool SpatialIndexManager::TryReserveWithLruEviction(uint64_t bytes,
                                                    uint32_t exclude_index_id) {
  if (memory_pool_ == nullptr || bytes == 0u) {
    return true;
  }

  const uint64_t limit = memory_pool_->SpatialIndexLimitBytes();
  if (limit > 0u && bytes > limit) {
    return false;
  }
  if (memory_pool_->ReserveSpatialIndex(bytes)) {
    return true;
  }

  const std::vector<std::shared_ptr<SpatialIndex>> all = SnapshotAllIndexes();
  if (all.empty()) {
    return false;
  }

  struct CandidateInfo {
    std::shared_ptr<SpatialIndex> index;
    uint64_t captured_epoch = 0;
    size_t candidate_pos = 0;
  };
  ankerl::unordered_dense::map<uint64_t, CandidateInfo> info_by_id;
  info_by_id.reserve(all.size());
  std::vector<LruEvictionCandidate> candidates;
  candidates.reserve(all.size());
  uint64_t total_evictable_bytes = 0;

  for (const auto& idx : all) {
    if (idx == nullptr) continue;
    const uint64_t bytes_used = idx->tracked_bytes();
    const bool evictable = !idx->is_dropping() &&
                           idx->state() == SidecarResidencyState::READY &&
                           bytes_used > 0u;
    if (evictable && idx->index_id() != exclude_index_id) {
      total_evictable_bytes += bytes_used;
    }
    info_by_id.emplace(
        idx->index_id(),
        CandidateInfo{idx, idx->residency_epoch(), candidates.size()});
    candidates.push_back(LruEvictionCandidate{
        .id = idx->index_id(),
        .resident_bytes = bytes_used,
        .last_access_ns = idx->last_access_ns(),
        .evictable = evictable,
    });
  }

  // Never evict healthy siblings when even evicting all eligible candidates
  // cannot cover `bytes`.
  if (limit > 0u) {
    const uint64_t cur_used = memory_pool_->SpatialIndexBytes();
    const uint64_t headroom = (limit > cur_used) ? (limit - cur_used) : 0u;
    if (headroom + total_evictable_bytes < bytes) return false;
  }

  for (size_t pass = 0; pass < candidates.size(); ++pass) {
    const std::vector<uint64_t> victim_ids =
        SelectLruEvictionVictims(candidates, bytes, exclude_index_id);
    if (victim_ids.empty()) break;

    for (uint64_t vid : victim_ids) {
      const auto it = info_by_id.find(vid);
      if (it == info_by_id.end() || it->second.index == nullptr) continue;
      candidates[it->second.candidate_pos].evictable = false;
      const std::shared_ptr<SpatialIndex>& victim = it->second.index;

      // Try-lock `sync_mutex()` so LRU eviction never stalls on compaction/
      // resync and never races on disk files during immediate reload.
      std::unique_lock<std::mutex> slk(victim->sync_mutex(), std::try_to_lock);
      if (!slk.owns_lock() || victim->is_dropping() ||
          victim->state() != SidecarResidencyState::READY ||
          victim->tracked_bytes() == 0u) {
        continue;
      }
      if (victim->IsDirty()) {
        (void)CompactOneIndexLocked(victim, /*force=*/true);
      }
      if (victim->TryEvictIfClean(it->second.captured_epoch) ||
          victim->state() == SidecarResidencyState::EVICTED) {
        victim->subscription().Close();
      }
      if (memory_pool_->ReserveSpatialIndex(bytes)) return true;
    }
  }
  return memory_pool_->ReserveSpatialIndex(bytes);
}

// =============================================================================
// Shared Snapshot Builder & Delta Tail Replay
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
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BuildSegmentFromRocksSnapshot missing SpatialIndexSpec");
  }
  if (cancel_check) {
    if (Status st = cancel_check(); !st.ok()) return st;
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
        if (Status st = cancel_check(); !st.ok()) return st;
      }
      if (scheduler_ != nullptr &&
          scheduler_->ShouldYieldFast(WorkloadTier::L2_OLAP)) {
        scheduler_->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP);
      }
    }

    const std::string_view logical_key = iter->Key();
    if (logical_key.size() < prefix.size()) continue;

    auto cell_res = DecodeGeometryCell(
        storage_, table, full_schema, col_idx, iter->Value(), snapshot_ts,
        "Spatial index build");
    if (!cell_res.ok()) return cell_res.status();
    const DecodedGeometryCell& cell = cell_res.value();
    if (cell.is_null) continue;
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

  if (Status st = iter->status(); !st.ok()) return st;
  if (cancel_check) {
    if (Status st = cancel_check(); !st.ok()) return st;
  }
  return SpatialSegment::BuildFromEntries(
      spec->node_capacity, std::move(entries), empty_count, uniform_srid);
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
// Zero-WAL Startup Recovery
// =============================================================================

Status SpatialIndexManager::RecoverOnOpen() {
  if (storage_ == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  const std::filesystem::path root_dir = SpatialRootDir();
  if (!root_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(root_dir, ec);
    if (ec && !std::filesystem::exists(root_dir)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "SpatialIndexManager::RecoverOnOpen create_directories failed: {}",
          ec.message());
    }
  }

  struct PendingRecover {
    std::shared_ptr<const TableCatalogEntry> table;
    IndexCatalogEntry index_entry;
    SpatialIndexSpec spec;
  };
  std::vector<PendingRecover> to_recover;
  std::unordered_set<uint64_t> owned_artifact_ids;

  for (const auto& tbl : catalog_->ListTables()) {
    if (tbl == nullptr) continue;
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      const SpatialIndexSpec* spec = idx.SpecAs<SpatialIndexSpec>();
      if (!idx.IsGist() || idx.sidecar_artifact_id == 0 || spec == nullptr ||
          !ValidateSpatialIndexColumns(*tbl, idx)) {
        continue;
      }
      owned_artifact_ids.insert(idx.sidecar_artifact_id);
      to_recover.push_back(PendingRecover{tbl, idx, *spec});
    }
  }

  // Retain pending `DeferredDropQueue` `SPATIAL_INDEX` artifacts.
  if (DeferredDropQueue* drop_q = catalog_->deferred_drop_queue();
      drop_q != nullptr) {
    for (uint64_t aid :
         drop_q->CollectPendingSidecarArtifacts(SidecarKind::SPATIAL_INDEX)) {
      owned_artifact_ids.insert(aid);
    }
  }

  // Sweep stray `.tmp*` entries and orphaned `si_<id>` directories atomically.
  (void)atomic_file::SweepOrphanPrefixDirs(root_dir, "si_", [&](uint64_t id) {
    return owned_artifact_ids.contains(id);
  });
  for (const PendingRecover& item : to_recover) {
    (void)atomic_file::SweepTempFiles(
        ArtifactDirPath(item.index_entry.sidecar_artifact_id));
  }

  const uint64_t history_low = storage_->FullHistoryTsLow();

  for (const PendingRecover& item : to_recover) {
    const uint64_t artifact_id = item.index_entry.sidecar_artifact_id;
    const std::filesystem::path dir = ArtifactDirPath(artifact_id);

    // Dekker fence: subscribe strictly BEFORE sampling `recovered_ts`.
    ChangeStream::Subscription sub;
    const uint64_t recovered_ts =
        SubscribeWithDekkerTs(item.table->table_id, &sub);

    LoadedDiskSnapshot disk = TryLoadValidDiskSnapshot(
        dir, artifact_id, item.index_entry.index_id, item.spec, recovered_ts,
        history_low, "spatial_index_recover_corrupt_snapshot_rebuild");

    uint64_t min_vis_snap_ts = std::max(item.index_entry.created_commit_ts,
                                        disk.min_visible_snapshot_ts);
    std::shared_ptr<const SpatialSegment> seg_ptr = std::move(disk.segment);
    uint64_t applied_ts = disk.applied_ts;
    uint64_t active_gen = disk.disk_gen > 0 ? disk.disk_gen : 1u;

    if (!disk.loaded) {
      const uint64_t next_gen = (disk.disk_gen > 0) ? (disk.disk_gen + 1u) : 1u;
      min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
      auto built = BuildAndPersistNextGenSegment(
          item.table, item.index_entry, recovered_ts, next_gen, disk.disk_gen,
          /*unlink_prev_now=*/true, min_vis_snap_ts, nullptr, nullptr);
      if (!built.ok() || built.value() == nullptr) {
        sub.Close();
        return built.ok() ? Status::Ok() : built.status();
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
    auto sidx = ReserveAndCreateIndex(
        item.table, item.index_entry, dir, std::move(seg_ptr), applied_ts,
        active_gen, std::move(sub), min_vis_snap_ts, &reserved);

    if (reserved && disk.loaded && applied_ts < recovered_ts) {
      Status st = ReplayDeltaTailIntoIndex(sidx, item.table, applied_ts + 1u,
                                           recovered_ts);
      if (!st.ok()) {
        if (ToastCodec::IsMissingBlobError(st)) {
          RSQL_LOG(OPS, WARN, "spatial_index_recovery_tail_blob_gc_rebuild",
                   KV("index_id", item.index_entry.index_id),
                   KV("artifact_id", artifact_id), KV("err", st.message()));
          if (RegisterIndexIfLive(sidx)) {
            std::lock_guard<std::mutex> slk(sidx->sync_mutex());
            if (Status rb_st = RebuildIndexFromCurrentSnapshotLocked(sidx);
                !rb_st.ok()) {
              return rb_st;
            }
          }
          continue;
        }
        sidx->MarkDropping();
        return st;
      }

      if (sidx->state() == SidecarResidencyState::EVICTED) {
        std::lock_guard<std::mutex> slk(sidx->sync_mutex());
        sidx->subscription().Close();
      } else {
        sidx->AdvanceVisibleTs(recovered_ts);
      }
    }

    (void)RegisterIndexIfLive(std::move(sidx));
  }

  return Status::Ok();
}

// =============================================================================
// Online Non-Blocking DDL Backfill, Activation & Table Lifecycle
// =============================================================================

Status SpatialIndexManager::PrebuildIndexSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  if (table == nullptr || !index_entry.IsGist() ||
      index_entry.sidecar_artifact_id == 0 ||
      !ValidateSpatialIndexColumns(*table, index_entry)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PrebuildIndexSnapshotToDir: invalid spatial index metadata");
  }

  const std::filesystem::path dir = ArtifactDirPath(index_entry.sidecar_artifact_id);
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
  struct ReleaseGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~ReleaseGuard() noexcept {
      if (pool != nullptr && bytes > 0u) pool->ReleaseSpatialIndex(bytes);
    }
  } guard{memory_pool_, seg_bytes};

  if (Status st = SaveSegmentAndManifest(
          dir, *built.value(), /*gen=*/1u, snapshot_ts,
          /*min_visible_snapshot_ts=*/snapshot_ts);
      !st.ok()) {
    cleanup_dir();
    return st;
  }
  return Status::Ok();
}

Status SpatialIndexManager::ActivatePrebuiltIndex(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  const SpatialIndexSpec* spec = index_entry.SpecAs<SpatialIndexSpec>();
  if (table == nullptr || spec == nullptr ||
      index_entry.sidecar_artifact_id == 0 ||
      !ValidateSpatialIndexColumns(*table, index_entry)) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid spatial index");
  }

  const std::filesystem::path dir =
      ArtifactDirPath(index_entry.sidecar_artifact_id);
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
    (void)RegisterIndexIfLive(std::move(sidx));
    return Status::Ok();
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
    uint64_t tail_end = commit_ts;
    if (cs != nullptr) {
      ChangeStream::Subscription fresh_sub;
      const uint64_t attached = SubscribeWithDekkerTs(table->table_id, &fresh_sub);
      sidx->subscription().Close();
      sidx->subscription() = std::move(fresh_sub);
      tail_end = std::max(commit_ts, attached);
    }
    if (tail_end > backfill_read_ts) {
      if (storage_ == nullptr ||
          backfill_read_ts + 1u < storage_->FullHistoryTsLow()) {
        slk.unlock();
        sidx->MarkDropping();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "spatial activation tail history pruned; caller must fall back to "
            "post-commit rebuild");
      }
      if (Status st = ReplayDeltaTailIntoIndex(
              sidx, replay_tbl, backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        slk.unlock();
        sidx->MarkDropping();
        return st;
      }
    }
    if (sidx->state() == SidecarResidencyState::EVICTED) {
      sidx->subscription().Close();
    } else if (tail_end > backfill_read_ts) {
      // `ReplayDeltaTailIntoIndex` collapses multiple committed versions per
      // key in `(backfill_read_ts, tail_end]`, so snapshots strictly before
      // `tail_end` must fall back to base RocksDB rather than reading collapsed
      // deltas.
      sidx->AdvanceMinVisibleSnapshotTs(tail_end);
      sidx->AdvanceVisibleTs(tail_end);
    }
  } else if (commit_ts > sidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             sidx->visible_ts()))) {
    sidx->AdvanceVisibleTs(commit_ts);
  }

  if (RegisterIndexIfLive(sidx)) {
    if (sidx->state() == SidecarResidencyState::READY && sidx->IsDirty()) {
      (void)CompactOneIndex(sidx, /*force=*/need_tail_replay);
    }
    WakeSync();
  }
  return Status::Ok();
}

void SpatialIndexManager::ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
                                                   Catalog* catalog,
                                                   TxnManager* txn_mgr) {
  if (catalog == nullptr || txn_mgr == nullptr) {
    return;
  }

  pb.DisarmCleanup();

  auto tbl_res = catalog->GetTableById(pb.table_id);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return;
  }
  const std::shared_ptr<const TableCatalogEntry>& table = tbl_res.value();

  for (const IndexCatalogEntry& idx : table->indexes) {
    if (idx.index_id == pb.index_id && idx.IsGist() &&
        idx.sidecar_artifact_id == pb.new_replica_id) {
      const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
      Status act_st =
          ActivatePrebuiltIndex(table, idx, std::move(pb.pre_backfill_sub),
                                pb.backfill_read_ts, commit_ts);
      if (!act_st.ok()) {
        RSQL_LOG(OPS, WARN, "spatial_index_activate_prebuilt_failed",
                 KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                 KV("artifact_id", pb.new_replica_id),
                 KV("msg", act_st.message()),
                 KV("falling_back_to_post_commit_build", true));
        if (Status fb_st = OnTableCommitted(table, commit_ts); !fb_st.ok()) {
          RSQL_LOG(OPS, WARN, "spatial_index_fallback_build_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", fb_st.message()));
        }
      }
      break;
    }
  }
}

Status SpatialIndexManager::OnTableCommitted(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts) {
  if (table == nullptr || storage_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  // Phase 1: Detach dropped or artifact-rotated spatial indexes for `table`.
  auto has_any_spatial = [&](uint32_t iid) noexcept {
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == iid && idx.IsGist()) return true;
    }
    return false;
  };
  std::vector<std::shared_ptr<SpatialIndex>> to_drop;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.IsGist() && idx.sidecar_artifact_id != 0) {
        uint64_t& latest = latest_artifact_by_index_[idx.index_id];
        latest = std::max(latest, idx.sidecar_artifact_id);
      }
    }
    for (auto it = indexes_.begin(); it != indexes_.end();) {
      const auto& cur = it->second;
      if (cur != nullptr && cur->table_id() == table->table_id &&
          FindMatchingSpatialEntry(*table, cur->index_id(),
                                   cur->artifact_id()) == nullptr) {
        retired_artifact_ids_.insert(cur->artifact_id());
        if (!has_any_spatial(cur->index_id())) {
          dropped_index_ids_.insert(cur->index_id());
        }
        to_drop.push_back(std::move(it->second));
        it = indexes_.erase(it);
        continue;
      }
      ++it;
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  RetireAndDrop(to_drop);

  // Phase 2: Refresh surviving indexes (O(1) `ALTER TABLE`) or initialize
  // newly rotated artifacts (`TRUNCATE` / rewrite).
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (!idx.IsGist() || idx.sidecar_artifact_id == 0 ||
        !ValidateSpatialIndexColumns(*table, idx)) {
      continue;
    }

    if (auto existing = GetIndex(idx.index_id);
        existing != nullptr &&
        existing->artifact_id() == idx.sidecar_artifact_id) {
      existing->RefreshTable(table, idx.key_columns[0].col_idx);
      const Status sync_st = SyncOneIndex(existing);
      if (sync_st.ok() && commit_ts > 0 && txn_mgr_ != nullptr &&
          existing->state() == SidecarResidencyState::READY &&
          !txn_mgr_->HasTableWritesAfter(table->table_id, commit_ts)) {
        existing->AdvanceVisibleTs(commit_ts);
      }
      continue;
    }

    ChangeStream::Subscription sub;
    const uint64_t snap_ts = SubscribeWithDekkerTs(table->table_id, &sub);
    bool io_retired = false;
    auto built = BuildAndPersistNextGenSegment(
        table, idx, snap_ts, /*next_gen=*/1u, /*prev_gen_to_unlink=*/0u,
        /*unlink_prev_now=*/false, /*min_visible_snapshot_ts=*/snap_ts, nullptr,
        &io_retired);
    if (!built.ok()) {
      sub.Close();
      return built.status();
    }
    if (io_retired) {
      sub.Close();
      continue;
    }

    (void)RegisterIndexIfLive(ReserveAndCreateIndex(
        table, idx, ArtifactDirPath(idx.sidecar_artifact_id),
        std::move(built).value(), snap_ts, /*active_gen=*/1u, std::move(sub),
        snap_ts, nullptr));
  }

  return Status::Ok();
}

void SpatialIndexManager::OnIndexDropped(uint32_t index_id) {
  std::shared_ptr<SpatialIndex> removed;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    dropped_index_ids_.insert(index_id);
    const auto it = indexes_.find(index_id);
    if (it != indexes_.end()) {
      if (it->second != nullptr) {
        retired_artifact_ids_.insert(it->second->artifact_id());
      }
      removed = std::move(it->second);
      indexes_.erase(it);
      active_index_count_.store(indexes_.size(), std::memory_order_release);
    }
  }
  if (removed != nullptr) {
    artifact_io_gate_->MarkRetired(removed->artifact_id());
    removed->MarkDropping();
  }
}

void SpatialIndexManager::OnTableDropped(uint32_t table_id) {
  std::vector<std::shared_ptr<SpatialIndex>> removed;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    dropped_table_ids_.insert(table_id);
    for (auto it = indexes_.begin(); it != indexes_.end();) {
      if (it->second != nullptr && it->second->table_id() == table_id) {
        dropped_index_ids_.insert(it->second->index_id());
        retired_artifact_ids_.insert(it->second->artifact_id());
        removed.push_back(std::move(it->second));
        it = indexes_.erase(it);
      } else {
        ++it;
      }
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  RetireAndDrop(removed);
}

void SpatialIndexManager::OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                            uint64_t commit_ts) {
  if (catalog_ == nullptr || ops.empty()) {
    return;
  }

  for (const SidecarDdlOp& op : ops) {
    if (op.kind != SidecarKind::SPATIAL_INDEX) {
      continue;
    }
    if (op.action == SidecarDdlAction::DROP_TABLE) {
      OnTableDropped(op.table_id);
    } else if (op.action == SidecarDdlAction::DROP_INDEX && op.index_id != 0) {
      OnIndexDropped(op.index_id);
    } else if (op.action == SidecarDdlAction::ACTIVATE_OR_REFRESH &&
               op.table_id != 0) {
      auto tbl_res = catalog_->GetTableById(op.table_id);
      if (tbl_res.ok() && tbl_res.value() != nullptr) {
        LogIfError(LogComp::OPS, LogLevel::WARN,
                   "spatial_index_post_commit_refresh_failed",
                   OnTableCommitted(tbl_res.value(), commit_ts),
                   KV("table_id", op.table_id));
      }
    }
  }
}

void SpatialIndexManager::ReclaimRetiredArtifact(
    uint64_t artifact_id) noexcept {
  if (artifact_id == 0 || storage_ == nullptr) {
    return;
  }
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    retired_artifact_ids_.insert(artifact_id);
  }
  artifact_io_gate_->MarkRetiredAndWait(artifact_id);
  std::error_code ec;
  std::filesystem::remove_all(ArtifactDirPath(artifact_id), ec);
}

// =============================================================================
// Cooperative ChangeStream Sync, Resync & Cold Reload
// =============================================================================

void SpatialIndexManager::WakeSync() noexcept {
  sync_driver_.WakeSync(ActiveCount() > 0);
}

Status SpatialIndexManager::ApplyEventWithCatalogRefresh(
    const std::shared_ptr<SpatialIndex>& idx, const ChangeEvent& ev) {
  Status st = idx->ApplySingleEvent(ev, storage_);
  if (st.ok() || ev.op != ChangeOp::PUT || catalog_ == nullptr ||
      idx->is_dropping() || ToastCodec::IsMissingBlobError(st)) {
    return st;
  }

  // Same-transaction O(1) DDL + DML publishes the DML batch before
  // `OnTableCommitted` refreshes `table_`. Refresh monotonically when a newer
  // `schema_version` exists in `Catalog` and retry once.
  std::shared_ptr<const TableCatalogEntry> latest;
  const IndexCatalogEntry* e = nullptr;
  if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                              idx->artifact_id(), &latest, &e)) {
    return st;
  }
  const auto cur_tbl = idx->table();
  if (cur_tbl != nullptr && latest->schema_version <= cur_tbl->schema_version) {
    return st;
  }
  idx->RefreshTable(latest, e->key_columns[0].col_idx);
  return idx->ApplySingleEvent(ev, storage_);
}

Status SpatialIndexManager::DrainStreamBatchesLocked(
    ChangeStream* cs, const std::shared_ptr<SpatialIndex>& idx,
    uint64_t min_commit_ts, bool clear_delta_on_error, bool* needs_resync_out) {
  if (needs_resync_out != nullptr) {
    *needs_resync_out = false;
  }
  std::vector<ChangeBatch> batches;
  uint64_t resync_ts = 0;

  for (;;) {
    batches.clear();
    const ChangePollStatus poll_st =
        cs->Poll(&idx->subscription(), /*timeout_ms=*/0, &batches, &resync_ts);
    if (poll_st == ChangePollStatus::TIMEOUT ||
        poll_st == ChangePollStatus::CLOSED) {
      break;
    }
    if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
      if (needs_resync_out != nullptr) {
        *needs_resync_out = true;
      }
      break;
    }

    for (const ChangeBatch& batch : batches) {
      for (const ChangeEvent& ev : batch.events) {
        if (ev.table_id != idx->table_id() || ev.commit_ts <= min_commit_ts) {
          continue;
        }
        if (Status ev_st = ApplyEventWithCatalogRefresh(idx, ev);
            !ev_st.ok()) {
          RSQL_LOG(OPS, WARN, "spatial_index_sync_batch_error_resync",
                   KV("index_id", idx->index_id()),
                   KV("artifact_id", idx->artifact_id()),
                   KV("err", ev_st.message()));
          if (clear_delta_on_error) {
            idx->ClearDeltaForReplay();
          }
          if (needs_resync_out != nullptr) {
            *needs_resync_out = true;
          }
          return Status::Ok();
        }
        if (idx->state() == SidecarResidencyState::EVICTED) {
          idx->subscription().Close();
          return Status::Ok();
        }
        if (idx->is_dropping() ||
            idx->state() != SidecarResidencyState::READY) {
          return Status::Ok();
        }
      }
      idx->AdvanceVisibleTs(batch.max_commit_ts);
    }
  }
  return Status::Ok();
}

Status SpatialIndexManager::RebuildIndexFromCurrentSnapshotLocked(
    const std::shared_ptr<SpatialIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->is_dropping()) {
    return Status::Ok();
  }

  // Caller MUST hold `idx->sync_mutex()` continuously across
  // `MarkResyncing` through `FinishResync` / `AbortResyncToEvicted`.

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
  // large indexes (>50% sub-cap) do not double-count old + new allocations and
  // spuriously evict healthy siblings or self-abort.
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

Status SpatialIndexManager::SyncOneIndex(
    const std::shared_ptr<SpatialIndex>& idx) {
  if (idx == nullptr || txn_mgr_ == nullptr || idx->is_dropping()) {
    return Status::Ok();
  }

  const SidecarResidencyState st = idx->state();
  if (st == SidecarResidencyState::RELOADING ||
      st == SidecarResidencyState::RESYNCING ||
      st == SidecarResidencyState::FAILED) {
    return Status::Ok();
  }
  if (st == SidecarResidencyState::EVICTED) {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (idx->state() == SidecarResidencyState::EVICTED) {
      idx->subscription().Close();
    }
    return Status::Ok();
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  if (cs == nullptr) {
    return Status::Ok();
  }

  const uint64_t pre_poll_ts = txn_mgr_->CurrentTimestamp();
  {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (idx->is_dropping() || idx->state() != SidecarResidencyState::READY ||
        !idx->subscription().is_open()) {
      return Status::Ok();
    }
    bool needs_resync = false;
    (void)DrainStreamBatchesLocked(cs, idx, /*min_commit_ts=*/0u,
                                   /*clear_delta_on_error=*/false,
                                   &needs_resync);
    if (needs_resync) {
      // Hold `sync_mutex()` continuously from drain through rebuild so no
      // concurrent sync can advance `visible_ts` past a skipped event.
      return RebuildIndexFromCurrentSnapshotLocked(idx);
    }
  }

  if (idx->is_dropping() || idx->state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  const uint64_t cur_vis = idx->visible_ts();
  if (pre_poll_ts > cur_vis &&
      !txn_mgr_->HasTableWritesAfter(idx->table_id(), cur_vis)) {
    idx->AdvanceVisibleTs(pre_poll_ts);
  }

  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_dirty_ratio_threshold)) {
    const uint64_t oldest_active = txn_mgr_->OldestActiveReadTs();
    if (std::min(idx->visible_ts(), oldest_active) > idx->applied_ts()) {
      (void)CompactEligible(oldest_active, /*schedule_async=*/true);
    }
  }
  return Status::Ok();
}

Status SpatialIndexManager::SyncAllNow() {
  const std::vector<std::shared_ptr<SpatialIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (sync_driver_.IsStopped()) {
      break;
    }
    if (Status st = SyncOneIndex(idx); !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
  }
  return first_err;
}

Status SpatialIndexManager::SyncIndexNow(uint32_t index_id) {
  auto idx = GetIndex(index_id);
  return (idx != nullptr) ? SyncOneIndex(idx) : Status::Ok();
}

void SpatialIndexManager::TriggerReloadIfEvicted(
    const std::shared_ptr<SpatialIndex>& idx) {
  if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping()) {
    return;
  }

  uint64_t reload_epoch = 0;
  if (!idx->BeginReload(&reload_epoch)) {
    return;
  }

  if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
    if (!sync_driver_.TrySubmitBackgroundTask(
            WorkloadTier::L1_INTERACTIVE,
            [this, idx, reload_epoch]() { ReloadOneIndex(idx, reload_epoch); },
            kReloadFairKey, /*bypass_queue_cap=*/true)) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/100'000'000ULL,
                                "scheduler rejected spatial reload task");
    }
    return;
  }

  if (sync_driver_.IsStopped()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
  }
  ReloadOneIndex(idx, reload_epoch);
}

void SpatialIndexManager::ReloadOneIndex(
    const std::shared_ptr<SpatialIndex>& idx, uint64_t reload_epoch) {
  auto reload_aborted = [&]() noexcept {
    return sync_driver_.IsStopped() || idx == nullptr || idx->is_dropping() ||
           idx->state() != SidecarResidencyState::RELOADING;
  };
  if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping() ||
      storage_ == nullptr || txn_mgr_ == nullptr || catalog_ == nullptr) {
    if (idx != nullptr) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    }
    return;
  }

  // Dekker fence: subscribe strictly BEFORE fetching live `TableCatalogEntry`.
  ChangeStream::Subscription new_sub;
  const uint64_t recovered_ts = SubscribeWithDekkerTs(idx->table_id(), &new_sub);
  if (txn_mgr_->change_stream() != nullptr && !new_sub.is_open()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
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
  const SpatialIndexSpec* spec = nullptr;
  if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                              idx->artifact_id(), &table, &entry, &spec)) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
  }
  idx->RefreshTable(table, entry->key_columns[0].col_idx);

  const uint64_t artifact_id = entry->sidecar_artifact_id;
  const std::filesystem::path& dir = idx->artifact_dir();

  LoadedDiskSnapshot disk = TryLoadValidDiskSnapshot(
      dir, artifact_id, idx->index_id(), *spec, recovered_ts,
      storage_->FullHistoryTsLow(),
      "spatial_index_reload_corrupt_snapshot_rebuild");

  std::shared_ptr<const SpatialSegment> seg_ptr = std::move(disk.segment);
  uint64_t disk_applied_ts = disk.applied_ts;
  uint64_t disk_gen = disk.disk_gen > 0 ? disk.disk_gen : 1u;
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
        idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
      } else {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  built.status().message());
      }
      return false;
    }

    // `manifest.bin` is now durably committed on disk at `recovered_ts`.
    // Advance `min_visible_snapshot_ts_` immediately BEFORE `exceeds_budget`
    // or `TryReserveWithLruEviction` so any `EVICTED` abort retains the floor.
    min_vis_ts = persisted_min_vis_ts;
    idx->AdvanceMinVisibleSnapshotTs(min_vis_ts);
    if (reload_aborted()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
      return false;
    }

    seg_ptr = std::move(built).value();
    disk_applied_ts = recovered_ts;
    disk_gen = next_gen;
    loaded_from_disk = false;
    return true;
  };

  if (!loaded_from_disk && !rebuild_and_persist_snapshot()) {
    return;
  }

  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->SpatialIndexLimitBytes() : 0u;
  auto exceeds_budget = [&](uint64_t seg_b, uint64_t delta_b,
                            const char* msg) -> bool {
    if (budget_limit > 0 && (seg_b + delta_b) > budget_limit) {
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
    return;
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
        return;
      }
      RSQL_LOG(OPS, WARN, "spatial_index_reload_tail_pruned_rebuild",
               KV("index_id", idx->index_id()), KV("artifact_id", artifact_id),
               KV("disk_applied_ts", disk_applied_ts),
               KV("history_low", storage_->FullHistoryTsLow()));
      if (!rebuild_and_persist_snapshot()) {
        return;
      }
      seg_bytes = seg_ptr->EstimatedMemoryBytes();
      if (exceeds_budget(seg_bytes, 0u,
                         "spatial segment exceeds memory limit")) {
        return;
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
    return;
  }
  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "spatial_index memory pool exhausted");
    return;
  }
  if (reload_aborted()) {
    if (memory_pool_ != nullptr && total_bytes > 0) {
      memory_pool_->ReleaseSpatialIndex(total_bytes);
    }
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
  }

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
}

Result<bool> SpatialIndexManager::AwaitIndexState(
    uint32_t index_id, uint64_t expected_artifact_id,
    bool require_exact_artifact, uint64_t target_ts, uint64_t timeout_ms,
    const SessionActivity* activity, const std::atomic<bool>* cancel_flag) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->is_dropping() ||
      ((require_exact_artifact || expected_artifact_id != 0) &&
       idx->artifact_id() != expected_artifact_id)) {
    return false;
  }

  SidecarResidencyState st = idx->state();
  if (st == SidecarResidencyState::EVICTED) {
    TriggerReloadIfEvicted(idx);
    st = idx->state();
  }
  if (st == SidecarResidencyState::READY && idx->visible_ts() >= target_ts) {
    return true;
  }
  if ((st != SidecarResidencyState::READY &&
       st != SidecarResidencyState::RELOADING) ||
      timeout_ms == 0) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    if (idx->is_dropping()) {
      return false;
    }
    st = idx->state();
    if (st == SidecarResidencyState::READY && idx->visible_ts() >= target_ts) {
      return true;
    }
    if (st != SidecarResidencyState::READY &&
        st != SidecarResidencyState::RELOADING) {
      return false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const uint64_t rem_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count());

    if (st == SidecarResidencyState::RELOADING ||
        (scheduler_ != nullptr && !scheduler_->IsStopping())) {
      if (st == SidecarResidencyState::READY) {
        WakeSync();
      }
      const uint64_t max_slice =
          (st == SidecarResidencyState::RELOADING) ? 10u : 5u;
      const uint64_t slice_ms =
          std::max<uint64_t>(1u, std::min<uint64_t>(rem_ms, max_slice));
      auto wait_res =
          idx->WaitForVisibleTs(target_ts, slice_ms, activity, cancel_flag);
      if (!wait_res.ok() || wait_res.value()) {
        return wait_res;
      }
      continue;
    }

    if (activity != nullptr) {
      if (Status c_st = activity->CheckCancelled(); !c_st.ok()) {
        return c_st;
      }
    }
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }
    if (Status sync_st = SyncOneIndex(idx); !sync_st.ok()) {
      return sync_st;
    }
    if (idx->state() == SidecarResidencyState::READY &&
        idx->visible_ts() >= target_ts) {
      return true;
    }
    const uint64_t slice_ms = std::min<uint64_t>(rem_ms, 2u);
    if (slice_ms == 0) {
      return false;
    }
    ScopedBlockingWait blocking_guard;
    std::this_thread::sleep_for(std::chrono::milliseconds(slice_ms));
  }
}

Result<bool> SpatialIndexManager::EnsureResident(
    uint32_t index_id, uint64_t timeout_ms, uint64_t expected_artifact_id,
    const SessionActivity* activity, const std::atomic<bool>* cancel_flag) {
  return AwaitIndexState(index_id, expected_artifact_id,
                         /*require_exact_artifact=*/false, /*target_ts=*/0u,
                         timeout_ms, activity, cancel_flag);
}

Result<bool> SpatialIndexManager::WaitForVisibleTs(
    uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
    uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  return AwaitIndexState(index_id, expected_artifact_id,
                         /*require_exact_artifact=*/true, target_ts, timeout_ms,
                         activity, cancel_flag);
}

// =============================================================================
// Compaction, Flush, Watermark & Telemetry
// =============================================================================

Status SpatialIndexManager::CompactOneIndexLocked(
    const std::shared_ptr<SpatialIndex>& idx, bool force) {
  if (idx == nullptr || idx->is_dropping() ||
      idx->state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  uint64_t compact_ts = idx->visible_ts();
  if (!force) {
    const uint64_t oldest_active =
        (txn_mgr_ != nullptr) ? txn_mgr_->OldestActiveReadTs()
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
      // fall back conservatively to approximate fast in-memory merge so
      // `empty_count` / `uniform_srid` stay sound until the next full rebuild.
      RSQL_LOG(OPS, WARN, "spatial_index_compact_exact_rebuild_skipped",
               KV("index_id", idx->index_id()),
               KV("artifact_id", idx->artifact_id()),
               KV("compact_ts", compact_ts), KV("history_low", history_low));
    }
  }

  ArtifactIoGate::WriteGuard io_guard(artifact_io_gate_.get(),
                                      idx->artifact_id());
  if (!io_guard || idx->is_dropping()) {
    return Status::Ok();
  }

  Status st = idx->CompactAndCheckpoint(compact_ts, advance_min_vis,
                                        std::move(exact_seg));
  if (idx->state() == SidecarResidencyState::EVICTED) {
    idx->subscription().Close();
  }
  return st;
}

Status SpatialIndexManager::CompactOneIndex(
    const std::shared_ptr<SpatialIndex>& idx, bool force) {
  if (idx == nullptr || idx->is_dropping() ||
      idx->state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }
  std::lock_guard<std::mutex> slk(idx->sync_mutex());
  return CompactOneIndexLocked(idx, force);
}

Status SpatialIndexManager::CompactEligible(uint64_t safe_gc_ts,
                                            bool schedule_async) {
  if (sync_driver_.IsStopped()) {
    return Status::Ok();
  }
  if (schedule_async && scheduler_ != nullptr && !scheduler_->IsStopping()) {
    (void)sync_driver_.ScheduleCompactionIfIdle(safe_gc_ts);
    return Status::Ok();
  }

  const uint64_t oldest_active =
      (txn_mgr_ != nullptr) ? txn_mgr_->OldestActiveReadTs() : safe_gc_ts;
  const std::vector<std::shared_ptr<SpatialIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();

  for (const auto& idx : all) {
    if (sync_driver_.IsStopped() || idx == nullptr || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::READY) {
      continue;
    }
    if (!idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_dirty_ratio_threshold) ||
        std::min(idx->visible_ts(), oldest_active) <= idx->applied_ts()) {
      continue;
    }
    if (Status st = CompactOneIndex(idx, /*force=*/false);
        !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
  }
  return first_err;
}

Status SpatialIndexManager::CompactIndex(uint32_t index_id,
                                         uint64_t /*safe_gc_ts*/,
                                         bool force) {
  // `safe_gc_ts` is kept for uniform sidecar signature parity;
  // `CompactOneIndexLocked` computes `compact_ts` from
  // `min(visible_ts(), OldestActiveReadTs())` (or `visible_ts()` if `force`).
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->is_dropping()) return Status::Ok();
  if (Status st = SyncOneIndex(idx); !st.ok()) return st;
  return CompactOneIndex(idx, force);
}

Status SpatialIndexManager::FlushAll() {
  if (Status st = SyncAllNow(); !st.ok()) return st;

  Status first_err = Status::Ok();
  for (const auto& idx : SnapshotAllIndexes()) {
    if (idx != nullptr && !idx->is_dropping() &&
        idx->state() == SidecarResidencyState::READY) {
      if (Status st = CompactOneIndex(idx, /*force=*/true);
          !st.ok() && first_err.ok()) {
        first_err = std::move(st);
      }
    }
  }
  return first_err;
}

uint64_t SpatialIndexManager::MinDurableAppliedTs() const noexcept {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr && !idx->is_dropping() &&
        idx->state() != SidecarResidencyState::FAILED) {
      min_ts = std::min(min_ts, idx->applied_ts());
    }
  }
  return min_ts;
}

std::vector<SpatialIndexTelemetryRow> SpatialIndexManager::GetTelemetryRows()
    const {
  const uint64_t cur_ts =
      (txn_mgr_ != nullptr) ? txn_mgr_->CurrentTimestamp() : 0u;
  std::vector<std::shared_ptr<SpatialIndex>> all = SnapshotAllIndexes();
  std::sort(all.begin(), all.end(),
            [](const std::shared_ptr<SpatialIndex>& a,
               const std::shared_ptr<SpatialIndex>& b) noexcept {
              return a->index_id() < b->index_id();
            });

  std::vector<SpatialIndexTelemetryRow> rows;
  rows.reserve(all.size());
  for (const auto& idx : all) {
    rows.push_back(idx->BuildTelemetryRow(cur_ts));
  }
  return rows;
}

}  // namespace rocksql
