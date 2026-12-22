// =============================================================================
// vector_index/vector_index_manager.cpp — Per-Database HNSW Vector Index Mgr
// =============================================================================

#include "vector_index/vector_index_manager.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>
#include <unordered_set>
#include <utility>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/hnsw_format.hpp"

namespace rocksql {
namespace {

[[nodiscard]] bool ParseArtifactDirId(std::string_view name,
                                      uint64_t* out) noexcept {
  if (!name.starts_with("v_") || name.size() <= 2) {
    return false;
  }
  const std::string_view digits = name.substr(2);
  uint64_t val = 0;
  const auto [ptr, ec] =
      std::from_chars(digits.data(), digits.data() + digits.size(), val);
  if (ec != std::errc{} || ptr != digits.data() + digits.size() || val == 0) {
    return false;
  }
  *out = val;
  return true;
}

[[nodiscard]] uint16_t ResolveIndexVectorDim(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry) {
  if (index_entry.key_columns.empty()) {
    return 0;
  }
  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  if (col_idx >= table.columns.size()) {
    return 0;
  }
  const LogicalType& col_type = table.columns[col_idx].type;
  if (col_type.id != TypeId::VECTOR) {
    return 0;
  }
  return col_type.vector_dim;
}

void CleanupStrayTmpFiles(const std::filesystem::path& dir) noexcept {
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec)) {
    return;
  }
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    const std::string fname = entry.path().filename().string();
    if (fname.find(".tmp.") != std::string::npos || fname.ends_with(".tmp")) {
      std::filesystem::remove(entry.path(), ec);
    }
  }
}

}  // namespace

VectorIndexManager::VectorIndexManager(StorageAccess* storage,
                                       TxnManager* txn_mgr, Catalog* catalog,
                                       RootMemoryPool* memory_pool,
                                       CooperativeScheduler* scheduler,
                                       VectorIndexManagerConfig config)
    : storage_(storage),
      txn_mgr_(txn_mgr),
      catalog_(catalog),
      memory_pool_(memory_pool),
      scheduler_(scheduler),
      config_(config),
      sync_driver_(
          scheduler, kSyncFairKey, kCompactFairKey,
          [this]() { (void)SyncAllNow(); },
          [this](uint64_t safe_gc_ts) {
            (void)CompactEligible(safe_gc_ts, /*schedule_async=*/false);
          }) {}

VectorIndexManager::~VectorIndexManager() noexcept {
  Stop();
}

std::filesystem::path VectorIndexManager::VectorRootDir() const {
  if (storage_ == nullptr) {
    return {};
  }
  return std::filesystem::path(storage_->data_dir()) / "vector_index";
}

std::filesystem::path VectorIndexManager::ArtifactDirPath(
    uint64_t artifact_id) const {
  return VectorRootDir() / ("v_" + std::to_string(artifact_id));
}

void VectorIndexManager::Stop() noexcept {
  sync_driver_.StopAndDrain();

  std::vector<std::shared_ptr<VectorIndex>> all;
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

  for (auto& idx : all) {
    if (idx != nullptr) {
      idx->MarkDroppingAndClose();
    }
  }
}

std::shared_ptr<VectorIndex> VectorIndexManager::GetIndex(
    uint32_t index_id) const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  const auto it = indexes_.find(index_id);
  return (it != indexes_.end()) ? it->second : nullptr;
}

std::vector<std::shared_ptr<VectorIndex>>
VectorIndexManager::SnapshotAllIndexes() const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  std::vector<std::shared_ptr<VectorIndex>> out;
  out.reserve(indexes_.size());
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr) {
      out.push_back(idx);
    }
  }
  return out;
}

void VectorIndexManager::RegisterIndex(std::shared_ptr<VectorIndex> idx) {
  std::shared_ptr<VectorIndex> replaced;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    auto it = indexes_.find(idx->index_id());
    if (it != indexes_.end()) {
      replaced = std::move(it->second);
      it->second = std::move(idx);
    } else {
      indexes_.emplace(idx->index_id(), std::move(idx));
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  if (replaced != nullptr) {
    replaced->MarkDroppingAndClose();
  }
}

bool VectorIndexManager::TryReserveWithLruEviction(uint64_t bytes,
                                                   uint32_t exclude_index_id) {
  if (memory_pool_ == nullptr || bytes == 0) {
    return true;
  }
  if (memory_pool_->ReserveVectorIndex(bytes)) {
    return true;
  }

  // LRU-evict clean cold resident vector indexes (oldest `last_access_ns()`
  // first) and retry reservation before failing with `53200 OUT_OF_MEMORY`.
  std::vector<std::shared_ptr<VectorIndex>> candidates = SnapshotAllIndexes();
  std::sort(candidates.begin(), candidates.end(),
            [](const std::shared_ptr<VectorIndex>& a,
               const std::shared_ptr<VectorIndex>& b) noexcept {
              return a->last_access_ns() < b->last_access_ns();
            });

  for (const auto& cand : candidates) {
    if (cand == nullptr || cand->index_id() == exclude_index_id ||
        cand->state() != VectorIndexState::READY ||
        cand->tracked_bytes() == 0) {
      continue;
    }
    // Try-lock `sync_mutex()` so LRU eviction never stalls on an in-flight
    // `CompactAndCheckpoint()` and never races on `.hnsw` / `manifest.bin`
    // files if a query immediately reloads the evicted index.
    std::unique_lock<std::mutex> slk(cand->sync_mutex(), std::try_to_lock);
    if (!slk.owns_lock() || cand->state() != VectorIndexState::READY ||
        cand->tracked_bytes() == 0) {
      continue;
    }
    // Checkpoint dirty deltas before evicting so disk stays fresh if possible.
    if (cand->IsDirty()) {
      const uint64_t gc_low =
          (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
      (void)cand->CompactAndCheckpoint(gc_low, /*force=*/true);
    }
    cand->EvictFromMemory();
    if (cand->state() == VectorIndexState::EVICTED) {
      cand->subscription().Close();
    }
    if (memory_pool_->ReserveVectorIndex(bytes)) {
      return true;
    }
  }
  return false;
}

Result<HnswGraph> VectorIndexManager::BuildGraphFromSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint16_t dim, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) const {
  if (storage_ == nullptr || !index_entry.IsHnsw() || dim == 0 ||
      index_entry.key_columns.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "VectorIndexManager::BuildGraphFromSnapshot invalid "
                         "arguments");
  }

  const HnswIndexSpec& spec = *index_entry.SpecAs<HnswIndexSpec>();
  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  const uint32_t sid = table.effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  std::vector<LogicalType> full_schema;
  full_schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }
  const uint32_t proj[1] = {col_idx};

  HnswGraph graph(dim, spec.metric, spec.m, spec.ef_construction,
                  EncodingFromQuantization(spec.quantization));
  auto iter = storage_->NewStorageIterator(prefix, snapshot_ts, prefix,
                                           prefix_end, kOlapScanReadOptions);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "VectorIndexManager: null StorageIterator");
  }

  SnapshotToastResolver toast_resolver(storage_, snapshot_ts,
                                       kOlapScanReadOptions);
  std::vector<float> float_buf(dim);
  uint64_t scanned = 0;

  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if ((++scanned & 0xFFu) == 0) {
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
    if (logical_key.size() < 6) {
      continue;
    }

    auto row_res = DecodeTableRow(table, iter->Value(), full_schema, proj,
                                  &toast_resolver);
    if (!row_res.ok()) {
      return row_res.status();
    }

    const Value& cell = row_res.value()[0];
    if (cell.IsNull()) {
      continue;
    }
    const std::string& bytes = cell.GetVectorBytes();
    if (bytes.size() != static_cast<size_t>(dim) * sizeof(float)) {
      return Status::Errorf(SqlState::DATA_EXCEPTION,
                            "Vector index build: vector dimension mismatch "
                            "(expected {} floats)",
                            dim);
    }
    std::memcpy(float_buf.data(), bytes.data(), bytes.size());

    const std::string_view logical_pk = logical_key.substr(6);
    if (Status st = graph.Insert(logical_pk, float_buf, iter->Timestamp());
        !st.ok()) {
      return st;
    }
  }

  if (Status st = iter->status(); !st.ok()) {
    return st;
  }
  return graph;
}

Status VectorIndexManager::ReplayDeltaTailIntoIndex(
    const std::shared_ptr<VectorIndex>& idx,
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
    uint64_t max_ts) const {
  if (min_ts > max_ts || storage_ == nullptr) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6) {
          return Status::Ok();
        }
        ChangeEvent ev;
        ev.table_id = table->table_id;
        ev.commit_ts = commit_ts;
        ev.op = is_delete ? ChangeOp::DELETE : ChangeOp::PUT;
        ev.logical_pk.assign(logical_key.data() + 6, logical_key.size() - 6);
        if (!is_delete) {
          ev.row_payload.assign(value.data(), value.size());
        }
        return idx->ApplySingleEvent(ev, storage_);
      });
}

Status VectorIndexManager::ReplayDeltaTailIntoDeltaStore(
    const std::shared_ptr<VectorIndex>& idx,
    const std::shared_ptr<const TableCatalogEntry>& table, uint32_t col_idx,
    uint64_t min_ts, uint64_t max_ts, VectorDeltaStore* out_delta) const {
  if (min_ts > max_ts || storage_ == nullptr || out_delta == nullptr ||
      table == nullptr) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  std::vector<LogicalType> full_schema;
  full_schema.reserve(table->columns.size());
  for (const ColumnDef& col : table->columns) {
    full_schema.push_back(col.type);
  }
  const uint32_t proj[1] = {col_idx};
  const uint16_t dim = idx->dim();
  std::vector<float> float_buf(dim);
  uint64_t scanned = 0;

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if ((++scanned & 0xFFu) == 0) {
          if (sync_driver_.IsStopped() ||
              idx->state() != VectorIndexState::RELOADING) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "vector index reload aborted");
          }
        }
        if (logical_key.size() < 6) {
          return Status::Ok();
        }
        const std::string_view pk(logical_key.data() + 6,
                                  logical_key.size() - 6);
        if (is_delete) {
          out_delta->ApplyDelete(pk, commit_ts);
          return Status::Ok();
        }

        SnapshotToastResolver toast_resolver(
            storage_, std::max(commit_ts, storage_->FullHistoryTsLow()),
            kOlapScanReadOptions);
        auto row_res =
            DecodeTableRow(*table, value, full_schema, proj, &toast_resolver);
        if (!row_res.ok()) {
          return row_res.status();
        }
        const auto& vals = row_res.value();
        if (vals.empty() || vals[0].IsNull()) {
          out_delta->ApplyPut(pk, commit_ts, std::nullopt);
          return Status::Ok();
        }
        const std::string& bytes = vals[0].GetVectorBytes();
        if (bytes.size() != static_cast<size_t>(dim) * sizeof(float)) {
          return Status::Errorf(SqlState::DATA_EXCEPTION,
                                "vector reload tail dim mismatch: expected {} "
                                "floats",
                                dim);
        }
        std::memcpy(float_buf.data(), bytes.data(), bytes.size());
        out_delta->ApplyPut(pk, commit_ts, std::span<const float>(float_buf));
        return Status::Ok();
      });
}

Status VectorIndexManager::RecoverOnOpen() {
  if (storage_ == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  const auto root_dir = VectorRootDir();
  std::error_code ec;
  std::filesystem::create_directories(root_dir, ec);

  // Collect all live committed HNSW indexes and their owned artifact IDs.
  struct PendingRecover {
    std::shared_ptr<const TableCatalogEntry> table;
    IndexCatalogEntry index_entry;
    uint16_t dim = 0;
  };
  std::vector<PendingRecover> to_recover;
  std::unordered_set<uint64_t> owned_artifact_ids;

  for (const auto& tbl : catalog_->ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (!idx.IsHnsw()) {
        continue;
      }
      const uint16_t dim = ResolveIndexVectorDim(*tbl, idx);
      if (dim == 0) {
        continue;
      }
      owned_artifact_ids.insert(idx.sidecar_artifact_id);
      to_recover.push_back(PendingRecover{tbl, idx, dim});
    }
  }

  // Sweep stray `.tmp.*` files and orphaned `v_<id>` directories from crashed
  // online builds or previously reclaimed drops.
  CleanupStrayTmpFiles(root_dir);
  for (const auto& entry : std::filesystem::directory_iterator(root_dir, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_directory(ec)) {
      continue;
    }
    uint64_t dir_aid = 0;
    if (ParseArtifactDirId(entry.path().filename().string(), &dir_aid)) {
      if (!owned_artifact_ids.contains(dir_aid)) {
        std::filesystem::remove_all(entry.path(), ec);
      } else {
        CleanupStrayTmpFiles(entry.path());
      }
    }
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  const uint64_t history_low = storage_->FullHistoryTsLow();

  for (const PendingRecover& item : to_recover) {
    const HnswIndexSpec& spec = *item.index_entry.SpecAs<HnswIndexSpec>();
    const uint64_t artifact_id = item.index_entry.sidecar_artifact_id;
    const auto dir = ArtifactDirPath(artifact_id);

    // Dekker fence: subscribe to `ChangeStream` strictly BEFORE sampling
    // `recovered_ts` so no commit between recovery and live streaming is lost.
    ChangeStream::Subscription sub = (cs != nullptr)
                                         ? cs->Subscribe({item.table->table_id})
                                         : ChangeStream::Subscription{};
    const uint64_t recovered_ts = (cs != nullptr)
                                      ? sub.attached_visible_ts()
                                      : txn_mgr_->CurrentTimestamp();

    bool loaded_from_disk = false;
    std::shared_ptr<const HnswGraph> graph_ptr;
    uint64_t applied_ts = 0;
    uint64_t active_gen = 1;
    uint64_t min_vis_snap_ts = item.index_entry.created_commit_ts;

    auto man_res = hnsw_format::LoadManifest(dir);
    if (man_res.ok()) {
      const VectorIndexManifest& man = man_res.value();
      const HnswVectorEncoding expected_enc =
          EncodingFromQuantization(spec.quantization);
      const bool meta_ok = (man.artifact_id == artifact_id &&
                            man.dim == item.dim && man.metric == spec.metric &&
                            man.encoding == expected_enc && man.active_gen > 0);
      const bool history_ok = (man.applied_ts >= recovered_ts) ||
                              (man.applied_ts + 1u >= history_low);

      if (meta_ok && history_ok) {
        auto snap_res = hnsw_format::LoadGraphFromFile(
            hnsw_format::GraphFilePath(dir, man.active_gen));
        if (snap_res.ok() && snap_res.value().applied_ts == man.applied_ts &&
            snap_res.value().artifact_id == man.artifact_id &&
            snap_res.value().graph.encoding() == expected_enc) {
          graph_ptr = std::make_shared<const HnswGraph>(
              std::move(snap_res.value().graph));
          applied_ts = man.applied_ts;
          active_gen = man.active_gen;
          min_vis_snap_ts =
              std::max(min_vis_snap_ts, man.min_visible_snapshot_ts);
          loaded_from_disk = true;
        } else {
          RSQL_LOG(OPS, WARN, "vector_index_recover_corrupt_snapshot_rebuild",
                   KV("index_id", item.index_entry.index_id),
                   KV("artifact_id", artifact_id),
                   KV("err", snap_res.ok() ? "manifest/graph metadata mismatch"
                                           : snap_res.status().message()));
        }
      }
    }

    if (!loaded_from_disk) {
      auto built = BuildGraphFromSnapshot(*item.table, item.index_entry,
                                          item.dim, recovered_ts, nullptr);
      if (!built.ok()) {
        return built.status();
      }
      const uint64_t next_gen = (man_res.ok() && man_res.value().active_gen > 0)
                                    ? (man_res.value().active_gen + 1u)
                                    : 1u;
      const auto gpath = hnsw_format::GraphFilePath(dir, next_gen);
      if (Status st = hnsw_format::SaveGraphToFile(gpath, built.value(),
                                                   artifact_id, recovered_ts);
          !st.ok()) {
        return st;
      }
      min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
      VectorIndexManifest man;
      man.artifact_id = artifact_id;
      man.active_gen = next_gen;
      man.applied_ts = recovered_ts;
      man.min_visible_snapshot_ts = min_vis_snap_ts;
      man.dim = item.dim;
      man.m = spec.m;
      man.ef_construction = spec.ef_construction;
      man.metric = spec.metric;
      man.encoding = EncodingFromQuantization(spec.quantization);
      if (Status st = hnsw_format::SaveManifest(dir, man); !st.ok()) {
        return st;
      }
      if (man_res.ok() && man_res.value().active_gen > 0 &&
          man_res.value().active_gen != next_gen) {
        std::error_code rm_ec;
        std::filesystem::remove(
            hnsw_format::GraphFilePath(dir, man_res.value().active_gen), rm_ec);
      }
      graph_ptr = std::make_shared<const HnswGraph>(std::move(built).value());
      applied_ts = recovered_ts;
      active_gen = next_gen;
    }

    const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
    const bool reserved =
        TryReserveWithLruEviction(graph_bytes, item.index_entry.index_id);

    auto vidx = std::make_shared<VectorIndex>(
        item.table, item.index_entry, item.dim, dir, memory_pool_,
        reserved ? graph_ptr : nullptr, applied_ts, active_gen,
        reserved ? graph_bytes : 0u, std::move(sub), min_vis_snap_ts);

    if (!reserved) {
      vidx->EvictFromMemory();
    } else if (loaded_from_disk && applied_ts < recovered_ts) {
      Status st = ReplayDeltaTailIntoIndex(vidx, item.table, applied_ts + 1u,
                                           recovered_ts);
      if (!st.ok()) {
        if (ToastCodec::IsMissingBlobError(st)) {
          RSQL_LOG(OPS, WARN, "vector_index_recovery_tail_blob_gc_rebuild",
                   KV("index_id", item.index_entry.index_id),
                   KV("artifact_id", artifact_id), KV("err", st.message()));
          RegisterIndex(vidx);
          if (Status rb_st = RebuildIndexFromCurrentSnapshot(vidx);
              !rb_st.ok()) {
            return rb_st;
          }
          continue;
        }
        return st;
      }
      vidx->AdvanceVisibleTs(recovered_ts);
    }

    RegisterIndex(std::move(vidx));
  }

  return Status::Ok();
}

Status VectorIndexManager::PrebuildIndexSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  if (table == nullptr || !index_entry.IsHnsw()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PrebuildIndexSnapshotToDir: invalid HNSW index");
  }

  const uint16_t dim = ResolveIndexVectorDim(*table, index_entry);
  if (dim == 0) {
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "HNSW index requires a fixed-dimension VECTOR(dim) column");
  }

  const HnswIndexSpec& spec = *index_entry.SpecAs<HnswIndexSpec>();
  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const auto dir = ArtifactDirPath(artifact_id);

  auto cleanup_dir = [&]() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  };

  auto built = BuildGraphFromSnapshot(*table, index_entry, dim, snapshot_ts,
                                      cancel_check);
  if (!built.ok()) {
    cleanup_dir();
    return built.status();
  }

  // Enforce `RootMemoryPool::VECTOR_INDEX` sub-cap BEFORE persisting/committing
  // so `CREATE INDEX ... USING hnsw` fails cleanly with `53200 OUT_OF_MEMORY`
  // when the new graph cannot fit even after evicting clean cold indexes.
  const uint64_t graph_bytes = built.value().EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(graph_bytes, index_entry.index_id)) {
    cleanup_dir();
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "vector index exceeds vector_index_memory_budget_bytes");
  }

  // Release temporary prebuild reservation right after persisting to disk;
  // `ActivatePrebuiltIndex` re-reserves once the DDL transaction commits.
  struct ReleaseGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~ReleaseGuard() noexcept {
      if (pool != nullptr && bytes > 0) {
        pool->ReleaseVectorIndex(bytes);
      }
    }
  } guard{memory_pool_, graph_bytes};

  if (Status st =
          hnsw_format::SaveGraphToFile(hnsw_format::GraphFilePath(dir, 1),
                                       built.value(), artifact_id, snapshot_ts);
      !st.ok()) {
    cleanup_dir();
    return st;
  }

  VectorIndexManifest man;
  man.artifact_id = artifact_id;
  man.active_gen = 1;
  man.applied_ts = snapshot_ts;
  man.dim = dim;
  man.m = spec.m;
  man.ef_construction = spec.ef_construction;
  man.metric = spec.metric;
  man.encoding = EncodingFromQuantization(spec.quantization);
  if (Status st = hnsw_format::SaveManifest(dir, man); !st.ok()) {
    cleanup_dir();
    return st;
  }

  return Status::Ok();
}

Status VectorIndexManager::ActivatePrebuiltIndex(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  if (table == nullptr || !index_entry.IsHnsw()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid HNSW index");
  }

  const uint16_t dim = ResolveIndexVectorDim(*table, index_entry);
  const auto dir = ArtifactDirPath(index_entry.sidecar_artifact_id);

  auto man_res = hnsw_format::LoadManifest(dir);
  if (!man_res.ok()) {
    return man_res.status();
  }
  auto snap_res = hnsw_format::LoadGraphFromFile(
      hnsw_format::GraphFilePath(dir, man_res.value().active_gen));
  if (!snap_res.ok()) {
    return snap_res.status();
  }

  auto graph_ptr =
      std::make_shared<const HnswGraph>(std::move(snap_res.value().graph));
  const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(graph_bytes, index_entry.index_id);

  auto vidx = std::make_shared<VectorIndex>(
      table, index_entry, dim, dir, memory_pool_,
      reserved ? graph_ptr : nullptr, backfill_read_ts,
      man_res.value().active_gen, reserved ? graph_bytes : 0u,
      std::move(pre_backfill_sub));

  if (!reserved) {
    vidx->EvictFromMemory();
    RegisterIndex(std::move(vidx));
    return Status::Ok();
  }

  // Drain any concurrent commits in `(backfill_read_ts, ceiling_ts]` from
  // `pre_backfill_sub` (falling back to RocksDB UDT delta replay on overflow).
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  bool need_tail_replay = false;
  uint64_t tail_ceiling_ts = commit_ts;
  if (cs != nullptr && vidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(vidx->sync_mutex());
    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;
    for (;;) {
      batches.clear();
      const ChangePollStatus poll_st = cs->Poll(
          &vidx->subscription(), /*timeout_ms=*/0, &batches, &resync_ts);
      if (poll_st == ChangePollStatus::TIMEOUT ||
          poll_st == ChangePollStatus::CLOSED) {
        break;
      }
      if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
        need_tail_replay = true;
        const uint64_t reset_ts =
            cs->ResetCursorToLatest(&vidx->subscription());
        tail_ceiling_ts = std::max(commit_ts, reset_ts);
        break;
      }
      for (const ChangeBatch& b : batches) {
        for (const ChangeEvent& ev : b.events) {
          if (ev.table_id == table->table_id &&
              ev.commit_ts > backfill_read_ts) {
            if (Status st = vidx->ApplySingleEvent(ev, storage_); !st.ok()) {
              return st;
            }
          }
        }
        vidx->AdvanceVisibleTs(b.max_commit_ts);
      }
    }
  } else {
    need_tail_replay = (commit_ts > backfill_read_ts);
  }

  if (need_tail_replay && tail_ceiling_ts > backfill_read_ts) {
    if (storage_ == nullptr ||
        backfill_read_ts + 1u < storage_->FullHistoryTsLow()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HNSW activation tail history pruned; caller must fall back to "
          "post-commit rebuild");
    }
    if (Status st = ReplayDeltaTailIntoIndex(vidx, table, backfill_read_ts + 1u,
                                             tail_ceiling_ts);
        !st.ok()) {
      return st;
    }
    vidx->AdvanceVisibleTs(tail_ceiling_ts);
  }

  // Only advance `visible_ts` up to `commit_ts` when no newer unpolled writes
  // to `table` exist beyond `vidx->visible_ts()` (guards the window between
  // `watermark_->Complete()` and `ChangeStream::Publish()`).
  const uint64_t cur_vis = vidx->visible_ts();
  if (commit_ts > cur_vis &&
      (txn_mgr_ == nullptr ||
       !txn_mgr_->HasTableWritesAfter(table->table_id, cur_vis))) {
    vidx->AdvanceVisibleTs(commit_ts);
  }

  // Fold any concurrent backfill deltas into a clean durable checkpoint if
  // deltas arrived during online build.
  if (vidx->IsDirty()) {
    std::lock_guard<std::mutex> slk(vidx->sync_mutex());
    const uint64_t gc_low =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)vidx->CompactAndCheckpoint(gc_low, /*force=*/true);
  }

  RegisterIndex(std::move(vidx));
  WakeSync();
  return Status::Ok();
}

void VectorIndexManager::ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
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
    if (idx.index_id == pb.index_id && idx.IsHnsw() &&
        idx.sidecar_artifact_id == pb.new_replica_id) {
      const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
      Status act_st =
          ActivatePrebuiltIndex(table, idx, std::move(pb.pre_backfill_sub),
                                pb.backfill_read_ts, commit_ts);
      if (!act_st.ok()) {
        RSQL_LOG(OPS, WARN, "vector_index_activate_prebuilt_failed",
                 KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                 KV("artifact_id", pb.new_replica_id),
                 KV("msg", act_st.message()),
                 KV("falling_back_to_post_commit_build", true));
        if (Status fb_st = OnTableCommitted(table, commit_ts); !fb_st.ok()) {
          RSQL_LOG(OPS, WARN, "vector_index_fallback_build_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", fb_st.message()));
        }
      }
      break;
    }
  }
}

Status VectorIndexManager::OnTableCommitted(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts) {
  if (table == nullptr) {
    return Status::Ok();
  }

  std::unordered_set<uint32_t> surviving_hnsw_ids;
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (!idx.IsHnsw()) {
      continue;
    }
    surviving_hnsw_ids.insert(idx.index_id);
    auto existing = GetIndex(idx.index_id);
    if (existing != nullptr &&
        existing->artifact_id() == idx.sidecar_artifact_id) {
      const uint32_t new_col_idx =
          idx.key_columns.empty() ? 0u : idx.key_columns[0].col_idx;
      existing->RefreshTable(table, new_col_idx);

      // Drain any same-transaction DML deltas before advancing `visible_ts`
      // past `commit_ts` for metadata-only DDL (`ALTER TABLE ADD/RENAME/DROP`),
      // ensuring immediate ANN queries neither stall on `TableWriteTsTracker`
      // nor skip newer post-DDL writes.
      const Status sync_st = SyncOneIndex(existing);
      if (sync_st.ok() && commit_ts > 0 && txn_mgr_ != nullptr &&
          existing->state() == VectorIndexState::READY &&
          !txn_mgr_->HasTableWritesAfter(table->table_id, commit_ts)) {
        existing->AdvanceVisibleTs(commit_ts);
      }
      continue;
    }

    // New `artifact_id` (e.g. `TRUNCATE TABLE` or full-table rewrite): build
    // fresh graph at current snapshot with Dekker fence.
    const uint16_t dim = ResolveIndexVectorDim(*table, idx);
    if (dim == 0) {
      continue;
    }
    ChangeStream* cs =
        (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
    ChangeStream::Subscription sub = (cs != nullptr)
                                         ? cs->Subscribe({table->table_id})
                                         : ChangeStream::Subscription{};
    const uint64_t snap_ts = (cs != nullptr) ? sub.attached_visible_ts()
                                             : txn_mgr_->CurrentTimestamp();

    auto built = BuildGraphFromSnapshot(*table, idx, dim, snap_ts, nullptr);
    if (!built.ok()) {
      return built.status();
    }

    const HnswIndexSpec& spec = *idx.SpecAs<HnswIndexSpec>();
    const auto dir = ArtifactDirPath(idx.sidecar_artifact_id);
    if (Status st = hnsw_format::SaveGraphToFile(
            hnsw_format::GraphFilePath(dir, 1), built.value(),
            idx.sidecar_artifact_id, snap_ts);
        !st.ok()) {
      return st;
    }
    VectorIndexManifest man;
    man.artifact_id = idx.sidecar_artifact_id;
    man.active_gen = 1;
    man.applied_ts = snap_ts;
    man.min_visible_snapshot_ts = snap_ts;
    man.dim = dim;
    man.m = spec.m;
    man.ef_construction = spec.ef_construction;
    man.metric = spec.metric;
    man.encoding = EncodingFromQuantization(spec.quantization);
    if (Status st = hnsw_format::SaveManifest(dir, man); !st.ok()) {
      return st;
    }

    auto graph_ptr =
        std::make_shared<const HnswGraph>(std::move(built).value());
    const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
    const bool reserved = TryReserveWithLruEviction(graph_bytes, idx.index_id);

    auto vidx = std::make_shared<VectorIndex>(
        table, idx, dim, dir, memory_pool_, reserved ? graph_ptr : nullptr,
        snap_ts, 1u, reserved ? graph_bytes : 0u, std::move(sub), snap_ts);
    if (!reserved) {
      vidx->EvictFromMemory();
    }
    RegisterIndex(std::move(vidx));
  }

  // Detach any HNSW indexes on `table` that were removed (e.g., `ALTER TABLE
  // DROP COLUMN` or `DROP INDEX`).
  std::vector<uint32_t> removed_ids;
  {
    std::shared_lock<std::shared_mutex> lk(registry_mu_);
    for (const auto& [iid, idx] : indexes_) {
      if (idx != nullptr && idx->table_id() == table->table_id &&
          !surviving_hnsw_ids.contains(iid)) {
        removed_ids.push_back(iid);
      }
    }
  }
  for (uint32_t iid : removed_ids) {
    OnIndexDropped(iid);
  }
  return Status::Ok();
}

void VectorIndexManager::OnIndexDropped(uint32_t index_id) {
  std::shared_ptr<VectorIndex> victim;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    auto it = indexes_.find(index_id);
    if (it != indexes_.end()) {
      victim = std::move(it->second);
      indexes_.erase(it);
      active_index_count_.store(indexes_.size(), std::memory_order_release);
    }
  }
  if (victim != nullptr) {
    victim->MarkDroppingAndClose();
  }
}

void VectorIndexManager::OnTableDropped(uint32_t table_id) {
  std::vector<std::shared_ptr<VectorIndex>> victims;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    for (auto it = indexes_.begin(); it != indexes_.end();) {
      if (it->second != nullptr && it->second->table_id() == table_id) {
        victims.push_back(std::move(it->second));
        it = indexes_.erase(it);
      } else {
        ++it;
      }
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  for (auto& v : victims) {
    v->MarkDroppingAndClose();
  }
}

void VectorIndexManager::OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                           uint64_t commit_ts) {
  if (catalog_ == nullptr || ops.empty()) {
    return;
  }

  for (const SidecarDdlOp& op : ops) {
    if (op.kind != SidecarKind::VECTOR_INDEX) {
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
                   "vector_index_post_commit_refresh_failed",
                   OnTableCommitted(tbl_res.value(), commit_ts),
                   KV("table_id", op.table_id));
      }
    }
  }
}

void VectorIndexManager::ReclaimRetiredArtifact(uint64_t artifact_id) noexcept {
  if (artifact_id == 0 || storage_ == nullptr) {
    return;
  }
  std::error_code ec;
  std::filesystem::remove_all(ArtifactDirPath(artifact_id), ec);
}

// =============================================================================
// Cooperative ChangeStream Sync & Catch-Up
// =============================================================================

void VectorIndexManager::WakeSync() noexcept {
  sync_driver_.WakeSync(ActiveCount() > 0);
}

Status VectorIndexManager::RebuildIndexFromCurrentSnapshot(
    const std::shared_ptr<VectorIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->state() == VectorIndexState::DROPPING) {
    return Status::Ok();
  }

  idx->MarkResyncing();
  auto table_res = catalog_->GetTableById(idx->table_id());
  if (!table_res.ok() || table_res.value() == nullptr) {
    return Status::Ok();
  }
  const std::shared_ptr<const TableCatalogEntry> table =
      std::move(table_res).value();

  const IndexCatalogEntry* entry = nullptr;
  for (const IndexCatalogEntry& c : table->indexes) {
    if (c.index_id == idx->index_id() && c.IsHnsw()) {
      entry = &c;
      break;
    }
  }
  if (entry == nullptr) {
    return Status::Ok();
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription new_sub = (cs != nullptr)
                                           ? cs->Subscribe({table->table_id})
                                           : ChangeStream::Subscription{};
  const uint64_t snap_ts = (cs != nullptr) ? new_sub.attached_visible_ts()
                                           : txn_mgr_->CurrentTimestamp();

  auto built =
      BuildGraphFromSnapshot(*table, *entry, idx->dim(), snap_ts, nullptr);
  if (!built.ok()) {
    new_sub.Close();
    return built.status();
  }

  if (idx->state() == VectorIndexState::DROPPING) {
    new_sub.Close();
    return Status::Ok();
  }

  // Allocate a strictly newer generation (`old_gen + 1`) so an in-flight
  // `SIGKILL` before `SaveManifest` never overwrites the active `.hnsw` file!
  const uint64_t old_gen = idx->active_gen();
  const uint64_t new_gen = old_gen + 1u;
  const auto new_graph_path =
      hnsw_format::GraphFilePath(idx->artifact_dir(), new_gen);
  if (Status st = hnsw_format::SaveGraphToFile(new_graph_path, built.value(),
                                               idx->artifact_id(), snap_ts);
      !st.ok()) {
    new_sub.Close();
    return st;
  }

  const uint64_t new_min_vis_ts =
      std::max(idx->min_visible_snapshot_ts(), snap_ts);
  VectorIndexManifest man;
  man.artifact_id = idx->artifact_id();
  man.active_gen = new_gen;
  man.applied_ts = snap_ts;
  man.min_visible_snapshot_ts = new_min_vis_ts;
  man.dim = idx->dim();
  man.m = idx->hnsw_spec().m;
  man.ef_construction = idx->hnsw_spec().ef_construction;
  man.metric = idx->hnsw_spec().metric;
  man.encoding = EncodingFromQuantization(idx->hnsw_spec().quantization);
  if (Status st = hnsw_format::SaveManifest(idx->artifact_dir(), man);
      !st.ok()) {
    std::error_code rm_ec;
    std::filesystem::remove(new_graph_path, rm_ec);
    new_sub.Close();
    return st;
  }

  auto graph_ptr = std::make_shared<const HnswGraph>(std::move(built).value());
  const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(graph_bytes, idx->index_id())) {
    new_sub.Close();
    idx->EvictFromMemory();
    return Status::Ok();
  }

  const bool installed = idx->InstallResyncedGraph(
      std::move(graph_ptr), snap_ts, new_gen, graph_bytes, std::move(new_sub),
      new_min_vis_ts);
  if (installed && old_gen > 0 && old_gen != new_gen) {
    std::error_code rm_ec;
    std::filesystem::remove(
        hnsw_format::GraphFilePath(idx->artifact_dir(), old_gen), rm_ec);
  }
  return Status::Ok();
}

Status VectorIndexManager::SyncOneIndex(
    const std::shared_ptr<VectorIndex>& idx) {
  if (idx == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }
  const VectorIndexState st = idx->state();
  if (st == VectorIndexState::DROPPING || st == VectorIndexState::RELOADING) {
    return Status::Ok();
  }
  if (st == VectorIndexState::EVICTED) {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    // Re-check under `sync_mutex()` so we NEVER close a freshly reloaded
    // `READY` index's live `ChangeStream::Subscription`!
    if (idx->state() == VectorIndexState::EVICTED) {
      idx->subscription().Close();
    }
    return Status::Ok();
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  if (cs == nullptr) {
    return Status::Ok();
  }

  const uint64_t pre_poll_ts = txn_mgr_->CurrentTimestamp();
  bool needs_resync = false;
  {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (idx->state() != VectorIndexState::READY ||
        !idx->subscription().is_open()) {
      return Status::Ok();
    }

    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;
    for (;;) {
      batches.clear();
      const ChangePollStatus poll_st = cs->Poll(
          &idx->subscription(), /*timeout_ms=*/0, &batches, &resync_ts);
      if (poll_st == ChangePollStatus::TIMEOUT ||
          poll_st == ChangePollStatus::CLOSED) {
        break;
      }
      if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
        needs_resync = true;
        break;
      }

      for (const ChangeBatch& batch : batches) {
        for (const ChangeEvent& ev : batch.events) {
          if (ev.table_id == idx->table_id()) {
            if (Status ev_st = idx->ApplySingleEvent(ev, storage_);
                !ev_st.ok()) {
              // `ChangeStream::Poll` already advanced the cursor past `batch`
              // and earlier events in `batch` may have mutated `delta_`. Never
              // return early or advance `visible_ts` on a half-applied batch:
              // trigger an atomic snapshot resync instead.
              RSQL_LOG(OPS, WARN, "vector_index_sync_batch_error_resync",
                       KV("index_id", idx->index_id()),
                       KV("artifact_id", idx->artifact_id()),
                       KV("err", ev_st.message()));
              needs_resync = true;
              break;
            }
            if (idx->state() == VectorIndexState::EVICTED) {
              idx->subscription().Close();
              break;
            }
            if (idx->state() != VectorIndexState::READY) {
              break;
            }
          }
        }
        if (needs_resync || idx->state() != VectorIndexState::READY) {
          break;
        }
        idx->AdvanceVisibleTs(batch.max_commit_ts);
      }
      if (needs_resync || idx->state() != VectorIndexState::READY) {
        break;
      }
    }
  }

  if (needs_resync) {
    return RebuildIndexFromCurrentSnapshot(idx);
  }

  if (idx->state() != VectorIndexState::READY) {
    return Status::Ok();
  }

  // Only advance `visible_ts_` to `pre_poll_ts` when no writes to this table
  // occurred after `cur_vis`: `TxnManager` calls `watermark_->Complete()`
  // before `ChangeStream::Publish()`, so unconditionally advancing `visible_ts_`
  // across that window could skip an in-flight table commit!
  const uint64_t cur_vis = idx->visible_ts();
  if (pre_poll_ts > cur_vis &&
      !txn_mgr_->HasTableWritesAfter(idx->table_id(), cur_vis)) {
    idx->AdvanceVisibleTs(pre_poll_ts);
  }

  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_delete_ratio_threshold)) {
    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactEligibleIndexes(safe_gc_ts, /*schedule_async=*/true);
  }
  return Status::Ok();
}

Status VectorIndexManager::SyncAllNow() {
  const std::vector<std::shared_ptr<VectorIndex>> all = SnapshotAllIndexes();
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

Status VectorIndexManager::SyncIndexNow(uint32_t index_id) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr) {
    return Status::Ok();
  }
  return SyncOneIndex(idx);
}

void VectorIndexManager::TriggerReloadIfEvicted(
    const std::shared_ptr<VectorIndex>& idx) {
  if (idx == nullptr || sync_driver_.IsStopped()) {
    return;
  }
  if (!idx->TryBeginReload()) {
    return;
  }

  if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
    if (!sync_driver_.TrySubmitBackgroundTask(
            WorkloadTier::L1_INTERACTIVE,
            [this, idx]() { ReloadOneIndex(idx); }, kReloadFairKey,
            /*bypass_queue_cap=*/true)) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/100'000'000ULL);
    }
    return;
  }

  // Fallback for standalone unit tests without a `CooperativeScheduler`.
  if (sync_driver_.IsStopped()) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }
  ReloadOneIndex(idx);
}

void VectorIndexManager::ReloadOneIndex(
    const std::shared_ptr<VectorIndex>& idx) {
  constexpr uint64_t kReloadFailBackoffNs = 1'000'000'000ULL;

  if (idx == nullptr || sync_driver_.IsStopped() || storage_ == nullptr ||
      txn_mgr_ == nullptr || catalog_ == nullptr) {
    if (idx != nullptr) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    }
    return;
  }

  // Verify the table and HNSW index still exist in Catalog with matching
  // `artifact_id` before performing any disk I/O or subscription work.
  auto table_res = catalog_->GetTableById(idx->table_id());
  const std::shared_ptr<const TableCatalogEntry> table =
      table_res.ok() ? std::move(table_res).value() : nullptr;
  const IndexCatalogEntry* entry = nullptr;
  if (table != nullptr) {
    for (const IndexCatalogEntry& e : table->indexes) {
      if (e.index_id == idx->index_id() && e.IsHnsw() &&
          e.sidecar_artifact_id == idx->artifact_id()) {
        entry = &e;
        break;
      }
    }
  }
  if (table == nullptr || entry == nullptr || entry->key_columns.empty()) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }
  idx->RefreshTable(table, entry->key_columns[0].col_idx);

  // Dekker fence: subscribe to `ChangeStream` strictly BEFORE sampling
  // `recovered_ts` so zero concurrent commits can slip between tail replay
  // and live stream delivery.
  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription new_sub = (cs != nullptr)
                                           ? cs->Subscribe({table->table_id})
                                           : ChangeStream::Subscription{};
  if (cs != nullptr && !new_sub.is_open()) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }
  struct SubGuard {
    ChangeStream::Subscription* sub = nullptr;
    ~SubGuard() noexcept {
      if (sub != nullptr && sub->is_open()) {
        sub->Close();
      }
    }
  } sub_guard{&new_sub};

  const uint64_t recovered_ts = (cs != nullptr) ? new_sub.attached_visible_ts()
                                                : txn_mgr_->CurrentTimestamp();
  const uint64_t history_low = storage_->FullHistoryTsLow();
  const HnswIndexSpec& spec = *entry->SpecAs<HnswIndexSpec>();
  const uint64_t artifact_id = entry->sidecar_artifact_id;
  const HnswVectorEncoding expected_enc =
      EncodingFromQuantization(spec.quantization);
  const auto& dir = idx->artifact_dir();

  std::shared_ptr<const HnswGraph> graph_ptr;
  uint64_t disk_applied_ts = 0;
  uint64_t disk_gen = 1;
  uint64_t min_vis_ts = idx->min_visible_snapshot_ts();
  bool loaded_from_disk = false;

  auto man_res = hnsw_format::LoadManifest(dir);
  if (man_res.ok()) {
    const VectorIndexManifest& man = man_res.value();
    const bool meta_ok = (man.artifact_id == artifact_id &&
                          man.dim == idx->dim() && man.metric == spec.metric &&
                          man.encoding == expected_enc && man.active_gen > 0);
    const bool history_ok = (man.applied_ts >= recovered_ts) ||
                            (man.applied_ts + 1u >= history_low);

    if (meta_ok && history_ok) {
      auto snap_res = hnsw_format::LoadGraphFromFile(
          hnsw_format::GraphFilePath(dir, man.active_gen));
      if (snap_res.ok() && snap_res.value().applied_ts == man.applied_ts &&
          snap_res.value().artifact_id == man.artifact_id &&
          snap_res.value().graph.encoding() == expected_enc) {
        graph_ptr = std::make_shared<const HnswGraph>(
            std::move(snap_res.value().graph));
        disk_applied_ts = man.applied_ts;
        disk_gen = man.active_gen;
        min_vis_ts = std::max(min_vis_ts, man.min_visible_snapshot_ts);
        loaded_from_disk = true;
      } else {
        RSQL_LOG(OPS, WARN, "vector_index_reload_corrupt_snapshot_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("err", snap_res.ok() ? "manifest/graph metadata mismatch"
                                         : snap_res.status().message()));
      }
    }
  }

  if (!loaded_from_disk) {
    if (sync_driver_.IsStopped() ||
        idx->state() != VectorIndexState::RELOADING) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/0);
      return;
    }

    auto built = BuildGraphFromSnapshot(
        *table, *entry, idx->dim(), recovered_ts, [this, &idx]() -> Status {
          if (sync_driver_.IsStopped() ||
              idx->state() != VectorIndexState::RELOADING) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "vector index reload aborted");
          }
          return Status::Ok();
        });
    if (!built.ok()) {
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }

    if (sync_driver_.IsStopped() ||
        idx->state() != VectorIndexState::RELOADING) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/0);
      return;
    }

    const uint64_t prev_gen =
        std::max(idx->active_gen(),
                 man_res.ok() ? man_res.value().active_gen : uint64_t{0});
    const uint64_t next_gen = prev_gen + 1u;
    const auto gpath = hnsw_format::GraphFilePath(dir, next_gen);
    if (Status st = hnsw_format::SaveGraphToFile(gpath, built.value(),
                                                 artifact_id, recovered_ts);
        !st.ok()) {
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }

    min_vis_ts = std::max(min_vis_ts, recovered_ts);
    VectorIndexManifest man;
    man.artifact_id = artifact_id;
    man.active_gen = next_gen;
    man.applied_ts = recovered_ts;
    man.min_visible_snapshot_ts = min_vis_ts;
    man.dim = idx->dim();
    man.m = spec.m;
    man.ef_construction = spec.ef_construction;
    man.metric = spec.metric;
    man.encoding = expected_enc;
    if (Status st = hnsw_format::SaveManifest(dir, man); !st.ok()) {
      std::error_code rm_ec;
      std::filesystem::remove(gpath, rm_ec);
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }
    if (prev_gen > 0) {
      std::error_code rm_ec;
      std::filesystem::remove(hnsw_format::GraphFilePath(dir, prev_gen), rm_ec);
    }
    graph_ptr = std::make_shared<const HnswGraph>(std::move(built).value());
    disk_applied_ts = recovered_ts;
    disk_gen = next_gen;
  }

  // Anti-thrash memory-cap pre-check: if the graph alone exceeds the total
  // `VECTOR_INDEX` budget limit, abort immediately without scanning delta tail
  // or evicting sibling resident indexes.
  const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->VectorIndexLimitBytes() : 0u;
  if (budget_limit > 0 && graph_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "vector_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("graph_bytes", graph_bytes),
             KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(kReloadFailBackoffNs);
    return;
  }

  // Off-lock Zero-WAL tail replay `(disk_applied_ts, recovered_ts]` into a
  // local `VectorDeltaStore` BEFORE reserving/evicting siblings so a large
  // tail delta that pushes `graph_bytes + delta_bytes > budget_limit` aborts
  // cleanly without evicting any resident sibling index.
  VectorDeltaStore local_delta;
  if (disk_applied_ts < recovered_ts) {
    if (Status st = ReplayDeltaTailIntoDeltaStore(
            idx, table, entry->key_columns[0].col_idx, disk_applied_ts + 1u,
            recovered_ts, &local_delta);
        !st.ok()) {
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }
  }

  const uint64_t delta_bytes = local_delta.EstimatedMemoryBytes();
  const uint64_t total_bytes = graph_bytes + delta_bytes;
  if (budget_limit > 0 && total_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "vector_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("graph_bytes", graph_bytes),
             KV("delta_bytes", delta_bytes), KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(kReloadFailBackoffNs);
    return;
  }

  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(kReloadFailBackoffNs);
    return;
  }

  struct BytesGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~BytesGuard() noexcept {
      if (pool != nullptr && bytes > 0) {
        pool->ReleaseVectorIndex(bytes);
      }
    }
  } bytes_guard{memory_pool_, total_bytes};

  // Hand ownership of reserved bytes and `new_sub` atomically to `VectorIndex`.
  bytes_guard.bytes = 0;
  sub_guard.sub = nullptr;
  const bool installed = idx->InstallReloadedGraph(
      std::move(graph_ptr), std::move(local_delta), disk_applied_ts,
      recovered_ts, disk_gen, graph_bytes, delta_bytes, std::move(new_sub),
      min_vis_ts);
  if (installed) {
    RSQL_LOG(OPS, INFO, "vector_index_reloaded",
             KV("index_id", idx->index_id()), KV("artifact_id", artifact_id),
             KV("from_disk", loaded_from_disk), KV("graph_bytes", graph_bytes),
             KV("delta_bytes", delta_bytes), KV("applied_ts", disk_applied_ts),
             KV("visible_ts", recovered_ts));
    WakeSync();
  }
}

Result<bool> VectorIndexManager::WaitForVisibleTs(
    uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
    uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->artifact_id() != expected_artifact_id) {
    return false;
  }

  VectorIndexState st = idx->state();
  if (st == VectorIndexState::EVICTED) {
    TriggerReloadIfEvicted(idx);
    st = idx->state();
  }
  if (st != VectorIndexState::READY && st != VectorIndexState::RELOADING) {
    return false;
  }
  if (st == VectorIndexState::READY && idx->visible_ts() >= target_ts) {
    return true;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  for (;;) {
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

    st = idx->state();
    if (st == VectorIndexState::READY && idx->visible_ts() >= target_ts) {
      return true;
    }
    if (st != VectorIndexState::READY && st != VectorIndexState::RELOADING) {
      return false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const uint64_t rem_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count());

    if (st == VectorIndexState::RELOADING) {
      const uint64_t slice_ms =
          std::max<uint64_t>(1u, std::min<uint64_t>(rem_ms, 10u));
      auto wait_res =
          idx->WaitForVisibleTs(target_ts, slice_ms, activity, cancel_flag);
      if (!wait_res.ok()) {
        return wait_res.status();
      }
      if (wait_res.value()) {
        return true;
      }
      continue;
    }

    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      WakeSync();
      // Wait in bounded 5ms slices so if a concurrent commit crossed
      // `watermark_->Complete()` just before `ChangeStream::Publish()`, a
      // follow-up `WakeSync()` picks it up promptly.
      const uint64_t slice_ms =
          std::max<uint64_t>(1u, std::min<uint64_t>(rem_ms, 5u));
      auto wait_res =
          idx->WaitForVisibleTs(target_ts, slice_ms, activity, cancel_flag);
      if (!wait_res.ok()) {
        return wait_res.status();
      }
      if (wait_res.value()) {
        return true;
      }
    } else {
      if (Status sync_st = SyncOneIndex(idx); !sync_st.ok()) {
        return sync_st;
      }
      if (idx->state() == VectorIndexState::READY &&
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
}

// =============================================================================
// Background Compaction, Flush, Watermark & Telemetry
// =============================================================================

Status VectorIndexManager::CompactEligible(uint64_t safe_gc_ts,
                                           bool schedule_async) {
  if (sync_driver_.IsStopped()) {
    return Status::Ok();
  }

  if (schedule_async && scheduler_ != nullptr && !scheduler_->IsStopping()) {
    (void)sync_driver_.ScheduleCompactionIfIdle(safe_gc_ts);
    return Status::Ok();
  }

  const auto all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (sync_driver_.IsStopped()) {
      break;
    }
    if (idx->NeedsCompaction(config_.delta_merge_threshold,
                             config_.compaction_delete_ratio_threshold)) {
      std::lock_guard<std::mutex> slk(idx->sync_mutex());
      if (Status st = idx->CompactAndCheckpoint(safe_gc_ts, /*force=*/false);
          !st.ok() && first_err.ok()) {
        first_err = std::move(st);
      }
    }
  }
  return first_err;
}

Status VectorIndexManager::CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                        bool force) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr) {
    return Status::Ok();
  }
  if (Status st = SyncOneIndex(idx); !st.ok()) {
    return st;
  }
  std::lock_guard<std::mutex> slk(idx->sync_mutex());
  return idx->CompactAndCheckpoint(safe_gc_ts, force);
}

Status VectorIndexManager::FlushAll() {
  if (Status st = SyncAllNow(); !st.ok()) {
    return st;
  }
  const uint64_t safe_gc_ts =
      (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
  const auto all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (Status st = idx->CompactAndCheckpoint(safe_gc_ts, /*force=*/true);
        !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
  }
  return first_err;
}

uint64_t VectorIndexManager::MinDurableAppliedTs() const noexcept {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr && idx->state() == VectorIndexState::READY) {
      min_ts = std::min(min_ts, idx->applied_ts());
    }
  }
  return min_ts;
}

std::vector<VectorIndexTelemetryRow> VectorIndexManager::GetTelemetryRows()
    const {
  const uint64_t global_ts =
      (txn_mgr_ != nullptr) ? txn_mgr_->CurrentTimestamp() : 0u;
  const auto all = SnapshotAllIndexes();
  std::vector<VectorIndexTelemetryRow> rows;
  rows.reserve(all.size());
  for (const auto& idx : all) {
    rows.push_back(idx->GetTelemetryRow(global_ts));
  }
  std::sort(rows.begin(), rows.end(),
            [](const VectorIndexTelemetryRow& a,
               const VectorIndexTelemetryRow& b) noexcept {
              return a.index_id < b.index_id;
            });
  return rows;
}

}  // namespace rocksql
