// =============================================================================
// vector_index/vector_index_manager.cpp — Per-Database HNSW Vector Index Mgr
// =============================================================================

#include "vector_index/vector_index_manager.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/hnsw_format.hpp"

namespace rocksql {
namespace {

[[nodiscard]] uint16_t ResolveIndexVectorDim(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry) {
  if (index_entry.key_columns.empty()) {
    return 0u;
  }
  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  if (col_idx >= table.columns.size()) {
    return 0u;
  }
  const LogicalType& col_type = table.columns[col_idx].type;
  if (col_type.id != TypeId::VECTOR) {
    return 0u;
  }
  return col_type.vector_dim;
}

[[nodiscard]] VectorIndexManifest MakeManifest(uint64_t artifact_id,
                                               uint64_t active_gen,
                                               uint64_t applied_ts,
                                               uint64_t min_vis_ts,
                                               uint16_t dim,
                                               const HnswIndexSpec& spec) {
  VectorIndexManifest man;
  man.artifact_id = artifact_id;
  man.active_gen = active_gen;
  man.applied_ts = applied_ts;
  man.min_visible_snapshot_ts = min_vis_ts;
  man.dim = dim;
  man.m = spec.m;
  man.ef_construction = spec.ef_construction;
  man.metric = spec.metric;
  man.encoding = EncodingFromQuantization(spec.quantization);
  return man;
}

[[nodiscard]] bool ManifestMatches(const VectorIndexManifest& man,
                                   uint64_t artifact_id, uint16_t dim,
                                   const HnswIndexSpec& spec) noexcept {
  return man.artifact_id == artifact_id && man.active_gen > 0u &&
         man.dim == dim && man.metric == spec.metric &&
         man.encoding == EncodingFromQuantization(spec.quantization);
}

[[nodiscard]] Status SaveGraphAndManifest(const std::filesystem::path& dir,
                                          uint64_t artifact_id, uint64_t gen,
                                          uint64_t applied_ts,
                                          uint64_t min_vis_ts, uint16_t dim,
                                          const HnswIndexSpec& spec,
                                          const HnswGraph& graph) {
  const auto gpath = hnsw_format::GraphFilePath(dir, gen);
  if (Status st =
          hnsw_format::SaveGraphToFile(gpath, graph, artifact_id, applied_ts);
      !st.ok()) {
    return st;
  }

  const VectorIndexManifest man =
      MakeManifest(artifact_id, gen, applied_ts, min_vis_ts, dim, spec);
  if (Status st = hnsw_format::SaveManifest(dir, man); !st.ok()) {
    std::error_code rm_ec;
    std::filesystem::remove(gpath, rm_ec);
    return st;
  }
  return Status::Ok();
}

void RemoveGraphFileQuietly(const std::filesystem::path& dir,
                            uint64_t gen) noexcept {
  if (gen > 0u) {
    std::error_code rm_ec;
    std::filesystem::remove(hnsw_format::GraphFilePath(dir, gen), rm_ec);
  }
}

}  // namespace

// =============================================================================
// Construction & Destruction
// =============================================================================

VectorIndexManager::VectorIndexManager(StorageAccess* storage,
                                       TxnManager* txn_mgr, Catalog* catalog,
                                       RootMemoryPool* memory_pool,
                                       CooperativeScheduler* scheduler,
                                       VectorIndexManagerConfig config)
    : Base(storage, txn_mgr, catalog, memory_pool, scheduler),
      config_(config) {}

VectorIndexManager::~VectorIndexManager() noexcept {
  // Drain background tasks before `config_` tears down.
  Stop();
}

// =============================================================================
// CRTP Entry Validation & Simple Domain Hooks
// =============================================================================

bool VectorIndexManager::MatchesIndexEntry(
    const IndexCatalogEntry& entry) const noexcept {
  return entry.IsHnsw();
}

bool VectorIndexManager::IsValidIndexEntry(
    const TableCatalogEntry& table,
    const IndexCatalogEntry& entry) const noexcept {
  return entry.SpecAs<HnswIndexSpec>() != nullptr &&
         ResolveIndexVectorDim(table, entry) > 0u;
}

void VectorIndexManager::DoOnIndexActivated(
    const std::shared_ptr<VectorIndex>& idx) {
  if (idx != nullptr && idx->state() == SidecarResidencyState::READY &&
      idx->IsDirty()) {
    const uint64_t gc_low =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactOneIndex(idx, gc_low, /*force=*/true);
  }
}

Status VectorIndexManager::DoApplyEvent(const std::shared_ptr<VectorIndex>& idx,
                                        const ChangeEvent& ev) {
  return idx->ApplySingleEvent(ev, storage_);
}

void VectorIndexManager::DoRefreshTableSchema(
    const std::shared_ptr<VectorIndex>& idx,
    std::shared_ptr<const TableCatalogEntry> latest_table) {
  if (idx != nullptr && latest_table != nullptr) {
    idx->SetTable(std::move(latest_table));
  }
}

bool VectorIndexManager::DoShouldCompactEligible(
    const std::shared_ptr<VectorIndex>& idx, uint64_t /*safe_gc_ts*/) const {
  return idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_delete_ratio_threshold);
}

void VectorIndexManager::DoMaybeScheduleCompaction(
    const std::shared_ptr<VectorIndex>& idx) {
  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_delete_ratio_threshold)) {
    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactEligible(safe_gc_ts, /*schedule_async=*/true);
  }
}

Status VectorIndexManager::DoCompactOne(const std::shared_ptr<VectorIndex>& idx,
                                        uint64_t safe_gc_ts, bool force) {
  // `VectorIndex::CompactAndCheckpoint` acquires `artifact_io_gate_` strictly
  // in Phase 3 around graph/manifest disk writes (not during CPU compaction).
  return idx->CompactAndCheckpoint(safe_gc_ts, force);
}

std::vector<VectorIndexTelemetryRow> VectorIndexManager::GetTelemetryRows()
    const {
  return CollectTelemetryRows<VectorIndexTelemetryRow>(
      [](const VectorIndex& idx, uint64_t cur_ts) {
        return idx.GetTelemetryRow(cur_ts);
      });
}

// =============================================================================
// Snapshot Building & Delta Tail Replay
// =============================================================================

Result<HnswGraph> VectorIndexManager::BuildGraphFromSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint16_t dim, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) const {
  if (storage_ == nullptr || !index_entry.IsHnsw() || dim == 0u ||
      index_entry.key_columns.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "VectorIndexManager::BuildGraphFromSnapshot invalid arguments");
  }

  const HnswIndexSpec* spec = index_entry.SpecAs<HnswIndexSpec>();
  if (spec == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "VectorIndexManager::BuildGraphFromSnapshot missing HnswIndexSpec");
  }

  const uint32_t col_idx = index_entry.key_columns[0].col_idx;
  const uint32_t sid = table.effective_storage_id_for_read_ts(snapshot_ts);
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  std::vector<LogicalType> full_schema;
  full_schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }
  const uint32_t proj[1] = {col_idx};

  HnswGraph graph(dim, spec->metric, spec->m, spec->ef_construction,
                  EncodingFromQuantization(spec->quantization));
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
    if ((++scanned & 0xFFu) == 0u) {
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
    if (logical_key.size() < 6u) {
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

    const std::string_view logical_pk = logical_key.substr(6u);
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
  if (min_ts > max_ts || storage_ == nullptr || idx == nullptr ||
      table == nullptr) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6u) {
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
        if ((++scanned & 0xFFu) == 0u) {
          if (sync_driver_.IsStopped() || idx->is_dropping() ||
              idx->state() != SidecarResidencyState::RELOADING) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "vector index reload aborted");
          }
        }
        if (logical_key.size() < 6u) {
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

// =============================================================================
// Prebuild, Open / Recovery, Fresh Build & Prebuilt Activation
// =============================================================================

Status VectorIndexManager::DoPrebuildSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  const uint16_t dim = ResolveIndexVectorDim(*table, index_entry);
  if (dim == 0u) {
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "HNSW index requires a fixed-dimension VECTOR(dim) column");
  }

  const HnswIndexSpec& spec = *index_entry.SpecAs<HnswIndexSpec>();
  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const std::filesystem::path dir = ArtifactDirPath(artifact_id);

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
  // when the new graph cannot fit even after LRU-evicting cold indexes.
  const uint64_t graph_bytes = built.value().EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(graph_bytes, index_entry.index_id)) {
    cleanup_dir();
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "vector index exceeds vector_index_memory_budget_bytes");
  }
  ScopedSidecarReservation guard(memory_pool_, graph_bytes);

  if (Status st = SaveGraphAndManifest(dir, artifact_id, /*gen=*/1u,
                                       snapshot_ts, snapshot_ts, dim, spec,
                                       built.value());
      !st.ok()) {
    cleanup_dir();
    return st;
  }

  return Status::Ok();
}

Result<std::shared_ptr<VectorIndex>> VectorIndexManager::DoOpenOrRecoverIndex(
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

Result<std::shared_ptr<VectorIndex>> VectorIndexManager::RecoverSingleIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription sub, uint64_t recovered_ts) {
  const HnswIndexSpec* spec = index_entry.SpecAs<HnswIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "VectorIndexManager::RecoverSingleIndex invalid");
  }
  const uint16_t dim = ResolveIndexVectorDim(*table, index_entry);
  if (dim == 0u) {
    sub.Close();
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "HNSW index requires a fixed-dimension VECTOR(dim) column");
  }

  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const uint64_t history_low = storage_->FullHistoryTsLow();
  const HnswVectorEncoding expected_enc =
      EncodingFromQuantization(spec->quantization);

  bool loaded_from_disk = false;
  std::shared_ptr<const HnswGraph> graph_ptr;
  uint64_t applied_ts = 0;
  uint64_t active_gen = 1;
  uint64_t min_vis_snap_ts = index_entry.created_commit_ts;

  auto man_res = hnsw_format::LoadManifest(dir);
  if (man_res.ok()) {
    const VectorIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatches(man, artifact_id, dim, *spec);
    // Reject checkpoints ahead of the recovered RocksDB timeline
    // (`sync_wal=false`), and require full MVCC history across
    // `(applied_ts, recovered_ts]`.
    const bool history_ok =
        (man.applied_ts <= recovered_ts) &&
        ((man.applied_ts == recovered_ts) ||
         (man.applied_ts + 1u >= history_low));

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
                 KV("index_id", index_entry.index_id),
                 KV("artifact_id", artifact_id),
                 KV("err", snap_res.ok() ? "manifest/graph metadata mismatch"
                                         : snap_res.status().message()));
      }
    }
  }

  auto rebuild_and_persist = [&](uint64_t prev_gen, uint64_t snap_ts,
                                 bool* io_retired_out) -> Status {
    *io_retired_out = false;
    auto built =
        BuildGraphFromSnapshot(*table, index_entry, dim, snap_ts, nullptr);
    if (!built.ok()) {
      return built.status();
    }
    const uint64_t next_gen = (prev_gen > 0u) ? (prev_gen + 1u) : 1u;
    min_vis_snap_ts = std::max(min_vis_snap_ts, snap_ts);

    auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
    if (!io_guard) {
      *io_retired_out = true;
      return Status::Ok();
    }
    if (Status st =
            SaveGraphAndManifest(dir, artifact_id, next_gen, snap_ts,
                                 min_vis_snap_ts, dim, *spec, built.value());
        !st.ok()) {
      return st;
    }
    if (prev_gen > 0u && prev_gen != next_gen) {
      RemoveGraphFileQuietly(dir, prev_gen);
    }
    graph_ptr = std::make_shared<const HnswGraph>(std::move(built).value());
    applied_ts = snap_ts;
    active_gen = next_gen;
    return Status::Ok();
  };

  if (!loaded_from_disk) {
    const uint64_t prev_gen = man_res.ok() ? man_res.value().active_gen : 0u;
    bool io_retired = false;
    if (Status st = rebuild_and_persist(prev_gen, recovered_ts, &io_retired);
        !st.ok()) {
      sub.Close();
      return st;
    }
    if (io_retired) {
      sub.Close();
      return std::shared_ptr<VectorIndex>{};
    }
  } else if (applied_ts < recovered_ts) {
    // `ForEachRawDataDeltaInRange` collapses multiple versions per key in
    // `(applied_ts, recovered_ts]`.
    min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
  }

  const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(graph_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }

  auto vidx = std::make_shared<VectorIndex>(
      table, index_entry, dim, dir, memory_pool_,
      reserved ? std::move(graph_ptr) : nullptr, applied_ts, active_gen,
      reserved ? graph_bytes : 0u, std::move(sub), min_vis_snap_ts,
      /*start_evicted=*/!reserved, artifact_io_gate_);

  if (reserved && loaded_from_disk && applied_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoIndex(vidx, table, applied_ts + 1u,
                                         recovered_ts);
    if (!st.ok()) {
      if (ToastCodec::IsMissingBlobError(st)) {
        RSQL_LOG(OPS, WARN, "vector_index_recovery_tail_blob_gc_rebuild",
                 KV("index_id", index_entry.index_id),
                 KV("artifact_id", artifact_id), KV("err", st.message()));
        vidx->MarkDroppingAndClose();

        ChangeStream::Subscription fresh_sub;
        const uint64_t rebuild_ts =
            SubscribeWithDekkerTs(table->table_id, &fresh_sub);
        bool io_retired = false;
        if (Status rb_st =
                rebuild_and_persist(active_gen, rebuild_ts, &io_retired);
            !rb_st.ok()) {
          fresh_sub.Close();
          return rb_st;
        }
        if (io_retired) {
          fresh_sub.Close();
          return std::shared_ptr<VectorIndex>{};
        }
        const uint64_t rb_bytes = graph_ptr->EstimatedMemoryBytes();
        const bool rb_reserved =
            TryReserveWithLruEviction(rb_bytes, index_entry.index_id);
        if (!rb_reserved) {
          fresh_sub.Close();
        }
        return std::make_shared<VectorIndex>(
            std::move(table), index_entry, dim, dir, memory_pool_,
            rb_reserved ? std::move(graph_ptr) : nullptr, rebuild_ts,
            active_gen, rb_reserved ? rb_bytes : 0u, std::move(fresh_sub),
            min_vis_snap_ts, /*start_evicted=*/!rb_reserved, artifact_io_gate_);
      }
      vidx->MarkDroppingAndClose();
      return st;
    }

    if (vidx->state() == SidecarResidencyState::EVICTED) {
      std::lock_guard<std::mutex> slk(vidx->sync_mutex());
      vidx->subscription().Close();
    } else {
      vidx->AdvanceVisibleTs(recovered_ts);
    }
  }

  return vidx;
}

Result<std::shared_ptr<VectorIndex>>
VectorIndexManager::ActivatePrebuiltInternal(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  const HnswIndexSpec* spec = index_entry.SpecAs<HnswIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid HNSW index");
  }
  const uint16_t dim = ResolveIndexVectorDim(*table, index_entry);
  if (dim == 0u) {
    pre_backfill_sub.Close();
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "HNSW index requires a fixed-dimension VECTOR(dim) column");
  }

  auto man_res = hnsw_format::LoadManifest(dir);
  if (!man_res.ok()) {
    pre_backfill_sub.Close();
    return man_res.status();
  }
  const VectorIndexManifest& man = man_res.value();
  if (!ManifestMatches(man, index_entry.sidecar_artifact_id, dim, *spec)) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: manifest metadata mismatch");
  }
  auto snap_res = hnsw_format::LoadGraphFromFile(
      hnsw_format::GraphFilePath(dir, man.active_gen));
  if (!snap_res.ok()) {
    pre_backfill_sub.Close();
    return snap_res.status();
  }
  const HnswVectorEncoding expected_enc =
      EncodingFromQuantization(spec->quantization);
  if (snap_res.value().artifact_id != man.artifact_id ||
      snap_res.value().applied_ts != man.applied_ts ||
      snap_res.value().graph.encoding() != expected_enc) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: graph metadata mismatch");
  }

  auto graph_ptr =
      std::make_shared<const HnswGraph>(std::move(snap_res.value().graph));
  const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  const uint64_t initial_min_vis =
      std::max(backfill_read_ts, man.min_visible_snapshot_ts);

  const bool reserved =
      TryReserveWithLruEviction(graph_bytes, index_entry.index_id);
  if (!reserved) {
    pre_backfill_sub.Close();
    return std::make_shared<VectorIndex>(
        std::move(table), index_entry, dim, dir, memory_pool_, nullptr,
        backfill_read_ts, man.active_gen, /*initial_tracked_bytes=*/0u,
        ChangeStream::Subscription{}, initial_min_vis, /*start_evicted=*/true,
        artifact_io_gate_);
  }

  auto vidx = std::make_shared<VectorIndex>(
      table, index_entry, dim, dir, memory_pool_, std::move(graph_ptr),
      backfill_read_ts, man.active_gen, graph_bytes,
      std::move(pre_backfill_sub), initial_min_vis, /*start_evicted=*/false,
      artifact_io_gate_);

  // Drain concurrent commits in `(backfill_read_ts, commit_ts]` from
  // `pre_backfill_sub`, falling back to Dekker-fenced RocksDB tail replay on
  // overflow or batch decode failure.
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  bool need_tail_replay = false;
  if (cs != nullptr && vidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(vidx->sync_mutex());
    (void)DrainStreamBatchesLocked(cs, vidx, backfill_read_ts,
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

    std::shared_ptr<const TableCatalogEntry> replay_tbl = table;
    const IndexCatalogEntry* live_entry = nullptr;
    if (FetchLiveTableAndEntry(table->table_id, index_entry.index_id,
                               index_entry.sidecar_artifact_id, &replay_tbl,
                               &live_entry)) {
      DoRefreshTableSchema(vidx, replay_tbl);
    } else {
      replay_tbl = table;
    }

    std::unique_lock<std::mutex> slk(vidx->sync_mutex());
    if (cs != nullptr) {
      vidx->subscription().Close();
      vidx->subscription() = std::move(fresh_sub);
    }
    if (tail_end > backfill_read_ts) {
      if (storage_ == nullptr ||
          backfill_read_ts + 1u < storage_->FullHistoryTsLow()) {
        slk.unlock();
        vidx->MarkDroppingAndClose();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "HNSW activation tail history pruned; caller must fall back to "
            "post-commit rebuild");
      }
      if (Status st = ReplayDeltaTailIntoIndex(
              vidx, replay_tbl, backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        slk.unlock();
        vidx->MarkDroppingAndClose();
        return st;
      }
    }
    if (vidx->state() == SidecarResidencyState::EVICTED) {
      vidx->subscription().Close();
    } else if (tail_end > backfill_read_ts) {
      vidx->AdvanceMinVisibleSnapshotTs(tail_end);
      vidx->AdvanceVisibleTs(tail_end);
    }
  } else if (vidx->state() == SidecarResidencyState::READY &&
             commit_ts > vidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             vidx->visible_ts()))) {
    vidx->AdvanceVisibleTs(commit_ts);
  }

  return vidx;
}

Result<std::shared_ptr<VectorIndex>> VectorIndexManager::DoBuildFreshIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
    ChangeStream::Subscription sub, uint64_t snap_ts) {
  const HnswIndexSpec* spec = index_entry.SpecAs<HnswIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "VectorIndexManager::DoBuildFreshIndex invalid entry");
  }
  const uint16_t dim = ResolveIndexVectorDim(*table, index_entry);
  if (dim == 0u) {
    sub.Close();
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "HNSW index requires a fixed-dimension VECTOR(dim) column");
  }

  auto built =
      BuildGraphFromSnapshot(*table, index_entry, dim, snap_ts, nullptr);
  if (!built.ok()) {
    sub.Close();
    return built.status();
  }

  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const std::filesystem::path dir(artifact_dir);
  {
    auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
    if (!io_guard) {
      sub.Close();
      return std::shared_ptr<VectorIndex>{};
    }
    if (Status st = SaveGraphAndManifest(dir, artifact_id, /*gen=*/1u, snap_ts,
                                         snap_ts, dim, *spec, built.value());
        !st.ok()) {
      sub.Close();
      return st;
    }
  }

  auto graph_ptr = std::make_shared<const HnswGraph>(std::move(built).value());
  const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(graph_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }

  return std::make_shared<VectorIndex>(
      std::move(table), index_entry, dim, dir, memory_pool_,
      reserved ? std::move(graph_ptr) : nullptr, snap_ts, /*initial_gen=*/1u,
      reserved ? graph_bytes : 0u, std::move(sub), snap_ts,
      /*start_evicted=*/!reserved, artifact_io_gate_);
}

// =============================================================================
// Resync Rebuild & Single-Flight Cold Reload
// =============================================================================

Status VectorIndexManager::DoResyncOne(
    const std::shared_ptr<VectorIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->is_dropping()) {
    return Status::Ok();
  }

  // Precondition: caller holds `idx->sync_mutex()` continuously from
  // `DrainStreamBatchesLocked` through `InstallResyncedGraph` /
  // `AbortResyncToEvicted`.
  uint64_t resync_epoch = 0;
  if (!idx->TryBeginResync(&resync_epoch)) {
    return Status::Ok();
  }
  struct ResyncGuard {
    std::shared_ptr<VectorIndex> target;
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
  DoRefreshTableSchema(idx, table);

  auto built =
      BuildGraphFromSnapshot(*table, *entry, idx->dim(), snap_ts, nullptr);
  if (!built.ok()) {
    new_sub.Close();
    return built.status();
  }
  if (idx->is_dropping()) {
    new_sub.Close();
    return Status::Ok();
  }

  const uint64_t old_gen = idx->active_gen();
  const uint64_t new_gen = old_gen + 1u;
  const uint64_t new_min_vis_ts =
      std::max(idx->min_visible_snapshot_ts(), snap_ts);
  {
    auto io_guard = artifact_io_gate_->TryBeginWrite(idx->artifact_id());
    if (!io_guard || idx->is_dropping()) {
      new_sub.Close();
      return Status::Ok();
    }

    if (Status st = SaveGraphAndManifest(
            idx->artifact_dir(), idx->artifact_id(), new_gen, snap_ts,
            new_min_vis_ts, idx->dim(), idx->hnsw_spec(), built.value());
        !st.ok()) {
      new_sub.Close();
      return st;
    }

    auto graph_ptr =
        std::make_shared<const HnswGraph>(std::move(built).value());
    const uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
    if (!TryReserveWithLruEviction(graph_bytes, idx->index_id())) {
      new_sub.Close();
      if (old_gen != new_gen) {
        RemoveGraphFileQuietly(idx->artifact_dir(), old_gen);
      }
      return Status::Ok();
    }

    resync_guard.committed = true;
    const bool installed = idx->InstallResyncedGraph(
        resync_epoch, std::move(graph_ptr), snap_ts, new_gen, graph_bytes,
        std::move(new_sub), new_min_vis_ts);
    if (installed && old_gen != new_gen) {
      RemoveGraphFileQuietly(idx->artifact_dir(), old_gen);
    }
  }
  return Status::Ok();
}

Status VectorIndexManager::DoReloadOne(const std::shared_ptr<VectorIndex>& idx,
                                       uint64_t reload_epoch) {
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
      if (sub != nullptr && sub->is_open()) {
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
  const HnswIndexSpec* spec = entry->SpecAs<HnswIndexSpec>();
  idx->SetTable(table);

  const uint64_t history_low = storage_->FullHistoryTsLow();
  const uint64_t artifact_id = entry->sidecar_artifact_id;
  const HnswVectorEncoding expected_enc =
      EncodingFromQuantization(spec->quantization);
  const std::filesystem::path& dir = idx->artifact_dir();

  std::shared_ptr<const HnswGraph> graph_ptr;
  uint64_t disk_applied_ts = 0;
  uint64_t disk_gen = 1;
  uint64_t min_vis_ts = idx->min_visible_snapshot_ts();
  bool loaded_from_disk = false;

  auto man_res = hnsw_format::LoadManifest(dir);
  if (man_res.ok()) {
    const VectorIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatches(man, artifact_id, idx->dim(), *spec);
    const bool history_ok =
        (man.applied_ts <= recovered_ts) &&
        ((man.applied_ts == recovered_ts) ||
         (man.applied_ts + 1u >= history_low));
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

  auto reload_aborted = [&]() noexcept {
    return sync_driver_.IsStopped() || idx->is_dropping() ||
           idx->state() != SidecarResidencyState::RELOADING;
  };

  auto rebuild_and_persist_snapshot = [&]() -> bool {
    if (reload_aborted()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      return false;
    }

    auto built = BuildGraphFromSnapshot(
        *table, *entry, idx->dim(), recovered_ts, [&]() -> Status {
          return reload_aborted()
                     ? Status::Error(SqlState::QUERY_CANCELED,
                                     "vector index reload aborted")
                     : Status::Ok();
        });
    if (!built.ok()) {
      idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                built.status().message());
      return false;
    }
    if (reload_aborted()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      return false;
    }

    const uint64_t prev_gen =
        std::max(idx->active_gen(),
                 man_res.ok() ? man_res.value().active_gen : uint64_t{0});
    const uint64_t next_gen = prev_gen + 1u;
    {
      auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
      if (!io_guard || reload_aborted()) {
        idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
        return false;
      }

      min_vis_ts = std::max(min_vis_ts, recovered_ts);
      if (Status st =
              SaveGraphAndManifest(dir, artifact_id, next_gen, recovered_ts,
                                   min_vis_ts, idx->dim(), *spec, built.value());
          !st.ok()) {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return false;
      }
      RemoveGraphFileQuietly(dir, prev_gen);
    }

    graph_ptr = std::make_shared<const HnswGraph>(std::move(built).value());
    disk_applied_ts = recovered_ts;
    disk_gen = next_gen;
    loaded_from_disk = false;
    return true;
  };

  if (!loaded_from_disk && !rebuild_and_persist_snapshot()) {
    return Status::Ok();
  }

  // Anti-thrash budget pre-check BEFORE tail replay or sibling eviction.
  uint64_t graph_bytes = graph_ptr->EstimatedMemoryBytes();
  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->VectorIndexLimitBytes() : 0u;
  if (budget_limit > 0u && graph_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "vector_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("graph_bytes", graph_bytes),
             KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "vector graph exceeds memory limit");
    return Status::Ok();
  }

  // Off-lock Zero-WAL tail replay `(disk_applied_ts, recovered_ts]` into a
  // local `VectorDeltaStore` BEFORE reserving/evicting siblings.
  VectorDeltaStore local_delta;
  if (disk_applied_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoDeltaStore(
        idx, table, entry->key_columns[0].col_idx, disk_applied_ts + 1u,
        recovered_ts, &local_delta);
    if (!st.ok()) {
      if (loaded_from_disk &&
          (ToastCodec::IsMissingBlobError(st) ||
           storage_->FullHistoryTsLow() > disk_applied_ts + 1u)) {
        RSQL_LOG(OPS, WARN, "vector_index_reload_tail_pruned_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("disk_applied_ts", disk_applied_ts),
                 KV("history_low", storage_->FullHistoryTsLow()));
        if (!rebuild_and_persist_snapshot()) {
          return Status::Ok();
        }
        graph_bytes = graph_ptr->EstimatedMemoryBytes();
        if (budget_limit > 0u && graph_bytes > budget_limit) {
          idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                    "vector graph exceeds memory limit");
          return Status::Ok();
        }
        local_delta.Clear();
      } else {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return Status::Ok();
      }
    } else {
      min_vis_ts = std::max(min_vis_ts, recovered_ts);
    }
  }

  const uint64_t delta_bytes = local_delta.EstimatedMemoryBytes();
  const uint64_t total_bytes = graph_bytes + delta_bytes;
  if (budget_limit > 0u && total_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "vector_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("graph_bytes", graph_bytes),
             KV("delta_bytes", delta_bytes), KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "vector graph + delta exceeds memory limit");
    return Status::Ok();
  }

  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "vector_index memory pool exhausted");
    return Status::Ok();
  }
  ScopedSidecarReservation bytes_guard(memory_pool_, total_bytes);

  if (reload_aborted()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }

  // Hand ownership of reserved bytes and `new_sub` atomically to
  // `InstallReloadedGraph` (which releases them cleanly on concurrent DROP).
  bytes_guard.Disarm();
  sub_guard.sub = nullptr;
  const bool installed = idx->InstallReloadedGraph(
      reload_epoch, std::move(graph_ptr), std::move(local_delta),
      disk_applied_ts, recovered_ts, disk_gen, graph_bytes, delta_bytes,
      std::move(new_sub), min_vis_ts);
  if (installed) {
    RSQL_LOG(OPS, INFO, "vector_index_reloaded",
             KV("index_id", idx->index_id()), KV("artifact_id", artifact_id),
             KV("from_disk", loaded_from_disk), KV("graph_bytes", graph_bytes),
             KV("delta_bytes", delta_bytes), KV("applied_ts", disk_applied_ts),
             KV("visible_ts", recovered_ts),
             KV("reload_count", idx->reload_count()));
    WakeSync();
  }
  return Status::Ok();
}

}  // namespace rocksql
