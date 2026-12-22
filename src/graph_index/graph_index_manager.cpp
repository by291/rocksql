// =============================================================================
// graph_index/graph_index_manager.cpp — Per-Database Native Graph Index Manager
// =============================================================================

#include "graph_index/graph_index_manager.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "catalog/index_am.hpp"
#include "common/obs/logging.hpp"
#include "graph_index/graph_format.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

[[nodiscard]] GraphIndexManifest MakeManifest(
    uint64_t artifact_id, uint64_t active_gen, uint64_t durable_applied_ts,
    uint64_t min_vis_ts, const GraphSegment& seg) noexcept {
  GraphIndexManifest man;
  man.artifact_id = artifact_id;
  man.active_gen = active_gen;
  man.applied_ts = durable_applied_ts;
  man.durable_applied_ts = durable_applied_ts;
  man.min_visible_snapshot_ts = min_vis_ts;
  man.node_count = seg.num_nodes();
  man.live_edge_count = seg.live_edge_count();
  man.deleted_edge_count = seg.deleted_edge_count();
  man.schema = seg.schema();
  return man;
}

[[nodiscard]] bool ManifestMatches(const GraphIndexManifest& man,
                                   uint64_t artifact_id,
                                   const GraphSchemaConfig& schema) noexcept {
  return man.artifact_id == artifact_id && man.active_gen > 0u &&
         man.schema == schema;
}

[[nodiscard]] Status SaveGraphSegmentAndManifest(
    const std::filesystem::path& dir, uint64_t artifact_id, uint64_t gen,
    uint64_t durable_ts, uint64_t min_vis_ts, const GraphSegment& seg) {
  const auto spath = graph_format::SegmentFilePath(dir, gen);
  if (Status st =
          graph_format::SaveSegmentToFile(spath, seg, artifact_id, durable_ts);
      !st.ok()) {
    return st;
  }

  const GraphIndexManifest man =
      MakeManifest(artifact_id, gen, durable_ts, min_vis_ts, seg);
  if (Status st = graph_format::SaveManifest(dir, man); !st.ok()) {
    std::error_code rm_ec;
    std::filesystem::remove(spath, rm_ec);
    return st;
  }
  return Status::Ok();
}

void RemoveSegmentFileQuietly(const std::filesystem::path& dir,
                              uint64_t gen) noexcept {
  if (gen > 0u) {
    std::error_code rm_ec;
    std::filesystem::remove(graph_format::SegmentFilePath(dir, gen), rm_ec);
  }
}

}  // namespace

// =============================================================================
// Construction & Destruction
// =============================================================================

GraphIndexManager::GraphIndexManager(StorageAccess* storage,
                                     TxnManager* txn_mgr, Catalog* catalog,
                                     RootMemoryPool* memory_pool,
                                     CooperativeScheduler* scheduler,
                                     GraphIndexManagerConfig config)
    : Base(storage, txn_mgr, catalog, memory_pool, scheduler),
      config_(config) {}

GraphIndexManager::~GraphIndexManager() noexcept {
  // Drain background tasks before `config_` tears down.
  Stop();
}

// =============================================================================
// CRTP Entry Validation & Simple Domain Hooks
// =============================================================================

bool GraphIndexManager::MatchesIndexEntry(
    const IndexCatalogEntry& entry) const noexcept {
  return entry.IsGraph();
}

bool GraphIndexManager::IsValidIndexEntry(
    const TableCatalogEntry& table,
    const IndexCatalogEntry& entry) const noexcept {
  const GraphIndexSpec* spec = entry.SpecAs<GraphIndexSpec>();
  if (spec == nullptr) {
    return false;
  }
  return GraphEdgeRowDecoder::Create(table, entry, *spec).ok();
}

Status GraphIndexManager::DoApplyEvent(const std::shared_ptr<GraphIndex>& idx,
                                       const ChangeEvent& ev) {
  return idx->ApplySingleEvent(ev, storage_);
}

void GraphIndexManager::DoRefreshTableSchema(
    const std::shared_ptr<GraphIndex>& idx,
    std::shared_ptr<const TableCatalogEntry> latest_table) {
  if (idx == nullptr || latest_table == nullptr) {
    return;
  }

  for (const IndexCatalogEntry& e : latest_table->indexes) {
    if (e.index_id == idx->index_id() && e.IsGraph() &&
        e.sidecar_artifact_id == idx->artifact_id()) {
      const GraphIndexSpec* sp = e.SpecAs<GraphIndexSpec>();
      if (sp == nullptr) {
        return;
      }
      auto dec_res = GraphEdgeRowDecoder::Create(*latest_table, e, *sp);
      if (!dec_res.ok()) {
        return;
      }
      idx->RefreshTable(std::move(latest_table), std::move(dec_res).value());
      return;
    }
  }
}

bool GraphIndexManager::DoShouldCompactEligible(
    const std::shared_ptr<GraphIndex>& idx, uint64_t /*safe_gc_ts*/) const {
  return idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_delete_ratio_threshold);
}

void GraphIndexManager::DoMaybeScheduleCompaction(
    const std::shared_ptr<GraphIndex>& idx) {
  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_delete_ratio_threshold)) {
    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactEligible(safe_gc_ts, /*schedule_async=*/true);
  }
}

Status GraphIndexManager::DoCompactOne(const std::shared_ptr<GraphIndex>& idx,
                                       uint64_t safe_gc_ts, bool force) {
  // `GraphIndex::CompactAndCheckpoint` acquires `artifact_io_gate_` strictly
  // in Phase 3 around segment/manifest disk writes (not during CPU compaction).
  return idx->CompactAndCheckpoint(safe_gc_ts, force);
}

std::vector<GraphIndexTelemetryRow> GraphIndexManager::GetTelemetryRows()
    const {
  return CollectTelemetryRows<GraphIndexTelemetryRow>(
      [](const GraphIndex& idx, uint64_t cur_ts) {
        return idx.GetTelemetryRow(cur_ts);
      });
}

// =============================================================================
// Snapshot Building, Ephemeral Fallback & Delta Tail Replay
// =============================================================================

Result<GraphSegment> GraphIndexManager::BuildSegmentFromSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint64_t snapshot_ts, const std::function<Status()>& cancel_check,
    OperatorMemoryPool* ephemeral_pool) const {
  if (storage_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphIndexManager::BuildSegmentFromSnapshot null StorageAccess");
  }

  const GraphIndexSpec* spec = index_entry.SpecAs<GraphIndexSpec>();
  if (spec == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphIndexManager::BuildSegmentFromSnapshot missing GraphIndexSpec");
  }

  auto dec_res = GraphEdgeRowDecoder::Create(table, index_entry, *spec);
  if (!dec_res.ok()) {
    return dec_res.status();
  }
  const GraphEdgeRowDecoder decoder = std::move(dec_res).value();

  // Route scans through `effective_storage_id_for_read_ts(snapshot_ts)` so
  // historical MVCC fallback works seamlessly even across O(1) `TRUNCATE`
  // storage generations.
  const uint32_t sid = table.effective_storage_id_for_read_ts(snapshot_ts);
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  GraphSegmentBuilder builder(decoder.schema());
  TrackedReservation build_res(ephemeral_pool);

  auto iter = storage_->NewStorageIterator(prefix, snapshot_ts, prefix,
                                           prefix_end, kOlapScanReadOptions);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphIndexManager: null StorageIterator");
  }

  SnapshotToastResolver toast_resolver(storage_, snapshot_ts,
                                       kOlapScanReadOptions);
  uint64_t scanned = 0;
  uint64_t pending_est_bytes = 0;
  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if ((++scanned & 0xFFu) == 0u) {
      if (cancel_check) {
        if (Status st = cancel_check(); !st.ok()) {
          return st;
        }
      }
      if (ephemeral_pool != nullptr && pending_est_bytes > 0u) {
        if (Status st = build_res.TryAdd(pending_est_bytes); !st.ok()) {
          return st;
        }
        pending_est_bytes = 0u;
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

    auto edge_res = decoder.DecodeRow(table, iter->Value(), &toast_resolver);
    if (!edge_res.ok()) {
      return edge_res.status();
    }
    if (!edge_res.value().has_value()) {
      continue;
    }

    DecodedGraphEdge& edge = *edge_res.value();
    const std::string_view logical_pk = logical_key.substr(6u);
    if (ephemeral_pool != nullptr) {
      pending_est_bytes += 96u + logical_pk.size() +
                           (edge.label.has_value() ? edge.label->size() : 0u);
    }

    GraphEdgeInput in_edge;
    in_edge.logical_pk = std::string(logical_pk);
    in_edge.src = std::move(edge.src);
    in_edge.dst = std::move(edge.dst);
    in_edge.weight = edge.weight;
    in_edge.label = std::move(edge.label);
    in_edge.create_ts = iter->Timestamp();
    in_edge.delete_ts = std::numeric_limits<uint64_t>::max();
    if (Status st = builder.AddEdge(std::move(in_edge)); !st.ok()) {
      return st;
    }
  }

  if (Status st = iter->status(); !st.ok()) {
    return st;
  }
  if (ephemeral_pool != nullptr && pending_est_bytes > 0u) {
    if (Status st = build_res.TryAdd(pending_est_bytes); !st.ok()) {
      return st;
    }
  }

  // Every caller guarantees either `min_visible_snapshot_ts >= snapshot_ts` or
  // read-only usage strictly at `read_ts == snapshot_ts`, so eliding
  // `edge_create_ts_` at `snapshot_ts` is MVCC-exact and saves 8 B/edge.
  return builder.Build(
      GraphSegmentBuildOptions{.freeze_create_ts_at = snapshot_ts});
}

Result<std::shared_ptr<const GraphSegment>>
GraphIndexManager::BuildEphemeralSegmentAtSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint64_t read_ts, OperatorMemoryPool* memory_pool,
    const std::function<Status()>& cancel_check) const {
  auto built = BuildSegmentFromSnapshot(table, index_entry, read_ts,
                                        cancel_check, memory_pool);
  if (!built.ok()) {
    return built.status();
  }

  struct EphemeralSegmentHolder {
    GraphSegment segment;
    TrackedReservation reservation;

    EphemeralSegmentHolder(GraphSegment seg, TrackedReservation res) noexcept
        : segment(std::move(seg)), reservation(std::move(res)) {}
  };

  TrackedReservation final_res(memory_pool);
  const uint64_t seg_bytes = built.value().EstimatedMemoryBytes();
  if (memory_pool != nullptr && seg_bytes > 0u) {
    if (Status st = final_res.TryAdd(seg_bytes); !st.ok()) {
      return st;
    }
  }

  auto holder = std::make_shared<EphemeralSegmentHolder>(
      std::move(built).value(), std::move(final_res));
  return std::shared_ptr<const GraphSegment>(holder, &holder->segment);
}

Status GraphIndexManager::ReplayDeltaTailIntoDeltaStore(
    const TableCatalogEntry& table, const GraphEdgeRowDecoder& decoder,
    uint64_t min_ts, uint64_t max_ts, GraphDeltaStore* out_delta) const {
  if (min_ts > max_ts || storage_ == nullptr || out_delta == nullptr) {
    return Status::Ok();
  }

  const uint32_t sid = table.effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6u) {
          return Status::Ok();
        }
        const std::string_view pk = logical_key.substr(6u);
        if (is_delete) {
          return out_delta->ApplyDelete(pk, commit_ts);
        }

        SnapshotToastResolver toast_resolver(
            storage_, std::max(commit_ts, storage_->FullHistoryTsLow()),
            kOlapScanReadOptions);
        auto edge_res = decoder.DecodeRow(table, value, &toast_resolver);
        if (!edge_res.ok()) {
          return edge_res.status();
        }
        if (!edge_res.value().has_value()) {
          return out_delta->ApplyDelete(pk, commit_ts);
        }

        const DecodedGraphEdge& edge = *edge_res.value();
        std::optional<std::string_view> lbl_view;
        if (edge.label.has_value()) {
          lbl_view = std::string_view(*edge.label);
        }
        return out_delta->ApplyPut(pk, commit_ts, edge.src.AsView(),
                                   edge.dst.AsView(), edge.weight, lbl_view);
      });
}

Status GraphIndexManager::ReplayDeltaTailIntoIndex(
    const std::shared_ptr<GraphIndex>& idx,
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

// =============================================================================
// Prebuild, Open / Recovery, Fresh Build & Prebuilt Activation
// =============================================================================

Status GraphIndexManager::DoPrebuildSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const std::filesystem::path dir = ArtifactDirPath(artifact_id);

  auto cleanup_dir = [&]() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  };

  auto built =
      BuildSegmentFromSnapshot(*table, index_entry, snapshot_ts, cancel_check);
  if (!built.ok()) {
    cleanup_dir();
    return built.status();
  }

  // Enforce `RootMemoryPool::GRAPH_INDEX` sub-cap BEFORE persisting/committing
  // so `CREATE INDEX ... USING graph` fails cleanly with `53200 OUT_OF_MEMORY`
  // when the new graph cannot fit even after LRU-evicting cold indexes.
  const uint64_t seg_bytes = built.value().EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(seg_bytes, index_entry.index_id)) {
    cleanup_dir();
    return Status::Error(SqlState::OUT_OF_MEMORY,
                         "graph index exceeds graph_index_memory_budget_bytes");
  }
  ScopedSidecarReservation guard(memory_pool_, seg_bytes);

  if (Status st =
          SaveGraphSegmentAndManifest(dir, artifact_id, /*gen=*/1u, snapshot_ts,
                                      snapshot_ts, built.value());
      !st.ok()) {
    cleanup_dir();
    return st;
  }

  return Status::Ok();
}

Result<std::shared_ptr<GraphIndex>> GraphIndexManager::DoOpenOrRecoverIndex(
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

Result<std::shared_ptr<GraphIndex>> GraphIndexManager::RecoverSingleIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription sub, uint64_t recovered_ts) {
  const GraphIndexSpec* spec = index_entry.SpecAs<GraphIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphIndexManager::RecoverSingleIndex invalid entry");
  }
  auto dec_res = GraphEdgeRowDecoder::Create(*table, index_entry, *spec);
  if (!dec_res.ok()) {
    sub.Close();
    return dec_res.status();
  }
  const GraphEdgeRowDecoder decoder = std::move(dec_res).value();

  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const uint64_t history_low = storage_->FullHistoryTsLow();

  bool loaded_from_disk = false;
  std::shared_ptr<const GraphSegment> seg_ptr;
  uint64_t durable_ts = 0;
  uint64_t active_gen = 1;
  uint64_t min_vis_snap_ts = index_entry.created_commit_ts;

  auto man_res = graph_format::LoadManifest(dir);
  if (man_res.ok()) {
    const GraphIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatches(man, artifact_id, decoder.schema());
    // Reject checkpoints ahead of the recovered RocksDB timeline
    // (`sync_wal=false`), and require full MVCC history for any delta tail
    // `(durable_applied_ts, recovered_ts]`.
    const bool history_ok = (man.durable_applied_ts <= recovered_ts) &&
                            ((man.durable_applied_ts == recovered_ts) ||
                             (man.durable_applied_ts + 1u >= history_low));

    if (meta_ok && history_ok) {
      auto snap_res = graph_format::LoadSegmentFromFile(
          graph_format::SegmentFilePath(dir, man.active_gen));
      if (snap_res.ok() && snap_res.value().artifact_id == man.artifact_id &&
          snap_res.value().applied_ts == man.durable_applied_ts &&
          snap_res.value().segment.schema() == decoder.schema()) {
        seg_ptr = std::make_shared<const GraphSegment>(
            std::move(snap_res.value().segment));
        durable_ts = man.durable_applied_ts;
        active_gen = man.active_gen;
        min_vis_snap_ts =
            std::max(min_vis_snap_ts, man.min_visible_snapshot_ts);
        loaded_from_disk = true;
      } else {
        RSQL_LOG(OPS, WARN, "graph_index_recover_corrupt_snapshot_rebuild",
                 KV("index_id", index_entry.index_id),
                 KV("artifact_id", artifact_id),
                 KV("err", snap_res.ok() ? "manifest/segment metadata mismatch"
                                         : snap_res.status().message()));
      }
    }
  }

  auto rebuild_from_snapshot = [&](uint64_t prev_gen) -> Status {
    auto built =
        BuildSegmentFromSnapshot(*table, index_entry, recovered_ts, nullptr);
    if (!built.ok()) {
      return built.status();
    }
    const uint64_t next_gen = (prev_gen > 0u) ? (prev_gen + 1u) : 1u;
    min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
    if (Status st = SaveGraphSegmentAndManifest(dir, artifact_id, next_gen,
                                                recovered_ts, min_vis_snap_ts,
                                                built.value());
        !st.ok()) {
      return st;
    }
    if (prev_gen > 0u && prev_gen != next_gen) {
      RemoveSegmentFileQuietly(dir, prev_gen);
    }
    seg_ptr = std::make_shared<const GraphSegment>(std::move(built).value());
    durable_ts = recovered_ts;
    active_gen = next_gen;
    return Status::Ok();
  };

  if (!loaded_from_disk) {
    const uint64_t prev_gen = man_res.ok() ? man_res.value().active_gen : 0u;
    if (Status st = rebuild_from_snapshot(prev_gen); !st.ok()) {
      sub.Close();
      return st;
    }
  }

  // Zero-WAL raw delta tail replay for `(durable_ts, recovered_ts]`.
  GraphDeltaStore recovered_delta(decoder.schema(), seg_ptr.get());
  if (loaded_from_disk && durable_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoDeltaStore(*table, decoder, durable_ts + 1u,
                                              recovered_ts, &recovered_delta);
    if (!st.ok()) {
      if (ToastCodec::IsMissingBlobError(st)) {
        RSQL_LOG(OPS, WARN, "graph_index_recovery_tail_blob_gc_rebuild",
                 KV("index_id", index_entry.index_id),
                 KV("artifact_id", artifact_id), KV("err", st.message()));
        if (Status rb_st = rebuild_from_snapshot(active_gen); !rb_st.ok()) {
          sub.Close();
          return rb_st;
        }
        recovered_delta = GraphDeltaStore(decoder.schema(), seg_ptr.get());
      } else {
        sub.Close();
        return st;
      }
    } else {
      if (!recovered_delta.Empty()) {
        (void)recovered_delta.BuildSnapshot();
        (void)recovered_delta.BuildTombstoneSnapshot();
      }
      // `ForEachRawDataDeltaInRange` collapses multiple versions per key in
      // `(durable_ts, recovered_ts]` to the newest version, so enforce
      // `min_visible_snapshot_ts >= recovered_ts`.
      min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
    }
  }

  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t delta_bytes = recovered_delta.EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(seg_bytes + delta_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }

  const uint64_t init_nodes = seg_ptr->num_nodes();
  const uint64_t init_live = seg_ptr->live_edge_count();
  const uint64_t init_del = seg_ptr->deleted_edge_count();

  return std::make_shared<GraphIndex>(
      std::move(table), index_entry, *spec, decoder, dir, memory_pool_,
      reserved ? std::move(seg_ptr) : nullptr, durable_ts,
      std::max(durable_ts, recovered_ts), active_gen, reserved ? seg_bytes : 0u,
      reserved ? delta_bytes : 0u, std::move(sub), min_vis_snap_ts,
      reserved ? std::optional<GraphDeltaStore>(std::move(recovered_delta))
               : std::nullopt,
      /*start_evicted=*/!reserved, artifact_io_gate_, init_nodes, init_live,
      init_del);
}

Result<std::shared_ptr<GraphIndex>> GraphIndexManager::ActivatePrebuiltInternal(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  const GraphIndexSpec* spec = index_entry.SpecAs<GraphIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid graph index");
  }

  auto dec_res = GraphEdgeRowDecoder::Create(*table, index_entry, *spec);
  if (!dec_res.ok()) {
    pre_backfill_sub.Close();
    return dec_res.status();
  }

  auto loaded =
      graph_format::LoadSegmentFromFile(graph_format::SegmentFilePath(dir, 1));
  if (!loaded.ok()) {
    pre_backfill_sub.Close();
    return loaded.status();
  }

  auto seg_ptr =
      std::make_shared<const GraphSegment>(std::move(loaded.value().segment));
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t init_nodes = seg_ptr->num_nodes();
  const uint64_t init_live = seg_ptr->live_edge_count();
  const uint64_t init_del = seg_ptr->deleted_edge_count();

  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);
  if (!reserved) {
    pre_backfill_sub.Close();
    return std::make_shared<GraphIndex>(
        std::move(table), index_entry, *spec, std::move(dec_res).value(), dir,
        memory_pool_, nullptr, backfill_read_ts, backfill_read_ts,
        /*initial_gen=*/1u, /*initial_segment_bytes=*/0u,
        /*initial_delta_bytes=*/0u, ChangeStream::Subscription{},
        backfill_read_ts, std::nullopt, /*start_evicted=*/true,
        artifact_io_gate_, init_nodes, init_live, init_del);
  }

  auto gidx = std::make_shared<GraphIndex>(
      table, index_entry, *spec, std::move(dec_res).value(), dir, memory_pool_,
      seg_ptr, backfill_read_ts, backfill_read_ts, /*initial_gen=*/1u,
      seg_bytes, /*initial_delta_bytes=*/0u, std::move(pre_backfill_sub),
      backfill_read_ts, std::nullopt, /*start_evicted=*/false,
      artifact_io_gate_, init_nodes, init_live, init_del);

  // Drain concurrent OLTP DML committed in `(backfill_read_ts, commit_ts]`
  // from `pre_backfill_sub`, falling back to Dekker-fenced RocksDB tail replay
  // on ring overflow or batch decode failure.
  bool need_tail_replay = false;
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  if (cs != nullptr && gidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(gidx->sync_mutex());
    (void)DrainStreamBatchesLocked(cs, gidx, backfill_read_ts,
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
      DoRefreshTableSchema(gidx, replay_tbl);
    } else {
      replay_tbl = table;
    }

    std::unique_lock<std::mutex> slk(gidx->sync_mutex());
    if (cs != nullptr) {
      gidx->subscription().Close();
      gidx->subscription() = std::move(fresh_sub);
    }
    if (tail_end > backfill_read_ts) {
      if (storage_ == nullptr ||
          backfill_read_ts + 1u < storage_->FullHistoryTsLow()) {
        slk.unlock();
        gidx->MarkDroppingAndClose();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "graph activation tail history pruned; caller must fall back to "
            "post-commit rebuild");
      }
      if (Status st = ReplayDeltaTailIntoIndex(gidx, replay_tbl,
                                               backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        slk.unlock();
        gidx->MarkDroppingAndClose();
        return st;
      }
    }
    if (gidx->state() == SidecarResidencyState::EVICTED) {
      gidx->subscription().Close();
    } else if (tail_end > backfill_read_ts) {
      // `ReplayDeltaTailIntoIndex` collapses multiple versions per key in
      // `(backfill_read_ts, tail_end]`, so older snapshots must fall back.
      gidx->AdvanceMinVisibleSnapshotTs(tail_end);
      gidx->AdvanceVisibleTs(tail_end);
    }
  } else if (gidx->state() == SidecarResidencyState::READY &&
             commit_ts > gidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             gidx->visible_ts()))) {
    gidx->AdvanceVisibleTs(commit_ts);
  }

  return gidx;
}

Result<std::shared_ptr<GraphIndex>> GraphIndexManager::DoBuildFreshIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
    ChangeStream::Subscription sub, uint64_t snap_ts) {
  const GraphIndexSpec* spec = index_entry.SpecAs<GraphIndexSpec>();
  if (table == nullptr || spec == nullptr) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphIndexManager::DoBuildFreshIndex invalid entry");
  }
  auto dec_res = GraphEdgeRowDecoder::Create(*table, index_entry, *spec);
  if (!dec_res.ok()) {
    sub.Close();
    return dec_res.status();
  }

  auto built = BuildSegmentFromSnapshot(*table, index_entry, snap_ts, nullptr);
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
      return std::shared_ptr<GraphIndex>{};
    }
    if (Status st = SaveGraphSegmentAndManifest(
            dir, artifact_id, /*gen=*/1u, snap_ts, snap_ts, built.value());
        !st.ok()) {
      sub.Close();
      return st;
    }
  }

  auto seg_ptr = std::make_shared<const GraphSegment>(std::move(built).value());
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t init_nodes = seg_ptr->num_nodes();
  const uint64_t init_live = seg_ptr->live_edge_count();
  const uint64_t init_del = seg_ptr->deleted_edge_count();
  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }

  return std::make_shared<GraphIndex>(
      std::move(table), index_entry, *spec, std::move(dec_res).value(), dir,
      memory_pool_, reserved ? std::move(seg_ptr) : nullptr, snap_ts, snap_ts,
      /*initial_gen=*/1u, reserved ? seg_bytes : 0u,
      /*initial_delta_bytes=*/0u, std::move(sub), snap_ts, std::nullopt,
      /*start_evicted=*/!reserved, artifact_io_gate_, init_nodes, init_live,
      init_del);
}

// =============================================================================
// Resync Rebuild & Single-Flight Cold Reload
// =============================================================================

Status GraphIndexManager::DoResyncOne(const std::shared_ptr<GraphIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->is_dropping()) {
    return Status::Ok();
  }

  // Precondition: caller holds `idx->sync_mutex()` continuously from
  // `DrainStreamBatchesLocked` through `InstallResyncedSegment` /
  // `AbortResyncToEvicted`.
  uint64_t resync_epoch = 0;
  if (!idx->TryBeginResync(&resync_epoch)) {
    return Status::Ok();
  }
  struct ResyncGuard {
    std::shared_ptr<GraphIndex> target;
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

  auto built = BuildSegmentFromSnapshot(*table, *entry, snap_ts, nullptr);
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

    if (Status st = SaveGraphSegmentAndManifest(
            idx->artifact_dir(), idx->artifact_id(), new_gen, snap_ts,
            new_min_vis_ts, built.value());
        !st.ok()) {
      new_sub.Close();
      return st;
    }

    auto seg_ptr =
        std::make_shared<const GraphSegment>(std::move(built).value());
    const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
    if (!TryReserveWithLruEviction(seg_bytes, idx->index_id())) {
      new_sub.Close();
      if (old_gen != new_gen) {
        RemoveSegmentFileQuietly(idx->artifact_dir(), old_gen);
      }
      return Status::Ok();
    }

    resync_guard.committed = true;
    const bool installed = idx->InstallResyncedSegment(
        resync_epoch, std::move(seg_ptr), snap_ts, new_gen, seg_bytes,
        std::move(new_sub), new_min_vis_ts);
    if (installed && old_gen != new_gen) {
      RemoveSegmentFileQuietly(idx->artifact_dir(), old_gen);
    }
  }
  return Status::Ok();
}

Status GraphIndexManager::DoReloadOne(const std::shared_ptr<GraphIndex>& idx,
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
  const GraphIndexSpec* spec = entry->SpecAs<GraphIndexSpec>();
  auto dec_res = GraphEdgeRowDecoder::Create(*table, *entry, *spec);
  if (!dec_res.ok()) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              dec_res.status().message());
    return Status::Ok();
  }
  const GraphEdgeRowDecoder decoder = std::move(dec_res).value();
  idx->RefreshTable(table, decoder);

  const uint64_t history_low = storage_->FullHistoryTsLow();
  const uint64_t artifact_id = entry->sidecar_artifact_id;
  const auto& dir = idx->artifact_dir();

  std::shared_ptr<const GraphSegment> seg_ptr;
  uint64_t disk_durable_ts = 0;
  uint64_t disk_gen = 1;
  uint64_t min_vis_ts = idx->min_visible_snapshot_ts();
  bool loaded_from_disk = false;

  auto man_res = graph_format::LoadManifest(dir);
  if (man_res.ok()) {
    const GraphIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatches(man, artifact_id, decoder.schema());
    const bool history_ok = (man.durable_applied_ts <= recovered_ts) &&
                            ((man.durable_applied_ts == recovered_ts) ||
                             (man.durable_applied_ts + 1u >= history_low));
    if (meta_ok && history_ok) {
      auto snap_res = graph_format::LoadSegmentFromFile(
          graph_format::SegmentFilePath(dir, man.active_gen));
      if (snap_res.ok() && snap_res.value().artifact_id == man.artifact_id &&
          snap_res.value().applied_ts == man.durable_applied_ts &&
          snap_res.value().segment.schema() == decoder.schema()) {
        seg_ptr = std::make_shared<const GraphSegment>(
            std::move(snap_res.value().segment));
        disk_durable_ts = man.durable_applied_ts;
        disk_gen = man.active_gen;
        min_vis_ts = std::max(min_vis_ts, man.min_visible_snapshot_ts);
        loaded_from_disk = true;
      } else {
        RSQL_LOG(OPS, WARN, "graph_index_reload_corrupt_snapshot_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("err", snap_res.ok() ? "manifest/segment metadata mismatch"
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

    auto built =
        BuildSegmentFromSnapshot(*table, *entry, recovered_ts, [&]() -> Status {
          return reload_aborted() ? Status::Error(SqlState::QUERY_CANCELED,
                                                  "graph index reload aborted")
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
      if (Status st = SaveGraphSegmentAndManifest(dir, artifact_id, next_gen,
                                                  recovered_ts, min_vis_ts,
                                                  built.value());
          !st.ok()) {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return false;
      }
      RemoveSegmentFileQuietly(dir, prev_gen);
    }

    seg_ptr = std::make_shared<const GraphSegment>(std::move(built).value());
    disk_durable_ts = recovered_ts;
    disk_gen = next_gen;
    loaded_from_disk = false;
    return true;
  };

  if (!loaded_from_disk && !rebuild_and_persist_snapshot()) {
    return Status::Ok();
  }

  // Anti-thrash budget pre-check BEFORE tail replay or sibling eviction.
  uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->GraphIndexLimitBytes() : 0u;
  if (budget_limit > 0u && seg_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "graph_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "graph segment exceeds memory limit");
    return Status::Ok();
  }

  // Off-lock Zero-WAL tail replay `(disk_durable_ts, recovered_ts]` into a
  // local `GraphDeltaStore` BEFORE reserving/evicting siblings.
  GraphDeltaStore local_delta(decoder.schema(), seg_ptr.get());
  if (disk_durable_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoDeltaStore(
        *table, decoder, disk_durable_ts + 1u, recovered_ts, &local_delta);
    if (!st.ok()) {
      if (loaded_from_disk &&
          (storage_->FullHistoryTsLow() > disk_durable_ts + 1u ||
           ToastCodec::IsMissingBlobError(st))) {
        RSQL_LOG(OPS, WARN, "graph_index_reload_tail_pruned_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("disk_durable_ts", disk_durable_ts),
                 KV("history_low", storage_->FullHistoryTsLow()),
                 KV("err", st.message()));
        if (!rebuild_and_persist_snapshot()) {
          return Status::Ok();
        }
        seg_bytes = seg_ptr->EstimatedMemoryBytes();
        if (budget_limit > 0u && seg_bytes > budget_limit) {
          idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                    "graph segment exceeds memory limit");
          return Status::Ok();
        }
        local_delta.Clear(seg_ptr.get());
      } else {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return Status::Ok();
      }
    } else {
      if (!local_delta.Empty()) {
        (void)local_delta.BuildSnapshot();
        (void)local_delta.BuildTombstoneSnapshot();
      }
      min_vis_ts = std::max(min_vis_ts, recovered_ts);
    }
  }

  const uint64_t delta_bytes = local_delta.EstimatedMemoryBytes();
  const uint64_t total_bytes = seg_bytes + delta_bytes;
  if (budget_limit > 0u && total_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "graph_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("delta_bytes", delta_bytes), KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "graph segment + delta exceeds memory limit");
    return Status::Ok();
  }

  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "graph_index memory pool exhausted");
    return Status::Ok();
  }
  ScopedSidecarReservation bytes_guard(memory_pool_, total_bytes);

  if (reload_aborted()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }

  // Ownership of `total_bytes` and `new_sub` transfers atomically into
  // `InstallReloadedSegment` (which releases them cleanly on concurrent DROP).
  bytes_guard.Disarm();
  sub_guard.sub = nullptr;
  const bool installed = idx->InstallReloadedSegment(
      reload_epoch, std::move(seg_ptr), std::move(local_delta), disk_durable_ts,
      recovered_ts, disk_gen, seg_bytes, delta_bytes, std::move(new_sub),
      min_vis_ts);
  if (installed) {
    RSQL_LOG(OPS, INFO, "graph_index_reloaded", KV("index_id", idx->index_id()),
             KV("artifact_id", artifact_id),
             KV("loaded_from_disk", loaded_from_disk),
             KV("durable_applied_ts", disk_durable_ts),
             KV("visible_ts", recovered_ts), KV("segment_bytes", seg_bytes),
             KV("delta_bytes", delta_bytes),
             KV("reload_count", idx->reload_count()));
    WakeSync();
  }
  return Status::Ok();
}

}  // namespace rocksql
