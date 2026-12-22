// =============================================================================
// graph_index/graph_index_manager.cpp — Per-Database Native Graph Index Manager
// =============================================================================

#include "graph_index/graph_index_manager.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/index_am.hpp"
#include "common/base/atomic_file.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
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

constexpr uint64_t kReloadFailBackoffNs = 1'000'000'000ULL;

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

}  // namespace

GraphIndexManager::GraphIndexManager(StorageAccess* storage,
                                     TxnManager* txn_mgr, Catalog* catalog,
                                     RootMemoryPool* memory_pool,
                                     CooperativeScheduler* scheduler,
                                     GraphIndexManagerConfig config)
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

GraphIndexManager::~GraphIndexManager() noexcept {
  Stop();
}

std::filesystem::path GraphIndexManager::GraphRootDir() const {
  if (storage_ == nullptr) {
    return {};
  }
  return std::filesystem::path(storage_->data_dir()) / "graph_index";
}

std::filesystem::path GraphIndexManager::ArtifactDirPath(
    uint64_t artifact_id) const {
  return GraphRootDir() / fmt::format("g_{}", artifact_id);
}

void GraphIndexManager::Stop() noexcept {
  sync_driver_.StopAndDrain();

  std::vector<std::shared_ptr<GraphIndex>> all;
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
      idx->MarkDroppingAndClose();
    }
  }
}

std::shared_ptr<GraphIndex> GraphIndexManager::GetIndex(
    uint32_t index_id) const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  const auto it = indexes_.find(index_id);
  return (it != indexes_.end()) ? it->second : nullptr;
}

std::vector<std::shared_ptr<GraphIndex>> GraphIndexManager::SnapshotAllIndexes()
    const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  std::vector<std::shared_ptr<GraphIndex>> out;
  out.reserve(indexes_.size());
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr) {
      out.push_back(idx);
    }
  }
  return out;
}

bool GraphIndexManager::RegisterIndexIfLive(std::shared_ptr<GraphIndex> idx) {
  if (idx == nullptr) {
    return false;
  }

  // Verify the `(index_id, artifact_id)` still exists in live `Catalog` BEFORE
  // taking `registry_mu_` (preserving lock order). Any `DROP INDEX` /
  // `DROP TABLE` / `TRUNCATE` that commits concurrently after this check will
  // either record a tombstone under `registry_mu_` before we insert (caught
  // below) or acquire `registry_mu_` after we insert and detach `idx`.
  if (catalog_ != nullptr) {
    auto tbl_res = catalog_->GetTableById(idx->table_id());
    bool still_live = false;
    if (tbl_res.ok() && tbl_res.value() != nullptr) {
      for (const IndexCatalogEntry& e : tbl_res.value()->indexes) {
        if (e.index_id == idx->index_id() && e.IsGraph() &&
            e.sidecar_artifact_id == idx->artifact_id()) {
          still_live = true;
          break;
        }
      }
    }
    if (!still_live) {
      idx->MarkDroppingAndClose();
      return false;
    }
  }

  std::shared_ptr<GraphIndex> replaced;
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
    idx->MarkDroppingAndClose();
    return false;
  }
  if (replaced != nullptr) {
    artifact_io_gate_->MarkRetired(replaced->artifact_id());
    replaced->MarkDroppingAndClose();
  }
  return true;
}

bool GraphIndexManager::TryReserveWithLruEviction(uint64_t bytes,
                                                  uint32_t exclude_index_id) {
  if (memory_pool_ == nullptr || bytes == 0) {
    return true;
  }

  // Fast-fail before touching any sibling when `bytes` strictly exceeds the
  // configured `GRAPH_INDEX` sub-cap.
  const uint64_t limit = memory_pool_->GraphIndexLimitBytes();
  if (limit > 0 && bytes > limit) {
    return false;
  }

  if (memory_pool_->ReserveGraphIndex(bytes)) {
    return true;
  }

  // Snapshot resident indexes and capture each candidate's residency epoch
  // strictly outside `registry_mu_`, then drive deterministic LRU eviction via
  // `SelectLruEvictionVictims` + epoch-checked `TryEvictFromMemory`.
  const std::vector<std::shared_ptr<GraphIndex>> all = SnapshotAllIndexes();
  if (all.empty()) {
    return false;
  }

  struct CandidateInfo {
    std::shared_ptr<GraphIndex> index;
    uint64_t captured_epoch = 0;
  };
  ankerl::unordered_dense::map<uint64_t, CandidateInfo> info_by_id;
  info_by_id.reserve(all.size());

  std::vector<LruEvictionCandidate> candidates;
  candidates.reserve(all.size());
  uint64_t total_evictable_bytes = 0;
  for (const auto& idx : all) {
    if (idx == nullptr) {
      continue;
    }
    const uint64_t epoch = idx->residency_epoch();
    const uint64_t bytes_used = idx->tracked_bytes();
    const bool evictable = !idx->is_dropping() &&
                           idx->state() == SidecarResidencyState::READY &&
                           bytes_used > 0;
    if (evictable && idx->index_id() != exclude_index_id) {
      total_evictable_bytes += bytes_used;
    }
    candidates.push_back(LruEvictionCandidate{
        .id = idx->index_id(),
        .resident_bytes = bytes_used,
        .last_access_ns = idx->last_access_ns(),
        .evictable = evictable,
    });
    info_by_id.emplace(idx->index_id(), CandidateInfo{idx, epoch});
  }

  // Never evict healthy siblings if even evicting ALL eligible candidates
  // cannot free enough budget to satisfy `bytes`.
  if (limit > 0) {
    const uint64_t cur_used = memory_pool_->GraphIndexBytes();
    const uint64_t headroom = (limit > cur_used) ? (limit - cur_used) : 0u;
    if (headroom + total_evictable_bytes < bytes) {
      return false;
    }
  }

  // Bounded passes: if a selected victim's `sync_mutex()` is busy or its epoch
  // changed concurrently, mark it skipped and retry remaining LRU candidates.
  for (size_t pass = 0; pass < candidates.size(); ++pass) {
    const std::vector<uint64_t> victim_ids =
        SelectLruEvictionVictims(candidates, bytes, exclude_index_id);
    if (victim_ids.empty()) {
      break;
    }

    for (uint64_t vid : victim_ids) {
      // Prevent re-selecting this candidate on a subsequent pass.
      for (LruEvictionCandidate& c : candidates) {
        if (c.id == vid) {
          c.evictable = false;
          break;
        }
      }

      const auto it = info_by_id.find(vid);
      if (it == info_by_id.end() || it->second.index == nullptr) {
        continue;
      }
      const std::shared_ptr<GraphIndex>& victim = it->second.index;
      const uint64_t expected_epoch = it->second.captured_epoch;

      // Try-lock `sync_mutex()` so LRU eviction never stalls on an in-flight
      // `CompactAndCheckpoint()` and never races on `.graph`/`manifest.bin`
      // files if a query immediately reloads the evicted index.
      std::unique_lock<std::mutex> slk(victim->sync_mutex(), std::try_to_lock);
      if (!slk.owns_lock() || victim->is_dropping() ||
          victim->state() != SidecarResidencyState::READY ||
          victim->tracked_bytes() == 0) {
        continue;
      }

      if (victim->IsDirty()) {
        const uint64_t gc_low =
            (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
        (void)victim->CompactAndCheckpoint(gc_low, /*force=*/true);
      }

      if (victim->TryEvictFromMemory(expected_epoch)) {
        victim->subscription().Close();
      } else if (victim->state() == SidecarResidencyState::EVICTED) {
        // `CompactAndCheckpoint` itself may have evicted under budget cap.
        victim->subscription().Close();
      }

      if (memory_pool_->ReserveGraphIndex(bytes)) {
        return true;
      }
    }
  }

  return memory_pool_->ReserveGraphIndex(bytes);
}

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
    if ((++scanned & 0xFFu) == 0) {
      if (cancel_check) {
        if (Status st = cancel_check(); !st.ok()) {
          return st;
        }
      }
      if (ephemeral_pool != nullptr && pending_est_bytes > 0) {
        if (Status st = build_res.TryAdd(pending_est_bytes); !st.ok()) {
          return st;
        }
        pending_est_bytes = 0;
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

    auto edge_res = decoder.DecodeRow(table, iter->Value(), &toast_resolver);
    if (!edge_res.ok()) {
      return edge_res.status();
    }
    if (!edge_res.value().has_value()) {
      continue;
    }

    DecodedGraphEdge& edge = *edge_res.value();
    const std::string_view logical_pk = logical_key.substr(6);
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
  if (ephemeral_pool != nullptr && pending_est_bytes > 0) {
    if (Status st = build_res.TryAdd(pending_est_bytes); !st.ok()) {
      return st;
    }
  }

  // Every caller of `BuildSegmentFromSnapshot` guarantees either
  // `min_visible_snapshot_ts >= snapshot_ts` or read-only usage strictly at
  // `read_ts == snapshot_ts`, so eliding `edge_create_ts_` at `snapshot_ts` is
  // MVCC-exact and immediately saves 8 B/edge in RAM and on disk.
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
  if (memory_pool != nullptr && seg_bytes > 0) {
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
        if (logical_key.size() < 6) {
          return Status::Ok();
        }
        const std::string_view pk = logical_key.substr(6);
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

Status GraphIndexManager::RecoverOnOpen() {
  if (storage_ == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  const auto root_dir = GraphRootDir();
  std::error_code ec;
  std::filesystem::create_directories(root_dir, ec);

  struct PendingRecover {
    std::shared_ptr<const TableCatalogEntry> table;
    IndexCatalogEntry index_entry;
    GraphIndexSpec spec;
    GraphEdgeRowDecoder decoder;
  };
  std::vector<PendingRecover> to_recover;
  std::unordered_set<uint64_t> owned_artifact_ids;

  for (const auto& tbl : catalog_->ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      const GraphIndexSpec* spec = idx.SpecAs<GraphIndexSpec>();
      if (spec == nullptr || idx.sidecar_artifact_id == 0) {
        continue;
      }
      auto dec_res = GraphEdgeRowDecoder::Create(*tbl, idx, *spec);
      if (!dec_res.ok()) {
        RSQL_LOG(OPS, WARN, "graph_index_recover_invalid_metadata_skipped",
                 KV("index_id", idx.index_id),
                 KV("err", dec_res.status().message()));
        continue;
      }
      owned_artifact_ids.insert(idx.sidecar_artifact_id);
      to_recover.push_back(
          PendingRecover{tbl, idx, *spec, std::move(dec_res).value()});
    }
  }

  // Retain pending `DeferredDropQueue` `GRAPH_INDEX` artifacts so startup
  // orphan cleanup never deletes directories awaiting MVCC-safe reclamation.
  if (DeferredDropQueue* drop_q = catalog_->deferred_drop_queue();
      drop_q != nullptr) {
    for (uint64_t aid :
         drop_q->CollectPendingSidecarArtifacts(SidecarKind::GRAPH_INDEX)) {
      owned_artifact_ids.insert(aid);
    }
  }

  // Sweep stray `.tmp*` entries and orphaned `g_<id>` directories atomically.
  (void)atomic_file::SweepOrphanPrefixDirs(root_dir, "g_", [&](uint64_t id) {
    return owned_artifact_ids.contains(id);
  });
  for (const PendingRecover& item : to_recover) {
    (void)atomic_file::SweepTempFiles(
        ArtifactDirPath(item.index_entry.sidecar_artifact_id));
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  const uint64_t history_low = storage_->FullHistoryTsLow();

  for (const PendingRecover& item : to_recover) {
    const uint64_t artifact_id = item.index_entry.sidecar_artifact_id;
    const auto dir = ArtifactDirPath(artifact_id);

    // Dekker fence: subscribe to `ChangeStream` strictly BEFORE sampling
    // `recovered_ts` so zero commits between tail replay and live streaming
    // can ever be missed.
    ChangeStream::Subscription sub = (cs != nullptr)
                                         ? cs->Subscribe({item.table->table_id})
                                         : ChangeStream::Subscription{};
    const uint64_t recovered_ts = (cs != nullptr)
                                      ? sub.attached_visible_ts()
                                      : txn_mgr_->CurrentTimestamp();

    bool loaded_from_disk = false;
    std::shared_ptr<const GraphSegment> seg_ptr;
    uint64_t durable_ts = 0;
    uint64_t active_gen = 1;
    uint64_t min_vis_snap_ts = item.index_entry.created_commit_ts;

    auto man_res = graph_format::LoadManifest(dir);
    if (man_res.ok()) {
      const GraphIndexManifest& man = man_res.value();
      const bool meta_ok =
          ManifestMatches(man, artifact_id, item.decoder.schema());
      // Reject any on-disk checkpoint ahead of the recovered RocksDB timeline
      // (e.g., `sync_wal=false` crash where a graph checkpoint was fsynced
      // beyond the recovered WAL watermark), and require full MVCC history for
      // any raw delta tail `(durable_applied_ts, recovered_ts]`.
      const bool history_ok = (man.durable_applied_ts <= recovered_ts) &&
                              ((man.durable_applied_ts == recovered_ts) ||
                               (man.durable_applied_ts + 1u >= history_low));

      if (meta_ok && history_ok) {
        auto snap_res = graph_format::LoadSegmentFromFile(
            graph_format::SegmentFilePath(dir, man.active_gen));
        if (snap_res.ok() && snap_res.value().artifact_id == man.artifact_id &&
            snap_res.value().applied_ts == man.durable_applied_ts &&
            snap_res.value().segment.schema() == item.decoder.schema()) {
          seg_ptr = std::make_shared<const GraphSegment>(
              std::move(snap_res.value().segment));
          durable_ts = man.durable_applied_ts;
          active_gen = man.active_gen;
          min_vis_snap_ts =
              std::max(min_vis_snap_ts, man.min_visible_snapshot_ts);
          loaded_from_disk = true;
        } else {
          RSQL_LOG(
              OPS, WARN, "graph_index_recover_corrupt_snapshot_rebuild",
              KV("index_id", item.index_entry.index_id),
              KV("artifact_id", artifact_id),
              KV("err", snap_res.ok() ? "manifest/segment metadata mismatch"
                                      : snap_res.status().message()));
        }
      }
    }

    if (!loaded_from_disk) {
      auto built = BuildSegmentFromSnapshot(*item.table, item.index_entry,
                                            recovered_ts, nullptr);
      if (!built.ok()) {
        return built.status();
      }
      const uint64_t next_gen = (man_res.ok() && man_res.value().active_gen > 0)
                                    ? (man_res.value().active_gen + 1u)
                                    : 1u;
      const auto spath = graph_format::SegmentFilePath(dir, next_gen);
      if (Status st = graph_format::SaveSegmentToFile(
              spath, built.value(), artifact_id, recovered_ts);
          !st.ok()) {
        return st;
      }
      min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
      const GraphIndexManifest man = MakeManifest(
          artifact_id, next_gen, recovered_ts, min_vis_snap_ts, built.value());
      if (Status st = graph_format::SaveManifest(dir, man); !st.ok()) {
        std::error_code rm_ec;
        std::filesystem::remove(spath, rm_ec);
        return st;
      }
      if (man_res.ok() && man_res.value().active_gen > 0 &&
          man_res.value().active_gen != next_gen) {
        std::error_code rm_ec;
        std::filesystem::remove(
            graph_format::SegmentFilePath(dir, man_res.value().active_gen),
            rm_ec);
      }
      seg_ptr = std::make_shared<const GraphSegment>(std::move(built).value());
      durable_ts = recovered_ts;
      active_gen = next_gen;
    }

    // Zero-WAL raw delta tail replay for `(durable_ts, recovered_ts]`.
    GraphDeltaStore recovered_delta(item.decoder.schema(), seg_ptr.get());
    if (loaded_from_disk && durable_ts < recovered_ts) {
      Status st = ReplayDeltaTailIntoDeltaStore(
          *item.table, item.decoder, durable_ts + 1u, recovered_ts,
          &recovered_delta);
      if (!st.ok()) {
        if (ToastCodec::IsMissingBlobError(st)) {
          RSQL_LOG(OPS, WARN, "graph_index_recovery_tail_blob_gc_rebuild",
                   KV("index_id", item.index_entry.index_id),
                   KV("artifact_id", artifact_id), KV("err", st.message()));
          auto built = BuildSegmentFromSnapshot(*item.table, item.index_entry,
                                                recovered_ts, nullptr);
          if (!built.ok()) {
            return built.status();
          }
          const uint64_t next_gen = active_gen + 1u;
          const auto spath = graph_format::SegmentFilePath(dir, next_gen);
          if (Status sv = graph_format::SaveSegmentToFile(
                  spath, built.value(), artifact_id, recovered_ts);
              !sv.ok()) {
            return sv;
          }
          min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
          const GraphIndexManifest man = MakeManifest(
              artifact_id, next_gen, recovered_ts, min_vis_snap_ts,
              built.value());
          if (Status sm = graph_format::SaveManifest(dir, man); !sm.ok()) {
            std::error_code rm_ec;
            std::filesystem::remove(spath, rm_ec);
            return sm;
          }
          std::error_code rm_ec;
          std::filesystem::remove(
              graph_format::SegmentFilePath(dir, active_gen), rm_ec);
          seg_ptr =
              std::make_shared<const GraphSegment>(std::move(built).value());
          durable_ts = recovered_ts;
          active_gen = next_gen;
          recovered_delta = GraphDeltaStore(item.decoder.schema(), seg_ptr.get());
        } else {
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
    const uint64_t total_bytes = seg_bytes + delta_bytes;
    const bool reserved =
        TryReserveWithLruEviction(total_bytes, item.index_entry.index_id);
    if (!reserved) {
      sub.Close();
    }

    const uint64_t init_nodes = seg_ptr->num_nodes();
    const uint64_t init_live = seg_ptr->live_edge_count();
    const uint64_t init_del = seg_ptr->deleted_edge_count();

    auto gidx = std::make_shared<GraphIndex>(
        item.table, item.index_entry, item.spec, item.decoder, dir,
        memory_pool_, reserved ? seg_ptr : nullptr, durable_ts,
        std::max(durable_ts, recovered_ts), active_gen,
        reserved ? seg_bytes : 0u, reserved ? delta_bytes : 0u, std::move(sub),
        min_vis_snap_ts,
        reserved ? std::optional<GraphDeltaStore>(std::move(recovered_delta))
                 : std::nullopt,
        /*start_evicted=*/!reserved, artifact_io_gate_, init_nodes, init_live,
        init_del);

    (void)RegisterIndexIfLive(std::move(gidx));
  }

  return Status::Ok();
}

Status GraphIndexManager::PrebuildIndexSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  if (table == nullptr || !index_entry.IsGraph() ||
      index_entry.sidecar_artifact_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PrebuildIndexSnapshotToDir: invalid graph index metadata");
  }

  const uint64_t artifact_id = index_entry.sidecar_artifact_id;
  const auto dir = ArtifactDirPath(artifact_id);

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

  struct ReleaseGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~ReleaseGuard() noexcept {
      if (pool != nullptr && bytes > 0) {
        pool->ReleaseGraphIndex(bytes);
      }
    }
  } guard{memory_pool_, seg_bytes};

  if (Status st = graph_format::SaveSegmentToFile(
          graph_format::SegmentFilePath(dir, 1), built.value(), artifact_id,
          snapshot_ts);
      !st.ok()) {
    cleanup_dir();
    return st;
  }

  const GraphIndexManifest man = MakeManifest(
      artifact_id, /*active_gen=*/1u, snapshot_ts, snapshot_ts, built.value());
  if (Status st = graph_format::SaveManifest(dir, man); !st.ok()) {
    cleanup_dir();
    return st;
  }

  return Status::Ok();
}

Status GraphIndexManager::ActivatePrebuiltIndex(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  const GraphIndexSpec* spec = index_entry.SpecAs<GraphIndexSpec>();
  if (table == nullptr || spec == nullptr ||
      index_entry.sidecar_artifact_id == 0) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid graph index");
  }

  auto dec_res = GraphEdgeRowDecoder::Create(*table, index_entry, *spec);
  if (!dec_res.ok()) {
    pre_backfill_sub.Close();
    return dec_res.status();
  }

  const auto dir = ArtifactDirPath(index_entry.sidecar_artifact_id);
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
    auto gidx = std::make_shared<GraphIndex>(
        table, index_entry, *spec, std::move(dec_res).value(), dir,
        memory_pool_, nullptr, backfill_read_ts, backfill_read_ts,
        /*initial_gen=*/1u, /*initial_segment_bytes=*/0u,
        /*initial_delta_bytes=*/0u, ChangeStream::Subscription{},
        backfill_read_ts, std::nullopt, /*start_evicted=*/true,
        artifact_io_gate_, init_nodes, init_live, init_del);
    (void)RegisterIndexIfLive(std::move(gidx));
    return Status::Ok();
  }

  auto gidx = std::make_shared<GraphIndex>(
      table, index_entry, *spec, std::move(dec_res).value(), dir, memory_pool_,
      seg_ptr, backfill_read_ts, backfill_read_ts, /*initial_gen=*/1u,
      seg_bytes, /*initial_delta_bytes=*/0u, std::move(pre_backfill_sub),
      backfill_read_ts, std::nullopt, /*start_evicted=*/false,
      artifact_io_gate_, init_nodes, init_live, init_del);

  // Drain any concurrent OLTP DML committed in `(backfill_read_ts, commit_ts]`
  // from `pre_backfill_sub`, falling back to Dekker-fenced RocksDB tail replay
  // on ring overflow or batch decode failure.
  bool need_tail_replay = false;
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  if (cs != nullptr && gidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(gidx->sync_mutex());
    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;
    for (;;) {
      batches.clear();
      const ChangePollStatus pst = cs->Poll(
          &gidx->subscription(), /*timeout_ms=*/0, &batches, &resync_ts);
      if (pst == ChangePollStatus::TIMEOUT || pst == ChangePollStatus::CLOSED) {
        break;
      }
      if (pst == ChangePollStatus::RESYNC_REQUIRED) {
        need_tail_replay = true;
        break;
      }
      for (const ChangeBatch& batch : batches) {
        for (const ChangeEvent& ev : batch.events) {
          if (ev.table_id == table->table_id &&
              ev.commit_ts > backfill_read_ts) {
            if (Status st = ApplyEventWithCatalogRefresh(gidx, ev); !st.ok()) {
              gidx->ClearDeltaForReplay();
              need_tail_replay = true;
              break;
            }
          }
        }
        if (need_tail_replay) {
          break;
        }
        gidx->AdvanceVisibleTs(batch.max_commit_ts);
      }
      if (need_tail_replay) {
        break;
      }
    }
  } else {
    need_tail_replay = (commit_ts > backfill_read_ts);
  }

  if (need_tail_replay && commit_ts > backfill_read_ts) {
    // Re-fetch latest table schema before tail replay in case an O(1) DDL
    // committed between backfill snapshot and activation.
    std::shared_ptr<const TableCatalogEntry> replay_tbl = table;
    if (catalog_ != nullptr) {
      if (auto latest = catalog_->GetTableById(table->table_id);
          latest.ok() && latest.value() != nullptr) {
        replay_tbl = std::move(latest).value();
        for (const IndexCatalogEntry& e : replay_tbl->indexes) {
          if (e.index_id == index_entry.index_id && e.IsGraph() &&
              e.sidecar_artifact_id == index_entry.sidecar_artifact_id) {
            if (const auto* sp = e.SpecAs<GraphIndexSpec>(); sp != nullptr) {
              if (auto d = GraphEdgeRowDecoder::Create(*replay_tbl, e, *sp);
                  d.ok()) {
                gidx->RefreshTable(replay_tbl, std::move(d).value());
              }
            }
            break;
          }
        }
      }
    }
    if (cs != nullptr) {
      std::lock_guard<std::mutex> slk(gidx->sync_mutex());
      gidx->subscription().Close();
      gidx->subscription() = cs->Subscribe({table->table_id});
      const uint64_t tail_end =
          std::max(commit_ts, gidx->subscription().attached_visible_ts());
      if (Status st = ReplayDeltaTailIntoIndex(gidx, replay_tbl,
                                               backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        gidx->MarkDroppingAndClose();
        return st;
      }
      gidx->AdvanceVisibleTs(tail_end);
    } else {
      if (Status st = ReplayDeltaTailIntoIndex(
              gidx, replay_tbl, backfill_read_ts + 1u, commit_ts);
          !st.ok()) {
        gidx->MarkDroppingAndClose();
        return st;
      }
      gidx->AdvanceVisibleTs(commit_ts);
    }
  } else if (commit_ts > gidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             gidx->visible_ts()))) {
    gidx->AdvanceVisibleTs(commit_ts);
  }

  if (RegisterIndexIfLive(std::move(gidx))) {
    WakeSync();
  }
  return Status::Ok();
}

void GraphIndexManager::ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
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
    if (idx.index_id == pb.index_id && idx.IsGraph() &&
        idx.sidecar_artifact_id == pb.new_replica_id) {
      const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
      Status act_st =
          ActivatePrebuiltIndex(table, idx, std::move(pb.pre_backfill_sub),
                                pb.backfill_read_ts, commit_ts);
      if (!act_st.ok()) {
        RSQL_LOG(OPS, WARN, "graph_index_activate_prebuilt_failed",
                 KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                 KV("artifact_id", pb.new_replica_id),
                 KV("msg", act_st.message()),
                 KV("falling_back_to_post_commit_build", true));
        if (Status fb_st = OnTableCommitted(table, commit_ts); !fb_st.ok()) {
          RSQL_LOG(OPS, WARN, "graph_index_fallback_build_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", fb_st.message()));
        }
      }
      break;
    }
  }
}

Status GraphIndexManager::OnTableCommitted(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts) {
  if (table == nullptr || storage_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  // Phase 1: Detach dropped or artifact-rotated graph indexes for `table`.
  std::unordered_set<uint32_t> live_graph_ids;
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (idx.IsGraph()) {
      live_graph_ids.insert(idx.index_id);
    }
  }

  std::vector<std::shared_ptr<GraphIndex>> to_drop;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.IsGraph() && idx.sidecar_artifact_id != 0) {
        uint64_t& latest = latest_artifact_by_index_[idx.index_id];
        if (idx.sidecar_artifact_id > latest) {
          latest = idx.sidecar_artifact_id;
        }
      }
    }
    for (auto it = indexes_.begin(); it != indexes_.end();) {
      const auto& cur = it->second;
      if (cur != nullptr && cur->table_id() == table->table_id) {
        bool keep = false;
        if (live_graph_ids.contains(cur->index_id())) {
          for (const IndexCatalogEntry& idx : table->indexes) {
            if (idx.index_id == cur->index_id() && idx.IsGraph() &&
                idx.sidecar_artifact_id == cur->artifact_id()) {
              keep = true;
              break;
            }
          }
        }
        if (!keep) {
          retired_artifact_ids_.insert(cur->artifact_id());
          if (!live_graph_ids.contains(cur->index_id())) {
            dropped_index_ids_.insert(cur->index_id());
          }
          to_drop.push_back(std::move(it->second));
          it = indexes_.erase(it);
          continue;
        }
      }
      ++it;
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  for (const auto& d : to_drop) {
    artifact_io_gate_->MarkRetired(d->artifact_id());
    d->MarkDroppingAndClose();
  }

  // Phase 2: Refresh surviving indexes (e.g., O(1) `ALTER TABLE ADD/DROP/RENAME
  // COLUMN`) or initialize newly rotated artifacts (`TRUNCATE` / rewrite).
  ChangeStream* cs = txn_mgr_->change_stream();
  for (const IndexCatalogEntry& idx : table->indexes) {
    const GraphIndexSpec* spec = idx.SpecAs<GraphIndexSpec>();
    if (spec == nullptr || idx.sidecar_artifact_id == 0) {
      continue;
    }

    auto dec_res = GraphEdgeRowDecoder::Create(*table, idx, *spec);
    if (!dec_res.ok()) {
      return dec_res.status();
    }

    if (auto existing = GetIndex(idx.index_id);
        existing != nullptr &&
        existing->artifact_id() == idx.sidecar_artifact_id) {
      existing->RefreshTable(table, std::move(dec_res).value());
      const Status sync_st = SyncOneIndex(existing);
      if (sync_st.ok() && commit_ts > 0 && txn_mgr_ != nullptr &&
          existing->state() == SidecarResidencyState::READY &&
          !txn_mgr_->HasTableWritesAfter(table->table_id, commit_ts)) {
        existing->AdvanceVisibleTs(commit_ts);
      }
      continue;
    }

    ChangeStream::Subscription sub = (cs != nullptr)
                                         ? cs->Subscribe({table->table_id})
                                         : ChangeStream::Subscription{};
    const uint64_t snap_ts = (cs != nullptr) ? sub.attached_visible_ts()
                                             : txn_mgr_->CurrentTimestamp();

    auto built = BuildSegmentFromSnapshot(*table, idx, snap_ts, nullptr);
    if (!built.ok()) {
      sub.Close();
      return built.status();
    }

    const uint64_t artifact_id = idx.sidecar_artifact_id;
    const auto dir = ArtifactDirPath(artifact_id);
    {
      auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
      if (!io_guard) {
        sub.Close();
        continue;
      }
      if (Status st = graph_format::SaveSegmentToFile(
              graph_format::SegmentFilePath(dir, 1), built.value(), artifact_id,
              snap_ts);
          !st.ok()) {
        sub.Close();
        return st;
      }

      const GraphIndexManifest man = MakeManifest(
          artifact_id, /*active_gen=*/1u, snap_ts, snap_ts, built.value());
      if (Status st = graph_format::SaveManifest(dir, man); !st.ok()) {
        sub.Close();
        return st;
      }
    }

    auto seg_ptr =
        std::make_shared<const GraphSegment>(std::move(built).value());
    const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
    const uint64_t init_nodes = seg_ptr->num_nodes();
    const uint64_t init_live = seg_ptr->live_edge_count();
    const uint64_t init_del = seg_ptr->deleted_edge_count();
    const bool reserved = TryReserveWithLruEviction(seg_bytes, idx.index_id);
    if (!reserved) {
      sub.Close();
    }
    auto gidx = std::make_shared<GraphIndex>(
        table, idx, *spec, std::move(dec_res).value(), dir, memory_pool_,
        reserved ? seg_ptr : nullptr, snap_ts, snap_ts, /*initial_gen=*/1u,
        reserved ? seg_bytes : 0u, /*initial_delta_bytes=*/0u, std::move(sub),
        snap_ts, std::nullopt, /*start_evicted=*/!reserved, artifact_io_gate_,
        init_nodes, init_live, init_del);
    (void)RegisterIndexIfLive(std::move(gidx));
  }

  return Status::Ok();
}

void GraphIndexManager::OnIndexDropped(uint32_t index_id) {
  std::shared_ptr<GraphIndex> removed;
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
    removed->MarkDroppingAndClose();
  }
}

void GraphIndexManager::OnTableDropped(uint32_t table_id) {
  std::vector<std::shared_ptr<GraphIndex>> removed;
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
  for (const auto& idx : removed) {
    artifact_io_gate_->MarkRetired(idx->artifact_id());
    idx->MarkDroppingAndClose();
  }
}

void GraphIndexManager::OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                          uint64_t commit_ts) {
  if (catalog_ == nullptr || ops.empty()) {
    return;
  }

  for (const SidecarDdlOp& op : ops) {
    if (op.kind != SidecarKind::GRAPH_INDEX) {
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
                   "graph_index_post_commit_refresh_failed",
                   OnTableCommitted(tbl_res.value(), commit_ts),
                   KV("table_id", op.table_id));
      }
    }
  }
}

void GraphIndexManager::ReclaimRetiredArtifact(uint64_t artifact_id) noexcept {
  if (artifact_id == 0 || storage_ == nullptr) {
    return;
  }
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    retired_artifact_ids_.insert(artifact_id);
  }
  // Wait for any in-flight segment/manifest disk writer on `artifact_id` to
  // exit before deleting `g_<artifact_id>/` so no writer can recreate files
  // after reclamation.
  artifact_io_gate_->MarkRetiredAndWait(artifact_id);
  std::error_code ec;
  std::filesystem::remove_all(ArtifactDirPath(artifact_id), ec);
}

void GraphIndexManager::WakeSync() noexcept {
  sync_driver_.WakeSync(ActiveCount() > 0);
}

Status GraphIndexManager::ApplyEventWithCatalogRefresh(
    const std::shared_ptr<GraphIndex>& idx, const ChangeEvent& ev) {
  Status st = idx->ApplySingleEvent(ev, storage_);
  if (st.ok() || ev.op != ChangeOp::PUT || catalog_ == nullptr ||
      idx->is_dropping()) {
    return st;
  }

  // Same-transaction O(1) DDL + DML (e.g., `BEGIN; ALTER TABLE ... ADD COLUMN;
  // INSERT INTO ...; COMMIT;`) publishes the DML batch to `ChangeStream` before
  // post-commit `OnTableCommitted` refreshes `table_`. Refresh monotonically
  // from live `Catalog` when a newer `schema_version` is present and retry.
  auto latest_res = catalog_->GetTableById(idx->table_id());
  if (!latest_res.ok() || latest_res.value() == nullptr) {
    return st;
  }
  const auto& latest = latest_res.value();
  const auto cur_tbl = idx->table();
  if (cur_tbl != nullptr && latest->schema_version <= cur_tbl->schema_version) {
    return st;
  }

  for (const IndexCatalogEntry& e : latest->indexes) {
    if (e.index_id == idx->index_id() && e.IsGraph() &&
        e.sidecar_artifact_id == idx->artifact_id()) {
      const GraphIndexSpec* sp = e.SpecAs<GraphIndexSpec>();
      if (sp == nullptr) {
        return st;
      }
      auto dec_res = GraphEdgeRowDecoder::Create(*latest, e, *sp);
      if (!dec_res.ok()) {
        return st;
      }
      idx->RefreshTable(latest, std::move(dec_res).value());
      return idx->ApplySingleEvent(ev, storage_);
    }
  }
  return st;
}

Status GraphIndexManager::RebuildIndexFromCurrentSnapshot(
    const std::shared_ptr<GraphIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->is_dropping()) {
    return Status::Ok();
  }

  // Hold `sync_mutex()` across the full resync so `RebuildIndexFromCurrentSnapshot`
  // is strictly serialized against `CompactAndCheckpoint` (preventing same-gen
  // `.graph` / `manifest.bin` overwrites) and `SyncOneIndex`.
  std::lock_guard<std::mutex> slk(idx->sync_mutex());
  if (idx->is_dropping()) {
    return Status::Ok();
  }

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

  // Dekker fence: subscribe BEFORE fetching live `TableCatalogEntry` so
  // `table->schema_version` is >= any DDL committed at or before `snap_ts`.
  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription new_sub = (cs != nullptr)
                                           ? cs->Subscribe({idx->table_id()})
                                           : ChangeStream::Subscription{};
  const uint64_t snap_ts = (cs != nullptr) ? new_sub.attached_visible_ts()
                                           : txn_mgr_->CurrentTimestamp();

  auto table_res = catalog_->GetTableById(idx->table_id());
  if (!table_res.ok() || table_res.value() == nullptr) {
    new_sub.Close();
    return Status::Ok();
  }
  const std::shared_ptr<const TableCatalogEntry> table =
      std::move(table_res).value();

  const IndexCatalogEntry* entry = nullptr;
  const GraphIndexSpec* spec = nullptr;
  for (const IndexCatalogEntry& c : table->indexes) {
    if (c.index_id == idx->index_id() && c.IsGraph() &&
        c.sidecar_artifact_id == idx->artifact_id()) {
      entry = &c;
      spec = c.SpecAs<GraphIndexSpec>();
      break;
    }
  }
  if (entry == nullptr || spec == nullptr) {
    new_sub.Close();
    return Status::Ok();
  }

  if (auto dec_res = GraphEdgeRowDecoder::Create(*table, *entry, *spec);
      dec_res.ok()) {
    idx->RefreshTable(table, std::move(dec_res).value());
  }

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

    const auto new_seg_path =
        graph_format::SegmentFilePath(idx->artifact_dir(), new_gen);
    if (Status st = graph_format::SaveSegmentToFile(
            new_seg_path, built.value(), idx->artifact_id(), snap_ts);
        !st.ok()) {
      new_sub.Close();
      return st;
    }

    const GraphIndexManifest man = MakeManifest(
        idx->artifact_id(), new_gen, snap_ts, new_min_vis_ts, built.value());
    if (Status st = graph_format::SaveManifest(idx->artifact_dir(), man);
        !st.ok()) {
      std::error_code rm_ec;
      std::filesystem::remove(new_seg_path, rm_ec);
      new_sub.Close();
      return st;
    }

    auto seg_ptr =
        std::make_shared<const GraphSegment>(std::move(built).value());
    const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
    if (!TryReserveWithLruEviction(seg_bytes, idx->index_id())) {
      new_sub.Close();
      if (old_gen > 0 && old_gen != new_gen) {
        std::error_code rm_ec;
        std::filesystem::remove(
            graph_format::SegmentFilePath(idx->artifact_dir(), old_gen), rm_ec);
      }
      return Status::Ok();
    }

    resync_guard.committed = true;
    const bool installed = idx->InstallResyncedSegment(
        resync_epoch, std::move(seg_ptr), snap_ts, new_gen, seg_bytes,
        std::move(new_sub), new_min_vis_ts);
    if (installed && old_gen > 0 && old_gen != new_gen) {
      std::error_code rm_ec;
      std::filesystem::remove(
          graph_format::SegmentFilePath(idx->artifact_dir(), old_gen), rm_ec);
    }
  }
  return Status::Ok();
}

Status GraphIndexManager::SyncOneIndex(const std::shared_ptr<GraphIndex>& idx) {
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
  bool needs_resync = false;
  {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (idx->is_dropping() || idx->state() != SidecarResidencyState::READY ||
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
            if (Status ev_st = ApplyEventWithCatalogRefresh(idx, ev);
                !ev_st.ok()) {
              // `ChangeStream::Poll` already advanced `next_seq_no_` past
              // `batch` and earlier events in `batch` may have mutated
              // unpublished `delta_`. Never return early with a consumed
              // cursor or half-applied batch: trigger an atomic full snapshot
              // resync instead.
              RSQL_LOG(OPS, WARN, "graph_index_sync_batch_error_resync",
                       KV("index_id", idx->index_id()),
                       KV("artifact_id", idx->artifact_id()),
                       KV("err", ev_st.message()));
              needs_resync = true;
              break;
            }
            if (idx->state() == SidecarResidencyState::EVICTED) {
              idx->subscription().Close();
              break;
            }
            if (idx->is_dropping() ||
                idx->state() != SidecarResidencyState::READY) {
              break;
            }
          }
        }
        if (needs_resync || idx->is_dropping() ||
            idx->state() != SidecarResidencyState::READY) {
          break;
        }
        // Publish batch delta snapshots + advance `visible_ts` strictly AFTER
        // all events in `batch` have been applied.
        idx->AdvanceVisibleTs(batch.max_commit_ts);
      }
      if (needs_resync || idx->is_dropping() ||
          idx->state() != SidecarResidencyState::READY) {
        break;
      }
    }
  }

  if (needs_resync) {
    return RebuildIndexFromCurrentSnapshot(idx);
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
                           config_.compaction_delete_ratio_threshold)) {
    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactEligible(safe_gc_ts, /*schedule_async=*/true);
  }
  return Status::Ok();
}

Status GraphIndexManager::SyncAllNow() {
  const std::vector<std::shared_ptr<GraphIndex>> all = SnapshotAllIndexes();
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

Status GraphIndexManager::SyncIndexNow(uint32_t index_id) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr) {
    return Status::Ok();
  }
  return SyncOneIndex(idx);
}

void GraphIndexManager::TriggerReloadIfEvicted(
    const std::shared_ptr<GraphIndex>& idx) {
  if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping()) {
    return;
  }

  uint64_t reload_epoch = 0;
  if (!idx->TryBeginReload(&reload_epoch)) {
    return;
  }

  if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
    if (!sync_driver_.TrySubmitBackgroundTask(
            WorkloadTier::L1_INTERACTIVE,
            [this, idx, reload_epoch]() { ReloadOneIndex(idx, reload_epoch); },
            kReloadFairKey, /*bypass_queue_cap=*/true)) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/100'000'000ULL,
                                "scheduler rejected reload task");
    }
    return;
  }

  if (sync_driver_.IsStopped()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
  }
  ReloadOneIndex(idx, reload_epoch);
}

void GraphIndexManager::ReloadOneIndex(const std::shared_ptr<GraphIndex>& idx,
                                       uint64_t reload_epoch) {
  if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping() ||
      storage_ == nullptr || txn_mgr_ == nullptr || catalog_ == nullptr) {
    if (idx != nullptr) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    }
    return;
  }

  // Dekker fence: subscribe to `ChangeStream` strictly BEFORE fetching the
  // table catalog entry and sampling `recovered_ts`, so `table->schema_version`
  // is guaranteed >= any O(1) DDL committed at or before `recovered_ts`.
  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription new_sub = (cs != nullptr)
                                           ? cs->Subscribe({idx->table_id()})
                                           : ChangeStream::Subscription{};
  if (cs != nullptr && !new_sub.is_open()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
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

  auto table_res = catalog_->GetTableById(idx->table_id());
  const std::shared_ptr<const TableCatalogEntry> table =
      table_res.ok() ? std::move(table_res).value() : nullptr;
  const IndexCatalogEntry* entry = nullptr;
  const GraphIndexSpec* spec = nullptr;
  if (table != nullptr) {
    for (const IndexCatalogEntry& e : table->indexes) {
      if (e.index_id == idx->index_id() && e.IsGraph() &&
          e.sidecar_artifact_id == idx->artifact_id()) {
        entry = &e;
        spec = e.SpecAs<GraphIndexSpec>();
        break;
      }
    }
  }
  if (table == nullptr || entry == nullptr || spec == nullptr) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
  }

  auto dec_res = GraphEdgeRowDecoder::Create(*table, *entry, *spec);
  if (!dec_res.ok()) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              dec_res.status().message());
    return;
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

  auto rebuild_and_persist_snapshot = [&]() -> bool {
    if (sync_driver_.IsStopped() || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::RELOADING) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
      return false;
    }

    auto built = BuildSegmentFromSnapshot(
        *table, *entry, recovered_ts, [this, &idx]() -> Status {
          if (sync_driver_.IsStopped() || idx->is_dropping() ||
              idx->state() != SidecarResidencyState::RELOADING) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "graph index reload aborted");
          }
          return Status::Ok();
        });
    if (!built.ok()) {
      idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                built.status().message());
      return false;
    }
    if (sync_driver_.IsStopped() || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::RELOADING) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
      return false;
    }

    const uint64_t prev_gen =
        std::max(idx->active_gen(),
                 man_res.ok() ? man_res.value().active_gen : uint64_t{0});
    const uint64_t next_gen = prev_gen + 1u;
    {
      auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
      if (!io_guard || sync_driver_.IsStopped() || idx->is_dropping() ||
          idx->state() != SidecarResidencyState::RELOADING) {
        idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
        return false;
      }

      const auto spath = graph_format::SegmentFilePath(dir, next_gen);
      if (Status st = graph_format::SaveSegmentToFile(
              spath, built.value(), artifact_id, recovered_ts);
          !st.ok()) {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return false;
      }

      min_vis_ts = std::max(min_vis_ts, recovered_ts);
      const GraphIndexManifest man = MakeManifest(
          artifact_id, next_gen, recovered_ts, min_vis_ts, built.value());
      if (Status st = graph_format::SaveManifest(dir, man); !st.ok()) {
        std::error_code rm_ec;
        std::filesystem::remove(spath, rm_ec);
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return false;
      }
      if (prev_gen > 0) {
        std::error_code rm_ec;
        std::filesystem::remove(graph_format::SegmentFilePath(dir, prev_gen),
                                rm_ec);
      }
    }
    seg_ptr = std::make_shared<const GraphSegment>(std::move(built).value());
    disk_durable_ts = recovered_ts;
    disk_gen = next_gen;
    loaded_from_disk = false;
    return true;
  };

  if (!loaded_from_disk) {
    if (!rebuild_and_persist_snapshot()) {
      return;
    }
  }

  // Anti-thrash budget pre-check BEFORE tail replay or sibling eviction.
  uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->GraphIndexLimitBytes() : 0u;
  if (budget_limit > 0 && seg_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "graph_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "graph segment exceeds memory limit");
    return;
  }

  // Off-lock Zero-WAL tail replay `(disk_durable_ts, recovered_ts]` into a
  // local `GraphDeltaStore` BEFORE reserving/evicting siblings. If concurrent
  // MVCC GC advanced `FullHistoryTsLow()` past `disk_durable_ts + 1` (e.g. via
  // `kColumnarGcLagGuardTs` on a long-idle cold index), fall back cleanly to a
  // full snapshot rebuild at `recovered_ts`.
  GraphDeltaStore local_delta(decoder.schema(), seg_ptr.get());
  if (disk_durable_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoDeltaStore(
        *table, decoder, disk_durable_ts + 1u, recovered_ts, &local_delta);
    if (!st.ok()) {
      if (loaded_from_disk &&
          storage_->FullHistoryTsLow() > disk_durable_ts + 1u) {
        RSQL_LOG(OPS, WARN, "graph_index_reload_tail_pruned_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("disk_durable_ts", disk_durable_ts),
                 KV("history_low", storage_->FullHistoryTsLow()));
        if (!rebuild_and_persist_snapshot()) {
          return;
        }
        seg_bytes = seg_ptr->EstimatedMemoryBytes();
        if (budget_limit > 0 && seg_bytes > budget_limit) {
          idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                    "graph segment exceeds memory limit");
          return;
        }
        local_delta.Clear(seg_ptr.get());
      } else {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return;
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
  if (budget_limit > 0 && total_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "graph_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("delta_bytes", delta_bytes), KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "graph segment + delta exceeds memory limit");
    return;
  }

  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "graph_index memory pool exhausted");
    return;
  }

  struct BytesGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~BytesGuard() noexcept {
      if (pool != nullptr && bytes > 0) {
        pool->ReleaseGraphIndex(bytes);
      }
    }
  } bytes_guard{memory_pool_, total_bytes};

  if (sync_driver_.IsStopped() || idx->is_dropping() ||
      idx->state() != SidecarResidencyState::RELOADING) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0);
    return;
  }

  // Ownership of `total_bytes` and `new_sub` transfers atomically into
  // `InstallReloadedSegment` (which releases them cleanly on concurrent DROP).
  bytes_guard.bytes = 0;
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
}

Result<bool> GraphIndexManager::WaitForVisibleTs(
    uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
    uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->is_dropping() ||
      idx->artifact_id() != expected_artifact_id) {
    return false;
  }

  const SidecarResidencyState st = idx->state();
  if (st == SidecarResidencyState::READY && idx->visible_ts() >= target_ts) {
    return true;
  }
  if (st == SidecarResidencyState::EVICTED) {
    TriggerReloadIfEvicted(idx);
    if (idx->state() == SidecarResidencyState::READY &&
        idx->visible_ts() >= target_ts) {
      return true;
    }
  } else if (st == SidecarResidencyState::READY) {
    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      WakeSync();
    } else {
      (void)SyncOneIndex(idx);
    }
  } else if (st != SidecarResidencyState::RELOADING) {
    return false;
  }

  auto caught_up =
      idx->WaitForVisibleTs(target_ts, timeout_ms, activity, cancel_flag);
  if (!caught_up.ok()) {
    return caught_up.status();
  }
  if (caught_up.value()) {
    return true;
  }

  // If reload finished right before the deadline but `visible_ts` still lags
  // `target_ts`, wake live sync and re-check once.
  if (!idx->is_dropping() && idx->state() == SidecarResidencyState::READY &&
      idx->visible_ts() < target_ts) {
    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      WakeSync();
    } else {
      (void)SyncOneIndex(idx);
    }
    return idx->visible_ts() >= target_ts;
  }
  return false;
}

Status GraphIndexManager::CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                       bool force) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->is_dropping() ||
      idx->state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }
  std::lock_guard<std::mutex> slk(idx->sync_mutex());
  Status st = idx->CompactAndCheckpoint(safe_gc_ts, force);
  if (idx->state() == SidecarResidencyState::EVICTED) {
    idx->subscription().Close();
  }
  return st;
}

Status GraphIndexManager::CompactEligible(uint64_t safe_gc_ts,
                                          bool schedule_async) {
  if (sync_driver_.IsStopped()) {
    return Status::Ok();
  }
  if (schedule_async && scheduler_ != nullptr && !scheduler_->IsStopping()) {
    (void)sync_driver_.ScheduleCompactionIfIdle(safe_gc_ts);
    return Status::Ok();
  }

  const std::vector<std::shared_ptr<GraphIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (sync_driver_.IsStopped() || idx == nullptr || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::READY) {
      continue;
    }
    if (!idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_delete_ratio_threshold)) {
      continue;
    }
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (Status st = idx->CompactAndCheckpoint(safe_gc_ts, /*force=*/false);
        !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
    if (idx->state() == SidecarResidencyState::EVICTED) {
      idx->subscription().Close();
    }
  }
  return first_err;
}

Status GraphIndexManager::FlushAll() {
  if (Status st = SyncAllNow(); !st.ok()) {
    return st;
  }
  const uint64_t safe_gc_ts =
      (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
  const std::vector<std::shared_ptr<GraphIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (idx == nullptr || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::READY) {
      continue;
    }
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    // Pass `force=false` so indexes with pending delta entries, uncheckpointed
    // `visible_ts > durable_applied_ts`, or reclaimable tombstones are durably
    // compacted, while already-clean indexes skip redundant full-CSR rewrites.
    if (Status st = idx->CompactAndCheckpoint(safe_gc_ts, /*force=*/false);
        !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
    if (idx->state() == SidecarResidencyState::EVICTED) {
      idx->subscription().Close();
    }
  }
  return first_err;
}

uint64_t GraphIndexManager::MinDurableAppliedTs() const noexcept {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr && !idx->is_dropping() &&
        idx->state() != SidecarResidencyState::FAILED) {
      min_ts = std::min(min_ts, idx->durable_applied_ts());
    }
  }
  return min_ts;
}

std::vector<GraphIndexTelemetryRow> GraphIndexManager::GetTelemetryRows()
    const {
  const uint64_t cur_ts =
      (txn_mgr_ != nullptr) ? txn_mgr_->CurrentTimestamp() : 0u;
  std::vector<std::shared_ptr<GraphIndex>> all = SnapshotAllIndexes();
  std::sort(all.begin(), all.end(),
            [](const std::shared_ptr<GraphIndex>& a,
               const std::shared_ptr<GraphIndex>& b) noexcept {
              return a->index_id() < b->index_id();
            });

  std::vector<GraphIndexTelemetryRow> rows;
  rows.reserve(all.size());
  for (const auto& idx : all) {
    rows.push_back(idx->GetTelemetryRow(cur_ts));
  }
  return rows;
}

}  // namespace rocksql
