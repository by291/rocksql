// =============================================================================
// server/sidecar_coordinator.cpp — Unified Sidecar Lifecycle Coordinator
// =============================================================================

#include "server/sidecar_coordinator.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "catalog/catalog.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/obs/logging.hpp"
#include "ddl/ddl_context.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "runtime/sidecar_engine.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql {
namespace {

[[nodiscard]] LogComp LogComponentForSidecar(SidecarKind kind) noexcept {
  return (kind == SidecarKind::COLUMNAR_REPLICA) ? LogComp::COLUMNAR
                                                 : LogComp::OPS;
}

}  // namespace

SidecarCoordinator::SidecarCoordinator(StorageAccess* storage,
                                       TxnManager* txn_mgr, Catalog* catalog,
                                       RootMemoryPool* memory_pool,
                                       CooperativeScheduler* scheduler)
    : columnar_manager_(std::make_unique<ColumnarManager>(
          storage, txn_mgr, catalog, memory_pool, scheduler)),
      vector_index_manager_(std::make_unique<VectorIndexManager>(
          storage, txn_mgr, catalog, memory_pool, scheduler)),
      text_index_manager_(std::make_unique<TextIndexManager>(
          storage, txn_mgr, catalog, memory_pool, scheduler)),
      graph_index_manager_(std::make_unique<GraphIndexManager>(
          storage, txn_mgr, catalog, memory_pool, scheduler)),
      spatial_index_manager_(std::make_unique<SpatialIndexManager>(
          storage, txn_mgr, catalog, memory_pool, scheduler)),
      engines_{columnar_manager_.get(), vector_index_manager_.get(),
               text_index_manager_.get(), graph_index_manager_.get(),
               spatial_index_manager_.get()} {}

SidecarCoordinator::~SidecarCoordinator() noexcept {
  StopAll();
}

SidecarEngine* SidecarCoordinator::FindEngine(SidecarKind kind) const noexcept {
  for (SidecarEngine* engine : engines_) {
    if (engine != nullptr && engine->kind() == kind) {
      return engine;
    }
  }
  return nullptr;
}

Status SidecarCoordinator::RecoverAllOnOpen() {
  for (SidecarEngine* engine : engines_) {
    if (engine == nullptr) {
      continue;
    }
    if (Status st = engine->RecoverOnOpen(); !st.ok()) {
      StopAll();
      return st;
    }
  }
  return Status::Ok();
}

void SidecarCoordinator::StopAll() noexcept {
  for (SidecarEngine* engine : engines_) {
    if (engine != nullptr) {
      engine->Stop();
    }
  }
}

void SidecarCoordinator::FlushAndStopAll() noexcept {
  for (SidecarEngine* engine : engines_) {
    if (engine == nullptr) {
      continue;
    }
    LogIfError(LogComponentForSidecar(engine->kind()), LogLevel::WARN,
               "shutdown_flush_sidecar_failed", engine->FlushAll(),
               KV("sidecar", SidecarKindName(engine->kind())));
    engine->Stop();
  }
}

void SidecarCoordinator::WakeAllSync() noexcept {
  for (SidecarEngine* engine : engines_) {
    if (engine != nullptr) {
      engine->WakeSync();
    }
  }
}

void SidecarCoordinator::OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                           uint64_t commit_ts) {
  if (ops.empty()) {
    return;
  }

  for (SidecarEngine* engine : engines_) {
    if (engine != nullptr) {
      engine->OnDdlOpsCommitted(ops, commit_ts);
    }
  }
}

void SidecarCoordinator::ReclaimRetiredArtifact(SidecarKind kind,
                                                uint64_t artifact_id) noexcept {
  if (SidecarEngine* engine = FindEngine(kind); engine != nullptr) {
    engine->ReclaimRetiredArtifact(artifact_id);
  }
}

void SidecarCoordinator::RunMaintenancePass(std::string_view trigger,
                                            uint64_t oldest_active_read_ts) {
  const bool is_explicit_vacuum = (trigger == "vacuum");

  for (SidecarEngine* engine : engines_) {
    if (engine == nullptr || engine->ActiveCount() == 0) {
      continue;
    }

    const LogComp comp = LogComponentForSidecar(engine->kind());
    const std::string_view sidecar_name = SidecarKindName(engine->kind());

    if (is_explicit_vacuum) {
      LogIfError(comp, LogLevel::WARN, "vacuum_sidecar_flush_failed",
                 engine->FlushAll(), KV("sidecar", sidecar_name),
                 KV("trigger", trigger));
      LogIfError(comp, LogLevel::WARN, "vacuum_sidecar_compact_failed",
                 engine->CompactEligible(oldest_active_read_ts,
                                         /*schedule_async=*/false),
                 KV("sidecar", sidecar_name), KV("trigger", trigger));
    } else {
      engine->WakeSync();
      LogIfError(comp, LogLevel::WARN, "vacuum_sidecar_compact_failed",
                 engine->CompactEligible(oldest_active_read_ts,
                                         /*schedule_async=*/true),
                 KV("sidecar", sidecar_name), KV("trigger", trigger));
    }
  }
}

uint64_t SidecarCoordinator::MinDurableAppliedTs() const noexcept {
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const SidecarEngine* engine : engines_) {
    if (engine != nullptr) {
      min_ts = std::min(min_ts, engine->MinDurableAppliedTs());
    }
  }
  return min_ts;
}

Status SidecarCoordinator::FlushKind(SidecarKind kind) {
  SidecarEngine* engine = FindEngine(kind);
  if (engine == nullptr) {
    return Status::Ok();
  }
  return engine->FlushAll();
}

void SidecarCoordinator::ActivatePrebuiltBackfill(
    ddl::PrebuiltSidecarBackfill& pb, Catalog* catalog, TxnManager* txn_mgr) {
  if (catalog == nullptr || txn_mgr == nullptr) {
    return;
  }

  pb.DisarmCleanup();

  auto tbl_res = catalog->GetTableById(pb.table_id);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return;
  }
  const std::shared_ptr<const TableCatalogEntry>& table = tbl_res.value();

  if (pb.kind == SidecarKind::COLUMNAR_REPLICA &&
      columnar_manager_ != nullptr) {
    if (!table->HasReadyColumnarReplica() ||
        table->columnar_replica->replica_id != pb.new_replica_id) {
      return;
    }

    const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
    Status act_st = columnar_manager_->ActivatePrebuiltReplica(
        table, std::move(pb.pre_backfill_sub), pb.backfill_read_ts, commit_ts);
    if (!act_st.ok()) {
      if (pb.old_replica_id != 0) {
        columnar_manager_->OnReplicaDisabledOrDropped(pb.table_id,
                                                      pb.old_replica_id);
      }
      RSQL_LOG(COLUMNAR, WARN, "columnar_activate_prebuilt_failed",
               KV("table_id", pb.table_id), KV("replica_id", pb.new_replica_id),
               KV("msg", act_st.message()),
               KV("falling_back_to_post_commit_build", true));
      if (Status fb_st = columnar_manager_->OnReplicaCommitted(table);
          !fb_st.ok()) {
        RSQL_LOG(COLUMNAR, WARN, "columnar_fallback_build_failed",
                 KV("table_id", pb.table_id),
                 KV("replica_id", pb.new_replica_id),
                 KV("msg", fb_st.message()));
      }
    }
    return;
  }

  if (pb.kind == SidecarKind::VECTOR_INDEX &&
      vector_index_manager_ != nullptr) {
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == pb.index_id && idx.IsHnsw() &&
          idx.sidecar_artifact_id == pb.new_replica_id) {
        const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
        Status act_st = vector_index_manager_->ActivatePrebuiltIndex(
            table, idx, std::move(pb.pre_backfill_sub), pb.backfill_read_ts,
            commit_ts);
        if (!act_st.ok()) {
          RSQL_LOG(OPS, WARN, "vector_index_activate_prebuilt_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", act_st.message()),
                   KV("falling_back_to_post_commit_build", true));
          if (Status fb_st =
                  vector_index_manager_->OnTableCommitted(table, commit_ts);
              !fb_st.ok()) {
            RSQL_LOG(OPS, WARN, "vector_index_fallback_build_failed",
                     KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                     KV("artifact_id", pb.new_replica_id),
                     KV("msg", fb_st.message()));
          }
        }
        break;
      }
    }
    return;
  }

  if (pb.kind == SidecarKind::TEXT_INDEX && text_index_manager_ != nullptr) {
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == pb.index_id && idx.IsTextInverted() &&
          idx.sidecar_artifact_id == pb.new_replica_id) {
        const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
        Status act_st = text_index_manager_->ActivatePrebuiltIndex(
            table, idx, std::move(pb.pre_backfill_sub), pb.backfill_read_ts,
            commit_ts);
        if (!act_st.ok()) {
          RSQL_LOG(OPS, WARN, "text_index_activate_prebuilt_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", act_st.message()),
                   KV("falling_back_to_post_commit_build", true));
          if (Status fb_st =
                  text_index_manager_->OnTableCommitted(table, commit_ts);
              !fb_st.ok()) {
            RSQL_LOG(OPS, WARN, "text_index_fallback_build_failed",
                     KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                     KV("artifact_id", pb.new_replica_id),
                     KV("msg", fb_st.message()));
          }
        }
        break;
      }
    }
    return;
  }

  if (pb.kind == SidecarKind::GRAPH_INDEX && graph_index_manager_ != nullptr) {
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == pb.index_id && idx.IsGraph() &&
          idx.sidecar_artifact_id == pb.new_replica_id) {
        const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
        Status act_st = graph_index_manager_->ActivatePrebuiltIndex(
            table, idx, std::move(pb.pre_backfill_sub), pb.backfill_read_ts,
            commit_ts);
        if (!act_st.ok()) {
          RSQL_LOG(OPS, WARN, "graph_index_activate_prebuilt_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", act_st.message()),
                   KV("falling_back_to_post_commit_build", true));
          if (Status fb_st =
                  graph_index_manager_->OnTableCommitted(table, commit_ts);
              !fb_st.ok()) {
            RSQL_LOG(OPS, WARN, "graph_index_fallback_build_failed",
                     KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                     KV("artifact_id", pb.new_replica_id),
                     KV("msg", fb_st.message()));
          }
        }
        break;
      }
    }
    return;
  }

  if (pb.kind == SidecarKind::SPATIAL_INDEX &&
      spatial_index_manager_ != nullptr) {
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == pb.index_id && idx.IsGist() &&
          idx.sidecar_artifact_id == pb.new_replica_id) {
        const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
        Status act_st = spatial_index_manager_->ActivatePrebuiltIndex(
            table, idx, std::move(pb.pre_backfill_sub), pb.backfill_read_ts,
            commit_ts);
        if (!act_st.ok()) {
          RSQL_LOG(OPS, WARN, "spatial_index_activate_prebuilt_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", act_st.message()),
                   KV("falling_back_to_post_commit_build", true));
          if (Status fb_st =
                  spatial_index_manager_->OnTableCommitted(table, commit_ts);
              !fb_st.ok()) {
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
}

}  // namespace rocksql
