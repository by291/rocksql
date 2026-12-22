// =============================================================================
// server/sidecar_coordinator.cpp — Unified Sidecar Lifecycle Coordinator
// =============================================================================

#include "server/sidecar_coordinator.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "columnar/columnar_manager.hpp"
#include "common/obs/logging.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "sidecar/sidecar_engine.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "text_index/text_index_manager.hpp"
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
          storage, txn_mgr, catalog, memory_pool, scheduler)) {
  registry_.Register(columnar_manager_.get());
  registry_.Register(vector_index_manager_.get());
  registry_.Register(text_index_manager_.get());
  registry_.Register(graph_index_manager_.get());
  registry_.Register(spatial_index_manager_.get());
}

SidecarCoordinator::~SidecarCoordinator() noexcept {
  StopAll();
}

SidecarEngine* SidecarCoordinator::FindEngine(SidecarKind kind) const noexcept {
  return registry_.Find(kind);
}

Status SidecarCoordinator::RecoverAllOnOpen() {
  for (SidecarEngine* engine : registry_.All()) {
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
  for (SidecarEngine* engine : registry_.All()) {
    if (engine != nullptr) {
      engine->Stop();
    }
  }
}

void SidecarCoordinator::FlushAndStopAll() noexcept {
  for (SidecarEngine* engine : registry_.All()) {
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
  for (SidecarEngine* engine : registry_.All()) {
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

  for (SidecarEngine* engine : registry_.All()) {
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

  for (SidecarEngine* engine : registry_.All()) {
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
  for (const SidecarEngine* engine : registry_.All()) {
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

void SidecarCoordinator::ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
                                                  Catalog* catalog,
                                                  TxnManager* txn_mgr) {
  if (catalog == nullptr || txn_mgr == nullptr) {
    return;
  }

  pb.DisarmCleanup();

  if (SidecarEngine* engine = FindEngine(pb.kind); engine != nullptr) {
    engine->ActivatePrebuiltBackfill(pb, catalog, txn_mgr);
  }
}

}  // namespace rocksql
