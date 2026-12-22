#pragma once

// =============================================================================
// server/sidecar_coordinator.hpp — Unified Sidecar Lifecycle Coordinator
// =============================================================================
//
// Owns all asynchronous HTAP and secondary-index sidecar managers for a
// `Database` instance (`ColumnarManager`, `VectorIndexManager`,
// `TextIndexManager`, `GraphIndexManager`, `SpatialIndexManager`) and drives
// their shared control-plane lifecycle uniformly
// through `SidecarEngine`:
//   - Startup zero-WAL recovery (`RecoverAllOnOpen`) and idempotent flush/stop
//     shutdown teardown (`FlushAndStopAll`, `StopAll`)
//   - Post-commit `ChangeStream` wakeups (`WakeAllSync`) and unified
//     `SidecarDdlOp` fan-out (`OnDdlOpsCommitted`)
//   - `DeferredDropQueue` physical artifact directory reclamation
//     (`ReclaimRetiredArtifact`)
//   - `VACUUM` and background MVCC GC maintenance (`RunMaintenancePass`,
//     `MinDurableAppliedTs`, `FlushKind`)
//   - Post-commit activation of online prebuilt DDL backfills
//     (`ActivatePrebuiltBackfill`)
//
// Performance Invariant:
//   Typed manager accessors (`columnar_manager()`, `vector_index_manager()`,
//   `text_index_manager()`, `graph_index_manager()`, `spatial_index_manager()`)
//   are exposed for query execution operators and
//   online DDL backfills so hot paths incur zero virtual dispatch.
// =============================================================================

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "sidecar/sidecar_engine.hpp"

namespace rocksql {

class Catalog;
class ColumnarManager;
class CooperativeScheduler;
class GraphIndexManager;
class RootMemoryPool;
class SpatialIndexManager;
class StorageAccess;
class TextIndexManager;
class TxnManager;
class VectorIndexManager;

class SidecarCoordinator {
 public:
  // Constructs and registers all sidecar engines (`COLUMNAR_REPLICA`,
  // `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, `SPATIAL_INDEX`) bound to the
  // database's core services.
  SidecarCoordinator(StorageAccess* storage, TxnManager* txn_mgr,
                     Catalog* catalog, RootMemoryPool* memory_pool,
                     CooperativeScheduler* scheduler);

  ~SidecarCoordinator() noexcept;

  SidecarCoordinator(const SidecarCoordinator&) = delete;
  SidecarCoordinator& operator=(const SidecarCoordinator&) = delete;
  SidecarCoordinator(SidecarCoordinator&&) = delete;
  SidecarCoordinator& operator=(SidecarCoordinator&&) = delete;

  // --- Typed Hot-Path Accessors --------------------------------------------

  [[nodiscard]] ColumnarManager* columnar_manager() const noexcept {
    return columnar_manager_.get();
  }
  [[nodiscard]] VectorIndexManager* vector_index_manager() const noexcept {
    return vector_index_manager_.get();
  }
  [[nodiscard]] TextIndexManager* text_index_manager() const noexcept {
    return text_index_manager_.get();
  }
  [[nodiscard]] GraphIndexManager* graph_index_manager() const noexcept {
    return graph_index_manager_.get();
  }
  [[nodiscard]] SpatialIndexManager* spatial_index_manager() const noexcept {
    return spatial_index_manager_.get();
  }
  [[nodiscard]] const SidecarEngineRegistry& registry() const noexcept {
    return registry_;
  }

  // --- Unified Control-Plane Lifecycle -------------------------------------

  // Runs `RecoverOnOpen()` across all registered sidecars in deterministic
  // registration order. If any sidecar fails recovery, stops all sidecars
  // cleanly before returning the error `Status`.
  [[nodiscard]] Status RecoverAllOnOpen();

  // Stops and drains all sidecars without flushing buffered deltas (used on
  // startup-failure rollback and destructor cleanup). Idempotent.
  void StopAll() noexcept;

  // Durably flushes buffered deltas and then stops/unsubscribes every sidecar
  // strictly BEFORE `ChangeStream::Close()` during `Database::~Database()`.
  void FlushAndStopAll() noexcept;

  // Wakes cooperative `L1_INTERACTIVE` sync passes across all registered
  // sidecars after committed row-store mutations.
  void WakeAllSync() noexcept;

  // Fans out all post-commit `SidecarDdlOp` transitions from one committed
  // transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops, uint64_t commit_ts);

  // Dispatches snapshot-safe physical directory reclamation from
  // `DeferredDropQueue::Reclaim()` to the owning sidecar engine.
  void ReclaimRetiredArtifact(SidecarKind kind, uint64_t artifact_id) noexcept;

  // Coordinates explicit `VACUUM` (sync flush + synchronous compaction) or
  // background MVCC GC (async sync wake + coalesced `L2_OLAP` compaction)
  // across every sidecar with active artifacts.
  void RunMaintenancePass(std::string_view trigger,
                          uint64_t oldest_active_read_ts);

  // Returns the minimum durable `applied_ts` across all active sidecar
  // artifacts, or `UINT64_MAX` when no active artifacts exist.
  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept;

  // Synchronously flushes all active artifacts belonging to `kind`.
  [[nodiscard]] Status FlushKind(SidecarKind kind);

  // Activates an online prebuilt sidecar staging directory strictly AFTER the
  // autocommit DDL transaction committed and released the commit leader lock,
  // falling back to a post-commit rebuild on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr);

 private:
  [[nodiscard]] SidecarEngine* FindEngine(SidecarKind kind) const noexcept;

  std::unique_ptr<ColumnarManager> columnar_manager_;
  std::unique_ptr<VectorIndexManager> vector_index_manager_;
  std::unique_ptr<TextIndexManager> text_index_manager_;
  std::unique_ptr<GraphIndexManager> graph_index_manager_;
  std::unique_ptr<SpatialIndexManager> spatial_index_manager_;
  SidecarEngineRegistry registry_;
};

}  // namespace rocksql
