#pragma once

// =============================================================================
// runtime/sidecar_engine.hpp — Cold Control-Plane Sidecar Engine Interface
// =============================================================================
//
// Defines the lightweight abstract lifecycle contract implemented by every
// asynchronous HTAP / secondary-index sidecar manager (`ColumnarManager`,
// `VectorIndexManager`, `TextIndexManager`) and driven uniformly by
// `SidecarCoordinator` in `src/server/`:
//   - Startup zero-WAL recovery (`RecoverOnOpen`) and idempotent shutdown
//     drain (`Stop`)
//   - Post-commit `ChangeStream` wakeups (`WakeSync`) and DDL lifecycle
//     delivery (`OnDdlOpsCommitted`)
//   - `VACUUM` / background MVCC GC maintenance (`FlushAll`,
//     `CompactEligible`, `MinDurableAppliedTs`)
//   - Snapshot-safe physical artifact reclamation (`ReclaimRetiredArtifact`)
//
// Performance & Layer Boundary Invariants:
//   - Invoked strictly on cold control-plane paths — NEVER per row or on query
//     execution hot paths (scan operators continue calling concrete typed
//     managers directly).
//   - Lives strictly inside `src/runtime/` (`rocksql_common`): depends ONLY on
//     `common/base/index_enums.hpp`, `common/base/status.hpp`, and standard
//     C++20 headers (ZERO `storage/`, `txn/`, or `catalog/` includes).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"

namespace rocksql {

class SidecarEngine {
 public:
  virtual ~SidecarEngine() = default;

  // Identifies which sidecar subsystem this engine owns.
  [[nodiscard]] virtual SidecarKind kind() const noexcept = 0;

  // Performs zero-WAL startup recovery (orphan cleanup + incremental delta
  // replay or live snapshot rebuild) during `Database::Open()`.
  [[nodiscard]] virtual Status RecoverOnOpen() = 0;

  // Halts new background scheduling, drains in-flight tasks, unsubscribes live
  // `ChangeStream` handles, and releases tracked memory cleanly. Idempotent.
  virtual void Stop() noexcept = 0;

  // Returns the number of currently registered live sidecar artifacts/replicas.
  [[nodiscard]] virtual size_t ActiveCount() const noexcept = 0;

  // Schedules a coalesced, non-blocking cooperative sync pass.
  virtual void WakeSync() noexcept = 0;

  // Synchronously flushes all buffered in-memory deltas and checkpoints durable
  // on-disk manifests (used by explicit `VACUUM`, shutdown, and tests).
  [[nodiscard]] virtual Status FlushAll() = 0;

  // Compacts eligible sidecar artifacts/replicas purging versions strictly
  // where `delete_ts <= safe_gc_ts`. When `schedule_async` is true, coalesces
  // work onto `L2_OLAP` instead of blocking the caller.
  [[nodiscard]] virtual Status CompactEligible(uint64_t safe_gc_ts,
                                               bool schedule_async) = 0;

  // Returns the minimum durable `applied_ts` across all active artifacts, or
  // `UINT64_MAX` when no active artifacts exist (for MVCC GC coordination).
  [[nodiscard]] virtual uint64_t MinDurableAppliedTs() const noexcept = 0;

  // Delivers all post-commit DDL transitions belonging to this engine's `kind`
  // from one committed transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  // Passing the full per-txn span lets engines like `ColumnarManager` coalesce
  // multi-DDL transactions (e.g., `CREATE; TRUNCATE; COMMIT`) atomically.
  virtual void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                 uint64_t commit_ts) = 0;

  // Physically removes the retired artifact directory once `DeferredDropQueue`
  // confirms all older MVCC snapshots have completed.
  virtual void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept = 0;
};

}  // namespace rocksql
