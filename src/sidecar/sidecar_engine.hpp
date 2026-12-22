#pragma once

// =============================================================================
// sidecar/sidecar_engine.hpp — Cold Control-Plane Sidecar Engine & Registry
// =============================================================================
//
// Defines the shared control-plane contract implemented by every asynchronous
// HTAP and secondary-index sidecar manager (`ColumnarManager`,
// `VectorIndexManager`, `TextIndexManager`, `GraphIndexManager`,
// `SpatialIndexManager`), plus the O(1) `SidecarEngineRegistry` and the RAII
// `PrebuiltSidecarBackfill` handoff record shared across `src/sidecar/`,
// `src/ddl/`, and `src/server/`:
//   - Startup zero-WAL recovery (`RecoverOnOpen`) and idempotent shutdown
//     drain (`Stop`)
//   - Post-commit `ChangeStream` wakeups (`WakeSync`) and DDL lifecycle
//     delivery (`OnDdlOpsCommitted`)
//   - `VACUUM` / background MVCC GC maintenance (`FlushAll`,
//     `CompactEligible`, `MinDurableAppliedTs`)
//   - Online non-blocking DDL backfill (`ArtifactDirPath`,
//     `PrebuildIndexSnapshotToDir`, `ActivatePrebuiltBackfill`)
//   - Snapshot-safe physical artifact reclamation (`ReclaimRetiredArtifact`)
//
// Performance & Layer Boundary Invariants:
//   - Invoked strictly on cold control-plane paths — NEVER per row or on query
//     execution hot paths (scan operators continue calling concrete typed
//     managers directly via `EngineServices`).
//   - Lives in `src/sidecar/` (`rocksql_sidecars`): depends strictly on
//     `common/base/`, `txn/change_stream.hpp`, and forward-declared `catalog/`
//     + `txn/` types. ZERO `execution/`, `ddl/`, `server/`, or RocksDB
//     includes.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
struct IndexCatalogEntry;
struct TableCatalogEntry;
class TxnManager;

// Prebuilt online sidecar staging state shared by autocommit
// `ALTER TABLE ... SET (columnar_mode = 'replica')` and autocommit
// `CREATE INDEX ... USING hnsw | bm25 | trigram | graph | gist`. Owns the
// pre-backfill `ChangeStream::Subscription` and the staging artifact directory:
//   - If the DDL transaction fails or aborts prior to commit, the RAII
//     destructor removes `staging_dir` immediately (zero orphan directories).
//   - Once the autocommit DDL commits, `Session::ExecuteDdl` /
//     `PartitionLifecycleManager` delegates to
//     `SidecarCoordinator::ActivatePrebuiltBackfill`, which disarms cleanup
//     and hands `pre_backfill_sub` to the owning `SidecarEngine`.
struct PrebuiltSidecarBackfill {
  SidecarKind kind = SidecarKind::COLUMNAR_REPLICA;
  uint32_t table_id = 0;
  uint32_t index_id = 0;
  uint64_t new_replica_id = 0;
  uint64_t old_replica_id = 0;
  uint64_t backfill_read_ts = 0;
  std::string staging_dir;
  ChangeStream::Subscription pre_backfill_sub;
  bool cleanup_on_destroy = false;

  PrebuiltSidecarBackfill() = default;
  ~PrebuiltSidecarBackfill() noexcept;

  PrebuiltSidecarBackfill(const PrebuiltSidecarBackfill&) = delete;
  PrebuiltSidecarBackfill& operator=(const PrebuiltSidecarBackfill&) = delete;
  PrebuiltSidecarBackfill(PrebuiltSidecarBackfill&& other) noexcept;
  PrebuiltSidecarBackfill& operator=(PrebuiltSidecarBackfill&& other) noexcept;

  void DisarmCleanup() noexcept { cleanup_on_destroy = false; }
  void CleanupStagingDirNow() noexcept;
};

class SidecarEngine {
 public:
  virtual ~SidecarEngine() = default;

  // Identifies which sidecar subsystem this engine owns.
  [[nodiscard]] virtual SidecarKind kind() const noexcept = 0;

  // Returns the on-disk directory path for `artifact_id`.
  [[nodiscard]] virtual std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const = 0;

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

  // Pre-builds an immutable snapshot of a secondary sidecar index into
  // `ArtifactDirPath(index_entry.sidecar_artifact_id)` for online non-blocking
  // `CREATE INDEX` / `ATTACH PARTITION`. Non-index engines (e.g.
  // `ColumnarManager`) inherit the default `FEATURE_NOT_SUPPORTED` status.
  [[nodiscard]] virtual Status PrebuildIndexSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = {});

  // Activates an online prebuilt sidecar staging directory strictly AFTER the
  // autocommit DDL transaction committed and released the commit leader lock,
  // falling back to a post-commit rebuild on activation error.
  virtual void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
                                        Catalog* catalog,
                                        TxnManager* txn_mgr) = 0;
};

// Fixed-size O(1) registry indexing non-owning `SidecarEngine*` pointers by
// `static_cast<size_t>(engine->kind())`. Populated once by
// `SidecarCoordinator` at `Database::Open()` and read lock-free by DDL and
// coordinator control-plane paths.
class SidecarEngineRegistry {
 public:
  void Register(SidecarEngine* engine) noexcept {
    if (engine == nullptr) {
      return;
    }

    const size_t idx = static_cast<size_t>(engine->kind());
    if (idx < engines_.size()) {
      engines_[idx] = engine;
    }
  }

  [[nodiscard]] SidecarEngine* Find(SidecarKind kind) const noexcept {
    const size_t idx = static_cast<size_t>(kind);
    return (idx < engines_.size()) ? engines_[idx] : nullptr;
  }

  [[nodiscard]] std::span<SidecarEngine* const> All() const noexcept {
    return engines_;
  }

 private:
  std::array<SidecarEngine*, kSidecarKindCount> engines_{};
};

}  // namespace rocksql
