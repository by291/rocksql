#pragma once

// =============================================================================
// ddl/ddl_context.hpp — Narrow PG-Wire-Free Context & Result for `src/ddl/`
// =============================================================================
//
// Defines the dependency boundary between `src/server/` (`Session`) and the
// standalone DDL execution subsystem in `src/ddl/`:
//   - `ddl::DdlResult`: minimal command tag + affected-row count returned to
//     `Session`, avoiding any dependency on `server/session.hpp`'s `QueryResult`.
//   - `ddl::DdlContext`: explicit non-owning handles (`Catalog*`,
//     `Transaction*`, `SessionActivity*`, `RootMemoryPool*`, etc.) and narrow
//     session configuration fields copied from `SessionConfig` so `src/ddl/`
//     has ZERO `#include "server/..."` and ZERO wire-protocol dependencies.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "catalog/catalog.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "optimizer/optimizer_context.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class ColumnarManager;
class CooperativeScheduler;
class SessionRegistry;
class TextIndexManager;
class Transaction;
class TxnManager;
class VectorIndexManager;

namespace ddl {

// Cooperative cancellation check stride across all streaming DDL table/index
// loops (`ALTER TABLE` validation/rewrites and `TRUNCATE`).
inline constexpr uint64_t kDdlCancelCheckStride = 256;

// Identifies which sidecar subsystem owns a `PrebuiltSidecarBackfill`.
enum class SidecarBackfillKind : uint8_t {
  COLUMNAR_REPLICA = 0,
  VECTOR_INDEX = 1,
  TEXT_INDEX = 2,
};

// Prebuilt online sidecar staging state shared by autocommit
// `ALTER TABLE ... SET (columnar_replica = on)` and autocommit
// `CREATE INDEX ... USING hnsw`. Owns the pre-backfill
// `ChangeStream::Subscription` and the staging artifact directory:
//   - If the DDL transaction fails or aborts prior to commit, the RAII
//     destructor removes `staging_dir` immediately (zero orphan directories).
//   - Once the autocommit DDL commits, `Session::ExecuteDdl` disarms cleanup
//     and hands `pre_backfill_sub` to `ColumnarManager::ActivatePrebuiltReplica`
//     or `VectorIndexManager::ActivatePrebuiltIndex`.
struct PrebuiltSidecarBackfill {
  SidecarBackfillKind kind = SidecarBackfillKind::COLUMNAR_REPLICA;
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

using PrebuiltColumnarBackfill = PrebuiltSidecarBackfill;

// Narrow result returned by `ddl::ExecuteDdlStatement` and
// `ddl::ExecuteAlterTableStatement` (wrapped into `QueryResult` by `Session`).
struct DdlResult {
  std::string command_tag;
  uint64_t rows_affected = 0;
  std::optional<PrebuiltSidecarBackfill> prebuilt_columnar_backfill;
};

// Narrow execution context supplied by `Session` to `src/ddl/` entry points.
struct DdlContext {
  Catalog* catalog = nullptr;
  ColumnarManager* columnar_manager = nullptr;
  VectorIndexManager* vector_index_manager = nullptr;
  TextIndexManager* text_index_manager = nullptr;
  TxnManager* txn_mgr = nullptr;
  Transaction* txn = nullptr;
  const ExecContext* base_exec_ctx = nullptr;

  SessionActivity* activity = nullptr;
  SessionRegistry* session_registry = nullptr;
  SessionSequenceState* seq_state = nullptr;
  SessionNotifyState* notify_state = nullptr;
  RootMemoryPool* memory_pool = nullptr;
  SpillEngine* spill_engine = nullptr;
  CooperativeScheduler* scheduler = nullptr;

  std::string_view spill_dir;
  std::shared_ptr<const TimeZoneSpec> timezone;
  std::shared_ptr<const std::vector<std::string>> search_path;
  uint64_t lock_timeout_ms = 0;
  const OptimizerConfig* optimizer_config = nullptr;
  bool enable_aqe = true;
  SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4;

  uint32_t conn_id = 0;
  bool in_explicit_txn = false;

  // Returns an explicit zero-TLS `CatalogView` bound to `catalog`, `txn`, and
  // `search_path` (preserving an explicitly empty `SET search_path = ''`).
  [[nodiscard]] CatalogView catalog_view() const noexcept {
    const std::span<const std::string> sp =
        (search_path != nullptr) ? std::span<const std::string>(*search_path)
                                 : CatalogReadContext::DefaultSearchPath();
    return CatalogView(catalog, txn, sp);
  }
};

// Builds an `ExecContext` layered with `DdlContext`'s session/memory/spill
// governance parameters and PostgreSQL transaction/statement timestamps for
// expression evaluation (`ALTER TABLE` defaults, `CHECK`s, `USING`, FKs) and
// CTAS pipeline execution.
[[nodiscard]] inline ExecContext BuildDdlExecContext(
    const DdlContext& ctx, bool allow_parallel = false,
    int64_t txn_start_pg_usecs = 0) {
  ExecContext effective_ctx;
  if (ctx.base_exec_ctx != nullptr) {
    effective_ctx = *ctx.base_exec_ctx;
  }

  const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
  if (effective_ctx.config.txn_start_pg_usecs == 0) {
    effective_ctx.config.txn_start_pg_usecs =
        (txn_start_pg_usecs != 0) ? txn_start_pg_usecs : now_usecs;
  }
  if (effective_ctx.config.stmt_start_pg_usecs == 0) {
    effective_ctx.config.stmt_start_pg_usecs = now_usecs;
  }

  if (effective_ctx.services.catalog == nullptr) {
    effective_ctx.services.catalog = ctx.catalog;
  }
  if (effective_ctx.services.columnar_manager == nullptr) {
    effective_ctx.services.columnar_manager = ctx.columnar_manager;
  }
  if (effective_ctx.services.vector_index_manager == nullptr) {
    effective_ctx.services.vector_index_manager = ctx.vector_index_manager;
  }
  if (effective_ctx.services.text_index_manager == nullptr) {
    effective_ctx.services.text_index_manager = ctx.text_index_manager;
  }
  if (effective_ctx.services.activity == nullptr) {
    effective_ctx.services.activity = ctx.activity;
  }
  if (effective_ctx.services.session_registry == nullptr) {
    effective_ctx.services.session_registry = ctx.session_registry;
  }
  if (effective_ctx.services.seq_state == nullptr) {
    effective_ctx.services.seq_state = ctx.seq_state;
  }
  if (effective_ctx.services.notify_state == nullptr) {
    effective_ctx.services.notify_state = ctx.notify_state;
  }
  if (effective_ctx.services.memory_pool == nullptr) {
    effective_ctx.services.memory_pool = ctx.memory_pool;
  }
  if (effective_ctx.services.spill_engine == nullptr) {
    effective_ctx.services.spill_engine = ctx.spill_engine;
  }
  if (effective_ctx.config.spill_dir.empty() && !ctx.spill_dir.empty()) {
    effective_ctx.config.spill_dir = std::string(ctx.spill_dir);
  }
  if (allow_parallel && effective_ctx.services.scheduler == nullptr) {
    effective_ctx.services.scheduler = ctx.scheduler;
  }

  if (effective_ctx.config.timezone == nullptr && ctx.timezone != nullptr) {
    effective_ctx.config.timezone = ctx.timezone;
  }
  if (effective_ctx.config.search_path == nullptr &&
      ctx.search_path != nullptr) {
    effective_ctx.config.search_path = ctx.search_path;
  }
  effective_ctx.config.lock_timeout_ms = ctx.lock_timeout_ms;
  effective_ctx.config.enable_aqe = ctx.enable_aqe;
  effective_ctx.config.spill_compression = ctx.spill_compression;

  if (ctx.optimizer_config != nullptr) {
    effective_ctx.config.work_mem_bytes = ctx.optimizer_config->work_mem_bytes;
    effective_ctx.config.max_parallel_workers =
        allow_parallel ? ctx.optimizer_config->max_parallel_workers : 0;
    effective_ctx.config.enable_runtime_filter =
        ctx.optimizer_config->toggles.enable_runtime_filter;
    effective_ctx.config.min_parallel_rows =
        ctx.optimizer_config->cost.min_parallel_rows;
    effective_ctx.config.enable_hashjoin =
        ctx.optimizer_config->toggles.enable_hashjoin;
    effective_ctx.config.enable_seqscan =
        ctx.optimizer_config->toggles.enable_seqscan;
  }

  return effective_ctx;
}

}  // namespace ddl
}  // namespace rocksql
