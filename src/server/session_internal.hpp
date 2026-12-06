#pragma once

// =============================================================================
// server/session_internal.hpp — Private Session Execution & Formatting Helpers
// =============================================================================
//
// Declares internal helpers shared strictly across the `Session` implementation
// translation units in `src/server/`:
//   - `session.cpp`          (core state machine, txn lifecycle, query/plan exec)
//   - `session_guc.cpp`      (GUC parsing/formatting, SET/SHOW/RESET, characteristics)
//   - `session_ddl.cpp`      (table-level MDL protocol, DDL, ANALYZE, EXPLAIN)
//   - `session_extended.cpp` (PostgreSQL v3 Extended Query protocol handlers)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/server/session.hpp` or any file
//   outside `src/server/`. External modules depend solely on the public API in
//   `server/session.hpp`.
// =============================================================================

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "parser/ast.hpp"
#include "planner/physical_plan.hpp"
#include "server/session.hpp"
#include "txn/txn.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {

struct BoundStatement;
class Catalog;
struct PhysicalPlanNode;
class PipelineExecutor;
class SessionActivity;
class SessionRegistry;
class Transaction;
struct ViewCatalogEntry;

namespace session_detail {

// -----------------------------------------------------------------------------
// Transaction Characteristic Display Names (defined in session_guc.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] std::string_view IsolationLevelName(IsolationLevel iso) noexcept;
[[nodiscard]] std::string_view AccessModeName(AccessMode mode) noexcept;

// -----------------------------------------------------------------------------
// Shared Physical Planning & Execution Helpers (defined in session.cpp)
// -----------------------------------------------------------------------------

// Lowers a bound DML/SELECT statement through logical optimization (using
// persisted CBO statistics, session `OptimizerConfig` toggles/cost weights,
// and MVCC `snapshot_read_ts`) into a `PhysicalPlanNode` tree ready for
// `EXPLAIN` formatting or `PipelineBuilder::BuildExecutor`.
[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>> BuildPhysicalPlan(
    const BoundStatement& bound, const OptimizerContext& opt_ctx);

// Lowers `physical_plan` into a multi-pipeline `PipelineExecutor`, executes all
// stages in topological order inside `txn`, rolls back only `stmt_write_set_`
// on runtime failure, and promotes statement writes into `txn_write_set_` on
// success.
[[nodiscard]] Result<std::unique_ptr<PipelineExecutor>> ExecutePhysicalPlanInTxn(
    const PhysicalPlanNode& physical_plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx,
    double* out_elapsed_ms, bool discard_results = false);

// Builds an effective `ExecContext` for statement execution / `EXPLAIN ANALYZE`
// by layering session activity, registry, sequence state, memory governance
// (`memory_manager`, `work_mem_bytes`, `spill_dir`), and the active
// `lock_timeout` GUC onto `base_ctx`.
[[nodiscard]] inline ExecContext BuildEffectiveExecContext(
    const ExecContext* base_ctx, SessionActivity* activity,
    SessionRegistry* session_registry, uint64_t lock_timeout_ms,
    SessionSequenceState* seq_state = nullptr,
    MemoryManager* memory_manager = nullptr,
    uint64_t work_mem_bytes = kDefaultWorkMemBytes,
    std::string_view spill_dir = {},
    ParallelExecutor* parallel_executor = nullptr,
    uint32_t max_parallel_workers = 0,
    bool enable_runtime_filter = true,
    bool enable_aqe = true,
    double min_parallel_rows = 4096.0,
    bool enable_hashjoin = true,
    bool enable_seqscan = true,
    bool enable_spill_compression = true,
    OlapAdmissionGate* olap_gate = nullptr) {
  ExecContext effective_ctx;
  if (base_ctx != nullptr) {
    effective_ctx = *base_ctx;
  }
  if (effective_ctx.activity == nullptr) {
    effective_ctx.activity = activity;
  }
  if (effective_ctx.session_registry == nullptr) {
    effective_ctx.session_registry = session_registry;
  }
  if (effective_ctx.seq_state == nullptr) {
    effective_ctx.seq_state = seq_state;
  }
  if (effective_ctx.memory_manager == nullptr) {
    effective_ctx.memory_manager = memory_manager;
  }
  if (effective_ctx.spill_dir.empty() && !spill_dir.empty()) {
    effective_ctx.spill_dir = std::string(spill_dir);
  }
  if (effective_ctx.parallel_executor == nullptr) {
    effective_ctx.parallel_executor = parallel_executor;
  }
  if (effective_ctx.olap_gate == nullptr) {
    effective_ctx.olap_gate = olap_gate;
  }
  // Thread the session's active `lock_timeout`, `work_mem`,
  // `max_parallel_workers_per_gather`, `enable_runtime_filter`,
  // `enable_spill_compression`, and AQE GUCs into execution operators and
  // pipelines.
  effective_ctx.lock_timeout_ms = lock_timeout_ms;
  effective_ctx.work_mem_bytes = work_mem_bytes;
  effective_ctx.max_parallel_workers = max_parallel_workers;
  effective_ctx.enable_runtime_filter = enable_runtime_filter;
  effective_ctx.enable_aqe = enable_aqe;
  effective_ctx.enable_spill_compression = enable_spill_compression;
  effective_ctx.min_parallel_rows = min_parallel_rows;
  effective_ctx.enable_hashjoin = enable_hashjoin;
  effective_ctx.enable_seqscan = enable_seqscan;
  return effective_ctx;
}

// Computes the transitive closure of views depending on `seed_views` (including
// `seed_views` themselves) ordered in reverse topological order (dependent
// outer views strictly before the inner views they reference) so cascading
// drops never violate `Catalog::DropViewInTxn`'s defense-in-depth `RESTRICT`
// check. Defined in `session_ddl.cpp`.
[[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
CollectTransitiveDependentViewsReverseTopo(
    const Catalog& catalog,
    std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views);

// Target per-hop wire batch limits between `WorkerPool` and Asio `async_write`:
// bounds server RAM per connection while amortizing coroutine/pool switches.
inline constexpr size_t kWireStreamBatchMaxRows = 4096;
inline constexpr size_t kWireStreamBatchTargetBytes = 64u * 1024u;

}  // namespace session_detail

// -----------------------------------------------------------------------------
// Private Streaming Execution State Definitions (shared across session*.cpp)
// -----------------------------------------------------------------------------

struct Session::PreparedExecutionPlan {
  std::shared_ptr<const PhysicalPlanNode> physical_plan;
  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
};

// Live incremental execution state for a streamable `SELECT` or
// `DML ... RETURNING` query (shared by suspended Extended Query `Portal`s and
// active Simple Query wire streams).
//
// Strict Member Declaration Order (Reverse-Order Destruction Safety):
//   `plan_keepalive`, `bound_params_keepalive`, and `owned_txn` are declared
//   STRICTLY BEFORE `executor` and `current_chunk` so C++ teardown always
//   closes and destroys `executor`'s `TxnIterator`s before releasing `owned_txn`
//   or `plan_keepalive`. Always heap-allocate via `std::make_unique` and
//   populate `bound_params_keepalive` BEFORE taking `&bound_params_keepalive`
//   for `ExecContext::params`.
struct Session::StreamingQueryState {
  std::shared_ptr<const PhysicalPlanNode> plan_keepalive;
  std::vector<Value> bound_params_keepalive;
  std::unique_ptr<Transaction> owned_txn;

  Transaction* txn = nullptr;
  bool is_idle_autocommit = false;

  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
  std::vector<ColumnSchema> columns;

  std::unique_ptr<PipelineExecutor> executor;
  DataChunk current_chunk;
  size_t chunk_cursor = 0;
  bool stream_exhausted = false;
  bool finalized = false;

  uint64_t total_rows_emitted = 0;
  std::string sql;
  std::chrono::steady_clock::time_point started_at{};
};

// Multi-statement Simple Query streaming cursor owned by `Session` while
// `PgConnection::Handle(SimpleQueryMsg)` drains statements and row batches.
struct Session::SimpleQueryStream {
  std::string sql;
  std::vector<std::unique_ptr<ast::Statement>> stmts;
  size_t next_idx = 0;
  std::chrono::steady_clock::time_point batch_started_at{};
  std::chrono::steady_clock::time_point stmt_started_at{};
  bool stmt_activity_armed = false;
  std::unique_ptr<StreamingQueryState> active_stmt;
};

}  // namespace rocksql
