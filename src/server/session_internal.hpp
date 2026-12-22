#pragma once

// =============================================================================
// server/session_internal.hpp — Private Session Execution & Formatting Helpers
// =============================================================================
//
// Declares internal helpers shared strictly across the `Session` implementation
// translation units in `src/server/`:
//   - `session.cpp`              (thin facade, activity wrappers, query exec)
//   - `session_txn.cpp`          (explicit txn, MDL, savepoints, timeouts)
//   - `session_extended_state.cpp` (PostgreSQL v3 Extended Query & plan LRU)
//   - `session_stream_runner.cpp`  (streaming query core & Simple Query stream)
//   - `guc_registry.cpp`         (table-driven GUC registry)
//   - `metadata_lock_planner.cpp`(statement & closure MDL acquisition)
//   - `plan_cache_manager.cpp`   (Generic/Custom/PSP plan caching)
//   - `session_utility.cpp`      (DDL bridges, ANALYZE, EXPLAIN)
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
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "parser/ast.hpp"
#include "plan/inline_index_spec.hpp"
#include "plan/physical_plan.hpp"
#include "server/session.hpp"
#include "server/txn_statement_scope.hpp"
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
[[nodiscard]] Result<std::unique_ptr<PipelineExecutor>>
ExecutePhysicalPlanInTxn(const PhysicalPlanNode& physical_plan,
                         Transaction* txn, Catalog* catalog,
                         bool collect_telemetry, const ExecContext* exec_ctx,
                         double* out_elapsed_ms, bool discard_results = false);

// Unwraps leading `PhysicalCteAnchorNode`s to inspect the true consumer plan
// node (e.g., `WITH ... INSERT/UPDATE/DELETE` wraps its DML sink beneath one
// or more `CTE_ANCHOR` nodes).
[[nodiscard]] const PhysicalPlanNode* UnwrapCteAnchorPlan(
    const PhysicalPlanNode* plan) noexcept;

// Formats the PostgreSQL command tag (`INSERT 0 N`, `UPDATE N`, `DELETE N`,
// `SELECT N`) consistently across materialized and streaming execution paths.
[[nodiscard]] std::string FormatPlanCommandTag(const PhysicalPlanNode* root,
                                               BoundStmtKind bound_kind,
                                               uint64_t rows_affected,
                                               uint64_t row_count);

// Builds owned single-column `TEXT` `DataChunk`s (chunked at
// `kStandardVectorSize`) for non-pipeline utility results (`SHOW`, `EXPLAIN`).
[[nodiscard]] std::vector<DataChunk> BuildSingleColumnTextChunks(
    std::span<const std::string_view> values);

// Builds a single 1-row owned `DataChunk` matching `columns` for single-row
// non-pipeline fast paths (`PointPlan`, `KvDirectPlan`). Returns an empty
// vector when `columns` or `row` is empty.
[[nodiscard]] std::vector<DataChunk> BuildSingleRowChunks(
    const std::vector<ColumnSchema>& columns, std::span<const Value> row);

// Boxes owned columnar `DataChunk`s into legacy row-major `Value` tuples for
// embedded `Session::Execute()` compatibility.
[[nodiscard]] std::vector<std::vector<Value>> MaterializeChunksToRows(
    const std::vector<ColumnSchema>& columns,
    const std::vector<DataChunk>& chunks);

// Returns the live runtime MLFQ `WorkloadTier` of an open streaming query state
// (defaults to `WorkloadTier::L0_OLTP` if null or uninitialized).
[[nodiscard]] WorkloadTier StreamWorkloadTier(
    const StreamingQueryState* state) noexcept;

// Pre-compiles expression-key and partial-index predicates for `table` into
// binder-free `CompiledAnalyzeIndexSpec` entries so both manual `ANALYZE` and
// background `AUTO-ANALYZE` populate `TableStats::index_stats` without
// introducing `parser/`/`binder/`/`optimizer/` dependencies in
// `src/execution/stats/`.
[[nodiscard]] Result<std::vector<CompiledAnalyzeIndexSpec>>
CompileAnalyzeIndexSpecs(const TableCatalogEntry& table,
                         const CatalogView& catalog);

}  // namespace session_detail

// -----------------------------------------------------------------------------
// Private Streaming Execution State Definitions (shared across session*.cpp)
// -----------------------------------------------------------------------------

// Live incremental execution state for a streamable `SELECT` or
// `DML ... RETURNING` query (shared by suspended Extended Query `Portal`s and
// active Simple Query wire streams).
//
// Strict Member Declaration Order (Reverse-Order Destruction Safety):
//   `plan_keepalive`, `bound_params_keepalive`, and `txn_scope` are declared
//   STRICTLY BEFORE `executor` and `current_chunk` so C++ teardown always
//   closes and destroys `executor`'s `TxnIterator`s before `txn_scope`
//   commits/aborts the owning `Transaction` or releases `plan_keepalive`.
//   Always heap-allocate via `std::make_unique` and populate
//   `bound_params_keepalive` BEFORE taking `&bound_params_keepalive` for
//   `ExecContext::params`.
// Optional direct-emission target passed into `Session::OpenStreamingQuery`
// from `ExecuteSimpleQueryFirstStep` and `ExecutePortalWithSink` so zero-
// pipeline `PointPlan` queries execute directly against `Transaction::Get`
// and emit into `sink` without allocating a `StreamingQueryState`,
// `PipelineExecutor`, or `DataChunk`.
struct PointDirectSink {
  ResultBatchSink* sink = nullptr;
  uint64_t* rows_fetched_out = nullptr;
  // Optional expected output schema from the caller's immutable prepared
  // metadata; when non-null and equal to `point_plan->output_schema`, sets
  // `columns_matched = true` and skips copying `output_schema` into
  // `columns_out`.
  const std::vector<ColumnSchema>* expected_columns = nullptr;
  std::vector<ColumnSchema>* columns_out = nullptr;
  std::string* command_tag_out = nullptr;
  bool columns_matched = false;
  bool executed = false;
};

struct StreamingQueryState {
  std::shared_ptr<const PhysicalPlanNode> plan_keepalive;
  std::vector<Value> bound_params_keepalive;
  TxnStatementScope txn_scope;

  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
  std::vector<ColumnSchema> columns;

  std::unique_ptr<PipelineExecutor> executor;
  DataChunk current_chunk;
  size_t chunk_cursor = 0;
  bool stream_exhausted = false;
  bool finalized = false;

  uint64_t total_rows_emitted = 0;
  bool is_point_result = false;
  std::optional<std::vector<Value>> point_row;
  std::string point_command_tag;
  std::string sql;
  std::chrono::steady_clock::time_point started_at;

  [[nodiscard]] Transaction* txn() const noexcept { return txn_scope.txn(); }
  [[nodiscard]] bool is_idle_autocommit() const noexcept {
    return txn_scope.is_idle_autocommit();
  }
};

// Materialized payload returned by `DrainStreamingStateToChunks` when a
// suspended streaming portal must drain remaining rows before releasing its
// underlying `Transaction` / `TxnIterator`s.
struct DrainedStreamPayload {
  std::vector<ColumnSchema> columns;
  std::vector<DataChunk> chunks;
  std::string command_tag;
  std::shared_ptr<QueryMemoryPool> query_pool;
  std::unique_ptr<OperatorMemoryPool> pool;
};

// Multi-statement Simple Query streaming cursor owned by `Session` while
// `PgConnection::Handle(SimpleQueryMsg)` drains statements and row batches.
struct SimpleQueryStream {
  std::string sql;
  std::vector<std::unique_ptr<ast::Statement>> stmts;
  size_t next_idx = 0;
  std::chrono::steady_clock::time_point batch_started_at;
  std::chrono::steady_clock::time_point stmt_started_at;
  bool stmt_activity_armed = false;
  std::unique_ptr<StreamingQueryState> active_stmt;
};

}  // namespace rocksql
