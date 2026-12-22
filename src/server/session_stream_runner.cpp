// =============================================================================
// server/session_stream_runner.cpp — Streaming Query & Simple Query Runner
// =============================================================================
//
// Implements `QueryStreamRunner`:
//   - Shared pull-based streaming execution engine (`OpenStreamingQuery`,
//     `PullStreamingBatch`, `FinishStreamingState`, `AbortStreamingState`,
//     `DrainStreamingStateToChunks`) used by both Simple Query batch streaming
//     (`PgConnection`) and suspended Extended Query `Portal`s.
//   - Protocol-agnostic Simple Query streaming (`ExecuteSimpleQueryFirstStep`,
//     `BeginSimpleQueryStream`, `StartNextSimpleStatement`,
//     `FetchNextSimpleBatch`, `AbortSimpleQueryStream`,
//     `ActiveStreamWorkloadTier`, `FinalizeSimpleStreamCopyLifecycle`).
//   - Shared `session_detail` chunk-builder/boxing helpers and
//     `session_detail::StreamWorkloadTier`.
// =============================================================================

#include "server/session_stream_runner.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/vector/chunk_utils.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "execution/point_executor.hpp"
#include "execution/tuple_utils.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/kv_direct_planner.hpp"
#include "server/session.hpp"
#include "server/session_internal.hpp"
#include "txn/txn.hpp"

namespace rocksql {

QueryStreamRunner::QueryStreamRunner(Session* session) noexcept
    : session_(session) {}

QueryStreamRunner::~QueryStreamRunner() = default;

// =============================================================================
// Shared Streaming Execution Core
// =============================================================================

Result<std::unique_ptr<StreamingQueryState>>
QueryStreamRunner::OpenStreamingQuery(
    const ast::Statement& stmt, std::string_view sql,
    const std::vector<LogicalType>* param_type_hints,
    const std::vector<Value>* bound_params, PlanCacheState* plan_cache,
    bool* out_streamable, QueryResult* out_non_streaming,
    PointDirectSink* point_direct) {
  Session* const s = session_;
  *out_streamable = false;

  const bool candidate_kind = (stmt.kind == ast::StmtKind::SELECT ||
                               stmt.kind == ast::StmtKind::INSERT ||
                               stmt.kind == ast::StmtKind::UPDATE ||
                               stmt.kind == ast::StmtKind::DELETE);

  if (s->txn_state() == Session::TxnState::FAILED_TXN || !candidate_kind) {
    ExecContext exec_ctx = s->BuildExecContext();
    exec_ctx.config.params = bound_params;

    auto res = s->ExecuteStatement(stmt, param_type_hints, &exec_ctx,
                                   plan_cache, /*materialize_rows=*/false);
    if (!res.ok()) {
      return res.status();
    }
    if (out_non_streaming != nullptr) {
      *out_non_streaming = std::move(res).value();
    }
    return std::unique_ptr<StreamingQueryState>{};
  }

  Catalog* catalog = s->db_->catalog();

  const bool is_idle = (s->txn_state() == Session::TxnState::IDLE);

  // Drain any other suspended portals BEFORE acquiring MDL / `BeginStatement`
  // so `active_iterators_ == 0` and no same-session locks conflict.
  if (is_idle) {
    if (Status mat_st = s->MaterializeSuspendedIdlePortals(); !mat_st.ok()) {
      return mat_st;
    }
  } else {
    if (s->active_txn() == nullptr) {
      s->txn_ctrl_.set_txn_state(Session::TxnState::FAILED_TXN);
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }
    if (Status mat_st = s->MaterializeSuspendedInTxnPortals(); !mat_st.ok()) {
      return mat_st;
    }
  }

  auto scope_res =
      TxnStatementScope::BeginForStatement(s, stmt,
                                           TxnScopeOptions{
                                               .is_ddl = false,
                                               .allow_lock_free_admin = is_idle,
                                               .check_read_only = true,
                                               .plan_cache = plan_cache,
                                           });
  if (!scope_res.ok()) {
    return scope_res.status();
  }
  TxnStatementScope scope = std::move(scope_res).value();

  ExecContext temp_ctx = s->BuildExecContext();
  temp_ctx.config.params = bound_params;

  auto prepared_res = s->PreparePlanForExecution(
      stmt, scope.txn(), param_type_hints, &temp_ctx, plan_cache);
  if (!prepared_res.ok()) {
    return scope.Fail(prepared_res.status());
  }
  PreparedExecutionPlan prepared = std::move(prepared_res).value();

  // Zero-pipeline point `SELECT` fast path: execute directly against
  // `Transaction::Get`, commit the statement/autocommit scope BEFORE emitting
  // wire frames (preserving atomic error deferral on `40001` commit failures),
  // and emit directly via `ConsumeSingleRow` + `OnCommandComplete` with zero
  // `PipelineExecutor`, `StreamingQueryState`, or `DataChunk` allocation.
  if (prepared.point_plan != nullptr) {
    // Reuse the statement-start timestamp captured by
    // `ScopedStatementActivity` / `BeginStreamingStatementActivity`; for
    // autocommit transactions it matches `txn->start_pg_usecs()` exactly.
    const int64_t stmt_start_usecs =
        (s->active_stmt_start_pg_usecs_ != 0) ? s->active_stmt_start_pg_usecs_
        : (scope.is_idle_autocommit() && scope.txn() != nullptr)
            ? scope.txn()->start_pg_usecs()
            : datetime_utils::CurrentUtcPgUsecs();
    temp_ctx.config.txn_start_pg_usecs = (scope.txn() != nullptr)
                                             ? scope.txn()->start_pg_usecs()
                                             : stmt_start_usecs;
    temp_ctx.config.stmt_start_pg_usecs = stmt_start_usecs;
    temp_ctx.config.max_parallel_workers = 0;

    if (s->activity_ != nullptr) {
      s->activity_->SetWorkloadTier("L0_OLTP");
    }

    std::vector<Value> row;
    auto found_res =
        ExecutePointSelect(*prepared.point_plan, scope.txn(), temp_ctx, &row);
    if (!found_res.ok()) {
      return scope.Fail(found_res.status());
    }

    if (Status commit_st = scope.Commit(); !commit_st.ok()) {
      return commit_st;
    }

    const bool found = found_res.value();
    const std::string tag = found ? "SELECT 1" : "SELECT 0";

    if (point_direct != nullptr && point_direct->sink != nullptr) {
      if (found) {
        point_direct->sink->ConsumeSingleRow(
            row, s->config_.effective().timezone_spec.get());
      }
      point_direct->sink->OnCommandComplete(tag);
      if (point_direct->rows_fetched_out != nullptr) {
        *point_direct->rows_fetched_out = found ? 1u : 0u;
      }
      if (point_direct->expected_columns != nullptr &&
          *point_direct->expected_columns ==
              prepared.point_plan->output_schema) {
        point_direct->columns_matched = true;
      } else if (point_direct->columns_out != nullptr) {
        *point_direct->columns_out = prepared.point_plan->output_schema;
      }
      if (point_direct->command_tag_out != nullptr) {
        *point_direct->command_tag_out = tag;
      }
      point_direct->executed = true;
      *out_streamable = false;
      return std::unique_ptr<StreamingQueryState>{};
    }

    // Fallback for standalone `StartNextSimpleStatement()` (statements 2..N of
    // a multi-statement Simple Query script) where the caller supplies a
    // `ResultBatchSink` on the subsequent `FetchNextSimpleBatch()` call.
    auto state = std::make_unique<StreamingQueryState>();
    state->bound_kind = BoundStmtKind::SELECT;
    state->columns = prepared.point_plan->output_schema;
    state->is_point_result = true;
    state->stream_exhausted = true;
    state->finalized = true;
    state->total_rows_emitted = found ? 1u : 0u;
    if (found) {
      state->point_row = std::move(row);
    }
    state->point_command_tag = tag;
    state->sql = std::string(sql);
    *out_streamable = true;
    return state;
  }

  // Plain non-`RETURNING` DML (`INSERT`, `UPDATE`, `DELETE`) — including DML
  // wrapped beneath one or more materialized `PhysicalCteAnchorNode`s —
  // executes directly via `ExecutePhysicalPlanInTxn` with no result rows.
  const PhysicalPlanNode* effective_plan =
      session_detail::UnwrapCteAnchorPlan(prepared.physical_plan.get());
  const bool is_streamable_plan =
      effective_plan == nullptr ||
      (effective_plan->kind != PhysicalPlanKind::INSERT &&
       effective_plan->kind != PhysicalPlanKind::UPDATE &&
       effective_plan->kind != PhysicalPlanKind::DELETE);

  if (!is_streamable_plan) {
    auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
        *prepared.physical_plan, scope.txn(), catalog,
        /*collect_telemetry=*/false, &temp_ctx, nullptr);
    if (!exec_res.ok()) {
      return scope.Fail(exec_res.status());
    }
    std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

    if (Status commit_st = scope.Commit(); !commit_st.ok()) {
      return commit_st;
    }

    QueryResult result;
    result.rows_affected = exec->rows_affected();
    result.command_tag = session_detail::FormatPlanCommandTag(
        prepared.physical_plan.get(), prepared.bound_kind, result.rows_affected,
        /*row_count=*/0);
    if (out_non_streaming != nullptr) {
      *out_non_streaming = std::move(result);
    }
    return std::unique_ptr<StreamingQueryState>{};
  }

  // Heap-allocate `StreamingQueryState` and populate `bound_params_keepalive`
  // STRICTLY BEFORE taking `&state->bound_params_keepalive` for
  // `ExecContext::params`, ensuring pointer stability across all batches.
  auto state = std::make_unique<StreamingQueryState>();
  state->plan_keepalive = std::move(prepared.physical_plan);
  if (bound_params != nullptr) {
    state->bound_params_keepalive = *bound_params;
  }
  state->txn_scope = std::move(scope);
  state->bound_kind = prepared.bound_kind;
  state->columns = state->plan_keepalive->schema;
  state->sql = std::string(sql);

  // Reuse `temp_ctx` directly instead of calling `BuildExecContext` a second
  // time (avoiding duplicate `spill_dir` string copies on every query).
  ExecContext& stream_ctx = temp_ctx;
  stream_ctx.config.params =
      (bound_params != nullptr) ? &state->bound_params_keepalive : nullptr;
  const int64_t stmt_start_usecs =
      (s->active_stmt_start_pg_usecs_ != 0) ? s->active_stmt_start_pg_usecs_
      : (state->txn_scope.is_idle_autocommit() && state->txn() != nullptr)
          ? state->txn()->start_pg_usecs()
          : datetime_utils::CurrentUtcPgUsecs();
  stream_ctx.config.txn_start_pg_usecs = (state->txn() != nullptr)
                                             ? state->txn()->start_pg_usecs()
                                             : stmt_start_usecs;
  stream_ctx.config.stmt_start_pg_usecs = stmt_start_usecs;

  auto exec_res = PipelineBuilder::BuildExecutor(
      *state->plan_keepalive, state->txn(), catalog,
      /*collect_telemetry=*/false, &stream_ctx);
  if (!exec_res.ok()) {
    Status err = exec_res.status();
    AbortStreamingState(state.get(), /*fail_in_txn=*/!is_idle);
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      s->AbortForTermination();
    }
    return err;
  }
  state->executor = std::move(exec_res).value();

  // Execute all prerequisite breaker pipelines (`HashJoin` build, `Sort`,
  // `HashAgg`, `Distinct`, and DML `RETURNING` write stage) up front before
  // streaming the root pipeline chunk-by-chunk.
  if (Status dep_st = state->executor->ExecuteDependencies(); !dep_st.ok()) {
    AbortStreamingState(state.get(), /*fail_in_txn=*/!is_idle);
    if (dep_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      s->AbortForTermination();
    }
    return dep_st;
  }

  *out_streamable = true;
  return state;
}

Result<std::string> QueryStreamRunner::FinishStreamingState(
    StreamingQueryState* state) {
  if (state == nullptr) {
    return std::string{};
  }

  uint64_t dml_affected = 0;
  if (state->executor != nullptr) {
    dml_affected = state->executor->rows_affected();
    state->executor->CloseStream();
  }
  state->current_chunk.Clear();
  state->chunk_cursor = 0;
  state->stream_exhausted = true;
  state->executor.reset();

  std::string command_tag = session_detail::FormatPlanCommandTag(
      /*root=*/nullptr, state->bound_kind, dml_affected,
      state->total_rows_emitted);

  if (state->finalized) {
    return command_tag;
  }

  // Mark finalized BEFORE `txn_scope.Commit()` because an `ADMIN_SHUTDOWN`
  // error inside `Commit()` invokes `AbortForTermination()`, which clears
  // `portals_` and `simple_stream_` and may destroy `*state`.
  state->finalized = true;
  if (Status commit_st = state->txn_scope.Commit(); !commit_st.ok()) {
    return commit_st;
  }
  return command_tag;
}

void QueryStreamRunner::AbortStreamingState(StreamingQueryState* state,
                                            bool fail_in_txn) noexcept {
  if (state == nullptr) {
    return;
  }

  if (state->executor != nullptr) {
    state->executor->CloseStream();
  }
  state->current_chunk.Clear();
  state->chunk_cursor = 0;
  state->stream_exhausted = true;
  state->executor.reset();

  if (!state->finalized) {
    state->finalized = true;
    state->txn_scope.Abort(fail_in_txn);
  }
}

Result<DrainedStreamPayload> QueryStreamRunner::DrainStreamingStateToChunks(
    std::unique_ptr<StreamingQueryState> stream) {
  if (stream == nullptr) {
    return DrainedStreamPayload{};
  }

  Session* const s = session_;
  StreamingQueryState* st = stream.get();

  // Accumulate all remaining rows into local owned, coalesced `DataChunk`s
  // accounted in a local `OperatorMemoryPool` (`work_mem = 0, is_spillable =
  // false`) so:
  //   1. Zero `ExtractChunkRow()` `Value` boxing happens during materialization.
  //   2. A mid-stream error or `AbortForTermination()` automatically destroys
  //      `local_pool` and releases 100% of tracked bytes without stranding
  //      partial rows inside `portal.materialized_chunks`.
  std::vector<ColumnSchema> columns = st->columns;
  std::vector<LogicalType> col_types;
  col_types.reserve(columns.size());
  for (const ColumnSchema& col : columns) {
    col_types.push_back(col.type);
  }

  RootMemoryPool* const root_pool =
      (s->db_ != nullptr) ? s->db_->memory_pool() : nullptr;
  const std::shared_ptr<ExecContext> exec_ctx =
      (st->executor != nullptr) ? st->executor->shared_exec_ctx() : nullptr;
  const MemoryClass portal_mem_class = (exec_ctx != nullptr)
                                           ? exec_ctx->MemoryClassForQuery()
                                           : MemoryClass::OLTP_SHIELDED;
  std::shared_ptr<QueryMemoryPool> local_query_pool =
      (exec_ctx != nullptr) ? exec_ctx->state.query_memory_pool : nullptr;
  if (local_query_pool == nullptr && root_pool != nullptr) {
    local_query_pool =
        std::make_shared<QueryMemoryPool>(root_pool, portal_mem_class);
  }
  auto local_pool =
      (local_query_pool != nullptr)
          ? std::make_unique<OperatorMemoryPool>(local_query_pool,
                                                 /*work_mem_bytes=*/0,
                                                 /*is_spillable=*/false)
          : std::make_unique<OperatorMemoryPool>(root_pool,
                                                 /*work_mem_bytes=*/0,
                                                 /*is_spillable=*/false,
                                                 portal_mem_class);
  std::vector<DataChunk> drained_chunks;
  uint64_t last_chunk_tracked_bytes = 0;

  auto append_slice = [&](const DataChunk& src, size_t start_row,
                          size_t count) -> Status {
    if (count == 0) {
      return Status::Ok();
    }

    if (col_types.empty() && src.column_count() > 0) {
      col_types = src.types();
    }

    // Reserve incoming payload BEFORE mutating `drained_chunks.back()` so a
    // `53200 out_of_memory` rejection leaves `StringHeap`, `ARRAY`
    // `list_child_size`, and cardinality untouched, then reconcile exact bytes.
    if (!drained_chunks.empty() && drained_chunks.back().size() + count <=
                                       drained_chunks.back().capacity()) {
      const uint64_t incoming_est =
          EstimateChunkSlicePayloadBytes(src, start_row, count);
      if (incoming_est > 0 &&
          !local_pool->TryReserveNonSpillable(incoming_est)) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "materialized portal buffer exceeded max_query_memory_bytes");
      }

      AppendChunkRows(&drained_chunks.back(), src, start_row, count);

      const uint64_t new_bytes =
          EstimateChunkMemoryBytes(drained_chunks.back());
      const uint64_t expected_tracked = last_chunk_tracked_bytes + incoming_est;
      if (new_bytes > expected_tracked) {
        local_pool->Reserve(new_bytes - expected_tracked);
      } else if (new_bytes < expected_tracked) {
        local_pool->Release(expected_tracked - new_bytes);
      }
      last_chunk_tracked_bytes = new_bytes;
      return Status::Ok();
    }

    const size_t new_cap = (drained_chunks.empty() && count < 512u)
                               ? count
                               : std::max<size_t>(kStandardVectorSize, count);
    DataChunk owned;
    owned.Initialize(col_types, new_cap);
    AppendChunkRows(&owned, src, start_row, count);

    const uint64_t chunk_bytes = EstimateChunkMemoryBytes(owned);
    if (!local_pool->TryReserveNonSpillable(chunk_bytes)) {
      return Status::Error(
          SqlState::OUT_OF_MEMORY,
          "materialized portal buffer exceeded max_query_memory_bytes");
    }
    last_chunk_tracked_bytes = chunk_bytes;
    drained_chunks.push_back(std::move(owned));
    return Status::Ok();
  };

  // First append any unread residual rows from `current_chunk`.
  if (st->chunk_cursor < st->current_chunk.size()) {
    const size_t rem = st->current_chunk.size() - st->chunk_cursor;
    if (Status app_st = append_slice(st->current_chunk, st->chunk_cursor, rem);
        !app_st.ok()) {
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit());
      stream.reset();
      return app_st;
    }
    st->total_rows_emitted += rem;
    st->chunk_cursor = st->current_chunk.size();
  }
  st->current_chunk.Clear();
  st->chunk_cursor = 0;

  // Drain all remaining chunks from `executor` (runtime MLFQ demotion and
  // cooperative yielding execute transparently inside `PullNextChunk()`).
  while (!st->stream_exhausted && st->executor != nullptr) {
    DataChunk chunk;
    auto pull_res = st->executor->PullNextChunk(&chunk);
    if (!pull_res.ok()) {
      Status err = pull_res.status();
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit());
      stream.reset();
      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        s->AbortForTermination();
      }
      return err;
    }

    if (pull_res.value() == SourceResult::FINISHED) {
      st->stream_exhausted = true;
      break;
    }

    const size_t n = chunk.size();
    if (Status app_st = append_slice(chunk, /*start_row=*/0, n); !app_st.ok()) {
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit());
      stream.reset();
      return app_st;
    }
    st->total_rows_emitted += n;
  }

  auto fin_res = FinishStreamingState(st);
  stream.reset();
  if (!fin_res.ok()) {
    return fin_res.status();
  }

  DrainedStreamPayload payload;
  payload.columns = std::move(columns);
  payload.chunks = std::move(drained_chunks);
  payload.command_tag = std::move(fin_res).value();
  if (!payload.chunks.empty()) {
    payload.query_pool = std::move(local_query_pool);
    payload.pool = std::move(local_pool);
  }
  return payload;
}

// =============================================================================
// Shared Streaming Batch Pull Engine (Simple Query + Extended Query Portals)
// =============================================================================

Result<QueryStreamRunner::StreamPullOutcome>
QueryStreamRunner::PullStreamingBatch(StreamingQueryState* state,
                                      uint32_t max_rows, bool is_portal,
                                      uint64_t* rows_fetched_this_execute,
                                      ResultBatchSink& sink) {
  uint64_t fetched_so_far =
      (rows_fetched_this_execute != nullptr) ? *rows_fetched_this_execute : 0;
  const TimeZoneSpec* const tz =
      session_->config_.effective().timezone_spec.get();

  while (!sink.ShouldYieldBatch() &&
         (max_rows == 0 || fetched_so_far < static_cast<uint64_t>(max_rows))) {
    if (state->chunk_cursor >= state->current_chunk.size()) {
      if (state->stream_exhausted || state->executor == nullptr) {
        state->stream_exhausted = true;
        break;
      }

      auto pull_res = state->executor->PullNextChunk(&state->current_chunk);
      if (!pull_res.ok()) {
        return pull_res.status();
      }

      state->chunk_cursor = 0;
      if (pull_res.value() == SourceResult::FINISHED) {
        state->stream_exhausted = true;
        break;
      }
    }

    const size_t avail = state->current_chunk.size() - state->chunk_cursor;
    size_t limit_rows = std::min(avail, sink.MaxRowsRemaining());
    if (max_rows > 0) {
      const size_t rem_for_exec =
          static_cast<size_t>(static_cast<uint64_t>(max_rows) - fetched_so_far);
      limit_rows = std::min(limit_rows, rem_for_exec);
    }
    if (limit_rows == 0) {
      break;
    }

    sink.ConsumeChunkSlice(state->current_chunk, state->chunk_cursor,
                           limit_rows, tz);
    state->chunk_cursor += limit_rows;
    state->total_rows_emitted += limit_rows;
    fetched_so_far += limit_rows;

    if (state->chunk_cursor >= state->current_chunk.size()) {
      state->current_chunk.Clear();
      state->chunk_cursor = 0;
    }
  }

  if (rows_fetched_this_execute != nullptr) {
    *rows_fetched_this_execute = fetched_so_far;
  }

  const bool hit_max_rows =
      (max_rows > 0 && fetched_so_far >= static_cast<uint64_t>(max_rows));
  const bool at_eof = (state->stream_exhausted &&
                       state->chunk_cursor >= state->current_chunk.size());

  if (!at_eof && !hit_max_rows) {
    return StreamPullOutcome::YIELD_BATCH;
  }

  if (is_portal && hit_max_rows) {
    // 1-chunk lookahead when `max_rows` landed exactly on a chunk boundary so
    // `PortalSuspended` ('s') vs `CommandComplete` ('C') matches exact EOF.
    bool has_more = false;
    if (state->chunk_cursor < state->current_chunk.size()) {
      has_more = true;
    } else if (!state->stream_exhausted && state->executor != nullptr) {
      auto peek_res = state->executor->PullNextChunk(&state->current_chunk);
      if (!peek_res.ok()) {
        return peek_res.status();
      }
      state->chunk_cursor = 0;
      if (peek_res.value() == SourceResult::FINISHED) {
        state->stream_exhausted = true;
        has_more = false;
      } else {
        has_more = (state->current_chunk.size() > 0);
      }
    }

    return has_more ? StreamPullOutcome::PORTAL_SUSPENDED
                    : StreamPullOutcome::STREAM_EOF;
  }

  return StreamPullOutcome::STREAM_EOF;
}

namespace session_detail {

std::vector<DataChunk> BuildSingleColumnTextChunks(
    std::span<const std::string_view> values) {
  if (values.empty()) {
    return {};
  }

  const std::vector<LogicalType> col_types{LogicalType{TypeId::TEXT}};
  std::vector<DataChunk> chunks;
  size_t offset = 0;
  while (offset < values.size()) {
    const size_t batch =
        std::min<size_t>(kStandardVectorSize, values.size() - offset);
    DataChunk chunk;
    chunk.Initialize(col_types, batch);
    for (size_t r = 0; r < batch; ++r) {
      chunk.data(0).SetText(r, values[offset + r]);
    }
    chunk.SetCardinality(batch);
    chunks.push_back(std::move(chunk));
    offset += batch;
  }
  return chunks;
}

std::vector<DataChunk> BuildSingleRowChunks(
    const std::vector<ColumnSchema>& columns, std::span<const Value> row) {
  if (columns.empty() || row.empty()) {
    return {};
  }

  std::vector<LogicalType> col_types;
  col_types.reserve(columns.size());
  for (const ColumnSchema& col : columns) {
    col_types.push_back(col.type);
  }

  DataChunk chunk;
  chunk.Initialize(col_types, /*capacity=*/1);
  const size_t written = std::min(col_types.size(), row.size());
  WriteRowValuesToChunk(row.first(written), &chunk, /*dst_row=*/0,
                        /*dst_col_offset=*/0);
  if (written < col_types.size()) {
    NullPadChunkCols(&chunk, /*dst_row=*/0, /*dst_col_offset=*/written,
                     col_types.size() - written);
  }
  chunk.SetCardinality(1);

  std::vector<DataChunk> chunks;
  chunks.push_back(std::move(chunk));
  return chunks;
}

std::vector<std::vector<Value>> MaterializeChunksToRows(
    const std::vector<ColumnSchema>& columns,
    const std::vector<DataChunk>& chunks) {
  if (chunks.empty()) {
    return {};
  }

  std::vector<LogicalType> col_types;
  col_types.reserve(columns.size());
  for (const ColumnSchema& col : columns) {
    col_types.push_back(col.type);
  }

  size_t total_rows = 0;
  for (const DataChunk& chunk : chunks) {
    total_rows += chunk.size();
  }

  std::vector<std::vector<Value>> rows;
  rows.reserve(total_rows);
  for (const DataChunk& chunk : chunks) {
    const size_t n = chunk.size();
    for (size_t r = 0; r < n; ++r) {
      rows.push_back(ExtractChunkRow(chunk, r, col_types));
    }
  }
  return rows;
}

WorkloadTier StreamWorkloadTier(const StreamingQueryState* state) noexcept {
  if (state != nullptr && state->executor != nullptr) {
    const auto& ctx = state->executor->shared_exec_ctx();
    if (ctx != nullptr && ctx->state.workload_budget != nullptr) {
      return ctx->state.workload_budget->tier();
    }
  }
  return WorkloadTier::L0_OLTP;
}

}  // namespace session_detail

WorkloadTier QueryStreamRunner::ActiveStreamWorkloadTier() const noexcept {
  if (simple_stream_ != nullptr && simple_stream_->active_stmt != nullptr) {
    return session_detail::StreamWorkloadTier(
        simple_stream_->active_stmt.get());
  }
  return session_->extended_reg_.MaxActivePortalWorkloadTier();
}

void QueryStreamRunner::FinalizeSimpleStreamCopyLifecycle(
    bool reset_simple_stream) noexcept {
  if (simple_stream_ == nullptr) {
    return;
  }
  if (simple_stream_->stmt_activity_armed) {
    session_->EndStreamingStatementActivity();
    simple_stream_->stmt_activity_armed = false;
  }
  if (reset_simple_stream ||
      simple_stream_->next_idx >= simple_stream_->stmts.size()) {
    simple_stream_.reset();
  }
}

// =============================================================================
// Protocol-Agnostic Streaming Simple Query API
// =============================================================================

Result<SimpleFirstStepResult> QueryStreamRunner::ExecuteSimpleQueryFirstStep(
    std::string_view sql, ResultBatchSink& first_batch_sink) {
  if (Status begin_st = BeginSimpleQueryStream(sql); !begin_st.ok()) {
    return begin_st;
  }

  StreamBatchStatus direct_point_status;
  auto start_res =
      StartNextSimpleStatementInternal(&first_batch_sink, &direct_point_status);
  if (!start_res.ok()) {
    return start_res.status();
  }

  SimpleStatementStart start = std::move(start_res).value();
  SimpleFirstStepResult out;
  out.done = start.done;
  out.empty_query = start.empty_query;
  out.is_streaming = start.is_streaming;
  out.has_more_statements = start.has_more_statements;
  out.copy_start = start.copy_start;
  out.columns = std::move(start.columns);
  out.non_streaming_result = std::move(start.non_streaming_result);

  if (out.copy_start.mode != copy::CopyProtocolMode::NONE) {
    return out;
  }

  if (direct_point_status.finished) {
    out.first_batch = direct_point_status;
    return out;
  }

  // For streamable `SELECT` / `DML RETURNING`, pull and push the first bounded
  // batch into `first_batch_sink` inside the exact same `CooperativeScheduler`
  // hop. Any immediate error (`SELECT 1 / 0`) propagates out BEFORE
  // `PgConnection` writes `'T'`, preserving wire error deferral identically.
  if (out.is_streaming) {
    auto batch_res = FetchNextSimpleBatch(first_batch_sink);
    if (!batch_res.ok()) {
      return batch_res.status();
    }
    out.first_batch = batch_res.value();
  }

  return out;
}

Status QueryStreamRunner::BeginSimpleQueryStream(std::string_view sql) {
  Session* const s = session_;
  AbortSimpleQueryStream();

  s->active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(s->MakeLogContext(
      s->active_query_id_, WorkloadTierName(WorkloadTier::L0_OLTP)));

  if (s->db_ == nullptr || s->db_->catalog() == nullptr ||
      s->db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::BeginSimpleQueryStream called on uninitialized Database");
  }

  s->last_txn_id_ = s->active_txn_id();

  if (Status alive_st = s->CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    s->LogQueryError("simple", sql, s->last_txn_id_, alive_st, 0.0);
    return alive_st;
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = s->HandleParseError(parsed_res.status());
    if (s->activity_) {
      s->activity_->UpdateStateAndQuery(s->IdleStateName(), sql,
                                        /*update_query_start=*/true);
    }
    s->RefreshIdleInTxnTimer();
    s->LogQueryError("simple", sql, s->last_txn_id_, err, 0.0);
    return err;
  }

  auto stream = std::make_unique<SimpleQueryStream>();
  stream->sql = std::string(sql);
  stream->stmts = std::move(parsed_res).value();
  stream->next_idx = 0;

  if (stream->stmts.empty()) {
    s->RefreshIdleInTxnTimer();
  }

  simple_stream_ = std::move(stream);
  return Status::Ok();
}

Result<SimpleStatementStart> QueryStreamRunner::StartNextSimpleStatement() {
  return StartNextSimpleStatementInternal(/*direct_point_sink=*/nullptr,
                                          /*direct_point_status=*/nullptr);
}

Result<SimpleStatementStart>
QueryStreamRunner::StartNextSimpleStatementInternal(
    ResultBatchSink* direct_point_sink,
    StreamBatchStatus* direct_point_status) {
  Session* const s = session_;
  ScopedLogContext log_ctx_guard(s->MakeLogContext(
      s->active_query_id_, WorkloadTierName(ActiveStreamWorkloadTier())));

  if (simple_stream_ == nullptr) {
    return SimpleStatementStart{.done = true};
  }

  SimpleQueryStream& sq = *simple_stream_;
  if (sq.stmts.empty()) {
    simple_stream_.reset();
    return SimpleStatementStart{.done = true, .empty_query = true};
  }

  if (sq.next_idx >= sq.stmts.size()) {
    simple_stream_.reset();
    return SimpleStatementStart{.done = true};
  }

  // Copy `sql` locally BEFORE any helper that may call `AbortForTermination()`
  // (which runs `AbortSimpleQueryStream()` and frees `*simple_stream_`),
  // preventing heap-use-after-free in error logging.
  const std::string sql = sq.sql;

  if (s->activity_ && s->activity_->IsTerminated()) {
    s->AbortForTermination();
    Status err =
        Status::Error(SqlState::ADMIN_SHUTDOWN,
                      "terminating connection due to administrator command");
    s->LogQueryError("simple", sql, s->last_txn_id_, err, 0.0);
    simple_stream_.reset();
    return err;
  }

  const ast::Statement* stmt_ptr = sq.stmts[sq.next_idx].get();
  ++sq.next_idx;
  const auto stmt_started_at = s->NeedsQueryCompleteTiming()
                                   ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
  sq.stmt_started_at = stmt_started_at;

  s->BeginStreamingStatementActivity(sql);
  sq.stmt_activity_armed = true;

  auto elapsed_ms = [&stmt_started_at]() {
    if (stmt_started_at == std::chrono::steady_clock::time_point{}) {
      return 0.0;
    }
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - stmt_started_at)
        .count();
  };

  auto fail_stmt = [&](Status err) -> Status {
    s->LogQueryError("simple", sql, s->last_txn_id_, err, elapsed_ms());
    FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/true);
    return err;
  };

  if (stmt_ptr == nullptr) {
    return fail_stmt(s->FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::StartNextSimpleStatement encountered null AST")));
  }

  // Wire `COPY ... FROM STDIN` / `COPY ... TO STDOUT`: open a streaming
  // `CopyInSession` or `CopyOutSession` and return `copy_start` so
  // `PgConnection` enters the PostgreSQL v3 COPY sub-protocol loop without
  // tearing down remaining multi-statement scripts in `simple_stream_`.
  if (stmt_ptr->kind == ast::StmtKind::COPY) {
    const auto& copy_stmt = static_cast<const ast::CopyStmt&>(*stmt_ptr);
    if (!copy_stmt.filename.has_value()) {
      const auto copy_started_at =
          (stmt_started_at != std::chrono::steady_clock::time_point{})
              ? stmt_started_at
              : std::chrono::steady_clock::now();
      auto start_res = s->copy_coord_.StartWireCopy(
          s, copy_stmt, sql, /*from_simple_stream=*/true,
          /*portal_name=*/"", copy_started_at);
      if (!start_res.ok()) {
        return fail_stmt(start_res.status());
      }

      SimpleStatementStart out;
      out.copy_start = start_res.value();
      out.has_more_statements =
          (simple_stream_ != nullptr &&
           simple_stream_->next_idx < simple_stream_->stmts.size());
      return out;
    }
  }

  // Zero-txn, zero-catalog, zero-pipeline post-parse KV direct path for Simple
  // Query (`SELECT rocksql_kv_<op>(...)`), reusing the exact same AST compiler
  // as Extended Protocol.
  if (s->txn_state() != Session::TxnState::FAILED_TXN &&
      direct_point_sink != nullptr && stmt_ptr->kind == ast::StmtKind::SELECT) {
    if (auto kv_plan = TryCompileKvDirectPlan(*stmt_ptr, {});
        kv_plan != nullptr && kv_plan->param_types.empty()) {
      if (s->activity_ != nullptr) {
        if (Status cancel_st = s->activity_->CheckCancelled();
            !cancel_st.ok()) {
          return fail_stmt(s->FailInTxn(std::move(cancel_st)));
        }
      }

      const bool is_read_only =
          (s->active_txn() != nullptr)
              ? (s->active_txn()->access_mode() == AccessMode::READ_ONLY)
              : (s->config_.default_txn_chars().access_mode ==
                 AccessMode::READ_ONLY);

      auto kv_res =
          ExecuteKvDirectPlan(*kv_plan, {}, s->db_->kv(), is_read_only,
                              s->config_.effective().kv_sync_wal);
      if (!kv_res.ok()) {
        return fail_stmt(s->FailInTxn(std::move(kv_res.status())));
      }

      std::vector<Value> row;
      row.push_back(std::move(kv_res).value());
      direct_point_sink->ConsumeSingleRow(
          row, s->config_.effective().timezone_spec.get());
      direct_point_sink->OnCommandComplete("SELECT 1");

      if (s->NeedsQueryCompleteTiming()) {
        const double ms = elapsed_ms();
        if (s->ShouldLogQueryComplete(ms)) {
          s->LogQueryComplete("simple", sql, s->last_txn_id_, "SELECT 1", 1u,
                              ms);
        }
      }
      const bool more_stmts =
          (simple_stream_ != nullptr &&
           simple_stream_->next_idx < simple_stream_->stmts.size());
      FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/false);

      if (direct_point_status != nullptr) {
        direct_point_status->finished = true;
      }

      SimpleStatementStart out;
      out.is_streaming = true;
      out.has_more_statements = more_stmts;
      out.columns = {kv_plan->output_column};
      return out;
    }
  }

  bool is_streamable = false;
  QueryResult non_streaming;
  uint64_t point_rows = 0;
  std::vector<ColumnSchema> point_cols;
  std::string point_tag;
  PointDirectSink point_direct{
      .sink = direct_point_sink,
      .rows_fetched_out = &point_rows,
      .columns_out = &point_cols,
      .command_tag_out = &point_tag,
      .executed = false,
  };
  auto open_res = OpenStreamingQuery(
      *stmt_ptr, sql, /*param_type_hints=*/nullptr,
      /*bound_params=*/nullptr, /*plan_cache=*/nullptr, &is_streamable,
      &non_streaming, (direct_point_sink != nullptr) ? &point_direct : nullptr);
  if (!open_res.ok()) {
    return fail_stmt(open_res.status());
  }

  if (point_direct.executed) {
    if (s->NeedsQueryCompleteTiming()) {
      const double ms = elapsed_ms();
      if (s->ShouldLogQueryComplete(ms)) {
        s->LogQueryComplete("simple", sql, s->last_txn_id_, point_tag,
                            point_rows, ms);
      }
    }
    const bool more_stmts =
        (simple_stream_ != nullptr &&
         simple_stream_->next_idx < simple_stream_->stmts.size());
    FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/false);

    if (direct_point_status != nullptr) {
      direct_point_status->finished = true;
    }

    SimpleStatementStart out;
    out.is_streaming = true;
    out.has_more_statements = more_stmts;
    out.columns = std::move(point_cols);
    return out;
  }

  if (!is_streamable) {
    if (s->NeedsQueryCompleteTiming()) {
      const double ms = elapsed_ms();
      if (s->ShouldLogQueryComplete(ms)) {
        const uint64_t n = non_streaming.TotalRowCount();
        const uint64_t rows = (n > 0) ? n : non_streaming.rows_affected;
        s->LogQueryComplete("simple", sql, s->last_txn_id_,
                            non_streaming.command_tag, rows, ms);
      }
    }
    const bool more_stmts =
        (simple_stream_ != nullptr &&
         simple_stream_->next_idx < simple_stream_->stmts.size());
    FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/false);

    SimpleStatementStart out;
    out.is_streaming = false;
    out.has_more_statements = more_stmts;
    out.non_streaming_result = std::move(non_streaming);
    return out;
  }

  if (simple_stream_ == nullptr) {
    return Status::Error(SqlState::ADMIN_SHUTDOWN,
                         "terminating connection due to administrator command");
  }

  simple_stream_->active_stmt = std::move(open_res).value();

  SimpleStatementStart out;
  out.is_streaming = true;
  out.has_more_statements =
      (simple_stream_->next_idx < simple_stream_->stmts.size());
  out.columns = simple_stream_->active_stmt->columns;
  return out;
}

Result<StreamBatchStatus> QueryStreamRunner::FetchNextSimpleBatch(
    ResultBatchSink& sink) {
  Session* const s = session_;
  ScopedLogContext log_ctx_guard(s->MakeLogContext(
      s->active_query_id_, WorkloadTierName(ActiveStreamWorkloadTier())));

  if (simple_stream_ == nullptr || simple_stream_->active_stmt == nullptr) {
    return StreamBatchStatus{.finished = true};
  }

  SimpleQueryStream& sq = *simple_stream_;
  StreamingQueryState* st = sq.active_stmt.get();

  // Copy `sql` and `stmt_started_at` locally so error paths remain memory-safe
  // even when `AbortForTermination()` destroys `simple_stream_`.
  const std::string sql = sq.sql;
  const auto stmt_started_at = sq.stmt_started_at;

  auto elapsed_ms = [&stmt_started_at]() {
    if (stmt_started_at == std::chrono::steady_clock::time_point{}) {
      return 0.0;
    }
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - stmt_started_at)
        .count();
  };

  auto fail_stream = [&](Status err) -> Status {
    std::unique_ptr<StreamingQueryState> owned_st = std::move(sq.active_stmt);
    AbortStreamingState(owned_st.get(),
                        /*fail_in_txn=*/!owned_st->is_idle_autocommit());
    owned_st.reset();
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      s->AbortForTermination();
    }
    s->LogQueryError("simple", sql, s->last_txn_id_, err, elapsed_ms());
    FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/true);
    return err;
  };

  if (st->is_point_result) {
    const TimeZoneSpec* const tz = s->config_.effective().timezone_spec.get();
    const uint64_t total_rows = st->total_rows_emitted;
    const std::string tag = st->point_command_tag;
    if (st->point_row.has_value()) {
      sink.ConsumeSingleRow(*st->point_row, tz);
    }
    sq.active_stmt.reset();
    sink.OnCommandComplete(tag);

    if (s->NeedsQueryCompleteTiming()) {
      const double ms = elapsed_ms();
      if (s->ShouldLogQueryComplete(ms)) {
        s->LogQueryComplete("simple", sql, s->last_txn_id_, tag, total_rows,
                            ms);
      }
    }
    FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/false);
    return StreamBatchStatus{.finished = true};
  }

  uint64_t batch_rows = 0;
  auto pull_res = PullStreamingBatch(st, /*max_rows=*/0, /*is_portal=*/false,
                                     &batch_rows, sink);
  if (!pull_res.ok()) {
    return fail_stream(pull_res.status());
  }

  if (pull_res.value() == StreamPullOutcome::YIELD_BATCH) {
    return StreamBatchStatus{.finished = false};
  }

  const uint64_t total_rows = st->total_rows_emitted;
  std::unique_ptr<StreamingQueryState> owned_st = std::move(sq.active_stmt);
  auto fin_res = FinishStreamingState(owned_st.get());
  owned_st.reset();
  if (!fin_res.ok()) {
    Status err = fin_res.status();
    s->LogQueryError("simple", sql, s->last_txn_id_, err, elapsed_ms());
    FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/true);
    return err;
  }

  const std::string tag = std::move(fin_res).value();
  sink.OnCommandComplete(tag);

  if (s->NeedsQueryCompleteTiming()) {
    const double ms = elapsed_ms();
    if (s->ShouldLogQueryComplete(ms)) {
      s->LogQueryComplete("simple", sql, s->last_txn_id_, tag, total_rows, ms);
    }
  }
  FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/false);

  return StreamBatchStatus{.finished = true};
}

void QueryStreamRunner::AbortSimpleQueryStream() noexcept {
  if (session_->copy_coord_.HasActiveSimpleCopy()) {
    session_->copy_coord_.AbortActiveCopy(session_, /*fail_in_txn=*/false);
  }
  if (simple_stream_ == nullptr) {
    return;
  }

  if (simple_stream_->active_stmt != nullptr) {
    AbortStreamingState(simple_stream_->active_stmt.get(),
                        /*fail_in_txn=*/false);
    simple_stream_->active_stmt.reset();
  }
  FinalizeSimpleStreamCopyLifecycle(/*reset_simple_stream=*/true);
}

}  // namespace rocksql
