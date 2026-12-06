// =============================================================================
// server/session_streaming.cpp — Streaming Query & Portal Lifecycle Helpers
// =============================================================================
//
// Implements incremental pull-based query streaming shared by Extended Query
// suspended `Portal`s and Simple Query wire batch streaming (`PgConnection`):
//   - `CreateStreamingQueryState`, `FinishStreamingState`, `AbortStreamingState`
//   - `CloseOrAbortPortalStream`, `MaterializePortalStream`,
//     `MaterializeSuspendedInTxnPortals`, `MaterializeSuspendedIdlePortals`,
//     `CloseAllStreamingPortals`
//   - `BeginSimpleQueryStream`, `StartNextSimpleStatement`,
//     `FetchNextSimpleWireBatch`, `AbortSimpleQueryStream`
// =============================================================================

#include "server/session.hpp"
#include "server/session_internal.hpp"

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "execution/olap_admission_gate.hpp"
#include "common/logging.hpp"
#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/physical_plan.hpp"
#include "server/database.hpp"
#include "server/wire/wire_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {

// =============================================================================
// Streaming Query & Portal Lifecycle Helpers
// =============================================================================

Result<std::unique_ptr<Session::StreamingQueryState>>
Session::OpenStreamingQuery(const ast::Statement& stmt, std::string_view sql,
                            const std::vector<LogicalType>* param_type_hints,
                            const std::vector<Value>* bound_params,
                            PlanCacheState* plan_cache, bool* out_streamable,
                            QueryResult* out_non_streaming) {
  *out_streamable = false;

  const bool candidate_kind = (stmt.kind == ast::StmtKind::SELECT ||
                               stmt.kind == ast::StmtKind::INSERT ||
                               stmt.kind == ast::StmtKind::UPDATE ||
                               stmt.kind == ast::StmtKind::DELETE);

  if (txn_state_ == TxnState::FAILED_TXN || !candidate_kind) {
    ExecContext exec_ctx = session_detail::BuildEffectiveExecContext(
        nullptr, activity_.get(),
        (db_ != nullptr) ? db_->session_registry() : nullptr,
        gucs_.effective.lock_timeout_ms, &seq_state_,
        (db_ != nullptr) ? db_->memory_manager() : nullptr,
        gucs_.effective.optimizer.work_mem_bytes,
        (db_ != nullptr) ? std::string_view(db_->spill_dir())
                         : std::string_view{},
        (db_ != nullptr) ? db_->parallel_executor() : nullptr,
        gucs_.effective.optimizer.max_parallel_workers,
        gucs_.effective.optimizer.toggles.enable_runtime_filter,
        gucs_.effective.enable_aqe,
        gucs_.effective.optimizer.cost.min_parallel_rows,
        gucs_.effective.optimizer.toggles.enable_hashjoin,
        gucs_.effective.optimizer.toggles.enable_seqscan,
        gucs_.effective.enable_spill_compression,
        (db_ != nullptr) ? db_->olap_gate() : nullptr);
    exec_ctx.params = bound_params;

    auto res = ExecuteStatement(stmt, param_type_hints, &exec_ctx, plan_cache);
    if (!res.ok()) {
      return res.status();
    }
    if (out_non_streaming != nullptr) {
      *out_non_streaming = std::move(res).value();
    }
    return std::unique_ptr<StreamingQueryState>{};
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);

  const bool is_idle = (txn_state_ == TxnState::IDLE);
  std::unique_ptr<Transaction> owned_txn;
  Transaction* txn = nullptr;

  if (is_idle) {
    if (Status mat_st = MaterializeSuspendedIdlePortals(); !mat_st.ok()) {
      return mat_st;
    }

    if (Status ro_st =
            CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
        !ro_st.ok()) {
      return ro_st;
    }

    const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

    const bool lock_free_admin = IsLockFreeAdminSelect(stmt);
    const bool defer_mdl =
        !lock_free_admin &&
        session_default_txn_chars_.isolation_level ==
            IsolationLevel::SERIALIZABLE &&
        session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
        session_default_txn_chars_.deferrable;

    if (lock_free_admin || defer_mdl) {
      if (activity_) {
        if (Status st = activity_->CheckCancelled(); !st.ok()) {
          if (st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            AbortForTermination();
          }
          return st;
        }
      }
    } else {
      if (Status mdl_st = AcquireStatementMdl(owner_id, stmt); !mdl_st.ok()) {
        if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return mdl_st;
      }
    }

    owned_txn = txn_mgr->Begin(
        session_default_txn_chars_.isolation_level,
        session_default_txn_chars_.access_mode,
        session_default_txn_chars_.deferrable, conn_id_, owner_id);
    if (!owned_txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session failed to begin streaming transaction");
    }
    owner_guard.Disarm();
    last_txn_id_ = owned_txn->txn_id();
    txn = owned_txn.get();

    if (!lock_free_admin) {
      if (Status safe_st = EnsureSafeSnapshot(txn); !safe_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return safe_st;
      }

      if (defer_mdl) {
        if (Status mdl_st = AcquireStatementMdl(txn->txn_id(), stmt);
            !mdl_st.ok()) {
          txn_mgr->Abort(owned_txn.get());
          if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            AbortForTermination();
          }
          return mdl_st;
        }
      }
    }
  } else {
    // `IN_TXN`: materialize any other suspended `IN_TXN` portals first so
    // `active_iterators_ == 0` before MDL / `BeginStatement`.
    if (!active_txn_) {
      txn_state_ = TxnState::FAILED_TXN;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    ScopedCatalogTxnView catalog_view(active_txn_.get());

    if (Status mat_st = MaterializeSuspendedInTxnPortals(); !mat_st.ok()) {
      return mat_st;
    }

    if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    if (Status safe_st = EnsureSafeSnapshot(active_txn_.get()); !safe_st.ok()) {
      if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
        return safe_st;
      }
      return FailInTxn(std::move(safe_st));
    }

    if (Status mdl_st = AcquireStatementMdl(active_txn_->txn_id(), stmt);
        !mdl_st.ok()) {
      active_txn_->RollbackStatement();
      if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
        return mdl_st;
      }
      return FailInTxn(std::move(mdl_st));
    }

    active_txn_->MarkQueryExecuted();
    txn_mgr->BeginStatement(active_txn_.get());
    last_txn_id_ = active_txn_->txn_id();
    txn = active_txn_.get();
  }

  ScopedCatalogTxnView catalog_view(is_idle ? nullptr : txn);

  auto fail_setup = [&](Status err) -> Status {
    if (is_idle) {
      txn_mgr->Abort(owned_txn.get());
      owned_txn.reset();
      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      }
      return err;
    }
    txn->RollbackStatement();
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    } else {
      txn_state_ = TxnState::FAILED_TXN;
    }
    return err;
  };

  ExecContext temp_ctx = session_detail::BuildEffectiveExecContext(
      nullptr, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.optimizer.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      gucs_.effective.optimizer.max_parallel_workers,
      gucs_.effective.optimizer.toggles.enable_runtime_filter,
      gucs_.effective.enable_aqe,
      gucs_.effective.optimizer.cost.min_parallel_rows,
      gucs_.effective.optimizer.toggles.enable_hashjoin,
      gucs_.effective.optimizer.toggles.enable_seqscan,
      gucs_.effective.enable_spill_compression,
      (db_ != nullptr) ? db_->olap_gate() : nullptr);
  temp_ctx.params = bound_params;

  auto prepared_res = PreparePlanForExecution(stmt, txn, param_type_hints,
                                              &temp_ctx, plan_cache);
  if (!prepared_res.ok()) {
    return fail_setup(prepared_res.status());
  }
  PreparedExecutionPlan prepared = std::move(prepared_res).value();

  // Plain non-`RETURNING` DML (`INSERT`, `UPDATE`, `DELETE`) — including DML
  // wrapped beneath one or more materialized `PhysicalCteAnchorNode`s —
  // executes directly via `ExecutePhysicalPlanInTxn` with no result rows.
  const PhysicalPlanNode* effective_plan = prepared.physical_plan.get();
  while (effective_plan->kind == PhysicalPlanKind::CTE_ANCHOR &&
         effective_plan->children.size() >= 2 &&
         effective_plan->children[1] != nullptr) {
    effective_plan = effective_plan->children[1].get();
  }

  const bool is_streamable_plan =
      effective_plan->kind != PhysicalPlanKind::INSERT &&
      effective_plan->kind != PhysicalPlanKind::UPDATE &&
      effective_plan->kind != PhysicalPlanKind::DELETE;

  if (!is_streamable_plan) {
    auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
        *prepared.physical_plan, txn, catalog, /*collect_telemetry=*/false,
        &temp_ctx, nullptr);
    if (!exec_res.ok()) {
      return fail_setup(exec_res.status());
    }
    std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

    if (is_idle) {
      if (Status commit_st = txn_mgr->Commit(owned_txn.get());
          !commit_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return commit_st;
      }
      owned_txn.reset();
    }

    QueryResult result;
    const uint64_t affected = exec->rows_affected();
    result.rows_affected = affected;
    if (effective_plan->kind == PhysicalPlanKind::INSERT) {
      result.command_tag = fmt::format("INSERT 0 {}", affected);
    } else if (effective_plan->kind == PhysicalPlanKind::UPDATE) {
      result.command_tag = fmt::format("UPDATE {}", affected);
    } else {
      result.command_tag = fmt::format("DELETE {}", affected);
    }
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
  state->owned_txn = std::move(owned_txn);
  state->txn = txn;
  state->is_idle_autocommit = is_idle;
  state->bound_kind = prepared.bound_kind;
  state->columns = state->plan_keepalive->schema;
  state->sql = std::string(sql);
  state->started_at = std::chrono::steady_clock::now();

  // Reuse `temp_ctx` directly instead of calling `BuildEffectiveExecContext` a
  // second time (avoiding duplicate `spill_dir` string copies on every query).
  ExecContext& stream_ctx = temp_ctx;
  stream_ctx.params =
      (bound_params != nullptr) ? &state->bound_params_keepalive : nullptr;
  const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
  stream_ctx.txn_start_pg_usecs =
      (state->txn != nullptr) ? state->txn->start_pg_usecs() : now_usecs;
  stream_ctx.stmt_start_pg_usecs = now_usecs;

  auto exec_res = PipelineBuilder::BuildExecutor(
      *state->plan_keepalive, state->txn, catalog, /*collect_telemetry=*/false,
      &stream_ctx);
  if (!exec_res.ok()) {
    Status err = exec_res.status();
    AbortStreamingState(state.get(), /*fail_in_txn=*/!is_idle);
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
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
      AbortForTermination();
    }
    return dep_st;
  }

  *out_streamable = true;
  return state;
}

Result<std::string> Session::FinishStreamingState(StreamingQueryState* state) {
  if (state == nullptr) {
    return std::string{};
  }

  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
  ScopedCatalogTxnView catalog_view(
      (state->is_idle_autocommit || state->txn == nullptr) ? nullptr
                                                           : state->txn);

  uint64_t dml_affected = 0;
  if (state->executor != nullptr) {
    dml_affected = state->executor->rows_affected();
    state->executor->CloseStream();
  }
  state->current_chunk.Clear();
  state->chunk_cursor = 0;
  state->stream_exhausted = true;
  state->executor.reset();

  std::string command_tag;
  if (state->bound_kind == BoundStmtKind::INSERT) {
    command_tag = fmt::format("INSERT 0 {}", dml_affected);
  } else if (state->bound_kind == BoundStmtKind::UPDATE) {
    command_tag = fmt::format("UPDATE {}", dml_affected);
  } else if (state->bound_kind == BoundStmtKind::DELETE) {
    command_tag = fmt::format("DELETE {}", dml_affected);
  } else {
    command_tag = fmt::format("SELECT {}", state->total_rows_emitted);
  }

  if (state->finalized) {
    return command_tag;
  }

  TxnManager* txn_mgr = (db_ != nullptr) ? db_->txn_manager() : nullptr;

  if (state->txn != nullptr) {
    if (Status stmt_st = state->txn->CommitStatement(); !stmt_st.ok()) {
      state->txn->RollbackStatement();
      if (state->is_idle_autocommit && state->owned_txn && txn_mgr != nullptr) {
        txn_mgr->Abort(state->owned_txn.get());
        state->owned_txn.reset();
        state->finalized = true;
        if (stmt_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return stmt_st;
      }

      // Mark finalized BEFORE `AbortForTermination()` because termination
      // clears `portals_` and `simple_stream_`, which may own `state`.
      state->finalized = true;
      if (!state->is_idle_autocommit) {
        if (stmt_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        } else {
          txn_state_ = TxnState::FAILED_TXN;
        }
      }
      return stmt_st;
    }

    if (state->is_idle_autocommit && state->owned_txn && txn_mgr != nullptr) {
      if (Status commit_st = txn_mgr->Commit(state->owned_txn.get());
          !commit_st.ok()) {
        txn_mgr->Abort(state->owned_txn.get());
        state->owned_txn.reset();
        state->finalized = true;
        if (commit_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return commit_st;
      }
      state->owned_txn.reset();
    }
  }

  state->finalized = true;
  return command_tag;
}

void Session::AbortStreamingState(StreamingQueryState* state,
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

  if (!state->finalized && state->txn != nullptr) {
    state->txn->RollbackStatement();
    if (state->is_idle_autocommit && state->owned_txn) {
      if (db_ != nullptr && db_->txn_manager() != nullptr) {
        db_->txn_manager()->Abort(state->owned_txn.get());
      }
      state->owned_txn.reset();
    } else if (!state->is_idle_autocommit && fail_in_txn) {
      txn_state_ = TxnState::FAILED_TXN;
    }
  }

  state->finalized = true;
}

Status Session::CloseOrAbortPortalStream(Portal* portal) {
  if (portal == nullptr || portal->stream == nullptr) {
    return Status::Ok();
  }

  std::unique_ptr<StreamingQueryState> stream = std::move(portal->stream);
  if (!stream->is_idle_autocommit && txn_state_ == TxnState::FAILED_TXN) {
    AbortStreamingState(stream.get(), /*fail_in_txn=*/false);
    return Status::Ok();
  }

  auto fin_res = FinishStreamingState(stream.get());
  if (!fin_res.ok()) {
    return fin_res.status();
  }
  return Status::Ok();
}

Status Session::MaterializePortalStream(const std::string& portal_name) {
  auto it = portals_.find(portal_name);
  if (it == portals_.end() || it->second.stream == nullptr) {
    return Status::Ok();
  }

  // Detach ownership of the live stream into a local `unique_ptr` so even if
  // `AbortForTermination()` clears `portals_` mid-cleanup, `stream` remains
  // valid for the duration of teardown and we never dereference a freed Portal.
  std::unique_ptr<StreamingQueryState> stream = std::move(it->second.stream);
  StreamingQueryState* st = stream.get();
  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
  ScopedCatalogTxnView catalog_view(
      (st->is_idle_autocommit || st->txn == nullptr) ? nullptr : st->txn);

  // Accumulate all remaining rows into local owned, coalesced `DataChunk`s
  // accounted in a local `MemoryTracker` (`work_mem = 0`) so:
  //   1. Zero `ExtractChunkRow()` `Value` boxing happens during materialization.
  //   2. A mid-stream error or `AbortForTermination()` automatically destroys
  //      `local_tracker` and releases 100% of tracked bytes without stranding
  //      partial rows inside `portal.materialized_result`.
  std::vector<ColumnSchema> columns = st->columns;
  std::vector<LogicalType> col_types;
  col_types.reserve(columns.size());
  for (const ColumnSchema& col : columns) {
    col_types.push_back(col.type);
  }

  auto local_tracker = std::make_unique<MemoryTracker>(
      db_ != nullptr ? db_->memory_manager() : nullptr, /*work_mem_bytes=*/0,
      (st->executor != nullptr && !st->executor->is_heavy_olap())
          ? MemoryClass::OLTP_SHIELDED
          : MemoryClass::STANDARD);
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
    if (!drained_chunks.empty() &&
        drained_chunks.back().size() + count <=
            drained_chunks.back().capacity()) {
      const uint64_t incoming_est =
          EstimateChunkSlicePayloadBytes(src, start_row, count);
      if (incoming_est > 0 &&
          !local_tracker->TryReserveNonSpillable(incoming_est)) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "materialized portal buffer exceeded max_query_memory_bytes");
      }

      AppendChunkRows(&drained_chunks.back(), src, start_row, count);

      const uint64_t new_bytes = EstimateChunkMemoryBytes(drained_chunks.back());
      const uint64_t expected_tracked =
          last_chunk_tracked_bytes + incoming_est;
      if (new_bytes > expected_tracked) {
        local_tracker->Reserve(new_bytes - expected_tracked);
      } else if (new_bytes < expected_tracked) {
        local_tracker->Release(expected_tracked - new_bytes);
      }
      last_chunk_tracked_bytes = new_bytes;
      return Status::Ok();
    }

    const size_t new_cap =
        (drained_chunks.empty() && count < 512u)
            ? count
            : std::max<size_t>(kStandardVectorSize, count);
    DataChunk owned;
    owned.Initialize(col_types, new_cap);
    AppendChunkRows(&owned, src, start_row, count);

    const uint64_t chunk_bytes = EstimateChunkMemoryBytes(owned);
    if (!local_tracker->TryReserveNonSpillable(chunk_bytes)) {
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
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit);
      stream.reset();
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.failed_status = app_st;
      }
      return app_st;
    }
    st->total_rows_emitted += rem;
    st->chunk_cursor = st->current_chunk.size();
  }
  st->current_chunk.Clear();
  st->chunk_cursor = 0;

  // Drain all remaining chunks from `executor` under one burst-scoped
  // `OlapAdmissionGuard` if this stream is a Heavy OLAP query. Always release
  // the slot BEFORE `AbortStreamingState` / `FinishStreamingState` /
  // `stream.reset()` so neither commit/rollback I/O nor executor teardown runs
  // while holding an analytical concurrency slot.
  OlapAdmissionGuard olap_burst_guard;
  while (!st->stream_exhausted && st->executor != nullptr) {
    if (!olap_burst_guard.holds_slot() && st->executor->is_heavy_olap() &&
        db_ != nullptr && db_->olap_gate() != nullptr) {
      auto guard_res =
          db_->olap_gate()->Acquire(st->executor->shared_exec_ctx());
      if (!guard_res.ok()) {
        Status err = guard_res.status();
        olap_burst_guard.Release();
        AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit);
        stream.reset();
        if (auto live = portals_.find(portal_name); live != portals_.end()) {
          live->second.ResetMaterializedState();
          live->second.failed_status = err;
        }
        return err;
      }
      olap_burst_guard = std::move(guard_res).value();
    }

    DataChunk chunk;
    auto pull_res = st->executor->PullNextChunk(&chunk);
    if (!pull_res.ok()) {
      Status err = pull_res.status();
      olap_burst_guard.Release();
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit);
      stream.reset();

      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else if (auto live = portals_.find(portal_name);
                 live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.failed_status = err;
      }
      return err;
    }

    if (pull_res.value() == SourceResult::FINISHED) {
      st->stream_exhausted = true;
      break;
    }

    const size_t n = chunk.size();
    if (Status app_st = append_slice(chunk, /*start_row=*/0, n);
        !app_st.ok()) {
      olap_burst_guard.Release();
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit);
      stream.reset();
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.failed_status = app_st;
      }
      return app_st;
    }
    st->total_rows_emitted += n;
  }

  olap_burst_guard.Release();
  auto fin_res = FinishStreamingState(st);
  stream.reset();
  if (!fin_res.ok()) {
    Status err = fin_res.status();
    // Re-lookup `portal_name` because `FinishStreamingState` may have called
    // `AbortForTermination()` and cleared `portals_`.
    if (auto live = portals_.find(portal_name); live != portals_.end()) {
      live->second.ResetMaterializedState();
      live->second.failed_status = err;
    }
    return err;
  }

  if (auto live = portals_.find(portal_name); live != portals_.end()) {
    live->second.ResetMaterializedState();
    live->second.materialized_result.columns = std::move(columns);
    live->second.materialized_result.chunks = std::move(drained_chunks);
    live->second.materialized_result.command_tag = std::move(fin_res).value();
    if (!live->second.materialized_result.chunks.empty()) {
      live->second.materialized_tracker = std::move(local_tracker);
    }
    live->second.executed = true;
    live->second.failed_status.reset();
  }
  return Status::Ok();
}

Status Session::MaterializeSuspendedInTxnPortals(
    const std::string* skip_portal_name) {
  std::vector<std::string> targets;
  for (const auto& [pname, portal] : portals_) {
    if (skip_portal_name != nullptr && pname == *skip_portal_name) {
      continue;
    }
    if (portal.stream == nullptr || portal.stream->is_idle_autocommit) {
      continue;
    }
    targets.push_back(pname);
  }

  for (const std::string& pname : targets) {
    if (Status st = MaterializePortalStream(pname); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status Session::MaterializeSuspendedIdlePortals(
    const std::string* skip_portal_name) {
  std::vector<std::string> targets;
  for (const auto& [pname, portal] : portals_) {
    if (skip_portal_name != nullptr && pname == *skip_portal_name) {
      continue;
    }
    if (portal.stream == nullptr || !portal.stream->is_idle_autocommit) {
      continue;
    }
    targets.push_back(pname);
  }

  for (const std::string& pname : targets) {
    if (Status st = MaterializePortalStream(pname); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status Session::CloseAllStreamingPortals(bool abort_txns) {
  // Detach all streams into a local vector FIRST so `FinishStreamingState()`
  // triggering `AbortForTermination()` (which clears `portals_`) can never
  // invalidate map iteration.
  std::vector<std::unique_ptr<StreamingQueryState>> streams;
  for (auto& [pname, portal] : portals_) {
    (void)pname;
    if (portal.stream != nullptr) {
      streams.push_back(std::move(portal.stream));
    }
  }

  Status first_err = Status::Ok();
  for (auto& stream : streams) {
    if (abort_txns ||
        (!stream->is_idle_autocommit && txn_state_ == TxnState::FAILED_TXN)) {
      AbortStreamingState(stream.get(), /*fail_in_txn=*/false);
    } else {
      auto fin_res = FinishStreamingState(stream.get());
      if (!fin_res.ok() && first_err.ok()) {
        first_err = fin_res.status();
      }
    }
  }
  return first_err;
}

// =============================================================================
// Wire-Streaming Simple Query API (used by `PgConnection::Handle(SimpleQueryMsg)`)
// =============================================================================

Result<SimpleFirstStepResult> Session::ExecuteSimpleQueryFirstStep(
    std::string_view sql) {
  if (Status begin_st = BeginSimpleQueryStream(sql); !begin_st.ok()) {
    return begin_st;
  }

  auto start_res = StartNextSimpleStatement();
  if (!start_res.ok()) {
    return start_res.status();
  }

  SimpleStatementStart start = std::move(start_res).value();
  SimpleFirstStepResult out;
  out.done = start.done;
  out.empty_query = start.empty_query;
  out.is_streaming = start.is_streaming;
  out.has_more_statements = start.has_more_statements;
  out.columns = std::move(start.columns);
  out.non_streaming_result = std::move(start.non_streaming_result);

  // For streamable `SELECT` / `DML RETURNING`, pull and wire-encode the first
  // bounded batch inside the exact same `WorkerPool` hop. Any immediate error
  // (`SELECT 1 / 0`) propagates out BEFORE `PgConnection` writes `'T'`,
  // preserving wire error deferral identically.
  if (out.is_streaming) {
    auto batch_res = FetchNextSimpleWireBatch();
    if (!batch_res.ok()) {
      return batch_res.status();
    }
    out.first_batch = std::move(batch_res).value();
  }

  return out;
}

Status Session::BeginSimpleQueryStream(std::string_view sql) {
  AbortSimpleQueryStream();

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::BeginSimpleQueryStream called on uninitialized Database");
  }

  last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("simple", sql, last_txn_id_, alive_st, 0.0);
    return alive_st;
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    if (activity_) {
      activity_->UpdateStateAndQuery(IdleStateName(), sql,
                                     /*update_query_start=*/true);
    }
    RefreshIdleInTxnTimer();
    LogQueryError("simple", sql, last_txn_id_, err, 0.0);
    return err;
  }

  auto stream = std::make_unique<SimpleQueryStream>();
  stream->sql = std::string(sql);
  stream->stmts = std::move(parsed_res).value();
  stream->next_idx = 0;
  stream->batch_started_at = std::chrono::steady_clock::now();

  if (stream->stmts.empty()) {
    RefreshIdleInTxnTimer();
  }

  simple_stream_ = std::move(stream);
  return Status::Ok();
}

Result<SimpleStatementStart> Session::StartNextSimpleStatement() {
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

  // Copy `sql` and `stmt_started_at` locally BEFORE any helper that may call
  // `AbortForTermination()` (which runs `AbortSimpleQueryStream()` and frees
  // `*simple_stream_`), preventing heap-use-after-free in error logging.
  const std::string sql = sq.sql;

  if (activity_ && activity_->IsTerminated()) {
    AbortForTermination();
    Status err = Status::Error(
        SqlState::ADMIN_SHUTDOWN,
        "terminating connection due to administrator command");
    LogQueryError("simple", sql, last_txn_id_, err, 0.0);
    simple_stream_.reset();
    return err;
  }

  const ast::Statement* stmt_ptr = sq.stmts[sq.next_idx].get();
  ++sq.next_idx;
  const auto stmt_started_at = std::chrono::steady_clock::now();
  sq.stmt_started_at = stmt_started_at;

  BeginStreamingStatementActivity(sql);
  sq.stmt_activity_armed = true;

  auto elapsed_ms = [&stmt_started_at]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - stmt_started_at)
        .count();
  };

  auto fail_stmt = [&](Status err) -> Status {
    LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      simple_stream_.reset();
    }
    return err;
  };

  if (stmt_ptr == nullptr) {
    return fail_stmt(FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::StartNextSimpleStatement encountered null AST")));
  }

  bool is_streamable = false;
  QueryResult non_streaming;
  auto open_res = OpenStreamingQuery(
      *stmt_ptr, sql, /*param_type_hints=*/nullptr,
      /*bound_params=*/nullptr, /*plan_cache=*/nullptr, &is_streamable,
      &non_streaming);
  if (!open_res.ok()) {
    return fail_stmt(open_res.status());
  }

  if (!is_streamable) {
    const double ms = elapsed_ms();
    if (ShouldLogQueryComplete(ms)) {
      const uint64_t n = non_streaming.TotalRowCount();
      const uint64_t rows = (n > 0) ? n : non_streaming.rows_affected;
      LogQueryComplete("simple", sql, last_txn_id_,
                       non_streaming.command_tag, rows, ms);
    }
    bool more_stmts = false;
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      more_stmts = (simple_stream_->next_idx < simple_stream_->stmts.size());
      if (!more_stmts) {
        simple_stream_.reset();
      }
    }

    SimpleStatementStart out;
    out.is_streaming = false;
    out.has_more_statements = more_stmts;
    out.non_streaming_result = std::move(non_streaming);
    return out;
  }

  if (simple_stream_ == nullptr) {
    return Status::Error(
        SqlState::ADMIN_SHUTDOWN,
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

Result<WireStreamBatch> Session::FetchNextSimpleWireBatch() {
  if (simple_stream_ == nullptr || simple_stream_->active_stmt == nullptr) {
    return WireStreamBatch{.finished = true};
  }

  SimpleQueryStream& sq = *simple_stream_;
  StreamingQueryState* st = sq.active_stmt.get();

  // Copy `sql` and `stmt_started_at` locally so error paths remain memory-safe
  // even when `AbortForTermination()` destroys `simple_stream_`.
  const std::string sql = sq.sql;
  const auto stmt_started_at = sq.stmt_started_at;

  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
  ScopedCatalogTxnView catalog_view(
      (st->is_idle_autocommit || st->txn == nullptr) ? nullptr : st->txn);

  auto elapsed_ms = [&stmt_started_at]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - stmt_started_at)
        .count();
  };

  // Hold `OlapAdmissionGuard` strictly for this active chunk-pull burst (never
  // across Asio async_write, commit/rollback I/O, or stream teardown). Declared
  // before `fail_stream` so error paths release the slot BEFORE destroying
  // `StreamingQueryState` and its owned `PipelineExecutor`.
  OlapAdmissionGuard olap_burst_guard;

  auto fail_stream = [&](Status err) -> Status {
    olap_burst_guard.Release();
    std::unique_ptr<StreamingQueryState> owned_st = std::move(sq.active_stmt);
    AbortStreamingState(owned_st.get(),
                        /*fail_in_txn=*/!owned_st->is_idle_autocommit);
    owned_st.reset();
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      simple_stream_.reset();
    }
    return err;
  };

  wire_detail::PacketBuffer pkt;
  pkt.Reserve(4096);
  size_t batch_rows = 0;

  while (batch_rows < session_detail::kWireStreamBatchMaxRows &&
         pkt.size() < session_detail::kWireStreamBatchTargetBytes) {
    if (st->chunk_cursor >= st->current_chunk.size()) {
      if (st->stream_exhausted || st->executor == nullptr) {
        st->stream_exhausted = true;
        break;
      }

      if (!olap_burst_guard.holds_slot() && st->executor->is_heavy_olap() &&
          db_ != nullptr && db_->olap_gate() != nullptr) {
        auto guard_res =
            db_->olap_gate()->Acquire(st->executor->shared_exec_ctx());
        if (!guard_res.ok()) {
          return fail_stream(guard_res.status());
        }
        olap_burst_guard = std::move(guard_res).value();
      }

      auto pull_res = st->executor->PullNextChunk(&st->current_chunk);
      if (!pull_res.ok()) {
        return fail_stream(pull_res.status());
      }

      st->chunk_cursor = 0;
      if (pull_res.value() == SourceResult::FINISHED) {
        st->stream_exhausted = true;
        break;
      }
    }

    const size_t avail = st->current_chunk.size() - st->chunk_cursor;
    const size_t take = std::min(
        avail, session_detail::kWireStreamBatchMaxRows - batch_rows);
    wire_detail::AppendDataChunkRows(&pkt, st->current_chunk, st->chunk_cursor,
                                     st->chunk_cursor + take);
    st->chunk_cursor += take;
    st->total_rows_emitted += take;
    batch_rows += take;

    if (st->chunk_cursor >= st->current_chunk.size()) {
      st->current_chunk.Clear();
      st->chunk_cursor = 0;
    }
  }

  // Release the analytical slot immediately once chunk pulling ends, BEFORE
  // `FinishStreamingState` commits/tears down `StreamingQueryState`.
  olap_burst_guard.Release();

  WireStreamBatch batch;
  if (st->stream_exhausted && st->chunk_cursor >= st->current_chunk.size()) {
    const uint64_t total_rows = st->total_rows_emitted;
    std::unique_ptr<StreamingQueryState> owned_st = std::move(sq.active_stmt);
    auto fin_res = FinishStreamingState(owned_st.get());
    owned_st.reset();
    if (!fin_res.ok()) {
      Status err = fin_res.status();
      LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
      if (simple_stream_ != nullptr) {
        if (simple_stream_->stmt_activity_armed) {
          EndStreamingStatementActivity();
          simple_stream_->stmt_activity_armed = false;
        }
        simple_stream_.reset();
      }
      return err;
    }

    const std::string tag = std::move(fin_res).value();
    wire_detail::AppendCommandComplete(&pkt, tag);

    const double ms = elapsed_ms();
    if (ShouldLogQueryComplete(ms)) {
      LogQueryComplete("simple", sql, last_txn_id_, tag, total_rows, ms);
    }
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      if (simple_stream_->next_idx >= simple_stream_->stmts.size()) {
        simple_stream_.reset();
      }
    }

    batch.finished = true;
  }

  batch.wire_bytes = pkt.TakeData();
  return batch;
}

void Session::AbortSimpleQueryStream() noexcept {
  if (simple_stream_ == nullptr) {
    return;
  }

  if (simple_stream_->active_stmt != nullptr) {
    AbortStreamingState(simple_stream_->active_stmt.get(),
                        /*fail_in_txn=*/false);
    simple_stream_->active_stmt.reset();
  }
  if (simple_stream_->stmt_activity_armed) {
    EndStreamingStatementActivity();
    simple_stream_->stmt_activity_armed = false;
  }
  simple_stream_.reset();
}

}  // namespace rocksql
