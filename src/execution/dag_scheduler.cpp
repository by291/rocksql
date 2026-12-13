// =============================================================================
// execution/dag_scheduler.cpp — Multi-Pipeline DAG Scheduler
// =============================================================================
//
// Implements `PipelineExecutor`:
//   - Linear fast path (Guardrail G1: zero mutex/CV allocation for serial chains)
//   - Deadlock-free coordinator-driven concurrent DAG scheduler for multi-branch
//     plans (star/snowflake hash builds, independent CTEs, UNION ALL branches)
//     dispatched onto `CooperativeScheduler`
//   - Streaming portal handoff (`ExecuteDependencies`, `PullNextChunk`,
//     `CloseStream`) and terminal result/DML accessors
// =============================================================================

#include "execution/pipeline.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

#include "execution/operators/dml_operators.hpp"
#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/logging.hpp"
#include "runtime/resource/cooperative_scheduler.hpp"

namespace rocksql {

PipelineExecutor::PipelineExecutor(
    std::vector<std::unique_ptr<Pipeline>> pipelines,
    std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
    detail::PipelineTelemetryTable* active_telemetry,
    std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
    const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
    PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
    PhysicalDelete* delete_sink,
    std::shared_ptr<DmlReturningState> dml_returning_state)
    : telemetry_(std::move(owned_telemetry)),
      active_telemetry_(active_telemetry),
      exec_ctx_(std::move(exec_ctx)),
      pipelines_(std::move(pipelines)),
      root_kind_(root_kind),
      root_plan_node_(root_plan_node),
      result_sink_(result_sink),
      insert_sink_(insert_sink),
      update_sink_(update_sink),
      delete_sink_(delete_sink),
      dml_returning_state_(std::move(dml_returning_state)) {
  // Default linear dependency metadata when constructed without explicit DAG
  // edges (`stage i` depends on `stage i - 1`).
  stage_meta_.resize(pipelines_.size());
  for (size_t i = 1; i < stage_meta_.size(); ++i) {
    stage_meta_[i].deps.push_back(i - 1);
  }
}

PipelineExecutor::PipelineExecutor(
    std::vector<PipelineStage> stages,
    std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
    detail::PipelineTelemetryTable* active_telemetry,
    std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
    const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
    PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
    PhysicalDelete* delete_sink,
    std::shared_ptr<DmlReturningState> dml_returning_state)
    : telemetry_(std::move(owned_telemetry)),
      active_telemetry_(active_telemetry),
      exec_ctx_(std::move(exec_ctx)),
      root_kind_(root_kind),
      root_plan_node_(root_plan_node),
      result_sink_(result_sink),
      insert_sink_(insert_sink),
      update_sink_(update_sink),
      delete_sink_(delete_sink),
      dml_returning_state_(std::move(dml_returning_state)) {
  pipelines_.reserve(stages.size());
  stage_meta_.reserve(stages.size());
  for (PipelineStage& st : stages) {
    pipelines_.push_back(std::move(st.pipeline));
    stage_meta_.push_back(StageMeta{std::move(st.deps), st.must_run_serial,
                                    st.is_hash_join_build});
  }
}

bool PipelineExecutor::HasPotentialDagParallelism(
    size_t count) const noexcept {
  if (count <= 1 || stage_meta_.size() < count) {
    return false;
  }

  // O(N), zero-allocation G1 check: a DAG can overlap at least two stages iff
  // at least two non-serial stages exist AND the stages do not form a strict
  // sequential chain (`i - 1 in deps[i]` for every `i > 0`).
  size_t non_serial_count = 0;
  bool strict_chain = true;
  for (size_t i = 0; i < count; ++i) {
    if (!stage_meta_[i].must_run_serial) {
      ++non_serial_count;
    }
    if (i > 0 && strict_chain) {
      const auto& d = stage_meta_[i].deps;
      if (std::find(d.begin(), d.end(), i - 1) == d.end()) {
        strict_chain = false;
      }
    }
  }
  return non_serial_count >= 2 && !strict_chain;
}

Status PipelineExecutor::RunStages(size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (pipelines_[i] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PipelineExecutor encountered null pipeline");
    }
  }

  // Guardrail G1 fast path: linear chains, single-stage plans, single-worker
  // sessions, or nested pool workers execute the direct sequential loop with
  // zero DAG mutex/CV/queue allocation.
  const uint32_t recommended_workers =
      (exec_ctx_ != nullptr && exec_ctx_->services.scheduler != nullptr &&
       exec_ctx_->config.max_parallel_workers > 1)
          ? exec_ctx_->services.scheduler->RecommendedParallelWorkers(
                exec_ctx_->CurrentWorkloadTier(),
                exec_ctx_->config.max_parallel_workers)
          : 1u;

  const bool can_run_dag =
      exec_ctx_ != nullptr && exec_ctx_->services.scheduler != nullptr &&
      recommended_workers > 1 &&
      !CooperativeScheduler::InParallelWorker() &&
      HasPotentialDagParallelism(count);

  if (!can_run_dag) {
    for (size_t i = 0; i < count; ++i) {
      // Check cooperative cancellation between topological pipeline stages so
      // an already-cancelled query never starts the next dependency or root
      // stage.
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (Status st = pipelines_[i]->Execute(); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  // Coordinator-driven deadlock-free DAG scheduler:
  //   - Dispatches up to `min(ready_parallel - 1, W - 1 - active_bg)` sibling
  //     stages asynchronously onto `CooperativeScheduler` with
  //     `worker_budget_override = 1` (and `InParallelWorker() == true` inside
  //     helper dispatch prevents nested pool blocking).
  //   - Coordinator executes 1 stage inline with `max(1, W - active_bg)`
  //     intra-pipeline workers (so lone stages get full `W`-worker parallelism
  //     while forked siblings run concurrently without oversubscription).
  //   - `must_run_serial` stages execute exclusively on the coordinator thread
  //     only when `active_bg_count == 0`.
  const uint32_t W = std::max<uint32_t>(1u, recommended_workers);
  const uint64_t fair_key = exec_ctx_->services.scheduler->NextFairKey();

  std::vector<size_t> in_degree(count, 0);
  std::vector<std::vector<size_t>> dependents(count);
  for (size_t i = 0; i < count; ++i) {
    for (size_t dep : stage_meta_[i].deps) {
      if (dep < count) {
        ++in_degree[i];
        dependents[dep].push_back(i);
      }
    }
  }

  std::deque<size_t> ready_parallel;
  std::deque<size_t> ready_serial;
  for (size_t i = 0; i < count; ++i) {
    if (in_degree[i] == 0) {
      if (stage_meta_[i].must_run_serial) {
        ready_serial.push_back(i);
      } else {
        ready_parallel.push_back(i);
      }
    }
  }

  std::mutex dag_mu;
  std::condition_variable dag_cv;
  size_t completed_count = 0;
  size_t active_bg_count = 0;
  bool aborted = false;
  Status first_error = Status::Ok();

  // Returns a non-OK secondary non-cancel error (if any) so the caller can log
  // it strictly AFTER releasing `dag_mu`.
  auto finish_stage_locked = [&](size_t u, Status st,
                                 SqlState* out_first_state) -> Status {
    if (!st.ok()) {
      if (!aborted) {
        aborted = true;
        first_error = std::move(st);
        return Status::Ok();
      }
      if (st.sql_state() != SqlState::QUERY_CANCELED) {
        if (out_first_state != nullptr) {
          *out_first_state = first_error.sql_state();
        }
        return st;
      }
      return Status::Ok();
    }

    ++completed_count;
    for (size_t v : dependents[u]) {
      if (--in_degree[v] == 0) {
        if (stage_meta_[v].must_run_serial) {
          ready_serial.push_back(v);
        } else {
          ready_parallel.push_back(v);
        }
      }
    }
    return Status::Ok();
  };

  while (true) {
    if (Status cancel_st = exec_ctx_->CheckCancelled(); !cancel_st.ok()) {
      std::lock_guard<std::mutex> lk(dag_mu);
      if (!aborted) {
        aborted = true;
        first_error = std::move(cancel_st);
      }
    }

    size_t coord_stage = count;
    uint32_t coord_budget = W;
    std::vector<size_t> bg_stages;

    {
      auto dag_ready = [&]() -> bool {
        if (aborted) {
          return active_bg_count == 0;
        }
        if (completed_count == count) {
          return active_bg_count == 0;
        }
        if (!ready_parallel.empty()) {
          return true;
        }
        if (!ready_serial.empty() && active_bg_count == 0) {
          return true;
        }
        // Defensive wakeup if a malformed cyclic DAG has zero runnable work.
        return active_bg_count == 0;
      };

      std::unique_lock<std::mutex> lk(dag_mu);
      while (!dag_ready()) {
        lk.unlock();
        {
          ScopedBlockingWait blocking_wait;
          lk.lock();
          dag_cv.wait(lk, dag_ready);
          lk.unlock();
        }
        lk.lock();
      }

      if (aborted) {
        return first_error;
      }
      if (completed_count == count) {
        return Status::Ok();
      }
      if (ready_parallel.empty() && ready_serial.empty()) {
        std::string stuck_stages;
        for (size_t i = 0; i < count; ++i) {
          if (in_degree[i] > 0) {
            if (!stuck_stages.empty()) {
              stuck_stages.push_back(',');
            }
            stuck_stages.append(std::to_string(i));
          }
        }
        const size_t done_snap = completed_count;
        lk.unlock();

        RecordFlightEvent(LogComp::EXEC, FlightEvent::DAG_CYCLE_DETECTED,
                          static_cast<int64_t>(count),
                          static_cast<int64_t>(done_snap));
        RSQL_LOG(EXEC, ERROR, "dag_scheduler_cycle_detected",
                 KV("total_stages", count), KV("completed", done_snap),
                 KV("stuck_stages", stuck_stages));
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineExecutor DAG scheduler detected unschedulable cycle");
      }

      if (!ready_parallel.empty()) {
        coord_stage = ready_parallel.front();
        ready_parallel.pop_front();

        const size_t max_bg_slots =
            (W > 1 && active_bg_count < static_cast<size_t>(W - 1))
                ? (static_cast<size_t>(W - 1) - active_bg_count)
                : 0;
        const size_t launch_n = std::min(ready_parallel.size(), max_bg_slots);
        bg_stages.reserve(launch_n);
        for (size_t k = 0; k < launch_n; ++k) {
          bg_stages.push_back(ready_parallel.front());
          ready_parallel.pop_front();
        }
        active_bg_count += bg_stages.size();
        coord_budget = (W > active_bg_count)
                           ? static_cast<uint32_t>(W - active_bg_count)
                           : 1u;
      } else {
        // `ready_serial` is non-empty and `active_bg_count == 0`.
        coord_stage = ready_serial.front();
        ready_serial.pop_front();
        coord_budget = W;
      }
    }

    for (size_t bg_idx : bg_stages) {
      pipelines_[bg_idx]->SetWorkerBudgetOverride(1u);
      const bool submitted = exec_ctx_->services.scheduler->SubmitAsync(
          exec_ctx_->CurrentWorkloadTier(), fair_key,
          [this, bg_idx, &dag_mu, &dag_cv, &active_bg_count, &aborted,
           &finish_stage_locked]() {
            {
              std::lock_guard<std::mutex> lk(dag_mu);
              if (aborted) {
                --active_bg_count;
                dag_cv.notify_all();
                return;
              }
            }

            Status st = Status::Ok();
            if (exec_ctx_ != nullptr) {
              st = exec_ctx_->CheckCancelled();
            }
            if (st.ok()) {
              st = pipelines_[bg_idx]->Execute();
            }

            Status discarded_err = Status::Ok();
            SqlState first_err_state = SqlState::OK;
            {
              std::lock_guard<std::mutex> lk(dag_mu);
              --active_bg_count;
              discarded_err = finish_stage_locked(bg_idx, std::move(st),
                                                  &first_err_state);
              dag_cv.notify_all();
            }
            if (!discarded_err.ok()) {
              RSQL_LOG(EXEC, WARN, "dag_secondary_error_discarded",
                       KV("stage", bg_idx),
                       KV("sqlstate", discarded_err.sql_state()),
                       KV("msg", discarded_err.message()),
                       KV("first_sqlstate", first_err_state));
            }
          });

      if (!submitted) {
        // Pool is stopping or saturated: return `bg_idx` to `ready_parallel`
        // so the coordinator executes it inline without stalling.
        RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "dag_stage_submit_rejected",
                            KV("stage", bg_idx), KV("total_stages", count));
        std::lock_guard<std::mutex> lk(dag_mu);
        --active_bg_count;
        ready_parallel.push_front(bg_idx);
        dag_cv.notify_all();
      }
    }

    pipelines_[coord_stage]->SetWorkerBudgetOverride(coord_budget);
    Status coord_st = pipelines_[coord_stage]->Execute();
    Status coord_discarded = Status::Ok();
    SqlState coord_first_state = SqlState::OK;
    {
      std::lock_guard<std::mutex> lk(dag_mu);
      coord_discarded = finish_stage_locked(coord_stage, std::move(coord_st),
                                            &coord_first_state);
      dag_cv.notify_all();
    }
    if (!coord_discarded.ok()) {
      RSQL_LOG(EXEC, WARN, "dag_secondary_error_discarded",
               KV("stage", coord_stage),
               KV("sqlstate", coord_discarded.sql_state()),
               KV("msg", coord_discarded.message()),
               KV("first_sqlstate", coord_first_state));
    }
  }
}

Status PipelineExecutor::Execute() {
  if (executed_ || dependencies_executed_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor::Execute called more than once or "
                         "after streaming began");
  }

  executed_ = true;

  if (Status st = RunStages(pipelines_.size()); !st.ok()) {
    return st;
  }

  if (active_telemetry_ != nullptr && root_plan_node_ != nullptr &&
      (root_kind_ == PhysicalPlanKind::INSERT ||
       root_kind_ == PhysicalPlanKind::UPDATE ||
       root_kind_ == PhysicalPlanKind::DELETE)) {
    active_telemetry_->AddStats(root_plan_node_, rows_affected(), 0.0);
  }

  return Status::Ok();
}

Status PipelineExecutor::ExecuteDependencies() {
  if (executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::ExecuteDependencies called after Execute()");
  }
  if (!IsStreamable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::ExecuteDependencies called on non-streamable plan");
  }
  if (dependencies_executed_) {
    return Status::Ok();
  }

  const size_t dep_count = pipelines_.size() - 1;

  if (Status st = RunStages(dep_count); !st.ok()) {
    return st;
  }

  dependencies_executed_ = true;
  return Status::Ok();
}

Result<SourceResult> PipelineExecutor::PullNextChunk(DataChunk* out_chunk) {
  if (executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called after Execute()");
  }
  if (!IsStreamable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called on non-streamable plan");
  }
  if (!dependencies_executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called before ExecuteDependencies()");
  }

  Pipeline* root = pipelines_.back().get();
  if (root == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor encountered null root pipeline");
  }
  return root->PullNextChunk(out_chunk);
}

void PipelineExecutor::CloseStream() noexcept {
  if (!pipelines_.empty() && pipelines_.back() != nullptr) {
    pipelines_.back()->CloseStream();
  }
}

std::vector<DataChunk> PipelineExecutor::TakeResultChunks(
    OperatorMemoryPool* dst_pool) {
  if (result_sink_ == nullptr) {
    return {};
  }
  return result_sink_->TakeChunks(dst_pool);
}

uint64_t PipelineExecutor::result_row_count() const noexcept {
  if (result_sink_ == nullptr) {
    return 0;
  }
  return result_sink_->total_rows();
}

std::vector<std::vector<Value>> PipelineExecutor::TakeResultRows() {
  if (result_sink_ == nullptr) {
    return {};
  }
  return result_sink_->TakeRows();
}

uint64_t PipelineExecutor::rows_affected() const noexcept {
  if (insert_sink_ != nullptr) {
    return insert_sink_->rows_inserted();
  }
  if (update_sink_ != nullptr) {
    return update_sink_->rows_updated();
  }
  if (delete_sink_ != nullptr) {
    return delete_sink_->rows_deleted();
  }
  if (dml_returning_state_ != nullptr) {
    return dml_returning_state_->rows_affected;
  }
  return 0;
}

const std::vector<OperatorTelemetry>& PipelineExecutor::telemetry()
    const noexcept {
  static const std::vector<OperatorTelemetry> kEmptyTelemetry;
  if (active_telemetry_ == nullptr) {
    return kEmptyTelemetry;
  }
  return active_telemetry_->records;
}

}  // namespace rocksql
