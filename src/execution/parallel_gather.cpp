// =============================================================================
// execution/parallel_gather.cpp — Yield-on-Full Bounded Streaming Parallel Gather
// =============================================================================
//
// Implements `Pipeline::ParallelGatherState` and the streaming `PullNextChunk()`
// parallel gather lifecycle (`CanParallelizeStreamingGather`,
// `TryInitParallelGather`, `PullNextChunkParallelGather`, `CloseParallelGather`).
//
// Each worker slot embeds a `PipelineDriver` configured with
// `DriverDrainPolicy::WORKER_LOCAL_ONLY` and pulls bursts of at most
// `kGatherBurstChunks` chunks via `NextChunkSwap()` — yielding its pool thread
// immediately whenever `ready_queue.size() >= high_water` so the shared
// `CooperativeScheduler` pool never deadlocks even with thousands of suspended
// portals.
// =============================================================================

#include "execution/pipeline.hpp"
#include "execution/pipeline_driver.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/logging.hpp"

#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/resource/cooperative_scheduler.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

struct Pipeline::ParallelGatherState {
  static constexpr size_t kGatherBurstChunks = 2;

  explicit ParallelGatherState(const ExecContext* ctx)
      : tracker(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                 /*is_spillable=*/false)) {}

  ~ParallelGatherState() noexcept { ReleaseRingBuffers(); }

  struct WorkerSlot {
    // Declared BEFORE `driver` so `source` and `ops` outlive `driver` during
    // teardown even if a slot is destroyed without an explicit close call.
    std::unique_ptr<PhysicalSource> source;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    std::unique_ptr<PipelineDriver> driver;

    bool closed = false;

    // Scheduling flags protected by `ParallelGatherState::mu`.
    bool in_flight = false;
    bool paused_for_backpressure = false;
    bool finished = false;
  };

  // Declared strictly FIRST so ring buffers and worker slots release tracked
  // memory before `tracker` destructs.
  OperatorMemoryPool tracker;
  std::shared_ptr<GlobalSourceState> global_state;
  std::vector<LogicalType> output_types;
  uint32_t effective_workers = 0;
  uint64_t fair_key = 0;
  size_t capacity = 4;
  size_t high_water = 4;
  size_t low_water = 2;
  bool has_coordinator_drain = false;
  bool workers_telemetry_recorded = false;
  uint64_t reserved_ring_bytes = 0;

  std::vector<WorkerSlot> slots;

  std::mutex mu;
  std::condition_variable not_empty_cv;
  std::condition_variable idle_cv;
  std::deque<DataChunk> ready_queue;
  std::vector<DataChunk> free_chunks;
  DataChunk consumer_chunk;
  bool has_consumer_chunk = false;

  void ReleaseRingBuffers() noexcept {
    consumer_chunk.Clear();
    has_consumer_chunk = false;
    ready_queue.clear();
    free_chunks.clear();
    slots.clear();
    if (reserved_ring_bytes > 0) {
      tracker.Release(reserved_ring_bytes);
      reserved_ring_bytes = 0;
    }
  }

  size_t remaining_workers = 0;
  size_t active_in_flight = 0;
  std::atomic<bool> cancelled{false};
  bool has_error = false;
  Status first_error = Status::Ok();

  static void CloseWorkerSlot(WorkerSlot* slot) noexcept {
    if (slot == nullptr || slot->closed) {
      return;
    }
    slot->closed = true;

    // Closing `driver` flushes worker-local telemetry ONCE, closes `ops` before
    // `source`, and clears all intermediate stage chunks.
    if (slot->driver != nullptr) {
      slot->driver->Close(/*close_operators=*/true);
      slot->driver.reset();
    } else {
      for (auto& op : slot->ops) {
        if (op != nullptr) {
          op->Close();
        }
      }
      if (slot->source != nullptr) {
        slot->source->Close();
      }
    }

    slot->ops.clear();
    slot->source.reset();
  }

  static void RunWorkerBurst(ParallelGatherState* g, size_t wid,
                             bool on_pool_thread, const ExecContext* exec_ctx) {
    WorkerSlot& slot = g->slots[wid];
    bool worker_eof = false;
    size_t produced = 0;

    while (produced < kGatherBurstChunks) {
      if (g->cancelled.load(std::memory_order_acquire)) {
        break;
      }

      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          std::lock_guard<std::mutex> lk(g->mu);
          if (!g->has_error) {
            g->has_error = true;
            g->first_error = std::move(st);
            g->cancelled.store(true, std::memory_order_release);
          }
          break;
        }
      }

      DataChunk recycled;
      {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->cancelled.load(std::memory_order_acquire)) {
          break;
        }
        if (g->ready_queue.size() >= g->high_water) {
          break;
        }
        if (!g->free_chunks.empty()) {
          recycled = std::move(g->free_chunks.back());
          g->free_chunks.pop_back();
        } else {
          recycled.Initialize(g->output_types, kStandardVectorSize);
        }
      }

      // `NextChunkSwap()` drives the unified `PipelineDriver` state machine,
      // swaps the tail chunk directly with `recycled`, and detaches shared
      // `VectorBuffer`s when `!ops.empty()` before crossing the queue boundary.
      auto res = slot.driver->NextChunkSwap(&recycled);
      if (!res.ok()) {
        bool log_discarded_secondary = false;
        SqlState first_err_state = SqlState::OK;
        {
          std::lock_guard<std::mutex> lk(g->mu);
          recycled.Reset();
          g->free_chunks.push_back(std::move(recycled));
          if (!g->has_error) {
            g->has_error = true;
            g->first_error = res.status();
            g->cancelled.store(true, std::memory_order_release);
          } else if (res.status().sql_state() != SqlState::QUERY_CANCELED) {
            log_discarded_secondary = true;
            first_err_state = g->first_error.sql_state();
          }
        }
        // Emit strictly outside `g->mu` so secondary non-cancel worker errors
        // are never silently lost while never holding gather locks across log IO.
        if (log_discarded_secondary) {
          RSQL_LOG(EXEC, WARN, "parallel_gather_secondary_error_discarded",
                   KV("worker_id", wid),
                   KV("sqlstate", res.status().sql_state()),
                   KV("msg", res.status().message()),
                   KV("first_sqlstate", first_err_state));
        }
        break;
      }

      if (res.value() == SourceResult::FINISHED) {
        std::lock_guard<std::mutex> lk(g->mu);
        recycled.Reset();
        g->free_chunks.push_back(std::move(recycled));
        worker_eof = true;
        break;
      }

      bool hit_high_water = false;
      {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->cancelled.load(std::memory_order_acquire)) {
          recycled.Reset();
          g->free_chunks.push_back(std::move(recycled));
          break;
        }
        g->ready_queue.push_back(std::move(recycled));
        g->not_empty_cv.notify_one();
        hit_high_water = (g->ready_queue.size() >= g->high_water);
      }

      ++produced;
      if (hit_high_water) {
        break;
      }
    }

    // Decide post-burst transition: finish/close, yield-on-full (ZERO pool
    // thread blocking!), or re-enqueue onto `CooperativeScheduler` for DRR rotation.
    if (worker_eof || g->cancelled.load(std::memory_order_acquire)) {
      CloseWorkerSlot(&slot);
      std::lock_guard<std::mutex> lk(g->mu);
      if (!slot.finished) {
        slot.finished = true;
        --g->remaining_workers;
      }
      slot.in_flight = false;
      slot.paused_for_backpressure = false;
      --g->active_in_flight;
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
      return;
    }

    bool re_enqueue = false;
    {
      std::lock_guard<std::mutex> lk(g->mu);
      if (g->cancelled.load(std::memory_order_acquire)) {
        // Fall through below to close slot cleanly outside `g->mu`.
      } else if (g->ready_queue.size() >= g->high_water || !on_pool_thread) {
        // Yield-on-Full: release the pool thread immediately without blocking
        // on any CV. Consumer resumes us once `ready_queue <= low_water`.
        slot.paused_for_backpressure = true;
        slot.in_flight = false;
        --g->active_in_flight;
        g->not_empty_cv.notify_all();
        g->idle_cv.notify_all();
        return;
      } else {
        // Keep `slot.in_flight == true` and `active_in_flight` held across
        // `SubmitAsync` so `CloseParallelGather` always waits for this burst.
        re_enqueue = true;
      }
    }

    if (!re_enqueue) {
      CloseWorkerSlot(&slot);
      std::lock_guard<std::mutex> lk(g->mu);
      if (!slot.finished) {
        slot.finished = true;
        --g->remaining_workers;
      }
      slot.in_flight = false;
      slot.paused_for_backpressure = false;
      --g->active_in_flight;
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
      return;
    }

    const bool submitted = exec_ctx->services.scheduler->SubmitAsync(
        exec_ctx->CurrentWorkloadTier(), g->fair_key, [g, wid, exec_ctx]() {
          RunWorkerBurst(g, wid, /*on_pool_thread=*/true, exec_ctx);
        });
    if (!submitted) {
      RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "parallel_gather_submit_rejected",
                          KV("worker_id", wid), KV("source", "worker_burst"));
      std::lock_guard<std::mutex> lk(g->mu);
      slot.paused_for_backpressure = true;
      slot.in_flight = false;
      --g->active_in_flight;
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
    }
  }

  static void DispatchPausedWorkers(ParallelGatherState* g,
                                    std::unique_lock<std::mutex>* lk,
                                    const ExecContext* exec_ctx) {
    if (g->cancelled.load(std::memory_order_acquire) ||
        g->ready_queue.size() >= g->high_water) {
      return;
    }

    std::vector<size_t> to_launch;
    to_launch.reserve(g->slots.size());
    for (size_t wid = 0; wid < g->slots.size(); ++wid) {
      auto& slot = g->slots[wid];
      if (!slot.finished && !slot.in_flight && slot.paused_for_backpressure) {
        slot.in_flight = true;
        slot.paused_for_backpressure = false;
        ++g->active_in_flight;
        to_launch.push_back(wid);
      }
    }
    if (to_launch.empty()) {
      return;
    }

    lk->unlock();
    std::vector<size_t> failed;
    for (size_t wid : to_launch) {
      const bool submitted = exec_ctx->services.scheduler->SubmitAsync(
          exec_ctx->CurrentWorkloadTier(), g->fair_key, [g, wid, exec_ctx]() {
            RunWorkerBurst(g, wid, /*on_pool_thread=*/true, exec_ctx);
          });
      if (!submitted) {
        failed.push_back(wid);
      }
    }
    if (!failed.empty()) {
      RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "parallel_gather_submit_rejected",
                          KV("source", "dispatch_paused"),
                          KV("requested", to_launch.size()),
                          KV("failed", failed.size()));
    }
    lk->lock();

    if (!failed.empty()) {
      for (size_t wid : failed) {
        auto& slot = g->slots[wid];
        slot.in_flight = false;
        slot.paused_for_backpressure = true;
        --g->active_in_flight;
      }
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
    }
  }
};

void Pipeline::ParallelGatherDeleter::operator()(
    ParallelGatherState* p) const noexcept {
  delete p;
}

bool Pipeline::CanParallelizeStreamingGather() const noexcept {
  if (exec_ctx_ == nullptr || exec_ctx_->services.scheduler == nullptr ||
      exec_ctx_->config.max_parallel_workers <= 1) {
    return false;
  }
  if (worker_budget_override_ == 1) {
    return false;
  }
  if (CooperativeScheduler::InParallelWorker()) {
    return false;
  }
  if (exec_ctx_->services.scheduler->RecommendedParallelWorkers(
          exec_ctx_->CurrentWorkloadTier(),
          exec_ctx_->config.max_parallel_workers) <= 1) {
    return false;
  }
  if (source_ == nullptr || !source_->SupportsParallel()) {
    return false;
  }

  // Order-preserving sources (e.g. `SortSource` without unordered work) stay
  // on sequential O(1) exact-order streaming.
  if (source_->RequiresParallelOrderPreservation()) {
    return false;
  }

  for (size_t op_idx = 0; op_idx < operators_.size(); ++op_idx) {
    const auto& op = operators_[op_idx];
    if (op == nullptr || !op->SupportsParallel()) {
      return false;
    }
    const size_t req_part = op->RequiredSourcePartitionKeyCount();
    if (req_part > 0) {
      if (op_idx != 0 || !source_->SupportsPartitionAlignedParallel(req_part)) {
        return false;
      }
    }
  }

  if (detail::PlanNodeHasUnsafeParallelExpr(source_plan_node_) ||
      detail::PlanNodeHasUnsafeParallelExpr(
          source_->ParallelPrimaryPlanNode()) ||
      detail::PlanNodeHasUnsafeParallelExpr(
          source_->ParallelExtraExprPlanNode())) {
    return false;
  }
  for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
    if (detail::PlanNodeHasUnsafeParallelExpr(op_node)) {
      return false;
    }
  }
  return true;
}

Result<bool> Pipeline::TryInitParallelGather() {
  if (!CanParallelizeStreamingGather()) {
    return false;
  }

  uint32_t effective_cap = exec_ctx_->config.max_parallel_workers;
  if (worker_budget_override_ > 0) {
    effective_cap = std::min(effective_cap, worker_budget_override_);
  }
  uint32_t num_workers =
      exec_ctx_->services.scheduler->RecommendedParallelWorkers(
          exec_ctx_->CurrentWorkloadTier(), effective_cap);

  // Unified Stage-Boundary AQE-4 + G1 materialized-row threshold check.
  if (exec_ctx_->config.enable_aqe) {
    if (auto actual_rows_opt = source_->ActualMaterializedRows();
        actual_rows_opt.has_value()) {
      const uint64_t threshold = static_cast<uint64_t>(
          std::max(1.0, exec_ctx_->config.min_parallel_rows));
      if (*actual_rows_opt < threshold) {
        if (telemetry_ != nullptr) {
          const PhysicalPlanNode* primary =
              (source_->ParallelPrimaryPlanNode() != nullptr)
                  ? source_->ParallelPrimaryPlanNode()
                  : source_plan_node_;
          if (primary != nullptr) {
            telemetry_->RecordAqeAction(
                primary, static_cast<uint8_t>(AqeActionFlags::DOP_ADJUSTED));
          }
        }
        RSQL_LOG(EXEC, DEBUG, "aqe_gather_dop_adjusted",
                 KV("actual_rows", *actual_rows_opt),
                 KV("threshold", threshold),
                 KV("planned_workers", num_workers),
                 KV("effective_workers", 1));
        return false;
      }
      const uint64_t scaled =
          std::max<uint64_t>(1, *actual_rows_opt / threshold);
      if (scaled < static_cast<uint64_t>(num_workers)) {
        RSQL_LOG(EXEC, DEBUG, "aqe_gather_dop_adjusted",
                 KV("actual_rows", *actual_rows_opt),
                 KV("threshold", threshold),
                 KV("planned_workers", num_workers),
                 KV("effective_workers", scaled));
        num_workers = static_cast<uint32_t>(scaled);
      }
    }
  }
  if (num_workers <= 1) {
    return false;
  }

  // Reserve ring-buffer chunk memory BEFORE calling `CreateGlobalSourceState()`
  // so tight-budget serial fallbacks (`return false`) never run destructive
  // coordinator state handoffs (e.g. spilled `HashAggSource` / `DistinctSource`
  // moving `state_->pending_partitions`) before failing back to `GetData()`.
  std::unique_ptr<ParallelGatherState, ParallelGatherDeleter> g(
      new ParallelGatherState(exec_ctx_));
  g->output_types = operators_.empty() ? source_->OutputTypes()
                                       : operators_.back()->OutputTypes();

  uint64_t per_chunk_bytes = 0;
  {
    DataChunk sample_chunk;
    sample_chunk.Initialize(g->output_types, kStandardVectorSize);
    per_chunk_bytes = EstimateChunkMemoryBytes(sample_chunk);
    sample_chunk.Clear();
  }

  uint64_t budget_ceiling = std::numeric_limits<uint64_t>::max();
  if (exec_ctx_->services.memory_pool != nullptr &&
      exec_ctx_->services.memory_pool->MaxQueryMemoryBytes() > 0u) {
    const RootMemoryPool* root = exec_ctx_->services.memory_pool;
    const uint64_t tier_cap =
        (g->tracker.MemClass() == MemoryClass::STANDARD &&
         root->OlapCapBytes() > 0u)
            ? root->OlapCapBytes()
            : root->MaxQueryMemoryBytes();
    const uint64_t used = root->TotalTrackedBytes();
    const uint64_t avail = (tier_cap > used) ? (tier_cap - used) : 0u;
    budget_ceiling = avail / 2u;
  }

  size_t cur_cap =
      std::clamp<size_t>(static_cast<size_t>(num_workers) * 2u, 4u, 16u);
  uint32_t cur_workers = num_workers;
  while (per_chunk_bytes > 0u) {
    const size_t chunks = cur_cap + cur_workers + 1u;
    const uint64_t est = static_cast<uint64_t>(chunks) * per_chunk_bytes;
    if (est <= budget_ceiling) {
      break;
    }
    if (cur_cap > 2u) {
      cur_cap = std::max<size_t>(2u, cur_cap / 2u);
      continue;
    }
    if (cur_workers > 2u) {
      --cur_workers;
      continue;
    }
    break;
  }

  const size_t est_chunks = cur_cap + cur_workers + 1u;
  const uint64_t est_ring_bytes =
      static_cast<uint64_t>(est_chunks) * per_chunk_bytes;
  if (est_ring_bytes > 0u &&
      (est_ring_bytes > budget_ceiling ||
       !g->tracker.TryReserveNonSpillable(est_ring_bytes))) {
    RecordFlightEvent(LogComp::EXEC, FlightEvent::PARALLEL_GATHER_FALLBACK,
                      static_cast<int64_t>(num_workers),
                      static_cast<int64_t>(est_ring_bytes),
                      static_cast<int64_t>(budget_ceiling));
    RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000,
                        "parallel_gather_memory_serial_fallback",
                        KV("planned_workers", num_workers),
                        KV("cur_workers", cur_workers), KV("cur_cap", cur_cap),
                        KV("est_ring_bytes", est_ring_bytes),
                        KV("budget_ceiling", budget_ceiling));
    return false;
  }
  g->reserved_ring_bytes = est_ring_bytes;

  const size_t required_partition_keys =
      (!operators_.empty() && operators_[0] != nullptr)
          ? operators_[0]->RequiredSourcePartitionKeyCount()
          : 0;
  const ParallelSourceRequest source_req{
      cur_workers, required_partition_keys, /*for_streaming_gather=*/true};

  auto gs_res = source_->CreateGlobalSourceState(source_req);
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  std::shared_ptr<GlobalSourceState> global_state = std::move(gs_res.value());
  if (global_state == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::TryInitParallelGather: null GlobalSourceState");
  }

  if (global_state->IsShortCircuited()) {
    global_state->Close();
    source_->Close();
    stream_.source_short_circuited = true;
    return false;
  }

  const uint32_t effective_workers =
      std::min(cur_workers, global_state->EffectiveWorkers(cur_workers));
  if (effective_workers <= 1) {
    // Sources returning `EffectiveWorkers <= 1` (including single-partition
    // `HashAggSource` / `DistinctSource`) preserve sequential state untouched.
    global_state->Close();
    return false;
  }

  g->global_state = std::move(global_state);
  g->effective_workers = effective_workers;
  g->fair_key = exec_ctx_->services.scheduler->NextFairKey();
  g->capacity = std::min(
      cur_cap,
      std::clamp<size_t>(static_cast<size_t>(effective_workers) * 2u, 4u, 16u));
  g->high_water = g->capacity;
  g->low_water = std::max<size_t>(1u, g->capacity / 2u);
  g->remaining_workers = effective_workers;

  for (const auto& op : operators_) {
    if (op != nullptr && op->NeedsParallelDrain()) {
      g->has_coordinator_drain = true;
      break;
    }
  }

  const size_t pool_chunks = g->capacity + effective_workers + 1u;
  const uint64_t ring_bytes =
      static_cast<uint64_t>(pool_chunks) * per_chunk_bytes;
  if (g->reserved_ring_bytes > ring_bytes) {
    g->tracker.Release(g->reserved_ring_bytes - ring_bytes);
    g->reserved_ring_bytes = ring_bytes;
  }

  // Pre-allocate bounded chunk free-list (`capacity + effective_workers + 1`)
  // so steady-state streaming Gather performs zero per-chunk heap allocations.
  g->free_chunks.resize(pool_chunks);
  for (DataChunk& c : g->free_chunks) {
    c.Initialize(g->output_types, kStandardVectorSize);
  }

  g->slots.resize(effective_workers);
  for (uint32_t wid = 0; wid < effective_workers; ++wid) {
    auto& slot = g->slots[wid];
    slot.source = source_->CreateWorkerSource(g->global_state, wid);
    if (slot.source == nullptr) {
      for (uint32_t prev = 0; prev < wid; ++prev) {
        ParallelGatherState::CloseWorkerSlot(&g->slots[prev]);
      }
      g->global_state->Close();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::TryInitParallelGather: CreateWorkerSource returned null");
    }

    slot.ops.reserve(operators_.size());
    std::vector<PhysicalOperator*> op_ptrs;
    op_ptrs.reserve(operators_.size());

    for (size_t j = 0; j < operators_.size(); ++j) {
      auto cloned = operators_[j]->CloneForWorker();
      if (cloned == nullptr) {
        for (uint32_t prev = 0; prev <= wid; ++prev) {
          ParallelGatherState::CloseWorkerSlot(&g->slots[prev]);
        }
        g->global_state->Close();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Pipeline::TryInitParallelGather: CloneForWorker returned null");
      }
      op_ptrs.push_back(cloned.get());
      slot.ops.push_back(std::move(cloned));
    }

    PipelineDriverConfig dcfg;
    dcfg.source = slot.source.get();
    dcfg.source_plan = source_plan_node_;
    dcfg.ops = op_ptrs;
    dcfg.op_plan_nodes = op_plan_nodes_;
    dcfg.exec_ctx = exec_ctx_;
    dcfg.telemetry = telemetry_;
    dcfg.drain_policy = DriverDrainPolicy::WORKER_LOCAL_ONLY;
    dcfg.batch_capacity = kStandardVectorSize;
    dcfg.record_touched_flags = false;
    slot.driver = std::make_unique<PipelineDriver>(dcfg);

    slot.paused_for_backpressure = true;
  }

  gather_ = std::move(g);
  stream_.initialized = true;

  // Launch the initial bounded bursts across all workers (`<= 2` chunks per
  // turn, yielding immediately when `ready_queue.size() >= high_water`).
  std::unique_lock<std::mutex> lk(gather_->mu);
  ParallelGatherState::DispatchPausedWorkers(gather_.get(), &lk, exec_ctx_);
  return true;
}

void Pipeline::CloseParallelGather() noexcept {
  if (gather_ == nullptr) {
    return;
  }

  ParallelGatherState* g = gather_.get();
  g->cancelled.store(true, std::memory_order_release);

  {
    std::unique_lock<std::mutex> lk(g->mu);
    g->not_empty_cv.notify_all();
    if (g->active_in_flight > 0) {
      lk.unlock();
      {
        ScopedBlockingWait blocking_wait;
        lk.lock();
        g->idle_cv.wait(lk, [&]() { return g->active_in_flight == 0; });
        lk.unlock();
      }
    }
  }

  for (auto& slot : g->slots) {
    ParallelGatherState::CloseWorkerSlot(&slot);
  }

  if (telemetry_ != nullptr && !g->workers_telemetry_recorded) {
    g->workers_telemetry_recorded = true;
    const PhysicalPlanNode* primary =
        (source_ != nullptr && source_->ParallelPrimaryPlanNode() != nullptr)
            ? source_->ParallelPrimaryPlanNode()
            : source_plan_node_;
    if (primary != nullptr) {
      telemetry_->RecordWorkersUsed(primary, g->effective_workers);
    }
    if (source_ != nullptr && source_->ParallelExtraExprPlanNode() != nullptr) {
      telemetry_->RecordWorkersUsed(source_->ParallelExtraExprPlanNode(),
                                    g->effective_workers);
    }
    for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
      if (op_node != nullptr) {
        telemetry_->RecordWorkersUsed(op_node, g->effective_workers);
      }
    }
  }

  if (g->global_state != nullptr) {
    g->global_state->Close();
  }
  if (source_ != nullptr) {
    source_->Close();
  }

  g->ReleaseRingBuffers();
  gather_.reset();
}

Result<std::optional<SourceResult>> Pipeline::PullNextChunkParallelGather(
    DataChunk* out_chunk) {
  ParallelGatherState* g = gather_.get();

  // Recycle the previous consumer-owned chunk back to `free_chunks` once the
  // caller has dropped its `out_chunk` reference (`out_chunk->Clear()` ran at
  // the top of `PullNextChunk`).
  if (g->has_consumer_chunk) {
    g->consumer_chunk.Reset();
    std::lock_guard<std::mutex> lk(g->mu);
    g->free_chunks.push_back(std::move(g->consumer_chunk));
    g->has_consumer_chunk = false;
  }

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        CloseStream();
        return st;
      }
    }

    size_t help_wid = g->slots.size();
    {
      std::unique_lock<std::mutex> lk(g->mu);

      if (g->has_error) {
        Status err = g->first_error;
        lk.unlock();
        CloseStream();
        return err;
      }

      if (!g->ready_queue.empty()) {
        g->consumer_chunk = std::move(g->ready_queue.front());
        g->ready_queue.pop_front();
        g->has_consumer_chunk = true;

        if (g->ready_queue.size() <= g->low_water &&
            !g->cancelled.load(std::memory_order_acquire)) {
          ParallelGatherState::DispatchPausedWorkers(g, &lk, exec_ctx_);
        }
        lk.unlock();
        out_chunk->Reference(g->consumer_chunk);
        return std::optional<SourceResult>{SourceResult::HAVE_MORE_OUTPUT};
      }

      if (g->remaining_workers == 0) {
        const bool need_drain = g->has_coordinator_drain;
        lk.unlock();

        // Tear down Gather workers and `global_state`, keeping coordinator
        // `operators_` open if a post-gather `Drain()` pass is required (e.g.,
        // `LEFT`/`FULL` unmatched build rows or spilled Grace-Hash partitions).
        CloseParallelGather();

        if (!need_drain) {
          CloseStream();
          return std::optional<SourceResult>{SourceResult::FINISHED};
        }

        // Hand off directly into a drain-only `PipelineDriver` over coordinator
        // `operators_` and return `std::nullopt` so `PullNextChunk()` seamlessly
        // streams coordinator post-EOF drain batches.
        std::vector<PhysicalOperator*> op_ptrs;
        op_ptrs.reserve(operators_.size());
        for (const auto& op : operators_) {
          op_ptrs.push_back(op.get());
        }

        if (stream_.driver == nullptr) {
          PipelineDriverConfig dcfg;
          dcfg.source = nullptr;
          dcfg.source_plan = source_plan_node_;
          dcfg.ops = op_ptrs;
          dcfg.op_plan_nodes = op_plan_nodes_;
          dcfg.exec_ctx = exec_ctx_;
          dcfg.telemetry = telemetry_;
          dcfg.drain_policy = DriverDrainPolicy::ALL_OPERATORS;
          dcfg.batch_capacity = kStandardVectorSize;
          dcfg.initial_drain_op_idx = 0;
          dcfg.record_touched_flags = true;
          stream_.driver = std::make_unique<PipelineDriver>(dcfg);
        } else {
          stream_.driver->EnterDrainOnlyMode(/*drain_op_idx=*/0,
                                             kStandardVectorSize);
        }

        return std::optional<SourceResult>{std::nullopt};
      }

      // Queue is empty and workers remain: wake any backpressure-paused workers.
      ParallelGatherState::DispatchPausedWorkers(g, &lk, exec_ctx_);

      if (!g->ready_queue.empty() || g->remaining_workers == 0 || g->has_error) {
        continue;
      }

      if (g->active_in_flight == 0) {
        // Pool is shutting down or refused submission: coordinator executes 1
        // burst inline to guarantee deadlock-free forward progress.
        for (size_t wid = 0; wid < g->slots.size(); ++wid) {
          if (!g->slots[wid].finished && !g->slots[wid].in_flight) {
            g->slots[wid].in_flight = true;
            g->slots[wid].paused_for_backpressure = false;
            ++g->active_in_flight;
            help_wid = wid;
            break;
          }
        }
      } else {
        // Release `g->mu` strictly before entering `ScopedBlockingWait` so
        // `CooperativeScheduler::mu_` never nests inside `g->mu`.
        lk.unlock();
        {
          ScopedBlockingWait blocking_wait;
          lk.lock();
          g->not_empty_cv.wait(lk, [&]() {
            return !g->ready_queue.empty() || g->remaining_workers == 0 ||
                   g->has_error || g->active_in_flight == 0 ||
                   g->cancelled.load(std::memory_order_acquire);
          });
          lk.unlock();
        }
        continue;
      }
    }

    if (help_wid < g->slots.size()) {
      ParallelGatherState::RunWorkerBurst(g, help_wid, /*on_pool_thread=*/false,
                                          exec_ctx_);
    }
  }
}

}  // namespace rocksql
