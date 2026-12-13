#pragma once

// =============================================================================
// execution/pipeline_driver.hpp — Unified Iterative Push/Pull/Drain Driver
// =============================================================================
//
// Consolidates rocksql's linear pipeline execution loops (sequential Execute,
// sequential PullNextChunk, parallel worker main loop, parallel concurrent
// drain worker, coordinator post-parallel drain, and Yield-on-Full streaming
// Gather worker) into a single iterative state machine (`PipelineDriver`).
//
// Header isolation contract (Rule 2r):
//   This header intentionally depends ONLY on `execution/pipeline.hpp` and
//   `execution/operator_base.hpp` — NEVER on `execution/operator.hpp` or any
//   `execution/operators/*` concrete operator header.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "common/base/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {

namespace detail {

// Returns true iff any expression directly attached to `node` contains a
// nested `BoundSubqueryExpr` or a `VOLATILE` scalar function (`nextval`,
// `random`, `gen_random_uuid`, etc.), making the stage ineligible for
// multi-worker morsel parallelization.
[[nodiscard]] bool PlanNodeHasUnsafeParallelExpr(
    const PhysicalPlanNode* node) noexcept;

// Lock-free stage-local telemetry accumulator populated across all batches of
// a driver execution and committed ONCE to `PipelineTelemetryTable` via
// `AddStatsBatch()`.
struct LocalTelemetry {
  uint64_t src_rows = 0;
  double src_ms = 0.0;
  bool src_touched = false;

  std::vector<uint64_t> op_rows;
  std::vector<double> op_ms;
  std::vector<uint8_t> op_touched;

  double sink_ms = 0.0;
  bool sink_touched = false;
  bool flushed = false;
};

// Commits accumulated `LocalTelemetry` to `telemetry` in a single batch lock
// acquisition. Idempotent (`local->flushed` guard) and noexcept.
void FlushLocalTelemetry(PipelineTelemetryTable* telemetry,
                         const PhysicalPlanNode* source_plan,
                         std::span<const PhysicalPlanNode* const> op_plans,
                         const PhysicalPlanNode* sink_plan,
                         LocalTelemetry* local,
                         bool record_touched_flags) noexcept;

}  // namespace detail

// Controls which operators participate in post-EOF `Drain()` once the upstream
// source is exhausted or an upstream operator returns `FINISHED`.
enum class DriverDrainPolicy : uint8_t {
  // Drain every operator at index `>= drain_op_idx_` (sequential `Execute`,
  // sequential `PullNextChunk`, and parallel coordinator drain).
  ALL_OPERATORS,

  // Drain only operators declaring `NeedsWorkerLocalDrain() == true` (parallel
  // worker main loop, concurrent drain worker, and parallel Gather worker).
  WORKER_LOCAL_ONLY,
};

// Non-owning configuration passed to `PipelineDriver`.
// Lifetime contract: `source`, every pointer in `ops`, `exec_ctx`, and
// `telemetry` MUST outlive the `PipelineDriver` instance (or remain valid until
// `Close()` completes).
struct PipelineDriverConfig {
  // Upstream source (`nullptr` when starting directly in drain-only mode, such
  // as AQE-1 partial short-circuit or coordinator post-parallel drain).
  PhysicalSource* source = nullptr;
  const PhysicalPlanNode* source_plan = nullptr;

  // Ordered operator chain `ops[0 .. N-1]` and parallel plan-node telemetry
  // tags. `op_plan_nodes` may be empty when telemetry is disabled.
  std::span<PhysicalOperator* const> ops;
  std::span<const PhysicalPlanNode* const> op_plan_nodes;

  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  DriverDrainPolicy drain_policy = DriverDrainPolicy::ALL_OPERATORS;

  // Stage buffer capacity (`1..kStandardVectorSize`); `0` defaults to
  // `kStandardVectorSize`.
  size_t batch_capacity = kStandardVectorSize;

  // First operator index eligible for post-EOF `Drain()` when starting in
  // drain-only mode (`source == nullptr`). Ignored when `source != nullptr`
  // (pull mode always starts with `drain_op_idx_ = 0`).
  size_t initial_drain_op_idx = 0;

  // When true, records `touched` flags on `LocalTelemetry` so sequential
  // operators that emit 0 rows still flush timing cleanly; when false
  // (parallel workers), flushes only non-zero deltas to minimize contention.
  bool record_touched_flags = true;
};

// Lightweight `PhysicalSource` adapter wrapping a concurrent parallel drain
// operator (e.g. a Grace-Hash partition drain worker) so `PipelineDriver` can
// drive its `Drain()` stream through downstream cloned operators and into a
// worker-local sink without a separate loop.
class DrainOpSourceAdapter final : public PhysicalSource {
 public:
  explicit DrainOpSourceAdapter(PhysicalOperator* drain_op) noexcept
      : drain_op_(drain_op) {}

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* out_chunk) override {
    auto res = drain_op_->Drain(out_chunk);
    if (!res.ok()) {
      return res.status();
    }
    return (res.value() == OperatorResult::HAVE_MORE_OUTPUT)
               ? SourceResult::HAVE_MORE_OUTPUT
               : SourceResult::FINISHED;
  }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return drain_op_->OutputTypes();
  }

  void Close() noexcept override {
    if (drain_op_ != nullptr) {
      drain_op_->Close();
    }
  }

 private:
  PhysicalOperator* drain_op_ = nullptr;
};

// Single iterative Push/Pull/Drain state machine backing every linear pipeline
// execution path in rocksql.
//
// Key invariants preserved across all callers:
//   1. Reverse-order `Reset()`: before refilling `op_chunks_[k]` (or
//      `source_chunk_`), resets `op_chunks_[N-1]` down to `op_chunks_[k]` so
//      downstream zero-copy `Reference()` / `ReferenceAndSlice()` handles drop
//      `VectorBuffer::use_count()` back to `1` before writing.
//   2. `OperatorResult::FINISHED`: marks `op_finished_[j] = 1`, clears
//      `op_has_more_[0..j-1]`, advances `drain_op_idx_ = max(drain_op_idx_,
//      j + 1)`, stops upstream pulling, and still forwards `op_chunks_[j]`
//      through `ops_[j+1..N-1]` (including downstream `HAVE_MORE_OUTPUT`
//      resumption and post-EOF `Drain()`).
//   3. `SinkResult::FINISHED`: stops `RunToSink()` immediately without pulling
//      or draining any further upstream work.
//   4. Cooperative cancellation: checks `exec_ctx_->CheckCancelled()` before
//      every source `GetData()`, operator `Execute()`, and operator `Drain()`.
class PipelineDriver {
 public:
  explicit PipelineDriver(PipelineDriverConfig cfg);

  PipelineDriver(const PipelineDriver&) = delete;
  PipelineDriver& operator=(const PipelineDriver&) = delete;
  PipelineDriver(PipelineDriver&&) = delete;
  PipelineDriver& operator=(PipelineDriver&&) = delete;

  // Advances the pipeline by at most one non-empty output batch and exposes it
  // via zero-copy `out_chunk->Reference(tail)`.
  //   - `SourceResult::HAVE_MORE_OUTPUT`: `*out_chunk` holds `> 0` rows valid
  //     until the next `NextChunk()` / `Close()` call.
  //   - `SourceResult::FINISHED`: pipeline exhausted; `*out_chunk` is empty.
  [[nodiscard]] Result<SourceResult> NextChunk(DataChunk* out_chunk);

  // Advances the pipeline by at most one non-empty output batch and swaps the
  // tail buffer directly into `*out_recycled` (taking back the caller's empty
  // pre-initialized buffer with zero heap allocation). When `!ops_.empty()`,
  // calls `out_recycled->DetachSharedBuffers()` so the chunk is safe to send
  // across a thread boundary (e.g. `ParallelGatherState::ready_queue`).
  [[nodiscard]] Result<SourceResult> NextChunkSwap(DataChunk* out_recycled);

  // Drives the pipeline to completion into `sink`, honoring
  // `SinkResult::FINISHED` (immediate early stop) and accumulating sink
  // `Consume()` timing into `LocalTelemetry` under `sink_plan`.
  // Does NOT call `sink->Finalize()` (caller controls finalization ordering).
  [[nodiscard]] Status RunToSink(PhysicalSink* sink,
                                 const PhysicalPlanNode* sink_plan);

  // Transitions an existing driver into drain-only mode starting at
  // `drain_op_idx` with chunk capacity `new_batch_capacity` (used when
  // `PullNextChunk()` hands off from `ParallelGatherState` to coordinator
  // post-parallel drain).
  void EnterDrainOnlyMode(size_t drain_op_idx, size_t new_batch_capacity);

  // Adds post-loop sink `Finalize()` duration onto `LocalTelemetry` before
  // `FlushTelemetry()` so sequential `Execute()` still commits all stage
  // telemetry in a single `AddStatsBatch()` call.
  void RecordSinkFinalizeTiming(const PhysicalPlanNode* sink_plan,
                                double elapsed_ms) noexcept;

  // Flushes accumulated `LocalTelemetry` once to `telemetry_`. Idempotent.
  void FlushTelemetry() noexcept;

  // Flushes telemetry, optionally closes `ops_` (before `source_`), and clears
  // intermediate `DataChunk` stage buffers. Idempotent & noexcept.
  void Close(bool close_operators = true) noexcept;

  [[nodiscard]] bool finished() const noexcept { return finished_; }

 private:
  // Core single-step engine shared by `NextChunk()`, `NextChunkSwap()`, and
  // `RunToSink()`. Returns a pointer to the non-empty tail chunk on
  // `HAVE_MORE_OUTPUT`, or `nullptr` once the pipeline is exhausted.
  [[nodiscard]] Result<DataChunk*> StepChunk();

  void EnsureInitialized();

  PhysicalSource* source_ = nullptr;
  const PhysicalPlanNode* source_plan_ = nullptr;
  std::vector<PhysicalOperator*> ops_;
  std::vector<const PhysicalPlanNode*> op_plan_nodes_;
  const PhysicalPlanNode* sink_plan_ = nullptr;

  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  DriverDrainPolicy drain_policy_ = DriverDrainPolicy::ALL_OPERATORS;
  size_t batch_capacity_ = kStandardVectorSize;
  bool record_touched_flags_ = true;

  bool initialized_ = false;
  bool closed_ = false;
  bool source_exhausted_ = false;
  bool finished_ = false;
  size_t drain_op_idx_ = 0;

  DataChunk source_chunk_;
  std::vector<DataChunk> op_chunks_;
  std::vector<uint8_t> op_has_more_;
  std::vector<uint8_t> op_finished_;
  detail::LocalTelemetry local_tel_;

  // Per-driver amortized runtime workload checkpoint state (zero clock
  // syscalls on single-chunk OLTP paths; yields cooperatively once demoted).
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
};

}  // namespace rocksql
