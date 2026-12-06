#pragma once

// =============================================================================
// execution/pipeline.hpp — Vectorized Push Pipeline, DAG Executor & Telemetry
// =============================================================================
//
// Defines rocksql's push-based vectorized execution framework:
//
//   - `Pipeline`:
//       Executes a single linear stage (`Source -> [Op...] -> Sink`), pumping
//       `DataChunk` batches (`<= 1024` rows) from source to sink, supporting
//       zero-row empty batch skipping (`PhysicalFilter`), early termination
//       (`OperatorResult::FINISHED` from `PhysicalLimit`), and fan-out looping
//       (`OperatorResult::HAVE_MORE_OUTPUT` for multi-chunk operators).
//
//   - `PipelineExecutor`:
//       Executes a topologically ordered DAG of `Pipeline` stages (`child
//       dependency pipelines` first, `root query pipeline` last) connected by
//       shared breaker state (`HashAggState`, `SortState`, `DistinctState`).
//       Optionally collects per-`PhysicalPlanNode` `OperatorTelemetry`
//       (`actual_rows`, `elapsed_ms`) for `EXPLAIN ANALYZE`, accumulating time
//       across both Sink and Source ends of pipeline breakers.
//
//   - `PipelineBuilder`:
//       `Build(...)` constructs single-pipeline plans (`SELECT`/`DML`).
//       `BuildExecutor(...)` lowers multi-pipeline physical plan trees into
//       an executable `PipelineExecutor` DAG.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Catalog;
class PhysicalDelete;
class PhysicalInsert;
class PhysicalUpdate;
class Transaction;
struct DmlReturningState;
struct HashJoinState;

namespace detail {

// Shared telemetry registry owned by `PipelineExecutor` and updated in O(1)
// by every `Pipeline` stage when `collect_telemetry == true`.
// Preserves deterministic insertion order in `records` so `EXPLAIN ANALYZE`
// receives stable per-node entries even when zero rows flow through a stage.
struct PipelineTelemetryTable {
  // Single per-node row/timing increment committed in bulk by
  // `AddStatsBatch()` under one mutex acquisition.
  struct StatDelta {
    const PhysicalPlanNode* node = nullptr;
    uint64_t rows = 0;
    double elapsed_ms = 0.0;
  };

  mutable std::mutex mu;
  std::vector<OperatorTelemetry> records;
  std::unordered_map<const PhysicalPlanNode*, size_t> index_by_node;

  size_t Register(const PhysicalPlanNode* node);
  void IncrementLoops(const PhysicalPlanNode* node, uint64_t delta = 1);
  void AddStats(const PhysicalPlanNode* node, uint64_t rows, double elapsed_ms);
  void AddStatsBatch(std::span<const StatDelta> deltas);
  void RecordMemoryStats(const PhysicalPlanNode* node,
                         uint64_t peak_memory_bytes,
                         uint64_t spilled_bytes_delta,
                         uint32_t spill_runs_delta,
                         uint64_t spilled_uncompressed_bytes_delta = 0);
  void RecordWorkersUsed(const PhysicalPlanNode* node, uint32_t workers);
  void AddRfFilteredRows(const PhysicalPlanNode* node, uint64_t rows);
  void RecordAqeAction(const PhysicalPlanNode* node, uint8_t aqe_flag);
  void AddProfileStats(const PhysicalPlanNode* node, double io_wait_ms,
                       double lock_wait_ms, uint64_t multiget_calls,
                       uint64_t multiget_keys, uint64_t block_cache_hits,
                       uint64_t block_cache_misses,
                       uint64_t storage_bytes_read);

 private:
  size_t RegisterLocked(const PhysicalPlanNode* node);
};

}  // namespace detail

// Single linear vectorized execution pipeline (`Source -> [Op...] -> Sink`).
class Pipeline {
 public:
  // Constructs a standalone pipeline without telemetry instrumentation.
  Pipeline(std::unique_ptr<PhysicalSource> source,
           std::vector<std::unique_ptr<PhysicalOperator>> operators,
           std::unique_ptr<PhysicalSink> sink);

  // Constructs a telemetry-aware pipeline stage used by `PipelineExecutor`.
  // Any `PhysicalPlanNode*` tag may be `nullptr` (e.g., `QueryResultSink` has
  // no corresponding `PhysicalPlanNode`). `exec_ctx` is a non-owning pointer
  // to the effective `ExecContext` owned by `PipelineExecutor` (or `nullptr`
  // in standalone unit tests) used for cooperative cancellation checkpoints.
  Pipeline(std::unique_ptr<PhysicalSource> source,
           std::vector<std::unique_ptr<PhysicalOperator>> operators,
           std::unique_ptr<PhysicalSink> sink,
           const PhysicalPlanNode* source_plan_node,
           std::vector<const PhysicalPlanNode*> op_plan_nodes,
           const PhysicalPlanNode* sink_plan_node,
           detail::PipelineTelemetryTable* telemetry,
           const ExecContext* exec_ctx = nullptr);

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&& other) noexcept;
  Pipeline& operator=(Pipeline&& other) noexcept;

  // Ensures any open streaming `PhysicalOperator` / `PhysicalSource` iterators
  // are released deterministically even if a partially drained `Pipeline` is
  // destroyed early (e.g., on `ClosePortal`, `ROLLBACK`, or disconnect).
  ~Pipeline() noexcept;

  // Pulls batches from `source_` until exhausted or terminated, pushing each
  // non-empty transformed batch through `operators_` (including multi-chunk
  // `HAVE_MORE_OUTPUT` loops) into `sink_`, and finalizing `sink_` at the end.
  [[nodiscard]] Status Execute();

  // Pull-steppable streaming entrypoint: initializes reusable stage buffers on
  // first call and emits at most ONE non-empty transformed `DataChunk`
  // (`<= kStandardVectorSize` rows) from `source_ -> operators_` without
  // invoking `sink_`.
  //   - Returns `SourceResult::HAVE_MORE_OUTPUT` with `out_chunk->size() > 0`
  //     when a batch is produced (zero-copy via `DataChunk::Reference`).
  //   - Returns `SourceResult::FINISHED` with `out_chunk->size() == 0` once
  //     exhausted or terminated early (e.g., `PhysicalLimit`), after calling
  //     `CloseStream()`.
  //   - On any error, calls `CloseStream()` before returning.
  [[nodiscard]] Result<SourceResult> PullNextChunk(DataChunk* out_chunk);

  // Idempotently closes all streaming operators and `source_` (releasing all
  // active `TxnIterator`s) and marks the stream finished so subsequent
  // `PullNextChunk()` calls never re-enter a closed source iterator.
  void CloseStream() noexcept;

  [[nodiscard]] PhysicalSink* sink() const noexcept { return sink_.get(); }

  // Binds the effective `ExecContext` owned by this standalone pipeline so its
  // raw `exec_ctx_` pointers inside `source_` / `operators_` / `sink_` and on
  // the `Pipeline` itself outlive every stage component cleanly.
  void SetOwnedExecContext(std::shared_ptr<ExecContext> exec_ctx) noexcept {
    owned_exec_ctx_ = std::move(exec_ctx);
    exec_ctx_ = owned_exec_ctx_.get();
  }

  // Attaches a non-owning `ExecContext` pointer (e.g. owned by
  // `PipelineExecutor`) for cooperative cancellation checks inside `Execute()`.
  void SetExecContext(const ExecContext* exec_ctx) noexcept {
    exec_ctx_ = exec_ctx;
  }

  // Caps intra-pipeline parallelism to at most `cap` workers (`0` = no extra
  // cap beyond `exec_ctx_->max_parallel_workers`). Used by the DAG scheduler
  // so concurrent sibling branches respect the query's total worker budget.
  void SetWorkerBudgetOverride(uint32_t cap) noexcept {
    worker_budget_override_ = cap;
  }

  // Returns true iff this pipeline's streaming `PullNextChunk()` cursor is
  // currently driven by the Yield-on-Full bounded `ParallelGatherState`.
  [[nodiscard]] bool IsUsingParallelGather() const noexcept {
    return gather_ != nullptr;
  }

  // Sentinel `guarded_op_idx` indicating the entire pipeline (e.g. a probe
  // dependency pipeline) can short-circuit straight to `sink_->Finalize()`.
  static constexpr size_t kGuardWholePipeline =
      std::numeric_limits<size_t>::max();

  // Stage-boundary AQE-1 guard: when `state` belongs to an `INNER` / `SEMI`
  // `HashJoin` whose build side finalized with 0 valid hash keys, this
  // pipeline skips scanning `source_` and `operators_[0 .. guarded_op_idx]`
  // and jumps directly to post-EOF draining starting at `guarded_op_idx + 1`
  // (or straight to `sink_->Finalize()` / `FINISHED` when no downstream
  // operators exist).
  struct EmptyBuildGuard {
    std::shared_ptr<HashJoinState> state;
    const PhysicalPlanNode* plan_node = nullptr;
    size_t guarded_op_idx = kGuardWholePipeline;
  };

  void AddEmptyBuildGuard(std::shared_ptr<HashJoinState> state,
                          const PhysicalPlanNode* plan_node,
                          size_t guarded_op_idx = kGuardWholePipeline) {
    if (state != nullptr) {
      empty_build_guards_.push_back(
          EmptyBuildGuard{std::move(state), plan_node, guarded_op_idx});
    }
  }

 private:
  // Lock-free stage-local telemetry accumulator populated across all batches
  // of a sequential `Execute()`, streaming `PullNextChunk()`, or parallel
  // coordinator drain pass and flushed ONCE via `FlushLocalTelemetry()`.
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

  // Persistent per-stage cursor state enabling `PullNextChunk()` to pause and
  // resume cleanly across arbitrary chains of `Filter`, `Projection`, `Limit`,
  // and `HAVE_MORE_OUTPUT` fan-out operators (`HashJoinProbe`, `INLJ`).
  struct StreamState {
    bool initialized = false;
    bool closed = false;
    bool source_exhausted = false;
    bool finished = false;
    size_t drain_op_idx = 0;
    DataChunk source_chunk;
    std::vector<DataChunk> op_chunks;
    std::vector<uint8_t> op_has_more;
    std::vector<uint8_t> op_finished;
    LocalTelemetry local_tel;
  };

  void FlushLocalTelemetry(LocalTelemetry* local) noexcept;
  [[nodiscard]] Status PushThroughOperators(size_t op_idx,
                                            const DataChunk& input,
                                            std::vector<DataChunk>* op_chunks,
                                            size_t* finished_cutoff,
                                            LocalTelemetry* local_tel);
  [[nodiscard]] bool CanParallelizePipeline() const noexcept;
  [[nodiscard]] bool CanParallelizeStreamingGather() const noexcept;
  // Computes the sequential `DataChunk` capacity (`1..kStandardVectorSize`)
  // from `source_->PreferredBatchCapacity()` when every operator in
  // `operators_` is non-expanding (`IsNonExpanding() == true`). Uses virtual
  // dispatch with zero `dynamic_cast`.
  [[nodiscard]] size_t ComputeSequentialBatchCapacity() const noexcept;
  [[nodiscard]] std::optional<size_t>
  FindEmptyBuildShortCircuitDrainStart() noexcept;
  // Attempts parallel execution with up to `num_workers` workers. Returns
  // `true` when the pipeline ran (or short-circuited) via the parallel path,
  // or `false` when `GlobalSourceState::EffectiveWorkers <= 1` triggered a
  // zero-allocation fallback to the sequential path (Guardrails G1/G2).
  [[nodiscard]] Result<bool> ExecuteParallel(uint32_t num_workers);

  struct ParallelGatherState;
  struct MovePreparedTag {};
  Pipeline(Pipeline&& other, MovePreparedTag) noexcept;
  [[nodiscard]] static Pipeline&& PrepareForMove(Pipeline&& other) noexcept;
  [[nodiscard]] Result<bool> TryInitParallelGather();
  [[nodiscard]] Result<std::optional<SourceResult>> PullNextChunkParallelGather(
      DataChunk* out_chunk);
  void CloseParallelGather() noexcept;

  // Declared BEFORE `source_`, `operators_`, `sink_` so operators see a valid
  // `ExecContext` throughout construction and destruction.
  std::shared_ptr<ExecContext> owned_exec_ctx_;
  const ExecContext* exec_ctx_ = nullptr;

  std::unique_ptr<PhysicalSource> source_;
  std::vector<std::unique_ptr<PhysicalOperator>> operators_;
  std::unique_ptr<PhysicalSink> sink_;

  const PhysicalPlanNode* source_plan_node_ = nullptr;
  std::vector<const PhysicalPlanNode*> op_plan_nodes_;
  const PhysicalPlanNode* sink_plan_node_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  std::vector<EmptyBuildGuard> empty_build_guards_;

  bool execute_called_ = false;
  uint32_t worker_budget_override_ = 0;
  StreamState stream_;
  std::unique_ptr<ParallelGatherState> gather_;
};

// Executes a topologically ordered multi-pipeline DAG for queries and DML.
class PipelineExecutor {
 public:
  // Dependency and scheduling metadata for one DAG stage.
  struct StageMeta {
    // Indices of upstream stages that MUST finish before this stage starts.
    std::vector<size_t> deps;
    // Forces exclusive coordinator execution (`active_bg_count == 0`) for DML,
    // locking, recursive/dependent/virtual/subquery/volatile stages, or active
    // uncommitted transaction writes.
    bool must_run_serial = false;
    // Marks `HashJoinBuildSink` stages so AQE-1 `EmptyBuildGuard` scoping
    // keeps sibling dimension builds disjoint in star joins.
    bool is_hash_join_build = false;
  };

  // Explicit DAG stage combining a `Pipeline` with its dependency metadata.
  struct PipelineStage {
    std::unique_ptr<Pipeline> pipeline;
    std::vector<size_t> deps;
    bool must_run_serial = false;
    bool is_hash_join_build = false;
  };

  PipelineExecutor(
      std::vector<std::unique_ptr<Pipeline>> pipelines,
      std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
      detail::PipelineTelemetryTable* active_telemetry,
      std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
      const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
      PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
      PhysicalDelete* delete_sink,
      std::shared_ptr<DmlReturningState> dml_returning_state = nullptr);

  PipelineExecutor(
      std::vector<PipelineStage> stages,
      std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
      detail::PipelineTelemetryTable* active_telemetry,
      std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
      const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
      PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
      PhysicalDelete* delete_sink,
      std::shared_ptr<DmlReturningState> dml_returning_state = nullptr,
      bool is_heavy_olap = false);

  PipelineExecutor(const PipelineExecutor&) = delete;
  PipelineExecutor& operator=(const PipelineExecutor&) = delete;
  PipelineExecutor(PipelineExecutor&&) = delete;
  PipelineExecutor& operator=(PipelineExecutor&&) = delete;

  // Executes every pipeline in dependency order (running independent non-serial
  // sibling branches concurrently when the DAG width >= 2), stopping cleanly on
  // the first error or cancellation.
  [[nodiscard]] Status Execute();

  // Returns true iff this executor's root pipeline emits query result rows
  // (`SELECT` or `INSERT/UPDATE/DELETE ... RETURNING`) rather than a terminal
  // DML sink, and therefore supports incremental `PullNextChunk()` streaming.
  [[nodiscard]] bool IsStreamable() const noexcept {
    return result_sink_ != nullptr && !pipelines_.empty();
  }

  // Executes all prerequisite dependency pipelines `[0 .. pipelines_.size() - 2]`
  // (hash build sides, sort/agg/distinct breakers, and DML `RETURNING` write
  // stages) once before streaming the root pipeline via `PullNextChunk()`.
  [[nodiscard]] Status ExecuteDependencies();

  // Pulls the next non-empty `DataChunk` (`<= kStandardVectorSize` rows) from
  // the root pipeline `pipelines_.back()`. Requires `IsStreamable()` and a
  // prior successful `ExecuteDependencies()` call.
  [[nodiscard]] Result<SourceResult> PullNextChunk(DataChunk* out_chunk);

  // Idempotently closes the root pipeline's streaming operators and source.
  void CloseStream() noexcept;

  // Moves accumulated owned `DataChunk`s out of the root `QueryResultSink` in
  // O(1) without `Value` boxing. When `dst_tracker != nullptr`, transfers
  // tracked bytes zero-spike onto `dst_tracker`; otherwise releases the
  // execution-scoped tracker immediately.
  [[nodiscard]] std::vector<DataChunk> TakeResultChunks(
      MemoryTracker* dst_tracker = nullptr);

  // Returns total accumulated result row count in the root `QueryResultSink`
  // (0 for DML plans without `RETURNING` or after `TakeResultChunks()` /
  // `TakeResultRows()`).
  [[nodiscard]] uint64_t result_row_count() const noexcept;

  // Moves accumulated result rows out of the root `QueryResultSink`.
  [[nodiscard]] std::vector<std::vector<Value>> TakeResultRows();

  // Non-mutating view of result rows (empty for DML statements).
  [[nodiscard]] const std::vector<std::vector<Value>>& result_rows() const;

  // Returns rows inserted/updated/deleted for DML plans, or 0 for SELECT.
  [[nodiscard]] uint64_t rows_affected() const noexcept;

  // Returns collected per-node telemetry (empty when `collect_telemetry` was
  // false).
  [[nodiscard]] const std::vector<OperatorTelemetry>& telemetry()
      const noexcept;

  [[nodiscard]] PhysicalPlanKind root_kind() const noexcept {
    return root_kind_;
  }

  [[nodiscard]] const std::vector<std::unique_ptr<Pipeline>>& pipelines()
      const noexcept {
    return pipelines_;
  }

  [[nodiscard]] const std::vector<StageMeta>& stage_meta() const noexcept {
    return stage_meta_;
  }

  // True iff `IsHeavyOlapPlan()` classified this query as analytical so
  // `Execute()`, `ExecuteDependencies()`, and streaming pull bursts acquire
  // an `OlapAdmissionGate` slot while active.
  [[nodiscard]] bool is_heavy_olap() const noexcept { return is_heavy_olap_; }

  // Returns the mutable effective `ExecContext` owned by this executor so
  // streaming burst `OlapAdmissionGuard` scopes can toggle `olap_slot_acquired`
  // cleanly across nested operators/subqueries during the active burst.
  [[nodiscard]] ExecContext* mutable_exec_ctx() noexcept {
    return exec_ctx_.get();
  }

  // Returns the shared handle to the executor's `ExecContext` so
  // `OlapAdmissionGuard` holds a `std::weak_ptr<ExecContext>` and can never
  // dangle if the streaming executor is torn down before guard destruction.
  [[nodiscard]] const std::shared_ptr<ExecContext>& shared_exec_ctx()
      const noexcept {
    return exec_ctx_;
  }

 private:
  [[nodiscard]] bool HasPotentialDagParallelism(size_t count) const noexcept;
  [[nodiscard]] Status RunStages(size_t count);

  // Strict destruction ordering: `pipelines_` is destroyed FIRST, then
  // `exec_ctx_`, then `telemetry_` LAST so raw pointers to `telemetry_` and
  // `exec_ctx_` held by every stage's operators never dangle during teardown.
  std::unique_ptr<detail::PipelineTelemetryTable> telemetry_;
  detail::PipelineTelemetryTable* active_telemetry_ = nullptr;
  std::shared_ptr<ExecContext> exec_ctx_;

  std::vector<std::unique_ptr<Pipeline>> pipelines_;
  std::vector<StageMeta> stage_meta_;
  PhysicalPlanKind root_kind_;
  const PhysicalPlanNode* root_plan_node_ = nullptr;
  QueryResultSink* result_sink_ = nullptr;
  PhysicalInsert* insert_sink_ = nullptr;
  PhysicalUpdate* update_sink_ = nullptr;
  PhysicalDelete* delete_sink_ = nullptr;
  std::shared_ptr<DmlReturningState> dml_returning_state_;
  bool is_heavy_olap_ = false;
  bool executed_ = false;
  bool dependencies_executed_ = false;
};

// Translates a `PhysicalPlanNode` tree into executable `Pipeline` /
// `PipelineExecutor` objects bound to `Transaction` and `Catalog`.
class PipelineBuilder {
 public:
  // Builds a single linear `Pipeline` for `plan`. Multi-pipeline
  // plans return `FEATURE_NOT_SUPPORTED` (`0A000`); use `BuildExecutor` instead.
  [[nodiscard]] static Result<std::unique_ptr<Pipeline>> Build(
      const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
      const ExecContext* exec_ctx = nullptr);

  // Lowers any `PhysicalPlanNode` tree into a topologically ordered
  // `PipelineExecutor` DAG, optionally enabling `OperatorTelemetry` timing
  // and row counting (`collect_telemetry == true` for `EXPLAIN ANALYZE`).
  // When `discard_results == true` (used exclusively by `EXPLAIN ANALYZE`),
  // the root `QueryResultSink` counts rows and discards chunks with 0 buffered
  // result bytes.
  [[nodiscard]] static Result<std::unique_ptr<PipelineExecutor>> BuildExecutor(
      const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
      bool collect_telemetry = false, const ExecContext* exec_ctx = nullptr,
      bool discard_results = false);

  // Lowers a child `PhysicalPlanNode` into its prerequisite dependency
  // pipelines plus its open `(source, operators)` chain, sharing the caller's
  // `exec_ctx` (preserving `runtime_filters`) and `telemetry` (without
  // double-incrementing `loops`). Used by `AdaptiveHashJoinSource`.
  [[nodiscard]] static Status BuildSubplanChain(
      const PhysicalPlanNode& node, Transaction* txn,
      const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
      std::vector<std::unique_ptr<Pipeline>>* dep_pipelines,
      std::unique_ptr<PhysicalSource>* out_source,
      const PhysicalPlanNode** out_source_plan,
      std::vector<std::unique_ptr<PhysicalOperator>>* out_operators,
      std::vector<const PhysicalPlanNode*>* out_op_plans,
      std::vector<Pipeline::EmptyBuildGuard>* out_guards = nullptr);
};

}  // namespace rocksql
