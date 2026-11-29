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
//       `Build(...)` constructs single-pipeline M1/M2 plans (`SELECT`/`DML`).
//       `BuildExecutor(...)` lowers multi-pipeline M3 physical plan trees into
//       an executable `PipelineExecutor` DAG.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Catalog;
class Transaction;

namespace detail {

// Shared telemetry registry owned by `PipelineExecutor` and updated in O(1)
// by every `Pipeline` stage when `collect_telemetry == true`.
// Preserves deterministic insertion order in `records` so `EXPLAIN ANALYZE`
// receives stable per-node entries even when zero rows flow through a stage.
struct PipelineTelemetryTable {
  std::vector<OperatorTelemetry> records;
  std::unordered_map<const PhysicalPlanNode*, size_t> index_by_node;

  size_t Register(const PhysicalPlanNode* node);
  void IncrementLoops(const PhysicalPlanNode* node);
  void AddStats(const PhysicalPlanNode* node, uint64_t rows, double elapsed_ms);
};

}  // namespace detail

// Single linear vectorized execution pipeline (`Source -> [Op...] -> Sink`).
class Pipeline {
 public:
  // Constructs a standalone M1/M2 pipeline without telemetry instrumentation.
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
  Pipeline(Pipeline&&) noexcept = default;
  Pipeline& operator=(Pipeline&&) noexcept = default;

  // Pulls batches from `source_` until exhausted or terminated, pushing each
  // non-empty transformed batch through `operators_` (including multi-chunk
  // `HAVE_MORE_OUTPUT` loops) into `sink_`, and finalizing `sink_` at the end.
  [[nodiscard]] Status Execute();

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

 private:
  [[nodiscard]] Status PushThroughOperators(size_t op_idx,
                                            const DataChunk& input,
                                            std::vector<DataChunk>* op_chunks,
                                            bool* pipeline_finished);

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
};

// Executes a topologically ordered multi-pipeline DAG for M1-M3 queries/DML.
class PipelineExecutor {
 public:
  PipelineExecutor(
      std::vector<std::unique_ptr<Pipeline>> pipelines,
      std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
      detail::PipelineTelemetryTable* active_telemetry,
      std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
      const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
      PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
      PhysicalDelete* delete_sink,
      std::shared_ptr<DmlReturningState> dml_returning_state = nullptr);

  PipelineExecutor(const PipelineExecutor&) = delete;
  PipelineExecutor& operator=(const PipelineExecutor&) = delete;
  PipelineExecutor(PipelineExecutor&&) = delete;
  PipelineExecutor& operator=(PipelineExecutor&&) = delete;

  // Executes every pipeline in topological order (dependency stages first, root
  // pipeline last), stopping immediately on the first error.
  [[nodiscard]] Status Execute();

  // Moves accumulated result rows out of the root `QueryResultSink`.
  [[nodiscard]] std::vector<std::vector<Value>> TakeResultRows();

  // Non-mutating view of result rows (empty for DML statements).
  [[nodiscard]] const std::vector<std::vector<Value>>& result_rows()
      const noexcept;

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

 private:
  // Strict destruction ordering: `pipelines_` is destroyed FIRST, then
  // `exec_ctx_`, then `telemetry_` LAST so raw pointers to `telemetry_` and
  // `exec_ctx_` held by every stage's operators never dangle during teardown.
  std::unique_ptr<detail::PipelineTelemetryTable> telemetry_;
  detail::PipelineTelemetryTable* active_telemetry_ = nullptr;
  std::shared_ptr<ExecContext> exec_ctx_;

  std::vector<std::unique_ptr<Pipeline>> pipelines_;
  PhysicalPlanKind root_kind_;
  const PhysicalPlanNode* root_plan_node_ = nullptr;
  QueryResultSink* result_sink_ = nullptr;
  PhysicalInsert* insert_sink_ = nullptr;
  PhysicalUpdate* update_sink_ = nullptr;
  PhysicalDelete* delete_sink_ = nullptr;
  std::shared_ptr<DmlReturningState> dml_returning_state_;
  bool executed_ = false;
};

// Translates a `PhysicalPlanNode` tree into executable `Pipeline` /
// `PipelineExecutor` objects bound to `Transaction` and `Catalog`.
class PipelineBuilder {
 public:
  // Builds a single linear M1/M2 `Pipeline` for `plan`. Multi-pipeline M3
  // plans return `FEATURE_NOT_SUPPORTED` (`0A000`); use `BuildExecutor` instead.
  [[nodiscard]] static Result<std::unique_ptr<Pipeline>> Build(
      const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
      const ExecContext* exec_ctx = nullptr);

  // Lowers an M1/M2/M3 `PhysicalPlanNode` tree into a topologically ordered
  // `PipelineExecutor` DAG, optionally enabling `OperatorTelemetry` timing
  // and row counting (`collect_telemetry == true` for `EXPLAIN ANALYZE`).
  [[nodiscard]] static Result<std::unique_ptr<PipelineExecutor>> BuildExecutor(
      const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
      bool collect_telemetry = false, const ExecContext* exec_ctx = nullptr);
};

}  // namespace rocksql
