#pragma once

// =============================================================================
// execution/pipeline_builder_internal.hpp — Private PipelineBuilder Shared API
// =============================================================================
//
// Strictly private to `src/execution/pipeline_builder*.cpp` (enforced by
// `scripts/check_layer_deps.py` Rule 2q).
//
// Replaces the legacy 16-parameter monolithic `BuildPipelineChain` with a
// cohesive `LowerChainContext` + `LoweredChain` contract and splits lowering
// into four domain-focused translation units:
//   - `pipeline_builder_scans.cpp`: scans, VALUES, TABLE_FUNC, FILTER,
//     PROJECTION, LIMIT, LOCK_ROWS
//   - `pipeline_builder_joins.cpp`: HASH_JOIN (+ AQE-1/3), RANGE_JOIN,
//     ASOF_JOIN, MERGE_JOIN, NESTED_LOOP_JOIN, DEPENDENT_JOIN, INLJ (+ AQE-2)
//   - `pipeline_builder_analytics.cpp`: WINDOW, STREAM_AGG, SORTED_DISTINCT,
//     HASH_AGG, SORT, TOP_N, PARTITIONED_TOP_N, DISTINCT
//   - `pipeline_builder_setops_dml.cpp`: UNION, SET_OP, CTE_ANCHOR, CTE_SCAN,
//     RECURSIVE_UNION, WORK_TABLE_SCAN, INSERT/UPDATE/DELETE (+ RETURNING)
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/status.hpp"
#include "execution/pipeline.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

struct DmlReturningState;
class PhysicalDelete;
class PhysicalInsert;
class PhysicalUpdate;

namespace pipeline_builder_detail {

// Mirrors `rocksql::MaterializedRowCountFn` without pulling `join_operators.hpp`
// into this private shared header.
using RowCountCallback = std::function<std::optional<uint64_t>()>;

// Builder-local DAG lowering state threading explicit stage dependencies,
// CTE producer stage indices, and Runtime Filter producer stage indices across
// recursive lowering calls.
struct DagBuildContext {
  std::vector<PipelineExecutor::StageMeta>* stage_meta = nullptr;
  std::unordered_map<uint64_t, size_t> cte_producer_stage;
  std::unordered_map<uint32_t, size_t> rf_producer_stage;
  bool txn_forces_serial = false;
};

// Mutable build-time accumulator passed by reference through all domain
// lowerers.
struct LowerChainContext {
  Transaction* txn = nullptr;
  Catalog* catalog = nullptr;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  std::vector<std::unique_ptr<Pipeline>>* pipelines = nullptr;
  DagBuildContext* dag = nullptr;
};

// Output of lowering a physical subplan into an open streaming pipeline tail.
struct LoweredChain {
  std::unique_ptr<PhysicalSource> source;
  const PhysicalPlanNode* source_plan = nullptr;
  std::vector<std::unique_ptr<PhysicalOperator>> ops;
  std::vector<const PhysicalPlanNode*> op_plans;
  std::vector<Pipeline::EmptyBuildGuard> guards;
  std::vector<size_t> direct_deps;
  bool must_run_serial = false;

  // Populated by `INSERT`/`UPDATE`/`DELETE ... RETURNING` and propagated
  // upward through `PROJECTION` and `CTE_ANCHOR` to `PipelineExecutor`.
  std::shared_ptr<DmlReturningState> dml_returning_state;

  // Optional materialized-row-count callback exposed by breaker sources
  // (`HASH_AGG`, `SORT`, `TOP_N`, `PARTITIONED_TOP_N`, `DISTINCT`, `UNION`,
  // `SET_OP`, `CTE_SCAN`) and preserved across pass-through `PROJECTION` /
  // `CTE_ANCHOR` for stage-boundary AQE-2/AQE-3 decisions.
  RowCountCallback row_count_fn;
};

// Shared DAG dependency helpers (defined in `pipeline_builder.cpp`):
void AddUniqueDep(std::vector<size_t>* deps, size_t stage_idx);
void MergeUniqueDeps(std::vector<size_t>* dst, const std::vector<size_t>& src);
void AddRfProbeDeps(const std::vector<RuntimeFilterProbeSpec>& rf_probes,
                    const DagBuildContext* dag, std::vector<size_t>* out_deps);
void CollectSubtreeLazyDeps(const PhysicalPlanNode& root,
                            const DagBuildContext* dag,
                            std::vector<size_t>* out_deps);

// Shared orchestration helpers (defined in `pipeline_builder.cpp`):
[[nodiscard]] Result<LoweredChain> BuildPipelineChain(
    const PhysicalPlanNode& node, LowerChainContext& ctx);

size_t AppendPipelineStage(LowerChainContext& ctx,
                           std::unique_ptr<Pipeline> pipe,
                           std::vector<size_t> deps, bool must_run_serial,
                           bool is_hash_join_build = false);

// Builds a prerequisite breaker pipeline from `child` terminated by `sink`
// (tagged with `sink_plan`), appends it to `ctx.pipelines` / `ctx.dag`, and
// returns a fresh open `LoweredChain` headed by `downstream_source` whose
// `direct_deps` contains the emitted breaker stage index.
[[nodiscard]] LoweredChain EmitBreaker(
    LowerChainContext& ctx, LoweredChain child,
    std::unique_ptr<PhysicalSink> sink,
    std::unique_ptr<PhysicalSource> downstream_source,
    const PhysicalPlanNode* breaker_plan, bool extra_must_serial = false,
    bool is_hash_join_build = false);

// Shared AST/expression cloning & evaluation helpers (`pipeline_builder.cpp`):
[[nodiscard]] std::vector<std::unique_ptr<BoundExpr>> CloneBoundExprs(
    const std::vector<std::unique_ptr<BoundExpr>>& exprs);
[[nodiscard]] std::vector<std::unique_ptr<BoundAggExpr>> CloneBoundAggs(
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggs);
[[nodiscard]] std::vector<BoundOrderByItem> CloneOrderBy(
    const std::vector<BoundOrderByItem>& items);
[[nodiscard]] Result<std::optional<int64_t>> EvaluateLimitOrOffsetExpr(
    const BoundExpr* expr, std::string_view clause_name,
    const ExecContext* exec_ctx);
[[nodiscard]] bool PlanNodeExprsNeedSerial(
    const PhysicalPlanNode* node) noexcept;

// Domain lowerers implemented across four focused TUs:
[[nodiscard]] Result<LoweredChain> LowerScanOrStreamingNode(
    const PhysicalPlanNode& node, LowerChainContext& ctx);
[[nodiscard]] Result<LoweredChain> LowerJoinNode(const PhysicalPlanNode& node,
                                                 LowerChainContext& ctx);
[[nodiscard]] Result<LoweredChain> LowerAnalyticsNode(
    const PhysicalPlanNode& node, LowerChainContext& ctx);
[[nodiscard]] Result<LoweredChain> LowerSetOpOrCteOrDmlNode(
    const PhysicalPlanNode& node, LowerChainContext& ctx);

// Shared DML sink & CTE anchor helpers (`pipeline_builder_setops_dml.cpp`) —
// eliminate interior vs root lowering duplication:
struct DmlSinkBuildResult {
  std::unique_ptr<PhysicalSink> sink;
  PhysicalInsert* insert_sink = nullptr;
  PhysicalUpdate* update_sink = nullptr;
  PhysicalDelete* delete_sink = nullptr;
  std::shared_ptr<DmlReturningState> returning_state;
};

[[nodiscard]] Result<DmlSinkBuildResult> BuildDmlSink(
    const PhysicalPlanNode& dml_node, bool with_returning,
    LowerChainContext& ctx);

[[nodiscard]] Status MaterializeCteAnchorProducer(
    const PhysicalCteAnchorNode& anchor, LowerChainContext& ctx);

}  // namespace pipeline_builder_detail
}  // namespace rocksql
