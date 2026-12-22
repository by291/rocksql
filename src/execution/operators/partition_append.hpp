#pragma once

// =============================================================================
// execution/operators/partition_append.hpp — Streaming Parallel PartitionAppend
// =============================================================================
//
// Defines `PhysicalPartitionAppendSource`, the N-way streaming partition append
// source backing `PhysicalPartitionAppendNode`:
//
//   1. Init-time dynamic pruning evaluated ONCE before opening any child branch:
//      - `$1..$n` `DynamicPruneClause` predicates (generic cached plans)
//      - HashJoin `RuntimeFilter` probes (`IsAlwaysFalse`, `exact_in_list`,
//        `min_max_valid` for `RANGE`, `MayContainValue` for `LIST`)
//      Dynamically pruned children are NEVER instantiated or opened and retain
//      `loops = 0` in `EXPLAIN ANALYZE`.
//   2. Dual-level parallelism:
//      - `1` surviving child -> delegates intra-partition morsel parallelism
//        directly to that child's `PhysicalSource` when parallel-eligible.
//      - `K >= 2` surviving children -> lock-free inter-partition atomic work
//        stealing (`next_active_pos_.fetch_add(1)`) when `!preserve_order &&
//        parallel_safe`, or deterministic serial branch order when
//        `preserve_order` (ordered `RANGE` concatenation) or `!parallel_safe`.
//   3. Streaming `LIMIT` early stop via atomic `rows_emitted` against
//      `row_limit_hint` so trailing partitions are never opened once enough
//      rows have been emitted.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/pipeline.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

class PipelineDriver;

// Concrete instantiated child branch returned lazily by
// `PartitionBranchFactory` ONLY for child partitions surviving init-time
// dynamic pruning.
struct BuiltPartitionBranch {
  std::unique_ptr<PhysicalSource> source;
  const PhysicalPlanNode* source_plan = nullptr;
  std::vector<std::unique_ptr<PhysicalOperator>> ops;
  std::vector<const PhysicalPlanNode*> op_plans;
};

using PartitionBranchFactory =
    std::function<Result<BuiltPartitionBranch>(const PhysicalPlanNode&)>;

// N-way streaming parallel source over `K >= 2` surviving child partition
// subplans of `PhysicalPartitionAppendNode`.
class PhysicalPartitionAppendSource final : public PhysicalSource {
 public:
  PhysicalPartitionAppendSource(const PhysicalPartitionAppendNode* plan_node,
                                PartitionBranchFactory branch_factory,
                                const ExecContext* exec_ctx,
                                detail::PipelineTelemetryTable* telemetry,
                                bool parallel_safe);

  ~PhysicalPartitionAppendSource() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

  void Close() noexcept override;

  void PreferCachedReads() noexcept override { prefer_cached_reads_ = true; }

  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return plan_node_ != nullptr && !plan_node_->preserve_order &&
           parallel_safe_;
  }

  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;

  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

 private:
  struct ActiveBranchState;

  // Evaluates `$1..$n` dynamic pruning clauses and published `RuntimeFilter`s
  // against `PartitionDirectory` once, populating `out_active` with surviving
  // child branch indices in `plan_node_->children` order and recording
  // partition telemetry idempotently.
  [[nodiscard]] Result<std::vector<size_t>> ComputeActiveBranches() const;

  void CloseActiveBranch() noexcept;
  [[nodiscard]] Status OpenNextSequentialBranch();

  const PhysicalPartitionAppendNode* plan_node_ = nullptr;
  PartitionBranchFactory branch_factory_;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  bool parallel_safe_ = false;
  bool prefer_cached_reads_ = false;

  std::vector<LogicalType> output_types_;

  // Sequential execution state (initialized lazily on first `GetData`).
  bool initialized_ = false;
  bool exhausted_ = false;
  mutable bool telemetry_recorded_ = false;
  std::vector<size_t> active_indices_;
  size_t next_active_pos_ = 0;
  uint64_t rows_emitted_ = 0;

  std::unique_ptr<ActiveBranchState> active_branch_;
};

}  // namespace rocksql
