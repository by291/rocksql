#pragma once

// =============================================================================
// execution/operators/stream_agg_distinct_operators.hpp
// =============================================================================
//
// Declares zero-breaker streaming ordered aggregation and duplicate-elimination
// `PhysicalOperator`s:
//   - `PhysicalStreamAgg`:
//       O(1)-memory-per-group streaming `GROUP BY` operator over an input
//       already ordered by a permutation of `group_by`. Uses `RowLayout`
//       zero-`Value`-allocation key comparison, full `AggregateFunction`
//       dispatch with `dynamic_bytes` tracking, `FILTER (WHERE ...)`, and
//       group-local spillable `agg(DISTINCT ...)` drained prior to `finalize`.
//   - `PhysicalSortedDistinct`:
//       O(1)-memory streaming `DISTINCT` operator over an input already
//       ordered by a permutation of all output columns, emitting unique rows
//       zero-copy via `Vector::Reference` / `Vector::ReferenceAndSlice`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/ordered_agg_tracker.hpp"
#include "function/aggregate_function.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/hash_table.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/tuple_data_collection.hpp"

namespace rocksql {

struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Standalone per-aggregate spillable `(arg_0, ..., arg_{m-1})` deduplicator
// scoped to a single active group inside `PhysicalStreamAgg`. Reset on every
// group boundary so resident memory scales with one group rather than the
// entire relation.
struct StreamAggDistinctTracker {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;

  explicit StreamAggDistinctTracker(RowLayout key_layout,
                                    OperatorMemoryPool* mem_tracker)
      : layout(std::move(key_layout)),
        keys(std::make_unique<TupleDataCollection>(layout, mem_tracker)),
        ht(mem_tracker) {}

  ~StreamAggDistinctTracker() noexcept { Reset(); }

  StreamAggDistinctTracker(const StreamAggDistinctTracker&) = delete;
  StreamAggDistinctTracker& operator=(const StreamAggDistinctTracker&) = delete;

  void Reset() noexcept {
    ht.Reset();
    if (keys != nullptr) {
      keys->Reset();
    }
    spill_partitions.Reset();
    spilled = false;
  }

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> keys;
  LinearProbingHashTable ht;
  PartitionedSpillWriter spill_partitions;
  bool spilled = false;
};

// Zero-breaker streaming ordered `GROUP BY` operator (`Execute()` emits
// completed groups on-the-fly; `Drain()` emits the final open group).
//
// Member Destruction Order Invariant:
//   `tracker_` is declared FIRST so `distinct_trackers_` and `DestroyState()`
//   release all tracked bytes before `tracker_` destructs.
class PhysicalStreamAgg final : public PhysicalOperator {
 public:
  PhysicalStreamAgg(std::vector<std::unique_ptr<PhysicalExpr>> group_by,
                    std::vector<PhysicalAggSpec> aggregates,
                    std::vector<LogicalType> output_types,
                    const ExecContext* exec_ctx = nullptr,
                    detail::PipelineTelemetryTable* telemetry = nullptr,
                    const PhysicalPlanNode* plan_node = nullptr);
  ~PhysicalStreamAgg() noexcept override;

  PhysicalStreamAgg(const PhysicalStreamAgg&) = delete;
  PhysicalStreamAgg& operator=(const PhysicalStreamAgg&) = delete;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Status InitActiveGroupState();
  void DestroyActiveGroupState() noexcept;
  void AdjustTrackedAggDynamicBytes(uint64_t before, uint64_t after) noexcept;
  void ReportTelemetry() noexcept;

  [[nodiscard]] Status UpdateSlotWithTracking(
      const AggregateExecSpec& spec, const std::vector<const Vector*>& arg_ptrs,
      size_t row_idx, uint8_t* slot);
  [[nodiscard]] Status UpdateActiveGroupAggregate(
      size_t agg_idx, const std::vector<Vector>& arg_vecs,
      const std::vector<const Vector*>& arg_ptrs,
      std::span<const Vector* const> order_ptrs, const Vector* filter_vec,
      size_t row_idx, std::string* jsonb_scratch, std::string* spill_buf);
  [[nodiscard]] Status DrainSpilledDistinctTrackers();
  [[nodiscard]] Status DrainOrderedTrackers();
  [[nodiscard]] Status FinalizeAndEmitActiveGroup(DataChunk* output,
                                                  size_t out_row);

  // Declared FIRST for safe RAII destruction ordering.
  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;

  std::vector<std::unique_ptr<PhysicalExpr>> group_by_;
  std::vector<PhysicalAggSpec> aggregates_;
  std::vector<LogicalType> output_types_;
  std::vector<AggregateExecSpec> agg_specs_;
  Status layout_status_ = Status::Ok();

  // Persistent stateful executors and reusable output vectors declared AFTER
  // `group_by_` and `aggregates_` so state trees destruct before the ASTs.
  struct AggExprSlots {
    ExpressionExecutor filter_exec;
    ExpressionExecutor arg_exec;
    ExpressionExecutor order_exec;
    std::vector<size_t> unfiltered_arg_indices;
    std::vector<size_t> unfiltered_order_indices;
    bool arg_exec_valid = true;
    bool order_exec_valid = true;
    std::optional<Vector> filter_vec;
    std::vector<Vector> arg_vecs;
    std::vector<Vector> eval_vecs;
    std::vector<Vector> order_vecs;
    std::vector<Vector> order_eval_vecs;
  };

  ExpressionExecutor gb_exec_;
  ExpressionExecutor unfiltered_arg_exec_;
  bool gb_exec_valid_ = true;
  std::vector<Vector> gb_vecs_;
  std::vector<AggExprSlots> agg_slots_;
  SelectionVector filter_sel_;
  std::vector<uint32_t> run_row_indices_;

  RowLayout group_key_layout_;
  RowLayout::RowBuffer active_key_buf_;
  bool has_active_group_ = false;

  // Single reusable over-aligned aggregate state buffer for the active group.
  size_t group_state_bytes_ = 0;
  size_t group_state_align_ = alignof(std::max_align_t);
  uint8_t* state_buf_ = nullptr;
  size_t initialized_agg_count_ = 0;
  uint64_t tracked_dynamic_bytes_ = 0;

  std::vector<std::unique_ptr<StreamAggDistinctTracker>> distinct_trackers_;
  std::vector<std::unique_ptr<OrderedAggTracker>> ordered_trackers_;
  uint64_t reported_spilled_bytes_ = 0;
  uint64_t reported_spilled_uncompressed_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  uint64_t group_seq_ = 0;
  bool closed_ = false;
};

// Zero-breaker streaming ordered `DISTINCT` operator retaining only the last
// emitted row's compact `RowBuffer` (`O(1)` memory) and slicing unique rows
// zero-copy via `Vector::Reference` / `Vector::ReferenceAndSlice`.
class PhysicalSortedDistinct final : public PhysicalOperator {
 public:
  explicit PhysicalSortedDistinct(std::vector<LogicalType> output_types,
                                  const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  void Close() noexcept override;

 private:
  std::vector<LogicalType> output_types_;
  RowLayout layout_;
  RowLayout::RowBuffer last_key_buf_;
  bool has_last_key_ = false;
  const ExecContext* exec_ctx_ = nullptr;
};

}  // namespace rocksql
