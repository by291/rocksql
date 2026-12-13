#pragma once

// =============================================================================
// execution/operators/window_setop_operators.hpp — Set Operations & Window Operators
// =============================================================================
//
// Declares analytical set-op and window operators:
//   - Set Operations: `SetOpState`, `SetOpSink`, `SetOpSource`
//                     (`INTERSECT [ALL]`, `EXCEPT [ALL]`)
//   - Window:         `PhysicalWindowOperator` (partition-streaming window
//                     frames, segment-tree aggregates & 2-pass spill)
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "runtime/resource/spill_engine.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/window_operator.hpp"
#include "planner/physical_expr.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/hash_table.hpp"
#include "runtime/vector/tuple_data_collection.hpp"

namespace rocksql {

struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Shared compact-row & 16-way Grace-Hash spilled state passed from
// `SetOpSink(left)` + `SetOpSink(right)` to `SetOpSource`.
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so `left_tuples`, `ht`, and all spill files
//   release tracked bytes before `tracker` destructs.
struct SetOpState {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;

  struct PendingPartition {
    SpillPartitionHandle left_part;
    SpillPartitionHandle right_part;
    uint32_t depth = 0;
  };

  SetOpState(SetOpKind set_op, std::vector<LogicalType> out_types,
             const ExecContext* ctx = nullptr,
             detail::PipelineTelemetryTable* tel = nullptr,
             const PhysicalPlanNode* node = nullptr);
  ~SetOpState() noexcept;

  SetOpState(const SetOpState&) = delete;
  SetOpState& operator=(const SetOpState&) = delete;

  void SyncCountVecTrackedBytes() noexcept;
  void ResetActiveInMemory() noexcept;
  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized || spilled) {
      return std::nullopt;
    }
    return in_mem_actual_rows;
  }

  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  SetOpKind op = SetOpKind::INTERSECT;
  std::vector<LogicalType> output_types;
  RowLayout row_layout;
  RowLayout spill_layout;

  std::unique_ptr<TupleDataCollection> left_tuples;
  LinearProbingHashTable ht;
  std::vector<int64_t> left_counts;
  std::vector<int64_t> right_counts;
  uint64_t tracked_count_vec_bytes = 0;

  // Single OS backing file shared lazily across depth-0 `left_partitions` and
  // `right_partitions` (1 OS fd total instead of 32 per-partition fds).
  std::shared_ptr<SpillBackingFile> depth0_spill_file;
  PartitionedSpillWriter left_partitions;
  PartitionedSpillWriter right_partitions;
  std::vector<PendingPartition> pending_partitions;

  uint64_t in_mem_actual_rows = 0;
  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool finalized = false;
  bool closed = false;
};

// Blocking sink for left (`is_right = false`) or right (`is_right = true`)
// branch of `PhysicalSetOpNode`.
class SetOpSink final : public PhysicalSink {
 public:
  SetOpSink(std::shared_ptr<SetOpState> state, bool is_right,
            const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<SetOpState> state_;
  bool is_right_ = false;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming source emitting surviving `INTERSECT [ALL]` / `EXCEPT [ALL]` rows
// across `kStandardVectorSize` chunks, draining spilled Grace-Hash partitions
// one at a time with recursive skew splitting.
class SetOpSource final : public PhysicalSource {
 public:
  SetOpSource(std::shared_ptr<SetOpState> state,
              std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Status LoadNextPartition();

  std::shared_ptr<SetOpState> state_;
  std::vector<LogicalType> output_types_;
  uint64_t emit_row_idx_ = 0;
  int64_t emit_copies_remaining_ = 0;
};

}  // namespace rocksql
