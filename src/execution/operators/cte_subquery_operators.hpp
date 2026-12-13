#pragma once

// =============================================================================
// execution/operators/cte_subquery_operators.hpp — CTE, Recursive Union & Dependent Join
// =============================================================================
//
// Declares shared CTE materialization, `WITH RECURSIVE` fixpoint, and
// correlated `DependentJoinOp` operators:
//   - Shared CTE DAG:   `CteMaterializeState`, `CteMaterializeSink`,
//                       `CteScanGlobalState`, `CteScanSource`
//   - Recursive CTE:    `WorkingTableState`, `WorkTableScanSource`,
//                       `RecursiveUnionSource`
//   - Dependent Join:   `DependentJoinOp`
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "planner/physical_expr.hpp"
#include "planner/plan_types.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/resource/spill_engine.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/hash_table.hpp"
#include "runtime/vector/tuple_data_collection.hpp"

namespace rocksql {

class Catalog;
class Transaction;
struct PhysicalPlanNode;
class PipelineExecutor;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Shared spillable row buffer owned by `CteMaterializeSink` (producer tail)
// and stored in `ExecContext::cte_registry[cte_id]` so any number of
// `CteScanSource` readers can scan it concurrently or repeatedly.
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so `in_mem_tuples` releases tracked bytes
//   strictly before `tracker` destructs.
struct CteMaterializeState {
  CteMaterializeState(std::vector<LogicalType> types,
                      const ExecContext* ctx = nullptr,
                      detail::PipelineTelemetryTable* tel = nullptr,
                      const PhysicalPlanNode* node = nullptr);
  ~CteMaterializeState() noexcept;

  CteMaterializeState(const CteMaterializeState&) = delete;
  CteMaterializeState& operator=(const CteMaterializeState&) = delete;

  [[nodiscard]] Status SpillResidentToDisk();
  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized) {
      return std::nullopt;
    }
    return total_rows;
  }

  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> in_mem_tuples;
  SpillStream spill_file;
  bool spilled = false;
  uint64_t total_rows = 0;

  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Producer sink for `PhysicalCteAnchorNode` (`children[0]`).
class CteMaterializeSink final
    : public ParallelSinkBase<CteMaterializeSink, SinkKind::CTE_MATERIALIZE> {
 public:
  CteMaterializeSink(std::shared_ptr<CteMaterializeState> state,
                     const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  // Native parallel sink contract: merges worker-local CTE states
  // (in-memory or spilled) in deterministic `worker_id` order before
  // `Finalize()` flushes and exposes the single `CteMaterializeState`.
  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<CteMaterializeSink*> worker_sinks) override;

 private:
  std::shared_ptr<CteMaterializeState> state_;
  const ExecContext* exec_ctx_ = nullptr;
  std::string serialize_buf_;
};

struct CteScanGlobalState final : public GlobalSourceState {
  ~CteScanGlobalState() noexcept override;
  void Close() noexcept override;

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return state == nullptr || state->total_rows == 0;
  }

  std::shared_ptr<CteMaterializeState> state;
  std::vector<LogicalType> output_types;
  const ExecContext* exec_ctx = nullptr;

  std::atomic<uint64_t> next_row{0};

  std::mutex reader_mu;
  std::optional<SpillStream::Reader> spill_reader;
  bool reader_exhausted = false;
};

// Consumer leaf source for `PhysicalCteScanNode`.
class CteScanSource final : public PhysicalSource {
 public:
  CteScanSource(uint64_t cte_id, std::vector<LogicalType> output_types,
                const ExecContext* exec_ctx);
  ~CteScanSource() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }
  [[nodiscard]] Result<SourceResult> GetData(DataChunk* output) override;
  void Close() noexcept override;

  // Native parallel source contract.
  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }
  // Looks up exact materialized row count directly via `exec_ctx_->state.cte_registry`
  // so `Pipeline::Execute()` can inspect it before the first `GetData()` call.
  [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
      const noexcept override;
  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

  [[nodiscard]] Result<std::shared_ptr<CteScanGlobalState>> CreateGlobalState()
      const;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<CteScanGlobalState> global_state) const;

 private:
  uint64_t cte_id_ = 0;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;

  std::shared_ptr<CteMaterializeState> state_;
  std::optional<SpillStream::Reader> spill_reader_;
  uint64_t cursor_ = 0;
  bool initialized_ = false;
  bool closed_ = false;
};

// Spillable single-iteration frontier buffer stored in
// `ExecContext::work_table_registry[cte_id]` while `RecursiveUnionSource`
// executes the recursive term (`children[1]`).
struct WorkingTableState {
  WorkingTableState(std::vector<LogicalType> types,
                    const ExecContext* ctx = nullptr,
                    detail::PipelineTelemetryTable* tel = nullptr,
                    const PhysicalPlanNode* node = nullptr,
                    OperatorMemoryPool* external_tracker = nullptr);
  ~WorkingTableState() noexcept;

  WorkingTableState(const WorkingTableState&) = delete;
  WorkingTableState& operator=(const WorkingTableState&) = delete;

  [[nodiscard]] Status AppendChunk(const DataChunk& chunk);
  [[nodiscard]] Status AppendChunkRow(const DataChunk& chunk, size_t row_idx);
  [[nodiscard]] Status AppendSerializedRow(std::string_view bytes);
  [[nodiscard]] Status SpillResidentToDisk();
  [[nodiscard]] Status FinalizeForRead();
  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;

  std::optional<OperatorMemoryPool> owned_tracker;
  OperatorMemoryPool* tracker = nullptr;
  bool owns_tracker = true;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> in_mem_tuples;
  SpillStream spill_file;
  std::string serialize_buf;
  bool spilled = false;
  uint64_t total_rows = 0;

  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
};

// Leaf source for `PhysicalWorkTableScanNode`.
class WorkTableScanSource final : public PhysicalSource {
 public:
  WorkTableScanSource(uint64_t cte_id, std::vector<LogicalType> output_types,
                      const ExecContext* exec_ctx);
  ~WorkTableScanSource() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }
  [[nodiscard]] Result<SourceResult> GetData(DataChunk* output) override;
  void Close() noexcept override;

 private:
  uint64_t cte_id_ = 0;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;

  std::shared_ptr<WorkingTableState> state_;
  std::optional<SpillStream::Reader> spill_reader_;
  uint64_t cursor_ = 0;
  bool initialized_ = false;
  bool closed_ = false;
};

// Lazy streaming semi-naive fixpoint source for `PhysicalRecursiveUnionNode`.
//
// Member Destruction Order Invariant:
//   `tracker_` is declared FIRST so `in_mem_seen_` and `seen_ht_` release
//   tracked bytes before `tracker_` destructs.
class RecursiveUnionSource final : public PhysicalSource {
 public:
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;

  RecursiveUnionSource(uint64_t cte_id, bool union_all,
                       std::vector<LogicalType> output_types,
                       const PhysicalPlanNode* anchor_plan,
                       const PhysicalPlanNode* recursive_plan,
                       const PhysicalPlanNode* plan_node, Transaction* txn,
                       Catalog* catalog, detail::PipelineTelemetryTable* tel,
                       const ExecContext* exec_ctx);
  ~RecursiveUnionSource() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }
  [[nodiscard]] Result<SourceResult> GetData(DataChunk* output) override;
  void Close() noexcept override;

 private:
  enum class Phase : uint8_t {
    ANCHOR = 0,
    RECURSIVE_ITER = 1,
    EMIT_SPILLED_NEW = 2,
    DONE = 3,
  };

  [[nodiscard]] Status StartAnchorExecutor();
  [[nodiscard]] Status StartRecursiveExecutor();
  [[nodiscard]] Status SpillSeenSetToDisk();
  [[nodiscard]] Status ProcessChunkUnionDistinct(const DataChunk& in_chunk,
                                                 DataChunk* out_chunk);
  [[nodiscard]] Status FinishIterationAndAdvance();
  [[nodiscard]] Status DedupSpilledIteration();
  [[nodiscard]] Status DedupPartitionRecursive(
      const SpillPartitionHandle* seen_handle,
      const SpillPartitionHandle& cand_handle, size_t root_seen_part_idx,
      uint32_t depth);
  void ReportTelemetry() noexcept;

  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  uint64_t cte_id_ = 0;
  bool union_all_ = true;
  std::vector<LogicalType> output_types_;
  RowLayout layout_;

  const PhysicalPlanNode* anchor_plan_ = nullptr;
  const PhysicalPlanNode* recursive_plan_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;

  Phase phase_ = Phase::ANCHOR;
  std::unique_ptr<PipelineExecutor> active_exec_;
  std::shared_ptr<WorkingTableState> working_table_;
  std::shared_ptr<WorkingTableState> next_working_table_;

  std::unique_ptr<TupleDataCollection> in_mem_seen_;
  LinearProbingHashTable seen_ht_;

  bool seen_spilled_ = false;
  uint64_t spill_emit_start_row_ = 0;
  // `seen_partitions_` and `cand_partitions_` MUST use strictly separate
  // `SpillBackingFile` instances: `seen_partitions_` lives until the recursive
  // union completes, whereas `cand_partitions_` is reset and re-initialized
  // with a fresh `SpillBackingFile` at the end of every
  // `DedupSpilledIteration()` so iteration `t`'s discarded duplicates unlink
  // immediately before iteration `t + 1`.
  PartitionedSpillWriter seen_partitions_;
  PartitionedSpillWriter cand_partitions_;

  uint64_t emit_cursor_ = 0;
  std::optional<SpillStream::Reader> emit_spill_reader_;

  DataChunk scratch_chunk_;
  std::string jsonb_scratch_;
  std::string serialize_buf_;

  uint64_t reported_spilled_bytes_ = 0;
  uint64_t reported_spilled_uncompressed_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
  bool closed_ = false;
};

// Streaming correlated Apply operator executing precompiled `right_plan_` once
// per incoming outer row from `children[0]` in strictly O(1) memory (at most
// one `kStandardVectorSize` right-hand `DataChunk` resident at a time, with
// immediate early-exit on `SEMI`/`ANTI`/`MARK`/`SINGLE`).
class DependentJoinOp final : public PhysicalOperator {
 public:
  DependentJoinOp(JoinType join_type, const PhysicalPlanNode* right_plan,
                  std::unique_ptr<PhysicalExpr> condition,
                  std::unique_ptr<PhysicalExpr> mark_test_expr,
                  bool mark_null_aware, std::vector<LogicalType> left_types,
                  std::vector<LogicalType> right_types,
                  std::vector<LogicalType> output_types, Transaction* txn,
                  Catalog* catalog, bool collect_telemetry,
                  const ExecContext* exec_ctx);
  ~DependentJoinOp() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  void Close() noexcept override;

 private:
  void CloseActiveRightStream() noexcept;
  void ResetInputCursor() noexcept;
  [[nodiscard]] Status OpenRightStreamForRow(const DataChunk& input,
                                             size_t l_row);
  [[nodiscard]] Result<bool> PullNextPassingRightBatch(const DataChunk& input,
                                                       size_t l_row);

  JoinType join_type_ = JoinType::INNER;
  const PhysicalPlanNode* right_plan_ = nullptr;
  std::unique_ptr<PhysicalExpr> condition_;
  std::unique_ptr<PhysicalExpr> mark_test_expr_;
  bool mark_null_aware_ = false;
  std::vector<LogicalType> left_types_;
  std::vector<LogicalType> right_types_;
  std::vector<LogicalType> output_types_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  bool collect_telemetry_ = false;
  const ExecContext* exec_ctx_ = nullptr;

  // Persistent stateful executors declared AFTER `condition_` and
  // `mark_test_expr_` so their state trees destruct before the ASTs.
  ExpressionExecutor cond_exec_;
  ExpressionExecutor mark_exec_;
  SelectionVector right_pass_sel_;
  Vector mark_vec_{LogicalType{TypeId::BOOLEAN}, kStandardVectorSize};
  DataChunk cand_chunk_;
  DataChunk active_right_chunk_;

  // Lifetime invariant: `active_right_exec_` borrows `&active_row_ctx_`,
  // which in turn borrows `&active_outer_stack_`. C++ reverse member
  // destruction order guarantees `active_right_exec_` is destroyed strictly
  // before `active_row_ctx_` and `active_outer_stack_`.
  std::vector<std::vector<Value>> active_outer_stack_;
  ExecContext active_row_ctx_;
  std::unique_ptr<PipelineExecutor> active_right_exec_;

  bool has_active_input_ = false;
  size_t left_cursor_ = 0;
  size_t right_pass_count_ = 0;
  size_t right_pass_cursor_ = 0;
  bool active_left_loaded_ = false;
  bool active_left_matched_ = false;
};

}  // namespace rocksql
