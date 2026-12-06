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

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/hash_table.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "parser/ast_enums.hpp"
#include "execution/tuple_data_collection.hpp"
#include "txn/spill_store.hpp"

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
    SequentialSpillFile left_file;
    SequentialSpillFile right_file;
    uint32_t depth = 0;
  };

  SetOpState(ast::SetOpKind set_op, std::vector<LogicalType> out_types,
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

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  ast::SetOpKind op = ast::SetOpKind::INTERSECT;
  std::vector<LogicalType> output_types;
  RowLayout row_layout;
  RowLayout spill_layout;

  std::unique_ptr<TupleDataCollection> left_tuples;
  LinearProbingHashTable ht;
  std::vector<int64_t> left_counts;
  std::vector<int64_t> right_counts;
  uint64_t tracked_count_vec_bytes = 0;

  std::vector<SequentialSpillFile> left_partitions;
  std::vector<SequentialSpillFile> right_partitions;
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

// Streaming in-pipeline window operator (`PhysicalOperator`) evaluating one or
// more `BoundWindowExpr`s sharing identical `(partition_by, order_by)` keys.
//
// Member Destruction Order Invariant:
//   `tracker_` is declared FIRST; `SequentialSpillFile` members are declared
//   strictly BEFORE `SequentialSpillFile::Reader` members, and `Close()`
//   resets readers before closing/unlinking spill files.
class PhysicalWindowOperator final : public PhysicalOperator {
 public:
  PhysicalWindowOperator(
      std::vector<std::unique_ptr<BoundExpr>> partition_by,
      std::vector<BoundOrderByItem> order_by,
      std::vector<std::unique_ptr<BoundWindowExpr>> windows,
      std::vector<LogicalType> child_types,
      std::vector<LogicalType> output_types,
      const ExecContext* exec_ctx = nullptr,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* plan_node = nullptr);
  ~PhysicalWindowOperator() noexcept override;

  PhysicalWindowOperator(const PhysicalWindowOperator&) = delete;
  PhysicalWindowOperator& operator=(const PhysicalWindowOperator&) = delete;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

  // Native parallel operator contract (Phase 5.4a):
  //   - Eligible ONLY when `partition_by_` is non-empty AND upstream `SortSource`
  //     aligns worker slices to complete `partition_by_` boundaries.
  //   - Each worker runs an independent cloned `PhysicalWindowOperator` and
  //     flushes its own final open partition via `NeedsWorkerLocalDrain()`.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return !partition_by_.empty();
  }
  [[nodiscard]] size_t RequiredSourcePartitionKeyCount()
      const noexcept override {
    return partition_by_.size();
  }
  [[nodiscard]] bool NeedsWorkerLocalDrain() const noexcept override {
    return true;
  }
  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override;

  // Spill-page & memory observability accessors used by tests and diagnostics.
  [[nodiscard]] size_t last_spilled_page_count() const noexcept {
    return last_spilled_page_count_;
  }
  [[nodiscard]] uint32_t last_spilled_max_page_rows() const noexcept {
    return last_spilled_max_page_rows_;
  }
  [[nodiscard]] uint64_t peak_memory_bytes() const noexcept {
    return tracker_.peak_bytes();
  }

 private:
  // Frame-aligned spilled page descriptor recording the partition row range,
  // `SequentialSpillFile` byte offsets for O(1) `NewRangeReader()`, peer-group
  // boundaries, and single-column non-NULL `RANGE` fence metadata.
  struct WindowPageMeta {
    uint64_t start_row = 0;      // inclusive global partition row index
    uint32_t row_count = 0;      // rows in this page (`1 .. 1024`)
    uint64_t start_offset = 0;   // frame-aligned start offset in spill file
    uint64_t end_offset = 0;     // frame-aligned end offset in spill file
    uint64_t first_peer_group = 0;
    uint64_t last_peer_group = 0;

    // Non-NULL row span & boundary values for single-column `RANGE` binary
    // search (valid iff `non_null_end > non_null_begin`).
    uint64_t non_null_begin = 0;
    uint64_t non_null_end = 0;
    Value first_non_null_range_val;
    Value last_non_null_range_val;
  };

  // Global half-open row span `[lo, hi)` for a peer group that crosses at
  // least one spilled page boundary (`O(P)` entries max).
  struct CrossingPeerSpan {
    uint64_t lo = 0;
    uint64_t hi = 0;
  };

  class WindowPageCache;
  class PinnedPageGuard;
  class PageSegmentTree;

  struct StreamingAggSlot {
    AggregateExecSpec spec;
    std::vector<uint8_t> buf;
    bool initialized = false;

    StreamingAggSlot() = default;
    ~StreamingAggSlot() noexcept;
    StreamingAggSlot(const StreamingAggSlot&) = delete;
    StreamingAggSlot& operator=(const StreamingAggSlot&) = delete;
    StreamingAggSlot(StreamingAggSlot&& other) noexcept;
    StreamingAggSlot& operator=(StreamingAggSlot&& other) noexcept;

    [[nodiscard]] uint8_t* StatePtr() noexcept;
    [[nodiscard]] const uint8_t* StatePtr() const noexcept;
    void Init(AggregateExecSpec s);
    void Destroy() noexcept;
  };

  [[nodiscard]] Status FlushActiveSpillPage();
  [[nodiscard]] Status SpillActivePartition();
  [[nodiscard]] Status PreparePartitionForEmit();
  [[nodiscard]] Status EvaluateInMemoryPartition();
  [[nodiscard]] bool AllWindowsSpillStreamEligible() const noexcept;
  [[nodiscard]] Status PrepareSpilledStreamingPartition();
  [[nodiscard]] Status PreparePagedSpilledPartition();
  [[nodiscard]] Status EmitNextOutputBatch(DataChunk* output);
  [[nodiscard]] Status EmitNextSpilledStreamBatch(DataChunk* output);
  [[nodiscard]] Status EmitNextPagedSpilledBatch(DataChunk* output);
  [[nodiscard]] uint32_t PageIndexForRow(uint64_t g_row) const noexcept;
  void ResetEmitState() noexcept;
  void ReportTelemetry() noexcept;

  // Mutable solely so `CloneForWorker() const` can lazily create and share
  // one `SpillableStageGroup` token across coordinator and worker clones.
  mutable MemoryTracker tracker_;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;

  std::vector<std::unique_ptr<BoundExpr>> partition_by_;
  std::vector<BoundOrderByItem> order_by_;
  std::vector<std::unique_ptr<BoundWindowExpr>> windows_;
  std::vector<LogicalType> child_types_;
  std::vector<LogicalType> output_types_;
  std::vector<LogicalType> win_types_;

  // Persistent stateful executors and reusable output vectors declared AFTER
  // `partition_by_`, `order_by_`, and `windows_` so state trees destruct
  // strictly before the referenced `BoundExpr` ASTs.
  struct WinExprSlots {
    ExpressionExecutor arg_exec;
    ExpressionExecutor filter_exec;
    std::vector<Vector> arg_vecs;
    std::optional<Vector> filter_vec;
  };

  ExpressionExecutor part_exec_;
  bool part_exec_valid_ = true;
  std::vector<Vector> part_vecs_;
  ExpressionExecutor order_exec_;
  bool order_exec_valid_ = true;
  std::vector<Vector> order_vecs_;
  std::vector<WinExprSlots> win_slots_;

  RowLayout child_layout_;
  RowLayout part_layout_;
  RowLayout order_layout_;
  RowLayout win_layout_;

  bool has_active_partition_ = false;
  bool active_spilled_ = false;
  uint64_t active_row_count_ = 0;
  uint64_t spill_seq_ = 0;
  std::string spill_prefix_;
  RowLayout::RowBuffer active_part_key_;
  std::unique_ptr<TupleDataCollection> active_tuples_;
  SequentialSpillFile active_spill_file_;

  // Active spilled partition page-cutting state (`min = 1` row, bounded by
  // BOTH `active_max_page_rows_` and `active_target_page_bytes_`).
  uint64_t active_target_page_bytes_ = 0;
  uint32_t active_max_page_rows_ = static_cast<uint32_t>(kStandardVectorSize);
  uint64_t active_page_start_row_ = 0;
  uint32_t active_page_rows_ = 0;
  uint64_t active_page_bytes_ = 0;
  uint64_t active_page_start_offset_ = 0;
  std::vector<WindowPageMeta> active_pages_;

  bool emitting_partition_ = false;
  bool emit_is_spilled_stream_ = false;
  bool emit_is_spilled_paged_ = false;
  uint64_t emit_total_rows_ = 0;
  uint64_t emit_cursor_ = 0;
  size_t emit_paged_page_idx_ = 0;
  uint64_t emit_total_peer_groups_ = 0;
  uint64_t global_non_null_begin_ = 0;
  uint64_t global_non_null_end_ = 0;
  std::unique_ptr<TupleDataCollection> emit_tuples_;
  std::unique_ptr<TupleDataCollection> emit_win_tuples_;

  // `emit_spill_file_` declared STRICTLY BEFORE `emit_spill_reader_`,
  // `page_seg_trees_`, and `paged_cache_` so readers, segment trees, and
  // cached pages release tracked bytes and stop referencing `emit_spill_file_`
  // before the file unlinks.
  SequentialSpillFile emit_spill_file_;
  std::optional<SequentialSpillFile::Reader> emit_spill_reader_;
  std::vector<WindowPageMeta> emit_pages_;
  std::unordered_map<uint64_t, CrossingPeerSpan> crossing_peer_bounds_;
  std::vector<std::unique_ptr<PageSegmentTree>> page_seg_trees_;
  std::unique_ptr<WindowPageCache> paged_cache_;
  size_t last_spilled_page_count_ = 0;
  uint32_t last_spilled_max_page_rows_ = 0;
  std::vector<Value> stream_whole_part_values_;
  std::vector<StreamingAggSlot> stream_running_aggs_;
  std::vector<Value> stream_first_values_;
  std::vector<Value> stream_last_values_;
  RowLayout::RowBuffer stream_prev_order_key_;
  bool stream_has_prev_order_key_ = false;
  uint64_t stream_peer_start_ = 0;
  uint64_t stream_peer_group_idx_ = 0;
  std::vector<uint64_t> stream_peer_ends_;
  std::vector<std::unordered_map<uint64_t, Value>> stream_multi_peer_aggs_;

  size_t input_resume_row_ = 0;
  std::string spill_serialize_buf_;

  uint64_t reported_spilled_bytes_ = 0;
  uint64_t reported_spilled_uncompressed_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  bool closed_ = false;
};

}  // namespace rocksql
