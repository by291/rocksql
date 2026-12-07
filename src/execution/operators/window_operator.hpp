#pragma once

// =============================================================================
// execution/operators/window_operator.hpp — Unified Paged Window Operator
// =============================================================================
//
// Declares `PhysicalWindowOperator`, a streaming partition-by-partition
// `PhysicalOperator` backed by a single unified paged evaluator over
// `TempBlockManager` (zero transitive dependency on legacy `txn/spill_store.hpp`).
//
// Architecture:
//   - Partitions that fit inside `work_mem` keep sealed `DataChunk` pages
//     resident in RAM with zero serialization and zero disk I/O.
//   - Oversized partitions seamlessly transition to `TempBlockManager` blocks
//     with LZ4/Zstd compression and `MemoryTracker`-governed LRU eviction.
//   - Pass 1 scans pages 0..P-1 once to compute peer-group boundaries,
//     single-column `RANGE` non-NULL fences, whole-partition aggregates, and
//     budget-governed `WindowPageSegmentTree` summaries for sliding frames.
//   - Pass 2 emits one page per `Execute()` / `Drain()` batch using at most 2
//     decoded page slots (`PRIMARY` + `AUX`), with O(N) fast paths for
//     whole-partition and monotonic-prefix aggregates and O(log P) segment-tree
//     + range-fence queries for general sliding frames.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/io/temp_block_manager.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "execution/tuple_data_collection.hpp"

namespace rocksql {

struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

namespace window_detail {
enum class AggStrategy : uint8_t;
class ScopedAggState;
class WindowPageSegmentTree;
class WindowPartitionStore;
}  // namespace window_detail

// Streaming in-pipeline window operator (`PhysicalOperator`) evaluating one or
// more `BoundWindowExpr`s sharing identical `(partition_by, order_by)` keys.
//
// Member Destruction Order Invariant:
//   1. `tracker_` is declared FIRST so it outlives every tracked allocation.
//   2. `owned_tbm_` is declared strictly BEFORE `active_store_` and
//      `emit_store_` so every `TempBlockHandle` destroys its block while the
//      fallback `TempBlockManager` and `tracker_` are still alive.
//   3. `partition_by_`, `order_by_`, and `windows_` are declared strictly
//      BEFORE `part_exec_`, `order_exec_`, and `win_slots_` so expression
//      executors never dangle against destroyed `BoundExpr` ASTs.
//   4. `page_seg_trees_` and `running_prefix_aggs_` are declared AFTER
//      `tracker_` and cleared deterministically in `ResetEmitState()`/`Close()`.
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

  // Native parallel operator contract:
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
  // Persistent per-window expression evaluators and reusable `PRIMARY`-page
  // output vectors (allocated once in the constructor to avoid per-page setup).
  struct WinExprSlots {
    ExpressionExecutor arg_exec;
    ExpressionExecutor filter_exec;
    std::vector<Vector> arg_vecs;
    std::optional<Vector> filter_vec;
  };

  // Returns the active `TempBlockManager` for spill operations, lazily creating
  // `owned_tbm_` only when `exec_ctx_->services.temp_block_manager == nullptr`
  // and `spill_dir_` is non-empty.
  [[nodiscard]] TempBlockManager* ResolveTempBlockManager();

  // Computes byte/row page-cutting limits for a newly starting partition from
  // the current cooperative `work_mem` budget and window frame characteristics.
  void ComputePartitionPageLimits(uint64_t* out_target_bytes,
                                  uint32_t* out_max_rows) const noexcept;

  // Unified Pass 1: finishes ingestion on `active_store_`, hands it off to
  // `emit_store_` in O(1), and performs one sequential scan over pages 0..P-1
  // to compute peer-group metadata, single-column `RANGE` fences, whole-
  // partition aggregates, and sliding-frame `WindowPageSegmentTree` summaries.
  [[nodiscard]] Status PreparePartitionForEmit();

  // Unified Pass 2: emits the next page `emit_page_idx_++` into `output` using
  // at most 2 decoded page slots (`PRIMARY` + `AUX`).
  [[nodiscard]] Status EmitNextOutputBatch(DataChunk* output);

  // Releases all emission-phase state (segment trees, running prefix states,
  // and `emit_store_` blocks/chunks) strictly before starting the next partition.
  void ResetEmitState() noexcept;

  // Idempotently flushes peak memory and spill telemetry deltas.
  void ReportTelemetry() noexcept;

  // Mutable solely so `CloneForWorker() const` can lazily create and share
  // one `SpillableStageGroup` token across coordinator and worker clones.
  mutable MemoryTracker tracker_;

  // Fallback operator-owned `TempBlockManager` used only when standalone unit
  // tests construct `PhysicalWindowOperator` without a database-wide TBM.
  // Declared strictly BEFORE `active_store_` and `emit_store_`.
  std::unique_ptr<TempBlockManager> owned_tbm_;

  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;

  std::vector<std::unique_ptr<BoundExpr>> partition_by_;
  std::vector<BoundOrderByItem> order_by_;
  std::vector<std::unique_ptr<BoundWindowExpr>> windows_;
  std::vector<LogicalType> child_types_;
  std::vector<LogicalType> output_types_;
  bool has_sliding_agg_ = false;

  // Persistent stateful executors and reusable output vectors declared AFTER
  // `partition_by_`, `order_by_`, and `windows_` so state trees destruct
  // strictly before the referenced `BoundExpr` ASTs.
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

  // Active ingestion partition state and O(1)-swapped emission partition store.
  bool has_active_partition_ = false;
  RowLayout::RowBuffer active_part_key_;
  std::unique_ptr<window_detail::WindowPartitionStore> active_store_;
  std::unique_ptr<window_detail::WindowPartitionStore> emit_store_;

  // Emission-phase evaluation state across `windows_[0 .. K-1]`.
  bool emitting_partition_ = false;
  size_t emit_page_idx_ = 0;
  std::vector<window_detail::AggStrategy> agg_strategies_;
  std::vector<Value> whole_part_values_;
  std::vector<std::unique_ptr<window_detail::WindowPageSegmentTree>>
      page_seg_trees_;
  std::vector<std::unique_ptr<window_detail::ScopedAggState>>
      running_prefix_aggs_;
  std::vector<uint64_t> running_prefix_cursors_;
  std::vector<uint8_t> running_prefix_has_val_;
  std::vector<uint64_t> running_prefix_last_hi_;
  std::vector<Value> running_prefix_last_val_;

  // Spill observability snapshots retained across `ResetEmitState()`.
  size_t last_spilled_page_count_ = 0;
  uint32_t last_spilled_max_page_rows_ = 0;

  // Row cursor within the current `Execute(input, ...)` batch when a partition
  // boundary forces mid-chunk emission.
  size_t input_resume_row_ = 0;

  // Monotonic telemetry high-watermarks for idempotent `ReportTelemetry()`.
  uint64_t reported_spilled_bytes_ = 0;
  uint64_t reported_spilled_uncompressed_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  bool closed_ = false;
};

}  // namespace rocksql
