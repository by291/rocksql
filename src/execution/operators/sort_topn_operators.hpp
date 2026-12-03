#pragma once

// =============================================================================
// execution/operators/sort_topn_operators.hpp — Spillable Sort & Bounded TopN Operators
// =============================================================================
//
// Declares sorting pipeline breakers:
//   - Sort: `SortState`, `SortSink`, `SortSource` (compact `TupleDataCollection`
//           + external K-way merge sort)
//   - TopN: `TopNState`, `TopNSink`, `TopNSource` (bounded `O(K)` max-heap
//           with seamless single-tracker spill fallback to `SortState`)
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "execution/tuple_data_collection.hpp"
#include "txn/spill_store.hpp"

namespace rocksql {

struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Shared compact-row & external K-way merge state owned jointly by `SortSink`
// (child pipeline tail) and `SortSource` (parent pipeline head).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so child collections (`in_mem_tuples`) release
//   their tracked bytes before `tracker` destructs. `spill_files` is declared
//   BEFORE `merge_cursors` so `~SortState()` / `Cleanup()` destroys open
//   `SequentialSpillFile::Reader`s before closing and unlinking `spill_files`.
struct SortState {
  static constexpr size_t kMaxMergeFanIn = 32;

  struct SortRun {
    size_t file_idx = 0;
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    uint64_t row_count = 0;
    uint32_t run_id = 0;
  };

  struct MergeCursor {
    SequentialSpillFile::Reader reader;
    RowLayout::RowBuffer current;
    uint32_t run_id = 0;
    uint64_t seq_in_run = 0;
  };

  explicit SortState(const ExecContext* ctx = nullptr,
                     detail::PipelineTelemetryTable* tel = nullptr,
                     const PhysicalPlanNode* node = nullptr);
  ~SortState() noexcept;

  SortState(const SortState&) = delete;
  SortState& operator=(const SortState&) = delete;

  // Idempotently reports peak memory and unreported spill deltas to
  // `EXPLAIN ANALYZE` telemetry (safe across `Finalize`, exhaustion, `Close`).
  void ReportTelemetry() noexcept;

  // Releases merge cursors, unlinks spill files, frees in-memory blocks,
  // and flushes final telemetry. Idempotent and safe on early `LIMIT` or error.
  void Cleanup() noexcept;

  // Returns the primary writable spill file (lazily creating slot 0).
  [[nodiscard]] SequentialSpillFile& ActiveSpillFile();

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  std::vector<SortOrderSpec> order_specs;
  size_t num_keys = 0;
  size_t num_payload = 0;
  RowLayout layout;
  std::unique_ptr<TupleDataCollection> in_mem_tuples;
  std::vector<uint64_t> sorted_perm;

  // Declared STRICTLY BEFORE `merge_cursors` so all open readers destruct
  // before any spill file closes/unlinks.
  std::vector<SequentialSpillFile> spill_files;
  std::vector<SortRun> runs;
  uint32_t next_run_id = 0;

  std::vector<std::unique_ptr<MergeCursor>> merge_cursors;
  std::vector<size_t> merge_heap;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Blocking sort sink evaluating `order_by` key expressions, buffering compact
// `[keys..., payload...]` rows into `TupleDataCollection`, spilling sorted runs
// into a single `SequentialSpillFile` when `work_mem` is exceeded, and running
// multi-pass K-way merge compaction in `Finalize()`.
class SortSink final : public PhysicalSink {
 public:
  SortSink(std::shared_ptr<SortState> state,
           std::vector<BoundOrderByItem> order_by,
           std::vector<LogicalType> schema_types,
           const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] Status FlushInMemoryRun();
  [[nodiscard]] std::unique_ptr<SortSink> CreateWorkerSink() const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);
  [[nodiscard]] const std::shared_ptr<SortState>& state() const noexcept {
    return state_;
  }

 private:
  [[nodiscard]] Status CompactRunsIfNeeded();

  std::shared_ptr<SortState> state_;
  std::vector<BoundOrderByItem> order_by_;
  std::vector<LogicalType> schema_types_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming source emitting sorted tuples from `SortState` (either gathered
// directly from in-memory `TupleDataCollection` or streamed from a K-way
// min-heap over spilled runs) in batches of at most `kStandardVectorSize`.
class SortSource final : public PhysicalSource {
 public:
  SortSource(std::shared_ptr<SortState> state,
             std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  std::shared_ptr<SortState> state_;
  std::vector<LogicalType> output_types_;
  size_t cursor_ = 0;
};

// Shared bounded max-heap & spill-fallback state owned jointly by `TopNSink`
// and `TopNSource`.
//
// Execution Modes:
//   - `ZERO_LIMIT`: `limit == 0` -> returns `SinkResult::FINISHED` immediately
//     without buffering any rows.
//   - `HEAP`: bounded `O(K)` slot pool of non-movable `RowBuffer`s ordered as a
//     max-heap by `(CompareRows, seq)` so `heap.front()` is always the worst
//     row. If `work_mem` is exceeded mid-stream, flushes the sorted heap to
//     `fallback_sort->spill_file` as `SortRun 0` (`run_id = 0`), frees ALL heap
//     memory BEFORE opening `fallback_sort` runs (`run_id >= 1`), preserving
//     exact stability with zero 2x peak memory spike.
//   - `FALLBACK_SORT`: large-`K` (`offset + limit > kMaxTopNHeapRows`), NULL
//     `limit`, or post-spill fallback routed through internal `SortState`
//     (`telemetry = nullptr` so `TopNState::ReportTelemetry()` owns telemetry).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so `slots` and `fallback_source`/`fallback_sort`
//   destruct and release memory strictly before `tracker` destructs.
struct TopNState {
  static constexpr int64_t kMaxTopNHeapRows = 100000;

  enum class Mode : uint8_t {
    ZERO_LIMIT = 0,
    HEAP = 1,
    FALLBACK_SORT = 2,
  };

  struct HeapEntry {
    RowLayout::RowBuffer row;
    uint64_t seq = 0;
    uint64_t tracked_bytes = 0;
  };

  TopNState(std::optional<int64_t> limit_val, std::optional<int64_t> offset_val,
            const ExecContext* ctx = nullptr,
            detail::PipelineTelemetryTable* tel = nullptr,
            const PhysicalPlanNode* node = nullptr);
  ~TopNState() noexcept;

  TopNState(const TopNState&) = delete;
  TopNState& operator=(const TopNState&) = delete;

  // Releases all heap entries and returns their tracked bytes to `tracker`.
  void ReleaseHeapMemory() noexcept;

  // Idempotently reports combined peak memory and spill deltas to telemetry.
  void ReportTelemetry() noexcept;

  // Releases heap buffers, fallback sort cursors/spill files, and flushes final
  // telemetry. Idempotent and safe on early termination or error.
  void Cleanup() noexcept;

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;

  std::optional<int64_t> limit_opt;
  int64_t offset_val = 0;
  size_t heap_capacity = 0;
  Mode mode = Mode::HEAP;

  std::vector<SortOrderSpec> order_specs;
  size_t num_keys = 0;
  size_t num_payload = 0;
  RowLayout layout;

  // Non-movable slot pool (`unique_ptr` prevents vector reallocation from
  // invalidating `CompactStringSlot` out-of-line pointers into `varlen_arena`).
  std::vector<std::unique_ptr<HeapEntry>> slots;
  std::vector<size_t> heap;
  uint64_t next_seq = 0;
  size_t sorted_cursor = 0;
  size_t sorted_end = 0;

  // Fallback external sort components (used directly for large/NULL `K` or on
  // mid-stream `work_mem` spill handoff). Always constructed with
  // `telemetry = nullptr`.
  std::shared_ptr<SortState> fallback_sort;
  std::unique_ptr<SortSource> fallback_source;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Blocking TopN sink maintaining a bounded max-heap of at most `offset + limit`
// rows (with zero-allocation fast-reject via `CompareVectorsToCompactRow`) and
// seamless single-tracker spill handoff to `SortSink` if `work_mem` is exceeded.
class TopNSink final : public PhysicalSink {
 public:
  TopNSink(std::shared_ptr<TopNState> state,
           std::vector<BoundOrderByItem> order_by,
           std::vector<LogicalType> schema_types,
           const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] bool IsZeroLimit() const noexcept {
    return state_ != nullptr && state_->mode == TopNState::Mode::ZERO_LIMIT;
  }
  [[nodiscard]] std::unique_ptr<TopNSink> CreateWorkerSink() const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);

 private:
  [[nodiscard]] std::vector<BoundOrderByItem> CloneOrderByForFallback() const;
  [[nodiscard]] Status FlushHeapToSortRun(SortState* dst_sort,
                                          TopNState* src_topn);
  [[nodiscard]] Result<SinkResult> TransitionToSpillFallback(
      const DataChunk& chunk, size_t trigger_row);

  std::shared_ptr<TopNState> state_;
  std::vector<BoundOrderByItem> order_by_;
  std::vector<LogicalType> schema_types_;
  const ExecContext* exec_ctx_ = nullptr;
  std::unique_ptr<SortSink> fallback_sink_;
};

// Streaming TopN source emitting `[offset .. offset + limit)` rows either from
// the finalized in-memory heap or by slicing `fallback_source`.
class TopNSource final : public PhysicalSource {
 public:
  TopNSource(std::shared_ptr<TopNState> state,
             std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  std::shared_ptr<TopNState> state_;
  std::vector<LogicalType> output_types_;
  int64_t remaining_offset_ = 0;
  std::optional<int64_t> remaining_limit_;
  DataChunk fallback_chunk_;
  bool fallback_chunk_init_ = false;
};

}  // namespace rocksql
