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
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/resource/spill_engine.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "planner/physical_expr.hpp"
#include "planner/plan_types.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/tuple_data_collection.hpp"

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
//   `SpillStream::Reader`s before closing and unlinking `spill_files`.
struct SortState {
  static constexpr size_t kMaxMergeFanIn = 32;
  static constexpr uint32_t kChunkIdShift = 48;
  static constexpr uint64_t kChunkRowMask =
      (uint64_t{1} << kChunkIdShift) - 1;

  [[nodiscard]] static constexpr uint64_t PackChunkRowId(
      size_t chunk_idx, uint64_t local_row_id) noexcept {
    return (static_cast<uint64_t>(chunk_idx) << kChunkIdShift) |
           (local_row_id & kChunkRowMask);
  }

  // O(1) compact row lookup supporting both single-collection `in_mem_tuples`
  // and zero-copy multi-worker `chunked_tuples`.
  [[nodiscard]] const uint8_t* RowPtrAt(uint64_t packed_id) const noexcept {
    if (!chunked_tuples.empty()) {
      const size_t cidx = static_cast<size_t>(packed_id >> kChunkIdShift);
      const uint64_t lid = packed_id & kChunkRowMask;
      return chunked_tuples[cidx]->RowPtr(lid);
    }
    return in_mem_tuples->RowPtr(packed_id);
  }

  // Gathers a sorted permutation slice of payload columns directly into `out`.
  void GatherPermToChunk(std::span<const uint64_t> perm_slice,
                         DataChunk* out) const;

  struct SortRun {
    size_t file_idx = 0;
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    uint64_t row_count = 0;
    uint32_t run_id = 0;
  };

  struct MergeCursor {
    SpillStream::Reader reader;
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
  [[nodiscard]] SpillStream& ActiveSpillFile();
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

  std::vector<SortOrderSpec> order_specs;
  size_t num_keys = 0;
  size_t num_payload = 0;
  RowLayout layout;
  std::unique_ptr<TupleDataCollection> in_mem_tuples;
  // Populated by zero-copy parallel `SortSink::CombineAndFinalizeParallel`
  // so worker `TupleDataCollection`s transfer ownership without
  // row-by-row copying; `sorted_perm` entries pack `(chunk_idx << 48) | row`.
  std::vector<std::unique_ptr<TupleDataCollection>> chunked_tuples;
  std::vector<uint64_t> sorted_perm;

  // Declared STRICTLY BEFORE `merge_cursors` so all open readers destruct
  // before any spill file closes/unlinks.
  std::vector<SpillStream> spill_files;
  std::vector<SortRun> runs;
  uint32_t next_run_id = 0;

  std::vector<std::unique_ptr<MergeCursor>> merge_cursors;
  std::vector<size_t> merge_heap;

  uint64_t total_rows = 0;
  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Blocking sort sink evaluating `order_by` key expressions, buffering compact
// `[keys..., payload...]` rows into `TupleDataCollection`, spilling sorted runs
// into a single `SpillStream` when `work_mem` is exceeded, and running
// multi-pass K-way merge compaction in `Finalize()`.
class SortSink final : public ParallelSinkBase<SortSink, SinkKind::SORT> {
 public:
  SortSink(std::shared_ptr<SortState> state,
           std::vector<PhysicalOrderByItem> order_by,
           std::vector<LogicalType> schema_types,
           const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] Status FlushInMemoryRun();
  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;
  [[nodiscard]] const std::shared_ptr<SortState>& state() const noexcept {
    return state_;
  }

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<SortSink*> worker_sinks) override;
  [[nodiscard]] Result<bool> CombineAndFinalizeTypedParallel(
      std::span<SortSink*> worker_sinks, uint32_t effective_workers) override;

 private:
  [[nodiscard]] Status CompactRunsIfNeeded();

  std::shared_ptr<SortState> state_;
  std::vector<PhysicalOrderByItem> order_by_;
  std::vector<LogicalType> schema_types_;
  const ExecContext* exec_ctx_ = nullptr;

  // Persistent worker-local stateful key executor and reusable key/combined
  // vectors (declared AFTER `order_by_` so `key_exec_` destructs first).
  ExpressionExecutor key_exec_;
  bool key_exec_valid_ = true;
  std::vector<Vector> key_vecs_;
  std::vector<Vector> combined_cols_;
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

  // Called by `PipelineBuilder` ONLY when a `PhysicalWindowNode` sits directly
  // over this `PhysicalSortNode` AND the first `k` items of `sort.order_by`
  // are a verified permutation of `win.partition_by`.
  void SetWindowPartitionKeyCount(size_t k) noexcept override {
    window_partition_key_count_ = k;
  }

  // Native parallel source contract:
  //   - In-memory sorted output ONLY (`state_->runs.empty()`); spilled external
  //     K-way merge stays cleanly sequential.
  //   - Preserves exact global `ORDER BY` via contiguous worker-ID slicing
  //     (`RequiresParallelOrderPreservation() == true`).
  //   - Supports partition-boundary-aligned slicing for `PhysicalWindowOperator`
  //     when `window_partition_key_count_ == partition_key_count`.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr && state_->finalized && !state_->closed &&
           state_->runs.empty();
  }
  [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
      const noexcept override {
    return (state_ != nullptr) ? state_->ActualOutputRows() : std::nullopt;
  }
  [[nodiscard]] bool RequiresParallelOrderPreservation()
      const noexcept override {
    return true;
  }
  [[nodiscard]] bool SupportsPartitionAlignedParallel(
      size_t partition_key_count) const noexcept override {
    return SupportsParallel() && partition_key_count > 0 &&
           window_partition_key_count_ == partition_key_count &&
           state_->num_keys >= partition_key_count;
  }
  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

 private:
  std::shared_ptr<SortState> state_;
  std::vector<LogicalType> output_types_;
  size_t cursor_ = 0;
  size_t window_partition_key_count_ = 0;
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
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized) {
      return std::nullopt;
    }
    if (mode == Mode::ZERO_LIMIT) {
      return uint64_t{0};
    }
    if (mode == Mode::HEAP) {
      return (sorted_end >= sorted_cursor)
                 ? static_cast<uint64_t>(sorted_end - sorted_cursor)
                 : uint64_t{0};
    }
    if (fallback_sort == nullptr) {
      return std::nullopt;
    }
    auto total_opt = fallback_sort->ActualOutputRows();
    if (!total_opt.has_value()) {
      return std::nullopt;
    }
    const uint64_t total = *total_opt;
    const uint64_t off =
        (offset_val > 0) ? static_cast<uint64_t>(offset_val) : uint64_t{0};
    if (off >= total) {
      return uint64_t{0};
    }
    uint64_t rem = total - off;
    if (limit_opt.has_value()) {
      const uint64_t lim = (*limit_opt > 0) ? static_cast<uint64_t>(*limit_opt)
                                            : uint64_t{0};
      rem = std::min(rem, lim);
    }
    return rem;
  }

  OperatorMemoryPool tracker;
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
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Blocking TopN sink maintaining a bounded max-heap of at most `offset + limit`
// rows (with zero-allocation fast-reject via `CompareVectorsToCompactRow`) and
// seamless single-tracker spill handoff to `SortSink` if `work_mem` is exceeded.
class TopNSink final : public ParallelSinkBase<TopNSink, SinkKind::TOP_N> {
 public:
  TopNSink(std::shared_ptr<TopNState> state,
           std::vector<PhysicalOrderByItem> order_by,
           std::vector<LogicalType> schema_types,
           const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] bool IsZeroLimit() const noexcept {
    return state_ != nullptr && state_->mode == TopNState::Mode::ZERO_LIMIT;
  }
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return !IsZeroLimit();
  }
  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<TopNSink*> worker_sinks) override;

 private:
  [[nodiscard]] std::vector<PhysicalOrderByItem> CloneOrderByForFallback() const;
  [[nodiscard]] Status FlushHeapToSortRun(SortState* dst_sort,
                                          TopNState* src_topn);
  [[nodiscard]] Result<SinkResult> TransitionToSpillFallback(
      const DataChunk& chunk, size_t trigger_row);

  std::shared_ptr<TopNState> state_;
  std::vector<PhysicalOrderByItem> order_by_;
  std::vector<LogicalType> schema_types_;
  const ExecContext* exec_ctx_ = nullptr;
  std::unique_ptr<SortSink> fallback_sink_;

  // Persistent worker-local stateful key executor and reusable key/combined
  // vectors (declared AFTER `order_by_` so `key_exec_` destructs first).
  ExpressionExecutor key_exec_;
  bool key_exec_valid_ = true;
  std::vector<Vector> key_vecs_;
  std::vector<Vector> combined_cols_;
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

// =============================================================================
// Partitioned Top-N (`ROW_NUMBER` / `RANK` / `DENSE_RANK` `<= K`)
// =============================================================================

// Shared per-partition bounded Top-K & spill-fallback state owned jointly by
// `PartitionedTopNSink` and `PartitionedTopNSource`.
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so all partition buckets, finalized output
//   rows, and `fallback_sort` release tracked bytes before `tracker` destructs.
struct PartitionedTopNState {
  enum class Mode : uint8_t {
    IN_MEMORY = 0,
    FALLBACK_SORT = 1,
  };

  struct RowEntry {
    RowLayout::RowBuffer row;
    uint64_t seq = 0;
    uint64_t tracked_bytes = 0;
  };

  struct PeerKeyLess {
    const RowLayout* layout = nullptr;
    size_t part_key_count = 0;
    const std::vector<SortOrderSpec>* order_specs = nullptr;

    [[nodiscard]] bool operator()(const uint8_t* lhs,
                                  const uint8_t* rhs) const;
  };

  struct PartitionBucket {
    uint64_t bucket_tracked_bytes = 0;

    // Used for `ROW_NUMBER` (bounded max-heap when `O > 0`, first-K vector when
    // `O == 0`) and for `RANK`/`DENSE_RANK` when `O == 0` (all rank-1 peers).
    std::vector<std::unique_ptr<RowEntry>> rows;

    // Used for `RANK` and `DENSE_RANK` when `O > 0`: ordered map of peer groups
    // from best key (`begin()`) to worst key (`rbegin()`).
    std::map<const uint8_t*, std::vector<std::unique_ptr<RowEntry>>, PeerKeyLess>
        peer_groups;
    uint64_t total_rows = 0;

    explicit PartitionBucket(PeerKeyLess comp) : peer_groups(comp) {}
  };

  struct EmittedRow {
    std::unique_ptr<RowEntry> entry;
    int64_t rank = 1;
  };

  PartitionedTopNState(PartitionedTopNFunc fk, int64_t k,
                       const ExecContext* ctx = nullptr,
                       detail::PipelineTelemetryTable* tel = nullptr,
                       const PhysicalPlanNode* node = nullptr);
  ~PartitionedTopNState() noexcept;

  PartitionedTopNState(const PartitionedTopNState&) = delete;
  PartitionedTopNState& operator=(const PartitionedTopNState&) = delete;

  void ReleaseInMemoryState() noexcept;
  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized || mode != Mode::IN_MEMORY) {
      return std::nullopt;
    }
    return static_cast<uint64_t>(finalized_rows.size());
  }

  OperatorMemoryPool tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;

  PartitionedTopNFunc func_kind = PartitionedTopNFunc::ROW_NUMBER;
  int64_t limit_k = 1;
  Mode mode = Mode::IN_MEMORY;

  // Layout is `[part_keys[0..P-1], order_keys[0..O-1], child_payload[0..C-1]]`,
  // matching `fallback_sort->layout` identically for zero-copy `SortRun 0`
  // spill handoff.
  RowLayout layout;
  size_t num_part_keys = 0;
  size_t num_order_keys = 0;
  size_t num_payload = 0;
  std::vector<SortOrderSpec> part_specs;
  std::vector<SortOrderSpec> order_specs;
  std::vector<SortOrderSpec> combined_specs;

  // In-memory hash table of partitions (`part_hash -> buckets`).
  std::unordered_map<uint64_t, std::vector<std::unique_ptr<PartitionBucket>>>
      partitions;
  // Ordered list of buckets (preserving insertion order for deterministic
  // emission and single-bucket iteration when `num_part_keys == 0`).
  std::vector<PartitionBucket*> bucket_order;
  uint64_t next_seq = 0;

  // Finalized in-memory output stream `(entry, rank)`.
  std::vector<EmittedRow> finalized_rows;
  size_t finalized_cursor = 0;

  // External spill fallback sort state (`telemetry = nullptr`).
  std::shared_ptr<SortState> fallback_sort;

  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Single-threaded O(N log K) hash-partitioned Top-N sink with exact `RANK` /
// `DENSE_RANK` tie handling and `SortRun 0` `work_mem` spill fallback.
class PartitionedTopNSink final : public PhysicalSink {
 public:
  PartitionedTopNSink(std::shared_ptr<PartitionedTopNState> state,
                      std::vector<std::unique_ptr<PhysicalExpr>> partition_by,
                      std::vector<PhysicalOrderByItem> order_by,
                      std::vector<LogicalType> child_types,
                      const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  [[nodiscard]] std::vector<PhysicalOrderByItem> BuildFallbackSortItems() const;
  [[nodiscard]] Status FlushPartitionsToSortRun(SortState* dst_sort);
  [[nodiscard]] Result<SinkResult> TransitionToSpillFallback(
      const DataChunk& chunk, size_t trigger_row);
  [[nodiscard]] PartitionedTopNState::PartitionBucket* FindOrCreateBucket(
      std::span<const Vector> part_vecs, size_t row_idx, uint64_t part_hash);

  std::shared_ptr<PartitionedTopNState> state_;
  std::vector<std::unique_ptr<PhysicalExpr>> partition_by_;
  std::vector<PhysicalOrderByItem> order_by_;
  std::vector<LogicalType> child_types_;
  const ExecContext* exec_ctx_ = nullptr;
  std::unique_ptr<SortSink> fallback_sink_;
  std::string jsonb_hash_scratch_;

  // Persistent stateful executors and reusable key/combined vectors (declared
  // AFTER `partition_by_` and `order_by_` so state trees destruct first).
  ExpressionExecutor part_exec_;
  bool part_exec_valid_ = true;
  ExpressionExecutor order_exec_;
  bool order_exec_valid_ = true;
  std::vector<Vector> part_vecs_;
  std::vector<Vector> order_vecs_;
  std::vector<Vector> all_vecs_;
};

// Streaming source emitting `[child_payload..., rank_col]` rows from either
// the finalized in-memory Top-K partitions or the sorted spill fallback.
class PartitionedTopNSource final : public PhysicalSource {
 public:
  PartitionedTopNSource(std::shared_ptr<PartitionedTopNState> state,
                        std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Status ProcessFallbackRow(const uint8_t* cur_row,
                                          DataChunk* chunk, size_t* out_rows);

  std::shared_ptr<PartitionedTopNState> state_;
  std::vector<LogicalType> output_types_;

  // Streaming state for `FALLBACK_SORT` rank computation.
  size_t fallback_in_mem_cursor_ = 0;
  bool has_prev_ = false;
  RowLayout::RowBuffer prev_row_;
  std::string prev_serialize_scratch_;
  int64_t row_in_part_ = 0;
  int64_t current_rank_ = 0;
  bool part_exhausted_ = false;
};

// O(1)-RAM streaming `PartitionedTopN` operator used when `input_presorted ==
// true` (child already delivers rows ordered by `(partition_by, order_by)`).
// Maintains a single active partition key + previous order peer key across
// chunks, emits rows with `rank <= limit_k` for `ROW_NUMBER`, `RANK`, and
// `DENSE_RANK` with exact SQL `NULL == NULL` grouping/peer equality, and
// slices payload columns zero-copy while preserving input row order.
//
// Member Destruction Order Invariant:
//   `part_exec_` and `order_exec_` are declared AFTER `partition_by_` and
//   `order_by_` so expression state trees destruct before the expressions.
class StreamingPartitionedTopNOp final : public PhysicalOperator {
 public:
  StreamingPartitionedTopNOp(
      PartitionedTopNFunc func_kind, int64_t limit_k,
      std::vector<std::unique_ptr<PhysicalExpr>> partition_by,
      std::vector<PhysicalOrderByItem> order_by,
      std::vector<LogicalType> child_types,
      std::vector<LogicalType> output_types,
      const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  void Close() noexcept override;

 private:
  PartitionedTopNFunc func_kind_ = PartitionedTopNFunc::ROW_NUMBER;
  int64_t limit_k_ = 1;
  std::vector<std::unique_ptr<PhysicalExpr>> partition_by_;
  std::vector<PhysicalOrderByItem> order_by_;
  std::vector<LogicalType> child_types_;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;

  RowLayout part_layout_;
  RowLayout order_layout_;

  // Persistent stateful expression executors and reusable per-chunk key
  // vectors (declared AFTER `partition_by_` and `order_by_`).
  ExpressionExecutor part_exec_;
  bool part_exec_valid_ = true;
  ExpressionExecutor order_exec_;
  bool order_exec_valid_ = true;
  std::vector<Vector> part_vecs_;
  std::vector<Vector> order_vecs_;

  // O(1)-RAM streaming state preserved across multi-chunk partitions.
  bool has_prev_ = false;
  RowLayout::RowBuffer prev_part_key_;
  RowLayout::RowBuffer prev_order_key_;
  int64_t row_in_part_ = 0;
  int64_t current_rank_ = 0;
  bool part_exhausted_ = false;
};

}  // namespace rocksql
