#pragma once

// =============================================================================
// execution/analytics_operators.hpp — Blocking & Join Physical Operators
// =============================================================================
//
// Declares analytical pipeline breakers and join operators:
//   - Sort:             `SortState`, `SortSink`, `SortSource`
//   - TopN:             `TopNState`, `TopNSink`, `TopNSource` (bounded heap
//                       sort with single-tracker spill fallback to `SortState`)
//   - Distinct:         `DistinctState`, `DistinctSink`, `DistinctSource`
//   - Hash Aggregate:   `HashAggGroupState`, `HashAggState`, `HashAggSink`,
//                       `HashAggSource` (over-aligned RAII `AggregateFunction`
//                       state engine)
//   - Hash Join:        `HashJoinState`, `HashJoinBuildSink`,
//                       `HashJoinProbeOp`, `HashJoinProbeSink`,
//                       `HashJoinUnmatchedSource`
//   - Nested-Loop Join: `NestedLoopJoinState`, `NestedLoopBuildSink`,
//                       `NestedLoopProbeOp`, `NestedLoopProbeSink`,
//                       `NestedLoopUnmatchedSource`
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/hash_table.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/scan_operators.hpp"
#include "execution/tuple_data_collection.hpp"
#include "planner/logical_plan.hpp"
#include "txn/spill_store.hpp"

namespace rocksql {

struct PhysicalPlanNode;
class Pipeline;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Shared compact-row & external K-way merge state owned jointly by `SortSink`
// (child pipeline tail) and `SortSource` (parent pipeline head).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so child collections (`in_mem_tuples`) release
//   their tracked bytes before `tracker` destructs. `spill_file` is declared
//   BEFORE `merge_cursors` so `~SortState()` / `Cleanup()` destroys open
//   `SequentialSpillFile::Reader`s before closing and unlinking `spill_file`.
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
  // before any spill file closes/unlinks (I6).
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

// Shared compact-row & partitioned Grace-Hash deduplication state owned jointly
// by `DistinctSink` and `DistinctSource`, matching PostgreSQL distinctness
// (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, `INTERVAL '1 mon' == '30 days'`,
// `JSONB '1' == '1.0'`).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so `tuples` and `ht` release tracked bytes
//   before `tracker` destructs.
struct DistinctState {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;

  struct PendingPartition {
    SequentialSpillFile file;
    uint32_t depth = 0;
  };

  explicit DistinctState(const ExecContext* ctx = nullptr,
                         detail::PipelineTelemetryTable* tel = nullptr,
                         const PhysicalPlanNode* node = nullptr);
  ~DistinctState() noexcept;

  DistinctState(const DistinctState&) = delete;
  DistinctState& operator=(const DistinctState&) = delete;

  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> tuples;
  LinearProbingHashTable ht;

  std::vector<SequentialSpillFile> sink_partitions;
  std::vector<PendingPartition> pending_partitions;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool finalized = false;
  bool closed = false;
};

// Blocking duplicate-elimination sink using `LinearProbingHashTable` +
// `TupleDataCollection` in memory, transitioning to 16-way partitioned spill
// when `work_mem` is exceeded.
class DistinctSink final : public PhysicalSink {
 public:
  DistinctSink(std::shared_ptr<DistinctState> state,
               std::vector<LogicalType> schema_types,
               const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] std::unique_ptr<DistinctSink> CreateWorkerSink() const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);

 private:
  [[nodiscard]] Status TransitionToSpill(std::string* jsonb_scratch,
                                         std::string* spill_buf);

  std::shared_ptr<DistinctState> state_;
  std::vector<LogicalType> schema_types_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming source emitting deduplicated rows from `DistinctState` in batches
// of at most `kStandardVectorSize`, deduplicating one spilled partition at a
// time with recursive skew splitting and immediate partition unlink.
class DistinctSource final : public PhysicalSource {
 public:
  DistinctSource(std::shared_ptr<DistinctState> state,
                 std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Status LoadNextPartition();

  std::shared_ptr<DistinctState> state_;
  std::vector<LogicalType> output_types_;
  uint64_t cursor_ = 0;
};

// Per-group over-aligned aggregate state buffer slot (`state_buf +
// agg_specs[j].state_offset`). Group key values live compactly inside
// `HashAggState::group_keys` (`TupleDataCollection`), eliminating per-group
// `std::vector<Value>` allocations.
struct HashAggGroupState {
  uint8_t* state_buf = nullptr;
  size_t state_align = alignof(std::max_align_t);
  size_t initialized_count = 0;

  HashAggGroupState() = default;
  HashAggGroupState(const HashAggGroupState&) = delete;
  HashAggGroupState& operator=(const HashAggGroupState&) = delete;

  HashAggGroupState(HashAggGroupState&& other) noexcept
      : state_buf(other.state_buf),
        state_align(other.state_align),
        initialized_count(other.initialized_count) {
    other.state_buf = nullptr;
    other.initialized_count = 0;
  }

  // Move assignment is deliberately deleted: overwriting an already-populated
  // `state_buf` without access to `HashAggState::agg_specs` would skip
  // non-trivial aggregate `destroy` hooks and leak the over-aligned buffer.
  HashAggGroupState& operator=(HashAggGroupState&&) = delete;
};

// Shared compact-row & Partition-Freeze spilled aggregation state passed from
// `HashAggSink` (child pipeline) to `HashAggSource` (parent pipeline).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so `group_keys`, `group_ht`, `active_results`,
//   and `DestroyActiveGroups()` release all tracked bytes before `tracker`
//   destructs.
struct HashAggState {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;

  struct PendingPartition {
    SequentialSpillFile file;
    SequentialSpillFile partial_agg_file;
    uint32_t depth = 0;
  };

  // Per-aggregate spillable `(group_id, arg_0, ..., arg_{m-1})` deduplicator
  // backing generalized `agg(DISTINCT ...)` for both global (`num_group_cols ==
  // 0`) and grouped aggregation.
  //
  // Memory & Spill Contract:
  //   - `keys` and `ht` register all allocated bytes against `HashAggState::tracker`.
  //   - When resident memory exceeds `work_mem`, `DistinctAggTracker` freezes
  //     its in-memory `ht` (continuing to skip already-seen tuples in O(1)) and
  //     streams unseen `(group_id, args...)` tuples to 16 Grace-Hash spill
  //     partitions. `FinalizeActiveGroupsToResults` drops the frozen in-memory
  //     table and drains each spilled partition one at a time with recursive
  //     Partition-Freeze skew splitting.
  struct DistinctAggTracker {
    explicit DistinctAggTracker(RowLayout key_layout, MemoryTracker* mem_tracker)
        : layout(std::move(key_layout)),
          keys(std::make_unique<TupleDataCollection>(layout, mem_tracker)),
          ht(mem_tracker) {}

    ~DistinctAggTracker() noexcept { Reset(); }

    DistinctAggTracker(const DistinctAggTracker&) = delete;
    DistinctAggTracker& operator=(const DistinctAggTracker&) = delete;

    // Resets in-memory hash/tuple buffers and unlinks any open spill partitions.
    void Reset() noexcept {
      ht.Reset();
      if (keys != nullptr) {
        keys->Reset();
      }
      for (SequentialSpillFile& part : spill_partitions) {
        part.Reset();
      }
      spill_partitions.clear();
      spilled = false;
    }

    RowLayout layout;
    std::unique_ptr<TupleDataCollection> keys;
    LinearProbingHashTable ht;
    std::vector<SequentialSpillFile> spill_partitions;
    bool spilled = false;
  };

  static constexpr size_t kInvalidColOffset = static_cast<size_t>(-1);

  explicit HashAggState(const ExecContext* ctx = nullptr,
                        detail::PipelineTelemetryTable* tel = nullptr,
                        const PhysicalPlanNode* node = nullptr);
  ~HashAggState() noexcept;

  HashAggState(const HashAggState&) = delete;
  HashAggState& operator=(const HashAggState&) = delete;

  // Syncs `groups.capacity() * sizeof(HashAggGroupState)` with `tracker`.
  void SyncGroupVecTrackedBytes() noexcept;

  // Adjusts tracked dynamic aggregate heap bytes (`after - before`) against
  // `tracker` (used by variable-sized accumulators such as `array_agg` and
  // `string_agg`).
  void AdjustTrackedAggDynamicBytes(uint64_t before, uint64_t after) noexcept;

  // Destroys every initialized aggregate state across active groups and
  // releases over-aligned buffers, `group_ht`, `group_keys`, and all active
  // `distinct_trackers`.
  void DestroyActiveGroups() noexcept;

  // Idempotently reports peak memory and unreported spill deltas to telemetry.
  void ReportTelemetry() noexcept;

  // Releases all active groups, result buffers, and `.spill` files cleanly.
  void Cleanup() noexcept;

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  std::vector<LogicalType> output_types;
  size_t num_group_cols = 0;
  size_t num_grouping_funcs = 0;
  bool has_set_id_col = false;
  uint64_t total_input_rows = 0;
  std::vector<std::vector<size_t>> grouping_sets;
  std::vector<std::vector<int32_t>> grouping_bitmasks;
  std::vector<AggregateExecSpec> agg_specs;
  size_t group_state_bytes = 0;
  size_t group_state_align = alignof(std::max_align_t);

  // Number of physical key columns stored in `group_keys` (`num_group_cols` on
  // the standard single-set path; `1 + num_group_cols` when `has_set_id_col`
  // prepends `INT4 set_id` for `GROUPING SETS / ROLLUP / CUBE / ()`).
  [[nodiscard]] size_t NumKeyCols() const noexcept {
    return num_group_cols + (has_set_id_col ? 1 : 0);
  }

  RowLayout group_layout;
  RowLayout spill_layout;
  std::vector<size_t> arg_col_offsets;
  std::vector<size_t> filter_col_offsets;

  std::unique_ptr<TupleDataCollection> group_keys;
  LinearProbingHashTable group_ht;
  std::vector<HashAggGroupState> groups;
  std::vector<std::unique_ptr<DistinctAggTracker>> distinct_trackers;
  uint64_t tracked_group_state_bytes = 0;
  uint64_t tracked_group_vec_bytes = 0;
  uint64_t tracked_agg_dynamic_bytes = 0;

  std::unique_ptr<TupleDataCollection> active_results;
  std::vector<SequentialSpillFile> sink_partitions;
  std::vector<SequentialSpillFile> partial_agg_partitions;
  std::vector<PendingPartition> pending_partitions;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool resident_flushed_to_partial = false;
  bool finalized = false;
  bool closed = false;
};

// Blocking hash-aggregation sink grouping rows via compact `TupleDataCollection`
// + `LinearProbingHashTable` with Partition-Freeze spilling when `work_mem` is
// exceeded.
class HashAggSink final : public PhysicalSink {
 public:
  HashAggSink(std::shared_ptr<HashAggState> state,
              std::vector<std::unique_ptr<BoundExpr>> group_by,
              std::vector<std::unique_ptr<BoundAggExpr>> aggregates,
              const ExecContext* exec_ctx = nullptr,
              std::vector<std::vector<size_t>> grouping_sets = {},
              std::vector<std::vector<size_t>> grouping_func_args = {});

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] bool HasDistinctAgg() const noexcept;
  [[nodiscard]] std::unique_ptr<HashAggSink> CreateWorkerSink() const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);

 private:
  std::shared_ptr<HashAggState> state_;
  std::vector<std::unique_ptr<BoundExpr>> group_by_;
  std::vector<std::unique_ptr<BoundAggExpr>> aggregates_;
  std::vector<std::vector<size_t>> grouping_sets_orig_;
  std::vector<std::vector<size_t>> grouping_func_args_orig_;
  const ExecContext* exec_ctx_ = nullptr;
  Status layout_status_ = Status::Ok();
};

// Streaming source emitting finalized `[group_by..., aggregates...]` tuples from
// `HashAggState` in batches of at most `kStandardVectorSize`, processing
// spilled partitions one at a time with recursive Partition-Freeze skew splits.
class HashAggSource final : public PhysicalSource {
 public:
  HashAggSource(std::shared_ptr<HashAggState> state,
                std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Status LoadNextPartition();

  std::shared_ptr<HashAggState> state_;
  std::vector<LogicalType> output_types_;
  uint64_t cursor_ = 0;
};

// Shared compact-row & Grace Hash Join state passed across `HashJoinBuildSink`,
// `HashJoinProbeOp` / `HashJoinProbeSink`, and `HashJoinUnmatchedSource`.
//
// Physical Plan Orientation (`PhysicalHashJoinNode`):
//   - `children[0]` is ALWAYS Build; `children[1]` is ALWAYS Probe.
//   - `join_type` is expressed in `(Build, Probe)` orientation:
//       * `build_outer = (join_type == LEFT || join_type == FULL)`
//       * `probe_outer = (join_type == RIGHT || join_type == FULL)`
//   - `output_build_first == true` emits `build || probe`; `false` emits
//     `probe || build` (matching `PhysicalHashJoinNode::schema`).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so all collections/HTs/aux vectors release
//   bytes before `tracker` destructs; all `SequentialSpillFile` members are
//   declared BEFORE `SequentialSpillFile::Reader` members, and `Cleanup()`
//   resets readers strictly before closing/unlinking spill files.
// Per-worker mutable cursor & candidate-batch buffer for lock-free parallel
// `HashJoinProbeOp` execution against a read-only in-memory `HashJoinState`.
struct HashJoinProbeLocalState {
  static constexpr uint64_t kNoNext = UINT64_MAX;

  DataChunk cand_chunk;
  bool has_active_probe_input = false;
  size_t probe_cursor = 0;
  uint64_t chain_cursor = kNoNext;
  std::vector<uint64_t> probe_heads;
  std::vector<uint8_t> probe_matched;
  std::vector<uint64_t> cand_build_indices;
  std::vector<size_t> cand_probe_rows;
  std::vector<size_t> direct_unmatched_probes;
  std::vector<size_t> finished_cand_probes;

  void ResetCursor() noexcept {
    has_active_probe_input = false;
    probe_cursor = 0;
    chain_cursor = kNoNext;
    probe_heads.clear();
    probe_matched.clear();
  }
};

struct HashJoinState {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;
  static constexpr uint64_t kNoNext = UINT64_MAX;

  // Flat FIFO bucket list head/tail indices inside `build_tuples`.
  struct KeyBucket {
    uint64_t head = kNoNext;
    uint64_t tail = kNoNext;
  };

  struct PendingPair {
    SequentialSpillFile build_file;
    SequentialSpillFile probe_file;
    uint32_t depth = 0;
  };

  explicit HashJoinState(const ExecContext* ctx = nullptr,
                         detail::PipelineTelemetryTable* tel = nullptr,
                         const PhysicalPlanNode* node = nullptr);
  ~HashJoinState() noexcept;

  HashJoinState(const HashJoinState&) = delete;
  HashJoinState& operator=(const HashJoinState&) = delete;

  void InitLayouts(std::vector<LogicalType> key_col_types);
  void InitResidualChunkFor(DataChunk* target_cand_chunk) const;
  void InitResidualChunk();
  void SyncAuxTrackedBytes() noexcept;
  void ReleaseInMemoryBuild() noexcept;
  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;

  // Merges parallel worker-local build states into `*this` before `Finalize()`
  // (aggregates `total_build_rows`/`build_has_null_key`, merges in-memory
  // `build_tuples` + resizes `build_matched`, or concatenates 16-way spilled
  // `build_partitions` + `null_key_build_file` + `spilled_rf_states`).
  [[nodiscard]] Status CombineBuildStates(
      std::vector<std::shared_ptr<HashJoinState>>* local_states);

  // Prepares spilled `(build, probe)` partition pairs for streaming join
  // draining (idempotent; called by `HashJoinProbeOp::Drain()` or
  // `HashJoinProbeSink::Finalize()`).
  [[nodiscard]] Status PrepareSpilledPairs();

  // Shared vectorized probe core operating over `(key_vecs, probe_payload_vecs)`
  // against the currently resident `build_tuples` / `build_ht`. Strictly `const`
  // on `HashJoinState` so parallel workers probe lock-free using their own
  // `local` cursor state and optional `build_matched_out` bitmap!
  [[nodiscard]] Result<OperatorResult> ProbeBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed, HashJoinProbeLocalState* local,
      std::vector<uint8_t>* build_matched_out = nullptr) const;

  [[nodiscard]] Result<OperatorResult> ProbeSemiAntiBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] Result<OperatorResult> ProbeMarkBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] Result<OperatorResult> ProbeSingleBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] bool PreservesUnmatchedProbe() const noexcept {
    return probe_outer || join_type == JoinType::ANTI ||
           join_type == JoinType::MARK || join_type == JoinType::SINGLE;
  }

  void ResetActiveProbeCursor() noexcept { spilled_probe_local.ResetCursor(); }

  // Streams the next output batch across spilled Grace Hash Join partition
  // pairs, unmatched build rows, `null_key_build_file`, and
  // `unmatched_probe_file`.
  [[nodiscard]] Result<SourceResult> NextSpilledOutputChunk(DataChunk* output);

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  JoinType join_type = JoinType::INNER;
  bool build_outer = false;
  bool probe_outer = false;
  bool output_build_first = true;
  std::vector<LogicalType> key_types;
  std::vector<LogicalType> build_types;
  std::vector<LogicalType> probe_types;
  std::vector<LogicalType> output_types;

  RowLayout key_layout;
  RowLayout build_layout;
  RowLayout probe_layout;
  bool layouts_initialized = false;

  // Optional residual predicate owned on `HashJoinState` so both inline
  // `HashJoinProbeOp` and spilled `HashJoinUnmatchedSource` can evaluate it.
  std::unique_ptr<BoundExpr> residual_condition;

  // Per-key null-safe equality flags (`true` for `IS NOT DISTINCT FROM`),
  // plus `MARK` join metadata and global build-side NULL/empty tracking.
  std::vector<bool> null_safe_keys;
  std::unique_ptr<BoundExpr> mark_test_expr;
  bool mark_null_aware = false;
  bool mark_uncorrelated_equi = false;
  uint64_t total_build_rows = 0;
  bool build_has_null_key = false;

  // Static build-side Runtime Filter descriptors and optional incremental
  // states populated when the build side transitions to Grace-Hash spill.
  std::vector<RuntimeFilterBuildSpec> rf_builds;
  std::vector<std::shared_ptr<RuntimeFilterState>> spilled_rf_states;

  // Active in-memory build hash table (used both for in-memory fast path and
  // for the currently loaded spilled Grace-Hash partition).
  std::unique_ptr<TupleDataCollection> build_tuples;
  LinearProbingHashTable build_ht;
  std::vector<KeyBucket> key_buckets;
  std::vector<uint64_t> next_in_chain;
  std::vector<uint8_t> build_matched;
  uint64_t tracked_aux_bytes = 0;

  // Buffered probe-phase output chunks used ONLY for in-memory `build_outer`.
  std::vector<DataChunk> probe_output_chunks;

  // Spilled Grace-Hash partition files (declared BEFORE all `Reader`s).
  std::vector<SequentialSpillFile> build_partitions;
  std::vector<SequentialSpillFile> probe_partitions;
  SequentialSpillFile null_key_build_file;
  SequentialSpillFile unmatched_probe_file;
  std::vector<PendingPair> pending_pairs;

  // Active spilled partition files & cursors (`Reader`s declared AFTER files).
  enum class SpillPhase : uint8_t {
    UNINITIALIZED = 0,
    STREAM_UNMATCHED_PROBES,
    LOAD_NEXT_PAIR,
    STREAM_EMPTY_PROBE_BUILD,
    STREAM_EMPTY_BUILD_PROBE,
    PROBE_ACTIVE_PAIR,
    EMIT_UNMATCHED_BUILD,
    STREAM_NULL_KEY_BUILD,
    DONE,
  };

  SpillPhase spill_phase = SpillPhase::UNINITIALIZED;
  SequentialSpillFile active_build_file;
  SequentialSpillFile active_probe_file;
  uint32_t active_pair_depth = 0;
  uint64_t active_pair_seed = 0;
  uint64_t active_unmatched_build_cursor = 0;

  SequentialSpillFile::Reader active_build_reader;
  SequentialSpillFile::Reader active_probe_reader;
  SequentialSpillFile::Reader null_key_build_reader;
  SequentialSpillFile::Reader unmatched_probe_reader;

  // Reusable batch and fan-out probe state used strictly by sequential spilled
  // partition draining (`NextSpilledOutputChunk`).
  HashJoinProbeLocalState spilled_probe_local;
  DataChunk spilled_probe_chunk;
  bool spilled_probe_batch_active = false;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool pairs_prepared = false;
  bool build_finalized = false;
  bool probe_finalized = false;
  bool closed = false;
};

// Build-side pipeline sink materializing `children[0]` rows into `HashJoinState`
// (`TupleDataCollection` + `LinearProbingHashTable`), transitioning to 16-way
// Grace-Hash partitioning when `work_mem` is exceeded.
class HashJoinBuildSink final : public PhysicalSink {
 public:
  HashJoinBuildSink(std::shared_ptr<HashJoinState> state,
                    std::vector<std::unique_ptr<BoundExpr>> build_keys,
                    const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  // Parallel worker support: spawns an independent worker-local build sink
  // (`telemetry = nullptr`) and merges all worker states before `Finalize()`.
  [[nodiscard]] std::unique_ptr<HashJoinBuildSink> CreateWorkerSink() const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);

  [[nodiscard]] const std::shared_ptr<HashJoinState>& state() const noexcept {
    return state_;
  }

 private:
  [[nodiscard]] Status TransitionBuildToSpill(std::string* jsonb_scratch,
                                              std::string* spill_buf);

  std::shared_ptr<HashJoinState> state_;
  std::vector<std::unique_ptr<BoundExpr>> build_keys_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming hash-probe operator supporting `INNER`, `LEFT`, `RIGHT`, `FULL`,
// `SEMI`, and `ANTI` semantics, `output_build_first` column ordering, optional
// `residual_condition` filtering, unbounded fan-out via `HAVE_MORE_OUTPUT`, and
// post-EOF Grace Hash Join partition draining via `Drain()`.
class HashJoinProbeOp final : public PhysicalOperator {
 public:
  HashJoinProbeOp(std::shared_ptr<HashJoinState> state,
                  std::vector<std::unique_ptr<BoundExpr>> probe_keys,
                  std::unique_ptr<BoundExpr> residual_condition,
                  const ExecContext* exec_ctx = nullptr,
                  bool owns_shared_cleanup = true,
                  std::vector<uint8_t>* local_build_matched = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

  // Clones a lock-free worker-local `HashJoinProbeOp` (`owns_shared_cleanup =
  // false`) sharing read-only `state_`. Only valid when `!state_->spilled`.
  [[nodiscard]] std::unique_ptr<HashJoinProbeOp> CloneForWorker(
      std::vector<uint8_t>* local_build_matched = nullptr) const;

  [[nodiscard]] bool IsSpilled() const noexcept {
    return state_ != nullptr && state_->spilled;
  }

 private:
  [[nodiscard]] Result<OperatorResult> PartitionSpilledProbeBatch(
      const DataChunk& input, DataChunk* output);

  std::shared_ptr<HashJoinState> state_;
  std::vector<std::unique_ptr<BoundExpr>> probe_keys_;
  const ExecContext* exec_ctx_ = nullptr;
  bool owns_shared_cleanup_ = true;
  std::vector<uint8_t>* local_build_matched_ = nullptr;
  HashJoinProbeLocalState probe_local_;
  std::vector<Vector> active_key_vecs_;
};

// Worker-local probe sink used during parallel in-memory `build_outer == true`
// (`LEFT`/`FULL`) probe stages. Accumulates worker-private output chunks and
// `local_build_matched` flags lock-free, merged in `HashJoinProbeSink::Combine`.
class HashJoinProbeLocalSink final : public PhysicalSink {
 public:
  HashJoinProbeLocalSink(std::shared_ptr<HashJoinState> state,
                         const HashJoinProbeOp& template_probe_op);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override { return Status::Ok(); }

  std::vector<DataChunk> local_probe_output_chunks;
  std::vector<uint8_t> local_build_matched;

 private:
  std::shared_ptr<HashJoinState> state_;
  std::unique_ptr<HashJoinProbeOp> local_probe_op_;
};

// Probe-side pipeline sink used when `state_->build_outer == true` (`LEFT` or
// `FULL` in `(Build, Probe)` orientation). Drives `HashJoinProbeOp` across each
// incoming probe batch (either buffering in-memory matches or partitioning
// spilled probe tuples to disk) before `HashJoinUnmatchedSource` streams output.
class HashJoinProbeSink final : public PhysicalSink {
 public:
  HashJoinProbeSink(std::shared_ptr<HashJoinState> state,
                    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
                    std::unique_ptr<BoundExpr> residual_condition,
                    const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] bool IsSpilled() const noexcept {
    return state_ != nullptr && state_->spilled;
  }
  [[nodiscard]] std::unique_ptr<HashJoinProbeLocalSink> CreateWorkerSink()
      const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);

 private:
  std::shared_ptr<HashJoinState> state_;
  HashJoinProbeOp probe_op_;
  DataChunk unused_spill_out_;
};

// Downstream source paired with `HashJoinProbeSink` when `build_outer == true`.
// On in-memory path, drains buffered probe batches followed by unmatched build
// rows; on spilled Grace-Hash path, streams partition pairs one at a time.
class HashJoinUnmatchedSource final : public PhysicalSource {
 public:
  HashJoinUnmatchedSource(std::shared_ptr<HashJoinState> state,
                          std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  std::shared_ptr<HashJoinState> state_;
  std::vector<LogicalType> output_types_;
  size_t probe_chunk_cursor_ = 0;
  uint64_t build_cursor_ = 0;
};

// Shared right-side compact materialization and match tracking state for
// `PhysicalNestedLoopJoin` (`CROSS`, `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`,
// `ANTI`). `children[0]` is `left_probe`, `children[1]` is `right_build`, and
// output `schema` is ALWAYS `left || right`.
struct NestedLoopJoinState {
  explicit NestedLoopJoinState(const ExecContext* ctx = nullptr,
                               detail::PipelineTelemetryTable* tel = nullptr,
                               const PhysicalPlanNode* node = nullptr);
  ~NestedLoopJoinState() noexcept;

  NestedLoopJoinState(const NestedLoopJoinState&) = delete;
  NestedLoopJoinState& operator=(const NestedLoopJoinState&) = delete;

  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;

  JoinType join_type = JoinType::INNER;
  bool left_outer = false;
  bool right_outer = false;
  std::vector<LogicalType> left_types;
  std::vector<LogicalType> right_types;
  std::vector<LogicalType> output_types;

  RowLayout right_layout;
  std::unique_ptr<TupleDataCollection> right_tuples;
  std::vector<uint8_t> right_matched;
  uint64_t tracked_matched_bytes = 0;
  std::vector<DataChunk> probe_output_chunks;

  bool build_finalized = false;
  bool probe_finalized = false;
  bool closed = false;
};

// Right-side build sink materializing `children[1]` rows into compact
// `TupleDataCollection` storage for nested-loop join.
class NestedLoopBuildSink final : public PhysicalSink {
 public:
  explicit NestedLoopBuildSink(std::shared_ptr<NestedLoopJoinState> state,
                               const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming nested-loop probe operator evaluating `CROSS`, `SEMI`, `ANTI`,
// or arbitrary non-equi `condition` predicates over `(left_input, right_tuples)`
// pairs with `HAVE_MORE_OUTPUT` pagination across batches exceeding
// `kStandardVectorSize`.
class NestedLoopProbeOp final : public PhysicalOperator {
 public:
  NestedLoopProbeOp(std::shared_ptr<NestedLoopJoinState> state,
                    std::unique_ptr<BoundExpr> condition,
                    const ExecContext* exec_ctx = nullptr,
                    std::unique_ptr<BoundExpr> mark_test_expr = nullptr,
                    bool mark_null_aware = false);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Result<OperatorResult> ExecuteSemiAnti(const DataChunk& input,
                                                        DataChunk* output);
  [[nodiscard]] Result<OperatorResult> ExecuteMark(const DataChunk& input,
                                                   DataChunk* output);
  [[nodiscard]] Result<OperatorResult> ExecuteSingle(const DataChunk& input,
                                                     DataChunk* output);
  void ResetInputCursor() noexcept;

  std::shared_ptr<NestedLoopJoinState> state_;
  std::unique_ptr<BoundExpr> condition_;
  std::unique_ptr<BoundExpr> mark_test_expr_;
  bool mark_null_aware_ = false;
  const ExecContext* exec_ctx_ = nullptr;

  bool has_active_input_ = false;
  size_t left_cursor_ = 0;
  uint64_t right_cursor_ = 0;
  std::vector<uint8_t> left_matched_;

  DataChunk cand_chunk_;
  std::vector<size_t> cand_left_rows_;
  std::vector<uint64_t> cand_right_indices_;
  std::vector<size_t> finished_left_rows_;
};

// Probe-side sink used when `state_->right_outer == true` (`RIGHT` or `FULL`).
class NestedLoopProbeSink final : public PhysicalSink {
 public:
  NestedLoopProbeSink(std::shared_ptr<NestedLoopJoinState> state,
                      std::unique_ptr<BoundExpr> condition,
                      const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  NestedLoopProbeOp probe_op_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Downstream source emitting probe-phase batches followed by unmatched right
// build rows (NULL-padded on left columns) for `RIGHT` / `FULL` nested-loop
// joins.
class NestedLoopUnmatchedSource final : public PhysicalSource {
 public:
  NestedLoopUnmatchedSource(std::shared_ptr<NestedLoopJoinState> state,
                            std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  std::vector<LogicalType> output_types_;
  size_t probe_chunk_cursor_ = 0;
  uint64_t right_cursor_ = 0;
};

// Streaming Index Nested Loop Join probe operator (`INNER`, `LEFT`, `SEMI`,
// `ANTI`, plus `RIGHT` flipped to `LEFT` with `output_outer_first = false`).
//
// Zero-materialization execution:
//   - Pre-evaluates all inner `IndexScanSpec::ranges` bound expressions once
//     per incoming outer `DataChunk` (vectorized), then probes a single reused
//     `PhysicalIndexScan` per outer row against `txn`.
//   - Supports `inner_residual_filter` (evaluated over inner chunk),
//     `residual_condition` (evaluated over `outer || inner`), `SEMI`/`ANTI`
//     first-match short-circuiting, `HAVE_MORE_OUTPUT` fan-out pagination,
//     live `EXPLAIN ANALYZE` `loops` telemetry on `inner_plan_node`, and
//     deterministic iterator cleanup via `Close()`.
class IndexNestedLoopProbeOp final : public PhysicalOperator {
 public:
  IndexNestedLoopProbeOp(
      JoinType join_type, bool output_outer_first,
      std::vector<LogicalType> outer_types,
      std::vector<LogicalType> inner_types,
      std::vector<LogicalType> output_types,
      std::shared_ptr<const TableCatalogEntry> inner_table,
      IndexScanSpec inner_spec, std::vector<uint32_t> inner_projected_cols,
      std::unique_ptr<BoundExpr> inner_residual_filter,
      std::unique_ptr<BoundExpr> residual_condition, const Transaction* txn,
      const ExecContext* exec_ctx = nullptr,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* inner_plan_node = nullptr);

  ~IndexNestedLoopProbeOp() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

  void Close() noexcept override;

 private:
  struct EvaluatedRangeVectors {
    std::vector<Vector> eq_vecs;
    std::optional<Vector> low_vec;
    bool low_inclusive = true;
    std::optional<Vector> high_vec;
    bool high_inclusive = true;
    bool is_point_lookup = false;
  };

  [[nodiscard]] Status EvaluateChunkRanges(const DataChunk& input);
  [[nodiscard]] std::vector<PhysicalIndexScan::ResolvedRange>
  SliceRowRanges(size_t outer_row) const;
  [[nodiscard]] Status EvaluateInnerFilter();
  [[nodiscard]] Result<bool> EvaluateJoinResidual(const DataChunk& outer_chunk,
                                                  size_t outer_row,
                                                  size_t inner_row);
  void AppendMatchedRow(const DataChunk& outer_chunk, size_t outer_row,
                        size_t inner_row, DataChunk* output,
                        size_t out_row) const;
  void AppendUnmatchedOuterRow(const DataChunk& outer_chunk, size_t outer_row,
                               DataChunk* output, size_t out_row) const;

  JoinType join_type_ = JoinType::INNER;
  bool output_outer_first_ = true;
  std::vector<LogicalType> outer_types_;
  std::vector<LogicalType> inner_types_;
  std::vector<LogicalType> output_types_;

  IndexScanSpec lookup_spec_;
  std::unique_ptr<BoundExpr> inner_residual_filter_;
  std::unique_ptr<BoundExpr> residual_condition_;
  PhysicalIndexScan inner_scan_;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* inner_plan_node_ = nullptr;

  bool has_active_input_ = false;
  size_t outer_cursor_ = 0;
  bool probe_active_ = false;
  bool inner_scan_exhausted_ = false;
  bool outer_matched_ = false;

  std::vector<EvaluatedRangeVectors> chunk_range_vecs_;
  DataChunk inner_chunk_;
  size_t inner_row_cursor_ = 0;
  std::vector<uint8_t> inner_filter_passed_;
  DataChunk residual_cand_chunk_;
};

// =============================================================================
// Streaming Sort-Merge Join Source (`MergeJoinSource`)
// =============================================================================
//
// Pulls two ordered child `Pipeline`s lazily via `Pipeline::PullNextChunk()`,
// compares join keys zero-copy via `RowLayout::CompareVectorColumns`, supports
// all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), handles
// composite NULL keys safely without skipping matches, and buffers duplicate
// right-side key groups in a `work_mem`-bounded `TupleDataCollection` that
// spills seamlessly to `SequentialSpillFile` when needed.
//
// Member Destruction Order Invariant:
//   - `tracker_` is declared BEFORE `right_group_tuples_` and
//     `right_matched_flags_` so all tracked allocations release cleanly before
//     `tracker_` destructs.
//   - `group_spill_file_` is declared BEFORE `group_spill_reader_` so any open
//     range reader closes before `group_spill_file_` unlinks.
class MergeJoinSource final : public PhysicalSource {
 public:
  MergeJoinSource(JoinType join_type,
                  std::unique_ptr<Pipeline> left_pipe,
                  std::unique_ptr<Pipeline> right_pipe,
                  std::vector<LogicalType> left_types,
                  std::vector<LogicalType> right_types,
                  std::vector<LogicalType> output_types,
                  std::vector<std::unique_ptr<BoundExpr>> left_keys,
                  std::vector<std::unique_ptr<BoundExpr>> right_keys,
                  std::vector<SortOrderSpec> key_order_specs,
                  std::unique_ptr<BoundExpr> residual_condition,
                  const ExecContext* exec_ctx = nullptr,
                  detail::PipelineTelemetryTable* telemetry = nullptr,
                  const PhysicalPlanNode* plan_node = nullptr);

  ~MergeJoinSource() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  enum class State : uint8_t {
    INIT = 0,
    MERGE_ADVANCE = 1,
    EMIT_GROUP_MATCHES = 2,
    EMIT_UNMATCHED_RIGHT_GROUP = 3,
    DRAIN_LEFT_TAIL = 4,
    DRAIN_RIGHT_TAIL = 5,
    DONE = 6,
  };

  struct StreamCursor {
    Pipeline* pipe = nullptr;
    std::vector<std::unique_ptr<BoundExpr>> key_exprs;
    DataChunk data_chunk;
    std::vector<Vector> key_vecs;
    size_t row_idx = 0;
    bool valid = false;
    bool eof = false;

    [[nodiscard]] Status Advance(const ExecContext* exec_ctx);
    [[nodiscard]] bool CurrentKeyHasNull() const noexcept;
  };

  [[nodiscard]] Status LoadRightGroup();
  void ClearRightGroup() noexcept;
  [[nodiscard]] Status RewindRightGroupReader();
  [[nodiscard]] Result<const uint8_t*> ReadNextGroupRightRow();
  [[nodiscard]] Result<bool> EvaluateResidual(const uint8_t* right_row_ptr);
  void WriteLeftCells(DataChunk* out, size_t out_row) const;
  void WriteRightCursorCells(DataChunk* out, size_t out_row) const;
  void WriteNullRange(DataChunk* out, size_t start_col, size_t col_count,
                      size_t out_row) const;
  void ReportTelemetry() noexcept;

  // Declared FIRST for safe destruction order.
  MemoryTracker tracker_;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;

  JoinType join_type_ = JoinType::INNER;
  std::vector<LogicalType> left_types_;
  std::vector<LogicalType> right_types_;
  std::vector<LogicalType> output_types_;
  std::vector<SortOrderSpec> key_order_specs_;
  std::unique_ptr<BoundExpr> residual_condition_;

  RowLayout key_layout_;
  RowLayout right_layout_;
  RowLayout::RowBuffer group_key_buf_;
  RowLayout::RowBuffer spill_right_row_buf_;

  // `group_spill_file_` declared BEFORE `group_spill_reader_`!
  SequentialSpillFile group_spill_file_;
  std::optional<SequentialSpillFile::Reader> group_spill_reader_;
  std::unique_ptr<TupleDataCollection> right_group_tuples_;
  std::vector<uint8_t> right_matched_flags_;
  uint64_t matched_flags_tracked_bytes_ = 0;
  std::string spill_rec_buf_;

  bool group_spilled_ = false;
  uint64_t group_row_count_ = 0;
  uint64_t group_scan_pos_ = 0;
  bool left_row_matched_ = false;

  std::unique_ptr<Pipeline> left_pipe_;
  std::unique_ptr<Pipeline> right_pipe_;
  StreamCursor left_cursor_;
  StreamCursor right_cursor_;

  // Reusable 1-row buffer for evaluating optional `residual_condition_`.
  DataChunk eval_chunk_;
  Vector eval_out_;
  bool eval_chunk_init_ = false;

  State state_ = State::INIT;
  uint64_t reported_spilled_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  bool closed_ = false;
};

// =============================================================================
// Partitioned Grace-Hash Set Operations (`INTERSECT [ALL]`, `EXCEPT [ALL]`)
// =============================================================================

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

  uint64_t reported_spilled_bytes = 0;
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

// =============================================================================
// Phase 3.3a: Streaming Partition-by-Partition Window Operator
// =============================================================================

// Streaming in-pipeline window operator (`PhysicalOperator`) evaluating one or
// more `BoundWindowExpr`s sharing identical `(partition_by, order_by)` keys.
//
// Execution Architecture:
//   - Partition-streaming: ingests rows until `partition_by` changes
//     (PostgreSQL `IS NOT DISTINCT FROM`), evaluates the completed partition,
//     emits output chunks via `HAVE_MORE_OUTPUT`, and frees partition memory
//     before ingesting the next partition. Final partition flushes in `Drain`.
//   - Window evaluators:
//       * All 11 dedicated window functions (`ROW_NUMBER`, `RANK`,
//         `DENSE_RANK`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`, `LAG`, `LEAD`,
//         `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE`).
//       * All `AggregateFunction` window evaluators (with optional `FILTER`),
//         dispatching to $O(N)$ whole-partition / monotonic-prefix fast paths
//         or an iterative strict left-to-right Segment Tree over
//         `AggregateFunction::combine` ($O(N \log N)$ with RAII `destroy`).
//   - Complete frames: `ROWS`, `GROUPS`, and `RANGE` (numeric & temporal with
//     strict `NULL` isolation and runtime `22013` offset validation), plus all
//     4 `EXCLUDE` modes (`NO_OTHERS`, `CURRENT_ROW`, `GROUP`, `TIES`).
//   - Oversized single-partition spill: flushes to `SequentialSpillFile` when
//     `tracker_.ShouldSpill()` triggers; evaluates streaming-eligible windows
//     in 2-pass $O(1)$-RAM streaming mode directly from disk, and deterministically
//     unlinks all `.spill` files in `Close()` / partition transition.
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

 private:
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

  [[nodiscard]] Status SpillActivePartition();
  [[nodiscard]] Status PreparePartitionForEmit();
  [[nodiscard]] Status EvaluateInMemoryPartition();
  [[nodiscard]] bool AllWindowsSpillStreamEligible() const noexcept;
  [[nodiscard]] Status PrepareSpilledStreamingPartition();
  [[nodiscard]] Status EmitNextOutputBatch(DataChunk* output);
  [[nodiscard]] Status EmitNextSpilledStreamBatch(DataChunk* output);
  void ResetEmitState() noexcept;
  void ReportTelemetry() noexcept;

  // Declared FIRST so every tracked collection releases memory before
  // `tracker_` destructs.
  MemoryTracker tracker_;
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

  RowLayout child_layout_;
  RowLayout part_layout_;
  RowLayout order_layout_;
  RowLayout win_layout_;

  // Active accumulating partition state.
  bool has_active_partition_ = false;
  bool active_spilled_ = false;
  uint64_t active_row_count_ = 0;
  uint64_t spill_seq_ = 0;
  RowLayout::RowBuffer active_part_key_;
  std::unique_ptr<TupleDataCollection> active_tuples_;
  SequentialSpillFile active_spill_file_;

  // Completed partition currently being emitted (in-memory or 2-pass spilled).
  bool emitting_partition_ = false;
  bool emit_is_spilled_stream_ = false;
  uint64_t emit_total_rows_ = 0;
  uint64_t emit_cursor_ = 0;
  std::unique_ptr<TupleDataCollection> emit_tuples_;
  std::unique_ptr<TupleDataCollection> emit_win_tuples_;

  // Spilled streaming partition state (`emit_spill_file_` declared BEFORE
  // `emit_spill_reader_`).
  SequentialSpillFile emit_spill_file_;
  std::optional<SequentialSpillFile::Reader> emit_spill_reader_;
  std::vector<Value> stream_whole_part_values_;
  std::vector<StreamingAggSlot> stream_running_aggs_;
  std::vector<Value> stream_first_values_;
  std::vector<Value> stream_last_values_;
  RowLayout::RowBuffer stream_prev_order_key_;
  bool stream_has_prev_order_key_ = false;
  uint64_t stream_peer_start_ = 0;
  uint64_t stream_peer_group_idx_ = 0;
  // Precomputed peer-group end indices `[group_idx] -> end_row` from Pass 1
  // for `CUME_DIST` on spilled streams, plus finalized aggregate values for
  // multi-row (`size > 1`) peer groups on `RANGE`/`GROUPS` monotonic prefixes
  // (0 entries on unique sort keys, $O(1)$ per tied group).
  std::vector<uint64_t> stream_peer_ends_;
  std::vector<std::unordered_map<uint64_t, Value>> stream_multi_peer_aggs_;

  // Input resumption cursor across `HAVE_MORE_OUTPUT` loops inside `Execute`.
  size_t input_resume_row_ = 0;
  std::string spill_serialize_buf_;

  uint64_t reported_spilled_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  bool closed_ = false;
};

// -----------------------------------------------------------------------------
// Shared Spillable CTE Materialization & Scan Operators (`operators/cte.cpp`)
// -----------------------------------------------------------------------------

// Shared spillable row buffer owned by `CteMaterializeSink` (producer tail)
// and stored in `ExecContext::cte_registry[cte_id]` so any number of
// `CteScanSource` readers (including self-joins and nested expression
// subqueries) can scan it concurrently or repeatedly.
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

  // Flushes currently resident in-memory rows into `spill_file` and drops
  // `in_mem_tuples` so subsequent chunks stream directly to disk.
  [[nodiscard]] Status SpillResidentToDisk();

  // Idempotently reports peak memory and spill deltas to `EXPLAIN ANALYZE`.
  void ReportTelemetry() noexcept;

  // Releases in-memory tuples and unlinks any temporary spill file.
  void Cleanup() noexcept;

  MemoryTracker tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> in_mem_tuples;
  SequentialSpillFile spill_file;
  bool spilled = false;
  uint64_t total_rows = 0;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
  bool closed = false;
};

// Producer sink for `PhysicalCteAnchorNode` (`children[0]`): buffers incoming
// chunks into `CteMaterializeState` (spilling to `SequentialSpillFile` when
// exceeding `work_mem`) and flushes cleanly in `Finalize()`.
class CteMaterializeSink final : public PhysicalSink {
 public:
  CteMaterializeSink(std::shared_ptr<CteMaterializeState> state,
                     const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<CteMaterializeState> state_;
  const ExecContext* exec_ctx_ = nullptr;
  std::string serialize_buf_;
};

struct CteScanGlobalState {
  ~CteScanGlobalState() noexcept;
  void Close() noexcept;

  std::shared_ptr<CteMaterializeState> state;
  std::vector<LogicalType> output_types;
  const ExecContext* exec_ctx = nullptr;

  // In-memory lock-free atomic cursor.
  std::atomic<uint64_t> next_row{0};

  // Spilled batched reader guarded by short mutex.
  std::mutex reader_mu;
  std::optional<SequentialSpillFile::Reader> spill_reader;
  bool reader_exhausted = false;
};

// Consumer leaf source for `PhysicalCteScanNode`: lazily resolves `cte_id`
// from `ExecContext::cte_registry` on first `GetData()` (strictly after the
// anchor producer's `Finalize()`) and streams chunks from either RAM or an
// independent POSIX `pread()` `SequentialSpillFile::Reader`.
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

  [[nodiscard]] Result<std::shared_ptr<CteScanGlobalState>> CreateGlobalState()
      const;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<CteScanGlobalState> global_state) const;

 private:
  uint64_t cte_id_ = 0;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;

  std::shared_ptr<CteMaterializeState> state_;
  std::optional<SequentialSpillFile::Reader> spill_reader_;
  uint64_t cursor_ = 0;
  bool initialized_ = false;
  bool closed_ = false;
};

// -----------------------------------------------------------------------------
// WITH RECURSIVE Streaming Semi-Naive Fixpoint Operators (`operators/cte.cpp`)
// -----------------------------------------------------------------------------

// Spillable single-iteration frontier buffer stored in
// `ExecContext::work_table_registry[cte_id]` while `RecursiveUnionSource`
// executes the recursive term (`children[1]`).
//
// Memory Budget Sharing Invariant:
//   When `external_tracker != nullptr` (provided by `RecursiveUnionSource`),
//   all concurrent buffers (`working_table_`, `next_working_table_`, and
//   `in_mem_seen_` / `seen_ht_`) share ONE `MemoryTracker` bounded by a single
//   `work_mem_bytes` budget and report unified concurrent peak memory on
//   `PhysicalRecursiveUnionNode`. `owned_tracker` is declared FIRST so
//   standalone callers still maintain safe destruction order.
struct WorkingTableState {
  WorkingTableState(std::vector<LogicalType> types,
                    const ExecContext* ctx = nullptr,
                    detail::PipelineTelemetryTable* tel = nullptr,
                    const PhysicalPlanNode* node = nullptr,
                    MemoryTracker* external_tracker = nullptr);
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

  std::optional<MemoryTracker> owned_tracker;
  MemoryTracker* tracker = nullptr;
  bool owns_tracker = true;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> in_mem_tuples;
  SequentialSpillFile spill_file;
  std::string serialize_buf;
  bool spilled = false;
  uint64_t total_rows = 0;

  uint64_t reported_spilled_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool finalized = false;
};

// Leaf source for `PhysicalWorkTableScanNode`: lazily resolves the active
// iteration's `WorkingTableState` from `ExecContext::work_table_registry` on
// first `GetData()` and streams frontier rows from RAM or disk.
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
  std::optional<SequentialSpillFile::Reader> spill_reader_;
  uint64_t cursor_ = 0;
  bool initialized_ = false;
  bool closed_ = false;
};

class PipelineExecutor;

// Lazy streaming semi-naive fixpoint source for `PhysicalRecursiveUnionNode`:
//   - `UNION ALL`: streams anchor and recursive chunks immediately to the
//     downstream consumer while accumulating the next working table, so outer
//     `LIMIT` terminates infinite recursion after pulling only the needed rows.
//   - `UNION` (distinct): deduplicates against a PG `IS NOT DISTINCT FROM`
//     seen set (`TupleDataCollection` + `LinearProbingHashTable`) in RAM; if
//     `work_mem` is exceeded, spills to 16 hash-partitioned `seen_partitions_`
//     with per-iteration candidate dedup, recursive depth-4 re-partitioning
//     for skewed partitions, exact `spill_emit_start_row_` tracking to prevent
//     double emission on mid-iteration spill, and eager dropping of dead
//     `working_table_` memory before loading disk partitions.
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
      SequentialSpillFile* seen_file, SequentialSpillFile* cand_file,
      SequentialSpillFile* root_seen_append, uint32_t depth);
  void ReportTelemetry() noexcept;

  MemoryTracker tracker_;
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

  // Global `UNION` (distinct) seen set (in-memory fast path).
  std::unique_ptr<TupleDataCollection> in_mem_seen_;
  LinearProbingHashTable seen_ht_;

  // Spilled `UNION` (distinct) state (16 hash partitions).
  bool seen_spilled_ = false;
  uint64_t spill_emit_start_row_ = 0;
  std::vector<SequentialSpillFile> seen_partitions_;
  std::vector<SequentialSpillFile> cand_partitions_;

  // Cursor streaming newly discovered rows `[spill_emit_start_row_ .. end)`
  // out of `next_working_table_` during `Phase::EMIT_SPILLED_NEW`.
  uint64_t emit_cursor_ = 0;
  std::optional<SequentialSpillFile::Reader> emit_spill_reader_;

  DataChunk scratch_chunk_;
  std::string jsonb_scratch_;
  std::string serialize_buf_;

  uint64_t reported_spilled_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  bool closed_ = false;
};

// =============================================================================
// Phase 3.3c: Correlated Dependent Join (Apply / LATERAL Fallback) Operator
// =============================================================================

// Streaming correlated Apply operator executing precompiled `right_plan_` once
// per incoming outer row from `children[0]` with `ExecContext::outer_rows`
// pushed at `outer_depth == 1`. Supports `INNER`, `LEFT`, `SEMI`, `ANTI`,
// `SINGLE` (raising SQLSTATE `21000` on `> 1` matches), and `MARK` (2VL/3VL),
// unbounded fan-out via `HAVE_MORE_OUTPUT`, shallow-copied CTE/work-table
// isolation per outer row, cooperative cancellation, and eager `Close()`
// teardown of in-flight inner pipelines.
class DependentJoinOp final : public PhysicalOperator {
 public:
  DependentJoinOp(JoinType join_type, const PhysicalPlanNode* right_plan,
                  std::unique_ptr<BoundExpr> condition,
                  std::unique_ptr<BoundExpr> mark_test_expr,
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
  void ResetInputCursor() noexcept;

  JoinType join_type_ = JoinType::INNER;
  const PhysicalPlanNode* right_plan_ = nullptr;
  std::unique_ptr<BoundExpr> condition_;
  std::unique_ptr<BoundExpr> mark_test_expr_;
  bool mark_null_aware_ = false;
  std::vector<LogicalType> left_types_;
  std::vector<LogicalType> right_types_;
  std::vector<LogicalType> output_types_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  bool collect_telemetry_ = false;
  const ExecContext* exec_ctx_ = nullptr;

  bool has_active_input_ = false;
  size_t left_cursor_ = 0;
  std::vector<std::vector<Value>> active_right_rows_;
  size_t right_cursor_ = 0;
  bool active_left_loaded_ = false;
  bool active_left_matched_ = false;
  DataChunk cand_chunk_;
};

}  // namespace rocksql
