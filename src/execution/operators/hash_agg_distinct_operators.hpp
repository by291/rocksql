#pragma once

// =============================================================================
// execution/operators/hash_agg_distinct_operators.hpp — Spillable Distinct & HashAgg Ops
// =============================================================================
//
// Declares hash-based grouping and deduplication pipeline breakers:
//   - Distinct:       `DistinctState`, `DistinctSink`, `DistinctSource`
//   - Hash Aggregate: `HashAggGroupState`, `HashAggState`, `HashAggSink`,
//                     `HashAggSource`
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
    SpillPartitionHandle part;
    uint32_t depth = 0;
  };

  explicit DistinctState(const ExecContext* ctx = nullptr,
                         detail::PipelineTelemetryTable* tel = nullptr,
                         const PhysicalPlanNode* node = nullptr,
                         uint64_t work_mem_override = 0);
  ~DistinctState() noexcept;

  DistinctState(const DistinctState&) = delete;
  DistinctState& operator=(const DistinctState&) = delete;

  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized || spilled || !pending_partitions.empty()) {
      return std::nullopt;
    }
    return (tuples != nullptr) ? tuples->RowCount() : uint64_t{0};
  }

  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  RowLayout layout;
  std::unique_ptr<TupleDataCollection> tuples;
  LinearProbingHashTable ht;

  // Single-FD partitioned spill writer for this worker/coordinator (strictly 1
  // OS fd per worker instead of 16 per-partition fds).
  PartitionedSpillWriter sink_partitions;
  // Fixed 16-slot coordinator merge accumulator populated during zero-copy
  // `CombineTypedWorkers` and compacted into `pending_partitions` in
  // `Finalize()` (guaranteeing at most one `PendingPartition` per slot
  // `p in [0..kNumPartitions - 1]` with zero duplicates and zero copies).
  std::vector<SpillPartitionHandle> combined_part_handles;
  std::vector<PendingPartition> pending_partitions;

  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool finalized = false;
  bool closed = false;
};

// Blocking duplicate-elimination sink using `LinearProbingHashTable` +
// `TupleDataCollection` in memory, transitioning to 16-way partitioned spill
// when `work_mem` is exceeded.
class DistinctSink final
    : public ParallelSinkBase<DistinctSink, SinkKind::DISTINCT> {
 public:
  DistinctSink(std::shared_ptr<DistinctState> state,
               std::vector<LogicalType> schema_types,
               const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<DistinctSink*> worker_sinks) override;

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

  // Native parallel source contract:
  //   - In-memory: lock-free concurrent `GatherRangeToChunk` across workers.
  //   - Spilled: concurrent `PendingPartition` draining with worker-scaled
  //     `work_mem_bytes = max(kMinWorkMemBytes, parent / effective_workers)`.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr && state_->finalized && !state_->closed;
  }
  [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
      const noexcept override {
    return (state_ != nullptr) ? state_->ActualOutputRows() : std::nullopt;
  }
  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

 private:
  [[nodiscard]] Status LoadNextPartition();

  std::shared_ptr<DistinctState> state_;
  std::vector<LogicalType> output_types_;
  uint64_t cursor_ = 0;
};

// Pointer-stable, strictly over-aligned bump-allocator for packed per-group
// aggregate state buffers in `HashAggState`, replacing per-group
// `::operator new` / `::operator delete` calls.
//
// Block Sizing:
//   Starts at `kInitialBlockBytes` (4 KiB) and doubles per block up to
//   `kMaxBlockBytes` (64 KiB) — or `AlignUp(slot_bytes, block_align)` when a
//   single group exceeds `kMaxBlockBytes` — so low-cardinality queries and
//   tight `work_mem = 64KB` spill tests never waste 64 KiB on group 1 while
//   high-cardinality aggregations pack thousands of groups into contiguous
//   64 KiB blocks with zero heap fragmentation.
//
// Alignment & Lifetime Invariants:
//   - Every allocated block uses `block_align = max(slot_align, max_align_t)`.
//   - If a subsequent `Allocate()` requests a strictly larger `block_align`
//     than the current tail block, a fresh block with the higher alignment is
//     allocated so returned pointers always satisfy `slot_align`.
//   - Pointers returned by `Allocate()` never relocate until `Reset()`.
//   - Caller MUST invoke every non-trivial aggregate `destroy` hook strictly
//     BEFORE calling `Reset()`.
class AggStateArena {
 public:
  static constexpr size_t kInitialBlockBytes = 4 * 1024;
  static constexpr size_t kMaxBlockBytes = 64 * 1024;

  explicit AggStateArena(OperatorMemoryPool* tracker = nullptr) noexcept;
  ~AggStateArena() noexcept;

  AggStateArena(const AggStateArena&) = delete;
  AggStateArena& operator=(const AggStateArena&) = delete;

  // Allocates a strictly `slot_align`-aligned slot of `slot_bytes` bytes
  // (returns `nullptr` when `slot_bytes == 0`; precondition when
  // `slot_bytes > 0`: `slot_align` is a non-zero power of two).
  [[nodiscard]] uint8_t* Allocate(size_t slot_bytes, size_t slot_align);

  // Returns the exact number of bytes the next `Allocate(slot_bytes,
  // slot_align)` call would reserve from `OperatorMemoryPool` (`0` when
  // `slot_bytes == 0` or when the active tail block already has sufficient
  // aligned capacity).
  [[nodiscard]] uint64_t NextBlockGrowthBytes(size_t slot_bytes,
                                              size_t slot_align) const noexcept;

  // Frees all arena blocks and releases exact `tracked_bytes_` from `tracker_`.
  void Reset() noexcept;

  [[nodiscard]] uint64_t ResidentBytes() const noexcept {
    return tracked_bytes_;
  }
  [[nodiscard]] size_t BlockCount() const noexcept { return blocks_.size(); }

 private:
  struct Block {
    uint8_t* data = nullptr;
    size_t capacity = 0;
    size_t used = 0;
    size_t align = alignof(std::max_align_t);
  };

  [[nodiscard]] size_t ComputeNextBlockSize(size_t slot_bytes,
                                            size_t block_align) const noexcept;

  OperatorMemoryPool* tracker_ = nullptr;
  std::vector<Block> blocks_;
  uint64_t tracked_bytes_ = 0;
};

// Per-group pointer into `HashAggState::state_arena` (`state_buf +
// agg_specs[j].state_offset`). Group key values live compactly inside
// `HashAggState::group_keys` (`TupleDataCollection`), eliminating per-group
// `std::vector<Value>` and per-group heap allocations.
struct HashAggGroupState {
  uint8_t* state_buf = nullptr;
  size_t initialized_count = 0;

  HashAggGroupState() = default;
  HashAggGroupState(const HashAggGroupState&) = delete;
  HashAggGroupState& operator=(const HashAggGroupState&) = delete;

  HashAggGroupState(HashAggGroupState&& other) noexcept
      : state_buf(other.state_buf), initialized_count(other.initialized_count) {
    other.state_buf = nullptr;
    other.initialized_count = 0;
  }

  // Move assignment is deliberately deleted: overwriting an already-populated
  // `state_buf` without access to `HashAggState::agg_specs` would skip
  // non-trivial aggregate `destroy` hooks.
  HashAggGroupState& operator=(HashAggGroupState&&) = delete;
};
static_assert(sizeof(HashAggGroupState) == 16);

// Shared compact-row & Partition-Freeze spilled aggregation state passed from
// `HashAggSink` (child pipeline) to `HashAggSource` (parent pipeline).
//
// Member Destruction Order Invariant:
//   `tracker` is declared FIRST so `state_arena`, `group_keys`, `group_ht`,
//   `active_results`, and `DestroyActiveGroups()` release all tracked bytes
//   strictly before `tracker` destructs.
struct HashAggState {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;

  struct PendingPartition {
    SpillPartitionHandle raw_part;
    SpillPartitionHandle partial_part;
    uint32_t depth = 0;
  };

  // Per-aggregate spillable `(group_id, arg_0, ..., arg_{m-1})` deduplicator
  // backing generalized `agg(DISTINCT ...)` for both global (`num_group_cols ==
  // 0`) and grouped aggregation.
  struct DistinctAggTracker {
    explicit DistinctAggTracker(RowLayout key_layout,
                                OperatorMemoryPool* mem_tracker)
        : layout(std::move(key_layout)),
          keys(std::make_unique<TupleDataCollection>(layout, mem_tracker)),
          ht(mem_tracker) {}

    ~DistinctAggTracker() noexcept { Reset(); }

    DistinctAggTracker(const DistinctAggTracker&) = delete;
    DistinctAggTracker& operator=(const DistinctAggTracker&) = delete;

    // Resets in-memory hash/tuple buffers and unlinks any open spill backing
    // file owned by this distinct tracker.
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

  static constexpr size_t kInvalidColOffset = static_cast<size_t>(-1);

  explicit HashAggState(const ExecContext* ctx = nullptr,
                        detail::PipelineTelemetryTable* tel = nullptr,
                        const PhysicalPlanNode* node = nullptr,
                        uint64_t work_mem_override = 0);
  ~HashAggState() noexcept;

  HashAggState(const HashAggState&) = delete;
  HashAggState& operator=(const HashAggState&) = delete;

  // Syncs `groups.capacity() * sizeof(HashAggGroupState)` with `tracker`.
  void SyncGroupVecTrackedBytes() noexcept;

  // Adjusts tracked dynamic aggregate heap bytes (`after - before`) against
  // `tracker` (used by variable-sized accumulators such as `array_agg` and
  // `string_agg`).
  void AdjustTrackedAggDynamicBytes(uint64_t before, uint64_t after) noexcept;

  // Applies a signed net dynamic heap-byte delta against `tracker` (used by
  // batch aggregate kernels reporting `out_dynamic_bytes_delta`).
  void ApplyTrackedAggDynamicBytesDelta(int64_t delta) noexcept;

  // Destroys every initialized aggregate state across active groups and
  // releases over-aligned buffers, `group_ht`, `group_keys`, and all active
  // `distinct_trackers`.
  void DestroyActiveGroups() noexcept;

  // Idempotently reports peak memory and unreported spill deltas to telemetry.
  void ReportTelemetry() noexcept;

  // Releases all active groups, result buffers, and `.spill` files cleanly.
  void Cleanup() noexcept;

  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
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
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized || spilled || resident_flushed_to_partial ||
        !pending_partitions.empty()) {
      return std::nullopt;
    }
    uint64_t total =
        (active_results != nullptr) ? active_results->RowCount() : uint64_t{0};
    for (const auto& part : partitioned_results) {
      if (part != nullptr) {
        total += part->RowCount();
      }
    }
    return total;
  }

  RowLayout group_layout;
  RowLayout spill_layout;
  std::vector<size_t> arg_col_offsets;
  std::vector<size_t> order_col_offsets;
  std::vector<size_t> filter_col_offsets;
  std::vector<std::vector<OrderedAggTracker::KeySpec>> agg_order_keys;

  std::unique_ptr<TupleDataCollection> group_keys;
  LinearProbingHashTable group_ht;
  AggStateArena state_arena;
  std::vector<HashAggGroupState> groups;
  std::vector<std::unique_ptr<DistinctAggTracker>> distinct_trackers;
  std::vector<std::unique_ptr<OrderedAggTracker>> ordered_trackers;
  uint64_t tracked_group_vec_bytes = 0;
  uint64_t tracked_agg_dynamic_bytes = 0;

  std::unique_ptr<TupleDataCollection> active_results;
  // Populated by Radix-partitioned parallel `HashAggSink::CombineAndFinalizeParallel`:
  // holds zero-copy finalized per-partition result collections
  // bound directly to `tracker` without single-threaded global re-hashing.
  std::vector<std::unique_ptr<TupleDataCollection>> partitioned_results;
  // Single OS backing file shared lazily across this worker/coordinator's
  // `sink_partitions` and `partial_agg_partitions` (strictly 1 fd per worker).
  std::shared_ptr<SpillBackingFile> worker_spill_file;
  PartitionedSpillWriter sink_partitions;
  PartitionedSpillWriter partial_agg_partitions;
  // Fixed 16-slot coordinator merge accumulators used during zero-copy combine
  // and compacted into `pending_partitions` in `Finalize()` (at most one
  // `PendingPartition` per partition slot `p in [0..15]`).
  std::vector<SpillPartitionHandle> pending_raw_handles;
  std::vector<SpillPartitionHandle> pending_partial_handles;
  // Zero-copy combined partial-aggregate handle for ungrouped global
  // aggregates (`!has_set_id_col && num_group_cols == 0`).
  SpillPartitionHandle ungrouped_partial_handle;
  std::vector<PendingPartition> pending_partitions;

  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool resident_flushed_to_partial = false;
  bool finalized = false;
  bool closed = false;
};

// Blocking hash-aggregation sink grouping rows via compact `TupleDataCollection`
// + `LinearProbingHashTable` with Partition-Freeze spilling when `work_mem` is
// exceeded.
class HashAggSink final
    : public ParallelSinkBase<HashAggSink, SinkKind::HASH_AGG> {
 public:
  HashAggSink(std::shared_ptr<HashAggState> state,
              std::vector<std::unique_ptr<PhysicalExpr>> group_by,
              std::vector<PhysicalAggSpec> aggregates,
              const ExecContext* exec_ctx = nullptr,
              std::vector<std::vector<size_t>> grouping_sets = {},
              const std::vector<std::vector<size_t>>& grouping_func_args = {},
              uint64_t estimated_groups = 0);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] bool HasDistinctAgg() const noexcept;
  [[nodiscard]] bool HasOrderedAgg() const noexcept;
  [[nodiscard]] bool HasDistinctOrOrderedAgg() const noexcept {
    return HasDistinctAgg() || HasOrderedAgg();
  }
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return !HasDistinctOrOrderedAgg();
  }
  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<HashAggSink*> worker_sinks) override;
  [[nodiscard]] Result<bool> CombineAndFinalizeTypedParallel(
      std::span<HashAggSink*> worker_sinks,
      uint32_t effective_workers) override;

 private:
  std::shared_ptr<HashAggState> state_;
  std::vector<std::unique_ptr<PhysicalExpr>> group_by_;
  std::vector<PhysicalAggSpec> aggregates_;
  std::vector<std::vector<size_t>> grouping_sets_orig_;
  std::vector<std::vector<size_t>> grouping_func_args_orig_;
  const ExecContext* exec_ctx_ = nullptr;
  uint64_t estimated_groups_ = 0;
  Status layout_status_ = Status::Ok();

  // Persistent worker-local stateful executors and reusable output vectors
  // declared AFTER `group_by_` and `aggregates_` so their state trees destruct
  // strictly before the referenced `PhysicalExpr` trees.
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
    std::vector<Vector> distinct_vecs;
  };

  ExpressionExecutor gb_exec_;
  ExpressionExecutor unfiltered_arg_exec_;
  bool gb_exec_valid_ = true;
  std::vector<Vector> gb_vecs_;
  std::vector<AggExprSlots> agg_slots_;
  SelectionVector filter_sel_;

  // Reusable batch scratch buffers (zero heap allocation after warmup; never
  // retain shared upstream `VectorBuffer` references across `Consume()` calls).
  std::vector<uint64_t> batch_hashes_;
  std::vector<uint32_t> batch_active_rows_;
  std::vector<size_t> batch_group_ids_;
  std::vector<uint8_t*> batch_active_states_;
  std::vector<uint32_t> batch_filtered_rows_;
  std::vector<uint8_t*> batch_filtered_states_;
  std::vector<UnifiedVectorFormat> key_fmts_;
  std::string jsonb_scratch_;
  std::string spill_buf_;
  std::string key_buf_;
  std::string agg_buf_;
  std::string rec_buf_;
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

  // Native parallel source contract:
  //   - In-memory: lock-free concurrent `GatherRangeToChunk` across workers.
  //   - Spilled: concurrent `PendingPartition` draining with worker-scaled
  //     `work_mem_bytes = max(kMinWorkMemBytes, parent / effective_workers)`.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr && state_->finalized && !state_->closed;
  }
  [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
      const noexcept override {
    return (state_ != nullptr) ? state_->ActualOutputRows() : std::nullopt;
  }
  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

 private:
  [[nodiscard]] Status LoadNextPartition();

  std::shared_ptr<HashAggState> state_;
  std::vector<LogicalType> output_types_;
  size_t part_result_idx_ = 0;
  uint64_t cursor_ = 0;
};

}  // namespace rocksql
