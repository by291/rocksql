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

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/hash_table.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "execution/tuple_data_collection.hpp"
#include "txn/spill_store.hpp"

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
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized || spilled || !pending_partitions.empty()) {
      return std::nullopt;
    }
    return (tuples != nullptr) ? tuples->RowCount() : uint64_t{0};
  }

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
  uint64_t reported_spilled_uncompressed_bytes = 0;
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
  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized || spilled || resident_flushed_to_partial ||
        !pending_partitions.empty()) {
      return std::nullopt;
    }
    return (active_results != nullptr) ? active_results->RowCount()
                                       : uint64_t{0};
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

  // Persistent worker-local stateful executors and reusable output vectors
  // declared AFTER `group_by_` and `aggregates_` so their state trees destruct
  // strictly before the referenced `BoundExpr` ASTs.
  struct AggExprSlots {
    ExpressionExecutor filter_exec;
    ExpressionExecutor arg_exec;
    bool arg_exec_valid = true;
    std::optional<Vector> filter_vec;
    std::vector<Vector> arg_vecs;
    std::vector<Vector> eval_vecs;
    std::vector<Vector> distinct_vecs;
  };

  ExpressionExecutor gb_exec_;
  bool gb_exec_valid_ = true;
  std::vector<Vector> gb_vecs_;
  std::vector<AggExprSlots> agg_slots_;
  SelectionVector filter_sel_;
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

}  // namespace rocksql
