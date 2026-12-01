#pragma once

// =============================================================================
// execution/analytics_operators.hpp — Blocking & Join Physical Operators
// =============================================================================
//
// Declares analytical pipeline breakers and join operators:
//   - Sort:             `SortState`, `SortSink`, `SortSource`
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
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/scan_operators.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Shared materialization and sort-permutation buffer owned jointly by
// `SortSink` (child pipeline tail) and `SortSource` (parent pipeline head).
struct SortState {
  std::vector<bool> is_desc;
  std::vector<bool> nulls_first;
  std::vector<std::vector<Value>> payload_rows;
  std::vector<std::vector<Value>> sort_keys;
  bool finalized = false;
};

// Blocking sort sink evaluating `order_by` key expressions, buffering incoming
// rows, and computing a stable PG-ordered permutation in `Finalize()`.
class SortSink final : public PhysicalSink {
 public:
  SortSink(std::shared_ptr<SortState> state,
           std::vector<BoundOrderByItem> order_by,
           std::vector<LogicalType> schema_types,
           const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<SortState> state_;
  std::vector<BoundOrderByItem> order_by_;
  std::vector<LogicalType> schema_types_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming source emitting sorted tuples from `SortState` in batches of at
// most `kStandardVectorSize` (`1024`) rows.
class SortSource final : public PhysicalSource {
 public:
  SortSource(std::shared_ptr<SortState> state,
             std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::shared_ptr<SortState> state_;
  std::vector<LogicalType> output_types_;
  size_t cursor_ = 0;
};

// Shared deduplication state owned jointly by `DistinctSink` and
// `DistinctSource`, retaining first-seen row order under PostgreSQL
// distinctness (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`).
struct DistinctState {
  std::unordered_set<std::string> seen_keys;
  std::vector<std::vector<Value>> rows;
  bool finalized = false;
};

// Blocking duplicate-elimination sink hashing full canonicalized row keys.
class DistinctSink final : public PhysicalSink {
 public:
  DistinctSink(std::shared_ptr<DistinctState> state,
               std::vector<LogicalType> schema_types);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<DistinctState> state_;
  std::vector<LogicalType> schema_types_;
};

// Streaming source emitting deduplicated rows from `DistinctState` in batches
// of at most `kStandardVectorSize` (`1024`) rows.
class DistinctSource final : public PhysicalSource {
 public:
  DistinctSource(std::shared_ptr<DistinctState> state,
                 std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::shared_ptr<DistinctState> state_;
  std::vector<LogicalType> output_types_;
  size_t cursor_ = 0;
};

// Per-group state tracking the group's output key columns and a single
// over-aligned byte buffer packing all initialized aggregate states for the
// group (`state_buf + agg_specs[j].state_offset`).
//
// Ownership: `HashAggState` owns the lifetime of every `state_buf` and invokes
// each aggregate's optional `destroy` callback via `DestroyAllGroups()` on
// finalization or destructor teardown (guaranteeing zero leaks on early error).
struct HashAggGroupState {
  std::vector<Value> group_values;
  uint8_t* state_buf = nullptr;
  size_t state_align = alignof(std::max_align_t);
  size_t initialized_count = 0;

  HashAggGroupState() = default;
  HashAggGroupState(const HashAggGroupState&) = delete;
  HashAggGroupState& operator=(const HashAggGroupState&) = delete;

  HashAggGroupState(HashAggGroupState&& other) noexcept
      : group_values(std::move(other.group_values)),
        state_buf(other.state_buf),
        state_align(other.state_align),
        initialized_count(other.initialized_count) {
    other.state_buf = nullptr;
    other.initialized_count = 0;
  }

  // Move assignment is deliberately deleted: overwriting an already-populated
  // `state_buf` without access to `HashAggState::agg_specs` would skip
  // non-trivial aggregate `destroy` hooks and leak the over-aligned buffer.
  // `std::vector<HashAggGroupState>` growth only requires move construction.
  HashAggGroupState& operator=(HashAggGroupState&&) = delete;
};

// Shared aggregation hash table and finalized output rows passed from
// `HashAggSink` (child pipeline) to `HashAggSource` (parent pipeline).
struct HashAggState {
  std::vector<LogicalType> output_types;
  size_t num_group_cols = 0;
  std::vector<AggregateExecSpec> agg_specs;
  size_t group_state_bytes = 0;
  size_t group_state_align = alignof(std::max_align_t);
  std::unordered_map<std::string, size_t> group_index;
  std::vector<HashAggGroupState> groups;
  std::vector<std::vector<Value>> result_rows;
  bool finalized = false;

  HashAggState() = default;
  ~HashAggState();

  HashAggState(const HashAggState&) = delete;
  HashAggState& operator=(const HashAggState&) = delete;

  // Destroys every initialized aggregate state across all groups and releases
  // every over-aligned group buffer and hash index cleanly.
  void DestroyAllGroups() noexcept;
};

// Blocking hash-aggregation sink grouping rows via canonicalized PG keys and
// finalizing all groups (including 0-input-row global aggregates) in
// `Finalize()`.
class HashAggSink final : public PhysicalSink {
 public:
  HashAggSink(std::shared_ptr<HashAggState> state,
              std::vector<std::unique_ptr<BoundExpr>> group_by,
              std::vector<std::unique_ptr<BoundAggExpr>> aggregates,
              const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<HashAggState> state_;
  std::vector<std::unique_ptr<BoundExpr>> group_by_;
  std::vector<std::unique_ptr<BoundAggExpr>> aggregates_;
  const ExecContext* exec_ctx_ = nullptr;
  Status layout_status_ = Status::Ok();
};

// Streaming source emitting finalized `[group_by..., aggregates...]` tuples from
// `HashAggState` in batches of at most `kStandardVectorSize` (`1024`) rows.
class HashAggSource final : public PhysicalSource {
 public:
  HashAggSource(std::shared_ptr<HashAggState> state,
                std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::shared_ptr<HashAggState> state_;
  std::vector<LogicalType> output_types_;
  size_t cursor_ = 0;
};

// Shared hash-table, build-tuple storage, and optional outer-join probe output
// buffer passed across `HashJoinBuildSink`, `HashJoinProbeOp` /
// `HashJoinProbeSink`, and `HashJoinUnmatchedSource`.
//
// Physical Plan Orientation (`PhysicalHashJoinNode`):
//   - `children[0]` is ALWAYS Build; `children[1]` is ALWAYS Probe.
//   - `join_type` is expressed in `(Build, Probe)` orientation:
//       * `build_outer = (join_type == LEFT || join_type == FULL)`
//       * `probe_outer = (join_type == RIGHT || join_type == FULL)`
//   - `output_build_first == true` emits `build || probe`; `false` emits
//     `probe || build` (matching `PhysicalHashJoinNode::schema`).
struct HashJoinState {
  JoinType join_type = JoinType::INNER;
  bool build_outer = false;
  bool probe_outer = false;
  bool output_build_first = true;
  std::vector<LogicalType> build_types;
  std::vector<LogicalType> probe_types;
  std::vector<LogicalType> output_types;

  std::vector<std::vector<Value>> build_rows;
  std::vector<uint8_t> build_matched;
  std::unordered_map<std::string, std::vector<size_t>> buckets;
  std::vector<DataChunk> probe_output_chunks;

  bool build_finalized = false;
  bool probe_finalized = false;
};

// Build-side pipeline sink materializing `children[0]` rows into `HashJoinState`.
// Rows with any NULL join key never enter `buckets` (since SQL `NULL = NULL`
// never joins), but ARE retained in `build_rows` with `build_matched == 0`
// whenever `build_outer == true` so they emit NULL-padded on the unmatched pass.
class HashJoinBuildSink final : public PhysicalSink {
 public:
  HashJoinBuildSink(std::shared_ptr<HashJoinState> state,
                    std::vector<std::unique_ptr<BoundExpr>> build_keys,
                    const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<HashJoinState> state_;
  std::vector<std::unique_ptr<BoundExpr>> build_keys_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming hash-probe operator supporting `INNER`, `LEFT`, `RIGHT`, `FULL`,
// `SEMI`, and `ANTI` semantics, `output_build_first` column ordering, optional
// `residual_condition` filtering, and unbounded > `kStandardVectorSize` fan-out
// via `OperatorResult::HAVE_MORE_OUTPUT`.
class HashJoinProbeOp final : public PhysicalOperator {
 public:
  HashJoinProbeOp(std::shared_ptr<HashJoinState> state,
                  std::vector<std::unique_ptr<BoundExpr>> probe_keys,
                  std::unique_ptr<BoundExpr> residual_condition,
                  const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  [[nodiscard]] Result<OperatorResult> ExecuteSemiAnti(const DataChunk& input,
                                                        DataChunk* output);
  void ResetInputCursor() noexcept;

  std::shared_ptr<HashJoinState> state_;
  std::vector<std::unique_ptr<BoundExpr>> probe_keys_;
  std::unique_ptr<BoundExpr> residual_condition_;
  const ExecContext* exec_ctx_ = nullptr;

  bool has_active_input_ = false;
  size_t probe_cursor_ = 0;
  size_t bucket_pos_ = 0;
  std::vector<const std::vector<size_t>*> probe_buckets_;
  std::vector<uint8_t> probe_matched_;

  DataChunk cand_chunk_;
  std::vector<size_t> cand_build_indices_;
  std::vector<size_t> cand_probe_rows_;
  std::vector<size_t> direct_unmatched_probes_;
  std::vector<size_t> finished_cand_probes_;
};

// Probe-side pipeline sink used when `state_->build_outer == true` (`LEFT` or
// `FULL` in `(Build, Probe)` orientation). Drives `HashJoinProbeOp` across each
// incoming probe batch and buffers emitted chunks in `HashJoinState` so
// `HashJoinUnmatchedSource` can stream probe matches followed by unmatched build
// rows into a single downstream operator chain.
class HashJoinProbeSink final : public PhysicalSink {
 public:
  HashJoinProbeSink(std::shared_ptr<HashJoinState> state,
                    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
                    std::unique_ptr<BoundExpr> residual_condition,
                    const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<HashJoinState> state_;
  HashJoinProbeOp probe_op_;
};

// Downstream source paired with `HashJoinProbeSink` when `build_outer == true`.
// Drains buffered probe-phase batches first, then streams every build row with
// `build_matched[idx] == 0` padded with NULLs for probe columns.
class HashJoinUnmatchedSource final : public PhysicalSource {
 public:
  HashJoinUnmatchedSource(std::shared_ptr<HashJoinState> state,
                          std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::shared_ptr<HashJoinState> state_;
  std::vector<LogicalType> output_types_;
  size_t probe_chunk_cursor_ = 0;
  size_t build_cursor_ = 0;
};

// Shared right-side materialization and match tracking state for
// `PhysicalNestedLoopJoin` (`CROSS`, `INNER`, `LEFT`, `RIGHT`, `FULL`).
// `children[0]` is `left_probe`, `children[1]` is `right_build`, and output
// `schema` is ALWAYS `left || right`.
struct NestedLoopJoinState {
  JoinType join_type = JoinType::INNER;
  bool left_outer = false;
  bool right_outer = false;
  std::vector<LogicalType> left_types;
  std::vector<LogicalType> right_types;
  std::vector<LogicalType> output_types;

  std::vector<std::vector<Value>> right_rows;
  std::vector<uint8_t> right_matched;
  std::vector<DataChunk> probe_output_chunks;

  bool build_finalized = false;
  bool probe_finalized = false;
};

// Right-side build sink materializing `children[1]` rows for nested-loop join.
class NestedLoopBuildSink final : public PhysicalSink {
 public:
  explicit NestedLoopBuildSink(std::shared_ptr<NestedLoopJoinState> state);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
};

// Streaming nested-loop probe operator evaluating `CROSS`, `SEMI`, `ANTI`,
// or arbitrary non-equi `condition` predicates over `(left_input, right_rows)`
// pairs with `HAVE_MORE_OUTPUT` pagination across batches exceeding
// `kStandardVectorSize`.
class NestedLoopProbeOp final : public PhysicalOperator {
 public:
  NestedLoopProbeOp(std::shared_ptr<NestedLoopJoinState> state,
                    std::unique_ptr<BoundExpr> condition,
                    const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  [[nodiscard]] Result<OperatorResult> ExecuteSemiAnti(const DataChunk& input,
                                                        DataChunk* output);
  void ResetInputCursor() noexcept;

  std::shared_ptr<NestedLoopJoinState> state_;
  std::unique_ptr<BoundExpr> condition_;
  const ExecContext* exec_ctx_ = nullptr;

  bool has_active_input_ = false;
  size_t left_cursor_ = 0;
  size_t right_cursor_ = 0;
  std::vector<uint8_t> left_matched_;

  DataChunk cand_chunk_;
  std::vector<size_t> cand_left_rows_;
  std::vector<size_t> cand_right_indices_;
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

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  std::vector<LogicalType> output_types_;
  size_t probe_chunk_cursor_ = 0;
  size_t right_cursor_ = 0;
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

}  // namespace rocksql
