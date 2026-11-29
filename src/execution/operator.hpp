#pragma once

// =============================================================================
// execution/operator.hpp — Push-Based Vectorized Physical Operator Interfaces
// =============================================================================
//
// Defines the DuckDB/Umbra-inspired push-based vectorized execution model used
// by `Pipeline`:
//
//   - `PhysicalSource`: Pulls/produces `DataChunk` batches (up to
//     `kStandardVectorSize = 1024` rows) from storage (`PhysicalSeqScan`) or
//     inline expressions (`PhysicalValues`).
//   - `PhysicalOperator`: Streaming N-to-M transformation (`PhysicalFilter`,
//     `PhysicalProjection`) consuming one `DataChunk` and populating an output
//     `DataChunk` — using zero-copy `SelectionVector` slicing whenever rows are
//     filtered rather than copying column buffers.
//   - `PhysicalSink`: Terminal pipeline consumer / breaker (`PhysicalInsert`,
//     `QueryResultSink`) receiving non-empty transformed batches until `FINISHED`
//     and finalizing after all source chunks are exhausted.
//
// Zero-Row Filtered Chunk Invariant (Review Focus #4):
//   A `PhysicalFilter` may reject 100% of rows in an intermediate batch, setting
//   `output->size() == 0` while returning `OperatorResult::NEED_MORE_INPUT`.
//   `Pipeline::Execute()` MUST skip downstream operators and `Consume()` for
//   that empty batch and continue pulling subsequent chunks from `PhysicalSource`
//   until `SourceResult::FINISHED` is reached.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/tuple_utils.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

class Catalog;
class Transaction;
class TxnIterator;

// Status returned by `PhysicalSource::GetData`.
//   - HAVE_MORE_OUTPUT: Produced a batch; caller should process it and poll
//     again (until FINISHED).
//   - FINISHED: Source is exhausted (no further batches will be emitted).
enum class SourceResult {
  HAVE_MORE_OUTPUT,
  FINISHED,
};

// Status returned by `PhysicalOperator::Execute`.
//   - NEED_MORE_INPUT: Finished processing `input` into `output` (possibly 0
//     rows after a selective filter); pipeline forwards any non-empty `output`
//     downstream and continues pulling from upstream.
//   - HAVE_MORE_OUTPUT: Emitted one batch into `output` AND still holds
//     buffered output for the same `input` chunk (e.g., streaming fan-out
//     operators such as `HashJoinProbe`). Pipeline forwards `output`
//     downstream and re-invokes `Execute(same_input, ...)` until it returns
//     `NEED_MORE_INPUT` or `FINISHED`.
//   - FINISHED: Operator triggered early pipeline termination (e.g., LIMIT).
//     Pipeline forwards any non-empty `output` downstream and stops pulling.
enum class OperatorResult {
  NEED_MORE_INPUT,
  HAVE_MORE_OUTPUT,
  FINISHED,
};

// Status returned by `PhysicalSink::Consume`.
//   - NEED_MORE_INPUT: Batch consumed; sink accepts additional batches.
//   - FINISHED: Sink needs no further input and pipeline may stop early.
enum class SinkResult {
  NEED_MORE_INPUT,
  FINISHED,
};

// =============================================================================
// Abstract Pipeline Roles
// =============================================================================

// Leaf batch producer at the head of a push pipeline.
class PhysicalSource {
 public:
  virtual ~PhysicalSource() = default;

  [[nodiscard]] virtual const std::vector<LogicalType>& OutputTypes()
      const noexcept = 0;

  // Populates `chunk` with up to `kStandardVectorSize` rows. Implementations
  // reset `chunk` before filling it so callers can reuse a single `DataChunk`
  // across iterations.
  [[nodiscard]] virtual Result<SourceResult> GetData(DataChunk* chunk) = 0;

  // Releases any open MVCC/RocksDB scan iterators when a pipeline finishes or
  // stops early (e.g., LIMIT), ensuring no `TxnIterator` stays alive across
  // `Transaction::CommitStatement()`.
  virtual void Close() noexcept {}
};

// Streaming row-batch transformer positioned between a source and a sink.
class PhysicalOperator {
 public:
  virtual ~PhysicalOperator() = default;

  [[nodiscard]] virtual const std::vector<LogicalType>& OutputTypes()
      const noexcept = 0;

  // Transforms `input` into `output`. Callers must handle `output->size() == 0`
  // with `OperatorResult::NEED_MORE_INPUT` by skipping downstream stages for
  // the current batch rather than ending the pipeline.
  [[nodiscard]] virtual Result<OperatorResult> Execute(const DataChunk& input,
                                                       DataChunk* output) = 0;
};

// Terminal consumer at the tail of a push pipeline.
class PhysicalSink {
 public:
  virtual ~PhysicalSink() = default;

  // Consumes a non-empty batch emitted by the upstream source/operator chain.
  [[nodiscard]] virtual Result<SinkResult> Consume(const DataChunk& chunk) = 0;

  // Flushes/finalizes sink state after the pipeline finishes draining.
  [[nodiscard]] virtual Status Finalize() = 0;
};

// =============================================================================
// Milestone 1 Concrete Physical Operators
// =============================================================================

// Sequential MVCC table scan decoding only the column indices retained after
// Planner column pruning directly from `TxnIterator` into columnar `Vector`s.
class PhysicalSeqScan final : public PhysicalSource {
 public:
  PhysicalSeqScan(std::shared_ptr<const TableCatalogEntry> table,
                  std::vector<uint32_t> projected_col_indices,
                  const Transaction* txn);

  ~PhysicalSeqScan() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  std::shared_ptr<const TableCatalogEntry> table_;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> output_types_;
  const Transaction* txn_ = nullptr;

  // Initialized lazily on the first `GetData()` call so constructor remains
  // infallible and any RocksDB scan error propagates cleanly via `Result`.
  std::unique_ptr<TxnIterator> iter_;
  bool initialized_ = false;
};

// Materializes live `pg_catalog` metadata rows from `Catalog*` on demand in
// `kStandardVectorSize` (1024)-row batches, projecting only requested columns.
class PhysicalVirtualScan final : public PhysicalSource {
 public:
  PhysicalVirtualScan(const VirtualTable* table,
                      std::vector<uint32_t> projected_col_indices,
                      const Catalog* catalog);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  const VirtualTable* virtual_table_ = nullptr;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> output_types_;
  const Catalog* catalog_ = nullptr;
  std::vector<std::vector<Value>> rows_;
  size_t row_cursor_ = 0;
  bool materialized_ = false;
};

// Evaluates inline `BoundExpr` tuples (`INSERT VALUES` or table-less 1-row
// `SELECT`) in batches of up to `kStandardVectorSize` rows.
class PhysicalValues final : public PhysicalSource {
 public:
  PhysicalValues(std::vector<LogicalType> output_types,
                 std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows,
                 const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::vector<LogicalType> output_types_;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows_;
  const ExecContext* exec_ctx_ = nullptr;
  DataChunk one_row_dummy_;
  size_t row_cursor_ = 0;
};

// Vectorized row filter using `ExpressionExecutor::Select` and zero-copy lazy
// `Vector::ReferenceAndSlice` over a `SelectionVector`.
class PhysicalFilter final : public PhysicalOperator {
 public:
  PhysicalFilter(std::unique_ptr<BoundExpr> predicate,
                 std::vector<LogicalType> output_types,
                 const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  std::unique_ptr<BoundExpr> predicate_;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Vectorized expression projection evaluating each output `BoundExpr` over the
// incoming `DataChunk` (including `DICTIONARY`-sliced and 0-column chunks).
class PhysicalProjection final : public PhysicalOperator {
 public:
  PhysicalProjection(std::vector<std::unique_ptr<BoundExpr>> expressions,
                     std::vector<LogicalType> output_types,
                     const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  std::vector<std::unique_ptr<BoundExpr>> expressions_;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Pipeline sink validating `NOT NULL` (`23502`) and primary key uniqueness
// (`23505` against both `stmt_write_set_` and committed MVCC state), allocating
// hidden `_rowid`s when needed, and buffering `WriteIntent::INSERT` puts into
// the active `Transaction`.
class PhysicalInsert final : public PhysicalSink {
 public:
  PhysicalInsert(std::shared_ptr<const TableCatalogEntry> table,
                 Transaction* txn, Catalog* catalog);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_inserted() const noexcept {
    return rows_inserted_;
  }

 private:
  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  uint64_t rows_inserted_ = 0;
};

// Materializing sink that collects result rows from a `SELECT` pipeline as
// row-major `std::vector<std::vector<Value>>` tuples for `QueryResult`.
class QueryResultSink final : public PhysicalSink {
 public:
  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] std::vector<std::vector<Value>> TakeRows() noexcept {
    return std::move(rows_);
  }

  [[nodiscard]] const std::vector<std::vector<Value>>& rows() const noexcept {
    return rows_;
  }

 private:
  std::vector<std::vector<Value>> rows_;
};

// =============================================================================
// Milestone 2 Concrete Physical Operators
// =============================================================================

// Index-backed point lookup (`txn->Get`) or range scan (`txn->ScanRange`) over
// either the table's clustered Primary Key or a secondary/unique index.
// When `spec.is_covering` is true on a secondary/unique index scan, projected
// columns are decoded straight from `(index_key, index_val)` without reading
// the base table row.
class PhysicalIndexScan final : public PhysicalSource {
 public:
  PhysicalIndexScan(std::shared_ptr<const TableCatalogEntry> table,
                    IndexScanSpec spec,
                    std::vector<uint32_t> projected_col_indices,
                    const Transaction* txn);

  ~PhysicalIndexScan() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  struct CoveringSlot {
    bool from_idx = false;
    size_t pos = 0;
  };

  struct ScanRange {
    std::string start_key;
    std::string end_key;
  };

  [[nodiscard]] Result<SourceResult> GetDataPointLookup(DataChunk* chunk);
  [[nodiscard]] Result<SourceResult> GetDataRangeScan(DataChunk* chunk);
  [[nodiscard]] Status InitRangeScans();
  [[nodiscard]] Status AdvanceToNextValidRange();

  std::shared_ptr<const TableCatalogEntry> table_;
  IndexScanSpec spec_;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> output_types_;
  std::vector<LogicalType> pk_types_;
  std::vector<LogicalType> idx_types_;
  std::vector<bool> idx_is_desc_;
  std::vector<CoveringSlot> covering_slots_;
  const Transaction* txn_ = nullptr;

  std::vector<ScanRange> scan_ranges_;
  size_t range_cursor_ = 0;
  std::unique_ptr<TxnIterator> iter_;
  bool initialized_ = false;
  bool point_finished_ = false;
  bool covering_slots_valid_ = true;
};

// Halloween-safe two-phase MVCC update sink with pessimistic row locking,
// single-table `READ COMMITTED` EvalPlanQual (EPQ), and two-path execution:
//   - Streaming Fast Path (`!modifies_pk_ && !modifies_unique_index_`):
//     1. `Consume()` acquires `EXCLUSIVE` locks on each candidate `old_pk_key`,
//        runs post-lock MVCC / EPQ verification, evaluates `SET` expressions,
//        enforces `NOT NULL` (`23502`), and streams mutations directly into
//        `txn_->BufferPut` / `txn_->BufferDelete` (`O(1)` operator memory,
//        skipping untouched secondary indexes).
//     2. `Finalize()` is an immediate no-op returning `Status::Ok()`.
//   - Spillable Slow Path (`modifies_pk_ || modifies_unique_index_`):
//     1. `Consume()` locks candidate rows, runs EPQ and `SET` evaluation, and
//        immediately encodes compact `RowMutationPlan`s into `UpdatePlanBuffer`
//        (enforcing `txn_max_write_bytes` fail-fast `53400` and spilling plans,
//        vacated keys, and target keys to `<data_dir>/tmp/upd_<txn_id>_*.spill`
//        once resident memory reaches `txn_buffer_spill_bytes`).
//     2. `Finalize()` validates intra-statement uniqueness via linear K-Way
//        merge before locking destination PKs, checks external uniqueness for
//        non-vacated targets, emits vacated tombstones (C1) then updated puts
//        (C2), and unlinks all temporary spill files.
class PhysicalUpdate final : public PhysicalSink {
 public:
  PhysicalUpdate(std::shared_ptr<const TableCatalogEntry> table,
                 std::vector<BoundUpdateAssignment> assignments,
                 Transaction* txn,
                 std::unique_ptr<BoundExpr> where_predicate = nullptr,
                 const ExecContext* exec_ctx = nullptr);
  ~PhysicalUpdate() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_updated() const noexcept {
    return rows_updated_;
  }

 private:
  struct UpdatePlanBuffer;

  [[nodiscard]] Status ApplyStreamingUpdateRow(
      std::span<const Value> old_row, std::span<const Value> new_row,
      std::vector<Value>* pk_vals);
  [[nodiscard]] Status EmitOrBufferRow(std::span<const Value> old_row,
                                       std::span<const Value> new_row,
                                       std::vector<Value>* old_pk_vals,
                                       std::vector<Value>* new_pk_vals);
  [[nodiscard]] Status FinalizeSlowPath();

  std::shared_ptr<const TableCatalogEntry> table_;
  std::vector<BoundUpdateAssignment> assignments_;
  Transaction* txn_ = nullptr;
  std::unique_ptr<BoundExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  bool modifies_pk_ = false;
  bool modifies_unique_index_ = false;
  std::vector<size_t> affected_index_indices_;
  std::unique_ptr<UpdatePlanBuffer> slow_path_buffer_;
  uint64_t rows_updated_ = 0;
};

// MVCC delete sink acquiring `EXCLUSIVE` row locks, checking post-lock
// concurrency (`40001` under `REPEATABLE READ`; `READ COMMITTED` EPQ re-check
// + fresh index key computation), and buffering `BufferDelete` tombstones for
// the base table PK and every secondary/unique index key.
class PhysicalDelete final : public PhysicalSink {
 public:
  PhysicalDelete(std::shared_ptr<const TableCatalogEntry> table,
                 Transaction* txn,
                 std::unique_ptr<BoundExpr> where_predicate = nullptr,
                 const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_deleted() const noexcept {
    return rows_deleted_;
  }

 private:
  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  std::unique_ptr<BoundExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  uint64_t rows_deleted_ = 0;
};

// Stateful streaming row-locking operator (`SELECT ... FOR UPDATE / FOR SHARE`)
// supporting `BLOCK`, `NOWAIT` (`55P03`), `SKIP LOCKED`, post-lock
// `REPEATABLE READ` (`40001`) & single-base-table `READ COMMITTED` EPQ refresh,
// and 1-row-per-push `HAVE_MORE_OUTPUT` streaming when `LIMIT`/`OFFSET` sits
// above it.
class PhysicalLockRows final : public PhysicalOperator {
 public:
  PhysicalLockRows(std::vector<RowLockPlanTarget> targets,
                   bool single_base_table_epq,
                   std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map,
                   std::unique_ptr<BoundExpr> epq_filter_predicate,
                   bool single_row_streaming,
                   std::vector<LogicalType> output_types,
                   Transaction* txn,
                   const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  std::vector<RowLockPlanTarget> targets_;
  bool single_base_table_epq_ = false;
  std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map_;
  std::unique_ptr<BoundExpr> epq_filter_predicate_;
  bool single_row_streaming_ = false;
  std::vector<LogicalType> output_types_;
  std::vector<LogicalType> epq_full_schema_types_;
  std::vector<uint32_t> epq_all_col_indices_;
  Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  size_t input_cursor_ = 0;
};

// =============================================================================
// Milestone 3 Concrete Physical Operators
// =============================================================================

// Streaming `LIMIT` / `OFFSET` slicing operator using zero-copy
// `SelectionVector` views (`Reference` / `ReferenceAndSlice`) and returning
// `OperatorResult::FINISHED` as soon as `remaining_limit_ == 0`.
class PhysicalLimit final : public PhysicalOperator {
 public:
  PhysicalLimit(std::optional<int64_t> limit, std::optional<int64_t> offset,
                std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  int64_t remaining_offset_ = 0;
  std::optional<int64_t> remaining_limit_;
  std::vector<LogicalType> output_types_;
};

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

// Descriptor for a single aggregate function inside `PhysicalHashAgg`.
struct HashAggSpec {
  AggFuncKind func = AggFuncKind::COUNT_STAR;
  LogicalType arg_type{TypeId::INVALID};
  LogicalType return_type{TypeId::INVALID};
};

// Per-aggregate accumulator supporting `COUNT(*)`, `COUNT(x)`, `SUM(x)`,
// `AVG(x)`, `MIN(x)`, `MAX(x)`, and `STRING_AGG(x, delim)` across all RockSQL
// scalar types.
struct HashAggAccumulator {
  int64_t count = 0;
  bool has_value = false;
  int64_t int_sum = 0;
  Int128 int128_sum = 0;
  double float_sum = 0.0;
  bool num_neg = false;
  UInt128 num_mag_hi = 0;
  UInt128 num_mag_lo = 0;
  std::optional<Value> min_max_val;
  std::string str_acc;
};

// Per-group state tracking the group's output key columns and aggregate states.
struct HashAggGroupState {
  std::vector<Value> group_values;
  std::vector<HashAggAccumulator> aggs;
};

// Shared aggregation hash table and finalized output rows passed from
// `HashAggSink` (child pipeline) to `HashAggSource` (parent pipeline).
struct HashAggState {
  std::vector<LogicalType> output_types;
  size_t num_group_cols = 0;
  std::vector<HashAggSpec> agg_specs;
  std::unordered_map<std::string, size_t> group_index;
  std::vector<HashAggGroupState> groups;
  std::vector<std::vector<Value>> result_rows;
  bool finalized = false;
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

// =============================================================================
// Milestone 4 Concrete Physical Operators
// =============================================================================

// Streaming table-valued function source (currently `generate_series(start,
// stop[, step])`) evaluating bound argument expressions once against
// `ExecContext` and emitting up to `kStandardVectorSize` rows per batch.
class PhysicalTableFuncSource final : public PhysicalSource {
 public:
  PhysicalTableFuncSource(std::string func_name,
                          std::vector<std::unique_ptr<BoundExpr>> args,
                          std::vector<LogicalType> output_types,
                          const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::string func_name_;
  std::vector<std::unique_ptr<BoundExpr>> args_;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;
  DataChunk one_row_dummy_;
  bool initialized_ = false;
  bool empty_ = false;
  int64_t current_ = 0;
  int64_t stop_ = 0;
  int64_t step_ = 1;
};

// Shared materialization buffer owned jointly by upstream `UnionSink`s and
// the downstream `UnionSource` for `PhysicalUnionNode`.
struct UnionState {
  std::vector<LogicalType> output_types;
  std::vector<std::vector<Value>> rows;
  bool finalized = false;
};

// Pipeline sink appending one `UNION` branch's tuples into `UnionState`. The
// final branch passes `mark_finalized == true` so `Finalize()` opens `rows`
// to `UnionSource` after all upstream union inputs have completed.
class UnionSink final : public PhysicalSink {
 public:
  UnionSink(std::shared_ptr<UnionState> state, bool mark_finalized);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<UnionState> state_;
  bool mark_finalized_ = false;
};

// Streaming source emitting concatenated rows from `UnionState`.
class UnionSource final : public PhysicalSource {
 public:
  UnionSource(std::shared_ptr<UnionState> state,
              std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::shared_ptr<UnionState> state_;
  std::vector<LogicalType> output_types_;
  size_t cursor_ = 0;
};

}  // namespace rocksql
