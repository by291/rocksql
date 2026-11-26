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
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"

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
//   - NEED_MORE_INPUT: Processed `input` into `output` (possibly 0 rows after a
//     selective filter); pipeline continues pulling from upstream.
//   - FINISHED: Operator triggered early pipeline termination (e.g., LIMIT 0).
enum class OperatorResult {
  NEED_MORE_INPUT,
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

// Evaluates inline `BoundExpr` tuples (`INSERT VALUES` or table-less 1-row
// `SELECT`) in batches of up to `kStandardVectorSize` rows.
class PhysicalValues final : public PhysicalSource {
 public:
  PhysicalValues(std::vector<LogicalType> output_types,
                 std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

 private:
  std::vector<LogicalType> output_types_;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows_;
  DataChunk one_row_dummy_;
  size_t row_cursor_ = 0;
};

// Vectorized row filter using `ExpressionExecutor::Select` and zero-copy lazy
// `Vector::ReferenceAndSlice` over a `SelectionVector`.
class PhysicalFilter final : public PhysicalOperator {
 public:
  PhysicalFilter(std::unique_ptr<BoundExpr> predicate,
                 std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  std::unique_ptr<BoundExpr> predicate_;
  std::vector<LogicalType> output_types_;
};

// Vectorized expression projection evaluating each output `BoundExpr` over the
// incoming `DataChunk` (including `DICTIONARY`-sliced and 0-column chunks).
class PhysicalProjection final : public PhysicalOperator {
 public:
  PhysicalProjection(std::vector<std::unique_ptr<BoundExpr>> expressions,
                     std::vector<LogicalType> output_types);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

 private:
  std::vector<std::unique_ptr<BoundExpr>> expressions_;
  std::vector<LogicalType> output_types_;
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

}  // namespace rocksql
