#pragma once

// =============================================================================
// execution/operator_base.hpp — Push-Based Vectorized Pipeline Interfaces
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

#include <utility>
#include <vector>

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/validity_mask.hpp"

namespace rocksql {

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

  // Emits post-EOF buffered output (e.g., spilled Grace Hash Join partitions)
  // after the upstream stage has finished producing input rows. Default
  // implementation is a no-op returning `OperatorResult::FINISHED` with 0 rows.
  [[nodiscard]] virtual Result<OperatorResult> Drain(DataChunk* output) {
    if (output != nullptr) {
      output->Reset();
      output->SetCardinality(0);
    }
    return OperatorResult::FINISHED;
  }

  // Releases any open MVCC/RocksDB iterators held by streaming probe operators
  // (such as `IndexNestedLoopProbeOp`) when a pipeline finishes or stops early
  // (e.g., `LIMIT` or runtime error) before `Transaction::CommitStatement()`.
  virtual void Close() noexcept {}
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

  // Parallel worker support: spawns an independent worker-local row sink and
  // appends worker buffers in deterministic `worker_id` order.
  [[nodiscard]] std::unique_ptr<QueryResultSink> CreateWorkerSink() const;
  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks);

 private:
  std::vector<std::vector<Value>> rows_;
};

}  // namespace rocksql
