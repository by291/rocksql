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
// Zero-Row Filtered Chunk Invariant:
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
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/validity_mask.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

struct ExecContext;
struct PhysicalPlanNode;

// Request parameters passed by `Pipeline::ExecuteParallel` to
// `PhysicalSource::CreateGlobalSourceState()`.
struct ParallelSourceRequest {
  uint32_t max_workers = 1;

  // Non-zero strictly when `operators_[0]` requires worker slices snapped to
  // contiguous leading key boundaries (e.g. `PhysicalWindowOperator` with
  // `partition_by.size() == required_partition_keys`).
  size_t required_partition_keys = 0;

  // True when invoked by `Pipeline::PullNextChunk()`'s Yield-on-Full
  // `ParallelGatherState`. Instructs dynamic range queues to disable blocking
  // `cv.wait` stealing so suspended streaming portals hold 0 pool threads.
  bool for_streaming_gather = false;
};

// Shared read-mostly / morsel-coordinating state created once on the
// coordinator thread before dispatching parallel worker sources.
class GlobalSourceState {
 public:
  virtual ~GlobalSourceState() = default;

  // Idempotently releases any shared iterators, spill readers, or coordinator
  // resources strictly before `CombineWorkerSinks()` / `Finalize()` or error.
  virtual void Close() noexcept {}

  // True iff coordinator-side pruning (e.g. AlwaysFalse Runtime Filter or
  // empty materialized collection) proved this source emits 0 rows, allowing
  // `Pipeline` to bypass worker dispatch completely.
  [[nodiscard]] virtual bool IsShortCircuited() const noexcept { return false; }

  // Returns the effective worker count (`1 .. requested`) after applying
  // range/partition counts, point-key thresholds, and partition snapping.
  // Returning `<= 1` instructs `Pipeline` to close this global state and fall
  // back directly to the zero-allocation sequential path (Guardrails G1/G2).
  [[nodiscard]] virtual uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept {
    return requested;
  }
};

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

  // Hints that this source feeds a small bounded probe (e.g., unfiltered
  // `LIMIT N`) and should keep RocksDB `fill_cache = true` rather than
  // bypassing the shared Block Cache.
  virtual void PreferCachedReads() noexcept {}

  // --- Adaptive Batch Sizing --------------------------------

  // Returns this source's preferred sequential `DataChunk` capacity (`1..1024`).
  // OLTP point lookups, small `VALUES`, and unfiltered small-`LIMIT` scans
  // return `<= 16` so single-row queries avoid allocating 1024-slot vectors.
  [[nodiscard]] virtual size_t PreferredBatchCapacity() const noexcept {
    return kStandardVectorSize;
  }

  // --- Native Parallel Source Lifecycle -------------------------

  [[nodiscard]] virtual bool SupportsParallel() const noexcept { return false; }

  // Returns exact finalized in-memory row count when cheaply known before
  // `GetData()` (`CteScanSource`, in-memory `HashAggSource`, `DistinctSource`,
  // `SortSource`, `UnionSource`), or `std::nullopt` for streaming/spilled
  // sources. Enables generic AQE-4 / Guardrails G1 & G2 DOP gating in
  // `Pipeline::Execute()` without allocating `GlobalSourceState` on small
  // stages.
  [[nodiscard]] virtual std::optional<uint64_t> ActualMaterializedRows()
      const noexcept {
    return std::nullopt;
  }

  // True iff this source can slice its output into disjoint worker ranges
  // snapped strictly on boundaries of its first `partition_key_count` key
  // columns (implemented by `SortSource` directly feeding `Window`).
  [[nodiscard]] virtual bool SupportsPartitionAlignedParallel(
      size_t /*partition_key_count*/) const noexcept {
    return false;
  }

  // True iff parallel execution of this source must preserve deterministic
  // worker-ID (`0 .. W-1`) output order across downstream stages (e.g.
  // `SortSource` emitting sorted tuples).
  [[nodiscard]] virtual bool RequiresParallelOrderPreservation()
      const noexcept {
    return false;
  }

  // Optional primary plan node overriding `source_plan_node` when a fused
  // filter sets `source_plan_node = nullptr` (`PhysicalSeqScan`), paired with
  // `ParallelExtraExprPlanNode()` for expression auditing and `workers=`
  // telemetry.
  [[nodiscard]] virtual const PhysicalPlanNode* ParallelPrimaryPlanNode()
      const noexcept {
    return nullptr;
  }

  // Optional secondary plan node whose bound expressions must also be audited
  // for `VOLATILE` / `SUBQUERY` safety before parallelizing (e.g. fused pure
  // `PhysicalFilter` owned by `PhysicalSeqScan`).
  [[nodiscard]] virtual const PhysicalPlanNode* ParallelExtraExprPlanNode()
      const noexcept {
    return nullptr;
  }

  [[nodiscard]] virtual Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& /*req*/) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalSource::CreateGlobalSourceState called on "
                         "non-parallel source");
  }

  [[nodiscard]] virtual std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> /*global_state*/
      ,  // NOLINT(performance-unnecessary-value-param)
      uint32_t /*worker_id*/) const {
    return nullptr;
  }

  // Optional hint invoked by `PipelineBuilder` when a `WINDOW` operator sits
  // directly over a sorted source whose leading sort keys are a permutation of
  // `PARTITION BY`, enabling partition-aligned parallel chunk slicing without
  // RTTI (`dynamic_cast`).
  virtual void SetWindowPartitionKeyCount(size_t /*key_count*/) noexcept {}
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

  // Returns true iff every `Execute(input, output)` call emits at most
  // `input.size()` rows and never emits multi-row post-EOF drains that could
  // exceed a small adaptive `DataChunk` capacity. Used by
  // `Pipeline::ComputeSequentialBatchCapacity()` without RTTI/`dynamic_cast`.
  [[nodiscard]] virtual bool IsNonExpanding() const noexcept { return false; }

  // --- Native Parallel Operator Lifecycle -----------------------

  [[nodiscard]] virtual bool SupportsParallel() const noexcept { return false; }

  // Non-zero iff this operator requires the pipeline's source (`op_idx == 0`)
  // to snap worker slices to complete leading key partitions (`Window`).
  [[nodiscard]] virtual size_t RequiredSourcePartitionKeyCount()
      const noexcept {
    return 0;
  }

  // True iff every parallel worker must call `Drain()` on its OWN cloned
  // operator instance after its worker source finishes (e.g.
  // `PhysicalWindowOperator` flushing its final open partition).
  [[nodiscard]] virtual bool NeedsWorkerLocalDrain() const noexcept {
    return false;
  }

  // True iff a coordinator-driven post-parallel drain phase is required after
  // all probe workers finish `Execute()` (e.g. in-memory `LEFT`/`FULL`
  // `HashJoinProbeOp` unmatched build emission OR spilled Grace-Hash pairs).
  [[nodiscard]] virtual bool NeedsParallelDrain() const noexcept {
    return false;
  }

  // True iff post-parallel `Drain()` can execute concurrently across multiple
  // worker threads via `PrepareParallelDrain(max_workers)` +
  // `CreateParallelDrainWorker(drain_workers)` (spilled Grace-Hash
  // `HashJoinProbeOp`). Note: breaks worker-ID order.
  [[nodiscard]] virtual bool SupportsConcurrentParallelDrain() const noexcept {
    return false;
  }

  [[nodiscard]] virtual std::unique_ptr<PhysicalOperator> CloneForWorker()
      const {
    return nullptr;
  }

  // Coordinator hook invoked once after parallel probe workers finish
  // `Execute()` and strictly before concurrent drain dispatch. Returns the
  // effective drain worker count (`0 .. max_workers`, where `0` skips the
  // concurrent drain pass cleanly).
  [[nodiscard]] virtual Result<uint32_t> PrepareParallelDrain(
      uint32_t /*max_workers*/) {
    return uint32_t{0};
  }

  // Spawns one worker-local draining operator sized for `drain_workers`
  // concurrent drain threads (so per-worker `work_mem` budgets scale cleanly).
  [[nodiscard]] virtual std::unique_ptr<PhysicalOperator>
  CreateParallelDrainWorker(uint32_t /*drain_workers*/) {
    return nullptr;
  }
};

// Concrete sink kind tag enabling O(1), RTTI-free (`dynamic_cast`-free)
// type-checked worker sink merging inside `ParallelSinkBase<Derived, K>`.
enum class SinkKind : uint8_t {
  GENERIC = 0,
  QUERY_RESULT,
  HASH_AGG,
  DISTINCT,
  TOP_N,
  UNION,
  SORT,
  HASH_JOIN_BUILD,
  CTE_MATERIALIZE,
};

// Terminal consumer at the tail of a push pipeline.
class PhysicalSink {
 public:
  virtual ~PhysicalSink() = default;

  // Runtime type tag used by `ParallelSinkBase` to validate worker sinks
  // without C++ RTTI (`dynamic_cast`).
  [[nodiscard]] virtual SinkKind Kind() const noexcept {
    return SinkKind::GENERIC;
  }

  // Consumes a non-empty batch emitted by the upstream source/operator chain.
  [[nodiscard]] virtual Result<SinkResult> Consume(const DataChunk& chunk) = 0;

  // Flushes/finalizes sink state after the pipeline finishes draining.
  [[nodiscard]] virtual Status Finalize() = 0;

  // Returns the number of rows inserted/updated/deleted for DML sinks (0 for
  // query/build/materializing sinks). Allows `PipelineExecutor::rows_affected()`
  // to work uniformly across single-table and partitioned DML sinks.
  [[nodiscard]] virtual uint64_t RowsAffected() const noexcept { return 0; }

  // --- Native Parallel Sink Lifecycle ---------------------------

  [[nodiscard]] virtual bool SupportsParallel() const noexcept { return false; }

  // True iff `CombineWorkerSinks()` preserves deterministic worker-ID order
  // (`0 .. W-1`) OR the sink is order-independent.
  [[nodiscard]] virtual bool SupportsOrderedParallelCombine() const noexcept {
    return true;
  }

  [[nodiscard]] virtual std::unique_ptr<PhysicalSink> CreateWorkerSink() const {
    return nullptr;
  }

  [[nodiscard]] virtual Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* /*worker_sinks*/) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSink::CombineWorkerSinks called on non-parallel sink");
  }

  // Optional parallel combine + finalize contract.
  // Invoked by `Pipeline::ExecuteParallel()` after all parallel worker stages
  // (and any post-parallel drains) complete:
  //   - Returning `true` signals that this sink completed BOTH combining
  //     `worker_sinks` AND `Finalize()` internally (e.g. multi-threaded
  //     Radix-partitioned finalize); caller skips `CombineWorkerSinks()` and
  //     `Finalize()`.
  //   - Returning `false` (default) falls back cleanly to standard
  //     `CombineWorkerSinks()` followed by `Finalize()` (used by non-radix
  //     sinks and Guardrail G1/G2 small-cardinality bypasses).
  [[nodiscard]] virtual Result<bool> CombineAndFinalizeParallel(
      std::vector<std::unique_ptr<PhysicalSink>>* /*worker_sinks*/,
      uint32_t /*effective_workers*/) {
    return false;
  }
};

// CRTP base for parallel-capable sinks providing O(1) tag-verified worker sink
// downcasting with zero RTTI (`dynamic_cast`).
//
// Subclasses inherit from `ParallelSinkBase<ConcreteSink, SinkKind::...>` and
// implement `CombineTypedWorkers(std::span<ConcreteSink*>)` (and optionally
// `CombineAndFinalizeTypedParallel(std::span<ConcreteSink*>, uint32_t)`).
// `SupportsParallel()` defaults to `true` and remains overridable for sinks
// whose parallelism depends on runtime configuration (e.g. `HashAggSink` with
// `DISTINCT`, `TopNSink` with `LIMIT 0`).
template <typename Derived, SinkKind K>
class ParallelSinkBase : public PhysicalSink {
 private:
  friend Derived;
  ParallelSinkBase() = default;

 public:
  [[nodiscard]] SinkKind Kind() const noexcept final { return K; }
  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  // Tag-checked O(1) downcast from `PhysicalSink*` to `Derived*`.
  [[nodiscard]] static Derived* CastWorker(PhysicalSink* sink) noexcept {
    return (sink != nullptr && sink->Kind() == K) ? static_cast<Derived*>(sink)
                                                  : nullptr;
  }

  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) final {
    std::vector<Derived*> typed;
    if (Status st = ValidateWorkerSinks(worker_sinks, &typed); !st.ok()) {
      return st;
    }
    return CombineTypedWorkers(typed);
  }

  [[nodiscard]] Result<bool> CombineAndFinalizeParallel(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
      uint32_t effective_workers) final {
    std::vector<Derived*> typed;
    if (Status st = ValidateWorkerSinks(worker_sinks, &typed); !st.ok()) {
      return st;
    }
    return CombineAndFinalizeTypedParallel(typed, effective_workers);
  }

 protected:
  [[nodiscard]] virtual Status CombineTypedWorkers(
      std::span<Derived*> worker_sinks) = 0;

  [[nodiscard]] virtual Result<bool> CombineAndFinalizeTypedParallel(
      std::span<Derived*> /*worker_sinks*/, uint32_t /*effective_workers*/) {
    return false;
  }

 private:
  [[nodiscard]] static Status ValidateWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
      std::vector<Derived*>* out_typed) {
    out_typed->clear();
    if (worker_sinks == nullptr) {
      return Status::Ok();
    }

    out_typed->reserve(worker_sinks->size());
    for (const auto& s : *worker_sinks) {
      if (s == nullptr) {
        continue;
      }
      Derived* typed = CastWorker(s.get());
      if (typed == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ParallelSinkBase: worker sink SinkKind mismatch during combine");
      }
      out_typed->push_back(typed);
    }

    return Status::Ok();
  }
};

// Materializing sink that collects result batches from a `SELECT` or
// `DML ... RETURNING` pipeline as owned, coalesced, memory-tracked `DataChunk`s.
//
// Zero-copy PG Wire callers consume `TakeChunks()` directly with zero `Value`
// boxing, while embedded C++ callers materialize owned rows via `TakeRows()`
// on demand. Execution-scoped RAM is accounted in `tracker_` as non-spillable
// bytes and released immediately upon `TakeChunks()` / `TakeRows()` / teardown.
class QueryResultSink final
    : public ParallelSinkBase<QueryResultSink, SinkKind::QUERY_RESULT> {
 public:
  explicit QueryResultSink(const ExecContext* exec_ctx = nullptr,
                           bool discard_results = false);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  // Total accumulated logical row count across all coalesced chunks.
  [[nodiscard]] uint64_t total_rows() const noexcept { return total_rows_; }

  // Moves accumulated owned `DataChunk`s out in O(1). When `dst_pool !=
  // nullptr`, transfers tracked bytes zero-spike via `TransferTo()` so
  // suspended `Portal`s never lose continuous accounting; when `nullptr`,
  // releases `tracker_` immediately for embedded `Session::Execute()` callers.
  [[nodiscard]] std::vector<DataChunk> TakeChunks(
      OperatorMemoryPool* dst_pool = nullptr) noexcept;

  // Materializes all buffered rows as `std::vector<std::vector<Value>>`,
  // clearing `chunks_` and releasing `tracker_` immediately.
  [[nodiscard]] std::vector<std::vector<Value>> TakeRows();

  // Parallel worker support: spawns an independent worker-local chunk sink
  // sharing `exec_ctx_` and merges worker chunks in deterministic `worker_id`
  // order via zero-spike `OperatorMemoryPool::TransferTo()`.
  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<QueryResultSink*> worker_sinks) override;

 private:
  const ExecContext* exec_ctx_ = nullptr;
  bool discard_results_ = false;
  OperatorMemoryPool tracker_;
  std::vector<DataChunk> chunks_;
  std::vector<LogicalType> column_types_;
  uint64_t total_rows_ = 0;

  // Exact tracked byte count of `chunks_.back()` so in-place coalescing applies
  // exact signed `Reserve`/`Release` deltas with zero cumulative drift.
  uint64_t last_chunk_tracked_bytes_ = 0;
};

}  // namespace rocksql
