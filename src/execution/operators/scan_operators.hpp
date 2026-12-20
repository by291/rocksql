#pragma once

// =============================================================================
// execution/operators/scan_operators.hpp — Scan, Streaming, Row-Lock & Union Operators
// =============================================================================
//
// Declares leaf scan sources, streaming row operators, pessimistic row-locking,
// and union/table-function pipeline operators:
//   - Scans & Sources: `PhysicalSeqScan`, `PhysicalVirtualScan`,
//     `PhysicalIndexScan`, `PhysicalValues`, `PhysicalTableFuncSource`
//   - Streaming Ops:   `PhysicalFilter`, `PhysicalProjection`,
//     `PhysicalLockRows`, `PhysicalLimit`
//   - Union Breaker:   `UnionState`, `UnionSink`, `UnionSource`
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "execution/perf_profiler.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/scan/range_split.hpp"
#include "execution/scan/row_store_scan_session.hpp"
#include "execution/scan/table_scan_session.hpp"
#include "execution/tuple_utils.hpp"
#include "function/table_function.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "plan/plan_types.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/tuple_data_collection.hpp"
#include "storage/scan_options.hpp"

namespace rocksql {

class Catalog;
class Transaction;
class TxnIterator;

struct SeqScanGlobalState;

// Shared resolved Runtime Filter entry consumed by `PhysicalSeqScan`,
// `PhysicalIndexScan`, and `PhysicalMultiIndexScan` (both serial and parallel).
struct ActiveRuntimeFilter {
  std::shared_ptr<const RuntimeFilterState> state;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;
  std::vector<uint32_t> probe_col_indices;
  std::vector<uint32_t> table_col_indices;

  [[nodiscard]] bool IsComposite() const noexcept {
    return probe_col_indices.size() >= 2;
  }
};

namespace scan_detail {

// Estimated row floor at or above which cold analytical scans default to
// `kOlapScanReadOptions` (`fill_cache = false`, `auto_readahead = true`).
// Matches `CostModel::kDefaultTableRows` (`1000.0`) so both analyzed large
// tables and unanalyzed tables protect OLTP hot blocks, while small analyzed
// tables (`< 1000` rows) and narrow OLTP lookups stay cached.
inline constexpr double kColdScanCacheBypassRows = 1000.0;

// Selects `kOlapScanReadOptions` vs `kOltpScanReadOptions` from parallelism and
// optimizer cardinality estimate (`plan_node->estimated_rows`), with an explicit
// fallback policy when `plan_node == nullptr`.
[[nodiscard]] inline ScanReadOptions SelectScanReadOptions(
    const PhysicalPlanNode* plan_node, bool is_parallel = false,
    bool null_plan_is_cold = true) noexcept {
  if (is_parallel) {
    return kOlapScanReadOptions;
  }
  if (plan_node == nullptr) {
    return null_plan_is_cold ? kOlapScanReadOptions : kOltpScanReadOptions;
  }
  return (plan_node->estimated_rows >= kColdScanCacheBypassRows)
             ? kOlapScanReadOptions
             : kOltpScanReadOptions;
}

// Resolves `rf_probes` against `exec_ctx->state.runtime_filters`, validating
// every `probe_col_idx` / `probe_col_indices` against `output_col_count`.
// Returns `true` iff any active filter is `AlwaysFalse` (caller short-circuits
// and `*out_active_rfs` is cleared).
[[nodiscard]] bool ResolveActiveRuntimeFilters(
    std::span<const RuntimeFilterProbeSpec> rf_probes, size_t output_col_count,
    const ExecContext* exec_ctx,
    std::vector<ActiveRuntimeFilter>* out_active_rfs);

// Evaluates all active single-column and composite Runtime Filters over `chunk`
// WITHOUT slicing or mutating `chunk`. Writes surviving row indices into
// `*out_sel` and the surviving row count into `*out_count`. When
// `active_rfs.empty()` or `chunk.size() == 0`, clears `*out_sel` and sets
// `*out_count = chunk.size()`.
void RunRuntimeFilterCascadeMask(
    const DataChunk& chunk, std::span<const ActiveRuntimeFilter> active_rfs,
    SelectionVector* out_sel, uint32_t* out_count,
    std::string* jsonb_scratch = nullptr);

// Applies all active single-column and composite Runtime Filters to `chunk`
// in-place. Accumulates the count of eliminated rows into `*out_filtered_rows`
// when non-null so parallel workers stay lock-free and flush once in `Close()`.
// Returns `true` iff `chunk->size() > 0` after filtering; resets `chunk` and
// returns `false` when 100% of rows were eliminated.
[[nodiscard]] bool ApplyRuntimeFiltersToChunk(
    std::span<const ActiveRuntimeFilter> active_rfs, DataChunk* chunk,
    std::string* jsonb_scratch, uint64_t* out_filtered_rows = nullptr);

}  // namespace scan_detail

// Format-agnostic vectorized MVCC table scan coordinator driving either
// `ColumnarScanSession` (`COLUMNAR_PAX` replica with transparent RowStore
// fallback) or `RowStoreScanSession` (`ROW_ROCKSDB` authoritative store)
// through the unified `TableScanSession` contract.
//
// Supports:
//   - Single-column predicate pushdown (`EQ`/`NE`/`LT`/`LE`/`GT`/`GE`/
//     `BETWEEN`/`IN_LIST`/`IS_NULL`/`IS_NOT_NULL`) for ZoneMap pruning, 4K
//     Mini-Block Late Materialization, and RowStore Stage-1 inline filtering,
//     retaining `residual_filter_` for complex non-pushable predicates.
//   - Runtime Filter pushdown (with pre-encoded Min/Max bounds for RowGroup
//     ZoneMap pruning and RowStore leading-PK range narrowing).
//   - Disjoint scan-vs-fused-filter telemetry, RocksDB profiling, and native
//     PAX columnar counters (`EXPLAIN (ANALYZE, BUFFERS)`).
class PhysicalSeqScan final : public PhysicalSource {
 public:
  PhysicalSeqScan(
      std::shared_ptr<const TableCatalogEntry> table,
      std::vector<uint32_t> projected_col_indices, const Transaction* txn,
      std::vector<RuntimeFilterProbeSpec> rf_probes = {},
      const ExecContext* exec_ctx = nullptr,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* plan_node = nullptr,
      std::unique_ptr<PhysicalExpr> pushed_filter = nullptr,
      const PhysicalPlanNode* filter_plan_node = nullptr,
      bool preserve_order = false, size_t max_batch_rows = 0,
      std::optional<ScanReadOptions> read_opts_override = std::nullopt,
      StorageFormat scan_format = StorageFormat::ROW_ROCKSDB,
      std::vector<uint8_t> skip_detoast_columns = {});

  ~PhysicalSeqScan() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;
  void PreferCachedReads() noexcept override {
    // Only keep Block Cache fills enabled when no explicit read-options
    // override was provided and neither a pushed filter nor Runtime Filter
    // probes can force a full-table scan beneath a small `LIMIT N`.
    if (!has_read_opts_override_ && pushed_filter_ == nullptr &&
        rf_probes_.empty()) {
      read_opts_ = kOltpScanReadOptions;
    }
  }

  [[nodiscard]] bool preserve_order() const noexcept { return preserve_order_; }
  [[nodiscard]] StorageFormat scan_format() const noexcept {
    return scan_format_;
  }
  [[nodiscard]] bool has_pushed_filter() const noexcept {
    return pushed_filter_ != nullptr;
  }
  [[nodiscard]] const PhysicalPlanNode* scan_plan_node() const noexcept {
    return plan_node_;
  }
  [[nodiscard]] const PhysicalPlanNode* pushed_filter_plan_node()
      const noexcept {
    return filter_plan_node_;
  }

  // Adaptive batch sizing: honor small `LIMIT + OFFSET`
  // (`<= 16`) strictly when no pushed filter or Runtime Filter probes can turn
  // the scan into a selective bulk filter pass.
  [[nodiscard]] size_t PreferredBatchCapacity() const noexcept override {
    if (max_batch_rows_ > 0 && max_batch_rows_ <= 16 &&
        pushed_filter_ == nullptr && rf_probes_.empty()) {
      return max_batch_rows_;
    }
    return kStandardVectorSize;
  }

  // Native parallel source contract.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    if (preserve_order_) {
      return false;
    }
    if (max_batch_rows_ > 0 && max_batch_rows_ <= 16 &&
        pushed_filter_ == nullptr && rf_probes_.empty()) {
      return false;
    }
    if (has_table_stats_ && min_parallel_rows_ > 0.0 &&
        estimated_rows_ < min_parallel_rows_) {
      return false;
    }
    return true;
  }
  [[nodiscard]] const PhysicalPlanNode* ParallelPrimaryPlanNode()
      const noexcept override {
    return (pushed_filter_ != nullptr) ? plan_node_ : nullptr;
  }
  [[nodiscard]] const PhysicalPlanNode* ParallelExtraExprPlanNode()
      const noexcept override {
    return filter_plan_node_;
  }
  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

  // Initializes shared parallel `TableScanSession` state on the coordinator
  // thread (choosing `ColumnarScanSession` with transparent fallback to
  // `RowStoreScanSession`, resolving pushed predicates and Runtime Filters).
  [[nodiscard]] Result<std::shared_ptr<SeqScanGlobalState>> CreateGlobalState(
      uint32_t num_workers, bool allow_dynamic_wait = true) const;

  // Spawns a worker-local source pulling chunks from `global_state->session`.
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<SeqScanGlobalState> global_state,
      uint32_t worker_id = 0) const;

  using ActiveRuntimeFilter = rocksql::ActiveRuntimeFilter;
  using RawRowSpan = RowStoreScanSession::RawRowSpan;
  using RawRowArena = RowStoreScanSession::RawRowArena;

 private:
  [[nodiscard]] Result<bool> EnsureSessionOpened(size_t batch_cap);
  void FlushTelemetryOnce() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> output_types_;
  const Transaction* txn_ = nullptr;
  std::vector<RuntimeFilterProbeSpec> rf_probes_;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;

  // Optional EXPLAIN-preserving fused pure `PhysicalFilter` predicate owned by
  // this scan. Decomposed on open into `pushed_predicates_` + `residual_filter_`
  // (declared strictly BEFORE `residual_exec_` and `session_` so expressions
  // outlive both `ExpressionExecutor` and `RowStoreScanSession`).
  std::unique_ptr<PhysicalExpr> pushed_filter_;
  std::unique_ptr<PhysicalExpr> residual_filter_;
  const PhysicalPlanNode* filter_plan_node_ = nullptr;
  bool preserve_order_ = false;
  size_t max_batch_rows_ = 0;
  StorageFormat scan_format_ = StorageFormat::ROW_ROCKSDB;
  std::vector<uint8_t> skip_detoast_columns_;
  bool has_table_stats_ = false;
  double estimated_rows_ = 0.0;
  double min_parallel_rows_ = 0.0;

  ScanReadOptions read_opts_ = kOltpScanReadOptions;
  bool has_read_opts_override_ = false;

  // Active scan session (`ColumnarScanSession` or `RowStoreScanSession`) and
  // sequential residual filter state.
  std::unique_ptr<TableScanSession> session_;
  RowStoreScanSession* row_store_session_ = nullptr;
  bool using_columnar_session_ = false;
  bool fell_back_to_row_store_ = false;
  bool short_circuited_ = false;
  bool initialized_ = false;
  bool worker_opened_ = false;
  bool telemetry_flushed_ = false;

  ExpressionExecutor residual_exec_;
  SelectionVector residual_sel_;
  uint64_t columnar_filter_rows_ = 0;
  double columnar_total_ms_ = 0.0;
  double columnar_filter_ms_ = 0.0;
};

// Shared parallel scan coordinator wrapping a single multi-worker
// `TableScanSession` (`ColumnarScanSession` or `RowStoreScanSession`).
struct SeqScanGlobalState final : public GlobalSourceState {
  ~SeqScanGlobalState() noexcept override;
  void Close() noexcept override;

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return short_circuited;
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    if (short_circuited || session == nullptr) {
      return 1;
    }
    const size_t rec = session->RecommendedWorkers(requested);
    return static_cast<uint32_t>(std::max<size_t>(1, rec));
  }

  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<LogicalType> output_types;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const PhysicalPlanNode* filter_plan_node = nullptr;
  StorageFormat scan_format = StorageFormat::ROW_ROCKSDB;
  bool has_pushed_filter = false;

  // Declared strictly BEFORE `session` so `RowStoreScanSession` worker
  // `ExpressionExecutor`s never dangle during teardown.
  std::unique_ptr<PhysicalExpr> residual_filter;

  std::unique_ptr<TableScanSession> session;
  RowStoreScanSession* row_store_session = nullptr;
  bool using_columnar_session = false;
  bool fell_back_to_row_store = false;
  bool short_circuited = false;
  uint32_t num_workers = 1;

  // Set when at least one `SeqScanWorkerSource` starts pulling so a sequential
  // Guardrail-G1 fallback (`EffectiveWorkers <= 1`) does not prematurely flush
  // session telemetry before sequential `PhysicalSeqScan::GetData()` runs.
  std::atomic<bool> any_worker_started{false};
  std::mutex stats_mu;
  uint64_t columnar_filter_rows = 0;
  double columnar_total_ms = 0.0;
  double columnar_filter_ms = 0.0;
  bool telemetry_flushed = false;
};

// Materializes live `pg_catalog` metadata rows from `Catalog*` on demand in
// `kStandardVectorSize` (1024)-row batches, projecting only requested columns.
class PhysicalVirtualScan final : public PhysicalSource {
 public:
  PhysicalVirtualScan(const VirtualTable* table,
                      std::vector<uint32_t> projected_col_indices,
                      const Catalog* catalog,
                      const ExecContext* exec_ctx = nullptr);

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
  const ExecContext* exec_ctx_ = nullptr;
  std::vector<std::vector<Value>> rows_;
  size_t row_cursor_ = 0;
  bool materialized_ = false;
};

// Index-backed point lookup (`txn->Get`) or range scan (`txn->ScanRange`) over
// either the table's clustered Primary Key or a secondary/unique index.
// When `spec.is_covering` is true on a secondary/unique index scan, projected
// columns are decoded straight from `(index_key, index_val)` without reading
// the base table row.
//
// Multi-Range & Runtime Bound Evaluation:
//   - On the first `GetData()` call, `EnsureBoundsEvaluated()` evaluates every
//     `IndexScanRange` in `spec_.ranges` independently against a 1-row,
//     0-column synthetic `DataChunk` using `exec_ctx_`.
//   - If any bound within a single range evaluates to `NULL`, ONLY that range
//     is discarded so sibling ranges in `IN ($1, $2)` / `OR` scans still emit
//     their matching rows.
//   - If all surviving ranges are unique point lookups, point keys are sorted
//     and deduplicated for the `txn_->Get()` fast path. Otherwise, all ranges
//     are translated into exact half-open byte intervals `[start_key, end_key)`
//     (preserving `ASC`/`DESC` and unique `0x00`/`0x01` partitions), sorted,
//     and coalesced so overlapping `OR` / `IN` ranges never emit duplicate rows.
//   - `ResetForResolvedRanges()` allows `IndexNestedLoopProbeOp` to reuse one
//     pre-initialized `PhysicalIndexScan` across outer probe rows with zero
//     per-row metadata setup overhead.
class PhysicalIndexScan final : public PhysicalSource {
 public:
  PhysicalIndexScan(
      std::shared_ptr<const TableCatalogEntry> table,
      PhysicalIndexScanSpec spec, std::vector<uint32_t> projected_col_indices,
      const Transaction* txn, const ExecContext* exec_ctx = nullptr,
      std::vector<RuntimeFilterProbeSpec> rf_probes = {},
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* plan_node = nullptr, size_t max_batch_rows = 0,
      bool preserve_order = false,
      std::optional<ScanReadOptions> read_opts_override = std::nullopt,
      std::vector<uint8_t> skip_detoast_columns = {});

  ~PhysicalIndexScan() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

  // Adaptive batch sizing: small point-lookup sets (`<= 16`
  // keys) and unfiltered small-`LIMIT` / `Index-Only MIN/MAX` seeks use tight
  // `DataChunk` capacities instead of 1024-slot buffers.
  [[nodiscard]] size_t PreferredBatchCapacity() const noexcept override {
    size_t cap = kStandardVectorSize;
    if (spec_.AllPointLookups() && !spec_.ranges.empty() &&
        spec_.ranges.size() <= 16) {
      cap = spec_.ranges.size();
    }
    if (max_batch_rows_ > 0 && max_batch_rows_ <= 16 && rf_probes_.empty()) {
      cap = std::min(cap, max_batch_rows_);
    }
    return cap;
  }

  // Native parallel source contract:
  //   - Disabled when `preserve_order_` is true (parent depends on index order)
  //     or `max_batch_rows_ > 0` (`Index-Only MIN/MAX` / small-LIMIT seek).
  //   - Statically disabled for small point-lookup sets (`AllPointLookups()`
  //     with `< kMinParallelIndexPointKeys` keys, including 1-row `WHERE pk =
  //     $1`): `ApplyRuntimeFiltersToRangesShared` can only prune point ranges
  //     (exact RF expansion requires `!is_point_lookup` and `<= 128` keys), so
  //     short-circuiting here eliminates `IndexScanGlobalState` allocation,
  //     double bound evaluation, and double key encoding on OLTP hot paths.
  //   - Otherwise dispatches lock-free parallel `MultiGet` point slices
  //     (`>= kMinParallelIndexPointKeys` keys) or disjoint range morsels
  //     (coalesced multi-range or SST-split wide range via
  //     `RocksEngine::CollectRangeSplitKeys`), falling back zero-overhead to
  //     sequential when `EffectiveWorkers <= 1` (Guardrails G1 & G2).
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    if (preserve_order_ || max_batch_rows_ > 0 || txn_ == nullptr ||
        table_ == nullptr) {
      return false;
    }

    if (spec_.AllPointLookups() &&
        spec_.ranges.size() < kMinParallelIndexPointKeys) {
      return false;
    }

    return true;
  }
  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override;
  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t worker_id) const override;

  struct CoveringSlot {
    bool from_idx = false;
    size_t pos = 0;
    bool is_partition_table_id = false;
    uint32_t partition_table_id = 0;
  };

  using ActiveRuntimeFilter = rocksql::ActiveRuntimeFilter;

  // Materialized scalar range bound produced once by `EnsureBoundsEvaluated()`
  // or passed directly by `IndexNestedLoopProbeOp`.
  struct ResolvedRangeBound {
    Value value;
    bool inclusive = true;
  };

  // Fully evaluated key-space interval ready for RocksDB key encoding.
  struct ResolvedRange {
    std::vector<Value> eq_prefix;
    std::optional<ResolvedRangeBound> range_low;
    std::optional<ResolvedRangeBound> range_high;
    bool is_point_lookup = false;
    bool exclude_range_col_nulls = false;
  };

  // Half-open RocksDB key-space interval `[start_key, end_key)` (empty
  // `end_key` denotes `+infinity`).
  struct ScanRange {
    std::string start_key;
    std::string end_key;
  };

  // Shared bound-evaluation and byte-interval coalescing helpers reused by
  // `PhysicalIndexScan` and `PhysicalMultiIndexScan`.
  [[nodiscard]] static Status EvaluateSpecRanges(
      const PhysicalIndexScanSpec& spec, const ExecContext* exec_ctx,
      std::vector<ResolvedRange>* out);

  [[nodiscard]] static Status BuildCoalescedScanRanges(
      const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
      const std::vector<ResolvedRange>& resolved, std::vector<ScanRange>* out,
      uint32_t storage_id = 0);

  // Resets scan cursor state and installs pre-evaluated `ranges` for a fresh
  // probe cycle (closing any active `TxnIterator` first).
  void ResetForResolvedRanges(std::vector<ResolvedRange> ranges) noexcept;

  // Sentinel row index stored in `out_outer_to_inner_row` by
  // `BatchPointLookup()` when an outer row has a NULL join key or no matching
  // live MVCC inner row.
  static constexpr uint32_t kNoMatch = UINT32_MAX;

  // Returns true iff `spec_` is a single-range full-key point lookup (PK
  // without hidden `_rowid` or unique secondary index without range bounds),
  // making it eligible for chunk-level BKA `Transaction::MultiGet` probing
  // (including when Runtime Filter probes are attached).
  [[nodiscard]] bool IsSinglePointLookupSpec() const noexcept;

  // Executes a chunk-level BKA batched point lookup for `eq_key_vecs`
  // (`outer_count` outer rows). Populates:
  //   - `out_inner_chunk`: deduplicated surviving inner rows (`<= outer_count`)
  //   - `out_outer_to_inner_row`: size `outer_count` mapping each outer row
  //     `r` to its matched row index in `out_inner_chunk`, or `kNoMatch`.
  //   - `out_total_hits`: optional total matched outer-row count (before
  //     deduplication) for exact `EXPLAIN ANALYZE` `actual_rows` parity.
  [[nodiscard]] Status BatchPointLookup(
      std::span<const Vector> eq_key_vecs, size_t outer_count,
      DataChunk* out_inner_chunk, std::vector<uint32_t>* out_outer_to_inner_row,
      uint64_t* out_total_hits = nullptr);

 private:
  [[nodiscard]] Status EnsureBoundsEvaluated();
  void ApplyRuntimeFiltersToResolvedRanges();
  [[nodiscard]] bool FilterOutputChunkByRuntimeFilters(DataChunk* chunk);
  [[nodiscard]] bool AllResolvedPointLookups() const noexcept;
  [[nodiscard]] Status InitPointLookups();
  [[nodiscard]] Result<SourceResult> GetDataPointLookup(DataChunk* chunk);
  [[nodiscard]] Result<SourceResult> GetDataRangeScan(DataChunk* chunk);
  [[nodiscard]] Status InitRangeScans();
  [[nodiscard]] Status AdvanceToNextValidRange();

  std::shared_ptr<const TableCatalogEntry> table_;
  PhysicalIndexScanSpec spec_;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> output_types_;
  std::vector<LogicalType> pk_types_;
  std::vector<LogicalType> idx_types_;
  std::vector<bool> idx_is_desc_;
  std::vector<CoveringSlot> covering_slots_;
  const Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  // Declared BEFORE `point_keys_` and `batch_pk_keys_` so `keys_res_`
  // releases tracked capacity back to `tracker_` before destruction.
  OperatorMemoryPool tracker_;
  TrackedReservation keys_res_;
  std::vector<RuntimeFilterProbeSpec> rf_probes_;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  std::vector<ActiveRuntimeFilter> active_rfs_;
  bool rf_resolved_ = false;
  bool rf_always_false_ = false;
  std::string rf_jsonb_scratch_;

  std::vector<ResolvedRange> resolved_ranges_;
  bool bounds_evaluated_ = false;

  std::vector<std::string> point_keys_;
  size_t point_cursor_ = 0;

  std::vector<ScanRange> scan_ranges_;
  size_t range_cursor_ = 0;
  std::unique_ptr<TxnIterator> iter_;
  // Reusable buffer holding encoded clustered PK keys for batched non-covering
  // secondary index `Transaction::MultiGet()` fetches.
  std::vector<std::string> batch_pk_keys_;
  bool initialized_ = false;
  bool covering_slots_valid_ = true;
  size_t max_batch_rows_ = 0;
  bool preserve_order_ = false;
  ScanReadOptions read_opts_ = kOltpScanReadOptions;
  bool has_read_opts_override_ = false;
  std::vector<uint8_t> skip_detoast_columns_;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
  RocksPerfAccum perf_accum_;
  uint64_t toast_fetches_ = 0;
  uint64_t toast_bytes_read_ = 0;
};

// Multi-index PK-RID merge scan combining `2..8` MVCC-visible index branches
// via sorted deduplicated PK union (`BITMAP_OR`) or intersection (`BITMAP_AND`)
// followed by clustered ascending PK base-table fetches, with
// `OperatorMemoryPool` `work_mem` fallback to full-width-filtered streaming
// `SeqScan`.
class PhysicalMultiIndexScan final : public PhysicalSource {
 public:
  PhysicalMultiIndexScan(std::shared_ptr<const TableCatalogEntry> table,
                         MultiIndexCombineOp combine_op,
                         std::vector<PhysicalIndexScanSpec> branches,
                         std::vector<uint32_t> projected_col_indices,
                         std::unique_ptr<PhysicalExpr> fallback_predicate,
                         const Transaction* txn,
                         const ExecContext* exec_ctx = nullptr,
                         std::vector<RuntimeFilterProbeSpec> rf_probes = {},
                         detail::PipelineTelemetryTable* telemetry = nullptr,
                         const PhysicalPlanNode* plan_node = nullptr,
                         std::vector<uint8_t> skip_detoast_columns = {});

  ~PhysicalMultiIndexScan() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  struct MultiIndexSpillState;
  using ActiveRuntimeFilter = rocksql::ActiveRuntimeFilter;

  [[nodiscard]] Status InitializeAndCollectPks();
  [[nodiscard]] Status EnterSeqScanFallback();
  [[nodiscard]] Result<SourceResult> GetDataFallbackSeqScan(DataChunk* chunk);
  [[nodiscard]] Result<SourceResult> GetDataSpilled(DataChunk* chunk);
  [[nodiscard]] bool FilterOutputChunkByRuntimeFilters(DataChunk* chunk);
  void ReleasePkMemory() noexcept;
  void ReportTelemetry() noexcept;

  // Declared FIRST so all tracked PK vectors release memory before `tracker_`
  // destructs.
  OperatorMemoryPool tracker_;

  std::shared_ptr<const TableCatalogEntry> table_;
  MultiIndexCombineOp combine_op_ = MultiIndexCombineOp::BITMAP_OR;
  std::vector<PhysicalIndexScanSpec> branches_;
  std::vector<uint32_t> projected_col_indices_;
  std::unique_ptr<PhysicalExpr> fallback_predicate_;
  // Persistent stateful executor and selection vector for `fallback_predicate_`
  // used when `work_mem` forces streaming SeqScan fallback (declared AFTER
  // `fallback_predicate_` so its state tree destructs first).
  ExpressionExecutor fallback_exec_;
  SelectionVector fallback_sel_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> full_col_indices_;
  std::vector<LogicalType> output_types_;
  std::vector<LogicalType> pk_types_;
  const Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::vector<RuntimeFilterProbeSpec> rf_probes_;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  std::vector<ActiveRuntimeFilter> active_rfs_;
  std::string rf_jsonb_scratch_;

  std::vector<std::string> merged_pk_keys_;
  std::unique_ptr<MultiIndexSpillState> spill_state_;
  uint64_t tracked_pk_bytes_ = 0;
  size_t pk_cursor_ = 0;

  bool initialized_ = false;
  bool fallback_seq_scan_ = false;
  ScanReadOptions read_opts_ = kOltpScanReadOptions;
  std::unique_ptr<TxnIterator> fallback_iter_;
  DataChunk fallback_scratch_;
  bool fallback_scratch_init_ = false;
  uint64_t reported_spilled_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  uint64_t reported_spilled_uncompressed_bytes_ = 0;
  bool telemetry_reported_ = false;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
  RocksPerfAccum perf_accum_;
  std::vector<uint8_t> skip_detoast_columns_;
  uint64_t toast_fetches_ = 0;
  uint64_t toast_bytes_read_ = 0;
};

// Evaluates inline `PhysicalExpr` tuples (`INSERT VALUES` or table-less 1-row
// `SELECT`) in batches of up to `kStandardVectorSize` rows.
//
// Borrows `PhysicalValuesNode::rows` directly (zero 2x `CloneBoundRows` heap
// spike) because every `PipelineExecutor` caller guarantees `PhysicalPlanNode`
// outlives execution, accounts inline payload memory against
// `OperatorMemoryPool` (`TryReserveNonSpillable`), lazily allocates reusable
// `eval_vecs_` only when non-constant cells are present, and checks
// cooperative cancellation.
class PhysicalValues final : public PhysicalSource {
 public:
  PhysicalValues(
      std::vector<LogicalType> output_types,
      const std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>* rows,
      const ExecContext* exec_ctx = nullptr);
  ~PhysicalValues() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

  // Adaptive batch sizing: single-row / small `VALUES` sources (`<= 16` inline
  // rows) allocate only as many slots as needed.
  [[nodiscard]] size_t PreferredBatchCapacity() const noexcept override {
    if (rows_ref_ != nullptr && !rows_ref_->empty() &&
        rows_ref_->size() <= 16u) {
      return std::clamp<size_t>(rows_ref_->size(), 1u, kStandardVectorSize);
    }
    if (rows_ref_ == nullptr || rows_ref_->empty()) {
      return 1u;
    }
    return kStandardVectorSize;
  }

 private:
  [[nodiscard]] Status AccountMemoryOnce();

  // `tracker_` declared BEFORE `eval_vecs_` so vectors destruct before the
  // tracker releases accounted bytes.
  OperatorMemoryPool tracker_;
  std::vector<LogicalType> output_types_;
  const std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>* rows_ref_ =
      nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  DataChunk one_row_dummy_;
  std::vector<Vector> eval_vecs_;
  size_t row_cursor_ = 0;
  uint64_t reserved_bytes_ = 0;
  bool memory_accounted_ = false;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
};

// Vectorized row filter using `ExpressionExecutor::Select` and zero-copy lazy
// `Vector::ReferenceAndSlice` over a `SelectionVector`.
class PhysicalFilter final : public PhysicalOperator {
 public:
  PhysicalFilter(std::unique_ptr<PhysicalExpr> predicate,
                 std::vector<LogicalType> output_types,
                 const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

  [[nodiscard]] bool IsNonExpanding() const noexcept override { return true; }
  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }
  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override {
    return std::make_unique<PhysicalFilter>(
        predicate_ ? predicate_->Clone() : nullptr, output_types_, exec_ctx_);
  }

 private:
  std::unique_ptr<PhysicalExpr> predicate_;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;

  // Persistent worker-local stateful executor and selection vector reused
  // across chunks (declared AFTER `predicate_` so its state tree destructs
  // before `predicate_`). `CloneForWorker()` creates an independent instance.
  ExpressionExecutor expr_exec_;
  SelectionVector sel_;
};

// Vectorized expression projection evaluating each output `PhysicalExpr` over the
// incoming `DataChunk` (including `DICTIONARY`-sliced and 0-column chunks).
class PhysicalProjection final : public PhysicalOperator {
 public:
  PhysicalProjection(std::vector<std::unique_ptr<PhysicalExpr>> expressions,
                     std::vector<LogicalType> output_types,
                     const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

  [[nodiscard]] bool IsNonExpanding() const noexcept override { return true; }
  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }
  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override {
    std::vector<std::unique_ptr<PhysicalExpr>> cloned;
    cloned.reserve(expressions_.size());
    for (const auto& e : expressions_) {
      cloned.push_back(e ? e->Clone() : nullptr);
    }
    return std::make_unique<PhysicalProjection>(std::move(cloned),
                                                output_types_, exec_ctx_);
  }

 private:
  std::vector<std::unique_ptr<PhysicalExpr>> expressions_;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;

  // Persistent worker-local stateful executor holding one `ExpressionState`
  // tree per output expression (declared AFTER `expressions_`).
  ExpressionExecutor expr_exec_;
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
                   std::unique_ptr<PhysicalExpr> epq_filter_predicate,
                   bool single_row_streaming,
                   std::vector<LogicalType> output_types, Transaction* txn,
                   const ExecContext* exec_ctx = nullptr,
                   detail::PipelineTelemetryTable* telemetry = nullptr,
                   const PhysicalPlanNode* plan_node = nullptr,
                   const Catalog* catalog = nullptr);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] bool IsNonExpanding() const noexcept override { return true; }

 private:
  std::vector<RowLockPlanTarget> targets_;
  bool single_base_table_epq_ = false;
  std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map_;
  std::unique_ptr<PhysicalExpr> epq_filter_predicate_;
  bool single_row_streaming_ = false;
  std::vector<LogicalType> output_types_;
  std::vector<LogicalType> epq_full_schema_types_;
  std::vector<uint32_t> epq_all_col_indices_;
  Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const Catalog* catalog_ = nullptr;
  size_t input_cursor_ = 0;
};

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
  [[nodiscard]] bool IsNonExpanding() const noexcept override { return true; }

 private:
  int64_t remaining_offset_ = 0;
  std::optional<int64_t> remaining_limit_;
  std::vector<LogicalType> output_types_;
};

// Generic streaming table-valued function source driven by a `FunctionRegistry`
// `TableFunction` descriptor. Evaluates bound argument expressions once on the
// first `GetData()` call against `ExecContext`, invokes `func_->init(...)` to
// allocate per-execution `TableFuncState`, and delegates batch production to
// `func_->scan(state_.get(), chunk)` without any per-function branching.
class PhysicalTableFuncSource final : public PhysicalSource {
 public:
  PhysicalTableFuncSource(const TableFunction* func,
                          std::vector<std::unique_ptr<PhysicalExpr>> args,
                          std::shared_ptr<const TableFuncBindData> bind_data,
                          std::vector<LogicalType> output_types,
                          const ExecContext* exec_ctx = nullptr,
                          std::vector<uint8_t> projected_columns = {},
                          detail::PipelineTelemetryTable* telemetry = nullptr,
                          const PhysicalPlanNode* plan_node = nullptr,
                          bool with_ordinality = false);

  ~PhysicalTableFuncSource() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  void FlushTelemetryOnce() noexcept;

  // Declared FIRST so C++ reverse member destruction destroys `state_`
  // strictly BEFORE `~OperatorMemoryPool()` (critical lifetime invariant).
  OperatorMemoryPool tracker_;

  const TableFunction* func_ = nullptr;
  std::vector<std::unique_ptr<PhysicalExpr>> args_;
  std::shared_ptr<const TableFuncBindData> bind_data_;
  std::vector<LogicalType> output_types_;
  std::vector<uint8_t> projected_columns_;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  bool with_ordinality_ = false;
  int64_t next_ordinality_ = 1;
  DataChunk inner_chunk_;
  DataChunk one_row_dummy_;
  bool initialized_ = false;
  bool telemetry_flushed_ = false;
  std::optional<Status> init_error_;
  std::unique_ptr<TableFuncState> state_;
  jsonpath::JsonPathCompileCache jsonpath_cache_;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
};

// Shared memory-tracked and spillable materialization buffer owned jointly by
// upstream `UnionSink`s and the downstream `UnionSource` for `PhysicalUnionNode`.
//
// Supports two modes:
//   - Lock-free per-branch slots (`InitBranches(num_branches)`): each branch
//     `bi` writes exclusively into `branches[bi]` (compact `TupleDataCollection`
//     + `SpillStream` spill when `work_mem` is exceeded) so independent DAG
//     `UNION` branches run concurrently with zero mutex contention while
//     preserving exact deterministic branch order `0 .. total_branches - 1`.
//   - Legacy single-slot buffer (`legacy_branch`): preserved for direct unit
//     tests constructing `UnionSink(state, bool mark_finalized)`.
struct UnionState {
  // Independent memory-tracked + spillable buffer for one UNION branch (or the
  // legacy single-slot buffer). Pointer-stable via `std::unique_ptr` because
  // `OperatorMemoryPool` is non-movable.
  struct BranchBuffer {
    // Declared FIRST so C++ reverse member destruction frees `in_mem_tuples`
    // and `spill_file` strictly before `~OperatorMemoryPool()`.
    OperatorMemoryPool tracker;
    OperatorMemoryPool spill_scratch_pool;
    RowLayout layout;
    std::unique_ptr<TupleDataCollection> in_mem_tuples;
    SpillStream spill_file;
    std::string ser_buf;
    bool spilled = false;
    uint64_t row_count = 0;

    BranchBuffer(std::vector<LogicalType> types, const ExecContext* ctx,
                 std::shared_ptr<SpillableStageGroup> group);
    ~BranchBuffer() noexcept;

    BranchBuffer(const BranchBuffer&) = delete;
    BranchBuffer& operator=(const BranchBuffer&) = delete;

    void Cleanup() noexcept;
  };

  std::vector<LogicalType> output_types;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  std::shared_ptr<SpillableStageGroup> stage_group;

  std::unique_ptr<BranchBuffer> legacy_branch;
  std::vector<std::unique_ptr<BranchBuffer>> branches;

  std::atomic<uint32_t> completed_branches{0};
  uint32_t total_branches = 0;
  bool use_branch_slots = false;
  std::atomic<bool> finalized{false};
  bool closed = false;

  // Serializes per-branch telemetry reporting when concurrent DAG branches
  // finalize simultaneously.
  mutable std::mutex tel_mu;

  explicit UnionState(std::vector<LogicalType> types = {},
                      const ExecContext* ctx = nullptr,
                      detail::PipelineTelemetryTable* tel = nullptr,
                      const PhysicalPlanNode* node = nullptr);
  ~UnionState() noexcept;

  UnionState(const UnionState&) = delete;
  UnionState& operator=(const UnionState&) = delete;

  void InitBranches(uint32_t num_branches);

  [[nodiscard]] BranchBuffer* EnsureLegacyBranch();
  [[nodiscard]] bool CanSpill() const noexcept;
  [[nodiscard]] Status AppendChunkToBranch(BranchBuffer* buf,
                                           const DataChunk& chunk);
  [[nodiscard]] Status SpillBranchToDisk(BranchBuffer* buf);
  [[nodiscard]] Status FinalizeBranch(BranchBuffer* buf);
  void ReportBranchTelemetry(BranchBuffer* buf) noexcept;
  void Cleanup() noexcept;

  [[nodiscard]] bool AnyBranchSpilled() const noexcept;

  [[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept {
    if (!finalized.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    if (!use_branch_slots) {
      return (legacy_branch != nullptr) ? legacy_branch->row_count
                                        : uint64_t{0};
    }
    uint64_t total = 0;
    for (const auto& br : branches) {
      if (br != nullptr) {
        total += br->row_count;
      }
    }
    return total;
  }
};

// Pipeline sink appending one `UNION` branch's tuples into `UnionState`.
// Per-branch DAG construction passes `(state, branch_idx, total_branches)` so
// each branch writes lock-free into its own `branches[branch_idx]` slot and
// atomically flips `finalized = true` once all `total_branches` complete.
class UnionSink final : public ParallelSinkBase<UnionSink, SinkKind::UNION> {
 public:
  UnionSink(std::shared_ptr<UnionState> state, bool mark_finalized);
  UnionSink(std::shared_ptr<UnionState> state, uint32_t branch_idx,
            uint32_t total_branches);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  // Native parallel sink contract: merges worker buffers in deterministic
  // `worker_id` order (`SupportsOrderedParallelCombine == true`).
  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<UnionSink*> worker_sinks) override;

 private:
  [[nodiscard]] Result<UnionState::BranchBuffer*> TargetBranch();

  std::shared_ptr<UnionState> state_;
  uint32_t branch_idx_ = 0;
  uint32_t total_branches_ = 0;
  bool mark_finalized_ = false;
  bool use_branch_slot_ = false;
};

// Streaming source emitting concatenated rows from `UnionState` (either
// gathered directly from in-memory `TupleDataCollection`s or streamed from
// `SpillStream::Reader`s in deterministic branch order `0 .. B-1`).
class UnionSource final : public PhysicalSource {
 public:
  UnionSource(std::shared_ptr<UnionState> state,
              std::vector<LogicalType> output_types);
  ~UnionSource() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

  // Native parallel source contract: in-memory branches use lock-free prefix-
  // offset range gathering; spilled branches read sequentially to avoid
  // compressed-frame lock contention while keeping RAM bounded.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr &&
           state_->finalized.load(std::memory_order_acquire) &&
           !state_->closed && !state_->AnyBranchSpilled();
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
  std::shared_ptr<UnionState> state_;
  std::vector<LogicalType> output_types_;
  size_t branch_cursor_ = 0;
  uint64_t cursor_ = 0;
  std::optional<SpillStream::Reader> spill_reader_;
};

}  // namespace rocksql
