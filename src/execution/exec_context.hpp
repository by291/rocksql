#pragma once

// =============================================================================
// execution/exec_context.hpp — Per-Execution Runtime Context & Subquery Cache
// =============================================================================
//
// Carries execution-scoped runtime state down through `PipelineBuilder`,
// physical operators, and `ExpressionExecutor`, split into three explicit
// sub-structs:
//   - `EngineServices`: database-lifetime services (`catalog`, `memory_pool`,
//     `spill_engine`, `scheduler`)
//   - `QueryConfig`: per-statement immutable configuration (`params`, `txn`,
//     `timezone`, `search_path`, `work_mem`, spill codec, parallel/AQE knobs)
//   - `QueryState`: mutable statement-execution state (`workload_budget`,
//     `subquery_cache`, `cte_states`, `outer_rows`, telemetry accumulators)
//
// Parameterized unit tests and simple callers can construct a minimal context
// with `ExecContext::WithParams(&params)` or pass `nullptr`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/timezone.hpp"
#include "common/types/value.hpp"
#include "function/function_context.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/workload_budget.hpp"

namespace rocksql {

class CaggRefreshProvider;
class Catalog;
class ColumnarManager;
class CooperativeScheduler;
class GraphIndexManager;
class KvStore;
class GraphQueryProvider;
class SpatialIndexManager;
class TextIndexManager;
class Transaction;
class VectorIndexManager;

struct CteMaterializeState;
struct RuntimeFilterRegistry;
struct WorkingTableState;

// Statement-scoped registries mapping `cte_id` -> materialized CTE buffer
// (`CTE_ANCHOR` -> `CTE_SCAN`) and active recursive iteration working table
// (`RECURSIVE_UNION` -> `WORK_TABLE_SCAN`).
using CteExecRegistry =
    std::unordered_map<uint64_t, std::shared_ptr<CteMaterializeState>>;
using WorkTableRegistry =
    std::unordered_map<uint64_t, std::shared_ptr<WorkingTableState>>;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Materialized outcome of a globally uncorrelated expression subquery cached
// once per query execution in `SubqueryExecCache::uncorrelated_results`.
struct CachedSubqueryResult {
  bool exists = false;
  Value scalar_value = Value::Null();
  bool is_empty = true;
  bool has_null = false;
  std::unordered_set<std::string> encoded_keys;
  std::vector<Value> rhs_values;
};

// Statement-scoped cache shared across root operators and nested subqueries:
//   - `uncorrelated_results`: caches materialized outcomes of globally
//     uncorrelated subqueries (`!sub.is_correlated`) once per statement keyed
//     by `BoundSubqueryExpr::subquery_id`.
//
// Precompiled subquery physical plans live directly on
// `BoundSubqueryExpr::compiled_plan` (lowered eagerly by
// `Planner::CreatePhysicalPlan`), keeping `execution` completely decoupled from
// `Planner`.
// Per-statement uncorrelated subquery cache guarded by `mu` and bounded by
// `tracker` (`NON_SPILLABLE` bucket with `53200 out_of_memory` backpressure).
// Entries are stored as `std::shared_ptr<const CachedSubqueryResult>` so
// callers can safely read cached outcomes outside `mu` without risk of pointer
// invalidation across concurrent insertions/rehashes.
struct SubqueryExecCache {
  explicit SubqueryExecCache(RootMemoryPool* mgr = nullptr,
                             MemoryClass mem_class = MemoryClass::STANDARD);
  explicit SubqueryExecCache(std::shared_ptr<QueryMemoryPool> query_pool);
  ~SubqueryExecCache();

  SubqueryExecCache(const SubqueryExecCache&) = delete;
  SubqueryExecCache& operator=(const SubqueryExecCache&) = delete;

  mutable std::mutex mu;
  OperatorMemoryPool tracker;
  std::unordered_map<uint64_t, std::shared_ptr<const CachedSubqueryResult>>
      uncorrelated_results;
};

// Non-owning database and session service handles threaded into execution.
// Callers must keep all non-null pointed-to services alive for the duration of
// statement execution.
// (`SessionSequenceState` is defined in `function/function_context.hpp`.)
struct EngineServices {
  Catalog* catalog = nullptr;
  ColumnarManager* columnar_manager = nullptr;
  VectorIndexManager* vector_index_manager = nullptr;
  TextIndexManager* text_index_manager = nullptr;
  GraphIndexManager* graph_index_manager = nullptr;
  SpatialIndexManager* spatial_index_manager = nullptr;
  RootMemoryPool* memory_pool = nullptr;
  SpillEngine* spill_engine = nullptr;
  CooperativeScheduler* scheduler = nullptr;
  SessionRegistry* session_registry = nullptr;
  SessionActivity* activity = nullptr;
  SessionSequenceState* seq_state = nullptr;
  SessionNotifyState* notify_state = nullptr;
  CaggRefreshProvider* cagg_refresh_provider = nullptr;
  KvStore* kv_store = nullptr;
};

// Immutable per-statement configuration and session snapshots.
//
// `timezone`, `search_path`, and `spill_dir` are self-contained (`shared_ptr`
// or value) so `ExecContext` can be safely copied into suspended portals and
// parallel worker threads without dangling references if session GUCs mutate
// mid-portal.
struct QueryConfig {
  // 0-indexed array of bound parameter values (`(*params)[i]` corresponds to
  // 1-based positional SQL parameter `$(i + 1)`).
  const std::vector<Value>* params = nullptr;

  // Active transaction used when reading/writing storage and subqueries.
  Transaction* txn = nullptr;

  // Resolved immutable session timezone snapshot (`nullptr` -> UTC).
  std::shared_ptr<const TimeZoneSpec> timezone;

  // Resolved immutable session `search_path` snapshot (`nullptr` -> PG default
  // `{"$user", "public"}`; non-null pointer to an empty vector -> explicit
  // `SET search_path = ''` with zero user schemas).
  std::shared_ptr<const std::vector<std::string>> search_path;

  // Maximum milliseconds an operator may wait on a contended row lock (`0`
  // disables `lock_timeout`), enforced with SQLSTATE `55P03`.
  uint64_t lock_timeout_ms = 0;

  // Transaction-start and statement-start timestamps in UTC PostgreSQL
  // microseconds (`0` sentinel falls back to current system clock in
  // standalone unit tests).
  int64_t txn_start_pg_usecs = 0;
  int64_t stmt_start_pg_usecs = 0;

  // Active session `work_mem` byte budget, temporary spill directory
  // (`<data_dir>/tmp`), and spill compression codec (`LZ4` default, `ZSTD`
  // level 1, or `NONE`).
  //
  // `immutable_spill_dir` points to a database-lifetime `std::string` (set by
  // `Session::BuildExecContext()` to avoid per-query heap copies of
  // `Database::spill_dir()`). Standalone callers/tests continue assigning
  // temporary strings to `spill_dir`.
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  std::string spill_dir;
  const std::string* immutable_spill_dir = nullptr;
  SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4;

  [[nodiscard]] std::string_view effective_spill_dir() const noexcept {
    if (immutable_spill_dir != nullptr) {
      return *immutable_spill_dir;
    }
    return spill_dir;
  }

  // Intra-query parallelism and runtime optimization knobs.
  uint32_t max_parallel_workers = 0;
  bool enable_runtime_filter = true;
  bool enable_aqe = true;

  // HNSW vector search runtime knobs (populated from `SessionGucs` outside
  // `OptimizerConfig`).
  uint32_t hnsw_ef_search = kDefaultHnswEfSearch;
  HnswIterativeScanMode hnsw_iterative_scan =
      HnswIterativeScanMode::RELAXED_ORDER;
  uint32_t hnsw_max_scan_tuples = kDefaultHnswMaxScanTuples;
  uint64_t hnsw_catchup_timeout_ms = kDefaultHnswCatchupTimeoutMs;
  uint32_t hnsw_rerank_factor = kDefaultHnswRerankFactor;
  uint64_t bm25_catchup_timeout_ms = kDefaultBm25CatchupTimeoutMs;
  uint64_t trigram_catchup_timeout_ms = kDefaultTrigramCatchupTimeoutMs;
  uint64_t graph_sync_wait_timeout_ms = kDefaultGraphSyncWaitTimeoutMs;
  uint32_t graph_max_hops = kDefaultGraphMaxHops;
  uint64_t graph_max_visited_nodes = kDefaultGraphMaxVisitedNodes;
  uint64_t spatial_catchup_timeout_ms = kDefaultSpatialCatchupTimeoutMs;
  uint32_t spatial_knn_batch_size = kDefaultSpatialKnnBatchSize;
  double min_parallel_rows = 4096.0;
  bool enable_hashjoin = true;
  bool enable_seqscan = true;

  // Minimum table-scoped approximate storage size (bytes) at which `ANALYZE`
  // switches from exact full scan to bounded multi-bucket range sampling.
  uint64_t analyze_sampling_threshold_bytes =
      DbConfig::kDefaultAnalyzeSamplingThresholdBytes;

  // Minimum rows buffered in one `INSERT` / `COPY FROM` statement on an
  // `APPEND_ONLY` (`USING pax`) table before `AppendOnlyWriteBuffer` promotes
  // from RocksDB `S_stage` to streaming Direct-to-PAX (`0` forces immediate
  // Direct-to-PAX even for 1-row statements).
  uint64_t pax_direct_write_min_rows = kDefaultPaxDirectWriteMinRows;

  // Guardrail capping synthetic bucket generation in `time_bucket_gapfill`.
  uint64_t max_gapfill_buckets = kDefaultMaxGapfillBuckets;

  // Stage 3C `rocksql_refresh_continuous_aggregate()` & KV runtime metadata.
  bool in_explicit_txn = false;
  bool is_read_only_txn = false;
  bool is_parallel_worker = false;
  uint64_t outer_txn_id = 0;
  std::optional<bool> kv_sync_wal;
};

// Mutable per-scope / per-plan execution state shared across operators and
// nested subplans within one statement execution.
struct QueryState {
  // Correlated outer-row scope stack ordered from outermost ancestor at
  // index `0` to the immediate enclosing row at `outer_rows->back()`.
  // 1-based `BoundOuterColRefExpr::outer_depth` indexes from the back via
  // `(*outer_rows)[outer_rows->size() - outer_depth]`.
  const std::vector<std::vector<Value>>* outer_rows = nullptr;

  // Shared per-statement cache for uncorrelated subquery results; lazily
  // populated by `PipelineBuilder`.
  std::shared_ptr<SubqueryExecCache> subquery_cache;

  // Non-owning pointer to the active statement's `PipelineTelemetryTable`
  // during `EXPLAIN ANALYZE` (`nullptr` for normal execution).
  detail::PipelineTelemetryTable* telemetry = nullptr;

  // Statement-scoped materialized CTE buffers (`CTE_ANCHOR` -> `CTE_SCAN`)
  // and active recursive working tables (`RECURSIVE_UNION` ->
  // `WORK_TABLE_SCAN`), lazily initialized by `PipelineBuilder`.
  std::shared_ptr<CteExecRegistry> cte_registry;
  std::shared_ptr<WorkTableRegistry> work_table_registry;

  // Per-plan `RuntimeFilterRegistry` freshly allocated per `PipelineBuilder`
  // invocation so nested subplans never collide on `filter_id = 0, 1, ...`.
  std::shared_ptr<RuntimeFilterRegistry> runtime_filters;

  // Per-query hierarchical memory pool constructed in
  // `PipelineBuilder::BuildExecutor()` starting at `OLTP_SHIELDED` and
  // atomically reparented to `STANDARD` on runtime MLFQ demotion.
  std::shared_ptr<QueryMemoryPool> query_memory_pool;

  // Per-query runtime workload budget tracking cumulative scanned rows, CPU
  // time, and spill signals across operators, parallel helpers, nested
  // subqueries/CTEs, and suspended streaming portals.
  std::shared_ptr<QueryExecutionBudget> workload_budget;

  // Statement-scoped native graph query provider and pinned `GraphReadView` /
  // RYOW cache. Lazily created once per root statement in
  // `PipelineBuilder` when a plan invokes graph built-ins and inherited across
  // `LATERAL` `DependentJoinOp` outer rows and nested subplans.
  std::shared_ptr<GraphQueryProvider> graph_provider;
};

// Narrow runtime callbacks injected by `Server` / `Session` so execution
// operators can invoke server-layer lifecycle hooks (such as Stage 1C
// on-demand auto-interval partition creation) without violating the
// `execution -> server/ddl` compile firewall.
struct ExecCallbacks {
  // Zero-allocation function-pointer callback for Stage 1C on-demand
  // auto-interval partition creation: resolves or creates a child partition
  // for `(parent_table_id, key_values, caller_txn)`, adopting it into
  // `caller_txn` (`ROW_EXCLUSIVE` MDL + RYOW overlay) before returning the
  // destination child `table_id`.
  //
  // Using a plain function pointer + opaque `void* ctx` avoids libc++'s
  // 24-byte `std::function` SBO heap allocation on every SQL query (including
  // read-only `SELECT`s) while remaining trivially copyable across suspended
  // portals and parallel worker threads (capturing only database-lifetime
  // handles, never `Session*`).
  using EnsureAutoPartitionFn = Result<uint32_t> (*)(
      void* ctx, uint32_t parent_table_id, std::span<const Value> key_vals,
      Transaction* caller_txn, uint32_t session_pid, uint64_t lock_timeout_ms,
      SessionActivity* activity);

  EnsureAutoPartitionFn ensure_auto_partition_fn = nullptr;
  void* ensure_auto_partition_ctx = nullptr;
  uint32_t ensure_auto_partition_session_pid = 0;

  [[nodiscard]] bool HasEnsureAutoPartition() const noexcept {
    return ensure_auto_partition_fn != nullptr;
  }

  [[nodiscard]] Result<uint32_t> EnsureAutoPartition(
      uint32_t parent_table_id, std::span<const Value> key_vals,
      Transaction* caller_txn, uint64_t lock_timeout_ms,
      SessionActivity* activity) const {
    return ensure_auto_partition_fn(
        ensure_auto_partition_ctx, parent_table_id, key_vals, caller_txn,
        ensure_auto_partition_session_pid, lock_timeout_ms, activity);
  }
};

// Per-execution runtime state threaded into `PipelineBuilder`, physical
// operators, and `ExpressionExecutor::{Evaluate, Select}`.
//
// Lifetime: `PipelineExecutor` / `Pipeline` retains a shared effective copy of
// `ExecContext` for the duration of execution so raw pointers to it held by
// operators remain valid across the entire statement. Callers must still keep
// `*config.params` (and `*state.outer_rows` if supplied directly) alive during
// `Execute()`.
struct ExecContext {
  EngineServices services;
  QueryConfig config;
  QueryState state;
  ExecCallbacks callbacks;

  // Concise factory for parameterized unit tests.
  [[nodiscard]] static ExecContext WithParams(
      const std::vector<Value>* params) noexcept {
    ExecContext ctx;
    ctx.config.params = params;
    return ctx;
  }

  // Checks whether the active statement has been user-cancelled (`57014`),
  // exceeded `statement_timeout` (`57014`), or been terminated (`57P01`).
  // Performs ONLY lock-free atomic loads (zero syscalls) when
  // `statement_timeout == 0` or `services.activity == nullptr`.
  [[nodiscard]] Status CheckCancelled() const noexcept {
    return (services.activity != nullptr) ? services.activity->CheckCancelled()
                                          : Status::Ok();
  }

  // Returns the active `const TimeZoneSpec*` (never null; defaults to UTC).
  [[nodiscard]] const TimeZoneSpec* TimeZone() const noexcept {
    return (config.timezone != nullptr) ? config.timezone.get()
                                        : UtcTimeZone().get();
  }

  // Returns an explicit zero-TLS `CatalogView` bound to `services.catalog`,
  // `config.txn`, and `config.search_path` (preserving an explicitly empty
  // `SET search_path = ''` vector distinct from omitted/null `search_path`).
  [[nodiscard]] rocksql::CatalogView CatalogView() const noexcept {
    const std::span<const std::string> sp =
        (config.search_path != nullptr)
            ? std::span<const std::string>(*config.search_path)
            : CatalogReadContext::DefaultSearchPath();
    return rocksql::CatalogView(services.catalog, config.txn, sp);
  }

  // Projects this `ExecContext` into a lightweight execution-free
  // `FunctionContext` view for built-in scalar and table-valued evaluators.
  [[nodiscard]] FunctionContext AsFunctionContext() const noexcept {
    FunctionContext fctx;
    fctx.catalog = services.catalog;
    fctx.txn = config.txn;
    fctx.timezone =
        (config.timezone != nullptr) ? config.timezone.get() : nullptr;
    fctx.search_path =
        (config.search_path != nullptr) ? config.search_path.get() : nullptr;
    fctx.seq_state = services.seq_state;
    fctx.notify_state = services.notify_state;
    fctx.activity = services.activity;
    fctx.session_registry = services.session_registry;
    fctx.txn_start_pg_usecs = config.txn_start_pg_usecs;
    fctx.stmt_start_pg_usecs = config.stmt_start_pg_usecs;
    fctx.graph_provider = state.graph_provider.get();
    fctx.cagg_refresh_provider = services.cagg_refresh_provider;
    fctx.kv_store = services.kv_store;
    fctx.kv_sync_wal = config.kv_sync_wal;
    fctx.in_explicit_txn = config.in_explicit_txn;
    fctx.is_read_only_txn = config.is_read_only_txn;
    fctx.is_parallel_worker = config.is_parallel_worker;
    fctx.outer_txn_id = config.outer_txn_id;
    return fctx;
  }

  // Returns the current runtime MLFQ workload tier (defaults to `L0_OLTP`).
  [[nodiscard]] WorkloadTier CurrentWorkloadTier() const noexcept {
    return (state.workload_budget != nullptr) ? state.workload_budget->tier()
                                              : WorkloadTier::L0_OLTP;
  }

  // Returns `true` once runtime execution cost has demoted this query out of
  // `L0_OLTP` into `L1_INTERACTIVE` or `L2_OLAP`.
  [[nodiscard]] bool IsWorkloadDemoted() const noexcept {
    return state.workload_budget != nullptr &&
           state.workload_budget->IsDemoted();
  }

  // Returns `MemoryClass::OLTP_SHIELDED` or `MemoryClass::STANDARD`.
  [[nodiscard]] MemoryClass MemoryClassForQuery() const noexcept {
    if (state.query_memory_pool != nullptr) {
      return state.query_memory_pool->mem_class();
    }
    if (state.workload_budget != nullptr) {
      return state.workload_budget->IsDemoted() ? MemoryClass::STANDARD
                                                : MemoryClass::OLTP_SHIELDED;
    }
    return MemoryClass::STANDARD;
  }
};

// Maps an `ExecContext` pointer to the corresponding `MemoryClass` for
// operator pool construction.
[[nodiscard]] inline MemoryClass ExecMemoryClass(
    const ExecContext* ctx) noexcept {
  return (ctx != nullptr) ? ctx->MemoryClassForQuery() : MemoryClass::STANDARD;
}

// Constructs an `OperatorMemoryPool` bound to `ctx->state.query_memory_pool`
// when available (preserving dynamic reparenting and per-query tracking),
// falling back to `ctx->services.memory_pool` for standalone unit tests.
[[nodiscard]] inline OperatorMemoryPool MakeOperatorPool(
    const ExecContext* ctx, uint64_t work_mem_bytes = 0,
    bool is_spillable = true,
    std::shared_ptr<SpillableStageGroup> stage_group = nullptr) noexcept {
  if (ctx != nullptr && ctx->state.query_memory_pool != nullptr &&
      (ctx->services.memory_pool == nullptr ||
       ctx->state.query_memory_pool->root() == ctx->services.memory_pool)) {
    return OperatorMemoryPool(ctx->state.query_memory_pool, work_mem_bytes,
                              is_spillable, std::move(stage_group));
  }
  return OperatorMemoryPool(
      (ctx != nullptr) ? ctx->services.memory_pool : nullptr, work_mem_bytes,
      is_spillable, ExecMemoryClass(ctx), std::move(stage_group));
}

}  // namespace rocksql
