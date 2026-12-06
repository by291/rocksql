#pragma once

// =============================================================================
// execution/exec_context.hpp — Per-Execution Runtime Context & Subquery Cache
// =============================================================================
//
// Carries execution-scoped runtime state down through `PipelineBuilder`,
// physical operators, and `ExpressionExecutor`:
//   - Positional query parameters `$1..$n` (`params`)
//   - Active statement `Transaction*` and `Catalog*` snapshot for subqueries
//   - Correlated enclosing-query row stack (`outer_rows`)
//   - Shared per-statement uncorrelated subquery result cache
//     (`subquery_cache`)
//
// `ExecContext` intentionally remains an aggregate with `params` first so
// parameterized unit tests and simple callers can brace-initialize `{&params}`
// or pass `nullptr` with zero allocation overhead.
// =============================================================================

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/config.hpp"
#include "common/io/temp_block_manager.hpp"
#include "common/session_activity.hpp"
#include "common/value.hpp"
#include "execution/memory_manager.hpp"

namespace rocksql {

class Catalog;
class MemoryManager;
class OlapAdmissionGate;
class ParallelExecutor;
class Transaction;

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
  explicit SubqueryExecCache(
      MemoryManager* mgr = nullptr,
      MemoryClass mem_class = MemoryClass::STANDARD);
  ~SubqueryExecCache();

  SubqueryExecCache(const SubqueryExecCache&) = delete;
  SubqueryExecCache& operator=(const SubqueryExecCache&) = delete;

  mutable std::mutex mu;
  MemoryTracker tracker;
  std::unordered_map<uint64_t, std::shared_ptr<const CachedSubqueryResult>>
      uncorrelated_results;
};

// Per-session sequence state backing PostgreSQL `currval()` and `lastval()`.
//
// Lifetime & Semantics:
//   - Owned by `Session` and persists across transaction boundaries (including
//     `COMMIT` and `ROLLBACK`) for the entire lifetime of the connection.
//   - Isolated per session so concurrent sessions calling `nextval()` on the
//     same sequence observe their own last-returned values in `currval()` and
//     `lastval()`.
struct SessionSequenceState {
  // Maps `seq_id` -> most recent value returned by `nextval()` / `setval()`
  // in this session.
  std::unordered_map<uint32_t, int64_t> last_values;

  // Most recent value returned by `nextval()` / `setval()` for ANY sequence in
  // this session (`std::nullopt` until the first sequence call -> `55000`).
  std::optional<int64_t> last_val;
};

// Per-execution runtime state threaded into `PipelineBuilder`, physical
// operators, and `ExpressionExecutor::{Evaluate, Select}`.
//
// Lifetime: `PipelineExecutor` / `Pipeline` retains a shared effective copy of
// `ExecContext` for the duration of execution so raw pointers to it held by
// operators remain valid across the entire statement. Callers must still keep
// `*params` (and `*outer_rows` if supplied directly) alive during `Execute()`.
struct ExecContext {
  // 0-indexed array of bound parameter values (`(*params)[i]` corresponds to
  // 1-based positional SQL parameter `$(i + 1)`).
  const std::vector<Value>* params = nullptr;

  // Active transaction and catalog snapshot used when executing subqueries.
  Transaction* txn = nullptr;
  Catalog* catalog = nullptr;

  // Correlated outer-row scope stack ordered from outermost ancestor at
  // index `0` to the immediate enclosing row at `outer_rows->back()`.
  // 1-based `BoundOuterColRefExpr::outer_depth` indexes from the back via
  // `(*outer_rows)[outer_rows->size() - outer_depth]`.
  const std::vector<std::vector<Value>>* outer_rows = nullptr;

  // Shared per-statement cache for uncorrelated subquery results; lazily
  // populated by `PipelineBuilder`.
  std::shared_ptr<SubqueryExecCache> subquery_cache;

  // Non-owning pointer to the owning session's cooperative cancellation,
  // statement deadline, and wakeup state (`nullptr` in standalone unit tests).
  SessionActivity* activity = nullptr;

  // Non-owning pointer to the owning `Database`'s live session registry
  // (`nullptr` in standalone unit tests without a `Database`).
  SessionRegistry* session_registry = nullptr;

  // Maximum milliseconds an operator may wait on a contended row lock (`0`
  // disables `lock_timeout`), propagated from `Session`'s `lock_timeout` GUC
  // and enforced by `LockManager::Acquire` with SQLSTATE `55P03`.
  uint64_t lock_timeout_ms = 0;

  // Non-owning pointer to the active statement's `PipelineTelemetryTable`
  // during `EXPLAIN ANALYZE` (`nullptr` for normal execution). Propagated into
  // nested `InitPlan` / `SubPlan` executions so their `actual_rows`,
  // `elapsed_ms`, and `loops` accumulate directly into the root report.
  detail::PipelineTelemetryTable* telemetry = nullptr;

  // Non-owning pointer to the owning `Session`'s `SessionSequenceState` for
  // `nextval` / `currval` / `setval` / `lastval` (`nullptr` in standalone unit
  // tests that do not execute sequence functions).
  SessionSequenceState* seq_state = nullptr;

  // Transaction-start and statement-start timestamps in UTC PostgreSQL
  // microseconds (`0` sentinel falls back to current system clock in
  // standalone unit tests). Backs `now()` / `current_timestamp` /
  // `transaction_timestamp()` and `statement_timestamp()`.
  int64_t txn_start_pg_usecs = 0;
  int64_t stmt_start_pg_usecs = 0;

  // Instance-wide query memory manager (`nullptr` in standalone unit tests),
  // active session `work_mem` byte budget, and temporary spill directory
  // (`<data_dir>/tmp`, empty disables spilling in standalone unit tests).
  MemoryManager* memory_manager = nullptr;
  TempBlockManager* temp_block_manager = nullptr;
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  std::string spill_dir;

  // Statement-scoped materialized CTE buffers (`CTE_ANCHOR` -> `CTE_SCAN`)
  // and active recursive working tables (`RECURSIVE_UNION` ->
  // `WORK_TABLE_SCAN`), lazily initialized by `PipelineBuilder`.
  std::shared_ptr<CteExecRegistry> cte_registry;
  std::shared_ptr<WorkTableRegistry> work_table_registry;

  // Intra-query morsel-driven parallel worker pool (`nullptr` in standalone
  // unit tests without a `Database`), session `max_parallel_workers_per_gather`
  // GUC (0 disables parallelism), `enable_runtime_filter` GUC, and per-plan
  // `RuntimeFilterRegistry` (always freshly allocated per `PipelineBuilder`
  // invocation so nested `InitPlan`/`SubPlan`/`DependentJoin`/`RecursiveUnion`
  // executions never collide on `filter_id = 0, 1, ...`).
  ParallelExecutor* parallel_executor = nullptr;
  uint32_t max_parallel_workers = 0;
  bool enable_runtime_filter = true;
  bool enable_aqe = true;
  SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4;
  double min_parallel_rows = 4096.0;
  bool enable_hashjoin = true;
  bool enable_seqscan = true;
  std::shared_ptr<RuntimeFilterRegistry> runtime_filters;

  // HTAP analytical concurrency gate (`nullptr` in standalone unit tests) and
  // re-entrancy / workload isolation markers:
  //   - `olap_slot_acquired`: set while this query holds an `OlapAdmissionGate`
  //     slot so nested subqueries/CTEs/parallel workers never self-deadlock.
  //   - `inside_olap_query`: monotonic flag set at `PipelineBuilder` startup
  //     whenever this plan or any enclosing root plan is classified as Heavy
  //     OLAP (even when `olap_gate == nullptr` in unit tests).
  //   - `is_oltp_shielded`: true iff this execution is a light non-OLAP query
  //     eligible for `MemoryClass::OLTP_SHIELDED` small-operator RAM protection.
  OlapAdmissionGate* olap_gate = nullptr;
  bool olap_slot_acquired = false;
  bool inside_olap_query = false;
  bool is_oltp_shielded = false;

  // Checks whether the active statement has been user-cancelled (`57014`),
  // exceeded `statement_timeout` (`57014`), or been terminated (`57P01`).
  // Performs ONLY lock-free atomic loads (zero syscalls) when
  // `statement_timeout == 0` or `activity == nullptr`.
  [[nodiscard]] Status CheckCancelled() const noexcept {
    return (activity != nullptr) ? activity->CheckCancelled() : Status::Ok();
  }
};

// Maps an `ExecContext` pointer to the corresponding `MemoryClass` for
// spillable operator `MemoryTracker` construction.
[[nodiscard]] inline MemoryClass ExecMemoryClass(
    const ExecContext* ctx) noexcept {
  return (ctx != nullptr && ctx->is_oltp_shielded)
             ? MemoryClass::OLTP_SHIELDED
             : MemoryClass::STANDARD;
}

}  // namespace rocksql
