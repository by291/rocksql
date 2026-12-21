#pragma once

// =============================================================================
// function/function_context.hpp — Execution-Free Built-In Function Context
// =============================================================================
//
// Lightweight runtime context passed into built-in scalar and table-valued
// function evaluators (`ScalarFuncEvalFn`, `TableFuncInitFn`), carrying ONLY
// the read/write session and catalog services that SQL functions actually need:
//   - `Catalog*`, `Transaction*`, and `search_path` (for `pg_catalog.*` and
//     sequence functions)
//   - `SessionSequenceState*` (per-session `currval()` / `lastval()` state)
//   - `TimeZoneSpec*` and statement/transaction timestamps (for `now()`,
//     `current_date`, `date_trunc`, `timezone`, etc.)
//   - `SessionActivity*` and `SessionRegistry*` (for `pg_backend_pid()`,
//     `pg_sleep()`, `pg_cancel_backend()`, `pg_terminate_backend()`)
//
// Layer Isolation:
//   - Depends ONLY on `common/` and `catalog/` (with `Transaction` forward-
//     declared so `txn/txn.hpp` fan-in stays minimal).
//   - Strictly FREE of `execution/`, `planner/`, `optimizer/`, `binder/`, and
//     `parser/` headers.
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/timezone.hpp"

namespace rocksql {

class CaggRefreshProvider;
class Catalog;
class GraphQueryProvider;
class KvStore;
class OperatorMemoryPool;
class SessionNotifyState;
class Transaction;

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

// Non-owning runtime service view supplied to built-in SQL function evaluators.
// Constructed cheaply on the stack via `ExecContext::AsFunctionContext()` (or
// default-constructed in standalone unit tests with all pointers null).
struct FunctionContext {
  // Catalog and transaction handles for metadata & sequence functions.
  Catalog* catalog = nullptr;
  Transaction* txn = nullptr;

  // Active session timezone (`nullptr` -> UTC via `UtcTimeZone()`).
  const TimeZoneSpec* timezone = nullptr;

  // Active session `search_path` snapshot (`nullptr` -> default
  // `{"$user", "public"}`; non-null pointer to an empty vector -> explicit
  // `SET search_path = ''`).
  const std::vector<std::string>* search_path = nullptr;

  // Session-scoped sequence, cancellation, notification, and backend-control
  // services.
  SessionSequenceState* seq_state = nullptr;
  SessionNotifyState* notify_state = nullptr;
  SessionActivity* activity = nullptr;
  SessionRegistry* session_registry = nullptr;

  // Transaction-start and statement-start timestamps in UTC PostgreSQL
  // microseconds (`0` falls back to current system clock in unit tests).
  int64_t txn_start_pg_usecs = 0;
  int64_t stmt_start_pg_usecs = 0;

  // Optional per-operator memory pool owned by `PhysicalTableFuncSource`
  // (declared strictly before `TableFuncState` so child reservations release
  // while the pool is still alive).
  OperatorMemoryPool* operator_pool = nullptr;

  // Optional 0/1 output column projection mask threaded into
  // `TableFunction::init` (`empty()` means all output columns are needed).
  std::span<const uint8_t> projected_columns;

  // Statement-scoped native graph query provider (owned by
  // `ExecContext::QueryState::graph_provider`; non-owning here so
  // `src/function/` stays isolated from `src/graph_index/` & `src/execution/`).
  GraphQueryProvider* graph_provider = nullptr;

  // Database-owned Continuous Aggregate window-refresh provider (non-owning;
  // powers `rocksql_refresh_continuous_aggregate(...)` without pulling
  // `server/` or `txn/txn.hpp` into `src/function/`).
  CaggRefreshProvider* cagg_refresh_provider = nullptr;

  // Database-owned low-latency KV store (non-owning; powers `rocksql_kv_*`
  // scalar and streaming TVF built-ins; forward-declared so `storage/`
  // headers such as `rocks_engine.hpp` never leak into `execution/`).
  KvStore* kv_store = nullptr;
  std::optional<bool> kv_sync_wal;
  bool in_explicit_txn = false;
  bool is_read_only_txn = false;
  bool is_parallel_worker = false;
  uint64_t outer_txn_id = 0;

  // Non-owning zero-lock per-expression / per-operator compiled JSONPath
  // cache (owned by `ExpressionState::jsonpath_cache` or
  // `PhysicalTableFuncSource::jsonpath_cache_`).
  jsonpath::JsonPathCompileCache* jsonpath_cache = nullptr;

  // Non-owning zero-lock 2-slot per-expression prepared GEOS geometry cache
  // (owned by `ExpressionState::prepared_geom_cache`).
  geometry_geos::PreparedGeometryCache* prepared_geom_cache = nullptr;

  // Returns the active `const TimeZoneSpec*` (never null; defaults to UTC).
  [[nodiscard]] const TimeZoneSpec* TimeZone() const noexcept {
    return (timezone != nullptr) ? timezone : UtcTimeZone().get();
  }

  // Returns an explicit zero-TLS `CatalogView` bound to `catalog`, `txn`, and
  // `search_path`.
  [[nodiscard]] rocksql::CatalogView CatalogView() const noexcept {
    const std::span<const std::string> sp =
        (search_path != nullptr) ? std::span<const std::string>(*search_path)
                                 : CatalogReadContext::DefaultSearchPath();
    return rocksql::CatalogView(catalog, txn, sp);
  }

  // Checks whether the active statement has been user-cancelled (`57014`),
  // exceeded `statement_timeout` (`57014`), or been terminated (`57P01`).
  [[nodiscard]] Status CheckCancelled() const noexcept {
    return (activity != nullptr) ? activity->CheckCancelled() : Status::Ok();
  }
};

}  // namespace rocksql
