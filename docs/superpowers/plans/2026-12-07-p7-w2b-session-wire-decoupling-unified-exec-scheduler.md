# Phase 7 Wave 2b Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete Wave 2 by making `Session` 100% protocol-agnostic (moving all PG wire framing and `Bind` decoding to `src/server/wire/`), unifying statement/portal execution onto moveable `TxnStatementScope` + single `DataChunk` streaming (`ResultBatchSink`), and consolidating all concurrency sizing and background maintenance under `Database`'s `ResourceScheduler`.

**Architecture:** `Session` streams zero-copy `DataChunk` slices into a protocol-agnostic `ResultBatchSink` (`PgWireBatchSink` in `src/server/wire/` encodes `PacketBuffer` inside `WorkerPool` tasks preserving H6.2 single-hop OLTP latency; `RowMaterializingSink` serves embedded `ExecutePortal`), while `BindWithDecoder` lets `PgConnection` run `wire_detail::DecodeBindParams` inside a single `WorkerPool` hop. Moveable `TxnStatementScope` unifies all 6 transaction/MDL/SafeSnapshot lifecycles, and `ConcurrencyPolicy` + `ResourceScheduler` unify `ParallelExecutor`, `OlapAdmissionGate`, `GcLoop`, `AutoAnalyzeLoop`, and lazy `WorkerPool` creation (with `WorkerPool` relocated out of `src/server/wire/`).

**Tech Stack:** C++20, CMake/Ninja (`default`, `asan-ubsan`, `tsan`), Asio, GoogleTest, pytest (`e2e_pytest`), Python 3 (`scripts/check_layer_deps.py`).

**Spec:** [2026-12-07-p7-w2b-session-wire-decoupling-unified-exec-scheduler-design.md](../specs/2026-12-07-p7-w2b-session-wire-decoupling-unified-exec-scheduler-design.md)

## Global Constraints
- Zero compiler/linker warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Logical blank lines separating logical blocks and detailed file banners + inline comments across all new/modified files.
- Preserve Phase 6.2 H6.2 single-hop OLTP latency (`ExecuteSimpleQueryFirstStep`, single-hop `BindWithDecoder`), zero `Value` boxing (`AppendDataChunkRows`), deferred `RowDescription` ('T') until batch #1 succeeds, and zero wire-formatting CPU on `io_thread_`.
- Preserve `AsioServerTest` pre-`Start()` all-zero `GetWorkerPoolStats()` invariant (eager-start `WorkerPool` lazily created in `PgServer::Start()`, zero threads spawned in embedded `Database::Open()`).
- Preserve TSan startup/teardown order (`spdlog::info("database_opened ...")` strictly before `StartMaintenance()`; `ResourceScheduler::Stop()` strictly before `catalog_`/`txn_manager_`/`engine_` destruction; `OlapAdmissionGuard` & `StreamingQueryState` destroyed before `AbortForTermination()`).
- Clean subsystem-scoped conventional commits (`feat(...)`, `refactor(...)`, `fix(...)`, `chore(...)`, `docs: ...`).

## Review Focus
1. **Deferred `'T'` & `PortalSuspended` vs `CommandComplete` exact boundary**: `SELECT 1/0` must emit `'E'` without `'T'`; exact `max_rows` EOF boundary must peek 1 row ahead and emit `'C'` (not `'s'` followed by empty `'C'`).
2. **`Bind` `result_formats` arity check (`08P01`) & `FAILED_TXN` parity**: `BindWithDecoder` must pass `result_column_count = stmt.columns.size()` so `DecodeBindParams` still rejects malformed `result_formats` with `08P01` and preserves unnamed-portal cleanup + `FailInTxn` semantics.
3. **`TxnStatementScope` `DEFERRABLE` & `ADMIN_SHUTDOWN` ordering**: `SERIALIZABLE READ ONLY DEFERRABLE` must run `EnsureSafeSnapshot()` strictly before acquiring MDL; `StreamingQueryState` must destroy `executor` (`TxnIterator`s) strictly before `TxnStatementScope` commits/aborts; `ADMIN_SHUTDOWN` must never UAF `Portal`/`SimpleQueryStream` fields after `AbortForTermination()`.
4. **`Portal` `DataChunk`-only materialization & `MemoryTracker` lifecycle**: `SHOW`, `EXPLAIN`, and materialized suspended portals must release `materialized_tracker` cleanly at EOF, on error, on re-bind, and on `ClosePortal`/`~Portal` (`MemoryManager::CurrentBytes() == 0`).
5. **`ResourceScheduler` / `WorkerPool` teardown & `UINT32_MAX` sizing**: `ConcurrencyPolicy::Resolve` must clamp `core * 8` against `UINT32_MAX`; `~Database()` must join both maintenance threads + set `gc_cancel_requested_` before tearing down RocksDB/Catalog.

---

### Task 1: Relocate `WorkerPool`, Split `IsHeavyOlapPlan`, and Add `ConcurrencyPolicy` + `ResourceScheduler`

**Files:**
- Move: `src/server/wire/worker_pool.{hpp,cpp}` -> `src/server/worker_pool.{hpp,cpp}`
- Create: `src/execution/olap_plan_classifier.{hpp,cpp}`, `src/server/concurrency_policy.hpp`, `src/server/resource_scheduler.{hpp,cpp}`
- Modify: `src/execution/olap_admission_gate.hpp`, `src/server/database.{hpp,cpp}`, `src/server/wire/pg_server.cpp`, `src/server/wire/pg_connection.{hpp,cpp}`, `src/server/session_streaming.cpp`, `src/server/session_extended.cpp`, `src/execution/pipeline.cpp`, `CMakeLists.txt`
- Test: `tests/unit/worker_pool_test.cpp`, `tests/unit/asio_server_test.cpp` (add `ConcurrencyPolicy` & `ResourceScheduler` unit tests)

**Interfaces:**
- Produces:
  - `ConcurrencyPolicy::Resolve(const DbConfig& cfg, uint32_t hw_threads = 0, uint32_t worker_threads_override = 0, uint32_t max_worker_threads_override = 0) noexcept -> ConcurrencyPolicy`
  - `ResourceScheduler` (`parallel_executor()`, `olap_gate()`, `policy()`, `CreateWorkerPool(override_core, override_max)`, `StartMaintenance(gc_fn, auto_analyze_fn)`, `RunGcNow()`, `RunAutoAnalyzeNow()`, `Stop()`, `gc_cancel_flag()`, `GetSnapshot()`)
  - `IsHeavyOlapPlan(const PhysicalPlanNode&) noexcept -> bool` in `src/execution/olap_plan_classifier.hpp`

- [ ] **Step 1: Relocate `WorkerPool` to `src/server/worker_pool.{hpp,cpp}` & split `IsHeavyOlapPlan` to `src/execution/olap_plan_classifier.{hpp,cpp}`**
  - Update all `#include "server/wire/worker_pool.hpp"` to `#include "server/worker_pool.hpp"`.
  - Remove `#include "binder/bound_expr.hpp"` and `#include "planner/physical_plan.hpp"` from `src/execution/olap_admission_gate.hpp`; move `IsHeavyOlapPlan` to `olap_plan_classifier.{hpp,cpp}` and update its call sites.
- [ ] **Step 2: Implement `ConcurrencyPolicy` and `ResourceScheduler` and wire into `Database` and `PgServer`**
  - Replace all 3 duplicated sizing formulas (`worker_pool.cpp`, `pg_server.cpp`, `database.cpp`) with `ConcurrencyPolicy::Resolve`.
  - Move `parallel_executor_`, `olap_gate_`, `gc_thread_`, and `auto_analyze_thread_` management out of `Database` into `ResourceScheduler`, preserving exact TSan startup (`spdlog::info("database_opened ...")` before `StartMaintenance`) and teardown order (`Stop()` first in `~Database()`).
  - Update `PgServer::Start()` to lazily construct `worker_pool_` via `db_->resource_scheduler()->CreateWorkerPool(config_.worker_threads, config_.max_worker_threads)` (leaving `worker_pool_` null before `Start()` and after `Stop()`).
- [ ] **Step 3: Add unit tests for `ConcurrencyPolicy::Resolve` (overflow clamp, overrides, OLAP derivation) and `ResourceScheduler` lifecycle**
- [ ] **Step 4: Build & verify Task 1**
  - `cmake --build --preset default -j8` (0 warnings)
  - `ctest --preset default -R 'WorkerPoolTest|AsioServerTest|AutoAnalyze|MvccGcTest|Phase6_1|Phase6_3' --output-on-failure -j4` (100% PASS)
- [ ] **Step 5: Commit Task 1**
  - `git commit -m "refactor(server): unify ConcurrencyPolicy, ResourceScheduler, and relocate WorkerPool"`

---

### Task 2: Retire `QueryResultSink::cached_rows_` & Unify `BuildExecContext` + Moveable `TxnStatementScope`

**Files:**
- Create: `src/server/txn_statement_scope.{hpp,cpp}`
- Modify: `src/execution/operator_base.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/server/session.{hpp,cpp}`, `src/server/session_internal.hpp`, `src/server/session_streaming.cpp`, `src/server/session_utility.cpp`, `CMakeLists.txt`
- Test: update 8 unit test files (`phase5_1a_exec_hardening_test.cpp`, `agg_sort_limit_test.cpp`, `phase5_5a_test.cpp`, `embedded_core_test.cpp`, `compact_agg_join_test.cpp`, `phase4_4a_physical_opt_test.cpp`, `phase5_4b_test.cpp`, `agg_table_registry_test.cpp`) from `rows()`/`result_rows()` to `TakeRows()`/`TakeResultRows()`

**Interfaces:**
- Produces:
  - `Session::BuildExecContext(const ExecContext* base_ctx = nullptr, bool allow_parallel = true) noexcept -> ExecContext`
  - `TxnStatementScope` (moveable RAII scope with `BeginIdleAutocommit`, `BeginInTxn`, `Commit()`, `Abort(bool fail_in_txn)`, `txn()`, `is_idle_autocommit()`)
  - `session_detail::FormatPlanCommandTag(const PhysicalPlanNode&, BoundStmtKind, uint64_t rows_affected, uint64_t row_count) -> std::string`

- [ ] **Step 1: Delete `QueryResultSink::cached_rows_` / `rows()` / `PipelineExecutor::result_rows()` and update the 8 test files**
- [ ] **Step 2: Implement `Session::BuildExecContext`, `FormatPlanCommandTag`, and moveable `TxnStatementScope`**
  - Wire `TxnStatementScope` across `ExecuteInIdleState`, `ExecuteInActiveTxnState`, `OpenStreamingQuery`, `FinishStreamingState`, `AbortStreamingState`, and `ExecuteDdl`.
  - Declare `TxnStatementScope scope` strictly BEFORE `std::unique_ptr<PipelineExecutor> executor` in `Session::StreamingQueryState`.
- [ ] **Step 3: Build & verify Task 2**
  - `cmake --build --preset default -j8` (0 warnings)
  - `ctest --preset default -R 'TxnSavepointReadOnlyTest|SerializableSsi|SessionTimeoutsActivityTest|StreamingPortalTest|TransactionalDdlTest|Phase5_5a|Phase6_2|Phase6_3' --output-on-failure -j4` (100% PASS)
- [ ] **Step 4: Commit Task 2**
  - `git commit -m "refactor(server,execution): unify TxnStatementScope, BuildExecContext, and retire QueryResultSink::cached_rows_"`

---

### Task 3: Protocol-Agnostic `ResultBatchSink` Streaming, `DataChunk`-Only `Portal` & `PgConnection` Consolidation

**Files:**
- Modify: `src/server/session.hpp`, `src/server/session_internal.hpp`, `src/server/session.cpp`, `src/server/session_streaming.cpp`, `src/server/session_extended.cpp`, `src/server/session_utility.cpp`, `src/server/wire/wire_codec.{hpp,cpp}`, `src/server/wire/pg_connection.cpp`
- Test: update 6 wire-streaming test files (`phase6_2_test.cpp`, `streaming_portal_test.cpp`, `phase5_5a_test.cpp`, `phase5_5a_integration_test.cpp`, `phase6_1_test.cpp`, `phase6_1_integration_test.cpp`) + add `PgWireBatchSink` boundary & `DataChunk`-only `Portal` tests

**Interfaces:**
- Produces:
  - `StreamBatchStatus`, `ResultBatchSink` (`src/server/session.hpp`)
  - `Session::ExecuteSimpleQueryFirstStep(std::string_view sql, ResultBatchSink& sink)`, `Session::FetchNextSimpleBatch(ResultBatchSink& sink)`, `Session::ExecutePortalBatch(portal, max_rows, is_first_batch, rows_fetched, sink)`
  - `wire_detail::PgWireBatchSink` (`src/server/wire/wire_codec.{hpp,cpp}`, `kWireStreamBatchMaxRows = 4096`, `kWireStreamBatchTargetBytes = 64 KiB`)

- [ ] **Step 1: Add `StreamBatchStatus` & `ResultBatchSink` to `session.hpp` and `PgWireBatchSink` to `wire_codec.{hpp,cpp}`**
- [ ] **Step 2: Unify all 4 streaming/portal pull loops onto `PullStreamingBatch` + `ExecutePortalWithSink` and make `Portal` 100% `DataChunk`-only**
  - Convert `SHOW`/`EXPLAIN` non-streaming portal results to `DataChunk`s so `Portal` eliminates dual `chunks` vs `rows` branches and `row_cursor`.
  - Delete `WireStreamBatch`, `FetchNextSimpleWireBatch`, `FetchPortalWireBatch`, and remove `#include "server/wire/wire_codec.hpp"` from `src/server/session_streaming.cpp`.
- [ ] **Step 3: Collapse `PgConnection::Handle(SimpleQueryMsg)` duplicated loops and 4x error exits in `pg_connection.cpp`**
  - Keep single-hop `ExecuteSimpleQueryFirstStep` + `PgWireBatchSink` inside `RunOnWorkerPool` and deferred `'T'` on error.
- [ ] **Step 4: Migrate the 6 streaming test files and add `PgWireBatchSink` / `DataChunk`-only `Portal` assertions**
- [ ] **Step 5: Build & verify Task 3**
  - `cmake --build --preset default -j8` (0 warnings)
  - `ctest --preset default -R 'StreamingPortalTest|PgWireTest|ExtendedWireTest|AsioServerTest|Phase5_5a|Phase6_1|Phase6_2' --output-on-failure -j4` (100% PASS)
- [ ] **Step 6: Commit Task 3**
  - `git commit -m "refactor(server,wire): decouple Session streaming via ResultBatchSink and collapse PgConnection loops"`

---

### Task 4: Move PG Wire `Bind` Parameter Decoding to `wire_codec` & Zero Wire Coupling in `Session`

**Files:**
- Modify: `src/server/wire/wire_codec.{hpp,cpp}`, `src/server/wire/pg_connection.cpp`, `src/server/session.hpp`, `src/server/session_extended.cpp`
- Test: update `Session::Bind` test call sites to `BindText` / `BindValues` and update the 2 binary-format unit tests (`extended_wire_test.cpp`, `extended_types_functions_test.cpp`) to exercise `wire_detail::DecodeBindParams` + `BindWithDecoder`

**Interfaces:**
- Produces:
  - `wire_detail::DecodeBindParams(std::span<const LogicalType> param_types, size_t result_column_count, const std::vector<int16_t>& param_formats, const std::vector<std::optional<std::string>>& param_values, const std::vector<int16_t>& result_formats) -> Result<std::vector<Value>>`
  - `Session::BindWithDecoder(portal, stmt, decode_fn)`, `Session::BindValues(portal, stmt, values)`, `Session::BindText(portal, stmt, text_params)`

- [ ] **Step 1: Move binary/text PG wire parameter decoding and format-code validation to `wire_detail::DecodeBindParams`**
- [ ] **Step 2: Replace `Session::Bind` with `BindWithDecoder`, `BindValues`, and `BindText`; delete `#include "server/wire/wire_codec.hpp"` from `session_extended.cpp`**
- [ ] **Step 3: Wire `PgConnection::Handle(BindMsg)` through `BindWithDecoder` + `DecodeBindParams` inside one `WorkerPool` hop**
- [ ] **Step 4: Migrate test call sites (`BindText`/`BindValues`) and binary-format tests (`DecodeBindParams` + `BindWithDecoder`)**
- [ ] **Step 5: Build & verify Task 4**
  - `cmake --build --preset default -j8` (0 warnings)
  - `ctest --preset default -R 'ExtendedWireTest|ExtendedTypesFunctionsTest|PlanCache|InsertSelectReturningTest|TxnSavepointReadOnlyTest' --output-on-failure -j4` (100% PASS)
- [ ] **Step 6: Commit Task 4**
  - `git commit -m "refactor(server,wire): move PG Bind parameter decoding to wire_codec and remove all wire includes from Session"`

---

### Task 5: Wave 2b Compile-Firewall Rules, Whole-Branch Adversarial Review, Full Fresh Verification & Doc Sync

**Files:**
- Modify: `scripts/check_layer_deps.py`, `docs/superpowers/specs/2026-12-07-p7-w2b-session-wire-decoupling-unified-exec-scheduler-design.md`, `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`

- [ ] **Step 1: Add Wave 2b firewall rules (2j, 2k, 2l) to `scripts/check_layer_deps.py` and verify PASS**
  - 2j: Zero transitive `server/wire/*` in non-wire `src/server/`.
  - 2k: Strict `<asio/...>` confinement in `src/server/wire/`.
  - 2l: `server/session_internal.hpp` privacy enforced.
- [ ] **Step 2: Dispatch fresh whole-branch adversarial reviewer (`33c05cd..HEAD`) & fix all Critical/Important defects cleanly**
- [ ] **Step 3: Run ALL fresh verification gates after the final code edit**
  - `python3 scripts/check_layer_deps.py` (PASS)
  - `cmake --build --preset default / asan-ubsan / tsan` (0 warnings)
  - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS)
  - `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  - `ctest --preset asan-ubsan` on wire, extended query, streaming portal, session, scheduler, worker pool, GC, auto-analyze, and Phase 6 suites (0 errors)
  - `ctest --preset tsan` on concurrency, wire, worker pool, GC, auto-analyze, and Phase 6 suites (0 races)
- [ ] **Step 4: Sync Wave 2b spec (`Status: Completed` + Verification Summary) and Phase 7 HTAP roadmap ledger; commit**
  - `git commit -m "docs: mark Wave 2b completed in HTAP roadmap ledger and spec"`
