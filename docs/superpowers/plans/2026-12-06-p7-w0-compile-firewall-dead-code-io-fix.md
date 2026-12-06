# Phase 7 Wave 0: Compile Firewall, Dead-Code Purge, Non-Blocking I/O Reactor & Sanitizers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Slash transitive header fan-in (`txn/spill_store.hpp` 74% -> <15%, isolate `<rocksdb/...>`), purge dead production code, centralize common micro-utilities + `vcpkg.json` deps (`xxhash`, `unordered-dense`), keep the Asio `io_thread_` strictly non-blocking with bounded `WorkerPool` queues, and add `debug`/`asan-ubsan`/`tsan` CMake presets + dependency verification.

**Architecture:** Six independent, mechanical tracks that land cleanly before Wave 1's breaking UDT/MVCC rewrite. Public namespaces preserve `using` aliases where enums relocate to `src/common/` to minimize churn, while dead legacy APIs are deleted outright and their remaining unit/integration test callers are migrated to modern APIs (`wire_async`, `PipelineBuilder::BuildPlan`).

**Tech Stack:** C++20, CMake + Ninja + vcpkg (`xxhash`, `unordered-dense`, `asio`, `RocksDB`), GTest, Python 3.

**Spec:** `docs/superpowers/specs/2026-12-06-p7-w0-compile-firewall-dead-code-io-fix-design.md`

## Global Constraints

- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Coding style: clean logical blank lines separating phases/blocks, detailed doc comments on all new headers/classes/non-trivial invariants.
- No regressions across `rocksql_unit_tests`, `rocksql_integration_tests`, SLT suites, or live PostgreSQL wire E2E tests.
- `ParallelExecutor` MUST NOT inherit `WorkerPool::BlockingWaitHooks` (`general_running_` belongs strictly to `WorkerPool` OS threads).

## Review Focus

- `WorkerPool` worker threads calling `ReapExitedThreads()` must NEVER attempt to join `std::this_thread::get_id()` (would deadlock/throw `resource_deadlock_would_occur`).
- `PgConnection::Serve` async teardown via `WorkerPool(HIGH)` must handle the case where `WorkerPool` is already stopping/stopped during server shutdown (falling back cleanly without hanging or leaking `SessionActivity` callbacks).
- `WorkerPool` queue capacity rejection MUST only reject `Priority::NORMAL` tasks; `Priority::HIGH` tasks (in-txn execution & abort/teardown) MUST always enqueue while pool is running.
- Migrated `wire_async` unit tests (`pg_wire_test.cpp`, `extended_wire_test.cpp`, `phase5_5a_test.cpp`, `types_codec_test.cpp`) must preserve 100% of original protocol edge-case assertions (SSL/GSS/Cancel/Startup/Error/Extended framing).
- Removing `execution/operator.hpp` from `pipeline.hpp` must not leave any implicit transitive include gaps across `src/` or `tests/`.

---

### Task 1: Shared Vocabulary Enums & Header Firewall

**Files:**
- Create: `src/common/sql_enums.hpp`, `src/common/txn_enums.hpp`, `src/execution/perf_profiler.cpp`
- Modify: `src/catalog/catalog_types.hpp`, `src/function/window_function.hpp`, `src/parser/ast.hpp`, `src/binder/bound_stmt.hpp`, `src/planner/logical_plan.hpp`, `src/txn/spill_store.hpp`, `src/txn/lock_manager.hpp`, `src/txn/txn_write_buffer.hpp`, `src/optimizer/selectivity_estimator.hpp`, `src/execution/operators/window_setop_operators.hpp`, `src/execution/pipeline.hpp`, `src/execution/perf_profiler.hpp`, `CMakeLists.txt` (plus any `.cpp` files needing explicit operator/txn headers after removing umbrella includes)

- [ ] **Step 1:** Create `src/common/sql_enums.hpp` (`ForeignKeyAction`, `WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude`, `SetOpKind`) and `src/common/txn_enums.hpp` (`ScanDirection`, `ScanReadOptions`, `kOltpScanReadOptions`, `kOlapScanReadOptions`, `RowLockMode`, `LockModeBit`, `LockConflictMask`, `LockWaitPolicy`, `IsolationLevel`, `AccessMode`, `TxnCharacteristics`).
- [ ] **Step 2:** Update `catalog_types.hpp`, `window_function.hpp`, `spill_store.hpp`, `lock_manager.hpp`, `txn_write_buffer.hpp` to include the new `common/` enum headers instead of redefining the enums; strip heavy includes from `parser/ast.hpp`, `binder/bound_stmt.hpp`, `planner/logical_plan.hpp`, `optimizer/selectivity_estimator.hpp`, and `execution/operators/window_setop_operators.hpp`.
- [ ] **Step 3:** Remove `#include "execution/operator.hpp"` from `src/execution/pipeline.hpp` (using `operator_base.hpp` + forward declarations); move `ScopedRocksPerfGuard` ctor/dtor out-of-line into `src/execution/perf_profiler.cpp` (register in `CMakeLists.txt`) and remove `<rocksdb/perf_context.h>` / `<rocksdb/perf_level.h>` from `src/execution/perf_profiler.hpp`.
- [ ] **Step 4:** Build `cmake --build --preset default` fixing any missing direct includes in `.cpp`/test files, and run `ctest --preset default`.
- [ ] **Step 5:** Commit Task 1.

---

### Task 2: Centralize Common Micro-Utilities & Explicit `vcpkg.json` Dependencies

**Files:**
- Create: `src/common/scope_exit.hpp`, `src/common/binary_codec.hpp`, `src/common/hash_utils.hpp`, `src/common/sql_ident.hpp`
- Modify: `vcpkg.json`, `CMakeLists.txt`, `src/common/timezone.hpp`, `src/common/session_activity.hpp`, `src/common/value.hpp`, `src/server/{session_extended,wire/pg_connection,wire/pg_server}.cpp`, `src/txn/{txn_manager,lock_manager,ssi_manager}.hpp`, `src/binder/bind_expr.cpp`, `src/function/sequence_functions.cpp`, and binary-codec call sites (`spill_store.cpp`, `txn_write_buffer_codec.cpp`, `txn_manager.cpp`, `tuple_data_collection.cpp`, `update_plan_buffer.cpp`, `hash_agg.cpp`, `fk_enforcer.cpp`, `jsonb_utils.cpp`, `timezone.cpp`, `session_extended.cpp`, `aggregate_functions.cpp`)
- Test: `tests/unit/common_utils_test.cpp` (registered in `CMakeLists.txt`)

- [ ] **Step 1:** Declare `xxhash` and `unordered-dense` in `vcpkg.json` and wire `find_package` + link targets in `CMakeLists.txt`.
- [ ] **Step 2:** Create `src/common/scope_exit.hpp`, `src/common/binary_codec.hpp`, `src/common/hash_utils.hpp` (`TransparentStringHash` + `HashBytes64` via `XXH3_64bits_withSeed`), `src/common/sql_ident.hpp` (`ParseQualifiedIdentifier`), and unify PG epoch clock constants/helpers.
- [ ] **Step 3:** Replace duplicate local definitions across `src/` with the centralized `common/` headers.
- [ ] **Step 4:** Add unit tests in `tests/unit/common_utils_test.cpp` verifying `ScopeExit`, `binary_codec` LE/BE/len-prefixed round-trips & bounds errors, `HashBytes64` (`XXH3_64bits`) determinism/seed sensitivity, `TransparentStringHash` heterogeneous lookup, `ParseQualifiedIdentifier` quoted/unquoted/escaped cases, and `ankerl::unordered_dense::map` availability.
- [ ] **Step 5:** Build and run `rocksql_unit_tests --gtest_filter="CommonUtilsTest.*"` + full `ctest --preset default`, then commit Task 2.

---

### Task 3: Dead-Code Purge & Legacy Test Migration

**Files:**
- Delete: `src/common/shared_gate.hpp`
- Modify: `src/common/blocking_wait_scope.hpp`, `src/common/session_activity.hpp`, `src/server/wire/{pg_wire.hpp,pg_wire.cpp,worker_pool.hpp,pg_connection.cpp,pg_server.cpp}`, `src/execution/spill_partition_set.hpp`, `src/execution/{pipeline_builder.hpp,pipeline_builder.cpp}`, `src/execution/operators/{scan_operators.hpp,union_table_func.cpp}`, `src/txn/{mvcc_gc.hpp,mvcc_gc.cpp}`, `src/server/{session.hpp,session.cpp}`, `tests/unit/{lock_manager_test,session_activity_test,asio_server_test,pg_wire_test,extended_wire_test,phase5_5a_test,types_codec_test}.cpp`, `tests/integration/{dml_index_test,large_txn_spill_test,agg_sort_limit_test}.cpp`

- [ ] **Step 1:** Delete `src/common/shared_gate.hpp`, remove its obsolete tests/includes from `lock_manager_test.cpp`, `session_activity_test.cpp`, and `asio_server_test.cpp`, and clean stale `SharedGate` doc comments.
- [ ] **Step 2:** Delete blocking `int fd` I/O methods from `PgWire` (keeping `DisableSigpipe` and protocol constants) and dead `wire_async::SendPortalExecuteResult` / `wire_async::ReadStartup`; migrate `pg_wire_test.cpp`, `extended_wire_test.cpp`, `phase5_5a_test.cpp`, and `types_codec_test.cpp` to `wire_async` over an `asio::io_context` test helper.
- [ ] **Step 3:** Delete unused `SpillPartitionSet` class (keeping helpers), delete `PipelineBuilder::Build()` + `allow_m3` (migrating `dml_index_test.cpp`, `large_txn_spill_test.cpp`, `agg_sort_limit_test.cpp` to `PipelineBuilder::BuildPlan()`), delete unused `UnionSink(state, bool)` ctor, remove unused `sync_wal` param from `MvccGc::RunOnce`, remove unused `prefer_chunks` param from `Session::ExecutePlanInTxn`, and remove unused `wire_codec.hpp` include from `session.cpp`.
- [ ] **Step 4:** Build and run full `ctest --preset default`, then commit Task 3.

---

### Task 4: Non-Blocking Asio `io_thread_` & Bounded `WorkerPool` Backpressure

**Files:**
- Modify: `src/server/wire/{worker_pool.hpp,worker_pool.cpp,pg_connection.hpp,pg_connection.cpp}`, `src/execution/parallel_executor.cpp`
- Test: `tests/unit/worker_pool_test.cpp`, `tests/unit/asio_server_test.cpp`

- [ ] **Step 1:** Write failing unit tests in `worker_pool_test.cpp` verifying: (a) `WorkerPool` rejects `Priority::NORMAL` submissions with `false` and increments `rejected_submissions` when queued tasks reach `max_queued_tasks`, while `Priority::HIGH` bypasses the cap; (b) retired workers are reaped cleanly by remaining workers / `Stop()` without calling `ReapExitedThreads()` inside `Submit()` (and never self-join).
- [ ] **Step 2:** Implement bounded `max_queued_tasks_` + `rejected_submissions` telemetry and off-`Submit()` worker-side `ReapExitedThreads()` (skipping `slot.thread.get_id() == std::this_thread::get_id()`) in `worker_pool.{hpp,cpp}`.
- [ ] **Step 3:** Update `PgConnection` (`pg_connection.{hpp,cpp}`) to offload `AbortForTermination()`, `OnIdleInTransactionTimeout()`, and active `session_.reset()` onto `WorkerPool(Priority::HIGH)` via `co_await RunOnWorker(...)` (with safe fallback when pool is stopped), and handle rejected `NORMAL` submissions with `53300`/`53200` error response. Add an explicit invariant comment in `parallel_executor.cpp` documenting why `WorkerPool` `BlockingWaitHooks` are not propagated to `ParallelExecutor` helper threads.
- [ ] **Step 4:** Add/verify Asio tests confirming termination/timeout/disconnect abort and queue-overflow handling, run `ctest --preset default`, and commit Task 4.

---

### Task 5: Sanitizer/Debug CMake Presets & Automated Header/SCC Verification Script

**Files:**
- Modify: `CMakePresets.json`
- Create: `scripts/check_layer_deps.py`

- [ ] **Step 1:** Add `debug`, `asan-ubsan`, and `tsan` configure/build/test presets to `CMakePresets.json` (preserving `default` untouched).
- [ ] **Step 2:** Create `scripts/check_layer_deps.py` verifying: `txn/spill_store.hpp` transitive `.cpp` fan-in `< 15%`, `parser/ast.hpp` zero includes from `catalog/`/`function/`/`txn/`, `perf_profiler.hpp` zero `<rocksdb/...>` includes, and printing current module SCCs.
- [ ] **Step 3:** Run `python3 scripts/check_layer_deps.py` and verify all Wave 0 assertions PASS, then commit Task 5.

---

### Task 6: Full Verification Gate & Roadmap Ledger Update

**Files:**
- Modify: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`

- [ ] **Step 1:** Run full `default` build (0 warnings), `ctest --preset default` (unit + integration + SLT), and live PostgreSQL wire E2E suite.
- [ ] **Step 2:** Build and run `asan-ubsan` preset on Wave 0 / wire / concurrency / execution unit tests.
- [ ] **Step 3:** Build and run `tsan` preset on `WorkerPool`, `AsioServer`, `LockManager`, `SsiManager`, and `ParallelExecutor` tests.
- [ ] **Step 4:** Update Wave 0 status to `[x] Complete` in `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` and commit.
