# Milestone 4 Implementation Plan — Execution/Optimizer Diagnostics & Flight Recorder

> **Goal**: Implement the sharded lock-free In-Memory Flight Recorder (`CRITICAL` auto-dump + `rocksql_dump_diagnostics()` + `pg_catalog.rocksql_flight_recorder`), deep `EXEC` & `OPTIMIZER` diagnostics, and update documentation + roadmap to close out the Logging & Diagnostics Roadmap.

## Responsibility-Grouped Commit Plan

1. **Commit 1 (`docs(logging): add M4 execution, optimizer, and flight recorder spec and plan`)**
   - `docs/superpowers/specs/2026-12-13-logging-m4-exec-optimizer-flight-recorder-design.md`
   - `docs/superpowers/plans/2026-12-13-logging-m4-exec-optimizer-flight-recorder.md`

2. **Commit 2 (`feat(diagnostics): add lock-free sharded Flight Recorder, CRITICAL auto-dump, and SQL export`)**
   - `src/common/flight_recorder.hpp` & `src/common/flight_recorder.cpp` (16 shards × 2048 × 64B all-atomic slots, lazy 2 MiB allocation, `RecordFlightEvent`, `SnapshotFlightRecorder`, `FormatDiagnosticsDump`, `ClearFlightRecorderForTest`)
   - `CMakeLists.txt` (add `src/common/flight_recorder.cpp` to `rocksql_common`)
   - `src/common/logging.cpp` (`CRITICAL` re-entrancy-guarded auto-dump through `ERROR` emergency path + `ScopedLogCapture`)
   - `src/function/builtin_function_metadata.cpp`, `src/binder/functions/pg_catalog_bind.cpp`, `src/execution/functions/pg_catalog_kernels.cpp` (`SELECT rocksql_dump_diagnostics([max_events INT4])`)
   - `src/catalog/pg_catalog/live_tables.cpp` (`pg_catalog.rocksql_flight_recorder`)
   - `src/server/session.cpp` (add `"rocksql_flight_recorder"` and `"rocksql_log_stats"` to `IsLockFreeTableRef`)
   - Hook high-value existing `OPS`/`TXN`/`STORAGE`/`GOVERNANCE`/`COLUMNAR` events into `RecordFlightEvent`
   - Unit tests in `tests/unit/logging_cli_test.cpp`, `tests/unit/function_registry_test.cpp` (`121u`), `tests/unit/virtual_catalog_test.cpp` (`31u`)

3. **Commit 3 (`feat(exec): add AQE, parallel gather, DAG scheduler, spill, and skew diagnostics`)**
   - `src/execution/pipeline.cpp`, `src/execution/operators/adaptive_join.cpp`
   - `src/execution/parallel_gather.cpp`, `src/execution/dag_scheduler.cpp` (all logs strictly outside `g->mu` / `dag_mu`)
   - `src/execution/operators/hash_join_build.cpp`, `src/execution/operators/hash_join_spill.cpp`
   - `src/execution/operators/sort.cpp`
   - `src/execution/operators/hash_agg_sink.cpp`, `src/execution/operators/hash_agg_state.cpp`, `src/execution/operators/hash_agg_source.cpp`
   - `src/execution/operators/window_frame.cpp`, `src/execution/operators/window.cpp`
   - Unit tests in `tests/unit/logging_cli_test.cpp`

4. **Commit 4 (`feat(optimizer): add join-order fallback, rewrite convergence, PSP, plan cache, and cost diagnostics`)**
   - `src/optimizer/join_hypergraph.cpp`, `src/optimizer/join_order.cpp`
   - `src/optimizer/optimizer.cpp`
   - `src/optimizer/psp_dispatcher.cpp`, `src/server/plan_cache_manager.cpp`, `src/server/session_extended.cpp`
   - `src/optimizer/constant_folding.cpp`, `src/optimizer/cost_model_logical.cpp`
   - Unit tests in `tests/unit/logging_cli_test.cpp`

5. **Commit 5 (`docs(observability): document Flight Recorder, diagnostics dump, and complete logging roadmap`)**
   - `docs/operations-and-observability.md`
   - `docs/roadmaps/logging-and-diagnostics-roadmap.md`

## Verification Checklist
- [ ] `python3 scripts/check_layer_deps.py` (0 SCCs, all compile firewalls pass, TLS allowlist untouched)
- [ ] Default `build/`: build `rocksql-server` + all unit binaries; run CTest across `storage_txn|server_wire|engine_unit|execution|frontend_opt`
- [ ] `build-tsan`: Flight Recorder 8-thread concurrent stress + logging/txn/scheduler/columnar/optimizer/execution tests
- [ ] `build-asan`: same suites under ASan + UBSan with `halt_on_error=1`
