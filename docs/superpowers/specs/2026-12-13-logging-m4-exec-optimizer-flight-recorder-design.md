# Milestone 4 — Deep Execution/Optimizer Diagnostics & In-Memory Flight Recorder Design

- **Date**: 2026-12-13
- **Status**: Approved
- **Roadmap Parent**: [RockSQL Logging & Diagnostics Long-Term Roadmap](../../roadmaps/logging-and-diagnostics-roadmap.md) (Milestone 4 — Final Milestone)
- **Prerequisite Milestones**: M1 (`fc0b5f9..3f54b4c`), M2 (`14ec42f..e36e2bb`), M3 (`f7ec6c6..e225845`)

---

## 1. Goals & Architectural Invariants

Milestone 4 closes the final observability gap in RockSQL: diagnosing sudden query plan regressions, runtime operator degradations (AQE switches, skew-slice fallbacks, multi-pass external sort, memory-budget serial fallbacks), and rare multi-threaded incidents **without** needing to reproduce under `EXPLAIN ANALYZE`.

### Hard Engineering Invariants
1. **Strict 15-Library Acyclic DAG (`scripts/check_layer_deps.py`)**:
   - `src/common/flight_recorder.{hpp,cpp}` lives inside `rocksql_common` so all 15 static libraries can record events with zero upward dependencies and zero SCCs.
   - `flight_recorder.{hpp,cpp}` uses **zero** `thread_local` variables (Rule 2n TLS allowlist unchanged) and **zero** `<spdlog/spdlog.h>` includes (Rule 2aa preserved).
2. **100% Lock-Free Write Path & 100% TSan-Clean**:
   - All 8 64-bit words of every 64-byte cache-line-aligned `FlightSlot` are `std::atomic<uint64_t>`. Every write uses per-shard `write_seq` (no global atomic counter bouncing across cores) + odd/even `seq` release/acquire bracketing. Zero non-atomic shared accesses => formally race-free under C++20 and TSan.
3. **Zero Logging Under Engine Mutexes**:
   - Parallel execution sites holding `g->mu` (`parallel_gather.cpp`) or `dag_mu` (`dag_scheduler.cpp`) snapshot diagnostic fields into stack locals and release the mutex strictly before invoking `RSQL_LOG(...)`.
4. **Zero Measurable OLTP Hot-Path Regression**:
   - Disabled `DEBUG` logs pay `< 1 ns` (single relaxed atomic load).
   - Flight Recorder writes pay `~10–15 ns` (no heap allocation, no string formatting, no mutex, no cross-core cache-line sharing) and are placed strictly on discrete state transitions / anomalies (never per-row or per-chunk).
5. **Lock-Free Emergency Diagnostics**:
   - Both `SELECT rocksql_dump_diagnostics([max_events])` and `SELECT * FROM pg_catalog.rocksql_flight_recorder` (plus `pg_catalog.rocksql_log_stats`) bypass table MDL and `DEFERRABLE` safe-snapshot waits so operators can pull live diagnostics even during deadlock or DDL-blocking incidents.

---

## 2. Workstream 1 — In-Memory Flight Recorder & Diagnostics Export

### 2.1 Sharded Lock-Free Ring Buffer (`src/common/flight_recorder.{hpp,cpp}`)

- **Geometry**: `kNumShards = 16`, `kSlotsPerShard = 2048`, `sizeof(FlightSlot) == 64` (1 cache line) => **32,768 slots = exact 2 MiB** bounded footprint.
- **Lazy Storage Allocation**: The 2 MiB shard array is allocated once on first `RecordFlightEvent()` (or first explicit snapshot/enable) via `std::call_once`, ensuring zero overhead if never touched and bounded 2 MiB process-wide RAM once active.
- **64-Byte `FlightSlot` Layout (`alignas(64)`)**:
  - `std::atomic<uint64_t> seq{0}`: `0` = empty; odd `(local_seq << 1) | 1` = write in progress; even `local_seq << 1` = committed.
  - `std::atomic<uint64_t> ts_ns{0}`: UTC epoch nanoseconds (`system_clock`).
  - `std::atomic<uint64_t> conn_tid{0}`: `(static_cast<uint64_t>(conn_id) << 32) | static_cast<uint32_t>(tid)`.
  - `std::atomic<uint64_t> txn_comp_ev{0}`: `(txn_id_48bit << 16) | (static_cast<uint64_t>(comp) << 8) | static_cast<uint64_t>(event_code)`.
  - `std::atomic<uint64_t> query_id{0}`: correlation `query_id`.
  - `std::atomic<uint64_t> arg0{0}`, `arg1{0}`, `arg2{0}`: 3 signed 64-bit event-specific numeric payloads (stored via `static_cast<uint64_t>(arg)`).
- **Shard Selection**: `shard_idx = (tid * 11400714819323198485ULL) >> 60` (`0..15`). Each shard owns its own `alignas(64) std::atomic<uint64_t> write_seq{0}`.
- **Snapshot Algorithm (`SnapshotFlightRecorder(size_t max_events)`)**:
  - Iterates all 16 shards × 2048 slots.
  - For each slot, loads `s1 = slot.seq.load(acquire)`; if `s1 == 0 || (s1 & 1u) != 0`, skips (or retries up to 2 times if odd).
  - Loads all 7 payload atomics (`relaxed`), then loads `s2 = slot.seq.load(acquire)`. Keeps record iff `s1 == s2`.
  - Sorts collected records descending by `(ts_ns, shard_id, local_seq)` and truncates to `max_events`.
- **Canonical `FlightEvent` Enum (`uint8_t`)**:
  - `OPS`: `DB_OPEN`, `DB_CLOSE`, `LOG_REOPEN`
  - `TXN`: `WAL_SYNC_POISONED`, `WAL_SYNC_SLOW`, `DEADLOCK_DETECTED`, `LOCK_TIMEOUT`, `LOCK_ESCALATED`, `SSI_ABORT`, `CHANGE_STREAM_RESYNC`
  - `STORAGE`: `ROCKSDB_STALL`, `ROCKSDB_BG_ERROR`, `SPILL_QUOTA_EXCEEDED`
  - `GOVERNANCE`: `MEM_POOL_EXHAUSTED`, `ELASTIC_CACHE_RESIZED`, `SCHED_QUEUE_FULL`
  - `COLUMNAR`: `COL_REPLICA_ACTIVATED`, `COL_RESYNC_REBUILD`, `COL_COMPACT_COMPLETE`, `COL_SCAN_FALLBACK`
  - `EXEC`: `AQE_EMPTY_BUILD_SKIP`, `AQE_INLJ_TO_HJ`, `AQE_DOP_ADJUST`, `PARALLEL_GATHER_FALLBACK`, `OP_SPILL_START`, `HJ_SKEW_SLICE`, `SORT_MULTIPASS_COMPACT`, `DAG_CYCLE_DETECTED`
  - `OPTIMIZER`: `DPHYP_BUDGET_EXCEEDED`, `JOIN_GOO_FALLBACK`, `JOIN_AST_FALLBACK`, `OPT_NON_CONVERGE`, `PSP_VARIANT_EVICT`, `PLAN_CACHE_INVALIDATE`
- **Public API**:
  - `void RecordFlightEvent(LogComp comp, FlightEvent event, int64_t arg0 = 0, int64_t arg1 = 0, int64_t arg2 = 0) noexcept;` (automatically stamps `CurrentLogContext()`'s `conn_id`, `txn_id`, `query_id`, plus OS `tid` and UTC `ts_ns`).
  - `std::vector<FlightRecord> SnapshotFlightRecorder(size_t max_events = 256);`
  - `std::string FormatDiagnosticsDump(size_t max_events = 100);` (header with log stats + global/component levels + newest-first formatted flight events).
  - `void ClearFlightRecorderForTest() noexcept;` (unit-test isolation helper).

### 2.2 `CRITICAL` Auto-Dump Hook (`src/common/logging.cpp`)

- Inside `detail::DispatchFormattedLog(...)`:
  - After dispatching a `LogLevel::CRITICAL` record (covering both production `emergency_logger` AND `ScopedLogCapture` in tests), check a `thread_local bool g_in_critical_dump` re-entrancy guard (already inside `logging.cpp`, which is on `tls_allowlist`).
  - Snapshot the latest `64` flight-recorder events and emit one `OPS ERROR flight_recorder_dump_begin` record (`events=N`), followed by compact `OPS ERROR flight_recorder_event` records (carrying `seq`, `ts_ns`, `ev_comp`, `ev`, `ev_conn`, `ev_txn`, `ev_qid`, `arg0`, `arg1`, `arg2`), and `OPS ERROR flight_recorder_dump_end`.
  - Routing through `LogLevel::ERROR` guarantees synchronous immediate flush on `emergency_logger`, valid `TEXT` or `JSON` encoding, full capture inside `ScopedLogCapture`, and zero recursion.

### 2.3 SQL Export Surfaces (Both Lock-Free)

1. **`SELECT rocksql_dump_diagnostics([max_events INT4]) -> TEXT`**:
   - Registered as `VOLATILE` scalar function (`min_args = 0, max_args = 1`) in:
     - `src/function/builtin_function_metadata.cpp` (`RegisterPgCatalogMetadata`, updates `function_registry_test.cpp` `120u -> 121u`)
     - `src/binder/functions/pg_catalog_bind.cpp` (`BindRocksqlDumpDiagnostics`, optional `INT4` coerced via `BindIntArg`)
     - `src/execution/functions/pg_catalog_kernels.cpp` (`RunVolatileRowLoop<&EvalRocksqlDumpDiagnosticsRow>`, default `100`, clamped to `[1, 4096]`, returns `NULL` if explicit `NULL` arg).
   - Inherits lock-free admin SELECT bypass automatically via `Session::IsLockFreeExpr()`.
2. **`pg_catalog.rocksql_flight_recorder` (11 Columns, Newest-First)**:
   - Columns: `seq (INT8)`, `ts (TIMESTAMP)`, `tid (INT8)`, `comp (TEXT)`, `event (TEXT)`, `conn_id (INT4)`, `txn_id (INT8)`, `query_id (INT8)`, `arg0 (INT8)`, `arg1 (INT8)`, `arg2 (INT8)`.
   - Registered in `src/catalog/pg_catalog/live_tables.cpp` (reads directly from `SnapshotFlightRecorder(4096)`; updates `virtual_catalog_test.cpp` `30u -> 31u`).
   - Add `"rocksql_flight_recorder"` and `"rocksql_log_stats"` to `Session::IsLockFreeTableRef()` (`src/server/session.cpp`) so operators can query both views during lock/MDL stalls.

### 2.4 High-Value Existing Hook Wiring

Wire lightweight `RecordFlightEvent(...)` calls into key existing M2/M3 events (`database_opened`/`closed`, `wal_sync_poisoned`, `wal_sync_slow`, `deadlock_detected`, `lock_timeout`, `lock_escalated`, `ssi_serialization_abort`, `change_stream_resync_required`, `rocksdb_write_stall`, `rocksdb_background_error`, `spill_quota_exceeded`, `memory_pool_exhausted`, `elastic_cache_resized`, `scheduler_queue_full`, `columnar_replica_activated`, `columnar_live_resync_rebuild`, `columnar_compaction_complete`, `columnar_scan_fallback`) alongside all new M4 execution/optimizer events.

---

## 3. Workstream 2 — Execution Engine Diagnostics (`EXEC`)

All files below add `#include "common/logging.hpp"` and `"common/flight_recorder.hpp"` where applicable:

1. **AQE Decisions**:
   - `src/execution/pipeline.cpp`:
     - `FindEmptyBuildShortCircuitDrainStart` (`L990-1017`): emit `EXEC DEBUG aqe_empty_build_skip` (`guarded_op_idx`, `drain_start`, `ops`) + `RecordFlightEvent(EXEC, AQE_EMPTY_BUILD_SKIP, ...)`.
     - `Pipeline::Execute` (`L1102-1108`): emit `EXEC DEBUG aqe_dop_adjusted` (`actual_rows`, `threshold`, `planned_workers`, `adaptive_workers`, `effective_cap`) + `RecordFlightEvent(EXEC, AQE_DOP_ADJUST, ...)`.
   - `src/execution/operators/adaptive_join.cpp`:
     - `AdaptiveInljProbeOp::EnsureModeDecided` (`L195-197` / `L357-362`): emit `EXEC INFO aqe_inlj_to_hashjoin` (`table`, `actual_outer`, `est_outer`, `inner_rows`, `inlj_cost`, `hj_cost`, `est_build_bytes`, `work_mem_bytes`) + `RecordFlightEvent(EXEC, AQE_INLJ_TO_HJ, ...)`; on internal HashJoin build failure (`L336-341`), emit `EXEC WARN aqe_inlj_to_hashjoin_build_failed`.
2. **Parallel Gather & DAG Scheduler**:
   - `src/execution/parallel_gather.cpp`:
     - `TryInitParallelGather`:
       - AQE-4 serial fallback / DOP downscale (`L407-424`): `EXEC DEBUG aqe_gather_dop_adjusted` (`actual_rows`, `threshold`, `planned_workers`, `effective_workers`).
       - Memory-budget serial fallback (`L485-489`): `EXEC WARN parallel_gather_memory_serial_fallback` (`planned_workers`, `cur_workers`, `cur_cap`, `est_ring_bytes`, `budget_ceiling`) + `RecordFlightEvent(EXEC, PARALLEL_GATHER_FALLBACK, ...)`.
     - `RunWorkerBurst` (`L266-277`) & `DispatchPausedWorkers` (`L305-325`): outside `g->mu`, rate-limited `RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "parallel_gather_submit_rejected", ...)`.
     - `RunWorkerBurst` secondary error (`L174-184`): capture `bool discarded_non_cancel = false; SqlState discarded_state; std::string discarded_msg;` under `g->mu`, unlock `g->mu` BEFORE emitting `RSQL_LOG(EXEC, WARN, "parallel_gather_secondary_error_discarded", KV("worker_id", wid), KV("sqlstate", discarded_state), KV("msg", discarded_msg), KV("first_sqlstate", first_state))` (only when `!is_cancel`, i.e., `sql_state() != SqlState::QUERY_CANCELED`).
   - `src/execution/dag_scheduler.cpp`:
     - `RunStages` `SubmitAsync` rejection (`L328-335`, outside `dag_mu`): rate-limited `RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "dag_stage_submit_rejected", ...)`.
     - `finish_stage_locked` secondary non-cancel error (`L195-202`): pass out or defer logging until `dag_mu` is released, emitting `RSQL_LOG(EXEC, WARN, "dag_secondary_error_discarded", KV("stage", u), KV("sqlstate", ...), KV("msg", ...))`.
     - DAG cycle detection (`L265-269`): format stuck stage indices (`in_degree[i] > 0`), unlock `lk` (`dag_mu`), emit `RSQL_LOG(EXEC, ERROR, "dag_scheduler_cycle_detected", KV("total_stages", count), KV("completed", completed_count), KV("stuck_stages", stuck_list))` + `RecordFlightEvent(EXEC, DAG_CYCLE_DETECTED, ...)` before returning `INTERNAL_ERROR`.
3. **Operator Spill & Extreme Skew**:
   - `src/execution/operators/hash_join_build.cpp`:
     - `TransitionBuildToSpill` (`L448-520`), `CombineBuildStates` (`L1010-1061`), and `CombineAndFinalizeTypedParallel` (`L1422-1433`): emit `EXEC DEBUG hash_join_spill_started` (`build_rows`, `used_bytes`, `work_mem_bytes`, `parallel`) + `RecordFlightEvent(EXEC, OP_SPILL_START, ...)`.
   - `src/execution/operators/hash_join_spill.cpp`:
     - `NextSpilledOutputChunk` (`L518-522`): when entering `skew_slice_mode` (either single-key skew `build_ht.Size() <= 1` or `active_pair_depth >= kMaxPartitionDepth`), emit `RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "hash_join_skew_slice_activated", KV("reason", active_pair_depth >= kMaxPartitionDepth ? "max_partition_depth" : "single_key_skew"), KV("depth", active_pair_depth), KV("max_depth", kMaxPartitionDepth), KV("distinct_keys", build_ht.Size()), KV("build_rows", build_tuples->RowCount()), KV("probe_rows", active_probe_part.RecordCount()))` + `RecordFlightEvent(EXEC, HJ_SKEW_SLICE, ...)`.
   - `src/execution/operators/sort.cpp`:
     - `FlushInMemoryRun` (`L469-531`): on first run (`state_->runs.empty()`), emit `EXEC DEBUG sort_spill_started` (`rows`, `used_bytes`, `work_mem_bytes`) + `RecordFlightEvent(EXEC, OP_SPILL_START, ...)`.
     - `CompactRunsIfNeeded` (`L537-653`): when `state_->runs.size() > SortState::kMaxMergeFanIn`, emit `EXEC WARN sort_multipass_compaction` (`input_runs`, `output_runs`, `max_fan_in`, `merged_rows`, `disk_bytes`) + `RecordFlightEvent(EXEC, SORT_MULTIPASS_COMPACT, ...)`.
   - `src/execution/operators/hash_agg_sink.cpp`, `hash_agg_state.cpp`, `hash_agg_source.cpp`:
     - Initial spill activation (`init_sink_partitions`, ungrouped/grouped dynamic spill, `DistinctAggTracker`): `EXEC DEBUG hash_agg_spill_started` + `RecordFlightEvent(EXEC, OP_SPILL_START, ...)`.
     - `LoadSingleHashAggPartition` (`hash_agg_source.cpp`) & `DrainSpilledDistinctTrackers` (`hash_agg_state.cpp`): when `ShouldSpill(...)` is true but `part.depth >= HashAggState::kMaxPartitionDepth` prevents recursive splitting, emit `RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "hash_agg_max_partition_depth_hit", KV("depth", part.depth), KV("max_depth", HashAggState::kMaxPartitionDepth), KV("groups", ...), KV("used_bytes", ...))` (once per partition!).
   - `src/execution/operators/window_frame.cpp` & `src/execution/operators/window.cpp`:
     - `WindowPartitionStore::TransitionToSpilled` (`L322-434`): `EXEC DEBUG window_spill_started` (`rows`, `used_bytes`, `work_mem_bytes`) + `RecordFlightEvent(EXEC, OP_SPILL_START, ...)`.
     - `PhysicalWindowOperator::PreparePartitionForEmit` (`window.cpp:383-392, 628-640`): when `WindowPageSegmentTree` is skipped/dropped due to summary memory budget exhaustion, emit `RSQL_LOG_EVERY_N_MS(EXEC, WARN, 5000, "window_segment_tree_budget_fallback", KV("window_idx", wi), KV("num_pages", num_pages), KV("fixed_bytes", fixed_bytes), KV("budget_bytes", total_summary_budget))`.

---

## 4. Workstream 3 — Optimizer & Plan Cache Diagnostics (`OPTIMIZER`)

1. **Join Ordering & Hypergraph (`src/optimizer/join_hypergraph.cpp`, `src/optimizer/join_order.cpp`)**:
   - `HypergraphBuilder::ExtractNode` (`join_hypergraph.cpp:245-253`): `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "join_hypergraph_folded", KV("raw_left", raw_l), KV("raw_right", raw_r), KV("max_leaves", max_leaves))`.
   - `HypergraphDpSolver::EmitCsgCmp` / `EnumerateCmpRec` / `EnumerateCsgRec` (`join_order.cpp:1594-1744`): emit `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "dphyp_budget_exceeded", KV("reason", "csg_cmp_limit"|"subset_visit_limit"), KV("csg_cmp_count", csg_cmp_count), KV("subset_visits", subset_visit_count), KV("leaves", hg.leaves.size()))` (once per solver invocation via `budget_exceeded` transition) + `RecordFlightEvent(OPTIMIZER, DPHYP_BUDGET_EXCEEDED, ...)`.
   - `HypergraphDpSolver::SolveComponent` (`join_order.cpp:2014-2030`):
     - GOO fallback: `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "join_order_goo_fallback", KV("component_size", k), KV("max_dphyp_nodes", kMaxDphypNodes), KV("budget_exceeded", budget_exceeded), KV("csg_cmp_count", csg_cmp_count))` + `RecordFlightEvent(OPTIMIZER, JOIN_GOO_FALLBACK, ...)`.
     - AST-order fallback: `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "join_order_ast_fallback", KV("component_size", k))` + `RecordFlightEvent(OPTIMIZER, JOIN_AST_FALLBACK, ...)`.
   - `InterestingOrderCatalog::AddOrder` (`join_order.cpp:105-108`) & `InsertParetoPlan` (`join_order.cpp:869-881`): `OPTIMIZER DEBUG` on interesting-order cap hit and Pareto frontier truncation (`kMaxParetoPlansPerSubset`).
2. **Logical Optimizer (`src/optimizer/optimizer.cpp`)**:
   - Stage 2 rewrite loop (`L373-399`): when `!converged` after `max_iters`, emit `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "optimizer_rewrite_non_converged", KV("iterations", iterations_run), KV("max_iters", max_iters))` + `RecordFlightEvent(OPTIMIZER, OPT_NON_CONVERGE, ...)`.
   - Unexpected null plan returned by any rewrite/optimization pass: emit `RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null", KV("pass", pass_name))` via a small local helper before returning error/fallback.
3. **PSP Dispatcher & Plan Cache (`src/optimizer/psp_dispatcher.cpp`, `src/server/plan_cache_manager.cpp`, `src/server/session_extended.cpp`)**:
   - `AnalyzePspSensitivity` (`psp_dispatcher.cpp:810-812`): `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "psp_tracked_params_truncated", KV("total_params", orig_size), KV("max_tracked", PspStatementProfile::kMaxTrackedParams))`.
   - `ClassifyPspBucket` (`psp_dispatcher.cpp:819-939`): `OPTIMIZER DEBUG psp_bucket_classified` (`specs`, `bucket_key`).
   - `PlanCacheManager::PreparePlan` (`plan_cache_manager.cpp`):
     - `kMaxPspVariants` LRU eviction (`L1804-1806`): `RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "psp_variant_evicted", KV("new_bucket", bucket_key), KV("evicted_bucket", evicted_bucket_key), KV("max_variants", PlanCacheState::kMaxPspVariants), KV("psp_hits", plan_cache->total_psp_hits), KV("psp_misses", plan_cache->total_psp_misses))` + `RecordFlightEvent(OPTIMIZER, PSP_VARIANT_EVICT, ...)`.
     - PSP hit/miss (`L1768-1810`): `OPTIMIZER DEBUG psp_cache_hit` / `psp_cache_miss`.
     - Plan cache invalidation (`L1246-1270`): `OPTIMIZER DEBUG plan_cache_invalidated` (`total_invalidations`, `ddl_epoch`, `had_generic`, `psp_variants`) + `RecordFlightEvent(OPTIMIZER, PLAN_CACHE_INVALIDATE, ...)`.
     - Generic vs Custom decision (`L1891-1920`): `OPTIMIZER DEBUG plan_cache_mode_decision` (`chosen`, `avg_custom_cost`, `generic_cost`, `same_shape`, `custom_count`).
   - `Session::EvictPlanCacheLruIfNeeded` (`session_extended.cpp:101-131`): `OPTIMIZER DEBUG session_plan_cache_lru_evicted` (`stmt`, `cached_plans`, `cached_bytes`, `over_count`, `over_bytes`).
4. **Constant Folding & Cost Model (`src/optimizer/constant_folding.cpp`, `src/optimizer/cost_model_logical.cpp`)**:
   - `TryFoldViaExecutor` (`constant_folding.cpp:153-157`): `RSQL_LOG_ONCE(OPTIMIZER, WARN, "const_fold_evaluator_unset")`.
   - `CostModel::EstimateSeqScanRows` (`cost_model_logical.cpp:398`) & `EstimateIndexSpecSelectivityT` (`cost_model_logical.cpp:712-715`): `OPTIMIZER DEBUG cost_model_missing_stats_fallback` (`table_id`, `table`, `default_rows`).

---

## 5. Verification Plan

1. **Unit & Integration Regression Tests**:
   - `tests/unit/logging_cli_test.cpp`:
     - Flight Recorder lock-free concurrent stress test (8 writer threads + concurrent reader/dumper under TSan & ASan), verifying bounded ring wrap-around, ordering, zero data races, and `FormatDiagnosticsDump`.
     - `CRITICAL` auto-dump test (`ScopedLogCapture`) verifying `flight_recorder_dump_begin` / `flight_recorder_event` / `flight_recorder_dump_end` emit automatically with zero recursion.
     - SQL integration test for `SELECT rocksql_dump_diagnostics()`, `SELECT rocksql_dump_diagnostics(10)`, `SELECT * FROM pg_catalog.rocksql_flight_recorder`, plus verifying lock-free admin access while another session holds a write lock.
     - Execution diagnostics regression test: AQE-1 empty-build skip, AQE-2 `INLJ -> HashJoin`, external sort spill & multipass compaction, HashJoin spill & skew-slice, Window spill.
     - Optimizer & Plan Cache diagnostics regression test: DPhyp budget exhaustion -> GOO fallback, Stage 2 non-convergence (`max_rewrite_iterations = 1`), PSP variant eviction & plan cache invalidation, missing-stats fallback.
   - Update `tests/unit/function_registry_test.cpp` (`120u -> 121u`) and `tests/unit/virtual_catalog_test.cpp` (`30u -> 31u`).
2. **Documentation & Roadmap Closure**:
   - Update `docs/operations-and-observability.md` (52 GUCs, 31 `pg_catalog` virtual relations including `rocksql_flight_recorder`, `rocksql_dump_diagnostics()`, and Flight Recorder runbook).
   - Mark Milestones 1–4 complete in `docs/roadmaps/logging-and-diagnostics-roadmap.md`.
3. **Full Verification Gates**:
   - `python3 scripts/check_layer_deps.py` (`0` SCCs, all firewall rules passing, TLS allowlist unchanged).
   - Default `build/` CTest (`storage_txn|server_wire|engine_unit|execution|frontend_opt`).
   - `build-tsan` & `build-asan` across Flight Recorder stress, logging, txn, scheduler, optimizer, execution, and columnar suites.
