# RockSQL Logging & Diagnostics Long-Term Roadmap

- **Status**: Completed (Milestones 1–4 implemented and verified on 2026-12-13)
- **Scope**: Engine-wide structured logging, third-party storage diagnostics (RocksDB), correlation context, runtime operability, and in-memory flight recording across all 15 libraries.
- **Related Reference**: [Operations, Configuration, GUCs & Observability](../operations-and-observability.md), [Development & Engineering Conventions](../development-and-conventions.md)

---

## 1. Motivation & Baseline Audit (2026-12-12)

RockSQL already provides strong **pull-based live telemetry** (`pg_stat_activity`, `pg_locks`, 5 `rocksql_*` virtual views, and `EXPLAIN (ANALYZE, BUFFERS)`), but its **push-based logging subsystem** has major structural and coverage gaps:

- **Coverage**: Only **12 / 214** `.cpp` files under `src/` emit `spdlog` logs (71 call sites total).
- **Zero-log subsystems**: `src/storage/` (5 files), `src/txn/` (10 files), `src/execution/` (83 files), `src/optimizer/` + `src/planner/` (40 files), `src/ddl/alter_table_executor.cpp` (4,000 lines), `src/common/memory_pool.cpp`, `src/common/cooperative_scheduler.cpp`, `src/server/resource_scheduler.cpp`, `src/server/plan_cache_manager.cpp`, and `src/columnar/columnar_replica.cpp` all have **0** log statements.
- **Critical blind spots**:
  - `Session::LogQueryError` (`src/server/session.cpp`) logs `53200` (OOM), `53100` (disk full), `40P01` (deadlock), `55P03` (lock timeout), `57014` (cancel/statement timeout), `25P03` (idle-in-txn timeout), `53300`/`53400` (limits), and `2200H` (sequence exhaustion) at **`DEBUG`**, making them invisible at default `INFO`.
  - Fail-stop `wal_sync_poisoned_ = true` transitions in `TxnManager` emit **zero** logs.
  - RocksDB `info_log` and `EventListener` (write stalls, background I/O errors, read-only transitions) are not bridged.
  - Multiple silent error swallows exist across scheduler thread spawning (`FinishSpawnWorker`), worker `catch(...)`, `TxnWriteBuffer::UnwindUndoTo`, `CatalogStore::BuildRyowSnapshot`, `ColumnarManager::RecoverOnOpen` (discarding PAX XXH3 checksum/corruption root causes), `WaitForVisibleTs`, `FlushAllReplicas`, `~Database()`, `RocksEngine::~Impl()`, `SpillEngine` unlink/rollback, and `PrebuiltColumnarBackfill` staging cleanup.
- **Infrastructure gaps** (`src/common/logging.{hpp,cpp}`): synchronous sinks on Asio I/O reactor and OLTP threads, single flat global logger (no per-component filtering), no rate limiting/deduplication, no runtime GUC adjustment, missing quote/newline escaping on `sql="..."` / `msg="..."`, and no periodic flush for `INFO` logs.

---

## 2. Architectural Principles & Non-Goals

### Core Principles (7 Pillars)

1. **Three-Tier Observability Separation (`Metrics ≠ Event Logs ≠ Flight Recorder`)**
   - High-frequency continuous metrics stay in lock-free atomic counters + `pg_catalog.rocksql_*` views (never spammed to log files).
   - Structured event logs record discrete state transitions, failures, degradations, slow operations, and audit events.
   - An in-memory lock-free Flight Recorder (Milestone 4) captures fine-grained recent internal traces at near-zero cost and dumps on `CRITICAL` / `INTERNAL_ERROR` / on-demand diagnostics.
2. **Component-Scoped Zero-Overhead Filtering (`rocksql_common`)**
   - Define a fixed `LogComp` enum (`OPS`, `AUDIT`, `SQL`, `STORAGE`, `TXN`, `COLUMNAR`, `GOVERNANCE`, `EXEC`, `OPTIMIZER`) backed by a cache-line-friendly `std::atomic<uint8_t>` level table in `rocksql_common` (preserving the strict 15-library acyclic CMake DAG).
   - Guard all log macros (`RSQL_LOG(comp, level, ...)`) with an inline `memory_order_relaxed` check so disabled logs cost `< 1 ns` and never evaluate arguments or allocate strings.
3. **Automatic Correlation Context (`ScopedLogContext`)**
   - Maintain a lightweight `thread_local LogContext` (`conn_id`, `txn_id`, `query_id`, `workload_tier`) in `rocksql_common`.
   - Attach/restore via RAII at `Session` execution entry points and `CooperativeScheduler` task boundaries so deep subsystems (`LockManager`, `SpillEngine`, `MemoryPool`, `ColumnarScan`, `HashJoinSpill`) automatically emit `conn_id=... txn_id=... qid=...` without threading context arguments through 20 call frames.
4. **Non-Blocking Dual-Track Pipeline + Rate Limiting + Safe Framing**
   - **Standalone server mode**: bounded `spdlog::async_logger` with `overrun_oldest` policy (never backpressure Asio I/O reactors or `L0_OLTP` workers; track drops in `dropped_log_messages`) + periodic `flush_every(2s)`.
   - **Emergency sync bypass**: `ERROR` and `CRITICAL` logs write synchronously and flush immediately so fail-stop or pre-crash diagnostics survive `SIGKILL` / `abort()`.
   - **Embedded / test mode (`DbConfig{}`)**: lightweight synchronous default with zero extra background threads to keep unit tests, `TSan`, and `SIGKILL` `fork()+execve()` harnesses deterministic.
   - **Built-in rate limiter**: `RSQL_LOG_EVERY_N_MS(comp, level, interval_ms, ...)` / `RSQL_LOG_ONCE(...)` using lock-free per-callsite atomic timestamp + `suppressed` counter.
   - **Framing & formats**: unified `QuoteLogValue()` escaping `\`, `"`, control bytes, and `\r\n\t` with UTF-8-safe truncation; support `--log-format=text|json` and reserve a `log_redact_literals` hook for PII redaction.
5. **Single-Source Error Classification & No-Silent-Swallow Contract**
   - Centralize `SqlStateLogLevel(SqlState)` using an exhaustive `switch` (`-Wswitch` enforced): user/syntax/constraint errors → `DEBUG`; concurrency/resource/timeout/cancel/limit errors → `WARN`; internal/corruption errors → `ERROR`.
   - **Log Once at the Right Boundary**: normal SQL errors log once at `Session`; internal layers log directly only when they hold unique diagnostic context (deadlock cycle, SSI escalation, storage corruption, OS OOM) or run without a SQL caller (background loops, recovery, shutdown, silent fallbacks).
   - Replace bare `(void)FallibleCall();` with `LogIfError(comp, level, event, status)` for best-effort cleanup/teardown paths.
6. **Third-Party Engine Bridge & Periodic Health Heartbeat**
   - Bridge RocksDB `WARN`/`ERROR`/`FATAL` logs and `EventListener` callbacks (`OnStallConditionsChanged`, `OnBackgroundError`, `OnErrorRecoveryCompleted`, `OnFlushCompleted`, `OnCompactionCompleted`) into the `STORAGE` component.
   - Emit an active-only 60s `health_summary` (`OPS` `INFO`) summarizing memory tiers, BlockCache, L0/compaction backlog, GC lag, deferred drops, spill disk usage, scheduler queue depths, columnar lag, and dropped logs (skipped when idle and healthy).
7. **Runtime Operability & Regression Testing**
   - Runtime GUC tuning (`log_min_duration_statement`, `rocksql.log_level`, `rocksql.log_components`) + optional `SIGHUP` log file reopen for `logrotate` + `pg_catalog.rocksql_log_stats`.
   - Provide `ScopedLogCapture` in `rocksql_common` so critical logging invariants are enforced by automated tests.

### Non-Goals

- Do not log per-row / per-chunk / per-key events above `TRACE`.
- Do not break the 15-library acyclic CMake DAG (`scripts/check_layer_deps.py`) or introduce exceptions across module boundaries.
- Do not regress OLTP hot-path QPS/P99 (`benchmarks/`) when logging is at default `INFO`.

---

## 3. Phased Implementation Roadmap

### Milestone 1 — Logging Infrastructure v2 (`rocksql_common` + `main.cpp`)

**Goal**: Build the long-term logging foundation before adding new log calls across subsystems.

- [x] **Component registry & macros** (`src/common/logging.{hpp,cpp}`)
  - [x] Define `LogComp` enum (`OPS`, `AUDIT`, `SQL`, `STORAGE`, `TXN`, `COLUMNAR`, `GOVERNANCE`, `EXEC`, `OPTIMIZER`) and atomic per-component level table with `SetComponentLogLevel()` / `ParseComponentLogLevels()`.
  - [x] Add `RSQL_LOG(comp, level, fmt, ...)`, `RSQL_LOG_EVERY_N_MS(comp, level, interval_ms, fmt, ...)`, `RSQL_LOG_ONCE(...)`, and `LogIfError(comp, level, event, status)` macros/helpers.
- [x] **Correlation context** (`src/common/log_context.hpp` or `src/common/logging.hpp`)
  - [x] Implement `thread_local LogContext` (`conn_id`, `txn_id`, `query_id`, `workload_tier`) and RAII `ScopedLogContext`.
  - [x] Wire `ScopedLogContext` at `Session` query/extended entry points and `CooperativeScheduler` task execution boundaries (propagating caller context across scheduled worker hops).
- [x] **Dual-track pipeline & safe encoding** (`src/common/logging.cpp`, `src/server/cli_config.cpp`)
  - [x] Add `QuoteLogValue()` (escapes `\`, `"`, collapses `\r\n\t`/control bytes, UTF-8-safe truncation) and route `FormatSqlForLog()` and all `msg="..."` fields through it.
  - [x] Add `--log-format=text|json` (`ROCKSQL_LOG_FORMAT`) and `--log-components` (`ROCKSQL_LOG_COMPONENTS`).
  - [x] Enable bounded `spdlog::async_logger` (`overrun_oldest`, drop counter) + sync-bypass for `ERROR`/`CRITICAL` + `flush_every(2s)` in standalone server mode, plus `ShutdownLogging()` in `main.cpp`; keep embedded default synchronous.
- [x] **Testability**
  - [x] Add `ScopedLogCapture` test helper and unit tests in `tests/unit/logging_cli_test.cpp` verifying component filtering, `ScopedLogContext` propagation, `LogRateLimiter` suppression counts, quote/newline/UTF-8 escaping, JSON validity, and drop accounting.

**Exit Criteria**: `ctest -L server_wire`, `asan-ubsan`, `tsan`, `check_layer_deps.py` pass; micro/macro OLTP benchmarks show no statistically significant regression at `INFO`.

---

### Milestone 2 — P0 Blind Spots, Error Model & RocksDB Bridge

**Goal**: Eliminate total outage blind spots, misclassified system errors, and silent error swallowing.

- [x] **Unified SQLSTATE severity mapping** (`src/common/status.hpp`, `src/server/session.cpp`)
  - [x] Implement exhaustive `SqlStateLogLevel(SqlState)` elevating `OUT_OF_MEMORY (53200)`, `DISK_FULL (53100)`, `DEADLOCK_DETECTED (40P01)`, `LOCK_NOT_AVAILABLE (55P03)`, `QUERY_CANCELED (57014)`, `IDLE_IN_TRANSACTION_SESSION_TIMEOUT (25P03)`, `TOO_MANY_CONNECTIONS (53300)`, `CONFIGURATION_LIMIT_EXCEEDED (53400)`, `ADMIN_SHUTDOWN (57P01)`, and `SEQUENCE_GENERATOR_LIMIT_EXCEEDED (2200H)` to `WARN` (rate-limited where appropriate).
- [x] **Fail-stop & data-integrity critical logs**
  - [x] `src/txn/txn_manager.cpp`: emit `CRITICAL` on `wal_sync_poisoned_ = true` (Stage 2 `SyncWAL` failure, large-txn/DDL rollback failure) and `ERROR` on Stage 1 `WriteBatch` failure.
  - [x] `src/execution/point_executor.cpp`: emit `ERROR` when secondary index points to a missing table row (with `table_id`, `index_id`, `read_sid`).
  - [x] `src/storage/rocks_engine.cpp`: emit `ERROR` on UDT timestamp decode failure in `Timestamp()`, and `ERROR`/`WARN` on non-OK `db->Close()`.
  - [x] `src/common/memory_pool.cpp`: emit `ERROR` on `new (std::nothrow)` OS heap failure; wrap `elastic_cfg_.resize_fn` in `try/catch` with `ERROR` + rollback instead of `std::terminate()`.
- [x] **RocksDB bridge** (`src/storage/rocks_engine.cpp`)
  - [x] Attach `RocksSpdlogLogger` (`WARN_LEVEL+` → `STORAGE`) and `RocksEventListener` (`OnStallConditionsChanged`, `OnBackgroundError`, `OnErrorRecoveryCompleted`, `OnFlushCompleted`/`OnCompactionCompleted`).
- [x] **Eliminate all P0 silent error swallows**
  - [x] `src/common/cooperative_scheduler.cpp`: log `ERROR` in `FinishSpawnWorker` catch blocks and `GeneralWorkerLoop`/`ControlWorkerLoop` uncaught exception catches.
  - [x] `src/txn/txn_write_buffer.cpp`: log `ERROR` if `UnwindUndoTo` fails in `abort_partial_commit`; `WARN` if `MaybeSpillBoundary` fails.
  - [x] `src/catalog/catalog_store.cpp`: log `ERROR` on `BuildRyowSnapshot` fallback to `base`.
  - [x] `src/columnar/columnar_manager.cpp`: log `ERROR` on manifest/PAX/delete-map corruption or XXH3 checksum mismatch before Branch 3 rebuild (distinguishing bitrot from GC-lag rebuild); log `WARN` on `WaitForVisibleTs` `SyncOneReplica` failure and per-replica errors in `FlushAllReplicas()`.
  - [x] `src/server/database.cpp`: replace `(void)` swallows in `~Database()`, `RunVacuumBody()`, and `RunAutoAnalyzeBody()` with `LogIfError`.
  - [x] `src/common/io/spill_engine.cpp`, `src/common/io/sorted_spill_file.cpp`, `src/ddl/ddl_executor.cpp`, `src/catalog/stats_manager.cpp`: log `WARN`/`ERROR` on rollback `FtruncateAll` failures, non-`ENOENT` `::unlink`/`fs::remove_all` failures, and `cf_sys` stats persistence failures.

**Exit Criteria**: Automated tests via `ScopedLogCapture` assert logs for `wal_sync_poisoned_`, deadlock/`53200`/`53100` at `INFO`, PAX checksum corruption recovery, and worker spawn/exception logging.

---

### Milestone 3 — P1 Operational Lifecycle, Heartbeat & Runtime Operability

**Goal**: Make production incidents (slow restarts, lock contention, GC lag, OOM/spill, columnar staleness, DDL audits) diagnosable directly from server logs and tunable without restart.

- [x] **Startup recovery & graceful shutdown visibility**
  - [x] `src/storage/rocks_engine.cpp`: `INFO` on open/WAL recovery duration & recovered watermark; `WARN` on UDT `full_history_ts_low` cross-CF crash harmonization.
  - [x] `src/txn/txn_manager.cpp`: `WARN`/`INFO` on `RecoverPendingLargeTxns` and runtime chunked-commit emergency rollbacks (counts, `pending_ts`, `restore_ts`, elapsed ms).
  - [x] `src/catalog/catalog_store.cpp`, `deferred_drop_queue.cpp`, `sequence_manager.cpp`: startup recovery summary (`INFO`), OID/`_rowid` exhaustion (`ERROR`), orphaned `cf_sys` key skips (`DEBUG`), null `columnar_drop_cb_` (`WARN`).
  - [x] `src/server/database.cpp`: phased `~Database()` shutdown timing logs (`OPS` `INFO`).
- [x] **Concurrency, GC, Group Commit & ChangeStream diagnostics**
  - [x] `src/txn/lock_manager.cpp`: `WARN` on deadlock (victim/blocker `txn_id` + `pid`, `table_id`, mode) and `lock_timeout`; `INFO`/`DEBUG` on row-to-table escalation.
  - [x] `src/txn/ssi_manager.cpp`: `WARN`/`DEBUG` on predicate & write-set table escalation and SSI abort pattern (`pattern_a/b/c`, `doomed`, peer `txn_id`s).
  - [x] `src/txn/txn_manager.cpp`: rate-limited `WARN` on slow `SyncWAL()` stalls (using existing `sync_elapsed_us`).
  - [x] `src/server/database.cpp`: rate-limited `WARN` when MVCC GC is pinned beyond lag/deferred-drop thresholds or when `kColumnarGcLagGuardTs` forces GC past `min_applied`.
  - [x] `src/txn/change_stream.cpp`: `WARN` on `PublishOversizedLocked` and eviction-triggered `RESYNC_REQUIRED`.
- [x] **HTAP Governance (Memory / Spill / Scheduler)**
  - [x] `src/common/memory_pool.cpp`: `INFO`/`DEBUG` on elastic BlockCache shrink/grow; rate-limited `WARN` on `OLTP_SHIELDED` bypass/exhaustion, `53200` tier snapshot, and `ForceReserve` overshoot past `global_limit_`.
  - [x] `src/common/io/spill_engine.cpp`: rate-limited `WARN` on `53100` quota breach, unexpected Zstd errors, eviction failure, and prolonged `ThrottleWrite` waits; `ERROR` on spill I/O & decompression corruption.
  - [x] `src/common/cooperative_scheduler.cpp` & `src/server/resource_scheduler.cpp`: rate-limited `WARN` on `QUEUE_FULL`, elastic `max_threads` saturation, stranding-prevention wakes, `AUTO-ANALYZE` submission drops, and stalled maintenance ticks; `INFO` on `ReconfigureLimits`; `try/catch` guard around `GcLoop`.
- [x] **Columnar replica full lifecycle**
  - [x] `src/columnar/columnar_replica.cpp`, `columnar_manager.cpp`, `columnar_scan_session.cpp`: `INFO` on backfill start/finish, activation/disable, compaction completion, and `TRUNCATE`; `WARN` on live `RESYNC_REQUIRED` full rebuild, catch-up lag timeout (`fallback=row_store`), and `LiveSegment` unlink failures; `DEBUG` on routine delta flushes and Phase-3 compaction aborts.
- [x] **DDL & Admin Audit Trail**
  - [x] `src/ddl/alter_table_executor.cpp`: `INFO` on `ALTER TABLE` start/completion (actions, instant vs. full rewrite, rows, `elapsed_ms`), columnar replica enable/disable; `WARN` on unexpected rewrite fallback (`kMaxSchemaHistoryVersions`), PK-rewrite disk spill, and $O(N \times M)$ FK fallback scan (`VerifyChildRowMatchesParentFk`).
  - [x] `src/ddl/ddl_executor.cpp`: add `INFO` audit logs for `TRUNCATE [CASCADE]`, `DROP SCHEMA [CASCADE]`, `CTAS`, `CREATE/DROP VIEW/TYPE/SCHEMA/STATISTICS`, and include concrete object names + cascade counts in `DROP TABLE`/`DROP INDEX`.
  - [x] `src/server/metadata_lock_planner.cpp`: `WARN` on MDL wait failures and `AcquireClosureMdl` retry exhaustion; `DEBUG` on retries.
  - [x] `src/common/session_activity.cpp`: `AUDIT` `INFO` on `pg_cancel_backend` / `pg_terminate_backend` (matching wire `CancelRequest`).
- [x] **Health Heartbeat & Runtime GUC Operability**
  - [x] Add active-only 60s `health_summary` (`OPS` `INFO`) driven by existing snapshot providers.
  - [x] Add `log_min_duration_statement` (session `USERSET`, synchronized with `slow_query_ms`), `rocksql.log_level`, `rocksql.log_components` GUCs, optional `SIGHUP` log reopen in `main.cpp`, and `pg_catalog.rocksql_log_stats`.

**Exit Criteria**: Full E2E (`tests/e2e/`) + `SIGKILL` recovery suite + new GUC & log-format E2E tests pass; `docs/operations-and-observability.md` updated with new CLI flags, GUCs, and log schema.

---

### Milestone 4 — P2 Deep Execution / Optimizer Diagnostics & Flight Recorder

**Goal**: Diagnose sudden plan regressions, runtime execution degradations, and rare multi-threaded bugs without reproducing under `EXPLAIN ANALYZE`.

- [x] **Execution engine diagnostics** (`EXEC`)
  - [x] `src/execution/operators/adaptive_join.cpp`, `pipeline.cpp`, `parallel_gather.cpp`: `DEBUG` on AQE-1/AQE-4; `INFO`/`DEBUG` on AQE-2 (`INLJ -> HashJoin`); `WARN` on memory-budget serial fallback (`TryInitParallelGather`), `SubmitAsync` backpressure, and discarded secondary non-cancel worker errors; `ERROR` on DAG cycle dump (`dag_scheduler.cpp`).
  - [x] `src/execution/operators/hash_join_spill.cpp`, `hash_join_build.cpp`, `sort.cpp`, `hash_agg_*.cpp`, `window*.cpp`: `DEBUG` on initial operator spill activation; `WARN` on `skew_slice_mode`, `kMaxPartitionDepth` hit, and multi-pass external sort compaction.
- [x] **Optimizer & Plan Cache diagnostics** (`OPTIMIZER`)
  - [x] `src/optimizer/join_order.cpp`, `join_hypergraph.cpp`: `WARN` on DPhyp budget exhaustion / GOO fallback / AST-order fallback / `> 64`-leaf hypergraph folding; `DEBUG` on Pareto/interesting-order pruning.
  - [x] `src/optimizer/optimizer.cpp`: `WARN` on Stage 2 rewrite non-convergence (`max_iters`); `ERROR` on unexpected null plan from a pass.
  - [x] `src/optimizer/psp_dispatcher.cpp`, `src/server/plan_cache_manager.cpp`: `WARN` on `kMaxPspVariants` eviction thrashing and `kMaxTrackedParams` truncation; `DEBUG` on PSP bucket/hit/miss and session plan cache eviction/invalidation.
  - [x] `src/optimizer/constant_folding.cpp`, `cost_model_*.cpp`: `WARN` (once) on unset `DefaultConstEvalFn`; `DEBUG` on missing-stats `kDefaultTableRows` fallback.
- [x] **In-Memory Flight Recorder** (`src/common/flight_recorder.{hpp,cpp}`)
  - [x] Lock-free per-shard/global ring buffer (~2–4 MiB default) recording compact binary/tagged events (`ts`, `tid`, `comp`, `conn_id`, `txn_id`, `qid`, `event_code`, 2–3 numeric args).
  - [x] Auto-dump to log/file on `CRITICAL` (`wal_sync_poisoned_`, storage corruption) and expose `SELECT rocksql_dump_diagnostics()` admin function (plus `pg_catalog.rocksql_flight_recorder` virtual view).

**Exit Criteria**: Zero measurable overhead on `benchmarks/` macro suite with Flight Recorder enabled; targeted tests verify DPhyp fallback, skew-slice, AQE-2, and Flight Recorder dump output.

---

## 4. Contributor Logging Conventions (Ongoing Standard)

Once Milestone 1 lands, all new code must follow these rules:

| Level | Semantics | Examples |
| :--- | :--- | :--- |
| `CRITICAL` | Process/database fail-stop or unrecoverable durability breach | `wal_sync_poisoned_`, fatal registry init failure |
| `ERROR` | Data corruption, I/O failure, uncaught exception, internal invariant violation | PAX XXH3 mismatch, index-row orphan, RocksDB `OnBackgroundError`, `new(nothrow)` OOM, thread spawn failure |
| `WARN` | Recoverable anomaly, resource exhaustion, contention, silent degradation, slow threshold | Deadlock, lock timeout, `53200`/`53100`, `QUEUE_FULL`, slow query, slow `SyncWAL`, GC pinned, `fallback=row_store`, DPhyp→GOO fallback, `RESYNC_REQUIRED`, RocksDB write stall |
| `INFO` | Major lifecycle & audit events (low frequency) | Server/DB open & phased shutdown, recovery summaries, DDL & admin cancel/terminate audit, backfill/compaction completion, `VACUUM`/`AUTO-ANALYZE`, 60s active health summary |
| `DEBUG` | Per-query / per-transaction / internal decision trace | `query_complete`, `txn_begin`/`commit`/`rollback`, spill start, AQE-1/4, PSP hit/miss, routine flushes, missing-stats fallback |
| `TRACE` | Wire protocol frames & fine-grained protocol stepping | `wire_parse`, `wire_bind`, `wire_execute`, `wire_sync` |

**Field & Code Rules**:
- Every log starts with a stable snake_case `event_name` followed by `key=value` fields (no ad-hoc sentence prefixes like `"StatsManager: ..."`).
- All string values containing user/external input or error messages **must** pass through `QuoteLogValue(...)`.
- High-frequency `WARN`/`INFO` sites **must** use `RSQL_LOG_EVERY_N_MS(...)`.
- Never use `(void)` to discard a `Status` from a fallible operation; use `LogIfError(...)` or document explicitly why failure is impossible/benign.
