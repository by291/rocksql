# Phase 6.2 Design Spec: Zero-Overhead OLTP Hot Path, RocksDB Cost Calibration & Smart PlanCache/RF Gates (H5 & H6)

- **Date**: 2026-12-06
- **Status**: Approved (User confirmed Option B + Builder-Checked Spec)
- **Roadmap Reference**: [HTAP Architecture Hardening Roadmap](2026-12-06-htap-architecture-hardening-roadmap.md) — Phase 6.2 (Resolves **H5, H6**)
- **Baseline**: Phase 6.1 complete (`aef61af` on local `main`: H1–H4 complete, 820/820 non-E2E + 94/94 live wire E2E passing).
- **Code Style Contract**: Clean logical blank lines + detailed English comments explaining invariants, lock/lifetime safety, and HTAP trade-offs; native inline TDD; strictly 0 compiler warnings (`-Wall -Wextra -Wpedantic`), 0 `dynamic_cast` in `src/execution/pipeline.cpp`.

---

## 1. Intent & Why

Phase 6.1 stopped active OLAP interference against OLTP (Block Cache eviction, full-DB compaction stalls, CPU starvation, and blocking Catalog I/O). However, OLTP queries themselves still pay severe **OLAP architectural taxes** even on an idle system:

- **H5 (IndexScan, Cost Model, Runtime Filter & PlanCache Taxes)**:
  1. `PhysicalIndexScan::SupportsParallel()` returns `true` for 1-row `WHERE pk = $1` lookups, causing `Pipeline` to allocate `IndexScanGlobalState`, evaluate bounds and encode `point_keys` **twice**, drop the parallel state, and fall back to sequential execution — which itself calls `txn_->MultiGet()` (heap vector + sort) instead of direct `txn_->Get()`.
  2. `CostModel::EstimateIndexScanCost()` prices clustered PK range scans at `1.2` (`index_covering_row_cost`) vs `1.0` (`seq_page_cost`) and omits parallel scan speedup, while `LogicalSubtreeHasParallelSource()` hardcodes `INDEX_SCAN` as non-parallel (`false`), disagreeing with `PhysicalSubtreeHasParallelSource()` (`!preserve_order`).
  3. `AttachRuntimeFiltersRec()` attaches Runtime Filters unconditionally with zero probe-row threshold — paying RF build/publish/probe setup even on tiny OLTP probes or 1-row PK `IndexScan`s.
  4. `PspDispatcher` requires non-empty MCVs for `EQ` predicates; because unique PK columns have empty MCVs (`any_duplicate == false` in `stats_analyzer.cpp`), `WHERE pk = $1` is forced through 5 custom-plan warmup compilations on every new prepared statement and again after every `AUTO-ANALYZE` (which unconditionally bumps `stats_versions_[tid]`).
- **H6 (Optimizer, Wire-Hop, Allocation, Boxing & Late-Materialization Taxes)**:
  1. Single-table OLTP queries run the full 4-stage OLAP optimizer including Stage 2 fixed-point rewrites and two `ComputePlanRewriteSignature()` tree hashes (heap-encoding every constant via `KeyCodec::EncodeValueAsc`).
  2. Simple Query single-statement `SELECT` bounces **4 times** across `WorkerPool` (Parse -> Start -> Fetch -> empty EOF check), and DML bounces **3 times**; Extended Query `Parse` binds + builds a `LogicalPlan` solely to extract column metadata and throws both away, causing one-shot `Parse->Bind->Execute` to double-bind.
  3. `TxnWriteBuffer` eagerly configures 4 spill stores (4–8 heap allocations + 4 `fmt::format` calls) on every read-only transaction; `MakeEffectiveExecContext` unconditionally `std::make_shared`s 5 objects (`ExecContext` + 4 registries), and `OpenStreamingQuery` calls `BuildEffectiveExecContext` twice.
  4. `Pipeline` and `ExpressionState` eagerly allocate 1024-slot `DataChunk` / `VectorBuffer` arrays (~200–300 KiB per 10-column query) even for 1-row PK lookups and 1-row `INSERT VALUES`.
  5. `UPDATE` and `DELETE` force `MakeFullTableGet` and box all `total_cols` columns into `std::vector<Value>` (`UPDATE` deep-copies the full row, re-encodes `old_pk_key` twice, and rebuilds `ExpressionState` on every chunk); `PhysicalSeqScan` two-stage late materialization allocates and destroys up to 1024 `std::string`s per batch.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Eliminate **H5** and **H6** structural taxes so 1-row OLTP point lookups, small `LIMIT`/`VALUES`, and wide-table PK `UPDATE`/`DELETE` execute with minimal CPU hops, zero wasted parallel probes, minimal heap allocations, and accurate RocksDB PK costing.
- Preserve **100% SQL, MVCC, SSI, EPQ (`READ COMMITTED`), FK, `CHECK`, `RETURNING`, `EXPLAIN (ANALYZE, BUFFERS)`, and wire-protocol compatibility**.

### Non-Goals
- Do NOT introduce a separate column-store engine or change on-disk `cf_data`/`cf_meta` encoding formats.
- Do NOT implement Phase 6.3 (`MemoryManager` arbitration/floor) or Phase 6.4 (sharded `LockManager`/`SsiManager`, `cf_index`, native `DB::MultiGet`).
- Do NOT change PostgreSQL wire protocol message formats or break `DEFERRABLE` / `SERIALIZABLE` / transactional DDL overlay isolation.

### Anti-Goals (Failure Modes to Avoid)
- **No duplicated DML transaction engine**: Do NOT fork a second mini-executor for PK `UPDATE`/`DELETE` that duplicates row locking, EPQ, SSI, CHECK, FK, and secondary index maintenance.
- **No dangling `TxnIterator::Value()` views**: Never store raw `std::string_view` / `rocksdb::Slice` from `TxnIterator::Value()` across `iter_->Next()` (invalidated by RocksDB block unpinning, backward `db_value_` reuse, and spilled `TxnWriteBuffer` entry reuse).
- **No `DataChunk` capacity overruns**: Never initialize a small-capacity `DataChunk` unless every source and operator in that pipeline respects `chunk->capacity()` and `DataChunk::SetCardinality` invariants.
- **No stale cached plans across DDL / `search_path` / `timezone` / explicit `ANALYZE`**: Cached `BoundStatement` / Generic Plans MUST strictly validate `ddl_epoch`, `search_path`, `timezone`, `param_types`, active overlay, and `stats_versions`.

---

## 3. Architectural Approaches Considered & Selected

### Decision 1: Wire Protocol Hop Consolidation & Extended Query Bind Reuse
- **Approach A (Conservative)**: Add `has_more_statements` to `SimpleStatementStart` to drop Hop 4 only (4->3 hops for `SELECT`, 3->2 for DML); keep Extended Query `Parse` discarding `BoundStatement`. Low risk, but leaves 2–3 unnecessary `WorkerPool` round-trips on every single-statement Simple Query OLTP request.
- **Approach B (Selected — Single-Hop Simple Query Fusion + Validated `Parse` Bind Cache)**:
  - Add `Session::ExecuteSimpleQueryFirstStep(std::string_view sql)` that fuses `Parse + Start + FirstBatch/DML` into **1 `WorkerPool` hop** for the common single-statement OLTP case (both point `SELECT` that finishes in batch 1 and non-streaming DML/DDL/SET/TXN). If statement 1 streams past batch 1 or `stmts.size() > 1`, seamlessly continue via `FetchNextSimpleWireBatch` / `StartNextSimpleStatement`, with `has_more_statements` also eliminating the trailing empty EOF hop on multi-statement scripts.
  - Retain `Parse`'s validated `BoundStatement` (plus `ddl_epoch`, `search_path`, `timezone`, `param_types`, and `is_unique_pk_point_eq` flag) inside `PreparedStatement` so one-shot `Parse->Bind->Execute` and run #1 of named statements skip redundant `Binder::BindWithParams` when unchanged, while still acquiring fresh execution-time MDL for DDL safety.

### Decision 2: Wide-Table PK `UPDATE` / `DELETE` Optimization
- **Approach A (Separate Bypass Mini-Executor)**: Bypass `Pipeline` for single-table `UPDATE/DELETE WHERE pk = const`. Marginally fewer virtual calls, but duplicates locking, EPQ, SSI, CHECK, FK, index updates, and Halloween semantics across two divergent engines.
- **Approach B (Selected — Unified Pipeline Low-Boxing & Column Pruning)**:
  - Keep **one** authoritative execution path and remove every OLAP tax along it:
    1. Optimizer single-table fast path bypasses Stage 2/3 OLAP rewrites and double signature hashing.
    2. `PhysicalIndexScan` uses direct `txn_->Get()` for 1-key lookups + adaptive small `DataChunk`/`ExpressionState` capacity (`cap <= 16`).
    3. `LogicalDelete` / `PhysicalDelete` prune untouched columns when no secondary indexes, incoming FKs, or `RETURNING` reference them (only decoding PK + required columns, never boxing unused wide columns).
    4. `PhysicalUpdate` caches a persistent `ExpressionExecutor` for `assignments_`, reuses Phase 1's encoded `old_pk_key`, and encodes live rows directly from `(chunk, assigned_vecs)` via `RowCodec::EncodeLiveRowFromChunk` on the streaming uncontended path (eliminating `old_row_buf` + `new_row_buf` full-row `Value` boxing).

---

## 4. Detailed Component Design

### H5.1 — `PhysicalIndexScan`: Static Parallel Gate, Cached Bounds & Direct `txn_->Get()`
- **Files**: `src/execution/operators/scan_operators.hpp`, `src/execution/operators/index_scan.cpp`
- **Static `SupportsParallel()` Gate**:
  - Update `PhysicalIndexScan::SupportsParallel()` to return `false` whenever `spec_.AllPointLookups() && spec_.ranges.size() < kMinParallelIndexPointKeys` (`256`).
  - Because `ApplyRuntimeFiltersToRangesShared` can only prune point ranges (exact IN-list expansion requires `!rng.is_point_lookup` and `kMaxExactRfKeys = 128 < 256`), this static check is 100% lossless and eliminates all `IndexScanGlobalState` allocation, double bound evaluation, and double key encoding on 1-key and small `IN (...)` lookups.
- **Eliminate Double Bound Evaluation on Range-Scan Parallel Fallback**:
  - In `CreateGlobalSourceState()`, if the non-point range path computes `resolved` and decides `initial_ranges.size() <= 1` (`effective_workers_cap = 1`), persist the evaluated `resolved_ranges_`, `active_rfs_`, and `bounds_evaluated_ = true` back onto `this` (safe because `Pipeline` sources are single-use per execution and `CreateGlobalSourceState` is never called by INLJ inner probes). Subsequent sequential `GetData()` skips `EvaluateSpecRanges()` completely.
- **Direct `txn_->Get()` for 1-Key Point Lookups**:
  - In `PhysicalIndexScan::GetDataPointLookup()`: when `slice_len == 1` (single-key PK or single-key unique secondary point lookup), call `txn_->Get(point_keys_[point_cursor_])` directly instead of constructing `std::vector<std::string_view>` and calling `txn_->MultiGet()`.
  - For a 1-key non-covering unique secondary index lookup (`pk_keys.size() == 1`), likewise fetch the base row via `txn_->Get(pk_key)` directly.
  - Telemetry parity: `txn_->Get()` already exercises `ScopedRocksPerfGuard` (`rocksdb::get_perf_context()`), so `EXPLAIN (ANALYZE, BUFFERS)` reports accurate `block_cache_hit` / `cache_miss` / `internal_key_skipped` counters. No existing test asserts `multiget_calls` on 1-key lookups.
- **Respect `chunk->capacity()`**:
  - Clamp `batch_cap` in `GetDataPointLookup()` and `GetDataRangeScan()` to `chunk->capacity()` (when `chunk->capacity() > 0`) in addition to `max_batch_rows_` and `kStandardVectorSize`.
  - Override `PreferredBatchCapacity()`: return `spec_.ranges.size()` when `spec_.AllPointLookups() && !spec_.ranges.empty() && spec_.ranges.size() <= 16`; otherwise if `max_batch_rows_ > 0 && max_batch_rows_ <= 16`, return `max_batch_rows_`; else `kStandardVectorSize`.

### H5.2 — RocksDB Clustered PK Cost Calibration & Parallel Source Parity
- **Files**: `src/optimizer/cost_model_logical.cpp`, `src/optimizer/cost_model_physical.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/optimizer_context.hpp`, `src/execution/aqe_safety_gates.cpp`
- **Clustered PK Range Row Cost (`1.0` vs `1.2`) + Parallel Scan Modeling**:
  - In `CostModel::EstimateIndexScanCost(...)`: add `bool is_pk_range = false` and `uint32_t max_parallel_workers = 1` (defaulted so existing callers stay source-compatible, and passed by `cost_model_logical.cpp`, `cost_model_physical.cpp`, and `index_selection.cpp`).
  - For PK range scans (`!spec.index.has_value() && !is_pk_point_get`): price sequential scan rows at `params.seq_page_cost` (`1.0`, matching `SeqScan` on the exact same clustered RocksDB `cf_data` SST keyspace) instead of `params.index_covering_row_cost` (`1.2`). Secondary covering index scans retain `index_covering_row_cost` (`1.2`), and PK point gets retain `point_get_cost` (`1.5`).
  - When `!is_pk_point_get && !preserve_order && max_parallel_workers > 1 && est_rows >= params.min_parallel_rows`, apply the same Amdahl parallel speedup (`min(scan_cost, parallel_setup_cost + scan_cost / AmdahlSpeedup(dop))`) as `EstimateSeqScanCost`, preventing `SelectIndexesForFilterGet` from rejecting a selective PK range scan in favor of a 100% full-table `SeqScan` simply because `SeqScan` received parallel cost credit while `IndexScan` did not.
- **Logical / Physical / AQE Parallel Source Parity**:
  - Update `LogicalSubtreeHasParallelSource()` (`cost_model_logical.cpp`) so `LogicalPlanKind::INDEX_SCAN` returns `!(scan.spec.AllPointLookups() && scan.spec.ranges.size() < kMinParallelIndexPointKeys)` instead of unconditionally returning `false`. *(Builder call: `LogicalIndexScan` intentionally remains without a `preserve_order` field because sort/agg order elision is a physical property determined only in `PhysicalOptimizer`.)*
  - Update `PhysicalSubtreeHasParallelSource()` (`cost_model_physical.cpp`) AND `IsParallelSeqScanSubtree()` (`src/execution/aqe_safety_gates.cpp:466`) to match: `!scan.preserve_order && !(scan.spec.AllPointLookups() && scan.spec.ranges.size() < kMinParallelIndexPointKeys)`.

### H5.3 — Runtime Filter Minimum Probe-Row Gate
- **Files**: `src/optimizer/runtime_filter_pushdown.cpp`
- **Threshold Rule (`kMinRfProbeRows = 256.0`)**:
  - In `AttachRuntimeFiltersRec`, after tracing `targets` for a `PhysicalHashJoinNode`, skip attaching a `RuntimeFilterProbeSpec` to any individual `target.scan_node` when:
    1. `target.scan_node->kind == PhysicalPlanKind::INDEX_SCAN` AND `spec.AllPointLookups() && spec.ranges.size() < 256` (a 1-row or small point lookup never benefits from Bloom/bitset construction), **OR**
    2. `target.scan_node->estimated_rows < 256.0` **AND** the build side is NOT estimated to be empty/ultra-selective (`hj.children[0]->estimated_rows >= 1.0` — preserving empty-build `IsAlwaysFalse()` short-circuiting on small analyzed test tables while skipping RF on tiny OLTP probe scans with non-empty builds; note un-analyzed `SeqScan` tables have `estimated_rows = kDefaultTableRows = 1000.0 >= 256.0` so un-analyzed tests remain unaffected).
  - If all targets for a join key are filtered out, do not emit the corresponding `RuntimeFilterBuildSpec` on `hj` (nor any composite RF).
  - Add a named constant `inline constexpr double kMinRfProbeRows = 256.0;` so unit tests can assert exact boundary behavior.

### H5.4 — Unique-PK Instant Generic Plan Cache & Smart `AUTO-ANALYZE` Invalidation
- **Files**: `src/optimizer/psp_dispatcher.{hpp,cpp}`, `src/server/session_plan_cache.cpp`, `src/server/session.hpp`, `src/catalog/catalog.{hpp,cpp}`, `src/server/database.cpp`, `tests/integration/plan_cache_test.cpp`
- **Instant Generic Plan Adoption for Unique-PK Equality (`0` Warmup Runs)**:
  - Add a lightweight helper `IsGuaranteedUniquePkPointLookup(const BoundStatement& stmt)` (in `session_plan_cache.cpp` or `psp_dispatcher.cpp`): returns `true` iff `stmt` is a single-table `SELECT` / `UPDATE` (without `FROM`) / `DELETE` (without `USING`) with NO joins, CTEs, subqueries, aggregates, windows, or `OR` predicates, whose top-level `WHERE` conjuncts contain `pk_col = $p` (or `pk_col = const`) covering **all** primary key columns of the table (with no `LIKE`/`ILIKE`/range/type-cast preventing PK point lookup).
  - In `Session::PreparePlanForExecution()` under `PlanCacheMode::AUTO`: if PSP is not sensitive AND `IsGuaranteedUniquePkPointLookup(bound)` is `true`, skip the 5-run custom warmup (`kCustomPlanWarmupCount`), immediately compile and cache `generic_plan` on run #1, and reuse it on runs #2+ (`0` custom warmup runs!).
  - Update `tests/integration/plan_cache_test.cpp` section `(b)` to verify the 5-custom-warmup -> 6th-generic-adopt behavior on a non-PK equality predicate (`WHERE payload = $1` or non-unique indexed column) AND add an explicit assertion verifying `WHERE id = $1` (unique PK equality) adopts Generic Plan on run #1 (`custom_plan_executions == 0`, `generic_plan_executions == 1`).
- **Per-Table Smart `AUTO-ANALYZE` Stats Version Bumping & Single-Check Validation**:
  - Add `bool force_bump_version = true` parameter to `Catalog::UpdateTableStats(...)`.
    - Manual SQL `ANALYZE` (`session_ddl.cpp`) passes `force_bump_version = true` — always increments `stats_versions_[tid]` (100% preserving explicit `ANALYZE` invalidation tests).
    - `AUTO-ANALYZE` (`Database::RunAutoAnalyzeInternal`, covering both background `AutoAnalyzeLoop()` and `RunAutoAnalyzeOnce()` so unit/integration tests exercise the exact same path) passes `force_bump_version = false`: always updates and persists `stats_by_table_id_[tid]` in place (so fresh prepares use fresh stats), while only incrementing `stats_versions_[tid]` when stats changed materially:
      1. No prior stats existed, OR
      2. `row_count` crossed `0` or changed by `>= 20%` (`|new_rows - old_rows| * 5 >= old_rows`), OR
      3. `columns.size()` or `extended_stats.size()` changed, OR
      4. Any column's `ndv` shifted by `>= 2x` (or crossed `0`), OR any column's `mcv.empty()` flipped or top-1 MCV frequency shifted by `>= 0.05` (`PspStatementProfile::kMinMcvFreq`).
      Steady-state OLTP updates no longer thrash prepared statement caches every 5 seconds, while genuine data skew shifts still invalidate stale plans.
  - Deduplicate `stats_versions_match()` in `session_plan_cache.cpp` so `Catalog::GetTableStatsVersion(tid)` is queried **at most once** per referenced table per `PreparePlanForExecution` call (instead of twice for `gp` + `warmup_tracked`).

---

### H6.1 — Logical Optimizer Single-Table OLTP Fast-Path Bypass
- **Files**: `src/optimizer/optimizer.cpp`
- **Fast-Path Detection (`IsSimpleSingleTableOltpPlan(const LogicalPlanNode* root)`)**:
  - Single O(nodes) linear walk returning `true` iff:
    - Every node in the tree is strictly linear (<= 1 child) and in `{PROJECTION, FILTER, LIMIT, LOCK_ROWS, UPDATE, DELETE, INSERT, VALUES, GET}`.
    - No `Filter` sits above `Projection` (so predicate pushdown is unnecessary).
    - No `BoundSubqueryExpr` exists in any attached expression (`Filter`, `Projection`, `Update.assignments`, `Update/Delete.where_predicate`, `Values.rows`, `Limit`/`Offset`).
    - `UPDATE`/`DELETE` has `!has_from_clause`.
    - If a `LogicalGet` is present and `ctx.config.enable_constraint_rewrites` is true, its `table->check_constraints.empty()` (preserving 3VL `CHECK` contradiction pruning tests whenever a table defines `CHECK` constraints).
    - If a `LogicalFilter` is present, its predicate must consist strictly of a single comparison or `AND`-conjunction of simple `col <op> const/param` comparisons where:
      - `<op>` is in `{EQ, LT, LTE, GT, GTE}` (explicitly excluding `BoolOp::OR` (`IN` lists), `NEQ` (`NOT IN` chains & `NOT IN (..., NULL)` folding), `IS NULL` / `IS NOT NULL` (`NOT NULL` contradiction folding), and `col1 = col2` join/EC equalities), AND
      - each referenced `col_idx` appears at most once across the `AND` conjuncts (excluding same-column contradictions like `id = 1 AND id = 2` or `id = 5 AND id > 5` handled by `EquivalenceClassSet`).
      This guarantees 100% plan-shape and semantic parity with `ConstraintRewrites`, `EquivalenceClass`, and `RewriteLargeInListsInPlan` while matching single-table PK point lookups (`WHERE pk = $1`, composite PK `WHERE k1 = $1 AND k2 = $2`), single-bound range probes, `INSERT VALUES`, and PK `UPDATE`/`DELETE`.
- **Fast-Path Pipeline**:
  - Runs strictly:
    1. `FoldConstantsAndSimplifyPlan(plan.get())` (1 pass)
    2. `SelectIndexesInPlan(std::move(plan), ctx)`
    3. `PruneColumnsInPlan(plan.get())` + `FinalizeCoveringFlags(plan.get())`
  - Skips `DecorrelateSubqueries`, the entire Stage 2 fixed-point loop + double `ComputePlanRewriteSignature()` (and its `KeyCodec::EncodeValueAsc` heap allocations), Stage 2.5 (`OptimizeCteDecisions`, `ApplyEagerAggregation`), and Stage 3 (`ReorderJoins`, `RewriteLargeInLists`).
  - Populates `ctx.stats` (`rewrite_iterations = 0`, `rewrite_converged = true`) when `ctx.stats != nullptr`.

### H6.2 — Single-Hop Simple Query Fusion & Extended Query `Parse` Bind Reuse
- **Files**: `src/server/session.hpp`, `src/server/session_streaming.cpp`, `src/server/session_extended.cpp`, `src/server/session_plan_cache.cpp`, `src/server/wire/pg_connection.cpp`
- **Simple Query Single-Hop Execution (`ExecuteSimpleQueryFirstStep`)**:
  - Add `struct SimpleFirstStepResult` and `Result<SimpleFirstStepResult> Session::ExecuteSimpleQueryFirstStep(std::string_view sql)` combining `BeginSimpleQueryStream` + `StartNextSimpleStatement` + (for streaming statements) the first `FetchNextSimpleWireBatch` inside **one** `WorkerPool` task.
  - Wire ordering invariants preserved identically:
    - If the first statement is a streaming `SELECT` / `DML RETURNING` and batch 1 fails, NO `RowDescription` (`'T'`) is written (error deferral preserved).
    - If batch 1 succeeds, `PgConnection` writes `RowDescription` (`'T'`) + `batch.wire_bytes` (which already contains `DataRow`s + `CommandComplete` if `finished == true`).
    - `has_more_statements` is returned on both `SimpleFirstStepResult` and `SimpleStatementStart`. When `finished && !has_more_statements`, `Session` clears `simple_stream_` before returning, and `PgConnection` jumps directly to `ReadyForQuery` (`'Z'`) — **1 total `WorkerPool` hop** (down from 4 for `SELECT`, 3 for DML)!
    - Multi-statement scripts (`a; b;`) and multi-batch large `SELECT`s seamlessly continue via the existing `FetchNextSimpleWireBatch` / `StartNextSimpleStatement` loops, stopping immediately when `!has_more_statements` (zero trailing empty EOF hop).
    - `SyncReportedTimeZone()` runs identically before `CommandComplete` / `ErrorResponse` and `ParameterStatus` updates are flushed before `ReadyForQuery`.
    - `BeginSimpleQueryStream`, `StartNextSimpleStatement`, and `FetchNextSimpleWireBatch` remain intact for unit/streaming tests that call them directly.
- **Extended Query `Parse` Bind Reuse (Zero `BoundStatement::Clone()` Required & `Portal`-Safe)**:
  - Store `std::optional<CachedParseBind> cached_parse_bind` directly inside **`Session::PlanCacheState`** (NOT solely on `PreparedStatement`), containing `{std::unique_ptr<BoundStatement> bound; uint64_t ddl_epoch; std::vector<std::string> search_path; TimeZoneSpec tz; std::vector<LogicalType> param_types;}` captured at `Session::Parse()` (when `!has_active_overlay && !entry.parsed_ast->IsUtility()`). Because `Portal` already snapshots `plan_cache` (`std::shared_ptr<PlanCacheState>`) and `PreparePlanForExecution` already receives `PlanCacheState*`, `CloseStatement` / overwriting `""` between `Bind` and `Execute` stays 100% decoupled and safe.
  - Because `BoundStatement` is move-only (non-copyable) and custom-plan compilation mutates `bound` in-place via `SubstituteParamsInBoundStatement`:
    - When `cached_parse_bind` matches current `(ddl_epoch, search_path, tz, param_types)` and `!has_active_overlay`:
      - **Non-mutating generic builds** (`FORCE_GENERIC_PLAN`, 0-param statements, and H5.4's instant unique-PK Generic Plan): pass `*cached_parse_bind->bound` as `const BoundStatement&` directly into `Planner::CreateLogicalPlan` (and consume/release `cached_parse_bind` once `generic_plan` is cached).
      - **Mutating custom/PSP builds** (one-shot unnamed `Parse("")->Bind("")->Execute("")`, `FORCE_CUSTOM_PLAN`, and run #1 of `AUTO` / PSP): **single-use move** `std::move(cached_parse_bind->bound)` out of `PlanCacheState` (resetting `cached_parse_bind`) before calling `SubstituteParamsInBoundStatement` in-place.
    - Result: eliminates the double `Binder::BindWithParams` on EVERY one-shot `PQexecParams` / `psycopg` query AND on run #1 of EVERY named prepared statement without implementing a deep `BoundStatement::Clone()` hierarchy.
  - Execution-time `AcquireStatementMdl` is ALWAYS preserved for concurrent DDL safety.
  - Also remove the redundant `MaterializeSuspended*Portals` call at the top of `FetchPortalWireBatch` when `OpenStreamingQuery` already handles it (and remove the duplicate `BuildEffectiveExecContext` call in `OpenStreamingQuery`).

### H6.3 — Lazy `TxnWriteBuffer` Spill Stores & Lazy `ExecContext` Registries
- **Files**: `src/txn/txn_write_buffer.{hpp,cpp}`, `src/execution/pipeline_builder.cpp`
- **Lazy `TxnWriteBuffer` Spill Store Configuration**:
  - Remove eager `ConfigureSpillStores()` from `TxnWriteBuffer::TxnWriteBuffer(...)` constructor (`txn_write_buffer.cpp:549`).
  - Add `bool spill_stores_configured_ = false;` and call `EnsureSpillStoresConfigured()` strictly inside `FlushStmt()`, `FlushStmtOverrides()`, `FlushCommitted()`, and `FlushUndo()` (first spill only!).
  - Propagate `spill_stores_configured_` in move ctor/assign and reset on `Clear()`.
  - Result: **0** `spill_dir` string copies and **0** `fmt::format` allocations on every read-only transaction and every non-spilling OLTP write transaction.
- **Lazy `ExecContext` Registries in `MakeEffectiveExecContext`**:
  - Pre-scan the `PhysicalPlanNode` tree in one fast O(nodes) pass (`ScanPlanRegistryNeeds`) returning a 4-bit mask: `{needs_subquery_cache, needs_cte_registry, needs_work_table_registry, needs_runtime_filters}`:
    - `needs_cte_registry`: true if any `CTE_ANCHOR` or `CTE_SCAN` node exists.
    - `needs_work_table_registry`: true if any `RECURSIVE_UNION` or `WORK_TABLE_SCAN` node exists.
    - `needs_runtime_filters`: true if any `HASH_JOIN` has non-empty `rf_builds` or any scan has non-empty `rf_probes`.
    - `needs_subquery_cache`: true if any node expression contains a `BoundSubqueryExpr` (or if `caller_ctx->subquery_cache != nullptr`, inherit it without allocating).
  - Only call `std::make_shared<...>()` for registries actually flagged by the mask (and keep `Build` / `BuildExecutor` safe when callers pass a pre-populated registry).
  - Result: Simple OLTP queries drop from **5 `std::make_shared` calls to 1** (`effective` itself).

### H6.4 — Adaptive Small-Capacity `DataChunk` & `ExpressionState` Sizing
- **Files**: `src/execution/operator_base.hpp`, `src/planner/physical_plan.hpp`, `src/optimizer/physical_optimizer.cpp`, `src/execution/operators/{scan_operators.hpp,index_scan.cpp,values.cpp,seq_scan.cpp}`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/expression_executor.{hpp,cpp}`
- **Safe Source & Pipeline Batch Capacity Propagation (Zero `dynamic_cast`)**:
  - Add `uint64_t max_batch_rows = 0;` to `PhysicalSeqScanNode` and `PhysicalSeqScan` (mirroring `PhysicalIndexScanNode` / `PhysicalIndexScan`).
  - In `PhysicalOptimizer`'s `LogicalLimit` lowering (`src/optimizer/physical_optimizer.cpp`): when `limit` and `offset` are non-negative constants with `1 <= limit + offset <= 16`, walk down strictly through `{PROJECTION, LIMIT}` nodes (stopping immediately on any `FILTER`, `LOCK_ROWS`, `SORT`, `AGG`, `JOIN`, `DISTINCT`, etc.) and, if reaching a `PhysicalSeqScanNode` with `pushed_filter == nullptr && rf_probes.empty()` or a `PhysicalIndexScanNode` with `pushed_filter == nullptr`, stamp `max_batch_rows = std::min(existing_or_inf, limit + offset)` so `OFFSET` + `LIMIT` rows fit cleanly in batch 1 without starving upstream filters.
  - Add `virtual size_t PreferredBatchCapacity() const noexcept { return kStandardVectorSize; }` to `PhysicalSource`, and `virtual bool IsNonExpanding() const noexcept { return false; }` to `PhysicalOperator` (overridden to `true` strictly on `PhysicalProjection`, `PhysicalFilter`, `PhysicalLimit`, `PhysicalLockRows` — avoiding any `dynamic_cast` in `src/execution/pipeline.cpp`!).
  - Overrides on `PhysicalSource`:
    - `PhysicalIndexScan`: returns `spec_.ranges.size()` if `spec_.AllPointLookups() && !spec_.ranges.empty() && spec_.ranges.size() <= 16`; else if `max_batch_rows_ > 0 && max_batch_rows_ <= 16`, returns `max_batch_rows_`; else `kStandardVectorSize`.
    - `PhysicalValues`: returns `std::max<size_t>(1, rows_.size())` if `rows_.size() <= 16`; else `kStandardVectorSize`.
    - `PhysicalSeqScan`: returns `max_batch_rows_` if `max_batch_rows_ > 0 && max_batch_rows_ <= 16 && pushed_filter_ == nullptr && rf_probes_.empty()`; else `kStandardVectorSize`.
  - Clamp output rows to `std::min(chunk->capacity(), ...)` in `PhysicalIndexScan::GetDataPointLookup`, `PhysicalIndexScan::GetDataRangeScan`, `PhysicalValues::GetData`, and `PhysicalSeqScan::GetData` whenever `chunk->capacity() > 0`.
  - In `Pipeline::ComputeSequentialBatchCapacity()`: start from `source_->PreferredBatchCapacity()`; if every operator in `operators_` returns `IsNonExpanding() == true`, use that capacity (`1..16`), otherwise fall back to `kStandardVectorSize` (`1024`) so joining/expanding operators never overflow `op_chunks[i].capacity()`.
  - Apply `batch_cap` in both `Pipeline::Execute()` and `Pipeline::PullNextChunk()` for `source_chunk` and `op_chunks[i]`.
- **Lazy / Adaptive `ExpressionState` Buffer Sizing**:
  - In `InitExpressionState` (`expression_executor.cpp:1247`): initialize non-leaf `child_vecs` with capacity `0` (or `init_cap`, e.g., `16` / `0` lazy on first `EvaluateNode` since `Vector::Reset(count)` already grows cleanly to `count` on demand!).
  - In `SelectNode` (`expression_executor.cpp:2882`): allocate `state->select_pred_vec` to `count` (not `std::max(count, kStandardVectorSize)`) and grow via `Reset(count)` if a subsequent chunk is larger.
  - Result: 1-row PK `SELECT`/`UPDATE`/`DELETE`/`INSERT VALUES` allocates `cap = 1` vectors (~hundreds of bytes instead of ~250 KiB per query!).

### H6.5 — Column-Pruned `DELETE`, Low-Boxing `UPDATE` & Zero-Alloc `PhysicalSeqScan` Late-Mat
- **Files**: `src/planner/logical_planner.cpp`, `src/optimizer/column_pruning.cpp`, `src/execution/operators/{dml_operators.hpp,delete.cpp,update.cpp,seq_scan.cpp}`, `src/storage/{row_codec.hpp,row_codec.cpp,key_codec.hpp,key_codec.cpp}`
- **Column-Pruned `DELETE` (No Full-Width Decode/Box on Wide Tables)**:
  - For single-table `DELETE` (`!has_from_clause`), compute `required_col_indices`: union of:
    - Table primary key columns (`table->primary_key_col_indices`)
    - All key columns of every secondary index on `table`
    - All referenced columns of any incoming FK on `table` (via Phase 6.1's O(1) `catalog->ListReferencingForeignKeys(table->table_id)`)
    - All columns referenced by `RETURNING` expressions (if any) and `WHERE` predicate (needed by `Filter`, automatically kept by `PruneColumnsInPlan`)
  - Store `std::vector<uint32_t> target_col_positions` (mapping each table `col_idx` -> input chunk slot, or `UINT32_MAX` if pruned) on `LogicalDelete` / `PhysicalDelete`.
  - Allow `PruneColumnsInPlan` to prune non-required columns below single-table `DELETE` (keeping `preserve_all = true` for `DELETE ... USING`).
  - Note on `READ COMMITTED` EPQ: `detail::CheckPostLockRow` reads and decodes the fresh row directly from RocksDB using `full_schema_types_` when contended, so pruning input columns never affects EPQ correctness!
  - In `PhysicalDelete::Consume`: when uncontended and `table_->indexes.empty() && !has_incoming_fks_ && returning_state_ == nullptr`, extract PK columns directly without boxing `total_cols` into `std::vector<Value> row_vals`! When indexes/FKs/`RETURNING` exist, only extract from the present `target_col_positions`.
- **Low-Boxing `PhysicalUpdate` Streaming Fast Path (Preserving `storage/` ↔ `execution/` Decoupling)**:
  - Replace stateless per-chunk `ExpressionExecutor::Evaluate` in `EvaluateAssignmentsOverChunk` with persistent `std::vector<std::unique_ptr<ExpressionExecutor>> assignment_executors_` initialized once in `PhysicalUpdate` ctor (eliminating per-chunk `ExpressionState` rebuilds).
  - Cache Phase 1's encoded `old_pk_key` per row (`std::vector<std::string> row_pk_keys` or local `std::string` on 1-row fast path) so `ApplyStreamingUpdateRow` never re-encodes `old_pk_key` a second time.
  - Keep `src/storage/row_codec.{hpp,cpp}` **strictly decoupled** from `execution/` (`DataChunk`/`Vector`): expose a storage-layer column-streaming builder (`RowCodec::LiveRowEncoder` or `RowCodec::EncodeLiveRowFromRawFields` accepting `LogicalType` + raw primitive/string-slice views with zero `DataChunk`/`Vector` headers), and place the `DataChunk` + `assigned_vecs` adapter (`EncodeLiveRowFromChunk`) inside `src/execution/operators/update.cpp` (writing directly into a reusable `std::string` buffer via `UnifiedVectorFormat` without constructing `Value` objects or copying unchanged `TEXT`/`BYTEA`/`JSONB` strings into `std::vector<Value>`).
  - Guard the uncontended zero-boxing streaming fast path strictly on **`!has_from_clause_ && !modifies_pk_ && !modifies_unique_index_ && check_constraints_.empty() && !modifies_outgoing_fk_ && !has_incoming_fks_ && returning_state_ == nullptr`**: check `NOT NULL` directly on `assigned_vecs` validity masks, encode directly via `EncodeLiveRowFromChunk`, update only `affected_index_indices_` (extracting only affected index key columns + PK), and buffer the PK put — **zero `old_row_buf` / `new_row_buf` full-row `Value` boxing**! (`UPDATE ... FROM`, `CHECK`, FKs, `RETURNING`, or PK/unique-index modifications continue using the existing full-row/remapped path seamlessly.)
- **Zero-Alloc `PhysicalSeqScan` Two-Stage Late Materialization**:
  - Replace `std::vector<std::string> raw_batch_` in `PhysicalSeqScan` (sequential Path A, parallel Mode A, and parallel Mode B) with a reusable contiguous arena:
    ```cpp
    struct RawRowSpan {
      uint32_t offset = 0;
      uint32_t length = 0;
    };
    std::vector<char> raw_arena_;
    std::vector<RawRowSpan> raw_spans_;
    ```
  - Calling `raw_arena_.clear()` and `raw_spans_.clear()` per batch preserves heap capacity — eliminating **up to 1024 `malloc`/`free` calls per batch** while remaining 100% safe against `TxnIterator::Value()` invalidation across `iter_->Next()`.
  - Furthermore, when `early_targets` is non-empty and `late_targets` is non-empty, decode `early_targets` **inline directly from `iter_->Value()` BEFORE `iter_->Next()`** (true zero-copy for filter/RF columns!), and append the raw row to `raw_arena_` for Stage 2 late-column decode only for surviving rows (or copy only once into `raw_arena_` with zero per-row heap allocations and zero double header parse for early columns). Even better: when `early_targets` is decoded inline during iteration, evaluate cheap single-row or batch RFs/filters on `early_chunk` first, and only decode `late_targets` from `raw_arena_` for rows that pass!

---

## 5. What's Left to the Builder

- Exact helper naming, internal struct layouts, and test helper factoring in `tests/unit/phase6_2_test.cpp`, `tests/integration/phase6_2_integration_test.cpp`, and `tests/e2e/test_phase6_2_oltp_fast_path.py`.
- Checking any existing CBO / `index_selection` / `runtime_filter` unit tests if the PK range `1.0` cost or `kMinRfProbeRows = 256` affects any hardcoded synthetic test table, adjusting synthetic test fixtures ONLY if they relied on the old broken behavior (never weakening semantic invariants).

---

## 6. Verification Strategy

1. **Unit Tests (`tests/unit/phase6_2_test.cpp`)**:
   - **H5.1**: Verify `PhysicalIndexScan::SupportsParallel()` is `false` for 1-key and `< 256`-key point lookups and `true` for `>= 256`-key point lookups & range scans; verify 1-key lookup uses `txn_->Get()` with `0` parallel state probes and single bound evaluation; verify `EXPLAIN (ANALYZE, BUFFERS)` telemetry parity.
   - **H5.2**: Verify PK range scan cost (`1.0` + parallel speedup) beats full `SeqScan` on wide ranges (e.g., 60%–80% selectivity) and `LogicalSubtreeHasParallelSource` matches `PhysicalSubtreeHasParallelSource` for `INDEX_SCAN`.
   - **H5.3**: Verify `AttachRuntimeFilters` skips RF on 1-row PK `IndexScan` and analyzed probe tables `< 256` rows (non-empty build), while still attaching RF on `>= 256`-row probes AND preserving empty-build `IsAlwaysFalse()` short-circuiting.
   - **H5.4**: Verify unique-PK equality `WHERE id = $1` adopts Generic Plan on run #1 (`custom_plan_executions == 0`, `generic_plan_executions == 1`), non-PK equality retains 5-run warmup, manual `ANALYZE` still invalidates, and steady-state `AUTO-ANALYZE` (< 20% row delta) does NOT invalidate cached plans.
   - **H6.1**: Verify single-table PK `SELECT`/`UPDATE`/`DELETE` takes the Optimizer fast path (`rewrite_iterations == 0`) with identical physical plans & results, while tables with `CHECK` constraints, subqueries, joins, or large `IN` lists still take the full optimizer.
   - **H6.2**: Verify `ExecuteSimpleQueryFirstStep` completes single-statement `SELECT` and DML in 1 step (`has_more_statements == false`, `finished == true`), handles multi-statement scripts and multi-batch large `SELECT`s without extra trailing hops, and Extended Query `Parse->Bind->Execute` reuses `CachedParseBind` without double-bind (and invalidates cleanly on DDL / `search_path` / `timezone` change).
   - **H6.3**: Verify `TxnWriteBuffer` leaves `spill_stores_configured_ == false` on read-only and small-write txns and configures lazily on first spill; verify `ExecContext` leaves unused registries `nullptr` on simple OLTP plans.
   - **H6.4**: Verify 1-row PK `IndexScan` and 1-row `INSERT VALUES` allocate `chunk.capacity() <= 16` (no 1024-slot buffers), while OLAP scans still run at `1024`.
   - **H6.5**: Verify wide-table (60-column) `DELETE` prunes non-PK columns (checking `EXPLAIN` projection width and EPQ correctness), `UPDATE` streaming fast path matches full-row encoding byte-for-byte across all types + `NULL`s + secondary indexes + `CHECK`/`FK`/`RETURNING`, and `PhysicalSeqScan` arena late-mat matches sequential/parallel/backward/spilled scans identically.
2. **Integration Test (`tests/integration/phase6_2_integration_test.cpp`)**:
   - End-to-end OLTP hot-path latency/correctness + concurrent `AUTO-ANALYZE` zero-invalidation stability + wide-table concurrent `UPDATE`/`DELETE` EPQ & SSI parity.
3. **Live Wire E2E Test (`tests/e2e/test_phase6_2_oltp_fast_path.py`)**:
   - Single-hop Simple Query `SELECT`/DML + multi-statement scripts + large streaming `SELECT` + prepared PK `SELECT`/`UPDATE`/`DELETE` + wide-table DML + `EXPLAIN ANALYZE` verification over live TCP (`psycopg3`).
4. **Mandatory Final 4-Step Verification Gate** (strictly after final commit):
   - `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches
   - `cmake --build build -j` -> 0 errors, 0 warnings
   - `ctest --test-dir build --output-on-failure -LE e2e` -> 100% PASS
   - `ctest --test-dir build --output-on-failure -L e2e` -> 100% PASS
