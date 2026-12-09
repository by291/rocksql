# OLTP `PointExecutor` Fast Path, Wire Buffering & Per-Table PlanCache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate OLTP per-query CPU, memory-allocation, redundant `DB::Get`, plan-cache invalidation, and wire-syscall overhead by landing a zero-pipeline `PointExecutor` for PK/unique-index `SELECT`, direct point-DML optimizer bypass + in-place slimming on the single existing `PhysicalDML` operators, per-table versioned `PlanCache` with bounded LRU and `ParsedExprCache`, and unified `BufferedAsyncStream` with fused 1-hop `Bind + [Describe] + Execute + Sync` and cached MDL targets.

**Architecture:** `PointPlan` (`rocksql_physical_plan`) and `PointPlanner` (`rocksql_optimizer`) bypass the 4-stage OLAP Optimizer for single-table PK/unique-index `SELECT`/`UPDATE`/`DELETE` and `INSERT VALUES`. Point `SELECT` runs directly in thin `PointExecutor` (`rocksql_execution`) with zero `PipelineBuilder`/`DataChunk`/`4 KiB StringHeap`; point DML runs on the single existing `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete` operators slimmed via O(1) `CheckPostLockRow` short-circuit and adaptive `StringHeap`. `CatalogSnapshot` tracks per-table/per-view `schema_epoch` for zero-invalidation `PlanDependencySet` validation in `PlanCacheManager` and cached MDL acquisition, while `BufferedAsyncStream` unifies wire I/O with PostgreSQL `pq_flush()` semantics and 1-hop `Bind+[Describe]+Execute+Sync` fusion.

**Tech Stack:** C++20, CMake + Ninja (`build`, `build-asan`, `build-tsan`), GoogleTest, Asio, RocksDB, Python `pytest` (live wire E2E), `scripts/check_layer_deps.py`.

**Spec:** [2026-12-09-p8-3-oltp-fast-path-wire-plancache-design.md](../specs/2026-12-09-p8-3-oltp-fast-path-wire-plancache-design.md)

## Global Constraints

- Zero parallel DML execution implementations: `INSERT`, `UPDATE`, and `DELETE` execute exclusively through the single existing `PhysicalInsert`, `PhysicalUpdate`, and `PhysicalDelete` operators.
- Zero unbuffered legacy wire read/write path: `BufferedAsyncStream` replaces raw `AsyncStream` read/write helpers in `src/server/wire/`.
- Strict 14-library acyclic CMake DAG (`0` SCCs): `rocksql_catalog` has ZERO `parser/`/`binder/` includes; `rocksql_physical_plan` & `rocksql_execution` have ZERO `binder/`/`parser/`/`server/` includes; `<asio/...>` stays strictly confined to the 5 allowlisted `src/server/wire/` files; `tls_allowlist` stays at 5 files (zero new `thread_local`).
- `EXPLAIN` / `EXPLAIN ANALYZE` continues calling `session_detail::BuildPhysicalPlan()` directly so existing `EXPLAIN` output and telemetry remain 100% compatible.
- Preserve `0` compiler warnings under `-Wall -Wextra -Wpedantic` across `build`, `build-asan`, and `build-tsan`.
- Code style: generous logical blank lines between logical blocks and detailed doc/inline comments explaining invariants and lock ordering.
- Commit discipline: small, focused, semantic conventional commits per task; NEVER mention historical roadmap labels (`phase8`, `p8-3`, `Stage 8.3`, `D3`, `wave*`) in source comments, test names, `scripts/check_layer_deps.py` comments, or git commit messages.

## Review Focus

1. **Stale O(1) `CheckPostLockRow` skip under concurrent write races**: When a concurrent transaction commits a write to `table_id` after `txn->read_ts()` before releasing the row lock, `VisibleTs() > read_ts() && HasTableWritesAfter(table_id)` MUST evaluate true so `CheckPostLockRow` never skips EPQ (`READ COMMITTED`) or `40001` (`REPEATABLE READ`/`SERIALIZABLE`). *(Pinned in Task 1 `OltpWriteFastPathTest.CheckPostLockRowShortCircuitsUncontendedAndDetectsConcurrentWrite`.)*
2. **Unqualified table name shadowing across `search_path` schemas**: Creating `s1.items` when a cached plan resolved unqualified `items` to `public.items` under `search_path = s1, public` leaves `public.items`'s `schema_epoch` unchanged; `UnqualifiedNameDep` validation MUST catch the shadowing table and invalidate both the cached plan and cached MDL targets immediately. *(Pinned in Task 3 `PerTablePlanCacheTest.UnqualifiedNameShadowingInEarlierSearchPathInvalidatesPlanAndMdl`.)*
3. **MVCC snapshot safety for unique secondary indexes in `PointPlanner` & `PlanCache`**: An older `REPEATABLE READ`/`SERIALIZABLE` snapshot (`read_ts < idx.created_commit_ts`) MUST NOT build or reuse a unique-index `PointPlan`/`PointDML` referencing a newer index, and MUST NOT poison `plan_cache->generic_plan` for newer transactions. *(Pinned in Task 2 `PointExecutorTest.UniqueIndexVisibilityRespectsSnapshotReadTs` & Task 3 `PerTablePlanCacheTest.OldSnapshotDoesNotReuseOrPoisonNewUniqueIndexPointPlan`.)*
4. **Fused `Bind + [Describe] + Execute + Sync` partial-frame & error-mid-pipeline wire framing**: Split TCP frames across headers/bodies, decode errors in `Bind` (`22P02`), or runtime errors in `Execute` (`22012`) inside a fused pipeline MUST emit the exact PostgreSQL sequence (`ErrorResponse` -> skip remaining fused steps -> `Sync` -> `ReadyForQuery` -> flush) without corrupting subsequent messages or stranding unflushed bytes. *(Pinned in Task 4 `AsioServerTest.FusedBindExecuteSyncHandlesErrorsFragmentedReadsAndStreamingFallback`.)*
5. **LRU plan-cache eviction preserving named `PreparedStatement` identity**: Preparing more than `max_cached_plans_per_session` named statements MUST evict LRU compiled plan payloads to bound memory while preserving `PreparedStatement` metadata so re-executing an evicted named statement transparently re-compiles with `0` `26000` errors. *(Pinned in Task 3 `PerTablePlanCacheTest.BoundedLruEvictsPlanPayloadsWithoutBreakingNamedStatements`.)*

---

### Task 1: Per-Table `schema_epoch` in `CatalogStore`, `ParsedExprCache`, O(1) `CheckPostLockRow`, Adaptive `StringHeap` & Optimizer Hot-Path Cleanups

**Files:**
- Modify: `src/catalog/catalog_store.hpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Create: `src/binder/parsed_expr_cache.hpp`, `src/binder/parsed_expr_cache.cpp`
- Modify: `src/binder/binder.cpp`, `src/binder/bind_dml.cpp`
- Modify: `src/txn/txn.hpp` (`Transaction::VisibleTs() const noexcept`)
- Modify: `src/execution/operators/lock_rows.cpp` (`CheckPostLockRow` O(1) short-circuit)
- Modify: `src/runtime/vector.hpp`, `src/runtime/vector.cpp` (adaptive `StringHeap` initial block size `256 B` for capacity `<= 16`, doubling up to `4096 B`)
- Modify: `src/execution/operators/scan_operators.hpp`, `src/execution/operators/values.cpp`, `src/execution/pipeline_builder.cpp` (`PhysicalValues::PreferredBatchCapacity()`, `PhysicalSeqScan::SupportsParallel()` `min_parallel_rows` gate)
- Modify: `src/optimizer/cost_model_logical.cpp` (`EstimateLimitCostT` `10%` parameterized `LIMIT $1` proration)
- Modify: `src/optimizer/physical_optimizer.cpp` (`LowerGetLeaf` PK point-lookup short-circuit skipping Candidate 1 `SeqScan+Filter`)
- Modify: `src/optimizer/optimizer.cpp` (deduplicate `CollectPlanFeatures` walks via dirty flag)
- Modify: `CMakeLists.txt` (add `src/binder/parsed_expr_cache.cpp` to `rocksql_binder`)
- Modify / Test: `tests/unit/oltp_fast_path_test.cpp` (add focused tests for all Task 1 components)

**Interfaces:**
- Consumes: `Transaction::HasTableWritesAfter(uint32_t)`, `CatalogStore::ValidateStageAndCommitDdl`, `Parser::ParseExpr`
- Produces:
  - `Catalog::GetTableSchemaEpoch(uint32_t table_id) const noexcept -> uint64_t` (`0` if absent)
  - `Catalog::GetViewSchemaEpoch(uint32_t view_id) const noexcept -> uint64_t` (`0` if absent)
  - `Catalog::schema_ddl_epoch() const noexcept -> uint64_t` (bumps ONLY on `CREATE/DROP/ALTER SCHEMA`)
  - Matching `CatalogView::{GetTableSchemaEpoch, GetViewSchemaEpoch, schema_ddl_epoch}` accessors
  - `ParsedExprCache::Instance()` / `GetOrParseExpr(std::string_view expr_sql) -> Result<std::shared_ptr<const ast::Expr>>` + `ParsedExprCacheStats` (`hits`, `misses`, `entries`)
  - `Transaction::VisibleTs() const noexcept -> uint64_t`
  - O(1) `CheckPostLockRow` short-circuit when `txn->VisibleTs() <= txn->read_ts() || !txn->HasTableWritesAfter(table.table_id)`
  - Adaptive `StringHeap` (`kSmallBlockSize = 256`, `kDefaultBlockSize = 4096`), `PhysicalValues::PreferredBatchCapacity()`, `PhysicalSeqScan::SupportsParallel()` `min_parallel_rows` gate, `EstimateLimitCostT` parameterized `LIMIT $1` heuristic

- [ ] **Step 1: Write failing unit tests in `tests/unit/oltp_fast_path_test.cpp`**

Add tests verifying:
1. `PerTableSchemaEpochIsolation`: `CREATE/DROP TABLE staging` in `public` bumps `ddl_epoch()` but leaves `t_oltp`'s `GetTableSchemaEpoch(tid)` and `schema_ddl_epoch()` unchanged; `ALTER TABLE t_oltp` / `CREATE INDEX ON t_oltp` bumps ONLY `t_oltp`'s epoch; `CREATE/DROP SCHEMA` bumps `schema_ddl_epoch()`.
2. `ParsedExprCacheEliminatesRepeatLibpgQueryCalls`: repeated `INSERT`/`UPDATE` binds on a table with `CHECK` and `DEFAULT` constraints hit `ParsedExprCache` (`hits > 0`, `misses` flat after first bind).
3. `OltpWriteFastPathTest.CheckPostLockRowShortCircuitsUncontendedAndDetectsConcurrentWrite`: uncontended `UPDATE`/`DELETE` invokes `0` redundant post-lock `RocksEngine::GetAtTimestamp` probes (instrumented via `RocksEngine` stats or `CheckPostLockRow` counter/test hook), while a concurrent committed update on the same row still triggers `40001` in `REPEATABLE READ` and exact EPQ refresh in `READ COMMITTED`.
4. `AdaptiveStringHeapAndSmallBatchValues`: `DataChunk` with capacity `1` allocates a `<= 256 B` `StringHeap` block (not `4096 B`) when writing a short `TEXT` value, and `PhysicalValues::PreferredBatchCapacity()` returns `rows.size()` for `rows.size() <= 16`.
5. `SeqScanMinParallelRowsAndLimitParamCostProration`: `PhysicalSeqScan::SupportsParallel()` returns `false` when `has_table_stats && estimated_rows < min_parallel_rows` (and `true` when `>= min_parallel_rows` or `min_parallel_rows == 0`); `EstimateLimitCost` with a parameterized `BoundParamExpr` `LIMIT $1` produces strictly lower cost than full child scan cost (`~10%` proration).

- [ ] **Step 2: Implement all Task 1 components cleanly across `catalog/`, `binder/`, `txn/`, `runtime/`, `execution/`, and `optimizer/`**

Key invariants:
- In `CatalogStore`: keep `table_schema_epochs` / `view_schema_epochs` maps on `CatalogSnapshot` (`LoadFromDisk` initializes every loaded table/view to epoch `1`; `ValidateStageAndCommitDdl` bumps epoch ONLY for tables/views actually added/modified/dropped in `final_meta_ops` / `upserted_table_ids` / `dropped_committed_table_ids` / `upserted_view_ids` / `dropped_view_ids`, and bumps `schema_ddl_epoch_` ONLY when a schema record is added/renamed/dropped!).
- In `ParsedExprCache`: never hold the cache mutex while calling `Parser::ParseExpr(expr_sql)`; cap size at `4096` entries.
- In `LowerGetLeaf`: only skip Candidate 1 (`SeqScan+Filter`) when `eval.best_single` is a single-key PK point lookup (`!index.has_value() && ranges.size() == 1 && ranges[0].is_point_lookup`) and `toggles.enable_indexscan` is true (still honoring `enable_seqscan = false` and `required_order`!).

- [ ] **Step 3: Build and verify under `build`, `build-asan`, and `build-tsan`**

Run:
- `python3 scripts/check_layer_deps.py` (`0` SCCs)
- `cmake --build build && ctest --test-dir build --output-on-failure -R "OltpFastPath|PlanCache|Psp|Catalog|Binder|Optimizer|LockRows|Epq"`
- `cmake --build build-tsan --target rocksql_storage_txn_tests rocksql_execution_tests rocksql_server_wire_tests` & run `OltpFastPathTest.*`
Expected: `100%` PASS, `0` warnings, `0` TSan races.

- [ ] **Step 4: Commit Task 1**

```bash
git add CMakeLists.txt src/ tests/unit/oltp_fast_path_test.cpp
git commit -m "perf(core): add per-table schema epochs, parsed expr cache, O(1) post-lock skip, and runtime/optimizer hot-path tuning"
```

---

### Task 2: Zero-Pipeline `PointPlan` IR (`rocksql_physical_plan`), `PointPlanner` (`rocksql_optimizer`) & Thin `PointExecutor` (`rocksql_execution`)

**Files:**
- Create: `src/planner/point_plan.hpp` (`rocksql_physical_plan`)
- Create: `src/optimizer/point_planner.hpp`, `src/optimizer/point_planner.cpp` (`rocksql_optimizer`)
- Create: `src/execution/point_executor.hpp`, `src/execution/point_executor.cpp` (`rocksql_execution`)
- Modify: `src/server/session.hpp` (add `virtual void ConsumeSingleRow(std::span<const Value> row, const TimeZoneSpec* tz)` on `ResultBatchSink`)
- Modify: `src/server/wire/wire_codec.hpp`, `src/server/wire/pg_wire.cpp` (implement `PgWireBatchSink::ConsumeSingleRow` encoding directly into `PacketBuffer` via `AppendDataRow(&pkt_, row, tz)`)
- Modify: `CMakeLists.txt` (add `point_planner.cpp` to `rocksql_optimizer`, `point_executor.cpp` to `rocksql_execution`, register `tests/unit/point_executor_test.cpp` in `rocksql_server_wire_tests` or `rocksql_execution_tests`)
- Create: `tests/unit/point_executor_test.cpp`

**Interfaces:**
- Consumes: `PhysicalExpr`, `LowerBoundExprToPhysical`, `KeyCodec`, `DecodeTableRow`, `Transaction::Get`, `ExpressionExecutor::Evaluate`
- Produces:
  - `struct PointPlan` (`src/planner/point_plan.hpp`): `table`, `unique_index` (`std::optional<IndexCatalogEntry>`), `is_covering`, `key_exprs`, `needed_col_indices`, `needed_col_types`, `residual_filter`, `select_exprs`, `output_schema`, `limit_expr`, `offset_expr`, `max_index_created_commit_ts`
  - `class PointPlanner` (`src/optimizer/point_planner.hpp`):
    - `static Result<std::unique_ptr<PointPlan>> TryBuildPointSelectPlan(const BoundStatement& bound, const OptimizerContext& opt_ctx)` (returns `nullptr` when ineligible)
    - `static Result<std::unique_ptr<PhysicalPlanNode>> TryBuildPointDmlPhysicalPlan(const BoundStatement& bound, const OptimizerContext& opt_ctx)` (returns `nullptr` when ineligible; covers `INSERT VALUES` and PK/unique-index `UPDATE`/`DELETE` outputting full table width `[0..columns.size()-1]` for DML scans)
  - `ExecutePointSelect(const PointPlan& plan, Transaction* txn, const ExecContext& exec_ctx, std::vector<Value>* out_row) -> Result<bool>` (`src/execution/point_executor.hpp`: returns `true` iff 1 row populated into `*out_row`, `false` if 0 rows; zero `DataChunk`, zero `PipelineBuilder`, zero `rocksql_server` dependency!)
  - `ResultBatchSink::ConsumeSingleRow(std::span<const Value> row, const TimeZoneSpec* tz)` + `PgWireBatchSink::ConsumeSingleRow`

- [ ] **Step 1: Write failing tests in `tests/unit/point_executor_test.cpp`**

Verify:
1. `PkPointSelectAndDifferentialParity`: PK equality `SELECT` (single & composite PK, `INT4`/`INT8`/`TEXT`/`BOOLEAN`/`FLOAT8`/`NUMERIC`/`DATE`/`TIMESTAMP`/`UUID`/`JSONB`/`NULL` columns) via `ExecutePointSelect` matches `PipelineExecutor` bit-for-bit.
2. `UniqueSecondaryIndexCoveringAndNonCovering`: covering and non-covering non-partial `UNIQUE` index equality `SELECT` (including multi-column unique index & `NULL` key returning 0 rows cleanly).
3. `UniqueIndexVisibilityRespectsSnapshotReadTs`: unique index with `created_commit_ts > opt_ctx.snapshot_read_ts` is NOT chosen by `TryBuildPointSelectPlan` or `TryBuildPointDmlPhysicalPlan`.
4. `ResidualFiltersLimitOffsetAndErrorCodes`: `IS NULL`, `IS NOT NULL`, `<>`, `CAST`, arithmetic, `LIMIT 0`, `OFFSET 1`, negative `LIMIT`/`OFFSET` (`2201W`/`2201X`), and complex function fallback (`lower(name)`) match `PipelineExecutor`.
5. `RyowAndSerializableSsiParity`: uncommitted `INSERT`/`UPDATE`/`DELETE` in `TxnWriteBuffer` observed identically via `ExecutePointSelect`; `SERIALIZABLE` write-skew between two concurrent transactions reading via `ExecutePointSelect` triggers `40001`.
6. `PointDmlBypassInsertUpdateDelete`: `TryBuildPointDmlPhysicalPlan` builds direct 2-node plans for `INSERT VALUES` (with `DEFAULT`/`CHECK`/`RETURNING`) and PK + unique-index `UPDATE`/`DELETE` (verifying full table width output and exact execution on `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete`), while returning `nullptr` for `ON CONFLICT`, `UPDATE FROM`, `DELETE USING`, subqueries, and CTEs.

- [ ] **Step 2: Implement `point_plan.hpp`, `point_planner.{hpp,cpp}`, `point_executor.{hpp,cpp}`, and `ResultBatchSink::ConsumeSingleRow`**

Key details:
- Share one `MatchUniquePointKey()` helper inside `point_planner.cpp` for both `TryBuildPointSelectPlan` and `TryBuildPointDmlPhysicalPlan` (`UPDATE`/`DELETE`).
- Never match a `UNIQUE` index whose `is_partial` is true or whose `created_commit_ts > opt_ctx.snapshot_read_ts` or whose key columns are `DESC` unless key encoding matches `KeyCodec::EncodeUniqueIndexLogicalKey` (check exact `KeyCodec` signature for `is_desc`!).
- Inside `ExecutePointSelect`:
  - Check `exec_ctx.CheckCancelled()` first.
  - Validate `limit_expr` / `offset_expr` (negative -> `2201W`/`2201X`); short-circuit if `limit == 0 || offset >= 1`.
  - Evaluate `key_exprs` via zero-allocation `EvalScalarExpr`; if any key is `NULL`, return `false` (0 rows).
  - Perform `txn->Get(...)` (and second `txn->Get(pk_key)` for non-covering unique index), decode only `needed_col_indices` via `DecodeTableRow`, evaluate `residual_filter` and `select_exprs` via `EvalScalarExpr` (delegating complex expr kinds to a 1-row `ExpressionExecutor::Evaluate`).

- [ ] **Step 3: Build & verify under `build`, `build-asan`, and `build-tsan`**

Run:
- `python3 scripts/check_layer_deps.py` (`0` SCCs; zero `binder/`/`parser/` includes in `rocksql_physical_plan` or `rocksql_execution`)
- `cmake --build build && ctest --test-dir build --output-on-failure -R "PointExecutor|OltpFastPath"`
- `cmake --build build-tsan --target rocksql_server_wire_tests` & run `PointExecutorTest.*`
Expected: `100%` PASS, `0` warnings, `0` TSan races.

- [ ] **Step 4: Commit Task 2**

```bash
git add CMakeLists.txt src/ tests/unit/point_executor_test.cpp
git commit -m "feat(execution): add zero-pipeline PointPlan, PointPlanner, and PointExecutor fast path"
```

---

### Task 3: Per-Table Versioned `PlanCache`, Bounded Session LRU, `PointPlan` Integration & Cached Canonicalized MDL Targets

**Files:**
- Modify: `src/common/config.hpp` (add `max_cached_plans_per_session = 256`, `max_plan_cache_bytes_per_session = 8 * 1024 * 1024`)
- Modify: `src/server/plan_cache_manager.hpp`, `src/server/plan_cache_manager.cpp` (add `PlanDependencySet`, `CachedStmtMdl`, `ValidateDependencies`, `point_plan` field on `PreparedExecutionPlan`/`CachedGenericPlan`, `PlanCacheState::EvictCachedPlans()` + `EstimatedBytes()`; delete `IsGuaranteedUniquePkPointLookup`; run `PointPlanner` ahead of `PspDispatcher` for `0`-warmup stats-immune caching; support `FORCE_CUSTOM_PLAN` fresh bind + `PointPlanner`)
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`, `src/server/session_streaming.cpp`, `src/server/txn_statement_scope.hpp`, `src/server/txn_statement_scope.cpp` (wire `PointExecutor` execution into `ExecutePlanInTxn`, `OpenStreamingQuery`, `ExecuteSimpleQueryFirstStep`, `ExecutePortalWithSink`; wire bounded LRU eviction on `Session::plan_cache_lru_`; wire `CachedStmtMdl` reuse into `TxnStatementScope::BeginForStatement`; add `point_plan_executions` observability counter on `PreparedStatementStats` & `Session` / `Database` if helpful)
- Modify: `CMakeLists.txt` (register `tests/integration/per_table_plan_cache_test.cpp`)
- Create: `tests/integration/per_table_plan_cache_test.cpp`

**Interfaces:**
- Consumes: `Catalog::{GetTableSchemaEpoch, GetViewSchemaEpoch, schema_ddl_epoch}` (Task 1), `PointPlan`, `PointPlanner`, `ExecutePointSelect`, `ResultBatchSink::ConsumeSingleRow` (Task 2)
- Produces:
  - `struct PlanDependencySet` & `ValidateDependencies(const CatalogView& cat, PlanDependencySet* deps) -> bool`
  - `struct CachedStmtMdl` on `PlanCacheState` reused by `TxnStatementScope::BeginForStatement`
  - `PreparedExecutionPlan::point_plan` (`std::shared_ptr<const PointPlan>`) executed directly in `Session` without `PipelineExecutor` or `DataChunk`
  - Bounded per-session LRU plan-payload eviction preserving named `PreparedStatement` entries
  - `PreparedStatementStats::point_plan_executions` (plus `mdl_cache_hits` counter for observability/testing)

- [ ] **Step 1: Write failing integration tests in `tests/integration/per_table_plan_cache_test.cpp`**

Verify:
1. `UnrelatedTableDdlNeverInvalidatesOltpPlanOrMdl`: prepare PK `SELECT`, `INSERT VALUES`, PK `UPDATE`, PK `DELETE` on `public.t_oltp`; run `CREATE TABLE public.staging_olap (...)`, `ALTER TABLE public.staging_olap ...`, `DROP TABLE public.staging_olap` -> assert `cache_invalidations == 0`, `generic_plan_executions` increments cleanly, `mdl_cache_hits > 0`, and `point_plan_executions > 0` for `SELECT`.
2. `TargetTableDdlAndUnqualifiedNameShadowingInvalidateImmediately`: `ALTER TABLE t_oltp ADD COLUMN ...` or `CREATE INDEX ON t_oltp ...` invalidates `t_oltp`'s plan & cached MDL; AND under `SET search_path = s1, public`, `CREATE TABLE s1.items (...)` invalidates a cached plan & MDL previously resolved to `public.items` (`UnqualifiedNameDep`).
3. `InsertValuesZeroWarmupAndStatsImmune`: `INSERT VALUES ($1, $2)` caches on execution #1 (`custom_plan_executions == 0`, `generic_plan_executions >= 1`) and survives `ANALYZE t_oltp` with `cache_invalidations == 0`.
4. `ParameterizedLimitAdoptsGenericPlan`: `SELECT id, v FROM t_big ORDER BY id LIMIT $1` adopts Generic Plan after 5 warmups (`has_cached_generic_plan == true`, `generic_plan_executions > 0`).
5. `OldSnapshotDoesNotReuseOrPoisonNewUniqueIndexPointPlan`: an older `REPEATABLE READ` snapshot does not reuse a `PointPlan` built with a newer unique index and does not overwrite `generic_plan` with a degraded plan for newer transactions.
6. `BoundedLruEvictsPlanPayloadsWithoutBreakingNamedStatements`: configuring `max_cached_plans_per_session = 8` and preparing/executing 20 named statements (`s_0 .. s_19`) keeps resident cached plans `<= 8` and re-executing `s_0` succeeds cleanly with `0` `26000` errors.
7. `ForceCustomPlanAndExplainCompatibility`: `SET plan_cache_mode = force_custom_plan` increments `custom_plan_executions` without caching generic plans, and `EXPLAIN` / `EXPLAIN ANALYZE` on PK point `SELECT` still outputs standard `IndexScan` text.

- [ ] **Step 2: Implement per-table `PlanDependencySet`, `PointPlan` integration, bounded LRU, and `CachedStmtMdl`**

Key details:
- Collect `UnqualifiedNameDep` from AST relation references (every unqualified table/view name referenced in `stmt`) together with its resolved `(schema_name, id, is_view)` at bind/MDL time.
- Collect `TableEpochDep` and `ViewEpochDep` for every referenced base table and expanded view (including FK-referenced tables for DML if constraints affect plan/MDL!).
- In `TxnStatementScope::BeginForStatement`, accept optional `PlanCacheState* plan_cache = nullptr` on `TxnScopeOptions`; when `plan_cache != nullptr && !opts.is_ddl && !has_meta_writes`, try `plan_cache->cached_stmt_mdl` validated via `ValidateDependencies(cat_view, &cached_stmt_mdl->deps)` and `search_path` match!
- Ensure `OpenStreamingQuery` / `ExecuteSimpleQueryFirstStep` / `ExecutePortalWithSink` handle `prepared.point_plan != nullptr` cleanly: run `ExecutePointSelect` directly, emit the single row (if any) via `sink.ConsumeSingleRow(row, tz)`, commit `scope` (if `IDLE_AUTOCOMMIT`), emit `sink.OnCommandComplete("SELECT 1" / "SELECT 0")`, and finish in 1 step with zero `StreamingQueryState` or `PipelineExecutor`! (Respect `max_rows == 0` vs `max_rows >= 1` cleanly: since `PointPlan` emits at most 1 row, ANY `max_rows >= 0` finishes in 1 call!)

- [ ] **Step 3: Build & verify under `build`, `build-asan`, and `build-tsan`**

Run:
- `python3 scripts/check_layer_deps.py`
- `cmake --build build && ctest --test-dir build --output-on-failure -R "PerTablePlanCache|PlanCache|Psp|OltpFastPath|PointExecutor|Explain"`
- `cmake --build build-tsan --target rocksql_integration_tests rocksql_server_wire_tests` & run `PerTablePlanCacheTest.*` and `PlanCacheTest.*`
Expected: `100%` PASS, `0` warnings, `0` TSan races.

- [ ] **Step 4: Commit Task 3**

```bash
git add CMakeLists.txt src/ tests/integration/per_table_plan_cache_test.cpp
git commit -m "feat(server): add per-table versioned plan cache, bounded LRU, PointExecutor wiring, and cached MDL"
```

---

### Task 4: Unified `BufferedAsyncStream` & Fused Pipelined `Bind + [Describe('P')] + Execute(max_rows=0) + Sync`

**Files:**
- Modify: `src/server/wire/pg_wire_async.hpp`, `src/server/wire/pg_wire.cpp` (replace raw `AsyncStream` read/write helpers with `wire_async::BufferedAsyncStream`: `8 KiB` read buffer, `8 KiB` write buffer, `ReadMessage`, `TryReadBufferedMessage`, `Flush`, `FlushIfAboveThreshold`, `HasBufferedInput`, syscall counters `read_syscalls()` / `write_syscalls()`, and `Append*` helpers writing directly into `write_buf()`)
- Modify: `src/server/wire/pg_connection.hpp`, `src/server/wire/pg_connection.cpp` (adopt `BufferedAsyncStream` exclusively; implement `pq_flush()` flush-before-socket-wait in `Serve()`; implement fused `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` single-hop execution in `Handle(const BindMsg&)`)
- Modify: `src/server/wire/pg_server.cpp` (ensure `TCP_NODELAY` enabled on accepted TCP sockets)
- Modify: `tests/unit/asio_server_test.cpp` (add comprehensive `BufferedWireAndFusionTest` cases)

**Interfaces:**
- Consumes: `Session::{BindWithDecoder, DescribePortal, ExecutePortalBatch, Sync, HasActivePortalStream, PortalWorkloadTier}`, `PgWireBatchSink::ConsumeSingleRow` (Tasks 2–3)
- Produces:
  - `wire_async::BufferedAsyncStream` (single unified async wire I/O layer replacing unbuffered reads/writes)
  - Fused 1-hop `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` dispatch in `PgConnection`
  - Per-connection / test-accessible `read_syscalls`, `write_syscalls`, and `fused_pipeline_hops` observability

- [ ] **Step 1: Write failing tests in `tests/unit/asio_server_test.cpp`**

Verify:
1. `BufferedWireFusesBindExecuteSyncIntoOneHopAndOneWrite`: sends pipelined `Bind + Execute(max_rows=0) + Sync` and `Bind + Describe('P') + Execute(max_rows=0) + Sync` in a single write on `socketpair()`, verifies exact wire frame sequence (`'2'`, optional `'T'`, `'D'`, `'C'`, `'Z'`), exact result values, **1** `CooperativeScheduler` task submission (instead of 3!), and coalesced outbound write!
2. `FusedBindExecuteSyncHandlesErrorsFragmentedReadsAndStreamingFallback`:
   - Fragmented 1-byte-at-a-time TCP delivery of `Bind + Execute + Sync` decodes cleanly without corruption.
   - `Bind` error (`22P02`) inside a fused `Bind + Execute + Sync` emits `ErrorResponse` + `ReadyForQuery` and leaves the next query on the same connection completely clean!
   - `Execute` runtime error (`22012` div-by-zero) inside a fused `Bind + Execute + Sync` emits `BindComplete` + `ErrorResponse` + `ReadyForQuery` cleanly!
   - Multi-batch streaming `Execute` (> 4,096 rows) inside a fused `Bind + Execute + Sync` flushes batch 1 immediately, streams batches `2..N` at demoted `PortalWorkloadTier()` with `bypass_queue_cap = true`, and emits `CommandComplete` + `ReadyForQuery`!
   - `FlushMsg` (`'H'`) flushes buffered replies immediately without waiting for `SyncMsg`.
   - `idle_in_transaction_session_timeout` fires cleanly when idle on `BufferedAsyncStream`.

- [ ] **Step 2: Implement `BufferedAsyncStream` and fused `Bind + [Describe('P')] + Execute(max_rows=0) + Sync`**

Key invariants:
- Maintain a tiny `std::deque<FrontendMessage> lookahead_` on `PgConnection` (or inside `BufferedAsyncStream`) so non-blocking `TryReadBufferedMessage()` peeks up to 3 already-buffered messages cleanly without losing or re-parsing bytes if the lookahead does NOT match the fusion pattern!
- In `PgConnection::Serve()`:
  - Check `lookahead_` first, then `TryReadBufferedMessage()` (zero `wake_timer` / `parallel_group` overhead while buffered input exists!).
  - Strictly BEFORE suspending on `co_await (wire_async::ReadMessage(*buffered_stream_) || wake_timer->async_wait(kAsTuple))`, call `co_await buffered_stream_->Flush()` so clients NEVER hang waiting for a buffered response!
- Inside fused `Bind + [Describe('P')] + Execute(max_rows=0) + Sync`:
  - Check `SyncReportedTimeZone()` before emitting `'C'`/`'Z'` if timezone changed during execution!
  - Check `TerminateIfFatal()` on any error so `25P03`/`57P01` still emits `FATAL` with NO `'Z'` and terminates cleanly!
  - Respect `<asio/...>` strict confinement (Rule `2k` in `scripts/check_layer_deps.py`).

- [ ] **Step 3: Build & verify under `build`, `build-asan`, `build-tsan`, and live wire E2E**

Run:
- `python3 scripts/check_layer_deps.py` (`0` SCCs, `<asio/...>` Rule `2k` `[OK]`)
- `cmake --build build && ./build/rocksql_server_wire_tests --gtest_filter="AsioServerTest.*"`
- `cmake --build build-tsan --target rocksql_server_wire_tests && ./build-tsan/rocksql_server_wire_tests --gtest_filter="AsioServerTest.*"`
- `cmake --build build-asan --target rocksql_server_wire_tests && ASAN_OPTIONS=detect_container_overflow=0 ./build-asan/rocksql_server_wire_tests --gtest_filter="AsioServerTest.*"`
- `.venv/bin/pytest tests/e2e/test_extended_query.py tests/e2e/test_oltp_perf.py tests/e2e/test_session_control.py -v` (`BypassSandbox: true`)
Expected: `100%` PASS, `0` warnings, `0` races, `0` leaks.

- [ ] **Step 4: Commit Task 4**

```bash
git add src/server/wire/ tests/unit/asio_server_test.cpp
git commit -m "perf(wire): replace unbuffered socket I/O with BufferedAsyncStream and fuse Bind+Execute+Sync"
```

---

### Task 5: End-to-End OLTP Fast-Path Gate, Full Multi-Build/Sanitizer/E2E Verification & Roadmap Ledger Update

**Files:**
- Modify: `tests/integration/oltp_fast_path_integration_test.cpp` (add end-to-end OLTP throughput/latency & zero-invalidation integration gate covering `PointExecutor` + O(1) `CheckPostLockRow` + per-table PlanCache under concurrent OLAP staging DDL + `BufferedAsyncStream` fused Extended Query wire loop + `QueryCurrentBytes() == 0` at idle)
- Modify: `docs/superpowers/specs/2026-12-09-p8-3-oltp-fast-path-wire-plancache-design.md` (`Status: Completed`)
- Modify: `docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md` (mark Stage `8.3` `[x]` Complete with spec/plan links and measured results)
- Modify: `docs/superpowers/plans/2026-12-09-p8-3-oltp-fast-path-wire-plancache.md` (mark all task steps `[x]`)

**Interfaces:**
- Consumes: All Tasks 1–4 deliverables
- Produces: Automated end-to-end OLTP fast-path integration gate + verified green `build`/`build-asan`/`build-tsan`/`e2e_pytest` baseline + updated roadmap ledger.

- [ ] **Step 1: Add end-to-end OLTP fast-path integration gate in `tests/integration/oltp_fast_path_integration_test.cpp`**

Verify end-to-end:
- Prepared PK `SELECT`, unique-index `SELECT`, `INSERT VALUES`, PK `UPDATE`, PK `DELETE` over live `PgServer` wire socket (`BufferedAsyncStream` + fused `Bind+Execute+Sync`) running concurrently with OLAP `CREATE TABLE staging_*` / `DROP TABLE staging_*` in `public` + `AUTO-ANALYZE`.
- Assert `point_plan_executions > 0`, `cache_invalidations == 0` on OLTP prepared statements despite concurrent staging DDL, `0` errors, `QueryCurrentBytes() == 0` at idle, and log empirical P50/P95/P99 latencies & ops/sec.

- [ ] **Step 2: Run full verification matrix**

Run:
1. `python3 scripts/check_layer_deps.py` (`0` SCCs, 5-file `tls_allowlist`, Rules `2a..2z`, `3a`, `3b` `[OK]`).
2. `cmake --build build` (`0` warnings) & `ctest --test-dir build --output-on-failure -E "e2e_pytest" -j4` (`100%` PASS).
3. `cmake --build build-asan` (`0` warnings) & all unit tests + OLTP/PlanCache/HTAP/Wire/Activity integration suites (`100%` PASS).
4. `cmake --build build-tsan` (`0` warnings) & all unit tests + OLTP/PlanCache/HTAP/Wire/Activity integration suites (`100%` PASS, `0` races).
5. `.venv/bin/pytest tests/e2e/ -v` (`BypassSandbox: true`, `100%` PASS).

- [ ] **Step 3: Update docs & commit Task 5**

```bash
git add tests/integration/oltp_fast_path_integration_test.cpp docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md docs/superpowers/specs/2026-12-09-p8-3-oltp-fast-path-wire-plancache-design.md docs/superpowers/plans/2026-12-09-p8-3-oltp-fast-path-wire-plancache.md
git commit -m "test(integration): add end-to-end OLTP fast-path gate and update HTAP roadmap"
```
