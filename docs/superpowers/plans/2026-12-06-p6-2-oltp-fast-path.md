# Phase 6.2 OLTP Fast Path, RocksDB Cost Calibration & Smart PlanCache/RF Gates Implementation Plan

> **For agentic workers:** Native inline execution with bite-sized TDD commits, followed by an independent `pro` whole-branch code review and the Mandatory Final 4-Step Verification Gate strictly after the last commit.

**Goal:** Eliminate all **H5** and **H6** OLAP architectural taxes on OLTP hot paths — fixing `PhysicalIndexScan` parallel probes & direct `Get()`, calibrating clustered PK range costing & parallel parity, gating small-probe Runtime Filters, eliminating 5x warmup & `AUTO-ANALYZE` thrash on unique-PK prepared statements, bypassing OLAP optimizer stages on simple single-table OLTP plans, fusing single-statement Simple Query into 1 `WorkerPool` hop, reusing `Parse`'s `BoundStatement`, lazily configuring spill stores & `ExecContext` registries, adaptively sizing small OLTP `DataChunk`/`ExpressionState` buffers, pruning wide `DELETE` columns, removing `UPDATE` full-row boxing, and replacing `SeqScan` per-row heap copies with a reusable contiguous byte arena.

**Architecture:** All optimizations preserve RockSQL's single authoritative MVCC/SSI/EPQ/FK/CHECK execution engine (no forked DML bypass), strict `storage/` ↔ `execution/` decoupling, and zero `dynamic_cast` in `src/execution/pipeline.cpp`.

**Tech Stack:** C++20, RocksDB, Boost.Asio, GTest, CTest, Python 3 + `psycopg3`.

**Spec:** [2026-12-06-p6-2-oltp-fast-path-design.md](../specs/2026-12-06-p6-2-oltp-fast-path-design.md)

## Global Constraints

- **Code style:** Clean logical blank lines + detailed English comments explaining invariants, lifetime/memory safety, and HTAP trade-offs.
- **Zero warnings / zero `dynamic_cast`:** `-Wall -Wextra -Wpedantic` builds cleanly with 0 warnings; `rg -n 'dynamic_cast' src/execution/pipeline.cpp` returns 0 matches.
- **Layering:** `src/storage/` MUST NOT include any `src/execution/` header (`DataChunk`/`Vector`).
- **Git:** Commit locally on `main` after each self-contained task; **NEVER `git push`**.
- **Verification Gate:** Run all 4 gates strictly AFTER the final commit.

## Review Focus

1. **Contended `READ COMMITTED` EPQ on column-pruned `DELETE` and low-boxing `UPDATE`**: Concurrent update changes a non-PK column between scan and lock acquisition; `CheckPostLockRow` must still re-evaluate `epq_where` against fresh RocksDB bytes and update/delete cleanly without OOB slot access.
2. **RocksDB `TxnIterator::Value()` invalidation in `PhysicalSeqScan`**: Forward SST block crossing, backward `db_value_` reuse, and spilled `TxnWriteBuffer` entry reuse must never dangle in `raw_arena_` / inline early-column decode.
3. **`CachedParseBind` lifecycle across `CloseStatement` / unnamed statement overwrite / DDL / `search_path` / `timezone` / active overlay**: `Portal` decoupling and invalidation must never serve a stale `BoundStatement` or double-consume a moved-out `std::unique_ptr<BoundStatement>`.
4. **Adaptive small-capacity `DataChunk` safety**: `LIMIT 5` above an unfused `Filter`, `LockRows`, `Join`, or `Sort` must fall back to `kStandardVectorSize`, and `LIMIT 5 OFFSET 10` must budget `limit + offset = 15` rows cleanly without `SetCardinality` assertion failure.
5. **Single-hop Simple Query wire error deferral & multi-statement scripts**: A failing statement #1 must NEVER emit `RowDescription` (`'T'`); multi-statement scripts (`SELECT 1; SELECT 2;`) and multi-batch large `SELECT`s must deliver exact `RowDescription`/`DataRow`/`CommandComplete`/`ReadyForQuery` sequences with zero trailing empty `WorkerPool` hop.

---

### Task 1: H5.1 & H5.2 — `PhysicalIndexScan` Static Parallel Gate, Direct `Get()` & RocksDB PK Cost Calibration

**Files:**
- Modify: `src/execution/operators/scan_operators.hpp`
- Modify: `src/execution/operators/index_scan.cpp`
- Modify: `src/optimizer/optimizer_context.hpp`
- Modify: `src/optimizer/cost_model_logical.cpp`
- Modify: `src/optimizer/cost_model_physical.cpp`
- Modify: `src/optimizer/index_selection.cpp`
- Modify: `src/execution/aqe_safety_gates.cpp`
- Create: `tests/unit/phase6_2_test.cpp`
- Modify: `CMakeLists.txt` (register `tests/unit/phase6_2_test.cpp`)

**Interfaces:**
- Produces:
  - `PhysicalIndexScan::SupportsParallel()` returning `false` when `spec_.AllPointLookups() && spec_.ranges.size() < kMinParallelIndexPointKeys`
  - `CostModel::EstimateIndexScanCost(..., bool is_pk_range = false, uint32_t max_parallel_workers = 1)`
  - Aligned `LogicalSubtreeHasParallelSource`, `PhysicalSubtreeHasParallelSource`, and `IsParallelSeqScanSubtree` (`aqe_safety_gates.cpp`)

- [ ] **Step 1:** Register `tests/unit/phase6_2_test.cpp` in `CMakeLists.txt` and write unit tests `Phase6_2Test.H5IndexScanStaticParallelGateAndDirectGet` and `Phase6_2Test.H5PkRangeCostAndParallelParity`.
- [ ] **Step 2:** Implement `PhysicalIndexScan::SupportsParallel()` static gate, `CreateGlobalSourceState()` range fallback bound caching onto `this`, direct `txn_->Get()` on 1-key PK and 1-key secondary point lookups, and `chunk->capacity()` clamping in `GetDataPointLookup`/`GetDataRangeScan`.
- [ ] **Step 3:** Update `CostModel::EstimateIndexScanCost()` (`is_pk_range` uses `seq_page_cost = 1.0` + Amdahl parallel speedup for non-ordered range scans when `max_parallel_workers > 1 && est_rows >= min_parallel_rows`), update all call sites, and align `LogicalSubtreeHasParallelSource`, `PhysicalSubtreeHasParallelSource`, and `IsParallelSeqScanSubtree`.
- [ ] **Step 4:** Build and run `./build/rocksql_unit_tests --gtest_filter='Phase6_2Test.*:CostModel*:*IndexSelection*:Phase54a*'` to verify PASS with 0 warnings.
- [ ] **Step 5:** Commit locally (`feat(phase6.2): H5.1-H5.2 IndexScan direct Get and PK range cost calibration`).

---

### Task 2: H5.3 & H5.4 — Runtime Filter Probe Gate, Unique-PK Instant PlanCache & Smart `AUTO-ANALYZE` Invalidation

**Files:**
- Modify: `src/optimizer/runtime_filter_pushdown.cpp`
- Modify: `src/catalog/catalog.hpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/server/database.cpp`
- Modify: `src/server/session_plan_cache.cpp`
- Modify: `tests/integration/plan_cache_test.cpp`
- Modify: `tests/unit/phase6_2_test.cpp`

**Interfaces:**
- Produces:
  - `inline constexpr double kMinRfProbeRows = 256.0;` in `runtime_filter_pushdown.cpp`
  - `Status Catalog::UpdateTableStats(const TableStats& stats, std::optional<uint64_t> analyzed_at_mods = std::nullopt, bool force_bump_version = true)`
  - `IsGuaranteedUniquePkPointLookup(const BoundStatement& stmt)` in `session_plan_cache.cpp`

- [ ] **Step 1:** Add `Phase6_2Test.H5RuntimeFilterProbeRowGate` and `Phase6_2Test.H5UniquePkInstantPlanCacheAndSmartAutoAnalyze` to `tests/unit/phase6_2_test.cpp`.
- [ ] **Step 2:** Implement `kMinRfProbeRows = 256.0` per-target gating in `AttachRuntimeFiltersRec` (skipping `< 256`-key point `IndexScan`s and non-empty-build `< 256`-row probe scans while preserving empty-build `IsAlwaysFalse()` short-circuiting).
- [ ] **Step 3:** Implement `IsGuaranteedUniquePkPointLookup` instant Generic Plan adoption (`0` custom warmups) in `Session::PreparePlanForExecution`, deduplicate per-table `GetTableStatsVersion` checks, and add `force_bump_version` material-change detection to `Catalog::UpdateTableStats` (passed as `false` by `Database::RunAutoAnalyzeInternal`).
- [ ] **Step 4:** Update `tests/integration/plan_cache_test.cpp` section `(b)` to exercise 5-custom warmup on non-PK equality while asserting 0-warmup Generic adoption on PK equality; run `Phase6_2Test.*:Phase45b*:*RuntimeFilter*` + `PlanCacheTest.*` + `AutoAnalyze*`.
- [ ] **Step 5:** Commit locally (`feat(phase6.2): H5.3-H5.4 RF probe gate, instant PK PlanCache, and smart AUTO-ANALYZE`).

---

### Task 3: H6.1 & H6.3 — Single-Table OLTP Optimizer Fast Path & Lazy `TxnWriteBuffer` / `ExecContext` Allocation

**Files:**
- Modify: `src/optimizer/optimizer.cpp`
- Modify: `src/txn/txn_write_buffer.hpp`
- Modify: `src/txn/txn_write_buffer.cpp`
- Modify: `src/execution/pipeline_builder.cpp`
- Modify: `tests/unit/phase6_2_test.cpp`

**Interfaces:**
- Produces:
  - `IsSimpleSingleTableOltpPlan(const LogicalPlanNode* root, const OptimizerContext& ctx)` in `optimizer.cpp`
  - `TxnWriteBuffer::spill_stores_configured()` inspector + lazy `EnsureSpillStoresConfigured()` called strictly in `Flush*()`
  - `ScanPlanRegistryNeeds(const PhysicalPlanNode* root)` 4-bit mask in `pipeline_builder.cpp`

- [ ] **Step 1:** Add `Phase6_2Test.H6OptimizerOltpFastPathAndSafetyGuards` and `Phase6_2Test.H6LazyTxnWriteBufferAndExecContextRegistries` to `tests/unit/phase6_2_test.cpp`.
- [ ] **Step 2:** Implement `IsSimpleSingleTableOltpPlan` with strict predicate whitelist (no `OR`/`NEQ`/`IS NULL`/`col1=col2`, no duplicate column conjuncts, `check_constraints.empty()` when `enable_constraint_rewrites`) and single-pass `Fold -> SelectIndexes -> PruneColumns/FinalizeCoveringFlags` bypass.
- [ ] **Step 3:** Make `TxnWriteBuffer` spill store configuration strictly lazy on first `Flush*()` (handling move ctor/assign & `Clear()`), and allocate `ExecContext` registries lazily based on `ScanPlanRegistryNeeds`.
- [ ] **Step 4:** Build and run `Phase6_2Test.*:Phase42a*:Phase42b*:TxnWriteBuffer*` + `LargeTxnSpill*`.
- [ ] **Step 5:** Commit locally (`feat(phase6.2): H6.1-H6.3 OLTP optimizer fast path and lazy buffer/registry allocation`).

---

### Task 4: H6.2 — Single-Hop Simple Query Fusion & Extended Query `Parse` Bind Reuse

**Files:**
- Modify: `src/server/session.hpp`
- Modify: `src/server/session_streaming.cpp`
- Modify: `src/server/session_extended.cpp`
- Modify: `src/server/session_plan_cache.cpp`
- Modify: `src/server/wire/pg_connection.cpp`
- Modify: `tests/unit/phase6_2_test.cpp`

**Interfaces:**
- Produces:
  - `SimpleStatementStart::has_more_statements`
  - `struct SimpleFirstStepResult` and `Result<SimpleFirstStepResult> Session::ExecuteSimpleQueryFirstStep(std::string_view sql)`
  - `Session::PlanCacheState::CachedParseBind` (populated in `Session::Parse`, consumed non-mutatingly for Generic/instant-PK or moved-out single-use for Custom/one-shot in `PreparePlanForExecution`)

- [ ] **Step 1:** Add `Phase6_2Test.H6SingleHopSimpleQueryAndMultiStmtParity` and `Phase6_2Test.H6ExtendedParseBindReuseAndInvalidation` to `tests/unit/phase6_2_test.cpp`.
- [ ] **Step 2:** Implement `SimpleStatementStart::has_more_statements` and `Session::ExecuteSimpleQueryFirstStep(sql)`, wire `PgConnection::Handle(const SimpleQueryMsg&)` to execute statement #1 in 1 `WorkerPool` hop (falling through cleanly for multi-batch streaming or `has_more_statements == true`), and remove the trailing empty EOF hop.
- [ ] **Step 3:** Implement `PlanCacheState::CachedParseBind` capture in `Session::Parse` and reuse/move-out in `Session::PreparePlanForExecution`, plus remove redundant `MaterializeSuspended*Portals` / duplicate `BuildEffectiveExecContext` calls in `FetchPortalWireBatch` / `OpenStreamingQuery`.
- [ ] **Step 4:** Build and run `Phase6_2Test.*:StreamingPipelineTest.*:AsioServerTest.*:PlanCacheTest.*`.
- [ ] **Step 5:** Commit locally (`feat(phase6.2): H6.2 single-hop Simple Query fusion and Extended Parse bind reuse`).

---

### Task 5: H6.4 & H6.5 — Adaptive Small `DataChunk`/`ExpressionState`, Pruned `DELETE`, Low-Boxing `UPDATE` & `SeqScan` Arena

**Files:**
- Modify: `src/execution/operator_base.hpp`
- Modify: `src/planner/physical_plan.hpp`
- Modify: `src/optimizer/physical_optimizer.cpp`
- Modify: `src/execution/operators/scan_operators.hpp`
- Modify: `src/execution/operators/index_scan.cpp`
- Modify: `src/execution/operators/values.cpp`
- Modify: `src/execution/operators/seq_scan.cpp`
- Modify: `src/execution/pipeline.hpp`
- Modify: `src/execution/pipeline.cpp`
- Modify: `src/execution/expression_executor.hpp`
- Modify: `src/execution/expression_executor.cpp`
- Modify: `src/planner/logical_plan.hpp`
- Modify: `src/planner/logical_planner.cpp`
- Modify: `src/optimizer/column_pruning.cpp`
- Modify: `src/execution/operators/dml_operators.hpp`
- Modify: `src/execution/operators/delete.cpp`
- Modify: `src/execution/operators/update.cpp`
- Modify: `src/execution/pipeline_builder.cpp`
- Modify: `src/storage/row_codec.hpp`
- Modify: `src/storage/row_codec.cpp`
- Modify: `tests/unit/phase6_2_test.cpp`

**Interfaces:**
- Produces:
  - `PhysicalSource::PreferredBatchCapacity() const noexcept` and `PhysicalOperator::IsNonExpanding() const noexcept`
  - `PhysicalSeqScanNode::max_batch_rows` and `PhysicalSeqScan::max_batch_rows_`
  - `LogicalDelete::target_col_positions` / `PhysicalDeleteNode::target_col_positions`
  - Storage-decoupled `RowCodec::LiveRowBuilder` (or `EncodeLiveRowFromRawFields`) in `src/storage/row_codec.{hpp,cpp}` + `EncodeLiveRowFromChunk` in `src/execution/operators/update.cpp`
  - Reusable contiguous `raw_arena_` + `raw_spans_` + inline early-column decode in `PhysicalSeqScan`

- [ ] **Step 1:** Add `Phase6_2Test.H6AdaptiveSmallDataChunkAndExpressionState`, `Phase6_2Test.H6ColumnPrunedDeleteAndLowBoxingUpdate`, and `Phase6_2Test.H6SeqScanContiguousArenaLateMaterialization` to `tests/unit/phase6_2_test.cpp`.
- [ ] **Step 2:** Implement H6.4 (`max_batch_rows` propagation on `PhysicalSeqScanNode`/`PhysicalIndexScanNode`, `PreferredBatchCapacity()`, `IsNonExpanding()`, `Pipeline::ComputeSequentialBatchCapacity()`, `chunk->capacity()` clamping across `PhysicalIndexScan`/`PhysicalValues`/`PhysicalSeqScan`, lazy `ExpressionState` buffer sizing).
- [ ] **Step 3:** Implement H6.5a (column-pruned single-table `DELETE` preserving EPQ/index/FK/`RETURNING` slots), H6.5b (persistent `assignment_executors_`, cached `old_pk_key`, storage-decoupled `RowCodec` builder + `EncodeLiveRowFromChunk` for uncontended `!has_from_clause_` streaming `UPDATE`), and H6.5c (reusable `raw_arena_` + `raw_spans_` + inline zero-copy early-column decode in `PhysicalSeqScan` sequential & parallel paths).
- [ ] **Step 4:** Build and run `Phase6_2Test.*:RowCodec*:*Delete*:*Update*:*SeqScan*:RowLock*` and verify `rg -n 'dynamic_cast' src/execution/pipeline.cpp` returns 0 matches.
- [ ] **Step 5:** Commit locally (`feat(phase6.2): H6.4-H6.5 adaptive small chunks, pruned DELETE, low-boxing UPDATE, and SeqScan arena`).

---

### Task 6: Integration Test, Live Wire E2E Test & Roadmap Ledger Update

**Files:**
- Create: `tests/integration/phase6_2_integration_test.cpp`
- Create: `tests/e2e/test_phase6_2_oltp_fast_path.py`
- Modify: `CMakeLists.txt`
- Modify: `docs/superpowers/specs/2026-12-06-htap-architecture-hardening-roadmap.md`

- [ ] **Step 1:** Write `tests/integration/phase6_2_integration_test.cpp` covering end-to-end OLTP hot-path throughput/correctness, steady-state `AUTO-ANALYZE` zero-invalidation stability, concurrent wide-table `UPDATE`/`DELETE` EPQ + SSI parity, and `PhysicalSeqScan` late-mat across sequential/parallel/backward/spilled scans.
- [ ] **Step 2:** Write `tests/e2e/test_phase6_2_oltp_fast_path.py` exercising live TCP single-hop Simple Query `SELECT`/DML, multi-statement scripts, large streaming `SELECT`, prepared PK `SELECT`/`UPDATE`/`DELETE` (0-warmup Generic reuse), wide-table DML, and `EXPLAIN ANALYZE` verification.
- [ ] **Step 3:** Update Phase 6.2 checkboxes & Progress Ledger in `docs/superpowers/specs/2026-12-06-htap-architecture-hardening-roadmap.md`.
- [ ] **Step 4:** Build and run `Phase6_2IntegrationTest.*` and `pytest tests/e2e/test_phase6_2_oltp_fast_path.py`.
- [ ] **Step 5:** Commit locally (`test(phase6.2): add OLTP fast-path integration, live wire E2E tests, and roadmap update`).

---

### Task 7 & Task 8: Independent Whole-Branch Code Review & Final 4-Step Verification Gate

- [ ] Dispatch a fresh `pro` `research` subagent to audit the entire diff `aef61af..HEAD` against every spec invariant and review focus item.
- [ ] Fix every concrete review finding, add regression tests, and commit locally (`fix(phase6.2): address whole-branch review findings`).
- [ ] Run the **Final 4-Step Verification Gate** strictly AFTER the final commit:
  1. `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches
  2. `cmake --build build -j` -> 0 errors, 0 warnings
  3. `ctest --test-dir build --output-on-failure -LE e2e` -> 100% PASS
  4. `ctest --test-dir build --output-on-failure -L e2e` -> 100% PASS
