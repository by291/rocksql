# Phase 4.5b Implementation Plan: Lightweight Stage-Boundary AQE & Parameter-Sensitive Plan Cache (PSP)

> **For agentic workers:** Follow strict TDD (`test-driven-development`), zero warnings under `-Wall -Wextra -Wpedantic`, zero new dependencies, and local Conventional Commits only (NEVER run `git push`).

**Goal**: Deliver **Phase 4.5b** (final milestone 10/10 of RockSQL Optimizer v2 Roadmap): Lightweight Stage-Boundary AQE (AQE-1..4) and Parameter-Sensitive Plan Cache (PSP), backed by unit, integration, and live wire-protocol E2E suites plus an independent `pro` whole-branch code review & hardening pass.

**Architecture**: Hardened design spec at `docs/superpowers/specs/2026-12-05-p4-5b-stage-boundary-aqe-and-psp-cache-design.md`.

---

## Task Breakdown (5 TDD Tasks + Final Review & Gate)

### Task 1: GUCs, Telemetry (`aqe_flags`), `ActualOutputRows()`, AQE-1 (Empty-Build Short-Circuit) & AQE-4 (Dynamic DOP)
**Files**:
- Modify:
  - `src/planner/physical_plan.hpp` (`AqeActionFlags`, `OperatorTelemetry::aqe_flags`)
  - `src/planner/explain.cpp` (format `aqe=[...]` inside `(actual ...)` when `aqe_flags != 0`)
  - `src/execution/exec_context.hpp` (`enable_aqe`, `min_parallel_rows`, `enable_hashjoin`, `enable_seqscan`)
  - `src/server/session.hpp`, `src/server/session_guc.cpp` (`enable_aqe`, `enable_psp_cache` GUCs + `PreparedStatementStats` PSP counters)
  - `src/server/session.cpp`, `src/server/session_ddl.cpp`, `src/server/session_extended.cpp`, `src/server/session_streaming.cpp` (populate `ExecContext` fields at all 4 sites)
  - `src/execution/operators/cte_subquery_operators.hpp`, `src/execution/operators/cte.cpp` (`CteMaterializeState::ActualOutputRows()`, `CteScanSource::ActualMaterializedRows()`)
  - `src/execution/operators/hash_agg_distinct_operators.hpp` (`HashAggState::ActualOutputRows()`, `DistinctState::ActualOutputRows()`)
  - `src/execution/operators/sort_topn_operators.hpp`, `src/execution/operators/sort.cpp`, `src/execution/operators/topn.cpp` (`SortState::total_rows` & `ActualOutputRows()`, `TopNState::ActualOutputRows()`, `PartitionedTopNState::ActualOutputRows()`)
  - `src/execution/operators/window_setop_operators.hpp`, `src/execution/operators/set_op.cpp` (`UnionState::ActualOutputRows()`, `SetOpState::ActualOutputRows()`)
  - `src/execution/pipeline.hpp`, `src/execution/pipeline.cpp` (`PipelineTelemetryTable::RecordAqeAction`, `EmptyBuildGuard` vector on `Pipeline`, AQE-1 short-circuit in `Execute` & `PullNextChunk`, AQE-4 Dynamic DOP on `CteScanSource`)
  - `src/execution/pipeline_builder.cpp` (preserve new `ExecContext` fields in `MakeEffectiveExecContext`, AQE-1 safety gate incl. `SERIALIZABLE` + `CheckTableSnapshotCompatible` + `VOLATILE`/`MayRaiseRuntimeError`, attach `empty_build_guards_`)
  - `CMakeLists.txt`
- Create:
  - `tests/unit/phase4_5b_aqe_test.cpp` (Task 1 tests: `enable_aqe` / `enable_psp_cache` GUCs, `AQE-1` empty-build short-circuit + `COUNT(*) -> 0` + chained joins + `SERIALIZABLE` / `40001` snapshot-incompat / `1/0` fault safety guards, `AQE-4` small-CTE DOP=1 downgrade vs large-CTE parallel scaling, `EXPLAIN ANALYZE` `aqe=[...]` output).
- **Verification**: Build 0 warnings; `ctest -R "Phase45b|ParallelRuntimeFilter|CteDagTest|AggJoinSpill|Suites/SqllogictestSuite"` 100% PASS.
- **Commit**: `feat(exec): add Phase 4.5b AQE/PSP GUCs, empty-build short-circuit, and dynamic DOP`

---

### Task 2: AQE-2 (`AdaptiveInljProbeOp`) & AQE-3 (`AdaptiveHashJoinSource`)
**Files**:
- Create:
  - `src/execution/operators/adaptive_join.cpp` (`AdaptiveInljProbeOp` for AQE-2 and `AdaptiveHashJoinSource` for AQE-3)
- Modify:
  - `src/execution/operators/join_operators.hpp` (declare `AdaptiveInljProbeOp` & `AdaptiveHashJoinSource`, plus `MaterializedRowCountFn`)
  - `src/execution/pipeline_builder.cpp` (helper `BuildPipelineChainWithRowCount` exposing `MaterializedRowCountFn` for materialized breaker sources + 1:1 projections; wire AQE-2 `AdaptiveInljProbeOp` and AQE-3 `AdaptiveHashJoinSource` honoring `enable_aqe`, parallelism preservation gate, `rf_builds`, `inner_residual_filter` safety gate, and C4 `BuildPipelineChain` lowering)
  - `CMakeLists.txt` (register `src/execution/operators/adaptive_join.cpp`)
  - `tests/unit/phase4_5b_aqe_test.cpp` (Task 2 tests: `AQE-2` `INLJ -> HashJoin` switch on `INNER`/`LEFT`/`SEMI`/`ANTI`, pruned key column + `output_outer_first == false` + `residual_condition`, `work_mem` Grace-Hash spill + early `LIMIT` zero-leak cleanup, `enable_hashjoin = off` / `enable_aqe = off` / faulting `inner_residual_filter` guards; `AQE-3` `HashJoin` Build/Probe swap on `INNER`/`LEFT`/`RIGHT`/`FULL` with `residual_condition` + nested probe subplan + `rf_builds` pass-through + `EXPLAIN ANALYZE` `aqe=[inlj-to-hashjoin]` / `aqe=[build-probe-swap]`).
- **Verification**: Build 0 warnings; `ctest -R "Phase45b|InljTest|AggJoinSpill|ParallelRuntimeFilter|Suites/SqllogictestSuite"` 100% PASS.
- **Commit**: `feat(exec): add stage-boundary adaptive INLJ-to-HashJoin and Build/Probe swap`

---

### Task 3: Selectivity-Only Sample Params (`SelectivityConfig::sample_params`) & `PspDispatcher`
**Files**:
- Create:
  - `src/optimizer/psp_dispatcher.hpp`
  - `src/optimizer/psp_dispatcher.cpp` (`AnalyzePspSensitivity` recursively across `BoundSelect`/`with_ctes`/derived subqueries/`set_op`/`BoundSubqueryExpr`/`UPDATE`/`DELETE`, unwrapping `BoundCastExpr`, pairing two-sided ranges; `ClassifyPspBucket` via `CostModel::EstimateColumnParamSelectivity` / `EstimateColumnRangeSelectivity`)
- Modify:
  - `src/optimizer/optimizer_context.hpp` (forward-declare `Value`, add `OptimizerContext::psp_sample_params`, `SelectivityConfig::sample_params`, `SelectivityConfigFrom(const OptimizerContext&)`)
  - `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model.cpp` (expose `EstimateColumnParamSelectivity` & `EstimateColumnRangeSelectivity`, pass `SelectivityConfigFrom(ctx)`)
  - `src/optimizer/selectivity_estimator.cpp` (`ResolveConstantOrSampleParam` with 1-based `param_idx` + cast/unary evaluation, wire into `ExtractColConstComparisonT`, `EstimateSingleComparisonSelectivityT`, `TryExtractMcvClauseT`, `EstimateAndConjunctsSelectivityT`, `EstimateIndexSpecSelectivity`)
  - `src/optimizer/index_selection.cpp`, `src/optimizer/logical_properties.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/join_hypergraph.cpp`, `src/optimizer/eager_aggregation.cpp`, `src/optimizer/cte_cost_optimizer.cpp`, `src/optimizer/physical_optimizer.cpp` (thread `SelectivityConfigFrom(ctx)`, keeping `constraint_rewrites.cpp` on `ctx.config`)
  - `CMakeLists.txt` (register `src/optimizer/psp_dispatcher.cpp` + `tests/unit/phase4_5b_psp_cache_test.cpp`)
- Create:
  - `tests/unit/phase4_5b_psp_cache_test.cpp` (Task 3 unit tests for `ResolveConstantOrSampleParam` with `$1` / `CAST($1 AS ...)`, `SelectivityEstimator` skew without mutating `BoundParamExpr` or `known_empty`, `AnalyzePspSensitivity` across MCV equality / histogram range / paired `BETWEEN` / CTEs / subqueries / `LIKE` exclusion, `ClassifyPspBucket` determinism).
- **Verification**: Build 0 warnings; `ctest -R "Phase45b|Selectivity|ExtendedStats|OptimizerTest|Dphyp|Suites/SqllogictestSuite"` 100% PASS.
- **Commit**: `feat(optimizer): add sample-param selectivity estimation and PSP dispatcher`

---

### Task 4: Session PSP Multi-Variant Plan Cache Integration
**Files**:
- Modify:
  - `src/server/session.hpp` (`PlanCacheState::psp_profile_computed`, `psp_profile`, `PspVariantEntry`, LRU `psp_variants`, `total_psp_hits`, `total_psp_misses`)
  - `src/server/session.cpp` (`PreparePlanForExecution` PSP dispatch, LRU promotion & eviction, MVCC `max_meta_created_commit_ts` gating, `ddl_epoch` / `table_stats_versions` / `search_path` / `timezone` / `optimizer_config` invalidation, `enable_psp_cache` & `plan_cache_mode` precedence)
  - `src/server/session_extended.cpp` (populate PSP fields in `GetPreparedStatementStats`)
  - `src/server/session_ddl.cpp` (`ExecuteExplain` parity for sensitive prepared queries in `AUTO` + `enable_psp_cache`)
  - `tests/unit/phase4_5b_psp_cache_test.cpp` (Task 4 tests: skewed MCV `IndexScan` vs `SeqScan` variant switching with zero re-plan cache hits across distinct rare values; paired `BETWEEN $1 AND $2` narrow vs wide range variants; `NULL` bucket; join-order flip on skewed parameter; LRU eviction at cap `8`; `ANALYZE` / DDL / GUC invalidation; MVCC `REPEATABLE READ` snapshot gating; `force_custom_plan` / `force_generic_plan` / `enable_psp_cache = off` precedence; `EXPLAIN` parity).
- **Verification**: Build 0 warnings; `ctest -R "Phase45b|PlanCache|OptimizerGuc|Suites/SqllogictestSuite"` 100% PASS.
- **Commit**: `feat(server): integrate multi-variant Parameter-Sensitive Plan Cache (PSP)`

---

### Task 5: Integration Suite, Live Wire E2E & Roadmap Completion (10/10)
**Files**:
- Create:
  - `tests/integration/phase4_5b_integration_test.cpp` (combined PSP + AQE scenarios, streaming portals `ExecuteDependencies` + `PullNextChunk` across AQE-1/2/3, `SERIALIZABLE` SSI write-skew non-skip verification, `ALTER TABLE` `40001` non-skip verification, `MemoryManager::CurrentBytes() == 0` checks)
  - `tests/e2e/test_phase4_5b_aqe_and_psp.py` (live `rocksql-server` PostgreSQL wire-protocol E2E via `psycopg`: `enable_aqe` / `enable_psp_cache` GUCs, `EXPLAIN ANALYZE` `aqe=[empty-build-skip]` / `aqe=[inlj-to-hashjoin]` / `aqe=[build-probe-swap]` / `aqe=[dop-adjusted]`, and Extended Query prepared-statement PSP variant switching on skewed MCV & `BETWEEN` ranges)
- Modify:
  - `CMakeLists.txt` (register `tests/integration/phase4_5b_integration_test.cpp`)
  - `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` (mark Phase 4.5b `[x] Done` — 10/10 complete!)
- **Verification**: Build 0 warnings; `Phase45b*` unit + integration + `test_phase4_5b_aqe_and_psp.py` 100% PASS.
- **Commit**: `test(optimizer,exec): add Phase 4.5b integration/E2E suites and mark roadmap complete`

---

### Step 6 & Step 7: Independent `pro` Whole-Branch Code Review + Single TDD Hardening Pass + Full Final Verification Gate
1. Independent `pro` subagent audits `git diff <base>..HEAD` across all files.
2. Address every valid finding in **one** TDD hardening commit (`fix(optimizer,exec): harden Phase 4.5b ...`).
3. Strictly AFTER final edit:
   - `cmake --build build -j 4` (0 warnings)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% PASS)
   - `ctest --test-dir build -L e2e --output-on-failure` (100% PASS)
