# Phase 4.5b Design: Lightweight Stage-Boundary AQE & Parameter-Sensitive Plan Cache (PSP)

**Date**: 2026-12-05
**Status**: Hardened by Independent `pro` Design Builder Check (14/14 Findings Resolved)
**Parent Roadmap**: [Optimizer v2 Roadmap & Refactoring](2026-12-03-optimizer-v2-roadmap-and-refactoring.md) (Phase 4.5b — Final Milestone 10/10)
**Depends On**: Phase 4.1a–4.5a (All Complete)

---

## 1. Goals & Scope

Phase 4.5b closes the final bottleneck (`B4-c`: Runtime Feedback Closure) of the RockSQL Optimizer v2 Roadmap with two orthogonal, high-ROI runtime adaptation subsystems:

1. **Lightweight Stage-Boundary Adaptive Query Execution (AQE)**:
   Exploit **exact materialized row counts** observed at pipeline-breaker boundaries (`CTE_ANCHOR`, `HashAgg`, `Sort`, `TopN`, `Distinct`, `PartitionedTopN`, `Union`, `SetOp`, `HashJoinBuildSink`) to adapt unexecuted downstream stages on-the-fly—strictly inside the physical execution layer (`PipelineExecutor` / `PipelineBuilder` / `Pipeline`) without mutating immutable `PhysicalPlanNode` trees cached in `PlanCache`:
   - **AQE-1: Empty-Build Stage Short-Circuit** (`INNER` / `SEMI` `HashJoin` whose build side produces `0` valid hash keys skips safe probe pipelines and safe probe dependency pipelines).
   - **AQE-2: Adaptive Materialized-Boundary `INLJ -> HashJoin` Fallback** (`PhysicalIndexNestedLoopJoinNode` whose materialized outer driver explodes far above its estimate switches before probing to an in-place streaming `HashJoin` built on the inner table).
   - **AQE-3: Adaptive Materialized-Boundary `HashJoin` Build/Probe Swap** (`PhysicalHashJoinNode` with `INNER`/`LEFT`/`RIGHT`/`FULL` whose materialized build input turns out `>= 4x` larger than the probe input flips Build and Probe before building the hash table).
   - **AQE-4: Adaptive Stage Parallelism (Dynamic DOP)** (re-sizes worker concurrency on materialized `CteScanSource` pipelines from exact `CteMaterializeState::total_rows` vs `min_parallel_rows`, avoiding wasted thread-spawn overhead on small stages and scaling up large stages).
   - **Observability**: Records triggered AQE actions directly on `OperatorTelemetry` and renders them in `EXPLAIN ANALYZE` (`aqe=[...]`), gated by a new PostgreSQL-style GUC `enable_aqe` (default `on`).

2. **Parameter-Sensitive Plan Cache (PSP)**:
   Upgrade RockSQL's single-Generic-Plan prepared statement cache (`PlanCacheState` in `src/server/session.{hpp,cpp}`) to eliminate skewed-parameter regressions (`IndexScan` catastrophe on frequent values, `SeqScan` regression on rare values, and permanent Custom-Plan thrashing on mixed workloads):
   - **Sensitive Predicate Extraction**: Recursively inspects `BoundSelect` (including `WITH` CTEs, derived `FROM` subqueries, `UNION`/`SET_OP` branches, and `BoundSubqueryExpr`), `BoundUpdate`, and `BoundDelete` for parameterized predicates (`col = $k`, `col < $k`, `col <= $k`, `col > $k`, `col >= $k`, unwrapping `BoundCastExpr` on either side) on base tables with `TableStats` / `ColumnStats` (MCV + histogram) where selectivity varies meaningfully across parameter values.
   - **Fast $O(\log N)$ Selectivity-Bucket Dispatcher**: Classifies up to `kMaxPspTrackedParams = 3` sensitive parameters (including paired two-sided ranges `$p1 <= col AND col <= $p2`) into discrete selectivity buckets (`NULL_VAL`, `LOW < 1%`, `MEDIUM 1%..15%`, `HIGH >= 15%`), indexing a bounded LRU per-`PreparedStatement` variant cache (`kMaxPspVariants = 8`).
   - **Reusable Placeholder-Preserving Variant Plans**: Compiles each bucket variant using `OptimizerContext::psp_sample_params` (`SelectivityConfig::sample_params`), which supplies sample parameter values **exclusively** to `SelectivityEstimator` / `CostModel` while leaving `BoundParamExpr($n)` intact in the AST, `LogicalPlan`, `ConstantFolding`, `ConstraintRewrites`, and final `PhysicalPlanNode`. Any subsequent execution with a *different* value landing in the same bucket reuses the cached variant plan with zero re-planning overhead.
   - **Full Safety & Observability**: Preserves all existing `PlanCache` invalidation invariants (`ddl_epoch`, `search_path`, `timezone`, `param_types`, `table_stats_versions`, `optimizer_config`, MVCC `max_meta_created_commit_ts`, active txn DDL overlay bypass), respects `plan_cache_mode` (`force_custom_plan` / `force_generic_plan` bypass PSP; `auto` uses PSP when sensitive), adds GUC `enable_psp_cache` (default `on`), and surfaces PSP telemetry on `PreparedStatementStats`.

**Guardrails**:
- Zero new external dependencies (`vcpkg.json` untouched).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Immutable `PhysicalPlanNode` invariant preserved (safe for concurrent/repeated `PlanCache` reuse).
- Strict SQL 3VL, `NULL`, `VOLATILE`, `MayRaiseRuntimeError`, `SERIALIZABLE` SSI, MVCC `CheckTableSnapshotCompatible` (`40001`), `work_mem` spill, early `LIMIT` / portal close, and `MemoryManager` zero-leak invariants.

---

## 2. Configuration, GUCs & Observability

### 2.1 New Session GUCs
Stored directly on `SessionGucs` (NOT inside `OptimizerConfig`, so flipping `enable_aqe` never invalidates cached Generic Plans) and wired into `SET` / `SET LOCAL` / `RESET` / `RESET ALL` / `SHOW` in `src/server/session_guc.cpp`:

- **`enable_aqe`** (`bool`, default `true`):
  - Propagated alongside `min_parallel_rows` (from `CostParameters::min_parallel_rows`), `enable_hashjoin`, and `enable_seqscan` into `ExecContext` at ALL 4 session sites (`session.cpp`, `session_ddl.cpp`, `session_extended.cpp`, `session_streaming.cpp`) and preserved across `MakeEffectiveExecContext` (`src/execution/pipeline_builder.cpp`).
- **`enable_psp_cache`** (`bool`, default `true`):
  - Stored on `SessionGucs` alongside `plan_cache_mode`.
  - Flipping `enable_psp_cache` from `on` to `off` bypasses PSP dispatch and falls back cleanly to RockSQL's existing single-Generic-Plan `auto` mode without leaking or poisoning cached variants.

### 2.2 Telemetry & `EXPLAIN ANALYZE` Formatting
- **`OperatorTelemetry` (`src/planner/physical_plan.hpp`)**:
  Add a compact bitmask field:
  ```cpp
  enum class AqeActionFlags : uint8_t {
    NONE             = 0,
    EMPTY_BUILD_SKIP = 1u << 0,
    INLJ_TO_HASHJOIN = 1u << 1,
    BUILD_PROBE_SWAP = 1u << 2,
    DOP_ADJUSTED     = 1u << 3,
  };
  uint8_t aqe_flags = 0;
  ```
  - `PipelineTelemetryTable::RecordAqeAction(const PhysicalPlanNode* node, uint8_t flag)` ORs `flag` under `mu`.
  - `Planner::FormatExplain` (`src/planner/explain.cpp`): when `analyze == true` and `tel->aqe_flags != 0`, appends ` aqe=[...]` (comma-separated tokens: `empty-build-skip`, `inlj-to-hashjoin`, `build-probe-swap`, `dop-adjusted`) to the operator's `(actual ...)` annotation. Plain `EXPLAIN` output is 100% unchanged.
- **`PreparedStatementStats` (`src/server/session.hpp`)**:
  Extend with additive fields (preserving all existing fields):
  ```cpp
  bool psp_enabled_for_stmt = false;
  uint64_t psp_variant_count = 0;
  uint64_t psp_cache_hits = 0;
  uint64_t psp_cache_misses = 0;
  ```

---

## 3. Pillar 1: Lightweight Stage-Boundary AQE

### 3.1 Exact Materialized-Stage Row Probes
Expose a read-only `[[nodiscard]] std::optional<uint64_t> ActualOutputRows() const noexcept` accessor on every materialized breaker state (returning `std::nullopt` whenever the exact output row count is not yet materialized, so AQE conservatively abstains):
- `CteMaterializeState::ActualOutputRows()` (`cte_subquery_operators.hpp` / `cte.cpp`): returns `total_rows` iff `finalized` (tracking both in-memory & spilled rows). `CteScanSource::ActualMaterializedRows()` looks up `exec_ctx_->cte_registry->find(cte_id_)` directly so it is readable at the top of `Pipeline::Execute()` before `GetData()` has been called.
- `HashAggState::ActualOutputRows()` (`hash_agg_distinct_operators.hpp`): returns total rows across `active_results` iff `finalized && !spilled && !resident_flushed_to_partial && pending_partitions.empty()`; otherwise `std::nullopt`.
- `SortState::ActualOutputRows()` (`sort_topn_operators.hpp` / `sort.cpp`): tracks `uint64_t total_rows = 0` updated across `SortSink::Consume`, `CombineWorkerSinks`, and `TopNSink::FlushHeapToSortRun`; returns `total_rows` iff `finalized`.
- `TopNState::ActualOutputRows()` (`sort_topn_operators.hpp` / `topn.cpp`): returns `sorted_end - sorted_start` in `Mode::HEAP` (`finalized`); in `Mode::FALLBACK_SORT` (`finalized`), computes exact clamped slice `[offset, offset + limit)` over `fallback_sort->ActualOutputRows()` (handling unbounded `limit`); otherwise `std::nullopt`.
- `DistinctState::ActualOutputRows()` (`hash_agg_distinct_operators.hpp`): returns exact distinct row count iff `finalized && !spilled && pending_partitions.empty()`; otherwise `std::nullopt`.
- `PartitionedTopNState::ActualOutputRows()` (`sort_topn_operators.hpp`): returns `finalized_rows.size()` iff `finalized && mode == Mode::HASH_PARTITIONS`; returns `std::nullopt` in `Mode::FALLBACK_SORT` (where `finalized_rows` is empty and rows are filtered lazily).
- `UnionState::ActualOutputRows()` (`window_setop_operators.hpp`): returns total buffered rows iff `finalized`.
- `SetOpState::ActualOutputRows()` (`window_setop_operators.hpp` / `set_op.cpp`): in `SetOpSink::Finalize()` (`!spilled`), precomputes `in_mem_actual_rows = sum_i max(0, ComputeEmitCopies(op, left_counts[i], right_counts[i]))`; returns `std::nullopt` if `spilled`.

Define `using MaterializedRowCountFn = std::function<std::optional<uint64_t>()>;`.

### 3.2 AQE-1: Empty-Build Stage Short-Circuit (`INNER` / `SEMI` `HashJoin`)

#### Trigger Condition
After `HashJoinBuildSink::Finalize()` completes:
- `exec_ctx_->enable_aqe == true`
- `state_->join_type == JoinType::INNER || state_->join_type == JoinType::SEMI`
- `state_->build_finalized && !state_->spilled && (state_->total_build_rows == 0 || state_->build_ht.Empty())`

#### Mandatory Safety Gate (100% SQL / MVCC / SSI Soundness)
Skipping a probe pipeline (or its dependency pipelines) is permitted **only** if ALL of the following hold:
1. **Non-`SERIALIZABLE` isolation**: `txn == nullptr || txn->isolation_level() != IsolationLevel::SERIALIZABLE` (never skip `SIRead` predicate locks under `SERIALIZABLE`).
2. **MVCC Snapshot Compatibility**: Every `SEQ_SCAN`, `INDEX_SCAN`, and `MULTI_INDEX_SCAN` inside the skipped probe prefix / dependency subtree MUST satisfy `table != nullptr && (txn == nullptr || table->min_compatible_read_ts <= txn->read_ts())` (and for `INDEX_SCAN`/`MULTI_INDEX_SCAN`, every index satisfies `created_commit_ts <= txn->read_ts()`), so a mandatory `40001 SERIALIZATION_FAILURE` from `Catalog::CheckTableSnapshotCompatible` is **never** swallowed!
3. **Side-effect & fault-free probe prefix**: Every node in the skipped probe prefix / dependency subtree satisfies `!SubtreeMayFaultOrHaveSideEffects(node)`:
   - Rejects `INSERT`, `UPDATE`, `DELETE`, `LOCK_ROWS`, `TABLE_FUNC`, `DEPENDENT_JOIN`, `RECURSIVE_UNION`.
   - Rejects any node whose bound expressions contain `VOLATILE` scalar functions, `SUBQUERY`, or `MayRaiseRuntimeError`.
4. **Zero-row invariant for downstream operators**: Only operators strictly upstream of the guarded `HashJoinProbeOp` are skipped from execution (no streaming `PhysicalOperator` in RockSQL synthesizes rows on 0-row input), while `sink_->Finalize()` **always runs** so ungrouped global aggregates (`SELECT COUNT(*) FROM big JOIN empty_t ON ...`) still emit their required `(0)` row.

#### Wiring
- Store `std::vector<EmptyBuildGuard> empty_build_guards_` (where `struct EmptyBuildGuard { std::shared_ptr<HashJoinState> state; const PhysicalPlanNode* plan_node; };`) on `Pipeline`, supporting arbitrarily chained non-`build_outer` `HashJoin`s sharing one pipeline!
  - Attached to probe dependency pipelines emitted while lowering `hj.children[1]` when `hj.join_type ∈ {INNER, SEMI}` and the entire `hj.children[1]` subtree passes the safety gate.
  - Attached to the probe pipeline containing `HashJoinProbeOp` when `source_` and all operators strictly preceding *that* `HashJoinProbeOp` pass the safety gate.
- At the top of `Pipeline::Execute()` (before `CanParallelizePipeline()`) and once on the first call to `Pipeline::PullNextChunk()` (guarded by `!stream_.initialized` so telemetry is never double-recorded):
  - If any guard triggers:
    - Record `AqeActionFlags::EMPTY_BUILD_SKIP` on `guard.plan_node` in `telemetry_`.
    - Close `operators_` and `source_` cleanly (0 RocksDB seeks).
    - In `Execute()`: call `sink_->Finalize()` and return its status.
    - In `PullNextChunk()`: call `CloseStream()` and return `SourceResult::FINISHED`.

---

### 3.3 AQE-2: Adaptive Materialized-Boundary `INLJ -> HashJoin` Fallback

#### Eligibility
Applies to `PhysicalIndexNestedLoopJoinNode` (`inlj`) when ALL of the following hold at `PipelineBuilder` time (`exec_ctx != nullptr && exec_ctx->enable_aqe && exec_ctx->enable_hashjoin && exec_ctx->enable_seqscan`):
1. `inlj.join_type ∈ {INNER, LEFT, SEMI, ANTI}`.
2. `inlj.children[0]` (outer driver) lowers directly to a **materialized breaker source** (`CTE_SCAN`, `HASH_AGG`, `SORT`, `TOP_N`, `DISTINCT`, `PARTITIONED_TOP_N`, `UNION`, `SET_OP`) with zero filtering operators between the breaker and `INLJ` (0+ 1:1 `PhysicalProjectionNode`s allowed).
3. `inlj.children[1]` is `PhysicalIndexScanNode` (`inner`) with:
   - `inner.spec.ranges.size() == 1`
   - `!inner.spec.ranges[0].eq_prefix_exprs.empty()`
   - `!inner.spec.ranges[0].range_low.has_value() && !inner.spec.ranges[0].range_high.has_value()` (pure equi-join lookup)
   - Inner key column list resolved cleanly: `inner.spec.index.has_value() ? index->key_columns[i].col_idx : inner.table->pk_col_indices[i]` (requiring `!inner.table->has_hidden_rowid` when PK).
   - Every `eq_prefix_exprs[i]` has `return_type == inner.table->columns[inner_key_cols[i]].type`.
4. `inlj.inner_residual_filter == nullptr` OR `ExprIsPureAndFaultFreeForAqe(inlj.inner_residual_filter.get())` (no `VOLATILE`, `SUBQUERY`, or `MayRaiseRuntimeError`, so evaluating `inner_residual_filter` over all rows of `inner.table` during HashJoin build cannot trigger extra side effects or faults on unprobed inner rows).

#### Runtime Cost Crossover (Checked Once on First `AdaptiveInljProbeOp::Execute()`)
1. Read `outer_rows_opt = outer_row_count_fn_()`. If `!outer_rows_opt.has_value()` or `*outer_rows_opt < kAqeInljMinRows` (`256`), stay on `IndexNestedLoopProbeOp`.
2. Require significant underestimate: `*outer_rows_opt >= std::max(1.0, estimated_outer_rows_) * 4.0`.
3. Price `INLJ` vs `HashJoin` using `CostModel` defaults (`inner_rows` from `Catalog::GetTableStats`, fallback `kDefaultTableRows`, and `work_mem` spill penalty):
   - `inlj_cost = actual_outer * (inlj_probe_setup_cost + est_inner_matches_per_probe * inner_row_cost)`
   - `est_build_bytes = inner_rows * est_inner_row_width`
   - `spill_extra = (est_build_bytes > work_mem_bytes) ? (inner_rows * spill_io_penalty) : 0.0`
   - `hj_cost = inner_rows * seq_page_cost + inner_rows * hash_build_row_cost + actual_outer * hash_probe_row_cost + spill_extra`
4. Switch to `HashJoin` iff `hj_cost < inlj_cost * 0.80`.

#### Exact Semantics, Column Alignment & Buffer Handling
When switching to `HashJoin` inside `AdaptiveInljProbeOp::EnsureModeDecided()`:
- **Build Side (`inner`)**:
  - `inner_scan_cols` starts with `inner.projected_col_indices` verbatim, then appends any deduplicated `inner_key_col` not already present, recording each key column's slot index `inner_key_slot[i]` in `inner_scan_cols`.
  - Run a one-shot internal `Pipeline`: `PhysicalSeqScan(inner.table, inner_scan_cols, txn, &build_ctx)` -> optional `PhysicalFilter(inner_residual_filter)` -> `HashJoinBuildSink(hj_state, build_keys, &build_ctx)`.
  - `build_ctx` copies `*exec_ctx_` and sets `build_ctx.max_parallel_workers = 0` whenever `inner_residual_filter != nullptr` (preventing unguarded parallelization of a filter without a backing `PhysicalPlanNode`).
  - `PhysicalSeqScan` enforces `Catalog::CheckTableSnapshotCompatible` and acquires `SIRead` locks under `SERIALIZABLE` automatically.
- **Probe Side (`outer`) & `HashJoinState` Schema**:
  - `hj_state->join_type`: `INNER -> INNER`, `LEFT -> RIGHT` (`probe_outer = true`), `SEMI -> SEMI`, `ANTI -> ANTI` (`build_outer` is **always `false`** -> 100% streaming, including spilled Grace-Hash `Drain()` and streaming portals!).
  - `hj_state->output_build_first = false`.
  - `hj_state->build_types = inner_scan_types`, `hj_state->probe_types = outer_types`.
  - `hj_state->output_types`:
    - `SEMI` / `ANTI`: `outer_types`.
    - `INNER` / `RIGHT`: `outer_types || inner_scan_types`.
    - This guarantees `HashJoinState::InitResidualChunkFor` / `ProbeBatch` align `[outer_cols..., inner_orig_cols...]` as the exact prefix of `cand_chunk`, matching `inlj.residual_condition` with **zero slot remapping**!
  - Whenever `needs_output_remap` (`inner_scan_cols.size() > inner_orig_n` OR `!inlj.output_outer_first`):
    - Allocate an internal `DataChunk hj_out_chunk_` initialized to `hj_state->output_types`, pass `&hj_out_chunk_` to `hj_probe_op_->Execute` / `Drain`, reset before each call, and populate `*output` (matching `inlj.schema`) via zero-copy `Vector::Reference` + `output->SetCardinality(hj_out_chunk_.size())`.
  - Record `AqeActionFlags::INLJ_TO_HASHJOIN` on `&inlj` in `telemetry_`. (Note: in `EXPLAIN ANALYZE`, the unexecuted child `inlj.children[1]` `IndexScan` cleanly renders as `(never executed)` because the fallback scanned `inner.table` via `SeqScan` inside `AdaptiveInljProbeOp`.)
  - Destroy `inlj_op_` immediately on switch; `Close()` cleans up whichever operator (`inlj_op_` or `hj_probe_op_`) is active so `MemoryManager` leaks 0 bytes on early `LIMIT`, error, or portal close.

---

### 3.4 AQE-3: Adaptive Materialized-Boundary `HashJoin` Build/Probe Swap

#### Eligibility
Applies to `PhysicalHashJoinNode` (`hj`) when ALL of the following hold at `PipelineBuilder` time (`exec_ctx != nullptr && exec_ctx->enable_aqe`):
1. `hj.join_type ∈ {INNER, LEFT, RIGHT, FULL}` (excludes `SEMI`, `ANTI`, `MARK`, `SINGLE`).
2. `hj.children[0]` (planned Build side) lowers directly to a **materialized breaker source** (`CTE_SCAN`, `HASH_AGG`, `SORT`, `TOP_N`, `DISTINCT`, `PARTITIONED_TOP_N`, `UNION`, `SET_OP`) with 0+ 1:1 `PhysicalProjectionNode`s (no intervening filters).
3. `hj.children[1]` does NOT contain `DEPENDENT_JOIN` / `RECURSIVE_UNION` / DML.
4. **Parallelism Preservation Gate**: When `exec_ctx->max_parallel_workers > 1` AND `!hj_build_outer` AND `hj.children[1]` is a parallelizable `PhysicalSeqScan` pipeline with `hj.children[1]->estimated_rows >= exec_ctx->min_parallel_rows`, keep the native morsel-parallel `PhysicalSeqScan -> HashJoinProbeOp` pipeline (avoiding any single-thread downgrade on large parallel star joins where a small materialized build would rarely exceed `4x` a massive probe fact table anyway). Whenever `max_parallel_workers <= 1`, OR `hj.children[1]` is materialized / non-`SeqScan` / `< min_parallel_rows`, OR `hj_build_outer == true`, wrap in `AdaptiveHashJoinSource`.
5. `!hj.rf_builds.empty()` IS permitted: in the non-swapped path, `exec_ctx_->runtime_filters` is shared intact so `HashJoinBuildSink` populates `hj.rf_builds` normally; in the swapped path, `swapped_rf_builds = {}` leaves those runtime filters `published == false`, which probe-side scans safely treat as pass-through.

#### Execution Architecture (`AdaptiveHashJoinSource`)
1. At `PipelineBuilder` time:
   - Lower `hj.children[0]` completely into `pipelines` (its dependency breaker pipeline(s) run BEFORE `AdaptiveHashJoinSource` starts!) capturing `(child0_src, child0_src_plan, child0_ops, child0_op_plans, child0_row_count_fn)`.
   - If `hj.children[1]` ALSO lowers directly to a materialized breaker source, lower `hj.children[1]`'s dependency breaker pipeline(s) into `pipelines` too, capturing `(child1_src, ..., child1_row_count_fn)` so **both** sides' exact `actual_rows` are known!
   - Otherwise, store `const PhysicalPlanNode* right_plan = hj.children[1].get()` (unexecuted).
2. On first `AdaptiveHashJoinSource::GetData(DataChunk* out)` (lazy `EnsureInitialized()`):
   - Read `actual_build_opt = child0_row_count_fn_()`.
   - Read `probe_rows`: exact `*child1_row_count_fn_()` if `children[1]` was also materialized, else `std::max(1.0, hj.children[1]->estimated_rows)`.
   - **Empty-Build Short-Circuit**: if `actual_build_opt == 0 && hj.join_type == JoinType::INNER` and `hj.children[1]` passes the AQE-1 safety gate (non-`SERIALIZABLE`, snapshot-compatible, pure/fault-free) -> mark `finished_ = true`, record `EMPTY_BUILD_SKIP`, return `FINISHED`!
   - **Swap Decision**:
     - Trigger swap iff `actual_build_opt.has_value() && *actual_build_opt >= kAqeSwapMinRows (256) && static_cast<double>(*actual_build_opt) > std::max(1.0, probe_rows) * 4.0` AND (`!child1_row_count_fn_` || `child1_row_count_fn_().has_value()`).
   - **Lowering `hj.children[1]` (Critical C4 Invariant)**:
     - Whenever `right_plan_ != nullptr`, lower `right_plan_` strictly via `BuildPipelineChain(*right_plan_, txn_, /*allow_m3=*/true, exec_ctx_, telemetry_, &right_dep_pipelines, ...)`, sharing the caller's `exec_ctx_` (preserving `runtime_filters`!) and `telemetry_` (zero double-`loops`!).
     - Execute every dependency pipeline in `right_dep_pipelines` sequentially before running the Build/Probe pipeline that consumes `right_src`!
   - **Normal vs Swapped Wiring**:
     - **Normal**: `HashJoinState` with original orientation + `hj.rf_builds`. Run `child0_src -> child0_ops -> HashJoinBuildSink`, then stream/execute `right` through `HashJoinProbeOp` (or `HashJoinProbeSink` + `HashJoinUnmatchedSource` if `build_outer`).
     - **Swapped**: Flip `join_type` (`LEFT <-> RIGHT`, `INNER`/`FULL` unchanged), `!output_build_first`, swap `build_keys <-> probe_keys`, swap `build_types <-> probe_types`, keep `residual_condition` **unchanged** (flipping both `(build <-> probe)` and `output_build_first` preserves `PhysicalHashJoinNode::schema` column order bit-for-bit!), `swapped_rf_builds = {}`. Run `right` -> `HashJoinBuildSink`, then stream/execute already-materialized `child0_src -> child0_ops` through `HashJoinProbeOp` (or `HashJoinProbeSink` + `HashJoinUnmatchedSource` if `swapped_build_outer`). Record `AqeActionFlags::BUILD_PROBE_SWAP` on `&hj` in `telemetry_`.
   - `AdaptiveHashJoinSource::Close()` idempotently closes active probe pipeline / unmatched source / `HashJoinState::Cleanup()` releasing 100% of tracked bytes.

---

### 3.5 AQE-4: Adaptive Stage Parallelism (Dynamic DOP)
In `Pipeline::Execute()` (`src/execution/pipeline.cpp`), when `exec_ctx_->enable_aqe == true` and `CanParallelizePipeline() == true`:
- If `source_` is `CteScanSource`:
  - Read `auto actual_rows_opt = cte_scan->ActualMaterializedRows()` (directly via `exec_ctx_->cte_registry->find(cte_id_)`!).
  - If `actual_rows_opt.has_value()`:
    - Let `uint64_t threshold = static_cast<uint64_t>(std::max(1.0, exec_ctx_->min_parallel_rows))` (default `4096`).
    - If `*actual_rows_opt < threshold`: `adaptive_workers = 1` (downgrade to sequential execution — zero thread-pool spawn/barrier overhead!).
    - Else: `adaptive_workers = std::min<uint32_t>(max_avail_workers, static_cast<uint32_t>(std::max<uint64_t>(2, *actual_rows_opt / threshold)))`.
    - If `adaptive_workers != max_avail_workers`: record `AqeActionFlags::DOP_ADJUSTED` on `source_plan_node_` in `telemetry_`.
    - If `adaptive_workers <= 1`: fall through directly to sequential `Pipeline::Execute()`.
    - Else: call `ExecuteParallel(adaptive_workers)`.

---

## 4. Pillar 2: Parameter-Sensitive Plan Cache (PSP)

### 4.1 Selectivity-Only Sample Parameter Injection (`SelectivityConfig::sample_params`)
To compile reusable `$n`-parameterized variant plans without baking literals into `PhysicalPlanNode`:
1. In `src/optimizer/optimizer_context.hpp`:
   - Forward-declare `class Value;` + `#include <vector>`.
   - Add `const std::vector<Value>* psp_sample_params = nullptr;` to `OptimizerContext` (strictly OUTSIDE `OptimizerConfig` so GUC cache-key equality is untouched).
   - Add `const std::vector<Value>* sample_params = nullptr;` to `SelectivityConfig`.
   - Add `SelectivityConfigFrom(const OptimizerContext& ctx)` populating `sample_params = ctx.psp_sample_params` alongside existing `SelectivityConfigFrom(const OptimizerConfig&)`.
2. Thread `SelectivityConfigFrom(ctx)` across **all 7 cost/search/property files**:
   - `cost_model.cpp`, `index_selection.cpp`, `join_order.cpp`, `join_hypergraph.cpp`, `eager_aggregation.cpp`, `cte_cost_optimizer.cpp`, `physical_optimizer.cpp`.
   - Explicitly keep `constraint_rewrites.cpp` on `SelectivityConfigFrom(ctx.config)` (`sample_params == nullptr`).
3. Inside `src/optimizer/selectivity_estimator.cpp`:
   - Add `ResolveConstantOrSampleParam(const BoundExpr* expr, const std::vector<Value>* sample_params) -> std::optional<Value>`:
     - Fast path for `BoundConstantExpr`: returns `expr->value`.
     - Fast path for `BoundParamExpr`: checks **1-based** `param.param_idx >= 1 && param.param_idx <= sample_params->size()` -> returns `(*sample_params)[param.param_idx - 1]`.
     - Pure constant/param wrapper trees (`BoundCastExpr`, `BoundUnaryExpr` over `CONSTANT`/`PARAM` with zero `COLUMN_REF`/`SCALAR_FUNC`/`SUBQUERY`): evaluates once against a 1-row empty `DataChunk` via `ExpressionExecutor::Evaluate(expr, dummy_chunk, &out_vec, &eval_ctx)` with `eval_ctx.params = sample_params` (returning `std::nullopt` on any error).
   - Thread `sel_cfg` into `ExtractColConstComparisonT`, `EstimateSingleComparisonSelectivityT`, `TryExtractMcvClauseT` (`:1952, 2322`), `EstimateAndConjunctsSelectivityT`, and `EstimateIndexSpecSelectivity` / `EstimateIndexRangeSelectivity`.
   - **Strict Soundness Invariants**:
     - `ConstantFolding` & `ConstraintRewrites` NEVER see `sample_params`.
     - `LogicalProperties::known_empty` NEVER becomes `true` from `sample_params` (`IndexRangeHasNullConstBound` checks `CONSTANT` only).
     - `IndexSelection` still stores the original `BoundParamExpr($k)` inside `IndexScanSpec::ranges`, never the sample literal!

### 4.2 Parameter Sensitivity Analysis & Bucket Classification (`src/optimizer/psp_dispatcher.{hpp,cpp}`)

#### Sensitivity Analyzer (`AnalyzePspSensitivity`)
`PspStatementProfile AnalyzePspSensitivity(const BoundStatement& stmt, const Catalog& catalog, uint64_t snapshot_read_ts)`:
1. Recursively traverses `BoundSelect` (`where_clause`, `from` join `ON` clauses, derived `FROM` subqueries, `with_ctes`, `set_left`/`set_right` set operations, and `BoundSubqueryExpr` bodies), `BoundUpdate::where_clause`, and `BoundDelete::where_clause`.
2. Extracts binary comparisons `col <op> param_expr` (and flipped forms) where `<op> ∈ {EQ, LT, LTE, GT, GTE}`, unwrapping `BoundCastExpr` on both column and parameter sides (rejecting `LIKE`/`ILIKE`, which require compile-time literal prefixes and stay on existing Custom-Plan fallback).
   - Records 1-based `param_idx`, `table_id`, `col_id`, `col_type`, `cmp_type` (target comparison type after cast), and `op`.
3. Marks a predicate PSP-sensitive iff:
   - Base table has `TableStats` with `row_count >= kPspMinTableRows` (`100`) and target column has `ColumnStats`.
   - **Skew / range-spread criterion**:
     - For `EQ`: MCV list has `max_mcv_freq >= 0.05` OR (`!mcv_freqs.empty()` and `max_mcv_freq >= 5.0 * non_mcv_avg_freq`).
     - For range (`LT`, `LTE`, `GT`, `GTE`): column has `>= 2` histogram bounds.
   - **Plan-impact criterion**: column is a leading key of at least one MVCC-visible index (`PK` or secondary index with `created_commit_ts <= snapshot_read_ts`) OR the query references `>= 2` base tables (joins can flip order/algorithm on selectivity swings).
4. Pairs two-sided parameterized ranges on the same `(table_id, col_id)` (`col >/>= $p_low AND col </<= $p_high`) into a single `PspRangePairSpec` (`low_param_idx`, `low_inclusive`, `high_param_idx`, `high_inclusive`) so `WHERE ts BETWEEN $1 AND $2` buckets on actual range width!
5. Retains up to `kMaxPspTrackedParams = 3` deterministic specs. If `0` specs survive: `profile.is_sensitive = false` (zero change from existing PostgreSQL `auto` cache!).

#### Fast $O(\log N)$ Bucket Classifier (`ClassifyPspBucket`)
`uint32_t ClassifyPspBucket(const PspStatementProfile& profile, const std::vector<Value>& bound_params, const Catalog& catalog)`:
- For each tracked spec in `profile.specs`:
  - Read 1-based `bound_params[param_idx - 1]` and cast to `spec.cmp_type` via `Value::CastTo` if types differ (on cast error or `IsNull()` -> `PspSelectivityBucket::NULL_VAL`).
  - Compute exact single-column selectivity `sel ∈ [0.0, 1.0]` using `CostModel` helpers:
    - Single `EQ` / range: `CostModel::EstimateColumnParamSelectivity(col_stats, col_type, op, val, table_rows)`
    - Paired range: `CostModel::EstimateColumnRangeSelectivity(col_stats, col_type, low_val, low_inc, high_val, high_inc, table_rows)` (clamped to `[0.0, 1.0]`, returning `0.0` if `low > high`)
  - Map `sel` to 2-bit bucket:
    - `NULL_VAL` = `0`
    - `LOW` (`sel < 0.01`) = `1`
    - `MEDIUM` (`0.01 <= sel < 0.15`) = `2`
    - `HIGH` (`sel >= 0.15`) = `3`
  - Pack into `uint32_t` bucket key (`key |= (bucket << (2 * i))`).

### 4.3 Integration into `Session::PreparePlanForExecution` & `Session::ExecuteExplain`
Inside `PlanCacheState` (`src/server/session.hpp`):
```cpp
static constexpr size_t kMaxPspVariants = 8;

bool psp_profile_computed = false;
PspStatementProfile psp_profile;
struct PspVariantEntry {
  uint32_t bucket_key = 0;
  CachedGenericPlan plan;
};
// Bounded LRU cache (most-recently-used at `back()`, evict `front()` at cap).
std::vector<PspVariantEntry> psp_variants;
uint64_t total_psp_hits = 0;
uint64_t total_psp_misses = 0;
```
- **Invalidation**: Any mismatch on `ddl_epoch`, `search_path`, `timezone`, `param_types`, `table_stats_versions`, or `optimizer_config` resets `psp_profile_computed`, `psp_profile`, and `psp_variants` alongside `generic_plan` and warmup counters.
- **Mode precedence**:
  - `FORCE_CUSTOM_PLAN`: unchanged.
  - `FORCE_GENERIC_PLAN` or `cur_param_types.empty()`: unchanged.
  - `AUTO` with parameters:
    - When `gucs_.effective.enable_psp_cache && exec_ctx != nullptr && exec_ctx->params != nullptr && !exec_ctx->params->empty()`:
      - Lazily compute `psp_profile` once per valid cache epoch (recording `tracked_*` invalidation fingerprint from `bound_tables`).
      - If `psp_profile.is_sensitive`:
        - Compute `bucket_key = ClassifyPspBucket(psp_profile, *exec_ctx->params, *catalog)`.
        - **HIT** (`entry.bucket_key == bucket_key && txn->read_ts() >= entry.plan.max_meta_created_commit_ts`):
          - Promote entry to `back()` (LRU), re-acquire `post_bind_seq_mdl_targets`, increment `total_psp_hits` and `total_generic_executions`, return `entry.plan.physical_plan`.
        - **MISS** (or older `REPEATABLE READ` snapshot):
          - Build variant Generic Plan with `opt_ctx.psp_sample_params = exec_ctx->params` (retaining all `BoundParamExpr($n)` placeholders!).
          - If `!built.any_index_hidden_by_snapshot`: insert/replace `bucket_key` at `back()`, evicting `front()` if `size() > kMaxPspVariants`.
          - Increment `total_psp_misses` and `total_generic_executions`, return `built.entry.physical_plan`.
      - If `!psp_profile.is_sensitive`: fall through 100% identically to existing 5-run warmup + single Generic Plan logic.
- **`Session::ExecuteExplain` (`src/server/session_ddl.cpp:1675`)**:
  - In `AUTO` mode with `enable_psp_cache == true` and bound params, compute `AnalyzePspSensitivity(*bound, *catalog, txn->read_ts())`. ONLY when `profile.is_sensitive == true`, pass `opt_ctx.psp_sample_params = exec_ctx->params` (keeping `$n` placeholders intact!) so `EXPLAIN` over Extended Query matches the exact PSP variant plan executed by `ExecutePortal`, while non-sensitive queries stay 100% identical to baseline `PlanCacheTest`.

---

## 5. Module Layout & Verification Plan

### New / Modified Files
- **New**:
  - `src/optimizer/psp_dispatcher.{hpp,cpp}`
  - `src/execution/operators/adaptive_join.cpp`
  - `tests/unit/phase4_5b_aqe_test.cpp`
  - `tests/unit/phase4_5b_psp_cache_test.cpp`
  - `tests/integration/phase4_5b_integration_test.cpp`
  - `tests/e2e/test_phase4_5b_aqe_and_psp.py`
- **Modified**:
  - `src/optimizer/optimizer_context.hpp`, `src/optimizer/selectivity_estimator.cpp`, `src/optimizer/cost_model.{hpp,cpp}`, `src/optimizer/index_selection.cpp`, `src/optimizer/logical_properties.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/join_hypergraph.cpp`, `src/optimizer/eager_aggregation.cpp`, `src/optimizer/cte_cost_optimizer.cpp`, `src/optimizer/physical_optimizer.cpp`
  - `src/planner/physical_plan.hpp`, `src/planner/explain.cpp`
  - `src/execution/exec_context.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_builder.cpp`, `src/execution/operators/join_operators.hpp`, `src/execution/operators/cte_subquery_operators.hpp`, `src/execution/operators/cte.cpp`, `src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/sort_topn_operators.hpp`, `src/execution/operators/sort.cpp`, `src/execution/operators/topn.cpp`, `src/execution/operators/window_setop_operators.hpp`, `src/execution/operators/set_op.cpp`
  - `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_guc.cpp`, `src/server/session_extended.cpp`, `src/server/session_ddl.cpp`, `src/server/session_streaming.cpp`
  - `CMakeLists.txt`, `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`

### Verification Gate
1. `cmake --build build -j 4` -> **0 errors, 0 warnings** (`-Wall -Wextra -Wpedantic`).
2. `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> **100% PASS**.
3. `ctest --test-dir build -L e2e --output-on-failure` -> **100% PASS**.
4. Independent `pro` whole-branch code review + single TDD hardening pass before final gate.
