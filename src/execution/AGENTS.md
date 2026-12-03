# `src/execution/` — Push-Based Vectorized Pipeline Engine

Read root `AGENTS.md` first. This file covers `execution`-specific invariants.

## Execution Model & Layering
- **Strict decoupling**: `execution` MUST NEVER call `planner` or `optimizer` at runtime. Expression subqueries execute precompiled `BoundSubqueryExpr::compiled_plan`.
- **Push-based pipeline roles (`operator_base.hpp`)**:
  - `PhysicalSource`: produces `DataChunk`s (`<= kStandardVectorSize = 1024`).
  - `PhysicalOperator`: streaming transform; may return `output->size() == 0` with `NEED_MORE_INPUT` (pipeline skips downstream for empty chunks), `HAVE_MORE_OUTPUT` for multi-chunk fan-out, `FINISHED` for early termination (`LIMIT`), and `Drain()` for post-EOF spilled output (e.g., Grace Hash Join).
  - `PhysicalSink`: terminal consumer / pipeline breaker (`Consume` + `Finalize`).
- **Iterator teardown**: Every `PhysicalSource` and probe `PhysicalOperator` holding a `TxnIterator` MUST release it in `Close()` and destructor so no iterator survives past `Transaction::CommitStatement()`, early `LIMIT`, portal close, or error.

## Critical Lifetime, Memory & Spill Invariants
- **Member destruction order**:
  1. Declare `MemoryTracker` **FIRST** inside operator/breaker state structs (before `TupleDataCollection`, `LinearProbingHashTable`, or any tracked container).
  2. Declare `SequentialSpillFile` **BEFORE** any `SequentialSpillFile::Reader` or cursor referencing it.
  3. In `PipelineBuilder::BuildExecutor`, keep `owned_telemetry` declared **BEFORE** `effective_ctx` so states flushing telemetry on unwind never dangle.
- **Spill hygiene**:
  - Large blocking operators (`Sort`, `TopN`, `Distinct`, `HashAgg`, `HashJoin`, `SetOp`, `Window`, `CteMaterialize`, `RecursiveUnion` dedup) MUST account memory via `MemoryTracker` (`work_mem`) and spill when `!spill_dir.empty()`.
  - Always flush a `SequentialSpillFile` before calling `NewReader()`.
  - Every exit path (EOF, early `LIMIT`, error, cancellation, destructor) MUST unlink temporary `.spill` files (`0` leftover files).
- **Context propagation (`exec_context.hpp`)**:
  - Keep `ExecContext` an aggregate with `params` first.
  - Every helper constructing a child `ExecContext` (`pipeline.cpp::MakeEffectiveExecContext`, `expr/subquery_executor.cpp`) MUST propagate all statement-scoped fields (`cte_registry`, `work_table_registry`, `subquery_cache`, `telemetry`, `activity`, `session_registry`, `seq_state`, `memory_manager`, `work_mem_bytes`, `spill_dir`, `lock_timeout_ms`, `parallel_executor`, `max_parallel_workers`, `enable_runtime_filter`, timestamps) and allocate a fresh `runtime_filters` (`RuntimeFilterRegistry`) per plan execution so nested `InitPlan`/`SubPlan`/`RecursiveUnion` plans never collide on `filter_id`.
- **Parallel execution (`ParallelExecutor` & `Pipeline::ExecuteParallel`)**:
  - `ParallelExecutor::RunParallel` MUST propagate coordinator thread-local state (`ScopedTimeZone`, `ScopedCatalogTxnView`, `ScopedSearchPath`) to every helper worker thread and guard against nested parallel dispatch via `InParallelWorker()`.
  - Parallel `HashJoinProbeOp` worker clones use `owns_shared_cleanup = false`; only the coordinator cleans up shared `HashJoinState` after `RunParallel` joins.
  - Worker-local sinks (`HashAgg`, `Sort`, `TopN`, `Distinct`, `HashJoinBuild`) forward worker `tracker.peak_bytes()` telemetry during `CombineWorkerSinks` and unlink all worker `.spill` files on error or cancel.
- **Cooperative cancellation**: Check `exec_ctx->CheckCancelled()` inside operator, spill, and recursive iteration loops.
- **PG equality & hashing**: Use `RowLayout` / `TupleDataCollection` canonical hashing and `IS NOT DISTINCT FROM` equality (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, canonical `INTERVAL`/`JSONB`).

## Targeted Tests
`ctest --test-dir build -R "exec|pipeline|spill|hash_join|hash_agg|merge_join|sort|topn|window|cte|subquery|distinct|set_op" -j 4 --output-on-failure`
