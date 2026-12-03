# RockSQL — Project Agent Guidelines (`AGENTS.md`)

RockSQL is a single-node PostgreSQL-compatible relational database in **C++20** built on **RocksDB**, using `libpg_query` (Protobuf) for SQL parsing, a vectorized push-based pipeline engine, MVCC/SSI transactions, and an Asio coroutine PG wire server.

---

## 1. Build, Test & Verification Commands

- **Toolchain**: CMake (`CMakePresets.json` preset `default`), Ninja, vcpkg (`VCPKG_ROOT`), C++20, `-Wall -Wextra -Wpedantic`.
- **Configure (only if `build/` missing)**: `cmake --preset default`
- **Build**: `cmake --build build -j 4`
  - **Hard gate**: MUST compile with **0 warnings** under `-Wall -Wextra -Wpedantic`.
- **Three-Tier Test Architecture**:
  - **Fast targeted run**: `ctest --test-dir build -R "<TestRegex>" -j 4 --output-on-failure`
  - **Tier 1 + 2 (all non-E2E: unit + integration + sqllogictest)**:
    `ctest --test-dir build -LE e2e -j 4 --output-on-failure`
  - **Tier 3 (live TCP `psycopg` E2E against `rocksql-server`)**:
    `ctest --test-dir build -L e2e --output-on-failure`
    (Uses project-local `.venv/bin/pytest`; single file: `ROCKSQL_SERVER_BIN=./build/rocksql-server .venv/bin/pytest -v tests/e2e/<file>.py`)
- **Final Verification Gate**: Before claiming any feature or fix complete, run the full build (0 warnings) + full `-LE e2e` suite + full `-L e2e` suite after the final edit. Do not run the full suite after every tiny edit—use targeted `-R` runs during iteration.

---

## 2. Non-Negotiable Constraints

### Git & Commits
- **NEVER run `git push`** (local commits only; pushing is strictly user-initiated).
- **Feature-grouped Conventional Commits**: Group commits cleanly by milestone/feature (`docs(spec,plan): ...`, `feat(<scope>): ...`, `fix(<scope>): ...`). Never bundle unrelated changes into one commit, and never amend pushed history.

### Dependencies & Layer Boundaries
- **Zero unapproved external dependencies**: Do NOT modify `vcpkg.json` without explicit user approval. Fixed stack: `rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `fmt`, `cli11`, `asio`, `gtest`.
- **`libpg_query` isolation**: `<protobuf/pg_query.pb-c.h>` is strictly private to `src/parser/`. Always call `pg_query_free_parse_result`. All downstream modules depend solely on `src/parser/ast.hpp`.
- **Strict acyclic layering**:
  `common -> storage -> txn -> catalog -> parser -> binder -> function -> planner <-> optimizer -> execution -> server`
  - `execution` MUST NEVER call `planner` at runtime (expression subqueries are precompiled into `BoundSubqueryExpr::compiled_plan` during `Planner::CreatePhysicalPlan`).
  - Keep internal headers (`*_internal.hpp`) private to their own module directory.

### Code Style & Documentation
- **English-only repository docs & comments**: All repository files—including `AGENTS.md`, `docs/specs/`, `docs/plans/`, commit messages, and source/header comments—MUST be written in **English** (regardless of the language used in chat).
- **Logical blank lines**: Separate distinct conceptual steps inside functions and class definitions with clean blank lines; avoid dense, unbroken walls of code.
- **High-signal comments**:
  - Every source/header file begins with a module banner stating its role and key invariants.
  - Document non-obvious invariants on structs/classes (especially member destruction order, locking order, ownership, and PG semantic edge cases).
  - Comment **why** on tricky algorithms and guards rather than narrating syntax.

---

## 3. Architecture & High-Risk Invariants

### Logical vs Physical IR (`Binder` / `Planner` / `Optimizer`)
- **Position-independent `ColumnBinding`**: `Binder`, `LogicalPlanNode`, and all `Optimizer` passes MUST identify columns via `ColumnBinding{table_index, column_index}` (`LogicalPlanNode::bindings.size() == schema.size()`). Lower to 0-based physical `col_idx` / `outer_col_idx` strictly once in `Planner::CreatePhysicalPlan`.
- **Exhaustive `switch` sync checklist**: Whenever adding a new `BoundExprKind`, `BoundTableRefKind`, `LogicalPlanKind`, or `PhysicalPlanKind`, update ALL of:
  - `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/binder.cpp` (`CollectView*Deps`)
  - `src/optimizer/param_substitution.cpp`, `src/server/mdl_extractor.cpp`
  - All 8 optimizer passes (`constant_folding`, `subquery_decorrelate`, `outer_join_simplify`, `predicate_pushdown`, `equivalence_class`, `join_order`, `index_selection`, `column_pruning`)
  - All 4 switches in `src/optimizer/cost_model.cpp`
  - `ForEachPhysicalNodeExpr` (`src/planner/physical_plan.hpp`), `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`, `src/execution/pipeline.cpp`
- **Subplan storage**: Store all child physical subplans in `PhysicalPlanNode::children` so telemetry registration, index-watermark checks, expression visitors, and `EXPLAIN` traverse them uniformly.

### Execution, Memory Governance & Spill Safety
- **Member destruction order (CRITICAL)**:
  - Declare `MemoryTracker` **FIRST** (before any `TupleDataCollection`, `LinearProbingHashTable`, or tracked container) so tracked bytes are released before the tracker destructs.
  - Declare `SequentialSpillFile` **BEFORE** any `SequentialSpillFile::Reader` or cursor referencing it.
  - In `PipelineBuilder::BuildExecutor`, keep `owned_telemetry` declared **BEFORE** `effective_ctx` so operator states flushing telemetry on unwind never dangle.
- **Bounded memory & spill hygiene**: Large blocking/buffering operators MUST account memory via `MemoryTracker` (`work_mem`) and spill via `SequentialSpillFile` when `!spill_dir.empty()`. Always flush before opening `NewReader()`. Every exit path (EOF, early `LIMIT`, portal close, error, cancellation) MUST unlink temporary `.spill` files cleanly (assert `0` leftover `.spill` files in tests).
- **Cooperative cancellation & context propagation**: Check `exec_ctx->CheckCancelled()` in operator/spill loops. Any code building a child `ExecContext` (`pipeline.cpp::MakeEffectiveExecContext`, `expr/subquery_executor.cpp`) MUST propagate all statement-scoped fields (`cte_registry`, `work_table_registry`, `subquery_cache`, `telemetry`, `activity`, `memory_manager`, `work_mem_bytes`, `spill_dir`, etc.).

### PostgreSQL Compatibility
- Return exact PostgreSQL SQLSTATE codes (`src/common/status.hpp`, e.g., `42P19`, `42804`, `42P20`, `42803`, `42P18`, `22003`, `57014`, `0A000`) rather than generic `INTERNAL_ERROR`.
- Grouping, `DISTINCT`, `INTERSECT`/`EXCEPT`, `UNION`, and hash-join keys MUST follow PG `IS NOT DISTINCT FROM` semantics (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, canonical `INTERVAL`/`JSONB`) via `RowLayout` hashing and equality.
- Unwrap leading `PhysicalCteAnchorNode`s whenever inspecting root plan kind for non-`RETURNING` DML (`session.cpp`, `pipeline.cpp`).

---

## 4. Module Guidelines Index

When editing any of the core modules below, read its local `AGENTS.md` first for module-specific invariants and targeted test commands:

| Module | Guide | Focus |
| :--- | :--- | :--- |
| `src/binder/` | `src/binder/AGENTS.md` | Scoping, `ColumnBinding`, `$1..$n` inference, CTEs, SQLSTATEs |
| `src/optimizer/` | `src/optimizer/AGENTS.md` | 8-pass pipeline order, 3VL/fault safety, join/index/property sync |
| `src/execution/` | `src/execution/AGENTS.md` | Push pipeline lifecycle, destruction order, `work_mem` spill hygiene |
| `src/txn/` | `src/txn/AGENTS.md` | Global lock DAG, 2-tier write buffer, MDL/Row WFG, SSI, Group Commit |
| `src/server/` | `src/server/AGENTS.md` | Session txn state machine, MDL/teardown order, Extended Query, wire coroutines |

---

## 5. Engineering Workflow (Complex Features)

1. **Design & Plan**: Write spec in `docs/specs/` and implementation plan in `docs/plans/`. Run an independent `pro`-model Builder Check on the design before coding.
2. **Incremental Implementation**: Implement in logical feature pillars, verifying targeted tests and committing each pillar cleanly.
3. **Independent Review**: Dispatch a fresh `pro`-model read-only reviewer over `<base>..HEAD` before final sign-off; fix all valid Critical/Important/Minor findings and add dedicated regression tests (`ReviewFindingsRegressionSuite`).
4. **Full Verification Gate**: 0 warnings + 100% `-LE e2e` + 100% `-L e2e`.

---

## 6. Current Project Status & Roadmap

Living roadmap: `docs/specs/2026-11-29-sql-module-roadmap-and-refactoring.md`

- **Completed**:
  - **Phase 1** (Core IR): `ColumnBinding` (R1), expr-based `IndexScanSpec` & `LIMIT/OFFSET` (R2-a/R6-a), `Aggregate`/`TableFunction` registries (R5-a), planner-time subquery precompilation (R6-b).
  - **Phase 2** (OLTP): `INSERT...SELECT`, `RETURNING`, `ON CONFLICT`, `UPDATE...FROM`/`DELETE...USING`, `ALTER TABLE`, `DEFAULT`/`CHECK`/`FK`/`SEQUENCE`/`VIEW`/multi-schema, `INLJ`, multi-range & prefix-`LIKE` index scans, Prepared Plan Cache, streaming Portals, PG types (`TIMESTAMPTZ`/`INTERVAL`/`UUID`/`BYTEA`/`JSONB`).
  - **Phase 3.1**: `TupleDataCollection`, vectorized `LinearProbingHashTable`, `MemoryManager` (`work_mem`), spillable `Sort`/`TopN`/`Distinct`/`HashAgg`/`HashJoin`.
  - **Phase 3.2**: Histograms/MCV + `AUTO-ANALYZE`, `PhysicalProperties` / sort elimination, `Backward Index Scan`, `MergeJoin`, Equivalence Classes, Outer Join simplification.
  - **Phase 3.3a**: Aggregate `FILTER`/spillable `DISTINCT`, `GROUPING SETS`/`ROLLUP`/`CUBE`/`GROUPING()`, spillable `INTERSECT`/`EXCEPT`, Window functions & frames (Segment Tree + sort elimination).
  - **Phase 3.3b**: Spillable shared CTE DAG (`MATERIALIZED`/`NOT MATERIALIZED`/PG 12+ auto-policy) and lazy streaming `WITH RECURSIVE` with spillable `UNION` fixpoint dedup.
  - **Phase 3.3c**: General Subquery Decorrelation (Neumann-Kemper Dependent Join, `IS NOT DISTINCT FROM` hash keys, 2VL/3VL `MARK` & `SINGLE` joins, filter-first Count-Bug-free `HashAgg`, `ANY`/`ALL`, `LATERAL` derived tables & table functions).
  - **Phase 3.4a**: `ParallelExecutor` intra-query pool, Blocked Bloom + Min/Max Runtime Filter pushdown (with `IndexScan` range tightening & spilled build support), and `GlobalState`/`LocalState` Morsel-Driven parallel pipelines + `Combine` across `SeqScan`/`CteScan`/`HashJoin`/`HashAgg`/`Sort`/`TopN`/`Distinct`/`QueryResultSink`.
  - **Phase 3.4b**: `LogicalType::ExtraTypeInfo` & first-class recursive `ARRAY<T>` / `STRUCT` (`RECORD`) composite types (nested columnar `Vector` + deep CoW + `ProjectStructField`, canonical recursive `RowCodec`/`KeyCodec`/`RowLayout` hashing & spill, transactional `CREATE/DROP TYPE` + `pg_type` + MDL closures, syntactic 3VL `RowCompareExpr`, 4-part column/field refs & `(s).*` expansion, full array/struct scalar functions, spillable/parallel `array_agg` & composite `MIN`/`MAX`, `unnest`/`LATERAL unnest`, and native `psycopg` array wire round-trips).
- **Roadmap Status**:
  - **Phases 1–3 Complete** (all core R1–R6 refactors, OLTP production suite, and OLAP execution/parallelism/composite-type milestones shipped).
