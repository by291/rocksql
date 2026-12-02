# Phase 3.3a Analytical SQL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Phase 3.3a core analytical SQL operators — aggregate `FILTER (WHERE ...)` & generalized `agg(DISTINCT ...)`, `GROUPING SETS / ROLLUP / CUBE` + `GROUPING(...)`, `INTERSECT [ALL]` / `EXCEPT [ALL]`, and full Window Functions (`OVER`, named `WINDOW`, `ROWS/RANGE/GROUPS`, `EXCLUDE`, 3.2b sort elimination, Segment Tree sliding frames, and spill-to-disk).

**Architecture:** Extend `Parser -> Binder -> LogicalPlan -> Optimizer -> PhysicalPlan -> Vectorized Pipeline` cleanly across four feature-grouped commits while keeping `libpg_query` private to `src/parser/`, maintaining `ColumnBinding` stability across all 8 optimizer passes, reusing Phase 3.1 `TupleDataCollection`/`MemoryTracker`/`SequentialSpillFile` spilling, and hooking `LogicalWindow` directly into Phase 3.2b `PhysicalProperties` / `OrderSpec` sort elimination.

**Tech Stack:** C++20, `libpg-query` protobuf-c (private to `src/parser/`), RocksDB, GoogleTest, Python `pytest` + `psycopg` (live TCP E2E).

**Spec:** [2026-12-02-p3-3a-window-setops-grouping-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-02-p3-3a-window-setops-grouping-design.md)

## Global Constraints

- Zero new external dependencies (`vcpkg.json` untouched).
- `<protobuf/pg_query.pb-c.h>` remains strictly private to `src/parser/`.
- Compile cleanly under `-Wall -Wextra -Wpedantic` (0 warnings).
- Maintain `ColumnBinding { table_index, column_index }` invariants across all 8 optimizer passes; physical slot resolution occurs once in `PhysicalPlanner`.
- Every stateful/buffering operator declares `MemoryTracker` BEFORE child `TupleDataCollection` / `LinearProbingHashTable` / `SequentialSpillFile` members and deterministically unlinks all `.spill` files on completion, early `LIMIT`, cancel, or error.
- **Code Style**: Maintain logical blank lines separating conceptual steps and detailed explanatory comments on headers, structs, invariants, and non-trivial algorithms.
- **Git**: Local feature-grouped commits only — **NEVER** run `git push`.

## Review Focus

1. **Global & skewed `agg(DISTINCT)` spill + `FILTER` + `NULL`s** (`SELECT COUNT(DISTINCT x), SUM(DISTINCT x) FILTER (WHERE flag) FROM big` under tight `work_mem` with `num_group_cols == 0` and skewed groups) — pinned in Task 1 (`p3_3a_agg_filter_distinct_test.cpp`).
2. **Empty-table `ROLLUP`/`GROUPING SETS ((), ())`, duplicate sets without `DISTINCT`, and outer-query barrier safety** (`SELECT * FROM (SELECT a, COUNT(*), GROUPING(a) g FROM t GROUP BY ROLLUP(a)) s WHERE a IS NOT NULL OR g = 1`) — pinned in Task 2 (`p3_3a_grouping_sets_test.cpp`).
3. **`INTERSECT ALL` / `EXCEPT ALL` high multiplicity (`> 1024` rows/key), `NULL`/`-0.0`/`NaN` equality, and tight `work_mem` Grace-Hash spill + recursive skew split** — pinned in Task 3 (`p3_3a_set_ops_test.cpp`).
4. **Window `RANGE` offset `NULL` isolation, runtime negative/NULL offset (`22013`), and left-to-right Segment Tree combine order** (`STRING_AGG(s, ',') OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW)`) — pinned in Task 4 (`p3_3a_window_test.cpp`).
5. **Aggregate + `GROUPING(...)` + Window composition, 3.2b sort elimination (`0` Sorts on PK, `1` Sort for shared-prefix multi-window), and early `LIMIT` spill cleanup** — pinned in Task 4 (`p3_3a_window_test.cpp` + `test_p3_3a_analytical_sql.py`).

---

### Task 1: Aggregate `FILTER (WHERE ...)` & Generalized `agg(DISTINCT ...)`

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parse_expr.cpp`, `src/parser/ast_format.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/bind_functions.cpp`, `src/binder/bind_select.cpp`
- Modify: `src/function/aggregate_function.hpp`
- Modify: `src/planner/planner_internal.hpp`, `src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/constant_folding.cpp`, `src/optimizer/column_pruning.cpp`
- Modify: `src/execution/analytics_operators.hpp`, `src/execution/operators/hash_agg.cpp`, `src/execution/pipeline.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/p3_3a_agg_filter_distinct_test.cpp`

**Interfaces:**
- Produces:
  - `ast::FuncCallExpr::{agg_distinct, agg_filter}` (and `FormatExpr` output).
  - `BoundAggExpr::{is_distinct, filter_expr}` (preserved by `CloneAgg`, visited by `BoundExprVisitor`, compared by `BoundExprEqual`).
  - `AggregateExecSpec::{is_distinct, has_filter}`.
  - `HashAggState::DistinctAggTracker` (spillable `(group_id, args...)` deduplicator) & filtered spill tuple layout `[gb..., flattened_agg_args..., filter_pass_bools...]`.

- [ ] **Step 1: Extend Parser AST, `ParseFuncCall`, and `FormatExpr`**
  - Add `bool agg_distinct = false;` and `std::unique_ptr<Expr> agg_filter;` to `ast::FuncCallExpr` in `src/parser/ast.hpp`.
  - Enable `fc.agg_distinct` and `fc.agg_filter` in `ParseFuncCall` (`src/parser/parse_expr.cpp`); keep `0A000` rejection on `fc.agg_order` and `fc.agg_within_group`.
  - Update `FormatExpr` in `src/parser/ast_format.cpp` to emit `DISTINCT` and `FILTER (WHERE ...)`.

- [ ] **Step 2: Extend Binder (`BoundAggExpr`, visitors, equality, validation)**
  - Add `bool is_distinct = false;` and `std::unique_ptr<BoundExpr> filter_expr;` to `BoundAggExpr` (`src/binder/bound_expr.hpp`), updating `CloneAgg()`.
  - Traverse `filter_expr` in `BoundExprVisitor` (`bound_expr_visitor.hpp`) and compare `is_distinct` + `filter_expr` in `BoundExprEqual` (`bound_expr_utils.cpp`).
  - In `bind_functions.cpp`: reject `DISTINCT` / `FILTER` on scalar functions (`42809`), `COUNT(DISTINCT *)` (`42601`), non-`BOOL` `FILTER` (`42804`), and nested aggregates inside `FILTER` (`42803`).
  - Update `InferAggLabel`, `EXPLAIN`, `constant_folding.cpp`, `column_pruning.cpp`, and `physical_planner.cpp` (resolving slots & compiling subqueries inside `filter_expr`).

- [ ] **Step 3: Implement `FILTER` & Spillable `DistinctAggTracker` in `HashAgg`**
  - Add `bool is_distinct`, `bool has_filter` to `AggregateExecSpec` (`src/function/aggregate_function.hpp`) and `agg_filter_exprs` to `PhysicalHashAggNode` / `HashAggState`.
  - Evaluate `agg_filter_exprs[j]` once per chunk; skip `update` when `NULL` or `false`; append `filter_pass_bools` to Partition-Freeze spill tuples.
  - Implement `DistinctAggTracker` per distinct aggregate (`TupleDataCollection keys([INT8 gid, args...])` + `LinearProbingHashTable ht`, registered on `HashAggState::tracker`), with 16-way frozen Grace-Hash spill + recursive skew split drained in `FinalizeActiveGroupsToResults` so both `num_group_cols == 0` and skewed grouped `agg(DISTINCT ...)` stay bounded under `work_mem`.

- [ ] **Step 4: Add integration tests & verify**
  - Create `tests/integration/p3_3a_agg_filter_distinct_test.cpp` covering: `COUNT(*) FILTER`, mixed `FILTER`/`DISTINCT` in one query, `SUM/AVG/MIN/MAX/STRING_AGG(DISTINCT ...)`, NULL handling, Review Focus #1 (global `num_group_cols == 0` and grouped `COUNT(DISTINCT)` spill under tight `work_mem` with 0 leftover `.spill` files), view `FormatExpr` round-trip, and SQLSTATEs (`42809`, `42804`, `42803`, `42601`).
  - Register in `CMakeLists.txt`, build (`cmake --build build -j 4`, 0 warnings), run `ctest --test-dir build -R P33aAggFilterDistinctTest --output-on-failure` and existing agg/spill tests (`M3AggSortLimitTest|P31bAggJoinSpillTest`).

- [ ] **Step 5: Commit Pillar 1 locally**
  - `git commit -m "feat(agg,execution): add aggregate FILTER and spillable generalized DISTINCT"`

---

### Task 2: `GROUPING SETS`, `ROLLUP`, `CUBE`, `GROUP BY DISTINCT` & `GROUPING(...)`

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`, `src/parser/parse_expr.cpp`, `src/parser/ast_format.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/bound_stmt.hpp`, `src/binder/bind_expr.cpp`, `src/binder/bind_select.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/constant_folding.cpp`, `src/optimizer/column_pruning.cpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/predicate_pushdown.cpp` (guardrail comment)
- Modify: `src/execution/analytics_operators.hpp`, `src/execution/operators/hash_agg.cpp`, `src/execution/pipeline.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/p3_3a_grouping_sets_test.cpp`

**Interfaces:**
- Consumes: Task 1's `BoundAggExpr::{is_distinct, filter_expr}` and `HashAgg` filter/distinct spill pipeline.
- Produces:
  - `ast::GroupingSetKind`, `ast::GroupingSetItem`, `ast::GroupingFuncExpr`, `ast::SelectStmt::{grouping_sets, group_by_distinct}`.
  - `BoundExprKind::GROUPING_FUNC`, `BoundGroupingExpr { args, group_by_indices }`.
  - `BoundSelect::{grouping_sets, grouping_funcs}`, `LogicalAggregate::{grouping_sets, grouping_func_args}` emitting `[group_by..., aggregates..., grouping_funcs...]` under `agg_table_index`.
  - Single-pass multi-set `HashAgg` keyed by `[INT4 set_id, masked_gb...]`.

- [ ] **Step 1: Extend Parser AST & Parsing for `GroupingSet`, `GROUP BY DISTINCT`, and `GROUPING(...)`**
  - Add `GroupingSetKind`, `GroupingSetItem`, `GroupingFuncExpr` (`ExprKind::GROUPING_FUNC`), and `SelectStmt::{grouping_sets, group_by_distinct}` in `src/parser/ast.hpp`.
  - Update `ParseSelectStmtNode` (`src/parser/parse_stmt.cpp`) to parse `PG_QUERY__NODE__NODE_GROUPING_SET` (all 5 kinds, recursive) and `stmt.group_distinct`.
  - Update `ParseExpr` (`src/parser/parse_expr.cpp`) to parse `PG_QUERY__NODE__NODE_GROUPING_FUNC`, and `FormatExpr` (`src/parser/ast_format.cpp`) to format `GROUPING(...)`.

- [ ] **Step 2: Implement Binder Expansion & `GROUPING(...)` Validation**
  - Add `BoundGroupingExpr` (`INT4`) to `src/binder/bound_expr.hpp` + visitor/equality updates.
  - Implement Cartesian-product expansion of `GroupingSetItem`s (`EMPTY`, `SIMPLE` incl. ordinals/aliases & composite `(a, b)`, `ROLLUP`, `CUBE`, `SETS`), enforcing the `4096`-set cap (`54000`) and optional `GROUP BY DISTINCT` deduplication while preserving duplicates when not `DISTINCT`.
  - Bind and validate `GROUPING(e_0, ..., e_{k-1})` (`1 <= k <= 31`, allowed only in `SELECT`/`HAVING`/`ORDER BY`, every arg matches a `BoundSelect::group_by` expr via `BoundExprEqual`, else `42803`; reject in `WHERE`/`GROUP BY`/`FILTER` with `42803`).

- [ ] **Step 3: Wire `LogicalAggregate`, Optimizer Invariants, and Single-Pass Multi-Set `HashAgg`**
  - Extend `LogicalAggregate` (`grouping_sets`, `grouping_func_args`) and `BuildAggregateAndHaving` (setting `is_agg_query` true when `!sel.grouping_sets.empty()`, rewriting `BoundGroupingExpr` onto `{agg_table_index, g + a + f}`).
  - Verify `LogicalAggregate` remains an unconditional barrier in `PredicatePushdown`, `EquivalenceClasses`, and `PhysicalProperties` (adding clear guardrail comments); update `ColumnPruning` and `CostModel`.
  - In `HashAgg` (`src/execution/operators/hash_agg.cpp`): prepend `INT4 set_id` to `group_keys` when `!grouping_sets.empty()`, evaluate `group_by` + `agg_args` + `agg_filters` once per chunk, emit masked key chunks per `set_id` into the unified hash/Partition-Freeze pipeline, synthesize empty-group rows for empty sets when `total_input_rows == 0`, and emit precomputed `GROUPING(...)` `INT4` bitmasks on finalization. Update `EXPLAIN`.

- [ ] **Step 4: Add integration tests & verify**
  - Create `tests/integration/p3_3a_grouping_sets_test.cpp` covering: `ROLLUP`, `CUBE`, nested `GROUPING SETS`, composite `(a, b)` inside `ROLLUP`, `GROUP BY DISTINCT`, duplicate sets without `DISTINCT`, `GROUPING(a, b)` bitmasks, ordinals/aliases, Review Focus #2 (empty table `ROLLUP`/`GROUPING SETS ((), ())`/`((a))` + outer subquery `WHERE` barrier safety), `FILTER`/`DISTINCT` combined with `CUBE`, tight `work_mem` spill, and error SQLSTATEs (`42803`, `54000`).
  - Register in `CMakeLists.txt`, build (0 warnings), run `ctest --test-dir build -R P33aGroupingSetsTest --output-on-failure`.

- [ ] **Step 5: Commit Pillar 2 locally**
  - `git commit -m "feat(agg,execution): add GROUPING SETS, ROLLUP, CUBE and GROUPING()"`

---

### Task 3: Complete Set Operations (`INTERSECT [ALL]` & `EXCEPT [ALL]`)

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`
- Modify: `src/binder/bind_select.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/constant_folding.cpp`, `src/optimizer/subquery_decorrelate.cpp`, `src/optimizer/outer_join_simplify.cpp`, `src/optimizer/predicate_pushdown.cpp`, `src/optimizer/equivalence_class.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/column_pruning.cpp`, `src/optimizer/cost_model.cpp`
- Create: `src/execution/operators/set_op.cpp`
- Modify: `src/execution/analytics_operators.hpp`, `src/execution/pipeline.cpp`, `CMakeLists.txt`
- Test: `tests/integration/p3_3a_set_ops_test.cpp`

**Interfaces:**
- Produces:
  - `ast::SetOpKind::{INTERSECT, INTERSECT_ALL, EXCEPT, EXCEPT_ALL}`.
  - `LogicalPlanKind::SET_OP` (`LogicalSetOp`), `PhysicalPlanKind::SET_OP` (`PhysicalSetOpNode`).
  - `SetOpState`, `SetOpSink(state, is_right)`, `SetOpSource(state)` in `src/execution/operators/set_op.cpp`.

- [ ] **Step 1: Extend Parser, Binder, Logical/Physical Plan & Optimizer passes**
  - Add `INTERSECT`, `INTERSECT_ALL`, `EXCEPT`, `EXCEPT_ALL` to `ast::SetOpKind` and parse `SETOP_INTERSECT` / `SETOP_EXCEPT` with `stmt.all` in `src/parser/parse_stmt.cpp`.
  - Generalize `BindUnionSelect` -> `BindSetOpSelect` in `src/binder/bind_select.cpp` and `BuildUnionPlan` -> `BuildSetOpPlan` in `src/planner/logical_planner.cpp` (preserving `LogicalUnion` for `UNION / UNION ALL`, emitting `LogicalSetOp` for `INTERSECT* / EXCEPT*`).
  - Handle `LogicalPlanKind::SET_OP` as a binary barrier across all 8 optimizer passes + `CostModel`, and lower to `PhysicalSetOpNode` in `physical_planner.cpp` + `explain.cpp`.

- [ ] **Step 2: Implement 16-Way Spillable Grace-Hash `PhysicalSetOp` (`src/execution/operators/set_op.cpp`)**
  - Declare `MemoryTracker tracker` before `left_tuples`, `ht`, `left_counts`, `right_counts`, and spill files.
  - Left sink builds `TupleDataCollection + LinearProbingHashTable + left_counts` (PG `IS NOT DISTINCT FROM`); on `tracker.ShouldSpill()`, flushes `[INT8 multiplicity, row_cols...]` to 16 `left_partitions` and streams remaining left rows.
  - Right sink probes `ht` (ignoring absent keys) when in-memory, or streams matching-non-empty partitions to 16 `right_partitions` when spilled.
  - `SetOpSource::GetData` streams surviving rows across `kStandardVectorSize` chunks (supporting `emit_count > 1024`), recursively re-partitions skewed spilled partitions (`depth < kMaxPartitionDepth`), unlinks partition files eagerly, and reports delta telemetry. Wire into `pipeline.cpp` and `CMakeLists.txt`.

- [ ] **Step 3: Add integration tests & verify**
  - Create `tests/integration/p3_3a_set_ops_test.cpp` covering: `INTERSECT`, `INTERSECT ALL`, `EXCEPT`, `EXCEPT ALL`, type coercion, operator precedence (`UNION` vs `INTERSECT` vs parentheses), `ORDER BY / LIMIT / OFFSET`, Review Focus #3 (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, high multiplicity `> 1024` copies, tight `work_mem` spill + recursive skew split + 0 leftover `.spill` files).
  - Register in `CMakeLists.txt`, build (0 warnings), run `ctest --test-dir build -R P33aSetOpsTest --output-on-failure`.

- [ ] **Step 4: Commit Pillar 3 locally**
  - `git commit -m "feat(execution,planner): add spillable INTERSECT and EXCEPT set operations"`

---

### Task 4: Window Functions (`OVER`, Named `WINDOW`, Complete Frames, Sort Elimination & Segment Tree)

**Files:**
- Create: `src/function/window_function.hpp`, `src/execution/operators/window.cpp`
- Modify: `src/parser/ast.hpp`, `src/parser/parse_expr.cpp`, `src/parser/parse_stmt.cpp`, `src/parser/ast_format.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/bound_stmt.hpp`, `src/binder/bind_functions.cpp`, `src/binder/bind_select.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/physical_properties.hpp`, `src/optimizer/physical_properties.cpp`, `src/optimizer/constant_folding.cpp`, `src/optimizer/subquery_decorrelate.cpp`, `src/optimizer/outer_join_simplify.cpp`, `src/optimizer/predicate_pushdown.cpp`, `src/optimizer/equivalence_class.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/column_pruning.cpp`, `src/optimizer/cost_model.cpp`
- Modify: `src/execution/analytics_operators.hpp`, `src/execution/pipeline.cpp`, `CMakeLists.txt`
- Test: `tests/unit/p3_3a_window_parser_props_test.cpp`, `tests/integration/p3_3a_window_test.cpp`, `tests/e2e/test_p3_3a_analytical_sql.py`

**Interfaces:**
- Consumes: Task 1 (`BoundAggExpr::filter_expr` / `AggregateFunction::{init, update, combine, finalize, destroy}`), Task 2 (`BoundSelect::grouping_funcs` & `BuildAggregateAndHaving`), Phase 3.2b (`PhysicalProperties`, `OrderSpec`, `OrderSatisfies`).
- Produces:
  - `ast::WindowDef`, `ast::WindowFrame`, `ast::FuncCallExpr::over`, `ast::SelectStmt::window_clause`.
  - `WindowFuncKind`, `BoundWindowFrame`, `BoundWindowExpr` (`BoundExprKind::WINDOW`), `BoundSelect::windows`.
  - `LogicalPlanKind::WINDOW` (`LogicalWindow`), `PhysicalPlanKind::WINDOW` (`PhysicalWindowNode`).
  - `WindowOrderSatisfied(...)` in `src/optimizer/physical_properties.{hpp,cpp}`.
  - Streaming `PhysicalWindowOperator : PhysicalOperator` (`Execute` + `Drain` + `Close`) in `src/execution/operators/window.cpp`.

- [ ] **Step 1: Add Window AST, `FRAMEOPTION_*` Decoding, `WindowFuncKind`, and `FormatExpr`**
  - Define `WindowFuncKind` in `src/function/window_function.hpp` (11 dedicated functions + `AGGREGATE`).
  - Add `WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude`, `WindowFrameBound`, `WindowFrame`, `WindowDef`, `FuncCallExpr::over`, and `SelectStmt::window_clause` in `src/parser/ast.hpp`.
  - Decode `PgQuery__WindowDef` and all `FRAMEOPTION_*` bits in `src/parser/parse_expr.cpp` / `parse_stmt.cpp`; register the 11 dedicated names in `IsSupportedSqlFuncName`; format `OVER (...)` in `ast_format.cpp`.

- [ ] **Step 2: Implement Binder Resolution, Validation & `BoundWindowExpr`**
  - Add `BoundWindowFrame` and `BoundWindowExpr` (`BoundExprKind::WINDOW`) to `src/binder/bound_expr.hpp`, updating `BoundExprVisitor`, `BoundExprEqual`, and `BoundSelect::windows`.
  - Implement named `WINDOW` resolution + inheritance validation (`42704`, `42P20`), placement/nesting guards (`42P20`), `FILTER` on non-aggregate window (`42809`), `DISTINCT` in window aggregate (`0A000`), frame bound & `RANGE` offset type validation (`42P20`, `42883`, `42804`), and aggregate/grouping-inside-window binding (`SELECT a, SUM(b), RANK() OVER (PARTITION BY GROUPING(a) ORDER BY SUM(b) DESC) ... GROUP BY ROLLUP(a)`).

- [ ] **Step 3: Implement `LogicalWindow`, Optimizer Passes & 3.2b Sort Elimination**
  - Add `LogicalWindow` and `BuildWindowStage` in `src/planner/logical_planner.cpp` (grouping by `(partition_by, order_by)`, prefix-aware ordering, rewriting `BoundWindowExpr` onto `{win_table_index, slot}`).
  - Wire `LogicalPlanKind::WINDOW` through all 8 optimizer passes (including partition-key-only `PredicatePushdown` when `!partition_by.empty()` and non-volatile) and `CostModel`.
  - Implement `WindowOrderSatisfied(child_props, partition_by, order_by)` in `src/optimizer/physical_properties.{hpp,cpp}` (any permutation/direction for non-constant `partition_by` keys, exact `OrderSatisfies` for `order_by`) and lower `LogicalWindow` in `physical_planner.cpp` with top-down `OrderSpec` propagation and pass-through `PhysicalProperties` preservation + `EXPLAIN`.

- [ ] **Step 4: Implement Streaming `PhysicalWindowOperator` (`src/execution/operators/window.cpp`)**
  - Implement `PhysicalWindowOperator : PhysicalOperator` (`Execute` + `Drain` + `Close`) wired directly into `pipeline.cpp` (zero unnecessary pipeline break).
  - Implement partition-streaming ingestion (`RowLayout::EqualCompactRowToChunk`), peer-group boundaries, `ROWS`/`GROUPS`/`RANGE` (numeric + `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`INTERVAL` + `NULL` isolation + runtime `22013` check) frame bounds, and all 4 `EXCLUDE` modes (1–3 disjoint sub-intervals).
  - Implement all 11 dedicated window functions + all `AggregateFunction` window evaluators: $O(N)$ whole-partition and monotonic-prefix fast paths, plus **strict left-to-right iterative Segment Tree** over `AggregateFunction::combine` ($O(N \log N)$ with RAII `destroy` & `MemoryTracker`).
  - Implement oversized single-partition `SequentialSpillFile` fallback (1/2-pass $O(1)$-RAM streaming tier + bounded-window/chunked tier + delta telemetry + deterministic `Close()` unlink).

- [ ] **Step 5: Add Unit, Integration & Live TCP E2E Tests and Verify**
  - Create `tests/unit/p3_3a_window_parser_props_test.cpp` (every `FRAMEOPTION_*` bitmask verified against live `libpg_query` + `WindowOrderSatisfied` unit tests).
  - Create `tests/integration/p3_3a_window_test.cpp` covering: all 11 dedicated functions, all window aggregates + `FILTER`, `ROWS`/`RANGE` (numeric & temporal)/`GROUPS`, all 4 `EXCLUDE` modes, named `WINDOW` inheritance & errors, Review Focus #4 (`RANGE` `NULL` isolation, `22013` negative/NULL offset, left-to-right `STRING_AGG` Segment Tree with `EXCLUDE CURRENT ROW`), Review Focus #5 (aggregate+`GROUPING`+window composition, `EXPLAIN` verifying 0 Sorts on PK and 1 Sort on shared-prefix multi-window, oversized single-partition spill + early `LIMIT` cleanup with 0 leftover `.spill` files).
  - Create `tests/e2e/test_p3_3a_analytical_sql.py` verifying all 4 Phase 3.3a pillars over live PostgreSQL wire protocol (`psycopg`).
  - Register in `CMakeLists.txt`, build (0 warnings), run targeted unit/integration/E2E tests.

- [ ] **Step 6: Commit Pillar 4 locally**
  - `git commit -m "feat(execution,planner): add Window functions, frames, Segment Tree and sort elimination"`

---

### Task 5: Independent `pro` Whole-Branch Review & Full Verification Gate

- [ ] **Step 1: Dispatch fresh `pro` Whole-Branch Code Reviewer**
  - Audit full Phase 3.3a commit range across memory/RAII lifetime, spill cleanup, PG semantics (`NULL`, `22013`, `2201G`, `22014`, `42P20`, `42803`, `42809`), optimizer invariants, and 3.2b sort elimination.
- [ ] **Step 2: Fix all valid review findings & add regression tests**
- [ ] **Step 3: Run full verification gate**
  - `cmake --build build -j 4` -> **0 warnings / 0 errors**.
  - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> **100% pass**.
  - `ctest --test-dir build -L e2e --output-on-failure` -> **100% pass**.
- [ ] **Step 4: Commit review fixes locally (NEVER `git push`)**
