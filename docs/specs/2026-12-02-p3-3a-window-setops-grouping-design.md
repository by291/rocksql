# Phase 3.3a Design Specification — Window Functions, Set Operations, Grouping Sets & Aggregate Modifiers

- **Date**: 2026-12-02
- **Status**: Approved (Builder Check Passed & User Approved)
- **Parent Roadmap**: [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md) (Phase 3 Item 3 — `高级分析 SQL`, Part A of 3: 3.3a / 3.3b / 3.3c)
- **Depends On**:
  - Phase 1 (`ColumnBinding {table_index, column_index}`, `AggregateFunctionRegistry`, precompiled subqueries)
  - Phase 3.1 (`TupleDataCollection`, `RowLayout`, `LinearProbingHashTable`, `MemoryManager` / `MemoryTracker`, `SequentialSpillFile`, Partition-Freeze `HashAgg`, Grace-Hash `Distinct`)
  - Phase 3.2b (`PhysicalProperties`, top-down `OrderSpec`, `OrderSatisfies`, Sort elimination)

---

## 1. Intent, Goals, Non-Goals & Constraints

### 1.1 Intent
Deliver the core single-query analytical SQL operators in PostgreSQL-compatible semantics while preserving RockSQL's Phase 3 guarantees: bounded memory under `work_mem` with spill-to-disk, zero unnecessary sorts via 3.2b `PhysicalProperties`, clean separation of `Parser → Binder → LogicalPlan → Optimizer → PhysicalPlan → Vectorized Pipeline`, and zero external dependencies.

### 1.2 Goals (In Scope for Phase 3.3a)
1. **Pillar 1 — Aggregate `FILTER (WHERE ...)` & Generalized `agg(DISTINCT ...)`**:
   - `FILTER (WHERE <bool_expr>)` on all registered aggregates (including `COUNT(*) FILTER (WHERE ...)`) in both grouped/global aggregation and window aggregation.
   - `agg(DISTINCT arg0 [, arg1, ...])` across all registered aggregates (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `STRING_AGG`, `BOOL_AND`/`EVERY`, `BOOL_OR`), with `work_mem`-bounded deduplication and spill-to-disk (including global `num_group_cols == 0` queries).
2. **Pillar 2 — `GROUPING SETS`, `ROLLUP`, `CUBE`, `GROUP BY DISTINCT`, and `GROUPING(...)`**:
   - Full SQL/PostgreSQL expansion of `GROUPING SETS`, `ROLLUP`, `CUBE`, nested sets, empty set `()`, composite elements `(a, b)`, and `GROUP BY DISTINCT`.
   - `GROUPING(e1, ..., ek)` bitmask function (`INT4`, `1 <= k <= 31`).
   - Single-pass execution inside `PhysicalHashAgg` using `(set_id, masked_group_keys...)`, natively reusing 16-way Partition-Freeze spill and `MemoryTracker`.
3. **Pillar 3 — Complete Set Operations (`INTERSECT [ALL]` & `EXCEPT [ALL]`)**:
   - Full Parser, Binder, Logical/Physical Plan, Optimizer, and 16-way Partitioned Grace-Hash spillable execution (`PhysicalSetOp`) with exact PostgreSQL `IS NOT DISTINCT FROM` (`NULL == NULL`) and multiset (`ALL`) / set (`DISTINCT`) semantics.
4. **Pillar 4 — Window Functions (`OVER (...)` & Named `WINDOW` Clause)**:
   - 11 dedicated window functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`, `LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE`) plus all registered `AggregateFunction`s over `OVER (...)` (including `FILTER`).
   - Named `WINDOW w AS (...)` clauses with inheritance (`ref_name`) and full PG validation.
   - Complete frame clauses: `ROWS` / `RANGE` / `GROUPS`, all 5 bound kinds (`UNBOUNDED PRECEDING`, `offset PRECEDING`, `CURRENT ROW`, `offset FOLLOWING`, `UNBOUNDED FOLLOWING`), and all 4 `EXCLUDE` modes (`NO OTHERS`, `CURRENT ROW`, `GROUP`, `TIES`).
   - Multi-window grouping and ordering integrated with Phase 3.2b `OrderSpec` / `PhysicalProperties` to eliminate redundant `PhysicalSort` nodes.
   - In-pipeline partition-streaming `PhysicalWindowOperator` using `PhysicalOperator::Drain()`, $O(N)$ fast paths for ranking/navigation/prefix/whole-partition frames, left-to-right Segment Tree ($O(N \log N)$ over `AggregateFunction::combine`) for arbitrary sliding frames & `EXCLUDE`, and spill-to-disk for oversized single partitions.

### 1.3 Non-Goals (Deferred to Later Phases)
- `WITH RECURSIVE` and CTE DAG materialization (`MATERIALIZED` / `NOT MATERIALIZED`) -> **Phase 3.3b**.
- General subquery decorrelation (`DelimJoin` / `MarkJoin` / `SingleJoin`, `LATERAL`, `op ANY/ALL`) -> **Phase 3.3c**.
- Ordered-set aggregates (`WITHIN GROUP (ORDER BY ...)`, `STRING_AGG(x, ',' ORDER BY y)`), `DISTINCT ON (...)`, `RESPECT/IGNORE NULLS` on value window functions, `agg(DISTINCT x) OVER (...)` (PostgreSQL itself rejects `DISTINCT` in window aggregates with `0A000`).
- `ARRAY_AGG` (requires first-class `ARRAY<T>` in Phase 3.4).

### 1.4 Hard Constraints
- Zero new third-party dependencies (`vcpkg.json` untouched).
- `<protobuf/pg_query.pb-c.h>` remains strictly private to `src/parser/`.
- Compile cleanly with `-Wall -Wextra -Wpedantic` (0 warnings).
- Maintain `ColumnBinding { table_index, column_index }` invariants across all 8 optimizer passes; physical slot binding happens once in `PhysicalPlanner`.
- All buffering/blocking operators declare `MemoryTracker` BEFORE any child `TupleDataCollection` / `LinearProbingHashTable` / `SequentialSpillFile` members (C++ reverse-destruction safety) and clean up all `.spill` files deterministically on completion, early `LIMIT`, cancel, or error.

---

## 2. Approaches Considered

### Approach A (Selected — Single-Pass / Low-Complexity + Full 3.1/3.2b Integration)
- **Window Functions**: Group compatible `(PARTITION BY, ORDER BY)` specs into chained `LogicalWindow` -> `PhysicalWindow` nodes; push `OrderSpec` top-down via 3.2b `PhysicalProperties` to eliminate sorts; stream one partition at a time via `PhysicalOperator::Execute` + `Drain`; use $O(N)$ fast paths for running-prefix / whole-partition / ranking / navigation and a left-to-right iterative Segment Tree built on `AggregateFunction::combine` ($O(N \log N)$) for bounded sliding frames and `EXCLUDE`.
- **Grouping Sets**: Expand in Binder; execute all grouping sets in a single pass inside `PhysicalHashAgg` via `(INT4 set_id, masked_group_keys...)`, reusing Partition-Freeze spilling and `MemoryTracker`.
- **Aggregate `FILTER` / `DISTINCT`**: Generalize `BoundAggExpr` / `AggregateExecSpec` and `HashAggState`; track distinct `(group_id, args...)` per distinct aggregate with spillable Grace-Hash fallback so even global `COUNT(DISTINCT x)` is memory-bounded.
- **Set Ops**: Dedicated `PhysicalSetOp` (16-way Grace-Hash with `[int64_t multiplicity, row_cols...]` spill records).

### Approach B (Rejected — Lightweight / Naive Recompute)
- Recompute bounded sliding frames in $O(N \cdot W)$ nested loops and rewrite `GROUPING SETS` in the logical planner into `UNION ALL` of independent `LogicalAggregate`s.
- **Why rejected**: Before 3.3b CTE materialization exists, `CUBE(a, b, c)` would re-scan and re-join base tables 8 times; and $O(N \cdot W)$ window frames degrade catastrophically on large partitions. Approach A reuses existing `AggregateFunction::combine` and Partition-Freeze spill with modest extra code.

---

## 3. Pillar 1 — Aggregate `FILTER (WHERE ...)` & Generalized `agg(DISTINCT ...)`

### 3.1 Parser & AST (`src/parser/`)
- Extend `ast::FuncCallExpr` (`src/parser/ast.hpp`):
  ```cpp
  struct FuncCallExpr : Expr {
    std::string func_name;
    std::vector<std::unique_ptr<Expr>> args;
    bool agg_star = false;
    bool agg_distinct = false;
    std::unique_ptr<Expr> agg_filter;
    std::unique_ptr<WindowDef> over;
    ...
  };
  ```
- In `ParseFuncCall` (`src/parser/parse_expr.cpp`):
  - Parse `fc.agg_distinct` into `agg_distinct`.
  - Parse `fc.agg_filter` (when non-null) via `ParseExpr` into `agg_filter`.
  - Keep rejecting `fc.agg_order` (`ORDER BY` inside aggregate call) and `fc.agg_within_group` with `0A000`.
- Update `FormatExpr` (`src/parser/format_expr.cpp`) to emit `DISTINCT`, `FILTER (WHERE (...))`, and `OVER (...)` so `CREATE VIEW` / `CHECK` / `DEFAULT` formatting round-trips cleanly.

### 3.2 Binder (`src/binder/`)
- Extend `BoundAggExpr` (`src/binder/bound_expr.hpp`):
  ```cpp
  struct BoundAggExpr : BoundExpr {
    const AggregateFunction* func = nullptr;
    std::vector<std::unique_ptr<BoundExpr>> args;
    bool is_star = false;
    bool is_distinct = false;
    std::unique_ptr<BoundExpr> filter_expr;  // optional BOOL predicate
    ...
  };
  ```
  Update `CloneAgg()`, `BoundExprVisitor` (`bound_expr_visitor.hpp`, traversing `filter_expr`), `BoundExprEqual` (comparing `is_distinct` and `filter_expr`), `CollectColumnBindings`, `CollectOuterBindings`, and `ResolveSubqueryOuterSlots` / `CompileSubqueriesInExpr`.
- Validation rules (PostgreSQL SQLSTATEs):
  - `agg_filter != nullptr` on a scalar (non-aggregate) function -> `SqlState::WRONG_OBJECT_TYPE` (`42809`).
  - `agg_distinct == true` on a scalar function -> `SqlState::WRONG_OBJECT_TYPE` (`42809`).
  - `agg_star && agg_distinct` (`COUNT(DISTINCT *)`) -> `SqlState::SYNTAX_ERROR` (`42601`).
  - `filter_expr` must bind with `allow_aggregates = false`, `allow_windows = false`, and coerce/validate to `TypeId::BOOL` (`42804` if incompatible, `42803` if aggregate inside `FILTER`, `42P20` if window inside `FILTER`).
  - Note on `agg(DISTINCT ...)` with `NULL`s: deduplicating the full argument tuple `(arg_0, ..., arg_{m-1})` with `IS NOT DISTINCT FROM` and invoking `func->update` **once per distinct tuple** matches PostgreSQL exactly for every registered aggregate (`COUNT(DISTINCT x)`, `SUM(DISTINCT x)`, `AVG(DISTINCT x)`, `MIN/MAX(DISTINCT x)`, `BOOL_AND/BOOL_OR(DISTINCT x)`, `STRING_AGG(DISTINCT x, sep)`), because each aggregate's `update()` already ignores `NULL` arguments.
  - Note on `InferAggLabel` (`planner_internal.hpp`) and `EXPLAIN`: include `DISTINCT ` and ` FILTER (...)` suffixes when set.

### 3.3 Physical Execution & Spilling (`src/execution/operators/hash_agg.cpp`)
- Extend `AggregateExecSpec` (`src/function/aggregate_function.hpp`):
  ```cpp
  struct AggregateExecSpec {
    const AggregateFunction* func = nullptr;
    bool is_star = false;
    bool is_distinct = false;
    bool has_filter = false;
    std::vector<LogicalType> arg_types;
    LogicalType return_type{TypeId::INVALID};
    size_t state_offset = 0;
  };
  ```
- Extend `PhysicalAggExpr` / `HashAggState`:
  - `std::vector<std::unique_ptr<BoundExpr>> agg_filter_exprs` (aligned with `agg_specs`; `nullptr` when `!has_filter`).
  - **FILTER evaluation**: For each input chunk, evaluate each non-null `agg_filter_exprs[j]` once into a `Vector(BOOL)`. Aggregate `j` skips row `r` whenever `filter_vec.IsNull(r) || !filter_vec.GetBool(r)`.
  - **FILTER + Partition-Freeze Spill**: When spilling raw rows for unseen groups, append one `BOOL` column per filtered aggregate (`true` iff row passed `filter_expr`, `false` otherwise) to the spill tuple layout `[gb..., flattened_agg_args..., filter_pass_bools...]`. On partition replay, read the pre-evaluated pass boolean directly without needing the original table columns.
  - **Per-Aggregate Shared `DistinctAggTracker`**:
    - For each aggregate `j` with `is_distinct == true`, `HashAggState` owns a `DistinctAggTracker`:
      - Layout: `[INT8 group_id, arg_types[0..m-1]]` stored in `TupleDataCollection keys` + `LinearProbingHashTable ht` (both registered on `HashAggState::tracker`, using PG-canonical `RowLayout::HashChunkRow` / `EqualCompactRowToChunk`).
      - Fast path (in-memory): look up `(gid, args...)` in `ht`. If already present, skip. Otherwise insert into `keys` + `ht` and invoke `spec.func->update(...)`.
      - **Memory-bounded spill for `DistinctAggTracker`** (covers both global `num_group_cols == 0` like `SELECT COUNT(DISTINCT x) FROM big` and skewed single groups):
        - If `num_group_cols > 0` and Partition-Freeze is not yet active, `tracker.ShouldSpill()` first triggers standard group-level Partition-Freeze (spilling unseen groups to 16 group partitions).
        - If `tracker.ShouldSpill()` still triggers inside active groups (e.g., `num_group_cols == 0` or a hot group with millions of distinct values), **freeze `distinct_trackers[j]`**:
          - Any subsequent `(gid, args...)` found in the frozen in-memory `ht` is skipped in $O(1)$.
          - Any unseen `(gid, args...)` is written to one of 16 lazy `SequentialSpillFile`s partitioned by `PartitionOfHash(hash(gid, args...))`.
        - At the start of `FinalizeActiveGroupsToResults` (before calling `spec.func->finalize`):
          - If `distinct_trackers[j].spilled`: drop the frozen in-memory `ht` and `keys` immediately to free RAM; then process each non-empty spill partition `p` one at a time using a fresh `TupleDataCollection + LinearProbingHashTable` (with recursive 16-way re-partitioning up to `kMaxPartitionDepth` if a single distinct partition still exceeds `work_mem` with >1 unique tuple), calling `spec.func->update` once per unique `(gid, args...)` on `groups[gid].state_buf + spec.state_offset`, and unlinking each spill file immediately.
        - Because every key in the frozen in-memory HT was never spilled and equal keys map to the same spill partition, every distinct `(gid, args...)` is passed to `update` **exactly once**, regardless of `num_group_cols` or skew.

---

## 4. Pillar 2 — `GROUPING SETS`, `ROLLUP`, `CUBE` & `GROUPING(...)`

### 4.1 Parser & AST (`src/parser/`)
- Add to `src/parser/ast.hpp`:
  ```cpp
  enum class GroupingSetKind { EMPTY, SIMPLE, ROLLUP, CUBE, SETS };

  struct GroupingSetItem {
    GroupingSetKind kind = GroupingSetKind::SIMPLE;
    // Non-empty for SIMPLE (1 expr for plain item, >1 for composite `(a, b)`
    // inside ROLLUP/CUBE/GROUPING SETS).
    std::vector<std::unique_ptr<Expr>> exprs;
    // Child items for ROLLUP, CUBE, SETS.
    std::vector<GroupingSetItem> children;
  };

  struct GroupingFuncExpr : Expr {
    std::vector<std::unique_ptr<Expr>> args;
    explicit GroupingFuncExpr(std::vector<std::unique_ptr<Expr>> a)
        : Expr(ExprKind::GROUPING_FUNC), args(std::move(a)) {}
  };
  ```
- Extend `ast::SelectStmt`:
  - `std::vector<GroupingSetItem> grouping_sets;` (populated whenever any `PG_QUERY__NODE__NODE_GROUPING_SET` or `stmt.group_distinct` is present; plain `GROUP BY a, b` continues populating `group_by` as before for backwards compatibility).
  - `bool group_by_distinct = false;`
- Update `ParseSelectStmtNode` (`src/parser/parse_stmt.cpp`):
  - Parse `stmt.group_distinct`.
  - When any element in `stmt.group_clause` is `PG_QUERY__NODE__NODE_GROUPING_SET` (or `group_distinct` is true), parse all elements of `stmt.group_clause` into `SelectStmt::grouping_sets` (plain expressions become `GroupingSetItem{SIMPLE, {expr}}`; `PgQuery__GroupingSet` maps `EMPTY/SIMPLE/ROLLUP/CUBE/SETS` recursively).
- Update `ParseExpr` (`src/parser/parse_expr.cpp`) to handle `PG_QUERY__NODE__NODE_GROUPING_FUNC` -> `GroupingFuncExpr`.
- Update `FormatExpr` to render `GROUPING(arg0, ...)`.

### 4.2 Binder Expansion & `GROUPING(...)` Validation (`src/binder/`)
- Add `BoundExprKind::GROUPING_FUNC` and `struct BoundGroupingExpr : BoundExpr` (`src/binder/bound_expr.hpp`):
  - `return_type = LogicalType::Int4()`.
  - `std::vector<std::unique_ptr<BoundExpr>> args;` (the bound argument expressions, used for validation & `BoundExprEqual`).
  - `std::vector<size_t> group_by_indices;` (populated during post-GROUP-BY validation; `group_by_indices[i]` is the index in `BoundSelect::group_by` matched by `args[i]`).
- Extend `BoundSelect` (`src/binder/bound_stmt.hpp`):
  - `std::vector<std::vector<size_t>> grouping_sets;`
    - Empty when query uses standard `GROUP BY` (zero overhead fast path).
    - Non-empty whenever `GROUPING SETS`, `ROLLUP`, `CUBE`, `GROUP BY ()`, or `GROUP BY DISTINCT` is used. Each inner `std::vector<size_t>` is a sorted, deduplicated list of active indices into `BoundSelect::group_by`.
  - `std::vector<std::unique_ptr<BoundGroupingExpr>> grouping_funcs;` (deduplicated list of `GROUPING(...)` calls across `select_list`, `having_expr`, and `order_by`).
- **Expansion semantics (PostgreSQL-exact)**:
  - Each `GroupingSetItem` expands to a list of sets of bound-expression indices into deduplicated `BoundSelect::group_by`:
    - `EMPTY` -> `[ {} ]`
    - `SIMPLE(e_1, ..., e_m)` -> `[ {idx(e_1), ..., idx(e_m)} ]` (NOTE: inside `GROUP BY`, PostgreSQL allows integer ordinal references like `GROUP BY ROLLUP(1, 2)` and select-list alias resolution identically to plain `GROUP BY`!)
    - `ROLLUP(c_1, ..., c_k)` -> `[ union(c_1..c_k), union(c_1..c_{k-1}), ..., c_1, {} ]` (`k + 1` sets; each `c_i` is itself flattened if it is a composite `SIMPLE(a, b)`).
    - `CUBE(c_1, ..., c_k)` -> all `2^k` subsets (ordered deterministically from full set down to `{}`).
    - `SETS(s_1, ..., s_m)` -> concatenation of recursive expansions of `s_1 .. s_m`.
  - Multiple top-level items in `GROUP BY x, ROLLUP(y, z)` combine via **Cartesian product**: for each set `A` from item 1 and set `B` from item 2, emit `A ∪ B`.
  - Enforce hard cap: if total expanded grouping sets exceed `4096`, return `SqlState::PROGRAM_LIMIT_EXCEEDED` (`54000`).
  - If `group_by_distinct == true`: deduplicate identical sets (preserving first-seen order). Otherwise preserve duplicates (e.g. `GROUPING SETS ((a), (a))` emits two copies, matching PostgreSQL).
- **`GROUPING(e_0, ..., e_{k-1})` validation**:
  - Allowed only in `SELECT`, `HAVING`, `ORDER BY` (and inside window expressions over an aggregate query); rejected in `WHERE` / `GROUP BY` / `FILTER` with `SqlState::GROUPING_ERROR` (`42803`).
  - Requires `1 <= k <= 31` (`42601` if 0 args; `54000` if `> 31` args).
  - Every `e_i` must match an expression in `BoundSelect::group_by` via `BoundExprEqual`; otherwise return `42803` (`arguments to GROUPING must be grouping expressions of the associated query level`).
  - Bitmask definition: for active grouping set `S`,
    `result = sum over i in [0..k-1] of ((group_by_indices[i] not in S) ? (1 << (k - 1 - i)) : 0)`.
    (Matches PostgreSQL: `0` = column is grouped/active, `1` = column is aggregated/rolled up.)
  - When a query has ordinary `GROUP BY a, b` (single set `{0, 1}`), `GROUPING(a)` is valid and evaluates to `0`.

### 4.3 Logical Plan, Optimizer & Single-Pass `HashAgg` Execution
- Extend `LogicalAggregate` (`src/planner/logical_plan.hpp`):
  - `std::vector<std::vector<size_t>> grouping_sets;`
  - `std::vector<std::vector<size_t>> grouping_func_args;` (each entry holds `group_by_indices` for one deduplicated `BoundGroupingExpr`).
  - Output schema & bindings under `agg_table_index`:
    `[ group_by[0..g-1], aggregates[0..a-1], grouping_funcs[0..f-1] ]`.
  - In `BuildAggregateAndHaving` (`src/planner/logical_planner.cpp`):
    - Set `is_agg_query = !sel.group_by.empty() || !sel.grouping_sets.empty() || !sel.aggregates.empty() || sel.having_expr != nullptr;` (ensuring `GROUP BY ()` enters the aggregate stage even with 0 aggregates!).
    - `RewriteAggOutputRefs` rewrites `BoundGroupingExpr` onto `{agg_table_index, g + a + f_idx}` so zero `BoundGroupingExpr` nodes escape above `LogicalAggregate`.
- **Optimizer invariants for `LogicalAggregate` with `grouping_sets`**:
  - **Builder call**: Keep `LogicalAggregate` as an **unconditional barrier** in `PredicatePushdown` (`PushDownRecursive` / `HasSubqueryPushdownBarrier`), `EquivalenceClasses` (`ApplyEcRecursive` resets `outer_constants = {}`), and `PhysicalProperties` (`LowerLogicalNode` returns empty `PhysicalProperties{}`), matching the current codebase. Do **not** introduce new cross-`Aggregate` predicate pushdown or EC propagation in Phase 3.3a (avoiding churn on existing `GROUP BY ... HAVING` plans while guaranteeing 100% safety for rolled-up `NULL` columns and `GROUPING(...)` bitmasks). Leave a clear guardrail comment noting that any future cross-`Aggregate` pushdown must restrict itself to `group_by` slots present in *every* grouping set.
  - `ColumnPruning` (`src/optimizer/column_pruning.cpp`): keep all child columns referenced by `group_by` expressions used in any grouping set and all `aggregates` (including `filter_expr`), and preserve `group_by` slots referenced by `grouping_sets` / `grouping_func_args`.
  - `CostModel`: scale estimated aggregate output groups by summing per-set NDV estimates capped by `grouping_sets.size() * input_rows`.
- **Single-Pass Execution in `PhysicalHashAgg` (`src/execution/operators/hash_agg.cpp`)**:
  - **Fast path**: `grouping_sets.empty()` -> unchanged existing behavior (if `grouping_func_args` is non-empty, each `GROUPING(...)` emits constant `0`).
  - **Multi-set / explicit-set path (`!grouping_sets.empty()`)**:
    - Internal hash key layout prepends `INT4 set_id`: `[INT4 set_id, group_by_0, ..., group_by_{g-1}]` (treated uniformly as a `g + 1`-column group key tuple by both `LinearProbingHashTable` and 16-way Partition-Freeze spilling, which writes `[set_id, masked_gb..., flattened_agg_args..., filter_pass_bools...]`).
    - For each incoming `DataChunk`:
      1. Evaluate all `group_by[0..g-1]`, all aggregate arguments, and all `agg_filter_exprs` **once**.
      2. For each `set_id` in `0 .. grouping_sets.size() - 1`:
         - Construct a zero-copy-where-possible key chunk with `col 0 = Constant(INT4(set_id))`, active columns referencing evaluated `group_by[i]`, and inactive columns set to `Constant(NULL(type_i))`.
         - Feed `(key_chunk, eval_agg_args, eval_filter_vecs)` into the exact same hash-table insert + Partition-Freeze spill pipeline!
    - **Empty-input handling (`total_input_rows == 0`)**:
      - For every `set_id` where `grouping_sets[set_id].empty()`, synthesize 1 group `(set_id, NULL, ..., NULL)` with freshly initialized aggregate states (so `SELECT COUNT(*), GROUPING(a) FROM empty_t GROUP BY ROLLUP(a)` emits `(0, 1)`, `GROUP BY GROUPING SETS ((), ())` emits 2 rows, and `GROUP BY GROUPING SETS ((a))` emits 0 rows — 100% PG-exact!).
    - **Finalization**:
      - Extract `set_id` from column 0 of `group_keys`, copy columns `1..g` to output `0..g-1`, finalize `aggregates` into `g..g+a-1`, and write precomputed `INT4` bitmask `grouping_bitmasks[set_id][f]` into `g+a..g+a+f-1`.
    - **EXPLAIN**: Display `Grouping Sets: K` (and `Group By: ()` when all sets are empty) on `HashAggregate`.

---

## 5. Pillar 3 — Complete Set Operations (`INTERSECT [ALL]` & `EXCEPT [ALL]`)

### 5.1 Parser, Binder & Logical Plan
- Expand `ast::SetOpKind` (`src/parser/ast.hpp`):
  `NONE, UNION, UNION_ALL, INTERSECT, INTERSECT_ALL, EXCEPT, EXCEPT_ALL`.
- Enable `PG_QUERY__SET_OPERATION__SETOP_INTERSECT` and `PG_QUERY__SET_OPERATION__SETOP_EXCEPT` (with `stmt.all`) in `ParseSelectStmtNode` (`src/parser/parse_stmt.cpp`).
- Generalize `BindUnionSelect` -> `BindSetOpSelect` (`src/binder/bind_select.cpp`): identical schema validation, `CommonSuperType` coercion (resolving `SQL_NULL -> TEXT` / fallback types and propagating parameter types), `output_table_index`, output-only `ORDER BY / LIMIT / OFFSET`, and `FOR UPDATE/SHARE` rejection.
- Add `LogicalPlanKind::SET_OP` (`LogicalSetOp { ast::SetOpKind op; uint64_t table_index; }`) while leaving `LogicalUnion` untouched for `UNION / UNION ALL` (zero regression on existing `UNION` plans/tests).
  - `BuildSetOpPlan` aligns branch types via `LogicalProjection` casts exactly like `BuildUnionPlan`.
  - All 8 optimizer passes & `CostModel` handle `LogicalPlanKind::SET_OP` as a binary barrier (identical to `LogicalUnion`; `ColumnPruning` marks all columns of both branches used since set-op equality depends on the entire row).
- Add `PhysicalPlanKind::SET_OP` (`PhysicalSetOpNode { ast::SetOpKind op; }`), rendered in `EXPLAIN` as `HashSetOp [INTERSECT]`, `HashSetOp [INTERSECT ALL]`, `HashSetOp [EXCEPT]`, `HashSetOp [EXCEPT ALL]` with peak memory & spill telemetry.

### 5.2 Execution (`src/execution/operators/set_op.cpp`)
- `PipelineBuilder` builds left child pipeline -> `SetOpSink(state, /*is_right=*/false)` and right child pipeline -> `SetOpSink(state, /*is_right=*/true)`, followed by downstream pipeline starting at `SetOpSource(state)`.
- **Data structures on `SetOpState`** (with `MemoryTracker tracker` declared FIRST):
  - `std::unique_ptr<TupleDataCollection> left_tuples` (row schema `output_types`).
  - `LinearProbingHashTable ht` (keyed by full row via `RowLayout::HashChunkRow` / `EqualCompactRowToChunk` — PG `IS NOT DISTINCT FROM`: `NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, canonical `INTERVAL`/`JSONB`).
  - `std::vector<int64_t> left_counts`, `std::vector<int64_t> right_counts` (tracked in `tracker`).
  - Spill state: `bool spilled = false`, 16 `left_partitions` and 16 `right_partitions` (`SequentialSpillFile`s) with packed spill schema `[INT8 multiplicity, output_types...]`, plus a work queue of `PendingSetOpPartition { left_file, right_file, depth }` for recursive skew splitting (`depth < kMaxPartitionDepth`).
- **Execution protocol**:
  - **Left Sink (`is_right == false`)**:
    - In-memory: probe `ht`; if found, increment `left_counts[id]` (if `ALL`, else keep `1`); if absent, append row to `left_tuples`, insert into `ht`, push `left_counts = 1, right_counts = 0`.
    - When `tracker.ShouldSpill()` triggers: open 16 `left_partitions`, flush every existing `(left_counts[id], left_tuples[id])` to `left_partitions[PartitionOfHash(hash)]`, drop `ht`/`left_tuples`/`counts` to reclaim RAM, set `spilled = true`, and stream all remaining left rows with `multiplicity = 1` directly to `left_partitions[p]`.
  - **Right Sink (`is_right == true`)**:
    - If `!spilled`: probe `ht`; if absent, ignore immediately! If found, increment `right_counts[id]` (if `ALL`, else set `1`).
    - If `spilled`: stream right rows with `multiplicity = 1` to `right_partitions[PartitionOfHash(hash)]` ONLY if `left_partitions[p]` is non-empty (skipping partitions with zero left rows!).
  - **`SetOpSource::GetData`**:
    - Emission rule for entry `id`:
      - `INTERSECT`: `emit_count = (left_counts[id] > 0 && right_counts[id] > 0) ? 1 : 0`
      - `INTERSECT_ALL`: `emit_count = std::min(left_counts[id], right_counts[id])`
      - `EXCEPT`: `emit_count = (left_counts[id] > 0 && right_counts[id] == 0) ? 1 : 0`
      - `EXCEPT_ALL`: `emit_count = std::max<int64_t>(0, left_counts[id] - right_counts[id])`
    - When `!spilled`: stream surviving rows (handling `emit_count > kStandardVectorSize` across multiple chunks!) directly from `left_tuples`, checking `exec_ctx->CheckCancelled()`.
    - When `spilled`: pop one `PendingSetOpPartition` at a time:
      1. Load `left_file` into a fresh `left_tuples + ht + left_counts` (summing stored `multiplicity` for `ALL`, clamping to `1` for `DISTINCT`).
      2. If loading `left_file` exceeds `work_mem` AND `left_tuples->Count() > 1` AND `depth < kMaxPartitionDepth`: recursively re-partition BOTH `left_file` (plus already-loaded entries) AND `right_file` into 16 deeper partitions using `HashSeedForDepth(depth + 1)`, unlink parent files, and continue.
      3. Stream `right_file` probing `ht` to update `right_counts`.
      4. Immediately unlink both `left_file` and `right_file`, then emit surviving rows in `kStandardVectorSize` chunks.
    - `SetOpSource::Close()` and `~SetOpState()` deterministically unlink all remaining spill files and flush delta telemetry.

---

## 6. Pillar 4 — Window Functions (`OVER (...)`, Named `WINDOW`, Complete Frames, Sort Elimination)

### 6.1 Parser & AST (`src/parser/`)
- Add to `src/parser/ast.hpp`:
  ```cpp
  enum class WindowFrameMode { RANGE, ROWS, GROUPS };

  enum class WindowFrameBoundKind {
    UNBOUNDED_PRECEDING,
    OFFSET_PRECEDING,
    CURRENT_ROW,
    OFFSET_FOLLOWING,
    UNBOUNDED_FOLLOWING
  };

  enum class WindowFrameExclude { NO_OTHERS, CURRENT_ROW, GROUP, TIES };

  struct WindowFrameBound {
    WindowFrameBoundKind kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
    std::unique_ptr<Expr> offset;  // non-null iff OFFSET_PRECEDING / OFFSET_FOLLOWING
  };

  struct WindowFrame {
    WindowFrameMode mode = WindowFrameMode::RANGE;
    WindowFrameBound start;
    WindowFrameBound end;
    WindowFrameExclude exclude = WindowFrameExclude::NO_OTHERS;
    bool is_default = true;  // false when FRAMEOPTION_NONDEFAULT is set
  };

  struct WindowDef {
    std::string name;      // non-empty in SELECT ... WINDOW <name> AS (...)
    std::string ref_name;  // optional inherited window name
    std::vector<std::unique_ptr<Expr>> partition_by;
    std::vector<OrderByItem> order_by;
    std::optional<WindowFrame> frame;
  };
  ```
- Add `std::vector<WindowDef> window_clause;` to `ast::SelectStmt`.
- Decode `PgQuery__WindowDef::frame_options` using PostgreSQL's exact `FRAMEOPTION_*` bitmask constants (`NONDEFAULT=0x00001`, `RANGE=0x00002`, `ROWS=0x00004`, `GROUPS=0x00008`, `BETWEEN=0x00010`, `START_UNBOUNDED_PRECEDING=0x00020`, `END_UNBOUNDED_PRECEDING=0x00040`, `START_UNBOUNDED_FOLLOWING=0x00080`, `END_UNBOUNDED_FOLLOWING=0x00100`, `START_CURRENT_ROW=0x00200`, `END_CURRENT_ROW=0x00400`, `START_OFFSET_PRECEDING=0x00800`, `END_OFFSET_PRECEDING=0x01000`, `START_OFFSET_FOLLOWING=0x02000`, `END_OFFSET_FOLLOWING=0x04000`, `EXCLUDE_CURRENT_ROW=0x08000`, `EXCLUDE_GROUP=0x10000`, `EXCLUDE_TIES=0x20000`) inside `src/parser/parse_expr.cpp` (verified by unit tests against live `libpg_query` parsing of every frame variant!).
- Update `IsSupportedSqlFuncName` to accept the 11 built-in window function names in addition to scalar/aggregate functions.

### 6.2 Supported Window Functions & Exact Signatures
Add `enum class WindowFuncKind` (`src/function/window_function.hpp` or `src/binder/bound_expr.hpp`):
- **Dedicated Ranking Functions** (do not depend on frame; ignore frame clause just like PG, though frame syntax is still validated):
  - `ROW_NUMBER()` -> `INT8` (0 args)
  - `RANK()` -> `INT8` (0 args)
  - `DENSE_RANK()` -> `INT8` (0 args)
  - `NTILE(n)` -> `INT4` (1 arg coerced to `INT4`; runtime `2201G` if `n <= 0`; `NULL` if `n IS NULL`; first `N % n` buckets get `N/n + 1` rows, remainder get `N/n`)
  - `PERCENT_RANK()` -> `FLOAT8` (0 args; `0.0` if partition size `N <= 1`, else `double(rank - 1) / double(N - 1)`)
  - `CUME_DIST()` -> `FLOAT8` (0 args; `double(peer_end_exclusive) / double(N)`)
- **Dedicated Value / Navigation Functions**:
  - `LAG(expr [, offset [, default]])` -> `CommonSuperType(expr, default)` (1–3 args; `offset` coerced to `INT4`, defaults to `1`; `default` defaults to `NULL`; negative `offset` shifts forward per PG; ignores frame)
  - `LEAD(expr [, offset [, default]])` -> `CommonSuperType(expr, default)` (1–3 args; `offset` coerced to `INT4`, defaults to `1`; `default` defaults to `NULL`; negative `offset` shifts backward per PG; ignores frame)
  - `FIRST_VALUE(expr)` -> `expr.type` (1 arg; first non-excluded row in current frame, or `NULL` if frame is empty)
  - `LAST_VALUE(expr)` -> `expr.type` (1 arg; last non-excluded row in current frame, or `NULL` if frame is empty)
  - `NTH_VALUE(expr, n)` -> `expr.type` (2 args; `n` coerced to `INT4`; runtime `22014` `INVALID_ARGUMENT_FOR_NTH_VALUE` if `n <= 0`; `NULL` if `n IS NULL` or `n > non_excluded_frame_len`; 1-based index among non-excluded rows in current frame!)
- **Window Aggregates (`WindowFuncKind::AGGREGATE`)**:
  - Any `const AggregateFunction*` registered in `FunctionRegistry` (`COUNT(*)`, `COUNT(x)`, `SUM(x)`, `AVG(x)`, `MIN(x)`, `MAX(x)`, `STRING_AGG(x, sep)`, `BOOL_AND`/`EVERY`, `BOOL_OR`), with optional `FILTER (WHERE ...)`.
  - `FILTER (WHERE ...)` on a non-aggregate window function (e.g., `ROW_NUMBER() FILTER (WHERE ...) OVER ()`) -> `SqlState::WRONG_OBJECT_TYPE` (`42809`).
  - `DISTINCT` on a window aggregate (e.g., `COUNT(DISTINCT x) OVER ()`) -> `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`, matching PostgreSQL).

### 6.3 Binder Rules & `BoundWindowExpr` (`src/binder/`)
- Add `BoundExprKind::WINDOW` and `struct BoundWindowExpr : BoundExpr`:
  - `WindowFuncKind win_kind;`
  - `const AggregateFunction* agg_func = nullptr;` (non-null iff `win_kind == AGGREGATE`)
  - `bool is_star = false;`
  - `std::vector<std::unique_ptr<BoundExpr>> args;`
  - `std::unique_ptr<BoundExpr> filter_expr;` (optional `BOOL`, only for `AGGREGATE`)
  - `std::vector<std::unique_ptr<BoundExpr>> partition_by;`
  - `std::vector<BoundOrderByItem> order_by;`
  - `BoundWindowFrame frame;` (with resolved default bounds: if omitted and `!order_by.empty()`, `RANGE UNBOUNDED PRECEDING TO CURRENT ROW`; if omitted and `order_by.empty()`, `RANGE UNBOUNDED PRECEDING TO UNBOUNDED FOLLOWING`).
- **Named `WINDOW` resolution**:
  - Resolve `SelectStmt::window_clause` first into a lookup map before binding `select_list` / `order_by` window calls.
  - Validate: duplicate name (`42P20`), unknown `ref_name` (`42704`), inheritance cycles (`42P20`), overriding `PARTITION BY` (`42P20`), overriding an inherited `ORDER BY` (`42P20`), inheriting from a window with a non-default frame (`42P20`).
- **Placement & Nesting validation (PostgreSQL-exact)**:
  - Window calls allowed ONLY in `SELECT` target list and `ORDER BY`; rejected in `WHERE`, `GROUP BY`, `HAVING`, `FILTER`, `JOIN ON`, `LIMIT/OFFSET`, `DEFAULT`, `CHECK`, `VALUES`, `RETURNING` (`42P20`).
  - Window calls CANNOT appear inside another window call's arguments, `FILTER`, `PARTITION BY`, `ORDER BY`, or frame offsets, nor inside an aggregate's arguments (`42P20`).
  - Aggregates and `GROUPING(...)` **ARE** allowed inside window functions when the query is an aggregate query (e.g. `SELECT dept, SUM(sal), RANK() OVER (ORDER BY SUM(sal) DESC) FROM emp GROUP BY dept`). Inside `BindSelect`, aggregate collection (`BoundSelect::aggregates` / `grouping_funcs`) descends into `BoundWindowExpr` children, while `GROUP BY` ungrouped-column validation ensures every column referenced by a window expression is valid post-aggregation (i.e. grouped or inside an aggregate).
- **Frame bound validation**:
  - Illegal bound pairs (`START = UNBOUNDED_FOLLOWING`, `END = UNBOUNDED_PRECEDING`, `START = CURRENT_ROW` with `END = OFFSET_PRECEDING`, `START = OFFSET_FOLLOWING` with `END = CURRENT_ROW` or `OFFSET_PRECEDING`) -> `42P20`.
  - `GROUPS` mode with empty `ORDER BY` -> `42P20`.
  - `RANGE` with offset bound:
    - Requires `order_by.size() == 1` (`42P20`).
    - Supported `(order_col_type, offset_type)` pairs:
      - Numeric (`INT2`, `INT4`, `INT8`, `FLOAT4`, `FLOAT8`, `NUMERIC`) with numeric offset (coerced cleanly via common arithmetic type).
      - `DATE` with `INT4`/`INT8` (days) or `INTERVAL`.
      - `TIMESTAMP` / `TIMESTAMPTZ` with `INTERVAL`.
      - `INTERVAL` with `INTERVAL`.
    - Any other `RANGE` offset type (e.g. `TEXT`, `BOOL`, `UUID`) -> `42883` (`UNDEFINED_FUNCTION`: `RANGE with offset PRECEDING/FOLLOWING is not supported for column type ...`).
  - `ROWS` and `GROUPS` offset bounds coerce to `INT8` (`42804` if non-integer/incompatible).
  - Frame offset expressions may be constants, parameters, or scalar expressions (evaluated via `ExpressionExecutor`), but may not contain aggregates or window functions (`42P20`); runtime negative or `NULL` offsets raise `22013` (`INVALID_PRECEDING_OR_FOLLOWING_SIZE`).
- **Deduplication**: `BoundSelect::windows` collects deduplicated `BoundWindowExpr`s across `select_list` and `order_by` (matching `BoundExprEqual` across all window fields).

### 6.4 Logical Planning, Optimizer Passes & 3.2b `PhysicalProperties` Sort Elimination
- Add `LogicalPlanKind::WINDOW` (`LogicalWindow` in `src/planner/logical_plan.hpp`):
  - `uint64_t table_index` (unique binding scope for this window stage's computed window outputs).
  - `std::vector<std::unique_ptr<BoundExpr>> partition_by;`
  - `std::vector<BoundOrderByItem> order_by;`
  - `std::vector<std::unique_ptr<BoundWindowExpr>> windows;` (all window functions sharing this exact `(partition_by, order_by)` spec!).
  - Output schema: `[child->schema..., win_0, ..., win_{m-1}]`.
  - Output bindings: `[child->bindings..., {table_index, 0}, ..., {table_index, m-1}]`.
- **Window Grouping & Stage Ordering (`BuildWindowStage` in `src/planner/logical_planner.cpp`)**:
  - Runs immediately after `BuildAggregateAndHaving` (so any aggregate/grouping refs inside `windows` are already rewritten onto `agg_table_index`!) and before final `LogicalProjection` / `LogicalDistinct` / `LogicalSort` / `LogicalLimit`.
  - Group `sel.windows` by exact `(partition_by, order_by)` equality (comparing expressions via `BoundExprEqual`, `is_desc`, and `nulls_first`).
  - Order the groups so:
    1. Groups sharing longer `(partition_by, order_by)` prefixes are placed adjacent (placing more-specific orderings first when one is a prefix of another — e.g. `PARTITION BY a ORDER BY b` BEFORE `PARTITION BY a`, because output sorted by `(a, b)` already satisfies `(a)` with **zero** extra sort!).
    2. If any group's `(partition_by, order_by)` matches (or is a prefix/superset of) `sel.order_by`, schedule it last (or in compatible order) so the outer `LogicalSort` can also be eliminated!
  - Rewrite all `BoundWindowExpr` occurrences in `proj_exprs` and `order_items` onto `{win_table_index, win_slot}` so zero `BoundWindowExpr` nodes escape above `LogicalWindow`.
- **Optimizer Integration across all 8 passes**:
  - `ConstantFolding`: fold constants inside `partition_by`, `order_by`, `args`, `filter_expr`, and frame offset expressions.
  - `SubqueryDecorrelation` / `OuterJoinSimplification` / `JoinOrder` / `IndexSelection`: recurse into `children[0]`.
  - `PredicatePushdown`:
    - A conjunct above `LogicalWindow` may be pushed below `LogicalWindow` **ONLY IF**:
      1. `!win->partition_by.empty()`,
      2. Every `ColumnBinding` referenced by the conjunct is present in `win->partition_by` (matching a `BoundColumnRefExpr` in `partition_by`), and
      3. The conjunct contains no volatile functions or subqueries.
    - All other predicates (e.g. `WHERE rn <= 3` from an outer subquery, or predicates on non-partition columns) stay strictly above `LogicalWindow`!
  - `EquivalenceClasses`: propagate incoming child equivalence classes / constants through `LogicalWindow` for pass-through child columns.
  - `ColumnPruning`: preserve all child bindings referenced by downstream nodes plus all bindings referenced anywhere inside `partition_by`, `order_by`, `args`, `filter_expr`, and frame offsets.
  - `CostModel`: `est_rows = child.est_rows`; add per-row window evaluation cost (plus sort cost if child order does not satisfy the window ordering).
- **3.2b `PhysicalProperties` & Sort Elimination (`src/planner/physical_planner.cpp`)**:
  - When lowering `LogicalWindow`:
    - Construct `OrderSpec req_order`:
      - Leading keys from `partition_by` (default `ASC NULLS LAST`, OR adapt direction/nulls-first/permutation to match the child's existing `PhysicalProperties::order` if the child is already grouped/sorted on all `partition_by` columns!).
      - Trailing keys from `order_by` (exact `is_desc` and `nulls_first`).
    - Lower `children[0]` passing `req_order` as the top-down `required_order` hint (so `IndexScan` / `BackwardIndexScan` / `MergeJoin` / earlier `PhysicalWindow` can satisfy it naturally!).
    - Check satisfaction:
      - `partition_by` keys only require **contiguous grouping** (any permutation & any `ASC`/`DESC`/`NULLS` direction on `partition_by` keys that are not constant under `child_props.constant_bindings`!), followed by exact `OrderSatisfies` on `order_by`!
      - Helper `WindowOrderSatisfied(child_props, partition_by, order_by)` checks:
        1. Collect non-constant `partition_by` bindings (deduplicated via `child_props.eq_classes`).
        2. Verify a prefix of `child_props.order.keys` (skipping constant/already-matched bindings) covers all non-constant `partition_by` bindings (in any direction/nulls order!).
        3. Verify the remaining suffix of `child_props.order.keys` satisfies `order_by` with exact `is_desc` and `nulls_first` (using `OrderSatisfies` semantics).
      - If `WindowOrderSatisfied(...)` is `false`: insert `PhysicalSortNode(req_order)` between `child_phys` and `PhysicalWindowNode` (and update `props` to `req_order`).
      - If `true`: **insert zero `PhysicalSortNode`!**
    - `PhysicalWindowNode` outputs `props` preserving `child_props` (`order`, `eq_classes`, `constant_bindings`, `non_null_bindings`) for all pass-through columns!
    - `EXPLAIN`: renders `Window [fn1, fn2, ...] (PARTITION BY ... ORDER BY ...)` with memory & spill telemetry.

### 6.5 Execution Engine (`src/execution/operators/window.cpp`)
- **In-Pipeline Streaming `PhysicalWindowOperator : PhysicalOperator`**:
  - Hooks directly into `PipelineBuilder` as a stateful `PhysicalOperator` using `Execute(input, output)` + `Drain(output)` + `Close()` (no unnecessary pipeline break!).
  - Declares `MemoryTracker tracker` BEFORE `current_partition`, `spill_file`, and `segment_tree` buffers.
  - **Partition Boundary Detection**:
    - Empty `partition_by`: entire input is 1 partition (emitted in `Drain()`).
    - Non-empty `partition_by`: evaluate `partition_by` expressions on `input`, compare each row against the active partition key using `RowLayout::EqualCompactRowToChunk` (`IS NOT DISTINCT FROM` -> `NULL`s group together).
    - Whenever a row crosses into a new partition: evaluate the completed `current_partition`, begin emitting it in `kStandardVectorSize` chunks via `OperatorResult::HAVE_MORE_OUTPUT` (tracking `input_row_cursor` inside the current `input` chunk!), release `current_partition` RAM once emitted, and begin ingesting the new partition.
- **In-Memory Partition Evaluation (`N` rows in `TupleDataCollection`)**:
  1. **Peer-group boundaries**: compute `peer_start[i]` / `peer_end[i]` (`[start, end)`) in one $O(N)$ pass by comparing `order_by` keys with `IS NOT DISTINCT FROM` (when `order_by` is empty, every row has `peer_start = 0, peer_end = N`).
  2. **Frame Bounds `[frame_lo[i], frame_hi[i])` + `EXCLUDE` split**:
     - `ROWS`: arithmetic index clamp `[max(0, i - start_off), min(N, i + end_off + 1))`.
     - `GROUPS`: index into precomputed `group_starts[]` / `group_ends[]` array (`g_idx = peer_group_of[i]`), clamping `[g_idx - start_off, g_idx + end_off]`.
     - `RANGE`:
       - Without offsets (`UNBOUNDED` / `CURRENT ROW`): uses `peer_start[i]` / `peer_end[i]` directly in $O(1)$.
       - With offsets (`start_off PRECEDING` / `end_off FOLLOWING`, single `order_by` column `k`):
         - `NULL` handling (PostgreSQL-exact): `NULL`s are only peers with other `NULL`s; offset bounds never cross between `NULL` and non-`NULL` rows! (For a `NULL` row `i`, `RANGE M PRECEDING / N FOLLOWING` includes all `NULL` peers and zero non-`NULL` rows.)
         - Non-`NULL` rows: compute target boundary `bound_val = RangeAddSub(k[i], offset, is_desc, is_preceding)` (supporting `INT2/4/8`, `FLOAT4/8` incl. `NaN`/`Inf`, `NUMERIC`, `DATE +/- INT/INTERVAL`, `TIMESTAMP/TIMESTAMPTZ +/- INTERVAL`, `INTERVAL +/- INTERVAL`; negative/NULL offset raises `22013`). Use two-pointer scan ($O(N)$ when offset is constant!) or binary search ($O(N \log N)$ when offset is dynamic per-row) over the sorted non-`NULL` slice.
     - **`EXCLUDE` handling**: returns an excluded half-open range `[excl_lo, excl_hi)` intersected with `[lo, hi)`:
       - `NO_OTHERS`: empty `[0, 0)`.
       - `CURRENT_ROW`: `[i, i + 1)`.
       - `GROUP`: `[peer_start[i], peer_end[i])`.
       - `TIES`: `[peer_start[i], i)` and `[i + 1, peer_end[i])` (implemented uniformly by querying up to 3 disjoint contiguous sub-intervals: `[lo, excl1_lo)`, `[excl1_hi, excl2_lo)`, `[excl2_hi, hi)`!).
  3. **Window Function Evaluators**:
     - **Ranking**: $O(N)$ direct pass (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`).
     - **`LAG` / `LEAD`**: $O(N)$ direct index lookup into `current_partition` (with `default_val` when out of `[0, N)`).
     - **`FIRST_VALUE` / `LAST_VALUE` / `NTH_VALUE`**: $O(1)$ per row directly from the 1–3 non-excluded sub-intervals of `[lo, hi)`!
     - **Window Aggregates (`WindowFuncKind::AGGREGATE`)**:
       - **Fast Path 1 (Whole Partition, `UNBOUNDED PRECEDING .. UNBOUNDED FOLLOWING`, `EXCLUDE NO OTHERS`)**: 1 aggregate state in $O(N)$, broadcast finalized value.
       - **Fast Path 2 (Monotonic Prefix, `UNBOUNDED PRECEDING .. CURRENT ROW`, `EXCLUDE NO OTHERS`)**: 1 running aggregate state advancing monotonically across rows (`ROWS`) or peer groups (`RANGE`/`GROUPS`), calling `finalize()` without mutating state — $O(N)$ total!
       - **General Path (Sliding / Arbitrary Bounded Frame or `EXCLUDE != NO_OTHERS`)**:
         - Build an iterative bottom-up **Segment Tree** (`size = next_pow2(N)`, `2 * size` aligned state slots tracked in `MemoryTracker`, with RAII `Destroy` on all initialized slots):
           - Leaf `size + r`: `init(state)`, and if row `r` passes optional `filter_expr`, `update(state, arg_vecs, r)`.
           - Internal node `p` (from `size - 1` down to `1`): `init(state)`, `combine(left_child, state)`, `combine(right_child, state)`.
         - Range query `[a, b)` MUST combine strictly **left-to-right**:
           - Collect left-boundary node indices in ascending order into `left_nodes` and right-boundary node indices in descending order into `right_nodes`, then `combine` all `left_nodes` forward followed by `right_nodes` in reverse. This guarantees deterministic left-to-right ordering even for non-commutative aggregates like `STRING_AGG(x, ',')`!
         - For `EXCLUDE` splits (1–3 sub-intervals `[a_k, b_k)`), accumulate all non-empty sub-intervals in left-to-right order into one temporary state and call `finalize()`.
- **Oversized Single Partition Spill Path (under tight `work_mem`)**:
  - During partition ingestion, if `tracker.ShouldSpill()` fires while accumulating a single partition:
    - Open a temporary `SequentialSpillFile` (`spilled_partition_file`), flush `current_partition` to disk, drop in-memory `current_partition` RAM, and stream remaining rows of this partition to `spilled_partition_file` while tracking `spilled_partition_rows` (`N`).
  - On partition evaluation of a spilled partition:
    - **Streaming Tier (O(1) RAM)**: If every window function in this `PhysicalWindow` group is streaming-capable on disk — `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`, whole-partition aggregates (`EXCLUDE NO OTHERS`), or running-prefix aggregates (`UNBOUNDED PRECEDING .. CURRENT ROW`, `EXCLUDE NO OTHERS`) — evaluate directly by streaming `spilled_partition_file` in 1 or 2 sequential passes (Pass 1 computes whole-partition aggregates / peer group counts if needed; Pass 2 streams `kStandardVectorSize` output chunks using `O(1)` working memory!) without ever reloading the full partition into RAM!
    - **Bounded-Window / Reload Tier**: If the spilled partition contains sliding frames, `EXCLUDE`, or `LAG`/`LEAD`/`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`:
      - For `ROWS` bounded sliding frames or constant-offset `LAG`/`LEAD` whose window span fits in `work_mem`, stream `spilled_partition_file` through a bounded lookahead/lookback ring buffer.
      - Otherwise (e.g. dynamic unbounded random-access frame on a spilled partition), evaluate per-window chunked passes over `spilled_partition_file` while recording spill telemetry (`spilled_bytes`, `spill_runs`) and releasing & unlinking `spilled_partition_file` immediately in `Close()` / partition transition.

---

## 7. Implementation Grouping & Verification Plan

Implementation will be split into **4 clean, feature-grouped local commits** (matching the 4 pillars above), each verified with zero warnings and targeted tests before proceeding:

1. **Commit 1 — Aggregate `FILTER (WHERE ...)` & Generalized `agg(DISTINCT ...)`**:
   - Parser/AST/Formatter, Binder (`BoundAggExpr`), `AggregateExecSpec`, `HashAgg` filter + spillable `DistinctAggTracker`.
   - Unit + Integration tests (`tests/integration/p3_3a_agg_filter_distinct_test.cpp`): `COUNT(*) FILTER`, multi-agg mixed `FILTER`/`DISTINCT`, `SUM/AVG/STRING_AGG(DISTINCT ...)`, NULL handling, global & grouped `COUNT(DISTINCT)` spill under tight `work_mem` with 0 leftover `.spill` files, error SQLSTATEs (`42809`, `42804`, `42803`, `42601`).
2. **Commit 2 — `GROUPING SETS`, `ROLLUP`, `CUBE` & `GROUPING(...)`**:
   - Parser/AST (`GroupingSetItem`, `GroupingFuncExpr`), Binder expansion & `4096` cap, `LogicalAggregate`, optimizer guards (`PredicatePushdown`, `EquivalenceClasses`, `ColumnPruning`), single-pass `HashAgg` `(set_id, masked_keys)` + empty-input `()` semantics.
   - Unit + Integration tests (`tests/integration/p3_3a_grouping_sets_test.cpp`): `ROLLUP`, `CUBE`, nested `GROUPING SETS`, `GROUP BY DISTINCT`, duplicate sets without `DISTINCT`, `GROUPING(a, b)` bitmasks, empty table `ROLLUP`/`()`, `HAVING` / outer-subquery `WHERE` barrier safety (rolled-up `NULL` rows preserved), `work_mem` spill.
3. **Commit 3 — Complete Set Operations (`INTERSECT [ALL]` & `EXCEPT [ALL]`)**:
   - Parser/AST, Binder, `LogicalSetOp`, `PhysicalSetOp`, 16-way Grace-Hash spillable `src/execution/operators/set_op.cpp`.
   - Integration tests (`tests/integration/p3_3a_set_ops_test.cpp`): `INTERSECT`, `INTERSECT ALL`, `EXCEPT`, `EXCEPT ALL`, NULL matching, type coercion, operator precedence (`UNION` vs `INTERSECT` vs parentheses), `ORDER BY / LIMIT`, tight `work_mem` spill + skew recursion + 0 leftover `.spill` files.
4. **Commit 4 — Window Functions (`OVER`, Named `WINDOW`, Frames, Sort Elimination, Segment Tree)**:
   - Parser/AST (`WindowDef`, `FRAMEOPTION_*` decoding + unit test), Binder, `LogicalWindow`, optimizer passes, 3.2b `PhysicalProperties` sort elimination, `src/execution/operators/window.cpp` (streaming `PhysicalOperator`, fast paths, left-to-right Segment Tree, oversized partition spill).
   - Unit + Integration + Live TCP E2E tests (`tests/unit/p3_3a_window_parser_props_test.cpp`, `tests/integration/p3_3a_window_test.cpp`, `tests/e2e/test_p3_3a_analytical_sql.py`): all 11 dedicated functions + all window aggregates + `FILTER`, `ROWS`/`RANGE` (numeric & `DATE`/`TIMESTAMP`/`INTERVAL`)/`GROUPS`, all 4 `EXCLUDE` modes, named `WINDOW` inheritance & errors, multi-window sort elimination (`EXPLAIN` verifying 0 Sorts over PK / 1 Sort for shared prefix), aggregate+window combinations, oversized partition spill, and end-to-end PostgreSQL wire / `psycopg` tests.
5. **Final Gate**: Independent `pro` Whole-Branch Code Review -> fix all valid findings -> full non-E2E + live TCP E2E test suite (100% pass, 0 warnings).
