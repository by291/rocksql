# Phase 3.3b Design Spec: `WITH RECURSIVE` & Spillable Shared CTE DAG

**Date:** 2026-12-03  
**Milestone:** Phase 3.3b (Sub-phase 2 of 3 for Phase 3.3 `高级分析 SQL`)  
**Roadmap Reference:** [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md#L110)

---

## 1. Goal & Scope

Deliver production-grade PostgreSQL-compatible Common Table Expressions (CTEs) in RockSQL across Parser, Binder, Logical/Physical Planner, Optimizer, Execution, `EXPLAIN [ANALYZE]`, Plan Cache, and live PostgreSQL wire protocol (`psycopg`):

1. **Materializable Shared CTE DAG (`AS [NOT] MATERIALIZED` & PG 12+ Auto-Policy)**:
   - Parse and bind `[AS [NOT] MATERIALIZED]` modifiers on CTEs across `SELECT`, `INSERT`, `UPDATE`, and `DELETE`.
   - Implement PostgreSQL 12+ materialization rules:
     - `AS NOT MATERIALIZED` (non-recursive): always inline at every reference (enabling predicate pushdown, index selection, and column pruning independently per reference).
     - `AS MATERIALIZED`: materialize once into a shared, spillable `CteMaterializeState` buffer; every consumer scans via `PhysicalCteScanNode` with an independent read cursor.
     - `DEFAULT` (no explicit hint, non-recursive): inline when referenced `<= 1` time AND free of `VOLATILE` functions; materialize once when referenced `>= 2` times OR containing any `VOLATILE` function (so `WITH s AS (SELECT nextval('seq') AS v) SELECT a.v, b.v FROM s a, s b` evaluates `nextval` strictly once).
   - Shared CTE execution works seamlessly across self-joins (`FROM c a JOIN c b`), chained CTEs (`c2` reading `c1`), expression subqueries (`WHERE x IN (SELECT ... FROM c)`), `WITH ... INSERT/UPDATE/DELETE [RETURNING]`, and `PreparedStatement` Generic Plan caching.
2. **`WITH RECURSIVE` (Lazy Streaming Semi-Naive Fixpoint)**:
   - Parse `WITH RECURSIVE` on `SELECT`, `INSERT`, `UPDATE`, and `DELETE`, supporting both self-recursive CTEs and non-recursive CTEs (with Kahn's topological ordering for forward references and `0A000` rejection of mutual recursion).
   - Enforce full PostgreSQL `42P19` (`INVALID_RECURSION`) structural validation and PostgreSQL anchor-driven type resolution (`42804` on incompatible or widening recursive-term output types).
   - Execute via lazy streaming `PhysicalRecursiveUnionNode` + `PhysicalWorkTableScanNode`:
     - Supports both `UNION ALL` and `UNION` (distinct via `MemoryTracker`-governed hash set with 16-way partitioned per-iteration spill fallback when `work_mem` is exceeded).
     - Supports arbitrary plans inside the recursive term (including `HashJoin`, `MergeJoin`, `INLJ`, `IndexScan`, `CteScan`, and expression subqueries) by instantiating a fresh `PipelineExecutor` per iteration bound to the current `WorkingTableState` via `ExecContext`.
     - Streams rows lazily per iteration: single-reference non-`MATERIALIZED` recursive CTEs attach `PhysicalRecursiveUnionNode` directly to the consumer so infinite recursive queries with an outer `LIMIT N` terminate immediately once `N` rows are emitted.
     - Multi-reference or `AS MATERIALIZED` recursive CTEs wrap `LogicalRecursiveUnion` inside `LogicalCteAnchor` so the fixpoint executes once into `CteMaterializeState` and serves all consumers.

### Explicit Non-Goals (Deferred)
- SQL:2011 `SEARCH BREADTH/DEPTH FIRST` and `CYCLE ... USING path` clauses remain `0A000` (deferred to Phase 3.4 alongside first-class `ARRAY<T>`).
- Data-modifying CTEs (`WITH d AS (DELETE ... RETURNING ...)`) remain `0A000`.
- Mutual recursion between two distinct CTEs (`a -> b -> a`) remains `0A000` (matching PostgreSQL).

---

## 2. Error Codes & AST / Parser Changes

### 2.1 SQLSTATE (`src/common/status.hpp`)
- Add `SqlState::INVALID_RECURSION` mapped to `"42P19"`.

### 2.2 AST (`src/parser/ast.hpp`)
- Add `enum class CteMaterialize { DEFAULT, MATERIALIZED, NOT_MATERIALIZED };`.
- Extend `ast::CteDef`:
  ```cpp
  struct CteDef {
    std::string name;
    std::vector<std::string> col_aliases;
    std::unique_ptr<SelectStmt> query;
    CteMaterialize materialize = CteMaterialize::DEFAULT;
    bool is_recursive = false;
  };
  ```
- Add `bool with_recursive = false;` to `ast::SelectStmt`, `ast::InsertStmt`, `ast::UpdateStmt`, and `ast::DeleteStmt`.

### 2.3 Parser (`src/parser/parse_stmt.cpp`, `src/parser/parse_expr.cpp`)
- Update `ParseWithClause(const PgQuery__WithClause&, std::vector<ast::CteDef>*, bool* out_with_recursive)`:
  - Record `*out_with_recursive = with_clause.recursive`.
  - Map `cte.ctematerialized`:
    - `PG_QUERY__CTEMATERIALIZE__CTEMaterializeAlways` -> `CteMaterialize::MATERIALIZED`
    - `PG_QUERY__CTEMATERIALIZE__CTEMaterializeNever` -> `CteMaterialize::NOT_MATERIALIZED`
    - `UNDEFINED` / `CTEMaterializeDefault` -> `CteMaterialize::DEFAULT`
  - Keep `cte.search_clause != nullptr`, `cte.cycle_clause != nullptr`, and non-`SELECT` `cte.ctequery` returning `Unsupported(...)` (`0A000`).
- Update `CloneSelectStmt` in `src/parser/parse_expr.cpp` to preserve `with_recursive` and `CteDef::{materialize, is_recursive}`.

### 2.4 Server AST Walkers (`src/server/mdl_extractor.cpp`, `src/server/session.cpp`)
- In `MdlCollector` (`WalkSelect`, `INSERT`, `UPDATE`, `DELETE`) and `IsLockFreeSelectNode`:
  - When `with_recursive == false`: preserve existing sequential scope (CTE sees earlier CTEs, not itself).
  - When `with_recursive == true`: insert ALL `cte.name`s in the `WITH` list into `local_ctes` BEFORE walking any `cte.query` so self-references and forward references are recognized as CTEs rather than catalog tables (preventing spurious MDL locks or lock-free false negatives).

---

## 3. Binder Design (`src/binder/`)

### 3.1 Bound IR (`src/binder/bound_stmt.hpp`)
- Allocate globally unique CTE IDs via `uint64_t AllocateCteId() noexcept;` (atomic monotonic counter alongside `AllocateTableIndex()`).
- Add two `BoundTableRefKind` variants:
  - `CTE_SCAN` -> `BoundCteScanRef`:
    ```cpp
    struct BoundCteScanRef : BoundTableRef {
      uint64_t cte_id = 0;
      std::string cte_name;
      std::string alias;
      std::vector<std::string> col_names;
      std::vector<LogicalType> col_types;
      uint64_t table_index = ColumnBinding::kInvalidTableIndex;
    };
    ```
  - `WORK_TABLE` -> `BoundWorkTableRef`:
    ```cpp
    struct BoundWorkTableRef : BoundTableRef {
      uint64_t cte_id = 0;
      std::string cte_name;
      std::string alias;
      std::vector<std::string> col_names;
      std::vector<LogicalType> col_types;
      uint64_t table_index = ColumnBinding::kInvalidTableIndex;
    };
    ```
- Add `BoundCteDef` (owned on `BoundSelect::ctes`, `BoundInsert::ctes`, `BoundUpdate::ctes`, `BoundDelete::ctes`):
  ```cpp
  struct BoundCteDef {
    uint64_t cte_id = 0;
    std::string name;
    std::vector<std::string> col_names;
    std::vector<LogicalType> col_types;
    ast::CteMaterialize materialize = ast::CteMaterialize::DEFAULT;
    bool is_recursive = false;
    bool is_union_all = false;
    bool contains_volatile = false;
    size_t ref_count = 0;

    // Non-recursive CTE body (`is_recursive == false`).
    std::unique_ptr<BoundSelect> query;

    // Recursive CTE terms (`is_recursive == true`):
    //   `anchor_query UNION [ALL] recursive_query`, with optional outer
    //   `order_by` / `limit` / `offset` on the recursive UNION itself.
    std::unique_ptr<BoundSelect> anchor_query;
    std::unique_ptr<BoundSelect> recursive_query;
    uint64_t output_table_index = ColumnBinding::kInvalidTableIndex;
    std::vector<BoundOrderByItem> recursive_order_by;
    std::unique_ptr<BoundExpr> recursive_limit;
    std::unique_ptr<BoundExpr> recursive_offset;
  };
  ```
- Note on `BoundSelect::ctes` & DML `ctes`: `BoundSelect`, `BoundInsert`, `BoundUpdate`, and `BoundDelete` each own `std::vector<std::unique_ptr<BoundCteDef>> ctes;` in topological definition order.

### 3.2 `CteScope` & Materialization Decision Rules (`src/binder/binder_internal.hpp`, `src/binder/bind_select.cpp`)
- Extend `CteBindingEntry`:
  ```cpp
  struct CteBindingEntry {
    const ast::CteDef* def = nullptr;
    std::shared_ptr<const CteScope> visible_scope;
    BoundCteDef* bound_cte = nullptr;  // Non-null when pre-bound (DEFAULT/MATERIALIZED/recursive)
    bool is_work_table = false;        // True ONLY inside the recursive term for self-ref
  };
  ```
- **When `def->materialize == NOT_MATERIALIZED && !is_recursive`**:
  - Bound once during `BuildLocalCteScope` solely to validate syntax/semantics and record `CREATE VIEW` dependencies (`ViewExpandState`).
  - `bound_cte = nullptr`: every reference in `BindTableExpr` binds a fresh `BoundSubqueryTableRef` (unique `table_index`es, zero collisions even when referenced `>= 2` times, full per-reference predicate pushdown).
- **When `def->materialize != NOT_MATERIALIZED` (non-recursive `DEFAULT` or `MATERIALIZED`)**:
  - Bound once into a `BoundCteDef` appended to the owning statement's `ctes` vector; `contains_volatile` is computed via recursive scan over `BoundSelect` checking `FunctionVolatility::VOLATILE` (e.g. `nextval`, `currval`, `setval`, `lastval`, `random`).
  - Every reference in `BindTableExpr` allocates a fresh `table_index`, increments `bound_cte->ref_count`, and emits `BoundCteScanRef(cte_id, ...)`.
  - At `LogicalPlanner` time:
    - If `materialize == DEFAULT && ref_count == 1 && !contains_volatile`: `LogicalPlanner` consumes `bound_cte->query` directly inline inside `LogicalSubquery` (1 reference -> zero `table_index` collision, full predicate pushdown & index selection!).
    - If `ref_count >= 1` AND (`materialize == MATERIALIZED || ref_count >= 2 || contains_volatile`): `LogicalPlanner` wraps the statement in `LogicalCteAnchor(cte_id)` and lowers each `BoundCteScanRef` to `LogicalCteScan(cte_id)`.
    - If `ref_count == 0`: omitted from the logical plan (matching PostgreSQL non-DML CTE semantics; already validated during binding!).
- **When `with_recursive == true`**:
  1. **Self-reference & dependency graph analysis (AST-level)**:
     - Build the set of all CTE names in this `WITH` list.
     - For each CTE `i`, scan `cte[i].query` for unqualified `TableRef`s matching any name in the `WITH` list (respecting inner `WITH` shadowing).
     - `is_self_recursive[i]` = true iff `cte[i].query` references `cte[i].name`.
     - Build directed edges `dep -> i` for all `dep != i` in the `WITH` list.
     - Run Kahn's topological sort: if any node remains unvisited (cycle of length `>= 2`), return `Status::Error(SqlState::FEATURE_NOT_SUPPORTED, "mutual recursion between WITH items is not implemented")` (`0A000`).
     - Bind CTEs in topological order (so forward references like `WITH RECURSIVE a AS (SELECT * FROM b), b AS (SELECT 1)` work cleanly).
  2. **Binding a self-recursive CTE `r`**:
     - Require `cte.query->set_op == ast::SetOpKind::UNION || cte.query->set_op == ast::SetOpKind::UNION_ALL` (else `42P19`: `recursive query "<name>" does not have the form non-recursive-term UNION [ALL] recursive-term`).
     - Validate `set_left` (non-recursive term) contains zero unqualified references to `r` (else `42P19`: `recursive reference to query "<name>" must not appear within its non-recursive term`).
     - Bind `set_left` under `visible_scope` (WITHOUT `r` in scope) -> `anchor_query`.
     - Resolve `col_names` (applying `cte.col_aliases`, rejecting excess aliases with `42601`) and `col_types`: any untyped `TypeId::SQL_NULL` column in `anchor_query` defaults to `LogicalType{TypeId::TEXT}` (inserting `EnsureCast` on `anchor_query->select_list[i].expr`, matching PostgreSQL!).
     - Construct `rec_scope = visible_scope` plus `CteBindingEntry{&cte, nullptr, bound_cte, /*is_work_table=*/true}` for `r.name`, plus a recursive-binding guard in `BindContext` (`active_recursive_cte_id = cte_id`).
     - Bind `set_right` (recursive term) under `rec_scope`:
       - Every unqualified reference to `r.name` in `FROM` emits `BoundWorkTableRef(cte_id, ...)`.
       - Enforce PostgreSQL `42P19` structural rules on `recursive_query`:
         - Set `BindContext::forbid_work_table_cte_id = cte_id` whenever descending into ANY expression subquery (`EXISTS`/`IN`/`SCALAR`/`ARRAY`), `FROM` subquery, local `WITH` CTE inside `recursive_query`, or nullable side of an outer join (`LEFT` right child, `RIGHT` left child, `FULL` both children) so referencing `r` in any forbidden position fails immediately with `42P19`.
         - Exactly 1 `BoundWorkTableRef(cte_id)` in `recursive_query->from_ref` (if `> 1`: `42P19` `recursive reference to query "<name>" must not appear more than once`).
         - Reject `GROUP BY`, `GROUPING SETS`, `HAVING`, `aggregates`, `grouping_funcs`, `windows`, `DISTINCT`, `LIMIT`, `OFFSET`, `set_op != NONE` (`UNION`/`INTERSECT`/`EXCEPT` nested in recursive term) on `recursive_query` when it references the work table (`42P19`).
       - Validate `recursive_query->select_list.size() == col_types.size()` (`42601` on mismatch).
       - Type-align each `recursive_query->select_list[i].expr` against `col_types[i]`:
         - Identical type -> keep.
         - `SQL_NULL` (including unhinted `$n` params!) -> call `PropagateParamType(..., col_types[i], params, /*allow_widen=*/true)` AND wrap with `EnsureCast(..., col_types[i])`.
         - When `col_types[i].id == TypeId::NUMERIC`: accept `rec_t.id` in `{INT4, INT8, NUMERIC}` via `EnsureCast(..., col_types[i])` (avoiding `CommonSuperType` precision/scale widening mismatch on `NUMERIC(p, s)`), rejecting `FLOAT8` / non-numeric with `42804`.
         - Otherwise accept safe implicit coercion where `CommonSuperType(rec_t, anchor_t) == anchor_t` (e.g. `INT4 -> INT8`, `INT4 -> FLOAT8`, `DATE -> TIMESTAMP`) via `EnsureCast(..., col_types[i])`.
         - Otherwise -> `Status::Error(SqlState::DATATYPE_MISMATCH, ...)` (`42804`).
     - Bind optional outer `ORDER BY` / `LIMIT` / `OFFSET` attached to the recursive `UNION` node (`cte.query->order_by / limit / offset`) against `output_table_index` (exact same logic as `BindSetOrderAndLimit`).
  3. **Correlated CTE visibility & outer references**:
     - Update `VisitBoundSelectExprs{,Mut}` (`bound_expr_visitor.hpp`), `CloneBoundSelect` / `BoundSelectEqualsImpl` / `CloneBoundTableRef` / `BoundTableRefEqualsImpl` (`bound_expr_utils.cpp`), `HasOuterRefInSelectNonWhere` (`subquery_decorrelate.cpp`), and `SubstituteParamsInBoundStatement` / `CollectBoundStatementTables` (`param_substitution.cpp`) to traverse `ctes` (`query`, `anchor_query`, `recursive_query`, `recursive_order_by`, `recursive_limit`, `recursive_offset`) and handle `CTE_SCAN` / `WORK_TABLE`.
     - Guard `!inner.ctes.empty()` -> `return false` in `TryDecorrelateCorrelatedExists` so inner CTEs are never dropped.
     - Route `BindSelectFromClause`'s `from_table` fallback through the same CTE-handling path as `BindTableExpr`.
  4. **`CREATE VIEW` Dependency Collection (`src/binder/binder.cpp`, `src/binder/bind_select.cpp`)**:
     - Collect depth-0 dependencies from BOTH `anchor_query` and `recursive_query` for recursive CTEs, and update `CollectViewSelectDepsImpl` / `CollectViewTableRefDeps` to walk `sel.ctes` and skip `CTE_SCAN` / `WORK_TABLE`.

---

## 4. Logical Plan, Optimizer & Physical Plan Design

### 4.1 New `LogicalPlanKind` & `PhysicalPlanKind` Nodes
Add 4 logical nodes (`src/planner/logical_plan.hpp`) and 4 matching physical nodes (`src/planner/physical_plan.hpp`):

1. **`LogicalCteAnchor` (`CTE_ANCHOR`)** / **`PhysicalCteAnchorNode` (`CTE_ANCHOR`)**:
   - `uint64_t cte_id; std::string cte_name;`
   - `children[0]`: producer plan (materialized CTE body, which may itself be a `LogicalRecursiveUnion` or nested `LogicalCteAnchor`).
   - `children[1]`: consumer plan (main query or next nested `LogicalCteAnchor`).
   - `schema = children[1]->schema`, `bindings = children[1]->bindings`.
2. **`LogicalCteScan` (`CTE_SCAN`)** / **`PhysicalCteScanNode` (`CTE_SCAN`)**:
   - `uint64_t cte_id; std::string cte_name; uint64_t table_index;`
   - Leaf node (`children` empty), `bindings = MakeSequentialBindings(table_index, schema.size())`.
3. **`LogicalRecursiveUnion` (`RECURSIVE_UNION`)** / **`PhysicalRecursiveUnionNode` (`RECURSIVE_UNION`)**:
   - `uint64_t cte_id; std::string cte_name; bool is_union_all; uint64_t table_index;`
   - `children[0]`: anchor plan (`non_recursive_term`).
   - `children[1]`: recursive plan (`recursive_term`, containing `LogicalWorkTableScan(cte_id)`).
   - `schema` = CTE output columns, `bindings = MakeSequentialBindings(table_index, schema.size())`.
4. **`LogicalWorkTableScan` (`WORK_TABLE_SCAN`)** / **`PhysicalWorkTableScanNode` (`WORK_TABLE_SCAN`)**:
   - `uint64_t cte_id; std::string cte_name; uint64_t table_index;`
   - Leaf node (`children` empty), `bindings = MakeSequentialBindings(table_index, schema.size())`.

### 4.2 Logical Planner Lowering (`src/planner/logical_planner.cpp`)
- Maintain a scoped `PlannerCteMap` (`cte_id -> const BoundCteDef*`) threaded down through `BuildSelectPlan`, `BuildFromPlan`, `BuildInsertPlan`, `BuildUpdatePlan`, `BuildDeletePlan` (and into subquery pre-planning via `BoundSelect`!).
- Helper `ShouldMaterializeCte(const BoundCteDef& cte)`:
  - If `cte.ref_count == 0`: return `false` (unused — never planned).
  - If `cte.materialize == ast::CteMaterialize::MATERIALIZED`: return `true`.
  - If `cte.is_recursive`: return `cte.ref_count >= 2` (single-ref non-`MATERIALIZED` recursive CTE is placed directly inline at its sole consumer so outer `LIMIT` streams lazily!).
  - If `cte.materialize == ast::CteMaterialize::NOT_MATERIALIZED`: return `false`.
  - Otherwise (`DEFAULT`, non-recursive): return `cte.ref_count >= 2 || cte.contains_volatile`.
- When lowering `BoundCteScanRef(cte_id)` in `BuildFromPlan`:
  - If `cte_id` is NOT found in local `PlannerCteMap` (i.e. inside a precompiled `BoundSubqueryExpr` referencing an outer materialized CTE), emit `LogicalCteScan(ref.cte_id, ref.cte_name, ref_schema, ref.table_index)` directly!
  - Else if `ShouldMaterializeCte(*def)`: emit `LogicalCteScan(cte_id, def->name, col_schema, ref.table_index)`.
  - Else if `def->is_recursive` (single-ref lazy streaming recursive CTE): build `LogicalRecursiveUnion` (plus optional outer `LogicalSort` / `LogicalLimit` from `def->recursive_order_by/limit/offset`), wrapped in `LogicalSubquery(col_schema, rec_plan, ref.table_index)`.
  - Else (`DEFAULT` single-ref non-volatile inline): build `BuildSelectPlan(*def->query)` wrapped in `LogicalSubquery(col_schema, body_plan, ref.table_index)`.
- **Note on `PhysicalPlanNode::children` storage**: Both `PhysicalCteAnchorNode` (`children[0] = producer, children[1] = consumer`) and `PhysicalRecursiveUnionNode` (`children[0] = anchor, children[1] = recursive`) MUST store their subplans strictly in `PhysicalPlanNode::children` so `CollectPlanMaxIndexCreatedCommitTs`, `RegisterPlanTelemetry`, `ForEachPhysicalNodeExpr`, and `Explain::AppendPlanLines` automatically traverse them.
- **Root `CTE_ANCHOR` wrapping DML (`pipeline.cpp`, `session.cpp`)**:
  - `BuildRootComponents` handles `PhysicalPlanKind::CTE_ANCHOR` directly: lowers `children[0]` (`CteMaterializeSink` dependency pipelines) into `pipelines`, overwrites `(*cte_registry)[cte_id] = state`, and recursively calls `BuildRootComponents(*anchor.children[1], ...)` so non-`RETURNING` `INSERT`/`UPDATE`/`DELETE` sinks work cleanly without entering `BuildPipelineChain`.
  - `OpenStreamingQuery` (`session.cpp`) unwraps leading `PhysicalCteAnchorNode`s to inspect the true root operator kind (`INSERT`/`UPDATE`/`DELETE` vs `SELECT`) for `is_streamable_plan`, command tag formatting, and `PipelineExecutor::Execute` `rows_affected` telemetry!
- **Exhaustive `switch` touchpoints**:
  - `OuterJoinSimplify::SubqueryHasSimplificationBarrier` (`CTE_ANCHOR` -> recurse `children[1]`; `RECURSIVE_UNION` -> `true`; `CTE_SCAN`/`WORK_TABLE_SCAN` -> `false`).
  - All 4 switches in `cost_model.cpp` (`ResolvePhysicalColumnSources`, `EstimateLogicalPlan`, `EstimatePhysicalNode`, `ResolveLogicalColumnStatMap`).
  - `ForEachPhysicalNodeExpr` (`physical_plan.hpp`) and `FormatBoundTableRefSummary` / `FormatNodeLine` / `AppendPlanLines` (`explain.cpp`, marking `RECURSIVE_UNION && ci == 1` as `is_subplan = true`).
  - `RegisterPlanTelemetry` & `IncrementPlanLoops` (`pipeline.cpp`): skip pre-incrementing `loops = 1` on `RECURSIVE_UNION` children (`ci == 0 || ci == 1`) and stop `IncrementPlanLoops` recursion at nested `RECURSIVE_UNION` children so anchor gets exact `loops=1` and recursive gets exact `loops=K` (or `(never executed)` when `K == 0`).
- After building the main body plan (`Select`, `Insert`, `Update`, or `Delete`), iterate `stmt.ctes` in **reverse topological order**: for each `def` with `ShouldMaterializeCte(*def)`, wrap `cur = std::make_unique<LogicalCteAnchor>(def->cte_id, def->name, BuildCteProducerPlan(*def), std::move(cur))`.
  - Note: if CTE `c2` references CTE `c1`, topological order is `[c1, c2]`, so wrapping in reverse order produces `CteAnchor(c1, plan(c1), CteAnchor(c2, plan(c2), main_plan))` — guaranteeing `c1` executes before `c2` and both execute before `main_plan`!
- **Subquery CTE references**: When a CTE `c` is defined on an outer `SELECT` and referenced inside an expression subquery (`WHERE x IN (SELECT ... FROM c)`):
  - `c`'s `ref_count` was incremented during binding of the subquery!
  - If `c` is materialized (`ref_count >= 2` or `MATERIALIZED` or `volatile`), `LogicalCteAnchor(c)` sits at the outer `SELECT` root, and the inner `BoundSubqueryExpr`'s `compiled_plan` contains `PhysicalCteScanNode(c.cte_id)` which reads from the shared `ExecContext::cte_registry`!
  - If `c` is `DEFAULT` with `ref_count == 1` AND its sole reference is inside an expression subquery (`BoundSubqueryExpr`), `BuildSelectPlan` for that subquery must see outer `PlannerCteMap` so it can inline `c` cleanly! Wait: since `BoundSubqueryExpr::compiled_plan` is lowered during `CreatePhysicalPlan` (AFTER `CreateLogicalPlan`), for any CTE whose reference(s) occur inside an expression subquery, forcing `ShouldMaterializeCte` when `cte.referenced_in_subquery == true` guarantees `LogicalCteAnchor(c)` is ALWAYS materialized cleanly at the defining query level without needing `PlannerCteMap` during later subquery pre-planning! (And `NOT MATERIALIZED` already inlined in the Binder!) That completely eliminates cross-phase state coupling!

### 4.3 Optimizer Passes & 3.2b `PhysicalProperties`
Every one of the 8 optimizer passes handles the 4 new `LogicalPlanKind`s explicitly (zero missing `switch` cases):
- **`ConstantFolding`**: recurse into both children of `CTE_ANCHOR` and `RECURSIVE_UNION`; `CTE_SCAN` / `WORK_TABLE_SCAN` are leaves.
- **`SubqueryDecorrelate`**: recurse into both children of `CTE_ANCHOR` and `RECURSIVE_UNION`.
- **`OuterJoinSimplify`**:
  - `CTE_ANCHOR`: pass `{}` to `children[0]` (producer), forward `above_preds` to `children[1]` (consumer).
  - `RECURSIVE_UNION`: pass `{}` to both children (union barrier).
  - `CTE_SCAN`, `WORK_TABLE_SCAN`: leaves.
- **`PredicatePushdown`**:
  - `CTE_ANCHOR`: optimize `children[0]` with `{}` (strict materialization fence!); push `incoming_preds` into `children[1]`! Sync `schema`/`bindings` from `children[1]`.
  - `RECURSIVE_UNION`: optimize both children with `{}` (barrier); wrap with remaining `incoming_preds`.
  - `CTE_SCAN`, `WORK_TABLE_SCAN`: leaves (wrap with `incoming_preds`).
  - `HasSubqueryPushdownBarrier`: `RECURSIVE_UNION` returns `true`; `CTE_ANCHOR` checks `children[1]` (consumer).
- **`EquivalenceClasses`**: recurse with `{}` on `children[0]` of `CTE_ANCHOR` and both children of `RECURSIVE_UNION`; forward `outer_constants` through `CTE_ANCHOR`'s `children[1]`.
- **`JoinOrder`**: optimize both children of `CTE_ANCHOR` and `RECURSIVE_UNION`; sync `CTE_ANCHOR`'s `schema`/`bindings` from `children[1]` (and restore positional order on `RECURSIVE_UNION` branches if a bare join reordered, identical to `UNION`/`SET_OP`).
- **`IndexSelection`**:
  - `CTE_ANCHOR`: optimize `children[0]` with all producer bindings; optimize `children[1]` with `parent_needed_bindings`.
  - `RECURSIVE_UNION`: optimize both children with all their respective bindings (preserving positional alignment).
- **`ColumnPruning`**:
  - `CTE_ANCHOR`: prune `children[0]` with all producer output bindings (preserving the full materialized CTE schema for all consumers & subqueries); prune `children[1]` with `needed_bindings` and sync `schema`/`bindings` from `children[1]`.
  - `RECURSIVE_UNION`: prune both children with all their respective bindings (preserving union column width).
- **`CostModel`**:
  - `CTE_ANCHOR`: `rows = consumer.rows`, `cost = producer.cost + consumer.cost`, `startup = producer.cost + consumer.startup`.
  - `CTE_SCAN`: estimate from `producer` row estimate (or conservative default `100.0` if opaque) with low sequential scan cost (`rows * 0.25`).
  - `RECURSIVE_UNION`: `rows = anchor.rows * 5.0` (standard heuristic), `cost = anchor.cost + recursive.cost * 5.0`, `startup = anchor.startup`.
  - `WORK_TABLE_SCAN`: conservative `10.0` rows, `2.5` cost.
- **Phase 3.2b `PhysicalProperties` (`physical_planner.cpp`)**:
  - `CTE_ANCHOR`: lower `children[0]` with `OrderSpec{}` and `std::nullopt` limit; lower `children[1]` forwarding `required_order` and `enclosing_limit_rows`; return `children[1]`'s `PhysicalProperties` verbatim!
  - `RECURSIVE_UNION`: lower both children with `OrderSpec{}` and `std::nullopt` limit; return empty `PhysicalProperties{}`.
  - `CTE_SCAN`, `WORK_TABLE_SCAN`: return empty `PhysicalProperties{}`.
  - `EXPLAIN [ANALYZE]` (`explain.cpp`):
    - `CTE_ANCHOR`: `CTE <name>` with child 0 labeled as producer subtree and child 1 as consumer subtree (standard tree rendering with telemetry on both).
    - `CTE_SCAN`: `CTE Scan on <name>`.
    - `RECURSIVE_UNION`: `Recursive Union [UNION ALL]` or `Recursive Union [UNION]` for `<name>`.
    - `WORK_TABLE_SCAN`: `WorkTable Scan on <name>`.

---

## 5. Execution Engine Design (`src/execution/operators/cte.cpp`)

### 5.1 Runtime Registries on `ExecContext` (`src/execution/exec_context.hpp`)
- Add two statement-scoped `std::shared_ptr` maps to `ExecContext` (lazily initialized at root `PipelineBuilder::BuildExecutor`, inherited by all subqueries and recursive iterations):
  - `std::shared_ptr<CteExecRegistry> cte_registry;` (`unordered_map<uint64_t, std::shared_ptr<CteMaterializeState>>`)
  - `std::shared_ptr<WorkTableRegistry> work_table_registry;` (`unordered_map<uint64_t, std::shared_ptr<WorkingTableState>>`)
- Because both live on `ExecContext` (never on `PhysicalPlanNode`), cached `PreparedStatement` Generic Plans are 100% stateless and re-entrant!

### 5.2 Shared Spillable CTE Buffer (`CteMaterializeState`, `CteMaterializeSink`, `CteScanSource`)
- **Member Destruction Order Invariant**: `MemoryTracker tracker` declared **FIRST**, ahead of `std::unique_ptr<TupleDataCollection> tuples` and `SequentialSpillFile spill_file`.
- **`CteMaterializeSink::Consume(chunk)`**:
  - Appends chunks into `tuples` while `!spilled`.
  - On `tracker.ShouldSpill()`: flushes resident `tuples` to `spill_file`, drops `tuples` from RAM, sets `spilled = true`, and streams subsequent chunks directly to `spill_file`.
- **`CteMaterializeSink::Finalize()`**:
  - If `spilled`, calls `spill_file.Flush()`, records spill telemetry (`RecordSpill` + `ReportTelemetry`), marks `finalized = true`.
- **`CteScanSource`**:
  - Each consumer holds its own independent `uint64_t cursor_` (in-memory) OR opens its own independent `std::optional<SequentialSpillFile::Reader> spill_reader_` **lazily on first `GetData()`** (strictly after `CteMaterializeSink::Finalize()` has flushed `write_buf_`, using `pread()` so simultaneous self-join readers never share file offsets).
  - `BuildPipelineChain` / `BuildRootComponents` **overwrites** `(*exec_ctx->cte_registry)[cte_id] = state` (never `try_emplace`) so repeated executions inside `RecursiveUnion` iterations or correlated subqueries never read stale state.
  - Supports arbitrary simultaneous self-joins (`FROM c a JOIN c b`), nested subqueries, and early `LIMIT` termination!
  - `Close()` resets `spill_reader_` immediately (before `CteMaterializeState` destructs at `PipelineExecutor` teardown and unlinks `spill_file`).
- **Telemetry**: `CteMaterializeState` records peak memory & spill bytes against the `PhysicalCteAnchorNode*` in `PipelineTelemetryTable`.

### 5.3 Streaming Semi-Naive `RecursiveUnionSource` & `WorkTableScanSource`
- **`WorkingTableState`**:
  - Compact spillable row buffer (`MemoryTracker* tracker`, `TupleDataCollection tuples`, `SequentialSpillFile spill_file`, `bool spilled`, `uint64_t row_count`).
  - `AppendChunk` / `AppendRow` (spilling to `SequentialSpillFile` when `tracker->ShouldSpill()` triggers), `FinalizeForRead()`, and `Reset()` (resets/unlinks spill file cleanly).
- **`WorkTableScanSource : PhysicalSource`**:
  - Looks up `cte_id` in `exec_ctx->work_table_registry` at execution time and streams all rows from the current iteration's `WorkingTableState` (in-memory `GatherRangeToChunk` or lazy `SequentialSpillFile::Reader`) in `kStandardVectorSize` chunks.
- **`RecursiveUnionSource : PhysicalSource`**:
  - Strict member declaration order: `MemoryTracker tracker_` FIRST; `SequentialSpillFile`s (`seen_partitions_`, `working_table_`, `next_working_table_`) BEFORE any `Reader` or child `PipelineExecutor` (`active_iter_exec_`).
  - **Lifecycle in `GetData(DataChunk* out)`**:
    1. **`Phase::INIT`**: Build `anchor_exec` via `PipelineBuilder::BuildExecutor(*anchor_plan_, txn_, /*allow_m3=*/true, iter_exec_ctx, telemetry_)`, call `anchor_exec->ExecuteDependencies()`, transition to `Phase::STREAM_ANCHOR`.
    2. **`Phase::STREAM_ANCHOR` / `Phase::STREAM_RECURSIVE`**:
       - Check `exec_ctx_->CheckCancelled()` on every batch.
       - Pull next batch from `active_iter_exec_->PullNextChunk(&batch)`.
       - If `is_union_all_`:
         - Append `batch` to `next_working_table_`.
         - Output `batch` directly into `*out` and return `SourceResult::HAVE_MORE_OUTPUT`! (Zero extra buffering — immediate streaming!)
       - If `!is_union_all_` (`UNION` distinct):
         - **In-memory fast path** (`!seen_spilled_`): probe/insert each row of `batch` into `seen_tuples_ + seen_ht_` (using PG `IS NOT DISTINCT FROM` hashing/equality). Collect unseen rows into `surviving` (`DataChunk`), append `surviving` to `next_working_table_`, emit `surviving` into `*out`! If `tracker_.ShouldSpill()` triggers mid-iteration, record `spill_emit_start_row_ = next_working_table_->RowCount()` (so rows already emitted in memory are NEVER double-emitted!), flush `seen_tuples_` into 16 `seen_partitions_[0..15]`, and drain the remainder of the current iteration into `cand_partitions_[0..15]`.
         - **Spilled `UNION` path** (`seen_spilled_`): once `active_iter_exec_` finishes the current iteration, **close `active_iter_exec_` and reset dead `working_table_` FIRST** (freeing prior-iteration RAM before probing partitions); then for each non-empty `p` in `0..15`, probe `cand_partitions_[p]` against `seen_partitions_[p]` (recursively sub-partitioning with fresh per-depth hash seeds up to `kMaxPartitionDepth = 4` if a single `seen_partitions_[p]` exceeds `work_mem`), appending unseen rows to BOTH `seen_partitions_[p]` and `next_working_table_`, and unlinking `cand_partitions_[p]` eagerly; then stream `next_working_table_` starting at `spill_emit_start_row_` in `kStandardVectorSize` chunks!
       - When `active_iter_exec_` returns `SourceResult::FINISHED`:
         - Close `active_iter_exec_`.
         - If `next_working_table_->RowCount() == 0`: **fixpoint reached!** Clean up and return `SourceResult::FINISHED`.
         - Otherwise:
           - Swap `working_table_ = std::move(next_working_table_)`, finalize `working_table_` for reading, allocate fresh `next_working_table_`.
           - Update `exec_ctx->work_table_registry->Set(cte_id_, working_table_)`.
           - Instantiate fresh `active_iter_exec_` via `PipelineBuilder::BuildExecutor(*recursive_plan_, txn_, /*allow_m3=*/true, iter_exec_ctx, telemetry_)` and call `ExecuteDependencies()`.
           - Transition to `Phase::STREAM_RECURSIVE` and loop!
  - **`Close()`**:
    - Idempotent: closes `active_iter_exec_` (`CloseStream()` + reset), drops any `SequentialSpillFile::Reader`s strictly BEFORE unlinking `working_table_`, `next_working_table_`, `seen_partitions_`, and `cand_partitions_`, clears `work_table_registry` entry for `cte_id_`, and reports final telemetry delta!

---

## 6. Verification & Review Focus Checklist

1. **Review Focus #1 (Materialized CTE DAG & Volatile-Once Semantics)**:
   - `WITH s AS (SELECT nextval('seq') AS v) SELECT a.v, b.v FROM s a, s b` returns identical `(1, 1)` (evaluated once) and `EXPLAIN` shows `CTE s` + two `CTE Scan on s`.
   - `AS MATERIALIZED` acts as an optimization fence (predicate does NOT push into CTE) while `AS NOT MATERIALIZED` and single-ref non-volatile `DEFAULT` inline and push predicates to `IndexScan`.
   - Shared CTE referenced inside BOTH main `FROM` and `WHERE x IN (SELECT ... FROM c)` evaluates once; works under `PreparedStatement` Generic Plan reuse.
   - Tight `work_mem` spills `CteMaterializeState` to disk, supports self-join `FROM c a JOIN c b` with independent spill readers, and leaves `0` `.spill` files after completion or early `LIMIT`.
2. **Review Focus #2 (`WITH RECURSIVE` Semantics & Lazy Streaming `LIMIT`)**:
   - Counter / Fibonacci / hierarchy tree traversal / graph reachability with cycles (`UNION` terminates cleanly at fixpoint; `NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN` dedup).
   - Infinite recursive `UNION ALL` + outer `LIMIT 10` terminates immediately at row 10 with `0` leaked `.spill` files.
   - Recursive term containing `HashJoin` / `IndexScan` / chained non-recursive CTE / `WITH RECURSIVE` inside `INSERT ... SELECT` & `CREATE VIEW`.
   - Tight `work_mem` triggers spill on both `WorkingTableState` and `UNION` `seen_partitions_[16]`, producing exact results and `0` leftover `.spill` files.
   - Forward reference topological sorting (`WITH RECURSIVE a AS (SELECT * FROM b), b AS (SELECT 1)`) succeeds; mutual recursion returns `0A000`.
3. **Review Focus #3 (PostgreSQL Error SQLSTATEs & Edge Cases)**:
   - `42P19` (`INVALID_RECURSION`): non-UNION recursive body, self-ref in anchor term, `>1` self-ref in recursive term, self-ref on nullable side of `LEFT`/`RIGHT`/`FULL` join, self-ref inside subquery, `GROUP BY`/`HAVING`/aggregates/`WINDOW`/`DISTINCT`/`LIMIT` in recursive term.
   - `42804` (`DATATYPE_MISMATCH`): recursive term widening past anchor type (`INT4` anchor + `INT8`/`TEXT` recursive term).
   - `57014` (`QUERY_CANCELED`): infinite recursive query interrupted cleanly by `statement_timeout` with `0` leaked `.spill` files.
   - `0A000`: `SEARCH` / `CYCLE` / DML CTE bodies.
4. **Live TCP Wire E2E (`tests/e2e/test_p3_3b_recursive_cte.py`)**:
   - End-to-end `psycopg` tests covering `MATERIALIZED` / `NOT MATERIALIZED`, `nextval` volatile-once CTE, graph reachability with cycle (`UNION`), infinite `UNION ALL` + `LIMIT`, `EXPLAIN ANALYZE` CTE telemetry, and `42P19` / `57014` over live wire protocol.
