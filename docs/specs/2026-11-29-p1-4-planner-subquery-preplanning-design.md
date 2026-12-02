# Phase 1.4 (`R6-b`): Planner-Time Subquery Pre-Planning & Nested `EXPLAIN [ANALYZE]` Design

**Date:** 2026-11-29  
**Roadmap Reference:** [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md) — Phase 1, Item 4 (`R6-b`)

---

## 1. Motivation & Goals

Today, non-decorrelated expression subqueries (`EXISTS`, `IN`, `SCALAR`, `ARRAY` that remain as `BoundSubqueryExpr` after `SubqueryDecorrelate`) are compiled **lazily at execution time** inside `src/execution/expr/subquery_executor.cpp` (`GetOrCompileSubqueryPlan`), which is the **sole file** under `src/execution/` that `#include`s `"planner/planner.hpp"` and invokes `Planner::{CreateLogicalPlan, OptimizeLogicalPlan, CreatePhysicalPlan}`.

This runtime reverse dependency causes three structural defects:

1. **Layering Violation (`execution → planner`)**: Runtime expression evaluation reaches back into logical planning, RBO/CBO optimization, and physical lowering, blocking clean module separation and future `PreparedStatement` plan caching.
2. **Blind `EXPLAIN` & `EXPLAIN ANALYZE`**: `Planner::FormatExplain` can only print a synthetic SQL summary (`SCALAR(SELECT u.v FROM u)`) without revealing the inner physical plan (e.g., whether a correlated scalar subquery uses `IndexScan on u using PRIMARY (cond=[id = outer#ref_id])` or `SeqScan`), and `EXPLAIN ANALYZE` cannot report actual rows, timing, or execution loop counts for nested subplans.
3. **Deferred Plan Errors**: Planning failures inside un-decorrelated subqueries stay hidden until execution reaches the expression (and never surface at all on empty outer relations).

**Phase 1.4 (`R6-b`) Goals:**
- Move all subquery logical planning, optimization, and physical lowering eagerly into `Planner::CreatePhysicalPlan`, preserving exact MVCC catalog-stats visibility (`snapshot_read_ts`) and arbitrary correlation depths (`1, 2, 3, ...`, including grandparent-skipping correlated subqueries).
- Sever `src/execution/ → planner/planner.hpp` completely: delete `GetOrCompileSubqueryPlan` and `SubqueryExecCache::compiled_plans`; `SubqueryExecutor` executes only precompiled `BoundSubqueryExpr::compiled_plan`.
- Render nested physical subplans in PostgreSQL `EXPLAIN` style (`InitPlan N` for uncorrelated subqueries, `SubPlan N` for correlated subqueries) and collect per-node `actual_rows`, `elapsed_ms`, and `loops` (plus `(never executed)` when `loops == 0`) in `EXPLAIN ANALYZE`.
- Preserve 100% existing SQL semantics, SQLSTATE error codes, and backward-compatible top-level `EXPLAIN` / `EXPLAIN ANALYZE` assertions.

---

## 2. Architectural Decisions

### 2.1 Precompiled Plan Ownership: `BoundSubqueryExpr::compiled_plan`

We attach an immutable shared physical plan pointer directly to `BoundSubqueryExpr`:

```cpp
// Forward declaration in src/binder/bound_expr.hpp (zero planner includes)
struct PhysicalPlanNode;

struct BoundSubqueryExpr : BoundExpr {
  SubqueryKind sub_kind;
  std::unique_ptr<BoundExpr> test_expr;
  std::unique_ptr<BoundSelect> subquery;
  std::vector<ColumnBinding> outer_col_bindings;
  bool is_correlated = false;
  uint64_t subquery_id = 0;

  // Immutable physical execution plan eagerly lowered by
  // `Planner::CreatePhysicalPlan` (nullptr prior to physical lowering).
  // Shared O(1) across `Clone()` so `PipelineBuilder` operators execute the
  // exact `PhysicalPlanNode*` addresses registered in `PipelineTelemetryTable`
  // and formatted by `Planner::FormatExplain`.
  std::shared_ptr<const PhysicalPlanNode> compiled_plan;
  ...
};
```

**Why this fits RockSQL cleanly:**
- Mirrors Phase 1.1's established boundary pattern (`BoundColumnRefExpr::col_idx` and `BoundOuterColRefExpr::outer_col_idx` live on `BoundExpr` and are populated strictly at `Planner::CreatePhysicalPlan`).
- `std::shared_ptr<const PhysicalPlanNode>` uses a type-erased deleter created inside `src/planner/physical_planner.cpp` (where `PhysicalPlanNode` is complete), so `src/binder/` requires **zero** `planner/` header includes.
- Every physical operator (`Filter`, `Projection`, `HashJoin`, `NestedLoopJoin`, `HashAgg`, `Sort`, `Limit`, `IndexScan`, `Values`, `TableFunc`, `LockRows`, `Update`, `Delete`) automatically carries precompiled subplans in its expressions with zero extra `ExecContext` maps or operator constructor changes.
- `BoundSubqueryExpr::Clone()` shares `compiled_plan` in O(1), keeping `const PhysicalPlanNode*` pointer identity intact between `PhysicalPlanNode` (inspected by `EXPLAIN`) and cloned operator expressions (executed at runtime under `EXPLAIN ANALYZE`).

### 2.2 Top-Down Eager Pre-Planning in `Planner::CreatePhysicalPlan`

We extend `Planner::CreatePhysicalPlan` with a source-compatible optional trailing parameter:

```cpp
[[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
CreatePhysicalPlan(
    const LogicalPlanNode& logical, const Catalog* catalog = nullptr,
    uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());
```

`session_detail::BuildPhysicalPlan` forwards `snapshot_read_ts` into both `OptimizeLogicalPlan` and `CreatePhysicalPlan`.

Inside `ResolvePhysicalExpr` (`src/planner/physical_planner.cpp`):
1. When visiting `BoundExprKind::SUBQUERY`:
   - If `sub.is_correlated && sub.subquery != nullptr`:
     1. Run `ResolveSubqueryOuterSlots(sub.subquery.get(), /*target_depth=*/1, input_slots)` to lower every `outer_depth == 1` ref in `sub.subquery` AND every `outer_depth == k` ref in deeper nested subqueries against the current operator's `input_slots`.
     2. Call `sub.ReassignSubqueryId()`.
   - Then, whenever `sub.subquery != nullptr`:
     1. `CreateLogicalPlan(*sub.subquery)`
     2. `OptimizeLogicalPlan(std::move(logical), catalog, snapshot_read_ts)`
     3. `CreatePhysicalPlan(*opt_logical, catalog, snapshot_read_ts)` (recursive: inner subqueries resolve their own `outer_depth == 1` refs against the inner operator's slots while leaving deeper already-resolved refs untouched!)
     4. Store `sub.compiled_plan = std::shared_ptr<const PhysicalPlanNode>(std::move(phys));`
2. `VisitBoundExprMut` continues into `sub.test_expr` (e.g., `(SELECT a FROM t1) IN (SELECT b FROM t2)`), pre-planning any subquery inside `test_expr` as well.
3. All expressions on every node—including `PhysicalIndexScanNode::spec` bounds, `PhysicalLimitNode::{limit, offset}`, `PhysicalTableFuncNode::args`, `PhysicalValuesNode::rows`, `PhysicalUpdateNode::{assignments, where_predicate}`, `PhysicalDeleteNode::where_predicate`, and `PhysicalLockRowsNode::epq_filter_predicate`—go through `ResolvePhysicalExpr`, so **no uncompiled subquery can ever reach execution**.

### 2.3 Clean `execution` Layer (`SubqueryExecutor` & `SubqueryExecCache`)

- Delete `#include "planner/planner.hpp"` from `src/execution/expr/subquery_executor.cpp` (confirming `rg "planner/planner\.hpp" src/execution/` returns zero matches).
- Delete `GetOrCompileSubqueryPlan` from `subquery_executor.cpp` and `compiled_plans` from `SubqueryExecCache` (`src/execution/exec_context.hpp`).
- Keep `SubqueryExecCache::uncorrelated_results` so globally uncorrelated `InitPlan`s still execute at most once per statement.
- In `EvalSubquery`: verify `sub.compiled_plan != nullptr` (else return `SqlState::INTERNAL_ERROR`) and verify `ctx != nullptr && ctx->txn != nullptr && ctx->catalog != nullptr` before running `RunSubqueryPlan(*sub.compiled_plan, &sub_ctx)`.

### 2.4 Exhaustive Physical-Node Expression Traversal Helper

In `src/planner/physical_plan.hpp`, define a single exhaustive (`-Wswitch` checked, no `default:`) template helper:

```cpp
template <typename Fn>
void ForEachPhysicalNodeExpr(const PhysicalPlanNode& node, Fn&& fn,
                             bool include_epq_predicates = false);
```

- Covers all 18 `PhysicalPlanKind` variants (including `IndexScanSpec` bounds, `TableFunc::args`, `Values::rows`, `Filter::predicate`, `Projection::expressions`, `HashJoin::{build_keys, probe_keys, residual_condition}`, `NestedLoopJoin::condition`, `HashAgg::{group_by, aggregates}`, `Sort::order_by`, `Limit::{limit, offset}`, `Update::assignments`, and—when `include_epq_predicates == true`—hidden EPQ re-check predicates on `LockRows`, `Update`, and `Delete`).
- Shared by **both** `Planner::FormatExplain` (`include_epq_predicates = false` so hidden EPQ shadow copies never duplicate visible `Filter` subplans) and `PipelineBuilder` telemetry registration (`include_epq_predicates = true`).

### 2.5 PostgreSQL-Style Nested `EXPLAIN` & `EXPLAIN ANALYZE` with `loops`

**`OperatorTelemetry` (`src/planner/physical_plan.hpp`):**
```cpp
struct OperatorTelemetry {
  const PhysicalPlanNode* plan_node = nullptr;
  uint64_t actual_rows = 0;
  double elapsed_ms = 0.0;
  uint64_t loops = 0;
};
```

**Shared Telemetry Across Nested Subplans (`src/execution/exec_context.hpp`, `pipeline.{hpp,cpp}`, `subquery_executor.cpp`):**
- `ExecContext` carries a non-owning `detail::PipelineTelemetryTable* telemetry = nullptr;` (forward-declared in `exec_context.hpp`).
- Top-level `PipelineBuilder::BuildExecutor(..., collect_telemetry=true, ...)`:
  - Allocates `owned_telemetry` (declared BEFORE `exec_ctx_` and `pipelines_` in `PipelineExecutor` so destruction order is strictly safe), binds `effective_ctx->telemetry = owned_telemetry.get()`, and registers every node in the root plan with `loops = 1` and every node inside nested `compiled_plan` trees with `loops = 0`.
- Nested `RunSubqueryPlan(*sub.compiled_plan, &sub_ctx)`:
  - Propagates `sub_ctx.telemetry = ctx->telemetry`.
  - When `caller_ctx->telemetry != nullptr`, `PipelineBuilder::BuildExecutor` borrows `caller_ctx->telemetry` (instead of allocating a fresh table) and increments `loops += 1` once per invocation on every node in the invoked `sub.compiled_plan` (not recursively into deeper subplans, which increment only when they themselves run).
  - All `Pipeline` stages in the subplan accumulate `actual_rows` and `elapsed_ms` directly into the shared table!

**`EXPLAIN` Formatting (`src/planner/explain.cpp`):**
- Assigns deterministic sequential 1-based IDs (`1, 2, 3, ...`) to every `BoundSubqueryExpr` with `compiled_plan != nullptr` encountered in pre-order across the physical plan tree:
  - `!sub.is_correlated` → `InitPlan N`
  - `sub.is_correlated` → `SubPlan N`
- Inline expression formatting (`FormatBoundExpr`):
  - When `sub.compiled_plan != nullptr` and mapped to `label` (`InitPlan N` / `SubPlan N`):
    - `EXISTS(SubPlan N)` / `EXISTS(InitPlan N)`
    - `<test_expr> IN(SubPlan N)` / `<test_expr> IN(InitPlan N)`
    - `SCALAR(SubPlan N)` / `SCALAR(InitPlan N)`
    - `ARRAY(SubPlan N)` / `ARRAY(InitPlan N)`
  - Preserves fallback `FormatBoundSelectSummary` if `compiled_plan == nullptr` (for unlowered expressions).
- Tree rendering (`AppendPlanLines`):
  - Emits each attached subplan right under its owning operator at `depth + 1`:
    ```text
    Projection (exprs=[id, SCALAR(SubPlan 1)]) (cost=1.20 rows=4) (actual rows=4 time=0.18ms)
      SubPlan 1
        -> Projection (exprs=[v]) (cost=1.01 rows=1) (actual rows=2 time=0.05ms loops=4)
          -> IndexScan on u using PRIMARY (cols=[v], cond=[id = outer#ref_id]) (cost=1.01 rows=1) (actual rows=2 time=0.04ms loops=4)
      -> Sort (order=[id ASC]) (cost=1.10 rows=4) (actual rows=4 time=0.04ms)
        -> SeqScan on t (cols=[id, ref_id]) (cost=1.04 rows=4) (actual rows=4 time=0.02ms)
    ```
  - Top-level nodes keep `(actual rows=X time=Y.YYms)` unchanged for 100% compatibility with existing tests; nested subplan nodes print `(actual rows=X time=Y.YYms loops=N)` when `loops > 0` and `(never executed)` when `loops == 0`.

---

## 3. Verification Strategy

- **Layering Guard**: Verify zero `#include "planner/planner.hpp"` or `Planner::` calls exist anywhere under `src/execution/`.
- **Unit & Integration Tests** (`tests/unit/p1_4_planner_subquery_plan_test.cpp`):
  1. Eager pre-planning across all subquery kinds (`EXISTS`, `IN`, `NOT IN`, `SCALAR`, `ARRAY`), uncorrelated & correlated, including `LIMIT (SELECT ...)`, `WHERE id = (SELECT ...)`, `UPDATE ... SET`, `DELETE ... WHERE`, and `SELECT ... FOR UPDATE` (verifying no duplicate EPQ subplans in `EXPLAIN`).
  2. Multi-level (2-level & grandparent-skipping) correlated subqueries pre-planned top-down with inner PK `IndexScan` visible directly in `EXPLAIN` (no manual inner-plan workaround needed).
  3. `SubqueryExecutor` rejects uncompiled `BoundSubqueryExpr` (`compiled_plan == nullptr`) with `SqlState::INTERNAL_ERROR`.
  4. `EXPLAIN ANALYZE` verifies `InitPlan 1` (`loops=1`), correlated `SubPlan` (`loops=N`, accumulated `actual rows`), 0-row outer table (`(never executed)`), short-circuited `FALSE AND EXISTS(...)` (`(never executed)`), and 2-level nested `loops` counts.
  5. `snapshot_read_ts` consistency passed through `Session` -> `Planner::CreatePhysicalPlan`.
- **PG Wire E2E** (`tests/e2e/test_m4_ecosystem.py`):
  - `EXPLAIN` & `EXPLAIN ANALYZE` over wire confirming `SubPlan` with inner `IndexScan on ... using PRIMARY`, `InitPlan` with `loops=1`, correlated `loops=N`, and `(never executed)` on empty outer table.
- **Full Regression Gate**: 0 warnings under `-Wall -Wextra -Wpedantic`, 100% pass across all unit, integration, `sqllogictest`, and E2E pytest suites.
