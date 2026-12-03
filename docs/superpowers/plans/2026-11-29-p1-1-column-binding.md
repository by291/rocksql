# P1.1 (R1) Stable `ColumnBinding` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace flat positional column indices (`col_idx` / `outer_col_idx`) across `Binder`, `LogicalPlan`, and all 6 `Optimizer` passes with globally unique `ColumnBinding { table_index, column_index }` identifiers, lowering them once to physical `DataChunk` slots in `Planner::CreatePhysicalPlan`.

**Architecture:** We stage the refactor in 5 compilable, test-verified slices: (1) introduce `ColumnBinding`, `AllocateTableIndex()`, dual-mode `BoundColumnRefExpr`/`BoundOuterColRefExpr`, and `TableIndexEnv` alpha-equivalence; (2) dual-write `table_index`/`ColumnBinding`/`outer_col_bindings` in `Binder`; (3) add `LogicalPlanNode::bindings`, `table_index`, `LogicalRowLockTarget`, `CostModel::LogicalColumnStatMap`, and `ColumnBinding` optimizer utilities; (4) cut over all 6 `Optimizer` passes and `Planner::CreatePhysicalPlan::ResolvePhysicalSlots` atomically; (5) remove legacy `col_offset`/`outer_col_indices`/shifting machinery, switch `Binder`/`LogicalPlanner` to pure logical `kInvalidSlot` construction, update binder/optimizer unit tests, and run full CTest + E2E verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-29-p1-1-column-binding-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-p1-1-column-binding-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- `src/execution/` operators and `SubqueryExecutor` runtime model remain untouched.
- Execution-only unit tests constructing physical `BoundColumnRefExpr(uint32_t slot, LogicalType, std::string)` remain backwards-compatible without churn.
- Logical `BoundColumnRefExpr` / `BoundOuterColRefExpr` must default `col_idx` / `outer_col_idx` to `kInvalidSlot = UINT32_MAX` (never silently `0`).
- `Planner::CreatePhysicalPlan` must fail fast with `SqlState::INTERNAL_ERROR` if any `ColumnBinding` cannot be resolved in its input `SlotMap`.
- 100% SQL behavioral compatibility across all existing unit, integration, sqllogictest, and E2E suites.

## Review Focus

1. **Un-lowered logical `ColumnBinding` executed directly**: Passing a logical `BoundColumnRefExpr(ColumnBinding{1, 0}, ...)` directly to `ExpressionExecutor::Evaluate` must fail fast with `INTERNAL_ERROR` (`col_idx == UINT32_MAX`), never reading slot `0` (pinned in Task 1 & Task 5).
2. **Repeated subquery alpha-equivalence vs distinct outer tables**: Queries repeating an identical subquery in `GROUP BY` / `SELECT`, `SELECT DISTINCT ... ORDER BY`, or `SUM((SELECT ...))` across `SELECT`/`HAVING`/`ORDER BY` must match via scoped `TableIndexEnv` alpha-equivalence, while subqueries referencing different outer tables must compare unequal (pinned in Task 1 & Task 2).
3. **Multi-level correlated subquery (`outer_depth == 2`) under join reordering + column pruning**: A 2-level nested correlated subquery referencing a grandparent table while outer tables are reordered and pruned must resolve both `outer_depth == 1` and `outer_depth == 2` `outer_col_idx` accurately during `CreatePhysicalPlan` (pinned in Task 4).
4. **`WHERE FALSE` constant-folding short-circuit under `Projection`/`Join`/`Aggregate`**: Replacing `LogicalFilter(FALSE, child)` with an empty `LogicalValues` must preserve `child->bindings` so parent operators lower cleanly in `CreatePhysicalPlan` without unresolved-binding errors (pinned in Task 4).
5. **`SELECT ... FOR UPDATE` on a keyless (`_rowid`) table with `WHERE`, `ORDER BY`, `LIMIT`, and `READ COMMITTED` EPQ**: Locking `_rowid` must work without `CollectExpandedFromMapping`, preserve `pk_col_bindings` across pruning, and rebuild `epq_base_col_map` + full-table `epq_filter_predicate` cleanly in `CreatePhysicalPlan` (pinned in Task 4 & Task 5).

---

### Task 1: `ColumnBinding` Primitive, Expression IR & Alpha-Equivalence

**Files:**
- Modify: `src/binder/bound_expr.hpp`
- Modify: `src/binder/bound_expr_visitor.hpp`
- Modify: `src/binder/bound_expr_utils.cpp`
- Create: `tests/unit/column_binding_test.cpp`
- Modify: `CMakeLists.txt` (add `tests/unit/column_binding_test.cpp` to `rocksql_unit_tests`)

**Interfaces:**
- Consumes: existing `BoundExpr`, `BoundColumnRefExpr`, `BoundOuterColRefExpr`, `BoundSubqueryExpr`, `BoundExprEquals`, `BoundTableRefEquals`, `BoundSelectEquals`, `ExpressionExecutor::Evaluate`.
- Produces:
  - `struct ColumnBinding { uint64_t table_index; uint32_t column_index; bool IsValid() const noexcept; operator==; operator<=>; }` + `std::hash<rocksql::ColumnBinding>` in `src/binder/bound_expr.hpp`.
  - `[[nodiscard]] uint64_t AllocateTableIndex() noexcept;` declared in `src/binder/bound_expr.hpp`, defined in `src/binder/bound_expr_utils.cpp`.
  - `BoundColumnRefExpr::kInvalidSlot = UINT32_MAX`, `ColumnBinding binding`, logical ctor `(ColumnBinding, LogicalType, std::string)`, physical ctor `(uint32_t, LogicalType, std::string)`, lowered ctor `(ColumnBinding, uint32_t, LogicalType, std::string)`.
  - `BoundOuterColRefExpr::kInvalidSlot = UINT32_MAX`, `ColumnBinding binding`, logical ctor `(uint32_t depth, ColumnBinding, LogicalType, std::string)`, physical ctor `(uint32_t depth, uint32_t, LogicalType, std::string)`, lowered ctor `(uint32_t depth, ColumnBinding, uint32_t, LogicalType, std::string)`.
  - `BoundSubqueryExpr::outer_col_bindings` (`std::vector<ColumnBinding>`), alongside legacy `outer_col_indices` during Tasks 1–4.
  - `void CollectSelectOuterBindings(const BoundSelect& sel, uint32_t target_depth, std::set<ColumnBinding>* out_bindings, bool* out_any_outer_ref);` in `src/binder/bound_expr_visitor.hpp` / `bound_expr_utils.cpp`.
  - Scoped `TableIndexEnv` alpha-equivalence inside `BoundExprEquals`, `BoundTableRefEquals`, `BoundSelectEquals`.

- [ ] **Step 1: Register `tests/unit/column_binding_test.cpp` in `CMakeLists.txt` and write failing unit tests**

Create `tests/unit/column_binding_test.cpp` with `ColumnBindingTest`:
- `AllocatorAndHash`: two `AllocateTableIndex()` calls return distinct values `>= 1`; `ColumnBinding` ordering, equality, `IsValid()`, and `std::unordered_set<ColumnBinding>` insertion work.
- `LogicalRefFailsFastInExpressionExecutor` *(Review Focus #1)*: construct `BoundColumnRefExpr(ColumnBinding{10, 0}, LogicalType{TypeId::INT4}, "a")`, verify `ref.col_idx == BoundColumnRefExpr::kInvalidSlot`, and verify `ExpressionExecutor::Evaluate(ref, chunk, &out)` on a 1-column `DataChunk` returns `!status.ok()` with `SqlState::INTERNAL_ERROR`.
- `BoundExprEqualsBindingAndAlphaEquivalence` *(Review Focus #2)*:
  - Free refs `(10, 0)` vs `(10, 0)` → `true`; `(10, 0)` vs `(11, 0)` → `false`; logical `(10, 0)` vs physical-only `0` → `false`.
  - Two `BoundOuterColRefExpr` with same depth & binding → `true`; different depth → `false`.
  - `Clone()` preserves both `binding` and `col_idx` / `outer_col_idx`.

- [ ] **Step 2: Run build to verify tests fail before implementation**

Run: `cmake --build build --target rocksql_unit_tests -j`
Expected: FAIL to compile (`ColumnBinding`, `AllocateTableIndex`, `kInvalidSlot` not yet defined).

- [ ] **Step 3: Implement `ColumnBinding`, `AllocateTableIndex()`, expression IR updates, and `TableIndexEnv` alpha-equivalence**

- In `src/binder/bound_expr.hpp`:
  - Define `struct ColumnBinding`, `uint64_t AllocateTableIndex() noexcept;`, and `std::hash<rocksql::ColumnBinding>`.
  - Update `BoundColumnRefExpr` and `BoundOuterColRefExpr` with `kInvalidSlot`, `ColumnBinding binding`, all three constructors, and updated `Clone()`.
  - Add `std::vector<ColumnBinding> outer_col_bindings` to `BoundSubqueryExpr` (and optional parameter / member preserved by `Clone()`).
- In `src/binder/bound_expr_visitor.hpp`:
  - Declare `CollectSelectOuterBindings(const BoundSelect&, uint32_t, std::set<ColumnBinding>*, bool*)`.
- In `src/binder/bound_expr_utils.cpp`:
  - Implement `AllocateTableIndex()` (`static std::atomic<uint64_t> next_id{1}`).
  - Implement `CollectSelectOuterBindings`.
  - Implement internal `TableIndexEnv` (`unordered_map<uint64_t, uint64_t> a_to_b, b_to_a`) threaded through `BoundExprEqualsImpl`, `BoundTableRefEqualsImpl`, and `BoundSelectEqualsImpl`:
    - Compare free `ColumnBinding`s literally; compare inner-bound `table_index`es via the scoped bijection (ready for Task 2 when `BoundTableRef` carries `table_index`).
    - When neither side has `binding.IsValid()`, fall back to comparing `col_idx` / `outer_col_idx`.

- [ ] **Step 4: Build and run unit tests**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="ColumnBindingTest.*:FunctionRegistryTest.*"`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/binder/bound_expr.hpp src/binder/bound_expr_visitor.hpp src/binder/bound_expr_utils.cpp tests/unit/column_binding_test.cpp
git commit -m "feat(binder): add ColumnBinding primitive, AllocateTableIndex, and alpha-equivalent equality"
```

---

### Task 2: Binder Dual-Write Migration (`table_index`, `ColumnBinding`, `outer_col_bindings`)

**Files:**
- Modify: `src/binder/bound_stmt.hpp`
- Modify: `src/binder/binder_internal.hpp`
- Modify: `src/binder/binder.cpp`
- Modify: `src/binder/bind_expr.cpp`
- Modify: `src/binder/bind_select.cpp`
- Modify: `src/binder/bound_expr_utils.cpp` (register `table_index` / `output_table_index` in `TableIndexEnv` and clone them)
- Modify: `tests/unit/column_binding_test.cpp`

**Interfaces:**
- Consumes: `ColumnBinding`, `AllocateTableIndex()`, lowered constructors on `BoundColumnRefExpr`/`BoundOuterColRefExpr`, `CollectSelectOuterBindings` from Task 1.
- Produces:
  - `uint64_t table_index` on `BoundBaseTableRef`, `BoundVirtualTableRef`, `BoundSubqueryTableRef`, `BoundTableFuncRef`, `BoundRowLockTarget`, `BoundUpdate`, `BoundDelete`.
  - `uint64_t output_table_index` on `BoundSelect` (populated for `UNION`/`UNION ALL` and standalone `VALUES`).
  - `TableBinding::table_index` in `binder_internal.hpp`.
  - Every `BoundColumnRefExpr`, `BoundOuterColRefExpr`, and `BoundSubqueryExpr` produced by `Binder::Bind` / `Binder::BindWithParams` has valid `binding` / `outer_col_bindings` populated (dual-writing legacy `col_offset`/`col_idx`/`outer_col_indices` during Tasks 2–4 so downstream code stays green).

- [ ] **Step 1: Add failing Binder tests to `tests/unit/column_binding_test.cpp`**

Add tests covering:
- `BinderAssignsUniqueTableIndicesAndBindings`: bind `SELECT a.id, b.val FROM t a JOIN t b ON a.id = b.id`, verify `a.table_index != b.table_index`, both valid (`>= 1`), and `select_list` / `JOIN ON` refs carry exact `ColumnBinding{a.table_index, 0}` and `ColumnBinding{b.table_index, 1}`.
- `BinderSelfJoinedCteGetsDistinctTableIndices`: bind `WITH c AS (SELECT id FROM t) SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id`, verify `c1` and `c2` (and their inner `t` refs) all have distinct `table_index`es.
- `BinderUnionValuesAndDmlAssignTableIndices`: verify `UNION`, standalone `VALUES (...) ORDER BY 1`, `UPDATE`, `DELETE`, and `SELECT ... FOR UPDATE` populate `output_table_index` / `table_index` and matching `ColumnBinding`s.
- `BinderCorrelatedSubqueryOuterBindings`: bind 2-level correlated query, verify `BoundOuterColRefExpr::binding` matches ancestor `table_index` and `BoundSubqueryExpr::outer_col_bindings` contains exact depth-1 bindings.
- `BinderRepeatedSubqueryAlphaEquivalence` *(Review Focus #2)*:
  - `SELECT (SELECT u.v FROM u WHERE u.id = t.id), COUNT(*) FROM t GROUP BY (SELECT u.v FROM u WHERE u.id = t.id)` binds cleanly (`ok() == true`).
  - `SELECT DISTINCT (SELECT MAX(v) FROM u) FROM t ORDER BY (SELECT MAX(v) FROM u)` binds cleanly.
  - `SELECT (SELECT u.v FROM u WHERE u.id = t1.id), COUNT(*) FROM t t1 JOIN t t2 ON t1.id = t2.id GROUP BY (SELECT u.v FROM u WHERE u.id = t2.id)` FAILS with `SqlState::GROUPING_ERROR` (`42803`) because free outer bindings `t1.id != t2.id`.

- [ ] **Step 2: Build and run tests to verify failure**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="ColumnBindingTest.*"`
Expected: FAIL (compile error on missing `table_index` / `output_table_index` fields).

- [ ] **Step 3: Implement Binder dual-write and `TableIndexEnv` pairing**

- `src/binder/bound_stmt.hpp`: add `uint64_t table_index = ColumnBinding::kInvalidTableIndex;` to `BoundBaseTableRef`, `BoundVirtualTableRef`, `BoundSubqueryTableRef`, `BoundTableFuncRef`, `BoundRowLockTarget`, `BoundUpdate`, `BoundDelete`, and `uint64_t output_table_index = ColumnBinding::kInvalidTableIndex;` to `BoundSelect`.
- `src/binder/binder_internal.hpp`: add `uint64_t table_index` to `TableBinding`.
- `src/binder/binder.cpp`:
  - `AddRelationBinding`: construct `BoundColumnRefExpr(ColumnBinding{binding.table_index, i}, binding.col_offset + i, col.type, col.name)`.
  - `BindUpdate` / `BindDelete`: allocate `table_index = AllocateTableIndex()`, pass to `TableBinding`, store on `BoundUpdate::table_index` / `BoundDelete::table_index`.
- `src/binder/bind_expr.cpp`:
  - `BindColumnRef` (qualified & unqualified & outer lookup): construct `BoundColumnRefExpr(ColumnBinding{tb.table_index, col_idx}, tb.col_offset + col_idx, ...)` and `BoundOuterColRefExpr(depth, ref.binding, ref.col_idx, ...)`.
  - `LiftExprForOuterDepth`: preserve `ref.binding` into `BoundOuterColRefExpr`.
  - `BindSubqueryExpr`: populate both `outer_col_bindings` (via `CollectSelectOuterBindings`) and legacy `outer_col_indices`.
- `src/binder/bind_select.cpp`:
  - Allocate `table_index = AllocateTableIndex()` in `BindCatalogOrVirtualTable`, `BindSubqueryRelation`, `BindTableFuncRelation`, and store on both `TableBinding` and `Bound*TableRef`.
  - `BindUnionSelect` & `BindValuesSelect`: allocate `bound->output_table_index = AllocateTableIndex()`, construct `select_list` and `ORDER BY` `BoundColumnRefExpr`s with `ColumnBinding{bound->output_table_index, i}`.
  - `BindLockingClauses`: populate `BoundRowLockTarget::table_index = binding->table_index`.
  - `ValidateGroupedExpr`: when constructing `as_local` from `BoundOuterColRefExpr`, pass `(oref.binding, oref.outer_col_idx, ...)`.
- `src/binder/bound_expr_utils.cpp`:
  - Update `CloneBoundTableRef` / `CloneBoundSelect` to copy `table_index` / `output_table_index`.
  - Update `BoundTableRefEqualsImpl` / `BoundSelectEqualsImpl` to pair inner `table_index` / `output_table_index` in `TableIndexEnv` and check `BoundRowLockTarget::table_index` via `TableIndexEnv`.

- [ ] **Step 4: Build and run full C++ unit + integration + SLT tests**

Run: `cmake --build build -j && ctest --test-dir build -LE e2e --output-on-failure`
Expected: PASS (100% of existing + new `ColumnBindingTest` tests green).

- [ ] **Step 5: Commit**

```bash
git add src/binder/bound_stmt.hpp src/binder/binder_internal.hpp src/binder/binder.cpp src/binder/bind_expr.cpp src/binder/bind_select.cpp src/binder/bound_expr_utils.cpp tests/unit/column_binding_test.cpp
git commit -m "feat(binder): emit stable table_index and ColumnBinding across all bound IR"
```

---

### Task 3: `LogicalPlanNode::bindings`, `LogicalPlanner` Propagation, `CostModel` & Optimizer Helpers

**Files:**
- Modify: `src/planner/logical_plan.hpp`
- Modify: `src/planner/logical_planner.cpp`
- Modify: `src/optimizer/optimizer.hpp`
- Modify: `src/optimizer/optimizer_internal.hpp`
- Modify: `src/optimizer/predicate_pushdown.cpp` (add `ColumnBinding`-keyed `SubstituteColumnBindings` alongside existing helper)
- Modify: `src/optimizer/optimizer.cpp` or `src/optimizer/constant_folding.cpp` (add `CollectReferencedBindings`)
- Modify: `src/optimizer/cost_model.hpp`
- Modify: `src/optimizer/cost_model.cpp`
- Modify: `tests/unit/column_binding_test.cpp`

**Interfaces:**
- Consumes: `Bound*TableRef::table_index`, `BoundSelect::output_table_index`, `BoundUpdate/Delete::table_index`, `BoundRowLockTarget::table_index`, `ColumnBinding` from Tasks 1–2.
- Produces:
  - `LogicalPlanNode::bindings` (`std::vector<ColumnBinding>`, always `bindings.size() == schema.size()`).
  - `uint64_t table_index` on `LogicalGet`, `LogicalVirtualScan`, `LogicalIndexScan`, `LogicalTableFunc`, `LogicalValues`, `LogicalUnion`, `LogicalSubquery`, `LogicalAggregate`, `LogicalProjection`.
  - `LogicalRowLockTarget { std::shared_ptr<const TableCatalogEntry> table; std::vector<ColumnBinding> pk_col_bindings; RowLockMode mode; LockWaitPolicy wait_policy; }` and `uint64_t epq_base_table_index` on `LogicalLockRows` (keeping legacy `targets` / `epq_base_col_map` temporarily until Task 4 cutover).
  - `void CollectReferencedBindings(const BoundExpr* expr, std::unordered_set<ColumnBinding>* out_bindings);` in `src/optimizer/optimizer.hpp`.
  - `std::unique_ptr<BoundExpr> SubstituteColumnBindings(std::unique_ptr<BoundExpr> expr, const std::unordered_map<ColumnBinding, const BoundExpr*>& mapping);` in `src/optimizer/optimizer_internal.hpp`.
  - `using LogicalColumnStatMap = std::unordered_map<ColumnBinding, ColumnStatSource>;` and `CostModel::ResolveLogicalColumnStatMap` / `CostModel::EstimateLogicalSelectivity` / `CostModel::EstimateLogicalAndConjunctsSelectivity` / `CostModel::EstimateLogicalJoinStep` in `src/optimizer/cost_model.hpp`.

- [ ] **Step 1: Add failing tests for `LogicalPlanNode::bindings` & `CostModel` logical stat lookup to `tests/unit/column_binding_test.cpp`**

Add tests verifying:
- `LogicalPlanBindingsInvariant`: for `SELECT`, multi-table `JOIN`, `GROUP BY + HAVING + ORDER BY` (including hidden `__sort_k` + strip projection), `UNION`, `VALUES`, derived subquery/CTE, `FOR UPDATE` (including keyless `_rowid`), `UPDATE`, and `DELETE`, recursively assert `node->bindings.size() == node->schema.size()`, every `ColumnBinding::IsValid()`, and every `BoundColumnRefExpr` in `LogicalFilter`/`LogicalProjection`/`LogicalAggregate`/`LogicalSort`/`LogicalJoin` exists in its child's `bindings` (or `left->bindings ∪ right->bindings` for `LogicalJoin`).
- `CostModelLogicalBindingSelectivity`: verify `CostModel::ResolveLogicalColumnStatMap` and `CostModel::EstimateLogicalSelectivity` match stats by `ColumnBinding` regardless of column order.

- [ ] **Step 2: Build and run tests to verify failure**

Run: `cmake --build build --target rocksql_unit_tests -j`
Expected: FAIL (missing `LogicalPlanNode::bindings`, `CollectReferencedBindings`, `ResolveLogicalColumnStatMap`).

- [ ] **Step 3: Implement `LogicalPlanNode::bindings`, `LogicalPlanner` binding propagation, `CostModel` binding lookup, and Optimizer helpers**

- `src/planner/logical_plan.hpp`:
  - Add `std::vector<ColumnBinding> bindings;` to `LogicalPlanNode` and `uint64_t table_index` to binding-producing logical nodes (`GET`, `VIRTUAL_SCAN`, `INDEX_SCAN`, `TABLE_FUNC`, `VALUES`, `UNION`, `SUBQUERY`, `AGGREGATE`, `PROJECTION`), computing `bindings` automatically in constructors (with optional explicit `bindings` parameter on `LogicalValues` for `WHERE FALSE` preservation).
  - Add `LogicalRowLockTarget` (`pk_col_bindings`) + `epq_base_table_index` to `LogicalLockRows`.
  - `LogicalJoin::JoinOutputBindings(jt, lhs, rhs)` mirrors `JoinOutputSchema`.
- `src/planner/logical_planner.cpp`:
  - Pass `table_index` from `Bound*TableRef` / `BoundUpdate` / `BoundDelete` / `BoundSelect::output_table_index` into leaf/union/values/subquery logical nodes.
  - Allocate `AllocateTableIndex()` for `LogicalAggregate`, `LogicalProjection` (main, strip, union-cast), and table-less empty `LogicalValues`.
  - Update `RewriteAggOutputRefs`, `RewriteAggSubqueryExprInPlace`, `RewriteExprOnProjection`, `ResolveOrderByOnProjection`, `BuildUnionPlan` branch casts, and strip projection to emit valid `ColumnBinding`s (dual-writing `col_idx` temporarily until Task 5).
  - Populate `LogicalLockRows::logical_targets` (`pk_col_bindings` using `ColumnBinding{rt.table_index, pk_col_idx}`) and `epq_base_table_index`.
- `src/optimizer/optimizer.hpp` / `optimizer_internal.hpp` / `predicate_pushdown.cpp`:
  - Implement `CollectReferencedBindings` and `SubstituteColumnBindings` (handling both local `BoundColumnRefExpr` and depth-1 `BoundOuterColRefExpr` inside correlated subqueries, plus depth shifting when substituting expressions).
- `src/optimizer/cost_model.hpp` / `cost_model.cpp`:
  - Add `LogicalColumnStatMap`, `ResolveLogicalColumnStatMap`, `EstimateLogicalSelectivity`, `EstimateLogicalAndConjunctsSelectivity`, and `EstimateLogicalJoinStep` sharing the core range/equality selectivity math with physical estimation.

- [ ] **Step 4: Build and run full C++ unit + integration + SLT tests**

Run: `cmake --build build -j && ctest --test-dir build -LE e2e --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/planner/logical_plan.hpp src/planner/logical_planner.cpp src/optimizer/optimizer.hpp src/optimizer/optimizer_internal.hpp src/optimizer/predicate_pushdown.cpp src/optimizer/cost_model.hpp src/optimizer/cost_model.cpp tests/unit/column_binding_test.cpp
git commit -m "feat(planner): populate LogicalPlanNode ColumnBindings and logical CostModel lookup"
```

---

### Task 4: Optimizer Passes 1–6 & `PhysicalPlanner::ResolvePhysicalSlots` Cutover

**Files:**
- Modify: `src/optimizer/constant_folding.cpp`
- Modify: `src/optimizer/subquery_decorrelate.cpp`
- Modify: `src/optimizer/predicate_pushdown.cpp`
- Modify: `src/optimizer/join_order.cpp`
- Modify: `src/optimizer/index_selection.cpp`
- Modify: `src/optimizer/column_pruning.cpp`
- Modify: `src/optimizer/cost_model.cpp` (switch `EstimateLogicalPlan` to use `LogicalColumnStatMap`)
- Modify: `src/planner/physical_planner.cpp`
- Modify: `tests/unit/column_binding_test.cpp`

**Interfaces:**
- Consumes: `LogicalPlanNode::bindings`, `table_index`, `LogicalRowLockTarget`, `CollectReferencedBindings`, `SubstituteColumnBindings`, `CostModel::ResolveLogicalColumnStatMap` from Task 3.
- Produces:
  - All 6 optimizer passes operate purely on `ColumnBinding` with zero `ShiftColumnIndices` / `RemapColumnIndices` / `EncodeLeafSlotCoords` / `old_to_new` permutations.
  - `Planner::CreatePhysicalPlan` performs strict bottom-up `ResolvePhysicalSlots` converting every `BoundColumnRefExpr::binding → col_idx`, every correlated `BoundOuterColRefExpr::binding → outer_col_idx` recursively by `target_depth`, `LogicalRowLockTarget::pk_col_bindings → RowLockPlanTarget::pk_col_positions`, and `epq_base_table_index → epq_base_col_map` + full-table `epq_filter_predicate`.
  - Fail-fast `SqlState::INTERNAL_ERROR` from `CreatePhysicalPlan` on any dangling `ColumnBinding`.

- [ ] **Step 1: Add failing end-to-end optimizer + physical lowering tests to `tests/unit/column_binding_test.cpp`**

Add tests covering:
- `PhysicalPlanFailsFastOnUnresolvedBinding`: hand-build `LogicalFilter(BoundColumnRefExpr(ColumnBinding{9999, 0}, INT4), LogicalGet(t))`, verify `Planner::CreatePhysicalPlan` returns `!ok()` with `SqlState::INTERNAL_ERROR`.
- `WhereFalseShortCircuitPreservesBindings` *(Review Focus #4)*: plan + optimize + lower `SELECT a + 1 FROM t WHERE FALSE` and `SELECT t1.a FROM t t1 JOIN t t2 ON t1.id = t2.id WHERE FALSE`, verify `CreatePhysicalPlan` succeeds and execution returns 0 rows.
- `MultiLevelCorrelatedSubqueryWithJoinReorderAndPruning` *(Review Focus #3)*: run 3-table outer join (with stats triggering reorder + unused columns pruned) containing a 2-level correlated scalar/EXISTS subquery referencing the grandparent outer table (`outer_depth == 2`) AND immediate parent (`outer_depth == 1`); verify `OptimizeLogicalPlan` + `CreatePhysicalPlan` + execution return exact expected rows.
- `KeylessForUpdateOrderByLimitAndEpq` *(Review Focus #5)*: run `SELECT val FROM keyless_t WHERE val > 1 ORDER BY val LIMIT 1 FOR UPDATE`, verify `LogicalLockRows` has `_rowid` binding in `pk_col_bindings`, column pruning keeps `_rowid` + `val`, and `CreatePhysicalPlan` produces valid `pk_col_positions` and `epq_base_col_map`.

- [ ] **Step 2: Build and run targeted test to confirm `PhysicalPlanFailsFastOnUnresolvedBinding` fails before cutover**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="ColumnBindingTest.PhysicalPlanFailsFastOnUnresolvedBinding"`
Expected: FAIL (before cutover, `CreatePhysicalPlan` does not yet validate/resolve `ColumnBinding`s).

- [ ] **Step 3: Migrate Optimizer Passes 1–6 and `CostModel::EstimateLogicalPlan` to `ColumnBinding`**

- `constant_folding.cpp`: preserve `child->bindings` when short-circuiting `LogicalFilter(FALSE, child)` to empty `LogicalValues`; keep `node->bindings` synced on simplified nodes.
- `subquery_decorrelate.cpp`:
  - Uncorrelated `IN`: reference `BoundColumnRefExpr(inner_plan->bindings[0], ...)` with zero shifting.
  - Correlated `EXISTS` / `NOT EXISTS`: convert `BoundOuterColRefExpr(depth=1, B)` directly to `BoundColumnRefExpr(B)` with zero shifting.
- `predicate_pushdown.cpp`:
  - Across `LogicalJoin`: classify conjuncts by set membership in `left->bindings` vs `right->bindings`; push right-only conjuncts directly without `ShiftColumnIndices`.
  - Across `LogicalProjection`: build `unordered_map<ColumnBinding, const BoundExpr*>` and call `SubstituteColumnBindings`.
  - Across `LogicalSubquery`: map `sub.bindings[i] → child->bindings[i]` via `SubstituteColumnBindings`.
- `join_order.cpp`:
  - Delete `LeafSlotMapping`, `EncodeLeafSlotCoords`, `DecodeAndMaterializeEdgeExpr`, `IdentityPerm`, `ReorderResult::old_to_new`, and all parent remapping.
  - Map `ColumnBinding → leaf_id` using `unordered_map<ColumnBinding, size_t>`, check `IsEquiJoinEdge` via `touched_leaves`, run Subset DP / Greedy with `CostModel::EstimateLogicalJoinStep`, reconstruct `LogicalJoin` tree directly.
- `index_selection.cpp`:
  - `TryExtractColComparison`: match `col_ref->binding.table_index == get.table_index` and read `table_col_idx = col_ref->binding.column_index`.
  - Track `parent_needed_bindings` (`std::unordered_set<ColumnBinding>`) top-down; create `LogicalIndexScan` with `get.table_index` and identical `get.bindings`.
- `column_pruning.cpp`:
  - Rewrite `PruneSubtree` to return `void` and accept `const std::unordered_set<ColumnBinding>& needed`.
  - Compact `LogicalGet`, `LogicalVirtualScan`, `LogicalIndexScan`, and `LogicalSubquery(LogicalProjection)` directly by `bindings` membership, and sync `schema` + `bindings` on pass-through nodes (`FILTER`, `SORT`, `LIMIT`, `DISTINCT`, `LOCK_ROWS`, `JOIN`) after recursing.
  - In `LogicalLockRows`, add `pk_col_bindings` to `needed` (no position remapping!).
- `cost_model.cpp`: update `EstimateLogicalPlan` to use `ResolveLogicalColumnStatMap` and `EstimateLogical*` helpers.

- [ ] **Step 4: Implement `ResolvePhysicalSlots` in `src/planner/physical_planner.cpp`**

- Build `SlotMap = std::unordered_map<ColumnBinding, uint32_t>` from each logical operator's input `bindings` (`child->bindings`, or `left->bindings || right->bindings` for joins).
- Implement `ResolvePhysicalExpr(BoundExpr* expr, const SlotMap& input_slots)` resolving:
  - `BoundColumnRefExpr`: require `binding.IsValid()`, lookup in `input_slots` → set `col_idx` (return `INTERNAL_ERROR` if missing).
  - `BoundSubqueryExpr`: resolve `test_expr` against `input_slots`, and if `is_correlated && subquery != nullptr`, recursively walk `subquery` resolving `BoundOuterColRefExpr` at `outer_depth == target_depth` against `input_slots` → set `outer_col_idx` (leaving `outer_depth > target_depth` untouched!).
- Update `LowerJoinNode` to partition equi-keys by `left_binding_set` / `right_binding_set`, resolve `build_keys` against `build_logical->bindings`, `probe_keys` against `probe_logical->bindings`, and `residual_condition` against `logical_left->bindings || logical_right->bindings`.
- Update `LOCK_ROWS` lowering to resolve `logical_targets[k].pk_col_bindings` against `child->bindings` into `RowLockPlanTarget::pk_col_positions`, build `epq_base_col_map` from `(i, child->bindings[i].column_index)` where `child->bindings[i].table_index == lr.epq_base_table_index`, and resolve `epq_filter_predicate` against full-table `SlotMap` (`{epq_base_table_index, c} → c`).
- Update `UPDATE` and `DELETE` lowering to resolve `assignments` and `where_predicate` against `child->bindings`.

- [ ] **Step 5: Build and run all unit + integration + SLT tests**

Run: `cmake --build build -j && ctest --test-dir build -LE e2e --output-on-failure`
Expected: PASS (100% of unit, integration, and sqllogictest suites green).

- [ ] **Step 6: Commit**

```bash
git add src/optimizer/ src/planner/physical_planner.cpp tests/unit/column_binding_test.cpp
git commit -m "refactor(optimizer,planner): cut over Optimizer passes and CreatePhysicalPlan to ColumnBinding"
```

---

### Task 5: Remove Legacy Positional Machinery, Enforce Pure Logical `kInvalidSlot`, Update Tests & Full Verification

**Files:**
- Modify: `src/binder/bound_expr.hpp` (remove `BoundSubqueryExpr::outer_col_indices`)
- Modify: `src/binder/bound_stmt.hpp` (remove `col_offset` from `Bound*TableRef` & `BoundRowLockTarget`)
- Modify: `src/binder/binder_internal.hpp` (remove `TableBinding::col_offset` & `BindContext::total_user_cols`)
- Modify: `src/binder/binder.cpp`, `src/binder/bind_expr.cpp`, `src/binder/bind_select.cpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/bound_expr_visitor.hpp` (remove dual-write; construct pure logical `BoundColumnRefExpr(ColumnBinding)` / `BoundOuterColRefExpr(depth, ColumnBinding)` with `kInvalidSlot`)
- Modify: `src/planner/logical_plan.hpp` (remove legacy `targets` / `epq_base_col_map` from `LogicalLockRows`)
- Modify: `src/planner/logical_planner.cpp` (delete `CollectExpandedFromMapping`, `MinBaseColOffset`, and dual-write `col_idx`; construct pure logical `BoundColumnRefExpr(ColumnBinding)`)
- Modify: `src/optimizer/optimizer.hpp`, `src/optimizer/optimizer_internal.hpp`, `src/optimizer/constant_folding.cpp`, `src/optimizer/predicate_pushdown.cpp` (delete `ShiftColumnIndices`, `RemapColumnIndices`, `RewriteColumnIndices`, `RewriteSelectOuterColRefs`, `CollectReferencedColumns`, old vector `SubstituteColumnRefs`)
- Modify: `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model.cpp` (remove unused legacy flat-vector logical stat helpers if superseded)
- Modify: `tests/unit/m3_parser_binder_test.cpp` (assert on `binding.column_index` / `binding.table_index` instead of `col_idx` on Binder output)
- Modify: `tests/unit/binder_planner_test.cpp`, `tests/unit/m3_optimizer_test.cpp` (assert `ColumnBinding` on logical plans, `col_idx` on physical plans)
- Modify: `tests/unit/column_binding_test.cpp` (add assertion that `Binder::Bind` and `OptimizeLogicalPlan` emit `col_idx == kInvalidSlot` on every `BoundColumnRefExpr` and `outer_col_idx == kInvalidSlot` on every `BoundOuterColRefExpr`)
- Modify: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 1 Item 1 `[x]`)

**Interfaces:**
- Consumes: Task 4's pure `ColumnBinding` optimizer & `ResolvePhysicalSlots`.
- Produces: Clean final IR with zero dead positional fields/helpers; logical expressions strictly carry `kInvalidSlot` until `CreatePhysicalPlan`.

- [ ] **Step 1: Add failing test asserting logical IR strictly carries `kInvalidSlot` before `CreatePhysicalPlan`**

In `tests/unit/column_binding_test.cpp`, add `LogicalIrStrictlyLeavesPhysicalSlotsUnset`:
- Bind and optimize a query with joins, aggregates, correlated subqueries, and `FOR UPDATE`; walk every `BoundExpr` in `BoundSelect` and optimized `LogicalPlanNode` and assert `ref.binding.IsValid() && ref.col_idx == BoundColumnRefExpr::kInvalidSlot` and `oref.binding.IsValid() && oref.outer_col_idx == BoundOuterColRefExpr::kInvalidSlot`.
- Then run `CreatePhysicalPlan` and assert every `BoundColumnRefExpr` / `BoundOuterColRefExpr` in the physical plan has `col_idx != kInvalidSlot` / `outer_col_idx != kInvalidSlot`.

- [ ] **Step 2: Run test to verify it fails while dual-write is still active**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="ColumnBindingTest.LogicalIrStrictlyLeavesPhysicalSlotsUnset"`
Expected: FAIL (because Tasks 2–3 dual-write still populates `col_idx`).

- [ ] **Step 3: Remove legacy fields, dead helpers, and dual-write across `binder/`, `planner/`, `optimizer/`**

- Remove `outer_col_indices` from `BoundSubqueryExpr` and `CollectSelectOuterRefs` (keeping `CollectSelectOuterBindings`).
- Remove `col_offset` from `BoundBaseTableRef`, `BoundVirtualTableRef`, `BoundSubqueryTableRef`, `BoundTableFuncRef`, `BoundRowLockTarget`, `TableBinding`, and `total_user_cols` from `BindContext`.
- Switch all Binder & LogicalPlanner `BoundColumnRefExpr` / `BoundOuterColRefExpr` construction to pure logical constructors (`col_idx = kInvalidSlot`, `outer_col_idx = kInvalidSlot`).
- Delete `CollectExpandedFromMapping`, `MinBaseColOffset`, `ShiftColumnIndices`, `RemapColumnIndices`, `RewriteColumnIndices`, `RewriteSelectOuterColRefs`, `CollectReferencedColumns`, and legacy `LogicalLockRows::targets` / `epq_base_col_map`.
- Update `tests/unit/m3_parser_binder_test.cpp`, `tests/unit/binder_planner_test.cpp`, and `tests/unit/m3_optimizer_test.cpp` to check `binding` on Binder/LogicalPlan IR and `col_idx` on PhysicalPlan IR.

- [ ] **Step 4: Run full verification suite (C++ Unit + Integration + SLT + E2E pytest)**

Run:
1. `cmake --build build -j`
2. `ctest --test-dir build -LE e2e --output-on-failure`
3. `ctest --test-dir build -L e2e --output-on-failure` (requires `BypassSandbox: true` for local TCP bind)

Expected: 100% PASS across all tiers with zero compiler warnings.

- [ ] **Step 5: Check off Phase 1 Item 1 in roadmap and commit**

Update `[ ] **R1**` → `[x] **R1**` in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` and commit:

```bash
git add src/ tests/ docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md
git commit -m "refactor(sql): remove legacy positional column remapping and enforce ColumnBinding invariants"
```
