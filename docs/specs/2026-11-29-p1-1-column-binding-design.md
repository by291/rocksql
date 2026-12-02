# P1.1 (R1) Design: Stable `ColumnBinding` Across Binder, LogicalPlan & Optimizer

- **Date**: 2026-11-29
- **Status**: Approved
- **Roadmap Reference**: Phase 1, Item 1 (`R1`) in [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md)

---

## 1. Intent & Why

Today, RockSQL identifies columns throughout `Binder`, `LogicalPlanNode`, and all 6 `Optimizer` passes using **0-based flat positional offsets** (`BoundColumnRefExpr::col_idx` and `BoundOuterColRefExpr::outer_col_idx`). Whenever any planner or optimizer step changes the width or ordering of a schema, it must manually rewrite and shift column indices across every parent operator and every nested correlated subquery:

- `logical_planner.cpp` runs `CollectExpandedFromMapping` and `RemapColumnIndices` whenever `FOR UPDATE` adds a hidden `_rowid` column, and runs `MinBaseColOffset` + `ShiftColumnIndices` to localize right-nested `JOIN ON` predicates.
- `predicate_pushdown.cpp` shifts right-side `col_idx` by `-left_cols` across joins and rewrites `outer_col_idx` inside subqueries.
- `join_order.cpp` encodes `(leaf_id << 16) | local_col` before DP/greedy reordering, decodes after reconstruction, and returns an `old_to_new` permutation upward to remap every ancestor expression and correlated subquery.
- `column_pruning.cpp` returns an `old_to_new` permutation from every subtree and remaps every parent predicate, join condition, projection, aggregate, sort, and `LockRows` target.

This positional coupling is already fragile and will become unsustainable as we add parameterized index scans (P1.2), pre-planned subqueries (P1.4), `RETURNING`, window functions, generic subquery decorrelation, CTE sharing, and physical-property optimization.

**Goal**: Replace positional column indices in the logical compilation pipeline (`Binder → LogicalPlanner → Optimizer`) with globally unique, position-independent **`ColumnBinding { table_index, column_index }`** identifiers, and lower them to physical `DataChunk` slot indices (`col_idx` / `outer_col_idx`) **once**, at the `LogicalPlan → PhysicalPlan` boundary (`Planner::CreatePhysicalPlan`).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Every relation/operator that introduces columns owns a unique `uint64_t table_index`, and every column reference in `Binder`, `LogicalPlan`, and `Optimizer` identifies its source via `ColumnBinding { table_index, column_index }`.
- Delete all positional shifting/remapping machinery from `LogicalPlanner` and `Optimizer` (`ShiftColumnIndices`, `RemapColumnIndices`, `RewriteColumnIndices`, `RewriteSelectOuterColRefs`, `EncodeLeafSlotCoords`, `CollectExpandedFromMapping`, `MinBaseColOffset`, `old_to_new` permutation plumbing).
- Perform deterministic, fail-fast physical slot resolution in `Planner::CreatePhysicalPlan` (including multi-level correlated subqueries `outer_depth >= 1`, `LockRows` PK & EPQ mappings, `UPDATE`/`DELETE` predicates & assignments, and `HashJoin` build/probe/residual expressions).
- Preserve 100% behavioral compatibility across all SQL queries, `EXPLAIN [ANALYZE]`, unit tests, integration tests, sqllogictest suites, and E2E tests.

### Non-Goals
- Splitting `BoundExpr` into two separate class hierarchies (`LogicalExpr` vs `PhysicalExpr`).
- Modifying `src/execution/` operators or `SubqueryExecutor`'s runtime execution model (pre-planning subqueries is P1.4).
- Changing `IndexScanSpec` bounds or `LIMIT/OFFSET` to expressions (that is P1.2).
- Changing `Catalog` persistence or `RowCodec` / `KeyCodec`.

### Anti-Goals
- **Silent fallback to slot `0`**: An un-lowered logical `BoundColumnRefExpr` must never have `col_idx == 0` by accident; its default physical slot must be a sentinel (`UINT32_MAX`) that fails loudly if accidentally executed without lowering.
- **Breaking execution-only unit tests**: Execution unit tests (`vector_exec_test.cpp`, `m3_types_codec_test.cpp`, `embedded_m1_test.cpp`, `large_txn_spill_test.cpp`, etc.) that construct physical `BoundColumnRefExpr(slot_idx, type)` directly must continue to compile and pass without churn.

---

## 3. Approaches Considered

| Approach | Description | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **Approach A** *(Selected)* | Introduce `ColumnBinding` end-to-end from `Binder → LogicalPlan → Optimizer`, keeping `BoundExpr` as a single IR and lowering `ColumnBinding → col_idx` once at `Planner::CreatePhysicalPlan`. Sentinel `col_idx = UINT32_MAX` guards logical phase; `CreatePhysicalPlan` validates every binding strictly. | Eliminates all shifting/remapping including correlated subqueries (`BoundSubqueryExpr` embedding `BoundSelect`) and `FOR UPDATE` hidden `_rowid` expansion; keeps `src/execution/` untouched; moderate, well-bounded blast radius (~15 files in `binder`/`planner`/`optimizer`). | **Selected** |
| **Approach B** | Split `BoundExpr` into completely separate `LogicalExpr` (with `ColumnBinding`) and `PhysicalExpr` (with `slot_idx`) class hierarchies. | Maximum compile-time separation, but duplicates all 14 expression types, visitors, explainers, and tests (~3x scope) with little practical safety advantage over Approach A's sentinel + lowering check. | Rejected |
| **Approach C** | Keep Binder's flat `col_offset` intact and translate to `ColumnBinding` only at `Planner::CreateLogicalPlan` entry. | Avoids touching `src/binder/`, but `BoundSubqueryExpr` embeds unbound-plan `BoundSelect` trees and `FOR UPDATE` relies on Binder offsets—leaving partial remapping alive until P1.4. | Rejected |

---

## 4. Detailed Design

### 4.1 `ColumnBinding` and `AllocateTableIndex()`

Define `ColumnBinding` in `src/binder/bound_expr.hpp` (next to `BoundExpr` so all downstream headers already receive it without new include cycles):

```cpp
struct ColumnBinding {
  static constexpr uint64_t kInvalidTableIndex =
      std::numeric_limits<uint64_t>::max();
  static constexpr uint32_t kInvalidColumnIndex =
      std::numeric_limits<uint32_t>::max();

  uint64_t table_index = kInvalidTableIndex;
  uint32_t column_index = kInvalidColumnIndex;

  [[nodiscard]] constexpr bool IsValid() const noexcept {
    return table_index != kInvalidTableIndex &&
           column_index != kInvalidColumnIndex;
  }

  constexpr bool operator==(const ColumnBinding&) const noexcept = default;
  constexpr auto operator<=>(const ColumnBinding&) const noexcept = default;
};
```

- Provide `std::hash<rocksql::ColumnBinding>` specialization in `namespace std` combining `table_index` and `column_index` (e.g., golden-ratio hash mix) so `ColumnBinding` can be used directly in `std::unordered_map` and `std::unordered_set`.
- Provide `[[nodiscard]] uint64_t AllocateTableIndex() noexcept;` (defined in `src/binder/bound_expr_utils.cpp` using `static std::atomic<uint64_t> next_table_index{1}; return next_table_index.fetch_add(1, std::memory_order_relaxed);`, matching `NextBoundSubqueryId()`).
  - **Why `uint64_t` global atomic**: Guarantees zero collisions across outer plans, `DecorrelateSubqueries`, runtime `SubqueryExecutor` plan compilation, multi-reference CTEs, UNION branches, and hand-built tests—without plumbing an allocator pointer through every optimizer/planner entry point, and with zero wraparound risk in long-running servers.
  - **Valid `table_index` range**: `>= 1` (`0` is unused by allocator; `kInvalidTableIndex` is `UINT64_MAX`).

### 4.2 Expression IR (`src/binder/bound_expr.hpp` & `bound_expr_utils.cpp`)

1. **`BoundColumnRefExpr`**:
   - Fields:
     - `ColumnBinding binding;` (valid in Binder / LogicalPlan / Optimizer; optional provenance in PhysicalPlan)
     - `uint32_t col_idx = kInvalidSlot;` (`static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();` — populated only at `CreatePhysicalPlan` or by physical unit tests)
     - `std::string col_name;`
   - Constructors:
     - **Logical constructor**: `BoundColumnRefExpr(ColumnBinding col_binding, LogicalType type, std::string name = {})` → sets `binding = col_binding`, `col_idx = kInvalidSlot`.
     - **Physical constructor** (backwards-compatible for execution unit tests): `BoundColumnRefExpr(uint32_t physical_col_idx, LogicalType type, std::string name = {})` → sets `binding = {}`, `col_idx = physical_col_idx`.
     - **Lowered constructor**: `BoundColumnRefExpr(ColumnBinding col_binding, uint32_t physical_col_idx, LogicalType type, std::string name = {})` → preserves both `binding` and resolved `col_idx`.
   - `Clone()` preserves `binding`, `col_idx`, `return_type`, and `col_name`.

2. **`BoundOuterColRefExpr`**:
   - Fields:
     - `uint32_t outer_depth = 1;`
     - `ColumnBinding binding;` (the outer column's `ColumnBinding` in the ancestor scope at `outer_depth`)
     - `uint32_t outer_col_idx = kInvalidSlot;` (`UINT32_MAX` before physical lowering; resolved to the ancestor's physical `DataChunk` slot during ancestor's `CreatePhysicalPlan`)
     - `std::string col_name;`
   - Constructors:
     - **Logical constructor**: `BoundOuterColRefExpr(uint32_t depth, ColumnBinding outer_binding, LogicalType type, std::string name = {})`
     - **Physical/compatibility constructor**: `BoundOuterColRefExpr(uint32_t depth, uint32_t physical_idx, LogicalType type, std::string name = {})`
     - **Lowered constructor**: `BoundOuterColRefExpr(uint32_t depth, ColumnBinding outer_binding, uint32_t physical_idx, LogicalType type, std::string name = {})`
   - `Clone()` preserves `outer_depth`, `binding`, `outer_col_idx`, `return_type`, `col_name`.

3. **`BoundSubqueryExpr`**:
   - Replace `std::vector<uint32_t> outer_col_indices` with `std::vector<ColumnBinding> outer_col_bindings` (sorted, deduplicated `ColumnBinding`s in the immediate enclosing scope referenced at `outer_depth == 1` directly or via deeper nested subqueries).
   - `CollectSelectOuterRefs(const BoundSelect& sel, uint32_t target_depth, std::set<ColumnBinding>* out_bindings, bool* out_any_outer_ref)` collects `oref.binding` instead of `oref.outer_col_idx`.

4. **`BoundExprEquals` / `BoundTableRefEquals` / `BoundSelectEquals` (Scoped Alpha-Equivalence — Author's Call)**:
   - Because `AllocateTableIndex()` assigns fresh globally unique `table_index`es to every independently bound subquery AST, two occurrences of the same subquery expression in one statement (e.g., `SELECT (SELECT u.v FROM u WHERE u.id = t.id), COUNT(*) FROM t GROUP BY (SELECT u.v FROM u WHERE u.id = t.id)`, `SELECT DISTINCT (SELECT ...) ... ORDER BY (SELECT ...)`, duplicate alias checks, and aggregate deduplication) will have distinct inner `table_index`es while sharing identical outer `ColumnBinding`s.
   - Therefore, structural equality threads an optional scoped bijection `TableIndexEnv` (`a_to_b` and `b_to_a` maps over `uint64_t table_index`):
     - At top-level `BoundExprEquals(a, b)`, `TableIndexEnv` is empty: all free `ColumnBinding`s are compared strictly (`a.binding == b.binding`).
     - When `BoundSelectEquals(a, b)` enters a `BoundSelect` (either directly or via `BoundSubqueryExpr` / `BoundSubqueryTableRef` / `set_left` / `set_right`), it extends a child `TableIndexEnv` by pairing each inner-introduced `table_index` from `a`'s `FROM` tree (and `output_table_index` when valid) with the corresponding `table_index` in `b`, rejecting any conflicting mapping.
     - Comparing `ColumnBinding(ta, ca)` vs `ColumnBinding(tb, cb)` under `env`:
       - If `ta` is mapped in `env.a_to_b`: require `env.a_to_b[ta] == tb && ca == cb`.
       - Else if `tb` is mapped in `env.b_to_a`: return `false` (inner vs free mismatch).
       - Else (both free): require literal `ta == tb && ca == cb`.
     - For `BoundColumnRefExpr`: if both `binding.IsValid()`, compare via `env`; else if neither `binding.IsValid()`, compare `a.col_idx == b.col_idx`; else `false`.
     - For `BoundOuterColRefExpr`: require `a.outer_depth == b.outer_depth`, then compare `binding` via `env` (or `outer_col_idx` if neither `binding.IsValid()`).
     - `BoundRowLockTarget::table_index` in `BoundSelectEquals` is likewise compared via `env`.

### 4.3 Bound Statement & FROM-Tree IR (`src/binder/bound_stmt.hpp`)

Replace every `uint32_t col_offset` with `uint64_t table_index`:

- `BoundBaseTableRef`: `uint64_t table_index = ColumnBinding::kInvalidTableIndex;` (columns are `(table_index, 0 .. user_col_count - 1)`, and hidden `_rowid` when locked is `(table_index, total_cols - 1)`).
- `BoundVirtualTableRef`: `uint64_t table_index`.
- `BoundSubqueryTableRef`: `uint64_t table_index` (output columns exposed to enclosing query are `(table_index, 0 .. col_names.size() - 1)`).
- `BoundTableFuncRef`: `uint64_t table_index` (single output column is `(table_index, 0)`).
- `BoundRowLockTarget`: replace `uint32_t col_offset` with `uint64_t table_index` (matching the locked `BoundBaseTableRef::table_index`).
- `BoundSelect`: add `uint64_t output_table_index = ColumnBinding::kInvalidTableIndex;` — populated for `UNION`/`UNION ALL` and standalone `VALUES` statements so their `select_list` and top-level `ORDER BY` expressions reference `ColumnBinding{output_table_index, i}`.
- `BoundUpdate`: add `uint64_t table_index = ColumnBinding::kInvalidTableIndex;` — all `assignments[i].value` and `where_expr` column refs use `ColumnBinding{table_index, col_idx}`.
- `BoundDelete`: add `uint64_t table_index = ColumnBinding::kInvalidTableIndex;` — `where_expr` column refs use `ColumnBinding{table_index, col_idx}`.
- Update `CloneBoundTableRef` and `CloneBoundSelect` to copy `table_index` / `output_table_index` verbatim instead of `col_offset`, and update `BoundTableRefEquals` / `BoundSelectEquals` to pair inner-introduced `table_index` / `output_table_index` values under `TableIndexEnv` alpha-equivalence (§4.2).

### 4.4 Binder Changes (`src/binder/`)

- `TableBinding` (`binder_internal.hpp`): replace `uint32_t col_offset` with `uint64_t table_index`. Remove `BindContext::total_user_cols`.
- `AddRelationBinding` (`binder.cpp`): creates `OutputColumnBinding` entries using `BoundColumnRefExpr(ColumnBinding{binding.table_index, i}, col.type, col.name)`.
- `BindFrom` / leaf binders (`bind_select.cpp`):
  - Every `BoundBaseTableRef`, `BoundVirtualTableRef`, `BoundSubqueryTableRef` (including each expansion of a CTE, even when the same CTE is referenced multiple times), and `BoundTableFuncRef` allocates a fresh `table_index = AllocateTableIndex()`.
  - `JOIN ... USING` continues to coalesce columns via `OutputColumnBinding::expr` (already storing `BoundColumnRefExpr` or `COALESCE`/`CAST` of them), now naturally carrying each side's `ColumnBinding` with zero offset math.
  - `BindUnionSelect` and `BindValuesSelect` allocate `bound->output_table_index = AllocateTableIndex()` and bind output items and `ORDER BY` references to `ColumnBinding{bound->output_table_index, i}`.
  - `FOR UPDATE` (`BindLockingClauses`) records `BoundRowLockTarget{table, binding.table_index, mode, wait_policy}`.
  - `ValidateGroupedExpr` (`bind_select.cpp`): when lifting an outer ref to match `group_by`, builds `BoundColumnRefExpr(oref.binding, oref.return_type, oref.col_name)`.
- `BindUpdate` / `BindDelete` (`binder.cpp`): allocate `table_index = AllocateTableIndex()`, bind target table with `table_index`, store on `BoundUpdate::table_index` / `BoundDelete::table_index`.
- `BindColumnRef` & `LiftExprForOuterDepth` (`bind_expr.cpp`):
  - Local column lookup emits `BoundColumnRefExpr(ColumnBinding{tb.table_index, col_idx}, ...)`.
  - Outer-scope lookup lifts `BoundColumnRefExpr(B)` into `BoundOuterColRefExpr(depth, B, ...)`.

### 4.5 LogicalPlan IR & `LogicalPlanner` (`src/planner/logical_plan.hpp`, `logical_planner.cpp`)

1. **`LogicalPlanNode::bindings`**:
   - Add `std::vector<ColumnBinding> bindings;` directly on `LogicalPlanNode` alongside `std::vector<ColumnSchema> schema;`.
   - **Global Invariant**: For every `LogicalPlanNode`, `bindings.size() == schema.size()`, and `bindings[i]` is the exact unique `ColumnBinding` of output column `i` (empty for `LogicalInsert` / `LogicalUpdate` / `LogicalDelete` and 0-column `LogicalValues`).
   - Add `uint64_t table_index` to nodes that define a fresh binding scope (`LogicalGet`, `LogicalVirtualScan`, `LogicalIndexScan`, `LogicalTableFunc`, `LogicalValues`, `LogicalUnion`, `LogicalSubquery`, `LogicalAggregate`, `LogicalProjection`).

2. **Bindings per `LogicalPlanKind`**:
   - `LogicalGet(table_index, table, projected_col_indices, schema)`:
     `bindings[i] = {table_index, projected_col_indices[i]}` (note: `column_index` is always the **base table column index** in `table->columns`, including hidden `_rowid` at `total_cols - 1` when projected!).
   - `LogicalVirtualScan(table_index, vt, projected_col_indices, schema)`:
     `bindings[i] = {table_index, projected_col_indices[i]}`.
   - `LogicalIndexScan(table_index, table, spec, projected_col_indices, schema)`:
     inherits `table_index` from replaced `LogicalGet`; `bindings[i] = {table_index, projected_col_indices[i]}`.
   - `LogicalTableFunc(table_index, ...)`: `bindings = {{table_index, 0}}`.
   - `LogicalValues(table_index, schema, rows)`: `bindings[i] = {table_index, i}`.
   - `LogicalUnion(table_index, schema, left, right)`: `bindings[i] = {table_index, i}`.
   - `LogicalSubquery(table_index, alias, schema, child)`:
     initially `bindings[i] = {table_index, i}`, maintained 1:1 positionally with `child->bindings` (and compacted in lockstep if column pruning drops columns from `child`).
   - `LogicalAggregate(table_index, group_by, aggregates, schema, child)`:
     `bindings[0 .. g-1] = {table_index, 0 .. g-1}` for group keys; `bindings[g .. g+a-1] = {table_index, g .. g+a-1}` for aggregates.
   - `LogicalProjection(table_index, expressions, schema, child)`:
     initially `bindings[i] = {table_index, i}` (and compacted in lockstep with `expressions` / `schema` during pruning).
   - `LogicalJoin(jt, cond, left, right)`:
     for `SEMI`/`ANTI`, `bindings = left->bindings`; otherwise `bindings = left->bindings || right->bindings`.
   - `LogicalFilter`, `LogicalSort`, `LogicalLimit`, `LogicalDistinct`, `LogicalLockRows`:
     pass-through: `bindings = child->bindings`.
   - `LogicalInsert`, `LogicalUpdate`, `LogicalDelete`: `bindings = {}`.

3. **Simplifications in `logical_planner.cpp`**:
   - **Delete `MinBaseColOffset`** and `JOIN ON` shifting: `jref.condition` already uses exact `ColumnBinding`s valid in any join subtree!
   - **Delete `CollectExpandedFromMapping`** and all `RemapColumnIndices` calls in `BuildLockRowsSelectPlan`: including hidden `_rowid` in a locked keyless `LogicalGet` simply appends `(table_index, total_cols - 1)` to that scan's `projected_col_indices` / `bindings` without shifting any user column binding!
   - **`LogicalLockRows`**: replace `RowLockPlanTarget::pk_col_positions` (for logical plans) with `LogicalRowLockTarget { table, std::vector<ColumnBinding> pk_col_bindings, mode, wait_policy }` (or carry `pk_col_bindings` on `LogicalLockRows` and compute `RowLockPlanTarget::pk_col_positions` in `CreatePhysicalPlan`). Replace `epq_base_col_map` in `LogicalLockRows` with `uint64_t epq_base_table_index` (when `single_base_table_epq == true`); `CreatePhysicalPlan` builds `PhysicalLockRowsNode::epq_base_col_map` directly from `child->bindings`!
   - **`BuildAggregateAndHaving`**: allocates `agg_table_index = AllocateTableIndex()`. `RewriteAggOutputRefs` replaces matched `BoundAggExpr` with `ColumnBinding{agg_table_index, g + j}` and matched `group_by[i]` with `ColumnBinding{agg_table_index, i}`. `RewriteAggSubqueryExprInPlace` replaces `BoundOuterColRefExpr(depth, B)` matching a `group_by[i]` column ref with `ColumnBinding{agg_table_index, i}` and refreshes `outer_col_bindings`.
   - **`ResolveOrderByOnProjection`**: allocates `proj_table_index = AllocateTableIndex()` ahead of building `LogicalProjection`, rewrites `ORDER BY` expressions onto `ColumnBinding{proj_table_index, k}` (and hidden `__sort_m` columns onto `ColumnBinding{proj_table_index, hidden_slot}`), and the strip `LogicalProjection` references `ColumnBinding{proj_table_index, 0 .. select_count - 1}` with its own fresh `strip_table_index`.
   - **`BuildUnionPlan`**: uses `sel.output_table_index` for `LogicalUnion`. Branch alignment `LogicalProjection` references `branch->bindings[i]` (never raw `i`!) and allocates a fresh `table_index`.
   - **`BuildValuesPlan`**: uses `sel.output_table_index` for `LogicalValues`.
   - **`BuildUpdatePlan` / `BuildDeletePlan`**: pass `upd.table_index` / `del.table_index` into `MakeFullTableGet(table, table_index)`.

### 4.6 Optimizer Passes & `CostModel` (`src/optimizer/`)

1. **Shared Utilities (`optimizer.hpp` / `optimizer_internal.hpp`)**:
   - Replace `CollectReferencedColumns(expr, std::set<uint32_t>*)` with `CollectReferencedBindings(const BoundExpr* expr, std::unordered_set<ColumnBinding>* out_bindings)` (collects local `BoundColumnRefExpr::binding` AND `BoundSubqueryExpr::outer_col_bindings`).
   - **Delete**: `RewriteColumnIndices`, `RemapColumnIndices`, `ShiftColumnIndices`, `RewriteSelectOuterColRefs`.
   - Update `RefreshSubqueryOuterRefs(BoundSubqueryExpr*)` to refresh `outer_col_bindings` via `CollectSelectOuterRefs`.
   - Update `optimizer_detail::SubstituteColumnRefs` to take `const std::unordered_map<ColumnBinding, const BoundExpr*>& mapping` (substituting both local `BoundColumnRefExpr` and depth-1 `BoundOuterColRefExpr` inside correlated subqueries, lifting depth when replacing with an expression).

2. **Pass 1 (`constant_folding.cpp`)**:
   - Unchanged semantics; preserve `table_index` / `bindings` on any simplified nodes (e.g., `WHERE FALSE` replacing subtree with empty `LogicalValues` preserves the replaced node's `schema` and `bindings` so parent column references still resolve cleanly!).
   - **Important edge case**: When `FoldConstantsAndSimplifyPlan` short-circuits `LogicalFilter(FALSE, child)` into an empty `LogicalValues(child->schema, {})`, copy `child->bindings` onto the empty `LogicalValues`! That guarantees parent projections/joins/aggregates referencing `child->bindings` still resolve during `CreatePhysicalPlan` (even though 0 rows flow at runtime).

3. **Pass 2 (`subquery_decorrelate.cpp`)**:
   - Uncorrelated `test_expr IN (SELECT y ...)`: inner plan `inner_plan` has `inner_plan->bindings[0]`; emit `LogicalJoin(SEMI, left=current, right=inner_plan, cond=(test_expr = BoundColumnRefExpr(inner_plan->bindings[0], ...)))`. **Zero column shifting.**
   - Correlated `EXISTS` / `NOT EXISTS`:
     - Replace `BoundOuterColRefExpr(depth=1, B)` in correlated conjuncts directly with `BoundColumnRefExpr(B)`! **Zero shifting of inner or outer columns!**
     - Inner `BoundSelect` already has disjoint `table_index`es from `Binder`, so `Planner::CreateLogicalPlan(inner_sel)` produces `right` whose `bindings` are guaranteed disjoint from `left->bindings`.

4. **Pass 3 (`predicate_pushdown.cpp`)**:
   - Across `LogicalJoin`: build `left_bindings_set` and `right_bindings_set` from `left->bindings` and `right->bindings`. Classify each conjunct purely by set membership (`refs ⊆ left`, `refs ⊆ right`, or spans both). Push right-only conjuncts directly into `right` with **zero `ShiftColumnIndices`**!
   - Across `LogicalProjection`: build `std::unordered_map<ColumnBinding, const BoundExpr*>` from `(proj.bindings[i], proj.expressions[i].get())` and call `SubstituteColumnRefs`.
   - Across `LogicalSubquery`: build `std::unordered_map<ColumnBinding, ColumnBinding>` mapping `sub.bindings[i] → child->bindings[i]` and rewrite references in pushed conjuncts directly.
   - Maintain identical outer-join, `SEMI`/`ANTI`, and correlated-subquery safety barriers.

5. **Pass 4 (`join_order.cpp`)**:
   - Flatten maximal `INNER`/`CROSS` join regions into `leaves` and `edges`.
   - Build `std::unordered_map<ColumnBinding, size_t> binding_to_leaf` from each leaf's `node->bindings`.
   - For each edge, compute `touched_leaves` via `CollectReferencedBindings` + `binding_to_leaf`. `IsEquiJoinEdge` checks disjoint `touched_leaves` on LHS vs RHS directly on `ColumnBinding`.
   - Run Subset DP (`n <= 8`) / Greedy (`n > 8`) using `CostModel`.
   - Reconstruct `LogicalJoin` tree directly from original edge expressions—**zero `(leaf_id << 16) | local_col` encoding, zero decoding, zero `old_to_new` permutation, zero parent expression remapping!**

6. **Pass 5 (`index_selection.cpp`)**:
   - In `TryExtractColComparison(expr, get)`: check `col_ref->binding.IsValid() && col_ref->binding.table_index == get.table_index`, and read `table_col_idx = col_ref->binding.column_index` directly!
   - Track `parent_needed_bindings` (`std::unordered_set<ColumnBinding>`) top-down for covering-index costing (`AreColumnsCoveredBySecondaryIndex`).
   - Construct `LogicalIndexScan` with `get.table_index`, `get.projected_col_indices`, and identical `get.bindings`.

7. **Pass 6 (`column_pruning.cpp`)**:
   - Signature stays `void PruneColumnsInPlan(LogicalPlanNode* root)` (internal helper `PruneSubtree(LogicalPlanNode* node, const std::unordered_set<ColumnBinding>& needed, bool preserve_all)` returns **`void`** — no `old_to_new` vector!).
   - Leaf scans (`GET`, `VIRTUAL_SCAN`, `INDEX_SCAN`): keep index `i` iff `preserve_all || needed.contains(node->bindings[i])`, compacting `projected_col_indices`, `schema`, and `bindings` in lockstep.
   - `LogicalSubquery(LogicalProjection)` pruning: map `needed` through `sub.bindings[i] → child->bindings[i]`, compact `proj.expressions` / `proj.schema` / `proj.bindings` and `sub.schema` / `sub.bindings` in lockstep when `child` is a prunable `LogicalProjection` (and keep all columns if `child` is `DISTINCT`/`UNION`/etc., matching current safety rules).
   - `LogicalLockRows`: add `pk_col_bindings` to `needed` (plus `epq_filter_predicate` bindings if single-table EPQ? Note: EPQ reads full row from RocksDB, so only columns needed by `LockRows` child/parent + PK bindings need to survive the scan, while `epq_base_col_map` maps whichever columns survived!).
   - `LogicalFilter` / `LogicalJoin` / `LogicalAggregate` / `LogicalSort` / `LogicalProjection`: simply add their own referenced bindings (`CollectReferencedBindings`) to `child_needed` and recurse! **Zero remapping on unwind!**
   - Update `node->schema` and `node->bindings` on pass-through nodes (`FILTER`, `SORT`, `LIMIT`, `DISTINCT`, `LOCK_ROWS`, `JOIN`) after recursing into children so their cached `schema` / `bindings` stay in sync with compacted children!

8. **`CostModel` (`cost_model.hpp` / `cost_model.cpp`)**:
   - Add `using LogicalColumnStatMap = std::unordered_map<ColumnBinding, ColumnStatSource>;` for logical plan estimation (`ResolveLogicalColumnSources` returns `LogicalColumnStatMap`, used by `EstimateLogicalPlan`, `join_order.cpp`, and `index_selection.cpp`).
   - Keep `std::vector<ColumnStatSource>` for physical plan estimation (`EstimatePhysicalNode` / `ResolvePhysicalColumnSources`, indexed by resolved `col_idx`).
   - Share the core selectivity/range interpolation math via a small internal lookup callback or overloaded helper so zero costing math is duplicated.

### 4.7 Physical Lowering (`src/planner/physical_planner.cpp`)

`Planner::CreatePhysicalPlan` becomes the **single authoritative boundary** converting logical `ColumnBinding` references into physical `DataChunk` slot indices (`col_idx` / `outer_col_idx`):

1. **Slot Resolution Helper**:
   ```cpp
   // Maps each ColumnBinding in `input_bindings` to its 0-based physical slot.
   using SlotMap = std::unordered_map<ColumnBinding, uint32_t>;

   Status ResolvePhysicalExpr(BoundExpr* expr, const SlotMap& input_slots);
   ```
   - Builds `SlotMap` from `input_bindings`: `slot_map[input_bindings[i]] = i`.
   - Walks `expr` mutably:
     - `BoundColumnRefExpr`: requires `ref.binding.IsValid()`; looks up `ref.binding` in `input_slots`. If missing, returns `Status::Error(SqlState::INTERNAL_ERROR, "CreatePhysicalPlan: unresolved ColumnBinding ...")`. Sets `ref.col_idx = it->second`.
     - `BoundSubqueryExpr`:
       - Resolves `sub.test_expr` (if any) against `input_slots`.
       - If `sub.is_correlated && sub.subquery != nullptr`: walks `sub.subquery` recursively with `target_depth = 1` (incrementing `target_depth` on nested `BoundSubqueryExpr`). For every `BoundOuterColRefExpr` with `oref.outer_depth == target_depth`, looks up `oref.binding` in `input_slots` and sets `oref.outer_col_idx = it->second` (failing fast with `INTERNAL_ERROR` if missing). Leaves `outer_depth > target_depth` untouched (they were already resolved by the grandparent's `CreatePhysicalPlan`!).
   - **Multi-level correlation verification**:
     - Outer query `Q0` lowers its Filter/Projection: resolves `Q1` (`outer_depth == 1`) AND `Q2` inside `Q1` (`outer_depth == 2`) against `Q0`'s `input_slots`.
     - When `SubqueryExecutor` compiles `Q1`, `Q1`'s `CreatePhysicalPlan` resolves `Q2` (`outer_depth == 1`) against `Q1`'s `input_slots`, while leaving `Q2`'s `outer_depth == 2` already-populated `outer_col_idx` intact.

2. **Per-Operator Lowering Rules**:
   - `GET` / `VIRTUAL_SCAN` / `INDEX_SCAN` / `VALUES` / `TABLE_FUNC` / `UNION`: lower child/args directly (note: `VALUES` and `TABLE_FUNC` expressions may still contain correlated `BoundOuterColRefExpr` if inside a subquery, which have already been resolved by the enclosing query's `CreatePhysicalPlan`!).
   - `SUBQUERY`: lowers transparently to `child` physical plan (updating `phys->schema[i].name = sub.schema[i].name`). Crucially, parent operators above `LogicalSubquery` resolve against `sub.bindings`, which are 1:1 positionally aligned with `child`'s physical output slots `[0 .. sub.bindings.size() - 1]`!
   - `FILTER`: clone `predicate`, resolve against `child->bindings`.
   - `PROJECTION`: clone `expressions`, resolve each against `child->bindings`.
   - `AGGREGATE`: clone `group_by` and `aggregates`, resolve each against `child->bindings`.
   - `SORT`: clone `order_by`, resolve each `ob.expr` against `child->bindings`.
   - `JOIN`:
     - Partition `join.condition` conjuncts into equi-join `(left_key, right_key)` pairs vs `residual` using `left_binding_set` and `right_binding_set` (no `left_cols` integer cutoff!).
     - If no equi-keys → `PhysicalNestedLoopJoinNode`: resolve `condition` against `left->bindings || right->bindings`.
     - If equi-keys exist → `PhysicalHashJoinNode`:
       - Resolve `build_keys` against `build_logical->bindings` and `probe_keys` against `probe_logical->bindings` (**no `ShiftColumnIndices` needed!**).
       - Resolve `residual_condition` against `logical_left->bindings || logical_right->bindings` (matching `PhysicalHashJoinNode`'s runtime schema invariant for all join types including `SEMI`/`ANTI` and flipped `output_build_first`).
   - `LOCK_ROWS`:
     - Resolve each `LogicalRowLockTarget::pk_col_bindings` against `child->bindings` to populate `RowLockPlanTarget::pk_col_positions`.
     - If `lr.single_base_table_epq`:
       - Build `epq_base_col_map`: for each `i` in `0 .. child->bindings.size() - 1`, if `child->bindings[i].table_index == lr.epq_base_table_index`, push `{i, child->bindings[i].column_index}`.
       - Resolve `lr.epq_filter_predicate` against a full-table `SlotMap` (`{lr.epq_base_table_index, c} -> c` for `c in 0 .. table->columns.size() - 1`) because EPQ evaluates `epq_filter_predicate` on a full-width 1-row `DataChunk`.
   - `UPDATE`:
     - Clone `assignments` and `where_predicate`; resolve both against `child->bindings` (which is full-width `[0 .. total_cols - 1]`).
   - `DELETE`:
     - Clone `where_predicate`; resolve against `child->bindings`.

3. **EXPLAIN (`src/planner/explain.cpp`)**:
   - `explain.cpp` formats `PhysicalPlanNode` trees (which already have `col_idx` and `col_name` resolved) and `BoundSelect` summaries (using `col_name`). No user-visible EXPLAIN format changes; verify `FormatBoundExpr` continues to prefer `ref.col_name` and falls back to `input_schema[ref.col_idx].name` when `ref.col_idx < input_schema->size()`.

### 4.8 Error Handling & Defensive Assertions
- If `ExpressionExecutor::Evaluate` encounters `ref.col_idx >= chunk.column_count()` (including `kInvalidSlot = UINT32_MAX`), it already returns `SqlState::INTERNAL_ERROR`—zero silent corruption.
- `CreatePhysicalPlan` returns `SqlState::INTERNAL_ERROR` with the unresolved `(table_index, column_index)` and `col_name` if any optimizer pass drops or corrupts a binding.

---

## 5. Verification Plan

1. **Full Existing Suite Regression**: Build and pass all CTest targets (unit tests, integration tests, sqllogictest) and E2E pytest suites.
2. **Updated Unit Tests**:
   - `tests/unit/m3_parser_binder_test.cpp`: assert `BoundColumnRefExpr::binding` (`table_index`, `column_index`) instead of flat `col_idx` on Binder output.
   - `tests/unit/binder_planner_test.cpp` & `tests/unit/m3_optimizer_test.cpp`: assert `ColumnBinding` on logical plans and physical `col_idx` on lowered physical plans.
3. **New Targeted Unit/Integration Tests**:
   - Fail-fast test: executing an un-lowered logical `BoundColumnRefExpr(ColumnBinding{1, 0}, ...)` directly in `ExpressionExecutor` returns `INTERNAL_ERROR` (not slot 0).
   - Fail-fast test: `CreatePhysicalPlan` with a dangling `ColumnBinding` returns `INTERNAL_ERROR`.
   - Multi-level (2-level / 3-level) correlated subquery combined with join reordering + column pruning on outer tables (verifies `outer_col_idx` resolution at `outer_depth == 1` and `outer_depth == 2` without any optimizer remapping).
   - Self-joined CTE (`WITH c AS (...) SELECT ... FROM c c1 JOIN c c2 ...`) verifying distinct `table_index`es and correct join/pruning/pushdown.
   - `SELECT ... FOR UPDATE` on a keyless (`_rowid`) table with `WHERE`, `ORDER BY`, `LIMIT`, and `READ COMMITTED` EPQ refresh.
   - `WHERE FALSE` constant-folding short-circuit under `Projection` / `Join` / `Aggregate` verifying preserved `bindings` lower cleanly to `PhysicalPlan`.
   - Alpha-equivalence test: repeated identical scalar subquery in `GROUP BY` / `SELECT` (correlated & uncorrelated), `SELECT DISTINCT (SELECT ...) ORDER BY (SELECT ...)`, and repeated aggregate `SUM((SELECT ...))` across `SELECT` / `HAVING` / `ORDER BY` continue to match and execute identically, while subqueries referencing different outer tables compare unequal.

---

## 6. What's Left to the Builder

- Exact helper function names, file-local anonymous namespace organization, and incremental commit granularity.
- Whether `ColumnBinding` lives directly in `src/binder/bound_expr.hpp` or in a small included header `src/binder/column_binding.hpp`.
- Exact diagnostic message wording for unresolved `ColumnBinding` `INTERNAL_ERROR`s.
