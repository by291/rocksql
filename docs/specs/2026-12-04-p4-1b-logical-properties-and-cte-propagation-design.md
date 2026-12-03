# Phase 4.1b Design Spec: `LogicalProperties` Derivation Cache & CTE Stats/Constraint Propagation

- **Date**: 2026-12-04
- **Parent Roadmap**: [2026-12-03-optimizer-v2-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md) (Phase 4.1b — resolves **B3**)
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C6, I1–I6, M1–M6 resolved)

---

## 1. Motivation & Goals

Phase 4.1a established `OptimizerContext`, `CostParameters`, planner GUCs, and the 4-stage bounded fixed-point rewrite loop. Before advancing to Phase 4.2b (constraint-driven Join / `DISTINCT` / `GROUP BY` elimination) and Phase 4.4b (DPhyp hypergraph DP), three structural gaps remain in the optimizer's logical property and statistics layer (**Bottleneck B3**):

1. **CTE Statistics & Cardinality Blindness**:
   - Both `CostModel::EstimateLogicalPlan` and `CostModel::EstimatePhysicalNode` hardcode `CostEstimate{100.0, 10.0, 0.0}` for `CTE_SCAN` and `WORK_TABLE_SCAN`.
   - Both `ResolveLogicalColumnStatMap` and `ResolvePhysicalColumnSources` return empty stats for `CTE_SCAN` / `WORK_TABLE_SCAN`, discarding everything known about the `CTE_ANCHOR` producer (`children[0]`).
   - This degrades two high-frequency workloads:
     - **Decorrelated subqueries (`__decorr_outer` CTEs)**: whether the outer input has 1,000,000 rows or 3 filtered rows, downstream `CTE_SCAN`s always estimate `100.0` rows, flipping `HashJoin` Build/Probe orientation, skewing `INLJ` vs `HashJoin` thresholds, and distorting join order.
     - **User `WITH [MATERIALIZED]` & shared multi-consumer CTEs**: downstream filters, joins, and `GROUP BY`s lose all MCV, histogram, NDV, and `pinned_constant` statistics, falling back to blind magic selectivities (`0.1` / `10.0`).
2. **Exponential Repeated Subtree Re-Traversal**:
   - `CostModel::EstimateLogicalPlan` invokes both `EstimateLogicalPlan(child)` and `ResolveLogicalColumnStatMap(child)` on every `FILTER`, `JOIN`, `AGGREGATE`, and `INLJ`, causing $O(2^d)$ traversal on deep trees.
   - `join_order.cpp` (`CollectInnerJoinRegion`), `index_selection.cpp` (`EstimateJoinBaselineForInlj`), and `physical_planner.cpp` (`LowerJoinNode`) repeatedly recompute identical leaf/subtree column stats and cardinalities.
3. **No First-Class Logical Constraint Layer**:
   - `TableCatalogEntry` already persists `pk_col_indices`, `indexes` (`is_unique`, `created_commit_ts`), and `ColumnDef::nullable`, while `PhysicalProperties` tracks ordering only during physical lowering. Logical passes lack unified bottom-up derivation of `unique_keys`, `non_null_bindings`, `functional_dependencies`, `max_one_row`, and `known_empty`.

### Goals of Phase 4.1b
1. Add `src/optimizer/logical_properties.{hpp,cpp}` defining pure, toggle/cost-independent `LogicalProperties` and a scoped, memoized `LogicalPropertyDeriver` (strict $O(N)$ single-visit caching over immutable subtrees).
2. Derive and propagate `estimated_rows`, `known_empty`, `max_one_row`, `column_stats`, `unique_keys` (faithfully distinguishing PostgreSQL `NULLS DISTINCT` unique keys from strict `IS NOT DISTINCT FROM` keys), `non_null_bindings`, and `functional_dependencies` across all 26 `LogicalPlanKind`s.
3. Propagate producer statistics, cardinalities, and constraints end-to-end across **`CTE_ANCHOR -> CTE_SCAN`** and **`RECURSIVE_UNION -> WORK_TABLE_SCAN`** in `LogicalPropertyDeriver`, `CostModel`, `JoinOrder`, `IndexSelection`, and `PhysicalPlanner` / `EstimatePhysicalNode` / `ResolvePhysicalColumnSources`, with strictly separated `cte_producers` and `work_table_producers` namespaces.
4. Upgrade `UNION`, `SET_OP`, and `VALUES` stat/constraint propagation to remove blind spots, and align physical node row estimation with logical properties for `CTE_SCAN`, `WORK_TABLE_SCAN`, `DISTINCT` (already-unique child), and `known_empty` operators.
5. Maintain strict acyclic layering and zero stale-cache risk by keeping memoization strictly external to mutable `LogicalPlanNode` trees.

### Non-Goals (Deferred to Later Sub-Phases)
- Constraint-based redundant Join / `DISTINCT` / `GROUP BY` / `CHECK` elimination rewrites (Phase 4.2b).
- Extended multi-column statistics (Phase 4.3a) and row-width / Spill / DOP cost modeling (Phase 4.3b).
- Modifying existing `CostParameters` default coefficients.

---

## 2. Core Data Structures & Semantic Invariants (`src/optimizer/logical_properties.hpp`)

### 2.1 `UniqueKey` (PostgreSQL `NULLS DISTINCT` vs Strict `IS NOT DISTINCT FROM`)

In PostgreSQL, a default `UNIQUE (a, b)` index/constraint uses **`NULLS DISTINCT`** semantics: multiple rows containing `(NULL, 1)` may coexist. Treating nullable `UNIQUE` identically to `PRIMARY KEY` would silently break `DISTINCT` elimination and `GROUP BY` FD pruning in Phase 4.2b. Conversely, under SQL 3VL equi-join (`l.a = r.a AND l.b = r.b`), `NULL = NULL` evaluates to `UNKNOWN` (no match), so a `NULLS DISTINCT` unique key still guarantees **at most 1 matching row** per outer key.

```cpp
// Canonical sorted, deduplicated non-empty candidate key over
// `LogicalPlanNode::bindings`.
struct UniqueKey {
  std::vector<ColumnBinding> columns;  // Strictly sorted, deduplicated, non-empty.

  // Semantic discriminator:
  //   - `false` (STRICT / `IS NOT DISTINCT FROM` unique):
  //       No two output rows agree on `columns` even when columns contain NULLs.
  //       Holds for PRIMARY KEY, UNIQUE indexes whose key columns are all in
  //       `non_null_bindings`, single-set GROUP BY, DISTINCT, and ROW_NUMBER()
  //       keys. Safe for ALL consumers (DISTINCT/GROUP BY/FD/JOIN).
  //   - `true` (PG `NULLS DISTINCT` unique with >= 1 nullable column):
  //       Multiple NULL-containing rows may coexist, but any all-non-NULL key
  //       tuple matches AT MOST ONE row under SQL 3VL `=`.
  //       Safe for SQL `=` equi-join cardinality & LEFT JOIN elimination,
  //       NOT safe for DISTINCT elimination, GROUP BY FD, or `IS NOT DISTINCT FROM`.
  bool nulls_distinct = false;

  bool operator==(const UniqueKey&) const = default;
};
```

**MVCC Unique Index Visibility Invariant**:
- For any `idx` in `TableCatalogEntry::indexes` with `idx.is_unique == true`, extract it as a `UniqueKey` **ONLY IF `idx.created_commit_ts <= snapshot_read_ts`**. Older snapshots (`snapshot_read_ts < idx.created_commit_ts`) may legally observe duplicate rows that existed before `CREATE UNIQUE INDEX` committed.
- Explicit `PRIMARY KEY` (or hidden `_rowid` when projected) is unconditionally valid for any compatible snapshot because `ADD/DROP PRIMARY KEY` advances `min_compatible_read_ts` and rejects older snapshots with `40001`.

**Normalization & Minimization Rules (`NormalizeUniqueKeys`) (M3)**:
1. **Output-Scope Filter**: Drop any key referencing a `ColumnBinding` absent from `node.bindings` (e.g., pruned PK columns or unprojected hidden `_rowid`).
2. **Non-Null Promotion**: If every `b` in `K.columns` is in `non_null_bindings`, promote `K.nulls_distinct = false`.
3. **Constant Column Stripping**: If a constant FD `{} -> {c}` holds (e.g., `WHERE c = 5` or `WHERE c IS NULL`):
   - When `K.nulls_distinct == false`: remove `c` from `K.columns`; if `K.columns` becomes empty, set `max_one_row = true` and drop the empty key (NEVER store an empty `UniqueKey{{}, false}`).
   - When `K.nulls_distinct == true`: remove `c` ONLY IF `c` is ALSO in `non_null_bindings` (i.e., pinned to a non-NULL constant, NOT `c IS NULL`!). If `c IS NULL`, a PG `NULLS DISTINCT` unique index imposes zero uniqueness on the remaining columns.
4. **Minimality / Subsumption**:
   - A strict key $K_1$ (`nulls_distinct == false`) subsumes any $K_2$ with $K_1 \subseteq K_2$ regardless of `K_2.nulls_distinct`.
   - A `nulls_distinct == true` key $K_1$ subsumes only another `nulls_distinct == true` key $K_2$ with $K_1 \subseteq K_2$ (never a strict key).
5. **Cardinality Cap**: Cap at `kMaxUniqueKeys = 16`, sorting by `(nulls_distinct asc, columns.size() asc, lexicographic columns)`.

---

### 2.2 `FunctionalDependency` (`IS NOT DISTINCT FROM` Equality) (C4)

```cpp
// Functional dependency `determinant -> dependents` holding across all output
// rows under `IS NOT DISTINCT FROM` equality:
//   - Both vectors are strictly sorted, deduplicated subsets of `node.bindings`.
//   - `dependents` is non-empty and disjoint from `determinant`.
//   - Empty `determinant` (`{} -> {x}`) denotes a constant column `x`.
struct FunctionalDependency {
  std::vector<ColumnBinding> determinant;
  std::vector<ColumnBinding> dependents;

  bool operator==(const FunctionalDependency&) const = default;
};
```

**Exact-Equality Type & Purity Invariants (`IsExactFdType` & `IsPureLocalExpr`) (C4)**:
1. **`IsExactFdType(const LogicalType& t)`**: Two values that compare equal under `IS NOT DISTINCT FROM` MUST be indistinguishable under every SQL observation (including `CAST(... AS TEXT)` and accessors).
   - **True**: `INT4`, `INT8`, `BOOLEAN`, `TEXT`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `UUID`, `BYTEA`, fixed-`(precision, scale)` `NUMERIC`, and recursive `ARRAY<E>` / `STRUCT<...>` whose element/field types ALL satisfy `IsExactFdType`.
   - **False**: `FLOAT8` (`-0.0 == +0.0` format differently), `INTERVAL` (`'1 day' == '24 hours'` differ under `::TEXT` and `EXTRACT`), `JSONB` (`'1'::jsonb == '1.0'::jsonb` differ under `::TEXT`), `SQL_NULL`, `INVALID`, and any `ARRAY`/`STRUCT` recursively containing them.
2. **Enforce `IsExactFdType`** on:
   - `FILTER` / `JOIN` equality FDs (`a = b` / `a IS NOT DISTINCT FROM b` require `a.return_type == b.return_type && IsExactFdType(a.return_type)`).
   - `PROJECTION` computed-expression FDs (`{mapped_refs} -> {out}` requires EVERY referenced input column `r` to satisfy `IsExactFdType(r.return_type)`). Pure direct `BoundColumnRefExpr` pass-through aliases (`SELECT x AS a, x AS b`) remain safe for all types because both aliases hold the exact same physical value.
3. **Purity Guard (`IsPureLocalFdExpr`)**: Reject any expression containing `BoundSubqueryExpr`, `BoundOuterColRefExpr`, `BoundAggExpr`, `BoundWindowExpr`, or `FunctionVolatility::VOLATILE` scalar functions (e.g., `random()`, `nextval()`, `clock_timestamp()`) when deriving `PROJECTION` `{mapped_refs} -> {out}` or `FILTER` `{} -> {b}` constant FDs. (`BoundConstantExpr` and `BoundParamExpr` are invariant across all rows of one query execution.)
4. **Implicit Key Closure**: Strict `unique_keys` and `max_one_row` implicitly determine all `node.bindings` inside `Closure()` and `Determines()`; we never redundantly materialize `K -> all_other_cols` into `functional_dependencies`. Cap explicit entries at `kMaxFunctionalDeps = 64`.

---

### 2.3 `LogicalProperties` & Query API

```cpp
struct LogicalProperties {
  double estimated_rows = 1.0;
  bool known_empty = false;
  bool max_one_row = false;

  LogicalColumnStatMap column_stats;
  std::vector<UniqueKey> unique_keys;
  std::unordered_set<ColumnBinding> non_null_bindings;
  std::vector<FunctionalDependency> functional_dependencies;

  [[nodiscard]] bool IsNonNull(ColumnBinding b) const noexcept;
  [[nodiscard]] bool IsConstant(ColumnBinding b) const noexcept;
  [[nodiscard]] bool HasUniqueKeySubsetOf(
      const std::unordered_set<ColumnBinding>& cols,
      bool require_strict = true) const noexcept;
  [[nodiscard]] std::unordered_set<ColumnBinding> Closure(
      const std::unordered_set<ColumnBinding>& seed,
      const std::vector<ColumnBinding>& output_bindings) const;
  [[nodiscard]] bool Determines(
      const std::unordered_set<ColumnBinding>& lhs, ColumnBinding rhs,
      const std::vector<ColumnBinding>& output_bindings) const;
};
```

**Global Output-Scope & Emptiness Invariants**:
1. Every `ColumnBinding` stored in `column_stats`, `unique_keys`, `non_null_bindings`, or `functional_dependencies` MUST belong to `node.bindings`.
2. `known_empty == true` ALWAYS implies `max_one_row == true` and `estimated_rows == 0.0`.
3. **Statistical 0 vs Semantic `known_empty`**: `TableStats::row_count == 0` yields `estimated_rows = 0.0` ONLY — NEVER sets `known_empty = true` or `max_one_row = true`, because catalog stats can be stale. Only syntactically/semantically guaranteed empty plans (0-row `LogicalValues`, `WHERE FALSE`/`NULL`, empty/NULL-bound `IndexScanSpec`, `LIMIT 0`, and sound propagations thereof) set `known_empty = true`.

---

## 3. Exhaustive Derivation Matrix (All 26 `LogicalPlanKind`s)

| `LogicalPlanKind` | `estimated_rows` / `known_empty` / `max_one_row` | `column_stats` | `unique_keys` | `non_null_bindings` | `functional_dependencies` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `EstimateSeqScanRows` | `BuildLogicalScanStatMap` | Projected full PK (`strict`) + projected snapshot-visible `UNIQUE` indexes (`created_commit_ts <= snapshot_read_ts`) | Projected cols with `!col.nullable` | Implicit via `unique_keys` |
| `INDEX_SCAN` | `EstimateIndexSpecSelectivity`; empty `ranges` OR all ranges have a `NULL` constant bound -> `known_empty` (M2); single `is_point_lookup` (with `!spec.index || spec.index->created_commit_ts <= snapshot_read_ts`) -> `max_one_row` | `GET` + `ApplyIndexSpecPinnedConstants` | `GET` (with `snapshot_read_ts` guard) + non-NULL promotion & single-range non-NULL const-prefix stripping | `GET` + key cols `[0 .. min_constrained)` constrained in **every** range (aligned with `DeriveIndexScanProperties`, M2) | Single-range non-NULL const/param `eq_prefix` -> `{} -> {b}` |
| `VIRTUAL_SCAN` | `EstimateVirtualTableRows` | Empty | Empty | Empty | Empty |
| `VALUES` | `rows.size()`; `0` -> `known_empty`; `<=1` -> `max_one_row` (never emit empty `UniqueKey` for 0-col `SELECT 1`, M3) | All-const columns derive exact `ndv`/`null_frac`/`min`/`max`/`pinned_constant` | Implied when `max_one_row` | Cols where every row is a non-NULL constant | Constant cols (`{} -> {b}` when all rows have identical exact-type const or `max_one_row`) |
| `TABLE_FUNC` | `10.0` (baseline compatible) | Empty | Empty | Empty | Empty |
| `FILTER` | `child.rows * sel` (or `0.0` if `known_empty`); const `FALSE`/`NULL` -> `known_empty` | `child` + `ApplyFilterPinnedConstantsLogical` | Inherit + non-NULL promotion + const stripping (empty strict key -> `max_one_row`) | `child` $\cup$ `{b : RejectsNulls(conj, {b})}` (only on subquery-free, non-volatile conjuncts) | `child` + `b = const/param` / `b IS NULL` / `b IS NOT DISTINCT FROM NULL` (`{} -> {b}`) + exact-type `a = b` / `a IS NOT DISTINCT FROM b` (C4) |
| `PROJECTION` | Inherit `child` | Pass-through / Cast projection + non-NULL const `pinned_constant` | Remap `child.unique_keys` whose columns map to direct pass-throughs (using first alias when duplicated, M6) or lossless injective casts (`INT4 -> INT8`) | `IsNonNullExpr(e)`: non-NULL `Constant`, `ColumnRef` in `child.non_null_bindings`, recursive `CAST(IsNonNullExpr)` (M6) | Remapped child FDs + pure local const exprs `{} -> {out}` + same-source alias FDs `{a} <-> {b}` + pure local exact-input-type exprs `{mapped_refs} -> {out}` (C4) |
| `SUBQUERY` | Inherit `child` | Positional `child.bindings[i] -> node.bindings[i]` remap | Positional remap | Positional remap | Positional remap |
| `CTE_ANCHOR` | Derive `children[0]`, push into `cte_producers[cte_id]` (RAII), derive & return `children[1]` | Same as `children[1]` | Same as `children[1]` | Same as `children[1]` | Same as `children[1]` |
| `CTE_SCAN` | Lookup `cte_producers[cte_id]` & remap positionally; fallback `100.0` | Remapped producer `column_stats` | Remapped producer `unique_keys` | Remapped producer `non_null_bindings` | Remapped producer FDs |
| `RECURSIVE_UNION` | Derive `anchor`, push `work_table_producers[cte_id]` (clear `pinned_constant`, empty keys/non-null), derive `rec`; `anchor.known_empty` -> `known_empty` else `max(1, anchor.rows * 10)` | Inherit `anchor` (clear `pinned_constant`) remapped positionally | `!union_all` -> full `node.bindings` strict key | Intersection of `anchor` & `rec` non-null positions remapped | Empty |
| `WORK_TABLE_SCAN` | Lookup `work_table_producers[cte_id]` & remap; fallback `100.0` | Remapped `column_stats` | Empty | Empty | Empty |
| `JOIN` | `EstimateLogicalJoinStep` (0.0 if `known_empty`); exact 9-`JoinType` formulas in §3.1 (I1) | Same as existing `ResolveLogicalColumnStatMap` (clearing `pinned_constant` on nullable sides) | See §3.1 (C1) | `INNER`/`CROSS`: `L ∪ R ∪ RejectsNulls(cond)`; `LEFT`/`SEMI`/`ANTI`/`SINGLE`: `L`; `MARK`: `L` (`+mark_binding` if `!mark_null_aware || R.known_empty`, I1); `RIGHT`: `R`; `FULL`: empty | `INNER`/`CROSS`: `L ∪ R ∪ Fds(cond)`; `LEFT`/`SEMI`/`ANTI`/`MARK`/`SINGLE`: `L`; `RIGHT`: `R`; `FULL`: empty |
| `INDEX_NESTED_LOOP_JOIN` | Same as existing `EstimateLogicalPlan(INLJ)` (0.0 if `known_empty`); visit both children (M5) | Same as existing | Same as `JOIN`; single-range `AllPointLookups()` with MVCC-visible index (`!spec.index || spec.index->created_commit_ts <= snapshot_read_ts`) guarantees `MatchesAtMostOneRow(inner)` (I2) | **`INNER` ONLY**: `L ∪ R ∪ RejectsNulls(inner_residual_filter) ∪ RejectsNulls(residual_condition)`. **`LEFT`/`SEMI`/`ANTI`**: `L` ONLY (never leak inner/residual non-nulls across `LEFT`, I2) | Same as `JOIN` |
| `DEPENDENT_JOIN` | Same as existing (0.0 if `known_empty`) | Same as existing | `SEMI`/`ANTI`/`MARK`/`SINGLE`: `L`; `INNER`/`LEFT`: `L` if `R.max_one_row` | `INNER`: `L ∪ R`; `LEFT`/`SEMI`/`ANTI`/`SINGLE`: `L`; `MARK`: `L` (`+mark_binding` if `!mark_null_aware || R.known_empty`) | `SEMI`/`ANTI`/`MARK`/`SINGLE`/`LEFT`: `L`; `INNER`: `L ∪ R` (safe because C4 forbids `BoundOuterColRefExpr` FDs in `R`) |
| `AGGREGATE` | Let `empty_set_count = grouping_sets.empty() ? (group_by.empty() ? 1 : 0) : count(gs.empty())`. If `child.known_empty`: `known_empty = (empty_set_count == 0)`, `max_one_row = (empty_set_count <= 1)`, `rows = empty_set_count` (C2). Else: existing NDV formula; `max_one_row = (grouping_sets.size() <= 1 && (empty_set_count == 1 || child.max_one_row))` | `group_by` projection (multi-`grouping_sets`: keep intersection cols only, clear `pinned_constant` on non-intersection cols) | `grouping_sets.size() <= 1`: active `group_by` bindings form a strict key (empty -> `max_one_row`); `> 1`: empty | Non-NULL inputs in intersection of all `grouping_sets` + `COUNT` aggs + `GROUPING(...)` cols | Implicit via strict key / `max_one_row` |
| `WINDOW` | Inherit `child` | Pass-through `child` | Pass-through `child` + `ROW_NUMBER()` (empty `partition_by` -> `{rn}` strict key; direct-col non-volatile `partition_by` `P` -> `P ∪ {rn}` strict key) | Pass-through `child` + `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `PERCENT_RANK`, `CUME_DIST`, `AGGREGATE(count)`, and `NTILE` **only if** `IsNonNullExpr(args[0])` (C3) | Pass-through `child` |
| `DISTINCT` | If `child.known_empty` -> `known_empty` (`0.0`); else if `child.max_one_row \|\| child.HasUniqueKeySubsetOf(child.bindings, true)` -> `child.rows`; else `child.rows * 0.7` (I4) | Pass-through `child` | `child.unique_keys ∪ {node.bindings, strict}` (normalized) | Pass-through `child` | Pass-through `child` |
| `UNION` | $\sum$ `child.rows`; all empty -> `known_empty`; `max_one_row = known_empty \|\| (non_empty.size() == 1 && non_empty[0].max_one_row)` (M1) | Merge non-empty branches: omit `col_stats` if any non-empty branch lacks `col_stats`; preserve `pinned_constant` iff identical across all non-empty branches (`CompareNonNullPgValues == 0`, M1) | Remap single non-empty branch's keys iff `non_empty.size() == 1`; else empty | Intersection of non-null positions across all non-empty children | Remap single non-empty branch's FDs iff `non_empty.size() == 1`; else empty |
| `SET_OP` | Existing formula (or `0.0` if `known_empty`); `known_empty`: `EXCEPT*` -> `L.known_empty`, `INTERSECT*` -> `L.known_empty \|\| R.known_empty`; `max_one_row`: `EXCEPT*` -> `known_empty \|\| L.max_one_row`, `INTERSECT*` -> `known_empty \|\| L.max_one_row \|\| R.max_one_row` (I4) | Inherit `left` remapped positionally | Inherit `left` (`INTERSECT*` also inherits `right`); non-`ALL` adds full `node.bindings` strict key | `EXCEPT*`: `left` non-nulls; `INTERSECT*`: **union** of `left` and `right` non-null positions | Inherit `left` remapped positionally |
| `SORT` / `LOCK_ROWS` | Pass-through `child` | Pass-through `child` | Pass-through `child` | Pass-through `child` | Pass-through `child` |
| `LIMIT` | `known_empty = child.known_empty \|\| (const_limit == 0) \|\| (child.max_one_row && const_offset > 0)` (`0.0` rows); `max_one_row = known_empty \|\| child.max_one_row \|\| (const_limit == 1)`; else `EstimateLimitRows` (I4) | Pass-through `child` | Pass-through `child` | Pass-through `child` | Pass-through `child` |
| `INSERT` / `UPDATE` / `DELETE` | Visit child (M5) & inherit `child.rows` | Empty | Empty | Empty | Empty |

### 3.1 `LogicalJoin` Exact 9-`JoinType` Rules (C1, I1, I3, M4)

Define helper `MatchesAtMostOneRow(side_props, other_bindings, join_cond)`:
- Returns `true` if `side_props.max_one_row == true`.
- Otherwise checks if any `K` in `side_props.unique_keys` has every `k` in `K.columns` matched by a top-level AND-conjunct of `join_cond` of the form:
  - `k = rhs_expr` (`BinaryOp::EQ`) where `rhs_expr` is **pure & local** (`!ContainsSubqueryExpr`, `!ExprHasOuterRefAtMinDepth(..., 1)`, `!HasVolatileScalarFunc`, I3) and references ONLY `other_bindings` (or constants) — valid for **both** `K.nulls_distinct == false` and `K.nulls_distinct == true` (because `=` rejects `k IS NULL`); **OR**
  - `k IS NOT DISTINCT FROM rhs_expr` under the same purity/locality checks with **`!K.nulls_distinct`** (strict key only).

Exact per-`JoinType` rules:
- **`known_empty`**:
  - `INNER` / `CROSS` / `SEMI`: `L.known_empty || R.known_empty || IsConstFalseOrNull(cond)`
  - `LEFT` / `ANTI` / `MARK` / `SINGLE`: `L.known_empty`
  - `RIGHT`: `R.known_empty`
  - `FULL`: `L.known_empty && R.known_empty`
- **`max_one_row`**:
  - `INNER` / `CROSS`: `known_empty || (L.max_one_row && MatchesAtMostOneRow(R, L_bindings, cond)) || (R.max_one_row && MatchesAtMostOneRow(L, R_bindings, cond))`
  - `LEFT`: `L.known_empty || (L.max_one_row && MatchesAtMostOneRow(R, L_bindings, cond))`
  - `RIGHT`: `R.known_empty || (R.max_one_row && MatchesAtMostOneRow(L, R_bindings, cond))`
  - `FULL`: `known_empty || (L.known_empty && R.max_one_row) || (R.known_empty && L.max_one_row)` (NOTE: `L.max_one_row && R.max_one_row` can emit 2 rows!)
  - `SEMI` / `ANTI` / `MARK` / `SINGLE`: `L.max_one_row`
- **`unique_keys`**:
  - `INNER` / `CROSS`: if `MatchesAtMostOneRow(R)`, preserve `L.unique_keys`; if `MatchesAtMostOneRow(L)`, preserve `R.unique_keys`; also include $K_L \cup K_R$ with **`nulls_distinct = K_L.nulls_distinct || K_R.nulls_distinct`** (capped at `kMaxUniqueKeys`).
  - `LEFT`: if `MatchesAtMostOneRow(R)`, preserve `L.unique_keys`; also include $K_L \cup K_R$ with **`nulls_distinct = K_L.nulls_distinct || K_R.nulls_distinct`** (C1).
  - `RIGHT`: exact mirror of `LEFT` with **`nulls_distinct = K_L.nulls_distinct || K_R.nulls_distinct`** (C1).
  - `FULL`: include $K_L \cup K_R$ (`nulls_distinct = false`) ONLY when both `K_L` and `K_R` are non-empty strict keys AND each contains at least one column in its respective `non_null_bindings` (disjoint unmatched-left, unmatched-right, and matched buckets; conservatively omitted if a side has empty `unique_keys` after constant stripping, M4).
  - `SEMI` / `ANTI` / `MARK` / `SINGLE`: preserve `L.unique_keys`.

---

## 4. Scoped Memoization Architecture & End-to-End CTE Propagation

### 4.1 External Scoped Cache (`LogicalPropertyDeriver`) & Header Hygiene (M5)

Existing RBO passes mutate `LogicalPlanNode` trees in place. Embedding mutable `std::optional<LogicalProperties>` inside `LogicalPlanNode` would risk silent stale ancestor caches and violate clean `planner` / `optimizer` separation.

Instead, `LogicalPropertyDeriver` is an **external scoped memoizer** bound to one immutable snapshot of a logical tree. Heavy optimizer-internal headers (`selectivity_estimator.hpp`, `outer_join_simplify.hpp`) are included strictly inside `src/optimizer/logical_properties.cpp`, never `logical_properties.hpp` (M5).

```cpp
struct CteProducerProperties {
  LogicalProperties props;
  std::vector<ColumnBinding> output_bindings;
};

struct CteLogicalPropertiesMap {
  // Populated by `LogicalCteAnchor`, consumed ONLY by `LogicalCteScan`.
  std::unordered_map<uint64_t, CteProducerProperties> cte_producers;
  // Populated by `LogicalRecursiveUnion`, consumed ONLY by `LogicalWorkTableScan`.
  std::unordered_map<uint64_t, CteProducerProperties> work_table_producers;
};

class LogicalPropertyDeriver {
 public:
  LogicalPropertyDeriver(
      const Catalog* catalog,
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max(),
      const CteLogicalPropertiesMap* outer_ctes = nullptr);

  // Memoized O(N) derivation over an immutable logical tree. Visits ALL
  // children (including DML and INLJ inner scan) so one root call pre-warms
  // every descendant in `cache_`.
  [[nodiscard]] const LogicalProperties& Derive(const LogicalPlanNode& node);

  void Clear() noexcept;

  [[nodiscard]] uint64_t cache_hits() const noexcept { return cache_hits_; }
  [[nodiscard]] uint64_t cache_misses() const noexcept { return cache_misses_; }
};
```

**Why `cte_producers` and `work_table_producers` MUST be separate maps**:
A materialized recursive CTE compiles to `LogicalCteAnchor(cte_id=1, prod=LogicalRecursiveUnion(cte_id=1, anchor, rec), cons)`. Both `LogicalWorkTableScan(cte_id=1)` (inside `rec`) and `LogicalCteScan(cte_id=1)` (inside `cons`) share `cte_id = 1`. Separating the two maps prevents any collision or overwrite.

### 4.2 Lightweight `OptimizerContext` Extension

In `src/optimizer/optimizer_context.hpp`, forward-declare only:
```cpp
class LogicalPropertyDeriver;
struct CteLogicalPropertiesMap;
struct PhysicalCteStatsMap;
```
And add three optional non-owning pointers (default `nullptr`, excluded from `OptimizerConfig` so Plan Cache fingerprinting is unaffected):
```cpp
struct OptimizerContext {
  const Catalog* catalog = nullptr;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  OptimizerConfig config;
  OptimizerStats* stats = nullptr;

  const CteLogicalPropertiesMap* cte_props = nullptr;
  LogicalPropertyDeriver* logical_props = nullptr;
  const PhysicalCteStatsMap* physical_cte_stats = nullptr;
};
```

### 4.3 Four Integration Seams (C5, C6, I5, I6)

1. **`CostModel` (`src/optimizer/cost_model.{hpp,cpp}`)**:
   - Define `PhysicalCteStats { double estimated_rows; std::vector<ColumnStatSource> col_sources; }` and `PhysicalCteStatsMap` (with separate `cte_producers` and `work_table_producers`).
   - Add context-aware `CostModel::ResolveLogicalColumnStatMap(const LogicalPlanNode&, const OptimizerContext&)` (returning `ctx.logical_props->Derive(node).column_stats` when `ctx.logical_props != nullptr`, or deriving via a local `LogicalPropertyDeriver(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props)` otherwise), retaining `(node, catalog)` as a legacy wrapper.
   - Audit and migrate ALL internal `ResolveLogicalColumnStatMap(..., catalog)` call sites (`cost_model.cpp`, `join_order.cpp`, `index_selection.cpp`, `physical_planner.cpp`) to pass `ctx` (I6).
   - **Pre-Warming & CTE Scoping in `CostModel::EstimateLogicalPlan(node, ctx)` (C6)**:
     - When `ctx.logical_props == nullptr`, instantiate `LogicalPropertyDeriver local_deriver(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props)`, **eagerly pre-warm `(void)local_deriver.Derive(node)`** while all `CTE_ANCHOR` / `RECURSIVE_UNION` RAII scopes are active, and pass `sub_ctx.logical_props = &local_deriver` into all recursive calls.
     - Additionally, inside `EstimateLogicalPlan` for `CTE_ANCHOR` and `RECURSIVE_UNION`, build a scoped `CteLogicalPropertiesMap` into `cons_ctx.cte_props` / `rec_ctx.cte_props` before recursing into `children[1]`, guaranteeing full CTE visibility even if a non-prewarmed call occurs.
     - For `CTE_SCAN` / `WORK_TABLE_SCAN`: read `rows = deriver.Derive(node).estimated_rows` and charge `rows * 0.1` (matching legacy `100.0 -> 10.0` at 100 rows).
     - For `FILTER`, `JOIN`, `AGGREGATE`, `INLJ`, `DISTINCT`, `SET_OP`, `RECURSIVE_UNION`: reuse `deriver.Derive(...)` for `estimated_rows` and `column_stats`, keeping `GET`'s `enable_seqscan` `+disable_cost` and all `CostParameters` intact.
   - **Physical CTE Stats Propagation in `ResolvePhysicalColumnSources` & `EstimatePhysicalNode` (C5)**:
     - Thread `const PhysicalCteStatsMap* cte_stats` into `ResolvePhysicalColumnSources` at **all 12 call sites** inside `EstimatePhysicalNode` and all recursive cases.
     - In `ResolvePhysicalColumnSources`:
       - `PhysicalPlanKind::CTE_ANCHOR`: compute `prod_srcs = ResolvePhysicalColumnSources(*anc.children[0], catalog, cte_stats)`, build an extended `PhysicalCteStatsMap` adding `cte_producers[anc.cte_id] = {anc.children[0]->estimated_rows, std::move(prod_srcs)}`, and recurse into `*anc.children[1]` with `&extended_map`! (Crucial whenever `Filter`/`HashJoin`/`MergeJoin`/`HashAgg` sits **above** a `PhysicalCteAnchorNode` after `LogicalSubquery` elimination!)
       - `PhysicalPlanKind::RECURSIVE_UNION`: inherit `ResolvePhysicalColumnSources(*ru.children[0], catalog, cte_stats)` with `ClearPinnedConstantsPhysical`!
       - `PhysicalPlanKind::CTE_SCAN` / `WORK_TABLE_SCAN`: look up `cte_stats->cte_producers[cte_id]` / `work_table_producers[cte_id]`.
     - In `EstimatePhysicalNode`: look up `PhysicalPlanKind::CTE_SCAN` / `WORK_TABLE_SCAN` in `ctx.physical_cte_stats` (`rows`, `rows * 0.1`, fallback `100.0 / 10.0`).
2. **`JoinOrder` (`src/optimizer/join_order.cpp`) (I6)**:
   - On `CTE_ANCHOR` and `RECURSIVE_UNION`: derive producer `LogicalProperties` strictly **AFTER** optimizing `children[0]` AND inserting any positional-restoration `LogicalProjection` (`join_order.cpp:844-899`), then pass `scoped_cte_props` into `children[1]`.
   - In `CollectInnerJoinRegion`: use one local `LogicalPropertyDeriver` per finalized `opt_leaf` to retrieve both `entry.est` and `entry.stat_map`.
   - In `OptimizeInnerJoinRegion` (`join_order.cpp:588-591`): after `intra_leaf_preds[lid]` mutates `leaves[lid].node` in place, evaluate `ResolveLogicalColumnStatMap(*leaves[lid].node, fresh_ctx)` with `fresh_ctx.logical_props = nullptr` (preserving `ctx.cte_props`) so mutated leaves never hit stale cache pointers.
3. **`IndexSelection` (`src/optimizer/index_selection.cpp`) (I6)**:
   - On `CTE_ANCHOR` and `RECURSIVE_UNION`: optimize `children[0]` first, derive its `LogicalProperties`, and pass `scoped_cte_props` into `children[1]`.
   - In `EstimateJoinBaselineForInlj`: reuse one local `LogicalPropertyDeriver` (preserving `ctx.cte_props`) instead of 4× subtree walks.
4. **`PhysicalPlanner` (`src/planner/physical_planner.cpp`) (I5)**:
   - At `Planner::CreatePhysicalPlan(root, ctx)` entry: construct one `LogicalPropertyDeriver root_deriver(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props)`, eagerly call `(void)root_deriver.Derive(root)` in one $O(N)$ pass, and bind `lctx.opt_ctx.logical_props = &root_deriver`.
   - Track scoped `CteLogicalPropertiesMap` and `PhysicalCteStatsMap` on `LowerContext` across `CTE_ANCHOR` and `RECURSIVE_UNION`.
   - **Logical-vs-Physical Row Parity Alignment (I5)**: On 1:1 lowered `PhysicalDistinctNode` (when `root_deriver.Derive(logical)` proves child is already unique or `known_empty`), `PhysicalHashAggNode`, `PhysicalSetOpNode`, and `PhysicalRecursiveUnionNode` (when `known_empty`), align `phys->estimated_rows` with `root_deriver.Derive(logical).estimated_rows` so `LowerJoinNode` Build/Probe selection agrees 100% with `JoinOrder`.
   - **`CompileSubqueryPhysicalPlan` Cache-Isolation Invariant**: when copying `sub_ctx = lctx.opt_ctx`, clear BOTH `sub_ctx.stats = nullptr` AND `sub_ctx.logical_props = nullptr`, while **preserving** `sub_ctx.cte_props` and `sub_ctx.physical_cte_stats`.
   - In `LowerJoinNode`: call `CostModel::ResolveLogicalColumnStatMap(*join.children[i], lctx.opt_ctx)`.

---

## 5. Verification Strategy

- **Unit Tests (`tests/unit/logical_properties_test.cpp`)**:
  1. `GET` / `INDEX_SCAN`: PK strict keys, nullable `UNIQUE` (`nulls_distinct = true`), MVCC `snapshot_read_ts < created_commit_ts`, unprojected `_rowid`, multi-range common-prefix non-nulls, NULL constant bound `known_empty`, point-lookup `max_one_row`.
  2. `FILTER` / `PROJECTION` / `SUBQUERY`: 3VL `RejectsNulls`, `UNIQUE` promotion via `IS NOT NULL`, constant stripping & `max_one_row`, `IsExactFdType` excluding `FLOAT8`/`INTERVAL`/`JSONB`/nested composites, `BoundOuterColRefExpr` & `VOLATILE` rejection, lossless injective cast key preservation, multi-alias projection remapping, Armstrong `Closure`/`Determines`.
  3. All 9 `JoinType`s + `INLJ` + `DEPENDENT_JOIN`: `LEFT`/`RIGHT` composite key `nulls_distinct` propagation (C1), `FULL` `max_one_row` 2-row counterexample (I1), `LEFT` `INLJ` non-null isolation (I2), `MatchesAtMostOneRow` under `=` vs `IS NOT DISTINCT FROM` & subquery/outer-ref guard (I3), 2VL vs 3VL `MARK` (incl. `R.known_empty`), `SINGLE`.
  4. `AGGREGATE` (including `WHERE FALSE ... GROUP BY ROLLUP(a)` non-empty 1-row proof, C2), `WINDOW` (`NTILE(nullable_col)` nullable vs `NTILE(4)` non-null, C3; `ROW_NUMBER()` strict keys), `DISTINCT` (unique child & `max_one_row`), `UNION` (2× 1-row != `max_one_row`, partial-stat merge), `SET_OP` (`max_one_row` & `INTERSECT` non-null union), `LIMIT 0/1` & `OFFSET` over `max_one_row`, `VALUES` (including 0-col `SELECT 1`).
  5. `CTE_ANCHOR -> CTE_SCAN`, `RECURSIVE_UNION -> WORK_TABLE_SCAN` (same `cte_id` namespace isolation), multi-consumer remapping, nested CTEs, decorrelated `__decorr_outer` CTEs, and `ResolvePhysicalColumnSources` with `Filter`/`HashJoin` **above** `PhysicalCteAnchorNode` (C5).
  6. Strict $O(N)$ cache-hit assertions (`cache_misses == node_count`, zero extra misses on repeated `Derive`/`EstimateLogicalPlan`) and `TableStats::row_count == 0` non-`known_empty` safety.
- **Integration Tests (`tests/integration/cte_stats_propagation_test.cpp`)**:
  1. Large materialized CTE (5,000 rows) joined with small table (20 rows): accurate `CteScan` `EXPLAIN` rows and small table on `HashJoin` Build side.
  2. Small CTE (5 rows) vs large CTE (2,000 rows) joined with indexed table: `IndexSelection` selects `INLJ` for small CTE and `HashJoin` for large CTE.
  3. Decorrelated correlated subqueries (`__decorr_outer` CTE): accurate post-filter `CteScan` rows and 100% result parity.
  4. CTE wrapped inside a derived table joined externally (`PhysicalHashJoin` above `PhysicalCteAnchor`, C5), expression subquery referencing outer CTE, recursive CTE, and `UNION`/`INTERSECT` end-to-end parity.
- **Final Verification Gate**: `cmake --build build -j 4` (0 warnings) + full `ctest -LE e2e` + full `ctest -L e2e`.
