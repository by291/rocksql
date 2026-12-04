# Phase 4.2b: Constraint-Driven Semantic Rewrites Design

- **Date**: 2026-12-04
- **Milestone**: Phase 4.2b of [Optimizer v2 Roadmap](2026-12-03-optimizer-v2-roadmap-and-refactoring.md)
- **Prerequisites**: Phase 4.1a (`OptimizerContext` + bounded Stage 2 fixed-point rewrite loop), Phase 4.1b (`LogicalProperties` memoized derivation: `unique_keys`, `non_null_bindings`, `functional_dependencies`, `max_one_row`, `known_empty`), Phase 4.2a (cross-boundary pushdown, EC range propagation, `OR` CNF factoring)
- **Status**: Hardened (Passed Independent `pro` Builder Check — Pending User Approval)

---

## 1. Intent & Why

Real-world OLTP and OLAP SQL queries routinely carry redundant relational work introduced by views, ORM-generated queries, star-schema joins, and defensive reporting patterns:

- Views joining dimension tables with `LEFT JOIN` even when the caller selects only fact-table columns.
- ORM / BI queries `INNER JOIN`ing a child table to a parent lookup table via a validated `FOREIGN KEY` when only child columns (or parent join-key columns) are projected.
- Defensive `SELECT DISTINCT` over inputs already guaranteed unique by a primary key, strict unique key, `GROUP BY`, or `LIMIT 1`.
- `GROUP BY pk, col1, col2, ...` queries (standard SQL / PostgreSQL functional-dependency grouping) that currently hash and compare every functionally dependent column inside `PhysicalHashAggNode` instead of hashing only the minimal determinant key.
- Partitioned-view / check-constrained scans (`WHERE status = 'archived'` against `CHECK (status IN ('open', 'closed'))`, or `WHERE amount < 0` against `CHECK (amount >= 0)`) that currently scan base tables even though the `CHECK` constraint proves zero rows can ever satisfy the query.

Phase 4.1b already built first-class, MVCC-aware `LogicalProperties` (`unique_keys`, `non_null_bindings`, `functional_dependencies`, `max_one_row`, `known_empty`). Phase 4.2b turns those logical properties and catalog constraints (`PRIMARY KEY`, `UNIQUE`, `FOREIGN KEY`, `NOT NULL`, `CHECK`) into **five sound, fault-safe, MVCC-snapshot-safe semantic logical rewrites** integrated cleanly into RockSQL's Stage 2 bounded fixed-point rewrite loop.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Redundant `LEFT JOIN` and symmetric `RIGHT JOIN` elimination**: Drop a `LEFT` (or `RIGHT`) join when the nullable side matches at most one row per preserved-side row via a `LogicalProperties` unique key (including PG `NULLS DISTINCT` unique keys under SQL `=` equi-join) and zero nullable-side bindings are referenced above the join.
2. **Redundant `INNER JOIN` elimination (`FK + NOT NULL`)**: Drop an `INNER JOIN` to a parent table when a snapshot-visible validated `FOREIGN KEY` links child -> parent on exact-equality equi-join columns, every child FK column is provably non-NULL (`LogicalProperties::non_null_bindings`), the parent side is an unfiltered base-table scan (guaranteeing every referenced parent key exists), and zero parent non-key columns are referenced above (substituting any references to parent key columns with the matching child FK columns).
3. **Redundant `DISTINCT` elimination**: Remove `LogicalDistinct` when its child's `LogicalProperties` guarantees strict `IS NOT DISTINCT FROM` uniqueness (`!nulls_distinct`) over `node->bindings` (or `max_one_row == true`).
4. **`GROUP BY` functional-dependency key pruning + PG-16 `any_value(x)`**: Register PostgreSQL 16's polymorphic `any_value(x)` aggregate function (`src/function/aggregate_functions.cpp`) and prune redundant `GROUP BY` columns functionally determined by a minimal key subset (`LogicalProperties::Determines`), converting referenced pruned columns into O(1) `any_value(col)` aggregates (preserving original `ColumnBinding`s) and dropping unreferenced redundant keys outright.
5. **`CHECK`-constraint contradiction pruning**: Bind table `CHECK` constraints once in `Binder` (`BoundBaseTableRef -> LogicalGet` / `LogicalIndexScan`, respecting strict acyclic layering) and fold provably unsatisfiable scans (equality, range, `IN`, `IS NULL`, `OR` branches, and multi-column inequality contradictions against `CHECK`) to empty `LogicalValues`.
6. **MVCC Snapshot Visibility & Plan Cache Safety**: Add backward-compatible `created_commit_ts` to `CheckConstraintDef` and `ForeignKeyConstraintDef` (matching `IndexCatalogEntry::created_commit_ts`) so pre-existing `REPEATABLE READ` / `SERIALIZABLE` snapshots never rely on constraints added after their `snapshot_read_ts`, and gate Prepared Generic Plan Cache reuse accordingly.

### Non-Goals
- Multi-hop / transitive `INNER JOIN` FK elimination in a single step (handled naturally across iterations of the Stage 2 fixed-point rewrite loop as each leaf FK join is pruned).
- General SMT / SAT theorem proving over arbitrary `CHECK` expressions (e.g., non-linear arithmetic, regex, JSONB path predicates, UDFs). Phase 4.2b targets exact, decidable contradiction classes (constant/range/interval bounds, `IS NULL` / `IS NOT NULL`, `IN` / `NOT IN`, `AND` / `OR` / `NOT` boolean combinations, and EC-derived cross-column inequalities `a < b`).
- `DISTINCT ON` (not yet in RockSQL) or `GROUPING SETS` / `ROLLUP` / `CUBE` key pruning (explicitly excluded; `GROUP BY` FD pruning applies strictly to standard single-set `grouping_sets.empty()` aggregates).
- Eager Aggregation, Window Top-N, or cost-based CTE inlining (Phase 4.5a).

### Anti-Goals (Failure Modes Explicitly Prevented)
- **NEVER** drop a join, `DISTINCT`, or scan if doing so suppresses a guaranteed runtime error (`division by zero`, invalid cast, `21000` scalar subquery cardinality error) or alters `VOLATILE` side-effect counts (`nextval()`, `random()`).
- **NEVER** violate strict acyclic layering (`optimizer/` MUST NOT include `parser/` or `binder/binder.hpp`).
- **NEVER** apply an `ALTER TABLE ADD CHECK` / `ADD FOREIGN KEY` constraint to an older MVCC snapshot (`snapshot_read_ts < created_commit_ts`), or poison the Prepared Plan Cache with a snapshot-dependent plan.
- **NEVER** break `UPDATE` / `DELETE` / `SELECT ... FOR UPDATE` (`LOCK_ROWS`) target-table semantics or row-locking keys.
- **NEVER** violate exact-representation equality for non-exact types (`FLOAT8` `-0.0`/`+0.0`, `INTERVAL` `'1 day'`/`'24 hours'`, `NUMERIC` scale `'1.0'` vs `'1.00'` when substituting FK parent key columns into projections, `JSONB`).
- **NEVER** introduce infinite oscillation in Stage 2's fixed-point rewrite loop.

---

## 3. Approaches Considered

### Decision 1: `GROUP BY` Functional-Dependency Pruning Representation

| Approach | Summary | Trade-offs |
| :--- | :--- | :--- |
| **Approach A (Selected)** | Register PG-16 standard polymorphic `any_value(x)` aggregate in `FunctionRegistry` (`src/function/aggregate_functions.cpp`). Convert referenced redundant `GROUP BY` columns into `any_value(expr)` while preserving their `ColumnBinding`; drop completely unreferenced redundant keys. | Covers the #1 real-world pattern (`SELECT d.id, d.name, COUNT(*) FROM dept d GROUP BY d.id, d.name`), works on ALL RockSQL types (`TEXT`, `ARRAY`, `STRUCT`, `JSONB`, `BOOL`, `NUMERIC`, etc.) with O(1) first-value capture (zero comparisons), supports parallel `combine` and HashAgg spill, and exposes standard PG-16 `ANY_VALUE(expr)` SQL syntax. Small localized addition (~140 LoC in `aggregate_functions.cpp`). |
| **Approach B (Rejected)** | Do not add `any_value`; only drop redundant `GROUP BY` keys unreferenced above `LogicalAggregate` (or rewrite to `MIN(expr)` for orderable types). | Misses the primary SQL pattern (`SELECT pk, col, agg(...) GROUP BY pk, col`), cannot handle non-orderable types (`JSONB`, `ARRAY`/`STRUCT` without order), and `MIN` performs unnecessary comparisons on every row. |

### Decision 2: `CHECK` Constraint Binding & Layering

| Approach | Summary | Trade-offs |
| :--- | :--- | :--- |
| **Approach 1 (Selected)** | Bind table `CHECK` constraints once in `Binder` onto `BoundBaseTableRef::check_constraints` (reusing existing `BindTableCheckConstraints`, carrying each constraint's `created_commit_ts`) -> propagate onto `LogicalGet::check_constraints` (and `LogicalIndexScan`). Optimizer reads pure `BoundExpr`s with zero parser/binder dependency. | Strictly respects RockSQL's acyclic layering, binds each table's checks once per query, handles column bindings natively under `table_index`, and composes cleanly with `CloneTableRef` / view expansion / `SignatureHasher`. |
| **Approach 2 (Rejected)** | Parse and bind `CheckConstraintDef::expr_sql` inside `src/optimizer/`. | Violates acyclic layering (`optimizer` depending on `parser` and `binder`), re-parses SQL on every rewrite iteration, and duplicates binder scope setup. |

### Decision 3: MVCC Snapshot Visibility of `CHECK` & `FOREIGN KEY`

| Approach | Summary | Trade-offs |
| :--- | :--- | :--- |
| **Approach 1 (Selected)** | Add optional backward-compatible `uint64_t created_commit_ts = 0` to `CheckConstraintDef` and `ForeignKeyConstraintDef`, stamped atomically on `ALTER TABLE ADD CHECK` / `ADD FOREIGN KEY` commit (identical to `IndexCatalogEntry::created_commit_ts`). Gate optimizer rewrites on `created_commit_ts <= ctx.snapshot_read_ts` and extend `Session` Generic Plan Cache visibility checks (`AnyConstraintOrIndexHiddenBySnapshot` / `max_constraint_created_commit_ts`). | Eliminates the `REPEATABLE READ` / `SERIALIZABLE` historical-snapshot hazard completely, matches RockSQL's existing `IndexCatalogEntry` architecture, and stays 100% backward compatible with existing persisted catalog JSON (`0` when absent). |
| **Approach 2 (Rejected)** | Assume all catalog `CHECK`/`FK` constraints hold for every snapshot. | Unsound if a concurrent `REPEATABLE READ` transaction started before `UPDATE + ALTER TABLE ADD CHECK/FK` committed and later executes a `SELECT` seeing the new catalog against old row versions. |

---

## 4. Detailed Architecture & Soundness Specifications

### 4.1 Pipeline Integration (`src/optimizer/optimizer.{hpp,cpp}`)

Introduce a dedicated pass **`ApplyConstraintRewritesInPlan(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx)`** in new files `src/optimizer/constraint_rewrites.{hpp,cpp}` and wire it into **Stage 2** of `Optimizer::Optimize`:

```
Stage 2 Bounded Fixed-Point Rewrite Loop (up to max_rewrite_iterations):
  1. outer_join_simplification (`outer_join_simplify.cpp`)
  2. predicate_pushdown        (`predicate_pushdown.cpp`)
  3. equivalence_classes       (`equivalence_class.cpp`)
  4. constraint_rewrites       (`constraint_rewrites.cpp`)  <-- NEW (Phase 4.2b)
  5. constant_folding          (`constant_folding.cpp`)
```

**Why this exact position in Stage 2?**
- Runs **after** `outer_join_simplification`, `predicate_pushdown`, and `equivalence_classes`:
  - `LEFT JOIN` reduced to `INNER JOIN` by `outer_join_simplification` becomes eligible for FK `INNER JOIN` elimination.
  - Predicates pushed down onto base scans (`LogicalFilter(LogicalGet)`) and EC-propagated bounds/equalities are immediately visible to `CHECK`-constraint contradiction pruning and `LogicalProperties` (`non_null_bindings`, `unique_keys`, `functional_dependencies`).
- Runs **before** `constant_folding`:
  - Empty `LogicalValues` produced by `CHECK`-constraint contradiction pruning are immediately propagated upward by `constant_folding` (folding empty joins, `LIMIT`, `UNION`, etc.).
- Participates in the **fixed-point loop**:
  - Eliminating a redundant `LEFT`/`INNER` join or `DISTINCT` exposes new single-table filters, unlocks further FK `INNER JOIN` elimination (multi-hop chains `orders -> customers -> regions`), and may expose new `unique_keys` for an enclosing `DISTINCT` or `GROUP BY`.
- **Single `LogicalPropertyDeriver` per pass invocation**: `ApplyConstraintRewritesInPlan` creates a `LogicalPropertyDeriver(ctx.catalog, ctx.snapshot_read_ts)` over immutable tree snapshots and re-derives cleanly after structural mutations so no stale `LogicalProperties` pointer is ever consulted.
- **Pass Toggle**: No new user-facing GUC is required (all five rewrites are strictly semantic-preserving logical transformations); `OptimizerConfig::enable_constraint_rewrites = true` is added internally for targeted unit/A-B parity testing.

---

### 4.2 MVCC `created_commit_ts` / `not_null_commit_ts` for `CHECK`, `FOREIGN KEY` & `NOT NULL`

#### Catalog Types & Codec (`src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`)
- Add `uint64_t created_commit_ts = 0;` to `CheckConstraintDef` and `ForeignKeyConstraintDef`, and `uint64_t not_null_commit_ts = 0;` to `ColumnDef`:
  - `CREATE TABLE`: remains `0` (table created atomically with constraints; no pre-existing rows can violate them).
  - `ALTER TABLE ADD CHECK` / `ADD FOREIGN KEY` / `SET NOT NULL` / `ADD COLUMN` (with inline `CHECK`, `FOREIGN KEY`, or `NOT NULL`): staged with timestamp `0` inside the altering transaction's overlay (RYOW visible to the altering transaction itself), and tracked in `TableOverlayMutationFlags`:
    - `std::vector<std::string> newly_added_check_names;`
    - `std::vector<uint32_t> newly_added_fk_ids;`
    - `std::vector<uint32_t> newly_set_not_null_col_ids;`
    - On `DROP NOT NULL`, reset `col.not_null_commit_ts = 0` and erase `col_id` from pending stamp sets.
  - On commit (`Catalog::PrepareTxnOverlayCommit` -> `CatalogCommitPlan` -> `Catalog::SerializeStampedTableForCommit` + `Catalog::ApplyTxnOverlayCommit`):
    - Stamp `chk.created_commit_ts = effective_commit_ts` for every surviving newly added check name (including inline `ADD COLUMN ... CHECK`).
    - Stamp `fk.created_commit_ts = effective_commit_ts` for every surviving newly added `fk_id` (including inline `ADD COLUMN ... REFERENCES`).
    - Stamp `col.not_null_commit_ts = effective_commit_ts` for every surviving `SET NOT NULL` `col_id`.
    - Persist `"created_commit_ts"` / `"not_null_commit_ts"` in `catalog_codec.cpp` JSON (optional on read, defaults to `0` when absent for full backward compatibility).
  - **`LogicalProperties` Integration (`src/optimizer/logical_properties.cpp`)**:
    - `PopulateBaseTableScanConstraints` adds schema `NOT NULL` columns to `non_null_bindings` ONLY when `!col.nullable && col.not_null_commit_ts <= snapshot_read_ts` (matching `idx.created_commit_ts <= snapshot_read_ts` for unique indexes!).
- **Plan Cache Safety (`src/server/session.{hpp,cpp}`)**:
  - Extend `max_index_created_commit_ts` -> `max_meta_created_commit_ts` (taking max over referenced tables' `min_compatible_read_ts`, `indexes[i].created_commit_ts`, `check_constraints[i].created_commit_ts`, `foreign_keys[i].created_commit_ts`, and `columns[i].not_null_commit_ts`).
  - Extend `AnyIndexHiddenBySnapshot` -> `AnyMetadataHiddenBySnapshot` checking all five timestamps against `snapshot_read_ts`. Including `tbl->min_compatible_read_ts` guarantees that even if Rewrite 5 folds a scan to empty `LogicalValues`, an older `REPEATABLE READ` snapshot (`read_ts < min_compatible_read_ts`) will NEVER reuse a folded Generic Plan and bypass `40001 SERIALIZATION_FAILURE`!

---

### 4.3 `any_value(x)` Aggregate Function (`src/function/aggregate_functions.cpp`)

Register PostgreSQL 16-compatible polymorphic `any_value` aggregate:
- **SQL signature**: `any_value(anyelement) -> anyelement` (arity: `min_args = 1`, `max_args = 1`, `allow_star = false`).
- **Bind (`BindAnyValueAgg`)**:
  - Accepts **any** RockSQL `LogicalType` (scalars, `NUMERIC`, `TEXT`, `BOOL`, `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`INTERVAL`, `JSONB`, `ARRAY`, `STRUCT`).
  - Returns exact input `arg->return_type` (with `SQL_NULL` + unresolved `$N` parameter inference matching `BindMinMaxAgg`).
- **State (`AnyValueState`)**:
  ```cpp
  struct AnyValueState {
    bool has_value = false;
    Value value;
  };
  ```
- **Execution (`Init`, `Update`, `Combine`, `Finalize`, `Destroy`, `Serialize`, `Deserialize`, `DynamicBytes`)**:
  - `Init`: placement-new `AnyValueState{}`.
  - `Update`: if `st->has_value` is already `true` OR `arg_vecs[0]->IsNull(row_idx)` -> O(1) immediate no-op! Otherwise `st->value = arg_vecs[0]->GetValue(row_idx); st->has_value = true;`.
  - `Combine(dst, src)`: if `!dst->has_value && src->has_value`, copy `src->value` into `dst->value` and set `dst->has_value = true`.
  - `Finalize`: if `st->has_value`, emit `st->value` into output vector (preserving exact type, including `ARRAY`/`STRUCT`/`NUMERIC`); else emit `NULL`.
  - `Destroy`: explicit `st->~AnyValueState()`.
  - `Serialize` / `Deserialize`: 1-byte `has_value` flag + canonical binary encoding of `Value` (reusing existing `Value` / `RowCodec` single-value serialization helpers so ALL types including `TEXT`, `JSONB`, `NUMERIC`, `ARRAY`, `STRUCT` round-trip bit-identically across HashAgg spill and parallel merge).
  - `DynamicBytes`: returns heap footprint of `st->value` when `has_value` is true (so `work_mem` spill tracking is accurate for large `TEXT`/`ARRAY`/`STRUCT`/`JSONB` values).
- **Empty group behavior**:
  - Global `SELECT any_value(x) FROM empty_t` -> 1 row with `NULL` (matches PG 16).
  - Grouped `GROUP BY`: only non-empty groups exist; if all rows in a group have `x IS NULL`, returns `NULL`.

---

### 4.4 Rewrite 1: Redundant `LEFT` & Symmetric `RIGHT` Join Elimination

#### Trigger Pattern
A `LogicalJoin` node `J` with `join_type == JoinType::LEFT` (preserved = `left`, nullable = `right`) or `join_type == JoinType::RIGHT` (preserved = `right`, nullable = `left`). Let `P` = preserved child, `N` = nullable child.

#### Strict Soundness Preconditions (ALL must hold)
1. **Zero nullable-side references above `J`**: No `ColumnBinding` in `N->bindings` is in `needed_bindings` (the top-down set of bindings referenced by any ancestor operator, including root output, `LOCK_ROWS` PK bindings, DML targets, `LogicalDependentJoin::correlated_bindings`, `LogicalUpdate`/`LogicalDelete` `RETURNING` bindings, or surviving `BoundSubqueryExpr`s).
2. **No `LOCK_ROWS` or DML write target in `N`**: `N` is not protected by `preserve_all` (e.g., `SELECT ... FOR UPDATE OF right_tbl`).
   - *DML `UPDATE ... FROM` / `DELETE ... USING` with `has_returning`*: Whenever `LogicalUpdate`/`LogicalDelete` has `has_from_clause && has_returning`, `needed_bindings` tracks only the `extra_returning_bindings` actually referenced by the enclosing `RETURNING` `LogicalProjection`; after rewriting `children[0]`, `ConstraintRewrites` immediately compacts `LogicalUpdate`/`LogicalDelete`'s `bindings`/`schema` suffix (`[user_cols..]`) to drop any eliminated `N->bindings` so `PhysicalPlanner` never encounters a missing `extra_returning_bindings` entry!
3. **At-most-one-match guarantee (`UniqueKey` or `max_one_row`)**:
   - Let `N_props = deriver.Derive(*N)`.
   - Either `N_props.max_one_row == true` (e.g., `LIMIT 1`, ungrouped `Aggregate`, 1-row `VALUES`), **OR**:
   - Extract all top-level conjunctive equi-join predicates `lhs_expr = rhs_expr` from `J.condition` (flattened `AND` conjuncts) where:
     - One side is a direct `BoundColumnRefExpr` referencing a binding `n_col ∈ N->bindings`,
     - The other side references ONLY bindings in `P->bindings` (or constants, zero `N->bindings`), is non-volatile, subquery-free, and fault-free (`!MayRaiseRuntimeError`),
     - The operator is strict SQL equality `BinaryOp::EQ` (NOT `IS NOT DISTINCT FROM` when the key has `nulls_distinct == true`! Note: if `IS NOT DISTINCT FROM` is used, only a `!nulls_distinct` key qualifies; for SQL `=`, BOTH strict and `nulls_distinct == true` keys qualify because SQL `NULL = anything` evaluates to `UNKNOWN`, matching 0 rows!).
   - Collect the set `matched_n_cols` of `n_col` matched by such SQL `=` conjuncts (and `matched_strict_n_cols` for `IS NOT DISTINCT FROM`).
   - Require `N_props.HasUniqueKeySubsetOf(matched_n_cols, /*require_strict=*/false)` (or `require_strict=true` if any key column relied on `IS NOT DISTINCT FROM`).
4. **Effect & Fault Safety**:
   - **Join condition (`J.condition`)**: Must NOT contain any `VOLATILE` scalar function, `BoundSubqueryExpr`, or `MayRaiseRuntimeError` expression! (Because in SQL, `LEFT JOIN ... ON a.id = b.id AND 10 / a.y > 1` can raise `22012` when `b` is non-empty; dropping `J` would silently swallow the error or suppress `nextval()`.)
   - **Nullable subtree (`N`)**: Must NOT contain any `VOLATILE` scalar function, `BoundSubqueryExpr`, or `MayRaiseRuntimeError` expression anywhere in `N` (e.g., `LEFT JOIN (SELECT id FROM t WHERE 10 / x > 1) sub` or `LEFT JOIN (SELECT nextval('s') AS id) sub` or `LEFT JOIN (SELECT (SELECT x FROM multi_row_t) AS id)` which could throw `21000`!).
   - **Aggregate overflow guard**: Because `MayRaiseRuntimeError` does not inspect `BoundAggExpr`, a `LogicalAggregate` inside `N` is permitted ONLY when `agg.aggregates.empty()` (pure `GROUP BY` deduplication) OR every `BoundAggExpr` is in the non-overflowing allow-list (`min`, `max`, `bool_and`, `bool_or`, `any_value`) with pure, `!MayRaiseRuntimeError`, non-volatile, subquery-free arguments and `FILTER` expressions! (`SUM`/`AVG`/`COUNT`/`STRING_AGG`/`ARRAY_AGG` can throw `22003` or allocate unboundedly, so they block elimination.)
   - **Allowed subtree operators**: Allow `GET`, `INDEX_SCAN`, `VALUES`, `FILTER`, `PROJECTION`, `SUBQUERY`, `AGGREGATE` (guarded as above), `DISTINCT`, `SORT`, `LIMIT`, `JOIN`, `UNION`, `SET_OP`; conservatively disallow `CTE_SCAN`, `WORK_TABLE_SCAN`, `TABLE_FUNC`, `RECURSIVE_UNION`, `VIRTUAL_SCAN`, `DEPENDENT_JOIN`, `WINDOW`, `LOCK_ROWS`, and DML nodes inside `N`.

#### Transformation
- Replace `J` directly with `P`!
- Because `N->bindings` is completely unreferenced above `J`, and every surviving expression above `J` resolves columns via position-independent `ColumnBinding`, **no parent remapping is required** (while pass-through parents like `FILTER`/`SORT`/`LIMIT`/`WINDOW` refresh `schema`/`bindings` as recursion unwinds, and `LogicalUpdate`/`LogicalDelete` with `has_from_clause && has_returning` compact their `extra_returning_bindings` suffix in lockstep). Positional-boundary parents (`UNION`, `SET_OP`, `SUBQUERY`, `DISTINCT`, root) mark all their output bindings in `needed_bindings`, naturally preventing elimination whenever `N` contributes to positional output.

---

### 4.5 Rewrite 2: Redundant `INNER JOIN` Elimination (`FK + NOT NULL`)

#### Trigger Pattern
A `LogicalJoin` node `J` with `join_type == JoinType::INNER` connecting child side `C` and parent side `R` (checked symmetrically for `(left=C, right=R)` and `(left=R, right=C)`).

#### Strict Soundness Preconditions (ALL must hold)
1. **Parent side `R` is an unfiltered, pure, fault-free base-table scan**:
   - `R` is a bare `LogicalGet` over `parent_table`, possibly wrapped only by passthrough `LogicalSubquery` / `LogicalProjection` with no `LogicalFilter`, `LogicalLimit`, `LogicalAggregate`, `LogicalDistinct`, or inner `LogicalJoin`!
   - **Projection safety & direct column passthrough on `R`**: Every expression in any wrapper `LogicalProjection` on `R` (including currently unreferenced columns, since Stage 2 runs before Stage 4 `ColumnPruner`) MUST be pure, `!MayRaiseRuntimeError`, non-volatile, and subquery-free; and every FK parent key binding `r_bind[i]` MUST trace directly through `BoundColumnRefExpr` passthroughs (never a computed expression) to `parent_table`'s corresponding `ref_col_ids[i]`.
   - Why unfiltered? Any filter on `R` (e.g., `WHERE parent.active = TRUE`) could drop rows referenced by `C`'s FK, making the `INNER JOIN` selective rather than cardinality-preserving!
2. **Child side `C` exposes base columns of a `child_table` carrying a snapshot-visible `ForeignKeyConstraintDef`**:
   - Trace each equi-join binding `c_bind[i]` on `C` directly through `BoundColumnRefExpr` passthroughs across transparent `INNER` / `LEFT` (preserved side) / `FILTER` / passthrough `PROJECTION` / `SUBQUERY` / `SORT` nodes to its originating `LogicalGet` (`child_get`) on `child_table`.
   - Find a `ForeignKeyConstraintDef fk` in `child_table->foreign_keys` such that:
     - **MVCC visibility**: `fk.created_commit_ts <= ctx.snapshot_read_ts` AND `parent_table->min_compatible_read_ts <= ctx.snapshot_read_ts`!
     - `fk.ref_table_id == parent_table->table_id`.
     - `fk.col_ids.size() == fk.ref_col_ids.size() && !fk.col_ids.empty()`.
     - All `fk.col_ids` map to bindings originating from the **same** `child_get->table_index` instance (so two different scans of `child_table` cannot be mixed into one FK!).
     - Self-referential FK (`child_table->table_id == parent_table->table_id`, e.g., `emp e JOIN emp mgr ON e.mgr_id = mgr.id`) works seamlessly because `e` and `mgr` have distinct `table_index` values.
3. **Exact equi-join match & zero extra join predicates**:
   - Flatten `J.condition` into `AND` conjuncts.
   - Require ALL conjuncts of `J.condition` to be the exact `k = fk.col_ids.size()` FK equality predicates `c_bind[i] = r_bind[i]` (direct `BoundColumnRefExpr` on both sides, strict `BinaryOp::EQ`, exact identical `LogicalType` `c_col_type == r_col_type` — including identical `(precision, scale)` for `NUMERIC(p, s)` — with zero `BoundCastExpr`!). Any `C`-only conjuncts were already pushed into `C` by `PredicatePushdown` immediately before `ConstraintRewrites`.
4. **All child FK bindings are provably `NOT NULL`**:
   - Let `C_props = deriver.Derive(*C)`.
   - For EVERY `i ∈ [0, k)`: `C_props.IsNonNull(c_bind[i]) == true`!
   - `LogicalProperties::non_null_bindings` captures BOTH MVCC-visible schema `NOT NULL` (`col.not_null_commit_ts <= snapshot_read_ts`) AND query-level predicates (`WHERE child.dept_id IS NOT NULL`, `WHERE child.dept_id > 0`, etc.) — and automatically resets nullability on the nullable side of an outer join.
5. **Parent-side column usage & substitution safety**:
   - Every binding `r ∈ R->bindings` that appears in `needed_bindings` MUST be one of the `k` FK parent key bindings `{r_bind[0], ..., r_bind[k-1]}`! If ANY non-key column of `R` (e.g., `dept.name`) is referenced above `J`, do NOT eliminate `J`.
   - Furthermore, if any `r_bind[i]` IS referenced above `J`, require:
     - **`IsExactFdType(c_col_type)`** (true for `INT4`/`INT8`/`TEXT`/`BOOL`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`, and identical-`(p,s)` fixed-scale `NUMERIC(p, s)` in RockSQL; false for `FLOAT8` `-0.0`/`+0.0`, `INTERVAL` `'1 day'`/`'24 hours'`, `JSONB`). Mismatched `NUMERIC(10, 2)` vs `NUMERIC(10, 4)` is already excluded by `c_col_type == r_col_type` and direct-`BoundColumnRefExpr`.
     - **No `LOCK_ROWS` (`FOR UPDATE OF parent`) or DML target locks `R`**.
     - **DML `UPDATE ... FROM ... RETURNING` barrier**: Under `LogicalUpdate` with `has_from_clause && has_returning`, `PhysicalUpdate` emits post-`SET` `new_row` for target columns `[0..user_cols)` while `extra_returning_bindings` emits pre-update `FROM` columns (and `BuildSlotMap` rejects duplicate bindings). Therefore, NEVER substitute `r_bind[i] -> c_bind[i]` into `LogicalUpdate`/`LogicalDelete`'s `extra_returning_bindings` or `RETURNING` projection: if ANY `r ∈ R->bindings` is referenced by `RETURNING`, block `R` elimination! (When `R` is NOT referenced by `RETURNING`, `R` MAY be eliminated and `LogicalUpdate`/`LogicalDelete`'s `bindings`/`schema` suffix is compacted in lockstep; substituting `r_bind[i] -> c_bind[i]` in `UPDATE`'s `SET` expressions or `WHERE` filter remains safe when `RETURNING` does not read `R`.)
     - **Correlated scope barrier (`BoundSubqueryExpr` & `LogicalDependentJoin`)**: If any `r ∈ R->bindings` is in an ancestor `LogicalDependentJoin::correlated_bindings` OR any ancestor above `J` contains a surviving `BoundSubqueryExpr`, block substitution (require `needed_bindings ∩ R->bindings == ∅`).
6. **Parent-side uniqueness**:
   - Explicitly verify `R_props.HasUniqueKeySubsetOf(matched_r_cols, /*require_strict=*/false)` as defense-in-depth! Because `c_bind[i]` is `NOT NULL` and `r_bind[i] = c_bind[i]` matches a unique key on `R`, EVERY row of `C` matches **EXACTLY ONE** row of `R` (never 0, never >= 2)!

#### Transformation
- Replace `J` with `C`.
- If any `r_bind[i]` was referenced above `J`, return the binding substitution map `r_bind[i] -> c_bind[i]` up the recursion and apply `SubstituteColumnBindings` on ancestor expressions as recursion unwinds (up to the nearest `LogicalProjection` / `LogicalAggregate` / `LogicalSubquery` boundary where `r_bind[i]` goes out of scope).
- **Column Alias & Positional-Order Preservation**: Because `SELECT d.id FROM emp e JOIN dept d ON e.dept_id = d.id` has a `LogicalProjection` above the join whose `schema[0].name == "id"` is preserved independently of the expression's `ColumnBinding`, substituting `d.id -> e.dept_id` inside `LogicalProjection::expressions` preserves the exact output column name `"id"`! If `J` sits directly under a positional boundary without `LogicalProjection` (`parent_requires_positional_order == true`), block elimination whenever `needed_bindings ∩ R->bindings` is non-empty.

---

### 4.6 Rewrite 3: Redundant `DISTINCT` Elimination

#### Trigger Pattern
A `LogicalDistinct` node `D` with child `child = D->children[0]`.

#### Strict Soundness Preconditions (ALL must hold)
1. Let `child_props = deriver.Derive(*child)`.
2. Let `out_set = unordered_set(D->bindings)` (same as `child->bindings`).
3. Require **`child_props.HasUniqueKeySubsetOf(out_set, /*require_strict=*/true)`**!
   - Crucially, `require_strict = true` enforces:
     - `child_props.max_one_row == true` (e.g., `LIMIT 1`, ungrouped `Aggregate`, 0/1-row `VALUES`), **OR**
     - There exists a `UniqueKey K` in `child_props.unique_keys` with **`!K.nulls_distinct`** and `K.columns ⊆ out_set` (e.g., `PRIMARY KEY`, `UNIQUE` where all key columns are in `non_null_bindings`, output of `LogicalAggregate` / `LogicalDistinct` / `UNION DISTINCT` / `INTERSECT` / `EXCEPT`).
   - A PG `NULLS DISTINCT` unique constraint with a nullable column (`K.nulls_distinct == true`) does **NOT** trigger `DISTINCT` elimination, because multiple `(NULL, ...)` rows can coexist in the table and `SELECT DISTINCT` MUST collapse them into one `NULL` row!
   - Non-exact types (`FLOAT8` `-0.0`/`+0.0`, `INTERVAL`, `JSONB`) are already handled soundly by `LogicalProperties` (`LogicalAggregate` / `UniqueKey` strictness).

#### Transformation
- Replace `D` with `std::move(D->children[0])`.
- Exact `(schema, bindings)` are preserved identically.

---

### 4.7 Rewrite 4: `GROUP BY` Functional-Dependency Key Pruning

#### Trigger Pattern
A `LogicalAggregate` node `A` with:
- Standard single-set grouping: **`A.grouping_sets.empty()`** and **`A.grouping_func_args.empty()`** (never touch `ROLLUP` / `CUBE` / `GROUPING SETS` / `GROUP BY ()` with `GROUPING(...)`).
- `A.group_by.size() >= 2` (at least two grouping expressions).

#### Strict Soundness Preconditions & Minimal Key Selection
1. Let `child_props = deriver.Derive(*A.children[0])`.
2. **Direct column references only**: Map each `i ∈ [0, A.group_by.size())` where `A.group_by[i]` is a direct `BoundColumnRefExpr` (valid `ColumnBinding b_i`) and `!MayRaiseRuntimeError(A.group_by[i])` / non-volatile / subquery-free. Non-column-ref grouping expressions (like `a + 1`) are ALWAYS kept as-is in `kept_group_by` (never pruned).
3. **Greedy left-to-right minimal determinant selection**:
   - Maintain `kept_indices` (initially all indices `[0..g-1]`).
   - Also check duplicate grouping columns first: if `group_by[j]` is a `BoundColumnRefExpr` with the same `ColumnBinding` as an earlier kept `group_by[i]`, `j` is trivially determined by `{i}`!
   - Iterate candidate index `j` from right to left (`g - 1` down to `0`) — keeping left-most key columns (typically the PK in `GROUP BY d.id, d.name, d.region`):
     - Require `group_by[j]` is a direct `BoundColumnRefExpr` with binding `b_j` AND `kept_indices.size() >= 2` (NEVER prune `group_by` down to 0 keys! Reducing a grouped aggregate `GROUP BY c` to an ungrouped aggregate `GROUP BY ()` would illegally synthesize 1 row on empty input instead of 0 rows!).
     - Let `remaining_col_bindings` = set of `ColumnBinding`s of all direct-column-ref items in `kept_indices \ {j}`.
     - Check **`child_props.Determines(remaining_col_bindings, b_j, A.children[0]->bindings)`**.
     - **Important exact-type / representation safety check**:
       - Suppose `b_j` has a non-exact type (e.g., `FLOAT8`, `INTERVAL`, `JSONB`, `NUMERIC` with differing scales). When is pruning `b_j` sound?
       - If `remaining_col_bindings` contains a strict `UniqueKey` of the relation that produced `b_j` (or `remaining_col_bindings` determines `b_j` via `LogicalProperties::Determines` — wait: in `LogicalProperties`, `Closure` derives `K -> all_bindings` for strict `UniqueKey K` and only exact-type FDs from equality/expression FDs!).
       - Double-check: if `b_j` is `FLOAT8` and determined by `PRIMARY KEY d.id` on `dept`, every row in a `d.id` group has the **exact same row** from `dept`, so `d.f` has identical bits (`-0.0` vs `+0.0`). What if `b_j` is `FLOAT8` and determined by `WHERE f = 0.0` (`{} -> {f}`)? `LogicalProperties` ALREADY refuses to emit `{} -> {f}` for non-exact types (`IsExactFdType(FLOAT8) == false`)!
       - What about `NUMERIC`? Verify `IsExactFdType(NUMERIC)` in `logical_properties.cpp`! If `IsExactFdType(NUMERIC)` is true, wait: `1.0::numeric = 1.00::numeric` in SQL, and in `GROUP BY x` (`1.0` and `1.00` fall into the same group anyway), while `1.0::text != 1.00::text`. If `b_j` is determined by a strict `UniqueKey` of the same table, every row in the group comes from one row so scale is identical; if `b_j` is determined by `WHERE num = 1.0` (`{} -> {num}`), two rows could have `1.0` and `1.00` — still, `GROUP BY a, num` would put `1.0` and `1.00` in the SAME group under SQL `=` anyway, and `any_value(num)` picks one valid representative just like `HashAgg`'s group key does! So `Determines` is 100% sound for `GROUP BY`!
     - If `Determines(...)` is `true`, remove `j` from `kept_indices` and add `j` to `pruned_indices`!

#### Transformation
If `pruned_indices` is non-empty:
1. Lookup `const AggregateFunction* any_val_fn = FunctionRegistry::Instance().LookupAggregate("any_value");` (assert non-null).
2. Partition `pruned_indices` into:
   - **Unreferenced above `A`** (`!needed_bindings.contains(A.bindings[j])`): drop completely from `group_by`, `schema`, and `bindings`!
   - **Referenced above `A`** (`needed_bindings.contains(A.bindings[j])`): move out of `group_by` and append a new `BoundAggExpr(any_val_fn, A.group_by[j]->return_type, {std::move(A.group_by[j])})` to `A.aggregates`, moving its original `A.schema[j]` and `A.bindings[j]` into the matching new `aggregates` slot!
3. **Output Layout Invariant**:
   - `LogicalAggregate` / `PhysicalHashAggNode` outputs `[kept_group_by..., orig_aggregates..., any_value_aggregates...]`, with `A.schema` and `A.bindings` rearranged in exact lockstep so every surviving binding `B` remains identical!
   - If the immediate parent of `A` requires positional output order (`parent_requires_positional_order == true`, e.g., root, `SUBQUERY`, `UNION`, `SET_OP`, `DISTINCT`, `CTE_ANCHOR`, `RECURSIVE_UNION`), wrap `A` in a passthrough `LogicalProjection` restoring the exact original `(schema, bindings)` order (skipping dropped unreferenced columns only if the parent does NOT require them — actually if `parent_requires_positional_order == true`, all `A.bindings` are in `needed_bindings`, so none are dropped and the passthrough `LogicalProjection` restores the exact original column order!).
   - When the parent is `LogicalProjection` / `LogicalFilter` / `LogicalSort` / `LogicalJoin` (99%+ of queries), NO wrapper projection is inserted at all!
4. **Physical Order Interaction**:
   - Note: `LogicalAggregate` is always lowered to `PhysicalHashAggNode` (unordered hash output) in RockSQL today, so pruning redundant `group_by` keys never loses any ordering property and strictly reduces hash-table key size, hashing cost, and spill tuple width.

---

### 4.8 Rewrite 5: `CHECK`-Constraint Contradiction Pruning

#### Step 1: Binding `CHECK` Constraints in `Binder` (`BoundBaseTableRef` / DML -> `LogicalGet`)
- Add `uint64_t created_commit_ts = 0;` on `BoundCheckConstraint` (`src/binder/bound_stmt.hpp`), populated directly from `CheckConstraintDef::created_commit_ts` inside `BindTableCheckConstraints` (`src/binder/binder.cpp`).
- Attach `std::vector<BoundCheckConstraint> check_constraints;` across ALL base-table scan entry points so both `SELECT` and DML (`UPDATE` / `DELETE`) benefit uniformly:
  - `BoundBaseTableRef` (`src/binder/bound_stmt.hpp` + `src/binder/bind_select.cpp`): bind via `BindTableCheckConstraints(*table, table_index, catalog)` when `!table->check_constraints.empty()` (zero overhead for tables without `CHECK` constraints); clone in `CloneTableRef` (`src/binder/bound_expr_utils.cpp`).
  - `BoundSelect` fallback (`BoundSelect::table` without `from_tree`, if used) and `BoundDeleteStmt` (`src/binder/bind_dml.cpp`): bind `check_constraints` via `BindTableCheckConstraints` (`BoundUpdateStmt` already populates `check_constraints` at `bind_dml.cpp:836`!).
  - `LogicalGet` and `LogicalIndexScan` (`src/planner/logical_plan.hpp`): store `std::vector<BoundCheckConstraint> check_constraints;`. Because `Planner::CreateLogicalPlan(const BoundStatement&)` accepts a `const` statement, clone `check_constraints` into `LogicalGet` inside `BuildFromPlan`, `MakeFullTableGet` (`BuildUpdatePlan` / `BuildDeletePlan`), and `MakeUserTableGet` (preserving `CreateLogicalPlan`'s `const` signature).
  - **Crucial Column Pruning & Visitor Invariant**: `check_constraints` on `LogicalGet` are **metadata invariants**, NOT runtime expressions evaluated by `SeqScan`! Therefore:
    - `PruneColumnsInPlan` MUST NOT mark columns referenced only by `LogicalGet::check_constraints` as needed!
    - `ForEachLogicalNodeExpr` MUST NOT visit `LogicalGet::check_constraints` (so `PhysicalPlanner` / `ParamSubstitution` / `CorrelAnalysis` never treat check metadata as runtime expressions requiring slot resolution). Discard metadata during `PhysicalPlanner` lowering (since `CHECK` is already enforced on `INSERT`/`UPDATE`).

#### Step 2: 3VL Semantics of `CHECK` Constraints (CRITICAL!)
In SQL and PostgreSQL, a row **satisfies** `CHECK (E)` iff `E` evaluates to **`TRUE` OR `NULL` (`UNKNOWN`)**! A row is rejected ONLY when `E` evaluates to **`FALSE`**!
- Example 1: `CREATE TABLE t (x INT CHECK (x > 0))` — column `x` IS NULLABLE!
  - Query: `SELECT * FROM t WHERE x IS NULL` -> **NOT a contradiction!** A row with `x = NULL` satisfies `CHECK (x > 0)` (since `NULL > 0` is `UNKNOWN`, which passes `CHECK`)!
  - Query: `SELECT * FROM t WHERE x <= 0` -> **IS a contradiction!** For `x <= 0` to be `TRUE`, `x` must be non-NULL and `<= 0`, which makes `x > 0` evaluate to `FALSE` — impossible!
- Example 2: `CREATE TABLE t (x INT CHECK (x IS NOT NULL AND x > 0))`
  - Query: `SELECT * FROM t WHERE x IS NULL` -> **IS a contradiction!** Because `x IS NOT NULL` evaluates to `FALSE` when `x` is `NULL`, making `FALSE AND UNKNOWN == FALSE`!
- Example 3: `CREATE TABLE t (x INT CHECK (x IN (1, 2, 3)))` (desugared by parser to `x = 1 OR x = 2 OR x = 3`)
  - Query: `SELECT * FROM t WHERE x = 5` -> **IS a contradiction!** (`5 = 1 OR 5 = 2 OR 5 = 3` is `FALSE`!)
  - Query: `SELECT * FROM t WHERE x IS NULL` -> **NOT a contradiction!** (`NULL = 1 OR ...` is `UNKNOWN`, passes `CHECK`!)
  - Query: `CREATE TABLE t2 (x INT CHECK (x IN (1, NULL)))` + `WHERE x = 5` -> **NOT a contradiction!** (`5 = 1 OR 5 = NULL` is `FALSE OR UNKNOWN == UNKNOWN`, which passes `CHECK`! Automatically handled by the `OR` rule since `IsGuaranteedFalse(x = NULL)` returns `false`!)
- Example 4: `CREATE TABLE t (a INT, b INT, CHECK (a < b))`
  - Query: `SELECT * FROM t WHERE a >= 10 AND b <= 5` -> **IS a contradiction!** (Both `a` and `b` are non-NULL under `>= 10` / `<= 5`, so `a < b` is strictly `FALSE`!)
  - Query: `SELECT * FROM t WHERE a = b` -> **IS a contradiction!** (`a = b` requires both non-NULL and equal, making `a < b` strictly `FALSE`!)
- Example 5: `CREATE TABLE t (a INT CHECK (a = 1 OR a = 2))`
  - Query: `SELECT * FROM t WHERE a IN (3, 4)` -> **IS a contradiction!** Extracted into `in_set = {3, 4}`, every value refutes `a = 1` and `a = 2`!
- Example 6: `CREATE TABLE t (x INT CHECK (x > 0 OR y > 0))`
  - Query: `SELECT * FROM t WHERE x <= 0` -> **NOT a contradiction!** (`y` could be `5` or `NULL`!)
  - Query: `SELECT * FROM t WHERE x <= 0 AND y <= 0` -> **IS a contradiction!** Both disjuncts evaluate to `FALSE` -> `FALSE OR FALSE == FALSE`!

#### Step 3: Exact Decidable 3VL Refutation Engine
Given a `LogicalFilter(pred, LogicalGet(tbl))` (or stacked filters above `LogicalGet`):

1. **Snapshot & Safety Filter on `LogicalGet` and `CHECK` expressions**:
   - Require **`tbl->min_compatible_read_ts <= ctx.snapshot_read_ts`**! (An older `REPEATABLE READ` snapshot reading a row-layout-rewritten table MUST still hit `PhysicalSeqScanNode` to raise `40001 SERIALIZATION_FAILURE`, never fold silently to 0 rows.)
   - Consider only `BoundCheckConstraint chk` on `LogicalGet` where:
     - `chk.created_commit_ts <= ctx.snapshot_read_ts`
     - `chk.expr != nullptr`
     - `chk.expr` contains NO `VOLATILE` scalar function, NO `BoundSubqueryExpr`, and NO `BoundParamExpr`.
2. **Prefix Fault/Volatile Safety Guard**:
   - Collect safe conjuncts strictly left-to-right from the filter stack until the FIRST unsafe (`MayRaiseRuntimeError || VOLATILE || SUBQUERY`) conjunct!
     - If the **safe prefix alone** contradicts a `CHECK` constraint (or schema `NOT NULL`) -> **SAFE TO FOLD TO EMPTY `LogicalValues`** (every row in `t` fails the safe prefix BEFORE any trailing unsafe conjunct executes!).
     - If a contradiction requires any conjunct AFTER an unsafe conjunct (e.g., `WHERE 10 / y > 1 AND x = -5`) -> **DO NOT fold!**
3. **Per-Scan Constraint Fact Base (`ScanFactBase`) built from the safe prefix + MVCC-visible schema `NOT NULL`**:
   - Note: In RockSQL (`src/parser/parse_expr.cpp`), `x IN (c1, ..., ck)` desugars directly into `BoundBoolExpr(OR, [x = c1, ..., x = ck])` and `x NOT IN (c1, ..., ck)` into `BoundBoolExpr(AND, [x <> c1, ..., x <> ck])` (there is no `BoundInListExpr` node; `= ANY(ARRAY[...])` lowers to `__array_op_any` and is out of scope).
   - For each column binding `b` of `LogicalGet`:
     - `is_known_null`: true if `b IS NULL` holds.
     - `is_known_not_null`: true if schema `!col.nullable && col.not_null_commit_ts <= ctx.snapshot_read_ts`, or `b IS NOT NULL`, or any strict comparison (`=`, `!=`, `<`, `<=`, `>`, `>=`) on `b` holds (including `b = $1`, since `NULL = $1` is `UNKNOWN`), or a homogeneous `OR`-chain `b = c1 OR ... OR b = ck` with all non-NULL constants holds!
     - `eq_const`: optional exact `Value` (`b = C`).
     - `neq_consts`: set of excluded `Value`s (`b != C`, including `NOT IN` conjuncts).
     - `lower_bound` / `upper_bound`: tight `(Value, inclusive)` bounds from `<`, `<=`, `>`, `>=`, `BETWEEN`, `=`.
     - `in_set`: optional finite candidate set of non-NULL `Value`s extracted from any homogeneous `BoundBoolExpr(OR, [b = c1, ..., b = ck])` (no `NULL` literals, arbitrary arity — handles `WHERE x IN (c1, ..., c100)` in O(N) without hitting the general `OR`-branching cap!).
   - Plus binary column-pair relations from safe prefix: `b1 = b2`, `b1 < b2`, `b1 <= b2`, `b1 != b2`.
   - Immediate fact contradiction check: if `is_known_null && is_known_not_null` for any column (e.g., `WHERE id IS NULL` on an MVCC-visible `NOT NULL` column), fold immediately!
4. **3VL Refutation Predicate `IsGuaranteedFalse(const BoundExpr& check_expr, const ScanFactBase& facts)`**:
   Returns `true` **ONLY** when `check_expr` is **provably `FALSE`** (NEVER `TRUE` and NEVER `UNKNOWN`!) for every tuple satisfying `facts`:
   - **`BoundConstantExpr`**: `true` iff `!val.IsNull() && val.Type().id == TypeId::BOOLEAN && !val.GetBool()`.
   - **`BoundBoolExpr(AND, args)`**: `true` iff **ANY** `arg` has `IsGuaranteedFalse(*arg, facts)`. (`FALSE AND anything == FALSE` in SQL 3VL!)
   - **`BoundBoolExpr(OR, args)`**: `true` iff **ALL** `args` have `IsGuaranteedFalse(*arg, facts)`. (Automatically handles desugared `CHECK (x IN (1, 2, 3))` and safely refuses `CHECK (x IN (1, NULL))` because `IsGuaranteedFalse(x = NULL)` is `false`!)
   - **`BoundBoolExpr(NOT, arg)`**: `true` iff `IsGuaranteedTrue(*arg, facts)`.
   - **`BoundNullTestExpr(IS_NOT_NULL, col)`**: `true` iff `facts.is_known_null(col)`.
   - **`BoundNullTestExpr(IS_NULL, col)`**: `true` iff `facts.is_known_not_null(col)`.
   - **`BoundBinaryExpr(cmp, col, const)`** (and flipped `const, col`, where `cmp ∈ {=, !=, <, <=, >, >=}`):
     - Require `facts.is_known_not_null(col)` AND `!const_val.IsNull()` (if `col` can be `NULL`, `col op C` can be `UNKNOWN`, which passes `CHECK`!).
     - If `facts.eq_const(col)` exists -> evaluate `ApplyComparison(cmp, eq_val, const_val)`: guaranteed `FALSE` iff result is `false`!
     - If `facts.in_set(col)` exists -> guaranteed `FALSE` iff EVERY `v ∈ in_set` evaluates `ApplyComparison(cmp, v, const_val) == false`!
     - Else check interval contradiction between `(facts.lower_bound(col), facts.upper_bound(col))` and `cmp(col, const_val)` (and `neq_consts` for `=`)!
     - **Type safety**: Require identical `LogicalType` (`col_type == const_val.Type()`), refuse `NaN` floats conservatively (`return false`), and use RockSQL's exact `CompareValues` semantics.
   - **`BoundBinaryExpr(cmp, col1, col2)`** (cross-column `CHECK (a < b)`, `CHECK (a <= b)`, `CHECK (a = b)`, `CHECK (a != b)`):
     - Require BOTH `facts.is_known_not_null(col1)` AND `facts.is_known_not_null(col2)` and `col1_type == col2_type`.
     - Check direct facts (`a = b` contradicts `a < b` and `a != b`; `a >= b` contradicts `a < b`; `a > b` contradicts `a <= b`; `a != b` contradicts `a = b`) AND interval cross-checks (`facts.lower_bound(a)` vs `facts.upper_bound(b)`: e.g., `a >= 10` and `b <= 5` makes `a < b`, `a <= b`, and `a = b` guaranteed `FALSE`!).
   - Dual helper **`IsGuaranteedTrue(expr, facts)`** (for `NOT` in `CHECK`, e.g., `CHECK (NOT (x = 5))`):
     - `AND`: ALL args guaranteed `TRUE`.
     - `OR`: ANY arg guaranteed `TRUE`.
     - `NOT`: arg guaranteed `FALSE`.
     - `IS_NULL` / `IS_NOT_NULL`: from `is_known_null` / `is_known_not_null`.
     - `col op const`: requires `is_known_not_null(col)` & non-NULL `const` & point / `in_set` / interval implication.
     - `col1 op col2`: requires both non-NULL & direct fact / interval implication.
   - **General query-side `OR` disjunctions**:
     - For any safe prefix `OR` conjunct `D1 OR D2 OR ... OR Dm` (`m <= 32`) that is NOT already captured as a single-column `in_set` (e.g., `WHERE (x < 0 AND y = 1) OR (x = 0 AND y = 2)` against `CHECK (x > 0)`), test each branch `facts ∪ {Di}` independently: if **EVERY** branch `Di` is refuted by some `CHECK` constraint, then the whole `OR` is unsatisfiable -> fold scan to empty `LogicalValues`!

#### Transformation
- Replace the `LogicalFilter(..., LogicalGet)` stack with an empty `LogicalValues(top_node->schema, {}, top_node->bindings)` (preserving exact `schema` and `bindings` so parent joins, outer joins, ungrouped aggregates `SELECT COUNT(*) FROM t WHERE x < 0`, and `UPDATE`/`DELETE` target plans handle 0 rows identically to `WHERE FALSE`!).

---

## 5. Interaction Matrix & Edge-Case Invariants

| Interaction | Handling |
| :--- | :--- |
| **Prepared Statements (`$1`)** | `BoundParamExpr` is NOT folded into `ScanFactBase` constants (only `IS NOT NULL` when `col = $1` is strict `=`? Wait: if `$1` is `NULL`, `col = $1` is `UNKNOWN`, NOT `TRUE` — so `col = $1` DOES imply `col IS NOT NULL` for rows passing `WHERE`!). `CHECK` expressions with `BoundParamExpr` cannot exist in SQL DDL. |
| **Stage 2 Convergence** | Every rewrite in `ApplyConstraintRewritesInPlan` is strictly monotone-decreasing in plan size (`LEFT`/`RIGHT`/`INNER` join count decreases, `DISTINCT` count decreases, `GROUP BY` key count decreases, or `Filter(Get)` shrinks to empty `LogicalValues`). Therefore Stage 2 is guaranteed to converge cleanly without oscillation. |
| **`LEFT JOIN` + `FK` `INNER JOIN` Chain** | Example: `o LEFT JOIN d1 ... INNER JOIN p ...`: `ConstraintRewrites` processes children bottom-up with top-down `needed_bindings` so eliminating an outer join removes its references from `needed_bindings` on the next pass (or same pass!), cascading multi-table elimination cleanly across Stage 2 iterations. |
| **`LogicalCteAnchor` / `LogicalCteScan`** | `needed_bindings` tracks per-`cte_id` required column positions across all `LogicalCteScan` consumers (mirroring `column_pruning.cpp`'s conservative `SubtreeHasSubqueryExpr` guard) so a join inside a CTE producer is only eliminated when NO consumer references the nullable/parent columns! |
| **`EXPLAIN` Visibility** | Eliminated joins/distincts disappear from `EXPLAIN`; pruned `GROUP BY` shows fewer `group_by` keys and `ANY_VALUE(...)` in `HashAgg`; `CHECK`-contradicted scans show `Values (0 rows)` / empty scan. |
| **Code Style & Documentation** | Clear logical blank lines between logical blocks, detailed English comments explaining soundness invariants, zero warnings under `-Wall -Wextra -Wpedantic`, zero new dependencies. |

---

## 6. Verification Strategy

1. **Unit Tests (`tests/unit/phase4_2b_constraint_rewrites_test.cpp`)**:
   - `any_value(x)` across all RockSQL types (`INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BOOL`, `DATE`, `TIMESTAMP`, `INTERVAL`, `JSONB`, `ARRAY`, `STRUCT`), `NULL` skipping, empty table, parallel `HashAgg` combine, and `work_mem` spill round-trip.
   - Redundant `LEFT` & `RIGHT JOIN` elimination (PK, `UNIQUE NULLS DISTINCT`, `max_one_row` / `LIMIT 1` / ungrouped agg with non-overflowing aggs) + negative guards (referenced right column, non-unique right key, volatile/faulting/overflowing-agg `ON` or right subtree, `FOR UPDATE OF right`, `UPDATE ... FROM ... RETURNING`).
   - Redundant `INNER JOIN` elimination (single- and composite-column `FK`, self-FK, `NOT NULL` from schema vs `WHERE fk IS NOT NULL`, parent key column substitution into `SELECT`/`ORDER BY` including identical-`(p,s)` `NUMERIC`, multi-hop FK chain) + negative guards (nullable FK without `NOT NULL` filter, filtered or faulting/volatile-projected parent table, referenced parent non-key column, mismatched `NUMERIC(10,2)` vs `NUMERIC(10,4)` / `FLOAT8` exact-type guard, `UPDATE ... FROM ... RETURNING` pre/post-update barrier, `LogicalDependentJoin` correlated-binding barrier).
   - Redundant `DISTINCT` elimination (PK, strict `UNIQUE`, `GROUP BY`, `LIMIT 1`) + negative guards (`UNIQUE NULLS DISTINCT` with nullable column, non-unique projection).
   - `GROUP BY` FD key pruning (PK + dependent columns referenced -> `any_value`, unreferenced dependent columns -> dropped, composite PK + join FD, positional-order boundary preservation) + negative guards (`ROLLUP`/`CUBE`/`GROUPING SETS`, single-key `GROUP BY` never pruned to 0 keys, nullable unique key without strictness).
   - `CHECK`-constraint contradiction pruning (range, equality, `IN` > 32 items / `NOT IN`, `IS NULL` vs `NOT NULL` 3VL, `OR` in `CHECK`, `OR` in `WHERE`, cross-column `CHECK (a < b)`, `COUNT(*)` over contradicted scan = 1 row `0`, `UPDATE`/`DELETE` target scan folding, safe-prefix vs unsafe-sibling `10 / y > 1` fault preservation).
   - MVCC `REPEATABLE READ` snapshot visibility test: old snapshot started before `UPDATE + ALTER TABLE ADD CHECK` / `ADD FOREIGN KEY` / `SET NOT NULL` / `ADD COLUMN ... CHECK` MUST still see historical rows (or raise `40001` on `min_compatible_read_ts`) and MUST NOT be broken by Prepared Generic Plan Cache reuse!
   - Stage 2 convergence (`stats.rewrite_converged == true`) across combined rewrites.
2. **Integration Tests (`tests/integration/phase4_2b_integration_test.cpp`)**:
   - End-to-end SQL + `EXPLAIN` + parity verification (`enable_constraint_rewrites = true` vs `false`) across complex multi-table schemas, views, CTEs, DML `RETURNING`, prepared statements, and concurrent MVCC transactions.
3. **Full Verification Gate**:
   - `cmake --build build -j 4` — 0 warnings under `-Wall -Wextra -Wpedantic`.
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` — 100% pass.
   - `ctest --test-dir build -L e2e --output-on-failure` — 100% pass.

---

## 7. What's Left to the Builder

- Exact helper decomposition inside `src/optimizer/constraint_rewrites.cpp` and `src/function/aggregate_functions.cpp`.
- Exact `Value` serialization reuse for `AnyValueState::Serialize` / `Deserialize`.
- Verification that `PhysicalUpdate` / `PhysicalDelete` cleanly execute when their target scan folds to empty `LogicalValues` (matching `constant_folding.cpp`'s existing `WHERE FALSE` behavior).
