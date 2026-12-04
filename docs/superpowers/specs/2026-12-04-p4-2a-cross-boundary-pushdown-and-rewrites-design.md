# RockSQL Phase 4.2a: Cross-Boundary Predicate Pushdown, EC Range Propagation, CNF Factoring & Large `IN` Rewrite — Design Specification

- **Date**: 2026-12-04
- **Status**: Hardened (Passed Independent `pro` Builder Check — Ready for User Approval)
- **Parent Roadmap**: [2026-12-03-optimizer-v2-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md) (Phase 4.2a)
- **Prerequisites**: Phase 4.1a (`OptimizerContext` + bounded fixed-point Stage 2 rewrite loop), Phase 4.1b (`LogicalProperties` + `IsExactFdType` + CTE propagation)

---

## 1. Intent & Why

RockSQL's Stage 2 bounded fixed-point rewrite loop (`outer_join_simplification -> predicate_pushdown -> equivalence_classes -> constant_folding`) currently leaves five major classes of logical predicates stranded above operators or trapped in quadratic expression evaluation:

1. **`LogicalAggregate` is an unconditional pushdown barrier** (`predicate_pushdown.cpp`): `HAVING` and outer `WHERE` filters over grouping keys never reach base scans or indexes, even when the key belongs to every grouping set.
2. **`LogicalUnion`, `LogicalSetOp`, `LogicalSubquery` (wrapping them), and auto-materialized `LogicalCteAnchor` are pushdown barriers**: filters above set operations or non-explicitly-materialized CTEs cannot prune branch/producer rows before hashing or materialization.
3. **`EquivalenceClassSet` propagates only `col = const` equalities**: range/inequality bounds (`a = b AND a >= 100`) do not propagate `b >= 100` to sibling relations, missing index range scans and failing to detect cross-table range contradictions (`a = b AND a > 10 AND b < 5`).
4. **Disjunctive predicates lack CNF common-factor extraction**: `(a = 1 AND b > 5) OR (a = 1 AND c < 3)` cannot hoist `a = 1` out of the `OR` to unlock pushdown, outer-join simplification, equivalence classes, and index scans.
5. **Large `IN (...)` / `NOT IN (...)` lists degrade to `O(rows * N)` expression scans**: `parse_expr.cpp` expands `IN (...)` into a flat `OR` chain of `=` comparisons (and `NOT IN` into an `AND` chain of `<>`), while `index_selection.cpp` stops multi-range index expansion at `kMaxIndexOrBranches = 1024` and provides no hash acceleration for unindexed lists.

Phase 4.2a closes all five gaps cleanly inside RockSQL's existing 4-stage pipeline while strictly preserving PostgreSQL 3-valued logic (3VL), runtime-fault short-circuiting (`MayRaiseRuntimeError`), representation-sensitive type semantics (`FLOAT8`, `INTERVAL`, `JSONB`), and explicit `AS MATERIALIZED` CTE optimization fences.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Pillar 1 — Cross-`LogicalAggregate` predicate pushdown**: Push eligible conjuncts referencing only `group_by` slots in the intersection of all `grouping_sets` below `LogicalAggregate` (and allow `LogicalSubquery` to forward outer filters into derived tables containing `AGGREGATE`, `UNION`, `SET_OP`, `DISTINCT`, or `CTE_ANCHOR`).
- **Pillar 2 — Cross-`UNION` / `SET_OP` and auto-materialized `CTE` predicate pushdown**:
  - Push safe conjuncts into every branch of `LogicalUnion` (`UNION ALL`) and `LogicalSetOp` (`INTERSECT [ALL]`, `EXCEPT [ALL]`).
  - Track `explicit_materialized` on `LogicalCteAnchor` so explicit `WITH c AS MATERIALIZED` strictly preserves its PostgreSQL optimization fence, while auto-materialized non-recursive CTEs hoist safe predicates from a single consumer (or common across all consumers) into the CTE producer.
- **Pillar 3 — Equivalence-class range & inequality propagation**: Extend `EquivalenceClassSet` with canonical tight `lower_bound` / `upper_bound` (`>`, `>=`, `<`, `<=`), cross-table contradiction detection (`a > 10 AND b < 5`, `a = 5 AND b > 5`), and sound propagation across `INNER`/`CROSS` regions and one-way `LEFT`/`RIGHT`/`SEMI`/`ANTI` joins with full Stage 2 idempotency.
- **Pillar 4 — Fault-safe `OR` common-factor extraction (CNF factoring)**: Hoist structurally identical, pure, fault-safe conjuncts common to all disjuncts of a `BoolOp::OR` inside `SimplifyBoolExpr`, including safe absorption (`(A AND B) OR A -> A`).
- **Pillar 5 — Large `IN (...)` / `NOT IN (...)` list rewrite to `Hash Semi / Anti Join (Values)`**: Rewrite un-indexed or oversized homogeneous constant `OR` (`=`) / `AND` (`<>`) chains into `LogicalJoin(SEMI/ANTI, ..., LogicalValues)` after `SelectIndexesInPlan`.

### Non-Goals
- Constraint-driven semantic rewrites (`unique_keys` / FD-based redundant join, `DISTINCT`, `GROUP BY`, `CHECK` pruning) — deferred to **Phase 4.2b**.
- Cost-based CTE materialization vs. inlining decisions — deferred to **Phase 4.5a**.
- Converting `parse_expr.cpp` to introduce a brand-new `BoundInListExpr` IR node (existing `OR`/`AND` IR works with all existing passes, serializer, and `SignatureHasher` without churn).
- Full DNF-to-CNF exponential distribution (`(A AND B) OR (C AND D) -> (A OR C) AND ...`); only **common-factor extraction** (strictly shrinking or size-preserving) is performed.
- Non-constant / parameterized `IN ($1, $2, ...)` list rewrites into `Values` joins.

### Anti-Goals (Hard Failure Modes to Prevent)
- **Breaking explicit `AS MATERIALIZED` fences**: `WITH c AS MATERIALIZED (...) SELECT ... FROM c WHERE id = 42` MUST remain materialized and MUST NOT push `id = 42` into the CTE producer (enforced by `cte_dag_test.cpp`).
- **Breaking global / `ROLLUP` / `GROUPING SETS` empty-input semantics**: Never push 0-column constant predicates (`HAVING FALSE`) or non-common grouping-set predicates below `LogicalAggregate`.
- **Introducing spurious runtime faults**: Never hoist or push an expression with `MayRaiseRuntimeError(expr) == true` past a guarding conjunct, an `OR` short-circuit, an `Aggregate`, a `SET_OP` (`INTERSECT`/`EXCEPT`), or a `CTE` boundary where it could evaluate on rows previously filtered out.
- **Breaking representation-sensitive equality (`-0.0`/`+0.0`, `'1 day'`/`'24 hours'`, `JSONB`)**: Never push representation-sensitive predicates (e.g., `f::TEXT = '-0'`) across `Aggregate`, `INTERSECT`, or `EXCEPT` on non-exact types.
- **Breaking Stage 2 fixed-point convergence**: Every Stage 2 rewrite MUST be strictly idempotent so `ComputePlanRewriteSignature` stabilizes without oscillation within `max_rewrite_iterations`.
- **Breaking SQL 3VL on `NOT IN` with `NULL`**: `x NOT IN (1, 2, ...)` MUST reject `x IS NULL` rows (via `lhs IS NOT NULL` before `ANTI` join) and MUST reject all rows if the list contains a `NULL` constant.

---

## 3. Approaches Considered

For **Pillar 5 (Large `IN` / `NOT IN` Rewrite)**, two architectural placements were evaluated:

| Approach | Description | Trade-offs |
| :--- | :--- | :--- |
| **Approach A (Selected)** | Run `RewriteLargeInListsInPlan` in **Stage 3 right after `SelectIndexesInPlan`** (when `ctx.config.toggles.enable_hashjoin == true`). Rewrite any remaining homogeneous constant `IN` (`OR` of `=`) or `NOT IN` (`AND` of `<>`) chain with deduplicated constant count `>= kLargeInHashJoinThreshold` (`64`, configurable) into `LogicalJoin(SEMI/ANTI, ..., LogicalValues)`. | **Pros**: Indexed columns with `<= 1024` values still win multi-range `IndexScan` in `SelectIndexesInPlan`; unindexed columns with `>= 64` values AND all columns with `> 1024` values automatically upgrade from `O(rows * N)` linear expression scans to `O(rows + N)` `HashJoin(SEMI/ANTI)` + Runtime Filters; respects `enable_hashjoin = off`. Handles both `IN` and `NOT IN` with exact 3VL. **Cons**: Slightly wider scope than pure `> 1024`. |
| **Approach B (Rejected)** | Rewrite purely in Stage 2 only when `N > 1024` (`IN` only). | **Pros**: Minimal Stage 3 interaction. **Cons**: Leaves unindexed `IN (100..1024)` and all `NOT IN (64..5000)` stuck on `O(rows * N)` expression evaluation, and cannot adapt to whether an index actually absorbed the predicate. |

For **Pillars 1–4**, there is a single clean design directly extending RockSQL's existing Stage 2 passes (`constant_folding.cpp`, `predicate_pushdown.cpp`, `equivalence_class.{hpp,cpp}`) and `LogicalCteAnchor` (`logical_plan.hpp`, `logical_planner.cpp`, `optimizer.cpp`).

---

## 4. Detailed Design

### 4.1 Shared Congruence & Purity Helpers

To prevent subtle representation-mismatch bugs across `Aggregate` and `SET_OP` pushdown, define two focused helpers (internal to `src/optimizer/` via `optimizer_internal.hpp` or local to `predicate_pushdown.cpp`, reusing `IsExactFdType` from `logical_properties.hpp`):

1. **`ExprContainsSubquery(const BoundExpr* expr)`**: true if `AnyBoundExpr` finds `BoundExprKind::SUBQUERY`.
2. **`IsCongruentForSqlEquality(const BoundExpr* expr, const std::unordered_set<ColumnBinding>& non_exact_bindings)`**:
   - Returns `true` iff every occurrence of a binding in `non_exact_bindings` appears ONLY as a direct operand of SQL equality-congruent operators:
     - `BoundBinaryExpr` with `op` in `{EQ, NEQ, LT, LTE, GT, GTE, IS_DISTINCT_FROM, IS_NOT_DISTINCT_FROM}` where both operands are either a direct `BoundColumnRefExpr` or a constant/exact-typed subexpression (no casts to `TEXT`, no scalar functions like `float8_to_text` / `extract` / `jsonb_typeof` over a non-exact binding),
     - `BoundNullTestExpr` (`IS NULL`, `IS NOT NULL`),
     - `BoundBoolExpr` (`AND`, `OR`, `NOT`) recursively over congruent children.
   - Intuitively: `-0.0` and `+0.0` (or `'1 day'` and `'24 hours'`) evaluate identically under `=`, `<>`, `<`, `<=`, `>`, `>=`, `IS [NOT] NULL`, `IS [NOT] DISTINCT FROM`, so pushing `f > 0.0` across `GROUP BY f` or `INTERSECT`/`EXCEPT` is 100% sound, whereas `f::TEXT = '-0'` is blocked!
   - When all referenced bindings have `IsExactFdType(type) == true` (`non_exact_bindings` is empty), ANY non-volatile, subquery-free, fault-safe expression is congruent.

---

### 4.2 Pillar 1: Cross-`LogicalAggregate` & `LogicalSubquery` Predicate Pushdown

**File**: `src/optimizer/predicate_pushdown.cpp`

#### 4.2.1 `LogicalAggregate` Pushdown
When `PushDownRecursive` visits `LogicalAggregate`:
1. Compute `common_gb_indices`:
   - If `agg.grouping_sets.empty()`: all indices `0 .. agg.group_by.size() - 1` (empty when `agg.group_by.empty()`).
   - Else: set intersection of all `agg.grouping_sets[s]` (`0 <= s < agg.grouping_sets.size()`).
2. Build `gb_map: ColumnBinding -> const BoundExpr*` and `non_exact_gb: std::unordered_set<ColumnBinding>` for every `i in common_gb_indices` where:
   - `i < agg.group_by.size() && i < agg.bindings.size()`,
   - `agg.group_by[i] != nullptr`,
   - `!ExprContainsVolatileScalar(agg.group_by[i].get())`,
   - `!ExprContainsSubquery(agg.group_by[i].get())`.
   - If `!IsExactFdType(agg.group_by[i]->return_type)`, record `agg.bindings[i]` in `non_exact_gb`.
3. Partition `incoming_preds` into `push_down` and `keep_above`:
   - A conjunct `p` is eligible for `push_down` iff ALL of the following hold:
     1. `p != nullptr && !ExprContainsVolatileScalar(p.get()) && !ExprContainsSubquery(p.get()) && !optimizer_detail::MayRaiseRuntimeError(p.get())`,
     2. `refs = CollectReferencedBindings(p)` is **non-empty** (strictly blocks pushing 0-ref predicates like `HAVING FALSE` below global/`ROLLUP` aggregates!),
     3. Every `b in refs` is present in `gb_map`,
     4. Every `b in refs` that is in `non_exact_gb` satisfies `IsCongruentForSqlEquality(p.get(), non_exact_gb)`.
   - For each eligible `p`: rewrite via `FoldConstantExpr(optimizer_detail::SubstituteColumnBindings(std::move(p), gb_map))` and append to `push_down`.
   - All other conjuncts stay in `keep_above`.
4. Recurse: `agg.children[0] = PushDownRecursive(std::move(agg.children[0]), std::move(push_down));`
5. Return `WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above))`.

#### 4.2.2 `LogicalSubquery`, `LogicalDistinct`, and Inherited `has_above_guard` Propagation
In `src/optimizer/predicate_pushdown.cpp`:
- Thread `bool has_above_guard` through `PushDownRecursive(node, incoming_preds, has_above_guard = false)`. Whenever ANY operator (`LogicalSubquery`, `LogicalDistinct`, `LogicalWindow`, `LogicalAggregate`, `LogicalUnion`, `LogicalSetOp`) retains one or more conjuncts in `stay_above` / `keep_above` (or inherits `has_above_guard == true`), pass `child_has_above_guard = has_above_guard || !stay_above.empty()` into its child recursion so inner operators (especially `LogicalUnion`) never push a `MayRaiseRuntimeError` conjunct past an outer guard retained higher in the tree.
- **`LogicalDistinct` hardening**: Only push pure, non-volatile, subquery-free conjuncts below `LogicalDistinct` (also requiring `!MayRaiseRuntimeError(p)` when `has_above_guard` is true and `IsCongruentForSqlEquality` for non-exact column types). `VOLATILE` (`random()`) and `SUBQUERY` (`EXISTS(...)`) conjuncts stay above `LogicalDistinct` so they evaluate once per distinct output row rather than once per duplicate input row.
- **`LogicalSubquery` forwarding relaxation**:
  - Keep as hard barriers in `HasSubqueryPushdownBarrier`: `LIMIT`, `LOCK_ROWS`, `RECURSIVE_UNION`, `ProjectionContainsVolatile`, volatile `WINDOW`.
  - Remove from `HasSubqueryPushdownBarrier`: `AGGREGATE`, `UNION`, `SET_OP`, `DISTINCT`, `CTE_ANCHOR`.
  - Add helper `SubtreeContainsCrossBoundaryOp(node)` (stopping at nested `SUBQUERY`) returning true if the inner tree contains any of `{AGGREGATE, UNION, SET_OP, DISTINCT, CTE_ANCHOR}`:
    - If `false` (plain SPJ derived table): preserve existing behavior and forward all `incoming_preds` cleanly.
    - If `true`: partition `incoming_preds` before remapping into `sub->bindings`:
      - Hold back in `stay_above`: any conjunct with `VOLATILE`, `SUBQUERY`, `refs.empty()` (0-binding constant/param/fault expressions), or any reference outside `sub->bindings`.
      - If `!stay_above.empty() || has_above_guard`, ALSO hold back any remaining conjunct with `MayRaiseRuntimeError(p)` in `stay_above` so an inner `UNION` or `Projection` can never evaluate a faulting expression ahead of a retained guard.
      - Forward the remaining safe conjuncts into `sub->children[0]` with `child_has_above_guard = has_above_guard || !stay_above.empty()`.
  - Because unpushed conjuncts stay cleanly anchored above inner barriers inside `LogicalSubquery`, Stage 2 iteration 2 sees `incoming_preds = {}` at `LogicalSubquery` and converges immediately.

---

### 4.3 Pillar 2: Cross-`UNION` / `SET_OP` and Auto-Materialized `CTE` Predicate Pushdown

#### 4.3.1 `LogicalUnion` (`UNION ALL`)
When `PushDownRecursive` visits `LogicalUnion`:
1. Verify `!node->children.empty()` and every child `ch != nullptr` satisfies `ch->bindings.size() == node->bindings.size()` and `ch->schema.size() == node->schema.size()` with exact matching column types (`ch->schema[i].type == node->schema[i].type` for all `i`). (If not, act as a barrier.)
2. Partition `incoming_preds` into `pushable` and `keep_above`:
   - First classify conjuncts that MUST stay above: `VOLATILE`, `SUBQUERY`, or referencing any binding outside `node->bindings` (or `refs.empty()` — wait: 0-ref `FALSE` already folds in `FoldConstantsAndSimplifyPlan`; keeping `refs.empty()` above avoids duplicating constant filters into `N` branches).
   - Fault-ordering guard: if `has_above_guard || !keep_above.empty()`, any remaining conjunct with `MayRaiseRuntimeError(p)` ALSO moves to `keep_above` (so it cannot fault on a row that a stayed-above or outer-retained guard would have filtered out).
3. For each branch `ch` of `LogicalUnion`:
   - Build positional `branch_map: node->bindings[i] -> BoundColumnRefExpr(ch->bindings[i], ch->schema[i].type, ch->schema[i].name)`.
   - Clone and substitute each conjunct in `pushable` via `FoldConstantExpr(SubstituteColumnBindings(p->Clone(), branch_map))`.
   - Recurse: `ch = PushDownRecursive(std::move(ch), std::move(branch_preds))`.
4. Return `WrapWithFilterIfNonEmpty(std::move(node), std::move(keep_above))`.

#### 4.3.2 `LogicalSetOp` (`INTERSECT`, `INTERSECT ALL`, `EXCEPT`, `EXCEPT ALL`)
When `PushDownRecursive` visits `LogicalSetOp`:
1. Verify `children.size() == 2`, both non-null, with matching `bindings.size()` and exact matching `schema[i].type` against `node->schema`.
2. Build `non_exact_cols`: all `node->bindings[i]` where `!IsExactFdType(node->schema[i].type)`.
3. A conjunct `p` in `incoming_preds` is pushable into **both** `children[0]` and `children[1]` iff:
   - `p != nullptr`, `!ExprContainsVolatileScalar(p.get())`, `!ExprContainsSubquery(p.get())`,
   - **`!optimizer_detail::MayRaiseRuntimeError(p.get())`** (strictly mandatory for `SET_OP`: prevents throwing on unmatched rows in `children[1]` of `EXCEPT` or unmatched rows of either side of `INTERSECT`),
   - `refs` is non-empty and a subset of `node->bindings`,
   - `IsCongruentForSqlEquality(p.get(), non_exact_cols)` is `true` (prevents `f::TEXT = '-0'` from breaking `-0.0 == +0.0` matching in `INTERSECT`/`EXCEPT`).
4. For both `children[0]` and `children[1]`, remap each pushable conjunct positionally to the child's bindings and recurse via `PushDownRecursive`. Keep non-pushable conjuncts above `LogicalSetOp`.

#### 4.3.3 Auto-Materialized `CTE` Predicate Pushdown (Single-Consumer & Common-Consumer)
**Files**: `src/planner/logical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/optimizer/optimizer.cpp`, `src/optimizer/predicate_pushdown.cpp`

1. **Explicit Fence Flag**:
   - Add `bool explicit_materialized = false;` to `LogicalCteAnchor` (with trailing default constructor parameter `bool explicit_mat = false` so all existing callers stay source-compatible).
   - In `logical_planner.cpp:WrapWithCteAnchors`, pass `cte->materialize == ast::CteMaterialize::MATERIALIZED` for `explicit_mat`.
   - In `subquery_decorrelate.cpp:PushDependentJoin` (`case LogicalPlanKind::CTE_ANCHOR`), forward `anc->explicit_materialized` when reconstructing `LogicalCteAnchor` so explicit `AS MATERIALIZED` fences are never dropped during decorrelation (audit all other `LogicalCteAnchor` constructor call sites to ensure none drop the flag).
   - In `optimizer.cpp:SignatureHasher`, add `MixBool(anc.explicit_materialized);` in `case LogicalPlanKind::CTE_ANCHOR`.
2. **Pushdown Algorithm in `PushDownRecursive` (`case LogicalPlanKind::CTE_ANCHOR`)**:
   - Step 1: Always push `incoming_preds` into `consumer` (`children[1]`) first:
     `anc.children[1] = PushDownRecursive(std::move(anc.children[1]), std::move(incoming_preds));`
   - Step 2: Check eligibility to hoist predicates from `consumer`'s `LogicalCteScan(anc.cte_id)` sites into `producer` (`children[0]`):
     - Require `anc.children[0] != nullptr && anc.children[1] != nullptr`,
     - Require `!anc.is_recursive && !anc.explicit_materialized`,
     - Require `!PlanContainsVolatileForCtePushdown(anc.children[0].get())` (rejects producers containing any `VOLATILE` scalar function so filtering producer rows never changes side-effect evaluation counts — note `ShouldMaterializeCte` auto-materializes volatile CTEs specifically for this reason!),
     - Walk `anc.children[1]` (recursing into child plans AND into any nested `BoundSubqueryExpr::subquery` to check for un-decorrelated `BoundCteScanRef(anc.cte_id)`):
       - If ANY un-decorrelated `BoundSubqueryExpr` references `anc.cte_id`, abort hoisting (incomplete visibility of consumers).
       - Collect every `LogicalCteScan` matching `anc.cte_id` along with a pointer to its immediately enclosing `LogicalFilter` (if any).
       - Abort if count is `0` or if ANY collected `LogicalCteScan` has `bindings.size() != producer->bindings.size()` or mismatched column types against `producer->schema`, OR has no enclosing `LogicalFilter` (meaning at least one consumer requires the full unfiltered CTE).
     - For each consumer `s` (`0 .. k-1`):
       - Flatten its enclosing `LogicalFilter`'s conjuncts and keep only safe local conjuncts:
         - `!VOLATILE`, `!SUBQUERY`, `!MayRaiseRuntimeError`,
         - non-empty `refs` subset of `s.scan->bindings`,
         - Remap each safe conjunct `s.scan->bindings[i] -> BoundColumnRefExpr(producer->bindings[i], producer->schema[i].type, producer->schema[i].name)` and fold constants.
     - Compute the **intersection** of remapped safe conjuncts present across ALL `k` consumers (using `BoundExprEquals`):
       - When `k == 1` (single consumer): every safe conjunct on that single `LogicalCteScan` is selected!
       - When `k >= 2` (multi-consumer): every safe conjunct shared identically by all `k` consumers is selected!
     - If the intersection `hoisted_preds` is non-empty:
       - Remove the hoisted conjuncts from each consumer's enclosing `LogicalFilter` (replacing a now-empty `LogicalFilter` with its `LogicalCteScan` child directly so no vacuous filter remains).
       - Recurse `anc.children[0] = PushDownRecursive(std::move(anc.children[0]), std::move(hoisted_preds));`
     - Else:
       - Recurse `anc.children[0] = PushDownRecursive(std::move(anc.children[0]), {});`
   - **Idempotency guarantee**: Hoisted conjuncts are **moved** (removed from consumer `LogicalFilter`s and pushed into `producer`). On the next Stage 2 iteration, consumer filters no longer contain them, so zero work is repeated!

---

### 4.4 Pillar 3: Equivalence-Class Range & Inequality Propagation

**Files**: `src/optimizer/equivalence_class.hpp`, `src/optimizer/equivalence_class.cpp`

#### 4.4.1 Data Structures & Supported Types
Extend `EquivalenceClass` in `equivalence_class.hpp`:
```cpp
struct EcRangeBound {
  Value value;
  bool inclusive = false;  // true for >= / <=, false for > / <
};

struct EquivalenceClass {
  LogicalType member_type{TypeId::INVALID};
  std::vector<ColumnBinding> members;
  std::unordered_map<ColumnBinding, std::string> member_names;
  std::vector<Value> constants;
  std::optional<EcRangeBound> lower_bound;  // tightest col > C or col >= C
  std::optional<EcRangeBound> upper_bound;  // tightest col < C or col <= C
  bool has_contradiction = false;
};
```
- **Orderable types (`IsEcOrderableType(LogicalType)`)**:
  `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`. (All have total SQL ordering matching `CompareNonNullSqlValues` and `ExpressionExecutor`, including PostgreSQL `FLOAT8` `NaN` total order.) Exclude `BOOLEAN`, `JSONB`, `ARRAY`, `STRUCT`, `SQL_NULL`, `INVALID`.
- **New `EquivalenceClassSet` methods**:
  - `bool AddRangeBound(ColumnBinding col, LogicalType col_type, std::string col_name, BinaryOp op, const Value& constant);`
    - Accepts `LT`, `LTE`, `GT`, `GTE` with valid `col`, non-NULL `constant`, `SameExactLogicalType(col_type, constant.Type())`, `IsEcOrderableType(col_type)`.
    - Tightens `lower_bound` (`GT`/`GTE`) or `upper_bound` (`LT`/`LTE`) via `CompareNonNullSqlValues`.
    - Calls `CheckClassContradiction(root_id)`.
  - `bool AddPredicateConstraint(const BoundExpr& expr);`
    - Dispatches `BinaryOp::EQ` to `AddPredicateEquality(expr)`, and `LT`/`LTE`/`GT`/`GTE` (in both `col op const` and flipped `const op col` orientations) to `AddRangeBound(...)`.
- **Contradiction & Tight-Point Rules (`CheckClassContradiction`)**:
  1. `lower_bound` vs `upper_bound`: let `cmp = CompareNonNullSqlValues(lo.value, hi.value)`.
     - If `cmp > 0` or (`cmp == 0 && !(lo.inclusive && hi.inclusive)`): set `has_contradiction = true`.
     - If `cmp == 0 && lo.inclusive && hi.inclusive`: pin equality constant via `AddConstantToClass(root, lo.value)` (`col >= 5 AND col <= 5 => col = 5`)!
  2. `constants` vs `lower_bound` / `upper_bound`:
     - If `!constants.empty()`: verify `constants.front()` satisfies `lower_bound` and `upper_bound`; if not, set `has_contradiction = true`.
- **Union Merge (`AddColumnEquality`)**:
  - When merging `src_cls` into `dst_cls`, merge `src_cls.lower_bound` and `src_cls.upper_bound` via the same tightening helper and re-run `CheckClassContradiction(dst)`.

#### 4.4.2 Propagation, Scope Isolation & Idempotency
Introduce a unified scope summary passed top-down alongside `ConstantBindingMap`:
```cpp
struct GuaranteedBounds {
  LogicalType type{TypeId::INVALID};
  std::string name;
  std::optional<EcRangeBound> lower;
  std::optional<EcRangeBound> upper;
};
using RangeBoundBindingMap = std::unordered_map<ColumnBinding, GuaranteedBounds>;
```
1. **Collection**: Replace `CollectTopFilterEqualities` / `CollectInnerRegionEqualities` calls to `AddPredicateEquality` with `AddPredicateConstraint` (collecting both `=` and `<`, `<=`, `>`, `>=` within each scope).
2. **Export (`ExportBoundsFromEc`)**:
   - Skip if `ec.HasAnyContradiction()`.
   - For each active class `cls`:
     - Skip if `!cls->constants.empty()` (an equality `col = C` strictly subsumes any consistent range bound on `col`, preventing redundant filter inflation).
     - Export `lower_bound` / `upper_bound` for every member `b` of `cls` ONLY if `cls->members.size() >= 2` OR `b` came from `outer_bounds` (avoids needlessly re-checking single-column single-relation bounds that already live on that leaf).
3. **Scope Isolation** (identical soundness rules to constants):
   - **`INNER`/`CROSS` region**: collect constraints from all `ON` clauses + leaf top-level filters; fold contradictions to empty `LogicalValues`; materialize missing tighter `lower`/`upper` bounds onto each leaf via `AttachAndPushDerivedFilters` and pass filtered `leaf_bounds` into barrier leaves.
   - **`LEFT`/`RIGHT`/`SEMI`/`ANTI` joins**: one-way propagation from `preserved` + `ON` into `inner` ONLY (never back into `preserved`!). Contradictions inside `ON` replace ONLY `join->condition` with `FALSE`.
   - **`FULL`/`MARK`/`SINGLE`**: no cross-side propagation (`MARK`/`SINGLE` still forward outer bounds into `children[0]` only).
4. **Idempotency (`SubtreeAlreadyGuaranteesColBound` & CTE Producer Inspection)**:
   - Mirrors `SubtreeAlreadyGuaranteesColEqConst` through `FILTER`, `SORT`, `DISTINCT`, `WINDOW`, `CTE_ANCHOR`, `SUBQUERY`, `PROJECTION` (direct column ref / constant), and `JOIN` (matching preserved sides).
   - **CTE Producer Visibility (Anti-Duplication Invariant)**: Thread an optional `const std::unordered_map<uint64_t, const LogicalPlanNode*>* cte_producers` (`cte_id -> producer`) into BOTH `SubtreeAlreadyGuaranteesColEqConst` and `SubtreeAlreadyGuaranteesColBound` (extended on descent into `LogicalCteAnchor::children[1]`). When reaching `LogicalCteScan(cte_id)`, look up `producer` and check `producer->bindings[i]` for `scan.bindings[i]` (when column types match). This prevents Stage 2 `EC` from re-attaching a constant or range filter onto `LogicalCteScan` after Pillar 2 has hoisted it into the CTE producer, ensuring immediate fixed-point convergence and zero redundant consumer filters!
   - Returns `true` for a target lower bound `(val, inc)` if the subtree already has:
     - a constant equality `col = c` satisfying `c > val` (or `c >= val` if `inc`), OR
     - a lower bound `(cur_val, cur_inc)` with `cmp(cur_val, val) > 0` or (`cmp == 0 && (!cur_inc || inc)` — i.e., existing bound is equally tight or tighter).
   - Symmetric check for upper bounds.
   - Guarantees zero duplicate range predicates across repeated Stage 2 iterations.

---

### 4.5 Pillar 4: Fault-Safe `OR` Common-Factor Extraction (CNF Factoring)

**File**: `src/optimizer/constant_folding.cpp` (inside `SimplifyBoolExpr`, `BoolOp::OR` branch)

After flattening `BoolOp::OR` and simplifying constant `TRUE`/`FALSE` args (leaving `kept.size() >= 2`):
1. **Fast-reject**: If `kept.size() > 64`, skip CNF factoring (large flat `IN` lists are handled by Pillar 5 and have 0 common factors).
2. Flatten each disjunct `kept[i]` into its top-level `BoolOp::AND` conjunct views `C[i]`. If any `C[i].size() > 64`, skip.
3. **Fault / Volatility Prefix Barrier (`safe_prefix_len[i]`)**:
   - For each disjunct `i`, find `safe_prefix_len[i]` = the index of the first conjunct in `C[i]` that has `MayRaiseRuntimeError || ExprContainsVolatileScalar || ExprContainsSubquery` (or `C[i].size()` if all conjuncts in `C[i]` are safe).
   - A candidate factor `x` may ONLY be hoisted if it appears within `C[i][0 .. safe_prefix_len[i] - 1]` in **EVERY** disjunct `i`. This strictly guarantees hoisting `x` can NEVER skip or reorder a preceding faulting, volatile, or subquery conjunct (e.g., `(10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)` is never reordered).
4. Quick check on `C[0][0..safe_prefix_len[0]-1]` vs `C[1][0..safe_prefix_len[1]-1]`: collect unique candidate conjuncts `x` (`BoundExprEquals`); if empty, return `b` immediately (for `IN` lists: O(1) fast-reject).
5. Filter `common` to only conjuncts present in `C[i][0..safe_prefix_len[i]-1]` for ALL remaining `i = 2 .. kept.size()-1`. If empty, return `b` unchanged.
6. **Rebuild & Fault-Safe Absorption Check**:
   - Compute residual conjuncts `R[i]` for each disjunct `i` by removing all occurrences matching any factor in `common` (`BoundExprEquals`).
   - Check if any `R[i]` is empty (`any_disjunct_empty == true`, i.e., absorption `(A AND B) OR A -> A`):
     - If `any_disjunct_empty`:
       - Verify whether **ALL** non-empty residual disjuncts `R[j]` are strictly safe (`!MayRaiseRuntimeError && !ExprContainsVolatileScalar && !ExprContainsSubquery`).
       - If **ANY** `R[j]` is unsafe: **ABORT CNF factoring completely and return `b` untouched!** (Never insert `TRUE` into `SimplifyBoolExpr`, which reorders `TRUE` to the end and would evaluate `10 / y > 1` ahead of `x <> 0` in `x <> 0 OR (x <> 0 AND 10 / y > 1)`!)
       - If **ALL** `R[j]` are safe: absorption collapses the residual `OR` cleanly to `TRUE`, returning `SimplifyBoolExpr(AND(common_exprs))`.
     - Else (`!any_disjunct_empty`):
       - Recursively simplify `residual_or = SimplifyBoolExpr(OR(R[0..k-1]))`, then return `SimplifyBoolExpr(AND(common_exprs..., residual_or))`.
7. Because `FoldConstantsAndSimplifyPlan` runs in Stage 1 AND at the end of every Stage 2 iteration, extracted common conjuncts are immediately split by `FlattenAndConjuncts` on the next Stage 2 round and fed into `SimplifyOuterJoins`, `PushDownPredicates`, `ApplyEquivalenceClasses`, `JoinOrder`, and `IndexSelection`.

---

### 4.6 Pillar 5: Large `IN (...)` / `NOT IN (...)` List Rewrite to `Hash Semi / Anti Join (Values)`

**Files**: `src/optimizer/in_list_rewrite.cpp` (new), `src/optimizer/optimizer_context.hpp`, `src/optimizer/optimizer.hpp`, `src/optimizer/optimizer.cpp`, `CMakeLists.txt`

#### 4.6.1 Configuration & Pipeline Placement
- Add `uint32_t large_in_hash_join_threshold = 64;` to `OptimizerConfig` in `optimizer_context.hpp` (default `64`, allowing unit tests to test small synthetic lists deterministically and users/tests to tune if needed; no new PG GUC needed unless requested).
- Add `std::unique_ptr<LogicalPlanNode> RewriteLargeInListsInPlan(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);` declared in `optimizer.hpp` and implemented in `src/optimizer/in_list_rewrite.cpp`.
- Invoke in `Optimizer::Optimize` (`optimizer.cpp`) in **Stage 3 directly after `SelectIndexesInPlan`** (and before Stage 4 `PruneColumnsInPlan`):
  - If `!ctx.config.toggles.enable_hashjoin`, return `plan` unchanged immediately (never rewrite into a `SEMI`/`ANTI` join that would be forced onto an `O(rows * N)` `NestedLoopJoin` when hash joins are disabled!).
  - **Sort-Elimination Preservation Guard**: Track an optional `const LogicalSort* enclosing_sort` top-down through transparent SPJ wrappers (`LogicalLimit`, `LogicalProjection`, `LogicalSubquery`, `LogicalFilter`). Because `PhysicalHashJoinNode` intentionally discards input `OrderSpec` (due to Morsel-Driven parallelism and Grace Hash spill), if `enclosing_sort != nullptr` and the `LogicalFilter`'s child is a `LogicalIndexScan` or PK `LogicalGet` whose natural forward/backward key order already satisfies `enclosing_sort->order_by`, **skip** rewriting that `LogicalFilter` into `SEMI`/`ANTI` so `PhysicalPlanner` retains sort-eliminated streaming `ORDER BY ... LIMIT` execution!
  - Traverse the logical tree bottom-up, transforming eligible `LogicalFilter` nodes.

#### 4.6.2 Eligibility & Exact 3VL Transformation on `LogicalFilter`
For a `LogicalFilter(predicate, child)`:
1. Flatten `predicate` into top-level `AND` conjuncts `conjuncts`.
2. Build `child_bindings` set from `child->bindings`.
3. **Helper `IsEligibleLhs(const BoundExpr* lhs)`**:
   - `lhs != nullptr`,
   - `lhs->return_type.id != TypeId::INVALID && lhs->return_type.id != TypeId::SQL_NULL`,
   - **`!optimizer_detail::MayRaiseRuntimeError(lhs)`** (strictly prevents hoisting faulting expressions like `(10 / x) IN (...)` or `s::INT NOT IN (...)` past guarding conjuncts like `x <> 0` or `tag = 'num'`),
   - `!ExprContainsVolatileScalar(lhs) && !ExprContainsSubquery(lhs)`,
   - References **at least one** binding in `child_bindings` and **zero** bindings outside `child_bindings` (guarantees `LowerJoinNode` extracts `lhs` as a pure left HashJoin key!),
   - `IsHashKeyCanonicalDedupSupported(lhs->return_type)` (types cleanly supported by `KeyCodec::EncodeValueAsc` — excluding `ARRAY`/`STRUCT`/`JSONB` if not supported by `KeyCodec`, keeping those safely on the existing `OR` path).
4. **Preceding Guard-Order Preservation**:
   - Track whether any earlier conjunct in `conjuncts` before a candidate `IN` (`OR`) conjunct or the first conjunct of a `NOT IN` (`NEQ`) group has `MayRaiseRuntimeError || ExprContainsVolatileScalar || ExprContainsSubquery`.
   - Any such preceding unsafe conjuncts MUST be placed in a `LogicalFilter` **below** the newly inserted `LogicalJoin(SEMI/ANTI)` (never pushed above it), while any unsafe conjuncts *after* the group remain **above** the join. This strictly preserves left-to-right fault & volatile evaluation order (matching `subquery_decorrelate.cpp:ExtractFilterSubqueries`).

5. **Pattern A — Positive `IN` (`BoundBoolExpr(OR)` -> `LogicalJoin(SEMI, ..., LogicalValues)`)**:
   - For each conjunct `c` that is `BoundBoolExpr(OR)`:
     - Flatten all nested `OR` disjuncts `disjuncts`.
     - Check if every disjunct `d` is EITHER:
       - `BoundBinaryExpr(EQ, lhs, cst)` or `BoundBinaryExpr(EQ, cst, lhs)` where `cst` is `BoundConstantExpr`, `lhs` matches the first seen `lhs_0` via `BoundExprEquals`, `IsEligibleLhs(lhs_0)` holds, and `(cst.value.IsNull() || cst.value.Type() == lhs_0->return_type)`, OR
       - a bare `BoundConstantExpr` whose value is SQL `NULL` (ignored in `WHERE`-clause `OR` per SQL 3VL).
     - Deduplicate all non-NULL `cst.value` entries in O(N) using an `std::unordered_set<std::string>` of canonical `KeyCodec::EncodeValueAsc` bytes.
     - If `dedup_vals.size() >= threshold`:
       - Build 1-column `LogicalValues`:
         - `table_idx = AllocateTableIndex()`,
         - `schema = {ColumnSchema{"__in_val", lhs_0->return_type}}`,
         - `rows`: `dedup_vals.size()` rows of `{std::make_unique<BoundConstantExpr>(v)}`.
       - Build join condition:
         `BoundBinaryExpr(EQ, BOOLEAN, lhs_0->Clone(), BoundColumnRefExpr(values->bindings[0], lhs_0->return_type, "__in_val"))`.
       - Wrap `cur_child = std::make_unique<LogicalJoin>(JoinType::SEMI, std::move(cond), std::move(cur_child), std::move(values));`
       - Remove conjunct `c` from remaining `filter` conjuncts! (Because `SEMI` preserves `cur_child`'s exact `schema` and `bindings`, all remaining conjuncts stay 100% valid!)

6. **Pattern B — Negative `NOT IN` (`AND` of `NEQ` -> `LogicalFilter(lhs IS NOT NULL)` + `LogicalJoin(ANTI, ..., LogicalValues)`)**:
   - Group remaining top-level conjuncts matching `BoundBinaryExpr(NEQ, lhs, cst)` (or `cst <> lhs`) where `IsEligibleLhs(lhs)` and `cst` is `BoundConstantExpr` with `(cst.value.IsNull() || cst.value.Type() == lhs->return_type)` by structurally equal `lhs` (`BoundExprEquals`).
   - For each group with `total_members >= 2`:
     - **Case B1 (`any_null_const == true`)**:
       - `x NOT IN (..., NULL)` can NEVER evaluate to `TRUE`.
       - Fold the entire `LogicalFilter` directly to an empty `LogicalValues` (preserving `child->schema` and `child->bindings`) **ONLY** when EVERY remaining conjunct in `conjuncts` (outside this group) satisfies `!MayRaiseRuntimeError && !ExprContainsVolatileScalar && !ExprContainsSubquery`!
       - If ANY sibling conjunct is unsafe (e.g., `WHERE x NOT IN (1, NULL) AND 10 / y > 1`), leave the `NEQ` group untouched so `EvalBool` preserves exact SQL 3VL short-circuiting (`FALSE` retires, `NULL` continues).
     - **Case B2 (`any_null_const == false` and deduplicated `dedup_vals.size() >= threshold`)**:
       - Build 1-column `LogicalValues` of `dedup_vals` (exact same O(N) canonical dedup as Pattern A).
       - **3VL NULL-rejection guard**: Wrap `cur_child` in `LogicalFilter(BoundNullTestExpr(IS_NOT_NULL, lhs->Clone()), cur_child)` so rows where `lhs IS NULL` are strictly rejected BEFORE `ANTI` join runs!
       - Wrap `cur_child = std::make_unique<LogicalJoin>(JoinType::ANTI, lhs == val_col, cur_child, values)`.
       - Remove the group's `NEQ` conjuncts from remaining `filter` conjuncts.
7. Re-attach any remaining `filter` conjuncts above `cur_child` (if non-empty); otherwise return `cur_child` directly.

---

## 5. File Boundaries & Module Impact

| File | Responsibility |
| :--- | :--- |
| `src/planner/logical_plan.hpp` | Add `bool explicit_materialized = false` to `LogicalCteAnchor` |
| `src/planner/logical_planner.cpp` | Populate `explicit_materialized` in `WrapWithCteAnchors` |
| `src/optimizer/subquery_decorrelate.cpp` | Forward `anc->explicit_materialized` in `PushDependentJoin` (`CTE_ANCHOR`) |
| `src/optimizer/optimizer_context.hpp` | Add `uint32_t large_in_hash_join_threshold = 64` to `OptimizerConfig` |
| `src/optimizer/optimizer.hpp` | Declare `RewriteLargeInListsInPlan` |
| `src/optimizer/optimizer.cpp` | Hash `anc.explicit_materialized` in `SignatureHasher`; invoke `RewriteLargeInListsInPlan` in Stage 3 after `SelectIndexesInPlan` |
| `src/optimizer/constant_folding.cpp` | Add fault-safe `OR` CNF common-factor extraction + safe absorption inside `SimplifyBoolExpr` |
| `src/optimizer/predicate_pushdown.cpp` | Add cross-`Aggregate` pushdown, `Subquery` forwarding relaxation, cross-`UNION`/`SET_OP` pushdown, and auto-materialized single/common-consumer `CTE` pushdown |
| `src/optimizer/equivalence_class.{hpp,cpp}` | Add `EcRangeBound`, `AddRangeBound`, `AddPredicateConstraint`, contradiction/tight-point checks, and scope-isolated range propagation with `SubtreeAlreadyGuaranteesColBound` idempotency |
| `src/optimizer/in_list_rewrite.cpp` *(new)* | Implement O(N) canonical-dedup `IN` (`SEMI`) & `NOT IN` (`IS NOT NULL` + `ANTI`) -> `LogicalValues` rewrite |
| `CMakeLists.txt` | Register `src/optimizer/in_list_rewrite.cpp` and new Phase 4.2a unit/integration test targets |
| `tests/unit/phase4_2a_rewrites_test.cpp` *(new)* | Unit tests for all 5 pillars, 3VL/NULL/fault/representation-sensitive/idempotency edge cases |
| `tests/integration/phase4_2a_integration_test.cpp` *(new)* | End-to-end SQL + `EXPLAIN` + result parity tests (indexed vs unindexed `IN`/`NOT IN`, `> 1024` `IN`, `GROUPING SETS`, `UNION`/`INTERSECT`/`EXCEPT`, `AS MATERIALIZED` fence vs auto-materialized CTE, EC range index scan, CNF factoring) |

---

## 6. Verification Strategy

1. **Compile Gate**: `cmake --build build -j 4` with **0 warnings** under `-Wall -Wextra -Wpedantic`.
2. **Unit Suite (`phase4_2a_rewrites_test.cpp`)**:
   - Cross-`Aggregate` pushdown: plain `GROUP BY`, `ROLLUP(a, b)` (pushes `a`? NO, `()` omits `a`! Pushes common prefix in `GROUPING SETS ((a, b), (a, c))` -> `a` YES, `b`/`c` NO), global `COUNT(*) HAVING FALSE` NOT pushed, `HAVING COUNT(*) > 5 AND 10 / a > 1` fault-safe NOT pushed, `GROUP BY f HAVING f::TEXT = '-0'` NOT pushed while `HAVING f > 0.0` IS pushed.
   - Cross-`UNION` / `SET_OP` / `CTE`: `UNION ALL`, `INTERSECT [ALL]`, `EXCEPT [ALL]` (including `-0.0`/`+0.0` `f::TEXT = '-0'` blocked, `10 / x > 1` on `EXCEPT` blocked so right-side `0` does not fault), explicit `AS MATERIALIZED` fence preserved, auto-materialized single-consumer and common-multi-consumer CTEs pushed into producer without violating `VOLATILE` producers.
   - EC range propagation: `a = b AND a >= 10` derives `b >= 10`, transitive 3-way `a = b AND b = c AND a > 5 AND c <= 20`, contradiction `a = b AND a > 10 AND b <= 10` folds to empty `LogicalValues` in `INNER` and `ON FALSE` in `LEFT`/`RIGHT`/`SEMI`/`ANTI`, tight point `a = b AND a >= 5 AND b <= 5` pins `5`, one-way `LEFT JOIN` isolation (never pushes back into preserved side), Stage 2 fixed-point convergence (`rewrite_converged == true`).
   - CNF factoring: `(a = 1 AND b = 2) OR (a = 1 AND c = 3)` -> `a = 1 AND (b = 2 OR c = 3)`, 3-way `(a = 1 AND b = 2) OR (a = 1 AND c = 3) OR (a = 1 AND d = 4)`, absorption `(a = 1 AND b = 2) OR a = 1 -> a = 1`, fault-safety (`(b = 1 AND 1 / a > 0) OR (b = 2 AND 1 / a > 0)` NOT hoisted when `b = 3, a = 0` must not divide by zero), 3VL NULL truth-table parity.
   - Large `IN` / `NOT IN`: `IN (1..1500)` (`> 1024`) rewrites to `HashJoin [SEMI]` over `Values`; unindexed `IN (1..100)` (`>= 64`) rewrites to `HashJoin [SEMI]`; indexed `IN (1..100)` keeps multi-range `IndexScan`; `enable_hashjoin = off` disables rewrite; `NOT IN (1..100)` rejects `NULL` rows via `IS NOT NULL` + `HashJoin [ANTI]`; `NOT IN (1..100, NULL)` returns 0 rows; `IN (1..100, NULL)` returns exact matching rows and rejects `NULL`s.
3. **Full Regression Gate**:
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% pass)
   - `ctest --test-dir build -L e2e --output-on-failure` (100% pass)
