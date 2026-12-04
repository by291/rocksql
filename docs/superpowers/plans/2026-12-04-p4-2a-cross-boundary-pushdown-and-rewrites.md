# RockSQL Phase 4.2a Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Phase 4.2a of RockSQL's Optimizer v2 roadmap: fault-safe `OR` CNF common-factor extraction, cross-`Aggregate`/`UNION`/`SET_OP`/auto-materialized-`CTE` predicate pushdown, equivalence-class range/inequality propagation, and Stage 3 post-index large `IN`/`NOT IN` list rewrites to `Hash Semi / Anti Join (Values)`.

**Architecture:** Extend RockSQL's Stage 2 bounded fixed-point rewrite passes (`constant_folding.cpp`, `predicate_pushdown.cpp`, `equivalence_class.{hpp,cpp}`) with strict 3VL, fault-ordering (`MayRaiseRuntimeError`), exact-type congruence (`IsExactFdType`), and explicit `AS MATERIALIZED` fence invariants (`LogicalCteAnchor::explicit_materialized`), then run a dedicated Stage 3 post-index pass (`src/optimizer/in_list_rewrite.cpp`) right after `SelectIndexesInPlan` that upgrades remaining large constant `IN`/`NOT IN` chains into `LogicalJoin(SEMI/ANTI, ..., LogicalValues)` while preserving sort elimination and `enable_hashjoin` toggles.

**Tech Stack:** C++20, CMake + Ninja (`-Wall -Wextra -Wpedantic`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), pytest (`e2e_pytest`).

**Spec:** [2026-12-04-p4-2a-cross-boundary-pushdown-and-rewrites-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-04-p4-2a-cross-boundary-pushdown-and-rewrites-design.md)

## Global Constraints

- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic` (`cmake --build build -j 4`).
- **Zero new external dependencies** (do not modify `vcpkg.json`).
- **English-only repository files**: all specs, plans, code comments, and Conventional Commit messages in English.
- **Never run `git push`**: local task-grouped commits only.
- **Stage 2 idempotency**: every Stage 2 rewrite must converge cleanly under `ComputePlanRewriteSignature` within `max_rewrite_iterations`.
- **PostgreSQL 3VL & fault-safety**: never introduce spurious runtime errors (`22012`, `22P02`, `22003`), alter `VOLATILE` call counts, break `-0.0`/`+0.0` / `'1 day'`/`'24 hours'` / `JSONB` equivalence, or penetrate explicit `AS MATERIALIZED` CTE fences.

## Review Focus

Five subtle failure modes implied by the spec that must be pinned by tests in their owning tasks:

1. **Nested `OR` inside `AND` / multi-level absorption with unsafe sibling** (`x <> 0 OR (x <> 0 AND 10 / y > 1)` and `(10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)`) must never reorder an unsafe conjunct ahead of its guard -> pinned in **Task 1**.
2. **Outer `VOLATILE`/`SUBQUERY` guard above `LogicalSubquery(LogicalUnion)` + faulting predicate** (`SELECT * FROM (t1 UNION ALL t2) s WHERE EXISTS(...) AND 10 / s.a > 1`) must propagate `has_above_guard` so `10 / s.a > 1` is not pushed into `t1`/`t2` -> pinned in **Task 2**.
3. **Auto-materialized CTE with an un-decorrelated `BoundSubqueryExpr` referencing the same `cte_id`** must not treat the single top-level `LogicalCteScan` as the sole consumer and must not push its filter into the producer -> pinned in **Task 2**.
4. **Stage 2 `PushDown` + `EquivalenceClasses` interaction on an auto-materialized CTE** (`a = c.k AND a >= 10`) must hoist `c.k >= 10` into the CTE producer without `EC` re-attaching a duplicate `LogicalFilter` onto `LogicalCteScan`, and must converge (`rewrite_converged == true`) -> pinned in **Task 3**.
5. **Streaming `ORDER BY pk LIMIT N` with unindexed `col IN (64..)` or `pk IN (1..1500)`** must preserve sort elimination (skip `SEMI`/`ANTI` rewrite when the direct scan child already satisfies the enclosing `LogicalSort`), and `WHERE x <> 0 AND (10 / x) IN (1..64)` must not bypass `x <> 0` -> pinned in **Task 4**.

---

### Task 1: Fault-Safe `OR` Common-Factor Extraction (CNF Factoring)

**Files:**
- Modify: `src/optimizer/constant_folding.cpp:676-718`
- Create: `tests/unit/phase4_2a_rewrites_test.cpp`
- Modify: `CMakeLists.txt:225` (register `tests/unit/phase4_2a_rewrites_test.cpp` in `rocksql_unit_tests`)

**Interfaces:**
- Consumes: `CollectAndConjunctViews`, `CombineAndConjuncts`, `BoundExprEquals`, `optimizer_detail::MayRaiseRuntimeError` (`src/optimizer/optimizer.hpp`, `src/optimizer/optimizer_internal.hpp`).
- Produces: Automatic CNF common-factor extraction & fault-safe absorption inside `FoldConstantExpr` / `FoldConstantsAndSimplifyPlan` for `BoolOp::OR`.

- [ ] **Step 1: Register `tests/unit/phase4_2a_rewrites_test.cpp` in `CMakeLists.txt` and write failing `Phase42aRewritesTest.OrCnfCommonFactorAndAbsorptionSafety`**

Test cases in `tests/unit/phase4_2a_rewrites_test.cpp`:
- `(a = 1 AND b = 2) OR (a = 1 AND c = 3)` folds to `a = 1 AND (b = 2 OR c = 3)` and pushes `a = 1` down (verifying extracted top-level `AND` conjunct `a = 1`).
- 3-way `(a = 1 AND b = 2) OR (a = 1 AND c = 3) OR (a = 1 AND d = 4)` extracts `a = 1`.
- Safe absorption: `(a = 1 AND b = 2) OR a = 1` folds to `a = 1`.
- Unsafe absorption aborted (Review Focus #1): `x <> 0 OR (x <> 0 AND 10 / y > 1)` evaluated on `(x = 1, y = 0)` succeeds and returns the row without `22012` division by zero.
- Preceding unsafe conjunct barrier (Review Focus #1): `(10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)` on `(x = 0, a = 0, b = 2)` still raises `22012` (not silently skipped by hoisting `a = 1` ahead of `10 / x > 1`).
- 3VL `NULL` truth-table parity over `(a, b, c) ∈ {NULL, 0, 1}^3` comparing factored vs unfactored evaluation.

- [ ] **Step 2: Build and run test to verify it fails**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest.OrCnfCommonFactorAndAbsorptionSafety" --output-on-failure`
Expected: FAIL (CNF factoring not yet implemented in `SimplifyBoolExpr`).

- [ ] **Step 3: Implement `TryExtractOrCommonFactors` inside `src/optimizer/constant_folding.cpp`**

In `src/optimizer/constant_folding.cpp` (anonymous namespace, called at the end of `SimplifyBoolExpr`'s `BoolOp::OR` branch when `kept.size() >= 2 && kept.size() <= 64`):
- Add `IsSafeToHoistConjunct(const BoundExpr* e)` checking `!MayRaiseRuntimeError(e)`, no `VOLATILE` scalar function, and no `BoundExprKind::SUBQUERY`.
- For each `kept[i]`, collect top-level `AND` views `C[i]` (bail if any `C[i].size() > 64`) and compute `safe_prefix_len[i]` = index of first conjunct failing `IsSafeToHoistConjunct`.
- Intersect safe prefixes across `i = 0 .. kept.size()-1` using `BoundExprEquals` (fast-reject after `i = 1`).
- Strip matched factors from each `C[i]`; if any residual `R[i]` is empty (`any_disjunct_empty`):
  - If ANY non-empty residual `R[j]` contains a conjunct failing `IsSafeToHoistConjunct`: abort and return `b` untouched.
  - Otherwise collapse residual `OR` to `TRUE` and return `SimplifyBoolExpr(AND(common_exprs))`.
- Otherwise rebuild `residual_or = SimplifyBoolExpr(OR(R...))` and return `SimplifyBoolExpr(AND(common_exprs..., residual_or))`.

- [ ] **Step 4: Build and verify test passes with 0 warnings**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest|ConstantFold" -j 4 --output-on-failure`
Expected: 0 warnings, 100% PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add CMakeLists.txt src/optimizer/constant_folding.cpp tests/unit/phase4_2a_rewrites_test.cpp
git commit -m "feat(optimizer): add fault-safe OR CNF common-factor extraction"
```

---

### Task 2: Cross-`Aggregate`, `Subquery`/`Distinct`, `UNION`/`SET_OP`, and Auto-Materialized `CTE` Predicate Pushdown

**Files:**
- Modify: `src/planner/logical_plan.hpp:414-430` (`LogicalCteAnchor::explicit_materialized`)
- Modify: `src/planner/logical_planner.cpp:393-396` (pass `explicit_mat`)
- Modify: `src/optimizer/subquery_decorrelate.cpp:1090-1108` (forward `anc->explicit_materialized`)
- Modify: `src/optimizer/optimizer.cpp:544-550` (mix `anc.explicit_materialized` in `SignatureHasher`)
- Modify: `src/optimizer/predicate_pushdown.cpp:307-368, 589-896`
- Modify: `tests/unit/phase4_2a_rewrites_test.cpp`

**Interfaces:**
- Consumes: `IsExactFdType` (`src/optimizer/logical_properties.hpp`), `MayRaiseRuntimeError` & `SubstituteColumnBindings` (`src/optimizer/optimizer_internal.hpp`).
- Produces:
  - `LogicalCteAnchor::explicit_materialized` (`bool`, default `false`, constructor trailing parameter `bool explicit_mat = false`).
  - Cross-boundary pushdown in `PushDownPredicatesInPlan` across `AGGREGATE`, `SUBQUERY`, `DISTINCT`, `UNION`, `SET_OP`, and auto-materialized `CTE_ANCHOR` with inherited `has_above_guard`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_2a_rewrites_test.cpp`**

Add two test cases:
- `Phase42aRewritesTest.CrossAggregateSubqueryDistinctPushdown`:
  - Plain `SELECT k, SUM(v) FROM t GROUP BY k HAVING k = 5` pushes `k = 5` below `LogicalAggregate` onto `LogicalGet`.
  - Derived table `SELECT * FROM (SELECT k, SUM(v) AS s FROM t GROUP BY k) sub WHERE sub.k = 5 AND sub.s > 10` pushes `k = 5` below `LogicalAggregate` while keeping `s > 10` above `LogicalAggregate`.
  - `GROUPING SETS ((a, b), (a, c))`: filter on `a = 1` pushes below `LogicalAggregate`; filters on `b = 2` or `c = 3` stay above `LogicalAggregate`.
  - `ROLLUP(a, b)`: filter on `a = 1` stays above `LogicalAggregate` (because `()` omits `a`).
  - Global scalar `SELECT COUNT(*) FROM t HAVING FALSE` keeps `FALSE` above `LogicalAggregate` (returns 0 rows, not 1 row with `COUNT = 0`).
  - Faulting `HAVING COUNT(*) > 5 AND 10 / k > 1` keeps `10 / k > 1` above `LogicalAggregate` (row with `k = 0, count = 1` does not fault).
  - Non-exact representation-sensitive `SELECT f, SUM(v) FROM t GROUP BY f HAVING f::TEXT = '-0'` stays above `LogicalAggregate`, while `HAVING f > 0.0` pushes below `LogicalAggregate`.
  - `LogicalDistinct` keeps `random() < 0.5` and `f::TEXT = '-0'` above `LogicalDistinct`.
- `Phase42aRewritesTest.CrossUnionSetOpAndAutoMaterializedCtePushdown`:
  - `SELECT * FROM (SELECT a FROM t1 UNION ALL SELECT a FROM t2) u WHERE u.a = 5` pushes `a = 5` into both `t1` and `t2`.
  - Outer guard over `Subquery(Union)` (Review Focus #2): `SELECT * FROM (SELECT a FROM t1 UNION ALL SELECT a FROM t2) u WHERE EXISTS (SELECT 1 FROM t1 WHERE FALSE) AND 10 / u.a > 1` does NOT push `10 / u.a > 1` into `t1`/`t2` (no `22012` on `a = 0`).
  - `INTERSECT` and `EXCEPT`: `a = 5` pushes into both children; `10 / a > 1` stays above `EXCEPT` (unmatched `0` in right side does not throw `22012`); `f::TEXT = '-0'` stays above `EXCEPT` (`(-0.0) EXCEPT (+0.0)` returns 0 rows).
  - Explicit `WITH c AS MATERIALIZED (SELECT id, v FROM t) SELECT v FROM c WHERE id = 42` preserves `explicit_materialized == true` and does NOT push `id = 42` into producer (even through correlated subquery decorrelation).
  - Auto-materialized single-consumer CTE (e.g., 2-ref `DEFAULT` CTE where one ref's branch is `WHERE FALSE`, or constructed `LogicalCteAnchor(..., explicit_mat=false)`) hoists safe `id = 42` into producer and removes it from consumer filter.
  - Auto-materialized multi-consumer CTE (`c1 JOIN c2`) hoists common safe conjunct (`id > 10`) shared by both scans into producer, while keeping non-common conjuncts on each scan; volatile producer (`nextval`) is never penetrated.
  - Auto-materialized CTE also referenced inside an un-decorrelated `BoundSubqueryExpr` (Review Focus #3) does NOT hoist single top-level scan's filter into producer.

- [ ] **Step 2: Build and run tests to verify they fail**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest.Cross" --output-on-failure`
Expected: FAIL.

- [ ] **Step 3: Add `explicit_materialized` plumbing across `logical_plan.hpp`, `logical_planner.cpp`, `subquery_decorrelate.cpp`, and `optimizer.cpp`**

- `src/planner/logical_plan.hpp`: add `bool explicit_materialized = false;` member and trailing `bool explicit_mat = false` constructor param to `LogicalCteAnchor`.
- `src/planner/logical_planner.cpp`: pass `cte->materialize == ast::CteMaterialize::MATERIALIZED` in `WrapWithCteAnchors`.
- `src/optimizer/subquery_decorrelate.cpp`: forward `anc->explicit_materialized` in `PushDependentJoin` (`case LogicalPlanKind::CTE_ANCHOR`, both `prod_corr` and uncorrelated branches).
- `src/optimizer/optimizer.cpp`: call `MixBool(anc.explicit_materialized);` in `SignatureHasher` (`case LogicalPlanKind::CTE_ANCHOR`).

- [ ] **Step 4: Implement cross-`Aggregate`, `Subquery`/`Distinct`, `UNION`/`SET_OP`, and auto-materialized `CTE` pushdown in `src/optimizer/predicate_pushdown.cpp`**

Include `"optimizer/logical_properties.hpp"` in `src/optimizer/predicate_pushdown.cpp` (for `IsExactFdType`) and implement per Spec §4.1–§4.3:
- Add `ExprContainsSubquery`, `IsCongruentForSqlEquality(expr, non_exact_bindings)`, `SubtreeContainsCrossBoundaryOp`, `PlanContainsVolatileForCtePushdown`, and `SubtreeHasSubqueryCteRef(node, cte_id)`.
- Thread `bool has_above_guard` into `PushDownRecursive(node, incoming_preds, has_above_guard = false)` (forwarding `has_above_guard || !stay_above.empty()` into children whenever a node retains predicates).
- Implement `LogicalAggregate` (`common_gb_indices` intersection, non-empty `refs`, `!MayRaiseRuntimeError`, `IsCongruentForSqlEquality`).
- Harden `LogicalDistinct` (non-volatile, subquery-free, `!MayRaiseRuntimeError` under `has_above_guard`, `IsCongruentForSqlEquality`).
- Update `HasSubqueryPushdownBarrier` + `LogicalSubquery` (preserve SPJ path when `!SubtreeContainsCrossBoundaryOp`, partition and propagate `has_above_guard` when cross-boundary op is present).
- Implement `LogicalUnion` (`UNION ALL` branch remapping with `has_above_guard || !keep_above.empty()` fault guard) and `LogicalSetOp` (`INTERSECT`/`EXCEPT` with mandatory `!MayRaiseRuntimeError` and `IsCongruentForSqlEquality`).
- Implement `LogicalCteAnchor` hoisting (single-consumer and all-consumer common conjunct intersection moved from consumer `LogicalFilter`s into producer when `!is_recursive && !explicit_materialized && !volatile_producer && !subquery_cte_ref`).

- [ ] **Step 5: Build and run targeted tests**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest|CteDagTest|RecursiveCteTest|CteStatsPropagationTest|PredicatePushdown|Decorrelat" -j 4 --output-on-failure`
Expected: 0 warnings, 100% PASS (including `CteDagTest`'s `AS MATERIALIZED` fence test).

- [ ] **Step 6: Commit Task 2**

```bash
git add src/planner/logical_plan.hpp src/planner/logical_planner.cpp src/optimizer/subquery_decorrelate.cpp src/optimizer/optimizer.cpp src/optimizer/predicate_pushdown.cpp tests/unit/phase4_2a_rewrites_test.cpp
git commit -m "feat(optimizer): add cross-Aggregate, Union, SetOp, and auto-materialized CTE predicate pushdown"
```

---

### Task 3: Equivalence-Class Range & Inequality Propagation + CTE Producer Anti-Duplication

**Files:**
- Modify: `src/optimizer/equivalence_class.hpp:49-119`
- Modify: `src/optimizer/equivalence_class.cpp:1-1110`
- Modify: `tests/unit/phase4_2a_rewrites_test.cpp`

**Interfaces:**
- Consumes: `CompareNonNullSqlValues` (`src/optimizer/optimizer.hpp`), `PushDownPredicatesInPlan` (`src/optimizer/predicate_pushdown.cpp`).
- Produces:
  - `struct EcRangeBound { Value value; bool inclusive = false; };`
  - `EquivalenceClass::lower_bound`, `EquivalenceClass::upper_bound` (`std::optional<EcRangeBound>`)
  - `EquivalenceClassSet::AddRangeBound(ColumnBinding, LogicalType, std::string, BinaryOp, const Value&)`
  - `EquivalenceClassSet::AddPredicateConstraint(const BoundExpr&)`
  - CTE-producer-aware `SubtreeAlreadyGuaranteesColEqConst` and `SubtreeAlreadyGuaranteesColBound` in `ApplyEquivalenceClassesInPlan`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_2a_rewrites_test.cpp`**

Add `Phase42aRewritesTest.EquivalenceClassRangePropagationContradictionsAndCteIdempotency`:
- Direct `EquivalenceClassSet` unit assertions:
  - `AddColumnEquality(a, b)` + `AddRangeBound(a, GTE, 10)` -> `GetClass(a)->lower_bound == (10, true)`.
  - Tightening: `>= 10` then `> 10` -> `(10, false)`; `> 10` then `>= 20` -> `(20, true)`.
  - Contradictions: `a > 10 AND b < 5`, `a > 5 AND b <= 5`, `a = 5 AND b > 5`, `a = 5 AND b < 5` -> `HasAnyContradiction() == true`.
  - Tight point: `a >= 5 AND b <= 5` -> pins constant `5` (`!constants.empty()`, `!HasAnyContradiction()`).
  - Non-orderable types (`BOOLEAN`, `JSONB`, `ARRAY`, `STRUCT`) rejected cleanly by `AddRangeBound`.
- Plan-level `Optimizer::Optimize` assertions:
  - `SELECT a.id, b.id FROM t1 a JOIN t2 b ON a.k = b.k WHERE a.k >= 100 AND a.k < 200` propagates `b.k >= 100 AND b.k < 200` down to `b` (enabling `IndexScan` on `t2(k)`!).
  - Cross-table contradiction in `INNER JOIN`: `WHERE a.k = b.k AND a.k > 50 AND b.k <= 50` folds to empty `LogicalValues`.
  - One-way `LEFT JOIN`: `SELECT * FROM t1 a LEFT JOIN t2 b ON a.k = b.k WHERE a.k >= 100` pushes `b.k >= 100` into `b`, while `ON a.k = b.k AND b.k >= 100` does NOT push `a.k >= 100` into preserved `a`; contradicting `ON a.k = b.k AND a.k > 10 AND b.k < 5` sets `ON FALSE` without dropping preserved rows of `a`.
  - Stage 2 fixed-point convergence + CTE anti-duplication (Review Focus #4): auto-materialized CTE joined with `a.k = c.k AND a.k >= 10` hoists `k >= 10` into producer, leaves ZERO duplicate `LogicalFilter` directly atop `LogicalCteScan`, and sets `ctx.stats->rewrite_converged == true`.

- [ ] **Step 2: Build and run test to verify it fails**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest.EquivalenceClassRange" --output-on-failure`
Expected: FAIL (compile error on missing `EcRangeBound` / `AddRangeBound`).

- [ ] **Step 3: Implement range bounds & propagation in `src/optimizer/equivalence_class.hpp` and `src/optimizer/equivalence_class.cpp`**

- Add `EcRangeBound`, `lower_bound`, `upper_bound`, `AddRangeBound`, and `AddPredicateConstraint` per Spec §4.4.1 (checking `IsEcOrderableType`, tightening via `CompareNonNullSqlValues`, merging bounds in `AddColumnEquality`, and running `CheckClassContradiction` including tight-point `>= C && <= C -> AddConstantToClass(C)`).
- Introduce `GuaranteedBounds` / `RangeBoundBindingMap` and `CteProducerMap = std::unordered_map<uint64_t, const LogicalPlanNode*>`.
- Update `CollectTopFilterEqualities` / `CollectInnerRegionEqualities` -> collect both equalities and range bounds via `AddPredicateConstraint`.
- Thread `outer_bounds` and `cte_producers` through `ApplyEcRecursive`, `ProcessInnerRegion`, `ApplyConstantsToInnerRegionLeaves`, and `ProcessOuterOrSemiJoin` (preserving exact `INNER` vs one-way `LEFT`/`RIGHT`/`SEMI`/`ANTI` vs isolated `FULL`/`MARK`/`SINGLE` semantics).
- Implement `SubtreeAlreadyGuaranteesColBound` and extend BOTH `SubtreeAlreadyGuaranteesColEqConst` and `SubtreeAlreadyGuaranteesColBound` to inspect `cte_producers` at `LogicalPlanKind::CTE_SCAN` (Spec §4.4.2).

- [ ] **Step 4: Build and run targeted tests**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest|Equiv|OptimizerContextRewriteLoopTest|OuterJoin" -j 4 --output-on-failure`
Expected: 0 warnings, 100% PASS.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/optimizer/equivalence_class.hpp src/optimizer/equivalence_class.cpp tests/unit/phase4_2a_rewrites_test.cpp
git commit -m "feat(optimizer): add equivalence-class range propagation and CTE producer anti-duplication"
```

---

### Task 4: Large `IN` / `NOT IN` List Rewrite to `Hash Semi / Anti Join (Values)`

**Files:**
- Modify: `src/optimizer/optimizer_context.hpp:70-100` (`OptimizerConfig::large_in_hash_join_threshold`)
- Modify: `src/optimizer/optimizer.hpp:110-145` (declare `RewriteLargeInListsInPlan`)
- Modify: `src/optimizer/optimizer.cpp:806-822` (call `RewriteLargeInListsInPlan` in Stage 3 after `SelectIndexesInPlan`)
- Create: `src/optimizer/in_list_rewrite.cpp`
- Modify: `CMakeLists.txt:84` (register `src/optimizer/in_list_rewrite.cpp` in `rocksql_core`)
- Modify: `tests/unit/phase4_2a_rewrites_test.cpp`

**Interfaces:**
- Consumes: `OptimizerContext` (`config.toggles.enable_hashjoin`, `config.large_in_hash_join_threshold`), `KeyCodec::EncodeValueAsc`, `FlattenAndConjuncts`, `CombineAndConjuncts`, `BoundExprEquals`, `optimizer_detail::MayRaiseRuntimeError`, `AllocateTableIndex`.
- Produces: `std::unique_ptr<LogicalPlanNode> RewriteLargeInListsInPlan(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_2a_rewrites_test.cpp`**

Add `Phase42aRewritesTest.LargeInAndNotInHashJoinRewriteAndGuards`:
- Unindexed column `WHERE u IN (1..100)` (`>= 64`) rewrites to `LogicalJoin(SEMI, ..., LogicalValues(100))` and executes with exact results.
- Indexed column `WHERE id IN (1..100)` (`<= 1024`) stays multi-range `LogicalIndexScan` (NOT rewritten to `SEMI` join).
- Oversized indexed column `WHERE id IN (1..1200)` (`> 1024`) rewrites to `LogicalJoin(SEMI, ..., LogicalValues(1200))` and returns exact rows.
- Deduplication: `WHERE u IN (1, 1, ..., 1)` (100 duplicates of `1`) has dedup count `1 < 64` -> does NOT rewrite to `SEMI` join.
- `enable_hashjoin = false`: skips rewrite completely (keeps `LogicalFilter`).
- `IN` with `NULL`: `WHERE u IN (1..80, NULL)` rewrites to `SEMI` over 80 non-NULL values; rows with `u IS NULL` are rejected and matching rows are returned.
- `NOT IN` without `NULL`: `WHERE u NOT IN (1..80)` rewrites to `LogicalJoin(ANTI, ..., LogicalFilter(u IS NOT NULL, child), LogicalValues(80))`; rows with `u IS NULL` are strictly excluded!
- `NOT IN` with `NULL` (pure): `WHERE u NOT IN (1..80, NULL)` folds to empty `LogicalValues` (returns 0 rows).
- `NOT IN` with `NULL` + unsafe sibling: `WHERE u NOT IN (1, NULL) AND 10 / v > 1` on `(u = 2, v = 0)` still raises `22012` (not folded to `FALSE`).
- Faulting LHS + guard ordering (Review Focus #5): `WHERE x <> 0 AND (10 / x) IN (1..80)` does NOT rewrite faulting LHS and does not raise `22012` on `x = 0`; `WHERE 10 / x > 1 AND u IN (1..80)` keeps `10 / x > 1` below the `SEMI` join.
- Sort-elimination preservation (Review Focus #5): `SELECT id, u FROM t WHERE u IN (1..80) ORDER BY id LIMIT 5` (where `id` is PK) skips `SEMI` rewrite so `PhysicalPlanner` retains streaming sort-eliminated `PhysicalLimit` (no `PhysicalTopN` / `PhysicalSort` in `EXPLAIN`).

- [ ] **Step 2: Build and run test to verify it fails**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest.LargeInAndNotIn" --output-on-failure`
Expected: FAIL (missing `large_in_hash_join_threshold` / `RewriteLargeInListsInPlan`).

- [ ] **Step 3: Implement `src/optimizer/in_list_rewrite.cpp` and wire into `OptimizerConfig`, `optimizer.hpp`, `optimizer.cpp`, and `CMakeLists.txt`**

- `src/optimizer/optimizer_context.hpp`: add `uint32_t large_in_hash_join_threshold = 64;` to `OptimizerConfig`.
- `src/optimizer/optimizer.hpp`: declare `RewriteLargeInListsInPlan(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);`.
- `src/optimizer/optimizer.cpp`: call `plan = RewriteLargeInListsInPlan(std::move(plan), ctx);` right after `SelectIndexesInPlan` in Stage 3.
- `CMakeLists.txt`: add `src/optimizer/in_list_rewrite.cpp` to `rocksql_core`.
- `src/optimizer/in_list_rewrite.cpp`: implement per Spec §4.6:
  - Early exit when `!ctx.config.toggles.enable_hashjoin || ctx.config.large_in_hash_join_threshold < 2`.
  - Top-down propagation of `const LogicalSort* enclosing_sort` through `LIMIT`, `PROJECTION`, `SUBQUERY`, `FILTER`; check `ScanSatisfiesSortOrder(child, *enclosing_sort)` for `LogicalIndexScan` and PK `LogicalGet` to preserve sort-eliminated scans.
  - On `LogicalFilter`: `IsEligibleLhs` (`!MayRaiseRuntimeError`, `!VOLATILE`, `!SUBQUERY`, non-empty `refs` subset of `child_bindings`, non-null valid type), O(N) `KeyCodec::EncodeValueAsc` dedup, Pattern A (`OR` -> `SEMI`), Pattern B1 (`NOT IN` with `NULL` -> empty `LogicalValues` iff all siblings safe), Pattern B2 (`NOT IN` -> `Filter(lhs IS NOT NULL)` + `ANTI`), and strict guard-order preservation placing any preceding unsafe conjuncts below the inserted join.

- [ ] **Step 4: Build and run targeted tests**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42aRewritesTest|IndexSelection|PropsTopNMerge|OptimizerGucTest" -j 4 --output-on-failure`
Expected: 0 warnings, 100% PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add CMakeLists.txt src/optimizer/optimizer_context.hpp src/optimizer/optimizer.hpp src/optimizer/optimizer.cpp src/optimizer/in_list_rewrite.cpp tests/unit/phase4_2a_rewrites_test.cpp
git commit -m "feat(optimizer): rewrite large IN and NOT IN lists to Hash Semi and Anti Joins"
```

---

### Task 5: End-to-End Integration Suite, Roadmap Ledger Sync & Final Verification Gate

**Files:**
- Create: `tests/integration/phase4_2a_integration_test.cpp`
- Modify: `CMakeLists.txt:299` (register `tests/integration/phase4_2a_integration_test.cpp` in `rocksql_integration_tests`)
- Modify: `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` (check off 5 Phase 4.2a items in §2.2 and mark **4.2a** `[x]` Done in §5)

**Interfaces:**
- Consumes: Full `Database` / `Session` SQL execution + `EXPLAIN` pipeline across all 5 Phase 4.2a pillars.
- Produces: End-to-end SQL + `EXPLAIN` + result-parity integration suite and updated Optimizer v2 roadmap ledger.

- [ ] **Step 1: Write `tests/integration/phase4_2a_integration_test.cpp` and register in `CMakeLists.txt`**

Cover end-to-end SQL queries asserting both `EXPLAIN` plan shape AND exact result parity (with `SET enable_hashjoin = on/off` cross-checks where applicable):
1. `CrossAggregateUnionSetOpAndCtePushdownEndToEnd`:
   - `EXPLAIN` confirms `IndexScan` underneath `HashAgg` for `SELECT k, SUM(v) FROM t GROUP BY k HAVING k = 42`, and inside derived table `SELECT * FROM (SELECT k, SUM(v) FROM t GROUP BY k) s WHERE s.k = 42`.
   - `GROUPING SETS ((a, b), (a, c))` pushes `a = 5` into `IndexScan` while returning exact rolled-up rows; `ROLLUP(a, b)` keeps exact grand-total & subtotal rows.
   - `UNION ALL`, `INTERSECT`, `EXCEPT` push `id = 42` into `IndexScan` on both tables and preserve `-0.0` / `+0.0` & `10 / x` fault semantics.
   - Explicit `AS MATERIALIZED` keeps `SeqScan` fence; auto-materialized CTE (multi-ref common filter & decorrelated single-consumer) pushes `IndexScan` into producer.
2. `EcRangePropagationAndCnfFactoringEndToEnd`:
   - `SELECT a.id, b.id FROM t1 a JOIN t2 b ON a.k = b.k WHERE a.k >= 950` uses `IndexScan` on BOTH `t1` and `t2`!
   - `(a.k = 42 AND a.v > 10) OR (a.k = 42 AND a.v < 5)` factors `a.k = 42` and uses `IndexScan` on `t1(k)` with exact results (including `NULL` rows).
   - Cross-table range contradiction `a.k = b.k AND a.k > 50 AND b.k < 10` returns 0 rows immediately (`Values` empty scan in `EXPLAIN`).
3. `LargeInAndNotInHashJoinParityEndToEnd`:
   - `IN (1..1500)` (`> 1024`) on PK table shows `HashJoin (SEMI)` + `Values` in `EXPLAIN` and matches expected row count + checksum.
   - Unindexed `u IN (1..120)` shows `HashJoin (SEMI)` and matches `SET enable_hashjoin = off` results identically; indexed `id IN (1..120)` keeps multi-range `IndexScan`.
   - `u NOT IN (1..120)` with `NULL`s in `t.u` shows `HashJoin (ANTI)` and matches `SET enable_hashjoin = off` results identically (excluding `NULL` rows); `u NOT IN (1..120, NULL)` returns 0 rows.
   - `ORDER BY id LIMIT 10` with `u IN (1..120)` preserves sort-eliminated `Limit` (no `TopN` / `Sort` in `EXPLAIN`) and returns exact top-10 rows.

- [ ] **Step 2: Build and run integration tests**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase42a" -j 4 --output-on-failure`
Expected: 0 warnings, 100% PASS.

- [ ] **Step 3: Sync roadmap ledger and commit Task 5**

Update [2026-12-03-optimizer-v2-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md):
- Check off all 5 Phase 4.2a items in §2.2.
- Mark **4.2a** `[x] Done` in §5 Progress Ledger with links to Spec & Plan and commit range.

```bash
git add CMakeLists.txt tests/integration/phase4_2a_integration_test.cpp docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md
git commit -m "test(optimizer): add Phase 4.2a integration suite and mark roadmap 4.2a complete"
```

- [ ] **Step 4: Run full final verification gate**

Run:
1. `cmake --build build -j 4` -> Expected: **0 warnings** under `-Wall -Wextra -Wpedantic`.
2. `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> Expected: **100% PASS**.
3. `ctest --test-dir build -L e2e --output-on-failure` -> Expected: **100% PASS**.
