# Optimizer Rewrite Infrastructure, `ValueDomain`, `ExprProperties`, `unordered_dense` & Mega-Function Decomposition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate `SignatureHasher` (709L) and `is_simple_oltp_plan` (181L) via dirty-flag Stage 2 convergence and `PlanFeatures` gating, move `RewriteLargeInListsInPlan` before `ReorderJoinsInPlan`, unify constant-interval solving (`ValueDomain`) and expression-property analysis (`ExprProperties`), unify `src/optimizer/` hash containers on `ankerl::unordered_dense`, decompose the 4 largest >700L rewrite/property monoliths (+ 3-way EC dedup), and enforce optimizer hygiene in `scripts/check_layer_deps.py` (Rule `2x`).

**Architecture:** Introduce two private optimizer analysis components (`src/optimizer/expr_properties.{hpp,cpp}` and `src/optimizer/value_domain.{hpp,cpp}`), thread explicit non-defaulted `bool* changed` overloads through all 6 Stage 2 passes behind a shared `RunStage2RewriteIteration` driver, protect `LogicalPropertyDeriver::cache_` with pointer-stable `std::deque<LogicalProperties>` + `ankerl::unordered_dense::map` indexing, and split monolithic switch bodies into 5–6 cohesive domain handlers each.

**Tech Stack:** C++20, CMake 3.22+, Ninja, GoogleTest, `ankerl::unordered_dense`, Python 3 (`scripts/check_layer_deps.py`, `pytest`), ASan+UBSan, TSan.

**Spec:** [2026-12-08-p7-w5a-optimizer-infra-value-domain-expr-properties-design.md](../specs/2026-12-08-p7-w5a-optimizer-infra-value-domain-expr-properties-design.md)

## Global Constraints

- Zero edits to production `src/` outside `src/optimizer/` (plus `CMakeLists.txt` for new `rocksql_optimizer` TUs and `scripts/check_layer_deps.py`).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Zero module SCCs and 100% pass across Rules `2a`–`2x` in `scripts/check_layer_deps.py`.
- `optimizer/value_domain.hpp` and `optimizer/expr_properties.hpp` are strictly private to internal `src/optimizer/*` (excluding `optimizer/optimizer.hpp`) and `tests/unit/*`.
- Code style: logical blank lines separating distinct steps and detailed inline comments; clean grouped commits without milestone numbers (`phase*` / `wave*`) in commit messages.
- All 4 final verification gates run strictly sequentially after the final code edit.

## Review Focus

- **`PlanFeatures` pass-gating completeness**: `LATERAL` joins (`LogicalPlanKind::DEPENDENT_JOIN` with zero `BoundExprKind::SUBQUERY`) must still trigger Stage 1b `DecorrelateSubqueries`; `JOIN ... ON` single-table predicates without `WHERE` and `Filter(CTE_SCAN)` must still trigger `PushDownPredicatesInPlan`; Stage 1b and `NormalizeInlinedSubtree` must still fold freshly synthesized expressions via `force_fold = true`.
- **Zero false-positive `changed` flags**: No-op Stage 2 passes (e.g., rebuilding an unchanged `BoundBinaryExpr`/`LogicalFilter`) must NEVER set `*changed = true`, preserving `rewrite_iterations == 1 && rewrite_converged` on already-optimal plans and `<= 3` on cascading rewrites.
- **Pre-join-order `RewriteLargeInListsInPlan` safety**: `CanIndexAbsorbInList` must check raw `disjuncts.size() <= kMaxIndexOrBranches (1024)` (matching `index_selection.cpp` pre-dedup) and reject `_rowid`; all safe non-rewritten conjuncts before the first unsafe conjunct must flush **below** inserted `SEMI`/`ANTI` joins so `WHERE u IN (1..100) AND id = 5` keeps `id = 5` on `LogicalGet` for `SelectIndexesInPlan` and keeps `SEMI` contiguous inside `HypergraphBuilder::ExtractNode`.
- **`PhysicalExpr` subquery & `nullptr` parity**: `ComputeExprProperties(const PhysicalExpr*)` must flag `PhysicalExprKind::SUBQUERY` (`kExprPropSubquery | kExprPropMayFaultCore`) and `OUTER_COLUMN_REF`; `IsUnsafeToSubstituteExpr` (`true` on `nullptr`) and `IsSafeToHoistBoolConjunct` (`false` on `nullptr`) must preserve exact `nullptr` semantics.
- **`LogicalPropertyDeriver::cache_` pointer stability under `unordered_dense`**: Simultaneous `Derive()` references (`constraint_rewrites.cpp`, `inlj_selection.cpp`, `cost_model_logical.cpp`) must never dangle on rehash — verified under `asan-ubsan`.

---

### Task 1: Unified `ExprProperties` & Duplicate Expression-Walker Retirement

**Files:**
- Create: `src/optimizer/expr_properties.hpp`, `src/optimizer/expr_properties.cpp`
- Modify: `CMakeLists.txt` (add `src/optimizer/expr_properties.cpp` to `rocksql_optimizer`)
- Modify: `src/optimizer/optimizer_internal.hpp`, `src/optimizer/constant_folding.cpp`, `src/optimizer/correl_analysis.cpp`, `src/optimizer/constraint_rewrites.cpp`, `src/optimizer/predicate_pushdown.cpp`, `src/optimizer/column_pruning.cpp`, `src/optimizer/in_list_rewrite.cpp`, `src/optimizer/cost_model_logical.cpp`, `src/optimizer/runtime_filter_pushdown.cpp`, `src/optimizer/equivalence_class.cpp`, `src/optimizer/logical_properties.cpp`, `src/optimizer/inlj_selection.cpp`, `src/optimizer/outer_join_simplify.cpp`, `src/optimizer/partitioned_topn.cpp`, `src/optimizer/eager_aggregation.cpp`, `src/optimizer/cte_cost_optimizer.cpp`, `src/optimizer/physical_ordered_agg.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/subquery_decorrelate.cpp`, `src/optimizer/physical_join_lowering.cpp`
- Test: `tests/unit/optimizer_rewrites_test.cpp`

**Interfaces:**
- Produces (`rocksql::optimizer_detail` in `optimizer/expr_properties.hpp`):
  - `ExprPropertyBits`, `ComputeExprProperties(const BoundExpr*)`, `ComputeExprProperties(const PhysicalExpr*)`
  - `HasAnyExprProp`, `ExprHasSubquery`, `ExprHasVolatile`, `ExprHasVolatileOrSubquery`, `ExprHasOuterRef`, `ExprHasParam`, `ExprMayRaiseError(expr, allow_param = false)`
  - `SubtreeHasSubqueryExpr(const LogicalPlanNode*)`, `CollectOrDisjunctViews(const BoundExpr*, std::vector<const BoundExpr*>*)`

- [ ] **Step 1:** Create `src/optimizer/expr_properties.hpp` and `src/optimizer/expr_properties.cpp` implementing single-pass `ComputeExprProperties` for both `BoundExpr` and `PhysicalExpr` (including `PhysicalExprKind::SUBQUERY` and `OUTER_COLUMN_REF`, conservative `sf.func == nullptr` -> `kExprPropVolatile`), `SubtreeHasSubqueryExpr`, and `CollectOrDisjunctViews`; register `src/optimizer/expr_properties.cpp` in `CMakeLists.txt`.
- [ ] **Step 2:** Add unit tests in `tests/unit/optimizer_rewrites_test.cpp` covering `ComputeExprProperties(BoundExpr*)`, `ComputeExprProperties(PhysicalExpr*)` (including `PhysicalSubqueryExpr` & `PhysicalOuterColRefExpr`), `allow_param` toggling, `sf.func == nullptr`, and `CollectOrDisjunctViews`.
- [ ] **Step 3:** Replace all ~20 duplicate expression-property walkers, 3 `CollectOrDisjunctViews` copies, and 3 duplicate `FlipComparisonOp` helpers across `src/optimizer/` while preserving `nullptr` semantics in `IsUnsafeToSubstituteExpr` / `IsSafeToHoistBoolConjunct` and retaining specialized `ExprHasOuterRefAtMinDepth`, `ExprContainsVolatileRecursive`, and `ExprMayFaultInBuild`.
- [ ] **Step 4:** Build `rocksql_frontend_opt_tests` and `rocksql_engine_unit_tests` (`0` warnings) and run `ctest --preset default -L "frontend_opt|engine_unit" --output-on-failure -j4` (100% PASS).
- [ ] **Step 5:** Commit with `refactor(optimizer): unify expression property analysis and helper walkers`.

---

### Task 2: Unified `ValueDomain` & Constant-Interval Solver Consolidation

**Files:**
- Create: `src/optimizer/value_domain.hpp`, `src/optimizer/value_domain.cpp`
- Modify: `CMakeLists.txt` (add `src/optimizer/value_domain.cpp` to `rocksql_optimizer`)
- Modify: `src/optimizer/equivalence_class.cpp`, `src/optimizer/constraint_rewrites.cpp`, `src/optimizer/selectivity_internal.hpp`, `src/optimizer/selectivity_scalar.cpp`, `src/optimizer/selectivity_extended.cpp`, `src/optimizer/index_selection.cpp`
- Test: `tests/unit/optimizer_rewrites_test.cpp`

**Interfaces:**
- Produces (`rocksql::optimizer_detail` in `optimizer/value_domain.hpp`):
  - `ScalarBound`, `IsFloatNanValue`, `IsOrderableDomainType` (including `BYTEA`), `EvalNonNullComparison`
  - `ValueDomain` (`TightenLower`, `TightenUpper`, `AddEqual`, `AddNotEqual`, `IntersectInSet`, `MarkKnownNull`, `MarkKnownNotNull`, `MarkContradicted`, `MergeFrom`, `IsContradicted`, `ValueSatisfiesBounds`, `ValueSatisfies`, `ImpliesComparison`, `RefutesComparison`)

- [ ] **Step 1:** Create `src/optimizer/value_domain.hpp` and `src/optimizer/value_domain.cpp` per Spec §4.2 (O(|neq_consts|) `ValueSatisfiesBounds`, exact contradicted-domain semantics `RefutesComparison == true` / `ImpliesComparison == false`, `BYTEA` support in `IsOrderableDomainType`, `-0.0/+0.0` & `NaN` handling via `CompareNonNullPgValues`); register `src/optimizer/value_domain.cpp` in `CMakeLists.txt`.
- [ ] **Step 2:** Add unit tests in `tests/unit/optimizer_rewrites_test.cpp` testing all `ValueDomain` operations, edge cases (`BYTEA`, `FLOAT8 NaN`, `-0.0/+0.0`, 3VL nullability, contradicted-domain implication/refutation, `MergeFrom`).
- [ ] **Step 3:** Migrate `equivalence_class.cpp` (keeping public `EquivalenceClass` fields synchronized), `constraint_rewrites.cpp` (preserving 3VL `is_known_not_null` guard and `NaN` rejection), `selectivity_internal.hpp` / `selectivity_scalar.cpp` / `selectivity_extended.cpp` (retiring `CompareCanonicalAsc` string allocations), and constant-comparison helpers in `index_selection.cpp`.
- [ ] **Step 4:** Build and run `ctest --preset default -L "frontend_opt|engine_unit" --output-on-failure -j4` (100% PASS, 0 warnings).
- [ ] **Step 5:** Commit with `refactor(optimizer): unify constant interval and contradiction solving in ValueDomain`.

---

### Task 3: Dirty-Flag Stage 2 Convergence, `PlanFeatures` Gating, Pre-Join-Order `RewriteLargeInListsInPlan` & Dead Overload Removal

**Files:**
- Modify: `src/optimizer/optimizer.hpp`, `src/optimizer/optimizer_internal.hpp`, `src/optimizer/optimizer.cpp`
- Modify: `src/optimizer/outer_join_simplify.hpp/.cpp`, `src/optimizer/predicate_pushdown.cpp`, `src/optimizer/equivalence_class.hpp/.cpp`, `src/optimizer/constraint_rewrites.hpp/.cpp`, `src/optimizer/partitioned_topn.hpp/.cpp`, `src/optimizer/constant_folding.cpp`
- Modify: `src/optimizer/cte_cost_optimizer.cpp`, `src/optimizer/in_list_rewrite.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/index_selection.cpp`
- Test: `tests/unit/oltp_fast_path_test.cpp`, `tests/unit/optimizer_context_rewrite_loop_test.cpp`, `tests/unit/optimizer_rewrites_test.cpp`

**Interfaces:**
- Produces:
  - Explicit non-defaulted `bool* changed` overloads on all 6 Stage 2 passes (zero default-arg redeclaration).
  - `optimizer_detail::PlanFeatures`, `CollectPlanFeatures(const LogicalPlanNode*)`, `RunStage2RewriteIteration(plan, ctx, bool* changed, bool force_fold = false)`, `kMaxIndexOrBranches = 1024`.

- [ ] **Step 1:** Add explicit non-defaulted `bool* changed` overloads to all 6 Stage 2 passes with strict zero-false-positive change tracking.
- [ ] **Step 2:** Delete `SignatureHasher`, `PlanRewriteSignature`, `ComputePlanRewriteSignature`, and `is_simple_oltp_plan` from `src/optimizer/optimizer.cpp`; implement `PlanFeatures` + `CollectPlanFeatures` + shared `RunStage2RewriteIteration` (covering `has_dependent_join` for `LATERAL`, `has_join || (has_filter && has_non_get_filter)` for `PushDownPredicates`, `force_fold` after Stage 1b and in `cte_cost_optimizer.cpp`'s `NormalizeInlinedSubtree`).
- [ ] **Step 3:** Move `RewriteLargeInListsInPlan` before `ReorderJoinsInPlan` in `Optimizer::Optimize`; implement `CanIndexAbsorbInList` (`raw_disjunct_count <= kMaxIndexOrBranches`, rejecting `_rowid`, checking prefix equalities) and flush all safe non-rewritten conjuncts before the first unsafe conjunct below inserted `SEMI`/`ANTI` joins; delete the 2 dead 0-caller `(CatalogView, snapshot_read_ts)` overloads (`ReorderJoinsInPlan`, `SelectIndexesInPlan`).
- [ ] **Step 4:** Update `OltpFastPathTest.H6OptimizerOltpFastPathAndSafetyGuards` for single-pass convergence (`rewrite_iterations == 1 && rewrite_converged`) and add tests for dirty-flag convergence and pre-join-order `RewriteLargeInListsInPlan` (including `WHERE u IN (1..100) AND id = 5` and multi-table join + large `IN`).
- [ ] **Step 5:** Build (`0` warnings) and run `ctest --preset default -L "frontend_opt|engine_unit|server_wire" --output-on-failure -j4` plus key integration suites (`OptimizerRewritesIntegrationTest`, `ConstraintRewritesIntegrationTest`, `OltpFastPathIntegrationTest`).
- [ ] **Step 6:** Commit with `refactor(optimizer): replace signature hashing and OLTP whitelist with dirty flags and PlanFeatures`.

---

### Task 4: Full `ankerl::unordered_dense` Unification Across `src/optimizer/`

**Files:**
- Modify: `src/optimizer/optimizer.hpp`, `src/optimizer/logical_properties.hpp/.cpp`, `src/optimizer/equivalence_class.hpp/.cpp`, `src/optimizer/optimizer_internal.hpp`, private `src/optimizer/*_internal.hpp`, and `src/optimizer/*.cpp`
- Modify: `tests/unit/column_binding_test.cpp`, `tests/unit/logical_properties_test.cpp`, `tests/unit/constraint_rewrites_test.cpp` (only sites calling `CollectReferencedBindings` or `LogicalProperties` set methods)

- [ ] **Step 1:** Convert `LogicalPropertyDeriver::cache_` to pointer-stable `std::deque<LogicalProperties> cache_storage_` + `ankerl::unordered_dense::map<const LogicalPlanNode*, size_t> cache_index_` and migrate `LogicalProperties`, `CteLogicalPropertiesMap`, `CollectReferencedBindings`, `EquivalenceClass`, and `optimizer_internal.hpp` to `ankerl::unordered_dense::map/set`.
- [ ] **Step 2:** Migrate internal `std::unordered_map` / `std::unordered_set` across `src/optimizer/*.cpp` and private `*_internal.hpp` headers (verifying zero iterator/reference invalidation hazards) and update the 3 affected unit tests.
- [ ] **Step 3:** Build all binaries (`0` warnings) and run `ctest --preset default -L "frontend_opt|engine_unit" --output-on-failure -j4` (100% PASS).
- [ ] **Step 4:** Commit with `refactor(optimizer): unify optimizer hash containers on ankerl::unordered_dense`.

---

### Task 5: Restrained Mega-Function Decomposition (4 Monoliths + 3-Way EC Dedup)

**Files:**
- Modify: `src/optimizer/logical_properties.hpp/.cpp` (`ComputeNode` -> 6 cohesive private handlers)
- Modify: `src/optimizer/predicate_pushdown.cpp` (`PushDownRecursive` -> 6 cohesive static helpers)
- Modify: `src/optimizer/subquery_decorrelate.cpp` (`PushDependentJoin` -> 6 cohesive static helpers)
- Modify: `src/optimizer/column_pruning.cpp` (`PruneSubtree` -> 5 cohesive static helpers)
- Modify: `src/optimizer/equivalence_class.cpp` (collapse 3 `SubtreeAlreadyGuarantees*` copies into 1 parameterized `SubtreeAlreadySatisfiesPredicate`)

- [ ] **Step 1:** Decompose `LogicalPropertyDeriver::ComputeNode`, `PushDownRecursive`, `PushDependentJoin`, and `PruneSubtree` per Spec §4.5 with logical blank lines and detailed comments.
- [ ] **Step 2:** Collapse `SubtreeAlreadyHasExprConjunct`, `SubtreeAlreadyGuaranteesColEqConst`, and `SubtreeAlreadyGuaranteesColBound` in `equivalence_class.cpp` into one parameterized helper.
- [ ] **Step 3:** Build (`0` warnings) and run `ctest --preset default -L "frontend_opt|engine_unit" --output-on-failure -j4` (100% PASS).
- [ ] **Step 4:** Commit with `refactor(optimizer): decompose monolithic rewrite and property derivation functions`.

---

### Task 6: Compile-Firewall & Optimizer-Hygiene Rule `2x` (`scripts/check_layer_deps.py`)

**Files:**
- Modify: `scripts/check_layer_deps.py`

- [ ] **Step 1:** Implement Rule `2x` per Spec §4.6:
  - Private header isolation for `optimizer/value_domain.hpp` and `optimizer/expr_properties.hpp` (allowed only in internal `src/optimizer/*` excluding `optimizer/optimizer.hpp`, and `tests/unit/*`).
  - Zero non-comment references to `SignatureHasher`, `PlanRewriteSignature`, or `is_simple_oltp_plan` in `src/optimizer/`.
  - Zero duplicate expression-walker function definitions outside `src/optimizer/expr_properties.{hpp,cpp}` (anchored to exact full-identifier definitions so `ExprContainsVolatileRecursive` and legitimate call sites never false-positive).
- [ ] **Step 2:** Verify `python3 scripts/check_layer_deps.py` PASS (Rules `2a`–`2x`, 0 SCCs).
- [ ] **Step 3:** Commit with `chore(scripts): enforce optimizer hygiene and private analysis headers in Rule 2x`.

---

### Task 7: Whole-Branch Adversarial Review, 4 Sequential Verification/Sanitizer Gates, & Doc Sync

**Files:**
- Modify: `docs/superpowers/specs/2026-12-08-p7-w5a-optimizer-infra-value-domain-expr-properties-design.md` (`Status: Completed` + `## 6. Verification Summary`)
- Modify: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (add `Wave 5a` `[x]` Complete row + check Wave 5 items completed by 5a)

- [ ] **Step 1:** Dispatch a fresh `research` subagent ("Wave 5a Whole-Branch Reviewer") to audit all Wave 5a commits against Spec §§1–5 and Review Focus; fix & commit any real Critical/Important findings before running final gates.
- [ ] **Step 2 (Gate 1/4):** Run `python3 scripts/check_layer_deps.py` (Rules `2a`–`2x` PASS, 0 SCCs).
- [ ] **Step 3 (Gate 2/4):** Run `cmake --build --preset default -j8` (`0` warnings), `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS), and `ctest --preset default -L e2e --output-on-failure` (100% PASS).
- [ ] **Step 4 (Gate 3/4):** Run `cmake --build --preset asan-ubsan -j8` (`0` warnings) and `ctest --preset asan-ubsan -L "frontend_opt|engine_unit" --output-on-failure -j4` (`0` errors, `0` leaks).
- [ ] **Step 5 (Gate 4/4):** Run `cmake --build --preset tsan -j8` (`0` warnings) and `ctest --preset tsan -L "frontend_opt|execution" --output-on-failure -j4` (`0` data races).
- [ ] **Step 6:** Update the Wave 5a spec and master architecture roadmap, and commit with `docs: record optimizer infrastructure and analysis unification completion`.
