# Phase 7 Wave 5a Design Spec: Optimizer Rewrite Loop, `ValueDomain`, `ExprProperties`, `unordered_dense` & Mega-Function Decomposition

- **Date**: 2026-12-08
- **Status**: Completed (`1851dcb`)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R5` (part 1 — rewrite convergence & mega-function decomposition), `R16-intervals` (unified `ValueDomain` + `ExprProperties`), `C.5` (`ankerl::unordered_dense` in `src/optimizer/`)
- **Predecessor**: [Wave 4c](2026-12-08-p7-w4c-test-consolidation-and-unit-binary-split-design.md) (`Completed`, `465e9bf`)
- **Successor**: Wave 5b (Unified `CostModel`, Shared `LogicalProperties` Cardinality & Dual-Format HTAP `StorageAccessPath`) -> Wave 5c (Unified Property-Enforced Physical Optimizer)

---

## 1. Intent & Why Split Wave 5

`src/optimizer/` + `src/planner/` currently spans **57,484 LOC** across 61 files. Trying to refactor rewrite infrastructure, cost-model calibration, `StorageAccessPath`, and physical search unification in one monolithic wave would mix zero-plan-drift infrastructure cleanup with high-risk EXPLAIN plan shifts. Splitting Wave 5 into three waves isolates risk cleanly:

- **Wave 5a (This Spec — Optimizer Infrastructure & Analysis Unification)**: Pure optimizer foundation cleanup with near-zero plan drift. Eliminates `SignatureHasher` (709L) and `is_simple_oltp_plan` (181L), reorders `RewriteLargeInListsInPlan` before `ReorderJoinsInPlan`, consolidates duplicate constant-interval solvers into `ValueDomain` and ~20 expression-property walkers into `ExprProperties`, migrates hot optimizer maps to `ankerl::unordered_dense`, and decomposes the 4 largest >700L rewrite/property monoliths before Wave 5b touches `LogicalPropertyDeriver` and `CostModel`.
- **Wave 5b (Deferred)**: Unify `cost_model_logical.cpp` / `cost_model_physical.cpp` cardinality & `CostParameters`, retire `EstimateLegacyRangeFraction`, and introduce `StorageAccessPath` / `TableFormat`.
- **Wave 5c (Deferred)**: Unify `join_order.cpp`, `index_selection.cpp`, `physical_optimizer.cpp`, and `cte_cost_optimizer.cpp` into a single property-enforced physical optimizer and strip physical hints from `LogicalPlanNode`.

---

## 2. Goals, Non-Goals & Constraints

### Goals
1. **Dirty-flag Stage 2 convergence & zero brittle bypasses**:
   - Thread an optional `bool* changed = nullptr` out-parameter through all 6 Stage 2 rewrite passes (`SimplifyOuterJoinsInPlan`, `PushDownPredicatesInPlan`, `ApplyEquivalenceClassesInPlan`, `ApplyConstraintRewritesInPlan`, `RewritePartitionedTopNInPlan`, `FoldConstantsAndSimplifyPlan`).
   - Delete `SignatureHasher` / `PlanRewriteSignature` (~709L) and `is_simple_oltp_plan` (~181L) from `src/optimizer/optimizer.cpp`.
   - Introduce a lightweight single-pass `PlanFeatures` bitmask (~50L) that gates irrelevant passes in O(1) (without any error-prone OLTP whitelist) and share one `RunStage2RewriteIteration(...)` helper between `Optimizer::Optimize` and `cte_cost_optimizer.cpp`'s `NormalizeInlinedSubtree`.
   - Move `RewriteLargeInListsInPlan` before `ReorderJoinsInPlan` with an explicit index-absorption guard so multi-range indexed `IN` lists (`<= kMaxIndexOrBranches = 1024`) stay eligible for `SelectIndexesInPlan` while oversized / unindexed `IN`/`NOT IN` joins participate in DPhyp join ordering.
   - Delete the 2 dead 0-caller `(CatalogView, snapshot_read_ts)` convenience overloads (`ReorderJoinsInPlan`, `SelectIndexesInPlan`).
2. **Unified constant-interval solver (`src/optimizer/value_domain.{hpp,cpp}`)**:
   - Consolidate constant `Value` interval tightening, point-pinning, exclusion/IN-set tracking, 3VL contradiction/tautology detection, and bound implication across `EquivalenceClass`, `ConstraintRewrites`, and `Selectivity` (`ColumnIntervalAccum`, replacing `CompareCanonicalAsc`'s per-comparison `std::string` allocations with `CompareNonNullPgValues`), plus share constant-bound helpers with `IndexSelection`.
3. **Unified expression property bitmask (`src/optimizer/expr_properties.{hpp,cpp}`)**:
   - Single-pass `ComputeExprProperties(const BoundExpr*)` and `ComputeExprProperties(const PhysicalExpr*)` returning an `ExprPropertyFlags` bitmask (`kHasVolatile`, `kHasSubquery`, `kHasOuterRef`, `kHasAggregate`, `kHasWindow`, `kHasParam`, `kMayRaiseError`, `kMayRaiseErrorIgnoringParam`).
   - Collapse all ~20 duplicated `ContainsSubquery`, `ContainsVolatile` / `HasVolatileOrSubquery`, `ContainsOuterRef`, and `MayRaiseRuntimeError*` walkers across `src/optimizer/`, unifying `sf.func == nullptr` conservatively as `kHasVolatile`.
   - Centralize `CollectOrDisjunctViews` (3 duplicates) and eliminate 3 duplicate `FlipComparisonOp` definitions.
4. **Hot `ankerl::unordered_dense` migration**:
   - Replace hot `std::unordered_map` / `std::unordered_set` instances in `src/optimizer/` with `ankerl::unordered_dense::map` / `ankerl::unordered_dense::set` while preserving strict pointer/reference stability (notably backing `LogicalPropertyDeriver::cache_` with `std::deque<LogicalProperties>` + `ankerl::unordered_dense::map<const LogicalPlanNode*, size_t>`).
5. **Restrained mega-function decomposition (avoid over-fragmentation)**:
   - Decompose the 4 genuine >700L monoliths in Wave 5a scope (`LogicalPropertyDeriver::ComputeNode` 1,662L, `PushDownRecursive` 997L, `PushDependentJoin` 834L, `PruneSubtree` 791L) into ~5–7 cohesive per-operator-category handler methods each, and collapse the 3 copy-pasted ~245L `SubtreeAlreadyGuarantees*` functions in `equivalence_class.cpp` into one parameterized helper.
6. **Permanent compile-firewall / optimizer-hygiene Rule `2x`** in `scripts/check_layer_deps.py`.

### Non-Goals
- Do NOT touch `src/optimizer/cost_model_{logical,physical}.cpp` costing formulas or delete `EstimateLegacyRangeFraction` (Wave 5b).
- Do NOT introduce `StorageAccessPath` / `TableFormat` (Wave 5b).
- Do NOT refactor `join_order.cpp`, `index_selection.cpp`, `physical_optimizer.cpp`, or `physical_join_lowering.cpp` search algorithms, and do NOT force symbolic `$param` / prefix-`LIKE` ranges from `IndexSelection` into constant `ValueDomain` (Wave 5c).
- Do NOT touch production `src/` outside `src/optimizer/` (and `CMakeLists.txt` for new `rocksql_optimizer` TUs).
- Do NOT alter SQL semantics or regress any existing EXPLAIN plan shapes except where intentionally updated (`H6OptimizerOltpFastPathAndSafetyGuards` testing `PlanFeatures` single-pass convergence instead of the deleted `is_simple_oltp_plan` bypass, plus improved join ordering when large `IN` lists are rewritten before `ReorderJoinsInPlan`).

### Hard Constraints
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Zero regressions across Rules `2a`–`2x` and 0 module SCCs in `scripts/check_layer_deps.py`.
- All new headers (`value_domain.hpp`, `expr_properties.hpp`) remain strictly private to `src/optimizer/` (never included by `optimizer.hpp`, `planner/`, `execution/`, `ddl/`, or `server/`).
- Code style: logical blank lines separating distinct steps and detailed inline comments; clean grouped commits without milestone numbers in commit messages.

---

## 3. Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
| :--- | :--- | :--- | :---: |
| **A (Selected)** | Full Wave 5a: dirty-flag Stage 2 + delete `SignatureHasher` & `is_simple_oltp_plan` (`PlanFeatures` gating) + reorder `RewriteLargeInListsInPlan` + unified `ValueDomain` & `ExprProperties` + safe `unordered_dense` migration + restrained decomposition of the 4 >700L Wave 5a monoliths | Cleanly resolves all Wave 5a foundation debt and splits `LogicalPropertyDeriver::ComputeNode` (1,662L) right before Wave 5b modifies it; keeps `IndexSelection` symbolic bounds and `CostModel` formulas untouched so plan drift stays near zero | **Picked** |
| **B (Minimal)** | Same infrastructure, `ValueDomain`, `ExprProperties`, and `unordered_dense`, but leave the 4 >700L monoliths untouched | Slightly smaller diff, but forces Wave 5b to edit a 1,662L monolithic `ComputeNode` switch | Rejected |
| **C (Full-Sweep)** | Also generalize `ValueDomain` to hold symbolic `BoundExpr` ranges (`index_selection.cpp`) and delete `EstimateLegacyRangeFraction` (`selectivity_scalar.cpp`) | Mixes Wave 5b selectivity/cost calibration drift and Wave 5c index-selection rewrites into Wave 5a | Rejected |

---

## 4. Detailed Design

### 4.1 Stage 2 Dirty-Flag Convergence, `PlanFeatures` Gating & Pass Ordering

#### A. Pass Signatures (Explicit Non-Defaulted Overloads — Zero Default-Arg Redeclaration)
Four of the six Stage 2 passes (`SimplifyOuterJoinsInPlan`, `ApplyEquivalenceClassesInPlan`, `ApplyConstraintRewritesInPlan`, `RewritePartitionedTopNInPlan`) are declared in both `src/optimizer/optimizer.hpp` and their pass-specific headers (`outer_join_simplify.hpp`, `equivalence_class.hpp`, `constraint_rewrites.hpp`, `partitioned_topn.hpp`). To avoid C++ default-argument redeclaration errors in TUs that include both headers while keeping 100% source compatibility for existing unit tests (`optimizer_rewrites_test.cpp`, `logical_properties_test.cpp`), declare explicit non-defaulted 1-arg/2-arg and `+ bool* changed` overloads:

```cpp
// In respective headers (`outer_join_simplify.hpp`, `optimizer.hpp`,
// `equivalence_class.hpp`, `constraint_rewrites.hpp`, `partitioned_topn.hpp`):
[[nodiscard]] std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);
```

**Strict Zero-False-Positive `changed` Invariant** (critical for `optimizer_context_rewrite_loop_test.cpp` asserting `rewrite_iterations <= 3` and `rewrite_converged == true`):
- Every pass initializes nothing to `false` if the caller passes an accumulator, OR the driver passes a fresh `bool pass_changed = false;` per pass and ORs it into `iter_changed`. **Convention**: each pass treats `*changed` as a **sticky flag** (`if (changed != nullptr) *changed = true;` ONLY when an actual structural or expression transformation occurs; callers initialize `bool changed = false;` before calling).
- Specific false-positive traps that MUST be guarded:
  1. `FoldConstantsAndSimplifyPlan`: rebuilding an unchanged `BoundBinaryExpr` / `BoundBoolExpr` / `LogicalFilter` must NOT set `*changed = true`. Only actual folds (constant evaluated, identity/annihilator removed, `NOT` pushed/cancelled, `OR` common factor extracted, filter merged/eliminated, `WHERE FALSE` -> empty `LogicalValues`, empty propagation across join/agg/sort/limit) set `*changed = true`.
  2. `PushDownPredicatesInPlan`: splitting a `LogicalFilter` into conjuncts and immediately re-combining the exact same conjuncts onto the exact same node with no conjunct moved, split across a join/projection/agg/union, or folded into a join condition must NOT set `*changed = true`.
  3. `ApplyEquivalenceClassesInPlan`: building an `EquivalenceClassSet` that emits zero new derived predicates and folds zero contradictions must NOT set `*changed = true`. When its internal `PushDownPredicatesInPlan` call moves a predicate, propagate its `changed` flag.
  4. `SimplifyOuterJoinsInPlan`: only converting a join type (`FULL -> LEFT/RIGHT/INNER`, `LEFT/RIGHT -> INNER`) sets `*changed = true`.
  5. `ApplyConstraintRewritesInPlan`: only eliminating a join, dropping `DISTINCT`, pruning `GROUP BY` keys, simplifying `ANY_VALUE`, or pruning a scan/filter to empty `LogicalValues` sets `*changed = true`.
  6. `RewritePartitionedTopNInPlan`: only converting `Filter(Window(...))` into `LogicalPartitionedTopN` sets `*changed = true`.

#### B. Lightweight `PlanFeatures` Structural Bitmask (Replaces `is_simple_oltp_plan` & `SignatureHasher`)
Delete `class SignatureHasher`, `PlanRewriteSignature`, `ComputePlanRewriteSignature` (`optimizer.cpp:61–769`), and `is_simple_oltp_plan` (`optimizer.cpp:796–992`).

Add a lightweight internal struct & single-pass tree scanner in `src/optimizer/optimizer_internal.hpp` / `src/optimizer/optimizer.cpp`:

```cpp
struct PlanFeatures {
  bool has_subquery_expr = false;   // Any BoundExprKind::SUBQUERY in any node
  bool has_dependent_join = false;  // Any LogicalPlanKind::DEPENDENT_JOIN (LATERAL)
  bool has_join = false;            // Any JOIN / DEPENDENT_JOIN / INLJ
  bool has_outer_join = false;      // Any LEFT / RIGHT / FULL join
  bool has_filter = false;          // Any FILTER (or non-null DML where_predicate)
  bool has_non_get_filter = false;  // Any FILTER whose direct child is NOT LogicalGet
                                    // (covers Filter(CTE_SCAN), Filter(Projection),
                                    // Filter(Filter), Filter(Subquery), Filter(Join), etc.)
  bool has_window = false;          // Any WINDOW node
  bool has_aggregate = false;       // Any AGGREGATE node
  bool has_distinct = false;        // Any DISTINCT node
  bool has_cte = false;             // Any CTE_ANCHOR / RECURSIVE_UNION / CTE_SCAN
  bool has_in_or_neq = false;       // Any BoolOp::OR or BinaryOp::NEQ reachable inside
                                    // a LogicalFilter::predicate (walking nested ANDs)
};

[[nodiscard]] PlanFeatures CollectPlanFeatures(const LogicalPlanNode* root) noexcept;
```

**Unified `RunStage2RewriteIteration` helper** (declared in `optimizer_internal.hpp`, defined in `optimizer.cpp`, shared by `Optimizer::Optimize` and `cte_cost_optimizer.cpp`'s `NormalizeInlinedSubtree`):

```cpp
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RunStage2RewriteIteration(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed, bool force_fold = false);
```

Inside `RunStage2RewriteIteration`:
1. Compute `const PlanFeatures feat = CollectPlanFeatures(plan.get());` in a single O(nodes + exprs) walk (zero heap allocations!).
2. Gate each pass cleanly on its exact structural precondition:
   - `SimplifyOuterJoinsInPlan`: only if `feat.has_outer_join`.
   - `PushDownPredicatesInPlan`: only if `feat.has_join || (feat.has_filter && feat.has_non_get_filter)` — note that `feat.has_join` MUST be included unconditionally even when `feat.has_filter == false` because `PushDownIntoJoin` pushes single-table `JOIN ... ON` predicates down into join children even when there is no `WHERE` clause, and `has_non_get_filter` includes `Filter(CTE_SCAN)` so `CTE_ANCHOR` producer hoisting still triggers.
   - `ApplyEquivalenceClassesInPlan`: only if `feat.has_join || feat.has_filter` (inside EC, single-conjunct single-table `col op const` already exits in microseconds without mutating anything, and multi-conjunct `id = 1 AND id = 2` still runs contradiction detection!).
   - `ApplyConstraintRewritesInPlan`: only if `ctx.config.enable_constraint_rewrites && (feat.has_join || feat.has_distinct || feat.has_aggregate || feat.has_filter)` so both `CHECK` and `NOT NULL` (`IS NULL`) pruning ALWAYS run.
   - `RewritePartitionedTopNInPlan`: only if `ctx.config.toggles.enable_partitioned_topn && feat.has_window && feat.has_filter`.
   - `FoldConstantsAndSimplifyPlan`: run if `force_fold` OR any earlier pass in this iteration set `iter_changed == true` (Builder-Check Call: passing `force_fold = (iter == 0 && ran_decorrelate)` in `Optimizer::Optimize` ensures expressions synthesized by Stage 1b `DecorrelateSubqueries` are folded on iteration 1, and passing `force_fold = true` in `cte_cost_optimizer.cpp`'s `NormalizeInlinedSubtree` ensures freshly spliced CTE subtrees are always folded, while simple non-subquery plans still skip redundant folding on iter 1).
3. **Top-level `Optimizer::Optimize` pipeline**:
   - **Stage 1a**: `FoldConstantsAndSimplifyPlan(plan)` (always).
   - **Stage 1b**: `const PlanFeatures pre_decorrel = CollectPlanFeatures(plan.get());`; run `Optimizer::DecorrelateSubqueries` ONLY if `pre_decorrel.has_subquery_expr || pre_decorrel.has_dependent_join` (covering both scalar/IN/EXISTS subqueries AND `LATERAL` joins lowered directly to `DEPENDENT_JOIN`). Record `const bool ran_decorrelate = pre_decorrel.has_subquery_expr || pre_decorrel.has_dependent_join;`.
   - **Stage 2 (Bounded Fixed-Point Loop)**:
     ```cpp
     const uint32_t max_iters =
         std::clamp(ctx.config.max_rewrite_iterations, 1u,
                    kMaxRewriteIterationsLimit);
     uint32_t iterations_run = 0;
     bool converged = false;

     for (uint32_t iter = 0; iter < max_iters; ++iter) {
       ++iterations_run;
       bool iter_changed = false;
       const bool force_fold = (iter == 0 && ran_decorrelate);
       plan = RunStage2RewriteIteration(std::move(plan), ctx, &iter_changed,
                                        force_fold);
       if (plan == nullptr) {
         return nullptr;
       }
       if (!iter_changed) {
         converged = true;
         break;
       }
     }
     ```
     - **Observe**: For `SELECT v FROM fast_t WHERE id = 1 + 2`, Stage 1a folds `1 + 2 -> 3`, Stage 1b skips decorrelation (`!has_subquery_expr`), Stage 2 Iteration 1 skips `SimplifyOuterJoins`, `PushDownPredicates`, `RewritePartitionedTopN`, and `FoldConstants`, runs lightweight `ApplyEquivalenceClasses` (no-op) + `ApplyConstraintRewrites` (no-op) -> `iter_changed == false` -> exits immediately with `rewrite_iterations == 1, rewrite_converged == true`!
     - **Observe on `optimizer_context_rewrite_loop_test.cpp` (`max_rewrite_iterations = 1`)**: For a multi-round query (`LEFT JOIN` simplified in iter 1 or pushed filter exposing simplification in iter 2), iter 1 sets `iter_changed = true`, loop ends at `max_iters == 1` with `iterations_run == 1, converged == false` — preserving exact semantics of `optimizer_context_rewrite_loop_test.cpp:386–407`!
     - **Observe on `oltp_fast_path_test.cpp` (`H6OptimizerOltpFastPathAndSafetyGuards`)**: Update this test to assert single-pass convergence (`rewrite_iterations == 1 && rewrite_converged`) for simple OLTP `SELECT`/`UPDATE`/`DELETE`/`INSERT VALUES` while confirming that `CHECK` contradiction (`v < 0`), same-column contradiction (`id = 1 AND id = 2`), `id IS NULL` on PK, `NOT IN`, and joins still produce exact pruned / optimized plans (e.g., empty `LogicalValues` for contradictions/`IS NULL`, join plan for `JOIN`).
   - **Stage 2.5**:
     - `OptimizeCteDecisionsInPlan`: only if `feat.has_cte`.
     - `ApplyEagerAggregationInPlan`: only if `feat.has_aggregate && feat.has_join`.
   - **Stage 3 (Reordered)**:
     1. `RewriteLargeInListsInPlan`: only if `feat.has_in_or_neq` (**MOVED BEFORE `ReorderJoinsInPlan`**!).
     2. `ReorderJoinsInPlan`: only if `feat.has_join` (re-checked after `RewriteLargeInListsInPlan` / Stage 2.5 since CTE inlining or large-IN rewriting can introduce new `LogicalJoin` nodes!).
     3. `SelectIndexesInPlan`: runs whenever the plan has scans (`GET` or `INLJ` / `JOIN`).
   - **Stage 4**:
     - `PruneColumnsInPlan` + `FinalizeCoveringFlags`.

#### C. `RewriteLargeInListsInPlan` Pre-Join-Order Index Guard & Safe Predicate Placement
When `RewriteLargeInListsInPlan` runs before `ReorderJoinsInPlan` and `SelectIndexesInPlan`, `LogicalFilter` over `LogicalGet` has NOT yet been absorbed into `IndexScanSpec::ranges`. Two invariants are required in `src/optimizer/in_list_rewrite.cpp`:

1. **Exact Index-Absorption Guard (`CanIndexAbsorbInList`)**:
   - Returns `true` (skipping `SEMI` join rewrite so `SelectIndexesInPlan` can generate multi-range `IndexScan`) iff ALL hold:
     1. `ctx.config.toggles.enable_indexscan` is `true`.
     2. **Raw** `raw_disjunct_count <= kMaxIndexOrBranches` (`1024`, shared constant in `optimizer_internal.hpp` matching `index_selection.cpp:1017, 2200` verbatim — checking raw disjunct count pre-deduplication ensures zero gap where `CanIndexAbsorbInList` skips a >1024 raw list with duplicates that `SelectIndexesInPlan` also rejects!).
     3. `cur_child->kind == LogicalPlanKind::GET` with non-null `table`, and `matched->lhs->kind == BoundExprKind::COLUMN_REF`.
     4. Resolve the referenced `table_col_idx` in `LogicalGet`, rejecting hidden `_rowid` columns (`IsHiddenRowIdColumn`): it matches a key column `key_cols[k]` of either the Primary Key (`!table->has_hidden_rowid && !table->pk_col_indices.empty()`) OR any visible secondary index (`idx.created_commit_ts <= ctx.snapshot_read_ts`), AND every prefix column `key_cols[0 .. k-1]` has an equality conjunct (`col = const` or `col = param`) in the same `LogicalFilter` conjunct list.
   - For `NOT IN` (`BinaryOp::NEQ` runs), indexes never absorb `<>`, so `CanIndexAbsorbInList` is NOT applied; `NOT IN (..., NULL)` still folds to empty `LogicalValues` (now early enough for `ReorderJoinsInPlan`!) and large `NOT IN` still rewrites to `ANTI` join with `IS NOT NULL` guard.
2. **Preventing Stranded Trailing Safe Predicates Above `SEMI`/`ANTI` (Builder-Check Call)**:
   - Previously, `RewriteFilterNode` flushed only *preceding* conjuncts below an inserted `SEMI`/`ANTI` join and left *trailing* conjuncts in a `LogicalFilter` above it. Before reordering, that was benign only because `SelectIndexesInPlan` had already absorbed indexed predicates.
   - Now, partition the conjuncts before the first unsafe (`IsUnsafeConjunct`) conjunct into: (a) **non-rewritten safe conjuncts** (including index-eligible `id = 5` appearing *after* `u IN (1..100)`), which are ALL flushed **below** the inserted `SEMI`/`ANTI` joins directly onto `LogicalGet`, and (b) **rewritten large `IN`/`NOT IN` joins** stacked cleanly on top with ZERO intervening `LogicalFilter` above them. Any unsafe conjunct and every conjunct following it remain in a `LogicalFilter` **above** the joins (preserving left-to-right fault-order safety like `10 / x > 1 AND u IN (...)`).
   - Result: `WHERE u IN (1..100) AND id = 5` keeps `id = 5` directly on `LogicalGet` for `SelectIndexesInPlan`, AND multi-table queries like `WHERE a.u IN (1..100) AND a.x = 5` leave `LogicalJoin(SEMI)` directly contiguous inside `HypergraphBuilder::ExtractNode` so DPhyp reorders it globally!
- Also in `in_list_rewrite.cpp`, accept an optional `bool* changed` overload (or re-run `CollectPlanFeatures` post-pass) so `Optimizer::Optimize` knows if a new `LogicalJoin(SEMI/ANTI)` was introduced and `ReorderJoinsInPlan` should run.

#### D. Retire Dead `(CatalogView, snapshot_read_ts)` Overloads
Delete the 2 dead 0-caller overloads from `src/optimizer/optimizer.hpp`, `src/optimizer/join_order.cpp`, and `src/optimizer/index_selection.cpp`:
- `ReorderJoinsInPlan(std::unique_ptr<LogicalPlanNode>, const CatalogView&, uint64_t)`
- `SelectIndexesInPlan(std::unique_ptr<LogicalPlanNode>, const CatalogView&, uint64_t)`
*(Retain `Optimizer::Optimize(..., CatalogView, ts)` and `Planner::*` overloads which have active test callers.)*

---

### 4.2 Unified `ValueDomain` (`src/optimizer/value_domain.{hpp,cpp}`)

Private to `src/optimizer/` (never included by `optimizer.hpp` or outside `src/optimizer/`).

#### A. Data Structures & API
```cpp
namespace rocksql::optimizer_detail {

// Single-sided constant scalar bound (`col > value`, `col >= value`, etc.).
struct ScalarBound {
  Value value;
  bool inclusive = false;
};

// Returns true iff `v` is a non-NULL `FLOAT8` IEEE-754 `NaN`.
[[nodiscard]] bool IsFloatNanValue(const Value& v) noexcept;

// Returns true iff `type` supports total SQL ordering compatible with
// `CompareNonNullPgValues` (all scalar numeric/temporal/string/BYTEA/bool/UUID
// types; excludes JSONB/ARRAY/COMPOSITE/INVALID).
[[nodiscard]] bool IsOrderableDomainType(const LogicalType& type) noexcept;

// Evaluates `a <op> b` for two non-NULL same-type `Value`s using
// `CompareNonNullPgValues`.
[[nodiscard]] bool EvalNonNullComparison(BinaryOp op, const Value& a,
                                         const Value& b) noexcept;

// Canonical constant-value domain for a single column/equivalence class:
// tracks lower/upper interval bounds, exact equality pin, excluded values
// (`<>`), finite `IN` candidate set, and 3VL nullability facts.
class ValueDomain {
 public:
  // Tightens `col > v` / `col >= v`. Returns true iff the bound actually
  // became strictly tighter. Updates `contradicted_` if `lower > upper` or
  // equality/IN-set conflicts; if `pin_singleton` is true and `lower == upper`
  // with both inclusive, pins `eq_const_`.
  bool TightenLower(const Value& v, bool inclusive,
                    bool pin_singleton = false);

  // Tightens `col < v` / `col <= v`. Returns true iff strictly tighter.
  bool TightenUpper(const Value& v, bool inclusive,
                    bool pin_singleton = false);

  // Pins `col = v` (also tightens lower/upper if `tighten_bounds` is true).
  // Sets `contradicted_` if an unequal `eq_const_` was already pinned or `v`
  // falls outside `[lower, upper]`.
  bool AddEqual(const Value& v, bool tighten_bounds = false);

  // Records `col <> v` (deduplicated via `CompareNonNullPgValues`).
  void AddNotEqual(const Value& v);

  // Intersects an `IN (v1, v2, ...)` finite candidate set with existing
  // bounds / `in_set_`. Empty intersection sets `contradicted_`.
  void IntersectInSet(const std::vector<Value>& values);

  void MarkKnownNull() noexcept;
  void MarkKnownNotNull() noexcept;
  void MarkContradicted() noexcept { contradicted_ = true; }

  // Merges another `ValueDomain` (intersection of facts; used when unioning
  // two `EquivalenceClass`es).
  void MergeFrom(const ValueDomain& other, bool pin_singleton = false);

  // Queries:
  [[nodiscard]] bool IsContradicted() const noexcept;
  // Checks `v` against `eq_const_`, `neq_consts_`, `lower_`, and `upper_`
  // ONLY (O(|neq_consts|), used internally when iterating `in_set_` to avoid
  // O(|in_set|^2)).
  [[nodiscard]] bool ValueSatisfiesBounds(const Value& v) const noexcept;
  // Full domain membership check including `in_set_` if present.
  [[nodiscard]] bool ValueSatisfies(const Value& v) const noexcept;
  // Returns true iff every non-NULL value satisfying this domain satisfies
  // `col <op> target`. When `IsContradicted()` is true, returns `false`
  // (matching `constraint_rewrites.cpp`'s `any_viable` tautology contract).
  [[nodiscard]] bool ImpliesComparison(BinaryOp op,
                                       const Value& target) const noexcept;
  // Returns true iff no value satisfying this domain can satisfy `col <op> target`.
  // When `IsContradicted()` is true, returns `true`.
  [[nodiscard]] bool RefutesComparison(BinaryOp op,
                                       const Value& target) const noexcept;

  // Accessors:
  [[nodiscard]] bool is_known_null() const noexcept { return is_known_null_; }
  [[nodiscard]] bool is_known_not_null() const noexcept {
    return is_known_not_null_;
  }
  [[nodiscard]] const std::optional<Value>& eq_const() const noexcept {
    return eq_const_;
  }
  [[nodiscard]] const std::vector<Value>& neq_consts() const noexcept {
    return neq_consts_;
  }
  [[nodiscard]] const std::optional<ScalarBound>& lower() const noexcept {
    return lower_;
  }
  [[nodiscard]] const std::optional<ScalarBound>& upper() const noexcept {
    return upper_;
  }
  [[nodiscard]] const std::optional<std::vector<Value>>& in_set() const noexcept {
    return in_set_;
  }

 private:
  void RecomputeContradiction() noexcept;

  bool is_known_null_ = false;
  bool is_known_not_null_ = false;
  bool contradicted_ = false;
  std::optional<Value> eq_const_;
  std::vector<Value> neq_consts_;
  std::optional<ScalarBound> lower_;
  std::optional<ScalarBound> upper_;
  std::optional<std::vector<Value>> in_set_;
};

}  // namespace rocksql::optimizer_detail
```

#### B. Consumer Migrations (Exact Semantics Preservation)
1. **`EquivalenceClass` (`equivalence_class.hpp`, `equivalence_class.cpp`)**:
   - Replace `MergeLowerBound`, `MergeUpperBound`, `CheckClassContradiction`, and `BoundImpliesTarget` with `ValueDomain` operations (`TightenLower(..., /*pin_singleton=*/true)`, `TightenUpper(..., /*pin_singleton=*/true)`, `AddEqual`, `MergeFrom`, `IsContradicted`, `ImpliesComparison`).
   - Keep `EquivalenceClass`'s existing public fields (`constants`, `lower_bound`, `upper_bound`, `has_contradiction`) synchronized in `equivalence_class.cpp` (including appending conflicting constants to `constants` on contradiction for exact compatibility with `ec_outerjoin_test.cpp`, `optimizer_rewrites_test.cpp`, and `physical_properties.cpp`), so `equivalence_class.hpp` does NOT need to include `optimizer/value_domain.hpp`.
   - **NaN / `-0.0` note**: `CompareNonNullPgValues` already implements exact PG total order (`-0.0 == +0.0`, `NaN == NaN > +Inf`), matching existing `EquivalenceClass` behavior.
2. **`ConstraintRewrites` (`constraint_rewrites.cpp`)**:
   - Replace local `ValueBound`, `ColumnFacts`, `IsFloatNanValue`, `EvalNonNullCmp`, `ColCmpConstGuaranteedFalse`, and `ColCmpConstGuaranteedTrue` (~300 LOC) with `ValueDomain` (`TightenLower`/`TightenUpper`/`AddEqual`/`AddNotEqual`/`IntersectInSet`/`MarkKnownNull`/`MarkKnownNotNull`/`IsContradicted`/`RefutesComparison`/`ImpliesComparison`).
   - Preserve the exact 3VL `CHECK` refutation guard (`domain.is_known_not_null()` required before refuting a `CHECK` predicate so `NULL` rows yielding `UNKNOWN` never falsely prune a table) and `IsFloatNanValue` rejection on `FLOAT8 NaN` literals in `CHECK` facts.
3. **`Selectivity` (`selectivity_internal.hpp`, `selectivity_scalar.cpp`, `selectivity_extended.cpp`)**:
   - Replace `ColumnIntervalAccum` + `AccumulateRangeBound` (`CompareCanonicalAsc`, which allocated two `std::string`s via `KeyCodec::EncodeValueAsc` per comparison!) with `ValueDomain` + a `bool touched` flag.
   - Preserve cross-type coercion (`CoerceConstantToColumnTypeForStats`: `ALWAYS_FALSE` -> `domain.MarkContradicted()`, `ALWAYS_TRUE_NON_NULL` -> `touched = true`, `EXACT` -> `TightenLower` / `TightenUpper`).
   - Check `domain.IsContradicted()` to return `0.0` selectivity directly.
4. **`IndexSelection` (`index_selection.cpp`)**:
   - Keep symbolic (`$param` / outer-ref / prefix-`LIKE`) `IndexScanRange` extraction in `index_selection.cpp` (Wave 5c territory), and reuse `optimizer_detail::IsOrderableDomainType` / `EvalNonNullComparison` where constant bounds are compared so zero duplicated comparison switches remain.

---

### 4.3 Unified `ExprProperties` (`src/optimizer/expr_properties.{hpp,cpp}`)

Private to `src/optimizer/` (never included by `optimizer.hpp` or outside `src/optimizer/`).

#### A. Bitmask & Single-Pass Analyzer
```cpp
namespace rocksql::optimizer_detail {

enum ExprPropertyBits : uint32_t {
  kExprPropNone = 0,
  kExprPropVolatile = 1u << 0,      // VOLATILE scalar func OR unresolved func == nullptr
  kExprPropSubquery = 1u << 1,      // BoundExprKind::SUBQUERY / PhysicalExprKind::SUBQUERY (shallow)
  kExprPropOuterRef = 1u << 2,      // BoundExprKind::OUTER_COLUMN_REF / PhysicalExprKind::OUTER_COLUMN_REF
  kExprPropAggregate = 1u << 3,     // BoundExprKind::AGGREGATE
  kExprPropWindow = 1u << 4,        // BoundExprKind::WINDOW
  kExprPropParam = 1u << 5,         // BoundExprKind::PARAM / PhysicalExprKind::PARAM
  kExprPropMayFaultCore = 1u << 6,  // Faults excluding PARAM (cast, scalar func, unary minus, div/mod/arith/regex/json, subquery)
};

// Computes all properties of `expr` in one non-allocating traversal.
// `nullptr` returns `kExprPropNone`.
// Both `BoundExpr` and `PhysicalExpr` overloads handle `SUBQUERY`,
// `OUTER_COLUMN_REF`, `PARAM`, `SCALAR_FUNC`, `CAST`, `UNARY`, and `BINARY`
// identically (`PhysicalExprKind::SUBQUERY` sets `kExprPropSubquery | kExprPropMayFaultCore`).
[[nodiscard]] uint32_t ComputeExprProperties(const BoundExpr* expr) noexcept;
[[nodiscard]] uint32_t ComputeExprProperties(const PhysicalExpr* expr) noexcept;

// Inline convenience predicates (zero extra traversal when caller reuses mask):
[[nodiscard]] inline bool HasAnyExprProp(uint32_t props,
                                         uint32_t mask) noexcept {
  return (props & mask) != 0;
}

// Convenience single-call wrappers for call sites needing one check:
[[nodiscard]] inline bool ExprHasSubquery(const BoundExpr* e) noexcept {
  return (ComputeExprProperties(e) & kExprPropSubquery) != 0;
}
[[nodiscard]] inline bool ExprHasVolatile(const BoundExpr* e) noexcept {
  return (ComputeExprProperties(e) & kExprPropVolatile) != 0;
}
[[nodiscard]] inline bool ExprHasVolatile(const PhysicalExpr* e) noexcept {
  return (ComputeExprProperties(e) & kExprPropVolatile) != 0;
}
[[nodiscard]] inline bool ExprHasVolatileOrSubquery(const BoundExpr* e) noexcept {
  return (ComputeExprProperties(e) & (kExprPropVolatile | kExprPropSubquery)) != 0;
}
[[nodiscard]] inline bool ExprHasVolatileOrSubquery(const PhysicalExpr* e) noexcept {
  return (ComputeExprProperties(e) & (kExprPropVolatile | kExprPropSubquery)) != 0;
}
[[nodiscard]] inline bool ExprHasOuterRef(const BoundExpr* e) noexcept {
  return (ComputeExprProperties(e) & kExprPropOuterRef) != 0;
}
[[nodiscard]] inline bool ExprHasParam(const BoundExpr* e) noexcept {
  return (ComputeExprProperties(e) & kExprPropParam) != 0;
}
[[nodiscard]] inline bool ExprMayRaiseError(const BoundExpr* e,
                                            bool allow_param = false) noexcept {
  const uint32_t mask = allow_param ? kExprPropMayFaultCore
                                    : (kExprPropMayFaultCore | kExprPropParam);
  return (ComputeExprProperties(e) & mask) != 0;
}
[[nodiscard]] inline bool ExprMayRaiseError(const PhysicalExpr* e,
                                            bool allow_param = false) noexcept {
  const uint32_t mask = allow_param ? kExprPropMayFaultCore
                                    : (kExprPropMayFaultCore | kExprPropParam);
  return (ComputeExprProperties(e) & mask) != 0;
}

// Shared plan-level helper (replaces duplicates in constraint_rewrites & column_pruning):
[[nodiscard]] bool SubtreeHasSubqueryExpr(const LogicalPlanNode* root) noexcept;

// Shared flat OR-disjunct collector (replaces 3 duplicates in in_list_rewrite,
// constraint_rewrites, and index_selection):
void CollectOrDisjunctViews(const BoundExpr* expr,
                            std::vector<const BoundExpr*>* out);

}  // namespace rocksql::optimizer_detail
```

#### B. Exact Semantics & Unified Edge Cases
- **`sf.func == nullptr` unification**: Always sets `kExprPropVolatile` (conservative, matches existing `optimizer_detail::ExprHasVolatileOrSubquery`, `logical_properties.cpp`, `inlj_selection.cpp`, `outer_join_simplify.cpp`, and `correl_analysis.cpp`).
- **Callers collapsed onto `expr_properties.hpp`**:
  1. `ContainsSubquery` (6 duplicates -> `ExprHasSubquery` + `SubtreeHasSubqueryExpr`): `correl_analysis.cpp` (keep `ContainsSubqueryExpr` forwarding to `ExprHasSubquery`), `constraint_rewrites.cpp`, `predicate_pushdown.cpp`, `column_pruning.cpp`, `optimizer.cpp`.
  2. `ContainsVolatile` / `HasVolatileOrSubquery` (10+ duplicates -> `ComputeExprProperties` / `ExprHasVolatile*`): `constant_folding.cpp` (`ExprHasVolatileOrSubquery`, `IsSafeToHoistBoolConjunct` — preserving `expr != nullptr` guard), `in_list_rewrite.cpp`, `cost_model_logical.cpp` (`HasUnsafeParallelExpr` for both `BoundExpr` & `PhysicalExpr`), `runtime_filter_pushdown.cpp` (`ExprIsVolatileOrHasSubquery`), `equivalence_class.cpp` (`ExprContainsUnsafeForEcFold`), `constraint_rewrites.cpp` (`ExprContainsVolatile`, `ExprIsPureAndFaultFree`), `predicate_pushdown.cpp` (`ExprContainsVolatileScalar`), `logical_properties.cpp` (`HasVolatileScalarFunc`), `inlj_selection.cpp` (`ExprHasVolatileOrFault`), `outer_join_simplify.cpp` (`HasUnsafeProjectionExprForNullAnalysis` -> `expr == nullptr || HasAnyExprProp(props, kExprPropVolatile | kExprPropSubquery | kExprPropAggregate)`), `correl_analysis.cpp` (`IsUnsafeToSubstituteExpr` -> `expr == nullptr || HasAnyExprProp(props, kExprPropVolatile | kExprPropSubquery | kExprPropAggregate | kExprPropWindow | kExprPropOuterRef)`).
  3. `ContainsOuterRef` (4 flat duplicates -> `ExprHasOuterRef`): `predicate_pushdown.cpp`, `partitioned_topn.cpp`, `eager_aggregation.cpp`, `cte_cost_optimizer.cpp`. *(Depth-aware recursive `ExprHasOuterRefAtMinDepth` in `correl_analysis.cpp` and `BoundSelect`-recursing `ExprContainsVolatileRecursive` in `predicate_pushdown.cpp` stay as specialized helpers because they descend into `BoundSubqueryExpr::subquery`.)*
  4. `MayRaiseRuntimeError*` (4 copies -> `ExprMayRaiseError(expr, allow_param)`): `constant_folding.cpp` (forwarding `MayRaiseRuntimeError` -> `ExprMayRaiseError(e, false)`), `physical_ordered_agg.cpp` (`allow_param = true`), `index_selection.cpp` (`allow_param = true`), `subquery_decorrelate.cpp:2882` (`allow_param = true`). *(Keep specialized `ExprMayFaultInBuild` in `subquery_decorrelate.cpp:1894` which whitelists lossless casts & total string functions.)*
  5. `CollectOrDisjunctViews` (3 copies -> `expr_properties.cpp`): `in_list_rewrite.cpp`, `constraint_rewrites.cpp`, `index_selection.cpp`.
  6. `FlipComparisonOp` (3 duplicates -> `optimizer_detail::FlipComparisonOp` in `optimizer_internal.hpp`): delete local copies in `equivalence_class.cpp`, `constraint_rewrites.cpp`, and `physical_join_lowering.cpp`.

---

### 4.4 Hot `ankerl::unordered_dense` Migration & Pointer-Stability Guarantee

`unordered_dense::unordered_dense` is already transitively `PUBLIC` on `rocksql_optimizer` via `rocksql_txn`.

#### A. Pointer-Stable `LogicalPropertyDeriver::cache_`
`LogicalPropertyDeriver::Derive(const LogicalPlanNode&)` returns `const LogicalProperties&`, and callers (`constraint_rewrites.cpp:826–827`, `inlj_selection.cpp`, `cost_model_logical.cpp`) hold two `const LogicalProperties&` references simultaneously across `Derive()` calls. Converting `cache_` directly to `ankerl::unordered_dense::map<const LogicalPlanNode*, LogicalProperties>` would cause dangling-reference UB on rehash!

**Design**: Replace `std::unordered_map<const LogicalPlanNode*, LogicalProperties> cache_;` in `src/optimizer/logical_properties.hpp` with:
```cpp
std::deque<LogicalProperties> cache_storage_;
ankerl::unordered_dense::map<const LogicalPlanNode*, size_t> cache_index_;
```
- `std::deque::emplace_back(...)` guarantees **never invalidating references or pointers** to existing elements!
- `cache_index_` stores lightweight `(const LogicalPlanNode*, size_t)` pairs with cache-friendly open addressing.
- `Clear()` clears both `cache_index_` and `cache_storage_`.

#### B. Full `src/optimizer/` Hash Container Unification (Zero Dual-Container Mixing)
Codebase audit confirms **zero** production files outside `src/optimizer/` depend on `LogicalProperties`, `CteLogicalPropertiesMap`, `EquivalenceClass`, or `CollectReferencedBindings` (only 2–3 unit tests touch them directly), while `src/optimizer/` has ~80 internal call sites of `CollectReferencedBindings` and dozens of `LogicalProperties::{Closure, HasUniqueKeySubsetOf, Determines}` calls.

Therefore, unify **all** optimizer hash maps and sets cleanly onto `ankerl::unordered_dense::map` / `ankerl::unordered_dense::set` across `src/optimizer/` (eliminating per-node `std::unordered_*` heap allocations AND avoiding any dual-container conversions):
- **Optimizer headers**:
  - `src/optimizer/optimizer.hpp`: `CollectReferencedBindings(const BoundExpr*, ankerl::unordered_dense::set<ColumnBinding>*)`
  - `src/optimizer/logical_properties.hpp`: `LogicalProperties::non_null_bindings`, `HasUniqueKeySubsetOf`, `Closure`, `Determines`, `CteLogicalPropertiesMap::{cte_producers, work_table_producers}`, `LogicalPropertyDeriver::cache_index_` (paired with `std::deque<LogicalProperties> cache_storage_` for pointer/reference stability)
  - `src/optimizer/equivalence_class.hpp`: `EquivalenceClass::member_names`, `EquivalenceClassSet::binding_to_id_`
  - `src/optimizer/optimizer_internal.hpp`: `IsCongruentForSqlEquality`, `SubstituteColumnBindings`, `EstimateBestInljJoinCost`
  - Private `*_internal.hpp` structs (`selectivity_internal.hpp`, `index_selection_internal.hpp`, `physical_optimizer_internal.hpp`, `cost_model_internal.hpp`) where no value address is held across insertions
- **Optimizer `.cpp` files**: Migrate internal `std::unordered_map` / `std::unordered_set` across `src/optimizer/*.cpp` (keeping `std::unordered_map` ONLY if a local structure genuinely requires node/pointer stability across insertions, with an inline comment explaining why — zero such cases were found outside `LogicalPropertyDeriver::cache_`).
- **External unit test updates**: Update the few unit test sites calling `CollectReferencedBindings` or `LogicalProperties::{Closure, HasUniqueKeySubsetOf, Determines}` (`tests/unit/column_binding_test.cpp`, `tests/unit/logical_properties_test.cpp`, `tests/unit/constraint_rewrites_test.cpp`) to use `ankerl::unordered_dense::set<ColumnBinding>`.
- **Zero regressions on public `src/planner/` / `src/server/` APIs**: `src/planner/` and `src/server/` are untouched; `PhysicalCteStatsMap` / `cost_model.hpp` types referenced outside `src/optimizer/` (if any) stay consistent with their callers.

---

### 4.5 Restrained Mega-Function Decomposition (4 Monoliths + 1 EC Dedup)

To keep `src/optimizer/` readable without over-fragmenting into dozens of tiny stubs, decompose only the **4 >700L Wave 5a monoliths** into **5–7 cohesive domain handlers each**, plus collapse the 3 copy-pasted EC helpers:

1. **`LogicalPropertyDeriver::ComputeNode` (`src/optimizer/logical_properties.cpp`, 1,662L -> dispatch + 6 private methods)**:
   - `ComputeLeafScan(const LogicalPlanNode&)` (`GET`, `VALUES`, `CTE_SCAN`, `WORK_TABLE_SCAN`, `TABLE_FUNC_SCAN`)
   - `ComputeFilterAndProjection(const LogicalPlanNode&)` (`FILTER`, `PROJECTION`, `SUBQUERY`)
   - `ComputeJoin(const LogicalPlanNode&)` (`JOIN`, `DEPENDENT_JOIN`, `INDEX_NESTED_LOOP_JOIN`)
   - `ComputeAggDistinctWindow(const LogicalPlanNode&)` (`AGGREGATE`, `DISTINCT`, `WINDOW`, `PARTITIONED_TOP_N`)
   - `ComputeSetOpAndCte(const LogicalPlanNode&)` (`SET_OP`, `CTE_ANCHOR`, `RECURSIVE_UNION`)
   - `ComputeOrderLimitDml(const LogicalPlanNode&)` (`SORT`, `LIMIT`, `LOCK_ROWS`, `INSERT`, `UPDATE`, `DELETE`)

2. **`PushDownRecursive` (`src/optimizer/predicate_pushdown.cpp`, 997L -> dispatch + 6 static helpers)**:
   - `PushDownThroughFilter`
   - `PushDownThroughProjectionAndSubquery`
   - `PushDownThroughJoin` (covers `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` + `DEPENDENT_JOIN`)
   - `PushDownThroughAggregateAndWindow` (`AGGREGATE`, `DISTINCT`, `WINDOW`, `PARTITIONED_TOP_N`)
   - `PushDownThroughSetOpAndCte` (`SET_OP`, `CTE_ANCHOR`, `RECURSIVE_UNION`)
   - `PushDownThroughLeafAndPassthrough` (`SORT`, `LIMIT`, `LOCK_ROWS`, `GET`, DML)

3. **`PushDependentJoin` (`src/optimizer/subquery_decorrelate.cpp`, 834L -> dispatch + 6 static helpers)**:
   - `PushDepJoinThroughLeaf` (`GET`, `VALUES`, `CTE_SCAN`, `TABLE_FUNC_SCAN`)
   - `PushDepJoinThroughFilterAndProjection` (`FILTER`, `PROJECTION`, `SUBQUERY`)
   - `PushDepJoinThroughJoin` (`JOIN`, `DEPENDENT_JOIN`)
   - `PushDepJoinThroughAggregateAndDistinct` (`AGGREGATE`, `DISTINCT`)
   - `PushDepJoinThroughWindowAndLimit` (`WINDOW`, `SORT`, `LIMIT`)
   - `PushDepJoinThroughSetOp` (`SET_OP`)

4. **`PruneSubtree` (`src/optimizer/column_pruning.cpp`, 791L -> dispatch + 5 static helpers)**:
   - `PruneLeafNode` (`GET`, `VALUES`, `CTE_SCAN`, `WORK_TABLE_SCAN`, `TABLE_FUNC_SCAN`)
   - `PruneFilterProjectionSubquery` (`FILTER`, `PROJECTION`, `SUBQUERY`)
   - `PruneJoinNode` (`JOIN`, `DEPENDENT_JOIN`, `INDEX_NESTED_LOOP_JOIN`)
   - `PruneAggWindowOrder` (`AGGREGATE`, `DISTINCT`, `WINDOW`, `PARTITIONED_TOP_N`, `SORT`, `LIMIT`, `LOCK_ROWS`)
   - `PruneSetOpCteAndDml` (`SET_OP`, `CTE_ANCHOR`, `RECURSIVE_UNION`, `INSERT`, `UPDATE`, `DELETE`)

5. **`equivalence_class.cpp` 3-way dedup (~735L -> ~250L)**:
   - Collapse `SubtreeAlreadyHasExprConjunct` (`:390–633`), `SubtreeAlreadyGuaranteesColEqConst` (`:642–890`), and `SubtreeAlreadyGuaranteesColBound` (`:898–1142`) into one shared tree walker `SubtreeAlreadySatisfiesPredicate(const LogicalPlanNode* root, const LeafMatcher& matcher)` parameterized by a small predicate lambda!

---

### 4.6 Compile-Firewall & Optimizer Hygiene Rule `2x` (`scripts/check_layer_deps.py`)

Add **Rule `2x`** to `scripts/check_layer_deps.py`:
1. **Private header enforcement**: `optimizer/value_domain.hpp` and `optimizer/expr_properties.hpp` are strictly private to internal `src/optimizer/*` files (excluding `optimizer/optimizer.hpp`) and `tests/unit/*` — zero transitive includes from `optimizer/optimizer.hpp` or any non-`optimizer/` file under `src/`.
2. **Retired rewrite anti-patterns**: Zero non-comment references to `SignatureHasher`, `PlanRewriteSignature`, or `is_simple_oltp_plan` across `src/optimizer/`.
3. **Zero duplicated expression walkers**: Zero local C++ function definitions outside `src/optimizer/expr_properties.{hpp,cpp}` matching `\b(?:bool|void)\s+(?:ExprContainsSubquery|ExprContainsVolatile|ExprContainsVolatileScalar|ExprContainsVolatileOrSubquery|ExprContainsOuterColRef|HasVolatileScalarFunc|MayRaiseRuntimeErrorAllowingParam|CollectOrDisjunctViews)\s*\(` (comment-stripped; anchored to exact full-identifier definitions so specialized `ExprContainsVolatileRecursive` and legitimate call sites never false-positive).

---

## 5. Verification Plan

1. **New Unit Tests** (added to `tests/unit/optimizer_rewrites_test.cpp` and `tests/unit/optimizer_context_rewrite_loop_test.cpp`):
   - Direct unit tests for `ValueDomain` (`TightenLower`/`TightenUpper` strict vs inclusive ties, point-pinning, `AddEqual`/`AddNotEqual`/`IntersectInSet` contradictions, `ImpliesComparison`/`RefutesComparison`, `MergeFrom`, `FLOAT8 NaN` & `-0.0/+0.0`, 3VL `MarkKnownNull`/`MarkKnownNotNull`).
   - Direct unit tests for `ComputeExprProperties` (both `BoundExpr` and `PhysicalExpr`: `VOLATILE` vs `STABLE`/`IMMUTABLE`, `sf.func == nullptr`, `SUBQUERY`, `OUTER_COLUMN_REF`, `AGGREGATE`, `WINDOW`, `PARAM` with `allow_param=true/false`, `CollectOrDisjunctViews`).
   - Dirty-flag convergence tests verifying zero false-positive iterations (`rewrite_iterations == 1 && rewrite_converged` for no-op plans, `>= 2` for cascading outer-join/EC rewrites, `max_rewrite_iterations = 1` returning `!rewrite_converged`).
   - Pre-join-order `RewriteLargeInListsInPlan` test verifying: (a) indexed `id IN (1..100)` stays multi-range `IndexScan`, (b) oversized `id IN (1..1200)` and unindexed `u IN (1..100)` rewrite to `SEMI` join BEFORE `ReorderJoinsInPlan` so multi-table joins with a large `IN` filter optimize join order globally, and (c) `ORDER BY id LIMIT 10` preserves sort elimination.
   - Update `OltpFastPathTest.H6OptimizerOltpFastPathAndSafetyGuards` for `PlanFeatures` single-pass convergence.
2. **4 Sequential Final Verification Gates**:
   - **Gate 1**: `python3 scripts/check_layer_deps.py` (Rules `2a`–`2x` PASS, 0 SCCs).
   - **Gate 2**: `cmake --build --preset default -j8` (`0` warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - **Gate 3**: `cmake --build --preset asan-ubsan -j8` (`0` warnings) + `ctest --preset asan-ubsan -L "frontend_opt|engine_unit" --output-on-failure -j4` (0 ASan/UBSan errors, 0 leaks — specifically stressing `LogicalPropertyDeriver` `std::deque` + `unordered_dense` cache stability!).
   - **Gate 4**: `cmake --build --preset tsan -j8` (`0` warnings) + `ctest --preset tsan -L "frontend_opt|execution" --output-on-failure -j4` (0 data races).

---

## 6. Verification Summary

All 7 implementation tasks, adversarial whole-branch review fixes, and all 4 fresh sequential verification gates passed strictly after final code commit `1851dcb`:

- **Commits**:
  - `7e7d8b2`: Unified `ExprProperties` bitmask analysis (`expr_properties.{hpp,cpp}`), retiring ~20 duplicate walkers, 3 `CollectOrDisjunctViews` copies, and 3 `FlipComparisonOp` copies.
  - `413f49c`: Unified `ValueDomain` constant interval & contradiction solver (`value_domain.{hpp,cpp}`) across `equivalence_class.cpp`, `constraint_rewrites.cpp`, `selectivity_{scalar,extended}.cpp`, and `index_selection.cpp`.
  - `42533d3`: Threaded `bool* changed` across all 6 Stage 2 rewrite passes, deleted `SignatureHasher`/`PlanRewriteSignature` (~709L) and `is_simple_oltp_plan` (~181L), introduced zero-allocation `CollectPlanFeatures` + shared `RunStage2RewriteIteration`, reordered `RewriteLargeInListsInPlan` before `ReorderJoinsInPlan` with `CanIndexAbsorbInList` + safe-prefix flushing, and retired 2 dead `(CatalogView, ts)` overloads.
  - `53f431d`: Unified all `src/optimizer/` hash containers onto `ankerl::unordered_dense::map`/`set` (with `std::deque<LogicalProperties>` + `ankerl::unordered_dense::map<const LogicalPlanNode*, size_t>` pointer-stable cache in `LogicalPropertyDeriver`).
  - `5c1926c`: Decomposed the 4 >700L monoliths (`LogicalPropertyDeriver::ComputeNode`, `PushDownRecursive`, `PushDependentJoin`, `ColumnPruner::PruneSubtree`) into cohesive domain handlers and collapsed the 3-way `SubtreeAlready*` helpers in `equivalence_class.cpp` into one `SubtreeAlreadySatisfiesPredicate`.
  - `0006ad9`: Enforced private analysis headers, zero retired rewrite/walker definitions, and `ankerl::unordered_dense` uniformity in `scripts/check_layer_deps.py` Rule `2x`.
  - `7353748` / `1851dcb`: Adversarial review fixes (immutable safe-prefix `CollectSafeEqualityPrefixCols` for composite `IN` index absorption, non-pinned `[C, C]` vs `<> C` contradiction check in `ValueDomain::RefreshState`, `INNER` join `WHERE`/`ON` swap dirty-flag detection, single-pass `IsUnsafePushdownExpr`, canonical constant comparison without self-aliasing, regression unit tests, and sanitizer-aware timing headroom in `DphypParetoJoinOrderTest`).
- **Gate 1 (`check_layer_deps.py`)**: PASS — 173 headers, 200 TUs, Rules `2a`–`2x` all `[OK]`, `0` SCCs.
- **Gate 2 (`default` `-O2`)**: Build `0` warnings; `ctest -LE e2e -j4` **900/900 PASS** (100%); `ctest -L e2e` **1/1 `e2e_pytest` (100/100) PASS**.
- **Gate 3 (`asan-ubsan`)**: Build `0` warnings; `ctest -L "frontend_opt|engine_unit" -j4` **261/261 PASS** (0 ASan/UBSan errors, 0 leaks).
- **Gate 4 (`tsan`)**: Build `0` warnings; `ctest -L "frontend_opt|execution" -j4` **145/145 PASS** (0 data races).
