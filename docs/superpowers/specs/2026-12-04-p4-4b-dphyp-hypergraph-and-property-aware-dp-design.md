# Phase 4.4b Design Specification: DPhyp Hypergraph Join Reordering & Property-Aware Pareto DP

**Status**: Hardened (Passed Independent `pro` Builder Check — All 7 Must-Fix & 6 Nice-to-Have Incorporated)
**Date**: 2026-12-04
**Roadmap Reference**: [Optimizer v2 Roadmap — Phase 4.4b (Bottleneck B2-b)](2026-12-03-optimizer-v2-roadmap-and-refactoring.md)
**Depends On**: Phase 4.1a (`OptimizerContext`), Phase 4.1b (`LogicalProperties`), Phase 4.3a (`ExtendedStats`), Phase 4.3b (`CostModel`), Phase 4.4a (`PhysicalOptimizer`)

---

## 1. Problem Statement & Objectives

RockSQL's current join-ordering pass (`src/optimizer/join_order.cpp`) has four structural limitations (Roadmap Bottleneck **B2-b**):

1. **Hard Join-Type Barriers**: `CollectInnerJoinRegion` stops at every `LEFT`, `RIGHT`, `FULL`, `SEMI`, and `ANTI` join. Valid reorderings such as `(A LEFT JOIN B) INNER JOIN C -> (A INNER JOIN C) LEFT JOIN B` or `(A INNER JOIN B) SEMI JOIN C -> (A SEMI JOIN C) INNER JOIN B` can never be explored.
2. **Exponential $O(3^n)$ Subset DP Capped at `n <= 8`**: Dense bitmask iteration `for (sub = ...)` scales poorly beyond 8 relations and drops to a simple greedy loop for `n > 8`, leaving 9–20 table star/chain/snowflake queries suboptimal.
3. **Single Unordered Plan per Subset**: Each subset stores only one plan, discarding **Interesting Orders** (e.g., PK/`IndexScan` order enabling zero-sort `MergeJoin`, order-preserving `INLJ`, or zero-sort downstream `ORDER BY` / `StreamAgg` / `SortedDistinct` / `Window`).
4. **Blind Post-Facto Runtime Filter & Access-Path Costing**: `ReorderJoinsInPlan` runs before leaf index awareness and ignores expected **Runtime Filter** probe-side scan pruning benefit when scoring join orders and Build/Probe orientations.

### Goals
- Introduce a standalone **Join Hypergraph & Conflict-Rule Engine** (`src/optimizer/join_hypergraph.{hpp,cpp}`) implementing Moerkotte–Neumann **CD-C Conflict Rules** (2013) across `INNER`, `CROSS`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, and `ANTI` joins with 100% SQL 3VL multiset and error-preservation soundness.
- Upgrade `src/optimizer/join_order.cpp` from $O(3^n)$ `n <= 8` subset DP to true **DPhyp** (`EmitCsg` / `EmitCsgCmp` over `uint64_t` bitsets), scaling exact DP to **15–20 tables** on sparse graphs under a deterministic `max_dphyp_csg_cmp_pairs` budget, with graceful **GOO + Linearized DP ($O(n^3)$)** fallback for dense or large (`n > 20`) graphs.
- Maintain a compact **`(subset, interesting_order)` Pareto frontier** inside DP (supporting multi-column composite interesting orders), competing Base Access Paths (`SeqScan`, selective `IndexScan`, ordered `IndexScan`) and join algorithms (`HashJoin` with `TraceProbeColumnToScan`-aligned Runtime Filter pruning benefit, `MergeJoin`, `INLJ`, and `NestedLoopJoin`).
- Preserve RockSQL's clean, acyclic `LogicalPlan -> PhysicalOptimizer -> PhysicalPlan` architecture with full Stage 3 (`ReorderJoinsInPlan` -> `SelectIndexesInPlan` -> `PhysicalOptimizer`) alignment, zero new external dependencies, and zero compiler warnings under `-Wall -Wextra -Wpedantic`.

---

## 2. Architecture & Component Design

### 2.1 Shared Expression Safety Helper (`src/optimizer/optimizer_internal.hpp`)
- Export `bool ExprHasVolatileOrSubquery(const BoundExpr* expr) noexcept;` in `optimizer_detail` (replacing the file-local duplicate in `physical_optimizer.cpp`) alongside existing `MayRaiseRuntimeError(const BoundExpr*)` so `join_hypergraph.cpp`, `join_order.cpp`, `index_selection.cpp`, and `physical_optimizer.cpp` share a single authoritative safety check.

---

### 2.2 Join Hypergraph & Moerkotte–Neumann CD-C Conflict Rules (`src/optimizer/join_hypergraph.{hpp,cpp}`)

#### Supported Region, `n > 64` Splitting & Safe Barriers
- A `JoinHypergraph` collects a maximal contiguous tree of `LogicalJoin` nodes with `join_type ∈ {INNER, CROSS, LEFT, RIGHT, FULL, SEMI, ANTI}`:
  - **`RIGHT JOIN` Normalization with Lossless Reconstruction**: During hypergraph extraction, `LogicalJoin(RIGHT, cond, L, R)` is normalized internally to `LEFT` with `(left = R, right = L)` and tagged `HyperEdge::originally_right_join = true`. Upon plan reconstruction, a `LEFT` hyperedge with `originally_right_join == true` is emitted back as `LogicalJoin(RIGHT, cond, right_node, left_node)` — giving DPhyp full symmetric `LEFT`/`RIGHT` reorderability while keeping all existing `RIGHT JOIN` plan shapes (`MergeJoin [RIGHT]`, `INLJ outer_first=false`, `HashJoin build_first=false`) 100% compatible.
  - **Hard Optimization Barriers** (recursively optimized independently as opaque hypergraph leaves, refreshing `schema` and `bindings` on `MARK`/`SINGLE`/`DEPENDENT_JOIN`): `MARK`, `SINGLE`, `DEPENDENT_JOIN`, `INDEX_NESTED_LOOP_JOIN`, `PROJECTION`, `AGGREGATE`, `WINDOW`, `SORT`, `LIMIT`, `DISTINCT`, `UNION`, `SET_OP`, `RECURSIVE_UNION`, `CTE_ANCHOR`, `SUBQUERY`, `LOCK_ROWS`.
  - **`LogicalFilter` inside a join region**: A `LogicalFilter` sitting directly over a leaf (`LogicalGet` / `LogicalIndexScan`) stays attached to that leaf (exposing pushed-down single-table predicates for index access-path estimation). Any `LogicalFilter` sitting *between* two joins in the region acts as an opaque barrier.
  - **`n > 64` Recursive Region Splitting**: `using NodeSet = uint64_t;` supports up to `kMaxBitsetNodes = 64` leaves. Before extracting a join tree, count its contiguous region leaves; whenever total leaves `> 64`, recurse into whichever child(ren) exceed the budget and optimize them independently into opaque leaves so **every** `JoinHypergraph` strictly satisfies `1 <= n <= 64`. All bitmask formulas strictly avoid `1ULL << 64` UB (e.g., `B_i = (~NodeSet{0}) >> (63 - i)`, `FullMask(n) = (n == 64) ? ~NodeSet{0} : ((NodeSet{1} << n) - 1)`).

#### Hyperedge & Conflict Rule Representation
Each original binary join operator `o` in the region becomes one `HyperEdge`:
- `JoinType join_type` (`INNER`, `CROSS`, `LEFT`, `FULL`, `SEMI`, `ANTI`)
- `bool originally_right_join = false`
- `std::vector<std::unique_ptr<BoundExpr>> predicates` (flattened AND conjuncts of `o.condition`; see `InnerEcInfo` rules below)
- `NodeSet left_subtree` ($T(e_1)$), `NodeSet right_subtree` ($T(e_2)$)
- `NodeSet ses` (Syntactic Eligibility Set computed over **all** conjuncts of `o.condition` **before** any EC partitioning)
- `NodeSet tes` (Total Eligibility Set)
- `NodeSet left_endpoint` ($u \subseteq T(e_1)$), `NodeSet right_endpoint` ($v \subseteq T(e_2)$) — always non-empty, disjoint subsets
- `std::vector<ConflictRule> conflict_rules` (`struct ConflictRule { NodeSet from; NodeSet to; };` meaning: whenever `((S1 | S2) & from) != 0`, `to` must be a subset of `(S1 | S2)`)
- `bool is_degenerate`: true iff `predicates` is empty OR `(ses & left_subtree) == 0` OR `(ses & right_subtree) == 0`
- `bool has_unsafe_expr`: true iff any conjunct in `o.condition` satisfies `ExprHasVolatileOrSubquery` or `MayRaiseRuntimeError`
- `int inner_ec_group_id = -1`: assigned **strictly** to pure, conflict-free `INNER` edges (`join_type == INNER`, `!is_degenerate`, `!has_unsafe_expr`, `conflict_rules.empty()`, and zero non-inner descendant operators below `o`). Only edges sharing the same valid `inner_ec_group_id` contribute same-type direct column equalities to a scoped `InnerEcInfo` clique! This guarantees transitive EC edges (`a.k = c.k`) work seamlessly inside pure `INNER` sub-regions while **never** bypassing `has_unsafe_expr` or outer/semi/anti conflict rules.

#### Exact Moerkotte–Neumann CD-C Conflict Detection Algorithm
During bottom-up construction of `BuildJoinHypergraph` for operator $o_b = (e_1 \circ_b e_2)$:

1. **Initial `ses`, `tes`, Degenerate & Unsafe Guards**:
   - Compute `ses`, `is_degenerate`, `has_unsafe_expr`, and null-rejection flags over **all** conjuncts of `o_b.condition` first.
   - Start with `tes = ses`.
   - If `o_b.is_degenerate`:
     - **Never** drop constant predicates (e.g. `ON 1 = 2`) and **never** attach single-side predicates onto leaves across non-inner descendants! Keep all `o_b.predicates` intact on `o_b`.
     - If `o_b` is non-inner (`LEFT`, `FULL`, `SEMI`, `ANTI`) OR `o_b` has any non-inner descendant OR `o_b` has a constant/single-side predicate: conservatively set `tes = left_subtree | right_subtree` (pinning degenerate outer/semi/anti/constant-false joins in place).
     - For a pure empty-predicate `CROSS` join with only `INNER`/`CROSS` descendants: `tes = 0` (`left_endpoint = left_subtree`, `right_endpoint = right_subtree`), keeping the cross edge in the adjacency graph so `(A CROSS C) FULL B` stays one connected component!
   - If `o_b.has_unsafe_expr`: set `tes = left_subtree | right_subtree` and emit blocking conflict rules `ConflictRule{T(o_a), T(o_a)}` against every descendant `o_a`.

2. **Pairwise CD-C Conflict Checking** (for every descendant operator $o_a = (e_{a1} \circ_a e_{a2})$):
   - Let `Rej(op, S)` be `AnyConjunctRejectsNulls(op.all_conjuncts, bindings_of(S))` using `RejectsNulls` (`src/optimizer/outer_join_simplify.cpp:484`, verified purely syntactic — does not assume catalog `NOT NULL` behind outer joins).
   - If `o_a.has_unsafe_expr || o_b.has_unsafe_expr`: emit `ConflictRule{T(o_a), T(o_a)}`.
   - **Case 1: $o_a$ is in `left_subtree(o_b)`** (tree shape `(e_{a1} op_a e_{a2}) op_b e_3`):
     - Check `IsAssociative(o_a, o_b, /*middle=*/T(e_{a2}))`: if `false`, emit `ConflictRule{T(e_{a2}), T(e_{a1})}`.
     - Check `IsLeftAsscom(o_a, o_b, /*shared_left=*/T(e_{a1}))`: if `false`, emit `ConflictRule{T(e_{a1}), T(e_{a2})}`.
   - **Case 2: $o_a$ is in `right_subtree(o_b)`** (tree shape `e_1 op_b (e_{a1} op_a e_{a2})`):
     - Check `IsAssociative(/*first=*/o_b, /*second=*/o_a, /*middle=*/T(e_{a1}))`: if `false`, emit `ConflictRule{T(e_{a1}), T(e_{a2})}`.
     - Check `IsRightAsscom(/*upper=*/o_b, /*lower=*/o_a, /*shared_right=*/T(e_{a2}))`: if `false`, emit `ConflictRule{T(e_{a2}), T(e_{a1})}`.

   - **Verified Exact Algebraic Truth Tables** (Moerkotte & Neumann 2013, Tables 2–4, SQL multiset semantics; verified by Builder Check):
     - **`IsAssociative(op_1, op_2, middle)`** — `(e1 op_1 e2) op_2 e3 == e1 op_1 (e2 op_2 e3)` (`middle = T(e2)`):
       | `op_1` \ `op_2` | `INNER`/`CROSS` | `LEFT` | `FULL` | `SEMI` | `ANTI` |
       | :--- | :---: | :---: | :---: | :---: | :---: |
       | **`INNER`/`CROSS`** | `true` | `true` | `false` | `true` | `true` |
       | **`LEFT`** | `false` | `Rej(op_2, middle)` | **`false`** | `false` | `false` |
       | **`FULL`** | `false` | `Rej(op_2, middle)` | `Rej(op_1, middle) && Rej(op_2, middle)` | `false` | `false` |
       | **`SEMI`/`ANTI`** | `false` | `false` | `false` | `false` | `false` |
     - **`IsLeftAsscom(op_1, op_2, shared_left)`** — `(e1 op_1 e2) op_2 e3 == (e1 op_2 e3) op_1 e2` (`shared_left = T(e1)`):
       | `op_1` \ `op_2` | `INNER`/`CROSS` | `LEFT` | `FULL` | `SEMI` | `ANTI` |
       | :--- | :---: | :---: | :---: | :---: | :---: |
       | **`INNER`/`CROSS`** | `true` | `true` | `false` | `true` | `true` |
       | **`LEFT`** | `true` | `true` | **`Rej(op_1, shared_left)`** | `true` | `true` |
       | **`FULL`** | `false` | **`Rej(op_2, shared_left)`** | `Rej(op_1, shared_left) && Rej(op_2, shared_left)` | `false` | `false` |
       | **`SEMI`/`ANTI`** | `true` | `true` | `false` | `true` | `true` |
     - **`IsRightAsscom(op_upper, op_lower, shared_right)`** — `e1 op_upper (e2 op_lower e3) == e2 op_lower (e1 op_upper e3)` (`shared_right = T(e3)`):
       - `(INNER/CROSS, INNER/CROSS)` -> `true`
       - `(FULL, FULL)` -> `Rej(op_upper, shared_right) && Rej(op_lower, shared_right)`
       - All other pairs -> `false` (under `RIGHT -> LEFT` normalization).

3. **Fixed-Point Rule Absorption into `tes` & Endpoints**:
   - Iterate to fixed point: for every rule `(from -> to)` on `o_b`, if `(from & tes) != 0`, absorb `tes |= to` and erase the rule.
   - `left_endpoint = (tes & left_subtree) ? (tes & left_subtree) : left_subtree;`
   - `right_endpoint = (tes & right_subtree) ? (tes & right_subtree) : right_subtree;`

4. **Split Validation (`FindApplicableHyperedges(S1, S2)`)**:
   - Let `U = S1 | S2`.
   - Edge `e` is spanned by `(S1, S2)` iff:
     - Symmetric (`INNER`, `CROSS`, `FULL`): `(e.left_endpoint ⊆ S1 && e.right_endpoint ⊆ S2)` OR `(e.left_endpoint ⊆ S2 && e.right_endpoint ⊆ S1)`
     - Directed (`LEFT`, `SEMI`, `ANTI`): `e.left_endpoint ⊆ S1 && e.right_endpoint ⊆ S2` (so `S1` is always preserved/outer and `S2` is always nullable/filter).
   - Edge `e` is **conflict-legal** iff `e.tes ⊆ U` AND every conflict rule `(from -> to)` of `e` satisfies `((U & from) == 0 || (to & U) == to)`.
   - **Strict Non-Inner Isolation**: If `(S1, S2)` spans a non-inner edge (`LEFT`, `FULL`, `SEMI`, `ANTI`), it MUST be the **only** spanned edge (zero other non-inner edges, zero inner edges, zero spanning EC edges); otherwise reject `(S1, S2)`! Multiple pure `INNER`/`CROSS` edges (plus spanning `InnerEcInfo` edges in the same `inner_ec_group_id`) combine into a single `INNER` join.
   - **SEMI / ANTI Visibility**: Applying `SEMI` or `ANTI` sets `visible_leaves = S1.visible_leaves` (dropping `S2`'s leaves so downstream cardinality, width, and `LogicalColumnStatMap` never see discarded RHS columns).

---

### 2.3 DPhyp Enumeration & GOO + Linearized DP Fallback (`src/optimizer/join_order.cpp`)

#### Sparse DP Table & Connected Components
- Store DP entries in a **sparse hash map** `std::unordered_map<NodeSet, std::vector<DpPlanEntry>> dp;` (never a `1ULL << n` flat vector, so `n` up to 64 uses memory proportional only to visited subsets).
- Partition leaves into connected components using **all** hyperedges (`left_endpoint <-> right_endpoint`, including `CROSS` and degenerate edges so `(A CROSS C) FULL B` stays in one component!). Solve each component independently; combine truly disconnected components via smallest-first `CROSS JOIN`.

#### Exact DPhyp (`SolveComponentDphyp`)
- Standard Moerkotte–Neumann (2008) DPhyp over `NodeSet = uint64_t`:
  - `Solve()`: for `i = n - 1` down to `0`, let `B_i = (~NodeSet{0}) >> (63 - i)`, call `EmitCsg(1ULL << i)` and `EnumerateCsgRec(1ULL << i, B_i)`.
  - `Neighborhood(S, X)`: scans all hyperedges `e` in **both** directions (`e.left_endpoint ⊆ S && (e.right_endpoint & (S | X)) == 0`, and vice versa) plus `InnerEcInfo` cliques within pure inner components, collecting `min_bit(other_endpoint)`.
  - **CRITICAL Conflict-Rule Invariant**: `EnumerateCsgRec(S1, X)` and `EnumerateCmpRec(S1, S2, X)` MUST recurse on `S ∪ D` **regardless of whether `dp` contains `S ∪ D`** (since conflict rules can block an intermediate subset while its superset is valid!), gating ONLY `EmitCsg` and `EmitCsgCmp` on non-empty `dp[S1]` / `dp[S2]`!
  - Inside `EmitCsgCmp(S1, S2)`, test BOTH `(S1, S2)` and `(S2, S1)` to handle directed `LEFT`/`SEMI`/`ANTI` hyperedges cleanly.
  - **Deterministic Budget Guard**: Increment `csg_cmp_count` per `EmitCsgCmp`. If `n > kMaxDphypNodes (20)` OR `csg_cmp_count > ctx.config.max_dphyp_csg_cmp_pairs (10000)`, abort DPhyp cleanly, clear non-leaf entries in `dp`, set `ctx.stats->join_dp_used_fallback = true`, and invoke **GOO + Linearized DP**.

#### Graceful Fallback: GOO + Linearized DP ($O(n^3)$)
1. **GOO (Greedy Operator Ordering)**:
   - Maintain active subtrees `A = { {0}, ..., {n-1} }`. Iteratively pick the lowest-cost conflict-legal merge `(A[i], A[j])` (testing both orientations for directed edges) and flatten the resulting binary GOO tree in-order into leaf sequence `L[0 .. n - 1]`.
   - **Degenerate Safety Guard**: If GOO ever fails to find a legal pair before reducing to 1 tree, fall back to the original AST in-order leaf sequence `L_ast[0 .. n - 1]` (which is mathematically guaranteed to admit at least one valid contiguous interval parenthesization matching the original query AST!).
2. **Linearized DP ($O(n^3)$)**:
   - Over contiguous intervals `[lo .. hi]` (`len = 2 .. n`) of `L`, evaluate `EmitCsgCmp(mask(lo, mid), mask(mid + 1, hi))` (and flipped orientation for directed edges!), reusing the exact same `(subset, interesting_order)` Pareto frontier and CD-C conflict validator!

---

### 2.4 Property-Aware `(subset, interesting_order)` Pareto Frontier & Costing

#### Multi-Column Interesting Orders & Correct Pareto Pruning
- Represent each interesting order as a full multi-column prefix `struct InterestingOrder { std::vector<std::pair<ColumnBinding, bool>> keys; };` (canonicalizing bindings to a surviving `visible_leaves` representative inside pure `InnerEcInfo` cliques so `a.k` and `b.k` under `a.k = b.k` share one canonical slot, and supporting composite `ORDER BY a, b` / multi-key `MergeJoin` without a 1-column plan pruning a 2-column plan!).
- Collect up to `kMaxInterestingOrders = 16` interesting orders from:
  1. Top-down parent `required_order` (from enclosing `LogicalSort`, `LogicalAggregate` `group_by`, `LogicalDistinct`, `LogicalWindow`, mapped through `LogicalProjection` / `LogicalSubquery`).
  2. Equi-join key prefixes of hyperedges in the region.
- **Exact Cross-Order Pruning**:
  - Within identical `order_id`, keep strictly cheaper `cand.est.cost`.
  - An ordered plan `P_ord` (`order_id >= 0`) is dominated and pruned iff `P_ord.est.cost >= CostModel::EstimateSortCost(unordered_best.est, cost_params, unordered_best.row_width_bytes, work_mem_bytes, max_parallel_workers, unordered_best.parallel_eligible).cost` (note: `EstimateSortCost` ALREADY includes `unordered_best.est.cost`!).
  - Cap `kMaxParetoPlansPerSubset = 6` (1 unordered best + up to 5 cheapest distinct ordered entries).

#### Base Leaf Access-Path Seeding & Stage 3 Pipeline Alignment
- For each leaf `i` (`1ULL << i`), evaluate:
  1. Baseline `SeqScan` (plus PK `ASC` `PhysicalProperties` when `!has_hidden_rowid`),
  2. Best selective `IndexScan` via `BuildIndexCandidateForOrder`,
  3. Order-providing `IndexScan`s (`FORWARD` / `BACKWARD`) matching any interesting order referencing leaf `i`.
- **Stage 3 Alignment (Preventing `SelectIndexesInPlan` Disagreement)**:
  - Add a lightweight optional hint enum on `LogicalJoin` (`enum class JoinOrderHint : uint8_t { NONE, PREFER_HASH_WITH_RF, PREFER_MERGE, PREFER_INLJ };`) and optional `bool preserve_order_over_filter_index = false;` on `LogicalGet` (or materialize the winning ordered `LogicalIndexScan` directly when DPhyp chose an ordered `IndexScan`!):
    - When DPhyp selects a `LEAF_INDEX` ordered scan for a leaf, materialize that `LogicalIndexScan` (or leave `LogicalGet` when `LEAF_SEQ` PK-order was selected and set `prefer_pk_order` so `SelectIndexesInPlan` does not replace a PK-ordered `SeqScan` with an unaligned filter `IndexScan`!).
    - When DPhyp selects `HASH_JOIN` with Runtime Filter benefit over `INLJ` (`hint == PREFER_HASH_WITH_RF`), `SelectIndexesInPlan` respects the RF-adjusted baseline cost so it never overrides DPhyp's RF-aware `HashJoin` choice with `INLJ`!

#### Unified Join Algorithm Competition & `TraceProbeColumnToScan`-Aligned RF Costing
At every valid `(S1, S2)` split:
1. **`HashJoin` (+ Expected Runtime Filter Benefit)**:
   - Compute `CostModel::EstimateHashJoinStepCost(jt, left.est, right.est, out_rows, cost_params, &join_ctx, forced_build, &left_is_build, &spilled)`.
   - **Runtime Filter Benefit** (`EstimateRuntimeFilterBenefit`):
     - Active iff `ctx.config.toggles.enable_runtime_filter` AND:
       - `jt == JoinType::INNER`, OR
       - `jt == JoinType::SEMI` (where right is Build, left is Probe: `!left_is_build`), OR
       - `jt == JoinType::LEFT && left_is_build` (Build-outer `LEFT`: filtering Probe-side right rows is sound; filtering left rows is NOT).
     - Require non-null-safe equi-join key `(build_col = probe_col)` (`BinaryOp::EQ`), Bloom non-saturation check matching `src/execution/runtime_filter.cpp:428-436` (`max_bloom_bits = min(2 MiB, max(64 KiB, work_mem_bytes / 4)) * 8`, `build_rows <= max_bloom_bits / 2`), AND `probe_col` traces to an RF-eligible base scan leaf `L_p` recorded in `probe_entry.rf_traceable_leaves`!
     - **`rf_traceable_leaves` Propagation (Matching `AttachRuntimeFiltersRec` / `TraceProbeColumnToScan` in `physical_optimizer.cpp:3933-4004`)**:
       - Seeded at base leaves (`LogicalGet` / `LogicalIndexScan` with optional non-volatile `LogicalFilter`) with `leaf_scan_cost`.
       - Propagated **ONLY** through `HASH_JOIN`: from `build` child for `{INNER, LEFT}` and from `probe` child for `{INNER, RIGHT, SEMI, ANTI}`.
       - Cleared to empty on `MERGE_JOIN`, `INLJ`, `NLJ`, and `HASH_JOIN [FULL]`.
     - Expected savings: `rf_sel = clamp(build_ndv / max(1.0, probe_ndv), 0.05, 1.0)`; when `rf_sel < 0.85`, `savings = target_leaf_reducible_cost * (1.0 - rf_sel) * kRfSavingsWeight (0.5)` (scoped strictly to the target leaf's scan + probe CPU cost, never discounting unrelated sibling build subtrees!).
   - Output `order_id = -1`.

2. **`MergeJoin`** (`enable_mergejoin`, `has_equi && !has_null_safe_equi && !unsafe_cond`):
   - Zero-sort when `p1` and `p2` satisfy matching join-key orders (`CostModel::EstimateMergeJoinCost`); or sort-assisted when delivering a downstream interesting order (or when `HashJoin` spills / is disabled).
   - Output order propagation matches `PropagateMergeJoinProperties` verbatim (`INNER` exposes both sides' join keys; `LEFT`/`SEMI`/`ANTI` expose ONLY left side; `FULL` exposes neither).

3. **`INLJ`** (`enable_inlj && enable_nestloop && enable_indexscan`, `jt ∈ {INNER, LEFT, SEMI, ANTI}`):
   - Single-leaf inner side evaluated via `optimizer_detail::EstimateBestInljJoinCost(...)`, preserving outer `PhysicalProperties` / `order_id` (`PropagateInljProperties`).

4. **`NestedLoopJoin`**:
   - Priced explicitly via `CostModel::EstimateLogicalJoinStep(..., /*is_hash_join=*/false, ...)` plus `(ctx.config.toggles.enable_nestloop ? 0.0 : cost_params.disable_cost)`.

---

### 2.5 Telemetry & Configuration (`src/optimizer/optimizer_context.hpp`)
- Add `uint32_t max_dphyp_csg_cmp_pairs = 10000;` to `OptimizerConfig`.
- Add `uint32_t join_dp_csg_cmp_pairs = 0;` and `bool join_dp_used_fallback = false;` to `OptimizerStats`.

---

## 3. Verification Plan

1. **Unit Suite (`tests/unit/phase4_4b_dphyp_and_pareto_test.cpp`)**:
   - **CD-C Conflict Rules & Truth Tables**:
     - `(A LEFT B) INNER C -> (A INNER C) LEFT B` selective-anchor reordering with NULL-padded row equivalence.
     - `(A INNER B) SEMI C`, `(A LEFT B) ANTI C`, `(A LEFT B) LEFT C` (star l-asscom & null-rejecting associativity vs blocked `IS NOT DISTINCT FROM` / `COALESCE`).
     - `FULL OUTER JOIN` counterexample guards (`ass(LEFT, FULL) == false`, `l-asscom(FULL, LEFT) == Rej(p_b, e1)`, `l-asscom(LEFT, FULL) == Rej(p_a, e1)`), degenerate `ON TRUE`/`ON FALSE`/`ON 1 = 2`, and `1/0` / `VOLATILE` conflict blocking.
     - Scoped `InnerEcInfo` transitive edges inside pure `INNER` sub-regions while never bypassing `has_unsafe_expr` or outer/semi/anti rules.
     - Lossless `RIGHT JOIN` reconstruction preserving existing `MergeJoin [RIGHT]` / `INLJ` / `HashJoin` shapes.
   - **DPhyp Scalability & GOO + Linearized DP Fallback**:
     - 12-table & 16-table sparse star/chain joins (`join_dp_used_fallback == false`, `< 50 ms`).
     - 22-table join & tight `max_dphyp_csg_cmp_pairs = 50` triggering GOO + Linearized DP (`join_dp_used_fallback == true`, conflict-valid bushy plan, exact SQL results).
   - **Property-Aware Pareto Frontier & RF-Aware Costing**:
     - Multi-column composite `ORDER BY` / zero-sort `MergeJoin` + `StreamAgg` synergy (verifying Stage 3 `SelectIndexesInPlan` preserves DPhyp's chosen ordered scan!).
     - `INLJ` chain ordering preserving outer order.
     - Expected Runtime Filter benefit reordering star join (`Build = selective dim`, `Probe = large fact`) and surviving `SelectIndexesInPlan` into `PhysicalOptimizer::AttachRuntimeFilters`!
2. **Integration Suite (`tests/integration/phase4_4b_integration_test.cpp`)**:
   - Multi-way mixed `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` SQL equivalence gauntlet with NULLs, duplicates, `IS NOT DISTINCT FROM`, `COALESCE`, `1/0` short-circuit filters, `EXPLAIN ANALYZE` Runtime Filter & zero-sort `MergeJoin` telemetry, and Prepared Generic Plan Cache.
3. **Live Wire E2E (`tests/e2e/test_dphyp_hypergraph.py`)**:
   - Live `psycopg` verification of cross-outer-join reordering, 12-table star/chain join execution, zero-sort `MergeJoin`/`StreamAgg`, and Runtime Filter star-join ordering.
4. **Final Verification Gate**:
   - Independent `pro` whole-branch code review + single TDD hardening pass.
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`).
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**).
   - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**).
