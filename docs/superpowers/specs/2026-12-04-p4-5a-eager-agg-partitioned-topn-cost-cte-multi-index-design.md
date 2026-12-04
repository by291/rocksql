# Phase 4.5a Design: Eager Aggregation, Partitioned Top-N, Cost-Based CTE & Multi-Index Paths

**Date**: 2026-12-04
**Status**: Hardened by Independent `pro` Builder Check (Ready for User Approval)
**Parent Roadmap**: [Optimizer v2 Roadmap & Refactoring](2026-12-03-optimizer-v2-roadmap-and-refactoring.md) (Phase 4.5a)
**Depends On**: Phase 4.1a–4.4b (All Complete)

---

## 1. Goals & Scope

Phase 4.5a delivers four high-impact OLAP/OLTP optimizer & execution upgrades on top of RockSQL's 4-stage logical optimizer, DPhyp hypergraph join reorderer, and dedicated `PhysicalOptimizer`:

1. **Eager Aggregation (Cost-Based Partial Aggregation Pushdown Below Joins)**:
   Push algebraic partial aggregation (`SUM`, `COUNT`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`, `AVG` on `INT4`/`INT8`/`FLOAT8`, and pure `GROUP BY` deduplication) below `INNER` and `LEFT` joins onto a high-fan-in child relation (`|F| >> NDV(partial_group_keys)`), shrinking join inputs prior to Stage 3 DPhyp join ordering.
2. **Partitioned Top-N (`ROW_NUMBER` / `RANK` / `DENSE_RANK` `<= K` Pushdown)**:
   Detect top-K ranking filters (`<= K`, `< K`, `= K`) above `LogicalWindow` (across intervening `LogicalSubquery` and volatile-free pass-through `LogicalProjection`) and replace full `PhysicalSort + PhysicalWindow + Filter` ($O(N \log N)$) with a dedicated **`PhysicalPartitionedTopNNode`** executing in $O(N \log K)$ via `MemoryTracker`-governed per-partition bounded Top-K structures with tie-exact `RANK`/`DENSE_RANK` handling, empty `ORDER BY` handling, and `SortRun 0` `work_mem` spill fallback.
3. **Cost-Based CTE Materialization vs Inlining**:
   Upgrade RockSQL's rule-based multi-ref CTE policy (`ref_count >= 2 => always materialize`) with a CBO pass (`OptimizeCteDecisionsInPlan`) comparing materialized vs deep-cloned consumer-inlined plans **symmetrically post-`SelectIndexesInPlan` preview**, honoring explicit `AS MATERIALIZED`, `AS NOT MATERIALIZED`, recursive CTEs, and `VOLATILE` safety.
4. **Multi-Index Access Paths (`BitmapOr` & `BitmapAnd` PK-RID Merge)**:
   Introduce `LogicalMultiIndexScan` / `PhysicalMultiIndexScanNode` combining `2..8` MVCC-visible index scans (`PK` or secondary/unique) by collecting encoded Primary Key byte keys without premature base-table `Get()` calls, combining them via sorted deduplicated union (`BITMAP_OR`, e.g., `a = 1 OR b = 2`) or intersection (`BITMAP_AND`, e.g., `a = 1 AND b = 2`), and performing clustered ascending PK base-table fetches with `MemoryTracker` `work_mem` fallback to full-width-filtered `SeqScan` and `PlanCache` MVCC snapshot gating.

**Guardrails**:
- Zero new external dependencies (`vcpkg.json` untouched).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Strict MVCC (`created_commit_ts <= snapshot_read_ts`), RYOW, SSI, `work_mem` spill cleanup, and `ColumnBinding` stability invariants across every new logical/physical node.

---

## 2. Architecture & Component Designs

### 2.1 Configuration, GUCs & Pipeline Placement

- **`OptimizerToggles` (`src/optimizer/optimizer_context.hpp`)** — four booleans defaulting to `true` (automatically covered by defaulted `operator==` for `PlanCache` invalidation; wired into `SET`, `RESET`, and `SHOW` in `src/server/session_guc.cpp`):
  - `bool enable_eager_aggregation = true;`
  - `bool enable_partitioned_topn = true;`
  - `bool enable_cost_based_cte = true;`
  - `bool enable_multi_index_scan = true;`
- **`OptimizerStats` (`src/optimizer/optimizer_context.hpp`)**:
  - `uint32_t eager_agg_rewrites = 0;`
  - `uint32_t partitioned_topn_rewrites = 0;`
  - `uint32_t cte_inlined_count = 0;`
  - `uint32_t multi_index_scans_selected = 0;`
- **Pipeline Placement (`src/optimizer/optimizer.cpp`)**:
  - **Stage 2 (Fixed-Point Rewrite Loop)**: `SimplifyOuterJoins -> PushDownPredicates -> ApplyEquivalenceClasses -> ApplyConstraintRewrites -> RewritePartitionedTopN -> FoldConstantsAndSimplify`.
  - **Stage 2.5 (Post-Rewrite CBO Structural Rewrites)**:
    1. `OptimizeCteDecisionsInPlan` (when any CTE is inlined, runs one bounded follow-up Stage 2 pass so consumer-specific predicates push into cloned base scans before Stage 3).
    2. `ApplyEagerAggregationInPlan` (runs right before Stage 3 so `DPhyp` sees shrunk `PartialAgg(F)` cardinalities).
  - **Stage 3**: `ReorderJoinsInPlan` -> `SelectIndexesInPlan` (competes single-index, `INLJ`, and `LogicalMultiIndexScan`) -> `RewriteLargeInListsInPlan`.
  - **Stage 4**: `PruneColumnsInPlan` -> `FinalizeCoveringFlags`.

---

### 2.2 Pillar 1: Eager Aggregation (`src/optimizer/eager_aggregation.{hpp,cpp}`)

#### Strict Safety & Algebraic Preconditions
Matches `LogicalAggregate` (`agg`) directly above `LogicalJoin` (`join`), or `LogicalAggregate -> LogicalProjection -> LogicalJoin` where every `proj.expressions[i]` is a direct `BoundColumnRefExpr` on `join` (in which case `proj.bindings -> proj.expressions` is substituted into `agg.group_by`, `agg.aggregates[*].args`, and `agg.aggregates[*].filter_expr` and `proj` is cleanly unwrapped before extraction):

1. **Non-empty single-set grouping**: `!agg.group_by.empty()` AND `agg.grouping_sets.empty()` AND `agg.grouping_func_args.empty()`. (Supports both non-empty `agg.aggregates` and empty `agg.aggregates` pure `GROUP BY` deduplication.)
2. **Join type & side rules**:
   - `JoinType::INNER`: either `children[0]` or `children[1]` may be candidate `F` (other side `D`).
   - `JoinType::LEFT`:
     - `F = children[0]` (preserved LHS `L`): supports all decomposable aggregates including `COUNT(*)` and `COUNT(l.x)`.
     - `F = children[1]` (nullable RHS `R`): supports **ONLY** NULL-ignoring aggregates `{SUM, MIN, MAX, BOOL_AND, BOOL_OR, AVG}` (strictly excludes `COUNT(*)` and `COUNT(r.x)` because unmatched `L` rows turn RHS partial counts into `NULL`).
3. **Non-empty `partial_group_by` (`k >= 1`)**:
   - Collect all distinct `ColumnBinding`s of `F` referenced by `join.condition` and `agg.group_by`.
   - **Mandatory Gate**: Require `!partial_group_by.empty()`! (If `k == 0`, pushing a scalar `PartialAgg(F)` would synthesize 1 row when `F` is empty, corrupting empty-`F` joins!)
   - **Exact FD Type Safety**: Every `partial_group_by` column must satisfy `IsExactFdType(col_type)` (rejecting non-exact `FLOAT8`, `INTERVAL`, `JSONB` unless it appears strictly as a bare `BoundColumnRefExpr` in `agg.group_by` and `IsCongruentForSqlEquality` comparisons in `join.condition`, preventing `-0.0/+0.0` or `'1 day'/'24 hours'` representation collapse under expression `::text` grouping).
   - Skip immediately if `partial_group_by` already contains a provable unique key of `F` (`LogicalProperties::unique_keys`).
4. **Pure `F`-side aggregates & expression safety**:
   - Every `BoundAggExpr` in `agg.aggregates` satisfies:
     - `!is_distinct`,
     - `filter_expr == nullptr` (or references strictly `F` bindings with zero volatile/subquery/faulting ops),
     - every arg references strictly `F` bindings (or `is_star == true`),
     - zero `VOLATILE` / `SUBQUERY` / `MayRaiseRuntimeError` in any arg, `filter_expr`, or `agg.group_by`.
   - **Exact 2-Stage Decomposition Table** (aligned with `src/function/aggregate_functions.cpp:542-562, 786-873, 1830-1925`):
     | Original Aggregate | Partial Agg on `F` | Final Agg above `Join` | Exact Output Type |
     | :--- | :--- | :--- | :--- |
     | `COUNT(*)` / `COUNT(e)` | `COUNT(*)` / `COUNT(e)` (`INT8`) | `SUM(p_cnt)` (`INT8`) | `INT8` |
     | `SUM(e)` | `SUM(e)` (`T_sum`) | `SUM(p_sum)` (`T_sum`) | `INT8`/`FLOAT8`/`NUMERIC(38,s)`/`INTERVAL` |
     | `MIN(e)` / `MAX(e)` | `MIN(e)` / `MAX(e)` (`T`) | `MIN(p_m)` / `MAX(p_m)` (`T`) | `T` |
     | `BOOL_AND(e)` / `BOOL_OR(e)` | `BOOL_AND(e)` / `BOOL_OR(e)` | `BOOL_AND(p_b)` / `BOOL_OR(p_b)` | `BOOL` |
     | `AVG(e)` (`INT4`/`INT8`) | `SUM(CAST(e AS NUMERIC(38, 0)))` + `COUNT(e)` | `SUM(p_sum)` + `SUM(p_cnt)` -> `Projection(CASE WHEN p_cnt IS NULL OR p_cnt = 0 THEN NULL::FLOAT8 ELSE CAST(p_sum AS FLOAT8) / CAST(p_cnt AS FLOAT8) END)` | `FLOAT8` (exact 128-bit sum, zero `INT8` overflow & zero 53-bit cancellation!) |
     | `AVG(e)` (`FLOAT8`) | `SUM(e)` (`FLOAT8`) + `COUNT(e)` (`INT8`) | `SUM(p_sum)` + `SUM(p_cnt)` -> `Projection(CASE WHEN p_cnt IS NULL OR p_cnt = 0 THEN NULL::FLOAT8 ELSE p_sum / CAST(p_cnt AS FLOAT8) END)` | `FLOAT8` |
   - Strictly exclude `AVG(NUMERIC)` and `AVG(INTERVAL)`.
   - When `AVG` inserts a thin post-`FinalAgg` `LogicalProjection`, `FinalAgg` allocates a fresh `table_index` while the wrapper `LogicalProjection` preserves the original `agg.table_index` and `explicit_bindings = agg.bindings` verbatim so ZERO parent nodes need remapping.
5. **CBO Cost Gate**:
   - Require `orig_F_rows >= 64.0` AND `partial_agg_rows <= orig_F_rows * 0.5` (`>= 2x` estimated reduction via `LogicalPropertyDeriver` + Phase 4.3a `ndistinct`).
   - Price both original and rewritten `LogicalAggregate` subtrees via `CostModel::EstimateLogicalPlan(..., ctx)`; commit iff `rewritten_cost < original_cost * 0.95`.

---

### 2.3 Pillar 2: Partitioned Top-N (`LogicalPartitionedTopN` & `PhysicalPartitionedTopNNode`)

#### New IR Nodes
- `enum class PartitionedTopNFunc : uint8_t { ROW_NUMBER = 0, RANK = 1, DENSE_RANK = 2 };`
- `struct LogicalPartitionedTopN : LogicalPlanNode` (`LogicalPlanKind::PARTITIONED_TOP_N`):
  - `table_index` (reuses `LogicalWindow::table_index` so `{table_index, 0}` stays invariant), `func_kind`, `limit_k (>= 1)`, `partition_by`, `order_by`, `rank_col_schema` (`INT8`).
  - Pass-through schema/bindings invariant identical to `LogicalWindow`: `[child->schema..., rank_col]`, `[child->bindings..., {table_index, 0}]`.
- `struct PhysicalPartitionedTopNNode : PhysicalPlanNode` (`PhysicalPlanKind::PARTITIONED_TOP_N`):
  - `func_kind`, `limit_k`, `partition_by`, `order_by`, `child_schema`, `output_schema`.
  - Pipeline model: single-threaded `Sink` + `Source` (excluded from `CanParallelizePipeline` in `pipeline.cpp:529-548`), eliminating the global `PhysicalSort` entirely!

#### Rewrite Pass (`src/optimizer/partitioned_topn.{hpp,cpp}`)
Walks `LogicalFilter` downward through zero or more transparent layers (`LogicalSubquery`, pure column-forwarding volatile-free `LogicalProjection`, `LogicalFilter`):
1. Locates `LogicalWindow` (`win`) with `win.windows.size() == 1`, `win.windows[0]->win_kind ∈ {ROW_NUMBER, RANK, DENSE_RANK}`, `win.windows[0]->filter_expr == nullptr`, and zero `VOLATILE`/`SUBQUERY` in `partition_by` / `order_by`.
2. Maps `{win.table_index, 0}` upward through transparent layers to `mapped_w_b`.
3. Extracts constant non-NULL `INT4`/`INT8` upper-bound conjuncts (`mapped_w_b <= C`, `< C`, `= C`, and flipped forms) computing tightest `effective_k`:
   - If `effective_k <= 0`: replace **ONLY** the matching rank conjunct(s) with `FALSE` (never suppressing sibling `MayRaiseRuntimeError`/`VOLATILE` conjuncts — `SimplifyBoolExpr` handles short-circuit fault safety!).
   - If `1 <= effective_k <= kMaxPartitionedTopNK (1024)`:
     - Replace `LogicalWindow` with `LogicalPartitionedTopN(win.table_index, func_kind, effective_k, ...)`.
     - Remove strictly consumed conjuncts (`<= C` / `< C` matching `effective_k`, and `= 1`); retain `= C` for `C > 1` and all non-rank conjuncts. If ALL conjuncts are consumed, cleanly unwrap/delete the `LogicalFilter` node (never leaving a null predicate).

#### Execution & `work_mem` Spill Fallback (`src/execution/operators/partitioned_topn.cpp`)
- **Hash-Partitioned Per-Partition Top-K State** keyed by compacted `partition_by` (`RowLayout` + `HashCompactRowRange`, PG `IS NOT DISTINCT FROM` equality for `NULL` partitions):
  - **`order_by.empty()`**:
    - `ROW_NUMBER`: retain first `K` rows per partition (rank `1..m`).
    - `RANK` / `DENSE_RANK`: every row is a peer with rank `1` (`<= K` since `K >= 1`), so keep all rows in one rank-1 group (falling back to spill cleanly if `work_mem` exceeded).
  - **`ROW_NUMBER` (`!order_by.empty()`)**: bounded max-heap of `<= K` compact rows (ordered by `order_by`, tie-broken by arrival `seq`), zero-allocation fast-reject against `heap.front()`.
  - **`RANK` (`!order_by.empty()`)**: ordered peer-groups keyed by `order_by` comparator + `total_rows`. Fast-reject ONLY when `total_rows >= K && incoming > worst_key` (NEVER fast-reject `incoming == worst_key`!). After **every** insertion/growth into any group `< worst_key`, run:
    ```cpp
    while (groups.size() > 1 && total_rows - worst_group.size() >= K) {
      evict(worst_group);  // immediately releases MemoryTracker bytes
    }
    ```
  - **`DENSE_RANK` (`!order_by.empty()`)**: ordered peer-groups keyed by `order_by` + `distinct_groups`. Fast-reject when `distinct_groups >= K && incoming > worst_key`; when a new strictly better key arrives and `distinct_groups == K`, evict `worst_group`.
- **`work_mem` Spill Fallback** (mirroring `TopNSink::TransitionToSpillFallback` in `src/execution/operators/topn.cpp:310-351`):
  - Gate on `can_spill = (exec_ctx != nullptr && !exec_ctx->spill_dir.empty()) && tracker_.ShouldSpill(need_bytes)`.
  - Construct internal `SortState` with layout `[part_keys..., order_keys..., child_payload...]` ordered by `(part_keys ASC NULLS FIRST, order_keys...)`.
  - Gather ALL resident tuples across all partitions, `std::stable_sort` by `(part_keys..., order_keys..., seq)`, flush as `SortRun 0`, and release **ALL** partition-table/heap memory BEFORE ingesting the triggering and remaining rows into `SortSink` (`SortRun >= 1`)!
  - In `GetData()`, stream sorted partitions computing exact `ROW_NUMBER`/`RANK`/`DENSE_RANK` and filtering `rank <= K`.
- **Properties & Costing**: When `partition_by.empty()`, `PhysicalPartitionedTopNNode` exposes `order_by` in `PhysicalProperties` (eliminating an enclosing `ORDER BY` sort!).

---

### 2.4 Pillar 3: Cost-Based CTE Materialization vs Inlining (`src/optimizer/cte_cost_optimizer.{hpp,cpp}`)

#### Deep-Cloning Utility (`CloneLogicalPlanWithFreshBindings`)
- Clones any non-DML `LogicalPlanNode` tree:
  - Allocates fresh `AllocateTableIndex()` for every binding-introducing node, preserving non-contiguous slot indices via `explicit_bindings` on every node.
  - Explicitly clones and `SubstituteColumnBindings`-remaps `LogicalGet::check_constraints` and `LogicalIndexScan::check_constraints`.
  - Allocates a fresh `mark_binding` on `JoinType::MARK` `LogicalJoin` / `LogicalDependentJoin` and registers `old_mark -> new_mark` in the binding remap table.
  - Allocates a fresh `cte_id` for nested `LogicalCteAnchor`s inside the cloned producer, while **preserving** `cte_id` on `LogicalCteScan`s referencing an **enclosing** outer CTE anchor (giving them fresh `table_index`es).

#### Symmetric CBO Decision (`OptimizeCteDecisionsInPlan`)
Maintains a scoped `CteLogicalPropertiesMap` stack top-down through nested `LogicalCteAnchor`s:
1. **Safety Gates (Skip Inlining -> Keep Materialized)**:
   - `anchor.is_recursive || anchor.explicit_materialized`
   - Producer contains `VOLATILE` functions, `BoundOuterColRefExpr`, `BoundSubqueryExpr`, `LogicalLockRows`, or `RECURSIVE_UNION`/`WORK_TABLE_SCAN`.
   - Consumer references `anchor.cte_id` inside an un-decorrelated `BoundSubqueryExpr`.
   - `ref_count == 0` -> drop dead `LogicalCteAnchor` and return `anchor.children[1]`.
   - `ref_count > kMaxInlineCteRefs (4)` -> keep materialized.
2. **Symmetric Post-Index Preview Cost Comparison**:
   - **Materialized Trial (`cost_mat`)**: Clone `anchor`, run `SelectIndexesInPlan` preview on the cloned `anchor`, and compute `cost_mat = CostModel::EstimateLogicalPlan(*mat_trial, ctx).cost + producer_rows * 0.5` (explicit materialization write cost on top of `CTE_SCAN` read cost `0.1 * rows`, without mutating `CostModel::EstimateLogicalPlan(CTE_ANCHOR)` globally).
   - **Inlined Trial (`cost_inline`)**: Clone `anchor.children[1]` replacing every `LogicalCteScan(anchor.cte_id)` (checking `prod->bindings.size() == scan.bindings.size()`) with `LogicalSubquery(scan.alias, scan.schema, CloneLogicalPlanWithFreshBindings(producer), scan.table_index, scan.bindings)`. Run Stage 2 normalization (`PushDownPredicates -> ApplyEquivalenceClasses -> FoldConstants`) -> save `normalized_inlined` -> clone and run `SelectIndexesInPlan` preview -> compute `cost_inline = CostModel::EstimateLogicalPlan(*inlined_preview, ctx).cost`.
3. **Commit**:
   - Inline iff `cost_inline < cost_mat * 0.95`, returning `normalized_inlined` (pre-index-selection so Stage 3 DPhyp & `SelectIndexesInPlan` optimize holistically!) and incrementing `ctx.stats->cte_inlined_count`.

---

### 2.5 Pillar 4: Multi-Index Access Paths (`LogicalMultiIndexScan` & `PhysicalMultiIndexScanNode`)

#### New IR Nodes & `fallback_predicate` Decoupling
- `enum class MultiIndexCombineOp : uint8_t { BITMAP_OR = 0, BITMAP_AND = 1 };`
- `struct LogicalMultiIndexScan : LogicalPlanNode` (`LogicalPlanKind::MULTI_INDEX_SCAN`):
  - `table_index`, `table`, `combine_op`, `branches` (`2..8` `IndexScanSpec`s), `projected_col_indices`, `check_constraints`, `fallback_predicate`.
- `struct PhysicalMultiIndexScanNode : PhysicalPlanNode` (`PhysicalPlanKind::MULTI_INDEX_SCAN`):
  - `table`, `combine_op`, `branches`, `projected_col_indices`, `fallback_predicate`, `rf_probes` (`std::vector<RuntimeFilterProbeSpec>`).
- **Exact `fallback_predicate` Column-Pruning & Lowering Contract** (matching `LogicalLockRows::epq_filter_predicate` in `src/optimizer/physical_optimizer.cpp:3523-3545`):
  - `fallback_predicate` holds ONLY the exact conjunct(s) consumed into `LogicalMultiIndexScan`, expressed in full base-table binding space `{table_index, col_idx}`.
  - `ColumnPruner` does **NOT** add `fallback_predicate`'s columns into `projected_col_indices` (keeping `projected_col_indices.empty()` intact for `COUNT(*)`!).
  - During `LowerLogicalNode(MULTI_INDEX_SCAN)`, `fallback_predicate` is resolved against `full_table_slots` (`{table_index, c} -> c`), NOT `projected_col_indices`.
  - During runtime `work_mem` fallback to streaming `SeqScan`, rows decode into a full-width scratch `DataChunk`, evaluate `fallback_predicate` via `ExpressionExecutor::Select`, and project `projected_col_indices` into the output chunk!

#### CBO Selection (`src/optimizer/index_selection.cpp`)
Competes inside `SelectBestIndexForGetFilter` when `enable_indexscan && enable_multi_index_scan && !get.prefer_pk_order`:
1. **`BITMAP_OR` (Cross-Index Disjunction)**:
   - For each top-level `OR` conjunct `d_1 OR ... OR d_m` (`2 <= m <= 8`): every disjunct `d_j` must be **100% exactly consumed** (`consumed == true` for every sub-conjunct of `d_j` — rejecting `exact_consumable == false` superset `LIKE` bounds!) by an MVCC-visible (`idx.created_commit_ts <= ctx.snapshot_read_ts`) index.
   - Require `>= 2` distinct indexes across branches; coalesce branches sharing the same index into one multi-range `IndexScanSpec`.
   - `fallback_predicate` = clone of that consumed `OR` conjunct; remaining top-level `AND` conjuncts stay in an outer `LogicalFilter`.
2. **`BITMAP_AND` (Multi-Index Intersection)**:
   - Collect the best MVCC-visible single-range candidate per distinct index with selectivity `< 0.50` consuming at least one distinct conjunct; consider top-2 / top-3 whose combined `AND` selectivity (via `CostModel::EstimateAndConjunctsSelectivity`, respecting Phase 4.3a extended stats!) satisfies `combined_sel < best_single_sel * 0.5`.
   - `fallback_predicate` = `AND` of strictly the consumed conjuncts; unconsumed conjuncts stay in an outer `LogicalFilter`.
3. **Costing (`CostModel::EstimateMultiIndexScanCost`)**:
   - Branch index collection: `sum(seek_cost + branch_rows_j * index_covering_row_cost)`.
   - Combine step: `BITMAP_OR` `sum_rows * log2(max(2, sum_rows)) * 0.1`; `BITMAP_AND` `sum_rows * 0.15`.
   - Clustered PK fetch: `0.0` if `projected_col_indices.empty()`, else `combined_rows * (random_page_cost * 0.75)`.
   - Wins only when strictly cheaper than `SeqScan` AND every single-index candidate.

#### Execution, MVCC & `PlanCache` Safety (`src/execution/operators/multi_index_scan.cpp`, `src/server/session.cpp`)
- Refactors shared index-bound evaluation & range coalescing helpers out of `index_scan.cpp` (zero duplication).
- **Phase 1**: Collect encoded `pk_key` (`iter_->LogicalKey()` for PK branch; `KeyCodec::EncodeTableLogicalKey(table->table_id, decoded.pk_vals)` for secondary/unique branch) tracked by `MemoryTracker::TryReserve`.
  - **`BITMAP_AND` runtime `NULL` / empty short-circuit**: If any branch resolves to 0 `ScanRange`s (e.g., `$1 = NULL` or inverted bounds), short-circuit immediately to 0 rows; if a branch has `>= 1` non-empty `ScanRange` returning 0 PKs, its `ScanRange` has already recorded its `SSI` SIRead lock before short-circuiting!
  - **`work_mem` fallback**: On `TryReserve` failure, immediately free all PK vectors (`MemoryTracker::Release`), switch to `fallback_seq_scan_ = true`, stream full-table `ScanRange`, filter with `fallback_predicate`, and project `projected_col_indices`.
- **Phase 2 & 3**: `BITMAP_OR` sort + `std::unique`; `BITMAP_AND` per-branch sort + `std::unique` then smallest-first `std::set_intersection`; stream `kStandardVectorSize` chunks fetching each surviving `pk_key` via `txn_->Get(pk_key)` (or skipping `txn_->Get` when `projected_col_indices_.empty() && rf_probes_.empty()`, matching `PhysicalIndexScan`'s MVCC/SSI-verified zero-col fast path).
- **Properties**: `DeriveMultiIndexScanProperties` exposes PK `ASC NULLS LAST` when `!table.has_hidden_rowid && !table.pk_col_indices.empty()` (stopping if any leading PK column was pruned), valid in both normal and fallback modes.
- **`PlanCache` MVCC Gate (`src/server/session.cpp:466`)**: Add `PhysicalPlanKind::MULTI_INDEX_SCAN` to `CollectPlanMaxIndexCreatedCommitTs` returning `max` of `branch.index->created_commit_ts` across all secondary branches.

### 2.6 Exhaustive Switch & Pass Integration Checklist
Both new logical kinds (`PARTITIONED_TOP_N`, `MULTI_INDEX_SCAN`) and physical kinds (`PARTITIONED_TOP_N`, `MULTI_INDEX_SCAN`) will be wired across every switch in:
- Logical: `logical_plan.hpp`, `optimizer.cpp` (`SignatureHasher`), `logical_properties.cpp`, `predicate_pushdown.cpp`, `equivalence_class.cpp`, `outer_join_simplify.cpp`, `constraint_rewrites.cpp`, `correl_analysis.cpp`, `subquery_decorrelate.cpp`, `join_order.cpp`, `index_selection.cpp`, `in_list_rewrite.cpp`, `column_pruning.cpp`, `cost_model.cpp`, `physical_optimizer.cpp`.
- Physical: `physical_plan.hpp`, `physical_optimizer.cpp` (`TraceProbeColumnToScan` + `AttachRuntimeFiltersRec`), `cost_model.cpp`, `pipeline_builder.cpp`, `explain.cpp`, `session.cpp` (`CollectPlanMaxIndexCreatedCommitTs`).

---

## 3. Verification Plan

1. **Unit Suites**:
   - `tests/unit/phase4_5a_eager_agg_and_topn_test.cpp` (Eager Agg across `INNER`/`LEFT`, `1:M` multiplicity, `SUM`/`COUNT`/`MIN`/`MAX`/`AVG(INT4/INT8/FLOAT8)` including `INT8` overflow & `NULL` groups, `k == 0` empty-`F` guard, non-exact `FLOAT8`/`INTERVAL` guard, `Projection` unwrap, 2x CBO gate, toggle; Partitioned Top-N across `ROW_NUMBER`/`RANK` ties/`DENSE_RANK`/empty `ORDER BY`/`<= 0` fault-safety/`= 2` residual/empty `PARTITION BY` sort-elim/`work_mem` `SortRun 0` spill/toggle).
   - `tests/unit/phase4_5a_cost_cte_and_multi_index_test.cpp` (Cost-Based CTE symmetric post-index comparison, multi-ref selective inlining vs heavy shared materialization, `AS MATERIALIZED`/`VOLATILE`/recursive/`MARK` join/`check_constraints` cloning, nested `CTE_ANCHOR`, toggle; Multi-Index `BITMAP_OR` overlap dedup, `BITMAP_AND` intersection + extended-stats correlation guard, `LIKE` `exact_consumable == false` guard, runtime `$1 = NULL` short-circuit, `COUNT(*)` pruned `fallback_predicate` + `work_mem = '64kB'` fallback, `PlanCache` MVCC snapshot gating, toggle).
2. **Integration Suite (`tests/integration/phase4_5a_integration_test.cpp`)**:
   - Combined 4-pillar OLAP/OLTP queries, `EXPLAIN ANALYZE` telemetry, Prepared Generic Plan Cache, MVCC RYOW/SSI, and `MemoryManager::CurrentBytes() == 0`.
3. **Live Wire E2E (`tests/e2e/test_phase4_5a_olap_rewrites.py`)**:
   - Live `psycopg` verification across all 4 features + GUC toggles against `rocksql-server`.
4. **Independent `pro` Whole-Branch Code Review + Hardening Pass + Full Final Gate** (`0` warnings, 100% `-LE e2e`, 100% `-L e2e`).
