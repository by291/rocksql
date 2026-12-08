# Phase 7 Wave 5c Design Spec: Unified Property-Enforced Physical Optimizer & Pure Logical IR

- **Date**: 2026-12-08
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R5` (part 3 — consolidate fragmented physical search engines & remove logical IR physical hints), `R12` (part 2 — unified property-enforced HTAP physical optimizer)
- **Predecessor**: [Wave 5b](2026-12-08-p7-w5b-unified-cost-model-and-storage-access-path-design.md) (`Completed`, `92fb355`)
- **Successor**: None (Final Wave of Phase 7 Architecture Clean-Slate & HTAP Foundation Roadmap)

---

## 1. Intent & Architectural Scope

Wave 5a unified rewrite convergence (`bool* changed`), `ValueDomain`, `ExprProperties`, and `ankerl::unordered_dense`. Wave 5b unified cardinality/cost modeling behind `LogicalProperties` (zero post-hoc `estimated_rows` patching) and introduced the dual-format `StorageFormat` + `StorageAccessPath` abstraction.

Wave 5c completes the optimizer clean-slate reset by eliminating **fragmented 3-engine physical search** and **physical IR pollution in `LogicalPlanNode`**:

1. **Today's Architectural Friction**:
   - `src/planner/logical_plan.hpp` carries **3 physical-only plan kinds** (`LogicalIndexScan`, `LogicalMultiIndexScan`, `LogicalIndexNestedLoopJoin`) and **3 physical-hint smuggling fields** (`LogicalGet::prefer_pk_order`, `LogicalJoin::JoinOrderHint`/`order_hint`, `LogicalJoin::order_hint_credit`), passively forcing 17 logical/rewrite/property/pruning files to carry ~1,000+ lines of physical-operator boilerplate.
   - Physical search is split across **3 disconnected engines running out of order**:
     1. `join_order.cpp` (DPhyp Pareto DP) runs in Stage 3.2, evaluates ordered indexes, HashJoin (+ multi-hop RF credit), MergeJoin, and INLJ, then smuggles its choices into `LogicalPlanNode` via temporary `LogicalIndexScan`, `prefer_pk_order`, `order_hint`, and `order_hint_credit`.
     2. `index_selection.cpp` + `inlj_selection.cpp` run in Stage 3.3 **before `PruneColumnsInPlan` and without knowing ancestor `required_order` or `enclosing_limit_rows`**, forcing a 510-line manual `parent_needed_bindings` propagation pass (`SelectIndexesInSubtree`), post-pruning `FinalizeCoveringFlags`, a *second* index search inside `PhysicalOptimizer::LowerGetLeaf`, and ~120 lines of absorbed-predicate reconstruction inside `Index-Only MIN/MAX` (`physical_ordered_agg.cpp`).
     3. `cte_cost_optimizer.cpp` clones each candidate CTE subtree twice just to run `SelectIndexesInPlan` + `EstimateLogicalPlan`.
     4. `physical_join_lowering.cpp` cannot evaluate `INLJ` (already committed in Stage 3) and cannot compute Runtime Filter savings natively (relying on `LogicalJoin::order_hint == PREFER_HASH_WITH_RF`).
2. **Wave 5c Clean-Slate Resolution (Approach A — Pure Logical IR + Unified Property-Enforced `PhysicalOptimizer`)**:
   - **Hard-delete** `LogicalIndexScan`, `LogicalMultiIndexScan`, `LogicalIndexNestedLoopJoin`, `LogicalGet::prefer_pk_order`, `LogicalJoin::JoinOrderHint`, `LogicalJoin::order_hint`, and `LogicalJoin::order_hint_credit` from `src/planner/logical_plan.hpp` and all 17 optimizer/planner consumers — with **zero** ephemeral hint side-tables needed between `OptimizeLogicalPlan` and `CreatePhysicalPlan`!
   - Make `Optimizer::Optimize` a **100% pure logical optimizer** (`Stage 1 -> Stage 2 -> Stage 2.5 -> RewriteLargeInLists -> ReorderJoins -> PruneColumns`), so every `LogicalGet::projected_col_indices` is already pruned BEFORE any physical access-path, covering-index, columnar width, or INLJ decision runs.
   - Consolidate **all** physical operator selection into ONE self-contained, top-down property-enforced `PhysicalOptimizer::Optimize`:
     - **Unified Leaf Access-Path Search (`LowerGetLeaf`)**: jointly competes `SeqScan` (`ROW_ROCKSDB` or `COLUMNAR_PAX` via `StorageAccessPath`), filter-driven single/multi-range `IndexScan` (with direction/`unique_nulls_first` alignment), `MultiIndexScan` (`BITMAP_OR`/`BITMAP_AND`), and order-driven `IndexScan` under exact `required_order`, `enclosing_limit_rows`, and pruned columns (`zero_output_cols` for `COUNT(*)`).
     - **Unified 5-Way Join Search (`LowerJoinNode`)**: jointly competes `HashJoin` (with **native** physical Runtime Filter savings via `TraceProbeColumnToScans` across both orientations!), `MergeJoin`, `RangeJoin`, `INLJ` (direct over pure `LogicalGet` / `LogicalFilter(LogicalGet)` inner subtrees with outer `required_order` & `LEFT` `enclosing_limit_rows`), and `NestedLoopJoin`.
     - **Unified Ordered Aggregate / CTE Preview**: `TryOptimizeIndexMinMax` operates directly on pure `Filter(Get)` (zero predicate reconstruction), and `cte_cost_optimizer.cpp` previews materialized vs inlined costs directly via non-destructive `PhysicalOptimizer::Optimize` (zero preview clones, zero `SelectIndexesInPlan`).
   - Retain DPhyp (`join_order.cpp`, 12–16 table scalability + GOO/Linearized DP fallback + Pareto interesting-order frontier) as our pure logical join-order enumerator, replacing `SeedLeaves`'s temporary `LogicalIndexScan` heap allocations with zero-alloc `StorageAccessPath` / `EstimateAccessPathCost` pricing.
   - Enforce **Rule `2z`** in `scripts/check_layer_deps.py` permanently locking the pure logical IR boundary.

---

## 2. Goals, Non-Goals & Layer Boundaries

### Goals
1. Delete `LogicalIndexScan`, `LogicalMultiIndexScan`, `LogicalIndexNestedLoopJoin`, `LogicalGet::prefer_pk_order`, `LogicalJoin::JoinOrderHint`, `LogicalJoin::order_hint`, and `LogicalJoin::order_hint_credit` from `src/planner/logical_plan.hpp` and remove all dead arms across all 17 `src/planner/` & `src/optimizer/` files.
2. Retire `SelectIndexesInPlan` / `SelectIndexesInSubtree` (`index_selection.cpp`), `TrySelectInljForJoin` / `EstimateJoinBaselineForInlj` (`inlj_selection.cpp`), and `FinalizeCoveringFlags` (`column_pruning.cpp`).
3. Refactor `index_selection.cpp` into a pure, non-mutating access-path candidate evaluator (`EvaluateFilterIndexCandidates` + `BuildIndexCandidateForOrder`) consumed directly by `PhysicalOptimizer::LowerGetLeaf` and `join_order.cpp::SeedLeaves`.
4. Integrate **native physical Runtime Filter benefit estimation** (`EstimatePhysicalHashJoinRfSavings` reusing `TraceProbeColumnToScans` in `runtime_filter_pushdown.cpp`) and **full `INLJ` lowering** directly into `PhysicalOptimizer::LowerJoinNode` (`physical_join_lowering.cpp`).
5. Simplify `TryOptimizeIndexMinMax` (`physical_ordered_agg.cpp`) to unwrap pure `LogicalGet` only, migrate `cte_cost_optimizer.cpp` symmetric previews to direct non-destructive `PhysicalOptimizer::Optimize`, add negative/order-failure probe memoization in `LowerContext`, and count final-tree `PhysicalMultiIndexScanNode`s for `OptimizerStats::multi_index_scans_selected`.
6. Update the 5 affected unit test files to assert on physical plans (`CreatePhysicalPlan`) or pure logical IR, add Wave 5c integration/unit tests, and enforce **Rule `2z`** in `scripts/check_layer_deps.py`.

### Non-Goals
- **No Cascades `Memo` / `Group` rewrite of DPhyp**: Keep `join_order.cpp` DPhyp + GOO/Linearized DP for join ordering (it already outperforms textbook Cascades join transformation rules on 12–16 table hypergraphs).
- **No changes to execution, storage, txn, catalog, parser, binder, ddl, or server**: Zero edits to `src/execution/`, `src/storage/`, `src/txn/`, `src/catalog/`, `src/parser/`, `src/binder/`, `src/ddl/`, or `src/server/`.
- **Do NOT delete `LogicalPartitionedTopN` or `LogicalDependentJoin`**: Both are pure logical relational operators (not physical access-path/join-algorithm commitments).
- **Do NOT delete `ResolvePhysicalColumnSources` / `PhysicalCteStatsMap`**: Still required by standalone `EstimatePhysicalNode(..., nullptr)` unit tests, `RANGE_JOIN` equi-key fan-in sizing, and synthetic `PhysicalSortNode`/residual `PhysicalFilterNode` cost fallbacks.
- **Zero SQL/EXPLAIN regression**: All existing OLTP point-lookup, multi-range `IN`/`OR`, `MultiIndexScan` (`BITMAP_OR`/`BITMAP_AND` including `COUNT(*)` 0-col fast path), `INLJ`, `MergeJoin`, `RangeJoin`, `AsOfJoin`, star-join RF pushdown, `Index-Only MIN/MAX`, `StreamAgg`, `SortedDistinct`, `TopN`, and CTE inlining/materialization tests continue to pick optimal physical plans.

---

## 3. Detailed Design

### 3.1 Pure Logical IR Hard Deletions & `Optimizer::Optimize` Pipeline

#### A. Deletions in `src/planner/logical_plan.hpp` & `src/planner/logical_plan_visitor.hpp`
- Remove from `enum class LogicalPlanKind`:
  - `INDEX_SCAN`
  - `MULTI_INDEX_SCAN`
  - `INDEX_NESTED_LOOP_JOIN`
- Delete structs:
  - `struct LogicalIndexScan` (`L188–209`)
  - `struct LogicalMultiIndexScan` (`L221–248`)
  - `struct LogicalIndexNestedLoopJoin` (`L655–699`)
- Delete physical hint fields:
  - `LogicalGet::prefer_pk_order` (`L150`)
  - `LogicalJoin::JoinOrderHint`, `LogicalJoin::order_hint`, `LogicalJoin::order_hint_credit` (`L521–538`)
- Remove corresponding arms from `VisitLogicalPlanChildren` in `src/planner/logical_plan_visitor.hpp`.

#### B. Cleanup Across Logical Optimizer & Cost Model Files
Remove dead `INDEX_SCAN`, `MULTI_INDEX_SCAN`, and `INDEX_NESTED_LOOP_JOIN` handling across:
- `src/optimizer/optimizer.cpp`:
  - Stage 3 becomes strictly:
    1. `RewriteLargeInListsInPlan` (`feat.has_in_or_neq`)
    2. `ReorderJoinsInPlan` (`feat.has_join`)
  - Stage 4 becomes strictly:
    1. `PruneColumnsInPlan(plan.get(), ctx.catalog)` (delete `FinalizeCoveringFlags` call!)
  - Delete `SelectIndexesInPlan` and `FinalizeCoveringFlags` declarations from `src/optimizer/optimizer.hpp` (and `TrySelectInljForJoin` from `src/optimizer/index_selection_internal.hpp`).
- `src/optimizer/column_pruning.cpp`: delete `FinalizeCoveringFlags` and all `INDEX_SCAN`/`MULTI_INDEX_SCAN`/`INDEX_NESTED_LOOP_JOIN` branches.
- `src/optimizer/logical_properties.cpp`: delete `DeriveIndexScan`, `DeriveMultiIndexScan`, `DeriveInlj`, and switch arms.
- `src/optimizer/cost_model_logical.cpp`: delete `INDEX_SCAN`, `MULTI_INDEX_SCAN`, `INDEX_NESTED_LOOP_JOIN` arms in `EstimateLogicalPlan` and `LogicalSubtreeHasParallelSource`.
- `src/optimizer/physical_properties.{hpp,cpp}`: delete `DeriveIndexScanProperties(const LogicalIndexScan&)` overload (keep `DeriveIndexScanProperties(const TableCatalogEntry&, const IndexScanSpec&, ...)` used by `LowerGetLeaf` and `join_order.cpp`); replace `DeriveMultiIndexScanProperties(const LogicalMultiIndexScan&)` with pure `DeriveMultiIndexScanProperties(const TableCatalogEntry& table, const std::vector<uint32_t>& projected_col_indices, const std::vector<ColumnBinding>& bindings)` **preserving exact PK ascending order (`pk_col ASC NULLS LAST`) and `non_null_bindings`** (required for PK sort-elimination over `BITMAP_OR`/`BITMAP_AND` and `work_mem` fallback!); replace `PropagateInljProperties(const LogicalIndexNestedLoopJoin&)` with pure `PropagateInljProperties(const PhysicalProperties& outer_props, JoinType eff_jt)`; replace `MapRequiredOrderThroughInljOuter(const LogicalIndexNestedLoopJoin&, ...)` with pure `MapRequiredOrderThroughInljOuter(const OrderSpec& req, const std::vector<ColumnBinding>& outer_bindings)`.
- `src/optimizer/{predicate_pushdown,equivalence_class,constraint_rewrites,outer_join_simplify,subquery_decorrelate,in_list_rewrite,join_hypergraph,cte_cost_optimizer}.cpp`: delete dead `INDEX_SCAN`/`MULTI_INDEX_SCAN`/`INDEX_NESTED_LOOP_JOIN` cases and `prefer_pk_order`/`order_hint` copy lines.

#### C. `join_order.cpp` Zero-Allocation `SeedLeaves` & Pure-Logical `BuildLogicalPlanFromDp`
- In `HypergraphDpSolver::SeedLeaves()` (`join_order.cpp:960–1055`):
  - Replace the temporary `LogicalIndexScan` + `LogicalFilter` + `LogicalPropertyDeriver` + `EstimateLogicalPlan` block (`L1011–1026`) with direct `StorageAccessPath` costing:
    ```cpp
    const double base_rows = CostModel::EstimateSeqScanRows(tbl, ctx.catalog);
    double scan_rows = 0.0;
    if (cand_opt->residual_predicate == nullptr && ext.filter_pred != nullptr) {
      // Spec consumed 100% of leaf filter -> reuse leaf's exact logical
      // cardinality (including extended stats / MCVs / known_empty), clamped
      // on unique point lookups.
      scan_rows = leaf.est.rows;
    } else {
      const double spec_sel = CostModel::EstimateIndexSpecSelectivity(
          tbl, cand_opt->spec, ctx.catalog, sel_cfg);
      scan_rows = base_rows * spec_sel;
    }
    if (cand_opt->spec.AllPointLookups()) {
      scan_rows = std::min(scan_rows,
                           static_cast<double>(cand_opt->spec.ranges.size()));
    }

    const auto tbl_stats =
        ctx.catalog ? ctx.catalog.GetTableStats(tbl.table_id) : std::nullopt;
    const StorageAccessPath path = CostModel::BuildIndexScanAccessPath(
        tbl, cand_opt->spec, scan_rows, tbl_stats,
        /*preserve_order=*/(sat_mask != 0));
    CostEstimate cand_est = CostModel::EstimateAccessPathCost(
        path, ctx.config.cost, ctx.config.max_parallel_workers);
    if (cand_opt->residual_predicate != nullptr) {
      cand_est.rows = leaf.est.rows;
      cand_est.cost += scan_rows * 0.1;
    }
    ```
  - Delete `DpPlanEntry::ordered_index_cand` and `DpLeafAccess` enum (no longer needed to reconstruct leaves!).
- In `BuildLogicalPlanFromDp()` (`join_order.cpp:1961–2089`):
  - Leaf branch returns `std::move(hg->leaves[e.leaf_id].node)` directly (100% pure `LogicalGet` or `LogicalFilter(LogicalGet)` — zero `LogicalIndexScan` materialization, zero `prefer_pk_order`!).
  - Join branch returns pure `LogicalJoin` (zero `order_hint`, zero `order_hint_credit`, zero `parent_uses_my_order` / `inherited_sort_credit` threading!).
- Also verify `join_hypergraph.cpp`: since logical trees entering `ReorderJoinsInPlan` have zero `LogicalIndexScan`/`LogicalMultiIndexScan`/`LogicalIndexNestedLoopJoin`, `ExtractLeafGet` handles `GET` and `FILTER(GET)` cleanly.

---

### 3.2 Unified Leaf Access-Path Search (`LowerGetLeaf` & `index_selection.cpp`)

#### A. Pure Candidate-Evaluation API (`src/optimizer/index_selection_internal.hpp` & `index_selection.cpp`)
Retire `SelectIndexesInPlan` and the 510-line `SelectIndexesInSubtree` recursion. Expose a clean, pure, read-only candidate evaluation API for `PhysicalOptimizer::LowerGetLeaf`:

```cpp
// Result of filter-driven single-index and multi-index (`BITMAP_OR`/
// `BITMAP_AND`) candidate evaluation over a `(LogicalGet, LogicalFilter)` pair.
struct FilterSingleIndexCandidate {
  IndexScanSpec spec;
  std::unique_ptr<BoundExpr> residual_predicate;  // nullptr if 100% consumed
  double est_scan_rows = 0.0;
  double est_cost = 0.0;
  bool is_pk_point = false;
  bool is_unique_point = false;
};

struct FilterMultiIndexCandidate {
  MultiIndexCombineOp combine_op = MultiIndexCombineOp::BITMAP_OR;
  std::vector<IndexScanSpec> branches;
  std::unique_ptr<BoundExpr> fallback_predicate;
  std::unique_ptr<BoundExpr> residual_predicate;  // nullptr if 100% consumed
  double est_cost = 0.0;
};

struct FilterIndexEvalResult {
  std::optional<FilterSingleIndexCandidate> best_single;
  std::optional<FilterMultiIndexCandidate> best_multi;
  bool has_table_stats = false;
};

// Pure, non-mutating filter-driven index & multi-index candidate evaluation
// over `(get, filter_predicate)`. Uses `get.projected_col_indices` (already
// pruned by `PruneColumnsInPlan`), overridden to empty when `zero_output_cols`
// is true (`COUNT(*)` / zero-column projection), so `is_covering` and
// `MultiIndexScan` zero-column fetch avoidance are 100% exact.
[[nodiscard]] FilterIndexEvalResult EvaluateFilterIndexCandidates(
    const LogicalGet& get, const BoundExpr& filter_predicate,
    bool zero_output_cols, const OptimizerContext& ctx);
```

- Inside `EvaluateFilterIndexCandidates`:
  - Reuses 100% of the existing `EvaluateSingleRangeCandidate`, `EvaluateMultiRangeCandidate`, `BITMAP_OR`, and `BITMAP_AND` logic (exactness gates, `kMaxIndexOrBranches`, `IsSafelySkippableEmptyBranch`, MVCC `created_commit_ts <= snapshot_read_ts`).
  - Computes `needed_table_cols`: empty `{}` when `zero_output_cols == true`, else `{get.projected_col_indices...}` (which is already post-pruning!).
  - Computes `best_single->spec.is_covering` directly via `optimizer_detail::ComputeIsCovering(*get.table, best_single->spec, scan_proj_cols)` (where `scan_proj_cols` is empty iff `zero_output_cols && residual_predicate == nullptr`, else `get.projected_col_indices`).
  - Does NOT increment `ctx.stats->multi_index_scans_selected` (counted once on the final winning physical tree!).

#### B. Unified `LowerGetLeaf` Competition (`src/optimizer/physical_optimizer.cpp`)
`LowerGetLeaf(const LogicalGet& get, const LogicalFilter* enclosing_filter, const OrderSpec& required_order, std::optional<double> enclosing_limit_rows, bool zero_output_cols, const LowerContext& lctx)` evaluates **all 3 access-path families** in one unified cost comparison:

1. **Candidate 1 — Baseline `PhysicalSeqScanNode` [+ `PhysicalFilterNode`] (`ROW_ROCKSDB` or `COLUMNAR_PAX`)**:
   - Constructed with `get.projected_col_indices` (or empty if `zero_output_cols && enclosing_filter == nullptr`).
   - Annotated via `AnnotateNodeCost(seq_node, lctx, LookupLogicalProps(get, lctx))` and (if `enclosing_filter != nullptr`) `AnnotateNodeCost(filter_node, lctx, LookupLogicalProps(*enclosing_filter, lctx))`.
   - `best_satisfies = required_order.Empty() || OrderSatisfies(base_props, required_order)`.
   - `best_cost = ComputeEffectiveOrderedCost(*base_node, best_satisfies, enclosing_limit_rows, lctx) + (toggles.enable_seqscan ? 0.0 : cost_params.disable_cost)`.
   - Save `const double seq_eff_cost = best_cost;` and `bool winner_is_always_prefer_pk = false;` (so `!has_table_stats` single-index acceptance never causes `MultiIndexScan` to beat `SeqScan` at higher cost, and Candidate 3 never overrides a 1-row PK point lookup with a full secondary index scan on a tiny table!).
   - Note: if `!required_order.Empty() && OrderSatisfies(base_props, required_order)`, set `seq_ptr->preserve_order = true` (re-check parallel source eligibility cleanly: if `SeqScan` stays the winner with `preserve_order = true`, `PhysicalSeqScanNode` emits rows in PK order!).

2. **Candidate 2 — Filter-Driven Single/Multi-Range `PhysicalIndexScanNode` & `PhysicalMultiIndexScanNode`** (when `enclosing_filter != nullptr && toggles.enable_indexscan && get.table != nullptr`):
   - Call `EvaluateFilterIndexCandidates(get, *enclosing_filter->predicate, zero_output_cols && required_order.Empty(), lctx.opt_ctx)`.
   - **2a. Filter Single/Multi-Range `IndexScan`**:
     - If `!required_order.Empty()`, probe `FORWARD`/`BACKWARD` + 1-col unique `unique_nulls_first` (`false`/`true`) across **both single-range and multi-range `IN`/`OR` scans** (absorbing `LowerIndexScanLeaf` completely, including 2-OR cross-products like `a IN (1,2) AND b IN (10,20) ORDER BY a DESC, b DESC`!).
     - Choose scan projection: empty `{}` (and empty schema `{}`) ONLY when `zero_output_cols && required_order.Empty() && best_single->residual_predicate == nullptr`; otherwise `get.projected_col_indices` / `get.schema`.
     - Recompute `spec.is_covering = ComputeIsCovering(*get.table, spec, scan_proj_cols)`.
     - Derive `cand_props` and `cand_satisfies = required_order.Empty() || OrderSatisfies(cand_props, required_order)`.
     - Materialize `PhysicalIndexScanNode`, set `scan_node->preserve_order = (!required_order.Empty() && cand_satisfies)` **BEFORE** calling `AnnotateNodeCost` (so `BuildIndexScanAccessPath` disables parallel index speedup when order preservation is required!), then wrap optional residual `PhysicalFilterNode` and annotate with exact `LookupLogicalProps`:
       - `scan_lp = (residual == nullptr) ? LookupLogicalProps(*enclosing_filter, lctx) : nullptr`
       - `res_filter_lp = LookupLogicalProps(*enclosing_filter, lctx)`
     - Compute `cand_cost = ComputeEffectiveOrderedCost(*cand_node, cand_satisfies, enclosing_limit_rows, lctx)`.
     - **Exact OLTP & Un-Analyzed Acceptance Rule** (preserving 100% existing behavior while respecting `required_order`!):
       - `always_prefer_pk = best_single->is_pk_point && best_single->spec.ranges.size() == 1 && best_single->est_scan_rows <= 1.0;`
       - `un_analyzed_prefer = !eval.has_table_stats && (cand_satisfies || !best_satisfies);`
       - Accept if `always_prefer_pk || un_analyzed_prefer || (cand_cost <= best_cost)`! If accepted with `always_prefer_pk`, set `winner_is_always_prefer_pk = true`.
   - **2b. Filter `MultiIndexScan` (`BITMAP_OR` / `BITMAP_AND`)**:
     - Skipped when `winner_is_always_prefer_pk == true`.
     - Choose scan projection: empty `{}` / schema `{}` ONLY when `zero_output_cols && required_order.Empty() && best_multi->residual_predicate == nullptr` (preserving `COUNT(*)` zero-base-fetch optimization without ever stripping PK sort columns when `required_order` is non-empty!); otherwise `get.projected_col_indices` / `get.schema`.
     - Lower `branches` and `fallback_predicate` (against full base-table column slots `{get.table_index, c} -> c`, preserving the exact slot invariant!).
     - Derive `multi_props = DeriveMultiIndexScanProperties(*get.table, scan_proj_cols, get.bindings)` (preserving PK ascending order + non-nulls, plus `PropagateFilterProperties` if residual filter exists!).
     - Annotate with `LookupLogicalProps(*enclosing_filter, lctx)` on top node (`nullptr` on `multi_node` if residual filter wraps it).
     - Accept strictly when `cand_cost < std::min(best_cost, seq_eff_cost)` (ensuring `MultiIndexScan` beats BOTH `SeqScan` and `best_single` even on un-analyzed tables!).

3. **Candidate 3 — Order-Driven `PhysicalIndexScanNode`** (when `!winner_is_always_prefer_pk && !required_order.Empty() && toggles.enable_indexscan && (!best_satisfies || !toggles.enable_seqscan) && get.table != nullptr`):
   - Same loop over explicit PK + snapshot-visible secondary indexes via `BuildIndexCandidateForOrder`, testing `FORWARD`/`BACKWARD` + 1-col unique `nulls_first` variants that satisfy `required_order`.
   - Materialize, set `cand_scan->preserve_order = true` BEFORE `AnnotateNodeCost` (`cand_props_lp = (enclosing_filter == nullptr) ? LookupLogicalProps(get, lctx) : (residual == nullptr ? LookupLogicalProps(*enclosing_filter, lctx) : nullptr)`), compute `ComputeEffectiveOrderedCost(..., /*satisfies=*/true, enclosing_limit_rows, lctx)`, and accept iff `cand_cost < best_cost`.

#### C. `zero_output_cols` Propagation Discipline in `LowerLogicalNode`
- Signature: `LowerLogicalNode(const LogicalPlanNode& logical, const OrderSpec& required_order, std::optional<double> enclosing_limit_rows, const LowerContext& lctx, bool zero_output_cols = false)`.
- Set `zero_output_cols = true` **ONLY** in:
  - `LogicalAggregate` (`OptimizeAggregateNode`): when `agg.group_by.empty()` and NO `BoundAggExpr` in `agg.aggregates` (nor `filter_expr` / `order_by`) references any binding of `agg.children[0]` (e.g., `SELECT COUNT(*) FROM t WHERE ...`!).
  - `LogicalProjection`: compute `child_zero_cols` purely from whether `proj.expressions` references ZERO bindings in `proj.children[0]->bindings` (NEVER blindly forward incoming `zero_output_cols`, since `PhysicalProjectionNode` still evaluates `proj.expressions`!).
- Propagate `zero_output_cols` ONLY through pure row-count-preserving wrappers that do NOT evaluate child columns:
  - `LogicalLimit`: propagate `zero_output_cols` **ONLY** on the plain non-fused `LowerSingleChild(lim, ...)` path; on the `TopN` / `fused_sort` / `strip_proj` path, ALWAYS pass `zero_output_cols = false` to `fused_sort->children[0]` (preventing OOB slot crashes on `SELECT COUNT(*) FROM (SELECT * FROM t ORDER BY a LIMIT 10) sub`!).
  - `LogicalSubquery`, `LogicalCteAnchor` (consumer side only).
- Reset `zero_output_cols = false` on ALL other operators (`FILTER` passes `zero_output_cols` directly into `LowerGetLeaf` when `child == GET`, and resets to `false` for non-`GET` children!).
- **Slot Safety Proof**: `LowerGetLeaf` defensively shrinks `scan_proj_cols`/`schema` to `{}` ONLY when `zero_output_cols && required_order.Empty() && residual == nullptr`, guaranteeing zero expressions (and zero sort keys!) above the scan ever index into the scan's slots!

---

### 3.3 Unified 5-Way Join Search & Native Physical Runtime Filter Costing (`physical_join_lowering.cpp`)

#### A. Native Physical Runtime Filter Savings (`runtime_filter_pushdown.cpp` & `physical_optimizer_internal.hpp`)
Expose one clean helper in `physical_optimizer_internal.hpp` implemented in `runtime_filter_pushdown.cpp`:

```cpp
// Estimates expected Runtime Filter Bloom/MinMax pruning savings for a
// candidate `PhysicalHashJoinNode` orientation (`build_node` -> `probe_node`).
// Reuses `TraceProbeColumnToScans` so multi-hop star/snowflake joins receive
// exact target scan costs without any `LogicalJoin::order_hint` smuggling.
[[nodiscard]] double EstimatePhysicalHashJoinRfSavings(
    JoinType phys_join_type, bool spilled, const PhysicalPlanNode& build_node,
    const PhysicalPlanNode& probe_node,
    const std::vector<std::unique_ptr<BoundExpr>>& build_keys,
    const std::vector<std::unique_ptr<BoundExpr>>& probe_keys,
    const std::vector<bool>& null_safe_keys,
    const std::vector<std::unique_ptr<PhysicalExpr>>& phys_probe_keys,
    const LogicalColumnStatMap& combined_stats, const OptimizerContext& ctx);
```

- Exact rules (100% aligned with `AttachRuntimeFiltersRec` in `runtime_filter_pushdown.cpp` and `EstimateRuntimeFilterBenefit` in `join_order.cpp`):
  1. Active iff `ctx.config.toggles.enable_runtime_filter && ctx.config.toggles.enable_hashjoin && !spilled`.
  2. Eligible physical join types (`children[0] = Build`, `children[1] = Probe`):
     - `phys_join_type == JoinType::INNER || phys_join_type == JoinType::SEMI || phys_join_type == JoinType::LEFT`
     - *(Note: for logical `RIGHT JOIN` with right = Build, `FlipOuterJoinType(RIGHT) == LEFT`, so `phys_join_type == LEFT` automatically enables RF pruning on the left probe side!)*
  3. Bloom saturation & min-probe-rows gates:
     - `build_node.estimated_rows > 0.0 && probe_node.estimated_rows >= 256.0`
     - `max_bloom_bytes = clamp(work_mem / 4, 64 KiB, 2 MiB)`; require `build_node.estimated_rows <= max_bloom_bytes * 4.0` (`max_bloom_bits / 2.0`).
  4. For each equi-key `i` where `!null_safe_keys[i]`, same non-null type, non-volatile, and `phys_probe_keys[i]->kind == PhysicalExprKind::COLUMN_REF`:
     - Trace `TraceProbeColumnToScans(&probe_node, p_col_idx, expected_type, &targets)` (read-only trace).
     - **Filter targets via `ShouldSkipRuntimeFilterForTarget(t.scan_node, build_node.estimated_rows)`** (matching `AttachRuntimeFiltersRec` at `runtime_filter_pushdown.cpp:608–617` so small point-lookup scans or `< 256`-row leaves never receive phantom RF credit!), skipping key `i` if no eligible targets remain.
     - Sum `target_scan_cost` across surviving unique `targets` (using each target scan's `estimated_cost`).
     - Compute `build_ndv` / `probe_ndv` from `combined_stats` (same `EstimateExprDistinctCount` formula as `join_order.cpp:605–618`).
     - `rf_sel = clamp(build_ndv / max(1.0, probe_ndv), 0.05, 1.0)`; if `rf_sel < 0.85`:
       - `cand_savings = (target_scan_cost + probe_node.estimated_rows * params.hash_probe_row_cost) * (1.0 - rf_sel) * 0.5`.
     - Return maximum `cand_savings` across equi-keys.

- In `LowerJoinNode` (`physical_join_lowering.cpp`):
  - Evaluate **both** legal `HashJoin` build orientations (`left_is_build = true` and `left_is_build = false`, respecting `is_right_build_pinned` for `SEMI`/`ANTI`/`MARK`/`SINGLE`):
    - For each orientation: compute `EstimateHashJoinStepCost(..., forced_left_is_build, ...)` -> `step_est`, `spilled`; compute `rf_savings = EstimatePhysicalHashJoinRfSavings(...)`; compute `eff = max(0.01, effective_join_cost(step_est, false, probe_par) - rf_savings)`.
    - Pick the strictly cheaper orientation (tie-breaking on `left_rows <= right_rows`, matching `EstimateHashJoinStepCost`!).
  - Notice: if `RIGHT JOIN` (or `INNER JOIN`) gets large RF savings by building on the small selective side, `LowerJoinNode` automatically chooses that build orientation and credits `rf_savings` against `MergeJoin` / `INLJ` / `RangeJoin` — **zero `PREFER_HASH_WITH_RF` hint needed!**

#### B. Candidate 5 — Full `INLJ` Lowering Inside `LowerJoinNode`
- Eligibility (exact match to `index_selection.cpp:1798–1806`):
  - `inlj_allowed = toggles.enable_inlj && toggles.enable_nestloop && toggles.enable_indexscan`
  - `allow_lr = inlj_allowed && (jt == INNER || jt == LEFT || jt == SEMI || jt == ANTI)`
  - `allow_rl = inlj_allowed && (jt == INNER || jt == RIGHT)`
  - Check `TrySnapshotInljInner(*join.children[1])` (for `allow_lr`) and `TrySnapshotInljInner(*join.children[0])` (for `allow_rl`) BEFORE/ALONGSIDE baseline lowering.
- **Note on Pure Non-Equi Joins (`!has_equi`)**:
  - Previously, `LowerJoinNode` returned early with `PhysicalNestedLoopJoinNode` (or eagerly moved `left_base`/`right_base` into `BuildPhysicalRangeJoinNode`) at `L534–608` whenever `logical_left_keys.empty()`.
  - **CRITICAL TRAP AVOIDED**: `INLJ` CAN handle non-equi index range lookups (e.g., `JOIN r ON r.k > l.x AND r.k < l.y`) even when `logical_left_keys.empty()`!
  - Therefore, in the `!has_equi` path of `LowerJoinNode`, evaluate `INLJ`, `RangeJoin`, and `NLJ` (with `!toggles.enable_nestloop ? cost_params.disable_cost : 0.0`) on `effective_join_cost + seqscan_penalty` BEFORE moving `left_base`/`right_base` into the winning node!
- For each eligible direction `(outer_idx, inner_snap, eff_jt, output_outer_first)`:
  - `needed_inner_cols`: empty `{}` for `SEMI`/`ANTI`, else `{inner_snap.projected_col_indices...}` (already pruned by `PruneColumnsInPlan`!).
  - `outer_req = MapRequiredOrderThroughInljOuter(required_order, join.children[outer_idx]->bindings)`.
  - `outer_limit = (eff_jt == JoinType::LEFT) ? enclosing_limit_rows : std::nullopt`.
  - Evaluate baseline outer (`outer_base = (outer_idx == 0) ? left_base : right_base`):
    - Call `BuildBestInljCandidate(eff_jt, output_outer_first, outer_base_est, outer_bindings, inner_snap, join.condition.get(), needed_inner_cols, lctx.opt_ctx, logical_out_rows)`.
    - Compute `inlj_props = PropagateInljProperties(outer_base.props, eff_jt)`.
    - Compute `satisfies = required_order.Empty() || OrderSatisfies(inlj_props, required_order)`.
    - Compute `eff_cost = effective_join_cost(CostEstimate{logical_out_rows, cand->estimated_cost, outer_base.node->estimated_startup_cost}, satisfies, /*par=*/false) + outer_seqscan_penalty`.
  - Mirror `MergeJoin`'s `force_probe` rule (`physical_join_lowering.cpp:961–966`):
    - `const bool force_probe_outer = !toggles.enable_seqscan && toggles.enable_indexscan && CountPhysicalSeqScans(outer_base.node.get()) > 0;`
    - If `!outer_req.Empty() && ((!required_order.Empty() && !satisfies) || force_probe_outer)` and `can_probe_ordered_child(*join.children[outer_idx])`:
      - Probe `LowerLogicalNode(*join.children[outer_idx], outer_req, outer_limit, lctx)`.
      - If `OrderSatisfies(probed_props, outer_req)`, re-price `BuildBestInljCandidate` with `probed_outer_est` and keep whichever `(baseline vs probed)` has lower `eff_cost`!
- **Global 5-Way Winner Selection**:
  - `enum class JoinWinner { HASH, MERGE, NLJ, RANGE, INLJ };`
  - All enabled candidates compete strictly by lowest `eff_cost` in BOTH `enable_hashjoin == true` and `enable_hashjoin == false` branches (including guarding `RANGE` against `inlj_state`: `(!inlj_state.has_value() || range_eff_cost < inlj_state->eff_cost)`!).
  - **CRITICAL PARALLEL-ORDER GUARD (`MarkSubtreePreserveOrder`)**:
    - Add `case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: cur = cur->children.empty() ? nullptr : cur->children[0].get(); break;` to `MarkSubtreePreserveOrder` (`physical_optimizer.cpp:496–521`).
    - When `INLJ` wins and `!required_order.Empty() && inlj_state->satisfies`, ALWAYS call `MarkSubtreePreserveOrder(outer_phys.get())` so an `outer_base` originally lowered with `OrderSpec{}` (`preserve_order = false`) never runs parallel and scrambles output order when an enclosing `Sort` is eliminated!
  - When `INLJ` wins:
    - Lower `inner_spec` against `outer_slots` (using `LowerIndexScanSpec`), choose `final_inner_proj_cols` / `final_inner_schema` (empty ONLY when `(eff_jt == SEMI || eff_jt == ANTI) && cand->inner_residual_filter == nullptr && cand->residual_condition == nullptr`, matching `column_pruning.cpp` zero-column semi/anti covering!), recompute `inner_spec.is_covering`, construct `inner_bindings` as `{ColumnBinding{snap.table_index, c} for c in final_inner_proj_cols}` to build `inner_slots` and `outer_inner_bindings`, create `PhysicalIndexScanNode`, call `AnnotateInljInnerScanCost`, lower `inner_residual_filter` / `residual_condition`, snapshot `AdaptiveJoinCostSpec`, build `PhysicalIndexNestedLoopJoinNode`, call `AnnotateNodeCost(inlj_node, lctx, LookupLogicalProps(join, lctx))`, and return `LoweredPlan{inlj_node, inlj_props}`!
- Delete `TrySelectInljForJoin` and `EstimateJoinBaselineForInlj` from `src/optimizer/inlj_selection.cpp` (retaining `TrySnapshotInljInner`, `BuildBestInljCandidate`, and `EstimateBestInljJoinCost` for `join_order.cpp`).

---

### 3.4 Unified `Index-Only MIN/MAX`, CTE Physical Preview & Bounded Probe Memo

1. **Simplify `TryOptimizeIndexMinMax` (`src/optimizer/physical_ordered_agg.cpp:242–530`)**:
   - Delete `LogicalPlanKind::INDEX_SCAN` unwrapping (`L356, L378–386`) and the entire ~120-line absorbed single-range predicate reconstruction block (`L424–525`)!
   - Unwrap strictly `Subquery` / `Projection` / `Filter` -> `LogicalGet`. Every predicate is intact on `LogicalFilter` directly!
2. **Simplify `OptimizeCteRecursive` (`src/optimizer/cte_cost_optimizer.cpp:957–1005`)**:
   - Delete `mat_clone`, `inline_preview_clone`, and both `SelectIndexesInPlan` calls!
   - Run non-destructive physical preview directly:
     ```cpp
     OptimizerContext preview_ctx = ctx;
     preview_ctx.cte_props = local_ctes;
     preview_ctx.logical_props = nullptr;
     preview_ctx.stats = nullptr;

     auto mat_phys_res = PhysicalOptimizer::Optimize(anchor, preview_ctx);
     if (!mat_phys_res.ok() || mat_phys_res.value() == nullptr) {
       return node;
     }
     const double cost_mat =
         mat_phys_res.value()->estimated_cost +
         prod_props.estimated_rows * kCteMaterializeWriteCostPerRow;

     LogicalPlanCloner inline_cloner(anchor.cte_id, anchor.children[0].get());
     auto inlined_trial = inline_cloner.Clone(*anchor.children[1]);
     if (inlined_trial == nullptr) {
       return node;
     }
     inlined_trial = NormalizeInlinedSubtree(std::move(inlined_trial), preview_ctx);
     if (inlined_trial == nullptr) {
       return node;
     }
     auto inline_phys_res =
         PhysicalOptimizer::Optimize(*inlined_trial, preview_ctx);
     if (!inline_phys_res.ok() || inline_phys_res.value() == nullptr) {
       return node;
     }
     const double cost_inline = inline_phys_res.value()->estimated_cost;
     ```
   - Notice: `cte_cost_optimizer.cpp` now prices BOTH materialized and inlined trials through the **exact same unified `PhysicalOptimizer`** (reflecting single/multi-index scans, INLJ, MergeJoin, RangeJoin, StreamAgg, TopN, and `COLUMNAR_PAX`!), with **zero** wasted cloning!
3. **Lightweight `FailedOrderProbeCache` & Exact `multi_index_scans_selected` (`physical_lowering_helpers.hpp`, `physical_optimizer.cpp`)**:
   - Add an optional `ankerl::unordered_dense::set<OrderProbeKey, OrderProbeKeyHash>* failed_order_probes` on `LowerContext`, keyed precisely on `{const LogicalPlanNode* node, OrderSpec required_order /* keys + strict_prefix_count */, double limit_sentinel /* enclosing_limit_rows.value_or(-1.0) */}`, initialized once in `PhysicalOptimizer::Optimize`.
   - Whenever a probed ordered call `LowerLogicalNode(child, req, limit, lctx)` returns a plan that does NOT satisfy `req`, record `{&child, req, limit.value_or(-1.0)}` in `failed_order_probes` so subsequent sibling candidates (`MergeJoin`, `INLJ`, `StreamAgg`, `SortedDistinct`) skip redundant failing subtree probes in O(1) without burning `merge_explore_budget`!
   - At the end of `PhysicalOptimizer::Optimize`, if `ctx.stats != nullptr`, count `PhysicalPlanKind::MULTI_INDEX_SCAN` nodes in the final winning `root` tree and add to `ctx.stats->multi_index_scans_selected`.

---

### 3.5 Compile-Firewall & Pure-Logical-IR Hygiene Rule `2z` (`scripts/check_layer_deps.py`)

Add **Rule `2z`** to `scripts/check_layer_deps.py`:
1. **Zero physical scan/join kinds or physical hint fields in `src/`**:
   - Zero non-comment occurrences of `\b(?:LogicalIndexScan|LogicalMultiIndexScan|LogicalIndexNestedLoopJoin|JoinOrderHint|prefer_pk_order|order_hint|order_hint_credit)\b` across ALL `.hpp`/`.cpp` files under `src/`!
   - Zero non-comment occurrences of `LogicalPlanKind::(?:INDEX_SCAN|MULTI_INDEX_SCAN|INDEX_NESTED_LOOP_JOIN)\b` across ALL files under `src/`.
2. **Zero retired Stage 3 physical-rewrite passes in `src/`**:
   - Zero non-comment occurrences of `\b(?:SelectIndexesInPlan|FinalizeCoveringFlags|TrySelectInljForJoin)\b` across `src/optimizer/`.

---

## 4. Verification & Test Migration Plan

1. **Test Migrations (Pure Logical IR Alignment)**:
   - `tests/unit/optimizer_rewrites_test.cpp`: remove redundant `INDEX_SCAN` checks at `L492, L563` (`FILTER == nullptr` proves no pushdown), simplify `L524, L784` to `FILTER != nullptr`, and migrate `L689, L735, L876` to assert `PhysicalPlanKind::INDEX_SCAN` on `Planner::CreatePhysicalPlan(*opt, ctx)`.
   - `tests/unit/optimizer_context_rewrite_loop_test.cpp`: update the 3 `LogicalPlanKind::INDEX_SCAN` checks to assert `PhysicalPlanKind::INDEX_SCAN` on `Planner::CreatePhysicalPlan(*opt, ctx)` and remove `INDEX_NESTED_LOOP_JOIN` from `LogicalPlanHasJoinType`.
   - `tests/unit/constraint_rewrites_test.cpp` & `tests/unit/eager_agg_partitioned_topn_test.cpp`: remove dead `INDEX_SCAN`/`INDEX_NESTED_LOOP_JOIN` enum references.
   - `tests/unit/oltp_fast_path_test.cpp`: remove the 4 obsolete `LogicalIndexScan` lines (the immediately following `PhysicalIndexScanNode` test lines already verify `PhysicalSubtreeHasParallelSource`).
   - `tests/unit/logical_properties_test.cpp`: migrate the 2 direct `LogicalIndexScan`/`LogicalIndexNestedLoopJoin` tests to pure `LogicalFilter(LogicalGet)` / `LogicalJoin` + `CreatePhysicalPlan` verification.
2. **New Wave 5c Regression Unit Tests** (`tests/unit/physical_opt_stream_agg_test.cpp` or `tests/unit/dphyp_pareto_join_order_test.cpp`):
   - Verify `Optimizer::Optimize` emits strictly pure logical nodes (zero `INDEX_SCAN`/`MULTI_INDEX_SCAN`/`INDEX_NESTED_LOOP_JOIN`) even on point-lookup, `IN`-list, `OR` multi-index, `INLJ`, and star-join queries, while `PhysicalOptimizer::Optimize` selects the exact optimal `PhysicalIndexScanNode` / `PhysicalMultiIndexScanNode` (including `COUNT(*)` 0-col projection) / `PhysicalIndexNestedLoopJoinNode` (including non-equi range INLJ and order-preserving `LEFT` INLJ) / RF-aware `PhysicalHashJoinNode` (including `CreatePhysicalPlan` called directly without `OptimizeLogicalPlan`!).
   - Verify `COLUMNAR_PAX` table with narrow projection (`SELECT a FROM wide_col WHERE b > 10`) naturally gets pruned `projected_col_indices` before `LowerGetLeaf` compares columnar `SeqScan` vs secondary `IndexScan`.
3. **4 Sequential Final Verification Gates** (strictly after final code edit):
   - **Gate 1**: `python3 scripts/check_layer_deps.py` (Rules `2a`–`2z` PASS, 0 SCCs).
   - **Gate 2**: `cmake --build --preset default -j8` (`0` warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - **Gate 3**: `cmake --build --preset asan-ubsan -j8` (`0` warnings) + `ctest --preset asan-ubsan -L "frontend_opt|engine_unit" --output-on-failure -j4` (0 ASan/UBSan errors, 0 leaks).
   - **Gate 4**: `cmake --build --preset tsan -j8` (`0` warnings) + `ctest --preset tsan -L "frontend_opt|execution" --output-on-failure -j4` (0 data races).

---

## 5. Verification Summary

- **Implementation Commits** (`main`):
  - `e6030ff`: `feat(optimizer): add pure filter index evaluator, native RF savings, and order probe cache`
  - `63505e3`: `feat(optimizer): unify leaf access-path and five-way join search in PhysicalOptimizer`
  - `ec2fd08`: `refactor(optimizer): switch Optimizer and DPhyp to pure logical output`
  - `c81743f`: `refactor(planner): remove physical scan/join kinds and hints from LogicalPlanNode`
  - `a1295a8`: `chore(scripts): enforce pure logical IR and retired physical pass firewall in Rule 2z`
  - `462907a`: `fix(optimizer): harden limit RF costing, DP leaf cardinality, and probed stream order`
  - `9e2b1ed`: `fix(optimizer): preserve build-outer RF discount and derive unique-key filter max_one_row`
  - `356de10`: `test(e2e): align CBO join and PSP wide-range checks with unified physical optimizer`
- **Fresh Sequential Verification Gates (after final code edit)**:
  - **Gate 1 (`scripts/check_layer_deps.py`)**: PASS (`173` headers, `200` TUs, Rules `2a`–`2z` all OK, `0` module SCCs).
  - **Gate 2 (`default` build + full tests)**: `0` warnings across all `244` targets; `ctest --preset default -LE e2e -j4` **907/907 PASS** (`unit 617`, `integration 270`, `slt 20`); `ctest --preset default -L e2e` **1/1 (`100/100` pytest) PASS**.
  - **Gate 3 (`asan-ubsan`)**: `0` warnings across all `244` targets; `ctest --preset asan-ubsan -L "frontend_opt|engine_unit" -j4` **268/268 PASS** (`0` ASan/UBSan errors, `0` leaks).
  - **Gate 4 (`tsan`)**: `0` warnings across all `244` targets; `ctest --preset tsan -L "frontend_opt|execution" -j4` **148/148 PASS** (`0` data races).
