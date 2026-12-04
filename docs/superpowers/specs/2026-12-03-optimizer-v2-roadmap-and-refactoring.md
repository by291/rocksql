# RockSQL Optimizer v2 Architecture Evolution, Targeted Refactoring & Phased Roadmap (Ledger)

- **Date**: 2026-12-03
- **Status**: Living Roadmap (Phase 4 Master Ledger — broken down per sub-phase into dedicated English Specs & Plans and checked off incrementally)
- **Baseline**: Phases 1–3 complete — position-independent `ColumnBinding`, 8-pass logical optimizer pipeline ([optimizer.cpp](file:///Users/by291/devel/cpp/rocksql/src/optimizer/optimizer.cpp)), Neumann-Kemper general subquery decorrelation, MCV + equi-depth histograms & `AUTO-ANALYZE`, Selinger subset DP (`n <= 8`) + greedy join reordering, multi-range / prefix-`LIKE` / covering / backward index scans & `INLJ`, `PhysicalProperties` sort elimination & `MergeJoin`/`TopN`, Prepared Plan Cache, and Morsel-Driven parallelism with Runtime Filter pushdown.
- **Core Architectural Choice (for B2)**: **Path 2 — Iterative RBO Rewrite Group + `LogicalProperties` + DPhyp Hypergraph DP + Dedicated Physical Optimization Stage (PostgreSQL / DuckDB / Umbra architecture)** rather than a full Cascades/Memo engine.
  - **Rationale**: RockSQL is a single-node multi-core LSM database with no distributed Shuffle/Partitioning property dimension. Path 2 reuses 100% of existing `ColumnBinding`, `LogicalPlanNode`, `SelectivityEstimator`, and `PhysicalProperties` investments with low compilation latency, predictable plans, and manageable debugging, while establishing clean abstractions (`OptimizerContext` + `LogicalProperties`) that keep future evolution open.

---

## 1. Four Structural Bottlenecks & Targeted Refactoring Points (B1–B4)

The core IR (`ColumnBinding` + strict acyclic layering) is sound and does not need a rewrite, but four structural bottlenecks must be resolved incrementally:

| ID | Bottleneck | Current Code | Core Issue | Targeted Refactor | Target Phase |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | **Rigid 1-shot 8-pass pipeline & bare parameters** | `src/optimizer/optimizer.cpp`<br>`src/optimizer/equivalence_class.cpp` | Cross-pass phase-ordering interactions (e.g., decorrelation / EC / pushdown unlocking outer-join simplification) rely on local callbacks; passes accept bare `(catalog, snapshot_read_ts)` with no unified context for GUCs/cost weights | Introduce **`OptimizerContext`** (`Catalog`, `snapshot_read_ts`, `work_mem`, parallelism, `CostParameters`, `enable_*` toggles, CTE metadata) and a **bounded fixed-point Rewrite Group** | Phase 4.1a |
| **B2** | **Split logical vs physical search** | `src/optimizer/join_order.cpp`<br>`src/optimizer/index_selection.cpp`<br>`src/planner/physical_planner.cpp` | Join ordering runs before index selection, only handles `INNER`/`CROSS` regions, and keeps 1 plan per subset (dropping Interesting Orders); `MergeJoin`/ordered-scan exploration lives inside 2900-line `physical_planner.cpp` (`merge_explore_budget = 16`); Runtime Filters attach blindly post-facto | 1. Extract physical search into `src/optimizer/physical_optimizer.*` so `physical_planner.cpp` returns to pure `ColumnBinding -> slot_idx` lowering.<br>2. Upgrade `join_order.cpp` to **DPhyp hypergraph DP** (reordering across Outer/Semi/Anti with `(subset, order)` Pareto frontiers competing Base Access Paths + `HashJoin`/`MergeJoin`/`INLJ`) | Phase 4.4a / 4.4b |
| **B3** | **Missing first-class `LogicalProperties` derivation & cache** | `src/optimizer/cost_model.cpp`<br>`src/optimizer/physical_properties.hpp` | `EstimateLogicalPlan` / `ResolveLogicalColumnStatMap` re-traverse subtrees exponentially; `CTE_SCAN` hardcodes `100.0` rows and drops producer stats (severely hurting decorrelated `__decorr_outer` CTEs); no unified `unique_keys` / `non_null` / `functional_dependencies` | Add **`LogicalProperties` derivation & scoped cache** unifying `estimated_rows`, `LogicalColumnStatMap` (bridging `CTE_ANCHOR -> CTE_SCAN`), `unique_keys`, `non_null_bindings`, and `functional_dependencies` | Phase 4.1b |
| **B4** | **Single-scalar cost model & no runtime feedback** | `src/optimizer/cost_model.hpp`<br>`src/planner/physical_plan.hpp`<br>`src/execution/pipeline.cpp` | Scalar heuristic weights ignore row width, RocksDB LSM I/O, `work_mem` spill cliffs, and DOP scaling; physical plans are static at execution time | Parameterize cost model with `CostParameters`, row width, spill penalties, and DOP speedups; later add lightweight stage-boundary AQE hooks in `PipelineExecutor` | Phase 4.1a / 4.3b / 4.5b |

---

## 2. Master Capability Checklist

### 1. Optimizer Infrastructure & Context
- [x] `OptimizerContext` & `CostParameters` (`work_mem`, `max_parallel_workers`, cost weights, `enable_hashjoin`/`enable_mergejoin`/`enable_indexscan`/`enable_inlj`/`enable_seqscan`/`enable_nestloop`/`enable_runtime_filter` GUCs)
- [x] Bounded fixed-point Rewrite Group loop (replacing static 1-shot pass array)
- [x] `LogicalProperties` derivation & cache (`estimated_rows`, column stats, `CTE_ANCHOR -> CTE_SCAN` stats/constraint propagation, `unique_keys`, `non_null_bindings`, `functional_dependencies`)

### 2. Logical Rewrites & Semantic Optimization (RBO)
- [x] Cross-`LogicalAggregate` predicate pushdown (`HAVING`/outer filters referencing only the intersection of all `GROUPING SETS`)
- [x] Cross-`UNION` / `SET_OP` and single-consumer `CTE` predicate pushdown
- [x] Equivalence-class range/inequality propagation (`a = b AND a >= C => b >= C`)
- [x] `OR` common-factor extraction (CNF Factoring)
- [x] Large `IN (...)` list rewrite to `Hash Semi Join (Values)` (beyond `kMaxIndexOrBranches = 1024`)
- [x] Redundant `LEFT JOIN` elimination (right PK/Unique + zero right-column references)
- [x] Redundant `INNER JOIN` elimination (validated `FK + NOT NULL` + zero parent non-key references)
- [x] Redundant `DISTINCT` elimination & `GROUP BY` functional-dependency key pruning (using `unique_keys` & FDs)
- [x] `CHECK`-constraint contradiction pruning
- [x] Eager Aggregation (partial aggregate pushdown below joins)
- [x] Window Top-N rewrite (`ROW_NUMBER() / RANK() OVER (PARTITION BY ... ORDER BY ...) <= N` -> `Partitioned Top-N`)
- [x] Cost-based CTE materialization vs inlining
- [ ] Expression-level optimizations (expression CSE, sargable arithmetic/temporal rewrites)

### 3. Statistics & Cardinality Estimation (CBO Core)
- [x] Multi-column extended statistics (`CREATE STATISTICS` / auto-collection: `ndistinct`, functional `dependencies`, multi-column `mcv`)
- [x] `SelectivityEstimator` extended-stats integration & exponential backoff for correlated predicates/joins/`GROUP BY`
- [x] `FOREIGN KEY -> PRIMARY KEY` referential-integrity join cardinality estimation
- [x] `CTE_SCAN` / `SET_OP` / `TABLE_FUNC` cardinality & stat propagation calibration (eliminating hardcoded `100.0` / `10.0`)

### 4. Hypergraph Join Ordering & Physical Optimization
- [x] Dedicated physical optimization pass (`src/optimizer/physical_optimizer.{hpp,cpp}`), decoupling search from `physical_planner.cpp`
- [x] **DPhyp** hypergraph join reordering with conflict rules (TES/SES) across `INNER`/`LEFT`/`RIGHT`/`SEMI`/`ANTI`
- [x] Exact DP scaling to 15–20 tables on sparse graphs + graceful fallback (GOO + Linearized DP / local search)
- [x] Property-Aware DP: `(subset, interesting_order)` Pareto frontiers competing Base Access Paths (`SeqScan`/`IndexScan`/ordered scans) + `HashJoin`/`MergeJoin`/`INLJ`
- [x] Expected Runtime Filter pruning benefit factored into Join order and Build/Probe costing

### 5. Physical Operators, Access Paths, Cost Model & AQE
- [x] `PhysicalStreamAggNode` (streaming ordered aggregation) & sorted `DISTINCT`
- [x] `Index-Only MIN/MAX` single-seek optimization
- [x] Multi-index access paths (Bitmap Index Intersection / Union)
- [ ] Partial Index / Expression Index / `INCLUDE` covering index matching (aligned with Catalog extensions)
- [x] Refined cost model: row width + RocksDB LSM (Point-Get vs Range Seek vs table lookup) + `work_mem` spill cliff + DOP speedup
- [x] Lightweight AQE (stage-boundary actual-row feedback in `PipelineExecutor`: empty-build short-circuit, adaptive `INLJ -> HashJoin`, Build/Probe swap, dynamic DOP)
- [x] Parameter-Sensitive Plan Cache (PSP: per-bucket cached plans for skewed MCV/range parameters)

---

## 3. Phased Delivery Roadmap (Phase 4.1 – 4.5)

Each sub-phase is a self-contained engineering milestone with its own English spec in `docs/superpowers/specs/` and implementation plan in `docs/superpowers/plans/`.

### Phase 4.1: Optimizer Foundation Hardening (Resolves B1, B3, B4-a)
- **4.1a `OptimizerContext`, `CostParameters` & Iterative Rewrite Group**
  - **Modules**: `src/optimizer/optimizer_context.hpp`, `src/optimizer/optimizer.{hpp,cpp}`, `src/optimizer/cost_model.{hpp,cpp}`, `src/planner/physical_planner.cpp`, `src/server/session*.cpp`
  - **Deliverables**: Unified `OptimizerContext` (`CostParameters`, `OptimizerToggles`, `OptimizerConfig`, `OptimizerStats`), PostgreSQL-compatible planner GUCs with Plan Cache invalidation, and 4-stage pipeline with bounded fixed-point rewrite loop.
- **4.1b `LogicalProperties` Derivation Cache & CTE Stats/Constraint Propagation**
  - **Modules**: `src/optimizer/logical_properties.{hpp,cpp}` (new), `src/optimizer/cost_model.{hpp,cpp}`, `src/optimizer/join_order.cpp`, `src/optimizer/index_selection.cpp`, `src/planner/physical_planner.cpp`
  - **Deliverables**: Memoized `LogicalProperties` (`estimated_rows`, `known_empty`, `max_one_row`, `column_stats`, `unique_keys`, `non_null_bindings`, `functional_dependencies`), end-to-end `CTE_ANCHOR -> CTE_SCAN` and `RECURSIVE_UNION -> WORK_TABLE_SCAN` propagation, and O(N) cached `CostModel` evaluation.

### Phase 4.2: Semantic Logical Rewrites & Cross-Boundary Pushdown
- **4.2a Cross-Boundary Predicate Pushdown & Expression Normalization** (depends on 4.1a)
  - Cross-`Aggregate` pushdown (grouping-set intersection), `UNION`/`SET_OP`/single-consumer CTE pushdown, EC range/inequality propagation, `OR` CNF factoring, large `IN (...)` -> `Hash Semi Join (Values)`.
- **4.2b Constraint-Driven Semantic Optimization** (depends on 4.1b)
  - Redundant `LEFT JOIN` elimination, `FK + NOT NULL` redundant `INNER JOIN` elimination, redundant `DISTINCT` elimination, `GROUP BY` FD pruning, `CHECK`-constraint contradiction pruning.

### Phase 4.3: High-Precision Cardinality Estimation & Refined Cost Model (Resolves B4-b)
- **4.3a Extended Multi-Column Statistics** (independent; can interleave with 4.2)
  - `CREATE/DROP STATISTICS` (`ndistinct`, `dependencies`, `mcv`), reservoir-sample collection in `ANALYZE`/`AUTO-ANALYZE`, exponential-backoff selectivity fallback.
- **4.3b FK-PK Cardinality & Storage/Memory/Parallel-Aware Cost Model** (depends on 4.1a, 4.1b, 4.3a)
  - Referential-integrity FK-PK join cardinality, row-width & RocksDB LSM weights, `work_mem` spill cliffs, DOP & `Combine` speedup modeling.

### Phase 4.4: Hypergraph Join Ordering & Physical Optimization Decoupling (Resolves B2)
- **4.4a Dedicated Physical Optimizer + `StreamAgg` / `Index MIN/MAX`** (depends on 4.1a, 4.1b)
  - `PhysicalStreamAggNode`, `Index-Only MIN/MAX` seek rewrite, extract physical exploration from `physical_planner.cpp` into `src/optimizer/physical_optimizer.{hpp,cpp}`.
- **4.4b DPhyp Hypergraph Join Reordering & Property-Aware DP** (depends on 4.1b, 4.3b, 4.4a)
  - Join Hypergraph + TES/SES conflict rules across Outer/Semi/Anti, DPhyp enumeration (15–20 tables + GOO/Linearized fallback), `(subset, interesting_order)` Pareto frontiers competing Base Access Paths + `HashJoin`/`MergeJoin`/`INLJ` + Runtime Filter benefit.

### Phase 4.5: Advanced Analytical Rewrites & Runtime Feedback Loop (Resolves B4-c)
- **4.5a Eager Aggregation, Partitioned Top-N, Cost-Based CTE & Multi-Index Paths** (depends on 4.1b, 4.4a, 4.4b)
- **4.5b Lightweight Stage-Boundary AQE & Parameter-Sensitive Plan Cache (PSP)** (depends on 4.3b, 4.4b)

---

## 4. Dependency Graph

```mermaid
flowchart TD
    P41a["4.1a OptimizerContext + CostParams + Rewrite Loop (B1/B4-a)"]
    P41b["4.1b LogicalProperties + CTE Stats/Constraints (B3)"]
    P42a["4.2a Cross-Boundary Pushdown + EC Ranges + OR/IN"]
    P42b["4.2b Constraint Rewrites (Join/Distinct/GroupBy/Check)"]
    P43a["4.3a Extended Multi-Column Statistics"]
    P43b["4.3b FK-PK Cardinality + Width/Spill/DOP Cost Model (B4-b)"]
    P44a["4.4a PhysicalOptimizer Extraction + StreamAgg + Index MIN/MAX (B2-a)"]
    P44b["4.4b DPhyp Hypergraph DP + Property-Aware Search (B2-b)"]
    P45a["4.5a Eager Agg + Partitioned TopN + Cost CTE + Multi-Index"]
    P45b["4.5b Lightweight AQE + Parameter-Sensitive Plan Cache (B4-c)"]

    P41a --> P41b
    P41a --> P42a
    P41b --> P42b
    P41b --> P43b
    P43a --> P43b
    P41a --> P44a
    P41b --> P44a
    P43b --> P44b
    P44a --> P44b
    P44b --> P45a
    P43b --> P45b
    P44b --> P45b
```

---

## 5. Progress Ledger

| Phase | Milestone | Bottleneck | Status | Spec / Plan | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **4.1a** | `OptimizerContext`, `CostParameters` & Iterative Rewrite Group | B1, B4-a | `[x]` Done | [Spec](2026-12-03-p4-1a-optimizer-context-and-rewrite-loop-design.md) / [Plan](../plans/2026-12-03-p4-1a-optimizer-context-and-rewrite-loop.md) | Shipped & verified (`a3f95c9`..`5e57caa`, 613+77 tests) |
| **4.1b** | `LogicalProperties` Derivation Cache & CTE Stats/Constraint Propagation | B3 | `[x]` Done | [Spec](2026-12-04-p4-1b-logical-properties-and-cte-propagation-design.md) / [Plan](../plans/2026-12-04-p4-1b-logical-properties-and-cte-propagation.md) | Shipped (`4eb7c3e`..`b028ca0`; passed independent `pro` Builder Check & Code Review) |
| **4.2a** | Cross-Boundary Predicate Pushdown, EC Ranges & `OR`/`IN` Rewrites | — | `[x]` Done | [Spec](2026-12-04-p4-2a-cross-boundary-pushdown-and-rewrites-design.md) / [Plan](../plans/2026-12-04-p4-2a-cross-boundary-pushdown-and-rewrites.md) | Shipped (`547a6f0`..`af025d5` + review hardening; passed independent `pro` Builder Check & Code Review) |
| **4.2b** | Constraint-Driven Semantic Rewrites (Join / Distinct / GroupBy / Check) | — | `[x]` Done | [Spec](2026-12-04-p4-2b-constraint-driven-semantic-rewrites-design.md) / [Plan](../plans/2026-12-04-p4-2b-constraint-driven-semantic-rewrites.md) | Shipped (`a36256a`..`7a542d8` + review hardening; passed independent `pro` Builder Check & Code Review) |
| **4.3a** | Extended Multi-Column Statistics | — | `[x]` Done | [Spec](2026-12-04-p4-3a-extended-multi-column-statistics-design.md) / [Plan](../plans/2026-12-04-p4-3a-extended-multi-column-statistics.md) | Shipped (`e888d03`..HEAD + review hardening; passed independent `pro` Builder Check & Code Review) |
| **4.3b** | FK-PK Cardinality & Width / Spill / DOP Cost Model | B4-b | `[x]` Done | [Spec](2026-12-04-p4-3b-fk-pk-cardinality-and-refined-cost-model-design.md) / [Plan](../plans/2026-12-04-p4-3b-fk-pk-cardinality-and-refined-cost-model.md) | Shipped (`b7555db`..HEAD + review hardening; passed independent `pro` Builder Check & Code Review) |
| **4.4a** | Physical Optimizer Extraction + `StreamAgg` + `Index MIN/MAX` | B2-a | `[x]` Done | [Spec](2026-12-04-p4-4a-physical-optimizer-stream-agg-and-index-minmax-design.md) / [Plan](../plans/2026-12-04-p4-4a-physical-optimizer-stream-agg-and-index-minmax.md) | Shipped (`d2f72cb`..HEAD; passed independent `pro` Builder Check & Code Review) |
| **4.4b** | DPhyp Hypergraph Join Reordering & Property-Aware DP | B2-b | `[x]` Done | [design](2026-12-04-p4-4b-dphyp-hypergraph-and-property-aware-dp-design.md) / [plan](../plans/2026-12-04-p4-4b-dphyp-hypergraph-and-property-aware-dp.md) | `JoinHypergraph` + MN13 CD-C conflict rules, exact DPhyp (`<= 20` nodes) + GOO & Linearized DP fallback, `(subset, interesting_order)` multi-column Pareto frontier + Stage 3 alignment, and `TraceProbeColumnToScan`-aligned Runtime Filter benefit costing |
| **4.5a** | Eager Agg + Partitioned Top-N + Cost-Based CTE + Multi-Index Paths | — | `[x]` Done | [Spec](2026-12-04-p4-5a-eager-agg-partitioned-topn-cost-cte-multi-index-design.md) / [Plan](../plans/2026-12-04-p4-5a-eager-agg-partitioned-topn-cost-cte-multi-index.md) | 4 GUC toggles, CBO Eager Aggregation (`INNER`/`LEFT` + 128-bit `AVG`), spillable O(N log K) `PartitionedTopN` (`ROW_NUMBER`/`RANK`/`DENSE_RANK`), symmetric post-index CBO CTE materialization vs inlining, and `MultiIndexScan` (`BitmapOr`/`BitmapAnd` + `work_mem` fallback + `PlanCache` MVCC gating) |
| **4.5b** | Lightweight Stage-Boundary AQE + Parameter-Sensitive Plan Cache (PSP) | B4-c | `[x]` Done | [Spec](2026-12-05-p4-5b-stage-boundary-aqe-and-psp-cache-design.md) / [Plan](../plans/2026-12-05-p4-5b-stage-boundary-aqe-and-psp-cache.md) | 2 GUCs (`enable_aqe`, `enable_psp_cache`), AQE-1..4 (`empty-build-skip` + SSI/MVCC/fault gates, `AdaptiveInljProbeOp`, `AdaptiveHashJoinSource`, dynamic `CteScan` DOP) with `EXPLAIN ANALYZE` `aqe=[...]` telemetry, selectivity-only `sample_params`, `PspDispatcher`, and bounded 8-variant LRU PSP Plan Cache (`10/10` Optimizer v2 complete) |
