# Phase 4.4b Implementation Plan: DPhyp Hypergraph Join Reordering & Property-Aware Pareto DP

**Design Spec**: [2026-12-04-p4-4b-dphyp-hypergraph-and-property-aware-dp-design.md](../specs/2026-12-04-p4-4b-dphyp-hypergraph-and-property-aware-dp-design.md)
**Execution Mode**: Native TDD with feature-grouped Conventional Commits (local only; never `git push`)

---

## Task Breakdown (5 Feature-Grouped TDD Commits)

### Task 1: Shared Safety Helpers, Telemetry & Join Hypergraph + CD-C Conflict Rules
- **Files**:
  - `src/optimizer/optimizer_context.hpp` (`OptimizerConfig::max_dphyp_csg_cmp_pairs`, `OptimizerStats::join_dp_csg_cmp_pairs`, `join_dp_used_fallback`)
  - `src/optimizer/optimizer_internal.hpp` + `src/optimizer/constant_folding.cpp` + `src/optimizer/physical_optimizer.cpp` (export shared `optimizer_detail::ExprHasVolatileOrSubquery`)
  - `src/optimizer/join_hypergraph.hpp` (new) & `src/optimizer/join_hypergraph.cpp` (new)
  - `CMakeLists.txt` (register `src/optimizer/join_hypergraph.cpp` and `tests/unit/phase4_4b_dphyp_and_pareto_test.cpp`)
  - `tests/unit/phase4_4b_dphyp_and_pareto_test.cpp` (new — Task 1 unit tests)
- **Deliverables**:
  - Exact Moerkotte–Neumann CD-C conflict rules (`IsAssociative`, `IsLeftAsscom`, `IsRightAsscom` with all Builder-Check-verified `FULL`/`LEFT`/`SEMI`/`ANTI` truth-table entries), lossless `RIGHT -> LEFT` tagging (`originally_right_join`), degenerate/`1 = 2`/`VOLATILE`/`MayRaiseRuntimeError` guards, scoped pure-inner `InnerEcInfo`, recursive `n > 64` splitting, `uint64_t` UB-free bit helpers, and `FindApplicableHyperedges(S1, S2)` strict non-inner isolation.
- **TDD Gate**: Unit tests verifying every algebraic truth-table cell (including `ass(LEFT, FULL) == false`, `l-asscom(FULL, LEFT)` vs `l-asscom(LEFT, FULL)`, degenerate/faulting blocks, and scoped `InnerEcInfo`), 0 warnings.
- **Commit**: `feat(optimizer): add JoinHypergraph and Moerkotte-Neumann CD-C conflict rules`

### Task 2: True DPhyp Enumeration & GOO + Linearized DP Fallback
- **Files**:
  - `src/optimizer/join_order.cpp` (replace `n <= 8` pure-`INNER` subset DP & naive greedy with `JoinHypergraph` + DPhyp `EmitCsg`/`EmitCsgCmp`/`EnumerateCsgRec`/`EnumerateCmpRec` + GOO + $O(n^3)$ Linearized DP fallback, connected-component decomposition, `SEMI`/`ANTI` `visible_leaves`, and lossless `RIGHT JOIN` reconstruction)
  - `tests/unit/phase4_4b_dphyp_and_pareto_test.cpp` (Task 2 unit tests)
- **Deliverables**:
  - Cross-`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` reordering, exact DPhyp scaling to 15–20 sparse tables (`join_dp_used_fallback == false`), deterministic budget-triggered GOO + Linearized DP fallback for dense/`n > 20` graphs (`join_dp_used_fallback == true`), and full compatibility with all existing `OptimizerTest`, `JoinExecTest`, `InljTest`, `MergeJoinTest`, `OuterJoinSimplifyTest`, and `SqllogictestSuite`.
- **TDD Gate**: RED -> GREEN unit tests for cross-outer/semi/anti SQL equivalence, 12- & 16-table exact DPhyp, and 22-table / budget-capped GOO + Linearized DP fallback; 0 warnings.
- **Commit**: `feat(optimizer): upgrade join ordering to DPhyp with GOO and Linearized DP fallback`

### Task 3: Property-Aware `(subset, interesting_order)` Pareto Frontier & Stage 3 Alignment
- **Files**:
  - `src/planner/logical_plan.hpp` (`LogicalJoin::JoinOrderHint`, `LogicalGet::prefer_pk_order`)
  - `src/optimizer/join_order.cpp` (top-down parent `required_order` extraction from `Sort`/`Aggregate`/`Distinct`/`Window`, multi-column `InterestingOrder`, base leaf access-path seeding, `(subset, interesting_order)` Pareto frontier with exact `EstimateSortCost` pruning, `HashJoin`/`MergeJoin`/`INLJ`/`NLJ` competition, ordered `LogicalIndexScan` materialization / `prefer_pk_order` hint)
  - `src/optimizer/index_selection.cpp` (honor `prefer_pk_order` and `JoinOrderHint::PREFER_HASH_WITH_RF` so Stage 3 never sabotages DPhyp's chosen access paths or RF-aware join decisions)
  - `tests/unit/phase4_4b_dphyp_and_pareto_test.cpp` (Task 3 unit tests)
- **Deliverables**:
  - Multi-column composite interesting orders (`ORDER BY a, b`, `GROUP BY`, `MergeJoin` zero-sort synergy, order-preserving `INLJ` chains) end-to-end from DPhyp through `SelectIndexesInPlan` and `PhysicalOptimizer`.
- **TDD Gate**: RED -> GREEN unit tests for zero-sort `MergeJoin`, composite `ORDER BY` preservation across join reordering, `StreamAgg` synergy, and `INLJ` chain order preservation; 0 warnings.
- **Commit**: `feat(optimizer): add property-aware Pareto frontiers and Stage 3 access-path alignment`

### Task 4: Expected Runtime Filter Pruning Benefit in Join Ordering & Build/Probe Costing
- **Files**:
  - `src/optimizer/join_order.cpp` (`rf_traceable_leaves` propagation matching `AttachRuntimeFiltersRec` / `TraceProbeColumnToScan`, `work_mem_bytes`-aware Bloom saturation gate, scoped probe-leaf RF savings for `INNER`, `SEMI`, and Build-outer `LEFT`)
  - `src/optimizer/index_selection.cpp` (align `EstimateJoinBaselineForInlj` with RF-adjusted `HashJoin` hint)
  - `tests/unit/phase4_4b_dphyp_and_pareto_test.cpp` (Task 4 unit tests)
- **Deliverables**:
  - Star-join ordering & Build/Probe orientation that accurately credits selective Build -> large Probe Runtime Filter pruning (strictly on `HASH_JOIN`-traceable probe leaves) and pairs cleanly with `PhysicalOptimizer::AttachRuntimeFilters`.
- **TDD Gate**: RED -> GREEN unit tests for selective-dimension RF star-join ordering, non-RF-eligible (`MergeJoin`/`FULL`/`VOLATILE`) non-crediting, and `enable_runtime_filter = off` crossover; 0 warnings.
- **Commit**: `feat(optimizer): incorporate expected Runtime Filter pruning benefit into DPhyp costing`

### Task 5: Integration Suite, Live Wire E2E, Roadmap Sync, Pro Code Review & Final Gate
- **Files**:
  - `tests/integration/phase4_4b_integration_test.cpp` (new; registered in `CMakeLists.txt`)
  - `tests/e2e/test_dphyp_hypergraph.py` (new)
  - `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` (mark Phase 4.4b `[x] Done`)
- **Deliverables**:
  - Multi-way mixed-join equivalence gauntlet (`INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` with NULLs, `IS NOT DISTINCT FROM`, `COALESCE`, `1/0`), `EXPLAIN ANALYZE` telemetry, Prepared Generic Plan Cache, and live TCP `psycopg` E2E.
  - Independent `pro` whole-branch code review (`HEAD` vs baseline) + single TDD hardening pass.
  - Final Verification Gate: 0 warnings (`-Wall -Wextra -Wpedantic`), 100% `-LE e2e`, 100% `-L e2e`.
- **Commit**: `test(optimizer): add Phase 4.4b integration/E2E suites and mark roadmap 4.4b complete` (+ hardening commit if any findings)
