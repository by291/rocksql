# Phase 7 Wave 4b Implementation Plan: `PhysicalExpr` Cut, Zero-`binder` Execution, & Full-Stack 0-SCC Acyclic CMake DAG

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut `BoundExpr`/`BoundSelect` at the Planner/Physical boundary by introducing slot-indexed `PhysicalExpr` + `rocksql_physical_plan`, eliminate 100% of `binder/`/`parser/`/`optimizer/`/`logical_plan.hpp` includes from `src/execution/`, break the final `optimizer <-> planner` 2-module SCC, dissolve `rocksql_core` into a 14-library 0-SCC acyclic CMake DAG, and enforce compile-firewall Rule `2v`.

**Architecture:** Proceed in 7 incrementally buildable, cleanly committed tasks: (1) lower shared expression enums to `common/expr_enums.hpp` & decouple `ScalarFuncEvalFn`, (2) break `optimizer <-> planner` SCC (`LogicalPlanner` + move lowering/`Planner` facade to `src/optimizer/`), (3) build additive `plan_types.hpp`, `PhysicalExpr` + `Physical*Spec`, `physical_expr_visitor.hpp`, and `physical_expr_lowering.{hpp,cpp}` with unit tests, (4) extend `SelectivityEstimator` traits (`ExprTraits<BoundExpr>` / `ExprTraits<PhysicalExpr>`), (5) atomically flip `PhysicalPlanNode`, `Explain`, `ConstEvalFn`, `PhysicalOptimizer`, `cost_model_physical`, `runtime_filter_pushdown`, `src/execution/`, `src/ddl/`, `src/server/`, and unit tests onto `PhysicalExpr`, (6) dissolve `rocksql_core` into 14 acyclic CMake libraries & enforce Rule `2v` + 0 SCCs, (7) run whole-branch adversarial review, all fresh sequential verification/sanitizer gates, and doc sync.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake static libraries + Ninja presets (`default`, `asan-ubsan`, `tsan`), GTest, pytest/psycopg3, Python 3 (`scripts/check_layer_deps.py`).

**Spec:** [docs/superpowers/specs/2026-12-08-p7-w4b-physical-expr-and-acyclic-cmake-dag-design.md](../specs/2026-12-08-p7-w4b-physical-expr-and-acyclic-cmake-dag-design.md)

## Global Constraints

- Zero compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Logical blank lines separating distinct steps and detailed inline comments explaining ownership, lifetime, and concurrency invariants.
- Clean grouped commits per logical task; NEVER include `phasexxx` or wave-number labels in commit messages.
- Zero behavioral regressions: bit-for-bit identical query plans, cardinality/cost estimates, `EXPLAIN`/`EXPLAIN ANALYZE` output, and SQL results across all 890 tests.
- Never mutate `const LogicalPlanNode` / `BoundSelect` in place during physical lowering (correlated subqueries must clone `BoundSelect` locally before `ResolveSubqueryOuterSlots`).
- Preserve exact enum/struct layouts (`SubqueryKind` has 6 values incl. `ARRAY`; `BinaryOp` has 30 ops; `OnConflictArbiterKind` is `{ANY_UNIQUE, PRIMARY_KEY, UNIQUE_INDEX}`; `PhysicalFkCascadeExprMap` uses `ankerl::unordered_dense::map`).

## Review Focus

- **`ForEachPhysicalNodeExpr` agg/window subquery discovery**: Dropping inheritance of `PhysicalAggSpec` / `PhysicalWindowSpec` from `PhysicalExpr` will silently break `EXPLAIN`, telemetry, `SubqueryExecCache`, plan-cache MVCC checks, and parallel safety unless `ForEachPhysicalNodeExpr` explicitly visits `agg.{args,filter_expr}` and `win.{args,filter_expr,frame.start.offset,frame.end.offset}` (pinned by Task 5 test).
- **Correlated subquery sibling-candidate isolation**: `PhysicalOptimizer` may lower the same `const LogicalPlanNode` under multiple join orientations / `SlotMap`s; `LowerBoundExprToPhysical` must deep-clone `sub.subquery` before `ResolveSubqueryOuterSlots` and assign a fresh `PhysicalSubqueryExpr::subquery_id` (while `PhysicalSubqueryExpr::Clone()` preserves `subquery_id` and shares `compiled_plan` in O(1)) (pinned by Task 3 & Task 5 tests).
- **Physical cost/selectivity parity**: Extending `PhysicalColLookup` / `LogicalColLookup` in `selectivity_internal.hpp` via `ExprTraits<PhysicalExpr>` / `ExprTraits<BoundExpr>` must preserve exact cardinality/cost formulas across `cost_model_physical.cpp` and `runtime_filter_pushdown.cpp` without altering any logical cost test (pinned by Task 4 & Task 5 tests).
- **AQE-2 live `TableStats` + custom cost GUCs**: `PhysicalIndexNestedLoopJoinNode::cost_spec` must carry `opt_ctx.config.cost` + `default_table_rows`, while `AdaptiveInljProbeOp` still computes `inner_row_width` at runtime via `EstimateTableRowWidthBytes` on live `TableStats` so cached generic plans reflect updated stats (pinned by Task 5 test).
- **Multi-hop FK cascade lowering**: `PhysicalOptimizer` must lower `FkCascadeExprMap` into `PhysicalFkCascadeExprMap` (not drop or shallow-copy) so `ON DELETE SET DEFAULT` and child `CHECK` constraints continue firing cleanly without `binder/` in `FkEnforcer` (pinned by Task 5 test).

---

### Task 1: Lower Shared Expression Enums (`common/expr_enums.hpp`) & Decouple `ScalarFuncEvalFn`

**Files:**
- Create: `src/common/expr_enums.hpp`
- Modify: `src/parser/ast_enums.hpp`, `src/binder/bound_expr.hpp`, `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_stmt.hpp`, `src/function/scalar_function.hpp`, `src/execution/functions/function_eval_helpers.{hpp,cpp}`, `src/execution/functions/{math,string,datetime,jsonb,array,pg_catalog,sequence}_kernels.cpp`, `src/execution/expression_executor.cpp`, `src/execution/operators/{window_setop_operators.hpp,set_op.cpp,insert.cpp}`, `src/planner/{physical_plan.hpp,explain.cpp}`

**Interfaces:**
- Produces: `src/common/expr_enums.hpp` (`UnaryOp`, `BinaryOp` [30], `BoolOp`, `NullTestOp`, `SubqueryKind` [6 incl. `ARRAY`], `OnConflictAction`, `OnConflictArbiterKind`, `SetOpKind`, `WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude`, `VisitControl`); `ScalarFuncEvalFn = Status (*)(LogicalType return_type, const std::vector<Vector>& arg_vecs, bool all_const, size_t count, Vector* out, const ExecContext* ctx)`.

- [ ] **Step 1**: Create `src/common/expr_enums.hpp` (std-only header in `rocksql_common`) containing all 12 shared enums with exact enumerators copied verbatim from `binder/bound_expr.hpp`, `binder/bound_stmt.hpp`, `binder/bound_expr_visitor.hpp`, `parser/ast.hpp`, and `parser/ast_enums.hpp`.
- [ ] **Step 2**: Update `parser/ast_enums.hpp`, `parser/ast.hpp`, `binder/bound_expr.hpp`, `binder/bound_expr_visitor.hpp`, and `binder/bound_stmt.hpp` to include `common/expr_enums.hpp` (preserving `ast::SetOpKind` and `ast::OnConflictAction` aliases in `parser/ast_enums.hpp`); switch `execution/operators/{window_setop_operators.hpp,set_op.cpp,insert.cpp}` and `planner/{physical_plan.hpp,explain.cpp}` to unqualified `SetOpKind` / `OnConflictAction` and remove `#include "parser/ast_enums.hpp"` from `src/execution/`.
- [ ] **Step 3**: Change `ScalarFuncEvalFn` in `src/function/scalar_function.hpp` to take `LogicalType return_type` (deleting `struct BoundScalarFuncExpr;` forward decl); update `RunScalarRowLoop` / `EvalAlwaysNullRow` / `EvalConstMetadataRow` (`function_eval_helpers.{hpp,cpp}`, dropping `#include "binder/bound_expr.hpp"`), `RunVolatileRowLoop` (`pg_catalog_kernels.cpp`), `RunVolatileSequenceLoop` (`sequence_kernels.cpp`, dropping `#include "binder/bound_expr.hpp"`), all 7 scalar `*_kernels.cpp` files (`sf.return_type` -> `return_type`), and `ExpressionExecutor` call site (`sf.func->eval(sf.return_type, ...)`).
- [ ] **Step 4**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'FunctionRegistry|AggTableRegistry|Expressions|ArrayStruct|ExtendedTypes|Window|SetOps|Upsert|Sequence' --output-on-failure -j4` (100% PASS).
- [ ] **Step 5**: Commit: `refactor(common): lower shared expression enums and decouple ScalarFuncEvalFn from BoundExpr`.

---

### Task 2: Break `optimizer <-> planner` SCC (`LogicalPlanner` + Move Physical Lowering & `Planner` Facade to `src/optimizer/`)

**Files:**
- Create: `src/planner/logical_planner.hpp`, `src/optimizer/planner.hpp`, `src/optimizer/physical_lowering_helpers.hpp`, `src/optimizer/physical_planner.cpp`
- Delete: `src/planner/planner.hpp`, `src/planner/physical_lowering_helpers.hpp`, `src/planner/physical_planner.cpp`
- Modify: `src/planner/logical_planner.cpp`, `src/planner/explain.{hpp,cpp}`, `src/optimizer/{correl_analysis.cpp,subquery_decorrelate.cpp,physical_optimizer_internal.hpp,physical_optimizer.cpp,physical_join_lowering.cpp,physical_ordered_agg.cpp}`, `src/ddl/ddl_executor.cpp`, `src/server/{session.cpp,session_extended.cpp}`, `CMakeLists.txt`, and all `tests/` files including `planner/planner.hpp`

**Interfaces:**
- Produces: `LogicalPlanner::CreateLogicalPlan(const BoundStatement&)` in `src/planner/logical_planner.hpp` (zero `optimizer/` includes in `src/planner/`); `Planner::{CreateLogicalPlan, OptimizeLogicalPlan, CreatePhysicalPlan, FormatExplain}` in `src/optimizer/planner.hpp`.

- [ ] **Step 1**: Create `src/planner/logical_planner.hpp` declaring `LogicalPlanner::CreateLogicalPlan`; delete dead `#include "optimizer/optimizer.hpp"` from `src/planner/logical_planner.cpp:33` and implement `LogicalPlanner::CreateLogicalPlan`; delete dead `#include "planner/planner.hpp"` from `src/optimizer/correl_analysis.cpp:25`.
- [ ] **Step 2**: Move `src/planner/{planner.hpp,physical_lowering_helpers.hpp,physical_planner.cpp}` into `src/optimizer/`; move `Planner::FormatExplain` definition from `src/planner/explain.cpp:1859` into `src/optimizer/physical_planner.cpp` (delegating to `FormatExplainTree`), and remove `#include "planner/planner.hpp"` from `src/planner/explain.hpp`.
- [ ] **Step 3**: Update `src/optimizer/subquery_decorrelate.cpp:2085` and `src/optimizer/physical_planner.cpp` to call `LogicalPlanner::CreateLogicalPlan`; update `#include "planner/planner.hpp"` -> `#include "optimizer/planner.hpp"` and `#include "planner/physical_lowering_helpers.hpp"` -> `#include "optimizer/physical_lowering_helpers.hpp"` across `src/`, `tests/`, and `CMakeLists.txt`.
- [ ] **Step 4**: Build `cmake --build --preset default -j8` (0 warnings), verify `python3 scripts/check_layer_deps.py` reports **0 module SCCs** (`none (acyclic module graph)`), and run `ctest --preset default -R 'Planner|Optimizer|Binder|Explain|Subquery|AlterTruncate' --output-on-failure -j4` (100% PASS).
- [ ] **Step 5**: Commit: `refactor(planner): break optimizer-planner cycle by moving physical lowering and Planner facade to optimizer`.

---

### Task 3: Add `plan_types.hpp`, `PhysicalExpr` IR, `physical_expr_visitor.hpp`, & `physical_expr_lowering.{hpp,cpp}`

**Files:**
- Create: `src/planner/plan_types.hpp`, `src/planner/physical_expr.hpp`, `src/planner/physical_expr.cpp`, `src/planner/physical_expr_visitor.hpp`, `src/planner/physical_plan.cpp`, `src/optimizer/physical_expr_lowering.hpp`, `src/optimizer/physical_expr_lowering.cpp`, `tests/unit/physical_expr_test.cpp`
- Modify: `src/planner/logical_plan.hpp`, `CMakeLists.txt`

**Interfaces:**
- Consumes: `common/expr_enums.hpp`, `catalog/catalog_types.hpp`, `function/{scalar,aggregate,window}_function.hpp`.
- Produces: `planner/plan_types.hpp` (`ColumnSchema`, `ExtractSchemaTypes`, `JoinOutputSchema`, `EstimateTableRowWidthBytes`, `MultiIndexCombineOp`, `PartitionedTopNFunc`, `RowLockPlanTarget`, `kMinParallelIndexPointKeys`, `AdaptiveJoinCostSpec`, `IndexKeyBoundT<ExprT>`, `IndexScanRangeT<ExprT>`, `IndexScanSpecT<ExprT>`); `planner/physical_expr.hpp` (13-kind `PhysicalExpr` hierarchy, `AllocatePhysicalSubqueryId`, `PhysicalOrderByItem`, `PhysicalAggSpec`, `PhysicalWindowFrameBound`/`PhysicalWindowFrame`/`PhysicalWindowSpec`, `PhysicalCheckConstraint`, `PhysicalUpdateAssignment`, `PhysicalOnConflict`, `PhysicalFkCascadeTableExprs`/`PhysicalFkCascadeExprMap`, `PhysicalExprEquals`, clone helpers); `planner/physical_expr_visitor.hpp` (`ForEachPhysicalChildExpr`/`Mut`, `VisitPhysicalExpr`/`Mut`, `AnyPhysicalExpr`, `TransformPhysicalExpr`); `optimizer/physical_expr_lowering.hpp` (`LowerBoundExprToPhysical`, `LowerSimpleBoundExprToPhysical`, plus spec lowerers for Agg/Window/OrderBy/Check/Assignment/OnConflict/IndexScanSpec/FkCascadeExprMap).

- [ ] **Step 1**: Create `src/planner/plan_types.hpp` and `src/planner/physical_plan.cpp` (`JoinOutputSchema`, `EstimateTableRowWidthBytes`); update `src/planner/logical_plan.hpp` to include `planner/plan_types.hpp` and alias `IndexKeyBound`/`IndexScanRange`/`IndexScanSpec` to `Index*T<BoundExpr>` (forwarding `LogicalJoin::JoinOutputSchema` to `JoinOutputSchema`).
- [ ] **Step 2**: Create `src/planner/physical_expr.{hpp,cpp}` and `src/planner/physical_expr_visitor.hpp` (zero `binder/` or `parser/` includes; 13 executable `PhysicalExprKind`s; `PhysicalWindowSpec` omitting unused `partition_by`/`order_by`; `PhysicalSubqueryExpr::Clone()` preserving `subquery_id` and sharing `compiled_plan` in O(1)).
- [ ] **Step 3**: Create `src/optimizer/physical_expr_lowering.{hpp,cpp}` implementing `LowerSimpleBoundExprToPhysical` (subquery-free/outer-ref-free) and `LowerBoundExprToPhysical` (full `SlotMap` + `LowerContext`, deep-cloning `BoundSelect` before `ResolveSubqueryOuterSlots` so `const LogicalPlanNode` is never mutated) plus all 8 physical spec lowerers (`PhysicalAggSpec`, `PhysicalWindowSpec`, `PhysicalOrderByItem`, `PhysicalCheckConstraint`, `PhysicalUpdateAssignment`, `PhysicalOnConflict`, `PhysicalIndexScanSpec`, `PhysicalFkCascadeExprMap`).
- [ ] **Step 4**: Add new sources to `CMakeLists.txt` and write `tests/unit/physical_expr_test.cpp` testing all 13 `PhysicalExprKind` `Clone()` / `PhysicalExprEquals` / `VisitPhysicalExpr` traversals, `PhysicalSubqueryExpr` `subquery_id` preservation + O(1) `compiled_plan` sharing, and `LowerSimpleBoundExprToPhysical` success + rejection of `SUBQUERY`/`OUTER_COLUMN_REF`/`AGGREGATE`/`WINDOW`/`GROUPING_FUNC`.
- [ ] **Step 5**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'PhysicalExprTest|Planner|Optimizer' --output-on-failure -j4` (100% PASS).
- [ ] **Step 6**: Commit: `feat(planner): add PhysicalExpr IR, plan_types, visitor, and BoundExpr-to-PhysicalExpr lowering`.

---

### Task 4: Extend `SelectivityEstimator` & `CostModel` Traits (`ExprTraits<BoundExpr>` / `ExprTraits<PhysicalExpr>`)

**Files:**
- Modify: `src/optimizer/selectivity_internal.hpp`, `src/optimizer/selectivity_estimator.hpp`, `src/optimizer/selectivity_scalar.cpp`, `src/optimizer/selectivity_extended.cpp`, `src/optimizer/selectivity_join_index.cpp`, `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model_internal.hpp`, `src/optimizer/cost_model_logical.cpp`

**Interfaces:**
- Consumes: `planner/physical_expr.hpp`, `planner/physical_expr_visitor.hpp`, `planner/plan_types.hpp`.
- Produces: `ExprTraits<BoundExpr>` / `ExprTraits<PhysicalExpr>` in `selectivity_internal.hpp`; `PhysicalExpr` + `PhysicalIndexScanSpec` overloads of `EstimateSelectivityPhysical`, `ApplyFilterPinnedConstantsPhysical`, `EstimateMultiColDistinctRowsPhysical`, `CostModel::EstimateSelectivity`, `CostModel::EstimateIndexSpecSelectivity`, `CostModel::EstimateInljPerProbeRows`, `EstimateIndexKeyWidthBytes`, `EstimateJoinStep`, `ApplyIndexSpecPinnedConstants`, `ProjectColumnStatSource`, `EstimateTableFuncProperties`, `UnwrapCastColumnRef`, `CollectAndConjunctViews` alongside existing untouched `BoundExpr` overloads.

- [ ] **Step 1**: Add `ExprTraits<BoundExpr>` and `ExprTraits<PhysicalExpr>` in `src/optimizer/selectivity_internal.hpp`, parameterizing `PhysicalColLookup` (keeping a temporary `BoundColLookup` alias if needed until Task 5 flips `cost_model_physical.cpp`) and `LogicalColLookup` on their respective `ExprTraits`.
- [ ] **Step 2**: Templatize the shared scalar/extended/join/index selectivity & pinning helpers across `selectivity_scalar.cpp`, `selectivity_extended.cpp`, `selectivity_join_index.cpp`, and `cost_model_internal.hpp` over `ExprTraits` / `ExprT`, and export the `PhysicalExpr` + `PhysicalIndexScanSpec` overloads in `selectivity_estimator.hpp` and `cost_model.{hpp,cpp}` while keeping all existing `BoundExpr` overloads intact.
- [ ] **Step 3**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'StatsCost|ExtendedStats|Phase43|Selectivity|Optimizer|ReverseScan' --output-on-failure -j4` (100% PASS).
- [ ] **Step 4**: Commit: `refactor(optimizer): templatize selectivity and cost helpers over BoundExpr and PhysicalExpr traits`.

---

### Task 5: Atomic Flip — Migrate `PhysicalPlanNode`, `Explain`, `ConstEvalFn`, `PhysicalOptimizer`, `src/execution/`, `src/ddl/`, `src/server/`, & Tests to `PhysicalExpr`

**Files:**
- Move: `src/optimizer/const_eval.{hpp,cpp}` -> `src/planner/const_eval.{hpp,cpp}`
- Modify: `src/binder/bound_expr.hpp` (remove `BoundSubqueryExpr::compiled_plan` & `struct PhysicalPlanNode;`), `src/planner/{physical_plan.hpp,explain.cpp}`, `src/optimizer/{constant_folding.cpp,physical_lowering_helpers.hpp,physical_planner.cpp,physical_optimizer_internal.hpp,physical_optimizer.cpp,physical_join_lowering.cpp,physical_ordered_agg.cpp,cost_model_physical.cpp,runtime_filter_pushdown.cpp,selectivity_internal.hpp,selectivity_estimator.hpp}`, all 27 files in `src/execution/` (incl. `expression_executor.{hpp,cpp}`, `expr/*`, `functions/builtin_kernels.cpp`, `fk_enforcer.{hpp,cpp}`, `aqe_safety_gates.{hpp,cpp}`, `olap_plan_classifier.cpp`, `pipeline.cpp`, `pipeline_builder*.cpp`, `operators/*`), `src/ddl/alter_table_executor.cpp`, `src/server/plan_cache_manager.cpp`, `CMakeLists.txt`, and affected unit tests

**Interfaces:**
- Consumes: Tasks 1–4 (`PhysicalExpr`, `Physical*Spec`, `PhysicalExprVisitor`, `LowerBoundExprToPhysical`, `LowerSimpleBoundExprToPhysical`, `ExprTraits<PhysicalExpr>`).
- Produces: Binder-free `PhysicalPlanNode`, `FormatExplainTree`, `ConstEvalFn` (taking `const PhysicalExpr&`), and 100% binder-free / optimizer-free / parser-free `src/execution/`.

- [ ] **Step 1**: Move `src/optimizer/const_eval.{hpp,cpp}` -> `src/planner/const_eval.{hpp,cpp}` with `ConstEvalFn` taking `const PhysicalExpr&`; update `constant_folding.cpp` (`LowerSimpleBoundExprToPhysical` -> `DefaultConstEvalFn()`) and `execution/functions/builtin_kernels.cpp` (registering `ExpressionExecutorConstEval(const PhysicalExpr&, ...)`, dropping `binder/` & `optimizer/` includes).
- [ ] **Step 2**: Flip `src/planner/physical_plan.hpp` (add `#include "function/table_function.hpp"`, drop `binder/` & `logical_plan.hpp`, migrate every node field to `PhysicalExpr`/`Physical*Spec`, add `AdaptiveJoinCostSpec cost_spec` to `PhysicalIndexNestedLoopJoinNode`, update `ForEachPhysicalNodeExpr` to explicitly visit `agg.{args,filter_expr}` and `win.{args,filter_expr,frame.start.offset,frame.end.offset}`), remove `BoundSubqueryExpr::compiled_plan` from `src/binder/bound_expr.hpp`, and migrate `src/planner/explain.cpp` to `FormatPhysicalExpr` (zero `binder/` includes).
- [ ] **Step 3**: Flip `src/optimizer/{physical_lowering_helpers.hpp,physical_planner.cpp,physical_optimizer_internal.hpp,physical_optimizer.cpp,physical_join_lowering.cpp,physical_ordered_agg.cpp,cost_model_physical.cpp,runtime_filter_pushdown.cpp}` to emit and cost `PhysicalExpr` / `Physical*Spec` (lowering `FkCascadeExprMap` -> `PhysicalFkCascadeExprMap` and populating `PhysicalIndexNestedLoopJoinNode::cost_spec` from `opt_ctx.config.cost`).
- [ ] **Step 4**: Flip all 27 files in `src/execution/` (`ExpressionExecutor`, `expr/*`, `FkEnforcer`, `AdaptiveInljProbeOp` using `cost_spec` + `EstimateTableRowWidthBytes` with live `TableStats`, `Pipeline`, `PipelineBuilder*` using `PhysicalExprEquals`, `AqeSafetyGates`, `OlapPlanClassifier`, and all `operators/*`) onto `PhysicalExpr` / `Physical*Spec`, deleting all 33 `binder/` includes, both `optimizer/` includes, all 4 `logical_plan.hpp` includes, and `parser/ast_enums.hpp`.
- [ ] **Step 5**: Update `src/ddl/alter_table_executor.cpp` (`EvalSingleRowExpr` via `LowerSimpleBoundExprToPhysical`, `TryConvertForFkLookup` using `Physical*Expr`) and `src/server/plan_cache_manager.cpp` (`CollectPlanMaxIndexCreatedCommitTs` via `VisitPhysicalExpr`).
- [ ] **Step 6**: Update affected unit tests (direct `ExpressionExecutor`, `Physical*Node`, physical operator, `params_binding_test.cpp`, `function_registry_test.cpp`, `planner_subquery_plan_test.cpp`, `phase4_5b_psp_cache_test.cpp`) and add targeted assertions in `tests/unit/physical_expr_test.cpp` pinning `ForEachPhysicalNodeExpr` agg/window subquery discovery, `AdaptiveJoinCostSpec` custom session cost GUCs, and `PhysicalFkCascadeExprMap` multi-hop cascade.
- [ ] **Step 7**: Build `cmake --build --preset default -j8` (0 warnings), run `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS), and run `ctest --preset default -L e2e --output-on-failure` (100% PASS).
- [ ] **Step 8**: Commit: `refactor(execution): cut PhysicalExpr at physical boundary and remove all binder and optimizer includes from execution`.

---

### Task 6: Dissolve `rocksql_core` into 14 Acyclic CMake Libraries & Enforce Rule `2v` + 0 SCCs

**Files:**
- Modify: `CMakeLists.txt`, `scripts/check_layer_deps.py`

**Interfaces:**
- Produces: 14 acyclic CMake static libraries (`rocksql_{common,runtime,function,parser,storage,txn,catalog,physical_plan,execution,binder,planner,optimizer,ddl,server}` — `rocksql_core` deleted); compile-firewall Rule `2v` + 0-SCC enforcement in `scripts/check_layer_deps.py`.

- [ ] **Step 1**: Replace `rocksql_core` in `CMakeLists.txt` with `rocksql_physical_plan`, `rocksql_execution`, `rocksql_planner`, `rocksql_optimizer`, `rocksql_ddl`, and `rocksql_server` matching the exact 14-library diamond DAG in Spec §4.1 (ensuring `rocksql_execution` links strictly `PUBLIC rocksql_physical_plan rocksql_runtime` and both `rocksql_unit_tests` & `rocksql_integration_tests` keep `RocksDB::rocksdb` `INTERFACE_INCLUDE_DIRECTORIES`).
- [ ] **Step 2**: Update `scripts/check_layer_deps.py`: lower SCC ceiling to `0` (`len(sccs) == 0`), add deleted headers (`planner/planner.hpp`, `planner/physical_lowering_helpers.hpp`, `optimizer/const_eval.hpp`) to Rule `2h` `dead_headers`, and add Rule **2v** enforcing zero `binder/`/`parser/`/`optimizer/`/`ddl/`/`server/`/`logical_plan*` in `src/execution/`, zero `optimizer/`/`execution/`/`ddl/`/`server/` in `src/planner/`, and zero `binder/`/`parser/`/`logical_plan*`/`optimizer/`/`execution/` in `rocksql_physical_plan` files.
- [ ] **Step 3**: Run `python3 scripts/check_layer_deps.py` (PASS, `none (acyclic module graph)`) and `cmake --build --preset default -j8` (0 warnings across all 14 libraries and 4 executables).
- [ ] **Step 4**: Commit: `build(cmake): dissolve rocksql_core into 14 acyclic libraries and enforce 0-SCC firewall rule`.

---

### Task 7: Whole-Branch Adversarial Review, Full Sequential Verification & Sanitizer Gates, & Doc Sync

**Files:**
- Modify: `docs/superpowers/specs/2026-12-08-p7-w4b-physical-expr-and-acyclic-cmake-dag-design.md`, `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`

- [ ] **Step 1**: Dispatch fresh `research` subagent ("Wave 4b Whole-Branch Reviewer") to adversarially audit all Wave 4b commits; fix any real findings cleanly and commit.
- [ ] **Step 2**: Run ALL 4 fresh verification gates strictly sequentially AFTER the final code edit:
  1. `python3 scripts/check_layer_deps.py` (Rules `2a`–`2v` PASS, 0 SCCs)
  2. `cmake --build --preset default -j8` (0 warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  3. `cmake --build --preset asan-ubsan -j8` (0 warnings) + targeted ASan+UBSan `ctest` (0 errors, 0 leaks)
  4. `cmake --build --preset tsan -j8` (0 warnings) + targeted TSan `ctest` (0 data races)
- [ ] **Step 3**: Update Wave 4b design spec (`Status: Completed` + `## 6. Verification Summary`) and master roadmap (`Wave 4b` `[x]` Complete + Wave 4 checkboxes), and commit: `docs: record PhysicalExpr cut and 0-SCC acyclic CMake DAG completion`.
