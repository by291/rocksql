# Phase 7 Wave 4b Design Spec: `PhysicalExpr` Cut, Zero-`binder` Execution, & Full-Stack 0-SCC Acyclic CMake DAG

- **Date**: 2026-12-08
- **Status**: Completed (`9ebc05b`)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R1-upper` (dissolve `rocksql_core` completely into a strictly acyclic 14-library CMake DAG with **0 module SCCs**), `R7-ir` (introduce slot-indexed `PhysicalExpr` at the Planner/Physical boundary, eliminate 100% of `binder/`, `parser/`, `logical_plan.hpp`, and `optimizer/` includes from `src/execution/`, break the last remaining `optimizer <-> planner` 2-module SCC)
- **Predecessor**: [Wave 4a](2026-12-07-p7-w4a-runtime-function-parser-split-design.md) (`Completed`, `7953434`)
- **Successor**: Wave 4c (Consolidate 62 `phase*` test files into domain-named suites and split per-subsystem unit test binaries) -> Wave 5 (Unified Optimizer & Dual-Format HTAP Readiness)

---

## 1. Intent & Why Now

Wave 4a extracted `rocksql_runtime`, `rocksql_function`, `rocksql_parser`, and `rocksql_binder` and collapsed RockSQL's 6-module strongly connected component (SCC) down to a single 2-module cycle (`optimizer <-> planner`). Four architectural leftovers remain inside the monolithic `rocksql_core` library (152k LOC across `planner/`, `optimizer/`, `execution/`, `ddl/`, `server/`):

1. **`src/execution/` still depends directly on `src/binder/` (27 files / 33 includes)**:
   - `ExpressionExecutor`, every physical operator, `PipelineBuilder`, `FkEnforcer`, `AqeSafetyGates`, and `OlapPlanClassifier` operate directly on `BoundExpr`, `BoundAggExpr`, `BoundWindowExpr`, `BoundOrderByItem`, `BoundCheckConstraint`, `BoundUpdateAssignment`, `BoundOnConflict`, and `FkCascadeExprMap`.
   - `BoundSubqueryExpr` carries a full `std::unique_ptr<BoundSelect>` into `src/execution/`, even though `SubqueryExecutor` never touches `subquery` or `outer_col_bindings` (only `compiled_plan` and `test_expr`).
   - `ScalarFuncEvalFn` (`src/function/scalar_function.hpp:88`) takes `const BoundScalarFuncExpr&`, even though all 9 scalar kernel files access **only `sf.return_type`** (17 sites across `array_kernels.cpp` + `math_kernels.cpp`; 0 sites in the other 7 files).
2. **`optimizer <-> planner` remains as the final module SCC**:
   - `src/planner/` has only **1 real dependency** on `src/optimizer/` (`physical_planner.cpp` + `physical_lowering_helpers.hpp` calling `CostModel` / `Optimizer` / `PhysicalOptimizer`, plus 1 dead `#include "optimizer/optimizer.hpp"` in `logical_planner.cpp:33` and 2-line forwarding wrappers in `planner.hpp`).
   - Conversely, `src/optimizer/` has 30 includes into `src/planner/` (Plan IR + `subquery_decorrelate.cpp:2085` calling `CreateLogicalPlan`).
3. **`src/execution/` still has 2 stray edges into `src/optimizer/`**:
   - `execution/functions/builtin_kernels.cpp:15` includes `optimizer/const_eval.hpp` (`ConstEvalFn` takes `const BoundExpr&`).
   - `execution/operators/adaptive_join.cpp:31-32` includes `optimizer/cost_model.hpp` and `optimizer/optimizer_context.hpp` purely to read `CostModel::kDefaultTableRows`, `EstimateTableRowWidthBytes`, and `kDefaultCostParameters` (ignoring session cost GUCs).
4. **`rocksql_core` still bundles 5 distinct architectural layers** (`planner`, `optimizer`, `execution`, `ddl`, `server`), preventing link-time enforcement of layer isolation and forcing unnecessary relinking across unrelated subsystems.

Wave 4b resolves all four issues cleanly while preserving **bit-for-bit identical query plans, cardinality/cost estimates, EXPLAIN output, and SQL behavior** across all 890 tests and sanitizers.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Shared Expression Enums (`common/expr_enums.hpp`) & Decoupled `ScalarFuncEvalFn`**:
   - Lower shared operator, clause, and visitor enums (`UnaryOp`, `BinaryOp` [30 ops], `BoolOp`, `NullTestOp`, `SubqueryKind` [6 kinds incl. `ARRAY`], `OnConflictAction`, `OnConflictArbiterKind` [`ANY_UNIQUE`/`PRIMARY_KEY`/`UNIQUE_INDEX`], `SetOpKind`, `WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude`, `VisitControl`) into `src/common/expr_enums.hpp` (std-only leaf header in `rocksql_common`).
   - Change `ScalarFuncEvalFn` (and `RunScalarRowLoop` / `RunVolatileRowLoop` / `RunVolatileSequenceLoop`) to pass `LogicalType return_type` instead of `const BoundScalarFuncExpr&`, decoupling all 9 scalar kernel files from both `BoundExpr` and `PhysicalExpr`.
2. **Slot-Indexed `PhysicalExpr` & Binder-Free `rocksql_physical_plan` Library**:
   - Introduce `src/planner/plan_types.hpp`, `src/planner/physical_expr.{hpp,cpp}`, `src/planner/physical_expr_visitor.hpp`, `src/planner/physical_plan.cpp`, and `src/planner/const_eval.{hpp,cpp}` inside a new binder-free static library **`rocksql_physical_plan`** (`PUBLIC rocksql_catalog rocksql_function` — zero `binder/`, `parser/`, `logical_plan.hpp`, `optimizer/`, or `execution/` dependencies).
   - Migrate `PhysicalPlanNode` (`src/planner/physical_plan.hpp`), `FormatExplainTree` (`src/planner/explain.{hpp,cpp}`), `ExpressionExecutor`, `SubqueryExecutor`, `FkEnforcer`, `PipelineBuilder`, `AqeSafetyGates`, `OlapPlanClassifier`, and all physical operators onto `PhysicalExpr` and dedicated physical spec structs (`PhysicalAggSpec`, `PhysicalWindowSpec`, `PhysicalOrderByItem`, `PhysicalCheckConstraint`, `PhysicalUpdateAssignment`, `PhysicalOnConflict`, `PhysicalFkCascadeExprMap`, `PhysicalIndexScanSpec`).
   - Drop binder/optimizer-only fields (`ColumnBinding`, `BoundSelect`, `outer_col_bindings`, `BoundGroupingExpr`, `created_commit_ts`, `excluded_table_index`, unused per-window `partition_by`/`order_by`, and `BoundSubqueryExpr::compiled_plan`) at the `PhysicalOptimizer` lowering boundary.
3. **Physical-Side Costing, Selectivity & Runtime Filter Pushdown Over `PhysicalExpr`**:
   - Extend the existing `PhysicalColLookup` / `LogicalColLookup` trait mechanism in `src/optimizer/selectivity_internal.hpp` with `ExprTraits<BoundExpr>` / `ExprTraits<PhysicalExpr>` so `EstimateSelectivityT` and its shared helpers cleanly serve **both** logical `BoundExpr` callers (unchanged!) and physical `PhysicalExpr` callers (`cost_model_physical.cpp`, `runtime_filter_pushdown.cpp`) with zero semantic drift and zero code duplication.
4. **Break `optimizer <-> planner` SCC & Cut `execution -> optimizer` = 0**:
   - Delete all dead includes (`planner/logical_planner.cpp:33`, `optimizer/correl_analysis.cpp:25`, dead `binder/bound_stmt.hpp` / `planner/logical_plan.hpp` includes in `execution/operators/`).
   - Extract optimizer-free `src/planner/logical_planner.hpp` (`LogicalPlanner::CreateLogicalPlan`) in `rocksql_planner`.
   - Move physical lowering (`physical_lowering_helpers.hpp`, `physical_planner.cpp`, and the top-level `Planner` facade `planner.hpp`, including `Planner::FormatExplain`) into `src/optimizer/` (`rocksql_optimizer` strictly above `rocksql_planner`).
   - Move `ConstEvalFn` into `src/planner/const_eval.{hpp,cpp}` (`rocksql_physical_plan`) accepting `const PhysicalExpr&`, with `constant_folding.cpp` lowering pure constant `BoundExpr -> PhysicalExpr` locally.
   - Pre-populate `AdaptiveJoinCostSpec` (from `opt_ctx.config.cost` + `default_table_rows`) on **`PhysicalIndexNestedLoopJoinNode`** inside `PhysicalOptimizer`, and move `EstimateTableRowWidthBytes(const TableCatalogEntry&, const std::optional<TableStats>&)` into `src/planner/plan_types.hpp` so `adaptive_join.cpp` preserves **live runtime `TableStats`** width computation for cached generic plans while honoring session cost GUCs and eliminating all `execution -> optimizer` includes!
5. **Dissolve `rocksql_core` into a 14-Library Acyclic CMake DAG (0 SCCs)**:
   - Replace `rocksql_core` with 6 cleanly separated static libraries: `rocksql_physical_plan`, `rocksql_planner`, `rocksql_optimizer`, `rocksql_execution`, `rocksql_ddl`, and `rocksql_server`.
   - Enforce **0 module SCCs** and Rule **2v** in `scripts/check_layer_deps.py`.

### Non-Goals (Deferred Explicitly)
- **Do NOT rewrite `BoundSubqueryExpr` into `LogicalDependentJoin` / `LogicalApply` inside `LogicalPlanner`**: logical-level subquery optimization (`SubqueryDecorrelate`, `CorrelAnalysis`, `PredicatePushdown`, `ColumnPruning`) remains untouched on `BoundSubqueryExpr`; `BoundSelect` is severed cleanly at `PhysicalOptimizer` lowering. Full logical subquery IR unification belongs to **Wave 5**.
- **Do NOT unify `cost_model_logical.cpp` and `cost_model_physical.cpp` onto `LogicalProperties`**: that is explicitly **Wave 5**. Wave 4b keeps `cost_model_physical.cpp`'s existing formulas bit-for-bit identical by templatizing shared selectivity helpers over `ExprTraits<BoundExpr>` vs `ExprTraits<PhysicalExpr>`.
- **Do NOT move `ExpressionExecutor` into `rocksql_runtime`**: `ExpressionExecutor` depends on `ExecContext` (`Catalog`, `Transaction`), `SubqueryExecutor` (`Pipeline`, `KeyCodec`), and execution kernels; keeping `rocksql_runtime` strictly `PUBLIC rocksql_common` preserves its clean foundational role.
- **Do NOT reorganize the 62 `phase*` test files or split per-subsystem unit test binaries**: explicitly scoped to **Wave 4c**.

### Anti-Goals
- No compatibility header shims that re-export `BoundExpr` into `src/execution/` or keep `src/planner/planner.hpp` including `optimizer/`.
- No dual-mode `ExpressionExecutor` accepting both `BoundExpr` and `PhysicalExpr`.
- No mutating `const LogicalPlanNode` / `BoundSelect` subtrees in place during physical lowering (must clone `BoundSelect` before pre-stamping correlated outer slots).

---

## 3. Approaches Considered

| Criterion | **Approach A (Selected): `PhysicalExpr` + Diamond 14-Lib DAG** | Approach B: Linear 13-Lib DAG | Approach C: Approach A + Logical Subquery Rewrite |
| :--- | :--- | :--- | :--- |
| Module SCCs | **0** | 0 | 0 |
| `src/execution/` `#include "binder/..."` | **0 (script + CMake link enforced)** | 0 (script only; transitively links `binder`) | 0 (script + CMake link enforced) |
| `src/execution/` `#include "optimizer/..."` | **0 (link-isolated)** | 2 files kept (`adaptive_join`, `builtin_kernels`) | 0 |
| `rocksql_core` dissolved | **Yes (14 acyclic libs)** | Yes (13 linear libs) | Yes (14 acyclic libs) |
| Optimizer regression risk | **Low** (extends existing `PhysicalColLookup`/`LogicalColLookup` traits; zero plan changes) | Low | **High** (rewrites `SubqueryDecorrelate`, `CorrelAnalysis`, `CostModel`) |
| Rebuild blast radius when editing `optimizer/` | **Does NOT relink/rebuild `rocksql_execution`** | Relinks `rocksql_execution` | Does not relink `rocksql_execution` |

**Why Approach A was chosen**: For minimal incremental work over Approach B (switching `ConstEvalFn` to `PhysicalExpr` + moving `EstimateTableRowWidthBytes` & adding `AdaptiveJoinCostSpec` on `PhysicalIndexNestedLoopJoinNode`), Approach A provides **linker-enforced isolation** so `rocksql_execution` literally cannot reference `binder/`, `parser/`, `logical_plan.hpp`, or `optimizer/`, while deferring high-risk logical subquery and cost-model unification cleanly to Wave 5.

---

## 4. Detailed Architecture & Component Design

### 4.1 Full-Stack Acyclic CMake Library DAG (14 Static Libraries, `rocksql_core` Deleted)

```mermaid
flowchart TD
    COMMON["rocksql_common"]
    RUNTIME["rocksql_runtime"]
    FUNC["rocksql_function"]
    PARSER["rocksql_parser (PRIVATE libpg-query)"]
    STORAGE["rocksql_storage (PRIVATE RocksDB)"]
    TXN["rocksql_txn"]
    CATALOG["rocksql_catalog (PRIVATE protobuf)"]
    PHYS["rocksql_physical_plan"]
    EXEC["rocksql_execution"]
    BINDER["rocksql_binder"]
    PLANNER["rocksql_planner"]
    OPT["rocksql_optimizer"]
    DDL["rocksql_ddl"]
    SERVER["rocksql_server (PRIVATE CLI11, asio)"]

    RUNTIME --> COMMON
    FUNC --> COMMON
    PARSER --> COMMON
    STORAGE --> COMMON
    TXN --> STORAGE
    CATALOG --> TXN

    PHYS --> CATALOG
    PHYS --> FUNC
    EXEC --> PHYS
    EXEC --> RUNTIME

    BINDER --> CATALOG
    BINDER --> PARSER
    BINDER --> FUNC
    PLANNER --> BINDER
    PLANNER --> PHYS
    OPT --> PLANNER
    DDL --> OPT
    DDL --> EXEC
    SERVER --> DDL
```

**Link & Target Mapping (`CMakeLists.txt`)**:
1. **`rocksql_physical_plan`** (`PUBLIC rocksql_catalog rocksql_function`):
   - `src/planner/const_eval.cpp`
   - `src/planner/explain.cpp`
   - `src/planner/physical_expr.cpp`
   - `src/planner/physical_plan.cpp` (`JoinOutputSchema`, `EstimateTableRowWidthBytes`, non-inline `PhysicalPlanNode` helpers)
2. **`rocksql_execution`** (`PUBLIC rocksql_physical_plan rocksql_runtime`):
   - All `src/execution/**/*.cpp` (including `src/execution/expr/`, `src/execution/functions/`, `src/execution/operators/`, `src/execution/stats/`).
   - Transitively sees `rocksql_catalog`, `rocksql_txn`, `rocksql_storage`, `rocksql_function`, `rocksql_runtime`, `rocksql_common` — and **ZERO** `rocksql_binder`, `rocksql_parser`, `rocksql_planner`, or `rocksql_optimizer`.
3. **`rocksql_planner`** (`PUBLIC rocksql_binder rocksql_physical_plan`):
   - `src/planner/logical_planner.cpp`
4. **`rocksql_optimizer`** (`PUBLIC rocksql_planner`):
   - All existing `src/optimizer/*.cpp` (excluding `const_eval.cpp` moved to `rocksql_physical_plan`) PLUS `src/optimizer/physical_expr_lowering.cpp` and `src/optimizer/physical_planner.cpp` (formerly `src/planner/physical_planner.cpp`).
5. **`rocksql_ddl`** (`PUBLIC rocksql_optimizer rocksql_execution`):
   - `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`
6. **`rocksql_server`** (`PUBLIC rocksql_ddl`; `PRIVATE CLI11::CLI11 asio::asio`):
   - All `src/server/*.cpp` and `src/server/wire/*.cpp`.
7. **Executables**:
   - `rocksql-server`: `PRIVATE rocksql_server`
   - `rocksql_unit_tests`: `PRIVATE rocksql_server asio::asio GTest::gtest_main` (preserving `SYSTEM PRIVATE RocksDB::rocksdb` `INTERFACE_INCLUDE_DIRECTORIES`)
   - `rocksql_integration_tests`: `PRIVATE rocksql_server GTest::gtest_main` (preserving `SYSTEM PRIVATE RocksDB::rocksdb` `INTERFACE_INCLUDE_DIRECTORIES`)
   - `sqllogictest_suite`: `PRIVATE rocksql_server GTest::gtest_main`

---

### 4.2 Shared Expression Enums (`src/common/expr_enums.hpp`) & `ScalarFuncEvalFn`

1. **Create `src/common/expr_enums.hpp`** (std-only header in `rocksql_common`) containing:
   - `UnaryOp` (`PLUS`, `MINUS`)
   - `BinaryOp` (all 30 operators from `binder/bound_expr.hpp:117-153`)
   - `BoolOp` (`AND`, `OR`, `NOT`)
   - `NullTestOp` (`IS_NULL`, `IS_NOT_NULL`)
   - `SubqueryKind` (all 6 kinds from `binder/bound_expr.hpp:101-108`: `EXISTS`, `SCALAR`, `IN_SUBQUERY`, `ANY_SUBQUERY`, `ALL_SUBQUERY`, `ARRAY`)
   - `OnConflictAction` (`NONE`, `DO_NOTHING`, `DO_UPDATE`) and `OnConflictArbiterKind` (`ANY_UNIQUE = 0`, `PRIMARY_KEY = 1`, `UNIQUE_INDEX = 2` — matching `binder/bound_stmt.hpp:767-771` verbatim!)
   - `SetOpKind`, `WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude`
   - `VisitControl` (`CONTINUE`, `SKIP_CHILDREN`, `STOP` — shared cleanly between `bound_expr_visitor.hpp` and `physical_expr_visitor.hpp`)
   - `parser/ast_enums.hpp` includes `common/expr_enums.hpp` and preserves `namespace ast { using SetOpKind = rocksql::SetOpKind; using OnConflictAction = rocksql::OnConflictAction; }` for parser/AST compatibility.
   - `src/execution/` (`window_setop_operators.hpp`, `set_op.cpp`, `insert.cpp`) and `rocksql_physical_plan` (`physical_plan.hpp`, `explain.cpp`) switch from `ast::SetOpKind` / `ast::OnConflictAction` to unqualified `SetOpKind` / `OnConflictAction` from `common/expr_enums.hpp` and drop `#include "parser/ast_enums.hpp"`.
2. **Decouple `ScalarFuncEvalFn` (`src/function/scalar_function.hpp`)**:
   - Change signature to:
     ```cpp
     using ScalarFuncEvalFn = Status (*)(LogicalType return_type,
                                         const std::vector<Vector>& arg_vecs,
                                         bool all_const, size_t count,
                                         Vector* out, const ExecContext* ctx);
     ```
   - Update `RunScalarRowLoop`, `EvalAlwaysNullRow`, `EvalConstMetadataRow`, `RunVolatileRowLoop`, `RunVolatileSequenceLoop`, all 9 scalar kernel files (`sf.return_type` -> `return_type`), and `ExpressionExecutor`.
   - Delete `struct BoundScalarFuncExpr;` from `src/function/scalar_function.hpp` and `#include "binder/bound_expr.hpp"` from `function_eval_helpers.hpp` and `sequence_kernels.cpp`.

---

### 4.3 `PhysicalExpr` IR, Visitor, Equality & Physical Operator Specs

1. **`src/planner/plan_types.hpp`** (in `rocksql_physical_plan`, zero `binder/` includes):
   - `ColumnSchema`, `ExtractSchemaTypes`, `JoinOutputSchema(JoinType, std::span<const ColumnSchema>, std::span<const ColumnSchema>)` (extracted from `LogicalJoin::JoinOutputSchema`).
   - `EstimateTableRowWidthBytes(const TableCatalogEntry& table, const std::optional<TableStats>& stats)` (pure catalog + `DefaultTypeWidthBytes` helper shared by `CostModel` and `AdaptiveInljProbeOp`, preserving live runtime `TableStats` estimation on cached generic plans!).
   - `MultiIndexCombineOp`, `PartitionedTopNFunc`, `RowLockPlanTarget`, `kMinParallelIndexPointKeys`.
   - `AdaptiveJoinCostSpec` (stored on **`PhysicalIndexNestedLoopJoinNode`**, populated from `opt_ctx.config.cost` + `CostModel::kDefaultTableRows` during physical lowering):
     ```cpp
     struct AdaptiveJoinCostSpec {
       double default_table_rows = 1000.0;
       double seq_page_cost = 1.0;
       double random_page_cost = 4.0;
       double index_covering_row_cost = 0.05;
       double inlj_probe_setup_cost = 0.25;
       double hash_build_row_cost = 0.04;
       double hash_probe_row_cost = 0.02;
       double spill_io_penalty = 0.15;
     };
     ```
   - Parameterized index-scan templates `IndexKeyBoundT<ExprT>`, `IndexScanRangeT<ExprT>`, `IndexScanSpecT<ExprT>` (`using IndexScanSpec = IndexScanSpecT<BoundExpr>;` in `logical_plan.hpp` and `using PhysicalIndexScanSpec = IndexScanSpecT<PhysicalExpr>;` in `physical_plan.hpp`).

2. **`src/planner/physical_expr.hpp` & `src/planner/physical_expr.cpp`** (zero `binder/` includes):
   - Strictly **13 executable `PhysicalExprKind` variants** (dropping `GROUPING_FUNC`, `AGGREGATE`, and `WINDOW`):
     1. `CONSTANT` (`PhysicalConstantExpr`: `value`)
     2. `PARAM` (`PhysicalParamExpr`: `param_idx`)
     3. `COLUMN_REF` (`PhysicalColumnRefExpr`: `col_idx`, `col_name`) — **no `ColumnBinding`**
     4. `OUTER_COLUMN_REF` (`PhysicalOuterColRefExpr`: `outer_depth`, `outer_col_idx`, `col_name`) — **no `ColumnBinding`**
     5. `UNARY` (`PhysicalUnaryExpr`: `op`, `arg`)
     6. `BINARY` (`PhysicalBinaryExpr`: `op`, `left`, `right`)
     7. `BOOL` (`PhysicalBoolExpr`: `op`, `args`)
     8. `NULL_TEST` (`PhysicalNullTestExpr`: `op`, `arg`)
     9. `CAST` (`PhysicalCastExpr`: `arg`)
     10. `CASE` (`PhysicalCaseExpr`: `whens[{cond, result}]`, `else_expr`)
     11. `COALESCE` (`PhysicalCoalesceExpr`: `args`)
     12. `SCALAR_FUNC` (`PhysicalScalarFuncExpr`: `const ScalarFunction* func`, `args`)
     13. `SUBQUERY` (`PhysicalSubqueryExpr`: `sub_kind`, `test_expr`, `is_correlated`, `subquery_id`, `std::shared_ptr<const PhysicalPlanNode> compiled_plan`, `compare_op`) — **no `BoundSelect`, no `outer_col_bindings`!**
         - `AllocatePhysicalSubqueryId()` uses its own process-wide `std::atomic<uint64_t>` in `physical_expr.cpp`.
         - `PhysicalSubqueryExpr::Clone()` preserves `subquery_id` and shares `compiled_plan` in O(1).
         - Remove `compiled_plan` (and `struct PhysicalPlanNode;` forward decl) from `BoundSubqueryExpr` in `src/binder/bound_expr.hpp`.
   - Standalone physical operator spec structs:
     - `PhysicalOrderByItem` (`expr`, `is_desc`, `nulls_first`)
     - `PhysicalAggSpec` (`const AggregateFunction* func`, `return_type`, `args`, `is_star`, `is_distinct`, `filter_expr`)
     - `PhysicalWindowFrameBound` (`kind`, `offset_expr`), `PhysicalWindowFrame` (`mode`, `start`, `end`, `exclude`), `PhysicalWindowSpec` (`win_kind`, `agg_func`, `return_type`, `is_star`, `args`, `filter_expr`, `frame` — **intentionally dropping unused per-window `partition_by` and `order_by`**, which live solely on `PhysicalWindowNode`, preventing double subquery lowering and duplicate `InitPlan`/`SubPlan` labels!)
     - `PhysicalCheckConstraint` (`name`, `expr`)
     - `PhysicalUpdateAssignment` (`col_idx`, `value`)
     - `PhysicalOnConflict` (`action`, `arbiter_kind`, `arbiter_index_id`, `assignments`, `where_expr` — matching `BoundOnConflict` verbatim while dropping binder-only `excluded_table_index`)
     - `PhysicalFkCascadeTableExprs` (`check_constraints`, `col_defaults`) and `PhysicalFkCascadeExprMap = ankerl::unordered_dense::map<uint32_t, PhysicalFkCascadeTableExprs>` (preserving `ankerl::unordered_dense::map`)
   - `PhysicalExprEquals(const PhysicalExpr& a, const PhysicalExpr& b)` (replacing `BoundExprEquals` in `execution/pipeline_builder_analytics.cpp:70`) and clone helpers in `physical_expr.cpp`.

3. **`src/planner/physical_expr_visitor.hpp`** & **`ForEachPhysicalNodeExpr`** (`src/planner/physical_plan.hpp`):
   - Exhaustive 13-arm `ForEachPhysicalChildExpr` / `ForEachPhysicalChildExprMut` (no `default:`), `VisitPhysicalExpr`, `VisitPhysicalExprMut`, `AnyPhysicalExpr`, `TransformPhysicalExpr`.
   - **Critical invariant on `ForEachPhysicalNodeExpr`**: because `PhysicalAggSpec` and `PhysicalWindowSpec` are standalone structs (not `PhysicalExpr` subclasses), `ForEachPhysicalNodeExpr` MUST explicitly visit:
     - `PhysicalHashAggNode` / `PhysicalStreamAggNode`: `group_by`, every `agg.args[i]`, and `agg.filter_expr`.
     - `PhysicalWindowNode`: `partition_by`, `order_by[i].expr`, every `w.args[i]`, `w.filter_expr`, `w.frame.start.offset`, and `w.frame.end.offset`.
     - All other `PhysicalPlanNode` expression fields (including `PhysicalIndexScanSpec` range bounds, `PhysicalOnConflict::{assignments, where_expr}`, `PhysicalInsert`/`Update`/`Delete` `check_constraints`, `PhysicalUpdate::assignments`, etc.).
   - `src/planner/physical_plan.hpp` adds direct `#include "function/table_function.hpp"` and drops `#include "binder/bound_expr.hpp"`, `"binder/bound_stmt.hpp"`, and `"planner/logical_plan.hpp"`.

4. **`src/planner/const_eval.{hpp,cpp}`** (moved from `src/optimizer/const_eval.{hpp,cpp}`):
   - Signature updated to `using ConstEvalFn = Result<Value> (*)(const PhysicalExpr& expr, const std::vector<Value>* params, const TimeZoneSpec* tz);`.
   - `execution/functions/builtin_kernels.cpp` includes ONLY `planner/const_eval.hpp` and `planner/physical_expr.hpp` (ZERO `binder/` and ZERO `optimizer/` includes!).

---

### 4.4 Lowering Layer (`src/optimizer/physical_expr_lowering.{hpp,cpp}`), Physical Costing & Breaking `optimizer <-> planner`

1. **Break `optimizer <-> planner` SCC**:
   - Create `src/planner/logical_planner.hpp` (`LogicalPlanner::CreateLogicalPlan(const BoundStatement&)`) in `rocksql_planner`; delete dead `#include "optimizer/optimizer.hpp"` from `src/planner/logical_planner.cpp:33`.
   - Move `src/planner/physical_lowering_helpers.hpp`, `src/planner/physical_planner.cpp`, and `src/planner/planner.hpp` into `src/optimizer/`:
     - `src/optimizer/planner.hpp` exposes `class Planner` (`CreateLogicalPlan` -> `LogicalPlanner::CreateLogicalPlan`, `OptimizeLogicalPlan` -> `Optimizer::Optimize`, `CreatePhysicalPlan` -> `PhysicalOptimizer::Optimize`, `FormatExplain` -> `FormatExplainTree`), preserving 100% call-site compatibility across `ddl/`, `server/`, and tests (callers only change `#include "planner/planner.hpp"` -> `#include "optimizer/planner.hpp"`).
     - Move `Planner::FormatExplain` body from `src/planner/explain.cpp:1859` into `src/optimizer/physical_planner.cpp` so `explain.cpp` has zero reference to `class Planner`.
   - Delete dead `#include "planner/planner.hpp"` from `src/optimizer/correl_analysis.cpp:25`.

2. **Expression & Spec Lowering (`src/optimizer/physical_expr_lowering.{hpp,cpp}`)**:
   - `LowerBoundExprToPhysical(const BoundExpr& expr, const SlotMap& slots, const LowerContext& ctx)`:
     - Resolves `BoundColumnRefExpr::binding` -> `PhysicalColumnRefExpr::col_idx`.
     - Resolves `BoundOuterColRefExpr` -> `PhysicalOuterColRefExpr(outer_depth, outer_col_idx)`.
     - **Correlated subquery safety (Design Call)**: Deep-clones `sub.subquery` (`BoundSelect::Clone()`) into a local mutable copy, applies `ResolveSubqueryOuterSlots` to pre-stamp outer slot indices (matching today's proven behavior and avoiding any `outer_depth` shift hazards if nested `SubqueryDecorrelate` inserts `LogicalDependentJoin`s!), compiles it via `lctx.compile_subquery`, allocates a fresh `PhysicalSubqueryExpr::subquery_id`, and drops the cloned `BoundSelect` immediately — never mutating the input `const LogicalPlanNode`.
     - Companion helpers lower `BoundAggExpr` -> `PhysicalAggSpec`, `BoundWindowExpr` -> `PhysicalWindowSpec` (dropping redundant per-window `partition_by`/`order_by`), `BoundOrderByItem` -> `PhysicalOrderByItem`, `BoundCheckConstraint` -> `PhysicalCheckConstraint`, `BoundUpdateAssignment` -> `PhysicalUpdateAssignment`, `BoundOnConflict` -> `PhysicalOnConflict`, `IndexScanSpec` -> `PhysicalIndexScanSpec`, and `FkCascadeExprMap` -> `PhysicalFkCascadeExprMap`.
     - `PhysicalOptimizer` lowers `ins.fk_cascade_exprs` / `upd.fk_cascade_exprs` / `del.fk_cascade_exprs` -> `PhysicalFkCascadeExprMap` and populates `PhysicalIndexNestedLoopJoinNode::cost_spec` from `opt_ctx.config.cost` + `CostModel::kDefaultTableRows`.
   - `LowerSimpleBoundExprToPhysical(const BoundExpr& expr)`:
     - Standalone lowering for subquery-free / outer-ref-free bound expressions (`COLUMN_REF` uses pre-resolved `col_idx`), rejecting `SUBQUERY` / `OUTER_COLUMN_REF` / `AGGREGATE` / `WINDOW` / `GROUPING_FUNC` with `Status::Error`.
     - Used by `src/optimizer/constant_folding.cpp` (`TryFoldViaExecutor` lowers constant `BoundExpr` -> `PhysicalExpr` before calling `DefaultConstEvalFn()`) and `src/ddl/alter_table_executor.cpp` (`EvalSingleRowExpr` for `CHECK`, `DEFAULT`, `ALTER COLUMN ... USING`).

3. **Physical-Side Costing, Selectivity & Runtime Filter Pushdown (`src/optimizer/`)**:
   - **Selectivity (`selectivity_internal.hpp`, `selectivity_{scalar,extended,join_index}.cpp`, `selectivity_estimator.hpp`)**:
     - Extend the existing `PhysicalColLookup` / `LogicalColLookup` traits with `ExprTraits<BoundExpr>` (on `LogicalColLookup`) and `ExprTraits<PhysicalExpr>` (on `PhysicalColLookup`), plus templated shared helpers (`UnwrapCastColumnRefT`, `CollectAndConjunctViewsT`, `ResolveConstantOrSampleParamT`, `EstimateSelectivityT`, `ApplyFilterPinnedConstantsT`, `EstimateMultiColDistinctRowsT`, `EstimateIndexSpecSelectivityT`, `EstimateInljPerProbeRowsT`, `EstimateJoinStepT`, `ApplyIndexSpecPinnedConstantsT`, `ProjectColumnStatSourceT`).
     - Keep existing `BoundExpr*` public overloads on `CostModel` intact for logical passes and existing cost unit tests (`stats_cost_test`, `phase4_3a`, `phase4_3b`, `reverse_scan_test`), and expose matching `PhysicalExpr*` / `PhysicalIndexScanSpec` overloads consumed by `cost_model_physical.cpp`.
   - **Physical Cost Model (`cost_model_physical.cpp`) & Runtime Filter Pushdown (`runtime_filter_pushdown.cpp`)**:
     - Migrate `cost_model_physical.cpp` (1,740 LOC) and `runtime_filter_pushdown.cpp` (692 LOC) onto `PhysicalExpr`, `PhysicalAggSpec`, `PhysicalWindowSpec`, `PhysicalOrderByItem`, `PhysicalIndexScanSpec`, and `VisitPhysicalExpr` / `AnyPhysicalExpr` — preserving every formula and heuristic bit-for-bit identically.

---

### 4.5 Execution, DDL, Server & EXPLAIN Migration

1. **`src/planner/explain.{hpp,cpp}`**:
   - `explain.hpp` includes only `planner/physical_plan.hpp` (dropping `planner/planner.hpp`).
   - `explain.cpp` drops all `binder/` includes and formats `PhysicalExpr` / `PhysicalAggSpec` / `PhysicalWindowSpec` / `PhysicalOrderByItem` directly. Uncompiled `PhysicalSubqueryExpr` fallback formats `"<subplan>"`.
2. **`src/execution/` (all 27 files)**:
   - Migrate `ExpressionExecutor`, `src/execution/expr/*`, `FkEnforcer`, `AdaptiveInljProbeOp` (using `PhysicalIndexNestedLoopJoinNode::cost_spec` + `EstimateTableRowWidthBytes` with live `TableStats`), `Pipeline`, `PipelineBuilder*`, `AqeSafetyGates`, `OlapPlanClassifier`, and all operator headers/TUs to `PhysicalExpr` + `Physical*Spec`.
   - Delete all 33 `#include "binder/..."` lines, the 2 `optimizer/` files' includes, the 1 `parser/ast_enums.hpp` include, and all 4 `planner/logical_plan.hpp` includes from `src/execution/`.
3. **`src/ddl/alter_table_executor.cpp`**:
   - Uses `LowerSimpleBoundExprToPhysical` inside `EvalSingleRowExpr` and constructs `PhysicalCastExpr` / `PhysicalConstantExpr` / `PhysicalBinaryExpr` directly in `TryConvertForFkLookup`.
4. **`src/server/plan_cache_manager.cpp`**:
   - Updates `CollectPlanMaxIndexCreatedCommitTs` (`L67-70`) to walk `PhysicalPlanNode` via `ForEachPhysicalNodeExpr` + `VisitPhysicalExpr`.

---

### 4.6 Compile-Firewall Rule `2v` & Zero-SCC Enforcement (`scripts/check_layer_deps.py`)

1. **Lower module SCC ceiling to `0`** (`len(sccs) == 0` — strictly acyclic module graph across all 13 `src/<module>/` directories!).
2. **Add deleted headers to Rule `2h` `dead_headers`**: `planner/planner.hpp`, `planner/physical_lowering_helpers.hpp`, `optimizer/const_eval.hpp`.
3. **Add Rule `2v`**:
   - `src/execution/`: **ZERO** transitive includes of `binder/`, `parser/`, `optimizer/`, `ddl/`, `server/`, or `planner/{logical_plan,logical_plan_visitor,logical_planner}.hpp`.
   - `src/planner/`: **ZERO** transitive includes of `optimizer/`, `execution/`, `ddl/`, or `server/`.
   - `rocksql_physical_plan` files (`planner/{plan_types,physical_expr,physical_expr_visitor,physical_plan,explain,const_eval}.{hpp,cpp}`): **ZERO** transitive includes of `binder/`, `parser/`, `planner/{logical_plan,logical_plan_visitor,logical_planner}.hpp`, `optimizer/`, `execution/`, `ddl/`, or `server/`.

---

## 5. Verification Plan

1. **Compile-Firewall & Zero-SCC Gate**:
   - `python3 scripts/check_layer_deps.py` passes Rules `2a`–`2v` and reports **`none (acyclic module graph)` (0 SCCs)**.
   - Zero warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan` across all **14 static libraries** and 4 executables.
2. **Test Suite Migration & New Coverage**:
   - Update all affected unit/integration tests: ~30 `planner/planner.hpp` -> `optimizer/planner.hpp` includes, ~10 direct `ExpressionExecutor` unit tests (including `params_binding_test.cpp` and `function_registry_test.cpp`), ~20 `Physical*Node` inspection/construction tests, ~15 direct physical operator unit tests, and `phase4_5b_psp_cache_test.cpp`.
   - Add dedicated tests verifying:
     - `PhysicalExpr` cloning, `PhysicalExprEquals`, 13-kind `VisitPhysicalExpr` exhaustiveness, `PhysicalSubqueryExpr` `subquery_id` preservation + O(1) `compiled_plan` sharing, and `LowerSimpleBoundExprToPhysical` rejection of subqueries/outer refs.
     - `ForEachPhysicalNodeExpr` discovers subqueries inside `PhysicalAggSpec::{args, filter_expr}` and `PhysicalWindowSpec::{args, filter_expr, frame.start.offset, frame.end.offset}`.
     - `PhysicalIndexNestedLoopJoinNode::cost_spec` honors custom session `OptimizerContext::config.cost` values while preserving live `TableStats` width estimation.
     - `PhysicalFkCascadeExprMap` lowering and multi-hop `ON DELETE SET DEFAULT` / `CHECK` enforcement.
3. **Full Sequential Regression & Sanitizer Gates**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - `ctest --preset asan-ubsan` across expression, physical plan, explain, selectivity/cost, subquery, FK/ALTER DDL, adaptive join, parallel execution, and Phase 5/6 suites (0 errors, 0 leaks).
   - `ctest --preset tsan` across parallel execution, concurrent function bootstrap, subqueries, and HTAP suites (0 data races).

---

## 6. Verification Summary

All 4 sequential verification gates passed on commit `9ebc05b` (after whole-branch adversarial review and review-fix commit `4c45c4d`):

1. **Compile-Firewall & Zero-SCC Gate**:
   - `python3 scripts/check_layer_deps.py`: **PASS** (Rules `2a`–`2v`, `0` module SCCs — `none (acyclic module graph)`, `171` headers / `198` TUs).
   - `CMakeLists.txt`: `rocksql_core` deleted; 14 strictly acyclic static libraries (`rocksql_common`, `rocksql_storage`, `rocksql_txn`, `rocksql_catalog`, `rocksql_parser`, `rocksql_runtime`, `rocksql_function`, `rocksql_binder`, `rocksql_physical_plan`, `rocksql_execution`, `rocksql_planner`, `rocksql_optimizer`, `rocksql_ddl`, `rocksql_server`) with `rocksql_execution` linking strictly `PUBLIC rocksql_physical_plan rocksql_runtime`.
   - Zero compiler warnings (`-Wall -Wextra -Wpedantic`) across `default`, `asan-ubsan`, and `tsan`.
2. **Full Default Regression Suite**:
   - `ctest --preset default -LE e2e --output-on-failure -j4`: **897/897 PASSED (100%)** — `607` unit, `270` integration, `20` SLT.
   - `ctest --preset default -L e2e --output-on-failure`: **1/1 PASSED (100%)** (`e2e_pytest`).
3. **ASan + UBSan Sanitizer Gate**:
   - `cmake --build --preset asan-ubsan -j8`: **0 warnings**.
   - Targeted ASan+UBSan `ctest` (expressions, `PhysicalExprTest`, subqueries, explain, column bindings, selectivity/cost, FK/ALTER DDL, adaptive join, parallel execution, Phase 4/5/6 suites): **211/211 PASSED (100%)**, 0 memory errors, 0 UB, 0 leaks.
4. **TSan Concurrency Gate**:
   - `cmake --build --preset tsan -j8`: **0 warnings**.
   - Targeted TSan `ctest` (concurrent function bootstrap, subqueries, parallel execution, radix finalize, paged window, runtime filters, FK concurrency, HTAP suites): **100/100 PASSED (100%)**, 0 data races.
