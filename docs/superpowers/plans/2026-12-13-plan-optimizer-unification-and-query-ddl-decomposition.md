# Plan IR / Optimizer Unification & Query/DDL God-File Decomposition (Part B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` (recommended) or `superpowers:subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the full-repository modularization by:
1. Separating pure binder-free Physical Plan IR into `src/plan/` (`rocksql_plan`) and unifying ALL logical planning & query optimization (`logical_plan*`, `logical_planner*`, `Planner`, `point_planner`, `psp_dispatcher`, plus `analysis/`, `rewrites/`, `cbo/`, `physical/`) into `src/optimizer/` (`rocksql_optimizer`) — retiring `src/planner/` and eliminating the 1-file `rocksql_planner` micro-library (14 → 13 coarse static libraries, `0 SCCs`).
2. Decomposing the remaining 9 Query/DDL god files ≥ 2,500 LOC (totaling 27,540 LOC across `ddl`, `execution`, `binder`, and `optimizer`) into cohesive translation units strictly ≤ 1,500 LOC (target ≤ 1,200–1,350 LOC).
3. Adding a lightweight, non-blocking `> 2,500 LOC` `[WARN]` hygiene check (zero whitelist) to `scripts/check_layer_deps.py`, syncing architecture docs, and running full-repository verification.

**Architecture:**
- **Final 13-library acyclic CMake DAG (`0 SCCs`)**:
  ```text
  rocksql_common
    ├── rocksql_parser
    └── rocksql_storage
          └── rocksql_txn
                └── rocksql_catalog
                      ├── rocksql_columnar
                      └── rocksql_function
                            ├── rocksql_plan          (src/plan/*; pure Physical Plan IR, zero binder/parser/optimizer deps)
                            │     └── rocksql_execution (+ rocksql_columnar)
                            └── rocksql_binder        (+ rocksql_parser)
                                  └── rocksql_optimizer (+ rocksql_plan; unified logical planning + RBO/CBO + physical lowering)
                                        └── rocksql_ddl (+ rocksql_execution)
                                              └── rocksql_server
  ```
- **Zero pointless churn**: `src/execution/operators/` and `src/server/` stay in place (no micro-library proliferation, no `rocksql_engine` split).
- **Private internal headers**: Every newly introduced `*_internal.hpp` is strictly confined to its sibling `.cpp` TUs via `scripts/check_layer_deps.py` Rule 2ac (covering `src/`, `tests/`, and `benchmarks/`).

**Tech Stack:** C++20, CMake + Ninja, GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`).

**Spec:** [`docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md`](../specs/2026-12-13-full-repo-modularization-design.md) (§5.3.C, §5.4 remaining 9 Batch-1 items #2, #3, #4, #6, #12, #15, #16, #17, #18).

**Global Constraints:**
- **Zero behavior change**: Every task is a pure structural reorganization or decomposition preserving exact SQL/optimizer/execution semantics.
- **Strict line-count target on split files**: Every newly split `.cpp` file MUST be strictly ≤ 1,500 LOC (target ≤ 1,200–1,350 LOC), verified via `wc -l` before committing each task.
- **No hard line-count ratchet / no whitelist**: Per user preference, `scripts/check_layer_deps.py` emits a non-blocking `[WARN]` only for `src/**/*.cpp` > 2,500 LOC (exit code 0, zero whitelist maintenance).
- **RockSQL C++20 style conventions** (`docs/development-and-conventions.md`): Accurate file-header banners, logical blank lines, detailed comments, alphabetically sorted canonical `src/`-relative `#include "..."` directives (Rule 2ab), zero `dynamic_cast`, zero `std::unordered_{map,set}` in `src/optimizer/` (Rule 2x).
- **Grouped conventional commits**: 1 commit per logical milestone/decomposed file (11–12 clean commits total); NEVER use `phase*` labels in commit messages or filenames.
- **Sandbox command note**: `python3 scripts/check_layer_deps.py`, `wc -l`, and non-socket `ctest` run sandboxed; `cmake --build` (vcpkg outside workspace) and `git add`/`git commit` run with `BypassSandbox: true`.

**Review Focus (5 Concrete Failure Modes Pinned to Tasks):**
1. **`src/plan/` compile-firewall purity & `src/planner/` complete retirement (Task 1):** Verify zero remaining files under `src/planner/`, zero `#include "planner/..."` across `src/`, `tests/`, and `benchmarks/`, zero `binder/`/`parser/`/`optimizer/`/`execution/` leaks inside `src/plan/`, and `rocksql_execution` linking strictly `rocksql_plan` + `rocksql_columnar` (Rule 2v & Rule 2w updated cleanly).
2. **`src/optimizer/` subdirectory migration & firewall rule alignment (Tasks 1, 5, 8, 9, 10):** Moving optimizer files into `analysis/`, `rewrites/`, `cbo/`, `physical/` MUST update Rules 2u, 2x (`value_domain.hpp`/`expr_properties.hpp` privacy & `std::unordered_*` zero-regression scan), 2y (`phys_lowering_tus` & `StorageAccessPath` single-definition check in `plan/plan_types.hpp`), and 2z in `scripts/check_layer_deps.py` so zero checks silently go dead on old paths!
3. **`src/optimizer/` `ankerl::unordered_dense` invariant (Tasks 5, 8, 9, 10):** Rule 2x forbids `std::unordered_map` / `std::unordered_set` anywhere under `src/optimizer/` — every split file and `*_internal.hpp` under `src/optimizer/` MUST stay 100% on `ankerl::unordered_dense`.
4. **Private `*_internal.hpp` confinement & ODR hygiene (Tasks 2–10):** All new private headers (`alter_table_internal.hpp`, `decorrelate_internal.hpp`, `index_scan_internal.hpp`, `join_order_internal.hpp`, `logical_properties_internal.hpp`, plus existing `expr_internal.hpp`, `binder_internal.hpp`, `physical_optimizer_internal.hpp`) must have clean inline/out-of-line separation and be locked in Rule 2ac across `src/`, `tests/`, and `benchmarks/`.
5. **Zero-warning `> 2,500 LOC` repo baseline (Task 11):** After all 9 splits complete, the new non-blocking `> 2,500 LOC` `[WARN]` check in `scripts/check_layer_deps.py` MUST report **0 warnings** across the entire `src/**/*.cpp` tree.

---

## Task Inventory Summary (11 Tasks)

| Task | Scope / Current God File | Current LOC | Target Layout / Split Units (each ≤ 1,500 LOC) | CMake Library |
|---:|---|---:|---|---|
| 1 | `src/planner/` → `src/plan/` + unified `src/optimizer/{analysis,rewrites,cbo,physical}/` | — | 11 pure IR files in `src/plan/` (`rocksql_plan`); 5 logical planner files + 62 optimizer files unified in `src/optimizer/` (`rocksql_optimizer`); `src/planner/` & `rocksql_planner` deleted (14 → 13 libs) | `rocksql_plan`, `rocksql_optimizer` |
| 2 | `src/ddl/alter_table_executor.cpp` | 4,101 | `alter_table_helpers.cpp` (~850), `alter_table_rewrite.cpp` (~670), `alter_table_columns.cpp` (~1,320), `alter_table_constraints.cpp` (~1,280) + `alter_table_internal.hpp` | `rocksql_ddl` |
| 3 | `src/execution/expression_executor.cpp` | 3,633 | `expr/expr_scalar_helpers.cpp` (~1,080), `expr/expr_eval_nodes.cpp` (~1,320), `expression_executor.cpp` (~1,230) (reusing `expr/expr_internal.hpp`) | `rocksql_execution` |
| 4 | `src/binder/bind_select.cpp` | 3,545 | `bind_from_join.cpp` (~1,020), `bind_cte.cpp` (~1,150), `bind_select.cpp` (~1,380) (reusing `binder_internal.hpp`) | `rocksql_binder` |
| 5 | `src/optimizer/rewrites/subquery_decorrelate.cpp` | 3,133 | `subquery_extract.cpp` (~1,260), `dependent_join_unnest.cpp` (~1,050), `dependent_join_pushdown.cpp` (~860) + `decorrelate_internal.hpp` | `rocksql_optimizer` |
| 6 | `src/execution/operators/index_scan.cpp` | 2,783 | `index_scan_bounds.cpp` (~1,100), `index_scan.cpp` (~1,150), `index_scan_parallel.cpp` (~580) + `index_scan_internal.hpp` | `rocksql_execution` |
| 7 | `src/binder/bind_expr.cpp` | 2,534 | `bind_expr.cpp` (~1,280), `bind_expr_ops.cpp` (~1,270) (reusing `binder_internal.hpp`) | `rocksql_binder` |
| 8 | `src/optimizer/cbo/join_order.cpp` | 2,547 | `join_order_pricing.cpp` (~1,350), `join_order_dphyp.cpp` (~1,220) + `join_order_internal.hpp` | `rocksql_optimizer` |
| 9 | `src/optimizer/physical/physical_optimizer.cpp` | 2,545 | `physical_scan_candidates.cpp` (~1,150), `physical_optimizer.cpp` (~1,400) (reusing `physical_optimizer_internal.hpp`) | `rocksql_optimizer` |
| 10 | `src/optimizer/analysis/logical_properties.cpp` | 2,503 | `predicate_properties.cpp` (~1,180), `logical_properties.cpp` (~1,350) + `logical_properties_internal.hpp` | `rocksql_optimizer` |
| 11 | `> 2,500 LOC` `[WARN]` + Docs Sync + Full Verification | — | Non-blocking warning in `check_layer_deps.py`, sync `docs/architecture.md`, `README.md`, `development-and-conventions.md`, modularization spec; full build & `ctest` | — |

---

## Task 1: Separate Pure `src/plan/` IR & Unify `src/optimizer/` (14 → 13 Libraries)

**Files:**
- Move `src/planner/{plan_types.hpp,physical_expr.{hpp,cpp},physical_expr_visitor.hpp,physical_plan.{hpp,cpp},point_plan.hpp,const_eval.{hpp,cpp},explain.{hpp,cpp}}` → `src/plan/` (11 files)
- Move `src/planner/{logical_plan.hpp,logical_plan_visitor.hpp,logical_planner.{hpp,cpp},planner_internal.hpp}` → `src/optimizer/` (5 files)
- Remove empty `src/planner/` directory
- Organize `src/optimizer/` internal files into 4 subdirectories (keeping top-level entrypoints `planner.hpp`, `optimizer.hpp`, `optimizer.cpp`, `optimizer_context.hpp`, `optimizer_internal.hpp`, `logical_plan.hpp`, `logical_plan_visitor.hpp`, `logical_planner.{hpp,cpp}`, `planner_internal.hpp`, `point_planner.{hpp,cpp}`, `psp_dispatcher.{hpp,cpp}` at `src/optimizer/` root):
  - `src/optimizer/analysis/`: `correl_analysis.{hpp,cpp}`, `equivalence_class.{hpp,cpp}`, `expr_properties.{hpp,cpp}`, `logical_properties.{hpp,cpp}`, `physical_properties.{hpp,cpp}`, `value_domain.{hpp,cpp}`
  - `src/optimizer/rewrites/`: `column_pruning.cpp`, `constant_folding.cpp`, `constraint_rewrites.{hpp,cpp}`, `cte_cost_optimizer.{hpp,cpp}`, `eager_aggregation.{hpp,cpp}`, `in_list_rewrite.cpp`, `outer_join_simplify.{hpp,cpp}`, `param_substitution.cpp`, `partitioned_topn.{hpp,cpp}`, `predicate_pushdown.cpp`, `runtime_filter_pushdown.cpp`, `subquery_decorrelate.cpp`
  - `src/optimizer/cbo/`: `cost_model.hpp`, `cost_model_internal.hpp`, `cost_model_logical.cpp`, `cost_model_physical.cpp`, `join_hypergraph.{hpp,cpp}`, `join_order.cpp`, `selectivity_estimator.hpp`, `selectivity_extended.cpp`, `selectivity_internal.hpp`, `selectivity_join_index.cpp`, `selectivity_scalar.cpp`
  - `src/optimizer/physical/`: `index_selection.cpp`, `index_selection_internal.hpp`, `inlj_selection.cpp`, `physical_expr_lowering.{hpp,cpp}`, `physical_join_lowering.cpp`, `physical_lowering_helpers.hpp`, `physical_optimizer.{hpp,cpp}`, `physical_optimizer_internal.hpp`, `physical_ordered_agg.cpp`, `physical_planner.cpp`
- Modify: `CMakeLists.txt` (rename `rocksql_physical_plan` → `rocksql_plan`, remove `rocksql_planner`, link `rocksql_optimizer` directly against `rocksql_binder` + `rocksql_plan`, update all test/benchmark target links)
- Modify: `#include` directives across `src/`, `tests/`, and `benchmarks/`
- Modify: `scripts/check_layer_deps.py` (update `DOMAIN_MODULES` `planner` → `plan`, update Rules 2u, 2v, 2w, 2x, 2y, 2z, and assert `src/planner` does not exist)

- [ ] **Step 1: Move files into `src/plan/` and `src/optimizer/{analysis,rewrites,cbo,physical}/` via `git mv`**
  Preserve git rename history and remove `src/planner/`.

- [ ] **Step 2: Mechanically rewrite all moved `#include` paths across `src/`, `tests/`, and `benchmarks/`**
  Use an exact path-mapping Python script and verify alphabetically sorted include order on touched files and zero remaining `"planner/..."` includes anywhere in the repo.

- [ ] **Step 3: Update `CMakeLists.txt` (14 → 13 static libraries)**
  - `rocksql_plan`: `src/plan/{const_eval,explain,physical_expr,physical_plan}.cpp`, linking `rocksql_catalog` + `rocksql_function`.
  - `rocksql_execution`: link `rocksql_plan` + `rocksql_columnar`.
  - Delete `rocksql_planner`; add `src/optimizer/logical_planner.cpp` and updated subdirectory paths to `rocksql_optimizer`, linking `rocksql_binder` + `rocksql_plan`.
  - Update test/benchmark targets that referenced `rocksql_physical_plan` or `rocksql_planner`.

- [ ] **Step 4: Update `scripts/check_layer_deps.py` Rules 2u, 2v, 2w, 2x, 2y**
  - Replace `"planner"` with `"plan"` in `DOMAIN_MODULES` and lower/upper firewall lists.
  - Rule 2v: enforce `src/plan/` zero `binder/`/`parser/`/`optimizer/`/`execution/`/`ddl/`/`server/` leaks; `src/execution/` zero `binder/`/`parser/`/`optimizer/`/`ddl/`/`server/` leaks; `src/planner/` absent on disk.
  - Rule 2w: update `rocksql_storage_txn_tests` & `rocksql_execution_tests` forbidden module sets (`"plan"`, `"optimizer"`).
  - Rule 2x: update private header paths to `optimizer/analysis/value_domain.hpp` and `optimizer/analysis/expr_properties.hpp`, and `expr_properties.{hpp,cpp}` exclusion to `optimizer/analysis/expr_properties.{hpp,cpp}`.
  - Rule 2y: update `phys_lowering_tus` to `optimizer/physical/{physical_optimizer,physical_join_lowering,physical_ordered_agg}.cpp` and `storage_access_path_defs == ["plan/plan_types.hpp"]`.

- [ ] **Step 5: Verify firewall, full build, and frontend/optimizer/execution tests**
  Run:
  ```bash
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target all rocksql_benchmarks
  ctest --test-dir build --output-on-failure -j4 -L "frontend_opt|execution" -E "MergeJoinTest\.VolatileKeyDisqualifiesMergeJoinWideningCastAndConstAlign"
  ```
  Expected: `check_layer_deps.py` PASS (0 SCCs, 0 `planner/` refs), 0 build warnings across all targets, 100% tests PASS.

- [ ] **Step 6: Commit Task 1**
  ```bash
  git add -A
  git commit -m "refactor(plan): separate pure plan IR into src/plan and unify planning inside src/optimizer"
  ```

---

## Task 2: Decompose `src/ddl/alter_table_executor.cpp` (4,101 LOC → 4 Cohesive `.cpp` Files)

**Files:**
- Create: `src/ddl/alter_table_internal.hpp`
- Create: `src/ddl/alter_table_helpers.cpp` (~850 LOC: schema/naming/snapshot guards, AST column reference/rename rewrite, 1-row expr eval, CHECK/FK probing, purity helpers)
- Create: `src/ddl/alter_table_rewrite.cpp` (~670 LOC: bounded cancellable streaming validation & spill-backed rewrite engine)
- Create: `src/ddl/alter_table_columns.cpp` (~1,320 LOC: `ADD`/`DROP`/`ALTER`/`RENAME` column action handlers, O(1) fast paths & rewrite fallbacks)
- Modify: `src/ddl/alter_table_executor.cpp` (shrink from 4,101 LOC to ~1,280 LOC: constraint/FK/index/table-rename/reloption action handlers & `ExecuteAlterTableStatement` entrypoint)
- Modify: `CMakeLists.txt` (`rocksql_ddl` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `ddl/alter_table_internal.hpp`)

- [ ] **Step 1: Inspect `src/ddl/alter_table_executor.cpp` action handlers (L1499–3911) to confirm exact column-vs-constraint cut point**
  Keep every resulting `.cpp` strictly ≤ 1,450 LOC (target ≤ 1,350 LOC).

- [ ] **Step 2: Create `alter_table_internal.hpp`, `alter_table_helpers.cpp`, `alter_table_rewrite.cpp`, `alter_table_columns.cpp`, and trim `alter_table_executor.cpp`**
  Preserve `src/ddl/alter_table_executor.hpp` untouched; maintain zero `server/` or `wire/` includes (Rule 2i) and zero raw POSIX I/O (Rule 2o).

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and ALTER TABLE / DDL tests**
  Run:
  ```bash
  wc -l src/ddl/alter_table_internal.hpp src/ddl/alter_table_{helpers,rewrite,columns,executor}.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_integration_tests rocksql_engine_unit_tests
  ctest --test-dir build --output-on-failure -R "Alter|TransactionalDdl|ColumnarDdl|Ddl"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 2**
  ```bash
  git add src/ddl/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(ddl): decompose alter_table_executor into helpers, rewrite, column, and constraint units"
  ```

---

## Task 3: Decompose `src/execution/expression_executor.cpp` (3,633 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Modify: `src/execution/expr/expr_internal.hpp` (add private declarations for shared scalar helpers & per-node evaluators)
- Create: `src/execution/expr/expr_scalar_helpers.cpp` (~1,080 LOC: scalar arithmetic & vector slot copy helpers, L45–1114)
- Create: `src/execution/expr/expr_eval_nodes.cpp` (~1,320 LOC: per-node stateful expression evaluators, L1573–2881)
- Modify: `src/execution/expression_executor.cpp` (shrink from 3,633 LOC to ~1,230 LOC: `ExpressionState`, DAG CSE collection, fused predicates, public `ExpressionExecutor` lifecycle)
- Modify: `CMakeLists.txt` (`rocksql_execution` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `execution/expr/expr_internal.hpp`)

- [ ] **Step 1: Read `src/execution/expr/expr_internal.hpp` and check existing helper declarations + includers**
  Confirm which `execution/expr/*.cpp` files include `expr_internal.hpp` so Rule 2ac covers all exact sibling owners (`expression_executor.cpp` and `expr/*.cpp`).

- [ ] **Step 2: Create `expr_scalar_helpers.cpp` and `expr_eval_nodes.cpp`, update `expr_internal.hpp`, and trim `expression_executor.cpp`**
  Keep `src/execution/expression_executor.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and expression tests**
  Run:
  ```bash
  wc -l src/execution/expr/expr_internal.hpp src/execution/expr/expr_scalar_helpers.cpp src/execution/expr/expr_eval_nodes.cpp src/execution/expression_executor.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_execution_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "ExpressionExecutorTest|ExpressionsTest|VectorExecTest|VectorKernels"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 3**
  ```bash
  git add src/execution/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(execution): decompose expression_executor into scalar helpers, node evaluators, and lifecycle"
  ```

---

## Task 4: Decompose `src/binder/bind_select.cpp` (3,545 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Modify: `src/binder/binder_internal.hpp` (declare cross-TU SELECT/FROM/CTE binder helper methods if needed)
- Create: `src/binder/bind_from_join.cpp` (~1,020 LOC: expression inspection/naming helpers + FROM relation, table function & join binders, L61–1065)
- Create: `src/binder/bind_cte.cpp` (~1,150 LOC: grouping completeness/LIMIT/alias helpers + `WITH` / `WITH RECURSIVE` AST dependency scanner & WorkTable validation/binding)
- Modify: `src/binder/bind_select.cpp` (shrink from 3,545 LOC to ~1,380 LOC: `SelectStmt` binding phases, `FOR UPDATE`/`FOR SHARE`, cross-module entrypoints)
- Modify: `CMakeLists.txt` (`rocksql_binder` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `binder/binder_internal.hpp`)

- [ ] **Step 1: Inspect `src/binder/bind_select.cpp` L1390–2895 to identify exact CTE vs SELECT-phase boundaries**

- [ ] **Step 2: Create `bind_from_join.cpp` and `bind_cte.cpp`, update `binder_internal.hpp`, and trim `bind_select.cpp`**
  Keep `src/binder/binder.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and binder/frontend tests**
  Run:
  ```bash
  wc -l src/binder/bind_from_join.cpp src/binder/bind_cte.cpp src/binder/bind_select.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_frontend_opt_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -j4 -L frontend_opt
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 4**
  ```bash
  git add src/binder/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(binder): split bind_select into FROM/JOIN, CTE, and SELECT phase units"
  ```

---

## Task 5: Decompose `src/optimizer/rewrites/subquery_decorrelate.cpp` (3,133 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/optimizer/rewrites/decorrelate_internal.hpp`
- Create: `src/optimizer/rewrites/subquery_extract.cpp` (~1,260 LOC: Phase A expression subquery extraction in `Filter` & `Projection` + public `DecorrelateSubqueries` entrypoint)
- Create: `src/optimizer/rewrites/dependent_join_unnest.cpp` (~1,050 LOC: Phase B Case 0, Case 1 fast path & Case 2 Neumann-Kemper dispatch)
- Create: `src/optimizer/rewrites/dependent_join_pushdown.cpp` (~860 LOC: Phase B operator-specific dependent-join pushdown rules)
- Delete: `src/optimizer/rewrites/subquery_decorrelate.cpp`
- Modify: `CMakeLists.txt` (`rocksql_optimizer` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `optimizer/rewrites/decorrelate_internal.hpp`)

- [ ] **Step 1: Inspect `src/optimizer/rewrites/subquery_decorrelate.cpp` L80–1890 for the exact Phase B pushdown boundary**
  Ensure zero `std::unordered_{map,set}` (Rule 2x: `ankerl::unordered_dense` only).

- [ ] **Step 2: Create `decorrelate_internal.hpp`, `subquery_extract.cpp`, `dependent_join_unnest.cpp`, `dependent_join_pushdown.cpp`, and remove `subquery_decorrelate.cpp`**

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and subquery decorrelation tests**
  Run:
  ```bash
  wc -l src/optimizer/rewrites/decorrelate_internal.hpp src/optimizer/rewrites/{subquery_extract,dependent_join_unnest,dependent_join_pushdown}.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_frontend_opt_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "Subquery|Decorrelate|Lateral|Correl"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 5**
  ```bash
  git add src/optimizer/rewrites/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(optimizer): decompose subquery_decorrelate into extraction, unnesting, and pushdown"
  ```

---

## Task 6: Decompose `src/execution/operators/index_scan.cpp` (2,783 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/execution/operators/index_scan_internal.hpp`
- Create: `src/execution/operators/index_scan_bounds.cpp` (~1,100 LOC: index key-range/point-bound builder, prefix/residual filter helpers, MVCC row-fetch helpers)
- Modify: `src/execution/operators/index_scan.cpp` (shrink from 2,783 LOC to ~1,150 LOC: single-worker `PhysicalIndexScan` cursor & execution)
- Create: `src/execution/operators/index_scan_parallel.cpp` (~580 LOC: parallel `IndexScanGlobalState` & morsel workers, L2224–2783)
- Modify: `CMakeLists.txt` (`rocksql_execution` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `execution/operators/index_scan_internal.hpp`)

- [ ] **Step 1: Inspect `src/execution/operators/index_scan.cpp` L1–2225 to pick the exact bounds/helpers vs single-worker cursor cut point**

- [ ] **Step 2: Create `index_scan_internal.hpp`, `index_scan_bounds.cpp`, `index_scan_parallel.cpp`, and trim `index_scan.cpp`**
  Keep `src/execution/operators/scan_operators.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and index-scan tests**
  Run:
  ```bash
  wc -l src/execution/operators/index_scan_internal.hpp src/execution/operators/index_scan{,_bounds,_parallel}.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_execution_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "IndexScan|StorageExecBka|NativeParallel"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 6**
  ```bash
  git add src/execution/operators/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(execution): split index_scan into bounds, single-worker scan, and parallel morsels"
  ```

---

## Task 7: Decompose `src/binder/bind_expr.cpp` (2,534 LOC → 2 Cohesive `.cpp` Files)

**Files:**
- Modify: `src/binder/binder_internal.hpp` (declare shared expression-binding helpers if needed)
- Create: `src/binder/bind_expr_ops.cpp` (~1,270 LOC: operator metadata & cast compatibility tables + specialized AST expression binders)
- Modify: `src/binder/bind_expr.cpp` (shrink from 2,534 LOC to ~1,280 LOC: regclass/outer-ref lifting, core `BindExpr` dispatch, cross-module coercion & column resolution)
- Modify: `CMakeLists.txt` (`rocksql_binder` sources)

- [ ] **Step 1: Inspect `src/binder/bind_expr.cpp` L356–1834 to pick the exact balanced cut point**

- [ ] **Step 2: Create `bind_expr_ops.cpp`, update `binder_internal.hpp`, and trim `bind_expr.cpp`**

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_binder`)**

- [ ] **Step 4: Verify line counts, firewall, build, and binder/frontend tests**
  Run:
  ```bash
  wc -l src/binder/bind_expr.cpp src/binder/bind_expr_ops.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_frontend_opt_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -j4 -L frontend_opt
  ```
  Expected: both `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 7**
  ```bash
  git add src/binder/ CMakeLists.txt
  git commit -m "refactor(binder): split bind_expr into core dispatch/coercion and operator/AST binders"
  ```

---

## Task 8: Decompose `src/optimizer/cbo/join_order.cpp` (2,547 LOC → 2 Cohesive `.cpp` Files)

**Files:**
- Create: `src/optimizer/cbo/join_order_internal.hpp`
- Create: `src/optimizer/cbo/join_order_pricing.cpp` (~1,350 LOC: interesting order catalog, DP Pareto state, leaf inspection, RF benefit, Hash/NL/Merge/INLJ costing)
- Create: `src/optimizer/cbo/join_order_dphyp.cpp` (~1,220 LOC: exact DPhyp enumeration, GOO + linearized DP fallback, plan reconstruction, top-down traversal)
- Delete: `src/optimizer/cbo/join_order.cpp`
- Modify: `CMakeLists.txt` (`rocksql_optimizer` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `optimizer/cbo/join_order_internal.hpp`)

- [ ] **Step 1: Inspect `src/optimizer/cbo/join_order.cpp` L755–1610 to verify `ComponentSolver` class layout for `join_order_internal.hpp`**
  Keep 100% `ankerl::unordered_dense` (Rule 2x).

- [ ] **Step 2: Create `join_order_internal.hpp`, `join_order_pricing.cpp`, `join_order_dphyp.cpp`, and remove `join_order.cpp`**

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and join-ordering CBO tests**
  Run:
  ```bash
  wc -l src/optimizer/cbo/join_order_internal.hpp src/optimizer/cbo/join_order_{pricing,dphyp}.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_frontend_opt_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "JoinOrder|Optimizer|Cbo|HashJoinSwissTable"
  ```
  Expected: both `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 8**
  ```bash
  git add src/optimizer/cbo/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(optimizer): split join_order into Pareto pricing and DPhyp enumeration"
  ```

---

## Task 9: Decompose `src/optimizer/physical/physical_optimizer.cpp` (2,545 LOC → 2 Cohesive `.cpp` Files)

**Files:**
- Modify: `src/optimizer/physical/physical_optimizer_internal.hpp` (declare shared scan candidate generation & lowering helpers)
- Create: `src/optimizer/physical/physical_scan_candidates.cpp` (~1,150 LOC: seq scan ROW vs PAX, filter/order index scan candidate pricing, and scan/filter/projection helpers)
- Modify: `src/optimizer/physical/physical_optimizer.cpp` (shrink from 2,545 LOC to ~1,400 LOC: recursive logical → physical dispatch & memo/property enforcement)
- Modify: `CMakeLists.txt` (`rocksql_optimizer` sources) & `scripts/check_layer_deps.py` (Rule 2y `phys_lowering_tus` & Rule 2ac `optimizer/physical/physical_optimizer_internal.hpp`)

- [ ] **Step 1: Inspect `src/optimizer/physical/physical_optimizer.cpp` L855–1300 to confirm balanced cut so both `.cpp` files stay strictly ≤ 1,450 LOC**
  Remember Rule 2y: add `optimizer/physical/physical_scan_candidates.cpp` to `phys_lowering_tus` so exclusive physical cost annotation stays enforced on BOTH files!

- [ ] **Step 2: Create `physical_scan_candidates.cpp`, update `physical_optimizer_internal.hpp`, and trim `physical_optimizer.cpp`**

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` (Rule 2y & Rule 2ac)**

- [ ] **Step 4: Verify line counts, firewall, build, and physical optimizer tests**
  Run:
  ```bash
  wc -l src/optimizer/physical/physical_scan_candidates.cpp src/optimizer/physical/physical_optimizer.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_frontend_opt_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -j4 -L frontend_opt
  ```
  Expected: both `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 9**
  ```bash
  git add src/optimizer/physical/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(optimizer): split physical_optimizer into scan candidates and physical lowering dispatch"
  ```

---

## Task 10: Decompose `src/optimizer/analysis/logical_properties.cpp` (2,503 LOC → 2 Cohesive `.cpp` Files)

**Files:**
- Create: `src/optimizer/analysis/logical_properties_internal.hpp`
- Create: `src/optimizer/analysis/predicate_properties.cpp` (~1,180 LOC: sorting/normalization/purity helpers, predicate analysis [non-nulls, FDs, single-row join matching], `LogicalProperties` query methods, and join/predicate property helper routines)
- Modify: `src/optimizer/analysis/logical_properties.cpp` (shrink from 2,503 LOC to ~1,350 LOC: `LogicalPropertyDeriver` core traversal & per-operator derivation)
- Modify: `CMakeLists.txt` (`rocksql_optimizer` sources) & `scripts/check_layer_deps.py` (Rule 2ac: `optimizer/analysis/logical_properties_internal.hpp`)

- [ ] **Step 1: Inspect `src/optimizer/analysis/logical_properties.cpp` L960–1400 to ensure both files land strictly ≤ 1,400 LOC**

- [ ] **Step 2: Create `logical_properties_internal.hpp`, `predicate_properties.cpp`, and trim `logical_properties.cpp`**

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac**

- [ ] **Step 4: Verify line counts, firewall, build, and optimizer property tests**
  Run:
  ```bash
  wc -l src/optimizer/analysis/logical_properties_internal.hpp src/optimizer/analysis/predicate_properties.cpp src/optimizer/analysis/logical_properties.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_frontend_opt_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -j4 -L frontend_opt
  ```
  Expected: both `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 10**
  ```bash
  git add src/optimizer/analysis/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(optimizer): split logical_properties into predicate analysis and property deriver"
  ```

---

## Task 11: Non-Blocking `> 2,500 LOC` Warning, Architecture Docs Sync & Full Verification

**Files:**
- Modify: `scripts/check_layer_deps.py` (add non-blocking `[WARN]` report for any `src/**/*.cpp` exceeding 2,500 lines — zero whitelist, never fails exit code)
- Modify: `docs/architecture.md`, `README.md`, `docs/development-and-conventions.md`, `docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md` (reflect final 13-library DAG, `src/plan/` + unified `src/optimizer/{analysis,rewrites,cbo,physical}/`, all 18 god files decomposed, and soft `> 2,500 LOC` guideline)

- [ ] **Step 1: Add non-blocking `> 2,500 LOC` warning scan to `scripts/check_layer_deps.py`**
  Scan all `src/**/*.cpp`; print `[OK] zero translation units exceed 2,500 lines` when empty, or `[WARN]` lines (without appending to `failures`) if any file exceeds 2,500 lines. Verify via quick RED→GREEN probe that a synthetic 2,501-line file prints `[WARN]` while keeping exit code 0.

- [ ] **Step 2: Sync `docs/architecture.md`, `README.md`, `docs/development-and-conventions.md`, and modularization spec**
  Ensure all directory trees, CMake static library DAG (13 libraries), and §5.4 Batch-1 table accurately reflect the final codebase.

- [ ] **Step 3: Commit Task 11**
  ```bash
  git add scripts/check_layer_deps.py docs/ README.md
  git commit -m "docs(architecture): sync 13-library DAG and add non-blocking 2500-LOC warning"
  ```

- [ ] **Step 4: Run Full-Repository Verification Gate & Independent Whole-Branch Code Review**
  ```bash
  # 1. Compile firewall, 0 SCCs, 0 >2500-LOC warnings
  python3 scripts/check_layer_deps.py

  # 2. Full build including benchmarks (0 warnings)
  cmake --build build -j --target all rocksql_benchmarks

  # 3. Full unit + integration + SLT test suite
  ctest --test-dir build --output-on-failure -j4 -LE e2e -E "MergeJoinTest\.VolatileKeyDisqualifiesMergeJoinWideningCastAndConstAlign|AsioServerTest"
  ```
  Dispatch one fresh-context `pro` whole-branch code reviewer across the entire Part B commit range before reporting completion.
