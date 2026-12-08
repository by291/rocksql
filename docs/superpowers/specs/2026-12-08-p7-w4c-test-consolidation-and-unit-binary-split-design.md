# Phase 7 Wave 4c Design Spec: Domain Test Suite Consolidation & Per-Subsystem Unit Binaries

- **Date**: 2026-12-08
- **Status**: Completed (2026-12-08)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R18-tests` (retire all 62 `phase*`-numbered test files and `Phase*` suite/function names across `tests/unit/`, `tests/integration/`, and `tests/e2e/`; split monolithic `rocksql_unit_tests` into 5 layer-linked subsystem unit test binaries aligned with the 14-library acyclic CMake DAG)
- **Predecessor**: [Wave 4b](2026-12-08-p7-w4b-physical-expr-and-acyclic-cmake-dag-design.md) (`Completed`, `d5c3398`)
- **Successor**: Wave 5 (Unified Optimizer, Shared `CostModel`, & Dual-Format HTAP `StorageAccessPath`)

---

## 1. Intent & Why Now

Wave 4b dissolved `rocksql_core` into a 14-library strictly acyclic CMake DAG (0 module SCCs) where `rocksql_execution` links strictly `PUBLIC rocksql_physical_plan rocksql_runtime` and `rocksql_catalog` sits cleanly below `parser`/`binder`/`optimizer`/`execution`/`server`. Two test-architecture debts remain:

1. **62 `phase*`-numbered test files & `Phase*` test suite names**:
   - Across `tests/unit/` (24 files), `tests/integration/` (22 files), and `tests/e2e/` (16 files), historical milestone numbers (`phase4_2a` through `phase6_4a`) obscure what subsystem each file actually tests and pollute `ctest` / `pytest` output with `Phase54bTest.*` / `test_phase6_1_*` names.
2. **Monolithic `rocksql_unit_tests` binary (80 test TUs linked against top-level `rocksql_server` + `asio::asio`)**:
   - Editing `src/server/` or `src/optimizer/` forces relinking every pure `common`/`storage`/`txn`/`catalog` and `execution` unit test.
   - Five pure execution unit test files (`phase5_1b`, `phase5_2a`, `phase5_3a`, `phase5_3b`, `phase5_4a`) still carry dead `#include "binder/..."` lines left over from before Wave 4b; because `rocksql_unit_tests` linked `rocksql_server`, nothing caught or enforced layer boundaries on unit tests.
   - `tests/unit/test_env_init.cpp` couples binder registration (`rocksql::binder::EnsureBuiltinFunctionBindersRegistered()`) and kernel registration (`rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()`) into one translation unit, preventing `rocksql_execution`-only test binaries from initializing built-in kernels without pulling in `rocksql_binder`.

Wave 4c finishes Wave 4 cleanly by retiring every `phase*` test name across all 3 tiers (`unit`, `integration`, `e2e`), splitting `rocksql_unit_tests` into 5 layer-linked subsystem binaries, cleaning dead `binder/` includes from execution tests, and enforcing the naming & test-layer firewall permanently in `scripts/check_layer_deps.py` (Rule `2w`).

---

## 2. Approaches Considered

1. **Approach A (Selected): Full Domain Rename (Files + `TEST()` Suites/Cases + Python `def test_*` Names) + 5 Layer-Linked Unit Binaries + Firewall Rule `2w`**
   - Rename all 62 `phase*` files via `git mv` to domain-descriptive names, rename all 46 C++ `Phase*Test` / `Phase*IntegrationTest` suites, 5 milestone-numbered C++ test case names, and all 19 Python `test_phase*` functions (across the 16 renamed E2E files + 3 already-domain-named E2E files) to domain names (with 0 collisions), remove dead `binder/` includes from execution unit tests, split `rocksql_unit_tests` into 5 layer-linked binaries (`rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`, `rocksql_engine_unit_tests`), and add `check_layer_deps.py` Rule `2w`.
   - *Trade-off*: Changes `ctest -R Phase*` / `pytest -k phase*` filter strings to domain names, but clears 100% of test naming debt in one cohesive wave and enforces compile-time layer isolation on lower-layer unit binaries.
2. **Approach B (Rejected): 1-to-1 `git mv` File Rename + 5 Unit Binaries (Keep `Phase*Test` Suite Names)**
   - Minimizes diff inside files, but leaves `Phase54bTest.*` / `test_phase6_1_*` in `ctest` and `pytest` output indefinitely.
3. **Approach C (Rejected): Split Unit Binaries Only (Keep `phase*` Filenames)**
   - Delivers faster lower-layer relinking, but leaves `R18-tests` (`phase*` naming debt) unresolved.

---

## 3. Goals, Non-Goals & Constraints

### Goals
1. **Zero `phase*` test filenames** across `tests/unit/`, `tests/integration/`, and `tests/e2e/` (62 -> 0).
2. **Zero `Phase\d` C++ `TEST(...)` suite or case names** across `tests/unit/` and `tests/integration/` (preserving domain terms such as `TwoPhaseAnalyze...`), and **zero `test_phase*` Python test function names** across `tests/e2e/` (19 functions across 18 files; zero collisions with existing suites).
3. **5 layer-linked unit test binaries** replacing monolithic `rocksql_unit_tests`:
   - Every binary preserves `LABELS "unit"` alongside its subsystem label (`storage_txn`, `execution`, `frontend_opt`, `server_wire`, `engine_unit`), so existing `ctest -L unit`, `ctest -LE e2e`, and `ctest -L e2e` commands continue to discover and run **100% of the exact same test cases** (zero dropped or skipped tests).
   - Lower-layer binaries link strictly their required library tier (`rocksql_catalog` for storage/txn, `rocksql_execution` for execution, `rocksql_optimizer` + `rocksql_execution` for frontend/opt) — proving compile/link isolation and eliminating unnecessary relinks.
4. **Zero dead `binder/` includes in `rocksql_execution_tests`** and dedicated `tests/unit/execution_test_env_init.cpp` (calling `rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()` only).
5. **Automated regression guard (`Rule 2w`)** in `scripts/check_layer_deps.py` preventing new `phase*` test source filenames, `Phase\d` C++ test suite/case names, `test_phase*` Python test names, and upward module includes in `rocksql_storage_txn_tests`, `rocksql_execution_tests`, and `rocksql_frontend_opt_tests`.

### Non-Goals
- **No test logic rewrites or behavioral changes**: Every single `TEST(...)` case and Python `def test_*` assertion stays semantically identical (exact same total test count: `607` unit + `270` integration + `20` SLT + `1` `e2e_pytest` = `898` CTest entries, and identical E2E pytest case count).
- **No merging/splitting of unrelated large test TUs**: 1-to-1 `git mv` preserves `git log --follow` history and avoids multi-thousand-line copy/paste churn or helper-symbol collisions. (The single `TEST(ReviewFindingsRegressionSuite, ...)` inside `phase4_2a_rewrites_test.cpp` is folded into `OptimizerRewritesTest` so every renamed file has one clean suite name.)
- **No splitting of `rocksql_integration_tests`**: Integration tests by definition exercise full `Database`/`Session` (`rocksql_server`), so keeping `rocksql_integration_tests` as a single binary avoids duplicate link time.
- **No edits to production `src/` code**.

### Constraints
- Zero compiler warnings (`-Wall -Wextra -Wpedantic`) across `default`, `asan-ubsan`, and `tsan`.
- All `ctest` test counts (`unit`, `integration`, `slt`, `e2e`) and `pytest` case counts must match pre-Wave-4c baselines exactly.
- Clean `git mv` renames so git rename detection preserves full file history.

---

## 4. Detailed Design

### 4.1 Five Layer-Linked Unit Test Binaries (`CMakeLists.txt`)

`rocksql_unit_tests` is replaced by 5 focused CTest-discovered GoogleTest executables (all 80 unit test `.cpp` files accounted for 1-to-1: `14 + 12 + 12 + 16 + 26 = 80`):

| # | Executable Target | `target_link_libraries` (`PRIVATE`) | RocksDB Headers (`SYSTEM PRIVATE`) | Env Init TU | CTest `LABELS` | TU Count |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: |
| **1** | `rocksql_storage_txn_tests` | `rocksql_catalog GTest::gtest_main` | Yes | *(none)* | `"unit;storage_txn"` | 14 |
| **2** | `rocksql_execution_tests` | `rocksql_execution GTest::gtest_main` | Yes | `execution_test_env_init.cpp` | `"unit;execution"` | 12 |
| **3** | `rocksql_frontend_opt_tests` | `rocksql_optimizer rocksql_execution GTest::gtest_main` | Yes | `test_env_init.cpp` | `"unit;frontend_opt"` | 12 |
| **4** | `rocksql_server_wire_tests` | `rocksql_server asio::asio GTest::gtest_main` | Yes | `test_env_init.cpp` | `"unit;server_wire"` | 16 |
| **5** | `rocksql_engine_unit_tests` | `rocksql_server GTest::gtest_main` | Yes | `test_env_init.cpp` | `"unit;engine_unit"` | 26 |

**Design notes on binary boundaries:**
- **`rocksql_storage_txn_tests`** links strictly `rocksql_catalog` (transitively `txn -> storage -> common`). Zero `parser`, `binder`, `planner`, `optimizer`, `execution`, `ddl`, or `server` linkage.
- **`rocksql_execution_tests`** links strictly `rocksql_execution` (transitively `physical_plan`, `runtime`, `catalog`, `function`, `common`). Zero `parser`, `binder`, `planner`, `optimizer`, `ddl`, or `server` linkage. Uses new `tests/unit/execution_test_env_init.cpp` (including `"execution/functions/builtin_kernels.hpp"`) registering a GTest `Environment` that calls `rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()` only (zero `binder/` includes).
- **`rocksql_frontend_opt_tests`** links `rocksql_optimizer` + `rocksql_execution` (4 of its 12 TUs exercise `ExpressionExecutor`/`Pipeline` directly alongside `Parser`/`Binder`/`Planner`, without `Database`/`Session`). Zero `ddl`, `server`, `asio`, or `CLI11` linkage.
- **`rocksql_server_wire_tests`** is the **sole** unit binary linking `asio::asio`. It hosts CLI/logging, MDL, PG wire, Asio server, worker pool, `TempBlockManager`, MVCC GC, virtual catalog, analyze, wire types codec, `window_paged_spill_test.cpp` (which tests `PgWireBatchSink` zero-copy framing), and the 4 HTAP/OLTP/memory/concurrency server unit suites.
- **`rocksql_engine_unit_tests`** links `rocksql_server` (no `asio::asio`) and hosts all 26 `Database`/`Session`-driven binder, planner, optimizer, and execution whitebox unit suites.
- All 5 binaries use `gtest_discover_tests(<target> DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;<sub_label>")` and `-Wall -Wextra -Wpedantic`.

#### Exact File Assignment per Binary (80 Unit Test `.cpp` Files)

1. **`rocksql_storage_txn_tests` (14 files)**:
   `common_test.cpp`, `common_utils_test.cpp`, `storage_codec_test.cpp`, `index_codec_range_test.cpp`, `commit_watermark_tracker_test.cpp`, `spill_store_test.cpp`, `txn_write_buffer_test.cpp`, `txn_mvcc_test.cpp`, `lock_manager_test.cpp`, `ssi_manager_test.cpp`, `catalog_index_test.cpp`, `catalog_sequence_test.cpp`, `catalog_fk_overlay_test.cpp`, `schema_view_overlay_test.cpp`.
2. **`rocksql_execution_tests` (12 files + `execution_test_env_init.cpp`)**:
   `compact_agg_join_test.cpp`, `composite_type_codec_test.cpp`, `extended_types_functions_test.cpp`, `memory_sort_distinct_test.cpp`, `session_activity_test.cpp`, `vector_exec_test.cpp`, `storage_exec_bka_test.cpp`, `expr_state_engine_test.cpp`, `vector_kernels_test.cpp`, `hash_join_swisstable_test.cpp`, `agg_radix_sort_test.cpp`, `native_parallel_exec_test.cpp`.
3. **`rocksql_frontend_opt_tests` (12 files + `test_env_init.cpp`)**:
   `parser_test.cpp`, `analytics_parser_binder_test.cpp`, `binder_planner_test.cpp`, `catalog_test.cpp`, `ec_outerjoin_test.cpp`, `function_registry_test.cpp`, `params_binding_test.cpp`, `physical_props_test.cpp`, `planner_explain_test.cpp`, `stats_cost_test.cpp`, `streaming_pipeline_test.cpp`, `window_parser_props_test.cpp`.
4. **`rocksql_server_wire_tests` (16 files + `test_env_init.cpp`)**:
   `logging_cli_test.cpp`, `mdl_extractor_test.cpp`, `pg_wire_test.cpp`, `extended_wire_test.cpp`, `asio_server_test.cpp`, `worker_pool_test.cpp`, `temp_block_manager_test.cpp`, `mvcc_gc_test.cpp`, `virtual_catalog_test.cpp`, `stats_analyze_test.cpp`, `types_codec_test.cpp`, `window_paged_spill_test.cpp`, `htap_isolation_test.cpp`, `oltp_fast_path_test.cpp`, `memory_governance_test.cpp`, `concurrency_mdl_analyze_test.cpp`.
5. **`rocksql_engine_unit_tests` (26 files + `test_env_init.cpp`)**:
   `agg_table_registry_test.cpp`, `column_binding_test.cpp`, `dml_index_parser_binder_test.cpp`, `expr_bounds_limit_test.cpp`, `expressions_test.cpp`, `inlj_test.cpp`, `logical_properties_test.cpp`, `multirange_like_test.cpp`, `optimizer_context_rewrite_loop_test.cpp`, `optimizer_test.cpp`, `physical_expr_test.cpp`, `planner_subquery_plan_test.cpp`, `reverse_scan_test.cpp`, `optimizer_rewrites_test.cpp`, `constraint_rewrites_test.cpp`, `extended_stats_test.cpp`, `cost_model_fk_test.cpp`, `physical_opt_stream_agg_test.cpp`, `dphyp_pareto_join_order_test.cpp`, `cte_cost_multi_index_test.cpp`, `eager_agg_partitioned_topn_test.cpp`, `adaptive_query_exec_test.cpp`, `psp_plan_cache_test.cpp`, `exec_hardening_telemetry_test.cpp`, `radix_dag_gather_parallel_test.cpp`, `range_asof_join_rf_test.cpp`.

---

### 4.2 Complete 62-File Domain Rename & Suite Mapping

#### A. Unit Tests (`tests/unit/` — 24 files)

| Old Filename | New Filename | Old Suite(s) | New Suite | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `phase4_2a_rewrites_test.cpp` | `optimizer_rewrites_test.cpp` | `Phase42aRewritesTest`, `ReviewFindingsRegressionSuite` | `OptimizerRewritesTest` | Fold local `ReviewFindingsRegressionSuite` test into `OptimizerRewritesTest` |
| `phase4_2b_constraint_rewrites_test.cpp` | `constraint_rewrites_test.cpp` | `Phase42bConstraintRewritesTest` | `ConstraintRewritesTest` | — |
| `phase4_3a_extended_stats_test.cpp` | `extended_stats_test.cpp` | `Phase43aExtendedStatsTest` | `ExtendedStatsTest` | — |
| `phase4_3b_cost_and_fk_test.cpp` | `cost_model_fk_test.cpp` | `Phase43bCostAndFkTest` | `CostModelFkTest` | — |
| `phase4_4a_physical_opt_test.cpp` | `physical_opt_stream_agg_test.cpp` | `Phase44aPhysicalOptTest` | `PhysicalOptStreamAggTest` | — |
| `phase4_4b_dphyp_and_pareto_test.cpp` | `dphyp_pareto_join_order_test.cpp` | `Phase44bDphypAndParetoTest` | `DphypParetoJoinOrderTest` | — |
| `phase4_5a_cost_cte_and_multi_index_test.cpp` | `cte_cost_multi_index_test.cpp` | `Phase45aCostCteAndMultiIndexTest` | `CteCostMultiIndexTest` | — |
| `phase4_5a_eager_agg_and_topn_test.cpp` | `eager_agg_partitioned_topn_test.cpp` | `Phase45aEagerAggAndTopNTest` | `EagerAggPartitionedTopNTest` | — |
| `phase4_5b_aqe_test.cpp` | `adaptive_query_exec_test.cpp` | `Phase45bAqeTest` | `AdaptiveQueryExecTest` | — |
| `phase4_5b_psp_cache_test.cpp` | `psp_plan_cache_test.cpp` | `Phase45bPspCacheTest` | `PspPlanCacheTest` | — |
| `phase5_1a_exec_hardening_test.cpp` | `exec_hardening_telemetry_test.cpp` | `Phase51aTest` | `ExecHardeningTelemetryTest` | — |
| `phase5_1b_storage_exec_test.cpp` | `storage_exec_bka_test.cpp` | `Phase51bTest` | `StorageExecBkaTest` | Remove dead `#include "binder/bound_expr.hpp"` |
| `phase5_2a_expr_state_test.cpp` | `expr_state_engine_test.cpp` | `Phase52aTest` | `ExprStateEngineTest` | Remove dead `#include "binder/bound_stmt.hpp"` |
| `phase5_2b_vector_kernels_test.cpp` | `vector_kernels_test.cpp` | `Phase52bTest` | `VectorKernelsTest` | — |
| `phase5_3a_swisstable_hash_join_test.cpp` | `hash_join_swisstable_test.cpp` | `Phase53aTest` | `HashJoinSwissTableTest` | Remove dead `#include "binder/bound_expr.hpp"` |
| `phase5_3b_agg_radix_sort_test.cpp` | `agg_radix_sort_test.cpp` | `Phase53bTest` | `AggRadixSortTest` | Remove dead `#include "binder/bound_expr.hpp"` |
| `phase5_4a_native_parallel_test.cpp` | `native_parallel_exec_test.cpp` | `Phase54aTest` | `NativeParallelExecTest` | Remove dead `#include "binder/bound_expr.hpp"` |
| `phase5_4b_test.cpp` | `radix_dag_gather_parallel_test.cpp` | `Phase54bTest` | `RadixDagGatherParallelTest` | — |
| `phase5_5a_test.cpp` | `window_paged_spill_test.cpp` | `Phase55aTest` | `WindowPagedSpillTest` | — |
| `phase5_5b_test.cpp` | `range_asof_join_rf_test.cpp` | `Phase55bTest` | `RangeAsOfJoinRfTest` | — |
| `phase6_1_test.cpp` | `htap_isolation_test.cpp` | `Phase6_1Test` | `HtapIsolationTest` | — |
| `phase6_2_test.cpp` | `oltp_fast_path_test.cpp` | `Phase6_2Test` | `OltpFastPathTest` | — |
| `phase6_3_test.cpp` | `memory_governance_test.cpp` | `Phase6_3Test` | `MemoryGovernanceTest` | — |
| `phase6_4a_test.cpp` | `concurrency_mdl_analyze_test.cpp` | `Phase6_4aTest` | `ConcurrencyMdlAnalyzeTest` | — |

#### B. Integration Tests (`tests/integration/` — 22 files)

| Old Filename | New Filename | Old Suite | New Suite |
| :--- | :--- | :--- | :--- |
| `phase4_2a_integration_test.cpp` | `optimizer_rewrites_integration_test.cpp` | `Phase42aIntegrationTest` | `OptimizerRewritesIntegrationTest` |
| `phase4_2b_integration_test.cpp` | `constraint_rewrites_integration_test.cpp` | `Phase42bIntegrationTest` | `ConstraintRewritesIntegrationTest` |
| `phase4_3a_integration_test.cpp` | `extended_stats_integration_test.cpp` | `Phase43aIntegrationTest` | `ExtendedStatsIntegrationTest` |
| `phase4_3b_integration_test.cpp` | `cost_model_fk_integration_test.cpp` | `Phase43bIntegrationTest` | `CostModelFkIntegrationTest` |
| `phase4_4a_integration_test.cpp` | `physical_opt_stream_agg_integration_test.cpp` | `Phase44aIntegrationTest` | `PhysicalOptStreamAggIntegrationTest` |
| `phase4_4b_integration_test.cpp` | `dphyp_pareto_join_order_integration_test.cpp` | `Phase44bIntegrationTest` | `DphypParetoJoinOrderIntegrationTest` |
| `phase4_5a_integration_test.cpp` | `olap_rewrites_integration_test.cpp` | `Phase45aIntegrationTest` | `OlapRewritesIntegrationTest` |
| `phase4_5b_integration_test.cpp` | `aqe_psp_integration_test.cpp` | `Phase45bIntegrationTest` | `AqePspIntegrationTest` |
| `phase5_1a_integration_test.cpp` | `exec_hardening_integration_test.cpp` | `Phase51aIntegrationTest` | `ExecHardeningIntegrationTest` |
| `phase5_1b_integration_test.cpp` | `storage_exec_bka_integration_test.cpp` | `Phase51bIntegrationTest` | `StorageExecBkaIntegrationTest` |
| `phase5_2a_integration_test.cpp` | `expr_state_integration_test.cpp` | `Phase52aIntegrationTest` | `ExprStateIntegrationTest` |
| `phase5_2b_integration_test.cpp` | `vector_kernels_integration_test.cpp` | `Phase52bIntegrationTest` | `VectorKernelsIntegrationTest` |
| `phase5_3a_integration_test.cpp` | `hash_join_swisstable_integration_test.cpp` | `Phase53aIntegrationTest` | `HashJoinSwissTableIntegrationTest` |
| `phase5_3b_integration_test.cpp` | `agg_radix_sort_integration_test.cpp` | `Phase53bIntegrationTest` | `AggRadixSortIntegrationTest` |
| `phase5_4a_integration_test.cpp` | `native_parallel_integration_test.cpp` | `Phase54aIntegrationTest` | `NativeParallelIntegrationTest` |
| `phase5_4b_integration_test.cpp` | `radix_dag_gather_integration_test.cpp` | `Phase54bIntegrationTest` | `RadixDagGatherIntegrationTest` |
| `phase5_5a_integration_test.cpp` | `window_paged_spill_integration_test.cpp` | `Phase55aIntegrationTest` | `WindowPagedSpillIntegrationTest` |
| `phase5_5b_integration_test.cpp` | `range_asof_join_rf_integration_test.cpp` | `Phase55bIntegrationTest` | `RangeAsOfJoinRfIntegrationTest` |
| `phase6_1_integration_test.cpp` | `htap_isolation_integration_test.cpp` | `Phase6_1IntegrationTest` | `HtapIsolationIntegrationTest` |
| `phase6_2_integration_test.cpp` | `oltp_fast_path_integration_test.cpp` | `Phase6_2IntegrationTest` | `OltpFastPathIntegrationTest` |
| `phase6_3_integration_test.cpp` | `memory_governance_integration_test.cpp` | `Phase6_3IntegrationTest` | `MemoryGovernanceIntegrationTest` |
| `phase6_4a_integration_test.cpp` | `concurrency_mdl_analyze_integration_test.cpp` | `Phase6_4aIntegrationTest` | `ConcurrencyMdlAnalyzeIntegrationTest` |

#### C. E2E Tests (`tests/e2e/` — 16 renamed files + 3 existing domain-named files with `test_phase*` functions)

| Old Filename | New Filename | Python `def test_*` Rename |
| :--- | :--- | :--- |
| `test_phase4_5a_olap_rewrites.py` | `test_olap_rewrites.py` | `test_olap_rewrites_four_pillars_live_wire` |
| `test_phase4_5b_aqe_and_psp.py` | `test_aqe_and_psp.py` | `test_aqe_and_psp_live_wire` |
| `test_phase5_1a_exec_hardening.py` | `test_exec_hardening.py` | `test_exec_hardening_live_wire` |
| `test_phase5_1b_storage_exec.py` | `test_storage_exec_bka.py` | `test_storage_exec_bka_live_wire` |
| `test_phase5_2a_expr_engine.py` | `test_expr_state_engine.py` | `test_expr_state_engine_live_wire` |
| `test_phase5_2b_vector_kernels.py` | `test_vector_kernels.py` | `test_vector_kernels_live_wire` |
| `test_phase5_3a_hash_join.py` | `test_hash_join_swisstable.py` | `test_hash_join_swisstable_live_wire` |
| `test_phase5_3b_agg_radix_sort.py` | `test_agg_radix_sort.py` | `test_agg_radix_sort_live_wire` |
| `test_phase5_4a_native_parallel.py` | `test_native_parallel_exec.py` | `test_native_parallel_exec_live_wire` |
| `test_phase5_4b_radix_dag_gather_fair.py` | `test_radix_dag_gather_parallel.py` | `test_radix_dag_gather_and_fair_live_wire` |
| `test_phase5_5a_zero_copy_mem_disk_window.py` | `test_window_paged_spill.py` | `test_zero_copy_wire_mem_arb_and_disk_window` |
| `test_phase5_5b_range_asof_rf_profiling.py` | `test_range_asof_join_rf.py` | `test_range_asof_rf_and_buffers_profiling` |
| `test_phase6_1_htap_isolation.py` | `test_htap_isolation.py` | `test_htap_isolation_live_wire` |
| `test_phase6_2_oltp_fast_path.py` | `test_oltp_fast_path.py` | `test_oltp_fast_path_live_wire` |
| `test_phase6_3_memory_governance.py` | `test_memory_governance.py` | `test_unified_budget_and_oltp_shield_live_wire`, `test_non_spillable_oom_recovery_and_explain_discard_wire` |
| `test_phase6_4a_concurrency_mdl_analyze.py` | `test_concurrency_mdl_analyze.py` | *(already domain-named functions)* |
| `test_cost_model_fk.py` *(unchanged)* | `test_cost_model_fk.py` | `test_fk_cost_model_gucs_and_table_func_wire` |
| `test_physical_opt_stream_agg.py` *(unchanged)* | `test_physical_opt_stream_agg.py` | `test_stream_agg_sorted_distinct_and_index_minmax_wire` |
| `test_dphyp_hypergraph.py` *(unchanged)* | `test_dphyp_hypergraph.py` | `test_dphyp_outer_reordering_pareto_and_rf_wire` |

#### D. Five Milestone-Numbered C++ Test *Case* Name Cleanups (Builder-Check Call)

To eliminate the last remaining milestone numbers from `ctest` output (while preserving domain terms such as `TwoPhaseAnalyzeExactParityAndImmediateSnapshotUnpin`), rename these 5 C++ test case names:
- `optimizer_rewrites_test.cpp`: `Phase42aCteDependentJoinFaultOrderEcContradictionAndRuntimeFilterSafety` -> `CteDependentJoinFaultOrderEcContradictionAndRuntimeFilterSafety`
- `eager_agg_partitioned_topn_test.cpp`: `FourPhase45aGucTogglesSetShowResetAndLocal` -> `OlapRewriteGucTogglesSetShowResetAndLocal`
- `dml_index_parser_binder_test.cpp`: `Phase1TransactionControlParsingAndRejections` -> `TransactionControlParsingAndRejections`
- `mdl_extractor_test.cpp`: `Phase22cSchemaAndViewMdlOrdering` -> `SchemaAndViewMdlOrdering`
- `parser_test.cpp`: `Phase22cSchemaViewAndSearchPathStatements` -> `SchemaViewAndSearchPathStatements`

*(Top-of-file banner comments in all renamed files will also be updated to reflect the new file paths and domain descriptions, and stale `tests/e2e/__pycache__/test_phase*.pyc` files will be removed.)*

---

### 4.3 Test Hygiene & Layer Firewall Rule `2w` (`scripts/check_layer_deps.py`)

Add **Rule `2w`** to `scripts/check_layer_deps.py`:
1. **Zero `phase*` test source filenames**: scan source files (`*.cpp`, `*.hpp`, `*.py`, skipping `__pycache__`) under `tests/{unit,integration,e2e}/` and fail if any filename matches `phase\d` (case-insensitive).
2. **Zero `Phase\d` test suite/case/function identifiers**:
   - Fail if any `TEST(?:_F|_P)?\(` declaration in `tests/{unit,integration}/*.cpp` contains `Phase\d` in its suite name or case name (this naturally allows domain terms like `TwoPhaseAnalyze...` which have no digit after `Phase`).
   - Fail if any `^\s*(?:def|class)\s+.*phase\d` (case-insensitive) appears in `tests/e2e/*.py`.
3. **Unit test binary header isolation** (parsed dynamically from `CMakeLists.txt` across all 3 lower-layer unit targets `rocksql_storage_txn_tests`, `rocksql_execution_tests`, and `rocksql_frontend_opt_tests`):
   - Every TU in `rocksql_storage_txn_tests` has zero includes of `runtime/`, `function/`, `parser/`, `binder/`, `planner/`, `optimizer/`, `execution/`, `ddl/`, or `server/`.
   - Every TU in `rocksql_execution_tests` has zero includes of `parser/`, `binder/`, `optimizer/`, `ddl/`, `server/`, or `planner/{logical_plan,logical_plan_visitor,logical_planner}.hpp`.
   - Every TU in `rocksql_frontend_opt_tests` has zero includes of `ddl/` or `server/`.

---

## 5. Verification Plan

1. **Compile-Firewall & Test Hygiene Gate**:
   - `python3 scripts/check_layer_deps.py` passes Rules `2a`–`2w` and reports `0` module SCCs.
2. **Zero-Warning Full Build Across All Presets**:
   - `cmake --build --preset default -j8` (`-Wall -Wextra -Wpedantic`, 0 warnings across all 14 libraries + 8 executables: `rocksql-server`, 5 unit test binaries, `rocksql_integration_tests`, `sqllogictest_suite`).
   - `cmake --build --preset asan-ubsan -j8` (0 warnings).
   - `cmake --build --preset tsan -j8` (0 warnings).
3. **Exact Test-Count Parity & Full Regression**:
   - `ctest --preset default -LE e2e --output-on-failure -j4`: exact **897/897 PASS** (`607` unit across all 5 unit binaries, `270` integration, `20` SLT).
   - Verify per-subsystem label filtering works cleanly: `ctest --preset default -L storage_txn`, `-L execution`, `-L frontend_opt`, `-L server_wire`, `-L engine_unit` (summing to exactly `607` unit tests).
   - `ctest --preset default -L e2e --output-on-failure`: **1/1 PASS** (`e2e_pytest`, exact same pytest case count).
4. **Sanitizer Sanity Gates**:
   - `ctest --preset asan-ubsan -L execution --output-on-failure -j4` and `-L storage_txn` (verifying both lower-layer binaries clean under ASan+UBSan).
   - `ctest --preset tsan -L execution --output-on-failure -j4` (verifying parallel execution unit binary clean under TSan).

---

## 6. Verification Summary

All 4 final verification and sanitizer gates passed strictly sequentially after the final code edit (`0663d44`), with zero edits to production `src/` files:

| Gate | Command / Scope | Result |
| :--- | :--- | :--- |
| **1. Compile Firewall & Test Hygiene** | `python3 scripts/check_layer_deps.py` (Rules `2a`–`2w`, including recursive test-local `.hpp` traversal across `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`) | **PASS** (Rules `2a`–`2w` OK, `0` module SCCs) |
| **2. Default Build & Full Regression** | `cmake --build --preset default -j8` + `ctest --preset default -LE e2e -j4` + `ctest --preset default -L e2e` | **PASS** (`0` warnings; **897/897** non-E2E in `62.93s` — `storage_txn: 140`, `execution: 72`, `frontend_opt: 73`, `server_wire: 137`, `engine_unit: 185` -> `unit: 607`, `integration: 270`, `slt: 20`; `e2e_pytest` **1/1** / `100` pytest cases in `18.76s`) |
| **3. ASan + UBSan Preset** | `cmake --build --preset asan-ubsan -j8` + `ctest --preset asan-ubsan -L "storage_txn\|execution" -j4` | **PASS** (`0` warnings; **212/212** PASS in `11.30s` — `140` `storage_txn` + `72` `execution`, `0` errors, `0` leaks) |
| **4. TSan Preset** | `cmake --build --preset tsan -j8` + `ctest --preset tsan -L execution -j4` | **PASS** (`0` warnings; **72/72** PASS in `6.40s`, `0` data races) |
