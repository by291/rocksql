cmake_minimum_required(VERSION 3.22)
project(rocksql VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

find_package(RocksDB CONFIG REQUIRED)
find_package(unofficial-libpg-query CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(asio CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)

add_library(rocksql_core STATIC
  src/common/blocking_wait_scope.cpp
  src/common/jsonb_utils.cpp
  src/common/logging.cpp
  src/common/session_activity.cpp
  src/common/text_utils.cpp
  src/common/timezone.cpp
  src/common/type.cpp
  src/common/value.cpp
  src/storage/rocks_engine.cpp
  src/storage/key_codec.cpp
  src/storage/row_codec.cpp
  src/txn/commit_watermark_tracker.cpp
  src/txn/lock_manager.cpp
  src/txn/ssi_manager.cpp
  src/txn/spill_store.cpp
  src/txn/txn_write_buffer.cpp
  src/txn/txn_write_buffer_codec.cpp
  src/txn/txn.cpp
  src/txn/txn_manager.cpp
  src/txn/txn_iterator.cpp
  src/txn/mvcc_gc.cpp
  src/catalog/catalog.cpp
  src/catalog/catalog_codec.cpp
  src/catalog/catalog_schema_view.cpp
  src/catalog/catalog_sequence.cpp
  src/catalog/catalog_txn_overlay.cpp
  src/catalog/pg_catalog/registry.cpp
  src/catalog/pg_catalog/live_tables.cpp
  src/catalog/pg_catalog/static_tables.cpp
  src/catalog/pg_catalog/empty_views.cpp
  src/catalog/pg_catalog/pg_formatters.cpp
  src/parser/parse_expr.cpp
  src/parser/parse_ddl.cpp
  src/parser/parse_stmt.cpp
  src/parser/ast_format.cpp
  src/binder/binder.cpp
  src/binder/bind_ddl.cpp
  src/binder/bind_dml.cpp
  src/binder/bind_expr.cpp
  src/binder/bind_functions.cpp
  src/binder/bind_select.cpp
  src/binder/bound_expr_utils.cpp
  src/function/function_registry.cpp
  src/function/function_helpers.cpp
  src/function/math_functions.cpp
  src/function/string_functions.cpp
  src/function/datetime_functions.cpp
  src/function/jsonb_functions.cpp
  src/function/array_functions.cpp
  src/function/pg_catalog_functions.cpp
  src/function/sequence_functions.cpp
  src/function/aggregate_functions.cpp
  src/function/table_functions.cpp
  src/planner/logical_planner.cpp
  src/planner/physical_planner.cpp
  src/planner/explain.cpp
  src/optimizer/optimizer.cpp
  src/optimizer/constant_folding.cpp
  src/optimizer/outer_join_simplify.cpp
  src/optimizer/predicate_pushdown.cpp
  src/optimizer/equivalence_class.cpp
  src/optimizer/index_selection.cpp
  src/optimizer/column_pruning.cpp
  src/optimizer/cost_model.cpp
  src/optimizer/selectivity_estimator.cpp
  src/optimizer/physical_properties.cpp
  src/optimizer/join_order.cpp
  src/optimizer/param_substitution.cpp
  src/optimizer/correl_analysis.cpp
  src/optimizer/subquery_decorrelate.cpp
  src/execution/vector.cpp
  src/execution/data_chunk.cpp
  src/execution/expression_executor.cpp
  src/execution/expr/numeric_ops.cpp
  src/execution/expr/subquery_executor.cpp
  src/execution/fk_enforcer.cpp
  src/execution/memory_manager.cpp
  src/execution/parallel_executor.cpp
  src/execution/pipeline.cpp
  src/execution/pipeline_builder.cpp
  src/execution/runtime_filter.cpp
  src/execution/tuple_data_collection.cpp
  src/execution/tuple_utils.cpp
  src/execution/operators/seq_scan.cpp
  src/execution/operators/virtual_scan.cpp
  src/execution/operators/filter.cpp
  src/execution/operators/projection.cpp
  src/execution/operators/values.cpp
  src/execution/operators/insert.cpp
  src/execution/operators/index_scan.cpp
  src/execution/operators/update.cpp
  src/execution/operators/update_plan_buffer.cpp
  src/execution/operators/delete.cpp
  src/execution/operators/lock_rows.cpp
  src/execution/operators/limit.cpp
  src/execution/operators/sort.cpp
  src/execution/operators/topn.cpp
  src/execution/operators/distinct.cpp
  src/execution/operators/hash_agg.cpp
  src/execution/operators/hash_join.cpp
  src/execution/operators/merge_join.cpp
  src/execution/operators/nested_loop_join.cpp
  src/execution/operators/index_nested_loop_join.cpp
  src/execution/operators/dependent_join.cpp
  src/execution/operators/set_op.cpp
  src/execution/operators/window.cpp
  src/execution/operators/cte.cpp
  src/execution/operators/union_table_func.cpp
  src/server/cli_config.cpp
  src/server/database.cpp
  src/server/mdl_extractor.cpp
  src/server/session.cpp
  src/server/session_streaming.cpp
  src/server/session_alter_table.cpp
  src/server/session_ddl.cpp
  src/server/session_mdl.cpp
  src/server/session_extended.cpp
  src/server/session_guc.cpp
  src/server/stats_analyzer.cpp
  src/server/wire_codec.cpp
  src/server/pg_wire.cpp
  src/server/pg_connection.cpp
  src/server/pg_server.cpp
  src/server/worker_pool.cpp
)

# Expose src/ publicly so all engine modules and tests include headers uniformly
# as "common/status.hpp", "storage/key_codec.hpp", etc.
target_include_directories(rocksql_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(rocksql_core PRIVATE -Wall -Wextra -Wpedantic)

target_link_libraries(rocksql_core
  PUBLIC
    RocksDB::rocksdb
    unofficial::libpg-query::libpg-query
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
  PRIVATE
    CLI11::CLI11
    asio::asio
)

add_executable(rocksql-server src/main.cpp)
target_link_libraries(rocksql-server PRIVATE rocksql_core)
target_compile_options(rocksql-server PRIVATE -Wall -Wextra -Wpedantic)

if(BUILD_TESTING)
  # ===========================================================================
  # Three-Tier Testing Architecture
  # ===========================================================================
  # Tier 1a (unit):        `rocksql_unit_tests` (32 sources) — sandbox-safe C++
  #                        subsystem tests (no TCP socket binding).
  # Tier 1b (integration): `rocksql_integration_tests` (17 sources) — sandbox-safe
  #                        embedded Database/Session end-to-end tests.
  # Tier 2  (slt):         `sqllogictest_suite` — zero-recompile `.test` runner
  #                        auto-discovering `tests/sqllogictest/suites/*.test`.
  # Tier 3  (e2e):         `e2e_pytest` — live TCP `rocksql-server` tests via
  #                        `pytest` + `psycopg` + `psql` in project `.venv/`.
  #
  # All C++ GoogleTest binaries use `DISCOVERY_MODE PRE_TEST` + `LABELS` so:
  # - `ctest -R <TestName>` preserves fine-grained per-test filtering.
  # - `ctest -LE e2e` runs all sandbox-safe C++ and SLT suites without TCP bind.
  # - `ctest -L e2e` runs the live TCP Python E2E suite against rocksql-server.
  include(GoogleTest)

  # ---------------------------------------------------------------------------
  # Tier 1a: Consolidated Unit Tests (`rocksql_unit_tests`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_unit_tests
    tests/unit/common_test.cpp
    tests/unit/session_activity_test.cpp
    tests/unit/logging_cli_test.cpp
    tests/unit/m3_types_codec_test.cpp
    tests/unit/m3_expressions_test.cpp
    tests/unit/function_registry_test.cpp
    tests/unit/storage_codec_test.cpp
    tests/unit/index_codec_range_test.cpp
    tests/unit/commit_watermark_tracker_test.cpp
    tests/unit/spill_store_test.cpp
    tests/unit/txn_write_buffer_test.cpp
    tests/unit/txn_m1_test.cpp
    tests/unit/lock_manager_test.cpp
    tests/unit/ssi_manager_test.cpp
    tests/unit/mvcc_gc_test.cpp
    tests/unit/catalog_test.cpp
    tests/unit/catalog_index_test.cpp
    tests/unit/p2_2a_catalog_sequence_test.cpp
    tests/unit/p2_2b_catalog_fk_overlay_test.cpp
    tests/unit/p2_2c_schema_view_overlay_test.cpp
    tests/unit/virtual_catalog_test.cpp
    tests/unit/parser_test.cpp
    tests/unit/column_binding_test.cpp
    tests/unit/p1_2_expr_bounds_limit_test.cpp
    tests/unit/p1_3_agg_table_registry_test.cpp
    tests/unit/p1_4_planner_subquery_plan_test.cpp
    tests/unit/binder_planner_test.cpp
    tests/unit/m2_parser_binder_test.cpp
    tests/unit/m3_parser_binder_test.cpp
    tests/unit/m4_params_test.cpp
    tests/unit/m3_stats_analyze_test.cpp
    tests/unit/m2_planner_explain_test.cpp
    tests/unit/m3_optimizer_test.cpp
    tests/unit/p2_3_multirange_like_test.cpp
    tests/unit/p2_3_inlj_test.cpp
    tests/unit/p2_4a_streaming_pipeline_test.cpp
    tests/unit/p2_4b_types_and_functions_test.cpp
    tests/unit/p3_1a_r3_memory_sort_distinct_test.cpp
    tests/unit/p3_1b_r3_agg_join_test.cpp
    tests/unit/p3_2a_stats_cost_test.cpp
    tests/unit/p3_2a_ec_outerjoin_test.cpp
    tests/unit/p3_2b_reverse_scan_test.cpp
    tests/unit/p3_2b_physical_props_test.cpp
    tests/unit/p3_3a_window_parser_props_test.cpp
    tests/unit/p3_4b_composite_type_codec_test.cpp
    tests/unit/vector_exec_test.cpp
    tests/unit/mdl_extractor_test.cpp
    tests/unit/pg_wire_test.cpp
    tests/unit/m4_extended_wire_test.cpp
    tests/unit/asio_server_test.cpp
    tests/unit/worker_pool_test.cpp
  )
  target_link_libraries(rocksql_unit_tests PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(rocksql_unit_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_unit_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit"
  )

  # ---------------------------------------------------------------------------
  # Tier 1b: Consolidated Embedded Integration Tests (`rocksql_integration_tests`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_integration_tests
    tests/integration/embedded_m1_test.cpp
    tests/integration/m2_dml_index_test.cpp
    tests/integration/m2_txn_concurrency_test.cpp
    tests/integration/txn_savepoint_readonly_test.cpp
    tests/integration/row_locks_deadlock_test.cpp
    tests/integration/serializable_ssi_test.cpp
    tests/integration/session_timeouts_activity_test.cpp
    tests/integration/m3_agg_sort_limit_test.cpp
    tests/integration/m3_join_exec_test.cpp
    tests/integration/m4_cte_derived_test.cpp
    tests/integration/m4_subquery_exec_test.cpp
    tests/integration/m4_decorrelate_test.cpp
    tests/integration/m4_pg_catalog_test.cpp
    tests/integration/transactional_ddl_test.cpp
    tests/integration/group_commit_test.cpp
    tests/integration/table_mdl_deferred_drop_test.cpp
    tests/integration/large_txn_spill_test.cpp
    tests/integration/p2_1a_insert_select_returning_test.cpp
    tests/integration/p2_1b_upsert_and_join_dml_test.cpp
    tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp
    tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp
    tests/integration/p2_2c_view_schema_search_path_test.cpp
    tests/integration/p2_3_plan_cache_test.cpp
    tests/integration/p2_4a_streaming_portal_test.cpp
    tests/integration/p2_4b_types_and_functions_test.cpp
    tests/integration/p3_1a_r3_sort_distinct_spill_test.cpp
    tests/integration/p3_1b_r3_agg_join_spill_test.cpp
    tests/integration/p3_2a_auto_analyze_test.cpp
    tests/integration/p3_2a_cbo_ec_outerjoin_test.cpp
    tests/integration/p3_2b_sort_elim_test.cpp
    tests/integration/p3_2b_topn_test.cpp
    tests/integration/p3_2b_merge_join_test.cpp
    tests/integration/p3_3a_agg_filter_distinct_test.cpp
    tests/integration/p3_3a_grouping_sets_test.cpp
    tests/integration/p3_3a_set_ops_test.cpp
    tests/integration/p3_3a_window_test.cpp
    tests/integration/p3_3b_cte_dag_test.cpp
    tests/integration/p3_3b_recursive_cte_test.cpp
    tests/integration/p3_3c_decorrelation_lateral_test.cpp
    tests/integration/p3_4a_parallel_runtime_filter_test.cpp
    tests/integration/p3_4b_array_struct_test.cpp
  )
  target_link_libraries(rocksql_integration_tests PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(rocksql_integration_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_integration_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "integration"
  )

  # ---------------------------------------------------------------------------
  # Tier 2: Auto-Discovered sqllogictest Suite (`sqllogictest_suite`)
  # ---------------------------------------------------------------------------
  add_executable(sqllogictest_suite
    tests/sqllogictest/slt_runner.cpp
    tests/sqllogictest/slt_test.cpp
  )
  target_link_libraries(sqllogictest_suite PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(sqllogictest_suite PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(sqllogictest_suite PRIVATE
    ROCKSQL_SLT_SUITE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/sqllogictest/suites"
  )

  # Note: running `./build/sqllogictest_suite` directly discovers any newly
  # added `.test` file under `suites/` with zero rebuild; `ctest -L slt` uses
  # `PRE_TEST` discovery caching and refreshes automatically when reconfigured
  # or when `build/sqllogictest_suite_*_tests.cmake` is removed.
  gtest_discover_tests(sqllogictest_suite
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "slt"
  )

  # ---------------------------------------------------------------------------
  # Tier 3: Live TCP PostgreSQL Wire & Driver E2E Suite (`e2e_pytest`)
  # ---------------------------------------------------------------------------
  # Points explicitly to project-local `.venv/bin/pytest` (provisioned via
  # `scripts/setup-e2e-venv.sh`) so `ctest -L e2e` fails loudly if `.venv/` is
  # missing rather than silently skipping or falling back to system Python.
  add_test(
    NAME e2e_pytest
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/pytest -v ${CMAKE_CURRENT_SOURCE_DIR}/tests/e2e
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )
  set_tests_properties(e2e_pytest PROPERTIES
    ENVIRONMENT "ROCKSQL_SERVER_BIN=$<TARGET_FILE:rocksql-server>"
    LABELS "e2e"
  )
endif()
