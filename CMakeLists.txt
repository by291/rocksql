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
  src/common/logging.cpp
  src/common/text_utils.cpp
  src/common/value.cpp
  src/storage/rocks_engine.cpp
  src/storage/key_codec.cpp
  src/storage/row_codec.cpp
  src/txn/txn_write_buffer.cpp
  src/txn/txn_manager.cpp
  src/txn/txn_iterator.cpp
  src/txn/mvcc_gc.cpp
  src/catalog/catalog.cpp
  src/catalog/catalog_codec.cpp
  src/catalog/pg_catalog/registry.cpp
  src/catalog/pg_catalog/live_tables.cpp
  src/catalog/pg_catalog/static_tables.cpp
  src/catalog/pg_catalog/empty_views.cpp
  src/catalog/pg_catalog/pg_formatters.cpp
  src/parser/parse_expr.cpp
  src/parser/parse_stmt.cpp
  src/binder/binder.cpp
  src/binder/bind_expr.cpp
  src/binder/bind_functions.cpp
  src/binder/bind_select.cpp
  src/binder/bound_expr_utils.cpp
  src/function/function_registry.cpp
  src/function/function_helpers.cpp
  src/function/math_functions.cpp
  src/function/string_functions.cpp
  src/function/array_functions.cpp
  src/function/pg_catalog_functions.cpp
  src/planner/logical_planner.cpp
  src/planner/physical_planner.cpp
  src/planner/explain.cpp
  src/optimizer/optimizer.cpp
  src/optimizer/constant_folding.cpp
  src/optimizer/predicate_pushdown.cpp
  src/optimizer/index_selection.cpp
  src/optimizer/column_pruning.cpp
  src/optimizer/cost_model.cpp
  src/optimizer/join_order.cpp
  src/optimizer/subquery_decorrelate.cpp
  src/execution/vector.cpp
  src/execution/data_chunk.cpp
  src/execution/expression_executor.cpp
  src/execution/expr/numeric_ops.cpp
  src/execution/expr/subquery_executor.cpp
  src/execution/pipeline.cpp
  src/execution/tuple_utils.cpp
  src/execution/operators/seq_scan.cpp
  src/execution/operators/virtual_scan.cpp
  src/execution/operators/filter.cpp
  src/execution/operators/projection.cpp
  src/execution/operators/values.cpp
  src/execution/operators/insert.cpp
  src/execution/operators/index_scan.cpp
  src/execution/operators/update.cpp
  src/execution/operators/delete.cpp
  src/execution/operators/limit.cpp
  src/execution/operators/sort.cpp
  src/execution/operators/distinct.cpp
  src/execution/operators/hash_agg.cpp
  src/execution/operators/hash_join.cpp
  src/execution/operators/nested_loop_join.cpp
  src/execution/operators/union_table_func.cpp
  src/server/cli_config.cpp
  src/server/database.cpp
  src/server/session.cpp
  src/server/session_extended.cpp
  src/server/wire_codec.cpp
  src/server/pg_wire.cpp
  src/server/pg_connection.cpp
  src/server/pg_server.cpp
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
  add_executable(common_test tests/unit/common_test.cpp)
  target_link_libraries(common_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(common_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME common_test COMMAND common_test)

  add_executable(logging_cli_test tests/unit/logging_cli_test.cpp)
  target_link_libraries(logging_cli_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(logging_cli_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME logging_cli_test COMMAND logging_cli_test)

  add_executable(m3_types_codec_test tests/unit/m3_types_codec_test.cpp)
  target_link_libraries(m3_types_codec_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_types_codec_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_types_codec_test COMMAND m3_types_codec_test)

  add_executable(m3_expressions_test tests/unit/m3_expressions_test.cpp)
  target_link_libraries(m3_expressions_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_expressions_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_expressions_test COMMAND m3_expressions_test)

  add_executable(function_registry_test tests/unit/function_registry_test.cpp)
  target_link_libraries(function_registry_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(function_registry_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME function_registry_test COMMAND function_registry_test)

  add_executable(storage_codec_test tests/unit/storage_codec_test.cpp)
  target_link_libraries(storage_codec_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(storage_codec_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME storage_codec_test COMMAND storage_codec_test)

  add_executable(index_codec_range_test tests/unit/index_codec_range_test.cpp)
  target_link_libraries(index_codec_range_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(index_codec_range_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME index_codec_range_test COMMAND index_codec_range_test)

  add_executable(txn_write_buffer_test tests/unit/txn_write_buffer_test.cpp)
  target_link_libraries(txn_write_buffer_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(txn_write_buffer_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME txn_write_buffer_test COMMAND txn_write_buffer_test)

  add_executable(txn_m1_test tests/unit/txn_m1_test.cpp)
  target_link_libraries(txn_m1_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(txn_m1_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME txn_m1_test COMMAND txn_m1_test)

  add_executable(mvcc_gc_test tests/unit/mvcc_gc_test.cpp)
  target_link_libraries(mvcc_gc_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(mvcc_gc_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME mvcc_gc_test COMMAND mvcc_gc_test)

  add_executable(catalog_test tests/unit/catalog_test.cpp)
  target_link_libraries(catalog_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(catalog_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME catalog_test COMMAND catalog_test)

  add_executable(catalog_index_test tests/unit/catalog_index_test.cpp)
  target_link_libraries(catalog_index_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(catalog_index_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME catalog_index_test COMMAND catalog_index_test)

  add_executable(virtual_catalog_test tests/unit/virtual_catalog_test.cpp)
  target_link_libraries(virtual_catalog_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(virtual_catalog_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME virtual_catalog_test COMMAND virtual_catalog_test)

  add_executable(parser_test tests/unit/parser_test.cpp)
  target_link_libraries(parser_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(parser_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME parser_test COMMAND parser_test)

  add_executable(binder_planner_test tests/unit/binder_planner_test.cpp)
  target_link_libraries(binder_planner_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(binder_planner_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME binder_planner_test COMMAND binder_planner_test)

  add_executable(m2_parser_binder_test tests/unit/m2_parser_binder_test.cpp)
  target_link_libraries(m2_parser_binder_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m2_parser_binder_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2_parser_binder_test COMMAND m2_parser_binder_test)

  add_executable(m3_parser_binder_test tests/unit/m3_parser_binder_test.cpp)
  target_link_libraries(m3_parser_binder_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_parser_binder_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_parser_binder_test COMMAND m3_parser_binder_test)

  add_executable(m4_params_test tests/unit/m4_params_test.cpp)
  target_link_libraries(m4_params_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m4_params_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m4_params_test COMMAND m4_params_test)

  add_executable(m3_stats_analyze_test tests/unit/m3_stats_analyze_test.cpp)
  target_link_libraries(m3_stats_analyze_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_stats_analyze_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_stats_analyze_test COMMAND m3_stats_analyze_test)

  add_executable(m2_planner_explain_test tests/unit/m2_planner_explain_test.cpp)
  target_link_libraries(m2_planner_explain_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m2_planner_explain_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2_planner_explain_test COMMAND m2_planner_explain_test)

  add_executable(m3_optimizer_test tests/unit/m3_optimizer_test.cpp)
  target_link_libraries(m3_optimizer_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_optimizer_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_optimizer_test COMMAND m3_optimizer_test)

  add_executable(vector_exec_test tests/unit/vector_exec_test.cpp)
  target_link_libraries(vector_exec_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(vector_exec_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME vector_exec_test COMMAND vector_exec_test)

  add_executable(embedded_m1_test tests/integration/embedded_m1_test.cpp)
  target_link_libraries(embedded_m1_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(embedded_m1_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME embedded_m1_test COMMAND embedded_m1_test)

  add_executable(m2_dml_index_test tests/integration/m2_dml_index_test.cpp)
  target_link_libraries(m2_dml_index_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m2_dml_index_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2_dml_index_test COMMAND m2_dml_index_test)

  add_executable(m2_txn_concurrency_test tests/integration/m2_txn_concurrency_test.cpp)
  target_link_libraries(m2_txn_concurrency_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m2_txn_concurrency_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m2_txn_concurrency_test COMMAND m2_txn_concurrency_test)

  add_executable(txn_savepoint_readonly_test tests/integration/txn_savepoint_readonly_test.cpp)
  target_link_libraries(txn_savepoint_readonly_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(txn_savepoint_readonly_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME txn_savepoint_readonly_test COMMAND txn_savepoint_readonly_test)

  add_executable(m3_agg_sort_limit_test tests/integration/m3_agg_sort_limit_test.cpp)
  target_link_libraries(m3_agg_sort_limit_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_agg_sort_limit_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_agg_sort_limit_test COMMAND m3_agg_sort_limit_test)

  add_executable(m3_join_exec_test tests/integration/m3_join_exec_test.cpp)
  target_link_libraries(m3_join_exec_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m3_join_exec_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m3_join_exec_test COMMAND m3_join_exec_test)

  add_executable(m4_cte_derived_test tests/integration/m4_cte_derived_test.cpp)
  target_link_libraries(m4_cte_derived_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m4_cte_derived_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m4_cte_derived_test COMMAND m4_cte_derived_test)

  add_executable(m4_subquery_exec_test tests/integration/m4_subquery_exec_test.cpp)
  target_link_libraries(m4_subquery_exec_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m4_subquery_exec_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m4_subquery_exec_test COMMAND m4_subquery_exec_test)

  add_executable(m4_decorrelate_test tests/integration/m4_decorrelate_test.cpp)
  target_link_libraries(m4_decorrelate_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m4_decorrelate_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m4_decorrelate_test COMMAND m4_decorrelate_test)

  add_executable(m4_pg_catalog_test tests/integration/m4_pg_catalog_test.cpp)
  target_link_libraries(m4_pg_catalog_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m4_pg_catalog_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m4_pg_catalog_test COMMAND m4_pg_catalog_test)

  add_executable(pg_wire_test tests/unit/pg_wire_test.cpp)
  target_link_libraries(pg_wire_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(pg_wire_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME pg_wire_test COMMAND pg_wire_test)

  add_executable(m4_extended_wire_test tests/unit/m4_extended_wire_test.cpp)
  target_link_libraries(m4_extended_wire_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(m4_extended_wire_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME m4_extended_wire_test COMMAND m4_extended_wire_test)

  add_executable(asio_server_test tests/unit/asio_server_test.cpp)
  target_link_libraries(asio_server_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(asio_server_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME asio_server_test COMMAND asio_server_test)

  add_executable(psql_e2e_test tests/integration/psql_e2e_test.cpp)
  target_link_libraries(psql_e2e_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(psql_e2e_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME psql_e2e_test COMMAND psql_e2e_test)

  add_executable(psql_m2_e2e_test tests/integration/psql_m2_e2e_test.cpp)
  target_link_libraries(psql_m2_e2e_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(psql_m2_e2e_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME psql_m2_e2e_test COMMAND psql_m2_e2e_test)

  add_executable(psql_m3_e2e_test tests/integration/psql_m3_e2e_test.cpp)
  target_link_libraries(psql_m3_e2e_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(psql_m3_e2e_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME psql_m3_e2e_test COMMAND psql_m3_e2e_test)

  add_executable(psql_m4_e2e_test tests/integration/psql_m4_e2e_test.cpp)
  target_link_libraries(psql_m4_e2e_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(psql_m4_e2e_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME psql_m4_e2e_test COMMAND psql_m4_e2e_test)

  add_executable(sqllogictest_suite
    tests/sqllogictest/slt_runner.cpp
    tests/sqllogictest/slt_test.cpp
  )
  target_link_libraries(sqllogictest_suite PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(sqllogictest_suite PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(sqllogictest_suite PRIVATE
    ROCKSQL_SLT_SUITE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/sqllogictest/suites"
  )
  add_test(NAME sqllogictest_suite COMMAND sqllogictest_suite)
endif()
