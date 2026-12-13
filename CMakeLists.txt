cmake_minimum_required(VERSION 3.22)
project(rocksql VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

find_package(RocksDB CONFIG REQUIRED)
find_package(lz4 CONFIG REQUIRED)
find_package(zstd CONFIG REQUIRED)
find_package(simdjson CONFIG REQUIRED)
find_package(xxHash CONFIG REQUIRED)
find_package(unordered_dense CONFIG REQUIRED)
find_package(re2 CONFIG REQUIRED)
find_package(unofficial-libpg-query CONFIG REQUIRED)
find_package(protobuf CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(asio CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)

# Generate Protobuf binary catalog bindings into build-tree directory so
# `protobuf::libprotobuf` and generated `.pb.h` headers remain strictly
# `PRIVATE` to `catalog_codec.cpp`.
set(CATALOG_PROTO_FILE "${CMAKE_CURRENT_SOURCE_DIR}/src/catalog/proto/catalog.proto")
set(CATALOG_PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${CATALOG_PROTO_GEN_DIR}/catalog/proto")
set(CATALOG_PROTO_PB_CC "${CATALOG_PROTO_GEN_DIR}/catalog/proto/catalog.pb.cc")
set(CATALOG_PROTO_PB_H "${CATALOG_PROTO_GEN_DIR}/catalog/proto/catalog.pb.h")

add_custom_command(
  OUTPUT "${CATALOG_PROTO_PB_CC}" "${CATALOG_PROTO_PB_H}"
  COMMAND $<TARGET_FILE:protobuf::protoc>
          "--proto_path=${CMAKE_CURRENT_SOURCE_DIR}/src"
          "--cpp_out=${CATALOG_PROTO_GEN_DIR}"
          "${CATALOG_PROTO_FILE}"
  DEPENDS "${CATALOG_PROTO_FILE}" protobuf::protoc
  COMMENT "Generating Protobuf C++ bindings for catalog.proto"
  VERBATIM
)

# Silence third-party generated code warnings under `-Wall -Wextra -Wpedantic`.
set_source_files_properties("${CATALOG_PROTO_PB_CC}" PROPERTIES
  COMPILE_OPTIONS "-w"
)

# Generate Protobuf binary columnar bindings into build-tree directory so
# `protobuf::libprotobuf` and `columnar.pb.h` remain strictly `PRIVATE` to
# `rocksql_columnar` (`pax_codec.cpp` and `columnar_manifest.cpp`).
set(COLUMNAR_PROTO_FILE "${CMAKE_CURRENT_SOURCE_DIR}/src/columnar/proto/columnar.proto")
set(COLUMNAR_PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${COLUMNAR_PROTO_GEN_DIR}/columnar/proto")
set(COLUMNAR_PROTO_PB_CC "${COLUMNAR_PROTO_GEN_DIR}/columnar/proto/columnar.pb.cc")
set(COLUMNAR_PROTO_PB_H "${COLUMNAR_PROTO_GEN_DIR}/columnar/proto/columnar.pb.h")

add_custom_command(
  OUTPUT "${COLUMNAR_PROTO_PB_CC}" "${COLUMNAR_PROTO_PB_H}"
  COMMAND $<TARGET_FILE:protobuf::protoc>
          "--proto_path=${CMAKE_CURRENT_SOURCE_DIR}/src"
          "--cpp_out=${COLUMNAR_PROTO_GEN_DIR}"
          "${COLUMNAR_PROTO_FILE}"
  DEPENDS "${COLUMNAR_PROTO_FILE}" protobuf::protoc
  COMMENT "Generating Protobuf C++ bindings for columnar.proto"
  VERBATIM
)

# Silence third-party generated code warnings under `-Wall -Wextra -Wpedantic`.
set_source_files_properties("${COLUMNAR_PROTO_PB_CC}" PROPERTIES
  COMPILE_OPTIONS "-w"
)

# =============================================================================
# Full-Stack Acyclic Static Library DAG (17 Libraries, 0 SCCs)
# =============================================================================
#   rocksql_common            (common/{base,types}: stateless primitives; PUBLIC: fmt, xxHash; PRIVATE: simdjson, re2)
#     ├── rocksql_parser      (PRIVATE: libpg-query)
#     └── rocksql_common_obs  (common/observability + blocking_wait_scope; PUBLIC: spdlog)
#           ├── rocksql_function
#           ├── rocksql_storage   (PRIVATE: RocksDB)
#           └── rocksql_common_res (common/resource: memory_pool, scheduler, spill_engine; PUBLIC: unordered_dense; PRIVATE: lz4, zstd)
#                 ├── rocksql_common_vector (common/vector: Vector, DataChunk, HashTable, TupleDataCollection)
#                 └── rocksql_txn           (+ rocksql_storage)
#                       └── rocksql_catalog (PRIVATE: protobuf)
#                             ├── rocksql_columnar (+ rocksql_common_vector; PRIVATE: protobuf, lz4, zstd)
#                             ├── rocksql_physical_plan (+ rocksql_function)
#                             │     └── rocksql_execution (+ rocksql_common_vector, rocksql_columnar)
#                             └── rocksql_binder (+ rocksql_parser, rocksql_function)
#                                   └── rocksql_planner (+ rocksql_physical_plan)
#                                         └── rocksql_optimizer
#                                               └── rocksql_ddl (+ rocksql_execution)
#                                                     └── rocksql_server (PRIVATE: CLI11, asio)

# 1. `rocksql_common`: Pure stateless base primitives, SQL enums, types, values & codecs.
add_library(rocksql_common STATIC
  src/common/base/text_utils.cpp
  src/common/types/composite_codec.cpp
  src/common/types/jsonb_utils.cpp
  src/common/types/timezone.cpp
  src/common/types/type.cpp
  src/common/types/value.cpp
  src/common/types/value_compare.cpp
  src/common/types/value_composite.cpp
  src/common/types/value_datetime.cpp
  src/common/types/value_numeric_cast.cpp
)
# Expose src/ publicly so all engine modules and tests include headers uniformly
# as "common/base/status.hpp", "common/observability/logging.hpp", etc.
target_include_directories(rocksql_common
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(rocksql_common PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_common
  PUBLIC
    fmt::fmt
    xxHash::xxhash
  PRIVATE
    simdjson::simdjson
    re2::re2
)

# 1b. `rocksql_common_obs`: Structured logging v2 gateway, Flight Recorder,
#     engine telemetry, session activity, and blocking-wait scope hooks.
add_library(rocksql_common_obs STATIC
  src/common/observability/blocking_wait_scope.cpp
  src/common/observability/flight_recorder.cpp
  src/common/observability/logging.cpp
  src/common/observability/session_activity.cpp
)
target_compile_options(rocksql_common_obs PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_common_obs
  PUBLIC
    rocksql_common
    spdlog::spdlog
)

# 1c. `rocksql_common_res`: Unified memory pool governance, cooperative MLFQ
#     scheduler, workload budgets, and compressed spill I/O engine.
add_library(rocksql_common_res STATIC
  src/common/resource/cooperative_scheduler.cpp
  src/common/resource/memory_pool.cpp
  src/common/resource/sorted_spill_file.cpp
  src/common/resource/spill_engine.cpp
  src/common/resource/workload_budget.cpp
)
target_compile_options(rocksql_common_res PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_common_res
  PUBLIC
    rocksql_common_obs
    unordered_dense::unordered_dense
  PRIVATE
    lz4::lz4
    zstd::libzstd
)

# 2. `rocksql_storage`: RocksDB Pimpl isolation, key/row codecs, storage perf.
add_library(rocksql_storage STATIC
  src/storage/rocks_engine.cpp
  src/storage/storage_access.cpp
  src/storage/storage_perf.cpp
  src/storage/key_codec.cpp
  src/storage/row_codec.cpp
)
target_compile_options(rocksql_storage PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_storage
  PUBLIC
    rocksql_common_obs
  PRIVATE
    RocksDB::rocksdb
)

# 3. `rocksql_txn`: MVCC transactions, write buffer, spill store, locks, SSI, GC.
add_library(rocksql_txn STATIC
  src/txn/change_stream.cpp
  src/txn/commit_watermark_tracker.cpp
  src/txn/lock_manager.cpp
  src/txn/ssi_manager.cpp
  src/txn/txn_write_buffer.cpp
  src/txn/txn_write_buffer_codec.cpp
  src/txn/txn.cpp
  src/txn/txn_manager.cpp
  src/txn/txn_iterator.cpp
  src/txn/mvcc_gc.cpp
)
target_compile_options(rocksql_txn PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_txn
  PUBLIC
    rocksql_storage
    rocksql_common_res
)

# 4. `rocksql_catalog`: MVCC UDT `cf_meta` Protobuf catalog & virtual pg_catalog.
add_library(rocksql_catalog STATIC
  "${CATALOG_PROTO_PB_CC}"
  src/catalog/catalog.cpp
  src/catalog/catalog_codec.cpp
  src/catalog/catalog_store.cpp
  src/catalog/deferred_drop_queue.cpp
  src/catalog/sequence_manager.cpp
  src/catalog/stats_manager.cpp
  src/catalog/pg_catalog/registry.cpp
  src/catalog/pg_catalog/live_tables.cpp
  src/catalog/pg_catalog/static_tables.cpp
  src/catalog/pg_catalog/empty_views.cpp
  src/catalog/pg_catalog/pg_formatters.cpp
)
target_include_directories(rocksql_catalog
  SYSTEM PRIVATE "${CATALOG_PROTO_GEN_DIR}"
)
# Prebuilt vcpkg `libprotobuf.a` is built without `-fsanitize=address` (so
# `PROTOBUF_MESSAGE_GLOBALS` is OFF inside the library). Protobuf v36's
# `port_def.inc` turns `PROTOBUF_MESSAGE_GLOBALS` ON whenever
# `ABSL_HAVE_ADDRESS_SANITIZER` is active, which mismatches `libprotobuf.a`'s
# `TcParser` table layout under `-fsanitize=address`. Opt out here so
# `catalog.pb.cc` and `catalog_codec.cpp` stay ABI-compatible with vcpkg
# `libprotobuf.a` while keeping full ASan instrumentation on `rocksql_catalog`.
target_compile_definitions(rocksql_catalog
  PRIVATE
    PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT
)
target_compile_options(rocksql_catalog PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_catalog
  PUBLIC
    rocksql_txn
  PRIVATE
    protobuf::libprotobuf
)

# 5. `rocksql_parser`: Pure syntactic PostgreSQL SQL parser (`libpg-query`
#    Pimpl isolation) and unbound AST / formatter / visitor utilities.
add_library(rocksql_parser STATIC
  src/parser/ast_format.cpp
  src/parser/parse_ddl.cpp
  src/parser/parse_expr.cpp
  src/parser/parse_stmt.cpp
)
target_compile_options(rocksql_parser PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_parser
  PUBLIC
    rocksql_common
  PRIVATE
    unofficial::libpg-query::libpg-query
)

# 6. `rocksql_common_vector`: Columnar vector, DataChunk, SwissTable, RowLayout
#    & TupleDataCollection primitives (strictly acyclic over common_res).
add_library(rocksql_common_vector STATIC
  src/common/vector/chunk_utils.cpp
  src/common/vector/data_chunk.cpp
  src/common/vector/tuple_data_collection.cpp
  src/common/vector/vector.cpp
)
target_compile_options(rocksql_common_vector PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_common_vector
  PUBLIC
    rocksql_common_res
)

# 7. `rocksql_columnar`: Native PAX columnar replica engine, adaptive
#    encodings, ZoneMaps, and format-agnostic `TableScanSession` contract
#    (strictly acyclic over `rocksql_catalog` and `rocksql_common_vector`).
add_library(rocksql_columnar STATIC
  "${COLUMNAR_PROTO_PB_CC}"
  src/columnar/columnar_manager.cpp
  src/columnar/columnar_manifest.cpp
  src/columnar/columnar_replica.cpp
  src/columnar/columnar_scan_session.cpp
  src/columnar/delta_store.cpp
  src/columnar/pax_codec.cpp
  src/columnar/pax_segment_reader.cpp
  src/columnar/pax_segment_writer.cpp
  src/columnar/segment_delete_map.cpp
  src/columnar/table_scan_session.cpp
)
target_include_directories(rocksql_columnar
  SYSTEM PRIVATE "${COLUMNAR_PROTO_GEN_DIR}"
)
# Keep `columnar.pb.cc` and columnar protobuf codecs ABI-compatible with
# prebuilt vcpkg `libprotobuf.a` under `-fsanitize=address`.
target_compile_definitions(rocksql_columnar
  PRIVATE
    PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT
)
target_compile_options(rocksql_columnar PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_columnar
  PUBLIC
    rocksql_catalog
    rocksql_common_vector
  PRIVATE
    protobuf::libprotobuf
    lz4::lz4
    zstd::libzstd
)

# 8. `rocksql_function`: Pure built-in function metadata descriptors and
#    `FunctionRegistry` singleton (strictly acyclic over `rocksql_common_obs`).
add_library(rocksql_function STATIC
  src/function/builtin_function_metadata.cpp
  src/function/function_registry.cpp
)
target_compile_options(rocksql_function PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_function
  PUBLIC
    rocksql_common_obs
)

# 9. `rocksql_binder`: SQL name/type resolver, bound IR, and built-in function
#    binders (strictly acyclic over catalog, parser, and function metadata).
add_library(rocksql_binder STATIC
  src/binder/binder.cpp
  src/binder/bind_ddl.cpp
  src/binder/bind_dml.cpp
  src/binder/bind_expr.cpp
  src/binder/bind_functions.cpp
  src/binder/bind_select.cpp
  src/binder/bound_expr_utils.cpp
  src/binder/parsed_expr_cache.cpp
  src/binder/functions/aggregate_bind.cpp
  src/binder/functions/array_bind.cpp
  src/binder/functions/builtin_binders.cpp
  src/binder/functions/datetime_bind.cpp
  src/binder/functions/function_bind_helpers.cpp
  src/binder/functions/jsonb_bind.cpp
  src/binder/functions/math_bind.cpp
  src/binder/functions/pg_catalog_bind.cpp
  src/binder/functions/sequence_bind.cpp
  src/binder/functions/string_bind.cpp
  src/binder/functions/table_bind.cpp
)
target_compile_options(rocksql_binder PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_binder
  PUBLIC
    rocksql_catalog
    rocksql_parser
    rocksql_function
)

# 10. `rocksql_physical_plan`: Binder-free physical IR (`PhysicalExpr`,
#     `PhysicalPlanNode`, `plan_types`, `const_eval`, `explain`). Strictly
#     acyclic over `rocksql_catalog` and `rocksql_function` with zero `binder/`,
#     `parser/`, or `logical_plan` dependencies.
add_library(rocksql_physical_plan STATIC
  src/planner/const_eval.cpp
  src/planner/explain.cpp
  src/planner/physical_expr.cpp
  src/planner/physical_plan.cpp
)
target_compile_options(rocksql_physical_plan PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_physical_plan
  PUBLIC
    rocksql_catalog
    rocksql_function
)

# 11. `rocksql_execution`: Vectorized expression engine, built-in function
#     kernels, physical operators, pipeline scheduler, FK enforcer, and stats
#     analyzer. Links strictly `rocksql_physical_plan` + `rocksql_common_vector`
#     + `rocksql_columnar` (zero `binder/`, `parser/`, `planner/logical_plan`,
#     or `optimizer/`).
add_library(rocksql_execution STATIC
  src/execution/expression_executor.cpp
  src/execution/expr/numeric_ops.cpp
  src/execution/expr/subquery_executor.cpp
  src/execution/expr/vector_cast.cpp
  src/execution/functions/aggregate_kernels.cpp
  src/execution/functions/array_kernels.cpp
  src/execution/functions/builtin_kernels.cpp
  src/execution/functions/datetime_kernels.cpp
  src/execution/functions/function_eval_helpers.cpp
  src/execution/functions/jsonb_kernels.cpp
  src/execution/functions/math_kernels.cpp
  src/execution/functions/pg_catalog_kernels.cpp
  src/execution/functions/sequence_kernels.cpp
  src/execution/functions/string_kernels.cpp
  src/execution/functions/table_kernels.cpp
  src/execution/fk_enforcer.cpp
  src/execution/perf_profiler.cpp
  src/execution/pipeline.cpp
  src/execution/pipeline_driver.cpp
  src/execution/telemetry.cpp
  src/execution/parallel_gather.cpp
  src/execution/dag_scheduler.cpp
  src/execution/aqe_safety_gates.cpp
  src/execution/pipeline_builder.cpp
  src/execution/pipeline_builder_scans.cpp
  src/execution/pipeline_builder_joins.cpp
  src/execution/pipeline_builder_analytics.cpp
  src/execution/pipeline_builder_setops_dml.cpp
  src/execution/point_executor.cpp
  src/execution/range_split_utils.cpp
  src/execution/runtime_filter.cpp
  src/execution/tuple_utils.cpp
  src/execution/operators/seq_scan.cpp
  src/execution/row_store_scan_session.cpp
  src/execution/operators/virtual_scan.cpp
  src/execution/operators/filter.cpp
  src/execution/operators/projection.cpp
  src/execution/operators/values.cpp
  src/execution/operators/insert.cpp
  src/execution/operators/index_scan.cpp
  src/execution/operators/multi_index_scan.cpp
  src/execution/operators/update.cpp
  src/execution/operators/update_plan_buffer.cpp
  src/execution/operators/dml_target_pk_set.cpp
  src/execution/operators/delete.cpp
  src/execution/operators/lock_rows.cpp
  src/execution/operators/limit.cpp
  src/execution/operators/sort.cpp
  src/execution/operators/topn.cpp
  src/execution/operators/partitioned_topn.cpp
  src/execution/operators/distinct.cpp
  src/execution/operators/hash_agg_state.cpp
  src/execution/operators/hash_agg_sink.cpp
  src/execution/operators/hash_agg_combine.cpp
  src/execution/operators/hash_agg_source.cpp
  src/execution/operators/stream_agg.cpp
  src/execution/operators/hash_join_build.cpp
  src/execution/operators/hash_join_probe.cpp
  src/execution/operators/hash_join_spill.cpp
  src/execution/operators/merge_join.cpp
  src/execution/operators/range_join.cpp
  src/execution/operators/asof_join.cpp
  src/execution/operators/nested_loop_join.cpp
  src/execution/operators/index_nested_loop_join.cpp
  src/execution/operators/adaptive_join.cpp
  src/execution/operators/dependent_join.cpp
  src/execution/operators/set_op.cpp
  src/execution/operators/window_frame.cpp
  src/execution/operators/window.cpp
  src/execution/operators/cte.cpp
  src/execution/operators/union_table_func.cpp
  src/execution/stats/stats_analyzer.cpp
)
target_compile_options(rocksql_execution PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_execution
  PUBLIC
    rocksql_physical_plan
    rocksql_common_vector
    rocksql_columnar
)

# 12. `rocksql_planner`: Bound AST -> `LogicalPlanNode` lowering (`LogicalPlanner`).
add_library(rocksql_planner STATIC
  src/planner/logical_planner.cpp
)
target_compile_options(rocksql_planner PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_planner
  PUBLIC
    rocksql_binder
    rocksql_physical_plan
)

# 13. `rocksql_optimizer`: Logical RBO/CBO, selectivity & cost models, physical
#     lowering (`BoundExpr` -> `PhysicalExpr`), and top-level `Planner` facade.
add_library(rocksql_optimizer STATIC
  src/optimizer/physical_expr_lowering.cpp
  src/optimizer/physical_planner.cpp
  src/optimizer/point_planner.cpp
  src/optimizer/optimizer.cpp
  src/optimizer/expr_properties.cpp
  src/optimizer/value_domain.cpp
  src/optimizer/constant_folding.cpp
  src/optimizer/outer_join_simplify.cpp
  src/optimizer/predicate_pushdown.cpp
  src/optimizer/equivalence_class.cpp
  src/optimizer/index_selection.cpp
  src/optimizer/inlj_selection.cpp
  src/optimizer/in_list_rewrite.cpp
  src/optimizer/constraint_rewrites.cpp
  src/optimizer/eager_aggregation.cpp
  src/optimizer/partitioned_topn.cpp
  src/optimizer/cte_cost_optimizer.cpp
  src/optimizer/column_pruning.cpp
  src/optimizer/cost_model_logical.cpp
  src/optimizer/cost_model_physical.cpp
  src/optimizer/logical_properties.cpp
  src/optimizer/selectivity_scalar.cpp
  src/optimizer/selectivity_extended.cpp
  src/optimizer/selectivity_join_index.cpp
  src/optimizer/psp_dispatcher.cpp
  src/optimizer/physical_properties.cpp
  src/optimizer/physical_optimizer.cpp
  src/optimizer/physical_join_lowering.cpp
  src/optimizer/physical_ordered_agg.cpp
  src/optimizer/runtime_filter_pushdown.cpp
  src/optimizer/join_hypergraph.cpp
  src/optimizer/join_order.cpp
  src/optimizer/param_substitution.cpp
  src/optimizer/correl_analysis.cpp
  src/optimizer/subquery_decorrelate.cpp
)
target_compile_options(rocksql_optimizer PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_optimizer
  PUBLIC
    rocksql_planner
)

# 14. `rocksql_ddl`: Transactional DDL & ALTER TABLE backfill/validation engine.
add_library(rocksql_ddl STATIC
  src/ddl/ddl_executor.cpp
  src/ddl/alter_table_executor.cpp
)
target_compile_options(rocksql_ddl PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_ddl
  PUBLIC
    rocksql_optimizer
    rocksql_execution
)

# 15. `rocksql_server`: Embedded `Database`/`Session`, plan cache, MDL, GUC,
#     resource scheduling, CLI config, and PostgreSQL v3 wire server.
add_library(rocksql_server STATIC
  src/server/cli_config.cpp
  src/server/database.cpp
  src/server/mdl_extractor.cpp
  src/server/resource_scheduler.cpp
  src/server/session.cpp
  src/server/plan_cache_manager.cpp
  src/server/session_streaming.cpp
  src/server/session_utility.cpp
  src/server/metadata_lock_planner.cpp
  src/server/session_extended.cpp
  src/server/guc_registry.cpp
  src/server/txn_statement_scope.cpp
  src/server/wire/wire_codec.cpp
  src/server/wire/pg_wire.cpp
  src/server/wire/pg_connection.cpp
  src/server/wire/pg_server.cpp
)
target_compile_options(rocksql_server PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_server
  PUBLIC
    rocksql_ddl
  PRIVATE
    CLI11::CLI11
    asio::asio
)

add_executable(rocksql-server src/main.cpp)
target_link_libraries(rocksql-server PRIVATE rocksql_server)
target_compile_options(rocksql-server PRIVATE -Wall -Wextra -Wpedantic)

if(BUILD_TESTING)
  # ===========================================================================
  # Three-Tier Testing Architecture
  # ===========================================================================
  # Tier 1a (unit):        5 layer-linked C++ subsystem unit test binaries
  #                        (`rocksql_storage_txn_tests`, `rocksql_execution_tests`,
  #                        `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`,
  #                        `rocksql_engine_unit_tests`) — sandbox-safe (no TCP bind).
  # Tier 1b (integration): `rocksql_integration_tests` (65 sources) — sandbox-safe
  #                        embedded Database/Session end-to-end tests.
  # Tier 2  (slt):         `sqllogictest_suite` — zero-recompile `.test` runner
  #                        auto-discovering `tests/sqllogictest/suites/*.test`.
  # Tier 3  (e2e):         `e2e_pytest` — live TCP `rocksql-server` tests via
  #                        `pytest` + `psycopg` + `psql` in project `.venv/`.
  #
  # All C++ GoogleTest binaries use `DISCOVERY_MODE PRE_TEST` + `LABELS` so:
  # - `ctest -R <TestName>` preserves fine-grained per-test filtering.
  # - `ctest -L <subsystem>` runs a single unit tier (`storage_txn`, `execution`,
  #   `frontend_opt`, `server_wire`, `engine_unit`).
  # - `ctest -LE e2e` runs all sandbox-safe C++ and SLT suites without TCP bind.
  # - `ctest -L e2e` runs the live TCP Python E2E suite against rocksql-server.
  include(GoogleTest)

  # ---------------------------------------------------------------------------
  # Tier 1a-1: Common / Storage / Txn / Catalog Unit Tests
  #            (links strictly `rocksql_catalog` — zero parser/exec/server)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_storage_txn_tests
    tests/unit/common_test.cpp
    tests/unit/common_utils_test.cpp
    tests/unit/cooperative_scheduler_test.cpp
    tests/unit/storage_codec_test.cpp
    tests/unit/index_codec_range_test.cpp
    tests/unit/change_stream_test.cpp
    tests/unit/commit_watermark_tracker_test.cpp
    tests/unit/spill_store_test.cpp
    tests/unit/spill_engine_test.cpp
    tests/unit/txn_write_buffer_test.cpp
    tests/unit/txn_mvcc_test.cpp
    tests/unit/lock_manager_test.cpp
    tests/unit/ssi_manager_test.cpp
    tests/unit/catalog_index_test.cpp
    tests/unit/catalog_sequence_test.cpp
    tests/unit/catalog_fk_overlay_test.cpp
    tests/unit/schema_view_overlay_test.cpp
  )
  target_link_libraries(rocksql_storage_txn_tests
    PRIVATE
      rocksql_catalog
      GTest::gtest_main
  )
  target_include_directories(rocksql_storage_txn_tests SYSTEM PRIVATE
    $<TARGET_PROPERTY:RocksDB::rocksdb,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_compile_options(rocksql_storage_txn_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_storage_txn_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit;storage_txn"
  )

  # ---------------------------------------------------------------------------
  # Tier 1a-2: Execution Engine Unit Tests
  #            (links strictly `rocksql_execution` — zero binder/optimizer/server)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_execution_tests
    tests/unit/execution_test_env_init.cpp
    tests/unit/compact_agg_join_test.cpp
    tests/unit/composite_type_codec_test.cpp
    tests/unit/extended_types_functions_test.cpp
    tests/unit/memory_sort_distinct_test.cpp
    tests/unit/session_activity_test.cpp
    tests/unit/vector_exec_test.cpp
    tests/unit/storage_exec_bka_test.cpp
    tests/unit/expr_state_engine_test.cpp
    tests/unit/vector_kernels_test.cpp
    tests/unit/hash_join_swisstable_test.cpp
    tests/unit/agg_radix_sort_test.cpp
    tests/unit/native_parallel_exec_test.cpp
  )
  target_link_libraries(rocksql_execution_tests
    PRIVATE
      rocksql_execution
      GTest::gtest_main
  )
  target_include_directories(rocksql_execution_tests SYSTEM PRIVATE
    $<TARGET_PROPERTY:RocksDB::rocksdb,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_compile_options(rocksql_execution_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_execution_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit;execution"
  )

  # ---------------------------------------------------------------------------
  # Tier 1a-3: Parser / Binder / Planner / Optimizer Unit Tests
  #            (links `rocksql_optimizer` + `rocksql_execution` — zero ddl/server)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_frontend_opt_tests
    tests/unit/test_env_init.cpp
    tests/unit/parser_test.cpp
    tests/unit/analytics_parser_binder_test.cpp
    tests/unit/binder_planner_test.cpp
    tests/unit/catalog_test.cpp
    tests/unit/ec_outerjoin_test.cpp
    tests/unit/function_registry_test.cpp
    tests/unit/params_binding_test.cpp
    tests/unit/physical_props_test.cpp
    tests/unit/planner_explain_test.cpp
    tests/unit/stats_cost_test.cpp
    tests/unit/streaming_pipeline_test.cpp
    tests/unit/window_parser_props_test.cpp
  )
  target_link_libraries(rocksql_frontend_opt_tests
    PRIVATE
      rocksql_optimizer
      rocksql_execution
      GTest::gtest_main
  )
  target_include_directories(rocksql_frontend_opt_tests SYSTEM PRIVATE
    $<TARGET_PROPERTY:RocksDB::rocksdb,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_compile_options(rocksql_frontend_opt_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_frontend_opt_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit;frontend_opt"
  )

  # ---------------------------------------------------------------------------
  # Tier 1a-4: Server, Wire Protocol, Concurrency & HTAP Unit Tests
  #            (sole unit binary linking `asio::asio`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_server_wire_tests
    tests/unit/test_env_init.cpp
    tests/unit/logging_cli_test.cpp
    tests/unit/mdl_extractor_test.cpp
    tests/unit/pg_wire_test.cpp
    tests/unit/extended_wire_test.cpp
    tests/unit/asio_server_test.cpp
    tests/unit/resource_scheduler_test.cpp
    tests/unit/temp_block_manager_test.cpp
    tests/unit/mvcc_gc_test.cpp
    tests/unit/virtual_catalog_test.cpp
    tests/unit/stats_analyze_test.cpp
    tests/unit/types_codec_test.cpp
    tests/unit/window_paged_spill_test.cpp
    tests/unit/htap_isolation_test.cpp
    tests/unit/oltp_fast_path_test.cpp
    tests/unit/point_executor_test.cpp
    tests/unit/memory_governance_test.cpp
    tests/unit/memory_pool_test.cpp
    tests/unit/concurrency_mdl_analyze_test.cpp
  )
  target_link_libraries(rocksql_server_wire_tests
    PRIVATE
      rocksql_server
      asio::asio
      GTest::gtest_main
  )
  target_include_directories(rocksql_server_wire_tests SYSTEM PRIVATE
    $<TARGET_PROPERTY:RocksDB::rocksdb,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_compile_options(rocksql_server_wire_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_server_wire_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit;server_wire"
  )

  # ---------------------------------------------------------------------------
  # Tier 1a-5: Embedded-Database Engine Whitebox Unit Tests
  #            (links `rocksql_server`, zero `asio::asio`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_engine_unit_tests
    tests/unit/test_env_init.cpp
    tests/unit/agg_table_registry_test.cpp
    tests/unit/column_binding_test.cpp
    tests/unit/dml_index_parser_binder_test.cpp
    tests/unit/expr_bounds_limit_test.cpp
    tests/unit/expressions_test.cpp
    tests/unit/inlj_test.cpp
    tests/unit/logical_properties_test.cpp
    tests/unit/multirange_like_test.cpp
    tests/unit/optimizer_context_rewrite_loop_test.cpp
    tests/unit/optimizer_test.cpp
    tests/unit/physical_expr_test.cpp
    tests/unit/planner_subquery_plan_test.cpp
    tests/unit/reverse_scan_test.cpp
    tests/unit/optimizer_rewrites_test.cpp
    tests/unit/constraint_rewrites_test.cpp
    tests/unit/extended_stats_test.cpp
    tests/unit/cost_model_fk_test.cpp
    tests/unit/physical_opt_stream_agg_test.cpp
    tests/unit/dphyp_pareto_join_order_test.cpp
    tests/unit/cte_cost_multi_index_test.cpp
    tests/unit/eager_agg_partitioned_topn_test.cpp
    tests/unit/adaptive_query_exec_test.cpp
    tests/unit/psp_plan_cache_test.cpp
    tests/unit/exec_hardening_telemetry_test.cpp
    tests/unit/radix_dag_gather_parallel_test.cpp
    tests/unit/range_asof_join_rf_test.cpp
    tests/unit/columnar_pax_test.cpp
    tests/unit/columnar_manager_test.cpp
  )
  target_link_libraries(rocksql_engine_unit_tests
    PRIVATE
      rocksql_server
      GTest::gtest_main
  )
  target_include_directories(rocksql_engine_unit_tests SYSTEM PRIVATE
    $<TARGET_PROPERTY:RocksDB::rocksdb,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_compile_options(rocksql_engine_unit_tests PRIVATE -Wall -Wextra -Wpedantic)

  gtest_discover_tests(rocksql_engine_unit_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit;engine_unit"
  )

  # ---------------------------------------------------------------------------
  # Tier 1b: Consolidated Embedded Integration Tests (`rocksql_integration_tests`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_integration_tests
    tests/unit/test_env_init.cpp
    tests/integration/embedded_core_test.cpp
    tests/integration/dml_index_test.cpp
    tests/integration/txn_concurrency_test.cpp
    tests/integration/txn_savepoint_readonly_test.cpp
    tests/integration/row_locks_deadlock_test.cpp
    tests/integration/serializable_ssi_test.cpp
    tests/integration/session_timeouts_activity_test.cpp
    tests/integration/pg_stat_activity_scheduler_stats_test.cpp
    tests/integration/agg_sort_limit_test.cpp
    tests/integration/join_exec_test.cpp
    tests/integration/cte_derived_test.cpp
    tests/integration/subquery_exec_test.cpp
    tests/integration/subquery_decorrelate_basic_test.cpp
    tests/integration/pg_catalog_test.cpp
    tests/integration/transactional_ddl_test.cpp
    tests/integration/group_commit_test.cpp
    tests/integration/table_mdl_deferred_drop_test.cpp
    tests/integration/large_txn_spill_test.cpp
    tests/integration/insert_select_returning_test.cpp
    tests/integration/upsert_and_join_dml_test.cpp
    tests/integration/sequences_defaults_check_unique_test.cpp
    tests/integration/alter_truncate_ctas_fk_test.cpp
    tests/integration/view_schema_search_path_test.cpp
    tests/integration/plan_cache_test.cpp
    tests/integration/per_table_plan_cache_test.cpp
    tests/integration/streaming_portal_test.cpp
    tests/integration/extended_types_functions_test.cpp
    tests/integration/sort_distinct_spill_test.cpp
    tests/integration/agg_join_spill_test.cpp
    tests/integration/auto_analyze_test.cpp
    tests/integration/cbo_ec_outerjoin_test.cpp
    tests/integration/sort_elim_test.cpp
    tests/integration/topn_test.cpp
    tests/integration/merge_join_test.cpp
    tests/integration/agg_filter_distinct_test.cpp
    tests/integration/grouping_sets_test.cpp
    tests/integration/set_ops_test.cpp
    tests/integration/window_test.cpp
    tests/integration/cte_dag_test.cpp
    tests/integration/recursive_cte_test.cpp
    tests/integration/decorrelation_lateral_test.cpp
    tests/integration/parallel_runtime_filter_test.cpp
    tests/integration/array_struct_test.cpp
    tests/integration/optimizer_guc_test.cpp
    tests/integration/cte_stats_propagation_test.cpp
    tests/integration/optimizer_rewrites_integration_test.cpp
    tests/integration/constraint_rewrites_integration_test.cpp
    tests/integration/extended_stats_integration_test.cpp
    tests/integration/cost_model_fk_integration_test.cpp
    tests/integration/physical_opt_stream_agg_integration_test.cpp
    tests/integration/dphyp_pareto_join_order_integration_test.cpp
    tests/integration/olap_rewrites_integration_test.cpp
    tests/integration/aqe_psp_integration_test.cpp
    tests/integration/exec_hardening_integration_test.cpp
    tests/integration/storage_exec_bka_integration_test.cpp
    tests/integration/expr_state_integration_test.cpp
    tests/integration/vector_kernels_integration_test.cpp
    tests/integration/hash_join_swisstable_integration_test.cpp
    tests/integration/agg_radix_sort_integration_test.cpp
    tests/integration/native_parallel_integration_test.cpp
    tests/integration/radix_dag_gather_integration_test.cpp
    tests/integration/window_paged_spill_integration_test.cpp
    tests/integration/range_asof_join_rf_integration_test.cpp
    tests/integration/htap_isolation_integration_test.cpp
    tests/integration/htap_p99_isolation_test.cpp
    tests/integration/oltp_fast_path_integration_test.cpp
    tests/integration/memory_governance_integration_test.cpp
    tests/integration/concurrency_mdl_analyze_integration_test.cpp
    tests/integration/columnar_ddl_test.cpp
    tests/integration/columnar_replica_integration_test.cpp
    tests/integration/htap_columnar_benchmark_test.cpp
    tests/integration/sigkill_crash_recovery_test.cpp
  )
  target_link_libraries(rocksql_integration_tests PRIVATE rocksql_server GTest::gtest_main)
  target_include_directories(rocksql_integration_tests SYSTEM PRIVATE
    $<TARGET_PROPERTY:RocksDB::rocksdb,INTERFACE_INCLUDE_DIRECTORIES>
  )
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
  target_link_libraries(sqllogictest_suite PRIVATE rocksql_server GTest::gtest_main)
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

# =============================================================================
# Formal Benchmark Framework (`rocksql_benchmarks`, Excluded from CTest)
# =============================================================================
option(ROCKSQL_BUILD_BENCHMARKS "Build RockSQL benchmark executables" ON)
if(ROCKSQL_BUILD_BENCHMARKS)
  find_package(benchmark CONFIG REQUIRED)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Storage & Runtime (`RowCodec`, `KeyCodec`, `TupleDataCollection`, `SwissTable`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_storage_runtime
    benchmarks/micro/bench_storage_runtime.cpp
  )
  target_link_libraries(rocksql_bench_storage_runtime
    PRIVATE
      rocksql_storage
      rocksql_common_vector
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_storage_runtime PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Columnar & Vectorized Execution (`PaxCodec`, `PaxSegment`, `VectorExpr`)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_columnar_exec
    benchmarks/micro/bench_columnar_exec.cpp
  )
  target_link_libraries(rocksql_bench_columnar_exec
    PRIVATE
      rocksql_execution
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_columnar_exec PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Transaction, LockManager, PointExecutor & PlanCache
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_txn_engine
    benchmarks/micro/bench_txn_engine.cpp
  )
  target_link_libraries(rocksql_bench_txn_engine
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_txn_engine PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 2 Macro: Embedded SQL, OLTP, OLAP & Mixed-Workload HTAP Runner
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_macro
    benchmarks/macro/macro_harness.cpp
    benchmarks/macro/workload_oltp.cpp
    benchmarks/macro/workload_olap.cpp
    benchmarks/macro/workload_htap.cpp
    benchmarks/macro/main.cpp
  )
  target_include_directories(rocksql_bench_macro PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/macro
  )
  target_compile_definitions(rocksql_bench_macro PRIVATE
    ROCKSQL_BENCH_SQL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/macro/sql"
  )
  target_link_libraries(rocksql_bench_macro
    PRIVATE
      rocksql_server
      CLI11::CLI11
  )
  target_compile_options(rocksql_bench_macro PRIVATE -Wall -Wextra -Wpedantic)

  add_custom_target(rocksql_benchmarks DEPENDS
    rocksql-server
    rocksql_bench_storage_runtime
    rocksql_bench_columnar_exec
    rocksql_bench_txn_engine
    rocksql_bench_macro
  )
endif()
