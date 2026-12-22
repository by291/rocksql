cmake_minimum_required(VERSION 3.22)
project(rocksql VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

# Optional compile-time static analysis (`cmake -DROCKSQL_ENABLE_CLANG_TIDY=ON`).
# Off by default so regular incremental builds stay fast; use `--target tidy`
# for parallel on-demand analysis across all `src/**/*.cpp` translation units.
option(ROCKSQL_ENABLE_CLANG_TIDY "Run clang-tidy during C++ compilation" OFF)
option(ROCKSQL_CLANG_TIDY_WERROR "Treat clang-tidy warnings as errors in the tidy target" OFF)
find_program(ROCKSQL_CLANG_TIDY
  NAMES clang-tidy
  HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin
)
find_program(ROCKSQL_RUN_CLANG_TIDY
  NAMES run-clang-tidy run-clang-tidy.py
  HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin
)
if(ROCKSQL_ENABLE_CLANG_TIDY)
  if(NOT ROCKSQL_CLANG_TIDY)
    message(FATAL_ERROR "ROCKSQL_ENABLE_CLANG_TIDY=ON but clang-tidy was not found")
  endif()
  set(CMAKE_CXX_CLANG_TIDY "${ROCKSQL_CLANG_TIDY}")
endif()

find_package(RocksDB CONFIG REQUIRED)
find_package(ZLIB REQUIRED)
find_package(expat CONFIG REQUIRED)
find_package(libzip CONFIG REQUIRED)
find_package(lz4 CONFIG REQUIRED)
find_package(zstd CONFIG REQUIRED)
find_package(simdjson CONFIG REQUIRED)
find_package(xxHash CONFIG REQUIRED)
find_package(unordered_dense CONFIG REQUIRED)
find_package(re2 CONFIG REQUIRED)
find_package(geos CONFIG REQUIRED)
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
  SKIP_LINTING ON
)

# Generate Protobuf binary columnar bindings into build-tree directory so
# `protobuf::libprotobuf` and `columnar.pb.h` remain strictly `PRIVATE` to
# `rocksql_sidecars` (`pax_encoder.cpp` and `columnar_manifest.cpp`).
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
  SKIP_LINTING ON
)

# Umbrella codegen target so `tidy` works on a fresh build directory without
# compiling any C++ object files first.
add_custom_target(rocksql_protos DEPENDS
  "${CATALOG_PROTO_PB_H}"
  "${COLUMNAR_PROTO_PB_H}"
)

# =============================================================================
# Coarse 7-Library Acyclic Static Build DAG (0 SCCs)
# =============================================================================
# Fine-grained 24-module `#include` and third-party isolation boundaries are
# enforced by `scripts/check_layer_deps.py`; CMake static libraries align with
# real link, test, and third-party isolation boundaries:
#
#   rocksql_common          (src/common/{base,types,obs,vector}/ + src/text/ +
#                            src/notify/ + src/runtime/;
#                            PUBLIC: fmt, xxHash, unordered_dense;
#                            PRIVATE: spdlog, simdjson, re2, geos, lz4, zstd)
#     └── rocksql_storage   (src/storage/ + src/txn/ + src/catalog/;
#                            PRIVATE: RocksDB, protobuf, lz4, zstd)
#           ├── rocksql_sidecars  (src/sidecar/ + src/columnar/ +
#           │                      src/vector_index/ + src/text_index/ +
#           │                      src/graph_index/ + src/spatial_index/;
#           │                      PRIVATE: protobuf, lz4, zstd)
#           └── rocksql_core      (src/function/ + src/plan/)
#                 ├── rocksql_execution (src/execution/;
#                 │                      PUBLIC: rocksql_core, rocksql_sidecars)
#                 └── rocksql_frontend  (src/parser/ + src/binder/ + src/optimizer/;
#                                        PRIVATE: libpg-query)
#                       └── rocksql_server (src/ddl/ + src/server/;
#                                           PUBLIC: rocksql_frontend, rocksql_execution;
#                                           PRIVATE: CLI11, asio, libzip, expat, ZLIB)

# 1. `rocksql_common`: Shared engine foundation — zero-root `src/common/`
#    (`base/`, `types/`, `obs/`, `vector/`), standalone `src/text/` and
#    `src/notify/`, and stateful `src/runtime/` (memory, spill, scheduler,
#    pool-backed tuple store).
add_library(rocksql_common STATIC
  # common/base
  src/common/base/atomic_file.cpp
  src/common/base/text_utils.cpp
  # common/types
  src/common/types/composite_codec.cpp
  src/common/types/datetime_format.cpp
  src/common/types/geometry_codec.cpp
  src/common/types/geometry_geos.cpp
  src/common/types/geometry_ops.cpp
  src/common/types/jsonb_codec.cpp
  src/common/types/jsonb_gin.cpp
  src/common/types/jsonb_key_codec.cpp
  src/common/types/jsonb_ops.cpp
  src/common/types/jsonb_patch.cpp
  src/common/types/jsonpath_eval.cpp
  src/common/types/jsonpath_gin.cpp
  src/common/types/jsonpath_parser.cpp
  src/common/types/sql_json_convert.cpp
  src/common/types/str_tree.cpp
  src/common/types/time_bucket_math.cpp
  src/common/types/timezone.cpp
  src/common/types/type.cpp
  src/common/types/value.cpp
  src/common/types/value_compare.cpp
  src/common/types/value_composite.cpp
  src/common/types/value_datetime.cpp
  src/common/types/value_numeric_cast.cpp
  src/common/types/vector_codec.cpp
  src/common/types/vector_ops.cpp
  # common/obs
  src/common/obs/blocking_wait_scope.cpp
  src/common/obs/flight_recorder.cpp
  src/common/obs/logging.cpp
  src/common/obs/session_activity.cpp
  # common/vector
  src/common/vector/chunk_utils.cpp
  src/common/vector/data_chunk.cpp
  src/common/vector/vector.cpp
  # notify
  src/notify/notification_broker.cpp
  # text
  src/text/assets/jieba_dict_data.cpp
  src/text/jieba_tokenizer.cpp
  src/text/text_query.cpp
  src/text/text_tokenizer.cpp
  src/text/trigram_query.cpp
  # runtime
  src/runtime/cooperative_scheduler.cpp
  src/runtime/memory_pool.cpp
  src/runtime/row_layout.cpp
  src/runtime/row_layout_codec.cpp
  src/runtime/scheduler_workers.cpp
  src/runtime/sidecar_residency.cpp
  src/runtime/sidecar_sync_driver.cpp
  src/runtime/sorted_spill_file.cpp
  src/runtime/spill_engine.cpp
  src/runtime/spill_io_helpers.cpp
  src/runtime/spill_stream.cpp
  src/runtime/tuple_data_collection.cpp
  src/runtime/workload_budget.cpp
)
# Silence warnings and skip clang-tidy on the auto-generated zstd-compressed
# Jieba dictionary blob (`scripts/build_jieba_dict.py`).
set_source_files_properties(src/text/assets/jieba_dict_data.cpp PROPERTIES
  COMPILE_OPTIONS "-w"
  SKIP_LINTING ON
)
# Expose src/ publicly so all engine modules and tests include headers uniformly
# as "common/base/status.hpp", "common/obs/logging.hpp", "common/vector/vector.hpp", etc.
target_include_directories(rocksql_common
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(rocksql_common PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_common
  PUBLIC
    fmt::fmt
    xxHash::xxhash
    unordered_dense::unordered_dense
  PRIVATE
    spdlog::spdlog
    simdjson::simdjson
    re2::re2
    GEOS::geos_c
    lz4::lz4
    zstd::libzstd
)

# 2. `rocksql_storage`: RocksDB Pimpl storage, key/row codecs, MVCC/SSI
#    transactions, locks, GC, and Protobuf `cf_meta` / virtual `pg_catalog`.
add_library(rocksql_storage STATIC
  # storage
  src/storage/rocks_engine.cpp
  src/storage/rocks_engine_io.cpp
  src/storage/rocks_engine_range.cpp
  src/storage/kv_store.cpp
  src/storage/storage_access.cpp
  src/storage/storage_perf.cpp
  src/storage/key_codec.cpp
  src/storage/row_codec.cpp
  src/storage/toast_codec.cpp
  src/storage/scan_predicate.cpp
  # txn
  src/txn/change_stream.cpp
  src/txn/commit_watermark_tracker.cpp
  src/txn/lock_manager.cpp
  src/txn/ssi_manager.cpp
  src/txn/txn_write_buffer.cpp
  src/txn/txn_write_buffer_codec.cpp
  src/txn/txn.cpp
  src/txn/txn_commit_barrier.cpp
  src/txn/txn_commit_pipeline.cpp
  src/txn/txn_manager.cpp
  src/txn/txn_iterator.cpp
  src/txn/mvcc_gc.cpp
  # catalog
  "${CATALOG_PROTO_PB_CC}"
  src/catalog/catalog.cpp
  src/catalog/catalog_codec.cpp
  src/catalog/catalog_codec_matview.cpp
  src/catalog/catalog_codec_objects.cpp
  src/catalog/catalog_codec_partition.cpp
  src/catalog/catalog_codec_stats.cpp
  src/catalog/catalog_ddl_commit.cpp
  src/catalog/catalog_ddl_index_seq.cpp
  src/catalog/catalog_ddl_matview.cpp
  src/catalog/catalog_ddl_schema_view_type.cpp
  src/catalog/catalog_ddl_table.cpp
  src/catalog/catalog_snapshot.cpp
  src/catalog/catalog_store.cpp
  src/catalog/deferred_drop_queue.cpp
  src/catalog/index_am.cpp
  src/catalog/partition_directory.cpp
  src/catalog/partition_interval_math.cpp
  src/catalog/pax_segment_ledger.cpp
  src/catalog/sequence_manager.cpp
  src/catalog/stats_manager.cpp
  src/catalog/pg_catalog/registry.cpp
  src/catalog/pg_catalog/pg_live_catalog_tables.cpp
  src/catalog/pg_catalog/rocksql_telemetry_views.cpp
  src/catalog/pg_catalog/static_tables.cpp
  src/catalog/pg_catalog/empty_views.cpp
  src/catalog/pg_catalog/pg_formatters.cpp
)
target_include_directories(rocksql_storage
  SYSTEM PRIVATE "${CATALOG_PROTO_GEN_DIR}"
)
# Prebuilt vcpkg `libprotobuf.a` is built without `-fsanitize=address` (so
# `PROTOBUF_MESSAGE_GLOBALS` is OFF inside the library). Protobuf v36's
# `port_def.inc` turns `PROTOBUF_MESSAGE_GLOBALS` ON whenever
# `ABSL_HAVE_ADDRESS_SANITIZER` is active, which mismatches `libprotobuf.a`'s
# `TcParser` table layout under `-fsanitize=address`. Opt out here so
# `catalog.pb.cc` and `catalog_codec.cpp` stay ABI-compatible with vcpkg
# `libprotobuf.a` while keeping full ASan instrumentation on `rocksql_storage`.
target_compile_definitions(rocksql_storage
  PRIVATE
    PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT
)
target_compile_options(rocksql_storage PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_storage
  PUBLIC
    rocksql_common
  PRIVATE
    RocksDB::rocksdb
    protobuf::libprotobuf
    lz4::lz4
    zstd::libzstd
)

# 3. `rocksql_core`: Shared SQL runtime foundation — self-contained built-in
#    function registry/binders/kernels (`src/function/`) and binder-free
#    Physical Plan IR + EXPLAIN (`src/plan/`). Shared diamond base consumed by
#    both `rocksql_execution` and `rocksql_frontend`.
add_library(rocksql_core STATIC
  # function
  src/function/builtins/agg_collection.cpp
  src/function/builtins/agg_geometry.cpp
  src/function/builtins/agg_jsonb.cpp
  src/function/builtins/agg_numeric.cpp
  src/function/builtins/agg_ordered.cpp
  src/function/builtins/agg_sql_json.cpp
  src/function/builtins/agg_timeseries.cpp
  src/function/builtins/array_funcs.cpp
  src/function/builtins/array_ops.cpp
  src/function/builtins/bytea_uuid.cpp
  src/function/builtins/datetime.cpp
  src/function/builtins/datetime_construct.cpp
  src/function/builtins/fulltext.cpp
  src/function/builtins/geometry.cpp
  src/function/builtins/geometry_ops.cpp
  src/function/builtins/graph.cpp
  src/function/builtins/jsonb.cpp
  src/function/builtins/jsonpath.cpp
  src/function/builtins/kv.cpp
  src/function/builtins/sql_json.cpp
  src/function/builtins/math.cpp
  src/function/builtins/pg_catalog.cpp
  src/function/builtins/sequence.cpp
  src/function/builtins/string.cpp
  src/function/builtins/struct.cpp
  src/function/builtins/table.cpp
  src/function/builtins/table_jsonb.cpp
  src/function/builtins/vector.cpp
  src/function/eval_helpers.cpp
  src/function/function_bind.cpp
  src/function/function_registry.cpp
  # plan
  src/plan/const_eval.cpp
  src/plan/explain.cpp
  src/plan/physical_expr.cpp
  src/plan/physical_plan.cpp
)
target_compile_options(rocksql_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_core
  PUBLIC
    rocksql_storage
)

# 4. `rocksql_sidecars`: Shared sidecar primitives (`src/sidecar/`), native PAX
#    columnar replica engine (`src/columnar/`), and auxiliary index sidecars
#    (`src/vector_index/`, `src/text_index/`, `src/graph_index/`,
#    `src/spatial_index/`). Zero `function/`, `plan/`, `parser/`, `binder/`,
#    `optimizer/`, or `execution/` dependencies.
add_library(rocksql_sidecars STATIC
  # sidecar (shared primitives)
  src/sidecar/sidecar_binary_frame.cpp
  src/sidecar/sidecar_engine.cpp
  src/sidecar/sidecar_index_manager_base.cpp
  # columnar
  "${COLUMNAR_PROTO_PB_CC}"
  src/columnar/columnar_manager.cpp
  src/columnar/columnar_manager_cold.cpp
  src/columnar/columnar_manifest.cpp
  src/columnar/columnar_replica.cpp
  src/columnar/delta_store.cpp
  src/columnar/pax_bitpack.cpp
  src/columnar/pax_clustering_sorter.cpp
  src/columnar/pax_decoder.cpp
  src/columnar/pax_encoder.cpp
  src/columnar/pax_ts_codecs.cpp
  src/columnar/pax_pk_bloom.cpp
  src/columnar/pax_segment_reader.cpp
  src/columnar/pax_segment_writer.cpp
  src/columnar/segment_delete_map.cpp
  # vector_index
  src/vector_index/hnsw_format.cpp
  src/vector_index/hnsw_graph.cpp
  src/vector_index/vector_delta_store.cpp
  src/vector_index/vector_index.cpp
  src/vector_index/vector_index_manager.cpp
  src/vector_index/vector_quant.cpp
  # text_index
  src/text_index/bm25_cursor.cpp
  src/text_index/bm25_format.cpp
  src/text_index/bm25_segment.cpp
  src/text_index/text_delta_store.cpp
  src/text_index/text_index.cpp
  src/text_index/text_index_manager.cpp
  src/text_index/trigram_cursor.cpp
  # graph_index
  src/graph_index/graph_analytics.cpp
  src/graph_index/graph_delta_store.cpp
  src/graph_index/graph_format.cpp
  src/graph_index/graph_index.cpp
  src/graph_index/graph_index_manager.cpp
  src/graph_index/graph_node_dict.cpp
  src/graph_index/graph_read_view.cpp
  src/graph_index/graph_segment.cpp
  src/graph_index/graph_traversal.cpp
  # spatial_index
  src/spatial_index/spatial_delta_store.cpp
  src/spatial_index/spatial_index.cpp
  src/spatial_index/spatial_index_manager.cpp
  src/spatial_index/spatial_segment.cpp
)
target_include_directories(rocksql_sidecars
  SYSTEM PRIVATE "${COLUMNAR_PROTO_GEN_DIR}"
)
# Keep `columnar.pb.cc` and columnar protobuf codecs ABI-compatible with
# prebuilt vcpkg `libprotobuf.a` under `-fsanitize=address`.
target_compile_definitions(rocksql_sidecars
  PRIVATE
    PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT
)
target_compile_options(rocksql_sidecars PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_sidecars
  PUBLIC
    rocksql_storage
  PRIVATE
    protobuf::libprotobuf
    lz4::lz4
    zstd::libzstd
)

# 5. `rocksql_execution`: Vectorized physical execution engine, pipelines,
#    unified scans, FK enforcer, and stats analyzer (`src/execution/`). Zero
#    `parser/`, `binder/`, or `optimizer/` dependencies.
add_library(rocksql_execution STATIC
  # execution
  src/execution/graph_query_adapter.cpp
  src/execution/expression_executor.cpp
  src/execution/inline_index_eval.cpp
  src/execution/expr/expr_eval_json.cpp
  src/execution/expr/expr_eval_nodes.cpp
  src/execution/expr/expr_scalar_helpers.cpp
  src/execution/expr/numeric_ops.cpp
  src/execution/expr/subquery_executor.cpp
  src/execution/expr/vector_cast.cpp
  src/execution/fk_enforcer.cpp
  src/execution/fk_enforcer_cascade.cpp
  src/execution/fk_enforcer_check.cpp
  src/execution/fk_enforcer_cold.cpp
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
  src/execution/runtime_filter.cpp
  src/execution/scan/columnar_scan_session.cpp
  src/execution/scan/range_split.cpp
  src/execution/scan/row_store_scan_session.cpp
  src/execution/tuple_utils.cpp
  src/execution/operators/seq_scan.cpp
  src/execution/operators/virtual_scan.cpp
  src/execution/operators/filter.cpp
  src/execution/operators/gapfill.cpp
  src/execution/operators/projection.cpp
  src/execution/operators/values.cpp
  src/execution/operators/append_only_write_buffer.cpp
  src/execution/operators/insert.cpp
  src/execution/operators/index_scan.cpp
  src/execution/operators/index_scan_bounds.cpp
  src/execution/operators/index_scan_parallel.cpp
  src/execution/operators/multi_index_scan.cpp
  src/execution/operators/bm25_index_scan.cpp
  src/execution/operators/gin_index_scan.cpp
  src/execution/operators/json_table.cpp
  src/execution/operators/sidecar_scan_helper.cpp
  src/execution/operators/spatial_index_scan.cpp
  src/execution/operators/trigram_index_scan.cpp
  src/execution/operators/vector_index_scan.cpp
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
  src/execution/operators/ordered_agg_tracker.cpp
  src/execution/operators/hash_agg_sink.cpp
  src/execution/operators/hash_agg_combine.cpp
  src/execution/operators/hash_agg_source.cpp
  src/execution/operators/stream_agg.cpp
  src/execution/operators/hash_join_build.cpp
  src/execution/operators/hash_join_probe.cpp
  src/execution/operators/hash_join_spill.cpp
  src/execution/operators/merge_join.cpp
  src/execution/operators/range_join.cpp
  src/execution/operators/spatial_join.cpp
  src/execution/operators/asof_join.cpp
  src/execution/operators/nested_loop_join.cpp
  src/execution/operators/index_nested_loop_join.cpp
  src/execution/operators/adaptive_join.cpp
  src/execution/operators/dependent_join.cpp
  src/execution/operators/set_op.cpp
  src/execution/operators/window_frame.cpp
  src/execution/operators/window.cpp
  src/execution/operators/cte.cpp
  src/execution/operators/partition_append.cpp
  src/execution/operators/partition_dml.cpp
  src/execution/operators/partition_update.cpp
  src/execution/operators/union_table_func.cpp
  src/execution/stats/spatial_stats_collector.cpp
  src/execution/stats/partition_stats_aggregator.cpp
  src/execution/stats/stats_analyzer.cpp
)
target_compile_options(rocksql_execution PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_execution
  PUBLIC
    rocksql_core
    rocksql_sidecars
)

# 6. `rocksql_frontend`: SQL parser (`libpg-query`), binder, logical planner,
#    RBO/CBO rewrites, selectivity/cost models, and physical lowering (`src/parser/`,
#    `src/binder/`, `src/optimizer/`). Zero `execution/` dependencies.
add_library(rocksql_frontend STATIC
  # parser
  src/parser/ast_format.cpp
  src/parser/parse_ddl.cpp
  src/parser/parse_ddl_matview.cpp
  src/parser/parse_ddl_partition.cpp
  src/parser/parse_dml.cpp
  src/parser/parse_expr.cpp
  src/parser/parse_json.cpp
  src/parser/parse_stmt.cpp
  src/parser/parse_utility.cpp
  # binder
  src/binder/binder.cpp
  src/binder/bind_cte.cpp
  src/binder/bind_ddl.cpp
  src/binder/bind_ddl_matview.cpp
  src/binder/bind_ddl_partition.cpp
  src/binder/bind_ddl_alter.cpp
  src/binder/bind_ddl_index.cpp
  src/binder/bind_dml.cpp
  src/binder/bind_expr.cpp
  src/binder/bind_expr_ops.cpp
  src/binder/bind_from_join.cpp
  src/binder/bind_functions.cpp
  src/binder/bind_json.cpp
  src/binder/bind_json_table.cpp
  src/binder/bind_select.cpp
  src/binder/bound_expr_utils.cpp
  src/binder/expr_canonicalizer.cpp
  src/binder/expr_immutability.cpp
  src/binder/parsed_expr_cache.cpp
  src/binder/predicate_implication.cpp
  # optimizer
  src/optimizer/logical_planner.cpp
  src/optimizer/logical_planner_gapfill.cpp
  src/optimizer/optimizer.cpp
  src/optimizer/point_planner.cpp
  src/optimizer/psp_dispatcher.cpp
  src/optimizer/analysis/correl_analysis.cpp
  src/optimizer/analysis/equivalence_class.cpp
  src/optimizer/analysis/expr_properties.cpp
  src/optimizer/analysis/logical_properties.cpp
  src/optimizer/analysis/predicate_properties.cpp
  src/optimizer/analysis/physical_properties.cpp
  src/optimizer/analysis/value_domain.cpp
  src/optimizer/rewrites/column_pruning.cpp
  src/optimizer/rewrites/constant_folding.cpp
  src/optimizer/rewrites/constraint_rewrites.cpp
  src/optimizer/rewrites/constraint_rewrites_check.cpp
  src/optimizer/rewrites/constraint_rewrites_joins.cpp
  src/optimizer/rewrites/cte_cost_optimizer.cpp
  src/optimizer/rewrites/dependent_join_pushdown.cpp
  src/optimizer/rewrites/dependent_join_unnest.cpp
  src/optimizer/rewrites/eager_aggregation.cpp
  src/optimizer/rewrites/in_list_rewrite.cpp
  src/optimizer/rewrites/outer_join_simplify.cpp
  src/optimizer/rewrites/param_substitution.cpp
  src/optimizer/rewrites/partition_pruning.cpp
  src/optimizer/rewrites/partitioned_topn.cpp
  src/optimizer/rewrites/predicate_pushdown.cpp
  src/optimizer/rewrites/runtime_filter_pushdown.cpp
  src/optimizer/rewrites/subquery_extract.cpp
  src/optimizer/rewrites/time_bucket_pushdown.cpp
  src/optimizer/cbo/cost_model_logical.cpp
  src/optimizer/cbo/cost_model_physical.cpp
  src/optimizer/cbo/join_hypergraph.cpp
  src/optimizer/cbo/join_order_dphyp.cpp
  src/optimizer/cbo/join_order_pricing.cpp
  src/optimizer/cbo/selectivity_extended.cpp
  src/optimizer/cbo/selectivity_jsonb.cpp
  src/optimizer/cbo/selectivity_join_index.cpp
  src/optimizer/cbo/selectivity_scalar.cpp
  src/optimizer/cbo/selectivity_spatial.cpp
  src/optimizer/physical/index_selection.cpp
  src/optimizer/physical/inlj_selection.cpp
  src/optimizer/physical/physical_expr_lowering.cpp
  src/optimizer/physical/physical_join_lowering.cpp
  src/optimizer/physical/physical_dml_lowering.cpp
  src/optimizer/physical/physical_optimizer.cpp
  src/optimizer/physical/physical_scan_candidates.cpp
  src/optimizer/physical/physical_vector_candidates.cpp
  src/optimizer/physical/physical_bm25_candidates.cpp
  src/optimizer/physical/physical_gin_candidates.cpp
  src/optimizer/physical/physical_trigram_candidates.cpp
  src/optimizer/physical/physical_spatial_candidates.cpp
  src/optimizer/physical/physical_ordered_agg.cpp
  src/optimizer/physical/physical_planner.cpp
)
target_compile_options(rocksql_frontend PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_frontend
  PUBLIC
    rocksql_core
  PRIVATE
    unofficial::libpg-query::libpg-query
)

# 7. `rocksql_server`: Transactional DDL/ALTER engine (`src/ddl/`), embedded
#    `Database`/`Session`, plan cache, MDL, GUC, resource scheduling, CLI
#    config, and PostgreSQL v3 wire server (`src/server/`).
add_library(rocksql_server STATIC
  # ddl
  src/ddl/alter_table_columns.cpp
  src/ddl/alter_table_executor.cpp
  src/ddl/ddl_partition_executor.cpp
  src/ddl/alter_table_helpers.cpp
  src/ddl/alter_table_rewrite.cpp
  src/ddl/index_backfill.cpp
  src/ddl/ddl_executor.cpp
  # server
  src/server/cli_config.cpp
  src/server/database.cpp
  src/server/mdl_extractor.cpp
  src/server/online_storage_ops.cpp
  src/server/partition_lifecycle_manager.cpp
  src/server/tiered_storage_manager.cpp
  src/server/append_only_storage_manager.cpp
  src/server/continuous_agg_manager.cpp
  src/server/kv_direct_planner.cpp
  src/server/resource_scheduler.cpp
  src/server/session.cpp
  src/server/session_txn.cpp
  src/server/plan_cache_manager.cpp
  src/server/session_stream_runner.cpp
  src/server/session_utility.cpp
  src/server/metadata_lock_planner.cpp
  src/server/session_extended_state.cpp
  src/server/sidecar_coordinator.cpp
  src/server/guc_registry.cpp
  src/server/txn_statement_scope.cpp
  src/server/copy/copy_options.cpp
  src/server/copy/copy_text_csv.cpp
  src/server/copy/copy_jsonl.cpp
  src/server/copy/copy_xlsx.cpp
  src/server/copy/copy_executor.cpp
  src/server/copy/session_copy_coordinator.cpp
  src/server/wire/wire_codec.cpp
  src/server/wire/pg_wire.cpp
  src/server/wire/pg_connection.cpp
  src/server/wire/pg_connection_copy_notify.cpp
  src/server/wire/pg_server.cpp
)
target_compile_options(rocksql_server PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rocksql_server
  PUBLIC
    rocksql_frontend
    rocksql_execution
  PRIVATE
    CLI11::CLI11
    asio::asio
    libzip::zip
    expat::expat
    ZLIB::ZLIB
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
  # Tier 1b (integration): `rocksql_integration_tests` (109 test files + shared
  #                        `test_env_init.cpp`) — sandbox-safe embedded
  #                        Database/Session end-to-end tests.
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
  #            (links strictly `rocksql_storage` — zero frontend/exec/server)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_storage_txn_tests
    tests/unit/atomic_file_test.cpp
    tests/unit/common_test.cpp
    tests/unit/common_utils_test.cpp
    tests/unit/cooperative_scheduler_test.cpp
    tests/unit/sidecar_residency_test.cpp
    tests/unit/sidecar_sync_driver_test.cpp
    tests/unit/storage_codec_test.cpp
    tests/unit/index_codec_range_test.cpp
    tests/unit/change_stream_test.cpp
    tests/unit/commit_watermark_tracker_test.cpp
    tests/unit/spill_store_test.cpp
    tests/unit/spill_engine_test.cpp
    tests/unit/txn_write_buffer_test.cpp
    tests/unit/txn_iterator_seek_test.cpp
    tests/unit/txn_mvcc_test.cpp
    tests/unit/lock_manager_test.cpp
    tests/unit/ssi_manager_test.cpp
    tests/unit/catalog_index_test.cpp
    tests/unit/index_am_test.cpp
    tests/unit/catalog_sequence_test.cpp
    tests/unit/catalog_fk_overlay_test.cpp
    tests/unit/schema_view_overlay_test.cpp
    tests/unit/jsonb_patch_test.cpp
    tests/unit/jsonb_gin_test.cpp
    tests/unit/jsonpath_test.cpp
    tests/unit/sql_json_test.cpp
    tests/unit/index_metadata_codec_test.cpp
    tests/unit/geometry_codec_test.cpp
    tests/unit/geometry_ops_test.cpp
    tests/unit/str_tree_test.cpp
    tests/unit/toast_storage_test.cpp
    tests/unit/kv_store_test.cpp
    tests/unit/partition_directory_test.cpp
    tests/unit/partition_interval_math_test.cpp
    tests/unit/catalog_partition_epoch_test.cpp
    tests/unit/txn_pax_write_buffer_test.cpp
    tests/unit/pax_segment_ledger_test.cpp
  )
  target_link_libraries(rocksql_storage_txn_tests
    PRIVATE
      rocksql_storage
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
    tests/unit/test_env_init.cpp
    tests/unit/compact_agg_join_test.cpp
    tests/unit/composite_type_codec_test.cpp
    tests/unit/geometry_type_test.cpp
    tests/unit/vector_type_test.cpp
    tests/unit/vector_quant_test.cpp
    tests/unit/text_tokenizer_query_test.cpp
    tests/unit/bm25_segment_test.cpp
    tests/unit/hnsw_graph_test.cpp
    tests/unit/extended_types_functions_test.cpp
    tests/unit/memory_sort_distinct_test.cpp
    tests/unit/notification_broker_test.cpp
    tests/unit/session_activity_test.cpp
    tests/unit/vector_exec_test.cpp
    tests/unit/storage_exec_bka_test.cpp
    tests/unit/expr_state_engine_test.cpp
    tests/unit/vector_kernels_test.cpp
    tests/unit/hash_join_swisstable_test.cpp
    tests/unit/agg_radix_sort_test.cpp
    tests/unit/table_func_ext_test.cpp
    tests/unit/native_parallel_exec_test.cpp
    tests/unit/sidecar_primitives_test.cpp
    tests/unit/sidecar_scan_helper_test.cpp
    tests/unit/graph_csr_test.cpp
    tests/unit/graph_algorithms_test.cpp
    tests/unit/spatial_index_test.cpp
    tests/unit/spatial_index_scan_test.cpp
    tests/unit/spatial_join_operator_test.cpp
    tests/unit/pax_clustering_sorter_test.cpp
    tests/unit/pax_pk_bloom_test.cpp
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
  #            (links `rocksql_frontend` + `rocksql_execution` — zero ddl/server)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_frontend_opt_tests
    tests/unit/test_env_init.cpp
    tests/unit/parser_test.cpp
    tests/unit/analytics_parser_binder_test.cpp
    tests/unit/binder_planner_test.cpp
    tests/unit/catalog_test.cpp
    tests/unit/ec_outerjoin_test.cpp
    tests/unit/function_registry_test.cpp
    tests/unit/geometry_functions_test.cpp
    tests/unit/geometry_ops_functions_test.cpp
    tests/unit/params_binding_test.cpp
    tests/unit/physical_props_test.cpp
    tests/unit/planner_explain_test.cpp
    tests/unit/spatial_plan_explain_test.cpp
    tests/unit/spatial_optimizer_test.cpp
    tests/unit/bm25_optimizer_test.cpp
    tests/unit/vector_optimizer_test.cpp
    tests/unit/stats_cost_test.cpp
    tests/unit/streaming_pipeline_test.cpp
    tests/unit/window_parser_props_test.cpp
    tests/unit/expr_immutability_and_implication_test.cpp
    tests/unit/sql_json_parser_test.cpp
    tests/unit/json_table_plan_test.cpp
    tests/unit/partition_parser_test.cpp
    tests/unit/partition_binder_test.cpp
    tests/unit/partition_pruning_test.cpp
    tests/unit/time_bucket_math_test.cpp
  )
  target_link_libraries(rocksql_frontend_opt_tests
    PRIVATE
      rocksql_frontend
      rocksql_execution
      GTest::gtest_main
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
    tests/unit/global_runtime_config_test.cpp
    tests/unit/mdl_extractor_test.cpp
    tests/unit/pg_wire_test.cpp
    tests/unit/extended_wire_test.cpp
    tests/unit/kv_wire_test.cpp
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
    tests/unit/mdl_partition_test.cpp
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
    tests/unit/pax_ts_codecs_test.cpp
    tests/unit/columnar_manager_test.cpp
    tests/unit/copy_codecs_test.cpp
    tests/unit/jieba_tokenizer_test.cpp
    tests/unit/trigram_query_test.cpp
    tests/unit/timeseries_functions_test.cpp
    tests/unit/cagg_unit_test.cpp
    tests/unit/kv_sql_unit_test.cpp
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
    tests/integration/partition_ddl_test.cpp
    tests/integration/partition_execution_dml_test.cpp
    tests/integration/partition_lifecycle_test.cpp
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
    tests/integration/jsonb_language_test.cpp
    tests/integration/generated_columns_test.cpp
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
    tests/integration/columnar_stage2a_test.cpp
    tests/integration/columnar_stage2b_test.cpp
    tests/integration/columnar_stage2c_test.cpp
    tests/integration/timeseries_stage3a_test.cpp
    tests/integration/timeseries_stage3b_test.cpp
    tests/integration/timeseries_stage3c_test.cpp
    tests/integration/kv_engine_integration_test.cpp
    tests/integration/graph_index_lifecycle_integration_test.cpp
    tests/integration/graph_sql_query_integration_test.cpp
    tests/integration/htap_columnar_benchmark_test.cpp
    tests/integration/sigkill_crash_recovery_test.cpp
    tests/integration/vector_sql_test.cpp
    tests/integration/geometry_sql_test.cpp
    tests/integration/geometry_ops_sql_test.cpp
    tests/integration/spatial_index_lifecycle_test.cpp
    tests/integration/spatial_index_scan_integration_test.cpp
    tests/integration/spatial_pax_cbo_integration_test.cpp
    tests/integration/spatial_join_integration_test.cpp
    tests/integration/vector_search_integration_test.cpp
    tests/integration/bm25_hybrid_search_integration_test.cpp
    tests/integration/trigram_index_integration_test.cpp
    tests/integration/listen_notify_integration_test.cpp
    tests/integration/copy_integration_test.cpp
    tests/integration/expr_partial_index_dml_test.cpp
    tests/integration/jsonb_gin_dml_ddl_test.cpp
    tests/integration/jsonb_gin_index_test.cpp
    tests/integration/jsonpath_sql_test.cpp
    tests/integration/jsonpath_gin_cbo_test.cpp
    tests/integration/sql_json_test.cpp
    tests/integration/json_table_test.cpp
    tests/integration/jsonb_gin_cbo_test.cpp
    tests/integration/expr_partial_index_opt_test.cpp
    tests/integration/expr_partial_index_cbo_test.cpp
    tests/integration/toast_storage_test.cpp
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
  # Layer 1 Micro: Native Vector Search (SIMD, HNSW, 3-Way Hybrid SQL)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_vector_hnsw
    benchmarks/micro/bench_vector_hnsw.cpp
  )
  target_link_libraries(rocksql_bench_vector_hnsw
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_vector_hnsw PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Native BM25 Full-Text & Hybrid RRF Search
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_bm25_search
    benchmarks/micro/bench_bm25_search.cpp
  )
  target_link_libraries(rocksql_bench_bm25_search
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_bm25_search PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Native CSR/CSC Graph Index & ACID GraphRAG
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_graph_csr
    benchmarks/micro/bench_graph_csr.cpp
  )
  target_link_libraries(rocksql_bench_graph_csr
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_graph_csr PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Full-Stack Document Database (JSONB/GIN/JSONPath/SQL-JSON/TOAST)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_document_db
    benchmarks/micro/bench_document_db.cpp
  )
  target_link_libraries(rocksql_bench_document_db
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_document_db PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Full-Stack Spatial HTAP (RSG1/STR-Tree/PAX ZoneMaps/SPATIAL_JOIN)
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_spatial_htap
    benchmarks/micro/bench_spatial_htap.cpp
  )
  target_link_libraries(rocksql_bench_spatial_htap
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_spatial_htap PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Declarative Partitioning & Three-Mode Columnar Storage
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_partition_columnar
    benchmarks/micro/bench_partition_columnar_modes.cpp
  )
  target_link_libraries(rocksql_bench_partition_columnar
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_partition_columnar PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Stage 3B PAX Time-Series Lossless Codecs
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_pax_ts_codecs
    benchmarks/micro/bench_pax_ts_codecs.cpp
  )
  target_link_libraries(rocksql_bench_pax_ts_codecs
    PRIVATE
      rocksql_sidecars
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_pax_ts_codecs PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Stage 3A/3B/3C End-to-End Time-Series & CAGG Benchmark
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_timeseries
    benchmarks/micro/bench_timeseries.cpp
  )
  target_link_libraries(rocksql_bench_timeseries
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_timeseries PRIVATE -Wall -Wextra -Wpedantic)

  # ---------------------------------------------------------------------------
  # Layer 1 Micro: Low-Latency Non-MVCC KV Engine Benchmark
  # ---------------------------------------------------------------------------
  add_executable(rocksql_bench_kv
    benchmarks/micro/bench_kv.cpp
  )
  target_link_libraries(rocksql_bench_kv
    PRIVATE
      rocksql_server
      benchmark::benchmark_main
  )
  target_compile_options(rocksql_bench_kv PRIVATE -Wall -Wextra -Wpedantic)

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
    rocksql_bench_vector_hnsw
    rocksql_bench_bm25_search
    rocksql_bench_graph_csr
    rocksql_bench_document_db
    rocksql_bench_spatial_htap
    rocksql_bench_partition_columnar
    rocksql_bench_pax_ts_codecs
    rocksql_bench_timeseries
    rocksql_bench_kv
    rocksql_bench_macro
  )
endif()

# =============================================================================
# Developer Tooling Targets (`format`, `format-check`, `tidy`)
# =============================================================================
find_program(ROCKSQL_CLANG_FORMAT
  NAMES clang-format
  HINTS /opt/homebrew/bin /opt/homebrew/opt/llvm/bin /usr/local/bin
)
if(ROCKSQL_CLANG_FORMAT)
  file(GLOB_RECURSE ROCKSQL_FORMAT_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.cpp"
  )
  list(FILTER ROCKSQL_FORMAT_SOURCES EXCLUDE REGEX ".*/jieba_dict_data\\.cpp$")
  add_custom_target(format
    COMMAND "${ROCKSQL_CLANG_FORMAT}" -i ${ROCKSQL_FORMAT_SOURCES}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Formatting all C++20 sources and headers with clang-format"
    VERBATIM
  )
  add_custom_target(format-check
    COMMAND "${ROCKSQL_CLANG_FORMAT}" --dry-run --Werror ${ROCKSQL_FORMAT_SOURCES}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Checking C++20 formatting with clang-format"
    VERBATIM
  )
endif()

if(ROCKSQL_RUN_CLANG_TIDY AND ROCKSQL_CLANG_TIDY)
  set(ROCKSQL_TIDY_EXTRA_ARGS "")
  if(ROCKSQL_CLANG_TIDY_WERROR)
    list(APPEND ROCKSQL_TIDY_EXTRA_ARGS "-warnings-as-errors=*")
  endif()
  add_custom_target(tidy
    COMMAND "${ROCKSQL_RUN_CLANG_TIDY}"
            -clang-tidy-binary "${ROCKSQL_CLANG_TIDY}"
            -p "${CMAKE_BINARY_DIR}"
            ${ROCKSQL_TIDY_EXTRA_ARGS}
            "^${CMAKE_CURRENT_SOURCE_DIR}/src/(?!text/assets/jieba_dict_data\\.cpp$).*\\.cpp$"
    DEPENDS rocksql_protos
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Running parallel clang-tidy across all src/**/*.cpp translation units"
    USES_TERMINAL
    VERBATIM
  )
endif()
