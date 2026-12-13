# RockSQL Full-Repository Modularization & De-Rotting Design

**Date:** 2026-12-13
**Status:** Approved
**Scope:** Full-repository architectural cleanup across `src/`, `CMakeLists.txt`, `scripts/check_layer_deps.py`, `tests/`, and `docs/` (~293k LOC, 406 source files)

---

## 1. Intent & Why

Over multiple rapid feature and performance iterations (MVCC/SSI, PAX columnar HTAP, vectorized DAG execution, DPhyp CBO, AQE/PSP, memory/scheduler governance, structured logging v2 & Flight Recorder), RockSQL preserved an acyclic 15-library CMake DAG (`0 SCCs`), but its **conceptual clarity and source-level modularity decayed**:

1. **Misplaced Core Abstractions (`TableScanSession` / `RowStoreScanSession`)**: The format-agnostic `TableScanSession` contract was placed in `src/columnar/table_scan_session.{hpp,cpp}` because it depended on `catalog_types` and `runtime/DataChunk`. Meanwhile, `RowStoreScanSession` coupled RocksDB scanning with execution-layer `PhysicalExpr` residual filtering and `ExecContext`, forcing it into `src/execution/`. As a result, the authoritative row-store scan path includes headers from `columnar/`, and the two implementations of the same contract live in different layers.
2. **Fragmented Built-In Functions**: To keep `binder` and `execution` decoupled at compile time, built-in SQL functions were scattered across three distant top-level directories (`src/function/` for metadata, `src/binder/functions/` for binding, and `src/execution/functions/` for execution kernels). Reading or adding a single function requires jumping across three top-level trees.
3. **God Files (Bloat & Mixed Responsibilities)**: 18 source files exceed 2,500 lines (35 exceed 2,000 lines; 61 exceed 1,500 lines), led by `src/catalog/catalog_store.cpp` (5,645 lines), `src/ddl/alter_table_executor.cpp` (4,101 lines), `src/execution/expression_executor.cpp` (3,592 lines), `src/binder/bind_select.cpp` (3,493 lines), and `src/txn/txn_manager.cpp` (3,353 lines). Multiple unrelated subsystems are packed into single translation units, increasing cognitive load and compile times.
4. **Dumping Grounds & Blurred Top-Level Boundaries**:
   - `src/common/` (46 files, 26.9k LOC) mixes stateless primitives (`status`, `type`, `value`, `codec`) with heavy stateful runtime subsystems (memory pool, cooperative scheduler, disk spill engine, structured logging, Flight Recorder, session activity).
   - `src/planner/` and `src/optimizer/` are tangled: `src/planner/` is split across two CMake targets (`rocksql_physical_plan` and single-file `rocksql_planner`), while `planner.hpp`, `physical_planner.cpp`, and `point_planner.cpp` live inside `src/optimizer/`.
   - `src/optimizer/` (62 files, 51.2k LOC) and `src/execution/` (110 files, 83.9k LOC) are largely flat internally.
   - `src/server/` mixes the embedded database/session engine facade (`Database`, `Session`, MDL, plan cache, GUC, resource scheduler) with the PostgreSQL wire protocol (`wire/`) and CLI entry config.
   - `src/parser/ast.hpp` still reaches upward into `catalog/ddl_types.hpp`, `txn/lock_mode.hpp`, and `txn/txn_types.hpp` for shared enum definitions.

The goal of this project is to restore an **immediately intuitive module map and clean single-responsibility source files** across the entire repository, **without compromising** RockSQL's compile-time architectural firewalls or runtime performance.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Intuitive 1-to-1 conceptual-to-directory mapping**: Every top-level directory under `src/` has one unambiguous purpose; opening a directory immediately shows its cohesive sub-layers.
- **Strictly preserved & strengthened compile-time firewalls**: Maintain `0 SCCs` across the CMake static library DAG, preserve `execution` isolation from `binder`/`parser`/`optimizer`/`logical_plan`, preserve strict Pimpl/PRIVATE isolation of third-party dependencies (`RocksDB`, `Protobuf`, `libpg-query`, `asio`, `CLI11`, `simdjson`, `re2`), and eliminate `parser -> catalog/txn` upward header includes.
- **Unified, symmetric table scan layer (`src/execution/scan/`) + pure `storage/scan_predicate`**: Extract format-agnostic `PushedColumnPredicate` and `PushedRuntimeFilter` into `src/storage/scan_predicate.{hpp,cpp}` (keeping `src/columnar/` 100% pure PAX storage + replication + compaction), and place `TableScanSession`, `RowStoreScanSession` (zero `columnar/` includes), `ColumnarScanSession`, and `range_split` symmetrically side-by-side under `src/execution/scan/` with zero extra micro-libraries.
- **Self-contained built-in functions (`src/function/`)**: Unify metadata, AST-free signature resolution (`FunctionBindInput`/`FunctionBindResult` + `FuncArgHintFn`), and `FunctionContext`-decoupled vectorized evaluation directly inside `rocksql_function` (`src/function/builtins/*.cpp`), eliminating three-way split registration (`src/binder/functions/`, `src/execution/functions/`, `builtin_function_metadata.cpp`) and keeping `FunctionRegistry::Instance()` 100% immutable after single-shot initialization.
- **Clean layered `common/` foundation**: Unify stateless primitives and shared runtime foundations under one top-level `src/common/` with three cohesive subdirectories (`base/`, `types/`, `vector/`) plus flat engine runtime services (`logging`, `flight_recorder`, `engine_telemetry`, `session_activity`, `blocking_wait_scope`, `memory_pool`, `workload_budget`, `cooperative_scheduler`, `spill_engine`, `sorted_spill_file`), compiled as one cohesive `rocksql_common` static library while `scripts/check_layer_deps.py` enforces 5-tier internal acyclicity and strict third-party header confinement.
- **Clear `plan/` IR vs structured `optimizer/`, `execution/`, and `server/`**: Separate pure Plan IR (`src/plan/`) from planning/optimization passes (`src/optimizer/`), and add clean internal sub-layers to `optimizer/`, `execution/`, and `server/`.
- **God-file decomposition + permanent anti-rot guardrails**: Split all 18 files ≥ 2,500 lines into cohesive translation units (target ≤ 1,200 lines, hard ceiling ≤ 1,500 lines), and add an automated per-file line-count ratchet in `scripts/check_layer_deps.py` covering the entire repository so code rot cannot creep back.

### Non-Goals
- **No behavioral, SQL, wire-protocol, or on-disk format changes**: RocksDB CF layouts, Protobuf schemas (`catalog.proto`, `columnar.proto`), PAX file formats, SQL semantics, and GUC names remain byte-for-byte compatible.
- **Strict `binder` ↔ `execution` compile isolation**: Built-in functions live in `rocksql_function` directly above `rocksql_catalog` with zero `parser/`, `binder/`, `planner/`, `optimizer/`, or `execution/` dependencies, preserving fast incremental builds and isolated execution unit tests without needing three-way split registration.
- **No big-bang split of all 61 files ≥ 1,500 lines in Batch 1**: Batch 1 splits all 18 files ≥ 2,500 lines. The remaining 43 files between 1,500 and 2,499 lines are locked under a strict non-growth ratchet table in `check_layer_deps.py` for Batch 2 follow-ups.
- **No rewrite of `benchmarks/` harness logic** beyond updating `#include` paths and CMake link targets where needed.

### Anti-Goals
- **No OLTP/OLAP hot-path regression**: Decoupling `RowStoreScanSession` from `PhysicalExpr`/`ExpressionExecutor` must NOT introduce per-row virtual calls or extra copies; residual filtering remains chunk-batched (per-`DataChunk` / per-batch callback, matching existing Stage-1 → Stage-2 late materialization).
- **No lingering compatibility shim headers**: Every phase rewrites includes directly across `src/`, `tests/`, and `benchmarks/` and removes old header paths cleanly — no duplicate or forwarding headers left behind.
- **No weakened firewall checks**: `scripts/check_layer_deps.py` must be updated atomically in each phase and pass continuously; checks are never commented out or bypassed.

---

## 3. Hard Constraints

1. **Language & Build Flags**: C++20, `-Wall -Wextra -Wpedantic`, zero RTTI `dynamic_cast`, zero query/session `thread_local`.
2. **Third-Party Dependency Confinement**:
   - `RocksDB` private to `rocksql_storage` (`rocks_engine.cpp`, `storage_perf.cpp`, and `rocks_engine_test_access.hpp`).
   - `Protobuf` private to `rocksql_catalog` (`catalog_codec.cpp`) and `rocksql_columnar` (`pax_codec.cpp`, `columnar_manifest.cpp`), keeping `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` for ASan ABI compatibility.
   - `libpg-query` private to `rocksql_parser`.
   - `asio` and `CLI11` private to `rocksql_server_wire` / `rocksql_server`.
   - `simdjson`, `re2` private to `rocksql_common`; `lz4`, `zstd` private to `rocksql_runtime_resource` and `rocksql_columnar`.
3. **Compile-Time DAG**: Strictly acyclic (`0 SCCs` across all CMake libraries and `check_layer_deps.py` logical modules). Existing header fan-in ceilings (`txn/txn.hpp`, `txn/lock_manager.hpp`, `txn/ssi_manager.hpp` ≤ 20%; `<rocksdb/...>` ≤ 2.5%) remain enforced.
4. **Phased Green Gate**: Every phase lands as a self-contained, reviewable milestone where:
   - `python3 scripts/check_layer_deps.py` passes,
   - Full CMake build succeeds cleanly with zero warnings,
   - `ctest --output-on-failure -LE e2e` (all unit binaries, integration suite, and SQL logic tests) passes 100%,
   - At final completion (and after major decoupling phases like `scan/` and `runtime/`): ASan + TSan builds pass and `e2e_pytest` + smoke benchmarks confirm zero correctness or performance regressions.

---

## 4. Approaches Considered

### Approach A: Targeted Top-Level Boundary Realignment + Internal Sub-Layering + Phased God-File Decomposition *(Selected)*
Keep RockSQL's readable flat top-level `#include "<module>/..."` ergonomics while fixing every misaligned top-level boundary (`common` vs `runtime`, `scan`, `function`, `plan` vs `optimizer`, `server/{engine,wire}`), structuring large modules (`optimizer/`, `execution/`) into clear subdirectories, and decomposing the 18 largest god files (≥ 2,500 lines) with an automated anti-rot ratchet.
- **Pros**: Directly resolves every conceptual mismatch and god file; preserves short `#include` paths; executes safely in independent, verifiable phases; keeps all compile-time firewalls intact.
- **Cons**: Keeps 15 top-level directories under `src/` rather than collapsing everything into 4–5 deeply nested meta-directories.

### Approach B: Four-Domain Deep Hierarchy (`base/`, `storage/`, `sql/`, `exec/`, `server/`) + All 61 Large Files Split at Once
Collapse all top-level directories under 5 super-domains (`src/sql/optimizer/cbo/...`, `src/storage/columnar/...`, etc.) and split all 61 files ≥ 1,500 lines in one sweep.
- **Pros**: Textbook top-level tree with only 5 root directories.
- **Cons**: Touches ~100% of includes, tests, and docs simultaneously; verbose 3–4 level include paths; much higher merge/regression risk and turnaround time.

### Approach C: Keep Existing Top-Level Layout, Fix Only Local Mismatches + Split God Files
Leave `src/common/`, `src/planner/`, and `src/server/` top-level boundaries untouched; only relocate `TableScanSession`, consolidate `function`, add subdirs inside `optimizer/`/`execution/`, and split Top 15 god files.
- **Pros**: Smallest path churn.
- **Cons**: Leaves `src/common/` as a bloated dumping ground and `src/server/` mixing embedded engine and wire protocol, failing the "full-repo intuitive module boundaries" goal.

### Naming & Library Granularity Principle: Coarse 1-to-1 CMake Libraries, Intuitive Directories
Instead of introducing vague catch-all top-level names (`infra/`, `system/`), clunky subdirectory names (`observability/`), or micro static libraries (`rocksql_common_{obs,res,vector}`, `rocksql_scan_api`, `rocksql_scan`) that fragment the directory tree:
1. Top-level directories map cleanly to coarse CMake static libraries (14 libraries total, `0 SCCs`), preserving all high-value compile-time firewalls: third-party Pimpl/PRIVATE confinement (`RocksDB`, `Protobuf`, `libpg-query`, `Asio`, `CLI11`, `spdlog`, `lz4`, `zstd`, `simdjson`, `re2`) and strict coarse-layer acyclicity (`common` → `storage`/`txn`/`catalog`/`columnar` → `parser`/`binder`/`plan`/`optimizer` & `execution` → `ddl` → `server`).
2. `src/common/` groups `base/`, `types/`, and `vector/` subdirectories alongside flat root runtime services (`logging`, `memory_pool`, `cooperative_scheduler`, `spill_engine`, etc.) under a single `rocksql_common` target, with internal 5-tier acyclicity enforced by `scripts/check_layer_deps.py`.
3. `PushedColumnPredicate` and `PushedRuntimeFilter` live in `src/storage/scan_predicate.{hpp,cpp}` (shared with `columnar/` ZoneMaps), while `TableScanSession`, `RowStoreScanSession`, `ColumnarScanSession`, and `range_split` live symmetrically under `src/execution/scan/` (zero extra top-level dir, zero extra micro-libraries, and zero `columnar/` includes in `row_store_scan_session`).

---

## 5. Target Architecture & Module Blueprint

### 5.1 Target `src/` Directory Tree (13 Top-Level Modules)

```text
src/
├── main.cpp
├── common/                        # Shared engine foundation (single `rocksql_common` lib; 5-tier firewall in script)
│   ├── base/                      #   status, config, scope_exit, hash_utils, text_utils, sql_ident,
│   │                              #   binary_codec, expr_enums, scan_direction, sql_enums, table_stats_delta
│   ├── types/                     #   type, value*, timezone, composite_codec, jsonb_utils*
│   ├── vector/                    #   vector, data_chunk, chunk_utils, validity_mask, type_traits,
│   │                              #   hash_table, tuple_data_collection*
│   └── *.{hpp,cpp}                #   logging, flight_recorder, engine_telemetry, session_activity,
│                                  #   blocking_wait_scope, memory_pool, workload_budget,
│                                  #   cooperative_scheduler*, spill_engine*, sorted_spill_file
│
├── storage/                       # RocksDB KV engine (Pimpl) + key/row codecs + scan_options/scan_predicate + storage_perf
├── txn/                           # MVCC transactions, write buffer, locks, SSI, ChangeStream, watermark, GC
├── catalog/                       # MVCC UDT cf_meta catalog, pg_catalog virtual tables, sequences, stats
│   ├── proto/                     #   catalog.proto
│   └── pg_catalog/                #   registry, live_tables, static_tables, empty_views, pg_formatters
│
├── columnar/                      # Pure PAX columnar storage: pax_format/codec/reader/writer, delete_map,
│                                  #   delta_store, manifest, replica, manager (NO scan session, NO execution)
│   └── proto/                     #   columnar.proto
│
├── function/                      # Self-contained built-in SQL functions (100% immutable FunctionRegistry)
│   ├── function_context.hpp       #   Execution-free runtime context (Catalog, Txn, TimeZone, SequenceState, hooks)
│   ├── function_bind.{hpp,cpp}    #   AST-free bind contract (FunctionBindInput/Result, FuncArgHintFn, helpers)
│   ├── eval_helpers.{hpp,cpp}     #   Reusable vectorized scalar row loops & constant-row evaluators
│   ├── {scalar,aggregate,table}_function.hpp & function_registry.{hpp,cpp}
│   └── builtins/                  #   Cohesive per-domain self-contained modules (metadata + resolve + eval, <= 1,500 LOC)
│       ├── math.cpp, string.cpp, bytea_uuid.cpp, datetime.cpp, datetime_construct.cpp
│       ├── jsonb.cpp, sequence.cpp, pg_catalog.cpp, struct.cpp, array_ops.cpp, array_funcs.cpp, table.cpp
│       └── agg_numeric.cpp, agg_ordered.cpp, agg_collection.cpp (private *_internal.hpp + builtin_registration.hpp)
│
├── parser/                        # Pure PostgreSQL SQL syntax parser (libpg-query Pimpl) + AST (0 catalog/txn deps)
├── binder/                        # Name/type resolution, BoundStmt/BoundExpr IR, parsed_expr_cache
│
├── plan/                          # Pure Plan IR (strictly separated into physical vs logical libraries)
│   ├── physical/                  #   plan_types, physical_expr*, physical_plan, point_plan, const_eval, explain
│   └── logical/                   #   logical_plan, logical_plan_visitor, logical_planner, planner_internal
│
├── optimizer/                     # Query planning & optimization facade + structured sub-layers
│   ├── planner.hpp                #   Top-level Planner facade & OptimizerContext
│   ├── optimizer.{hpp,cpp}        #   RBO/CBO orchestrator & PSP dispatcher
│   ├── analysis/                  #   expr_properties, logical_properties*, physical_properties, value_domain,
│   │                              #   equivalence_class, correl_analysis
│   ├── rewrites/                  #   constant_folding, outer_join_simplify, predicate_pushdown,
│   │                              #   in_list_rewrite, constraint_rewrites, eager_aggregation,
│   │                              #   partitioned_topn, column_pruning, param_substitution,
│   │                              #   subquery_decorrelate*, runtime_filter_pushdown
│   ├── cbo/                       #   selectivity_*, cost_model_*, join_hypergraph, join_order*,
│   │                              #   index_selection, inlj_selection, cte_cost_optimizer
│   └── physical/                  #   physical_planner, physical_optimizer*, physical_expr_lowering,
│                                  #   physical_join_lowering, physical_ordered_agg, point_planner
│
├── execution/                     # Vectorized execution engine (0 binder/parser/optimizer/logical_plan deps)
│   ├── scan/                      #   table_scan_session, row_store_scan_session, columnar_scan_session, range_split
│   ├── pipeline/                  #   exec_context, operator_base, pipeline*, dag_scheduler, parallel_gather,
│   │                              #   aqe_safety_gates, runtime_filter, spill_*, perf_profiler, telemetry,
│   │                              #   point_executor, tuple_utils
│   ├── expr/                      #   expression_executor*, numeric_ops, vector_cast, vector_kernels,
│   │                              #   subquery_executor
│   ├── operators/
│   │   ├── scan/                  #   seq_scan, index_scan*, multi_index_scan, virtual_scan, values
│   │   ├── basic/                 #   filter, projection, limit, distinct, set_op, cte, union_table_func
│   │   ├── join/                  #   hash_join_*, merge_join, range_join, asof_join, nested_loop_join,
│   │   │                          #   index_nested_loop_join, adaptive_join, dependent_join
│   │   ├── agg/                   #   hash_agg_*, stream_agg, sort, topn, partitioned_topn
│   │   ├── window/                #   window, window_frame
│   │   └── dml/                   #   insert, update, update_plan_buffer, dml_target_pk_set, delete,
│   │                              #   lock_rows, epq_helpers
│   ├── fk/                        #   fk_enforcer
│   └── stats/                     #   stats_analyzer
│
├── ddl/                           # Transactional DDL & ALTER TABLE engine (decomposed into cohesive files)
└── server/                        # Embedded DB engine vs PostgreSQL Wire protocol cleanly separated
    ├── engine/                    #   database, session*, session_config, plan_cache_manager,
    │                              #   mdl_extractor, metadata_lock_planner, concurrency_policy,
    │                              #   resource_scheduler, guc_registry, txn_statement_scope
    └── wire/                      #   cli_config, wire_codec, pg_wire*, pg_connection, pg_server
```

---

### 5.2 Target Acyclic CMake Static Library DAG (`0 SCCs`)

```text
rocksql_common  (common/*; PUBLIC: fmt, spdlog, xxHash, unordered_dense; PRIVATE: simdjson, re2, lz4, zstd)
  ├── rocksql_parser          (PRIVATE: libpg-query)
  └── rocksql_storage         (PRIVATE: RocksDB; includes storage/scan_predicate.cpp)
        └── rocksql_txn
              └── rocksql_catalog (PRIVATE: protobuf)
                    ├── rocksql_columnar      (PRIVATE: protobuf, lz4, zstd)
                    └── rocksql_function      (src/function/* + src/function/builtins/*; 0 parser/binder/execution deps)
                          ├── rocksql_physical_plan (src/plan/physical/)
                          │     └── rocksql_execution (+ rocksql_columnar; includes execution/scan/*)
                          └── rocksql_binder        (+ rocksql_parser)
                                └── rocksql_logical_plan (+ rocksql_physical_plan; src/plan/logical/)
                                      └── rocksql_optimizer (src/optimizer/*)
                                            └── rocksql_ddl (+ rocksql_execution)
                                                  └── rocksql_engine (src/server/engine/*)
                                                        └── rocksql_server (src/server/wire/*; PRIVATE: CLI11, asio)
```

**Key DAG Invariants Verified Against Current Codebase:**
1. **`blocking_wait_scope` placement**: `session_activity.cpp` includes `blocking_wait_scope.hpp`, and `blocking_wait_scope` has zero internal dependencies. Placing `blocking_wait_scope` in `rocksql_runtime_obs` (or `rocksql_common/base`) keeps `observability -> resource -> vector` 100% acyclic. **Builder call**: keep `blocking_wait_scope.{hpp,cpp}` in `runtime/observability/` (or `common/base/`), whichever reads cleanest, with zero upward includes.
2. **`scan_api` → `columnar` → `scan` symmetry**: Nothing inside `src/columnar/` includes `columnar_scan_session.hpp`; only `pax_codec.hpp` and `pax_segment_reader.hpp` include `table_scan_session.hpp` (for `PushedColumnPredicate`). Splitting `rocksql_scan_api` (contract) below `rocksql_columnar` and `rocksql_scan` (both `RowStoreScanSession` and `ColumnarScanSession`) above `rocksql_columnar` gives 100% physical symmetry inside `src/scan/` with `0 SCCs`.
3. **Self-contained `src/function/` (`rocksql_function`, completed)**: Every built-in SQL scalar (121), aggregate (10), and table-valued (2) function defines its metadata, optional pre-bind `arg_hint`, AST-free `resolve`, and `FunctionContext`-decoupled vectorized `eval`/lifecycle directly inside `src/function/builtins/*.cpp`, linked strictly above `rocksql_catalog` with zero `parser/`, `binder/`, `planner/`, `optimizer/`, `execution/`, `<rocksdb/...>`, or `<asio/...>` includes. `FunctionRegistry::Instance()` initializes and validates every built-in once and is 100% immutable thereafter; `src/binder/functions/`, `src/execution/functions/`, and `builtin_function_metadata.cpp` are permanently retired and enforced absent by `scripts/check_layer_deps.py` Rule 2u.
4. **`rocksql_engine` vs `rocksql_server`**: Splitting `src/server/engine/` (`rocksql_engine`, zero `asio`/`CLI11`) from `src/server/wire/` (`rocksql_server`, private `asio`/`CLI11`) means embedded-DB tests and `rocksql_engine_unit_tests` never link `asio` or wire code.

---

### 5.3 Detailed Key Decouplings

#### A. Decoupling `RowStoreScanSession` into `src/scan/`
Currently `src/execution/row_store_scan_session.{hpp,cpp}` depends on `execution/` and `planner/` in only 4 narrow places:
1. **`residual_filter` (`PhysicalExpr` + `ExpressionExecutor`)**: Replace `const PhysicalExpr* residual_filter` in `RowStoreScanOptions` with a lightweight, chunk-batched callback interface:
   ```cpp
   // In scan/table_scan_session.hpp or scan/row_store_scan_session.hpp
   class ScanResidualFilter {
    public:
     virtual ~ScanResidualFilter() = default;
     // Clone per worker thread (lock-free parallel Mode A/B evaluation).
     virtual std::unique_ptr<ScanResidualFilter> CloneForWorker() const = 0;
     // Evaluates residual predicate over `chunk` (Stage-1 columns populated),
     // writing surviving row indices into `out_sel` and returning survivor count.
     virtual Result<uint32_t> FilterChunk(DataChunk& chunk,
                                          std::vector<uint32_t>& out_sel) = 0;
   };
   ```
   - `PhysicalSeqScan` constructs the concrete `ExprResidualFilter` adapter wrapping `ExpressionExecutor` and computes `extra_early_output_slots` using `VisitPhysicalExpr` before calling `RowStoreScanSession::Open()`.
   - Because `FilterChunk` is invoked **once per `DataChunk`** (up to 1,024 rows), virtual dispatch cost is amortized to ~1 ns / 1,024 rows — zero hot-path regression.
2. **`ExecContext`**: Replace `const ExecContext*` with explicit fields already belonging to `TableScanRequest` / `RowStoreScanOptions`: `WorkloadBudget*`, `MemoryPool*`, `uint64_t min_parallel_rows`, and a lightweight `std::function<Status()>` (or `SessionActivity*`) cancellation hook.
3. **`PerfProfiler`**: `RowStoreScanSession` accumulates raw timing/row counters into a plain `RowStoreScanMetrics` struct (zero `PerfProfiler` include); `PhysicalSeqScan` folds those counters into `PerfProfiler` if active.
4. **`range_split_utils` & `tuple_utils`**:
   - Move `DynamicRangeQueue` / SST split-key helpers to `src/scan/range_split.{hpp,cpp}`, replacing `const ExecContext*` with a cancellation predicate (`const SessionActivity*` or `std::function<Status()>`).
   - Extract pure row-decoding functions out of `src/execution/tuple_utils.{hpp,cpp}` into `src/scan/row_decoder.{hpp,cpp}` (leaving `CollectProbeOperatorChunks` in `execution/pipeline/tuple_utils.{hpp,cpp}`).

#### B. Eliminating `parser/ast.hpp` Upward Includes (Builder-check call)
`src/parser/ast.hpp` currently includes `catalog/ddl_types.hpp`, `txn/lock_mode.hpp`, and `txn/txn_types.hpp` solely for a handful of shared enums/PODs (`IsolationLevel`, `LockMode`, `RowLockMode`, `ForeignKeyAction`, `TableStorageOptions`, etc.).
- Move those pure enum/POD definitions to `src/common/base/sql_enums.hpp` (or `ddl_enums.hpp` + `txn_enums.hpp` under `common/base/`).
- **Delete** `catalog/ddl_types.hpp` and `txn/txn_types.hpp` completely (they contain only the moved definitions — no forwarding shim headers left behind) and rewrite their includers directly to `common/base/sql_enums.hpp`.
- **Keep** `txn/lock_mode.hpp` (which still owns the PostgreSQL 6-mode MDL conflict/dominance/lattice-join matrix), updating it to include `LockMode` / `RowLockMode` from `common/base/sql_enums.hpp`.
- `scripts/check_layer_deps.py` removes the `parser/ast.hpp` allowlist exceptions and enforces **zero** `catalog/` or `txn/` includes anywhere in `src/parser/`.

#### C. Resolving `planner/` vs `optimizer/` Confusion & Operator Header Alignment (Builder-check call)
- `src/plan/physical/` (`rocksql_physical_plan`): `plan_types.hpp`, `physical_expr.{hpp,cpp}`, `physical_expr_visitor.hpp`, `physical_plan.{hpp,cpp}`, `point_plan.hpp`, `const_eval.{hpp,cpp}`, `explain.{hpp,cpp}`. Zero `binder/`, `parser/`, or `logical_plan` deps.
- `src/plan/logical/` (`rocksql_logical_plan`): `logical_plan.hpp`, `logical_plan_visitor.hpp`, `logical_planner.{hpp,cpp}`, `planner_internal.hpp`.
- `src/optimizer/` (`rocksql_optimizer`): Owns all query transformation, CBO, physical lowering, point planning, and the top-level `Planner` facade (`planner.hpp`), organized into `analysis/`, `rewrites/`, `cbo/`, and `physical/`.
- **`src/execution/operators/` header alignment**: Split the 5 existing cross-category operator headers (`scan_operators.hpp`, `hash_agg_distinct_operators.hpp`, `stream_agg_distinct_operators.hpp`, `cte_subquery_operators.hpp`, `window_setop_operators.hpp`) into matching per-subdirectory headers under `operators/{scan,basic,join,agg,window,dml}/` so headers and `.cpp` files align 1-to-1. Retire the two legacy umbrella headers `execution/operator.hpp` and `execution/operators/analytics_operators.hpp` (currently unused inside `src/` and included by only 5 tests), updating those 5 test files and Rules 2c/2r in `scripts/check_layer_deps.py` accordingly.

#### D. Aligning Unit Test Binaries (`CMakeLists.txt`, Builder-check call)
Clean up misplaced tests across the 5 unit test binaries while keeping the same 5-tier sandbox-safe architecture and without splitting existing test files:
- Relocate `memory_pool_test.cpp` (zero server/wire/asio includes) from `rocksql_server_wire_tests` to `rocksql_storage_txn_tests`.
- Relocate the 7 wire/CLI-free embedded-engine tests (`mvcc_gc_test.cpp`, `temp_block_manager_test.cpp`, `mdl_extractor_test.cpp`, `resource_scheduler_test.cpp`, `virtual_catalog_test.cpp`, `stats_analyze_test.cpp`, `concurrency_mdl_analyze_test.cpp`) from `rocksql_server_wire_tests` to `rocksql_engine_unit_tests`.
- Keep tests that genuinely exercise `pg_wire.hpp`, `wire_codec.hpp`, or `cli_config.hpp` (`logging_cli_test`, `pg_wire_test`, `extended_wire_test`, `asio_server_test`, `types_codec_test`, `memory_governance_test`, `window_paged_spill_test`, `htap_isolation_test`, `oltp_fast_path_test`, `point_executor_test`) in `rocksql_server_wire_tests`.
- Link `rocksql_engine_unit_tests` strictly against `rocksql_engine` (instead of `rocksql_server`), physically guaranteeing zero `asio`/`CLI11`/wire linkage for all embedded-engine unit tests.

---

### 5.4 God-File Decomposition Plan (Batch 1: All 18 Files ≥ 2,500 LOC)

**Size Policy (enforced in `scripts/check_layer_deps.py`):**
- **Target size for split/new files**: ≤ 1,200 lines.
- **Hard ceiling for all new files and all Batch-1 split files**: ≤ 1,500 lines.
- **Ratchet for Batch-2 files (the 43 remaining files currently between 1,500 and 2,499 lines)**: Recorded in an explicit `LINE_COUNT_RATCHET` map in `scripts/check_layer_deps.py` set to their current line count (+0 tolerance or +20 lines max); files may only shrink until retired below 1,500 lines.

**Batch-1 Concrete Decomposition Targets (all 18 files ≥ 2,500 lines):**

| # | Current File | Lines | Target Split (Cohesive Units, each ≤ 1,500 lines) |
|---|--------------|------:|---------------------------------------------------|
| 1 | `catalog/catalog_store.cpp` *(Resolved)* | 5,645 | `catalog_store.cpp` (803 LOC: lifecycle, `LoadFromDisk`, MVCC history, RYOW), `catalog_snapshot.cpp` (693 LOC: derived indexes & delta decode), `catalog_ddl_table.cpp` (1,047 LOC), `catalog_ddl_index_seq.cpp` (1,042 LOC), `catalog_ddl_schema_view_type.cpp` (1,135 LOC), `catalog_ddl_commit.cpp` (1,076 LOC) + private `catalog_store_internal.hpp` (72 LOC) |
| 2 | `ddl/alter_table_executor.cpp` | 4,101 | `alter_table_helpers.cpp` (AST rewrite, 1-row eval, purity & snapshot guards), `alter_table_rewrite.cpp` (streaming validation & spill-backed rewrite), `alter_table_columns.cpp` (`ADD`/`DROP`/`ALTER COLUMN` fast path + rewrite), `alter_table_constraints.cpp` (constraints/FK/index actions + entrypoint) + `alter_table_internal.hpp` |
| 3 | `execution/expression_executor.cpp` | 3,592 | `expr/expr_state.cpp` (`ExpressionState` & DAG CSE collection), `expr/expr_eval_scalar.cpp` (arithmetic, slot copy & core node evaluators), `expr/expr_eval_predicates.cpp` (fused conjunctive AND, null tests, binary predicates & public lifecycle) + `expr/expr_internal.hpp` |
| 4 | `binder/bind_select.cpp` | 3,493 | `bind_from_join.cpp` (FROM, table functions, joins), `bind_cte.cpp` (CTE & `WITH RECURSIVE` validation), `bind_select.cpp` (SELECT phases, grouping/having/window/limit, `FOR UPDATE/SHARE`, entrypoints) |
| 5 | `txn/txn_manager.cpp` *(Resolved)* | 3,353 | `txn_manager.cpp` (728 LOC: lifecycle, timestamp oracle, watermark, start/abort), `txn_commit_pipeline.cpp` (1,408 LOC: 3-stage DML group commit), `txn_commit_barrier.cpp` (1,279 LOC: large-txn chunked commit, crash recovery & DDL barrier) + private `txn_manager_internal.hpp` (101 LOC) |
| 6 | `optimizer/subquery_decorrelate.cpp` | 3,133 | `rewrites/subquery_extract.cpp` (Phase A: expression subquery extraction), `rewrites/dependent_join_unnest.cpp` (Phase B: Case 0/1/general unnesting & public pass) + `rewrites/decorrelate_internal.hpp` |
| 7 | `execution/functions/aggregate_kernels.cpp` *(Resolved)* | 3,109 | `function/builtins/agg_numeric.cpp` (COUNT, SUM, AVG; 1,494 LOC), `function/builtins/agg_ordered.cpp` (MIN, MAX, BOOL_AND/OR, ANY_VALUE; 1,156 LOC), `function/builtins/agg_collection.cpp` (STRING_AGG, ARRAY_AGG, compact spill serialization; 646 LOC) + private `agg_internal.hpp` (94 LOC) |
| 8 | `columnar/pax_codec.cpp` *(Resolved)* | 3,066 | `pax_bitpack.cpp` (360 LOC: bit-packing, endian, sole `<lz4.h>`/`<zstd.h>`), `pax_encoder.cpp` (1,115 LOC: mini-block encoder, ZoneMap pruning, sole `columnar.pb.h`), `pax_decoder.cpp` (1,343 LOC: hoisted decoders) + private `pax_codec_internal.hpp` (376 LOC) |
| 9 | `common/vector/tuple_data_collection.cpp` *(Resolved)* | 3,043 | `row_layout.cpp` (907 LOC: layout, getters, compare, sort-prefix, equality), `row_layout_codec.cpp` (978 LOC: XXH3 hashing, pack/scatter, spill codec), `tuple_data_collection.cpp` (1,139 LOC: block/arena store, append, gather) + private `tuple_data_internal.hpp` (151 LOC) |
| 10 | `storage/rocks_engine.cpp` *(Resolved)* | 3,009 | `rocks_engine.cpp` (1,110 LOC: diagnostics, lifecycle, telemetry, compaction, `RocksEngineTestAccess`), `rocks_engine_io.cpp` (1,152 LOC: `StorageWriteBatch`, `cf_sys` & UDT point/batch/range reads), `rocks_engine_range.cpp` (672 LOC: SST split keys, range sizing & sampling) + private `rocks_engine_internal.hpp` (203 LOC) |
| 11 | `common/spill_engine.cpp` *(Resolved)* | 2,948 | `spill_io_helpers.cpp` (634 LOC: POSIX I/O & sole `<lz4.h>`/`<zstd.h>`), `spill_engine.cpp` (1,001 LOC: `PinnedBlockGuard`, `SpillBlockHandle`, `SpillEngine`), `spill_stream.cpp` (1,379 LOC: `SpillStream`, `SpillBackingFile`, `SpillPartitionHandle`, `PartitionedSpillWriter`) + private `spill_internal.hpp` (63 LOC) |
| 12 | `execution/operators/index_scan.cpp` | 2,783 | `operators/scan/index_scan.cpp` (single-worker MVCC multi-range & point index scan), `operators/scan/index_scan_parallel.cpp` (parallel `IndexScanGlobalState` & morsel workers) + `operators/scan/index_scan_internal.hpp` |
| 13 | `common/types/jsonb_utils.cpp` *(Resolved)* | 2,726 | `jsonb_codec.cpp` (1,147 LOC: sole `<simdjson.h>` & TLS ingestion, binary/text/pretty codec), `jsonb_key_codec.cpp` (541 LOC: MemComparable ASC/DESC `KeyCodec`), `jsonb_ops.cpp` (840 LOC: zero-DOM read-only ops & tree mutation builders) + private `jsonb_internal.hpp` (281 LOC) |
| 14 | `common/cooperative_scheduler.cpp` *(Resolved)* | 2,604 | `cooperative_scheduler.cpp` (1,219 LOC: sole `g_tls_state`, `FairRing`, config, submission, yield, blocking wait hooks), `scheduler_workers.cpp` (1,401 LOC: direct handoff, elastic spawn planning, worker loops & reaping) + private `scheduler_internal.hpp` (56 LOC) |
| 15 | `binder/bind_expr.cpp` | 2,577 | `bind_expr.cpp` (core expression dispatch, column/outer-ref resolution, coercion helpers), `bind_expr_ops.cpp` (operator metadata, cast tables, specialized AST expression binders) |
| 16 | `optimizer/join_order.cpp` | 2,547 | `cbo/join_order_pricing.cpp` (interesting orders, Pareto DP state, Hash/NL/Merge/INLJ costing & RF benefit), `cbo/join_order_dphyp.cpp` (exact DPhyp enumeration, GOO + linearized DP fallback, plan reconstruction) |
| 17 | `optimizer/physical_optimizer.cpp` | 2,545 | `physical/physical_scan_candidates.cpp` (seq scan ROW vs PAX, filter/order index scan candidate pricing), `physical/physical_optimizer.cpp` (recursive logical → physical dispatch & memo/property enforcement) |
| 18 | `optimizer/logical_properties.cpp` | 2,503 | `analysis/predicate_properties.cpp` (normalization, non-null/FD/single-row match analysis), `analysis/logical_properties.cpp` (`LogicalProperties` queries & `LogicalPropertyDeriver`) |

---

## 6. Phased Execution Roadmap & Verification Gates

Each phase is executed sequentially so the repository stays green and reviewable at every boundary:

1. **Phase 1 — `common/` Purity, `runtime/` Three-Tier Split & `parser/` Decoupling**:
   - Organize `src/common/{base,types}/`, extract `sql_enums.hpp` to eliminate `parser -> catalog/txn`, move observability & resource subsystems into `src/runtime/{observability,resource}/` and existing vectors into `src/runtime/vector/`.
   - Update CMake targets (`rocksql_common`, `rocksql_runtime_obs`, `rocksql_runtime_res`, `rocksql_runtime`) and `check_layer_deps.py`.
   - Gate: `check_layer_deps.py` + full build + `ctest -LE e2e`.
2. **Phase 2 — Unified Symmetric `src/scan/` Layer**:
   - Decouple `RowStoreScanSession` (`ScanResidualFilter`, `RowStoreScanMetrics`, `WorkloadBudget`/cancel hook, `range_split`, `row_decoder`).
   - Create `src/scan/` with `rocksql_scan_api` (`table_scan_session`) and `rocksql_scan` (`row_store_scan_session`, `columnar_scan_session`, `range_split`, `row_decoder`).
   - Update `PhysicalSeqScan` and tests; tighten `check_layer_deps.py` (0 `execution/` deps in `scan/`, 0 `columnar/` includes in `row_store_scan_session`).
   - Gate: `check_layer_deps.py` + full build + `ctest -LE e2e` + ASan/TSan smoke on scan/columnar/HTAP tests.
3. **Self-Contained `src/function/` Subsystem *(Completed)***:
   - Introduced `FunctionContext` (zero `execution/` deps), AST-free `FunctionBindInput` / `FunctionBindResult` + `FuncArgHintFn` (zero `parser/`/`binder/` deps), and `eval_helpers`.
   - Unified all 133 built-in SQL functions into cohesive files under `src/function/builtins/` (each < 1,500 LOC), decomposing God File #7 (`aggregate_kernels.cpp`, 3,109 LOC) into `agg_numeric.cpp`, `agg_ordered.cpp`, and `agg_collection.cpp`.
   - Locked `FunctionRegistry::Instance()` as 100% immutable after single-shot initialization, retired `src/binder/functions/`, `src/execution/functions/`, and `builtin_function_metadata.cpp`, and enforced isolation + private header confinement in `scripts/check_layer_deps.py`.
4. **Phase 4 — `src/plan/` IR, Structured `src/optimizer/`, `src/execution/`, and `src/server/{engine,wire}`**:
   - Rename `src/planner/` → `src/plan/{physical,logical}/`; organize `src/optimizer/{analysis,rewrites,cbo,physical}/`, `src/execution/{pipeline,expr,operators/{scan,basic,join,agg,window,dml},fk,stats}/`, and `src/server/{engine,wire}/` (`rocksql_engine` + `rocksql_server`).
   - Clean up misplaced unit tests in `CMakeLists.txt` (remove needless `asio` dependencies).
   - Gate: `check_layer_deps.py` + full build + `ctest -LE e2e`.
5. **Phase 5 — God-File Decomposition (Batch 1: 18 Files ≥ 2,500 LOC) & Line-Count Ratchet**:
   - Execute the 18 splits in small logical sub-batches (Storage/Runtime/Catalog/Txn → Frontend/Optimizer → Execution/DDL), keeping every split file ≤ 1,500 lines (target ≤ 1,200).
   - Add automated `LINE_COUNT_RATCHET` enforcement to `scripts/check_layer_deps.py` (new files ≤ 1,500 lines; Batch-2 1,500–2,499 line files locked against growth).
   - Gate: `check_layer_deps.py` + full build + `ctest -LE e2e`.
6. **Phase 6 — Full-Stack Verification, Docs Sync & Hygiene**:
   - Sync `docs/architecture.md`, `README.md`, and affected subsystem docs (`execution-engine.md`, `query-optimizer.md`, `columnar-engine.md`, `catalog-and-ddl.md`, `server-and-wire-protocol.md`, `development-and-conventions.md`, `operations-and-observability.md`) with the new module map and DAG.
   - Full verification: `check_layer_deps.py`, Debug + ASan + TSan builds, full `ctest -LE e2e`, live `e2e_pytest`, and `benchmarks/bench.py` smoke comparison against baseline to verify zero hot-path regression.

---

## 7. Left to the Builder

The following implementation details are intentionally left to the planning and implementation stages without requiring further design sign-off:
- Exact internal private header names (`*_internal.hpp`) and exact function-to-file partitioning within each of the 18 god-file splits, provided every resulting file is cohesive and ≤ 1,500 lines.
- Whether `blocking_wait_scope.{hpp,cpp}` lives in `common/base/` or `runtime/observability/` (either satisfies the acyclic DAG).
- Exact commit granularity within each phase (e.g., grouping 3–4 god-file splits per commit vs 1 per commit) and whether to refactor `scripts/check_layer_deps.py` internally into helper functions while updating its rules.
- Exact ordering of the 18 god-file splits inside Phase 5.
