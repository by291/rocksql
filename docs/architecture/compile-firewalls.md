# Compile-Time Architecture Firewalls

RockSQL prevents architectural drift mechanically rather than by convention. While `CMakeLists.txt` compiles the engine into **6 coarse acyclic static libraries** for fast linking and clean third-party isolation, `scripts/check_layer_deps.py` parses every `.hpp` and `.cpp` under `src/` (plus `tests/` and `benchmarks/` for private-header and unit-binary rules), computes transitive `#include` closures, runs Tarjan's strongly connected components (SCC) algorithm over all **18 logical modules**, and exits non-zero on any regression.

Related documentation:
- [System Architecture Overview](./overview.md)
- [Unified Sidecar Framework](./sidecar-framework.md)
- [Engineering Conventions](../development/conventions.md)
- [Testing Guide](../development/testing.md)

---

## 1. 18-Module Acyclic Dependency Matrix

Every top-level directory under `src/` is a logical module with an explicit dependency allowlist. Tarjan's SCC check enforces **0 cycles** across the entire module graph.

### Foundation Modules (`rocksql_common`)

`src/common/` was decomposed into four strictly acyclic modules so runtime governance, text analysis, and pub/sub no longer pull each other into unrelated compilation units:

| Module | Internal Structure | Allowed Outgoing Module Deps | Forbidden |
|---|---|---|---|
| `common` | Zero root files; 4-tier internal DAG `base/ -> types/ -> obs/ -> vector/` | *(none — pure leaf)* | All other modules |
| `text` | Tokenizers, C++20 Jieba + `assets/jieba_dict_data.cpp`, BM25 & Trigram query engines, lightweight `trigram_dnf.hpp` | `common/base` only | `common/{types,obs,vector}`, `runtime`, `notify`, all domain modules |
| `notify` | `NotificationBroker`, `NotifyMailbox`, `SessionNotifyState` | `common/base`, `common/obs` | `text`, `runtime`, all domain modules; consumed only by `function/` and `server/` |
| `runtime` | `RootMemoryPool`, `SpillEngine`, `CooperativeScheduler`, `WorkloadBudget`, `TupleDataCollection`/`RowLayout`/`HashTable`, `SidecarSyncDriver`, `SidecarEngine` | `common/{base,types,obs,vector}` | `text`, `notify`, all domain modules |

### Core Engine, Sidecar, Frontend & Server Modules

| CMake Target | Module | Allowed Outgoing Module Deps | Key Isolation Invariants |
|---|---|---|---|
| `rocksql_storage` | `storage` | `common/{base,types,obs}` (+ `common/vector` in `scan_predicate.*`) | Zero `runtime/`, `text/`, `notify/`, upward modules; `<rocksdb/...>` Pimpl-confined |
| `rocksql_storage` | `txn` | `common`, `runtime`, `storage` | `txn/txn.hpp` forward-declares `LockManager` & `SsiManager` (decoupled via `txn/lock_mode.hpp`) |
| `rocksql_storage` | `catalog` | `common/{base,types,obs}`, `runtime`, `storage`, `txn` | Zero `common/vector`, `text/`, `notify/`, or upward modules; `catalog_types.hpp` holds open `IndexAmSpec` |
| `rocksql_core` | `function` | `common`, `notify`, `text`, `runtime`, `storage`, `txn`, `catalog` | Self-contained registry + builtins; zero `plan/`, frontend, execution, or server includes |
| `rocksql_core` | `plan` | `common`, `text/trigram_dnf.hpp`, `storage`, `txn`, `catalog`, `function` | Pure binder-free physical IR; zero `binder/`, `parser/`, `optimizer/`, `execution/`, `ddl/`, `server/` |
| `rocksql_execution` | `columnar` | `common`, `runtime`, `storage`, `txn`, `catalog` | Mutually isolated from `vector_index/`, `text_index/`, `text/`, `notify/`, `rocks_engine.hpp`, upper layers |
| `rocksql_execution` | `vector_index` | `common`, `runtime`, `storage`, `txn`, `catalog` | Owns `vector_quant.{hpp,cpp}`; isolated from `columnar/`, `text_index/`, `text/`, `notify/`, `rocks_engine.hpp` |
| `rocksql_execution` | `text_index` | `common`, `runtime`, `text`, `storage`, `txn`, `catalog` | Isolated from `columnar/`, `vector_index/`, `graph_index/`, `notify/`, `rocks_engine.hpp`, upper layers |
| `rocksql_execution` | `graph_index` | `common`, `runtime`, `storage`, `txn`, `catalog` | Isolated from `columnar/`, `vector_index/`, `text_index/`, `text/`, `notify/`, `rocks_engine.hpp`, protobuf, upper layers |
| `rocksql_execution` | `execution` | Lower layers + `columnar`, `vector_index`, `text_index`, `graph_index` | Zero `storage/rocks_engine.hpp`, `parser/`, `binder/`, `optimizer/`, `ddl/`, `server/` |
| `rocksql_frontend` | `parser` | `common/base`, `common/types` | Pure AST (`parser/ast.hpp`); `<pg_query.h>` strictly confined to `src/parser/` |
| `rocksql_frontend` | `binder` | Lower core + `parser` | Zero `notify`, `text`, `columnar`, `vector_index`, `text_index`, `plan`, `optimizer`, `execution`, `ddl`, `server` |
| `rocksql_frontend` | `optimizer` | Lower core + `parser`, `binder`, `plan` | Zero `execution/`, `ddl/`, `server/`; all hash containers use `ankerl::unordered_dense` |
| `rocksql_server` | `ddl` | Lower layers (excluding `server`) | Zero `server/` or `server/wire/` transitive includes |
| `rocksql_server` | `server` | All lower layers | `server/wire/*` confined to `src/server/wire/` and `src/main.cpp`; `copy/` confines `txn.hpp` to `copy_executor.cpp` |

---

## 2. Transitive `.cpp` Header Fan-In Ceilings

Excessive transitive fan-in multiplies incremental rebuild blast radius. `scripts/check_layer_deps.py` measures the fraction of all `src/**/*.cpp` translation units that transitively include each sensitive header and fails the build if any watermark is exceeded:

| Header / Pattern | Max Allowed Fan-In (`src/**/*.cpp`) | Architectural Mechanism Keeping Fan-In Low |
|---|---|---|
| `txn/txn.hpp` | `<= 20.0%` | Keeps heavy MVCC write-buffer and iterator definitions out of `common/`, `runtime/`, `frontend/`, and `plan/` |
| `txn/lock_manager.hpp` | `<= 8.0%` | Decoupled from `txn/txn.hpp` via `txn/lock_mode.hpp` + forward declaration `class LockManager;` |
| `txn/ssi_manager.hpp` | `<= 8.0%` | Decoupled from `txn/txn.hpp` via forward declaration `class SsiManager;` |
| `text/text_tokenizer.hpp` | `<= 8.0%` | `TextTokenizerKind` lifted to `common/base/index_enums.hpp`; `TrigramDnfQuery` split into lightweight `text/trigram_dnf.hpp` for `plan/physical_plan.hpp` |
| `<rocksdb/...>` | `<= 2.5%` | Enforces strict Pimpl confinement inside `rocksql_storage` (`rocks_engine*.cpp` + `storage_perf.cpp`) |

---

## 3. Pimpl & Third-Party Confinement Rules

Third-party libraries with heavy headers, global macros, or C ABI quirks are strictly quarantined behind internal `.cpp` boundaries:

| Rule ID | Third-Party / Boundary | Exact Allowlist / Enforcement |
|---|---|---|
| **2b, 2e** | **RocksDB Pimpl** | `<rocksdb/...>` is strictly confined to `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and test-only `storage/rocks_engine_test_access.hpp`. `src/execution/` must never include `storage/rocks_engine.hpp` (must use `StorageAccess`), and `execution/perf_profiler.hpp` never pulls `<rocksdb/...>`. |
| **2g** | **Protobuf & JSON** | Generated `.pb.h` headers and `<google/protobuf/...>` are confined strictly to `catalog/catalog_codec.cpp`, `columnar/pax_encoder.cpp`, and `columnar/columnar_manifest.cpp`. Zero `nlohmann-json` includes across `src/` and `tests/`. |
| **2u** | **`libpg-query` Pimpl** | `<pg_query.h>` and `pg_query.pb-c.h` are strictly confined to `src/parser/`. |
| **2j, 2k** | **Wire & Asio** | `server/wire/*` headers may only be included by `src/server/wire/*` and `src/main.cpp`. `<asio/...>` / `<asio.hpp>` is confined to 7 files: `pg_wire_async.hpp`, `pg_wire.cpp`, `pg_connection.hpp`, `pg_connection_internal.hpp`, `pg_connection.cpp`, `pg_connection_copy_notify.cpp`, and `pg_server.cpp`. |
| **2aa** | **Structured Logging (`spdlog`)** | `<spdlog/...>` is confined strictly to `common/obs/logging.cpp` (`spdlog::spdlog` is `PRIVATE` on `rocksql_common`). All engine code logs via `RSQL_LOG*` macros in `common/obs/logging.hpp`. |
| **2ab** | **Canonical Includes & Codecs** | Zero relative local `#include`s (`#include "..."` must be `src/`-relative). `simdjson` -> `common/types/jsonb_codec.cpp`; `re2` -> `common/base/text_utils.cpp`; `lz4` -> `runtime/spill_*`, `columnar/pax_*`; `zstd` -> `runtime/spill_*`, `text/jieba_tokenizer.cpp`, `columnar/pax_*`; `<zip.h>`, `<expat.h>`, `<zlib.h>` -> `server/copy/copy_xlsx.cpp`. |

---

## 4. Complete Compile-Firewall Rule Catalog

`scripts/check_layer_deps.py` is organized into focused, single-responsibility rule functions (`<= 150` lines each) operating over an immutable `DepGraph` dataclass:

| Rule ID | Category | Enforced Invariant |
|---|---|---|
| **SCC** | Acyclic Module Graph | Tarjan SCC over all 18 module directories under `src/` must yield **0 cycles**. |
| **2a** | Pure AST | `parser/ast.hpp` has zero transitive includes of `storage/`, `txn/`, `catalog/`, or `<rocksdb/...>`. |
| **2c, 2r** | Pipeline Isolation | `execution/pipeline.hpp` and `execution/pipeline_driver.hpp` have zero transitive includes of umbrella `execution/operator.hpp` or concrete `execution/operators/*`; `pipeline_builder*.{hpp,cpp}` never includes umbrella `execution/operator.hpp`. |
| **2d, 2d-runtime, 2d-notify, 2d-text, 2f** | Foundation & Lower Layers | `common/` zero-root 4-tier DAG; `runtime/` -> `common/` only; `notify/` -> `common/{base,obs}` only; `text/` -> `common/base` only; `storage/` -> `common/{base,types,obs}` (+ `common/vector` in `scan_predicate.*`, zero `runtime/`); `txn/` -> `{common, runtime, storage}`; `catalog/` -> `{common/{base,types,obs}, runtime, storage, txn}` (zero `common/vector`, `text/`, or `notify/`). |
| **2h** | Dead Headers | Deleted legacy headers (`shared_gate.hpp`, `execution/memory_manager.hpp`, `optimizer/const_eval.hpp`, `planner/planner.hpp`, `server/stats_analyzer.hpp`, `worker_pool.hpp`, etc.) cannot reappear on disk or in `#include` directives across `src/`, `tests/`, and `benchmarks/`. |
| **2i** | DDL & Stats | `src/ddl/` has zero `server/` or wire includes; `src/execution/stats/` has zero `server/` or `optimizer/` includes. |
| **2l, 2q, 2s, 2t, 2ac** | Private Internal Headers | Every `*_internal.hpp` header across `common/`, `runtime/`, `storage/`, `txn/`, `catalog/` (incl. `pg_catalog_live_internal.hpp`), `columnar/`, `text_index/` (`bm25_segment_internal.hpp`), `function/`, `parser/` (`parser_internal.hpp`), `binder/`, `optimizer/` (incl. `constraint_rewrites_internal.hpp`, `physical_optimizer_internal.hpp`), `execution/`, `ddl/`, and `server/` (`session_internal.hpp`, `pg_connection_internal.hpp`) is confined strictly to its sibling `.cpp` TUs (also scanned across `tests/` and `benchmarks/`). |
| **2m, 2u, 2v** | Frontend / Plan / Execution | `function/` self-contained; `parser/` -> `{common/base, common/types, parser}`; `binder/` isolated from `{notify, text, columnar, vector_index, text_index, plan, optimizer, execution, ddl, server}`; `plan/` & `execution/` free of `{binder, parser, optimizer, ddl, server}`; `optimizer/` free of `execution/`. |
| **2n** | **Zero Session/Query TLS** | Legacy TLS RAII guards are banned. Non-comment `thread_local` across `src/` is strictly restricted to 6 mechanical files: `common/obs/blocking_wait_scope.cpp`, `runtime/cooperative_scheduler.cpp`, `common/obs/logging.cpp`, `common/types/jsonb_codec.cpp`, `function/builtins/bytea_uuid.cpp`, and `function/builtins/math.cpp`. |
| **2o, 2p** | **Spill I/O & Zero RTTI** | Zero raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite` in `src/ddl/` and `src/execution/`; zero `dynamic_cast<...>` across `src/`. |
| **2w** | **Test Hygiene & Isolation** | Zero `phase\d` filenames or test identifiers under `tests/{unit,integration,e2e}/`; dynamic `CMakeLists.txt` header-isolation checks across `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, and `rocksql_engine_unit_tests`. |
| **2x, 2y, 2z** | **Optimizer & IR Hygiene** | `value_domain.hpp` & `expr_properties.hpp` private to `src/optimizer/`; zero `std::unordered_{map,set}` in `src/optimizer/`; exclusive cost annotation via `AnnotateNodeCost` across all `optimizer/physical/` lowering TUs (incl. vector/BM25/trigram candidates); single `StorageFormat` & `StorageAccessPath` defs; pure Logical IR (zero physical scan hints in logical nodes). |
| **3a, 3b** | **Runtime Unification** | Zero includes or on-disk remnants of 7 retired memory/spill paths and 7 retired scheduling paths. |
| **3c, 3d, 3e, 3j** | **Sidecar Engine Firewalls** | `src/columnar/`, `src/vector_index/`, `src/text_index/`, and `src/graph_index/` are mutually isolated from each other and from upper/RocksDB/Asio layers (`text_index/` may depend on `text/`; `vector_index/`, `columnar/`, and `graph_index/` may not). `seq_scan.cpp` contains zero direct `KeyCodec`/`RowCodec` decodes. |
| **3f, 3g, 3h** | **Index AM & Sidecar Unification** | `catalog/catalog_types.hpp` contains zero concrete AM specs or parallel `std::optional<*IndexSpec>` fields; zero retired triplicated sidecar DDL/drop/backfill symbols across `src/`; `SidecarScanHelper` private to the sidecar scan operators and `execution/graph_query_adapter.cpp`. |
| **3i** | **`server/copy/` & `Session` Firewall** | Inside `src/server/copy/`, only `copy_executor.cpp` may include `txn/txn.hpp` or `server/session_internal.hpp`; `Session` collaborator headers (`session_config.hpp`, `session_txn.hpp`, `session_extended_state.hpp`, `session_stream_runner.hpp`, `session_copy_coordinator.hpp`) stay free of `txn/txn.hpp`, `session_internal.hpp`, and `server/wire/*`. |
| **TU Size** | **Non-Blocking 2,500-LOC Advisory** | Flags any human-authored `src/**/*.cpp` exceeding 2,500 lines (explicitly excluding generated binary dictionary asset `src/text/assets/jieba_dict_data.cpp`; baseline **0 warnings**). |

---

## 5. Build, Codegen & Generated Asset Isolation (`CMakeLists.txt`)

- **Language & Warnings**: C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`) with `-Wall -Wextra -Wpedantic` across all 6 libraries, `rocksql-server`, benchmarks, and test binaries (0 `src/` warnings).
- **Isolated Protobuf Codegen**: `src/catalog/proto/catalog.proto` and `src/columnar/proto/columnar.proto` generate `.pb.cc`/`.pb.h` into `${CMAKE_CURRENT_BINARY_DIR}/generated` (`SYSTEM PRIVATE` on `rocksql_storage` and `rocksql_execution`). Generated `.pb.cc` files compile with `-w` and `SKIP_LINTING ON`, and both targets define `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` (`PRIVATE`) for ASan ABI compatibility with prebuilt vcpkg `libprotobuf.a`.
- **Generated Jieba Dictionary Asset**: `src/text/assets/jieba_dict_data.cpp` (generated by `scripts/build_jieba_dict.py`) is marked `COMPILE_OPTIONS "-w"` and `SKIP_LINTING ON`, excluded from the `tidy` regex, and explicitly excluded as a generated binary asset from the 2,500-LOC human-authored TU advisory.

### Running the Firewall Check

```bash
python3 scripts/check_layer_deps.py
```

Run this command after any `#include`, file relocation, new module, or `CMakeLists.txt` change; it completes in under 1 second and requires zero build artifacts.
