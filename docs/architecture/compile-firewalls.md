# Compile-Time Architecture Firewalls

RockSQL prevents architectural drift mechanically rather than by convention. `CMakeLists.txt` compiles the engine into **7 acyclic static libraries** (`rocksql_sidecars` cleanly separated from `rocksql_execution` and `protobuf`), while the streamlined declarative `scripts/check_layer_deps.py` (`746` LOC, rewritten in `0.2.0` from legacy tombstones) scans **333 headers and 389 translation units** under `src/` (plus `tests/` and `benchmarks/`), computes transitive `#include` closures, runs Tarjan's SCC algorithm over all **24 logical modules**, and exits non-zero on any regression.

Related documentation:
- [System Architecture Overview](./overview.md)
- [Unified Sidecar Framework](./sidecar-framework.md)
- [Engineering Conventions](../development/conventions.md)
- [Testing Guide](../development/testing.md)

---

## 1. 24-Module Acyclic Dependency Matrix (`MODULE_ALLOWED_DEPS`)

Every directory tier under `src/` maps declaratively to one of **24 logical modules** inside **7 CMake libraries**. Tarjan's SCC check enforces **0 cycles** across the entire module graph.

### Foundation Modules (`rocksql_common`)

`src/common/` is a zero-root 4-tier leaf (`base -> types -> obs -> vector`) alongside 3 foundation modules:

| Module | Internal Structure | Allowed Outgoing Module Deps |
|---|---|---|
| `common/base` | Config, status/SQLSTATE, binary codec, text/hash utils, atomic file helpers | *(none — pure leaf)* |
| `common/types` | `LogicalType`, `Value`, JSONB, `JSONPATH`, `RSG1` geometry (`geometry_geos.cpp`), `time_bucket_math`, `cagg_types` | `common/base` |
| `common/obs` | Logging (`RSQL_LOG*`), `FlightRecorder`, `SessionActivity`, `EngineTelemetry`, `blocking_wait_scope` | `common/base`, `common/types` |
| `common/vector` | `Vector`, `DataChunk`, `ValidityMask`, `type_traits` | `common/base`, `common/types`, `common/obs` |
| `notify` | `NotificationBroker`, `NotifyMailbox`, `SessionNotifyState` | `common/base`, `common/obs` |
| `text` | Tokenizers, C++20 Jieba + `assets/jieba_dict_data.cpp`, BM25 & Trigram query engines | `common/base` |
| `runtime` | `RootMemoryPool`, `SpillEngine`, `CooperativeScheduler`, `WorkloadBudget`, `TupleDataCollection`/`RowLayout`/`HashTable`, `SidecarSyncDriver`, `SidecarResidency` | `common/{base,types,obs,vector}` |

### Storage, Sidecars, Core, Frontend, Execution & Server Modules

| CMake Target | Module | Allowed Outgoing Module Deps |
|---|---|---|
| `rocksql_storage` | `storage` | `common/{base,types,obs,vector}`, `runtime` |
| `rocksql_storage` | `txn` | `common/*`, `runtime`, `storage` |
| `rocksql_storage` | `catalog` | `common/*`, `runtime`, `storage`, `txn` |
| `rocksql_sidecars` | `sidecar` | `STORAGE_STACK` (`common/*`, `runtime`, `storage`, `txn`, `catalog`) |
| `rocksql_sidecars` | `columnar` | `STORAGE_STACK`, `sidecar` |
| `rocksql_sidecars` | `vector_index` | `STORAGE_STACK`, `sidecar` |
| `rocksql_sidecars` | `text_index` | `STORAGE_STACK`, `text`, `sidecar` |
| `rocksql_sidecars` | `graph_index` | `STORAGE_STACK`, `sidecar` |
| `rocksql_sidecars` | `spatial_index` | `STORAGE_STACK`, `sidecar` |
| `rocksql_core` | `function` | `STORAGE_STACK`, `notify`, `text` |
| `rocksql_core` | `plan` | `STORAGE_STACK`, `notify`, `text`, `function` |
| `rocksql_frontend` | `parser` | `common/base`, `common/types` |
| `rocksql_frontend` | `binder` | `STORAGE_STACK`, `function`, `parser` |
| `rocksql_frontend` | `optimizer` | `STORAGE_STACK`, `notify`, `text`, `function`, `plan`, `parser`, `binder` |
| `rocksql_execution` | `execution` | `STORAGE_STACK`, `SIDECAR_MODS`, `notify`, `text`, `function`, `plan` |
| `rocksql_server` | `ddl` | `ENGINE_LOWER` (all above except `server`) |
| `rocksql_server` | `server` | `ENGINE_LOWER`, `ddl` |

---

## 2. Transitive `.cpp` Header Fan-In Ceilings

Excessive transitive fan-in multiplies incremental rebuild blast radius. `scripts/check_layer_deps.py` measures the fraction of all `src/**/*.cpp` translation units that transitively include each sensitive header and fails the build if any watermark is exceeded:

| Header / Pattern | Max Allowed Fan-In (`src/**/*.cpp`) | Architectural Mechanism Keeping Fan-In Low |
|---|---|---|
| `txn/txn.hpp` | `<= 20.0%` | `76/389` (`19.5%`) — forward-declared in manager headers (`online_storage_ops.hpp`, `continuous_agg_manager.hpp`) |
| `txn/lock_manager.hpp` | `<= 8.0%` | `16/389` (`4.1%`) — decoupled via `txn/lock_mode.hpp` |
| `txn/ssi_manager.hpp` | `<= 8.0%` | `6/389` (`1.5%`) — forward-declared in `txn/txn.hpp` |
| `text/text_tokenizer.hpp` | `<= 8.0%` | `18/389` (`4.6%`) — `TextTokenizerKind` lifted to `common/base/index_enums.hpp` |
| `<rocksdb/...>` | `<= 2.5%` | `4/389` (`1.0%`) — strict Pimpl confinement inside `rocksql_storage` |

---

## 3. Declarative Third-Party Confinement (12 Rules)

`THIRD_PARTY_CONFINEMENT` in `scripts/check_layer_deps.py` unconditionally checks `memo_sys | memo_local` with path-boundary-safe `fnmatchcase` globs across all **12 library rules**:

| # | Third-Party / Boundary | Header Patterns | Allowed Locations |
| :-: | :--- | :--- | :--- |
| 1 | `<rocksdb/...>` | `rocksdb/*` | `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, `storage/rocks_engine_internal.hpp`, `storage/rocks_engine_test_access.hpp` |
| 2 | `<pg_query.h>` | `pg_query.h`, `pg_query.pb-c.h`, `*/pg_query*.{h,pb-c.h}` | `parser/` |
| 3 | `<asio/...>` | `asio/*`, `asio.hpp` | `server/wire/` |
| 4 | Protobuf (`.pb.h` / `<google/protobuf/...>`) | `google/protobuf/*`, `*.pb.h` | `catalog/catalog_codec*.cpp`, `columnar/pax_encoder.cpp`, `columnar/columnar_manifest.cpp` |
| 5 | `<spdlog/...>` | `spdlog/*` | `common/obs/logging.cpp` |
| 6 | `<geos_c.h>` (`GEOS::geos_c`) | `geos_c.h` | `common/types/geometry_geos.cpp` |
| 7 | `<geos/...>` (banned C++ API) | `geos/*`, `geos.h` | *(none — banned)* |
| 8 | `<simdjson.h>` | `simdjson.h`, `simdjson/*` | `common/types/` |
| 9 | `<re2/...>` | `re2/*` | `common/base/text_utils.cpp` |
| 10 | `<lz4.h>` / `<zstd.h>` | `lz4*`, `zstd*` | `common/`, `runtime/`, `storage/`, `text/`, `columnar/` |
| 11 | `<zip.h>` / `<expat.h>` / `<zlib.h>` | `zip.h`, `expat.h`, `zlib.h` | `server/copy/copy_xlsx.cpp` |
| 12 | `<CLI/...>` | `CLI/*` | `server/cli_config.cpp` |

---

## 4. Declarative Invariant Checks (`scripts/check_layer_deps.py`)

In `0.2.0`, `scripts/check_layer_deps.py` was rewritten from 3,124 lines of historical tombstones into a clean **746-line declarative guard** checking:

- **24-module, 7-library DAG & 0 SCCs** via Tarjan's algorithm.
- **`src/common/` zero-root 4-tier leaf** (`base -> types -> obs -> vector`).
- **`src/execution/stats/` isolation** (zero `optimizer/` or `server/` transitive includes).
- **`server/wire/*` isolation** (confined strictly to `src/server/wire/` and `src/main.cpp`).
- **`storage/rocks_engine.hpp` forbidden in `execution/`** and `rocks_engine_test_access.hpp` confined to tests.
- **12 third-party confinement rules** (table above).
- **Convention-based `*_internal.hpp` privacy** (enforced at enclosing top-level module scope, with `server/wire/` separately blocked from `server/session_internal.hpp`).
- **Unit-test target isolation** across 4 CMake targets (`rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_engine_unit_tests`).
- **Canonical `src/`-relative `#include "..."`** (zero `../`, `./`, or `<repo_hdr>`).
- **Zero `dynamic_cast<...>`** across `src/`, and **zero raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite`** in `ddl/` and `execution/`.
- **7-file `thread_local` allowlist** (`common/obs/blocking_wait_scope.cpp`, `common/obs/logging.cpp`, `common/types/geometry_geos.cpp`, `common/types/jsonb_codec.cpp`, `function/builtins/bytea_uuid.cpp`, `function/builtins/math.cpp`, `runtime/cooperative_scheduler.cpp`) and **zero raw `spdlog::*` calls**.
- **TU-size advisory (`<= 2,500` LOC)**: excludes 1 generated binary asset (`text/assets/jieba_dict_data.cpp`); **0 human-authored TUs exceed 2,500 lines**.

---

## 5. Build, Codegen & Generated Asset Isolation (`CMakeLists.txt`)

- **Language & Warnings**: C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`) with `-Wall -Wextra -Wpedantic` across all **7 libraries**, `rocksql-server`, benchmarks, and test binaries (0 `src/` warnings).
- **Isolated Protobuf Codegen**: `src/catalog/proto/catalog.proto` and `src/columnar/proto/columnar.proto` generate `.pb.cc`/`.pb.h` into `${CMAKE_CURRENT_BINARY_DIR}/generated` (`SYSTEM PRIVATE` on `rocksql_storage` and `rocksql_sidecars`). Generated `.pb.cc` files compile with `-w` and `SKIP_LINTING ON`, and both targets define `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` (`PRIVATE`) for ASan ABI compatibility with prebuilt vcpkg `libprotobuf.a`.
- **Generated Jieba Dictionary Asset**: `src/text/assets/jieba_dict_data.cpp` (generated by `scripts/build_jieba_dict.py`) is marked `COMPILE_OPTIONS "-w"` and `SKIP_LINTING ON`, excluded from the `tidy` regex, and explicitly excluded as a generated binary asset from the 2,500-LOC human-authored TU advisory.

### Running the Firewall Check

```bash
python3 scripts/check_layer_deps.py
```

Run this command after any `#include`, file relocation, new module, or `CMakeLists.txt` change; it completes in under 1 second and requires zero build artifacts.
