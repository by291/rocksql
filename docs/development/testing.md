# Build System, Testing & Crash-Recovery Harnesses

This guide covers building RockSQL across all CMake presets, running its three-tier CTest pyramid (unit, integration, SQL Logic Tests, and live wire E2E), executing static analysis and formatting checks, and running the real `SIGKILL` crash-recovery and wide-table HTAP regression suites.

Related documentation:
- [Engineering Conventions & Extension Guide](./conventions.md)
- [Benchmarking Architecture](./benchmarking.md)
- [CPU & Query Profiling](./profiling.md)
- [Compile Firewalls & Dependency Rules](../architecture/compile-firewalls.md)
- [Operational Runbooks](../operations/runbooks.md)

---

## 1. Build Setup & CMake Presets

### 1.1 Prerequisites

- **C++20 Compiler**: Apple Clang 15+, Clang 16+, or GCC 12+ (`-Wall -Wextra -Wpedantic`, `CMAKE_CXX_EXTENSIONS OFF`).
- **Build System**: CMake 3.22+ and Ninja.
- **Dependencies**: `vcpkg` with `VCPKG_ROOT` exported in your environment. Manifest dependencies in `vcpkg.json`:
  - Storage & compression: `RocksDB`, `lz4`, `zstd`, `zlib`
  - Parsing, wire & formats: `unofficial-libpg-query`, `protobuf`, `simdjson`, `asio`, `expat`, `libzip`
  - Core primitives & CLI: `xxHash`, `unordered_dense`, `re2`, `spdlog`, `fmt`, `CLI11`, `geos` (`GEOS::geos_c`)
  - Testing & benchmarking: `GTest`, `benchmark`
- **Optional E2E Tooling**: Python 3.10+ (provisioned via `bash scripts/setup-e2e-venv.sh` into `.venv/` with `psycopg`, `pytest`, `ruff`) and PostgreSQL `psql`/`pgbench` client tools (e.g., `brew install postgresql@18`).

### 1.2 CMake Presets (`CMakePresets.json`)

| Preset | Build Dir | Build Type & Flags | Test Environment & Purpose |
| :--- | :--- | :--- | :--- |
| `default` | `build/` | `RelWithDebInfo` (`ROCKSQL_BUILD_BENCHMARKS=ON`) | Primary development and full CTest runs (`CMAKE_EXPORT_COMPILE_COMMANDS=ON`). |
| `bench` | `build-bench/` | `RelWithDebInfo` + `-O3 -g -fno-omit-frame-pointer` (`ROCKSQL_BUILD_BENCHMARKS=ON`) | Dedicated local benchmarking and `sample`/`perf` CPU profiling (`rocksql_benchmarks` meta-target). |
| `debug` | `build-debug/` | `Debug` (`-O0 -g`, `ROCKSQL_BUILD_BENCHMARKS=OFF`) | Interactive debugging with all `assert()` checks active. |
| `asan-ubsan` | `build-asan/` | `RelWithDebInfo` + `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all` (`ROCKSQL_BUILD_BENCHMARKS=OFF`) | `ASAN_OPTIONS=detect_leaks=0:detect_container_overflow=0:halt_on_error=1:abort_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`. |
| `tsan` | `build-tsan/` | `RelWithDebInfo` + `-fsanitize=thread -fno-omit-frame-pointer` (`ROCKSQL_BUILD_BENCHMARKS=OFF`) | `TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1` for data-race and lock-order verification. |

```bash
# Configure and build the default preset
cmake --preset default
cmake --build build -j

# Build only the standalone server binary
cmake --build build --target rocksql-server -j

# Configure and build sanitizer presets
cmake --preset asan-ubsan && cmake --build build-asan -j
cmake --preset tsan && cmake --build build-tsan -j
```

> **Protobuf & vcpkg ASan ABI Note**: Prebuilt vcpkg `libprotobuf.a` and `librocksdb.a` are compiled without `-fsanitize=address`. Because Protobuf v36's `port_def.inc` enables `PROTOBUF_MESSAGE_GLOBALS` whenever `ABSL_HAVE_ADDRESS_SANITIZER` is active — mismatching `libprotobuf.a`'s `TcParser` table layout — `CMakeLists.txt` sets `PRIVATE PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` on `rocksql_storage` and `rocksql_sidecars`. When running `build-asan` binaries directly outside `ctest --preset asan-ubsan`, pass `ASAN_OPTIONS=detect_container_overflow=0` to avoid false container-overflow reports across the uninstrumented vcpkg STL boundary.

### 1.3 Acyclic 7-Library Static Build DAG (`CMakeLists.txt`)

Fine-grained **24-module** `#include` boundaries are enforced by `scripts/check_layer_deps.py` (`0` strongly connected components; see [Compile Firewalls](../architecture/compile-firewalls.md)), while `CMakeLists.txt` compiles the engine into **7 acyclic static libraries** aligned with test and third-party isolation boundaries:

```text
rocksql_common          (src/common/ + src/text/ + src/notify/ + src/runtime/;
                         PUBLIC: fmt, xxHash, unordered_dense; PRIVATE: spdlog, simdjson, re2, geos_c, lz4, zstd)
  └── rocksql_storage   (src/storage/ + src/txn/ + src/catalog/; PRIVATE: RocksDB, protobuf)
        ├── rocksql_sidecars  (src/sidecar/ + src/columnar/ + src/vector_index/ + src/text_index/ +
        │                      src/graph_index/ + src/spatial_index/; PRIVATE: protobuf, lz4, zstd)
        └── rocksql_core      (src/function/ + src/plan/; self-contained builtins + binder-free IR)
              ├── rocksql_execution (src/execution/; PUBLIC: rocksql_core, rocksql_sidecars)
              └── rocksql_frontend  (src/parser/ + src/binder/ + src/optimizer/; PRIVATE: libpg-query)
                    └── rocksql_server (src/ddl/ + src/server/; PRIVATE: CLI11, asio, zlib, expat, libzip)
                          └── rocksql-server (executable)
```

---

## 2. Three-Tier Testing Pyramid

All C++ GoogleTest binaries use `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST PROPERTIES LABELS ...)` for fine-grained CTest filtering and fast incremental rebuilds.

### 2.1 Test Tiers, Binaries & CTest Labels

| Tier | CMake Target | Linked Layer Boundary | CTest Labels | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1a (5 unit targets, 162 `.cpp` files)** | `rocksql_{storage_txn,execution,frontend_opt,server_wire,engine_unit}_tests` | See sub-tiers below | `unit;*` | Combined Tier-1a unit test suite (`rocksql_server_wire_tests` is the sole unit binary linking `asio`; 8 `.hpp` helpers). |
| **Tier 1a-1 (Unit)** | `rocksql_storage_txn_tests` | `rocksql_storage` only (zero frontend/exec/server) | `unit;storage_txn` | Common primitives, `CooperativeScheduler`, codecs, `SpillEngine`, `TxnWriteBuffer`, MVCC, `LockManager`, `SsiManager`, `ChangeStream`, catalog/sequence/FK/view overlays. |
| **Tier 1a-2 (Unit)** | `rocksql_execution_tests` | `rocksql_execution` only (zero frontend/server) | `unit;execution` | `DataChunk`, vectorized kernels, expression engine, SwissTable HashJoin, radix sort/agg, BKA, spillable sort/distinct, parallel execution, sidecar unit kernels. |
| **Tier 1a-3 (Unit)** | `rocksql_frontend_opt_tests` | `rocksql_frontend` + `rocksql_execution` (zero ddl/server) | `unit;frontend_opt` | Parser, binder, `FunctionRegistry`, parameter binding, equivalence classes, physical properties, `EXPLAIN`, cost/stats, window parser. |
| **Tier 1a-4 (Unit)** | `rocksql_server_wire_tests` | `rocksql_server` + `asio` (sole unit binary linking Asio) | `unit;server_wire` | CLI/logging/Flight Recorder, MDL extractor, PG v3 wire codec/extended protocol, Asio server, `ResourceScheduler`, `GlobalRuntimeConfigTest`, MVCC GC, `pg_catalog`, `RootMemoryPool`, HTAP isolation, point executor. |
| **Tier 1a-5 (Unit)** | `rocksql_engine_unit_tests` | `rocksql_server` (zero `asio`) | `unit;engine_unit` | Whitebox optimizer passes (DPhyp, RBO, constraint rewrites, extended stats, eager agg, `PartitionedTopN`, AQE, PSP, Range/AsOf join, PAX columnar manager, Time-Series/CAGG). |
| **Tier 1b (Integration)** | `rocksql_integration_tests` | `rocksql_server` | `integration` | **111** embedded `Database`/`Session` integration `.cpp` files (plus 1 `.hpp` helper `sigkill_crash_recovery_test_helpers.hpp`) covering full SQL lifecycle, concurrency, spilling, all 5 sidecars, partitioning/three-mode columnar, time-series/CAGG, KV engine, `COPY`, `LISTEN`/`NOTIFY`, `SIGKILL` crash recovery, and HTAP benchmarks. |
| **Tier 2 (SLT)** | `sqllogictest_suite` | `rocksql_server` | `slt` | **15 SQL Logic Test suites** under `tests/sqllogictest/suites/*.test`: `agg_sort_limit`, `basic_types_expr`, `joins`, `jsonb_sql_json`, `mvcc_indexes_dml`, `partitioning_columnar`, `pg_catalog`, `row_locks_for_update`, `serializable_ssi`, `session_timeouts_activity`, `spatial_geometry`, `subqueries_ctes`, `timeseries_analytics`, `transactional_ddl`, `txn_savepoint_readonly`. Running `./build/sqllogictest_suite` auto-discovers new `.test` files with zero recompile. |
| **Tier 3 (E2E)** | `e2e_pytest` | Spawns live `rocksql-server` over TCP / UDS | `e2e` | **59 pytest modules** under `tests/e2e/test_*.py` (sharing `tests/e2e/helpers.py`, incl. `test_examples_smoke.py`) exercising `psycopg` (`%t` text format), `psql`, wire framing, runnable examples, Spatial HTAP, Declarative Partitioning & Three-Mode Columnar, Time-Series & Continuous Aggregates, Low-Latency KV (TCP + UDS), `COPY`, `LISTEN`/`NOTIFY`, concurrency, spilling, and sidecar indexes. |

Shared C++ test infrastructure lives under layered `tests/common/` (compiled/included per tier boundary):
- `tests/common/test_temp_dir.hpp`: zero-`src/`-dependency `ScopedTempDir` RAII helper.
- `tests/common/test_db_fixture.hpp`: embedded `Database`/`Session` lifecycle, SQL, `EXPLAIN`, and scalar helpers (strictly free of `server/wire/` and `<asio/...>`).
- `tests/common/test_env_init.cpp`: lightweight GTest global environment registering `EnsureConstEvalRegistered()` (linked into `execution`, `frontend_opt`, `server_wire`, `engine_unit`, and `integration` binaries).
- `tests/common/catalog_test_helpers.hpp`: transactional DDL wrappers (`RunDdlTxn`, `Create*`/`Drop*`/`Alter*`) around `Catalog::*InTxn(...)`.

### 2.2 Common Test, Formatting & Static-Analysis Commands

```bash
# Run all sandbox-safe C++ unit, integration, and SLT suites (no TCP bind)
ctest --test-dir build --output-on-failure -LE e2e -j

# Run individual unit tiers
ctest --test-dir build -L storage_txn --output-on-failure -j
ctest --test-dir build -L execution --output-on-failure -j
ctest --test-dir build -L frontend_opt --output-on-failure -j
ctest --test-dir build -L server_wire --output-on-failure -j
ctest --test-dir build -L engine_unit --output-on-failure -j

# Run targeted GoogleTest filters directly
./build/rocksql_engine_unit_tests --gtest_filter='Columnar*'
./build/rocksql_integration_tests --gtest_filter='*Columnar*:*Sigkill*'

# Run ASan+UBSan and TSan suites
ctest --preset asan-ubsan -LE e2e -j
ctest --preset tsan -R "ArtifactIoGateTest|MvccPkDeltaMapTest|SidecarBinaryFrameTest|SidecarResidencyTest|SidecarSyncDriverTest|ResourceSchedulerTest|GlobalRuntimeConfigTest|PgWireTest|StreamingPortal|HnswGraphTest|Bm25SegmentTest|GraphCsrTest|SpatialIndexTest|ColumnarManagerTest|ColumnarTieredStorage|ColumnarAppendOnlyPax|PartitionLifecycle|TimeSeriesContinuousAgg" --output-on-failure -j

# Verify 24-module / 7-library DAG and compile-firewall invariants
python3 scripts/check_layer_deps.py

# Provision and run live TCP / UDS Python E2E tests (59 modules)
bash scripts/setup-e2e-venv.sh
ctest --test-dir build -L e2e --timeout 60 --output-on-failure
# Or directly:
ROCKSQL_SERVER_BIN=./build/rocksql-server .venv/bin/pytest -v tests/e2e/

# Run benchmark harness Python tests (pyproject.toml sets pythonpath = ["."])
.venv/bin/pytest benchmarks/tests/ -v

# Lint & format-check Python sources
.venv/bin/ruff check tests/e2e scripts examples benchmarks
.venv/bin/ruff format --check tests/e2e scripts examples benchmarks

# Format or check all C++20 files via CMake (`.clang-format`, Google C++20, 80 cols)
cmake --build build --target format
cmake --build build --target format-check

# Run parallel C++20 static analysis via CMake (`.clang-tidy` + `build/compile_commands.json`)
# Automatically generates protobuf headers (`rocksql_protos`) first; pass
# `-DROCKSQL_CLANG_TIDY_WERROR=ON` (as in CI) to fail on any warning.
cmake --build build --target tidy

# Optional compile-time clang-tidy integration (OFF by default)
cmake --preset default -DROCKSQL_ENABLE_CLANG_TIDY=ON

# IDE language server (`.clangd` auto-loads `build/compile_commands.json` & `.clang-tidy`)
clangd --check=src/plan/physical_plan.cpp
```

---

## 3. Real `SIGKILL` Crash-Recovery Harness

The `SigkillCrashRecoveryTest` suite is split across `tests/integration/sigkill_crash_recovery_test.cpp` (core WAL, DDL, sequence, spill, KV), `tests/integration/sigkill_columnar_toast_recovery_test.cpp` (PAX columnar, TOAST, CAGG), and `tests/integration/sigkill_sidecar_recovery_test.cpp` (vector, text, graph, spatial), sharing `tests/integration/sigkill_crash_recovery_test_helpers.hpp`. It spawns real OS child processes via `fork()` + async-signal-safe `execve()` (self-re-executing `rocksql_integration_tests` with `ROCKSQL_SIGKILL_CHILD=1`), communicates committed sequence markers over an inherited POSIX `pipe()`, delivers real `SIGKILL` (`kill(pid, SIGKILL)` or `raise(SIGKILL)`), reaps via `waitpid()`, reopens the temporary data directory, and verifies 100% durability and consistency.

**Why `fork()` + `execve()` instead of bare `fork()`**: `rocksql_integration_tests` runs many suites in a single process, so RocksDB's global `Env::Default()` thread pool is already live. Self-re-exec gives each crashed child a clean process image with zero inherited mutex or thread-pool state.

| # | Test Scenario (`SigkillCrashRecoveryTest.*`) | Verified Recovery Invariant |
| :---: | :--- | :--- |
| 1 | `SigkillMidGroupCommitSyncWalDurabilityAndAtomicity` | 8 concurrent `sync_wal=true` balance-transfer writers killed mid-flight: 100% acknowledged commit durability, exact balance conservation, 1:1 PK/secondary-index parity. |
| 2 | `SigkillMidLargeTxnChunkedPreWriteAndDoubleCrashIdempotentRecovery` | Multi-chunk DML pre-write killed at Chunk 2, then killed a second time at recovery Chunk 1: 100% idempotent rollback to pre-crash state and zero residual `pending_large_txn:*` keys. |
| 3 | `SigkillMidTransactionalDdlAndO1TruncateConsistency` | Transactional `CREATE TABLE`/`INDEX`, O(1) `TRUNCATE`, `ALTER ADD COLUMN` + `UPDATE`, and `DROP TABLE` killed mid-stream: exact cross-CF parity (`cf_meta`, `cf_data`, `cf_index`, `gc_drop:*`) and clean `VACUUM`. |
| 4 | `SigkillMismatchedFullHistoryTsLowHarmonizesAllThreeUdtCfs` | Advances `full_history_ts_low` on `cf_data` strictly ahead of `cf_index`/`cf_meta`/`meta:last_commit_ts` then `SIGKILL`: `RocksEngine::Open()` harmonizes all 3 UDT CFs and `CurrentTimestamp() >= target_ts`. |
| 5 | `SigkillMidSequenceLeaseRolloverPreservesStrictMonotonicity` | User `SEQUENCE` (`256`-step lease) and keyless `_rowid` (`1,024`-step lease) rollover killed mid-stream: strict post-restart monotonicity, zero duplicate IDs. |
| 6 | `SigkillOrphanedSpillFilesCleanedUpOnReopen` | Spills `>= 2` `.spill` files under an active uncommitted txn before `SIGKILL`: verifies files persist immediately after crash and are 100% swept on `Database::Open()`. |
| 7 | `SigkillMidColumnarWritesAndFlushZeroWalRecovery` | Concurrent `sync_wal=true` OLTP writes + `VACUUM` flushes on a PAX columnar table killed mid-flight: zero data loss, zero `.tmp` leftovers, Zero-WAL tail replay, bit-for-bit RowStore vs. `ColumnarScan` parity, `state = READY`, `lag_ts = 0`. |

```bash
./build/rocksql_integration_tests --gtest_filter='SigkillCrashRecoveryTest.*'
```

---

## 4. Wide-Table HTAP & Columnar CTest Regression Gate

`tests/integration/htap_columnar_benchmark_test.cpp` serves as a fast, always-in-`ctest` regression gate complementing the formal 3-layer benchmark suite ([Benchmarking Architecture](./benchmarking.md)).

It constructs a 50-column table (`4` narrow typed columns + `46` wide `TEXT` columns, `20,480` rows = `5` × `4,096`-row ZSTD PAX RowGroups, ~50 MiB RowStore footprint), flushes both PAX segments and RocksDB `cf_data` SSTs, compares `ColumnarScan` (`enable_columnar_scan = on`) against RowStore `SeqScan` (`enable_columnar_scan = off`), runs concurrent `sync_wal = true` OLTP point reads/writes alongside continuous wide-table AP aggregations through `CooperativeScheduler`, and asserts zero resident memory or `COLUMNAR_CACHE` leaks on teardown.

```bash
./build/rocksql_integration_tests \
  --gtest_filter='HtapColumnarBenchmarkTest.*:HtapP99IsolationTest.*'
```

Automated gates enforced on every `RelWithDebInfo` run:
- **Selective wide-table AP** (`WHERE grp BETWEEN 8 AND 15`, ZoneMap + 46-column skipping): `> 5x` I/O reduction, `> 2.0x` speedup (`> 1.5x` under sanitizers), bit-for-bit result parity.
- **Full-table narrow projection AP** (0 RowGroups pruned): `> 5x` I/O reduction, `> 1.5x` speedup (`> 1.2x` under sanitizers), bit-for-bit result parity.
- **Concurrent `sync_wal = true` OLTP P99 latency under continuous AP load**: `< 500 ms` (`< 2000 ms` under sanitizers), zero errors, and `QueryCurrentBytes() == ColumnarCacheBytes() == TotalTrackedBytes() == 0` on teardown.
