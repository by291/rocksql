# Development, Building, Testing & Benchmarking

This guide covers building RockSQL across standard and sanitizer presets, running its three-tier test suite, executing `SIGKILL` crash-recovery and HTAP columnar benchmarks, and verifying architectural compile-firewall invariants.

---

## 1. Prerequisites

- **Compiler**: C++20 compiler (Apple Clang 15+ / Clang 16+ / GCC 12+)
- **Build tools**: CMake 3.22+, Ninja
- **Package manager**: `vcpkg` with `VCPKG_ROOT` exported in your environment (dependencies declared in [`vcpkg.json`](../vcpkg.json))
- **E2E tests (optional)**: Python 3.10+ (provisioned into `.venv/` via `bash scripts/setup-e2e-venv.sh`) and PostgreSQL `psql` client (e.g., `brew install postgresql@18`)

---

## 2. CMake Build Presets

RockSQL ships four CMake presets in [`CMakePresets.json`](../CMakePresets.json):

| Preset | Build Directory | Build Type | Purpose |
| :--- | :--- | :--- | :--- |
| `default` | `build/` | `RelWithDebInfo` | Primary development, benchmarks, and full testing |
| `debug` | `build-debug/` | `Debug` (`-O0 -g`) | Interactive debugging with assertions enabled |
| `asan-ubsan` | `build-asan/` | `RelWithDebInfo` + `-fsanitize=address,undefined` | Memory safety & undefined behavior verification |
| `tsan` | `build-tsan/` | `RelWithDebInfo` + `-fsanitize=thread` | Data-race & lock-ordering verification |

### Configure & Build

```bash
# Default RelWithDebInfo build
cmake --preset default
cmake --build build -j

# Build only the server executable
cmake --build build --target rocksql-server -j

# ASan + UBSan build
cmake --preset asan-ubsan
cmake --build build-asan -j

# TSan build
cmake --preset tsan
cmake --build build-tsan -j
```

> **Note on ASan with prebuilt vcpkg `libprotobuf.a` / `librocksdb.a`**: `CMakeLists.txt` defines `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` on `rocksql_catalog` and `rocksql_columnar` to keep Protobuf `TcParser` ABI-compatible with non-instrumented vcpkg libraries. When invoking `build-asan` binaries directly outside `ctest --preset asan-ubsan`, pass `ASAN_OPTIONS=detect_container_overflow=0` to avoid false container-overflow positives at the uninstrumented vcpkg ABI boundary.

---

## 3. Three-Tier Testing Architecture

RockSQL organizes tests into three cleanly layered tiers with CTest labels so fast subsystem verification never rebuilds unrelated layers:

| Tier | CMake Target(s) | CTest Labels | Scope |
| :--- | :--- | :--- | :--- |
| **Tier 1a (Unit)** | `rocksql_storage_txn_tests` (`rocksql_catalog` only)<br>`rocksql_execution_tests` (`rocksql_execution` only)<br>`rocksql_frontend_opt_tests` (`rocksql_optimizer` + `rocksql_execution`)<br>`rocksql_server_wire_tests` (`rocksql_server` + `asio`)<br>`rocksql_engine_unit_tests` (`rocksql_server`, no `asio`) | `unit`, plus:<br>`storage_txn`<br>`execution`<br>`frontend_opt`<br>`server_wire`<br>`engine_unit` | 89 whitebox subsystem unit test files |
| **Tier 1b (Integration)** | `rocksql_integration_tests` | `integration` | 72 embedded `Database`/`Session` end-to-end test files (incl. `SIGKILL` crash recovery & HTAP benchmarks) |
| **Tier 2 (SLT)** | `sqllogictest_suite` | `slt` | 11 auto-discovered SQL Logic Test suites under `tests/sqllogictest/suites/*.test` (zero-rebuild when running `./build/sqllogictest_suite` directly) |
| **Tier 3 (E2E)** | `e2e_pytest` | `e2e` | 47 live TCP `rocksql-server` pytest modules (`tests/e2e/`) exercising `psycopg3`, `psql`, and raw PG v3 wire framing |

### Common Test Commands

```bash
# Run all sandbox-safe C++ unit, integration, and SQL Logic Test suites (1,123 tests)
ctest --test-dir build --output-on-failure -LE e2e -j

# Run a single unit tier
ctest --test-dir build -L storage_txn --output-on-failure
ctest --test-dir build -L execution --output-on-failure
ctest --test-dir build -L frontend_opt --output-on-failure

# Run filtered tests by GoogleTest pattern
./build/rocksql_engine_unit_tests --gtest_filter='Columnar*'
./build/rocksql_integration_tests --gtest_filter='*Columnar*:*Sigkill*'

# Run ASan + UBSan test preset
ctest --preset asan-ubsan -LE e2e -j

# Run TSan test preset
ctest --preset tsan -LE e2e -j

# Provision and run live TCP E2E tests (104 tests)
bash scripts/setup-e2e-venv.sh
.venv/bin/pytest tests/e2e/ -v
# or via CTest:
ctest --test-dir build -L e2e --timeout 60 --output-on-failure
```

---

## 4. Crash-Recovery (`SIGKILL`) & HTAP Benchmarks

### Real `SIGKILL` Crash-Recovery Suite
Forks real child processes running active OLTP, DDL, large-transaction chunked pre-write, deferred drops, and PAX columnar replica workloads, kills them mid-flight with `SIGKILL`, reopens the data directory, and verifies 100% transactional and columnar parity:

```bash
./build/rocksql_integration_tests --gtest_filter='SigkillCrashRecoveryTest.*'
```

### HTAP Columnar & P99 Isolation Benchmarks
Measures 50-column wide-table selective and narrow analytical speedups on PAX columnar replicas vs. RocksDB row scans, plus concurrent OLTP `sync_wal=true` P99 tail latency under continuous OLAP scan load:

```bash
./build/rocksql_integration_tests --gtest_filter='HtapColumnarBenchmarkTest.*:HtapP99IsolationTest.*'
```

Representative verified measurements (`RelWithDebInfo`, Apple Silicon, 50-column wide table):
- **Selective analytical scan (ZoneMap + Late Materialization)**: **~34.9x speedup**, **~11,648x I/O reduction**
- **Full-table narrow projection scan**: **~27.2x speedup**, **~2,949x I/O reduction**
- **Concurrent OLTP (`sync_wal=true`) P99 latency under OLAP pressure**: **~8.08 ms** with `0` memory leaks

---

## 5. Architectural & Style Verification

Before committing changes, verify that every compile-firewall invariant, header fan-in ceiling, and module DAG check passes cleanly:

```bash
# Enforce 15-library acyclic DAG (0 SCCs) and all compile-firewall rules
python3 scripts/check_layer_deps.py

# Lint and format-check Python E2E tests
.venv/bin/ruff check tests/e2e && .venv/bin/ruff format --check tests/e2e
```
