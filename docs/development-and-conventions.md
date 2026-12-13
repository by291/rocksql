# Development, Testing, Lock Hierarchy & Engineering Conventions

This guide is the contributor reference for building RockSQL, running its three-tier test and crash-recovery harnesses, reproducing HTAP columnar benchmarks, respecting the global engine lock hierarchy and C++20 runtime invariants, enforcing compile-firewall boundaries, and extending the engine cleanly.

Related documentation:
- [Architecture Overview](./architecture.md)
- [Storage Engine](./storage-engine.md)
- [Columnar Engine](./columnar-engine.md)
- [Transactions & Concurrency](./transactions-and-concurrency.md)
- [Execution Engine](./execution-engine.md)
- [HTAP Governance & Scheduling](./htap-governance-and-scheduling.md)
- [SQL Reference](./sql-reference.md)
- [Operations & Observability](./operations-and-observability.md)
- [Benchmarking & Profiling](./benchmarking-and-profiling.md)

---

## 1. Build Setup & CMake Presets

### 1.1 Prerequisites

- **C++20 Compiler**: Apple Clang 15+, Clang 16+, or GCC 12+ (`-Wall -Wextra -Wpedantic`, `CMAKE_CXX_EXTENSIONS OFF`).
- **Build System**: CMake 3.22+ and Ninja.
- **Dependencies**: `vcpkg` with `VCPKG_ROOT` exported in your environment (manifest dependencies in `vcpkg.json`: `RocksDB`, `lz4`, `zstd`, `simdjson`, `xxHash`, `unordered_dense`, `re2`, `unofficial-libpg-query`, `protobuf`, `spdlog`, `fmt`, `CLI11`, `asio`, `GTest`, `benchmark`).
- **Optional E2E Tooling**: Python 3.10+ (provisioned via `bash scripts/setup-e2e-venv.sh` into `.venv/` with `psycopg`, `pytest`, `ruff`) and PostgreSQL `psql` client (e.g., `brew install postgresql@18`).

### 1.2 CMake Presets (`CMakePresets.json`)

| Preset | Build Dir | Build Type & Flags | Test Environment & Purpose |
| :--- | :--- | :--- | :--- |
| `default` | `build/` | `RelWithDebInfo` (`ROCKSQL_BUILD_BENCHMARKS=ON`) | Primary development and full CTest runs (`CMAKE_EXPORT_COMPILE_COMMANDS=ON`). |
| `bench` | `build-bench/` | `RelWithDebInfo` + `-O3 -g -fno-omit-frame-pointer` (`ROCKSQL_BUILD_BENCHMARKS=ON`) | Dedicated local benchmarking and `sample`/`perf` CPU profiling (`rocksql_benchmarks` meta-target). |
| `debug` | `build-debug/` | `Debug` (`-O0 -g`, `ROCKSQL_BUILD_BENCHMARKS=OFF`) | Interactive debugging with all `assert()` checks active. |
| `asan-ubsan` | `build-asan/` | `RelWithDebInfo` + `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all` (`ROCKSQL_BUILD_BENCHMARKS=OFF`) | `ASAN_OPTIONS=detect_leaks=0:detect_container_overflow=0:halt_on_error=1:abort_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`. |
| `tsan` | `build-tsan/` | `RelWithDebInfo` + `-fsanitize=thread -fno-omit-frame-pointer` (`ROCKSQL_BUILD_BENCHMARKS=OFF`) | `TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1` for data-race & lock-order verification. |

```bash
# Configure & build default preset
cmake --preset default
cmake --build build -j

# Build only the server binary
cmake --build build --target rocksql-server -j

# Configure & build sanitizer presets
cmake --preset asan-ubsan && cmake --build build-asan -j
cmake --preset tsan && cmake --build build-tsan -j
```

> **Protobuf & vcpkg ASan ABI Note**: Prebuilt vcpkg `libprotobuf.a` and `librocksdb.a` are compiled without `-fsanitize=address`. Because Protobuf v36's `port_def.inc` enables `PROTOBUF_MESSAGE_GLOBALS` whenever `ABSL_HAVE_ADDRESS_SANITIZER` is active — mismatching `libprotobuf.a`'s `TcParser` table layout — `CMakeLists.txt` sets `PRIVATE PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` on `rocksql_catalog` and `rocksql_columnar`. When running `build-asan` binaries directly outside `ctest --preset asan-ubsan`, pass `ASAN_OPTIONS=detect_container_overflow=0` to avoid false container-overflow reports across the uninstrumented vcpkg STL boundary.

### 1.3 Acyclic 13-Library Static Build DAG (`CMakeLists.txt`)

Every engine module compiles into a strictly acyclic static library (0 strongly connected components):

```text
rocksql_common          (PUBLIC: fmt, spdlog, xxHash, unordered_dense; PRIVATE: simdjson, re2, lz4, zstd)
  ├── rocksql_parser    (PRIVATE: libpg-query)
  └── rocksql_storage   (PRIVATE: RocksDB)
        └── rocksql_txn
              └── rocksql_catalog (PRIVATE: protobuf)
                    ├── rocksql_columnar (PRIVATE: protobuf, lz4, zstd)
                    └── rocksql_function (self-contained metadata, binders & kernels)
                          ├── rocksql_plan (pure binder-free IR)
                          │     └── rocksql_execution (+ rocksql_columnar)
                          └── rocksql_binder (+ rocksql_parser)
                                └── rocksql_optimizer (+ rocksql_plan)
                                      └── rocksql_ddl (+ rocksql_execution)
                                            └── rocksql_server (PRIVATE: CLI11, asio)
                                                  └── rocksql-server (executable)
```

---

## 2. Three-Tier Testing Guide

All C++ GoogleTest binaries use `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST PROPERTIES LABELS ...)` for fine-grained CTest filtering and fast incremental rebuilds.

### 2.1 Test Tiers, Binaries & CTest Labels

| Tier | CMake Target | Linked Layer Boundary | CTest Labels | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1a-1 (Unit)** | `rocksql_storage_txn_tests` | `rocksql_catalog` only (zero parser/exec/server) | `unit;storage_txn` | Common primitives, `CooperativeScheduler`, codecs, `SpillEngine`, `TxnWriteBuffer`, MVCC, `LockManager`, `SsiManager`, `ChangeStream`, catalog/sequence/FK/view overlays. |
| **Tier 1a-2 (Unit)** | `rocksql_execution_tests` | `rocksql_execution` only (zero binder/optimizer/server) | `unit;execution` | `DataChunk`, vectorized kernels, expression engine, SwissTable HashJoin, radix sort/agg, BKA, spillable sort/distinct, parallel execution. |
| **Tier 1a-3 (Unit)** | `rocksql_frontend_opt_tests` | `rocksql_optimizer` + `rocksql_execution` (zero ddl/server) | `unit;frontend_opt` | Parser, binder, `FunctionRegistry`, parameter binding, equivalence classes, physical properties, `EXPLAIN`, cost/stats, window parser. |
| **Tier 1a-4 (Unit)** | `rocksql_server_wire_tests` | `rocksql_server` + `asio` (sole unit binary linking Asio) | `unit;server_wire` | CLI/logging, MDL extractor, PG v3 wire codec/extended protocol, Asio server, `ResourceScheduler`, MVCC GC, `pg_catalog`, `RootMemoryPool`, HTAP isolation, point executor. |
| **Tier 1a-5 (Unit)** | `rocksql_engine_unit_tests` | `rocksql_server` (zero `asio`) | `unit;engine_unit` | Whitebox optimizer passes (DPhyp, RBO, constraint rewrites, extended stats, eager agg, PartitionedTopN, AQE, PSP, Range/AsOf join, PAX columnar manager). |
| **Tier 1b (Integration)** | `rocksql_integration_tests` | `rocksql_server` | `integration` | 72 embedded `Database`/`Session` integration files covering full SQL lifecycle, concurrency, spilling, columnar replicas, `SIGKILL` crash recovery, and HTAP benchmarks. |
| **Tier 2 (SLT)** | `sqllogictest_suite` | `rocksql_server` | `slt` | **11 SQL Logic Test suites** under `tests/sqllogictest/suites/*.test`: `agg_sort_limit`, `basic_types_expr`, `joins`, `mvcc_indexes_dml`, `pg_catalog`, `row_locks_for_update`, `serializable_ssi`, `session_timeouts_activity`, `subqueries_ctes`, `transactional_ddl`, `txn_savepoint_readonly`. Running `./build/sqllogictest_suite` directly auto-discovers new `.test` files with zero recompile. |
| **Tier 3 (E2E)** | `e2e_pytest` | Spawns live `rocksql-server` over TCP | `e2e` | **47 pytest modules / 104 tests** under `tests/e2e/` exercising `psycopg` (psycopg3 with `%t` text format), `psql`, wire framing, concurrency, spilling, and columnar replicas. |

### 2.2 Common Test Commands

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
ctest --preset tsan -LE e2e -j

# Provision and run live TCP Python E2E tests (47 modules / 104 tests)
bash scripts/setup-e2e-venv.sh
ctest --test-dir build -L e2e --timeout 60 --output-on-failure
# Or directly:
ROCKSQL_SERVER_BIN=./build/rocksql-server .venv/bin/pytest -v tests/e2e/

# Lint & format-check E2E tests
.venv/bin/ruff check tests/e2e && .venv/bin/ruff format --check tests/e2e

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

### 2.3 GitHub Actions CI (`.github/workflows/ci.yml`)

`.github/workflows/ci.yml` runs on `push` to `main`, all `pull_request`s (with PR concurrency auto-canceling superseded runs), and manual `workflow_dispatch`, using 3-tier caching (`vcpkg` binary cache via `files` + `actions/cache@v4`, per-platform `ccache`, and `pip` wheel cache) and a two-stage job-level fan-out DAG:

- **Stage 1 (parallel on trigger)**:
  1. `firewall` (`ubuntu-26.04`): runs `python3 scripts/check_layer_deps.py`.
  2. `format` (`macos-26`): runs `clang-format --dry-run --Werror` across `src/`, `tests/`, and `benchmarks/`.
  3. `build` (`ubuntu-26.04` default GCC and `macos-26` default Apple Clang in parallel): restores `vcpkg` binary cache, immediately saves it after CMake configure (`if: always()`), builds `all` + `rocksql_benchmarks` with `ccache`, and uploads lean per-suite artifacts (`unit-core`, `unit-engine`, `integration`, `slt`, `server`).
- **Stage 2 (parallel fan-out after `build` across `tidy` + 6 dedicated test runners per OS; each test runner executes serially with zero cross-test CPU contention)**:
  1. `tidy` (`macos-26`): restores the warm macOS `vcpkg` binary cache populated by `build` (zero duplicate vcpkg builds), generates protobuf headers via `rocksql_protos`, and runs `cmake --build build --target tidy` with `-DROCKSQL_CLANG_TIDY_WERROR=ON`.
  2. `test-unit`: 2 balanced shards (`core`: `storage_txn` + `execution` + `frontend_opt`; `engine`: `server_wire` + `engine_unit`).
  3. `test-integration`: 2 GoogleTest shards (`GTEST_TOTAL_SHARDS=2`).
  4. `test-slt`: `sqllogictest_suite`.
  5. `test-e2e`: `rocksql-server` + `psql` + `pytest -v tests/e2e/`.

---

## 3. `SIGKILL` Crash-Recovery Harness & HTAP Benchmarks

### 3.1 Real `SIGKILL` Crash-Recovery Suite

`tests/integration/sigkill_crash_recovery_test.cpp` spawns real OS child processes via `fork()` + async-signal-safe `execve()` (self-re-executing `rocksql_integration_tests` with `ROCKSQL_SIGKILL_CHILD=1`), communicates committed sequence markers over an inherited POSIX `pipe()`, delivers real `SIGKILL` (`kill(pid, SIGKILL)` or `raise(SIGKILL)`), reaps via `waitpid()`, reopens the temporary data directory, and verifies 100% durability and consistency.

**Why `fork()` + `execve()` instead of bare `fork()`**: `rocksql_integration_tests` runs many suites in one process, so RocksDB's global `Env::Default()` thread pool is already live; self-re-exec gives each crashed child a clean process image with zero inherited mutex/thread-pool state.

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

### 3.2 Wide-Table HTAP & Columnar Benchmark Guide

`tests/integration/htap_columnar_benchmark_test.cpp` constructs a 50-column table (`4` narrow typed columns + `46` wide `TEXT` columns, `20,480` rows = `5` × `4,096`-row ZSTD PAX RowGroups, ~50 MiB RowStore footprint), flushes both PAX segments and RocksDB `cf_data` SSTs, compares `ColumnarScan` (`enable_columnar_scan = on`) against RowStore `SeqScan` (`enable_columnar_scan = off`), runs concurrent `sync_wal = true` OLTP point reads/writes alongside continuous wide-table AP aggregations through `CooperativeScheduler`, and verifies `0` resident memory or `COLUMNAR_CACHE` leaks on teardown.

```bash
./build/rocksql_integration_tests \
  --gtest_filter='HtapColumnarBenchmarkTest.*:HtapP99IsolationTest.*'
```

Automated gates enforced by the test (`RelWithDebInfo`):
- Selective wide-table AP (`WHERE grp BETWEEN 8 AND 15`, ZoneMap + 46-column skipping): `> 5x` I/O reduction, `> 2.0x` speedup (`> 1.5x` under sanitizers), bit-for-bit result parity.
- Full-table narrow projection AP (0 RowGroups pruned): `> 5x` I/O reduction, `> 1.5x` speedup (`> 1.2x` under sanitizers), bit-for-bit result parity.
- Concurrent `sync_wal = true` OLTP P99 latency under continuous AP load: `< 500 ms` (`< 2000 ms` under sanitizers), zero errors, and `QueryCurrentBytes() == ColumnarCacheBytes() == TotalTrackedBytes() == 0` on teardown.

Representative verified measurements (`RelWithDebInfo`, Apple Silicon):
- **Selective wide-table AP (ZoneMap + Late Materialization)**: **~34.9x speedup**, **~11,648x I/O reduction**
- **Full-table narrow projection AP**: **~27.2x speedup**, **~2,949x I/O reduction**
- **Concurrent OLTP (`sync_wal = true`) P99 latency under OLAP pressure**: **~8.08 ms**, `0` memory leaks

#### Formal Three-Layer Benchmark Framework (`benchmarks/bench.py`)

While the GTest suites above remain fast `ctest` regression gates, longitudinal performance measurement, noise-aware commit diffs, and hotspot profiling live in the dedicated 3-layer benchmark framework (`benchmarks/`), built with the `bench` preset (`build-bench/`, `-O3 -g -fno-omit-frame-pointer`) and excluded from `ctest` and sanitizer presets:

- **Layer 1 (Micro)**: `rocksql_bench_storage_runtime`, `rocksql_bench_columnar_exec`, and `rocksql_bench_txn_engine` (Google Benchmark, DAG-layered).
- **Layer 2 (Macro)**: `rocksql_bench_macro` (embedded OLTP, zero-recompile external `.sql` OLAP with Row vs. Columnar parity checks, spill, and HTAP isolation).
- **Layer 3 (Wire)**: Managed `rocksql-server` + `pgbench` + `psycopg3` streaming over loopback TCP & Unix Domain Sockets (`c4`/`c16`/`c32`), plus native `bench.py profile wire` reactor/worker attribution.

See [Benchmarking & Profiling Architecture](./benchmarking-and-profiling.md) for the full design reference (JSON Schema v1, safety guardrails, comparison rules, and profiling internals) and [benchmarks/README.md](../benchmarks/README.md) for day-to-day CLI recipes.

---

## 4. Global Engine Lock Hierarchy DAG

Every mutex in RockSQL belongs to a strict global partial order (zero cycles under TSan and production concurrency). **Never invert any edge in this DAG.**

```mermaid
flowchart TD
    L_MDL["LockManager MDL/Row<br/>L0: wfg_mu -> L1: txn_shards[0..63] asc -> L2: key_shards[0..63] asc"]
    C_SNAP["CatalogStore::snapshot_stripes_[0..63] (64x alignas(128) shared_mutex)<br/>(disjoint leaves: ryow_cache_mu_, replica_id_mu_, oldest_active_read_ts_mu_)"]
    T_Q["TxnManager::commit_queue_mu_"]
    T_LEAD["[TxnManager Stage 1 Active Leader Role]"]
    T_WAL["TxnManager::wal_sync_mu_"]
    T_PUB["TxnManager::publish_mu_"]
    SSI_G["SsiManager::graph_mu (SSI-L0 shared_mutex)"]
    SSI_S["SsiManager::table_shards[0..63].mu (SSI-L1 asc)"]
    SSI_T["SsiTxn::touched_tables_mu (SSI-L2 leaf)"]
    ACT["ActiveTxnRegistry::Shard[0..63].mu (leaf)"]
    CS["ChangeStream::State::mu (leaf)"]
    WM["CommitWatermarkTracker::mu_ (leaf)"]
    SCHED["CooperativeScheduler::mu_ (strict leaf; never nests threads_mu_)"]
    MEM["OperatorMemoryPool::op_mu_ -> QueryMemoryPool::reparent_mu_ -> RootMemoryPool::oltp_reserve_mu_ / elastic_mu_ (leaves)"]

    L_MDL --> C_SNAP
    C_SNAP --> T_Q
    T_Q --> T_LEAD
    T_LEAD --> T_WAL
    T_WAL --> T_PUB
    T_PUB --> SSI_G
    T_PUB --> CS
    T_PUB --> WM
    SSI_G --> SSI_S
    SSI_S --> SSI_T
    SSI_G --> ACT
    T_Q -.-> WM
    L_MDL -.-> SCHED
    SSI_G -.-> SCHED
    T_PUB -.-> MEM
```

### Critical Cross-Subsystem Locking Rules

1. **`LockManager` internal 3-level DAG (`src/txn/lock_manager.hpp`)**:
   - Strictly `wfg_mu` (L0) -> `txn_shards[0..63].mu` (L1, ascending index) -> `key_shards[0..63].mu` (L2, ascending index).
   - Weak `RELATION` locks (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) and table data-lock intents use PostgreSQL-style `FastPathStrongRelationLocks` (`1024` atomic buckets, `16` per-txn slots) under `TxnShard::mu` (L1) only with zero `KeyShard::mu` contention.
   - `strong_lock_counts_[b]` decrements and `cv.notify_all()` wakeups always run *after* releasing all `LockManager` mutexes.
2. **`SsiManager` internal 3-level DAG (`src/txn/ssi_manager.hpp`)**:
   - Strictly `graph_mu` (`std::shared_mutex`, SSI-L0) -> `table_shards[0..63].mu` (SSI-L1, sorted & deduplicated ascending) -> `SsiTxn::touched_tables_mu` (SSI-L2 leaf).
   - `RegisterTxnWithSnapshot` holds `unique_lock(graph_mu)` while sampling `ActiveTxnRegistry` (establishing `SsiManager::graph_mu -> ActiveTxnRegistry::Shard::mu`).
3. **`TxnManager` 3-stage pipelined commit DAG (`src/txn/txn_manager.hpp`)**:
   - Strictly `commit_queue_mu_` -> `[Stage 1 Leader Role]` -> `wal_sync_mu_` -> `publish_mu_` -> `{SsiManager::graph_mu, ChangeStream::State::mu, TableWriteTsTracker, CommitWatermarkTracker::mu_}`.
   - `commit_queue_mu_` is never held across MVCC validation, SSI calls, `CommitRequest::mu`, or RocksDB I/O.
   - Post-commit callbacks (`PostCommitMutationCallback`, `PostCommitColumnarDdlCallback`) execute strictly *after* `ReleaseOrHandoffLeader()`.
4. **`CatalogStore` leaf locks (`src/catalog/catalog_store.hpp`)**:
   - `snapshot_stripes_[0..63]`, `ryow_cache_mu_`, `replica_id_mu_`, and `oldest_active_read_ts_mu_` are never nested with each other (writers lock `snapshot_stripes_` in ascending `0..63` order). `oldest_active_read_ts_fn_` is copied and invoked strictly outside `oldest_active_read_ts_mu_`.
   - `pg_locks` snapshots `LockManager` and `SsiManager` independently so their mutexes are never nested with each other or with `Catalog`.
5. **Leaf schedulers, callbacks, and blocking waits**:
   - `CooperativeScheduler::mu_` is a strict leaf mutex: while holding `mu_`, never run user tasks, destroy user captures, spawn/join `std::thread`, or lock `threads_mu_`. `OnExitBlocking` is strictly non-blocking so waking threads never park on `resume_cv_` while holding an external wait mutex.
   - `ScopedWaitCancelCallback` (`SessionActivity::SetWaitCancelCallback`) MUST be registered strictly outside `LockManager`/`SsiManager` mutexes, and `RequestCancel()`/`RequestTerminate()` always invoke `wait_cancel_cb_` and `on_terminate_` strictly outside `SessionActivity::mu_`.
   - `OperatorMemoryPool::op_mu_` -> `QueryMemoryPool::reparent_mu_` (`shared_lock`) -> `RootMemoryPool::oltp_reserve_mu_` / `elastic_mu_` are strict leaves.

---

## 5. Core C++20 & Runtime Engineering Invariants

1. **`OperatorMemoryPool` Member Declaration Order (CRITICAL)**:
   `OperatorMemoryPool` is non-copyable and non-movable so child containers (`TupleDataCollection`, `TrackedByteBuffer`, `TrackedReservation`, `WindowPartitionStore`, spill sets) safely retain raw `OperatorMemoryPool*` pointers. **Always declare `OperatorMemoryPool` BEFORE every container or buffer that references it** in any state struct/class so C++ reverse-order destruction releases tracked bytes while the pool is still alive.
2. **Zero-Exception Module Boundaries (`Status` / `Result<T>`)**:
   Engine modules never throw C++ exceptions across boundaries. Every fallible function returns `[[nodiscard]] Status` or `[[nodiscard]] Result<T>` carrying a standard `SqlState` (`src/common/base/status.hpp`). `Status::Error` guards against accidental `SqlState::OK`; third-party exceptions (`CLI11`, `std::bad_alloc`) are caught at narrow boundary wrappers.
3. **Zero Session/Query `thread_local` Globals**:
   All session context (`Transaction*`, `search_path`, `timezone_spec`, `ExecContext`, `CatalogView`) is passed explicitly — never via `thread_local` RAII guards — so queries migrate cleanly across `CooperativeScheduler` threads and parallel workers. `thread_local` is strictly confined by `check_layer_deps.py` to 6 mechanical files: `common/blocking_wait_scope.cpp`, `common/cooperative_scheduler.cpp`, `common/logging.cpp`, `common/types/jsonb_codec.cpp`, `function/builtins/bytea_uuid.cpp`, and `function/builtins/math.cpp`.
4. **Zero RTTI `dynamic_cast<...>`**:
   `dynamic_cast` is forbidden across `src/`. Use explicit `kind` enum switches (`PhysicalPlanKind`, `PhysicalExprKind`, `ExtraTypeInfoKind`), virtual hooks, or CRTP (`ParallelSinkBase<Derived, SinkKind>`).
5. **Strict Third-Party Pimpl Isolation & Pure Logical IR**:
   - `<rocksdb/...>` is confined strictly to `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and test-only `storage/rocks_engine_test_access.hpp` (`<= 2.5%` `.cpp` fan-in; zero `src/execution/` includes of `storage/rocks_engine.hpp`).
   - `.pb.h` / `<google/protobuf/...>` is confined strictly to `catalog/catalog_codec.cpp`, `columnar/pax_encoder.cpp`, and `columnar/columnar_manifest.cpp`.
   - `<asio/...>` is confined strictly to 5 async wire files under `src/server/wire/` (`pg_wire_async.hpp`, `pg_wire.cpp`, `pg_connection.{hpp,cpp}`, `pg_server.cpp`).
   - `src/ddl/` and `src/execution/` must never invoke raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite` (all spill I/O routes through `SpillEngine`).
   - `src/columnar/` has zero upward includes into `parser`/`binder`/`function`/`plan`/`optimizer`/`execution`/`ddl`/`server`, `<rocksdb/...>`, or `<asio/...>`; `seq_scan.cpp` has zero direct `KeyCodec::Decode*`/`RowCodec::Decode*` calls (delegates to `TableScanSession`).
   - `nlohmann-json` is completely removed (use `simdjson` / Protobuf).
6. **ISO C++20 `-Wpedantic` 128-bit Integers**:
   Always use `rocksql::Int128` and `rocksql::UInt128` (`__extension__` typedefs in `src/common/types/type.hpp`), never bare `__int128`.
7. **Hash Containers (`ankerl::unordered_dense`)**:
   Prefer `ankerl::unordered_dense::{map,set}` with transparent hash/equality (`is_transparent`, `is_avalanching`) for hot lookup tables. Because `unordered_dense` is flat/vector-backed, store `std::unique_ptr<T>` values whenever callers require pointer stability across rehashes (as in `SsiManager::State::active_txns`).
8. **Automated Compile-Firewall Verification (`scripts/check_layer_deps.py`)**:
   Run before every commit:
   ```bash
   python3 scripts/check_layer_deps.py
   ```
   The checker parses all `src/**/*.{hpp,cpp}` and `tests/**/*.{hpp,cpp}` transitive include graphs and enforces:

   | Firewall Rule | Enforcement Boundary |
   | :--- | :--- |
   | Module DAG | `0` strongly connected components across all 13 domain modules. |
   | Heavy header fan-in | `<= 20.0%` `.cpp` fan-in for `txn/txn.hpp`, `txn/lock_manager.hpp`, and `txn/ssi_manager.hpp`; `<= 2.5%` for `<rocksdb/...>`. |
   | RocksDB isolation | `<rocksdb/...>` allowed only in `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and test-only `storage/rocks_engine_test_access.hpp`; zero `execution/` includes of `storage/rocks_engine.hpp`. |
   | Protobuf isolation | `.pb.h` / `<google/protobuf/...>` allowed only in `catalog/catalog_codec.cpp`, `columnar/pax_encoder.cpp`, and `columnar/columnar_manifest.cpp`. |
   | Asio & Wire isolation | `server/wire/*` confined to `src/server/wire/` and `src/main.cpp`; `<asio/...>` confined to the 5 async wire files; `server/session_internal.hpp` private to non-wire `src/server/`. |
   | Lower-layer boundaries | `common/` has zero upward includes (5-tier internal boundary); `storage/` -> `common/`; `txn/` -> `common/, storage/`; `catalog/` -> `common/, storage/, txn/`; `columnar/` isolated from upper/RocksDB/Asio layers. |
   | Plan, Execution & DDL isolation | `plan/` (`rocksql_plan`) & `execution/` have zero `parser/`, `binder/`, or `optimizer/` includes; zero raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite` in `execution/`/`ddl/`; zero direct `KeyCodec::Decode*`/`RowCodec::Decode*` in `seq_scan.cpp`. |
   | Internal header privacy (Rule 2ac) | All module-private `*_internal.hpp` headers (`catalog_store`, `txn_manager`, `rocks_engine`, `pax_codec`, `tuple_data`, `spill`, `jsonb`, `scheduler`, `alter_table`, `expr`, `binder`, `decorrelate`, `index_scan`, `join_order`, `physical_optimizer`, `logical_properties`, `pipeline_builder`, `window`, `hash_join`, `hash_agg`) are strictly confined to their sibling `.cpp` TUs; `pipeline.hpp`/`pipeline_driver.hpp` never include `operator.hpp` or `operators/*`. |
   | Zero TLS / RTTI / Legacy | Zero session/query `thread_local` outside the 6-file mechanical allowlist; zero `dynamic_cast<...>` across `src/`; zero `nlohmann-json`; zero retired physical-in-logical IR nodes or legacy memory/scheduler headers. |
   | Non-blocking TU size advisory | Emits `[WARN]` for any `src/**/*.cpp` exceeding 2,500 lines (exit code unaffected; baseline 0 warnings). |

---

## 6. Step-by-Step Extension Recipes

### 6.1 Adding a Built-In SQL Function

RockSQL uses a **self-contained single-site registration architecture** inside `rocksql_function` (`src/function/function_registry.hpp`, `src/function/builtins/`), so every built-in defines its metadata, AST-free binder (`FunctionBindInput` -> `FunctionBindResult`), and vectorized kernel (`FunctionContext`) together in one domain file with zero `parser/`, `binder/`, or `execution/` dependencies:

1. **Choose or create the domain module under `src/function/builtins/`**: Open the matching file (`math.cpp`, `string.cpp`, `bytea_uuid.cpp`, `datetime.cpp`, `datetime_construct.cpp`, `jsonb.cpp`, `array_funcs.cpp`, `array_ops.cpp`, `struct.cpp`, `agg_numeric.cpp`, `agg_ordered.cpp`, `agg_collection.cpp`, `table.cpp`, `pg_catalog.cpp`, `sequence.cpp`).
2. **Define metadata, binder, and kernel together**: Implement the type binder (using `FunctionBindInput` / `FunctionBindResult` + `FuncArgHintFn` from `src/function/function_bind.hpp`) and vectorized evaluation kernel (using `FunctionContext` + `eval_helpers.hpp`), then register the complete descriptor in that module's `Register*Builtins(FunctionRegistry&)` entrypoint (invoked once during immutable `FunctionRegistry::Instance()` bootstrap).
3. **Verify**: `FunctionRegistry::Instance()` validates every descriptor, binder, and kernel atomically at bootstrap and locks the registry immutable. Add unit tests in `tests/unit/extended_types_functions_test.cpp` and `tests/unit/function_registry_test.cpp`, plus SQL coverage in `tests/sqllogictest/suites/`.

### 6.2 Adding a GUC Parameter

1. **State storage**: Add the field (with default) to `SessionGucs` (`src/server/session_config.hpp`) or `OptimizerToggles`/`OptimizerConfig`/`CostParameters` (`src/optimizer/optimizer_context.hpp`) for writable `USERSET` GUCs, or to `DbConfig` (`src/common/base/config.hpp`) for `POSTMASTER_RO` / CLI-seeded defaults. Update `SessionConfig::Initialize()` and `SessionGucs::operator==` (ensuring `PreparedStatement` plan-cache invalidation tracks optimizer-affecting GUCs).
2. **Descriptor registration**: Add a `GucDescriptor` entry (or use `MakeTimeoutGuc`, `MakeOptToggleBoolGuc`, `MakeOptConfigBoolGuc`, `MakeSessionBoolGuc`, `MakeCostParamGuc`) in `GucRegistry::GucRegistry()` (`src/server/guc_registry.cpp`).
3. **Optional CLI / Env / TOML flag**: Add the CLI11 option + `ROCKSQL_*` env name + range validator + `ValidateUnconsumedEnvVars` entry in `src/server/cli_config.cpp`.
4. **Verify**: Add unit/integration tests in `tests/unit/logging_cli_test.cpp` and `tests/integration/optimizer_guc_test.cpp`.

### 6.3 Adding a Virtual `pg_catalog` View

1. **Telemetry contract (if exposing live engine stats)**: Add a snapshot struct and virtual method to `EngineTelemetryProvider` (`src/common/engine_telemetry.hpp`) and implement it on `Database` (`src/server/database.cpp`).
2. **Schema & Materializer**: Define `kMyViewCols[]` (`VirtualColumnDef`), `EstimateMyViewRows(...)`, and `MaterializeMyView(...)` (always projecting through `ProjectVirtualRow(full_row, projected_col_indices)`) in `src/catalog/pg_catalog/live_tables.cpp` (or `static_tables.cpp` / `empty_views.cpp`), and register it in `RegisterLivePgCatalogTables(*reg)`. `VirtualCatalogRegistry::TryRegisterTable()` enforces non-empty unique table and column names in all build modes.
3. **Verify**: Add coverage in `tests/unit/virtual_catalog_test.cpp` and `tests/integration/pg_catalog_test.cpp`.

### 6.4 Adding a Physical Execution Operator

1. **Physical IR & EXPLAIN (`rocksql_plan`)**: Add a `PhysicalPlanKind` enumerator and `Physical*Node` struct in `src/plan/physical_plan.hpp` (keep strictly binder-free; update `ForEachPhysicalNodeExpr` if it holds `PhysicalExpr`s), and add its formatting case in `src/plan/explain.cpp`.
2. **Optimizer Cost & Lowering (`rocksql_optimizer`)**: Add cost estimation in `src/optimizer/cbo/cost_model_physical.cpp` and lowering logic in `src/optimizer/physical/physical_optimizer.cpp` / `physical_scan_candidates.cpp` / `physical_dml_lowering.cpp` / `physical_planner.cpp` (preserving `PhysicalProperties` ordering/uniqueness propagation).
3. **Operator Implementation (`rocksql_execution`)**:
   - Create `src/execution/operators/<name>.hpp` and `.cpp` implementing `PhysicalSource`, `PhysicalOperator`, or `PhysicalSink` (`src/execution/operator_base.hpp`).
   - Declare `OperatorMemoryPool` **first** in any state struct owning tracked buffers; use `SpillEngine` for disk spilling; check `exec_ctx->CheckCancelled()` and `CooperativeScheduler` yield hooks in loops.
   - Never include `parser/`, `binder/`, `optimizer/`, `storage/rocks_engine.hpp`, or `<rocksdb/...>`.
4. **Pipeline Wiring & Build**: Wire the new `PhysicalPlanKind` in `src/execution/pipeline_builder_*.cpp` (without including umbrella `execution/operator.hpp`), add the `.cpp` to `rocksql_execution` in `CMakeLists.txt`, add unit + integration tests, and run `python3 scripts/check_layer_deps.py` + `ctest --test-dir build -LE e2e -j`.
