# RockSQL Formal Benchmark Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a three-layer local benchmarking, regression-diffing, and hotspot-profiling framework (`Micro` Google Benchmark + `Macro` embedded C++ SQL/HTAP + `Wire` live TCP `pgbench`/`psycopg`) orchestrated by a unified `benchmarks/bench.py` CLI with zero-overhead safety guardrails.

**Architecture:** C++ microbenchmarks are split into 3 DAG-layered Google Benchmark executables (`storage_runtime`, `columnar_exec`, `txn_engine`) for fast incremental rebuilds; macro SQL/HTAP workloads execute in-process via `rocksql_bench_macro` with external `.sql` files and direct internal telemetry; live PG v3 wire tests run against a managed `rocksql-server` subprocess. A stdlib-only Python CLI (`benchmarks/bench.py` + `benchmarks/lib/`) normalizes all three layers into unified Schema v1 JSON, manages local baselines and noise-aware diffs, enforces POSIX process-group safety/cleanup guardrails, and drives `EXPLAIN (ANALYZE, BUFFERS)` + macOS `sample` (or Linux `perf`) profiling.

**Tech Stack:** C++20, CMake 3.22+, Ninja, `vcpkg` (`benchmark` / Google Benchmark, existing `CLI11`, `fmt`, `spdlog`), PostgreSQL `pgbench` (`-n -f`), Python 3 (stdlib for `bench.py`, existing `.venv` `psycopg3` / `pytest` / `ruff`), macOS `/usr/bin/sample` (Linux `perf` fallback).

**Spec:** `docs/superpowers/specs/2026-12-10-benchmark-framework-design.md`

## Global Constraints

- C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), compiled with `-Wall -Wextra -Wpedantic` and zero warnings across all new benchmark targets.
- `scripts/check_layer_deps.py` must continue passing with 0 SCCs and 0 compile-firewall violations; all benchmark code lives strictly under `benchmarks/` outside `src/`.
- Benchmark executables must NOT be registered in `ctest`, and `ROCKSQL_BUILD_BENCHMARKS` must be `OFF` in `asan-ubsan` and `tsan` CMake presets.
- New `bench` CMake preset uses `build-bench/`, `CMAKE_BUILD_TYPE=RelWithDebInfo`, `CMAKE_CXX_FLAGS="-O3 -g -fno-omit-frame-pointer"`, `ROCKSQL_BUILD_BENCHMARKS=ON`.
- RockSQL PG v3 wire protocol uses text format (`format = 0`): `psycopg3` parameterized queries MUST use `%t` (`PyFormat.TEXT`); `pgbench -i` is unsupported (no `COPY ... FROM STDIN` or `fillfactor`), so Wire initializes via SQL (`CREATE TABLE` + `INSERT ... generate_series` + `ANALYZE`) and invokes `pgbench -n -f <script.sql>`.
- Default execution uses `resource_profile = "full"` (unthrottled: no `nice`, no artificial 50% core cap, `rocksdb_rate_limit_bytes_per_sec = 0`, `total_memory_budget_bytes = RAM / 2`); `--safe` opts into throttled background mode (`nice +10`, 50% cores, 25% RAM, `200 MiB/s` compaction cap).
- Tier 1 zero-overhead safety nets are always on: POSIX process-group isolation (`start_new_session=True`), 2-stage `SIGTERM -> 3s -> SIGKILL` (`os.killpg`) on `SIGINT`/timeout, guaranteed `finally` scratch-dir cleanup, pre-flight free-disk check, and emergency high-water-mark watchdog (75% host RAM / 16 GiB scratch).
- `benchmarks/results/` and `benchmarks/baselines/*.json` are gitignored (keep `benchmarks/baselines/.gitkeep`).
- All Python files under `benchmarks/` must pass `.venv/bin/ruff check benchmarks && .venv/bin/ruff format --check benchmarks`.

## Review Focus

1. **Orphaned child processes & leaked scratch dirs on `SIGINT` / timeout**: Interrupting a live benchmark run (including nested `rocksql-server` + `pgbench`) must kill every process in the spawned process groups and remove `benchmarks/results/.tmp_run_<pid>/` (pinned by `test_sigint_kills_process_group_and_cleans_scratch` and `test_timeout_kills_process_group` in Task 7).
2. **Stale `--reuse-data` cache across schema/scale changes**: Re-running with `--reuse-data` after changing scale or SQL workload schema must detect a fingerprint mismatch and recreate the directory cleanly rather than running against stale tables (pinned by Task 4 fingerprint test and Task 5 `--reuse-data` check).
3. **Comparing mismatched profiles/scales or partially overlapping benchmark sets**: `bench.py compare` must warn prominently when `build_preset`, `scale`, `resource_profile`, or `cpu_brand` differ, and handle base-only / cand-only IDs plus `cv_pct == 0` / zero-value metrics without crashing (pinned by `test_compare_mismatched_metadata_and_partial_sets` in Task 6).
4. **Missing optional host binaries (`pgbench` or `sample`/`perf`)**: Running `wire` when `pgbench` is absent or `profile` when no OS profiler exists must degrade gracefully with an actionable message rather than an unhandled `FileNotFoundError` (pinned by `test_wire_skips_pgbench_gracefully_when_missing` and `test_profiler_handles_missing_tool` in Task 7).
5. **Pre-flight low disk space & RSS/scratch emergency abort**: Starting with insufficient free disk (`--min-free-disk-gb`) or breaching emergency scratch/RSS limits must abort cleanly with a structured reason (`ABORTED_LOW_DISK` / `ABORTED_DISK_LIMIT` / `ABORTED_RSS_LIMIT`) and zero temp leaks (pinned by `test_preflight_low_disk_aborts_cleanly` and `test_watchdog_scratch_limit_aborts_and_cleans` in Task 7).

---

## File Map

| File | Responsibility | Task |
| :--- | :--- | :---: |
| `vcpkg.json` | Add `"benchmark"` dependency | 1 |
| `CMakePresets.json` | Add `bench` preset (`-O3 -g -fno-omit-frame-pointer`); set `ROCKSQL_BUILD_BENCHMARKS=OFF` in `asan-ubsan`/`tsan` | 1 |
| `CMakeLists.txt` | Add `ROCKSQL_BUILD_BENCHMARKS` option, `find_package(benchmark)`, 4 benchmark targets, `rocksql_benchmarks` meta-target | 1–4 |
| `.gitignore`, `benchmarks/baselines/.gitkeep` | Ignore `benchmarks/results/` and `benchmarks/baselines/*.json` | 1 |
| `benchmarks/micro/bench_storage_runtime.cpp` | Google Benchmark suite for `RowCodec`, `KeyCodec`, `TupleDataCollection`, `SwissTable` | 2 |
| `benchmarks/micro/bench_columnar_exec.cpp` | Google Benchmark suite for `PaxCodec` (5 encodings × compressions), `PaxSegment` scan/ZoneMap/LateMat, `VectorExpr` | 2 |
| `benchmarks/micro/bench_txn_engine.cpp` | Google Benchmark suite for `TxnWriteBuffer`, `LockManager` (1..N threads), `PointExecutor`, `PlanCache`/`Optimizer` | 3 |
| `benchmarks/macro/macro_harness.hpp`, `.cpp` | Timing, warmup, percentiles, `SIGINT` cancellation, `DbConfig` resource profiles, `EXPLAIN (ANALYZE, BUFFERS)` parser, cache fingerprint, JSON writer | 4 |
| `benchmarks/macro/workload_oltp.cpp` | Embedded OLTP benchmarks (point select, secondary index range, sync/async WAL update, RC vs SSI disjoint-stripe transfers) | 4 |
| `benchmarks/macro/main.cpp` | CLI11 entrypoint for `rocksql_bench_macro` | 4 |
| `benchmarks/macro/sql/{tpch,wide_table,spill}/*.sql` | External zero-recompile OLAP SQL queries (9 TPC-H-style, 2 wide-table, 2 spill) | 5 |
| `benchmarks/macro/workload_olap.cpp` | Deterministic TPC-H / 50-col wide / spill dataset generators, Row vs Columnar dual-path execution with parity check, `--steady-seconds` loop | 5 |
| `benchmarks/macro/workload_htap.cpp` | Concurrent `CooperativeScheduler` `L0_OLTP` P99 latency under continuous `L2_OLAP` storm + zero memory leak check | 5 |
| `benchmarks/lib/__init__.py`, `schema.py` | Unified Schema v1 dataclasses/dicts, Google Benchmark / Macro / Wire adapters, metadata collector, run file loader/resolver | 6 |
| `benchmarks/lib/compare.py` | Noise-aware regression diff engine, metadata mismatch warnings, counter regression checks, terminal table & Markdown formatter | 6 |
| `benchmarks/tests/test_schema_and_compare.py` | Pytest unit tests for `schema.py` and `compare.py` | 6 |
| `benchmarks/lib/supervisor.py` | POSIX process-group runner, pre-flight disk check, 1 Hz RSS/scratch watchdog, `nice` option, 2-stage `SIGINT` cleanup | 7 |
| `benchmarks/wire/{init_oltp,pgbench_pk_select,pgbench_oltp_rw}.sql`, `streaming_bench.py` | Live TCP wire workload definitions (`%t` text format, `READ COMMITTED` striped transfers) | 7 |
| `benchmarks/lib/wire_runner.py` | Managed `rocksql-server` lifecycle (`--port 0`, async stderr drain, `--sync-wal false` + single `--sync-wal true` restart) + `pgbench`/`psycopg` runner | 7 |
| `benchmarks/lib/profiler.py` | `EXPLAIN (ANALYZE, BUFFERS)` top-op extractor + macOS `sample` / Linux `perf` symbol aggregator | 7 |
| `benchmarks/tests/test_supervisor_and_wire.py` | Pytest tests for guardrails, `SIGINT`, timeouts, missing tools, `sample` parser | 7 |
| `benchmarks/bench.py` | Unified CLI (`run`, `list`, `save-baseline`, `compare`, `profile`, `clean`) | 8 |
| `benchmarks/README.md`, `docs/development-and-conventions.md` | Benchmark quick-start guide and engineering doc integration | 8 |

---

### Task 1: Build System, `vcpkg` Google Benchmark Dependency, `bench` Preset & `.gitignore`

**Files:**
- Modify: `vcpkg.json`
- Modify: `CMakePresets.json`
- Modify: `CMakeLists.txt` (near `find_package` lines 10-24 and end of file)
- Modify: `.gitignore`
- Create: `benchmarks/baselines/.gitkeep`

**Interfaces:**
- Produces:
  - CMake option `ROCKSQL_BUILD_BENCHMARKS` (`ON` in `default` and `bench`, `OFF` in `asan-ubsan` and `tsan`)
  - Imported target `benchmark::benchmark_main` (available when `ROCKSQL_BUILD_BENCHMARKS` is `ON`)
  - CMake preset `bench` (`build-bench/`, `-O3 -g -fno-omit-frame-pointer`)
  - Meta-target `rocksql_benchmarks` (initially depending on `rocksql-server`; Tasks 2–4 append each benchmark executable via `add_dependencies(rocksql_benchmarks ...)`)

- [ ] **Step 1: Add `"benchmark"` to `vcpkg.json`**

Add `"benchmark"` to the `"dependencies"` array in `vcpkg.json` right after `"gtest"`.

- [ ] **Step 2: Add `bench` preset and disable benchmarks in sanitizer presets in `CMakePresets.json`**

In `CMakePresets.json`:
- Add configurePreset `bench` inheriting `default` with:
  - `"binaryDir": "${sourceDir}/build-bench"`
  - `"CMAKE_BUILD_TYPE": "RelWithDebInfo"`
  - `"CMAKE_CXX_FLAGS": "-O3 -g -fno-omit-frame-pointer"`
  - `"ROCKSQL_BUILD_BENCHMARKS": "ON"`
- Add `"ROCKSQL_BUILD_BENCHMARKS": "OFF"` to `cacheVariables` of both `asan-ubsan` and `tsan` configurePresets.
- Add buildPreset `bench` (`"configurePreset": "bench"`).

- [ ] **Step 3: Add `ROCKSQL_BUILD_BENCHMARKS` scaffolding to `CMakeLists.txt`**

At the bottom of `CMakeLists.txt` (after the `if(BUILD_TESTING)` block), add:
```cmake
option(ROCKSQL_BUILD_BENCHMARKS "Build RockSQL benchmark executables" ON)
if(ROCKSQL_BUILD_BENCHMARKS)
  find_package(benchmark CONFIG REQUIRED)
  add_custom_target(rocksql_benchmarks DEPENDS rocksql-server)
endif()
```

- [ ] **Step 4: Update `.gitignore` and create `benchmarks/baselines/.gitkeep`**

Append to `.gitignore`:
```gitignore
# Local benchmark runs, temporary DB caches, and machine-specific baselines
benchmarks/results/
benchmarks/baselines/*.json
```
Create empty file `benchmarks/baselines/.gitkeep`.

- [ ] **Step 5: Verify `bench` configure (downloads/builds `benchmark` via `vcpkg`) and existing `build/` tests stay clean**

Run:
```bash
cmake --preset bench
cmake --build build-bench --target rocksql_benchmarks -j
python3 scripts/check_layer_deps.py
```
Expected: `cmake --preset bench` resolves `benchmark::benchmark_main` and configures with exit 0; `rocksql-server` builds into `build-bench/rocksql-server`; `check_layer_deps.py` passes with 0 SCCs.

- [ ] **Step 6: Commit**

```bash
git add vcpkg.json CMakePresets.json CMakeLists.txt .gitignore benchmarks/baselines/.gitkeep
git commit -m "build(bench): add Google Benchmark dependency and bench CMake preset"
```

---

### Task 2: Layer 1 Micro — Storage, Runtime & Columnar/Execution Suites

**Files:**
- Create: `benchmarks/micro/bench_storage_runtime.cpp`
- Create: `benchmarks/micro/bench_columnar_exec.cpp`
- Modify: `CMakeLists.txt` (inside `if(ROCKSQL_BUILD_BENCHMARKS)`)

**Interfaces:**
- Consumes:
  - `storage/row_codec.hpp`: `RowCodec::EncodeLiveRow`, `RowCodec::LiveRowBuilder`, `RowCodec::DecodeRow`, `RowCodec::ForEachProjectedCell`
  - `storage/key_codec.hpp`: `KeyCodec::EncodeTableKey`, `KeyCodec::DecodeTableKey`, `KeyCodec::EncodeValueAsc`, `KeyCodec::DecodeValueAsc`
  - `runtime/tuple_data_collection.hpp`: `RowLayout`, `TupleDataCollection`
  - `runtime/hash_table.hpp`: `SwissHashTable` (inspect exact class/method names in `src/runtime/hash_table.hpp` before writing)
  - `columnar/pax_codec.hpp`: `PaxRawColumnSlice`, `EncodePaxMiniBlock`, `DecodePaxMiniBlockToVector`
  - `columnar/pax_segment_writer.hpp` & `pax_segment_reader.hpp`: `PaxSegmentWriter`, `PaxSegmentReader`
  - `execution/expression_executor.hpp` & `runtime/data_chunk.hpp`: vectorized expression evaluation on 1024-row `DataChunk`
- Produces:
  - Executable `rocksql_bench_storage_runtime` (links `rocksql_storage`, `rocksql_runtime`, `benchmark::benchmark_main`)
  - Executable `rocksql_bench_columnar_exec` (links `rocksql_execution`, `benchmark::benchmark_main`)
  - Both added to `rocksql_benchmarks` via `add_dependencies`
  - Google Benchmark JSON case names matching `RowCodec/*`, `KeyCodec/*`, `TupleDataCollection/*`, `SwissTable/*`, `PaxCodec/*`, `PaxSegment/*`, `VectorExpr/*`

- [ ] **Step 1: Implement `benchmarks/micro/bench_storage_runtime.cpp`**

Register deterministic Google Benchmark cases (all input buffers built outside `for (auto _ : state)`, using `benchmark::DoNotOptimize`, `state.SetItemsProcessed`, `state.SetBytesProcessed`):
- `BM_RowCodec_EncodeLiveRow` (`->Arg(5)->Arg(50)` columns: 4 narrow + N-4 TEXT)
- `BM_RowCodec_LiveRowBuilder` (`->Arg(5)->Arg(50)`)
- `BM_RowCodec_DecodeFull` (`->Arg(5)->Arg(50)`)
- `BM_RowCodec_DecodeProjectedNarrow` (`->Arg(50)`, projecting 3 narrow columns out of 50)
- `BM_KeyCodec_EncodeDecodePkInt8`
- `BM_KeyCodec_EncodeDecodeComposite` (`INT8`, `TEXT`, `NUMERIC(18,2)`)
- `BM_TupleDataCollection_AppendAndScan` (`->Arg(4096)->Arg(65536)` rows with mixed `INT8`/`FLOAT8`/`TEXT` exercising `CompactStringSlot`)
- `BM_SwissTable_Build` (`->Arg(1024)->Arg(65536)->Arg(524288)`)
- `BM_SwissTable_ProbeHit` (`->Arg(1024)->Arg(65536)->Arg(524288)`)
- `BM_SwissTable_ProbeMiss` (`->Arg(1024)->Arg(65536)->Arg(524288)`)

- [ ] **Step 2: Implement `benchmarks/micro/bench_columnar_exec.cpp`**

Register deterministic Google Benchmark cases (using temp dir cleaned in fixture `TearDown` for PAX segment file tests):
- `BM_PaxCodec_Encode` & `BM_PaxCodec_Decode` covering all 5 `PaxEncoding` values (`RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`) on 4096-row `PaxRawColumnSlice`s across `ColumnarCompression::NONE`, `LZ4`, `ZSTD`, setting `state.counters["compression_ratio"]`.
- `BM_PaxSegment_FullScan`, `BM_PaxSegment_ZoneMapPruned`, and `BM_PaxSegment_LateMaterialize` on a 50-column, 20,480-row (5 × 4096 RowGroup) `.pax` segment (4 narrow + 46 wide `TEXT` columns), setting `state.counters["pax_bytes"]`.
- `BM_VectorExpr_Arithmetic` (1024-row `DataChunk`: `(a * b) + c` on `INT8`/`FLOAT8`) and `BM_VectorExpr_Filter` (1024-row `DataChunk` range filter producing `SelectionVector`). Ensure `EnsureBuiltinFunctionKernelsRegistered()` is called once before running expression benchmarks.

- [ ] **Step 3: Wire both targets in `CMakeLists.txt`**

Inside `if(ROCKSQL_BUILD_BENCHMARKS)`:
- Add `rocksql_bench_storage_runtime` linking `PRIVATE rocksql_storage rocksql_runtime benchmark::benchmark_main` with `-Wall -Wextra -Wpedantic`.
- Add `rocksql_bench_columnar_exec` linking `PRIVATE rocksql_execution benchmark::benchmark_main` with `-Wall -Wextra -Wpedantic`.
- Append both to `add_dependencies(rocksql_benchmarks ...)`.

- [ ] **Step 4: Build and smoke-run both micro binaries in JSON mode**

Run:
```bash
cmake --build build-bench --target rocksql_bench_storage_runtime rocksql_bench_columnar_exec -j
./build-bench/rocksql_bench_storage_runtime --benchmark_min_time=0.05s --benchmark_repetitions=2 --benchmark_format=json > /tmp/bench_sr.json
./build-bench/rocksql_bench_columnar_exec --benchmark_min_time=0.05s --benchmark_repetitions=2 --benchmark_format=json > /tmp/bench_ce.json
python3 -c "import json; print(len(json.load(open('/tmp/bench_sr.json'))['benchmarks']), len(json.load(open('/tmp/bench_ce.json'))['benchmarks']))"
rm -f /tmp/bench_sr.json /tmp/bench_ce.json
python3 scripts/check_layer_deps.py
```
Expected: Zero compiler warnings, both binaries exit 0, JSON parses with >0 benchmarks each, `check_layer_deps.py` passes with 0 SCCs.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt benchmarks/micro/bench_storage_runtime.cpp benchmarks/micro/bench_columnar_exec.cpp
git commit -m "bench(micro): add storage/runtime and columnar/execution Google Benchmark suites"
```

---

### Task 3: Layer 1 Micro — Transaction, LockManager, PointExecutor & PlanCache Suite

**Files:**
- Create: `benchmarks/micro/bench_txn_engine.cpp`
- Modify: `CMakeLists.txt` (inside `if(ROCKSQL_BUILD_BENCHMARKS)`)

**Interfaces:**
- Consumes:
  - `txn/txn_write_buffer.hpp`: `TxnWriteBuffer` (`BufferPut`, `Lookup`, `CommitStatement`)
  - `txn/lock_manager.hpp`: `LockManager` (fast-path weak MDL + row lock acquire/release)
  - `server/database.hpp` & `server/session.hpp`: `Database::Open`, `Session::Execute`, `Session::Parse` / `Bind` / `ExecutePortal` (to benchmark `PointExecutor` hot PK lookup vs full pipeline `enable_point_fast_path=off`, `PlanCache` hit vs `plan_cache_mode=force_custom_plan`)
- Produces:
  - Executable `rocksql_bench_txn_engine` (links `rocksql_server`, `benchmark::benchmark_main`), added to `rocksql_benchmarks`
  - JSON benchmark cases: `TxnWriteBuffer/*`, `LockManager/*`, `PointExecutor/*`, `PlanCache/*`

- [ ] **Step 1: Implement `benchmarks/micro/bench_txn_engine.cpp`**

Register deterministic Google Benchmark cases (using a per-fixture temp DB cleaned up in `TearDown` and setting `DbConfig::log_level = "error"`, `gc_interval_ms = 0`, `auto_analyze_interval_ms = 0`):
- `BM_TxnWriteBuffer_Put` (`->Arg(100)->Arg(10000)` keys)
- `BM_TxnWriteBuffer_Lookup` (`->Arg(100)->Arg(10000)` keys)
- `BM_LockManager_WeakMdlAndRowLock` (`->Threads(1)->Threads(4)->Threads(8)` using disjoint per-thread row keys on one shared `LockManager` to measure 64-shard contention cleanly)
- `BM_PointExecutor_PkLookupFastPath` vs `BM_PointExecutor_PkLookupPipeline` (10,000-row table hot in RocksDB `BlockCache`, executing prepared `SELECT val FROM kv WHERE id = $1` with point fast path on vs off)
- `BM_PlanCache_PreparedHit` vs `BM_Optimizer_ColdJoinPlan` (comparing cached generic plan execution against `EXPLAIN` / cold planning of a 4-table join query)

- [ ] **Step 2: Wire `rocksql_bench_txn_engine` in `CMakeLists.txt`**

Add executable `rocksql_bench_txn_engine` linking `PRIVATE rocksql_server benchmark::benchmark_main` with `-Wall -Wextra -Wpedantic`, and append to `add_dependencies(rocksql_benchmarks ...)`.

- [ ] **Step 3: Build and smoke-run `rocksql_bench_txn_engine`**

Run:
```bash
cmake --build build-bench --target rocksql_bench_txn_engine -j
./build-bench/rocksql_bench_txn_engine --benchmark_min_time=0.05s --benchmark_repetitions=2 --benchmark_format=json > /tmp/bench_te.json
python3 -c "import json; print(len(json.load(open('/tmp/bench_te.json'))['benchmarks']))"
rm -f /tmp/bench_te.json
```
Expected: Zero warnings, exits 0, valid JSON with all benchmark groups present.

- [ ] **Step 4: Commit**

```bash
git add CMakeLists.txt benchmarks/micro/bench_txn_engine.cpp
git commit -m "bench(micro): add txn, lock manager, point executor, and plan cache suite"
```

---

### Task 4: Layer 2 Macro — Embedded C++ Harness Core & OLTP Suite (`rocksql_bench_macro`)

**Files:**
- Create: `benchmarks/macro/macro_harness.hpp`
- Create: `benchmarks/macro/macro_harness.cpp`
- Create: `benchmarks/macro/workload_oltp.cpp`
- Create: `benchmarks/macro/main.cpp`
- Modify: `CMakeLists.txt` (inside `if(ROCKSQL_BUILD_BENCHMARKS)`)

**Interfaces:**
- Consumes:
  - `server/database.hpp`, `server/session.hpp`, `common/config.hpp`, `common/cooperative_scheduler.hpp`, `common/session_activity.hpp`, `CLI11`
- Produces:
  - `benchmarks/macro/macro_harness.hpp`:
    - `enum class BenchScale { QUICK, STANDARD, LARGE };`
    - `enum class ResourceProfile { FULL, SAFE };`
    - `struct MacroOptions { std::string suite; BenchScale scale; std::string filter; std::string storage; int warmup; int runs; uint32_t threads; std::string data_dir; bool reuse_data; bool explain; double steady_seconds; ResourceProfile resource_profile; uint32_t max_cores; uint64_t max_memory_mb; std::string json_out; std::string sql_dir; };`
    - `struct ExplainOpStat { std::string op; double time_ms; uint64_t rows; };`
    - `struct MacroBenchResult { std::string id; std::string suite; std::string unit; std::string primary_metric; bool lower_is_better; double median, mean, p50, p95, p99, min, max, stddev, cv_pct; uint64_t iterations; std::map<std::string, double> counters; std::vector<ExplainOpStat> explain_top_ops; };`
    - `DbConfig BuildBenchDbConfig(const MacroOptions& opts, const std::string& data_dir, bool sync_wal);`
    - `bool IsStopRequested() noexcept;` & `void InstallSignalHandlers(Database* active_db);` (calls `active_db->session_registry()->CancelAllForShutdown()` on `SIGINT`/`SIGTERM`)
    - `bool CheckOrInitDataFingerprint(const std::string& dir, std::string_view fingerprint);` (returns `true` if existing `dir/.bench_fingerprint` matches `fingerprint`, else wipes `dir` and prepares fresh load)
    - `void WriteDataFingerprint(const std::string& dir, std::string_view fingerprint);`
    - `void ParseExplainTelemetry(std::string_view explain_text, std::map<std::string, double>* counters, std::vector<ExplainOpStat>* top_ops);`
    - `void WriteMacroJson(const std::string& path, const MacroOptions& opts, const std::vector<MacroBenchResult>& results);`
    - Workload entrypoints:
      - `void RunOltpSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);`
      - `void RunOlapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);` (stubbed no-op in Task 4, implemented in Task 5)
      - `void RunHtapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);` (stubbed no-op in Task 4, implemented in Task 5)
  - Executable `rocksql_bench_macro` (links `rocksql_server`, `CLI11::CLI11`, defines `ROCKSQL_BENCH_SQL_DIR`)

- [ ] **Step 1: Create `benchmarks/macro/macro_harness.hpp` and `benchmarks/macro/macro_harness.cpp`**

Implement:
- `BuildBenchDbConfig`:
  - `ResourceProfile::FULL`: `total_memory_budget_bytes = DetectHostRamBytes() / 2` (or `max_memory_mb` if non-zero), `rocksdb_rate_limit_bytes_per_sec = 0`, `worker_threads = max_cores` (0 = auto), `olap_max_cores = 0`, `temp_file_limit_bytes = 8 GiB`, `statement_timeout_ms = (scale == LARGE ? 180000 : 60000)`, `log_level = "error"`, `gc_interval_ms = 0`, `auto_analyze_interval_ms = 0`.
  - `ResourceProfile::SAFE`: `max_cores = opts.max_cores ? opts.max_cores : std::clamp(hw / 2, 2u, 8u)`, `worker_threads = max_cores`, `olap_max_cores = std::max(1u, max_cores / 2)`, `max_parallel_workers_per_gather = std::max(1u, max_cores / 2)`, `rocksdb_max_background_jobs = std::min(4u, max_cores)`, `total_memory_budget_bytes = std::min(2 GiB, host_ram / 4)`, `rocksdb_rate_limit_bytes_per_sec = 200 MiB/s`, `temp_file_limit_bytes = 2 GiB`.
- `InstallSignalHandlers`: async-signal-safe `std::atomic<bool>` flag + lightweight watcher thread that invokes `active_db->session_registry()->CancelAllForShutdown()` immediately when `SIGINT`/`SIGTERM` sets the flag (never calling non-async-signal-safe mutexes inside the signal handler itself).
- `CheckOrInitDataFingerprint` / `WriteDataFingerprint`: each suite stores its DB in `<data_dir>/<suite>` (e.g., `<data_dir>/oltp`, `<data_dir>/olap`, `<data_dir>/htap`) with `<data_dir>/<suite>/.bench_fingerprint`; if `--reuse-data` is set and the file matches `fingerprint`, returns `true`; otherwise removes stale directory contents and returns `false`.
- `ParseExplainTelemetry`: parses `pax_bytes=`, `(storage: ... read=...)`, `io_wait=`, `hits=`/`misses=`, and per-operator `(actual time=... rows=...)` lines from `EXPLAIN (ANALYZE, BUFFERS)` output, sorting `top_ops` descending by `time_ms` (top 5).
- `ComputeStats` & `WriteMacroJson`: computes `median`, `mean`, `p50`, `p95`, `p99`, `min`, `max`, `stddev`, `cv_pct` and writes clean JSON (`{"suite_layer":"macro","results":[...]}`) with proper JSON string escaping.

- [ ] **Step 2: Implement `benchmarks/macro/workload_oltp.cpp`**

Dataset sizes by scale: `QUICK` = 50,000 rows / 2s per case, `STANDARD` = 200,000 rows / 5s per case, `LARGE` = 1,000,000 rows / 10s per case.
Table schema: `accounts (id BIGINT PRIMARY KEY, group_id INT NOT NULL, balance BIGINT NOT NULL, payload TEXT NOT NULL)` + `CREATE INDEX idx_accounts_group ON accounts (group_id)` + `ANALYZE accounts`.
Benchmark cases (respecting `opts.filter` regex, `opts.max_cores` thread clamp, `opts.steady_seconds` override, and `IsStopRequested()`):
- `oltp/pk_point_select_1t`, `oltp/pk_point_select_4t`, `oltp/pk_point_select_8t` (prepared `SELECT balance FROM accounts WHERE id = $1` via `Session::Parse`/`Bind`/`ExecutePortal` dispatched on `CooperativeScheduler` at `WorkloadTier::L0_OLTP`)
- `oltp/secondary_index_range_4t` (`SELECT id, balance FROM accounts WHERE group_id = $1 LIMIT 20`)
- `oltp/pk_update_sync_wal_1t`, `oltp/pk_update_sync_wal_8t` (`sync_wal = true`, disjoint per-thread ID stripes)
- `oltp/pk_update_async_wal_8t` (`sync_wal = false`, disjoint per-thread ID stripes)
- `oltp/txn_transfer_rc_4t` & `oltp/txn_transfer_ssi_4t` (explicit `BEGIN ISOLATION LEVEL READ COMMITTED` vs `BEGIN ISOLATION LEVEL SERIALIZABLE`; disjoint per-thread account stripes `tid * stride + local_id` with canonical `a < b` ordering; asserts `error_count == 0`)

Each case records `unit = "ops/s"`, `primary_metric = "mean"`, `lower_is_better = false`, latency percentiles (`p50_ms`, `p95_ms`, `p99_ms`, `max_ms`), `error_count`, and `block_cache_hit_ratio` in `counters`.

- [ ] **Step 3: Implement `benchmarks/macro/main.cpp` and wire `rocksql_bench_macro` in `CMakeLists.txt`**

`main.cpp` parses all flags in `MacroOptions` with `CLI::App`, checks filter, runs selected suites (`oltp`, `olap`, `htap`, `all`), prints a concise summary table to stdout, writes `--json-out` if specified, and exits non-zero if any case recorded `error_count > 0` or parity failure.
Add `rocksql_bench_macro` to `CMakeLists.txt` linking `PRIVATE rocksql_server CLI11::CLI11` with `ROCKSQL_BENCH_SQL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/macro/sql"` and append to `rocksql_benchmarks`.

- [ ] **Step 4: Build and verify OLTP quick run, `--reuse-data` fingerprint mismatch handling, and `SIGINT` exit**

Run:
```bash
cmake --build build-bench --target rocksql_bench_macro -j
./build-bench/rocksql_bench_macro --suite oltp --scale quick --data-dir /tmp/rocksql_oltp_cache --reuse-data --json-out /tmp/oltp_1.json
python3 -c "import json; d=json.load(open('/tmp/oltp_1.json')); assert len(d['results'])>=8; assert all(r['counters'].get('error_count',0)==0 for r in d['results']); print('OLTP OK:', len(d['results']))"
# Verify fingerprint mismatch triggers clean rebuild instead of failing:
echo "stale_fingerprint" > /tmp/rocksql_oltp_cache/oltp/.bench_fingerprint
./build-bench/rocksql_bench_macro --suite oltp --scale quick --filter 'oltp/pk_point_select_1t' --data-dir /tmp/rocksql_oltp_cache --reuse-data --json-out /tmp/oltp_2.json
rm -rf /tmp/rocksql_oltp_cache /tmp/oltp_1.json /tmp/oltp_2.json
```
Expected: Zero warnings, all OLTP cases pass with `error_count == 0`, stale fingerprint cleanly reloads without error.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt benchmarks/macro/macro_harness.hpp benchmarks/macro/macro_harness.cpp benchmarks/macro/workload_oltp.cpp benchmarks/macro/main.cpp
git commit -m "bench(macro): add embedded macro harness core and OLTP suite"
```

---

### Task 5: Layer 2 Macro — External `.sql` OLAP Suites (TPC-H, Wide-Table, Spill) & HTAP Isolation

**Files:**
- Create: `benchmarks/macro/sql/tpch/tpch_q01.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q03.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q04.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q05.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q06.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q10.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q17.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_q18.sql`
- Create: `benchmarks/macro/sql/tpch/tpch_window_topn.sql`
- Create: `benchmarks/macro/sql/wide_table/wide_selective_agg.sql`
- Create: `benchmarks/macro/sql/wide_table/wide_full_narrow_agg.sql`
- Create: `benchmarks/macro/sql/spill/spill_hash_agg.sql`
- Create: `benchmarks/macro/sql/spill/spill_external_sort.sql`
- Create: `benchmarks/macro/workload_olap.cpp`
- Create: `benchmarks/macro/workload_htap.cpp`
- Modify: `benchmarks/macro/main.cpp` (remove stub no-ops, link real `RunOlapSuite` and `RunHtapSuite`)
- Modify: `CMakeLists.txt` (add `workload_olap.cpp`, `workload_htap.cpp` to `rocksql_bench_macro`)

**Interfaces:**
- Consumes:
  - `benchmarks/macro/macro_harness.hpp` (`MacroOptions`, `MacroBenchResult`, `BuildBenchDbConfig`, `CheckOrInitDataFingerprint`, `WriteDataFingerprint`, `ParseExplainTelemetry`, `IsStopRequested`)
- Produces:
  - `void RunOlapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);`
  - `void RunHtapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);`
  - OLAP benchmark IDs: `olap/<query_stem>/row`, `olap/<query_stem>/columnar` (for TPC-H and wide-table), `olap/spill_hash_agg`, `olap/spill_external_sort`
  - HTAP benchmark IDs: `htap/oltp_baseline_p99_ms`, `htap/oltp_under_load_p99_ms`, `htap/oltp_p99_overhead_ratio`, `htap/oltp_under_load_ops_per_sec`, `htap/olap_qpm`

- [ ] **Step 1: Author the 13 external `.sql` workload files under `benchmarks/macro/sql/`**

Ensure every query uses strictly RockSQL-supported PostgreSQL 16 syntax (no `NATURAL JOIN`, no `DISTINCT ON`, no `EXTRACT` edge cases unsupported by RockSQL — verify against `docs/sql-reference.md`) and produces deterministic sorted results (explicit `ORDER BY` on multi-row outputs) for exact Row vs. Columnar parity checks:
- `tpch/` (tables: `region`, `nation`, `supplier`, `customer`, `part`, `orders`, `lineitem` — all created `WITH (columnar_replica = on, columnar_compression = 'zstd')`):
  - `tpch_q01.sql` (full scan + arithmetic + multi-agg group by)
  - `tpch_q03.sql` (3-way join `customer`-`orders`-`lineitem` + group by + `ORDER BY ... LIMIT 10`)
  - `tpch_q04.sql` (`EXISTS` semi-join + group by)
  - `tpch_q05.sql` (6-table join `region`-`nation`-`customer`-`orders`-`lineitem`-`supplier` exercising DPhyp)
  - `tpch_q06.sql` (selective range filter on `l_shipdate`, `l_discount`, `l_quantity` showcasing ZoneMap pruning)
  - `tpch_q10.sql` (4-way join + string/numeric agg + TopN)
  - `tpch_q17.sql` (correlated scalar subquery `l_quantity < (SELECT 0.2 * AVG(l2.l_quantity) ...)` exercising Neumann-Kemper decorrelation)
  - `tpch_q18.sql` (large `GROUP BY` + `HAVING SUM(l_quantity) > ...` + join)
  - `tpch_window_topn.sql` (`ROW_NUMBER() OVER (PARTITION BY o_custkey ORDER BY o_totalprice DESC) <= 3` exercising `PartitionedTopN`)
- `wide_table/` (50-column table `wide_events`: `id BIGINT PRIMARY KEY, grp INT, amount BIGINT, tag INT, pad01..pad46 TEXT`):
  - `wide_selective_agg.sql` (`WHERE grp BETWEEN 8 AND 15 GROUP BY grp ORDER BY grp`)
  - `wide_full_narrow_agg.sql` (`GROUP BY grp ORDER BY grp` without predicate)
- `spill/` (table `spill_data (id BIGINT PRIMARY KEY, k1 INT, k2 TEXT, val BIGINT)`):
  - `spill_hash_agg.sql` (`SET work_mem = '2MB'` heavy high-cardinality `GROUP BY k1, k2`)
  - `spill_external_sort.sql` (`SET work_mem = '2MB'` full sort `ORDER BY k2 DESC, val ASC LIMIT 50`)

- [ ] **Step 2: Implement `benchmarks/macro/workload_olap.cpp`**

Implement:
- Scale sizes matching Spec Section 6.3 (`QUICK`: 120K `lineitem`, 20,480 wide rows, 100K spill rows; `STANDARD`: 600K / 65,536 / 500K; `LARGE`: 3M / 262,144 / 2M).
- Deterministic bulk load via batched `INSERT INTO ... SELECT ... FROM generate_series(...)` (chunked so `txn_commit_chunk_bytes` stays bounded), followed by `VACUUM`, `db->FlushColumnarReplicas()`, and `ANALYZE` on every table.
- Fingerprint includes scale + hash of `.sql` schema version so `--reuse-data` skips reloading safely.
- Auto-discovers `.sql` files from `opts.sql_dir / {tpch, wide_table, spill}` in sorted order.
- For each TPC-H and wide-table query:
  - Runs warmup (`opts.warmup`) + measured runs (`opts.runs`) under `SET enable_columnar_scan = off` (`row`) and/or `SET enable_columnar_scan = on` (`columnar`) per `opts.storage`.
  - When `opts.storage == "both"`, verifies exact row-count and cell-by-cell result parity between `row` and `columnar`, failing loudly if mismatched.
  - When `opts.explain` is enabled, runs one `EXPLAIN (ANALYZE, BUFFERS) <sql>` outside the timed loop and populates `counters` (`pax_bytes`, `storage_read_bytes`, `io_wait_ms`, `cache_hit_ratio`, `peak_mem_bytes`, `row_count`) and `explain_top_ops`.
  - When `opts.steady_seconds > 0` (profiling mode), loops the single matched query until `steady_seconds` elapses or `IsStopRequested()`.
- For spill queries: sets `work_mem = '2MB'`, captures `SpillStatsSnapshot` delta (`spill_bytes`) + `median_ms` + `peak_mem_bytes`.

- [ ] **Step 3: Implement `benchmarks/macro/workload_htap.cpp`**

Implement concurrent HTAP isolation benchmark modeled on `htap_p99_isolation_test.cpp` + `htap_columnar_benchmark_test.cpp`:
- Prepares OLTP `htap_accounts` (50K / 200K / 500K rows) + 50-col `htap_wide` (`columnar_replica = on`, flushed & analyzed) + intentionally unanalyzed `htap_unanalyzed` table.
- Phase 1 (Baseline): runs 4 concurrent `L0_OLTP` workers (`sync_wal = true` PK reads + disjoint-stripe updates) through `db->scheduler()->TrySubmit(WorkloadTier::L0_OLTP, ...)` for `duration` (`QUICK` 3s / `STANDARD` 10s / `LARGE` 30s), recording `htap/oltp_baseline_p99_ms`.
- Phase 2 (Mixed Storm): runs the same `L0_OLTP` workers concurrently with 2 continuous `L2_OLAP` analytical workers (alternating wide-table `ColumnarScan` agg and unanalyzed table full agg) for `duration`, recording:
  - `htap/oltp_under_load_p99_ms` (lower is better; also stores `p50_ms`, `p95_ms`, `max_ms`, `error_count` in counters)
  - `htap/oltp_p99_overhead_ratio` (`under_load_p99 / max(0.01, baseline_p99)`)
  - `htap/oltp_under_load_ops_per_sec` (higher is better)
  - `htap/olap_qpm` (higher is better)
- Verifies `error_count == 0` and `db->memory_pool()->QueryCurrentBytes() == 0` after storm teardown.

- [ ] **Step 4: Wire `workload_olap.cpp` and `workload_htap.cpp` in `CMakeLists.txt` and `main.cpp`, then build and verify**

Run:
```bash
cmake --build build-bench --target rocksql_bench_macro -j
./build-bench/rocksql_bench_macro --suite olap --scale quick --explain --data-dir /tmp/rocksql_olap_cache --reuse-data --json-out /tmp/olap_1.json
# Verify second run reuses data cleanly and runs much faster:
./build-bench/rocksql_bench_macro --suite olap --scale quick --filter 'olap/tpch_q06.*' --data-dir /tmp/rocksql_olap_cache --reuse-data --json-out /tmp/olap_2.json
./build-bench/rocksql_bench_macro --suite htap --scale quick --json-out /tmp/htap_1.json
python3 -c "import json; o=json.load(open('/tmp/olap_1.json'))['results']; h=json.load(open('/tmp/htap_1.json'))['results']; assert len(o)>=20; assert len(h)>=4; print('OLAP:', len(o), 'HTAP:', len(h))"
rm -rf /tmp/rocksql_olap_cache /tmp/olap_1.json /tmp/olap_2.json /tmp/htap_1.json
```
Expected: All 13 OLAP queries execute with zero SQL errors, 100% Row vs. Columnar parity, non-zero `pax_bytes` on columnar runs, and HTAP finishes with `error_count == 0` and zero memory leak.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt benchmarks/macro/
git commit -m "bench(macro): add external SQL OLAP (TPC-H, wide-table, spill) and HTAP suites"
```

---

### Task 6: Python Unified Schema, Noise-Aware Regression Diff & Unit Tests

**Files:**
- Create: `benchmarks/lib/__init__.py`
- Create: `benchmarks/lib/schema.py`
- Create: `benchmarks/lib/compare.py`
- Create: `benchmarks/tests/test_schema_and_compare.py`

**Interfaces:**
- Consumes:
  - Google Benchmark JSON (`--benchmark_format=json`)
  - `rocksql_bench_macro` JSON (`{"suite_layer":"macro","results":[...]}`)
  - Wire runner results (list of normalized benchmark dicts)
- Produces:
  - `benchmarks/lib/schema.py`:
    - `SCHEMA_VERSION = 1`
    - `collect_metadata(build_preset: str, scale: str, resource_profile: str, command: str) -> dict[str, Any]`
    - `adapt_google_benchmark(raw_json: dict[str, Any], suite_name: str) -> list[dict[str, Any]]` (extracts `median`/`mean`/`stddev`/`cv` aggregates when repetitions > 1, or single run entry when reps == 1; preserves `bytes_per_second`, `items_per_second`, and custom counters)
    - `adapt_macro_json(raw_json: dict[str, Any]) -> list[dict[str, Any]]`
    - `build_run_document(metadata: dict[str, Any], benchmarks: list[dict[str, Any]]) -> dict[str, Any]`
    - `save_run(doc: dict[str, Any], results_dir: Path) -> Path` (writes `<YYYYMMDD-HHMMSS>_<shortsha>_<scale>.json` and updates `latest.json` / `prev.json` pointers)
    - `resolve_result_ref(ref: str, results_dir: Path, baselines_dir: Path) -> Path` (resolves `latest`, `prev`, baseline name `<name>`, or explicit file path)
  - `benchmarks/lib/compare.py`:
    - `ComparisonRow` dataclass (`id`, `layer`, `unit`, `base_val`, `cand_val`, `delta_pct`, `base_cv`, `cand_cv`, `status`, `counter_notes`)
    - `ComparisonReport` dataclass (`base_meta`, `cand_meta`, `warnings`, `rows`, `only_in_base`, `only_in_cand`, `regression_count`, `improvement_count`, `noisy_count`)
    - `compare_runs(base_doc: dict[str, Any], cand_doc: dict[str, Any], *, threshold_pct: float = 5.0, noise_cv_pct: float = 10.0, filter_regex: str | None = None) -> ComparisonReport`
    - `format_terminal_table(report: ComparisonReport, *, color: bool = True) -> str`
    - `format_markdown_report(report: ComparisonReport) -> str`

- [ ] **Step 1: Write failing unit tests in `benchmarks/tests/test_schema_and_compare.py`**

Write pytest cases pinning all core contracts and Review Focus #3:
- `test_adapt_google_benchmark_repetitions_and_single_run`: verifies `aggregate_name` collapsing (`median`, `mean`, `stddev`, `cv`) and single-run fallback, plus custom counter preservation (`pax_bytes`, `bytes_per_second`).
- `test_adapt_google_benchmark_handles_empty_or_malformed`: returns clear `ValueError` on missing `"benchmarks"` key.
- `test_compare_detects_regression_improvement_and_noisy`:
  - `lower_is_better=True` latency `10.0 -> 12.0` (`+20%`) => `REGRESSION`
  - `lower_is_better=False` throughput `1000 -> 1200` (`+20%`) => `IMPROVEMENT`
  - `lower_is_better=False` throughput `1000 -> 800` (`-20%`) => `REGRESSION`
  - `cv_pct=12.5 > 10.0` => `NOISY` even if delta > threshold
  - `pax_bytes` jump >10% or `p99` jump >15% produces counter warning note.
- `test_compare_mismatched_metadata_and_partial_sets` (Review Focus #3):
  - Comparing `resource_profile="full"` vs `"safe"` and `scale="quick"` vs `"standard"` emits warnings for both fields.
  - Benchmark IDs present only in base or only in cand populate `only_in_base` / `only_in_cand` without crashing.
  - `base_val == 0` handles division cleanly (`delta_pct = 0.0` or `inf` formatted safely).
- `test_resolve_result_ref_latest_prev_baseline_and_path`: verifies `latest`, `prev`, named baseline lookup, and explicit path.

- [ ] **Step 2: Run pytest to confirm tests fail**

Run: `.venv/bin/pytest benchmarks/tests/test_schema_and_compare.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'benchmarks'` or missing symbols).

- [ ] **Step 3: Implement `benchmarks/lib/__init__.py`, `benchmarks/lib/schema.py`, and `benchmarks/lib/compare.py`**

Implement stdlib-only modules matching the Interfaces block above. Keep `schema.py` and `compare.py` cleanly typed (`from __future__ import annotations`) and ruff-clean.

- [ ] **Step 4: Run tests and ruff checks**

Run:
```bash
PYTHONPATH=. .venv/bin/pytest benchmarks/tests/test_schema_and_compare.py -v
.venv/bin/ruff check benchmarks/lib benchmarks/tests
.venv/bin/ruff format --check benchmarks/lib benchmarks/tests
```
Expected: All tests PASS, 0 ruff issues.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/lib/__init__.py benchmarks/lib/schema.py benchmarks/lib/compare.py benchmarks/tests/test_schema_and_compare.py
git commit -m "bench(cli): add unified JSON schema adapters and noise-aware regression comparator"
```

---

### Task 7: Layer 3 Live TCP Wire Runner, Safety Supervisor & Hotspot Profiler

**Files:**
- Create: `benchmarks/lib/supervisor.py`
- Create: `benchmarks/wire/init_oltp.sql`
- Create: `benchmarks/wire/pgbench_pk_select.sql`
- Create: `benchmarks/wire/pgbench_oltp_rw.sql`
- Create: `benchmarks/wire/streaming_bench.py`
- Create: `benchmarks/lib/wire_runner.py`
- Create: `benchmarks/lib/profiler.py`
- Create: `benchmarks/tests/test_supervisor_and_wire.py`

**Interfaces:**
- Consumes:
  - `benchmarks/lib/schema.py` (result dict structure)
  - Compiled `rocksql-server` binary
- Produces:
  - `benchmarks/lib/supervisor.py`:
    - `class GuardrailAbort(RuntimeError)` with `.reason` (`"ABORTED_LOW_DISK"`, `"ABORTED_TIMEOUT"`, `"ABORTED_RSS_LIMIT"`, `"ABORTED_DISK_LIMIT"`, `"ABORTED_SIGINT"`)
    - `struct/dataclass GuardrailConfig(resource_profile: str = "full", min_free_disk_gb: float = 5.0, timeout_sec: float = 600.0, rss_hard_limit_mb: float | None = None, scratch_limit_gb: float = 16.0, nice_increment: int = 0)`
    - `check_free_disk_space(path: Path, min_free_gb: float) -> None` (raises `GuardrailAbort("ABORTED_LOW_DISK")`)
    - `terminate_process_group(pid: int, grace_sec: float = 3.0) -> None` (sends `SIGTERM` to `os.getpgid(pid)`, waits up to `grace_sec`, escalates to `SIGKILL`)
    - `run_supervised(cmd: Sequence[str], *, guardrails: GuardrailConfig, scratch_dir: Path | None = None, env: Mapping[str, str] | None = None, cwd: Path | None = None, capture_output: bool = False) -> subprocess.CompletedProcess[str]` (runs in `start_new_session=True`, polls aggregate pgid RSS & scratch dir size at 1 Hz, enforces timeout & `SIGINT` two-stage kill, cleans up on failure)
    - `class ManagedScratchDir`: context manager creating `benchmarks/results/.tmp_run_<pid>_<nonce>/` and unconditionally removing it in `__exit__` (and registered in `atexit`/signal cleanup)
  - `benchmarks/lib/wire_runner.py`:
    - `find_pgbench_binary() -> Path | None`
    - `run_wire_suite(*, server_bin: Path, scale: str, resource_profile: str, guardrails: GuardrailConfig, data_dir: Path | None, reuse_data: bool, filter_regex: str | None = None, max_cores: int = 0, max_memory_mb: int = 0) -> list[dict[str, Any]]`
  - `benchmarks/lib/profiler.py`:
    - `parse_macos_sample_hot_frames(sample_text: str, top_n: int = 15) -> list[tuple[int, str]]`
    - `profile_benchmark(*, layer: str, filter_regex: str, build_dir: Path, results_dir: Path, duration_sec: int, scale: str, guardrails: GuardrailConfig) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests in `benchmarks/tests/test_supervisor_and_wire.py`**

Pin Review Focus #1, #4, #5:
- `test_preflight_low_disk_aborts_cleanly`: calls `check_free_disk_space(tmp_path, min_free_gb=1e9)` and asserts `GuardrailAbort` with `reason == "ABORTED_LOW_DISK"`.
- `test_timeout_kills_process_group`: spawns a Python child that spawns a grandchild sleeping 30s; runs with `timeout_sec=0.5`; asserts `GuardrailAbort("ABORTED_TIMEOUT")` and verifies neither child nor grandchild PID remains alive (`os.kill(pid, 0)` raises `ProcessLookupError`).
- `test_sigint_kills_process_group_and_cleans_scratch`: runs `ManagedScratchDir` + child process group, delivers `SIGINT` after 0.3s, asserts scratch directory is deleted and 0 child/grandchild processes survive.
- `test_watchdog_scratch_limit_aborts_and_cleans`: spawns a child writing 2 MiB into a scratch dir under `scratch_limit_gb=0.001` (1 MiB) and verifies `GuardrailAbort("ABORTED_DISK_LIMIT")` triggers and cleans up.
- `test_wire_skips_pgbench_gracefully_when_missing`: monkeypatches `find_pgbench_binary` -> `None`, verifies `wire_runner` prints clear warning and skips `pgbench` cases without crashing.
- `test_parse_macos_sample_hot_frames` & `test_profiler_handles_missing_tool`: verifies `parse_macos_sample_hot_frames` extracts sorted top `rocksql::` frames from sample call-tree fixture text, and missing `sample`/`perf` returns graceful degraded report (keeping `EXPLAIN` output intact).

- [ ] **Step 2: Run pytest to verify tests fail**

Run: `PYTHONPATH=. .venv/bin/pytest benchmarks/tests/test_supervisor_and_wire.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `benchmarks/lib/supervisor.py`**

Implement POSIX process-group isolation (`start_new_session=True`), `nice` support in `preexec_fn` when `guardrails.nice_increment > 0`, 1 Hz RSS check (`ps -o pid=,pgid=,rss= -ax` filtered to child pgid) against emergency limit (default `75%` of host RAM via `sysctl -n hw.memsize` / `/proc/meminfo` unless overridden), scratch dir size check, `SIGINT`/`SIGTERM` handler escalating `SIGTERM -> 3s -> SIGKILL` via `os.killpg`, and `ManagedScratchDir`.

- [ ] **Step 4: Create Wire SQL scripts & `streaming_bench.py`, then implement `benchmarks/lib/wire_runner.py`**

- `benchmarks/wire/init_oltp.sql`: drops/creates `wire_accounts (aid BIGINT PRIMARY KEY, abalance BIGINT NOT NULL, filler TEXT NOT NULL)` and populates `50,000` / `200,000` / `1,000,000` rows via `generate_series` + `ANALYZE wire_accounts` (parameterized by row count substituted by `wire_runner.py`).
- `benchmarks/wire/pgbench_pk_select.sql`: `\set aid random(1, :scale_rows)` + `SELECT abalance FROM wire_accounts WHERE aid = :aid;`.
- `benchmarks/wire/pgbench_oltp_rw.sql`: uses `:client_id` disjoint account stripe + canonical `a1 < a2` ordering + explicit `BEGIN ISOLATION LEVEL READ COMMITTED; SELECT ...; UPDATE ...; UPDATE ...; COMMIT;` (zero `40001`/`40P01` failures under concurrent clients).
- `benchmarks/wire/streaming_bench.py`: connects via `psycopg` (`%t` text format) to fetch 100K rows (`SELECT aid, abalance, filler FROM wire_accounts LIMIT %t`, `(rows,)`), measuring wall time, rows/sec, and latency across repetitions.
- `benchmarks/lib/wire_runner.py`:
  - Launches `rocksql-server` in its own process group (`--host 127.0.0.1 --port 0 --data-dir <dir> --sync-wal false` + resource profile flags), drains stderr on a daemon thread waiting for `server_started ... port=(\d+)` (matching `tests/e2e/conftest.py`).
  - Runs SQL initialization (skipped if `--reuse-data` fingerprint matches), runs `pgbench -n -f` cases (`wire/pgbench_pk_select_simple_c4`, `wire/pgbench_pk_select_prepared_c4`, `wire/pgbench_pk_select_prepared_c16`, `wire/pgbench_oltp_rw_async_c4`, `wire/pgbench_oltp_rw_async_c16`), runs `streaming_bench.py` (`wire/streaming_fetch_100k`), then cleanly restarts `rocksql-server` once on the **same data dir** with `--sync-wal true` to run `wire/pgbench_oltp_rw_sync_c16`.
  - Parses `pgbench` output (`tps = ...`, `latency average = ... ms`, `latency stddev = ... ms`, `number of failed transactions = ...`) into unified Schema v1 entries; always terminates server process group in `finally`.

- [ ] **Step 5: Implement `benchmarks/lib/profiler.py`**

- For `macro`: runs `rocksql_bench_macro --filter <filter> --explain --warmup 1 --runs 1 --json-out <tmp>` first to display full `EXPLAIN (ANALYZE, BUFFERS)` plan and Top-5 slowest operators.
- Spawns target in steady-state mode (`rocksql_bench_macro --filter <filter> --steady-seconds <D+2>` or matching micro binary with `--benchmark_filter=<filter> --benchmark_min_time=<D+2>s`), attaches `/usr/bin/sample <pid> <D> -file <out>` on macOS (or `perf record` / `perf report` on Linux), saves raw trace to `benchmarks/results/profiles/<timestamp>_<name>.txt`, parses and prints Top-15 hot C++ frames highlighting `rocksql::` symbols.

- [ ] **Step 6: Run pytest and ruff on all new Python modules**

Run:
```bash
PYTHONPATH=. .venv/bin/pytest benchmarks/tests/ -v
.venv/bin/ruff check benchmarks/lib benchmarks/wire benchmarks/tests
.venv/bin/ruff format --check benchmarks/lib benchmarks/wire benchmarks/tests
```
Expected: All tests PASS, 0 ruff errors.

- [ ] **Step 7: Commit**

```bash
git add benchmarks/lib/supervisor.py benchmarks/lib/wire_runner.py benchmarks/lib/profiler.py benchmarks/wire/ benchmarks/tests/test_supervisor_and_wire.py
git commit -m "bench(wire,profile): add safety supervisor, live wire pgbench runner, and CPU/EXPLAIN profiler"
```

---

### Task 8: Unified `benchmarks/bench.py` CLI, Documentation & Full End-to-End Verification

**Files:**
- Create: `benchmarks/bench.py`
- Create: `benchmarks/README.md`
- Modify: `docs/development-and-conventions.md` (add formal benchmark framework section referencing `benchmarks/README.md`)

**Interfaces:**
- Consumes:
  - `benchmarks/lib/{schema,compare,supervisor,wire_runner,profiler}.py`
  - Built binaries in `build-bench/` (or `build/` via `--preset default`)
- Produces:
  - Executable CLI `benchmarks/bench.py` (`chmod +x`) supporting:
    - `run [--suite micro|macro|wire|all] [--scale quick|standard|large] [--filter <regex>] [--preset bench|default] [--build] [--repeat N] [--reuse-data] [--explain | --no-explain] [--safe | --resource-profile full|safe] [--max-cores N] [--max-memory-mb N] [--timeout SEC] [--min-free-disk-gb GB] [--save NAME] [--compare REF]`
    - `list`
    - `save-baseline <name> [ref]`
    - `compare <base> <cand> [--threshold 5.0] [--noise-cv 10.0] [--filter <regex>] [--markdown <path>] [--fail-on-regression]`
    - `profile <micro|macro> <filter> [--duration 5] [--scale quick|standard|large] [--preset bench|default]`
    - `clean [--all]`

- [ ] **Step 1: Implement `benchmarks/bench.py`**

Wire all 6 subcommands using stdlib `argparse`:
- `run`: resolves build dir (`build-bench` for `bench`, `build` for `default`), optionally builds `rocksql_benchmarks` when `--build` is set, runs pre-flight disk check via `supervisor.check_free_disk_space`, executes selected suites (`micro`, `macro`, `wire`), normalizes and merges into one Schema v1 JSON via `schema.save_run`, prints a crisp terminal summary, optionally saves named baseline (`--save`) and/or immediately compares (`--compare`).
- `list`: prints formatted tables of named baselines in `benchmarks/baselines/` and recent runs in `benchmarks/results/`.
- `save-baseline`: copies resolved run JSON into `benchmarks/baselines/<name>.json`.
- `compare`: loads base & cand via `resolve_result_ref`, runs `compare_runs`, prints `format_terminal_table`, optionally writes `format_markdown_report`, exits 1 only if `--fail-on-regression` and `regression_count > 0`.
- `profile`: delegates to `profiler.profile_benchmark` and prints operator breakdown + Top-15 C++ hot frames + saved trace path.
- `clean`: deletes `benchmarks/results/.tmp_*` and `benchmarks/results/.data_cache/`; with `--all` also deletes `benchmarks/results/*.json` and `benchmarks/results/profiles/` (never touches `benchmarks/baselines/`).

- [ ] **Step 2: Write `benchmarks/README.md` and update `docs/development-and-conventions.md`**

Document:
- Prerequisites (`cmake --preset bench && cmake --build build-bench --target rocksql_benchmarks -j`, optional `pgbench`).
- Daily workflows (`run`, `--reuse-data`, `save-baseline`, `compare`, `profile`, `--safe`, `clean`).
- How to add a new Micro benchmark or external `.sql` OLAP query (zero recompile).
- Update `docs/development-and-conventions.md` Section 3.2 to link to `benchmarks/README.md` alongside the existing GTest gates.

- [ ] **Step 3: Run the complete Spec Section 7 acceptance verification suite**

Run every verification command and confirm clean outputs:
```bash
# 1. Build all benchmark targets in bench preset with zero warnings
cmake --build build-bench --target rocksql_benchmarks -j

# 2. Verify 15-library DAG and compile-firewall invariants
python3 scripts/check_layer_deps.py

# 3. Verify existing CTest suite is green and does NOT execute benchmarks
ctest --test-dir build --output-on-failure -LE e2e -j

# 4. Run full end-to-end Micro + Macro + Wire quick suite and save baseline
python3 benchmarks/bench.py run --suite all --scale quick --save smoke_base

# 5. Verify compare against itself shows 0 regressions
python3 benchmarks/bench.py compare smoke_base latest

# 6. Verify hotspot profiling (EXPLAIN + macOS sample)
python3 benchmarks/bench.py profile macro 'olap/tpch_q06/columnar' --duration 3 --scale quick

# 7. Verify Python unit tests + ruff lint/format
PYTHONPATH=. .venv/bin/pytest benchmarks/tests/ -v
.venv/bin/ruff check benchmarks
.venv/bin/ruff format --check benchmarks

# 8. Clean up smoke artifacts & temporary baseline
rm -f benchmarks/baselines/smoke_base.json
python3 benchmarks/bench.py clean --all
```
Expected: All 8 checks pass cleanly with zero warnings, zero SQL/parity errors, zero regressions, zero orphan processes, and zero ruff issues.

- [ ] **Step 4: Commit**

```bash
git add benchmarks/bench.py benchmarks/README.md docs/development-and-conventions.md
git commit -m "bench: add unified bench.py CLI, documentation, and complete end-to-end verification"
```
