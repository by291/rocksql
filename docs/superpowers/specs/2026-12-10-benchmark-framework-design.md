# RockSQL Formal Benchmark Framework Design

**Date**: 2026-12-10  
**Status**: Implemented (2026-12-10)

---

## 1. Intent & Why

RockSQL is a C++20 single-node, PostgreSQL-16-compatible dual-engine HTAP database (RocksDB 4-CF UDT row store + native PAX columnar replicas, MVCC/SSI, vectorized execution, cooperative MLFQ scheduler, and Asio PG v3 wire server). Currently, the repository only has two small-scale embedded GTest regression gates (`tests/integration/htap_columnar_benchmark_test.cpp` and `tests/integration/htap_p99_isolation_test.cpp`) and a plan-shape E2E test (`tests/e2e/test_oltp_perf.py`).

This project introduces a formal, multi-layer local benchmarking framework to serve three core engineering goals:

1. **Measure true database performance** across internal C++ components, embedded SQL/HTAP workloads, and live PostgreSQL v3 wire concurrency.
2. **Prevent performance regressions** across commits and optimizations via structured JSON baselines and statistically noise-aware diffing.
3. **Discover optimization hotspots** by pairing repeatable workloads with operator-level `EXPLAIN (ANALYZE, BUFFERS)` breakdowns, internal engine counters (RocksDB I/O, PAX bytes, memory pool, scheduler), and OS CPU sampling (`sample` / `xctrace` on macOS, `perf` on Linux).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Two-layer coverage (Micro + Macro) plus Live Wire**:
  - **Micro (`benchmarks/micro/`)**: Fast, low-noise C++ Google Benchmark suites targeting hot internal subsystems, layered along RockSQL's 15-library acyclic CMake DAG.
  - **Macro (`benchmarks/macro/`)**: Embedded C++ SQL/HTAP harness covering OLTP, TPC-H-style OLAP (RowStore vs. PAX ColumnarScan), wide-table columnar scans, spillable execution, and concurrent HTAP tail-latency isolation.
  - **Wire (`benchmarks/wire/`)**: Live TCP `rocksql-server` benchmark driver using `pgbench` (custom SQL scripts) and `psycopg` to measure Asio coroutine wire overhead, multi-connection concurrency, and result streaming.
- **Single local developer workflow**: One Python CLI (`benchmarks/bench.py`) to build/run any layer or filter, manage named baselines, compare runs with noise-aware regression highlighting, and capture CPU + SQL operator hotspot profiles.
- **Zero-recompile OLAP query iteration**: OLAP SQL workloads live in standalone `.sql` files loaded at runtime by `rocksql_bench_macro` (mirroring `sqllogictest_suite`).
- **Deterministic & repeatable**: Deterministic data generation, configurable scale tiers (`quick`, `standard`, `large`), explicit warmup phases, and optional `--reuse-data` data-dir caching for rapid optimization loops.

### Non-Goals
- **No CI integration**: Explicitly local-only manual execution for development and optimization; no GitHub Actions workflows or automated CI gating.
- **No cross-database benchmarking harness**: Designed specifically for RockSQL longitudinal (commit-to-commit) and internal (RowStore vs. Columnar, GUC/concurrency/protocol) comparisons, not portable adapters for PostgreSQL or DuckDB.
- **No replacement of existing GTest gates**: `htap_columnar_benchmark_test.cpp` and `htap_p99_isolation_test.cpp` stay intact under `ctest` as functional/safety gates.

### Anti-Goals (Failure Modes to Avoid)
- **Polluting `ctest` or slowing regular builds**: Benchmark executables must NOT be registered as CTest tests, and must be disabled in sanitizer presets (`asan-ubsan`, `tsan`) so daily test/sanitizer loops remain unaffected.
- **Breaking the 15-library DAG or compile firewall**: `scripts/check_layer_deps.py` must continue passing with 0 SCCs and zero header-isolation violations; benchmark code lives strictly under `benchmarks/` outside `src/`.
- **Noisy, misleading regression alerts**: Reporting raw single-run deltas without warmup, repetitions, or noise/CV awareness would erode trust in regression diffs.
- **Slow full-server rebuilds when optimizing a leaf module**: Microbenchmarks must link the narrowest library layer (`rocksql_storage` / `rocksql_runtime` / `rocksql_execution`) rather than linking `rocksql_server` for everything.
- **Host lockup, OOM swap storms, disk exhaustion, or unkillable orphan processes**: Local benchmarks must never starve the desktop UI, consume unbounded RAM/disk, leave orphaned `rocksql-server`/`pgbench` processes, or ignore `Ctrl-C`.

---

## 3. Environment & Architecture Constraints

- **Build & dependencies**: C++20, CMake 3.22+, Ninja, `vcpkg` manifest (`vcpkg.json`). Existing dependencies include `CLI11`, `fmt`, `spdlog`, `RocksDB`, `lz4`, `zstd`, `asio`, `GTest`. Adding `"benchmark"` (Google Benchmark) to `vcpkg.json` is approved.
- **Compiler & profiling flags**: Default preset is `RelWithDebInfo` (`-O2 -g`). For accurate benchmarking + clean stack unwinding in macOS `sample` / Instruments (`xcrun xctrace`) / Linux `perf`, we add a dedicated `bench` preset (`build-bench/`, `RelWithDebInfo` with `-O3 -g -fno-omit-frame-pointer`).
- **PostgreSQL wire limitations**:
  - RockSQL speaks PG v3 text wire format (`format = 0`). `psycopg3` parameterized queries must use `%t` (`PyFormat.TEXT`).
  - RockSQL does **not** support `COPY ... FROM STDIN` or `CREATE TABLE ... WITH (fillfactor=...)`, so `pgbench -i` cannot be used. The Wire suite must initialize tables using standard SQL (`CREATE TABLE` + `INSERT INTO ... SELECT ... FROM generate_series(...)` + `ANALYZE`) and invoke `pgbench -n -f <script.sql>` (custom script mode, no `-i`, no auto-vacuum).
- **SQL dialect notes**: Standard PostgreSQL 16 syntax via `libpg-query`, supporting joins, `LATERAL`, `EXISTS`/`IN`, `WITH`/`WITH RECURSIVE`, `GROUPING SETS`, `FILTER`, window functions, `NUMERIC`, `DATE`, `INTERVAL`, `TEXT`. Unsupported constructs to avoid in benchmark SQL: `NATURAL JOIN`, `SELECT DISTINCT ON`, `CREATE TABLE ... PARTITION BY`, `COPY`, `EXTRACT` edge cases (verify every benchmark SQL query runs cleanly and passes result verification).
- **Platform**: Primary development host is macOS Apple Silicon (`/usr/bin/sample`, `xcrun`, Homebrew `pgbench` & `psql`, Python 3 in `.venv`); Linux (`perf`) supported gracefully where available.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Outcome |
| :--- | :--- | :--- | :--- |
| **A. Zero-dependency custom C++20 harness** | Custom C++20 micro + macro harness (no `vcpkg.json` change) + live wire + `bench.py`. | Offline build, single C++ JSON format; but must hand-roll and maintain microbenchmark calibration, statistics, and optimization barriers. | Not selected |
| **B. Google Benchmark (`vcpkg`) for Micro + dedicated C++ Macro + Live Wire + unified `bench.py` adapter** | Add `benchmark` to `vcpkg.json` for industry-standard C++ microbenchmarks; dedicated C++ `rocksql_bench_macro` for embedded SQL/HTAP; `pgbench`/wire driver; `bench.py` normalizes all 3 layers into one JSON schema for baseline diff & profiling. | Industry-standard `BENCHMARK()` ergonomics & statistical calibration for Micro; native engine telemetry & P99 concurrency for Macro; small JSON normalization adapter (~50 lines) in `bench.py` and one new `vcpkg` dependency. | **Selected** (user confirmed adding `benchmark` dependency is welcome) |
| **C. C++ Micro + Pure-Python PG-wire Macro** | Skip C++ Macro runner and drive all SQL workloads from Python `psycopg`. | Fast to script, but client/TCP overhead distorts high-QPS OLTP, prevents clean single-process CPU profiling, and loses direct `RootMemoryPool`/`CooperativeScheduler` inspection. | Rejected (adopted its best idea—external `.sql` files—into Approach B) |

---

## 5. System Architecture

```text
benchmarks/
├── README.md                          # Quick-start guide & workflow cookbook
├── bench.py                           # Unified CLI: run, list, save-baseline, compare, profile
├── lib/                               # Internal Python modules for bench.py (stdlib only)
│   ├── schema.py                      # Unified JSON schema v1 + Google Benchmark / Macro / pgbench adapters
│   ├── compare.py                     # Noise-aware regression diff engine (terminal table + Markdown)
│   ├── wire_runner.py                 # rocksql-server lifecycle + SQL init + pgbench/psycopg runner
│   └── profiler.py                    # macOS `sample` / Linux `perf` + EXPLAIN ANALYZE hotspot extractor
├── micro/                             # Layer 1: Google Benchmark C++ microbenchmarks (3 DAG-layered binaries)
│   ├── bench_storage_runtime.cpp      # RowCodec v2, KeyCodec, DataChunk/RowLayout, SwissTable
│   ├── bench_columnar_exec.cpp        # PAX encodings, PaxSegment read/ZoneMap/LateMat, vector expr kernels
│   └── bench_txn_engine.cpp           # TxnWriteBuffer, LockManager (1..8T), PointExecutor, PlanCache/Optimizer
├── macro/                             # Layer 2: Embedded C++ SQL & HTAP harness (`rocksql_bench_macro`)
│   ├── main.cpp                       # CLI11 entrypoint, dataset lifecycle, JSON output, steady-state profile loop
│   ├── macro_harness.hpp/.cpp         # Timing, warmup, percentiles, EXPLAIN parser, internal telemetry snapshot
│   ├── workload_oltp.cpp              # Point lookup, index range, sync/async WAL group commit, RC vs SSI transfer
│   ├── workload_olap.cpp              # External `.sql` loader, Row vs Columnar parity & timing, wide-table, spill
│   ├── workload_htap.cpp              # Concurrent CooperativeScheduler OLTP P99 under continuous OLAP storm
│   └── sql/                           # External SQL workload definitions (zero-recompile editing)
│       ├── tpch/                      # Schema, generator config, and 8–10 TPC-H-style analytical queries
│       ├── wide_table/                # 50-column selective & full narrow projection queries
│       └── spill/                     # Constrained work_mem hash agg & external merge sort queries
├── wire/                              # Layer 3: Live TCP PostgreSQL wire scripts
│   ├── init_oltp.sql                  # Standard SQL schema + generate_series data load + ANALYZE
│   ├── pgbench_pk_select.sql          # Single-row PK lookup script
│   ├── pgbench_oltp_rw.sql            # Multi-statement balance transfer transaction script
│   └── streaming_bench.py             # psycopg3 (%t) large-result streaming & concurrent connection bench
├── baselines/                         # Named baselines (gitignored except .gitkeep) [Builder/Agent Call]
└── results/                           # Timestamped run JSONs & profile traces (gitignored)
```

---

## 6. Component Specifications

### 6.1 Build System & Presets

- **`vcpkg.json`**: Add `"benchmark"` to `dependencies`.
- **`CMakeLists.txt`**:
  - Add `option(ROCKSQL_BUILD_BENCHMARKS "Build RockSQL benchmark executables" ON)`.
  - When `ROCKSQL_BUILD_BENCHMARKS` is `ON`, `find_package(benchmark CONFIG REQUIRED)` and define 4 executables:
    1. `rocksql_bench_storage_runtime` — links `rocksql_storage`, `rocksql_runtime`, `benchmark::benchmark_main`
    2. `rocksql_bench_columnar_exec` — links `rocksql_execution`, `benchmark::benchmark_main`
    3. `rocksql_bench_txn_engine` — links `rocksql_server`, `benchmark::benchmark_main`
    4. `rocksql_bench_macro` — links `rocksql_server`, `CLI11::CLI11` (defines `ROCKSQL_BENCH_SQL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/macro/sql"`)
  - Convenience meta-target `add_custom_target(rocksql_benchmarks DEPENDS rocksql_bench_storage_runtime rocksql_bench_columnar_exec rocksql_bench_txn_engine rocksql_bench_macro rocksql-server)`.
  - None of the benchmark targets are added to `add_test()` / `ctest`.
  - Keep `-Wall -Wextra -Wpedantic` on all benchmark targets.
- **`CMakePresets.json`**:
  - Add `bench` configure & build preset (`binaryDir: "${sourceDir}/build-bench"`, `CMAKE_BUILD_TYPE=RelWithDebInfo`, `CMAKE_CXX_FLAGS="-O3 -g -fno-omit-frame-pointer"`, `ROCKSQL_BUILD_BENCHMARKS=ON`).
  - Set `ROCKSQL_BUILD_BENCHMARKS=OFF` in `asan-ubsan` and `tsan` configure presets so sanitizer builds stay fast and avoid ABI mismatches with prebuilt vcpkg `libbenchmark.a`.
- **`.gitignore`**: Ignore `benchmarks/results/` and `benchmarks/baselines/*.json` (keep `benchmarks/baselines/.gitkeep`).  
  *(Our call: hardware-specific local benchmark JSON files should not clutter git history; users can still back up or commit a specific file explicitly with `git add -f` if ever desired.)*

---

### 6.2 Layer 1: C++ Microbenchmarks (`benchmarks/micro/`)

Built with Google Benchmark (`benchmark/benchmark.h`). All benchmarks use `benchmark::DoNotOptimize` / `benchmark::ClobberMemory`, register deterministic inputs outside the timed loop (`for (auto _ : state)`), and report `state.SetItemsProcessed(...)` / `state.SetBytesProcessed(...)` plus relevant `state.counters`.

Initial benchmark matrix (curated around RockSQL's highest-leverage hot paths):

| Binary | Link Boundary | Benchmark Groups |
| :--- | :--- | :--- |
| `rocksql_bench_storage_runtime` | `rocksql_storage` + `rocksql_runtime` | • `RowCodec/Encode` & `RowCodec/DecodeFull` & `RowCodec/DecodeProjected` (5-col vs 50-col wide row)<br>• `KeyCodec/EncodeDecodePK` & `KeyCodec/EncodeDecodeComposite` (`INT8`, `TEXT`, `NUMERIC`)<br>• `TupleDataCollection/AppendAndScan` (`RowLayout` + `CompactStringSlot`)<br>• `SwissTable/Build` & `SwissTable/ProbeHit` & `SwissTable/ProbeMiss` (1K / 64K / 512K keys) |
| `rocksql_bench_columnar_exec` | `rocksql_execution` | • `PaxCodec/EncodeDecode` across all 5 encodings (`RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`) × compression (`NONE`, `LZ4`, `ZSTD`)<br>• `PaxSegment/FullScan` vs `PaxSegment/ZoneMapPruned` vs `PaxSegment/LateMaterialize` (46 skipped cols)<br>• `VectorExpr/EvalArithmetic` & `VectorExpr/EvalFilter` (1024-row `DataChunk`) |
| `rocksql_bench_txn_engine` | `rocksql_server` | • `TxnWriteBuffer/Put` & `TxnWriteBuffer/PointLookup` (100 / 10K buffered keys)<br>• `LockManager/WeakMdlAndRowLock` (`Threads(1)`, `Threads(4)`, `Threads(8)`)<br>• `PointExecutor/PkLookup` vs full pipeline lookup (in-memory hot RocksDB block cache)<br>• `PlanCache/LookupHit` & `Optimizer/PlanJoinQuery` (cold compile vs cached dispatch) |

Execution via `bench.py`: invokes each binary with `--benchmark_format=json --benchmark_out=<tmp> --benchmark_repetitions=<N> --benchmark_min_time=<scale_time>` (e.g., `quick`: 0.1s × 3 reps; `standard`: 0.5s × 5 reps; `large`: 1.0s × 7 reps).

---

### 6.3 Layer 2: C++ Embedded Macro Suite (`benchmarks/macro/`)

`rocksql_bench_macro` directly hosts `Database` + `Session` + `CooperativeScheduler` in-process, giving zero network noise, direct access to `RootMemoryPool`, `ColumnarManager`, and `EXPLAIN (ANALYZE, BUFFERS)` telemetry, and clean single-process CPU profiling.

#### CLI Contract (`rocksql_bench_macro`)
- `--suite oltp|olap|htap|all` (default: `all`)
- `--scale quick|standard|large` (default: `standard`)
- `--filter <regex>` (matches benchmark case ID, e.g. `olap/tpch_q06.*`)
- `--storage row|columnar|both` (for OLAP cases; default: `both`)
- `--warmup <N>` / `--runs <N>` (defaults scale-dependent: e.g. `quick` 1+3, `standard` 2+5, `large` 2+7)
- `--threads <N>` (OLTP/HTAP concurrency; defaults to `1,4,8` sweep or explicit value)
- `--data-dir <path>` + `--reuse-data` (reuses preloaded DB directory keyed by `suite+scale+schema_hash` so repeated edit-compile-bench loops skip loading)
- `--explain` (runs one `EXPLAIN (ANALYZE, BUFFERS)` pass outside the timed runs and emits top operators + storage/PAX counters into JSON)
- `--steady-seconds <S>` (loops the filtered single benchmark for `S` seconds so `bench.py profile` can attach `sample`/`perf` cleanly without measuring setup/teardown)
- `--json-out <path>`

#### Scale Presets (Target Runtime: `quick` ~15–30s, `standard` ~1–3min, `large` ~5–10min)

| Workload | `quick` | `standard` | `large` |
| :--- | :--- | :--- | :--- |
| **OLTP** (`accounts` table) | 50K rows, 2s/case | 200K rows, 5s/case | 1M rows, 10s/case |
| **OLAP TPC-H** (`lineitem` rows) | ~120K rows (~SF0.02) | ~600K rows (~SF0.1) | ~3M rows (~SF0.5) |
| **OLAP Wide Table** (50 cols: 4 narrow + 46 TEXT) | 20,480 rows (5 RGs) | 65,536 rows (16 RGs) | 262,144 rows (64 RGs) |
| **OLAP Spill** (`work_mem = 2MiB`) | 100K rows | 500K rows | 2M rows |
| **HTAP Isolation** | 3s storm | 10s storm | 30s storm |

*(Our call: exact row counts above are calibrated to fit Apple Silicon local dev RAM and finish `quick` under ~30 seconds; the builder may tune minor constants during bring-up if a specific scale runs noticeably outside these target envelopes.)*

#### Workload Suites
1. **OLTP (`oltp/*`)**:
   - `oltp/pk_point_select_1t`, `oltp/pk_point_select_4t`, `oltp/pk_point_select_8t` (zero-pipeline `PointExecutor` + cached plan)
   - `oltp/secondary_index_range_4t` (selective range scan over secondary index)
   - `oltp/pk_update_sync_wal_1t`, `oltp/pk_update_sync_wal_8t` (`sync_wal=true`, exercises 3-stage Leader-Follower group commit)
   - `oltp/pk_update_async_wal_8t` (`sync_wal=false`, isolates CPU/MVCC write overhead from fsync)
   - `oltp/txn_transfer_rc_4t` & `oltp/txn_transfer_ssi_4t` (multi-statement `BEGIN; SELECT; UPDATE; UPDATE; COMMIT;` comparing `READ COMMITTED` vs `SERIALIZABLE` SSI).
     - *[Agent Call — Contention Model]*: Multi-threaded transfer cases partition account IDs into **disjoint per-thread stripes** (`thread_id * stride + local_id`, matching `htap_p99_isolation_test.cpp`) with canonical pair ordering. This keeps `error_count == 0` with zero `40001`/`40P01` retry jitter, cleanly isolating RC vs. SSI SIREAD tracking and commit-validation CPU cost for regression tracking.
   - Primary metric: `ops_per_sec` (higher is better); secondary metrics in JSON: `p50_ms`, `p95_ms`, `p99_ms`, `max_ms`, `error_count`, `block_cache_hit_ratio`.
2. **OLAP (`olap/*`, `.sql` files in `benchmarks/macro/sql/`)**:
   - **TPC-H-style suite (`benchmarks/macro/sql/tpch/`)**: 8–10 representative analytical queries covering:
     - `tpch_q01`: full scan + arithmetic + multi-agg group by
     - `tpch_q03`: 3-way join + filter + group by + TopN
     - `tpch_q04`: correlated `EXISTS` semi-join + group by
     - `tpch_q05`: 5-way join + group by (DPhyp join ordering)
     - `tpch_q06`: selective range filter + sum (ZoneMap pruning showcase)
     - `tpch_q10`: 4-way join + string/numeric agg + TopN
     - `tpch_q17`: correlated scalar subquery decorrelation
     - `tpch_q18`: large hash agg + `HAVING` + join
     - `tpch_window_topn`: `ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)` (`PartitionedTopN` & window engine)
   - Every OLAP table is created with `WITH (columnar_replica = on, columnar_compression = 'zstd')`, flushed via `VACUUM` / `ANALYZE` before timed runs, and each query executes under both `SET enable_columnar_scan = off` (`*/row`) and `SET enable_columnar_scan = on` (`*/columnar`) with deterministic result-count/checksum parity validation.
   - **Wide-table PAX suite (`benchmarks/macro/sql/wide_table/`)**: 50-column table (`wide_selective_agg`, `wide_full_narrow_agg`), reporting Row vs. Columnar speedup and I/O reduction (`storage_read_bytes` vs `pax_bytes`).
   - **Spill suite (`benchmarks/macro/sql/spill/`)**: `spill_hash_agg`, `spill_external_sort` under constrained `work_mem`, tracking `median_ms`, `spill_bytes`, and `peak_mem_bytes`.
   - Primary metric: `median_ms` (lower is better); counters: `pax_bytes`, `storage_read_bytes`, `io_wait_ms`, `cache_hit_ratio`, `peak_mem_bytes`, `explain_top_ops`.
3. **HTAP Mixed Isolation (`htap/*`)**:
   - Runs concurrent OLTP (`sync_wal=true` PK reads + updates on `L0_OLTP`) first in isolation (baseline) and then concurrently with continuous wide-table + TPC-H OLAP scans (`L2_OLAP` + unanalyzed/in-txn demotion mix) through `CooperativeScheduler`.
   - Primary metrics: `htap/oltp_under_load_p99_ms` (lower is better), `htap/oltp_p99_overhead_ratio`, `htap/oltp_under_load_ops_per_sec`, `htap/olap_qpm`; verifies zero errors and zero resident `QueryCurrentBytes()` leak on teardown.

---

### 6.4 Layer 3: Live TCP PostgreSQL Wire Suite (`benchmarks/wire/`)

Orchestrated by `benchmarks/lib/wire_runner.py`:
1. Starts `rocksql-server` on an ephemeral localhost port (`--host 127.0.0.1 --port <free_port> --data-dir <dir> --sync-wal false`), waits until ready, and guarantees clean `SIGTERM` shutdown on exit.
2. Initializes the OLTP benchmark table via `benchmarks/wire/init_oltp.sql` (standard SQL `CREATE TABLE` + `INSERT ... generate_series` + `ANALYZE` — explicitly bypassing `pgbench -i`).
3. Runs `pgbench` (checked at runtime; skipped with clear install hint if missing) in custom-script mode (`-n -f ... -T <duration> -c <clients> -j <threads>`):
   - `wire/pgbench_pk_select_simple_c4` (`-M simple`)
   - `wire/pgbench_pk_select_prepared_c4` & `_c16` (`-M prepared`, tests `PlanCacheManager` + fused point-query wire path)
   - `wire/pgbench_oltp_rw_async_c4` & `_c16` (`-M prepared`, multi-statement read-write transfer with `--sync-wal false`)
   - *[Agent Call — Wire Isolation & Contention]*: Because RockSQL defaults to `REPEATABLE READ`, `pgbench_oltp_rw.sql` explicitly opens `BEGIN ISOLATION LEVEL READ COMMITTED;` (matching PostgreSQL's native `pgbench` default) and partitions updates across disjoint `:client_id` account stripes with canonical ID ordering so concurrent runs measure clean throughput with zero `40001`/`40P01` failures.
4. Runs `benchmarks/wire/streaming_bench.py` via `.venv/bin/python` (`psycopg3` with `%t` text format):
   - `wire/streaming_fetch_100k` (measures sustained PG v3 wire row-serialization throughput & `PortalSuspended` streaming latency).
5. *[Agent Call — Durable Wire Pass]*: Cleanly restarts `rocksql-server` once against the **same preloaded data directory** with `--sync-wal true` (startup-only flag, ~100 ms reopen) and runs `wire/pgbench_oltp_rw_sync_c16` so the suite captures both pure wire/MVCC overhead (`--sync-wal false`) and true durable TCP group-commit TPS (`--sync-wal true`) without macOS APFS `F_FULLFSYNC` masking wire-layer regressions.
6. Parses TPS, latency mean/stddev (and percentiles from `pgbench --log` or `psycopg` samples) into the unified JSON schema.

---

### 6.5 Unified JSON Schema, Baseline Comparison & Hotspot Profiling (`benchmarks/bench.py`)

#### Unified Result Schema (`schema_version = 1`)
Every `bench.py run` merges Micro, Macro, and Wire outputs into one self-contained JSON artifact under `benchmarks/results/<YYYYMMDD-HHMMSS>_<shortsha>_<scale>.json`:

```json
{
  "schema_version": 1,
  "metadata": {
    "timestamp_utc": "2026-12-10T01:30:00Z",
    "git_sha": "469c916...",
    "git_branch": "main",
    "git_dirty": false,
    "build_preset": "bench",
    "compiler": "AppleClang 16.0",
    "os": "macOS-15.x",
    "arch": "arm64",
    "cpu_brand": "Apple M3 Max",
    "cpu_cores": 14,
    "scale": "standard",
    "resource_profile": "full",
    "command": "bench.py run --suite all --scale standard"
  },
  "benchmarks": [
    {
      "id": "olap/tpch_q06/columnar",
      "layer": "macro",
      "suite": "olap",
      "unit": "ms",
      "primary_metric": "median",
      "lower_is_better": true,
      "stats": {
        "median": 4.12,
        "mean": 4.18,
        "p50": 4.12,
        "p95": 4.45,
        "p99": 4.52,
        "min": 3.98,
        "max": 4.52,
        "stddev": 0.16,
        "cv_pct": 3.8,
        "iterations": 5
      },
      "counters": {
        "pax_bytes": 524288,
        "storage_read_bytes": 0,
        "io_wait_ms": 0.31,
        "cache_hit_ratio": 0.99,
        "peak_mem_bytes": 1048576
      },
      "explain_top_ops": [
        {"op": "ColumnarScan on lineitem", "time_ms": 2.91, "rows": 11420},
        {"op": "HashAggregate", "time_ms": 0.88, "rows": 1}
      ]
    }
  ]
}
```

*(For Google Benchmark Micro entries, `schema.py` extracts the `aggregate_name == "median"` / `"mean"` / `"stddev"` / `"cv"` summary records from `--benchmark_repetitions`, converting `real_time` to `ns` or `us` and copying `bytes_per_second` / `items_per_second` / custom counters into `counters`.)*

#### CLI Subcommands (`python3 benchmarks/bench.py`)
1. **`run`**:
   - `--suite micro|macro|wire|all` (default: `all`)
   - `--scale quick|standard|large` (default: `standard`)
   - `--filter <regex>`
   - `--preset bench|default` (default: `bench`, auto-falling back or warning if `build-bench` is unbuilt; optional `--build` flag to run `cmake --build` first)
   - `--repeat <N>` (override repetitions)
   - `--reuse-data` (reuse preloaded Macro/Wire data dir across rapid optimization runs)
   - `--explain` (enable `EXPLAIN (ANALYZE, BUFFERS)` capture in Macro; default `on` for OLAP)
   - `--save <baseline_name>` (also save result as named baseline)
   - `--compare <baseline_or_file>` (immediately print diff against a baseline after running)
2. **`list`**: Lists named baselines in `benchmarks/baselines/` and recent runs in `benchmarks/results/` with timestamp, git SHA, scale, and benchmark count.
3. **`save-baseline <name> [result_json]`**: Saves the specified run (default: `latest`) into `benchmarks/baselines/<name>.json`.
4. **`compare <base> <cand> [--threshold 5.0] [--noise-cv 10.0] [--filter <regex>] [--markdown <file>]`**:
   - Accepts either a baseline name (`main`), `latest`, `prev`, or a file path.
   - Warns prominently in the header if `build_preset`, `scale`, `resource_profile`, or `cpu_brand` differ between `<base>` and `<cand>`.
   - Status classification per benchmark:
     - **`NOISY`**: either base or candidate `cv_pct > noise_cv` (still prints delta, avoids false alarms).
     - **`REGRESSION`**: change worse than `threshold`% (respecting `lower_is_better`).
     - **`IMPROVEMENT`**: change better than `threshold`%.
     - **`UNCHANGED`**: within `±threshold`%.
   - Also highlights counter regressions (e.g., `pax_bytes` or `storage_read_bytes` jumped >10%, or `p99` latency jumped >15%).
   - Prints a crisp terminal table + summary counts; optional `--markdown` writes a shareable report.
5. **`profile <micro|macro> <filter> [--duration 5] [--preset bench]`**:
   - For `macro`: first runs `EXPLAIN (ANALYZE, BUFFERS)` and prints the full plan plus Top-5 slowest operators sorted by wall time.
   - Launches the target benchmark in steady-state mode (`--steady-seconds` for Macro; `--benchmark_min_time=<S>s` for Micro), attaches `/usr/bin/sample <pid> <duration> -file <out>` on macOS (or `perf record`/`perf report` on Linux), saves the trace under `benchmarks/results/profiles/`, and parses/prints the **Top-15 hot C++ frames** (filtered/highlighted for `rocksql::` symbols) right in the terminal.
6. **`clean [--all]`**: Removes temporary benchmark scratch dirs (`benchmarks/results/.tmp_*`), reusable dataset cache (`benchmarks/results/.data_cache/`), and optionally (`--all`) historical runs/profiles (never deletes `benchmarks/baselines/`).

---

### 6.6 Resource Safety Nets vs. Optional Throttle Mode

To guarantee both **unthrottled, true peak performance by default** and **zero risk of an unstoppable/OOM/disk-full host**, safety controls are split cleanly into two tiers:

#### Tier 1: Zero-Overhead Safety Nets (Always On — Zero Impact on Peak Performance)
These mechanisms never touch normal throughput or latency; they only activate on abort, timeout, or genuine runaway leaks:
1. **Instant, Guaranteed `Ctrl-C` Abort**:
   - Every subprocess (`rocksql_bench_*`, `rocksql-server`, `pgbench`, `sample`) runs in its own POSIX process group (`start_new_session=True`).
   - `rocksql_bench_macro` installs `SIGINT`/`SIGTERM` handlers that set an atomic stop flag and cancel active `Session` queries immediately.
   - On first `Ctrl-C`, `bench.py` sends `SIGTERM` to all active child process groups and waits up to **3 seconds**; if still alive (or on a second `Ctrl-C`), it escalates immediately to `SIGKILL` via `os.killpg()`, guaranteeing **0 orphaned processes** and **100% scratch-dir cleanup**.
2. **Hard Wall-Clock & Statement Timeouts**:
   - Macro sessions set a generous runaway-only `statement_timeout_ms` (`60_000` ms for `quick`/`standard`, `180_000` ms for `large`), and `bench.py` enforces a per-suite wall-clock ceiling (`quick`: 180s, `standard`: 600s, `large`: 1800s; overridable via `--timeout`).
3. **High-Water-Mark Emergency Watchdog & Pre-Flight Disk Check**:
   - Before starting, `bench.py` checks `shutil.disk_usage()` and refuses to run if free space is `< 5 GiB` (`< 10 GiB` for `large`, configurable via `--min-free-disk-gb`).
   - While running, a lightweight 1 Hz supervisor checks child process-group RSS and scratch-dir size against **emergency runaway thresholds only**: `RSS > 75% of host RAM` (sustained 2s) or scratch dir `> 16 GiB` (`32 GiB` for `large`), plus engine `temp_file_limit_bytes = 8 GiB` (except spill tests which remain bounded by their dataset). Normal runs stay far below these ceilings with **zero throttling**.
   - Non-reused runs store DB files in `benchmarks/results/.tmp_run_<pid>/`, unconditionally removed in `finally` on normal exit, error, timeout, or `Ctrl-C`. Reusable caches (`--reuse-data`) live under `benchmarks/results/.data_cache/` and can be wiped anytime via `bench.py clean`.

#### Tier 2: Full-Speed Default vs. Optional `--safe` Background Mode
- **Default (`--resource-profile full`) — True Unthrottled Performance**:
  - **No `nice` penalty**, **no artificial 50% core cap**, **no RocksDB I/O rate throttle** (`rocksdb_rate_limit_bytes_per_sec = 0`).
  - Uses RockSQL's real production memory model (`total_memory_budget_bytes = RAM / 2`, matching standalone `rocksql-server` defaults) and full hardware concurrency (`worker_threads = 0` auto, `olap_max_cores = 0` auto = `compute_cores / 2` as in production HTAP governance).
  - Bounded runtime comes naturally from finite scale tiers (`quick` ~15–30s, `standard` ~1–3min), while Tier 1 guarantees instant `Ctrl-C` stopping and emergency OOM/disk protection.
- **Optional `--safe` (`--resource-profile safe`) — Gentle Background Mode**:
  - For running benchmarks while coding or in meetings without disturbing desktop responsiveness: caps `--max-cores` to `min(8, max(2, floor(cpu_cores * 0.5)))`, spawns with `nice +10`, caps `total_memory_budget_bytes` to `min(2 GiB, RAM * 25%)`, and caps `rocksdb_rate_limit_bytes_per_sec` to `200 MiB/s`.
  - Recorded as `"resource_profile": "safe"` in JSON metadata; `bench.py compare` explicitly warns if comparing `full` against `safe`.
  - Individual overrides (`--max-cores`, `--max-memory-mb`, `--timeout`) are always available for targeted scaling experiments.

---

## 7. Verification & Acceptance Criteria

Before considering the implementation complete:
1. `cmake --preset bench && cmake --build build-bench --target rocksql_benchmarks -j` builds cleanly with zero warnings (`-Wall -Wextra -Wpedantic`).
2. `python3 scripts/check_layer_deps.py` passes with 0 SCCs and 0 firewall regressions.
3. `ctest --test-dir build --output-on-failure -LE e2e -j` remains green and does **not** run benchmark targets.
4. `python3 benchmarks/bench.py run --suite all --scale quick --save smoke_base` runs Micro + Macro + Wire end-to-end with zero SQL/parity errors and writes a valid unified JSON file.
5. `python3 benchmarks/bench.py compare smoke_base latest` produces a clean comparison table with zero regressions against itself.
6. `python3 benchmarks/bench.py profile macro olap/tpch_q06/columnar --duration 3` outputs both the `EXPLAIN (ANALYZE, BUFFERS)` operator breakdown and sampled `rocksql::` hot frames.
7. Guardrail verification: sending `SIGINT` mid-run cleanly terminates all child processes (0 orphan `rocksql-server`/`pgbench`) and removes temporary data directories; exceeding `--timeout` or `--min-free-disk-gb` triggers clean fail-fast abort with cleanup.
8. Python code under `benchmarks/` passes `.venv/bin/ruff check benchmarks && .venv/bin/ruff format --check benchmarks`.

---

## 8. Left to the Builder

The implementation planner / builder may settle the following details without further user round-trips:
- Exact deterministic RNG seeds and synthetic data distributions for OLTP, TPC-H-style tables, and 50-column wide tables (provided all queries return non-empty, realistic row counts and trigger ZoneMap pruning / joins / spill as intended).
- Exact C++ helper structure inside `benchmarks/macro/` and exact Google Benchmark parameter grids (`->Arg(...)`, `->Threads(...)`).
- Exact ANSI color formatting, column widths, and `sample` call-tree text parser implementation inside `benchmarks/lib/`.
- Whether `bench.py` auto-discovers `pgbench` via `PATH` + `/opt/homebrew/bin/pgbench` fallback.
