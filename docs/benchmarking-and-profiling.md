# RockSQL Benchmarking and Profiling

RockSQL includes a local, three-layer benchmarking, noise-aware regression diffing, and native CPU/operator profiling framework rooted under [`benchmarks/`](../benchmarks/README.md). It is designed for longitudinal commit-to-commit regression tracking, internal architectural comparisons (`ROW_ROCKSDB` vs. `COLUMNAR_PAX`, `READ COMMITTED` vs. `SERIALIZABLE` SSI, TCP vs. Unix Domain Sockets, sync vs. async WAL), and repeatable hotspot discovery across C++ micro-kernels, embedded SQL/HTAP workloads, and live PostgreSQL v3 wire concurrency.

See also: [System Architecture](architecture.md), [Development and Conventions](development-and-conventions.md), [Operations and Observability](operations-and-observability.md), [Server and Wire Protocol](server-and-wire-protocol.md), [Benchmarks Quickstart](../benchmarks/README.md).

---

## 1. Three-Layer Benchmark Architecture

All three layers are orchestrated by a single zero-dependency Python 3 CLI (`benchmarks/bench.py`) that normalizes Google Benchmark JSON, embedded C++ Macro JSON, and live `pgbench`/`psycopg3` outputs into one unified Schema v1 document for baseline comparison and profiling.

```text
                        ┌──────────────────────────────────────────────┐
                        │  benchmarks/bench.py (Python 3 stdlib CLI)   │
                        │  run | list | save-baseline | compare |      │
                        │  profile | clean                             │
                        └──────────────────────┬───────────────────────┘
                                               │
            ┌──────────────────────────────────┼──────────────────────────────────┐
            ▼                                  ▼                                  ▼
 ┌─────────────────────┐           ┌───────────────────────┐          ┌───────────────────────┐
 │ Layer 1: Micro      │           │ Layer 2: Macro        │          │ Layer 3: Live Wire    │
 │ (Google Benchmark)  │           │ (rocksql_bench_macro) │          │ (wire_runner.py)      │
 │ • storage_runtime   │           │ • Embedded Database   │          │ • Live rocksql-server │
 │ • columnar_exec     │           │   + Session + MLFQ    │          │ • TCP (--port 0) &    │
 │ • txn_engine        │           │ • OLTP / OLAP / HTAP  │          │   UDS (/tmp/rsql_*)   │
 │ • vector_hnsw       │           │ • External .sql files │          │ • pgbench + psycopg3  │
 │ • bm25_search       │           │                       │          │                       │
 │ (5 DAG binaries)    │           │                       │          │                       │
 └──────────┬──────────┘           └───────────┬───────────┘          └───────────┬───────────┘
            │                                  │                                  │
            └──────────────────────────────────┼──────────────────────────────────┘
                                               ▼
                        ┌──────────────────────────────────────────────┐
                        │  benchmarks/lib/                             │
                        │  • supervisor.py : pgid / SIGTERM->SIGKILL / │
                        │                    1 Hz RSS & disk watchdog  │
                        │  • schema.py     : Schema v1 JSON + latest/  │
                        │                    prev pointers & baselines │
                        │  • compare.py    : CV%-gated diff + counter  │
                        │                    & metadata alerts         │
                        │  • profiler.py   : EXPLAIN ANALYZE Top-5 +   │
                        │                    macOS sample / Linux perf │
                        └──────────────────────────────────────────────┘
```

### Repository Directory Layout

```text
benchmarks/
├── README.md                          # Quick-start commands & troubleshooting cookbook
├── bench.py                           # Unified CLI entrypoint (Python 3 stdlib only)
├── lib/
│   ├── schema.py                      # Unified Schema v1 adapters, metadata & baseline store
│   ├── compare.py                     # Noise-aware regression diff engine (terminal & Markdown)
│   ├── wire_runner.py                 # rocksql-server lifecycle, SQL init & pgbench/psycopg runner
│   ├── profiler.py                    # EXPLAIN (ANALYZE, BUFFERS) + macOS sample / Linux perf
│   └── supervisor.py                  # POSIX process-group isolation, timeouts & 1 Hz watchdog
├── micro/                             # Layer 1: Google Benchmark suites (5 DAG-layered binaries)
│   ├── bench_storage_runtime.cpp      # RowCodec, KeyCodec, TupleDataCollection, SwissTable
│   ├── bench_columnar_exec.cpp        # PaxCodec matrix, PaxSegment scans, VectorExpr kernels
│   ├── bench_txn_engine.cpp           # TxnWriteBuffer, LockManager, PointExecutor, PlanCache
│   ├── bench_vector_hnsw.cpp          # HNSW graph build/search & FP16/SQ8/BQ quantized kernels
│   └── bench_bm25_search.cpp          # BM25/BM25F segment postings, WAND & Jieba tokenization
├── macro/                             # Layer 2: Embedded C++ SQL & HTAP harness
│   ├── main.cpp                       # CLI11 entrypoint, signal handling, summary & JSON output
│   ├── macro_harness.hpp/.cpp         # Timing, warmup, percentiles, EXPLAIN parser, guardrails
│   ├── workload_oltp.cpp              # Point select, index range, sync/async WAL, RC vs SSI
│   ├── workload_olap.cpp              # External .sql loader, Row vs Columnar parity & spill
│   ├── workload_htap.cpp              # Concurrent L0_OLTP P99 under continuous L2_OLAP storm
│   └── sql/
│       ├── tpch/                      # 9 TPC-H-style analytical queries (zero-recompile)
│       ├── wide_table/                # 2 wide-table 50-column projection & filter queries
│       └── spill/                     # 2 constrained work_mem = 2MiB spill queries
├── wire/                              # Layer 3: Live PG v3 wire SQL & streaming scripts
│   ├── init_oltp.sql                  # Standard SQL schema + generate_series load + ANALYZE
│   ├── pgbench_pk_select.sql          # Single-row PK lookup script
│   ├── pgbench_oltp_rw.sql            # Striped READ COMMITTED transfer script
│   └── streaming_bench.py             # psycopg3 (%t text binding) 100K-row streaming bench
├── tests/                             # Python unit tests (pytest + ruff) for benchmarks/lib/
├── baselines/                         # Named Schema v1 baseline JSONs (gitignored *.json)
└── results/                           # Timestamped run JSONs, profiles/, .data_cache/ (gitignored)
```

---

## 2. Build System & CMake Integration

Benchmark targets are local-only engineering binaries governed by `ROCKSQL_BUILD_BENCHMARKS` (`CMakeLists.txt`, `CMakePresets.json`, `vcpkg.json`):

- **Dependency**: `"benchmark"` (Google Benchmark) is declared in `vcpkg.json` and resolved via `find_package(benchmark CONFIG REQUIRED)` only when `ROCKSQL_BUILD_BENCHMARKS=ON`.
- **Preset Matrix**:
  - `bench` preset (`build-bench/`): `RelWithDebInfo` with `CMAKE_CXX_FLAGS="-O3 -g -fno-omit-frame-pointer"` and `ROCKSQL_BUILD_BENCHMARKS=ON`. Frame pointers (`-fno-omit-frame-pointer`) and DWARF debug info (`-g`) guarantee accurate stack unwinding in macOS `/usr/bin/sample` and Linux `perf` without sacrificing `-O3` peak codegen.
  - `default` preset (`build/`): `ROCKSQL_BUILD_BENCHMARKS=ON` (`-O2 -g`). When `--preset` is omitted and `build-bench/` has not been built yet, `bench.py` falls back to `build/` with a warning (or pass `--build` to configure and compile `build-bench/` automatically).
  - `asan-ubsan` (`build-asan/`) and `tsan` (`build-tsan/`): Explicitly set `ROCKSQL_BUILD_BENCHMARKS=OFF` to keep sanitizer loops fast and prevent ABI/instrumentation mismatches against prebuilt vcpkg `libbenchmark.a`.
- **Targets & Compile Isolation**:
  - Six benchmark executables (`5` micro + `1` macro) plus the `rocksql_benchmarks` convenience meta-target (which also depends on `rocksql-server` for Layer 3 Wire):

| Target | Source(s) | Link Boundary | Extra Definitions / Notes |
| :--- | :--- | :--- | :--- |
| `rocksql_bench_storage_runtime` | `benchmarks/micro/bench_storage_runtime.cpp` | `rocksql_storage`, `benchmark::benchmark_main` | Fast leaf rebuilds; `-Wall -Wextra -Wpedantic` |
| `rocksql_bench_columnar_exec` | `benchmarks/micro/bench_columnar_exec.cpp` | `rocksql_execution`, `benchmark::benchmark_main` | Covers `src/columnar/` + vectorized exprs |
| `rocksql_bench_txn_engine` | `benchmarks/micro/bench_txn_engine.cpp` | `rocksql_server`, `benchmark::benchmark_main` | Embedded engine, lock/txn/cache hot paths |
| `rocksql_bench_vector_hnsw` | `benchmarks/micro/bench_vector_hnsw.cpp` | `rocksql_execution`, `benchmark::benchmark_main` | Covers `src/vector_index/` HNSW & quantization |
| `rocksql_bench_bm25_search` | `benchmarks/micro/bench_bm25_search.cpp` | `rocksql_execution`, `benchmark::benchmark_main` | Covers `src/text/` + `src/text_index/` BM25 |
| `rocksql_bench_macro` | `benchmarks/macro/{main,macro_harness,workload_oltp,workload_olap,workload_htap}.cpp` | `rocksql_server`, `CLI11::CLI11` | Defines `ROCKSQL_BENCH_SQL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/macro/sql"` |
| `rocksql_benchmarks` | Custom meta-target | Depends on core benchmark binaries + `rocksql-server` | Single-command build: `cmake --build build-bench --target rocksql_benchmarks -j` |

- **Zero Test or DAG Pollution**: None of the benchmark binaries are registered with `add_test()` / `ctest`. Because all benchmark code lives strictly under `benchmarks/` outside `src/`, `python3 scripts/check_layer_deps.py` remains completely unaffected (0 SCCs, 0 public-header isolation regressions).

---

## 3. Layer 1: Microbenchmarks (Google Benchmark)

Layer 1 isolates RockSQL's highest-leverage C++ internal hot paths using Google Benchmark (`<benchmark/benchmark.h>`), partitioned across layer-isolated binaries aligned to RockSQL's 6-library / 18-module acyclic DAG so optimizing a leaf codec does not require relinking `rocksql_server`.

### Curated Microbenchmark Matrix

| Binary | Subsystem | Registered Benchmarks |
| :--- | :--- | :--- |
| `rocksql_bench_storage_runtime` | `RowCodec` | `BM_RowCodec_EncodeLiveRow`, `BM_RowCodec_LiveRowBuilder`, `BM_RowCodec_DecodeFull`, `BM_RowCodec_DecodeProjectedNarrow`, `BM_RowCodec_ForEachProjectedNarrow` (narrow 5-col vs. wide 50-col rows) |
| `rocksql_bench_storage_runtime` | `KeyCodec` | `BM_KeyCodec_EncodeDecodePkInt8`, `BM_KeyCodec_EncodeDecodeComposite` (`INT8`, `TEXT`, `NUMERIC`) |
| `rocksql_bench_storage_runtime` | `TupleDataCollection` | `BM_TupleDataCollection_AppendAndScan` (`RowLayout` + `CompactStringSlot`) |
| `rocksql_bench_storage_runtime` | `SwissTable` | `BM_SwissTable_Build`, `BM_SwissTable_ProbeHit`, `BM_SwissTable_ProbeMiss` (`1K` / `64K` / `512K` keys) |
| `rocksql_bench_columnar_exec` | `PaxCodec` | `PaxCodec/Encode*` & `PaxCodec/Decode*` across all 5 encodings (`RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`) × compression (`NONE`, `LZ4`, `ZSTD`) |
| `rocksql_bench_columnar_exec` | `PaxSegment` | `PaxSegmentFixture/FullScan`, `PaxSegmentFixture/ZoneMapPruned`, `PaxSegmentFixture/LateMaterialize` (46 skipped payload columns) |
| `rocksql_bench_columnar_exec` | `VectorExpr` | `VectorExpr/ArithmeticInt8`, `VectorExpr/ArithmeticFloat8`, `VectorExpr/Filter` (1,024-row `DataChunk`) |
| `rocksql_bench_txn_engine` | `TxnWriteBuffer` | `BM_TxnWriteBuffer_Put`, `BM_TxnWriteBuffer_Lookup` (`100` / `10K` buffered keys) |
| `rocksql_bench_txn_engine` | `LockManager` | `LockManagerFixture/WeakMdlAndRowLock` (`Threads(1)`, `Threads(4)`, `Threads(8)`) |
| `rocksql_bench_txn_engine` | `PointExecutor` | `PointExecutorFixture/PkLookupFastPath` vs. `PointExecutorFixture/PkLookupPipeline` (warm in-memory RocksDB block cache) |
| `rocksql_bench_txn_engine` | `PlanCache` / `Optimizer` | `PlanCacheJoinFixture/PreparedHit` vs. `PlanCacheJoinFixture/ColdJoinPlan` |

### Invocation Flags & Steady-State Discipline

`bench.py` drives each Layer 1 binary with standardized statistical repetition flags:

```text
<binary> --benchmark_format=json --benchmark_out=<tmp.json> \
         --benchmark_repetitions=<reps> --benchmark_min_time=<min_time> \
         [--benchmark_filter=<regex>]
```

- **Scale calibration**: `quick` runs `0.1s × 3` reps, `standard` runs `0.5s × 5` reps, and `large` runs `1.0s × 7` reps (overridable via `--repeat`).
- **Steady-state scratch & barrier discipline**:
  - Deterministic input buffers are built strictly outside `for (auto _ : state)`.
  - Hot loops guard outputs with `benchmark::DoNotOptimize(...)` / `benchmark::ClobberMemory()` and publish throughput via `state.SetItemsProcessed(...)` and `state.SetBytesProcessed(...)`.
  - In `benchmarks/micro/bench_columnar_exec.cpp`, `BM_PaxCodec_Decode` and `PaxSegmentFixture/{FullScan,ZoneMapPruned,LateMaterialize}` allocate a persistent `PaxDecodeScratch` outside the timed loop (reusing `zstd_dctx`, `raw_io_buf`, `decompressed_buf`, and `dict_views_buf`), and `LateMaterialize` hoists `SelectionVector sel` outside the Mini-Block loop so micro numbers match steady-state `ColumnarScanSession` execution rather than cold scratch allocation.

---

## 4. Layer 2: Macro Engine Benchmarks (`rocksql_bench_macro`)

`rocksql_bench_macro` embeds `Database`, `Session`, `RootMemoryPool`, `ColumnarManager`, and `CooperativeScheduler` directly in-process. This eliminates network jitter, enables direct internal telemetry inspection (`pax_bytes`, `storage_read_bytes`, `spill_bytes`, `peak_mem_bytes`, `QueryCurrentBytes()`), and produces clean single-process CPU profiles.

### CLI Contract (`rocksql_bench_macro`)

| Flag | Values / Default | Purpose |
| :--- | :--- | :--- |
| `--suite` | `oltp\|olap\|htap\|all` (`all`) | Selects embedded workload suites to execute |
| `--scale` | `quick\|standard\|large` (`standard`) | Selects dataset size, run duration, and default warmup/runs |
| `--filter` | `<regex>` | Restricts execution to benchmark IDs matching regex (e.g. `olap/tpch_q06.*`) |
| `--storage` | `row\|columnar\|both` (`both`) | Controls OLAP RowStore (`enable_columnar_scan = off`) vs. PAX Columnar (`on`) runs |
| `--warmup` / `--runs` | Non-negative / positive int | Overrides scale default warmup and measured runs (`quick`: 1+3, `standard`: 2+5, `large`: 2+7) |
| `--threads` | `0..256` (`0` = case default) | Overrides concurrency for OLTP/HTAP workloads |
| `--data-dir` | `<path>` | Persistent database root (empty = scoped temporary directory) |
| `--reuse-data` | boolean flag | Reuses preloaded `<data-dir>/<suite>` when `.bench_fingerprint` matches scale & schema |
| `--explain` / `--no-explain` | boolean flag (`on`) | Runs one `EXPLAIN (ANALYZE, BUFFERS)` pass outside timed runs to extract top operators & I/O counters |
| `--steady-seconds` | `0..86400` (`0`) | Continuously loops a single filtered benchmark for `S` seconds so OS profilers sample pure execution |
| `--resource-profile` / `--safe` | `full\|safe` (`full`) | Selects unthrottled peak profile or gentle background profile (`--safe` shorthand) |
| `--max-cores` / `--max-memory-mb` | integer (`0` = profile default) | Fine-grained overrides for worker thread count and `total_memory_budget_bytes` |
| `--json-out` | `<path>` | Writes raw Layer 2 JSON (`{"suite_layer":"macro","results":[...]}`) consumed by `schema.py` |
| `--sql-dir` | `<path>` (`ROCKSQL_BENCH_SQL_DIR`) | Root directory for external `.sql` OLAP query discovery |

### Scale Presets

| Workload | `quick` (~15–30s) | `standard` (~1–3min) | `large` (~5–10min) |
| :--- | :--- | :--- | :--- |
| **OLTP** (`accounts` table) | `50K` rows, `2s`/case | `200K` rows, `5s`/case | `1M` rows, `10s`/case |
| **OLAP TPC-H** (`lineitem` rows) | `~120K` rows (`~SF0.02`) | `~600K` rows (`~SF0.1`) | `~3M` rows (`~SF0.5`) |
| **OLAP Wide Table** (50 cols: 4 narrow + 46 `TEXT`) | `20,480` rows (`5` RGs) | `65,536` rows (`16` RGs) | `262,144` rows (`64` RGs) |
| **OLAP Spill** (`work_mem = 2MiB`) | `100K` rows | `500K` rows | `2M` rows |
| **HTAP Isolation** (each phase) | `3s` baseline + `3s` storm | `10s` baseline + `10s` storm | `30s` baseline + `30s` storm |
| **OLAP Warmup + Measured Runs** | `1 + 3` | `2 + 5` | `2 + 7` |

### OLTP Suite (`benchmarks/macro/workload_oltp.cpp`)

Measures throughput (`ops_per_sec`, higher is better) alongside `p50_ms`, `p95_ms`, `p99_ms`, `max_ms`, `error_count`, and `block_cache_hit_ratio`:

- **`oltp/pk_point_select_1t`, `_4t`, `_8t`**: Prepared primary-key point lookups exercising zero-pipeline `PointExecutor` and `PlanCacheManager`.
- **`oltp/secondary_index_range_4t`**: Selective range scans over a secondary index across 4 concurrent sessions.
- **`oltp/pk_update_sync_wal_1t`, `_8t`**: Durable `sync_wal = true` primary-key updates exercising the 3-stage Leader-Follower WAL group commit pipeline.
- **`oltp/pk_update_async_wal_8t`**: `sync_wal = false` primary-key updates isolating MVCC, lock manager, and memtable CPU cost from storage `fsync`.
- **`oltp/txn_transfer_rc_4t` & `oltp/txn_transfer_ssi_4t`**: Multi-statement `BEGIN; SELECT; UPDATE; UPDATE; COMMIT;` balance transfers comparing `READ COMMITTED` against `SERIALIZABLE` SSI.
- **Disjoint Stripe Contention Model**: Multi-threaded write and transfer cases partition account IDs into strictly disjoint per-thread stripes (`thread_id * stride + local_id`) and lock/update source/destination pairs in canonical ascending ID order. This enforces `error_count == 0` with zero `40001` (serialization failure) or `40P01` (deadlock) retry jitter, cleanly isolating RC vs. SSI `SIREAD` tracking and commit-validation CPU cost.

### OLAP Suite (`benchmarks/macro/workload_olap.cpp`, `benchmarks/macro/sql/`)

OLAP queries live in standalone `.sql` files discovered dynamically at runtime (sorted within each subdirectory), enabling zero-recompile query iteration. Primary metric is `median_ms` (lower is better), accompanied by `pax_bytes`, `storage_read_bytes`, `io_wait_ms`, `cache_hit_ratio`, `spill_bytes`, `peak_mem_bytes`, and `explain_top_ops`.

| Category | Directory & Files | Queries & Analytical Coverage |
| :--- | :--- | :--- |
| **TPC-H (9 queries)** | `benchmarks/macro/sql/tpch/` | `tpch_q01` (full scan + arithmetic + multi-agg), `tpch_q03` (3-way join + filter + TopN), `tpch_q04` (correlated `EXISTS` semi-join), `tpch_q05` (5-way DPhyp join), `tpch_q06` (selective range ZoneMap pruning), `tpch_q10` (4-way join + string/numeric agg + TopN), `tpch_q17` (correlated scalar subquery decorrelation), `tpch_q18` (large hash agg + `HAVING` + join), `tpch_window_topn` (`ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)` / `PartitionedTopN`) |
| **Wide Table (2 queries)** | `benchmarks/macro/sql/wide_table/` | `wide_selective_agg`, `wide_full_narrow_agg` over a 50-column table (4 narrow + 46 `TEXT`), measuring PAX late-materialization speedup and `storage_read_bytes` vs. `pax_bytes` I/O reduction |
| **Spill (2 queries)** | `benchmarks/macro/sql/spill/` | `spill_hash_agg`, `spill_external_sort` executed under `SET work_mem = '2MB'`, measuring `median_ms`, `spill_bytes`, and `peak_mem_bytes` |

**Parity & Dialect Invariants**:
- All OLAP tables are created `WITH (columnar_replica = on, columnar_compression = 'zstd')` and flushed/analyzed via `VACUUM` + `ANALYZE` prior to timed execution.
- When `--storage both` (default), every query executes under both `SET enable_columnar_scan = off` (`olap/<stem>/row`) and `SET enable_columnar_scan = on` (`olap/<stem>/columnar`) and enforces deterministic row-count and result-checksum parity (`parity_failed > 0` fails the run with non-zero exit code).
- External `.sql` queries use standard RockSQL-supported PostgreSQL 16 syntax (see [SQL Reference](sql-reference.md)): avoid `NATURAL JOIN`, `SELECT DISTINCT ON`, `CREATE TABLE ... PARTITION BY`, and `COPY`, and include an explicit `ORDER BY` on multi-row outputs so Row vs. Columnar parity hashing is deterministic.

### HTAP Mixed Isolation Suite (`benchmarks/macro/workload_htap.cpp`)

Validates `CooperativeScheduler` MLFQ tail-latency isolation under concurrent mixed load:

1. **Phase 1 (Isolated Baseline)**: Measures concurrent `L0_OLTP` (`sync_wal = true` PK reads and striped updates) alone, recording `htap/oltp_baseline_p99_ms`.
2. **Phase 2 (Concurrent HTAP Storm)**: Runs the identical `L0_OLTP` workload concurrently against continuous wide-table and TPC-H analytical scans (`L2_OLAP` plus unanalyzed/in-transaction demotion mix), reporting:
   - `htap/oltp_under_load_p99_ms` (lower is better; with `p50_ms`, `p95_ms`, `max_ms`)
   - `htap/oltp_p99_overhead_ratio` (`under_load_p99 / max(0.01, baseline_p99)`, lower is better)
   - `htap/oltp_under_load_ops_per_sec` (higher is better)
   - `htap/olap_qpm` (analytical queries per minute, higher is better)
3. **Zero-Leak Verification**: Asserts `error_count == 0` across all OLTP and OLAP threads and verifies `RootMemoryPool::QueryCurrentBytes() == 0` after session teardown.

---

## 5. Layer 3: Live Wire Protocol Benchmarks (`wire_runner.py` + `pgbench`)

Layer 3 measures end-to-end PostgreSQL v3 wire framing, Multi-Reactor `PgServer` scaling (`--io-threads`), `RunOnScheduler` hops, Unix Domain Socket vs. loopback TCP transport, durable WAL group commit over sockets, and large result-set streaming (`PortalSuspended`).

### All 12 Layer 3 Wire Cases

| Benchmark ID | Script / Driver | Protocol | Transport | Clients | WAL Mode | Sampling Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `wire/pgbench_pk_select_simple_c4` | `pgbench_pk_select.sql` | `simple` | TCP | `4` | Async (`--sync-wal false`) | `0.1` |
| `wire/pgbench_pk_select_prepared_c4` | `pgbench_pk_select.sql` | `prepared` | TCP | `4` | Async (`--sync-wal false`) | `0.1` |
| `wire/pgbench_pk_select_prepared_c16` | `pgbench_pk_select.sql` | `prepared` | TCP | `16` | Async (`--sync-wal false`) | `0.1` |
| `wire/pgbench_pk_select_prepared_c32` | `pgbench_pk_select.sql` | `prepared` | TCP | `32` | Async (`--sync-wal false`) | `0.1` |
| `wire/pgbench_pk_select_uds_c4` | `pgbench_pk_select.sql` | `prepared` | UDS | `4` | Async (`--sync-wal false`) | `0.1` |
| `wire/pgbench_pk_select_uds_c16` | `pgbench_pk_select.sql` | `prepared` | UDS | `16` | Async (`--sync-wal false`) | `0.1` |
| `wire/streaming_fetch_100k` | `streaming_bench.py` | `extended` (`%t`) | TCP | `1` | Async (`--sync-wal false`) | — |
| `wire/pgbench_oltp_rw_async_c4` | `pgbench_oltp_rw.sql` | `prepared` | TCP | `4` | Async (`--sync-wal false`) | `0.5` |
| `wire/pgbench_oltp_rw_async_c16` | `pgbench_oltp_rw.sql` | `prepared` | TCP | `16` | Async (`--sync-wal false`) | `0.5` |
| `wire/pgbench_oltp_rw_async_c32` | `pgbench_oltp_rw.sql` | `prepared` | TCP | `32` | Async (`--sync-wal false`) | `0.5` |
| `wire/pgbench_oltp_rw_uds_c16` | `pgbench_oltp_rw.sql` | `prepared` | UDS | `16` | Async (`--sync-wal false`) | `0.5` |
| `wire/pgbench_oltp_rw_sync_c16` | `pgbench_oltp_rw.sql` | `prepared` | TCP | `16` | Sync (`--sync-wal true`) | `0.5` |

### Orchestration Invariants (`benchmarks/lib/wire_runner.py`)

1. **Ephemeral Server Startup**: Launches `rocksql-server` on `--host 127.0.0.1 --port 0` (OS-assigned ephemeral port) with a non-blocking background stderr reader waiting for the structured `server_started ... port=<N>` line, ensuring zero port collisions and guaranteed `SIGTERM` teardown in `finally`.
2. **Bypassing `pgbench -i`**: RockSQL does not support PostgreSQL `CREATE TABLE ... WITH (fillfactor=...)` storage parameters used by `pgbench -i`, so `pgbench -i` is never used. Instead, `wire_runner.py` initializes `wire_accounts` via standard SQL (`benchmarks/wire/init_oltp.sql`: `CREATE TABLE` + `INSERT INTO ... SELECT ... FROM generate_series(...)` + `ANALYZE`, guarded by `.wire_bench_fingerprint` for `--reuse-data`) and invokes `pgbench -n -f <script.sql>` (custom script mode, no auto-vacuum). If `pgbench` is absent from `PATH` and `/opt/homebrew/bin`, `pgbench_*` cases are skipped cleanly with an install hint while `wire/streaming_fetch_100k` still runs.
3. **Explicit `READ COMMITTED` & `:client_id` Striping**: Because RockSQL defaults to `REPEATABLE READ`, `benchmarks/wire/pgbench_oltp_rw.sql` begins every transaction with `BEGIN ISOLATION LEVEL READ COMMITTED;` (matching PostgreSQL's native `pgbench` default) and partitions updates across disjoint `:client_id` stripes with canonical ID ordering to maintain zero `40001`/`40P01` retries.
4. **Two-Pass WAL Strategy**: Pass 1 runs all async TCP, UDS, and streaming cases against `--sync-wal false` so macOS APFS `F_FULLFSYNC` latency does not mask wire-layer or reactor regressions. Pass 2 cleanly stops and reopens `rocksql-server` once against the **same preloaded data directory** with `--sync-wal true` (~100 ms reopen) to capture durable TCP group-commit TPS in `wire/pgbench_oltp_rw_sync_c16`.
5. **Short `/tmp/rsql_uds_*` UDS Path**: On macOS, `sizeof(sockaddr_un::sun_path)` is strictly 104 bytes (108 on Linux). Whenever any UDS case is selected, `wire_runner.py` allocates a short directory via `tempfile.mkdtemp(prefix="rsql_uds_")` (~20 chars) passed as `--unix-socket-dir <uds_dir>` so `<uds_dir>/.s.PGSQL.<port>` never overflows `sun_path` (passing `--unix-socket-dir ""` when no UDS case is selected), and removes it in `finally`.
6. **`pgbench -j` Thread Scaling at `c32`**: Client worker threads scale as `min(case.clients, max(4, min(8, cpu_count)))` in `full` mode (bounded in `safe` mode) so `pgbench` client threads do not artificially bottleneck Multi-Reactor `PgServer` scaling at `c32`.
7. **`psycopg3` `%t` Text Binding**: Because RockSQL implements PG v3 text wire format (`format = 0`), `benchmarks/wire/streaming_bench.py` binds parameters explicitly with `%t` (`PyFormat.TEXT`) when measuring `wire/streaming_fetch_100k` sustained serialization throughput (`100K` rows × 2/3/5 runs by scale).

---

## 6. Unified JSON Schema v1, Regression Diffing, & Native Profiling

### Unified JSON Schema v1 (`benchmarks/lib/schema.py`)

Every `bench.py run` writes a self-contained artifact to `benchmarks/results/<YYYYMMDD-HHMMSS>_<shortsha>_<scale>.json` and updates `latest.json` and `prev.json` pointers:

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
        "median": 4.12, "mean": 4.18, "p50": 4.12, "p95": 4.45, "p99": 4.52,
        "min": 3.98, "max": 4.52, "stddev": 0.16, "cv_pct": 3.8, "iterations": 5
      },
      "counters": {
        "pax_bytes": 524288, "storage_read_bytes": 0,
        "io_wait_ms": 0.31, "cache_hit_ratio": 0.99, "peak_mem_bytes": 1048576
      },
      "explain_top_ops": [
        {"op": "ColumnarScan on lineitem", "time_ms": 2.91, "rows": 11420},
        {"op": "HashAggregate", "time_ms": 0.88, "rows": 1}
      ]
    }
  ]
}
```

For Google Benchmark Micro entries, `adapt_google_benchmark()` extracts the `aggregate_name == "median"`, `"mean"`, `"stddev"`, and `"cv"` records produced by `--benchmark_repetitions`, normalizes timing units, and copies `bytes_per_second`, `items_per_second`, and custom counters into `counters`.

### `bench.py` Subcommand Reference

| Subcommand | Key Flags | Behavior |
| :--- | :--- | :--- |
| `run` | `--suite`, `--scale`, `--filter`, `--preset`, `--build`, `--repeat`, `--reuse-data`, `--explain`/`--no-explain`, `--safe`, `--resource-profile`, `--max-cores`, `--max-memory-mb`, `--timeout`, `--min-free-disk-gb`, `--save <NAME>`, `--compare <REF>` | Runs selected layers, saves Schema v1 JSON to `benchmarks/results/`, optionally promotes to a named baseline and prints an immediate diff |
| `list` | — | Lists named baselines in `benchmarks/baselines/` and recent runs in `benchmarks/results/` with timestamp, git SHA, scale, and benchmark count |
| `save-baseline` | `<name> [ref]` (default `ref = latest`) | Copies a resolved run (`latest`, `prev`, baseline name, or JSON path) to `benchmarks/baselines/<name>.json` |
| `compare` | `<base> <cand> [--threshold 5.0] [--noise-cv 10.0] [--filter <regex>] [--markdown <file>] [--fail-on-regression]` | Noise-aware directional diff with ANSI terminal table, optional GFM Markdown export, and exit code `1` on regression when `--fail-on-regression` is set |
| `profile` | `<micro\|macro\|wire> <filter> [--duration 5] [--scale standard] [--preset bench]` | Runs operator `EXPLAIN` (Macro) or `pgbench` TPS summary (Wire) plus steady-state OS CPU sampling (`sample` / `perf`) |
| `clean` | `[--all]` | Removes `.tmp_*` scratch dirs and `.data_cache/`; `--all` also deletes historical run JSONs and `profiles/` (never touches `benchmarks/baselines/`) |

### Noise-Aware Regression Diffing (`benchmarks/lib/compare.py`)

`compare_runs(base_doc, cand_doc, threshold_pct=5.0, noise_cv_pct=10.0)` guards against noisy false positives and silent I/O regressions:

- **Metadata Comparability Warnings**: Emits prominent header warnings whenever any of `build_preset`, `scale`, `resource_profile`, `cpu_brand`, `os`, `arch`, or `cpu_cores` differ between `<base>` and `<cand>`.
- **4-State Status Classification** (with `delta_pct = ((cand - base) / abs(base)) * 100`):
  - **`NOISY`**: `base_cv > noise_cv_pct` or `cand_cv > noise_cv_pct` (still prints delta, suppresses false regression alarm).
  - **`REGRESSION`**: `delta_pct > +threshold_pct` when `lower_is_better == true`, or `delta_pct < -threshold_pct` when `lower_is_better == false`.
  - **`IMPROVEMENT`**: `delta_pct < -threshold_pct` when `lower_is_better == true`, or `delta_pct > +threshold_pct` when `lower_is_better == false`.
  - **`UNCHANGED`**: within `±threshold_pct`.
- **Secondary Counter Regression Alerts** (appended as inline notes even when primary wall-clock latency looks flat):
  - Resource/I/O counters (`pax_bytes`, `storage_read_bytes`, `spill_bytes`, `peak_mem_bytes`): increase **`> 10%`**, or `spill_bytes` jumping from `0` to `> 0`.
  - Tail-latency / wait counters (`p99_ms`, `p99`, `io_wait_ms`, and `stats.p99` for latency-oriented benchmarks): increase **`> 15%`**.
  - Cache hit ratios (`cache_hit_ratio`, `block_cache_hit_ratio`): drop **`> 0.10`** (10 percentage points).
  - Correctness counter: any increase in `error_count > 0`.

### Native Profiling (`benchmarks/lib/profiler.py`)

`bench.py profile <micro|macro|wire> <filter>` pairs SQL/protocol telemetry with native OS stack sampling (raw traces archived under `benchmarks/results/profiles/<ts>_<slug>.txt`):

- **`profile macro`**: First executes one `--explain --warmup 1 --runs 1 --reuse-data` pass to print the full `EXPLAIN (ANALYZE, BUFFERS)` plan and **Top-5 slowest operators** sorted by wall time, then launches `rocksql_bench_macro --steady-seconds <duration + 2>` and attaches macOS `/usr/bin/sample <pid> <duration> -file <out>` (or Linux `perf record` / `perf report --stdio -n --no-children`) to print the **Top-15 self-sampled hot C++ frames** highlighting `[rocksql]` symbols.
- **`profile micro`**: Probes the three Layer 1 binaries via `--benchmark_list_tests`, runs the matching binary with `--benchmark_min_time=<duration + 2>s`, and samples the steady-state loop.
- **`profile wire`**: Resolves the matching `_WireCaseSpec` from `wire_runner.py`, starts `_ManagedWireServer` (with `.data_cache/wire` reuse and a short `/tmp/rsql_uds_*` directory for UDS cases), drives background `pgbench` load for `duration + 2` seconds, waits `1.0s` for steady state, and samples `rocksql-server`'s PID. In addition to `pgbench` TPS/latency and Top-15 `[rocksql]` frames, macOS `/usr/bin/sample` output is parsed for a **top-down per-thread role CPU breakdown**:
  - Classifies each thread into **`Reactor / io_thread`**, **`Worker / CooperativeScheduler`**, **`rocksdb_bg`**, **`main`**, or **`other`** by inspecting only the thread's **root/entry frames** (within `_ENTRY_FRAME_DEPTH_LIMIT = 8`, distinguishing `PgServer` / `asio::detail::scheduler::run` from `CooperativeScheduler`) rather than leaf frames — preventing worker-thread lambdas calling `asio::post` from being misclassified as reactor threads.
  - Filters out idle synchronization/wait frames (`__psynch_cvwait`, `kevent`, `mach_msg`, etc.) to report active CPU share per role.
  - On Linux (`perf`), prints TPS + Top-15 self-sampled frames and gracefully omits the macOS call-graph role table; when neither `sample` nor `perf` is available/permitted, `profile` degrades gracefully while preserving `EXPLAIN (ANALYZE, BUFFERS)` and `pgbench` summaries.

---

## 7. Two-Tier Resource Isolation & Safety Guardrails

To preserve unthrottled peak measurements by default while guaranteeing local developer hosts can never hang, swap-storm, fill disk, or leak orphaned servers, safety enforcement is split cleanly into two tiers (`benchmarks/lib/supervisor.py`, `benchmarks/macro/macro_harness.cpp`).

### Tier 1: Always-On Zero-Overhead Safety Nets

These mechanisms add zero overhead to normal throughput or latency and activate strictly on abort, timeout, or runaway resource leaks:

| Mechanism | Enforcement Details | Abort Code / Exit |
| :--- | :--- | :--- |
| **Isolated POSIX Process Groups** | Every child (`rocksql_bench_*`, `rocksql-server`, `pgbench`, `sample`, `perf`) spawns with `start_new_session=True`; active PGIDs are tracked in `_ACTIVE_PGIDS` with an `atexit` failsafe. | 0 orphaned processes guaranteed |
| **Two-Stage `Ctrl-C` / Signal Teardown** | `rocksql_bench_macro` installs async-signal-safe `SIGINT`/`SIGTERM` handlers that flip an atomic stop flag and cancel active `Session` queries immediately. On first `SIGINT`/`SIGTERM`, `supervisor.py` sends `SIGTERM` via `os.killpg()`, waits up to **3 seconds**, then escalates to `SIGKILL` (a second `Ctrl-C` escalates to `SIGKILL` immediately). | `ABORTED_SIGINT` / `ABORTED_SIGTERM` (`128 + sig`) |
| **Statement & Suite Timeouts** | Macro sessions set runaway `statement_timeout_ms` (`60,000 ms` for `quick`/`standard`, `180,000 ms` for `large`). `supervisor.py` enforces per-process wall-clock limits (`180s` `quick`, `600s` `standard`, `1800s` `large`; overridable via `--timeout`). | `ABORTED_TIMEOUT` |
| **Pre-Flight Disk Space Check** | Checks `shutil.disk_usage()` before launch and fails fast if free space is `< 5 GiB` (`quick`/`standard`) or `< 10 GiB` (`large`; overridable via `--min-free-disk-gb`). | `ABORTED_LOW_DISK` |
| **1 Hz Emergency RSS & Scratch Watchdog** | Background 1 Hz poller monitors aggregate process-group RSS (`> 75%` of host physical RAM sustained for 2s) and scratch directory usage (`> 16 GiB` for `quick`/`standard`, `> 32 GiB` for `large`), backed by engine `temp_file_limit_bytes = 8 GiB` (`2 GiB` in `--safe`). | `ABORTED_RSS_LIMIT` / `ABORTED_DISK_LIMIT` |
| **Unconditional Scratch Cleanup** | Non-reused runs write DB files into `benchmarks/results/.tmp_run_<pid>_*/` managed by `ManagedScratchDir`, unconditionally deleted in `finally` and `atexit`. Reusable `--reuse-data` directories live under `benchmarks/results/.data_cache/` and are wiped anytime via `bench.py clean`. | 100% temp cleanup |

### Tier 2: Resource Profiles — `full` (Default) vs. `--safe`

| Parameter | `full` (Default — True Peak Performance) | `--safe` (`--resource-profile safe` — Gentle Background Mode) |
| :--- | :--- | :--- |
| **Process Scheduling (`nice`)** | `0` (no priority penalty) | `+10` |
| **Compute Worker Cores (`worker_threads`)** | `0` (auto = full hardware concurrency; `olap_max_cores = 0` auto = `compute_cores / 2`) | `clamp(hw_cores / 2, 2, 8)` (`olap_max_cores` & parallel gather capped to `max(1, safe_cores / 2)`, `rocksdb_max_background_jobs <= min(4, safe_cores)`) |
| **Memory Budget (`total_memory_budget_bytes`)** | `RAM / 2` (matching standalone `rocksql-server` production default) | `min(2 GiB, RAM / 4)` |
| **RocksDB Compaction Rate Limit** | `0` (unthrottled) | `200 MiB/s` (`rocksdb_rate_limit_bytes_per_sec`) |
| **Temp File Spill Ceiling** | `8 GiB` | `2 GiB` |
| **Diff Comparability** | Recorded as `"resource_profile": "full"` | Recorded as `"resource_profile": "safe"`; `bench.py compare` warns if comparing `full` against `safe` |

Individual overrides (`--max-cores`, `--max-memory-mb`, `--timeout`, `--min-free-disk-gb`) remain available on top of either profile for controlled scaling experiments.

---

## 8. Source File Reference

| Subsystem | Source Files |
| :--- | :--- |
| **Build & Presets** | `CMakeLists.txt`, `CMakePresets.json`, `vcpkg.json` |
| **CLI & Libraries** | `benchmarks/bench.py`, `benchmarks/lib/schema.py`, `benchmarks/lib/compare.py`, `benchmarks/lib/wire_runner.py`, `benchmarks/lib/profiler.py`, `benchmarks/lib/supervisor.py` |
| **Layer 1 Micro** | `benchmarks/micro/bench_storage_runtime.cpp`, `benchmarks/micro/bench_columnar_exec.cpp`, `benchmarks/micro/bench_txn_engine.cpp` |
| **Layer 2 Macro** | `benchmarks/macro/main.cpp`, `benchmarks/macro/macro_harness.{hpp,cpp}`, `benchmarks/macro/workload_{oltp,olap,htap}.cpp`, `benchmarks/macro/sql/{tpch,wide_table,spill}/*.sql` |
| **Layer 3 Wire** | `benchmarks/wire/init_oltp.sql`, `benchmarks/wire/pgbench_pk_select.sql`, `benchmarks/wire/pgbench_oltp_rw.sql`, `benchmarks/wire/streaming_bench.py` |
| **Framework Tests & Guide** | `benchmarks/tests/test_schema_and_compare.py`, `benchmarks/tests/test_supervisor_and_wire.py`, `benchmarks/README.md` |
