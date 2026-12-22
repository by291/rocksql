# CPU, Operator & Wire Profiling

RockSQL combines three complementary profiling layers so engineers can trace a performance problem from high-level SQL operator bottlenecks down to exact C++ frames, storage block-cache misses, and thread-role contention:

1. **In-Engine Operator & Storage Profiling**: `EXPLAIN (ANALYZE, BUFFERS)` backed by zero-overhead `ScopedRocksPerfGuard` (`src/execution/perf_profiler.hpp`, `src/storage/storage_perf.hpp`).
2. **Native OS Stack Sampling (`bench.py profile`)**: Steady-state macOS `/usr/bin/sample` and Linux `perf` sampling across Layer 1 Micro, Layer 2 Macro, and Layer 3 Live Wire (`benchmarks/lib/profiler.py`), including top-down reactor vs. worker thread-role CPU attribution.
3. **Always-On In-Memory Flight Recorder**: Lock-free 2 MiB event ring (`rocksql_dump_diagnostics()`) for catching rare tail-latency spikes, write stalls, and lock waits without enabling debug logs.

Related documentation:
- [Benchmarking Architecture](./benchmarking.md)
- [Observability & Flight Recorder](../operations/observability.md)
- [Execution Engine](../query/execution-engine.md)
- [Cooperative MLFQ Scheduler](../runtime/scheduler.md)
- [Wire Protocol](../server/wire-protocol.md)

---

## 1. SQL-Level Profiling: `EXPLAIN (ANALYZE, BUFFERS)` & `ScopedRocksPerfGuard`

Every query plan can be profiled inside `psql` or embedded `Session` with zero background overhead on normal queries:

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT tenant_id, COUNT(*), SUM(amount)
FROM orders
WHERE tenant_id = 42
GROUP BY tenant_id;
```

### Zero-Overhead RocksDB Storage Telemetry (`src/execution/perf_profiler.{hpp,cpp}`, `src/storage/storage_perf.{hpp,cpp}`)

To satisfy RockSQL's compile firewall (`src/execution/` never includes `<rocksdb/...>`), RocksDB's thread-local `PerfContext` is wrapped behind a 3-function C++ facade in `src/storage/storage_perf.hpp`:

- `EnterStoragePerfTiming()` raises the thread-local RocksDB perf level to timing mode only when `EXPLAIN (ANALYZE, BUFFERS)` is active and returns the previous level token.
- `ReadStoragePerfCounters()` reads cumulative `block_read_time_ns`, `block_cache_hit_count`, `block_read_count`, and `logical_read_bytes` (`get_read_bytes + multiget_read_bytes + iter_read_bytes` — intentionally excluding compressed SST `block_read_byte` so byte counts stay apples-to-apples).
- `RestoreStoragePerfLevel(prev_level)` restores the previous level on guard exit.

`ScopedRocksPerfGuard` wraps individual storage calls (`GetData`, `BatchPointLookup`, `MultiGet`, iterator setup) and accumulates deltas into a lock-free per-operator/per-worker `RocksPerfAccum` struct (`io_wait_ms`, `multiget_calls`, `multiget_keys`, `block_cache_hits`, `block_cache_misses`, `storage_bytes_read`), which flushes once to `PipelineTelemetryTable::AddProfileStats()` on EOF or early `Close()`. When `collect_telemetry == false`, `ScopedRocksPerfGuard` executes a single predictable inline branch and never enters `Enter()`/`Exit()` or touches RocksDB TLS counters.

### What to Look For in `EXPLAIN (ANALYZE, BUFFERS)`

- **RowStore vs. PAX Columnar**: Compare `storage_read_bytes` / `io_wait_ms` against `pax_bytes`, `row_groups_pruned`, and `mini_blocks_skipped`. High `storage_read_bytes` on an analytical query indicates either a missing `columnar_mode` (`'replica'`, `'tiered'`, or `'append_only'`), stale/catching-up replica state, or `enable_columnar_scan = off`.
- **Memory & Spilling**: Check `peak_mem_bytes` and `spill_bytes` per operator (`HashJoin`, `HashAggregate`, `ExternalSort`, `Window`). Unexpected spills usually trace to undersized `work_mem` or underestimated NDV (`ANALYZE` needed).
- **Sidecar Index Scans & Spatial Joins**: On HNSW (`VectorIndexScan`), BM25 (`TextIndexScan`), Trigram (`TrigramIndexScan`), and GiST STR-Tree (`SpatialIndexScan` / `SPATIAL_JOIN`), check candidate counts, WAND skip rates / re-ranking work, spatial box vs. GEOS exact-verification counts, and PK hydration `MultiGet` counts.

---

## 2. Native OS CPU Sampling (`bench.py profile`)

Build the `bench` preset first (`-O3 -g -fno-omit-frame-pointer` in `build-bench/` so stack frames unwind cleanly at full `-O3` optimization):

```bash
cmake --preset bench
cmake --build build-bench --target rocksql_benchmarks -j
```

Then invoke `benchmarks/bench.py profile <micro|macro|wire> <filter>`:

```bash
# Macro SQL query: EXPLAIN (ANALYZE, BUFFERS) Top-5 + steady-state CPU profile
python3 benchmarks/bench.py profile macro 'olap/tpch_q06/columnar' --duration 5 --scale quick

# Micro kernel: steady-state Google Benchmark CPU profile
python3 benchmarks/bench.py profile micro 'PaxSegment/FullScan' --duration 5

# Live PostgreSQL wire: pgbench TPS/latency + reactor vs. worker thread-role CPU breakdown
python3 benchmarks/bench.py profile wire 'pgbench_oltp_rw_async_c16' --duration 5 --scale quick
```

Raw profiler captures are archived automatically under `benchmarks/results/profiles/<YYYYMMDD-HHMMSS>_<slug>.txt`.

### 2.1 `profile macro`

1. Executes one warm `rocksql_bench_macro --explain --warmup 1 --runs 1 --reuse-data` pass to print the full `EXPLAIN (ANALYZE, BUFFERS)` plan and **Top-5 slowest operators** sorted by wall time.
2. Launches `rocksql_bench_macro --steady-seconds <duration + 2>` so the target query runs continuously without setup/teardown noise.
3. Attaches macOS `/usr/bin/sample <pid> <duration> -file <out>` (or Linux `perf record` / `perf report --stdio -n --no-children`) and prints the **Top-15 self-sampled hot C++ frames**, highlighting `[rocksql]` symbols.

### 2.2 `profile micro`

1. Probes the three core Layer 1 micro binaries (`rocksql_bench_storage_runtime`, `rocksql_bench_columnar_exec`, `rocksql_bench_txn_engine`) via `--benchmark_list_tests` to locate the binary matching `<filter>`.
2. Runs the matching binary with `--benchmark_min_time=<duration + 2>s` and samples the steady-state loop.
3. For specialized Layer 1 micro suites, invoke `benchmarks/bench.py run --suite <vector|text|graph|document|spatial|columnar|timeseries|kv>` (or run any of the 12 `rocksql_bench_*` micro binaries directly with `--benchmark_min_time=10s` and attach `/usr/bin/sample` or `perf record -g`).

### 2.3 `profile wire` & Thread-Role CPU Attribution

`profile wire` resolves the matching `_WireCaseSpec` from `benchmarks/lib/wire_runner.py`, starts `_ManagedWireServer` (reusing `.data_cache/wire` and allocating a short `/tmp/rsql_uds_*` path for UDS cases), drives background `pgbench` load for `duration + 2` seconds, waits `1.0s` for steady state, and samples `rocksql-server`'s PID.

In addition to `pgbench` TPS/latency and Top-15 `[rocksql]` self-sampled frames, on macOS `benchmarks/lib/profiler.py` parses the `/usr/bin/sample` call graph to produce a **top-down per-thread role CPU breakdown**:

| Thread Role | Classification Rule (Entry Frames Only) | What High Share Indicates |
| :--- | :--- | :--- |
| **`Reactor / io_thread`** | Root/entry frames (depth `<= 8`, `_ENTRY_FRAME_DEPTH_LIMIT = 8`) contain `PgServer` / `asio::detail::scheduler::run` | Wire framing, socket syscalls, coroutine dispatch, or `io_threads` saturation |
| **`Worker / CooperativeScheduler`** | Root/entry frames contain `CooperativeScheduler` | SQL parsing/binding/planning, `PointExecutor`, MVCC, `LockManager`, or pipeline compute |
| **`rocksdb_bg`** | Root/entry frames match RocksDB background flush/compaction workers | Memtable flush / SST compaction CPU pressure |
| **`main`** | Main thread entry frames | Server accept/control loop or startup/teardown |
| **`other`** | Any other active thread (e.g., sidecar sync drivers, `AUTO-ANALYZE`, `MvccGc`) | Background maintenance or sidecar ingestion CPU |

Key parsing invariants in `benchmarks/lib/profiler.py`:
- **Entry-frame classification (`_ENTRY_FRAME_DEPTH_LIMIT = 8`)**: Classifies threads strictly by their root entry frames rather than leaf frames — preventing worker-thread lambdas that call `asio::post` to hand responses back to a reactor from being misclassified as `Reactor / io_thread`.
- **Idle frame filtering**: Strips idle kernel wait frames (`__psynch_cvwait`, `kevent`, `mach_msg`, `pthread_cond_wait`, etc.) so reported percentages reflect active on-CPU time per role.
- **Graceful degradation**: On Linux (`perf`), `profile wire` prints TPS/latency plus Top-15 self-sampled frames and omits the macOS call-graph role table. If neither `sample` nor `perf` is available or permitted (e.g., `kernel.perf_event_paranoid` restrictions), `profile` still completes cleanly and prints `EXPLAIN (ANALYZE, BUFFERS)` or `pgbench` telemetry.

---

## 3. Combining Profiling with Live Engine Observability

When investigating tail-latency jitter (`P99` spikes) rather than average CPU throughput, CPU sampling alone often misses brief lock waits, RocksDB write stalls, or scheduler demotions. Combine `bench.py profile` with RockSQL's built-in telemetry planes (see [Observability & Flight Recorder](../operations/observability.md)):

1. **Snapshot live contention & scheduler metrics**:
   ```sql
   SELECT * FROM pg_catalog.rocksql_scheduler_stats;
   SELECT * FROM pg_catalog.rocksql_memory_pools;
   SELECT * FROM pg_catalog.rocksql_storage_stats;
   SELECT * FROM pg_catalog.rocksql_spill_stats;
   ```
2. **Inspect recent slow queries and lock waits via Flight Recorder**:
   ```sql
   SELECT rocksql_dump_diagnostics();
   ```
   The 2 MiB lock-free Flight Recorder captures slow query timings, memory-pool pressure events, spill transitions, RocksDB stalls, and sidecar lag transitions even at default `INFO` log verbosity (`rocksql_dump_diagnostics([max_events])` is a scalar function returning `TEXT`; query `pg_catalog.rocksql_flight_recorder` for tabular access).
3. **Temporarily raise a single component's verbosity without restarting**:
   ```sql
   SET rocksql.log_components = 'ops=debug,txn=debug,exec=debug';
   ```
   Reset back to `''` once the trace is captured (valid components: `ops`, `audit`, `sql`, `storage`, `txn`, `columnar`, `governance`, `exec`, `optimizer`).

---

## 4. Source File Reference

| Subsystem | Source Files |
| :--- | :--- |
| **In-Engine Storage Perf** | `src/storage/storage_perf.{hpp,cpp}`, `src/execution/perf_profiler.{hpp,cpp}` |
| **Pipeline Telemetry & EXPLAIN** | `src/execution/pipeline.hpp`, `src/plan/explain.cpp` |
| **Native OS Profiler CLI** | `benchmarks/bench.py`, `benchmarks/lib/profiler.py`, `benchmarks/lib/wire_runner.py` |
| **Flight Recorder & Live Logs** | `src/common/obs/flight_recorder.{hpp,cpp}`, `src/common/obs/logging.{hpp,cpp}` |
| **Profiler Unit Tests** | `benchmarks/tests/test_supervisor_and_wire.py` |
