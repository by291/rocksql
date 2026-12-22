# RockSQL Formal Benchmark Framework

Local three-layer benchmarking, noise-aware regression diffing, and CPU/EXPLAIN hotspot profiling for RockSQL, orchestrated by [`benchmarks/bench.py`](bench.py).

For the complete architecture reference (JSON Schema v1, Layer 1 Micro matrix, Layer 2 Macro CLI contract & contention/parity model, `pgbench -i` bypass rationale, `compare` counter thresholds, two-tier safety guardrails, and `profile wire` thread-role classification), see [`docs/development/benchmarking.md`](../docs/development/benchmarking.md) and [`docs/development/profiling.md`](../docs/development/profiling.md).

> **Note:** Benchmarks are local-only engineering tools (`ROCKSQL_BUILD_BENCHMARKS=ON` in `default`/`bench`, `OFF` in `asan-ubsan`/`tsan`) and are intentionally excluded from `ctest` so regular test loops stay fast.

---

## 1. Architecture Overview

| Layer | Target(s) | Scope |
| :--- | :--- | :--- |
| **Layer 1: Micro** | Core (`--suite micro`): `rocksql_bench_storage_runtime`, `rocksql_bench_columnar_exec`, `rocksql_bench_txn_engine`<br>Specialized (`--suite <name>`): `rocksql_bench_vector_hnsw` (`vector`), `rocksql_bench_bm25_search` (`text`), `rocksql_bench_graph_csr` (`graph`), `rocksql_bench_document_db` (`document`), `rocksql_bench_spatial_htap` (`spatial`), `rocksql_bench_partition_columnar` (`columnar`), `rocksql_bench_pax_ts_codecs` & `rocksql_bench_timeseries` (`timeseries`), `rocksql_bench_kv` (`kv`) | **12 Google Benchmark C++ binaries** aligned to the **24-module / 7-library DAG** (all 13 `rocksql_bench_*` targets incl. macro are wired into `bench.py`): `RowCodec`, `KeyCodec`, `TupleDataCollection`, `SwissTable`, `PaxCodec` (all **8 encodings** incl. `DELTA_OF_DELTA`, `ALP`, `CHIMP128`), `PaxSegment`, `VectorExpr`, `TxnWriteBuffer`, `LockManager`, `PointExecutor`, `PlanCache`/`Optimizer`, HNSW vector search, BM25/Hybrid RRF, CSR/CSC graph traversal & GraphRAG, Document DB (`JSONB`/`GIN`/`JSONPath`/`SQL-JSON`/`JSON_TABLE`/`TOAST`), Spatial HTAP (`RSG1`, `PreparedGeometry`, `StrTree`, `USING gist`, PAX Spatial ZoneMaps, `SPATIAL_JOIN`), Partitioning & Three-Mode Columnar (`REPLICA`/`TIERED`/`APPEND_ONLY`), Time-Series (`time_bucket`, `gapfill`, CAGGs, PAX TS codecs), and Low-Latency KV (`cf_kv`). |
| **Layer 2: Macro** | `rocksql_bench_macro` | Embedded `Database` + `Session` + `CooperativeScheduler` workloads: OLTP (`oltp/*`), zero-recompile external `.sql` OLAP (`olap/*` covering TPC-H, 50-col wide table, and `work_mem=2MB` spill with Row vs. Columnar parity checks), and concurrent HTAP P99 isolation (`htap/*`). |
| **Layer 3: Wire** | `rocksql-server` + `pgbench` + `streaming_bench.py` | Live loopback TCP (`127.0.0.1`, `--port 0`) & Unix Domain Socket (`--unix-socket-dir /tmp/rsql_uds_*`) PG v3 wire workloads: `pgbench -n -f` (`simple`, `prepared` `c4`/`c16`/`c32`, UDS `c4`/`c16`, `READ COMMITTED` RW async `c4`/`c16`/`c32`, UDS RW `c16`, & `--sync-wal true` `c16`) plus `psycopg3` `%t` result streaming (`wire/streaming_fetch_100k`). |

### Layer 3 Wire Cases

| Benchmark ID | Workload | Protocol | Transport | Clients | WAL Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `wire/pgbench_pk_select_simple_c4` | PK point select (`pgbench_pk_select.sql`) | `simple` | TCP | `4` | Async (`--sync-wal false`) |
| `wire/pgbench_pk_select_prepared_c4` | PK point select (`pgbench_pk_select.sql`) | `prepared` | TCP | `4` | Async (`--sync-wal false`) |
| `wire/pgbench_pk_select_prepared_c16` | PK point select (`pgbench_pk_select.sql`) | `prepared` | TCP | `16` | Async (`--sync-wal false`) |
| `wire/pgbench_pk_select_prepared_c32` | PK point select (`pgbench_pk_select.sql`) | `prepared` | TCP | `32` | Async (`--sync-wal false`) |
| `wire/pgbench_pk_select_uds_c4` | PK point select (`pgbench_pk_select.sql`) | `prepared` | UDS | `4` | Async (`--sync-wal false`) |
| `wire/pgbench_pk_select_uds_c16` | PK point select (`pgbench_pk_select.sql`) | `prepared` | UDS | `16` | Async (`--sync-wal false`) |
| `wire/streaming_fetch_100k` | 100K-row result fetch (`streaming_bench.py`) | `extended` | TCP | `1` | Async (`--sync-wal false`) |
| `wire/pgbench_oltp_rw_async_c4` | Striped OLTP RW (`pgbench_oltp_rw.sql`) | `prepared` | TCP | `4` | Async (`--sync-wal false`) |
| `wire/pgbench_oltp_rw_async_c16` | Striped OLTP RW (`pgbench_oltp_rw.sql`) | `prepared` | TCP | `16` | Async (`--sync-wal false`) |
| `wire/pgbench_oltp_rw_async_c32` | Striped OLTP RW (`pgbench_oltp_rw.sql`) | `prepared` | TCP | `32` | Async (`--sync-wal false`) |
| `wire/pgbench_oltp_rw_uds_c16` | Striped OLTP RW (`pgbench_oltp_rw.sql`) | `prepared` | UDS | `16` | Async (`--sync-wal false`) |
| `wire/pgbench_oltp_rw_sync_c16` | Striped OLTP RW (`pgbench_oltp_rw.sql`) | `prepared` | TCP | `16` | Sync (`--sync-wal true`) |

---

## 2. Prerequisites & Build

```bash
# 1. Configure & build all benchmark targets + rocksql-server with -O3 -g -fno-omit-frame-pointer
cmake --preset bench
cmake --build build-bench --target rocksql_benchmarks -j

# 2. Optional: Python virtualenv (.venv) for wire streaming, pytest, and ruff
bash scripts/setup-e2e-venv.sh

# 3. Optional: PostgreSQL client tools (`pgbench`) for Layer 3 wire OLTP sweeps (macOS)
brew install postgresql@18
```

If `build-bench/` has not been built yet and `--preset` is omitted, `bench.py` falls back to `build/` with a warning (or pass `--build` to configure and compile `build-bench/` automatically).

---

## 3. Daily Workflows

```bash
# Quick end-to-end smoke run across all 3 layers (Micro + Macro + Wire)
python3 benchmarks/bench.py run --suite all --scale quick

# Standard full run saved directly as a named baseline
python3 benchmarks/bench.py run --suite all --scale standard --save main

# Rapid edit-compile-bench loop reusing preloaded Macro/Wire datasets
python3 benchmarks/bench.py run --suite macro --filter 'olap/tpch_q06.*' --reuse-data --compare main

# Background-friendly throttled mode while working on other tasks
python3 benchmarks/bench.py run --suite all --scale standard --safe

# List named baselines (benchmarks/baselines/) and recent runs (benchmarks/results/)
python3 benchmarks/bench.py list

# Promote `latest` (or `prev` / file path) to a named baseline
python3 benchmarks/bench.py save-baseline before_opt latest

# Noise-aware comparison with optional Markdown output and regression exit gate
python3 benchmarks/bench.py compare main latest --threshold 5.0 --noise-cv 10.0 --markdown /tmp/bench_diff.md --fail-on-regression

# Operator EXPLAIN (ANALYZE, BUFFERS) breakdown + macOS `sample` / Linux `perf` CPU hotspot profile
python3 benchmarks/bench.py profile macro 'olap/tpch_q06/columnar' --duration 5 --scale quick
python3 benchmarks/bench.py profile micro 'PaxSegment/FullScan' --duration 5
python3 benchmarks/bench.py profile wire 'pgbench_oltp_rw_async_c16' --duration 5 --scale quick

# Clean temporary scratch dirs & reusable dataset caches (never deletes baselines/)
python3 benchmarks/bench.py clean

# Also remove historical run JSONs in benchmarks/results/ and saved profile traces
python3 benchmarks/bench.py clean --all
```

---

## 4. Scale Tiers & Safety Guardrails

| Scale | Micro (`min_time × reps`) | Macro Dataset & Durations | Wire (`wire_accounts`, `pgbench`) | Timeout / Min Free Disk / Scratch Cap |
| :--- | :--- | :--- | :--- | :--- |
| `quick` | `0.1s × 3` | OLTP: 50K rows, 2s/case<br>OLAP: 120K `lineitem`, 20,480 wide, 100K spill<br>HTAP: 3s phases | 50K rows, 2s/case, 100K stream (×2) | `180s` / `5 GiB` / `16 GiB` |
| `standard` | `0.5s × 5` | OLTP: 200K rows, 5s/case<br>OLAP: 600K `lineitem`, 65,536 wide, 500K spill<br>HTAP: 10s phases | 200K rows, 5s/case, 100K stream (×3) | `600s` / `5 GiB` / `16 GiB` |
| `large` | `1.0s × 7` | OLTP: 1M rows, 10s/case<br>OLAP: 3M `lineitem`, 262,144 wide, 2M spill<br>HTAP: 30s phases | 1M rows, 10s/case, 100K stream (×5) | `1800s` / `10 GiB` / `32 GiB` |

### Resource Profiles: `full` (Default) vs. `--safe`

- **`full` (default)**: Unthrottled peak performance (`nice_increment = 0`, no artificial 50% core cap, `rocksdb_rate_limit_bytes_per_sec = 0`, `total_memory_budget = RAM / 2`).
- **`--safe` (`--resource-profile safe`)**: Gentle background mode (`nice +10`, worker cores capped to `min(8, max(2, cores // 2))`, memory capped to `min(2 GiB, RAM / 4)`, RocksDB compaction rate capped to `200 MiB/s`). `bench.py compare` automatically warns if comparing `full` against `safe`.
- **Tier-1 Safety Nets (Always Active)**: Every subprocess runs in an isolated POSIX process group (`start_new_session=True`), first `SIGINT`/`SIGTERM` triggers a two-stage `SIGTERM -> 3s -> SIGKILL` (`os.killpg`) teardown (second signal escalates immediately), pre-flight free disk is checked, a 1 Hz watchdog enforces emergency RSS (`75%` host RAM) and scratch limits, and `ManagedScratchDir` removes `.tmp_run_*` directories in `finally`.

---

## 5. Extending Benchmarks

### Adding an External OLAP `.sql` Query (Zero Recompile)

`rocksql_bench_macro` auto-discovers sorted `.sql` files under `benchmarks/macro/sql/{tpch,wide_table,spill}/` at runtime:

1. Create a new `.sql` file in the appropriate category directory using RockSQL-supported PostgreSQL 16 syntax (`docs/query/sql-reference.md`; avoid `NATURAL JOIN` and `SELECT DISTINCT ON`).
2. Add an explicit `ORDER BY` on multi-row outputs so RowStore (`enable_columnar_scan = off`) vs. PAX Columnar (`enable_columnar_scan = on`) parity validation is deterministic.
3. Run it immediately with zero C++ rebuild:
   ```bash
   python3 benchmarks/bench.py run --suite macro --filter 'olap/<your_file_stem>' --scale quick
   ```

### Adding a Layer 1 Micro Benchmark

Add a `BENCHMARK(...)` case to the narrowest matching file under `benchmarks/micro/` (`bench_storage_runtime.cpp`, `bench_columnar_exec.cpp`, `bench_txn_engine.cpp`, `bench_vector_hnsw.cpp`, `bench_bm25_search.cpp`, `bench_graph_csr.cpp`, `bench_document_db.cpp`, `bench_spatial_htap.cpp`, `bench_partition_columnar_modes.cpp`, `bench_pax_ts_codecs.cpp`, `bench_timeseries.cpp`, or `bench_kv.cpp`):
- Reuse `benchmarks/micro/micro_bench_common.hpp` (`ScopedBenchDb`, `MustExec`, `MakeUniqueTempDir`) for embedded `Database` micro benchmarks.
- Construct deterministic input buffers outside `for (auto _ : state)`.
- Use `benchmark::DoNotOptimize(...)`, `state.SetItemsProcessed(...)`, and `state.SetBytesProcessed(...)`.
- Rebuild only that target (e.g., `cmake --build build-bench --target rocksql_bench_columnar_exec -j`) and verify `python3 scripts/check_layer_deps.py` stays green.

---

## 6. Troubleshooting

- **`pgbench binary not found` warning**: Install PostgreSQL client binaries (e.g., `brew install postgresql@18`). `wire_runner.py` skips `wire/pgbench_*` cleanly while still executing `wire/streaming_fetch_100k`.
- **macOS `sample` or Linux `perf` unavailable / permission denied**: On Linux, check `kernel.perf_event_paranoid` if `perf` cannot attach. On macOS, `/usr/bin/sample` requires permission to inspect processes; when no profiler tool can attach or is absent, `profile` degrades gracefully while preserving `EXPLAIN (ANALYZE, BUFFERS)` telemetry.
- **Stale `--reuse-data` cache**: Both `rocksql_bench_macro` (`.bench_fingerprint`) and `wire_runner.py` (`.wire_bench_fingerprint`) automatically wipe and reload cached directories when scale or schema fingerprints change. Run `python3 benchmarks/bench.py clean` anytime to wipe `.data_cache/` manually.
- **Unit & lint checks**:
  ```bash
  PYTHONPATH=. .venv/bin/pytest benchmarks/tests/ -v
  .venv/bin/ruff check benchmarks && .venv/bin/ruff format --check benchmarks
  ```
