# RockSQL

**RockSQL** is a single-node, PostgreSQL-compatible, dual-engine **HTAP** (Hybrid Transactional/Analytical Processing) relational database written in **C++20**.

It pairs a **RocksDB 4-Column-Family User-Defined Timestamp (UDT) primary row store** for low-latency ACID OLTP with optional per-table **native PAX columnar replicas** (`src/columnar/`) for high-throughput analytical queries—all coordinated under one MVCC/SSI transaction manager, one cost-based optimizer, one hierarchical memory pool, and one cooperative MLFQ scheduler.

---

## Key Capabilities

- **Dual-Engine HTAP Storage**
  - **Primary Row Store (`rocksql_storage`)**: RocksDB 4-CF UDT (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) with MemComparable keys, `RowCodec` v2 O(1) projection & O(1) `ADD`/`DROP COLUMN` schema evolution, binary JSONB, and tiered LZ4/ZSTD compression.
  - **Native PAX Columnar Replicas (`src/columnar/`)**: Pure C++20 per-table opt-in columnar replicas (`CREATE TABLE ... WITH (columnar_replica = on)` / online non-blocking `ALTER TABLE ... SET (columnar_replica = on)`), featuring 64K RowGroups / 4K Mini-Blocks, 5 adaptive encodings (`RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`) + conditional Zstd/LZ4, 128B ZoneMaps, O(1) Mini-Block Late Materialization, `XXH3-64` checksums, timestamped `.del` delete maps, cooperative `L2_OLAP` compaction, and Zero-WAL `SIGKILL` recovery.
- **Full ACID Transactions, Concurrency & Crash Recovery**
  - `READ COMMITTED`, `REPEATABLE READ`, and true `SERIALIZABLE` Snapshot Isolation (`SsiManager` with `RO_SAFE` and `READ ONLY DEFERRABLE` safe snapshots), plus `SAVEPOINT`s.
  - 3-stage pipelined Leader-Follower WAL group commit, bounded-RAM streaming chunked pre-write for arbitrarily large transactions, 64-shard `LockManager` with fast-path weak MDL, `FOR UPDATE/SHARE [NOWAIT | SKIP LOCKED]`, non-blocking row-to-table escalation, and cross-layer deadlock detection.
  - True MVCC `CatalogStore` (`cf_meta`) supporting transactional DDL and deferred physical reclamation (`DeferredDropQueue`).
- **Cost-Based Optimizer & Vectorized Execution**
  - Zero-pipeline OLTP `PointExecutor` + fused PostgreSQL v3 wire serialization and per-table versioned `PlanCacheManager` with Parameter-Sensitive Plan (`PspDispatcher`) buckets.
  - 4-stage logical optimizer (Neumann-Kemper subquery/LATERAL decorrelation, equivalence classes, constraint rewrites, eager aggregation, cost-based CTEs, **DPhyp** hypergraph join ordering) and unified property-enforced `PhysicalOptimizer` with dual-path RowStore vs. ColumnarReplica routing.
  - Vectorized `DataChunk` pipelines, SIMD `SwissTable` HashJoin with spill, Radix HashAgg & External Merge Sort, Paged/Spillable Window engine, `PartitionedTopN`, `RangeJoin`/`AsOfJoin`, Runtime Filter pushdown (incl. BKA-INLJ), morsel-driven parallelism, and Adaptive Query Execution (AQE).
  - Zero-copy online `StatsManager`, SST midpoint range sampling `StatsAnalyzer` (Haas-Stokes NDV), multi-column extended statistics (`CREATE STATISTICS`), and background `AUTO-ANALYZE`.
- **Built-In HTAP Resource Governance**
  - Hierarchical `RootMemoryPool` (`OLTP_SHIELDED`, `OLAP_SPILLABLE`, `NON_SPILLABLE`, `TXN_WRITE`, `COLUMNAR_CACHE`) with elastic RocksDB `BlockCache` coordination.
  - Unified `SpillEngine` (LZ4/ZSTD/NONE, `temp_file_limit`, write I/O rate limiting) and RocksDB compaction rate limiting + `fill_cache=false` OLAP scan isolation.
  - Core-aligned 4-tier MLFQ `CooperativeScheduler` (`L0_TXN_CONTROL`, `L0_OLTP`, `L1_INTERACTIVE`, `L2_OLAP`) with dynamic `QueryExecutionBudget` demotion, DRR fairness, and `ScopedBlockingWait` elastic thread compensation.
- **Multi-Modal Sidecar Search, Bulk `COPY` & `LISTEN`/`NOTIFY`**
  - **Native HNSW Vector Search (`src/vector_index/`)**: `VECTOR(d)` with L2 (`<->`), Cosine (`<=>`), and Negative Inner Product (`<#>`) distance metrics, FP16/SQ8/BQ quantization, iterative filtered ANN search, and memory-capped on-demand cold reload.
  - **Native BM25/BM25F Full-Text & Trigram Search (`src/text/`, `src/text_index/`)**: Multi-column BM25F (`@@@`, `bm25_score`, `bm25_match`), Block-Max WAND, built-in C++20 Jieba Chinese tokenizer (DAG + HMM + zstd-compressed dictionary), and Trigram inverted indexes (`LIKE`/`ILIKE`/regex/`similarity()`).
  - **Extended `COPY` & Transactional Pub/Sub (`src/server/copy/`, `src/notify/`)**: Streaming `COPY FROM/TO` (`STDIN`/`STDOUT` & sandboxed files) supporting `TEXT`, `CSV`, `JSONL`, and `XLSX`, plus MVCC-transactional `LISTEN`/`UNLISTEN`/`NOTIFY` with async PG v3 `'A'` wire delivery.
- **PostgreSQL 16 Compatibility**
  - Powered by `libpg-query` and a Multi-Reactor async Asio C++20 coroutine PostgreSQL v3 wire server (TCP + Unix Domain Socket `/tmp/.s.PGSQL.<port>`, `psql` and `psycopg3` compatible), supporting `NUMERIC(p,s)`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, `VECTOR(d)`, recursive `ARRAY<T>`, and `STRUCT` / composite types.
  - Clean 18-module / 6-library strictly acyclic CMake DAG (`0` SCCs, `0` TU-size warnings) enforced automatically by `scripts/check_layer_deps.py`.

---

## Quick Start

### 1. Build

Requires a C++20 compiler, CMake 3.22+, Ninja, and `vcpkg` (`VCPKG_ROOT` set):

```bash
cmake --preset default
cmake --build build --target rocksql-server -j
```

### 2. Start `rocksql-server`

```bash
./build/rocksql-server \
  --host 127.0.0.1 \
  --port 7654 \
  --data-dir ./rocksql_data
```

Standalone `rocksql-server` enables safe out-of-the-box HTAP governance defaults (`--total-memory-budget` = `RAM / 2`, `--temp-file-limit` = `4GiB`, `--rocksdb-rate-limit-bytes-per-sec` = `100MiB`, `--idle-in-transaction-timeout-ms` = `300000`, `--auto-analyze-interval-ms` = `5000`, `--unix-socket-dir` = `/tmp`, `--io-threads` = `0` auto). Run `./build/rocksql-server --help` for all options.

### 3. Connect via `psql` & Try Dual-Engine HTAP

```bash
# Connect via local Unix Domain Socket (/tmp/.s.PGSQL.7654, enabled by default)
psql -p 7654 -U postgres

# Or connect over TCP loopback
psql -h 127.0.0.1 -p 7654 -U postgres
```

```sql
-- Create a table with an asynchronous native PAX columnar replica
CREATE TABLE orders (
    order_id   BIGINT PRIMARY KEY,
    tenant_id  INT NOT NULL,
    amount     NUMERIC(18, 2) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload    JSONB
) WITH (
    columnar_replica = on,
    columnar_compression = 'zstd',
    columnar_row_group_rows = 65536
);

INSERT INTO orders (order_id, tenant_id, amount, payload)
SELECT g, (g % 100), (g % 500) * 1.25, jsonb_build_object('region', 'us-east')
FROM generate_series(1, 100000) AS g;

ANALYZE orders;

-- Analytical aggregation routes automatically to the PAX columnar replica
EXPLAIN (ANALYZE, BUFFERS)
SELECT tenant_id, COUNT(*), SUM(amount)
FROM orders
WHERE tenant_id = 42
GROUP BY tenant_id;

-- OLTP primary-key lookup executes on the zero-pipeline RowStore fast path
SELECT order_id, amount FROM orders WHERE order_id = 12345;

-- Inspect live columnar replica health, memory pools, and scheduler telemetry
SELECT table_name, state, compression, live_rows, segment_count, lag_ts
FROM pg_catalog.rocksql_columnar_replicas;

SELECT pool_name, used_bytes, peak_bytes, limit_bytes
FROM pg_catalog.rocksql_memory_pools;
```

> **Hands-on examples**: See [`examples/README.md`](examples/README.md) for 9 progressive, ready-to-run demos (`00_quickstart_crud.sql` through dual-engine HTAP, CBO/Runtime Filters/ASOF Join, recursive/window analytics, JSONB/ARRAY/STRUCT, transactional DDL, `pg_catalog` observability, and a zero-dependency dual-connection SSI + `SKIP LOCKED` concurrency script).

> **Note for `psycopg` (psycopg3) users**: RockSQL currently implements PostgreSQL v3 text wire format (`format = 0`). Use `%t` (`PyFormat.TEXT`) instead of `%s` for parameterized queries (e.g., `cur.execute("SELECT * FROM orders WHERE order_id = %t", (12345,))`).

---

## Verified Performance & Quality Highlights

Measured on `-O3` / `RelWithDebInfo` (Apple Silicon) via the integrated 3-layer benchmark suite ([`benchmarks/README.md`](benchmarks/README.md)):

- **Live Wire OLTP (`pgbench`, Multi-Reactor + UDS)**:
  - **PK point select (Prepared)**: **204.1k QPS** over UDS `c16` / **114.1k QPS** over TCP `c16` (Embedded 4T: **320.6k QPS**, `P99 0.03 ms`; Embedded 8T: **311.5k QPS**, `P99 0.08 ms`)
  - **Durable `sync_wal = true` PK updates (8T adaptive Group Commit)**: **1,999 ops/s** (**8.03x** linear scaling over 1T, `P99 4.17 ms`)
  - **6-statement RW transfer (`READ COMMITTED`, async WAL)**: **26.9k TPS** (**161k** wire SQL/s) over UDS `c16`
  - **100K-row result streaming (`psycopg3` TCP)**: **2.91M–4.85M rows/s**
- **50-column wide-table AP scans (PAX ZoneMap + Late Materialization)**: **44.4x speedup** on selective scans (`0.25 ms` vs. `11.11 ms`) and **30.1x speedup** on full narrow scans (`0.36 ms` vs. `10.83 ms`, up to `11,648x` I/O reduction)
- **TPC-H Columnar vs. RowStore**: Q04 **34.9x** (`0.52 ms` vs. `18.13 ms`), Q06 **17.6x** (`0.95 ms`), Q17 **17.3x** (`1.90 ms`), Q03 **12.0x** (`1.05 ms`), Q18 **7.0x** (`7.41 ms` vs. `52.08 ms`), single-fd `HashAgg` spill **28.14 ms** (`-48.2%` vs. multi-fd baseline)
- **Concurrent OLTP (`sync_wal=true`) P99 latency under continuous OLAP scan load**: **8.11 ms** (`0.69x` isolation ratio, `21.6k` OLAP QPM)
- **Verification**:
  - C++ unit, integration, `SIGKILL` crash-recovery, and SQL Logic Tests (`ctest --test-dir build -LE e2e`)
  - Live TCP & UDS `psycopg3` / `psql` / raw wire E2E tests (`.venv/bin/pytest tests/e2e/`)
  - Clean `ASan + UBSan` (`build-asan`) and `TSan` (`build-tsan`) suites with `0` warnings and `0` leaks/races
  - `0` SCCs across `18` logical modules / `6` CMake libraries (`python3 scripts/check_layer_deps.py`)

---

## Documentation

Detailed engineering documentation is organized into 13 focused reference guides under [`docs/`](docs/) (plus the quick-start cookbook in [`benchmarks/README.md`](benchmarks/README.md)):

| Document | Topics Covered |
| :--- | :--- |
| [System Architecture](docs/architecture.md) | Dual-engine HTAP & multi-sidecar dataflow, 18-module / 6-library acyclic CMake DAG (`0` SCCs), compile-firewall rules (`check_layer_deps.py`), request & recovery lifecycles, dependency stack |
| [Storage Engine (RocksDB Row Store)](docs/storage-engine.md) | 4-CF UDT layout (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`), Pimpl `StorageAccess` / `StorageWriteBatch`, MemComparable `KeyCodec`, `RowCodec` v2 & O(1) schema evolution, binary JSONB, `RowStoreScanSession` |
| [Native PAX Columnar Replica Engine](docs/columnar-engine.md) | Manual DDL opt-in & online non-blocking backfill, `TableScanSession`, `.pax` binary format (64K RowGroups / 4K Mini-Blocks), 5 adaptive encodings, 128B ZoneMaps, Late Materialization, `.del` & `DeltaStore`, `ReplicaSyncWorker`, 3-step lock-free Compactor, atomic `manifest.pb` & Zero-WAL recovery |
| [Transactions, Concurrency & Crash Recovery](docs/transactions-and-concurrency.md) | MVCC & `CommitWatermarkTracker`, `TxnWriteBuffer` & bounded-RAM chunked pre-write, 3-stage pipelined Group Commit & `ChangeStream`, 64-shard `LockManager` (fast-path MDL, row locks, escalation, deadlock DFS), table-sharded `SsiManager` (`SERIALIZABLE`, `RO_SAFE`, `DEFERRABLE`), `MvccGc` & `SIGKILL` recovery |
| [Catalog, Schema Evolution & DDL Engine](docs/catalog-and-ddl.md) | MVCC `cf_meta` Protobuf `CatalogStore`, `committed_history_` ring & `ApplyObjectDelta`, `TableEpochPair`, RYOW overlay cache, `DdlExecutor` & `AlterTableExecutor` (O(1) vs. full-table rewrites), `FkEnforcer`, `DeferredDropQueue`, lock-free `SequenceManager`, `VirtualCatalogRegistry` |
| [Query Optimizer, Statistics & Plan Cache](docs/query-optimizer.md) | `Binder` & `ParsedExprCache`, online `StatsManager` & SST midpoint sampling `StatsAnalyzer` (Haas-Stokes NDV, extended stats, `AUTO-ANALYZE`), 4-stage logical optimizer, DPhyp hypergraph join ordering, dual-path property-enforced `PhysicalOptimizer`, `PlanCacheManager`, `PspDispatcher`, `PointPlanner` |
| [Vectorized Execution Engine & Runtime](docs/execution-engine.md) | `DataChunk` (`1024`-row batches), `Vector` encodings, `RowLayout` / `CompactStringSlot`, 16-way SIMD `SwissTable`, `ExpressionExecutor` & kernels, zero-pipeline `PointExecutor`, `PipelineDriver` & `DagScheduler`, HashJoin/HashAgg/Sort/Window/Range/AsOf/BKA-INLJ, Morsel parallelism, Runtime Filters & AQE |
| [HTAP Resource Governance & Scheduling](docs/htap-governance-and-scheduling.md) | Hierarchical `RootMemoryPool` (5 tiers, `OLTP_SHIELDED` floor, `ReparentToOlap`, `SpillableStageGroup`), elastic `BlockCache` hysteresis, unified `SpillEngine` state machine (`temp_file_limit`, I/O rate limiting), RocksDB I/O isolation, 4-tier MLFQ `CooperativeScheduler`, `QueryExecutionBudget`, `ScopedBlockingWait` |
| [Server, Session & Wire Protocol](docs/server-and-wire-protocol.md) | `Database` & `Session` lifecycles, `TxnStatementScope` & `MetadataLockPlanner`, `ResourceScheduler` offload, Multi-Reactor Asio C++20 coroutine PG v3 server (TCP + UDS), lazy idle timers, Simple & Extended Query state machines, streaming `PortalSuspended` backpressure, fused point-query wire I/O, `psql`/`psycopg3` interoperability |
| [SQL Dialect, Types & Error Reference](docs/sql-reference.md) | All 15 data types & PG OIDs, coercion lattices, complete DDL/DML/analytical SQL syntax, 111 scalar + aggregate + table functions, `EXPLAIN (ANALYZE, BUFFERS)` telemetry guide, `SQLSTATE` error codes |
| [Operations, GUCs & Observability](docs/operations-and-observability.md) | Safe standalone vs. embedded defaults, complete CLI flags / `ROCKSQL_*` env vars / TOML config, GUCs, `pg_catalog` & 11 live `rocksql_*` telemetry views, operational runbooks |
| [Development, Testing & Engineering Conventions](docs/development-and-conventions.md) | Build presets (`default`, `debug`, `asan-ubsan`, `tsan`, `bench`), 3-tier CTest architecture, `SIGKILL` recovery & HTAP benchmarks, Global Lock Hierarchy DAG, C++20/firewall invariants, contributor extension recipes |
| [Benchmarking & Profiling Architecture](docs/benchmarking-and-profiling.md) | 3-layer local benchmark framework (Micro / Embedded Macro / Live TCP & UDS Wire), CMake `bench` preset, JSON Schema v1, noise-aware regression diffing, two-tier safety guardrails, `EXPLAIN` + `sample`/`perf` & `profile wire` diagnostics (quick-start cookbook: [`benchmarks/README.md`](benchmarks/README.md)) |

---

## Running Tests

```bash
# Build everything
cmake --build build -j

# Run all C++ unit, integration, and SQL Logic Tests (sandbox-safe)
ctest --test-dir build --output-on-failure -LE e2e -j

# Verify 18-module / 6-library DAG and compile-firewall invariants
python3 scripts/check_layer_deps.py

# Provision Python venv and run live TCP PostgreSQL wire E2E tests
bash scripts/setup-e2e-venv.sh
.venv/bin/pytest tests/e2e/ -v
```
