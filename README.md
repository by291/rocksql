# RockSQL

**RockSQL** is a single-node, PostgreSQL-compatible, dual-engine **HTAP** (Hybrid Transactional/Analytical Processing) relational database written in **C++20**.

It pairs a **RocksDB 4-Column-Family User-Defined Timestamp (UDT) primary row store** for low-latency ACID OLTP with optional per-table **native PAX columnar replicas** (`rocksql_columnar`) for high-throughput analytical queries—all coordinated under one MVCC/SSI transaction manager, one cost-based optimizer, one hierarchical memory pool, and one cooperative MLFQ scheduler.

---

## Key Capabilities

- **Dual-Engine HTAP Storage**
  - **Primary Row Store (`rocksql_storage`)**: RocksDB 4-CF UDT (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) with MemComparable keys, `RowCodec` v2 O(1) projection & O(1) `ADD`/`DROP COLUMN` schema evolution, binary JSONB, and tiered LZ4/ZSTD compression.
  - **Native PAX Columnar Replicas (`rocksql_columnar`)**: Pure C++20 per-table opt-in columnar replicas (`CREATE TABLE ... WITH (columnar_replica = on)` / online non-blocking `ALTER TABLE ... SET (columnar_replica = on)`), featuring 64K RowGroups / 4K Mini-Blocks, 5 adaptive encodings (`RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`) + conditional Zstd/LZ4, 128B ZoneMaps, O(1) Mini-Block Late Materialization, `XXH3-64` checksums, timestamped `.del` delete maps, cooperative `L2_OLAP` compaction, and Zero-WAL `SIGKILL` recovery.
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
- **PostgreSQL 16 Compatibility**
  - Powered by `libpg-query` and an async Asio C++20 coroutine PostgreSQL v3 wire server (`psql` and `psycopg3` compatible), supporting all 15 SQL types including `NUMERIC(p,s)`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, recursive `ARRAY<T>`, and `STRUCT` / composite types.
  - Clean 15-library strictly acyclic CMake DAG (`0` SCCs) enforced automatically by `scripts/check_layer_deps.py`.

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
  --port 15432 \
  --data-dir ./rocksql_data
```

Standalone `rocksql-server` enables safe out-of-the-box HTAP governance defaults (`--total-memory-budget` = `RAM / 2`, `--temp-file-limit` = `4GiB`, `--rocksdb-rate-limit-bytes-per-sec` = `100MiB`, `--idle-in-transaction-timeout-ms` = `300000`, `--auto-analyze-interval-ms` = `5000`). Run `./build/rocksql-server --help` for all options.

### 3. Connect via `psql` & Try Dual-Engine HTAP

```bash
psql -h 127.0.0.1 -p 15432 -U postgres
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

> **Note for `psycopg` (psycopg3) users**: RockSQL currently implements PostgreSQL v3 text wire format (`format = 0`). Use `%t` (`PyFormat.TEXT`) instead of `%s` for parameterized queries (e.g., `cur.execute("SELECT * FROM orders WHERE order_id = %t", (12345,))`).

---

## Verified Performance & Quality Highlights

Measured on `RelWithDebInfo` (Apple Silicon) against the integrated benchmark and verification suites:

- **50-column wide-table selective AP scan (ZoneMap + Late Materialization)**: **34.85x speedup**, **11,648x I/O reduction** vs. row store
- **50-column wide-table full narrow AP scan**: **27.23x speedup**, **2,949x I/O reduction** vs. row store
- **Concurrent OLTP (`sync_wal=true`) P99 latency under continuous OLAP scan load**: **8.08 ms**
- **Verification**:
  - `1,123` C++ unit, integration, `SIGKILL` crash-recovery, and SQL Logic Test cases passing (`ctest --test-dir build -LE e2e`)
  - `104` live TCP `psycopg3` / `psql` / raw wire E2E tests passing (`.venv/bin/pytest tests/e2e/`)
  - Clean `ASan + UBSan` (`build-asan`) and `TSan` (`build-tsan`) suites with `0` warnings and `0` leaks/races
  - `0` SCCs across `15` CMake libraries (`python3 scripts/check_layer_deps.py`)

---

## Documentation

Detailed engineering documentation is organized by topic under [`docs/`](docs/):

| Document | Topics Covered |
| :--- | :--- |
| [System Architecture](docs/architecture.md) | Dual-engine HTAP architecture, 15-library acyclic CMake DAG (`0` SCCs), compile-firewall invariants, request lifecycle, dependency stack |
| [Storage Engine & Native PAX Columnar Replicas](docs/storage-and-columnar.md) | RocksDB 4-CF UDT row store, `KeyCodec` & `RowCodec` v2 O(1) schema evolution, `TableScanSession`, `.pax` format (64K RowGroups / 4K Mini-Blocks), 5 adaptive encodings, ZoneMaps, Late Materialization, `.del`, `DeltaStore`, `ReplicaSyncWorker`, 3-phase compaction, Zero-WAL recovery |
| [Transactions, Concurrency & Crash Recovery](docs/transactions-and-concurrency.md) | MVCC & `CommitWatermarkTracker`, 3-stage pipelined Group Commit & `ChangeStream`, large-txn chunked pre-write, 64-shard `LockManager` (fast-path MDL, row locks, escalation, deadlock detection), `SsiManager` (`SERIALIZABLE`, `DEFERRABLE`), MVCC `CatalogStore`, `DeferredDropQueue`, `SIGKILL` recovery |
| [Query Optimizer & Vectorized Execution](docs/query-optimizer-and-execution.md) | `PlanCacheManager`, `PspDispatcher`, zero-pipeline `PointExecutor`, online `StatsManager` & SST sampling `StatsAnalyzer`, 4-stage logical optimizer, DPhyp join ordering, dual-path `PhysicalOptimizer`, SIMD `SwissTable` HashJoin, Radix Agg/Sort, Paged Window, Morsel parallelism, AQE |
| [HTAP Resource Governance & Scheduling](docs/htap-governance-and-scheduling.md) | Hierarchical `RootMemoryPool` & `OLTP_SHIELDED` floor, elastic RocksDB `BlockCache`, unified `SpillEngine` (`temp_file_limit`, rate limiting), OLAP cache bypass, 4-tier MLFQ `CooperativeScheduler`, `QueryExecutionBudget` demotion, `ScopedBlockingWait` |
| [SQL Dialect, Data Types & Wire Protocol](docs/sql-reference.md) | All 15 data types & PG OIDs, transactional DDL, columnar DDL syntax, DML & row locking, analytical SQL (CTEs, windows, `GROUPING SETS`, `LATERAL`), built-in functions, `EXPLAIN (ANALYZE, BUFFERS)`, PostgreSQL v3 wire notes |
| [Operations, GUCs & Observability](docs/operations-and-observability.md) | Standalone vs. embedded defaults, complete CLI flags & `ROCKSQL_*` env vars, all 49 GUCs, `pg_catalog` & 5 live `rocksql_*` telemetry views, diagnostic SQL recipes |
| [Development, Testing & Benchmarking](docs/development-and-testing.md) | Build presets (`default`, `debug`, `asan-ubsan`, `tsan`), three-tier CTest architecture, `SIGKILL` recovery & HTAP benchmark commands, `check_layer_deps.py` verification |

---

## Running Tests

```bash
# Build everything
cmake --build build -j

# Run all C++ unit, integration, and SQL Logic Tests (sandbox-safe)
ctest --test-dir build --output-on-failure -LE e2e -j

# Verify 15-library DAG and compile-firewall invariants
python3 scripts/check_layer_deps.py

# Provision Python venv and run live TCP PostgreSQL wire E2E tests
bash scripts/setup-e2e-venv.sh
.venv/bin/pytest tests/e2e/ -v
```
