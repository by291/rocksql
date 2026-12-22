# RockSQL (`v0.2.0`)

**RockSQL** is a single-node, PostgreSQL-compatible, dual-engine **HTAP** (Hybrid Transactional/Analytical Processing), multi-modal search, time-series, and low-latency KV relational database written in **C++20** (`server_version = "16.0 (RockSQL 0.2.0)"`, see [CHANGELOG.md](CHANGELOG.md)).

It pairs a **RocksDB 6-Active-Column-Family (UDT + Integrated BlobDB + TTL KV) store** (On-Disk Format v2, `meta:format_version = "2"`) with **three-mode native PAX v2 columnar storage** (`REPLICA`, `TIERED`, `APPEND_ONLY USING pax`) and **five unified sidecar engines** (`rocksql_sidecars`) — all coordinated under one MVCC/SSI transaction manager, one cost-based optimizer, one hierarchical memory pool, a 2-thread `ResourceScheduler`, and one cooperative MLFQ scheduler.

---

## Key Capabilities

- **Dual-Engine HTAP Storage, Declarative Partitioning & Three-Mode Columnar (`0.2.0`)**
  - **Primary Row/Blob/KV Store (`rocksql_storage`)**: **7 CF descriptors** (`default` sentinel + **6 active CFs**: `cf_data`, `cf_index`, `cf_meta`, `cf_sys`, non-UDT `cf_blob` Integrated BlobDB TOAST [`4 KiB`, `min_blob_size = 1024`], and non-MVCC `cf_kv` TTL KV engine) with MemComparable keys, `RowCodec` v2 O(1) projection & O(1) `ADD`/`DROP COLUMN` evolution, binary `JSONB`, and `TeeRocksLogger`.
  - **Three-Mode Native PAX v2 Columnar (`src/columnar/`, `kPaxFormatVersion = 2`)**: Unified `columnar_mode = 'none' | 'replica' | 'tiered' | 'append_only'` (with `USING pax` sugar), featuring 64K RowGroups / 4K Mini-Blocks, **8 adaptive lossless encodings** (`RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`, `DELTA_OF_DELTA`, `ALP`, `CHIMP128`), `SpatialZoneMapPb`, `columnar_order_by` clustering, `PaxSegmentLedger`, `TIERED` hot/cold sealing with `S_patch` + `PaxPkBloomFilter`, `APPEND_ONLY` Direct-to-PAX ingest, targeted `VACUUM <table>;`, and Zero-WAL `SIGKILL` recovery.
  - **Declarative Partitioning (`RANGE`/`LIST`/`HASH`/`DEFAULT`)**: Static & dynamic pruning (`PartitionAppend`), cross-partition DML, zero-copy `ATTACH`/`DETACH`/`DROP`, auto-interval creation, O(1) background TTL `retention`, and live `pg_inherits`/`pg_partitioned_table`.
- **Time-Series Analytics & Incremental Continuous Aggregates**
  - Named arguments (`=>` / `:=`), temporal `generate_series`, `date_bin` / `time_bucket` with pre-pushdown `DeriveTimeBucketRangeConjuncts` (DST ±26h safe), `first`/`arg_min`, `last`/`arg_max`, `counter_delta`, `rate`, `lttb`, and O(1)-RAM streaming `PhysicalGapfillNode` (`time_bucket_gapfill`, `locf`, `interpolate`, `rocksql.max_gapfill_buckets`).
  - Standard PG `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)` backed by hidden keyless `TIERED` tables (`pg_rocksql_internal.__cagg_<mv_id>`), universal `cf_sys` dirty tracking across all 3 commit paths, `realtime = on` fusion with dead-branch folding, chunked `ContinuousAggManager`, raw-TTL clamping, and `SIGKILL` crash safety.
- **Full ACID Transactions, Concurrency & Crash Recovery**
  - `READ COMMITTED`, `REPEATABLE READ`, and true `SERIALIZABLE` Snapshot Isolation (`SsiManager` with `RO_SAFE` and `READ ONLY DEFERRABLE` safe snapshots), plus `SAVEPOINT`s.
  - 3-stage pipelined Leader-Follower WAL group commit, bounded-RAM streaming chunked pre-write, 64-shard `LockManager` with fast-path weak MDL, `FOR UPDATE/SHARE [NOWAIT | SKIP LOCKED]`, row-to-table escalation, and cross-layer deadlock detection.
  - True MVCC `CatalogStore` (`cf_meta`, `IndexCatalogEntryPb::oneof am_spec`, `pg_am` = 9 rows) supporting transactional DDL and deferred physical reclamation (`DeferredDropQueue`).
- **Cost-Based Optimizer, Vectorized Execution & Zero-Boxing I/O**
  - Zero-pipeline OLTP `PointExecutor` + `KvDirectPlan`, **pure-`DataChunk` PG Wire**, embedded zero-boxing **`Session::ExecuteChunks()`**, and per-table versioned `PlanCacheManager` with `PspDispatcher` and `MatviewEpochDep`.
  - 4-stage logical optimizer (Neumann-Kemper decorrelation, equivalence classes, constraint rewrites, eager aggregation, cost-based CTEs, **DPhyp** hypergraph join ordering, `time_bucket` pushdown, partition pruning) and property-enforced `PhysicalOptimizer`.
  - Vectorized `DataChunk` pipelines, SIMD `SwissTable` HashJoin with spill, Radix HashAgg & External Merge Sort, `OrderedAggTracker`, Paged/Spillable Window engine, `PartitionedTopN`, `RangeJoin`/`AsOfJoin`, parallel block-spill `SPATIAL_JOIN`, Runtime Filter pushdown, morsel parallelism, and AQE.
- **Built-In HTAP Resource Governance**
  - Hierarchical `RootMemoryPool` (**12 `MemoryPoolKind` enums / 10 `rocksql_memory_pools` rows**, including `graph_index` & `spatial_index`) with elastic RocksDB `BlockCache` coordination.
  - Unified `SpillEngine` (`spill_compression = 'lz4' | 'zstd' | 'none'`, `temp_file_limit`, write I/O rate limiting), RocksDB compaction rate limiting, and `fill_cache=false` OLAP scan isolation.
  - Core-aligned 4-tier MLFQ `CooperativeScheduler` + **2-thread `ResourceScheduler`** (`maint_coord_thread_` timer-wheel multiplexing 5 `MaintenanceTaskId` slots asynchronously on `L2_OLAP` + dedicated `gc_thread_`).
- **Multi-Modal Sidecars, Document DB, Spatial HTAP, KV Engine, `COPY` & `LISTEN`/`NOTIFY`**
  - **Five Unified Sidecars (`rocksql_sidecars` / `src/sidecar/`)**: CRTP `SidecarIndexManagerBase`, `SidecarEngineRegistry`, `ArtifactIoGate`, `MvccPkDeltaMap`, and `SidecarBinaryFrame` v2 across **PAX v2**, **HNSW Vector** (`VECTOR(d)`), **BM25F/Trigram Text** (English + Jieba Chinese), **CSR/CSC Graph** (`USING graph`, 10 SQL funcs), and **STR-Tree Spatial HTAP** (`GEOMETRY` `OID 6010`, `USING gist`, `16×16` grid CBO, `SPATIAL_JOIN`). All 5 pass real `SIGKILL` recovery.
  - **Full SQL Document DB**: Zero-DOM binary `JSONB`, inline transactional `USING gin` (`jsonb_ops`/`jsonb_path_ops`), `JSONPATH` (`OID 4072`) VM + GIN pushdown, `SQL/JSON` & streaming `JSON_TABLE`, strict PG16 bind-time array-literal coercion, and `cf_blob` TOAST.
  - **Low-Latency KV Engine (`cf_kv`)**: Non-MVCC direct RocksDB KV (`KvDirectPlan`, 1024-stripe locks, TTL compaction, 17 scalar + 2 scan TVFs, `rocksql.kv_sync_wal`, `rocksql_kv_stats`).
  - **Extended `COPY` & Transactional Pub/Sub**: Streaming `COPY FROM/TO` (`TEXT`, `CSV`, `JSONL`, `XLSX`) and MVCC `LISTEN`/`UNLISTEN`/`NOTIFY` with async `'A'` wire push.
- **PostgreSQL 16 Compatibility & Compile Firewalls**
  - **18 concrete SQL types** (`20` `TypeId` enums), **78 GUCs / 79 keys**, **50 CLI flags**, **44 virtual `pg_catalog` relations (17 `rocksql_*`)**, Multi-Reactor Asio TCP + Unix Domain Socket (`/tmp/.s.PGSQL.<port>`).
  - Clean **24-module / 7-library** strictly acyclic CMake DAG (`0` SCCs, `0` `> 2,500`-LOC human-authored TUs, `12` third-party confinement rules incl. `GEOS::geos_c`) enforced by `scripts/check_layer_deps.py`.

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
    columnar_mode = 'replica',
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

> **Hands-on examples**: See [`examples/README.md`](examples/README.md) for **20 progressive, ready-to-run demos** (`00_quickstart_crud.sql` through dual-engine HTAP, CBO/Runtime Filters/ASOF Join, analytics, JSONB/ARRAY/STRUCT, transactional DDL, `pg_catalog` observability, dual-connection SSI + `SKIP LOCKED`, HNSW vector & Hybrid BM25F RRF RAG, `LISTEN`/`NOTIFY`, extended `COPY`, Trigram search, CSR/CSC GraphRAG, Document DB `JSONB`/`GIN`/`JSONPath`/`JSON_TABLE`/`TOAST`, Spatial HTAP `GEOMETRY`/`USING gist`/`SPATIAL_JOIN`, Declarative Partitioning & Three-Mode Columnar, Time-Series/CAGG, and Low-Latency KV `cf_kv`).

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
  - C++ unit (**148** `.cpp` files), integration (**109** `.cpp` files), `SIGKILL` crash-recovery (5/5 sidecars), and **11** SQL Logic Tests (`ctest --test-dir build -LE e2e`)
  - **58** live TCP & UDS `psycopg3` / `psql` / raw wire E2E suites (`.venv/bin/pytest tests/e2e/`)
  - Clean `ASan + UBSan` (`build-asan`) and `TSan` (`build-tsan`) suites with `0` warnings and `0` leaks/races
  - `0` SCCs and `0` `> 2,500`-LOC human-authored TUs across **`24` logical modules / `7` CMake libraries** (`python3 scripts/check_layer_deps.py`)

---

## Documentation

Full technical documentation is organized by topic under [`docs/`](docs/README.md) (**34 single-topic guides** across 8 areas + [`CHANGELOG.md`](CHANGELOG.md)):

- **Architecture**: [Overview](docs/architecture/overview.md) · [Compile Firewalls](docs/architecture/compile-firewalls.md) · [Sidecar & Index AM Framework](docs/architecture/sidecar-framework.md)
- **Storage, Partitioning, KV & DDL**: [Row Store](docs/storage/row-store.md) · [Partitioning & Lifecycle](docs/storage/partitioning.md) · [KV Engine (`cf_kv`)](docs/storage/kv-engine.md) · [Transactions & Recovery](docs/storage/transactions.md) · [Concurrency Control](docs/storage/concurrency-control.md) · [Catalog](docs/storage/catalog.md) · [DDL & Evolution](docs/storage/ddl.md)
- **Columnar, Spatial, Document & Sidecar Indexes**: [PAX v2 Three-Mode Columnar](docs/indexes/columnar-pax.md) · [Spatial HTAP](docs/indexes/spatial-htap.md) · [Document DB (`JSONB`/`GIN`/`SQL-JSON`/`TOAST`)](docs/indexes/document-jsonb-gin.md) · [Vector HNSW](docs/indexes/vector-hnsw.md) · [Full-Text BM25 & Jieba](docs/indexes/fulltext-bm25.md) · [Trigram Indexes](docs/indexes/trigram-index.md) · [Graph CSR/CSC](docs/indexes/graph-csr.md)
- **Query Processing**: [SQL Reference](docs/query/sql-reference.md) · [Time-Series & CAGGs](docs/query/timeseries-cagg.md) · [Query Optimizer](docs/query/optimizer.md) · [Execution Engine](docs/query/execution-engine.md)
- **Runtime Governance**: [Memory & Spilling](docs/runtime/memory-governance.md) · [MLFQ Scheduler](docs/runtime/scheduler.md)
- **Server & Wire**: [Server & Session Lifecycle](docs/server/server-lifecycle.md) · [PG v3 Wire Protocol](docs/server/wire-protocol.md) · [Extended COPY](docs/server/copy-protocol.md) · [LISTEN / NOTIFY](docs/server/listen-notify.md)
- **Operations**: [Configuration & GUCs](docs/operations/configuration.md) · [Observability & Flight Recorder](docs/operations/observability.md) · [Runbooks](docs/operations/runbooks.md)
- **Development & Release**: [Build & Testing](docs/development/testing.md) · [Conventions & Recipes](docs/development/conventions.md) · [Benchmarking](docs/development/benchmarking.md) · [Profiling](docs/development/profiling.md) · [Benchmarks Quickstart](benchmarks/README.md) · [CHANGELOG](CHANGELOG.md)

---

## Running Tests

```bash
# Build everything
cmake --build build -j

# Run all C++ unit, integration, and SQL Logic Tests (sandbox-safe)
ctest --test-dir build --output-on-failure -LE e2e -j

# Verify 24-module / 7-library DAG and compile-firewall invariants
python3 scripts/check_layer_deps.py

# Provision Python venv and run live TCP PostgreSQL wire E2E tests
bash scripts/setup-e2e-venv.sh
.venv/bin/pytest tests/e2e/ -v
```
