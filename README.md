# RockSQL

**RockSQL** is a single-node, PostgreSQL-compatible **HTAP**, multi-modal search, time-series, and low-latency KV database written in **C++20**.

It combines a transactional **RocksDB** row/blob/KV engine with native **PAX columnar storage** and unified sidecar indexes — all coordinated under one MVCC/SSI transaction manager, one cost-based optimizer, and built-in memory and CPU governance.

---

## Highlights

- **Dual-Engine HTAP & Partitioning**: Transactional RocksDB row store + native PAX columnar storage in three modes (`replica`, `tiered` hot/cold, and `append_only` via `USING pax`), paired with declarative `RANGE` / `LIST` / `HASH` partitioning and O(1) TTL retention.
- **Multi-Modal Search & Document DB**: Built-in HNSW vector search, BM25F + Jieba full-text search, trigram search, CSR/CSC graph traversal, GiST spatial HTAP (`GEOMETRY`, spatial joins), plus binary `JSONB`, inline `USING gin`, `JSONPATH`, SQL/JSON, `JSON_TABLE`, and TOAST blob storage.
- **Time-Series & Continuous Aggregates**: `time_bucket` / `date_bin`, `time_bucket_gapfill` (`locf`, `interpolate`), `first` / `last` / `rate` / `lttb`, and incremental `CREATE MATERIALIZED VIEW ... WITH (continuous = on)` with realtime query fusion.
- **Low-Latency KV Store**: Direct non-MVCC KV engine with TTL compaction, SQL KV functions, and catalog-free point execution.
- **ACID Transactions & Crash Safety**: `READ COMMITTED`, `REPEATABLE READ`, and true `SERIALIZABLE` (SSI), `SAVEPOINT`s, transactional DDL, pipelined WAL group commit, and `SIGKILL` crash recovery across row, columnar, and all sidecar engines.
- **CBO, Vectorized Execution & Resource Governance**: Cost-based query optimizer (decorrelation, DPhyp join ordering, pruning), vectorized spillable execution, zero-pipeline OLTP fast path, hierarchical memory governance, and cooperative MLFQ scheduling.
- **PostgreSQL Wire Compatibility**: Works with `psql` and `psycopg3` over TCP and Unix Domain Sockets, plus streaming `COPY` (`TEXT`, `CSV`, `JSONL`, `XLSX`), transactional `LISTEN`/`NOTIFY`, and live `pg_catalog` observability views.

---

## Quick Start

### 1. Build

Requires a C++20 compiler, CMake 3.22+, Ninja, and `vcpkg` (`VCPKG_ROOT` set):

```bash
cmake --preset default
cmake --build build --target rocksql-server -j
```

### 2. Start the Server

```bash
./build/rocksql-server \
  --host 127.0.0.1 \
  --port 7654 \
  --data-dir ./rocksql_data
```

Safe HTAP governance defaults (memory budget, spill limit, RocksDB compaction rate limit, auto-analyze, and Unix Domain Socket at `/tmp/.s.PGSQL.<port>`) are enabled out of the box. Run `./build/rocksql-server --help` for all flags.

### 3. Connect & Run an HTAP Query

```bash
# Local Unix Domain Socket (enabled by default)
psql -p 7654 -U postgres

# Or TCP loopback
psql -h 127.0.0.1 -p 7654 -U postgres
```

```sql
CREATE TABLE orders (
    order_id   BIGINT PRIMARY KEY,
    tenant_id  INT NOT NULL,
    amount     NUMERIC(18, 2) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload    JSONB
) WITH (
    columnar_mode = 'replica',
    columnar_compression = 'zstd'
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

-- OLTP primary-key lookup runs on the RowStore fast path
SELECT order_id, amount FROM orders WHERE order_id = 12345;
```

> **More demos**: See [`examples/README.md`](examples/README.md) for **20 ready-to-run examples** covering HTAP, SSI, vector/hybrid RAG, graph, JSONB/SQL-JSON, spatial GIS, partitioning, time-series/CAGGs, `COPY`, `LISTEN`/`NOTIFY`, and KV.
>
> **`psycopg3` note**: RockSQL speaks PostgreSQL v3 text wire format (`format = 0`). Use `%t` instead of `%s` for bound parameters (e.g., `cur.execute("SELECT * FROM orders WHERE order_id = %t", (12345,))`).

---

## Performance Snapshot

Measured on Apple Silicon (`RelWithDebInfo` / `-O3`) via [`benchmarks/README.md`](benchmarks/README.md):

| Workload | Result |
|---|---|
| Wire PK point select (`pgbench`, prepared, UDS `c16` / TCP `c16`) | **204.1k QPS** / **114.1k QPS** (embedded 4T: **320.6k QPS**) |
| Durable `sync_wal = true` PK updates (8T Group Commit) | **1,999 ops/s** (**8.03x** scaling vs. 1T, `P99 4.17 ms`) |
| 6-statement RW transfer (async WAL, UDS `c16`) | **26.9k TPS** (**161k** SQL/s) |
| 50-col wide-table analytical scan (PAX vs. RowStore) | **30.1x–44.4x** speedup (`0.25–0.36 ms` vs. `10.8–11.1 ms`) |
| TPC-H analytical queries (Columnar vs. RowStore) | **7.0x–34.9x** speedup (Q04 `34.9x`, Q06 `17.6x`, Q17 `17.3x`) |
| Concurrent OLTP `P99` under continuous OLAP scan load | **8.11 ms** (`0.69x` isolation ratio, `21.6k` OLAP QPM) |

---

## Documentation

Full technical guides live under [`docs/`](docs/README.md):

- **Architecture**: [Overview](docs/architecture/overview.md) · [Compile Firewalls](docs/architecture/compile-firewalls.md) · [Sidecar & Index AM Framework](docs/architecture/sidecar-framework.md)
- **Storage & Transactions**: [Row Store](docs/storage/row-store.md) · [Partitioning](docs/storage/partitioning.md) · [KV Engine](docs/storage/kv-engine.md) · [Transactions](docs/storage/transactions.md) · [Concurrency Control](docs/storage/concurrency-control.md) · [Catalog](docs/storage/catalog.md) · [DDL](docs/storage/ddl.md)
- **Columnar & Multi-Modal Indexes**: [PAX Columnar](docs/indexes/columnar-pax.md) · [Spatial HTAP](docs/indexes/spatial-htap.md) · [Document DB (`JSONB`/`GIN`)](docs/indexes/document-jsonb-gin.md) · [Vector HNSW](docs/indexes/vector-hnsw.md) · [Full-Text BM25](docs/indexes/fulltext-bm25.md) · [Trigram](docs/indexes/trigram-index.md) · [Graph CSR](docs/indexes/graph-csr.md)
- **Query Processing**: [SQL Reference](docs/query/sql-reference.md) · [Time-Series & CAGGs](docs/query/timeseries-cagg.md) · [Optimizer](docs/query/optimizer.md) · [Execution Engine](docs/query/execution-engine.md)
- **Runtime & Server**: [Memory Governance](docs/runtime/memory-governance.md) · [MLFQ Scheduler](docs/runtime/scheduler.md) · [Server Lifecycle](docs/server/server-lifecycle.md) · [PG Wire Protocol](docs/server/wire-protocol.md) · [Extended COPY](docs/server/copy-protocol.md) · [LISTEN / NOTIFY](docs/server/listen-notify.md)
- **Operations & Development**: [Configuration](docs/operations/configuration.md) · [Observability](docs/operations/observability.md) · [Runbooks](docs/operations/runbooks.md) · [Testing](docs/development/testing.md) · [Conventions](docs/development/conventions.md) · [Benchmarking](docs/development/benchmarking.md) · [Profiling](docs/development/profiling.md) · [Changelog](CHANGELOG.md)

---

## Running Tests

```bash
# Build all targets
cmake --build build -j

# Run C++ unit, integration, and SQL Logic Tests
ctest --test-dir build --output-on-failure -LE e2e -j

# Verify module DAG and compile-firewall invariants
python3 scripts/check_layer_deps.py

# Run live PostgreSQL wire E2E tests
bash scripts/setup-e2e-venv.sh
.venv/bin/pytest tests/e2e/ -v
```
