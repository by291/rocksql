# Native Vector Search Design (`VECTOR(dim)`, Persistent HNSW, and CBO Hybrid Filtered Search)

**Date**: 2026-12-13
**Status**: Ready for User Approval (Builder-Check Vetted)
**Scope**: Full multi-layer engine feature (Project)

---

## 1. Intent & Why

RockSQL is already a single-node PostgreSQL-compatible dual-engine HTAP database combining a RocksDB 4-CF UDT transactional row store with native PAX columnar replicas under one MVCC/SSI transaction manager, one DPhyp cost-based optimizer, one hierarchical memory pool, and one cooperative MLFQ scheduler.

This project adds **first-class `pgvector`-compatible vector storage, SIMD distance computation, persistent MVCC-consistent HNSW indexing, and cost-based filtered hybrid search** directly into RockSQL so that real AI / RAG workloads and high-concurrency analytical/transactional benchmarks run inside a single ACID engine:

- **No dual-write drift**: vectors live in the same transactional rows as relational metadata (`tenant_id`, timestamps, ACLs, prices) with full MVCC, RYOW, `SAVEPOINT`, and `SIGKILL` durability.
- **No filtered-search recall collapse**: the cost-based optimizer automatically chooses among **HNSW iterative filtered search**, **B-Tree index scan + exact SIMD rerank**, and **PAX columnar SIMD scan** based on predicate selectivity and table statistics.
- **Zero duplicate infrastructure**: every persistence, async sync, memory governance, scheduling, deferred reclamation, catalog, and telemetry primitive either directly reuses or generalizes an existing RockSQL subsystem.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **First-class `VECTOR(dim)` SQL type (`float32`)**:
   - `VECTOR(dim)` (`1 <= dim <= 16000`) and unconstrained `VECTOR` column/expression types, `pgvector`-compatible text representation (`'[0.1, -0.2, 3]'`), `pg_type` registration (`vector` / `_vector`), and full compatibility with `psql` and `psycopg3`.
   - Operators `<->` (L2), `<=>` (Cosine), `<#>` (Negative Inner Product), element-wise `+`/`-`/`*`, lexicographical ordering/equality (`=`, `<>`, `<`, `<=`, `>`, `>=`), scalar functions (`l2_distance`, `cosine_distance`, `inner_product`, `vector_dims`, `vector_norm`, `l2_normalize`, `subvector`), and aggregate functions (`SUM(vector)`, `AVG(vector)`).
   - Hand-written SIMD kernels (ARM NEON on Apple Silicon / AArch64, AVX2+FMA on x86_64, scalar fallback).
2. **Persistent, MVCC-Consistent HNSW Index (`USING hnsw`)**:
   - Standard `pgvector` DDL: `CREATE INDEX idx ON tbl USING hnsw (col vector_cosine_ops) WITH (m = 16, ef_construction = 64)` (supporting `vector_l2_ops`, `vector_cosine_ops`, `vector_ip_ops`).
- **Session GUCs**: `hnsw.ef_search` (default `40`), `hnsw.iterative_scan` (`off` | `relaxed_order` [default] | `strict_order`), `hnsw.max_scan_tuples` (default `20000`), `hnsw.catchup_timeout_ms` (default `200`).
   - Exact MVCC & RYOW visibility (multi-version HNSW nodes + `DeltaStore` version chains + `WaitForVisibleTs` catch-up + `safe_gc_ts`-gated compaction, never returning uncommitted, rolled-back, deleted, or post-snapshot rows), iterative filtered search, and Zero-WAL `SIGKILL` crash recovery.
3. **3-Way CBO Path Selection + PAX Columnar Support**:
   - PAX columnar replicas natively store `VECTOR(dim)` columns in contiguous little-endian `float32` blocks for high-throughput SIMD brute-force scans.
   - CBO models and compares `PhysicalVectorIndexScan` (HNSW), `PhysicalIndexScan + PhysicalTopN` (B-Tree + exact rerank), and `PhysicalColumnarScan / PhysicalSeqScan + PhysicalTopN`.
4. **Full Verification & Benchmarks**:
   - Unit, integration, concurrent MVCC/RYOW, transactional DDL, `SIGKILL` crash-recovery, `ASan/UBSan`, `TSan`, live `psql`/`psycopg3` E2E tests, an ANN Recall@K / QPS / filtered-search benchmark suite, and a hands-on `examples/` demo.

### Non-Goals (Explicitly Deferred to Future Independent Projects)
- **Vector quantization** (`halfvec` / float16, SQ8 scalar quantization, Binary Quantization, Product Quantization) — `.hnsw` binary headers reserve an `encoding` enum byte so quantization can plug in later without breaking the file layout.
- **IVFFlat / DiskANN** index types — only `HNSW` is built in this milestone.
- **Full-text search / BM25 inverted indexes** — separate future project.
- **PostgreSQL binary wire format (`format = 1`)** — `VECTOR` uses the existing PostgreSQL v3 text wire protocol (`format = 0`).

### Anti-Goals (Failure Conditions Even If Features "Work")
- **Duplicating existing engine infrastructure**: no second change feed, no second deferred-drop queue, no unmanaged background thread pool, no separate catalog table for vector indexes, and no memory allocations invisible to `RootMemoryPool`.
- **Degrading OLTP write latency or isolation**: DML on tables with an HNSW index MUST NOT hold HNSW graph locks or perform graph traversal on the commit critical path.
- **Silent recall/visibility bugs**: an HNSW scan MUST NEVER leak deleted/uncommitted rows, skip RYOW writes in the same transaction, or silently return stale results while an index is resyncing.
- **Violating RockSQL's 6-library acyclic CMake DAG or `check_layer_deps.py` compile firewalls**.

---

## 3. Architectural Approaches Considered

Three concrete architectures were evaluated for HNSW persistence, DML maintenance, MVCC visibility, and crash recovery:

### Approach A: `ChangeStream`-Fed Persistent HNSW Engine (Mirroring `ColumnarReplica`) — **Selected**
- HNSW indexes live in `src/vector_index/` (parallel to `src/columnar/` inside `rocksql_execution`), managed by `VectorIndexManager`.
- **Writes**: `INSERT`/`UPDATE`/`DELETE` write only to RocksDB `cf_data` (zero HNSW locks, zero write amplification, zero MVCC graph conflicts). Post-commit `ChangeStream` feeds a cooperative background worker (`CooperativeScheduler`) that appends events into a bounded per-index `DeltaBuffer` and batch-merges them into a contiguous memory-resident HNSW graph (`tombstone` bitset for deletes/updates, cooperative `L2_OLAP` compaction).
- **Persistence & Recovery**: Zero-WAL flat `.hnsw` snapshots (`XXH3-64` checksummed) + atomic `manifest` files; `SIGKILL` recovery uses the exact Dekker fence (`ChangeStream::Subscribe` before sampling `recovered_ts`) + `StorageAccess::ForEachRawDataDeltaInRange` tail replay (or live snapshot rebuild if `applied_ts + 1 < FullHistoryTsLow()`).
- **Reads**: Exact MVCC + RYOW by merging stateful HNSW iterative search + SIMD `DeltaBuffer` scan + `TxnWriteBuffer` RYOW overlay, followed by batched `Txn` point lookup verification and residual `WHERE` filtering.
- **Tradeoffs**: Brief bounded delta window after huge bulk inserts (seamlessly covered by `DeltaBuffer` scan or automatic exact-scan fallback during `RESYNC_REQUIRED`); active HNSW graphs consume RAM governed by `RootMemoryPool`.

### Approach B: Synchronous RocksDB `cf_index` KV Graph Storage
- Store every HNSW node vector and adjacency list as UDT KV entries in `cf_index`, mutating them synchronously inside DML transactions.
- **Why rejected**: Each insert mutates ~32–64 bidirectional neighbor lists across layers, causing severe MVCC write-write conflict aborts (`40001`) under concurrent inserts (or forcing a global graph write lock), while per-hop LSM lookups + deserialization destroy SIMD search throughput by 1–2 orders of magnitude.

### Approach C: Synchronous Post-Commit In-Memory HNSW + Periodic Snapshot
- Update an in-memory concurrent HNSW graph synchronously during transaction commit barrier, periodically checkpointing to disk.
- **Why rejected**: Places millisecond-scale HNSW graph traversal directly on the OLTP commit critical path, breaking RockSQL's 3-stage Group Commit throughput and `OLTP_SHIELDED` P99 isolation, while introducing complex fine-grained lock/rollback interactions.

**Decision**: **Approach A** delivers maximum search QPS, zero OLTP write-path regression, strict MVCC/RYOW semantics, and seamless architectural reuse of RockSQL's proven `ChangeStream` + Dekker Fence + `RootMemoryPool` + `CooperativeScheduler` + `DeferredDropQueue` foundation.

---

## 4. Infrastructure Reuse & Upgrade Matrix

To prevent parallel/duplicate subsystems, this design strictly reuses or upgrades existing shared mechanisms:

| Capability | Existing Subsystem | Action | Details |
| :--- | :--- | :--- | :--- |
| Type & VarLen Storage | `LogicalType`, `VectorBuffer::StringHeap`, `CompactStringSlot`, `RowCodec` v2, `RowLayout` | **Extend** | Add `TypeId::VECTOR` to `IsVarLenBytes()`; store `uint16_t vector_dim` inside existing `LogicalType` padding bytes (`sizeof(LogicalType)` stays 24B). |
| Index Catalog & DDL Lifecycle | `IndexCatalogEntry`, `catalog.proto`, `CatalogStore`, `MetadataLockPlanner`, `PlanCacheManager`, `pg_class`/`pg_index`/`pg_am` | **Extend** | Add `IndexAccessMethod { BTREE, HNSW }` and `std::optional<HnswIndexSpec>` directly to `IndexCatalogEntry` instead of a parallel catalog table. |
| Post-Commit Change Feed | `TxnManager::change_stream()` (`ChangeStream`) | **Reuse as-is** | Already supports multiple independent RAII `Subscription`s per `table_id` (a table can simultaneously have a `ColumnarReplica` and multiple HNSW indexes). |
| Crash-Recovery Delta Replay | `StorageAccess::ForEachRawDataDeltaInRange` | **Reuse as-is** | Replays `(applied_ts, recovered_ts]` UDT mutations from `cf_data` during Zero-WAL `SIGKILL` recovery. |
| Atomic File & Manifest I/O | `src/columnar/columnar_manifest.cpp` atomic `tmp + fsync + rename + dir_fsync` | **Extract & Share** | Extract shared `common/base/atomic_file.hpp/.cpp` utility used by both `src/columnar/` and `src/vector_index/`. |
| Deferred Directory Reclamation | `DeferredDropQueue` (`cf_sys["gc_drop:*"]`) | **Upgrade** | Generalize `DeferredDropEntry` from `columnar_replica_ids` only to support unified sidecar artifact drops (`columnar_replica_ids` + `vector_artifact_ids`, with typed callback registration) and a shared monotonic sidecar artifact ID allocator. |
| Online Prebuild DDL Lifecycle | `Session::ExecuteDdl` `PrebuiltColumnarBackfill` + `SHARE_UPDATE_EXCLUSIVE` | **Upgrade** | Generalize `PrebuiltColumnarBackfill` into a shared online non-blocking sidecar prebuild hook used by both `ALTER TABLE SET (columnar_replica = on)` and `CREATE INDEX ... USING hnsw`. |
| Memory Governance | `RootMemoryPool` (`common/memory_pool.hpp`) | **Extend** | Add `MemoryPoolKind::VECTOR_INDEX` tier with a bounded sub-cap under the single `total_tracked_bytes_` atomic ceiling (visible in `pg_catalog.rocksql_memory_pools`). |
| Background Scheduling | `CooperativeScheduler` + `ScopedBlockingWait` | **Reuse as-is** | Schedule HNSW sync at `L1_INTERACTIVE` and compaction/checkpointing at `L2_OLAP`; zero detached thread pools. |
| Catch-Up & MVCC GC Watermark | `WaitForVisibleTs` (`ColumnarManager`) & `Database` / `MvccGc` min-applied-ts | **Extend** | Reuse bounded `WaitForVisibleTs` catch-up (with exact-scan fallback on timeout) and coordinate `MinDurableAppliedTs()` + `safe_gc_ts` across both `ColumnarManager` and `VectorIndexManager`. |
| RYOW Uncommitted Writes | `Transaction::ForEachPrefixIncludingLatest` / `TxnWriteBuffer` | **Reuse + Small Helper** | Add fast `TxnWriteBuffer::HasWritesInPrefix(prefix)` check so read-only / non-mutating transactions skip RYOW overlay in O(1). |
| Columnar Storage | `PaxSegmentWriter`, `PaxSegmentReader`, `PaxEncoder` | **Extend** | Store `TypeId::VECTOR` in contiguous `PLAIN` float32 blocks (skipping general compression by default for high-entropy float data). |
| Session GUCs & Telemetry | `GucRegistry`, `pg_catalog/live_tables.cpp`, `pg_catalog/static_tables.cpp` | **Extend** | Register `hnsw.ef_search`, `hnsw.iterative_scan`, `hnsw.max_scan_tuples`, `hnsw.catchup_timeout_ms`, `pg_am.hnsw`, and `pg_catalog.rocksql_vector_indexes`. |

---

## 5. Detailed Subsystem Design

### 5.1 Module Placement & Build DAG Compliance

RockSQL's 6-library acyclic CMake DAG (`0` SCCs) is preserved without adding a new CMake library:

- **`rocksql_common`**:
  - `src/common/base/atomic_file.hpp/.cpp` — shared atomic file write/rename/fsync helper migrated from `src/columnar/`.
  - `src/common/types/type.hpp/.cpp` — `TypeId::VECTOR`, `LogicalType::Vector(uint16_t dim)`, `kMaxVectorDim = 16000`, `PgOid()` (`6000` / `6001`).
  - `src/common/types/vector_codec.hpp/.cpp` — `pgvector` text parser/formatter (`[1.5,-2,3]`), strict finite-float validation (rejects `NaN`/`Inf`), packed little-endian `float32` binary encoding.
  - `src/common/types/vector_ops.hpp/.cpp` — SIMD distance & norm kernels (NEON / AVX2+FMA / scalar): `L2DistanceSq`, `L2Distance`, `InnerProduct`, `CosineDistance`, `VectorNorm`, `NormalizeL2`, element-wise `+`/`-`/`*`.
  - `src/common/memory_pool.hpp/.cpp` — `MemoryPoolKind::VECTOR_INDEX` tier.
  - `src/common/engine_telemetry.hpp` — `VectorIndexTelemetryRow` struct for `pg_catalog.rocksql_vector_indexes`.
- **`rocksql_storage`**:
  - `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_ddl_*.cpp` — `IndexAccessMethod`, `VectorDistanceMetric`, `HnswIndexSpec`, `DeferredDropQueue` sidecar artifact generalization.
  - `src/catalog/pg_catalog/{static_tables,live_tables,pg_formatters}.cpp` — `pg_type` (`vector`/`_vector`), `pg_am` (`hnsw`), `pg_class.reloptions`, `pg_get_indexdef`, `rocksql_vector_indexes`.
  - `src/storage/row_codec.cpp`, `src/storage/key_codec.cpp`, `src/txn/txn_write_buffer.hpp` — `TypeId::VECTOR` support + O(1) `HasWritesInPrefix`.
- **`rocksql_core`**:
  - `src/function/builtins/vector.cpp` — distance operators (`<->`, `<=>`, `<#>`), arithmetic operators, scalar functions, `SUM(vector)` / `AVG(vector)` aggregates.
  - `src/plan/physical_plan.hpp`, `src/plan/explain.cpp` — `PhysicalVectorIndexScanNode` IR + `EXPLAIN (ANALYZE, BUFFERS)` formatting.
- **`rocksql_execution`**:
  - `src/vector_index/` — `hnsw_graph.{hpp,cpp}`, `hnsw_format.{hpp,cpp}`, `vector_delta_store.{hpp,cpp}`, `vector_index.{hpp,cpp}`, `vector_index_manager.{hpp,cpp}` (isolated identically to `src/columnar/`: depends strictly on `common/`, `storage/storage_access.hpp`, `txn/change_stream.hpp`, `catalog/`; zero `execution/`, `optimizer/`, `parser/`, `binder/`, `server/`, `<rocksdb/...>`).
  - `src/columnar/pax_*.cpp` — `TypeId::VECTOR` support in PAX writer/reader/encoder.
  - `src/execution/operators/vector_index_scan.{hpp,cpp}` + `src/execution/pipeline_builder_scans.cpp` — `PhysicalVectorIndexScan` operator with iterative search, RYOW merge, MVCC verification, residual filtering, and fallback.
- **`rocksql_frontend`**:
  - `src/parser/{parse_expr,parse_ddl,ast,ast_format}.cpp` — `vector(N)` type parsing, `<->`/`<=>`/`<#>` binary operators, `USING hnsw (col <opclass>) WITH (m=..., ef_construction=...)`.
  - `src/binder/{bind_expr,bind_ddl,bind_functions}.cpp` — dimension compatibility checks, operator binding, `CREATE INDEX USING hnsw` validation.
  - `src/optimizer/{cbo/cost_model_physical,physical/physical_scan_candidates,physical/physical_optimizer}.cpp` — Top-K vector NN pattern recognition and 3-way cost comparison.
- **`rocksql_server`**:
  - `src/ddl/{ddl_executor,alter_table_*}.cpp` — online/transactional HNSW build, `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE` integration.
  - `src/server/{database,session,guc_registry}.cpp` — `VectorIndexManager` lifecycle, startup `RecoverOnOpen()`, `hnsw.*` GUCs, shutdown order.
- **`scripts/check_layer_deps.py`** — add compile-firewall rule enforcing `src/vector_index/` isolation (same invariants as `src/columnar/`).

---

### 5.2 `VECTOR(dim)` Type System, Wire Format & SIMD Kernels

#### Type Representation
- `TypeId::VECTOR` added to `TypeId` enum.
- `LogicalType` stores `uint16_t vector_dim = 0` inside existing struct padding between `uint8_t scale` and `std::shared_ptr<const ExtraTypeInfo> extra_info` (`sizeof(LogicalType)` remains 24 bytes).
  - `vector_dim == 0`: unconstrained `vector` (allowed in expressions, function parameters, casts, and columns without HNSW index).
  - `1 <= vector_dim <= 16000` (`kMaxVectorDim = 16000`): fixed-dimension `vector(dim)` (enforced on `INSERT`/`UPDATE`/cast; required by `CREATE INDEX ... USING hnsw`).
- `LogicalType::IsVarLenBytes()` returns `true` for `TypeId::VECTOR`:
  - Stored in `VectorBuffer::StringHeap` and `CompactStringSlot` as raw tightly packed little-endian `float[dim]` (`byte_len = dim * sizeof(float)`).
  - Automatically works with `Vector`, `DataChunk`, `RowLayout`, `TupleDataCollection`, `Sort`, `HashAgg`, `Window`, `SpillEngine`, and `RowCodec` v2 with zero custom heap machinery.
- **PostgreSQL OIDs & `pg_type`**:
  - `vector`: `oid = 6000`, `typlen = -1`, `typbyval = false`, `typtype = 'b'`, `typcategory = 'U'`, `typarray = 6001`, `atttypmod = (dim > 0 ? dim : -1)`.
  - `_vector`: `oid = 6001`, `typlen = -1`, `typbyval = false`, `typtype = 'b'`, `typcategory = 'A'`, `typelem = 6000`.
  - `format_type(6000, dim)` returns `"vector(dim)"` when `dim > 0`, else `"vector"`.
- **Dimension Validation & Semantics (Matching `pgvector`)**:
  - Parsing text `'[a, b, c]'`: whitespace tolerated, rejects empty `'[]'` (dim 0 invalid), rejects `NaN`, `Infinity`, `-Infinity`, and `dim > 16000` with SQLSTATE `22023` (`INVALID_PARAMETER_VALUE`).
  - Writing a vector of dimension `d1` into a column of `VECTOR(d2)` (`d2 > 0, d1 != d2`) fails with SQLSTATE `22000` (`expected <d2> dimensions, not <d1>`).
  - Binary vector operations (`<->`, `<=>`, `<#>`, `+`, `-`, `*`) on mismatched dimensions fail with SQLSTATE `22000` (`different vector dimensions <d1> and <d2>`).
  - Equality & lexicographical comparison (`=`, `<>`, `<`, `<=`, `>`, `>=`) compare element-by-element (then by length if unconstrained), enabling `DISTINCT`, `GROUP BY`, `ORDER BY vec`, and `KeyCodec` if ever used in sort keys.
  - Casts: `TEXT -> VECTOR[(dim)]` (explicit & assignment/unknown-literal), `VECTOR -> TEXT`, `FLOAT8[] / INT4[] / INT8[] -> VECTOR[(dim)]` (explicit, rejects NULL elements or non-finite values), `VECTOR -> FLOAT8[]` (explicit).
  - Cosine distance edge case: if either vector has L2 norm `== 0`, `cosine_distance` returns `NaN` (matching `pgvector` IEEE-754 behavior); inside HNSW cosine index, zero-norm vectors are stored with a `is_zero_norm` flag and assigned distance `+inf` during graph traversal so they never corrupt neighbor selection, while exact post-verification computes canonical SQL distance.

#### Operators & Functions (`src/function/builtins/vector.cpp`)
- **Distance operators & scalar functions** (all `IMMUTABLE`, `STRICT`, return `FLOAT8`):
  - `a <-> b` / `l2_distance(a, b)` = $\sqrt{\sum (a_i - b_i)^2}$
  - `a <=> b` / `cosine_distance(a, b)` = $1 - \frac{a \cdot b}{\|a\|_2 \|b\|_2}$
  - `a <#> b` / `inner_product(a, b)`: note `pgvector` convention — **`a <#> b` returns negative inner product `-(a · b)`** so `ORDER BY a <#> $q ASC LIMIT k` finds the largest inner product, whereas **`inner_product(a, b)` returns positive `a · b`**! Both are implemented to match `pgvector` exactly.
- **Arithmetic & utility functions**:
  - `vector + vector`, `vector - vector`, `vector * vector` (element-wise, returns `VECTOR` with matching dim)
  - `vector_dims(vector) -> int4`
  - `vector_norm(vector) -> float8`
  - `l2_normalize(vector) -> vector` (returns zero vector unchanged if norm == 0, matching `pgvector`)
  - `subvector(vector, int4 start_1based, int4 count) -> vector`
- **Aggregate functions**:
  - `SUM(vector) -> vector` (element-wise float64 accumulator -> float32 output; rejects mixed dimensions within a group; NULL on empty/all-NULL group)
  - `AVG(vector) -> vector` (element-wise float64 sum / count -> float32 output)

#### SIMD Distance Kernels (`src/common/types/vector_ops.hpp/.cpp`)
- Compile-time architecture dispatch:
  - `__ARM_NEON`: 4-way unrolled `vmlaq_f32` (`float32x4_t`, 16 floats per loop iteration) with scalar tail.
  - `__AVX2__`: 4-way unrolled `_mm256_fmadd_ps` (`__m256`, 32 floats per loop iteration) with scalar tail.
  - Portable C++20 scalar fallback with 4-way accumulator unrolling.
- Single-pass fused cosine kernel computes `(dot, norm_a_sq, norm_b_sq)` simultaneously to halve memory bandwidth when vectors are not pre-normalized.
- Alignment-safe loads (`vld1q_f32` / `_mm256_loadu_ps`) so both 64B-aligned HNSW/PAX buffers and unaligned `StringHeap` slices run at full SIMD speed without UB.

---

### 5.3 Unified Catalog, DDL & `pg_catalog` Reflection

#### `IndexCatalogEntry` Extension
No new catalog object type is introduced. `IndexCatalogEntry` and `pb::IndexCatalogEntryPb` gain:

```cpp
enum class IndexAccessMethod : uint8_t {
  BTREE = 0,
  HNSW = 1,
};

enum class VectorDistanceMetric : uint8_t {
  L2 = 0,      // vector_l2_ops     (<->)
  COSINE = 1,  // vector_cosine_ops (<=>)
  IP = 2,      // vector_ip_ops     (<#>)
};

struct HnswIndexSpec {
  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  uint32_t m = 16;                 // Range [2, 100]
  uint32_t ef_construction = 64;   // Range [4, 1000]
  uint64_t artifact_id = 0;        // Monotonic on-disk dir ID (`v_<artifact_id>`)
};
```

- Existing B-Tree code paths (`Insert`, `Update`, `Delete`, B-Tree `IndexSelection`, `AlterTable` B-Tree rebuild) simply skip entries where `idx.access_method != IndexAccessMethod::BTREE`.
- Existing `IndexCatalogEntry` invariants (`created_commit_ts` snapshot visibility gating, `DROP INDEX`, `DROP TABLE`, `ALTER TABLE DROP COLUMN` / `ALTER COLUMN TYPE`, `MetadataLockPlanner`, `PlanCacheManager` schema-epoch invalidation) automatically apply to HNSW indexes.

#### DDL Syntax & Validation
```sql
CREATE INDEX [IF NOT EXISTS] idx_name
  ON [schema.]table_name
  USING hnsw (col_name vector_cosine_ops)
  [WITH (m = 16, ef_construction = 64)];
```
- **Opclass**: `vector_l2_ops`, `vector_cosine_ops`, or `vector_ip_ops` (if omitted on a `VECTOR(dim)` column, default to `vector_l2_ops` or require explicit opclass? **Decision**: allow omitting opclass to default to `vector_l2_ops` while accepting all 3 standard `pgvector` opclass names, including schema-qualified `pg_catalog.vector_*_ops` — matches ergonomic usage and 100% of `pgvector` DDL scripts).
- **Validation**:
  - Reject `CREATE UNIQUE INDEX ... USING hnsw` (`0A000`: access method "hnsw" does not support unique indexes).
  - Reject multi-column HNSW index (`0A000`: hnsw index supports exactly one column).
  - Target column MUST be `TypeId::VECTOR` with fixed `vector_dim > 0` (`42601` / `22023`: column does not have dimensions).
  - Validate `2 <= m <= 100`, `4 <= ef_construction <= 1000`, and `ef_construction >= 2 * m` (matching `pgvector`).
- **Online Non-Blocking DDL Lifecycle (User Decision 2B — Strictly Mirroring `ALTER TABLE SET (columnar_replica = on)`)**:
  - `CREATE INDEX ... USING hnsw` is strictly an **online, non-blocking autocommit DDL**:
    - Rejects explicit transaction blocks (`BEGIN ... COMMIT` / `SAVEPOINT`) with SQLSTATE `25001` (`ACTIVE_SQL_TRANSACTION`: `"CREATE INDEX ... USING hnsw cannot run inside a transaction block"`), matching `ALTER TABLE SET (columnar_replica = on)` and avoiding duplicate `TxnDdlJournal` savepoint artifact rollback machinery.
    - Acquires `SHARE_UPDATE_EXCLUSIVE` via `MetadataLockPlanner` (does NOT block concurrent OLTP `SELECT`/`INSERT`/`UPDATE`/`DELETE`).
    - Reuses the generalized online sidecar prebuild lifecycle (`PrebuiltSidecarBackfill` in `Session::ExecuteDdl`):
      1. Allocate monotonic `artifact_id` (`CatalogStore::AllocateSidecarArtifactId()`, unified with `next_replica_id_`).
      2. Subscribe `ChangeStream` on `table_id` strictly BEFORE sampling `build_read_ts` (Dekker fence).
      3. Scan committed rows from `cf_data` at `build_read_ts`, build the HNSW graph cooperatively on `CooperativeScheduler` (checking `VECTOR_INDEX` memory budget and cancellation), and write `.hnsw` + atomic `manifest.bin` into `<data_dir>/vector_indexes/v_<artifact_id>/`.
      4. Commit `IndexCatalogEntry` into `cf_meta` with `created_commit_ts = commit_ts` (bumping `schema_epoch` / invalidating plan cache), then call `VectorIndexManager::ActivatePrebuiltIndex(...)` draining `(build_read_ts, commit_ts]` from `pre_build_sub` (falling back to `ForEachRawDataDeltaInRange` if `RESYNC_REQUIRED`). On any error or cancellation, delete the staging directory immediately.
  - `DROP INDEX` / `DROP TABLE` / `ALTER TABLE` (column drop / type change / full rewrite): record `artifact_id` into `DeferredDropQueue` (`cf_sys["gc_drop:*"]`) in the same atomic `cf_meta` commit batch; `VectorIndexManager` detaches the retired index immediately and unlinks `v_<artifact_id>` only after `safe_gc_ts >= drop_ts` via `DeferredDropQueue`'s registered callback.
  - `TRUNCATE`: resets graph generation cleanly via `ChangeOp::TRUNCATE` (advancing `min_visible_snapshot_ts = truncate_commit_ts` so older snapshots fall back to exact scan), retiring the old generation file safely.

#### `pg_catalog` & Telemetry
- `pg_am`: add `{kHnswAmOid (600), "hnsw", 0, "i"}`.
- `pg_class`: HNSW index rows emit `relam = 600` and `reloptions = {"m=...", "ef_construction=..."}`.
- `pg_get_indexdef`: formats `CREATE INDEX <name> ON <schema>.<table> USING hnsw (<col> <opclass>) WITH (m='<m>', ef_construction='<ef>')`.
- New live telemetry view `pg_catalog.rocksql_vector_indexes`:
  - Columns: `schema_name`, `table_name`, `index_name`, `metric`, `dim`, `m`, `ef_construction`, `state` (`READY` | `RESYNCING` | `EVICTED`), `node_count`, `live_nodes`, `tombstone_nodes`, `delta_entries`, `memory_bytes`, `applied_ts`, `lag_ts`, `generation`.

---

### 5.4 Persistent Multi-Version HNSW Engine, Delta Buffer & Crash Recovery (`src/vector_index/`)

#### Multi-Version Graph Data Structure (`HnswGraph`, User Decision 1A)
Mirroring `ColumnarReplica`'s MVCC snapshot visibility model (`1:1` parity):
- **Contiguous SIMD-friendly layout**:
  - Internal `node_id` (`uint32_t`, `0..N-1`).
  - `vectors_`: 64-byte-aligned flat `std::vector<float>` (`N * dim`). For `COSINE`, vectors stored inside `HnswGraph` are L2-normalized on insert (with a per-node `is_zero_norm` bitset) so every graph hop executes a single SIMD dot product (`1.0f - dot`) instead of 3-accumulator norm division; raw table vectors in RocksDB/PAX remain untouched.
  - `level0_links_`: flat fixed-stride `uint32_t` array (`N * (1 + 2 * M)` — count + up to `2 * M` neighbor `node_id`s per node) for zero pointer chasing on the hot bottom layer.
  - `upper_links_`: compact per-node level vector (`level >= 1`, up to `M` neighbors per level).
  - `node_timestamps_`: per-node `struct NodeMvccTs { uint64_t insert_ts; uint64_t delete_ts; }` (`16 B/node`, `< 0.26%` overhead on 1536D vectors; `delete_ts == UINT64_MAX` while live).
    - A node is visible to `snapshot_read_ts` iff `insert_ts <= snapshot_read_ts && snapshot_read_ts < delete_ts`.
    - `UPDATE` stamps `delete_ts = commit_ts` on the old `node_id` (leaving it reachable for older `REPEATABLE READ` / `SERIALIZABLE` snapshots!) and inserts a new `node_id` with `insert_ts = commit_ts, delete_ts = UINT64_MAX`.
    - `DELETE` stamps `delete_ts = commit_ts` on the active `node_id`.
  - `pk_to_latest_node_`: `ankerl::unordered_dense::map<std::string, uint32_t>` (logical PK -> latest active `node_id` for O(1) delete/update stamping).
  - `node_to_pk_`: compact arena (`std::vector<uint32_t>` offsets + flat `std::string` byte buffer) mapping `node_id -> logical_pk`.
  - `min_visible_snapshot_ts_`: initialized to `created_commit_ts` (and advanced to `truncate_commit_ts` on `TRUNCATE` or `recovered_ts` on full snapshot rebuild). Any snapshot with `snapshot_read_ts < min_visible_snapshot_ts_` safely falls back to exact scan.
- **Insertion & Heuristic Neighbor Selection**:
  - Standard Malkov & Yashunin HNSW algorithm (`mL = 1.0 / ln(M)`), deterministic seedable PRNG per index, and **Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC`)** with `keepPrunedConnections = true` so clustered real-world embeddings maintain high recall.
  - Bulk build (`CREATE INDEX` / rebuild / compaction) parallelizes insertion across worker tasks on `CooperativeScheduler` using per-node locks during build, then freezes into a read-optimized state.
- **Memory Accounting & Pressure Policy (Builder Call — Verified)**:
  - Every `HnswGraph` and `VectorDeltaStore` reserves exact bytes in `RootMemoryPool` under `MemoryPoolKind::VECTOR_INDEX`.
  - **Bounded Sub-Cap**: `DbConfig::vector_index_memory_budget_bytes` caps resident vector index memory (defaulting to `50%` of `OlapCapBytes()` when `max_query_memory_bytes > 0`, and `0` = unlimited when `max_query_memory_bytes == 0`). This prevents resident HNSW graphs from starving OLAP spillable operators or infringing on `OLTP_SHIELDED`.
  - **During `CREATE INDEX ... USING hnsw`**: reserves build memory against the sub-cap (evicting LRU clean checkpointed cold indexes first if needed); if still insufficient, aborts cleanly with SQLSTATE `53200` (`OUT_OF_MEMORY`) and removes the staging directory.
  - **During background `VectorSyncWorker` merge**: post-commit OLTP writes must never fail. If merging a delta batch would breach the sub-cap even after LRU eviction of other clean indexes, the worker checkpoints the current graph to disk, unsubscribes its `ChangeStream`, frees the RAM graph, and transitions the index to `state = EVICTED` (queries fall back cleanly to exact scan until reloaded on demand when budget permits).

#### Concurrency, Multi-Version `VectorDeltaStore` & `WaitForVisibleTs` (`VectorIndex`)
Mirroring `ColumnarReplica` + `ColumnarManager`:
- `VectorIndex` holds:
  1. `std::shared_ptr<const HnswSnapshot>` (containing `graph`, `applied_ts`, `min_visible_snapshot_ts`, `generation`) protected by a short leaf `snapshot_mu_` — readers copy the `shared_ptr` in nanoseconds and never block writers or disk I/O.
  2. `VectorDeltaStore`: bounded in-memory multi-version store (`logical_pk -> SmallVector<DeltaVersion { insert_ts, delete_ts, is_delete, vector_bytes }>`, sorted by `insert_ts`) protected by `std::shared_mutex delta_mu_`. Supports exact point-in-time snapshot visibility (`insert_ts <= read_ts && read_ts < delete_ts`) identical to `columnar::DeltaStore`.
  3. `visible_ts_` (`std::atomic<uint64_t>`): highest committed timestamp fully absorbed into `HnswSnapshot + VectorDeltaStore`, plus `WaitForVisibleTs(target_ts, timeout_ms, cancel_check)` using `ScopedBlockingWait` (identical to `ColumnarManager::WaitForVisibleTs`).
- **Steady-State Sync (`VectorSyncWorker` on `CooperativeScheduler` at `L1_INTERACTIVE`)**:
  - Polls `ChangeStream` for subscribed tables.
  - Decodes only the indexed vector column from `ChangeEvent::row_payload` via `RowCodec` O(1) single-column projection (or stamps `delete_ts` on `DELETE` / resets on `TRUNCATE`), appends to `VectorDeltaStore`, and advances `visible_ts_`.
  - **Batch Graph Merge**: once `VectorDeltaStore` reaches `delta_merge_entries` (default `1024`) or `delta_merge_bytes` (default `8 MiB`) or idle flush timer (`500 ms`), the sync worker drains delta versions into the working `HnswGraph` (stamping `delete_ts = commit_ts` on superseded `node_id`s and inserting new `node_id`s with `insert_ts = commit_ts`), preserving full multi-version history until `safe_gc_ts` passes `delete_ts`.
  - **Null Vectors**: rows where the indexed vector column is `NULL` are omitted from HNSW (and if an `UPDATE` changes a non-NULL vector to `NULL`, the previous `node_id` has `delete_ts = commit_ts` stamped).
- **Resync on `ChangePollStatus::RESYNC_REQUIRED`**:
  - Marks index `state = RESYNCING` (atomic), triggers cooperative background rebuild from live RocksDB `cf_data` snapshot with Dekker fence, advances `min_visible_snapshot_ts = rebuild_ts`, swaps in the rebuilt snapshot, and restores `state = READY`. While `RESYNCING`, queries automatically fall back to exact scan.

#### Zero-WAL Persistence Format (`.hnsw`) & `SIGKILL` Recovery
- Directory layout: `<data_dir>/vector_indexes/v_<artifact_id>/`
  - `manifest.bin` (atomic write via shared `common/base/atomic_file.hpp`): `magic`, `version=1`, `generation`, `applied_ts`, `min_visible_snapshot_ts`, `active_graph_filename`, `checksum`.
  - `g_<generation>.hnsw`:
    - Fixed 80-byte header: `magic = "RSK_HNSW"`, `version = 1`, `encoding = 0 (FLOAT32_RAW)`, `metric`, `dim`, `m`, `ef_construction`, `node_count`, `live_count`, `max_level`, `entry_point`, `applied_ts`, `min_visible_snapshot_ts`, `generation`.
    - Contiguous binary sections: aligned `vectors_`, `level0_links_`, `upper_links_`, `node_timestamps_` (`insert_ts`, `delete_ts`), `node_to_pk_` arena.
    - Trailing 8-byte `XXH3-64` checksum over header + all sections.
- **Checkpoint & GC-Safe Compaction Policy**:
  - Background `L2_OLAP` checkpoint triggers when uncheckpointed merges exceed `checkpoint_min_mutations` (default `4096`) or on clean `Database::Close()`.
  - Compaction triggers on `L2_OLAP` when **reclaimable** dead nodes (`delete_ts <= safe_gc_ts`) satisfy `reclaimable_nodes / node_count >= 0.20` and `reclaimable_nodes >= 1024`: builds a fresh graph lock-free containing all nodes with `delete_ts > safe_gc_ts` (keeping live + still-visible historical nodes!), merges incremental deltas, writes `g_<gen+1>.hnsw` + atomic `manifest.bin`, swaps `HnswSnapshot`, and unlinks `g_<gen>.hnsw`.
- **`SIGKILL` Recovery (`VectorIndexManager::RecoverOnOpen`)**:
  1. Remove any stray `.tmp*` files and any `v_<id>` directories not owned by an active `IndexCatalogEntry` or pending `DeferredDropQueue` entry.
  2. For each active HNSW `IndexCatalogEntry`:
     - Subscribe `ChangeStream` strictly BEFORE sampling `recovered_ts = sub.attached_visible_ts()` (Dekker fence).
     - Load `manifest.bin` + `g_<gen>.hnsw` and validate `XXH3-64` checksum.
     - If valid and `applied_ts + 1 >= storage->FullHistoryTsLow()`: replay `(applied_ts, recovered_ts]` from `cf_data` via `StorageAccess::ForEachRawDataDeltaInRange`, applying multi-version inserts/updates/deletes directly into the graph.
     - Otherwise (missing checkpoint, corrupt checksum, or GC advanced past `applied_ts`): rebuild cleanly from live `cf_data` snapshot at `recovered_ts` (`min_visible_snapshot_ts = recovered_ts`) and write fresh checkpoint.

---

### 5.5 MVCC/RYOW Execution & Iterative Filtered Search (`PhysicalVectorIndexScan`)

#### Execution Flow
Given `PhysicalVectorIndexScanNode(table_id, index_id, metric, query_vec_expr, limit_k, offset_o, residual_filter, output_cols, col_is_not_null)`:
1. **Runtime Query Vector & GUC Evaluation**:
   - Read active session GUCs (`hnsw.ef_search`, `hnsw.iterative_scan`, `hnsw.max_scan_tuples`, `hnsw.catchup_timeout_ms`) from `ExecContext::QueryConfig`.
   - Evaluate `query_vec_expr` once (handles literals and `$1` prepared parameters). If `NULL` or `is_zero_norm` under `COSINE` -> fall back to exact scan to preserve canonical SQL `NULLS LAST` / `NaN` semantics. If dimension mismatches column dim -> return SQLSTATE `22000`.
2. **Eligibility, Snapshot Gate & Bounded Catch-Up**:
   - Look up live `VectorIndex` handle from `VectorIndexManager`.
   - Fall back seamlessly to exact scan (`RowStoreScanSession` / `ColumnarScan` + bounded `TopN`) if:
     - Index is missing or `state != READY` (`RESYNCING` or `EVICTED`), OR
     - `txn->snapshot_read_ts() < std::max(idx.created_commit_ts, snap->min_visible_snapshot_ts)` (historical snapshot predates index creation or `TRUNCATE`/rebuild), OR
     - `limit_k + offset_o` exceeds `hnsw.max_scan_tuples` (when `iterative_scan != off`).
   - **Forward Freshness Catch-Up**: if `txn->snapshot_read_ts() > index->visible_ts()`, call `VectorIndexManager::WaitForVisibleTs(index_id, txn->snapshot_read_ts(), catchup_timeout_ms, cancel_check)` (reusing `ScopedBlockingWait`). If catch-up times out (e.g. during a massive concurrent bulk load), seamlessly fall back to exact scan rather than returning stale results.
3. **RYOW Uncommitted Overlay**:
   - If `txn->HasWritesInPrefix(table_prefix)` is `true`, iterate uncommitted writes for `table_id` once to collect:
     - `ryow_superseded_pks` (set of PKs deleted or updated in this transaction — suppresses committed HNSW/Delta versions)
     - `ryow_live_candidates` (newly inserted or updated non-NULL vectors in this transaction with exact SIMD distances).
4. **Stateful Multi-Version Iterative Search (`pgvector 0.8`-style)**:
   - Open a stateful `HnswSearchCursor` on the pinned `HnswSnapshot` (retaining `visited` bitset and unexpanded candidate min-heap across iterations so expanding the search never restarts from scratch!).
   - Inside `HnswSearchCursor`, graph traversal walks through all links (keeping graph connectivity intact across deletes/updates) but emits a `node_id` as a candidate **strictly when** `node.insert_ts <= snapshot_read_ts && snapshot_read_ts < node.delete_ts`.
   - Scan `VectorDeltaStore` once at `snapshot_read_ts` with SIMD (resolving each PK's visible version at `snapshot_read_ts`), merging live delta candidates into the candidate stream and recording delta-superseded PKs.
   - Loop starting at `batch_ef = max(target_k, hnsw.ef_search)` (where `target_k = limit_k + offset_o`):
     1. Pull up to `batch_ef` new closest candidate `(approx_dist, logical_pk)` entries from merged `{HnswSearchCursor, DeltaCandidates, RyowCandidates}`, deduplicating by `logical_pk` and skipping `ryow_superseded_pks`.
     2. Batch-fetch live MVCC rows at `snapshot_read_ts` from `Txn` (`MultiGet` in RocksDB `cf_data`, honoring `TxnWriteBuffer` RYOW).
     3. For each fetched row:
        - Skip if invisible (`NOT_FOUND` at `snapshot_read_ts`) or vector column is `NULL`.
        - Recompute exact SIMD distance on the live row's vector.
        - Evaluate pushed-down `residual_filter` (`WHERE` predicates).
        - Push passing rows into bounded max-heap of size `target_k`.
     4. **Stopping condition**:
        - If `hnsw.iterative_scan == OFF`: stop after first pass.
        - If `hnsw.iterative_scan == RELAXED_ORDER` (default): stop once `passing_heap.size() >= target_k` (and all delta/RYOW candidates with `dist < passing_heap.top().dist` have been checked) OR `total_visited >= hnsw.max_scan_tuples` OR graph exhausted.
        - If `hnsw.iterative_scan == STRICT_ORDER`: continue expanding until the HNSW candidate frontier lower bound exceeds `passing_heap.top().dist` (within `max_scan_tuples`), guaranteeing monotonic distance order across batches.
     5. Otherwise double `batch_ef = min(batch_ef * 2, remaining_budget)` and repeat.
5. **Strict Plan-Invariant Nullable-Column Exhaustion Fallback (Builder Call — Verified)**:
   - If the graph + delta + RYOW candidates are completely exhausted with `passing_heap.size() < target_k` AND `!col_is_not_null` (the indexed column is nullable and `WHERE` does not imply `col IS NOT NULL`), fall back to exact scan so any trailing `NULL`-vector rows (`NULLS LAST`) are returned identically to `B-Tree + TopN` and `PAX/SeqScan + TopN`. (Zero overhead on `NOT NULL` columns or whenever `>= target_k` non-NULL rows match.)
6. Emit top-`target_k` rows sorted by exact distance ascending (applying `offset_o`), projecting `output_cols` (including the computed distance column if referenced in `SELECT` so the parent projection does not recompute SIMD distance!).

---

### 5.6 PAX Columnar Storage for `VECTOR(dim)`

- Extend `PaxSegmentWriter`, `PaxSegmentReader`, and `PaxEncoder` (`src/columnar/`):
  - `TypeId::VECTOR` columns serialize as `PLAIN` variable/fixed-width byte blocks containing contiguous little-endian `float32` vectors.
  - Because high-dimensional float32 embeddings are typically incompressible, `PaxEncoder` defaults `TypeId::VECTOR` to uncompressed `PLAIN` (skipping wasted Zstd/LZ4 compression trials unless compression yields `> 10%` savings, consistent with PAX's existing conditional compression policy).
  - ZoneMaps are disabled for `TypeId::VECTOR` (non-scalar), while Mini-Block Late Materialization still works: selective relational filters on `tenant_id` / `created_at` prune Mini-Blocks via ZoneMaps BEFORE materializing a single `VECTOR(1536)` column!
  - When `PhysicalColumnarScan` feeds a `TopN(ORDER BY col <=> $q LIMIT k)`, vectorized expression evaluation runs the SIMD distance kernel directly over `DataChunk` vector buffers.

---

### 5.7 CBO 3-Way Path Selection & Physical Optimizer

#### Pattern Matching (`src/optimizer/physical/physical_scan_candidates.cpp`)
During `Limit + Sort` (`PhysicalTopNNode`) lowering over a single base table scan (optionally wrapped in `Filter` and/or `Project` computing the distance expression):
- Match when:
  1. `ORDER BY` has a single ascending key `distance_expr` (`ASC`, `NULLS LAST` default),
  2. `distance_expr` is one of `l2_distance`/`<->`, `cosine_distance`/`<=>`, `neg_inner_product`/`<#>` with one argument being a direct column `col` of the base table and the other argument being a constant or query parameter (`BoundConstExpr` / `BoundParamExpr`, invariant across rows),
  3. `LIMIT k` is present (`k > 0`, bounded constant),
  4. The base table has an active `HNSW` index on `col` whose `metric` matches the distance operator and `snapshot_read_ts >= idx.created_commit_ts`.

#### 3-Way Cost Model (`src/optimizer/cbo/cost_model_physical.cpp`)
Let $N$ = estimated table rows, $s \in (0, 1]$ = estimated selectivity of `WHERE` predicates (from `StatsManager` histograms / MCVs / extended stats), $d$ = vector dimension, $k$ = `limit + offset`, $M$ = HNSW degree, $ef$ = `hnsw.ef_search`.

1. **Candidate 1 — `PhysicalVectorIndexScan` (HNSW + Iterative Filter)**:
   - Expected HNSW candidates needed to yield $k$ passing rows:
     $$C_{\text{need}} = \min\!\left(\text{max\_scan\_tuples},\; \max\!\left(ef,\; \lceil k / \max(s, 10^{-4}) \rceil \right)\right)$$
   - Estimated cost:
     $$\text{Cost}_{\text{HNSW}} = C_{\text{need}} \cdot \left( \text{hops\_factor}(N, M) \cdot \text{SimdDistCost}(d) + \text{RowPointLookupCost} \right)$$
   - When $s$ is tiny (e.g., $s = 0.0005$ on a 1M-row table -> $C_{\text{need}} \approx 20000$), $\text{Cost}_{\text{HNSW}}$ rises sharply, naturally discouraging HNSW when a selective B-Tree exists!
2. **Candidate 2 — `PhysicalIndexScan` (B-Tree on `WHERE`) + `PhysicalTopN`**:
   - Already costed by existing `CostModel::EstimateIndexScanCost` + `EstimateTopNCost` (with `SimdDistCost(d)` factored into per-row expression cost).
   - Wins automatically when a selective B-Tree narrows the table to e.g. 500 rows (`WHERE tenant_id = 42 AND status = 'active'`).
3. **Candidate 3 — `PhysicalColumnarScan` (if table has `READY` PAX replica) or `PhysicalSeqScan` + `PhysicalTopN`**:
   - Already costed by existing `CostModel` with `SimdDistCost(d)` per surviving row.
   - Wins automatically on small tables, unindexed columns, or ultra-selective unindexed filters over PAX ZoneMap-prunable columns.

`PhysicalOptimizer` picks the minimum-cost candidate using the exact same unified cost-comparison pipeline already used for RowStore vs. Columnar vs. B-Tree selection.

#### `EXPLAIN (ANALYZE, BUFFERS)` Integration
- Plan output:
  ```text
  Vector Index Scan using idx_docs_emb on public.docs  (cost=..., rows=10)
    Metric: cosine | Query Dim: 1536 | ef_search: 40 | Iterative: relaxed_order | Limit: 10
    Filter: (tenant_id = 42)
    Actual: time=0.82 ms, rows=10, hnsw_visited=68, delta_scanned=3, mvcc_filtered=1, filter_rejected=14
  ```

---

### 5.8 GUCs & Runtime Configuration (Builder Call — Plan-Cache Friendly)

Registered in `src/server/guc_registry.cpp` (session-scoped, `SET` / `SET LOCAL` / `RESET` / `SHOW` supported):
- `hnsw.ef_search`: integer, default `40`, range `[1, 1000]`
- `hnsw.iterative_scan`: enum string, default `'relaxed_order'`, values `{'off', 'relaxed_order', 'strict_order'}`
- `hnsw.max_scan_tuples`: integer, default `20000`, range `[1, 1000000]`
- `hnsw.catchup_timeout_ms`: integer, default `200`, range `[0, 60000]`

**Plan-Cache Interaction (Builder Call)**: These GUCs live on `Session` / `ExecContext::QueryConfig` rather than `OptimizerConfig`'s `CachedGenericPlan` equality key. `PhysicalVectorIndexScan` resolves them dynamically at execution time (and `EXPLAIN` prints the active session values), while CBO reads current session values when planning fresh/custom plans. This allows prepared-statement `psycopg3` applications to tune `SET LOCAL hnsw.ef_search = ...` per query without thrashing `PlanCacheManager`.

---

### 5.9 What's Left to the Builder

The following implementation details are intentionally left to the builder's discretion within the invariants above:
- Exact internal struct/helper decomposition inside `src/vector_index/` (while staying well below the 2,500-line advisory threshold per TU and obeying `check_layer_deps.py`).
- Exact SIMD intrinsics micro-optimizations (prefetching neighbor vectors in HNSW beam search, cache-line padding of level-0 adjacency rows).
- Exact cost-model calibration constants (`SimdDistCost(d)`, `hops_factor(N, M)`) tuned against the new ANN & filtered-search benchmark suite.
- Exact schema and sample dataset size for `examples/09_vector_rag_search.sql` (should run in `< 3 seconds` live via `psql` and clearly showcase `VECTOR`, `USING hnsw`, `EXPLAIN (ANALYZE, BUFFERS)`, and CBO path switching).

---

## 6. Verification & Benchmark Plan

1. **Unit Tests**:
   - `vector_type_test`: `VECTOR(dim)` parsing/formatting, `NaN`/`Inf`/dim-mismatch errors, casts, SIMD vs scalar equivalence across odd/non-multiple-of-16 dimensions (`1, 3, 7, 15, 16, 64, 384, 768, 1536`), `SUM`/`AVG` aggregates.
   - `hnsw_graph_test`: Recall@10 `>= 0.95` on synthetic Gaussian/clustered 128D–384D datasets (L2, Cosine, IP), updates/tombstones/compaction, `.hnsw` binary round-trip & `XXH3-64` corruption detection, iterative filtered search recall under 10% and 1% selectivity.
   - `vector_optimizer_test`: verifies CBO picks HNSW for unfiltered/broad-filter Top-K, B-Tree+TopN for highly selective indexed filters, and PAX/SeqScan+TopN for tiny tables or non-matching metrics.
2. **Integration & Crash Tests**:
   - Full MVCC & RYOW suite: `READ COMMITTED` / `REPEATABLE READ` / `SERIALIZABLE` visibility, same-txn uncommitted insert/update/delete visibility, rollback invisibility, concurrent writers + readers under `TSan`, `ASan/UBSan` clean.
   - Online DDL & Lifecycle: `CREATE INDEX ... USING hnsw` online non-blocking build concurrent with OLTP DML, explicit transaction block rejection (`25001`), `DROP INDEX` deferred reclamation, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE ADD/DROP/ALTER COLUMN`, memory sub-cap OOM/eviction, and nullable-column plan-invariance tests.
   - `SIGKILL` crash recovery test in `sigkill_crash_recovery_test.cpp`: kill server after checkpoint + live deltas, verify zero lost/corrupt vectors and full recall after restart.
   - PAX columnar replica + `VECTOR(dim)` end-to-end test.
3. **Live E2E & Ecosystem Tests (`tests/e2e/`)**:
   - `psql` `\d+`, `\di+`, `EXPLAIN (ANALYZE, BUFFERS)`, `SET hnsw.ef_search`, `SELECT * FROM pg_catalog.rocksql_vector_indexes`, and `psycopg3` parameterized queries.
4. **Benchmarks (`benchmarks/`)**:
   - Dedicated ANN & Hybrid-Filter benchmark reporting build time, Recall@10, P50/P99 latency, QPS across `ef_search` values, and 3-way filtered Top-K comparison (HNSW vs B-Tree+TopN vs PAX SIMD scan across 100%, 10%, 1%, 0.1% selectivity).
5. **Examples**:
   - `examples/09_vector_rag_search.sql` + updated `examples/README.md`.
