# Native HNSW Vector Index

RockSQL provides first-class `pgvector`-compatible `VECTOR(dim)` storage, architecture-dispatched SIMD distance kernels (ARM64 NEON / x86-64 AVX2+FMA+F16C / scalar), persistent multi-version **HNSW** (`USING hnsw`) indexes with optional **FP16 / SQ8 / BQ** quantization, single-flight on-demand cold-index reload, iterative filtered ANN search, exact `float32` reranking, and 3-way cost-based query optimization.

The vector index engine lives in `src/vector_index/` (compiled into `rocksql_sidecars` inside the 7-library, 24-module CMake DAG; enforced by `scripts/check_layer_deps.py`), strictly isolated from `columnar/`, `text_index/`, `graph_index/`, `spatial_index/`, `text/`, `notify/`, `<rocksdb/...>`, and upper layers. `VectorIndexManager` inherits `SidecarIndexManagerBase<VectorIndexManager, VectorIndex>` (`src/sidecar/`), shares `SidecarSyncDriver` and `SidecarCoordinator` control-plane orchestration, and uses `SidecarScanHelper` for MVCC execution.

Related documentation:
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Native BM25 Full-Text Index](./fulltext-bm25.md) (Hybrid Vector + BM25 RRF Search)
- [Cost-Based Query Optimizer](../query/optimizer.md)
- [Hierarchical Memory Governance](../runtime/memory-governance.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. `VECTOR(dim)` Type System, Operators & SIMD Kernels

### 1.1 Type Representation & Wire Encoding (`src/common/types/type.hpp`, `src/common/types/vector_codec.{hpp,cpp}`)

- **`LogicalType::Vector(uint16_t dim)`**: Packs `vector_dim` inside existing `LogicalType` padding (`sizeof(LogicalType) == 24 B`).
  - `dim == 0`: unconstrained `vector` (allowed in expressions, function arguments, casts, and non-HNSW columns).
  - `1 <= dim <= 16000` (`LogicalType::kMaxVectorDim = 16000`): fixed-dimension `vector(dim)` (enforced on `INSERT`/`UPDATE`/cast; required by `CREATE INDEX ... USING hnsw`).
- **Storage Representation**: `LogicalType::IsVarLenBytes()` is `true` for `TypeId::VECTOR`. Payloads are tightly packed little-endian IEEE-754 `float[dim]` (`dim * 4` bytes) stored natively in `RowCodec` v2, `VectorBuffer::StringHeap`, `CompactStringSlot`, `SpillEngine`, and PAX `PLAIN` blocks.
- **PostgreSQL OIDs & Text Format**: `vector` (`oid = 6000`, `atttypmod = dim > 0 ? dim : -1`) and `_vector` (`oid = 6001`). Text format `'[0.1, -0.2, 3]'` tolerates whitespace and rejects empty `'[]'`, `NaN`, `±Infinity`, or `dim > 16000` with SQLSTATE `22023`. Dimension mismatches on insert/binary ops raise SQLSTATE `22000`.
- **Casts**: `TEXT <-> VECTOR[(dim)]`, `FLOAT8[] / INT4[] / INT8[] -> VECTOR[(dim)]` (rejects NULLs or non-finite values), `VECTOR -> FLOAT8[]`.

### 1.2 Distance Operators, Scalar & Aggregate Functions (`src/function/builtins/vector.cpp`)

| Syntax | Semantics (`IMMUTABLE`, `STRICT`) |
|---|---|
| `a <-> b` / `l2_distance(a, b)` | Euclidean distance $\sqrt{\sum (a_i - b_i)^2}$ (`FLOAT8`) |
| `a <=> b` / `cosine_distance(a, b)` | Cosine distance $1 - \frac{a \cdot b}{\|a\|_2 \|b\|_2}$ (`FLOAT8`; returns `NaN` if either norm is `0`) |
| `a <#> b` | Negative inner product $-(a \cdot b)$ (`FLOAT8`, `pgvector` convention for `ORDER BY ... ASC LIMIT k`) |
| `inner_product(a, b)` | Positive inner product $a \cdot b$ (`FLOAT8`) |
| `a + b`, `a - b`, `a * b` | Element-wise vector arithmetic returning `VECTOR` |
| `=`, `<>`, `<`, `<=`, `>`, `>=` | Element-wise lexicographical comparison (enabling `DISTINCT`, `GROUP BY`, `ORDER BY`) |
| `vector_dims(v)`, `vector_norm(v)`, `l2_normalize(v)`, `subvector(v, start_1based, count)` | Dimension inspection, L2 norm, L2 normalization (zero vector unchanged), 1-based slice |
| `SUM(v)`, `AVG(v)` | Element-wise `float64`-accumulated vector aggregates returning `VECTOR` |

### 1.3 Exact `float32` SIMD Kernels (`src/common/types/vector_ops.{hpp,cpp}`)

- **ARM64 NEON (`__ARM_NEON`)**: 4-way unrolled `vmlaq_f32` (16 floats/iter) with alignment-safe `vld1q_f32` loads.
- **x86-64 AVX2 (`__AVX2__`)**: 4-way unrolled `_mm256_fmadd_ps` (32 floats/iter) with `_mm256_loadu_ps`.
- **Portable C++20 Fallback**: 4-way accumulator unrolling.
- Single-pass fused cosine kernel computes `(dot, norm_a_sq, norm_b_sq)` simultaneously to halve memory bandwidth on unnormalized inputs.

---

## 2. DDL, Catalog Metadata & Session GUCs

### 2.1 `CREATE INDEX ... USING hnsw`

```sql
CREATE INDEX [IF NOT EXISTS] idx_emb
  ON [schema.]docs
  USING hnsw (emb vector_cosine_ops)
  WITH (m = 16, ef_construction = 64, quantization = 'sq8');
```

- **Operator Classes**: `vector_l2_ops` (default if omitted), `vector_cosine_ops`, `vector_ip_ops` (also accepts `pg_catalog.vector_*_ops`).
- **`WITH (...)` Parameters** (`src/binder/bind_ddl_index.cpp`):
  - `m`: integer in `[2, 100]` (default `16`).
  - `ef_construction`: integer in `[4, 1000]`, requiring `ef_construction >= 2 * m` (default `64`).
  - `quantization`: `'none'` (default; aliases `'f32'`, `'float32'`), `'fp16'` (`'f16'`), `'sq8'` (`'int8'`), `'bq'` (`'binary'`). Invalid values raise `22023`.
- **Validation**: Rejects `UNIQUE` and multi-column HNSW indexes (`0A000`), requires fixed-dimension `VECTOR(dim)` (`dim > 0`), and runs strictly as online non-blocking autocommit DDL (`SHARE_UPDATE_EXCLUSIVE` MDL; rejects explicit `BEGIN ... COMMIT` blocks with `25001`).
- **Catalog & `pg_catalog` Reflection**: Stored via open-closed `HnswIndexSpec` (`src/catalog/index_am.hpp`) with `pg_am.oid = 600` (`hnsw`). `pg_class.reloptions` and `pg_get_indexdef` emit `m`, `ef_construction`, and (when non-default) `quantization`.

### 2.2 Runtime Session GUCs (`src/server/guc_registry.cpp`)

All HNSW GUCs live on `SessionConfig` / `ExecContext::QueryConfig` (outside `OptimizerConfig` so `SET` / `SET LOCAL` never invalidates cached generic plans):

| GUC | Default | Range / Values | Purpose |
|---|---|---|---|
| `hnsw.ef_search` | `40` | `[1, 1000]` | Candidate search beam width during HNSW traversal |
| `hnsw.iterative_scan` | `'relaxed_order'` | `'off' \| 'relaxed_order' \| 'strict_order'` | Filtered ANN expansion mode when `WHERE` rejects candidates |
| `hnsw.max_scan_tuples` | `20000` | `[1, 1000000]` | Maximum candidates visited during iterative expansion before stopping |
| `hnsw.catchup_timeout_ms` | `200` | `[0, 60000]` | Max wait for `visible_ts` catch-up or cold reload before exact fallback |
| `hnsw.rerank_factor` | `0` (auto) | `[0, 64]` | Exact `float32` rerank oversampling multiplier (`0` = auto: `none=1`, `fp16=1`, `sq8=2`, `bq=4`; `1..64` = explicit) |

---

## 3. Multi-Version `HnswGraph` & Quantization (`src/vector_index/`)

### 3.1 Contiguous Multi-Version Graph Layout (`src/vector_index/hnsw_graph.{hpp,cpp}`)

- **Flat Cache-Friendly Arrays**:
  - Contiguous quantized or raw vector storage (64-byte aligned). For `COSINE`, vectors inside `HnswGraph` are L2-normalized on insert (with a per-node `is_zero_norm` bitset) so every graph hop executes a single dot product (`1.0 - dot`); raw table rows in RocksDB/PAX remain untouched.
  - `level0_links_`: flat fixed-stride `uint32_t` array (`N * (1 + 2 * M)`) eliminating pointer chasing on layer 0.
  - `upper_links_`: compact per-node neighbor lists for `level >= 1` (up to `M` neighbors/level).
  - `node_timestamps_`: per-node `NodeMvccTs { uint64_t insert_ts; uint64_t delete_ts; }` (`16 B/node`, `delete_ts == UINT64_MAX` while live). A node is visible at `snapshot_read_ts` iff `insert_ts <= snapshot_read_ts && snapshot_read_ts < delete_ts`. Updates stamp `delete_ts = commit_ts` on the superseded node (preserving visibility for older `REPEATABLE READ` / `SERIALIZABLE` snapshots) and append a fresh node with `insert_ts = commit_ts`.
  - `pk_to_latest_node_` (`ankerl::unordered_dense::map`) and compact `node_to_pk_` byte arena.
- **Neighbor Selection**: Standard Malkov–Yashunin Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC`, `keepPrunedConnections = true`, `mL = 1.0 / ln(M)`), parallelized across `CooperativeScheduler` workers during bulk builds/compactions.

### 3.2 Index-Level Quantization & SIMD Kernels (`src/vector_index/vector_quant.{hpp,cpp}`)

Base table storage always remains exact `float32` `VECTOR(dim)` so batched MVCC row verification transparently performs exact `float32` reranking:

| Mode | In-Graph Layout | Memory Footprint | Query Kernel (Asymmetric) | Graph Build Kernel (Symmetric) | Auto Rerank Factor |
|---|---|---|---|---|---|
| `NONE` | `float[N * dim]` | `4 B/dim` (1×) | `float32 vs float32` (NEON / AVX2) | `float32 vs float32` | `1` |
| `FP16` | `uint16_t[N * dim]` (IEEE-754 binary16, clamped to `±65504.0f`) | `2 B/dim` (2× savings) | `float32 vs fp16` (NEON `vcvt_f32_f16`+FMA / AVX2+F16C) | `fp16 vs fp16` | `1` |
| `SQ8` | `Sq8Header[N]` (`16 B`: `min_val`, `scale`, `sum_q`, `norm_sq`) + `uint8_t[N * dim]` | `16 B + 1 B/dim` (~3.6–3.9× savings) | `float32 vs sq8` (zero query quantization loss; NEON/AVX2 16B widening) | Pure integer SIMD `DotU8U8` (`vmull_u8`+`vpadalq_u16` / `vpmaddubsw`) | `2` |
| `BQ` | `uint64_t[N * ceil(dim / 64)]` (1-bit sign, trailing bits `0`) | `1 bit/dim` (32× savings) | `HammingDistance` (`std::popcount(a[w] ^ b[w])`, ~1–2 ns @ 768D) | `HammingDistance` | `4` |

For `SQ8` asymmetric inner product/cosine, `HnswSearchCursor::Init()` precomputes `query_sum = sum(q[i])` once and evaluates $\langle q, x \rangle = h.\text{min\_val} \cdot \text{query\_sum} + h.\text{scale} \cdot \sum q_i \cdot \text{code}_i$; symmetric node-to-node inner product evaluates $\langle a, b \rangle = d m_a m_b + m_a s_b \text{sum}_{q,b} + m_b s_a \text{sum}_{q,a} + s_a s_b \text{DotU8U8}(a, b)$.

---

## 4. Persistence Format, Memory Governance & Cold Reload

### 4.1 On-Disk `.hnsw` & `manifest.bin` Layout (`src/vector_index/hnsw_format.{hpp,cpp}`)

Stored under `<data_dir>/vector_index/v_<artifact_id>/` and wrapped in the canonical 32-byte-overhead `SidecarBinaryFrame` v2 envelope (`[0..8) magic8 | [8..12) version=2 | [12..16) flags=0 | [16..24) payload_bytes | payload | 8B XXH3-64 trailer`), persisted atomically via `sidecar_frame::FinalizeAndWriteFramedFile`:
- **`manifest.bin`** (magic **`"RSQVMAN2"`**, version `2`, **76 bytes total** = 32B frame + 44B payload):
  - Payload (LE): `[0] metric (u8)`, `[1] encoding (u8)`, `[2..4) reserved (u16=0)`, `[4..6) dim (u16)`, `[6..8) m (u16)`, `[8..10) ef_construction (u16)`, `[10..12) reserved (u16=0)`, `[12..20) artifact_id (u64)`, `[20..28) active_gen (u64)`, `[28..36) applied_ts (u64)`, `[36..44) min_visible_snapshot_ts (u64)`.
- **`graph_<gen>.hnsw`** (magic **`"RSQHNSW2"`**, version `2`, **80-byte header** = 24B frame header + 56B metadata):
  - Payload `[0..56)` metadata (LE): `[0] metric (u8)`, `[1] encoding (u8)` (`0=FLOAT32_RAW`, `1=FLOAT16`, `2=SQ8_PER_VECTOR`, `3=BINARY_1BIT`), `[2..4) dim (u16)`, `[4..6) m (u16)`, `[6..8) ef_construction (u16)`, `[8..12) max_level (i32)`, `[12..16) entry_point (u32)`, `[16..24) reserved (u64=0)`, `[24..32) num_nodes (u64)`, `[32..40) live_nodes (u64)`, `[40..48) applied_ts (u64)`, `[48..56) artifact_id (u64)`.
  - Payload `[56..end)` contiguous sections: quantized/raw vectors, `is_zero_norm`, `level0_links`, `node_levels`, `upper_links`, `node_mvcc`, `pk_keys`, followed by the trailing 8-byte `XXH3-64` trailer.

### 4.2 `VECTOR_INDEX` Budget Governance, LRU Eviction & Single-Flight Cold Reload

- **Memory Tier**: Every `HnswGraph` and `VectorDeltaStore` (backed by shared `MvccPkDeltaMap`) accounts exact bytes under `MemoryPoolKind::VECTOR_INDEX` (visible in `pg_catalog.rocksql_memory_pools`, 10 rows total). When `max_query_memory_bytes > 0` and no explicit budget is configured, each of the four secondary-index sidecar sub-pools (`VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, `SPATIAL_INDEX`) defaults to `25%` of `OlapCapBytes()` while enforcing the instance-wide `EffectiveStandardTotalCapBytes()` ceiling.
- **State Machine (`SidecarResidencyState` via `SidecarResidencyGate`, `src/runtime/sidecar_residency.hpp`)**:
  Enum values are `{READY = 0, EVICTED = 1, RELOADING = 2, RESYNCING = 3, FAILED = 4}`. Dropping is tracked separately via `is_dropping()` / `MarkDroppingAndClose()` (not a residency enum value).
  ```text
                    (memory pressure / LRU)
        READY -----------------------------------> EVICTED
          ^                                         |   ^
          |  (reload ok + reserve ok)               |   | (budget full or I/O error ->
          |                                  CAS    |   |  1s anti-thrash backoff)
          +--------------- RELOADING <--------------+---+
          |
          +-----> RESYNCING (RESYNC_REQUIRED rebuild) / FAILED
  ```
- **Single-Flight Reload (`SidecarIndexManagerBase::TriggerReloadIfEvicted`, `src/sidecar/sidecar_index_manager_base.hpp`)**:
  1. When `AwaitIndexState` (backing `EnsureResident` / `WaitForVisibleTs`) sees `state == EVICTED` and cooldown is inactive, one caller wins CAS `EVICTED -> RELOADING` (`idx->TryBeginReload(&reload_epoch)`) and submits `ReloadOneIndex(idx, reload_epoch)` via `SidecarSyncDriver::TrySubmitBackgroundTask` (`L1_INTERACTIVE`). Concurrent readers wait via `idx->WaitForVisibleTs(target_ts, slice_ms, activity, cancel_flag)` under `ScopedBlockingWait` (bounded by `hnsw.catchup_timeout_ms`).
  2. `VectorIndexManager::DoReloadOne` subscribes `ChangeStream` **before** sampling `recovered_ts` (Dekker fence), loads `manifest.bin` + `graph_<gen>.hnsw` (or rebuilds from RocksDB if `FullHistoryTsLow() > applied_ts + 1` or corrupt), and replays `(applied_ts, recovered_ts]` via `ReplayDeltaTailIntoDeltaStore`.
  3. **Two-Phase Anti-Thrash Guard**: Pre-checks `graph_bytes > budget_limit` **before** tail replay (and again after a tail-pruned rebuild) and re-checks `graph_bytes + delta_bytes > budget_limit` **afterward**; on overflow it aborts with a 1-second backoff **without** evicting sibling resident indexes. Otherwise it calls `TryReserveWithLruEviction`, atomically installs the graph (`RELOADING -> READY` CAS so a concurrent `DROP INDEX` / `is_dropping()` can never be resurrected), increments `reload_count_`, and wakes waiters.
- **CRTP Base, `ArtifactIoGate`, GC-Safe Compaction & Zero-WAL `RecoverOnOpen()`**:
  - `VectorIndexManager` inherits `SidecarIndexManagerBase<VectorIndexManager, VectorIndex>` (`src/sidecar/`), gaining full Gen-2 parity: `ArtifactIoGate` guarding disk writes against `DeferredDropQueue` reclamation, drop-tombstone registration fencing, startup orphan `v_<id>` / `.tmp*` sweeps, `MinDurableAppliedTs()` pinning all non-dropping (`!is_dropping()`), non-`FAILED` indexes (including `EVICTED`/`RELOADING`/`RESYNCING`), and unified `Database::FlushSidecar(SidecarKind::VECTOR_INDEX)`.
  - Background `L2_OLAP` compaction rebuilds a fresh graph retaining all nodes with `delete_ts > safe_gc_ts` (defaults: `delta_merge_threshold = 2048`, `compaction_delete_ratio_threshold = 0.20`, `kSyncBeforeCompactIndex = true`, `kForceCompactOnFlush = true`).
  - `RecoverOnOpen()` sweeps orphans, Dekker-subscribes `ChangeStream`, validates `XXH3-64`, and replays `(applied_ts, recovered_ts]` from RocksDB UDT `cf_data` (rebuilding cleanly if GC advanced past `applied_ts + 1`).

---

## 5. Execution (`PhysicalVectorIndexScan`) & 3-Way CBO

### 5.1 MVCC Iterative Search & Exact Reranking (`src/execution/operators/vector_index_scan.cpp`)

Powered by `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`):
1. Evaluates `query_vec_expr` once (`NULL` or zero-norm under `COSINE` falls back to exact scan for canonical SQL `NULLS LAST` / `NaN` parity; dim mismatch raises `22000`).
2. Prepares prefix & `SERIALIZABLE` SSI lock (`PrepareSidecarScanPrefix`), checks snapshot eligibility (`read_ts >= max(created_commit_ts, min_visible_snapshot_ts)`), and runs bounded catch-up / cold reload (`TryCatchUpSidecar`, default `200 ms`).
3. Computes effective oversampling target: `eff_rerank = (guc_rerank > 0) ? guc_rerank : DefaultRerankFactor(quant)`, `rerank_need = (limit + offset) * eff_rerank`, `eff_ef = max(hnsw.ef_search, rerank_need)`.
4. Opens a stateful `HnswSearchCursor` (retaining `visited` bitset and frontier heap across waves so iterative expansion never restarts from scratch), merges `VectorDeltaStore` and O(W) `ScanUncommittedTableRows` RYOW candidates, verifies live MVCC rows via batched `VerifyAndFetchBaseRows`, recomputes exact `float32` SIMD distance, and applies `residual_filter`.
5. Expands wave size (`batch_ef *= 2`, bounded by `hnsw.max_scan_tuples`) per `hnsw.iterative_scan` (`OFF`, `RELAXED_ORDER`, `STRICT_ORDER`), then sorts by exact `float32` distance and slices `[offset, offset + limit)`.
6. **Nullable-Column Plan Invariance**: If candidates are exhausted with fewer than `limit + offset` matches and `!col_is_not_null`, transparently falls back to exact scan so trailing `NULL`-vector rows (`NULLS LAST`) match `SeqScan + TopN` identically.

### 5.2 3-Way CBO Costing (`src/optimizer/physical/physical_vector_candidates.cpp`, `src/optimizer/cbo/cost_model_physical.cpp`)

`PhysicalOptimizer` recognizes `ORDER BY distance_expr(col, q) ASC [NULLS LAST] LIMIT k [OFFSET o]` and competes three candidates under one unified cost model:
1. **`PhysicalVectorIndexScan`**: Per-hop cost scales with quantization (`NONE=1.00`, `FP16=0.70`, `SQ8=0.45`, `BQ=0.15` × `SimdDistCost(dim)`) plus verification lookups scaled by `DefaultRerankFactor(quant) / residual_sel`.
2. **`PhysicalIndexScan` (B-Tree on `WHERE`) + `PhysicalTopN`**: Wins automatically when a selective relational `WHERE` predicate narrows rows via B-Tree.
3. **`PhysicalSeqScan` / `PhysicalColumnarScan` + `PhysicalTopN`**: Wins on small tables or PAX ZoneMap-prunable filters.

---

## 6. Telemetry (`pg_catalog.rocksql_vector_indexes`)

`pg_catalog.rocksql_vector_indexes` (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, 21 columns) exposes live per-index state:
`table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `metric`, `dim`, `m`, `ef_construction`, `applied_ts`, `visible_ts`, `lag_ts`, `live_vectors`, `deleted_vectors`, `delta_vectors`, `graph_bytes`, `compaction_count`, `quantization`, `reload_count`.
