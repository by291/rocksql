# Vector Engine Deepening: Quantization (FP16 / SQ8 / BQ) & On-Demand Cold-Index Reload

**Date:** 2026-12-13  
**Status:** Proposed Design  
**Builds On:** [2026-12-13-native-vector-search-design.md](2026-12-13-native-vector-search-design.md)

---

## 1. Goals & Non-Goals

### Goals
1. **Index-Level Vector Quantization (`FP16`, `SQ8`, `BQ`)** via `CREATE INDEX ... USING hnsw (...) WITH (quantization = 'none' | 'fp16' | 'sq8' | 'bq')`:
   - Reduce in-memory HNSW vector payload footprint by **2× (`fp16`)**, **~3.6–3.9× (`sq8`)**, and **32× (`bq`)** while keeping table storage at exact `float32` `VECTOR(dim)`.
   - Accelerate quantized graph hops using architecture-dispatched SIMD kernels (ARM64 NEON `__fp16` / widening dot-product / `popcount`, x86 AVX2+F16C, and portable C++20 fallbacks).
   - Deliver near-lossless Recall@10 via **automatic oversampled exact `float32` reranking** during `PhysicalVectorIndexScan`'s existing batched RocksDB MVCC verification pass, controlled by a new runtime GUC `hnsw.rerank_factor` (`0` = auto per quantization).
2. **Transparent Single-Flight On-Demand Reload of `EVICTED` Indexes**:
   - Replace the current permanent `EVICTED` dead-end with a **single-flight, bounded-wait reload lifecycle** (`EVICTED -> RELOADING -> READY`) backed by durable `manifest.bin` + `graph_<gen>.hnsw`, Dekker-fence `ChangeStream` re-subscription, and Zero-WAL tail replay (`ForEachRawDataDeltaInRange`).
   - Enforce `RootMemoryPool::VECTOR_INDEX` budget caps with LRU eviction of colder indexes and anti-thrash failure backoff, falling back cleanly to exact scan on timeout or insufficient budget without ever failing queries or committed writes.
3. **Zero Breaking Format or Catalog Changes**:
   - Populate already-reserved encoding byte 13 in both `.hnsw` (80B header) and `manifest.bin` (64B), and add proto3 field `quantization = 5` (default `0 = NONE`) to `HnswIndexSpecPb`.

### Non-Goals
- No new SQL column types (`HALFVEC(dim)` / `BIT(dim)`) — tables continue storing full-precision `VECTOR(dim)`.
- No Product Quantization (PQ) / IVF-PQ training codebooks in this milestone.
- No `COPY` protocol extensions (deferred to the `LISTEN/NOTIFY` + extended `COPY` milestone).

---

## 2. Architecture Overview

```
CREATE INDEX idx ON docs USING hnsw (emb vector_cosine_ops)
  WITH (m = 16, ef_construction = 64, quantization = 'sq8');
```

```
                 +-----------------------------------------------+
                 |  PhysicalVectorIndexScan                      |
                 |  1. WaitForVisibleTs()                        |
                 |     - READY: wait for visible_ts >= read_ts   |
                 |     - EVICTED: single-flight TriggerReload()  |
                 |       + wait up to hnsw.catchup_timeout_ms    |
                 |  2. HnswSearchCursor (quantized SIMD hops)    |
                 |     - pull max(ef_search, k * rerank_factor)  |
                 |  3. Merge VectorDeltaStore + O(W) RYOW        |
                 |  4. Batched Txn::MultiGet + residual filter   |
                 |  5. Exact float32 SIMD rerank -> Top-K        |
                 +-----------------------------------------------+
                                        |
                                        v
                 +-----------------------------------------------+
                 |  HnswGraph (Single Contiguous Quantized Store)|
                 |  - NONE: float[N * dim]               (4B/d)  |
                 |  - FP16: uint16_t[N * dim]            (2B/d)  |
                 |  - SQ8 : Sq8Header[N] + uint8[N*dim]  (~1B/d) |
                 |  - BQ  : uint64_t[N * ceil(dim/64)]  (1bit/d) |
                 +-----------------------------------------------+
```

---

## 3. SQL, Catalog, Metadata & GUC Surface

### 3.1 `CREATE INDEX ... USING hnsw WITH (...)`
- Accept `quantization` option (case-insensitive) in `src/binder/bind_ddl.cpp`:
  - `'none'` (default, aliases `'f32'`, `'float32'`) -> `VectorQuantization::NONE`
  - `'fp16'` (alias `'f16'`) -> `VectorQuantization::FP16`
  - `'sq8'` (alias `'int8'`) -> `VectorQuantization::SQ8`
  - `'bq'` (alias `'binary'`) -> `VectorQuantization::BQ`
  - Any other value -> `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
- Stored on `HnswIndexSpec::quantization` (`enum class VectorQuantization : uint8_t { NONE = 0, FP16 = 1, SQ8 = 2, BQ = 3 }`) in `src/catalog/catalog_types.hpp`, serialized in `src/catalog/proto/catalog.proto` (`VectorQuantizationPb quantization = 5;`) and `src/catalog/catalog_codec.cpp`.

### 3.2 `pg_catalog` & `EXPLAIN`
- `pg_class.reloptions`: emit `quantization=<name>` whenever `quantization != NONE` (alongside `m=...`, `ef_construction=...`).
- `pg_get_indexdef`: emit `WITH (m=16, ef_construction=64, quantization='sq8')` when `quantization != NONE` (keep existing `WITH (m=..., ef_construction=...)` unchanged for `NONE` so existing tests remain untouched).
- `pg_catalog.rocksql_vector_indexes`: append two columns at the end:
  - `quantization` (`TEXT`: `'none' | 'fp16' | 'sq8' | 'bq'`)
  - `reload_count` (`INT8`: cumulative successful on-demand cold reloads)
- `EXPLAIN` (`src/plan/explain.cpp`): append `, quant=<name>` on `VectorIndexScan` when `quantization != NONE`.

### 3.3 Runtime Session GUC (`hnsw.rerank_factor`)
- Registered in `GucRegistry`, `SessionGucs`, and `ExecContext::QueryConfig` (outside `OptimizerConfig` so `SET LOCAL hnsw.rerank_factor` never thrashes Generic Plans):
  - `hnsw.rerank_factor` (`uint32_t`, default `0`, range `[0, 64]`):
    - `0` = automatic default by quantization mode:
      - `NONE` -> `1`
      - `FP16` -> `1`
      - `SQ8` -> `2`
      - `BQ` -> `4`
    - `1..64` = explicit multiplier applied to `need = limit + offset` before exact `float32` reranking.

---

## 4. Quantization Storage Layouts & SIMD Kernels

All quantization encoders/decoders and distance kernels live in `src/common/types/vector_quant.{hpp,cpp}` (inside `src/common/types/`, adhering to the 5-tier acyclic `common/` firewall so both `vector_index/` and unit tests/benchmarks share one implementation).

### 4.1 `FP16` (IEEE-754 Binary16, 2 bytes/dim)
- **Encoding**: Convert each normalized (for `COSINE`) or raw (`L2`/`IP`) `float32` element to IEEE-754 `binary16` (`uint16_t`), clamping finite overflows to `±65504.0f` so finite inputs never produce `±Inf`/`NaN`.
- **SIMD Kernels**:
  - **ARM64 NEON**: `vcvt_f32_f16` (4-wide or 8-wide unrolled loop) + `vfmaq_f32` FMA for `L2DistanceSqF32Fp16`, `InnerProductF32Fp16`, `L2DistanceSqFp16Fp16`, `InnerProductFp16Fp16`.
  - **x86-64**: `_mm256_cvtph_ps` when `__F16C__` is enabled; portable exact IEEE-754 bit conversion fallback otherwise.
- **Query Path**: Asymmetric `float32 query vs fp16 node` (zero query quantization loss); symmetric `fp16 vs fp16` for `NodePairDistance` in `SelectNeighborsHeuristic`.

### 4.2 `SQ8` (Per-Vector Dynamic Scalar Quantization, `16B + 1B/dim`)
- **Per-Vector Header (`Sq8Header`, 16 bytes)**:
  ```cpp
  struct Sq8Header {
    float min_val = 0.0f;  // minimum element value
    float scale = 0.0f;    // (max_val - min_val) / 255.0f (0 if constant vector)
    float sum_q = 0.0f;    // sum_{i=0}^{dim-1} code[i] (for O(1) symmetric IP bias)
    float norm_sq = 0.0f;  // exact reconstructed ||x||^2 (for symmetric L2)
  };
  ```
- **Encoding**:
  - For `COSINE`, first L2-normalize into `[−1, 1]` (zero-norm vectors retain `is_zero_norm_ = 1`).
  - Compute `min_val`, `max_val`, `scale = (max_val - min_val) / 255.0f`.
  - Quantize each element: `code[i] = round(clamp((x[i] - min_val) / scale, 0, 255))` (or `0` when `scale == 0`).
  - Compute `sum_q` and `norm_sq` from the quantized representation in the same pass.
- **Asymmetric Query Kernels (`float32 query vs Sq8 node`, zero query error)**:
  - Query precomputes `query_sum = sum(q[i])` once in `HnswSearchCursor::Init()` (and in `Insert()`).
  - **Inner Product / Cosine**:
    $$\langle q, x \rangle = h.\text{min\_val} \cdot \text{query\_sum} + h.\text{scale} \cdot \sum_{i=0}^{d-1} q_i \cdot \text{code}_i$$
    NEON loads 16 `uint8_t` bytes at a time, widens `u8 -> u16 -> u32 -> f32` via `vmovl_u8`/`vmovl_u16`/`vcvtq_f32_u32`, and accumulates 4×4 `vfmaq_f32` lanes.
  - **Squared L2**: Direct `sum((q_i - (h.min_val + h.scale * code_i))^2)` using the same 16-byte NEON/AVX2 widening load to eliminate catastrophic cancellation when `q ≈ x`.
- **Symmetric Node-to-Node Kernels (`Sq8 vs Sq8`, for `SelectNeighborsHeuristic`)**:
  - Pure integer SIMD `DotU8U8(a, b, dim)` (NEON `vmull_u8` + `vpadalq_u16` / AVX2 `vpmaddubsw`) computes:
    $$\langle a, b \rangle = d \cdot m_a m_b + m_a s_b \cdot \text{sum}_{q,b} + m_b s_a \cdot \text{sum}_{q,a} + s_a s_b \cdot \text{DotU8U8}(a, b)$$
  - Squared L2: `std::max(0.0f, ha.norm_sq + hb.norm_sq - 2.0f * dot)` (fast, exact to float32 rounding).

### 4.3 `BQ` (1-Bit Binary Quantization, `ceil(dim / 64) * 8` bytes/vector)
- **Encoding**: Pack sign bits `bit_i = (x_i >= 0.0f) ? 1ULL : 0ULL` into `words_per_vec = (dim + 63) / 64` `uint64_t` words (trailing unused bits strictly `0`). Zero-norm cosine vectors keep `is_zero_norm_ = 1`.
- **Distance Kernel**: `HammingDistance(a, b, words)` summing `std::popcount(a[w] ^ b[w])` across `words` (`~1–2 ns` per 768D vector).
- **Metric Note**: For `COSINE`, Hamming distance is a direct monotonic estimator of angular distance; for `L2` and `IP`, Hamming distance captures directional similarity while exact `float32` reranking restores exact L2/IP ranking on the oversampled candidate pool (especially effective for zero-mean normalized embeddings; documented clearly for non-centered L2/IP distributions).

---

## 5. Persistent `.hnsw` & `manifest.bin` Layout (Backward Compatible)

- **`HnswVectorEncoding`** (`src/vector_index/hnsw_format.hpp`):
  ```cpp
  enum class HnswVectorEncoding : uint8_t {
    FLOAT32_RAW = 0,
    FLOAT16 = 1,
    SQ8_PER_VECTOR = 2,
    BINARY_1BIT = 3,
  };
  ```
- **`.hnsw` 80-byte header**: Byte `13` stores `HnswVectorEncoding`. Section 1 payload format dispatches on byte `13`:
  - `FLOAT32_RAW (0)`: `num_nodes * dim * 4B` (`float[]`) — unchanged.
  - `FLOAT16 (1)`: `num_nodes * dim * 2B` (`uint16_t[]`).
  - `SQ8_PER_VECTOR (2)`: `num_nodes * 16B` (`Sq8Header[]`) followed by `num_nodes * dim` (`uint8_t[]`).
  - `BINARY_1BIT (3)`: `num_nodes * ((dim + 63) / 64) * 8B` (`uint64_t[]`).
  - Sections 2–7 (`is_zero_norm`, `level0_links`, `node_levels`, `upper_links`, `node_mvcc`, `pk_keys`) and end-to-end XXH3-64 checksum over `header[0..72) + payload` remain identical.
- **`manifest.bin` 64-byte record**: Byte `13` (currently reserved `0`) stores `HnswVectorEncoding`. Existing manifests have byte `13 == 0` (`FLOAT32_RAW`), guaranteeing 100% forward/backward compatibility with zero migration.

---

## 6. Execution Reranking & Quantized Multi-Source Merge

In `src/execution/operators/vector_index_scan.cpp`:
1. **Effective Rerank Multiplier**:
   ```cpp
   uint32_t eff_rerank = (guc_rerank > 0) ? guc_rerank : DefaultRerankFactor(quant);
   // DefaultRerankFactor: NONE=1, FP16=1, SQ8=2, BQ=4
   uint64_t rerank_need = SaturatingMul(need, eff_rerank);
   uint32_t eff_ef = std::max<uint32_t>(guc_ef, std::min<uint64_t>(rerank_need, 65535u));
   ```
2. **Quantization-Aware Delta/RYOW Merging**:
   - When `quant == VectorQuantization::NONE`: preserve exact distance-scale frontier interleaving with `delta_candidates` and `ryow_candidates` as today.
   - When `quant != VectorQuantization::NONE`: because `HnswCandidate::graph_distance` is approximate (or Hamming integer distance for `BQ`, incomparable in scale with exact SQL distance):
     - Wave 1 always includes ALL `ryow_candidates` (O(W)) and the top `max(eff_ef, rerank_need)` `delta_candidates` (with remaining `delta_candidates` drained on subsequent waves if filtering requires more rows).
     - `RELAXED_ORDER` stops once `accepted.size() >= rerank_need` (guaranteeing at least `need * eff_rerank` exact-verified candidates before slicing the final Top-K!).
     - `STRICT_ORDER` expands until either `accepted.size() >= rerank_need * 2` (or `max_scan_tuples` / graph exhausted) for `BQ`, or frontier passes `kth_dist` with an error margin for `FP16`/`SQ8` (actually collecting `rerank_need` verified rows + continuing while `accepted.size() < rerank_need`, and for `STRICT_ORDER` doubling the oversample budget up to `max_scan_tuples` gives clean deterministic behavior across all quantizations without false early stops).
3. **Exact `float32` Reranking**:
   - Every surviving candidate already goes through `txn_->MultiGet` + `residual_filter` + `ComputeExactDistance(row_vec, query_vec)` -> `std::sort(accepted, ResultRowLess)` -> slice `[offset, offset + limit)`.
   - Nullable-column plan invariance (`!col_is_not_null_ && accepted.size() < need` -> exact fallback) remains 100% intact.

---

## 7. Single-Flight On-Demand Reload of `EVICTED` Indexes

### 7.1 State Machine (`VectorIndexState`)
```
                  (memory pressure / LRU)
      READY -----------------------------------> EVICTED
        ^                                         |   ^
        |  (reload ok + reserve ok)               |   | (budget still full
        |                                  CAS    |   |  or I/O error ->
        |                             (1 caller)  |   |  set 1s backoff)
        +--------------- RELOADING <--------------+---+
                             |
                             +---> DROPPING (DROP / Stop: close sub,
                                             release reserved bytes, abort)
```

### 7.2 Single-Flight Reload Protocol (`VectorIndexManager::TriggerReloadIfEvicted`)
1. `WaitForVisibleTs(index_id, expected_artifact_id, target_ts, timeout_ms, ...)`:
   - If `idx->state() == EVICTED`:
     - Check anti-thrash cooldown (`SteadyNowNs() < idx->reload_backoff_until_ns()`): if active, immediately return `false` (exact fallback) without touching disk or evicting neighbors.
     - Attempt atomic CAS `EVICTED -> RELOADING` via `idx->TryBeginReload()`.
     - The single winner schedules `RunCooperativeReloadTask(idx)` at `WorkloadTier::L1_INTERACTIVE` on `CooperativeScheduler` (or runs `ReloadOneIndex(idx)` inline when `scheduler_ == nullptr`).
   - While `idx->state() == RELOADING` (both the triggerer and any concurrent readers):
     - Wait on `idx->WaitForStateOrVisibleTs(target_ts, slice_ms, activity, cancel_flag)` under `ScopedBlockingWait` until `deadline`.
     - If reload transitions to `READY` before `deadline`: immediately proceed to catch-up / return `true`!
     - If `deadline` expires while still `RELOADING` or reload transitions back to `EVICTED`: return `false` -> caller transparently executes `ExecuteExactFallback`.

### 7.3 `ReloadOneIndex(idx)` Execution Steps
1. Verify `idx->state() == RELOADING` and fetch current `TableCatalogEntry` + `IndexCatalogEntry` from `Catalog`.
2. **Dekker Fence**: subscribe `ChangeStream::Subscription new_sub = cs->Subscribe({table->table_id})` strictly BEFORE sampling `recovered_ts = new_sub.attached_visible_ts()`.
3. Load and verify `manifest.bin` + `graph_<active_gen>.hnsw` (matching `artifact_id`, `applied_ts`, `dim`, `metric`, `encoding`).
   - If `manifest.applied_ts + 1 >= storage_->FullHistoryTsLow()` and snapshot valid: load graph from disk!
   - Otherwise (history pruned or file corrupt): rebuild graph from RocksDB at `recovered_ts` with `new_gen = old_gen + 1`, `min_visible_snapshot_ts = max(old_min, recovered_ts)`, save atomically!
4. **Memory Budget Reservation with Anti-Thrash Guard**:
   - Let `graph_bytes = graph_ptr->EstimatedMemoryBytes()`.
   - If `memory_pool_ != nullptr && memory_pool_->VectorIndexLimitBytes() > 0 && graph_bytes > memory_pool_->VectorIndexLimitBytes()`:
     - This single index cannot fit even in an empty pool -> do NOT evict other indexes! Close `new_sub`, call `idx->AbortReloadToEvicted(backoff_ns = 1s)`, return.
   - Otherwise call `TryReserveWithLruEviction(graph_bytes, idx->index_id())`.
     - If reservation fails -> close `new_sub`, call `idx->AbortReloadToEvicted(backoff_ns = 1s)`, return.
5. **Install & Replay Tail**:
   - Replay `(applied_ts, recovered_ts]` via `ForEachRawDataDeltaInRange` into a temporary `VectorDeltaStore` (or directly after installing under `sync_mu_`, BEFORE flipping `state_` to `READY` so no query observes a half-replayed index!).
   - Specifically: replay `(applied_ts, recovered_ts]` into `reloaded_delta` off-lock (checking `idx->state() == DROPPING` periodically and accounting for `delta_bytes`), then acquire `sync_mu_ -> mu_` in `idx->InstallReloadedGraph(...)`:
     - If `state_ == DROPPING`: close `new_sub`, release `graph_bytes + delta_bytes`, return `false`.
     - Otherwise swap `sub_`, `graph_`, `delta_`, update `applied_ts_`, `visible_ts_ = max(applied_ts, recovered_ts)`, `min_visible_snapshot_ts_`, increment `reload_count_`, flip `state_ = READY`, notify all waiters!
6. Schedule `WakeSync()` so any commits arriving during reload are picked up promptly.

---

## 8. CBO Cost Model Update

Update `CostModel::EstimateVectorIndexScanCost(...)` (`src/optimizer/cbo/cost_model.hpp` & `src/optimizer/cbo/cost_model_physical.cpp`) to accept `VectorQuantization quantization`:
- Per-hop distance cost factor:
  - `NONE`: `1.00 * SimdDistCost(dim)`
  - `FP16`: `0.70 * SimdDistCost(dim)`
  - `SQ8`: `0.45 * SimdDistCost(dim)`
  - `BQ`: `0.15 * SimdDistCost(dim)`
- Verification lookup multiplier: `rerank_mult = DefaultRerankFactor(quantization)` (`1`, `1`, `2`, `4`), scaling `verify_lookups = min(rows, max(k * rerank_mult, 0.5 * eff_ef) / sel)`.

This accurately prices quantized HNSW against `B-Tree + TopN` and `PAX/SeqScan + TopN` across all selectivities and dimensions.

---

## 9. Verification Strategy

1. **Unit Tests (`tests/unit/vector_quant_test.cpp` & `tests/unit/hnsw_graph_test.cpp`)**:
   - SIMD vs scalar bit-for-bit/ULP equivalence for `FP16`, `SQ8` (asymmetric + symmetric), and `BQ` across odd/non-multiple-of-16 dimensions (`1, 3, 7, 15, 16, 33, 64, 128, 768`).
   - Memory footprint reduction assertions: `FP16` <= 55% of `NONE` vector bytes, `SQ8` <= 35%, `BQ` <= 10% (at `dim = 128`).
   - `.hnsw` + `manifest.bin` persistence round-trip & corruption detection for all 4 encodings (`NONE`, `FP16`, `SQ8`, `BQ`) plus backward compatibility with `NONE`.
   - `HnswGraph` Recall@10 (with oversampled rerank): `FP16` >= 0.95, `SQ8` >= 0.94, `BQ` >= 0.85–0.92 (on 128D unit vectors with `rerank_factor = 4`).
2. **Integration Tests (`tests/integration/vector_search_integration_test.cpp`)**:
   - End-to-end SQL `CREATE INDEX ... USING hnsw WITH (quantization = 'fp16'|'sq8'|'bq')`, `pg_get_indexdef`, `pg_class.reloptions`, `pg_catalog.rocksql_vector_indexes`, `EXPLAIN (ANALYZE)` showing `quant=...`, `SET hnsw.rerank_factor`, and Recall@10 parity across all 3 metrics.
   - Single-flight cold reload test: evict resident HNSW index (`EvictFromMemory()`), commit post-eviction `INSERT`/`UPDATE`/`DELETE` rows while evicted, fire 8 concurrent queries -> verify strictly `reload_count == 1`, zero lost post-eviction rows, `state == READY`, and zero `fallback=exact` on subsequent queries!
   - Budget-exceeded anti-thrash test: shrink `VECTOR_INDEX` budget below single index size -> verify evicted index does NOT evict sibling resident indexes, sets backoff, and falls back transparently to exact scan (`fallback=exact`).
   - Concurrent `DROP INDEX` during active reload -> verify zero leaked `VECTOR_INDEX` bytes and zero resurrection.
3. **Live E2E & Benchmarks**:
   - Extend `tests/e2e/test_pg_ecosystem.py` (`\d+` showing `quantization='sq8'`, `SET hnsw.rerank_factor`, `rocksql_vector_indexes.quantization` & `reload_count`).
   - Extend `benchmarks/micro/bench_vector_hnsw.cpp` comparing `NONE` vs `FP16` vs `SQ8` vs `BQ` (memory bytes, QPS, and Recall@10 with exact rerank).
   - Full verification gate: `format-check`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`, full `ctest -LE e2e`, live `pytest`, and whole-branch review.
