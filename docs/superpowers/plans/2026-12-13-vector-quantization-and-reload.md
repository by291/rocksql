# Vector Quantization (FP16 / SQ8 / BQ) & On-Demand Cold-Index Reload Implementation Plan

> **For agentic workers:** Implement task-by-task with grouped conventional commits, running build + tests + `clang-format` + `clang-tidy --warnings-as-errors='*'` + `check_layer_deps.py` at each task gate.

**Goal:** Add index-level `FP16` / Per-Vector `SQ8` / `BQ` quantization with SIMD kernels and exact `float32` oversampled reranking, plus transparent single-flight on-demand reload for `EVICTED` HNSW vector indexes.

**Architecture:** Quantization lives cleanly inside `src/common/types/vector_quant.{hpp,cpp}` and `src/vector_index/hnsw_{graph,format}.{hpp,cpp}` using the already-reserved byte 13 in `.hnsw` and `manifest.bin`, leaving table storage at exact `float32` `VECTOR(dim)` so `PhysicalVectorIndexScan`'s existing batched RocksDB MVCC verification performs exact reranking at zero extra schema complexity. On-demand reload extends `VectorIndexState` with `RELOADING` and single-flight CAS scheduling on `CooperativeScheduler` (`L1_INTERACTIVE`) with Dekker-fence `ChangeStream` re-subscription, Zero-WAL tail replay, and anti-thrash memory-cap backoff.

**Tech Stack:** C++20, ARM64 NEON (`__fp16`, widening FMA, integer dot product), x86 AVX2+F16C, Protobuf (`catalog.proto`), GoogleTest, Google Benchmark, `psql` / `psycopg3`.

**Spec:** [2026-12-13-vector-quantization-and-reload-design.md](../specs/2026-12-13-vector-quantization-and-reload-design.md)

## Global Constraints
- Preserve 100% backward compatibility with existing `FLOAT32_RAW` `.hnsw`, 64B `manifest.bin`, and `catalog.proto` metadata (`quantization = 0` defaults to `NONE`).
- Keep `src/common/` 5-tier acyclic boundary and `src/vector_index/` Rule 3d compile firewall (`python3 scripts/check_layer_deps.py` 0 violations, 0 cycles).
- Keep `hnsw.rerank_factor` outside `OptimizerConfig` so `SET LOCAL hnsw.rerank_factor` never thrashes Generic Plan caches.
- Follow RockSQL C++20 style strictly: logical blank lines, detailed English comments, canonical `src/`-relative `#include "..."`, zero `dynamic_cast<...>`, `.clang-format` clean, `0` `clang-tidy --warnings-as-errors='*'` warnings.

## Review Focus
1. **Non-multiple-of-16 / odd vector dimensions & constant/extreme vectors (`dim = 1, 3, 7, 15, 33, 64, 128`, all-equal elements, `±1e6` FP16 overflow clamp)** — SIMD tails and FP16 saturation must never produce `Inf`/`NaN` or out-of-bounds reads (pinned in Task 1).
2. **Quantized graph distance scale mismatch vs exact SQL distance (`BQ` Hamming integer vs Cosine/L2/IP float)** — RYOW and `VectorDeltaStore` candidates must never be dropped or cause `STRICT_ORDER` premature termination / infinite loops under `BQ`/`SQ8` (pinned in Task 4 & Task 5).
3. **Concurrent 8-thread stampede on an `EVICTED` index with post-eviction committed DML** — strictly one single-flight reload executes (`reload_count == 1`), post-eviction writes are replayed without loss, and all waiting queries converge cleanly (pinned in Task 5).
4. **Anti-thrash memory-cap protection when one evicted index alone exceeds `VectorIndexLimitBytes()`** — reload must abort cleanly back to `EVICTED` with backoff without evicting sibling resident indexes (pinned in Task 5).
5. **Concurrent `DROP INDEX` / `Stop()` racing with an in-flight `RELOADING` task** — `InstallReloadedGraph` must abort under `sync_mu_ -> mu_`, close `new_sub`, and release 100% of reserved `VECTOR_INDEX` bytes (pinned in Task 4 & Task 5).

---

### Task 1: Quantization Encoders & SIMD Distance Kernels (`FP16`, Per-Vector `SQ8`, `BQ`)

**Files:**
- Create: `src/common/types/vector_quant.hpp`, `src/common/types/vector_quant.cpp`
- Modify: `CMakeLists.txt` (`rocksql_core` + `rocksql_storage_txn_tests` or `rocksql_execution_tests`)
- Create Test: `tests/unit/vector_quant_test.cpp`

- [ ] **Step 1: Implement `vector_quant.{hpp,cpp}` with `Fp16`, `Sq8Header`/Per-Vector `SQ8` (asymmetric `f32 vs u8` + symmetric `DotU8U8`), and 1-bit `BQ` (`popcount` Hamming), including ARM64 NEON, x86 AVX2/F16C, and portable scalar reference kernels.**
- [ ] **Step 2: Write `tests/unit/vector_quant_test.cpp` covering odd/large dims (`1, 3, 7, 15, 16, 33, 64, 128, 768`), SIMD vs scalar equivalence, FP16 finite overflow clamping (`±65504`), constant-vector SQ8 (`scale == 0`), and BQ zero-trailing-bits invariant.**
- [ ] **Step 3: Build, run `VectorQuantTest.*`, verify `format-check`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`, and commit.**

---

### Task 2: Catalog Metadata, Protobuf, DDL `WITH (quantization = ...)`, `pg_catalog` & `hnsw.rerank_factor` GUC

**Files:**
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`
- Modify: `src/common/engine_telemetry.hpp`
- Modify: `src/binder/bind_ddl.cpp`
- Modify: `src/catalog/pg_catalog/pg_formatters.cpp`, `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `src/server/session.hpp`, `src/server/guc_registry.cpp`, `src/execution/exec_context.hpp`, `src/server/session_exec.cpp` (or wherever `QueryConfig` is populated)
- Modify: `tests/unit/pg_catalog_test.cpp` / `tests/unit/virtual_catalog_test.cpp` (if column counts asserted)

- [ ] **Step 1: Add `VectorQuantization` enum + `DefaultRerankFactor` + `VectorQuantizationName` to `catalog_types.hpp`, `HnswIndexSpec::quantization`, `catalog.proto` (`quantization = 5`), and `catalog_codec.cpp`.**
- [ ] **Step 2: Parse `WITH (quantization = 'none'|'fp16'|'sq8'|'bq')` in `bind_ddl.cpp`; format in `pg_get_indexdef`, `pg_class.reloptions`, and add `quantization` + `reload_count` columns to `pg_catalog.rocksql_vector_indexes` and `VectorIndexTelemetryRow`.**
- [ ] **Step 3: Register `hnsw.rerank_factor` (`0..64`, default `0`) in `SessionGucs`, `GucRegistry`, and `ExecContext::QueryConfig`.**
- [ ] **Step 4: Build, run catalog/binder/GUC tests, verify `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 3: Quantized Multi-Version `HnswGraph` & Backward-Compatible `.hnsw` / `manifest.bin` Format

**Files:**
- Modify: `src/vector_index/hnsw_graph.hpp`, `src/vector_index/hnsw_graph.cpp`
- Modify: `src/vector_index/hnsw_format.hpp`, `src/vector_index/hnsw_format.cpp`
- Modify: `src/vector_index/vector_index.cpp`, `src/vector_index/vector_index_manager.cpp` (thread `quantization` through graph construction & manifest)
- Modify Test: `tests/unit/hnsw_graph_test.cpp`

- [ ] **Step 1: Extend `HnswGraph` to support `HnswVectorEncoding` (`FLOAT32_RAW`, `FLOAT16`, `SQ8_PER_VECTOR`, `BINARY_1BIT`) across `Insert`, `Compact`, `ComputeGraphDistance`, `NodePairDistance`, `HnswSearchCursor`, and `EstimatedMemoryBytes`.**
- [ ] **Step 2: Extend `hnsw_format.{hpp,cpp}` to serialize/deserialize all 4 encodings in `.hnsw` Section 1 and persist `encoding` in reserved byte 13 of 64B `manifest.bin`.**
- [ ] **Step 3: Thread `HnswIndexSpec::quantization` through `VectorIndex` / `VectorIndexManager` graph construction, compaction, and recovery.**
- [ ] **Step 4: Extend `tests/unit/hnsw_graph_test.cpp` covering memory savings, persistence round-trip + corruption check, MVCC + GC compaction, and Recall@10 with oversampled exact reranking for `FP16`, `SQ8`, and `BQ`. Verify `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 4: Single-Flight On-Demand Cold-Index Reload, Rerank Execution & CBO Costing

**Files:**
- Modify: `src/vector_index/vector_index.hpp`, `src/vector_index/vector_index.cpp`
- Modify: `src/vector_index/vector_index_manager.hpp`, `src/vector_index/vector_index_manager.cpp`
- Modify: `src/execution/operators/vector_index_scan.cpp`
- Modify: `src/plan/explain.cpp`
- Modify: `src/optimizer/cbo/cost_model.hpp`, `src/optimizer/cbo/cost_model_physical.cpp`

- [ ] **Step 1: Add `VectorIndexState::RELOADING`, `reload_count_`, `reload_backoff_until_ns_`, `TryBeginReload`, `AbortReloadToEvicted`, `InstallReloadedGraph`, and `WaitForStateOrVisibleTs` to `VectorIndex`.**
- [ ] **Step 2: Implement `TriggerReloadIfEvicted` + `ReloadOneIndex` (Dekker-fence `ChangeStream` re-subscription, `.hnsw` load or rebuild, off-lock tail replay into delta, anti-thrash budget guard, LRU eviction, `DROPPING` abort) and wire into `VectorIndexManager::WaitForVisibleTs`.**
- [ ] **Step 3: Update `PhysicalVectorIndexScan` with `hnsw.rerank_factor` oversampling and quantization-aware Delta/RYOW merge + `STRICT_ORDER` termination.**
- [ ] **Step 4: Display `quant=<name>` in `EXPLAIN` (`src/plan/explain.cpp`) and factor `VectorQuantization` hop speedup + rerank verification cost into `CostModel::EstimateVectorIndexScanCost`.**
- [ ] **Step 5: Build, run unit & integration tests, verify `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 5: End-to-End Integration, Reload Concurrency Tests, Live E2E, Benchmarks & Whole-Branch Review

**Files:**
- Modify: `tests/integration/vector_search_integration_test.cpp`
- Modify: `tests/e2e/test_pg_ecosystem.py`
- Modify: `benchmarks/micro/bench_vector_hnsw.cpp`

- [ ] **Step 1: Add integration tests in `vector_search_integration_test.cpp` covering SQL `FP16`/`SQ8`/`BQ` Recall@10 + `hnsw.rerank_factor` + `EXPLAIN` + `pg_get_indexdef`, 8-thread concurrent single-flight cold reload with post-eviction DML (`reload_count == 1`), anti-thrash budget cap, and concurrent `DROP INDEX` during reload.**
- [ ] **Step 2: Add live `psql`/`psycopg3` E2E assertions in `tests/e2e/test_pg_ecosystem.py` (`WITH (quantization = 'sq8')`, `\d+`, `SET hnsw.rerank_factor`, `rocksql_vector_indexes`).**
- [ ] **Step 3: Add `FP16`/`SQ8`/`BQ` vs `NONE` memory/QPS/Recall@10 benchmarks in `benchmarks/micro/bench_vector_hnsw.cpp`.**
- [ ] **Step 4: Run full verification gate (`format-check`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`, full `ctest -LE e2e`, live `pytest`, `rocksql_bench_vector_hnsw`), dispatch ONE fresh whole-branch code reviewer (`research` subagent), fix any Critical/Important findings with tests, and commit.**
