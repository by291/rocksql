# Native Vector Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement first-class `pgvector`-compatible `VECTOR(dim)` storage, SIMD distance kernels, persistent multi-version HNSW indexes fed by `ChangeStream`, PAX columnar vector storage, and 3-way CBO filtered hybrid search in RockSQL.

**Architecture:** `TypeId::VECTOR` extends `LogicalType::IsVarLenBytes()` (`vector_dim` packed in existing padding, 24B struct) with NEON/AVX2/scalar SIMD kernels in `rocksql_common`. `IndexCatalogEntry`, `DeferredDropQueue`, `RootMemoryPool`, `ChangeStream`, `CooperativeScheduler`, and `PrebuiltSidecarBackfill` are reused/generalized rather than duplicated; persistent multi-version HNSW lives in `src/vector_index/` inside `rocksql_execution` parallel to `src/columnar/`, while `PhysicalVectorIndexScan` and 3-way CBO costing route Top-K nearest-neighbor queries across HNSW, B-Tree+TopN, and PAX SIMD scan.

**Tech Stack:** C++20, RocksDB UDT (`cf_data`/`cf_meta`/`cf_sys`), Protobuf, `libpg-query`, xxHash (`XXH3-64`), `ankerl::unordered_dense`, ARM NEON / x86 AVX2+FMA, GoogleTest, pytest + `psql` + `psycopg3`.

**Spec:** `docs/superpowers/specs/2026-12-13-native-vector-search-design.md`

## Global Constraints

- Preserve RockSQL's 6-library acyclic CMake DAG (`0` SCCs) and pass `python3 scripts/check_layer_deps.py` after every task.
- Zero `dynamic_cast<...>`, canonical `src/`-relative `#include "..."`, logical blank lines and thorough English comments, `.clang-format` clean (`format-check`), and `0` `clang-tidy --warnings-as-errors='*'` warnings on all touched `src/` TUs.
- Keep every TU well below the 2,500-line advisory threshold; `src/vector_index/` has the same compile-firewall isolation as `src/columnar/` (no `execution/`, `optimizer/`, `parser/`, `binder/`, `server/`, `<rocksdb/...>`).
- No `phase*` labels in commit messages, filenames, or test names; commit each task in small logical groups after its tests pass.
- `CREATE INDEX ... USING hnsw` is online autocommit-only (`SHARE_UPDATE_EXCLUSIVE`, rejects explicit transaction blocks with SQLSTATE `25001`).

## Review Focus

- **Zero-norm vector in `COSINE` distance & HNSW**: `cosine_distance` returns `NaN` (matching `pgvector`), HNSW assigns `+inf` via `is_zero_norm` without corrupting neighbor selection, and a zero-norm query vector falls back cleanly to exact scan -> pinned in Task 1, Task 5, and Task 7.
- **Nullable `VECTOR(dim)` column with `< limit + offset` non-NULL matches**: HNSW exhaustion fallback guarantees identical rows (including trailing `NULLS LAST` rows) across HNSW, B-Tree+TopN, and PAX/SeqScan -> pinned in Task 7 and Task 9.
- **Historical `REPEATABLE READ` snapshot across concurrent `UPDATE`/`DELETE` + compaction**: Multi-version `(insert_ts, delete_ts)` nodes and `VectorDeltaStore` version chains keep old vectors searchable and prevent compaction from purging nodes with `delete_ts > safe_gc_ts` -> pinned in Task 5 and Task 9.
- **`VECTOR_INDEX` memory sub-cap exhaustion**: `CREATE INDEX` returns `53200 OUT_OF_MEMORY` after LRU eviction, while background `VectorSyncWorker` checkpoints + transitions to `EVICTED` without failing committed OLTP writes or exceeding `--total-memory-budget` -> pinned in Task 3, Task 5, and Task 9.
- **`<->` / `<=>` / `<#>` vs `inner_product()` sign convention**: `a <#> b` returns `-(a · b)` for ascending `ORDER BY`, whereas `inner_product(a, b)` returns `+(a · b)` -> pinned in Task 2.

---

### Task 1: Shared Atomic File Utility, `VECTOR(dim)` Type, Codec & SIMD Distance Kernels

**Files:**
- Create: `src/common/base/atomic_file.hpp`, `src/common/base/atomic_file.cpp`
- Create: `src/common/types/vector_codec.hpp`, `src/common/types/vector_codec.cpp`
- Create: `src/common/types/vector_ops.hpp`, `src/common/types/vector_ops.cpp`
- Modify: `src/columnar/columnar_manifest.cpp` (migrate atomic file write to `common/base/atomic_file.hpp`)
- Modify: `src/common/types/type.hpp`, `src/common/types/type.cpp`
- Modify: `src/common/types/value.hpp`, `src/common/types/value.cpp`, `src/common/types/value_compare.cpp`
- Modify: `src/common/vector/vector.hpp`, `src/common/vector/vector.cpp`, `src/common/vector/row_layout.cpp`, `src/common/vector/row_layout_codec.cpp`
- Modify: `src/storage/row_codec.cpp`, `src/storage/key_codec.cpp`
- Modify: `CMakeLists.txt`
- Create Test: `tests/unit/vector_type_test.cpp`

**Interfaces:**
- Produces:
  - `Status WriteFileAtomically(const std::filesystem::path& path, std::string_view bytes)` in `common/base/atomic_file.hpp`
  - `TypeId::VECTOR`, `LogicalType::Vector(uint16_t dim = 0)`, `LogicalType::kMaxVectorDim = 16000`, `kVectorPgOid = 6000`, `kVectorArrayPgOid = 6001`
  - `Result<std::string> ParseVectorText(std::string_view text, uint16_t expected_dim = 0)` and `std::string FormatVectorText(std::string_view raw_bytes)` in `common/types/vector_codec.hpp`
  - `Value::MakeVector(std::string raw_bytes, uint16_t dim = 0)`, `Value::GetVectorBytes()`
  - SIMD kernels in `common/types/vector_ops.hpp`: `VectorDim(std::string_view)`, `L2DistanceSq(const float*, const float*, size_t)`, `L2Distance(...)`, `InnerProduct(...)`, `CosineDistance(...)`, `VectorNorm(...)`, `NormalizeL2(const float*, float*, size_t)`, `VectorAdd/Sub/Mul(...)`

- [ ] **Step 1: Write unit test `tests/unit/vector_type_test.cpp` covering `LogicalType::Vector` size (24B), `ParseVectorText`/`FormatVectorText` (valid, whitespace, `NaN`/`Inf`/empty/`>16000`/dim mismatch errors), `Value`/`Vector`/`RowCodec`/`KeyCodec` round-trips, SIMD vs scalar equivalence on dims `{1, 3, 7, 15, 16, 64, 384, 768, 1536}`, and zero-norm `CosineDistance` returning `NaN`.**
- [ ] **Step 2: Extract `common/base/atomic_file.{hpp,cpp}` and switch `src/columnar/columnar_manifest.cpp` to use it.**
- [ ] **Step 3: Implement `TypeId::VECTOR`, `vector_codec.{hpp,cpp}`, `vector_ops.{hpp,cpp}` (NEON + AVX2/FMA + scalar), and `Value`/`Vector`/`RowLayout`/`RowCodec`/`KeyCodec` support.**
- [ ] **Step 4: Register sources & `vector_type_test.cpp` in `CMakeLists.txt`, build, run `VectorTypeTest.*`, `format-check`, `clang-tidy`, and `check_layer_deps.py`.**
- [ ] **Step 5: Commit (`feat(types): add VECTOR(dim) type, codec, SIMD kernels, and shared atomic_file`).**

---

### Task 2: Vector Builtins, Operators, Parser, Binder & Wire Protocol Support

**Files:**
- Create: `src/function/builtins/vector.cpp`
- Modify: `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`
- Modify: `src/parser/ast.hpp`, `src/parser/ast_format.cpp`, `src/parser/parse_expr.cpp`, `src/parser/parse_ddl.cpp`
- Modify: `src/binder/bind_expr.cpp`, `src/binder/bind_functions.cpp`, `src/binder/bind_ddl.cpp`, `src/binder/bind_dml.cpp`
- Modify: `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp` (`pg_type` `6000`/`6001`, `format_type`)
- Modify: `src/server/wire/wire_codec.cpp` (if any explicit `TypeId` switch needs `VECTOR`)
- Modify: `CMakeLists.txt`, `tests/unit/function_registry_test.cpp`
- Create Test: `tests/integration/vector_sql_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`TypeId::VECTOR`, `vector_codec.hpp`, `vector_ops.hpp`)
- Produces:
  - SQL parser support for `vector(N)`, `vector`, `<->`, `<=>`, `<#>`, and `CREATE INDEX ... USING hnsw (col [vector_*_ops]) [WITH (m=..., ef_construction=...)]`
  - Builtins: `l2_distance` (`<->`), `cosine_distance` (`<=>`), `neg_inner_product` (`<#>`), `inner_product` (positive), `vector_dims`, `vector_norm`, `l2_normalize`, `subvector`, element-wise `+`/`-`/`*`, `SUM(vector)`, `AVG(vector)`
  - Casts: `TEXT <-> VECTOR[(dim)]`, `FLOAT8[]/INT4[]/INT8[] -> VECTOR[(dim)]`, `VECTOR -> FLOAT8[]`

- [ ] **Step 1: Add `src/function/builtins/vector.cpp` (scalar distance/utility functions, element-wise ops, `SUM`/`AVG` vector aggregates) and register in `FunctionRegistry`.**
- [ ] **Step 2: Extend parser (`vector(N)`, `<->`/`<=>`/`<#>`, `USING hnsw` + opclass + `WITH` options) and binder (operator resolution, casts, `INSERT`/`UPDATE` fixed-dimension enforcement, `CREATE INDEX USING hnsw` validation).**
- [ ] **Step 3: Add `vector`/`_vector` to `pg_type` and `format_type(6000, dim)` -> `vector(dim)`. Update `FunctionRegistryTest` counts.**
- [ ] **Step 4: Write `tests/integration/vector_sql_test.cpp` pinning all operators (`<->`, `<=>`, `<#>` negative vs `inner_product` positive), casts, dim mismatch errors, `SUM`/`AVG`, `ORDER BY ... LIMIT`, and `format_type`.**
- [ ] **Step 5: Build, run `FunctionRegistryTest.*`, `VectorSqlTest.*`, `VirtualCatalogTest.*`, `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 3: Shared Infrastructure Upgrades (`RootMemoryPool`, `DeferredDropQueue`, `TxnWriteBuffer`, `IndexCatalogEntry`, `pg_catalog`)

**Files:**
- Modify: `src/common/memory_pool.hpp`, `src/common/memory_pool.cpp` (`MemoryPoolKind::VECTOR_INDEX` + bounded sub-cap)
- Modify: `src/common/engine_telemetry.hpp` (`VectorIndexTelemetryRow`)
- Modify: `src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp`, `src/txn/txn.hpp` (`HasWritesInPrefix`)
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`
- Modify: `src/catalog/deferred_drop_queue.hpp`, `src/catalog/deferred_drop_queue.cpp` (unified `vector_artifact_ids` + callback)
- Modify: `src/catalog/catalog_store.hpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_ddl_*.cpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/{static_tables,live_tables,pg_formatters}.cpp` (`pg_am.hnsw = 600`, `pg_class.relam`/`reloptions`, `pg_get_indexdef`, `rocksql_vector_indexes`)
- Modify: `src/execution/operators/{insert,update,delete}.cpp` (skip non-BTREE indexes during synchronous `cf_index` maintenance)
- Modify: `tests/unit/virtual_catalog_test.cpp`, `tests/unit/memory_governance_test.cpp`

**Interfaces:**
- Produces:
  - `MemoryPoolKind::VECTOR_INDEX`, `RootMemoryPool::SetVectorIndexMemoryBudget(uint64_t)`, `ReserveVectorIndex(uint64_t)` / `ReleaseVectorIndex(uint64_t)`
  - `IndexAccessMethod { BTREE = 0, HNSW = 1 }`, `VectorDistanceMetric { L2 = 0, COSINE = 1, IP = 2 }`, `HnswIndexSpec { metric, m, ef_construction, artifact_id }`
  - `CatalogStore::AllocateSidecarArtifactId()`, `DeferredDropQueue::SetVectorIndexDropCallback(cb)`, `Transaction::HasWritesInPrefix(std::string_view)`
  - `pg_catalog.rocksql_vector_indexes` live view and `pg_am.hnsw` (`kHnswAmOid = 600`)

- [ ] **Step 1: Add `MemoryPoolKind::VECTOR_INDEX` + sub-cap accounting to `RootMemoryPool` and expose in `pg_catalog.rocksql_memory_pools`.**
- [ ] **Step 2: Extend `IndexCatalogEntry` + `catalog.proto` + `catalog_codec.cpp`, generalize `DeferredDropQueue` for `vector_artifact_ids` + `AllocateSidecarArtifactId()`, and add `TxnWriteBuffer::HasWritesInPrefix`.**
- [ ] **Step 3: Guard synchronous B-Tree DML index writes (`insert`/`update`/`delete`) and B-Tree index selection so `IndexAccessMethod::HNSW` entries are skipped by B-Tree paths.**
- [ ] **Step 4: Add `pg_am.hnsw`, `pg_class` HNSW `relam`/`reloptions`, `pg_get_indexdef` HNSW formatting, and `pg_catalog.rocksql_vector_indexes` view.**
- [ ] **Step 5: Update & run `VirtualCatalogTest.*`, `MemoryGovernanceTest.*`, `PgCatalogTest.*`, `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 4: PAX Columnar Replica Support for `VECTOR(dim)`

**Files:**
- Modify: `src/columnar/pax_codec_internal.hpp`, `src/columnar/pax_encoder.cpp`, `src/columnar/pax_decoder.cpp`, `src/columnar/pax_segment_writer.cpp`, `src/columnar/pax_segment_reader.cpp`
- Modify: `tests/integration/columnar_replica_integration_test.cpp` (or add test case in `tests/integration/vector_sql_test.cpp`)

**Interfaces:**
- Consumes: Task 1 (`TypeId::VECTOR`)
- Produces: Native `PLAIN` float32 PAX block encoding/decoding for `VECTOR(dim)` columns with ZoneMap late materialization on sibling scalar columns.

- [ ] **Step 1: Add `TypeId::VECTOR` to PAX varlen/PLAIN encoder, decoder, segment writer (default uncompressed `PLAIN` unless >10% gain, ZoneMaps disabled), and segment reader.**
- [ ] **Step 2: Add integration test verifying `CREATE TABLE ... (id INT PRIMARY KEY, cat INT, emb VECTOR(16)) WITH (columnar_replica = on)` syncs to PAX, scans via `PhysicalColumnarScan`, and returns identical Top-K distances to RowStore.**
- [ ] **Step 3: Build, run columnar + vector tests, `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 5: Multi-Version Persistent HNSW Engine, DeltaStore & `VectorIndexManager` (`src/vector_index/`)

**Files:**
- Create: `src/vector_index/hnsw_graph.hpp`, `src/vector_index/hnsw_graph.cpp`
- Create: `src/vector_index/hnsw_format.hpp`, `src/vector_index/hnsw_format.cpp`
- Create: `src/vector_index/vector_delta_store.hpp`, `src/vector_index/vector_delta_store.cpp`
- Create: `src/vector_index/vector_index.hpp`, `src/vector_index/vector_index.cpp`
- Create: `src/vector_index/vector_index_manager.hpp`, `src/vector_index/vector_index_manager.cpp`
- Modify: `CMakeLists.txt`, `scripts/check_layer_deps.py`
- Create Test: `tests/unit/hnsw_graph_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`atomic_file.hpp`, `vector_ops.hpp`), Task 3 (`RootMemoryPool::VECTOR_INDEX`, `IndexCatalogEntry`, `VectorIndexTelemetryRow`), `ChangeStream`, `StorageAccess::ForEachRawDataDeltaInRange`, `CooperativeScheduler`
- Produces:
  - `HnswGraph`, `HnswSearchCursor` (stateful iterative search with MVCC `insert_ts <= read_ts < delete_ts` visibility filter)
  - `VectorDeltaStore` (multi-version per-PK version chains)
  - `VectorIndex` (`READY`/`RESYNCING`/`EVICTED` states, `visible_ts()`, `WaitForVisibleTs`, `SyncFromChangeStream`, `Compact`, `Checkpoint`)
  - `VectorIndexManager` (`RecoverOnOpen`, `Stop`, `GetIndex`, `PrebuildIndexSnapshotToDir`, `ActivatePrebuiltIndex`, `OnIndexDropped`, `WaitForVisibleTs`, `MinDurableAppliedTs`, `GetTelemetryRows`)

- [ ] **Step 1: Implement `HnswGraph` (64B-aligned `vectors_` with cosine unit-normalization + `is_zero_norm`, flat `level0_links_`, `upper_links_`, `NodeMvccTs { insert_ts, delete_ts }`, `SELECT-NEIGHBORS-HEURISTIC`, parallel cooperative bulk build, stateful `HnswSearchCursor`).**
- [ ] **Step 2: Implement `hnsw_format.{hpp,cpp}` (80B header, `encoding = FLOAT32_RAW`, contiguous binary sections, `XXH3-64` checksum, atomic `manifest.bin` via `WriteFileAtomically`).**
- [ ] **Step 3: Implement `VectorDeltaStore`, `VectorIndex`, and `VectorIndexManager` (`ChangeStream` sync on `L1_INTERACTIVE`, `safe_gc_ts`-gated `L2_OLAP` compaction + checkpoint, LRU eviction / `EVICTED` transition under sub-cap, Dekker-fence `RecoverOnOpen` + `ForEachRawDataDeltaInRange` replay).**
- [ ] **Step 4: Wire into `CMakeLists.txt` (`rocksql_execution`) and add `src/vector_index/` isolation firewall rule in `scripts/check_layer_deps.py`.**
- [ ] **Step 5: Write and run `tests/unit/hnsw_graph_test.cpp` (Recall@10 >= 0.95 for L2/Cosine/IP, zero-norm cosine guard, multi-version MVCC visibility + GC-gated compaction, `.hnsw` round-trip + corruption detection, iterative filtered cursor, memory sub-cap eviction), verify `format-check` & `clang-tidy` & `check_layer_deps.py`, and commit.**

---

### Task 6: Online `CREATE INDEX ... USING hnsw` DDL, `Database` Wiring & `hnsw.*` GUCs

**Files:**
- Modify: `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`
- Modify: `src/server/mdl_extractor.cpp`, `src/server/session.hpp`, `src/server/session_utility.cpp`, `src/server/guc_registry.cpp`
- Modify: `src/server/database.hpp`, `src/server/database.cpp`, `src/execution/exec_context.hpp`

**Interfaces:**
- Consumes: Task 3 (`IndexCatalogEntry`, `DeferredDropQueue`), Task 5 (`VectorIndexManager`)
- Produces:
  - Generalized `PrebuiltSidecarBackfill` online non-blocking lifecycle (`SHARE_UPDATE_EXCLUSIVE`, rejects explicit txns with `25001`) shared by `ALTER TABLE SET (columnar_replica = on)` and `CREATE INDEX ... USING hnsw`
  - Session GUCs on `Session`/`QueryConfig`: `hnsw.ef_search` (40), `hnsw.iterative_scan` (`relaxed_order`), `hnsw.max_scan_tuples` (20000), `hnsw.catchup_timeout_ms` (200)
  - Full `Database` open/recovery/GC/telemetry/shutdown integration for `VectorIndexManager`

- [ ] **Step 1: Register `hnsw.ef_search`, `hnsw.iterative_scan`, `hnsw.max_scan_tuples`, and `hnsw.catchup_timeout_ms` in `GucRegistry`, `Session`, and `ExecContext::QueryConfig` (outside `OptimizerConfig`).**
- [ ] **Step 2: Wire `VectorIndexManager` into `Database` (construct, attach `DeferredDropQueue` callback + catalog telemetry provider, call `RecoverOnOpen()`, coordinate `MinDurableAppliedTs()` with `MvccGc`, and `Stop()` before `ChangeStream::Close()`).**
- [ ] **Step 3: Generalize `PrebuiltColumnarBackfill` into `PrebuiltSidecarBackfill` in `ddl` / `session_utility.cpp` / `mdl_extractor.cpp`; implement online `CREATE INDEX ... USING hnsw` (`SHARE_UPDATE_EXCLUSIVE`, `25001` in txn block) and hook `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE` cleanup.**
- [ ] **Step 4: Build, verify `CREATE/DROP INDEX ... USING hnsw`, `pg_catalog.rocksql_vector_indexes`, `pg_get_indexdef`, `\d+`, `format-check`, `clang-tidy`, `check_layer_deps.py`, and commit.**

---

### Task 7: `PhysicalVectorIndexScan` Plan IR, `EXPLAIN`, and Execution Operator

**Files:**
- Modify: `src/plan/physical_plan.hpp`, `src/plan/explain.cpp`
- Create: `src/execution/operators/vector_index_scan.hpp`, `src/execution/operators/vector_index_scan.cpp`
- Modify: `src/execution/pipeline_builder_scans.cpp`, `src/execution/telemetry.hpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: Task 5 (`VectorIndexManager`, `HnswSearchCursor`), Task 6 (`ExecContext::QueryConfig` GUCs)
- Produces:
  - `PhysicalVectorIndexScanNode` in `src/plan/physical_plan.hpp` + `EXPLAIN (ANALYZE, BUFFERS)` printer
  - `PhysicalVectorIndexScan` operator with `WaitForVisibleTs`, RYOW `TxnWriteBuffer` overlay, multi-version iterative filtered search (`off`/`relaxed_order`/`strict_order`), batched `Txn` point lookup + exact SIMD rerank, nullable-column exhaustion fallback, and transparent exact-scan fallback (`RowStoreScanSession` / `ColumnarScan` + bounded `TopN`).

- [ ] **Step 1: Add `PhysicalVectorIndexScanNode` to `src/plan/physical_plan.hpp` and `EXPLAIN (ANALYZE, BUFFERS)` output (including runtime counters `hnsw_visited`, `delta_scanned`, `mvcc_filtered`, `filter_rejected`, `fallback_exact`) in `src/plan/explain.cpp`.**
- [ ] **Step 2: Implement `src/execution/operators/vector_index_scan.{hpp,cpp}` and wire it in `src/execution/pipeline_builder_scans.cpp`.**
- [ ] **Step 3: Build, run existing execution/planner tests, verify `format-check` & `clang-tidy` & `check_layer_deps.py`, and commit.**

---

### Task 8: CBO 3-Way Hybrid Path Selection (`HNSW` vs `B-Tree + TopN` vs `PAX/SeqScan + TopN`)

**Files:**
- Modify: `src/optimizer/cbo/cost_model.hpp`, `src/optimizer/cbo/cost_model_physical.cpp`
- Modify: `src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/physical/physical_optimizer.cpp`
- Create Test: `tests/unit/vector_optimizer_test.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: Task 7 (`PhysicalVectorIndexScanNode`)
- Produces:
  - Top-K vector NN pattern matcher (`Limit + Sort` over base table scan with optional `Filter` / `Project`, ascending `<->`/`<=>`/`<#>` matching an eligible `HNSW` index)
  - `CostModel::EstimateVectorIndexScanCost` and 3-way cost comparison factoring `SimdDistCost(d)` into TopN/scan alternatives.

- [ ] **Step 1: Add `SimdDistCost(dim)` and `CostModel::EstimateVectorIndexScanCost(...)` in `src/optimizer/cbo/cost_model_physical.cpp`.**
- [ ] **Step 2: Implement Top-K vector NN matching and 3-way cost selection in `src/optimizer/physical/physical_scan_candidates.cpp` (preserving `col_is_not_null` from schema + `WHERE` null-rejection analysis and passing projected distance column to avoid redundant SIMD recomputation).**
- [ ] **Step 3: Write and run `tests/unit/vector_optimizer_test.cpp` asserting: HNSW chosen on unfiltered/broad-filter Top-K; B-Tree+TopN chosen on highly selective indexed filter; PAX/SeqScan+TopN chosen on small table or mismatched metric; `snapshot_read_ts < created_commit_ts` skips HNSW.**
- [ ] **Step 4: Build, run `VectorOptimizerTest.*` + all `frontend_opt` tests, verify `format-check` & `clang-tidy` & `check_layer_deps.py`, and commit.**

---

### Task 9: Integration/MVCC/Crash Suite, Live `psql`/`psycopg3` E2E, ANN Benchmarks & RAG Example

**Files:**
- Create: `tests/integration/vector_search_integration_test.cpp`
- Modify: `tests/integration/sigkill_crash_recovery_test.cpp`
- Modify: `tests/e2e/test_pg_ecosystem.py`
- Create: `benchmarks/micro/bench_vector_hnsw.cpp`
- Modify: `CMakeLists.txt`
- Create: `examples/09_vector_rag_search.sql`
- Modify: `examples/README.md`

- [ ] **Step 1: Write `tests/integration/vector_search_integration_test.cpp` covering multi-version MVCC (`READ COMMITTED`/`REPEATABLE READ`/`SERIALIZABLE`), RYOW uncommitted insert/update/delete, concurrent DML + online `CREATE INDEX ... USING hnsw`, `25001` in txn block, `DROP`/`TRUNCATE`/`ALTER TABLE`, nullable-column plan invariance, memory sub-cap OOM + `EVICTED` fallback, and PAX + HNSW coexistence.**
- [ ] **Step 2: Add HNSW `SIGKILL` crash-recovery test (checkpoint + live deltas -> `SIGKILL` -> restart -> verify zero lost vectors & full recall) in `tests/integration/sigkill_crash_recovery_test.cpp`.**
- [ ] **Step 3: Add live `psql` + `psycopg3` vector E2E test in `tests/e2e/test_pg_ecosystem.py` (`CREATE INDEX ... USING hnsw`, `\d+`, `\di+`, `EXPLAIN (ANALYZE, BUFFERS)`, `SET hnsw.ef_search`, `pg_catalog.rocksql_vector_indexes`, parameterized vector query).**
- [ ] **Step 4: Add `benchmarks/micro/bench_vector_hnsw.cpp` (build throughput, Recall@10, QPS vs `ef_search`, 3-way filtered Top-K comparison across 100%/10%/1%/0.1% selectivity) and `examples/09_vector_rag_search.sql` (live-tested against `rocksql-server`).**
- [ ] **Step 5: Run full verification gate (`format-check`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`, full `ctest -LE e2e`, `pytest tests/e2e/test_pg_ecosystem.py`, `bench_vector_hnsw`, and live `examples/09_vector_rag_search.sql`), dispatch whole-branch review, fix any findings, and commit.**
