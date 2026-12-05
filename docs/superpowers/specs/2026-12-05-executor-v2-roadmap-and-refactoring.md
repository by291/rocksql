# RockSQL Executor v2 Architecture Evolution, Targeted Refactoring & Phased Roadmap (Ledger)

- **Date**: 2026-12-05
- **Status**: Living Roadmap (Phase 5 Master Ledger — broken down per sub-phase into dedicated English Specs & Plans and checked off incrementally)
- **Baseline**: Phases 1–4 complete — Push-Based Vectorized Pipeline (`PhysicalSource -> PhysicalOperator* -> PhysicalSink`) with pull-steppable `PullNextChunk()` streaming portals ([pipeline.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/pipeline.hpp)), columnar `DataChunk` / `Vector` (`FLAT`/`CONSTANT`/`DICTIONARY`, `ValidityMask`, `StringHeap`, nested `ARRAY`/`STRUCT`), block-allocated `RowLayout` / `TupleDataCollection` with 16-byte German-style `CompactStringSlot` ([tuple_data_collection.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/tuple_data_collection.hpp)), 1-byte-salt `LinearProbingHashTable` ([hash_table.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/hash_table.hpp)), two-tier `MemoryManager` + `MemoryTracker` with full spill-to-disk (`Sort`, `HashAgg`, `HashJoin`, `Distinct`, `Window`), Morsel-Driven `ParallelExecutor` ([parallel_executor.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/parallel_executor.hpp)), build-side `BlockedBloomFilter` + Min/Max `RuntimeFilter` ([runtime_filter.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/runtime_filter.hpp)), and Optimizer v2 + Stage-Boundary AQE (`4.1a`–`4.5b`).
- **Core Architectural Choice**: **Incremental DuckDB/Umbra-Style Vectorized Engine Hardening (Stateful Vectorized Kernels + Native `GlobalState`/`LocalState` Parallelism + Radix-Partitioned Finalize + RocksDB Storage Synergy)** rather than an LLVM JIT code-generation rewrite.
  - **Rationale**: RockSQL's existing `DataChunk`/`Vector`/`TupleDataCollection`/`MemoryManager`/Push-Pipeline abstractions are fundamentally sound. Achieving production-grade CPU efficiency, multi-core linear scaling, and RocksDB I/O efficiency does not require a JIT compiler or an engine rewrite: lifting type/layout dispatch out of inner loops (`UnifiedVectorFormat` + `ExpressionState`), adopting SIMD salt probing and batched aggregate/join/radix-sort kernels, replacing `dynamic_cast` parallel allow-lists with native `GlobalState`/`LocalState` + radix-partitioned parallel finalize, and pairing with RocksDB `MultiGet` + scan late materialization yields the majority of modern vectorized engine gains with low compilation latency, predictable debugging, and strict incremental shippability.

---

## 0. Architectural Positioning & OLTP Protection Guardrails (Hard Constraints)

- **System Positioning**: RockSQL is a **row-store OLTP database core** (RocksDB LSM row storage, MVCC, RC/RR/SSI isolation, row locks + deadlock detection, Group Commit WAL, transactional DDL/MDL) paired with a **CockroachDB / DuckDB-grade vectorized & parallel analytical execution engine** — designed to be a complete, textbook-grade modern single-node relational engine that excels at both transactional workloads and complex analytical queries (joins, aggregations, sorting, windowing, recursive CTEs) without introducing a separate column-store engine.
- **Mandatory TP-Protection Guardrails (Binding for Phases 5.4a, 5.4b, 5.5a, 5.5b)**:
  1. **G1 — Zero Parallel Allocation Overhead on Short / Sequential Queries**: Single-threaded queries (`max_parallel_workers_per_gather <= 1`, point lookups, or small-table / low-row-count stages below the parallel admission threshold) MUST stay on the zero-overhead sequential fast path — never allocating multi-worker `GlobalState`/`LocalState` tables, radix partition arrays, bounded Gather queues, or thread-pool synchronization objects.
  2. **G2 — No Blind Core Contention Under High OLTP Concurrency**: Intra-query parallelism MUST be gated by explicit row/cost admission thresholds (never parallelizing tiny scans/sorts/aggregations), respect `max_parallel_workers_per_gather`, and degrade gracefully under pool contention (caller-participates / fair queueing) so concurrent OLTP connections never suffer thread thrashing or P99 tail-latency regressions.
  3. **G3 — Zero Per-Row Overhead on Short OLTP Queries**: Added observability/profiling (`5.5b`), dynamic memory arbitration (`5.5a`), and specialized operators MUST NOT introduce per-row mutex locks, per-row `steady_clock::now()` syscalls, or per-chunk heap allocations on short queries.

---

## 1. Five Structural Bottlenecks & Targeted Refactoring Points (E1–E5)

The core execution data structures (`DataChunk`, `RowLayout`, `TupleDataCollection`, `MemoryManager`) do not need replacement, but five structural bottlenecks must be resolved incrementally:

| ID | Bottleneck | Current Code | Core Issue | Targeted Refactor | Target Phase |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | **Stateless per-row expression interpreter** | `src/execution/expression_executor.{hpp,cpp}`<br>`src/execution/vector.{hpp,cpp}`<br>`src/execution/operators/{filter,projection}.cpp` | Static `Evaluate`/`Select` heap-allocates transient `Vector`/`VectorBuffer`/`SelectionVector` on every 1024-row batch; `EvalBinaryNonNullRow` dispatches `switch(TypeId/Op)` + `VectorType` + `std::get_if` + `DetachForWrite()` per row (blocking SIMD auto-vectorization); `EvalCast` boxes through `Value::CastTo`; `Select()` materializes full boolean vectors; `LIKE`/regex re-parse per row | Introduce **`UnifiedVectorFormat`** and stateful **`ExpressionExecutor` + `ExpressionState`** (reusable scratch buffers + compiled pattern cache), hoist type/op dispatch into templated SIMD-friendly tight kernels, vectorize `CAST`, and fuse comparison-to-`SelectionVector` predicates | Phase 5.2a / 5.2b |
| **E2** | **Row-oriented inner loops in blocking & probe operators** | `src/execution/hash_table.hpp`<br>`src/function/aggregate_function.hpp`<br>`src/execution/operators/{hash_agg,hash_join,sort}.cpp` | `AggStateUpdateFn` invokes per-row function pointers and `HashAgg` runs `::operator new` once per group; `LinearProbingHashTable` probes 1-byte `salts_` scalar-wise; `HashJoinState::ProbeBatch` hashes/probes row-by-row without prefetching and deep-copies probe columns instead of zero-copy slicing; `Sort` runs `std::stable_sort` with random `RowPtr` lookups and interpreted `CompareRows` | 1. Upgrade `LinearProbingHashTable` to **16-byte SIMD SwissTable probing**.<br>2. Add optional **`update_batch`/`combine_batch`** to `AggregateFunction` and block/arena-backed group states.<br>3. Vectorize `HashJoin` probing (batch hash + software prefetch + zero-copy `ReferenceAndSlice`).<br>4. Add **prefix-encoded normalized keys + Radix Sort** to `Sort` | Phase 5.3a / 5.3b |
| **E3** | **Hardcoded `dynamic_cast` parallelism & single-threaded `Combine`** | `src/execution/operator_base.hpp`<br>`src/execution/pipeline.{hpp,cpp}`<br>`src/execution/parallel_executor.{hpp,cpp}`<br>`src/execution/operators/{hash_agg,hash_join,sort}.cpp` | Parallelism relies on `dynamic_cast` allow-lists (`CanParallelizePipeline`, `CloneOperatorForWorker`, `CreateWorkerSinkFor`, `CombineWorkerSinksInto`), restricting parallel sources to `SeqScan`/`CteScan` (forcing post-breaker stages to 1 thread); `CombineWorkerSinks` merges all worker states on 1 coordinator thread (Amdahl wall); `PipelineExecutor` runs a flat pipeline vector serially; streaming `PullNextChunk()` cannot run in parallel; `ParallelExecutor` lacks fairness & skew stealing | 1. Promote native **`GlobalState`/`LocalState`** + `Sink/Combine/Finalize` & parallel `Source` lifecycle onto operator base interfaces (deleting `dynamic_cast` allow-lists).<br>2. Introduce **Radix-Partitioned Parallel Sinks & Parallel Finalize**.<br>3. Upgrade `PipelineExecutor` to a **DAG Event Scheduler** with bounded parallel Gather for streaming portals and fair multi-query scheduling | Phase 5.4a / 5.4b |
| **E4** | **Row-at-a-time storage boundary & eager full-row decoding** | `src/storage/rocks_engine.{hpp,cpp}`<br>`src/txn/txn.{hpp,cpp}`<br>`src/execution/operators/{seq_scan,index_scan,index_nested_loop_join}.cpp` | Non-covering `PhysicalIndexScan`, PK `IN (...)` point lists, and `IndexNestedLoopProbeOp` issue one-by-one `txn_->Get()` calls; `PhysicalSeqScan` eagerly decodes all projected columns (including wide `TEXT`/`JSONB`/`BYTEA`) before applying Runtime Filters or `PhysicalFilter`, and does not narrow scan ranges with PK-prefix Min/Max RFs | Add MVCC/SSI-safe **`Transaction::MultiGet`** backed by RocksDB batched `MultiGet`; upgrade `PhysicalIndexScan` and `INLJ` (**Batched Key Access**) to batch lookups; add **two-stage late materialization** and PK-prefix RF range tightening in `PhysicalSeqScan` | Phase 5.1b |
| **E5** | **Unbounded memory blind spots, uncompressed spill & `Value` output boxing** | `src/execution/operators/hash_join.cpp`<br>`src/execution/operators/window.cpp`<br>`src/txn/spill_store.{hpp,cpp}`<br>`src/execution/memory_manager.{hpp,cpp}`<br>`src/execution/pipeline.cpp` | In-memory `LEFT`/`FULL` `HashJoinProbeSink` buffers *all* matched chunks in unbounded, untracked `probe_output_chunks` (OOM hazard); `QueryResultSink` boxes all result rows into `std::vector<std::vector<Value>>`; oversized sliding-frame `Window` partitions reload fully into RAM; `SequentialSpillFile` writes uncompressed row-wise records; static `work_mem` lacks dynamic arbitration; sequential telemetry locks `PipelineTelemetryTable::mu` per chunk | 1. Stream in-memory `LEFT`/`FULL` `HashJoin` matches in `HashJoinProbeOp` and emit unmatched build rows via **`Drain()`**.<br>2. Add transparent **64 KiB block LZ4 compression** to `SequentialSpillFile` and lock-free local telemetry.<br>3. Replace `QueryResultSink` with chunk-backed zero-boxing output, dynamic `MemoryManager` arbitration, and disk-paged sliding windows | Phase 5.1a / 5.5a |

---

## 2. Master Capability Checklist

### 1. Memory Safety, Spill Efficiency & Storage-Execution Synergy
- [x] Streaming in-memory `LEFT`/`FULL` `HashJoin` via `HashJoinProbeOp` + `Drain()` (eliminating unbounded `probe_output_chunks` OOM hazard and extra breaker stage)
- [x] Transparent 64 KiB block-level LZ4 compression in `SequentialSpillFile` (with GUC toggle & compression ratio telemetry)
- [x] Lock-free stage-local telemetry accumulators on sequential `Pipeline` path (eliminating per-batch `PipelineTelemetryTable::mu` contention)
- [x] MVCC/RYOW/SSI-safe `Transaction::MultiGet` backed by `cf_data` MVCC prefix Bloom filter + sorted single-iterator seeks
- [x] Batched `MultiGet` table lookup in `PhysicalIndexScan` & `PhysicalMultiIndexScan` (PK `IN (...)` point lists & non-covering secondary index range scans)
- [x] Chunk-level Batched Key Access (`BKA`) in `IndexNestedLoopProbeOp` (batching outer keys across a chunk before probing RocksDB)
- [x] Two-stage late materialization in `PhysicalSeqScan` (decode RF/fused pure-filter columns first -> compute `SelectionVector` -> decode surviving wide payload columns)
- [x] PK-prefix Min/Max Runtime Filter range narrowing on `PhysicalSeqScan` RocksDB `[start_key, end_key)` bounds (sequential + parallel Mode A/B)

### 2. Stateful Vectorized Expression Engine
- [x] `UnifiedVectorFormat` abstraction (`data`, `validity`, `sel`, `size`) hoisting `VectorType`/`std::variant` dispatch out of tight loops
- [x] Stateful `ExpressionExecutor` + `ExpressionState` tree with pre-allocated reusable intermediate `Vector` & `SelectionVector` buffers (zero steady-state per-chunk heap allocation)
- [x] Per-state compiled pattern caches for `LIKE` / `ILIKE` prefix/substring fast paths and Google `RE2`-backed POSIX `REGEX` expressions
- [x] Hoisted type/op-specialized templated tight kernels for arithmetic & comparisons (`INT4`, `INT8`, `FLOAT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC`) enabling AVX2/NEON auto-vectorization
- [x] Vectorized typed `CAST` kernels replacing per-row `Value::CastTo` boxing on common scalar casts
- [x] Fused comparison-to-`SelectionVector` evaluation in `ExpressionExecutor::Select` (eliminating intermediate `BOOLEAN` vector materialization for `col <op> const/col` and conjunctive `AND` chains)

### 3. Deep Vectorized Operator Kernels
- [x] 16-byte aligned SwissTable SIMD salt probing (`SSE2`/`AVX2`/`NEON` with portable scalar fallback) in `LinearProbingHashTable`
- [x] Vectorized `HashJoinState::ProbeBatch`: batch canonical hashing, two-stage software prefetching (`__builtin_prefetch`) across hash slots & `TupleDataCollection`, and zero-copy `ReferenceAndSlice` for probe-side output columns
- [x] Vectorized `AggregateFunction::update_batch` & `combine_batch` contracts (with automatic scalar fallback) + batch kernels for `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`
- [x] Block/arena-allocated (or `TupleDataCollection`-inlined) `HashAgg` group aggregate states (eliminating per-group `::operator new` fragmentation)
- [x] Prefix-encoded normalized sort keys (`8B`/`16B` memcmp-orderable prefix + `row_id`) + Radix Sort with fallback tie-breaking in `Sort` / `TopN`

### 4. Native Morsel-Driven Parallelism & DAG Scheduling
- [x] Native `GlobalSourceState`/`LocalSourceState`, `GlobalSinkState`/`LocalSinkState`, `LocalOperatorState`, and `Sink`/`Combine`/`Finalize` contracts on `PhysicalSource`/`PhysicalOperator`/`PhysicalSink` (removing all `dynamic_cast` parallel allow-lists from `pipeline.cpp`)
- [x] Full-operator parallel source & streaming coverage: `PhysicalIndexScan` (multi-range/split), `HashAggSource`, `SortSource`, `Union`, `Window` (partition-sharded parallelism), and spilled `HashJoin` partition-parallel probe/drain
- [x] Radix-Partitioned Parallel Sinks & multi-threaded Parallel Finalize for `HashAgg`, `HashJoinBuildSink`, and `SortSink` (eliminating single-threaded `CombineWorkerSinks` bottleneck)
- [x] Dependency-driven `PipelineExecutor` DAG Event Scheduler (executing independent build / `UNION` / CTE branches concurrently)
- [x] Bounded parallel Gather/Exchange sink enabling intra-query parallelism for `PullNextChunk()` streaming portals with Wire backpressure
- [x] Work-stealing / dynamic SST range splitting for skew resilience and cross-query fair scheduling in `ParallelExecutor`

### 5. Zero-Copy Output, Dynamic Memory Arbitration, Specialized Operators & Observability
- [x] Chunk-backed, memory-tracked `QueryResultSink` streaming directly from `Vector` to PG Wire encoders (eliminating `std::vector<std::vector<Value>>` boxing)
- [x] Dynamic `MemoryManager` temporary memory arbitration (DuckDB-style cooperative budget negotiation across concurrent blocking operators & sessions)
- [x] Out-of-core block-paged sliding window evaluation in `PhysicalWindowOperator` (eliminating full-partition RAM reload on oversized sliding/navigation frames)
- [x] Specialized `PhysicalRangeJoin` / `PhysicalAsOfJoin` operators (replacing $O(N \times M)$ `NestedLoopJoin` on temporal/inequality range joins)
- [x] Enhanced Runtime Filters: small-cardinality exact `IN`-list / Bitset filters, multi-column composite filters, and transitive pushdown across joins/aggregates
- [x] Fine-grained `EXPLAIN ANALYZE` execution profiling: CPU time vs Storage I/O wait vs Lock/Queue wait breakdown, RocksDB BlockCache/`MultiGet` metrics, and spill compression stats

---

## 3. Phased Delivery Roadmap (Phase 5.1 – 5.5)

Each sub-phase is a self-contained engineering milestone with its own English spec in `docs/superpowers/specs/` and implementation plan in `docs/superpowers/plans/`.

### Phase 5.1: Memory Safety Hardening & Storage-Execution Synergy (Resolves E5-a, E4)
- **5.1a Streaming `LEFT`/`FULL` HashJoin (`Drain()`), Spill LZ4 Compression & Lock-Free Telemetry**
  - **Modules**: `src/execution/operators/hash_join.cpp`, `src/execution/operators/join_operators.hpp`, `src/execution/pipeline_builder.cpp`, `src/execution/pipeline.{hpp,cpp}`, `src/txn/spill_store.{hpp,cpp}`
  - **Deliverables**: Eliminate in-memory `HashJoinProbeSink` + `probe_output_chunks` OOM hazard by streaming matched rows directly from `HashJoinProbeOp` (marking atomic/per-worker `build_matched` bits) and draining unmatched build rows in `HashJoinProbeOp::Drain()`; add transparent 64 KiB LZ4 block compression to `SequentialSpillFile`; replace per-chunk mutex locks in sequential `Pipeline` telemetry with stage-local accumulators flushed once on teardown.
- **5.1b MVCC `MultiGet`, Batched Index Lookup (`BKA-INLJ`) & Scan Two-Stage Late Materialization**
  - **Modules**: `src/storage/rocks_engine.{hpp,cpp}`, `src/txn/txn.{hpp,cpp}`, `src/execution/operators/{seq_scan,index_scan,index_nested_loop_join}.cpp`, `src/execution/operators/scan_operators.hpp`, `src/execution/tuple_utils.{hpp,cpp}`
  - **Deliverables**: MVCC/RYOW/SSI-safe `Transaction::MultiGet` over RocksDB batched `MultiGet`; batched base-table lookup in `PhysicalIndexScan` and chunk-batched `BKA` probing in `IndexNestedLoopProbeOp`; two-stage late materialization (decode RF/pushed filter columns before wide payload columns) and PK-prefix Min/Max RF range narrowing in `PhysicalSeqScan`.

### Phase 5.2: Stateful Vectorized Expression Engine (Resolves E1)
- **5.2a `UnifiedVectorFormat`, Stateful `ExpressionExecutor` / `ExpressionState` & Pattern Caching** (independent of 5.1b)
  - **Modules**: `src/execution/vector.{hpp,cpp}`, `src/execution/expression_executor.{hpp,cpp}`, `src/execution/expr/*`, `src/execution/operators/{filter,projection,hash_agg,hash_join,sort,window,index_nested_loop_join}.cpp`
  - **Deliverables**: `UnifiedVectorFormat` zero-overhead layout view; instantiable stateful `ExpressionExecutor` owning `ExpressionState` with pre-allocated reusable intermediate `Vector`/`SelectionVector` buffers and compiled `LIKE`/POSIX regex caches; migrate all operators to hold persistent `ExpressionExecutor` instances (zero per-chunk scratch allocations).
- **5.2b SIMD-Friendly Templated Vector Kernels, Vectorized `CAST` & Fused `Select`** (depends on 5.2a)
  - **Modules**: `src/execution/expression_executor.cpp`, `src/execution/expr/vector_kernels.hpp` (new), `src/execution/expr/numeric_ops.cpp`, `src/function/*.cpp`
  - **Deliverables**: Hoisted type/op-specialized tight loops for scalar arithmetic and comparisons enabling AVX2/NEON auto-vectorization; vectorized typed `CAST` kernels eliminating `Value::CastTo` boxing; fused comparison-to-`SelectionVector` evaluation in `ExpressionExecutor::Select` (short-circuiting conjunctive `AND` chains directly into selection vectors).

### Phase 5.3: Deep Vectorized Operator Kernels (Resolves E2)
- **5.3a SwissTable SIMD Hash Table & Vectorized `HashJoin` Probe / Prefetching** (depends on 5.1a, 5.2a)
  - **Modules**: `src/execution/hash_table.hpp`, `src/execution/tuple_data_collection.{hpp,cpp}`, `src/execution/operators/hash_join.cpp`
  - **Deliverables**: 16-byte aligned SwissTable SIMD group probing (`SSE2`/`NEON` + scalar fallback) in `LinearProbingHashTable`; vectorized `HashJoinState::ProbeBatch` with batch canonical key hashing, two-stage software prefetching (`__builtin_prefetch`), and zero-copy `ReferenceAndSlice` projection for probe columns.
- **5.3b Batch `HashAgg` (`update_batch` + Arena States) & Prefix-Encoded Radix `Sort`** (depends on 5.2a, 5.3a)
  - **Modules**: `src/function/aggregate_function.hpp`, `src/function/aggregate_functions.cpp`, `src/execution/operators/{hash_agg,sort,topn}.cpp`, `src/execution/tuple_data_collection.{hpp,cpp}`
  - **Deliverables**: Optional `update_batch`/`combine_batch` contract on `AggregateFunction` with vectorized batch kernels for core aggregates; contiguous block-arena group aggregate state allocation in `HashAgg` (eliminating per-group `::operator new`); prefix-encoded 8B/16B normalized sort keys + Radix Sort with tie-breaking fallback in `Sort`.

### Phase 5.4: Native Morsel-Driven Parallel Architecture & DAG Scheduler (Resolves E3)
- **5.4a Native `GlobalState`/`LocalState` Pipeline Interfaces & Full-Operator Parallelism** (depends on 5.1a, 5.2a)
  - **Modules**: `src/execution/operator_base.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_builder.cpp`, `src/execution/operators/*`
  - **Deliverables**: Native `GlobalState`/`LocalState` + `Sink`/`Combine`/`Finalize` and parallel `Source` virtual contracts on base operator classes, removing all `dynamic_cast` parallel allow-lists from `pipeline.cpp`; enable parallel execution on `PhysicalIndexScan`, `HashAggSource`, `SortSource`, `Union`, partition-sharded `Window`, and spilled `HashJoin` partitions. **Must enforce Guardrails G1 & G2**: sequential / small-row stages incur zero parallel state allocation, and every newly parallelized source/stage enforces an explicit minimum row/range admission threshold before spawning workers.
- **5.4b Radix-Partitioned Parallel Finalize, DAG Pipeline Scheduler & Fair Multi-Query Pool** (depends on 5.3a, 5.3b, 5.4a)
  - **Modules**: `src/execution/pipeline.{hpp,cpp}`, `src/execution/parallel_executor.{hpp,cpp}`, `src/execution/operators/{hash_agg,hash_join,sort}.cpp`
  - **Deliverables**: Radix-partitioned worker sinks with multi-threaded parallel Finalize for `HashAgg`, `HashJoinBuildSink`, and `SortSink`; dependency-driven `PipelineExecutor` DAG Event Scheduler running independent branches concurrently; bounded parallel Gather queue for `PullNextChunk()` streaming portals; skew-resilient work stealing and cross-query fairness in `ParallelExecutor`. **Must enforce Guardrails G1 & G2**: sequential and small-row stages bypass radix partitioning / Gather queues completely, and pool fairness prevents analytical workers from starving concurrent OLTP sessions.

### Phase 5.5: Zero-Copy Output, Dynamic Memory Arbitration & Specialized Operators (Resolves E5-b)
- **5.5a Chunk-Backed Zero-Copy `QueryResultSink`, Dynamic Memory Arbitration & Disk-Backed Window** (depends on 5.1a, 5.4a)
  - **Modules**: `src/execution/operator_base.hpp`, `src/execution/pipeline.cpp`, `src/execution/memory_manager.{hpp,cpp}`, `src/execution/operators/window.cpp`, `src/server/session*.cpp`, `src/server/wire/wire_codec.{hpp,cpp}`
  - **Deliverables**: Memory-tracked chunk-backed `QueryResultSink` encoding directly from `Vector` to PG Wire buffers (eliminating `Value` boxing); DuckDB-style dynamic temporary memory arbitration in `MemoryManager`; true out-of-core block-paged sliding window execution in `PhysicalWindowOperator`.
- **5.5b Specialized Analytical Operators, Advanced Runtime Filters & Fine-Grained Profiling** (depends on 5.2b, 5.4b)
  - **Modules**: `src/execution/runtime_filter.{hpp,cpp}`, `src/execution/operators/{range_join,asof_join}.cpp` (new), `src/optimizer/{physical_optimizer,runtime_filter_pushdown}.cpp`, `src/planner/{physical_plan,explain}.{hpp,cpp}`, `src/execution/pipeline.{hpp,cpp}`
  - **Deliverables**: `PhysicalRangeJoin` / `PhysicalAsOfJoin` for inequality and temporal band joins; exact small-cardinality `IN`-list/Bitset and multi-column Runtime Filters with transitive pushdown; `EXPLAIN ANALYZE` CPU vs I/O vs Wait breakdown, RocksDB `MultiGet`/BlockCache metrics, and spill compression reporting.

---

## 4. Dependency Graph

```mermaid
flowchart TD
    P51a["5.1a Streaming LEFT/FULL HJ + LZ4 Spill + Local Telemetry (E5-a)"]
    P51b["5.1b MVCC MultiGet + BKA-INLJ + Scan Late Materialization (E4)"]
    P52a["5.2a UnifiedVectorFormat + Stateful ExpressionState + Pattern Cache (E1-a)"]
    P52b["5.2b SIMD Vector Kernels + Vectorized CAST + Fused Select (E1-b)"]
    P53a["5.3a SwissTable SIMD HT + Vectorized HJ Probe & Prefetch (E2-a)"]
    P53b["5.3b Batch HashAgg + Arena States + Prefix Radix Sort (E2-b)"]
    P54a["5.4a Native Global/LocalState Interfaces + Full-Op Parallelism (E3-a)"]
    P54b["5.4b Radix Parallel Finalize + DAG Scheduler + Fair Pool (E3-b)"]
    P55a["5.5a Zero-Copy QueryResult + Dynamic Memory Arb + Disk Window (E5-b)"]
    P55b["5.5b Range/AsOf Join + Advanced RFs + CPU/IO/Wait Profiling"]

    P51a --> P53a
    P51a --> P54a
    P51a --> P55a
    P52a --> P52b
    P52a --> P53a
    P52a --> P53b
    P52a --> P54a
    P53a --> P53b
    P53a --> P54b
    P53b --> P54b
    P54a --> P54b
    P54a --> P55a
    P52b --> P55b
    P54b --> P55b
```

---

## 5. Progress Ledger

| Phase | Milestone | Bottleneck | Status | Spec / Plan | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **5.1a** | Streaming `LEFT`/`FULL` HashJoin (`Drain()`), Spill LZ4 Compression & Lock-Free Telemetry | E5-a | `[x]` Done | [Spec](2026-12-05-p5-1a-streaming-outer-hj-spill-lz4-telemetry-design.md) / [Plan](../plans/2026-12-05-p5-1a-streaming-outer-hj-spill-lz4-telemetry.md) | Eliminated `probe_output_chunks` OOM blind spot via unified `HashJoinProbeOp::Drain()` + atomic `build_matched`, added 64 KiB framed LZ4 spill compression + `enable_spill_compression` GUC + `raw=` telemetry, and lock-free `AddStatsBatch` local telemetry |
| **5.1b** | MVCC `MultiGet`, Batched Index Lookup (`BKA-INLJ`) & Scan Late Materialization | E4 | `[x]` Done | [Spec](2026-12-05-p5-1b-mvcc-multiget-bka-late-mat-design.md) / [Plan](../plans/2026-12-05-p5-1b-mvcc-multiget-bka-late-mat.md) | Added `cf_data` MVCC logical-key prefix Bloom (`NewPointDataIterator` vs `total_order_seek` `NewDataIterator`), sorted/deduped `Transaction::MultiGet`, batched `PhysicalIndexScan`/`PhysicalMultiIndexScan` & chunk-level `BKA-INLJ`, `PhysicalSeqScan` two-stage late materialization (RF + EXPLAIN-preserving fused pure `PhysicalFilter`), and PK-prefix Min/Max RF range narrowing |
| **5.2a** | `UnifiedVectorFormat`, Stateful `ExpressionExecutor`/`ExpressionState` & Pattern Caching | E1-a | `[x]` Done | [Spec](2026-12-05-p5-2a-unified-format-stateful-expr-re2-design.md) / [Plan](../plans/2026-12-05-p5-2a-unified-format-stateful-expr-re2.md) | Added `UnifiedVectorFormat` + `Vector::ReleaseSharedRef()`, 6-kind `CompiledLikePattern` + Google `RE2`-backed `CompiledPosixRegex` (replacing all `std::regex` in `src/`), stateful `ExpressionExecutor` + `ExpressionState` tree with lazy NULL-safe 1-slot pattern caching, and migrated all 14 hot-path execution operators with zero cross-chunk buffer pinning |
| **5.2b** | SIMD-Friendly Templated Vector Kernels, Vectorized `CAST` & Fused `Select` | E1-b | `[x]` Done | [Spec](2026-12-05-p5-2b-simd-vector-kernels-cast-fused-select-design.md) / [Plan](../plans/2026-12-05-p5-2b-simd-vector-kernels-cast-fused-select.md) | Added single-source-of-truth unboxed `scalar_cast` helpers & vectorized `EvalCastVectorized`, portable SIMD-friendly `vector_kernels.hpp` + batch `NUMERIC` kernels (`FLAT+FLAT`/`FLAT+CONST`/`CONST+FLAT` `all_valid` `__restrict` loops, overflow bit accumulation, `FLOAT8` NaN-scan IEEE fast path, upfront `SQL_NULL` & `NUMERIC(0, 0)` safety), and fused `SelectNode` (comparisons, `IS [NOT] DISTINCT FROM`, `IS [NOT] NULL`, `LIKE`/`ILIKE`/RE2, and recursive `AND` short-circuiting) |
| **5.3a** | SwissTable SIMD Hash Table & Vectorized `HashJoin` Probe / Prefetching | E2-a | `[x]` Done | [Spec](2026-12-05-p5-3a-swisstable-simd-vectorized-hash-join-design.md) / [Plan](../plans/2026-12-05-p5-3a-swisstable-simd-vectorized-hash-join.md) | Upgraded `LinearProbingHashTable` to 16B tail-mirrored SwissTable SIMD (ARM64 NEON / x86_64 SSE2 + borrow-free portable 8B SWAR + triangular group probing + `PrefetchGroup`/`FindSingleHashCandidate`), added bit-exact `RowLayout::HashVectorTupleBatch` & column-major `TupleDataCollection::GatherColumns` (`kNullRowId`), and vectorized all 8 `HashJoin` probe types + build/spilled-probe/drain paths with two-stage software prefetching, type-safe zero-copy `ReferenceAndSlice` projection, and RAII zero-pinning |
| **5.3b** | Batch `HashAgg` (`update_batch` + Arena States) & Prefix-Encoded Radix `Sort` | E2-b | `[x]` Done | [Spec](2026-12-05-p5-3b-batch-hash-agg-arena-radix-sort-design.md) / [Plan](../plans/2026-12-05-p5-3b-batch-hash-agg-arena-radix-sort.md) | Added optional `AggregateFunction::update_batch`/`combine_batch` contracts + hoisted `UnifiedVectorFormat` batch kernels for all 7 core aggregates (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`), progressive 4 KiB->64 KiB `AggStateArena` + vectorized `HashAggSink`/`CombineWorkerSinks`/`HashAggSource` & run-batched `PhysicalStreamAgg`, 16B PG-exact normalized sort prefixes (`SortKeyEntry`/`SortPrefixPlan`/`EncodeSortPrefix16`) + stable MSD 8-bit Radix `Sort` (`SortTupleIdsRadix`) across `Sort` & `TopN` fallback, and column-major `GatherColumns` delegation in `GatherToChunk`/`GatherRangeToChunk` |
| **5.4a** | Native `GlobalState`/`LocalState` Pipeline Interfaces & Full-Operator Parallelism | E3-a | `[x]` Done | [Spec](2026-12-05-p5-4a-native-parallel-interfaces-full-op-parallelism-design.md) / [Plan](../plans/2026-12-05-p5-4a-native-parallel-interfaces-full-op-parallelism.md) | Promoted native `GlobalSourceState`/`ParallelSourceRequest` and virtual parallel hooks onto `PhysicalSource`/`PhysicalOperator`/`PhysicalSink` (0 `dynamic_cast` parallel allow-lists in `pipeline.cpp`); unified AQE-4 + OLTP Protection Guardrails G1/G2 (`ActualMaterializedRows()` + `EffectiveWorkers <= 1` zero-allocation sequential fallback); added `RocksEngine::CollectRangeSplitKeys`, full `IndexScan` `preserve_order` closure + parallel `PhysicalIndexScan`, parallel `HashAggSource`/`DistinctSource`/`SortSource`/`Union`/`CteMaterializeSink`, partition-aligned `SortSource -> PhysicalWindowOperator`, and spilled `HashJoin` 16-way striped probe + concurrent partition-pair drain |
| **5.4b** | Radix-Partitioned Parallel Finalize, DAG Pipeline Scheduler & Fair Multi-Query Pool | E3-b | `[x]` Done | [Spec](2026-12-05-p5-4b-radix-finalize-dag-scheduler-fair-pool-design.md) / [Plan](../plans/2026-12-05-p5-4b-radix-finalize-dag-scheduler-fair-pool.md) | Added DRR fair `ParallelExecutor` (`NextFairKey`/`SubmitAsync`), prefix-free `ComputeMidpointKey` + `DynamicRangeQueue` work-stealing for `SeqScan`/`IndexScan`, Radix-partitioned parallel finalize (`CombineAndFinalizeParallel`) for `HashAggSink`, `HashJoinBuildSink` (16-partition SwissTable build & probe + RF merge), and zero-copy `SortSink` (parallel MSD Radix Sort with byte-1 skew sub-splitting), lock-free per-branch `UnionState` + coordinator-driven deadlock-free `PipelineExecutor` DAG scheduler (star-join AQE-1 scoping + snowflake RF edges + CTE/UNION concurrency), and Yield-on-Full bounded `ParallelGatherState` for `PullNextChunk()` streaming portals (0 parked pool threads) |
| **5.5a** | Chunk-Backed Zero-Copy `QueryResultSink`, Dynamic Memory Arbitration & Disk Window | E5-b | `[x]` Done | [Spec](2026-12-06-p5-5a-chunk-result-dynamic-memory-disk-window-design.md) / [Plan](../plans/2026-12-06-p5-5a-chunk-result-dynamic-memory-disk-window.md) | Converted `QueryResultSink` & suspended `Portal`s to memory-tracked coalesced `DataChunk`s streaming directly to PG Wire (`AppendDataChunkRows`) with zero-spike `TransferBytesTo` and immediate EOF release; added wait-free split-counter cooperative `MemoryManager` arbitration (`ComputeArbitratedBudget` clamped to `[min(W, 64 KiB), W]`, `EffectiveWorkMemBytes`) across blocking operators; replaced `PhysicalWindowOperator` full-partition reload with byte-and-row-bounded paged spill (`min = 1` row), single-representation LRU `WindowPageCache`, `O(P)` crossing-peer & mixed-NULL/`NaN` fence index, `MinMaxState::dynamic_bytes`, and shared-budget `PageSegmentTree` |
| **5.5b** | Range/AsOf Join, Advanced Runtime Filters & Fine-Grained CPU/I/O/Wait Profiling | — | `[x]` Done | [Spec](2026-12-06-p5-5b-range-asof-join-rf-profiling-design.md) / [Plan](../plans/2026-12-06-p5-5b-range-asof-join-rf-profiling.md) | Added `PhysicalRangeJoin` (sorted single-inequality + flat Max-Hi Segment Tree interval join, equi+band lowering, PG `FLOAT8 NaN` total order, bounded multi-block spill & parallel probe), `PhysicalAsOfJoin` (PG `LATERAL ... LIMIT 1` decorrelation guard, zero-sort PK/index scan elimination & $O(1)$-RAM streaming two-pointer merge), exact `IN`-list (`<= 128`) / dense integer bitset (`span <= 4096`) / multi-column composite RFs with PK/UNIQUE `MultiGet` point-lookup tightening & downward-only transitive pushdown across joins/aggregates/windows + AQE-3 DAG guard, and zero-overhead `ScopedRocksPerfGuard` + `EXPLAIN (ANALYZE, BUFFERS)` (`cpu`/`io`/`lock`, RocksDB BlockCache/`MultiGet`, spill `ratio=`) |
