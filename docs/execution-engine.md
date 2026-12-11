# RockSQL Execution Engine

RockSQL executes physical plans on a push-based, vectorized, morsel-parallel execution engine (`rocksql_runtime` + `rocksql_execution`) designed for both low-latency OLTP point queries and memory-bounded, spill-capable analytical workloads. Every execution path—from single-row `PointExecutor` lookups to multi-pipeline parallel DAGs—runs under one unified memory pool (`RootMemoryPool`), one temporary-spill engine (`SpillEngine`), one cooperative MLFQ scheduler (`CooperativeScheduler`), and strict compile-firewall isolation from `parser/`, `binder/`, `optimizer/`, `server/`, and RocksDB internals.

See also: [System Architecture](architecture.md), [Query Optimizer](query-optimizer.md), [Columnar Engine](columnar-engine.md), [HTAP Governance and Scheduling](htap-governance-and-scheduling.md), [Transactions and Concurrency](transactions-and-concurrency.md).

---

## Vectorized Runtime Primitives (`src/runtime/`)

### `DataChunk`, `Vector`, `SelectionVector`, and `StringHeap`

| Primitive | Source File | Design & Invariants |
| :--- | :--- | :--- |
| **`DataChunk`** | `src/runtime/data_chunk.{hpp,cpp}` | Horizontal batch of typed columnar `Vector`s up to `kStandardVectorSize = 1024` rows (`src/runtime/validity_mask.hpp`). Supports zero-column chunks (`column_count() == 0`) after column pruning (`SELECT 1 FROM t`), zero-copy `Reference()` / `Slice()`, and `DetachSharedBuffers()` before crossing parallel thread boundaries. |
| **`Vector`** | `src/runtime/vector.{hpp,cpp}` | Three physical layouts: `FLAT` (contiguous typed array + `ValidityMask` + `StringHeap`), `CONSTANT` (single broadcast scalar at physical index `0`), and `DICTIONARY` (zero-copy `SelectionVector` indirection over a shared `VectorBuffer`, composing chained `Slice()` calls into $O(1)$ single-level lookup). Backing `VectorBuffer` is `std::shared_ptr`-managed with Copy-on-Write protection (`use_count() > 1`) on `Reset()`, supports zero-copy same-scale widening `NUMERIC` aliasing (`ReferenceReinterpretingNumericPrecision`), and provides inline `Vector::IsNull()`. Nested `ARRAY` uses flat `ListEntry{offset, length}` + flat `list_child`; `STRUCT` uses flat `struct_children`. |
| **`UnifiedVectorFormat`** | `src/runtime/vector.hpp` | Zero-branch read-only view unifying `FLAT`, `CONSTANT`, and `DICTIONARY` into `(const uint32_t* sel, const void* data, const ValidityMask* validity, bool all_valid)`. Uses static `kIdentitySel` / `kZeroSel` tables for `<= 1024`-row batches with zero heap allocations. |
| **`SelectionVector`** | `src/runtime/vector.hpp` | `std::vector<uint32_t>` mapping logical row positions `[0..count)` to physical buffer slots; empty vector acts as identity. |
| **`StringHeap`** | `src/runtime/vector.{hpp,cpp}` | Binary-safe chunked arena (`kSmallBlockSize = 256` to `kDefaultBlockSize = 4096` bytes, plus dedicated `large_blocks_`) guaranteeing pointer-stable `std::string_view` storage for `TEXT`, `BYTEA`, and `JSONB` payloads for the lifetime of a `VectorBuffer`. |

### `RowLayout`, `CompactStringSlot`, and `TupleDataCollection` (`src/runtime/tuple_data_collection.{hpp,cpp}`)

Blocking operators (`Sort`, `HashJoin`, `HashAgg`, `Distinct`, `SetOp`, `RangeJoin`, `CTE`, `NestedLoopJoin`) pack tuples into a cache-friendly, block-allocated compact row store instead of boxing `std::vector<Value>`:

```
  RowLayout Fixed Tuple (padded to 8-byte multiple, min 8B):
  ┌──────────────────────────┬──────────┬──────────┬───────────────────────┐
  │ null_bitmap: (N+7)/8 B   │ col_0    │ col_1    │ varlen col (16B slot) │
  └──────────────────────────┴──────────┴──────────┴───────────┬───────────┘
                                                               │
  CompactStringSlot (16 bytes):                                ▼
    len <= 12:  [ uint32 len ][ up to 12 inline bytes (zero-padded tail)   ]
    len >  12:  [ uint32 len ][ 4B inline prefix ][ 8B HeapBlock const char* ]
```

- **Strict-aliasing & cross-type parity**: Every multi-byte read/write uses `std::memcpy`. `RowLayout` provides PostgreSQL-exact total ordering (`CompareColumn`, `CompareNonNullCells`, `CompareRows`, `CompareVectorsToCompactRow`, `CompareVectorColumns`, hoisted `EqualCompactRowRangeToUnified`) and canonical 64-bit hashing (`HashInit64`/`HashCombine64`/`HashFinalize64` SplitMix64-avalanched mixing for fixed-width columns and `XXH3` `HashRawBytes64` for varlen bytes, with fused single-pass `HashVectorTupleBatch`/`HashVectorTupleBatchUnified` and single-source-of-truth `HashSingleFixedValue<T>`) across all 17 `TypeId`s (`src/runtime/type_traits.hpp`).
- **`TupleDataCollection`**: Stores fixed-width rows in power-of-two-aligned `DataBlock`s (`rows_per_block_ = std::bit_floor(raw_rows)`, shrunk `block_bytes_ = rows_per_block_ * row_width_` with zero wasted tail bytes) and out-of-line payloads in 64 KiB pointer-stable `HeapBlock`s (plus `large_heap_blocks_` for values `> 64 KiB`). Supports branchless inline shift/mask $O(1)$ `RowPtr(row_id)`, `NextDataBlockGrowthBytes()`, hoisted `AppendRowFromUnified`, rollback-safe column-major `AppendChunk`/`TryAppendChunk`, direct chunk gather, exact `OperatorMemoryPool` byte accounting, 24-byte `SortKeyEntry{uint8_t prefix[16], uint64_t row_id}` prefix encoding (`EncodeSortPrefix16`), and binary-safe spill serialization.
- **`RowBuffer`**: Non-copyable, non-movable standalone single-row container backed by `std::vector<char>` (explicitly avoiding `std::string` SSO pointer invalidation) used by external K-way merge cursors and bounded TopN heaps.

### 16-Way SIMD `SwissTable` (`src/runtime/hash_table.hpp`)

Shared across `HashJoin`, `HashAgg`, `Distinct`, `SetOp`, `RecursiveCTE`, and `Window`, `SwissTable` is a power-of-two append-only open-addressing hash table governed by `OperatorMemoryPool`:

```
  salts_ [capacity + 16 bytes]:
  ┌────────┬────────┬────────┬───...───┬────────┬───────────────────────────┐
  │  0x00  │ 0x80|H2│ 0x80|H2│         │ 0x80|H2│ Mirror of salts_[0..15]   │
  └────────┴────────┴────────┴───...───┴────────┴───────────────────────────┘
   empty    occupied (7-bit H2 fingerprint)       wrap-free 16B SIMD load

  slots_ [capacity * 16 bytes]:
  ┌─────────────────────────┬─────────────────────────┬───...───┐
  │ { uint64 hash, payload }│ { uint64 hash, payload }│         │
  └─────────────────────────┴─────────────────────────┴───...───┘
```

- **Hardware 16-way control probing**: Uses ARM64 NEON (`vceqq_u8` + `vshrn_n_u16` 4-bit nibble bitmask) or x86_64 SSE2 (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`), with a portable borrow-free dual-64-bit SWAR fallback (`SwissGroupPortable`).
- **Triangular probing**: Advances in 16-slot triangular steps (`jump += 16`, `group_pos = (group_pos + jump) & mask_`), visiting every disjoint 16-slot group once under max load factor `<= 0.70`.
- **Two-stage software prefetching, bounded pre-sizing, & zero-rehash iteration**: `PrefetchGroup(hash)` and `FindSingleHashCandidate(hash, &payload)` let `HashJoinState::ProbeKeysBatch` overlap `salts_`/`slots_` cache misses before prefetching `TupleDataCollection` rows; `ReserveBounded(expected_entries, max_bytes)` pre-sizes hash tables strictly within `work_mem / 4` to eliminate intermediate rehashes; `ForEachEntry` harvests `(hash, payload)` directly during parallel `HashAgg` combine without rehashing keys.

---

## Expression Evaluation & Vector Kernels (`src/execution/expr/`)

### Stateful `ExpressionExecutor` (`src/execution/expression_executor.{hpp,cpp}`)

`ExpressionExecutor` evaluates binder-free `PhysicalExpr` trees over `DataChunk`s into output `Vector`s (`Evaluate`/`EvaluateExpression`) or filtered `SelectionVector`s (`Select`):

- **Zero steady-state allocation & epoch-scoped DAG CSE**: Owns a persistent pimpl `ExpressionState` tree that reuses intermediate `Vector`s, `SelectionVector`s, `UnifiedVectorFormat`s, and compiled `LIKE`/`ILIKE`/Google `RE2` regex caches across chunks. Supports lazy multi-output and nested **DAG Common Subexpression Elimination (CSE)** via RAII `BatchScope` (`BeginBatch()`), matching pure unconditional subexpressions in strictly decreasing subtree-size order via `PhysicalExprEquals` while enforcing hard descent barriers at `CASE`, `COALESCE`, `BOOL`, `SUBQUERY`, and `FunctionVolatility::VOLATILE` nodes. Input-borrowed CSE slots (`borrowed_from_input`) release shared refs on `BatchScope` exit while privately computed slots stay resident for zero-allocation reuse across chunks. Because `ExpressionState` is mutable per-worker scratch, parallel workers construct private `ExpressionExecutor` instances bound to immutable `PhysicalExpr` trees.
- **Hoisted SIMD-friendly vector kernels (`src/execution/expr/vector_kernels.hpp`)**: Hoists `(TypeId, Op, Layout, AllValid)` dispatch outside inner row loops so `FLAT+FLAT`, `FLAT+CONST`, and `CONST+FLAT` execute contiguous `const T* __restrict` loops that Clang/GCC auto-vectorize cleanly for ARM64 NEON and x86_64 AVX2 while preserving 100% PostgreSQL semantics:
  - Checked integer overflow (`22003`) via bit-accumulated `uint8_t` flags, division/modulo by zero (`22012`), `INT_MIN / -1` (`22003`), `INT_MIN % -1 == 0`, and NULL-before-error (`NULL / 0 -> NULL`).
  - `FLOAT8` finite-to-infinite overflow (`22003`) and PostgreSQL total ordering (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`) guarded by an auto-vectorized `has_nan` scan.
  - Specialized kernel modules: batch-hoisted two's-complement `__int128` fixed-point `NUMERIC` arithmetic (`src/execution/expr/numeric_ops.cpp`: branchless `ADD`/`SUB` overflow checks, 3-tier exact-128-bit / 256-bit `MUL`, hoisted `DIV`/`MOD` with NULL-before-error), vectorized casts (`src/execution/expr/vector_cast.cpp`: zero-copy same-scale widening `NUMERIC` aliasing via `Vector::ReferenceReinterpretingNumericPrecision` and `diff == 0` narrowing fast path), binary JSONB navigation and containment (`src/execution/functions/jsonb_kernels.cpp`), `ARRAY`/`STRUCT` kernels (`src/execution/functions/array_kernels.cpp`), and composite multi-column Runtime Filter evaluation (`RuntimeFilterState::FilterChunkComposite`).
- **Memoized subquery execution (`src/execution/expr/subquery_executor.cpp`)**: Executes precompiled `PhysicalSubqueryExpr::compiled_plan` trees (`EXISTS`, `IN_SUBQUERY`, `SCALAR`, `ARRAY`) without ever invoking the planner at runtime. Globally uncorrelated subqueries execute once per statement and cache immutable `std::shared_ptr<const CachedSubqueryResult>` entries inside `ExecContext::state.subquery_cache->uncorrelated_results` (guarded by `mu` and tracked in `NON_SPILLABLE` memory with `53200` backpressure). Correlated subqueries evaluate row-by-row while pushing outer tuples onto `ExecContext::state.outer_rows`.

---

## Zero-Pipeline `PointExecutor` (`src/execution/point_executor.{hpp,cpp}`)

For OLTP single-table primary-key or unique-index equality `SELECT`s compiled by `PointPlanner` (see [Query Optimizer](query-optimizer.md)), `ExecutePointSelect(plan, txn, exec_ctx, &out_row)` bypasses `PipelineBuilder`, `PipelineDriver`, `QueryMemoryPool`, and `DataChunk` construction completely:

1. Checks `exec_ctx.CheckCancelled()`, validates MVCC table snapshot compatibility (`40001`), and evaluates `LIMIT`/`OFFSET` bounds (`22003`).
2. Evaluates key expressions into a canonical MemComparable key and issues a direct `Transaction::Get()` lookup (following secondary-index-to-PK indirection when non-covering).
3. Decodes strictly the projected columns via `DecodeTableRow()`, evaluates any optional residual filter and output projections, and writes the single row directly into `*out_row` (or straight into `PgWireBatchSink` on the fused wire path; see [Server and Wire Protocol](server-and-wire-protocol.md)).

---

## Push Pipeline, DAG Scheduler, and `ParallelGather`

```
                           PipelineExecutor (DAG)
                     ┌──────────────┴──────────────┐
                     ▼                             ▼
           [Dependency Stage 0]          [Dependency Stage 1]
          HashJoinBuild (Dim A)         HashJoinBuild (Dim B)
                     └──────────────┬──────────────┘
                                    ▼ (deps done; AQE-1 / AQE-2 / AQE-4 checked)
                              [Root Pipeline]
  ┌────────────────┐    ┌────────────────────────┐    ┌───────────────────────┐
  │ PhysicalSource │───▶│ PhysicalOperator[0..N] │───▶│ PhysicalSink /        │
  │ (Morsel / Scan)│    │ (Filter/Probe/Proj/Lim)│    │ PullNextChunk Gather  │
  └────────────────┘    └────────────────────────┘    └───────────────────────┘
        ▲                         ▲                              ▲
        └─────────────── PipelineDriver (Iterative) ─────────────┘
```

### Core Pipeline Machinery

- **`Pipeline` (`src/execution/pipeline.{hpp,cpp}`)**: Drives one linear stage `Source -> [Op...] -> Sink`. Skips 0-row filtered batches cleanly (`NEED_MORE_INPUT` with `output->size() == 0`), loops fan-out operators (`HAVE_MORE_OUTPUT`), and halts upstream pulls immediately on `OperatorResult::FINISHED` (`LIMIT`) or `SinkResult::FINISHED`. When a source declares `PreferredBatchCapacity() <= 16` (point lookups, small `VALUES`, unfiltered small `LIMIT`) and every operator reports `IsNonExpanding() == true`, sequential `DataChunk`s allocate only that small capacity instead of 1024 slots.
- **`PipelineBuilder` (`src/execution/pipeline_builder*.cpp`)**: Lowers a `PhysicalPlanNode` tree into a `PipelineExecutor` DAG with explicit `StageMeta{deps, must_run_serial, is_hash_join_build}`, splitting at pipeline breakers (`HashJoin`, `HashAgg`, `Sort`, `TopN`, `PartitionedTopN`, `Distinct`, `CTE`, `RangeJoin`, `SetOp`) and attaching stage-boundary AQE guards.
- **`PipelineDriver` (`src/execution/pipeline_driver.{hpp,cpp}`)**: Single iterative push/pull/drain state machine unifying sequential `Execute()`, streaming `PullNextChunk()`, parallel worker loops, concurrent drain workers (`DrainOpSourceAdapter`), coordinator drains, and `ParallelGather` workers:
  - Performs reverse-order `Reset()` (`op_chunks_[N-1]` down to `op_chunks_[k]`) so zero-copy downstream `Reference()` handles drop `VectorBuffer::use_count()` to `1` before refilling.
  - Accumulates lock-free `LocalTelemetry` per worker and flushes once via `PipelineTelemetryTable::AddStatsBatch()`.
  - Checks `exec_ctx_->CheckCancelled()` and amortized `QueryExecutionBudget::OnBatchCheckpoint()` before every source/operator/drain step.
- **`ParallelSinkBase<Derived, SinkKind>` (`src/execution/operator_base.hpp`)**: CRTP base for all parallel-capable sinks (`QUERY_RESULT`, `HASH_AGG`, `DISTINCT`, `TOP_N`, `UNION`, `SORT`, `HASH_JOIN_BUILD`, `CTE_MATERIALIZE`). Performs $O(1)$ tag-checked worker downcasting with **zero C++ RTTI (`dynamic_cast`)**, supporting both coordinator `CombineTypedWorkers()` and multi-threaded `CombineAndFinalizeTypedParallel()`.
- **`DagScheduler` (`src/execution/dag_scheduler.cpp`)**:
  - **Guardrail G1 fast path**: Single-stage plans, strict linear chains, single-worker sessions, or nested pool workers execute sequentially with zero mutex/CV/queue allocation.
  - **Concurrent DAG execution**: Dispatches independent non-serial stages (star-join dimension `HashJoinBuild`s, independent CTEs, `UNION ALL` branches) concurrently on `CooperativeScheduler` while dividing `worker_budget_override_` across active sibling branches and keeping `must_run_serial` stages (DML, row locking, recursive/dependent/volatile/subquery stages, uncommitted writes) exclusive on the coordinator.
- **`ParallelGather` (`src/execution/parallel_gather.cpp`)**: Powers streaming `PullNextChunk()` for Extended Query `Portal`s and `LIMIT` cursors without pinning `CooperativeScheduler` threads:

```
  Worker 0..W-1 (PipelineDriver, WORKER_LOCAL_ONLY)
     │ NextChunkSwap() burst (<= kGatherBurstChunks = 2, DetachSharedBuffers)
     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ ready_queue (capacity = 4, high_water = 4, low_water = 2)           │
  │  • size >= high_water ─▶ paused_for_backpressure = true, YIELD      │
  │  • Consumer pops below low_water ─▶ re-submit paused worker slots   │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
            Coordinator PullNextChunk() ──▶ Post-Parallel Drain (if any)
```

Suspended portals hold **0 scheduler threads** while keeping ring buffer memory accounted through `OperatorMemoryPool`.

---

## Major Physical Operators Deep Dive (`src/execution/operators/`)

### Scan Operators: `SeqScan`, `IndexScan`, `MultiIndexScan`, and `BKA-INLJ`

- **`SeqScan` (`seq_scan.cpp`, `row_store_scan_session.cpp`)**: Format-agnostic coordinator over `TableScanSession` selecting `ColumnarScanSession` (`COLUMNAR_PAX` with transparent fallback to row store) or `RowStoreScanSession` (`ROW_ROCKSDB`). Extracts single-column `PushedColumnPredicate`s (`EQ`/`NE`/`LT`/`LE`/`GT`/`GE`/`BETWEEN`/`IN_LIST`/`IS_NULL`/`IS_NOT_NULL`) and `PushedRuntimeFilter`s (narrowing leading-PK scan ranges in RocksDB and pruning RowGroups via ZoneMaps in PAX). Uses adaptive soft `RawRowArena` limits under tight pool headroom (`<= 4 MiB` remaining).
- **`IndexScan` (`index_scan.cpp`)**: Executes single-range and multi-range PK or secondary index scans (`FORWARD`/`BACKWARD`, unique `0x00`/`0x01` NULL-partition ordering, covering projection, batched `Transaction::MultiGet` base-table fetches). Tightens range bounds from Min/Max Runtime Filters inside `EnsureBoundsEvaluated()`.
- **`MultiIndexScan` (`multi_index_scan.cpp`)**: Evaluates `BITMAP_OR` and `BITMAP_AND` across secondary index branches, merges deduplicated PKs in sorted order, fetches base rows via sorted `Transaction::MultiGet`, and falls back cleanly to `SeqScan` if the PK set overflows `work_mem`.
- **`BKA-INLJ` (`index_nested_loop_join.cpp`)**: `IndexNestedLoopProbeOp` supports `INNER`, `LEFT`, `SEMI` (first-match short-circuit), and `ANTI` with vectorized per-chunk inner range evaluation. For single-range full-key PK or unique-index lookups, activates **Batched Key Access (`BKA-INLJ`)**: passes all outer keys in the chunk through **one** `PhysicalIndexScan::BatchPointLookup()` (deduplicated, sorted MVCC `MultiGet`) and preserves Runtime Filter pushdown via non-slicing `scan_detail::RunRuntimeFilterCascadeMask()`.

### Join Operators: `HashJoin`, `MergeJoin`, `RangeJoin`, and `AsOfJoin`

- **`HashJoin` (`hash_join_{build,probe,spill}.cpp`)**:
  - **In-memory path**: Builds either a single SIMD `SwissTable` or a 16-partition parallel radix `SwissTable` over `TupleDataCollection` (lazily pre-sized via `ReserveBounded` from build-side `estimated_rows` and exact parallel partition counts, with growth-gated + 256-row-stride `OperatorMemoryPool::ShouldSpill` checks backed by precomputed `RootMemoryPool::olap_soft_cap_`), deduplicating build keys for non-residual `SEMI`/`ANTI` joins to shrink hash-table footprint and eliminate unnecessary `work_mem` spills. Supports cost-driven `RIGHT_SEMI` and `RIGHT_ANTI` joins (building on the smaller left outer side, marking matched build rows atomically during probe with skew-chain short-circuiting, and emitting matched/unmatched build rows at finalize). `ProbeKeysBatch()` performs hoisted column-major NULL disqualification (preserving 3VL `MARK` semantics) followed by two-stage software-prefetched probing (`ProbeSemiAntiBatch`, `ProbeRightSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`, and streaming `INNER`/`LEFT`/`RIGHT`/`FULL` `ProbeBatch`).
  - **Grace-Hash spill path**: When build memory exceeds `work_mem`, partitions build rows and outer-join null-key build rows onto a single shared `SpillBackingFile` per worker via `PartitionedSpillWriter` (16 logical partitions + 1-partition `null_key_build_writer`, 1 OS fd total), transfers worker partitions to the coordinator in $O(16 \times W)$ zero-copy `SpillPartitionHandle::Append()` (zero decompress/recompress rewrite), multiplexes parallel probe partitions through a single thread-safe `SpillBackingFile` under 16-way striped locks, prunes provably empty pairs in `PrepareSpilledPairs()`, handles extreme skew via recursive single-fd re-partitioning (`depth < kMaxPartitionDepth`, `build_ht.Size() > 1`), and dispatches concurrent work-stealing `SpilledHashJoinDrainWorkerOp`s.
- **`MergeJoin` (`merge_join.cpp`)**: Streaming dual-cursor merge over two ordered child pipelines (`INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`) comparing keys zero-copy via `RowLayout::CompareVectorColumns`. Buffers duplicate right-side key groups in a `TupleDataCollection` that spills seamlessly to `SpillStream` on `work_mem` overflow.
- **`RangeJoin` (`range_join.cpp`)**: Supports `SINGLE_INEQ` and `INTERVAL` (`p >= b_lo AND p <= b_hi`) joins across all 6 join types. Sorts build rows by `(equi_keys ASC, build_lo ASC)` under PostgreSQL total order (preserving `FLOAT8 NaN`) and builds a flat array-backed **Max-Hi Segment Tree** ($O((N+M)\log M + K)$) with lock-free parallel probing. When build size exceeds `work_mem / 4`, falls back to frame-aligned out-of-core block spilling.
- **`AsOfJoin` (`asof_join.cpp`)**: Streaming $O(1)$-RAM dual-cursor merge holding at most one winning right row (`best_row_buf_`), preserving exact secondary `ORDER BY` tie-breaker winner semantics without boxing `Value`s.

### Aggregation, Sorting, and Top-N Operators

- **`HashAgg` (`hash_agg_{state,sink,combine,source}.cpp`)**: SIMD `SwissTable` + `TupleDataCollection` supporting `GROUPING SETS`/`ROLLUP`/`CUBE`, `FILTER (WHERE ...)`, and `agg(DISTINCT ...)`. Lazily pre-sizes `group_ht` via `ReserveBounded`, unpacks `key_fmts_` once per key view for unified `HashVectorTupleBatchUnified` / `EqualCompactRowRangeToUnified` / `AppendRowFromUnified`, gates `ShouldSpill` on exact `NextNewGroupGrowthBytes` + 256-group stride, and harvests worker hashes via zero-rehash `ForEachEntry` during parallel/serial combine. Shares one `ExpressionExecutor` (`unfiltered_arg_exec_` + `BeginBatch()`) across all unfiltered aggregate arguments for automatic DAG CSE while keeping `FILTER (WHERE ...)` aggregates isolated to passing rows. Uses branchless two's-complement `Int128` (`SumState`) and 256-bit `(Int128 hi, UInt128 lo)` (`AvgState`) batch kernels for `NUMERIC` alongside hoisted `INT4`/`INT8`/`FLOAT8` loops. Classifies aggregate state memory growth via 3-tier `AggDynamicGrowthKind` (`NONE`, `BOUNDED_PER_GROUP`, `UNBOUNDED_PER_ROW`) so fixed-width `MIN`/`MAX`/`ANY_VALUE` pay zero dynamic-byte overhead while variable-length `BOUNDED_PER_GROUP` states (`TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT`) reconcile signed batch `out_dynamic_bytes_delta` against `OperatorMemoryPool` (with deterministic post-chunk flush on large blobs), unlocking Stage-3 column-major `update_batch` and parallel `RunBatchCombines()` (`CombineAndFinalizeTypedParallel`) for `ANY_VALUE`, `MIN`, and `MAX` alongside `SUM`/`COUNT`/`AVG`, while keeping per-row hot-group spill for `UNBOUNDED_PER_ROW` (`STRING_AGG`/`ARRAY_AGG`) and Partition-Freeze overflow + per-group `DISTINCT` spill. On `work_mem` spill, each worker shares **one** `SpillBackingFile` across `sink_partitions` and `partial_agg_partitions` (`PartitionedSpillWriter`), flushes in parallel, and hands off partitions to the coordinator via $O(16 \times W)$ zero-copy `SpillPartitionHandle::Append()`, with single-fd recursive skew splits.
- **`StreamAgg` & `SortedDistinct` (`stream_agg.cpp`)**: $O(1)$-memory streaming aggregation and deduplication over presorted inputs using zero-copy `RowLayout::EqualCompactRowRangeToVectors` / `EqualCompactRowToChunk`, sharing `unfiltered_arg_exec_` DAG CSE across unfiltered aggregates and draining group-local single-fd `PartitionedSpillWriter` `DISTINCT` spill worklists on every group boundary.
- **`Distinct` & `SetOp` (`distinct.cpp`, `set_op.cpp`)**: `Distinct` runs parallel `SwissTable` deduplication with single-fd `PartitionedSpillWriter` overflow and zero-copy 16-slot `SpillPartitionHandle` combine; `SetOp` (`INTERSECT`/`EXCEPT` and `ALL` variants) shares one depth-0 `SpillBackingFile` across `left_partitions` and `right_partitions` with idempotent `FlushAllAndRecord` telemetry and single-fd recursive splits.
- **`Sort` (`sort.cpp`)**: Encodes 16-byte PostgreSQL-exact normalized prefixes (`RowLayout::EncodeSortPrefix16`) and runs stable MSD 8-bit Radix Sort (`SortTupleIdsRadix`) with exact tie-breaking. On `work_mem` overflow, flushes sorted runs into a single `SpillStream` (1 OS fd across arbitrary runs), compacts `> kMaxMergeFanIn (32)` runs in groups of 32, and merges via a streaming K-way min-heap breaking ties on `(run_id, seq_in_run)` to match `std::stable_sort`.
- **`TopN` (`topn.cpp`)**: Bounded max-heap holding `K = offset + limit` compact `RowBuffer`s with zero-allocation `CompareVectorsToCompactRow` fast-reject and arrival-`seq` stability. On mid-stream `work_mem` overflow, flushes the sorted heap as `SortRun 0`, frees all heap memory, and delegates remaining rows to `SortSink` (`run_id >= 1`) with zero 2x peak memory spike.
- **`PartitionedTopN` (`partitioned_topn.cpp`)**: Executes `ROW_NUMBER`, `RANK`, and `DENSE_RANK` (`rank <= K`) in two modes: (1) hash-partitioned $O(N \log K)$ with exact `RANK` tie-group eviction and seamless `SortRun 0` spill handoff; (2) `input_presorted = true` $O(1)$-RAM streaming mode over presorted `(partition_by, order_by)` streams.

### Window Functions, CTEs, and Halloween-Safe DML

- **`Window` (`window.cpp`, `window_frame.cpp`, `window_internal.hpp`)**: Supports partition-aligned parallel execution, `ROWS`/`GROUPS`/`RANGE` frames, and `EXCLUDE`. Classifies aggregate window functions into `WHOLE_PARTITION` ($O(N)$), `MONOTONIC_PREFIX` ($O(N)$), or `SLIDING_FRAME`. `WindowPartitionStore` stores pages in memory and transitions zero-double-bill to `SpillEngine` `SpillBlockHandle`s when spilling; **`WindowPageSegmentTree`** (`kSlidingMaxPageRows = 256`) evaluates sliding frames in $O(\log P)$ page summaries across spilled partitions.
- **`CTE` & `RecursiveCTE` (`cte.cpp`, `cte_subquery_operators.hpp`)**: `CteMaterializeState` buffers into `TupleDataCollection` and spills seamlessly to a shared `SpillStream`; multiple `CteScanSource` readers open independent positional-`pread()` readers strictly after `Finalize()`. `RECURSIVE_UNION` iterates `WorkingTableState` (`UNION` deduplicates via `SwissTable` and spills across iterations using separate single-fd `SpillBackingFile`s for persistent `seen_partitions_` via non-consuming `NewPartitionReader` vs. per-iteration unlinked `cand_partitions_`; `UNION ALL` streams directly).
- **Unified Single-FD Spill I/O (`src/common/io/spill_engine.{hpp,cpp}`)**: `OpenUniqueSpillFile` avoids steady-state `stat()` calls by attempting `::open()` directly and falling back to `create_directories` strictly on `ENOENT`. Both `SpillStream` and `SpillBackingFile` frame the 9-byte block header inline (`EncodePreframedBlock`) to issue **one** `::pwrite()` per block with persistent `comp_buf_` reuse (`ShrinkToFit` after oversized frames). All six partitioned spill operators (`HashAgg`, `HashJoin`, `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg`) share `SpillBackingFile` + `PartitionedSpillWriter` (`16 KiB`/slot staging with per-slot idempotent `FlushPartitionAndRecord`) + `SpillPartitionHandle` (extent-indexed single-`pread` reads and $O(1)$ zero-copy segment combine), eliminating per-partition file proliferation and parallel combine re-compression.
- **DML & Halloween Protection (`insert.cpp`, `update.cpp`, `delete.cpp`, `update_plan_buffer.cpp`, `dml_target_pk_set.cpp`)**: Enforces `CHECK`, `NOT NULL`, `UNIQUE`, `FK` cascades (`FkEnforcer`), secondary index maintenance, `READ COMMITTED` EPQ recheck (`epq_helpers.hpp`), and `RETURNING`:
  - **`UpdatePlanBuffer`** (PIMPL on `PhysicalUpdate`): Protects PK- and UNIQUE-shifting updates against the Halloween problem and intra-statement key collisions (`UPDATE t SET id = id + 1`). Stages `RowMutationPlan`s, vacated keys, and target keys in memory up to `txn_buffer_spill_bytes`, spills overflow runs to `<data_dir>/tmp/upd_<txn_id>_*.spill`, enforces `txn_max_write_bytes` (`53400`), runs linear K-way intra-statement duplicate detection (`23505`), and stages `FROM ... RETURNING` columns before applying mutations.
  - **`DmlTargetPkSet`** (PIMPL): Spillable hash set backed by `SortedSpillFile` enforcing PostgreSQL's "update/delete each target row at most once" semantics for multi-table `UPDATE ... FROM` and `DELETE ... USING`.

---

## Morsel-Driven Parallelism (`src/execution/range_split_utils.{hpp,cpp}`)

RockSQL eliminates static scan skew across `CooperativeScheduler` workers via three morsel mechanisms:

1. **Row-Store Mode A (`DynamicRangeQueue`)**:
   - Registers the narrowed SSI `SIREAD` range **once** on the coordinator; workers scan lock-free via `Transaction::ScanRangeNoSsi`.
   - Requests `target_morsels = 4 * W` byte-weighted SST boundaries via `StorageAccess::CollectTableSplitKeys(read_sid, target_morsels)` clipped to `(narrowed_start_, narrowed_end_)`.
   - **Single-SST Mode A**: When fewer than `W - 1` SST splits exist (e.g., memtable or single-SST table) and `estimated_rows >= max(min_parallel_rows, 8192)`, probes exact `first_key`/`last_key` (`ProbeRangeFirstLastKeys`) and synthesizes balanced interior splits via `BuildBalancedInteriorSplitKeys` + prefix-free `ComputeMidpointKey(lo, hi)` (guaranteeing every proper prefix of `mid` is already a proper prefix of `lo` or `hi` so `TxnIterator`'s `iterate_upper_bound` invariant never drops adjacent keys).
   - **Victim-owned midpoint work stealing**: At clean chunk boundaries once `rows_in_range >= kMinRowsBeforeSteal (2048)`, `MaybeSplitActive()` checks relaxed steal requests or queue starvation (`pending_count < effective_workers`), splits `[next_key, local_end)` via `ComputeMidpointKey`, shrinks `local_end` in place, and enqueues `{mid, old_end}` (up to `kMaxDynamicSplitsPerWorker = 8` splits per worker). With `allow_wait = false` (Yield-on-Full `ParallelGather`), exhausted workers exit immediately without blocking on a condition variable.
   - **Mode B fallback**: Falls back to a shared mutex-protected iterator feeding parallel decode/operator workers on unsplittable or tiny ranges.
2. **Columnar RowGroup Morsels (`ColumnarScanSession`)**: Dispatches immutable PAX RowGroups plus the merged MVCC DeltaStore slice as dynamic work-stealing morsels (see [Columnar Engine](columnar-engine.md)).
3. **Materialized & Partition-Aligned Morsels**: `SortSource`, `CteScanSource`, `HashAggSource`, and `DistinctSource` slice materialized row ranges across workers; `SortSource` directly feeding `Window` snaps worker boundaries strictly to complete `PARTITION BY` groups (`SupportsPartitionAlignedParallel`).

---

## Runtime Filters (`src/execution/runtime_filter.{hpp,cpp}`)

`HashJoinBuildSink` builds single-column or multi-column composite `RuntimeFilterState`s and publishes them atomically before the Probe pipeline starts:

- **`IsAlwaysFalse()` zero-seek short-circuit**: If the build side has `0` rows or every build row had a disqualified NULL join key, probe scans short-circuit immediately with 0 RocksDB seeks / 0 RowGroup reads.
- **Four-tier filter hierarchy & vectorized in-place `FilterChunk`** (governed by `OperatorMemoryPool::TryReserve`, degrading gracefully without OOM; `FilterChunk` / `FilterChunkComposite` compact `in_sel == out_sel` in-place with zero per-mini-block `SelectionVector` heap allocations and hoisted `UnifiedVectorFormat`/`TypeId` dispatch):
  1. **Dense integer bitset**: Zero-hash, 0%-FP branchless $O(1)$ bitset (using UB-free sign-bit-flipped `uint64_t` range checks across `INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`), built both for small exact sets (`span <= kMaxDenseBitsetSpan (4096)`) and for larger serial or parallel in-memory builds (`span <= kMaxLargeDenseBitsetSpan (2'097'151)`, `<= 256 KiB` via `TryBuildDenseBitsetFromCollections`).
  2. **Exact `IN`-list**: Zero-false-positive exact key set when distinct build keys `<= kMaxExactRfKeys (128)` (releases redundant Bloom filter on finalization).
  3. **Exact Min/Max bounds**: Canonical PostgreSQL total order (`CompareNonNullPgValues`, disabled on `FLOAT8 NaN` or `JSONB`). Tightens `PhysicalIndexScan` bounds, narrows leading-PK `RowStoreScanSession` ranges, and prunes PAX RowGroups via ZoneMaps.
  4. **64-byte cache-line-aligned `BlockedBloomFilter`**: 4 bit probes per canonical 64-bit hash (`~12 bits/key`, default cap `256 KiB`), evaluated via L1-tiled (`1024`-row) Stage-A `RowLayout::HashSingleFixedValue<T>` + Stage-B software-prefetched `PrefetchBlock` probing, and disabled automatically on bit saturation (`inserted_count > bit_count / 2`) while keeping Min/Max active. Parallel worker states merge via `MergeFrom()`, releasing per-partition Bloom RAM before attempting large dense bitset upgrade.

---

## Stage-Boundary Adaptive Query Execution (AQE)

Because multi-stage pipelines materialize exact intermediate cardinalities before downstream stages start, RockSQL applies deterministic, side-effect-safe runtime adaptations at stage boundaries (controlled by `enable_aqe = on` and reported in `EXPLAIN ANALYZE`):

| AQE Action (`EXPLAIN ANALYZE` tag) | Implementation | Trigger & Safety Gate |
| :--- | :--- | :--- |
| **Empty-Build Short-Circuit** (`empty-build-skip`) | `Pipeline::EmptyBuildGuard`, `src/execution/aqe_safety_gates.{hpp,cpp}` | When an `INNER`/`SEMI` `HashJoinBuild` finalizes with `0` valid hash keys and `IsSubtreeSafeForEmptyBuildSkip()` verifies the probe subtree has no DML, locking, SSI `SIREAD` omission, post-snapshot indexes, or volatile/faulting expressions (`PhysicalExprIsPureAndFaultFree`), skips scanning the probe source and jumps straight to post-EOF draining / `Finalize()`. |
| **Adaptive INLJ → HashJoin** (`inlj-to-hashjoin`) | `AdaptiveInljProbeOp` (`src/execution/operators/adaptive_join.cpp`) | When `IsAdaptiveInljEligible()` holds on a materialized-outer INLJ and actual materialized outer rows satisfy `actual_outer >= 256` (`kAqeInljMinRows`), `actual_outer >= 4.0 * estimated_outer`, and `hj_cost < inlj_cost * 0.80` (`kAqeInljCostSavingsRatio`), switches in-place to an inner-build streaming `HashJoin` with full `work_mem` spill support. Uses exact full-key PK / unique-index `is_unique_point` detection and the 3-regime LSM INLJ cost model (`inlj_range_probe_setup_cost`) so composite-PK prefix probes are accurately priced as range seeks rather than 1-row unique point lookups. |
| **Runtime DOP Sizing** (`dop-adjusted`) | `Pipeline::Execute()`, `PhysicalSource::ActualMaterializedRows()` | Before dispatching parallel workers on materialized stages (`HashAgg`, `Sort`, `Distinct`, `CTE`, `Union`) or small scan ranges, inspects exact materialized row counts / `GlobalSourceState::EffectiveWorkers()` and down-scales DOP (down to `1`, triggering zero-allocation sequential fallback under Guardrails G1/G2). |

---

## Cooperative Cancellation & Workload Governance

Long-running scans, joins, sorts, window frames, spills, and DML loops check cancellation cooperatively without unsafe signal handlers:

- **`ExecContext::CheckCancelled()`**: Delegates to `SessionActivity::CheckCancelled()`, performing **lock-free atomic loads only** (zero syscalls when `statement_timeout == 0`). Returns `57014` (`QUERY_CANCELED`) on `CancelRequest` / `statement_timeout` or `57P01` (`ADMIN_SHUTDOWN`) on server shutdown / `pg_terminate_backend`.
- **Bounded check stride**: Polled before every `PipelineDriver` step and inside inner operator/spill loops every `1024`–`4096` rows (`kCancelCheckStride`), triggering deterministic `Close()`, iterator release, `.spill` file unlinking, and `OperatorMemoryPool` release.
- **MLFQ cooperative yielding**: `PipelineDriver` and `StatsAnalyzer` invoke `QueryExecutionBudget::OnBatchCheckpoint()` at amortized intervals so demoted `L1_INTERACTIVE` / `L2_OLAP` queries yield CPU slices cleanly to waiting `L0_OLTP` queries (see [HTAP Governance and Scheduling](htap-governance-and-scheduling.md)).

---

## Source File Reference

| Subsystem | Source Files |
| :--- | :--- |
| **Vectorized Runtime** | `src/runtime/data_chunk.{hpp,cpp}`, `src/runtime/vector.{hpp,cpp}`, `src/runtime/validity_mask.hpp`, `src/runtime/type_traits.hpp`, `src/runtime/tuple_data_collection.{hpp,cpp}`, `src/runtime/hash_table.hpp` |
| **Expressions & Kernels** | `src/execution/expression_executor.{hpp,cpp}`, `src/execution/expr/vector_kernels.hpp`, `src/execution/expr/{numeric_ops,vector_cast,subquery_executor}.cpp`, `src/execution/functions/{builtin,aggregate,array,datetime,jsonb,math,pg_catalog,sequence,string,table}_kernels.cpp` |
| **Pipelines, DAG & Gather** | `src/execution/operator_base.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_driver.{hpp,cpp}`, `src/execution/dag_scheduler.cpp`, `src/execution/parallel_gather.cpp`, `src/execution/pipeline_builder*.cpp`, `src/execution/point_executor.{hpp,cpp}` |
| **Scan & Morsel Parallelism** | `src/execution/operators/{seq_scan,index_scan,multi_index_scan,virtual_scan,values}.cpp`, `src/execution/row_store_scan_session.{hpp,cpp}`, `src/execution/range_split_utils.{hpp,cpp}` |
| **Join Operators** | `src/execution/operators/hash_join_{build,probe,spill}.cpp`, `src/execution/operators/{merge_join,index_nested_loop_join,nested_loop_join,range_join,asof_join,dependent_join,adaptive_join}.cpp` |
| **Agg, Sort, TopN, Window, CTE** | `src/execution/operators/hash_agg_{state,sink,combine,source}.cpp`, `src/execution/operators/{stream_agg,distinct,sort,topn,partitioned_topn,window,window_frame,cte,set_op,limit,filter,projection}.cpp` |
| **DML, Runtime Filters & AQE** | `src/execution/operators/{insert,update,delete,lock_rows,update_plan_buffer,dml_target_pk_set}.cpp`, `src/execution/fk_enforcer.{hpp,cpp}`, `src/execution/runtime_filter.{hpp,cpp}`, `src/execution/aqe_safety_gates.{hpp,cpp}`, `src/execution/exec_context.hpp` |
