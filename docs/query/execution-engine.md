# RockSQL Execution Engine

RockSQL executes physical plans on a push-based, vectorized, morsel-parallel execution engine (`rocksql_common` vector primitives + `rocksql_execution`) designed for both low-latency OLTP point queries and memory-bounded, spill-capable analytical workloads. Every execution path—from single-row `PointExecutor` lookups to multi-pipeline parallel DAGs—runs under one unified memory pool (`RootMemoryPool`), one temporary-spill engine (`SpillEngine`), one cooperative MLFQ scheduler (`CooperativeScheduler`), and strict compile-firewall isolation from `parser/`, `binder/`, `optimizer/`, `server/`, and RocksDB internals.

See also: [System Architecture](../architecture/overview.md), [Query Optimizer](./optimizer.md), [Native PAX Columnar Replicas](../indexes/columnar-pax.md), [Hierarchical Memory Governance](../runtime/memory-governance.md), [MVCC Transaction Engine](../storage/transactions.md), [Benchmarking](../development/benchmarking.md).

---

## Vectorized Runtime Primitives (`src/common/vector/`)

### `DataChunk`, `Vector`, `SelectionVector`, and `StringHeap`

| Primitive | Source File | Design & Invariants |
| :--- | :--- | :--- |
| **`DataChunk`** | `src/common/vector/data_chunk.{hpp,cpp}` | Horizontal batch of typed columnar `Vector`s up to `kStandardVectorSize = 1024` rows (`src/common/vector/validity_mask.hpp`). Supports zero-column chunks (`column_count() == 0`) after column pruning (`SELECT 1 FROM t`), zero-copy `Reference()` / `Slice()`, and `DetachSharedBuffers()` before crossing parallel thread boundaries. |
| **`Vector`** | `src/common/vector/vector.{hpp,cpp}` | Three physical layouts: `FLAT` (contiguous typed array + `ValidityMask` + `StringHeap`), `CONSTANT` (single broadcast scalar at physical index `0`), and `DICTIONARY` (zero-copy `SelectionVector` indirection over a shared `VectorBuffer`, composing chained `Slice()` calls into $O(1)$ single-level lookup). Backing `VectorBuffer` is `std::shared_ptr`-managed with Copy-on-Write protection (`use_count() > 1`) on `Reset()`, provides inline `Vector::IsNull()` in `vector.hpp`, exposes `GetStringHeapMutable()` (precondition: caller already detached for write via `GetData<std::string_view>()` or `DetachForWrite()`, avoiding per-row CoW checks in tight decode loops), and supports zero-copy same-scale widening `NUMERIC` aliasing (`ReferenceReinterpretingNumericPrecision`). Nested `ARRAY` uses flat `ListEntry{offset, length}` + flat `list_child`; `STRUCT` uses flat `struct_children`. |
| **`UnifiedVectorFormat`** | `src/common/vector/vector.hpp` | Zero-branch read-only view unifying `FLAT`, `CONSTANT`, and `DICTIONARY` into `(const uint32_t* sel, const void* data, const ValidityMask* validity, bool all_valid)`. Uses static `kIdentitySel` / `kZeroSel` tables for `<= 1024`-row batches with zero heap allocations (`owned_sel` allocated only when `count > kStandardVectorSize`). |
| **`SelectionVector`** | `src/common/vector/vector.hpp` | `std::vector<uint32_t>` mapping logical row positions `[0..count)` to physical buffer slots; empty vector acts as identity. |
| **`StringHeap`** | `src/common/vector/vector.{hpp,cpp}` | Binary-safe chunked arena guaranteeing pointer-stable `std::string_view` storage for `TEXT`, `BYTEA`, and `JSONB` payloads for the lifetime of a `VectorBuffer`. Blocks grow geometrically from `initial_block_size` (clamped `[kSmallBlockSize = 256, kDefaultBlockSize = 4096]`) up to `kMaxBlockSize = 65536` (`64 KiB`), with dedicated `large_blocks_` for payloads `> 64 KiB`. `AllocateBytes(size_t)` advances an `active_block_idx_` cursor across retained blocks before allocating a new block (`AddString()` layers directly on `AllocateBytes` + `std::memcpy`). `Reset()` frees `large_blocks_` and retains a prefix of standard blocks up to `kMaxRetainedBlockBytes = 256 KiB` (rewinding `used = 0` and `active_block_idx_ = 0`) for zero-churn steady-state batch reuse. |

### `RowLayout`, `CompactStringSlot`, and `TupleDataCollection` (`src/runtime/tuple_data_collection.{hpp,cpp}`, `src/runtime/tuple_data_internal.hpp`, `src/runtime/{row_layout,row_layout_codec}.cpp`)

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

- **Strict-aliasing & cross-type total order**: Every multi-byte read/write uses `std::memcpy`. `RowLayout` provides PostgreSQL-exact total ordering (`CompareColumn`, `CompareNonNullCells`, `CompareRows`, `CompareVectorsToCompactRow`, `CompareVectorColumns`, and hoisted `EqualCompactRowRangeToUnified`) across all **18 concrete SQL types** (`src/common/vector/type_traits.hpp`, noting `JSONPATH` is non-orderable/non-hashable).
- **Canonical 64-bit hashing (`src/common/base/hash_utils.hpp`, `src/runtime/tuple_data_collection.{hpp,cpp}`)**:
  - **Fixed-width SplitMix64 mixing vs. `XXH3` varlen**: Fixed-width scalar cells and `Int128`s mix inline through SplitMix64-avalanched primitives (`Avalanche64`, `HashInit64`, `HashCombine64`, `HashFinalize64`), eliminating per-scalar `XXH3` call overhead while preserving full 64-bit avalanche quality for both lower-bit `SwissTable` indexing and upper-bit `SpillPartitionOfHash` routing. Variable-length payloads (`TEXT`, `BYTEA`, `JSONB`), `UUID`, and persisted PAX/delete-map checksums continue to use SIMD `XXH3` (`HashRawBytes64` / `XXH3_64bits_withSeed`), folding the 64-bit digest into `HashCombine64`.
  - **Single-pass batch & single-key parity**: `HashVectorTupleBatch` / `HashVectorTupleBatchUnified` fuse single-column fixed-width `FLAT && all_valid` inputs into **one pass** over `data[0..count-1]` (precomputing `HashInit64(seed)` mixed with `kNonNullMixTag`, eliminating `sel[r]` indirection and cutting `out_hashes` passes from 3 to 1). `RowLayout::HashSingleFixedValue<TypeId T>(val, seed)` provides the single source of truth shared identically by `HashCompactRowRange`, `HashVectorTupleBatch`, and `RuntimeFilterState::FilterChunk`.
- **`TupleDataCollection` power-of-2 indexing & atomic chunk rollback**:
  - **Power-of-2 `DataBlock` math**: Constructor rounds `rows_per_block_ = std::bit_floor(block_bytes_ / row_width_)`, caches `rows_per_block_shift_ = countr_zero(rows_per_block_)` and `rows_per_block_mask_ = rows_per_block_ - 1`, and shrinks `block_bytes_ = rows_per_block_ * row_width_` so zero trailing bytes are wasted. Out-of-line payloads live in 64 KiB pointer-stable `HeapBlock`s (plus `large_heap_blocks_` for values `> 64 KiB`). `RowPtr(row_id)` is inline and branchless (`data_blocks_[row_id >> rows_per_block_shift_] + (row_id & rows_per_block_mask_) * row_width_`), and `NextDataBlockGrowthBytes()` predicts exact impending `DataBlock` allocation in $O(1)$.
  - **Column-major batch append & `TryAppendChunk` rollback**: `AppendChunk` and `TryAppendChunk` write column-major (hoisting `ToUnifiedFormat` and `TypeId` dispatch once per column across all rows, splitting cleanly across multiple blocks when `rows_per_block_ < chunk.size()`). `TryAppendChunk` snapshots `{data_blocks_.size(), heap_blocks_.size(), large_heap_blocks_.size(), prev_heap_used, tracked_bytes_, row_count_}` before reserving slots and leaves `row_count_` untouched until all columns succeed; on any mid-chunk `OUT_OF_MEMORY` (`53200`), it truncates newly pushed blocks, restores `heap_blocks_.back().used`, releases `tracked_bytes_ - prev_tracked` from `tracker_`, and restores `tracked_bytes_`. Also provides hoisted `AppendRowFromUnified`, direct chunk gather, 24-byte `SortKeyEntry{uint8_t prefix[16], uint64_t row_id}` prefix encoding (`EncodeSortPrefix16`), and binary-safe spill serialization.
- **`RowBuffer`**: Non-copyable, non-movable standalone single-row container backed by `std::vector<char>` (explicitly avoiding `std::string` SSO pointer invalidation) used by external K-way merge cursors and bounded TopN heaps.

### 16-Way SIMD `SwissTable` (`src/runtime/hash_table.hpp`)

Shared across `HashJoin`, `HashAgg`, `Distinct`, `SetOp`, `RecursiveCTE`, `StreamDistinct`, and `Window`, `LinearProbingHashTable` (`BasicLinearProbingHashTable<>`) is a power-of-two append-only SwissTable hash table governed by `OperatorMemoryPool`:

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

- **Hardware 16-way control probing & triangular stepping**: Uses ARM64 NEON (`vceqq_u8` + `vshrn_n_u16` 4-bit nibble bitmask) or x86_64 SSE2 (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`), with a portable borrow-free dual-64-bit SWAR fallback (`SwissGroupPortable`). Probes advance in 16-slot triangular steps (`jump += 16`, `group_pos = (group_pos + jump) & mask_`), visiting every disjoint 16-slot group once under max load factor `<= 0.70`.
- **Two-stage software prefetching**: `PrefetchGroup(hash)` and `FindSingleHashCandidate(hash, &payload)` let `HashJoinState::ProbeKeysBatch` and `HashAggSink` overlap `salts_`/`slots_` cache misses before prefetching `TupleDataCollection` rows.
- **Budget-bounded pre-sizing (`ReserveBounded`) & zero-rehash iteration (`ForEachEntry`)**:
  - `ReserveBounded(expected_entries, max_bytes)` pre-sizes an empty table (`capacity_ == 0`) to the power-of-two capacity needed for `expected_entries` at `0.70` load factor while strictly bounding `BytesForCapacity(cap) = 17 * cap + 16 <= max_bytes` (no-op if already allocated, `expected_entries == 0`, or even `kInitialCapacity` exceeds `max_bytes`). Wired into four hot sites—each capped to `EffectiveWorkMemBytes() / 4` (or `16 MiB` when `work_mem == 0`, further clamped to `MaxQueryMemoryBytes() / 4`) and guarded by `PlannedReserveBoundedBytes` + `ShouldSpill`:
    1. Parallel `HashAggSink::CombineAndFinalizeTypedParallel` (per-partition `max_input_refs`).
    2. Parallel `HashJoinBuildSink::CombineAndFinalizeTypedParallel` (`dedup_build_keys ? max_input_part_rows : part_row_total`).
    3. Lazy first-chunk `HashAggSink::Consume` (strictly *after* the ungrouped `!has_set_id_col && num_group_cols == 0` fast path, using optimizer `estimated_groups` capped `<= 65536` and propagated through `CreateWorkerSink()`).
    4. Lazy first-chunk `HashJoinBuildSink::Consume` (using build-side `hj.children[0]->estimated_rows` divided by worker count in `CreateWorkerSink()`, capped `<= 65536`).
  - `ForEachEntry(fn)` visits occupied `(slots_[i].hash, slots_[i].payload)` across `[0 .. capacity_)` (skipping `kEmptySalt` and the 16-byte mirror tail), allowing parallel and serial `HashAgg` combine to harvest stored `seed0` hashes with zero `RowPtr` lookups and zero `HashCompactRow` recomputation.

---

## Expression Evaluation & Vector Kernels (`src/execution/expr/`)

### Stateful `ExpressionExecutor` & Epoch-Scoped DAG CSE (`src/execution/expression_executor.{hpp,cpp}`)

`ExpressionExecutor` evaluates binder-free `PhysicalExpr` trees over `DataChunk`s into output `Vector`s (`Evaluate`/`EvaluateExpression`) or filtered `SelectionVector`s (`Select`) while owning a persistent pimpl `ExpressionState` tree that reuses intermediate `Vector`s, `SelectionVector`s, `UnifiedVectorFormat`s, and compiled `LIKE`/`ILIKE`/Google `RE2` regex caches across chunks with zero steady-state heap allocations. Because `ExpressionState` is mutable per-worker scratch, parallel workers construct private `ExpressionExecutor` instances bound to immutable `PhysicalExpr` trees.

- **`BatchScope` RAII lifecycle & non-nesting invariants**: `BeginBatch()` opens an epoch-scoped CSE batch (`++eval_epoch_`, clearing cached slot epochs on wraparound to `0`, and clearing `batch_chunk_`). The first evaluation inside a scope binds `batch_chunk_ = &chunk`; any subsequent call in the same scope passing a different `&chunk` returns `INTERNAL_ERROR`. Nesting `BeginBatch()`, moving/destroying the executor, or calling `AddExpression()` / `ClearExpressions()` while a `BatchScope` is active is forbidden (`assert(!in_batch_scope_)`). `Evaluate()`, `EvaluateExpression()`, and `Select()` open a local `BatchScope` only when `!in_batch_scope_`, so multi-expression callers share one epoch cleanly.
- **Eligibility & hard descent barriers**:
  - **Candidate non-leaf kinds**: `UNARY`, `BINARY`, `NULL_TEST`, `CAST`, `SCALAR_FUNC` (leaf nodes `COLUMN_REF`, `CONSTANT`, `PARAM`, `OUTER_COLUMN_REF` are already $O(1)$ zero-copy and never materialized into `CseSlot`s).
  - **Hard descent barriers**: CSE never descends into or deduplicates across `CASE`, `COALESCE`, `BOOL` (`AND`/`OR`/`NOT`), `SUBQUERY`, or any subtree containing a `FunctionVolatility::VOLATILE` scalar function (`random()`, `nextval()`, `clock_timestamp()`, `gen_random_uuid()`) or malformed null func/child pointer. As belt-and-suspenders, `EvalBool` (`args.size() > 1`), `EvalCase`, `EvalCoalesce`, and fused `SelectNode(AND)` also pass `cse = nullptr` recursively so short-circuit or sliced `working_chunk` arms can never evaluate or share CSE slots.
- **Strictly-decreasing `subtree_size` DAG construction (`RebuildCse()`)**: Lazily built on first evaluation (`cse_dirty_ == true`):
  1. Walks all eligible unconditional pure nodes across `states_[0..N-1]`, computing `subtree_size` and assigning each node a DFS span `[enter, exit)` with `active = true`.
  2. Groups structurally equivalent nodes via `PhysicalExprEquals` and processes equivalence classes in **strictly decreasing `subtree_size`**.
  3. For each class with `>= 2` active occurrences: allocates a `CseSlot`, moves canonical `occ[0]`'s child `ExpressionState` into `slot.state` while keeping `occ[0]`'s descendants **`active = true`** (enabling nested CSEs such as `a+b`, `(a+b)*2`, `(a+b)*2+1` and intra-expression duplicates `(a+b)*(a+b)`), and prunes duplicate occurrences `occ[1..K-1]` plus their `[enter, exit)` descendants (`active = false`, replacing them with lightweight `cse_slot_id` refs).
  4. Sets `has_pruned_state_ = !cse_slots_.empty()`. If incremental `AddExpression()` is called later while `has_pruned_state_ == true`, `RebuildCse()` clears `cse_slots_` and re-initializes `states_[i]` from scratch before building the updated DAG. When no subexpression repeats (`cse_slots_.empty()`), runtime overhead is zero.
- **Input-borrow safety & zero-CoW reuse**: Immediately after evaluating a `CseSlot` (strictly *before* any consumer calls `out->Reference(slot.value)`), `EvaluateNode` records `slot.borrowed_from_input = slot.value.HasSharedBuffer()`—detecting zero-copy aliases to upstream `chunk` buffers (such as widening `NUMERIC` casts) in $O(1)$. On `BatchScope::~BatchScope()`, only `borrowed_from_input` slots call `ReleaseSharedRef()`, while privately computed buffers remain resident across chunks. On non-empty chunks, `ExpressionExecutor::Evaluate()` calls `result->data(i).ReleaseSharedRef()` before `BeginBatch()` instead of eager `result->Reset()` CoW allocations.
- **Aggregate operator wiring & destruction order**: `HashAggSink` (`hash_agg_distinct_operators.hpp`, `hash_agg_sink.cpp`) and `PhysicalStreamAgg` (`stream_agg_distinct_operators.hpp`, `stream_agg.cpp`) each share a single `ExpressionExecutor unfiltered_arg_exec_`—declared strictly **after** `aggregates_` so it destructs before the `PhysicalExpr` trees it references—opening one `BeginBatch()` across all unfiltered aggregate arguments while keeping `FILTER (WHERE ...)` aggregates isolated in per-slot executors so excluded rows never fault.

### Vectorized Kernels, `NUMERIC` Arithmetic & Casts (`src/execution/expr/`)

- **Hoisted SIMD-friendly primitive kernels (`src/execution/expr/vector_kernels.hpp`)**: Hoists `(TypeId, Op, Layout, AllValid)` dispatch outside inner row loops so `FLAT+FLAT`, `FLAT+CONST`, and `CONST+FLAT` execute contiguous `const T* __restrict` loops that Clang/GCC auto-vectorize cleanly for ARM64 NEON and x86_64 AVX2 while preserving 100% PostgreSQL semantics:
  - Checked integer overflow (`22003`) via bit-accumulated `uint8_t` flags, division/modulo by zero (`22012`), `INT_MIN / -1` (`22003`), `INT_MIN % -1 == 0`, and NULL-before-error (`NULL / 0 -> NULL`).
  - `FLOAT8` finite-to-infinite overflow (`22003`) and PostgreSQL total ordering (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`) guarded by an auto-vectorized `has_nan` scan.
- **Batch-hoisted `NUMERIC` arithmetic (`src/execution/expr/numeric_ops.cpp`)**:
  - Replaces per-row `LogicalType`/`Status` dispatch with compact `NumericArithErr { OK, OVERFLOW, DIV_BY_ZERO }` and templated `EvalNumericArithLayoutLoop`. Normalizes `NUMERIC(0, 0) -> NUMERIC(18, 6)` and validates `LogicalType::IsValidNumericSpec` (plus scale compatibility) **once per batch** while preserving NULL-before-error on nullable batches, hoisting `lhs_p`/`rhs_p`/`out_p`, `out_limit = Pow10(out_p)`, `out_max_abs = out_limit - 1`, and `out_two_max_abs = 2 * out_max_abs` outside every row loop.
  - **Branchless two's-complement `ADD`/`SUB`**: Because `1 <= out_p <= 38`, `(2^127 - 1) + (10^38 - 1) < 2^128` never wraps modulo `2^128`; `CheckedAddNumeric128` / `CheckedSubNumeric128` combine `__builtin_{add,sub}_overflow` with `(static_cast<UInt128>(res) + max_abs) > two_max_abs`, bit-accumulating `uint8_t overflow` across `all_valid` loops and checking once after the loop.
  - **Three-tier hoisted `MUL` (`total_scale = lhs_s + rhs_s`)**:
    - **Tier 1 (`total_scale <= out_s && lhs_p + rhs_p <= out_p`)**: Branchless `inputs_ok` range guard (`|lv| < 10^lhs_p`, `|rv| < 10^rhs_p`; validity checked before `inputs_ok` on nullable rows) + exact unsigned 128-bit multiply cast to `Int128` (`|lv * rv| < 10^out_p < 2^127`); falls back to scalar `EvalNumericMulExact` if any synthetic raw input violates `inputs_ok`.
    - **Tier 2 (`total_scale <= out_s && lhs_p + rhs_p > out_p`)**: When `lhs_p <= 18 && rhs_p <= 18`, runs exact 128-bit multiply (`|lv * rv| < 10^36 < 2^127`) + `out_max_abs` check (with 256-bit fallback if `!inputs_ok`); otherwise runs hoisted 256-bit `MulU128ToU256` checking `prod.hi != 0 || prod.lo >= out_limit`.
    - **Tier 3 (`total_scale > out_s`)**: Hoists `excess = total_scale - out_s` and `Pow10(excess)` for `MulU128ToU256` + `DivU256ByU128` half-away-from-zero rounding (`2 * rem >= divisor`). Defensive synthetic `excess > 38` runs exact two-step reduction by `Pow10(38)` then `d2 = Pow10(excess - 38)` (since `d2` is always even, `2 * r2 >= d2` remains exact half-away-from-zero even with non-zero first remainder `r1`).
  - **Hoisted `DIV`/`MOD`**: Validates `out_s + rhs_s >= lhs_s` once per batch (NULL-before-error preserved) and hoists `shift = out_s + rhs_s - lhs_s`, `out_limit`, and `pre_mul_limit = Pow10(out_p - 1)`.
- **Vectorized casts (`src/execution/expr/vector_cast.cpp`)**: `EvalCastVectorized` checks exact identity and same-scale widening `NUMERIC` (`target.scale == src_norm.scale && target.precision >= src_norm.precision`, including `NUMERIC(0, 0) -> NUMERIC(18, 6)` / `NUMERIC(24, 6)`) **before** allocating an output buffer and **before** `ToUnifiedFormat`, aliasing the backing `VectorBuffer` zero-copy via `Vector::ReferenceReinterpretingNumericPrecision`. `EvalNumericScaleUpCast<SrcT>` specializes `diff == 0` (same-scale narrowing `p2 < p1` or `INT4`/`INT8 -> NUMERIC(p, 0)`) using direct two's-complement `(UInt128(v) + max_abs) > two_max_abs` without `factor = 1` multiplication.
- **Additional specialized kernel modules**: Binary JSONB navigation and containment (`src/function/builtins/jsonb.cpp`), `ARRAY`/`STRUCT` kernels (`src/function/builtins/array_funcs.cpp` / `src/function/builtins/array_ops.cpp`), and composite multi-column Runtime Filter evaluation (`RuntimeFilterState::FilterChunkComposite`).
- **Memoized subquery execution (`src/execution/expr/subquery_executor.cpp`)**: Executes precompiled `PhysicalSubqueryExpr::compiled_plan` trees (`EXISTS`, `IN_SUBQUERY`, `SCALAR`, `ARRAY`) without ever invoking the planner at runtime. Globally uncorrelated subqueries execute once per statement and cache immutable `std::shared_ptr<const CachedSubqueryResult>` entries inside `ExecContext::state.subquery_cache->uncorrelated_results` (guarded by `mu` and tracked in `NON_SPILLABLE` memory with `53200` backpressure). Correlated subqueries evaluate row-by-row while pushing outer tuples onto `ExecContext::state.outer_rows`.

---

## Zero-Pipeline `PointExecutor` (`src/execution/point_executor.{hpp,cpp}`)

For OLTP single-table primary-key or unique-index equality `SELECT`s compiled by `PointPlanner` (see [Query Optimizer](./optimizer.md)), `ExecutePointSelect(plan, txn, exec_ctx, &out_row)` bypasses `PipelineBuilder`, `PipelineDriver`, `QueryMemoryPool`, and `DataChunk` construction completely:

1. Checks `exec_ctx.CheckCancelled()`, validates MVCC table snapshot compatibility (`40001`), and evaluates `LIMIT`/`OFFSET` bounds (`22003`).
2. Evaluates key expressions into a canonical MemComparable key and issues a direct `Transaction::Get()` lookup (following secondary-index-to-PK indirection when non-covering).
3. Decodes strictly the projected columns via `DecodeTableRow()`, evaluates any optional residual filter and output projections, and writes the single row directly into `*out_row` (or straight into `PgWireBatchSink` on the fused wire path; see [PostgreSQL v3 Wire Protocol](../server/wire-protocol.md)). For embedded zero-boxing callers, `Session::ExecuteChunks(sql)` returns `Result<std::vector<ChunkedQueryResult>>` directly without materializing row-major `Value` vectors; PG Wire itself is strictly pure-`DataChunk` in `0.2.0`.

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

- **`SeqScan` (`seq_scan.cpp`, `row_store_scan_session.cpp`, `partition_append.cpp`)**: Format-agnostic coordinator over `TableScanSession` selecting `ColumnarScanSession` (`COLUMNAR_PAX` across `REPLICA`/`TIERED`/`APPEND_ONLY` with transparent fallback to row store) or `RowStoreScanSession` (`ROW_ROCKSDB`). `PhysicalPartitionAppendNode` streams surviving partitions under `RANGE`/`LIST`/`HASH` pruning. Extracts single-column `PushedColumnPredicate`s and `PushedRuntimeFilter`s. Uses adaptive soft `RawRowArena` limits under tight pool headroom (`<= 4 MiB` remaining).
- **`IndexScan` (`index_scan.cpp`, `gin_index_scan.cpp`, `spatial_index_scan.cpp`)**: Single-range and multi-range PK/B-Tree scans, inline transactional JSONB `GIN` scans (`cf_index` `Seek()` stack + Bloom-probing `MultiGet`), and sidecar `USING gist` `PhysicalSpatialIndexScan` (`PREDICATE_FILTER` DNF<=16 + Best-First filtered exact `KNN_TOPK` `<->`).
- **`SPATIAL_JOIN` (`spatial_join.cpp`)**: Native parallel block-spill spatial join supporting 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) with `PreparedGeometryLruCache` exact verification (see [Spatial HTAP](../indexes/spatial-htap.md)).
- **`Gapfill` (`gapfill.cpp`) & `JSON_TABLE` (`json_table.cpp`)**: O(1)-RAM lazy streaming `PhysicalGapfillOperator` (`time_bucket_gapfill` + `locf`/`interpolate`; see [Time-Series & CAGGs](./timeseries-cagg.md)), and streaming `PlanCursor`-based `JSON_TABLE` (`NESTED PATH` trees, `FOR ORDINALITY`, lazy `DEFAULT`).
- **`OrderedAggTracker` (`ordered_agg_tracker.{hpp,cpp}`)**: Spillable `work_mem`-bounded per-aggregate `ORDER BY` tracker (incl. combined `DISTINCT` + `ORDER BY`).
- **`inline_index_eval.{hpp,cpp}`**: Deduplicated single-row expression evaluation helper shared across inline index maintenance (`insert`, `update`, `delete`, DDL backfills).
- **`fk_enforcer` Decomposition**: Split cleanly into `fk_enforcer.cpp` (coordinator), `fk_enforcer_check.cpp` (parent/child probe validation), `fk_enforcer_cascade.cpp` (`ON DELETE`/`UPDATE` cascades), `fk_enforcer_cold.cpp` (`TIERED` cold-partition `S_patch` handling), and `fk_enforcer_internal.hpp`.
- **`physical_plan` 5-Header Split**: `src/plan/physical_plan.hpp` is a thin umbrella re-exporting `physical_plan_base.hpp`, `physical_plan_scans.hpp`, `physical_plan_joins.hpp`, `physical_plan_analytics.hpp`, and `physical_plan_dml.hpp`.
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

#### Aggregate Execution Framework & `HashAgg` (`src/function/aggregate_function.hpp`, `src/function/builtins/agg_{numeric,ordered,collection}.cpp`, `src/execution/operators/hash_agg_*.cpp`)

RockSQL separates aggregate metadata (`AggregateFunction` / `FunctionRegistry` in `src/function/`) from execution kernels (`AttachAggregateKernels` in `src/function/builtins/agg_{numeric,ordered,collection}.cpp`) and classifies state heap growth into three tiers via `AggDynamicGrowthKind`:

| `AggDynamicGrowthKind` | Functions | `SpecNeedsDynamicBytesTracking` | Execution & Combine Path |
| :--- | :--- | :--- | :--- |
| **`NONE`** | `count`, `sum`, `avg`, `bool_and`, `bool_or` | Always `false` (`out_dynamic_bytes_delta` ignored) | Stage-3 column-major `update_batch` + parallel `RunBatchCombines()` |
| **`BOUNDED_PER_GROUP`** | `min`, `max`, `any_value` | `true` **only** for `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT` (`false` for fixed-width types -> zero tracking overhead) | Stage-3 column-major `update_batch` + parallel `RunBatchCombines()`, passing signed `int64_t* out_dynamic_bytes_delta` reconciled once per batch via `ApplyTrackedAggDynamicBytesDelta(delta)` |
| **`UNBOUNDED_PER_ROW`** | `string_agg`, `array_agg` | Always `true` (`HasUnboundedDynamicBytesAgg`) | Per-row hot-group spill checks + `MergeImmediateAggs()` |

- **Vectorized `ANY_VALUE` & two's-complement `NUMERIC` `SUM`/`AVG`**:
  - **`UpdateAnyValueBatch` / `CombineAnyValueBatch`**: Covers all 15 PostgreSQL types via hoisted `UnifiedVectorFormat`. Single-target ungrouped mode short-circuits in $O(1)$ once `st->has_value` is true; grouped scatter mode checks the 1-byte `if (st->has_value) continue;` flag **before** touching `sel[r]`, `validity`, or `data`, skipping already-populated groups with zero boxing or string copies.
  - **Two's-complement `SumState` & 256-bit `AvgState`**: `SumState::num_sum` stores a single 16-byte-aligned signed `Int128` updated via `CheckedAddNumeric128` against `kPow10[38] - 1` across register-hoisted ungrouped and grouped `FLAT && all_valid` fast paths. `AvgState` stores a branchless 256-bit two's-complement accumulator `(Int128 num_sum_hi, UInt128 num_sum_lo)` updated via `AccumulateSigned256TwosComp` and merged via `CombineSigned256TwosComp`, converting to sign-magnitude with a single 256-bit negation inside `FinalizeNumericAvg`.
- **`HashAgg` execution, growth-gated spill checks, & deterministic spill policy**:
  - Supports `GROUPING SETS`/`ROLLUP`/`CUBE`, `FILTER (WHERE ...)`, and `agg(DISTINCT ...)`. Lazily pre-sizes `group_ht` via `ReserveBounded`, unpacks `key_fmts_` once per key view for unified `HashVectorTupleBatchUnified` / `EqualCompactRowRangeToUnified` / `AppendRowFromUnified`, shares `unfiltered_arg_exec_` + `BeginBatch()` DAG CSE across unfiltered aggregate arguments, and harvests worker hashes via zero-rehash `ForEachEntry` during parallel/serial combine.
  - **Growth-gated spill checks (shared pattern with `HashJoinBuildSink`)**: Instead of polling `OperatorMemoryPool::ShouldSpill` twice per row/group, `HashAgg` computes exact impending growth via `NextNewGroupGrowthBytes` (`group_ht.NextGrowthBytes()` + `AggStateArena` next block + `groups` doubling + `group_keys->NextDataBlockGrowthBytes()`) and `HashJoinBuildSink` via `NextJoinBuildGrowthBytes` (`build_ht.NextGrowthBytes()` + `build_tuples->NextDataBlockGrowthBytes()` + `next_in_chain` + `key_buckets` doubling). Pre-insert checks run only on `(growth > 0 || (counter & 255) == 0)` (`256`-stride), and post-insert checks run only when `tracker.UsedBytes() != used_before` (backed by precomputed `RootMemoryPool::olap_soft_cap_` and single-load `OperatorMemoryPool::ShouldSpill`; see [Hierarchical Memory Governance](../runtime/memory-governance.md)).
  - **Deterministic post-Stage-3 spill policy & Case 2b combine guard**: After Stage 3 finishes on non-empty resident groups and `tracker.ShouldSpill()` holds, `HashAggSink::Consume` computes `dyn_flush_threshold = (eff_wm > 0) ? (eff_wm / 2) : (UsedBytes() / 2)`:
    1. If `!has_distinct_agg && chunk_dynamic_delta > 0 && tracked_agg_dynamic_bytes >= dyn_flush_threshold`: flushes resident groups to `partial_agg_partitions` (`SpillResidentGroupsToPartialPartitions` + `DestroyActiveGroups`) so large varlen/composite `BOUNDED_PER_GROUP` payloads reclaim RAM immediately.
    2. Otherwise (when group-key cardinality drove the spill): enters single-pass Partition-Freeze (`init_sink_partitions()`), avoiding redundant partial-state flushes.
    In serial combine Case 2b (`hash_agg_combine.cpp`), an explicit post-`RunBatchCombines` `ShouldSpill()` guard arms `EnsurePartialAggPartitions()` before merging subsequent workers.

- **`StreamAgg` & `SortedDistinct` (`stream_agg.cpp`)**: $O(1)$-memory streaming aggregation and deduplication over presorted inputs using zero-copy `RowLayout::EqualCompactRowRangeToVectors` / `EqualCompactRowToChunk`, sharing `unfiltered_arg_exec_` DAG CSE across unfiltered aggregates and draining group-local `StreamAggDistinctTracker` worklists on every group boundary.
- **`Distinct` & `SetOp` (`distinct.cpp`, `set_op.cpp`)**: `Distinct` runs parallel `SwissTable` deduplication with single-fd partitioned overflow and zero-copy combine; `SetOp` (`INTERSECT`/`EXCEPT` and `ALL` variants) shares one depth-0 `SpillBackingFile` across `left_partitions` and `right_partitions` with single-fd recursive splits.
- **`Sort` (`sort.cpp`)**: Encodes 16-byte PostgreSQL-exact normalized prefixes (`RowLayout::EncodeSortPrefix16`) and runs stable MSD 8-bit Radix Sort (`SortTupleIdsRadix`) with exact tie-breaking. On `work_mem` overflow, flushes sorted runs into a single `SpillStream` (1 OS fd across arbitrary runs), compacts `> kMaxMergeFanIn (32)` runs in groups of 32, and merges via a streaming K-way min-heap breaking ties on `(run_id, seq_in_run)` to match `std::stable_sort`.
- **`TopN` (`topn.cpp`)**: Bounded max-heap holding `K = offset + limit` compact `RowBuffer`s with zero-allocation `CompareVectorsToCompactRow` fast-reject and arrival-`seq` stability. On mid-stream `work_mem` overflow, flushes the sorted heap as `SortRun 0`, frees all heap memory, and delegates remaining rows to `SortSink` (`run_id >= 1`) with zero 2x peak memory spike.
- **`PartitionedTopN` (`partitioned_topn.cpp`)**: Executes `ROW_NUMBER`, `RANK`, and `DENSE_RANK` (`rank <= K`) in two modes: (1) hash-partitioned $O(N \log K)$ with exact `RANK` tie-group eviction and seamless `SortRun 0` spill handoff; (2) `input_presorted = true` $O(1)$-RAM streaming mode over presorted `(partition_by, order_by)` streams.

### Window Functions, CTEs, and Halloween-Safe DML

- **`Window` (`window.cpp`, `window_frame.cpp`, `window_internal.hpp`)**: Supports partition-aligned parallel execution, `ROWS`/`GROUPS`/`RANGE` frames, and `EXCLUDE`. Classifies aggregate window functions into `WHOLE_PARTITION` ($O(N)$), `MONOTONIC_PREFIX` ($O(N)$), or `SLIDING_FRAME`. `WindowPartitionStore` stores pages in memory and transitions zero-double-bill to `SpillEngine` `SpillBlockHandle`s when spilling; **`WindowPageSegmentTree`** (`kSlidingMaxPageRows = 256`) evaluates sliding frames in $O(\log P)$ page summaries across spilled partitions.
- **`CTE` & `RecursiveCTE` (`cte.cpp`, `cte_subquery_operators.hpp`)**: `CteMaterializeState` buffers into `TupleDataCollection` and spills seamlessly to a shared `SpillStream`; multiple `CteScanSource` readers open independent positional-`pread()` readers strictly after `Finalize()`. `RECURSIVE_UNION` iterates `WorkingTableState` (`UNION` deduplicates via `SwissTable` with separate persistent-`seen` vs. per-iteration-`cand` single-fd spill files; `UNION ALL` streams directly).
- **DML & Halloween Protection (`insert.cpp`, `update.cpp`, `delete.cpp`, `update_plan_buffer.cpp`, `dml_target_pk_set.cpp`)**: Enforces `CHECK`, `NOT NULL`, `UNIQUE`, `FK` cascades (`FkEnforcer`), secondary index maintenance, `READ COMMITTED` EPQ recheck (`epq_helpers.hpp`), and `RETURNING`:
  - **`UpdatePlanBuffer`** (PIMPL on `PhysicalUpdate`): Protects PK- and UNIQUE-shifting updates against the Halloween problem and intra-statement key collisions (`UPDATE t SET id = id + 1`). Stages `RowMutationPlan`s, vacated keys, and target keys in memory up to `txn_buffer_spill_bytes`, spills overflow runs to `<data_dir>/tmp/upd_<txn_id>_*.spill`, enforces `txn_max_write_bytes` (`53400`), runs linear K-way intra-statement duplicate detection (`23505`), and stages `FROM ... RETURNING` columns before applying mutations.
  - **`DmlTargetPkSet`** (PIMPL): Spillable hash set backed by `SortedSpillFile` enforcing PostgreSQL's "update/delete each target row at most once" semantics for multi-table `UPDATE ... FROM` and `DELETE ... USING`.

### Unified Single-FD Partitioned Spill Operator Topologies (`src/execution/spill_partition_set.hpp`)

All six Grace-Hash partitioned spill operators share the single-fd primitives in `src/runtime/spill_engine.{hpp,cpp}` (`SpillBackingFile`, `PartitionedSpillWriter` with `16 KiB`/slot staging and idempotent `FlushPartitionAndRecord`, and extent-indexed `SpillPartitionHandle`; see [Hierarchical Memory Governance](../runtime/memory-governance.md) for `SpillEngine` framing, disk quota `53100`, and throttling internals). Partition routing uses `SpillHashSeedForDepth(depth)` and upper-bit `SpillPartitionOfHash(hash, 16)` (orthogonal to `SwissTable`'s lower bucket mask).

```
  Parallel Worker 0..W-1 (1 OS fd each via shared SpillBackingFile):
    PartitionedSpillWriter(s) ──▶ FlushAll() + ReleaseWriteBuffers() in parallel
                                      │
                                      ▼  O(16 × W) zero-copy SpillPartitionHandle::Append()
                                         (0 coordinator fds, 0 decompress/recompress)
  Coordinator 16-Slot Handles [0..15] ──▶ Compact non-empty slots in Finalize()
                                      │
                                      ▼  Concurrent Drain Workers (lock-free pread() Reader)
                           SpillPartitionHandle::NewReader(&worker_spill_scratch_pool)
                           └─ skew overflow (depth < kDefaultMaxSpillDepth):
                              1 shared child SpillBackingFile per recursive split
```

| Operator | File / Writer Topology | Combine & Lifecycle Invariants |
| :--- | :--- | :--- |
| **`HashAgg`** | **1** shared `worker_spill_file` per worker across `sink_partitions` + `partial_agg_partitions`; **separate** per-`DistinctAggTracker` `PartitionedSpillWriter` (unlinked as each `DISTINCT` tracker drains). | Path A Phase 1 flushes workers in parallel; Phase 2 runs an $O(16 \times W)$ zero-copy `Append()` into fixed 16-slot coordinator handles (`pending_raw_handles`, `pending_partial_handles`, compacted in `Finalize()`) plus `ungrouped_partial_handle` for global aggregates. Recursive skew splits share **1** child `SpillBackingFile` across `child_partitions` + `child_partial_partitions`. |
| **`HashJoin`** | **1** shared `build_spill_file` per worker across 16-slot `build_partitions` + 1-partition `null_key_build_writer`; **1** shared `SpillBackingFile` for `probe_partitions` under 16-way striped `probe_part_mu[p]`. | Combine zero-copy `Append()`s worker build partitions into fixed 16-slot `build_part_handles` (indexed by `part_idx` until `PrepareSpilledPairs()` prunes empty pairs) + `null_key_build_handle`. Recursive skew splits share **1** `SpillBackingFile` across `child_builds` + `child_probes` and call `FlushPartitionAndRecord` strictly for surviving (non-pruned) pairs. |
| **`Distinct`** | **1** `SpillBackingFile` per worker (`sink_partitions`). | `CombineTypedWorkers` zero-copy `Append()`s into 16-slot `combined_part_handles`, compacted into `pending_partitions` in `Finalize()`. Recursive splits use **1** `SpillBackingFile` per level. |
| **`SetOp`** | **1** shared `depth0_spill_file` across `left_partitions` + `right_partitions`. | Uses idempotent `FlushAllAndRecord` across `SetOpSink::Finalize` phases so telemetry never double-counts. Recursive splits share **1** `SpillBackingFile` across `child_left` + `child_right`. |
| **`RecursiveUnion`** | **Strictly separate** `SpillBackingFile`s for persistent `seen_partitions_` vs. ephemeral `cand_partitions_`. | `seen_partitions_` persists across iterations via `FlushPartition(p)` + non-consuming `NewPartitionReader(p)`; `cand_partitions_` resets and unlinks at the end of every `DedupSpilledIteration()`. Inside `DedupPartitionRecursive`, `sub_seen` + `sub_cand` share a local file and call `FlushAll()`, `ReleaseWriteBuffers()`, `TakePartition`, and `.Reset()` **before** recursing to prevent multi-depth scratch accumulation. |
| **`StreamAgg`** | **1** `SpillBackingFile` per recursion level inside group-local `StreamAggDistinctTracker`. | Flushes, records deltas, extracts `TakePartition(c)` handles, and calls `child_writer.Reset()` before recursing on the worklist; reset on every group boundary. |

---

## Morsel-Driven Parallelism (`src/execution/scan/range_split.{hpp,cpp}`)

RockSQL eliminates static scan skew across `CooperativeScheduler` workers via three morsel mechanisms:

1. **Row-Store Mode A (`DynamicRangeQueue`)**:
   - Registers the narrowed SSI `SIREAD` range **once** on the coordinator; workers scan lock-free via `Transaction::ScanRangeNoSsi`.
   - Requests `target_morsels = 4 * W` byte-weighted SST boundaries via `StorageAccess::CollectTableSplitKeys(read_sid, target_morsels)` clipped to `(narrowed_start_, narrowed_end_)`.
   - **Single-SST Mode A**: When fewer than `W - 1` SST splits exist (e.g., memtable or single-SST table) and `estimated_rows >= max(min_parallel_rows, 8192)`, probes exact `first_key`/`last_key` (`ProbeRangeFirstLastKeys`) and synthesizes balanced interior splits via `BuildBalancedInteriorSplitKeys` + prefix-free `ComputeMidpointKey(lo, hi)` (guaranteeing every proper prefix of `mid` is already a proper prefix of `lo` or `hi` so `TxnIterator`'s `iterate_upper_bound` invariant never drops adjacent keys).
   - **Victim-owned midpoint work stealing**: At clean chunk boundaries once `rows_in_range >= kMinRowsBeforeSteal (2048)`, `MaybeSplitActive()` checks relaxed steal requests or queue starvation (`pending_count < effective_workers`), splits `[next_key, local_end)` via `ComputeMidpointKey`, shrinks `local_end` in place, and enqueues `{mid, old_end}` (up to `kMaxDynamicSplitsPerWorker = 8` splits per worker). With `allow_wait = false` (Yield-on-Full `ParallelGather`), exhausted workers exit immediately without blocking on a condition variable.
   - **Mode B fallback**: Falls back to a shared mutex-protected iterator feeding parallel decode/operator workers on unsplittable or tiny ranges.
2. **Columnar RowGroup Morsels (`ColumnarScanSession`)**: Dispatches immutable PAX RowGroups plus the merged MVCC DeltaStore slice as dynamic work-stealing morsels (see [Native PAX Columnar Replicas](../indexes/columnar-pax.md)).
3. **Materialized & Partition-Aligned Morsels**: `SortSource`, `CteScanSource`, `HashAggSource`, and `DistinctSource` slice materialized row ranges across workers; `SortSource` directly feeding `Window` snaps worker boundaries strictly to complete `PARTITION BY` groups (`SupportsPartitionAlignedParallel`).

---

## Runtime Filters (`src/execution/runtime_filter.{hpp,cpp}`)

`HashJoinBuildSink` builds single-column or multi-column composite `RuntimeFilterState`s (governed by `OperatorMemoryPool::TryReserve`, degrading gracefully without OOM) and publishes them atomically before the Probe pipeline starts:

- **`IsAlwaysFalse()` zero-seek short-circuit**: If the build side has `0` rows or every build row had a disqualified NULL join key, probe scans short-circuit immediately with 0 RocksDB seeks / 0 RowGroup reads.
- **In-place `FilterChunk` / `FilterChunkComposite` contract & scratch hygiene**:
  - **Three selection cases**: (1) `in_sel == out_sel` compacts in-place safely because `out_n <= i` holds at every iteration `i in [0, in_count)`, eliminating per-Mini-Block `SelectionVector` heap allocations in `BuildPushedRuntimeFilters` (`seq_scan.cpp`) and reusing `WorkerState::comp_sel` (cleared each Mini-Block) in `ColumnarScanSession`; (2) `in_sel == nullptr` treats input as identity `[0..in_count)` and explicitly fills `out_sel->indices` with `[0..in_count)` even on pass-through (`!published` / no active filter) so BKA `RunRuntimeFilterCascadeMask` never observes an empty selection vector; (3) `in_sel != nullptr && in_sel != out_sel` compacts out-of-place.
  - **Safe `> 1024`-row unpacking & zero-overhead scratch**: Unpacks `UnifiedVectorFormat` once over `unpack_count = (in_sel != nullptr) ? chunk.size() : in_count` (safe when `chunk.size() > 1024` and `in_sel` holds indices `>= 1024`, zero heap allocation for standard `<= 1024` batches), hoists `TypeId`/`all_valid` dispatch outside the row loop, and passes `jsonb_scratch = nullptr` on non-JSONB single-column filters.
- **Four-tier filter hierarchy**:
  1. **Dense integer bitset (`INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`)**: Zero-hash, 0%-FP branchless $O(1)$ bitset with two span caps: `kMaxDenseBitsetSpan = 4096` (`<= 520 B`) inside `FinalizeExactOrBitset()` for small `<= kMaxExactRfKeys (128)` exact sets (keeping tiny sparse sets as exact IN-lists), and `kMaxLargeDenseBitsetSpan = 2'097'151` (`(1LL << 21) - 1`, exact `32,768` words = `256 KiB`) for `> 128`-key in-memory builds via `TryBuildDenseBitsetFromCollections` (checking both disqualified NULLs and `RowLayout::IsNull` for `IS NOT DISTINCT FROM` safety).
     - *Serial build (`BuildFromInMemoryBuild`)*: Runs an unboxed Pass 1 to compute `(min_i64, max_i64)` and builds the large dense bitset directly—**bypassing `BlockedBloomFilter` allocation and hashing completely** whenever the span fits and `TryReserve` succeeds.
     - *Parallel combine (`CombineAndFinalizeTypedParallel`)*: Calls `part_rfs[p][rf_i].reset()` immediately after each `MergeFrom()` to release up to `16 × 256 KiB` of per-partition Bloom RAM **before** reserving the merged large dense bitset (retaining the merged Bloom on `TryReserve` refusal).
     - *UB-free probe*: Uses sign-bit-flipped `uint64_t` unsigned arithmetic (`u_lo = uint64_t(bitset_min_val) ^ (1ULL << 63)`, `u_v = uint64_t(iv) ^ (1ULL << 63)`, testing `u_v >= u_lo && (u_v - u_lo) <= bitset_span` before `(words[off >> 6] >> (off & 63)) & 1`), exact across `INT64_MIN`..`INT64_MAX`.
  2. **Exact `IN`-list**: Zero-false-positive exact key set when distinct build keys `<= kMaxExactRfKeys (128)` (releases redundant Bloom filter on finalization).
  3. **Exact Min/Max bounds**: Canonical PostgreSQL total order (`CompareNonNullPgValues`, disabled on `FLOAT8 NaN` or `JSONB`). Tightens `PhysicalIndexScan` bounds, narrows leading-PK `RowStoreScanSession` ranges, and prunes PAX RowGroups via ZoneMaps.
  4. **64-byte cache-line-aligned `BlockedBloomFilter`**: 4 bit probes per canonical 64-bit hash (`~12 bits/key`, default cap `256 KiB`), evaluated via L1-tiled (`1024`-row stack buffer) Stage-A Min/Max compaction + `RowLayout::HashSingleFixedValue<T>` followed by Stage-B 16-ahead software-prefetched probing (`bloom.PrefetchBlock(cand_hashes[k + 16])`), and disabled automatically on bit saturation (`inserted_count > bit_count / 2`) while keeping Min/Max active.

---

## Stage-Boundary Adaptive Query Execution (AQE)

Because multi-stage pipelines materialize exact intermediate cardinalities before downstream stages start, RockSQL applies deterministic, side-effect-safe runtime adaptations at stage boundaries (controlled by `enable_aqe = on` and reported in `EXPLAIN ANALYZE`):

| AQE Action (`EXPLAIN ANALYZE` tag) | Implementation | Trigger & Safety Gate |
| :--- | :--- | :--- |
| **Empty-Build Short-Circuit** (`empty-build-skip`) | `Pipeline::EmptyBuildGuard`, `src/execution/aqe_safety_gates.{hpp,cpp}` | When an `INNER`/`SEMI` `HashJoinBuild` finalizes with `0` valid hash keys and `IsSubtreeSafeForEmptyBuildSkip()` verifies the probe subtree has no DML, locking, SSI `SIREAD` omission, post-snapshot indexes, or volatile/faulting expressions (`PhysicalExprIsPureAndFaultFree`), skips scanning the probe source and jumps straight to post-EOF draining / `Finalize()`. |
| **Adaptive INLJ → HashJoin** (`inlj-to-hashjoin`) | `AdaptiveInljProbeOp` (`src/execution/operators/adaptive_join.cpp`) | When `IsAdaptiveInljEligible()` holds on a materialized-outer INLJ and actual materialized outer rows satisfy `actual_outer >= 256` (`kAqeInljMinRows`), `actual_outer >= 4.0 * estimated_outer`, and `hj_cost < inlj_cost * 0.80` (`kAqeInljCostSavingsRatio`), switches in-place to an inner-build streaming `HashJoin` with full `work_mem` spill support. Computes exact `is_unique_point` (`rng.is_point_lookup && !range_low && !range_high` with full key-column arity for both `!has_hidden_rowid` PKs and unique secondary indexes) and `no_extra_lookup = !inner_spec_.index.has_value() || inner_spec_.is_covering`, mirroring `CostModel::EstimateInljCost`'s 3-regime probe pricing via snapshotted `AdaptiveJoinCostSpec`: (1) non-covering secondary index (`random_page_cost` per row), (2) full-key BKA point lookup (`index_covering_row_cost` + `inlj_probe_setup_cost = 10.0`), and (3) non-BKA prefix/range seek (`random_page_cost` on the first matched row + `index_covering_row_cost` on subsequent contiguous rows + `inlj_range_probe_setup_cost = 30.0`). |
| **Runtime DOP Sizing** (`dop-adjusted`) | `Pipeline::Execute()`, `PhysicalSource::ActualMaterializedRows()` | Before dispatching parallel workers on materialized stages (`HashAgg`, `Sort`, `Distinct`, `CTE`, `Union`) or small scan ranges, inspects exact materialized row counts / `GlobalSourceState::EffectiveWorkers()` and down-scales DOP (down to `1`, triggering zero-allocation sequential fallback under Guardrails G1/G2). |

---

## Cooperative Cancellation & Workload Governance

Long-running scans, joins, sorts, window frames, spills, and DML loops check cancellation cooperatively without unsafe signal handlers:

- **`ExecContext::CheckCancelled()`**: Delegates to `SessionActivity::CheckCancelled()`, performing **lock-free atomic loads only** (zero syscalls when `statement_timeout == 0`). Returns `57014` (`QUERY_CANCELED`) on `CancelRequest` / `statement_timeout` or `57P01` (`ADMIN_SHUTDOWN`) on server shutdown / `pg_terminate_backend`.
- **Bounded check stride**: Polled before every `PipelineDriver` step and inside inner operator/spill loops every `1024`–`4096` rows (`kCancelCheckStride`), triggering deterministic `Close()`, iterator release, `.spill` file unlinking, and `OperatorMemoryPool` release.
- **MLFQ cooperative yielding**: `PipelineDriver` and `StatsAnalyzer` invoke `QueryExecutionBudget::OnBatchCheckpoint()` at amortized intervals so demoted `L1_INTERACTIVE` / `L2_OLAP` queries yield CPU slices cleanly to waiting `L0_OLTP` queries (see [Cooperative MLFQ Scheduler](../runtime/scheduler.md)).

---

## Sidecar Search Operators & Shared `SidecarScanHelper`

All four secondary sidecar search operators — `PhysicalVectorIndexScan` (`vector_index_scan.cpp`), `PhysicalBm25IndexScan` (`bm25_index_scan.cpp`), `PhysicalTrigramIndexScan` (`trigram_index_scan.cpp`), and `PhysicalSpatialIndexScan` (`spatial_index_scan.cpp`) — delegate their shared MVCC/RYOW scaffolding to `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`):

- **`TryCatchUpSidecar()`**: Checks snapshot visibility against the sidecar's `visible_ts`, short-circuits via `HasTableWritesAfter` when no newer commits exist, waits cooperatively (`ScopedBlockingWait` + cancellation polling) up to `catchup_timeout_ms`, and triggers exact fallback when uncommitted RYOW writes exceed threshold or the index is resyncing/evicted.
- **`VerifyAndFetchBaseRows()`**: Batched primary-key lookups via `Transaction::Get`/`MultiGet` at `read_ts`, row decoding, duplicate-PK suppression, and residual predicate evaluation.
- **`ScanUncommittedTableRows()`**: Uniform RYOW overlay scanning uncommitted `Transaction` mutations for the target table (live inserts/updates and tombstoned PKs).
- **`RunFullTableFallbackScan()`**: Exact full-table `Transaction::ScanPrefix` fallback with cooperative cancellation and `DataChunk` emission.

### Backing Sidecar Engines (`rocksql_sidecars`, `src/sidecar/`)
All 5 sidecar engines (`columnar`, `vector_index`, `text_index`, `graph_index`, `spatial_index`) live in their own `rocksql_sidecars` static library above `rocksql_storage`, sharing `src/sidecar/` (`SidecarEngine`, `SidecarEngineRegistry`, `SidecarIndexManagerBase<Derived, IndexT>`, `ArtifactIoGate`, `MvccPkDeltaMap`, `SidecarBinaryFrame` v2) — decoupling `rocksql_execution` from `protobuf::libprotobuf`.
- **PAX v2 Columnar Engine (`src/columnar/`)**: 3-mode storage (`REPLICA`/`TIERED`/`APPEND_ONLY`), 8 encodings (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`), `SpatialZoneMapPb`, `PaxSegmentLedger`, `ArtifactIoGate`.
- **HNSW Vector Engine (`src/vector_index/`)**: `HnswGraph`, `HnswFormat` (v2 `"RSQHNSW2"`), `vector_quant` (FP16/SQ8/BQ), `MvccPkDeltaMap`, `VectorIndexManager` (inherits `SidecarIndexManagerBase`).
- **BM25F & Trigram Inverted Engine (`src/text_index/`, `src/text/`)**: `Bm25Segment` (v2 `"RSQBM252"`), `Bm25SearchCursor` (Block-Max WAND), `TrigramDnfCursor`/`TrigramSimilarityCursor`, Jieba tokenizer (`src/text/assets/jieba_dict_data.cpp`), `TextIndexManager` (inherits `SidecarIndexManagerBase`).
- **Native CSR/CSC Graph Engine (`src/graph_index/`, `src/execution/graph_query_adapter.cpp`)**: Format v2 zero-hash `GraphSegment` (`"RSQGRPH2"`, `~44 B/edge`), `GraphDeltaStore`/`GraphRyowOverlay`, `GraphIndexManager` (inherits `SidecarIndexManagerBase`), `ExecGraphQueryAdapter`.
- **STR-Tree Spatial Engine (`src/spatial_index/`)**: Flat 40B-node/item `StrTree` (`"RSQSPAT2"`), `SpatialIndexManager` (inherits `SidecarIndexManagerBase`), `SpatialJoin` exact verification via thread-safe `PreparedGeometryLruCache(256)` (`common/types/geometry_geos.cpp`).

---

## Source File Reference

| Subsystem | Source Files |
| :--- | :--- |
| **Vectorized & Runtime Primitives** | `src/common/vector/{data_chunk,vector}.{hpp,cpp}`, `src/common/vector/{validity_mask,type_traits}.hpp`, `src/runtime/tuple_data_collection.{hpp,cpp}`, `src/runtime/tuple_data_internal.hpp`, `src/runtime/{row_layout,row_layout_codec}.cpp`, `src/runtime/hash_table.hpp`, `src/common/base/hash_utils.hpp` |
| **Expressions & Kernels** | `src/execution/expression_executor.{hpp,cpp}`, `src/execution/expr/vector_kernels.hpp`, `src/execution/expr/{numeric_ops,vector_cast,subquery_executor}.cpp`, `src/function/{aggregate_function.hpp,function_registry.cpp}`, `src/function/builtins/*.cpp` |
| **Pipelines, DAG & Gather** | `src/execution/operator_base.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_driver.{hpp,cpp}`, `src/execution/dag_scheduler.cpp`, `src/execution/parallel_gather.cpp`, `src/execution/pipeline_builder*.cpp`, `src/execution/point_executor.{hpp,cpp}` |
| **Scan, Sidecars & Morsels** | `src/execution/operators/{seq_scan,partition_append,index_scan*,gin_index_scan,spatial_index_scan,multi_index_scan,virtual_scan,values,json_table}.cpp`, `src/execution/operators/{sidecar_scan_helper,vector_index_scan,bm25_index_scan,trigram_index_scan}.cpp`, `src/execution/graph_query_adapter.{hpp,cpp}`, `src/execution/scan/table_scan_session.hpp`, `src/execution/scan/{row_store_scan_session,columnar_scan_session,range_split}.{hpp,cpp}` |
| **Sidecar Framework & Engines (`rocksql_sidecars`)** | `src/sidecar/{sidecar_engine,sidecar_index_manager_base,sidecar_binary_frame,artifact_io_gate,mvcc_pk_delta_map}.*`, `src/columnar/*`, `src/vector_index/*`, `src/text_index/*`, `src/graph_index/*`, `src/spatial_index/*`, `src/text/*` |
| **Join Operators** | `src/execution/operators/hash_join_{build,probe,spill}.cpp`, `src/execution/operators/{merge_join,index_nested_loop_join,nested_loop_join,range_join,asof_join,spatial_join,dependent_join,adaptive_join}.cpp` |
| **Agg, Sort, TopN, Gapfill, Window, CTE, Spill** | `src/execution/operators/hash_agg_{state,sink,combine,source}.cpp`, `src/execution/operators/{ordered_agg_tracker,stream_agg,distinct,sort,topn,partitioned_topn,gapfill,window,window_frame,cte,set_op,limit,filter,projection}.cpp`, `src/execution/spill_partition_set.hpp` |
| **DML, FK, Runtime Filters & AQE** | `src/execution/operators/{insert,update,delete,partition_dml,partition_update,append_only_write_buffer,cagg_dirty_hook,lock_rows,update_plan_buffer,dml_target_pk_set}.*`, `src/execution/inline_index_eval.{hpp,cpp}`, `src/execution/fk_enforcer{,_check,_cascade,_cold}.cpp`, `src/execution/runtime_filter.{hpp,cpp}`, `src/execution/aqe_safety_gates.{hpp,cpp}`, `src/execution/exec_context.hpp` |
