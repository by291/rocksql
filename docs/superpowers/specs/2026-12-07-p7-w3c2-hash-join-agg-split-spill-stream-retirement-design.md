# Phase 7 Wave 3c-2 Design Spec: `HashJoin` & `HashAgg` Modular Split, `TempBlockStream` Wiring & `SequentialSpillFile` Retirement

- **Date**: 2026-12-07
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R4-ops` (Decompose 4,546-LOC `hash_join.cpp` into 3 domain TUs and 4,148-LOC `hash_agg.cpp` into 4 domain TUs with internal deduplication), `R11-ops` (Retire legacy `SequentialSpillFile` alias, decouple all non-txn execution operators & `spill_partition_set.hpp` from `txn/spill_store.hpp`, and wire `TempBlockManagerForExec` into the 5 remaining un-instrumented spilling operators)
- **Predecessor**: [Wave 3c-1](2026-12-07-p7-w3c1-window-scan-unification-design.md) (`Completed`, `e78e36f`)
- **Successor**: Wave 4 (`src/runtime/`, `function/` split, `PhysicalExpr` cut, full CMake DAG & test consolidation)

---

## 1. Intent & Why Now

With Wave 3c-1 complete (`Window` collapsed into 1 paged `TempBlockManager` evaluator, `SeqScan` & `IndexScan` kernels unified, Rule `2s` enforced), two final architectural debts remain in Phase 7 Wave 3:

1. **Legacy `SequentialSpillFile` Alias & Incomplete `TempBlockManager` Observability**:
   - `src/txn/spill_store.hpp` (409 LOC) still implements 3 transaction/DML sorted & undo primitives (`SortedSpillStore`, `SpillMergeCursor`, `UndoSpillLog`) actively required by `txn_write_buffer.hpp`, `dml_target_pk_set.cpp`, and `update_plan_buffer.hpp` — so `txn/spill_store.{hpp,cpp}` itself remains in `rocksql_txn`.
   - However, `SequentialSpillFile` at `txn/spill_store.hpp:407` is **already a 1-line alias** (`using SequentialSpillFile = TempBlockStream;`). Keeping that alias forces **9 pure-stream headers/sources** (`spill_partition_set.hpp`, `join_operators.hpp`, `hash_agg_distinct_operators.hpp`, `sort_topn_operators.hpp`, `window_setop_operators.hpp`, `stream_agg_distinct_operators.hpp`, `cte_subquery_operators.hpp`, `server/database.cpp`, `tests/unit/memory_sort_distinct_test.cpp`) and **20 non-txn execution TUs** to transitively pull `txn/spill_store.hpp`, inflating its fan-in to **33.9% (58/171)**.
   - Recon also uncovered **5 spilling execution paths** that currently pass `manager = nullptr` (default arg) to `TempBlockStream` instead of `TempBlockManagerForExec(exec_ctx)`: `hash_join`, `hash_agg`, `set_op`, `stream_agg`, and `cte` (`RecursiveUnion`). As a result, `TempBlockManager::GetStats()` (`active_stream_files`, `total_spilled_bytes_disk`, `total_spilled_bytes_raw`) is blind to spills from those 5 operators.
2. **Two 4k+ LOC Execution Monoliths with Concentrated Internal Duplication**:
   - **`src/execution/operators/hash_join.cpp` (4,546 LOC)**: mixes build lifecycle, serial & parallel 16-way radix build, 5 vectorized probe kernels, Grace-Hash spill state machine, and `SpilledHashJoinDrainWorkerOp` in a single TU. Duplicates `read_compact_key` **3 times** (~135 LOC), FIFO hash-chain linking in radix build, null-key build spill streaming loop, worker `HashJoinState` metadata cloning, `ProjectProbeColumns*` dispatch, and 5 hand-rolled partition-init loops.
   - **`src/execution/operators/hash_agg.cpp` (4,148 LOC)**: mixes `AggStateArena`, `HashAggState`, serial `HashAggSink`, parallel `CombineTypedWorkers` + 16-way radix `CombineAndFinalizeTypedParallel`, and `HashAggSource` / `HashAggWorkerSource` in a single TU. Copies the batch-vs-immediate combine + Partition-Freeze spill guard between `CombineTypedWorkers` and `CombineAndFinalizeTypedParallel`, repeats the `group_vec + arena + ht` growth-bytes spill formula **7 times** across 4 functions, duplicates 16-field `HashAggState` metadata cloning, and duplicates `worker_work_mem` arbitration calculation.

---

## 2. Goals, Non-Goals & Hard Invariants

### Goals
1. **Retire `SequentialSpillFile` & Decouple All Non-Txn Execution from `txn/spill_store.hpp`**:
   - Delete `using SequentialSpillFile = TempBlockStream;` from `src/txn/spill_store.hpp`.
   - Switch all 9 pure-stream files (`spill_partition_set.hpp`, `database.cpp`, `join_operators.hpp`, `hash_agg_distinct_operators.hpp`, `sort_topn_operators.hpp`, `window_setop_operators.hpp`, `stream_agg_distinct_operators.hpp`, `cte_subquery_operators.hpp`, `memory_sort_distinct_test.cpp`) + `update_plan_buffer.hpp`'s `plans_spill_` + 12 operator `.cpp`s + 8 `spill_store_test.cpp` stream tests to `common/io/temp_block_manager.hpp` and `TempBlockStream`.
   - Wire `TempBlockManagerForExec(exec_ctx)` (and reuse `InitSpillPartitionFiles` / `FlushSpillPartitionFiles` where appropriate) across `hash_join`, `hash_agg`, `set_op`, `stream_agg`, and `cte` (`RecursiveUnion`), achieving **100% `TempBlockManager::GetStats()` coverage** across every spilling execution operator.
2. **Modular 3-TU Split + Internal Deduplication of `hash_join`**:
   - Split `hash_join.cpp` (4,546 LOC) behind strictly private `src/execution/operators/hash_join_internal.hpp` into:
     - `src/execution/operators/hash_join_build.cpp` (`HashJoinState` lifecycle, `HashJoinBuildSink` serial build, parallel `CombineBuildStates` / `CombineTypedWorkers` / `CombineAndFinalizeTypedParallel`),
     - `src/execution/operators/hash_join_probe.cpp` (`HashJoinState` vectorized probe kernels `ProbeKeysBatch` / `ProbeSemiAntiBatch` / `ProbeMarkBatch` / `ProbeSingleBatch` / `ProbeBatch`, `HashJoinProbeOp`),
     - `src/execution/operators/hash_join_spill.cpp` (`EnsureProbePartitionsInitialized`, `PrepareSpilledPairs`, `NextSpilledOutputChunk`, `SpilledHashJoinDrainWorkerOp` via internal factory).
   - Deduplicate `ReadCompactBuildKey` (3 -> 1), `LinkBuildRowInChain` (2 -> 1), `StreamUnmatchedSpillBuildBatch` (2 -> 1), `CloneJoinWorkerMetadata` (2 -> 1), `ProjectProbeColumnsImpl` (2 -> 1), and partition-init loops.
3. **Modular 4-TU Split + Internal Deduplication of `hash_agg`**:
   - Split `hash_agg.cpp` (4,148 LOC) behind strictly private `src/execution/operators/hash_agg_internal.hpp` into:
     - `src/execution/operators/hash_agg_state.cpp` (`AggStateArena`, `HashAggState` lifecycle, shared group/distinct/finalize/partial-agg-codec & spill helpers),
     - `src/execution/operators/hash_agg_sink.cpp` (`HashAggSink` serial `ctor`, `Consume`, `Finalize`, `HasDistinctAgg`, `CreateWorkerSink`),
     - `src/execution/operators/hash_agg_combine.cpp` (`HashAggSink::CombineTypedWorkers`, `HashAggSink::CombineAndFinalizeTypedParallel`),
     - `src/execution/operators/hash_agg_source.cpp` (`LoadSingleHashAggPartition`, `HashAggSource`, `HashAggGlobalState`, `HashAggWorkerSource`).
   - Deduplicate `NextNewGroupGrowthBytes` (7 -> 1), `CopyHashAggStateMetadata` (2 -> 1), `ComputeParallelWorkerWorkMem` (2 -> 1), `ClassifyCombineModes` / `MergeImmediateAggs` / `RunBatchCombines` (2 -> 1), and partition-init loops.
4. **Tighten Compile-Firewall Rules (`scripts/check_layer_deps.py`)**:
   - Lower `FAN_IN_CEILINGS_PCT["txn/spill_store.hpp"]` from `35.0%` to `25.0%` (expected post-Wave-3c-2 fan-in: `38/176 = 21.6%`).
   - Add Rule **2t**:
     - `execution/operators/hash_join_internal.hpp` is strictly private to `execution/operators/hash_join*.cpp`.
     - `execution/operators/hash_agg_internal.hpp` is strictly private to `execution/operators/hash_agg*.cpp`.
     - Zero non-comment references to deleted symbol `SequentialSpillFile` across `src/` and `tests/`.
     - `execution/spill_partition_set.hpp` and every `execution/` header/source that does NOT transitively include `txn/txn.hpp` must have ZERO transitive `txn/spill_store.hpp` includes (sole allowlist: `execution/operators/update_plan_buffer.hpp`); and direct `#include "txn/spill_store.hpp"` under `src/execution/` is confined strictly to `{"execution/operators/dml_target_pk_set.cpp", "execution/operators/update_plan_buffer.hpp"}`.

### Non-Goals
- Do **not** delete `src/txn/spill_store.{hpp,cpp}` (`SortedSpillStore`, `SpillMergeCursor`, `UndoSpillLog` remain owned by `rocksql_txn`).
- Do **not** alter public operator class APIs in `join_operators.hpp` (`HashJoinProbeLocalState`, `HashJoinState`, `HashJoinBuildSink`, `HashJoinProbeOp`) or `hash_agg_distinct_operators.hpp` (`AggStateArena`, `HashAggState`, `HashAggSink`, `HashAggSource`), except replacing `SequentialSpillFile` -> `TempBlockStream`.
- Do **not** alter SQL semantics, hash table probing algorithms, Grace-Hash recursion depth/seeding, Runtime Filter publishing semantics, or `EXPLAIN ANALYZE` telemetry format.

### Hard Invariants to Preserve Verbatim
- **Member destruction order**:
  - `HashJoinState`: `tracker` FIRST; all `TempBlockStream` members strictly BEFORE all `TempBlockStream::Reader` members; `Cleanup()` resets readers before streams.
  - `HashAggState`: `tracker` FIRST; `DestroyActiveGroups()` runs non-trivial aggregate `destroy` hooks strictly BEFORE `state_arena.Reset()`.
  - `HashJoinBuildSink` / `HashJoinProbeOp` / `HashAggSink`: `ExpressionExecutor` members declared strictly AFTER `BoundExpr` AST vectors.
  - `MergeJoinSource` / `RangeJoinState` / `DistinctState` / `SortState` / `SetOpState` / `Cte*`: `TempBlockStream` strictly BEFORE `TempBlockStream::Reader`.
- **Standalone null `TempBlockManager` safety**: `TempBlockManagerForExec(exec_ctx)` safely returns `nullptr` when `exec_ctx == nullptr` or `exec_ctx->services.temp_block_manager == nullptr` (unit tests without a `Database`).
- **Exact `RecordSpill` telemetry parity**: Every flushed partition records `tracker.RecordSpill(part.TotalDiskBytes(), /*runs=*/1, part.TotalUncompressedBytes())` — never double-counting or dropping runs/uncompressed bytes.
- **Zero memory & spill leaks**: `MemoryManager::CurrentBytes() == 0`, `TempBlockManager::GetStats().active_stream_files == 0`, `active_blocks == 0`, and `0` leftover `.spill` files on normal completion, early `LIMIT`, cancellation, or error.

---

## 3. Architectural Trade-Offs (Approach A vs Approach B)

| Criterion | Approach A: Modular Split + Deduplication + Full `TempBlockManager` Wiring & Firewall *(Chosen)* | Approach B: Mechanical File Split + Alias Rename Only |
|---|---|---|
| **`SequentialSpillFile` & TBM** | Retire alias, remove all non-txn `spill_store.hpp` includes, wire `TempBlockManagerForExec` into all 5 un-instrumented operators, adopt `InitSpillPartitionFiles` / `FlushSpillPartitionFiles` | Rename alias only; leave 5 operators blind to `TempBlockManager::GetStats()` |
| **`hash_join` (4,546L)** | 3 domain TUs (`build`, `probe`, `spill`) + private `hash_join_internal.hpp`; eliminate 3x `ReadCompactBuildKey`, duplicate FIFO link, null-key stream loop, metadata clone, `ProjectProbeColumns*` | Mechanical split only; keep ~200 LOC duplicated |
| **`hash_agg` (4,148L)** | 4 domain TUs (`state`, `sink`, `combine`, `source`) + private `hash_agg_internal.hpp`; unify batch/immediate combine + Partition-Freeze guard, 4x growth formula, metadata clone, `worker_work_mem` | Mechanical split only; keep ~250 LOC duplicated |
| **Firewall** | Tighten `txn/spill_store.hpp` ceiling `35% -> 25%` + add Rule **2t** (internal header privacy + zero `SequentialSpillFile` + non-txn execution isolation) | No ceiling tightening |

**Decision**: User selected **Approach A**.

---

## 4. Detailed Technical Design

### 4.1 Retire `SequentialSpillFile` & Wire `TempBlockManagerForExec` Across All Stream Operators

1. **Remove alias in `src/txn/spill_store.hpp`**:
   - Delete `using SequentialSpillFile = TempBlockStream;` (lines 400–407) and update file-header comments to reflect only `SortedSpillStore`, `SpillMergeCursor`, and `UndoSpillLog`.
2. **Update `src/execution/spill_partition_set.hpp`**:
   - Delete `#include "txn/spill_store.hpp"` (already includes `"execution/spill_telemetry.hpp"` which includes `"common/io/temp_block_manager.hpp"`).
   - Replace `SequentialSpillFile` with `TempBlockStream` in `InitSpillPartitionFiles`, `FlushSpillPartitionFiles`, and `ResetSpillPartitionFiles`.
   - Remove the unused legacy `bool enable_compression` overload of `InitSpillPartitionFiles` (0 callers) so all callers pass explicit `(SpillCompressionCodec, TempBlockManager*)`.
   - Add `FlushAndRecordSpillPartitions(std::vector<TempBlockStream>* files, MemoryTracker* tracker)` **strictly for one-shot flush of freshly written, unfiltered partition vectors on a single owning thread** (recording `tracker->RecordSpill(part.TotalDiskBytes(), /*runs=*/1, part.TotalUncompressedBytes())` for each non-empty partition). Explicitly **do NOT** use it on:
     - `RecursiveUnionSource::seen_partitions_` (`cte.cpp:1455-1486`), which appends and flushes across multiple iterations using exact delta tracking (`after - before`),
     - pruned/filtered partition vectors (`hash_join` `child_builds`/`child_probes`, `set_op` `right_partitions`/`child_left`/`child_right`), which skip dropped empty-match partitions, or
     - parallel worker threads in `HashAggSink::CombineAndFinalizeTypedParallel`, which accumulate into per-partition counters to avoid concurrent `tracker.RecordSpill()` races.
3. **Drop `#include "txn/spill_store.hpp"` & switch to `TempBlockStream` across all Group B headers/sources & Group C `.cpp`s**:
   - Headers: `join_operators.hpp`, `hash_agg_distinct_operators.hpp`, `sort_topn_operators.hpp`, `window_setop_operators.hpp`, `stream_agg_distinct_operators.hpp`, `cte_subquery_operators.hpp` -> include `"common/io/temp_block_manager.hpp"` instead of `"txn/spill_store.hpp"`.
   - `src/server/database.cpp`: replace `#include "txn/spill_store.hpp"` with `#include "common/io/temp_block_manager.hpp"` (for `CleanupStaleSpillFiles`).
   - `src/execution/operators/update_plan_buffer.hpp`: keep `#include "txn/spill_store.hpp"` (for `SortedSpillStore` / `SpillMergeCursor`), switch `plans_spill_` from `SequentialSpillFile` -> `TempBlockStream`.
   - Operators (`set_op.cpp`, `stream_agg.cpp`, `cte.cpp`, `sort.cpp`, `distinct.cpp`, `range_join.cpp`, `topn.cpp`, `partitioned_topn.cpp`, `merge_join.cpp` comment): replace `SequentialSpillFile` -> `TempBlockStream`.
   - Wire `TempBlockManagerForExec(exec_ctx)` into all 3 non-hash operators that previously passed `nullptr`:
     - `set_op.cpp`: `left_partitions`, `right_partitions`, and recursive skew split `child_left`/`child_right`,
     - `stream_agg.cpp`: all **3** sites (`dt->spill_partitions` at L348 & L381, and recursive `child_parts` at L497),
     - `cte.cpp`: all **5** `RecursiveUnionSource` `Configure(...)` sites (`seen_partitions_` L1108, `cand_partitions_` L1110, `sub_seen` L1324, `sub_cand` L1329, `cand_partitions_` L1468).
   - Tests:
     - `tests/unit/memory_sort_distinct_test.cpp`: replace `#include "txn/spill_store.hpp"` -> `"common/io/temp_block_manager.hpp"`, `SequentialSpillFile` -> `TempBlockStream`, and rename its 1 `SequentialSpillFile*` GTest (`SequentialSpillFileMultiRunNewRangeReader` -> `TempBlockStreamMultiRunNewRangeReader`).
     - `tests/unit/spill_store_test.cpp`: migrate its 8 `SequentialSpillFile*` tests -> `TempBlockStream` and rename those 8 GTest names to `TempBlockStream*` (keeping `txn/spill_store.hpp` for `SortedSpillStore`, `SpillMergeCursor`, and `UndoSpillLog`).

---

### 4.2 Modular 3-TU Split & Deduplication of `hash_join`

#### Module Layout
```
src/execution/operators/
  join_operators.hpp       # Public API unchanged (SequentialSpillFile -> TempBlockStream, zero txn/spill_store.hpp)
  hash_join_internal.hpp   # Strictly private to hash_join*.cpp (Rule 2t)
  hash_join_build.cpp      # HashJoinState lifecycle + HashJoinBuildSink serial/parallel radix build & RF merge
  hash_join_probe.cpp      # Vectorized probe kernels + HashJoinProbeOp
  hash_join_spill.cpp      # Grace-Hash spill state machine + SpilledHashJoinDrainWorkerOp
```

#### Shared Internal Helpers (`namespace rocksql::hash_join_detail` in `hash_join_internal.hpp`)
- **`ReadCompactBuildKey(const RowLayout& build_layout, const uint8_t* row, size_t col)`**: replaces 3 identical 45-LOC `read_compact_key` lambdas across `TransitionBuildToSpill`, `CombineBuildStates`, and `CombineAndFinalizeTypedParallel`, **strictly preserving `if (RowLayout::IsNull(row, col)) return Value::Null(t);`** (from `CombineAndFinalizeTypedParallel`) so nullable key slots never read uninitialized payload bytes.
- **`LinkBuildRowInChain(LinearProbingHashTable& ht, const TupleDataCollection& tuples, const RowLayout& build_layout, size_t num_keys, std::vector<HashJoinState::KeyBucket>& key_buckets, std::vector<uint64_t>& next_in_chain, uint64_t row_id, const uint8_t* row_ptr, uint64_t hash)`**: single FIFO hash-chain linker using `build_layout.EqualCompactRowRanges(tuples.RowPtr(head_id), row_ptr, 0, num_keys)` (NEVER `key_layout`, whose null-bitmap byte width can differ from `build_layout`!) used by serial `Consume`, `CombineBuildStates`, `CombineAndFinalizeTypedParallel` (per-partition `BuildPartition`), and `NextSpilledOutputChunk`.
- **`StreamUnmatchedSpillBuildBatch(const HashJoinState& state, TempBlockStream::Reader& reader, DataChunk* output, size_t max_rows)`**: single streaming emitter for unmatched / null-key spilled build rows shared by `NextSpilledOutputChunk::STREAM_NULL_KEY_BUILD` and `SpilledHashJoinDrainWorkerOp::Drain`.
- **`CloneJoinWorkerMetadata(const HashJoinState& src, HashJoinState* dst)`**: copies strictly the common immutable config/type subset (`spill_dir`, `join_type`, `build_outer`, `probe_outer`, `output_build_first`, `null_safe_keys`, `mark_null_aware`, `mark_uncorrelated_equi`, `build_types`, `probe_types`, `output_types`) shared by `HashJoinBuildSink::CreateWorkerSink` (which keeps `total_build_rows = 0`, `build_has_null_key = false`, and copies `rf_builds`) and `SpilledHashJoinDrainWorkerOp` (which additionally copies `key_types`, layouts, `total_build_rows`, `build_has_null_key`, and clones `residual_condition`/`mark_test_expr`).
- **`MakeSpilledHashJoinDrainWorker(std::shared_ptr<HashJoinState> shared_state, uint32_t drain_workers)`**: factory declared in `hash_join_internal.hpp`, defined in `hash_join_spill.cpp`, called by `HashJoinProbeOp::CreateParallelDrainWorker(uint32_t drain_workers)` in `hash_join_probe.cpp`.
- **Unified `ProjectProbeColumnsImpl<bool Identity>`**: templated helper collapsing the shared 4-branch type-compatibility/coercion dispatch while preserving zero-copy `dst.Reference(src)` (`Identity = true`) vs `dst.ReferenceAndSlice(src, probe_sel, out_count)` (`Identity = false`).
- **RF & Expression helpers**: `MakeRuntimeFilterState`, `FeedCompactRowToIncrementalRf`, `FeedVectorRowToIncrementalRf`, `InitKeyExecutorAndBuffers`, `EvaluateKeyExpressions`, `EnsureLocalResidualExecutor`, `RowHasDisqualifiedNullKey`, `CompactBuildRowHasDisqualifiedNullKey`, `CopyVectorSpanRowToChunk`, `CopyJoinSpillFileRecords`, `CandChunkRefGuard`.
- **100% `TempBlockManagerForExec` wiring**: every `TempBlockStream` created in `TransitionBuildToSpill`, `EnsureProbePartitionsInitialized`, `CombineBuildStates`, `CombineAndFinalizeTypedParallel`, and `NextSpilledOutputChunk` (including `null_key_build_file`, `build_partitions`, `probe_partitions`, and recursive skew sub-partitions) receives `TempBlockManagerForExec(exec_ctx)`.

---

### 4.3 Modular 4-TU Split & Deduplication of `hash_agg`

#### Module Layout
```
src/execution/operators/
  hash_agg_distinct_operators.hpp  # Public API unchanged (SequentialSpillFile -> TempBlockStream, zero txn/spill_store.hpp)
  hash_agg_internal.hpp            # Strictly private to hash_agg*.cpp (Rule 2t)
  hash_agg_state.cpp               # AggStateArena, HashAggState lifecycle, shared group/distinct/finalize/partial-agg-spill helpers
  hash_agg_sink.cpp                # HashAggSink serial Consume / Finalize / CreateWorkerSink
  hash_agg_combine.cpp             # HashAggSink parallel CombineTypedWorkers & CombineAndFinalizeTypedParallel
  hash_agg_source.cpp              # LoadSingleHashAggPartition, HashAggSource, HashAggGlobalState, HashAggWorkerSource
```

#### Shared Internal Helpers (`namespace rocksql::hash_agg_detail` in `hash_agg_internal.hpp`)
- **`NextNewGroupGrowthBytes(const HashAggState& state) noexcept`**: single formula computing `group_vec_growth + arena_growth + ht_growth` used at all **7** Partition-Freeze spill guard sites (`Consume` x2, `CombineTypedWorkers` x1, `CombineAndFinalizeTypedParallel` x1, `LoadSingleHashAggPartition` x3).
- **`CopyHashAggStateMetadata(const HashAggState& src, HashAggState* dst)`**: single 16-field metadata cloner shared by `CombineAndFinalizeTypedParallel` and `HashAggWorkerSource`.
- **`ComputeParallelWorkerWorkMem(const HashAggState& parent, uint32_t num_workers) noexcept`**: single cooperative-arbitration vs static-division worker `work_mem` helper shared by `CombineAndFinalizeTypedParallel` and `HashAggSource::CreateGlobalSourceState`.
- **`CombineModeFlags` + `ClassifyCombineModes(const HashAggState& state)` + `MergeImmediateAggs(...)` + `RunBatchCombines(...)`**: eliminates duplicated per-aggregate combine logic between `CombineTypedWorkers` Case 2b and `CombineAndFinalizeTypedParallel` Phase 2 while keeping each outer loop's distinct semantics intact (`CombineTypedWorkers` flushes `batch_*_states` per worker and spills depth-0 with `seed0`; `CombineAndFinalizeTypedParallel` accumulates across all inputs per radix partition and spills depth-1 with `seed1`) and preserving exact dynamic-bytes tracking (`AdjustTrackedAggDynamicBytes`).
- **Core group/codec/spill helpers** (defined in `hash_agg_state.cpp`): `InitGroupAggBuffer`, `RowPassesAggFilter`, `UpdateAggSlotWithTracking`, `UpdateGroupAggregate`, `HasDynamicBytesAgg`, `DrainSpilledDistinctTrackers`, `FinalizeActiveGroupsToResults`, `SerializePartialGroupRecord`, `MergeGroupStates`, `EnsurePartialAggPartitions`, `EnsureGlobalPartialAggFile`, `SpillUngroupedGlobalToPartial`, `ReplayUngroupedPartialFile`, `EnsureSinkPartitions`, `CopySpillFileRecords`, `SpillResidentGroupsToPartialPartitions`.
- **100% `TempBlockManagerForExec` wiring**: every `TempBlockStream` created across `EnsureSinkPartitions`, `HashAggSink::Consume` (`init_sink_partitions` delegates directly to `EnsureSinkPartitions`), `UpdateGroupAggregate` (`dt->spill_partitions` at L198-202 & L230-234), `EnsurePartialAggPartitions`, `EnsureGlobalPartialAggFile`, `DrainSpilledDistinctTrackers`, `LoadSingleHashAggPartition` (`freeze_partition`), `CombineTypedWorkers`, and `CombineAndFinalizeTypedParallel` receives `TempBlockManagerForExec(state.exec_ctx)`.

---

### 4.4 Compile-Firewall Rule `2t` & Ceiling Tightening (`scripts/check_layer_deps.py`)

1. Tighten `FAN_IN_CEILINGS_PCT["txn/spill_store.hpp"]` from `35.0` to `25.0`.
2. Add permanent Rule **2t**:
   - `execution/operators/hash_join_internal.hpp` included ONLY by `execution/operators/hash_join*.cpp`.
   - `execution/operators/hash_agg_internal.hpp` included ONLY by `execution/operators/hash_agg*.cpp`.
   - Zero non-comment occurrences of `SequentialSpillFile` across `src/` and `tests/`.
   - `execution/spill_partition_set.hpp` and every `src/execution/` file that does NOT transitively include `txn/txn.hpp` has ZERO transitive `txn/spill_store.hpp` includes (sole allowlist: `execution/operators/update_plan_buffer.hpp`).
   - Direct `#include "txn/spill_store.hpp"` inside `src/execution/` is strictly confined to `{"execution/operators/dml_target_pk_set.cpp", "execution/operators/update_plan_buffer.hpp"}`.

---

## 5. Verification Plan

1. **Compile-Firewall & Zero Warnings**:
   - `python3 scripts/check_layer_deps.py` passes with tightened `txn/spill_store.hpp <= 25.0%` ceiling and new Rule **2t**.
   - Zero warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
2. **Targeted New & Existing Tests**:
   - **TBM observability test**: Add focused assertions in `tests/unit/temp_block_manager_test.cpp` (or `tests/unit/phase5_5a_test.cpp`) verifying that spilled `HashJoin` and spilled `HashAgg` report `total_spilled_bytes_disk > 0`, `total_spilled_bytes_raw > 0`, and return to `active_stream_files == 0` and `MemoryManager::CurrentBytes() == 0` on completion and early `LIMIT`.
   - **All existing HashJoin / HashAgg / Spill / Parallel suites**: `AggJoinSpillTest`, `Phase53aSwissTableHashJoinTest`, `Phase53bAggRadixSortTest`, `Phase54a*`, `Phase54b*`, `Phase55a*`, `Phase55b*`, `Phase6_3*`, `SpillStoreTest`, `MemorySortDistinctTest`, `SetOpTest`, `CteDagTest`, `AggFilterDistinctTest`, `TempBlockManagerTest`.
3. **Full Fresh Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - `ctest --preset asan-ubsan` on hash_join, hash_agg, set_op, distinct, sort, cte, spill, temp_block_manager, and Phase 5/6 suites (0 errors, 0 leaks).
   - `ctest --preset tsan` on parallel hash_join, parallel hash_agg, DAG, runtime filter, and Phase 5/6 suites (0 data races).

---

## 6. Verification Summary

All verification gates were executed fresh after the final code edit (`f0b6831`), strictly sequentially, with **0 compiler warnings** under `-Wall -Wextra -Wpedantic` across all three build presets:

- **Commits**: `ca37b04` (`SequentialSpillFile` retirement & `TempBlockStream` wiring), `584d53c` (`HashJoin` 3-TU split & TBM wiring), `a7d8283` (`HashAgg` 4-TU split, TBM wiring & observability test), `beb8ea1` (Rule `2t` & `txn/spill_store.hpp` ceiling tightened to `25.0%`), `f0b6831` (whole-branch adversarial review fixes).
- **Compile-Firewall (`python3 scripts/check_layer_deps.py`)**: **PASS** — `txn/spill_store.hpp` fan-in dropped from `33.9% (58/171)` to **`21.6% (38/176, limit <= 25.0%)`**; all rules `2a`–`2t` PASS (including `hash_join_internal.hpp` & `hash_agg_internal.hpp` privacy across `src/` & `tests/`, zero `SequentialSpillFile` in `src/` & `tests/`, and non-txn execution isolation from `txn/spill_store.hpp`).
- **Default Build + Non-E2E Test Suite**: `cmake --build --preset default -j8` (**0 warnings**) + `ctest --preset default -LE e2e --output-on-failure -j4` -> **884/884 PASS** (62.28s), including `Phase55aTest.SpilledHashJoinAndHashAggReportTempBlockManagerStatsAndZeroLeaks` (unconfounded by `ORDER BY`, proving spilled `HashJoin` & `HashAgg` sequential, parallel, and early `LIMIT` paths report `TempBlockManager::GetStats()` disk/raw spill bytes and return to `active_stream_files == 0`, `active_blocks == 0`, `MemoryManager::CurrentBytes() == 0`, and 0 leftover `.spill` files).
- **E2E Suite**: `ctest --preset default -L e2e --output-on-failure` -> **1/1 PASS** (19.77s).
- **ASan + UBSan**: `cmake --build --preset asan-ubsan -j8` (**0 warnings**) + targeted `ctest --preset asan-ubsan` -> **143/143 PASS** (16.05s, 0 errors, 0 leaks).
- **TSan**: `cmake --build --preset tsan -j8` (**0 warnings**) + targeted `ctest --preset tsan` -> **111/111 PASS** (25.57s, 0 data races).
