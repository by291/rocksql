# RockSQL Phase 3.1b — R3 HashAgg, HashJoin & NestedLoopJoin Compact Storage and Partitioned Spill Design Spec

**Date**: 2026-12-01
**Roadmap Item**: Phase 3 Item 1 (Part B of 2) — `R3 内存治理与高性能存储`
**Prerequisite**: Phase 3.1a (`93d885b`, `45f94e8`) — `TupleDataCollection`, `RowLayout`, `LinearProbingHashTable`, `MemoryManager`/`MemoryTracker`, `work_mem` GUC, `SequentialSpillFile::NewRangeReader`, `EXPLAIN ANALYZE` memory/spill telemetry.

**Scope**:
1. Extend `RowLayout` with vector-span hashing/equality/serialization and offset-targeted `WriteCompactRowToChunkAt` helpers.
2. Extend `PhysicalOperator` + `Pipeline::Execute()` / `Pipeline::PullNextChunk()` with a general optional `Drain(DataChunk* output)` stage after upstream source exhaustion (supporting streaming Grace Hash Join partition draining across arbitrarily stacked join pipelines and suspended streaming `Portal`s).
3. Migrate **`HashAgg`** to `TupleDataCollection` + `LinearProbingHashTable` + `MemoryTracker` + **Partition-Freeze Hash Aggregation Spill** (supporting 100% of all registered `AggregateFunction`s without requiring custom state serialization callbacks, including recursive skew splitting and `HashAggSource::Close()` cleanup).
4. Migrate **`HashJoin`** to `TupleDataCollection` + `LinearProbingHashTable` (with flat `next_in_chain` duplicate-key linking replacing `std::unordered_map<std::string, std::vector<size_t>>`) + `MemoryTracker` + **Grace Hash Join Partitioned Spill** covering all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), `output_build_first` (`true`/`false`), NULL join keys, optional `residual_condition`, recursive skew guard, and `Close()` cleanup.
5. Migrate **`NestedLoopJoin`** build side (`right_rows`) to `TupleDataCollection` + `MemoryTracker` + `Close()` cleanup + telemetry.
6. Comprehensive Unit / Integration / E2E tests + independent `pro` whole-branch code review + check off Phase 3 Item 1 in the roadmap.

---

## 1. Goals & Non-Goals

### Goals
- Eliminate all remaining `std::vector<Value>` materialization and `std::unordered_map<std::string, ...>` bucket allocations from `HashAgg`, `HashJoin`, and `NestedLoopJoin`.
- Bound `HashAgg` and `HashJoin` resident memory under `work_mem` and `DbConfig::max_query_memory_bytes`, spilling cleanly to `<data_dir>/tmp/*.spill` with **100% semantic equivalence** to in-memory execution across all 13 scalar types, NULLs, `-0.0`/`+0.0`/`NaN`, `INTERVAL '1 mon'`/`'30 days'`, `JSONB '1'`/`'1.0'`, all aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`, `STRING_AGG`, etc.), and all join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI` + residual predicates).
- Preserve zero-buffer streaming on in-memory `!build_outer` `HashJoin`s while enabling O(`work_mem`) streaming Grace Hash Join when spilled, even through stacked multi-join pipelines and suspended `Portal`s.
- Guarantee deterministic cleanup (`CountSpillFiles() == 0` and `MemoryManager::CurrentBytes() == 0`) on normal completion, early `LIMIT`, `ClosePortal()`, cancellation (`57014`), and runtime error.

### Non-Goals
- Do NOT alter `AggregateFunction` ABI/callbacks (Partition-Freeze spill works generically for all existing and future aggregates).
- Do NOT introduce new external dependencies or compiler warnings.

---

## 2. Detailed Component Design

### 2.1 `RowLayout` Extensions (`src/execution/tuple_data_collection.{hpp,cpp}`)
Add five small, self-contained methods reusing existing per-type hashing/equality/codec helpers:
1. `uint64_t HashVectorTuple(std::span<const Vector> vecs, size_t row_idx, uint64_t seed = 0, std::string* jsonb_scratch = nullptr) const`
   - Hashes `vecs[0..vecs.size())` matching `types_[0..vecs.size())` with the exact same SplitMix64 canonicalization as `HashCompactRowRange(row, 0, vecs.size(), seed, jsonb_scratch)`.
2. `bool EqualCompactRowRangeToVectors(const uint8_t* compact_row, size_t start_col, std::span<const Vector> vecs, size_t vec_row) const`
   - PG `IS NOT DISTINCT FROM` equality between `compact_row[start_col .. start_col + vecs.size())` and `vecs[0 .. vecs.size())` at `vec_row`.
3. `bool EqualCompactRowRanges(const uint8_t* lhs, const uint8_t* rhs, size_t start_col, size_t col_count) const`
   - PG `IS NOT DISTINCT FROM` equality between two compact rows on `[start_col .. start_col + col_count)`.
4. `void WriteCompactRowToChunkAt(const uint8_t* row, size_t src_col_offset, size_t col_count, DataChunk* dst, size_t dst_row, size_t dst_col_offset) const`
   - Writes `col_count` columns starting at `src_col_offset` directly into `dst->data(dst_col_offset + i)` at `dst_row`.
5. `Status SerializeVectorTuple(std::span<const Vector> vecs, size_t row_idx, std::string* out) const`
   - Serializes `vecs` (exact length `types_.size()`) into the standard binary spill record `[null_bitmap][non-null payloads]`.

### 2.2 `PhysicalOperator::Drain` & `Pipeline` Support (`operator_base.hpp`, `pipeline.{hpp,cpp}`)
- Add a default no-op virtual method on `PhysicalOperator`:
  ```cpp
  // Emits post-EOF buffered output (e.g. spilled Grace Hash Join partitions)
  // after upstream source exhaustion. Only invoked on normal upstream EOF
  // (skipped if a downstream stage already triggered early `FINISHED`).
  // Returns `HAVE_MORE_OUTPUT` while additional drain batches remain, or
  // `FINISHED` once drained (with optional final rows in `output`).
  [[nodiscard]] virtual Result<OperatorResult> Drain(DataChunk* output) {
    if (output != nullptr) {
      output->Reset();
      output->SetCardinality(0);
    }
    return OperatorResult::FINISHED;
  }
  ```
- **`Pipeline::Execute()`**:
  - Track `bool early_finished = false;` across the source loop (`if (pipeline_finished) { early_finished = true; break; }`).
  - After the source loop exits normally (`!early_finished`), for each `op_idx = 0 .. operators_.size() - 1`:
    - Loop calling `operators_[op_idx]->Drain(&op_chunks[op_idx])` (recording telemetry on `op_plan_nodes_[op_idx]` and checking `exec_ctx_->CheckCancelled()`):
      - If `out.size() > 0`: push downstream via `PushThroughOperators(op_idx + 1, out, &op_chunks, &downstream_finished)`.
      - If `downstream_finished`: set `early_finished = true` and stop draining completely!
      - If `status_tag == OperatorResult::FINISHED`: break out of `op_idx`'s drain loop and advance to `op_idx + 1`.
- **`Pipeline::PullNextChunk(DataChunk* out_chunk)`**:
  - Add `size_t drain_op_idx = 0;` to `Pipeline::StreamState`.
  - When no operator has `op_has_more[i] != 0` and `stream_.source_exhausted` is true (and no operator has `op_finished[i] != 0` from an early `LIMIT`):
    - While `stream_.drain_op_idx < operators_.size()`:
      - Reset `op_chunks[drain_op_idx .. end]` in reverse order, call `operators_[drain_op_idx]->Drain(&stream_.op_chunks[drain_op_idx])` (with telemetry + cancel check).
      - If `status_tag == OperatorResult::FINISHED`: increment `stream_.drain_op_idx`.
      - If `stream_.op_chunks[cur_idx].size() > 0`: forward through `cur_idx + 1 .. operators_.size() - 1` using the existing operator-chain forwarding loop; if that produces `out_chunk->size() > 0`, return `SourceResult::HAVE_MORE_OUTPUT`!
    - Once `stream_.drain_op_idx == operators_.size()`: call `CloseStream(); return SourceResult::FINISHED;`.

### 2.3 `HashAgg` — Compact Storage & Partition-Freeze Spill (`analytics_operators.hpp`, `operators/hash_agg.cpp`)
- **State Layout (`HashAggState`)**:
  - Member declaration order: `MemoryTracker tracker;` FIRST, followed by `telemetry`, `plan_node`, `exec_ctx`, `spill_dir`, `output_types`, `num_group_cols`, `agg_specs`, `group_state_bytes`, `group_state_align`, `group_layout`, `spill_layout` (`[gb_0..gb_{g-1}, flattened_agg_args...]`), `arg_col_offsets`, `group_keys` (`std::unique_ptr<TupleDataCollection>`), `group_ht` (`LinearProbingHashTable(&tracker)`), `group_state_bufs` (vector of over-aligned `uint8_t*` + `initialized_count` tracked in `tracker`), `active_results` (`std::unique_ptr<TupleDataCollection>` with `output_types`), `sink_partitions` (`16` lazy `SequentialSpillFile`s), `pending_partitions` (`std::vector<PendingPartition>`), `spilled`, `finalized`, `closed`, telemetry deltas.
  - `HashAggState::Cleanup() noexcept`: destroys all active group aggregate buffers (releasing exact `group_state_tracked_bytes` from `tracker`), resets `group_ht`, `group_keys`, `active_results`, resets/unlinks all `sink_partitions` and `pending_partitions`, calls `ReportTelemetry()`, marks `closed = true`.
- **In-Memory Fast Path (`HashAggSink::Consume`)**:
  - Evaluate `gb_vecs` and `agg_arg_vecs` once per chunk.
  - For each row `r`:
    - Compute `h = group_layout.HashVectorTuple(gb_vecs, r, seed0, &jsonb_scratch)`.
    - Probe `group_ht.Find(h, [&](uint64_t gid) { return group_layout.EqualCompactRowRangeToVectors(group_keys->RowPtr(gid), 0, gb_vecs, r); })`.
    - If found -> update `group_state_bufs[*found]` in place!
    - If not found:
      - If `spilled`: serialize `[gb_vecs..., flattened_agg_args...]` via `spill_layout.SerializeVectorTuple(...)` and append to `sink_partitions[PartitionOfHash(h)]`!
      - Else (`!spilled`):
        - Check `num_group_cols > 0 && !spill_dir.empty() && group_keys->RowCount() > 0 && tracker.ShouldSpill(group_ht.NextGrowthBytes() + group_state_bytes)`:
          - If true: **freeze** in-memory groups (`spilled = true`, initialize `16` lazy `sink_partitions`), and spill current row `r` to `sink_partitions[PartitionOfHash(h)]`!
          - Else: allocate new group (`gid = group_keys->AppendRowFromVectors(gb_vecs, r)`, `InitGroupAggBuffer`, `tracker.Reserve(group_state_bytes)`, `group_ht.InsertUnique(h, gid)`), and update its aggregate states!
- **Finalize (`HashAggSink::Finalize`)**:
  - Handle 0-row ungrouped global aggregate (`num_group_cols == 0 && group_state_bufs.empty()` -> synthesize 1 default group).
  - Finalize ALL in-memory groups into `active_results` (`TupleDataCollection(output_types, &tracker)` via a reusable 1-row or batch `DataChunk`), then call `DestroyActiveGroups()` (destroying all aggregate states + `group_ht.Reset()` + `group_keys->Reset()`).
  - If `spilled`: flush all non-empty `sink_partitions` onto `pending_partitions` (`depth = 0`) and record spill bytes/runs.
  - Report telemetry, mark `finalized = true`.
- **Streaming `HashAggSource::GetData` & `Close()`**:
  - Drain `active_results` in `kStandardVectorSize` batches via `GatherRangeToChunk`.
  - When `active_results` is exhausted, pop next `PendingPartition` (`part`) from `pending_partitions`:
    - Read records from `part.file` in `DataChunk` batches (`batch_chunk` initialized with `spill_layout`, up to `kStandardVectorSize` rows) using `spill_layout.DeserializeRowToChunk(...)`.
    - Aggregate each batch using `seed = HashSeedForDepth(part.depth + 1)` into `group_keys` + `group_ht` + `group_state_bufs`:
      - **Partition-Freeze Recursive Skew Guard**: if `!part_frozen && group_keys->RowCount() > 1 && part.depth < kMaxPartitionDepth (4) && tracker.ShouldSpill(group_ht.NextGrowthBytes() + group_state_bytes)`:
        - Freeze `group_ht` for this partition (`part_frozen = true`), initialize `16` child `SequentialSpillFile`s at `depth + 1`, and route all subsequent unseen-group records in `part.file` directly to `children[PartitionOfHash(h)]` (while rows matching an already-frozen group still update it in place!).
    - When `part.file` finishes:
      - Unlink `part.file` immediately (`part.file.Reset()`).
      - Finalize all active groups into `active_results`, call `DestroyActiveGroups()`.
      - Flush and push any non-empty `children` onto `pending_partitions` at `part.depth + 1`.
      - Report telemetry and start streaming `active_results`!
  - `HashAggSource::Close()` calls `state_->Cleanup()`.

### 2.4 `HashJoin` — Compact Storage & Grace Hash Join Spill (`analytics_operators.hpp`, `operators/hash_join.cpp`)
- **Schemas & Compact Layouts**:
  - `key_layout`: `RowLayout(key_types)` (`k = build_keys.size()`).
  - `build_layout`: `RowLayout([key_types..., build_types...])` (`k` key cols + `b` build payload cols).
  - `probe_layout`: `RowLayout([key_types..., probe_types...])` (`k` key cols + `p` probe payload cols).
- **In-Memory Build Storage**:
  - `build_tuples` (`TupleDataCollection(build_layout, &tracker)`).
  - `build_ht` (`LinearProbingHashTable(&tracker)`): maps `key_hash -> head_row_id`.
  - `next_in_chain` (`std::vector<uint64_t>`): intrusive linked list of duplicate-key `row_id`s (`kNoNext = UINT64_MAX`), tracked in `tracker` (`tracked_aux_bytes`).
  - `build_matched` (`std::vector<uint8_t>`): allocated only when `build_outer == true`, tracked in `tracker`.
- **Build Phase (`HashJoinBuildSink::Consume` & `Finalize`)**:
  - Evaluate `build_keys` into `key_vecs`.
  - Assemble `combined_cols = [key_vecs..., chunk.data(0..b-1)]`.
  - For each row `r`:
    - If `RowHasNullKey(key_vecs, r)`:
      - If `!build_outer`: skip!
      - If `build_outer`:
        - If `spilled`: serialize row into `null_key_build_file`.
        - Else: append into `build_tuples`, push `kNoNext` to `next_in_chain` and `0` to `build_matched` (never insert into `build_ht`).
    - Non-null key:
      - Compute `h = key_layout.HashVectorTuple(key_vecs, r, seed0, &jsonb_scratch)`.
      - If `spilled`: serialize `combined_cols` row `r` via `build_layout.SerializeVectorTuple(...)` and append to `build_partitions[PartitionOfHash(h)]`.
      - Else:
        - Check `!spill_dir.empty() && build_tuples->RowCount() > 0 && tracker.ShouldSpill(build_ht.NextGrowthBytes() + 16)`:
          - If true -> `TransitionBuildToSpill()`:
            1. Open lazy `build_partitions[0..15]` (plus `null_key_build_file` if `build_outer`).
            2. Migrate every existing row `0 .. build_tuples->RowCount() - 1`:
               - Check if any key col `[0..k)` is NULL in bitmap: if so, append to `null_key_build_file`.
               - Else hash `build_layout.HashCompactRowRange(ptr, 0, k, seed0, &jsonb_scratch)` and append `SerializeRow(ptr)` to `build_partitions[PartitionOfHash(h)]`.
            3. Free `build_ht`, `build_tuples`, `next_in_chain`, `build_matched` immediately!
            4. Set `spilled = true` and spill current row `r`!
        - Otherwise append to `build_tuples`, insert/link into `build_ht` + `next_in_chain` (+ `build_matched` if `build_outer`).
        - Post-append `ShouldSpill()` check too (for wide varlen build rows).
  - `Finalize()`:
    - If `spilled`: flush all non-empty `build_partitions` and `null_key_build_file`, recording spill bytes/runs.
    - Report telemetry, set `build_finalized = true`.
- **Probe Phase (`HashJoinProbeOp` / `HashJoinProbeSink` / `HashJoinUnmatchedSource`)**:
  - **In-memory path (`!state_->spilled`)**:
    - Identical streaming behavior to today, upgraded to probe `build_ht` + `next_in_chain` and write build rows via `build_layout.WriteCompactRowToChunkAt(build_tuples->RowPtr(b_idx), k, b, dst, dst_row, build_offset)` (zero `Value` boxing!).
    - `HashJoinProbeOp::Close()` and `HashJoinUnmatchedSource::Close()` call `state_->Cleanup()` (freeing RAM and flushing telemetry on early `LIMIT`, cancel, or error).
  - **Spilled Grace Hash Join path (`state_->spilled`)**:
    - During `HashJoinProbeOp::Execute(input, output)` (used both standalone for `!build_outer` AND inside `HashJoinProbeSink` for `build_outer`):
      - Lazily initialize `state_->probe_partitions[0..15]` on first probe batch.
      - Evaluate `probe_keys` on `input`; assemble `combined_probe = [key_vecs..., input.data(0..p-1)]`.
      - For each probe row `r`:
        - Check `has_null = RowHasNullKey(key_vecs, r)`.
        - If `has_null` OR `state_->build_partitions[PartitionOfHash(h)].RecordCount() == 0`:
          - Guaranteed unmatched!
          - If `state_->join_type == JoinType::ANTI`: copy `input[r]` directly into `output`!
          - Else if `state_->probe_outer`: null-pad build cols and copy `input[r]` directly into `output`!
          - Else (`INNER`/`LEFT`/`SEMI`): skip immediately without spilling!
        - Else (non-null key AND non-empty matching build partition):
          - Serialize `combined_probe` row `r` via `probe_layout.SerializeVectorTuple(...)` and append to `state_->probe_partitions[p]`!
      - Set `output->SetCardinality(out_row); return OperatorResult::NEED_MORE_INPUT;`.
    - **Partition-Pair Join Draining**:
      - Shared helper `HashJoinState::PrepareSpilledPairs()` (called once at the start of `HashJoinProbeOp::Drain()` for `!build_outer`, or in `HashJoinProbeSink::Finalize()` for `build_outer`):
        - Flushes all non-empty `probe_partitions`, records their spill bytes/runs.
        - For `p = 0 .. 15`:
          - If `build_partitions[p].RecordCount() == 0`: reset both files (all probe rows already handled inline above!).
          - Else if `probe_partitions[p].RecordCount() == 0`:
            - If `build_outer`: push `{std::move(build_partitions[p]), empty probe file, depth=0}` onto `pending_pairs` so its build rows emit NULL-padded!
            - Else: unlink `build_partitions[p]` immediately!
          - Else: push `{std::move(build_partitions[p]), std::move(probe_partitions[p]), depth=0}` onto `pending_pairs`.
        - Clears `build_partitions` and `probe_partitions`.
      - Shared streaming partition driver `HashJoinProbeOp::NextSpilledOutputChunk(DataChunk* output)` (used by BOTH `HashJoinProbeOp::Drain()` and `HashJoinUnmatchedSource::GetData()`!):
        1. Maintains active partition state: loaded `build_tuples` + `build_ht` + `next_in_chain` (+ `build_matched` if `build_outer`), active `probe_reader` reading `probe_chunk` (`probe_layout`) in `kStandardVectorSize` batches, and an unmatched build cursor (when `build_outer`)!
        2. When loading a `PendingPair{build_file, probe_file, depth}`:
           - Stream `build_file` into `build_tuples` + `build_ht` + `next_in_chain` with `seed = HashSeedForDepth(depth + 1)`.
           - **Recursive Grace-Hash Skew Guard**: if `build_ht.Size() > 1 && depth < kMaxPartitionDepth (4) && tracker.ShouldSpill(build_ht.NextGrowthBytes() + 16)` (requiring `build_ht.Size() > 1` distinct keys so a single duplicated hot key never cascades pointlessly!):
             - Re-partition buffered + remaining `build_file` AND entire `probe_file` into `16` child pairs at `depth + 1` using `seed = HashSeedForDepth(depth + 1)`.
             - Handle empty-build child partitions immediately? Even cleaner: push any child pair with `child_build.RecordCount() > 0 || ((probe_outer || join_type == ANTI) && child_probe.RecordCount() > 0)` onto `pending_pairs`! When a pair with empty `child_build` is popped, every row of `child_probe` emits immediately as unmatched (NULL-padded for `probe_outer`, probe-only for `ANTI`) without building a hash table!
             - Unlink parent `build_file` and `probe_file` immediately and continue!
           - Once `build_file` is loaded, unlink `build_file` immediately!
        3. While `probe_reader` has rows (or current `probe_chunk` has active fan-out `HAVE_MORE_OUTPUT`):
           - Decode up to `kStandardVectorSize` rows from `probe_reader` into `spilled_probe_chunk_` (`probe_layout` -> columns `[0..k)` are pre-evaluated `probe_keys`, columns `[k..k+p)` are `probe_cols`!).
           - Probe `spilled_probe_chunk_` against the active `build_ht` using the EXACT same probe logic (handling `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `output_build_first`, and `residual_condition`!).
        4. When `probe_reader` finishes:
           - Unlink `probe_file` immediately!
           - Release `build_ht` & `next_in_chain` immediately!
           - If `build_outer`: stream all rows in `build_tuples` where `build_matched[i] == 0` padded with NULL probe cols!
           - Release `build_tuples` & `build_matched` immediately!
        5. After all `pending_pairs` finish:
           - If `build_outer` and `null_key_build_file.RecordCount() > 0`: stream `null_key_build_file` rows padded with NULL probe columns, then unlink `null_key_build_file`!
        6. Call `state_->Cleanup()` and return finished!

### 2.5 `NestedLoopJoin` — Compact Build Side (`analytics_operators.hpp`, `operators/nested_loop_join.cpp`)
- Replace `std::vector<std::vector<Value>> right_rows` with `RowLayout right_layout` + `std::unique_ptr<TupleDataCollection> right_tuples` tracked by `MemoryTracker`.
- Track `right_matched` in `MemoryTracker`, add `Close()` on `NestedLoopProbeOp` & `NestedLoopUnmatchedSource` + `~NestedLoopJoinState()` calling `Cleanup()` & `ReportTelemetry()`.
- Replace `WriteRowValuesToChunk(state_->right_rows[r_idx], ...)` with `state_->right_layout.WriteCompactRowToChunkAt(state_->right_tuples->RowPtr(r_idx), 0, right_cols, dst, dst_row, left_cols)` (zero `Value` boxing!).

---

## 3. Verification & Testing Plan

1. **Unit Tests (`tests/unit/p3_1b_r3_agg_join_test.cpp`)**:
   - New `RowLayout` methods (`HashVectorTuple`, `EqualCompactRowRangeToVectors`, `EqualCompactRowRanges`, `WriteCompactRowToChunkAt`, `SerializeVectorTuple`) across all 13 types, `CONSTANT`/`DICTIONARY` vectors, NULLs, and canonical PG equivalence.
   - `Pipeline::Execute()` & `Pipeline::PullNextChunk()` with a custom draining `PhysicalOperator` (including stacked draining operators, early `LIMIT` suppressing drain, and `Close()` on error/early stop).
2. **Integration Tests (`tests/integration/p3_1b_r3_agg_join_spill_test.cpp`)**:
   - `HashAgg` spilled (`work_mem = '64kB'`) vs in-memory (`64MB`) equivalence across `COUNT(*)`, `COUNT(col)`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`, `STRING_AGG`, multi-column `GROUP BY`, NULL/-0.0/NaN/`INTERVAL`/`JSONB` keys, 0-row grouped vs ungrouped, recursive partition-freeze skew split, early `LIMIT`, cancellation (`57014`), `EXPLAIN ANALYZE` `memory=`/`spill=`, zero `.spill` files, and `CurrentBytes() == 0`.
   - `HashJoin` Grace-Hash spilled (`work_mem = '64kB'`) vs in-memory (`64MB`) equivalence across **all 6 join types** (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), both `output_build_first` orientations (via table sizes / `LEFT` vs `RIGHT`), residual predicates (`ON a.k = b.k AND a.v < b.v`), NULL keys on both sides, duplicate/skewed keys, stacked two-level spilled joins (`(A JOIN B) JOIN C`), `work_mem` + `max_query_memory_bytes`, early `LIMIT`, suspended `ClosePortal()`, cancellation (`57014`), `EXPLAIN ANALYZE` telemetry, zero `.spill` files, and `CurrentBytes() == 0`.
   - `NestedLoopJoin` (`CROSS`, `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, 0-col pruned right side) correctness + `EXPLAIN ANALYZE` `memory=` + `CurrentBytes() == 0`.
3. **E2E Tests (`tests/e2e/test_p3_1b_agg_join_spill.py`)**:
   - Live TCP `psycopg3` tests running spilled `GROUP BY` (`HashAgg`) and spilled `INNER`/`LEFT`/`FULL` `HashJoin` under `SET work_mem = '64kB'`, verifying exact equivalence against `'64MB'` and `EXPLAIN ANALYZE` reporting `memory=` and `spill=`.

---

## 4. Builder Design Review Resolutions (Incorporated Before Implementation)

All 13 verified findings from the independent `pro` Builder Design Reviewer (`44bdbbd7-97a3-43cb-be72-fb059fb99393`) are adopted directly into the implementation:

1. **Cutoff-Indexed Pipeline `Drain()` (`P0 #1, #2, #3` + `P1 #8`)**:
   - Track cutoff index `drain_start_idx` / `stream_.drain_op_idx` instead of a binary `early_finished` flag so `Source -> op[0] -> Limit -> op[2](spilled HashJoin)` skips draining `< Limit` while still draining `>= Limit + 1`.
   - In `PullNextChunk`, handle `cur_drain + 1 == operators_.size()` directly (`out_chunk->Reference(...)`), `continue` into drain when `source_exhausted && source_chunk.size() == 0`, and advance `drain_op_idx = std::max(drain_op_idx, j + 1)` immediately when downstream `operators_[j]` returns `FINISHED`.
   - Reset `op_chunks[end .. op_idx]` in reverse order before every `Drain()` call to preserve zero-CoW `VectorBuffer` refcounts.
2. **`HashJoin` Spilled Probing & Ownership (`P0 #4, #5, #6` + `P1 #7, #9, #10, #11`)**:
   - Own `residual_condition`, `cand_chunk`, and `spilled_probe_chunk` on `HashJoinState` so BOTH `HashJoinProbeOp::Drain()` (`!build_outer`) and `HashJoinUnmatchedSource::GetData()` (`build_outer`) share the exact same spilled-partition probe engine (`HashJoinState::NextSpilledOutputChunk`).
   - Add `DataChunk::columns()` and factor probing to take `(std::span<const Vector> key_vecs, std::span<const Vector> probe_payload_vecs, DataChunk* output)` — zero key re-evaluation on `spilled_probe_chunk` (`[keys..., probe_payload...]`).
   - Add `RowLayout::DeserializeRowToChunkAt(..., dst_col_offset)` for `output_build_first == false` and `probe_outer` unmatched streaming.
   - When `state_->spilled && build_outer && probe_outer` (`FULL JOIN`), spill guaranteed-unmatched probe rows to `unmatched_probe_file` instead of accumulating unbounded `probe_output_chunks` in RAM.
   - Stream empty-probe `build_file` partitions (`build_outer`) directly in O(1) memory without loading a hash table; tighten recursive child keep predicate; guard `HashJoinProbeOp::Close()` / `NestedLoopProbeOp::Close()` against `!build_outer` / `!right_outer`; declare `tracker` first and `SequentialSpillFile`s before `Reader`s; preserve FIFO duplicate-key order via flat `KeyBucket{head, tail}` + `next_in_chain`.
3. **`HashAgg` & `NestedLoopJoin` Polish (`P1 #10` + `P2 #12, #13`)**:
   - Add post-append `ShouldSpill()` check in `HashAggSink` & `HashAggSource` (and `HashJoinBuildSink` without double-spilling row `r`), release `group_ht` before building `active_results`, keep `HashAggState`/`HashJoinState` default-constructible for existing unit tests, wire `(exec_ctx, telemetry, &node)` from `PipelineBuilder`, check `SQL_NULL` / `IsNull` first in all `RowLayout` vector helpers, and add `CheckCancelled()` in join candidate/unmatched loops.

