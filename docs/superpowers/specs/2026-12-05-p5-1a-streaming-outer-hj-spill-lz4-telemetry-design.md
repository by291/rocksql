# Phase 5.1a Design: Streaming `LEFT`/`FULL` HashJoin (`Drain()`), Spill LZ4 Compression & Lock-Free Telemetry

**Date**: 2026-12-05
**Status**: Hardened by Independent `pro` Design Builder Check (4/4 Findings Resolved) — Ready for User Approval
**Parent Roadmap**: [Executor v2 Roadmap & Refactoring](2026-12-05-executor-v2-roadmap-and-refactoring.md) (Phase 5.1a — Milestone 1/10)
**Resolves**: Bottleneck `E5-a` (Unbounded `LEFT`/`FULL` `HashJoin` output buffering, uncompressed spill I/O, per-chunk telemetry mutex contention)
**Depends On**: Phases 1–4 (All Complete)

---

## 1. Goals, Non-Goals & Guardrails

### Goals
Phase 5.1a hardens RockSQL's execution memory safety, spill I/O efficiency, and profiling overhead across three tightly scoped, independently verifiable pillars:

1. **Streaming `LEFT`/`FULL` `HashJoin` via `HashJoinProbeOp::Drain()`**:
   - Eliminate the unbounded, untracked `HashJoinState::probe_output_chunks` memory accumulation in `build_outer` (`LEFT`/`FULL`) joins by removing `HashJoinProbeSink`, `HashJoinProbeLocalSink`, `HashJoinUnmatchedSource`, and `HashJoinState::probe_output_chunks` altogether.
   - Route ALL `HashJoin` types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`) uniformly through streaming `HashJoinProbeOp::Execute` + post-EOF `HashJoinProbeOp::Drain`, across sequential execution, streaming portals (`PullNextChunk()`), `AdaptiveHashJoinSource` (AQE-3), and morsel-driven parallel pipelines (`ExecuteParallel`).
   - Unlock true streaming early termination for `LEFT`/`FULL JOIN ... LIMIT N` (stopping probe work as soon as `LIMIT` is satisfied instead of materializing the full join output first).
   - Eliminate redundant spill I/O for guaranteed-unmatched probe rows in spilled `FULL JOIN` (emit directly into `output` instead of spilling to `unmatched_probe_file`).

2. **64 KiB Block-Level LZ4 Compression in `SequentialSpillFile`**:
   - Add official `lz4` to `vcpkg.json` and link `lz4::lz4` via `find_package(lz4 CONFIG REQUIRED)` in `CMakeLists.txt`.
   - Upgrade `SequentialSpillFile` (`src/txn/spill_store.{hpp,cpp}`) to write self-contained framed blocks (`[flags: 1B][raw_len: 4B LE][stored_len: 4B LE][payload]`), compressing each flushed block (up to `kIoBufferBytes = 64 KiB` or oversized single record) with `LZ4_compress_default` and automatically falling back to an uncompressed raw frame (`flags = 0`) whenever compressed output is `>= raw_len`.
   - Preserve exact frame-boundary offsets for `CurrentWriteOffset()` and `NewRangeReader(start_offset, end_offset)` so multi-run external `Sort` continues operating on a single OS fd with zero interface breakage.
   - Expose Session GUC `enable_spill_compression` (`bool`, default `true`), track both on-disk compressed bytes (`spilled_bytes`) and logical pre-compression bytes (`spilled_uncompressed_bytes`), and surface compression savings cleanly in `EXPLAIN ANALYZE`.

3. **Lock-Free Stage-Local Telemetry Accumulators**:
   - Eliminate per-chunk `PipelineTelemetryTable::mu` mutex acquisitions in sequential `Pipeline::Execute()` and `Pipeline::PullNextChunk()` by accumulating `(actual_rows, elapsed_ms)` in stage-local counters and flushing **once** via RAII on stage exit / `CloseStream()` (matching the existing `ExecuteParallel` worker design).

### Non-Goals & Anti-Goals
- **Non-Goal**: Do NOT refactor `NestedLoopJoin`'s `build_outer` buffering or `SortedSpillStore` / `UndoSpillLog` compression in this milestone (keep scope laser-focused on `HashJoin` and `SequentialSpillFile`).
- **Non-Goal**: Do NOT change the `PhysicalSource`/`PhysicalOperator`/`PhysicalSink` parallel interfaces (`GlobalState`/`LocalState` belongs to Phase 5.4a).
- **Anti-Goal**: Never regress `EXPLAIN ANALYZE` existing string assertions (`(memory=... spill=... runs=...)`), AQE-1 empty-build short-circuit soundness when a `LEFT`/`FULL` join sits downstream of an `INNER`/`SEMI` join, or `MemoryManager` zero-leak invariants on early `LIMIT`, cancellation (`57014`), or error.

### Guardrails
- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Immutable `PhysicalPlanNode` invariant preserved (safe for `PlanCache` / PSP reuse).
- 100% SQL 3VL, `NULL`-key outer join preservation, `residual_condition`, `output_build_first` flip, `work_mem` Grace-Hash spill + recursive skew splitting, and `SERIALIZABLE` SSI semantics preserved.

---

## 2. Approaches Considered

### 2.1 Pillar 1 (`LEFT`/`FULL` HashJoin Streaming)
- **Approach 1 (Selected): Unified `HashJoinProbeOp` + `Drain()` with atomic `build_matched` array and coordinator post-parallel drain**
  - Deletes `HashJoinProbeSink`, `HashJoinProbeLocalSink`, `HashJoinUnmatchedSource`, `probe_output_chunks`, and `unmatched_probe_file`.
  - Uses a fixed-size `std::unique_ptr<std::atomic<uint8_t>[]>` (`build_matched_`, size `build_matched_count_`) allocated once on `HashJoinBuildSink::Finalize()` (and per spilled build partition) with read-before-write relaxed marking (`if (load(relaxed) == 0) store(1, relaxed)`), avoiding both per-worker bitmap copies and MESI cache-line ping-pong on hot build keys.
  - Parallel pipelines drain `build_outer` operators once on the coordinator into an extra worker-local sink (`CreateWorkerSinkFor`) after `RunParallel` joins, then combine uniformly via `CombineWorkerSinksInto`.
  - **Trade-off**: Requires updating `EmptyBuildGuard` to carry `guarded_op_idx` so upstream `INNER/SEMI` short-circuits still drain downstream `LEFT/FULL` joins; requires careful cleanup ownership in `HashJoinProbeOp::Close()`. Both are small, localized, and mathematically clean.
- **Approach 2 (Rejected): Keep `HashJoinProbeSink` + spill `probe_output_chunks` to disk when exceeding `work_mem`**
  - Avoids touching `Pipeline::ExecuteParallel` or `EmptyBuildGuard`, but adds unnecessary disk I/O for every large in-memory `LEFT JOIN`, retains an entire pipeline breaker, and still prevents `LEFT JOIN ... LIMIT N` early termination.

### 2.2 Pillar 2 (Spill Compression Library)
- **Approach B (Selected by User): Official `lz4` via `vcpkg.json` + `find_package(lz4 CONFIG REQUIRED)`**
  - Links `lz4::lz4` (`<lz4.h>`), using `LZ4_compress_default` and `LZ4_decompress_safe` on 64 KiB frames.
  - **Trade-off**: Adds one lightweight C library dependency to `vcpkg.json` and requires vcpkg manifest install, in exchange for battle-tested, SIMD-tuned LZ4 speed with zero custom codec maintenance.
- **Approach A (Not selected)**: Self-contained ~180-LOC C++20 LZ4 block codec (zero vcpkg change, but requires maintaining custom compression code).
- **Approach C (Not selected)**: Reuse existing `zlib` level 1 (3–5x slower compression throughput than LZ4).

### 2.3 Pillar 3 (Sequential Telemetry)
- **Single sensible approach**: Mirror `ExecuteParallel`'s proven `WorkerCleanupGuard` pattern in `Pipeline::Execute()` (stack-local counters + RAII flush guard) and `Pipeline::StreamState` (member counters flushed idempotently in `CloseStream()`). No alternatives offer comparable simplicity and zero hot-loop contention.

---

## 3. Pillar 1: Streaming `LEFT`/`FULL` HashJoin via `HashJoinProbeOp::Drain()`

### 3.1 State & Memory Accounting Changes (`src/execution/operators/join_operators.hpp` & `hash_join.cpp`)
1. **Atomic `build_matched` storage on `HashJoinState`**:
   - Replace `std::vector<uint8_t> build_matched` with:
     ```cpp
     std::unique_ptr<std::atomic<uint8_t>[]> build_matched;
     size_t build_matched_count = 0;
     ```
   - Provide helper methods on `HashJoinState`:
     - `void AllocateBuildMatched(size_t count)`: allocates zero-initialized `std::atomic<uint8_t>[count]` (using `std::make_unique<std::atomic<uint8_t>[]>(count)` + zero-init loop, since `std::atomic<uint8_t>` default-init in C++20 zero-initializes via value-init), sets `build_matched_count = count`, and calls `SyncAuxTrackedBytes()`.
     - `void MarkBuildMatched(uint64_t b_idx) const noexcept`:
       ```cpp
       auto& slot = build_matched[static_cast<size_t>(b_idx)];
       if (slot.load(std::memory_order_relaxed) == 0) {
         slot.store(1, std::memory_order_relaxed);
       }
       ```
     - `bool IsBuildMatched(uint64_t b_idx) const noexcept`: returns `build_matched[static_cast<size_t>(b_idx)].load(std::memory_order_relaxed) != 0`.
   - **`SyncAuxTrackedBytes()`**: replaces `build_matched.capacity() * sizeof(uint8_t)` with `static_cast<uint64_t>(build_matched_count) * sizeof(std::atomic<uint8_t>)`.
   - **`ReleaseInMemoryBuild()`**: resets `build_matched.reset(); build_matched_count = 0;` before `SyncAuxTrackedBytes()`.
   - **Allocation points**:
     - In-memory build path: allocate `state_->AllocateBuildMatched(build_tuples->RowCount())` **once** inside `HashJoinBuildSink::Finalize()` (when `!spilled && build_outer && build_tuples != nullptr`), NOT incrementally per row during `Consume()` / `CombineBuildStates()`. (During `Consume()` and `CombineBuildStates()`, `build_matched` is never read or written.)
     - Spilled Grace-Hash partition path (`HashJoinState::NextSpilledOutputChunk`, `LOAD_NEXT_PAIR` after loading `active_build_file` into `build_tuples`): call `AllocateBuildMatched(build_tuples->RowCount())` once when `build_outer` is true (before entering `PROBE_ACTIVE_PAIR`).
   - **Memory visibility across threads**: `ParallelExecutor::RunParallel()` performs a full mutex/CV join before returning to the coordinator. Therefore relaxed atomic stores from all probe workers are strictly happens-before the coordinator's post-parallel `Drain()` loads — zero data races under TSAN/C++20 memory model, zero fences in the hot probe loop.

2. **Deletions**:
   - Remove `HashJoinState::probe_output_chunks`, `HashJoinState::unmatched_probe_file`, `HashJoinState::unmatched_probe_reader`, `HashJoinState::SpillPhase::STREAM_UNMATCHED_PROBES`, and `HashJoinState::probe_finalized`.
   - Remove `HashJoinProbeLocalSink`, `HashJoinProbeSink`, and `HashJoinUnmatchedSource` from `join_operators.hpp` and `hash_join.cpp` (and `AdaptiveHashJoinSource::unmatched_source_` from `adaptive_join.cpp`).
   - Remove `local_build_matched_` parameter from `HashJoinProbeOp` constructor and `CloneForWorker()`. `HashJoinState::ProbeBatch()` no longer takes `std::vector<uint8_t>* build_matched_out` — it marks `this->MarkBuildMatched(b_idx)` directly whenever `build_outer && build_matched != nullptr`.

3. **Spilled `FULL JOIN` Unmatched Probe Fast Path (`PartitionSpilledProbeBatch`)**:
   - In `HashJoinProbeOp::PartitionSpilledProbeBatch()`, when `build_empty && state_->probe_outer`: emit the NULL-padded probe row **directly into `output`** for BOTH `RIGHT` and `FULL` joins (removing the `if (state_->build_outer)` branch that previously spilled to `unmatched_probe_file`).
   - In `HashJoinState::PrepareSpilledPairs()` and `NextSpilledOutputChunk()`: start directly in `SpillPhase::LOAD_NEXT_PAIR` (no `STREAM_UNMATCHED_PROBES` phase).

4. **`HashJoinProbeOp::Drain(DataChunk* output)` Unified State Machine**:
   - Add member fields to `HashJoinProbeOp`:
     - `bool in_mem_drain_started_ = false;`
     - `uint64_t in_mem_build_cursor_ = 0;`
   - Behavior of `HashJoinProbeOp::Drain(DataChunk* output)`:
     1. Reset `output`. If `state_ == nullptr || state_->closed`, return `OperatorResult::FINISHED`.
     2. **Spilled path (`state_->spilled`)**:
        - Applies to ALL join types (both `!build_outer` and `build_outer`!).
        - Calls `state_->NextSpilledOutputChunk(output)` (which calls idempotent `PrepareSpilledPairs()` on first invocation).
        - Returns `OperatorResult::FINISHED` on `SourceResult::FINISHED`, else `OperatorResult::HAVE_MORE_OUTPUT`.
     3. **In-memory `!build_outer` path**:
        - Immediately returns `OperatorResult::FINISHED` with 0 rows.
     4. **In-memory `build_outer` path (`!state_->spilled && state_->build_outer`)**:
        - On first entry (`!in_mem_drain_started_`):
          - Release hash index memory immediately (`state_->build_ht.Reset()`, swap-clear `key_buckets` and `next_in_chain`, `state_->SyncAuxTrackedBytes()`, `state_->ReportTelemetry()`), while keeping `build_tuples` and `build_matched` live.
          - Set `in_mem_drain_started_ = true; in_mem_build_cursor_ = 0;`.
        - Loop while `in_mem_build_cursor_ < build_count && out_row < kStandardVectorSize`:
          - Check `exec_ctx_->CheckCancelled()` every `kCancelCheckStride` rows (on cancel, call `state_->Cleanup()` and return error status).
          - Skip `b_idx` if `state_->IsBuildMatched(b_idx)`.
          - Otherwise write `build_tuples->RowPtr(b_idx)` columns `[k .. k + build_cols)` at `build_offset` and `NullPadChunkCols` at `probe_offset`, incrementing `out_row`.
        - If `out_row == 0`: call `state_->Cleanup()`, return `OperatorResult::FINISHED`.
        - Set `output->SetCardinality(out_row)`.
        - If `in_mem_build_cursor_ >= build_count`: call `state_->Cleanup()`, return `OperatorResult::FINISHED` (note: `Pipeline` forwards any non-empty `output` even on `FINISHED`!).
        - Otherwise return `OperatorResult::HAVE_MORE_OUTPUT`.
   - **`HashJoinProbeOp::Close()`**:
     - Releases `state_->Cleanup()` whenever `owns_shared_cleanup_ && state_ != nullptr` (no longer gated by `!state_->build_outer`, since `HashJoinUnmatchedSource` is gone and `HashJoinProbeOp` is the sole terminal owner of `state_`).
     - Worker clones keep `owns_shared_cleanup_ == false` so finishing workers never destroy shared `state_` while sibling workers are probing or before the coordinator drains.
   - Add `[[nodiscard]] bool NeedsParallelDrain() const noexcept` on `HashJoinProbeOp`: returns `state_ != nullptr && state_->build_outer && !state_->spilled`.

### 3.2 `PipelineBuilder` & `AdaptiveHashJoinSource` Wiring
- **`src/execution/pipeline_builder.cpp`** (both AQE-3 fallback path ~L1032 and standard `HASH_JOIN` path ~L1146):
  - Delete the `if (!state->build_outer) ... else emit_breaker(HashJoinProbeSink, HashJoinUnmatchedSource)` fork.
  - Lower `hj.children[1]` into `(out_source, out_operators, out_guards)` and append `HashJoinProbeOp` uniformly for ALL `JoinType`s!
  - Attach `EmptyBuildGuard` (for `INNER`/`SEMI` only) with `guarded_op_idx = out_operators->size()` (the index of the newly appended `HashJoinProbeOp`).
- **`src/execution/operators/adaptive_join.cpp`** (`AdaptiveHashJoinSource::EnsureInitialized()` ~L655):
  - Delete the `if (!hj_state_->build_outer)` / `else` fork and `unmatched_source_`.
  - Always wire `HashJoinProbeOp` onto `probe_pipeline_` and stream via `probe_pipeline_->PullNextChunk(chunk)` (which naturally executes `HashJoinProbeOp::Drain()` once `probe_side.source` exhausts).

### 3.3 `EmptyBuildGuard` Safety When Downstream of `INNER`/`SEMI` (`src/execution/pipeline.{hpp,cpp}`)
**Critical Correctness Invariant**: Consider `(build_t LEFT JOIN (inner_a INNER JOIN empty_b))`. The probe pipeline is:
`SeqScan(inner_a) -> [0: HashJoinProbeOp(INNER empty_b)] -> [1: HashJoinProbeOp(LEFT build_t)] -> Sink`.
If `empty_b` has 0 valid build keys, `EmptyBuildGuard` triggers at `guarded_op_idx = 0`. It MUST skip scanning `inner_a` (0 RocksDB seeks) AND skip `operators_[0]`, **but MUST NOT skip `operators_[1]::Drain()`**, because `LEFT build_t` must still emit every unmatched row of `build_t`!

- Extend `Pipeline::EmptyBuildGuard`:
  ```cpp
  struct EmptyBuildGuard {
    std::shared_ptr<HashJoinState> state;
    const PhysicalPlanNode* plan_node = nullptr;
    // Operator index of the guarded INNER/SEMI HashJoinProbeOp inside this
    // pipeline, or `kGuardWholePipeline` (`SIZE_MAX`) for dependency pipelines
    // whose entire sink produces 0 rows into the guarded probe stage.
    size_t guarded_op_idx = kGuardWholePipeline;
  };
  ```
- Replace `bool CheckEmptyBuildShortCircuit()` with `std::optional<size_t> FindEmptyBuildShortCircuitDrainStart()`:
  - Scans `empty_build_guards_` for triggered guards (`build_finalized && !spilled && (total_build_rows == 0 || build_ht.Empty())`).
  - Records `AqeActionFlags::EMPTY_BUILD_SKIP` on the triggered guard's `plan_node` (taking the **maximum** `drain_start` across all triggered guards in this pipeline: `SIZE_MAX` if any guard is `kGuardWholePipeline`, else `max(guard.guarded_op_idx + 1)`).
- Handling triggered short-circuit (`drain_start_opt.has_value()`):
  - **If `*drain_start_opt >= operators_.size()`** (the common case: whole dependency pipeline, or no downstream operators): jump directly to `sink_->Finalize()` (in `Execute()`) or `CloseStream(); return FINISHED` (in `PullNextChunk()`), identical to today.
  - **If `*drain_start_opt < operators_.size()`** (operators exist downstream of the triggered `INNER`/`SEMI` join, e.g., a downstream `LEFT`/`FULL` `HashJoinProbeOp`):
    - Close `source_` and `operators_[0 .. *drain_start_opt - 1]` immediately (0 RocksDB seeks).
    - In `Execute()`: skip the source pull loop and jump straight to the post-EOF drain loop starting at `drain_start_idx = *drain_start_opt` (followed by `sink_->Finalize()`).
    - In `PullNextChunk()`: initialize `stream_.op_chunks` (and `op_has_more`/`op_finished`), set `stream_.source_exhausted = true` and `stream_.drain_op_idx = *drain_start_opt`, and let the normal drain state machine emit any downstream unmatched build rows chunk-by-chunk!
    - Note: when `FindEmptyBuildShortCircuitDrainStart()` triggers, bypass `ExecuteParallel()` and run the sequential drain path directly (since the source is skipped with 0 rows).

### 3.4 Parallel Execution with `build_outer` `HashJoinProbeOp` (`src/execution/pipeline.cpp` & `src/execution/aqe_safety_gates.cpp`)
1. Remove `HashJoinProbeSink` from `CreateWorkerSinkFor`, `CombineWorkerSinksInto`, and `CanParallelizePipeline`.
2. `CanParallelizePipeline()` continues allowing in-memory `HashJoinProbeOp` (`!probe->IsSpilled()`) — now including `LEFT` and `FULL` joins automatically!
3. **Align AQE-3 parallel probe preservation (`src/execution/aqe_safety_gates.cpp`)**:
   - Remove the `child_build_outer` exclusion in `IsParallelSeqScanSubtree` (`L433-L438`) and the `hj_build_outer` exclusion in `ShouldPreserveParallelProbe` (`L457-L461`) so large parallelizable `LEFT`/`FULL` probe scans stay on native `Pipeline::ExecuteParallel()` identically to `INNER`/`RIGHT` (while still letting single-threaded or small-probe `LEFT`/`FULL` joins use `AdaptiveHashJoinSource` AQE-3 swap).
4. **Runtime Filter `seq_global->short_circuited` + `Drain()` Correctness Gate (`src/execution/pipeline.cpp`)**:
   - Helper `bool any_needs_drain` checks whether any operator in `operators_` is a `HashJoinProbeOp` with `NeedsParallelDrain() == true`.
   - When `seq_global->short_circuited` triggers in `Pipeline::ExecuteParallel()` (e.g., a parallel `LEFT JOIN` whose build had all-NULL join keys pushed an `AlwaysFalse` Runtime Filter onto `PhysicalSeqScan`, or an empty build with `enable_aqe = off`):
     - Close `seq_global` and `source_` immediately without spawning pool workers (`workers_used` is not incremented past 1).
     - **If `!any_needs_drain`**: keep the existing fast path straight to `sink_->Finalize()` (closing `operators_` first).
     - **If `any_needs_drain`**: run the sequential coordinator post-EOF drain loop from `op_idx = 0 .. operators_.size()` pushing drained unmatched build rows directly into `sink_->Consume(...)` (matching sequential `PhysicalSeqScan`'s `rf_short_circuited_` semantics 100% identically), close `operators_`, then call `sink_->Finalize()`.
5. **Normal parallel post-probe drain (`RunParallel` completed)**:
   - After `RunParallel(...)` succeeds and all workers have unwound (and `seq_global`/`cte_global`/`worker_stages` are closed, **BEFORE** calling `operators_[i]->Close()` on the coordinator's operators and **BEFORE** `CombineWorkerSinksInto`):
   - If `any_needs_drain`:
     - Create one fresh `std::unique_ptr<PhysicalSink> drain_sink = CreateWorkerSinkFor(sink_.get())`.
     - Allocate reusable `drain_op_chunks` for `operators_` and run the exact same post-EOF drain loop (`for op_idx = 0 .. operators_.size()`):
       - Calls `operators_[op_idx]->Drain(&out_chunk)` (timed into local coordinator telemetry accumulators).
       - Pushes non-empty drained chunks through `operators_[op_idx + 1 .. end]` into `drain_sink->Consume(...)` (handles arbitrarily chained `LEFT`/`FULL` joins + downstream `Filter`/`Projection`!).
       - Honors `exec_ctx_->CheckCancelled()` and `SinkResult::FINISHED` early cutoff cleanly.
     - Append `std::move(drain_sink)` onto `worker_sinks` so `CombineWorkerSinksInto(sink_.get(), &worker_sinks)` merges matched worker rows AND unmatched drained rows uniformly across EVERY supported sink (`HashAggSink`, `SortSink`, `TopNSink`, `DistinctSink`, `HashJoinBuildSink`, `QueryResultSink`) without requiring any sink to handle pre-populated coordinator state!
   - Close coordinator `operators_` and `source_` right after the drain pass (still strictly inside RAII/cleanup scope on error).

---

## 4. Pillar 2: 64 KiB Frame-Level LZ4 Compression in `SequentialSpillFile`

### 4.1 Build & Dependency Integration
- **`vcpkg.json`**: add `"lz4"` to `"dependencies"`.
- **`CMakeLists.txt`**:
  - Add `find_package(lz4 CONFIG REQUIRED)`.
  - Link `lz4::lz4` under `PRIVATE` of `rocksql_core` (only `src/txn/spill_store.cpp` includes `<lz4.h>`, keeping headers clean).

### 4.2 On-Disk Framed Format (`src/txn/spill_store.{hpp,cpp}`)
Every `Flush()` (or oversized single-record write) writes **one self-contained frame** to `fd_`:

```
+---------------+-------------------+----------------------+--------------------------+
| flags (1 B)   | raw_len (4 B LE)  | stored_len (4 B LE)  | payload (stored_len B)   |
+---------------+-------------------+----------------------+--------------------------+
```

- `kFrameHeaderBytes = 9`
- `kFrameFlagRaw = 0x00`: `payload` is verbatim uncompressed record stream (`stored_len == raw_len`).
- `kFrameFlagLz4 = 0x01`: `payload` is an LZ4 block compressed via `LZ4_compress_default(src, dst, raw_len, max_dst)` (`0 < stored_len < raw_len`).
- `kMaxFrameRawBytes = 256ULL * 1024ULL * 1024ULL` (256 MiB — strictly below `LZ4_MAX_INPUT_SIZE` and prevents corrupted-header multi-GiB `vector::resize` OOMs while easily accommodating wide oversized records).
- **Record size limit in `AppendRecord`**: enforce `payload.size() <= kMaxFrameRawBytes - 4` so `rec_size = 4 + payload.size()` can never overflow `uint32_t` or exceed `kMaxFrameRawBytes` / `LZ4_MAX_INPUT_SIZE`.
- **Inner record encoding (inside the uncompressed frame buffer)** stays identical to today:
  `[payload_len: uint32 LE][payload_bytes]` repeated sequentially until `raw_len`.
- **Automatic raw fallback**:
  - When `enable_compression_ == false`, OR `raw_len == 0`, OR `LZ4_compress_default` returns `<= 0` or `>= static_cast<int>(raw_len)`, emit a raw frame (`flags = 0x00`, `stored_len = raw_len`).
  - Guarantees worst-case space overhead on incompressible data is strictly bounded to 9 bytes per 64 KiB frame (`< 0.015%`).
- **Oversized single records (`rec_size > kIoBufferBytes`)**:
  - First `Flush()` any buffered records in `write_buf_` into their own frame.
  - Assemble the single oversized record (`[payload_len: 4B LE][payload_bytes]`) and write it as one self-contained frame (LZ4-compressed if enabled and strictly smaller than `rec_size`; otherwise raw).
  - Roll back with `FtruncateAll(fd_, start_offset)` on partial `pwrite` failure (preserving existing crash/ENOSPC boundary safety).
- **Exact `Sort` `NewRangeReader(start_offset, end_offset)` compatibility**:
  - `CurrentWriteOffset()` returns `flushed_disk_bytes_` when `write_buf_.empty()`. (Add a precondition / defensive `Flush()` note: `SortSink::FlushInMemoryRun` and `CompactRunsIfNeeded` always call `Flush()` at the end of every run, so `start_offset` and `end_offset` are ALWAYS exact on-disk frame boundaries!)
  - To guarantee `CurrentWriteOffset()` can never return a misleading mid-frame estimate if called with buffered bytes, document clearly that `CurrentWriteOffset()` reflects exact on-disk frame boundary after `Flush()`, and in `SortSink` assert/ensure `Flush()` precedes `end_offset` capture (already true).
- **Buffered `Reader` Decoding & Corruption Safety**:
  - `SequentialSpillFile::Reader` owns:
    - `detail::PreadBuffer reader_;` (reading compressed bytes strictly from `[start_offset, end_offset)`)
    - `std::vector<uint8_t> compressed_buf_;` (reusable scratch buffer for reading frame payloads)
    - `std::vector<uint8_t> frame_buf_;` (decompressed current frame bytes)
    - `size_t frame_pos_ = 0;`
    - `size_t frame_len_ = 0;`
  - On `Advance()`:
    1. If `frame_pos_ == frame_len_`:
       - If `PreadBufAtEof(reader_)`, set `valid_ = false; return;`.
       - Read 9-byte frame header (`flags`, `raw_len`, `stored_len`) via `PreadBufReadExact`.
       - Validate **before any allocation**:
         - `flags == kFrameFlagRaw || flags == kFrameFlagLz4`
         - `raw_len > 0 && raw_len <= kMaxFrameRawBytes`
         - `stored_len <= PreadBufRemaining(reader_)` (rejects truncated/corrupted frame lengths before `resize()`)
         - If `flags == kFrameFlagRaw`: `stored_len == raw_len`
         - If `flags == kFrameFlagLz4`: `stored_len > 0 && stored_len < raw_len`
         - Reject any violation with `Status::Error(SqlState::INTERNAL_ERROR, ...)`.
       - If `flags == kFrameFlagRaw`: resize `frame_buf_` to `raw_len` and read `raw_len` bytes directly via `PreadBufReadExact`.
       - If `flags == kFrameFlagLz4`: resize `compressed_buf_` to `stored_len`, read `stored_len` bytes via `PreadBufReadExact`, resize `frame_buf_` to `raw_len`, call `LZ4_decompress_safe(...)`, and verify return value `== static_cast<int>(raw_len)`.
       - Reset `frame_pos_ = 0; frame_len_ = raw_len;`.
    2. Validate `frame_pos_ + 4 <= frame_len_`, decode `payload_len`, validate `frame_pos_ + 4 + payload_len <= frame_len_`, copy into `cur_payload_`, advance `frame_pos_`, set `valid_ = true`.
- **Byte Accounting Accessors on `SequentialSpillFile`**:
  - `TotalDiskBytes()` -> `flushed_disk_bytes_` (actual compressed bytes written to disk).
  - `TotalUncompressedBytes()` -> `logical_uncompressed_bytes_` (total uncompressed bytes across all flushed frames: sum of `raw_len`).
  - Constructor & `Configure`:
    ```cpp
    SequentialSpillFile(std::string spill_dir, std::string file_prefix,
                        bool enable_compression = true);
    void Configure(std::string spill_dir, std::string file_prefix,
                   bool enable_compression = true) noexcept;
    ```
  - `InitSpillPartitionFiles` and `SpillPartitionSet::Init` (`src/execution/spill_partition_set.hpp`) accept `bool enable_compression = true` and forward it to `SequentialSpillFile`.

### 4.3 Session GUC `enable_spill_compression` & Spill Compression Telemetry
1. **Session GUC (`enable_spill_compression`, default `true`)**:
   - Stored on `SessionGucs` (NOT `OptimizerConfig`, so toggling compression does not invalidate cached query plans).
   - Wired into `SET` / `SET LOCAL` / `RESET` / `RESET ALL` / `SHOW` in `src/server/session_guc.cpp` (following `enable_aqe` exactly).
   - Added to `ExecContext` (`bool enable_spill_compression = true;`), propagated from ALL session and nested execution context construction sites:
     - `BuildEffectiveExecContext` (`src/server/session_internal.hpp`) called by `session.cpp`, `session_ddl.cpp` (including `Analyze`), `session_alter_table.cpp`, and `session_streaming.cpp`.
     - `MakeEffectiveExecContext` (`src/execution/pipeline_builder.cpp`).
     - `SubqueryExecutor` (`src/execution/expr/subquery_executor.cpp`: both `uncorr_ctx` and `row_ctx`).
   - All execution operators owning `SequentialSpillFile`s pass `bool compress = (exec_ctx == nullptr || exec_ctx->enable_spill_compression)` when creating/configuring files:
     - `Sort`, `TopN`, `PartitionedTopN`, `Distinct`, `HashAgg`, `HashJoin`, `PhysicalStreamAgg`, `MergeJoinSource`, `SetOp`, `Window`, `CteMaterialize`, `RecursiveUnion`, and `UpdatePlanBuffer` (extend `UpdatePlanBuffer`'s constructor with trailing `bool enable_spill_compression = true`, passed from `PhysicalUpdate::exec_ctx_`).
2. **MemoryTracker & Telemetry**:
   - `MemoryTracker::RecordSpill(uint64_t disk_bytes, uint32_t runs = 1, uint64_t uncompressed_bytes = 0)`:
     - Tracks `spilled_bytes_ += disk_bytes`, `spill_count_ += runs`, and `spilled_uncompressed_bytes_ += (uncompressed_bytes > 0 ? uncompressed_bytes : disk_bytes)`.
     - Operators pass `sf.TotalDiskBytes(), 1, sf.TotalUncompressedBytes()` (and for multi-run `Sort`, pass deltas `end_offset - start_offset` and `end_uncompressed - start_uncompressed`).
   - `OperatorTelemetry` (`src/planner/physical_plan.hpp`): add `uint64_t spilled_uncompressed_bytes = 0;`.
   - `PipelineTelemetryTable::RecordMemoryStats(..., uint64_t spilled_uncompressed_bytes_delta = 0)` and `ReportSpillTelemetry(...)` propagate delta-only `spilled_uncompressed_bytes` idempotently.
   - All direct spill-telemetry forwarders that bypass `ReportSpillTelemetry` (`SortSink::CombineWorkerSinks` in `sort.cpp`, `TopNState::ReportTelemetry` in `topn.cpp`, `PartitionedTopNState::ReportTelemetry` in `partitioned_topn.cpp`) must also forward `spilled_uncompressed_bytes`.
   - `Planner::FormatExplain` (`src/planner/explain.cpp`):
     - When `tel->spilled_bytes > 0`:
       - If `tel->spilled_uncompressed_bytes > tel->spilled_bytes`: format `(memory={} spill={} runs={} raw={})` — note `memory=... spill=... runs=...` remains a contiguous prefix so ALL existing `EXPLAIN ANALYZE` substring assertions remain 100% intact!
       - Otherwise: format `(memory={} spill={} runs={})` identically to today.

---

## 5. Pillar 3: Lock-Free Stage-Local Telemetry Accumulators

### 5.1 Sequential `Pipeline::Execute()` (`src/execution/pipeline.cpp`)
- Define a small private struct `Pipeline::LocalTelemetry`:
  ```cpp
  struct LocalTelemetry {
    uint64_t src_rows = 0;
    double src_ms = 0.0;
    std::vector<uint64_t> op_rows;
    std::vector<double> op_ms;
    double sink_ms = 0.0;
    bool flushed = false;
  };
  ```
- At the top of `Pipeline::Execute()` (when `telemetry_ != nullptr`):
  - Initialize `LocalTelemetry local` (`op_rows.assign(operators_.size(), 0)`, `op_ms.assign(operators_.size(), 0.0)`) and attach an RAII flush guard `~LocalTelemetryFlushGuard()` that calls `FlushLocalTelemetry(&local)` **once** on scope exit (whether normal finish, empty-build short-circuit, early `LIMIT`, cancellation, or runtime error).
  - `PushThroughOperators(...)` receives `LocalTelemetry* local_tel` and accumulates directly into `local_tel->op_rows[op_idx]`, `local_tel->op_ms[op_idx]`, and `local_tel->sink_ms` with **zero mutex locks**.
  - Source `GetData`, operator `Drain`, and `sink_->Finalize()` similarly accumulate into `local` with zero mutex locks.
  - `FlushLocalTelemetry` acquires `PipelineTelemetryTable::mu` **once** (via a new `PipelineTelemetryTable::BatchAddStats(...)` or single locked pass) to commit all non-zero stage deltas!

### 5.2 Streaming `Pipeline::PullNextChunk()` (`src/execution/pipeline.{hpp,cpp}`)
- Embed `LocalTelemetry local_tel` inside `Pipeline::StreamState` (initialized once when `stream_.initialized` transitions to `true` and `telemetry_ != nullptr`).
- Every `GetData`, `Execute`, and `Drain` step inside `PullNextChunk()` accumulates into `stream_.local_tel` with zero mutex locks.
- `Pipeline::CloseStream()` flushes `stream_.local_tel` **once** (idempotently guarded by `local_tel.flushed`) before marking `stream_.closed = true`. Because `CloseStream()` is always called on `FINISHED`, error, cancellation, explicit close, and `~Pipeline()`, telemetry is never lost and never double-counted.
- `ExecuteParallel()` coordinator drain pass (when `any_needs_drain == true`) also uses a stack-local `LocalTelemetry` with the same RAII flush guard.

### 5.3 `PipelineTelemetryTable::AddStatsBatch`
- Add a single-lock batch commit method on `PipelineTelemetryTable`:
  ```cpp
  struct StatDelta {
    const PhysicalPlanNode* node = nullptr;
    uint64_t rows = 0;
    double elapsed_ms = 0.0;
  };
  void AddStatsBatch(std::span<const StatDelta> deltas);
  ```
- Acquires `mu` once per pipeline stage (or once per parallel worker exit in `WorkerCleanupGuard`), eliminating $O(\text{batches} \times \text{operators})$ lock acquisitions during `EXPLAIN ANALYZE`.

---

## 6. Verification Plan & Test Coverage

1. **Unit Tests**:
   - `tests/unit/spill_store_test.cpp`:
     - LZ4 compressed round-trip (highly compressible repetitive payloads verify `TotalDiskBytes() < TotalUncompressedBytes()`).
     - Incompressible random payloads automatically fall back to raw frames (`flags = 0`) without error or >9B/block bloat.
     - Compression disabled (`enable_compression = false`) round-trip and exact `TotalDiskBytes() >= TotalUncompressedBytes()`.
     - Oversized single records (`> 64 KiB`, both compressible and incompressible) mixed with normal records.
     - Multi-run `NewRangeReader(start_offset, end_offset)` slicing across compressed runs in a single `SequentialSpillFile` (mirroring external `Sort`).
     - Truncated/corrupted frame header and corrupted LZ4 payload return clean `Status::Error` without UB or buffer over-read.
   - New `tests/unit/phase5_1a_exec_hardening_test.cpp`:
     - Streaming `LEFT` / `FULL` `HashJoin` `Drain()` unit tests: `build_outer` with empty build, empty probe, all-NULL keys, duplicate keys, `residual_condition`, `output_build_first = false`, and early `LIMIT` verifying probe stops early without materializing remaining rows.
     - `EmptyBuildGuard` downstream of `INNER` -> `LEFT` chain: verifies `INNER` probe scan is skipped (0 rows scanned) while downstream `LEFT` still emits 100% of unmatched build rows.
     - Lock-free `Pipeline` telemetry tests: exact `actual_rows` / `elapsed_ms` match on `Execute()`, `PullNextChunk()` (normal completion, early `LIMIT`, early `CloseStream()`), and `ExecuteParallel()`.

2. **Integration Tests (`tests/integration/phase5_1a_integration_test.cpp`)**:
   - Large `LEFT JOIN` and `FULL JOIN` with tight `MemoryManager` / `work_mem`: verifies constant bounded memory during probing (no `probe_output_chunks` blowup) and exact results across sequential, parallel (`max_parallel_workers_per_gather = 4`), streaming portal (`PullNextChunk`), AQE-3 swapped build/probe, and spilled Grace-Hash paths.
   - Chained `LEFT JOIN` (`a LEFT JOIN (b LEFT JOIN c)` and `a LEFT JOIN (b INNER JOIN empty_c)`) under both sequential and parallel execution + `enable_aqe = on/off`.
   - Parallel `LEFT JOIN` whose build has all-NULL join keys (triggering `SeqScanGlobalState::short_circuited` via `AlwaysFalse` Runtime Filter) and empty build with `enable_aqe = off`, verifying 100% of unmatched build rows are drained correctly.
   - `LEFT JOIN ... LIMIT 5` and `FULL JOIN ... LIMIT 5` streaming early termination.
   - `SET enable_spill_compression = on/off`, `SHOW enable_spill_compression`, `RESET enable_spill_compression`, `SET LOCAL` rollback semantics; `EXPLAIN ANALYZE` verifying `spill=... runs=... raw=...` when compression saves disk space on spilled `Sort`, `HashAgg`, `HashJoin`, and `Distinct`, and verifying disk bytes shrink significantly vs `enable_spill_compression = off`.

3. **Full Regression Suite**:
   - `ctest -LE e2e` (all unit + integration + sqllogictest suites) and `ctest -L e2e` (live TCP pytest suite) pass with zero regressions.
