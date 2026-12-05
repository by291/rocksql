# Phase 5.1a Implementation Plan: Streaming `LEFT`/`FULL` HashJoin (`Drain()`), Spill LZ4 Compression & Lock-Free Telemetry

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate unbounded `LEFT`/`FULL` `HashJoin` memory buffering via streaming `HashJoinProbeOp::Drain()`, add 64 KiB frame-level LZ4 compression (`enable_spill_compression`) to `SequentialSpillFile`, and remove per-chunk telemetry mutex locking on sequential and streaming `Pipeline` paths.

**Architecture:** Pillar 1 deletes `HashJoinProbeSink` / `HashJoinUnmatchedSource` / `probe_output_chunks` and routes all `HashJoin` types uniformly through `HashJoinProbeOp::Execute + Drain` backed by a fixed-size atomic `build_matched` array and coordinator post-parallel draining. Pillar 2 adds official `lz4` via `vcpkg.json` and frames every flushed 64 KiB block in `SequentialSpillFile` with a 9-byte header and automatic raw fallback, preserving exact `NewRangeReader` frame offsets for multi-run `Sort`. Pillar 3 mirrors `ExecuteParallel`'s worker-local telemetry accumulators on sequential `Execute()` and `PullNextChunk()` via `PipelineTelemetryTable::AddStatsBatch`.

**Tech Stack:** C++20, CMake, vcpkg (`lz4::lz4`), RocksDB, GoogleTest, pytest + psycopg.

**Spec:** [2026-12-05-p5-1a-streaming-outer-hj-spill-lz4-telemetry-design.md](../specs/2026-12-05-p5-1a-streaming-outer-hj-spill-lz4-telemetry-design.md)

## Global Constraints

- **Code style (explicit repository convention):** Preserve clean logical blank lines separating distinct phases/guards inside functions, and write clear, thorough comments explaining invariants, lifetime/ownership rules, and non-obvious edge cases on every new/modified type, method, and control-flow branch.
- **Compiler warnings:** `0` warnings under `-Wall -Wextra -Wpedantic` across all targets.
- **Dependency change:** Add ONLY `"lz4"` to `vcpkg.json` and link `lz4::lz4` `PRIVATE` to `rocksql_core` (`<lz4.h>` included only in `src/txn/spill_store.cpp`).
- **Plan immutability & GUC isolation:** `enable_spill_compression` lives on `SessionGucs` (NOT `OptimizerConfig`) so toggling it never invalidates cached plans; `PhysicalPlanNode` remains immutable.
- **`EXPLAIN ANALYZE` backward compatibility:** Existing `(memory=... spill=... runs=...)` substring remains intact; `raw=...` is appended only when `spilled_uncompressed_bytes > spilled_bytes`.
- **Memory & FD teardown safety:** Zero leaked bytes in `MemoryManager` and zero orphaned `.spill` files on normal finish, early `LIMIT`, cancellation (`57014`), or error; never `git push`.

## Review Focus

1. **Parallel `LEFT JOIN` with `AlwaysFalse` Runtime Filter (`seq_global->short_circuited`)**: When build has all-NULL keys (or empty build with `enable_aqe = off`), `Pipeline::ExecuteParallel` must NOT skip `HashJoinProbeOp::Drain()` or silently drop unmatched build rows — pinned in Task 3 & Task 5 tests.
2. **Chained `INNER (empty)` -> `LEFT` with AQE-1 `EmptyBuildGuard`**: Triggering `EmptyBuildGuard` on an upstream `INNER`/`SEMI` join must skip the probe scan (0 RocksDB seeks) while still draining downstream `LEFT`/`FULL` `HashJoinProbeOp`s — pinned in Task 3 & Task 5 tests.
3. **Corrupt / truncated compressed spill frame header (`raw_len` / `stored_len` attack)**: `SequentialSpillFile::Reader::Advance()` must validate `stored_len <= PreadBufRemaining(reader_)` and `raw_len <= kMaxFrameRawBytes` strictly BEFORE any `vector::resize()` so corrupt headers return `Status::Error` without multi-GiB OOM — pinned in Task 1 tests.
4. **Early `CloseStream()` / early `LIMIT` / error during `PullNextChunk()`**: `StreamState::local_tel` must flush exactly once via idempotent `CloseStream()` (never double-counted on subsequent `CloseStream()` or `~Pipeline()`, never lost on early abort) — pinned in Task 4 tests.
5. **Chained `LEFT JOIN` in parallel pipeline (`a LEFT JOIN (b LEFT JOIN c)`)**: Drained unmatched rows from `op[0]` must pass through `op[1]::Execute()` (marking `op[1]`'s `build_matched`) before `op[1]::Drain()` runs, and all drained rows must combine cleanly into every supported parallel sink (`HashAgg`, `Sort`, `TopN`, `Distinct`, `HashJoinBuild`, `QueryResult`) — pinned in Task 3 & Task 5 tests.

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `vcpkg.json`, `CMakeLists.txt` | Add `lz4` dependency (`find_package(lz4 CONFIG REQUIRED)`, link `lz4::lz4` `PRIVATE`), register new unit/integration test files |
| `src/txn/spill_store.{hpp,cpp}` | Framed 64 KiB LZ4/raw codec in `SequentialSpillFile` + `Reader`, `kMaxFrameRawBytes`, `TotalUncompressedBytes()`, corruption validation |
| `src/execution/memory_manager.{hpp,cpp}` | Track `spilled_uncompressed_bytes_` in `MemoryTracker::RecordSpill` |
| `src/execution/spill_partition_set.hpp` | Forward `enable_compression` in `InitSpillPartitionFiles` / `SpillPartitionSet::Init`, forward `spilled_uncompressed_bytes` in `ReportSpillTelemetry` |
| `src/planner/physical_plan.hpp`, `src/planner/explain.cpp` | Add `OperatorTelemetry::spilled_uncompressed_bytes` and conditional `raw=...` formatting |
| `src/execution/exec_context.hpp`, `src/server/{session.hpp,session_internal.hpp,session.cpp,session_ddl.cpp,session_alter_table.cpp,session_guc.cpp,session_streaming.cpp}`, `src/execution/expr/subquery_executor.cpp` | Add & propagate `enable_spill_compression` GUC (`SET`/`SET LOCAL`/`RESET`/`RESET ALL`/`SHOW`) across all execution contexts |
| `src/execution/operators/{sort,topn,partitioned_topn,distinct,hash_agg,hash_join,stream_agg,merge_join,set_op,window,cte,update}.cpp`, `src/execution/operators/update_plan_buffer.{hpp,cpp}` | Pass `enable_spill_compression` to all `SequentialSpillFile` instances and report uncompressed spill bytes |
| `src/execution/operators/join_operators.hpp`, `src/execution/operators/hash_join.cpp`, `src/execution/operators/adaptive_join.cpp` | Atomic `build_matched`, unified `HashJoinProbeOp::Drain()`, direct unmatched probe emission on spilled `FULL JOIN`, delete `HashJoinProbeSink`/`HashJoinProbeLocalSink`/`HashJoinUnmatchedSource`/`probe_output_chunks`/`unmatched_probe_file` |
| `src/execution/pipeline_builder.cpp`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/aqe_safety_gates.cpp` | Uniform `HashJoinProbeOp` lowering, `EmptyBuildGuard::guarded_op_idx`, parallel `short_circuited` + post-parallel `drain_sink`, `aqe_safety_gates` `LEFT`/`FULL` parallel alignment, `PipelineTelemetryTable::AddStatsBatch`, stage-local `LocalTelemetry` for `Execute()` and `PullNextChunk()` |
| `tests/unit/spill_store_test.cpp`, `tests/unit/phase5_1a_exec_hardening_test.cpp`, `tests/integration/phase5_1a_integration_test.cpp`, `tests/e2e/test_phase5_1a_exec_hardening.py` | Unit, embedded integration, and live-wire E2E verification |

---

### Task 1: `lz4` Dependency & 64 KiB Framed LZ4 Compression in `SequentialSpillFile`

**Files:**
- Modify: `vcpkg.json`
- Modify: `CMakeLists.txt`
- Modify: `src/txn/spill_store.hpp:408-505`
- Modify: `src/txn/spill_store.cpp:1352-1567`
- Test: `tests/unit/spill_store_test.cpp`

**Interfaces:**
- Consumes: `lz4::lz4` (`<lz4.h>`: `LZ4_compress_default`, `LZ4_decompress_safe`, `LZ4_compressBound`)
- Produces:
  - `SequentialSpillFile::kFrameHeaderBytes = 9`, `kFrameFlagRaw = 0x00`, `kFrameFlagLz4 = 0x01`, `kMaxFrameRawBytes = 256ULL * 1024ULL * 1024ULL`
  - `SequentialSpillFile(std::string spill_dir, std::string file_prefix, bool enable_compression = true)`
  - `void Configure(std::string spill_dir, std::string file_prefix, bool enable_compression = true) noexcept`
  - `[[nodiscard]] uint64_t TotalUncompressedBytes() const noexcept`
  - `[[nodiscard]] bool compression_enabled() const noexcept`

- [ ] **Step 1: Add `lz4` to `vcpkg.json` and `CMakeLists.txt` and verify reconfigure builds cleanly**

Add `"lz4"` to `vcpkg.json`, add `find_package(lz4 CONFIG REQUIRED)` and `lz4::lz4` (`PRIVATE` on `rocksql_core`) in `CMakeLists.txt`, and reconfigure CMake (running outside sandbox if vcpkg downloads `lz4`).

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: PASS (0 warnings, `lz4::lz4` linked).

- [ ] **Step 2: Write failing unit tests in `tests/unit/spill_store_test.cpp`**

Add tests exercising:
1. `SequentialSpillFileLz4CompressionSavesDiskBytes`: write 2,000 repetitive records with `enable_compression = true`, `Flush()`, verify `TotalDiskBytes() < TotalUncompressedBytes() / 2`, read back all 2,000 records byte-for-byte via `NewReader()`.
2. `SequentialSpillFileIncompressibleFallbackToRaw`: write pseudo-random incompressible bytes with `enable_compression = true`, verify round-trip equality and `TotalDiskBytes() <= TotalUncompressedBytes() + 64` (raw fallback, no bloat).
3. `SequentialSpillFileCompressionDisabledMode`: write repetitive records with `enable_compression = false`, verify `TotalDiskBytes() >= TotalUncompressedBytes()` (9-byte header per frame) and exact round-trip.
4. `SequentialSpillFileOversizedCompressedAndIncompressibleRecords`: interleave normal records with `> 64 KiB` compressible (200 KiB repetitive) and incompressible (100 KiB PRNG) single records, verifying exact round-trip and compression savings on the repetitive oversized record.
5. `SequentialSpillFileCompressedMultiRunRangeReader`: write 3 runs separated by `Flush()` recording `[start_offset, end_offset)` via `CurrentWriteOffset()` (mirroring external `Sort`), read each run independently and concurrently via `NewRangeReader(start, end)`.
6. `SequentialSpillFileCorruptFrameRejectedBeforeAllocation`: corrupt a spill file on disk in three ways — (a) invalid `flags = 0x7F`, (b) `raw_len = 0xFFFFFFFF` (exceeds `kMaxFrameRawBytes`) and `stored_len = 0x7FFFFFFF` (exceeds remaining bytes), (c) bit-flipped LZ4 payload — verifying `NewReader()` / `Next()` latches `!status().ok()` (`INTERNAL_ERROR`) without crashing or OOMing.
7. `SequentialSpillFileRejectsPayloadAboveMaxFrameMinus4`: verify `AppendRecord` rejects a view/length check exceeding `kMaxFrameRawBytes - 4` cleanly (or document/verify boundary logic without allocating 256 MiB if impractical, using a small helper or testing exact boundary behavior).

- [ ] **Step 3: Run tests to verify they fail**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "SpillStoreTest" --output-on-failure`
Expected: FAIL (compile error: missing `enable_compression` parameter / `TotalUncompressedBytes()`).

- [ ] **Step 4: Implement framed LZ4/raw compression in `src/txn/spill_store.{hpp,cpp}`**

- Update `SequentialSpillFile` header with `enable_compression_`, `logical_uncompressed_bytes_`, `compress_scratch_` (reusable buffer avoiding per-flush allocations), frame constants (`kFrameHeaderBytes`, `kFrameFlagRaw`, `kFrameFlagLz4`, `kMaxFrameRawBytes`), and `Reader` frame decode state (`compressed_buf_`, `frame_buf_`, `frame_pos_`, `frame_len_`).
- Implement `WriteFramedBlock(const uint8_t* raw_data, size_t raw_len)`:
  - Compresses via `LZ4_compress_default` when `enable_compression_` is true and `raw_len > 0`.
  - Falls back to `kFrameFlagRaw` whenever compressed size `<= 0` or `>= raw_len`.
  - Writes 9-byte header + payload via `PwriteAll` with rollback via `FtruncateAll(fd_, start_offset)` on failure.
  - Updates `flushed_disk_bytes_` and `logical_uncompressed_bytes_` atomically on success.
- Update `AppendRecord`: enforce `payload.size() <= kMaxFrameRawBytes - 4`, flush `write_buf_` into a frame when oversized or full, write oversized single record as one self-contained frame.
- Update `CurrentWriteOffset()` to return `flushed_disk_bytes_` (with clear doc comment noting `Flush()` establishes exact frame boundaries before capturing range endpoints).
- Update `Reader::Advance()`: read and validate 9-byte frame header strictly BEFORE any `resize()` (`flags`, `raw_len > 0 && raw_len <= kMaxFrameRawBytes`, `stored_len <= PreadBufRemaining(reader_)`, raw/lz4 length invariants), decode via `LZ4_decompress_safe` when `flags == kFrameFlagLz4`, validate inner record bounds (`frame_pos_ + 4 + payload_len <= frame_len_`).
- Ensure move constructor/assignment and `Reset()` transfer/clear `enable_compression_` and `logical_uncompressed_bytes_` cleanly.

- [ ] **Step 5: Run unit tests to verify they pass**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "SpillStoreTest" --output-on-failure`
Expected: PASS (0 warnings, all `SpillStoreTest.*` green).

- [ ] **Step 6: Commit**

```bash
git add vcpkg.json CMakeLists.txt src/txn/spill_store.hpp src/txn/spill_store.cpp tests/unit/spill_store_test.cpp
git commit -m "feat(storage): add 64 KiB framed LZ4 compression to SequentialSpillFile"
```

---

### Task 2: `enable_spill_compression` GUC, Uncompressed Spill Telemetry (`raw=`) & All-Operator Wiring

**Files:**
- Modify: `src/execution/exec_context.hpp`
- Modify: `src/execution/memory_manager.{hpp,cpp}`
- Modify: `src/execution/spill_partition_set.hpp`
- Modify: `src/planner/physical_plan.hpp`
- Modify: `src/planner/explain.cpp`
- Modify: `src/execution/pipeline.{hpp,cpp}` (`RecordMemoryStats`)
- Modify: `src/execution/pipeline_builder.cpp` (`MakeEffectiveExecContext`)
- Modify: `src/execution/expr/subquery_executor.cpp` (`uncorr_ctx`, `row_ctx`)
- Modify: `src/server/{session.hpp,session_internal.hpp,session.cpp,session_ddl.cpp,session_alter_table.cpp,session_guc.cpp,session_streaming.cpp}`
- Modify: `src/execution/operators/{sort_topn_operators.hpp,hash_agg_distinct_operators.hpp,window_setop_operators.hpp,cte_subquery_operators.hpp,join_operators.hpp,update_plan_buffer.hpp}` (track `reported_spilled_uncompressed_bytes` where needed & `UpdatePlanBuffer` ctor)
- Modify: `src/execution/operators/{sort,topn,partitioned_topn,distinct,hash_agg,hash_join,stream_agg,merge_join,set_op,window,cte,update,update_plan_buffer}.cpp`
- Modify: `CMakeLists.txt` (register `tests/unit/phase5_1a_exec_hardening_test.cpp`)
- Create: `tests/unit/phase5_1a_exec_hardening_test.cpp`

**Interfaces:**
- Consumes: `SequentialSpillFile(..., bool enable_compression)`, `SequentialSpillFile::TotalUncompressedBytes()` (from Task 1)
- Produces:
  - `ExecContext::enable_spill_compression` (`bool`, default `true`)
  - Session GUC `enable_spill_compression` (`on`/`off`, default `on`, supports `SET`/`SET LOCAL`/`RESET`/`RESET ALL`/`SHOW`)
  - `MemoryTracker::RecordSpill(uint64_t bytes, uint32_t runs = 1, uint64_t uncompressed_bytes = 0) noexcept` and `spilled_uncompressed_bytes()`
  - `OperatorTelemetry::spilled_uncompressed_bytes` (`uint64_t`)
  - `PipelineTelemetryTable::RecordMemoryStats(node, peak_memory_bytes, spilled_bytes_delta, spill_runs_delta, spilled_uncompressed_bytes_delta = 0)`
  - `ReportSpillTelemetry(..., uint64_t* reported_spilled_uncompressed_bytes = nullptr)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_1a_exec_hardening_test.cpp`**

Register `tests/unit/phase5_1a_exec_hardening_test.cpp` in `CMakeLists.txt` (`rocksql_unit_tests`) and add tests:
1. `Phase51aTest.SpillCompressionTelemetryFormatting`: construct `OperatorTelemetry` with `spilled_bytes = 4096, spill_runs = 2, spilled_uncompressed_bytes = 32768`, verify `FormatExplainTree` emits `(memory=... spill=4.0 KiB runs=2 raw=32.0 KiB)`; when `spilled_uncompressed_bytes <= spilled_bytes`, verify `raw=` is omitted.
2. `Phase51aTest.MemoryTrackerRecordsUncompressedBytes`: verify `RecordSpill(4096, 1, 20000)` tracks both `spilled_bytes() == 4096` and `spilled_uncompressed_bytes() == 20000`, and `RecordSpill(4096, 1)` defaults `uncompressed_bytes` to `4096`.
3. `Phase51aTest.SortSpillRespectsEnableSpillCompressionGuc`: run spilled `Sort` with repetitive payload twice (`enable_spill_compression = true` vs `false`), verifying compressed `spilled_bytes < spilled_uncompressed_bytes` and significantly smaller disk usage when enabled.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (compile error: `spilled_uncompressed_bytes` / `enable_spill_compression` not defined).

- [ ] **Step 3: Wire `enable_spill_compression` GUC, `MemoryTracker`, `OperatorTelemetry`, `EXPLAIN ANALYZE`, and all spill operators**

1. Add `bool enable_spill_compression = true;` to `ExecContext` and `SessionGucs`; propagate in `session_guc.cpp` (`SET`/`SET LOCAL`/`RESET`/`RESET ALL`/`SHOW`), `session_internal.hpp` (`BuildEffectiveExecContext`), `session.cpp`, `session_ddl.cpp` (including `Analyze`), `session_alter_table.cpp`, `session_streaming.cpp`, `pipeline_builder.cpp` (`MakeEffectiveExecContext`), and `subquery_executor.cpp` (`uncorr_ctx` and `row_ctx`).
2. Extend `MemoryTracker` (`memory_manager.{hpp,cpp}`), `OperatorTelemetry` (`physical_plan.hpp`), `PipelineTelemetryTable::RecordMemoryStats` (`pipeline.{hpp,cpp}`), `ReportSpillTelemetry` / `InitSpillPartitionFiles` / `SpillPartitionSet::Init` (`spill_partition_set.hpp`), and `FormatExplainTree` (`explain.cpp`).
3. Update all 13 `SequentialSpillFile` owners (`Sort`, `TopN`, `PartitionedTopN`, `Distinct`, `HashAgg`, `HashJoin`, `PhysicalStreamAgg`, `MergeJoinSource`, `SetOp`, `Window`, `CteMaterialize`, `RecursiveUnion`, `UpdatePlanBuffer` via `PhysicalUpdate::exec_ctx_`) to pass `enable_spill_compression` and forward `TotalUncompressedBytes()` (including `SortSink::CombineWorkerSinks`, `TopNState::ReportTelemetry`, and `PartitionedTopNState::ReportTelemetry`).

- [ ] **Step 4: Run unit & spill integration tests to verify they pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase51a|SpillStore|MemorySortDistinct|CompactAggJoin|SortDistinctSpill|AggJoinSpill|OptimizerGuc|LargeTxnSpill" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/ src/planner/ src/server/ tests/unit/phase5_1a_exec_hardening_test.cpp
git commit -m "feat(exec,server): add enable_spill_compression GUC and compressed spill telemetry"
```

---

### Task 3: Streaming `LEFT`/`FULL` `HashJoin` (`Drain()`), `EmptyBuildGuard` Indexing & Parallel Drain

**Files:**
- Modify: `src/execution/operators/join_operators.hpp:75-386,720-735`
- Modify: `src/execution/operators/hash_join.cpp`
- Modify: `src/execution/operators/adaptive_join.cpp:645-730`
- Modify: `src/execution/pipeline_builder.cpp:990-1192`
- Modify: `src/execution/pipeline.{hpp,cpp}`
- Modify: `src/execution/aqe_safety_gates.cpp:420-466`
- Modify: `tests/unit/phase5_1a_exec_hardening_test.cpp`

**Interfaces:**
- Consumes: `PhysicalOperator::Drain()`, `Pipeline::Execute()`, `Pipeline::PullNextChunk()`, `Pipeline::ExecuteParallel()`
- Produces:
  - `HashJoinState::build_matched` (`std::unique_ptr<std::atomic<uint8_t>[]>`) + `AllocateBuildMatched(size_t)`, `MarkBuildMatched(uint64_t)`, `IsBuildMatched(uint64_t)`
  - Unified `HashJoinProbeOp` handling all 8 join types (in-memory & spilled) with `NeedsParallelDrain() const noexcept`
  - Deleted legacy classes/fields: `HashJoinProbeSink`, `HashJoinProbeLocalSink`, `HashJoinUnmatchedSource`, `HashJoinState::probe_output_chunks`, `HashJoinState::unmatched_probe_file`, `AdaptiveHashJoinSource::unmatched_source_`
  - `Pipeline::EmptyBuildGuard::guarded_op_idx` (`size_t`, default `kGuardWholePipeline = SIZE_MAX`) + `FindEmptyBuildShortCircuitDrainStart()`
  - `ExecuteParallel` handling both `seq_global->short_circuited && any_needs_drain` and post-`RunParallel` coordinator drain into `drain_sink`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_1a_exec_hardening_test.cpp`**

Add tests covering:
1. `Phase51aTest.StreamingLeftAndFullHashJoinDrainAndEarlyLimit`:
   - `LEFT` and `FULL` joins with empty build, empty probe, all-NULL keys, duplicate keys, `residual_condition`, and `output_build_first = false` via `Pipeline::Execute()` and `Pipeline::PullNextChunk()`.
   - `LEFT JOIN ... LIMIT 5` over a 10,000-row probe source verifying the probe source stops early (does NOT read all 10,000 rows) and `MemoryManager::CurrentBytes() == 0` after teardown.
2. `Phase51aTest.EmptyBuildGuardUpstreamOfLeftJoinStillDrainsBuild`:
   - Pipeline `CountingScan(probe) -> [0: HashJoinProbeOp(INNER, empty_build)] -> [1: HashJoinProbeOp(LEFT, non_empty_build)] -> QueryResultSink` with `EmptyBuildGuard{empty_state, node, /*guarded_op_idx=*/0}`: verify `CountingScan` reads **0** rows AND output contains 100% of `non_empty_build` NULL-padded rows (in both `Execute()` and `PullNextChunk()`).
3. `Phase51aTest.ParallelLeftJoinAllNullBuildShortCircuitStillDrains`:
   - Parallel pipeline with `SeqScan` + `AlwaysFalse` Runtime Filter (`seq_global->short_circuited = true`) feeding `HashJoinProbeOp(LEFT, all_null_build)`: verify all unmatched build rows are emitted (not dropped).
4. `Phase51aTest.ParallelChainedLeftJoinsCombineCleanly`:
   - Parallel pipeline `SeqScan(c) -> HashJoinProbeOp(b LEFT c) -> HashJoinProbeOp(a LEFT (b LEFT c)) -> HashAggSink/QueryResultSink`: verify exact parity with single-threaded execution (including rows where `b` had no match in `c` and matches `a` during coordinator drain!).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (compile error / missing `guarded_op_idx` / `HashJoinProbeOp::Drain` returning early for `build_outer`).

- [ ] **Step 3: Implement unified streaming `HashJoinProbeOp::Drain()`, atomic `build_matched`, `EmptyBuildGuard::guarded_op_idx`, and parallel drain**

1. `join_operators.hpp` & `hash_join.cpp`:
   - Replace `std::vector<uint8_t> build_matched` with `std::unique_ptr<std::atomic<uint8_t>[]> build_matched` + `size_t build_matched_count = 0` and helpers `AllocateBuildMatched`, `MarkBuildMatched` (read-before-write relaxed), `IsBuildMatched`; update `SyncAuxTrackedBytes()` and `ReleaseInMemoryBuild()`.
   - Allocate `build_matched` once in `HashJoinBuildSink::Finalize()` (`!spilled && build_outer`) and in `NextSpilledOutputChunk` (`LOAD_NEXT_PAIR` after loading `active_build_file`).
   - Delete `probe_output_chunks`, `unmatched_probe_file`, `unmatched_probe_reader`, `STREAM_UNMATCHED_PROBES`, `probe_finalized`, `HashJoinProbeLocalSink`, `HashJoinProbeSink`, and `HashJoinUnmatchedSource`.
   - In `PartitionSpilledProbeBatch()`: emit unmatched probe rows directly to `output` for `FULL JOIN` identically to `RIGHT JOIN`.
   - Implement unified `HashJoinProbeOp::Drain()` (handling spilled for all join types AND in-memory `build_outer` unmatched scan with eager hash-index release + cancel checks + cleanup on completion).
   - Update `HashJoinProbeOp::Close()` to call `state_->Cleanup()` whenever `owns_shared_cleanup_ && state_ != nullptr`.
   - Add `HashJoinProbeOp::NeedsParallelDrain() const noexcept`.
2. `pipeline_builder.cpp` & `adaptive_join.cpp`:
   - Remove the `if (!state->build_outer)` / `else` breaker fork in both `PipelineBuilder` `HASH_JOIN` sites and in `AdaptiveHashJoinSource::EnsureInitialized()`; delete `AdaptiveHashJoinSource::unmatched_source_`.
   - Pass exact `guarded_op_idx` when attaching `EmptyBuildGuard` to a probe pipeline (and `kGuardWholePipeline` for probe dependency pipelines).
3. `pipeline.{hpp,cpp}` & `aqe_safety_gates.cpp`:
   - Upgrade `CheckEmptyBuildShortCircuit()` to `FindEmptyBuildShortCircuitDrainStart()` in both `Execute()` and `PullNextChunk()`.
   - Remove `HashJoinProbeSink` from `CreateWorkerSinkFor`, `CombineWorkerSinksInto`, and `CanParallelizePipeline`.
   - In `ExecuteParallel()`:
     - Handle `seq_global->short_circuited && any_needs_drain` by closing `seq_global`/`source_` and running the sequential coordinator drain loop from `op_idx = 0` into `sink_`, then `sink_->Finalize()`.
     - Handle normal post-`RunParallel` `any_needs_drain` by draining `operators_` into a fresh `drain_sink = CreateWorkerSinkFor(sink_.get())` before closing coordinator `operators_`, appending `drain_sink` to `worker_sinks`, and combining uniformly via `CombineWorkerSinksInto`.
   - Remove `child_build_outer` / `hj_build_outer` exclusions in `IsParallelSeqScanSubtree` and `ShouldPreserveParallelProbe` (`aqe_safety_gates.cpp`).

- [ ] **Step 4: Run unit & join/parallel/AQE integration tests to verify they pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase51a|CompactAggJoin|JoinExec|AggJoinSpill|ParallelRuntimeFilter|Phase45b|StreamingPortal|StreamingPipeline" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all join/parallel/AQE/streaming tests green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/ tests/unit/phase5_1a_exec_hardening_test.cpp
git commit -m "feat(exec): stream LEFT/FULL HashJoin via Drain() and eliminate probe_output_chunks buffering"
```

---

### Task 4: Lock-Free Stage-Local Telemetry Accumulators

**Files:**
- Modify: `src/execution/pipeline.hpp:54-75,163-205`
- Modify: `src/execution/pipeline.cpp`
- Modify: `tests/unit/phase5_1a_exec_hardening_test.cpp`

**Interfaces:**
- Consumes: `PipelineTelemetryTable` (`src/execution/pipeline.{hpp,cpp}`)
- Produces:
  - `PipelineTelemetryTable::StatDelta` + `void AddStatsBatch(std::span<const StatDelta> deltas)`
  - `Pipeline::LocalTelemetry` + `FlushLocalTelemetry(LocalTelemetry* local) noexcept`
  - Lock-free local accumulation across `Pipeline::Execute()`, `Pipeline::PullNextChunk()` (`StreamState::local_tel` flushed once in `CloseStream()`), and `Pipeline::ExecuteParallel()` (both `WorkerCleanupGuard` and coordinator drain pass).

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_1a_exec_hardening_test.cpp`**

Add tests:
1. `Phase51aTest.AddStatsBatchAccumulatesUnderSingleLock`: verify `AddStatsBatch` sums multiple deltas for repeated and distinct nodes accurately.
2. `Phase51aTest.SequentialAndStreamingLocalTelemetryFlushOnce`:
   - Run `Pipeline::Execute()` across multi-chunk source -> filter -> projection -> sink and verify exact `actual_rows` and non-negative `elapsed_ms`.
   - Run `Pipeline::PullNextChunk()` with early `CloseStream()` mid-stream AND double `CloseStream()` + `~Pipeline()`, verifying partial rows scanned before close are flushed **exactly once** (no double-counting, no lost stats).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (compile error: `StatDelta` / `AddStatsBatch` not defined).

- [ ] **Step 3: Implement `AddStatsBatch` and stage-local `LocalTelemetry` in `src/execution/pipeline.{hpp,cpp}`**

- Add `PipelineTelemetryTable::StatDelta` and `AddStatsBatch(std::span<const StatDelta>)` acquiring `mu` once for the entire batch.
- Add `Pipeline::LocalTelemetry` struct (`src_rows`, `src_ms`, `op_rows`, `op_ms`, `sink_ms`, `flushed`) and `FlushLocalTelemetry(LocalTelemetry*) noexcept` (building a small stack/vector `StatDelta` list and calling `telemetry_->AddStatsBatch(...)` once, idempotently setting `flushed = true`).
- Update `Pipeline::Execute()` and `PushThroughOperators()` to accumulate into a stack-local `LocalTelemetry` guarded by an RAII flush guard (covers normal exit, short-circuit, early `LIMIT`, cancel, and error).
- Embed `LocalTelemetry local_tel` in `Pipeline::StreamState`, accumulate lock-free in `PullNextChunk()`, and call `FlushLocalTelemetry(&stream_.local_tel)` inside `CloseStream()`.
- Update `ExecuteParallel`'s `WorkerCleanupGuard` and coordinator drain pass to also flush via `AddStatsBatch`.

- [ ] **Step 4: Run unit & EXPLAIN ANALYZE integration tests to verify they pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase51a|PlannerExplain|StreamingPipeline|StreamingPortal|ParallelRuntimeFilter|Phase45b" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all telemetry & EXPLAIN ANALYZE tests green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/pipeline.hpp src/execution/pipeline.cpp tests/unit/phase5_1a_exec_hardening_test.cpp
git commit -m "perf(exec): use lock-free stage-local telemetry accumulators with batch flush"
```

---

### Task 5: Integration Suite, Live Wire E2E, Roadmap Ledger Sync, `pro` Whole-Branch Review & Final Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_1a_integration_test.cpp`)
- Create: `tests/integration/phase5_1a_integration_test.cpp`
- Create: `tests/e2e/test_phase5_1a_exec_hardening.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (mark **5.1a** `[x] Done` and check off completed checklist items)

**Interfaces:**
- Consumes: All Task 1–4 deliverables through `Database` / `Session` SQL and live PostgreSQL wire protocol.
- Produces: Complete integration/E2E regression suite + updated Phase 5 Master Ledger.

- [ ] **Step 1: Write `tests/integration/phase5_1a_integration_test.cpp` and `tests/e2e/test_phase5_1a_exec_hardening.py`**

Cover end-to-end SQL scenarios:
1. Large `LEFT JOIN` and `FULL JOIN` under tight `MemoryManager` / `work_mem` ceiling: bounded peak memory (no `probe_output_chunks` blowup), zero leaked bytes after query, exact row counts across sequential, parallel (`max_parallel_workers_per_gather = 4`), streaming cursor/portal, AQE-3 build/probe swap, and spilled Grace-Hash paths.
2. Chained `LEFT JOIN` (`a LEFT JOIN (b LEFT JOIN c)` and `a LEFT JOIN (b INNER JOIN empty_c)`) with `enable_aqe = on/off` and `max_parallel_workers_per_gather = 1` vs `4`.
3. Parallel `LEFT JOIN` with all-NULL build keys (triggering `SeqScanGlobalState::short_circuited`) and empty build with `enable_aqe = off`.
4. `LEFT JOIN ... LIMIT 5` and `FULL JOIN ... LIMIT 5` streaming early termination (and `EXPLAIN ANALYZE` actual rows verification).
5. `SET / SET LOCAL / RESET / SHOW enable_spill_compression`, `EXPLAIN ANALYZE` showing `spill=... runs=... raw=...` on spilled `Sort`, `HashAgg`, `HashJoin`, and `Distinct`, and verifying compressed spill bytes are significantly smaller than `enable_spill_compression = off`.
6. Live TCP `psycopg` E2E (`tests/e2e/test_phase5_1a_exec_hardening.py`): `enable_spill_compression` GUC round-trip + `EXPLAIN ANALYZE` `raw=`, server-side cursor streaming of `LEFT`/`FULL JOIN`, and parallel `LEFT`/`FULL JOIN` correctness.

- [ ] **Step 2: Run full new integration & E2E suites and update Roadmap Ledger**

Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` to mark **5.1a** `[x] Done` with spec/plan links and check off the corresponding Master Capability Checklist items.

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase51a" --output-on-failure`
Expected: PASS.

- [ ] **Step 3: Commit integration/E2E suites & ledger update**

```bash
git add CMakeLists.txt tests/integration/phase5_1a_integration_test.cpp tests/e2e/test_phase5_1a_exec_hardening.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "test(exec): add Phase 5.1a integration/E2E suites and mark roadmap 5.1a complete"
```

- [ ] **Step 4: Run independent `pro` whole-branch code review (`3ba95e9..HEAD`) and single TDD hardening pass (if findings exist)**

- Dispatch a fresh `pro` reviewer subagent to audit the entire diff `3ba95e9..HEAD` against the spec, C++20 memory/concurrency safety, error/cancel cleanup paths, and repository style (logical blank lines & comments).
- Fix any valid findings via TDD in a single hardening commit (`fix(exec): harden Phase 5.1a ...`).

- [ ] **Step 5: Run final full verification gate strictly AFTER the final edit**

- `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
- `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
- `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
