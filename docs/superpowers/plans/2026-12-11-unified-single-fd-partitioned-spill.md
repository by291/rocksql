# RockSQL 3A Implementation Plan: Unified Single-FD Partitioned Spill & Zero-Copy Combine

**Date:** 2026-12-11
**Spec:** `docs/superpowers/specs/2026-12-11-unified-single-fd-partitioned-spill-design.md`
**Branch:** `main` (local granular conventional commits; do NOT push to `origin`)

---

## Task Breakdown & Commit Boundaries

### Task 1 — G1 + G2: `SpillEngine` Fast-Path & Single-FD Partitioned Spill Primitives
- **Files:**
  - `src/common/io/spill_engine.hpp`, `src/common/io/spill_engine.cpp`:
    - `OpenUniqueSpillFile`: trim trailing `/` safely (`dir == "/"` handled), call `::open()` directly first, fall back to `fs::create_directories(dir)` + single retry strictly on `errno == ENOENT`.
    - Shared `EncodePreframedBlock`: 9-byte leading frame header inside `write_buf_` / `comp_buf_` so both raw and compressed frames issue **ONE `::pwrite()`**, preserving exact 9-byte on-disk layout (`[flag, raw_len, stored_len]`) and calling `ShrinkToFit(normal_cap)` after oversized compression attempts.
    - `SpillStream`: persistent `comp_buf_` (plumbed through move ctor/assign, `Configure`, `ReleaseWriteBuffer`, `RebindMemPool`, `Reset`), eager open on first `AppendRecord`, failure-safe `FlushBufferedBlock()`.
    - `SpillBlockExtent`, `SpillBackingFile` (ref-counted 1 lazy OS fd, lock-free compression + `write_mu_` append/rollback + `opened_`-guarded `OnStreamFileClosed()`), `SpillPartitionHandle` (O(1) zero-copy `Append` with adjacent-file coalescing & self-append guard + `Reader` with single-`pread` extent reads, dynamic `using_raw_buf_` pointer calculation, and full frame validation), `PartitionedSpillWriter` (`16 KiB` default per-partition buffer, per-slot `recorded_*` idempotent `FlushPartitionAndRecord`/`FlushAllAndRecord`, `TakePartition`, `NewPartitionReader`, `ReleaseWriteBuffers`, `RebindMemPool`).
  - `tests/unit/spill_engine_test.cpp`, `tests/unit/spill_store_test.cpp`: Unit tests covering `ENOENT` dir creation & trailing slash, single-`pwrite` framing, oversized `comp_buf_` shrink, `SpillBackingFile` quota `53100` + `active_stream_files == 0`, `PartitionedSpillWriter` multi-partition & shared-file 1-fd multiplexing, idempotent `FlushPartitionAndRecord`, `SpillPartitionHandle::Append()` + `NewReader()` (raw/LZ4/ZSTD/0-byte/oversized/corrupt), iterative `NewPartitionReader`, and concurrent multi-thread `AppendRecord(p)` under TSan.
- **Verification:** `rocksql_engine_unit_tests`, `rocksql_execution_tests`, `rocksql_server_wire_tests --gtest_filter='MemoryGovernanceTest.*:MemoryBlindSpotsUnit.*'`, ASan+UBSan + TSan on `SpillEngineTest.*:SpillStoreTest.*`, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(io): add single-fd SpillBackingFile, PartitionedSpillWriter, and single-pwrite framing`

### Task 2 — G3a: Migrate `HashAgg` to Single-FD `PartitionedSpillWriter` & Zero-Copy Combine
- **Files:**
  - `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg_internal.hpp,hash_agg_state.cpp,hash_agg_sink.cpp,hash_agg_combine.cpp,hash_agg_source.cpp}`
  - Share 1 `worker_spill_file` across `sink_partitions` + `partial_agg_partitions`; fixed 16-slot coordinator handles (`pending_raw_handles`, `pending_partial_handles`) + `ungrouped_partial_handle`; delete `CopySpillFileRecords`; Path A Phase 1 parallel flush + O(16×W) zero-copy Phase 2 handle append; preserve Case 1 (ungrouped), Case 2a, Case 2b mixed active/spilled, and exact worker spill telemetry; remove `RebindMemPool` in `HashAggWorkerSource`; 1 shared `SpillBackingFile` per `LoadSingleHashAggPartition` split; 1 independent `SpillBackingFile` per `DistinctAggTracker`.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `rocksql_server_wire_tests --gtest_filter='MemoryGovernanceTest.*:MemoryBlindSpotsUnit.*'`, `rocksql_integration_tests --gtest_filter='AggJoinSpillTest.*:AggRadixSortIntegrationTest.*:WindowPagedSpill*'`, ASan+UBSan + TSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): migrate HashAgg spill to single-fd PartitionedSpillWriter with zero-copy combine`

### Task 3 — G3b: Migrate `HashJoin` to Single-FD `PartitionedSpillWriter` & Zero-Copy Combine
- **Files:**
  - `src/execution/operators/{join_operators.hpp,hash_join_internal.hpp,hash_join_build.cpp,hash_join_probe.cpp,hash_join_spill.cpp}`
  - Delete `CopyJoinSpillFileRecords` completely; share 1 `build_spill_file` across `build_partitions` + 1-partition `null_key_build_writer`; fixed 16-slot `build_part_handles` + `null_key_build_handle` before `PrepareSpilledPairs`; 1 thread-safe `SpillBackingFile` across 16 striped-lock `probe_partitions`; 1 shared `SpillBackingFile` per recursive `child_builds` + `child_probes` split recording only non-pruned pairs; remove `RebindMemPool` in `SpilledHashJoinDrainWorkerOp`.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `rocksql_server_wire_tests --gtest_filter='MemoryGovernanceTest.*:MemoryBlindSpotsUnit.*'`, `rocksql_integration_tests --gtest_filter='AggJoinSpillTest.*:HashJoin*'`, ASan+UBSan + TSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): migrate HashJoin spill to single-fd PartitionedSpillWriter with zero-copy combine`

### Task 4 — G3c: Migrate `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg` & Retire Legacy `InitSpillPartitionFiles`
- **Files:**
  - `src/execution/operators/{hash_agg_distinct_operators.hpp,distinct.cpp,window_setop_operators.hpp,set_op.cpp,cte_subquery_operators.hpp,cte.cpp,stream_agg_distinct_operators.hpp,stream_agg.cpp}`, `src/execution/spill_partition_set.hpp`.
  - `Distinct`: fixed 16-slot `combined_part_handles` + zero-copy `CombineTypedWorkers` + 1-fd recursive split.
  - `SetOp`: 1 shared `SpillBackingFile` for depth-0 `left_partitions` + `right_partitions` (idempotent `FlushAllAndRecord`) + 1 fd per recursive split.
  - `RecursiveUnion`: separate `SpillBackingFile`s for `seen_partitions_` vs `cand_partitions_` (reset+re-`Init` `cand_partitions_` per iteration), exact flushed-only delta accounting, and drain/reset `sub_seen`/`sub_cand` writers before recursing in `DedupPartitionRecursive`.
  - `StreamAgg`: RAII single-fd `PartitionedSpillWriter` per recursion level in `DistinctAggTracker`.
  - Retire `InitSpillPartitionFiles` / `FlushSpillPartitionFiles` / `FlushAndRecordSpillPartitions` / `ResetSpillPartitionFiles` from `spill_partition_set.hpp`.
- **Verification:** Full `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `rocksql_server_wire_tests --gtest_filter='MemoryGovernanceTest.*:MemoryBlindSpotsUnit.*'`, `rocksql_integration_tests --gtest_filter='AggJoinSpillTest.*:AggRadixSortIntegrationTest.*:HashJoin*:Distinct*:SetOp*:Cte*:RecursiveCte*:PhysicalOptStreamAggIntegrationTest.*:MemoryGovernance*:WindowPagedSpill*'`, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): migrate Distinct, SetOp, RecursiveUnion, and StreamAgg to single-fd partitioned spill`

### Task 5 — `-O3` Benchmarks, Profiling, Final Whole-Branch Review, & Docs Sync
- Build `build-bench` (`-O3`, 0 warnings).
- Run `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-runtime-infra.json --save opt-olap-single-fd-spill`.
- Profile `olap/spill_hash_agg` (`--duration 2`) and confirm VFS metadata syscalls collapse.
- Run Final Whole-Branch Review (`research`, `pro`) across all 4 implementation commits.
- Sync `docs/execution-engine.md` and mark spec `Status: Implemented (2026-12-11)`, commit (`docs(olap): sync execution engine docs for single-fd partitioned spill`), remove `.superpowers/sdd/2026-12-11-unified-single-fd-partitioned-spill/`.
