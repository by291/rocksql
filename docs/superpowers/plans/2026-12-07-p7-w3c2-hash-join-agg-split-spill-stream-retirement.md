# Phase 7 Wave 3c-2 Implementation Plan: `HashJoin` & `HashAgg` Modular Split, `TempBlockStream` Wiring & `SequentialSpillFile` Retirement

> **Design Spec**: [2026-12-07-p7-w3c2-hash-join-agg-split-spill-stream-retirement-design.md](../specs/2026-12-07-p7-w3c2-hash-join-agg-split-spill-stream-retirement-design.md)
> **Style & Commit Rules**: Logical blank lines separating distinct steps, detailed inline comments on ownership/lifetimes/concurrency invariants, incremental logical commits, and clean conventional commit messages (no `phasexxx` or wave-number labels in commit messages).

---

## Task 1: Retire `SequentialSpillFile`, Decouple Non-Txn Headers & Wire `TempBlockManagerForExec` in Non-Hash Operators

**Files**:
- Modify: `src/txn/spill_store.hpp` (remove `using SequentialSpillFile = TempBlockStream;` and update file-header comments)
- Modify: `src/execution/spill_partition_set.hpp` (drop `txn/spill_store.hpp`, switch to `TempBlockStream`, remove unused `bool` overload, add single-thread one-shot `FlushAndRecordSpillPartitions`)
- Modify: `src/server/database.cpp` (switch include to `common/io/temp_block_manager.hpp`)
- Modify: `src/execution/operators/{join_operators,hash_agg_distinct_operators,sort_topn_operators,window_setop_operators,stream_agg_distinct_operators,cte_subquery_operators}.hpp` (replace `txn/spill_store.hpp` -> `common/io/temp_block_manager.hpp`, `SequentialSpillFile` -> `TempBlockStream`)
- Modify: `src/execution/operators/update_plan_buffer.hpp` (`plans_spill_` -> `TempBlockStream`, keeping `txn/spill_store.hpp` for `SortedSpillStore`)
- Modify: `src/execution/operators/{set_op,stream_agg,cte,sort,distinct,range_join,topn,partitioned_topn,merge_join,hash_join,hash_agg}.cpp` (`SequentialSpillFile` -> `TempBlockStream`; wire `TempBlockManagerForExec` into `set_op.cpp`, all 3 `stream_agg.cpp` sites, and all 5 `cte.cpp` `RecursiveUnionSource` sites)
- Modify: `src/common/io/temp_block_manager.hpp`, `src/execution/spill_telemetry.hpp`, `tests/integration/cte_dag_test.cpp` (comment updates)
- Modify: `tests/unit/memory_sort_distinct_test.cpp`, `tests/unit/spill_store_test.cpp` (migrate stream tests to `TempBlockStream` and rename all 9 `SequentialSpillFile*` GTest names to `TempBlockStream*`)

**Verification**:
- `cmake --build --preset default -j8` (`0` warnings)
- `ctest --preset default -R 'SpillStoreTest|TempBlockManagerTest|MemorySortDistinct|SetOp|CteDag|AggFilterDistinct|Phase51a' --output-on-failure -j4` (100% PASS)
- Commit: `refactor(execution): retire SequentialSpillFile alias and wire TempBlockStream across operators`

---

## Task 2: Split `hash_join.cpp` into 3 Domain TUs (`build`, `probe`, `spill`) + Private `hash_join_internal.hpp` & Deduplicate Helpers

**Files**:
- Create: `src/execution/operators/hash_join_internal.hpp` (strictly private helpers in `namespace rocksql::hash_join_detail`: `ReadCompactBuildKey` with `IsNull` guard, `LinkBuildRowInChain` using `build_layout` + `num_keys` + `KeyBucket`/`uint64_t`, `CloneJoinWorkerMetadata` common config subset, `MakeSpilledHashJoinDrainWorker(parent, drain_workers)`, `StreamUnmatchedSpillBuildBatch`, `ProjectProbeColumnsImpl<Identity>`)
- Create: `src/execution/operators/hash_join_build.cpp` (`HashJoinState` lifecycle, `HashJoinBuildSink` serial + parallel radix combine/RF merge, shared `ReadCompactBuildKey` / `LinkBuildRowInChain` / `CloneJoinWorkerMetadata` / RF & key helpers)
- Create: `src/execution/operators/hash_join_probe.cpp` (`HashJoinState` vectorized probe kernels, unified `ProjectProbeColumnsImpl`, `HashJoinProbeOp`)
- Create: `src/execution/operators/hash_join_spill.cpp` (Grace-Hash spill state machine, `StreamUnmatchedSpillBuildBatch`, `SpilledHashJoinDrainWorkerOp` + factory)
- Delete: `src/execution/operators/hash_join.cpp`
- Modify: `CMakeLists.txt` (replace `hash_join.cpp` with `hash_join_build.cpp`, `hash_join_probe.cpp`, `hash_join_spill.cpp`)
- Ensure 100% `TempBlockManagerForExec(exec_ctx)` wiring on every `TempBlockStream` in `hash_join_{build,spill}.cpp` and `PartitionSpilledProbeBatch`.

**Verification**:
- `cmake --build --preset default -j8` (`0` warnings)
- `ctest --preset default -R 'HashJoin|AggJoinSpill|Phase53a|Phase54a|Phase54b|ParallelRuntimeFilter' --output-on-failure -j4` (100% PASS)
- Commit: `refactor(execution): split hash join into build, probe, and spill modules with TempBlockManager wiring`

---

## Task 3: Split `hash_agg.cpp` into 4 Domain TUs (`state`, `sink`, `combine`, `source`) + Private `hash_agg_internal.hpp` & Deduplicate Helpers

**Files**:
- Create: `src/execution/operators/hash_agg_internal.hpp` (strictly private helpers in `namespace rocksql::hash_agg_detail`)
- Create: `src/execution/operators/hash_agg_state.cpp` (`AggStateArena`, `HashAggState` lifecycle, shared group/distinct/finalize/partial-agg codec & spill helpers, `NextNewGroupGrowthBytes`, `CopyHashAggStateMetadata`, `ComputeParallelWorkerWorkMem`)
- Create: `src/execution/operators/hash_agg_sink.cpp` (`HashAggSink` serial `ctor`, `Consume`, `Finalize`, `HasDistinctAgg`, `CreateWorkerSink`)
- Create: `src/execution/operators/hash_agg_combine.cpp` (`HashAggSink::CombineTypedWorkers`, `HashAggSink::CombineAndFinalizeTypedParallel`, unified `ClassifyCombineModes` / `MergeImmediateAggs` / `RunBatchCombines`)
- Create: `src/execution/operators/hash_agg_source.cpp` (`LoadSingleHashAggPartition`, `HashAggSource`, `HashAggGlobalState`, `HashAggWorkerSource`)
- Delete: `src/execution/operators/hash_agg.cpp`
- Modify: `CMakeLists.txt` (replace `hash_agg.cpp` with `hash_agg_state.cpp`, `hash_agg_sink.cpp`, `hash_agg_combine.cpp`, `hash_agg_source.cpp`)
- Ensure 100% `TempBlockManagerForExec(state.exec_ctx)` wiring on every `TempBlockStream` in `hash_agg_{state,sink,combine,source}.cpp` (including `UpdateGroupAggregate` `dt->spill_partitions` and `Consume` delegating `init_sink_partitions` to `EnsureSinkPartitions`), and unify all 7 `NextNewGroupGrowthBytes` sites.
- Add focused regression unit test in `tests/unit/phase5_5a_test.cpp` verifying `TempBlockManager::GetStats()` captures spilled disk/raw bytes for spilled `HashJoin` and `HashAgg` and returns cleanly to `active_stream_files == 0`, `active_blocks == 0`, and `MemoryManager::CurrentBytes() == 0`.

**Verification**:
- `cmake --build --preset default -j8` (`0` warnings)
- `ctest --preset default -R 'HashAgg|AggFilterDistinct|AggJoinSpill|Phase53b|Phase54a|Phase54b|Phase55a|Phase6_3' --output-on-failure -j4` (100% PASS)
- Commit: `refactor(execution): split hash agg into state, sink, combine, and source modules with TempBlockManager wiring`

---

## Task 4: Tighten Compile-Firewall (`25%` Ceiling + Rule `2t`), Adversarial Whole-Branch Review, Full Sanitizer Gate & Doc Sync

**Files**:
- Modify: `scripts/check_layer_deps.py`:
  - Tighten `FAN_IN_CEILINGS_PCT["txn/spill_store.hpp"]` from `35.0` to `25.0`.
  - Add Rule **2t**: `hash_join_internal.hpp` privacy, `hash_agg_internal.hpp` privacy, zero non-comment `SequentialSpillFile` across `src/` & `tests/`, and zero transitive `txn/spill_store.hpp` in `spill_partition_set.hpp` + non-txn `src/execution/` (plus strict direct-include allowlist for `dml_target_pk_set.cpp` & `update_plan_buffer.hpp`).
- Commit: `chore(scripts): tighten spill_store fan-in ceiling and enforce hash operator isolation`
- Dispatch fresh `research` subagent ("Wave 3c-2 Whole-Branch Reviewer") to adversarially audit the full branch diff; fix any real findings cleanly.
- Run ALL fresh verification gates strictly sequentially after final code edit:
  1. `python3 scripts/check_layer_deps.py`
  2. `cmake --build --preset default -j8` (`0` warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  3. `cmake --build --preset asan-ubsan -j8` (`0` warnings) + targeted ASan+UBSan `ctest` (0 errors, 0 leaks)
  4. `cmake --build --preset tsan -j8` (`0` warnings) + targeted TSan `ctest` (0 data races)
- Update `docs/superpowers/specs/2026-12-07-p7-w3c2-hash-join-agg-split-spill-stream-retirement-design.md` (`Status: Completed` + `## 6. Verification Summary`) and `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (mark Wave 3c-2 `[x]` Complete), and commit: `docs: record HashJoin/HashAgg modular split and SequentialSpillFile retirement completion`.
