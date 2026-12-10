# RockSQL 2A Implementation Plan: MemoryPool Fast-Path, Vectorized RuntimeFilter & Dense Bitset, and Hash/RowLayout Hot-Path Upgrades

**Date:** 2026-12-11
**Spec:** `docs/superpowers/specs/2026-12-11-runtime-infra-memorypool-rf-hash-design.md`
**Branch:** `main` (local granular conventional commits; do NOT push to `origin`)

---

## Task Breakdown & Commit Boundaries

### Task 1 — F3a: Runtime Hashing, `Vector::IsNull`, Power-of-2 `RowPtr`, `ForEachEntry`/`ReserveBounded`, & Column-Major `TupleDataCollection`
- **Files:**
  - `src/common/hash_utils.hpp`: Add inline SplitMix64-avalanched `Avalanche64`, `HashInit64`, `HashCombine64`, `HashFinalize64` (keep `HashRawBytes64`/`HashBytes64` untouched for varlen bytes and PAX/delete-map checksums).
  - `src/runtime/vector.hpp`, `src/runtime/vector.cpp`: Inline `Vector::IsNull(size_t idx)` in `vector.hpp` and remove out-of-line definition from `vector.cpp`.
  - `src/runtime/hash_table.hpp`: Add `ForEachEntry(Fn&& fn)` and `ReserveBounded(size_t expected_entries, uint64_t max_bytes)` (exact `BytesForCapacity(cap) <= max_bytes` cap, only when `capacity_ == 0`).
  - `src/runtime/tuple_data_collection.hpp`, `src/runtime/tuple_data_collection.cpp`:
    - Funnel `HashInit`/`MixU64`/`HashFinalize`/`MixInt128` through `HashInit64`/`HashCombine64`/`HashFinalize64` (keeping `HashRawBytes64` for `TEXT`/`BYTEA`/`JSONB`/`UUID`).
    - Expose `RowLayout::HashSingleFixedValue<TypeId T>(StorageT val, uint64_t seed)` as single source of truth for `RuntimeFilter`.
    - Fuse single-column `FLAT && all_valid` fast path in `HashVectorTupleBatch`, add `HashVectorTupleBatchUnified`, `EqualCompactRowRangeToUnified`, and `AppendRowFromUnified` (passing logical `row_idx` to `GetValue(row_idx)` for composites).
    - Power-of-2 `rows_per_block_ = std::bit_floor(raw_rows)`, `rows_per_block_shift_`, `rows_per_block_mask_`, `row_width_`, shrink `block_bytes_ = rows_per_block_ * row_width_`, expose `block_bytes()`, `heap_block_bytes()`, `NextDataBlockGrowthBytes()`, inline `RowPtr(uint64_t row_id)`, update move ctor/assign, `AllocateRowSlotImpl`, and `EstimateSerializedRowAdditionalBytes`.
    - Upgrade `AppendChunk` and rollback-safe `TryAppendChunk` to multi-block column-major batch writes (snapshotting block counts, `heap_blocks_.back().used`, `tracked_bytes_`, and `row_count_` before allocating slots; full rollback on mid-chunk `OUT_OF_MEMORY`).
  - `tests/unit/memory_governance_test.cpp`: Update line 1970-1971 to expect `tdc.block_bytes() + tdc.heap_block_bytes()`.
  - `tests/unit/compact_agg_join_unit_test.cpp`: Add comprehensive unit tests for 17-type cross-path hash parity, `ForEachEntry`, `ReserveBounded`, power-of-2 `RowPtr` (`rows_per_block == 1` wide rows & moves), `EqualCompactRowRangeToUnified`, `AppendRowFromUnified`, column-major `AppendChunk`, and `TryAppendChunk` `OUT_OF_MEMORY` rollback.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(runtime): accelerate RowLayout hashing, inline RowPtr/IsNull, and add batch TupleDataCollection ops`

### Task 2 — F1: `OperatorMemoryPool` Fast-Path & Growth-Gated Spill Checks
- **Files:**
  - `src/common/memory_pool.hpp`, `src/common/memory_pool.cpp`: Precompute `olap_soft_cap_` in `RootMemoryPool` ctor; eliminate redundant `UsedBytes()`/`ProtectedFloorBytes()` loads in `OperatorMemoryPool::ShouldSpill` while preserving exact `additional_bytes = 0` (`member_floor_0`) vs caller `additional_bytes` (`shortcut_floor`) semantics on `OLTP_SHIELDED`.
  - `src/execution/operators/hash_agg_internal.hpp`: Include `group_keys->NextDataBlockGrowthBytes()` in `NextNewGroupGrowthBytes`.
  - `src/execution/operators/hash_agg_sink.cpp`, `src/execution/operators/hash_agg_combine.cpp`: Gate pre-insert `ShouldSpill(growth)` on `(growth > 0u || (new_groups_checked & 255u) == 0u)` and post-insert `ShouldSpill()` on `tracker.UsedBytes() != used_before` across Stage 2, `has_unbounded_dynamic_agg`, `CombineTypedWorkers`, and `CombineAndFinalizeTypedParallel`.
  - `src/execution/operators/hash_join_build.cpp`: Add `NextJoinBuildGrowthBytes(const HashJoinState&)` (replacing hardcoded `+ 32`) and apply growth + `256`-row stride pre-check and `UsedBytes() != used_before` post-check + end-of-chunk check across lines 544, 584, 634, 1060.
  - `tests/unit/memory_governance_test.cpp`: Add unit tests verifying `olap_soft_cap_` parity and `ShouldSpill` under `STANDARD` and `OLTP_SHIELDED` (including `cur_oltp <= shield < cur_oltp + additional_bytes` boundary).
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `AggJoinSpillTest.*:AggRadixSortIntegrationTest.*:HashJoin*`, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(memory): optimize OperatorMemoryPool ShouldSpill and gate operator spill checks on memory growth`

### Task 3 — F2: Vectorized In-Place `RuntimeFilterState::FilterChunk` & Expanded Dense Integer Bitset
- **Files:**
  - `src/execution/runtime_filter.hpp`, `src/execution/runtime_filter.cpp`:
    - Keep `kMaxDenseBitsetSpan = 4096` for `<= kMaxExactRfKeys (128)` exact sets; add `kMaxLargeDenseBitsetSpan = 2'097'151` (`<= 256 KiB`) and `uint64_t bitset_span = 0` + `TryBuildDenseBitsetFromCollections` supporting `INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ` (checking BOTH `CompactRowHasDisqualifiedNullKey` AND `RowLayout::IsNull(ptr, key_col_idx)`).
    - Update serial `BuildFromInMemoryBuild` to run fast Pass 1 `(min_i64, max_i64)` before allocating Bloom, setting `min_val`/`max_val`/`min_max_valid`/`has_non_null_key`/`exact_overflowed` cleanly and building dense bitset directly when `span <= kMaxLargeDenseBitsetSpan`.
    - Support in-place `in_sel == out_sel` in `FilterChunk` and `FilterChunkComposite` while preserving `[0..in_count)` pass-through population when `in_sel == nullptr`.
    - Hoist `vec.ToUnifiedFormat((in_sel != nullptr) ? chunk.size() : in_count, &fmt)` + `TypeId` + unboxed `min`/`max` outside row loops; use UB-free sign-bit-flipped dense bitset test `u_v = uint64_t(v) ^ (1ULL << 63)`; implement two-stage compact/hash (`RowLayout::HashSingleFixedValue<T>`) + `BlockedBloomFilter::PrefetchBlock` Bloom probing.
  - `src/execution/operators/seq_scan.cpp`: Pass `in_out_sel` in-place to `FilterChunk` / `FilterChunkComposite` (eliminating per-mini-block `SelectionVector next_sel` heap alloc) and omit unused `jsonb_scratch` for non-JSONB single-column RFs.
  - `src/columnar/columnar_scan_session.{hpp,cpp}`: Reuse `WorkerState::comp_sel` with mandatory `w->comp_sel.clear()` per Mini-Block and `if (comp_count < mb_sel_count && !w->comp_sel.empty())`.
  - `src/execution/operators/hash_join_build.cpp`: Release `part_rfs[p][rf_i].reset()` inside the `MergeFrom` loop and invoke `merged_rf->TryBuildDenseBitsetFromCollections(...)` on parallel in-memory partitions.
  - `tests/unit/range_asof_join_rf_test.cpp`: Add tests for in-place `FilterChunk`, `chunk.size() > 1024` with `in_sel != nullptr`, `in_sel == nullptr` pass-through contract, expanded dense bitset (`> 128` keys, serial & multi-collection parallel, `INT64_MIN`/`INT64_MAX`, null-safe multi-key, tight `TryReserve` Bloom fallback), and prefetched `Min/Max + Bloom` parity.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `RuntimeFilter*` / `HashJoin*` / `Columnar*` integration tests, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): vectorize in-place RuntimeFilter evaluation and expand dense integer bitsets`

### Task 4 — F3b: Operator Hash Pre-Sizing, Zero-Rehash Combine, & Unified `HashAggSink` Probing
- **Files:**
  - `src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/hash_agg_sink.cpp`, `src/execution/operators/hash_agg_combine.cpp`:
    - Propagate `estimated_groups` from `pipeline_builder_analytics.cpp` through `HashAggSink` & `CreateWorkerSink()`; call `ReserveBounded` lazily on first non-empty grouped chunk strictly after the ungrouped fast path.
    - Unpack `key_fmts_` once inside `consume_key_view(key_vecs)` (handling `GROUPING SETS` accurately) and reuse across `HashVectorTupleBatchUnified`, `EqualCompactRowRangeToUnified`, and `AppendRowFromUnified`.
    - In `CombineAndFinalizeTypedParallel` Phase 1 and serial `CombineTypedWorkers`, reuse `src->group_ht.ForEachEntry` when `group_ht.Size() == groups.size()` (with fallback to `HashCompactRow`) and pre-size partition `ps->group_ht.ReserveBounded(max_input_refs, max_ht_bytes)` & `ps->groups.reserve(...)`.
  - `src/execution/operators/join_operators.hpp`, `src/execution/operators/hash_join_build.cpp`, `src/execution/pipeline_builder_joins.cpp`:
    - Propagate build-side `hj.children[0]->estimated_rows` through `HashJoinBuildSink` & `CreateWorkerSink()` (divided by worker count for worker sinks); call `ReserveBounded` lazily on first non-empty chunk and in parallel Phase 2 `part.build_ht.ReserveBounded(...)`.
  - `tests/unit/agg_radix_sort_test.cpp`: Add tests verifying `GROUPING SETS` unified key view, parallel combine zero-rehash parity, and bounded pre-sizing under tight `work_mem` spill.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `AggJoinSpillTest.*:AggRadixSortIntegrationTest.*:HashJoin*`, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): wire hash table pre-sizing, zero-rehash combine, and unified HashAgg probing`

### Task 5 — `-O3` Benchmarks, Profiling, Final Whole-Branch Review, & Docs Sync
- Build `build-bench` (`-O3`, 0 warnings).
- Run `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-numeric-cse.json --save opt-olap-runtime-infra`.
- Profile `olap/tpch_q18/columnar`, `olap/tpch_q03/columnar`, and `olap/tpch_q01/columnar` to verify improvements across all three.
- Run Final Whole-Branch Review (`research`, `pro`) across all 4 implementation commits.
- Sync `docs/execution-engine.md` and mark spec `Status: Implemented (2026-12-11)`, commit (`docs(olap): sync execution engine docs for MemoryPool, RuntimeFilter, and hash runtime upgrades`), delete `.superpowers/sdd/2026-12-11-runtime-infra-memorypool-rf-hash/`.
