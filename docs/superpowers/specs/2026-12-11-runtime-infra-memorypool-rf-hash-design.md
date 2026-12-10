# RockSQL Execution Runtime Infrastructure Design: MemoryPool Fast-Path, Vectorized RuntimeFilter & Dense Bitset, and Hash/RowLayout Hot-Path Upgrades (Iteration F / 2A)

**Date:** 2026-12-11
**Status:** Draft (Builder-Checked — Pending User Approval)
**Scope:**
- **F1 (`OperatorMemoryPool` Fast-Path & Growth-Gated Spill Checks):** `src/common/memory_pool.{hpp,cpp}`, `src/runtime/tuple_data_collection.{hpp,cpp}` (`NextDataBlockGrowthBytes`), `src/execution/operators/{hash_agg_internal.hpp,hash_agg_sink.cpp,hash_agg_combine.cpp,hash_join_build.cpp}`
- **F2 (Vectorized In-Place `RuntimeFilterState::FilterChunk`, Prefetched Bloom, & Expanded Dense Integer Bitset):** `src/execution/runtime_filter.{hpp,cpp}`, `src/execution/operators/{seq_scan.cpp,hash_join_build.cpp}`, `src/columnar/columnar_scan_session.{hpp,cpp}`
- **F3 (Fast 64-Bit `RowLayout` Hashing, `LinearProbingHashTable::ReserveBounded()` + Zero-Rehash Parallel Combine, Inline `Vector::IsNull` & Power-of-2 `RowPtr`, & Hoisted `TupleDataCollection`/`HashAgg` Loops):** `src/common/hash_utils.hpp`, `src/runtime/{vector.hpp,vector.cpp,hash_table.hpp,tuple_data_collection.hpp,tuple_data_collection.cpp}`, `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg_sink.cpp,hash_agg_combine.cpp,join_operators.hpp,hash_join_build.cpp}`, `src/execution/{pipeline_builder_analytics.cpp,pipeline_builder_joins.cpp}`
- **Tests & Docs:** `tests/unit/{memory_governance_test,range_asof_join_rf_test,agg_radix_sort_test,compact_agg_join_unit_test}.cpp`, `docs/execution-engine.md`

---

## 1. Intent & Why

After completing Iterations A+B, C, D, and E (1A), CPU profiling of `olap/tpch_q18/columnar` (`10.34 ms`), `olap/tpch_q03/columnar` (`1.39 ms`), and `olap/tpch_q01/columnar` (`4.49 ms`) reveals that **`>75%` of Q18 CPU**, **`>21%` of Q03 CPU**, and **`~38%` of Q01 CPU** now sit in three general-purpose execution runtime subsystems shared across almost every analytical operator:

1. **F1 — `OperatorMemoryPool::ShouldSpill` / `ComputeArbitratedBudget` Polling (`15.5%` of Q18/columnar CPU):**
   - `HashAggSink::Consume` (`hash_agg_sink.cpp`), `CombineTypedWorkers` (`hash_agg_combine.cpp`), and `CombineAndFinalizeTypedParallel` (`hash_agg_combine.cpp`) call `ShouldSpill` **twice per new group** (even when `NextNewGroupGrowthBytes == 0` and `UsedBytes()` did not change!), and `HashJoinBuildSink::Consume` (`hash_join_build.cpp:544, 584, 634, 1060`) calls `ShouldSpill` **twice per build row** (passing hardcoded `NextGrowthBytes() + 32`).
   - Every single `ShouldSpill` call loads 6 cache-line-padded atomics in `RootMemoryPool`, performs 3 64-bit divisions/modulos (recomputing `olap_cap * 85 / 100` from scratch every time), and duplicates `UsedBytes()` and `ProtectedFloorBytes()` calls.
2. **F2 — `RuntimeFilterState::FilterChunk` Per-Row Overhead & Narrow Bitset Cap (`21.7%` of Q03/columnar CPU, `~22–25%` of Q18/columnar CPU):**
   - `FilterChunk` (`src/execution/runtime_filter.cpp:1235-1312`) invokes out-of-line `Vector::IsNull(row)` **twice per row**, per-row `switch (vec.type().id)` + `GetInt8`/`GetInt4`, **4 `XXH3_64bits_withSeed` calls per single `INT8` key** (via `RowLayout::HashVectorTuple` `5.7%` + `MixVectorCell` `4.5%`), zero software prefetching on Bloom probes, and `seq_scan.cpp:510, 550` heap-allocates a fresh `SelectionVector next_sel` + `std::string jsonb_scratch` on **every single PAX Mini-Block**.
   - `dense_bitset_enabled` is currently built only inside `FinalizeExactOrBitset()` (`<= 128` keys, `span <= 4096`). Dense integer join keys like `c_custkey` (1..15k, 2 KB bitset) and `o_orderkey` (1..150k, 19 KB bitset) overflow 128 keys and fall back to hashing into a larger Bloom filter with false positives.
3. **F3 — Hash & `RowLayout` / `TupleDataCollection` Execution Infrastructure (`~33%` of Q18/columnar CPU, `~38%` of Q01/columnar CPU):**
   - `RowLayout::HashInit`, `MixU64`, and `HashFinalize` (`src/runtime/tuple_data_collection.cpp:69-83`) call `XXH3_64bits_withSeed` on 8-byte stack scalars (3–4 `XXH3` calls per single `INT8` key!).
   - `LinearProbingHashTable::Reserve()` (`src/runtime/hash_table.hpp:548-564`) has **zero callers across the entire codebase**: every hash table starts at 64 slots and rehashes up to 13 times (`Rehash` = `7.0%` of Q18 CPU), even when `CombineAndFinalizeTypedParallel` knows exact partition `total_refs` or the optimizer provides `estimated_rows`.
   - `HashAggSink::CombineAndFinalizeTypedParallel` Phase 1 (`hash_agg_combine.cpp:612-624`) re-hashes every worker's `group_keys` via `HashCompactRow` (`5.5%` of Q18 CPU), even though each worker's `group_ht` `Slot { hash, payload }` already stores the exact `seed0` 64-bit hash!
   - `Vector::IsNull` (`src/runtime/vector.cpp:487-493`, `7.4%` in Q18, `4.2%` in Q01) is out-of-line; `TupleDataCollection::RowPtr` (`tuple_data_collection.cpp:2283-2289`) is out-of-line and executes runtime 64-bit division and modulo (`row_id / rows_per_block_`, `%`); and `HashAggSink::Consume` / `TupleDataCollection::AppendChunk` invoke per-row `EqualCompactRowRangeToVectors` / `WriteVectorCellImpl` (`10.5%` in Q18, `8.1%` in Q01) without reusing already-unpacked `UnifiedVectorFormat`s.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **F1:** Precompute `olap_soft_cap_` in `RootMemoryPool`, deduplicate `UsedBytes()`/`ProtectedFloorBytes()` inside `OperatorMemoryPool::ShouldSpill` (preserving exact `additional_bytes = 0` vs caller `additional_bytes` semantics on `OLTP_SHIELDED`), include `TupleDataCollection::NextDataBlockGrowthBytes()` in `NextNewGroupGrowthBytes` / `NextJoinBuildGrowthBytes`, and gate per-row/per-group `ShouldSpill` checks on actual/pending memory growth (`growth > 0` or `UsedBytes()` delta) plus bounded stride checks (`kSpillCheckStride = 256`).
- **F2:** Support in-place `FilterChunk` (`out_sel == in_sel`) while preserving `[0..in_count)` pass-through population when `in_sel == nullptr`, eliminate per-mini-block `SelectionVector` heap allocations in `BuildPushedRuntimeFilters` and `ColumnarScanSession` (`w->comp_sel.clear()` per Mini-Block), hoist `ToUnifiedFormat((in_sel != nullptr) ? chunk.size() : in_count, &fmt)` + `TypeId` + unboxed `min`/`max` outside the `FilterChunk` loop with two-stage software-prefetched Bloom probing, and expand the 0%-FP dense integer bitset to `kMaxLargeDenseBitsetSpan = 2'097'151` (`<= 256 KiB`) for `> kMaxExactRfKeys` builds in **both** serial `BuildFromInMemoryBuild` and parallel `CombineAndFinalizeTypedParallel` (while keeping `kMaxExactDenseBitsetSpan = 4096` for `<= 128` exact IN-list builds).
- **F3:** Upgrade `RowLayout`'s fixed-width integer mixing (`HashInit64`/`HashCombine64`/`HashFinalize64`) to an inline SplitMix64-avalanched 64-bit mixer (keeping `HashRawBytes64` / `XXH3` untouched for varlen bytes and persisted PAX/delete-map checksums) with a fused single-pass `FLAT && all_valid` fast path in `HashVectorTupleBatch`; add `ReserveBounded(expected, max_bytes)` and wire it into `HashAgg`/`HashJoin` (using `hj.children[0]->estimated_rows` for join build, propagated through `CreateWorkerSink()`, lazy on first non-empty grouped chunk) and parallel combine; reuse stored `Slot::hash` via `ForEachEntry()` in `HashAgg` combine; inline `Vector::IsNull` and power-of-2 shift/mask `TupleDataCollection::RowPtr`; hoist `UnifiedVectorFormat` into `EqualCompactRowRangeToUnified`, `AppendRowFromUnified`, and rollback-safe column-major `AppendChunk`/`TryAppendChunk`.
- **Semantics & Parity:** Preserve 100% spill-threshold accuracy, global OOM/memory-pool arbitration invariants, Runtime Filter zero-false-negative guarantees (NULL/NaN/composite/null-safe/overflow/merge), bit-for-bit hash parity across all 5 `RowLayout` hash paths, and 24/24 OLAP Row vs Columnar parity.

### Non-Goals / Anti-Goals
- **No separate single-column inline-key `HashAgg` state machine (2B):** Avoid duplicating `HashAgg` grouping, spill, and combine state machines; all F3 upgrades apply uniformly across all key arities and operators.
- **No `HashAgg` spill file consolidation (Direction 3) or `CooperativeScheduler::SpinForHandoff` / Sync WAL changes (Direction 4):** Keep this iteration strictly focused on 2A execution runtime infrastructure.
- **No relaxing memory limits or caching stale global budgets inside `OperatorMemoryPool`:** `OperatorMemoryPool::ShouldSpill()` remains thread-safe, stateless, and exact on every invocation.

---

## 3. Architecture & Detailed Design

### F1. `OperatorMemoryPool` Fast-Path & Growth-Gated Spill Checks

#### 3.1 `RootMemoryPool` & `OperatorMemoryPool` (`src/common/memory_pool.{hpp,cpp}`)
1. **Precompute `olap_soft_cap_` once in `RootMemoryPool`'s constructor:**
   - `global_limit_` and `oltp_shield_bytes_` (hence `OlapCapBytes()`) are verified immutable after `RootMemoryPool` construction.
   - Store `uint64_t olap_soft_cap_ = 0;` initialized once via `(olap_cap / kOlapSpillSoftRatioDen) * kOlapSpillSoftRatioNum + ((olap_cap % kOlapSpillSoftRatioDen) * kOlapSpillSoftRatioNum) / kOlapSpillSoftRatioDen;`, eliminating two 64-bit division/modulo instructions from every `ComputeArbitratedBudget()` call.
2. **Eliminate redundant loads and duplicate `ProtectedFloorBytes` in `OperatorMemoryPool::ShouldSpill`:**
   - Add an early exit `if (work_mem_bytes_ == 0u && root_ == nullptr) return false;`.
   - Load `const MemoryClass cls = MemClass();` and `const uint64_t used = UsedBytes();` **once** at the top of `ShouldSpill` (do not re-call `UsedBytes()`).
   - When `work_mem_bytes_ > 0u && is_spillable_`:
     - Compute `base_floor = std::min<uint64_t>(work_mem_bytes_, RootMemoryPool::kMinArbitratedWorkMemBytes)`.
     - For `cls == MemoryClass::STANDARD`: `member_floor_0 = base_floor` and `shortcut_floor = base_floor` (zero extra atomic loads!).
     - For `cls == MemoryClass::OLTP_SHIELDED`: load `cur_oltp = root_->OltpShieldedBytes()` and `members = stage_group_ ? max(1, stage_group_->ActiveMemberCount()) : 1` **once**:
       - `member_floor_0` (for clamping `stage_budget / members` with `additional_bytes = 0`): uses `oltp_floor` iff `shield > 0 && cur_oltp <= shield`.
       - `shortcut_floor` (for `ShouldSpill`'s protected-floor shortcut with caller `additional_bytes`): uses `member_floor_0` iff `shield > 0 && cur_oltp <= shield && additional_bytes <= (shield - cur_oltp)`, else `base_floor` — preserving **100% bit-identical semantics** to the existing `EffectiveWorkMemBytesForClass(cls)` + `ProtectedFloorBytes(cls, additional_bytes)` behavior!
     - If `root_ == nullptr || root_->MaxQueryMemoryBytes() == 0u`: `eff_budget = work_mem_bytes_` directly without calling `ComputeArbitratedBudget`.

#### 3.2 Accurate Growth Prediction & Growth-Gated + Bounded-Stride Spill Checks in Operators
- **Add `TupleDataCollection::NextDataBlockGrowthBytes() const noexcept` (`src/runtime/tuple_data_collection.hpp`):**
  - Returns `((row_count_ & rows_per_block_mask_) == 0u && (row_count_ >> rows_per_block_shift_) >= data_blocks_.size()) ? static_cast<uint64_t>(block_bytes_) : 0u;` (exact impending `DataBlock` allocation size!).
- **Update `NextNewGroupGrowthBytes(const HashAggState&)` (`src/execution/operators/hash_agg_internal.hpp:148-158`):**
  - Add `(state.group_keys != nullptr ? state.group_keys->NextDataBlockGrowthBytes() : 0u)` alongside `group_ht.NextGrowthBytes()`, `groups` capacity doubling, and `state_arena` block growth so `DataBlock` boundaries are caught **before** allocating 64 KiB in RAM under tight `64 KiB` `work_mem` budgets!
- **Add `NextJoinBuildGrowthBytes(const HashJoinState&)` (`src/execution/operators/hash_join_build.cpp`):**
  - Sums `build_ht.NextGrowthBytes()` + `(build_tuples != nullptr ? build_tuples->NextDataBlockGrowthBytes() : 0u)` + `next_in_chain` capacity doubling (`size == capacity`) + `key_buckets` capacity doubling (`size == capacity`), replacing the hardcoded `+ 32` at `hash_join_build.cpp:584` and `1060` (which previously made `growth > 0` unconditionally true on every single row!).
- **Call sites updated with `(growth > 0u || (counter & 255u) == 0u)` pre-check + `tracker.UsedBytes() != used_before` post-check:**
  1. `HashAggSink::Consume` (`src/execution/operators/hash_agg_sink.cpp`):
     - Stage 2 grouped loop (`752, 785`): pre-insert `(growth > 0u || (new_groups_checked & 255u) == 0u) && tracker.ShouldSpill(growth)`; post-insert `tracker.UsedBytes() != used_before && tracker.ShouldSpill()`. (Post-Stage-3 line `836` still checks `ShouldSpill()` once per chunk.)
     - `has_unbounded_dynamic_agg` path (`646, 679, 700, 713`): pre-insert gated on `(growth > 0u || (new_groups_checked & 255u) == 0u)`; post-insert gated on `tracker.UsedBytes() != used_before`; post-dynamic-agg-update checks (`700, 713`) gated on `tracker.UsedBytes() != dyn_used_before`.
  2. `HashAggSink::CombineTypedWorkers` (`hash_agg_combine.cpp:293, 343`) & `CombineAndFinalizeTypedParallel` (`hash_agg_combine.cpp:739, 791`):
     - Pre-insert `(growth > 0u || (new_groups_checked & 255u) == 0u) && tracker.ShouldSpill(growth)`; post-insert `tracker.UsedBytes() != used_before && tracker.ShouldSpill()`.
  3. `HashJoinBuildSink::Consume` (`hash_join_build.cpp:544, 584, 634`) & `CombineTypedWorkers` (`1060`):
     - Pre-append (`584, 1060`) `(growth > 0u || (r & 255u) == 0u) && tracker.ShouldSpill(growth)`; NULL-key preserved build path (`544`) `(null_growth > 0u || (r & 255u) == 0u) && tracker.ShouldSpill(null_growth)`; post-append (`634`) `tracker.UsedBytes() != used_before && tracker.ShouldSpill()`, plus a single end-of-chunk `ShouldSpill()` check when rows were appended.

---

### F2. Vectorized In-Place `RuntimeFilterState::FilterChunk` & Expanded Dense Integer Bitset

#### 3.3 In-Place `SelectionVector` Filtering (`src/execution/runtime_filter.cpp`, `src/execution/operators/seq_scan.cpp`, `src/columnar/columnar_scan_session.{hpp,cpp}`)
- Update `RuntimeFilterState::FilterChunk` and `FilterChunkComposite` to support **`in_sel == out_sel`** (in-place compaction):
  - Because `out_n <= i` holds at every iteration `i in [0, in_count)`, writing `out_ptr[out_n++] = row` never overwrites unread indices when `in_sel == out_sel`!
  - Three cases handled explicitly:
    - `in_sel == nullptr` (identity `[0..in_count)`): `out_sel->indices.resize(in_count);` write surviving rows into `out_sel->indices.data()`, then `out_sel->indices.resize(out_n)`.
    - `in_sel == out_sel` (in-place): `assert(out_sel->indices.size() >= in_count);`, read `out_ptr[i]`, compact into `out_ptr[out_n++] = row`, then `out_sel->indices.resize(out_n)`.
    - `in_sel != nullptr && in_sel != out_sel`: `out_sel->indices.resize(in_count);`, read `in_ptr[i]`, write `out_ptr[out_n++] = row`, then `out_sel->indices.resize(out_n)`.
  - **Pass-through (`!published` / no active filter) contract preserved for BKA `RunRuntimeFilterCascadeMask` (`index_scan.cpp:1264-1275`):**
    - When `in_sel == out_sel`: `out_sel->indices.resize(in_count); return in_count;` (zero copy).
    - When `in_sel == nullptr`: STILL populates `out_sel->indices` with `[0..in_count)` so callers that read `out_sel->indices[i]` unconditionally never see an empty vector!
  - On `IsAlwaysFalse()` or `SQL_NULL` / `CONSTANT` NULL: `out_sel->clear(); return 0;`.
- Update `BuildPushedRuntimeFilters` (`src/execution/operators/seq_scan.cpp:500-557`):
  - Pass `in_out_sel` directly as BOTH `cur_sel` (when `!in_out_sel->empty()`) and `out_sel` — **deleting per-mini-block `SelectionVector next_sel;` heap allocation completely!**
  - Pass `nullptr` for `jsonb_scratch` when `!is_composite && state->key_type.id != TypeId::JSONB` (avoiding unused `std::string` construction on fixed-width/TEXT/BYTEA filters).
- Reuse `SelectionVector comp_sel` on `ColumnarScanSession::WorkerState` (`src/columnar/columnar_scan_session.{hpp,cpp}`):
  - **Critical invariant:** Call `w->comp_sel.clear();` at the start of every Mini-Block before the `composite_rf_indices_` loop (so Mini-Block `N` indices never leak into Mini-Block `N+1`), and slice iff `comp_count < mb_sel_count && !w->comp_sel.empty()`.

#### 3.4 Expanded 0%-FP Dense Integer Bitset (`src/execution/runtime_filter.{hpp,cpp}`, `src/execution/operators/hash_join_build.cpp`)
- **Two distinct span caps (preserving existing exact-IN-list behavior & `range_asof_join_rf_test.cpp:641`):**
  - Keep `kMaxDenseBitsetSpan = 4096` (`512 B`, `<= 65` words) inside `FinalizeExactOrBitset()` for small `<= kMaxExactRfKeys (128)` exact sets (so 3 sparse keys `{5, 100000, 500000}` stay a 24-byte sorted exact IN-list instead of allocating 62 KiB!).
  - Add `kMaxLargeDenseBitsetSpan = 2'097'151` (`(1LL << 21) - 1`, exact `32'768` words = **`256 KiB`**) strictly for `> kMaxExactRfKeys` in-memory builds via `TryBuildDenseBitsetFromCollections` (governed by `max_bitset_bytes = std::min<size_t>(256ULL * 1024ULL, max_bloom_bytes)` and `tracker.TryReserve(bit_bytes)`).
- **Supported types:** `TypeSupportsDenseBitset(TypeId id)` = `INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ` (all 5 int64-backed types already handled by `TryExtractInt64Value` / `TryExtractInt64FromVector`; wide microsecond timestamp spans `> 2'097'151` are rejected in O(1) while tight windows and integer PKs get 0%-FP zero-hash bitsets!).
- **Store `uint64_t bitset_span = 0;` on `RuntimeFilterState`** alongside `int64_t bitset_min_val = 0;` and `std::vector<uint64_t> bitset_words;`.
- **Unified builder helper on `RuntimeFilterState`:**
  ```cpp
  // Builds an exact 0%-FP dense integer bitset covering `[min_val, max_val]`
  // across 1 (serial) or up to 16 (parallel) in-memory `TupleDataCollection`s.
  // Checks BOTH `CompactRowHasDisqualifiedNullKey` AND `RowLayout::IsNull(ptr,
  // key_col_idx)` (safe even on `IS NOT DISTINCT FROM` null-safe multi-key
  // joins). On `tracker.TryReserve(bit_bytes)` success, releases any redundant
  // `bloom` memory and sets `dense_bitset_enabled = true`.
  bool TryBuildDenseBitsetFromCollections(
      const RowLayout& build_layout,
      std::span<const TupleDataCollection* const> collections,
      size_t key_col_idx, const std::vector<bool>& null_safe_keys,
      size_t num_join_keys, size_t max_bitset_bytes);
  ```
- **Serial `BuildFromInMemoryBuild` (`runtime_filter.cpp:670-760`):**
  - When `TypeSupportsDenseBitset(key_type.id)` and `est > kMaxExactRfKeys`:
    - Run a fast unboxed Pass 1 over `build_tuples` tracking `(min_i64, max_i64)` and `has_non_null_key` (skipping disqualified NULLs and `RowLayout::IsNull(ptr, key_col_idx)`).
    - If `!has_non_null_key`: publish empty (`IsAlwaysFalse()`) immediately with zero Bloom/bitset allocation!
    - Otherwise set `min_val`, `max_val` (constructed once from `min_i64`/`max_i64`), `min_max_valid = true`, `exact_overflowed = true` (preserving PAX ZoneMap and IndexScan bound tightening!).
    - Attempt `TryBuildDenseBitsetFromCollections(build_layout, {&build_tuples}, ...)`. If it succeeds, publish immediately — **never allocates or hashes into `bloom` at all!**
    - If span `> kMaxLargeDenseBitsetSpan` or `TryReserve` fails: fall back cleanly to `bloom.Init(...)` + Pass 2 hash insertion.
- **Parallel `HashJoinBuildSink::CombineAndFinalizeTypedParallel` (`hash_join_build.cpp:1665-1682`):**
  - Inside the `MergeFrom` loop (`p = 0..15`), call `part_rfs[p][rf_i].reset();` immediately after `merged_rf->MergeFrom(*part_rfs[p][rf_i]);` to release up to `16 * 256 KiB = 4 MiB` of per-partition Bloom memory **before** reserving the merged bitset!
  - After `merged_rf->FinalizeExactOrBitset()`: if `!merged_rf->is_composite && merged_rf->has_non_null_key && !merged_rf->dense_bitset_enabled && !merged_rf->exact_in_list_enabled && merged_rf->min_max_valid`:
    - Gather the non-empty `part->build_tuples.get()` pointers from `state_->in_mem_partitions` and call `merged_rf->TryBuildDenseBitsetFromCollections(build_layout, colls, spec.build_key_idx, state_->null_safe_keys, k, max_bitset_bytes)`.
    - On success, `merged_rf->bloom.Reset()` frees the merged Bloom filter and publishes the 0%-FP dense bitset; on `TryReserve` refusal under tight memory caps, `merged_rf->bloom` stays active (graceful degradation).

#### 3.5 Vectorized `FilterChunk` with Hoisted Layout/Type Dispatch & Two-Stage Prefetched Bloom (`src/execution/runtime_filter.cpp`)
- Short-circuit `vec.type().id == TypeId::SQL_NULL || (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0))` immediately (`out_sel->clear(); return 0;`).
- Unpack `UnifiedVectorFormat fmt;` **once** over `const size_t unpack_count = (in_sel != nullptr) ? chunk.size() : in_count; vec.ToUnifiedFormat(unpack_count, &fmt);` (prevents OOB on static `IdentitySelTable`/`ZeroSelTable` when `chunk.size() > 1024` and `in_sel` holds indices `>= 1024`; zero heap allocation for standard `<= 1024` batches!).
- Hoist `all_valid = fmt.all_valid`, `v_sel = fmt.sel`, `is_flat = (vec.vector_type() == VectorType::FLAT)`, and `switch (vec.type().id)` **ONCE outside the row loop**:
  1. **Fast Path 1 (`dense_bitset_enabled`):**
     - Dispatch `INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ` once outside the loop.
     - Use exact UB-free sign-bit-flipped unsigned range test:
       ```cpp
       const uint64_t u_lo = static_cast<uint64_t>(bitset_min_val) ^ (uint64_t{1} << 63);
       // Per row:
       const uint64_t u_v = static_cast<uint64_t>(iv) ^ (uint64_t{1} << 63);
       const uint64_t off = u_v - u_lo;
       if (u_v >= u_lo && off <= max_bit &&
           ((words[off >> 6] >> (off & 63u)) & uint64_t{1}) != 0u) {
         out_ptr[out_n++] = row;
       }
       ```
       (Verified exact for all `int64_t` values including `INT64_MIN`/`INT64_MAX` and `v < lo`.)
     - Dedicated tight loop for `is_flat && all_valid && in_sel == nullptr` reading `data[i]` directly.
  2. **Fast Path 2 (`exact_in_list_enabled`):**
     - Hoist `ToUnifiedFormat` and `INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ` outside the loop when `!exact_int64_values.empty()`.
  3. **Fast Path 3 (`Min/Max + BlockedBloomFilter`):**
     - Add `inline void PrefetchBlock(uint64_t h) const noexcept` on `BlockedBloomFilter` (`__builtin_prefetch(&blocks_[h & (num_blocks_ - 1)], 0, 1)`).
     - For fixed-width scalar types (`INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC`, `BOOLEAN`) when `vec.type() == key_type` (with safe fallback for any type mismatch):
       - Hoist unboxed `lo`/`hi` bounds once outside the loop.
       - **Stage A (compact & batch-hash):** Filter `!IsNull` + `v >= lo && v <= hi` into a stack buffer `cand_rows[kStandardVectorSize]` (or `std::vector` when `in_count > kStandardVectorSize`) and compute each candidate's exact canonical 64-bit hash into `cand_hashes[]` via `RowLayout::HashSingleFixedValue<T>(v, /*seed=*/0)` (single source of truth with `RowLayout::HashCompactRowRange`).
       - **Stage B (prefetched Bloom probe):** If `check_bloom`, loop `k = 0..cand_count-1`: prefetch `bloom.PrefetchBlock(cand_hashes[k + 16])` when `k + 16 < cand_count`, probe `bloom.MayContainHash(cand_hashes[k])`, write `out_ptr[out_n++] = cand_rows[k]`.
     - For varlen/composite types (`TEXT`, `BYTEA`, `JSONB`, `UUID`, `INTERVAL`, `ARRAY`, `STRUCT`): hoist `ToUnifiedFormat` for `IsNull` + Min/Max + Bloom probe with prefetch.

---

### F3. Fast 64-Bit `RowLayout` Hashing, `ReserveBounded()` & Hash Reuse, Inline `IsNull` / Power-of-2 `RowPtr`, & Hoisted `TupleDataCollection`

#### 3.6 Inline 64-Bit Bijective Mixer for Fixed-Width `RowLayout` Hashing (`src/common/hash_utils.hpp`, `src/runtime/tuple_data_collection.{hpp,cpp}`)
- Keep `HashRawBytes64` / `HashBytes64` (`XXH3_64bits_withSeed`) **completely untouched** (preserving persisted PAX / delete-map checksums and SIMD varlen string hashing!).
- Add inline SplitMix64-avalanched 64-bit primitives in `src/common/hash_utils.hpp`:
  ```cpp
  [[nodiscard]] constexpr uint64_t Avalanche64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  [[nodiscard]] constexpr uint64_t HashInit64(uint64_t seed) noexcept {
    return Avalanche64(seed ^ 0x517cc1b727220a95ULL);
  }

  constexpr void HashCombine64(uint64_t* h, uint64_t v) noexcept {
    *h = Avalanche64((*h * 0x9e3779b97f4a7c15ULL) ^ (v + 0x517cc1b727220a95ULL));
  }

  [[nodiscard]] constexpr uint64_t HashFinalize64(uint64_t h,
                                                  uint64_t seed) noexcept {
    return Avalanche64(h ^ (seed * 0x9e3779b97f4a7c15ULL));
  }
  ```
- Funnel `RowLayout`'s `HashInit`, `MixU64`, `HashFinalize`, and `MixInt128` (`tuple_data_collection.cpp:69-108`) through `HashInit64` / `HashCombine64` / `HashFinalize64` (keeping `HashRawBytes64` for `MixBytes` (`TEXT`/`BYTEA`/`JSONB`) and `MixUuid`, folding its 64-bit output into `HashCombine64`).
- Expose `RowLayout::HashSingleFixedValue<TypeId T>(StorageT val, uint64_t seed)` (in `tuple_data_collection.hpp`) so `RuntimeFilterState::FilterChunk` shares the **exact same single source of truth** as `RowLayout::HashCompactRowRange`.
- **Single-pass fused `HashVectorTupleBatch` / `HashVectorTupleBatchUnified`:**
  - When `vecs.size() == 1`, fixed-width column, `FLAT && all_valid`: precompute `pre_mix` (`HashInit64(seed)` combined once with `kNonNullMixTag`) and run **ONE pass** over `data[0..count-1]` (cutting passes over `out_hashes` from 3 → 1 and removing `sel[r]` indirection).
  - For multi-column `FLAT && all_valid` columns, branch on `fmt->vector_type == VectorType::FLAT` to read `data[r]` directly.

#### 3.7 `LinearProbingHashTable::ReserveBounded()` Wiring & Zero-Rehash Parallel `HashAgg` Combine
1. **Add `ForEachEntry` and `ReserveBounded` on `BasicLinearProbingHashTable` (`src/runtime/hash_table.hpp`):**
   - `ForEachEntry(Fn&& fn)`: visits every occupied `(slots_[i].hash, slots_[i].payload)` where `salts_[i] != kEmptySalt`.
   - `ReserveBounded(size_t expected_entries, uint64_t max_bytes)`: no-op if `capacity_ != 0` or `expected_entries == 0` or `max_bytes < BytesForCapacity(kInitialCapacity)`. Computes the exact power-of-two `target_cap` needed for `expected_entries` at 0.70 load factor, clamped down so `BytesForCapacity(target_cap) <= max_bytes` (exact `17 * cap + 16` math — never overshoots tight `work_mem` budgets like `64 KiB` / `4 KiB`!), then calls `Rehash(target_cap)`.
2. **Zero-rehash Phase 1 in `HashAggSink::CombineAndFinalizeTypedParallel` (`hash_agg_combine.cpp:605-626`) and serial `CombineTypedWorkers` (`259-270`):**
   - When `src->group_ht.Size() == src->groups.size()` (verified always true for grouped `HashAggState`, with fallback to `HashCompactRow` if ever unequal): call `src->group_ht.ForEachEntry(...)` directly to harvest `(gid, h)` with **zero `RowPtr` lookups and zero `HashCompactRow` calls** (keeping `kCancelCheckStride` cancellation checks).
3. **Wire `ReserveBounded` in all 4 hot sites (strictly budget-bounded):**
   - **Site 1 (`HashAggSink::CombineAndFinalizeTypedParallel`, `hash_agg_combine.cpp:693`):** Reserve `ps->group_ht.ReserveBounded(max_input_refs, max_ht_bytes)` and `ps->groups.reserve(std::min(max_input_refs, ...))` where `max_ht_bytes = (part_work_mem > 0) ? (part_work_mem / 4u) : (16ULL * 1024ULL * 1024ULL)`.
   - **Site 2 (`HashJoinBuildSink::CombineAndFinalizeTypedParallel`, `hash_join_build.cpp:1543`):** Reserve `part.build_ht.ReserveBounded(dedup_build_keys ? max_input_part_rows : part_row_total, max_ht_bytes)`.
   - **Site 3 (`HashAggSink`, `pipeline_builder_analytics.cpp` → `HashAggSink` + `CreateWorkerSink`):** Propagate `estimated_groups` (`node.estimated_rows`, capped `<= 65536`) into `HashAggSink` and `CreateWorkerSink()`. Call `ReserveBounded(estimated_groups, max_ht_bytes)` lazily on the first non-empty chunk **strictly AFTER** the ungrouped `!has_set_id_col && num_group_cols == 0` fast path (`hash_agg_sink.cpp:483`) and only when `!state_->spilled && !state_->tracker.ShouldSpill(bytes)`.
   - **Site 4 (`HashJoinBuildSink`, `pipeline_builder_joins.cpp` → `HashJoinBuildSink` + `CreateWorkerSink`):** Propagate **build-side** `hj.children[0]->estimated_rows` (NOT `hj.estimated_rows`! Divided by worker count in `CreateWorkerSink()`, capped `<= 65536`), and call `ReserveBounded` lazily on the first non-empty chunk in `Consume()` when `!state_->spilled`.

#### 3.8 Inline `Vector::IsNull`, Power-of-2 `TupleDataCollection::RowPtr`, & Hoisted `UnifiedVectorFormat` Loops
1. **Inline `Vector::IsNull(size_t idx)` (`src/runtime/vector.hpp`):**
   - Move `Vector::IsNull` inline into `src/runtime/vector.hpp` (`VectorBuffer`, `ValidityMask::RowIsValid`, and `PhysicalIndex` are already complete before `Vector`), removing the out-of-line definition from `src/runtime/vector.cpp`.
2. **Power-of-2 `rows_per_block_` + Inline `TupleDataCollection::RowPtr` (`src/runtime/tuple_data_collection.{hpp,cpp}`):**
   - In `TupleDataCollection` constructor:
     - `const size_t raw_rows = block_bytes_ / layout_.row_width();` (`>= 1`)
     - `rows_per_block_ = std::bit_floor(raw_rows);` (`<bit>`)
     - `rows_per_block_shift_ = static_cast<uint32_t>(std::countr_zero(rows_per_block_));`
     - `rows_per_block_mask_ = rows_per_block_ - 1u;`
     - `row_width_ = layout_.row_width();`
     - Shrink `block_bytes_ = rows_per_block_ * row_width_;` (eliminating unreachable trailing block RAM!).
     - Expose `block_bytes()` and `heap_block_bytes()` getters; copy `rows_per_block_shift_`, `rows_per_block_mask_`, and `row_width_` in move constructor & move assignment; use shift/mask in `AllocateRowSlotImpl` and `EstimateSerializedRowAdditionalBytes`.
     - Update `tests/unit/memory_governance_test.cpp:1970-1971` to assert `tdc.block_bytes() + tdc.heap_block_bytes()` (exact allocated block size).
   - Move `RowPtr(uint64_t row_id)` inline into `tuple_data_collection.hpp`:
     ```cpp
     [[nodiscard]] const uint8_t* RowPtr(uint64_t row_id) const noexcept {
       assert(row_id < row_count_);
       const size_t block_idx = static_cast<size_t>(row_id >> rows_per_block_shift_);
       const size_t offset_in_block =
           static_cast<size_t>(row_id & rows_per_block_mask_) * row_width_;
       return data_blocks_[block_idx].get() + offset_in_block;
     }
     ```
3. **Hoisted `UnifiedVectorFormat` in `RowLayout`, `TupleDataCollection`, & `HashAggSink`:**
   - Add `RowLayout::EqualCompactRowRangeToUnified(compact_row, start_col, vecs, fmts, vec_row)` and `TupleDataCollection::AppendRowFromUnified(cols, fmts, row_idx)` (handling `SQL_NULL` / `CONSTANT NULL` via `fmt.IsValid(phys)` and passing logical `row_idx` to `vecs[i].GetValue(row_idx)` for `ARRAY`/`STRUCT`).
   - Add `RowLayout::HashVectorTupleBatchUnified(vecs, fmts, count, seed, out_hashes, jsonb_scratch)` reusing already-unpacked `fmts`.
   - In `HashAggSink::Consume`: inside `consume_key_view(key_vecs)` (so `GROUPING SETS` synthetic `set_id` + `CONSTANT NULL` vectors are unpacked accurately!), resize and unpack `key_fmts_` once per `consume_key_view` call, then reuse `key_fmts_` across `HashVectorTupleBatchUnified`, `EqualCompactRowRangeToUnified`, and `AppendRowFromUnified`!
   - Upgrade `TupleDataCollection::AppendChunk` & `TryAppendChunk` to column-major batch writes (hoisting `ToUnifiedFormat` and `TypeId` dispatch once per column across all rows):
     - Handle multi-block chunks cleanly when `rows_per_block_ < chunk.size()` (e.g. wide rows).
     - In `TryAppendChunk`: snapshot `{data_blocks_.size(), heap_blocks_.size(), large_heap_blocks_.size(), prev_heap_used, tracked_bytes_, row_count_}` before allocating slots; keep `row_count_` untouched until all columns succeed; on any `OUT_OF_MEMORY` failure, truncate newly pushed blocks, restore `heap_blocks_.back().used`, release `tracked_bytes_ - prev_tracked` from `tracker_`, restore `tracked_bytes_`, and return `st` cleanly!

---

## 4. Verification Plan

1. **Unit & Integration Tests:**
   - `tests/unit/memory_governance_test.cpp`: `olap_soft_cap_` parity, `ShouldSpill` under `STANDARD` and `OLTP_SHIELDED` (including `cur_oltp <= shield < cur_oltp + additional_bytes`), updated `tdc.block_bytes() + tdc.heap_block_bytes()`.
   - `tests/unit/range_asof_join_rf_test.cpp`: preserve existing sparse exact-IN-list test (`<= 128` keys, `span = 499,995` stays exact IN-list); add tests for in-place `FilterChunk` (`out_sel == in_sel`), `in_sel != nullptr` with `chunk.size() > 1024`, `in_sel == nullptr` pass-through `[0..in_count)` contract, expanded dense bitset (`> 128` keys up to `span <= 2'097'151`, serial & multi-collection parallel, `INT64_MIN`/`INT64_MAX` probe safety, null-safe multi-key join, tight `TryReserve` Bloom fallback), and vectorized prefetched `Min/Max + Bloom` parity.
   - `tests/unit/compact_agg_join_unit_test.cpp` & `tests/unit/agg_radix_sort_test.cpp`: 17-type cross-path hash parity (`HashVectorTuple` == `HashVectorTupleBatch` == `HashVectorTupleBatchUnified` == `HashCompactRowRange` == `HashSingleFixedValue`), `ForEachEntry` & `ReserveBounded` (including tight `work_mem` cap), power-of-2 `RowPtr` (`rows_per_block == 1` wide rows & move ctor/assign), `EqualCompactRowRangeToUnified`, `AppendRowFromUnified`, column-major `AppendChunk`, and `TryAppendChunk` mid-chunk `OUT_OF_MEMORY` rollback.
   - Full `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `AggJoinSpillTest`, `AggRadixSortIntegrationTest`, `HashJoin*`, `Spill*`, ASan+UBSan, `-Wall -Wextra -Wpedantic` (0 warnings), `scripts/check_layer_deps.py` (0 SCCs).
2. **`-O3` OLAP Macro Benchmarks & CPU Profiles (`opt-olap-numeric-cse` → `opt-olap-runtime-infra`):**
   - `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-numeric-cse.json --save opt-olap-runtime-infra`
   - Profile `olap/tpch_q18/columnar`, `olap/tpch_q03/columnar`, and `olap/tpch_q01/columnar` to confirm major drops across all three, 24/24 Row vs Columnar parity, and 0 regressions.
