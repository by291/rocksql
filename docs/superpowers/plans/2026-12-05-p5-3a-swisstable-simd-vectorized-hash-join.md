# Phase 5.3a: SwissTable 16B SIMD Hash Table & Vectorized `HashJoin` Probe / Prefetching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `LinearProbingHashTable` to 16-byte tail-mirrored SwissTable SIMD group probing (ARM64 NEON + x86_64 SSE2 + borrow-free portable 8B SWAR) and vectorize `HashJoin` hashing, two-stage software prefetching, column-major build gathering, and zero-copy probe payload projection across all 8 join types.

**Architecture:** Refactor `LinearProbingHashTable` in `src/execution/hash_table.hpp` into `BasicLinearProbingHashTable<GroupPolicy>` (with `using LinearProbingHashTable = BasicLinearProbingHashTable<>`) using 16-byte tail-mirrored `salts_`, triangular group probing, `PrefetchGroup`, and `FindSingleHashCandidate`; add bit-exact `RowLayout::HashVectorTupleBatch` and `TupleDataCollection::GatherColumns` (supporting `kNullRowId`) in `src/execution/tuple_data_collection.{hpp,cpp}`; unify all 4 `HashJoinState` probe engines plus `HashJoinBuildSink::Consume`, `PartitionSpilledProbeBatch`, and `Drain()` on reusable worker-local buffers, two-stage `__builtin_prefetch`, and type-safe zero-copy `ReferenceAndSlice` projection.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, `CMAKE_CXX_EXTENSIONS OFF`), ARM64 NEON (`<arm_neon.h>`) / x86_64 SSE2 (`<emmintrin.h>`) / portable 8B SWAR, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), Python `pytest` + `psycopg` (`tests/e2e/`).

**Spec:** [2026-12-05-p5-3a-swisstable-simd-vectorized-hash-join-design.md](../specs/2026-12-05-p5-3a-swisstable-simd-vectorized-hash-join-design.md)

## Global Constraints
- Strictly preserve RockSQL code style: **clean logical blank lines** between logical phases/guards and **detailed comments** explaining invariants, bitmask math, prefetching stages, lifetimes, and edge cases.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`.
- **Zero `git push`**: keep all commits local on `main`.
- **Bit-exact hash parity**: `RowLayout::HashVectorTupleBatch` MUST match `RowLayout::HashVectorTuple` and `RowLayout::HashCompactRowRange` bit-for-bit across all 16 `TypeId`s and all `VectorType`s (preserving Grace-Hash spill routing & `CombineBuildStates`).
- **Zero cross-chunk upstream `VectorBuffer` pinning (Critical Invariant C1)**: `local->cand_chunk`, `local->mark_test_vec`, and `active_key_vecs_` MUST release all shared `VectorBuffer` refs before returning from `Execute()` / `ProbeBatch()` (including error/cancellation paths).
- **Exact `MemoryTracker` byte accounting**: `LinearProbingHashTable` tracks `(capacity_ + 16) * sizeof(uint8_t) + capacity_ * sizeof(Slot)` and returns to `0` bytes after `Reset()`.

## Review Focus
1. **Adjacent `(b, b ^ 1)` salt pairs in `SwissGroupPortable`**: Borrow-free `HasZeroByteExact` (`~(((x & 0x7F...) + 0x7F...) | x) & 0x80...`) must match NEON/SSE2 identically across all 16 lanes, including wrap-around tail-mirror positions `[0..15]` and `[cap-15..cap-1]` (pinned in Task 1).
2. **Forced 64-bit hash collisions in `FindSingleHashCandidate`**: Distinguishing `MISS`, `SINGLE_CANDIDATE`, and `MULTI_CANDIDATE` across multi-group triangular probe chains so Stage-2 equality checks never miss a colliding key (pinned in Task 1 & Task 3).
3. **`GatherColumns` `kNullRowId`, `dst_row_offset > 0`, and `n > kStandardVectorSize`**: Checking `row == nullptr || IsNull` strictly before pointer arithmetic, calling `dst_val.SetValid(dst_row_offset + i)` on non-NULL rows, and falling back to heap storage when `ptr_scratch == nullptr && n > kStandardVectorSize` (pinned in Task 2).
4. **`ProbeMarkBatch` (`mark_uncorrelated_equi`) 3VL `NULL` vs `FALSE`**: Using `local->probe_has_null_key` so NULL probe keys produce `NULL` even when `total_build_rows > 0 && !build_has_null_key`, and empty `build_ht` with `total_build_rows > 0` produces constant `NULL` (pinned in Task 3).
5. **Zero-copy `ProjectProbeColumns` / `ProjectProbeColumnsIdentity` type safety & zero-pinning**: Guarding `src.type() == dst.type()` (never mutating `output->data(c).type_` on untyped `SQL_NULL` inputs), using `probe_sel.get_index(i)` on fallback, and releasing `local->cand_chunk` & `local->mark_test_vec` via RAII `CandChunkRefGuard` on every exit path (pinned in Task 3).

---

### Task 1: 16-Byte Tail-Mirrored SwissTable SIMD `LinearProbingHashTable`

**Files:**
- Modify: `src/execution/hash_table.hpp`
- Modify: `CMakeLists.txt` (register `tests/unit/phase5_3a_swisstable_hash_join_test.cpp` in `rocksql_unit_tests`)
- Create: `tests/unit/phase5_3a_swisstable_hash_join_test.cpp`

**Interfaces:**
- Consumes: `MemoryTracker`
- Produces:
  - `enum class HashLookupHint : uint8_t { MISS = 0, SINGLE_CANDIDATE = 1, MULTI_CANDIDATE = 2 };`
  - `SwissGroupPortable` & `SwissGroupNative` (ARM64 NEON / x86_64 SSE2 / portable fallback)
  - `template <typename GroupPolicy = SwissGroupNative> class BasicLinearProbingHashTable` + `using LinearProbingHashTable = BasicLinearProbingHashTable<>;`
  - Public methods (all existing APIs preserved) + `PrefetchGroup(uint64_t hash) const noexcept` + `FindSingleHashCandidate(uint64_t hash, uint64_t* out_payload) const noexcept`

- [ ] **Step 1: Register test file in `CMakeLists.txt` and write failing unit test `Phase53aTest.SwissTableSimdVsSwarParityWraparoundCollisionsAndMemory`**

Cover in `tests/unit/phase5_3a_swisstable_hash_join_test.cpp`:
1. Exhaustive lane-by-lane equivalence between `SwissGroupNative` and `SwissGroupPortable` across all 16 lanes, including adjacent `(b, b ^ 1)` pairs (`0x80`/`0x81`, `0xFE`/`0xFF`), all-empty, all-matching, and random 16-byte windows.
2. Dual-backend table parity (`BasicLinearProbingHashTable<SwissGroupNative>` vs `BasicLinearProbingHashTable<SwissGroupPortable>`) over 50,000 keys, wrap-around hashes targeting `[cap - 15 .. cap - 1]` and `[0 .. 15]`, `Reserve()`, multi-step `Rehash()` (`64 -> 65536`), and exact `MemoryTracker::used_bytes() == ht.MemoryBytes()` + `NextGrowthBytes()` accounting (0 bytes after `Reset()`).
3. Forced 64-bit hash collisions (`20` distinct payloads sharing identical `hash = 0xDEADBEEFCAFEBABEULL`) verifying `Find`, `Emplace`, `InsertUnique`, and `FindSingleHashCandidate` returning `MISS`, `SINGLE_CANDIDATE`, and `MULTI_CANDIDATE` accurately (including empty-table `capacity_ == 0` -> `MISS`).

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`SwissGroupPortable` / `HashLookupHint` / `FindSingleHashCandidate` not defined).

- [ ] **Step 3: Implement SwissTable 16B SIMD + borrow-free SWAR `BasicLinearProbingHashTable` in `src/execution/hash_table.hpp`**

1. Implement `SwissGroupPortable` using borrow-free `HasZeroByteExact` (`~(((x & 0x7F...) + 0x7F...) | x) & 0x80...`) and `SwissGroupNative` (ARM64 little-endian NEON `vceqq_u8` + `vshrn_n_u16(..., 4)` + `& 0x1111111111111111ULL`, x86_64 SSE2 `_mm_movemask_epi8`, else `SwissGroupPortable`).
2. Upgrade `BasicLinearProbingHashTable<GroupPolicy>` to allocate `salts_` of size `capacity_ + kGroupWidth`, maintain mirror writes via `SetSalt(idx, salt)` during `Emplace`, `InsertUnique`, and `Rehash` (iterating `0 .. capacity_ - 1` only), probe via triangular group jumps (`jump += kGroupWidth`), account for `(capacity + kGroupWidth) + capacity * sizeof(Slot)` in `MemoryTracker`, and expose `PrefetchGroup` and `FindSingleHashCandidate`.
3. Define `using LinearProbingHashTable = BasicLinearProbingHashTable<>;`.

- [ ] **Step 4: Build & verify all hash-table-backed operator tests pass**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "Phase53a|MemorySortDistinct|CompactAggJoin" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/hash_table.hpp tests/unit/phase5_3a_swisstable_hash_join_test.cpp
git commit -m "feat(exec): upgrade LinearProbingHashTable to 16B SwissTable SIMD with NEON/SSE2/SWAR"
```

---

### Task 2: Bit-Exact Batch Canonical Hashing (`HashVectorTupleBatch`) & Column-Major Gather (`GatherColumns`)

**Files:**
- Modify: `src/execution/tuple_data_collection.hpp`
- Modify: `src/execution/tuple_data_collection.cpp`
- Modify: `tests/unit/phase5_3a_swisstable_hash_join_test.cpp`

**Interfaces:**
- Consumes: `UnifiedVectorFormat`, `RowLayout` canonical mix helpers, `TupleDataCollection::RowPtr`
- Produces:
  - `void RowLayout::HashVectorTupleBatch(std::span<const Vector> vecs, size_t count, uint64_t seed, uint64_t* out_hashes, std::string* jsonb_scratch = nullptr, UnifiedVectorFormat* fmt_scratch = nullptr) const`
  - `static constexpr uint64_t TupleDataCollection::kNullRowId = UINT64_MAX;`
  - `void TupleDataCollection::GatherColumns(std::span<const uint64_t> row_ids, size_t src_col_offset, size_t col_count, DataChunk* dst, size_t dst_row_offset, size_t dst_col_offset, std::vector<const uint8_t*>* ptr_scratch = nullptr) const`

- [ ] **Step 1: Write failing unit test `Phase53aTest.HashVectorTupleBatchBitExactAndGatherColumnsParity`**

Cover in `tests/unit/phase5_3a_swisstable_hash_join_test.cpp`:
1. Row-for-row bit-exact parity (`batch[r] == HashVectorTuple(vecs, r, seed)`) across **all 16 `TypeId`s** (`BOOLEAN`, `INT4` including negatives verifying zero-extension, `INT8`, `FLOAT8` including `-0.0`/`+0.0`/`NaN`/`±Inf`, `NUMERIC`, `DATE` including pre-2000 negative days, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL` `'1 mon' == '30 days'`, `UUID`, `TEXT` with embedded `\0`, `BYTEA`, `JSONB` `'1' == '1.0'`, `ARRAY`, `STRUCT`, `SQL_NULL`), multi-column keys, `FLAT` (valid & nullable), `CONSTANT` (valid & NULL), `DICTIONARY` (sliced), `count == 0`, oversized `1500`-row batches, and multiple `seed` values.
2. `TupleDataCollection::GatherColumns` exact parity against `WriteCompactRowToChunkAt` across all scalar, varlen (`<= 12B` inline + `> 12B` out-of-line), and composite (`ARRAY`/`STRUCT`) types, out-of-order `row_ids`, mixed `kNullRowId` sentinel NULL-padding, non-zero `dst_row_offset` following an earlier NULL-bearing gather (verifying `SetValid`), `col_count == 0` / `row_ids.empty()` no-ops, and oversized `1500`-row gather with `ptr_scratch == nullptr`.

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`HashVectorTupleBatch` / `GatherColumns` not declared).

- [ ] **Step 3: Implement `RowLayout::HashVectorTupleBatch` and `TupleDataCollection::GatherColumns` in `src/execution/tuple_data_collection.{hpp,cpp}`**

1. Implement `RowLayout::HashVectorTupleBatch` column-major with hoisted `UnifiedVectorFormat` unpack, `kNonNullMixTag` before every non-NULL payload, `static_cast<uint64_t>(static_cast<uint32_t>(...))` zero-extension for `INT4`/`DATE`, logical row index `r` for `ARRAY`/`STRUCT` `vecs[col].GetValue(r)`, and `SQL_NULL` / `CONSTANT`-NULL fast `MixNull` loops.
2. Implement `TupleDataCollection::GatherColumns` with early return on `row_ids.empty() || col_count == 0`, stack fast-path (`n <= kStandardVectorSize`) + heap fallback (`n > kStandardVectorSize`) when `ptr_scratch == nullptr`, `FLAT` + `EnsureCapacity` before pointer extraction, NULL-first guard (`row == nullptr || IsNull`) strictly before offset arithmetic or `WriteCompactCellToVector`, and `dst_val.SetValid(dst_row_offset + i)` for non-NULL rows.

- [ ] **Step 4: Build & verify unit tests pass**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "Phase53a|MemorySortDistinct|CompactAggJoin|CompositeTypeCodec" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/tuple_data_collection.hpp src/execution/tuple_data_collection.cpp tests/unit/phase5_3a_swisstable_hash_join_test.cpp
git commit -m "feat(exec): add bit-exact HashVectorTupleBatch and column-major GatherColumns"
```

---

### Task 3: Vectorized `HashJoin` Probe, Two-Stage Prefetch, Zero-Copy Projection, Build & Drain

**Files:**
- Modify: `src/execution/operators/join_operators.hpp`
- Modify: `src/execution/operators/hash_join.cpp`
- Modify: `tests/unit/phase5_3a_swisstable_hash_join_test.cpp`

**Interfaces:**
- Consumes: `LinearProbingHashTable::PrefetchGroup`, `LinearProbingHashTable::FindSingleHashCandidate`, `RowLayout::HashVectorTupleBatch`, `TupleDataCollection::GatherColumns`, `Vector::ReferenceAndSlice`, `Vector::Reference`
- Produces:
  - Worker-local reusable scratch buffers on `HashJoinProbeLocalState` (`probe_hashes`, `probe_has_null_key`, `valid_probe_rows`, `stage1_probe_rows`, `stage1_head_ids`, `build_gather_ids`, `gather_row_ptrs`, `probe_out_sel`, `key_fmt`, `jsonb_scratch`, `semi_mark_state`, `single_matched_build`) and `build_hashes_` / `build_key_fmt_` on `HashJoinBuildSink`
  - `void HashJoinState::ProbeKeysBatch(...) const`
  - Vectorized `ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`, `HashJoinBuildSink::Consume`, `HashJoinProbeOp::PartitionSpilledProbeBatch`, `HashJoinProbeOp::Drain`, and `SpillPhase::EMIT_UNMATCHED_BUILD`

- [ ] **Step 1: Add unit test `Phase53aTest.VectorizedHashJoinAllTypesPrefetchZeroCopyAndZeroPinning`**

Cover in `tests/unit/phase5_3a_swisstable_hash_join_test.cpp`:
1. Direct `HashJoinBuildSink` + `HashJoinProbeOp` execution across `INNER`, `LEFT`, `RIGHT`, `FULL` (both `output_build_first` orientations, residual filter, and `HAVE_MORE_OUTPUT` multi-round fan-out > 1024 matches), `SEMI`, `ANTI`, `MARK` (`mark_uncorrelated_equi` 3VL with non-empty build without NULLs + build with only NULLs + NULL probe keys, plus correlated `MARK`), and `SINGLE` (normal match, NULL-padded miss, and `21000` cardinality violation).
2. `null_safe_keys` (`IS NOT DISTINCT FROM` joining `NULL == NULL`), `SQL_NULL` probe payload column safety (output column type preserved without mutation), and strict `HasSharedBuffer() == false` check on upstream `input` chunks after residual `cand_chunk` evaluation and after `output.Reset()`.

- [ ] **Step 2: Implement `ProbeKeysBatch`, `ProjectProbeColumns`, `ProjectProbeColumnsIdentity`, and wire all `HashJoin` paths in `join_operators.hpp` & `hash_join.cpp`**

1. Extend `HashJoinProbeLocalState` and `HashJoinBuildSink` / `HashJoinProbeOp` with reusable batch hash/gather/selection buffers and `static_assert(HashJoinState::kNoNext == TupleDataCollection::kNullRowId)`.
2. Implement `HashJoinState::ProbeKeysBatch`: hoisted NULL-key scan populating `probe_has_null_key` + `valid_probe_rows`, early return if `build_ht.Empty() || valid_probe_rows.empty()`, `HashVectorTupleBatch`, Stage-1 `build_ht.PrefetchGroup` + `FindSingleHashCandidate`, and Stage-2 `__builtin_prefetch(build_tuples->RowPtr(...))` + `EqualCompactRowRangeToVectors`.
3. Implement `ProjectProbeColumns` (type-safe `ReferenceAndSlice`, `SQL_NULL -> SetConstant(Null)`, fallback using `probe_sel.get_index(i)`) and `ProjectProbeColumnsIdentity`, plus RAII `CandChunkRefGuard` releasing `local->cand_chunk` columns and `local->mark_test_vec`.
4. Vectorize `ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch` (exact 3VL `mark_uncorrelated_equi` using `probe_has_null_key`), `ProbeSingleBatch`, `HashJoinBuildSink::Consume`, `PartitionSpilledProbeBatch`, `HashJoinProbeOp::Drain()`, and `SpillPhase::EMIT_UNMATCHED_BUILD` (guarding `build_cols == 0` and `out_row == 0`).

- [ ] **Step 3: Build & verify join, spill, parallel, and portal regression suites pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase53a|Phase52|Phase51|JoinExec|AggJoinSpill|ParallelRuntimeFilter|Subquery|Decorrelation|StreamingPortal|CompactAggJoin" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 4: Commit**

```bash
git add src/execution/operators/join_operators.hpp src/execution/operators/hash_join.cpp tests/unit/phase5_3a_swisstable_hash_join_test.cpp
git commit -m "feat(exec): vectorize HashJoin probe with two-stage prefetch, GatherColumns & zero-copy slicing"
```

---

### Task 4: Integration Suite, Live Wire E2E, Roadmap 5.3a Ledger Sync, Independent `pro` Review & Final Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_3a_integration_test.cpp`)
- Create: `tests/integration/phase5_3a_integration_test.cpp`
- Create: `tests/e2e/test_phase5_3a_hash_join.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (mark **5.3a** `[x] Done` with spec/plan links and check off the two Phase 5.3a Master Capability Checklist items)

- [ ] **Step 1: Write `tests/integration/phase5_3a_integration_test.cpp` and `tests/e2e/test_phase5_3a_hash_join.py`**

Cover multi-batch (`> 3000` rows) SQL scenarios:
1. All 8 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`/`IN`, `ANTI`/`NOT IN` with NULLs, `MARK`/`EXISTS` + 3VL `IN` in `SELECT`, `SINGLE` scalar subquery) over multi-column composite keys (`INT4`, `TEXT`, `NUMERIC`, `FLOAT8` `NaN`/`-0.0`), `IS NOT DISTINCT FROM` null-safe joins, wide `TEXT`/`JSONB`/`ARRAY` probe columns, residual filters, and high duplicate fan-out (`HAVE_MORE_OUTPUT`).
2. Grace-Hash spill under tight `work_mem = 64KB` (including recursive skew splitting and `LEFT`/`FULL` unmatched build draining), verifying bit-exact hash parity between in-memory and spilled runs.
3. Parallel (`max_parallel_workers_per_gather = 4`) vs sequential (`0`) exact parity, streaming portals (`ExecutePortal` / `cur.stream()` + early close), and zero `MemoryManager` leaks (`CurrentBytes() == 0`).

- [ ] **Step 2: Update Roadmap Ledger & run Phase 5.3a suites**

Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` to mark **5.3a** `[x] Done` with spec/plan links and check off the Phase 5.3a Master Capability Checklist items.

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase53a" -j 4 --output-on-failure && ROCKSQL_SERVER_BIN=build/rocksql-server .venv/bin/pytest tests/e2e/test_phase5_3a_hash_join.py -v`
Expected: PASS (0 warnings).

- [ ] **Step 3: Commit integration/E2E suites & roadmap update**

```bash
git add CMakeLists.txt tests/integration/phase5_3a_integration_test.cpp tests/e2e/test_phase5_3a_hash_join.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "test(exec): add Phase 5.3a integration/E2E suites and mark roadmap 5.3a complete"
```

- [ ] **Step 4: Run independent `pro` whole-branch code review (`<plan-base>..HEAD`) and single TDD hardening pass (if findings exist)**

- Dispatch a fresh `pro` `research` reviewer subagent to audit the entire Phase 5.3a diff against the spec, SIMD/SWAR mask parity, tail-mirror wraparound, `MemoryTracker` exactness, bit-exact hashing across all 16 types, `GatherColumns` NULL/offset/oversized safety, `MARK` 3VL, zero upstream buffer pinning (C1), parallel thread-safety, and repository code style (logical blank lines & detailed comments).
- Fix any valid findings in one hardening commit.

- [ ] **Step 5: Run final full verification gate strictly AFTER the final edit**

- `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
- `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
- `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
