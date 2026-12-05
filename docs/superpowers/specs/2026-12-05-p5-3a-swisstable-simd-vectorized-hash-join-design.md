# Phase 5.3a Design: SwissTable 16B SIMD Hash Table & Vectorized `HashJoin` Probe / Prefetching

**Date**: 2026-12-05  
**Phase**: Executor v2 Roadmap — Phase 5.3a (Resolves Bottleneck **E2-a**)  
**Depends On**: Phase 5.1a (streaming `LEFT`/`FULL` `HashJoinProbeOp` + `Drain()`), Phase 5.2a (`UnifiedVectorFormat` + stateful worker-local `ExpressionExecutor`)  
**Status**: Hardened (Builder Check 6/6 Resolved) — Ready for User Approval

---

## 1. Intent & Why

Phases 5.1a–5.2b eliminated streaming `HashJoin` OOM hazards, added RocksDB `MultiGet`/late materialization, and removed per-row interpretation overhead from `ExpressionExecutor`. However, profiling hash-based operators (`HashJoin`, `HashAgg`, `Distinct`, `SetOp`, `RecursiveCTE`) exposes bottleneck **E2-a**:

1. **Scalar byte-by-byte probing in `LinearProbingHashTable`**: `src/execution/hash_table.hpp` inspects `salts_[idx]` one byte per iteration with linear probing (`idx = (idx + 1) & mask_`), leaving 16-way hardware SIMD comparisons unused and suffering from primary clustering under high load factors.
2. **Row-by-row hashing & gather in `TupleDataCollection` / `RowLayout`**: `HashJoinState::ProbeBatch` (plus `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`, and `HashJoinBuildSink::Consume`) invokes `key_layout.HashVectorTuple(..., r)` row-by-row (repeating `switch (TypeId)` / `VectorType` / `std::get_if` per key column per row) and copies build payload columns row-by-row via `WriteCompactRowToChunkAt`.
3. **Cache-miss stalls & redundant probe payload copying in `HashJoin`**:
   - Probing hashes and resolves one row at a time with zero software prefetching, stalling on L3/DRAM misses into `build_ht.salts_`/`slots_` and `build_tuples->RowPtr(head_id)`.
   - `ProbeBatch` / `ProbeSemiAntiBatch` / `ProbeMarkBatch` / `ProbeSingleBatch` deep-copy every probe payload column cell-by-cell (`CopyVectorSpanRowToChunk`) into `output` (and into `cand_chunk`) instead of using zero-copy `Vector::ReferenceAndSlice` / `Vector::Reference`.
   - `ProbeSemiAntiBatch`, `ProbeMarkBatch`, and `ProbeSingleBatch` allocate temporary per-chunk `std::vector<uint64_t> heads(input_count)` and `std::vector<uint8_t>` buffers on every chunk instead of reusing `HashJoinProbeLocalState` buffers.

**Phase 5.3a** resolves **E2-a** across three cohesive pillars:
1. Upgrade `LinearProbingHashTable` in-place to **16-byte tail-mirrored SwissTable SIMD group probing** (ARM64 NEON + x86_64 SSE2 + portable 8B SWAR fallback) with triangular group probing, `PrefetchGroup`, and `FindSingleHashCandidate`.
2. Add bit-exact batch canonical hashing (`RowLayout::HashVectorTupleBatch`) and column-major build-row gathering (`TupleDataCollection::GatherColumns`) in `src/execution/tuple_data_collection.{hpp,cpp}`.
3. Vectorize all four `HashJoinState` probe engines (`ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`) plus `HashJoinBuildSink::Consume` and `HashJoinProbeOp::Drain()` using reusable local buffers, two-stage `__builtin_prefetch`, column-major build gather, and zero-copy probe `ReferenceAndSlice` projection.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **16-Byte SwissTable SIMD `LinearProbingHashTable`** (`src/execution/hash_table.hpp`):
   - Maintain 100% API compatibility (`Find`, `Emplace`, `InsertUnique`, `Reserve`, `NeedsGrow`, `NextGrowthBytes`, `MemoryBytes`, `Reset`, `SetTracker`, `Size`, `Empty`, `Capacity`) so every hash operator (`HashJoin`, `HashAgg`, `Distinct`, `SetOp`, `RecursiveCTE`, `StreamDistinct`, `Window`) accelerates automatically.
   - Implement explicit 16-byte SIMD group matching for **ARM64 NEON** (`<arm_neon.h>`) and **x86_64 SSE2** (`<emmintrin.h>`) plus a **portable 8B SWAR** backend (`SwissGroupPortable`) that is always compiled and unit-tested directly alongside the native SIMD backend so neither path can bit-rot.
   - Use 16-byte tail-mirrored `salts_` (`capacity_ + 16` bytes) + power-of-two triangular group probing (`jump += 16`) with exact `MemoryTracker` accounting (including the 16 mirror bytes).
   - Expose `PrefetchGroup(uint64_t hash)` and `FindSingleHashCandidate(uint64_t hash, uint64_t* out_payload)` for two-stage software prefetching.
2. **Batch Canonical Hashing & Column-Major Gather** (`src/execution/tuple_data_collection.{hpp,cpp}`):
   - Add `RowLayout::HashVectorTupleBatch(...)` producing **bit-for-bit identical** 64-bit SplitMix64 hashes to `RowLayout::HashVectorTuple(...)` across all 16 `TypeId`s (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`, `SQL_NULL`) and all `VectorType`s (`FLAT`, `CONSTANT`, `DICTIONARY`), preserving Grace-Hash spill partition compatibility with `HashCompactRowRange`.
   - Add `TupleDataCollection::GatherColumns(...)` hoisting `TypeId`, `col_offset`, and `dst->GetData<T>()` outside the row loop, supporting an optional `kNullRowId` (`UINT64_MAX`) sentinel for single-pass `probe_outer` NULL-padding.
3. **Vectorized `HashJoin` Probe, Build & Drain** (`src/execution/operators/{join_operators.hpp,hash_join.cpp}`):
   - Unify all 4 probe paths (`ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`) on a shared `ProbeKeysBatch(...)` helper performing:
     - Hoisted NULL-key disqualification scan (`null_safe_keys`-aware)
     - Batch hashing (`HashVectorTupleBatch`) into reusable `local->probe_hashes`
     - **Stage 1**: `__builtin_prefetch` on `build_ht` SwissTable group + `FindSingleHashCandidate` (isolating `salts_`/`slots_` misses from `build_tuples` misses; resolving rare 64-bit hash collisions immediately via `build_ht.Find`)
     - **Stage 2**: `__builtin_prefetch` on `build_tuples->RowPtr(head_id)` + `EqualCompactRowRangeToVectors` verification
   - Replace row-by-row `CopyVectorSpanRowToChunk` on probe payload columns with zero-copy `ProjectProbeColumns` (`Vector::ReferenceAndSlice` / `Vector::Reference` when `src.type() == dst.type()`, `SetConstant(Null)` for `SQL_NULL` mismatch, fallback copy otherwise), strictly preserving zero cross-chunk upstream buffer pinning on `local->cand_chunk` and `active_key_vecs_`.
   - Replace row-by-row `WriteCompactRowToChunkAt` in `ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`, and `HashJoinProbeOp::Drain()` with `build_tuples->GatherColumns(...)`.
   - Reuse `HashVectorTupleBatch` in `HashJoinBuildSink::Consume` (and `PartitionSpilledProbeBatch`) to eliminate per-row hashing overhead on the build and spilled-probe paths as well.

### Non-Goals
- Batch `HashAgg` (`update_batch` / arena group states) and Prefix-Encoded Radix `Sort` (Phase 5.3b).
- Native `GlobalState`/`LocalState` parallel interfaces or Radix-Partitioned Parallel Sinks (Phase 5.4a / 5.4b).
- Deletion / tombstone support in `LinearProbingHashTable` (RockSQL hash tables are strictly append-only until `Reset()`).
- AVX2 32-byte control groups (16-byte groups align cleanly across ARM64 NEON and x86_64 SSE2 with identical 16-byte tail mirroring and zero AVX2 frequency throttling).

### Anti-Goals
- **Hash divergence**: Any discrepancy between `HashVectorTupleBatch` and `HashVectorTuple` / `HashCompactRowRange`, which would silently break Grace-Hash spill partition routing (`PartitionOfHash`) and `CombineBuildStates`!
- **Cross-chunk upstream buffer pinning (Critical Invariant C1)**: Leaving `local->cand_chunk` or `active_key_vecs_` holding shared `VectorBuffer` references into upstream `input` chunks across `Execute()` calls or error returns.
- **Data races in parallel probe**: Mutating any shared `HashJoinState` field during `ProbeBatch` (only `build_matched[b_idx]` relaxed read-before-write atomic writes are allowed; all scratch buffers MUST live in worker-local `HashJoinProbeLocalState`).
- **Untested fallback backend**: Shipping a portable SWAR path that is never compiled or tested on Apple Silicon development hosts.

---

## 3. Approaches Considered

### SIMD Strategy for `LinearProbingHashTable`
- **Option A (Chosen)**: **Explicit 16B SIMD (`ARM64 NEON` `<arm_neon.h>` + `x86_64 SSE2` `<emmintrin.h>`) + always-compiled portable 8B SWAR fallback** with 16-byte tail-mirrored `salts_`, triangular group probing, and template-parameterized parity tests verifying both backends produce identical masks and probe results.
- **Option B (Rejected)**: Portable 8B SWAR only. Probes half as many control bytes per step and leaves ARM64 NEON `vceqq_u8` / x86 SSE2 `_mm_movemask_epi8` unused.

### Vectorization Scope for `HashJoin`
- **Option 1 (Chosen)**: **Full E2-a core** — SwissTable 16B SIMD `LinearProbingHashTable`, `RowLayout::HashVectorTupleBatch`, `TupleDataCollection::GatherColumns`, vectorized `ProbeKeysBatch` with two-stage prefetching + zero-copy `ProjectProbeColumns` across **all 8 join types** (`ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`), `HashJoinBuildSink::Consume`, `PartitionSpilledProbeBatch`, and `HashJoinProbeOp::Drain()`.
- **Option 2 (Rejected)**: Only `LinearProbingHashTable` + `ProbeBatch` (`INNER`/`LEFT`/`RIGHT`/`FULL`). Leaves `SEMI`/`ANTI`/`MARK`/`SINGLE` (subquery decorrelation joins) and `HashJoinBuildSink` on row-oriented hashing and deep copies.

---

## 4. Detailed Architecture & Contracts

### 4.1 Module Map

| File | Role |
| :--- | :--- |
| `src/execution/hash_table.hpp` | Upgrade `LinearProbingHashTable` to 16-byte tail-mirrored SwissTable SIMD group probing (ARM64 NEON + x86_64 SSE2 + portable SWAR `SwissGroupPortable`), triangular group probing, `PrefetchGroup`, and `FindSingleHashCandidate`. |
| `src/execution/tuple_data_collection.hpp` / `.cpp` | Add `RowLayout::HashVectorTupleBatch(...)` (bit-exact with `HashVectorTuple`) and `TupleDataCollection::GatherColumns(...)` (column-major build gather supporting `kNullRowId` sentinel). |
| `src/execution/operators/join_operators.hpp` | Add reusable probe scratch buffers (`probe_hashes`, `valid_probe_rows`, `stage1_probe_rows`, `stage1_head_ids`, `probe_out_sel`, `build_gather_ids`, `key_fmt`, `jsonb_scratch`, `semi_mark_state`, `single_matched_build`) to `HashJoinProbeLocalState`, reusable build hash scratch to `HashJoinBuildSink`, and `ProbeKeysBatch` declaration on `HashJoinState`. |
| `src/execution/operators/hash_join.cpp` | Implement `ProbeKeysBatch` (two-stage prefetch), `ProjectProbeColumns` (zero-copy `ReferenceAndSlice` with RAII `CandChunkRefGuard`), and wire all 4 probe methods, `HashJoinBuildSink::Consume`, `PartitionSpilledProbeBatch`, and `HashJoinProbeOp::Drain()`. |
| `tests/unit/phase5_3a_swisstable_hash_join_test.cpp` (new) | Unit tests for SwissTable SIMD vs SWAR parity, tail-mirror wraparound, 64-bit hash collision handling (`FindSingleHashCandidate`), `MemoryTracker` exactness, `HashVectorTupleBatch` bit-exactness across all 16 types & layouts, `GatherColumns` parity, and vectorized `HashJoin` probe/prefetch/zero-pinning invariants. |
| `tests/integration/phase5_3a_integration_test.cpp` (new) | Multi-batch embedded SQL integration suite across all 8 join types, composite/wide/nullable/null-safe keys, residual filters, high fan-out (`HAVE_MORE_OUTPUT`), Grace-Hash spill + recursive skew splitting, parallel (`DOP=4`) vs sequential (`DOP=0`) parity, streaming portals, and zero `MemoryManager` leaks. |
| `tests/e2e/test_phase5_3a_hash_join.py` (new) | Live PostgreSQL v3 wire E2E suite exercising multi-batch joins, residual predicates, `SEMI`/`ANTI`/`MARK`/`SINGLE`, spill under tight `work_mem`, parallel parity, and `cur.stream()`. |
| `CMakeLists.txt` | Register `tests/unit/phase5_3a_swisstable_hash_join_test.cpp` in `rocksql_unit_tests` and `tests/integration/phase5_3a_integration_test.cpp` in `rocksql_integration_tests`. |

---

### 4.2 Pillar 1: 16-Byte SwissTable SIMD `LinearProbingHashTable` (`src/execution/hash_table.hpp`)

#### 4.2.1 Memory Layout & Tail-Mirroring Invariant
- `static constexpr size_t kGroupWidth = 16;`
- `static constexpr size_t kInitialCapacity = 64;` (power of two, strictly `>= kGroupWidth`).
- Control byte values:
  - `kEmpty = 0x00`: unoccupied bucket; terminates probe sequence.
  - `MakeSalt(hash) = static_cast<uint8_t>((hash >> 57) | 0x80U)`: occupied bucket with 7-bit fingerprint in `[0x80, 0xFF]` (always non-zero).
- **Control array**: `salts_` is allocated with size `capacity_ + kGroupWidth` (all zero-initialized on `Rehash`).
- **Mirror write invariant (`SetSalt(size_t idx, uint8_t salt)`)**:
  ```cpp
  salts_[idx] = salt;
  if (idx < kGroupWidth) {
    salts_[idx + capacity_] = salt;
  }
  ```
  Because every slot `0 .. 15` is mirrored at `capacity_ .. capacity_ + 15`, any 16-byte unaligned load at `&salts_[group_pos]` for `group_pos in [0, capacity_)` reads the exact circular wrap-around sequence `salts_[(group_pos + lane) & mask_]` for `lane = 0 .. 15` with zero branch overhead.
- **Exact `MemoryTracker` byte accounting**:
  ```cpp
  const uint64_t bytes =
      static_cast<uint64_t>(cap + kGroupWidth) * sizeof(uint8_t) +
      static_cast<uint64_t>(cap) * sizeof(Slot);
  ```
  Used consistently in both `NextGrowthBytes()` and `Rehash(new_capacity)`.

#### 4.2.2 Group Matching Backends (`SwissGroupSimd` & `SwissGroupPortable`)

Both backends expose an identical lightweight bitmask iterator (`BitMask`) so probe logic is written once and tested against both:

1. **ARM64 Little-Endian NEON** (`#if (defined(__aarch64__) || defined(_M_ARM64)) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)`):
   - `uint8x16_t ctrl = vld1q_u8(ctrl_ptr);`
   - `MatchSalt(h2)`: `vceqq_u8(ctrl, vdupq_n_u8(h2))` -> `vshrn_n_u16(vreinterpretq_u16_u8(cmp), 4)` -> `vget_lane_u64(..., 0) & 0x1111111111111111ULL`.
   - `MatchEmpty()`: `vceqq_u8(ctrl, vdupq_n_u8(0))` -> same 3-instruction nibble-narrowing extraction.
   - Each matching lane `k in [0..15]` has exactly 1 bit set at bit position `4 * k`, so `lane = static_cast<size_t>(__builtin_ctzll(mask) >> 2)` and `mask &= (mask - 1)` iterates matching lanes in 1 cycle per hit!
2. **x86_64 SSE2** (`#elif defined(__SSE2__)`):
   - `__m128i ctrl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_ptr));`
   - `MatchSalt(h2)`: `static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, _mm_set1_epi8(static_cast<char>(h2)))))`.
   - `MatchEmpty()`: `static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, _mm_setzero_si128())))`.
   - Each matching lane `k in [0..15]` has 1 bit set at bit position `k`, so `lane = static_cast<size_t>(__builtin_ctz(mask))` and `mask &= (mask - 1)`.
3. **Portable 8B SWAR (`SwissGroupPortable` — always compiled!)**:
   - Loads `uint64_t lo, hi` via `std::memcpy` from `ctrl_ptr` and `ctrl_ptr + 8` (100% strict-aliasing and unaligned-access safe; on big-endian falls back to a clean 16-byte scalar loop).
   - **Borrow-free exact zero-byte detector (Builder Check Resolution #1)**:
     ```cpp
     constexpr uint64_t HasZeroByteExact(uint64_t x) noexcept {
       const uint64_t t = (x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL;
       return ~(t | x) & 0x8080808080808080ULL;
     }
     ```
     (Crucial: classic `((x - 0x01...) & ~x & 0x80...)` borrows across adjacent bytes whenever lane `i` is `0x00` and lane `i+1` is `0x01`, causing false-positive lanes on `(b, b ^ 1)` salt pairs; `HasZeroByteExact` has zero inter-byte carry/borrow and matches NEON/SSE2 bit-for-bit across all 16 lanes.)
   - `MatchByteWord(w, b) = HasZeroByteExact(w ^ (0x0101010101010101ULL * b))`.
   - `BitMask` iterates `lo_mask` (`__builtin_ctzll(lo) >> 3`) then `hi_mask` (`8 + (__builtin_ctzll(hi) >> 3)`) directly, with zero multiplier-based bit-packing edge cases.
   - **Template Policy Wiring (Builder Check Resolution #6)**: Implement `template <typename GroupPolicy = SwissGroupDefault> class BasicLinearProbingHashTable` with `using LinearProbingHashTable = BasicLinearProbingHashTable<>;` (zero forward declarations exist in `src/` or `tests/`) so unit tests directly instantiate both `BasicLinearProbingHashTable<SwissGroupNative>` and `BasicLinearProbingHashTable<SwissGroupPortable>`.
   - **Invariant**: For any 16-byte control window and any target byte `b`, `SwissGroupNative` and `SwissGroupPortable` return the exact same ordered sequence of matching lanes `[0..15]`.

#### 4.2.3 Triangular Group Probing & Two-Stage Lookup API

- **Probe Sequence**:
  ```cpp
  size_t group_pos = static_cast<size_t>(hash) & mask_;
  size_t jump = 0;
  for (;;) {
    // Probe 16 slots starting at `group_pos` via SIMD `MatchSalt` & `MatchEmpty`
    // Every slot access masks `const size_t slot_idx = (group_pos + lane) & mask_;`
    // ...
    if (empty_mask != 0) {
      // First empty slot terminates the probe sequence!
      ...
    }
    jump += kGroupWidth;
    group_pos = (group_pos + jump) & mask_;
  }
  ```
  - **Termination Guarantee**: Since `capacity_ = 2^m >= 64` and `kGroupWidth = 16`, the triangular increments `jump = 16, 32, 48, ...` visit every residue class `group_pos_0 + 16 * T_k mod 2^m` (`2^(m-4)` pairwise-disjoint 16-slot groups covering all `capacity_` buckets exactly once). Because max load factor is `<= 0.70`, at least 30% of slots are `kEmpty`, guaranteeing termination well before a full cycle.
  - **Insertion (`Emplace`, `InsertUnique`, `Rehash`)**: Inserts into the FIRST empty slot `(group_pos + first_empty_lane) & mask_` of the first group where `empty_mask != 0` (after checking all `MatchSalt` hits in that group for `Emplace`), maintaining the exact invariant that no key's probe sequence can pass over an empty slot!
  - **`Rehash(new_capacity)` Invariant (Builder Check Resolution #6)**: Iterates strictly `i = 0 .. capacity_ - 1` (never into the tail mirror `[capacity_ .. capacity_ + 15]`) and updates `new_salts` via `SetSalt` *during* rehash insertion so wrap-around mirror bytes stay consistent while populating `new_salts`.
- **New Public Hooks on `LinearProbingHashTable`**:
  - `enum class HashLookupHint : uint8_t { MISS = 0, SINGLE_CANDIDATE = 1, MULTI_CANDIDATE = 2 };`
  - `void PrefetchGroup(uint64_t hash) const noexcept`:
    ```cpp
    if (capacity_ == 0) {
      return;
    }
    const size_t pos = static_cast<size_t>(hash) & mask_;
    __builtin_prefetch(salts_.data() + pos, /*rw=*/0, /*locality=*/1);
    __builtin_prefetch(slots_.data() + pos, /*rw=*/0, /*locality=*/1);
    ```
  - `HashLookupHint FindSingleHashCandidate(uint64_t hash, uint64_t* out_payload) const noexcept`:
    - Guards `if (capacity_ == 0) { return HashLookupHint::MISS; }` upfront.
    - Walks the triangular SwissTable probe chain inspecting ONLY `salts_` and `slots_` (zero `TupleDataCollection` accesses!).
    - Tracks `size_t hits = 0`: on every lane where `salt == target_salt && slots_[slot_idx].hash == hash`, if `hits == 0` stores `*out_payload = slots_[slot_idx].payload` and increments `hits`; if `hits >= 1` immediately returns `HashLookupHint::MULTI_CANDIDATE`!
    - When `empty_mask != 0`, returns `(hits == 1) ? SINGLE_CANDIDATE : MISS`.
    - **Correctness**: Because `SINGLE_CANDIDATE` is returned ONLY after scanning up to the terminating `kEmpty` slot and confirming NO other slot in the probe chain matches the 64-bit `hash`, a subsequent key-equality failure on `*out_payload` is a **guaranteed miss** (zero missed matches, zero false positives!).

---

### 4.3 Pillar 2: Batch Canonical Hashing & Column-Major Build Gather (`tuple_data_collection.{hpp,cpp}`)

#### 4.3.1 `RowLayout::HashVectorTupleBatch`
```cpp
void HashVectorTupleBatch(std::span<const Vector> vecs, size_t count,
                          uint64_t seed, uint64_t* out_hashes,
                          std::string* jsonb_scratch = nullptr,
                          UnifiedVectorFormat* fmt_scratch = nullptr) const;
```
- **Contract (Builder Check Resolution #5)**:
  - Early-returns immediately when `count == 0`. Asserts `vecs.size() <= types_.size()` and `out_hashes != nullptr`.
  - Initializes `out_hashes[0 .. count)` to `SplitMix64(seed ^ kHashInitConstant)`.
  - Iterates **column-major** (`col = 0 .. vecs.size() - 1`):
    - If `types_[col].id == TypeId::SQL_NULL || vecs[col].type().id == TypeId::SQL_NULL || (vecs[col].vector_type() == VectorType::CONSTANT && vecs[col].IsNull(0))`: mixes `MixNull(&out_hashes[r], col)` across `[0..count)` in a tight branchless loop!
    - Otherwise unpacks `vecs[col].ToUnifiedFormat(count, &fmt)` once per column (using caller-supplied `fmt_scratch` if non-null, else a stack-local `UnifiedVectorFormat`), hoists `switch (types_[col].id)` outside the row loop, and mixes **`MixU64(&h, kNonNullMixTag)` BEFORE every non-NULL column payload** identically to `HashVectorTuple` and `HashCompactRowRange`:
      - `INT4` / `DATE`: zero-extends via `static_cast<uint64_t>(static_cast<uint32_t>(val))` (NEVER sign-extended!).
      - `BOOLEAN`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC`, `INTERVAL`, `UUID`, `TEXT`, `BYTEA`: specializes `FLAT && all_valid` tight loops calling the exact same `MixU64`/`MixFloat8`/`MixInt128`/`MixInterval`/`MixUuid`/`MixBytes` primitives.
      - `JSONB`: mixes via `MixJsonb` with `jsonb_scratch`.
      - `ARRAY` / `STRUCT`: uses logical row index `r` for `vecs[col].GetValue(r)` with `MixCompositeValue`.
  - Finalizes `for (size_t r = 0; r < count; ++r) { out_hashes[r] = SplitMix64(out_hashes[r] ^ seed); }`.
  - **Bit-exactness**: Produces bit-for-bit identical hashes to `HashVectorTuple` and `HashCompactRowRange`, preserving 100% compatibility with Grace-Hash spill partitioning and `CombineBuildStates`.

#### 4.3.2 `TupleDataCollection::GatherColumns`
```cpp
static constexpr uint64_t kNullRowId = UINT64_MAX;

void GatherColumns(std::span<const uint64_t> row_ids, size_t src_col_offset,
                   size_t col_count, DataChunk* dst, size_t dst_row_offset,
                   size_t dst_col_offset,
                   std::vector<const uint8_t*>* ptr_scratch = nullptr) const;
```
- **Contract (Builder Check Resolution #2)**:
  - Early-returns immediately if `row_ids.empty() || col_count == 0` (avoiding `RowPtr` work when `build_cols == 0`).
  - Writes `n = row_ids.size()` rows into `dst->data(dst_col_offset .. +col_count)` at logical rows `[dst_row_offset .. dst_row_offset + n)`.
  - Step 1 (Pointer resolution): Resolves `row_ptrs[i] = (row_ids[i] == kNullRowId) ? nullptr : RowPtr(row_ids[i])` once into `ptr_scratch` if non-null, into a stack array `const uint8_t* stack_ptrs[kStandardVectorSize]` if `ptr_scratch == nullptr && n <= kStandardVectorSize`, or into a local `std::vector<const uint8_t*>` if `ptr_scratch == nullptr && n > kStandardVectorSize` (preventing stack overflow on oversized batches!).
  - Step 2 (Column-major hoisted gather): For each `c = 0 .. col_count - 1`:
    - `src_col = src_col_offset + c`, `dst_vec = dst->data(dst_col_offset + c)`.
    - Asserts `dst_vec.vector_type() == VectorType::FLAT`, calls `dst_vec.EnsureCapacity(dst_row_offset + n)` **BEFORE** fetching raw payload pointers or `ValidityMask&`.
    - Hoists `tid = layout_.types()[src_col].id`, `byte_off = layout_.column_offset(src_col)`, `null_byte = src_col >> 3`, `null_mask = 1U << (src_col & 7U)`, and `ValidityMask& dst_val = dst_vec.validity()`.
    - **NULL-first guard in EVERY branch (fixed, varlen, `ARRAY`/`STRUCT`, `SQL_NULL`)**: Check `if (row == nullptr || (row[null_byte] & null_mask) != 0) { dst_val.SetInvalid(dst_row_offset + i); continue; }` **strictly BEFORE** forming `row + byte_off` or calling `WriteCompactCellToVector`.
    - For every non-NULL row written directly via `GetData<T>()`, call `dst_val.SetValid(dst_row_offset + i)` (O(1) no-op when `all_valid_`, essential when `dst_row_offset > 0` follows an earlier NULL-bearing gather).
    - Fixed-width types (`BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC`, `INTERVAL`, `UUID`): copy via `std::memcpy(&dst_data[i], row + byte_off, sizeof(T))`.
    - Varlen types (`TEXT`, `BYTEA`, `JSONB`): read `CompactStringSlot::ReadView(row + byte_off)` and write `dst_data[i] = dst_vec.AddString(sv)`.
    - Composite / `SQL_NULL`: delegate non-NULL `ARRAY`/`STRUCT` rows to `WriteCompactCellToVector` and mark `SQL_NULL` slots invalid.

---

### 4.4 Pillar 3: Vectorized `HashJoin` Probe, Prefetching & Zero-Copy Projection (`hash_join.cpp` & `join_operators.hpp`)

#### 4.4.1 `HashJoinProbeLocalState` Reusable Scratch Buffers
Extend `HashJoinProbeLocalState` (worker-local, zero shared mutation across parallel workers!) with:
- `std::vector<uint64_t> probe_hashes;`
- `std::vector<uint8_t> probe_has_null_key;` (populated by `ProbeKeysBatch` Step 1 so `ProbeMarkBatch`'s `mark_uncorrelated_equi` preserves exact 3VL `NULL` vs `FALSE`!)
- `std::vector<uint32_t> valid_probe_rows;`
- `std::vector<uint32_t> stage1_probe_rows;`
- `std::vector<uint64_t> stage1_head_ids;`
- `std::vector<uint64_t> build_gather_ids;`
- `std::vector<const uint8_t*> gather_row_ptrs;`
- `SelectionVector probe_out_sel;`
- `UnifiedVectorFormat key_fmt;`
- `std::string jsonb_scratch;`
- `std::vector<uint8_t> semi_mark_state;`
- `std::vector<uint64_t> single_matched_build;`

All per-chunk `std::vector` allocations in `ProbeSemiAntiBatch`, `ProbeMarkBatch`, and `ProbeSingleBatch` (`heads`, `matched`, `mark_state`, `matched_build`, `match_count`) are eliminated and replaced by these persistent worker-local buffers. Enforce `static_assert(HashJoinState::kNoNext == TupleDataCollection::kNullRowId);` so `single_matched_build` passes directly to `GatherColumns`.

#### 4.4.2 Shared Two-Stage Prefetch Probe Engine: `HashJoinState::ProbeKeysBatch`
```cpp
void ProbeKeysBatch(std::span<const Vector> key_vecs, size_t input_count,
                    uint64_t hash_seed, HashJoinProbeLocalState* local) const;
```
Populates `local->probe_heads[0 .. input_count)` (`head_id` or `kNoNext`) AND `local->probe_has_null_key[0 .. input_count)` (`1` if row has a disqualified NULL key, `0` otherwise):
1. `local->probe_heads.assign(input_count, kNoNext);`
2. `local->probe_has_null_key.assign(input_count, 0);`
3. **Step 1 — Hoisted NULL-key disqualification scan (Builder Check Resolution #3)**:
   - Unpack each non-null-safe key column (`i >= null_safe_keys.size() || !null_safe_keys[i]`) via `ToUnifiedFormat(input_count, &local->key_fmt)`.
   - If any non-null-safe key column is `TypeId::SQL_NULL` or `(CONSTANT && IsNull(0))`: set `local->probe_has_null_key.assign(input_count, 1); local->valid_probe_rows.clear(); return;` (0 valid probe rows, skipping hashing completely!).
   - Otherwise, for any non-null-safe key column with `!local->key_fmt.all_valid`, mark `local->probe_has_null_key[r] = 1` wherever `!local->key_fmt.IsValid(local->key_fmt.get_index(r))`.
   - Build `local->valid_probe_rows` with all `r in [0 .. input_count)` where `local->probe_has_null_key[r] == 0`.
   - If `build_ht.Empty() || local->valid_probe_rows.empty()` -> return immediately (skipping `HashVectorTupleBatch` completely while `probe_has_null_key` is already accurate for `ProbeMarkBatch`!).
4. **Step 2 — Batch Canonical Hashing**:
   - Resize `local->probe_hashes` to `input_count` and call `key_layout.HashVectorTupleBatch(key_vecs, input_count, hash_seed, local->probe_hashes.data(), &local->jsonb_scratch, &local->key_fmt)`.
5. **Step 3 — Stage 1 (Prefetch SwissTable Group -> Collect Candidate Heads)**:
   - `constexpr size_t kHtPrefetchDist = 16;`
   - `local->stage1_probe_rows.clear(); local->stage1_head_ids.clear();`
   - For `i = 0 .. valid_count - 1`:
     - If `i + kHtPrefetchDist < valid_count`: `build_ht.PrefetchGroup(probe_hashes[valid_probe_rows[i + kHtPrefetchDist]]);`
     - `const uint32_t p_row = valid_probe_rows[i];`
     - `const uint64_t h = probe_hashes[p_row];`
     - `uint64_t bucket_idx = 0;`
     - `const auto hint = build_ht.FindSingleHashCandidate(h, &bucket_idx);`
     - If `hint == SINGLE_CANDIDATE`:
       - `const uint64_t head_id = key_buckets[static_cast<size_t>(bucket_idx)].head;`
       - `local->stage1_probe_rows.push_back(p_row);`
       - `local->stage1_head_ids.push_back(head_id);`
     - Else if `hint == MULTI_CANDIDATE` (rare 64-bit hash collision):
       - Resolve directly via `build_ht.Find(h, [&](uint64_t b_idx) { ... })` and store `local->probe_heads[p_row]` if matched.
6. **Step 4 — Stage 2 (Prefetch `TupleDataCollection` Build Rows -> Verify Key Equality)**:
   - `constexpr size_t kRowPrefetchDist = 16;`
   - For `j = 0 .. stage1_count - 1`:
     - If `j + kRowPrefetchDist < stage1_count`: `__builtin_prefetch(build_tuples->RowPtr(stage1_head_ids[j + kRowPrefetchDist]), 0, 1);`
     - `const uint32_t p_row = stage1_probe_rows[j];`
     - `const uint64_t head_id = stage1_head_ids[j];`
     - If `build_layout.EqualCompactRowRangeToVectors(build_tuples->RowPtr(head_id), 0, key_vecs, p_row)`:
       - `local->probe_heads[p_row] = head_id;`

- **`ProbeMarkBatch` (`mark_uncorrelated_equi`) Exact 3VL Contract (Builder Check Resolution #3)**:
  - If `total_build_rows == 0`: project probe columns via `ProjectProbeColumnsIdentity`, set `mark_out.SetConstant(Value::MakeBool(false))`, return.
  - Else if `build_ht.Empty()`: (all build rows had disqualified NULL keys, so `build_has_null_key == true` and every probe row — NULL or non-NULL — evaluates to SQL `NULL`) project probe columns via `ProjectProbeColumnsIdentity`, set `mark_out.SetConstant(Value::Null(LogicalType{TypeId::BOOLEAN}))`, return.
  - Else: call `ProbeKeysBatch(...)`, project probe columns via `ProjectProbeColumnsIdentity`, and for each `r in [0 .. input_count)`:
    - If `local->probe_has_null_key[r] != 0`: `mark_out.SetNull(r)`
    - Else if `local->probe_heads[r] != kNoNext`: `mark_out.SetBool(r, true)`
    - Else if `build_has_null_key`: `mark_out.SetNull(r)`
    - Else: `mark_out.SetBool(r, false)`.

#### 4.4.3 Zero-Copy Probe Column Projection (`ProjectProbeColumns` / `ProjectProbeColumnsIdentity`) & Buffer Lifetime Safety (C1)
```cpp
void ProjectProbeColumns(std::span<const Vector> probe_payload_vecs,
                         const SelectionVector& probe_sel, size_t out_count,
                         DataChunk* output, size_t probe_offset);

void ProjectProbeColumnsIdentity(std::span<const Vector> probe_payload_vecs,
                                 size_t input_count, DataChunk* output,
                                 size_t probe_offset);
```
- **Type-Safe Zero-Copy Guards (Builder Check Resolution #4)**:
  - When `out_count == 0`, returns immediately.
  - In `ProjectProbeColumns`, for each column `c = 0 .. probe_payload_vecs.size() - 1`:
    - `const Vector& src = probe_payload_vecs[c];`
    - `Vector& dst = output->data(probe_offset + c);`
    - If `src.type() == dst.type()`: `dst.ReferenceAndSlice(src, probe_sel, out_count);` (zero-copy for `FLAT`, `CONSTANT`, AND `DICTIONARY`, including wide `TEXT`/`JSONB`/`BYTEA`/`ARRAY`/`STRUCT`!).
    - Else if `src.type().id == TypeId::SQL_NULL`: `dst.SetConstant(Value::Null(dst.type()));`
    - Else: fallback cell copy using `probe_sel.get_index(i)` (safe even for empty identity `SelectionVector`!).
  - In `ProjectProbeColumnsIdentity` (used by `ProbeMarkBatch` and `ProbeSingleBatch` where rows `[0..input_count)` emit 1:1 in exact order):
    - Applies the exact same `src.type() == dst.type()` (`dst.Reference(src)`) / `SQL_NULL` (`dst.SetConstant(Value::Null(dst.type()))`) / fallback copy guard so `output->data(c).type()` is NEVER mutated!
- **Strict Lifetime & Zero-Pinning Guarantee (C1)**:
  - **Direct `output` chunk**: `output->data(probe_offset + c)` shares `src`'s `std::shared_ptr<VectorBuffer>`. Downstream operators consume `output` synchronously; if `input` or `spilled_probe_chunk` is later `Reset()` while `output` is still retained (e.g. `CollectProbeOperatorChunks`), `Vector::Reset()` checks `HasSharedBuffer()` and detaches via CoW automatically.
  - **Internal `local->cand_chunk` & `local->mark_test_vec` (residual-filter / MARK path — Builder Check Resolution #6)**: Protected by an RAII `CandChunkRefGuard` calling `v.ReleaseSharedRef()` on every column of `local->cand_chunk` AND `local->mark_test_vec.ReleaseSharedRef()` before returning from `ProbeBatch` / `ProbeSemiAntiBatch` / `ProbeMarkBatch` / `ProbeSingleBatch` (including error/cancellation returns!). Thus `HashJoinProbeLocalState` NEVER retains shared references into upstream `input` chunks across batches!
  - **Residual-filter `output` projection (`ProbeBatch`)**:
    - For surviving candidate rows `k in [0 .. matched_count)` plus unmatched `probe_outer` rows (`finished_cand_probes` with `probe_matched[p] == 0` and `direct_unmatched_probes`):
      - Collect `(build_gather_ids, probe_out_sel)` directly (using `TupleDataCollection::kNullRowId` for unmatched `probe_outer` rows!).
      - Gather build columns via `build_tuples->GatherColumns(local->build_gather_ids, k, build_cols, output, 0, build_offset, &local->gather_row_ptrs)`.
      - Project probe columns directly from `probe_payload_vecs` via `ProjectProbeColumns(probe_payload_vecs, local->probe_out_sel, out_row, output, probe_offset)` — zero copy from `cand_chunk` AND zero dependency on `cand_chunk` once `CandChunkRefGuard` releases it!
  - **Build & Spilled-Probe Hashing**:
    - `HashJoinBuildSink::Consume` and `HashJoinProbeOp::PartitionSpilledProbeBatch` batch-hash incoming chunks via `key_layout.HashVectorTupleBatch(...)` into a reusable `std::vector<uint64_t> build_hashes_` / `probe_hashes_` buffer before the build-insertion / partition-spill loop!
  - **In-Memory & Spilled Unmatched Build `Drain()` (Builder Check Resolution #6)**:
    - In `HashJoinProbeOp::Drain()` and `SpillPhase::EMIT_UNMATCHED_BUILD`: collect up to `kStandardVectorSize` unmatched `b_idx` into `build_gather_ids`; let `out_row = build_gather_ids.size()`. Only when `out_row > 0`: if `build_cols > 0`, call `build_tuples->GatherColumns(...)`; if `probe_cols > 0`, NULL-pad probe columns via `output->data(probe_offset + c).SetConstant(Value::Null(output->data(probe_offset + c).type()))` in O(1) per column!

---

## 5. Correctness, Safety & Performance Verification Plan

1. **Unit Tests (`tests/unit/phase5_3a_swisstable_hash_join_test.cpp`)**:
   - **SwissTable SIMD vs Portable SWAR Parity**:
     - Exhaustive mask equivalence tests across all 16 lane positions, wrap-around tail-mirror slots (`idx in [0..15]` and `[cap-15..cap-1]`), full group saturation, multiple rehashes (`64 -> 128 -> ... -> 65536`), `Reserve()`, `NextGrowthBytes()` / `MemoryBytes()` exact `MemoryTracker` balance (zero leak after `Reset()`).
     - Forced 64-bit hash collisions (`hash = 0xDEADBEEF` for 20 distinct payloads) testing `Find`, `Emplace`, `InsertUnique`, and `FindSingleHashCandidate` (`MISS`, `SINGLE_CANDIDATE`, `MULTI_CANDIDATE`).
   - **`HashVectorTupleBatch` Bit-Exactness**:
     - Row-for-row bit-exact comparison (`batch_hash[r] == HashVectorTuple(vecs, r, seed)`) across all 16 `TypeId`s (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8` with `-0.0`/`+0.0`/`NaN`/`±Inf`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL` canonical equality `'1 mon' == '30 days'`, `UUID`, `TEXT` with embedded `\0`, `BYTEA`, `JSONB` `'1' == '1.0'`, `ARRAY`, `STRUCT`, `SQL_NULL`), single & multi-column keys, `FLAT` (valid & nullable), `CONSTANT` (valid & NULL), `DICTIONARY` (sliced), oversized `1500`-row chunks, and multiple `seed` values.
   - **`TupleDataCollection::GatherColumns` Parity**:
     - Exact parity against `WriteCompactRowToChunkAt` across all scalar + varlen + composite types, random out-of-order `row_ids`, and mixed `kNullRowId` sentinel NULL-padding.
   - **Vectorized `HashJoin` Probe & Zero-Pinning Invariants**:
     - Direct tests of `ProbeBatch` (`INNER`, `LEFT`, `RIGHT`, `FULL`, both `output_build_first` orientations, residual predicate, `HAVE_MORE_OUTPUT` fan-out), `SEMI`/`ANTI` (with & without residual), `MARK` (uncorrelated 3VL + correlated), `SINGLE` (cardinality violation `21000`), and `Drain()`.
     - Strict `HasSharedBuffer() == false` check on upstream `input` chunks after `cand_chunk` residual evaluation and after `output.Reset()`.
2. **Integration Suite (`tests/integration/phase5_3a_integration_test.cpp`)**:
   - Multi-batch (`> 3000` rows) SQL queries covering all 8 join types, composite multi-column keys (including `IS NOT DISTINCT FROM` null-safe keys, `TEXT`, `NUMERIC`, `FLOAT8` `NaN`/`-0.0`), wide `TEXT`/`JSONB`/`ARRAY` probe columns (verifying zero-copy `ReferenceAndSlice` CoW safety with downstream `Projection`/`Filter`/`Sort`/`HashAgg`), high duplicate fan-out, residual filters, Grace-Hash spill under tight `work_mem = 64KB` + recursive skew splitting, parallel (`DOP=4`) vs sequential (`DOP=0`) parity, streaming portals with early `ClosePortal`, and `db->memory_manager()->CurrentBytes() == 0`.
3. **Live Wire E2E Suite (`tests/e2e/test_phase5_3a_hash_join.py`)**:
   - Live `rocksql-server` PostgreSQL wire tests for multi-batch hash joins (`INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`), residual filters, tight `work_mem` Grace-Hash spill, parallel vs sequential parity, and `cur.stream()`.
4. **Full Verification Gate**:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`), 100% PASS on `ctest -LE e2e` and `ctest -L e2e`.

---

## 6. Left to the Builder

- Exact internal helper struct naming for `SwissGroupNative` / `SwissGroupPortable` / `BitMask` inside `src/execution/hash_table.hpp`.
- Exact prefetch lookahead constants (`kHtPrefetchDist`, `kRowPrefetchDist`, e.g., `16`) and whether `GatherColumns` uses a stack `const uint8_t* stack_ptrs[kStandardVectorSize]` fast buffer when `ptr_scratch == nullptr`.
- Exact decomposition of column-type loops inside `HashVectorTupleBatch` and `GatherColumns`, provided `-Wall -Wextra -Wpedantic` compiles with **0 warnings**.
