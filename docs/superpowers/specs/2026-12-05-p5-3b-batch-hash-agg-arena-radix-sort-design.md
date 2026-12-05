# Phase 5.3b Design Spec: Batch `HashAgg` (`update_batch` + Arena States), `StreamAgg` Run-Batching & Prefix-Encoded Radix `Sort`

- **Date**: 2026-12-05
- **Roadmap Milestone**: Phase 5.3b (`docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`, Bottleneck **E2-b**)
- **Prerequisites**: Phase 5.2a (`UnifiedVectorFormat` & stateful `ExpressionExecutor`), Phase 5.3a (16B SwissTable SIMD `LinearProbingHashTable`, `RowLayout::HashVectorTupleBatch`, `TupleDataCollection::GatherColumns`)
- **Status**: Builder-Checked (9/9 findings resolved; Pending User Approval)

---

## 1. Intent & Why

Phase 5.3a eliminated per-row probing and projection bottlenecks in `HashJoin` and upgraded `LinearProbingHashTable` to 16B SwissTable SIMD across all hash operators. Two major row-oriented hotspots remain in RockSQL's blocking operators (**Bottleneck E2-b**):

1. **Per-group heap fragmentation & per-row indirect aggregate updates (`HashAgg`, `PhysicalStreamAgg`, `AggregateFunction`)**:
   - `HashAggState` currently calls `::operator new(group_state_bytes, align_val_t)` once per distinct group and `::operator delete` per group on teardown, fragmenting heap caches and stressing the allocator on high-cardinality `GROUP BY` queries.
   - `HashAggSink::Consume()` hashes and looks up each row individually without batch hashing or SwissTable prefetching, then invokes `spec.func->update(...)` per row per aggregate via function pointer (re-unpacking `VectorType`/`std::variant` on every cell).
   - `PhysicalStreamAgg::Execute()` updates each row of a contiguous sorted group one row at a time via `spec.func->update(...)`.
   - `HashAggSink::CombineWorkerSinks()` merges parallel partial groups one aggregate cell at a time via `spec.func->combine(...)`.
2. **Comparison-only `std::stable_sort` with random `RowPtr` indirection (`Sort`, `TopN` fallback)**:
   - Both in-memory `SortSink::Finalize()` and spilled-run `SortSink::FlushInMemoryRun()` run `std::stable_sort` over `uint64_t row_id`s, invoking `RowLayout::CompareRows(tuples.RowPtr(lhs), tuples.RowPtr(rhs), specs)` on every $O(N \log N)$ comparison — performing integer division/modulo for `RowPtr`, chasing random 64 KiB block pointers, and interpreting `switch(TypeId)` per comparison.

Phase 5.3b resolves Bottleneck **E2-b** across three cohesive pillars:
- **Pillar 1**: Optional vectorized `AggregateFunction::update_batch` and `combine_batch` contracts (with automatic scalar fallback) plus hoisted `UnifiedVectorFormat` batch kernels for all 7 core aggregates (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`/`EVERY`, `BOOL_OR`).
- **Pillar 2**: Progressive block-allocated **`AggStateArena`** in `HashAggState` (eliminating per-group `::operator new`), batch-hashed/prefetched/column-major `HashAggSink::Consume`, `combine_batch` parallel `CombineWorkerSinks`, batch-hashed spilled partition replay in `HashAggSource::LoadNextPartition`, and contiguous run-batched `update_batch` in `PhysicalStreamAgg::Execute`.
- **Pillar 3**: 16-byte PG-exact normalized sort prefixes (`RowLayout::EncodeSortPrefix16`) + stable **MSD 8-bit Radix Sort** (`SortTupleCollection` helper) with zero-dereference `prefix_exact` fast path and automatic `CompareRows` tie-breaking, powering in-memory `Sort`, spilled-run `FlushInMemoryRun`, `TopN` fallback sort, and `GatherColumns` emission in `SortSource::GetData`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Zero per-group `::operator new` in `HashAgg`**: Pack group aggregate state slots into a pointer-stable, strictly aligned, `MemoryTracker`-governed progressive block arena (`AggStateArena`: `4 KiB -> 8 -> 16 -> 32 -> 64 KiB` cap, or `slot_bytes` if larger).
2. **Vectorized batch aggregate kernels with automatic scalar fallback**:
   - Extend `AggregateFunction` with optional `update_batch` and `combine_batch` function pointers (`nullptr` falls back seamlessly to `update` / `combine`).
   - Implement exact PG-semantic `update_batch` and `combine_batch` for `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND` (`EVERY`), and `BOOL_OR` — supporting BOTH grouped scatter mode (`group_states != nullptr`) and single-target register-accumulated mode (`group_states == nullptr`, `single_state != nullptr`) for ungrouped global `HashAgg` and `PhysicalStreamAgg` runs.
   - Preserve 100% SQLSTATE error parity (`22003` integer/float/numeric/interval overflow, exact 256-bit `AVG(NUMERIC)` rounding, `FLOAT8` `NaN`/`±Inf`/`-0.0`, `MIN`/`MAX` PG total ordering, `FILTER (WHERE ...)`, `DISTINCT`, `GROUPING SETS`/`ROLLUP`/`CUBE`, Partition-Freeze spilling, and hot-group partial aggregate flushing).
3. **16-byte Normalized Prefix + Stable MSD Radix Sort**:
   - Encode up to 16 bytes of unsigned-lexicographical PG total-order prefix (`SortKeyEntry { uint8_t prefix[16]; uint64_t row_id; }`), independently respecting `ASC`/`DESC` and `NULLS FIRST`/`NULLS LAST` across all 16 `TypeId`s.
   - Sort via stable MSD 8-bit Radix Sort with leading-constant-byte skipping, small-bucket insertion sort cutoff (`<= 32`), zero-`RowPtr` `prefix_exact` fast path, and exact arrival-order stability matching `std::stable_sort` across both in-memory and multi-run external merge sorts.
   - Upgrade `SortSource::GetData()` in-memory emission to use `TupleDataCollection::GatherColumns`.
4. **Strict Memory Governance & C1 Zero-Pinning**:
   - Every arena block and radix sort buffer is accurately tracked in `MemoryTracker`, yielding `CurrentBytes() == 0` on completion, early `LIMIT`, early `ClosePortal`, cancellation, or error.
   - Zero cross-chunk upstream `VectorBuffer` pinning (`ReleaseSharedRef()` invariants preserved across `HashAggSink`, `PhysicalStreamAgg`, and `SortSink`).

### Non-Goals
- Native `GlobalState`/`LocalState` interfaces and radix-partitioned parallel Finalize (Phase 5.4a / 5.4b).
- Custom `update_batch` kernels for variable-growth aggregates (`string_agg`, `array_agg`, `any_value`) — they keep their exact scalar `update`/`combine` + `dynamic_bytes` tracking and hot-group partial spill paths via automatic fallback.
- Replacing `TopN`'s bounded `O(K)` max-heap (`TopNSink` HEAP mode stays untouched; `TopN` automatically benefits whenever `FALLBACK_SORT` or heap-spill triggers `SortSink`!).

### Anti-Goals
- **No silent precision or overflow regressions**: `SUM(INT8)` / `COUNT` overflow MUST still raise `22003`; `SUM(FLOAT8)` / `AVG(FLOAT8)` MUST still use `CheckedAddFloat8`; `AVG(NUMERIC)` MUST still use 256-bit exact accumulation; `MIN`/`MAX` on `FLOAT8` MUST still treat `NaN` as greatest (`NaN > +Inf`).
- **No fixed 64 KiB initial arena spike**: Allocating 64 KiB on group 1 would cause tight `work_mem = 64KB` spill tests and small-cardinality queries to spill prematurely. Progressive `4 KiB -> 64 KiB` block growth avoids this completely.
- **No unstable sort**: Equal sort keys MUST preserve exact input arrival order (`row_id` ascending) identically to `std::stable_sort` across both in-memory and spilled runs.
- **No compiler warnings**: All targets MUST compile cleanly under `-Wall -Wextra -Wpedantic` with `-std=c++20`.

---

## 3. Architectural Approaches Considered

### Approach A (Selected — User-Approved Option 2 + Native): Unified Single/Scatter `update_batch`, Progressive `AggStateArena`, `StreamAgg` Run-Batching & 16B Prefix MSD Radix Sort
- **Aggregate Batching**: Single `AggStateUpdateBatchFn` supporting both grouped scatter (`group_states != nullptr`) and single-target (`single_state != nullptr`) modes, paired with `AggStateCombineBatchFn`. Used by ungrouped `HashAgg`, grouped `HashAgg`, parallel `CombineWorkerSinks`, and contiguous group runs in `PhysicalStreamAgg` (~40 lines of clean run-slicing).
- **State Storage**: Progressive block-allocated `AggStateArena` (`4 KiB -> 8 -> 16 -> 32 -> 64 KiB` cap) with strict `std::align_val_t` allocation and `MemoryTracker` integration.
- **Sorting**: 24-byte `SortKeyEntry { uint8_t prefix[16]; uint64_t row_id; }` + stable MSD 8-bit Radix Sort with constant-byte skip, `prefix_exact` zero-`RowPtr` fast path, and `CompareRows` bucket tie-breaker.
- **Trade-offs**: Covers all E2-b hotspots plus ordered `PhysicalStreamAgg` with one unified batch contract and zero redundant callbacks; small, bounded code footprint across 7 files.

### Approach B (Rejected): HashAgg-Only Scope (Omitting `PhysicalStreamAgg`)
- Saves ~40 lines in `stream_agg.cpp`, but leaves ordered index-scan `GROUP BY` queries running per-row indirect `spec.func->update` even though the exact single-state `update_batch` kernel is already built for ungrouped `HashAgg`.

### Approach C (Rejected): 8-Byte Sort Prefix + Comparison Sort (`std::stable_sort`)
- Any 8-byte key (`INT8`, `FLOAT8`, `TIMESTAMP`, `TIMESTAMPTZ`) plus its 1-byte NULL tag requires 9 bytes, overflowing an 8-byte prefix and forcing per-comparison `RowPtr` lookups on the most common analytical sort keys while staying $O(N \log N)$ instead of $O(N)$ Radix Sort.

---

## 4. Detailed Component Design

### 4.1 Pillar 1: Vectorized `AggregateFunction` Batch Contracts (`aggregate_function.hpp` & `aggregate_functions.cpp`)

#### 4.1.1 Callback Signatures (`src/function/aggregate_function.hpp`)
Add two optional function pointers (defaulting to `nullptr`) to `AggregateFunction`:
```cpp
// Batch-updates `count` logical rows into aggregate state slot(s) at byte
// offset `state_offset`:
//   - Grouped scatter mode (`group_states != nullptr`): entry `i in [0..count)`
//     updates `group_states[i] + state_offset`.
//   - Single-target mode (`group_states == nullptr`, `single_state != nullptr`):
//     all `count` rows update `single_state + state_offset` (enabling
//     register-accumulated tight loops in ungrouped `HashAgg` and
//     `PhysicalStreamAgg` contiguous group runs).
//
// `input_row_count` is the full logical cardinality of `arg_vecs` so
// `Vector::ToUnifiedFormat(input_row_count, &fmt)` safely covers any sparse
// index in `row_indices[0..count)`. When `row_indices == nullptr`, logical row
// indices are contiguous `[0 .. count)`.
using AggStateUpdateBatchFn = Status (*)(
    const AggregateExecSpec& spec,
    const std::vector<const Vector*>& arg_vecs,
    size_t input_row_count,
    const uint32_t* row_indices,
    size_t count,
    uint8_t* const* group_states,
    uint8_t* single_state,
    size_t state_offset);

// Batch-combines `count` partial aggregate states from
// `src_group_states[i] + state_offset` into `dst_group_states[i] + state_offset`.
using AggStateCombineBatchFn = Status (*)(
    const AggregateExecSpec& spec,
    const uint8_t* const* src_group_states,
    uint8_t* const* dst_group_states,
    size_t count,
    size_t state_offset);
```
- **Invariant**: Whenever `count == 0`, every `update_batch` and `combine_batch` implementation returns `Status::Ok()` immediately without dereferencing `row_indices`, `group_states`, `single_state`, or `arg_vecs` data pointers.
- **Fallback invariant**: Any operator invoking batch updates checks `if (spec.func->update_batch != nullptr)` and otherwise loops over rows invoking `spec.func->update(...)` (identical for `combine_batch` -> `combine`).

#### 4.1.2 Core 7 Batch Kernels (`src/function/aggregate_functions.cpp`)
Each kernel hoists `Vector::ToUnifiedFormat(input_row_count, &fmt)` and `TypeId` dispatch outside the row loop, specializing `row_indices == nullptr` vs `row_indices != nullptr` (via a tiny inline helper `const size_t r = (row_indices != nullptr) ? row_indices[i] : i;`), `fmt.all_valid` fast paths, and single-target vs scatter modes:

1. **`COUNT` (`UpdateCountBatch`, `CombineCountBatch`)**:
   - Guard `if (count == 0) return Status::Ok();` upfront.
   - `spec.is_star == true`:
     - Single-target: checked add (`count > static_cast<size_t>(std::numeric_limits<int64_t>::max())` or `__builtin_add_overflow(st->count, static_cast<int64_t>(count), &st->count)` -> `22003` `"bigint out of range"`) in **O(1)**.
     - Scatter: tight loop incrementing `CountState::count` at `group_states[i] + state_offset` via checked `__builtin_add_overflow(st->count, int64_t{1}, &st->count)` -> `22003`.
   - `spec.is_star == false`:
     - Validate `arg_vecs.size() >= 1 && arg_vecs[0] != nullptr`.
     - If `arg_vecs[0]->type().id == TypeId::SQL_NULL || (arg_vecs[0]->vector_type() == VectorType::CONSTANT && arg_vecs[0]->IsNull(0))`: return `Status::Ok()` in **O(1)**!
     - Unpack `arg_vecs[0]->ToUnifiedFormat(input_row_count, &fmt)`.
     - If `fmt.all_valid`: identical to `COUNT(*)`!
     - Else: count valid entries via `fmt.IsValid(fmt.sel[r])` into local `int64_t delta` (single-target, merged via checked `__builtin_add_overflow`) or per-group `CountState::count` (scatter, checked overflow).
   - `CombineCountBatch`: tight checked-add loop across `i = 0 .. count - 1`.

2. **`SUM` (`UpdateSumBatch`, `CombineSumBatch`)**:
   - Guard `if (count == 0) return Status::Ok();` upfront.
   - Validate `arg_vecs.size() >= 1 && arg_vecs[0] != nullptr && !spec.arg_types.empty()`.
   - Fast O(1) return on `SQL_NULL` or broadcast `CONSTANT` NULL argument vector.
   - **Left-to-Right Non-Associative Overflow & `-0.0` Parity (Builder Check Resolution #1)**:
     In single-target mode, NEVER start from a fresh `0` batch-local accumulator! Initialize register state directly from `*st` (`bool has_val = st->has_value;` and `acc = has_val ? st->... : 0`), assign `acc = v; has_val = true;` on the first valid row when `!has_val` (preserving `-0.0` verbatim on `FLOAT8`!), run checked left-to-right addition on every subsequent valid row, and store `(has_val, acc)` back into `*st` at loop exit. This preserves 100% bit-exact overflow (`22003`) and `-0.0` parity with scalar `UpdateSumState` across chunk boundaries.
   - Unpack `ToUnifiedFormat(input_row_count, &fmt)` once, then hoist `switch (spec.arg_types[0].id)`:
     - **`INT4`**: read `const int32_t* data = fmt.GetData<int32_t>()`, widen to `int64_t`, checked `__builtin_add_overflow` -> `22003` `"bigint out of range"`.
     - **`INT8`**: read `const int64_t* data = fmt.GetData<int64_t>()`, checked `__builtin_add_overflow` -> `22003` `"bigint out of range"`.
     - **`FLOAT8`**: read `const double* data = fmt.GetData<double>()`, accumulate left-to-right via `CheckedAddFloat8` (`22003` `"value out of range: overflow"` if finite + finite becomes non-finite; preserves `-0.0`, `NaN`, and `±Inf` verbatim).
     - **`NUMERIC`**: read `const Int128* data = fmt.GetData<Int128>()`, accumulate left-to-right via `SplitSignedNumeric` + `AddNumericToSumState` (exact 38-digit overflow check).
     - **`INTERVAL`**: read `const PgInterval* data = fmt.GetData<PgInterval>()`, accumulate left-to-right via `datetime_utils::AddIntervals`.
   - `CombineSumBatch`: hoists `switch (spec.return_type.id)` outside `i = 0 .. count - 1`.

3. **`AVG` (`UpdateAvgBatch`, `CombineAvgBatch`)**:
   - Guard `if (count == 0) return Status::Ok();` upfront.
   - Validate argument vector & O(1) return on all-NULL `SQL_NULL`/`CONSTANT` NULL.
   - Unpack `ToUnifiedFormat(input_row_count, &fmt)` once, hoist `switch (spec.arg_types[0].id)`:
     - **`INT4` / `INT8`**: accumulate `Int128` sum + `int64_t` count (`Int128` addition is associative and cannot overflow for `INT4`/`INT8` within `int64_t` count bounds; single-target runs a pure register loop over `Int128 local_sum` + `int64_t local_cnt`, merging into `AvgState` with checked `__builtin_add_overflow(st->count, local_cnt, &st->count)` -> `22003`; scatter checks `__builtin_add_overflow(st->count, int64_t{1}, &st->count)`).
     - **`FLOAT8`**: Initialize register `(has_val, float_sum, cnt)` directly from `*st` (Builder Check Resolution #1), assign first valid value when `!has_val` (preserving `-0.0`), run `CheckedAddFloat8` left-to-right on subsequent values, and check `count` overflow.
     - **`NUMERIC`**: `SplitSignedNumeric` + `AccumulateSigned256` + checked `count` increment.
     - **`INTERVAL`**: Initialize directly from `*st` (`st->count == 0` assigns `iv_sum = v; count = 1;`) and run `datetime_utils::AddIntervals` left-to-right + checked `count` increment.
   - `CombineAvgBatch`: hoists `switch (spec.arg_types[0].id)` outside `i = 0 .. count - 1`, checking `count` overflow identically to `CombineAvgState`.

4. **`MIN` / `MAX` (`UpdateMinMaxBatch<IsMin>`, `CombineMinMaxBatch<IsMin>`)**:
   - Guard `if (count == 0) return Status::Ok();` upfront.
   - Validate argument vector & O(1) return on all-NULL `SQL_NULL`/`CONSTANT` NULL.
   - Unpack `ToUnifiedFormat(input_row_count, &fmt)` once, hoist `switch (arg_vecs[0]->type().id)` (matching `UpdateMinMaxState`, which reads `arg_vecs[0]->GetValue(row_idx)`):
     - **Fixed-width ordered primitives** (`BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC`, `FLOAT8` with PG NaN-is-greatest comparator `CompareFloat8Pg`):
       - **NUMERIC Precision/Scale Safety (Builder Check Resolution #2)**: Always normalize `const LogicalType num_t = NormalizeNumericSpec(arg_vecs[0]->type());` strictly BEFORE calling `Value::MakeNumeric(best, num_t.precision, num_t.scale)` so unparameterized `NUMERIC(0, 0)` never trips `assert(precision >= 1)`.
       - **Single-target fast path**: Scan the entire batch in registers with **zero `Value` allocations**, tracking `bool found` + winning primitive `T best`; after the loop, if `found`, merge the single winning `T` into `MinMaxState::val` (allocating at most ONE `Value` per 1024-row batch!).
       - **Scatter path**: Compare raw `T v` against existing `st->val` (extracting raw `T` directly from `st->val` when `st->val.has_value()`) and ONLY construct/overwrite `Value` when `!st->val.has_value()` or `v` strictly improves the current extremum!
     - **`TEXT` / `BYTEA` (Builder Check Resolution #3)**:
       - Compare via `CompareUnsignedBytes(a, b)` guarding `min_len > 0` before `std::memcmp` (never calling `std::memcmp(nullptr, ..., 0)` on empty `string_view`s), and construct winning `Value` via `std::string(best_sv)` (preserving embedded `\0` bytes).
       - **Single-target fast path**: Scan `const std::string_view* data = fmt.GetData<std::string_view>()` to find the single winning `best_sv`, then merge once into `st->val` (at most ONE `std::string` allocation per batch).
       - **Scatter path**: Compare `std::string_view` directly against `st->val->GetText()`/`GetBytea()` and ONLY allocate a new `Value` on strict improvement.
     - **Other types (`INTERVAL`, `UUID`, `JSONB`, `ARRAY`, `STRUCT`)**:
       - `INTERVAL`/`UUID`: compare directly via `ComparePgInterval` / `ComparePgUuid` from `fmt.GetData<PgInterval>()` / `fmt.GetData<PgUuid>()`, only constructing `Value` on strict improvement.
       - `JSONB`: compare via `jsonb::CompareJsonbText` (never raw byte prefix!).
       - `ARRAY`/`STRUCT`: call `arg_vecs[0]->GetValue(r)` with logical row index `r` (not `phys`) to respect `DICTIONARY` selections, comparing via `CompareNonNullPgValues`.
   - `CombineMinMaxBatch<IsMin>`: tight loop over `i = 0 .. count - 1` merging `MinMaxState` via `CompareNonNullPgValues`.

5. **`BOOL_AND` (`EVERY`) & `BOOL_OR` (`UpdateBoolAggBatch<IsAnd>`, `CombineBoolAggBatch<IsAnd>`)**:
   - Guard `if (count == 0) return Status::Ok();` upfront.
   - Validate argument vector & O(1) return on all-NULL `SQL_NULL`/`CONSTANT` NULL.
   - Unpack `ToUnifiedFormat(input_row_count, &fmt)` once (`const uint8_t* data = fmt.GetData<uint8_t>()`).
   - **Single-target short-circuit safety (Builder Check Resolution #3)**: Return `Status::Ok()` upfront ONLY when `st->has_value && st->acc == !IsAnd`. Otherwise initialize `bool has_val = st->has_value; bool acc = has_val ? st->acc : IsAnd;` and `break` ONLY after observing a **valid** row with `v == !IsAnd` (which sets `has_val = true; acc = !IsAnd;`), preventing premature exit on `has_value == false` / all-NULL batches.
   - Scatter path: tight per-group update.
   - `CombineBoolAggBatch<IsAnd>`: tight loop over `i = 0 .. count - 1`.

---

### 4.2 Pillar 2: Progressive `AggStateArena`, Vectorized `HashAgg` & Run-Batched `PhysicalStreamAgg`

#### 4.2.1 Progressive Block-Allocated `AggStateArena` (`src/execution/operators/hash_agg_distinct_operators.hpp`)
```cpp
// Pointer-stable, strictly over-aligned bump-allocator for packed per-group
// aggregate state buffers in `HashAggState`, replacing per-group
// `::operator new` / `::operator delete` calls.
//
// Block Sizing:
//   Starts at `kInitialBlockBytes` (4 KiB) and doubles per block up to
//   `kMaxBlockBytes` (64 KiB) — or `AlignUp(slot_bytes, align)` when a single
//   group exceeds `kMaxBlockBytes` — so low-cardinality queries and tight
//   `work_mem = 64KB` spill tests never waste 64 KiB on group 1 while high-
//   cardinality aggregations pack thousands of groups into contiguous 64 KiB
//   blocks with zero heap fragmentation.
class AggStateArena {
 public:
  static constexpr size_t kInitialBlockBytes = 4 * 1024;
  static constexpr size_t kMaxBlockBytes = 64 * 1024;

  explicit AggStateArena(MemoryTracker* tracker = nullptr) noexcept;
  ~AggStateArena() noexcept;

  AggStateArena(const AggStateArena&) = delete;
  AggStateArena& operator=(const AggStateArena&) = delete;

  // Allocates a strictly `slot_align`-aligned slot of `slot_bytes` bytes
  // (precondition: `slot_bytes > 0`, `slot_align` power of two, `slot_bytes`
  // is a multiple of `slot_align`). Pointer remains stable until `Reset()`.
  [[nodiscard]] uint8_t* Allocate(size_t slot_bytes, size_t slot_align);

  // Returns bytes that the NEXT `Allocate(slot_bytes, slot_align)` call would
  // request from `MemoryTracker` (`0` if the current block has enough space).
  [[nodiscard]] uint64_t NextBlockGrowthBytes(size_t slot_bytes,
                                              size_t slot_align) const noexcept;

  // Frees all arena blocks and releases exact `tracked_bytes_` to `tracker_`.
  // Caller MUST invoke non-trivial aggregate `destroy` hooks strictly BEFORE
  // calling `Reset()`.
  void Reset() noexcept;

  [[nodiscard]] uint64_t ResidentBytes() const noexcept {
    return tracked_bytes_;
  }
  [[nodiscard]] size_t BlockCount() const noexcept { return blocks_.size(); }

 private:
  struct Block {
    uint8_t* data = nullptr;
    size_t capacity = 0;
    size_t used = 0;
    size_t align = alignof(std::max_align_t);
  };

  [[nodiscard]] size_t ComputeNextBlockSize(size_t slot_bytes,
                                            size_t slot_align) const noexcept;

  MemoryTracker* tracker_ = nullptr;
  std::vector<Block> blocks_;
  uint64_t tracked_bytes_ = 0;
};
```
- **Alignment & Zero-Slot Safety (Builder Check Resolution #4)**:
  - `NextBlockGrowthBytes(slot_bytes, slot_align)` MUST return `0` immediately when `slot_bytes == 0` (handling `GROUP BY a` with 0 aggregates so tight `work_mem` queries never prematurely freeze!).
  - Both `Allocate` and `NextBlockGrowthBytes` check `blocks_.empty() || b.align < block_align || AlignUp(b.used, slot_align) + slot_bytes > b.capacity` (where `block_align = std::max(slot_align, alignof(std::max_align_t))`), guaranteeing strict alignment even under mixed-alignment calls.
  - Every `Block::data` is allocated with `::operator new(cap, std::align_val_t{block_align})` and freed in `Reset()` via `::operator delete(b.data, std::align_val_t{b.align})`.
- **Member destruction order in `HashAggState`**: `tracker` is declared FIRST, followed by `state_arena` (initialized with `&tracker`). `DestroyActiveGroups()` destroys every initialized aggregate state in `groups` in reverse order strictly BEFORE calling `state_arena.Reset()` (which releases exact arena bytes from `tracker`), clears `groups` (calling `SyncGroupVecTrackedBytes()`), and releases `tracked_agg_dynamic_bytes`.
- **Zero-Aggregate Resident Row Tracking (Builder Check Resolution #4)**: When `agg_specs.empty()`, resident groups legitimately have `grp.state_buf == nullptr`. `HashAggSink::Consume` and `HashAggSource::LoadNextPartition` distinguish resident vs spilled rows strictly by ONLY pushing resident rows into `(batch_active_rows_, batch_group_ids_, batch_active_states_)` (NEVER checking `state_buf == nullptr` as a spilled sentinel), and pass `state_arena.NextBlockGrowthBytes(group_state_bytes, group_state_align)` into `ShouldSpill(...)` across all group-creation paths (`Consume`, `CombineWorkerSinks`, and `LoadNextPartition` Phase A & B).
- **`HashAggGroupState` simplification**: Drops redundant `state_align` field (now owned per block in `AggStateArena`), shrinking `HashAggGroupState` from 24 bytes to 16 bytes (`uint8_t* state_buf`, `size_t initialized_count`).

#### 4.2.2 Vectorized `HashAggSink::Consume`, `CombineWorkerSinks` & `HashAggSource::LoadNextPartition` (`src/execution/operators/hash_agg.cpp`)
Add reusable scratch buffers on `HashAggSink` (all zero-alloc after warmup, no shared upstream vector references retained):
- `std::vector<uint64_t> batch_hashes_;`
- `std::vector<uint8_t*> batch_group_states_;`
- `std::vector<size_t> batch_group_ids_;`
- `std::vector<uint32_t> batch_active_rows_;`
- `std::vector<uint8_t*> batch_active_states_;`
- `std::vector<uint32_t> batch_filtered_rows_;`
- `std::vector<uint8_t*> batch_filtered_states_;`
- `UnifiedVectorFormat key_fmt_;`
- `std::string jsonb_scratch_;`
- `std::string spill_buf_;`
- `std::string key_buf_, agg_buf_, rec_buf_;`

**Execution paths**:
1. **Ungrouped Global Aggregate (`!has_set_id_col && num_group_cols == 0`)**:
   - Check `const bool has_dynamic_agg = HasDynamicBytesAgg();`.
   - When `!has_distinct_agg && !has_dynamic_agg`:
     - Ensure `groups[0]` is initialized via `InitGroupAggBuffer`.
     - For each aggregate `j = 0 .. agg_count - 1`:
       - If `spec.func->update_batch != nullptr`:
         - If `agg_filter_ptrs[j] == nullptr`: invoke `spec.func->update_batch(spec, agg_arg_ptrs[j], row_count, nullptr, row_count, nullptr, groups[0].state_buf, spec.state_offset)`.
         - Else: scan `agg_filter_ptrs[j]` once into `batch_filtered_rows_`; if non-empty, invoke `update_batch(..., batch_filtered_rows_.data(), batch_filtered_rows_.size(), nullptr, groups[0].state_buf, spec.state_offset)`.
       - Else: fallback scalar loop over `r = 0 .. row_count - 1`.
   - When `has_distinct_agg || has_dynamic_agg`: keep exact per-row loop preserving `DistinctAggTracker` and hot-group `SpillUngroupedGlobalToPartial` spill triggers.

2. **Grouped `HashAgg` (`consume_key_view`)**:
   - **Stage 1 (Batch Hashing)**: Resize `batch_hashes_` to `row_count` and call `group_layout.HashVectorTupleBatch(key_vecs, row_count, seed0, batch_hashes_.data(), &jsonb_scratch_, &key_fmt_)`.
   - **Stage 2 (Prefetched Group Lookup / Arena Allocation / Partition-Freeze)**:
     - When `has_dynamic_agg`: keep the exact per-row loop (using precomputed `batch_hashes_[r]`, `PrefetchGroup(batch_hashes_[r + 16])`, and `state_arena`) because hot-group partial flushes can call `DestroyActiveGroups()` mid-chunk.
     - When `!has_dynamic_agg` (all standard analytical queries):
       - Loop `r = 0 .. row_count - 1` with `constexpr size_t kPrefetchDist = 16; if (r + kPrefetchDist < row_count) state_->group_ht.PrefetchGroup(batch_hashes_[r + kPrefetchDist]);`:
         - Probe `state_->group_ht.Find(h, ...)` -> if found, record `(r, group_idx, state_->groups[group_idx].state_buf)` into `(batch_active_rows_, batch_group_ids_, batch_active_states_)`.
         - If unseen: check Partition-Freeze `ShouldSpill(group_ht.NextGrowthBytes() + state_arena.NextBlockGrowthBytes(group_state_bytes, group_state_align) + group_vec_growth)`. If frozen/spilled, serialize row `r` to `sink_partitions[PartitionOfHash(h)]` and continue (row excluded from `batch_active_rows_`).
         - Otherwise append key to `group_keys`, allocate state slot from `state_arena` via `InitGroupAggBuffer`, insert into `group_ht`, record into `(batch_active_rows_, batch_group_ids_, batch_active_states_)`, and check post-append `ShouldSpill()` to freeze for subsequent unseen keys.
       - **Stage 3 (Column-Major Batch Aggregate Updates)**:
         - Let `active_count = batch_active_rows_.size()`. If `active_count == 0`, return `Status::Ok()`.
         - For each aggregate `j = 0 .. agg_count - 1`:
           - If `!spec.is_distinct && spec.func->update_batch != nullptr`:
             - If `agg_filter_ptrs[j] == nullptr`: call `spec.func->update_batch(spec, agg_arg_ptrs[j], row_count, batch_active_rows_.data(), active_count, batch_active_states_.data(), nullptr, spec.state_offset)`!
             - Else: filter `(batch_active_rows_, batch_active_states_)` through `RowPassesAggFilter(agg_filter_ptrs[j], r)` into `(batch_filtered_rows_, batch_filtered_states_)` and invoke `update_batch` once!
           - Else (`spec.is_distinct` or `update_batch == nullptr`): loop over `idx = 0 .. active_count - 1` calling `UpdateGroupAggregate(..., batch_group_ids_[idx], ..., batch_active_rows_[idx], ...)`.

3. **Parallel `HashAggSink::CombineWorkerSinks` (Case 2b In-Memory Merge — Builder Check Resolution #5)**:
   - When combining a worker `local` into global `state_`, resolve/create destination groups (checking `state_arena.NextBlockGrowthBytes(group_state_bytes, group_state_align)` in `ShouldSpill`).
   - **Immediate Dynamic-Bytes Merging**: Inside the per-group `gid` loop (strictly BEFORE post-insert `ShouldSpill()`), immediately merge any aggregate `j` where `spec.func->combine_batch == nullptr || spec.func->dynamic_bytes != nullptr` via `spec.func->combine` + `AdjustTrackedAggDynamicBytes`, so `ShouldSpill()` accurately observes `STRING_AGG`/`ARRAY_AGG` dynamic heap growth mid-worker!
   - **Deferred Column-Major `combine_batch`**: Simultaneously collect `(src_state_buf, dst_state_buf)` pairs for all in-memory merged groups (when `!agg_specs.empty()`). Right after the `gid` loop — and strictly BEFORE `local->Cleanup()` frees `local->state_arena` — invoke `spec.func->combine_batch(spec, src_states.data(), dst_states.data(), pair_count, spec.state_offset)` once per aggregate `j` having `combine_batch != nullptr && dynamic_bytes == nullptr`. (Pointer stability is guaranteed because `state_arena` never relocates allocated blocks.)

4. **Spilled Partition Replay (`HashAggSource::LoadNextPartition`)**:
   - In Phase B (raw tuple replay from `part.file`), batch-hash `batch` via `group_layout.HashVectorTupleBatch(batch.columns().subspan(0, g), batch_rows, seed, ...)` + `PrefetchGroup` + `state_arena`, and when `!has_dynamic_agg`, update aggregates column-major via `update_batch` identically to `HashAggSink::Consume`!

#### 4.2.3 Contiguous Run-Batched `PhysicalStreamAgg::Execute` (`src/execution/operators/stream_agg_distinct_operators.hpp` & `src/execution/operators/stream_agg.cpp`)
Add a reusable `std::vector<uint32_t> run_row_indices_;` on `PhysicalStreamAgg`.
In `PhysicalStreamAgg::Execute`:
- Maintain `size_t next_cancel_check = kCancelCheckStride;` (Builder Check Resolution #6 — avoids skipping cancellation checks when variable-length runs step past multiples of `4096`).
- Advance `run_start = 0` while `run_start < row_count`:
  - If `run_start >= next_cancel_check`: call `exec_ctx_->CheckCancelled()` and set `next_cancel_check = run_start + kCancelCheckStride`.
  - If `!has_active_group_`: open the active group at `run_start` (`PackVectorTupleToBuffer` + `InitActiveGroupState`).
  - Else if `num_gb > 0 && !group_key_layout_.EqualCompactRowRangeToVectors(active_key_buf_.Data(), 0, gb_vecs_, run_start)`: finalize & emit the completed group into `output` at `out_rows++`, destroy active state, pack `gb_vecs_` at `run_start`, init active group.
  - Find maximal contiguous run `[run_start, run_end)` belonging to the current active group:
    - If `num_gb == 0`: `run_end = row_count` (all remaining rows belong to the single group!).
    - Else: advance `run_end = run_start + 1` while `run_end < row_count && group_key_layout_.EqualCompactRowRangeToVectors(active_key_buf_.Data(), 0, gb_vecs_, run_end)`.
  - Update all aggregates across `[run_start, run_end)`:
    - For each aggregate `j = 0 .. num_aggs - 1`:
      - If `!spec.is_distinct && spec.func->update_batch != nullptr`:
        - If `filter_ptr == nullptr && run_start == 0 && run_end == row_count`: invoke `update_batch(spec, agg_arg_ptrs[j], row_count, nullptr, row_count, nullptr, state_buf_, spec.state_offset)`.
        - Else: fill `run_row_indices_` with all `r in [run_start, run_end)` passing `RowPassesAggFilter(filter_ptr, r)`; if non-empty, invoke `update_batch(spec, agg_arg_ptrs[j], row_count, run_row_indices_.data(), run_row_indices_.size(), nullptr, state_buf_, spec.state_offset)` (tracking `dynamic_bytes` before/after if `spec.func->dynamic_bytes != nullptr`).
      - Else (`spec.is_distinct` or `update_batch == nullptr`): loop `r in [run_start, run_end)` invoking `UpdateActiveGroupAggregate`.
  - Set `run_start = run_end`.

---

### 4.3 Pillar 3: 16-Byte Prefix-Encoded Normalized Keys & Stable MSD Radix `Sort`

#### 4.3.1 Normalized Sort Prefix Entry & Planner (`src/execution/tuple_data_collection.{hpp,cpp}`)
Define in `tuple_data_collection.hpp`:
```cpp
// Fixed 24-byte normalized sort key entry pairing a 16-byte unsigned
// lexicographical PostgreSQL total-order prefix with its compact `row_id`.
struct SortKeyEntry {
  static constexpr size_t kPrefixBytes = 16;
  uint8_t prefix[kPrefixBytes];
  uint64_t row_id;
};
static_assert(sizeof(SortKeyEntry) == 24);

// Precomputed plan describing how leading sort key columns map into the 16-byte
// normalized prefix of `SortKeyEntry`.
struct SortPrefixPlan {
  size_t encoded_cols = 0;    // Number of leading sort keys represented
  size_t active_bytes = 0;    // Prefix bytes populated (`<= 16`)
  bool prefix_exact = false;  // True iff 16B prefix is a lossless total order
                              // across ALL `order_specs` (zero `CompareRows`
                              // tie-breaking needed!)
};
```
Add methods on `RowLayout`:
```cpp
// Analyzes leading key columns `[0 .. order_specs.size())` and returns the
// `SortPrefixPlan` (encoded byte budget and exactness guarantee).
[[nodiscard]] SortPrefixPlan BuildSortPrefixPlan(
    std::span<const SortOrderSpec> order_specs) const noexcept;

// Encodes compact `row` into `out_prefix[0 .. SortKeyEntry::kPrefixBytes)`
// according to `plan` and `order_specs` so unsigned lexicographical byte
// order (`std::memcmp`) is strictly monotonic with `CompareRows(lhs, rhs,
// order_specs)`. Bytes `[plan.active_bytes .. 16)` are zero-filled.
void EncodeSortPrefix16(const uint8_t* row,
                        std::span<const SortOrderSpec> order_specs,
                        const SortPrefixPlan& plan,
                        uint8_t out_prefix[SortKeyEntry::kPrefixBytes]) const
    noexcept;
```

**Exact Per-Type Byte Normalization Rules (100% Monotonic with `RowLayout::CompareColumn`)**:
Every encoded column writes a 1-byte NULL tag FIRST (`nulls_first ? 0x00 : 0xFF` if NULL; `nulls_first ? 0xFF : 0x00` if non-NULL —Wait: use `0x00`/`0x01` or `0x00`/`0xFF`:
- `NULLS FIRST`: NULL -> `0x00`, non-NULL -> `0x01`.
- `NULLS LAST`: non-NULL -> `0x00`, NULL -> `0x01`.
Notice this NULL tag is **NEVER flipped by `is_desc`**, preserving PostgreSQL's independent `ASC`/`DESC` and `NULLS FIRST`/`NULLS LAST` semantics!).
When a fixed-width column is NULL, its payload bytes in `out_prefix` are zero-filled (`0x00`) and `pos` STILL advances by `1 + payload_width`, keeping every subsequent key column at the exact same byte offset across NULL and non-NULL rows!

| TypeId | Width Needed (`1 + payload`) | Ascending Non-NULL Payload (Big-Endian) | `DESC` Transform | Preserves `prefix_exact`? |
| :--- | :---: | :--- | :--- | :---: |
| `SQL_NULL` | `0` (skipped — all rows equal) | *(none)* | *(none)* | Yes |
| `BOOLEAN` | `1 + 1 = 2B` | `val ? 0x01 : 0x00` | `^ 0xFF` | Yes (if `rem >= 2`) |
| `INT4`, `DATE` | `1 + 4 = 5B` | `BE32(static_cast<uint32_t>(v) ^ 0x80000000U)` | `^ 0xFF` per byte | Yes (if `rem >= 5`) |
| `INT8`, `TIMESTAMP`, `TIMESTAMPTZ` | `1 + 8 = 9B` | `BE64(static_cast<uint64_t>(v) ^ 0x8000000000000000ULL)` | `^ 0xFF` per byte | Yes (if `rem >= 9`) |
| `FLOAT8` | `1 + 8 = 9B` | `isnan(v) ? ~0ULL : (v == 0.0 ? (1ULL << 63) : (sign ? ~bits : bits ^ (1ULL << 63)))` written BE64 | `^ 0xFF` per byte | Yes (if `rem >= 9`) |
| `NUMERIC` | `1 + min(16, rem-1)` (requires `rem >= 2`) | Top bytes of `BE128(static_cast<UInt128>(v) ^ (UInt128{1} << 127))` | `^ 0xFF` per byte | **No** (1+16 = 17 > 16; top 15B = 120 MSBs encoded, stops further cols) |
| `INTERVAL` | `1 + min(16, rem-1)` (requires `rem >= 2`) | Top bytes of `BE128(static_cast<UInt128>(IntervalTotalUsecs(iv)) ^ (UInt128{1} << 127))` | `^ 0xFF` per byte | **No** (top 15B = 120 MSBs encoded, stops further cols) |
| `UUID` | `1 + min(16, rem-1)` (requires `rem >= 2`) | Top bytes of `uuid.bytes[0..15]` | `^ 0xFF` per byte | **No** (top 15B encoded, stops further cols) |
| `TEXT`, `BYTEA` | `1 + (rem - 1)` (requires `rem >= 2`) | First `min(len, rem - 1)` unsigned bytes, zero-padded to `rem - 1` | `^ 0xFF` across **ALL `rem - 1` payload bytes** (including zero-padded tail, never flipping NULL tag!) | **No** (provably monotonic for all strings incl. embedded `\0` in ASC & DESC; stops further cols) |
| `JSONB`, `ARRAY`, `STRUCT` | `1 + 0 = 1B` (NULL tag only) | *(none — stops further cols)* | *(none)* | **No** |

- **Special rule for `BuildSortPrefixPlan` (Builder Check Resolution #7)**:
  - Start with `pos = 0`, `exact = true`.
  - For each `c = 0 .. order_specs.size() - 1`:
    - Check `if (types_[c].id == TypeId::SQL_NULL)` **strictly BEFORE** checking `pos >= 16`! Skip `SQL_NULL` columns with `encoded_cols = c + 1` without consuming bytes or clearing `exact`.
    - If `pos >= 16`: set `exact = false; break;`.
    - Check if `types_[c]` is fixed-exact (`BOOLEAN`: 2B, `INT4`/`DATE`: 5B, `INT8`/`TIMESTAMP`/`TIMESTAMPTZ`/`FLOAT8`: 9B):
      - If `pos + width <= 16`: advance `pos += width`, `encoded_cols = c + 1`.
      - Else if `16 - pos >= 2` and `width > 2`: partially encode `1B` NULL tag + `16 - pos - 1` leading big-endian MSBs (stopping further columns, `pos = 16`, `encoded_cols = c + 1`, `exact = false`, `break`).
      - Else: `exact = false; break;`.
    - For `NUMERIC`/`INTERVAL`/`UUID`/`TEXT`/`BYTEA`: if `16 - pos >= 2`, consume all remaining bytes (`pos = 16`), `encoded_cols = c + 1`, `exact = false`, `break`. Else `exact = false`, `break`.
    - For `JSONB`/`ARRAY`/`STRUCT`: if `16 - pos >= 1`, consume `1B` NULL tag (`pos += 1`), `encoded_cols = c + 1`, `exact = false`, `break`. Else `exact = false`, `break`.
  - In `EncodeSortPrefix16`, zero-initialize `std::memset(out_prefix, 0, SortKeyEntry::kPrefixBytes)` upfront; for `TEXT`/`BYTEA` with `is_desc == true`, XOR **all `rem - 1` payload bytes** `[pos + 1 .. pos + 1 + (rem - 1))` with `0xFF` (including zero-padded tail bytes, never XORing `out_prefix[pos]`).
  - If `order_specs.empty()`: `active_bytes = 0`, `prefix_exact = true`.

#### 4.3.2 Stable MSD 8-Bit Radix Sort Engine (`src/execution/operators/sort.cpp`)
Implement a dedicated internal helper `SortTupleIdsRadix(const TupleDataCollection& tuples, const RowLayout& layout, std::span<const SortOrderSpec> specs, MemoryTracker* tracker, std::vector<uint64_t>* out_perm)`:
1. **Small-N / All-Equal Cutoff (Builder Check Resolution #8)**:
   - Populate `out_perm = [0..n-1]`.
   - If `n <= 1 || specs.empty() || (plan.active_bytes == 0 && plan.prefix_exact)` (e.g., `ORDER BY NULL`): return immediately in **O(N)**!
   - If `n <= 64 || plan.active_bytes == 0`: run `std::stable_sort(out_perm->begin(), out_perm->end(), ...)` directly (zero radix setup overhead for tiny sorts!).
2. **Materialize `SortKeyEntry` array + single scatter scratch buffer**:
   - Track exact transient bytes `const uint64_t radix_bytes = 2ULL * n * sizeof(SortKeyEntry);` via an RAII `TrackerBytesGuard` on `tracker` (`tracker->Reserve(radix_bytes)` on entry, `tracker->Release(radix_bytes)` on exit!).
   - Encode every row `i = 0 .. n - 1` via `layout.EncodeSortPrefix16(tuples.RowPtr(i), specs, plan, entries[i].prefix)` and `entries[i].row_id = i`.
   - Note: `tuples.RowPtr(i)` is traversed **sequentially** across contiguous 64 KiB `DataBlock`s (`0, 1, ..., n-1`) — maximum hardware prefetcher bandwidth!
3. **Stable MSD 8-bit Radix Recursion `MsdRadixSort(entries, scratch, begin, end, byte_idx, active_bytes, prefix_exact, tuples, layout, specs)` (Builder Check Resolution #8)**:
   - **Skip constant prefix bytes**: While `byte_idx < active_bytes`:
     - Check if all `entries[begin..end)` share `first = entries[begin].prefix[byte_idx]`; if so, `++byte_idx` with zero histogram/scatter work!
     - Otherwise break.
   - **Leaf check strictly BEFORE small-bucket cutoff (`byte_idx == active_bytes`)**:
     - All entries in `[begin, end)` have **identical** `prefix[0 .. active_bytes)` (and checking this first guarantees `active_bytes - byte_idx >= 1` for `std::memcmp` in insertion sort!).
     - If `prefix_exact`: because our MSD scatter is stable and initial `row_id`s were strictly ascending `0..n-1`, `[begin, end)` is **already sorted** -> return immediately (**O(1), ZERO `RowPtr` lookups!**).
     - If `!prefix_exact`: `std::stable_sort(entries + begin, entries + end, [&](const SortKeyEntry& a, const SortKeyEntry& b) { return layout.CompareRows(tuples.RowPtr(a.row_id), tuples.RowPtr(b.row_id), specs) < 0; });` (preserves exact arrival-order stability because `row_id`s are already ascending prior to `stable_sort`!).
   - **Small bucket cutoff (`end - begin <= 32`)**:
     - Stable insertion sort comparing `std::memcmp(a.prefix + byte_idx, b.prefix + byte_idx, active_bytes - byte_idx)`:
       - If `cmp != 0`: order by `cmp < 0`.
       - Else if `prefix_exact`: tie-break by `a.row_id < b.row_id` (zero `RowPtr` lookups!).
       - Else: tie-break by `layout.CompareRows(tuples.RowPtr(a.row_id), tuples.RowPtr(b.row_id), specs)` (and if equal, preserve insertion order / `a.row_id < b.row_id`!).
   - **MSD 256-bin Counting Scatter (`end - begin > 32`)**:
     - Use overflow-safe `size_t counts[256] = {};` and `size_t offsets[256];` (never `uint32_t`).
     - Count occurrences of `entries[i].prefix[byte_idx]` for `i in [begin, end)`.
     - Compute exclusive prefix sums `offsets[256]`, scatter stably into `scratch[offsets[b]++] = entries[i]`, and `std::memcpy(entries + begin, scratch, (end - begin) * sizeof(SortKeyEntry))`.
     - Recurse via a running `size_t cur = begin;` cursor (`if (counts[b] > 1) MsdRadixSort(..., cur, cur + counts[b], byte_idx + 1, ...); cur += counts[b];`, max stack depth strictly `<= 16`!).
4. **Extract final permutation**:
   - `out_perm->resize(n); for (size_t i = 0; i < n; ++i) (*out_perm)[i] = entries[i].row_id;`
5. **Wiring (Builder Check Resolution #9)**:
   - Used in **both** `SortSink::Finalize()` (in-memory path) AND `SortSink::FlushInMemoryRun()` (spilled run sorting, including `TopN` spill/fallback sort!).
   - Delegate BOTH `TupleDataCollection::GatherToChunk` AND `TupleDataCollection::GatherRangeToChunk` (filling a stack `uint64_t ids[kStandardVectorSize]` when `count <= kStandardVectorSize`) to `GatherColumns`, automatically accelerating `SortSource::GetData`, `DistinctSource`, `HashAggSource`, `CTE`, `Window`, and `SetOp` with column-major materialization!

---

## 5. Verification Plan

1. **Unit Tests (`tests/unit/phase5_3b_agg_radix_sort_test.cpp`)**:
   - **`AggStateArena`**: Progressive block growth (`4 KiB -> 8 -> 16 -> 32 -> 64 KiB` cap), oversized single-group slot (`> 64 KiB`), strict `alignof(Int128)`/`alignof(std::max_align_t)` pointer alignment, pointer stability across block allocations, `NextBlockGrowthBytes()`, and exact `MemoryTracker` zero-leak balance after `Reset()`.
   - **Batch Aggregate Parity (`update_batch` & `combine_batch`)**: Direct scalar-vs-batch exact parity across all 7 core aggregates (`COUNT(*)`/`COUNT(x)`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`), all supported `TypeId`s (`INT4`, `INT8`, `FLOAT8` with `NaN`/`±Inf`/`-0.0`, `NUMERIC` with 256-bit `AVG`, `INTERVAL`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `TEXT` with embedded `\0`, `BYTEA`, `UUID`, `JSONB`, `ARRAY`, `STRUCT`, `SQL_NULL`), `FLAT`/`CONSTANT`/`DICTIONARY` inputs, single-target vs grouped-scatter modes, sparse `row_indices`, `count == 0`, and exact `22003` overflow error parity.
   - **`EncodeSortPrefix16` & `SortTupleIdsRadix` Parity**: Exhaustive monotonic prefix verification across all 16 `TypeId`s, all 4 `(ASC/DESC) x (NULLS FIRST/LAST)` combinations, `FLOAT8` `-Inf < -1.0 < -0.0 == +0.0 < +1.0 < +Inf < NaN`, `TEXT`/`BYTEA` with embedded `\0` and long shared prefixes (`> 16B`), multi-column exact (`(INT4, INT8)`, `(DATE, INT4, INT4)`) and partial (`(INT8, INT8)`, `(NUMERIC, TEXT)`) keys, strict arrival-order stability on duplicate keys (`10,000` rows with heavy skew), and exact `MemoryTracker` zero-leak balance.
   - **Direct `HashAgg` & `PhysicalStreamAgg` Zero-Pinning & Spill**: Verify `HasSharedBuffer() == false` on upstream `input` chunks after `HashAggSink::Consume` and `PhysicalStreamAgg::Execute`, and verify `MemoryManager::CurrentBytes() == 0`.
2. **Integration Suite (`tests/integration/phase5_3b_integration_test.cpp`)**:
   - Multi-batch (`> 3500` rows) SQL queries covering:
     - Ungrouped global `HashAgg` and high-cardinality grouped `HashAgg` across all 7 batch aggregates + mixed `string_agg`/`array_agg`/`any_value` fallback + `FILTER (WHERE ...)` + `DISTINCT` + `GROUPING SETS`/`ROLLUP`/`CUBE`.
     - Ordered `PhysicalStreamAgg` (via PK/index scan `EXPLAIN` assertion verifying `StreamAgg`!) over large multi-batch runs with `FILTER` and `DISTINCT`.
     - Multi-batch `ORDER BY` across single/multi-column `INT4`/`INT8`/`FLOAT8` (`NaN`/`-0.0`)/`NUMERIC`/`TEXT`/`INTERVAL`/`UUID`/`JSONB` with mixed `ASC`/`DESC` & `NULLS FIRST`/`NULLS LAST`, high duplicate skew, `work_mem = 64KB` external K-way merge parity, and `TopN` fallback sort.
     - Tight `work_mem = 64KB` Partition-Freeze `HashAgg` spill exact parity with in-memory baseline, parallel (`DOP=4`) vs sequential (`DOP=0`) exact parity (exercising `combine_batch`), streaming portals (`ExecutePortal` + early `ClosePortal`), and `db->memory_manager()->CurrentBytes() == 0`.
3. **Live Wire E2E Suite (`tests/e2e/test_phase5_3b_agg_radix_sort.py`)**:
   - Live `rocksql-server` PostgreSQL wire tests covering multi-batch `HashAgg`, `StreamAgg`, Radix `ORDER BY` (including `NaN`/`-0.0`/`DESC NULLS LAST`), tight `work_mem = '64KB'` spill parity, parallel vs sequential parity, `22003` overflow recovery, and `cur.stream()`.
4. **Full Verification Gate**:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`), 100% PASS on `ctest -LE e2e` and `ctest -L e2e`.

---

## 6. Left to the Builder

- Exact template helper decomposition for `update_batch` / `combine_batch` inside `src/function/aggregate_functions.cpp`.
- Exact small-bucket cutoff (`<= 32`) and small-N direct-sort cutoff (`<= 64`) inside `src/execution/operators/sort.cpp`.
- Exact internal helper placement for `AggStateArena` (header-inline inside `hash_agg_distinct_operators.hpp` or out-of-line in `hash_agg.cpp`), provided `-Wall -Wextra -Wpedantic` compiles with **0 warnings**.
