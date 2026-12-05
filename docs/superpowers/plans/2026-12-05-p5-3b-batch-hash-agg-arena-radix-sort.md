# Phase 5.3b Implementation Plan: Batch `HashAgg` (`update_batch` + Arena States), `StreamAgg` Run-Batching & Prefix-Encoded Radix `Sort`

> **For agentic workers:** Execute Tasks 1–4 in order using strict TDD (RED -> GREEN -> commit), preserving clean logical blank lines and detailed comments explaining invariants, overflow semantics, arena lifetimes, and sort-prefix bit normalization. Run an independent `pro` whole-branch code review (`<plan-base>..HEAD`) and full verification gate strictly after the final edit.

**Goal:** Resolve Executor v2 Bottleneck **E2-b** by adding vectorized `update_batch`/`combine_batch` aggregate kernels (with automatic scalar fallback), progressive block-allocated `AggStateArena` + vectorized `HashAgg` & run-batched `PhysicalStreamAgg`, and 16-byte normalized prefix + stable MSD 8-bit Radix `Sort` (plus column-major `GatherToChunk`/`GatherRangeToChunk`).

**Architecture:** All changes follow the Builder-Checked spec [2026-12-05-p5-3b-batch-hash-agg-arena-radix-sort-design.md](../specs/2026-12-05-p5-3b-batch-hash-agg-arena-radix-sort-design.md) honoring all 9 Builder Check resolutions.

**Tech Stack:** C++20 (`-std=c++20 -Wall -Wextra -Wpedantic`), GoogleTest, CTest, Python `pytest` + `psycopg` v3 live wire E2E.

---

### Task 1: `AggregateFunction::update_batch` / `combine_batch` Contracts & Core 7 Vectorized Kernels

**Files:**
- Modify: `CMakeLists.txt` (register `tests/unit/phase5_3b_agg_radix_sort_test.cpp` in `rocksql_unit_tests`)
- Create: `tests/unit/phase5_3b_agg_radix_sort_test.cpp`
- Modify: `src/function/aggregate_function.hpp`
- Modify: `src/function/aggregate_functions.cpp`

**Interfaces:**
- Produces:
  - `AggStateUpdateBatchFn update_batch = nullptr;` and `AggStateCombineBatchFn combine_batch = nullptr;` on `AggregateFunction`
  - Vectorized `update_batch` and `combine_batch` registered on `count`, `sum`, `avg`, `min`, `max`, `bool_and` (`every`), `bool_or`

- [ ] **Step 1: Register `tests/unit/phase5_3b_agg_radix_sort_test.cpp` & write failing test `Phase53bTest.BatchAggregateUpdateAndCombineParityAllTypesAndErrors`**
  - Verify exact scalar-vs-batch parity across `COUNT(*)`/`COUNT(x)`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR` over all supported types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8` with `NaN`/`±Inf`/`-0.0`, `NUMERIC` including `NUMERIC(0, 0)` in `MIN`/`MAX` and 256-bit `AVG`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `TEXT` with embedded `\0` & empty strings, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`, `SQL_NULL`), `FLAT`/`CONSTANT`/`DICTIONARY` layouts, single-target vs scatter modes, sparse `row_indices`, `count == 0`, non-associative left-to-right overflow (`INT64_MAX + [1, -1]`, `1e308 + [1e308, -1e308]`, `-0.0` preservation), and `BOOL_AND`/`BOOL_OR` short-circuiting with `has_value == false` & NULLs.
- [ ] **Step 2: Run build to verify RED failure** (`update_batch` / `combine_batch` not declared on `AggregateFunction`).
- [ ] **Step 3: Implement `update_batch` & `combine_batch` contracts and all 7 core aggregate batch kernels in `aggregate_function.hpp` & `aggregate_functions.cpp`** (honoring Builder Check Resolutions #1, #2, #3).
- [ ] **Step 4: Build & test** (`cmake --build build --target rocksql_unit_tests -j 4` 0 warnings, `ctest -R "Phase53b|AggTableRegistry|CompactAggJoin"` PASS).
- [ ] **Step 5: Commit**: `feat(exec): add AggregateFunction update_batch/combine_batch contracts and core 7 vectorized kernels`.

---

### Task 2: Progressive `AggStateArena`, Vectorized `HashAgg` & Run-Batched `PhysicalStreamAgg`

**Files:**
- Modify: `src/execution/operators/hash_agg_distinct_operators.hpp`
- Modify: `src/execution/operators/hash_agg.cpp`
- Modify: `src/execution/operators/stream_agg_distinct_operators.hpp`
- Modify: `src/execution/operators/stream_agg.cpp`
- Modify: `tests/unit/phase5_3b_agg_radix_sort_test.cpp`

**Interfaces:**
- Consumes: `AggregateFunction::update_batch`, `AggregateFunction::combine_batch`, `RowLayout::HashVectorTupleBatch`, `LinearProbingHashTable::PrefetchGroup`
- Produces:
  - `class AggStateArena` (`4 KiB -> 8 -> 16 -> 32 -> 64 KiB` progressive aligned block bump-allocator with `NextBlockGrowthBytes(0, ...) == 0` and exact `MemoryTracker` accounting)
  - Vectorized `HashAggSink::Consume`, `HashAggSink::CombineWorkerSinks`, `HashAggSource::LoadNextPartition`, and run-batched `PhysicalStreamAgg::Execute`

- [ ] **Step 1: Write failing unit test `Phase53bTest.AggStateArenaHashAggAndStreamAggBatchParityAndZeroPinning`**
  - Cover `AggStateArena` progressive growth, oversized `> 64 KiB` slot, mixed/over-aligned allocations, `NextBlockGrowthBytes(0, ...) == 0`, exact `MemoryTracker` zero-leak; direct `HashAggSink` (ungrouped, grouped, 0-aggregate `GROUP BY`, `FILTER`, `DISTINCT`, `GROUPING SETS`, parallel `CombineWorkerSinks` with mixed `SUM` + `STRING_AGG` under tight `work_mem`); direct `PhysicalStreamAgg` multi-run batching + `FILTER`; strict `HasSharedBuffer() == false` on upstream chunks and `CurrentBytes() == 0`.
- [ ] **Step 2: Run build to verify RED failure** (`AggStateArena` not defined).
- [ ] **Step 3: Implement `AggStateArena`, vectorized `HashAgg`, and run-batched `PhysicalStreamAgg`** (honoring Builder Check Resolutions #4, #5, #6).
- [ ] **Step 4: Build & verify regression tests** (`rocksql_unit_tests` + `rocksql_integration_tests`, 0 warnings; `ctest -R "Phase53b|Agg|Distinct|Grouping|StreamAgg|CompactAggJoin|ParallelRuntimeFilter"` PASS).
- [ ] **Step 5: Commit**: `feat(exec): add progressive AggStateArena, batch HashAgg and run-batched StreamAgg`.

---

### Task 3: 16-Byte Normalized Sort Prefix, Stable MSD 8-Bit Radix `Sort` & Column-Major Gather

**Files:**
- Modify: `src/execution/tuple_data_collection.hpp`
- Modify: `src/execution/tuple_data_collection.cpp`
- Modify: `src/execution/operators/sort.cpp`
- Modify: `tests/unit/phase5_3b_agg_radix_sort_test.cpp`

**Interfaces:**
- Produces:
  - `SortKeyEntry`, `SortPrefixPlan`, `RowLayout::BuildSortPrefixPlan`, `RowLayout::EncodeSortPrefix16`
  - Stable MSD 8-bit `SortTupleIdsRadix` powering `SortSink::Finalize()`, `SortSink::FlushInMemoryRun()`, and `TopN` spill/fallback sort
  - Column-major `GatherColumns` delegation in `TupleDataCollection::GatherToChunk` & `GatherRangeToChunk`

- [ ] **Step 1: Write failing unit test `Phase53bTest.NormalizedSortPrefixAndStableMsdRadixSortAllTypes`**
  - Cover `BuildSortPrefixPlan` exact/partial/trailing-`SQL_NULL` rules, `EncodeSortPrefix16` monotonicity vs `CompareRows` across all 16 `TypeId`s and all 4 `(ASC/DESC) x (NULLS FIRST/LAST)` modes (including `FLOAT8` `-Inf/-1/-0.0/+0.0/+1/+Inf/NaN`, `NUMERIC` `INT128_MIN`, `INTERVAL`, `UUID`, `TEXT`/`BYTEA` with embedded `\0` & `"a"` vs `"ab"` in `DESC` & >16B shared prefixes, `JSONB`, `ARRAY`, `STRUCT`), `SortSink`/`SortSource` exact stability on 10,000 skewed duplicate rows, `ORDER BY NULL`, 0-payload sort (`num_payload == 0`), and `CurrentBytes() == 0`.
- [ ] **Step 2: Run build to verify RED failure** (`SortKeyEntry` / `BuildSortPrefixPlan` / `EncodeSortPrefix16` not declared).
- [ ] **Step 3: Implement `BuildSortPrefixPlan`, `EncodeSortPrefix16`, `GatherToChunk`/`GatherRangeToChunk` delegation, and `SortTupleIdsRadix`** (honoring Builder Check Resolutions #7, #8, #9).
- [ ] **Step 4: Build & verify regression tests** (`rocksql_unit_tests` + `rocksql_integration_tests`, 0 warnings; `ctest -R "Phase53b|Sort|TopN|Distinct|MemorySort|MergeJoin|Window|Cte|ArrayStruct"` PASS).
- [ ] **Step 5: Commit**: `feat(exec): add 16B normalized sort prefix, stable MSD Radix Sort and column-major gather`.

---

### Task 4: Integration Suite, Live Wire E2E, Roadmap 5.3b Sync, Independent `pro` Review & Final Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_3b_integration_test.cpp`)
- Create: `tests/integration/phase5_3b_integration_test.cpp`
- Create: `tests/e2e/test_phase5_3b_agg_radix_sort.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (mark **5.3b** `[x] Done` with spec/plan links and check off the three Phase 5.3b Master Capability Checklist items)

- [ ] **Step 1: Write `tests/integration/phase5_3b_integration_test.cpp` and `tests/e2e/test_phase5_3b_agg_radix_sort.py`**
  - Cover multi-batch (`> 3500` rows) SQL queries: ungrouped & grouped `HashAgg` (all 7 batch aggs + mixed `string_agg`/`array_agg`/`any_value` + `FILTER` + `DISTINCT` + `GROUPING SETS`/`ROLLUP`/`CUBE`), ordered `PhysicalStreamAgg` (with `EXPLAIN` assertion verifying `StreamAgg`), multi-column `ORDER BY` across all types (`FLOAT8` `NaN`/`-0.0`, `NUMERIC`, `TEXT` `DESC NULLS LAST`, `INTERVAL`, `UUID`, `JSONB`), tight `work_mem = '64KB'` spill parity for both `HashAgg` and `Sort` + `TopN` fallback, parallel (`DOP=4`) vs sequential (`DOP=0`) parity, `22003` overflow recovery, streaming portals (`ExecutePortal` / `cur.stream()` + early close), and `CurrentBytes() == 0`.
- [ ] **Step 2: Update Roadmap Ledger, build (`0 warnings`), run `Phase53b` C++ + E2E tests, and commit**: `test(exec): add Phase 5.3b integration/E2E suites and mark roadmap 5.3b complete`.
- [ ] **Step 3: Dispatch independent `pro` `research` whole-branch code reviewer (`<plan-base>..HEAD`)** and apply any valid findings in one hardening commit.
- [ ] **Step 4: Run final full verification gate strictly AFTER the final edit**:
  - `cmake --build build -j 4` (**0 warnings**)
  - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
  - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
