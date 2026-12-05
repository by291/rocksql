# Phase 5.5a Implementation Plan: Chunk-Backed Zero-Copy `QueryResultSink`, Dynamic `MemoryManager` Arbitration & Out-of-Core Block-Paged Sliding Window

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the E5-b memory-governance and data-movement bottlenecks via (1) cooperative wait-free dynamic memory arbitration in `MemoryManager`/`MemoryTracker`, (2) memory-tracked chunk-backed `QueryResultSink` / `QueryResult` / suspended `Portal` zero-copy PG Wire encoding, and (3) true out-of-core block-paged sliding window evaluation in `PhysicalWindowOperator` without changing RocksDB row-oriented HTAP storage.

**Architecture:**
1. `MemoryManager` splits resident accounting into `spillable_bytes_` + `non_spillable_bytes_` atomics and registers active spillable `MemoryTracker`s strictly on `0 -> >0` / `>0 -> 0` transitions, computing fair effective budgets clamped to `[min(W, 64 KiB), W]` and providing zero-spike `MemoryTracker::TransferBytesTo()`.
2. `QueryResultSink`, `QueryResult`, and `Session::Portal` materialize coalesced, memory-tracked `DataChunk`s (with lazy `rows` extraction for embedded API compatibility) so `PgWire::SendQueryResult`, `wire_async::SendQueryResult`, and `Session::FetchPortalWireBatch` encode directly via `wire_detail::AppendDataChunkRows()` with zero `Value` boxing.
3. `PhysicalWindowOperator` slices spilled partitions into byte-and-row-bounded frame-aligned blocks in `SequentialSpillFile`, backed by a single-representation (`DataChunk`) bounded LRU `WindowPageCache`, an $O(P)$ Pass-1 page-crossing peer-group & mixed-NULL/`NaN` fence table, and a shared-budget `PageSegmentTree`, completely replacing the full-partition RAM reload fallback.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB, GoogleTest, Python `pytest` + `psycopg` (v3) over PostgreSQL v3 wire protocol.

**Spec:** `docs/superpowers/specs/2026-12-06-p5-5a-chunk-result-dynamic-memory-disk-window-design.md`

## Global Constraints

- Zero `dynamic_cast` in `src/execution/pipeline.cpp`.
- Zero warnings and zero errors under `-Wall -Wextra -Wpedantic` across all targets.
- `MemoryManager::CurrentBytes() == 0` and `ActiveSpillableTrackers() == 0` after every query and after any materialized portal reaches EOF or closes; zero orphaned `.spill` files on success, early `LIMIT`, error, or cancellation.
- Zero regression for OLTP fast paths (`max_query_memory_bytes == 0`, in-memory window partitions, small results) and 100% backward compatibility with embedded `QueryResult::rows` and `PipelineExecutor::TakeResultRows()` / `result_rows()`.
- Never `git push`; all commits stay strictly local on `main`.

## Review Focus

1. **Global Ceiling Edge & Non-Zero Budget Floor (Task 1)**: When `non_spillable >= max_query_memory_bytes` or concurrent operators saturate `max_query_memory_bytes`, `ComputeArbitratedBudget()` must NEVER return `0` (`UNLIMITED` sentinel) or `< min(W, 64 KiB)`, and `ShouldSpill()` must not trigger 1-row spill thrash while `used + add <= min_floor`; failed `TryReserve()` must never leak `ActiveSpillableTrackers()`.
2. **Zero Peak-RAM Doubling & Exhausted Materialized Portal Cleanup (Tasks 2–3)**: `QueryResultSink::CombineWorkerSinks()` and `TupleDataCollection::RebindTracker()` must use `TransferBytesTo()` so `PeakBytes()` never spikes to `2x`; materialized `Portal`s must update `TotalRowCount()` in `command_tag`/logging and release `chunks` + `materialized_tracker` immediately on EOF (`!suspended`), retaining `columns` + `command_tag` for PG re-execute semantics.
3. **Wide Rows & Mid-Partition `SpillActivePartition()` Slicing (Task 4)**: When `SpillActivePartition()` triggers mid-partition with thousands of accumulated rows or single rows `> target_page_bytes`, every flushed `WindowPageMeta` must stay byte-and-row bounded (`min = 1` row, no 64-row floor), and `MinMaxState::dynamic_bytes` must accurately account for varlen `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` heap bytes so `PageSegmentTree` never silently exceeds `total_summary_budget`.
4. **Mixed-NULL / `FLOAT8 NaN` `RANGE` Pages & Multi-Page Peer Groups (Task 5)**: Pages straddling `NULL` and finite keys or `FLOAT8 NaN` (`NaN > +Inf`) must binary-search accurately in `RANGE` mode, and a constant 500-page peer group must resolve `cur_peer_hi` in $O(1)$ via `crossing_peer_bounds_` without forward lookahead thrashing or holding `> 2` pages pinned simultaneously.
5. **Parallel Window Spilled Isolation & Live Wire Concurrent Contention (Tasks 5–6)**: Parallel `PhysicalWindowOperator::CloneForWorker()` must use collision-free spill file prefixes across concurrent workers, and concurrent live sessions under tight `--max-query-memory` must spill cooperatively without starvation or leaks.

---

### Task 1: Cooperative Wait-Free `MemoryManager` Dynamic Arbitration & `TransferBytesTo`

**Files:**
- Modify: `src/execution/memory_manager.hpp`
- Modify: `src/execution/memory_manager.cpp`
- Modify: `src/execution/tuple_data_collection.cpp` (use `TransferBytesTo` in `RebindTracker` and `EffectiveWorkMemBytes()` in ctor)
- Modify: `src/execution/operators/sort.cpp` (`EffectiveWorkMemBytes()` in `CombineAndFinalizeParallel`)
- Modify: `src/execution/operators/hash_join.cpp` (`EffectiveWorkMemBytes()` in RF sizing, `CombineAndFinalizeParallel`, and parallel drain budget)
- Modify: `src/execution/operators/hash_agg.cpp` (parallel drain budget under `MaxQueryMemoryBytes() > 0`)
- Modify: `src/execution/operators/distinct.cpp` (parallel drain budget under `MaxQueryMemoryBytes() > 0`)
- Create: `tests/unit/phase5_5a_test.cpp` (register in `CMakeLists.txt`)

**Interfaces:**
- Produces:
  - `MemoryManager::kMinArbitratedWorkMemBytes = 64ULL * 1024ULL`
  - `MemoryManager::ActiveSpillableTrackers() const noexcept`
  - `MemoryManager::SpillableBytes() const noexcept`, `NonSpillableBytes() const noexcept`
  - `MemoryManager::ComputeArbitratedBudget(uint64_t work_mem_bytes, uint64_t self_used_bytes) const noexcept`
  - `MemoryTracker::EffectiveWorkMemBytes() const noexcept`
  - `MemoryTracker::TransferBytesTo(MemoryTracker* dst, uint64_t bytes) noexcept`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_5a_test.cpp` and register in `CMakeLists.txt`**

Add `Phase55aTest.MemoryManagerCooperativeArbitrationFloorTransferAndStress` (Review Focus #1):
- Unlimited (`max_query_memory_bytes == 0`): `EffectiveWorkMemBytes() == work_mem_bytes()`, `ActiveSpillableTrackers() == 0`.
- Single active tracker under `M = 512 KiB`, `work_mem = 512 KiB`: `EffectiveWorkMemBytes() == 512 KiB`; when a 2nd, 3rd, 4th tracker reserves bytes, `ActiveSpillableTrackers() == 4`, `EffectiveWorkMemBytes()` tightens to `128 KiB`, and incumbent tracker holding `300 KiB` sees `ShouldSpill() == true`.
- Saturated non-spillable (`non_spillable = 600 KiB > M = 512 KiB`): `ComputeArbitratedBudget(512 KiB, 0)` returns `64 KiB` (`min_floor`, NEVER `0`!), and `ShouldSpill(32 KiB)` returns `false` while `used + add <= 64 KiB` (preventing 1-row spill thrash) and `true` at `> 64 KiB`.
- Failed `TryReserve()` leaves `ActiveSpillableTrackers()` unchanged (0 leak).
- `TransferBytesTo()`: moves `100 KiB` between trackers on the same `MemoryManager` without increasing `CurrentBytes()` or `PeakBytes()`.
- 8-thread concurrent reserve/release/transfer stress test ends with `CurrentBytes() == 0` and `ActiveSpillableTrackers() == 0`.

- [ ] **Step 2: Run build to verify RED compile failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4` -> FAIL (new methods do not exist yet).

- [ ] **Step 3: Implement split-counter `MemoryManager`, `ComputeArbitratedBudget`, `EffectiveWorkMemBytes`, and `TransferBytesTo`**

Follow Spec §4.2.1–§4.2.2 in `memory_manager.{hpp,cpp}`, update `TupleDataCollection::RebindTracker` & ctor, and switch direct `work_mem_bytes()` readers in `sort.cpp`, `hash_join.cpp`, `hash_agg.cpp`, and `distinct.cpp`.

- [ ] **Step 4: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase55aTest|MemorySortDistinct|Phase54bTest|SortDistinctSpill" --output-on-failure` (PASS)

- [ ] **Step 5: Commit Task 1**

```bash
git add CMakeLists.txt src/execution/memory_manager.hpp src/execution/memory_manager.cpp src/execution/tuple_data_collection.cpp src/execution/operators/sort.cpp src/execution/operators/hash_join.cpp src/execution/operators/hash_agg.cpp src/execution/operators/distinct.cpp tests/unit/phase5_5a_test.cpp
git commit -m "feat(exec): add wait-free cooperative MemoryManager arbitration and zero-spike MemoryTracker::TransferBytesTo"
```

---

### Task 2: Chunk Memory Helpers, Chunk-Backed Memory-Tracked `QueryResultSink` & `PipelineExecutor::TakeResultChunks`

**Files:**
- Modify: `src/execution/tuple_utils.hpp`
- Modify: `src/execution/tuple_utils.cpp`
- Modify: `src/execution/operator_base.hpp`
- Modify: `src/execution/pipeline.hpp`
- Modify: `src/execution/pipeline.cpp`
- Modify: `src/execution/pipeline_builder.cpp`
- Test: `tests/unit/phase5_5a_test.cpp`

**Interfaces:**
- Consumes: `MemoryTracker::TransferBytesTo` (Task 1).
- Produces:
  - `EstimateChunkMemoryBytes(const DataChunk& chunk) noexcept`
  - `AppendChunkRows(DataChunk* dst, const DataChunk& src, size_t start_row, size_t count)`
  - `QueryResultSink(const ExecContext* exec_ctx = nullptr)` with `TakeChunks()`, `total_rows()`, `TakeRows()`, `rows()`
  - `PipelineExecutor::TakeResultChunks()`, `PipelineExecutor::result_row_count() const noexcept`

- [ ] **Step 1: Write failing unit test in `tests/unit/phase5_5a_test.cpp`**

Add `Phase55aTest.QueryResultSinkChunkCoalescingMemoryTrackingAndZeroSpikeCombine` (Review Focus #2):
- Small OLTP 1-row batch + multi-batch coalescing across `INT4`, `TEXT`, `NUMERIC`, `TIMESTAMPTZ`, `ARRAY`, `STRUCT`, NULLs, and 0-column chunks; verifies exact `EstimateChunkMemoryBytes` accounting in `MemoryManager::CurrentBytes()`.
- Parallel `CreateWorkerSink()` + `CombineWorkerSinks()` across 4 workers: asserts deterministic worker-ID order, `PeakBytes()` does NOT double during `CombineWorkerSinks()`, and `CurrentBytes() == 0` after `TakeChunks()` / `TakeRows()` / destruction.
- Verifies `cached_rows_` invalidates cleanly if `Consume()` or `TakeChunks()` is called after `rows()`.

- [ ] **Step 2: Verify RED compile failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4` -> FAIL.

- [ ] **Step 3: Implement `EstimateChunkMemoryBytes`, `AppendChunkRows`, chunk-backed `QueryResultSink`, and `PipelineExecutor::TakeResultChunks`**

Follow Spec §4.1.1–§4.1.2 (keep **0 `dynamic_cast`** in `src/execution/pipeline.cpp`; pass `exec_ctx` to `QueryResultSink` at `pipeline_builder.cpp:2232`).

- [ ] **Step 4: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `rg -n "dynamic_cast" src/execution/pipeline.cpp` (0 matches)
- `ctest --test-dir build -R "Phase55aTest|Phase54a|Phase54bTest|StreamingPipeline" --output-on-failure` (PASS)

- [ ] **Step 5: Commit Task 2**

```bash
git add src/execution/tuple_utils.hpp src/execution/tuple_utils.cpp src/execution/operator_base.hpp src/execution/pipeline.hpp src/execution/pipeline.cpp src/execution/pipeline_builder.cpp tests/unit/phase5_5a_test.cpp
git commit -m "feat(exec): convert QueryResultSink to memory-tracked coalesced DataChunk storage with zero-spike combine"
```

---

### Task 3: Zero-Copy Chunk-Backed `QueryResult`, PG Wire Encoding & Memory-Tracked Suspended Portals

**Files:**
- Modify: `src/server/session.hpp`
- Modify: `src/server/session.cpp`
- Modify: `src/server/session_streaming.cpp`
- Modify: `src/server/session_extended.cpp`
- Modify: `src/server/wire/pg_wire.hpp`
- Modify: `src/server/wire/pg_wire.cpp`
- Test: `tests/unit/phase5_5a_test.cpp`

**Interfaces:**
- Consumes: `EstimateChunkMemoryBytes`, `AppendChunkRows`, `PipelineExecutor::TakeResultChunks` (Task 2), `wire_detail::AppendDataChunkRows`.
- Produces:
  - `QueryResult::chunks`, `QueryResult::TotalRowCount() const noexcept`
  - `PgWire::SendQueryResult` & `wire_async::SendQueryResult` direct chunk encoding
  - `Session::Portal` chunk-backed materialized state with `std::unique_ptr<MemoryTracker> materialized_tracker` released on EOF / `ClosePortal` / re-bind / abort.

- [ ] **Step 1: Write failing unit test in `tests/unit/phase5_5a_test.cpp`**

Add `Phase55aTest.PgWireChunkZeroCopyParityAndMaterializedPortalCleanup` (Review Focus #2):
- Builds identical `QueryResult` once with `chunks` and once with `rows` (covering `INT4`, `TEXT`, `NUMERIC`, `TIMESTAMPTZ` with non-UTC timezone, `ARRAY`, `NULL`) and asserts byte-for-byte identical wire bytes emitted by `PgWire::SendQueryResult` over a `socketpair()`.
- Opens an in-txn streaming portal, triggers `MaterializeSuspendedInTxnPortals()` via interleaved DML, asserts `portal.materialized_result` is tracked (`db->memory_manager()->CurrentBytes() > 0` while suspended), fetches via `FetchPortalWireBatch` to EOF, asserts `CurrentBytes() == 0` immediately at EOF (even before `ClosePortal()`), and asserts re-executing the exhausted portal returns 0 rows + `SELECT <N>` command tag.

- [ ] **Step 2: Verify RED compile failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4` -> FAIL.

- [ ] **Step 3: Implement chunk-backed `QueryResult`, wire encoding, and memory-tracked materialized `Portal`s**

Follow Spec §4.1.3:
- Add `chunks` and `TotalRowCount()` to `QueryResult`; update `session.cpp:2062` (`command_tag`) and all 4 logging sites (`session.cpp:1222`, `session_extended.cpp:755, 1097`, `session_streaming.cpp:799`).
- Update `PgWire::SendQueryResult` and `wire_async::SendQueryResult` to emit directly via `AppendDataChunkRows` when `!res.chunks.empty()`.
- Update `Session::MaterializePortalStream` to coalesce into memory-tracked `chunks` (`local_tracker` moved into `live->second.materialized_tracker`), update `FetchPortalWireBatch` and `ExecutePortal` to slice `chunks` cleanly and release `chunks` + `materialized_tracker` upon reaching EOF (`!suspended`), and clear cursors + tracker on all bind/error/abort/savepoint paths.

- [ ] **Step 4: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase55aTest|PgWire|ExtendedWire|StreamingPortal|CteDagTest" --output-on-failure` (PASS)

- [ ] **Step 5: Commit Task 3**

```bash
git add src/server/session.hpp src/server/session.cpp src/server/session_streaming.cpp src/server/session_extended.cpp src/server/wire/pg_wire.hpp src/server/wire/pg_wire.cpp tests/unit/phase5_5a_test.cpp
git commit -m "feat(server): stream chunk-backed QueryResult and materialized Portals directly to PG Wire with memory tracking"
```

---

### Task 4: `MinMaxState::dynamic_bytes`, Byte-and-Row-Bounded Paged Spill & LRU `WindowPageCache` in `PhysicalWindowOperator`

**Files:**
- Modify: `src/function/aggregate_functions.cpp` (add `.dynamic_bytes` to `MinMaxState`)
- Modify: `src/execution/operators/window_setop_operators.hpp`
- Modify: `src/execution/operators/window.cpp`
- Test: `tests/unit/phase5_5a_test.cpp`

**Interfaces:**
- Consumes: `EstimateChunkMemoryBytes`, `MemoryTracker::EffectiveWorkMemBytes()` (Tasks 1–2), `SequentialSpillFile::NewRangeReader`.
- Produces:
  - `MinMaxState` `.dynamic_bytes` reporting heap bytes for varlen `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT`.
  - `WindowPageMeta`, `FlushActiveSpillPage()`, sliced `SpillActivePartition()`, collision-free parallel worker spill prefixes, and `WindowPageCache` (single-representation `DataChunk` LRU cache with `PinnedPageGuard` and `MemoryTracker` accounting).

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_5a_test.cpp`**

Add `Phase55aTest.MinMaxDynamicBytesAndWindowPagedSpillWideRowSlicing` (Review Focus #3):
- Verifies `MIN`/`MAX` aggregate functions report non-zero `dynamic_bytes` for `TEXT` (10 KiB string) and `0` for fixed-width `INT4`.
- Verifies `PhysicalWindowOperator` spilling a partition with wide 16 KiB `TEXT` rows under `work_mem = 64 KiB` produces byte-bounded pages (`min = 1` row, no 64-row page blowup) and cleans up all `.spill` files with `MemoryManager::CurrentBytes() == 0`.

- [ ] **Step 2: Verify RED test/build failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "Phase55aTest.MinMaxDynamicBytes" --output-on-failure` -> FAIL (`dynamic_bytes == nullptr`).

- [ ] **Step 3: Implement `MinMaxState::dynamic_bytes`, paged spill slicing, and `WindowPageCache`**

Follow Spec §4.3.1–§4.3.2:
- Add `MinMaxDynamicBytes` callback on `MIN` / `MAX` in `src/function/aggregate_functions.cpp`.
- Add `WindowPageMeta`, `FlushActiveSpillPage()`, mid-partition slicing inside `SpillActivePartition()`, trailing page flush in `PreparePartitionForEmit()`, atomic worker spill prefix counter for `CloneForWorker()`, and `WindowPageCache` + `PinnedPageGuard` in `window_setop_operators.hpp` and `window.cpp`.

- [ ] **Step 4: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase55aTest|Window" --output-on-failure` (PASS)

- [ ] **Step 5: Commit Task 4**

```bash
git add src/function/aggregate_functions.cpp src/execution/operators/window_setop_operators.hpp src/execution/operators/window.cpp tests/unit/phase5_5a_test.cpp
git commit -m "feat(exec): add MinMax dynamic_bytes, byte-bounded Window paged spill slicing and LRU WindowPageCache"
```

---

### Task 5: Out-of-Core Block-Paged Sliding Window Evaluator (`PreparePagedSpilledPartition`, `PageSegmentTree` & `EmitNextPagedSpilledBatch`)

**Files:**
- Modify: `src/execution/operators/window_setop_operators.hpp`
- Modify: `src/execution/operators/window.cpp`
- Test: `tests/unit/phase5_5a_test.cpp`

**Interfaces:**
- Consumes: `WindowPageMeta`, `WindowPageCache`, `PinnedPageGuard`, `MinMaxState::dynamic_bytes` (Task 4).
- Produces:
  - Complete out-of-core `PreparePagedSpilledPartition()` + `EmitNextPagedSpilledBatch()` replacing the full-partition RAM reload at `window.cpp:2343-2376`.

- [ ] **Step 1: Write failing comprehensive parity & bounded-RAM tests in `tests/unit/phase5_5a_test.cpp`**

Add `Phase55aTest.OutOfCoreBlockPagedSlidingWindowFullParityAndBoundedRam` (Review Focus #3 & #4):
- Tests `work_mem = 64 KiB` (paged out-of-core) vs `work_mem = 64 MiB` (in-memory) row-for-row parity over 4,000+ row spilled partitions across:
  - Narrow & wide multi-page `ROWS BETWEEN ...` (`SUM`, `AVG`, `MIN`/`MAX(wide_text)`, `STRING_AGG`, `ARRAY_AGG`, `FILTER (WHERE ...)`)
  - `GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING` with cross-page peer groups and a constant multi-page peer group (`ORDER BY const`, verifying zero lookahead thrashing)
  - `RANGE` (numeric `INT4`/`FLOAT8` with `NaN` & `+/-Inf`, temporal `DATE`/`TIMESTAMP`, `ASC`/`DESC`, `NULLS FIRST`/`LAST`, mixed-NULL boundary pages)
  - All 4 `EXCLUDE` modes (`NO_OTHERS`, `CURRENT_ROW`, `GROUP`, `TIES`)
  - `LAG`/`LEAD` (arbitrary cross-page offset + default), `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE` (`22014`), `RANK`/`DENSE_RANK`/`PERCENT_RANK`/`CUME_DIST`/`NTILE` (`2201G`), dynamic per-row offset errors (`22013`)
  - Early `LIMIT` termination cleanup
  - **Strict Bounded-RAM Proof**: asserts `MemoryManager::PeakBytes()` during spilled sliding window evaluation is strictly `< 50%` of the full-partition in-memory `PeakBytes()`, `MemoryManager::CurrentBytes() == 0`, and 0 leftover `.spill` files!

- [ ] **Step 2: Run test to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ./build/rocksql_unit_tests --gtest_filter=Phase55aTest.OutOfCoreBlockPagedSlidingWindowFullParityAndBoundedRam` -> FAIL (currently reloads full partition, failing the bounded `PeakBytes()` assertion!).

- [ ] **Step 3: Implement `PreparePagedSpilledPartition()`, `PageSegmentTree`, and `EmitNextPagedSpilledBatch()` in `window.cpp` and remove full-partition reload**

Follow Spec §4.3.3–§4.3.4:
- Pass 1 sequential page scan building `crossing_peer_bounds_` (`O(P)` entries), global `[global_non_null_begin_, global_non_null_end_)`, per-page `(first_non_null_range_val, last_non_null_range_val, non_null_begin, non_null_end)` with RockSQL's exact `NaN > +Inf` comparator, and shared-budget `page_seg_trees_` (`<= total_summary_budget = eff_wm / 4`, falling back cleanly per-window on budget breach).
- `EmitNextPagedSpilledBatch()` emitting 1 page per call with max-2 pinned pages (`PinnedPageGuard`), evaluating all 11 dedicated functions, `ROWS`/`GROUPS`/`RANGE` bounds, all 4 `EXCLUDE` modes, dynamic per-row offsets, and `PageSegmentTree` left-to-right interior combines + partial page edge scans.
- Remove the old full-partition reload loop (`window.cpp:2343-2376`) and wire `ResetEmitState()` / `Close()` to destroy `paged_cache_` and `page_seg_trees_` strictly before `emit_spill_file_.Reset()`.

- [ ] **Step 4: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase55aTest|Window" --output-on-failure` (PASS)

- [ ] **Step 5: Commit Task 5**

```bash
git add src/execution/operators/window_setop_operators.hpp src/execution/operators/window.cpp tests/unit/phase5_5a_test.cpp
git commit -m "feat(exec): replace Window spilled partition reload with out-of-core block-paged sliding evaluator"
```

---

### Task 6: Phase 5.5a Integration & Live Wire E2E Suites, Roadmap Update & Full Verification Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_5a_integration_test.cpp`)
- Create: `tests/integration/phase5_5a_integration_test.cpp`
- Create: `tests/e2e/test_phase5_5a_zero_copy_mem_disk_window.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`

- [ ] **Step 1: Create `tests/integration/phase5_5a_integration_test.cpp` and register in `CMakeLists.txt`**

Cover:
1. `ConcurrentSessionsCooperativeMemoryArbitration`: 4 concurrent `Session`s running heavy `Sort`, `HashAgg`, and `HashJoin` under tight `DbConfig::max_query_memory_bytes = 512 KiB`, asserting exact results, cooperative spilling without starvation, and `db->memory_manager()->CurrentBytes() == 0`.
2. `SuspendedPortalChunkMaterializationWireAndEofCleanup`: open in-txn portal, interleave DML/GUC triggering `MaterializeSuspendedInTxnPortals()`, stream via `FetchPortalWireBatch` to EOF, verify re-execute returns 0 rows + tag, and assert `db->memory_manager()->CurrentBytes() == 0`.
3. `OutOfCoreBlockPagedWindowSqlParityAndParallelSpill` (Review Focus #5): full SQL parity (`work_mem = '64KB'` vs `'64MB'`, both `DOP = 1` and `DOP = 4` parallel `CloneForWorker`) across `ROWS`, `GROUPS`, `RANGE` (numeric & temporal + `NULL` + `NaN`), `EXCLUDE` (`CURRENT_ROW`/`GROUP`/`TIES`), `LAG`/`LEAD`/`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`, `STRING_AGG`/`MAX(wide_text)`, verifying `EXPLAIN ANALYZE` reports `spill=` and `CurrentBytes() == 0`.

- [ ] **Step 2: Create `tests/e2e/test_phase5_5a_zero_copy_mem_disk_window.py`**

Live `rocksql-server` (`--max-query-memory`) tests via `psycopg`:
- Large multi-chunk result set delivery + timezone-aware `TIMESTAMPTZ`.
- Suspended server-side portal + interleaved DML materialization & resume.
- Concurrent multi-connection heavy analytical queries under tight `--max-query-memory`.
- Spilled sliding/navigation/`RANGE`/`GROUPS`/`EXCLUDE` SQL window queries under `work_mem = '64KB'`.

- [ ] **Step 3: Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`**

Check off the 3 Phase 5.5a Master Capability Checklist items (lines 71–73) and mark Phase 5.5a `[x] Done` in the Progress Ledger (line 171).

- [ ] **Step 4: Build, test, and commit Task 6**

Run:
- `cmake --build build -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase55aIntegrationTest" --output-on-failure` (PASS)
- `ROCKSQL_SERVER_BIN=/Users/by291/devel/cpp/rocksql/build/rocksql-server .venv/bin/pytest -v tests/e2e/test_phase5_5a_zero_copy_mem_disk_window.py` (PASS)

```bash
git add CMakeLists.txt tests/integration/phase5_5a_integration_test.cpp tests/e2e/test_phase5_5a_zero_copy_mem_disk_window.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "feat(exec): add Phase 5.5a integration/E2E suites and mark roadmap 5.5a done"
```

- [ ] **Step 5: Independent `pro` Whole-Branch Code Review & Final Verification Gate**

Dispatch a fresh `research` subagent (`Model: "pro"`) to audit the full Phase 5.5a branch against Spec, Plan, and all 5 Review Focus items; fix any Critical/Important findings in one TDD pass and commit locally; then strictly AFTER the final commit run:
1. `rg -n "dynamic_cast" src/execution/pipeline.cpp` -> **0 matches**
2. `cmake --build build -j 4` -> **0 warnings / 0 errors**
3. `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> **100% PASS**
4. `ctest --test-dir build -L e2e --output-on-failure` -> **100% PASS**
