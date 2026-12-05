# Phase 5.1b Implementation Plan: MVCC `MultiGet`, Batched Index Lookup (`BKA-INLJ`), Two-Stage Scan Late Materialization & PK-Prefix RF Range Narrowing

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate row-at-a-time RocksDB storage lookups and eager wide-column scan decoding by implementing MVCC Prefix Bloom Filter + `Transaction::MultiGet`, batched lookups in `PhysicalIndexScan` / `PhysicalMultiIndexScan`, chunk-level BKA in `IndexNestedLoopProbeOp`, and PK-prefix RF range narrowing + two-stage late materialization (RF + fused pure `PhysicalFilter`) in `PhysicalSeqScan`.

**Architecture:**
- `RocksEngine` (`src/storage/rocks_engine.{hpp,cpp}`) registers a 10-bits/key prefix Bloom filter keyed on `MvccLogicalKeyPrefixTransform` (`src.size() > KeyCodec::kMvccTimestampBytes`), strictly separating `NewDataIterator()` (`total_order_seek = true; prefix_same_as_start = false;`) from `NewPointDataIterator()` (`total_order_seek = false; prefix_same_as_start = true; iterate_upper_bound = nullptr;`).
- `Transaction::MultiGet()` (`src/txn/txn.{hpp,cpp}`) resolves SSI point locks + RYOW `write_buffer_`, sorts & deduplicates RocksDB-bound keys, and seeks all of them through one shared `NewPointDataIterator()`.
- `PhysicalIndexScan` & `PhysicalMultiIndexScan` batch point lookups and non-covering base-table fetches via `Transaction::MultiGet()` in exact index order; `PhysicalIndexScan::BatchPointLookup()` powers chunk-level BKA inside `IndexNestedLoopProbeOp`.
- `PhysicalSeqScan` tightens RocksDB `[start_key, end_key)` bounds from leading-PK Min/Max RFs (including parallel Mode A split-key clipping and empty-intersection short-circuit) and executes two-stage column-subset decoding (`DecodeLiveRowColumnsToChunk`) for both Runtime Filters and EXPLAIN-preserving fused pure `PhysicalFilter` predicates, keeping disjoint `scan_ms` / `filter_eval_ms` telemetry.

**Tech Stack:** C++20, RocksDB `11.8.1` (`SliceTransform`, `BlockBasedTableOptions`, `NewBloomFilterPolicy`), GoogleTest, Python `pytest` + `psycopg`, CMake + Ninja (`-Wall -Wextra -Wpedantic`).

**Repository Code Style Mandate:** Strictly preserve clean logical blank lines separating distinct logical phases/guards and write thorough comments explaining MVCC/SSI/RocksDB invariants, ownership, and edge cases.

**Design Spec:** [2026-12-05-p5-1b-mvcc-multiget-bka-late-mat-design.md](../specs/2026-12-05-p5-1b-mvcc-multiget-bka-late-mat-design.md)

---

### Task 1: `cf_data` MVCC Prefix Bloom Filter, Safe Iterator Split & `Transaction::MultiGet`

**Files:**
- Modify: `src/storage/key_codec.hpp` (`KeyCodec::kMvccTimestampBytes = 8`)
- Modify: `src/storage/rocks_engine.{hpp,cpp}` (`MvccLogicalKeyPrefixTransform`, `cf_data` BlockBasedTable Prefix Bloom, `NewDataIterator` forced `total_order_seek = true`, `NewPointDataIterator`)
- Modify: `src/txn/txn.{hpp,cpp}` (`Transaction::MultiGet`, switch `Get` / `GetIncludingStatement` / `GetLatestCommittedRow` to `NewPointDataIterator()` dropping `iterate_upper_bound`)
- Modify: `CMakeLists.txt` (register `tests/unit/phase5_1b_storage_exec_test.cpp` under `rocksql_unit_tests`)
- Create: `tests/unit/phase5_1b_storage_exec_test.cpp`

**Interfaces:**
- Consumes: `RocksEngine`, `KeyCodec`, `RowCodec`, `TxnWriteBuffer::FindCommitted`, `SsiManager::OnReadPoint`
- Produces:
  - `KeyCodec::kMvccTimestampBytes = 8`
  - `RocksEngine::NewPointDataIterator(const rocksdb::ReadOptions& opts = {}) const`
  - `Transaction::MultiGet(std::span<const std::string_view> logical_keys) const`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_1b_storage_exec_test.cpp`**

Register `tests/unit/phase5_1b_storage_exec_test.cpp` in `CMakeLists.txt` (`rocksql_unit_tests`) and add tests:
1. `Phase51bTest.PrefixBloomPointAndRangeIteratorsAcrossFlushedSsts`:
   - Flush multiple SSTs into `cf_data` via `CompactData()` / `Flush`, reopen DB, verify `NewPointDataIterator()` finds exact MVCC versions and skips missing keys while `NewDataIterator()` scans full forward and backward (`SeekToLast()`) ranges cleanly across SSTs.
2. `Phase51bTest.TransactionMultiGetMvccRyowTombstoneDuplicateAndSsi`:
   - Empty batch, missing keys, duplicate keys (mapped to identical results in exact caller order), MVCC snapshot isolation (`commit_ts <= read_ts`), RYOW Put + Delete tombstone shadowing (both in-memory and spilled `write_buffer_`), savepoint rollback visibility, and `SERIALIZABLE` SSI `40001` conflict parity against `Transaction::Get()`.

- [ ] **Step 2: Run build to verify RED compile failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`MultiGet`, `NewPointDataIterator`, `kMvccTimestampBytes` not defined).

- [ ] **Step 3: Implement `kMvccTimestampBytes`, `MvccLogicalKeyPrefixTransform`, `NewPointDataIterator`, and `Transaction::MultiGet`**

1. Add `static constexpr size_t kMvccTimestampBytes = 8;` to `KeyCodec` (`src/storage/key_codec.hpp`).
2. Implement `MvccLogicalKeyPrefixTransform` (`Name()`, `InDomain(src.size() > 8)`, `Transform(src[0 .. size-8))`, `SameResultWhenAppended() = false`) and attach 10-bits/key prefix Bloom filter (`whole_key_filtering = false`) on `cf_data_options` in `RocksEngine::Open()`.
3. Enforce `total_order_seek = true; prefix_same_as_start = false;` inside `RocksEngine::NewDataIterator()` and implement `RocksEngine::NewPointDataIterator()` with `total_order_seek = false; prefix_same_as_start = true; iterate_upper_bound = nullptr;`.
4. Switch `Transaction::Get()`, `Transaction::GetIncludingStatement()`, and `Transaction::GetLatestCommittedRow()` to `engine_->NewPointDataIterator()` (removing `upper_bound` / `iterate_upper_bound`).
5. Implement `Transaction::MultiGet(std::span<const std::string_view> logical_keys)` with SSI `OnReadPoint`, RYOW `write_buffer_.FindCommitted`, sorted & deduplicated single-iterator MVCC seeks, explicit null-iterator & malformed-`DecodeMvccKey` `INTERNAL_ERROR` checks, and tombstone suppression.

- [ ] **Step 4: Build & verify unit + storage/txn tests pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase51b|TxnWriteBuffer|MvccGc|SerializableSsi|TxnSavepoint|TxnConcurrency|LargeTxnSpill" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/storage/ src/txn/ tests/unit/phase5_1b_storage_exec_test.cpp
git commit -m "feat(storage,txn): add cf_data MVCC prefix Bloom filter and Transaction::MultiGet"
```

---

### Task 2: Batched `MultiGet` Lookups in `PhysicalIndexScan` & `PhysicalMultiIndexScan` + Chunk-Level `BKA-INLJ`

**Files:**
- Modify: `src/execution/pipeline.{hpp,cpp}` (`PipelineTelemetryTable::IncrementLoops(node, delta = 1)`)
- Modify: `src/execution/operators/scan_operators.hpp` (`PhysicalIndexScan::kNoMatch`, `IsSinglePointLookupSpec`, `BatchPointLookup`, reusable `batch_pk_keys_`)
- Modify: `src/execution/operators/index_scan.cpp` (batched `GetDataPointLookup`, batched non-covering `GetDataRangeScan`, `IsSinglePointLookupSpec`, `BatchPointLookup`)
- Modify: `src/execution/operators/multi_index_scan.cpp` (batched `MultiGet` base-table fetch in `GetData`)
- Modify: `src/execution/operators/join_operators.hpp` (`IndexNestedLoopProbeOp` BKA state `bka_outer_to_inner_`)
- Modify: `src/execution/operators/index_nested_loop_join.cpp` (chunk-level BKA fast path in `IndexNestedLoopProbeOp::Execute`)
- Modify: `tests/unit/phase5_1b_storage_exec_test.cpp`

**Interfaces:**
- Consumes: `Transaction::MultiGet`, `PhysicalIndexScan`
- Produces:
  - `PipelineTelemetryTable::IncrementLoops(const PhysicalPlanNode* node, uint64_t delta = 1)`
  - `PhysicalIndexScan::IsSinglePointLookupSpec() const noexcept`
  - `PhysicalIndexScan::BatchPointLookup(eq_key_vecs, outer_count, out_inner_chunk, out_outer_to_inner_row, out_total_hits = nullptr)`
  - Batched `GetDataPointLookup`, `GetDataRangeScan`, `PhysicalMultiIndexScan::GetData`, and `IndexNestedLoopProbeOp` BKA path

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_1b_storage_exec_test.cpp`**

Add tests covering:
1. `Phase51bTest.BatchedIndexScanAndMultiIndexScanPreserveOrderAndErrors`:
   - PK `IN (...)` multi-point lookup (`ASC` & `DESC`), non-covering secondary index range scan (`ASC` & `DESC`), and `PhysicalMultiIndexScan` (`BITMAP_OR` / `BITMAP_AND`) verifying exact ordered results, RYOW visibility, and missing-row `INTERNAL_ERROR`.
2. `Phase51bTest.BkaInljAllJoinTypesDuplicatesNullsResidualsAndSmallOutputCap`:
   - `IndexNestedLoopProbeOp` BKA across `INNER`, `LEFT`, `SEMI`, `ANTI` on PK, covering unique secondary index, and non-covering unique secondary index; tests duplicate outer keys (verifying `EXPLAIN ANALYZE` `loops == outer_rows` and `actual_rows == total_hits`, NOT deduplicated count), NULL outer keys, `output_outer_first = false`, `inner_residual_filter`, `residual_condition`, and small `output->capacity()` triggering `HAVE_MORE_OUTPUT` re-entry cleanly.

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`IsSinglePointLookupSpec` / `BatchPointLookup` / `IncrementLoops(node, delta)` not defined).

- [ ] **Step 3: Implement batched index scans and chunk-level BKA-INLJ**

1. Extend `PipelineTelemetryTable::IncrementLoops(node, uint64_t delta = 1)`.
2. Upgrade `PhysicalIndexScan::GetDataPointLookup` (PK & unique secondary covering/non-covering) and `GetDataRangeScan` (non-covering secondary range) and `PhysicalMultiIndexScan::GetData` to batch lookups via `txn_->MultiGet()` while preserving exact `ASC`/`DESC` order and missing-row `INTERNAL_ERROR` checks.
3. Implement `PhysicalIndexScan::IsSinglePointLookupSpec()` (checking `table_ != nullptr`, `rf_probes_.empty()`, single full-key point range, `!table_->has_hidden_rowid` for PK or `is_unique` for secondary) and `PhysicalIndexScan::BatchPointLookup()` (enforcing all `GetData()` preconditions, deduplicating keys, issuing 1 or 2 `MultiGet` batches, checking missing base rows, and computing `total_hits`).
4. Implement the chunk-level BKA path in `IndexNestedLoopProbeOp::Execute()` (vectorized `EvaluateInnerFilter`, exact `loops` & `total_hits` telemetry, `HAVE_MORE_OUTPUT` re-entry bounded by `std::min(output->capacity(), kStandardVectorSize)`).

- [ ] **Step 4: Build & verify index/INLJ/AQE tests pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase51b|Inlj|MultiRange|DmlIndex|JoinExec|Phase45a|Phase45b|SortElim|ReverseScan" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/ tests/unit/phase5_1b_storage_exec_test.cpp
git commit -m "feat(exec): batch index lookups via MultiGet and add chunk-level BKA-INLJ"
```

---

### Task 3: Two-Stage Scan Late Materialization (`RF` + Fused Pure `PhysicalFilter`) & PK-Prefix RF Range Narrowing

**Files:**
- Modify: `src/execution/tuple_utils.{hpp,cpp}` (`ProjectedColumnTarget`, `DecodeLiveRowColumnsToChunk` sharing cell decoder with `DecodeLiveRowToChunk`)
- Modify: `src/execution/operators/scan_operators.hpp` (`PhysicalSeqScan` & `SeqScanGlobalState` additions: `table_col_idx` on `ActiveRuntimeFilter`, `pushed_filter`, `filter_plan_node`, `preserve_order`, late-mat plan fields & accessors)
- Modify: `src/execution/operators/seq_scan.cpp` (`ComputeNarrowedTableRange`, Mode A split-key clipping, `BuildLateMatPlan`, two-stage & single-stage fallback decoding in sequential & parallel Mode A/B, disjoint `scan_ms` vs `filter_eval_ms` `AddStatsBatch` telemetry)
- Modify: `src/execution/pipeline_builder.cpp` (`IsFilterSafeForSeqScanFusion`, EXPLAIN-preserving `FILTER(SEQ_SCAN)` fusion setting `*out_source_plan = nullptr`)
- Modify: `src/execution/pipeline.cpp` (`CanParallelizePipeline` checking `seq_scan->preserve_order()`, `ExecuteParallel` recording `RecordWorkersUsed` on both `scan_plan_node` and `pushed_filter_plan_node`)
- Modify: `tests/unit/phase5_1b_storage_exec_test.cpp`

**Interfaces:**
- Consumes: `RowCodec::ForEachProjectedCell`, `ExpressionExecutor::Select`, `RuntimeFilterState`, `KeyCodec::EncodeValueAsc`
- Produces:
  - `ProjectedColumnTarget` + `DecodeLiveRowColumnsToChunk(...)`
  - PK-prefix Min/Max RF range narrowing in sequential & parallel `PhysicalSeqScan`
  - Two-stage late materialization (RF + EXPLAIN-preserving fused pure `PhysicalFilter`) in sequential & parallel `PhysicalSeqScan`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_1b_storage_exec_test.cpp`**

Add tests covering:
1. `Phase51bTest.DecodeLiveRowColumnsToChunkAllThirteenTypesAndEmptyTargets`:
   - Split a 13-type row (including `NULL`s, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`) into early/late `ProjectedColumnTarget` subsets and verify bit-for-bit parity with `DecodeLiveRowToChunk`, plus empty-targets header validation & corrupt-header error propagation.
2. `Phase51bTest.SeqScanPkPrefixRangeNarrowingAndDisjointEmptyShortCircuit`:
   - Table with composite PK `(pk0, pk1)` across flushed multi-SST levels: verify single-RF Min/Max narrowing preserves all composite `pk1` suffixes sharing `pk0 == max_val`, disjoint multi-RF bounds (`min > max`) short-circuit with 0 seeks in BOTH sequential `GetData()` and parallel `CreateGlobalState()`, and parallel Mode A clips split keys cleanly within `(narrowed_start, narrowed_end)`.
3. `Phase51bTest.SeqScanTwoStageLateMaterializationRfFilterAndFallback`:
   - Test RF-only late materialization (verifying `early_targets` are sliced unconditionally when `pushed_filter_ == nullptr`), fused `PhysicalFilter` late materialization (verifying disjoint `scan_node` vs `filter_node` `actual_rows` & `elapsed_ms`), zero-column pure filter (`WHERE 1 = 0`, `early_targets_.empty()`), and runtime fallback when `active_rfs_` + `pushed_filter_` cover 100% of projected columns (verifying `pushed_filter_` is STILL evaluated!).

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`ProjectedColumnTarget` / `DecodeLiveRowColumnsToChunk` / new `PhysicalSeqScan` constructor args not defined).

- [ ] **Step 3: Implement `DecodeLiveRowColumnsToChunk`, PK-prefix RF narrowing, and two-stage late materialization**

1. Extract shared cell decoder in `src/execution/tuple_utils.cpp` and implement `DecodeLiveRowColumnsToChunk()` (validating row header even when `targets.empty()`).
2. Add `table_col_idx` to `PhysicalSeqScan::ActiveRuntimeFilter`; implement `ComputeNarrowedTableRange()` (supporting all 12 `SupportsMinMax` types including `INTERVAL`, skipping `has_hidden_rowid` tables, short-circuiting disjoint bounds in BOTH sequential `GetData()` and parallel `CreateGlobalState()`, and clipping Mode A `split_keys` to `(narrowed_start, narrowed_end)`).
3. Implement `BuildLateMatPlan()` (called AFTER RF resolution in both sequential `GetData()` and parallel `CreateGlobalState()`), Path A (two-stage with unconditional `early_targets` slicing + `surviving_raw_idx` tracking + Stage 2 decode), Path B (single-stage fallback that ALWAYS evaluates `pushed_filter_` when non-null), disjoint `scan_ms` vs `filter_eval_ms` flushed via `AddStatsBatch` in `Close()` (unconditionally even on 0-row non-short-circuited scans), and `raw_batch_` cleanup in `Close()`.
4. Wire `IsFilterSafeForSeqScanFusion` in `src/execution/pipeline_builder.cpp` (setting `*out_source_plan = nullptr` on fusion), and update `Pipeline::CanParallelizePipeline()` (`seq_scan->preserve_order()`) and `Pipeline::ExecuteParallel()` (`RecordWorkersUsed` on both `scan_plan_node` and `pushed_filter_plan_node`).

- [ ] **Step 4: Build & verify scan/filter/parallel/RF/EXPLAIN tests pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase51b|ParallelRuntimeFilter|StreamingPipeline|StreamingPortal|PlannerExplain|Phase45b|EmbeddedCore|SortElim" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/ tests/unit/phase5_1b_storage_exec_test.cpp
git commit -m "feat(exec): add SeqScan two-stage late materialization and PK-prefix RF range narrowing"
```

---

### Task 4: Integration Suite, Live Wire E2E, Roadmap Ledger Sync, `pro` Whole-Branch Review & Final Verification Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_1b_integration_test.cpp`)
- Create: `tests/integration/phase5_1b_integration_test.cpp`
- Create: `tests/e2e/test_phase5_1b_storage_exec.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (mark **5.1b** `[x] Done` with spec/plan links and check off the 5 completed Phase 5.1b capability checklist items)

**Interfaces:**
- Consumes: All Task 1–3 deliverables through `Database`/`Session` SQL and live PostgreSQL v3 wire protocol.
- Produces: Complete integration/E2E regression coverage + updated Phase 5 Master Ledger.

- [ ] **Step 1: Write `tests/integration/phase5_1b_integration_test.cpp` and `tests/e2e/test_phase5_1b_storage_exec.py`**

Cover end-to-end SQL scenarios:
1. Batched `PhysicalIndexScan` (PK `IN (...)`, non-covering secondary `ASC`/`DESC` with `ORDER BY` sort elimination), `PhysicalMultiIndexScan` (`BITMAP_OR` / `BITMAP_AND`), and `BKA-INLJ` (`INNER`/`LEFT`/`SEMI`/`ANTI` + `AdaptiveInljProbeOp`, duplicate & NULL outer keys, RYOW writes/deletes, `SERIALIZABLE` SSI `40001` conflict detection, zero `MemoryManager` leaks).
2. `PhysicalSeqScan` two-stage late materialization on wide `TEXT`/`JSONB`/`BYTEA` tables (both fused `WHERE` and HashJoin RF, sequential & parallel `max_parallel_workers_per_gather = 4`, streaming portal `ExecutePortal` + early `ClosePortal`, zero-column `WHERE 1 = 0`, and exact `EXPLAIN ANALYZE` `actual rows`, `workers=`, and `rf_filtered=` parity).
3. PK-prefix Min/Max RF range narrowing across flushed multi-SST tables (sequential + parallel Mode A & Mode B, composite PK, `INTERVAL` / `INT4` / `TEXT` PKs) verifying exact parity with `enable_runtime_filter = off`.
4. Live wire `psycopg` E2E (`tests/e2e/test_phase5_1b_storage_exec.py`): BKA-INLJ, batched secondary/multi-index scans, wide-table `WHERE` + Join RF late materialization, PK-prefix RF narrowing, and `EXPLAIN ANALYZE` parity.

- [ ] **Step 2: Update Roadmap Ledger & run Phase 5.1b suites**

Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` to mark **5.1b** `[x] Done` with spec/plan links and check off all 5 Phase 5.1b Master Capability Checklist items.

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase51b" -j 4 --output-on-failure && .venv/bin/pytest tests/e2e/test_phase5_1b_storage_exec.py -v`
Expected: PASS (0 warnings).

- [ ] **Step 3: Commit integration/E2E suites & ledger update**

```bash
git add CMakeLists.txt tests/integration/phase5_1b_integration_test.cpp tests/e2e/test_phase5_1b_storage_exec.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "test(exec): add Phase 5.1b integration/E2E suites and mark roadmap 5.1b complete"
```

- [ ] **Step 4: Run independent `pro` whole-branch code review (`<plan-base>..HEAD`) and single TDD hardening pass (if findings exist)**

- Dispatch a fresh `pro` reviewer subagent to audit the entire Phase 5.1b diff against the spec, MVCC/RYOW/SSI/RocksDB safety, concurrency, error/cancel cleanup, and repository code style (logical blank lines & detailed comments).
- Fix any valid findings in one hardening commit.

- [ ] **Step 5: Run final full verification gate strictly AFTER the final edit**

- `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
- `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
- `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
