# Sidecar Scan Helper Unification Implementation Plan (Phase 5)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract the duplicated MVCC catch-up, batched `MultiGet` verification, vectorized residual-filter evaluation, RYOW overlay scanning, batched exact fallback scanning, and result-chunk emission scaffolding from `PhysicalVectorIndexScan`, `PhysicalBm25IndexScan`, and `PhysicalTrigramIndexScan` into one zero-overhead shared `SidecarScanHelper` module (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`).

**Architecture:** Introduce `rocksql::sidecar_scan` inside `src/execution/operators/sidecar_scan_helper.{hpp,cpp}` (compiled inside `rocksql_execution`) with out-of-line helpers for heavy shared paths (`BuildSidecarScanSchema`, `EvalScalarOnce`, `PrepareSidecarScanPrefix`, `EvaluateResidualFilterBatch`, `VerifyAndFetchBaseRows`) and zero-allocation inline templates for manager-agnostic catch-up, per-row/per-batch callbacks, Top-K finalization, and result-chunk emission (`TryCatchUpSidecar`, `ScanUncommittedTableRows`, `RunFullTableFallbackScan`, `FinalizeTopKResults`, `EmitSidecarResultBatch`). Keep `sidecar_scan_helper.{hpp,cpp}` completely free of `vector_index/`, `text_index/`, and `columnar/` includes and private to the three sidecar scan operator `.cpp` TUs so compile boundaries and `txn/txn.hpp` fan-in remain strictly contained.

**Tech Stack:** C++20, Ninja + CMake (`rocksql_execution`, `rocksql_execution_tests`), GoogleTest, `ankerl::unordered_dense`, `/opt/homebrew/bin/clang-format`, `scripts/check_layer_deps.py`.

**Spec:** `docs/superpowers/specs/2026-12-14-architecture-consolidation-design.md` (Section 5.4.4, Section 6 Phase 5, Section 7)

---

## Global Constraints

- C++20 (`-Wall -Wextra -Wpedantic`), **0 compiler warnings across `src/`**, **0 `dynamic_cast<...>` across `src/`**, **0 module-level SCC cycles** (`python3 scripts/check_layer_deps.py`).
- Strict RockSQL formatting (`/opt/homebrew/bin/clang-format`, Google 80-col, logical blank lines, clear file/function comments; `cmake --build build --target format-check` PASS).
- `src/execution/operators/sidecar_scan_helper.{hpp,cpp}` has ZERO includes from `vector_index/`, `text_index/`, `columnar/`, `server/`, `ddl/`, `parser/`, `binder/`, `optimizer/`, or `<rocksdb/...>`.
- `src/execution/operators/sidecar_scan_helper.hpp` is private to `src/execution/operators/{sidecar_scan_helper,vector_index_scan,bm25_index_scan,trigram_index_scan}.cpp` (and its own unit test `tests/unit/sidecar_scan_helper_test.cpp`) — NEVER included by any `.hpp` header or `pipeline.hpp`/`pipeline_driver.hpp`.
- Zero per-row virtual dispatch or heap-allocated `std::function` callbacks inside `ScanUncommittedTableRows`, `VerifyAndFetchBaseRows`, or `RunFullTableFallbackScan`.
- Exact SQL parity preserved across all 3 sidecar scan operators: `ORDER BY ... NULLS LAST` tie-breaks (`finite < NaN < NULL` for vector, `DESC NULLS LAST` for BM25/trigram), nullable-column / `!require_match` fallback padding, `COUNT(*)` zero-column fast path, `SERIALIZABLE` SSI range locks, and cooperative `CheckCancelled()`.
- Grouped, descriptive conventional commits (never `phase5`/`phasexxx` commit messages).

---

## Review Focus

1. **BM25 corpus-IDF invariance under `residual_filter_` in exact fallback**: `PhysicalBm25IndexScan::ExecuteExactFallback` MUST accumulate table-wide `(live_docs, total_weighted_len, term_dfs)` from ALL live non-all-NULL rows in each batch BEFORE `EvaluateResidualFilterBatch` filters out non-matching rows; filtering first would silently corrupt Okapi BM25 IDF scores. *(Pinned by Task 2 `Bm25HybridIntegrationTest.*` + Task 1 `filter_inside_helper=false` unit test.)*
2. **Zero-column `COUNT(*)` fast path & empty `output_types_` chunk emission**: `VerifyAndFetchBaseRows` must skip `DecodeTableRow` when `allow_zero_col_fast_path && projected_col_indices.empty() && filter_exec == nullptr && !require_full_row`, and `EmitSidecarResultBatch` must set `chunk->SetCardinality(batch)` even when `output_types.empty()` so `COUNT(*)` filter scans return exact row counts. *(Pinned by Task 1 unit test + Task 2/3 BM25/Trigram `COUNT(*)` integration tests.)*
3. **RYOW tombstone (`DELETE`) superseding & O(1) clean-table fast path**: `ScanUncommittedTableRows` MUST insert every local key (both `PUT` and `DELETE`) into `*superseded_pks` before skipping `entry.is_delete` so deleted rows never resurrect from committed sidecar segments/deltas, and MUST return immediately without constructing a `TxnWriteBuffer` iterator when `!txn.HasWritesInPrefix(tbl_prefix)`. *(Pinned by Task 1 unit test + Task 2/3 RYOW integration tests.)*
4. **Historical `TRUNCATE` storage-generation mapping, `SERIALIZABLE` SSI range locks & cooperative cancellation**: `PrepareSidecarScanPrefix` must record `RecordStorageTableMapping(eff_storage_id, table.table_id)` whenever `eff_storage_id != table.table_id` (closing `PhysicalTrigramIndexScan`'s prior drift) and `RecordSsiReadRange` under `SERIALIZABLE`; `RunFullTableFallbackScan` must propagate `CheckCancelled()` every 256 rows and `iter->status()` at loop end. *(Pinned by Task 1 cancellation unit test + Task 2/3 MVCC/SSI/TRUNCATE integration tests.)*
5. **Compile-firewall isolation & zero hot-path overhead**: `sidecar_scan_helper.{hpp,cpp}` must never pull `vector_index/`, `text_index/`, or `columnar/` headers, must never be included from any `src/` header (enforced in `scripts/check_layer_deps.py`), and must use zero-allocation templates for per-row/per-batch callbacks. *(Pinned by Task 3 `check_layer_deps.py` firewall rule.)*

---

## File Structure

- **Create:**
  - `src/execution/operators/sidecar_scan_helper.hpp` — shared `rocksql::sidecar_scan` types, out-of-line declarations, and zero-allocation template helpers (`TryCatchUpSidecar`, `ScanUncommittedTableRows`, `RunFullTableFallbackScan`, `FinalizeTopKResults`, `EmitSidecarResultBatch`)
  - `src/execution/operators/sidecar_scan_helper.cpp` — out-of-line implementations (`BuildSidecarScanSchema`, `EvalScalarOnce`, `PrepareSidecarScanPrefix`, `EvaluateResidualFilterBatch`, `VerifyAndFetchBaseRows`)
  - `tests/unit/sidecar_scan_helper_test.cpp` — direct unit tests for MVCC/filter/zero-col `VerifyAndFetchBaseRows`, RYOW `ScanUncommittedTableRows`, batched/cancelled `RunFullTableFallbackScan`, `EmitSidecarResultBatch`, and `FinalizeTopKResults`
- **Modify:**
  - `CMakeLists.txt` (`rocksql_execution`, `rocksql_execution_tests`)
  - `src/execution/operators/vector_index_scan.hpp`, `src/execution/operators/vector_index_scan.cpp`
  - `src/execution/operators/bm25_index_scan.hpp`, `src/execution/operators/bm25_index_scan.cpp`
  - `src/execution/operators/trigram_index_scan.hpp`, `src/execution/operators/trigram_index_scan.cpp`
  - `scripts/check_layer_deps.py` (enforce `sidecar_scan_helper.hpp` private confinement and zero sidecar-engine header leaks)

---

### Task 1: Shared `SidecarScanHelper` Module & Unit Tests

**Files:**
- Create: `src/execution/operators/sidecar_scan_helper.hpp`
- Create: `src/execution/operators/sidecar_scan_helper.cpp`
- Create: `tests/unit/sidecar_scan_helper_test.cpp`
- Modify: `CMakeLists.txt` (`rocksql_execution` and `rocksql_execution_tests`)

**Interfaces:**
- Consumes: `catalog/catalog_types.hpp`, `catalog/table_row_codec.hpp`, `common/base/status.hpp`, `common/vector/data_chunk.hpp`, `execution/exec_context.hpp`, `execution/expression_executor.hpp`, `execution/operator_base.hpp`, `plan/physical_expr.hpp`, `storage/key_codec.hpp`, `storage/scan_options.hpp`, `txn/txn.hpp`, `txn/txn_iterator.hpp`.
- Produces (in `namespace rocksql::sidecar_scan`):
  - `uint64_t SaturatingAddU64(uint64_t a, uint64_t b) noexcept`
  - `struct SidecarScanSchema { std::vector<LogicalType> full_schema_types; std::vector<uint32_t> all_col_indices; std::vector<LogicalType> output_types; };`
  - `SidecarScanSchema BuildSidecarScanSchema(const TableCatalogEntry* table, std::span<const uint32_t> projected_col_indices, bool emit_metric_col)`
  - `struct SidecarResultRow { std::vector<Value> projected_vals; bool metric_is_null = false; double metric = 0.0; std::string logical_pk; };` (concrete row POD for unit tests; each scan operator keeps an identical private `ResultRow` in its `.hpp` so zero operator headers include `sidecar_scan_helper.hpp`)
  - `Result<Value> EvalScalarOnce(const PhysicalExpr& expr, const ExecContext* exec_ctx)`
  - `struct SidecarTablePrefix { uint32_t eff_storage_id = 0; std::string tbl_prefix; std::string tbl_upper; bool is_historical_generation = false; };`
  - `Result<SidecarTablePrefix> PrepareSidecarScanPrefix(const Transaction& txn, const TableCatalogEntry& table, bool record_ssi_if_serializable)`
  - `template <typename ManagerT, typename IndexT> Result<std::shared_ptr<IndexT>> TryCatchUpSidecar(ManagerT* mgr, uint32_t index_id, uint64_t expected_artifact_id, uint64_t read_ts, uint64_t timeout_ms, const SessionActivity* activity)`
  - `Status EvaluateResidualFilterBatch(ExpressionExecutor* filter_exec, std::span<const LogicalType> full_schema_types, std::span<const std::vector<Value>> decoded_rows, std::vector<uint32_t>* passing_pos, uint64_t* filter_rejected_out)`
  - `struct VerifiedBaseRowBatch { std::vector<size_t> candidate_indices; std::vector<std::vector<Value>> rows; bool zero_col_only = false; };`
  - `Status VerifyAndFetchBaseRows(const Transaction& txn, const TableCatalogEntry& table, std::string_view tbl_prefix, std::span<const std::string_view> candidate_pks, std::span<const LogicalType> full_schema_types, std::span<const uint32_t> all_col_indices, std::span<const uint32_t> projected_col_indices, ExpressionExecutor* filter_exec, bool require_full_row, bool allow_zero_col_fast_path, uint64_t* mvcc_filtered_out, uint64_t* filter_rejected_out, VerifiedBaseRowBatch* out)`
  - `template <typename PkSetT, typename OnLiveRowFn> Status ScanUncommittedTableRows(const Transaction& txn, const TableCatalogEntry& table, std::string_view tbl_prefix, std::string_view tbl_upper, std::span<const LogicalType> full_schema_types, std::span<const uint32_t> decode_cols, PkSetT* superseded_pks, OnLiveRowFn&& on_live_row)`
  - `template <typename OnBatchFn> Status RunFullTableFallbackScan(const Transaction& txn, const TableCatalogEntry& table, const ExecContext* exec_ctx, std::span<const LogicalType> full_schema_types, std::span<const uint32_t> all_col_indices, ExpressionExecutor* filter_exec, bool filter_inside_helper, uint64_t* filter_rejected_out, OnBatchFn&& on_batch)`
  - `template <typename RowT, typename Compare> void FinalizeTopKResults(std::vector<RowT>* rows, uint64_t limit, uint64_t offset, Compare&& comp)`
  - `template <typename RowT> SourceResult EmitSidecarResultBatch(std::span<const RowT> results, std::span<const LogicalType> output_types, std::span<const uint32_t> projected_col_indices, bool emit_metric_col, size_t* emit_pos, DataChunk* chunk)` (requires `RowT` to expose `.projected_vals`, `.metric_is_null`, `.metric`)

- [ ] **Step 1: Implement `src/execution/operators/sidecar_scan_helper.hpp` and `src/execution/operators/sidecar_scan_helper.cpp`**

  Create both files with clear RockSQL banners, logical blank lines, and detailed comments documenting each invariant:
  - `PrepareSidecarScanPrefix`: resolves `eff_storage_id = table.effective_storage_id_for_read_ts(txn.read_ts())`, calls `txn.RecordStorageTableMapping(eff_storage_id, table.table_id)` when `eff_storage_id != table.table_id`, encodes `tbl_prefix` and `tbl_upper`, sets `is_historical_generation = (eff_storage_id != table.effective_storage_id())`, and calls `txn.RecordSsiReadRange(tbl_prefix, tbl_upper)` when `record_ssi_if_serializable && txn.isolation_level() == IsolationLevel::SERIALIZABLE`.
  - `VerifyAndFetchBaseRows`: constructs full keys `tbl_prefix + pk`, executes batched `txn.MultiGet(key_views, kOltpScanReadOptions)`, takes the zero-column existence-only fast path when `allow_zero_col_fast_path && projected_col_indices.empty() && filter_exec == nullptr && !require_full_row`, otherwise decodes live rows with `all_col_indices` (when `filter_exec != nullptr || require_full_row`) or `projected_col_indices` and filters via `EvaluateResidualFilterBatch`, populating `out->candidate_indices` and `out->rows` strictly for surviving rows.
  - `ScanUncommittedTableRows`: checks `txn.HasWritesInPrefix(tbl_prefix)` first (propagating any error); iterates `txn.NewCommittedDataIterator(tbl_prefix, tbl_upper)`, records every PK (PUT and DELETE) into `*superseded_pks`, skips `entry.is_delete`, decodes `decode_cols`, calls `on_live_row(std::move(pk), std::move(row_res).value())`, and propagates `wb_iter->status()` at loop end.
  - `RunFullTableFallbackScan`: scans `txn.ScanPrefix(tbl_prefix, kOlapScanReadOptions, activity)` in `kStandardVectorSize` batches, checking `exec_ctx->CheckCancelled()` every 256 rows (`(++scanned & 0xFFu) == 0u`); when `filter_inside_helper` is true, runs `EvaluateResidualFilterBatch` before calling `on_batch(batch_pks, batch_rows, passing_pos)`; when false (BM25 pass 1), passes `[0..batch_rows.size()-1]` so the caller can aggregate full-table corpus stats before filtering.
  - `EmitSidecarResultBatch`: handles both non-empty `output_types` and empty `output_types` (zero-column `COUNT(*)`, still calling `chunk->SetCardinality(n)`).
  - Register `src/execution/operators/sidecar_scan_helper.cpp` in `rocksql_execution` in `CMakeLists.txt`.

- [ ] **Step 2: Write unit tests in `tests/unit/sidecar_scan_helper_test.cpp` and register in `rocksql_execution_tests`**

  Add 3 focused unit tests using real `RocksEngine` + `TxnManager` + `Catalog`:
  - `SidecarScanHelperTest.VerifyAndFetchBaseRowsMvccFilterAndZeroColFastPath`: commits 4 rows, deletes 1 in a newer txn, verifies (a) `require_full_row=true` with residual filter (`id >= 2`) reports exact `mvcc_filtered=1` and `filter_rejected=1`, (b) `projected_col_indices={1}` without filter decodes only projected column, and (c) zero-column `COUNT(*)` fast path (`allow_zero_col_fast_path=true`, empty `projected_col_indices`, null `filter_exec`) returns `zero_col_only=true`, empty `rows`, and all 3 live `candidate_indices`.
  - `SidecarScanHelperTest.ScanUncommittedTableRowsRyowInsertUpdateDeleteOverlay`: verifies O(1) clean fast path on a read-only txn, then stages uncommitted INSERT + UPDATE + DELETE in a `READ_WRITE` txn and confirms all 3 PKs are inserted into `superseded_pks` while `on_live_row` receives strictly the 2 live rows decoded with `decode_cols`.
  - `SidecarScanHelperTest.FallbackScanCancellationUnfilteredModeEmitAndTopK`: verifies (a) `RunFullTableFallbackScan` with `filter_inside_helper=false` delivers all rows to the batch callback (for BM25 corpus stats), (b) `filter_inside_helper=true` with `SessionActivity::RequestCancel()` returns `SqlState::QUERY_CANCELED`, (c) `EmitSidecarResultBatch` works for both standard projected+metric rows and empty `output_types` (`COUNT(*)`), and (d) `FinalizeTopKResults` handles `limit`, `offset`, and `SaturatingAddU64` overflow safely.

- [ ] **Step 3: Format, build, and verify Task 1**

  Run:
  - `/opt/homebrew/bin/clang-format -i src/execution/operators/sidecar_scan_helper.hpp src/execution/operators/sidecar_scan_helper.cpp tests/unit/sidecar_scan_helper_test.cpp`
  - `python3 scripts/check_layer_deps.py`
  - `cmake --build build --target rocksql_execution_tests -j`
  - `./build/rocksql_execution_tests --gtest_filter="SidecarScanHelperTest.*"`
  Expected: `check_layer_deps.py` PASS (0 SCCs), 0 `src/` warnings, 3/3 `SidecarScanHelperTest.*` PASS.

- [ ] **Step 4: Commit Task 1**

  ```bash
  git add CMakeLists.txt src/execution/operators/sidecar_scan_helper.hpp src/execution/operators/sidecar_scan_helper.cpp tests/unit/sidecar_scan_helper_test.cpp
  git commit -m "feat(execution): add shared SidecarScanHelper for MVCC verification, RYOW overlay, and fallback scans"
  ```

---

### Task 2: Refactor `PhysicalVectorIndexScan` and `PhysicalBm25IndexScan` onto `SidecarScanHelper`

**Files:**
- Modify: `src/execution/operators/vector_index_scan.hpp`
- Modify: `src/execution/operators/vector_index_scan.cpp`
- Modify: `src/execution/operators/bm25_index_scan.hpp`
- Modify: `src/execution/operators/bm25_index_scan.cpp`

**Interfaces:**
- Consumes: all `rocksql::sidecar_scan::*` helpers from Task 1.
- Produces: unchanged public `PhysicalVectorIndexScan` and `PhysicalBm25IndexScan` constructors, `OutputTypes()`, `PreferredBatchCapacity()`, `GetData()`, and `Close()` contracts.

- [ ] **Step 1: Refactor `PhysicalVectorIndexScan` (`vector_index_scan.{hpp,cpp}`)**

  - Keep `ResultRow` private in `vector_index_scan.hpp` with uniform field names (`projected_vals`, `metric_is_null`, `metric`, `logical_pk`) so `vector_index_scan.hpp` NEVER includes `sidecar_scan_helper.hpp` or `txn/txn.hpp`; include `sidecar_scan_helper.hpp` strictly in `vector_index_scan.cpp` and invoke the templated `FinalizeTopKResults` / `EmitSidecarResultBatch`.
  - Replace duplicated schema setup, `SaturatingAdd`, `EvalScalarOnce`, SSI+prefix prep, `WaitForVisibleTs`+`GetIndex` catch-up, `TxnWriteBuffer` RYOW loop, `MultiGet`+filter verification, `ScanPrefix` fallback loop, and `GetData` chunk emission with `sidecar_scan::*` helpers.
  - Keep `ResultRowLess` exact ordering (`finite < NaN < NULL`, ascending `logical_pk`), exact SIMD reranking (`require_full_row = true`, `allow_zero_col_fast_path = false`), quantized vs exact iterative HNSW frontier logic, nullable-column fallback (`!col_is_not_null_ && accepted.size() < need`), and `O(limit + offset)` bounded TopN heap in `ExecuteExactFallback`.

- [ ] **Step 2: Refactor `PhysicalBm25IndexScan` (`bm25_index_scan.{hpp,cpp}`)**

  - Replace duplicated schema setup, `SaturatingAddU64`, `EvalScalarOnce`, SSI+prefix prep (`PrepareSidecarScanPrefix`), catch-up (`TryCatchUpSidecar<TextIndexManager, TextIndex>`), RYOW overlay (`ScanUncommittedTableRows`), candidate verification (`VerifyAndFetchBaseRows` with `require_full_row = false` and `allow_zero_col_fast_path = !ordered_by_score_ && !emit_score_col_`), batched fallback (`RunFullTableFallbackScan` with `filter_inside_helper = false` so corpus stats aggregate over ALL rows in each batch BEFORE vectorized `EvaluateResidualFilterBatch`), `FinalizeTopKResults`, and `EmitSidecarResultBatch`.
  - Preserve exact `EffectiveBm25Stats`, WAND `UpdateMinScoreThreshold`, `!require_match_` fallback padding, and `COUNT(*)` zero-column fast path.

- [ ] **Step 3: Format, build, and verify Task 2**

  Run:
  - `/opt/homebrew/bin/clang-format -i src/execution/operators/vector_index_scan.hpp src/execution/operators/vector_index_scan.cpp src/execution/operators/bm25_index_scan.hpp src/execution/operators/bm25_index_scan.cpp`
  - `python3 scripts/check_layer_deps.py`
  - `cmake --build build -j`
  - `./build/rocksql_integration_tests --gtest_filter="VectorSearchIntegrationTest.*:VectorSqlTest.*:Bm25HybridIntegrationTest.*:CopyIntegrationTest.*"`
  Expected: `check_layer_deps.py` PASS (0 SCCs, `txn/txn.hpp` fan-in <= 20%), 0 `src/` warnings, 100% PASS across all vector, BM25, and COPY integration tests.

- [ ] **Step 4: Commit Task 2**

  ```bash
  git add src/execution/operators/vector_index_scan.hpp src/execution/operators/vector_index_scan.cpp src/execution/operators/bm25_index_scan.hpp src/execution/operators/bm25_index_scan.cpp
  git commit -m "refactor(execution): adopt SidecarScanHelper in PhysicalVectorIndexScan and PhysicalBm25IndexScan"
  ```

---

### Task 3: Refactor `PhysicalTrigramIndexScan` onto `SidecarScanHelper`, Add Firewall Rule & Run Full Green Gate

**Files:**
- Modify: `src/execution/operators/trigram_index_scan.hpp`
- Modify: `src/execution/operators/trigram_index_scan.cpp`
- Modify: `scripts/check_layer_deps.py`

**Interfaces:**
- Consumes: all `rocksql::sidecar_scan::*` helpers from Task 1.
- Produces: unchanged public `PhysicalTrigramIndexScan` interface + compile-firewall enforcement for `sidecar_scan_helper.hpp` in `scripts/check_layer_deps.py`.

- [ ] **Step 1: Refactor `PhysicalTrigramIndexScan` (`trigram_index_scan.{hpp,cpp}`)**

  - Adopt `BuildSidecarScanSchema`, `EvalScalarOnce`, `PrepareSidecarScanPrefix` (fixing the prior omission of `RecordStorageTableMapping` on historical `TRUNCATE` generations), `TryCatchUpSidecar<TextIndexManager, TextIndex>` (checking `tidx->IsTrigram()`), `ScanUncommittedTableRows` (decoding strictly `indexed_col_idx_` for both pattern and similarity modes), `VerifyAndFetchBaseRows` (preserving zero-column `COUNT(*)` fast path for `SIMILARITY_FILTER`), `RunFullTableFallbackScan` (collapsing both `ExecuteExactFallbackPattern` and `ExecuteExactFallbackSimilarity` batched scan/filter loops), `FinalizeTopKResults`, and `EmitSidecarResultBatch`.
  - Preserve RE2 pre-validation (`CompiledPosixRegex::Compile`) fallback for `2201B` parity, `spec.gram_size != 3` similarity fallback, `!require_match_` Top-K padding, and WAND `UpdateMinSimilarityThreshold`.

- [ ] **Step 2: Add `sidecar_scan_helper.hpp` firewall enforcement in `scripts/check_layer_deps.py`**

  - Add `execution/operators/sidecar_scan_helper.hpp` confinement check:
    1. Only `execution/operators/{sidecar_scan_helper,vector_index_scan,bm25_index_scan,trigram_index_scan}.cpp` may include `execution/operators/sidecar_scan_helper.hpp` (zero `.hpp` header leaks).
    2. `execution/operators/sidecar_scan_helper.{hpp,cpp}` must have ZERO direct or transitive includes from `vector_index/`, `text_index/`, or `columnar/`.

- [ ] **Step 3: Format and run full Phase 5 verification green gate**

  Run:
  - `/opt/homebrew/bin/clang-format -i src/execution/operators/trigram_index_scan.hpp src/execution/operators/trigram_index_scan.cpp`
  - `python3 scripts/check_layer_deps.py`
  - `cmake --build build -j` (verify 0 `src/` compiler warnings)
  - `cmake --build build --target format-check`
  - `./build/rocksql_integration_tests --gtest_filter="TrigramIndexIntegrationTest.*"`
  - `ctest --test-dir build --output-on-failure -LE e2e -j 4`
  Expected: `check_layer_deps.py` PASS (0 SCCs, 0 `dynamic_cast`), 0 `src/` warnings, `format-check` PASS, 100% CTest PASS (1,368+ tests).

- [ ] **Step 4: Commit Task 3**

  ```bash
  git add src/execution/operators/trigram_index_scan.hpp src/execution/operators/trigram_index_scan.cpp scripts/check_layer_deps.py
  git commit -m "refactor(execution): adopt SidecarScanHelper in PhysicalTrigramIndexScan and enforce helper firewall"
  ```

---

## Execution Handoff

After plan approval, execute Tasks 1–3 sequentially with grouped commits per task, followed by one fresh whole-branch Pro code review (`research` subagent, `Model: "pro"`) over the entire Phase 5 range, fix any Critical/Important/clean-Minor findings in one pass, re-verify the full green gate, and clean up the Phase 5 SDD ledger directory before reporting.
