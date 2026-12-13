# Unified Symmetric Table Scan Layer (`src/scan/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the `columnar/` ↔ `execution/` split around `TableScanSession` by establishing a unified, symmetric `src/scan/` layer (`table_scan_session`, `row_store_scan_session`, `columnar_scan_session`, `range_split`, `row_decoder`) with zero `execution/` or `planner/` dependencies and zero `columnar/` includes in the row-store scan path.

**Architecture:** We execute this refactoring in 3 independently buildable, testable, and committable tasks: (1) consolidate `RocksPerfAccum` and `ScopedRocksPerfGuard` from `src/execution/perf_profiler.{hpp,cpp}` directly into `src/storage/storage_perf.{hpp,cpp}` so storage I/O profiling is reusable below `execution/`; (2) create the `src/scan/` foundation by moving `TableScanSession` out of `src/columnar/` into `rocksql_scan_api` (adding the format-agnostic `ScanResidualFilter` hook), moving `DynamicRangeQueue` out of `src/execution/range_split_utils.{hpp,cpp}` into `src/scan/range_split.{hpp,cpp}` (decoupled from `ExecContext`), and extracting `DecodeLiveRowToChunk`/`DecodeLiveRowColumnsToChunk` out of `src/execution/tuple_utils.{hpp,cpp}` into `src/scan/row_decoder.{hpp,cpp}` under `rocksql_scan`; (3) decouple `RowStoreScanSession` from `ExecContext` and `PhysicalExpr`/`ExpressionExecutor` via `ScanResidualFilter` and explicit memory/config fields, relocate both `RowStoreScanSession` and `ColumnarScanSession` symmetrically into `src/scan/` (`rocksql_scan`), wire `ExprResidualFilter` in `PhysicalSeqScan`, add a standalone unit test proving `RowStoreScanSession` runs without `ExecContext`/`PhysicalExpr`, and lock all new invariants in `scripts/check_layer_deps.py`.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake 3.22+, RocksDB, Protobuf, GTest, Python 3 (`scripts/check_layer_deps.py`).

**Spec:** `docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md` (Phase 2, Sections 5.1, 5.2, 5.3.A, 6)

## Global Constraints

- C++20, `-Wall -Wextra -Wpedantic`, zero RTTI `dynamic_cast`, zero query/session `thread_local`, zero behavioral/SQL/wire/on-disk format changes.
- Strictly acyclic CMake static library DAG (`0 SCCs`): `rocksql_catalog + rocksql_common_vector` → `rocksql_scan_api` → `rocksql_columnar` → `rocksql_scan` → `rocksql_execution`.
- Zero OLTP/OLAP hot-path regression: `ScanResidualFilter::Select(const DataChunk&, SelectionVector*)` runs at most once per `DataChunk` (up to 1,024 rows), matching `ExpressionExecutor::Select` 1-to-1 with zero per-row virtual calls.
- Zero leftover compatibility/forwarding shim headers (`execution/perf_profiler.hpp`, `columnar/table_scan_session.hpp`, `columnar/columnar_scan_session.hpp`, `execution/row_store_scan_session.hpp`, `execution/range_split_utils.hpp` all deleted and added to `scripts/check_layer_deps.py` Rule 2h `dead_headers`).
- `<rocksdb/...>` stays confined strictly to `storage/{rocks_engine,storage_perf}.cpp` (`storage/storage_perf.hpp` has zero `<rocksdb/...>` includes); `src/scan/` has zero includes from `{parser, binder, function, planner, optimizer, execution, ddl, server}`, `<rocksdb/...>`, or `<asio/...>`; `src/scan/row_store_scan_session.{hpp,cpp}` has zero `columnar/` includes.
- Follow RockSQL C++ style conventions: accurate top file banners matching the new paths, logical blank lines, clear comments, alphabetically sorted `#include` blocks, and clean domain-meaningful commit messages (no `phasexxx` prefixes).

## Review Focus

1. **Two-stage late materialization skipping residual-filter columns:** Removing `VisitPhysicalExpr(*opts_.residual_filter, ...)` from `RowStoreScanSession::BuildLateMatPlan()` will cause Stage-1 residual predicates to read uninitialized/empty late columns unless `PhysicalSeqScan` appends every `COLUMN_REF` slot of `residual_filter_` into `row_opts.extra_early_output_slots` in BOTH serial (`Open`) and parallel (`CreateGlobalState`) paths — pinned in Task 3 by inspecting both paths AND adding a standalone two-stage `ScanResidualFilter` unit test.
2. **Parallel Mode A/B worker thread safety for `ScanResidualFilter`:** Sharing a single mutable `ExpressionExecutor` across parallel `RowStoreScanSession` workers causes data races on expression scratch buffers — pinned in Task 3 by requiring `ScanResidualFilter::CloneForWorker()` per `WorkerState` in `OpenWorker()` and verifying under TSan (`build-tsan`) + parallel scan tests.
3. **`OperatorMemoryPool` tracking fidelity after removing `MakeOperatorPool(exec_ctx, ...)`:** If `RowStoreScanOptions` drops `query_memory_pool` or `memory_class` when `exec_ctx` is removed, `RawRowArena` allocations will stop charging the query's `QueryMemoryPool` or lose `OLTP_SHIELDED` classification — pinned in Task 3 by mirroring `MakeOperatorPool`'s exact `query_memory_pool` → `root_memory_pool` + `memory_class` precedence in `RowStoreScanSession` and running `memory_governance` & `htap_isolation` tests.
4. **`IsWorkloadDemoted()` MLFQ cache-bypass parity after removing `exec_ctx`:** `RowStoreScanSession` reopens RocksDB iterators with `fill_cache = false` when a query demotes mid-scan; replacing `opts_.exec_ctx->IsWorkloadDemoted()` must read `workload_budget_ != nullptr && workload_budget_->IsDemoted()` (not a static snapshot taken at `Open()`) — pinned in Task 3 by preserving live atomic checks on `workload_budget_->IsDemoted()` at every demotion site.
5. **Hidden `columnar` ↔ `scan` cycle in `scripts/check_layer_deps.py`:** Treating all of `src/scan/` as a single Tarjan SCC node would report a false cycle (`columnar -> scan/table_scan_session.hpp` and `scan/columnar_scan_session.hpp -> columnar`) — pinned in Task 2 by classifying `scan/table_scan_session.{hpp,cpp}` as `"scan/api"` and remaining `scan/*` files as `"scan"` in `module_of()`, mirroring the exact CMake targets `rocksql_scan_api` → `rocksql_columnar` → `rocksql_scan`.

---

## File Structure Map

| Component | Before | After | CMake Target |
|-----------|--------|-------|--------------|
| RocksDB perf guard & accum | `src/execution/perf_profiler.{hpp,cpp}` (deleted) | Merged into `src/storage/storage_perf.{hpp,cpp}` | `rocksql_storage` |
| Unified scan API contract | `src/columnar/table_scan_session.{hpp,cpp}` | `src/scan/table_scan_session.{hpp,cpp}` (+ `ScanResidualFilter`) | `rocksql_scan_api` |
| Dynamic range splitting | `src/execution/range_split_utils.{hpp,cpp}` | `src/scan/range_split.{hpp,cpp}` (decoupled from `ExecContext`) | `rocksql_scan` |
| Live row -> chunk decoder | Inside `src/execution/tuple_utils.{hpp,cpp}` | Extracted to `src/scan/row_decoder.{hpp,cpp}` | `rocksql_scan` |
| Columnar scan session | `src/columnar/columnar_scan_session.{hpp,cpp}` | `src/scan/columnar_scan_session.{hpp,cpp}` | `rocksql_scan` |
| Row-store scan session | `src/execution/row_store_scan_session.{hpp,cpp}` | `src/scan/row_store_scan_session.{hpp,cpp}` (decoupled from `execution/` & `planner/`) | `rocksql_scan` |
| Execution coordinator | `src/execution/operators/seq_scan.cpp`, `scan_operators.hpp` | Injects `ExprResidualFilter` + residual early slots + explicit pool/config fields | `rocksql_execution` |

---

### Task 1: Consolidate `RocksPerfAccum` & `ScopedRocksPerfGuard` into `src/storage/storage_perf.{hpp,cpp}`

**Files:**
- Modify: `src/storage/storage_perf.hpp`, `src/storage/storage_perf.cpp`
- Delete: `src/execution/perf_profiler.hpp`, `src/execution/perf_profiler.cpp`
- Modify: `src/execution/operators/scan_operators.hpp`, `src/execution/row_store_scan_session.hpp`
- Modify: `CMakeLists.txt` (remove `src/execution/perf_profiler.cpp` from `rocksql_execution`)
- Modify: `scripts/check_layer_deps.py` (Rules 2b, 2h)

**Interfaces:**
- Consumes: `EnterStoragePerfTiming()`, `ReadStoragePerfCounters()`, `RestoreStoragePerfLevel()` in `src/storage/storage_perf.{hpp,cpp}`.
- Produces: `src/storage/storage_perf.hpp` exposing `StoragePerfCounters`, `EnterStoragePerfTiming`, `ReadStoragePerfCounters`, `RestoreStoragePerfLevel`, `struct RocksPerfAccum` (`io_wait_ms`, `multiget_calls`, `multiget_keys`, `block_cache_hits`, `block_cache_misses`, `storage_bytes_read`, `HasAny()`, `RecordMultiGet(size_t)`, `Reset()`), and `class ScopedRocksPerfGuard` (`ScopedRocksPerfGuard(bool active, RocksPerfAccum* accum) noexcept`) with ZERO `<rocksdb/...>` includes in the header.

- [ ] **Step 1: Update `scripts/check_layer_deps.py` Rules 2b and 2h (RED)**

In `scripts/check_layer_deps.py`:
- Rule 2b: check `storage/storage_perf.hpp` has zero transitive `<rocksdb/...>` includes (replacing `execution/perf_profiler.hpp`).
- Rule 2h `dead_headers`: add `"execution/perf_profiler.hpp"`.

- [ ] **Step 2: Run `check_layer_deps.py` to confirm RED**

Run: `python3 scripts/check_layer_deps.py`
Expected: FAIL reporting `execution/perf_profiler.hpp` still referenced and present on disk.

- [ ] **Step 3: Move `RocksPerfAccum` and `ScopedRocksPerfGuard` into `src/storage/storage_perf.{hpp,cpp}`**

- Append `RocksPerfAccum` and `ScopedRocksPerfGuard` declarations verbatim (preserving doc comments, zero `<rocksdb/...>` includes) into `src/storage/storage_perf.hpp` (add `#include <cstddef>`).
- Append `ScopedRocksPerfGuard::Enter()` and `ScopedRocksPerfGuard::Exit()` definitions from `src/execution/perf_profiler.cpp` into `src/storage/storage_perf.cpp`.
- Delete `src/execution/perf_profiler.hpp` and `src/execution/perf_profiler.cpp`.
- Update `#include "execution/perf_profiler.hpp"` → `#include "storage/storage_perf.hpp"` (keeping local includes sorted) in `src/execution/operators/scan_operators.hpp` and `src/execution/row_store_scan_session.hpp`.
- Remove `src/execution/perf_profiler.cpp` from `rocksql_execution` in `CMakeLists.txt`.

- [ ] **Step 4: Verify firewall, build, and tests pass (GREEN)**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.`

Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -L "storage_txn|execution" -j`
Expected: Zero warnings; 100% pass across `storage_txn` (224) and `execution` (105).

- [ ] **Step 5: Commit Task 1**

```bash
git add -A
git commit -m "refactor(storage): consolidate RocksPerfAccum and ScopedRocksPerfGuard into storage_perf"
```

---

### Task 2: Establish `src/scan/` Foundation (`rocksql_scan_api` + `range_split` + `row_decoder`)

**Files:**
- Move: `src/columnar/table_scan_session.{hpp,cpp}` → `src/scan/table_scan_session.{hpp,cpp}` (add `ScanResidualFilter` interface)
- Move & decouple: `src/execution/range_split_utils.{hpp,cpp}` → `src/scan/range_split.{hpp,cpp}`
- Create: `src/scan/row_decoder.{hpp,cpp}` (extracted from `src/execution/tuple_utils.{hpp,cpp}`)
- Modify: `src/execution/tuple_utils.{hpp,cpp}` (remove moved `ProjectedColumnTarget`, `DecodeLiveRowToChunk`, `DecodeLiveRowColumnsToChunk`, and private `DecodeRowCellToVector`)
- Modify: `src/columnar/{pax_codec,pax_segment_reader,columnar_scan_session}.hpp`, `src/execution/operators/{scan_operators.hpp,index_scan.cpp,multi_index_scan.cpp}`, `src/execution/row_store_scan_session.{hpp,cpp}`, `tests/unit/{columnar_pax_test,columnar_manager_test,radix_dag_gather_parallel_test,storage_exec_bka_test}.cpp`, `benchmarks/micro/bench_columnar_exec.cpp`
- Modify: `CMakeLists.txt` (add `rocksql_scan_api` and `rocksql_scan`; rewire `rocksql_columnar` and `rocksql_execution`)
- Modify: `scripts/check_layer_deps.py` (`DOMAIN_MODULES`, `module_of()`, Rules 2h, 2u, 2w, 3c)

**Interfaces:**
- Consumes: `rocksql_catalog`, `rocksql_common_vector`, `storage/key_codec.hpp`, `storage/row_codec.hpp`, `catalog/table_row_codec.hpp`, `common/session_activity.hpp`.
- Produces:
  - `src/scan/table_scan_session.hpp` (`rocksql_scan_api`): existing `ScanPredOp`, `PushedColumnPredicate`, `PushedRuntimeFilter`, `TableScanRequest`, `TableScanTelemetry`, `TableScanSession`, plus:
    ```cpp
    class ScanResidualFilter {
     public:
      virtual ~ScanResidualFilter() = default;

      // Creates an independent worker-local evaluator for parallel scan threads.
      [[nodiscard]] virtual std::unique_ptr<ScanResidualFilter>
      CloneForWorker() const = 0;

      // Evaluates the residual predicate over `chunk`, writing surviving row
      // indices into `*out_sel` and returning the survivor count.
      [[nodiscard]] virtual Result<size_t> Select(
          const DataChunk& chunk, SelectionVector* out_sel) = 0;
    };
    ```
  - `src/scan/range_split.{hpp,cpp}` (`rocksql_scan`): `KeyRange`, `ComputeMidpointKey`, and `DynamicRangeQueue` with decoupled signature:
    ```cpp
    void Init(std::vector<KeyRange> initial_ranges, uint32_t effective_workers,
              bool allow_wait, const SessionActivity* activity = nullptr,
              const std::atomic<bool>* cancel_flag = nullptr);
    ```
  - `src/scan/row_decoder.{hpp,cpp}` (`rocksql_scan`): `ProjectedColumnTarget`, `DecodeLiveRowToChunk(...)`, `DecodeLiveRowColumnsToChunk(...)` (exact existing signatures).
  - CMake targets:
    - `rocksql_scan_api` (`src/scan/table_scan_session.cpp`): `PUBLIC rocksql_catalog, rocksql_common_vector`
    - `rocksql_columnar`: `PUBLIC rocksql_scan_api` (replaces direct `rocksql_catalog`, `rocksql_common_vector`)
    - `rocksql_scan` (`src/scan/range_split.cpp`, `src/scan/row_decoder.cpp`): `PUBLIC rocksql_columnar`
    - `rocksql_execution`: `PUBLIC rocksql_physical_plan, rocksql_scan` (replaces direct `rocksql_common_vector`, `rocksql_columnar`)

- [ ] **Step 1: Add `scan/api` and `scan` firewall & dead-header rules to `scripts/check_layer_deps.py` (RED)**

In `scripts/check_layer_deps.py`:
- Add `"scan/api"` and `"scan"` to `DOMAIN_MODULES`.
- Update `module_of(rel_path)`: for `parts[0] == "scan"`, return `"scan/api"` when `rel_path in {"scan/table_scan_session.hpp", "scan/table_scan_session.cpp"}`, and `"scan"` otherwise.
- Rule 2h `dead_headers`: add `"columnar/table_scan_session.hpp"` and `"execution/range_split_utils.hpp"`.
- Rule 2w `unit_target_rules["rocksql_storage_txn_tests"]`: add `"scan/api"` and `"scan"` to forbidden modules.
- Rule 3c:
  - Enforce `src/columnar/` allows only `"scan/api"` from `scan` (forbids `"scan"` so `columnar/` never reaches back up into `rocksql_scan`).
  - Enforce `src/scan/` has ZERO transitive includes from `{"parser", "binder", "function", "planner", "optimizer", "execution", "ddl", "server"}`, `<rocksdb/...>`, or `<asio/...>`, and `scan/api` has zero includes from `"columnar"` or `"scan"`.

- [ ] **Step 2: Run `check_layer_deps.py` to confirm RED**

Run: `python3 scripts/check_layer_deps.py`
Expected: FAIL reporting `columnar/table_scan_session.hpp` and `execution/range_split_utils.hpp` still present and referenced.

- [ ] **Step 3: Move `table_scan_session.{hpp,cpp}` and add `ScanResidualFilter`**

- Move `src/columnar/table_scan_session.{hpp,cpp}` → `src/scan/table_scan_session.{hpp,cpp}`.
- Update file banners and comments to `scan/table_scan_session.{hpp,cpp}`.
- Add `class ScanResidualFilter` (exact signature from Interfaces) to `src/scan/table_scan_session.hpp`.
- Rewrite `#include "columnar/table_scan_session.hpp"` → `#include "scan/table_scan_session.hpp"` (keeping local include blocks sorted) in:
  - `src/columnar/pax_codec.hpp`, `src/columnar/pax_segment_reader.hpp`, `src/columnar/columnar_scan_session.hpp`,
  - `src/execution/operators/scan_operators.hpp`, `src/execution/row_store_scan_session.hpp`,
  - `tests/unit/columnar_pax_test.cpp`, `tests/unit/columnar_manager_test.cpp`,
  - `benchmarks/micro/bench_columnar_exec.cpp`.

- [ ] **Step 4: Move & decouple `range_split.{hpp,cpp}` and extract `row_decoder.{hpp,cpp}`**

- Move `src/execution/range_split_utils.{hpp,cpp}` → `src/scan/range_split.{hpp,cpp}`:
  - Update file banners/comments.
  - Replace `struct ExecContext;` / `const ExecContext* exec_ctx_` with `#include "common/session_activity.hpp"` + `const SessionActivity* activity_ = nullptr;` + `const std::atomic<bool>* cancel_flag_ = nullptr;`.
  - In `DynamicRangeQueue::ClaimRange`, check cancellation via `(activity_ != nullptr && !activity_->CheckCancelled().ok()) || (cancel_flag_ != nullptr && cancel_flag_->load(std::memory_order_acquire))`.
  - Update callers of `range_split_utils.hpp` → `scan/range_split.hpp`:
    - `src/execution/operators/scan_operators.hpp`, `src/execution/row_store_scan_session.hpp`, `tests/unit/radix_dag_gather_parallel_test.cpp`.
    - `src/execution/operators/index_scan.cpp`: pass `(exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr` to `range_queue.Init(...)`.
    - `src/execution/row_store_scan_session.cpp`: pass `activity_, cancel_flag_` to `range_queue_.Init(...)`.
- Create `src/scan/row_decoder.{hpp,cpp}` by moving `ProjectedColumnTarget`, `DecodeLiveRowToChunk`, `DecodeLiveRowColumnsToChunk`, and private `DecodeRowCellToVector` out of `src/execution/tuple_utils.{hpp,cpp}` (zero `execution/` includes).
- Update direct callers to `#include "scan/row_decoder.hpp"` (alphabetically sorted):
  - `src/execution/row_store_scan_session.hpp`, `src/execution/operators/index_scan.cpp`, `src/execution/operators/multi_index_scan.cpp`, `tests/unit/storage_exec_bka_test.cpp`.

- [ ] **Step 5: Update `CMakeLists.txt` DAG**

- Add `rocksql_scan_api` (`src/scan/table_scan_session.cpp`) linking `PUBLIC rocksql_catalog, rocksql_common_vector`.
- Remove `src/columnar/table_scan_session.cpp` from `rocksql_columnar` and link `rocksql_columnar` against `PUBLIC rocksql_scan_api`.
- Add `rocksql_scan` (`src/scan/range_split.cpp`, `src/scan/row_decoder.cpp`) linking `PUBLIC rocksql_columnar`.
- Remove `src/execution/range_split_utils.cpp` from `rocksql_execution` and link `rocksql_execution` against `PUBLIC rocksql_physical_plan, rocksql_scan`.
- Update the top-of-file DAG comment in `CMakeLists.txt`.

- [ ] **Step 6: Verify firewall, full build (including benchmarks), and tests pass (GREEN)**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.` with `0 cycles`.

Run: `cmake --build build -j --target all rocksql_benchmarks && ctest --test-dir build --output-on-failure -L "storage_txn|execution|engine_unit" -j`
Expected: Zero warnings; 100% pass across `storage_txn`, `execution`, and `engine_unit`.

- [ ] **Step 7: Commit Task 2**

```bash
git add -A
git commit -m "refactor(scan): create scan layer with TableScanSession API, range_split, and row_decoder"
```

---

### Task 3: Decouple `RowStoreScanSession` and Relocate Both `RowStoreScanSession` & `ColumnarScanSession` Symmetrically into `src/scan/`

**Files:**
- Move & decouple: `src/execution/row_store_scan_session.{hpp,cpp}` → `src/scan/row_store_scan_session.{hpp,cpp}`
- Move: `src/columnar/columnar_scan_session.{hpp,cpp}` → `src/scan/columnar_scan_session.{hpp,cpp}`
- Modify: `src/execution/operators/scan_operators.hpp`, `src/execution/operators/seq_scan.cpp`
- Modify: `tests/unit/columnar_manager_test.cpp`, `tests/unit/storage_exec_bka_test.cpp`, `tests/integration/columnar_ddl_test.cpp`
- Modify: `CMakeLists.txt` (move `columnar_scan_session.cpp` and `row_store_scan_session.cpp` into `rocksql_scan`)
- Modify: `scripts/check_layer_deps.py` (Rules 2h, 3c)

**Interfaces:**
- Consumes: `ScanResidualFilter` (`scan/table_scan_session.hpp`), `DynamicRangeQueue` (`scan/range_split.hpp`), `DecodeLiveRowToChunk` / `DecodeLiveRowColumnsToChunk` (`scan/row_decoder.hpp`), `RocksPerfAccum` / `ScopedRocksPerfGuard` (`storage/storage_perf.hpp`) from Tasks 1–2.
- Produces:
  - `src/scan/row_store_scan_session.{hpp,cpp}` (`rocksql_scan`): zero `execution/`, `planner/`, or `columnar/` includes; `RowStoreScanOptions` replaces `exec_ctx` and `const PhysicalExpr* residual_filter` with:
    ```cpp
    struct RowStoreScanOptions {
      // Optional format-agnostic chunk-batched residual filter injected by execution.
      std::shared_ptr<const ScanResidualFilter> residual_filter;
      // Projected output slots referenced by residual filter or composite RFs
      // so two-stage late materialization decodes them in Stage 1.
      std::vector<uint32_t> extra_early_output_slots;

      QueryMemoryPool* query_memory_pool = nullptr;
      RootMemoryPool* root_memory_pool = nullptr;
      MemoryClass memory_class = MemoryClass::STANDARD;
      double min_parallel_rows = 0.0;

      ScanReadOptions initial_read_opts = kOltpScanReadOptions;
      bool has_read_opts_override = false;
      bool allow_dynamic_wait = true;
      bool is_parallel_request = false;
      uint32_t requested_workers = 1;
      double estimated_rows = 0.0;

      bool collect_perf = false;
      bool time_filter = false;
    };
    ```
  - `src/scan/columnar_scan_session.{hpp,cpp}` (`rocksql_scan`): lives side-by-side with `table_scan_session` and `row_store_scan_session`.
  - `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`): constructs local `ExprResidualFilter final : public ScanResidualFilter`, populates `row_opts.extra_early_output_slots` from `VisitPhysicalExpr(*residual_filter, ...)` in both serial (`Open`) and parallel (`CreateGlobalState`) paths, and passes `query_memory_pool`, `root_memory_pool`, `memory_class`, and `min_parallel_rows`.

- [ ] **Step 1: Add symmetric `scan/` & zero-`columnar` row-store firewall rules to `scripts/check_layer_deps.py` (RED)**

In `scripts/check_layer_deps.py`:
- Rule 2h `dead_headers`: add `"columnar/columnar_scan_session.hpp"` and `"execution/row_store_scan_session.hpp"`.
- Rule 3c: add check asserting `scan/row_store_scan_session.hpp` and `scan/row_store_scan_session.cpp` have ZERO transitive includes from `columnar/` (verifying the row-store scan path is 100% decoupled from the PAX columnar engine).

- [ ] **Step 2: Run `check_layer_deps.py` to confirm RED**

Run: `python3 scripts/check_layer_deps.py`
Expected: FAIL reporting `columnar/columnar_scan_session.hpp` and `execution/row_store_scan_session.hpp` still present and referenced.

- [ ] **Step 3: Decouple and move `row_store_scan_session.{hpp,cpp}` and move `columnar_scan_session.{hpp,cpp}` into `src/scan/`**

- Move `src/columnar/columnar_scan_session.{hpp,cpp}` → `src/scan/columnar_scan_session.{hpp,cpp}` (update file banners & self-include).
- Move `src/execution/row_store_scan_session.{hpp,cpp}` → `src/scan/row_store_scan_session.{hpp,cpp}`:
  - Update file banners/comments and drop `#include "execution/exec_context.hpp"`, `"execution/expression_executor.hpp"`, `"execution/tuple_utils.hpp"`, `"planner/physical_expr.hpp"`, `"planner/physical_expr_visitor.hpp"`.
  - Update `RowStoreScanOptions` to the exact struct in Interfaces.
  - Add private `[[nodiscard]] bool IsWorkloadDemoted() const noexcept` returning `workload_budget_ != nullptr && workload_budget_->IsDemoted()`, and replace all 4 `opts_.exec_ctx->IsWorkloadDemoted()` sites with `IsWorkloadDemoted()`.
  - Replace `opts_.exec_ctx->config.min_parallel_rows` with `opts_.min_parallel_rows`, and remove the redundant `opts_.exec_ctx->CheckCancelled()` branch in `RowStoreScanSession::CheckCancelled()` (already covered by `activity_` + `cancel_flag_`).
  - Replace `MakeOperatorPool(exec_ctx, 0, false)` in `WorkerState` with a local `MakeScanWorkerPool(query_pool, root_pool, mem_class)` helper using `opts_.query_memory_pool`, `opts_.root_memory_pool != nullptr ? opts_.root_memory_pool : req_memory_pool_`, and `opts_.memory_class` (preserving exact `OperatorMemoryPool` precedence and `is_spillable = false`).
  - Replace `ExpressionExecutor filter_exec` in `WorkerState` with `std::unique_ptr<ScanResidualFilter> residual_filter` initialized via `(residual_filter_proto != nullptr) ? residual_filter_proto->CloneForWorker() : nullptr`, and invoke `w->residual_filter->Select(*chunk, &w->filter_sel)` in `ExecuteTwoStageBatch` and `FinishSingleStageChunk`.
  - Remove the `VisitPhysicalExpr` block in `BuildLateMatPlan()` (already fed via `opts_.extra_early_output_slots`, while still counting `opts_.residual_filter != nullptr` in `has_any_filter`).

- [ ] **Step 4: Wire `ExprResidualFilter` and explicit options in `src/execution/operators/seq_scan.cpp` & update all includers**

- In `src/execution/operators/scan_operators.hpp`: update includes to `scan/row_store_scan_session.hpp`.
- In `src/execution/operators/seq_scan.cpp`:
  - Update `#include "columnar/columnar_scan_session.hpp"` → `#include "scan/columnar_scan_session.hpp"`.
  - Define anonymous-namespace `ExprResidualFilter final : public ScanResidualFilter`:
    - Stores `const ExecContext* exec_ctx_` and `const PhysicalExpr* expr_` (plus a per-worker `ExpressionExecutor` initialized in `CloneForWorker()`).
    - `Select(const DataChunk& chunk, SelectionVector* out_sel)` delegates directly to `exec_.Select(chunk, out_sel)`.
  - Define helper `PopulateRowStoreScanOptions(...)` used by BOTH `PhysicalSeqScan::Open` and `PhysicalSeqScan::CreateGlobalState` so neither path can drift:
    - Appends all `PhysicalExprKind::COLUMN_REF` `col_idx` values from `residual_filter` into `row_opts.extra_early_output_slots` via `VisitPhysicalExpr`.
    - Wraps `residual_filter` in `std::make_shared<ExprResidualFilter>(exec_ctx_, residual_filter)` when non-null.
    - Sets `query_memory_pool`, `root_memory_pool`, `memory_class` (`exec_ctx_->MemoryClassForQuery()`), and `min_parallel_rows` (`exec_ctx_->config.min_parallel_rows`).
- Update test includes:
  - `tests/unit/columnar_manager_test.cpp` and `tests/integration/columnar_ddl_test.cpp`: `columnar/columnar_scan_session.hpp` → `scan/columnar_scan_session.hpp`.
- Update `CMakeLists.txt`:
  - Remove `src/columnar/columnar_scan_session.cpp` from `rocksql_columnar`.
  - Remove `src/execution/row_store_scan_session.cpp` from `rocksql_execution`.
  - Add `src/scan/columnar_scan_session.cpp` and `src/scan/row_store_scan_session.cpp` to `rocksql_scan`.

- [ ] **Step 5: Add standalone `RowStoreScanSession` + custom `ScanResidualFilter` unit test**

In `tests/unit/storage_exec_bka_test.cpp`, add `TEST(StorageExecBkaTest, RowStoreScanSessionCustomResidualFilterSerialAndParallelTwoStage)` that:
1. Inserts 200 rows into a wide table `(id INT PRIMARY KEY, tag INT, payload TEXT)` with `tag = id % 10` and 512-byte `payload`.
2. Implements a pure custom `ScanResidualFilter` (no `ExecContext`, no `PhysicalExpr`, no `ExpressionExecutor`) keeping rows where `id % 2 == 0 && tag == 4` and asserting `CloneForWorker()` produces independent worker evaluators.
3. Opens `RowStoreScanSession` directly with `extra_early_output_slots = {0, 1}` (leaving `payload` slot `2` deferred to Stage 2), runs both serial (`is_parallel_request = false`) and parallel (`is_parallel_request = true`, `requested_workers = 4`) scans, and verifies exact survivor row count (`20`), exact `(id, tag, payload)` values, `Metrics().filter_rows == 20`, and zero memory pool leaks on teardown.

- [ ] **Step 6: Verify firewall, full build, unit/integration tests, and ASan/TSan scan smoke (GREEN)**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.` with `0 cycles`, zero `execution/`/`planner/` deps in `src/scan/`, and zero `columnar/` includes in `row_store_scan_session`.

Run: `cmake --build build -j --target all rocksql_benchmarks`
Expected: Clean build of server, all tests, and all 4 benchmark binaries with zero warnings.

Run: `ctest --test-dir build --output-on-failure -L "storage_txn|execution|engine_unit" -j`
Expected: 100% pass (including the new `RowStoreScanSessionCustomResidualFilterSerialAndParallelTwoStage` test).

Run: `ctest --test-dir build --output-on-failure -R "Columnar|Htap|NativeParallel|RadixDag|StorageExecBka|MemoryGovernance" -j`
Expected: 100% pass across all scan, columnar, parallel, memory governance, and HTAP suites.

Run ASan & TSan smoke builds on `rocksql_execution_tests` and `rocksql_engine_unit_tests` (if `build-asan` / `build-tsan` are configured):
`cmake --build build-asan --target rocksql_execution_tests rocksql_engine_unit_tests -j && ctest --test-dir build-asan --output-on-failure -R "StorageExecBka|ColumnarManager|NativeParallel|RadixDag" -j`
`cmake --build build-tsan --target rocksql_execution_tests rocksql_engine_unit_tests -j && ctest --test-dir build-tsan --output-on-failure -R "StorageExecBka|ColumnarManager|NativeParallel|RadixDag" -j`
Expected: Zero ASan/UBSan/TSan findings, 100% pass.

- [ ] **Step 7: Commit Task 3**

```bash
git add -A
git commit -m "refactor(scan): decouple RowStoreScanSession and unify row/columnar scan sessions in src/scan"
```
