# Architecture Consolidation Phase 1: Bug-Drift Fixes & Compile-Firewall Tightening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate active concurrency/DDL bug drift in `VectorIndexManager`, slash transitive header fan-in on `txn/lock_manager.hpp`, `txn/ssi_manager.hpp`, and `text_tokenizer.hpp`, make `spdlog::spdlog` truly `PRIVATE` on `rocksql_common`, relocate `vector_quant` into `src/vector_index/`, and isolate generated `jieba_dict_data.cpp` from linting/TU-size noise.

**Architecture:** Six self-contained, independently testable refactoring tasks that establish tight compiler-enforced and script-enforced boundaries before Phase 2's directory moves (`src/common/` → `common`/`runtime`/`text_analysis`/`notify`). Zero external SQL, wire-protocol, GUC, or on-disk format changes; every task ends with a green build, passing `check_layer_deps.py`, and passing targeted + regression tests.

**Tech Stack:** C++20, CMake + Ninja + vcpkg (`build/` preset), GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`), `clang-format`.

**Spec:** [2026-12-14-architecture-consolidation-design.md](../specs/2026-12-14-architecture-consolidation-design.md) (§5.2, §6 Phase 1)

## Global Constraints

- C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), `-Wall -Wextra -Wpedantic`, zero compiler warnings.
- Zero `dynamic_cast`, zero session/query `thread_local`.
- Zero lingering compatibility/forwarding shim headers: moved headers delete their old paths and update all `#include`s across `src/`, `tests/`, and `benchmarks/` in the same task.
- Zero weakened firewall checks: `python3 scripts/check_layer_deps.py` must pass at every task boundary and tighten ceilings as dependencies are cut.
- Zero SQL, wire-protocol, GUC, or on-disk binary format changes.
- Retain the 6 coarse static CMake libraries (`rocksql_common`, `rocksql_storage`, `rocksql_core`, `rocksql_execution`, `rocksql_frontend`, `rocksql_server`).

## Review Focus

1. **Instant `ALTER TABLE` (`ADD COLUMN` / `RENAME`) on a table with an active HNSW index followed immediately by an ANN query**: if `OnTableCommitted` forgets to sync same-txn DML before advancing `visible_ts`, or advances `visible_ts` when a concurrent post-DDL write already exists (`HasTableWritesAfter(table_id, commit_ts)`), an immediate vector query could either stall on `WaitForVisibleTs` or return stale/missing rows. *(Pinned by Task 1 integration test.)*
2. **Concurrent `WakeSync()` arriving during the final cleanup window of `RunCooperativeSyncPass()`**: clearing `sync_scheduled_` without a total-order Dekker re-check on `sync_requested_` can strand an unconsumed `ChangeStream` commit until the next write or catch-up timeout. *(Pinned by Task 1 unit/integration concurrency test.)*
3. **Hidden transitive includes of `txn/lock_manager.hpp` or `txn/ssi_manager.hpp` via `txn/txn.hpp` in tests or non-`txn/` TUs**: removing those includes from `txn/txn.hpp` must not silently break any test binary (`rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`, `rocksql_engine_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`) or leave `txn_manager.hpp` re-introducing them. *(Pinned by Task 2 full build + `check_layer_deps.py` `<= 8.0%` gate.)*
4. **Unexpected transitive re-inclusion of `common/types/text_tokenizer.hpp` through `common/types/trigram_query.hpp` or `catalog/catalog_types.hpp`**: `plan/physical_plan.hpp` must only include `trigram_dnf.hpp`, and `catalog/catalog_types.hpp` must only include `common/base/index_enums.hpp`, keeping `text_tokenizer.hpp` transitive fan-in strictly `<= 8.0%`. *(Pinned by Task 3 `check_layer_deps.py` fan-in check.)*
5. **Downstream `spdlog` leakage through `common/logging.hpp` or `guc_registry.cpp` after `spdlog::spdlog` becomes `PRIVATE`**: `ParseLogLevel` must still accept all existing aliases (`trace`, `debug`, `info`, `warn`/`warning`, `err`/`error`, `crit`/`critical`, `off`, case-insensitively) and reject invalid strings with `INVALID_PARAMETER_VALUE`, while zero non-`logging.cpp` TUs can resolve `<spdlog/...>`. *(Pinned by Task 4 `logging_cli_test` + full build + tightened Rule 2ab.)*

---

## File Structure

- **Create**:
  - `src/common/base/index_enums.hpp` — zero-dependency leaf header for `SidecarKind`, `IndexAccessMethod`, `TextTokenizerKind` (+ `TextTokenizerName`), `VectorDistanceMetric`, `VectorQuantization` (+ `VectorQuantizationName`, `DefaultRerankFactor`).
  - `src/common/types/trigram_dnf.hpp` — lightweight leaf header containing only `TrigramBranch`, `TrigramDnfQuery`, and trigram DNF constants (zero `text_query.hpp` / `text_tokenizer.hpp` includes).
  - `src/vector_index/vector_quant.hpp` and `src/vector_index/vector_quant.cpp` — relocated from `src/common/types/vector_quant.{hpp,cpp}`.
- **Delete**:
  - `src/common/types/vector_quant.hpp` and `src/common/types/vector_quant.cpp`.
- **Modify**:
  - `src/vector_index/vector_index_manager.{hpp,cpp}`, `src/server/database.cpp`, `tests/integration/vector_search_integration_test.cpp` (Task 1)
  - `src/txn/txn.hpp`, `src/txn/{txn,txn_manager,txn_commit_barrier,txn_commit_pipeline}.cpp`, plus any caller relying on transitive `lock_manager.hpp`/`ssi_manager.hpp` (Task 2)
  - `src/catalog/catalog_types.hpp`, `src/common/types/text_tokenizer.hpp`, `src/common/types/trigram_query.hpp`, `src/plan/physical_plan.hpp`, plus any TU relying on transitive `text_tokenizer.hpp` (Task 3)
  - `src/common/logging.{hpp,cpp}`, `src/server/guc_registry.cpp`, `tests/unit/logging_cli_test.cpp`, `CMakeLists.txt` (Task 4)
  - `src/vector_index/hnsw_graph.hpp`, `tests/unit/vector_quant_test.cpp`, `CMakeLists.txt` (Task 5)
  - `CMakeLists.txt`, `scripts/check_layer_deps.py` (Tasks 2, 3, 4, 6)

---

### Task 1: Fix `VectorIndexManager` `sync_requested_` Dekker Wakeup & `OnTableCommitted(commit_ts)` Parity

**Files:**
- Modify: `src/vector_index/vector_index_manager.hpp:139-144,240-245`
- Modify: `src/vector_index/vector_index_manager.cpp:805-896,946-980`
- Modify: `src/server/database.cpp:620-641`
- Test: `tests/integration/vector_search_integration_test.cpp`

**Interfaces:**
- Consumes: `VectorIndex::AdvanceVisibleTs(uint64_t ts)`, `TxnManager::HasTableWritesAfter(uint32_t table_id, uint64_t read_ts)`.
- Produces:
  - `Status VectorIndexManager::OnTableCommitted(const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts = 0);`
  - `std::atomic<bool> VectorIndexManager::sync_requested_{false};` with Dekker wakeup in `WakeSync()` / `RunCooperativeSyncPass()`.

- [ ] **Step 1: Add regression tests in `tests/integration/vector_search_integration_test.cpp`**

Add two integration tests covering both Review Focus items #1 and #2:
1. `InstantAlterTableAdvancesVectorVisibleTsWithoutStall`: Create a table with a `VECTOR(3)` column + `USING hnsw` index, insert rows, execute `ALTER TABLE ... ADD COLUMN note TEXT DEFAULT 'x'` (instant metadata-only DDL that advances `TableWriteTsTracker`), and immediately run an `ORDER BY emb <-> '[...]' LIMIT 3` query with `SET hnsw.catchup_timeout_ms = 5` verifying exact results and `EXPLAIN ANALYZE` uses `VectorIndexScan` (no exact fallback) and `visible_ts >= ddl_commit_ts`. Also test an explicit transaction combining `INSERT` + `ALTER TABLE ADD COLUMN` + `COMMIT`, verifying the new row is immediately returned by `VectorIndexScan`.
2. `RapidBackToBackCommitsDoNotLoseVectorWakeSync`: Perform a tight burst of 50 small autocommit `INSERT`s on an HNSW-indexed table without calling `FlushVectorIndexes()`, then query with short catch-up timeout and verify all 50 rows are observed via `VectorIndexScan` without falling back.

- [ ] **Step 2: Run the new tests to verify current behavior / failure**

Run:
```bash
cmake --build build --target rocksql_integration_tests -j
./build/rocksql_integration_tests --gtest_filter="*InstantAlterTableAdvancesVectorVisibleTs*:*RapidBackToBackCommitsDoNotLoseVectorWakeSync*"
```
Expected: `InstantAlterTableAdvancesVectorVisibleTsWithoutStall` fails (or falls back / shows `visible_ts < ddl_commit_ts`) because `VectorIndexManager::OnTableCommitted` does not yet sync + advance `visible_ts` for `commit_ts`.

- [ ] **Step 3: Implement `sync_requested_` Dekker wakeup & `OnTableCommitted(table, commit_ts)` parity**

1. In `src/vector_index/vector_index_manager.hpp`:
   - Change `OnTableCommitted` signature to `[[nodiscard]] Status OnTableCommitted(const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts = 0);`.
   - Add `std::atomic<bool> sync_requested_{false};` next to `sync_scheduled_`.
2. In `src/vector_index/vector_index_manager.cpp`:
   - In `OnTableCommitted(table, commit_ts)`, for surviving indexes whose `artifact_id` is unchanged: after `existing->RefreshTable(table, new_col_idx)`, invoke `const Status sync_st = SyncOneIndex(existing);` and if `sync_st.ok() && commit_ts > 0 && txn_mgr_ != nullptr && existing->state() == VectorIndexState::READY && !txn_mgr_->HasTableWritesAfter(table->table_id, commit_ts)`, call `existing->AdvanceVisibleTs(commit_ts);` (matching `TextIndexManager::OnTableCommitted` in `src/text_index/text_index_manager.cpp:903-910`).
   - In `WakeSync()` and `RunCooperativeSyncPass()`, adopt the exact `sync_requested_` total-order Dekker loop from `TextIndexManager::WakeSync()` / `RunCooperativeSyncPass()` (`src/text_index/text_index_manager.cpp:999-1045`): store `sync_requested_.store(true, std::memory_order_seq_cst)` BEFORE `sync_scheduled_.exchange(true, std::memory_order_seq_cst)`, drain `while (sync_requested_.exchange(false, std::memory_order_seq_cst) && !stopped_.load(std::memory_order_acquire)) { (void)SyncAllNow(); }`, and perform the post-clear Dekker re-check calling `WakeSync()` if `sync_requested_` was set concurrently.
3. In `src/server/database.cpp:636`:
   - Forward `commit_ts` from the post-commit vector DDL callback into `raw_vec_mgr->OnTableCommitted(tbl_res.value(), commit_ts)` (matching line 660 for `raw_text_mgr`).

- [ ] **Step 4: Build and run vector tests + `check_layer_deps.py`**

Run:
```bash
cmake --build build --target rocksql_integration_tests rocksql_execution_tests -j
./build/rocksql_integration_tests --gtest_filter="*Vector*:*Hnsw*:*InstantAlterTableAdvancesVectorVisibleTs*:*RapidBackToBackCommitsDoNotLoseVectorWakeSync*"
python3 scripts/check_layer_deps.py
```
Expected: All tests PASS, `check_layer_deps.py` exits 0.

- [ ] **Step 5: Commit**

```bash
git add src/vector_index/vector_index_manager.hpp src/vector_index/vector_index_manager.cpp src/server/database.cpp tests/integration/vector_search_integration_test.cpp
git commit -m "fix(vector_index): align WakeSync Dekker recheck and OnTableCommitted commit_ts parity"
```

---

### Task 2: Decouple `txn/txn.hpp` from `lock_manager.hpp` & `ssi_manager.hpp` (Fan-In 19.3% → ≤ 8.0%)

**Files:**
- Modify: `src/txn/txn.hpp:47-62`
- Modify: `src/txn/txn.cpp`, `src/txn/txn_manager.cpp`, `src/txn/txn_commit_barrier.cpp`, `src/txn/txn_commit_pipeline.cpp` (plus any TU in `src/` or `tests/` that relied on transitive `lock_manager.hpp` / `ssi_manager.hpp` through `txn.hpp`)
- Modify: `scripts/check_layer_deps.py:42-43`

**Interfaces:**
- Consumes: `txn/lock_mode.hpp` (`LockAcquireOutcome`, `RowLockMode`, `LockWaitPolicy`).
- Produces: `txn/txn.hpp` with zero `#include "txn/lock_manager.hpp"` and zero `#include "txn/ssi_manager.hpp"` (forward-declares `class LockManager;` and `class SsiManager;`); tightened fan-in ceilings `txn/lock_manager.hpp <= 8.0%` and `txn/ssi_manager.hpp <= 8.0%`.

- [ ] **Step 1: Replace heavy includes in `src/txn/txn.hpp`**

In `src/txn/txn.hpp`:
- Replace `#include "txn/lock_manager.hpp"` and `#include "txn/ssi_manager.hpp"` (lines 50–51) with `#include "txn/lock_mode.hpp"`.
- Add forward declarations `class LockManager;` and `class SsiManager;` in the `namespace rocksql` forward-declaration block (lines 57–62).
- Verify no inline method in `txn.hpp` dereferences `lock_manager_` or `ssi_manager_` (if any does, move its definition into `src/txn/txn.cpp`).

- [ ] **Step 2: Add direct includes in TUs that actually use `LockManager` or `SsiManager`**

Build all targets (`cmake --build build -j`) and add direct `#include "txn/lock_manager.hpp"` / `#include "txn/ssi_manager.hpp"` strictly to the implementation `.cpp` files that dereference `LockManager` or `SsiManager` (expected: `src/txn/txn.cpp`, `src/txn/txn_manager.cpp`, `src/txn/txn_commit_barrier.cpp`, `src/txn/txn_commit_pipeline.cpp`, and any `tests/` file that relied on transitive inclusion — do NOT add them to `txn_manager.hpp` or any other header).

- [ ] **Step 3: Tighten fan-in ceilings in `scripts/check_layer_deps.py`**

Update `FAN_IN_LIMITS` in `scripts/check_layer_deps.py:42-43`:
- `"txn/lock_manager.hpp": 8.0` (down from `20.0`)
- `"txn/ssi_manager.hpp": 8.0` (down from `20.0`)

- [ ] **Step 4: Run `check_layer_deps.py`, full build, and `ctest -LE e2e`**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
ctest --test-dir build --output-on-failure -LE e2e
```
Expected: `txn/lock_manager.hpp` and `txn/ssi_manager.hpp` fan-in reported around ~2–4% (`[OK]`, limit `<= 8.0%`), full build succeeds with zero warnings, all CTests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/ scripts/check_layer_deps.py
git commit -m "refactor(txn): forward-declare LockManager and SsiManager in txn.hpp to slash fan-in"
```

---

### Task 3: Break `text_tokenizer.hpp` Fan-In (71.5% → ≤ 8.0%) via `common/base/index_enums.hpp` & `trigram_dnf.hpp`

**Files:**
- Create: `src/common/base/index_enums.hpp`
- Create: `src/common/types/trigram_dnf.hpp`
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/common/types/text_tokenizer.hpp`
- Modify: `src/common/types/trigram_query.hpp`
- Modify: `src/plan/physical_plan.hpp`
- Modify: `scripts/check_layer_deps.py` (add `common/types/text_tokenizer.hpp: 8.0` fan-in ceiling + register `index_enums.hpp` / `trigram_dnf.hpp` if tier allowlists list files explicitly)

**Interfaces:**
- Produces:
  - `src/common/base/index_enums.hpp` (stdlib-only leaf header in `namespace rocksql`) defining:
    - `enum class SidecarKind : uint8_t { COLUMNAR_REPLICA = 0, VECTOR_INDEX = 1, TEXT_INDEX = 2 };`
    - `enum class IndexAccessMethod : uint8_t { BTREE = 0, HNSW = 1, BM25 = 2, TRIGRAM = 3 };`
    - `enum class TextTokenizerKind : uint8_t { STANDARD = 0, ENGLISH = 1, SIMPLE = 2, JIEBA = 3 };` + `constexpr std::string_view TextTokenizerName(TextTokenizerKind) noexcept`
    - `enum class VectorDistanceMetric : uint8_t { L2 = 0, COSINE = 1, IP = 2 };`
    - `enum class VectorQuantization : uint8_t { NONE = 0, FP16 = 1, SQ8 = 2, BQ = 3 };` + `constexpr std::string_view VectorQuantizationName(VectorQuantization) noexcept` + `constexpr uint32_t DefaultRerankFactor(VectorQuantization) noexcept`
  - `src/common/types/trigram_dnf.hpp` (stdlib-only leaf header in `namespace rocksql::trigram_query`) defining `kMaxTrigramDnfBranches`, `kMaxGramsPerBranch`, `struct TrigramBranch`, `struct TrigramDnfQuery`.

- [ ] **Step 1: Create `src/common/base/index_enums.hpp` and `src/common/types/trigram_dnf.hpp`**

1. Create `src/common/base/index_enums.hpp` moving `TextTokenizerKind` + `TextTokenizerName` from `src/common/types/text_tokenizer.hpp` and `IndexAccessMethod`, `VectorDistanceMetric`, `VectorQuantization` + `VectorQuantizationName` + `DefaultRerankFactor` from `src/catalog/catalog_types.hpp`, plus adding `SidecarKind` (ready for Phase 3/4). Include strictly `<cstdint>` and `<string_view>`.
2. Create `src/common/types/trigram_dnf.hpp` moving `kMaxTrigramDnfBranches`, `kMaxGramsPerBranch`, `TrigramBranch`, and `TrigramDnfQuery` verbatim from `src/common/types/trigram_query.hpp:53-74`. Include strictly `<cstddef>`, `<string>`, and `<vector>`.

- [ ] **Step 2: Update `catalog_types.hpp`, `text_tokenizer.hpp`, `trigram_query.hpp`, and `physical_plan.hpp`**

1. `src/common/types/text_tokenizer.hpp`: `#include "common/base/index_enums.hpp"`, remove the moved `TextTokenizerKind` and `TextTokenizerName` definitions.
2. `src/catalog/catalog_types.hpp`: replace `#include "common/types/text_tokenizer.hpp"` with `#include "common/base/index_enums.hpp"`, remove the moved enum/helper definitions.
3. `src/common/types/trigram_query.hpp`: `#include "common/types/trigram_dnf.hpp"`, remove the moved `TrigramBranch`/`TrigramDnfQuery` definitions.
4. `src/plan/physical_plan.hpp`: replace `#include "common/types/trigram_query.hpp"` with `#include "common/types/trigram_dnf.hpp"`.
5. Build all targets (`cmake --build build -j`) and add explicit `#include "common/types/text_tokenizer.hpp"` or `#include "common/types/trigram_query.hpp"` to any `.cpp` file that previously got them transitively via `catalog_types.hpp` or `physical_plan.hpp`.

- [ ] **Step 3: Enforce `common/types/text_tokenizer.hpp <= 8.0%` fan-in in `scripts/check_layer_deps.py`**

Add `"common/types/text_tokenizer.hpp": 8.0` to `FAN_IN_LIMITS` in `scripts/check_layer_deps.py`.

- [ ] **Step 4: Run `check_layer_deps.py`, full build, and `ctest -LE e2e`**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
ctest --test-dir build --output-on-failure -LE e2e
```
Expected: `common/types/text_tokenizer.hpp` fan-in drops from `71.5%` to `~6.2%` (`[OK]`, limit `<= 8.0%`), zero warnings, all CTests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/ scripts/check_layer_deps.py
git commit -m "refactor(types,plan): extract index_enums.hpp and trigram_dnf.hpp to cut text_tokenizer fan-in"
```

---

### Task 4: Remove `<spdlog/common.h>` from `logging.hpp` & Make `spdlog::spdlog` `PRIVATE`

**Files:**
- Modify: `src/common/logging.hpp:34,109-151,260-264`
- Modify: `src/common/logging.cpp:485-525`
- Modify: `src/server/guc_registry.cpp:722-732`
- Modify: `tests/unit/logging_cli_test.cpp:447-458,1570-1575`
- Modify: `CMakeLists.txt:115,177-188`
- Modify: `scripts/check_layer_deps.py:1690-1715`

**Interfaces:**
- Produces:
  - `[[nodiscard]] Result<LogLevel> ParseLogLevel(std::string_view level_str);` in `src/common/logging.hpp` (zero `<spdlog/...>` includes in `logging.hpp`).
  - `spdlog::spdlog` moved to `PRIVATE` in `target_link_libraries(rocksql_common ...)`.
  - `spdlog_header_allowlist = {"common/logging.cpp"}` in `scripts/check_layer_deps.py`.

- [ ] **Step 1: Update `tests/unit/logging_cli_test.cpp` assertions to `LogLevel` first (TDD)**

In `tests/unit/logging_cli_test.cpp:448-457` and `1571-1572`, update `ParseLogLevel(...)` expectations from `spdlog::level::*` to `LogLevel::TRACE`, `LogLevel::DEBUG`, `LogLevel::INFO`, `LogLevel::WARN`, `LogLevel::ERROR`, `LogLevel::CRITICAL`, `LogLevel::OFF` (keeping the invalid `"verbose"` test verifying `!bad.ok()`).

- [ ] **Step 2: Run `logging_cli_test` build to confirm it fails against the old `spdlog::level::level_enum` return type**

Run:
```bash
cmake --build build --target rocksql_engine_unit_tests -j
```
Expected: FAIL to compile (`LogLevel` vs `spdlog::level::level_enum` mismatch).

- [ ] **Step 3: Decouple `logging.hpp` from `<spdlog/common.h>` and make `spdlog::spdlog` `PRIVATE`**

1. In `src/common/logging.hpp`:
   - Remove `#include <spdlog/common.h>`.
   - Remove `ToLogLevel(spdlog::level::level_enum)` and `ToSpdlogLevel(LogLevel)`.
   - Change `ParseLogLevel` declaration to `[[nodiscard]] Result<LogLevel> ParseLogLevel(std::string_view level_str);`.
2. In `src/common/logging.cpp`:
   - Move `ToSpdlogLevel(LogLevel)` (and `ToLogLevel` if needed internally) into the anonymous namespace of `logging.cpp`.
   - Update `ParseLogLevel` to return `Result<LogLevel>` (`LogLevel::TRACE`..`LogLevel::OFF`), preserving all existing aliases (`warn`/`warning`, `err`/`error`, `crit`/`critical`) and error `Status`.
   - Update any internal callers of `ParseLogLevel` inside `logging.cpp` (e.g. `InitLogging`).
3. In `src/server/guc_registry.cpp:730`:
   - Replace `const LogLevel new_level = ToLogLevel(parsed.value());` with `const LogLevel new_level = parsed.value();`.
4. In `CMakeLists.txt`:
   - Move `spdlog::spdlog` from `PUBLIC` to `PRIVATE` in `target_link_libraries(rocksql_common ...)` (lines 177–188) and update the DAG comment at line 115.
5. In `scripts/check_layer_deps.py:1690-1710`:
   - Tighten `spdlog_header_allowlist` from `{"common/logging.hpp", "common/logging.cpp"}` to `{"common/logging.cpp"}` and update the Rule 2ab comment.

- [ ] **Step 4: Run `check_layer_deps.py`, full build, and `logging_cli_test` + `ctest -LE e2e`**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
./build/rocksql_engine_unit_tests --gtest_filter="*Logging*:*LogLevel*"
ctest --test-dir build --output-on-failure -LE e2e
```
Expected: Zero `<spdlog/...>` headers exposed to any TU outside `logging.cpp`, full build succeeds with zero warnings, all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/common/logging.hpp src/common/logging.cpp src/server/guc_registry.cpp tests/unit/logging_cli_test.cpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(logging): confine spdlog to PRIVATE in rocksql_common and return LogLevel from ParseLogLevel"
```

---

### Task 5: Relocate `vector_quant.{hpp,cpp}` from `src/common/types/` to `src/vector_index/`

**Files:**
- Move: `src/common/types/vector_quant.hpp` → `src/vector_index/vector_quant.hpp`
- Move: `src/common/types/vector_quant.cpp` → `src/vector_index/vector_quant.cpp`
- Modify: `src/vector_index/hnsw_graph.hpp:52`
- Modify: `tests/unit/vector_quant_test.cpp:18`
- Modify: `CMakeLists.txt:162,312-318`

**Interfaces:**
- Produces: `src/vector_index/vector_quant.{hpp,cpp}` (same `namespace rocksql::vector_quant` API, compiled in `rocksql_execution` instead of `rocksql_common`).

- [ ] **Step 1: Move files and update include paths and file banners**

1. Move `src/common/types/vector_quant.hpp` → `src/vector_index/vector_quant.hpp` and `src/common/types/vector_quant.cpp` → `src/vector_index/vector_quant.cpp` (removing the old files cleanly — zero shim headers).
2. Update header banner comments and `#include "vector_index/vector_quant.hpp"` in `src/vector_index/vector_quant.cpp`, `src/vector_index/hnsw_graph.hpp:52`, and `tests/unit/vector_quant_test.cpp:18`.
3. In `CMakeLists.txt`, move `src/common/types/vector_quant.cpp` from `rocksql_common` (line 162) to `rocksql_execution` under `# vector_index` (lines 312–318) as `src/vector_index/vector_quant.cpp`.

- [ ] **Step 2: Build and run vector tests + `check_layer_deps.py`**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_execution_tests -j
./build/rocksql_execution_tests --gtest_filter="*VectorQuant*:*Hnsw*"
```
Expected: `check_layer_deps.py` passes (Rule 3d vector firewall green), zero warnings, all vector quantization & HNSW tests PASS.

- [ ] **Step 3: Commit**

```bash
git add src/common/types/ src/vector_index/ tests/unit/vector_quant_test.cpp CMakeLists.txt
git commit -m "refactor(vector_index): relocate vector_quant kernels out of common/types"
```

---

### Task 6: Isolate Generated `jieba_dict_data.cpp` in CMake & `check_layer_deps.py` + Full Phase 1 Verification

**Files:**
- Modify: `CMakeLists.txt:155-176,1038-1055`
- Modify: `scripts/check_layer_deps.py:2255-2290`

**Interfaces:**
- Produces:
  - `src/common/types/jieba_dict_data.cpp` marked `COMPILE_OPTIONS "-w"` and `SKIP_LINTING ON` in `CMakeLists.txt`.
  - `tidy` target excludes `jieba_dict_data.cpp`.
  - `check_layer_deps.py` excludes generated binary asset `common/types/jieba_dict_data.cpp` from the human-authored 2,500-LOC TU advisory.

- [ ] **Step 1: Mark `jieba_dict_data.cpp` as generated asset in `CMakeLists.txt` and `scripts/check_layer_deps.py`**

1. In `CMakeLists.txt` (right after `add_library(rocksql_common STATIC ...)`):
   ```cmake
   set_source_files_properties(src/common/types/jieba_dict_data.cpp PROPERTIES
     COMPILE_OPTIONS "-w"
     SKIP_LINTING ON
   )
   ```
2. In `CMakeLists.txt` `tidy` target (line 1048):
   Change the regex passed to `run-clang-tidy` to skip `jieba_dict_data.cpp`, e.g.:
   `"^${CMAKE_CURRENT_SOURCE_DIR}/src/(?!.*jieba_dict_data\\.cpp$).*\\.cpp$"`
3. In `scripts/check_layer_deps.py` TU-size advisory loop (around line 2263):
   Define `generated_binary_assets = {"common/types/jieba_dict_data.cpp"}` (explicitly documented as generated binary data asset, not a general whitelist) and skip those entries in the 2,500-LOC advisory while printing a single `[OK]` note that generated binary data assets were excluded.

- [ ] **Step 2: Run Full Phase 1 Green Gate**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
ctest --test-dir build --output-on-failure -LE e2e
cmake --build build --target format-check
```
Expected:
- `check_layer_deps.py` passes with:
  - `txn/lock_manager.hpp` ≤ `8.0%` (`[OK]`)
  - `txn/ssi_manager.hpp` ≤ `8.0%` (`[OK]`)
  - `common/types/text_tokenizer.hpp` ≤ `8.0%` (`[OK]`)
  - `jieba_dict_data.cpp` no longer emitted as a 2,500-LOC warning (only the 3 remaining Phase 7 files: `live_tables.cpp`, `parse_stmt.cpp`, `bind_ddl.cpp`).
- Zero build warnings across all targets.
- 100% of `ctest -LE e2e` passes.
- `format-check` passes (run `cmake --build build --target format` first if any edited file needs formatting).

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt scripts/check_layer_deps.py
git commit -m "chore(build): isolate generated jieba_dict_data.cpp from clang-tidy and TU-size advisory"
```
