# Domain Test Suite Consolidation & Per-Subsystem Unit Binaries Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retire all 62 `phase*`-numbered test files and `Phase\d` test identifiers across `tests/{unit,integration,e2e}/`, split monolithic `rocksql_unit_tests` into 5 layer-linked subsystem unit test binaries aligned with the 14-library acyclic CMake DAG, and enforce test naming and header-isolation boundaries in `scripts/check_layer_deps.py` (Rule `2w`).

**Architecture:** Use `git mv` 1-to-1 renames to preserve full git history while updating C++ `TEST(...)` suites/cases, Python `def test_*` functions, and top-of-file banners. Add a minimal `tests/unit/execution_test_env_init.cpp` (calling only `rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()`) and strip 5 dead `binder/` includes so `rocksql_execution_tests` links strictly `rocksql_execution` and `rocksql_storage_txn_tests` links strictly `rocksql_catalog`.

**Tech Stack:** C++20, CMake 3.22+, Ninja, GoogleTest (`gtest_discover_tests`), CTest labels, Python 3 (`pytest`, `scripts/check_layer_deps.py`), ASan+UBSan, TSan.

**Spec:** [2026-12-08-p7-w4c-test-consolidation-and-unit-binary-split-design.md](../specs/2026-12-08-p7-w4c-test-consolidation-and-unit-binary-split-design.md)

## Global Constraints

- Zero edits to production `src/` files.
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Exact test count parity: `607` unit tests (sum across all 5 unit binaries), `270` integration tests, `20` SLT tests (`897` non-E2E total), and `1` `e2e_pytest` target (`100` pytest cases).
- Clean `git mv` renames and grouped commits; never include milestone numbers (`phase*` / `wave*`) in commit messages.
- All 4 final verification gates run strictly sequentially after the final code edit.

## Review Focus

- **Stale CTest discovery caches after target split**: removing `rocksql_unit_tests` and adding 5 new targets must not leave stale `*_tests.cmake` references or double-count/miss any of the 607 unit tests (`ctest -N -L unit` must report exactly 607).
- **Standalone execution-binary kernel registration**: `rocksql_execution_tests` links only `rocksql_execution` (no `rocksql_binder`), so tests calling `FunctionRegistry::Instance().LookupAggregate` / `LookupTable` (`agg_radix_sort_test.cpp`, `native_parallel_exec_test.cpp`, `session_activity_test.cpp`) must succeed via `execution_test_env_init.cpp` calling `rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()`.
- **Domain terms vs milestone numbers in Rule `2w`**: `TwoPhaseAnalyzeExactParityAndImmediateSnapshotUnpin` must NOT trigger Rule `2w`, while `Phase\d` in suite names or case names and `phase\d` in source filenames or Python test defs MUST trigger Rule `2w`.
- **Stale `__pycache__/test_phase*.pyc` files**: stale bytecode caches under `tests/e2e/__pycache__/` must be removed and Rule `2w` must scan only source files (`.cpp`, `.hpp`, `.py`, skipping `__pycache__`).
- **Dynamic `CMakeLists.txt` target parsing in Rule `2w`**: multi-line `add_executable(...)` parsing must extract every source TU of `rocksql_storage_txn_tests`, `rocksql_execution_tests`, and `rocksql_frontend_opt_tests` (failing loudly if any target is missing or empty) and reject forbidden module includes.

---

### Task 1: Rename 24 Unit Tests, Clean 5 Dead `binder/` Includes, & Clean Unit `Phase\d` Suites/Cases

**Files:**
- Rename: all 24 `tests/unit/phase*.cpp` files per Spec §4.2.A via `git mv`.
- Modify: all 24 renamed files (suite names, banner comments, fold `ReviewFindingsRegressionSuite` into `OptimizerRewritesTest`, delete 5 dead `#include "binder/..."` lines).
- Modify: `tests/unit/dml_index_parser_binder_test.cpp`, `tests/unit/mdl_extractor_test.cpp`, `tests/unit/parser_test.cpp` (3 test case renames per Spec §4.2.D).
- Modify: `CMakeLists.txt` (update the 24 renamed unit test paths).

- [ ] **Step 1:** Run `git mv` for all 24 `tests/unit/phase*.cpp` files per Spec §4.2.A.
- [ ] **Step 2:** Rename all 24 `TEST(Phase..., ...)` suite names, fold `ReviewFindingsRegressionSuite` in `optimizer_rewrites_test.cpp` into `OptimizerRewritesTest`, rename the 5 milestone-numbered test cases per Spec §4.2.D, update file header banners, and delete the 5 dead `#include "binder/..."` lines in `storage_exec_bka_test.cpp`, `expr_state_engine_test.cpp`, `hash_join_swisstable_test.cpp`, `agg_radix_sort_test.cpp`, and `native_parallel_exec_test.cpp`.
- [ ] **Step 3:** Update the 24 unit test file paths in `CMakeLists.txt`.
- [ ] **Step 4:** Build `rocksql_unit_tests` (`cmake --build --preset default --target rocksql_unit_tests -j8`, 0 warnings) and verify `ctest --preset default -N -L unit` reports exactly `607` tests with 0 `Phase\d` matches.
- [ ] **Step 5:** Commit with `refactor(tests): rename unit test files and suites to domain names`.

---

### Task 2: Split `rocksql_unit_tests` into 5 Layer-Linked Subsystem Unit Binaries

**Files:**
- Create: `tests/unit/execution_test_env_init.cpp`
- Modify: `CMakeLists.txt` (replace `rocksql_unit_tests` with `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`, `rocksql_engine_unit_tests`)

**Interfaces:**
- Consumes: `rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()` from `src/execution/functions/builtin_kernels.hpp`.
- Produces: 5 CTest targets with labels `"unit;storage_txn"`, `"unit;execution"`, `"unit;frontend_opt"`, `"unit;server_wire"`, `"unit;engine_unit"`.

- [ ] **Step 1:** Create `tests/unit/execution_test_env_init.cpp` registering a GTest `::testing::Environment` that calls `rocksql::execution::EnsureBuiltinFunctionKernelsRegistered()` (with zero `binder/` includes).
- [ ] **Step 2:** Replace `rocksql_unit_tests` in `CMakeLists.txt` with the 5 unit test executables and exact source lists, link libraries, RocksDB include dirs, and CTest labels from Spec §4.1.
- [ ] **Step 3:** Build all 5 unit binaries (`cmake --build --preset default -j8`, 0 warnings).
- [ ] **Step 4:** Verify `ctest --preset default -L storage_txn`, `-L execution`, `-L frontend_opt`, `-L server_wire`, `-L engine_unit` all pass and sum to exactly `607/607` unit tests (and `ctest --preset default -L unit` passes `607/607`).
- [ ] **Step 5:** Commit with `build(cmake): split unit tests into five layer-linked subsystem binaries`.

---

### Task 3: Rename 22 Integration Tests & Suites

**Files:**
- Rename: all 22 `tests/integration/phase*.cpp` files per Spec §4.2.B via `git mv`.
- Modify: all 22 renamed files (suite names + file header banners).
- Modify: `CMakeLists.txt` (`rocksql_integration_tests` source list).

- [ ] **Step 1:** Run `git mv` for all 22 `tests/integration/phase*.cpp` files per Spec §4.2.B.
- [ ] **Step 2:** Rename all 22 `TEST(Phase...IntegrationTest, ...)` suite names to their domain names from Spec §4.2.B and update file header banners.
- [ ] **Step 3:** Update the 22 paths in `CMakeLists.txt`.
- [ ] **Step 4:** Build `rocksql_integration_tests` (`0` warnings) and run `ctest --preset default -L integration --output-on-failure -j4` (exact `270/270` PASS, 0 `Phase\d` names).
- [ ] **Step 5:** Commit with `refactor(tests): rename integration test files and suites to domain names`.

---

### Task 4: Rename 16 E2E Tests, Clean 19 `def test_phase*` Functions, & Add Rule `2w`

**Files:**
- Rename: all 16 `tests/e2e/test_phase*.py` files per Spec §4.2.C via `git mv`.
- Modify: the 15 renamed E2E files with `def test_phase*` + 3 existing domain-named E2E files (`test_cost_model_fk.py`, `test_physical_opt_stream_agg.py`, `test_dphyp_hypergraph.py`) per Spec §4.2.C.
- Delete: stale `tests/e2e/__pycache__/test_phase*.pyc`.
- Modify: `scripts/check_layer_deps.py` (add Rule `2w` per Spec §4.3).

- [ ] **Step 1:** Run `git mv` for all 16 `tests/e2e/test_phase*.py` files and delete stale `tests/e2e/__pycache__/test_phase*.pyc`.
- [ ] **Step 2:** Rename all 19 `def test_phase*` functions across the 18 E2E files per Spec §4.2.C and update file docstrings/banners.
- [ ] **Step 3:** Implement Rule `2w` in `scripts/check_layer_deps.py`:
  - Zero `phase\d` filenames across `tests/{unit,integration,e2e}/` (scanning only `.cpp`/`.hpp`/`.py`, skipping `__pycache__`).
  - Zero `Phase\d` in C++ `TEST(?:_F|_P)?\(` suite or case names (preserving `TwoPhase*`), and zero `phase\d` in Python `def`/`class` declarations under `tests/e2e/*.py`.
  - Parse `add_executable(...)` targets `rocksql_storage_txn_tests`, `rocksql_execution_tests`, and `rocksql_frontend_opt_tests` from `CMakeLists.txt` (asserting each is non-empty) and enforce their exact header-isolation boundaries from Spec §4.3.
- [ ] **Step 4:** Verify `python3 scripts/check_layer_deps.py` PASS (Rules `2a`–`2w`, 0 SCCs) and `ctest --preset default -L e2e --output-on-failure` PASS (`100` pytest cases).
- [ ] **Step 5:** Commit with `refactor(tests): rename e2e tests to domain names and add test hygiene firewall rule`.

---

### Task 5: Whole-Branch Adversarial Review, 4 Sequential Verification/Sanitizer Gates, & Doc Sync

**Files:**
- Modify: `docs/superpowers/specs/2026-12-08-p7-w4c-test-consolidation-and-unit-binary-split-design.md` (`Status: Completed` + `## 6. Verification Summary`)
- Modify: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (`Wave 4c` `[x]` Complete + Wave 4 checklist item `[x]`)

- [ ] **Step 1:** Dispatch a fresh `research` subagent ("Wave 4c Whole-Branch Reviewer") to audit all Wave 4c commits against Spec §§1–5 and Review Focus; fix any Critical/Important findings and commit before running final gates.
- [ ] **Step 2 (Gate 1/4):** Run `python3 scripts/check_layer_deps.py` (Rules `2a`–`2w` PASS, 0 SCCs).
- [ ] **Step 3 (Gate 2/4):** Run `cmake --build --preset default -j8` (`0` warnings), `ctest --preset default -LE e2e --output-on-failure -j4` (exact `897/897` PASS), verify per-subsystem unit label counts sum to `607`, and run `ctest --preset default -L e2e --output-on-failure` (`1/1` PASS, `100` pytest cases).
- [ ] **Step 4 (Gate 3/4):** Run `cmake --build --preset asan-ubsan -j8` (`0` warnings) and `ctest --preset asan-ubsan -L "storage_txn|execution" --output-on-failure -j4` (`0` errors, `0` leaks).
- [ ] **Step 5 (Gate 4/4):** Run `cmake --build --preset tsan -j8` (`0` warnings) and `ctest --preset tsan -L execution --output-on-failure -j4` (`0` data races).
- [ ] **Step 6:** Update the Wave 4c spec and master architecture roadmap, and commit with `docs: record domain test consolidation and unit binary split completion`.
