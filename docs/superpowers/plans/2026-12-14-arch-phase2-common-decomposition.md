# Architecture Consolidation Phase 2: `src/common/` 4-Module Decomposition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the bloated `src/common/` directory (87 files / ~119k LOC) into four clean, strictly acyclic top-level modules — `src/common/` (pure 4-tier foundation `base -> types -> obs -> vector` with zero root files and zero outgoing module dependencies), `src/notify/` (SQL `LISTEN/NOTIFY` pub/sub broker), `src/text/` (multilingual tokenization, Jieba + generated dictionary asset, BM25 & Trigram query engines), and `src/runtime/` (memory pool, spill engine, cooperative scheduler, workload budget, and pool-backed tuple/SwissTable containers) — while keeping the 6 coarse CMake static libraries and 0 SCCs intact.

**Architecture:** Four self-contained, independently green move-and-rewire tasks ordered from smallest blast radius to largest (`notify` → `text` → `common/obs` → `runtime`), each deleting old paths immediately (zero shim headers), updating `CMakeLists.txt` and `scripts/check_layer_deps.py` atomically in the same task, and verifying zero warnings + `format-check` + tests.

**Tech Stack:** C++20, CMake + Ninja + vcpkg (`build/` preset), GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`, `scripts/build_jieba_dict.py`), `clang-format`.

**Spec:** [2026-12-14-architecture-consolidation-design.md](../specs/2026-12-14-architecture-consolidation-design.md) (§5.1, §6 Phase 2)

## Global Constraints

- C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), `-Wall -Wextra -Wpedantic`, zero `src/` compiler warnings.
- Zero `dynamic_cast`, zero session/query `thread_local` outside the mechanical allowlist.
- Zero lingering compatibility/forwarding shim headers: every moved file deletes its old path and updates all `#include`s across `src/`, `tests/`, and `benchmarks/` in the same task.
- Retain the 6 coarse CMake static libraries (`rocksql_common` continues compiling `src/common/`, `src/notify/`, `src/text/`, and `src/runtime/`); fine-grained 18-module acyclicity (`0 SCCs`) is enforced by `scripts/check_layer_deps.py`.
- Zero SQL, wire-protocol, GUC, or on-disk format changes; `scripts/build_jieba_dict.py` remains runnable and generates into `src/text/assets/jieba_dict_data.cpp`.
- Respect project code-style conventions (`clang-format` Google C++20 80-col, canonical sorted `#include` blocks, updated file header banners, logical blank lines, and clear layering-invariant comments).

## Review Focus

1. **Zero `common <-> runtime` cycle (0 SCC)**: `blocking_wait_scope.{hpp,cpp}` MUST land in `src/common/obs/` (so `common/obs/session_activity.cpp` never reaches into `src/runtime/`), and `tuple_data_collection.{hpp,cpp}`, `row_layout.cpp`, `row_layout_codec.cpp`, `tuple_data_internal.hpp`, and `hash_table.hpp` MUST move into `src/runtime/` (so `src/common/vector/` has zero dependency on `runtime/memory_pool.hpp`). *(Pinned by Task 3 & Task 4 `check_layer_deps.py` 0-SCC + `common` zero-outgoing-dep check.)*
2. **No stale references to old `common/` paths in `check_layer_deps.py`, `CMakeLists.txt`, `scripts/build_jieba_dict.py`, or `benchmarks/`**: Rule 2n (`thread_local` allowlist), Rule 2aa/2ab (`spdlog`, `lz4`/`zstd` allowlists), Rule 2ac (`*_internal.hpp` privacy regexes), `FAN_IN_CEILINGS_PCT` (`text/text_tokenizer.hpp`), `generated_binary_assets` (`text/assets/jieba_dict_data.cpp`), and `tidy` exclusion regex must all point to the new paths with zero dead entries. *(Pinned by Task 1–4 `check_layer_deps.py` + full build incl. benchmark binaries.)*
3. **Strict isolation of `src/notify/` and `src/text/`**: `src/notify/` may depend ONLY on `common/base` and `common/obs` (never `runtime`, `text`, or domain modules), and `src/text/` may depend ONLY on `common/base` (never `common/types`, `common/obs`, `common/vector`, `runtime`, `notify`, or domain modules); `src/catalog/` must remain strictly forbidden from including `text/` or `notify/`. *(Pinned by Task 1 & Task 2 `check_layer_deps.py` firewalls.)*
4. **Private internal header confinement across moved modules**: `runtime/spill_internal.hpp`, `runtime/scheduler_internal.hpp`, and `runtime/tuple_data_internal.hpp` must stay strictly confined to their sibling implementation TUs in `src/runtime/` (Rule 2ac), and `src/common/` root must contain strictly ZERO loose files after Task 4. *(Pinned by Task 4 `check_layer_deps.py` Rule 2d + Rule 2ac.)*
5. **Reproducible Jieba dictionary codegen**: `scripts/build_jieba_dict.py` must emit `#include "text/assets/jieba_dict_data.hpp"` and write to `src/text/assets/jieba_dict_data.cpp` by default, and `jieba_tokenizer_test` + `bm25_hybrid_search_integration_test` must pass cleanly. *(Pinned by Task 2 script check + unit/integration tests.)*

---

## File Structure

- **New Top-Level Modules under `src/` (compiled into `rocksql_common`)**:
  - `src/notify/`: `notification_broker.{hpp,cpp}`
  - `src/text/`: `text_tokenizer.{hpp,cpp}`, `jieba_tokenizer.{hpp,cpp}`, `text_query.{hpp,cpp}`, `trigram_query.{hpp,cpp}`, `trigram_dnf.hpp`, plus `src/text/assets/jieba_dict_data.{hpp,cpp}`
  - `src/runtime/`: `memory_pool.{hpp,cpp}`, `spill_engine.{hpp,cpp}`, `spill_stream.cpp`, `spill_io_helpers.cpp`, `spill_internal.hpp`, `sorted_spill_file.{hpp,cpp}`, `cooperative_scheduler.{hpp,cpp}`, `scheduler_workers.cpp`, `scheduler_internal.hpp`, `workload_budget.{hpp,cpp}`, `tuple_data_collection.{hpp,cpp}`, `row_layout.cpp`, `row_layout_codec.cpp`, `tuple_data_internal.hpp`, `hash_table.hpp`
- **Cleaned `src/common/` (strictly 4 subdirs, ZERO root files)**:
  - `src/common/base/`: unchanged (15 files)
  - `src/common/types/`: pure SQL types & codecs only (17 files: `type`, `value*`, `timezone`, `composite_codec`, `jsonb*`, `vector_codec`, `vector_ops`)
  - `src/common/obs/`: `logging.{hpp,cpp}`, `flight_recorder.{hpp,cpp}`, `session_activity.{hpp,cpp}`, `blocking_wait_scope.{hpp,cpp}`, `engine_telemetry.hpp` (9 files)
  - `src/common/vector/`: `vector.{hpp,cpp}`, `data_chunk.{hpp,cpp}`, `chunk_utils.{hpp,cpp}`, `type_traits.hpp`, `validity_mask.hpp` (8 files)
- **Updated Build & Governance**:
  - `CMakeLists.txt`, `scripts/check_layer_deps.py`, `scripts/build_jieba_dict.py`

---

### Task 1: Extract `src/notify/` (`NotificationBroker`) out of `src/common/`

**Files:**
- Move: `src/common/notification_broker.hpp` → `src/notify/notification_broker.hpp`
- Move: `src/common/notification_broker.cpp` → `src/notify/notification_broker.cpp`
- Modify: all files including `"common/notification_broker.hpp"` (7 files across `src/` and `tests/`: `src/function/builtins/pg_catalog.cpp`, `src/function/builtins/table.cpp`, `src/server/database.hpp`, `src/server/session.hpp`, `src/server/wire/pg_connection.cpp`, `tests/unit/notification_broker_test.cpp`, plus `src/notify/notification_broker.cpp`)
- Modify: `CMakeLists.txt`, `scripts/check_layer_deps.py`

**Interfaces:**
- Produces: `src/notify/notification_broker.{hpp,cpp}` (same `namespace rocksql` symbols: `NotificationBroker`, `NotifyMailbox`, `SessionNotifyState`); dedicated `notify` firewall rule in `scripts/check_layer_deps.py` allowing only `{common/base, common/observability, notify}` (updated to `common/obs` in Task 3).

- [ ] **Step 1: Move `notification_broker.{hpp,cpp}` to `src/notify/` and update banners & includes**

1. Create `src/notify/` and move `src/common/notification_broker.{hpp,cpp}` → `src/notify/notification_broker.{hpp,cpp}`.
2. Update the file header banners and layering-invariant comment in `src/notify/notification_broker.{hpp,cpp}`.
3. Rewrite `#include "common/notification_broker.hpp"` → `#include "notify/notification_broker.hpp"` across `src/`, `tests/`, and `benchmarks/` (sorting include lines canonically).
4. Update `CMakeLists.txt` (`rocksql_common` sources: `src/notify/notification_broker.cpp`).

- [ ] **Step 2: Update `scripts/check_layer_deps.py` for the `notify` module firewall**

1. Remove `"notification_broker.hpp"` and `"notification_broker.cpp"` from `COMMON_RES_FILES`, add `"notify"` to `DOMAIN_MODULES`.
2. Add a dedicated `notify` firewall check asserting `src/notify/` may depend ONLY on `{"common/base", "common/observability", "notify"}` (zero `common/types`, `common/vector`, `common/resource`, or upper modules).
3. Allow `"notify"` strictly in `function/` and `server/` (verifying `storage/`, `txn/`, `catalog/`, `columnar/`, `vector_index/`, `text_index/`, `execution/`, `parser/`, `binder/`, `optimizer/`, `ddl/` cannot include `notify/`).

- [ ] **Step 3: Format, verify firewall, build, and run notify unit + integration tests**

Run:
```bash
clang-format -i src/notify/notification_broker.hpp src/notify/notification_broker.cpp src/function/builtins/pg_catalog.cpp src/function/builtins/table.cpp src/server/database.hpp src/server/session.hpp src/server/wire/pg_connection.cpp tests/unit/notification_broker_test.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_execution_tests rocksql_integration_tests rocksql_server_wire_tests -j
./build/rocksql_execution_tests --gtest_filter="*NotificationBroker*"
./build/rocksql_integration_tests --gtest_filter="*ListenNotify*"
```
Expected: `check_layer_deps.py` passes (0 SCCs, `notify` firewall `[OK]`), zero `src/` warnings, all notify unit & integration tests PASS.

- [ ] **Step 4: Commit**

```bash
git add src/common/ src/notify/ src/function/ src/server/ tests/unit/notification_broker_test.cpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(notify): extract NotificationBroker from src/common into standalone src/notify module"
```

---

### Task 2: Extract `src/text/` (Tokenizers, Jieba + Assets, BM25 & Trigram Query Engines) out of `src/common/types/`

**Files:**
- Move:
  - `src/common/types/text_tokenizer.{hpp,cpp}` → `src/text/text_tokenizer.{hpp,cpp}`
  - `src/common/types/jieba_tokenizer.{hpp,cpp}` → `src/text/jieba_tokenizer.{hpp,cpp}`
  - `src/common/types/text_query.{hpp,cpp}` → `src/text/text_query.{hpp,cpp}`
  - `src/common/types/trigram_query.{hpp,cpp}` → `src/text/trigram_query.{hpp,cpp}`
  - `src/common/types/trigram_dnf.hpp` → `src/text/trigram_dnf.hpp`
  - `src/common/types/jieba_dict_data.{hpp,cpp}` → `src/text/assets/jieba_dict_data.{hpp,cpp}`
- Modify: all ~21 files across `src/`, `tests/`, `benchmarks/` including those headers; `CMakeLists.txt`; `scripts/build_jieba_dict.py`; `scripts/check_layer_deps.py`

**Interfaces:**
- Produces: `src/text/` module (including `src/text/assets/jieba_dict_data.{hpp,cpp}`), strictly depending ONLY on `common/base/` (+ `zstd` confined to `text/jieba_tokenizer.cpp`); `scripts/check_layer_deps.py` enforces `text` firewall and `text/text_tokenizer.hpp <= 8.0%`.

- [ ] **Step 1: Move files into `src/text/` and `src/text/assets/` and update banners, includes, and codegen script**

1. Create `src/text/` and `src/text/assets/` and move all 11 files cleanly (zero shims left in `src/common/types/`).
2. Update file header banners and layering-invariant comments in the moved headers/sources.
3. Rewrite all `#include "common/types/{text_tokenizer,jieba_tokenizer,text_query,trigram_query,trigram_dnf}.hpp"` → `"text/..."` and `"common/types/jieba_dict_data.hpp"` → `"text/assets/jieba_dict_data.hpp"` across `src/`, `tests/`, and `benchmarks/` (keep include blocks sorted).
4. Update `scripts/build_jieba_dict.py` default output path, header banner comment, and `#include "text/assets/jieba_dict_data.hpp"`.
5. Update `CMakeLists.txt` (`rocksql_common` source list, `set_source_files_properties(src/text/assets/jieba_dict_data.cpp PROPERTIES COMPILE_OPTIONS "-w" SKIP_LINTING ON)`, and `tidy` regex).

- [ ] **Step 2: Update `scripts/check_layer_deps.py` for the `text` module firewall**

1. Add `"text"` to `DOMAIN_MODULES` and update `FAN_IN_CEILINGS_PCT`: `"text/text_tokenizer.hpp": 8.0`.
2. Add a dedicated `text` firewall check asserting `src/text/` depends strictly on `{"common/base", "text"}` (zero `common/types`, `common/observability`, `common/vector`, `common/resource`, `notify`, or domain modules).
3. Permit `"text"` in `function/`, `plan/`, `text_index/`, `execution/`, `optimizer/`, `ddl/`, `server/` — explicitly keeping `storage/`, `txn/`, `catalog/`, `columnar/`, `vector_index/`, `parser/`, `binder/` free of `text/`.
4. Update `lz4_zstd_allowlist` (`"text/jieba_tokenizer.cpp"`) and `generated_binary_assets` (`"text/assets/jieba_dict_data.cpp"`).

- [ ] **Step 3: Format, verify firewall, build, and run text/Jieba/BM25/Trigram tests**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
./build/rocksql_execution_tests --gtest_filter="*Text*:*Bm25*:*Trigram*:*Jieba*"
./build/rocksql_frontend_opt_tests --gtest_filter="*Bm25*:*Trigram*:*Explain*"
./build/rocksql_integration_tests --gtest_filter="*Bm25*:*Trigram*"
python3 -m py_compile scripts/build_jieba_dict.py
```
Expected: `check_layer_deps.py` passes (`text/text_tokenizer.hpp` ~6.2% `<= 8.0%`, `text` firewall `[OK]`), full build + `format-check` clean, all unit & integration tests PASS.

- [ ] **Step 4: Commit**

```bash
git add src/common/types/ src/text/ src/ tests/ benchmarks/ CMakeLists.txt scripts/check_layer_deps.py scripts/build_jieba_dict.py
git commit -m "refactor(text): extract tokenizers, Jieba assets, and BM25/Trigram query engines into src/text"
```

---

### Task 3: Organize Observability into `src/common/obs/`

**Files:**
- Move:
  - `src/common/logging.{hpp,cpp}` → `src/common/obs/logging.{hpp,cpp}`
  - `src/common/flight_recorder.{hpp,cpp}` → `src/common/obs/flight_recorder.{hpp,cpp}`
  - `src/common/session_activity.{hpp,cpp}` → `src/common/obs/session_activity.{hpp,cpp}`
  - `src/common/blocking_wait_scope.{hpp,cpp}` → `src/common/obs/blocking_wait_scope.{hpp,cpp}`
  - `src/common/engine_telemetry.hpp` → `src/common/obs/engine_telemetry.hpp`
- Modify: ~120 files across `src/`, `tests/`, `benchmarks/` including those 5 headers; `CMakeLists.txt`; `scripts/check_layer_deps.py`

**Interfaces:**
- Produces: `src/common/obs/` subdirectory (`common/obs/{logging,flight_recorder,session_activity,blocking_wait_scope,engine_telemetry}.hpp`), zero observability files left at `src/common/` root.

- [ ] **Step 1: Move observability files into `src/common/obs/` and rewrite all `#include`s cleanly**

1. Create `src/common/obs/` and move all 9 files cleanly.
2. Update file header banners and layering comments inside `src/common/obs/*`.
3. Mechanically rewrite `"common/{logging,flight_recorder,session_activity,blocking_wait_scope,engine_telemetry}.hpp"` → `"common/obs/..."` across `src/`, `tests/`, and `benchmarks/`, then run `cmake --build build --target format` (or `clang-format -i` on modified files) so all include blocks stay canonically sorted and formatted.
4. Update `CMakeLists.txt` (`rocksql_common` sources for the 4 `.cpp` files).

- [ ] **Step 2: Update `scripts/check_layer_deps.py` for `common/obs/`**

1. Update `module_of()` to recognize `common/obs` directly as a subdir (removing `COMMON_OBS_FILES` root-file allowlist; updating `common/observability` references → `common/obs`, and allowing `{"base", "types", "obs", "vector"}` subdirs under `src/common/`).
2. Update Rule 2n `thread_local` allowlist (`"common/obs/blocking_wait_scope.cpp"`, `"common/obs/logging.cpp"`).
3. Update Rule 2aa/2ab `spdlog` allowlist (`"common/obs/logging.cpp"`).
4. Update `notify` firewall allowed set to `{"common/base", "common/obs", "notify"}`.

- [ ] **Step 3: Verify firewall, full build, `format-check`, and logging/activity tests**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
./build/rocksql_server_wire_tests --gtest_filter="*Logging*:*LogLevel*"
./build/rocksql_execution_tests --gtest_filter="*SessionActivity*"
```
Expected: `check_layer_deps.py` passes, zero `src/` warnings, `format-check` passes, all logging & session-activity tests PASS.

- [ ] **Step 4: Commit**

```bash
git add src/ tests/ benchmarks/ CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(common): organize logging, telemetry, flight recorder, and session activity under common/obs"
```

---

### Task 4: Extract `src/runtime/` & Enforce Zero-Root, 4-Tier `src/common/` + Full Green Gate

**Files:**
- Move from `src/common/` root → `src/runtime/`:
  - `memory_pool.{hpp,cpp}`
  - `spill_engine.{hpp,cpp}`, `spill_stream.cpp`, `spill_io_helpers.cpp`, `spill_internal.hpp`
  - `sorted_spill_file.{hpp,cpp}`
  - `cooperative_scheduler.{hpp,cpp}`, `scheduler_workers.cpp`, `scheduler_internal.hpp`
  - `workload_budget.{hpp,cpp}`
- Move from `src/common/vector/` → `src/runtime/`:
  - `tuple_data_collection.{hpp,cpp}`, `row_layout.cpp`, `row_layout_codec.cpp`, `tuple_data_internal.hpp`
  - `hash_table.hpp`
- Modify: ~136 files across `src/`, `tests/`, `benchmarks/` including those headers; `CMakeLists.txt`; `scripts/check_layer_deps.py`

**Interfaces:**
- Produces:
  - `src/runtime/` top-level module (allowed deps: `{common/base, common/types, common/obs, common/vector, runtime}`; zero `text`, `notify`, or domain modules).
  - `src/common/` strictly 4 subdirectories (`base/`, `types/`, `obs/`, `vector/`) with **ZERO loose root files** and **ZERO outgoing module dependencies** (`base -> types -> obs -> vector`).
  - 18 strictly acyclic logical modules (`0 SCCs`) enforced by `scripts/check_layer_deps.py`.

- [ ] **Step 1: Move runtime and pool-backed tuple/hash files into `src/runtime/` and rewrite all `#include`s**

1. Create `src/runtime/` and move all 19 files cleanly (leaving zero files in `src/common/` root and leaving `src/common/vector/` with strictly the 8 pure `Vector`/`DataChunk` files).
2. Update file header banners and layering comments inside `src/runtime/*`.
3. Mechanically rewrite `"common/{memory_pool,spill_engine,spill_internal,sorted_spill_file,cooperative_scheduler,scheduler_internal,workload_budget}.hpp"` and `"common/vector/{tuple_data_collection,tuple_data_internal,hash_table}.hpp"` → `"runtime/..."` across `src/`, `tests/`, and `benchmarks/`.
4. Update `CMakeLists.txt` (`rocksql_common` sources and DAG comment reflecting `common/`, `text/`, `notify/`, `runtime/`).

- [ ] **Step 2: Update `scripts/check_layer_deps.py` for zero-root `src/common/` and `src/runtime/` firewall**

1. Remove `COMMON_RES_FILES` and `common/resource` completely; add `"runtime"` to `DOMAIN_MODULES`.
2. Tighten Rule 2d: `src/common/` allows **strictly ZERO files at `src/common/` root** and **strictly subdirs `{"base", "types", "obs", "vector"}`**, with 4-tier internal DAG `common/base -> common/types -> common/obs -> common/vector` and zero outgoing edges to `runtime` or any other module. Remove the obsolete `src/runtime (retired)` check.
3. Add explicit `src/runtime/` firewall: allowed deps strictly `{"common/base", "common/types", "common/obs", "common/vector", "runtime"}` (zero `text`, `notify`, `storage`, `txn`, `catalog`, or upper modules).
4. Update lower-layer/frontend/sidecar allowed sets (`storage/` forbids `runtime`; `txn/` and `catalog/` allow `runtime`; `parser/` forbids `runtime`; `columnar/`, `vector_index/`, `text_index/` allow `runtime`).
5. Update Rule 2n (`"runtime/cooperative_scheduler.cpp"`), Rule 2ab (`"runtime/spill_io_helpers.cpp"`), and Rule 2ac private internal header rules (`"runtime/tuple_data_internal.hpp"`, `"runtime/spill_internal.hpp"`, `"runtime/scheduler_internal.hpp"`).

- [ ] **Step 3: Format & Run Full Phase 2 Green Gate**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
ctest --test-dir build --output-on-failure -LE e2e -j 8
```
Expected:
- `check_layer_deps.py` passes with 0 errors, **0 SCCs** across all 18 logical modules, zero files in `src/common/` root, `txn/lock_manager.hpp <= 8.0%`, `txn/ssi_manager.hpp <= 8.0%`, `text/text_tokenizer.hpp <= 8.0%`.
- Zero `src/` build warnings across all 6 libraries, server, tests, and benchmarks.
- `format-check` passes with 0 diffs.
- `ctest --test-dir build --output-on-failure -LE e2e -j 8` passes **100% (1,351 / 1,351)**.

- [ ] **Step 4: Commit**

```bash
git add src/ tests/ benchmarks/ CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(runtime): extract memory, spill, scheduler, and tuple store into src/runtime with zero-root src/common"
```
