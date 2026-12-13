# Phase 1: Common Purity, Runtime Three-Tier Split & Parser Decoupling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Purify `src/common/` into stateless primitives (`base/` + `types/`), elevate `src/runtime/` into a three-tier acyclic runtime (`observability/` → `resource/` → `vector/`), and eliminate all upward `parser -> catalog/txn` includes while preserving `0 SCCs` and passing every compile-firewall and test gate.

**Architecture:** We execute Phase 1 in 4 strictly green, independently committable tasks: (1) extract shared SQL/DDL/Txn/Lock enums into `src/common/base/sql_enums.hpp` and sever `parser -> catalog/txn`; (2) partition stateless `src/common/` files into `common/base/` and `common/types/`; (3) split stateful observability and resource/spill subsystems out of `src/common/` into `src/runtime/observability/` (`rocksql_runtime_obs`) and `src/runtime/resource/` (`rocksql_runtime_res`), dropping `spdlog`/`lz4`/`zstd` from `rocksql_common`; (4) relocate existing vector structures into `src/runtime/vector/` (`rocksql_runtime`) and run full-stack build, benchmark, and test verification. Every task rewrites `#include` paths directly across `src/`, `tests/`, and `benchmarks/` with zero forwarding shims and keeps `scripts/check_layer_deps.py` passing.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake 3.22+, RocksDB, spdlog, fmt, xxHash, unordered_dense, simdjson, re2, lz4, zstd, libpg-query, GTest, Python 3 (`scripts/check_layer_deps.py`).

**Spec:** `docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md` (Phase 1, Sections 5.1, 5.2, 5.3.B, 6)

## Global Constraints

- C++20, `-Wall -Wextra -Wpedantic`, zero RTTI `dynamic_cast`, zero query/session `thread_local` outside the strict mechanical allowlist in `scripts/check_layer_deps.py` Rule 2n.
- Third-party dependency confinement preserved: `RocksDB` private to `rocksql_storage`; `Protobuf` private to `rocksql_catalog` and `rocksql_columnar`; `libpg-query` private to `rocksql_parser`; `asio` and `CLI11` private to `rocksql_server`; `simdjson` and `re2` private to `rocksql_common`; `lz4` and `zstd` private to `rocksql_runtime_res` and `rocksql_columnar`; `spdlog` public on `rocksql_runtime_obs` (removed from `rocksql_common`) with raw `spdlog::*` and `<spdlog/spdlog.h>` confined strictly to `src/runtime/observability/logging.cpp`.
- Strictly acyclic CMake static library DAG and module graph (`0 SCCs`). Existing header fan-in ceilings (`txn/txn.hpp`, `txn/lock_manager.hpp`, `txn/ssi_manager.hpp` ≤ 20%; `<rocksdb/...>` ≤ 2.5%) remain enforced.
- Zero behavioral, SQL, wire-protocol, GUC, or on-disk format changes; zero leftover forwarding shim headers (`catalog/ddl_types.hpp`, `txn/txn_types.hpp`, or old flat `common/*.hpp` / `runtime/*.hpp` paths).
- Every task ends green on `python3 scripts/check_layer_deps.py`, `cmake --build build`, and its subsystem `ctest` gate before committing.

## Review Focus

1. **Benchmark targets silently broken by include/link moves:** `benchmarks/` is built via `rocksql_benchmarks` (excluded from default CTest), so rewriting only `src/` and `tests/` would break `benchmarks/micro/*.cpp` and `benchmarks/macro/*.cpp` — pinned in Tasks 1, 2, 3, and 4 (explicit include rewrites + `cmake --build build --target rocksql_benchmarks` in Task 4).
2. **Relative `#include` inside moved directories:** Files inside `src/common/` or `src/runtime/` using sibling relative includes (e.g., `#include "value_internal.hpp"` or `#include "io/spill_engine.hpp"`) can miss regexes that only match `#include "common/..."` — pinned in Tasks 2, 3, and 4 via post-move `git grep` checks for stale includes and zero flat files under `src/common/` or `src/runtime/`.
3. **`check_layer_deps.py` Rule 2w (`rocksql_storage_txn_tests`) breaking on coarse `"runtime"` module name:** Once `logging`/`memory_pool`/`spill_engine` move under `src/runtime/`, a coarse `module_of()` returning `"runtime"` falsely triggers Rule 2w on `rocksql_storage_txn_tests` — pinned in Task 3 by refining `module_of()` to return `runtime/observability`, `runtime/resource`, and `runtime/vector` and scoping Rule 2w to forbid `"runtime/vector"`.
4. **Silent upward coupling between `common/base/` and `common/types/` or `common/` and `runtime/`:** Without explicit sub-layer rules in `check_layer_deps.py`, a helper in `common/base/` could accidentally include `common/types/value.hpp` or `runtime/observability/logging.hpp` — pinned in Tasks 2 and 3 via new assertions in `scripts/check_layer_deps.py` Rules 2d and 2u.
5. **Retired dead-header guards and `thread_local` / `spdlog` allowlists drifting out of sync:** Moving `jsonb_utils.cpp`, `blocking_wait_scope.cpp`, `cooperative_scheduler.cpp`, `logging.cpp`, and `value_internal.hpp` breaks Rules 2n, 2u, and 2aa unless updated in lockstep — pinned in Tasks 1, 2, and 3 by running `python3 scripts/check_layer_deps.py` immediately after each move and failing loudly on any stale allowlist entry.

---

## File Structure Map (Phase 1)

| Group | Source Path (Before) | Target Path (After) | CMake Target |
|-------|----------------------|---------------------|--------------|
| Shared SQL/DDL/Txn/Lock enums | `src/catalog/ddl_types.hpp` (deleted), `src/txn/txn_types.hpp` (deleted), enum subset of `src/txn/lock_mode.hpp` | `src/common/base/sql_enums.hpp` | `rocksql_common` |
| Lock conflict algebra (retained) | `src/txn/lock_mode.hpp` | `src/txn/lock_mode.hpp` (includes `common/base/sql_enums.hpp`) | `rocksql_txn` |
| Stateless base primitives (11 files) | `src/common/{binary_codec,config,expr_enums,hash_utils,scan_direction,scope_exit,sql_ident,status,table_stats_delta}.hpp`, `src/common/text_utils.{hpp,cpp}` | `src/common/base/*` | `rocksql_common` |
| Stateless types & codecs (16 files) | `src/common/{type,value,value_compare,timezone,composite_codec,jsonb_utils}.{hpp,cpp}`, `src/common/value_internal.hpp`, `src/common/value_{composite,datetime,numeric_cast}.cpp` | `src/common/types/*` | `rocksql_common` |
| Runtime observability (9 files) | `src/common/{blocking_wait_scope,logging,flight_recorder,session_activity}.{hpp,cpp}`, `src/common/engine_telemetry.hpp` | `src/runtime/observability/*` | `rocksql_runtime_obs` |
| Runtime resource & spill I/O (10 files) | `src/common/{memory_pool,workload_budget,cooperative_scheduler}.{hpp,cpp}`, `src/common/io/{spill_engine,sorted_spill_file}.{hpp,cpp}` | `src/runtime/resource/*` (`src/common/io/` deleted) | `rocksql_runtime_res` |
| Runtime vector structures (11 files) | `src/runtime/{chunk_utils,data_chunk,tuple_data_collection,vector}.{hpp,cpp}`, `src/runtime/{hash_table,type_traits,validity_mask}.hpp` | `src/runtime/vector/*` | `rocksql_runtime` |

---

### Task 1: Extract `src/common/base/sql_enums.hpp` & Decouple `src/parser/` from `catalog/` and `txn/`

**Files:**
- Create: `src/common/base/sql_enums.hpp`
- Delete: `src/catalog/ddl_types.hpp`, `src/txn/txn_types.hpp`
- Modify: `src/txn/lock_mode.hpp`
- Modify: `src/parser/ast.hpp`, `src/catalog/catalog_types.hpp`, `src/binder/bound_stmt.hpp`, `src/server/session_config.hpp`, `src/txn/txn_write_buffer.hpp`, `benchmarks/micro/bench_txn_engine.cpp`
- Modify: `scripts/check_layer_deps.py` (Rules 2a, 2h, 2u)

**Interfaces:**
- Consumes: Standard library headers only (`<cstdint>`, `<optional>`, `<string_view>`).
- Produces: `src/common/base/sql_enums.hpp` defining in `namespace rocksql`:
  - `enum class IdentityKind : uint8_t { NONE = 0, ALWAYS = 1, BY_DEFAULT = 2 };`
  - `enum class ForeignKeyAction : uint8_t { NO_ACTION = 0, RESTRICT = 1, CASCADE = 2, SET_NULL = 3, SET_DEFAULT = 4 };`
  - `constexpr const char* ForeignKeyActionCode(ForeignKeyAction action) noexcept`
  - `constexpr std::optional<ForeignKeyAction> ForeignKeyActionFromCode(std::string_view code) noexcept`
  - `enum class IsolationLevel { REPEATABLE_READ, READ_COMMITTED, SERIALIZABLE };`
  - `enum class AccessMode { READ_WRITE, READ_ONLY };`
  - `struct TxnCharacteristics { IsolationLevel isolation_level; AccessMode access_mode; bool deferrable; bool operator==(const TxnCharacteristics&) const = default; };`
  - `enum class RowLockMode : uint8_t` (with `ACCESS_SHARE..ACCESS_EXCLUSIVE`, `SHARE`, `EXCLUSIVE`), `constexpr const char* RowLockModeName(RowLockMode mode) noexcept`, `enum class LockWaitPolicy : uint8_t { BLOCK = 0, NOWAIT = 1, SKIP_LOCKED = 2 };`
- Preserves: `src/txn/lock_mode.hpp` continues to expose `LockModeBit`, `LockConflictMask`, `LockDominatedByMask`, `LockModesConflict`, `MergeLockMode`, `LockResourceKind`, `LockAcquireOutcome`, and transitively `RowLockMode` / `RowLockModeName` / `LockWaitPolicy` via `#include "common/base/sql_enums.hpp"`.

- [ ] **Step 1: Add strict `parser -> {catalog, txn}` and dead-header checks to `scripts/check_layer_deps.py`**

In `scripts/check_layer_deps.py`:
- Rule 2a: replace the 4-header `ast_forbidden` check with a full module check verifying `parser/ast.hpp` has zero transitive includes from `{"storage", "txn", "catalog"}` (plus zero `<rocksdb/...>`).
- Rule 2u: add `"storage"`, `"txn"`, `"catalog"` to `parser_forbidden` so **no** file in `src/parser/` can transitively include `storage/`, `txn/`, or `catalog/`.
- Rule 2h: add `"catalog/ddl_types.hpp"` and `"txn/txn_types.hpp"` to the dead-header list (and assert neither file exists on disk under `src/`).

- [ ] **Step 2: Run `check_layer_deps.py` to verify the tightened rules fail on current code**

Run: `python3 scripts/check_layer_deps.py`
Expected: FAIL reporting `parser/ast.hpp` leaking `catalog/ddl_types.hpp`, `txn/lock_mode.hpp`, `txn/txn_types.hpp`, and dead-header files still present on disk.

- [ ] **Step 3: Create `src/common/base/sql_enums.hpp` and trim `src/txn/lock_mode.hpp`**

Create `src/common/base/sql_enums.hpp` by moving verbatim:
- `IdentityKind`, `ForeignKeyAction`, `ForeignKeyActionCode`, `ForeignKeyActionFromCode` from `src/catalog/ddl_types.hpp`,
- `IsolationLevel`, `AccessMode`, `TxnCharacteristics` from `src/txn/txn_types.hpp`,
- `RowLockMode`, `RowLockModeName`, `LockWaitPolicy` from `src/txn/lock_mode.hpp`.

Update `src/txn/lock_mode.hpp` to `#include "common/base/sql_enums.hpp"` and delete the moved `RowLockMode`, `RowLockModeName`, and `LockWaitPolicy` definitions (leaving the 6-mode conflict/dominance/lattice-join matrix, `LockResourceKind`, and `LockAcquireOutcome` intact).

- [ ] **Step 4: Delete `src/catalog/ddl_types.hpp` and `src/txn/txn_types.hpp` and rewrite all includers**

Delete both headers with `git rm src/catalog/ddl_types.hpp src/txn/txn_types.hpp` (or remove files) and update every includer:
- `src/parser/ast.hpp`: replace `#include "catalog/ddl_types.hpp"`, `#include "txn/lock_mode.hpp"`, and `#include "txn/txn_types.hpp"` with `#include "common/base/sql_enums.hpp"`.
- `src/catalog/catalog_types.hpp`: replace `#include "catalog/ddl_types.hpp"` with `#include "common/base/sql_enums.hpp"`.
- `src/binder/bound_stmt.hpp`, `src/server/session_config.hpp`, `src/txn/txn_write_buffer.hpp`, `benchmarks/micro/bench_txn_engine.cpp`: replace `#include "txn/txn_types.hpp"` with `#include "common/base/sql_enums.hpp"`.

Verify zero remaining references:
Run: `git grep -n "catalog/ddl_types\.hpp\|txn/txn_types\.hpp" src/ tests/ benchmarks/`
Expected: empty output (exit code 1).

- [ ] **Step 5: Verify firewall, build, and tests pass**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.`

Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -L "storage_txn|frontend_opt"`
Expected: Zero compiler warnings; 100% tests pass in `storage_txn` and `frontend_opt`.

- [ ] **Step 6: Commit Task 1**

```bash
git add -A
git commit -m "refactor(common,parser): extract sql_enums.hpp and sever parser->catalog/txn includes"
```

---

### Task 2: Partition Stateless `src/common/` into `src/common/base/` and `src/common/types/`

**Files:**
- Move to `src/common/base/`: `binary_codec.hpp`, `config.hpp`, `expr_enums.hpp`, `hash_utils.hpp`, `scan_direction.hpp`, `scope_exit.hpp`, `sql_ident.hpp`, `status.hpp`, `table_stats_delta.hpp`, `text_utils.hpp`, `text_utils.cpp`
- Move to `src/common/types/`: `type.hpp`, `type.cpp`, `value.hpp`, `value.cpp`, `value_internal.hpp`, `value_compare.hpp`, `value_compare.cpp`, `value_composite.cpp`, `value_datetime.cpp`, `value_numeric_cast.cpp`, `timezone.hpp`, `timezone.cpp`, `composite_codec.hpp`, `composite_codec.cpp`, `jsonb_utils.hpp`, `jsonb_utils.cpp`
- Modify: `CMakeLists.txt` (`rocksql_common` source list)
- Modify: `scripts/check_layer_deps.py` (Rules 2d, 2n, 2u)
- Modify: all `#include "common/<moved_header>"` references across `src/`, `tests/`, and `benchmarks/`

**Interfaces:**
- Consumes: `src/common/base/sql_enums.hpp` (Task 1).
- Produces:
  - `src/common/base/*` — zero dependencies on `common/types/` or any higher module.
  - `src/common/types/*` — depends strictly on `common/base/` and `common/types/` (zero dependencies on `runtime/*` or higher modules).
  - Private header `common/types/value_internal.hpp` strictly restricted to `src/common/types/value*.cpp`.

- [ ] **Step 1: Move the 27 stateless files into `src/common/base/` and `src/common/types/`**

Move the 11 base files into `src/common/base/` and the 16 type/value/codec files into `src/common/types/` (preserving exact filenames and contents).

- [ ] **Step 2: Rewrite all `#include` directives across `src/`, `tests/`, and `benchmarks/`**

Run a deterministic Python replacement script across `src/`, `tests/`, and `benchmarks/` (`.hpp`, `.cpp`, `.h`, `.cc`) mapping every moved header:
- `"common/<base_hdr>"` (and any relative `"<base_hdr>"` inside `src/common/`) → `"common/base/<base_hdr>"`
- `"common/<types_hdr>"` (and any relative `"<types_hdr>"` inside `src/common/`) → `"common/types/<types_hdr>"`

Verify zero stale includes for the 27 moved headers:
Run: `python3 -c 'import pathlib, re; moved={"binary_codec.hpp","config.hpp","expr_enums.hpp","hash_utils.hpp","scan_direction.hpp","scope_exit.hpp","sql_ident.hpp","status.hpp","table_stats_delta.hpp","text_utils.hpp","type.hpp","value.hpp","value_internal.hpp","value_compare.hpp","timezone.hpp","composite_codec.hpp","jsonb_utils.hpp"}; rx=re.compile(r"#\s*include\s+\"common/([^/\" ]+)\""); hits=[f"{p}:{i}:{m.group(1)}" for root in ("src","tests","benchmarks") for p in pathlib.Path(root).rglob("*") if p.suffix in {".hpp",".cpp",".h",".cc"} for i,l in enumerate(p.read_text(errors="ignore").splitlines(),1) if (m:=rx.search(l)) and m.group(1) in moved]; print("\n".join(hits)); raise SystemExit(1 if hits else 0)'`
Expected: empty output, exit code 0.

- [ ] **Step 3: Update `CMakeLists.txt` and `scripts/check_layer_deps.py`**

In `CMakeLists.txt`:
- Update `rocksql_common` source list to `src/common/base/text_utils.cpp`, `src/common/types/{composite_codec,jsonb_utils,timezone,type,value,value_compare,value_composite,value_datetime,value_numeric_cast}.cpp` (keeping the stateful runtime `.cpp` files temporarily in `rocksql_common` until Task 3 splits them out).

In `scripts/check_layer_deps.py`:
- Rule 2n `tls_allowlist`: update `"common/jsonb_utils.cpp"` → `"common/types/jsonb_utils.cpp"`.
- Rule 2u `value_internal.hpp` check: update path to `"common/types/value_internal.hpp"` and regex to `r"common/types/value[^/]*\.cpp"`.
- Rule 2d: add sub-layer check asserting every file under `src/common/base/` has ZERO transitive includes from `common/types/` (or any higher module).

- [ ] **Step 4: Verify firewall, build, and tests pass**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.`

Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -L storage_txn`
Expected: Zero warnings; 100% `storage_txn` tests pass.

- [ ] **Step 5: Commit Task 2**

```bash
git add -A
git commit -m "refactor(common): partition stateless primitives into common/base and common/types"
```

---

### Task 3: Split Stateful Observability & Resource Subsystems into `src/runtime/observability/` and `src/runtime/resource/`

**Files:**
- Move to `src/runtime/observability/`: `blocking_wait_scope.{hpp,cpp}`, `logging.{hpp,cpp}`, `flight_recorder.{hpp,cpp}`, `engine_telemetry.hpp`, `session_activity.{hpp,cpp}`
- Move to `src/runtime/resource/`: `memory_pool.{hpp,cpp}`, `workload_budget.{hpp,cpp}`, `cooperative_scheduler.{hpp,cpp}`, `spill_engine.{hpp,cpp}` (from `src/common/io/`), `sorted_spill_file.{hpp,cpp}` (from `src/common/io/`)
- Delete empty directory: `src/common/io/`
- Modify: `CMakeLists.txt` (define `rocksql_runtime_obs` and `rocksql_runtime_res`, slim `rocksql_common`, update link edges on `rocksql_parser`, `rocksql_function`, `rocksql_storage`, `rocksql_txn`, `rocksql_runtime`)
- Modify: `scripts/check_layer_deps.py` (`DOMAIN_MODULES`, `module_of()`, Rules 2d, 2f, 2n, 2u, 2w, 2aa)
- Modify: all `#include "common/<moved_runtime_hdr>"` and `#include "common/io/<spill_hdr>"` references across `src/`, `tests/`, and `benchmarks/`

**Interfaces:**
- Consumes: `rocksql_common` (`src/common/base/*` and `src/common/types/*`, Task 2).
- Produces:
  - CMake static library `rocksql_common`: `PUBLIC fmt::fmt, xxHash::xxhash, unordered_dense::unordered_dense`; `PRIVATE simdjson::simdjson, re2::re2` (zero `spdlog`, `lz4`, `zstd`).
  - CMake static library `rocksql_runtime_obs`: compiles `src/runtime/observability/{blocking_wait_scope,flight_recorder,logging,session_activity}.cpp`; `PUBLIC rocksql_common, spdlog::spdlog`.
  - CMake static library `rocksql_runtime_res`: compiles `src/runtime/resource/{cooperative_scheduler,memory_pool,sorted_spill_file,spill_engine,workload_budget}.cpp`; `PUBLIC rocksql_runtime_obs`; `PRIVATE lz4::lz4, zstd::libzstd`.
  - Tightened downstream CMake link edges:
    - `rocksql_parser` → `PUBLIC rocksql_common` (zero `runtime/*`, zero `spdlog`)
    - `rocksql_function` → `PUBLIC rocksql_runtime_obs` (zero `runtime_res`)
    - `rocksql_storage` → `PUBLIC rocksql_runtime_obs` (zero `runtime_res`)
    - `rocksql_txn` → `PUBLIC rocksql_storage, rocksql_runtime_res, unordered_dense::unordered_dense`
    - `rocksql_runtime` → `PUBLIC rocksql_runtime_res`
  - Refined `module_of()` in `scripts/check_layer_deps.py`: returns `"runtime/observability"`, `"runtime/resource"`, or `"runtime/vector"` (for `runtime/vector/*` and any remaining pre-Task-4 flat `runtime/*.{hpp,cpp}` mapped to `"runtime/vector"`).

- [ ] **Step 1: Move the 19 stateful files out of `src/common/` into `src/runtime/{observability,resource}/`**

Move:
- `src/common/{blocking_wait_scope,logging,flight_recorder,session_activity}.{hpp,cpp}` and `src/common/engine_telemetry.hpp` → `src/runtime/observability/`
- `src/common/{memory_pool,workload_budget,cooperative_scheduler}.{hpp,cpp}` and `src/common/io/{spill_engine,sorted_spill_file}.{hpp,cpp}` → `src/runtime/resource/`

Remove the now-empty `src/common/io/` directory and confirm ZERO flat files remain directly inside `src/common/` (`find src/common -maxdepth 1 -type f` returns empty).

- [ ] **Step 2: Rewrite all `#include` directives across `src/`, `tests/`, and `benchmarks/`**

Run a deterministic Python replacement script across `src/`, `tests/`, and `benchmarks/` mapping:
- `"common/{blocking_wait_scope,logging,flight_recorder,engine_telemetry,session_activity}.hpp"` → `"runtime/observability/<hdr>"`
- `"common/{memory_pool,workload_budget,cooperative_scheduler}.hpp"` → `"runtime/resource/<hdr>"`
- `"common/io/{spill_engine,sorted_spill_file}.hpp"` → `"runtime/resource/<hdr>"`
(Also catch any relative `"io/spill_engine.hpp"` or sibling includes inside the moved files.)

Verify zero remaining includes of `"common/<stateful_hdr>"` or `"common/io/"`:
Run: `git grep -n 'common/\(blocking_wait_scope\|logging\|flight_recorder\|engine_telemetry\|session_activity\|memory_pool\|workload_budget\|cooperative_scheduler\|io/\)' src/ tests/ benchmarks/`
Expected: empty output (exit code 1).

- [ ] **Step 3: Update `CMakeLists.txt` library DAG**

Update `CMakeLists.txt` (including the top-of-file DAG comment):
1. Trim `rocksql_common` to strictly `src/common/base/*.cpp` + `src/common/types/*.cpp` and remove `spdlog::spdlog`, `lz4::lz4`, `zstd::libzstd` from its `target_link_libraries`.
2. Add `rocksql_runtime_obs` and `rocksql_runtime_res` with `-Wall -Wextra -Wpedantic` and the exact link libraries in the Interfaces block above.
3. Update `rocksql_parser`, `rocksql_function`, `rocksql_storage`, `rocksql_txn`, and `rocksql_runtime` `target_link_libraries` as specified in Interfaces.

- [ ] **Step 4: Update `scripts/check_layer_deps.py` for refined `runtime/*` sub-modules**

Update `scripts/check_layer_deps.py`:
- Replace `"runtime"` in `DOMAIN_MODULES` with `{"runtime/observability", "runtime/resource", "runtime/vector"}`.
- Update `module_of(rel_path)`: if `parts[0] == "runtime"`: return `"runtime/observability"` when `parts[1] == "observability"`, `"runtime/resource"` when `parts[1] == "resource"`, and `"runtime/vector"` otherwise.
- Rule 2d: enforce `src/common/` (both `.hpp` and `.cpp`) has zero includes from `DOMAIN_MODULES` (including all `runtime/*`), and zero flat files directly under `src/common/`.
- Rule 2f `lower_layer_rules`:
  - `("storage", {"common", "runtime/observability", "storage"})`
  - `("txn", {"common", "runtime/observability", "runtime/resource", "storage", "txn"})`
  - `("catalog", {"common", "runtime/observability", "runtime/resource", "storage", "txn", "catalog"})`
- Rule 2n `tls_allowlist`: update `"common/blocking_wait_scope.cpp"` → `"runtime/observability/blocking_wait_scope.cpp"`, `"common/logging.cpp"` → `"runtime/observability/logging.cpp"`, `"common/cooperative_scheduler.cpp"` → `"runtime/resource/cooperative_scheduler.cpp"`.
- Rule 2u:
  - Enforce acyclic `runtime/*` sub-layers: `runtime/observability` allows `{"common", "runtime/observability"}`; `runtime/resource` allows `{"common", "runtime/observability", "runtime/resource"}`; `runtime/vector` allows `{"common", "runtime/observability", "runtime/resource", "runtime/vector"}`.
  - Update `function/` allowed set to `{"common", "runtime/observability", "function"}`.
  - Add `"runtime/observability"`, `"runtime/resource"`, `"runtime/vector"` to `parser_forbidden` (confirming `src/parser/` depends ONLY on `common` + `parser`).
- Rule 2w `unit_target_rules["rocksql_storage_txn_tests"]`: replace `"runtime"` with `"runtime/vector"` in the forbidden set (preserving zero vector-runtime leakage into storage/txn tests while allowing `runtime/observability` and `runtime/resource`).
- Rule 2aa: update single `spdlog` gateway path from `"common/logging.cpp"` to `"runtime/observability/logging.cpp"`.

- [ ] **Step 5: Verify firewall, build, and subsystem tests pass**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.` with `0 cycles` across the refined module graph.

Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -L "storage_txn|execution|frontend_opt"`
Expected: Zero warnings; 100% tests pass across `storage_txn`, `execution`, and `frontend_opt`.

- [ ] **Step 6: Commit Task 3**

```bash
git add -A
git commit -m "refactor(runtime): split observability and resource/spill subsystems out of common"
```

---

### Task 4: Move Vector Primitives into `src/runtime/vector/` & Complete Phase 1 Verification

**Files:**
- Move to `src/runtime/vector/`: `chunk_utils.{hpp,cpp}`, `data_chunk.{hpp,cpp}`, `hash_table.hpp`, `tuple_data_collection.{hpp,cpp}`, `type_traits.hpp`, `validity_mask.hpp`, `vector.{hpp,cpp}`
- Modify: `CMakeLists.txt` (`rocksql_runtime` source list)
- Modify: `scripts/check_layer_deps.py` (enforce zero flat files directly under `src/runtime/`)
- Modify: all `#include "runtime/<vec_hdr>"` references across `src/`, `tests/`, and `benchmarks/`

**Interfaces:**
- Consumes: `rocksql_common`, `rocksql_runtime_obs`, `rocksql_runtime_res` (Tasks 1–3).
- Produces: Complete Phase 1 `src/common/{base,types}/` and `src/runtime/{observability,resource,vector}/` directory hierarchy with zero flat files in either root directory and full green build across server, all unit/integration/SLT test suites, and all benchmark binaries.

- [ ] **Step 1: Move the 11 vector files into `src/runtime/vector/`**

Move `src/runtime/{chunk_utils,data_chunk,tuple_data_collection,vector}.{hpp,cpp}` and `src/runtime/{hash_table,type_traits,validity_mask}.hpp` into `src/runtime/vector/`.

Confirm zero flat files remain directly under `src/runtime/`:
Run: `find src/runtime -maxdepth 1 -type f`
Expected: empty output.

- [ ] **Step 2: Rewrite all `#include "runtime/<vec_hdr>"` directives across `src/`, `tests/`, and `benchmarks/`**

Run a deterministic Python replacement script mapping every `#include "runtime/<vec_hdr>"` (for `chunk_utils.hpp`, `data_chunk.hpp`, `hash_table.hpp`, `tuple_data_collection.hpp`, `type_traits.hpp`, `validity_mask.hpp`, `vector.hpp`) to `"runtime/vector/<vec_hdr>"`.

Verify zero stale flat `runtime/` includes:
Run: `git grep -n '#include\s*"runtime/\(chunk_utils\|data_chunk\|hash_table\|tuple_data_collection\|type_traits\|validity_mask\|vector\)\.hpp"' src/ tests/ benchmarks/`
Expected: empty output (exit code 1).

- [ ] **Step 3: Update `CMakeLists.txt` and tighten `scripts/check_layer_deps.py`**

In `CMakeLists.txt`:
- Update `rocksql_runtime` sources to `src/runtime/vector/{chunk_utils,data_chunk,tuple_data_collection,vector}.cpp`.

In `scripts/check_layer_deps.py`:
- Simplify `module_of()` for `runtime/` to require `parts[1] in {"observability", "resource", "vector"}` and fail in Rule 2u if any file exists directly under `src/common/` or `src/runtime/` outside `{base, types}` / `{observability, resource, vector}`.

- [ ] **Step 4: Run Full Phase 1 Verification Gate (Firewall + All Targets + Benchmarks + Full Sandbox-Safe CTest)**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.` with `0 cycles`.

Run: `cmake --build build -j --target all rocksql_benchmarks`
Expected: Clean build of `rocksql-server`, all 6 C++ test binaries, `sqllogictest_suite`, and all 4 benchmark binaries with zero warnings.

Run: `ctest --test-dir build --output-on-failure -LE e2e`
Expected: 100% pass across `storage_txn`, `execution`, `frontend_opt`, `server_wire`, `engine_unit`, `integration`, and `slt`.

- [ ] **Step 5: Commit Task 4**

```bash
git add -A
git commit -m "refactor(runtime): move vector primitives into runtime/vector and lock Phase 1 firewalls"
```
