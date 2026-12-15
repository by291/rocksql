# Guardrail Modularization, Documentation Sync & Final Verification Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Modularize `scripts/check_layer_deps.py` out of its monolithic 2,544-line `main()` into focused, maintainable rule functions (`<= 150` lines each), synchronize `docs/` and `README.md` with the consolidated 18-module / 6-library architecture and all 6 feature waves, and pass the final end-to-end verification gate (including `format-check`, full CTest, live `e2e_pytest`, and `git diff` audit).

**Architecture:** `scripts/check_layer_deps.py` introduces a typed `DepGraph` context dataclass and shared declarative helpers (`_check_forbidden_transitives`, `_check_private_header_rules`) so every compile-firewall rule group (`fan-in`, `foundation`, `storage/txn/catalog`, `server/runtime hygiene`, `execution/frontend`, `test hygiene`, `optimizer`, `third-party`, `private internals`, `runtime/sidecar engines`, `index-am/sidecar/copy`, `SCC`, `TU size`) lives in its own `<= 150`-line function with 100% invariant parity. Documentation updates proceed in three clean batches (`architecture.md` + `README.md`; engine/catalog/optimizer/governance guides; server/SQL/operations/conventions guides), followed by a comprehensive final verification pass.

**Tech Stack:** Python 3 (stdlib `ast`, `dataclasses`, `pathlib`, `re`), Markdown, CMake/Ninja, `clang-format`, GoogleTest/CTest, `pytest` (`.venv/bin/pytest` for `e2e_pytest`).

**Spec:** [2026-12-14-architecture-consolidation-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-14-architecture-consolidation-design.md) (§5.7, §6)

## Global Constraints

- **Zero Weakening of Compile Firewalls:** Every single rule currently enforced by `scripts/check_layer_deps.py` (`1`, `2a`–`2ac`, `3a`–`3i`, SCC `== 0`, TU-size advisory) MUST remain enforced with identical pass/fail semantics and identical fan-in ceilings (`txn/txn.hpp <= 20.0%`, `txn/lock_manager.hpp <= 8.0%`, `txn/ssi_manager.hpp <= 8.0%`, `text/text_tokenizer.hpp <= 8.0%`, `<rocksdb/...> <= 2.5%`).
- **Function-Size Ceiling in `scripts/check_layer_deps.py`:** Every `def` in `scripts/check_layer_deps.py` MUST be strictly `<= 150` lines (verified mechanically via Python `ast` line-span inspection).
- **Truthful Documentation:** Every file path, module count (`18` logical modules / `6` coarse static libraries), library dependency (`vcpkg.json`), GUC/telemetry view name, and firewall rule cited across `README.md` and `docs/*.md` MUST match the actual repository state — zero deleted legacy paths (`common/memory_pool`, `common/cooperative_scheduler`, `common/logging`, `live_tables.cpp`, `session_extended.cpp`, `session_streaming.cpp`, `PrebuiltColumnarBackfill`, `13-library DAG`).
- **Commit Hygiene & Style:** Grouped descriptive conventional commits (`refactor(scripts): ...`, `docs(arch): ...`, `docs(engine): ...`, `docs(server): ...`); never write phase-numbered commit messages.
- **Final Green Gate:** `python3 scripts/check_layer_deps.py` (0 errors, 0 TU warnings), `cmake --build build -j` (0 `src/` warnings), `cmake --build build --target format-check` (PASS), `ctest --test-dir build --output-on-failure -LE e2e -j 4` (100% PASS), and `ctest --test-dir build --output-on-failure -L e2e` (live TCP `e2e_pytest` PASS).

## Review Focus

1. **Silent rule drop or weakened regex during `check_layer_deps.py` refactor** — Splitting a 2,544-line `main()` into 15+ functions risks accidentally omitting one sub-check (e.g., `2d-text` `common/types` ban, `2ac` `tests/`/`benchmarks/` scan, `2ab` `xlsx_third_party_allowlist`, `3g` retired sidecar symbols, or `3i` `session_config.hpp` firewall). Pin by diffing the exact `[OK]` checklist output line-for-line before vs. after refactor AND running an automated AST + synthetic-failure verification check in Task 1.
2. **Function length creep in `check_layer_deps.py`** — Data-heavy rules (`2u`, `2w`, `2ac`, `3c`) exceed 150 lines if written inline as imperative loops. Keep declarative rule tables as module-level constants and assert `max(fn.end_lineno - fn.lineno + 1) <= 150` via `ast.parse` in Task 1.
3. **Stale file paths & broken relative links in `docs/*.md` and `README.md`** — Updating only `architecture.md` leaves outdated `src/common/memory_pool.hpp`, `src/common/logging.hpp`, `live_tables.cpp`, and `13-library` references in sibling docs. Pin by running a mechanical stale-path + relative-link audit script across `README.md` and `docs/*.md` in Tasks 2–5.
4. **Inaccurate `vcpkg.json` / CMake linkage descriptions or fabricated GUC/view names in docs** — Every documented dependency (`zlib`, `expat`, `libzip`, `spdlog` `PRIVATE`), telemetry view (`rocksql_*`), SQL function (`bm25_score`, `bm25_match`, `similarity`, `l2_distance`, `cosine_distance`, `neg_inner_product`), and GUC MUST be verified against `CMakeLists.txt`, `src/server/guc_registry.cpp`, and `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` before writing.
5. **Live TCP `e2e_pytest` regressions not covered by sandboxed unit/integration tests** — Because Tasks 1–7 verified `-LE e2e`, running `ctest --test-dir build --output-on-failure -L e2e` against the freshly built `rocksql-server` binary in Task 5 catches any wire-protocol, `psql`, `psycopg`, `COPY`, `LISTEN/NOTIFY`, or startup/shutdown regression across the entire 8-phase consolidation.

---

### Task 1: Modularize `scripts/check_layer_deps.py` into Focused `<= 150`-Line Rule Functions

**Files:**
- Modify: `scripts/check_layer_deps.py`
- Verify: `python3 scripts/check_layer_deps.py` (exact output parity + AST `<= 150`-line check + synthetic negative test)

**Interfaces:**
- Consumes: `src/**/*.{hpp,cpp}`, `tests/**`, `benchmarks/**`, `CMakeLists.txt`.
- Produces (internal structure of `scripts/check_layer_deps.py`):
  - `@dataclass(frozen=True) class DepGraph`: holds `hpp_files`, `cpp_files`, `cpp_rels`, `direct_local`, `direct_sys`, `memo_local`, `memo_sys`, `comment_re`.
  - `build_dep_graph() -> DepGraph`
  - Shared helpers: `_strip_comments(text: str, comment_re: re.Pattern[str]) -> str`, `_record_check(failures: list[str], hits: list[str], fail_msg: str, ok_msg: str) -> None`, `_scan_repo_tree_for_private_headers(...)`
  - Declarative module-level constant tables (e.g. `DEAD_HEADERS`, `CORE_PRIVATE_HEADER_RULES`, `RETIRED_MEMORY_SPILL_PATHS`, `RETIRED_SCHEDULER_PATHS`, `THREAD_LOCAL_ALLOWLIST`, `PHYS_LOWERING_TUS`)
  - Focused check functions (EVERY function strictly `<= 150` lines):
    1. `check_fan_in(g: DepGraph, failures: list[str]) -> None` (Rule 1)
    2. `check_ast_pipeline_and_foundation(g: DepGraph, failures: list[str]) -> None` (Rules 2a, 2b, 2c, 2d)
    3. `check_runtime_notify_text_modules(g: DepGraph, failures: list[str]) -> None` (Rules 2d-runtime, 2d-notify, 2d-text)
    4. `check_storage_txn_catalog(g: DepGraph, failures: list[str]) -> None` (Rules 2e, 2f, 2g, 2h)
    5. `check_server_ddl_and_runtime_hygiene(g: DepGraph, failures: list[str]) -> None` (Rules 2i, 2j, 2k, 2l, 2m, 2n, 2o, 2p)
    6. `check_execution_internal_firewalls(g: DepGraph, failures: list[str]) -> None` (Rules 2q, 2r, 2s, 2t)
    7. `check_frontend_plan_execution_firewalls(g: DepGraph, failures: list[str]) -> None` (Rules 2u, 2v)
    8. `check_test_hygiene(g: DepGraph, failures: list[str]) -> None` (Rule 2w)
    9. `check_optimizer_and_ir_firewalls(g: DepGraph, failures: list[str]) -> None` (Rules 2x, 2y, 2z)
    10. `check_logging_and_third_party(g: DepGraph, failures: list[str]) -> None` (Rules 2aa, 2ab)
    11. `check_private_internals(g: DepGraph, failures: list[str]) -> None` (Rule 2ac)
    12. `check_runtime_unification_firewalls(g: DepGraph, failures: list[str]) -> None` (Rules 3a, 3b)
    13. `check_sidecar_engine_firewalls(g: DepGraph, failures: list[str]) -> None` (Rules 3c, 3d, 3e)
    14. `check_index_am_sidecar_and_server_copy(g: DepGraph, failures: list[str]) -> None` (Rules 3f, 3g, 3h, 3i)
    15. `check_scc(g: DepGraph, failures: list[str]) -> None` (Module-level SCC ceiling: 0 cycles)
    16. `check_tu_sizes(g: DepGraph) -> None` (Non-blocking 2,500-LOC human-authored TU advisory)
  - Thin `main() -> int` orchestrator (`<= 40` lines).

- [ ] **Step 1: Capture baseline output of `python3 scripts/check_layer_deps.py`**

Run:
```bash
python3 scripts/check_layer_deps.py > /tmp/layer_deps_baseline.txt
```
Expected: exit 0; saved baseline `[OK]` lines for exact post-refactor diffing.

- [ ] **Step 2: Refactor `scripts/check_layer_deps.py` into `DepGraph` + modular rule functions**

Extract every rule section cleanly into the modular functions listed above with clear section banners, docstrings, and module-level rule tables. Preserve 100% of existing checks, allowlists, regexes, and output lines verbatim.

- [ ] **Step 3: Verify exact output parity, AST function-size ceiling (`<= 150` lines), and negative-case detection**

Run:
```bash
python3 scripts/check_layer_deps.py > /tmp/layer_deps_after.txt
diff -u /tmp/layer_deps_baseline.txt /tmp/layer_deps_after.txt
python3 - <<'EOF'
import ast, pathlib
tree = ast.parse(pathlib.Path("scripts/check_layer_deps.py").read_text())
oversized = []
for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        span = node.end_lineno - node.lineno + 1
        if span > 150:
            oversized.append((node.name, span))
assert not oversized, f"Functions exceeding 150 lines: {oversized}"
print("ALL_FUNCTIONS_LE_150_OK")
EOF
```
Expected: `diff -u` prints 0 differences; AST check prints `ALL_FUNCTIONS_LE_150_OK`; also run a quick in-memory unit verification calling `check_fan_in`, `check_private_internals`, and `check_scc` with synthetic violating `DepGraph` fixtures to prove failures are caught.

- [ ] **Step 4: Commit**

```bash
git add scripts/check_layer_deps.py
git commit -m "refactor(scripts): modularize check_layer_deps into focused rule functions"
```

---

### Task 2: Rewrite `docs/architecture.md` and Sync `README.md`

**Files:**
- Modify: `docs/architecture.md`
- Modify: `README.md`
- Minor sibling code-comment hygiene (deferred from previous review): `src/catalog/pg_catalog/static_tables.cpp`, `src/catalog/pg_catalog_virtual.hpp`, `src/binder/binder_internal.hpp`, `src/optimizer/analysis/value_domain.hpp`, `src/optimizer/physical/physical_optimizer.cpp`

**Interfaces:**
- Ground-truth sources verified before editing: `CMakeLists.txt`, `vcpkg.json`, `scripts/check_layer_deps.py`, `src/server/database.cpp`, `src/server/session.hpp`, `src/catalog/index_am.hpp`, `src/runtime/sidecar_engine.hpp`.

- [ ] **Step 1: Rewrite `docs/architecture.md` to reflect the consolidated architecture**

Update all sections truthfully:
- §1 Dual-Engine + Multi-Sidecar HTAP Dataflow diagram & principles: include `src/columnar/`, `src/vector_index/`, `src/text_index/`, `SidecarCoordinator` / `SidecarSyncDriver` / `SidecarEngine`, `SidecarScanHelper`, `Session` thin facade + 4 collaborators, `NotificationBroker` (`src/notify/`), `COPY` streaming (`src/server/copy/`), and `src/text/` (Jieba + BM25/Trigram query compilers).
- §2 **18 Logical Modules / 6 Coarse Acyclic CMake Static Libraries**: update the ASCII DAG and the 6-library catalog matrix (`rocksql_common` now `PRIVATE: spdlog, simdjson, re2, lz4, zstd` containing `common/{base,types,obs,vector}` + `text` + `notify` + `runtime`; `rocksql_execution` containing `columnar` + `vector_index` + `text_index` + `execution`; `rocksql_server` adding `PRIVATE: zlib, expat, libzip`).
- §3 Compile-Firewall Rule Catalog: update fan-in ceilings (`txn/lock_manager.hpp <= 8.0%`, `txn/ssi_manager.hpp <= 8.0%`, `text/text_tokenizer.hpp <= 8.0%`), add Rules `2d-runtime`, `2d-notify`, `2d-text`, `3d`, `3e`, `3f`, `3g`, `3h`, `3i`, update Rule `2k` (`pg_connection_copy_notify.cpp`), Rule `2n` (`thread_local` paths under `common/obs/` & `runtime/`), Rule `2aa`/`2ab` (`spdlog` `PRIVATE`, `<zip.h>`/`<expat.h>`/`<zlib.h>` confined to `copy_xlsx.cpp`), and generated asset exclusion (`src/text/assets/jieba_dict_data.cpp`).
- §4 Lifecycles: update Query, Write/Group-Commit/Sidecar-Sync (`SidecarCoordinator::WakeSync()`), and Startup/Recovery/Shutdown (`Database::Open` & `~Database` delegating to `SidecarCoordinator::RecoverOnOpen()`, `FlushAll()`, `Stop()`).
- §6 Third-Party Dependency Stack (`vcpkg.json`): add `zlib`, `expat`, `libzip` (`PRIVATE` to `rocksql_server`, `copy_xlsx.cpp`), move `spdlog` to `PRIVATE` on `rocksql_common`, note `zstd` usage in `text/jieba_tokenizer.cpp`.

- [ ] **Step 2: Sync `README.md` and clean stale sibling source-file header comments**

- Update `README.md` (`13-library` -> `18-module / 6-library acyclic CMake DAG`, highlight HNSW, BM25/Jieba, Trigram, `LISTEN/NOTIFY`, `COPY` where features are listed).
- Clean the 5 stale cross-file comments noted in the previous review (`static_tables.cpp`, `pg_catalog_virtual.hpp`, `binder_internal.hpp`, `value_domain.hpp`, `physical_optimizer.cpp`) and format touched C++ files.

- [ ] **Step 3: Verify zero stale paths in `docs/architecture.md` & `README.md` and clean build**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/catalog/pg_catalog/static_tables.cpp src/catalog/pg_catalog_virtual.hpp src/binder/binder_internal.hpp src/optimizer/analysis/value_domain.hpp src/optimizer/physical/physical_optimizer.cpp
grep -n "13-library\|13-module\|common/memory_pool\|common/cooperative_scheduler\|common/logging\|live_tables\.cpp" docs/architecture.md README.md || echo "ARCH_README_CLEAN"
python3 scripts/check_layer_deps.py
```
Expected: `ARCH_README_CLEAN`, `check_layer_deps.py` PASS.

- [ ] **Step 4: Commit**

```bash
git add docs/architecture.md README.md src/catalog/pg_catalog/static_tables.cpp src/catalog/pg_catalog_virtual.hpp src/binder/binder_internal.hpp src/optimizer/analysis/value_domain.hpp src/optimizer/physical/physical_optimizer.cpp
git commit -m "docs(arch): sync architecture.md and README with 18-module layout and recent features"
```

---

### Task 3: Sync Catalog/DDL, Execution, Optimizer & Governance Documentation

**Files:**
- Modify: `docs/catalog-and-ddl.md`
- Modify: `docs/execution-engine.md`
- Modify: `docs/query-optimizer.md`
- Modify: `docs/htap-governance-and-scheduling.md`

**Interfaces:**
- Ground-truth verified from `src/catalog/index_am.{hpp,cpp}`, `src/catalog/pg_catalog/{pg_live_catalog_tables,rocksql_telemetry_views}.cpp`, `src/execution/operators/sidecar_scan_helper.{hpp,cpp}`, `src/optimizer/physical/physical_{vector,bm25,trigram}_candidates.cpp`, `src/runtime/sidecar_sync_driver.hpp`.

- [ ] **Step 1: Update `docs/catalog-and-ddl.md`**

Document the open-closed 4-AM index metadata (`IndexAmSpec` + `IndexAmDescriptor` for `B-Tree`, `HNSW`, `BM25`, `Trigram`), lifted `sidecar_artifact_id`, unified `SidecarDdlOp` & `RetiredSidecarArtifact`, `DdlContext` embedding `EngineServices` + `PrebuiltSidecarBackfill` (`prebuilt_sidecar_backfill`), and the split virtual catalog (`pg_live_catalog_tables.cpp` + `rocksql_telemetry_views.cpp`, listing all 25 live relations including `pg_sequence`, `pg_depend`, `rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder`).

- [ ] **Step 2: Update `docs/execution-engine.md`**

Add concise sections covering:
- Unified Sidecar Scan Scaffolding (`SidecarScanHelper` in `src/execution/operators/sidecar_scan_helper.{hpp,cpp}`: `TryCatchUpSidecar`, `VerifyAndFetchBaseRows`, `ScanUncommittedTableRows`, `RunFullTableFallbackScan`).
- Sidecar Index Engines & Operators: HNSW Vector Search (`src/vector_index/` + `vector_quant` FP16/SQ8/BQ + `PhysicalVectorIndexScan`), BM25/BM25F Full-Text Search & Jieba Tokenizer (`src/text/`, `src/text_index/{bm25_segment,bm25_cursor}.cpp`, `PhysicalBm25IndexScan`), and Trigram Inverted Index (`src/text_index/trigram_cursor.cpp`, `PhysicalTrigramIndexScan`).

- [ ] **Step 3: Update `docs/query-optimizer.md`**

Add concise sections covering:
- Symmetric Sidecar CBO Candidate Builders (`physical_vector_candidates.cpp`, `physical_bm25_candidates.cpp`, `physical_trigram_candidates.cpp`) alongside `physical_scan_candidates.cpp`, including BM25 tokenizer plan invariance (`__bm25_match_tok` / `__bm25_score_tok`).
- Decomposed Stage 2 `constraint_rewrites` (`constraint_rewrites.cpp`, `constraint_rewrites_joins.cpp`, `constraint_rewrites_check.cpp`).

- [ ] **Step 4: Update `docs/htap-governance-and-scheduling.md`**

Update all moved `src/common/` paths to `src/runtime/` (`memory_pool`, `spill_engine`, `cooperative_scheduler`, `workload_budget`, `sidecar_sync_driver`), update `live_tables.cpp` -> `rocksql_telemetry_views.cpp`, and note how `ColumnarManager`, `VectorIndexManager`, and `TextIndexManager` share `SidecarSyncDriver`'s Dekker wakeup and `L1_INTERACTIVE` / `L2_OLAP` cooperative scheduling.

- [ ] **Step 5: Verify zero stale paths in updated docs and commit**

Run:
```bash
grep -n "common/memory_pool\|common/spill_\|common/cooperative_scheduler\|live_tables\.cpp\|PrebuiltColumnarBackfill\|prebuilt_columnar" docs/catalog-and-ddl.md docs/execution-engine.md docs/query-optimizer.md docs/htap-governance-and-scheduling.md || echo "ENGINE_DOCS_CLEAN"
git add docs/catalog-and-ddl.md docs/execution-engine.md docs/query-optimizer.md docs/htap-governance-and-scheduling.md
git commit -m "docs(engine): sync catalog, execution, optimizer, and governance guides"
```
Expected: `ENGINE_DOCS_CLEAN`, clean commit.

---

### Task 4: Sync Server/Wire, SQL Reference, Operations & Conventions Documentation

**Files:**
- Modify: `docs/server-and-wire-protocol.md`
- Modify: `docs/sql-reference.md`
- Modify: `docs/operations-and-observability.md`
- Modify: `docs/development-and-conventions.md`

**Interfaces:**
- Ground-truth verified from `src/server/session.hpp`, `src/server/guc_registry.cpp`, `src/server/copy/`, `src/notify/notification_broker.hpp`, `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, `src/function/builtins/`.

- [ ] **Step 1: Update `docs/server-and-wire-protocol.md`**

- Document the 4-layer `Session` decomposition (`Session` thin facade + `SessionTxnController`, `ExtendedQueryRegistry`, `QueryStreamRunner`, `SessionCopyCoordinator`) and explicit reverse-destruction order.
- Document `PgConnection` split (`pg_connection.cpp` + `pg_connection_copy_notify.cpp`), PostgreSQL v3 `COPY IN`/`COPY OUT` wire frames (`'G'`/`'H'`/`'d'`/`'c'`/`'f'`), file formats (`TEXT`, `CSV`, `JSONL`, `XLSX` sandboxed in `src/server/copy/`), and async `NotificationResponse` (`'A'`) delivery via `NotificationBroker` (`src/notify/`).
- Update `SessionActivity` path (`src/common/obs/session_activity.hpp`), 25 live virtual catalog relations (`pg_live_catalog_tables.cpp` + `rocksql_telemetry_views.cpp`), and the server file-inventory table.

- [ ] **Step 2: Update `docs/sql-reference.md`**

Add concise, verified SQL syntax & function reference tables for:
- `VECTOR(d)` & HNSW indexes (`USING hnsw`, distance operators `<->`, `<=>`, `<#>`, `l2_distance`, `cosine_distance`, `neg_inner_product`, `WITH (m, ef_construction, quantization)`).
- BM25/BM25F Full-Text Search (`USING bm25`, `@@@`, `bm25_match`, `bm25_score`, `WITH (tokenizer='standard'|'jieba', k1, b, field_weights)`).
- Trigram Inverted Indexes (`USING trigram`, `LIKE`, `ILIKE`, `~`, `~*`, `similarity()`, `WITH (gram_size, cjk_bigram)`).
- Transactional `LISTEN`, `UNLISTEN`, `NOTIFY`, and `pg_notify(...)`.
- `COPY ... FROM/TO` (`STDIN`/`STDOUT`/sandboxed file, `FORMAT text|csv|jsonl|xlsx`, `WHERE`, `ON_ERROR`).

- [ ] **Step 3: Update `docs/operations-and-observability.md` & `docs/development-and-conventions.md`**

- In `docs/operations-and-observability.md`: update `src/common/obs/{logging,flight_recorder,session_activity,engine_telemetry}.hpp` paths, add the new `rocksql_*` telemetry views (`rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder`), and verify new GUCs (`hnsw.ef_search`, `bm25.*`, `trigram.*`, `copy.*`) against `src/server/guc_registry.cpp`.
- In `docs/development-and-conventions.md`: update the 6-file `thread_local` paths (`common/obs/blocking_wait_scope.cpp`, `runtime/cooperative_scheduler.cpp`, `common/obs/logging.cpp`, ...), `src/common/obs/engine_telemetry.hpp`, and virtual catalog registration recipe (`pg_live_catalog_tables.cpp` / `rocksql_telemetry_views.cpp`).

- [ ] **Step 4: Run repo-wide stale-path audit across ALL `docs/*.md` & `README.md`, and commit**

Run:
```bash
grep -rn "common/memory_pool\|common/spill_\|common/cooperative_scheduler\|common/notification_broker\|common/logging\|common/session_activity\|common/flight_recorder\|common/engine_telemetry\|live_tables\.cpp\|session_extended\.cpp\|session_streaming\.cpp\|common/types/vector_quant\|common/types/text_tokenizer\|common/types/jieba\|PrebuiltColumnarBackfill\|prebuilt_columnar\|13-library" README.md docs/*.md || echo "ALL_DOCS_CLEAN"
git add docs/server-and-wire-protocol.md docs/sql-reference.md docs/operations-and-observability.md docs/development-and-conventions.md
git commit -m "docs(server): sync server, SQL reference, operations, and conventions guides"
```
Expected: `ALL_DOCS_CLEAN`, clean commit.

---

### Task 5: Final End-to-End Verification Gate & Whole-Branch Pro Review

**Files:**
- Verify only (plus any polish fix if the Pro review flags a Critical/Important finding).

- [ ] **Step 1: Run full compile-firewall, zero-warning build, and formatting checks**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
```
Expected: `check_layer_deps.py` PASS (0 errors, 0 TU-size warnings, 0 SCCs), `cmake --build build -j` succeeds with 0 `src/` warnings, `format-check` PASS.

- [ ] **Step 2: Run full C++ & SLT CTest suite (`-LE e2e`) AND live TCP Python E2E suite (`-L e2e`)**

Run:
```bash
ctest --test-dir build --output-on-failure -LE e2e -j 4
ctest --test-dir build --output-on-failure -L e2e
```
Expected: 100% PASS on all 1,369 C++/SLT tests AND 100% PASS on `e2e_pytest`.

- [ ] **Step 3: Dispatch independent Pro whole-branch code review and confirm clean `git status`**

Dispatch a read-only `pro` research subagent reviewing all Phase 8 commits (guardrail script refactor + documentation accuracy + stale-link audit). Fix any Critical/Important findings in one pass, re-verify green gate, and confirm clean `git status`.
