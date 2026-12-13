# Extended `COPY` Protocol Implementation Plan

**Spec:** `docs/superpowers/specs/2026-12-14-extended-copy-protocol-design.md`  
**Target Branch:** `main` (logical grouped commits per milestone)

---

## Milestone 1: Dependencies, Config, Security Flags & Telemetry View
- **Goal:** Install & verify `zlib`, `expat`, and `libzip` (`default-features: false`) via vcpkg; add `DbConfig::copy_allowed_dir` / `copy_max_xlsx_bytes`, CLI flags `--copy-dir` / `--copy-max-xlsx-mb` (`ROCKSQL_COPY_DIR` / `ROCKSQL_COPY_MAX_XLSX_MB`), `CopyStatsSnapshot` in `EngineTelemetryProvider`, `Database` atomic copy counters, and `pg_catalog.rocksql_copy_stats`.
- **Files:**
  - `vcpkg.json`, `CMakeLists.txt`, `scripts/check_layer_deps.py` (Rule 2ab `<zip.h>`/`<expat.h>`/`<zlib.h>` confinement to `server/copy/copy_xlsx.cpp`)
  - `src/common/base/config.hpp`, `src/server/cli_config.cpp`
  - `src/common/engine_telemetry.hpp`, `src/server/database.hpp`, `src/server/database.cpp`
  - `src/catalog/pg_catalog/live_tables.cpp`, `src/server/session.cpp` (`IsLockFreeTableRef`)
  - `tests/unit/virtual_catalog_test.cpp` (`36u → 37u` + `rocksql_copy_stats` schema/query test)
- **Verification:** Reconfigure CMake (`cmake --preset default`), verify exact `expat` & `libzip` imported targets, build `rocksql_server_wire_tests`, run `VirtualCatalogTest.*`, `python3 scripts/check_layer_deps.py`, `clang-tidy`.

## Milestone 2: `COPY` AST, Parser, Binder Helpers, MDL Closure & Compact JSON Helper
- **Goal:** Parse PostgreSQL `COPY` grammar (`PgQuery__CopyStmt` + `DefElem` bool/int/string/star/list options + `WHERE`), add `Binder::BindTableColumnDefault` (supporting `DEFAULT` & `IDENTITY`) and `Binder::BindCopyWhereExpr`, wire `MdlExtractor` (`ROW_EXCLUSIVE` for `COPY FROM`, `ACCESS_SHARE` for `COPY TO`) + `MetadataLockPlanner` (FK closure, view/search_path closure, post-bind sequence MDL), wire `CheckReadOnlyReject` (`25006`), and add `jsonb::AppendCompactJsonValue` in `jsonb_codec.cpp`.
- **Files:**
  - `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`, `src/parser/ast_format.cpp`
  - `src/binder/binder.hpp`, `src/binder/binder.cpp`, `src/binder/bind_ddl.cpp`
  - `src/server/mdl_extractor.cpp`, `src/server/metadata_lock_planner.hpp`, `src/server/metadata_lock_planner.cpp`
  - `src/server/session.cpp`, `src/server/session_extended.cpp`
  - `src/common/types/jsonb_utils.hpp`, `src/common/types/jsonb_codec.cpp`
- **Verification:** Build `rocksql_frontend_opt_tests rocksql_server_wire_tests`, run existing parser/binder/MDL tests, `clang-tidy`, `check_layer_deps.py`.

## Milestone 3: Native `TEXT`, `CSV`, `JSONL`, and `XLSX` Codecs & Path Sandbox
- **Goal:** Implement all four streaming codecs (`copy_options`, `copy_text_csv`, `copy_jsonl`, `copy_xlsx` with `libzip` + `expat` SAX) and canonical path sandbox `ResolveAndValidateCopyPath` under `src/server/copy/` (zero `txn/txn.hpp` or `session_internal.hpp` includes in any header or codec TU).
- **Files:**
  - `src/server/copy/copy_options.hpp`, `src/server/copy/copy_options.cpp`
  - `src/server/copy/copy_text_csv.hpp`, `src/server/copy/copy_text_csv.cpp`
  - `src/server/copy/copy_jsonl.hpp`, `src/server/copy/copy_jsonl.cpp`
  - `src/server/copy/copy_xlsx.hpp`, `src/server/copy/copy_xlsx.cpp`
  - `CMakeLists.txt`, `tests/unit/copy_codecs_test.cpp` (in `rocksql_engine_unit_tests`)
- **Verification:** Build `rocksql_engine_unit_tests`, run `CopyCodecsTest.*`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py` (confirm `lock_manager.hpp`/`ssi_manager.hpp` fan-in ≤ 20%).

## Milestone 4: Transactional `CopyExecutor`, `Session` Lifecycle & Integration Tests
- **Goal:** Implement `CopyInSession` (reusing `PhysicalInsert`, defaults/`IDENTITY`, `CHECK`, `WHERE`, `ON_ERROR 'ignore'`, `1,024`-row `DataChunk`s) and `CopyOutSession` (reusing `OpenStreamingQuery` + `PointPlan` fast path + `ResultBatchSink` + atomic temp-file write/rename) inside `src/server/copy/copy_executor.{hpp,cpp}` and wire into `Session` (including embedded file `COPY` + wire `STDIN`/`STDOUT` handles + disconnect/timeout teardown).
- **Files:**
  - `src/server/copy/copy_executor.hpp`, `src/server/copy/copy_executor.cpp`
  - `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_streaming.cpp`, `src/server/session_extended.cpp`
  - `CMakeLists.txt`, `tests/integration/copy_integration_test.cpp`
- **Verification:** Build `rocksql_integration_tests`, run `CopyIntegrationTest.*`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`.

## Milestone 5: PostgreSQL v3 Wire Sub-Protocol (`'G'`/`'H'`/`'d'`/`'c'`/`'f'`), E2E & Demo
- **Goal:** Add `CopyDataMsg` / `CopyDoneMsg` / `CopyFailMsg` decoding in both `DecodeFrontendFrame()` AND `ReadOversizedMessageBody()`, add `AppendCopyInResponse` / `AppendCopyOutResponse` / `AppendCopyData` / `AppendCopyDone`, implement `PgConnection::ReadNextMessage()`, `RunCopyInLoop()`, and `RunCopyOutLoop()` across Simple Query (including multi-statement scripts) and Extended Query (skipping Bind+Execute+Sync fusion for `COPY`), add socketpair tests, `psql \copy` + `psycopg3` + `zipfile` E2E tests, and `examples/12_copy_csv_jsonl_excel.py`.
- **Files:**
  - `src/server/wire/pg_wire.hpp`, `src/server/wire/pg_wire_async.hpp`, `src/server/wire/pg_wire.cpp`
  - `src/server/wire/pg_connection.hpp`, `src/server/wire/pg_connection.cpp`
  - `tests/unit/asio_server_test.cpp`, `tests/e2e/test_pg_ecosystem.py`
  - `examples/12_copy_csv_jsonl_excel.py`, `examples/README.md`
- **Verification:** Build `rocksql-server rocksql_server_wire_tests`, run `AsioServerTest.Copy*` + `pytest tests/e2e/test_pg_ecosystem.py -k copy -v`, `clang-tidy`.

## Milestone 6: Full Verification Gate & Whole-Branch Code Review
- **Goal:** Run full build, `format-check`, `check_layer_deps.py`, `clang-tidy --warnings-as-errors='*'` on all modified `src/` TUs, full `ctest` + `pytest`, dispatch one fresh whole-branch `research` code reviewer over the entire branch, fix all Critical/Important findings with regression tests, and re-verify.
