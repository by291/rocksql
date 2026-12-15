# God-File Decomposition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the remaining 6 oversized and multi-domain translation units (`live_tables.cpp`, `parse_stmt.cpp`, `bind_ddl.cpp`, `constraint_rewrites.cpp`, `physical_scan_candidates.cpp`, `bm25_segment.cpp`) into cohesive, single-responsibility TUs so `scripts/check_layer_deps.py` reports **0 TU-size warnings (> 2,500 LOC)** and every refactored TU stays strictly `<= 1,600 LOC`.

**Architecture:** Each task splits one oversized `.cpp` file along its natural domain boundaries without changing any SQL semantics, wire behavior, public API signatures, or CMake static library topology (retaining the 6 coarse libraries). Cross-TU private helpers live in tightly scoped `*_internal.hpp` headers confined by Rule 2ac in `scripts/check_layer_deps.py`, and each task updates `CMakeLists.txt` and `scripts/check_layer_deps.py` atomically with its own targeted test run and conventional commit.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake/Ninja, `clang-format` (Google 80-col), `python3 scripts/check_layer_deps.py`, GoogleTest / CTest.

**Spec:** [2026-12-14-architecture-consolidation-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-14-architecture-consolidation-design.md) (§5.6, §6)

## Global Constraints

- **Toolchain & Language:** C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), `-Wall -Wextra -Wpedantic`, zero `src/` compile warnings, zero `dynamic_cast<...>`, zero session/query `thread_local`.
- **TU Size Targets:** Zero `check_layer_deps.py` warnings > 2,500 LOC across all human-authored `src/**/*.cpp`; every refactored TU in this plan strictly `<= 1,600 LOC`.
- **Fan-In & Acyclicity Ceilings:** `txn/txn.hpp` <= `20.0%`, `txn/lock_manager.hpp` <= `8.0%`, `txn/ssi_manager.hpp` <= `8.0%`, `text/text_tokenizer.hpp` <= `8.0%`, `<rocksdb/...>` <= `2.5%`, 0 module-level SCC cycles.
- **No Library Explosion & No Forwarding Shims:** Keep the 6 coarse static libraries (`rocksql_common`, `rocksql_storage`, `rocksql_core`, `rocksql_execution`, `rocksql_frontend`, `rocksql_server`); delete replaced source files (`live_tables.cpp`) in the same task.
- **Private Header Confinement (Rule 2ac):** Every new or updated `*_internal.hpp` header is registered in `scripts/check_layer_deps.py` Rule 2ac in the exact task that creates or extends it.
- **Code Style & Commit Hygiene:** RockSQL formatting (`/opt/homebrew/bin/clang-format`, Google 80-col), logical blank lines, clear file/section banners and comments; descriptive conventional commits per task (never write phase-numbered commit messages).
- **Zero Behavior Change:** 100% SQL, PG wire, GUC, SQLSTATE, and on-disk compatibility.

## Review Focus

1. **Deterministic virtual catalog registration & lock/SSI header fan-in** — Splitting `live_tables.cpp` into `pg_live_catalog_tables.cpp` (schema metadata) and `rocksql_telemetry_views.cpp` (runtime stats/locks/telemetry) must register all 25 live relations with zero duplicates or omissions, and `pg_live_catalog_tables.cpp` must NOT include `txn/lock_manager.hpp` or `txn/ssi_manager.hpp` (pinned by `VirtualCatalogTest.*` + `check_layer_deps.py` fan-in check in Task 1).
2. **Cross-TU recursive statement parsing (`EXPLAIN` & `COPY (SELECT ...)`)** — Moving `ParseExplainStmt` and `ParseCopyStmt` into `parse_utility.cpp` requires exposing `ParseSingleStatement` (alongside existing `ParseSelectStmtNode`) in `parser_internal.hpp`; breaking recursion or `COPY (SELECT ...)` target validation would silently regress utility parsing (pinned by `ParserTest.*` + `CopyIntegrationTest.*` in Task 2).
3. **DDL binder static/cross-TU helpers (`SERIAL` sequences, `WITH (...)` options, `CHECK`/`USING` expressions)** — Splitting `bind_ddl.cpp` into `bind_ddl.cpp`, `bind_ddl_index.cpp`, and `bind_ddl_alter.cpp` must preserve identical SQLSTATE errors for `CREATE TABLE` storage options/defaults/CHECKs, `CREATE INDEX` AM validation via `IndexAmDescriptor`, and `ALTER TABLE` FK/USING/sequence rewrites (pinned by `DmlIndexParserBinderTest.*` + `AlterTable*` tests in Task 3).
4. **Optimizer guardrail completeness (Rule 2y & Rule 2ac)** — Splitting `constraint_rewrites.cpp` and `physical_scan_candidates.cpp` must register `constraint_rewrites_internal.hpp` in Rule 2ac, extend `physical_optimizer_internal.hpp` in Rule 2ac, and add `physical_vector_candidates.cpp`, `physical_bm25_candidates.cpp`, and `physical_trigram_candidates.cpp` to Rule 2y `phys_lowering_tus` so post-hoc cost patching stays banned across all scan candidate TUs (pinned by `check_layer_deps.py` + `ConstraintRewrites*` / `VectorSearchIntegrationTest.*` / `Bm25HybridSearchIntegrationTest.*` / `TrigramIndexIntegrationTest.*` in Tasks 4 & 5).
5. **Inverted-index varint block decoding & cursor tie-breaking parity** — Extracting `DecodePostingBlock` / `DecodePositionBlock` into `bm25_segment_internal.hpp` and moving `Bm25SearchCursor` (`bm25_cursor.cpp`) plus `TrigramDnfCursor`/`TrigramSimilarityCursor` (`trigram_cursor.cpp`) must preserve exact bounds checking, lazy position decoding, Block-Max WAND upper bounds, and deterministic `logical_pk` tie-breaking (pinned by `Bm25SegmentTest.*` + `Bm25HybridSearchIntegrationTest.*` + `TrigramIndexIntegrationTest.*` in Task 6).

---

### Task 1: Split `src/catalog/pg_catalog/live_tables.cpp` into `pg_live_catalog_tables.cpp` and `rocksql_telemetry_views.cpp`

**Files:**
- Create: `src/catalog/pg_catalog/pg_catalog_live_internal.hpp`
- Create: `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`
- Create: `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`
- Delete: `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `src/catalog/pg_catalog_virtual.hpp` (add `RegisterRocksqlTelemetryViews` declaration in `pg_catalog_detail`, update header doc comment)
- Modify: `src/catalog/pg_catalog/registry.cpp` (invoke `RegisterRocksqlTelemetryViews(*reg)` immediately after `RegisterLivePgCatalogTables(*reg)`)
- Modify: `CMakeLists.txt` (replace `live_tables.cpp` with `pg_live_catalog_tables.cpp` and `rocksql_telemetry_views.cpp` in `rocksql_storage`)
- Modify: `scripts/check_layer_deps.py` (add `catalog/pg_catalog/pg_catalog_live_internal.hpp` to Rule 2ac)
- Test: `tests/unit/virtual_catalog_test.cpp`

**Interfaces:**
- Consumes: `VirtualCatalogRegistry`, `VirtualTable`, `VirtualColumnDef`, `ProjectVirtualRow`, OID/column helpers from `src/catalog/pg_catalog_virtual.hpp`; `GetIndexAmDescriptor` from `src/catalog/index_am.hpp`.
- Produces:
  - In `src/catalog/pg_catalog/pg_catalog_live_internal.hpp` (`namespace rocksql::pg_catalog_detail`):
    - `[[nodiscard]] double EstimateLiveCatalogRows(const CatalogView& catalog) noexcept;`
    - `[[nodiscard]] int64_t ResolveNamespaceOid(const CatalogView& catalog, std::string_view schema_name);`
  - In `src/catalog/pg_catalog_virtual.hpp` (`namespace rocksql::pg_catalog_detail`):
    - `void RegisterLivePgCatalogTables(VirtualCatalogRegistry& registry);` (10 schema/DDL metadata tables: `pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_views`, `pg_sequence`, `pg_depend`)
    - `void RegisterRocksqlTelemetryViews(VirtualCatalogRegistry& registry);` (4 runtime activity/lock/extended-stats tables `pg_stat_activity`, `pg_locks`, `pg_statistic_ext`, `pg_stats_ext` + 11 `rocksql_*` telemetry views: `rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`, `rocksql_scheduler_stats`, `rocksql_columnar_replicas`, `rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder`)

- [ ] **Step 1: Create `src/catalog/pg_catalog/pg_catalog_live_internal.hpp`**

Declare `EstimateLiveCatalogRows` and `ResolveNamespaceOid` in `namespace rocksql::pg_catalog_detail` with a clear visibility banner stating it is private to `pg_live_catalog_tables.cpp` and `rocksql_telemetry_views.cpp`. Include only `<cstdint>`, `<string_view>`, and `"catalog/pg_catalog_virtual.hpp"`.

- [ ] **Step 2: Create `src/catalog/pg_catalog/pg_live_catalog_tables.cpp` (~1,280 LOC)**

Move `EstimateLiveCatalogRows`, `ResolveNamespaceOid`, and the 10 schema/DDL metadata relations (`pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_views`, `pg_sequence`, `pg_depend`) plus `RegisterLivePgCatalogTables` from `live_tables.cpp`. Include ONLY schema/catalog headers (`catalog/pg_catalog/pg_catalog_live_internal.hpp`, `catalog/catalog.hpp`, `catalog/index_am.hpp`, std headers) — zero `txn/lock_manager.hpp`, `txn/ssi_manager.hpp`, `session_activity.hpp`, `engine_telemetry.hpp`, or `flight_recorder.hpp`.

- [ ] **Step 3: Create `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` (~1,320 LOC)**

Move `pg_stat_activity`, `pg_locks`, `pg_statistic_ext`, `pg_stats_ext`, and all 11 `rocksql_*` live telemetry views (`ClampUint64ToInt8`, `ClampUint32ToInt4`, `EstimateRocksqlSingleRow`, and all 11 `MaterializeRocksql*` functions) plus `RegisterRocksqlTelemetryViews` from `live_tables.cpp`. Keep `#include "txn/lock_manager.hpp"`, `"txn/ssi_manager.hpp"`, and `common/obs/*` telemetry headers strictly in this TU.

- [ ] **Step 4: Wire `registry.cpp`, `pg_catalog_virtual.hpp`, `CMakeLists.txt`, `check_layer_deps.py`, and delete `live_tables.cpp`**

- Update `src/catalog/pg_catalog_virtual.hpp` to declare `RegisterRocksqlTelemetryViews` and update its file-header layout list.
- Update `src/catalog/pg_catalog/registry.cpp` to call `pg_catalog_detail::RegisterRocksqlTelemetryViews(*reg);` immediately after `RegisterLivePgCatalogTables(*reg);`.
- Replace `src/catalog/pg_catalog/live_tables.cpp` in `CMakeLists.txt` (`rocksql_storage`) with `src/catalog/pg_catalog/pg_live_catalog_tables.cpp` and `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`.
- Add `("catalog/pg_catalog/pg_catalog_live_internal.hpp", re.compile(r"catalog/pg_catalog/(?:pg_live_catalog_tables|rocksql_telemetry_views)\.cpp"))` to `core_private_header_rules` (Rule 2ac) in `scripts/check_layer_deps.py`.
- Delete `src/catalog/pg_catalog/live_tables.cpp`.

- [ ] **Step 5: Format, check LOCs & layer deps, build, and run targeted tests**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/catalog/pg_catalog/pg_catalog_live_internal.hpp src/catalog/pg_catalog/pg_live_catalog_tables.cpp src/catalog/pg_catalog/rocksql_telemetry_views.cpp src/catalog/pg_catalog/registry.cpp src/catalog/pg_catalog_virtual.hpp
wc -l src/catalog/pg_catalog/pg_live_catalog_tables.cpp src/catalog/pg_catalog/rocksql_telemetry_views.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_server_wire_tests rocksql_integration_tests -j
./build/rocksql_server_wire_tests --gtest_filter="VirtualCatalogTest.*"
./build/rocksql_integration_tests --gtest_filter="*PgCatalog*:*Telemetry*:*ExtendedStats*"
```
Expected: both new TUs `<= 1,600 LOC`, `live_tables.cpp` warning gone from `check_layer_deps.py`, `lock_manager.hpp` & `ssi_manager.hpp` fan-in unchanged, 0 `src/` warnings, all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add -A src/catalog/pg_catalog/ src/catalog/pg_catalog_virtual.hpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(catalog): split live_tables into pg_live_catalog_tables and rocksql_telemetry_views"
```

---

### Task 2: Split `src/parser/parse_stmt.cpp` into `parse_stmt.cpp`, `parse_dml.cpp`, and `parse_utility.cpp`

**Files:**
- Create: `src/parser/parse_dml.cpp`
- Create: `src/parser/parse_utility.cpp`
- Modify: `src/parser/parser_internal.hpp` (declare DML, utility, and `ParseSingleStatement` cross-TU entry points)
- Modify: `src/parser/parse_stmt.cpp` (keep FROM-clause, CTE/VALUES/SELECT, locking/grouping-sets, `ParseSingleStatement` dispatch, and `Parser::Parse` / `Parser::ParseExpr`)
- Modify: `CMakeLists.txt` (add `src/parser/parse_dml.cpp` and `src/parser/parse_utility.cpp` to `rocksql_frontend`)
- Modify: `scripts/check_layer_deps.py` (register `parser/parser_internal.hpp` in Rule 2ac confined to `parser/[^/]+\.cpp`)
- Test: `tests/unit/dml_index_parser_binder_test.cpp`, `tests/integration/copy_integration_test.cpp`

**Interfaces:**
- Consumes: `PbStr`, `PbNodes`, `PbNodeTypeName`, `PbEnumName`, `Unsupported`, `ToLowerAscii`, `ExtractPgStringNode`, `ExtractPgQualifiedName`, `ParseRangeVar`, `ParseExpr`, `ParseSelectStmtNode` from `src/parser/parser_internal.hpp`.
- Produces (in `src/parser/parser_internal.hpp`, `namespace rocksql::parser_detail`):
  - Shared statement dispatcher (defined in `parse_stmt.cpp`, consumed by `ParseExplainStmt` in `parse_utility.cpp`):
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(const PgQuery__Node* node);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(const PgQuery__Node* node);` (if needed by `ParseUpdateStmt`/`ParseDeleteStmt` `FROM`/`USING` clauses — verify and expose cleanly!)
    - `[[nodiscard]] Status ParseWithClause(const PgQuery__WithClause& with_clause, ast::WithClause* out);` (if needed by DML `WITH ... INSERT/UPDATE/DELETE`!)
  - DML converters (defined in `parse_dml.cpp`):
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseInsertStmt(const PgQuery__InsertStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseUpdateStmt(const PgQuery__UpdateStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseDeleteStmt(const PgQuery__DeleteStmt& stmt);`
  - Utility converters (defined in `parse_utility.cpp`):
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseTransactionStmt(const PgQuery__TransactionStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseVariableSetStmt(const PgQuery__VariableSetStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseVariableShowStmt(const PgQuery__VariableShowStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseExplainStmt(const PgQuery__ExplainStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseVacuumStmt(const PgQuery__VacuumStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCopyStmt(const PgQuery__CopyStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseListenStmt(const PgQuery__ListenStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseUnlistenStmt(const PgQuery__UnlistenStmt& stmt);`
    - `[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseNotifyStmt(const PgQuery__NotifyStmt& stmt);`

- [ ] **Step 1: Update `src/parser/parser_internal.hpp`**

Add the cross-TU declarations listed in `Interfaces` (checking whether `ParseInsertStmt`/`ParseUpdateStmt`/`ParseDeleteStmt` call `ParseTableExpr` or `ParseWithClause` and exporting those in `parser_detail` as needed) and update the header's TU inventory comment.

- [ ] **Step 2: Create `src/parser/parse_dml.cpp` (~480 LOC)**

Move `ParseReturningClause`, `ParseOnConflictClause`, `ParseInsertStmt`, `ParseUpdateStmt`, and `ParseDeleteStmt` from `parse_stmt.cpp` into `src/parser/parse_dml.cpp` under `namespace rocksql::parser_detail`.

- [ ] **Step 3: Create `src/parser/parse_utility.cpp` (~950 LOC)**

Move transaction/savepoint helpers & `ParseTransactionStmt`, GUC helpers & `ParseVariableSetStmt` / `ParseVariableShowStmt`, boolean option helpers & `ParseExplainStmt` / `ParseVacuumStmt`, `ParseCopyStmt`, and `ParseListenStmt` / `ParseUnlistenStmt` / `ParseNotifyStmt` into `src/parser/parse_utility.cpp` under `namespace rocksql::parser_detail`.

- [ ] **Step 4: Trim `src/parser/parse_stmt.cpp` (~1,220 LOC) and update `CMakeLists.txt` & `check_layer_deps.py`**

- Remove moved functions from `parse_stmt.cpp`; route `PG_QUERY__NODE__NODE_{INSERT,UPDATE,DELETE,TRANSACTION,VARIABLE_SET,VARIABLE_SHOW,EXPLAIN,VACUUM,COPY,LISTEN,UNLISTEN,NOTIFY}_STMT` in `ParseSingleStatement` to the new `parser_detail::Parse*` entry points.
- Add `src/parser/parse_dml.cpp` and `src/parser/parse_utility.cpp` to `rocksql_frontend` in `CMakeLists.txt`.
- Add `("parser/parser_internal.hpp", re.compile(r"parser/[^/]+\.cpp"))` to Rule 2ac in `scripts/check_layer_deps.py`.

- [ ] **Step 5: Format, check LOCs & layer deps, build, and run targeted tests**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/parser/parser_internal.hpp src/parser/parse_stmt.cpp src/parser/parse_dml.cpp src/parser/parse_utility.cpp
wc -l src/parser/parse_stmt.cpp src/parser/parse_dml.cpp src/parser/parse_utility.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_engine_unit_tests rocksql_frontend_opt_tests rocksql_integration_tests -j
./build/rocksql_engine_unit_tests --gtest_filter="DmlIndexParserBinderTest.*"
./build/rocksql_integration_tests --gtest_filter="CopyIntegrationTest.*:ListenNotifyIntegrationTest.*"
```
Expected: all 3 parser TUs `<= 1,600 LOC`, `parse_stmt.cpp` warning gone from `check_layer_deps.py`, 0 `src/` warnings, all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/parser/parser_internal.hpp src/parser/parse_stmt.cpp src/parser/parse_dml.cpp src/parser/parse_utility.cpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(parser): extract parse_dml and parse_utility from parse_stmt"
```

---

### Task 3: Split `src/binder/bind_ddl.cpp` into `bind_ddl.cpp`, `bind_ddl_index.cpp`, and `bind_ddl_alter.cpp`

**Files:**
- Create: `src/binder/bind_ddl_index.cpp`
- Create: `src/binder/bind_ddl_alter.cpp`
- Modify: `src/binder/bind_ddl.cpp` (keep `CREATE/DROP TABLE/SEQUENCE/SCHEMA/VIEW/STATISTICS/TYPE` and `TRUNCATE`)
- Modify: `src/binder/binder_internal.hpp` (update TU comment and declare `BuildCreateSequenceRequest` if shared across TUs; check if any local helper in `bind_ddl.cpp` is shared with `bind_ddl_index.cpp` or `bind_ddl_alter.cpp`)
- Modify: `CMakeLists.txt` (add `src/binder/bind_ddl_index.cpp` and `src/binder/bind_ddl_alter.cpp` to `rocksql_frontend`)
- Test: `tests/unit/dml_index_parser_binder_test.cpp`, `tests/integration/columnar_ddl_test.cpp`

**Interfaces:**
- Consumes: `binder_detail::*` helpers in `src/binder/binder_internal.hpp`; `GetIndexAmDescriptor`, `ParseIndexAccessMethod`, `HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec` from `src/catalog/index_am.hpp`; `Binder::*` static/member methods in `src/binder/binder.hpp`.
- Produces (already declared in `src/binder/binder_internal.hpp` & `src/binder/binder.hpp`):
  - `src/binder/bind_ddl_index.cpp`: `binder_detail::BindCreateIndex`, `binder_detail::BindDropIndex`
  - `src/binder/bind_ddl_alter.cpp`: `binder_detail::BindAlterSequence`, `binder_detail::BindAlterSchema`, `binder_detail::BindAlterView`, `Binder::ValidateAndBuildAlterForeignKey`, `Binder::BindColumnDefaultExpr`, `Binder::ExtractDefaultSequenceRefs`, `Binder::BindTableCheckExpr`, `Binder::BindCopyWhereExpr`, `Binder::BindAlterColumnUsingExpr`, `Binder::BindTableStorageOptions`
  - `src/binder/bind_ddl.cpp`: `binder_detail::BindCreateTable`, `BindDropTable`, `BindTruncate`, `BindCreateSequence`, `BindDropSequence`, `BindCreateSchema`, `BindDropSchema`, `BindCreateView`, `BindDropView`, `BindCreateStatistics`, `BindDropStatistics`, `BindCreateType`, `BindDropType`

- [ ] **Step 1: Create `src/binder/bind_ddl_index.cpp` (~480 LOC)**

Move `BindCreateIndex` and `BindDropIndex` (plus any local helper used exclusively by index binding) from `src/binder/bind_ddl.cpp` into `src/binder/bind_ddl_index.cpp`, keeping `#include "catalog/index_am.hpp"` localized to index DDL binding.

- [ ] **Step 2: Create `src/binder/bind_ddl_alter.cpp` (~880 LOC)**

Move `BindAlterSequence`, `BindAlterSchema`, `BindAlterView`, `Binder::ValidateAndBuildAlterForeignKey`, `Binder::BindColumnDefaultExpr`, `Binder::ExtractDefaultSequenceRefs` (and its anonymous-namespace sequence-ref walkers `ParseDefaultSeqLiteralName`, `TryExtractDefaultStaticSeqLiteral`, `WalkDefaultExprForSeqRefs`), `BindTableRowPredicateExpr`, `Binder::BindTableCheckExpr`, `Binder::BindCopyWhereExpr`, `Binder::BindAlterColumnUsingExpr`, and `Binder::BindTableStorageOptions` from `src/binder/bind_ddl.cpp` into `src/binder/bind_ddl_alter.cpp`.

- [ ] **Step 3: Trim `src/binder/bind_ddl.cpp` (~1,160 LOC) and update `binder_internal.hpp` & `CMakeLists.txt`**

- Remove moved functions and unused includes (such as `catalog/index_am.hpp` if unused in `bind_ddl.cpp`) from `src/binder/bind_ddl.cpp`.
- Update the file-header TU inventory in `src/binder/binder_internal.hpp` (Rule 2ac already matches `binder/[^/]+\.cpp`).
- Add `src/binder/bind_ddl_index.cpp` and `src/binder/bind_ddl_alter.cpp` to `rocksql_frontend` in `CMakeLists.txt`.

- [ ] **Step 4: Format, check LOCs & layer deps, build, and run targeted tests**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/binder/binder_internal.hpp src/binder/bind_ddl.cpp src/binder/bind_ddl_index.cpp src/binder/bind_ddl_alter.cpp
wc -l src/binder/bind_ddl.cpp src/binder/bind_ddl_index.cpp src/binder/bind_ddl_alter.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_engine_unit_tests rocksql_integration_tests -j
./build/rocksql_engine_unit_tests --gtest_filter="DmlIndexParserBinderTest.*"
./build/rocksql_integration_tests --gtest_filter="ColumnarDdlTest.*:VectorSearchIntegrationTest.AlterTable*:TrigramIndexIntegrationTest.*:Bm25HybridSearchIntegrationTest.*"
```
Expected: all 3 binder DDL TUs `<= 1,600 LOC`, **0 TU-size warnings (> 2,500 LOC) remaining in `check_layer_deps.py`**, 0 `src/` warnings, all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/binder/binder_internal.hpp src/binder/bind_ddl.cpp src/binder/bind_ddl_index.cpp src/binder/bind_ddl_alter.cpp CMakeLists.txt
git commit -m "refactor(binder): split bind_ddl into core, index, and alter DDL binders"
```

---

### Task 4: Split `src/optimizer/rewrites/constraint_rewrites.cpp` into Driver, Join Elimination, and 3VL CHECK Pruning

**Files:**
- Create: `src/optimizer/rewrites/constraint_rewrites_internal.hpp`
- Create: `src/optimizer/rewrites/constraint_rewrites_joins.cpp`
- Create: `src/optimizer/rewrites/constraint_rewrites_check.cpp`
- Modify: `src/optimizer/rewrites/constraint_rewrites.cpp` (keep shared helpers, `DISTINCT` elimination, `GROUP BY` FD pruning, `RewriteNode` driver, and public `ApplyConstraintRewritesInPlan`)
- Modify: `CMakeLists.txt` (add `constraint_rewrites_joins.cpp` and `constraint_rewrites_check.cpp` to `rocksql_frontend`)
- Modify: `scripts/check_layer_deps.py` (add `optimizer/rewrites/constraint_rewrites_internal.hpp` to Rule 2ac)
- Test: `tests/unit/constraint_rewrites_test.cpp`, `tests/integration/constraint_rewrites_integration_test.cpp`

**Interfaces:**
- Consumes: `LogicalProperties`, `CteLogicalPropertiesMap`, `OptimizerContext`, `optimizer_detail::*` (`expr_properties.hpp`, `value_domain.hpp`, `optimizer_internal.hpp`).
- Produces (in `src/optimizer/rewrites/constraint_rewrites_internal.hpp`, `namespace rocksql::constraint_rewrites_detail`):
  - Types: `BindingSet`, `BindingReplacement`, `BindingReplacementMap`
  - Shared helpers (defined in `constraint_rewrites.cpp`):
    - `[[nodiscard]] bool ExprIsPureAndFaultFree(const BoundExpr* expr) noexcept;`
    - `void ApplyBindingReplacementsToNode(LogicalPlanNode* node, const BindingReplacementMap& replacements);`
  - Join elimination rules (defined in `constraint_rewrites_joins.cpp`):
    - `[[nodiscard]] std::unique_ptr<LogicalPlanNode> TryEliminateOuterJoin(std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above, bool preserve_all, const OptimizerContext& ctx, const CteLogicalPropertiesMap* cte_props, bool* changed);`
    - `[[nodiscard]] std::unique_ptr<LogicalPlanNode> TryEliminateFkInnerJoin(std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above, const BindingSet& non_substitutable, bool block_all_substitutions, bool preserve_all, bool parent_requires_positional_order, const OptimizerContext& ctx, const CteLogicalPropertiesMap* cte_props, BindingReplacementMap* out_subs, bool* changed);`
  - 3VL `CHECK` contradiction pruning (defined in `constraint_rewrites_check.cpp`):
    - `[[nodiscard]] std::unique_ptr<LogicalPlanNode> TryPruneFilterOverGetByCheckConstraints(std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx, bool* changed);`
  *(Exact parameter lists verified against `src/optimizer/rewrites/constraint_rewrites.cpp` during extraction so zero signature drift occurs.)*

- [ ] **Step 1: Create `src/optimizer/rewrites/constraint_rewrites_internal.hpp`**

Declare `BindingSet`, `BindingReplacement`, `BindingReplacementMap`, `ExprIsPureAndFaultFree`, `ApplyBindingReplacementsToNode`, `TryEliminateOuterJoin`, `TryEliminateFkInnerJoin`, and `TryPruneFilterOverGetByCheckConstraints` in `namespace rocksql::constraint_rewrites_detail` with a strict private-visibility banner.

- [ ] **Step 2: Create `src/optimizer/rewrites/constraint_rewrites_joins.cpp` (~720 LOC)**

Move Rewrite 1 (`AggExprIsNonOverflowingAndPure`, `SubtreeIsPureAndFaultFreeForJoinElim`, `TryEliminateOuterJoin`) and Rewrite 2 (`TraceUnfilteredParentBaseScan`, `TraceBaseColumnOrigin`, `TryEliminateFkInnerJoin`) from `constraint_rewrites.cpp` into `constraint_rewrites_joins.cpp`.

- [ ] **Step 3: Create `src/optimizer/rewrites/constraint_rewrites_check.cpp` (~750 LOC)**

Move Rewrite 5 (`IsComparisonBinaryOp`, `TryExtractHomogeneousInOr`, `PairRelRefutes`, `PairRelImplies`, `IsGuaranteedFalse`, `IsGuaranteedTrue`, `FactsContradictAnyCheck`, `TryPruneFilterOverGetByCheckConstraints`, and all supporting 3VL fact structs) from `constraint_rewrites.cpp` into `constraint_rewrites_check.cpp`.

- [ ] **Step 4: Trim `src/optimizer/rewrites/constraint_rewrites.cpp` (~1,020 LOC) and update `CMakeLists.txt` & `check_layer_deps.py`**

- Keep shared helpers (`ExprIsPureAndFaultFree`, `ApplyBindingReplacementsToNode`, `CollectCteConsumerNeededPositions`), Rewrite 3 (`TryEliminateRedundantDistinct`), Rewrite 4 (`TryPruneGroupByFunctionalDeps`), `RewriteNode`, and `ApplyConstraintRewritesInPlan` in `constraint_rewrites.cpp`.
- Add `src/optimizer/rewrites/constraint_rewrites_joins.cpp` and `src/optimizer/rewrites/constraint_rewrites_check.cpp` to `rocksql_frontend` in `CMakeLists.txt`.
- Add `("optimizer/rewrites/constraint_rewrites_internal.hpp", re.compile(r"optimizer/rewrites/constraint_rewrites(?:|_joins|_check)\.cpp"))` to Rule 2ac in `scripts/check_layer_deps.py`.

- [ ] **Step 5: Format, check LOCs & layer deps, build, and run targeted tests**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/optimizer/rewrites/constraint_rewrites_internal.hpp src/optimizer/rewrites/constraint_rewrites.cpp src/optimizer/rewrites/constraint_rewrites_joins.cpp src/optimizer/rewrites/constraint_rewrites_check.cpp
wc -l src/optimizer/rewrites/constraint_rewrites*.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_frontend_opt_tests rocksql_integration_tests -j
./build/rocksql_frontend_opt_tests --gtest_filter="ConstraintRewritesTest.*"
./build/rocksql_integration_tests --gtest_filter="ConstraintRewritesIntegrationTest.*"
```
Expected: all 3 `constraint_rewrites*.cpp` TUs `<= 1,600 LOC`, `check_layer_deps.py` PASS, 0 `src/` warnings, all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/optimizer/rewrites/constraint_rewrites_internal.hpp src/optimizer/rewrites/constraint_rewrites.cpp src/optimizer/rewrites/constraint_rewrites_joins.cpp src/optimizer/rewrites/constraint_rewrites_check.cpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(optimizer): split constraint_rewrites into driver, join elimination, and check pruning"
```

---

### Task 5: Split `src/optimizer/physical/physical_scan_candidates.cpp` into Core, Vector, and BM25 Candidate Builders

**Files:**
- Create: `src/optimizer/physical/physical_vector_candidates.cpp`
- Create: `src/optimizer/physical/physical_bm25_candidates.cpp`
- Modify: `src/optimizer/physical/physical_optimizer_internal.hpp` (declare shared helpers `BoundExprHasLocalColumnRef`, `BoundExprHasVolatileOrSubquery`, `ResolveSingleProjRef` plus `TryBuildVectorIndexCandidate`, `TryBuildBm25FilterCandidate`, `TryBuildBm25TopKCandidate`, `RewriteBm25MatchForTableTokenizers`)
- Modify: `src/optimizer/physical/physical_scan_candidates.cpp` (keep `PropagateSmallLimitBatchCap`, shared helper definitions, `LowerGetLeaf`, `LowerSortNode`, `LowerLimitNode`)
- Modify: `src/optimizer/physical/physical_trigram_candidates.cpp` (delete duplicate local `BoundExprHasVolatileOrSubquery` and `ResolveSingleProjRef` and call the shared declarations from `physical_optimizer_internal.hpp`)
- Modify: `CMakeLists.txt` (add `physical_vector_candidates.cpp` and `physical_bm25_candidates.cpp` to `rocksql_frontend`)
- Modify: `scripts/check_layer_deps.py` (add `physical_vector_candidates.cpp`, `physical_bm25_candidates.cpp`, and `physical_trigram_candidates.cpp` to Rule 2y `phys_lowering_tus`; add `vector_candidates|bm25_candidates` to Rule 2ac `physical_optimizer_internal.hpp` owner regex)
- Test: `tests/unit/optimizer_test.cpp`, `tests/integration/vector_search_integration_test.cpp`, `tests/integration/bm25_hybrid_search_integration_test.cpp`, `tests/integration/trigram_index_integration_test.cpp`

**Interfaces:**
- Consumes: `LoweredPlan`, `LowerContext`, `SlotMap`, `AnnotateNodeCost`, `LookupLogicalProps`, `LowerBoundExprToPhysical` from `physical_optimizer_internal.hpp` / `physical_lowering_helpers.hpp` / `physical_expr_lowering.hpp`.
- Produces (in `src/optimizer/physical/physical_optimizer_internal.hpp`, `namespace rocksql::physical_opt_detail`):
  - Shared expression/projection helpers (defined in `physical_scan_candidates.cpp`, consumed by vector, BM25, and trigram candidate builders):
    - `[[nodiscard]] bool BoundExprHasLocalColumnRef(const BoundExpr& expr) noexcept;`
    - `[[nodiscard]] bool BoundExprHasVolatileOrSubquery(const BoundExpr& expr) noexcept;`
    - `[[nodiscard]] const BoundExpr* ResolveSingleProjRef(const BoundExpr* expr, const LogicalProjection* proj) noexcept;`
  - HNSW Vector Top-K candidate builder (defined in `physical_vector_candidates.cpp`):
    - `[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildVectorIndexCandidate(const LogicalLimit& lim, const LogicalSort& fused_sort, const LogicalProjection* strip_proj, std::optional<int64_t> const_limit, std::optional<int64_t> const_offset, const planner_detail::LowerContext& lctx);`
  - BM25 Full-Text candidate builders & tokenizer-invariance rewriters (defined in `physical_bm25_candidates.cpp`):
    - `[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25MatchForTableTokenizers(const BoundExpr* pred, const TableCatalogEntry& table, const ankerl::unordered_dense::map<ColumnBinding, uint32_t>& get_binding_to_col, uint64_t snapshot_read_ts);`
    - `[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25FilterCandidate(const LogicalGet& get, const LogicalFilter& enclosing_filter, const OrderSpec& required_order, const planner_detail::LowerContext& lctx, bool zero_output_cols);`
    - `[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25TopKCandidate(const LogicalLimit& lim, const LogicalSort& fused_sort, const LogicalProjection* strip_proj, std::optional<int64_t> const_limit, std::optional<int64_t> const_offset, const planner_detail::LowerContext& lctx);`
    - `[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25CallsOverLogicalChild(const BoundExpr* expr, const LogicalPlanNode* child, uint64_t snapshot_read_ts);` *(already declared in `physical_optimizer_internal.hpp`)*

- [ ] **Step 1: Update `src/optimizer/physical/physical_optimizer_internal.hpp`**

Add declarations for `BoundExprHasLocalColumnRef`, `BoundExprHasVolatileOrSubquery`, `ResolveSingleProjRef`, `TryBuildVectorIndexCandidate`, `RewriteBm25MatchForTableTokenizers`, `TryBuildBm25FilterCandidate`, and `TryBuildBm25TopKCandidate` (mirroring the existing `TryBuildTrigramFilterCandidate` / `TryBuildTrigramTopKCandidate` declarations). Update the file-header owner list.

- [ ] **Step 2: Create `src/optimizer/physical/physical_vector_candidates.cpp` (~470 LOC)**

Move `MatchVectorDistanceMetric` and `TryBuildVectorIndexCandidate` from `physical_scan_candidates.cpp` into `physical_vector_candidates.cpp`.

- [ ] **Step 3: Create `src/optimizer/physical/physical_bm25_candidates.cpp` (~830 LOC)**

Move `MatchedBm25Call`, `MatchBm25Call`, `CollectAndConjuncts`, `RewriteBm25MatchForTableTokenizers`, `TryBuildBm25TopKCandidate`, `TryBuildBm25FilterCandidate`, `RewriteBm25CallsOverLogicalChild`, and all supporting BM25 helper routines from `physical_scan_candidates.cpp` into `physical_bm25_candidates.cpp`.

- [ ] **Step 4: Trim `physical_scan_candidates.cpp` (~1,190 LOC), deduplicate `physical_trigram_candidates.cpp`, and update `CMakeLists.txt` & `check_layer_deps.py`**

- Remove moved vector & BM25 code from `physical_scan_candidates.cpp`; promote `BoundExprHasLocalColumnRef`, `BoundExprHasVolatileOrSubquery`, and `ResolveSingleProjRef` from anonymous namespace into `namespace rocksql::physical_opt_detail`.
- Remove the duplicate anonymous-namespace `BoundExprHasVolatileOrSubquery` and `ResolveSingleProjRef` definitions in `src/optimizer/physical/physical_trigram_candidates.cpp` so all 4 scan candidate TUs share one single implementation.
- Add `src/optimizer/physical/physical_vector_candidates.cpp` and `src/optimizer/physical/physical_bm25_candidates.cpp` to `rocksql_frontend` in `CMakeLists.txt`.
- Update `scripts/check_layer_deps.py`:
  - Rule 2y `phys_lowering_tus`: add `optimizer/physical/physical_vector_candidates.cpp`, `optimizer/physical/physical_bm25_candidates.cpp`, and `optimizer/physical/physical_trigram_candidates.cpp`.
  - Rule 2ac `physical_optimizer_internal.hpp`: extend regex to include `vector_candidates|bm25_candidates`.

- [ ] **Step 5: Format, check LOCs & layer deps, build, and run targeted tests**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/optimizer/physical/physical_optimizer_internal.hpp src/optimizer/physical/physical_scan_candidates.cpp src/optimizer/physical/physical_vector_candidates.cpp src/optimizer/physical/physical_bm25_candidates.cpp src/optimizer/physical/physical_trigram_candidates.cpp
wc -l src/optimizer/physical/physical_*candidates.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_frontend_opt_tests rocksql_integration_tests -j
./build/rocksql_frontend_opt_tests --gtest_filter="OptimizerTest.*"
./build/rocksql_integration_tests --gtest_filter="VectorSearchIntegrationTest.*:Bm25HybridSearchIntegrationTest.*:TrigramIndexIntegrationTest.*"
```
Expected: all 4 `physical_*candidates.cpp` TUs `<= 1,600 LOC`, `check_layer_deps.py` PASS (Rule 2y & Rule 2ac clean), 0 `src/` warnings, all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/optimizer/physical/physical_optimizer_internal.hpp src/optimizer/physical/physical_scan_candidates.cpp src/optimizer/physical/physical_vector_candidates.cpp src/optimizer/physical/physical_bm25_candidates.cpp src/optimizer/physical/physical_trigram_candidates.cpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(optimizer): extract physical_vector_candidates and physical_bm25_candidates"
```

---

### Task 6: Split `src/text_index/bm25_segment.cpp` into Segment Core, BM25 Cursor, and Trigram Cursors + Full Verification Gate

**Files:**
- Create: `src/text_index/bm25_segment_internal.hpp`
- Create: `src/text_index/bm25_cursor.cpp`
- Create: `src/text_index/trigram_cursor.cpp`
- Modify: `src/text_index/bm25_segment.cpp` (keep varint codec, `Bm25SegmentBuilder`, and `Bm25Segment` core + compaction)
- Modify: `CMakeLists.txt` (add `src/text_index/bm25_cursor.cpp` and `src/text_index/trigram_cursor.cpp` to `rocksql_execution`)
- Modify: `scripts/check_layer_deps.py` (add `text_index/bm25_segment_internal.hpp` to Rule 2ac)
- Test: `tests/unit/bm25_segment_test.cpp`, `tests/integration/bm25_hybrid_search_integration_test.cpp`, `tests/integration/trigram_index_integration_test.cpp`, plus full CTest gate

**Interfaces:**
- Consumes: `Bm25Segment`, `Bm25SearchCursor`, `TrigramDnfCursor`, `TrigramSimilarityCursor`, `Bm25PostingBlockMeta`, `Bm25TermEntry`, `Bm25Candidate` from `src/text_index/bm25_segment.hpp`.
- Produces (in `src/text_index/bm25_segment_internal.hpp`, `namespace rocksql::bm25_detail`):
  - `inline constexpr uint32_t kInvalidCursorIdx = std::numeric_limits<uint32_t>::max();`
  - `[[nodiscard]] inline float DecodeTfX16(uint32_t tf_x16) noexcept;`
  - `[[nodiscard]] bool DecodePostingBlock(const std::vector<uint8_t>& blob, const Bm25PostingBlockMeta& meta, std::vector<uint32_t>* out_docs, std::vector<float>* out_tfs);` (defined in `bm25_segment.cpp`, shared by `Bm25Segment::DocHasTerm`, `Bm25Segment::Compact`, `Bm25SearchCursor`, `TrigramDnfCursor`, and `TrigramSimilarityCursor`)
  - `[[nodiscard]] bool DecodePositionBlock(const std::vector<uint8_t>& blob, const Bm25PostingBlockMeta& meta, std::vector<std::vector<uint32_t>>* out_positions);` (defined in `bm25_segment.cpp`, shared by `Bm25Segment::Compact` and `Bm25SearchCursor`)

- [ ] **Step 1: Create `src/text_index/bm25_segment_internal.hpp`**

Declare `kInvalidCursorIdx`, inline `DecodeTfX16`, `DecodePostingBlock`, and `DecodePositionBlock` in `namespace rocksql::bm25_detail` with a private-visibility banner restricting inclusion to `bm25_segment.cpp`, `bm25_cursor.cpp`, and `trigram_cursor.cpp`.

- [ ] **Step 2: Create `src/text_index/bm25_cursor.cpp` (~660 LOC)**

Move all `Bm25SearchCursor` and `Bm25SearchCursor::TermPostingCursor` method definitions (lines 721–1369 of `bm25_segment.cpp`) into `src/text_index/bm25_cursor.cpp`, including `"text_index/bm25_segment.hpp"` and `"text_index/bm25_segment_internal.hpp"`.

- [ ] **Step 3: Create `src/text_index/trigram_cursor.cpp` (~590 LOC)**

Move all `TrigramDnfCursor` and `TrigramSimilarityCursor` method definitions (lines 1370–1946 of `bm25_segment.cpp`) into `src/text_index/trigram_cursor.cpp`, including `"text_index/bm25_segment.hpp"` and `"text_index/bm25_segment_internal.hpp"`.

- [ ] **Step 4: Trim `src/text_index/bm25_segment.cpp` (~720 LOC) and update `CMakeLists.txt` & `check_layer_deps.py`**

- Keep `EncodeTfX16` (anonymous namespace), `bm25_detail::DecodePostingBlock`, `bm25_detail::DecodePositionBlock`, `Bm25Segment::AppendVarintU32` / `ReadVarintU32`, `Bm25SegmentBuilder`, and `Bm25Segment` core + `Compact` + `FromDeserialized` in `bm25_segment.cpp`.
- Add `src/text_index/bm25_cursor.cpp` and `src/text_index/trigram_cursor.cpp` to `rocksql_execution` in `CMakeLists.txt`.
- Add `("text_index/bm25_segment_internal.hpp", re.compile(r"text_index/(?:bm25_segment|bm25_cursor|trigram_cursor)\.cpp"))` to Rule 2ac in `scripts/check_layer_deps.py`.

- [ ] **Step 5: Format, run targeted tests, and run the Full Green Gate**

Run:
```bash
/opt/homebrew/bin/clang-format -i src/text_index/bm25_segment_internal.hpp src/text_index/bm25_segment.cpp src/text_index/bm25_cursor.cpp src/text_index/trigram_cursor.cpp
wc -l src/text_index/bm25_segment.cpp src/text_index/bm25_cursor.cpp src/text_index/trigram_cursor.cpp
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
ctest --test-dir build --output-on-failure -LE e2e -j 4
```
Expected:
- Every refactored TU across Tasks 1–6 is strictly `<= 1,600 LOC`.
- `python3 scripts/check_layer_deps.py` passes with **0 errors and 0 TU-size warnings (> 2,500 LOC)**.
- `cmake --build build -j` succeeds with **0 `src/` compiler warnings**.
- `format-check` PASS.
- `ctest --test-dir build --output-on-failure -LE e2e -j 4` passes **100% (1,369 / 1,369)**.

- [ ] **Step 6: Commit**

```bash
git add src/text_index/bm25_segment_internal.hpp src/text_index/bm25_segment.cpp src/text_index/bm25_cursor.cpp src/text_index/trigram_cursor.cpp CMakeLists.txt scripts/check_layer_deps.py
git commit -m "refactor(text_index): extract bm25_cursor and trigram_cursor from bm25_segment"
```
