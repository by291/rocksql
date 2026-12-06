# Phase 7 Wave 2a Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Slim `Session` by ~11k LOC (extracting `src/ddl/`, `src/execution/stats/`, `GucRegistry`/`SessionConfig`, `PlanCacheManager`, and `MetadataLockPlanner`), enable O(1) metadata-only `ALTER TABLE ADD/DROP COLUMN` via `RowCodec v2` `schema_version` evolution, and replace every `ReadAllLiveRows()` call with bounded, cancellable streaming.

**Architecture:** Persist `TableCatalogEntry::schema_history` and `ColumnDef::missing_default_value` in `catalog.proto`, wire all 7 `cf_data` row-decoding sites through shared `TableRowCodec` helpers, and extract pure DDL/ALTER, stats analysis, GUC, plan cache, and MDL subsystems behind narrow non-server interfaces enforced by `scripts/check_layer_deps.py`.

**Tech Stack:** C++20, RocksDB UDT (`cf_data`/`cf_index`/`cf_meta`/`cf_sys`), Protobuf (`catalog.proto`, `PRIVATE` to `rocksql_catalog`), `ankerl::unordered_dense`, GoogleTest, CMake/Ninja (`default`, `asan-ubsan`, `tsan`).

**Spec:** [docs/superpowers/specs/2026-12-06-p7-w2a-session-extraction-ddl-o1-alter-design.md](../specs/2026-12-06-p7-w2a-session-extraction-ddl-o1-alter-design.md)

## Global Constraints

- Code style: logical blank lines separating phases/blocks, thorough file banners and inline comments, **0 compiler/linker warnings** under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Layer isolation: zero `#include "server/..."` and zero PG wire includes in `src/ddl/`; zero `#include "server/..."` and zero `#include "optimizer/..."` in `src/execution/stats/`; keep lower 5 CMake libraries and `<rocksdb/...>` (`2/157 = 1.3%`) / `.pb.h` firewall untouched.
- Commit hygiene: clean subsystem-scoped conventional commits (`refactor(...)`, `feat(...)`, `chore(...)`), never `feat(phase...)`.
- No compatibility shims for legacy JSON or pre-Wave-1b storage; clean Protobuf optional fields only.

## Review Focus

1. **Historical row `missing_default_value` vs. later `ALTER COLUMN SET/DROP DEFAULT`**: Adding a column O(1) with `DEFAULT 10` and later running `ALTER COLUMN c SET DEFAULT 20` or `DROP DEFAULT` must still materialize `10` for pre-existing `v1` rows while new `INSERT`s use `20`/NULL (pinned in Task 4 tests).
2. **Chained multi-version evolution + same-name `DROP` then `ADD` + DB restart**: `v1 -> ADD c2 -> ADD c3 -> DROP c1 -> UPDATE old row -> DROP c2 -> ADD c2 TEXT` must decode cleanly across `SeqScan`, `IndexScan`, `MultiIndexScan`, EPQ `UPDATE`, `INSERT ON CONFLICT`, `FK`, `CREATE INDEX`, and `ANALYZE` both before and after restart (pinned in Task 1 & Task 4 tests).
3. **PK-changing streaming rewrite key-swap collision & low-`work_mem` spill**: `ALTER TABLE` changing PK values where row A's new PK equals row B's old PK (or `DROP COLUMN <pk_col> CASCADE` migrating to `_rowid`) under `work_mem = '64KB'` must neither lose rows nor leak `MemoryManager` bytes or temp spill files (pinned in Task 4 tests).
4. **`schema_version == UINT16_MAX` wrap-around safety**: An O(1) `ADD`/`DROP COLUMN` at `schema_version == 65535` must never wrap to `0`; it must fall back to a full streaming rewrite resetting `schema_version = 1` and clearing `schema_history` (pinned in Task 4 tests).
5. **Mid-rewrite / mid-`TRUNCATE` cooperative cancellation**: Triggering `SessionActivity::RequestCancel()` during a streaming `ALTER TABLE` or `TRUNCATE` must promptly return `57014 QUERY_CANCELED` and roll back `kInternalSp` cleanly with zero leaked rows, indexes, or spill files (pinned in Task 4 tests).

---

### Task 1: Schema Evolution Metadata & Full-Engine `RowCodec v2` Wiring

**Files:**
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_store.cpp`
- Create: `src/catalog/table_row_codec.hpp`
- Modify: `src/execution/tuple_utils.{hpp,cpp}`, `src/execution/operators/seq_scan.cpp`, `src/execution/operators/index_scan.cpp`, `src/execution/operators/multi_index_scan.cpp`, `src/execution/operators/epq_helpers.hpp`, `src/execution/operators/lock_rows.cpp`, `src/execution/operators/insert.cpp`, `src/execution/operators/update.cpp`, `src/execution/operators/delete.cpp`, `src/execution/fk_enforcer.cpp`, `src/server/stats_analyzer.cpp`, `src/server/session_alter_table.cpp`
- Test: `tests/unit/catalog_test.cpp`

**Interfaces:**
- Produces:
  - `ColumnDef::missing_default_value` (`std::optional<Value>`)
  - `struct SchemaVersionEntry { uint16_t schema_version = 1; std::vector<uint32_t> physical_col_ids; };`
  - `TableCatalogEntry::schema_history`, `TableCatalogEntry::RefreshEvolutionLayouts()`, `TableCatalogEntry::FindEvolutionLayout(uint16_t) const noexcept -> const RowVersionLayout*`
  - `DecodeTableRow(const TableCatalogEntry&, std::string_view, std::span<const uint32_t>) -> Result<std::vector<Value>>` and full-row overload in `src/catalog/table_row_codec.hpp`
  - `ForEachTableRowCell(const TableCatalogEntry&, std::string_view, std::span<const LogicalType>, std::span<const uint32_t>, OnCellFn&&, OnDefaultFn&&) -> Status`
  - Updated `DecodeLiveRowToChunk(std::string_view, const TableCatalogEntry&, std::span<const uint32_t>, DataChunk*, size_t)` and `DecodeLiveRowColumnsToChunk(std::string_view, const TableCatalogEntry&, std::span<const ProjectedColumnTarget>, DataChunk*, size_t)`

- [ ] **Step 1: Extend `catalog_types.hpp`, `catalog.proto`, `catalog_codec.cpp`, and `catalog_store.cpp`**
  - Add `missing_default_value` on `ColumnDef` and `SchemaVersionEntry` + `schema_history` + `evolution_layouts` + `RefreshEvolutionLayouts()` / `FindEvolutionLayout(uint16_t)` on `TableCatalogEntry` (explicit `operator==` comparing canonical persistent fields, excluding derived `evolution_layouts`).
  - Persist `has_missing_default` (12) / `missing_default_value` (`StatValuePb`, 13) on `ColumnDefPb` and `repeated SchemaVersionEntryPb schema_history = 17` on `TableCatalogEntryPb` in `catalog.proto` & `catalog_codec.cpp` (calling `entry.RefreshEvolutionLayouts()` on deserialize).
  - Call `RefreshEvolutionLayouts()` in `CatalogStore::CreateTableInTxn` and `CatalogStore::StageTableMutationInTxn` before storing into `TxnWriteBuffer`/snapshot.
- [ ] **Step 2: Create `src/catalog/table_row_codec.hpp` and wire all 7 `cf_data` decoding choke points**
  - Implement `DecodeTableRow` and `ForEachTableRowCell` wrapping `RowCodec::DecodeRowWithEvolution` / `ForEachProjectedCellWithEvolution` with O(1) fast path when `row_ver == table.schema_version`.
  - Update `tuple_utils.{hpp,cpp}` (`on_default` writes via `Vector::SetValue`) and callers in `seq_scan.cpp`, `index_scan.cpp`, `multi_index_scan.cpp`.
  - Update `CheckPostLockRow` (`epq_helpers.hpp`, `lock_rows.cpp`, callers in `insert.cpp`/`update.cpp`/`delete.cpp`), `insert.cpp` ON CONFLICT decode, `fk_enforcer.cpp` (7 sites), `catalog_store.cpp` (`CreateIndexInTxn`), `stats_analyzer.cpp` (`ScanAndSampleTable`), and `session_alter_table.cpp` (`VerifyForeignKeyExists`, `ReadAllLiveRows`).
- [ ] **Step 3: Add unit tests in `tests/unit/catalog_test.cpp`**
  - `TableSchemaHistoryAndMissingDefaultProtoRoundTrip`: round-trip `schema_history` + `missing_default_value` across scalar + `ARRAY`/`STRUCT` types and verify `DecodeTableRow` / `ForEachTableRowCell` decode mixed `v1`/`v2`/`v3` rows accurately (including dropped columns, added missing defaults, and re-added same-name columns with new `col_id`).
- [ ] **Step 4: Build & verify Task 1**
  - Run `cmake --build --preset default -j8` (0 warnings) and `ctest --preset default -R 'StorageCodecTest|CatalogTest|CatalogIndexTest|AlterTruncateCtasFkTest|StatsAnalyzeTest' --output-on-failure -j4` (100% PASS).
- [ ] **Step 5: Commit Task 1**
  - `git commit -m "feat(catalog,execution): persist schema_history and wire RowCodec v2 evolution across all decoders"`

---

### Task 2: Extract `src/execution/stats/` & Lower `DefaultTypeWidthBytes`

**Files:**
- Modify: `src/common/type.hpp`, `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model_logical.cpp`
- Create (move): `src/execution/stats/stats_analyzer.{hpp,cpp}`
- Delete: `src/server/stats_analyzer.{hpp,cpp}`
- Modify: `src/server/session_ddl.cpp`, `src/server/database.cpp`, `tests/unit/phase6_4a_test.cpp`, `CMakeLists.txt`

**Interfaces:**
- Produces:
  - `DefaultTypeWidthBytes(LogicalType) noexcept -> int32_t` in `src/common/type.hpp`
  - `execution/stats/stats_analyzer.hpp`: `ScanAndSampleTable`, `BuildTableStatsFromSample`, and unified `RunTableAnalyzePass(Catalog&, TxnManager&, const TableCatalogEntry&, const AnalyzeRunOptions&) -> Result<TableStats>`

- [ ] **Step 1: Lower `DefaultTypeWidthBytes` into `src/common/type.hpp`**
  - Move the switch body from `optimizer/cost_model_logical.cpp` into `src/common/type.hpp`; keep `CostModel::DefaultTypeWidthBytes` as a 1-line inline forwarder.
- [ ] **Step 2: Move `stats_analyzer.{hpp,cpp}` to `src/execution/stats/` and unify 2-phase ANALYZE**
  - Replace `#include "optimizer/cost_model.hpp"` with `#include "common/type.hpp"`.
  - Add `RunTableAnalyzePass` encapsulating the short `REPEATABLE_READ` `READ_ONLY` snapshot scan -> snapshot release -> `BuildTableStatsFromSample` -> `Catalog::UpdateTableStats` workflow, called by both `Session::ExecuteAnalyze` and `Database::RunAutoAnalyzeInternal`.
  - Update `CMakeLists.txt` and `tests/unit/phase6_4a_test.cpp`.
- [ ] **Step 3: Build & verify Task 2**
  - Run `cmake --build --preset default -j8` (0 warnings) and `ctest --preset default -R 'StatsAnalyzeTest|StatsCostTest|Phase6_4a' --output-on-failure -j4` (100% PASS).
- [ ] **Step 4: Commit Task 2**
  - `git commit -m "refactor(execution): extract stats_analyzer to execution/stats and lower DefaultTypeWidthBytes"`

---

### Task 3: Extract `GucRegistry`/`SessionConfig`, `PlanCacheManager`, and `MetadataLockPlanner`

**Files:**
- Create: `src/server/session_config.{hpp,cpp}`, `src/server/guc_registry.{hpp,cpp}`, `src/server/plan_cache_manager.{hpp,cpp}`, `src/server/metadata_lock_planner.{hpp,cpp}`
- Delete: `src/server/session_guc.cpp`, `src/server/session_plan_cache.cpp`, `src/server/session_mdl.cpp`
- Modify: `src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_store.{hpp,cpp}` (add shared `CollectTransitiveDependentViewsReverseTopo`), `src/server/mdl_extractor.{hpp,cpp}` (delegate or fold into `metadata_lock_planner.{hpp,cpp}` while keeping `mdl_extractor.hpp` compatible for tests), `src/server/session.{hpp,cpp}`, `src/server/session_internal.hpp`, `src/server/session_ddl.cpp`, `src/server/session_alter_table.cpp`, `src/server/session_extended.cpp`, `src/server/session_streaming.cpp`, `CMakeLists.txt`
- Test: `tests/unit/mdl_extractor_test.cpp` (and new unit test coverage for `GucRegistry`/`SessionConfig` & `PlanCacheManager`)

**Interfaces:**
- Produces:
  - `SessionConfig` (`src/server/session_config.hpp`): owns `GucFrame`, `reset_gucs_`, `default_txn_chars_`, txn/savepoint stacks, `OnBegin`/`OnSavepoint`/`OnRollbackToSavepoint`/`OnReleaseSavepoint`/`OnCommit`/`OnRollback`.
  - `GucRegistry` (`src/server/guc_registry.hpp`): stateless singleton descriptor table (`ankerl::unordered_dense::map<std::string_view, const GucDescriptor*>`) for all 37 GUCs with `ExecuteSet`, `ExecuteReset`, `ExecuteShow`.
  - `PlanCacheManager` (`src/server/plan_cache_manager.hpp`): owns `PlanCacheState`, `CachedParseBind`, `CachedGenericPlan`, `PspVariantEntry`, `PreparePlan(...)` using `ankerl::unordered_dense` and zero `Session` dependency.
  - `MetadataLockPlanner` (`src/server/metadata_lock_planner.hpp`): owns `AcquireStatementMdl`, `AcquireMdlTargets`, `AcquirePostBindDmlSequenceMdl`, `ScopedLockOwnerGuard`, unified `ResolveObjectSchema(...)`, and deduplicated `DROP TABLE` sequence locking (zero `parser/parser.hpp` include).
  - `Catalog::CollectTransitiveDependentViewsReverseTopo(std::span<const uint32_t>, std::span<const uint32_t>) const -> std::vector<ViewCatalogEntry>`.

- [ ] **Step 1: Move `CollectTransitiveDependentViewsReverseTopo` to `Catalog` / `CatalogStore`**
  - Remove duplicate helper from `session_mdl.cpp` / `session_internal.hpp`.
- [ ] **Step 2: Implement `SessionConfig` + table-driven `GucRegistry` and delete `session_guc.cpp`**
  - Register all 28 writable GUCs (+ `"time zone"` alias), 2 startup-RO (`55P02`), and 7 internal-RO (`0A000`) in one static descriptor table; preserve `SET LOCAL` outside-txn no-op, multi-arg `search_path`, and `application_name` sync callback.
- [ ] **Step 3: Implement `MetadataLockPlanner` and delete `session_mdl.cpp`**
  - Consolidate `mdl_extractor` + closure acquisition, deduplicate unqualified schema resolution and `DROP TABLE` owned-sequence locking, remove unused `#include "parser/parser.hpp"`, and keep `mdl_extractor.hpp` free functions intact for unit tests.
- [ ] **Step 4: Implement `PlanCacheManager` and delete `session_plan_cache.cpp`**
  - Switch internal maps (`PreparedStatement` map on `Session`, stats-version dedup map) to `ankerl::unordered_dense`; inject `MetadataLockPlanner*` for post-bind sequence MDL.
- [ ] **Step 5: Build & verify Task 3**
  - Run `cmake --build --preset default -j8` (0 warnings) and `ctest --preset default -R 'MdlExtractorTest|TableMdlDeferredDropTest|TransactionalDdlTest|SessionTimeoutsActivityTest|PlanCache|Guc|ExtendedQuery|SequencesDefaultsCheckUniqueTest' --output-on-failure -j4` (100% PASS).
- [ ] **Step 6: Commit Task 3**
  - `git commit -m "refactor(server): extract GucRegistry, SessionConfig, PlanCacheManager, and MetadataLockPlanner"`

---

### Task 4: Extract `src/ddl/`, Implement O(1) `ADD/DROP COLUMN` & Bounded Streaming Rewrites

**Files:**
- Create: `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.{hpp,cpp}`, `src/ddl/alter_table_executor.{hpp,cpp}`, `src/server/session_utility.cpp`
- Delete: `src/server/session_ddl.cpp`, `src/server/session_alter_table.cpp`
- Modify: `src/server/session.{hpp,cpp}`, `src/server/session_internal.hpp`, `CMakeLists.txt`
- Test: `tests/integration/alter_truncate_ctas_fk_test.cpp` (add Wave 2a O(1) evolution, streaming spill, `UINT16_MAX` wrap, and cancellation tests)

**Interfaces:**
- Consumes: `Catalog::CollectTransitiveDependentViewsReverseTopo`, `DecodeTableRow`, `TableCatalogEntry::schema_history`/`RefreshEvolutionLayouts`, `ColumnDef::missing_default_value`, `RunTableAnalyzePass`, `MetadataLockPlanner`.
- Produces:
  - `ddl::DdlContext`, `ddl::DdlResult`, `ddl::ExecuteDdlStatement(const ast::Statement&, const DdlContext&) -> Result<DdlResult>`
  - `ddl::ExecuteAlterTableStatement(const ast::AlterTableStmt&, const DdlContext&) -> Result<DdlResult>`
  - `src/server/session_utility.cpp` (`Session::ExecuteAnalyze`, `Session::ExecuteExplain`, thin `Session::ExecuteDdl` / `ExecuteDdlInTxn` wrappers)

- [ ] **Step 1: Create `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.{hpp,cpp}`, and `src/server/session_utility.cpp`**
  - Move `ExecuteAnalyze` and `ExecuteExplain` plus thin `Session::ExecuteDdl`/`ExecuteDdlInTxn` into `src/server/session_utility.cpp`.
  - Move `ExecuteUnifiedDdlBody` into `src/ddl/ddl_executor.cpp` with zero `#include "server/..."` and zero wire includes; add `CheckCancelled()` every 256 rows in both `TRUNCATE` scan loops.
- [ ] **Step 2: Create `src/ddl/alter_table_executor.{hpp,cpp}` with O(1) `ADD/DROP COLUMN` and bounded streaming**
  - Delete `ReadAllLiveRows()` and `CommitRewrittenTableAndIndexes()` completely.
  - Implement O(1) `HandleAddColumn` (`can_evolve_metadata_only`: `!is_primary_key && identity == NONE && non-volatile default && schema_version < UINT16_MAX`): evaluate `fill_val` once -> set `missing_default_value` -> append `SchemaVersionEntry` -> bump `schema_version` -> O(1) `HasAnyLiveRow` / single-col `CHECK` / FK validation -> index-only streaming backfill if `is_unique` (zero `cf_data` writes).
  - Implement O(1) `HandleDropColumn` (`!in_explicit_pk && schema_version < UINT16_MAX`): append `SchemaVersionEntry` -> bump `schema_version` -> enqueue ONLY dropped-column indexes in `gc_drop` -> decrement `kc.col_idx` on surviving indexes without rebuilding them; fallback to `StreamRewritePkChangingTable` for `in_explicit_pk` and `StreamRewriteNonPkTable` for `UINT16_MAX`.
  - Implement `StreamValidateTableRows` (for `SET NOT NULL`, `ADD CHECK`, `ADD FOREIGN KEY`, multi-col `ADD COLUMN CHECK`, and child-table FK validation during `ALTER COLUMN TYPE`), `StreamRewriteNonPkTable`, `StreamRewritePkChangingTable` (2-stage with `MemoryManager`-tracked RAII `SpillableRowStream` + `HasPendingStatementWrite` `23505` check), and streaming `HandleAddUnique` — all calling `CheckCancelled()` every 256 rows and clearing `schema_history` + `missing_default_value` on full rewrites (wrapping `UINT16_MAX -> 1`).
  - Delete `src/server/session_ddl.cpp` and `src/server/session_alter_table.cpp`; update `CMakeLists.txt`.
- [ ] **Step 3: Add targeted Wave 2a O(1) evolution, streaming spill, and cancellation tests**
  - In `tests/integration/alter_truncate_ctas_fk_test.cpp`:
    1. `O1AddDropColumnZeroDataWritesAndSetDefaultImmunity`: verify O(1) `ADD COLUMN` (NULL, constant, `STABLE` `CURRENT_TIMESTAMP`, composite) and `DROP COLUMN` perform zero `cf_data` rewrites, preserve surviving `index_id`s, and keep historical row values immune to later `SET/DROP DEFAULT`.
    2. `ChainedMultiVersionEvolutionRestartAllDecodersAndMinCompatTs`: verify `v1 -> ADD -> ADD -> DROP -> UPDATE -> DROP -> re-ADD same name` across `SeqScan`, `IndexScan`, `MultiIndexScan`, EPQ `UPDATE`, `INSERT ON CONFLICT`, FK, `CREATE INDEX`, `ANALYZE`, DB restart, and `40001` on older `REPEATABLE READ` snapshot.
    3. `SpilledPkRewriteKeySwapUint16MaxWrapAndCancelRollback`: verify `ADD/DROP PRIMARY KEY` & `ALTER COLUMN pk TYPE` (including key-swap and `DROP COLUMN pk CASCADE`) under `work_mem = '64KB'` (`MemoryManager::CurrentBytes() == 0`, 0 leftover spill files, `23505` duplicate check), `schema_version == UINT16_MAX` wrap to `1`, and `RequestCancel()` mid-`ALTER` / mid-`TRUNCATE` (`57014` + clean rollback).
- [ ] **Step 4: Build & verify Task 4**
  - Run `cmake --build --preset default -j8` (0 warnings) and `ctest --preset default -R 'AlterTruncateCtasFkTest|TransactionalDdlTest|TableMdlDeferredDropTest|CatalogTest|SequencesDefaultsCheckUniqueTest' --output-on-failure -j4` (100% PASS).
- [ ] **Step 5: Commit Task 4**
  - `git commit -m "feat(ddl): extract src/ddl, enable O(1) ADD/DROP COLUMN, and stream all ALTER TABLE rewrites"`

---

### Task 5: Tighten Compile Firewall, Full Sanitizer/E2E Gate, Whole-Branch Review & Doc Sync

**Files:**
- Modify: `scripts/check_layer_deps.py`
- Modify: `docs/superpowers/specs/2026-12-06-p7-w2a-session-extraction-ddl-o1-alter-design.md`, `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`

- [ ] **Step 1: Add Wave 2a compile-firewall rules in `scripts/check_layer_deps.py`**
  - Enforce zero `#include "server/..."` and zero PG wire includes in `src/ddl/`.
  - Enforce zero `#include "server/..."` and zero `#include "optimizer/..."` in `src/execution/stats/`.
- [ ] **Step 2: Run whole-branch adversarial review subagent & fix any real defects**
  - Dispatch fresh `research` reviewer across `bb3a024..HEAD`; triage and fix every Critical/Important finding cleanly.
- [ ] **Step 3: Run ALL verification gates fresh after the final code edit**
  - `python3 scripts/check_layer_deps.py` (PASS)
  - `cmake --build --preset default / asan-ubsan / tsan` (0 warnings)
  - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS)
  - `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  - `ctest --preset asan-ubsan` on storage, txn, catalog, DDL, ALTER, MDL, Stats, GUC, PlanCache, and Phase 6 suites (100% PASS, 0 errors)
  - `ctest --preset tsan` on concurrency, DDL, MDL, GC, SSI, and Auto-Analyze suites (100% PASS, 0 races)
- [ ] **Step 4: Sync spec (`Status: Completed` + Verification Summary) and roadmap ledger; commit**
  - `git commit -m "docs: mark Wave 2a completed in HTAP roadmap ledger and spec"`
