# Phase 2.2b: `ALTER TABLE`, `TRUNCATE`, `CREATE TABLE AS`, and `FOREIGN KEY` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL-compatible `ALTER TABLE` (table/column rename, add/drop/retype column, set/drop default & not-null, add/drop PK/UNIQUE/CHECK/FK constraints), `TRUNCATE` (`RESTART/CONTINUE IDENTITY`, `RESTRICT/CASCADE`), `CREATE TABLE AS` (`WITH [NO] DATA`, `IF NOT EXISTS`), `FOREIGN KEY` (`REFERENCES` with `MATCH SIMPLE`, all 5 `ON DELETE/UPDATE` referential actions, Snapshot-Isolation write-skew protection, and `DROP TABLE/INDEX ... RESTRICT|CASCADE`), and live `pg_catalog.pg_constraint` (`contype = 'f'`) + `pg_get_constraintdef`.

**Architecture:** We deliver Phase 2.2b in 7 compilable, TDD-verified tasks: (1) SQLSTATEs, `Catalog` FK/column-id/PK-name/`min_compatible_read_ts` metadata, backward-compatible `cf_meta` JSON codec, and transactional overlay mutation primitives; (2) Parser & AST extensions plus generalized deadlock-free `AcquireClosureMdl` (`TABLE < INDEX < SEQUENCE`); (3) `CREATE TABLE ... REFERENCES`, `DROP TABLE / DROP INDEX [RESTRICT|CASCADE]`, `TRUNCATE`, and `CREATE TABLE AS` through the unified transactional path; (4) full `ALTER TABLE` execution engine in a dedicated `session_alter_table.cpp` TU plus `CheckTableSnapshotCompatible` snapshot guards; (5) `Transaction` statement-aware/latest-committed lookup helpers and the dedicated `FkEnforcer` runtime engine hooked into `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete`; (6) live `pg_catalog` (`pg_constraint` `contype='f'`, `EffectivePkName`, `pg_get_constraintdef`); (7) live `psycopg3` wire E2E tests and full-suite verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), RocksDB (`cf_meta` / `cf_data`), `libpg-query` Protobuf, `nlohmann::json`, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-30-p2-2b-alter-truncate-ctas-fk-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-30-p2-2b-alter-truncate-ctas-fk-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Preserve backward compatibility for existing `cf_meta` table JSON payloads (`next_col_id`, `next_fk_id`, `min_compatible_read_ts`, `pk_constraint_name`, `foreign_keys` all default cleanly when absent).
- Preserve zero runtime overhead on DML for tables with neither outgoing nor incoming foreign keys, and preserve Halloween-safe `stmt_write_set_` isolation on all normal query scans.
- Preserve strict lock hierarchy (`LockManager::State::mu` leaf outside `Catalog`; `cache_mu_ -> [Active Leader Role] -> meta_seq_persist_mu_`; `cache_mu_ -> seq_mu_`) and canonical MDL order (`TABLE < INDEX < SEQUENCE`).
- Unified transactional DDL execution path: standalone `ALTER TABLE`, `TRUNCATE`, `CTAS`, and `DROP ... CASCADE` wrap themselves in an implicit `Transaction` rather than duplicating standalone DDL engines.
- 100% pass across all unit, integration, `sqllogictest`, and wire E2E suites.

## Review Focus

1. **Cross-type FK lossy casts & `ON UPDATE CASCADE` overflow**: `FLOAT8(1.5)` must NOT match `INT4(2)` and non-midnight `TIMESTAMP` must NOT match `DATE` (verify round-trip equality in `CommonSuperType`); `ON UPDATE CASCADE` of an `INT8` value outside `INT4` range into an `INT4` child column must fail with `22003` (pinned in Task 5).
2. **Snapshot Isolation FK write-skew & post-snapshot `ALTER`/`TRUNCATE` under `REPEATABLE READ`**: Concurrent `RR` parent `DELETE` after a post-snapshot child `INSERT` commits must raise `40001` (never leave an orphan row); `RR` `ALTER TABLE` / `TRUNCATE` observing `commit_ts > read_ts()` must fail `40001`; older `RR` snapshots scanning a row-rewritten table (`read_ts < min_compatible_read_ts`) must fail `40001` (pinned in Task 3, Task 4 & Task 5).
3. **Self-referencing multi-row DML & parent PK key-shift cascades**: `INSERT INTO emp VALUES (2, 1), (1, NULL)` must succeed via end-of-statement FK verification; `UPDATE parent SET id = id + 1` with `ON UPDATE CASCADE` must update each child once (not double-cascading `1->2->3`), while `RESTRICT` rejects immediately and `NO ACTION` allows surviving key `2` (pinned in Task 5).
4. **Keyless (`_rowid`) table evolution, PK add/drop round-trips & `RENAME TABLE` PK preservation**: `ADD/DROP COLUMN` on keyless tables must keep hidden `_rowid` as the last column; `ADD PRIMARY KEY` -> `DROP CONSTRAINT` -> `ADD PRIMARY KEY` must migrate PK keys and rebuild secondary indexes cleanly; `ALTER TABLE t RENAME TO t2` must freeze and preserve `t_pkey` (pinned in Task 4 & Task 6).
5. **Multi-action `ALTER TABLE` & `CTAS` mid-statement rollback inside explicit transactions**: `BEGIN; INSERT ...; ALTER TABLE t ADD COLUMN x INT DEFAULT 5, ADD CHECK (x > 10);` and `BEGIN; CREATE TABLE t2 AS SELECT 1/0;` must roll back all partial catalog, sequence, index, and row writes cleanly (pinned in Task 3 & Task 4).

---

### Task 1: SQLSTATEs, Catalog FK / Column-ID / PK-Name / `min_compatible_read_ts` Metadata, JSON Persistence & Transactional Overlay Primitives

**Files:**
- Modify: `src/common/status.hpp`
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/catalog_internal.hpp`
- Modify: `src/catalog/catalog_codec.cpp`
- Modify: `src/catalog/catalog.hpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/catalog/catalog_sequence.cpp`
- Modify: `src/catalog/catalog_txn_overlay.cpp`
- Modify: `src/txn/txn_manager.cpp` (stamp `min_compatible_read_ts` alongside `created_commit_ts` in `ExecuteBarrierDdlCommit`)
- Modify: `src/binder/bind_expr.cpp` (`ResolveRegclassLiteral` uses `EffectivePkName()`)
- Modify: `CMakeLists.txt` (register `tests/unit/p2_2b_catalog_fk_overlay_test.cpp`)
- Create: `tests/unit/p2_2b_catalog_fk_overlay_test.cpp`

**Interfaces:**
- Produces:
  - `SqlState::{DUPLICATE_COLUMN, INVALID_FOREIGN_KEY, INVALID_TABLE_DEFINITION, FOREIGN_KEY_VIOLATION, STATEMENT_TOO_COMPLEX}`
  - `ForeignKeyAction`, `ForeignKeyConstraintDef`, `CreateTableForeignKeySpec`, `TableOverlayMutationFlags`
  - `TableCatalogEntry::{next_col_id, next_fk_id, min_compatible_read_ts, pk_constraint_name, foreign_keys, FindColumnIndexById, EffectivePkName}`
  - `Catalog::{ListReferencingForeignKeys, HasCoveringUniqueKey, StageTableMutationInTxn, AllocateIndexIdInTxn, AllocateRowIdInTxn, DropOwnedSequenceInTxn, ClearTableStatsInTxn, HasPostSnapshotCommittedWrites}`
  - `CatalogCommitPlan::{rewritten_table_ids, tables_to_stamp}` & `Catalog::BuildTableMetaJsonForCommit(...)`

- [ ] **Step 1: Register `tests/unit/p2_2b_catalog_fk_overlay_test.cpp` in `CMakeLists.txt` and write failing unit tests**
  - Test `SerializeTableJson` / `DeserializeTableJson` round-trip for `next_col_id`, `next_fk_id`, `min_compatible_read_ts`, `pk_constraint_name`, and `foreign_keys` (all 5 `ForeignKeyAction` values), plus legacy Phase 2.2a JSON backward compatibility and invalid FK JSON rejection.
  - Test `EffectivePkName()` (default `table_name + "_pkey"` vs explicit/frozen `pk_constraint_name`) and `FindColumnIndexById()`.
  - Test `StageTableMutationInTxn` inside `TxnCatalogOverlay`: table rename (name-index tombstone + new name lookup + `42P07` commit-time collision detection against tables/PKs/indexes/sequences), `row_layout_rewritten` stamping `min_compatible_read_ts = commit_ts` on `TxnManager::Commit`, index replacement (fresh `index_id` + `deferred_drop_ranges` for committed index + `dropped_index_keys` for uncommitted index), savepoint rollback restoring pre-mutation table/name/index state, `ListReferencingForeignKeys`, `HasCoveringUniqueKey`, and `HasPostSnapshotCommittedWrites`.
- [ ] **Step 2: Build `rocksql_unit_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_unit_tests -j` (fails on missing symbols).
- [ ] **Step 3: Implement SQLSTATEs, catalog types, JSON codec, overlay primitives, and `TxnManager` commit-time stamping**
  - Add the 5 SQLSTATE enum entries and `SqlStateCode()` mappings in `status.hpp`.
  - Add `ForeignKeyAction`, `ForeignKeyConstraintDef`, `CreateTableForeignKeySpec`, `TableOverlayMutationFlags`, and new `TableCatalogEntry` fields/helpers in `catalog_types.hpp`.
  - Update `catalog_codec.cpp` to serialize/deserialize new fields backward-compatibly with structural validation.
  - Update `RelationNameExistsLocked`, `PrepareTxnOverlayCommit`, `ResolveRegclassLiteral`, and `CreateTable[InTxn]` PK checks to use `EffectivePkName()`.
  - Implement `StageTableMutationInTxn`, `ListReferencingForeignKeys`, `HasCoveringUniqueKey`, `AllocateIndexIdInTxn`, `DropOwnedSequenceInTxn`, `ClearTableStatsInTxn`, `HasPostSnapshotCommittedWrites`, and `CatalogCommitPlan::rewritten_table_ids` + `tables_to_stamp` in `catalog_txn_overlay.cpp` and `txn_manager.cpp`.
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_unit_tests '--gtest_filter=P22bCatalogFkOverlayTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/unit/p2_2b_catalog_fk_overlay_test.cpp
  git commit -m "feat(catalog): add FK metadata, PK names, min_compatible_read_ts, and transactional alter overlay primitives"
  ```

---

### Task 2: Parser, AST (`ALTER TABLE`, `TRUNCATE`, `CTAS`, `FOREIGN KEY`, Multi-Table `DROP`) & Deadlock-Free Closure MDL

**Files:**
- Modify: `src/parser/ast.hpp`
- Modify: `src/parser/parse_stmt.cpp`
- Modify: `src/server/mdl_extractor.hpp`
- Modify: `src/server/mdl_extractor.cpp`
- Modify: `src/server/session.hpp`
- Modify: `src/server/session_ddl.cpp`
- Modify: `tests/unit/parser_test.cpp`
- Modify: `tests/unit/mdl_extractor_test.cpp`

**Interfaces:**
- Consumes: `ForeignKeyAction`, `Catalog::ListReferencingForeignKeys`, `Catalog::ListOwnedSequences` from Task 1.
- Produces:
  - `ast::StmtKind::{ALTER_TABLE, TRUNCATE, CREATE_TABLE_AS}`
  - `ast::ForeignKeySpec`, `ast::AlterTableActionKind`, `ast::AlterTableAction`, `ast::AlterTableStmt`, `ast::TruncateStmt`, `ast::CreateTableAsStmt`
  - Extended `ast::CreateTableStmt` (`pk_constraint_name`, `foreign_keys`), `ast::ColumnSpec` (`pk_constraint_name`, `foreign_keys`), `ast::DropTableStmt` (`targets`, `cascade`), `ast::DropIndexStmt` (`cascade`)
  - `Session::AcquireClosureMdl(...)` replacing per-statement ad-hoc retry loops across `DROP TABLE`, `DROP INDEX`, `ALTER TABLE`, `TRUNCATE`, and FK-participating DML

- [ ] **Step 1: Add failing unit tests in `tests/unit/parser_test.cpp` and `tests/unit/mdl_extractor_test.cpp`**
  - Parser tests:
    - Column-level and table-level `REFERENCES` / `FOREIGN KEY (...) REFERENCES [schema.]parent[(cols)] [ON DELETE ...] [ON UPDATE ...]` (all 5 actions, `MATCH SIMPLE`), plus `0A000` rejection of `MATCH FULL`, `MATCH PARTIAL`, `DEFERRABLE`, `NOT VALID`.
    - `CREATE TABLE ... CONSTRAINT my_pk PRIMARY KEY (...)` (both inline and table-level).
    - All `ALTER TABLE` actions: `RENAME TO`, `RENAME [COLUMN] ... TO`, `ADD [COLUMN] [IF NOT EXISTS]` (with `DEFAULT`/`NOT NULL`/`UNIQUE`/`CHECK`/`REFERENCES`/`SERIAL`/`IDENTITY`), `DROP [COLUMN] [IF EXISTS] [RESTRICT|CASCADE]`, `ALTER [COLUMN] SET/DROP DEFAULT`, `SET/DROP NOT NULL`, `[SET DATA] TYPE ... [USING ...]`, `ADD [CONSTRAINT] PRIMARY KEY / UNIQUE / CHECK / FOREIGN KEY`, `DROP CONSTRAINT [IF EXISTS] ... [RESTRICT|CASCADE]`, multi-action comma-separated `ALTER TABLE`, and `0A000` for unsupported `AlterTableType`.
    - `TRUNCATE [TABLE] t1, t2 [RESTART|CONTINUE IDENTITY] [RESTRICT|CASCADE]`.
    - `CREATE TABLE [IF NOT EXISTS] t [(c1, c2)] AS SELECT ... [WITH [NO] DATA]` and `0A000` for `CREATE MATERIALIZED VIEW`.
    - Multi-table `DROP TABLE [IF EXISTS] t1, t2 [RESTRICT|CASCADE]` and `DROP INDEX [IF EXISTS] idx [RESTRICT|CASCADE]`.
  - MDL extractor tests:
    - `CREATE TABLE child (... REFERENCES parent)` emits `EXCLUSIVE` on both `child` and `parent` in canonical order (`TABLE < INDEX < SEQUENCE`).
    - `ALTER TABLE child ADD FOREIGN KEY ... REFERENCES parent` emits `EXCLUSIVE` on both `child` and `parent`; `ALTER TABLE a RENAME TO b` emits `EXCLUSIVE` on both `a` and `b`.
    - `TRUNCATE` and `CREATE TABLE AS` emit expected `EXCLUSIVE`/`SHARE` targets sorted canonically.
    - Multi-table `DROP TABLE` and `DROP INDEX ... CASCADE` targets.
- [ ] **Step 2: Build `rocksql_unit_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_unit_tests -j`
- [ ] **Step 3: Implement Parser AST nodes, `libpg_query` translators, `MdlExtractor` cases, and `Session::AcquireClosureMdl`**
  - Add AST structs in `ast.hpp` and parse `AlterTableStmt`, `RenameStmt`, `TruncateStmt`, `CreateTableAsStmt`, `CONSTR_FOREIGN`, named `CONSTR_PRIMARY`, and `DropBehavior` in `parse_stmt.cpp`.
  - Update `mdl_extractor.cpp` for all new statements and parent `EXCLUSIVE` MDL on `CREATE TABLE ... REFERENCES` / `ALTER TABLE ... ADD FOREIGN KEY`.
  - Implement `Session::AcquireClosureMdl` in `session_ddl.cpp` with bounded 8-attempt peek-sort-lock-verify loop covering transitive FK parents/children and owned sequences for `ALTER TABLE`, `DROP TABLE`, `DROP INDEX`, `TRUNCATE`, and `INSERT/UPDATE/DELETE`.
  - Update existing callers of `DropTableStmt` (`binder.cpp`, `session_ddl.cpp`, `mdl_extractor.cpp`) to read `targets` (preserving single-table call sites cleanly).
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_unit_tests '--gtest_filter=ParserTest.*:MdlExtractorTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add src/ tests/unit/parser_test.cpp tests/unit/mdl_extractor_test.cpp
  git commit -m "feat(parser,mdl): parse ALTER TABLE, TRUNCATE, CTAS, FOREIGN KEY, and add closure MDL"
  ```

---

### Task 3: `CREATE TABLE ... REFERENCES`, `DROP TABLE / DROP INDEX [RESTRICT | CASCADE]`, `TRUNCATE`, and `CREATE TABLE AS`

**Files:**
- Modify: `src/binder/bound_stmt.hpp`
- Modify: `src/binder/binder.hpp`
- Modify: `src/binder/binder.cpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/catalog/catalog_sequence.cpp`
- Modify: `src/catalog/catalog_txn_overlay.cpp`
- Modify: `src/server/session.hpp`
- Modify: `src/server/session.cpp`
- Modify: `src/server/session_ddl.cpp`
- Modify: `CMakeLists.txt` (register `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`)
- Create: `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`

**Interfaces:**
- Consumes: `Catalog` overlay primitives & `HasPostSnapshotCommittedWrites` from Task 1; AST & `AcquireClosureMdl` from Task 2.
- Produces:
  - `BoundTruncateStmt`, `BoundCreateTableAsStmt`, extended `BoundCreateTableStmt` / `BoundDropTableStmt` / `BoundDropIndexStmt`
  - Shared FK validation helper `Binder::ValidateAndBuildForeignKeySpec(...)` (reused by `ALTER TABLE ADD FOREIGN KEY` in Task 4)
  - `Session::ExecuteTruncate`, `Session::ExecuteCreateTableAs`, updated `Session::ExecuteDropTable` & `Session::ExecuteDropIndex` (with `RESTRICT` / `CASCADE` FK dependency handling)

- [ ] **Step 1: Register `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp` in `CMakeLists.txt` and write failing integration tests** *(Review Focus #2, #5)*
  - `CREATE TABLE` with inline/table-level/composite/self-referencing `FOREIGN KEY`, named `PRIMARY KEY`, parent-omitted PK defaulting, `42830` when parent columns are not PK/UNIQUE, `42804` on incompatible types, `42710` on duplicate constraint names across PK/UNIQUE/CHECK/FK.
  - `DROP TABLE [IF EXISTS] t1, t2 [RESTRICT | CASCADE]`: `RESTRICT` fails `2BP01` if referenced by surviving child; `DROP TABLE parent, child` together succeeds; `DROP TABLE parent CASCADE` strips FK from child without dropping child; transactional rollback restores both parent and child FK.
  - `DROP INDEX [IF EXISTS] idx [RESTRICT | CASCADE]`: standalone unique index referenced by FK fails `2BP01` under `RESTRICT` and strips child FK under `CASCADE`; constraint-backed unique index fails `2BP01` under both `RESTRICT` and `CASCADE`.
  - `TRUNCATE`: single/multi-table, `RESTART IDENTITY` vs `CONTINUE IDENTITY` (including transactional rollback of `RESTART IDENTITY`), `RESTRICT` fails `0A000` on referenced parent, `CASCADE` clears parent + transitive children, `BEGIN; TRUNCATE t; ROLLBACK;` restores rows, MVCC older active snapshot still reads pre-truncate rows, and `REPEATABLE READ` `TRUNCATE` seeing post-snapshot committed write fails `40001`.
  - `CREATE TABLE AS`: type inference, `SELECT NULL AS x` -> `TEXT`, explicit column aliases (fewer allowed, more rejected `42601`, duplicates `42701`), `IF NOT EXISTS` skips query execution cleanly (`SELECT 0`), `WITH NO DATA` creates empty table (`SELECT 0`), command tag `SELECT <n>`, and mid-query error (`SELECT 1/0`) inside standalone & `BEGIN` rolls back created table cleanly.
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_integration_tests -j`
- [ ] **Step 3: Implement Binder validation, `CreateTable` FK/PK-name persistence, `DROP TABLE/INDEX` `CASCADE`/`RESTRICT`, `TRUNCATE`, and `CREATE TABLE AS`**
  - Implement `Binder::ValidateAndBuildForeignKeySpec` enforcing parent existence (`42P01`), column existence (`42703`), parent PK/UNIQUE coverage (`42830`), arity (`42830`), `CommonSuperType != INVALID` (`42804`), unified constraint auto-naming (`<table>_<cols>_fkey`), and self-FK handling during `CREATE TABLE`.
  - Update `PrepareCreateTableExtrasLocked` / `CreateTable[InTxn]` to persist `pk_constraint_name` and `foreign_keys`.
  - Update `DropTable` / `DropTableInTxn` and `DropIndex` / `DropIndexInTxn` to enforce FK `RESTRICT` (`2BP01`) and `CASCADE` child-FK stripping via unified transactional overlay.
  - Implement `Session::ExecuteTruncate` (FK closure, `RR`/`SERIALIZABLE` post-snapshot `40001` guard, row + index MVCC tombstones, `ClearTableStatsInTxn`, transactional `AlterSequenceInTxn(has_restart=true)` for owned sequences) and `Session::ExecuteCreateTableAs` (infer schema, create in overlay, pipe `SELECT` into `PhysicalInsert`, internal savepoint rollback on error).
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_integration_tests '--gtest_filter=P22bAlterTruncateCtasFkTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp
  git commit -m "feat(ddl): implement CREATE TABLE FK metadata, DROP CASCADE, TRUNCATE, and CREATE TABLE AS"
  ```

---

### Task 4: `ALTER TABLE` Full Execution Engine & `min_compatible_read_ts` Snapshot Compatibility Guard

**Files:**
- Create: `src/server/session_alter_table.cpp`
- Modify: `CMakeLists.txt` (add `src/server/session_alter_table.cpp`)
- Modify: `src/server/session.hpp`
- Modify: `src/server/session.cpp` (dispatch `ALTER_TABLE`)
- Modify: `src/server/session_ddl.cpp` (`AnalyzeSingleTable` snapshot compatibility check)
- Modify: `src/execution/scan_operators.hpp` / `src/execution/operators/seq_scan.cpp` / `src/execution/operators/index_scan.cpp` / `src/execution/operators/lock_rows.cpp` / `src/execution/operators/insert.cpp` / `src/execution/operators/update.cpp` / `src/execution/operators/delete.cpp` (call `CheckTableSnapshotCompatible(*table_, *txn_)`)
- Modify: `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`

**Interfaces:**
- Consumes: `Catalog` overlay primitives & `HasPostSnapshotCommittedWrites` from Task 1; `ast::AlterTableStmt` & `AcquireClosureMdl` from Task 2; `Binder::ValidateAndBuildForeignKeySpec` from Task 3.
- Produces:
  - `CheckTableSnapshotCompatible(const TableCatalogEntry& table, const Transaction& txn)`
  - `Session::ExecuteAlterTable(const ast::AlterTableStmt& stmt)` handling all 9 action categories atomically (standalone & transactional, with internal savepoint rollback on mid-statement error)

- [ ] **Step 1: Add failing `ALTER TABLE` integration tests in `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`** *(Review Focus #2, #4, #5)*
  - `RENAME TABLE` (preserves PK name `t_pkey`, rejects collision `42P07`, existing child FKs & owned sequences keep working) & `RENAME COLUMN` (rewrites `CHECK` `expr_sql` cleanly, rejects duplicate `42701` / missing `42703` / `_rowid`).
  - `SET DEFAULT` / `DROP DEFAULT` (rejects `IDENTITY` `42601`) and `SET NOT NULL` (fails `23502` if NULL exists; succeeds otherwise) / `DROP NOT NULL` (rejects PK `42P16` & `IDENTITY` `42601`).
  - `ADD COLUMN [IF NOT EXISTS]` on both keyed and keyless (`_rowid`) tables (with constant `DEFAULT`, volatile `SERIAL`/`IDENTITY`, `NOT NULL`, `CHECK`, `UNIQUE`, `REFERENCES`, verifying hidden `_rowid` remains trailing and existing rows populate properly).
  - `DROP COLUMN [IF EXISTS] [RESTRICT|CASCADE]` (rejects last user column `42P16`, `RESTRICT` rejects PK/index/CHECK/FK dependencies `2BP01`, `CASCADE` drops dependent indexes/CHECKs/child FKs/PK -> `_rowid` conversion, cascades owned `SERIAL`/`IDENTITY` sequence).
  - `ALTER COLUMN TYPE [USING <expr>]` (implicit cast, `USING` expression, `IDENTITY` `INT4 <-> INT8` sequence type sync, index & PK rebuild with fresh `index_id`s, `DEFAULT`/`CHECK`/FK revalidation & `USING` child-orphan detection `23503`).
  - `ADD CONSTRAINT` (`CHECK`, `UNIQUE`, `PRIMARY KEY` migrating `_rowid` -> explicit PK & rebuilding secondary indexes, `FOREIGN KEY` validating existing rows `23503`) and `DROP CONSTRAINT [IF EXISTS] [RESTRICT|CASCADE]` (including `DROP PRIMARY KEY` -> `_rowid` -> re-`ADD PRIMARY KEY` round-trip, keeping former PK columns `NOT NULL`).
  - Multi-action `ALTER TABLE` mid-statement error rollback inside `BEGIN ... COMMIT` + `SAVEPOINT`, `REPEATABLE READ` post-snapshot write `40001` guard, concurrent older `REPEATABLE READ` snapshot hitting `min_compatible_read_ts` -> `40001` (never `RowCodec` `INTERNAL_ERROR`), and RocksDB reopen persistence.
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_integration_tests -j`
- [ ] **Step 3: Implement `CheckTableSnapshotCompatible` and `src/server/session_alter_table.cpp`**
  - Add `CheckTableSnapshotCompatible` and invoke it across `PhysicalSeqScan`, `PhysicalIndexScan`, `PhysicalLockRows`, `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, and `AnalyzeSingleTable`.
  - Implement `Session::ExecuteAlterTable` in `src/server/session_alter_table.cpp` with internal statement savepoint, per-action `CommitStatement()` for chained actions, `RR`/`SERIALIZABLE` `HasPostSnapshotCommittedWrites` `40001` guard, AST column-rename rewriter for `CHECK` constraints, row-rewrite + PK-migration + fresh-`index_id` rebuild helpers, and `StageTableMutationInTxn` overlay staging.
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_integration_tests '--gtest_filter=P22bAlterTruncateCtasFkTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp
  git commit -m "feat(ddl): implement ALTER TABLE execution engine and min_compatible_read_ts snapshot guard"
  ```

---

### Task 5: `FOREIGN KEY` Runtime Enforcement Engine (`FkEnforcer`), Statement/Latest Lookups & DML Hooks

**Files:**
- Modify: `src/txn/txn_write_buffer.hpp`
- Modify: `src/txn/txn_write_buffer.cpp`
- Modify: `src/txn/txn.hpp`
- Modify: `src/txn/txn.cpp`
- Create: `src/execution/fk_enforcer.hpp`
- Create: `src/execution/fk_enforcer.cpp`
- Modify: `CMakeLists.txt` (add `src/execution/fk_enforcer.cpp`)
- Modify: `src/execution/dml_operators.hpp`
- Modify: `src/execution/operators/insert.cpp`
- Modify: `src/execution/operators/update.cpp`
- Modify: `src/execution/operators/delete.cpp`
- Modify: `src/planner/physical_planner.cpp` (pass `Catalog*` to `PhysicalUpdate`/`PhysicalDelete` so `FkEnforcer` initializes lazily only when FKs exist)
- Modify: `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`

**Interfaces:**
- Consumes: `ForeignKeyConstraintDef`, `Catalog::ListReferencingForeignKeys`, `Catalog::GetTableById` from Task 1; `AcquireClosureMdl` from Task 2; `CheckTableSnapshotCompatible` from Task 4.
- Produces:
  - `Transaction::GetIncludingStatement(std::string_view logical_key)`
  - `Transaction::ScanPrefixIncludingLatest(std::string_view prefix)` (merging RocksDB latest committed + `committed_` + `stmt_write_set_`, surfacing `commit_ts > read_ts_` flag)
  - `TryConvertForFkLookup(const Value& val, LogicalType target_type) -> std::optional<Value>`
  - `FkEnforcer` class (`RecordChildRow`, `RecordParentDelete`, `RecordParentUpdate`, `FinalizeAndVerify()`)

- [ ] **Step 1: Add failing `FOREIGN KEY` runtime & concurrency integration tests in `tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`** *(Review Focus #1, #2, #3)*
  - Child `INSERT` / `UPDATE` / `INSERT ... ON CONFLICT DO UPDATE`: valid parent passes, missing parent fails `23503`, `MATCH SIMPLE` partial/all `NULL` passes, unchanged FK column on `UPDATE` skips check.
  - Cross-type lossless check: `INT4 <-> INT8` exact match passes; `FLOAT8(1.5)` referencing `INT4(2)` fails `23503`; `FLOAT8(2.0)` referencing `INT4(2)` passes; non-midnight `TIMESTAMP` referencing `DATE` fails `23503`; midnight `TIMESTAMP` passes; `ON UPDATE CASCADE` overflowing `INT8 -> INT4` fails `22003`.
  - Parent `DELETE` & `UPDATE` (modifying referenced key) across all 5 actions: `NO ACTION`, `RESTRICT`, `CASCADE` (including multi-hop grandchild cascade & verifying `rows_affected` / `RETURNING` only reflect parent rows), `SET NULL` (including `23502` on `NOT NULL` child column and `23514` on child `CHECK`), `SET DEFAULT` (evaluating column default expression, checking `NOT NULL`/`CHECK`/`UNIQUE`/child's own FK `23503`).
  - Self-referencing & cyclic FKs: multi-row `INSERT INTO emp VALUES (2, 1), (1, NULL)` succeeds; `UPDATE parent SET id = id + 1` with `ON UPDATE CASCADE` shifts children once (`1->2`, `2->3`), `NO ACTION` allows surviving key `2`, `RESTRICT` rejects `23503`; cyclic `A <-> B` `ON DELETE CASCADE` terminates cleanly; deep runaway cascade hits `54001`.
  - Concurrency / Snapshot Isolation write-skew tests: concurrent parent `DELETE` vs child `INSERT` under both `READ COMMITTED` and `REPEATABLE READ` (parent `SHARE` lock blocks race; post-snapshot committed child causes `RR` parent delete to raise `40001` — zero orphans in all interleavings!).
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_integration_tests -j`
- [ ] **Step 3: Implement `Transaction` FK read helpers, `FkEnforcer`, and DML sink hooks**
  - Add `GetIncludingStatement` and `ScanPrefixIncludingLatest` in `txn_write_buffer.*` and `txn.*` (strictly keeping normal `Get`/`ScanPrefix` Halloween-safe).
  - Implement `src/execution/fk_enforcer.hpp` and `src/execution/fk_enforcer.cpp`: `TryConvertForFkLookup`, parent lookup (PK / UNIQUE index / fallback + `RowLockMode::SHARE` + post-lock verify), child lookup (leading-prefix index scan / fallback + `RR` post-snapshot `40001`), `RESTRICT` / `CASCADE` / `SET NULL` / `SET DEFAULT` / `NO ACTION` execution, cascaded index & constraint enforcement, cycle dedup, and `kMaxFkCascadeDepth = 64` (`54001`).
  - Wire `FkEnforcer` lazily into `PhysicalInsert` (including `ON CONFLICT DO UPDATE`), `PhysicalUpdate` (fast & slow paths), and `PhysicalDelete` (post-EPQ), executing `FinalizeAndVerify()` in `Finalize()` strictly before marking `returning_state_` finalized.
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_integration_tests '--gtest_filter=P22bAlterTruncateCtasFkTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp
  git commit -m "feat(fk): implement FkEnforcer runtime referential integrity, cascades, and SI write-skew protection"
  ```

---

### Task 6: Live `pg_catalog` (`pg_constraint` `contype = 'f'`, `EffectivePkName` & `pg_get_constraintdef`)

**Files:**
- Modify: `src/catalog/pg_catalog_virtual.hpp` (`PgFkConstraintOid` at `5 << 40`)
- Modify: `src/catalog/pg_catalog/live_tables.cpp` (`pg_class`, `pg_index`, `pg_constraint` with `contype = 'f'` and `EffectivePkName()`)
- Modify: `src/catalog/pg_catalog/pg_formatters.cpp` (`FormatPgIndexDef` & `FormatPgConstraintDef` for PK `EffectivePkName()` and FK `FOREIGN KEY (...) REFERENCES ...`)
- Modify: `tests/integration/m4_pg_catalog_test.cpp`

**Interfaces:**
- Consumes: `ForeignKeyConstraintDef`, `EffectivePkName()`, `FindColumnIndexById()` from Task 1.
- Produces:
  - `PgFkConstraintOid(uint32_t table_id, uint32_t fk_id)`
  - Live `pg_constraint` `contype = 'f'` rows (`confrelid`, `confupdtype`, `confdeltype`, `confmatchtype = 's'`, `conindid`, `conkey`, `confkey`) and `pg_get_constraintdef` FK formatting

- [ ] **Step 1: Add failing `pg_catalog` integration tests in `tests/integration/m4_pg_catalog_test.cpp`** *(Review Focus #4)*
  - Verify `PgFkConstraintOid` is disjoint from `PgAttrdefOid` / `PgPkConstraintOid` / `PgUniqueConstraintOid` / `PgCheckConstraintOid`.
  - Verify `pg_constraint` exposes `contype = 'f'` with exact `conrelid`, `confrelid`, `conindid`, `confupdtype`, `confdeltype`, `confmatchtype = 's'`, `conkey`, `confkey` across `NO ACTION`/`RESTRICT`/`CASCADE`/`SET NULL`/`SET DEFAULT` and composite keys.
  - Verify `pg_get_constraintdef(oid)` returns `FOREIGN KEY (...) REFERENCES public.parent(...)` (omitting `NO ACTION`, emitting `ON UPDATE ...` / `ON DELETE ...`, quoting special identifiers).
  - Verify custom `CREATE TABLE ... CONSTRAINT my_pk PRIMARY KEY` and `ALTER TABLE t RENAME TO t2` preserve the exact PK name in `pg_class`, `pg_constraint`, `pg_get_indexdef`, and `pg_get_constraintdef`.
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_integration_tests -j`
- [ ] **Step 3: Implement `PgFkConstraintOid`, `live_tables.cpp`, and `pg_formatters.cpp` updates**
  - Add `PgFkConstraintOid` in `pg_catalog_virtual.hpp`.
  - Update `live_tables.cpp` (`pg_class`, `pg_constraint`) to use `EffectivePkName()` and emit `contype = 'f'` rows with matching parent `conindid` (`PgPkIndexOid` or `PgIndexOid`).
  - Update `pg_formatters.cpp` (`FormatPgIndexDef` & `FormatPgConstraintDef`) to use `EffectivePkName()` and format FK definitions cleanly.
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_integration_tests '--gtest_filter=M4PgCatalogTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add src/catalog/pg_catalog_virtual.hpp src/catalog/pg_catalog/ tests/integration/m4_pg_catalog_test.cpp
  git commit -m "feat(pg_catalog): expose foreign keys in pg_constraint, EffectivePkName, and FK pg_get_constraintdef"
  ```

---

### Task 7: Live PG Wire E2E Tests & Full-Suite Verification

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py`

**Interfaces:**
- Consumes: All Phase 2.2b DDL, DML, FK, and `pg_catalog` features from Tasks 1–6 over live PostgreSQL v3 wire protocol.

- [ ] **Step 1: Add live `psycopg3` wire E2E tests in `tests/e2e/test_m4_ecosystem.py`**
  - Test `ALTER TABLE` end-to-end (`RENAME TABLE/COLUMN`, `ADD/DROP COLUMN`, `ALTER COLUMN TYPE USING`, `ADD/DROP CONSTRAINT`, transactional `ROLLBACK`).
  - Test `TRUNCATE ... RESTART IDENTITY CASCADE` and transactional rollback over wire protocol.
  - Test `CREATE TABLE AS` (normal, `WITH NO DATA`, `IF NOT EXISTS`) verifying exact `SELECT <n>` wire command tags (`cur.statusmessage`).
  - Test `FOREIGN KEY` (`ON DELETE CASCADE`, `ON DELETE SET NULL`, `ON DELETE SET DEFAULT`, `ON UPDATE CASCADE`, `23503` error SQLSTATE over wire) and live `pg_constraint` + `pg_get_constraintdef` queries.
- [ ] **Step 2: Run full build, full `-LE e2e`, and full `-L e2e` verification**
  - Run: `cmake --build build -j` (0 warnings)
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4` (100% pass)
  - Run: `ctest --test-dir build -L e2e --output-on-failure` (100% pass)
- [ ] **Step 3: Commit**
  ```bash
  git add tests/e2e/test_m4_ecosystem.py
  git commit -m "test(e2e): add wire tests for P2.2b ALTER TABLE, TRUNCATE, CTAS, and FOREIGN KEY"
  ```
- [ ] **Step 4: Commit design doc & plan (if not already committed) and run whole-branch `pro` code review**
  - Dispatch a fresh `research` subagent (`Model: "pro"`) to review the full Phase 2.2b diff, fix all findings, re-verify 100% pass across all suites, and commit cleanly.
