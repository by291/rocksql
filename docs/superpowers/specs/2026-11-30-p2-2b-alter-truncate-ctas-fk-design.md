# Phase 2.2b Design: `ALTER TABLE`, `TRUNCATE`, `CREATE TABLE AS`, and `FOREIGN KEY`

**Date**: 2026-11-30  
**Scope**: Phase 2, Item 2 — Sub-phase **2.2b** (following 2.2a `SEQUENCE/DEFAULT/CHECK/UNIQUE`, preceding 2.2c `VIEW / Multi-Schema / search_path`).  
**Roadmap Reference**: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (Phase 2, Item 2).

---

## 1. Intent & Why

Real-world OLTP schemas, migrations (Flyway, Liquibase, Alembic, Prisma, Rails/Django), and interactive PostgreSQL workflows rely on four foundational DDL/integrity pillars that sit directly on top of Phase 2.2a's sequences, defaults, `CHECK`, and `UNIQUE` constraints:

1. **`ALTER TABLE`**: Evolving live tables in place (renaming tables/columns, adding/dropping/retyping columns, toggling `DEFAULT`/`NOT NULL`, adding/dropping `PRIMARY KEY`/`UNIQUE`/`CHECK`/`FOREIGN KEY` constraints) without recreating databases.
2. **`TRUNCATE`**: Fast, transactional full-table clearing with optional `RESTART IDENTITY` and `FOREIGN KEY`-aware `RESTRICT` / `CASCADE`.
3. **`CREATE TABLE ... AS SELECT` (CTAS)**: Materializing query results directly into new persistent tables, including `WITH NO DATA` schema cloning and `IF NOT EXISTS`.
4. **`FOREIGN KEY` (`REFERENCES`)**: Enforcing referential integrity across parent/child tables on `INSERT`, `INSERT ... ON CONFLICT DO UPDATE`, `UPDATE`, `DELETE`, `DROP TABLE`, `DROP INDEX`, `ALTER TABLE`, and `TRUNCATE`, including full referential actions (`NO ACTION`, `RESTRICT`, `CASCADE`, `SET NULL`, `SET DEFAULT`) and live `pg_catalog.pg_constraint` inspection.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Transactional DDL atomicity**: Every new statement (`ALTER TABLE`, `TRUNCATE`, `CREATE TABLE AS`, `DROP TABLE ... CASCADE`) executes atomically both standalone and inside `BEGIN ... COMMIT` / `SAVEPOINT` / `ROLLBACK`. Multi-action `ALTER TABLE` and multi-table `TRUNCATE`/`DROP TABLE` roll back completely on any mid-statement failure.
- **Zero-rewrite metadata-only `ALTER TABLE`**: `RENAME TABLE/COLUMN`, `SET/DROP DEFAULT`, `SET/DROP NOT NULL`, `ADD/DROP CHECK`, `ADD/DROP FOREIGN KEY`, and `ADD/DROP UNIQUE` never rewrite base table rows.
- **Full referential integrity without SI write-skew orphans**: `FOREIGN KEY` enforcement closes the classic Snapshot Isolation parent-delete vs. child-insert race using parent `SHARE` row locks and latest-committed visibility checks, while preserving single-statement Halloween safety and self-referencing multi-row DML.
- **Deadlock-free multi-table MDL**: All FK-involved DDL and DML acquire table/index/sequence MDL in one canonical sorted order (`TABLE < INDEX < SEQUENCE`) using a peek-sort-lock-verify retry loop whenever catalog edges (FK graphs, owned sequences, dependent indexes) must be discovered before binding.
- **Backward-compatible `cf_meta` persistence**: Existing Phase 2.2a RocksDB databases load cleanly with default values for all newly added JSON fields.
- **Live `pg_catalog` fidelity**: `pg_constraint` exposes `contype = 'f'` rows (`confrelid`, `confupdtype`, `confdeltype`, `confmatchtype`, `conkey`, `confkey`, `conindid`) and `pg_get_constraintdef(oid)` formats valid PostgreSQL `FOREIGN KEY (...) REFERENCES ...` clauses.

### Non-Goals (Deferred)
- `DEFERRABLE` / `INITIALLY DEFERRED` / `SET CONSTRAINTS` (all FKs are immediate, `condeferrable = false`).
- `MATCH FULL` / `MATCH PARTIAL` (only PostgreSQL's default `MATCH SIMPLE` is supported; `MATCH FULL` / `MATCH PARTIAL` return `0A000 FEATURE_NOT_SUPPORTED`).
- `ALTER TABLE ... ADD CONSTRAINT ... NOT VALID` / `VALIDATE CONSTRAINT` (all constraints are immediately validated; `NOT VALID` returns `0A000`).
- `ALTER TABLE ... ADD/DROP GENERATED AS IDENTITY` / `SET GENERATED` / `RESTART` column-level identity alteration (existing `ALTER SEQUENCE` handles identity sequences; `ADD COLUMN ... GENERATED ... AS IDENTITY` is supported).
- `ALTER TABLE ... SET SCHEMA` (deferred to Phase 2.2c multi-schema), inheritance / partitioning (`INHERITS`, `ATTACH PARTITION`), `CREATE MATERIALIZED VIEW`, `SELECT ... INTO`.
- `RowCodec` sparse `col_id`-based storage or logical `attisdropped` column tombstones.
- Physical `relfilenode` swapping for O(1) `TRUNCATE`.

### Anti-Goals
- **No silent row corruption on concurrent `REPEATABLE READ` snapshots**: An older snapshot MUST NEVER attempt to `RowCodec::DecodeRow` an older row layout against a newer column schema; it must fail cleanly with `40001 SERIALIZATION_FAILURE`.
- **No lock-hierarchy inversions**: `Catalog::cache_mu_` must never be acquired inside `TxnManager`'s Active Leader Role, and `LockManager::State::mu` must remain strictly outside `Catalog::cache_mu_`.
- **No Halloween anomalies**: Statement-level `TxnWriteBuffer` isolation (`stmt_write_set_` invisible to normal query scans) must remain untouched; only the FK enforcement engine reads through `stmt_write_set_`.
- **No duplicate standalone vs. transactional execution engines**: `ALTER TABLE`, `TRUNCATE`, and `CTAS` execute through one unified `Transaction` + `TxnCatalogOverlay` path (standalone statements wrap themselves in an implicit transaction).

---

## 3. Existing Codebase Constraints

- **Row Storage (`src/storage/row_codec.hpp`)**: `RowCodec::EncodeLiveRow(schema_version, cols)` encodes columns positionally `0..col_count-1`, and `DecodeRow` requires `row_col_count == schema.size()`. Keyless tables append hidden `_rowid INT8 NOT NULL` as the **last** column (`columns.back()`, `has_hidden_rowid = true`).
- **Key Layout (`src/storage/key_codec.hpp`)**:
  - Table rows: `[0x01][table_id BE][0x00][pk_cols...][~commit_ts BE]`.
  - Secondary indexes: `[0x02][table_id BE][index_id BE]...` embedding `pk_vals`.
- **Catalog (`src/catalog/catalog.hpp`, `catalog_txn_overlay.cpp`)**:
  - Stores a single latest committed `TableCatalogEntry` per table plus per-transaction `TxnCatalogOverlay` (savepoint-aware) committed atomically as a solo barrier via `TxnManager::Commit(txn, catalog)`.
  - Deferred physical drops (`cf_meta["gc_drop:<20-digit-id>"]`) enqueue half-open `cf_data` ranges reclaimed asynchronously by `MvccGc` once `OldestActiveReadTs() >= drop_ts`.
  - Relation names share one schema-wide namespace across tables, `<tbl>_pkey`, indexes, and sequences.
- **Lock Hierarchy**: `LockManager::State::mu` (outside `Catalog`) -> `Catalog::cache_mu_` -> `[Active Leader Role]` -> `meta_seq_persist_mu_` (leaf), and `Catalog::cache_mu_` -> `seq_mu_` (leaf).

---

## 4. Approaches Considered & Decisions

### Choice 1: `ALTER TABLE` Existing-Row Evolution
- **Approach A (Selected)**: Metadata-only operations mutate catalog JSON only (plus validation scans / index backfills where required). Column-layout mutations (`ADD COLUMN`, `DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`) rewrite live rows into the active `Transaction`'s write buffer under `EXCLUSIVE` table MDL, assign fresh `index_id`s for rebuilt indexes (old ranges go to `gc_drop`), and stamp `min_compatible_read_ts = commit_ts` on commit so older `REPEATABLE READ` snapshots fail cleanly with `40001`.
  - *Why*: Reuses `RowCodec`, `TxnWriteBuffer`, and `TxnCatalogOverlay` directly; gives full transactional `ROLLBACK` / `SAVEPOINT` for free; zero read-path overhead.
- **Approach B (Rejected)**: Rewrite `RowCodec` to sparse `col_id` encoding + `attisdropped` tombstones + `attmissingval`. Huge blast radius across every scan/DML/codec path, and `ALTER COLUMN TYPE` still requires row rewrites.

### Choice 2: `TRUNCATE` Implementation
- **Approach A (Selected)**: Transactional MVCC deletion writing tombstones for every live row and attached index key into `Transaction`'s write buffer under `EXCLUSIVE` MDL, paired with transactional `AlterSequenceInTxn(has_restart=true)` for `RESTART IDENTITY` and FK checks/`CASCADE`.
  - *Why*: 100% rollbackable (`BEGIN; TRUNCATE t; ROLLBACK;`), savepoint-safe, MVCC-safe for older active snapshots, and zero `KeyCodec`/`TxnWriteBuffer`/`SSI` format changes.
- **Approach B (Rejected)**: Decouple `table_id` from physical `relfilenode` and swap ranges via `gc_drop`. Invasive across storage/txn/SSI and creates PostgreSQL-style MVCC visibility anomalies for older snapshots.

### Choice 3: `FOREIGN KEY` Scope
- **Approach A (Selected)**: Full immediate (`MATCH SIMPLE`) referential integrity across `CREATE TABLE`, `ALTER TABLE`, `INSERT`, `INSERT ... ON CONFLICT DO UPDATE`, `UPDATE`, `DELETE`, `DROP TABLE`, `DROP INDEX`, and `TRUNCATE`, with all 5 referential actions (`NO ACTION`, `RESTRICT`, `CASCADE`, `SET NULL`, `SET DEFAULT`), self-referencing and multi-hop cascade chains, Snapshot-Isolation write-skew protection, and live `pg_constraint` / `pg_get_constraintdef`.
- **Approach B (Rejected)**: Validation-only (`NO ACTION` / `RESTRICT` without `CASCADE` / `SET NULL` / `SET DEFAULT`). Insufficient for real ORM schemas and production OLTP workflows.

---

## 5. Detailed Design

### 5.1 New SQLSTATE Codes (`src/common/status.hpp`)

Add standard PostgreSQL SQLSTATE codes:
- `DUPLICATE_COLUMN` (`42701`)
- `INVALID_FOREIGN_KEY` (`42830`)
- `INVALID_TABLE_DEFINITION` (`42P16`)
- `FOREIGN_KEY_VIOLATION` (`23503`)
- `STATEMENT_TOO_COMPLEX` (`54001`)

### 5.2 Catalog Metadata, Persistence & Snapshot Compatibility

#### New & Extended Types (`src/catalog/catalog_types.hpp`)
```cpp
enum class ForeignKeyAction : uint8_t {
  NO_ACTION = 0,    // 'a'
  RESTRICT = 1,     // 'r'
  CASCADE = 2,      // 'c'
  SET_NULL = 3,     // 'n'
  SET_DEFAULT = 4,  // 'd'
};

struct ForeignKeyConstraintDef {
  uint32_t fk_id = 0;                 // Monotonic per-table ID for stable pg_constraint OID
  std::string name;                   // Unified per-table constraint namespace
  std::vector<uint32_t> col_ids;      // Child ColumnDef::col_id list
  uint32_t ref_table_id = 0;          // Parent table_id (may equal child table_id)
  std::vector<uint32_t> ref_col_ids;  // Parent ColumnDef::col_id list (same arity)
  ForeignKeyAction on_delete = ForeignKeyAction::NO_ACTION;
  ForeignKeyAction on_update = ForeignKeyAction::NO_ACTION;
};
```
Additions to `TableCatalogEntry`:
- `uint32_t next_col_id = 1;` — Monotonic per-table column ID allocator (`CreateTable` sets `next_col_id = columns.size() + 1` after assigning `1..N`; `ADD COLUMN` allocates `next_col_id++` and never reuses dropped `col_id`s).
- `uint32_t next_fk_id = 1;` — Monotonic per-table FK ID allocator.
- `uint64_t min_compatible_read_ts = 0;` — Highest `commit_ts` at which this table underwent a destructive row-layout rewrite (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`).
- `std::string pk_constraint_name;` — Explicit or frozen primary key constraint/index name (empty means legacy default `table_name + "_pkey"`). Populated by `CREATE TABLE ... [CONSTRAINT name] PRIMARY KEY`, `ALTER TABLE ... ADD [CONSTRAINT name] PRIMARY KEY`, and frozen to `old_table_name + "_pkey"` on `ALTER TABLE ... RENAME TO` (matching PostgreSQL, where renaming a table does NOT rename its PK index/constraint).
- `std::vector<ForeignKeyConstraintDef> foreign_keys;`
- Helpers:
  - `FindColumnIndexById(uint32_t col_id) const noexcept -> std::optional<uint32_t>`.
  - `EffectivePkName() const -> std::string` (returns `pk_constraint_name.empty() ? (table_name + "_pkey") : pk_constraint_name` when `HasExplicitPrimaryKey(*this)`). Used uniformly across `RelationNameExistsLocked`, `PrepareTxnOverlayCommit`, `ResolveRegclassLiteral`, `MaterializePgClass`, `MaterializePgConstraint`, `FormatPgIndexDef`, and `FormatPgConstraintDef` instead of suffix-stripping `"_pkey"`.

Why `col_ids` + `ref_table_id` + `ref_col_ids` (not positional indices or names):
- Renaming the parent table (`ALTER TABLE parent RENAME TO p2`), renaming a parent column (`ALTER TABLE parent RENAME COLUMN id TO pid`), or dropping an unrelated parent column **never invalidates or requires rewriting any child table's catalog JSON**.

#### Backward-Compatible JSON Persistence (`src/catalog/catalog_codec.cpp`)
- Optional fields omitted when default/empty for minimal JSON noise, and defaulted cleanly when absent on `DeserializeTableJson`:
  - `"next_col_id"`: defaults to `max(col.col_id) + 1` (minimum `1`).
  - `"next_fk_id"`: defaults to `max(fk.fk_id) + 1` (minimum `1`).
  - `"min_compatible_read_ts"`: defaults to `0`.
  - `"pk_constraint_name"`: defaults to `""`.
  - `"foreign_keys"`: array of `{fk_id, name, col_ids, ref_table_id, ref_col_ids, on_delete, on_update}`; defaults to empty.
  - Validate on load: non-empty `name`, `fk_id >= 1`, `ref_table_id >= 1`, non-empty `col_ids.size() == ref_col_ids.size()`, every `col_id` exists in `entry.columns` (and is not hidden `_rowid`).

#### `min_compatible_read_ts` Stamping & Guard
- `CatalogCommitPlan` gains `std::unordered_set<uint32_t> rewritten_table_ids` and `tables_to_stamp` (generalizing `tables_with_created_indexes` into a unified set of surviving tables whose `table:<tid>` JSON is serialized inside `TxnManager::ExecuteBarrierDdlCommit` once `effective_commit_ts` is allocated, stamping BOTH `created_commit_ts` on newly created indexes AND `min_compatible_read_ts = effective_commit_ts` on tables in `rewritten_table_ids`).
- While uncommitted inside the altering transaction's overlay, `min_compatible_read_ts` remains its prior value (never newer than `txn->read_ts()`), so the altering transaction continues reading its own rewritten rows cleanly.
- Enforcement check: `CheckTableSnapshotCompatible(const TableCatalogEntry& table, const Transaction& txn)` returns `Status::Error(SqlState::SERIALIZATION_FAILURE, ...)` iff `table.min_compatible_read_ts > 0 && txn.read_ts() < table.min_compatible_read_ts`. Called in `Session` / `PhysicalSeqScan` / `PhysicalIndexScan` / DML sinks / `ANALYZE` before decoding any row of `table`.

#### Unified Per-Table Constraint Namespace & Catalog Helpers
- A table's constraint namespace contains:
  1. Explicit primary key (`<table>_pkey`, when `HasExplicitPrimaryKey(*table)`)
  2. Constraint-backed unique indexes (`idx.is_constraint == true`)
  3. `check_constraints`
  4. `foreign_keys`
- Auto-naming for FKs: `<table>_<c1>[_<c2>...]_fkey` (appending `1`, `2`, ... if colliding with any existing constraint name on the table).
- `Catalog` exposes reverse-FK lookup helpers (viewer-aware via `ScopedCatalogTxnView`):
  - `ListReferencingForeignKeys(uint32_t parent_table_id)` -> returns all `(child_table_ptr, fk_def)` referencing `parent_table_id` (including self-references where `child.table_id == parent_table_id`).
  - `StageTableMutationInTxn(uint64_t txn_id, std::shared_ptr<const TableCatalogEntry> updated, TableOverlayMutationFlags flags)` — core transactional overlay primitive supporting:
    - Metadata replacement (`RENAME TABLE` updating overlay name-mapping tombstones + rename target, `RENAME COLUMN`, `DEFAULT`, `NOT NULL`, `CHECK`, `FOREIGN KEY`)
    - Marking table as `row_layout_rewritten` (so commit stamps `min_compatible_read_ts`)
    - Registering newly created indexes (`created_index_keys` for `created_commit_ts` stamping + `min_next_index_id`)
    - Registering dropped/replaced indexes (pre-existing committed index ranges -> `deferred_drop_ranges`; uncommitted same-txn indexes -> `dropped_index_keys` buffer filter)
    - Registering newly created or dropped owned sequences (`ADD COLUMN SERIAL/IDENTITY`, `DROP COLUMN` owning a sequence)
    - Clearing stale `TableStats` (`stats:<tid>`) on row-rewriting `ALTER TABLE` or `TRUNCATE`
    - Commit-time re-validation in `PrepareTxnOverlayCommit`: re-checks relation-name collisions (for `RENAME TABLE`, new `UNIQUE` indexes, new auto-sequences), re-checks FK parent existence (for newly added FKs if parent was concurrently dropped — prevented by MDL, verified as defense-in-depth), and persists updated `table:<tid>` atomically.
    - Full `TxnCatalogOverlay` savepoint snapshot/restore compatibility (`CaptureOverlaySavepoint` / `RollbackOverlayToSavepoint` already snapshots overlay maps cleanly!).

---

### 5.3 Parser & AST Extensions (`src/parser/`)

Add new `ast::StmtKind` values: `ALTER_TABLE`, `TRUNCATE`, `CREATE_TABLE_AS`.

1. **Foreign Key AST (`ast::ForeignKeySpec`)**:
   - Parsed from `libpg_query` `PgQuery__Constraint` with `contype == PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN` in both column-level (`ColumnDef::constraints`) and table-level (`CreateStmt::tableElts`, `AlterTableCmd::def`).
   - Fields: `name`, `columns` (populated with column name for inline column-level FK), `ref_schema`, `ref_table`, `ref_columns` (empty if omitted -> defaults to parent PK), `on_delete`, `on_update`.
   - Reject `fk_matchtype == FULL / PARTIAL`, `deferrable == true`, or `skip_validation == true` with `0A000 FEATURE_NOT_SUPPORTED`.
2. **`ALTER TABLE` (`ast::AlterTableStmt`)**:
   - Parsed from `PgQuery__AlterTableStmt` (`objtype == OBJECT_TABLE`) AND `PgQuery__RenameStmt` (`renameType == OBJECT_TABLE` or `OBJECT_COLUMN`).
   - `if_exists`, `schema_name`, `table_name`, `std::vector<AlterTableAction> actions`.
   - Action variants:
     - `RENAME_TABLE { new_name }`
     - `RENAME_COLUMN { old_name, new_name }`
     - `ADD_COLUMN { if_not_exists, ColumnSpec col }` (reuses full `CreateTable` column parser including `DEFAULT`, `NOT NULL`, `UNIQUE`, `CHECK`, `REFERENCES`, `SERIAL`, `IDENTITY`)
     - `DROP_COLUMN { if_exists, col_name, bool cascade }`
     - `SET_DEFAULT { col_name, std::unique_ptr<Expr> default_expr, std::string default_expr_sql }`
     - `DROP_DEFAULT { col_name }`
     - `SET_NOT_NULL { col_name }`
     - `DROP_NOT_NULL { col_name }`
     - `ALTER_COLUMN_TYPE { col_name, LogicalType new_type, std::unique_ptr<Expr> using_expr }`
     - `ADD_PRIMARY_KEY { constraint_name, std::vector<std::string> columns }`
     - `ADD_UNIQUE { UniqueConstraintSpec spec }`
     - `ADD_CHECK { CheckConstraintSpec spec }`
     - `ADD_FOREIGN_KEY { ForeignKeySpec spec }`
     - `DROP_CONSTRAINT { if_exists, constraint_name, bool cascade }`
   - Any unsupported `AlterTableType` returns `0A000 FEATURE_NOT_SUPPORTED`.
3. **`TRUNCATE` (`ast::TruncateStmt`)**:
   - Parsed from `PgQuery__TruncateStmt`: `std::vector<TableRef> targets`, `bool restart_identity`, `bool cascade`.
4. **`CREATE TABLE AS` (`ast::CreateTableAsStmt`)**:
   - Parsed from `PgQuery__CreateTableAsStmt` (`objtype == OBJECT_TABLE`, rejecting `OBJECT_MATVIEW` with `0A000`): `schema_name`, `table_name`, `if_not_exists`, `std::vector<std::string> col_names`, `std::unique_ptr<SelectStmt> query`, `bool skip_data` (`WITH NO DATA`).
5. **`DROP TABLE` & `DROP INDEX` (`ast::DropTableStmt`, `ast::DropIndexStmt`)**:
   - Extend `DropTableStmt` from single table to `std::vector<TableRef> targets` + `bool cascade` (supporting `DROP TABLE [IF EXISTS] t1, t2 [RESTRICT | CASCADE]`).
   - Extend `DropIndexStmt` with `bool cascade = false` (supporting `DROP INDEX [IF EXISTS] idx [RESTRICT | CASCADE]`).
   - Extend `CreateTableStmt` / `ColumnSpec` with optional `pk_constraint_name` when `CONSTRAINT <name> PRIMARY KEY` is declared inline or at table level.

---

### 5.4 `ALTER TABLE` Execution Semantics

All `ALTER TABLE` statements run through one unified transactional executor in `Session::ExecuteAlterTable`:
- If `IDLE` (standalone): opens an implicit `Transaction`, executes all actions in order inside `ScopedCatalogTxnView(txn->txn_id())`, commits statement writes (`txn->CommitStatement()`), and commits atomically via `txn_mgr_->Commit(txn.get(), catalog)`. On any error, aborts `txn` and discards overlay.
- If `IN_TXN`: executes inside the active transaction's `ScopedCatalogTxnView`. Note: to ensure a mid-statement error on action 2 of a multi-action `ALTER TABLE` cleanly rolls back action 1 without aborting the outer transaction's prior statements (or when `ROLLBACK TO SAVEPOINT` is used), `ExecuteAlterTable` captures an internal overlay + write-buffer savepoint before action 1 and rolls back to it on error (while `Session` also puts the txn into `FAILED` state per standard PG semantics).
- Because each action in a multi-action `ALTER TABLE` may read rows rewritten by the previous action (e.g., `ALTER TABLE t ADD COLUMN x INT DEFAULT 5, ADD CHECK (x > 0)`), each action that writes to `txn->write_buffer_` calls `CommitStatement()` internally before the next action executes, guarded by the internal statement savepoint!
- `IF EXISTS`: if target table does not exist and `if_exists == true`, return `ALTER TABLE` command tag cleanly (no-op).
- **`REPEATABLE READ` / `SERIALIZABLE` Post-Snapshot Write Guard (Builder Call — mirrors `CreateIndexInTxn`)**:
  - Before any `ALTER TABLE` row rewrite or constraint-validation scan (`ADD COLUMN`, `DROP COLUMN`, `ALTER COLUMN TYPE`, `SET NOT NULL`, `ADD CHECK`, `ADD UNIQUE`, `ADD PRIMARY KEY`, `ADD FOREIGN KEY`) — and before `TRUNCATE` — under `REPEATABLE READ` or `SERIALIZABLE`, run a raw `cf_data` prefix check mirroring `Catalog::CreateIndexInTxn` (`src/catalog/catalog_txn_overlay.cpp`): if any committed entry in the target table's key range (or in an FK parent table validated by `ADD FOREIGN KEY`) has `commit_ts > txn->read_ts()`, fail cleanly with `40001 SERIALIZATION_FAILURE`. This guarantees a stale RR snapshot never misses post-snapshot committed rows during a row rewrite, validation scan, or truncate. Under `READ COMMITTED`, `BeginStatement` refreshes `read_ts_` AFTER `EXCLUSIVE` MDL is acquired so `read_ts_` strictly observes every committed row on the locked table(s).

#### Per-Action Rules
1. **`RENAME TABLE`**:
   - Reject collision with any existing table, explicit PK name (`EffectivePkName()`), index, or sequence in the schema (`42P07`).
   - **PK Name Preservation (Builder Call — matches PostgreSQL)**: If the table has an explicit PK and `pk_constraint_name` is empty, freeze `pk_constraint_name = old_table_name + "_pkey"` BEFORE updating `table_name = new_table_name`. Renaming a table never renames its PK constraint/index (nor triggers `<new_name>_pkey` collisions).
   - Update `table_name` in overlay; update `tables_by_name_` mapping in overlay/commit.
2. **`RENAME COLUMN`**:
   - Reject missing `old_name` (`42703`), duplicate `new_name` (`42701`), or hidden `_rowid` (`42703` / `42601`).
   - Rewrite any `CHECK` constraint `expr_sql` on this table that references `old_name` (re-parse `expr_sql`, walk AST replacing unqualified or matching-table `ColumnRefExpr(old_name)` with `new_name`, re-format with `FormatExpr`).
3. **`ADD COLUMN`**:
   - Reject duplicate column (`42701`) unless `if_not_exists` (no-op if exists).
   - Reject adding `PRIMARY KEY` inline if table already has explicit PK (`42P16`); if table is keyless and inline `PRIMARY KEY` is specified, treat identically to adding column + `ADD PRIMARY KEY` (requires existing rows to have unique non-NULL values).
   - Assign `col_id = table.next_col_id++`. Insert column before hidden `_rowid` if `has_hidden_rowid` (shifting `_rowid` `col_idx` and `pk_col_indices`).
   - If `SERIAL` / `IDENTITY`: create owned sequence in overlay (`CreateSequenceInTxn` with `owned_by_table_id = table_id`, `owned_by_col_id = new_col_id`).
   - Bind default expression (if any; non-column, non-subquery, non-aggregate, cast to column type).
   - Scan all live rows of `table`:
     - For each row, evaluate default expression (per-row if `VOLATILE`, e.g. `nextval` / `SERIAL` / `IDENTITY`; once if immutable/stable), or `NULL` if no default.
     - Enforce `NOT NULL` (`23502`), inline `CHECK` (`23514`), inline `REFERENCES` (`23503`).
     - Encode new row with updated `schema_version` and write `BufferPut(pk_key, new_row, WriteIntent::UPDATE)`.
   - If inline `UNIQUE`: allocate fresh `index_id`, backfill unique index (`23505` on duplicate non-NULLs), mark `is_constraint = true`.
   - Mark `row_layout_rewritten = true`.
4. **`DROP COLUMN [IF EXISTS] col [RESTRICT | CASCADE]`**:
   - Missing column: no-op if `if_exists`, else `42703`. Reject hidden `_rowid`.
   - Reject dropping the last remaining user column (`42P16`, `"cannot drop the last column of table"`).
   - Dependency audit:
     - Check explicit PK membership, secondary/unique indexes referencing `drop_idx`, `CHECK` constraints referencing `col`, this table's `foreign_keys` referencing `col_id`, and any child table's `foreign_keys` referencing `(table_id, col_id)`.
     - Under `RESTRICT`: if any dependency exists, return `2BP01 DEPENDENT_OBJECTS_STILL_EXIST`.
     - Under `CASCADE`:
       - Remove dependent `CHECK` constraints and this table's dependent FKs.
       - Remove dependent FKs from referencing child tables (staging updated child `TableCatalogEntry` in the same `TxnCatalogOverlay`!).
       - Drop dependent secondary/unique indexes (deferred drop / uncommitted filter).
       - If `col` was part of explicit PK: drop the explicit PK and convert table to hidden `_rowid` keyless layout (allocating fresh `_rowid`s, tombstoning old PK keys, writing new `_rowid` keys, rebuilding surviving secondary indexes with fresh `index_id`s).
   - Drop any sequence owned by `(table_id, drop_col_id)` (`DropSequenceInTxn` internal owned cascade).
   - Shift `col_idx > drop_idx` down by 1 in surviving `pk_col_indices` and `indexes[i].key_columns`.
   - Rewrite all live rows omitting `drop_idx`; mark `row_layout_rewritten = true`.
5. **`SET DEFAULT` / `DROP DEFAULT`**:
   - Reject missing column (`42703`) or `IDENTITY` column (`42601`).
   - `SET DEFAULT`: bind & type-check expression (reject column refs, aggregates, subqueries), store canonical `FormatExpr` in `default_expr_sql`. Metadata-only.
   - `DROP DEFAULT`: clear `default_expr_sql`. Metadata-only.
6. **`SET NOT NULL` / `DROP NOT NULL`**:
   - Reject missing column (`42703`).
   - `SET NOT NULL`: if currently nullable, scan live rows verifying no `NULL` (`23502`), then set `nullable = false`. Metadata-only.
   - `DROP NOT NULL`: reject if column is part of explicit PK (`42P16`) or an `IDENTITY` column (`42601`). Otherwise set `nullable = true`. Metadata-only.
7. **`ALTER COLUMN TYPE <new_type> [USING <expr>]`**:
   - Reject missing column (`42703`).
   - Reject converting an `IDENTITY` column to any type other than `INT4`/`INT8` (`42804`); when converting an `IDENTITY` column between `INT4` and `INT8`, update its backing owned sequence's `data_type` via `AlterSequenceInTxn` (re-validating bounds when shrinking `INT8 -> INT4`), matching PostgreSQL.
   - Validate FK type compatibility: for every FK on this table using `col_id`, verify `new_type` is compatible with parent column type (`42804`); for every child FK referencing `(table_id, col_id)`, verify child column type is compatible with `new_type` (`42804`).
   - Validate conversion expression:
     - With `USING <expr>`: bind `<expr>` against the table's **old** columns and cast result to `new_type` (rejecting aggregates/subqueries).
     - Without `USING`: construct implicit/assignment cast from `old_col` to `new_type` (rejecting unsupported casts like `DATE -> INT4` with `42804`).
   - Re-validate `col.default_expr_sql` (if present): parse, bind, verify castable to `new_type` (`42804`), persist updated expression if needed.
   - Re-bind all `CHECK` constraints against the **new** schema (`42804` if incompatible).
   - Rewrite all live rows:
     - Evaluate conversion expression per row -> new value (`22P02` / `22003` on cast failure; `23502` if `NOT NULL` and `USING` yields `NULL`).
     - Evaluate all `CHECK` constraints on the converted row (`23514`).
     - Validate all FKs on this table containing `col_id` (`23503`).
     - If `col` is part of explicit PK: tombstone all old PK keys, check new PK uniqueness (`23505`), write new PK keys, and rebuild ALL secondary indexes (fresh `index_id`s, checking `23505`).
     - Else: write updated row at same `pk_key`, and rebuild only indexes containing `col` (fresh `index_id`s, checking `23505`).
   - If `col` is referenced by child FKs and values actually changed (via `USING <expr>`): verify no child row became orphaned (`23503`)!
   - Mark `row_layout_rewritten = true`.
8. **`ADD CONSTRAINT`**:
   - `CHECK`: validate unified constraint name (`42710`), bind expression against table columns (no subqueries/aggregates), scan all live rows verifying expression does not evaluate to `FALSE` (`23514`), append to `check_constraints`. Metadata-only.
   - `UNIQUE`: validate columns & unified constraint/index name (`42710` / `42P07`), allocate fresh `index_id`, backfill unique index (`is_constraint = true`, `23505` on duplicate non-NULLs), stamp `created_commit_ts` on commit. Metadata-only (base rows untouched).
   - `PRIMARY KEY`: reject if explicit PK already exists (`42P16`); validate columns (no duplicates, no `_rowid`); resolve PK constraint name (explicit `constraint_name`, or default `<table>_pkey`) and verify it does not collide with the schema relation namespace (`42P07`) or per-table constraint namespace (`42710`). Store explicit `pk_constraint_name` on `TableCatalogEntry`. Scan live rows checking no NULLs (`23502`) and no duplicate PKs (`23505`), mark PK columns `nullable = false`, remove hidden `_rowid` column, tombstone old `_rowid` PK keys, write new explicit PK keys, rebuild all secondary indexes with fresh `index_id`s, mark `row_layout_rewritten = true`.
   - `FOREIGN KEY`: validate parent exists (`42P01`), parent columns exist (`42703`) and form a `PRIMARY KEY` or `UNIQUE` index (`42830`), arity & types match (`42830` / `42804`), unified constraint name (`42710`). Scan all live child rows; for each row with all FK columns non-NULL, verify matching live parent row exists (`23503`). Append to `foreign_keys`. Metadata-only.
9. **`DROP CONSTRAINT [IF EXISTS] name [RESTRICT | CASCADE]`**:
   - Search unified constraint namespace:
     - `CHECK`: remove from `check_constraints`.
     - `FOREIGN KEY`: remove from `foreign_keys`.
     - `UNIQUE` (`idx.is_constraint == true`): check if any FK (other table or self) depends on this index as its sole backing unique key; reject with `2BP01` under `RESTRICT`, or remove dependent FKs under `CASCADE`. Drop backing index (deferred drop).
     - `PRIMARY KEY`: check dependent FKs (`2BP01` under `RESTRICT`, or drop dependent FKs under `CASCADE`). Convert table to hidden `_rowid` keyless layout (append `_rowid INT8 NOT NULL`, allocate `_rowid`s, tombstone old PK keys, write new `_rowid` keys, rebuild all secondary indexes with fresh `index_id`s, mark `row_layout_rewritten = true`). Note: per PG semantics, dropping a PK does NOT automatically clear `NOT NULL` on the former PK columns.
   - Missing constraint: no-op if `if_exists`, else `42704 UNDEFINED_OBJECT`.

---

### 5.5 `TRUNCATE` Execution Semantics

`TRUNCATE [TABLE] t1 [, t2 ...] [RESTART IDENTITY | CONTINUE IDENTITY] [RESTRICT | CASCADE]`

- Deduplicate target tables (`42P01` if any missing; reject virtual `pg_catalog` tables with `42501`/`0A000`).
- **FK Dependency Closure**:
  - Compute the set `S` of target `table_id`s.
  - Find all tables `C` not in `S` that hold an FK referencing any table in `S`:
    - If `RESTRICT` (default) and any such `C` exists (note: self-referencing FK on a table in `S` is allowed!): return `0A000 FEATURE_NOT_SUPPORTED` (`"cannot truncate a table referenced in a foreign key constraint"`, matching PostgreSQL's exact SQLSTATE).
    - If `CASCADE`: transitively expand `S` to include all referencing child tables (BFS closure).
- **Execution (Unified Transactional Path)**:
  - Under `REPEATABLE READ` / `SERIALIZABLE`, run the post-snapshot committed-row guard (`commit_ts > txn->read_ts()` -> `40001 SERIALIZATION_FAILURE`, mirroring `CreateIndexInTxn`) on every table `T` in `S` before writing tombstones.
  - For each table `T` in `S`:
    - Check `CheckTableSnapshotCompatible(*T, *txn)`.
    - Scan `KeyCodec::EncodeTablePrefix(T->table_id)` via `txn->ScanPrefix` and call `txn->BufferDelete(row_key)` for every live row.
    - For each index `idx` in `T->indexes`, scan `KeyCodec::EncodeIndexPrefix(T->table_id, idx.index_id)` and call `txn->BufferDelete(idx_key)` for every live index entry.
    - Clear `TableStats` for `T` (`row_count = 0`).
    - If `restart_identity`: for each sequence owned by `T` (`catalog->ListOwnedSequences(T->table_id)`), call `catalog->AlterSequenceInTxn(txn->txn_id(), AlterSequenceRequest{..., has_restart = true})` (resets sequence to `start_value`, `is_called = false`, transactionally!).
  - Call `txn->CommitStatement()`. Commit if standalone.
  - Command tag: `TRUNCATE TABLE`.

#### `DROP INDEX [IF EXISTS] idx [RESTRICT | CASCADE]` FK Interaction (Builder Call)
- Constraint-backed unique indexes (`idx.is_constraint == true`) continue to be rejected with `2BP01 DEPENDENT_OBJECTS_STILL_EXIST` under BOTH `RESTRICT` and `CASCADE` (matching PostgreSQL: constraint-backed indexes must be dropped via `ALTER TABLE ... DROP CONSTRAINT`).
- Standalone `CREATE UNIQUE INDEX` referenced by an active FK (with no other PK/UNIQUE index on the parent covering the exact same `ref_col_ids` set):
  - Under `RESTRICT` (default): rejected with `2BP01 DEPENDENT_OBJECTS_STILL_EXIST`.
  - Under `CASCADE`: executed via the unified transactional overlay path (`DropIndexInTxn` + staging updated referencing child tables with those dependent FKs removed, guarded by `AcquireClosureMdl`).

---

### 5.6 `CREATE TABLE AS` (`CTAS`) Execution Semantics

`CREATE TABLE [IF NOT EXISTS] [schema.]table [(c1, c2, ...)] AS <query> [WITH [NO] DATA]`

- Reject explicit `pg_catalog` schema (`42501`/`0A000`).
- Check if target relation already exists:
  - If exists and `if_not_exists`: return immediately with command tag `SELECT 0` (do NOT execute `<query>`).
  - If exists and `!if_not_exists`: return `42P07 DUPLICATE_TABLE`.
- Bind `<query>` using `Binder::BindSelect(*stmt.query)` (also validating `CheckTableSnapshotCompatible` for all source tables).
- Derive column definitions:
  - Reject if `stmt.col_names.size() > bound_select.output_names.size()` (`42601`).
  - For column `i`: name = `(i < stmt.col_names.size()) ? stmt.col_names[i] : bound_select.output_names[i]`; type = `(bound_select.output_types[i].id == TypeId::SQL_NULL) ? LogicalType{TypeId::TEXT} : bound_select.output_types[i]`; `nullable = true`.
  - Reject duplicate column names (`42701`) and zero columns (`42P16`).
- Unified transactional execution:
  - Create table in `TxnCatalogOverlay` via `Catalog::CreateTableInTxn(txn->txn_id(), create_req)`.
  - If `stmt.skip_data` (`WITH NO DATA`): commit if standalone, return command tag `SELECT 0`.
  - Otherwise: plan `bound_select` and execute pipeline into `PhysicalInsert(new_table, txn, catalog, ...)` (using the newly created table from the overlay), call `txn->CommitStatement()`, commit if standalone, return command tag `SELECT <rows_inserted>`.
  - If `<query>` execution fails mid-stream (e.g., division by zero), abort implicit txn / rollback internal savepoint so the new table does NOT leak!

---

### 5.7 `FOREIGN KEY` Enforcement Engine (`src/execution/fk_enforcer.hpp` / `.cpp`)

To keep `PhysicalInsert`, `PhysicalUpdate`, and `PhysicalDelete` clean and avoid duplicating RI logic, introduce a dedicated `FkEnforcer` module invoked from DML sinks ONLY when the target table has outgoing `foreign_keys` or incoming referencing FKs (zero overhead on tables without FKs).

#### Statement-Aware & Latest-Committed Lookup Helpers (`src/txn/txn.hpp`)
Add two targeted internal read helpers on `Transaction` used strictly by `FkEnforcer` (never by normal query scans):
1. `GetIncludingStatement(std::string_view logical_key)`: checks `stmt_write_set_` -> `committed_` -> `RocksDB @ read_ts_`, returning `{exists, value, is_from_stmt_or_committed}`.
2. `ScanPrefixIncludingLatest(std::string_view prefix)`: merges `(RocksDB @ current_ts) MERGE committed_ MERGE stmt_write_set_`, also reporting whether a visible RocksDB row has `commit_ts > read_ts_` so `REPEATABLE READ` / `SERIALIZABLE` detects concurrent post-snapshot parent/child mutations and raises `40001 SERIALIZATION_FAILURE` (eliminating Snapshot Isolation orphan write-skew!).

#### Cross-Type Compatibility & Lossless Equality Rules (Builder Call)
- **DDL Compatibility**: A child column type `T_c` and parent column type `T_p` are FK-compatible iff `CommonSuperType(T_c, T_p).id != TypeId::INVALID` (covering exact matches, `NUMERIC(p1,s1) <-> NUMERIC(p2,s2)`, numeric pairs `INT4/INT8/NUMERIC/FLOAT8`, and `DATE <-> TIMESTAMP`; incompatible pairs return `42804 DATATYPE_MISMATCH`).
- **Lossless Probe Helper (`TryConvertForFkLookup`)**: Because `Value::CastTo` rounds `FLOAT8/NUMERIC -> INT4/INT8` (`1.5 -> 2`) and truncates `TIMESTAMP -> DATE`, `FkEnforcer` NEVER trusts a lossy cast alone:
  1. Cast source value `v` to target column type `T_dst` -> `v_cast` (if cast fails/overflows, no match exists!).
  2. Cast BOTH `v` and `v_cast` to `T_common = CommonSuperType(v.Type(), T_dst)` and verify exact SQL equality (`v_common == v_cast_common`, handling `NUMERIC` scale alignment and rejecting `NaN`). If not equal (e.g., `1.5::float8` vs `2::int4`, or non-midnight `TIMESTAMP` vs `DATE`), treat as **no match** (`23503` on child->parent check; skip row on parent->child lookup).
  3. On `ON UPDATE CASCADE`, cast the new parent key to the child column type: if the cast fails/overflows (e.g., `INT8` value outside `INT4` range), return `22003 NUMERIC_VALUE_OUT_OF_RANGE` (or `22007` / cast error) and abort the statement!

#### Parent-Key Lookup (Child -> Parent)
Given `(parent_table, ref_col_ids, child_fk_vals)`:
1. If any value in `child_fk_vals` is `NULL` (`MATCH SIMPLE`): return **SATISFIED**.
2. Convert each `child_fk_vals[i]` via `TryConvertForFkLookup` to `parent_table.columns[ref_col_idx[i]].type`; if conversion fails or is lossy -> return `23503 FOREIGN_KEY_VIOLATION`.
3. Resolve `parent_pk_key`:
   - **Fast path 1 (Parent PK)**: if `ref_col_ids` matches `parent.pk_col_indices` (reordered to PK order), compute `parent_pk_key` directly via `KeyCodec::EncodeTableKey`.
   - **Fast path 2 (Parent UNIQUE index)**: if `ref_col_ids` matches a visible `UNIQUE` index on `parent`, compute `KeyCodec::EncodeUniqueIndexKey` and read its value payload (`[0x01][pk_cols...]`) to recover `parent_pk_key`.
   - **Fallback**: prefix-scan `parent` matching `ref_col_ids`.
4. **Lock & Verify**:
   - If `parent_pk_key` exists in `stmt_write_set_` or `committed_` as a live put (e.g., self-referencing multi-row `INSERT`, or earlier statement in same txn inserted the parent): parent is already locked/owned by this txn -> **SATISFIED**.
   - Otherwise, acquire `RowLockMode::SHARE` on `parent_pk_key` (`txn->AcquireRowLock(parent_pk_key, parent.table_id, RowLockMode::SHARE, LockWaitPolicy::BLOCK, activity, lock_timeout_ms)`).
   - Re-verify `parent_pk_key` post-lock via `GetIncludingStatement` + `GetLatestCommittedRow`:
     - If deleted/absent in latest committed state: return `40001` if visible at `read_ts_` under `REPEATABLE READ`/`SERIALIZABLE`, else `23503 FOREIGN_KEY_VIOLATION`.
     - If present and live (and if `ref_col_ids` wasn't the PK, confirm latest row's `ref_col_ids` values still match!): **SATISFIED** (and `SHARE` lock stays held until transaction end, blocking any concurrent parent `DELETE` or key `UPDATE`!).

#### Child-Row Lookup (Parent -> Child)
Given `(child_table, fk_col_ids, parent_key_vals)`:
- **Fast path (Leading-prefix index scan)**: if `child_table` has a visible PK or secondary/unique index whose leading column(s) match a prefix of `fk_col_ids` (most common case: `INDEX(parent_id)`), scan only the matching index prefix `[prefix_key, prefix_upper)` (via `ScanPrefixIncludingLatest`) and point-lookup child rows!
- **Fallback**: prefix-scan `child_table` (via `ScanPrefixIncludingLatest`) comparing `fk_col_ids` against `parent_key_vals` (after type coercion).
- Under `REPEATABLE READ` / `SERIALIZABLE`: if any matching child row was committed at `commit_ts > txn->read_ts()`, return `40001 SERIALIZATION_FAILURE`.

#### Hook Points in DML Operators
1. **`PhysicalInsert`** (both plain `INSERT` and `ON CONFLICT DO UPDATE`):
   - In `Consume()`: if `table_->foreign_keys` is non-empty, record each inserted/updated row's FK tuples in `FkEnforcer`. If `ON CONFLICT DO UPDATE` modified a column referenced by child FKs, also record `(old_parent_row, new_parent_row)` as an `ON UPDATE` parent event!
   - In `Finalize()` (after all rows are in `stmt_write_set_`, so multi-row self-referencing `INSERT INTO emp VALUES (2,1), (1,NULL)` succeeds!): run `FkEnforcer::VerifyAndCascade()` before marking `returning_state_` finalized.
2. **`PhysicalUpdate`** (both streaming fast path and spillable slow path):
   - Record outgoing child FK checks whenever any column in `fk.col_ids` changed (`IS DISTINCT FROM`).
   - Record incoming parent `ON UPDATE` events `(old_row, new_row)` whenever any column referenced by a child FK changed (`IS DISTINCT FROM`).
   - In `Finalize()` (after slow-path C1/C2 writes are buffered into `stmt_write_set_`):
     - Process `RESTRICT` first (rejecting immediately if any child references an updated parent row's old key).
     - Process `CASCADE` / `SET NULL` / `SET DEFAULT` recursively (capturing matching child PKs per batch before applying mutations so PK/key shifts like `id = id + 1` never double-cascade a child row!).
     - Process `NO ACTION` (checking whether any child row still references an orphaned old parent key that no longer exists in the parent table at statement end).
     - Process outgoing child FK checks (verifying every modified child FK points to a live parent key at statement end).
3. **`PhysicalDelete`**:
   - If any child FK references `table_`: record deleted parent rows (using authoritative post-EPQ `row_vals`!).
   - In `Finalize()`: process `RESTRICT`, then `CASCADE` / `SET NULL` / `SET DEFAULT` recursively, then `NO ACTION` (at statement end).

#### Cascade Semantics & Safety Invariants
- **Locking cascaded child rows**: Every cascaded `DELETE` or `UPDATE` acquires `RowLockMode::EXCLUSIVE` on `child_pk_key`, checks post-lock concurrency (`40001` on concurrent post-snapshot modification under `REPEATABLE READ`), and updates/tombstones BOTH base row AND all affected secondary/unique indexes.
- **Constraint validation on cascaded child `UPDATE` (`CASCADE` / `SET NULL` / `SET DEFAULT`)**:
  - Enforces `NOT NULL` (`23502`), `CHECK` (`23514`), `PRIMARY KEY` / `UNIQUE` (`23505`), and any outgoing FKs on the child (e.g., `SET DEFAULT` must reference an existing parent; `ON UPDATE CASCADE` may satisfy one FK while affecting a composite FK).
  - If the cascaded update changes a column referenced by a grandchild FK, recursively triggers `ON UPDATE` on grandchildren.
- **`SET DEFAULT` expression evaluation**: Evaluates `col.default_expr_sql` (or `NULL` if no default; or `nextval` if `IDENTITY`/`SERIAL`) using the active `ExecContext`.
- **Cycle & depth protection**:
  - Track `deleted_rows` (`(table_id, pk_key)`) within the current statement's cascade pass so cyclic `ON DELETE CASCADE` (`A -> B -> A` or self-referencing `emp.id == emp.mgr_id`) skips already-deleted rows and terminates cleanly.
  - Enforce `kMaxFkCascadeDepth = 64` returning `SqlState::STATEMENT_TOO_COMPLEX` (`54001`) on runaway cycles.
- **Cascaded rows do NOT affect `rows_affected` or `RETURNING`**: Matches PostgreSQL (`DELETE FROM parent` returns only the number of parent rows deleted, never cascaded child rows).

---

### 5.8 Pre-Bind MDL & Deadlock-Free Peek-Sort-Lock-Verify (`src/server/mdl_extractor.cpp`, `session_ddl.cpp`)

All DDL and FK-involved DML acquire MDL in canonical order `(TABLE < INDEX < SEQUENCE, schema, name)` BEFORE binding:

| Statement | MDL Targets |
| :--- | :--- |
| `CREATE TABLE` with `REFERENCES p` | `EXCLUSIVE` on new table (+ named unique/PK indexes) + **`EXCLUSIVE` on every referenced parent `p`** (Builder Call: prevents concurrent `DELETE`/`UPDATE` on `p` from bypassing the new FK under our 2-mode `LockManager`) |
| `ALTER TABLE t ...` | `EXCLUSIVE` on `t`; if `RENAME TO new_t`: `EXCLUSIVE` on `new_t`; if `ADD FK REFERENCES p`: **`EXCLUSIVE` on `p`** (same 2-mode serialization guarantee); if `ADD UNIQUE` / `ADD PK`: `EXCLUSIVE` on index/PK name; if `DROP COLUMN/CONSTRAINT [CASCADE]` or `ALTER TYPE`: peek-sort-lock-verify `EXCLUSIVE` on referencing child tables (for `CASCADE`) or `SHARE` (for `RESTRICT` / type check) + `EXCLUSIVE` on owned sequences if `DROP COLUMN` |
| `DROP TABLE t1, t2 [RESTRICT\|CASCADE]` | Peek-sort-lock-verify `EXCLUSIVE` on `t1, t2`, `EXCLUSIVE` on owned sequences, and `EXCLUSIVE` on referencing child tables (if `CASCADE`) or `SHARE` (if `RESTRICT`) |
| `DROP INDEX idx [RESTRICT\|CASCADE]` | Peek-sort-lock-verify `EXCLUSIVE` on owning table + `EXCLUSIVE` on `idx` + `EXCLUSIVE` on referencing child tables (if `CASCADE`) or `SHARE` (if `RESTRICT`) |
| `TRUNCATE t1, t2 [RESTART IDENTITY] [RESTRICT\|CASCADE]` | Peek-sort-lock-verify `EXCLUSIVE` on `t1, t2` + transitive FK child tables (`EXCLUSIVE` for `CASCADE`, `SHARE` for `RESTRICT`), plus `EXCLUSIVE` on owned sequences if `RESTART IDENTITY` |
| `CREATE TABLE t AS <query>` | `EXCLUSIVE` on `t` + `SHARE` on all tables/sequences referenced in `<query>` |
| `INSERT / UPDATE / DELETE` on `t` | Peek-sort-lock-verify `SHARE` on `t` + transitive FK parent/child tables reachable by checks or cascades (plus `SHARE` on sequences used by `DEFAULT` / `SET DEFAULT`) |

**Peek-Sort-Lock-Verify Protocol**:
- Generalize `Session::AcquireDropIndexMdl`'s bounded retry loop (up to 8 retries) into a reusable helper `Session::AcquireClosureMdl(owner_id, initial_targets, expand_fn)`:
  1. Peek catalog to compute the full transitive MDL target set (FK graph closure + owned sequences).
  2. Canonicalize & sort targets (`TABLE < INDEX < SEQUENCE`, deduplicating and merging `EXCLUSIVE > SHARE`).
  3. Acquire all targets via `AcquireMdlTargets` (which rolls back to undo mark on failure).
  4. Re-peek catalog while holding the locks; if the expanded set matches (no concurrent DDL altered the FK graph between peek and lock), succeed; otherwise rollback to undo mark and retry.

---

### 5.9 Live `pg_catalog` Updates (`src/catalog/pg_catalog/`)

- `pg_catalog_virtual.hpp`:
  - Add `PgFkConstraintOid(uint32_t table_id, uint32_t fk_id)` in disjoint range `(int64_t{5} << 40) + (static_cast<int64_t>(table_id) << 16) + fk_id`.
- `live_tables.cpp` (`MaterializePgConstraint`):
  - Emit PK using `tbl->pk_constraint_name.empty() ? (tbl->table_name + "_pkey") : tbl->pk_constraint_name`.
  - Emit one row per `ForeignKeyConstraintDef` in `tbl->foreign_keys`:
    - `oid = PgFkConstraintOid(tbl->table_id, fk.fk_id)`
    - `contype = "f"`
    - `conrelid = PgTableOid(tbl->table_id)`
    - `confrelid = PgTableOid(fk.ref_table_id)`
    - `conindid` = OID of matching parent PK (`PgPkIndexOid`) or UNIQUE index (`PgIndexOid`), else `0`
    - `confupdtype` / `confdeltype` = `'a'` (`NO_ACTION`), `'r'` (`RESTRICT`), `'c'` (`CASCADE`), `'n'` (`SET_NULL`), `'d'` (`SET_DEFAULT`)
    - `confmatchtype = "s"` (`MATCH SIMPLE`)
    - `conkey` / `confkey` = 1-based `{attnum,...}` arrays resolved via `FindColumnIndexById`.
- `pg_formatters.cpp` (`FormatPgConstraintDef`):
  - Decode `PgFkConstraintOid` and format:
    `FOREIGN KEY (c1, c2) REFERENCES schema.parent(p1, p2)[ ON UPDATE <action>][ ON DELETE <action>]` (quoting identifiers via `QuotePgIdentIfNeeded` and omitting `NO ACTION` clauses, matching PostgreSQL).

---

## 6. Verification & Testing Strategy

1. **Unit Tests**:
   - `catalog_codec` JSON round-trip for `foreign_keys`, `next_col_id`, `next_fk_id`, `min_compatible_read_ts`, `pk_constraint_name`, and backward compatibility with legacy JSON payloads.
   - `parser` tests for all `ALTER TABLE` actions, `TRUNCATE`, `CTAS`, column/table `FOREIGN KEY`, multi-table `DROP TABLE ... CASCADE`, and `0A000` rejection of unsupported options (`MATCH FULL`, `DEFERRABLE`, `NOT VALID`).
   - `mdl_extractor` tests verifying canonical lock ordering across `ALTER TABLE`, `TRUNCATE`, `CTAS`, and FK-graph closures.
2. **Integration Tests (`tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp`)**:
   - **`ALTER TABLE`**: every single action, multi-action atomicity & rollback-on-mid-error, `BEGIN ... ALTER TABLE ... ROLLBACK` & `SAVEPOINT`, `RENAME COLUMN` rewriting `CHECK` constraints, `ADD/DROP COLUMN` on keyed & keyless (`_rowid`) tables, `ALTER COLUMN TYPE [USING]` with index & PK rebuild, `ADD/DROP PRIMARY KEY`, `CASCADE` vs `RESTRICT` drops, and concurrent `REPEATABLE READ` snapshot hitting `min_compatible_read_ts` -> `40001`.
   - **`TRUNCATE`**: single/multi-table, `RESTART IDENTITY` vs `CONTINUE IDENTITY`, `RESTRICT` vs `CASCADE` with FKs, `BEGIN; TRUNCATE; ROLLBACK;`, and MVCC isolation (older active snapshot still reads pre-truncate rows!).
   - **`CREATE TABLE AS`**: type inference, `NULL` literal -> `TEXT`, explicit column aliases, `IF NOT EXISTS` skip without side effects, `WITH NO DATA`, transactional rollback on mid-query error, `SELECT <n>` command tag.
   - **`FOREIGN KEY`**: inline & table-level, composite keys, cross-type (`INT4` <-> `INT8`), `MATCH SIMPLE` NULL handling, all 5 `ON DELETE` & `ON UPDATE` actions, `INSERT ... ON CONFLICT DO UPDATE`, multi-row self-referencing `INSERT` / PK shift `UPDATE`, cyclic `ON DELETE CASCADE` termination, `DROP TABLE / DROP INDEX / ALTER TABLE DROP CONSTRAINT` `RESTRICT` vs `CASCADE`, concurrent parent `DELETE` vs child `INSERT` under both `READ COMMITTED` and `REPEATABLE READ` (verifying zero orphan rows!), and RocksDB reopen persistence.
   - **`pg_catalog`**: `pg_constraint` (`contype = 'f'`) + `pg_get_constraintdef` + disjoint OID checks.
3. **PG Wire E2E Tests (`tests/e2e/test_m4_ecosystem.py`)**:
   - End-to-end `psycopg` tests exercising `ALTER TABLE`, `TRUNCATE ... RESTART IDENTITY CASCADE`, `CREATE TABLE AS`, `FOREIGN KEY ... ON DELETE CASCADE / SET NULL / SET DEFAULT`, and `pg_constraint` introspection over real PostgreSQL v3 wire protocol.

---

## 7. Left to the Builder

- Exact helper file splits inside `src/catalog/`, `src/execution/`, and `src/server/` (following existing codebase file-size and module conventions).
- Exact wording of PostgreSQL-style error messages (while strictly preserving the specified 5-character SQLSTATE codes).
- Exact test case decomposition across new and existing test binaries.
