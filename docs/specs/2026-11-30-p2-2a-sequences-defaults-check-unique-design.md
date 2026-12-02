# Phase 2.2a Design: `SEQUENCE / SERIAL / IDENTITY`, `DEFAULT`, `CHECK` & `CREATE TABLE UNIQUE`

- **Date:** 2026-11-30
- **Status:** Ready for User Approval (Builder-Checked)
- **Roadmap Alignment:** Phase 2 Item 2 — Sub-phase 2.2a (first of `2.2a` → `2.2b ALTER TABLE / TRUNCATE / CTAS / FOREIGN KEY` → `2.2c VIEW / Multi-Schema / search_path`)

---

## 1. Intent & Scope

Phase 2.2a equips RockSQL with PostgreSQL-compatible single-table DDL constraints, default expressions, and sequence-backed auto-increment columns required by real OLTP applications and PostgreSQL ORMs/drivers (`psycopg`, SQLAlchemy, Prisma, `psql \d`).

### Goals
1. **First-class `SEQUENCE` objects**: `CREATE SEQUENCE`, `ALTER SEQUENCE`, `DROP SEQUENCE`, persistent metadata & chunked value high-water marks in `cf_meta`, transactional DDL overlay + savepoint rollback, `OWNED BY` lifecycle coupling with `DROP TABLE`, and `VOLATILE` scalar functions `nextval`, `currval`, `setval`, `lastval`, plus `pg_get_serial_sequence`.
2. **`SERIAL` / `BIGSERIAL` / `SMALLSERIAL` & `GENERATED {ALWAYS | BY DEFAULT} AS IDENTITY`**: Unified sequence-backed auto-increment columns with `INSERT ... OVERRIDING {SYSTEM | USER} VALUE` and `428C9` (`generated_always`) enforcement.
3. **Column `DEFAULT` expressions**: Arbitrary scalar `DEFAULT` expressions persisted as canonical SQL text, evaluated per row during `INSERT` (omitted columns, `INSERT ... DEFAULT VALUES`, `VALUES (..., DEFAULT, ...)`, `INSERT ... SELECT` omitted columns), `UPDATE ... SET col = DEFAULT`, and `ON CONFLICT DO UPDATE SET col = DEFAULT`.
4. **Column & Table `CHECK` constraints**: Named/auto-named boolean `CHECK` expressions validated on `CREATE TABLE` and enforced across `INSERT`, `INSERT ... SELECT`, `UPDATE` (fast & slow paths), and `INSERT ... ON CONFLICT DO UPDATE` with PostgreSQL three-valued logic (`FALSE` → `23514`, `TRUE` or `NULL` → pass).
5. **Inline & Table-level `CREATE TABLE ... UNIQUE` constraints**: Automatically materialized as `IndexCatalogEntry (is_unique = true)` created atomically with the table, integrating natively with `ON CONFLICT`, `23505`, `IndexScan`, and `DROP TABLE`.
6. **`pg_catalog` & `::regclass` fidelity**: Expose sequences in `pg_class` (`relkind = 'S'`), resolve sequences in `'...'::regclass`, populate `pg_attribute.{atthasdef, attidentity}`, `pg_attrdef`, and `pg_constraint` (`'p'`, `'u'`, `'c'`).

### Non-Goals (Deferred to 2.2b / 2.2c or Later)
- `ALTER TABLE` (`ADD/DROP/RENAME COLUMN`, `SET/DROP DEFAULT`, `ADD/DROP CONSTRAINT`, `ALTER TYPE`), `TRUNCATE`, `CREATE TABLE AS`, and `FOREIGN KEY` constraints → **Phase 2.2b**.
- `VIEW` (`CREATE/DROP VIEW`), `CREATE/DROP SCHEMA`, and `search_path` → **Phase 2.2c** (all objects in 2.2a continue normalizing omitted schema to `"public"`).
- `GENERATED ALWAYS AS (<expr>) STORED` generated columns → rejected with `0A000`.
- `UNLOGGED` / `TEMPORARY` sequences or tables, `NOT VALID` / `NO INHERIT` / `DEFERRABLE` constraints, `UNIQUE NULLS NOT DISTINCT`, `DROP SEQUENCE ... CASCADE` → rejected with `0A000`.
- Subqueries or aggregate functions inside `DEFAULT` or `CHECK` expressions → rejected with `0A000` / `42803` (matching PostgreSQL).

---

## 2. Approaches Considered & User-Approved Selection

### Decision 1: `DEFAULT` & `CHECK` Persistence and Evaluation
- **Approach A (Selected):** Persist canonical SQL expression strings (`default_expr_sql`, `check_expr_sql`) inside `TableCatalogEntry` JSON in `cf_meta`. Validate completely with `Binder` during `CREATE TABLE`, then re-parse and bind into standard `BoundExpr` during DML binding (`INSERT` / `UPDATE` / `ON CONFLICT DO UPDATE`).
  - *Trade-off:* Keeps `Catalog` completely decoupled from `Binder`/`BoundExpr`/`FunctionRegistry`, avoids maintaining a brittle `BoundExpr` binary/JSON serializer across future operator/function additions, directly serves `pg_attrdef` / `pg_constraint`, and fits seamlessly into Phase 2.2b `ALTER TABLE` and Phase 2.3 Plan Cache. Re-parsing short expressions on DML bind costs microseconds.
- **Approach B (Rejected):** Serialize bound `BoundExpr` trees directly into `cf_meta`. Couples `Catalog` tightly to execution IR and still requires SQL text formatting for `pg_catalog`.

### Decision 2: `SEQUENCE` Persistence, Concurrency & `SERIAL` / `IDENTITY` Unification
- **Approach A (Selected):** Model `SequenceCatalogEntry` as a first-class catalog object with transactional DDL overlay (`CREATE/ALTER/DROP SEQUENCE` obey `COMMIT`/`ROLLBACK`/`SAVEPOINT`), while advancing runtime sequence values (`nextval`/`setval`) **non-transactionally** under `Catalog::seq_mu_` with chunked high-water persistence (`cf_meta["seq_val:<seq_id>"]`), matching PostgreSQL's high-concurrency semantics. Store per-session `currval`/`lastval` state on `Session` and expose it via `ExecContext`. Unify `SERIAL`/`BIGSERIAL`/`SMALLSERIAL` and `GENERATED AS IDENTITY` on top of `OWNED BY` sequences.
  - *Trade-off:* Eliminates hot-key row locks and `40001` aborts during concurrent `INSERT`s, matches PostgreSQL `ROLLBACK` semantics, and reuses `Catalog`'s proven chunked persistence (`_rowid`) and transactional DDL overlay machinery.
- **Approach B (Rejected):** Route sequence increments through `TxnWriteBuffer` MVCC keys. Causes severe write-write serialization conflicts (`40001`) under concurrent inserts and violates PostgreSQL semantics.

---

## 3. SQLSTATE Additions (`src/common/status.hpp`)

Add the following standard PostgreSQL SQLSTATE codes to `enum class SqlState` and `SqlStateCode()`:
- `CHECK_VIOLATION` → `"23514"` (`check_violation`)
- `SEQUENCE_GENERATOR_LIMIT_EXCEEDED` → `"2200H"` (`sequence_generator_limit_exceeded`)
- `DEPENDENT_OBJECTS_STILL_EXIST` → `"2BP01"` (`dependent_objects_still_exist`)
- `DATATYPE_MISMATCH` → `"42804"` (`datatype_mismatch`)
- `GENERATED_ALWAYS` → `"428C9"` (`generated_always`)
- `OBJECT_NOT_IN_PREREQUISITE_STATE` → `"55000"` (`object_not_in_prerequisite_state`)

---

## 4. Catalog Data Model, Persistence & Transactional Overlay

### 4.1 Catalog Types (`src/catalog/catalog_types.hpp`)

```cpp
enum class IdentityKind : uint8_t {
  NONE = 0,
  ALWAYS = 1,      // GENERATED ALWAYS AS IDENTITY
  BY_DEFAULT = 2,  // GENERATED BY DEFAULT AS IDENTITY
};

struct ColumnDef {
  uint32_t col_id = 0;
  std::string name;
  LogicalType type;
  bool nullable = true;
  // Canonical SQL expression text for explicit `DEFAULT` or `SERIAL`'s
  // synthesized `nextval(...)`. Mutually exclusive with `identity != NONE`.
  std::optional<std::string> default_expr_sql;
  IdentityKind identity = IdentityKind::NONE;
  // Backing `seq_id` for `GENERATED ... AS IDENTITY` columns (`0` otherwise).
  uint32_t identity_seq_id = 0;

  bool operator==(const ColumnDef&) const = default;
};

struct CheckConstraintDef {
  std::string name;
  std::string expr_sql;

  bool operator==(const CheckConstraintDef&) const = default;
};
```

- `TableCatalogEntry` gains `std::vector<CheckConstraintDef> check_constraints;` (backward-compatible optional JSON array `"check_constraints"` in `SerializeTableJson` / `DeserializeTableJson`; optional column fields `"default_expr_sql"`, `"identity"`, `"identity_seq_id"` default cleanly when absent in legacy metadata).
- `IndexCatalogEntry` gains `bool is_constraint = false;` (backward-compatible JSON default `false`). `CREATE TABLE ... UNIQUE` sets `is_constraint = true` (emitting `pg_constraint` rows with `contype = 'u'` and blocking `DROP INDEX` with `2BP01`); standalone `CREATE UNIQUE INDEX` keeps `is_constraint = false` (does NOT emit `pg_constraint`, while `ON CONFLICT ON CONSTRAINT <name>` continues accepting both constraint-backed and standalone unique indexes for backward compatibility).
- New `SequenceCatalogEntry`:
  ```cpp
  struct SequenceCatalogEntry {
    uint32_t seq_id = 0;
    std::string schema_name = "public";
    std::string seq_name;
    LogicalType data_type{TypeId::INT8};  // INT4 or INT8
    int64_t increment = 1;
    int64_t min_value = 1;
    int64_t max_value = std::numeric_limits<int64_t>::max();
    int64_t start_value = 1;
    int64_t cache_size = 1;
    bool cycle = false;
    // `0` when standalone; set to `(table_id, col_id)` for SERIAL/IDENTITY or
    // `OWNED BY tbl.col`.
    uint32_t owned_by_table_id = 0;
    uint32_t owned_by_col_id = 0;

    bool operator==(const SequenceCatalogEntry&) const = default;
  };
  ```
- New request structs: `CreateSequenceRequest`, `AlterSequenceRequest`, `DropSequenceRequest`, plus `CreateTableRequest` gains:
  - `std::vector<CheckConstraintDef> check_constraints`
  - `std::vector<CreateTableUniqueSpec> unique_constraints` (`name` + `col_names`)
  - `std::vector<CreateTableAutoSeqSpec> auto_sequences` (per-column `SERIAL` or `IDENTITY` specs so `Catalog::CreateTable[InTxn]` creates the table, unique indexes, and owned sequences **atomically in one overlay step / one `WriteBatch`**!).

### 4.2 `cf_meta` Persistence Layout & Crash Recovery

- `"seq_def:<seq_id>"` → compact JSON of `SequenceCatalogEntry`.
- `"seq_val:<seq_id>"` → compact JSON `{"last_val": <int64>, "is_called": <bool>}` recording the persisted high-water mark.
- `"seq:next_seq_id"` → decimal string of next unassigned `seq_id`, protected by a lock-free CAS `persisted_next_seq_id_` + `meta_seq_persist_mu_` (mirroring `seq:next_table_id` / `seq:next_index_id`).
- **Chunked Value Persistence**:
  - In-memory `SequenceRuntimeState { int64_t cur_val; bool is_called; int64_t persisted_hwm; bool persisted_is_called; }` protected by `seq_mu_` (leaf lock: `cache_mu_ -> seq_mu_`, never inverted).
  - Effective chunk span per `NextVal` flush: `chunk_steps = std::max<int64_t>(entry.cache_size, 32)`. When advancing `cur_val` moves past `persisted_hwm` (in the direction of `increment`), compute the clamped high-water value up to `chunk_steps` steps ahead (clamped to `[min_value, max_value]` without wrapping across `CYCLE`), persist `{"last_val": new_hwm, "is_called": true}` to `cf_meta["seq_val:<seq_id>"]`, then update `persisted_hwm`.
  - On restart (`Catalog::Load`), `cur_val = persisted_hwm` and `is_called = persisted_is_called`, guaranteeing monotonicity without duplicate values after crashes (gaps up to `chunk_steps` are standard PostgreSQL crash-recovery behavior).
  - `SetVal(seq_id, value, is_called)` and `AlterSequence` (`RESTART` / changed bounds) flush `seq_val:<seq_id>` **immediately** (no chunk lag) so explicit resets survive crash/restart exactly.
  - All arithmetic on `cur_val + increment` uses `__int128` overflow-safe math to handle `INT8` min/max boundaries (`INT64_MIN` / `INT64_MAX`) cleanly without UB.

### 4.3 Sequence Bounds & PostgreSQL Default Rules

- `AS integer` (`INT4`): default bounds `[1, 2147483647]` when `increment > 0`, `[-2147483648, -1]` when `increment < 0`.
- `AS bigint` (`INT8`, default): default bounds `[1, INT64_MAX]` when `increment > 0`, `[INT64_MIN, -1]` when `increment < 0`.
- Validation (`22023` `INVALID_PARAMETER_VALUE`):
  - `increment == 0` → error.
  - `min_value >= max_value` → error.
  - `min_value` or `max_value` outside the sequence's `data_type` range (`INT4` or `INT8`) → error.
  - `start_value < min_value || start_value > max_value` → error.
  - `cache_size < 1` → error.
- `NextVal` exhaustion:
  - When `!is_called`, the first `NextVal` returns `cur_val` (initially `start_value`, or the value passed to `setval(..., false)` / `RESTART`) and sets `is_called = true`.
  - When `is_called`, compute `next = (__int128)cur_val + increment`. If out of `[min_value, max_value]`:
    - If `cycle`: wrap to `min_value` (if `increment > 0`) or `max_value` (if `increment < 0`).
    - Else: return `SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED` (`2200H`).

### 4.4 Shared Relation Namespace, Transactional Overlay & Lifecycle

- **Relation Namespace (`pg_class` compatibility)**:
  - Tables, secondary indexes, and sequences share one schema-scoped name space (`(schema, name)`). Creating a sequence colliding with an existing table, index, or sequence returns `42P07` (`DUPLICATE_TABLE`) unless `IF NOT EXISTS` (no-op). Creating a table colliding with an existing sequence returns `42P07`.
- **Transactional DDL Overlay (`TxnCatalogOverlay`)**:
  - `TxnCatalogOverlay` stages `created_sequences`, `altered_sequences`, `dropped_sequences`, and `staged_seq_runtime` (in-memory runtime state for sequences created in this uncommitted transaction, flushed to `seq_val:<seq_id>` in `CatalogCommitPlan::meta_puts` on commit so `ROLLBACK` discards uncommitted sequences cleanly without polluting `cf_meta`!).
  - `Savepoint` / `RollbackToSavepoint` snapshot and restore sequence overlay maps in lockstep with table/index overlays.
  - **Atomic `CREATE TABLE` with `SERIAL` / `IDENTITY` / `UNIQUE`**:
    - Inside `Catalog::CreateTable` / `CreateTableInTxn`:
      1. Allocate `table_id`.
      2. Auto-name and create each `UNIQUE` index (`<tbl>_<c1>[_<c2>...]_key`, deduplicating with numeric suffix `1, 2, ...` if an existing relation/index/sequence holds that name unless user gave an explicit `CONSTRAINT <name>`, in which case collision raises `42P07` / `42710`).
      3. Auto-name and create each `SERIAL` / `IDENTITY` sequence (`<tbl>_<col>_seq`, deduplicating with numeric suffix `1, 2, ...` if colliding), setting `owned_by_table_id = table_id`, `owned_by_col_id = col.col_id`.
      4. For `SERIAL` columns, finalize `col.default_expr_sql = "nextval('public.<actual_seq_name>')"`; for `IDENTITY` columns, set `col.identity_seq_id = seq.seq_id`.
      5. Persist all metadata atomically in one RocksDB `WriteBatch` (standalone) or one overlay step (transactional).
  - **`DROP TABLE` / `DROP SEQUENCE` / `DROP INDEX` Ownership & Dependency Guards (`2BP01`)**:
    - `DROP TABLE` automatically deletes all sequences where `owned_by_table_id == table.table_id` (both `seq_def:<seq_id>` and `seq_val:<seq_id>` in `cf_meta`, plus in-memory caches) and all attached indexes (including `is_constraint == true` unique indexes).
    - `DROP SEQUENCE` rejects dropping ANY sequence with `owned_by_table_id != 0` (covering `SERIAL`, `IDENTITY`, and explicit `OWNED BY tbl.col`) unless its owning table is being dropped, returning `2BP01` (`cannot drop sequence ... because column ... of table ... requires it`).
    - `ALTER SEQUENCE ... OWNED BY` rejects changing or clearing ownership of a sequence that backs a `GENERATED ... AS IDENTITY` column (`2BP01`: `cannot change ownership of identity sequence`, preventing dangling `ColumnDef::identity_seq_id`). For non-identity sequences, `OWNED BY tbl.col` verifies `tbl` and `col` exist in the same schema (`42P01` / `42703`) and `OWNED BY NONE` clears `owned_by_table_id = 0, owned_by_col_id = 0`.
    - `DROP INDEX` rejects dropping an index with `is_constraint == true` (`CREATE TABLE ... UNIQUE`) with `2BP01` (`cannot drop index ... because constraint ... on table ... requires it`).
  - **Transactional `ALTER SEQUENCE` vs. Non-Transactional `NextVal` / `SetVal` (Builder-Check Resolution)**:
    - Calling `NextVal` / `SetVal` on a committed sequence (when NOT created or altered inside the calling transaction's overlay) advances the committed `SequenceRuntimeState` immediately (non-transactional; `ROLLBACK` does not rewind sequence values).
    - Calling `CREATE SEQUENCE` or `ALTER SEQUENCE` inside an explicit transaction stages BOTH the modified `SequenceCatalogEntry` AND any `RESTART` counter reset inside `TxnCatalogOverlay` (`staged_seq_runtime`), flushed atomically into `seq_val:<seq_id>` via `CatalogCommitPlan::meta_puts` on commit and discarded cleanly on `ROLLBACK` / `ROLLBACK TO SAVEPOINT`. Thus `BEGIN; ALTER SEQUENCE s MAXVALUE 1000 RESTART WITH 500; ROLLBACK;` NEVER leaves corrupted out-of-bounds persisted state.
    - While an `ALTER SEQUENCE` (or `CREATE SEQUENCE`) is uncommitted in `Tx1`, `Catalog::NextVal` / `SetVal` check `ScopedCatalogTxnView::CurrentTxnId()`: `Tx1` reads and mutates its own overlay entry + `staged_seq_runtime` (while concurrent transactions are serialized by `EXCLUSIVE` sequence MDL — see §6).
    - When `ALTER SEQUENCE` tightens `[min_value, max_value]` without `RESTART`, validate BOTH `start_value` AND the current runtime value (`cur_val`) against the new `[min_value, max_value]`, returning `22023` if either falls outside the new bounds (unless `RESTART [WITH valid_val]` resets `cur_val` into bounds), preserving `min_value <= cur_val <= max_value` as an unbreakable invariant across `AlterSequence` and `Catalog::Load`.

---

## 5. Parser, AST & Canonical Expression Formatter

### 5.1 AST Additions (`src/parser/ast.hpp`)

- `ExprKind::DEFAULT_VALUE` (`struct DefaultExpr : Expr`) parsed from `PG_QUERY__NODE__NODE_SET_TO_DEFAULT`.
- `enum class OverridingKind { NONE, SYSTEM_VALUE, USER_VALUE };` on `ast::InsertStmt`, plus `bool default_values = false;`.
- `ast::SequenceOptions`: optional `data_type`, `increment`, `min_value`, `no_min_value`, `max_value`, `no_max_value`, `start_value`, `has_restart`, `restart_value`, `cache_size`, `cycle`, `has_owned_by`, `owned_by_none`, `owned_by_schema`, `owned_by_table`, `owned_by_col`.
- `StmtKind::CREATE_SEQUENCE`, `ALTER_SEQUENCE`, `DROP_SEQUENCE` and corresponding statement structs.
- `ast::CheckConstraintSpec { std::string name; std::unique_ptr<ast::Expr> expr; std::string expr_sql; }`.
- `ast::UniqueConstraintSpec { std::string name; std::vector<std::string> columns; }`.
- `ast::ColumnSpec` extended with:
  - `bool is_serial = false;`
  - `IdentityKind identity = IdentityKind::NONE;`
  - `std::optional<SequenceOptions> identity_options;`
  - `std::unique_ptr<ast::Expr> default_expr;`
  - `std::string default_expr_sql;`
  - `bool is_unique = false;`
  - `std::string unique_constraint_name;`
  - `std::vector<ast::CheckConstraintSpec> checks;`
- `ast::CreateTableStmt` extended with `unique_constraints` and `check_constraints`.

### 5.2 Parser Rules (`src/parser/parse_stmt.cpp`, `src/parser/parse_expr.cpp`)

- **`SERIAL` Types in `ParseColumnDef`**: Inspect raw `TypeName` before `ParseTypeName`:
  - `serial` / `serial4` / `smallserial` / `serial2` → `LogicalType{TypeId::INT4}`, `is_serial = true`, `nullable = false` (matches `GetSimpleTypeTable()` mapping `int2`/`smallint` → `INT4`).
  - `bigserial` / `serial8` → `LogicalType{TypeId::INT8}`, `is_serial = true`, `nullable = false`.
- **Column & Table Constraints (`ApplyColumnConstraint`, `ApplyTableConstraint`)**:
  - `CONSTR_DEFAULT`: parse `raw_expr` → `spec.default_expr` + `spec.default_expr_sql = ast::FormatExpr(*spec.default_expr)`. Reject multiple `DEFAULT` clauses on the same column (`42601`).
  - `CONSTR_IDENTITY`: read `generated_when` (`'a'` → `ALWAYS`, `'d'` → `BY_DEFAULT`), parse optional `options` list into `SequenceOptions`, force `nullable = false`. Reject if `is_serial`, duplicate `IDENTITY`, or `DEFAULT` also present (`42601`).
  - `CONSTR_CHECK`: reject `is_no_inherit` / `initially_valid == false` (`NOT VALID`) with `0A000`; parse `raw_expr` + format `expr_sql` + preserve optional `conname`.
  - `CONSTR_UNIQUE`: reject `nulls_not_distinct`, `including`, `where_clause`, `deferrable` with `0A000`; record column-level or table-level `UniqueConstraintSpec` with optional `conname`.
  - `CONSTR_GENERATED`: keep `0A000` (`GENERATED ALWAYS AS (expr) STORED`).
- **`INSERT` Extensions (`ParseInsertStmt`)**:
  - Support `INSERT INTO t DEFAULT VALUES [ON CONFLICT ...] [RETURNING ...]` (`stmt.select_stmt == nullptr` → `out->default_values = true`).
  - Parse `stmt.override` (`OVERRIDING_SYSTEM_VALUE` → `SYSTEM_VALUE`, `OVERRIDING_USER_VALUE` → `USER_VALUE`).
  - Allow `SetToDefault` (`DEFAULT`) inside `VALUES (...)` rows and `UPDATE` / `ON CONFLICT DO UPDATE` `SET col = DEFAULT`.
- **`SEQUENCE` Statements**:
  - `PG_QUERY__NODE__NODE_CREATE_SEQ_STMT` → `ParseCreateSeqStmt`
  - `PG_QUERY__NODE__NODE_ALTER_SEQ_STMT` → `ParseAlterSeqStmt`
  - `PG_QUERY__NODE__NODE_DROP_STMT` with `OBJECT_SEQUENCE` → `ParseDropStmt` (`DropSequenceStmt`)

### 5.3 Canonical Expression Formatter (`src/parser/ast_format.cpp`)

- Implement `std::string ast::FormatExpr(const ast::Expr& expr)` covering every `ast::ExprKind` in RockSQL (literals with proper SQL escaping and type precision, double-quoted identifiers when needed, parenthesized unary/binary/bool ops, `IS [NOT] NULL`, `CAST(x AS type)` / `::regclass`, `CASE ... END`, `COALESCE(...)`, `func(args...)`, etc.).
- Add `Parser::ParseExpr(std::string_view expr_sql)` convenience entry point (wraps `SELECT <expr_sql>` through `Parser::Parse` and extracts the single target expression) used by `Binder` to re-parse `default_expr_sql` and `check_expr_sql`.
- **Invariant:** For every valid `DEFAULT` / `CHECK` expression accepted by `CREATE TABLE`, `Parser::ParseExpr(ast::FormatExpr(expr))` round-trips to an equivalent `ast::Expr` with zero ambiguity.

---

## 6. MDL & Lock Ordering (`src/txn/lock_manager.hpp`, `src/server/mdl_extractor.cpp`)

- Add `LockManager::EncodeSequenceMdlKey(norm_schema, seq_name)` = `"\x00mdl:seq:" + norm_schema + "\x00" + seq_name` using `LockResourceKind::OBJECT` (disjoint from `mdl:tbl:` and `mdl:idx:`).
- Extend `MdlTarget` with an enum `MdlObjectDomain { TABLE, INDEX, SEQUENCE }` so `CanonicalizeMdlTargets` sorts deterministically (`TABLE` < `INDEX` < `SEQUENCE`, then `schema`, then `name`, promoting `SHARE` → `EXCLUSIVE` on duplicates).
- MDL rules (canonical lock order `TABLE` < `INDEX` < `SEQUENCE`, using the same peek-sort-lock-verify pattern as `AcquireDropIndexMdl` in `src/server/session_ddl.cpp` to guarantee zero AB-BA deadlocks):
  - `CREATE SEQUENCE`: `EXCLUSIVE` on sequence (`SEQUENCE`); if `OWNED BY tbl.col` is specified, also `SHARE` on `tbl` (`TABLE`, acquired first).
  - `ALTER / DROP SEQUENCE`: peek the sequence's current `owned_by_table_id` (plus any new `OWNED BY tbl.col` target in `ALTER SEQUENCE`), acquire `SHARE` MDL on the owning `TABLE`(s) FIRST and `EXCLUSIVE` MDL on the `SEQUENCE` SECOND, then re-verify ownership under lock (looping on race, mirroring `AcquireDropIndexMdl`).
  - `CREATE TABLE`: `EXCLUSIVE` on table (`TABLE`); for each explicitly named `UNIQUE` constraint, also `EXCLUSIVE` on index name (`INDEX`). Auto-named `UNIQUE` indexes and `SERIAL`/`IDENTITY` sequences are deduplicated atomically under `Catalog::cache_mu_`.
  - `DROP TABLE`: peek all sequences currently owned by the table (`owned_by_table_id == table.table_id`), acquire `EXCLUSIVE` MDL on `TABLE` FIRST and every owned `SEQUENCE` SECOND (sorted by name), then re-verify owned set under lock so concurrent `ALTER/DROP SEQUENCE` or `nextval('owned_seq')` serializes cleanly behind `DROP TABLE` without races.
  - `INSERT` / `UPDATE` (with `IDENTITY` or `DEFAULT` expressions): after acquiring `SHARE` MDL on `TABLE t` (already acquired pre-bind), `Session` inspects `t`'s `IDENTITY` columns and static `nextval(...)` references in `default_expr_sql` and acquires `SHARE` MDL on those sequences (`TABLE < SEQUENCE`, strictly canonical!) so concurrent `ALTER/DROP SEQUENCE` blocks cleanly behind active DML.
  - `SELECT` / DML calling `nextval('lit')` / `currval('lit')` / `setval('lit', ...)`: `MdlCollector` extracts static string-literal (or `'lit'::regclass`) sequence names and emits `SHARE` sequence MDL; dynamic runtime sequence expressions (e.g. `nextval(col)`) still safely check sequence existence under `Catalog::cache_mu_` (`42P01` if dropped).

---

## 7. Binder, Planner & Execution Semantics

### 7.1 `CREATE TABLE` Binding (`src/binder/binder.cpp`)
1. Validate `SERIAL` / `IDENTITY` rules:
   - `IDENTITY` only on `INT4` or `INT8` (`42804` otherwise).
   - `DEFAULT` + `IDENTITY` or `SERIAL` + `IDENTITY` or `SERIAL` + `DEFAULT`? Note: PostgreSQL allows `SERIAL DEFAULT 5` only if overriding default? Actually PG rejects multiple defaults on `SERIAL` (`42601: multiple default values specified for column`). Reject `is_serial && (default_expr != nullptr || identity != NONE)` with `42601`.
2. Validate every `DEFAULT` expression:
   - Bind in an empty `BindContext` (no table columns in scope → column ref fails with `42703` or `0A000`; reject `BoundSubqueryExpr` with `0A000`; reject aggregates with `42803`; reject `$n` params with `42601`).
   - Run `CoerceForAssignment` against the column's `LogicalType` so type mismatches fail immediately at `CREATE TABLE` time (`42804` / `42883`).
3. Validate every `CHECK` expression (both column-level and table-level):
   - Build a temporary `BindContext` containing the table's user columns (excluding hidden `_rowid`).
   - Bind expression, reject aggregates (`42803`), subqueries (`0A000`), and `$n` params (`42601`).
   - Require `expr->return_type.id == TypeId::BOOLEAN || expr->return_type.id == TypeId::SQL_NULL` (`42804` otherwise).
   - Auto-name unnamed checks (`<table>_<col>_check` for column check, `<table>_check` for table check, appending `1, 2, ...` on collision within the table; reject duplicate explicit constraint names with `42710`).
4. Validate every `UNIQUE` constraint (column-level and table-level):
   - Verify referenced columns exist (`42703`), no duplicate column in one constraint (`42601`), no hidden `_rowid`.

### 7.2 `INSERT` / `UPDATE` / `ON CONFLICT` Binding (`src/binder/binder.cpp`)

- **Helper `BindColumnDefaultExpr(col, table, catalog)`**:
  - If `col.identity != IdentityKind::NONE`: build a `BoundScalarFuncExpr` calling `nextval(INT8(PgSequenceOid(col.identity_seq_id)))`, wrapped in `BoundCastExpr` to `INT4` if `col.type.id == TypeId::INT4`! (Using `PgSequenceOid(col.identity_seq_id)` directly avoids any string lookup overhead and works cleanly even if the sequence were ever renamed later in 2.2b.)
  - Else if `col.default_expr_sql.has_value()`: parse via `Parser::ParseExpr(*col.default_expr_sql)`, bind in an empty `BindContext`, and coerce via `CoerceForAssignment` to `col.type`.
  - Else: return `BoundConstantExpr(Value::Null(col.type))`.
- **`INSERT INTO t DEFAULT VALUES`**:
  - Build a 1-row `values_rows` containing `BindColumnDefaultExpr(col)` for every user column `0 .. user_cols - 1`.
- **`INSERT INTO t [(cols)] VALUES (...)`**:
  - For each explicitly provided cell:
    - If cell is `ast::DefaultExpr`:
      - Replace with `BindColumnDefaultExpr(target_col)`.
    - Else if `target_col.identity == IdentityKind::ALWAYS`:
      - `OVERRIDING NONE` → return `428C9` (`cannot insert a non-DEFAULT value into column "<col>"`).
      - `OVERRIDING SYSTEM_VALUE` → bind user expression as usual.
      - `OVERRIDING USER_VALUE` → discard user expression and substitute `BindColumnDefaultExpr(target_col)`.
    - Else if `target_col.identity == IdentityKind::BY_DEFAULT && stmt.overriding == OverridingKind::USER_VALUE`:
      - Discard user expression and substitute `BindColumnDefaultExpr(target_col)`.
    - Else: bind user expression as usual.
  - For each omitted user column: fill with `BindColumnDefaultExpr(target_col)` (evaluated per row in `VALUES`).
- **`INSERT INTO t [(cols)] SELECT ...`**:
  - Check `GENERATED ALWAYS AS IDENTITY` for any target column in `target_cols`:
    - `OVERRIDING NONE` → return `428C9`.
    - `OVERRIDING USER_VALUE` → mark that column slot to be replaced by `BindColumnDefaultExpr(target_col)` in the projection above `SELECT`!
    - `OVERRIDING SYSTEM_VALUE` → pass through the `SELECT` output.
  - Same `OVERRIDING USER_VALUE` override for `BY_DEFAULT`.
  - For omitted user columns, store `BoundInsert::omitted_col_defaults` (or build a full-width `LogicalProjection` in `LogicalPlanner::BuildInsertPlan` above the `SELECT` child) that emits every user column `0 .. user_cols - 1` by mapping selected columns and evaluating `BindColumnDefaultExpr` for omitted/overridden columns! Because `nextval` is `FunctionVolatility::VOLATILE`, `ConstantFolding` will never fold it and `ExpressionExecutor` will invoke `nextval` once per input row!
- **`UPDATE` & `ON CONFLICT DO UPDATE`**:
  - If assignment RHS is `ast::DefaultExpr`: replace with `BindColumnDefaultExpr(target_col)`.
  - Else if `target_col.identity == IdentityKind::ALWAYS`: return `428C9` (`column "<col>" can only be updated to DEFAULT`).
- **`CHECK` Constraints on `BoundInsert` / `BoundUpdate`**:
  - Add `struct BoundCheckConstraint { std::string name; std::unique_ptr<BoundExpr> expr; };`
  - Whenever `table->check_constraints` is non-empty, `BindInsert` and `BindUpdate` parse & bind each `CheckConstraintDef` against the target table's user columns (`table_index`, column indices `0 .. user_col_count - 1`) and attach `std::vector<BoundCheckConstraint> check_constraints` to `BoundInsert` / `BoundUpdate` → `LogicalInsert` / `LogicalUpdate` → `PhysicalInsertNode` / `PhysicalUpdateNode` (lowered to slot indices `0 .. user_col_count - 1` and folded by `ConstantFolding`!).
  - **Reject stray `DEFAULT` keyword**: In `BindExpr`, encountering `ast::DefaultExpr` outside `INSERT ... VALUES` or `UPDATE SET` returns `42601` (`DEFAULT is not allowed in this context`).

### 7.3 Execution: `CHECK` Enforcement & `VOLATILE` Per-Row Evaluation

- **Critical Vectorized `VOLATILE` Invariant in `ExpressionExecutor` (`src/execution/expression_executor.cpp`)**:
  - Verify `EvaluateScalarFunc`: when `sf.func->volatility == FunctionVolatility::VOLATILE` (e.g. `nextval('seq')` called on a `DataChunk` with `count > 1` rows from `INSERT ... SELECT` or `UPDATE`), `ExpressionExecutor` MUST evaluate the function **per row** into a `VectorType::FLAT` vector of length `count` — NEVER emitting a single `VectorType::CONSTANT` result even when all arguments are constant literals!
  - *(This is a subtle classic bug in vectorized engines: `nextval('s')` has a constant argument `'s'`, so `all_const` is `true`, yet `INSERT INTO t(v) SELECT v FROM src` with 10 rows MUST generate 10 distinct sequence values `1..10`, not ten `1`s!)*
- **`CHECK` Enforcement in `PhysicalInsert` & `PhysicalUpdate`**:
  - Add a shared helper `detail::EvaluateCheckConstraints(table, check_constraints, full_schema_types, user_col_count, row_vals, exec_ctx)` (in `epq_helpers.{hpp,cpp}` or a new `dml_check_helpers` helper):
    - Evaluates each `BoundCheckConstraint` over the final row's user columns (`0 .. user_col_count - 1`).
    - If result is non-NULL `false` → returns `Status::Errorf(SqlState::CHECK_VIOLATION, "new row for relation \"{}\" violates check constraint \"{}\"", table.table_name, check.name)`.
    - If `true` or `NULL` → passes (PostgreSQL SQL standard semantics).
  - Invoked in (matching PostgreSQL's exact validation order):
    1. `PhysicalInsert::Consume` — on EVERY incoming proposed row **immediately after `NOT NULL` checks and BEFORE calling `ConsumeRowWithOnConflict` or `BufferPut`** (so an invalid proposed row raises `23514` even if its key would collide under `ON CONFLICT DO NOTHING` or `DO UPDATE`!).
    2. `PhysicalInsert::ConsumeRowWithOnConflict` Branch A (`DO UPDATE`) — immediately after `NOT NULL` checks on `updated_full_row` and before PK/index locking & `BufferPut`.
    3. `PhysicalUpdate::Consume` — immediately after `ApplyAssignedValuesAndCheckNotNull` on `new_row_buf` (covering BOTH streaming fast path AND spillable slow path before `EmitOrBufferRow`).
    - Zero overhead when `check_constraints_.empty()`.

---

## 8. Sequence Scalar Functions & Session State

### 8.1 Session State (`SessionSequenceState`)
```cpp
struct SessionSequenceState {
  std::unordered_map<uint32_t, int64_t> last_values;
  std::optional<int64_t> last_val;
};
```
- Owned by `Session` (persists across transactions within the same connection, matching PostgreSQL).
- Non-owning `SessionSequenceState* seq_state = nullptr;` added to `ExecContext` (at the end of `ExecContext` so aggregate `{&params}` initializers stay backward-compatible).

### 8.2 Built-in Functions (`src/function/sequence_functions.cpp`, registered in `FunctionRegistry`)
1. **`nextval(seq)`** (`VOLATILE`, 1 arg: `TEXT` or `INT8`/`regclass` → `INT8`):
   - Resolves sequence via `Catalog::GetSequenceByOid(oid)` (when `INT8`) or parses `[schema.]seq_name` via `Catalog::GetSequence(schema, name)` (when `TEXT`, `42P01` if missing).
   - Rejects inside `READ ONLY` transactions (`25006`: `cannot execute nextval() in a read-only transaction`).
   - Calls `Catalog::NextVal(seq_id)`, records `seq_state->last_values[seq_id] = val; seq_state->last_val = val;`, returns `val`.
2. **`currval(seq)`** (`VOLATILE`, 1 arg: `TEXT` or `INT8`/`regclass` → `INT8`):
   - Resolves sequence (`42P01` if missing).
   - Looks up `seq_state->last_values.find(seq_id)`: if absent, returns `55000` (`currval of sequence "<name>" is not yet defined in this session`).
3. **`setval(seq, val [, is_called])`** (`VOLATILE`, 2–3 args: `(TEXT|INT8, INT8 [, BOOLEAN])` → `INT8`):
   - Rejects inside `READ ONLY` transactions (`25006`).
   - Resolves sequence (`42P01` if missing), calls `Catalog::SetVal(seq_id, val, is_called)` (`22003` if `val` outside `[min_value, max_value]`), updates `seq_state->last_values[seq_id] = val; seq_state->last_val = val;`, returns `val`.
4. **`lastval()`** (`VOLATILE`, 0 args → `INT8`):
   - Returns `*seq_state->last_val`, or `55000` (`lastval is not yet defined in this session`) if unset.
5. **`pg_get_serial_sequence(table_name, col_name)`** (`CATALOG_DEPENDENT`, 2 args: `(TEXT, TEXT)` → `TEXT`):
   - Resolves table & column, finds owned sequence in `Catalog`, returns `"public.<seq_name>"` or `NULL` if none.

---

## 9. `pg_catalog` & `::regclass` Updates

- **`pg_catalog_virtual.hpp`**: Add `PgSequenceOid(uint32_t seq_id) = 500'000'000LL + seq_id` (strictly disjoint from table `16384+`, PK `100M+`, secondary index `1B+`).
- **`ResolveRegclassLiteral` (`src/binder/bind_expr.cpp`)**: Check `catalog->GetSequence(schema, rel)` and return `PgSequenceOid(seq.seq_id)`.
- **`pg_class` (`live_tables.cpp`)**: Emit rows for every visible `SequenceCatalogEntry` with `oid = PgSequenceOid(seq_id)`, `relkind = 'S'`, `relname = seq_name`, `relnamespace = kPublicNsOid`; populate `relchecks = static_cast<int32_t>(table.check_constraints.size())` on user tables.
- **`pg_attribute` (`live_tables.cpp`)**: Set `atthasdef = col.default_expr_sql.has_value()` and `attidentity = 'a' / 'd' / ''`.
- **`pg_attrdef` & `pg_constraint`**: Promote from empty views to live virtual tables:
  - `pg_attrdef` emits one row per column with `default_expr_sql.has_value()`, storing the canonical SQL expression in `adbin` (with deterministic OID `PgAttrdefOid(table_id, col_id)`).
  - `pg_constraint` emits live rows for explicit PKs (`contype = 'p'`), `UNIQUE` constraint indexes (`is_constraint == true`, `contype = 'u'`), and `CHECK` constraints (`contype = 'c'`), with deterministic disjoint OID ranges (`PgConstraintOid(...)`).
- **`pg_get_expr` & `pg_get_constraintdef` (`src/function/pg_catalog_functions.cpp`)**:
  - `pg_get_expr(expr_text, rel_oid [, pretty])`: return `expr_text` verbatim when non-NULL (and `NULL` when `expr_text` is `NULL`) so `psql \d`'s `pg_get_expr(d.adbin, d.adrelid)` displays real column defaults (update the 2 legacy stub assertions in `tests/integration/m4_pg_catalog_test.cpp` and `tests/sqllogictest/suites/pg_catalog.test`).
  - `pg_get_constraintdef(con_oid [, pretty])`: mark `FunctionVolatility::CATALOG_DEPENDENT`, resolve deterministic PK / UNIQUE / CHECK constraint OIDs via `Catalog` to `"PRIMARY KEY (...)"`, `"UNIQUE (...)"`, or `"CHECK (...)"`, and return `NULL` for unknown OIDs (preserving backward compatibility for unknown-OID probes).
- **`EXPLAIN`**: Unchanged for plain queries/DML without checks; when `PhysicalInsertNode` / `PhysicalUpdateNode` has `check_constraints`, show `checks=<N>` in `EXPLAIN` details for observability.

---

## 10. Verification Strategy

1. **Unit Tests**:
   - `ast::FormatExpr` + `Parser::ParseExpr` round-trip tests across literals, quotes, casts, operators, `CASE`, `COALESCE`, `nextval(...)`.
   - `SequenceCatalogEntry` JSON codec, bounds validation (`22023`), `INT8` overflow-safe arithmetic, `CYCLE` vs `2200H`, chunked persistence & crash/restart recovery.
   - Parser/Binder validation for `SERIAL`, `IDENTITY`, `DEFAULT`, `CHECK`, `UNIQUE`, `OVERRIDING`, `428C9`, `42601`, `42804`, `0A000`.
2. **Integration Tests (`tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp`)**:
   - `CREATE/ALTER/DROP SEQUENCE` standalone & transactional (commit, rollback, savepoint), `OWNED BY`, `DROP TABLE` cascade cleanup, `2BP01` drop guard, restart persistence.
   - `nextval`/`currval`/`setval`/`lastval` across concurrent sessions (verifying non-transactional rollback invariance, session-isolated `currval`/`lastval`, `55000`, `25006`, `::regclass`, and **multi-row `INSERT ... SELECT` calling `VOLATILE` `nextval` once per row**!).
   - `SERIAL` / `BIGSERIAL` / `GENERATED ALWAYS` / `GENERATED BY DEFAULT` with `DEFAULT VALUES`, explicit `DEFAULT`, `OVERRIDING SYSTEM/USER VALUE`, `UPDATE SET col = DEFAULT`, and `428C9` errors.
   - `CHECK` enforcement across `INSERT`, `INSERT ... SELECT`, `UPDATE` (fast & slow paths), `ON CONFLICT DO UPDATE`, verifying `23514` on `FALSE` and pass on `NULL` / `TRUE`.
   - `CREATE TABLE ... UNIQUE` (inline & table-level, named & auto-named) + `ON CONFLICT` + `23505` + `pg_catalog` (`pg_class`, `pg_attribute`, `pg_attrdef`, `pg_constraint`, `pg_get_serial_sequence`).
3. **PG Wire E2E (`tests/e2e/test_m4_ecosystem.py`)**:
   - Live `psycopg3` Simple & Extended Query tests covering `SERIAL` / `IDENTITY` + `RETURNING`, `DEFAULT`, `CHECK` (`23514` error recovery), `UNIQUE` + `ON CONFLICT`, and `nextval`/`currval`/`lastval`.
4. **Full Regression**: Zero warnings (`-Wall -Wextra -Wpedantic`), 100% pass across all `-LE e2e` and `-L e2e` CTest suites.

---

## 11. Left to the Builder

- Exact helper file organization under `src/parser/`, `src/catalog/`, and `src/function/` (e.g., placing `FormatExpr` in `ast_format.cpp` and sequence functions in `sequence_functions.cpp`).
- Exact task decomposition and TDD commit ordering in the implementation plan.
- Exact wording of diagnostic messages beyond required PostgreSQL SQLSTATE codes and constraint/column names.
