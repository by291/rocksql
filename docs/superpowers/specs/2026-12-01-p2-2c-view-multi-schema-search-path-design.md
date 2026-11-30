# Phase 2.2c Design Spec: `VIEW`, Multi-Schema & `search_path`

**Date:** 2026-12-01  
**Status:** Draft (Pending User Approval)  
**Scope:** Final sub-phase (`2.2c`) of Phase 2 Item 2 (*DDL & Constraint System*), completing `CREATE/DROP/ALTER SCHEMA`, session `search_path` GUC & resolution, read-only `VIEW` (`CREATE [OR REPLACE] VIEW`, `DROP VIEW`, `ALTER VIEW RENAME`), view dependency enforcement across `DROP` and `ALTER TABLE`, and live `pg_catalog` introspection (`pg_namespace`, `pg_class` `relkind='v'`, `pg_attribute`, `pg_views`, `pg_get_viewdef`, `current_schema`, `current_schemas`, `pg_table_is_visible`).

---

## 1. Goals & Architectural Choices (Approved All-A)

1. **Read-Only Views with Bind-Time Inline Expansion (Choice 1A)**:
   - Support `CREATE [OR REPLACE] VIEW [schema.]v [(col1, col2, ...)] AS <SelectStmt>`, `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`, and `ALTER VIEW [IF EXISTS] [schema.]v RENAME TO new_name`.
   - Views support arbitrary `SELECT` queries (`JOIN`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `OFFSET`, `DISTINCT`, `UNION [ALL]`, `VALUES`, CTEs, subqueries, and nested views up to `kMaxViewExpandDepth = 32` -> `54001`).
   - At query bind time (`Binder`), a `VIEW` reference is parsed and bound inline as a `BoundSubqueryTableRef` with the view's declared column names, letting `Optimizer` push predicates, prune unused columns, reorder joins, and select base-table indexes transparently with zero runtime executor overhead.
   - DML (`INSERT`, `UPDATE`, `DELETE`, `TRUNCATE`, `ANALYZE`) targeting a view is rejected cleanly with `0A000 FEATURE_NOT_SUPPORTED` (`"cannot ... on view \"...\""`).

2. **Persistent View Representation & Dependency Enforcement (Choice 2A)**:
   - Persist `ViewCatalogEntry` (`view_id`, `schema_name`, `view_name`, `query_sql`, `columns`, `created_search_path`, `dep_table_ids`, `dep_view_ids`, `dep_table_cols: vector<pair<uint32_t, uint32_t>>` `(table_id, col_id)`) in RocksDB `cf_meta` (`view:<view_id>`) and in `TxnCatalogOverlay`.
   - Expanding a view temporarily activates `ScopedSearchPath(view.created_search_path)` so callers switching `search_path` never silently re-bind a view onto different tables.
   - Dependency enforcement:
     - `DROP TABLE` / `DROP VIEW` / `DROP SCHEMA`: under `RESTRICT` (default), rejects with `2BP01 DEPENDENT_OBJECTS_STILL_EXIST` if any surviving view depends on the dropped object; under `CASCADE`, transitively drops all dependent views in the same transaction (`TxnCatalogOverlay`).
     - `ALTER TABLE DROP COLUMN`: checks `dep_table_cols` — rejects `2BP01` under `RESTRICT`, drops dependent views transitively under `CASCADE`.
     - `ALTER TABLE ALTER COLUMN TYPE`: rejects `2BP01` if any view references `(table_id, col_id)` (matching PostgreSQL's `"cannot alter type of a column used by a view"`).
     - `ALTER TABLE RENAME TO` / `ALTER TABLE RENAME COLUMN` / `ALTER VIEW RENAME TO` / `ALTER SCHEMA RENAME TO`: rejects with `2BP01` if any view depends on that table/column/view/schema so persisted `query_sql` text can never become silently dangling.
     - `CREATE OR REPLACE VIEW`: allowed only when the new query preserves all existing column positions, names, and types (appending new trailing columns is permitted, matching PostgreSQL; dropping/renaming/changing types returns `42P16 INVALID_TABLE_DEFINITION`). Rejects self/cyclic view replacement (`42P16`).

3. **Full Multi-Schema DDL & PostgreSQL `search_path` (Choice 3A)**:
   - Persistent `SchemaCatalogEntry` (`schema_id`, `schema_name`) in `cf_meta` (`schema:<schema_id>`) + `TxnCatalogOverlay`.
   - Built-in schemas: `pg_catalog` (OID `11`, immutable) and `public` (OID `2200`, seeded on initial `Catalog::Load` if absent — can be dropped/recreated only? **Builder call**: protect `pg_catalog` and any `pg_*` prefix (`42939 RESERVED_NAME`), and protect `public` from accidental `DROP SCHEMA public`? Wait: PostgreSQL allows `DROP SCHEMA public` if empty/CASCADE, OR simpler & safer: seed `public` on fresh DB if `schema:2200` / `"public"` is absent in legacy DBs while recording a marker `meta:schemas_initialized` so an explicit `DROP SCHEMA public` stays dropped across restart!).
   - Schema DDL (all transactional via `TxnCatalogOverlay`):
     - `CREATE SCHEMA [IF NOT EXISTS] name` (rejects `pg_*` reserved prefix `42939`, duplicate `42P06 DUPLICATE_SCHEMA`).
     - `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]` (rejects `pg_catalog` `0A000`, missing `3F000 INVALID_SCHEMA_NAME` unless `IF EXISTS`; under `RESTRICT`, rejects `2BP01` if schema contains any table, view, sequence, or index; under `CASCADE`, drops all contained views, tables, sequences, and any external dependent views/FKs transitively inside the same transaction!).
     - `ALTER SCHEMA old_name RENAME TO new_name` (rejects `pg_catalog` / `pg_*`, duplicate `42P06`, or any view depending on objects in `old_name` `2BP01`; updates `schema_name` on all tables, indexes, sequences, and views in `old_name` atomically in `TxnCatalogOverlay`).
   - Session `search_path` GUC:
     - `SET [SESSION | LOCAL] search_path = s1, s2, ...` / `SET search_path TO 's1', s2` / `SET search_path TO DEFAULT` / `RESET search_path` / `SHOW search_path`.
     - Default: `{"$user", "public"}`, formatted by `SHOW search_path` as `"\"$user\", public"`.
     - Transactional `SET LOCAL`, `RESET ALL`, and `SAVEPOINT` unwinding work automatically via `Session::GucFrame` (`SessionGucs::search_path`).
     - `"$user"` expands to `"rocksql"` (skipped silently if schema `"rocksql"` does not exist, matching PostgreSQL).
   - Live `pg_catalog` updates:
     - Move `pg_namespace` from `static_tables.cpp` to `live_tables.cpp` (emitting `pg_catalog` OID `11`, `public` OID `2200`, and user schemas at `PgSchemaOid(schema_id) = 300'000'000 + schema_id`).
     - Update `pg_class` to emit views (`relkind = 'v'`, `PgViewOid(view_id) = 200'000'000 + view_id`) and resolve `relnamespace` from `Catalog::GetSchemaOid(schema_name)` across tables, indexes, sequences, and views.
     - Update `pg_attribute` to emit columns for views (`attrelid = PgViewOid(view_id)`).
     - Update `pg_constraint` to resolve `connamespace` via `Catalog::GetSchemaOid(schema_name)`.
     - Add live `pg_views` (`schemaname`, `viewname`, `viewowner`, `definition`) in `live_tables.cpp`.
     - Add `pg_get_viewdef(oid [, pretty])` in `pg_formatters.cpp` & `pg_catalog_functions.cpp`.
     - Update `current_schema()` (`TEXT`, returns first existing schema on active `search_path` or `NULL`), add `current_schemas(include_implicit BOOLEAN)` (`TEXT`, PG array text `"{pg_catalog,public}"`), and update `pg_table_is_visible(oid)` (`BOOLEAN`, true iff the relation/view/sequence's schema is on the active `search_path` AND no earlier schema on `search_path` shadows its name!).

---

## 2. Architecture & Detailed Module Design

### 2.1 New SQLSTATEs (`src/common/status.hpp`)
- `INVALID_SCHEMA_NAME` (`3F000`) — schema does not exist, or no valid creation schema on `search_path`.
- `DUPLICATE_SCHEMA` (`42P06`) — `CREATE SCHEMA` / `ALTER SCHEMA RENAME` target already exists.
- `RESERVED_NAME` (`42939`) — `CREATE/ALTER SCHEMA` with reserved `pg_*` prefix.
- `WRONG_OBJECT_TYPE` (`42809`) — e.g. `DROP TABLE v` when `v` is a view, `DROP VIEW t` when `t` is a table, `ALTER TABLE v` when `v` is a view, `ALTER VIEW t` when `t` is a table, `CREATE INDEX ON v` when `v` is a view!

### 2.2 Catalog Types, Persistence & Overlay (`src/catalog/`)

#### New Types (`src/catalog/catalog_types.hpp`)
- `struct SchemaCatalogEntry { uint32_t schema_id = 0; std::string schema_name; };`
  - Built-in `"public"` uses fixed `schema_id = 1` (mapped to PG OID `2200`). User-created schemas allocate monotonic `schema_id` from `next_schema_id_` (starting at `2`, persisted at `cf_meta["seq:next_schema_id"]`, mapped to PG OID `300'000'000 + schema_id`).
- `struct ViewCatalogEntry`:
  - `uint32_t view_id = 0;` (allocated from `next_view_id_`, persisted at `cf_meta["seq:next_view_id"]`, mapped to PG OID `200'000'000 + view_id`)
  - `std::string schema_name;`
  - `std::string view_name;`
  - `std::string query_sql;` (canonical/original SELECT SQL text)
  - `std::vector<ColumnSchema> columns;` (resolved output column names + `LogicalType`s)
  - `std::vector<std::string> created_search_path;` (session search_path at view creation/replacement time)
  - `std::vector<uint32_t> dep_table_ids;` (direct referenced base table IDs)
  - `std::vector<uint32_t> dep_view_ids;` (direct referenced view IDs)
  - `std::vector<std::pair<uint32_t, uint32_t>> dep_table_cols;` (direct referenced `(table_id, col_id)` pairs)
- `struct CreateViewRequest { std::string schema_name; std::string view_name; bool or_replace = false; std::string query_sql; std::vector<ColumnSchema> columns; std::vector<std::string> created_search_path; std::vector<uint32_t> dep_table_ids; std::vector<uint32_t> dep_view_ids; std::vector<std::pair<uint32_t, uint32_t>> dep_table_cols; };`

#### Persistence (`cf_meta` keys & `src/catalog/catalog_codec.cpp`)
- `"schema:<schema_id>"` -> JSON `{schema_id, schema_name}`
- `"view:<view_id>"` -> JSON `{view_id, schema_name, view_name, query_sql, columns, created_search_path, dep_table_ids, dep_view_ids, dep_table_cols}`
- `"seq:next_schema_id"`, `"seq:next_view_id"` — monotonic CAS high-water marks (`persisted_next_schema_id_`, `persisted_next_view_id_`, `ComputeMonotonicNextSchemaIdToPersist`, `ComputeMonotonicNextViewIdToPersist`, plus `min_next_schema_id` & `min_next_view_id` on `CatalogCommitPlan`, persisted in `TxnManager::ExecuteBarrierDdlCommit` under `meta_seq_persist_mu_`).
- `"meta:schemas_initialized"` -> `"1"` — on `Catalog::Load` of any legacy or fresh DB lacking this key, seeds `"public"` (`schema_id = 1`) plus any distinct non-`"public"` schema names already present on loaded tables/sequences (advancing `next_schema_id_` past them). Any transactional schema commit (`PrepareTxnOverlayCommit`) always emits `("meta:schemas_initialized", "1")` plus `"schema:1"` if `"public"` survives so an explicit `DROP SCHEMA public` never resurrects on reopen.
- `RenameSchemaInTxn` updates `schema_name` across all tables, indexes, sequences, and views in `old_name` AND rewrites `SERIAL` column `default_expr_sql` (`nextval('<quoted_schema>.<quoted_seq>'::regclass)`) for non-identity owned sequences on moved tables so subsequent `INSERT`s keep working cleanly.

#### Thread-Local `ScopedSearchPath` (`src/catalog/catalog.hpp`)
- Mirrors `ScopedCatalogTxnView`:
  ```cpp
  class ScopedSearchPath {
   public:
    explicit ScopedSearchPath(std::vector<std::string> path);
    ~ScopedSearchPath();
    [[nodiscard]] static const std::vector<std::string>& Current();
    // Default when no scope is active: {"$user", "public"}.
  };
  ```
- Effective schema expansion helper `Catalog::ResolveEffectiveSearchPath(bool include_implicit_pg_catalog = false) const -> std::vector<std::string>`:
  - Expands `"$user"` -> `"rocksql"`.
  - Filters out schemas that do not exist in `Catalog` (except `"pg_catalog"`).
  - Deduplicates preserving first occurrence.
  - When `include_implicit_pg_catalog` is true and `"pg_catalog"` is not already present, appends (for table/view lookup shadowing compatibility with existing `M4PgCatalogTest`) or prepends (for `current_schemas(true)`, matching PostgreSQL!).
- Resolution helpers on `Catalog`:
  - `ResolveCreationSchema(std::string_view explicit_schema) const -> Result<std::string>`:
    - Rejects `"pg_catalog"` (`0A000`), validates explicit schema exists (`3F000`), or picks the first existing non-`pg_catalog` schema on `ScopedSearchPath::Current()` (`3F000` if none).
  - `ResolveExistingRelationSchema(...)` / `LookupTableOrView(explicit_schema, name)`:
    - Explicit schema: validates schema exists (`3F000`, except `"pg_catalog"`), looks up exact `(schema, name)`.
    - Unqualified: walks active `ScopedSearchPath::Current()` in order (checking each existing schema for a table, view, or sequence — and checking virtual `pg_catalog` at its explicit position if listed, or after user schemas as fallback if not listed!).
  - `RelationNameExistsLocked(schema, name, overlay)` updated to include **views** (`views_by_name_` + `overlay->state.view_name_overrides`) so tables, views, sequences, indexes, and explicit PKs share one collision-free schema relation namespace!
- Transactional overlay methods on `Catalog` (all staged inside `TxnCatalogOverlay`, with full `SAVEPOINT` / `ROLLBACK` / atomic `PrepareTxnOverlayCommit` / `ApplyTxnOverlayCommit` support):
  - `CreateSchemaInTxn(schema_name, if_not_exists, txn_id, sp_depth)`
  - `DropSchemaInTxn(schema_name, if_exists, txn_id, sp_depth)` (caller handles `RESTRICT` / `CASCADE` object drops first, or `DropSchemaInTxn` verifies empty)
  - `RenameSchemaInTxn(old_name, new_name, txn_id, sp_depth)` (atomically rewrites `schema_name` on all tables, indexes, sequences, and views in `old_name`)
  - `CreateViewInTxn(CreateViewRequest, txn_id, sp_depth)` (handles both `CREATE VIEW` and `CREATE OR REPLACE VIEW`)
  - `DropViewInTxn(schema, name, if_exists, txn_id, sp_depth)`
  - `RenameViewInTxn(schema, old_name, new_name, txn_id, sp_depth)`
  - Dependency lookup helpers:
    - `ListDependentViewsOfTable(uint32_t table_id) const`
    - `ListDependentViewsOfTableColumn(uint32_t table_id, uint32_t col_id) const`
    - `ListDependentViewsOfView(uint32_t view_id) const`
    - `ListViewsInSchema(std::string_view schema) const`
    - `ListTablesInSchema(std::string_view schema) const`
    - `ListSequencesInSchema(std::string_view schema) const`
    - `ListSchemas() const` / `GetSchema(std::string_view name) const` / `GetSchemaOid(std::string_view name) const`
    - `GetView(std::string_view schema, std::string_view name) const` / `GetViewById(uint32_t view_id) const` / `ListViews() const`

### 2.3 Parser (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`)
- New `StmtKind`s:
  - `CREATE_SCHEMA`: `CreateSchemaStmt { std::string schema_name; bool if_not_exists; }` (from `PgQuery__CreateSchemaStmt`; reject `authrole != nullptr`, `n_schema_elts > 0`, or empty `schemaname` with `0A000` / `42601`).
  - `DROP_SCHEMA`: `DropSchemaStmt { std::vector<std::string> schema_names; bool if_exists; bool cascade; }` (from `PgQuery__DropStmt` with `remove_type == OBJECT_SCHEMA`; note `objects[i]` are `NODE_STRING` nodes and multi-target drops are allowed).
  - `ALTER_SCHEMA`: `AlterSchemaStmt { std::string old_name; std::string new_name; }` (from `PgQuery__RenameStmt` with `rename_type == OBJECT_SCHEMA`; note `stmt.relation == nullptr` and old schema name lives in `stmt.subname` — handle before the `relation == nullptr` guard in `ParseRenameStmt`).
  - `CREATE_VIEW`: `CreateViewStmt { std::string schema_name; std::string view_name; bool or_replace; std::vector<std::string> col_names; std::unique_ptr<SelectStmt> query; std::string query_sql; }` (from `PgQuery__ViewStmt`; reject `n_options > 0`, `with_check_option != UNDEFINED`, and `view->relpersistence == 't'` (`TEMP VIEW`) with `0A000`; canonically deparse `ViewStmt.query` into `query_sql` via `pg_query__parse_result__pack` + `pg_query_deparse_protobuf` — already linked in `libpg_query.a`).
  - `DROP_VIEW`: `DropViewStmt { std::vector<TableRef> targets; bool if_exists; bool cascade; }` (from `PgQuery__DropStmt` with `remove_type == OBJECT_VIEW`; allow multi-target `DROP VIEW v1, v2`).
  - `ALTER_VIEW`: `AlterViewStmt { std::string schema_name; std::string view_name; bool if_exists; std::string new_name; }` (from `PgQuery__RenameStmt` with `rename_type == OBJECT_VIEW`, forwarding `missing_ok` -> `if_exists`).
- Extend `SetGucStmt`:
  - Lift the `args.size() != 1` rejection in `ParseVariableSetStmt` for `search_path`, populating `std::vector<std::string> value_list` for multi-argument `SET search_path = a, b, c` (and splitting single-string `SET search_path = 'a, b'` in `Session::ExecuteSetGuc`).

### 2.4 Binder & View Expansion (`src/binder/`)
- **Relation Lookup & View Expansion (`bind_select.cpp`)**:
  - Track `ViewExpandState` inside `BindContext` (active `expanding_view_ids` set + `depth`, rejecting depth > 32 with `54001` or cycle with `42P16`).
  - **Dependency collection for `CREATE [OR REPLACE] VIEW`**:
    - Record `direct_base_tables: unordered_map<uint64_t, std::shared_ptr<const TableCatalogEntry>>` (`table_index -> TableCatalogEntry`) and `direct_dep_view_ids` ONLY when binding at view-definition depth 0 (not inside expanded nested views).
    - After binding the view's `BoundSelect`, walk it with `VisitBoundSelectExprs` + `VisitBoundExpr` (stopping recursion at expanded nested-view `BoundSubqueryTableRef`s) to extract every `(table_id, col_id)` referenced by any `BoundColumnRefExpr` / `BoundOuterColRefExpr` matching `direct_base_tables`. This automatically covers `SELECT *`, `SELECT t.*`, `JOIN ... USING`, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, CTEs, and correlated subqueries (`SELECT COUNT(*) FROM t` records `table_id` in `dep_table_ids` with empty `dep_table_cols`).
  - In `BindCatalogOrVirtualTable`:
    1. Check `tr.schema_name == "pg_catalog"` -> `LookupVirtualCatalogTable`.
    2. Resolve relation via `Catalog::ResolveRelation(tr.schema_name, tr.table_name)`:
       - Base table -> `BoundBaseTableRef`.
       - View -> push `ScopedSearchPath(view->created_search_path)`, check `expanding_view_ids` & depth, parse `view->query_sql` via `Parser::Parse`, bind inner `SelectStmt` with `cte_scope = nullptr`, `parent_ctx = nullptr`, `params = nullptr` (preventing outer CTE / correlated / `$n` parameter leakage!), register `TableBinding{view->schema_name, view->view_name, tr.alias, rel_cols, table_index}` (so unaliased `SELECT s.v.*` and `SELECT s.v.col` work!), and return `BoundSubqueryTableRef` with `alias = tr.alias.empty() ? view->view_name : tr.alias`.
       - Virtual `pg_catalog` table (when unqualified and found at `pg_catalog` position in search path or fallback) -> `BoundVirtualTableRef`.
       - Sequence -> reject with `42809 WRONG_OBJECT_TYPE`.
  - In `BindCreateView`: coerce untyped `SQL_NULL` output columns to `TEXT`, reject duplicate column names (`42701`), reject `col_names.size() > select_list.size()` (`42601`), and reject `$n` parameters (`42P18` / `0A000`).
  - Update ALL remaining hardcoded `"public"` lookup sites: `ResolveRegclassLiteral` (`bind_expr.cpp` — also resolve views -> `PgViewOid`), `sequence_functions.cpp` (`ParseQualifiedIdentifier`, `ResolveSequenceArg`, `EvalPgGetSerialSequenceRow`), and `RejectVirtualCatalogWrite` (`binder.cpp`).
  - Reject DML on views (`INSERT`/`UPDATE`/`DELETE`/`TRUNCATE`/`ANALYZE`) with `0A000`, and wrong-object-type DDL (`DROP TABLE v`, `DROP VIEW t`, `ALTER TABLE v`, `ALTER VIEW t`, `CREATE INDEX ON v`) with `42809`.

### 2.5 MDL & Concurrency (`src/server/mdl_extractor.cpp`, `src/server/session_ddl.cpp`)
- **Single Relation Domain for Tables & Views + New `SCHEMA` Domain**:
  - Add ONLY `MdlObjectDomain::SCHEMA = 0` strictly ahead of `TABLE < INDEX < SEQUENCE`, mapped to `LockResourceKind::OBJECT` + `LockManager::EncodeSchemaMdlKey(schema)` (`"\x00mdl:sch:" + schema`, `table_id = 0`).
  - Tables AND views share `MdlObjectDomain::TABLE` (`LockResourceKind::RELATION`, `EncodeTableMdlKey(schema, name)`, with `table_id = 0` for views so `pg_locks` never emits a bogus `PgTableOid`) — eliminating `CREATE TABLE s.x` vs `CREATE VIEW s.x` races and `TABLE <-> VIEW` AB-BA cycles!
  - All object creation/rename DDL (`CREATE TABLE/VIEW/SEQUENCE/INDEX`, `CTAS`, `ALTER TABLE/VIEW RENAME`) acquires `SHARE` MDL on target `SCHEMA(s)` (strictly before `TABLE`/`INDEX`/`SEQUENCE`) so concurrent `DROP SCHEMA` / `ALTER SCHEMA RENAME` (`EXCLUSIVE` on `SCHEMA(s)`) serializes cleanly.
  - Route `SELECT`, `EXPLAIN`, `CREATE_TABLE_AS`, `CREATE_VIEW`, and DML subqueries through `AcquireClosureMdl` whenever any referenced relation resolves to a view (expanding transitive `dep_view_ids` + `dep_table_ids` + their schemas `SHARE`) or when unqualified names must resolve under `ScopedSearchPath` via peek-sort-lock-verify!
  - Extend `ALTER TABLE` closure MDL to also cover `RENAME_TABLE` and `RENAME_COLUMN` (locking dependent views `SHARE`), and `DROP TABLE` / `DROP VIEW` / `DROP SCHEMA` closure MDL to lock transitive dependent views (`EXCLUSIVE` for `CASCADE`, `SHARE` for `RESTRICT`).

### 2.6 Session Execution & GUC (`src/server/session*.cpp`)
- `SessionGucs` gains `std::vector<std::string> search_path = {"$user", "public"};`.
- `Session::Execute`, `Session::Parse`, `Session::ExecutePortal` install `ScopedSearchPath(gucs_.effective.search_path)` around MDL extraction, binding, planning, and execution.
- Add all 6 new `StmtKind`s (`CREATE/DROP/ALTER SCHEMA`, `CREATE/DROP/ALTER VIEW`) to `UsesUnifiedTransactionalDdl`, `session.cpp`'s DDL / read-only-txn (`25006`) dispatch helpers, and Extended Query `Session::Parse`.

### 2.7 Live `pg_catalog` & Scalar Functions (`src/catalog/pg_catalog/`, `src/function/pg_catalog_functions.cpp`)
- `PgViewOid(uint32_t view_id) = 200'000'000LL + view_id`
- `PgSchemaOid(uint32_t schema_id)` (`"pg_catalog" -> 11`, `"public" -> 2200`, user schemas -> `300'000'000LL + schema_id`)
- `pg_namespace` moved to `live_tables.cpp` (dynamic from `catalog->ListSchemas()` + `pg_catalog`).
- `pg_class`: emits views (`relkind = 'v'`, `relam = 0`, `relhasindex = false`, `relnatts = view.columns.size()`, `relreplident = "n"`), and uses `catalog->GetSchemaOid(schema_name)` for every relation.
- `pg_attribute`: emits columns for views (`attrelid = PgViewOid(view.view_id)`, `attnotnull = false`, `atthasdef = false`).
- `pg_views`: new live virtual table (`schemaname`, `viewname`, `viewowner`, `definition`).
- `FormatPgViewDef(const Catalog&, int64_t view_oid)` + SQL scalar function `pg_get_viewdef(oid [, pretty])`.
- **Volatility fix**: Mark `current_schema`, `current_schemas`, `pg_table_is_visible`, and `pg_get_viewdef` all as `FunctionVolatility::CATALOG_DEPENDENT` (NEVER `IMMUTABLE`, which `ConstantFold` evaluates with `ctx = nullptr`).
- `current_schema()` -> returns first existing schema on active `ScopedSearchPath::Current()` (ignoring *implicit* `pg_catalog`, returning `"pg_catalog"` if explicitly placed first, or `NULL` if no schema on path exists).
- `current_schemas(include_implicit BOOLEAN)` -> returns PG array text `{...}` of existing schemas on active `search_path` (with `pg_catalog` prepended when `include_implicit == true` and not explicitly listed).
- `pg_table_is_visible(oid)` -> resolves `(schema, name)` for tables, views, sequences, AND indexes (`PgIndexOid`/`PgPkIndexOid`), returning `true` iff `schema` is on the active search path AND no earlier schema on the path shadows `name`!

---

## 3. Testing Strategy
1. **Unit Tests (`tests/unit/p2_2c_schema_view_overlay_test.cpp`, `parser_test.cpp`, `mdl_extractor_test.cpp`)**:
   - Schema & View catalog JSON persistence, reopen, `TxnCatalogOverlay` savepoint/rollback/commit, cross-namespace collision (`table` vs `view` vs `sequence` vs `PK`), `ScopedSearchPath` resolution.
   - Parser tests for `CREATE/DROP/ALTER SCHEMA`, `CREATE [OR REPLACE] / DROP / ALTER VIEW`, `SET search_path = a, b` / `'a, b'` / `DEFAULT` / `RESET` / `SHOW`.
   - MDL extractor tests for schema/view DDL and canonical lock ordering.
2. **Integration Tests (`tests/integration/p2_2c_view_schema_search_path_test.cpp`, `m4_pg_catalog_test.cpp`)**:
   - Multi-schema lifecycle (`CREATE/DROP/ALTER SCHEMA`, `IF EXISTS`/`IF NOT EXISTS`, `RESTRICT` vs `CASCADE`, reserved `pg_*` rejection, transactional `BEGIN ... ROLLBACK` & `SAVEPOINT`, RocksDB reopen).
   - `search_path`: `SET SESSION/LOCAL`, `RESET`, `SAVEPOINT` unwinding, `"$user"` skip, shadowing across schemas, `CREATE TABLE/VIEW/SEQUENCE` in first existing schema, `nextval`/`regclass`, `current_schema()`, `current_schemas(bool)`, `pg_table_is_visible(oid)`.
   - `VIEW`: simple, column aliases, `JOIN`/agg/CTE/subquery, nested views (3+ levels), `CREATE OR REPLACE VIEW` (adding trailing col allowed, dropping/renaming/type-change rejected `42P16`, cycle rejected), `search_path` isolation after caller switches `search_path`, Optimizer predicate pushdown / index scan through view (`EXPLAIN`), DML on view rejected `0A000`, `DROP TABLE/VIEW/SCHEMA` `RESTRICT` (`2BP01`) vs `CASCADE`, `ALTER TABLE` (`DROP COLUMN`, `ALTER COLUMN TYPE`, `RENAME TABLE/COLUMN`) dependency checks, `ALTER VIEW RENAME`, wrong-object-type `42809`, concurrent `SELECT` on view vs `DROP VIEW`/`DROP TABLE` MDL serialization, and RocksDB restart persistence.
   - `pg_catalog`: `pg_namespace`, `pg_class` (`relkind='v'`), `pg_attribute`, `pg_views`, `pg_get_viewdef(oid)`, disjoint OID ranges.
3. **Live PG Wire E2E (`tests/e2e/test_m4_ecosystem.py`)**:
   - End-to-end `psycopg3` wire test exercising `CREATE/DROP/ALTER SCHEMA`, `SET search_path`, `CREATE OR REPLACE VIEW`, nested views, `DROP ... CASCADE`, `pg_views` / `pg_namespace` / `pg_get_viewdef` / `current_schema()` / `pg_table_is_visible()`, and transactional DDL rollback over live PostgreSQL v3 protocol.
