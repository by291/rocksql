# Phase 2.2c Implementation Plan: `VIEW`, Multi-Schema & `search_path`

**Design Spec:** `docs/superpowers/specs/2026-12-01-p2-2c-view-multi-schema-search-path-design.md`  
**Branch:** `main` (incremental commits per task, zero warnings `-Wall -Wextra -Wpedantic`, 100% pass across `-LE e2e` and `-L e2e`)

---

### Task 1: Schema & View Catalog Metadata, Persistence, `ScopedSearchPath`, and Transactional Overlay
**Files:**
- `src/common/status.hpp` (`INVALID_SCHEMA_NAME` `3F000`, `DUPLICATE_SCHEMA` `42P06`, `RESERVED_NAME` `42939`, `WRONG_OBJECT_TYPE` `42809`)
- `src/catalog/catalog_types.hpp` (`SchemaCatalogEntry`, `ViewCatalogEntry`, `CreateViewRequest`)
- `src/catalog/catalog.hpp`, `src/catalog/catalog_internal.hpp`, `src/catalog/catalog.cpp`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_sequence.cpp`, `src/catalog/catalog_txn_overlay.cpp`
- `src/txn/txn_manager.cpp` (persist `seq:next_schema_id` & `seq:next_view_id` in `ExecuteBarrierDdlCommit`)
- `tests/unit/p2_2c_schema_view_overlay_test.cpp` (register in `CMakeLists.txt`)

**Deliverables:**
- `SchemaCatalogEntry` (`schema:<id>`, `"meta:schemas_initialized"`, legacy DB upgrade, `public` `schema_id = 1`) and `ViewCatalogEntry` (`view:<id>`, `dep_table_ids`, `dep_view_ids`, `dep_table_cols`).
- Thread-local `ScopedSearchPath` + `ResolveEffectiveSearchPath`, `ResolveCreationSchema`, `ResolveRelation`, `ResolveTable`, `ResolveView`, `ResolveSequence`, `ResolveIndex`.
- Transactional overlay ops: `CreateSchemaInTxn`, `DropSchemaInTxn`, `RenameSchemaInTxn` (rewriting `SERIAL` `default_expr_sql`), `CreateViewInTxn` (supporting `OR REPLACE` compatibility validation), `DropViewInTxn`, `RenameViewInTxn`, dependency lookup helpers, and shared relation namespace (`RelationNameExistsLocked` including views).
- Unit tests covering JSON persistence, reopen (including `DROP SCHEMA public` non-resurrection), savepoints/rollback, cross-namespace collision, and `ScopedSearchPath`.

---

### Task 2: Parser (`SCHEMA` / `VIEW` DDL + Multi-Arg `SET search_path`) & `SCHEMA`/View-Closure MDL
**Files:**
- `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`
- `src/txn/lock_manager.hpp`, `src/txn/lock_manager.cpp` (`EncodeSchemaMdlKey`)
- `src/server/mdl_extractor.hpp`, `src/server/mdl_extractor.cpp` (`MdlObjectDomain::SCHEMA = 0` ahead of `TABLE < INDEX < SEQUENCE`; single `TABLE`/`RELATION` domain for tables & views)
- `src/server/session_ddl.cpp` (closure MDL for `SELECT`/DML/`CTAS`/`CREATE VIEW` view expansion, `DROP/ALTER SCHEMA`, `DROP/ALTER VIEW`, `DROP TABLE`, `ALTER TABLE` view dependencies)
- `tests/unit/parser_test.cpp`, `tests/unit/mdl_extractor_test.cpp`

**Deliverables:**
- Parse `CREATE/DROP/ALTER SCHEMA`, `CREATE [OR REPLACE] / DROP / ALTER VIEW` (deparsing `ViewStmt.query` via `pg_query_deparse_protobuf`), and multi-arg `SET search_path = a, b`.
- `SCHEMA < TABLE < INDEX < SEQUENCE` canonical MDL ordering + peek-sort-lock-verify for `search_path` and transitive view closures.

---

### Task 3: Session `search_path` GUC & Binder View Expansion / Multi-Schema Resolution
**Files:**
- `src/server/session.hpp`, `src/server/session_guc.cpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`
- `src/binder/binder_internal.hpp`, `src/binder/binder.hpp`, `src/binder/binder.cpp`, `src/binder/bind_select.cpp`, `src/binder/bind_expr.cpp`
- `src/function/sequence_functions.cpp`

**Deliverables:**
- `SessionGucs::search_path` (`SET [SESSION|LOCAL] search_path`, `RESET`, `SHOW`, savepoint unwinding) + `ScopedSearchPath` installed across `Execute`, `Parse`, `ExecutePortal`.
- Full `Binder` resolution via `ScopedSearchPath`: base tables, inline `VIEW` expansion (`BoundSubqueryTableRef`, `TableBinding{schema, view_name, alias}` for `s.v.*`, cycle/depth `54001`, `cte_scope/parent_ctx/params = nullptr`), `Binder::BindCreateView` (walking final `BoundSelect` via `VisitBoundSelectExprs` + `VisitBoundExpr` for exact `dep_table_ids`/`dep_view_ids`/`dep_table_cols`), `ResolveRegclassLiteral`, `sequence_functions.cpp`, DML-on-view `0A000`, wrong-object-type `42809`.

---

### Task 4: Transactional Schema & View DDL Execution + `DROP`/`ALTER TABLE` View Dependencies
**Files:**
- `src/server/session_ddl.cpp` (`CREATE/DROP/ALTER SCHEMA`, `CREATE [OR REPLACE]/DROP/ALTER VIEW`, `DROP TABLE` view dependency `RESTRICT`/`CASCADE`)
- `src/server/session_alter_table.cpp` (`DROP COLUMN`, `ALTER COLUMN TYPE`, `RENAME TABLE`, `RENAME COLUMN` view dependency enforcement)
- `src/server/session.cpp`, `src/server/session_extended.cpp` (DDL/read-only-txn/Extended-Query `Parse` wiring for all 6 new `StmtKind`s)
- `tests/integration/p2_2c_view_schema_search_path_test.cpp` (register in `CMakeLists.txt`)

**Deliverables:**
- Full transactional execution of all 6 DDL statements (standalone + `BEGIN ... COMMIT/ROLLBACK/SAVEPOINT`).
- Complete dependency audit & `CASCADE` across `DROP SCHEMA`, `DROP TABLE`, `DROP VIEW`, and `ALTER TABLE`.
- Comprehensive embedded integration tests covering multi-schema, `search_path`, nested views, `OR REPLACE`, CBO pushdown/index scan through views (`EXPLAIN`), `DROP`/`ALTER` dependencies, concurrent MDL serialization, and RocksDB reopen persistence.

---

### Task 5: Live `pg_catalog` (`pg_namespace`, `pg_class` `'v'`, `pg_attribute`, `pg_views`, `pg_get_viewdef`, `current_schema`, `current_schemas`, `pg_table_is_visible`)
**Files:**
- `src/catalog/pg_catalog_virtual.hpp` (`PgViewOid` `200M`, `PgSchemaOid` `300M`)
- `src/catalog/pg_catalog/static_tables.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp`
- `src/function/pg_catalog_functions.cpp` (`CATALOG_DEPENDENT` volatility for `current_schema`, `current_schemas`, `pg_table_is_visible`, `pg_get_viewdef`)
- `tests/integration/m4_pg_catalog_test.cpp`

**Deliverables:**
- Dynamic `pg_namespace`, view rows in `pg_class`/`pg_attribute`, live `pg_views`, `pg_get_viewdef(oid [, pretty])`, `current_schema()`, `current_schemas(bool)`, `pg_table_is_visible(oid)` (across tables, views, sequences, indexes), and OID disjointness tests.

---

### Task 6: Live PG Wire E2E Tests, Whole-Branch `pro` Review & Roadmap Update
**Files:**
- `tests/e2e/test_m4_ecosystem.py`
- `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 2 Item 2 once 2.2c passes 100%)

**Deliverables:**
- `psycopg3` wire E2E suite covering schemas, `search_path`, views, `CASCADE`, and `pg_catalog` introspection.
- Fresh `pro` subagent whole-branch code review (`a27ebfa..HEAD`), fixing all findings + regression tests, 0 compiler warnings, 100% `-LE e2e` + 100% `-L e2e` pass, and marking Phase 2 Item 2 (`[x]`) complete in the roadmap!
