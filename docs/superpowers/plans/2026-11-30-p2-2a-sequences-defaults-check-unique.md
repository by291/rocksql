# Phase 2.2a: `SEQUENCE / SERIAL / IDENTITY`, `DEFAULT`, `CHECK` & `CREATE TABLE UNIQUE` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL-compatible `SEQUENCE` (`CREATE/ALTER/DROP`, `nextval`/`currval`/`setval`/`lastval`, `pg_get_serial_sequence`), `SERIAL`/`BIGSERIAL`/`SMALLSERIAL`, `GENERATED {ALWAYS|BY DEFAULT} AS IDENTITY` (with `OVERRIDING`), column `DEFAULT` expressions (`DEFAULT VALUES`, `VALUES (DEFAULT)`, `SET col = DEFAULT`), `CHECK` constraints (`23514`), `CREATE TABLE ... UNIQUE` constraints, and live `pg_catalog` (`pg_class`, `pg_attribute`, `pg_attrdef`, `pg_constraint`, `pg_get_expr`, `pg_get_constraintdef`).

**Architecture:** We deliver Phase 2.2a in 6 compilable, TDD-verified tasks: (1) SQLSTATEs and `Catalog` sequence/default/check/unique-constraint metadata, `cf_meta` JSON & chunked `seq_val` persistence, transactional DDL overlay, and `2BP01` dependency guards; (2) Parser, AST, `ast::FormatExpr` / `Parser::ParseExpr` round-trip formatter, and canonical `TABLE < INDEX < SEQUENCE` peek-sort-lock-verify MDL; (3) `VOLATILE` per-row vectorized evaluation fix in `ExpressionExecutor`, sequence scalar functions (`nextval`/`currval`/`setval`/`lastval`/`pg_get_serial_sequence`), `SessionSequenceState`, `::regclass` sequence resolution, and `CREATE/ALTER/DROP SEQUENCE` execution; (4) `CREATE TABLE` validation & expansion plus DML `DEFAULT` / `IDENTITY` / `CHECK` binding, planning, post-bind sequence MDL, and execution (`PhysicalInsert` / `PhysicalUpdate`); (5) live `pg_catalog` views (`pg_class`, `pg_attribute`, `pg_attrdef`, `pg_constraint`) and real `pg_get_expr`/`pg_get_constraintdef`; (6) live `psycopg3` wire E2E tests and full-suite verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), RocksDB (`cf_meta`), `libpg-query` Protobuf, `nlohmann::json`, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-30-p2-2a-sequences-defaults-check-unique-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-30-p2-2a-sequences-defaults-check-unique-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Preserve backward compatibility for existing `cf_meta` table JSON payloads (`default_expr_sql`, `identity`, `identity_seq_id`, `check_constraints`, `is_constraint` all default cleanly when absent).
- Preserve zero overhead for tables without `DEFAULT`, `IDENTITY`, or `CHECK` constraints, and unchanged `EXPLAIN` output when `check_constraints` is empty.
- Preserve strict lock hierarchy (`LockManager::State::mu` leaf outside `Catalog`; `cache_mu_ -> [Active Leader Role] -> meta_seq_persist_mu_`; `cache_mu_ -> seq_mu_`) and canonical MDL order (`TABLE < INDEX < SEQUENCE`).
- 100% pass across all unit, integration, `sqllogictest`, and wire E2E suites.

## Review Focus

1. **Vectorized `VOLATILE` scalar evaluation on multi-row batches**: `INSERT INTO t(v) SELECT v FROM src` (or `UPDATE` with `SET x = nextval('s')`) where `nextval('s')` has a constant literal argument MUST evaluate once per row (emitting `FLAT` distinct values `1..N`), never collapsing to `VectorType::CONSTANT` (pinned in Task 3 & Task 4).
2. **Transactional `ALTER SEQUENCE` + `RESTART` vs. non-transactional `nextval`/`setval` & `__int128` boundary math**: `BEGIN; ALTER SEQUENCE s MAXVALUE 1000 RESTART WITH 500; ROLLBACK;` must roll back both `MAXVALUE` and `RESTART`; `ALTER SEQUENCE` tightening `[min, max]` without valid `RESTART` must fail `22023`; committed `nextval` must NOT roll back on `ROLLBACK`; `INT8` min/max (`INT64_MIN`/`INT64_MAX`) increments and `CYCLE` wrapping must never trigger signed overflow UB (pinned in Task 1 & Task 3).
3. **Cross-object MDL (`TABLE < INDEX < SEQUENCE`) & `2BP01` dependency guards**: Concurrent `DROP TABLE t` vs `ALTER/DROP SEQUENCE t_id_seq` vs `INSERT INTO t DEFAULT VALUES` must serialize cleanly via peek-sort-lock-verify + post-bind `SHARE` sequence MDL with zero AB-BA deadlocks; `DROP SEQUENCE` on owned sequences, `ALTER SEQUENCE OWNED BY` on `IDENTITY` sequences, and `DROP INDEX` on `CREATE TABLE ... UNIQUE` constraints must fail with `2BP01`, while `DROP TABLE` cascades owned sequences cleanly (pinned in Task 1, Task 2 & Task 4).
4. **`CHECK` evaluation order vs `ON CONFLICT` & three-valued logic**: Invalid proposed rows must fail with `23514` BEFORE `ON CONFLICT` probing (even under `ON CONFLICT DO NOTHING`); `DO UPDATE` rows must also enforce `CHECK` before writes; `NULL` `CHECK` results must pass; `PhysicalUpdate` fast path and spilled slow path must both enforce `CHECK` before `EmitOrBufferRow` (pinned in Task 4).
5. **`pg_catalog` & `::regclass` fidelity without breaking `ON CONFLICT ON CONSTRAINT`**: Sequences appear in `pg_class` (`relkind='S'`, `PgSequenceOid`) and resolve via `'seq'::regclass`; `pg_attribute.{atthasdef, attidentity}`, `pg_class.relchecks`, `pg_attrdef`, `pg_constraint` (`p`/`u`/`c`), `pg_get_expr`, and `pg_get_constraintdef` return real definitions; standalone `CREATE UNIQUE INDEX` does not appear in `pg_constraint` while `ON CONFLICT ON CONSTRAINT <unique_idx>` keeps passing (pinned in Task 5 & Task 6).

---

### Task 1: SQLSTATEs, Catalog Sequence/Default/Check/Unique Metadata, Persistence & Transactional Overlay

**Files:**
- Modify: `src/common/status.hpp`
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/catalog_internal.hpp`
- Modify: `src/catalog/catalog_codec.hpp`
- Modify: `src/catalog/catalog_codec.cpp`
- Modify: `src/catalog/catalog.hpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/catalog/catalog_txn_overlay.cpp`
- Modify: `src/txn/txn_manager.cpp` (persist monotonic `seq:next_seq_id` inside `ExecuteBarrierDdlCommit`)
- Modify: `CMakeLists.txt` (register `tests/unit/p2_2a_catalog_sequence_test.cpp`)
- Create: `tests/unit/p2_2a_catalog_sequence_test.cpp`

**Interfaces:**
- Produces:
  - `SqlState::{CHECK_VIOLATION, SEQUENCE_GENERATOR_LIMIT_EXCEEDED, DEPENDENT_OBJECTS_STILL_EXIST, DATATYPE_MISMATCH, GENERATED_ALWAYS, OBJECT_NOT_IN_PREREQUISITE_STATE}`
  - `IdentityKind`, `CheckConstraintDef`, `ColumnDef::{default_expr_sql, identity, identity_seq_id}`, `IndexCatalogEntry::is_constraint`
  - `SequenceCatalogEntry`, `CreateSequenceRequest`, `AlterSequenceRequest`, `DropSequenceRequest`, `CreateTableUniqueSpec`, `CreateTableAutoSeqSpec`
  - `Catalog::{CreateSequence, AlterSequence, DropSequence, CreateSequenceInTxn, AlterSequenceInTxn, DropSequenceInTxn, GetSequence, GetSequenceById, ListSequences, ListOwnedSequences, NextVal, SetVal}`

- [ ] **Step 1: Register `tests/unit/p2_2a_catalog_sequence_test.cpp` in `CMakeLists.txt` and write failing unit tests** *(Review Focus #2, #3)*
  - Test `SequenceCatalogEntry` + extended `TableCatalogEntry` JSON serialization/deserialization (including legacy JSON backward compatibility).
  - Test `CreateSequence` / `AlterSequence` / `DropSequence` bounds validation (`22023`), `INT4`/`INT8` min/max `__int128` overflow-safe stepping, `CYCLE` vs `2200H`, `SetVal(seq, val, true/false)`, chunked `cf_meta` persistence and crash/restart recovery (`Catalog::Load`).
  - Test transactional `CreateSequenceInTxn` / `AlterSequenceInTxn` (`RESTART` + `MAXVALUE` rollback & savepoint restoration), `AlterSequence` tightening bounds without valid `RESTART` (`22023`), atomic `CreateTable[InTxn]` with `unique_constraints` (`is_constraint=true`) + `auto_sequences` (`SERIAL`/`IDENTITY`), `DropTable` cascading owned sequences, and `2BP01` guards on `DropSequence`, `DropIndex(is_constraint=true)`, and `AlterSequence OWNED BY` on an identity sequence.
- [ ] **Step 2: Build `rocksql_unit_tests` and verify RED**
  - Run: `cmake --build build --target rocksql_unit_tests -j` (fails to compile missing symbols/methods).
- [ ] **Step 3: Implement SQLSTATEs, Catalog types/codec, runtime sequence allocator, transactional overlay & `TxnManager` `min_next_seq_id` barrier persistence**
  - Implement all structs, JSON codec updates, `Catalog` sequence CRUD + `NextVal`/`SetVal`, overlay staging (`created_sequences`, `altered_sequences`, `dropped_sequences`, `staged_seq_runtime`), atomic `CreateTable` index/sequence synthesis, `DropTable` cascade cleanup, and `2BP01` guards.
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `cmake --build build -j`
  - Run: `./build/rocksql_unit_tests '--gtest_filter=P22aCatalogSequenceTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/unit/p2_2a_catalog_sequence_test.cpp
  git commit -m "feat(catalog): add sequences, default/check/unique metadata, persistence, and transactional overlay"
  ```

---

### Task 2: Parser, AST, Canonical Expression Formatter (`ast::FormatExpr` / `Parser::ParseExpr`) & Canonical Sequence MDL

**Files:**
- Modify: `src/parser/ast.hpp`
- Create: `src/parser/ast_format.cpp`
- Modify: `src/parser/parser.hpp`
- Modify: `src/parser/parse_expr.cpp`
- Modify: `src/parser/parse_stmt.cpp`
- Modify: `src/txn/lock_manager.hpp`
- Modify: `src/txn/lock_manager.cpp`
- Modify: `src/server/mdl_extractor.hpp`
- Modify: `src/server/mdl_extractor.cpp`
- Modify: `src/server/session_ddl.cpp` (`AcquireDropTableMdl`, `AcquireSequenceMdl`, `AcquireMdlTargets` sequence key encoding)
- Modify: `CMakeLists.txt` (add `src/parser/ast_format.cpp`)
- Modify: `tests/unit/parser_test.cpp`
- Modify: `tests/unit/mdl_extractor_test.cpp`

**Interfaces:**
- Consumes: `IdentityKind`, `Catalog::ListOwnedSequences`, `Catalog::GetSequence` from Task 1.
- Produces:
  - `ast::DefaultExpr`, `ast::OverridingKind`, `ast::SequenceOptions`, `ast::CreateSequenceStmt`, `ast::AlterSequenceStmt`, `ast::DropSequenceStmt`, `ast::CheckConstraintSpec`, `ast::UniqueConstraintSpec`, extended `ast::ColumnSpec` / `ast::CreateTableStmt` / `ast::InsertStmt`
  - `ast::FormatExpr(const ast::Expr&)` and `Parser::ParseExpr(std::string_view)`
  - `LockManager::EncodeSequenceMdlKey(norm_schema, seq_name)` and `MdlObjectDomain::{TABLE, INDEX, SEQUENCE}` with peek-sort-lock-verify in `session_ddl.cpp`

- [ ] **Step 1: Add failing unit tests in `tests/unit/parser_test.cpp` and `tests/unit/mdl_extractor_test.cpp`** *(Review Focus #3)*
  - Parser: `CREATE/ALTER/DROP SEQUENCE` with all options (`AS integer|bigint`, `INCREMENT`, `MINVALUE`/`NO MINVALUE`, `MAXVALUE`/`NO MAXVALUE`, `START`, `RESTART`, `CACHE`, `[NO] CYCLE`, `OWNED BY`), `SERIAL`/`BIGSERIAL`/`SMALLSERIAL`, `GENERATED {ALWAYS|BY DEFAULT} AS IDENTITY [(opts)]`, `DEFAULT <expr>`, `CHECK (<expr>)`, `UNIQUE`, `INSERT ... DEFAULT VALUES`, `INSERT ... OVERRIDING {SYSTEM|USER} VALUE`, `VALUES (DEFAULT)`, `UPDATE SET col = DEFAULT`, rejection of `NOT VALID` / `NO INHERIT` / `NULLS NOT DISTINCT` / `GENERATED ALWAYS AS (expr) STORED` with `0A000`.
  - Round-trip tests for `ast::FormatExpr` + `Parser::ParseExpr` across literals (with quotes/escapes/negative numbers/numeric/bool/null), identifiers, casts (`::regclass`, `CAST`), operators, `IS [NOT] NULL`, `CASE`, `COALESCE`, `nextval(...)`.
  - MDL: canonical ordering `TABLE < INDEX < SEQUENCE` across `CREATE/ALTER/DROP SEQUENCE` (`OWNED BY`), `CREATE TABLE` (named `UNIQUE`), `DROP TABLE` (owned sequences), and static `nextval('s')` / `nextval('s'::regclass)` calls.
- [ ] **Step 2: Build `rocksql_unit_tests` and verify RED**
- [ ] **Step 3: Implement AST extensions, `ast_format.cpp`, `Parser::ParseExpr`, `parse_expr.cpp` / `parse_stmt.cpp` grammar rules, `EncodeSequenceMdlKey`, `MdlExtractor`, and `session_ddl.cpp` peek-sort-lock-verify MDL**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `./build/rocksql_unit_tests '--gtest_filter=ParserTest.*:MdlExtractorTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/unit/parser_test.cpp tests/unit/mdl_extractor_test.cpp
  git commit -m "feat(parser,mdl): parse sequences, defaults, check/unique constraints, FormatExpr, and sequence MDL"
  ```

---

### Task 3: Sequence Scalar Functions, `VOLATILE` Per-Row Vectorized Eval, `::regclass` Sequences & Sequence DDL Execution

**Files:**
- Modify: `src/execution/exec_context.hpp` (`SessionSequenceState` + `seq_state` field)
- Modify: `src/execution/expression_executor.cpp` (never emit `VectorType::CONSTANT` for `FunctionVolatility::VOLATILE` when `count > 1`)
- Modify: `src/catalog/pg_catalog_virtual.hpp` (`PgSequenceOid`)
- Modify: `src/binder/bind_expr.cpp` (`ResolveRegclassLiteral` sequence OID resolution)
- Modify: `src/binder/bound_stmt.hpp` (`BoundCreateSequence`, `BoundAlterSequence`, `BoundDropSequence`)
- Modify: `src/binder/binder.cpp` (`BindCreateSequence`, `BindAlterSequence`, `BindDropSequence`)
- Create: `src/function/sequence_functions.cpp` (`nextval`, `currval`, `setval`, `lastval`, `pg_get_serial_sequence`)
- Modify: `src/function/function_registry.hpp`
- Modify: `src/function/function_registry.cpp`
- Modify: `src/server/session.hpp` (`SessionSequenceState seq_state_` member)
- Modify: `src/server/session.cpp` (thread `&seq_state_` into `ExecContext`, dispatch `CREATE/ALTER/DROP SEQUENCE`, handle `READ ONLY` check)
- Modify: `src/server/session_ddl.cpp` (`ExecuteCreateSequence`, `ExecuteAlterSequence`, `ExecuteDropSequence`)
- Modify: `CMakeLists.txt` (add `src/function/sequence_functions.cpp` and `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp`)
- Create: `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp`
- Modify: `tests/unit/function_registry_test.cpp` (if function count/list assertions exist)

**Interfaces:**
- Consumes: Task 1 `Catalog` sequence APIs; Task 2 sequence AST & MDL.
- Produces:
  - `PgSequenceOid(uint32_t seq_id) = 500'000'000LL + seq_id`
  - Registered `VOLATILE` scalar functions `nextval`, `currval`, `setval`, `lastval`, and `CATALOG_DEPENDENT` `pg_get_serial_sequence`
  - End-to-end SQL `CREATE/ALTER/DROP SEQUENCE` in `IDLE` and `IN_TXN` (with savepoints)

- [ ] **Step 1: Register `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp` and write failing test `SequenceDdlFunctionsConcurrencyAndTransactionalOverlay`** *(Review Focus #1, #2)*
  - Verify `CREATE/ALTER/DROP SEQUENCE` standalone & inside transactions (`COMMIT`, `ROLLBACK`, `SAVEPOINT`), `BEGIN; ALTER SEQUENCE s MAXVALUE 1000 RESTART WITH 500; ROLLBACK;` rolling back both bounds and counter, `nextval`/`currval`/`setval`/`lastval` (both string name and `'s'::regclass`), `55000` before `nextval`, `25006` in `READ ONLY` txn, `2200H` exhaustion vs `CYCLE`, non-transactional `nextval` across `ROLLBACK`, multi-session concurrency (distinct values across threads, session-isolated `currval`/`lastval`), and **multi-row `SELECT nextval('s') FROM generate_series(1, 10)` returning 10 distinct values `1..10`**!
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
- [ ] **Step 3: Implement `SessionSequenceState`, `VOLATILE` per-row evaluation in `ExpressionExecutor`, `sequence_functions.cpp`, `PgSequenceOid` + `::regclass`, Sequence Binder & Session DDL handlers**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `./build/rocksql_integration_tests '--gtest_filter=P22aSequencesDefaultsCheckUniqueTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/unit/function_registry_test.cpp tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp
  git commit -m "feat(sql): implement SEQUENCE DDL, volatile sequence functions, and per-row VOLATILE evaluation"
  ```

---

### Task 4: `CREATE TABLE` (`DEFAULT`/`CHECK`/`UNIQUE`/`SERIAL`/`IDENTITY`) & DML Default/Identity/Check Execution

**Files:**
- Modify: `src/binder/bound_stmt.hpp` (`BoundCheckConstraint`, `BoundInsert::{check_constraints, select_col_exprs}`, `BoundUpdate::check_constraints`)
- Modify: `src/binder/bind_expr.cpp` (reject stray `ast::DefaultExpr` with `42601`)
- Modify: `src/binder/binder.cpp` (`BindCreateTable` validation/auto-naming, `BindColumnDefaultExpr`, `BindInsert` `DEFAULT VALUES` / `VALUES (DEFAULT)` / `INSERT ... SELECT` omitted defaults / `OVERRIDING {SYSTEM|USER} VALUE` / `428C9`, `BindUpdate` & `ON CONFLICT DO UPDATE` `SET col = DEFAULT` / `428C9`, `CHECK` binding)
- Modify: `src/planner/logical_plan.hpp` (`check_constraints` on `LogicalInsert` / `LogicalUpdate`)
- Modify: `src/planner/logical_planner.cpp` (wrap `INSERT ... SELECT` child in full-width `LogicalProjection` evaluating omitted/overridden defaults; attach `check_constraints`)
- Modify: `src/optimizer/constant_folding.cpp` (fold `check_constraints` expressions)
- Modify: `src/planner/physical_plan.hpp` (`check_constraints` on `PhysicalInsertNode` / `PhysicalUpdateNode`)
- Modify: `src/planner/physical_planner.cpp` (lower `check_constraints` slots `0..user_col_count-1`)
- Modify: `src/planner/explain.cpp` (render `checks=N` only when non-empty)
- Modify: `src/execution/dml_operators.hpp` (`check_constraints_` on `PhysicalInsert` / `PhysicalUpdate`)
- Modify: `src/execution/operators/epq_helpers.hpp` (`EvaluateCheckConstraints`)
- Modify: `src/execution/operators/epq_helpers.cpp`
- Modify: `src/execution/operators/insert.cpp` (evaluate `CHECK` immediately after `NOT NULL` BEFORE `ConsumeRowWithOnConflict`, plus in Branch A `DO UPDATE`)
- Modify: `src/execution/operators/update.cpp` (evaluate `CHECK` immediately after `ApplyAssignedValuesAndCheckNotNull` for fast & slow paths)
- Modify: `src/execution/pipeline.cpp` (forward `check_constraints` in BOTH `BuildPipelineChain` and `BuildRootComponents`)
- Modify: `src/server/session.cpp` (acquire post-bind `SHARE` MDL on target table's `IDENTITY` & static `DEFAULT nextval(...)` sequences)
- Modify: `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp`

**Interfaces:**
- Consumes: Task 1–3 `Catalog` APIs, `Parser::ParseExpr`, `nextval` (`PgSequenceOid`), and sequence MDL.
- Produces: Complete end-to-end SQL support for `SERIAL`/`BIGSERIAL`/`SMALLSERIAL`, `GENERATED {ALWAYS|BY DEFAULT} AS IDENTITY`, `DEFAULT`, `CHECK`, and `CREATE TABLE ... UNIQUE` across `CREATE TABLE`, `INSERT`, `INSERT ... SELECT`, `INSERT ... ON CONFLICT`, and `UPDATE` (fast/slow/FROM).

- [ ] **Step 1: Add failing integration test `DefaultsIdentitySerialCheckAndUniqueEndToEnd` to `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp`** *(Review Focus #1, #3, #4)*
  - Verify `SERIAL`/`BIGSERIAL`/`SMALLSERIAL` + `pg_get_serial_sequence`, `GENERATED ALWAYS` / `BY DEFAULT` with sequence options, `DEFAULT VALUES`, `VALUES (DEFAULT)`, `INSERT ... SELECT` omitted `SERIAL`/`IDENTITY`/`DEFAULT` columns (10+ rows producing distinct sequence IDs!), `OVERRIDING SYSTEM VALUE` / `OVERRIDING USER VALUE`, `428C9` on `INSERT`/`UPDATE` to `ALWAYS` column, `UPDATE SET col = DEFAULT`, and `ON CONFLICT DO UPDATE SET col = DEFAULT`.
  - Verify `CHECK` constraints (column & table-level, named & auto-named): `23514` on `FALSE`, pass on `NULL` and `TRUE`, **`23514` BEFORE `ON CONFLICT DO NOTHING` probing**, `23514` inside `DO UPDATE`, `23514` in `UPDATE` fast path and PK-shifting slow path, and `CREATE TABLE` validation errors (`42804` non-bool `CHECK`, `42803` aggregate in `CHECK`/`DEFAULT`, `0A000` subquery in `CHECK`/`DEFAULT`, `42601` stray `DEFAULT` in `SELECT`).
  - Verify `CREATE TABLE ... UNIQUE` (inline & composite table-level, named & auto-named), `23505`, `ON CONFLICT`, `2BP01` on `DROP INDEX` / `DROP SEQUENCE` / `ALTER SEQUENCE OWNED BY` on `IDENTITY`, `DROP TABLE` cascade cleanup, and concurrent `DROP TABLE` vs `INSERT DEFAULT VALUES` / `ALTER SEQUENCE` MDL serialization!
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
- [ ] **Step 3: Implement `CREATE TABLE` binding, DML `DEFAULT`/`IDENTITY`/`CHECK` binding & planning, `EvaluateCheckConstraints`, `PhysicalInsert`/`PhysicalUpdate`/`PipelineBuilder` wiring, and post-bind sequence MDL**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
  - Run: `./build/rocksql_integration_tests '--gtest_filter=P22aSequencesDefaultsCheckUniqueTest.*'`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add src/ tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp
  git commit -m "feat(dml,ddl): implement SERIAL/IDENTITY, DEFAULT expressions, CHECK, and CREATE TABLE UNIQUE"
  ```

---

### Task 5: Live `pg_catalog` Views (`pg_class`, `pg_attribute`, `pg_attrdef`, `pg_constraint`) & Real `pg_get_expr` / `pg_get_constraintdef`

**Files:**
- Modify: `src/catalog/pg_catalog_virtual.hpp` (`PgAttrdefOid`, `PgPkConstraintOid`, `PgUniqueConstraintOid`, `PgCheckConstraintOid`)
- Modify: `src/catalog/pg_catalog/live_tables.cpp` (`pg_class` sequences & `relchecks`, `pg_attribute` `atthasdef`/`attidentity`, live `pg_attrdef`, live `pg_constraint`)
- Modify: `src/catalog/pg_catalog/empty_views.cpp` (remove `pg_attrdef` and `pg_constraint` from empty stubs)
- Modify: `src/function/pg_catalog_functions.cpp` (real `pg_get_expr` + `CATALOG_DEPENDENT` `pg_get_constraintdef`)
- Modify: `tests/unit/virtual_catalog_test.cpp` (update expected empty vs live table check if needed)
- Modify: `tests/integration/m4_pg_catalog_test.cpp` (update legacy `pg_get_expr('x', ...)` & `pg_constraint` stub assertions)
- Modify: `tests/sqllogictest/suites/pg_catalog.test` (update legacy `pg_get_expr('x', ...)` & `pg_constraint` stub assertions)
- Modify: `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp` (add `PgCatalogMetadataAndPsqlIntrospection` test)

**Interfaces:**
- Consumes: Task 1–4 `Catalog` sequence/default/check/unique metadata and `PgSequenceOid`.
- Produces: Live `pg_class` (`relkind='S'`, `relchecks`), `pg_attribute` (`atthasdef`, `attidentity`), `pg_attrdef`, `pg_constraint`, `pg_get_expr`, and `pg_get_constraintdef`.

- [ ] **Step 1: Add failing `PgCatalogMetadataAndPsqlIntrospection` test to `tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp`** *(Review Focus #5)*
  - Verify `pg_class` returns sequences with `relkind = 'S'` and user tables with accurate `relchecks`.
  - Verify `pg_attribute` returns `atthasdef = true` for `DEFAULT`/`SERIAL`, `attidentity = 'a'` / `'d'` for `IDENTITY`.
  - Verify `pg_attrdef` + `pg_get_expr(d.adbin, d.adrelid)` returns real default expressions (exact `psql \d` query shape).
  - Verify `pg_constraint` + `pg_get_constraintdef(oid)` returns `'p'` (`PRIMARY KEY (...)`), `'u'` (`UNIQUE (...)` only for `CREATE TABLE ... UNIQUE`, NOT standalone `CREATE UNIQUE INDEX`), and `'c'` (`CHECK (...)`), while `ON CONFLICT ON CONSTRAINT <standalone_unique_idx>` still works.
- [ ] **Step 2: Build `rocksql_integration_tests` and verify RED**
- [ ] **Step 3: Implement live `pg_catalog` views, OID helpers, `pg_get_expr`, `pg_get_constraintdef`, and update the 2 legacy stub assertions**
- [ ] **Step 4: Build all targets (0 warnings) and run full `-LE e2e` CTest**
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
- [ ] **Step 5: Commit**
  ```bash
  git add src/ tests/
  git commit -m "feat(pg_catalog): populate live pg_attrdef, pg_constraint, sequences in pg_class, and real pg_get_expr/pg_get_constraintdef"
  ```

---

### Task 6: Live PG Wire E2E Tests & Full Verification

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py`

- [ ] **Step 1: Append `test_p2_2a_sequences_defaults_check_unique` to `tests/e2e/test_m4_ecosystem.py`** *(Review Focus #5)*
  - Test over live `psycopg3` Simple + Extended Query (`%t`):
    1. `CREATE TABLE` with `SERIAL`, `GENERATED ALWAYS AS IDENTITY`, `DEFAULT` expressions, named `CHECK`, and `UNIQUE` constraint.
    2. `INSERT ... DEFAULT VALUES RETURNING *`, `INSERT ... VALUES (..., DEFAULT, ...)`, `INSERT ... OVERRIDING SYSTEM VALUE`, `UPDATE ... SET col = DEFAULT RETURNING *`.
    3. `CHECK` violation (`23514` `psycopg.errors.CheckViolation`) both on plain `INSERT` and on `INSERT ... ON CONFLICT DO NOTHING`, plus `428C9` (`psycopg.errors.GeneratedAlways`), leaving connection healthy.
    4. `CREATE/ALTER/DROP SEQUENCE` + `nextval`/`currval`/`setval`/`lastval` + `pg_get_serial_sequence` + `pg_attrdef`/`pg_constraint` + `pg_get_constraintdef`.
- [ ] **Step 2: Run full verification (build 0 warnings, `-LE e2e`, `-L e2e`)**
  - Run: `cmake --build build -j`
  - Run: `ctest --test-dir build -LE e2e --output-on-failure -j4`
  - Run: `ctest --test-dir build -L e2e --output-on-failure`
- [ ] **Step 3: Commit**
  ```bash
  git add tests/e2e/test_m4_ecosystem.py
  git commit -m "test(e2e): add wire tests for P2.2a sequences, defaults, check, and unique constraints"
  ```
- [ ] **Step 4: Run ONE fresh whole-branch `pro` code review, fix any findings in ONE TDD pass, re-verify full `-LE e2e` and `-L e2e` suites, and commit review fixes.**
