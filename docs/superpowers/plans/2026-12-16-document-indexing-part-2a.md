# Document Indexing Part 2A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Part 2A of RockSQL's Document Indexing architecture: `GENERATED ALWAYS AS (expr) STORED` columns, Expression and Partial (`WHERE`) B-Tree indexes with unified inline DML/DDL maintenance, Optimizer expression/partial matching and localized `ORDER BY` sort elision, and `ANALYZE` expression/partial CBO statistics.

**Architecture:** Extend `ColumnDef` and `IndexCatalogEntry` with backward-compatible canonical SQL expressions, column-ID dependency lists, and `IndexStats` while keeping `src/catalog/` free of upward module dependencies. Share binder-free compiled evaluation specs (`src/plan/inline_index_spec.hpp`) and a single execution-layer evaluator (`src/execution/inline_index_eval.{hpp,cpp}`) across `INSERT`, `UPSERT`, `UPDATE`, `DELETE`, `COPY`, `FkEnforcer`, `ALTER TABLE`, and `src/ddl/index_backfill.{hpp,cpp}` so Part 2B's inline `USING gin` plugs into the exact same pipeline with zero rework. Keep `src/execution/stats/` free of parser/binder dependencies by compiling `CompiledAnalyzeIndexSpec` in `src/server/`.

**Tech Stack:** C++20, `libpg-query` 18.4 (`<protobuf/pg_query.pb-c.h>`), Protobuf (`catalog.proto`), RocksDB UDT (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`), GoogleTest, Python `pytest` + `psycopg3`.

**Spec:** [2026-12-16-document-indexing-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-16-document-indexing-design.md)

---

## Global Constraints

- **Compile firewalls (`python3 scripts/check_layer_deps.py`)**: 0 errors, 0 SCCs, 0 translation units > 2,500 lines.
  - `src/catalog/` MUST have zero upward includes (`parser/`, `binder/`, `function/`, `plan/`, `optimizer/`, `execution/`, `ddl/`).
  - `src/catalog/catalog_types.hpp` MUST NOT declare concrete `*IndexSpec` types (Rule 3f).
  - `src/execution/` and `src/execution/stats/` MUST have zero `parser/`, `binder/`, `optimizer/`, `ddl/`, or `server/` includes (Rules 2v/2w).
  - `src/optimizer/` MUST have zero `execution/` includes (Rule 2u).
  - Protobuf `.pb.h` headers strictly confined to `src/catalog/catalog_codec.cpp` (Rule 2g).
  - Zero `dynamic_cast<...>`, zero `nlohmann-json`, zero `phase*` test filenames (Rule 2w).
- **Backward compatibility**: All Protobuf additions use strictly new tag numbers (`ColumnDefPb` 14–16, `IndexColumnDefPb` 3–6, `IndexCatalogEntryPb` 16–18, `TableStatsPb` 5); existing B-Tree `cf_index` keys remain byte-for-byte identical.
- **Code style & build hygiene**: Logical blank lines, detailed comments, `.clang-format` compliance, 0 compiler warnings in `src/`, semantic commits per task (never `phase*` commit messages).
- **Sanitizers**: All new unit and integration test suites must pass under both standard `build/` and ASan+UBSan `build-asan/` (`ASAN_OPTIONS=detect_container_overflow=0`).

## Review Focus

1. **Base column → `GENERATED STORED` → PK / `UNIQUE` / partial index cascade on `UPDATE`**: Updating a base column referenced only by a generated column (which itself is in the PK or an index) must mark the generated column dirty, preserve the base column through `ColumnPruning`, recompute the generated value before `CHECK`/index encoding, and route PK/unique changes through `UpdatePlanBuffer` (pinned in Task 2).
2. **Multi-row `UPDATE` crossing a partial `UNIQUE` predicate boundary (`FALSE→TRUE` collision and `TRUE→FALSE` key release)**: Both streaming and spillable `UpdatePlanBuffer` paths must emit exact `old_rec` tombstones and `new_rec` puts without false self-collision or orphaned index entries (pinned in Task 3).
3. **`DELETE` on a table whose only index is an expression/partial index referencing non-PK columns**: `ColumnPruning` must retain all `AllReferencedColumnIds(table)` in `target_col_slots_` and `PhysicalDelete` must disable `pk_only_fast_path` so tombstones never hit `kPrunedSlot` and never leave stale index entries (pinned in Task 3).
4. **Partial `UNIQUE` index MUST NOT trigger `UniqueKey` / `PointPlan` / `INLJ` / `OrderedAgg` shortcuts when the query does not imply the partial predicate**: e.g. `SELECT DISTINCT x FROM t` or `SELECT * FROM t WHERE x = 1` over `CREATE UNIQUE INDEX ON t (x) WHERE active = true` when two inactive rows share `x = 1` (pinned in Task 4).
5. **Partial expression index `IndexStats` MUST NOT bias selectivity for queries that do not imply the partial predicate**: e.g. `CREATE INDEX ON t ((doc->>'tier')) WHERE archived = true` must not supply selectivity to `WHERE doc->>'tier' = 'free' AND archived = false` (pinned in Task 5).

---

## File Structure Overview

- **Shared Enums & Binder-Free IR**:
  - Modify: `src/common/base/index_enums.hpp` (`GeneratedKind`)
  - Create: `src/plan/inline_index_spec.hpp` (`CompiledIndexKey`, `CompiledInlineIndex`, `CompiledGeneratedCol`, `CompiledAnalyzeIndexSpec`)
- **Catalog & `pg_catalog` (Zero Upward Deps)**:
  - Modify: `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_commit.cpp`
  - Modify: `src/catalog/pg_catalog/pg_formatters.cpp`, `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`
- **Parser & Binder**:
  - Modify: `src/parser/ast.hpp`, `src/parser/parse_ddl.cpp`, `src/parser/parse_dml.cpp`
  - Create: `src/binder/expr_immutability.{hpp,cpp}`, `src/binder/expr_canonicalizer.{hpp,cpp}`, `src/binder/predicate_implication.{hpp,cpp}`
  - Modify: `src/binder/bind_ddl.cpp`, `src/binder/bind_ddl_index.cpp`, `src/binder/bind_ddl_alter.cpp`, `src/binder/bind_dml.cpp`, `src/binder/bound_stmt.hpp`
- **Execution & DDL Inline Maintenance**:
  - Create: `src/execution/inline_index_eval.{hpp,cpp}`, `src/ddl/index_backfill.{hpp,cpp}`
  - Modify: `src/plan/physical_plan.hpp`, `src/plan/physical_expr.hpp`, `src/optimizer/physical/physical_dml_lowering.cpp`, `src/execution/pipeline_builder_setops_dml.cpp`, `src/execution/operators/dml_operators.hpp`, `src/execution/operators/insert.cpp`, `src/execution/operators/update.cpp`, `src/execution/operators/update_plan_buffer.{hpp,cpp}`, `src/execution/operators/delete.cpp`, `src/execution/operators/lock_rows.cpp`, `src/execution/operators/epq_helpers.hpp`, `src/execution/fk_enforcer.{hpp,cpp}`, `src/server/copy/copy_executor.cpp`
  - Modify: `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_executor.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/ddl/alter_table_helpers.cpp`
- **Optimizer & CBO**:
  - Modify: `src/optimizer/physical/index_selection.cpp`, `src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/rewrites/column_pruning.cpp`, `src/execution/operators/index_scan_bounds.cpp`, `src/execution/operators/multi_index_scan.cpp`
  - Guard audit: `src/optimizer/analysis/predicate_properties.cpp`, `src/optimizer/point_planner.cpp`, `src/optimizer/physical/inlj_selection.cpp`, `src/optimizer/physical/physical_ordered_agg.cpp`, `src/optimizer/psp_dispatcher.cpp`, `src/optimizer/rewrites/in_list_rewrite.cpp`, `src/optimizer/rewrites/runtime_filter_pushdown.cpp`, `src/optimizer/cbo/join_order_pricing.cpp`, `src/optimizer/cbo/selectivity_join_index.cpp`, `src/optimizer/cbo/cost_model_logical.cpp`, `src/execution/aqe_safety_gates.cpp`, `src/execution/operators/adaptive_join.cpp`
  - Modify: `src/execution/stats/stats_analyzer.{hpp,cpp}`, `src/server/session_utility.cpp`, `src/server/database.cpp`, `src/optimizer/cbo/selectivity_estimator.hpp`, `src/optimizer/cbo/selectivity_extended.cpp`, `src/optimizer/cbo/cost_model.{hpp,cpp}`
- **Tests & Docs**:
  - Create: `tests/unit/index_metadata_codec_test.cpp`, `tests/unit/expr_immutability_and_implication_test.cpp`, `tests/integration/generated_columns_test.cpp`, `tests/integration/expr_partial_index_dml_test.cpp`, `tests/integration/expr_partial_index_opt_test.cpp`, `tests/integration/expr_partial_index_cbo_test.cpp`, `tests/e2e/test_document_indexing.py`
  - Modify: `CMakeLists.txt`, `docs/query/sql-reference.md`

---

### Task 1: Catalog Metadata, Protobuf Persistence, `pg_catalog`, Binder-Free Compiled Specs, and Binder Validators

**Files:**
- Modify: `src/common/base/index_enums.hpp`
- Create: `src/plan/inline_index_spec.hpp`
- Modify: `src/catalog/catalog_types.hpp:63-123, 233-404, 886-911, 1060-1112`
- Modify: `src/catalog/proto/catalog.proto:128-142, 168-171, 257-272, 473-478`
- Modify: `src/catalog/catalog_codec.cpp:445-610, 774-1140`
- Modify: `src/catalog/catalog_ddl_table.cpp:95-115`
- Modify: `src/catalog/pg_catalog/pg_formatters.cpp:256-352`
- Modify: `src/catalog/pg_catalog/pg_live_catalog_tables.cpp:467-853`
- Create: `src/binder/expr_immutability.hpp`, `src/binder/expr_immutability.cpp`
- Create: `src/binder/expr_canonicalizer.hpp`, `src/binder/expr_canonicalizer.cpp`
- Create: `src/binder/predicate_implication.hpp`, `src/binder/predicate_implication.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/index_metadata_codec_test.cpp` (in `rocksql_storage_txn_tests`)
- Test: `tests/unit/expr_immutability_and_implication_test.cpp` (in `rocksql_frontend_opt_tests`)

**Interfaces:**
- Produces:
  - `enum class GeneratedKind : uint8_t { NONE = 0, STORED = 1, VIRTUAL = 2 };` in `src/common/base/index_enums.hpp`
  - `ColumnDef::{generated_kind, generated_expr_sql, generated_ref_col_ids, IsGenerated(), IsGeneratedStored()}`
  - `IndexColumnDef::{is_expression, expr_sql, expr_type, referenced_col_ids, IsPlainColumn(), IsExpression(), KeyType(const TableCatalogEntry&)}`
  - `IndexCatalogEntry::{predicate_sql, predicate_ref_col_ids, IsInlineIndex(), HasExpressions(), HasPredicate(), IsPlainBtree(), AllReferencedColumnIds(const TableCatalogEntry&)}`
  - `CreateIndexRequest::{predicate_sql, predicate_ref_col_ids, HasExpressions(), HasPredicate()}`
  - `IndexStats{index_id, indexed_row_count, indexed_frac, expr_key_stats}` + `TableStats::{index_stats, FindIndexStats(uint32_t), FindIndexExprKeyStats(uint32_t, uint32_t)}`
  - `src/plan/inline_index_spec.hpp`: `CompiledIndexKey`, `CompiledInlineIndex`, `CompiledGeneratedCol`, `CompiledAnalyzeIndexSpec`
  - `src/binder/expr_immutability.hpp`: `Result<ValidatedColumnExpr> ValidateImmutableTableExpr(const BoundExpr&, const TableCatalogEntry&, ExprConstraintContext)`
  - `src/binder/expr_canonicalizer.hpp`: `std::unique_ptr<BoundExpr> CanonicalizeExprForIndexMatch(const BoundExpr&)`
  - `src/binder/predicate_implication.hpp`: `bool PredicateImplies(std::span<const BoundExpr* const> query_conjuncts, const BoundExpr& index_predicate)`

- [ ] **Step 1: Write failing unit tests for catalog codec and binder validators**
  - Create `tests/unit/index_metadata_codec_test.cpp`:
    - `GeneratedColumnAndExprPartialIndexRoundTrip`: serialize and deserialize `TableCatalogEntry` containing a `GENERATED STORED` column (`generated_kind = STORED`, `generated_expr_sql = "(doc ->> 'email')"`, `generated_ref_col_ids = {2}`), a mixed column + expression partial B-Tree `IndexCatalogEntry` (`key_columns[1].is_expression = true`, `expr_type = LogicalType::Text()`, `predicate_sql = "(active = true)"`), verifying exact field equality, `IsInlineIndex() == true`, `IsPlainBtree() == false`, `AllReferencedColumnIds(tbl)`, and legacy plain `IndexColumnDef` decoding with `is_expression == false`.
    - `TableStatsIndexStatsRoundTrip`: serialize and deserialize `TableStats` with `IndexStats` (`indexed_row_count = 250`, `indexed_frac = 0.25`, `expr_key_stats` with MCV + histogram bounds), verify `BuildEncodedCaches()`, `FindIndexStats(id)`, and `FindIndexExprKeyStats(id, 1)`.
  - Create `tests/unit/expr_immutability_and_implication_test.cpp`:
    - `RejectsVolatileStableAndTimezoneCasts`: verify `now()` (`STABLE`), `random()` (`VOLATILE`), `CAST(ts_tz AS TEXT)`, `CAST(ts_tz AS DATE)`, `CAST(doc AS TIMESTAMPTZ)` fail with `SqlState::INVALID_OBJECT_DEFINITION` (`42P17`); verify `doc->>'email'`, `CAST(doc->>'age' AS INT)`, `lower(name)` succeed and extract exact sorted `referenced_col_ids`.
    - `RejectsGeneratedColumnChainingAndSubqueries`: verify referencing another `GENERATED STORED` column under `GENERATED_STORED` fails `42P17`, referencing it under `INDEX_KEY_EXPR` succeeds, and `PARAM` / subquery fails with `42P17` / `0A000`.
    - `CanonicalizesJsonbSubscriptAndCommutativeCmp`: verify `CanonicalizeExprForIndexMatch` turns `__jsonb_subscript(doc, 'k')` into `BinaryOp::JSON_GET(doc, 'k')` (matching via `BoundExprEquals`), strips redundant identity `CAST`, and normalizes `5 < x` to `x > 5`.
    - `PredicateImpliesSoundnessMatrix`: verify `x = 5 => x > 0`, `x >= 10 => x > 0`, `x = 5 => x IS NOT NULL`, `x IN (1, 2) => x > 0`, `doc @> '{"a":1}' => doc IS NOT NULL`, `doc @> '{"a":1}' => doc ? 'a'`, `(x = 1 OR x = 2) => x > 0`, `x = 1 => (x = 1 OR y = 2)`; verify negative cases (`x > 0 =/=> x > 5`, `x >= 0 =/=> x > 0`, `x <> 5 =/=> x > 0`, `(x = 5 OR y = 1) =/=> x > 0`) return `false`.

- [ ] **Step 2: Register test files in `CMakeLists.txt` and confirm build fails**
  - Add `tests/unit/index_metadata_codec_test.cpp` to `rocksql_storage_txn_tests` and `tests/unit/expr_immutability_and_implication_test.cpp` to `rocksql_frontend_opt_tests`.
  - Run `cmake --build build --target rocksql_storage_txn_tests rocksql_frontend_opt_tests` and confirm compilation fails on missing new symbols.

- [ ] **Step 3: Implement Catalog types, Protobuf codec, `pg_catalog` formatters, and `src/plan/inline_index_spec.hpp`**
  - Add `GeneratedKind` enum to `src/common/base/index_enums.hpp`.
  - Add `ColumnDef`, `IndexColumnDef`, `IndexCatalogEntry`, `CreateIndexRequest`, `IndexStats`, `TableStats` fields and helpers in `src/catalog/catalog_types.hpp`; update `catalog_ddl_table.cpp` to copy `generated_kind`/`generated_expr_sql`/`generated_ref_col_ids`.
  - Add Protobuf tags in `src/catalog/proto/catalog.proto` (`ColumnDefPb` 14–16, `IndexColumnDefPb` 3–6, `IndexCatalogEntryPb` 16–18, `TableStatsPb` 5 + `IndexStatsPb`) and encode/decode them in `src/catalog/catalog_codec.cpp` (calling `BuildEncodedCaches()` for `expr_key_stats`).
  - Update `FormatPgIndexDef` (`pg_formatters.cpp`) for expression keys `(<expr_sql>)` + `WHERE (<predicate_sql>)`, and update `pg_attribute` (`attgenerated = "s"`, `atthasdef = true`), `pg_attrdef` (`adbin = generated_expr_sql`), and `pg_index` (`indkey` `0` for expressions, `indexprs`, `indpred`) in `pg_live_catalog_tables.cpp`.
  - Create `src/plan/inline_index_spec.hpp` defining `CompiledIndexKey`, `CompiledInlineIndex`, `CompiledGeneratedCol`, and `CompiledAnalyzeIndexSpec` using only `catalog/catalog_types.hpp` and `plan/physical_expr.hpp`.

- [ ] **Step 4: Implement `expr_immutability`, `expr_canonicalizer`, and `predicate_implication` in `src/binder/`**
  - Implement `ValidateImmutableTableExpr` in `src/binder/expr_immutability.{hpp,cpp}` walking `BoundExpr` for forbidden kinds, `FunctionVolatility::IMMUTABLE`, timezone-sensitive `CAST` pairs, `_rowid` rejection, and generated-column non-chaining.
  - Implement `CanonicalizeExprForIndexMatch` in `src/binder/expr_canonicalizer.{hpp,cpp}` normalizing `__jsonb_subscript` → `BinaryOp::JSON_GET`, identity casts, and commutative comparison direction.
  - Implement `PredicateImplies` in `src/binder/predicate_implication.{hpp,cpp}` implementing CNF splitting + Rules 1–4 from Spec §3.3 (strictly sound; conservative `false` on unknown shapes).
  - Add the three new `.cpp` files to `rocksql_frontend` in `CMakeLists.txt`.

- [ ] **Step 5: Build and verify tests + layer firewall**
  - Build `rocksql_storage_txn_tests` and `rocksql_frontend_opt_tests`.
  - Run `ctest --test-dir build --output-on-failure -R "IndexMetadataCodec|ExprImmutabilityAndImplication"`.
  - Run `python3 scripts/check_layer_deps.py` and confirm PASSED.

- [ ] **Step 6: Commit Task 1**
  - `git add` Task 1 files and commit with message: `feat(catalog): add generated column, expression/partial index metadata and binder validators`.

---

### Task 2: `GENERATED ALWAYS AS (expr) STORED` Columns Across Parser, Binder, DML, `COPY`, FK Cascades, and `ALTER TABLE`

**Files:**
- Modify: `src/parser/ast.hpp:591-607, 708-761`
- Modify: `src/parser/parse_ddl.cpp:572-573, 723-765, 1400-1621`
- Modify: `src/binder/bind_ddl.cpp:36-601`
- Modify: `src/binder/bind_ddl_alter.cpp`
- Modify: `src/binder/bind_dml.cpp:210-375, 543-1189`
- Modify: `src/binder/bound_stmt.hpp:817-898`
- Modify: `src/plan/physical_plan.hpp:1144-1210`
- Modify: `src/plan/physical_expr.hpp:560-582`
- Modify: `src/optimizer/physical/physical_dml_lowering.cpp:125-298`
- Modify: `src/optimizer/rewrites/column_pruning.cpp`
- Modify: `src/execution/pipeline_builder_setops_dml.cpp:30-114`
- Modify: `src/execution/operators/dml_operators.hpp:161-318`
- Modify: `src/execution/operators/insert.cpp`, `src/execution/operators/update.cpp`
- Modify: `src/execution/fk_enforcer.{hpp,cpp}`
- Modify: `src/server/copy/copy_executor.cpp:241-286, 588-658`
- Modify: `src/ddl/alter_table_columns.cpp:49-350, 753-960, 1088-1150`
- Modify: `src/ddl/alter_table_executor.cpp:58-235, 1091-1200`
- Modify: `src/ddl/alter_table_rewrite.cpp:305-685`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/generated_columns_test.cpp` (in `rocksql_integration_tests`)

**Interfaces:**
- Consumes: `GeneratedKind`, `ColumnDef::generated_*`, `CompiledGeneratedCol`, `ValidateImmutableTableExpr` (Task 1).
- Produces:
  - `ast::ColumnSpec::{generated_kind, generated_expr, generated_expr_sql}`, `ast::AlterTableActionKind::DROP_EXPRESSION`.
  - `PhysicalInsertNode::generated_cols`, `PhysicalUpdateNode::generated_cols`, `PhysicalFkCascadeTableExprs::generated_cols` (`std::vector<CompiledGeneratedCol>`).
  - Helper `CompileTableGeneratedCols(const TableCatalogEntry&, const CatalogView&, ...)` (shared by `physical_dml_lowering.cpp`, `CopyInSession`, `ddl/alter_table_rewrite.cpp`, and `BindFkCascadeExprs`).

- [ ] **Step 1: Write failing integration tests in `tests/integration/generated_columns_test.cpp`**
  - `CreateInsertUpdateAndReturning`: table with `doc JSONB`, `email TEXT GENERATED ALWAYS AS (doc->>'email') STORED NOT NULL`, `age INT GENERATED ALWAYS AS (CAST(doc->>'age' AS INT)) STORED CHECK (age >= 0)`; test `INSERT` (omitted, positional `DEFAULT`, `INSERT ... SELECT`, `RETURNING`), `UPDATE` (modifying `doc` automatically updates `email` and `age` and enforces `CHECK`/`NOT NULL`), and `428C9` rejection on explicit non-`DEFAULT` assignment in `INSERT` and `UPDATE`.
  - `BaseColToGeneratedColToPkAndUniqueIndexCascade` *(Review Focus #1)*: table where a `GENERATED STORED` column is part of `PRIMARY KEY` or `UNIQUE` index; `UPDATE t SET doc['email'] = '"new@x.com"'` (without touching `email` directly) triggers `UpdatePlanBuffer`, updates PK/unique index, rejects duplicate `23505`, and succeeds cleanly even under `ColumnPruning`.
  - `OnConflictCopyFkCascadeAndPaxSync`: test `INSERT ... ON CONFLICT DO UPDATE` recomputing generated col; `COPY FROM` skipping generated col in default column list, rejecting explicit generated col (`428C9`), and evaluating `COPY ... WHERE` on the computed generated value; `FK ON UPDATE CASCADE` on parent key updating child base column and recomputing child generated column + child index; `ALTER TABLE ... SET (columnar_replica = on)` verifying PAX scan returns exact generated values.
  - `AlterTableLifecycleAndPgCatalog`: test `ALTER TABLE ADD COLUMN ... GENERATED ALWAYS AS (...) STORED` backfilling existing rows, `ALTER TABLE RENAME COLUMN` rewriting `generated_expr_sql`, `ALTER TABLE DROP COLUMN` (`2BP01` under `RESTRICT`, drops dependent generated column under `CASCADE`), `ALTER TABLE ALTER COLUMN ... DROP EXPRESSION [IF EXISTS]` (converting to ordinary column), `VIRTUAL`/omitted storage `0A000`, `42P17` non-immutable/chaining rejections, and `pg_attribute` (`attgenerated = 's'`, `atthasdef = true`) + `pg_attrdef`.

- [ ] **Step 2: Register test in `CMakeLists.txt` and verify build/run fails**
  - Add `tests/integration/generated_columns_test.cpp` to `rocksql_integration_tests` and verify failing behavior before implementation.

- [ ] **Step 3: Implement Parser & Binder support for `GENERATED ALWAYS AS (expr) STORED` and `DROP EXPRESSION`**
  - In `src/parser/ast.hpp` & `src/parser/parse_ddl.cpp`: handle `PG_QUERY__CONSTR_TYPE__CONSTR_GENERATED` checking `constr->generated_kind` (`"s"` -> `STORED`; `"v"` or empty -> `0A000`); reject `DEFAULT`/`IDENTITY` combination (`42601`); parse `PG_QUERY__ALTER_TABLE_TYPE__AT_DropExpression` with `missing_ok`.
  - In `src/binder/bind_ddl.cpp`: two-pass column binding in `BindCreateTable` binding & coercing `generated_expr` to column type and calling `ValidateImmutableTableExpr(..., GENERATED_STORED)`.
  - In `src/binder/bind_dml.cpp`: enforce `428C9` for non-`DEFAULT` writes to generated columns in `BindInsert`, `BindUpdateAssignments`, and `ON CONFLICT DO UPDATE`; omit generated columns from `INSERT` omitted-column target list (and compute in `PhysicalInsert`); mark affected generated columns in `BindUpdate` & `BindFkCascadeExprs`.

- [ ] **Step 4: Wire `CompiledGeneratedCol` into DML operators, `ColumnPruning`, `COPY`, `FkEnforcer`, and `ALTER TABLE`**
  - Lower `generated_cols` in `physical_dml_lowering.cpp` and pass through `BuildDmlSink` into `PhysicalInsert` and `PhysicalUpdate` (and `PhysicalFkCascadeTableExprs` into `FkEnforcer`).
  - In `PhysicalInsert` (normal + `ON CONFLICT DO UPDATE`), `PhysicalUpdate` (fast streaming + `UpdatePlanBuffer` + dirty mask propagation to `modifies_pk_`/`modifies_unique_index_`/`affected_index_indices_`), `CopyInSession` (reject generated col in explicit col list, skip in default list, compute before `WHERE` and `PhysicalInsert`), and `FkEnforcer::ApplyChildWaveUpdate`: evaluate affected `CompiledGeneratedCol`s strictly before `NOT NULL`, `CHECK`, PK/index encoding, and `RETURNING`.
  - In `column_pruning.cpp`: for `LogicalUpdate`, preserve all base columns in `generated_ref_col_ids` for any generated column affected by the update.
  - In `alter_table_columns.cpp`, `alter_table_executor.cpp`, `alter_table_rewrite.cpp`: force streaming rewrite on `ADD COLUMN ... GENERATED STORED`, enforce `DROP COLUMN` `RESTRICT`/`CASCADE`, rewrite `generated_expr_sql` on `RENAME COLUMN`/`RENAME TABLE`, reject `SET/DROP DEFAULT` & `ALTER TYPE` on/referenced-by generated columns, and implement `HandleDropExpression`.

- [ ] **Step 5: Build and verify Task 2 tests + layer firewall**
  - Build `rocksql_integration_tests` and run `ctest --test-dir build --output-on-failure -R "GeneratedColumns|AlterTable|Copy|Fk"`.
  - Run `python3 scripts/check_layer_deps.py` and confirm PASSED.

- [ ] **Step 6: Commit Task 2**
  - `git add` Task 2 files and commit with message: `feat(ddl): support GENERATED ALWAYS AS STORED columns across DML, COPY, and ALTER TABLE`.

---

### Task 3: Unified Inline Index Evaluator, Expression/Partial B-Tree DDL & Backfill, and DML Maintenance

**Files:**
- Modify: `src/parser/ast.hpp:1173-1192, 1312-1318`
- Modify: `src/parser/parse_ddl.cpp:1942-2142`
- Modify: `src/parser/parse_dml.cpp:111-233`
- Modify: `src/binder/bind_ddl_index.cpp:40-573`
- Modify: `src/binder/bind_dml.cpp:377-541`
- Modify: `src/binder/bound_stmt.hpp:747-811`
- Create: `src/execution/inline_index_eval.hpp`, `src/execution/inline_index_eval.cpp`
- Modify: `src/catalog/catalog_ddl_index_seq.cpp:119-517` (`AllocateIndexIdForBackfill` + `CommitIndexMetadataInTxn`)
- Create: `src/ddl/index_backfill.hpp`, `src/ddl/index_backfill.cpp`
- Modify: `src/ddl/ddl_executor.cpp:520-550`
- Modify: `src/ddl/alter_table_columns.cpp:753-960, 1088-1200`
- Modify: `src/ddl/alter_table_executor.cpp:58-186, 470-538`
- Modify: `src/ddl/alter_table_rewrite.cpp:386-685`
- Modify: `src/plan/physical_plan.hpp:1119-1244`
- Modify: `src/plan/physical_expr.hpp:535-582`
- Modify: `src/optimizer/physical/physical_dml_lowering.cpp:35-330`
- Modify: `src/optimizer/rewrites/column_pruning.cpp:915-940`
- Modify: `src/execution/pipeline_builder_setops_dml.cpp:30-114`
- Modify: `src/execution/operators/dml_operators.hpp`, `insert.cpp`, `update.cpp`, `update_plan_buffer.{hpp,cpp}`, `delete.cpp`, `lock_rows.cpp`, `epq_helpers.hpp`
- Modify: `src/execution/fk_enforcer.{hpp,cpp}`
- Modify: `src/server/copy/copy_executor.cpp:588-658`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/expr_partial_index_dml_test.cpp` (in `rocksql_integration_tests`)

**Interfaces:**
- Consumes: `IndexColumnDef::{is_expression, expr_sql, expr_type, referenced_col_ids}`, `IndexCatalogEntry::{predicate_sql, predicate_ref_col_ids, IsInlineIndex(), IsPlainBtree(), AllReferencedColumnIds()}`, `CompiledInlineIndex`, `ValidateImmutableTableExpr`, `CanonicalizeExprForIndexMatch`, `PredicateImplies` (Task 1).
- Produces:
  - `src/execution/inline_index_eval.hpp`: `EvalBtreeIndexRecord(const CompiledInlineIndex&, const TableCatalogEntry&, uint32_t storage_id, std::span<const Value> row, std::span<const Value> pk_vals, ExprEvalContext&) -> Result<std::optional<EncodedIndexRecord>>` (with `CompiledInlineIndex` ready to host GIN extraction in Part 2B).
  - `CatalogStore::AllocateIndexIdForBackfill(...)` & `CatalogStore::CommitIndexMetadataInTxn(...)` (atomic post-backfill metadata commit; `src/catalog/` keeps zero upward includes).
  - `ddl::BackfillInlineIndexInTxn(...)` in `src/ddl/index_backfill.{hpp,cpp}`.
  - `CompileTableInlineIndexes(const TableCatalogEntry&, const CatalogView&, ...)` helper (shared by `physical_dml_lowering.cpp`, `CopyInSession`, `ddl/index_backfill.cpp`, `ddl/alter_table_rewrite.cpp`, and `BindFkCascadeExprs`).

- [ ] **Step 1: Write failing integration tests in `tests/integration/expr_partial_index_dml_test.cpp`**
  - `CreateIndexBackfillAndUniqueSemantics`: create expression B-Tree `(lower(email))`, JSONB expression B-Tree `((doc->>'email'))`, mixed `(tenant_id, (doc->>'age')::int DESC)`, and partial unique B-Tree `UNIQUE ((doc->>'email')) WHERE active = true`; verify backfill indexes existing rows, rejects duplicate active email (`23505`), allows duplicate inactive emails, rolls back cleanly inside explicit `BEGIN; CREATE INDEX ...; ROLLBACK`, rejects non-immutable expression (`42P17`), rejects expression/partial on Sidecar AM (`0A000`), and verifies `pg_get_indexdef` + `pg_index` (`indkey` has `0`, `indexprs`/`indpred` populated).
  - `PartialUniqueUpdateBoundaryTransitions` *(Review Focus #2)*: test single-row and multi-row `UPDATE` transitioning rows `FALSE→TRUE` (collision raises `23505`), `TRUE→FALSE` (releases unique key so another row in the same statement can take it via `UpdatePlanBuffer`), `TRUE→TRUE` key swap (`a↔b`), and `FALSE→FALSE` no-op.
  - `DeleteWithColumnPruningOnExprPartialIndex` *(Review Focus #3)*: table whose ONLY secondary index is `CREATE INDEX ON t ((doc->>'k')) WHERE status = 'open'`; run `DELETE FROM t WHERE id = 1` (selecting no non-PK columns) and verify zero `kPrunedSlot` crash and zero leftover index keys.
  - `OnConflictArbiterCopyFkAndAlterTable`: test `INSERT ... ON CONFLICT ((doc->>'email')) WHERE active = true DO UPDATE ...` matching partial unique expression index (and rejecting when `ON CONFLICT` omits `WHERE` or predicate doesn't imply index predicate); test `COPY FROM` maintaining expression/partial indexes; test `FK ON DELETE CASCADE` and `FK ON UPDATE CASCADE` maintaining child expression/partial indexes while refusing to create/probe parent FK on a partial/expression unique index; test `ALTER TABLE RENAME COLUMN`, `DROP COLUMN` (`RESTRICT` `2BP01` vs `CASCADE`), and `ALTER COLUMN TYPE` re-validating & rebuilding expression index.

- [ ] **Step 2: Register test in `CMakeLists.txt` and confirm build/run fails**
  - Add `tests/integration/expr_partial_index_dml_test.cpp` to `rocksql_integration_tests` and verify failing behavior before implementation.

- [ ] **Step 3: Implement Parser & Binder for expression/partial `CREATE INDEX` and `ON CONFLICT (expr) WHERE`**
  - Update `ast::IndexColumnSpec`, `ast::CreateIndexStmt`, `ast::OnConflictClause` in `src/parser/ast.hpp`; remove rejections in `ParseIndexStmt` (`parse_ddl.cpp:1973, 2072`) and `ParseOnConflictClause` (`parse_dml.cpp:129, 145`). Normalize bare `ast::ColumnRefExpr` in `elem.expr` to plain `col_name`.
  - Update `BindCreateIndex` (`bind_ddl_index.cpp`): reject expression/partial on Sidecar AMs (`0A000`), bind expressions & `WHERE` via `ValidateImmutableTableExpr`, reject non-B-Tree-orderable expression types (`VECTOR` -> `42804`), canonicalize via `ast::FormatExpr`.
  - Update `BindOnConflictClause` (`bind_dml.cpp`): match expression & partial unique indexes using `CanonicalizeExprForIndexMatch` + `PredicateImplies(arbiter_where, index_predicate)`.

- [ ] **Step 4: Implement `inline_index_eval`, `ddl/index_backfill`, and atomic `CatalogStore` metadata commit**
  - Create `src/execution/inline_index_eval.{hpp,cpp}` (add to `rocksql_execution` in `CMakeLists.txt`).
  - Add `AllocateIndexIdForBackfill` and `CommitIndexMetadataInTxn` to `CatalogStore` (`src/catalog/catalog_ddl_index_seq.cpp`).
  - Create `src/ddl/index_backfill.{hpp,cpp}` (add to `rocksql_server` in `CMakeLists.txt`) reusing `SortedSpillFile` + `SpillMergeCursor` for bounded-RAM unique validation, and route expression/partial `CREATE INDEX` through it in `src/ddl/ddl_executor.cpp:532`.

- [ ] **Step 5: Wire `CompiledInlineIndex` into DML operators, `UpdatePlanBuffer`, `ColumnPruning`, `COPY`, `FkEnforcer`, and `ALTER TABLE`**
  - Attach `std::vector<CompiledInlineIndex>` to `PhysicalInsertNode`, `PhysicalUpdateNode`, `PhysicalDeleteNode`, `PhysicalLockRowsNode`, `PhysicalFkCascadeTableExprs` (lowered in `physical_dml_lowering.cpp` and `CopyInSession`).
  - Update `PhysicalInsert` (normal + `ON CONFLICT` skipping partial index when predicate is FALSE/NULL), `PhysicalUpdate` + `UpdatePlanBuffer` (`std::optional<EncodedIndexRecord>` old/new deltas, dirty-column tracking via `referenced_col_indices`, and routing affected expression/partial indexes through row-based `CompiledInlineIndex` rather than `EncodeIndexRecordFromColumnarRow`), `PhysicalDelete` (disabling `pk_only_fast_path` if any `IsInlineIndex()` exists, checking `referenced_col_indices` not `kPrunedSlot`), `PhysicalLockRows`, `FkEnforcer` (`IsPlainBtree()` for parent/child probes; `CompiledInlineIndex` for cascade deletes/updates), and `column_pruning.cpp` (preserving `AllReferencedColumnIds(table)` for `LogicalDelete`/`LogicalUpdate`).
  - Update `alter_table_columns.cpp`, `alter_table_executor.cpp`, `alter_table_rewrite.cpp` for `DROP COLUMN`, `RENAME COLUMN`/`TABLE`, `ALTER COLUMN TYPE`, and streaming rewrite index emission.

- [ ] **Step 6: Build and verify Task 3 tests + layer firewall**
  - Build `rocksql_integration_tests` and run `ctest --test-dir build --output-on-failure -R "ExprPartialIndexDml|GeneratedColumns|DmlIndexParserBinder|AlterTable|Copy|Fk"`.
  - Run `python3 scripts/check_layer_deps.py` and confirm PASSED.

- [ ] **Step 7: Commit Task 3**
  - `git add` Task 3 files and commit with message: `feat(index): add expression and partial B-Tree index DDL and unified inline DML maintenance`.

---

### Task 4: Optimizer Expression/Partial Index Discovery, Legacy `IsBtree()` Guard Audit, and Localized Expression `ORDER BY` Sort Elision

**Files:**
- Modify: `src/optimizer/physical/index_selection.cpp:60-89, 207-450, 1009-1110, 1488-1625`
- Modify: `src/optimizer/physical/physical_scan_candidates.cpp:719-960`
- Modify: `src/execution/operators/index_scan_bounds.cpp:437, 665, 763, 962, 993, 1038`
- Modify: `src/execution/operators/multi_index_scan.cpp:489`
- Modify (legacy `IsBtree()` audit):
  - `src/optimizer/analysis/predicate_properties.cpp:669-692`
  - `src/optimizer/point_planner.cpp:351-380, 954-975`
  - `src/optimizer/physical/inlj_selection.cpp:265-270, 439-446`
  - `src/optimizer/physical/physical_ordered_agg.cpp:435-495`
  - `src/optimizer/psp_dispatcher.cpp:79-85`
  - `src/optimizer/rewrites/in_list_rewrite.cpp:203, 401`
  - `src/optimizer/rewrites/runtime_filter_pushdown.cpp:690`
  - `src/optimizer/cbo/join_order_pricing.cpp:620-648`
  - `src/optimizer/cbo/selectivity_join_index.cpp:256`
  - `src/optimizer/cbo/cost_model_logical.cpp:724, 801, 2180`
  - `src/execution/aqe_safety_gates.cpp:478`
  - `src/execution/operators/adaptive_join.cpp:155, 255`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/expr_partial_index_opt_test.cpp` (in `rocksql_integration_tests`)

**Interfaces:**
- Consumes: `IndexColumnDef::KeyType`, `IndexCatalogEntry::{IsPlainBtree, HasExpressions, HasPredicate}`, `CanonicalizeExprForIndexMatch`, `PredicateImplies` (Task 1); expression/partial B-Tree DDL & DML (Task 3).
- Produces:
  - Generalized `TryExtractKeyPredicate` matching both plain `col_idx` and normalized bound expression keys.
  - Localized expression `ORDER BY` sort-elision candidate builder inside `LowerSortNode` / `LowerLimitNode` (`physical_scan_candidates.cpp`) over `LogicalSort([LogicalProjection]([LogicalFilter](LogicalGet)))` (+ optional `LogicalLimit`).
  - Complete `IsPlainBtree()` guard hygiene across all 12 audited optimizer/execution sites.

- [ ] **Step 1: Write failing integration tests in `tests/integration/expr_partial_index_opt_test.cpp`**
  - `ExpressionBtreeDiscoveryAndJsonbSubscriptCanonicalMatch`: create indexes on `((doc->>'email'))`, `((doc->'profile'->'email'))`, `(tenant_id, CAST(doc->>'age' AS INT))`, and `(lower(name))`; verify `EXPLAIN` selects `IndexScan` and results match forced `SeqScan` for `WHERE doc->>'email' = 'a@b.com'`, `WHERE doc['profile']['email'] = '"a@b.com"'` (canonical `__jsonb_subscript` ↔ `JSON_GET` match!), `WHERE tenant_id = 1 AND CAST(doc->>'age' AS INT) BETWEEN 20 AND 30`, and `IN (...)` multi-range scans.
  - `PartialIndexImplicationPositiveAndNegative`: create `CREATE INDEX ON orders (customer_id) WHERE status = 'open' AND amount > 100`; verify `IndexScan` is chosen for `WHERE customer_id = 7 AND status = 'open' AND amount >= 250` and `WHERE customer_id = 7 AND status = 'open' AND amount = 500`, and verify `SeqScan` (NOT partial index!) is chosen for `WHERE customer_id = 7 AND status = 'open' AND amount >= 50` and `WHERE customer_id = 7` (with exact result verification against inactive/low-amount rows).
  - `LocalizedExpressionOrderBySortElision`: create `CREATE INDEX ON events ((doc->>'created_at') DESC) WHERE active = true`; verify `EXPLAIN` elides `Sort` for `SELECT id, doc->>'created_at' FROM events WHERE active = true ORDER BY doc->>'created_at' DESC LIMIT 5` (and also without `WHERE` on a non-partial expression index), returning exact top-5 rows, while keeping `Sort` when `WHERE active = true` is absent on the partial index.
  - `PartialUniqueDoesNotMisfireUniqueKeyOrPointPlan` *(Review Focus #4)*: create `CREATE UNIQUE INDEX ON items (code) WHERE active = true`; insert two rows with `(code='DUP', active=false)` and one with `(code='DUP', active=true)`. Verify `SELECT DISTINCT code FROM items`, `SELECT * FROM items WHERE code = 'DUP'`, `SELECT MIN(code) FROM items`, and self-join `SELECT a.id, b.id FROM items a JOIN items b ON a.code = b.code` all return exact full results (zero premature `UniqueKey` / `PointPlan` / `INLJ` / `OrderedAgg` misfire).

- [ ] **Step 2: Register test in `CMakeLists.txt` and verify build/run fails**
  - Add `tests/integration/expr_partial_index_opt_test.cpp` to `rocksql_integration_tests` and verify failing assertions before implementation.

- [ ] **Step 3: Extend `index_selection.cpp`, `index_scan_bounds.cpp`, and `multi_index_scan.cpp`**
  - In `index_selection.cpp`: parse & bind candidate expression keys and predicates once per `LogicalGet` pass; filter partial indexes via `PredicateImplies(filter_conjuncts, *bound_pred)`; generalize `TryExtractColPredicate` -> `TryExtractKeyPredicate` matching `BoundExprEquals(Canon(lhs), Canon(key_expr))`; set `is_covering = false` in `AreColumnsCoveredBySecondaryIndex` when `idx.HasExpressions()` and non-PK base columns are projected.
  - In `index_scan_bounds.cpp` and `multi_index_scan.cpp`: replace `table->columns[kc.col_idx].type` with `kc.KeyType(*table)`.

- [ ] **Step 4: Implement localized expression `ORDER BY` sort elision and complete legacy `IsBtree()` guard audit**
  - In `physical_scan_candidates.cpp` (`LowerSortNode` / `LowerLimitNode`): when `OrderSpecFromOrderByItems` returns `std::nullopt` (non-column sort expression), match single-table `LogicalSort([LogicalProjection]([LogicalFilter](LogicalGet)))` against expression B-Tree indexes via `CanonicalizeExprForIndexMatch` + `PredicateImplies` (respecting `ASC`/`DESC` direction reversal) and compete the sort-elided `PhysicalIndexScanNode` (+ `PhysicalFilterNode` + `PhysicalLimitNode`) against the `Sort` plan via `CostModel`.
  - Audit and update all 12 listed `idx.IsBtree()` sites to `idx.IsPlainBtree()` (ensuring zero false `UniqueKey`, `PointPlan`, `INLJ`, `OrderedAgg`, `PSP`, or adaptive-join assumptions).

- [ ] **Step 5: Build and verify Task 4 tests + full existing optimizer regression suite + layer firewall**
  - Build `rocksql_integration_tests` and `rocksql_frontend_opt_tests`.
  - Run `ctest --test-dir build --output-on-failure -R "ExprPartialIndexOpt|IndexScan|PointPlan|Inlj|OrderedAgg|MultiIndex"`.
  - Run `python3 scripts/check_layer_deps.py` and confirm PASSED.

- [ ] **Step 6: Commit Task 4**
  - `git add` Task 4 files and commit with message: `feat(optimizer): match expression and partial B-Tree indexes and guard legacy B-Tree assumptions`.

---

### Task 5: Expression & Partial Index CBO Statistics (`ANALYZE`, `IndexStats`, and Cost/Selectivity Integration)

**Files:**
- Modify: `src/execution/stats/stats_analyzer.hpp:205-258`
- Modify: `src/execution/stats/stats_analyzer.cpp:1150-1734`
- Modify: `src/server/session_utility.cpp:203-310`
- Modify: `src/server/database.cpp:1285-1330`
- Modify: `src/optimizer/cbo/selectivity_estimator.hpp`
- Modify: `src/optimizer/cbo/selectivity_extended.cpp:155-240, 1374-1460`
- Modify: `src/optimizer/cbo/cost_model.hpp:64-89, 178-236`
- Modify: `src/optimizer/cbo/cost_model.cpp`
- Modify: `src/optimizer/physical/index_selection.cpp` (pass `IndexCatalogEntry*` to `EstimateSingleRangeSelectivityT`)
- Modify: `src/optimizer/physical/physical_planner.cpp` (pass `IndexCatalogEntry*` in `AnnotateNodeCost`)
- Modify: `CMakeLists.txt`
- Test: `tests/integration/expr_partial_index_cbo_test.cpp` (in `rocksql_integration_tests`)

**Interfaces:**
- Consumes: `IndexStats`, `TableStats::{index_stats, FindIndexStats, FindIndexExprKeyStats}`, `CompiledAnalyzeIndexSpec` (Task 1); `CanonicalizeExprForIndexMatch`, `PredicateImplies` (Task 1); `CompileTableInlineIndexes` / expression lowering (Task 3).
- Produces:
  - `AnalyzeRunOptions::compiled_index_specs` (`std::vector<CompiledAnalyzeIndexSpec>`), populated by `CompileAnalyzeIndexSpecs(const TableCatalogEntry&, const CatalogView&)` in `src/server/`.
  - `EstimateSingleRangeSelectivityT` generalized to accept `const IndexCatalogEntry* index` so both `BoundExpr` and `PhysicalExpr` range costing read `TableStats::FindIndexExprKeyStats(index->index_id, key_pos)`.
  - `SelectivityConfig` optional context (`table`, `enclosing_conjuncts`) enabling `BoundExpr` `EstimateSingleComparisonSelectivityT` to read expression index `ColumnStats` safely gated by `PredicateImplies`.
  - Partial index scan costing scaled by `IndexStats::indexed_frac` (or estimated predicate selectivity before `ANALYZE`).

- [ ] **Step 1: Write failing integration tests in `tests/integration/expr_partial_index_cbo_test.cpp`**
  - `AnalyzePopulatesExprKeyStatsAndPartialFrac`: insert 2,000 rows where 85% have `doc->>'city' = 'common'`, 15% have 300 distinct rare cities, and 10% have `active = true`. Create `CREATE INDEX idx_city ON docs ((doc->>'city'))` and `CREATE INDEX idx_active_city ON docs ((doc->>'city')) WHERE active = true`. Run `ANALYZE docs;`. Inspect `Catalog::GetTableStats`: verify `idx_city` has `indexed_frac ≈ 1.0`, MCV contains `'common'` with `freq ≈ 0.85`, and `idx_active_city` has `indexed_frac ≈ 0.10`.
  - `CboSelectsIndexVsSeqScanUsingExprStats`: on the analyzed table, verify `EXPLAIN` chooses `IndexScan` for `WHERE doc->>'city' = 'rare_001'` and `SeqScan` for `WHERE doc->>'city' = 'common'`; verify `EXPLAIN` prefers compact partial `idx_active_city` over full `idx_city` when `WHERE active = true AND doc->>'city' = 'rare_001'`.
  - `PartialExprStatsDoNotContaminateUnrelatedQueries` *(Review Focus #5)*: create table where 100% of `archived = true` rows (10% of table) have `doc->>'tier' = 'free'`, while 0.5% of `archived = false` rows have `doc->>'tier' = 'free'`. Create `CREATE INDEX idx_arch_tier ON t ((doc->>'tier')) WHERE archived = true`. Run `ANALYZE t;`. Verify `EXPLAIN` for `WHERE doc->>'tier' = 'free' AND archived = false` does NOT inherit `freq = 1.0` from `idx_arch_tier`.

- [ ] **Step 2: Register test in `CMakeLists.txt` and confirm build/run fails**
  - Add `tests/integration/expr_partial_index_cbo_test.cpp` to `rocksql_integration_tests` and verify failing behavior before implementation.

- [ ] **Step 3: Implement `ANALYZE` expression/partial stats collection in `stats_analyzer` + `server/`**
  - Add `std::vector<CompiledAnalyzeIndexSpec> compiled_index_specs` to `AnalyzeRunOptions` (`src/execution/stats/stats_analyzer.hpp`).
  - Add `CompileAnalyzeIndexSpecs` in `src/server/` and call it from `Session::ExecuteAnalyze` (`session_utility.cpp`) and `Database::RunAutoAnalyzeInternal` (`database.cpp`).
  - In `ScanAndSampleTable` / `BuildTableStatsFromSample` (`stats_analyzer.cpp`): for each spec, track `matched_rows` (for `indexed_frac` / `indexed_row_count`) and feed evaluated `ExprKey::expr` values for matching rows into the existing `ColumnStatsAccumulator` + `BuildColumnStatsFromSample` pipeline; persist via `TableStats::index_stats` and `BuildEncodedCaches()`.

- [ ] **Step 4: Integrate `IndexStats` into `SelectivityEstimator` and `CostModel`**
  - Generalize `EstimateSingleRangeSelectivityT` (`selectivity_extended.cpp:1374`) to accept `const IndexCatalogEntry* index` and read `FindIndexExprKeyStats(index->index_id, pos)` for expression key positions.
  - Extend `EstimateSingleComparisonSelectivityT` (`selectivity_extended.cpp:155`) on `BoundExpr` to match non-column LHS against `table_stats->index_stats` (gating partial indexes on `PredicateImplies(enclosing_conjuncts, *bound_pred)`).
  - Scale partial index scan estimated rows and B-Tree depth cost by `indexed_frac` in `CostModel::BuildIndexScanAccessPath` / `EstimateIndexScanCost`.

- [ ] **Step 5: Build and verify Task 5 tests + existing CBO/stats regression suite + layer firewall**
  - Build `rocksql_integration_tests` and `rocksql_execution_tests`.
  - Run `ctest --test-dir build --output-on-failure -R "ExprPartialIndexCbo|StatsAnalyzer|Selectivity|CostModel"`.
  - Run `python3 scripts/check_layer_deps.py` and confirm PASSED.

- [ ] **Step 6: Commit Task 5**
  - `git add` Task 5 files and commit with message: `feat(cbo): collect expression and partial index statistics in ANALYZE and integrate selectivity`.

---

### Task 6: Part 2A Live Wire E2E Coverage, SQL Reference Update, ASan+UBSan, and Full Verification

**Files:**
- Create: `tests/e2e/test_document_indexing.py`
- Modify: `docs/query/sql-reference.md`

**Interfaces:**
- Consumes: All Part 2A features delivered in Tasks 1–5.
- Produces: Live TCP `psycopg3` E2E regression suite for Part 2A (ready to expand with Part 2B GIN tests later) and updated SQL reference documentation.

- [ ] **Step 1: Add live TCP `psycopg3` E2E tests in `tests/e2e/test_document_indexing.py`**
  - `test_generated_stored_columns_e2e`: `CREATE TABLE` with `GENERATED ALWAYS AS (...) STORED`, `INSERT`, `UPDATE`, `COPY FROM`, `ALTER TABLE ADD/RENAME/DROP EXPRESSION`, `pg_attribute`/`pg_attrdef` inspection, and `428C9` error check over live PG wire protocol.
  - `test_expr_and_partial_btree_indexes_e2e`: `CREATE INDEX` (expression, mixed, partial unique), `ON CONFLICT ... WHERE`, `ANALYZE`, `EXPLAIN` plan verification (expression `IndexScan`, `doc['k']` canonical match, partial `IndexScan`, sort elision, skewed `SeqScan` fallback), and `pg_get_indexdef` / `pg_index` inspection over live PG wire protocol.

- [ ] **Step 2: Update `docs/query/sql-reference.md`**
  - Document `GENERATED ALWAYS AS (expr) STORED` columns, `ALTER TABLE ... ALTER COLUMN ... DROP EXPRESSION [IF EXISTS]`, Expression B-Tree indexes, Partial B-Tree indexes (`WHERE`), `ON CONFLICT (expr) WHERE ...`, and `ANALYZE` expression/partial statistics.

- [ ] **Step 3: Full verification gate (build, CTest, ASan+UBSan, live E2E, compile firewall)**
  - Build standard `build/` (`rocksql-server` + all test binaries) with 0 `src/` warnings.
  - Build `build-asan/` (`rocksql_storage_txn_tests`, `rocksql_frontend_opt_tests`, `rocksql_execution_tests`, `rocksql_integration_tests`) and run all Part 2A tests with `ASAN_OPTIONS=detect_container_overflow=0`.
  - Run full non-E2E CTest suite (`ctest --test-dir build --output-on-failure -LE e2e -j`) and live wire E2E (`.venv/bin/pytest tests/e2e/test_document_indexing.py -v`).
  - Run `python3 scripts/check_layer_deps.py` and confirm 0 errors, 0 SCCs, 0 oversized TUs.

- [ ] **Step 4: Commit Task 6**
  - `git add tests/e2e/test_document_indexing.py docs/query/sql-reference.md` and commit with message: `test(index): add Part 2A live wire E2E coverage and update SQL reference`.
