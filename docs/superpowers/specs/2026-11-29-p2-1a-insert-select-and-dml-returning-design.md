# Phase 2.1a: `INSERT ... SELECT` & `INSERT / UPDATE / DELETE ... RETURNING` (`R4` DML Output Streaming) Design

**Date:** 2026-11-29  
**Roadmap Reference:** [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md) — Phase 2, Item 1 (Part A: `INSERT ... SELECT` + `RETURNING` / `R4`)

---

## 1. Motivation & Scope

Real-world OLTP applications and ORMs rely heavily on two foundational DML capabilities currently rejected in [parse_stmt.cpp](file:///Users/by291/devel/cpp/rocksql/src/parser/parse_stmt.cpp#L900-L1078):

1. **`INSERT INTO target [(cols...)] [WITH ...] SELECT / UNION / VALUES ...`**: Bulk data ingestion, table-to-table migrations, self-insertion (`INSERT INTO t SELECT ... FROM t`), and CTE-sourced inserts.
2. **`INSERT / UPDATE / DELETE ... RETURNING <target_list>` (incl. `R4` DML Output Streaming)**: Returning inserted/updated/deleted rows (`RETURNING *`, `RETURNING t.*`, arbitrary scalar expressions, subqueries, and column aliases) directly from DML without extra round-trip `SELECT`s—over both Simple Query and Extended Query (`Describe` -> `RowDescription`, `Execute` -> `DataRow` + `PortalSuspended` pagination + authentic `INSERT 0 N` / `UPDATE N` / `DELETE N` command tags).

*(Part B — Phase 2.1b — will build directly on this DML output streaming foundation to add `INSERT ... ON CONFLICT (UPSERT)` and `UPDATE ... FROM` / `DELETE ... USING`.)*

---

## 2. Architectural Design

### 2.1 Parser & AST (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`, `src/server/mdl_extractor.cpp`)

- **`ast::InsertStmt`**:
  - Allow target table alias (`INSERT INTO t AS alias ... RETURNING alias.id` via `ParseRangeVar(*stmt.relation, /*allow_alias=*/true)`).
  - Add `std::vector<ast::CteDef> ctes;` (supporting `WITH c AS (...) INSERT INTO t SELECT ...` while keeping `WITH RECURSIVE` rejected via existing `ParseWithClause`).
  - Add `std::unique_ptr<ast::SelectStmt> query;`:
    - Plain `INSERT INTO t VALUES (...), ...` (with no `ORDER BY`/`LIMIT`/`OFFSET`/`WITH`/`FOR UPDATE`/set-op) keeps the existing fast `values_rows` path.
    - Any `INSERT INTO t SELECT ...`, `INSERT INTO t (SELECT ... UNION ...)`, `INSERT INTO t VALUES (...) ORDER BY ... LIMIT ...`, or `INSERT INTO t WITH ... SELECT ...` parses `inner_sel` via `ParseSelectStmt(inner_sel)` into `out->query`.
  - Add `std::vector<ast::TargetEntry> returning;` parsed via `ParseTargetList(returning_clause)`.
- **`ast::UpdateStmt` & `ast::DeleteStmt`**:
  - Add `std::vector<ast::TargetEntry> returning;` parsed via `ParseTargetList(returning_clause)`.
- **MDL Extraction (`src/server/mdl_extractor.cpp`)**:
  - `INSERT`: acquire `SHARE` MDL on target table, walk top-level `s.ctes`, walk `s.query` (acquiring `SHARE` MDL on all read source tables), walk `s.values_rows`, and walk `s.returning` (so `RETURNING (SELECT ... FROM other)` locks `other` too).
  - `UPDATE` / `DELETE`: walk `s.returning` in addition to assignments and `WHERE`.

### 2.2 Binder (`src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`, `src/binder/binder_internal.hpp`)

- **Shared `BindReturningClause` helper**:
  - Builds a target-table `BindContext` with `MakeBaseTableColumns(*table)` (user columns only, hiding internal `_rowid`), target alias (or table name), and `target_table_index`.
  - Rejects aggregate functions in `RETURNING` with PostgreSQL SQLSTATE `42803` (`"aggregate functions are not allowed in RETURNING"`).
  - Expands `*` and `table_or_alias.*` into all user columns of the target table.
  - Binds each target expression (including scalar functions, casts, `$n` parameters, and correlated/uncorrelated subqueries referencing target columns!) and infers output column names identically to `SELECT` (`alias` > column name > `?column?`).
- **`BindInsert` (`BoundInsert`)**:
  - Adds `uint64_t table_index`, `std::unique_ptr<BoundSelect> source_query`, and `std::vector<BoundSelectItem> returning_list`.
  - When `stmt.query != nullptr`:
    1. Prepends top-level `stmt.ctes` (if any) into `stmt.query`'s CTE scope so `WITH c AS (...) INSERT INTO t SELECT * FROM c` resolves cleanly (rejecting duplicate CTE names per PG rules).
    2. Binds `source_query` via `BindSelectStatement`.
    3. Validates `source_query->select_list.size() == target_col_indices.size()` (else `42601`: `"INSERT has more expressions than target columns"` / `"INSERT has more target columns than expressions"`).
    4. Validates assignment compatibility of every `i`-th source column against `table->columns[target_col_indices[i]].type`:
       - If a source select item is an unresolved `$n` parameter (`SQL_NULL`), records the inferred target column type into `ParamBindState` so `INSERT INTO t (id) SELECT $1 FROM src` infers `$1` cleanly!
       - Rejects incompatible types at bind time with `42804` (`DATATYPE_MISMATCH`).
  - Binds `stmt.returning` (when non-empty) against `target_table_index` + target alias.
- **`BindUpdate` & `BindDelete`**:
  - Add `std::vector<BoundSelectItem> returning_list` to `BoundUpdate` and `BoundDelete`.
  - Bind `stmt.returning` against the already-allocated `target_table_index` + `stmt.target.alias` (`UPDATE` returns post-update new rows; `DELETE` returns deleted old rows).

### 2.3 Logical Plan, Optimizer & Physical Plan (`logical_plan.hpp`, `logical_planner.cpp`, `optimizer/*.cpp`, `physical_plan.hpp`, `physical_planner.cpp`, `explain.cpp`)

- **DML Plan Output Semantics**:
  - `LogicalInsert`, `LogicalUpdate`, `LogicalDelete` gain `bool has_returning = false` and `uint64_t table_index`.
  - When `has_returning == false`: `schema = {}`, `bindings = {}` (100% identical to today).
  - When `has_returning == true`: `schema` = all target user columns `[col_0 .. col_{user_cols - 1}]`, `bindings` = `[{table_index, 0} .. {table_index, user_cols - 1}]`, and `LogicalPlanner` wraps the DML node in a standard `LogicalProjection(returning_exprs, returning_schema, std::move(dml_node), AllocateTableIndex())`!
- **`BuildInsertPlan` for `INSERT ... SELECT`**:
  - Builds `child = Planner::CreateLogicalPlan(*ins.source_query)`.
  - Wraps `child` in an alignment `LogicalProjection` that maps each `target_col_indices[i]` to `child->bindings[i]` (with `EnsureCast` to target column type) and fills omitted user columns with typed `BoundConstantExpr(Value::Null(col.type))`, guaranteeing `PhysicalInsert::Consume` always receives an exact `[col_0 .. col_{user_cols - 1}]` chunk regardless of column order, omitted columns, or `UNION` sources.
- **Optimizer Integration**:
  - `index_selection.cpp`: recurse into `LogicalInsert`'s child with `preserve_all = false` and `child->bindings` so `INSERT INTO dst SELECT ... FROM src WHERE src.id = 5` selects `IndexScan` on `src`.
  - `column_pruning.cpp`: for `LogicalInsert`, prune `children[0]` with `child->bindings` (`preserve_all = false`) so `INSERT INTO dst SELECT a FROM wide_src` prunes unused source columns; keep `preserve_all = true` for `LogicalUpdate` and `LogicalDelete` (full base rows required for index maintenance and EPQ).
  - `predicate_pushdown.cpp`: `LogicalInsert`, `LogicalUpdate`, `LogicalDelete` remain strict pushdown barriers (wrapping any incoming predicates above the DML node and recursing into `children[0]` with `{}`).
  - `cost_model.cpp`: `ResolvePhysicalColumnSources` returns `std::vector<ColumnStatSource>(node.schema.size())` for `INSERT`/`UPDATE`/`DELETE` (handling non-empty `schema` cleanly when `has_returning == true`).
- **Physical Plan & `EXPLAIN`**:
  - `PhysicalInsertNode`, `PhysicalUpdateNode`, `PhysicalDeleteNode` carry `bool has_returning = false` and `schema` (user columns when `has_returning`, `{}` otherwise).
  - `FormatNodeLine` appends ` (returning=true)` (or `, returning=true` for `Update`) only when `has_returning == true`, preserving 100% existing `EXPLAIN` output when `has_returning == false`.

### 2.4 `R4` DML Output Streaming (`dml_operators.hpp`, `insert.cpp`, `update.cpp`, `delete.cpp`, `pipeline.{hpp,cpp}`)

- **Columnar `DmlReturningState` & `DmlReturningSource`**:
  - `DmlReturningState` holds `std::vector<LogicalType> output_types`, `std::vector<DataChunk> chunks`, `uint64_t rows_affected = 0`, and `bool finalized = false`.
  - `AppendRow(std::span<const Value> user_row)` appends directly into the tail columnar `DataChunk` (allocating a fresh `kStandardVectorSize`-capacity chunk when full), avoiding row-oriented `std::vector<std::vector<Value>>` materialization.
  - `DmlReturningSource final : public PhysicalSource` drains `state_->chunks` via zero-copy `DrainBufferedDataChunk`.
- **DML Sink Capture Points**:
  - `PhysicalInsert`: after buffering row + index puts into `txn_`, appends `full_row_values[0 .. user_col_count)` into `returning_state_` (when non-null); marks finalized in `Finalize()`.
  - `PhysicalDelete`: after buffering row + index deletes into `txn_`, appends authoritative (possibly EPQ-refreshed) `row_vals[0 .. user_col_count)` into `returning_state_`; marks finalized in `Finalize()`.
  - `PhysicalUpdate`:
    - Fast path (`ApplyStreamingUpdateRow`): appends `new_row[0 .. user_col_count)` into `returning_state_`.
    - Slow path (`FinalizeSlowPath`): during Step C2 (`ForEachPlan`, strictly AFTER all intra-statement and external uniqueness checks succeed!), decodes `plan.new_encoded_row` via `RowCodec::DecodeRow` into user columns before moving `plan.new_encoded_row` into `txn_->BufferPut`, and appends into `returning_state_` (zero extra RAM during slow-path buffering and zero leakage on `23505` abort!).
- **Multi-Pipeline Lowering (`PipelineBuilder`)**:
  - When `PhysicalInsertNode` / `PhysicalUpdateNode` / `PhysicalDeleteNode` is the root (`has_returning == false`): unchanged terminal `PhysicalSink` path (`returning_state == nullptr`).
  - When encountered inside `BuildPipelineChain` (`has_returning == true`, underneath a `PhysicalProjectionNode`):
    1. Builds the DML producer pipeline ending in `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete` attached to a shared `DmlReturningState` (and records `&node` in telemetry).
    2. Appends that pipeline to `*pipelines`.
    3. Returns `DmlReturningSource(returning_state)` (tagged with `&node`) feeding the downstream `PhysicalProjection(returning_exprs) -> QueryResultSink` pipeline!

### 2.5 Session & PG Wire Protocol (`session.cpp`, `session_extended.cpp`, `session_ddl.cpp`)

- **`Session::ExecutePlanInTxn` (`src/server/session.cpp`)**:
  - Determines command tag from `bound.kind` (not `physical_plan.kind` alone!):
    - `BoundStmtKind::INSERT`: `affected = (physical_plan.kind == INSERT) ? exec->rows_affected() : rows.size()`, `command_tag = "INSERT 0 " + affected`.
    - `BoundStmtKind::UPDATE`: `affected = (physical_plan.kind == UPDATE) ? exec->rows_affected() : rows.size()`, `command_tag = "UPDATE " + affected`.
    - `BoundStmtKind::DELETE`: `affected = (physical_plan.kind == DELETE) ? exec->rows_affected() : rows.size()`, `command_tag = "DELETE " + affected`.
  - When `RETURNING` is present (`physical_plan.kind == PROJECTION`), populates `result.columns = physical_plan.schema`, `result.rows = exec->TakeResultRows()`, `result.rows_affected = affected`, and the authentic DML `command_tag`.
- **Extended Query (`src/server/session_extended.cpp`)**:
  - In `Session::Parse`: treats `INSERT`/`UPDATE`/`DELETE` with non-empty `returning_list` as `returns_rows = true` and populates `entry.columns = logical_res.value()->schema` so `DescribeStatement` / `DescribePortal` sends `RowDescription` (not `NoData`), and `ExecutePortal` streams `DataRow`s (supporting `max_rows` pagination) followed by `CommandComplete("INSERT 0 N" / "UPDATE N" / "DELETE N")`!

---

## 3. Verification Strategy

- **Unit & Integration Tests** (`tests/integration/p2_1a_insert_select_returning_test.cpp`):
  1. `INSERT ... SELECT`: column reordering, omitted nullable columns, implicit assignment casts, `42804` type mismatch, `42601` arity mismatch, `WITH` CTE source, `UNION` / `ORDER BY` / `LIMIT` source, `IndexScan` & column pruning on wide source tables, `$n` parameter inference (`INSERT INTO t (id) SELECT $1 FROM src`), and Halloween-safe self-insert (`INSERT INTO t SELECT id + 100, v FROM t`).
  2. `INSERT / UPDATE / DELETE ... RETURNING`: `RETURNING *`, `RETURNING alias.*`, arbitrary expressions & aliases, `RETURNING (SELECT ...)` subqueries (reusing P1.4 pre-planning), `42803` aggregate rejection in `RETURNING`, `NOT NULL` / `UNIQUE` failure atomicity (no partial rows), `UPDATE` spillable slow-path PK-shifting `RETURNING` (e.g. `UPDATE t SET id = id + 1 RETURNING id, v`), keyless tables (`_rowid` hidden from `RETURNING *`), `READ COMMITTED` concurrent EPQ `UPDATE`/`DELETE ... RETURNING` (returning refreshed row / skipping deleted row), and `EXPLAIN [ANALYZE]`.
  3. Extended Query: `Parse` / `DescribeStatement` (`RowDescription` + parameter OIDs) / `Bind` / `ExecutePortal` with `max_rows` pagination & `PortalSuspended` + authentic `INSERT 0 N` / `UPDATE N` / `DELETE N` command tags.
- **PG Wire E2E** (`tests/e2e/test_m4_ecosystem.py`):
  - Live TCP `psycopg3` verification of `INSERT ... SELECT`, `INSERT/UPDATE/DELETE ... RETURNING` (including parameterized `%t`, slow-path PK update `RETURNING`, `cur.rowcount` / `statusmessage`, `EXPLAIN ANALYZE`, and error recovery).
- **Full Regression Gate**: 0 warnings under `-Wall -Wextra -Wpedantic`, 100% pass across all unit, integration, `sqllogictest`, and E2E pytest suites.
