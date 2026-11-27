# RockSQL Milestone 4 — Extended PG Ecosystem Compatibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver PostgreSQL v3 Extended Query Protocol (`$1..$n` prepared statements & portals), derived tables, non-recursive CTEs (`WITH`), correlated & uncorrelated subqueries (`EXISTS`/`IN`/scalar) with `SEMI`/`ANTI` hash-join decorrelation, and virtual `pg_catalog` views supporting live PostgreSQL 18 `psql` `\dt`, `\d <table>`, `\di`, and `\bind`.

**Architecture:** Milestone 4 layers three tightly coupled ecosystem capabilities directly onto RockSQL's M1–M3 architecture: (1) positional parameter (`$1..$n`) inference & runtime binding powering PG v3 Extended Query (`Parse`/`Bind`/`Describe`/`Execute`/`Close`/`Flush`/`Sync`) in `PgWire`, `Session`, and `PgServer`; (2) relational subqueries (`FROM (...)`, `WITH` CTEs, and correlated/uncorrelated `EXISTS`/`IN`/scalar `SubLink`s) combining a general `SubqueryExecutor` with an RBO `SEMI`/`ANTI` hash-join decorrelation pass; and (3) a live `Catalog`-backed `VirtualScan` exposing `pg_catalog` tables + PG regex operators + catalog metadata functions so real `psql` meta-commands execute natively over the SQL engine.

**Tech Stack:** Portable C++20, CMake + Ninja, vcpkg manifest (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`), local `psql` (PostgreSQL 18) for live wire E2E verification, embedded `sqllogictest` runner.

**Spec:** [`docs/superpowers/specs/2026-11-26-rocksql-design.md`](../specs/2026-11-26-rocksql-design.md) (§13.2 Extended Query Protocol, §14 Milestone 4).

## Global Constraints

- **Language & Build:** Portable C++20; 0 compiler warnings under `-Wall -Wextra -Wpedantic` across Apple Clang and Linux Clang/GCC; no bare `__int128` outside `src/common/type.hpp` (use `Int128`/`UInt128`).
- **Error Handling:** Never throw raw C++ exceptions across engine boundaries; return `Status` or `Result<T>` with exact 5-character PostgreSQL SQLSTATE codes (`21000`, `2201B`, `26000`, `34000`, `42P18`, `08P01`, `0A000`, etc.).
- **User Coding Style Mandate:** Clean, readable C++20 with **logical blank lines** separating conceptual blocks and **rich, thorough explanatory comments** documenting design intent, protocol framing, invariants, and algorithms.
- **Branching & Workflow:** Commit directly on `main` (explicit user instruction: no worktree). Keep `main` 100% warning-free and green at every commit.
- **Locking & MVCC Invariants:** Strict lock hierarchy `schema_lock_ -> cache_mu_ -> {commit_mutex_, seq_mu_}`; never acquire `schema_lock_` inside `Catalog` methods; preserve explicit transaction `IDLE` (`'I'`) / `IN_TXN` (`'T'`) / `FAILED_TXN` (`'E'`) semantics and `txn_schema_lock_` destruction ordering.
- **Sandbox Test Split:** Run non-loopback CTest suites sandboxed (`ctest --preset default -E 'psql_.*_test' --output-on-failure`); run loopback live `psql` E2E suites separately (`ctest --preset default -R 'psql_.*_test' --output-on-failure`).

## Review Focus

1. **Extended Query error-skipping & transaction state machine (pinned in Task 2 & Task 7):** Any parse, bind, describe, or execution error during a pipelined Extended Query sequence MUST send `ErrorResponse`, transition explicit `IN_TXN` -> `FAILED_TXN`, and discard all subsequent Extended Query frames until `Sync` (`'S'`) before emitting `ReadyForQuery`, without corrupting wire framing or leaking portals.
2. **Scalar subquery cardinality & `NOT IN` three-valued NULL traps (pinned in Task 4 & Task 5):** A scalar subquery emitting `> 1` row MUST fail with SQLSTATE `21000` (`CARDINALITY_VIOLATION`) and `0` rows MUST yield `NULL`; `x NOT IN (SELECT y ...)` where the subquery returns ANY `NULL` MUST yield `UNKNOWN`/false (never `TRUE` unless the subquery is empty), and the optimizer MUST NEVER decorrelate nullable `NOT IN` into an unsafe `ANTI` join.
3. **Correlated subquery scoping, CTE reuse & column-pruning safety (pinned in Task 3 & Task 4):** Reusing one CTE twice with distinct aliases (`WITH c AS (...) SELECT a.id, b.id FROM c a JOIN c b ON ...`), correlated outer references inside `SELECT`/`WHERE`/`HAVING`/`CASE`/`UPDATE`/`DELETE`, and top-down column pruning MUST preserve exact `col_idx` mappings without corrupting outer references or dropping columns needed by correlated subqueries.
4. **Prepared statement / portal lifetime across DDL & `max_rows` portal suspension (pinned in Task 2 & Task 7):** Executing a portal with `max_rows > 0` MUST emit `PortalSuspended` (`'s'`) and resume cleanly on the next `Execute` without re-running DML side effects; a prepared statement referencing a table dropped between `Parse` and `Execute` MUST fail cleanly with `42P01` without dereferencing stale pointers or deadlocking `schema_lock_`.
5. **Real PostgreSQL 18 `psql` `\dt`, `\d <table>`, `\di`, `\bind` fidelity (pinned in Task 6 & Task 7):** Live Homebrew `psql` 18 meta-commands and `\bind` parameterized queries against `rocksql-server` MUST succeed cleanly over the real SQL engine (including `OPERATOR(pg_catalog.~)`, `COLLATE pg_catalog.default`, `pg_table_is_visible`, `format_type`, `pg_get_indexdef`, and correlated `pg_attrdef`/`pg_collation` scalar subqueries).

---

## File Map

| File | Responsibility | Task |
|---|---|---|
| `src/common/status.hpp` | Add M4 SQLSTATEs (`21000`, `2201B`, `26000`, `34000`, `42P18`, `08P01`) | T1 |
| `src/common/type.hpp` | Add `LogicalType::FromPgOid(uint32_t)` and `JoinType::{SEMI, ANTI}` | T1, T5 |
| `src/parser/ast.hpp`, `src/parser/parser.cpp` | Parse `$1..$n` (`ParamRef`), PG type aliases (`oid`, `name`, `varchar`, `int2`, `float4`), `WITH` CTEs, `RangeSubselect`, `SubLink`, `CollateClause`, regex `~`/`!~`/`~*`/`!~*` & `OPERATOR(pg_catalog.~)` | T1, T3, T4, T6 |
| `src/binder/bound_expr.hpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.hpp`, `src/binder/binder.cpp` | Parameter binding & inference (`BoundParamExpr`, `BindOptions`), CTE & derived-table binding (`BoundSubqueryTableRef`), correlated/uncorrelated `BoundSubqueryExpr` & `BoundOuterColRefExpr`, virtual `pg_catalog` & catalog built-in binding | T1, T3, T4, T6 |
| `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/planner.cpp`, `src/planner/explain.cpp` | `LogicalSubquery`, `LogicalVirtualScan`, `PhysicalVirtualScan`, `SEMI`/`ANTI` join lowering & `EXPLAIN` formatting | T3, T5, T6 |
| `src/optimizer/optimizer.hpp`, `src/optimizer/rbo.cpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/subquery_decorrelate.cpp` | Param/subquery-safe constant folding & pruning, derived-table pushdown, `SEMI`/`ANTI` subquery decorrelation, virtual-scan costing | T1, T3, T4, T5, T6 |
| `src/execution/exec_context.hpp`, `src/execution/expression_executor.{hpp,cpp}`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/operator.hpp`, `src/execution/operators/hash_join.cpp`, `src/execution/operators/virtual_scan.cpp` | `ExecContext` (runtime params + correlated outer row + `SubqueryExecutor`), `HashJoin` `SEMI`/`ANTI`, `PhysicalVirtualScan`, regex & catalog scalar functions | T1, T4, T5, T6 |
| `src/server/pg_wire.{hpp,cpp}`, `src/server/session.{hpp,cpp}`, `src/server/pg_server.cpp` | PG v3 Extended Query framing (`P`/`B`/`D`/`E`/`C`/`H`/`S` & `1`/`2`/`3`/`t`/`n`/`s`), `Session` prepared statements & suspendable portals, `PgServer` skip-until-`Sync` loop | T2 |
| `tests/unit/m4_params_test.cpp`, `tests/unit/m4_extended_wire_test.cpp`, `tests/integration/m4_cte_derived_test.cpp`, `tests/integration/m4_subquery_exec_test.cpp`, `tests/integration/m4_decorrelate_test.cpp`, `tests/integration/m4_pg_catalog_test.cpp`, `tests/integration/psql_m4_e2e_test.cpp`, `tests/sqllogictest/suites/{subqueries_ctes,pg_catalog}.test` | Unit, integration, live `psql` 18 E2E, and `sqllogictest` verification | T1–T8 |

---

### Task 1: Positional Parameters (`$1..$n`) Across Parser, Binder, Planner & Execution

**Files:**
- Modify: `src/common/status.hpp`, `src/common/type.hpp`
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/binder.hpp`, `src/binder/binder.cpp`
- Modify: `src/optimizer/rbo.cpp`, `src/planner/planner.cpp`
- Create: `src/execution/exec_context.hpp`
- Modify: `src/execution/expression_executor.hpp`, `src/execution/expression_executor.cpp`, `src/execution/operator.hpp`, `src/execution/pipeline.hpp`, `src/execution/pipeline.cpp`, `src/execution/operators/{filter,projection,values,sort,hash_agg,hash_join,nested_loop_join,update}.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/m4_params_test.cpp`

**Interfaces:**
- Consumes: M1–M3 `Parser`, `Binder`, `Planner`, `Optimizer`, `ExpressionExecutor`, `PipelineExecutor`.
- Produces:
  - New `SqlState` entries in `src/common/status.hpp`:
    - `CARDINALITY_VIOLATION` (`"21000"`)
    - `INVALID_REGULAR_EXPRESSION` (`"2201B"`)
    - `INVALID_SQL_STATEMENT_NAME` (`"26000"`)
    - `INVALID_CURSOR_NAME` (`"34000"`)
    - `INDETERMINATE_DATATYPE` (`"42P18"`)
    - `PROTOCOL_VIOLATION` (`"08P01"`)
  - `LogicalType::FromPgOid(uint32_t oid)` in `src/common/type.hpp` (`0 -> SQL_NULL`, `16 -> BOOLEAN`, `20/26 -> INT8`, `21/23 -> INT4`, `25/19/18/1042/1043 -> TEXT`, `700/701 -> FLOAT8`, `1082 -> DATE`, `1114 -> TIMESTAMP`, `1700 -> Numeric()`, else `INVALID`).
  - Parser type aliases (`oid -> INT8`, `name/varchar/character varying/bpchar/"char" -> TEXT`, `int2/smallint -> INT4`, `float4/real -> FLOAT8`) and `ast::ParamExpr` (`ExprKind::PARAM`, `uint32_t param_idx` 1-based from `ParamRef.number`).
  - `BoundParamExpr` (`BoundExprKind::PARAM`, `uint32_t param_idx` 1-based, `LogicalType return_type`).
  - `Binder::BindWithParams(const ast::Statement& stmt, const Catalog& catalog, const std::vector<LogicalType>& param_type_hints, std::vector<LogicalType>* out_param_types)` (while keeping existing `Binder::Bind(stmt, catalog)` rejecting `$n` with `42P18` when unbound parameters appear in Simple Query!).
  - `struct ExecContext` in `src/execution/exec_context.hpp` carrying `const std::vector<Value>* params = nullptr;` (extended in Task 4 for correlated outer rows and `SubqueryExecutor*`).
  - `ExpressionExecutor::Evaluate(expr, chunk, out_vec, const ExecContext* ctx = nullptr)` and `ExpressionExecutor::Select(pred, chunk, out_sel, const ExecContext* ctx = nullptr)` and `PipelineBuilder::BuildExecutor(plan, txn, catalog, collect_telemetry = false, const ExecContext* ctx = nullptr)`.

- [ ] **Step 1: Write the failing test `tests/unit/m4_params_test.cpp`**

Create `tests/unit/m4_params_test.cpp` and register `m4_params_test` in `CMakeLists.txt`, testing:
- `Parser::Parse("SELECT $1 + 1, $2 FROM t WHERE id = $1 AND name = $2")` produces `ast::ParamExpr` with 1-based indices `1` and `2`.
- `Binder::BindWithParams` infers `$1 -> INT4`, `$2 -> TEXT` from `WHERE id = $1 AND name = $2`, and accepts explicit hints (e.g., `INT8`, `NUMERIC(10,2)`), and infers `$1..$n` in `INSERT INTO t VALUES ($1, $2)`, `UPDATE t SET name = $1 WHERE id = $2`, `DELETE FROM t WHERE id = $1`.
- Rejects parameter index gaps (`SELECT $2` without `$1` -> `42P18`), conflicting incompatible parameter usage (`WHERE id = $1 AND name = $1` -> `42883`), unresolved bare `SELECT $1` without hint (`42P18`), and `$1` inside plain `Binder::Bind` (`42P18`).
- `Optimizer` constant-folding NEVER folds `BoundParamExpr`, and `PipelineBuilder::BuildExecutor` evaluates parameterized `SELECT`, `INSERT`, `UPDATE`, `DELETE` cleanly with different `ExecContext::params` (including `Value::Null(...)` and runtime type mismatch returning `22P02`/`42883`).
- `LogicalType::FromPgOid` round-trips every supported PG OID cleanly.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m4_params_test`
Expected: FAIL (missing `ExecContext`, `BoundParamExpr`, `BindWithParams`, `FromPgOid`).

- [ ] **Step 3: Implement parameter AST, type inference, planner/optimizer handling, and `ExecContext`**

Key design details:
- In `Binder::BindWithParams`: pre-size `param_types` to `max(param_type_hints.size(), max_referenced_param_idx)`. When binding `ast::ParamExpr(idx)` with a contextual expected type (comparison peer, `INSERT` target column, `UPDATE SET` column, arithmetic peer, explicit `CAST($1 AS ...)`), unify with any existing type for `idx` via `CommonSuperType` (or adopt the peer type if currently `SQL_NULL`). After binding the statement, verify every slot `1..N` is resolved (not `SQL_NULL`/`INVALID`; otherwise return `42P18`), and patch all `BoundParamExpr` nodes with the final resolved type for their `param_idx`.
- In `Optimizer` (`rbo.cpp`, `cost_model.cpp`): treat `BoundParamExpr` as non-constant (never fold, never extract static `IndexScanSpec` bounds from an unresolved param — index selection gracefully falls back to `SeqScan` unless bound to a constant; `LIMIT $1` / `OFFSET $2` remains rejected with `0A000` or resolved at execute time if desired — keeping `LIMIT`/`OFFSET` constant-only in M4 is clean and explicit if documented, or evaluate constant/param cleanly).
- In `ExpressionExecutor`: evaluate `BoundParamExpr` as a `CONSTANT` vector populated from `ctx->params->at(param_idx - 1)` (returning `INTERNAL_ERROR` if `ctx == nullptr` or index out of bounds; coercing `Value::Null` to `expr.return_type`). Thread `const ExecContext*` through all `PhysicalOperator`/`PhysicalSource`/`PhysicalSink` constructors that invoke `ExpressionExecutor`.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (25/25 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/ src/parser/ src/binder/ src/planner/ src/optimizer/ src/execution/ tests/unit/m4_params_test.cpp
git commit -m "feat(params): add positional \$1..\$n parameter parsing, binding, and ExecContext execution"
```

---

### Task 2: PG v3 Extended Query Protocol (`PgWire`, `Session` Prepared Statements/Portals, `PgServer`)

**Files:**
- Modify: `src/common/status.hpp` (add `DUPLICATE_PREPARED_STATEMENT` `"42P05"`)
- Modify: `src/server/pg_wire.hpp`, `src/server/pg_wire.cpp`
- Modify: `src/server/session.hpp`, `src/server/session.cpp`
- Modify: `src/server/pg_server.hpp`, `src/server/pg_server.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/m4_extended_wire_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`Binder::BindWithParams`, `LogicalType::FromPgOid`, `ExecContext`, new `SqlState`s), M2 `Session` transaction state machine (`IDLE`/`IN_TXN`/`FAILED_TXN`).
- Produces:
  - Extended `FrontendMessage` fields & decoders in `PgWire::ReadMessage(int fd)`:
    - `'P'` (`Parse`): `stmt_name`, `query`, `std::vector<uint32_t> param_oids`
    - `'B'` (`Bind`): `portal_name`, `stmt_name`, `std::vector<int16_t> param_formats`, `std::vector<std::optional<std::string>> param_values` (`std::nullopt` for length `-1` NULL), `std::vector<int16_t> result_formats`
    - `'D'` (`Describe`): `describe_target` (`'S'` statement or `'P'` portal), `target_name`
    - `'E'` (`Execute`): `portal_name`, `uint32_t max_rows` (`0` = unlimited)
    - `'C'` (`Close`): `close_target` (`'S'` or `'P'`), `target_name`
    - `'H'` (`Flush`), `'S'` (`Sync`)
  - New `PgWire` backend encoders:
    - `SendParseComplete(int fd)` (`'1'`, len 4)
    - `SendBindComplete(int fd)` (`'2'`, len 4)
    - `SendCloseComplete(int fd)` (`'3'`, len 4)
    - `SendParameterDescription(int fd, const std::vector<LogicalType>& param_types)` (`'t'`)
    - `SendRowDescription(int fd, const std::vector<ColumnSchema>& columns)` (`'T'`)
    - `SendNoData(int fd)` (`'n'`, len 4)
    - `SendDataRow(int fd, const std::vector<Value>& row)` (`'D'`)
    - `SendCommandComplete(int fd, std::string_view tag)` (`'C'`)
    - `SendPortalSuspended(int fd)` (`'s'`, len 4)
  - `Session` Extended Query API (`src/server/session.hpp`):
    - `struct StatementDescription { std::vector<LogicalType> param_types; std::vector<ColumnSchema> columns; bool returns_rows = false; };`
    - `struct PortalExecuteResult { std::vector<ColumnSchema> columns; std::vector<std::vector<Value>> rows; std::string command_tag; bool suspended = false; bool empty_query = false; };`
    - `Status Parse(const std::string& stmt_name, std::string_view sql, const std::vector<uint32_t>& param_oids);`
    - `Status Bind(const std::string& portal_name, const std::string& stmt_name, const std::vector<int16_t>& param_formats, const std::vector<std::optional<std::string>>& param_values, const std::vector<int16_t>& result_formats);`
    - `Result<StatementDescription> DescribeStatement(const std::string& stmt_name);`
    - `Result<StatementDescription> DescribePortal(const std::string& portal_name);`
    - `Result<PortalExecuteResult> ExecutePortal(const std::string& portal_name, uint32_t max_rows);`
    - `Status CloseStatement(const std::string& stmt_name);`
    - `Status ClosePortal(const std::string& portal_name);`
    - `void Sync();`

- [ ] **Step 1: Write the failing test `tests/unit/m4_extended_wire_test.cpp` (pinning Review Focus #1 and #4)**

Create `tests/unit/m4_extended_wire_test.cpp` and register it in `CMakeLists.txt`, testing:
- `PgWire` round-trip encoding/decoding over `socketpair()` for `'P'`, `'B'`, `'D'`, `'E'`, `'C'`, `'H'`, `'S'` and `'1'`, `'2'`, `'3'`, `'t'`, `'T'`, `'n'`, `'D'`, `'C'`, `'s'`.
- `Session` prepared statement lifecycle:
  - Unnamed (`""`) and named (`"s1"`) statements with `$1`, `$2` parameters (text format `0`, NULL parameter `-1`, binary format `1` cleanly rejected with `0A000`).
  - `DescribeStatement` & `DescribePortal` returning accurate `param_types` and `columns` (`NoData` for DML/DDL).
  - `ExecutePortal(portal, max_rows = 2)` over a 5-row result returns 2 rows with `suspended = true`, next call returns 2 rows (`suspended = true`), third call returns 1 row (`suspended = false`, `command_tag = "SELECT 5"`).
  - `ExecutePortal` on DML (`INSERT`/`UPDATE`/`DELETE`) with `max_rows = 1` runs the DML once and never re-executes on repeat calls.
  - Table dropped between `Parse` and `Execute` returns `42P01` cleanly without stale pointer dereference or `schema_lock_` deadlock.
  - Explicit `BEGIN` -> failing `Parse`/`Bind`/`Execute` transitions to `FAILED_TXN` (`'E'`), rejects subsequent queries with `25P02`, and recovers after `ROLLBACK`.
- Sandbox-safe `socketpair()` wire-loop test driving `PgServer::ServeClientFdForTest(int fd, uint32_t backend_pid)` (or factored client-session loop): pipelined `Parse` (bad SQL) + `Bind` + `Execute` + `Sync` verifies the server emits a single `ErrorResponse`, discards `Bind`/`Execute` until `Sync`, and then emits `ReadyForQuery` (`'I'` or `'E'`) with the connection still healthy for the next query! (No loopback TCP port required inside `m4_extended_wire_test`; live TCP + `psql \bind` is verified in Task 7.)

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m4_extended_wire_test`
Expected: FAIL (missing Extended Query methods on `PgWire` and `Session`).

- [ ] **Step 3: Implement `PgWire` Extended Query codecs, `Session` statement/portal store, and `PgServer` Extended Query loop**

Key design details:
- Store `PreparedStatement` as `{std::string sql; std::vector<uint32_t> param_oids; std::vector<LogicalType> param_types; std::vector<ColumnSchema> columns; bool is_empty; bool returns_rows;}` — re-parsing/re-binding from `sql` (or cached AST) under `schema_lock_` on `Execute` guarantees DDL schema changes between `Parse` and `Execute` can never use stale `TableCatalogEntry` pointers!
- Store `Portal` as `{std::string stmt_name; std::vector<Value> bound_params; std::vector<ColumnSchema> columns; bool executed = false; QueryResult materialized_result; size_t row_cursor = 0; bool is_empty = false;}`. On first `ExecutePortal`, execute the statement once and cache `materialized_result`; serve slices of `max_rows` (or all remaining rows when `max_rows == 0`) advancing `row_cursor`, returning `suspended = (row_cursor < rows.size())`!
- In `PgServer::HandleClient`: track `bool in_extended_error = false;`. On any error during `'P'`/`'B'`/`'D'`/`'E'`/`'C'`, send `ErrorResponse`, set `in_extended_error = true`, and skip all subsequent messages except `'S'` (`Sync`) and `'X'` (`Terminate`). When `'S'` arrives, call `session->Sync()`, reset `in_extended_error = false`, and send `ReadyForQuery(session->TransactionStatusChar())`! Note: Simple Query `'Q'` also clears `in_extended_error` and handles its own `ReadyForQuery`.
- Validate `Parse` SQL contains at most 1 statement (0 statements = empty query; > 1 statements -> `42601` `"cannot insert multiple commands into a prepared statement"`, matching PostgreSQL!).
- Close unnamed statement/portal silently overwrites existing `""` entry; named `Parse` on an existing statement name returns `42P05` (or `DUPLICATE_OBJECT` `42710` — add `SqlState::DUPLICATE_PREPARED_STATEMENT` `"42P05"` in `status.hpp`!).

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure` and `ctest --preset default -R 'psql_.*_test' --output-on-failure`
Expected: PASS (26/26 non-loopback + 3/3 `psql` E2E pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/status.hpp src/server/ tests/unit/m4_extended_wire_test.cpp
git commit -m "feat(server): implement PG v3 Extended Query protocol (Parse/Bind/Describe/Execute/Close/Sync)"
```

---

### Task 3: Derived Tables (`FROM (SELECT ...) AS sub`) & Non-Recursive CTEs (`WITH`)

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/rbo.cpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/join_order.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/m4_cte_derived_test.cpp`

**Interfaces:**
- Consumes: M3 multi-table `FROM` / `JoinTableExpr`, `Optimizer::Optimize`, `PipelineExecutor`.
- Produces:
  - `ast::CteDef` (`std::string name; std::vector<std::string> col_aliases; std::unique_ptr<SelectStmt> query;`) attached as `std::vector<CteDef> ctes` on `ast::SelectStmt` (reject `WithClause.recursive == true` with `0A000`, and reject non-`SELECT` CTE bodies with `0A000`).
  - `ast::SubqueryTableExpr` (`TableExprKind::SUBQUERY`, `std::unique_ptr<SelectStmt> query`, `std::string alias`, `std::vector<std::string> col_aliases`) parsed from `RangeSubselect` (require non-empty alias per PostgreSQL `42601` `"subquery in FROM must have an alias"`!).
  - `BoundSubqueryTableRef` (`BoundTableRefKind::SUBQUERY`, `std::unique_ptr<BoundSelect> subquery`, `std::string alias`, `std::vector<std::string> col_names`, `uint32_t col_offset`).
  - `LogicalSubquery` (`LogicalPlanKind::SUBQUERY`, `std::string alias`, `std::vector<ColumnSchema> schema`, `children[0]` = optimized inner logical plan) — lowered transparently in `Planner::CreatePhysicalPlan` to its child physical plan (preserving `schema` rename) so zero extra runtime buffering is required while `Optimizer` optimizes inside `LogicalSubquery`, prunes unused columns across its boundary, and preserves `EXPLAIN` clarity (and supports joining two derived tables / CTEs via DP join order!).

- [ ] **Step 1: Write the failing test `tests/integration/m4_cte_derived_test.cpp` (pinning Review Focus #3)**

Create `tests/integration/m4_cte_derived_test.cpp` and register it in `CMakeLists.txt`, testing:
- Derived table in `FROM`: `SELECT s.dept, s.total FROM (SELECT dept, SUM(salary) AS total FROM emp GROUP BY dept) s WHERE s.total > 100 ORDER BY s.dept`.
- Derived table with column alias list: `SELECT x, y FROM (SELECT id, name FROM emp) AS e(x, y)`.
- Missing alias on `FROM (SELECT 1)` returns `42601`.
- Non-recursive CTE: `WITH hi AS (SELECT id, dept, salary FROM emp WHERE salary >= 100) SELECT dept, COUNT(*) FROM hi GROUP BY dept`.
- Chained CTEs (`WITH a AS (...), b AS (SELECT ... FROM a) SELECT ... FROM b`) and **same CTE referenced twice with distinct aliases** (`WITH c AS (SELECT id, dept FROM emp) SELECT x.id, y.id FROM c x JOIN c y ON x.dept = y.dept AND x.id < y.id`) — verifying exact output and no `col_idx` corruption under RBO column pruning!
- CTE column alias list (`WITH c(a, b) AS (SELECT id, name FROM emp) SELECT a, b FROM c`), duplicate CTE name (`42712` / `42P07`), `WITH RECURSIVE` rejected (`0A000`), and CTE shadowing a base table of the same name (matching PostgreSQL!).
- Derived table joined with base table (`LEFT JOIN (SELECT ...) sub ON ...`) + `EXPLAIN` & `EXPLAIN ANALYZE`.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m4_cte_derived_test`
Expected: FAIL (parser rejects `RangeSubselect` and `WithClause`).

- [ ] **Step 3: Implement derived-table & CTE parsing, binding, planning, and optimizer support**

Key design details:
- In `Parser`: parse `SelectStmt.withClause` (`recursive` -> `0A000`, each `CommonTableExpr` -> `ast::CteDef`) and `RangeSubselect` (`lateral` -> `0A000`, missing alias -> `42601`, `alias.aliasname` + optional `alias.colnames` -> `ast::SubqueryTableExpr`).
- In `Binder`: maintain a lexical `CteScope` (`std::unordered_map<std::string, const ast::CteDef*>`) while binding a `SelectStmt`. Each `CteDef` is validated immediately in order (using only earlier CTEs in scope so forward references are rejected!) and when referenced by an unqualified `TableRef` (no explicit schema!), re-bound into a fresh `BoundSubqueryTableRef` at the current `col_offset` (applying `CteDef::col_aliases` if present and table-ref alias if renamed). Both `BoundSubqueryTableRef` and `TableRef` populate `BindContext::tables` and `BindContext::columns` uniformly so `JOIN`, `USING`, `SELECT *`, `sub.*`, `GROUP BY`, `ORDER BY` all work seamlessly!
- In `Planner` & `Optimizer`:
  - `CreateLogicalPlan` lowers `BoundSubqueryTableRef` by recursively calling `CreateLogicalPlan(*sub.subquery)` and wrapping it in `LogicalSubquery` (applying `col_names` to `schema`).
  - `Optimizer::Optimize` recurses into `LogicalSubquery::children[0]` (running the full M3 RBO/CBO pipeline on the inner query!), updates `CostModel` to estimate `LogicalSubquery` from its child, treats `LogicalSubquery` as a leaf relation in `JoinOrder` (just like `LogicalGet`), and propagates column pruning cleanly across `LogicalSubquery` when its child is a non-distinct/non-limit `LogicalProjection` (or safely preserves all columns when inner has `DISTINCT`/`LIMIT`/`AGGREGATE`!).
  - `Planner::CreatePhysicalPlan` lowers `LogicalSubquery` directly to `CreatePhysicalPlan(*sub.children[0])`, renaming output `ColumnSchema::name` to match `LogicalSubquery::schema`!

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (27/27 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/parser/ src/binder/ src/planner/ src/optimizer/ tests/integration/m4_cte_derived_test.cpp
git commit -m "feat(sql): implement derived tables and non-recursive CTEs (WITH)"
```

---

### Task 4: Expression Subqueries (`EXISTS`, `IN`, Scalar) — Parser, Binder & Correlated/Uncorrelated Execution

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/binder.cpp`
- Modify: `src/optimizer/rbo.cpp`, `src/optimizer/cost_model.cpp`, `src/planner/planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/execution/exec_context.hpp`, `src/execution/expression_executor.cpp`, `src/execution/pipeline.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/m4_subquery_exec_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`ExecContext`, `SqlState::CARDINALITY_VIOLATION` `21000`), Task 3 (`BoundSelect` recursive binding & planning).
- Produces:
  - `ast::SubqueryKind` (`EXISTS`, `IN_SUBQUERY`, `SCALAR`) and `ast::SubqueryExpr` (`ExprKind::SUBQUERY`, `SubqueryKind`, `std::unique_ptr<Expr> test_expr`, `std::unique_ptr<SelectStmt> subquery`) parsed from `libpg-query`'s `SubLink` (`EXISTS_SUBLINK`, `ANY_SUBLINK` with `=` operator, `EXPR_SUBLINK`; other `SubLink` types -> `0A000`).
  - `BoundOuterColRefExpr` (`BoundExprKind::OUTER_COLUMN_REF`, `uint32_t outer_depth` 1-based, `uint32_t outer_col_idx`, `LogicalType return_type`, `std::string col_name`).
  - `BoundSubqueryExpr` (`BoundExprKind::SUBQUERY`, `SubqueryKind`, `std::unique_ptr<BoundExpr> test_expr`, `std::unique_ptr<BoundSelect> subquery`, `std::vector<uint32_t> outer_col_indices` — flat 0-based indices into the immediate enclosing `FROM` schema that this subquery reads so column pruning ALWAYS retains them!).
  - `SubqueryExecutor` callback/interface attached to `ExecContext` (`Transaction*`, `Catalog*`, per-`BoundSubqueryExpr*` uncorrelated result cache, stack of enclosing outer rows for correlated evaluation).

- [ ] **Step 1: Write the failing test `tests/integration/m4_subquery_exec_test.cpp` (pinning Review Focus #2 and #3)**

Create `tests/integration/m4_subquery_exec_test.cpp` and register it in `CMakeLists.txt`, testing:
- **Uncorrelated scalar:** `SELECT (SELECT MAX(x) FROM t)`, `WHERE x > (SELECT AVG(x) FROM t)`, empty scalar returning `NULL`, multi-row scalar returning SQLSTATE `21000` (`CARDINALITY_VIOLATION`)!
- **Uncorrelated `IN` / `NOT IN` (3-valued NULL trap!):**
  - `x IN (SELECT y FROM t2)` matching rows, empty RHS -> `FALSE` (even when `x IS NULL`), `NULL IN (1, 2)` -> `NULL`, `1 IN (2, NULL)` -> `NULL`.
  - `x NOT IN (SELECT y FROM t2)` when `t2` contains `NULL`: MUST return **0 rows** (not falsely true!); when `t2` is empty: returns **all rows** (including `x IS NULL`!); when `t2` has `{10}` and `x` is `{10, 20, NULL}`: returns ONLY `20`!
- **Uncorrelated `EXISTS` / `NOT EXISTS`:** empty vs non-empty subquery, `SELECT NULL` inside `EXISTS` still yields `TRUE`!
- **Correlated `EXISTS` / `NOT EXISTS` / `IN` / Scalar:**
  - `SELECT c.name, (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id) AS cnt FROM customers c ORDER BY c.id` (including customer with 0 orders -> `cnt = 0`!).
  - `SELECT c.name, (SELECT MAX(o.amount) FROM orders o WHERE o.cust_id = c.id) FROM customers c` (0 orders -> `NULL`).
  - `SELECT c.name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id AND o.amount > 100)`.
  - `SELECT c.name FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id)`.
  - Correlated scalar subquery returning > 1 row for a specific outer row -> `21000`.
  - Subquery inside `CASE WHEN EXISTS (...) THEN ...`, `HAVING COUNT(*) > (SELECT ...)`, `UPDATE ... WHERE id IN (SELECT ...)`, `DELETE FROM ... WHERE EXISTS (...)`.
  - **Column pruning safety:** `SELECT c.name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id)` where `c.id` is NOT in the outer `SELECT` list — verifying RBO column pruning retains `c.id` and remaps `BoundOuterColRefExpr::outer_col_idx` (and `outer_col_indices`) accurately!

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m4_subquery_exec_test`
Expected: FAIL (parser rejects `SubLink`).

- [ ] **Step 3: Implement `SubLink` parsing, correlated outer-scope binding, pruning remap, and `SubqueryExecutor`**

Key design details:
- **Parser:** Map `SubLink.subLinkType`: `EXISTS_SUBLINK` -> `SubqueryKind::EXISTS`; `ANY_SUBLINK` (verify `operName` is empty or `"="`, otherwise `0A000`) -> `SubqueryKind::IN_SUBQUERY` with `testexpr`; `EXPR_SUBLINK` -> `SubqueryKind::SCALAR`. Note: `NOT IN` and `NOT EXISTS` arrive wrapped in `BoolExpr(NOT_EXPR)` by `libpg-query` — leaving them wrapped in `BoundBoolExpr(NOT, BoundSubqueryExpr(...))` guarantees 100% exact 3-valued logic!
- **Binder:** Give `BindContext` an optional `const BindContext* parent` pointer. When `ResolveColumnRef` finds no match in the inner scope, walk `parent` (incrementing `outer_depth` from 1) and emit `BoundOuterColRefExpr(outer_depth, outer_col_idx, type, name)` while recording `outer_col_idx` into the enclosing subquery's `outer_col_indices`. Validate `SCALAR` and `IN_SUBQUERY` inner `select_list.size() == 1` (`42601` `"subquery must return only one column"`). For `IN_SUBQUERY`, coerce `test_expr` and the subquery's output type to `CommonSuperType` (reject incompatible types with `42883`).
- **Optimizer (`rbo.cpp`):**
  - Never constant-fold `BoundSubqueryExpr` or `BoundOuterColRefExpr`.
  - Never push a filter containing `BoundSubqueryExpr` below a join unless ALL of its `outer_col_indices` (and `test_expr` columns) belong exclusively to that single join side!
  - In `CollectUsedCols` and `RemapExprColIndices`: collect EVERY `outer_col_idx` referenced at `outer_depth == 1` inside a `BoundSubqueryExpr` (including inside nested `BoundSubqueryExpr` at `outer_depth == 2`!) and remap those `BoundOuterColRefExpr::outer_col_idx` values when the outer scan/join prunes columns!
- **Execution (`ExpressionExecutor` + `PipelineExecutor`):**
  - `PipelineExecutor::Execute` initializes an `ExecContext` carrying `txn_`, `catalog_`, caller `params`, and an uncorrelated subquery result cache (`std::unordered_map<const BoundSubqueryExpr*, CachedSubqueryResult>`).
  - Evaluating `BoundSubqueryExpr`:
    - For `outer_col_indices.empty()` (uncorrelated): plan, optimize, and execute the inner `BoundSelect` once via `PipelineBuilder::BuildExecutor`, cache its rows (enforcing `<= 1` row for `SCALAR` -> `21000`, building a canonical `KeyCodec` hash set + `has_null` flag for `IN_SUBQUERY`, or `bool exists` for `EXISTS`), and emit a `CONSTANT` / vectorized result!
    - For correlated (`!outer_col_indices.empty()`): for each row `r` of the input chunk, bind an outer-row frame onto `ExecContext::outer_rows` (extracted from `input_chunk` row `r`), run the inner `BoundSelect` via `PipelineBuilder::BuildExecutor` (with `BoundOuterColRefExpr` evaluated by reading `ctx->outer_rows[stack_depth - outer_depth][outer_col_idx]`!), and compute that row's `SCALAR`/`EXISTS`/`IN` result! (In `WHERE` / `HAVING` / `CASE`, short-circuiting already avoids evaluating skipped rows.)

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (28/28 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/parser/ src/binder/ src/planner/ src/optimizer/ src/execution/ tests/integration/m4_subquery_exec_test.cpp
git commit -m "feat(subquery): implement correlated and uncorrelated EXISTS, IN, and scalar subqueries"
```

---

### Task 5: Optimizer Subquery Decorrelation (`SEMI` / `ANTI` `HashJoin`)

**Files:**
- Modify: `src/common/type.hpp` (add `JoinType::SEMI`, `JoinType::ANTI`)
- Create: `src/optimizer/subquery_decorrelate.cpp`
- Modify: `src/optimizer/optimizer.hpp`, `src/optimizer/rbo.cpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/join_order.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/execution/operator.hpp`, `src/execution/pipeline.cpp`, `src/execution/operators/hash_join.cpp`, `src/execution/operators/nested_loop_join.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/m4_decorrelate_test.cpp`

**Interfaces:**
- Consumes: Task 4 (`BoundSubqueryExpr`, `BoundOuterColRefExpr`), M3 `PhysicalHashJoin`, `Optimizer::Optimize`.
- Produces:
  - `JoinType::SEMI` and `JoinType::ANTI` (schema = **left-only**, i.e., `children[0]->schema` in logical coordinates — probe side is always the outer/left relation, build side is always the subquery/right relation so `HashJoin` builds on the subquery keys and probes each outer row once!).
  - `Optimizer::DecorrelateSubqueries(std::unique_ptr<LogicalPlanNode> plan)` in `src/optimizer/subquery_decorrelate.cpp`, invoked inside `Optimizer::Optimize` BEFORE predicate pushdown & DP join ordering:
    - Rewrites top-level `LogicalFilter` conjuncts matching:
      1. Uncorrelated `test_expr IN (SELECT y FROM inner)` -> `LogicalJoin(SEMI, left=outer, right=inner_plan, cond=(test_expr = inner.y))` (when `test_expr` and `inner.y` have compatible equality types).
      2. Correlated `EXISTS (SELECT ... FROM inner WHERE inner.k = outer.k [AND inner_preds])` -> `LogicalJoin(SEMI, left=outer, right=decorrelated_inner, cond=(outer.k = inner.k ...))` when inner has no `LIMIT`/`OFFSET`/`GROUP BY`/`HAVING`/aggregates and all `outer_depth == 1` references appear solely in top-level equality conjuncts `outer_expr = inner_expr`!
      3. Correlated `NOT EXISTS (SELECT ... FROM inner WHERE inner.k = outer.k [AND inner_preds])` -> `LogicalJoin(ANTI, ...)` under the same strict guard!
      4. Explicitly does **NOT** rewrite `NOT IN (SELECT ...)` into naive `ANTI` join (preserving exact 3-valued NULL semantics via Task 4's `SubqueryExecutor` — pinning Review Focus #2!).
  - `HashJoinProbeOp` `SEMI` / `ANTI` mode (`PhysicalHashJoinNode` with `children[0]=Build(subquery)`, `children[1]=Probe(outer)`, `schema = probe->schema`):
    - `SEMI`: for each probe row, emit the probe row **at most once** if any matching build row satisfies optional `residual_condition` (ignore duplicate build keys!).
    - `ANTI`: for each probe row, emit the probe row **once** iff NO matching build row satisfies optional `residual_condition` (probe rows with NULL join key have zero matches and ARE emitted by `ANTI` for `NOT EXISTS`, matching SQL!).

- [ ] **Step 1: Write the failing test `tests/integration/m4_decorrelate_test.cpp` (pinning Review Focus #2)**

Create `tests/integration/m4_decorrelate_test.cpp` and register it in `CMakeLists.txt`, testing:
- `EXPLAIN SELECT c.id, c.name FROM customers c WHERE c.id IN (SELECT o.cust_id FROM orders o)` contains `"HashJoin [SEMI]"` and returns deduplicated customer rows even when a customer has multiple orders!
- `EXPLAIN SELECT c.id FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id AND o.amount > 50)` contains `"HashJoin [SEMI]"` and produces exact results (including NULL keys never matching!).
- `EXPLAIN SELECT c.id FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id)` contains `"HashJoin [ANTI]"` and includes customers with `c.id IS NULL` (since `NULL = NULL` is false, so `NOT EXISTS` is true!).
- `SELECT c.id FROM customers c WHERE c.id NOT IN (SELECT o.cust_id FROM orders o)` when `orders.cust_id` contains `NULL` returns **0 rows** (NOT falsely decorrelated into `ANTI`!) and `EXPLAIN` does NOT emit an unsafe `ANTI` join.
- Complex correlated subqueries with `LIMIT` or `GROUP BY` or non-equi `OR` gracefully stay on Task 4's `SubqueryExecutor` and return exact results.
- Multi-batch (`> 1024` rows) `HashJoin [SEMI]` and `HashJoin [ANTI]` with duplicate build keys and residual filters!

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m4_decorrelate_test`
Expected: FAIL (missing `JoinType::SEMI`/`ANTI` and `subquery_decorrelate.cpp`).

- [ ] **Step 3: Implement `SEMI`/`ANTI` joins across Planner, Optimizer, and `HashJoin`**

Key design details:
- In `LogicalJoin`: when `join_type == SEMI || join_type == ANTI`, `schema` is `left->schema` ONLY (NOT `left || right`)! Update `LogicalJoin` constructor, `CostModel`, `JoinOrder` (treat `SEMI`/`ANTI` as outer-join reorder barriers), `rbo.cpp` column pruning (prune right child to only columns referenced in `condition`), and `Planner::CreatePhysicalPlan` (always build on `children[1]` = subquery/right, probe on `children[0]` = outer/left, `output_build_first = false`, output `schema = probe->schema`, and never flip build/probe for `SEMI`/`ANTI`!).
- In `HashJoinProbeOp` (`src/execution/operators/hash_join.cpp`): handle `SEMI` and `ANTI` cleanly in a dedicated fast path (no build-side outer emission needed, no probe fan-out > 1 row per probe row, `residual_condition` evaluated on temporary combined `[probe_cols..., build_cols...]` row before deciding match!).
- In `NestedLoopProbeOp`: also handle `SEMI`/`ANTI` fallback cleanly in case a `SEMI`/`ANTI` join has no equi-key.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (29/29 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/type.hpp src/optimizer/ src/planner/ src/execution/ tests/integration/m4_decorrelate_test.cpp
git commit -m "feat(optimizer): add SEMI/ANTI HashJoin and subquery decorrelation pass"
```

---

### Task 6: Virtual `pg_catalog` Tables, Regex Operators & Catalog Metadata Functions

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/rbo.cpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/join_order.cpp`
- Modify: `src/execution/operator.hpp`, `src/execution/expression_executor.cpp`, `src/execution/pipeline.cpp`
- Create: `src/catalog/pg_catalog_virtual.hpp`, `src/execution/operators/virtual_scan.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/m4_pg_catalog_test.cpp`

**Interfaces:**
- Consumes: `Catalog::ListTables()`, `TableCatalogEntry`, `IndexCatalogEntry`, `LogicalType::PgOid()`, Task 4 correlated scalar subqueries.
- Produces:
  - `enum class VirtualTableKind` (`PG_CLASS`, `PG_NAMESPACE`, `PG_ATTRIBUTE`, `PG_TYPE`, `PG_INDEX`, `PG_AM`, `PG_ATTRDEF`, `PG_COLLATION`, `PG_CONSTRAINT`, `PG_INHERITS`, `PG_TABLESPACE`) + schema registry & live row generator in `src/catalog/pg_catalog_virtual.hpp` / `src/execution/operators/virtual_scan.cpp`.
  - Deterministic OID mapping helpers (`PgTableOid(table_id) = 16384 + table_id`, `PgIndexOid(index_id) = 32768 + index_id`, `kPgCatalogNsOid = 11`, `kPublicNsOid = 2200`, `kHeapAmOid = 2`, `kBtreeAmOid = 403`, `kDefaultCollationOid = 100`).
  - `BoundVirtualTableRef` (`BoundTableRefKind::VIRTUAL_TABLE`), `LogicalVirtualScan`, `PhysicalVirtualScanNode`, `PhysicalVirtualScan` (`PhysicalSource` materializing projected columns from `Catalog*` on demand in `<= 1024`-row chunks).
  - Parser/Binder/Executor support required by real PostgreSQL 18 `psql`:
    - `BinaryOp::{REGEX_MATCH, REGEX_NOT_MATCH, REGEX_IMATCH, REGEX_NOT_IMATCH}` (`~`, `!~`, `~*`, `!~*`, stripping optional `OPERATOR(pg_catalog.~)` schema qualifier in `Parser`, evaluated safely via `std::regex` catching `std::regex_error` -> `2201B`).
    - `CollateClause` pass-through in `Parser` (`default` / `C` / `POSIX` -> unwrap inner `arg`; other collations -> `0A000`).
    - `ScalarFuncKind` additions: `PG_GET_USERBYID`, `PG_TABLE_IS_VISIBLE`, `FORMAT_TYPE`, `PG_GET_EXPR`, `PG_GET_INDEXDEF`, `CURRENT_SCHEMA`, `CURRENT_DATABASE`, `VERSION`, `ARRAY_TO_STRING` (minimal support / NULL-safe for `psql` `\d`!).
    - Explicit/implicit `TEXT` literal to `INT8` OID coercion for PG OID-typed `pg_catalog` comparisons (`WHERE a.attrelid = '16385'` / `'16385'::oid` / `'users'::regclass` -> table OID lookup or integer cast).

- [ ] **Step 1: Write the failing test `tests/integration/m4_pg_catalog_test.cpp` (pinning Review Focus #5)**

Create `tests/integration/m4_pg_catalog_test.cpp` and register it in `CMakeLists.txt`, testing:
- Querying `pg_catalog.pg_namespace` (`pg_catalog`, `public`), `pg_catalog.pg_type` (all 8 RockSQL types with exact PG OIDs `16, 20, 23, 25, 701, 1082, 1114, 1700`), `pg_catalog.pg_class` (user tables `relkind='r'`, user indexes `relkind='i'`, hidden `_rowid` excluded from `pg_attribute`!), `pg_catalog.pg_attribute` (`attnum` 1-based, `atttypid`, `atttypmod` encoding `NUMERIC(p,s)` as `((p << 16) | s) + 4`, `attnotnull`), and `pg_catalog.pg_index` (`indrelid`, `indexrelid`, `indisunique`, `indisprimary`).
- Executing the exact `psql` 18 `\dt` query (`pg_class` + `pg_namespace` + `pg_am` + `pg_get_userbyid` + `pg_table_is_visible` + `!~ '^pg_toast'`) and verifying exact user table rows!
- Executing the exact `psql` 18 `\d users` lookup query (`WHERE c.relname OPERATOR(pg_catalog.~) '^(users)$' COLLATE pg_catalog.default AND pg_catalog.pg_table_is_visible(c.oid)`) AND the columns query (`pg_attribute` + correlated `pg_attrdef`/`pg_collation` subqueries + `format_type(a.atttypid, a.atttypmod)`) and verifying `'integer'`, `'text'`, `'numeric(10,2)'`, `attnotnull`, and `pg_get_indexdef`!
- Regex operators `~`, `!~`, `~*`, `!~*` (including invalid regex returning `2201B` without throwing exceptions) and `current_schema()`, `current_database()`, `version()`.
- Verifying `DROP TABLE` / `CREATE INDEX` is reflected immediately on the next `pg_catalog` query, and rejecting `INSERT`/`UPDATE`/`DELETE` on `pg_catalog.*` cleanly (`42501` or `0A000`).

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m4_pg_catalog_test`
Expected: FAIL (`pg_catalog.pg_class` does not exist; `~` operator and `pg_get_userbyid` unsupported).

- [ ] **Step 3: Implement virtual `pg_catalog` tables, regex operators, `CollateClause`, and catalog functions**

Key design details:
- In `Binder::BindTableExpr`: resolve `schema == "pg_catalog"` (and unqualified `pg_class`/`pg_namespace`/`pg_attribute`/`pg_type`/`pg_index`/`pg_am`/`pg_attrdef`/`pg_collation`/`pg_constraint`/`pg_inherits`/`pg_tablespace` when not shadowed by a CTE or `public` table!) via `LookupVirtualCatalogTable(name)` -> `BoundVirtualTableRef`.
- Encode `NUMERIC(p, s)` `atttypmod` with PostgreSQL's exact formula: `((static_cast<int32_t>(p) << 16) | static_cast<int32_t>(s)) + 4` (`-1` for non-`NUMERIC` types), so `format_type(1700, atttypmod)` decodes `p` and `s` cleanly into `"numeric(10,2)"`!
- `pg_get_indexdef(indexrelid [, col, pretty])`: look up the matching table PK (`indexrelid == PgPkIndexOid(table_id)`) or secondary index (`PgIndexOid(index_id)`) in `Catalog*` via `ExecContext` and format `"CREATE [UNIQUE] INDEX <name> ON public.<table> USING btree (<cols>)"`!
- Keep `VirtualScan` column pruning working cleanly (`projected_col_indices` on `LogicalVirtualScan` / `PhysicalVirtualScanNode`) so `psql` queries selecting only 2–4 columns out of wide `pg_class` (15+ columns) remain lean and clean.
- Note: check `psql` 18's exact column names on `pg_class`, `pg_attribute`, `pg_index`, `pg_namespace`, `pg_type`, `pg_am`, `pg_attrdef`, `pg_collation`, `pg_constraint`, `pg_inherits`, `pg_tablespace` (using our local `psql -E` probe!) so Task 7 passes live `psql` 18 `\dt`, `\d <table>`, and `\di` cleanly!

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (30/30 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/catalog/ src/parser/ src/binder/ src/planner/ src/optimizer/ src/execution/ tests/integration/m4_pg_catalog_test.cpp
git commit -m "feat(catalog): add virtual pg_catalog tables, regex operators, and PG metadata functions"
```

---

### Task 7: Live `psql` 18 Ecosystem E2E (`\dt`, `\d <table>`, `\di`, `\bind` Extended Query)

**Files:**
- Modify: `src/catalog/pg_catalog_virtual.hpp`, `src/execution/operators/virtual_scan.cpp`, `src/parser/parser.cpp`, `src/binder/binder.cpp`, `src/execution/expression_executor.cpp` (only any small real-`psql`-18 compatibility gaps uncovered by live `\dt`/`\d`/`\di`/`\bind`!)
- Modify: `CMakeLists.txt` (register `psql_m4_e2e_test`)
- Test: `tests/integration/psql_m4_e2e_test.cpp`

**Interfaces:**
- Consumes: Tasks 1–6 (`PgServer` Extended Query, derived tables & CTEs, subqueries & `SEMI`/`ANTI` decorrelation, virtual `pg_catalog`).
- Produces: End-to-end live `psql` 18 verification suite proving real PostgreSQL client compatibility for meta-commands (`\dt`, `\d <table>`, `\di`), parameterized Extended Query (`\bind`), and M4 SQL features.

- [ ] **Step 1: Write `tests/integration/psql_m4_e2e_test.cpp` (pinning Review Focus #1, #4, #5)**

Create `tests/integration/psql_m4_e2e_test.cpp` (following `psql_m3_e2e_test.cpp`'s ephemeral-port `PgServer` + `/opt/homebrew/opt/postgresql@18/bin/psql` pattern) and register it in `CMakeLists.txt`, testing:
1. **`PsqlMetaCommandsDtDAndDi`:**
   - Create `customers (id INT PRIMARY KEY, name TEXT NOT NULL, balance NUMERIC(10,2), joined DATE)` and `orders (id INT PRIMARY KEY, cust_id INT, amount NUMERIC(10,2), created_at TIMESTAMP)` plus `CREATE INDEX idx_orders_cust ON orders (cust_id)` and `CREATE UNIQUE INDEX idx_cust_name ON customers (name)`.
   - Run real `psql` `\dt`: assert exit 0 and output contains `public`, `customers`, `orders`, `table`.
   - Run real `psql` `\d customers`: assert exit 0 and output contains `id`, `integer`, `not null`, `name`, `text`, `balance`, `numeric(10,2)`, `joined`, `date`, primary key & `idx_cust_name` index!
   - Run real `psql` `\di`: assert exit 0 and output lists `idx_orders_cust` and `idx_cust_name`!
2. **`PsqlExtendedQueryBindAndParameterizedDml`:**
   - Run real `psql` `\bind` queries (`SELECT id, name, balance FROM customers WHERE id = $1 AND balance >= $2 \bind 1 50.00 \g`, `INSERT INTO customers VALUES ($1, $2, $3, $4) \bind 99 'Zoe' 12.34 '2026-11-27' \g`, NULL parameter `\bind`, explicit `BEGIN ... \bind ... ROLLBACK` and `COMMIT`), asserting exact `psql` output!
3. **`PsqlSubqueriesCtesAndDecorrelatedExplain`:**
   - Run real `psql` queries with chained/reused `WITH` CTEs, derived tables, correlated scalar/`EXISTS` subqueries, `NOT IN` with NULLs, and `EXPLAIN ANALYZE` verifying `"HashJoin [SEMI]"` / `"HashJoin [ANTI]"` + `"actual rows="`.

- [ ] **Step 2: Run `psql_m4_e2e_test` against live `psql` 18 (RED / live discovery)**

Run: `cmake --build --preset default --target psql_m4_e2e_test && ctest --preset default -R '^psql_m4_e2e_test$' --output-on-failure`
Expected: Catch any remaining real-`psql`-18 column/function/syntax quirks in `\dt`, `\d <table>`, `\di`, or `\bind` (e.g., `pg_get_statisticsobjdef`, `pg_publication`, `oid::regclass` cast, `c.oid::pg_catalog.regclass`, `pg_catalog.array_to_string`, etc.).

- [ ] **Step 3: Resolve any live `psql` 18 compatibility gaps cleanly**

Implement only the minimal missing `pg_catalog` columns/functions or parser/wire refinements surfaced by live `psql` 18 (keeping every addition cleanly structured and documented — no ad-hoc regex-hacking SQL strings!).

- [ ] **Step 4: Build and run ALL non-loopback + live `psql` E2E suites to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure` and `ctest --preset default -R 'psql_.*_test' --output-on-failure`
Expected: PASS (30/30 non-loopback + 4/4 `psql` E2E suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/ tests/integration/psql_m4_e2e_test.cpp
git commit -m "test(e2e): verify psql 18 \\dt, \\d, \\di, \\bind Extended Query, and M4 SQL end-to-end"
```

---

### Task 8: M4 `sqllogictest` Regression Suites & Full M1–M4 Verification

**Files:**
- Create: `tests/sqllogictest/suites/subqueries_ctes.test`
- Create: `tests/sqllogictest/suites/pg_catalog.test`
- Modify: `tests/sqllogictest/slt_test.cpp` (register `SubqueriesCtes` and `PgCatalog` test cases)

**Interfaces:**
- Consumes: M3 `SltRunner` (`tests/sqllogictest/slt_runner.hpp`), all M1–M4 SQL features.
- Produces: 2 curated M4 `.test` regression suites running automatically inside `sqllogictest_suite`.

- [ ] **Step 1: Add `SubqueriesCtes` and `PgCatalog` to `slt_test.cpp` and verify RED**

Add both test cases referencing `subqueries_ctes.test` and `pg_catalog.test` in `tests/sqllogictest/slt_test.cpp`; run `cmake --build --preset default --target sqllogictest_suite && ctest --preset default -R '^sqllogictest_suite$' --output-on-failure` -> FAIL (suite files do not exist yet).

- [ ] **Step 2: Author `subqueries_ctes.test` and `pg_catalog.test`**

- `tests/sqllogictest/suites/subqueries_ctes.test`: Derived tables (with aliases, column aliases, joins, aggregates), non-recursive CTEs (chained, reused twice with distinct aliases, shadowing base table), scalar subqueries (uncorrelated, correlated, 0-row NULL, `21000` cardinality violation), `IN`/`NOT IN` (including NULL 3-valued logic traps), `EXISTS`/`NOT EXISTS` (correlated & uncorrelated, `SEMI`/`ANTI` decorrelated & fallback), subqueries in `CASE`/`HAVING`/`UPDATE`/`DELETE`, and `WITH RECURSIVE` `0A000` error.
- `tests/sqllogictest/suites/pg_catalog.test`: `pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_am`, `format_type`, `pg_get_indexdef`, `pg_get_userbyid`, `pg_table_is_visible`, `current_schema()`, `current_database()`, `version()`, regex `~`/`!~`/`~*`/`!~*` + invalid regex `2201B`, and live catalog reflection across `CREATE`/`DROP TABLE|INDEX`.

- [ ] **Step 3: Build entire project and run ALL 34 M1–M4 CTest suites**

Run:
- `cmake --build --preset default` (0 warnings under `-Wall -Wextra -Wpedantic`)
- `ctest --preset default -E 'psql_.*_test' --output-on-failure` (30/30 passing)
- `ctest --preset default -R 'psql_.*_test' --output-on-failure` (4/4 passing: `psql_e2e_test`, `psql_m2_e2e_test`, `psql_m3_e2e_test`, `psql_m4_e2e_test`)

Expected: PASS — **34/34 CTest suites passing** with **0 compiler warnings**.

- [ ] **Step 4: Commit**

```bash
git add tests/sqllogictest/
git commit -m "test(slt): add M4 subqueries/CTEs and pg_catalog sqllogictest regression suites"
```
