# P1 Implementation Plan: `libpg-query` Protobuf (`protobuf-c`) Migration

> **For agentic workers:** Executing natively per user approval ("切吧，代码我看过了"), followed by full 37-suite CTest verification and independent whole-branch review.

**Goal:** Migrate `src/parser/{parser_internal.hpp, parse_expr.cpp, parse_stmt.cpp}` from `pg_query_parse` + `nlohmann::json` to `pg_query_parse_protobuf` + `protobuf/pg_query.pb-c.h`.

**Tech Stack:** C++20, `unofficial::libpg-query::libpg-query` (exports `protobuf-c::protobuf-c`), `fmt`, GoogleTest.

**Spec:** `docs/superpowers/specs/2026-11-28-p1-libpg-query-protobuf-design.md`

## Review Focus
1. Every `PgQuery__Node*` union pointer dereference must check both `node != nullptr`, `node->node_case == ...`, and the union pointer itself `!= nullptr` (defensive against malformed/partial protobuf payloads).
2. `SELECT DISTINCT` (`n_distinct_clause == 1` with `NOT_SET` / null node) vs `SELECT DISTINCT ON (...)` must be preserved accurately.
3. `RangeVar.inh` (`ONLY table` -> `inh == 0`), `A_Const` default values (`0`, `""`, `false`, `NULL`), and `-9223372036854775808` (`INT64_MIN`) unary negation must preserve exact PostgreSQL semantics.
4. Empty / semicolon-only SQL (where `pbuf.len == 0` or `n_stmts == 0` or `RawStmt.stmt == nullptr`) must return an empty statement vector with `Status::Ok()` and never crash on null `pbuf.data`.
5. Zero `<nlohmann/json.hpp>` references in `src/parser/*` and zero compiler warnings under `-Wall -Wextra -Wpedantic`.

---

### Task 1: Rewrite `src/parser/parser_internal.hpp` for `protobuf-c`
- Replace `<nlohmann/json.hpp>` with `<protobuf/pg_query.pb-c.h>` and `<span>`.
- Provide `PbStr`, `PbNodes`, `PbNodeTypeName`, `PbEnumName`, `ExtractPgStringNode`, `Unsupported` (via `Status::Errorf`), and typed cross-TU signatures (`ParseTypeName(const PgQuery__TypeName&, bool)`, `ParseRangeVar(const PgQuery__RangeVar&, bool)`, `ParseExpr(const PgQuery__Node*)`, `ParseSelectStmtNode(const PgQuery__SelectStmt&)`).

### Task 2: Rewrite `src/parser/parse_expr.cpp` for `protobuf-c`
- Convert all 15 expression converters (`AConst`, `ParamRef`, `ColumnRef`, `AExpr`, `BoolExpr`, `NullTest`, `TypeCast`, `CaseExpr`, `CoalesceExpr`, `NullIfExpr`, `FuncCall`, `SubLink`, `CollateClause`, `SQLValueFunction`, `AIndirection`), `ParseTypeModInt`, `ExtractPgQualifiedName`, `ExtractBaseTypeName`, `ParseTypeName`, `ParseRangeVar`, and `ParseExpr` (`switch (node->node_case)`).
- Keep AST deep-cloning helpers (`CloneExpr`, `CloneTableExpr`, `CloneSelectStmt`) clean and intact.

### Task 3: Rewrite `src/parser/parse_stmt.cpp` for `protobuf-c`
- Convert all `FROM`-clause converters (`RangeVar`, `RangeSubselect`, `RangeFunction`, `JoinExpr`), `ParseValuesLists`, `ParseWithClause`, `ParseOrderAndLimit`, `ParseSelectStmtNode`, all 10 statement converters (`SelectStmt`, `InsertStmt`, `UpdateStmt`, `DeleteStmt`, `CreateStmt`, `IndexStmt`, `DropStmt`, `TransactionStmt`, `ExplainStmt`, `VacuumStmt`), and `Parser::Parse` using `pg_query_parse_protobuf` + `pg_query__parse_result__unpack` with RAII guards.

### Task 4: Build, Full 37-Suite CTest Verification, Whole-Branch Review & Commit
- Build all targets (`cmake --build --preset default`) verifying 0 warnings.
- Run all 33 non-loopback CTest suites + 4 live `psql` 18 E2E suites.
- Dispatch a fresh reviewer over `src/parser/*`, apply any findings, and commit on `main`.
