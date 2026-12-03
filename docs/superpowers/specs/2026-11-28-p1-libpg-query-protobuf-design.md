# P1 Design: `libpg-query` Protobuf (`protobuf-c`) Parser Migration

**Date:** 2026-11-28  
**Scope:** Replace `libpg-query` JSON mode (`pg_query_parse` + `nlohmann::json`) in `src/parser/` with binary Protobuf mode (`pg_query_parse_protobuf` + `protobuf/pg_query.pb-c.h`).

---

## 1. Intent & Goals

`src/parser/` currently serializes PostgreSQL's parse tree to JSON text inside `libpg-query` and immediately re-parses that JSON with `nlohmann::json`, relying on untyped string keys and defensive workarounds for protobuf-JSON default omission (`{"ival": {}}`, omitted `"stmts"`, etc.).

**Goals:**
- Switch `Parser::Parse` to `pg_query_parse_protobuf` + `pg_query__parse_result__unpack`, eliminating JSON round-tripping and `<nlohmann/json.hpp>` from `src/parser/`.
- Gain compile-time type safety over every PostgreSQL AST node, field, and enum via `PgQuery__*` structs and `switch (node->node_case)` dispatch.
- Keep all external parser interfaces (`src/parser/parser.hpp`, `src/parser/ast.hpp`), SQLSTATE codes, and AST semantics 100% unchanged.
- Adopt `Status::Errorf` / `fmt::format` cleanly in parser diagnostics.

**Non-Goals & Scope Notes:**
- `nlohmann-json` remains in `vcpkg.json` and `CMakeLists.txt` because `src/catalog/catalog_codec.cpp` uses it for persistent RocksDB catalog metadata serialization.
- No changes to `ast::Statement`, `ast::Expr`, `Binder`, `Planner`, or execution.

---

## 2. Architecture & Safety Helpers (`src/parser/parser_internal.hpp`)

- **RAII Guards (in `parse_stmt.cpp`):**
  - `PgProtobufResultGuard`: owns `PgQueryProtobufParseResult`, guarantees `pg_query_free_protobuf_parse_result`.
  - `PgUnpackedResultGuard`: owns `PgQuery__ParseResult*`, guarantees `pg_query__parse_result__free_unpacked(ptr, nullptr)`.
- **Zero-Cost Safe C-Struct Helpers (in `parser_internal.hpp`):**
  - `PbStr(const char* s)` -> `std::string_view` (null-safe).
  - `PbNodes(PgQuery__Node* const* items, size_t n)` -> `std::span<PgQuery__Node* const>` (null-safe).
  - `PbNodeTypeName(const PgQuery__Node* node)` -> human-readable field name from `pg_query__node__descriptor` for unsupported-node diagnostics.
  - `PbEnumName(const ProtobufCEnumDescriptor& desc, int value)` -> human-readable enum name for unsupported-enum diagnostics.
  - Typed helpers: `ExtractPgStringNode(const PgQuery__Node*)`, `ExtractPgQualifiedName(std::span<PgQuery__Node* const>, std::string_view)`.
- **Dispatch:**
  - Replace runtime string-hash maps (`GetExprParserTable`, `GetTableExprParserTable`, `GetStmtParserTable`) with direct `switch (node->node_case)` dispatch tables (O(1) jump table, compile-time validated tags, explicit null-payload guard on every arm).
- **Visibility Invariant:**
  - `<protobuf/pg_query.pb-c.h>` and `<pg_query.h>` remain strictly private to `src/parser/`.

---

## 3. Verification
- All existing parser, binder, optimizer, execution, wire, SQLite slt, and 4 live `psql` 18 E2E test suites (37/37 CTest suites) must pass with 0 compiler warnings under `-Wall -Wextra -Wpedantic`.
- Verify zero `<nlohmann/json.hpp>` includes remain anywhere in `src/parser/`.
- Independent whole-branch review of `src/parser/*`.
