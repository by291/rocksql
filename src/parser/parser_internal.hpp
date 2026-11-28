#pragma once

// =============================================================================
// parser/parser_internal.hpp — Private Parser Helpers & Cross-TU Entry Points
// =============================================================================
//
// Declares protobuf-JSON inspection helpers, shared type/relation/cloning
// routines, and cross-translation-unit parse entry points shared strictly among
// the parser implementation files in `src/parser/`:
//   - `parse_expr.cpp` (TypeName/RangeVar normalization, AST deep cloning,
//                       `ParseExpr` node-tag dispatch table, and all scalar /
//                       subquery expression converters)
//   - `parse_stmt.cpp` (`FROM`-clause `ParseTableExpr` dispatch table, `WITH`
//                       CTEs, `ParseSelectStmtNode`, DDL/DML/txn/`EXPLAIN`/
//                       `VACUUM`/`ANALYZE` statement dispatch table, and public
//                       `Parser::Parse`)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/parser/parser.hpp`,
//   `src/parser/ast.hpp`, or any file outside `src/parser/`. Downstream modules
//   (`Binder`, `Planner`, `Session`) consume only `parser/parser.hpp` and
//   `parser/ast.hpp` and never depend on `<nlohmann/json.hpp>` or
//   `<pg_query.h>`.
//
// Critical `libpg-query` Protobuf-JSON Invariants:
//   1. Default Omission:
//      Protobuf omits scalar fields equal to their type default (`0`, `false`,
//      `""`) and empty repeated arrays. For example:
//        - `0` integer literal -> `{"A_Const": {"ival": {}}}`
//        - `""` string literal -> `{"A_Const": {"sval": {}}}`
//        - `false` boolean     -> `{"A_Const": {"boolval": {}}}`
//        - Missing `"stmts"`, `"if_not_exists"`, `"missing_ok"`, `"schemaname"`,
//          `"aliasname"`, `"fromClause"`, etc. all mean empty / false.
//      Every JSON accessor below treats missing keys as protobuf defaults
//      rather than assuming keys are always materialized.
//
//   2. Literal Promotion & Unary Negation Boundaries:
//      PostgreSQL's scanner emits integers outside `int32_t` as `FCONST`
//      (`Float` node with string `"fval"`). Pure-integer `fval` strings within
//      `int64_t` are promoted to `INT8`; `-(9223372036854775808)` appearing as
//      a unary `A_Expr` is folded cleanly to `INT64_MIN` before float widening.
// =============================================================================

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "common/status.hpp"
#include "common/type.hpp"
#include "parser/ast.hpp"

namespace rocksql::parser_detail {

using nlohmann::json;

// -----------------------------------------------------------------------------
// Safe Protobuf-JSON Accessors
// -----------------------------------------------------------------------------

// Reads an optional boolean field from a protobuf-JSON object, returning
// `default_val` when the key was omitted due to protobuf default omission.
inline Result<bool> ReadBoolField(const json& obj, std::string_view key,
                                  bool default_val = false) {
  if (!obj.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected JSON object");
  }
  const auto it = obj.find(key);
  if (it == obj.end()) {
    return default_val;
  }
  if (!it->is_boolean()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: expected boolean field '" + std::string(key) + "'");
  }
  return it->get<bool>();
}

// Reads an optional signed 32-bit integer field from a protobuf-JSON object,
// validating `int32_t` bounds (`22003` on overflow) and treating omitted keys
// as `default_val`.
inline Result<int32_t> ReadInt32Field(const json& obj, std::string_view key,
                                      int32_t default_val = 0) {
  if (!obj.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected JSON object");
  }
  const auto it = obj.find(key);
  if (it == obj.end()) {
    return default_val;
  }
  if (!it->is_number_integer()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: expected integer field '" + std::string(key) + "'");
  }
  const int64_t raw = it->get<int64_t>();
  if (raw < std::numeric_limits<int32_t>::min() ||
      raw > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "integer literal out of int32 range");
  }
  return static_cast<int32_t>(raw);
}

// Reads an optional string field from a protobuf-JSON object, returning
// `default_val` when omitted.
inline Result<std::string> ReadStringField(const json& obj,
                                           std::string_view key,
                                           std::string default_val = {}) {
  if (!obj.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected JSON object");
  }
  const auto it = obj.find(key);
  if (it == obj.end()) {
    return default_val;
  }
  if (!it->is_string()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: expected string field '" + std::string(key) + "'");
  }
  return it->get<std::string>();
}

// Returns true when `obj[key]` exists and is a non-empty JSON array.
inline bool HasNonEmptyArray(const json& obj, std::string_view key) {
  const auto it = obj.find(key);
  return it != obj.end() && it->is_array() && !it->empty();
}

// Returns true when `obj[key]` is present and non-null.
inline bool HasField(const json& obj, std::string_view key) {
  const auto it = obj.find(key);
  return it != obj.end() && !it->is_null();
}

// Extracts the single variant `(tag, payload)` from a `libpg-query` `Node`
// wrapper object such as `{"SelectStmt": {...}}` or `{"A_Star": {}}`.
inline Result<std::pair<std::string_view, const json*>> UnwrapNode(
    const json& node) {
  if (!node.is_object() || node.size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: malformed PostgreSQL AST node wrapper");
  }
  const auto it = node.begin();
  if (!it.value().is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: PostgreSQL AST node payload is not an object");
  }
  return std::pair<std::string_view, const json*>{it.key(), &it.value()};
}

// Extracts a string from a wrapped `{"String": {"sval": "..."}}` node.
// Missing `"sval"` represents `""` due to protobuf-JSON default omission.
inline Result<std::string> ExtractPgStringNode(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) {
    return unwrapped.status();
  }
  const auto [tag, payload] = unwrapped.value();
  if (tag != "String") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "Parser: expected String identifier node, got " +
                             std::string(tag));
  }
  return ReadStringField(*payload, "sval", "");
}

// Rejects unsupported non-empty PostgreSQL clauses uniformly with `0A000`.
inline Status Unsupported(std::string_view feature) {
  return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                       "feature not supported: " + std::string(feature));
}

// Locale-independent ASCII lowercase normalization for SQL identifiers and
// built-in function/type/collation names.
inline std::string ToLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(
        (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch);
  }
  return out;
}

// Parsed 1- or 2-part SQL identifier (`[schema.]name`) extracted from a
// PostgreSQL JSON list of `String` nodes.
struct PgQualifiedName {
  std::string schema;  // Empty when unqualified.
  std::string name;
};

// Extracts a 1-part (`[name]`) or 2-part (`[schema, name]`) identifier from a
// non-empty JSON array of `String` nodes, rejecting >=3-part names with `0A000`.
Result<PgQualifiedName> ExtractPgQualifiedName(
    const json& name_arr, std::string_view multi_part_feature);

// -----------------------------------------------------------------------------
// Shared TypeName, RangeVar & AST Cloning Helpers (defined in parse_expr.cpp)
// -----------------------------------------------------------------------------

// Extracts an unqualified lowercase PostgreSQL type name from `TypeName.names`,
// stripping an optional `pg_catalog` schema qualifier.
Result<std::string> ExtractBaseTypeName(const json& type_name);

// Normalizes a PostgreSQL `TypeName` JSON object into a RockSQL `LogicalType`.
// When `allow_array == true` (for `TypeCast` expressions), array types such as
// `int2[]` map to PG array-formatted `TEXT`.
Result<LogicalType> ParseTypeName(const json& type_name,
                                  bool allow_array = false);

// Extracts `(schema_name, table_name, alias)` from a `RangeVar` JSON object,
// rejecting catalog qualifiers, `ONLY` modifiers, and `TEMPORARY`/`UNLOGGED`
// relations with `0A000`.
Result<ast::TableRef> ParseRangeVar(const json& rv, bool allow_alias);

// Deep-copies an unbound expression subtree (used when desugaring syntactic
// sugar like `BETWEEN` and `IN` where the LHS appears multiple times).
std::unique_ptr<ast::Expr> CloneExpr(const ast::Expr& expr);

// Deep-copies an unbound `FROM`-clause `TableExpr` subtree.
std::unique_ptr<ast::TableExpr> CloneTableExpr(const ast::TableExpr& node);

// Deep-copies an unbound `SelectStmt` subtree (including CTEs and subqueries).
std::unique_ptr<ast::SelectStmt> CloneSelectStmt(const ast::SelectStmt& st);

// -----------------------------------------------------------------------------
// Cross-TU Entry Points
// -----------------------------------------------------------------------------

// Converts a wrapped `libpg-query` expression JSON node into `ast::Expr` via
// the declarative dispatch table in `parse_expr.cpp`.
Result<std::unique_ptr<ast::Expr>> ParseExpr(const json& node);

// Converts a `SelectStmt` payload (not wrapped) into `ast::SelectStmt` via
// `parse_stmt.cpp` (invoked for top-level `SELECT`, CTEs, `FROM` subqueries,
// and `SubLink` expression subqueries).
Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(const json& stmt);

}  // namespace rocksql::parser_detail
