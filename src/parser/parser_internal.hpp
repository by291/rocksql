#pragma once

// =============================================================================
// parser/parser_internal.hpp — Private Protobuf-C Parser Helpers & Entry Points
// =============================================================================
//
// Declares null-safe `protobuf-c` AST inspection helpers, shared type/relation/
// cloning routines, and cross-translation-unit parse entry points shared
// strictly among the parser implementation files in `src/parser/`:
//   - `parse_expr.cpp`    (`TypeName`/`RangeVar` normalization, AST deep
//                          cloning, `ParseExpr` `node_case` switch dispatch,
//                          and all scalar / subquery expression converters)
//   - `parse_stmt.cpp`    (`FROM`-clause `ParseTableExpr`, `WITH` CTEs,
//                          `VALUES`, `ParseSelectStmtNode`, statement dispatch,
//                          and public `Parser::Parse` / `Parser::ParseExpr`)
//   - `parse_dml.cpp`     (`INSERT`, `UPDATE`, `DELETE`, `RETURNING`, and
//                          `ON CONFLICT` converters)
//   - `parse_utility.cpp` (transaction, GUC `SET`/`SHOW`, `EXPLAIN`, `VACUUM`,
//                          `ANALYZE`, `COPY`, and `LISTEN`/`UNLISTEN`/`NOTIFY`)
//   - `parse_ddl.cpp`     (table, index, sequence, schema, view, type,
//                          statistics, `ALTER`, `RENAME`, `DROP`, `TRUNCATE`)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/parser/parser.hpp`,
//   `src/parser/ast.hpp`, or any file outside `src/parser/`. Downstream modules
//   (`Binder`, `Planner`, `Session`) consume only `parser/parser.hpp` and
//   `parser/ast.hpp` and never depend on `<pg_query.h>` or
//   `<protobuf/pg_query.pb-c.h>`.
//
// Key `libpg-query` Protobuf Invariants:
//   1. Strongly-Typed Nodes & Enums:
//      Every PostgreSQL AST node unpacks into a typed `PgQuery__*` struct with
//      explicit enum discriminators (`PgQuery__Node__NodeCase`,
//      `PgQuery__AConst__ValCase`, `PgQuery__AExprKind`, etc.), eliminating
//      JSON string-key fragility and protobuf-JSON default-omission pitfalls.
//
//   2. Literal Promotion & Unary Negation Boundaries:
//      PostgreSQL's scanner emits integers outside `int32_t` as `FCONST`
//      (`PgQuery__Float` with string `fval`). Pure-integer `fval` strings
//      within `int64_t` promote to `INT8`; `-(9223372036854775808)` appearing as
//      a unary `A_Expr` folds cleanly to `INT64_MIN` before float widening.
// =============================================================================

#include <protobuf/pg_query.pb-c.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "parser/ast.hpp"

namespace rocksql::parser_detail {

// -----------------------------------------------------------------------------
// Null-Safe `protobuf-c` Accessors & Diagnostic Name Helpers
// -----------------------------------------------------------------------------

// Converts a `protobuf-c` C string pointer into `std::string_view`, treating
// `nullptr` identically to `""`.
[[nodiscard]] inline std::string_view PbStr(const char* s) noexcept {
  return (s != nullptr) ? std::string_view(s) : std::string_view{};
}

// Wraps a `protobuf-c` repeated `PgQuery__Node**` array into a bounds-safe
// `std::span`, collapsing null pointers to an empty span.
[[nodiscard]] inline std::span<PgQuery__Node* const> PbNodes(
    PgQuery__Node* const* items, size_t count) noexcept {
  if (items == nullptr || count == 0) {
    return {};
  }
  return {items, count};
}

// Resolves a `PgQuery__Node`'s schema field name (e.g. `"view_stmt"`,
// `"boolean_test"`) via its `protobuf-c` descriptor for readable error text.
[[nodiscard]] inline std::string_view PbNodeTypeName(
    const PgQuery__Node* node) noexcept {
  if (node == nullptr || node->node_case == PG_QUERY__NODE__NODE__NOT_SET) {
    return "<empty>";
  }
  const ProtobufCFieldDescriptor* fd = protobuf_c_message_descriptor_get_field(
      &pg_query__node__descriptor, static_cast<unsigned>(node->node_case));
  if (fd != nullptr && fd->name != nullptr) {
    return fd->name;
  }
  return "<unknown>";
}

// Resolves a `protobuf-c` enum value's symbolic name (e.g. `"OBJECT_VIEW"`,
// `"TRANS_STMT_SAVEPOINT"`) for readable unsupported-feature diagnostics.
[[nodiscard]] inline std::string_view PbEnumName(
    const ProtobufCEnumDescriptor& desc, int value) noexcept {
  const ProtobufCEnumValue* ev =
      protobuf_c_enum_descriptor_get_value(&desc, value);
  if (ev != nullptr && ev->name != nullptr) {
    return ev->name;
  }
  return "<unknown>";
}

// Rejects unsupported PostgreSQL constructs uniformly with SQLSTATE `0A000`.
[[nodiscard]] inline Status Unsupported(std::string_view feature) {
  return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                        "feature not supported: {}", feature);
}

// Locale-independent ASCII lowercase normalization for SQL identifiers and
// built-in function/type/collation names.
[[nodiscard]] inline std::string ToLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(text_utils::ToLowerAscii(ch));
  }
  return out;
}

// Extracts a string from a `PgQuery__Node` holding `PG_QUERY__NODE__NODE_STRING`.
[[nodiscard]] inline Result<std::string> ExtractPgStringNode(
    const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null PostgreSQL AST node");
  }
  if (node->node_case != PG_QUERY__NODE__NODE_STRING) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "Parser: expected String identifier node, got {}",
                          PbNodeTypeName(node));
  }
  if (node->string == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null String identifier payload");
  }
  return std::string(PbStr(node->string->sval));
}

// Parsed 1- or 2-part SQL identifier (`[schema.]name`) extracted from a
// PostgreSQL list of `String` nodes.
struct PgQualifiedName {
  std::string schema;  // Empty when unqualified.
  std::string name;
};

// Extracts a 1-part (`[name]`) or 2-part (`[schema, name]`) identifier from a
// non-empty span of `String` nodes, rejecting >=3-part names with `0A000`.
[[nodiscard]] Result<PgQualifiedName> ExtractPgQualifiedName(
    std::span<PgQuery__Node* const> name_nodes,
    std::string_view multi_part_feature);

// -----------------------------------------------------------------------------
// Shared TypeName, RangeVar & AST Cloning Helpers (defined in parse_expr.cpp)
// -----------------------------------------------------------------------------

// Extracts an unqualified lowercase PostgreSQL type name from `TypeName.names`,
// stripping an optional `pg_catalog` schema qualifier.
[[nodiscard]] Result<std::string> ExtractBaseTypeName(
    const PgQuery__TypeName& type_name);

// Parses a PostgreSQL `TypeName` into an `ast::TypeRef`, resolving built-in
// scalar/array types immediately (keeping `reg*[]` as `ARRAY<TEXT>` for
// `pg_catalog` compatibility) and deferring user composite types to Binder.
[[nodiscard]] Result<ast::TypeRef> ParseTypeRef(
    const PgQuery__TypeName& type_name);

// Normalizes a PostgreSQL built-in scalar `TypeName` into a `LogicalType`
// (used by `CREATE SEQUENCE ... AS <int_type>`).
[[nodiscard]] Result<LogicalType> ParseTypeName(
    const PgQuery__TypeName& type_name, bool allow_array = false);

// Extracts `(schema_name, table_name, alias)` from a `RangeVar`, rejecting
// catalog qualifiers, `ONLY` modifiers, and `TEMPORARY`/`UNLOGGED` relations
// with `0A000`.
[[nodiscard]] Result<ast::TableRef> ParseRangeVar(const PgQuery__RangeVar& rv,
                                                  bool allow_alias);

// Deep-copies an unbound expression subtree (used when desugaring syntactic
// sugar like `BETWEEN` and `IN` where the LHS appears multiple times).
[[nodiscard]] std::unique_ptr<ast::Expr> CloneExpr(const ast::Expr& expr);

// Deep-copies an unbound `FROM`-clause `TableExpr` subtree.
[[nodiscard]] std::unique_ptr<ast::TableExpr> CloneTableExpr(
    const ast::TableExpr& node);

// Deep-copies an unbound `SelectStmt` subtree (including CTEs and subqueries).
[[nodiscard]] std::unique_ptr<ast::SelectStmt> CloneSelectStmt(
    const ast::SelectStmt& st);

// -----------------------------------------------------------------------------
// Cross-TU Entry Points
// -----------------------------------------------------------------------------

// Converts a PostgreSQL `WindowDef` (`OVER (...)` or `WINDOW w AS (...)`) into
// `ast::WindowDef`, decoding `frame_options` bit flags cleanly.
[[nodiscard]] Result<ast::WindowDef> ParseWindowDef(
    const PgQuery__WindowDef& wd);

// Converts a span of PostgreSQL `SortBy` nodes into `ast::OrderByItem`s
// (shared by `WindowDef`, `FuncCall::agg_order`, and SQL/JSON aggregates).
[[nodiscard]] Result<std::vector<ast::OrderByItem>> ParseSortByList(
    std::span<PgQuery__Node* const> nodes, std::string_view context_label);

// Deep-copies a vector of `ast::OrderByItem`s.
[[nodiscard]] std::vector<ast::OrderByItem> CloneOrderByList(
    const std::vector<ast::OrderByItem>& src);

// Converts a `PgQuery__Node` expression into `ast::Expr` via typed `node_case`
// switch dispatch in `parse_expr.cpp`.
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseExpr(
    const PgQuery__Node* node);

// -----------------------------------------------------------------------------
// Standard SQL/JSON Expression Parsers & Cloner (defined in parse_json.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonFuncExpr(
    const PgQuery__JsonFuncExpr& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonObjectConstructor(
    const PgQuery__JsonObjectConstructor& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonArrayConstructor(
    const PgQuery__JsonArrayConstructor& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonArrayQueryConstructor(
    const PgQuery__JsonArrayQueryConstructor& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonParseExpr(
    const PgQuery__JsonParseExpr& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonScalarExpr(
    const PgQuery__JsonScalarExpr& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonSerializeExpr(
    const PgQuery__JsonSerializeExpr& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonIsPredicate(
    const PgQuery__JsonIsPredicate& pred);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonObjectAgg(
    const PgQuery__JsonObjectAgg& node);
[[nodiscard]] Result<std::unique_ptr<ast::Expr>> ParseJsonArrayAgg(
    const PgQuery__JsonArrayAgg& node);
[[nodiscard]] Result<std::unique_ptr<ast::TableExpr>> ParseJsonTable(
    const PgQuery__JsonTable& node);
[[nodiscard]] std::unique_ptr<ast::Expr> CloneJsonExpr(const ast::Expr& expr);
[[nodiscard]] std::unique_ptr<ast::TableExpr> CloneJsonTable(
    const ast::JsonTableExpr& jt);

// Converts a `PgQuery__SelectStmt` into `ast::SelectStmt` via `parse_stmt.cpp`
// (invoked for top-level `SELECT`, CTEs, `FROM` subqueries, and `SubLink`
// expression subqueries). Locking clauses (`FOR UPDATE` / `FOR SHARE`) are
// permitted only when `allow_locking_clause` is true (top-level non-UNION
// queries).
[[nodiscard]] Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(
    const PgQuery__SelectStmt& stmt, bool allow_locking_clause = true);

// Shared `FROM`-clause, `VALUES`, `WITH` CTE, and top-level statement node
// entry points (defined in `parse_stmt.cpp`, consumed by `parse_dml.cpp` and
// `parse_utility.cpp`).
[[nodiscard]] Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(
    const PgQuery__Node* node);
[[nodiscard]] Result<std::vector<std::vector<std::unique_ptr<ast::Expr>>>>
ParseValuesLists(std::span<PgQuery__Node* const> values_lists);
[[nodiscard]] Status ParseWithClause(const PgQuery__WithClause& with_clause,
                                     std::vector<ast::CteDef>* out_ctes,
                                     bool* out_with_recursive);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(
    const PgQuery__Node* node);

// -----------------------------------------------------------------------------
// DML Statement Converters (defined in parse_dml.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseInsertStmt(
    const PgQuery__InsertStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseUpdateStmt(
    const PgQuery__UpdateStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseDeleteStmt(
    const PgQuery__DeleteStmt& stmt);

// -----------------------------------------------------------------------------
// Transaction & Utility Statement Converters (defined in parse_utility.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseTransactionStmt(
    const PgQuery__TransactionStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseVariableSetStmt(
    const PgQuery__VariableSetStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseVariableShowStmt(
    const PgQuery__VariableShowStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseExplainStmt(
    const PgQuery__ExplainStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseVacuumStmt(
    const PgQuery__VacuumStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCopyStmt(
    const PgQuery__CopyStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseListenStmt(
    const PgQuery__ListenStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseUnlistenStmt(
    const PgQuery__UnlistenStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseNotifyStmt(
    const PgQuery__NotifyStmt& stmt);

// -----------------------------------------------------------------------------
// DDL Statement Converters (defined in parse_ddl.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCreateSeqStmt(
    const PgQuery__CreateSeqStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseAlterSeqStmt(
    const PgQuery__AlterSeqStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCreateStmt(
    const PgQuery__CreateStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCompositeTypeStmt(
    const PgQuery__CompositeTypeStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseDropStmt(
    const PgQuery__DropStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCreateStatsStmt(
    const PgQuery__CreateStatsStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseAlterTableStmt(
    const PgQuery__AlterTableStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCreateSchemaStmt(
    const PgQuery__CreateSchemaStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseViewStmt(
    const PgQuery__ViewStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseRenameStmt(
    const PgQuery__RenameStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseTruncateStmt(
    const PgQuery__TruncateStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseCreateTableAsStmt(
    const PgQuery__CreateTableAsStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseIndexStmt(
    const PgQuery__IndexStmt& stmt);

// Canonically deparses a `PgQuery__Node` back into valid PostgreSQL SQL via
// `pg_query_deparse_protobuf` (defined in `parse_ddl.cpp`, shared with
// `parse_ddl_matview.cpp`).
[[nodiscard]] Result<std::string> DeparseQueryNode(PgQuery__Node* query_node);

// -----------------------------------------------------------------------------
// Materialized View DDL Converters (defined in parse_ddl_matview.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<ast::Statement>>
ParseCreateMaterializedViewStmt(const PgQuery__CreateTableAsStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>> ParseRefreshMatViewStmt(
    const PgQuery__RefreshMatViewStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>>
ParseAlterMaterializedViewStmt(const PgQuery__AlterTableStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>>
ParseRenameMaterializedViewStmt(const PgQuery__RenameStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<ast::Statement>>
ParseDropMaterializedViewStmt(const PgQuery__DropStmt& stmt);

// -----------------------------------------------------------------------------
// Partitioning DDL Converters (defined in parse_ddl_partition.cpp)
// -----------------------------------------------------------------------------

// Parses `PARTITION BY RANGE | LIST | HASH (col1, ...)` on `CREATE TABLE`.
[[nodiscard]] Result<ast::PartitionSpecAst> ParsePartitionSpec(
    const PgQuery__PartitionSpec& spec);

// Parses `FOR VALUES ...` or `DEFAULT` on `CREATE TABLE ... PARTITION OF` or
// `ALTER TABLE ... ATTACH PARTITION`.
[[nodiscard]] Result<ast::PartitionBoundAst> ParsePartitionBoundSpec(
    const PgQuery__PartitionBoundSpec& bound);

// Parses `AT_AttachPartition` / `AT_DetachPartition` into `out_action`.
[[nodiscard]] Status ParseAttachDetachPartitionAction(
    const PgQuery__AlterTableCmd& cmd, bool is_attach,
    ast::AlterTableAction* out_action);

}  // namespace rocksql::parser_detail
