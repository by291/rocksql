#pragma once

// =============================================================================
// parser/parser.hpp — SQL Parser Interface (`libpg-query` -> Internal AST)
// =============================================================================
//
// Translates raw PostgreSQL SQL text (including multi-statement batches
// separated by semicolons) into RockSQL's internal `ast::Statement` objects.
//
// Error Mapping:
//   - Empty or semicolon-only inputs return an empty vector with Status::Ok().
//   - Lexical / grammar errors from PostgreSQL return `SqlState::SYNTAX_ERROR`
//     (`42601`).
//   - Unsupported PostgreSQL constructs (e.g. `MERGE INTO`, `MATERIALIZED VIEW`,
//     BY, LIMIT, views, subqueries, unsupported types/constraints) return
//     `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`).
// =============================================================================

#include <memory>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "parser/ast.hpp"

namespace rocksql {

class Parser {
 public:
  // Parses `sql` into zero or more AST statements without throwing exceptions.
  [[nodiscard]] static Result<std::vector<std::unique_ptr<ast::Statement>>>
  Parse(std::string_view sql);

  // Parses a standalone SQL scalar expression (e.g. a persisted column
  // `DEFAULT` or `CHECK` expression string) by wrapping it in `SELECT <expr>`.
  [[nodiscard]] static Result<std::unique_ptr<ast::Expr>> ParseExpr(
      std::string_view expr_sql);
};

}  // namespace rocksql
