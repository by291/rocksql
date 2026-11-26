#pragma once

// =============================================================================
// binder/binder.hpp — SQL Semantic Analyzer & Type Coercion Pass
// =============================================================================
//
// Resolves table/alias/column references against `Catalog`, expands `*` /
// `table.*` projections (excluding hidden `_rowid`), validates operator and
// predicate types, and inserts explicit `BoundCastExpr` coercions following
// PostgreSQL rules.
// =============================================================================

#include <memory>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "parser/ast.hpp"

namespace rocksql {

class Binder {
 public:
  // Binds an unbound `ast::Statement` against `catalog`.
  // Returns PostgreSQL-aligned SQLSTATE errors on semantic failures:
  //   - `42P01` (`UNDEFINED_TABLE`): unknown table or FROM alias qualifier
  //   - `42703` (`UNDEFINED_COLUMN`): unknown column or reference without FROM
  //   - `42883` (`UNDEFINED_FUNCTION`): operator/WHERE/boolean type mismatch
  //   - `42601` (`SYNTAX_ERROR`): `SELECT *` without FROM, INSERT arity/dup col
  //   - `0A000` (`FEATURE_NOT_SUPPORTED`): unsupported explicit cast pair
  [[nodiscard]] static Result<std::unique_ptr<BoundStatement>> Bind(
      const ast::Statement& stmt, const Catalog& catalog);
};

}  // namespace rocksql
