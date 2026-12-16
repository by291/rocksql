#pragma once

// =============================================================================
// binder/expr_immutability.hpp — Immutability & Column-Dependency Validator
// =============================================================================
//
// Validates bound expressions used in persistent table/index definitions:
//   - `GENERATED ALWAYS AS (<expr>) STORED` column expressions
//   - Expression index key expressions (`CREATE INDEX ON t ((<expr>))`)
//   - Partial index predicates (`CREATE INDEX ... WHERE <expr>`)
//
// Enforces PostgreSQL-aligned immutability and structural rules:
//   - Rejects subqueries, aggregates, window functions, `GROUPING(...)`,
//     outer column references, and query parameters (`$n`).
//   - Requires `FunctionVolatility::IMMUTABLE` on every scalar function.
//   - Rejects session-timezone-dependent `CAST` conversions involving
//     `TIMESTAMPTZ`.
//   - Rejects references to hidden `_rowid` and (for `GENERATED_STORED`)
//     references to other generated columns (preventing chaining cycles).
//   - Collects sorted, deduplicated base column `col_id`s for `UPDATE` dirty
//     propagation and `ALTER TABLE DROP/RENAME/ALTER TYPE` dependency tracking.
// =============================================================================

#include <cstdint>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"

namespace rocksql {

// Identifies which persistent DDL construct owns the validated expression so
// error messages and generated-column chaining rules match PostgreSQL.
enum class ExprConstraintContext : uint8_t {
  GENERATED_STORED,
  INDEX_KEY_EXPR,
  INDEX_PREDICATE,
};

// Output metadata extracted from a validated immutable table expression.
struct ValidatedColumnExpr {
  // Sorted, deduplicated persistent `ColumnDef::col_id` values referenced by
  // the expression.
  std::vector<uint32_t> referenced_col_ids;
};

// Validates that `expr` is strictly deterministic (`IMMUTABLE`), free of
// forbidden query constructs, and references only valid user columns of
// `table`. Returns sorted `referenced_col_ids` on success or a PG SQLSTATE
// error (`42P17` / `0A000`) on failure.
[[nodiscard]] Result<ValidatedColumnExpr> ValidateImmutableTableExpr(
    const BoundExpr& expr, const TableCatalogEntry& table,
    ExprConstraintContext ctx);

}  // namespace rocksql
