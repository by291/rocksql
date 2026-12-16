#pragma once

// =============================================================================
// common/base/expr_enums.hpp — Shared Expression, Clause & Visitor Enums
// =============================================================================
//
// Pure standard-library leaf header in `rocksql_common` defining operator,
// subquery, clause, and traversal enums shared across `parser`, `binder`,
// `planner`, `optimizer`, `rocksql_physical_plan`, and `execution`.
//
// Layer Isolation:
//   - Depends ONLY on `<cstdint>`.
//   - Allows `PhysicalExpr`, `PhysicalPlanNode`, `Explain`, and `src/execution/`
//     to reference operator and SQL clause discriminators without ever
//     including `binder/` or `parser/`.
// =============================================================================

#include <cstdint>

namespace rocksql {

// -----------------------------------------------------------------------------
// Expression Operator Enums
// -----------------------------------------------------------------------------

// Unary arithmetic operators (`+x`, `-x`).
enum class UnaryOp {
  PLUS,
  MINUS,
};

// Binary arithmetic, string, pattern, comparison, and JSONB operators.
// Note: SQL `<=` and `>=` are normalized to `LTE` and `GTE` for downstream
// optimizer and execution passes.
enum class BinaryOp {
  ADD,
  SUB,
  MUL,
  DIV,
  MOD,
  EQ,
  NEQ,
  LT,
  LTE,
  GT,
  GTE,
  CONCAT,
  LIKE,
  ILIKE,
  REGEX_MATCH,
  REGEX_NOT_MATCH,
  REGEX_IMATCH,
  REGEX_NOT_IMATCH,
  IS_DISTINCT_FROM,
  IS_NOT_DISTINCT_FROM,
  JSON_GET,
  JSON_GET_TEXT,
  JSON_PATH,
  JSON_PATH_TEXT,
  JSON_CONTAINS,
  JSON_CONTAINED_BY,
  JSON_EXISTS,
  JSON_EXISTS_ANY,
  JSON_EXISTS_ALL,
  JSON_DELETE_PATH,
  JSON_PATH_EXISTS,
  JSON_PATH_MATCH,
};

// SQL three-valued boolean connectives.
enum class BoolOp {
  AND,
  OR,
  NOT,
};

// SQL null-testing predicates (always return non-NULL BOOLEAN).
enum class NullTestOp {
  IS_NULL,
  IS_NOT_NULL,
};

// Supported expression subquery forms (`EXISTS`, `IN`, scalar `(SELECT ...)`,
// `ARRAY(SELECT ...)`, `op ANY`, and `op ALL`).
enum class SubqueryKind {
  EXISTS,
  IN_SUBQUERY,
  SCALAR,
  ARRAY,
  ANY_SUBQUERY,
  ALL_SUBQUERY,
};

// -----------------------------------------------------------------------------
// DML & Query Clause Enums
// -----------------------------------------------------------------------------

// Action performed when an `INSERT ... ON CONFLICT` arbiter detects a
// uniqueness violation.
enum class OnConflictAction : uint8_t {
  NONE = 0,
  DO_NOTHING = 1,
  DO_UPDATE = 2,
};

// Resolved uniqueness arbiter for `INSERT ... ON CONFLICT`.
enum class OnConflictArbiterKind : uint8_t {
  ANY_UNIQUE = 0,    // `ON CONFLICT DO NOTHING` with no explicit arbiter
  PRIMARY_KEY = 1,   // Matched target table's explicit PRIMARY KEY
  UNIQUE_INDEX = 2,  // Matched target table's unique index (`arbiter_index_id`)
};

// Discriminator for `SELECT` set operations (`UNION`, `INTERSECT`, `EXCEPT`).
enum class SetOpKind {
  NONE,
  UNION,
  UNION_ALL,
  INTERSECT,
  INTERSECT_ALL,
  EXCEPT,
  EXCEPT_ALL,
};

// Window frame unit (`ROWS`, `RANGE`, `GROUPS`).
enum class WindowFrameMode {
  RANGE,
  ROWS,
  GROUPS,
};

// Window frame boundary kind.
enum class WindowFrameBoundKind {
  UNBOUNDED_PRECEDING,
  OFFSET_PRECEDING,
  CURRENT_ROW,
  OFFSET_FOLLOWING,
  UNBOUNDED_FOLLOWING,
};

// Window frame exclusion clause (`EXCLUDE NO OTHERS / CURRENT ROW / GROUP / TIES`).
enum class WindowFrameExclude {
  NO_OTHERS,
  CURRENT_ROW,
  GROUP,
  TIES,
};

// -----------------------------------------------------------------------------
// Expression & Plan Visitor Control Flow
// -----------------------------------------------------------------------------

// Explicit flow-control action returned by pre-order visitors and transformers
// across both `BoundExpr` and `PhysicalExpr` trees.
// Callbacks may also return `void` (equivalent to `CONTINUE`) or `bool`
// (where `true` means `CONTINUE` and `false` means `STOP` / short-circuit).
enum class VisitControl {
  CONTINUE,       // Descend into children and continue visiting siblings.
  SKIP_CHILDREN,  // Prune children of the current node; continue siblings.
  STOP,           // Abort the entire traversal immediately.
};

}  // namespace rocksql
