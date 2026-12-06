#pragma once

// =============================================================================
// parser/ast_enums.hpp — Lightweight SQL Query Clause Enums
// =============================================================================
//
// Leaf parser header defining set-operation (`SetOpKind`) and window-frame
// clause (`WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude`)
// enums so `function`, `optimizer`, and `execution` headers never need to
// include the full 1,389-line `parser/ast.hpp` AST hierarchy.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

namespace rocksql {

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

namespace ast {

// Preserved namespace alias so AST and downstream callers referencing
// `ast::SetOpKind` compile cleanly without pulling in `parser/ast.hpp`.
using SetOpKind = rocksql::SetOpKind;

}  // namespace ast

}  // namespace rocksql
