#pragma once

// =============================================================================
// parser/ast_enums.hpp — Lightweight SQL Query Clause Enum Aliases
// =============================================================================
//
// Re-exports shared clause enums from `common/base/expr_enums.hpp` into the
// `rocksql::ast` namespace so parser/AST callers referencing `ast::SetOpKind`
// and `ast::OnConflictAction` continue compiling without pulling in the full
// `parser/ast.hpp` hierarchy.
//
// Dependency Invariant:
//   Depends ONLY on `common/base/expr_enums.hpp`.
// =============================================================================

#include "common/base/expr_enums.hpp"

namespace rocksql::ast {

// Preserved namespace aliases so parser/AST and binder callers referencing
// `ast::SetOpKind` or `ast::OnConflictAction` compile cleanly.
using SetOpKind = rocksql::SetOpKind;
using OnConflictAction = rocksql::OnConflictAction;

}  // namespace rocksql::ast
