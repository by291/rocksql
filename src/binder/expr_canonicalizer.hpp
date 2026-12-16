#pragma once

// =============================================================================
// binder/expr_canonicalizer.hpp — Canonical Expression Normalization for
// Expression Index Matching, Partial Implication & ON CONFLICT Arbiters
// =============================================================================
//
// Produces a canonical clone of a `BoundExpr` so semantically identical forms
// compare equal via `BoundExprEquals`:
//   - Normalizes JSONB subscript read `__jsonb_subscript(doc, key)` into
//     `BinaryOp::JSON_GET(doc, key)` so `doc['a']['b']` matches `(doc->'a'->'b')`.
//   - Strips redundant no-op identity `CAST(x AS T)` when `x.return_type == T`.
//   - Normalizes constant-on-left comparisons (`const <op> expr`) into
//     `expr <flipped_op> const`.
//
// Placed in `src/binder/` so both `bind_dml.cpp` (`ON CONFLICT`) and
// `src/optimizer/` share the exact same canonicalization rules.
// =============================================================================

#include <memory>

#include "binder/bound_expr.hpp"

namespace rocksql {

// Returns a canonically normalized deep clone of `expr` suitable for structural
// matching via `BoundExprEquals`.
[[nodiscard]] std::unique_ptr<BoundExpr> CanonicalizeExprForIndexMatch(
    const BoundExpr& expr);

}  // namespace rocksql
