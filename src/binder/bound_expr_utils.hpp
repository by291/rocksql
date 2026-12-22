#pragma once

// =============================================================================
// binder/bound_expr_utils.hpp — Minimal BoundExpr Flattening Helpers
// =============================================================================
//
// Declares non-owning `BoolOp::AND` / `BoolOp::OR` tree flattening helpers
// shared across `binder/` and `optimizer/` without pulling in heavy visitor,
// catalog, optimizer, or `txn/` headers.
//
// Dependency Invariant:
//   Depends ONLY on `binder/bound_expr.hpp`, `<cstddef>`, and `<vector>`.
// =============================================================================

#include <cstddef>
#include <vector>

#include "binder/bound_expr.hpp"

namespace rocksql {

// Flattens nested `BoolOp::AND` trees into non-owning leaf conjunct pointers
// in deterministic left-to-right order, appending to `out`. No-op when
// `expr == nullptr || out == nullptr`.
void CollectAndConjuncts(const BoundExpr* expr,
                         std::vector<const BoundExpr*>* out);

// Flattens nested `BoolOp::OR` trees into non-owning leaf disjunct pointers in
// deterministic left-to-right order, appending to `out`. No-op when
// `expr == nullptr || out == nullptr`.
void CollectOrDisjuncts(const BoundExpr* expr,
                        std::vector<const BoundExpr*>* out);

// Flattens nested `BoolOp::OR` trees into non-owning leaf disjunct pointers,
// appending at most `max_disjuncts` entries in total to `out`. Returns `false`
// if `expr == nullptr`, `out == nullptr`, or appending another leaf disjunct
// would exceed `max_disjuncts`.
[[nodiscard]] bool CollectOrDisjunctsBounded(
    const BoundExpr* expr, size_t max_disjuncts,
    std::vector<const BoundExpr*>* out);

}  // namespace rocksql
