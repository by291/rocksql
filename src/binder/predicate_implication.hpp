#pragma once

// =============================================================================
// binder/predicate_implication.hpp — Sound Partial-Index Predicate Implication
// =============================================================================
//
// Proves whether a set of query filter conjuncts `Q_1 ∧ ... ∧ Q_k` logically
// implies a partial-index `WHERE` predicate `P` (`Q => P`), guaranteeing zero
// false positives (conservative `false` on unrecognized predicate shapes).
//
// Shared across:
//   - `src/binder/bind_dml.cpp`: `INSERT ... ON CONFLICT (...) WHERE` arbiter
//     matching against partial unique indexes.
//   - `src/optimizer/physical/index_selection.cpp` & `physical_gin_candidates`:
//     partial B-Tree and GIN index eligibility.
//   - `src/optimizer/cbo/selectivity_extended.cpp`: gating partial expression
//     index `IndexStats` so subset distributions never contaminate unrelated
//     queries.
// =============================================================================

#include <span>

#include "binder/bound_expr.hpp"

namespace rocksql {

// Returns `true` ONLY when every row satisfying all `query_conjuncts` is
// guaranteed to satisfy `index_predicate` under PostgreSQL three-valued logic.
[[nodiscard]] bool PredicateImplies(
    std::span<const BoundExpr* const> query_conjuncts,
    const BoundExpr& index_predicate);

}  // namespace rocksql
