#pragma once

// =============================================================================
// optimizer/analysis/expr_properties.hpp — Unified Single-Pass Expression Property Analysis
// =============================================================================
//
// Centralizes expression-level safety, purity, volatility, correlation, and
// subquery checks for both `BoundExpr` and `PhysicalExpr` trees inside
// `src/optimizer/`.
//
// Replacing ~20 ad-hoc recursive walkers across optimizer passes with a single
// bitmask pass (`ComputeExprProperties`) guarantees:
//   1. Uniform conservative handling of unresolved scalar functions
//      (`sf.func == nullptr` always sets `kExprPropVolatile`).
//   2. Identical runtime-fault detection across constant folding, equivalence
//      classes, constraint rewrites, index selection, ordered aggregation, and
//      subquery decorrelation (with explicit `allow_param` opt-in).
//   3. Zero heap allocations per traversal (`VisitBoundExpr`/`VisitPhysicalExpr`).
//
// Visibility Invariant (enforced by `scripts/check_layer_deps.py` Rule 2x):
//   Strictly private to internal `src/optimizer/*` files (NEVER included from
//   `optimizer/optimizer.hpp` or any non-`optimizer/` file under `src/`) and
//   `tests/unit/*`.
// =============================================================================

#include <cstdint>
#include <vector>

#include "binder/bound_expr.hpp"
#include "optimizer/logical_plan.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::optimizer_detail {

// Bitmask flags describing structural and semantic properties of an expression
// tree. Multiple flags may be tested cheaply from a single pass.
enum ExprPropertyBits : uint32_t {
  kExprPropNone = 0,

  // Contains a `VOLATILE` scalar function OR an unresolved scalar function
  // (`sf.func == nullptr`, conservatively treated as volatile).
  kExprPropVolatile = 1u << 0,

  // Contains a shallow `BoundExprKind::SUBQUERY` or `PhysicalExprKind::SUBQUERY`
  // node (does NOT descend into `BoundSubqueryExpr::subquery`).
  kExprPropSubquery = 1u << 1,

  // Contains a shallow `OUTER_COLUMN_REF` node (`BoundExpr` or `PhysicalExpr`).
  kExprPropOuterRef = 1u << 2,

  // Contains a `BoundExprKind::AGGREGATE` node.
  kExprPropAggregate = 1u << 3,

  // Contains a `BoundExprKind::WINDOW` node.
  kExprPropWindow = 1u << 4,

  // Contains a `PARAM` node (`$1`, `$2`, ...).
  kExprPropParam = 1u << 5,

  // May raise a runtime SQL error independent of bound parameter values
  // (casts, scalar functions, unary minus overflow, arithmetic/regex/JSON
  // binary operators, or subqueries). Combine with `kExprPropParam` when
  // parameter evaluation must also be treated conservatively as potentially
  // faulting.
  kExprPropMayFaultCore = 1u << 6,
};

// Computes all `ExprPropertyBits` of `expr` in one non-allocating traversal.
// Passing `nullptr` returns `kExprPropNone`.
[[nodiscard]] uint32_t ComputeExprProperties(const BoundExpr* expr) noexcept;
[[nodiscard]] uint32_t ComputeExprProperties(const PhysicalExpr* expr) noexcept;

// Tests whether any bit in `mask` is set in `props`.
[[nodiscard]] inline bool HasAnyExprProp(uint32_t props,
                                         uint32_t mask) noexcept {
  return (props & mask) != 0;
}

// -----------------------------------------------------------------------------
// Convenience Single-Property Wrappers
// -----------------------------------------------------------------------------

[[nodiscard]] inline bool ExprHasSubquery(const BoundExpr* expr) noexcept {
  return (ComputeExprProperties(expr) & kExprPropSubquery) != 0;
}

[[nodiscard]] inline bool ExprHasVolatile(const BoundExpr* expr) noexcept {
  return (ComputeExprProperties(expr) & kExprPropVolatile) != 0;
}

[[nodiscard]] inline bool ExprHasVolatile(const PhysicalExpr* expr) noexcept {
  return (ComputeExprProperties(expr) & kExprPropVolatile) != 0;
}

[[nodiscard]] bool ExprHasVolatileOrSubquery(const BoundExpr* expr) noexcept;

[[nodiscard]] bool ExprHasVolatileOrSubquery(
    const PhysicalExpr* expr) noexcept;

[[nodiscard]] bool MayRaiseRuntimeError(const BoundExpr* expr) noexcept;

[[nodiscard]] bool MayRaiseRuntimeError(const PhysicalExpr* expr) noexcept;

[[nodiscard]] inline bool ExprHasOuterRef(const BoundExpr* expr) noexcept {
  return (ComputeExprProperties(expr) & kExprPropOuterRef) != 0;
}

[[nodiscard]] inline bool ExprHasParam(const BoundExpr* expr) noexcept {
  return (ComputeExprProperties(expr) & kExprPropParam) != 0;
}

[[nodiscard]] inline bool ExprMayRaiseError(const BoundExpr* expr,
                                            bool allow_param = false) noexcept {
  const uint32_t mask = allow_param ? kExprPropMayFaultCore
                                    : (kExprPropMayFaultCore | kExprPropParam);
  return (ComputeExprProperties(expr) & mask) != 0;
}

[[nodiscard]] inline bool ExprMayRaiseError(const PhysicalExpr* expr,
                                            bool allow_param = false) noexcept {
  const uint32_t mask = allow_param ? kExprPropMayFaultCore
                                    : (kExprPropMayFaultCore | kExprPropParam);
  return (ComputeExprProperties(expr) & mask) != 0;
}

// -----------------------------------------------------------------------------
// Shared Plan & Disjunct Helpers
// -----------------------------------------------------------------------------

// Returns true iff any node in the logical subtree rooted at `root` contains a
// `BoundExprKind::SUBQUERY` expression.
[[nodiscard]] bool SubtreeHasSubqueryExpr(const LogicalPlanNode* root) noexcept;

// Flattens nested `BoolOp::OR` trees into non-owning leaf disjunct pointers in
// left-to-right order, appending to `out`.
void CollectOrDisjunctViews(const BoundExpr* expr,
                            std::vector<const BoundExpr*>* out);

}  // namespace rocksql::optimizer_detail
