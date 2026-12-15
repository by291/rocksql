#pragma once

// =============================================================================
// optimizer/rewrites/constraint_rewrites_internal.hpp — Private Rewrite API
// =============================================================================
//
// Declares shared types, expression-purity helpers, and rule entry points used
// strictly across the Stage 2 constraint-rewrite translation units:
//   - `src/optimizer/rewrites/constraint_rewrites.cpp`       (driver, DISTINCT,
//                                                             GROUP BY FD)
//   - `src/optimizer/rewrites/constraint_rewrites_joins.cpp` (outer-join &
//                                                             FK inner-join
//                                                             elimination)
//   - `src/optimizer/rewrites/constraint_rewrites_check.cpp` (3VL CHECK
//                                                             contradiction
//                                                             pruning)
//
// Visibility Invariant (enforced by Rule 2ac in `scripts/check_layer_deps.py`):
//   This header MUST NEVER be included outside those three sibling TUs.
// =============================================================================

#include <memory>
#include <string>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "common/types/type.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"

namespace rocksql::constraint_rewrites_detail {

using BindingSet = ankerl::unordered_dense::set<ColumnBinding>;

// Maps an eliminated parent key binding (`r_bind`) to its replacement child FK
// column reference (`c_bind`, type, name) for upward expression substitution.
struct BindingReplacement {
  ColumnBinding target_binding;
  LogicalType type;
  std::string col_name;
};

using BindingReplacementMap =
    ankerl::unordered_dense::map<ColumnBinding, BindingReplacement>;

// Returns true iff `expr` is free of volatile calls, subqueries, core faulting
// operators, and runtime `$n` parameters (defined in `constraint_rewrites.cpp`).
[[nodiscard]] bool ExprIsPureAndFaultFree(const BoundExpr* expr) noexcept;

// Rewrite 1: Redundant `LEFT` & symmetric `RIGHT JOIN` elimination (defined in
// `constraint_rewrites_joins.cpp`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> TryEliminateOuterJoin(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, const CteLogicalPropertiesMap& cte_props);

// Rewrite 2: Redundant `INNER JOIN` elimination via `FK + NOT NULL` (defined
// in `constraint_rewrites_joins.cpp`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> TryEliminateFkInnerJoin(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    const BindingSet& non_substitutable, bool block_all_substitutions,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, const CteLogicalPropertiesMap& cte_props,
    BindingReplacementMap* out_subs);

// Rewrite 5: 3VL `CHECK`-constraint contradiction pruning over `Filter -> Get`
// (defined in `constraint_rewrites_check.cpp`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode>
TryPruneFilterOverGetByCheckConstraints(std::unique_ptr<LogicalPlanNode> node,
                                        const OptimizerContext& ctx);

}  // namespace rocksql::constraint_rewrites_detail
