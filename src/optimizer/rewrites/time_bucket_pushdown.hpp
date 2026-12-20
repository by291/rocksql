#pragma once

// =============================================================================
// optimizer/rewrites/time_bucket_pushdown.hpp — Monotonic Bucket Range Pushdown
// =============================================================================
//
// Stage 2 logical rewrite pass running strictly BEFORE `PushDownPredicatesInPlan`
// and gated on `PlanFeatures::has_filter`:
//   - Scans `LogicalFilter` conjuncts for comparisons of the form:
//       `time_bucket(W, col[, origin[, offset | tz]]) <op> C`
//       `date_bin(W, col, origin) <op> C`
//     (and commutative `C <op> fn(...)`).
//   - Derives sound implied range conjuncts on the underlying column `col`
//     (`col >= ...`, `col < ...`, or `FALSE` when unaligned on an exact fixed/UTC
//     `=` comparison) using the exact shared `time_bucket_math` helpers.
//   - Because pure `col <op> Const` conjuncts are fault-free (no
//     `kExprPropMayFaultCore`), `PushDownPredicatesInPlan` pushes them right
//     past `LogicalJoin`, `LogicalUnion`, and `LogicalProjection`, firing both
//     static Partition Pruning and PAX ZoneMap pruning cleanly.
//   - Checks both the enclosing `LogicalFilter` AND its subtree for already-
//     present/tighter bounds so Stage 2 converges in a single pass with zero
//     `OPT_NON_CONVERGE` oscillation.
// =============================================================================

#include <memory>

#include "optimizer/logical_plan.hpp"

namespace rocksql::optimizer_detail {

[[nodiscard]] std::unique_ptr<LogicalPlanNode> DeriveTimeBucketRangeConjuncts(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed = nullptr);

}  // namespace rocksql::optimizer_detail
