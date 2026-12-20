#pragma once

// =============================================================================
// optimizer/rewrites/partition_pruning.hpp — Static & Dynamic Partition Pruning
// =============================================================================
//
// Stage 2.2 logical rewrite pass running after `predicate_pushdown`,
// `equivalence_classes`, and `constant_folding`, and strictly before Stage 3
// DPhyp `join_reordering`:
//   - Annotates every `LogicalGet` targeting a partitioned parent with its
//     `LogicalPartitionPruningInfo` (ordered `surviving_child_ids` + extracted
//     `$1..$n` `dynamic_prune_predicates`).
//   - Supports `RANGE` (single & multi-column lexicographic intervals,
//     `MINVALUE`/`MAXVALUE`, `NULL -> DEFAULT`, gap-free `DEFAULT` pruning),
//     `LIST` (`NULL` buckets, `=`, `IN`, `<>`, range filters over finite list
//     sets), `HASH` (single & multi-column finite Cartesian routing), and
//     bounded top-level `OR` disjunctions.
//   - Keeps partitioned parents as a single relation in DPhyp while exposing
//     post-pruning surviving-child cardinality to `LogicalPropertyDeriver`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <span>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"

namespace rocksql {

// Evaluates static compile-time partition pruning and extracts parameterized
// `$1..$n` dynamic pruning predicates for a single partitioned parent
// `LogicalGet` given its enclosing filter `conjuncts`.
[[nodiscard]] LogicalPartitionPruningInfo EvaluatePartitionPruningForPredicates(
    const TableCatalogEntry& parent, uint64_t table_index,
    std::span<const BoundExpr* const> conjuncts, const CatalogView& catalog);

// Walks `root`, locating every `LogicalGet` on a partitioned parent together
// with its enclosing `LogicalFilter` conjuncts, and populates
// `LogicalGet::partition_pruning`.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> PrunePartitionsInPlan(
    std::unique_ptr<LogicalPlanNode> root, const OptimizerContext& ctx);

}  // namespace rocksql
