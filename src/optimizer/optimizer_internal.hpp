#pragma once

// =============================================================================
// optimizer/optimizer_internal.hpp — Private Optimizer Pass Helpers
// =============================================================================
//
// Declares internal helpers shared strictly across the optimizer pass
// translation units in `src/optimizer/`:
//   - `constant_folding.cpp`   (Pass 1: constant folding & boolean simplification)
//   - `predicate_pushdown.cpp` (Pass 3: predicate pushdown across Joins/Proj)
//   - `index_selection.cpp`    (Pass 5: stats-aware access-path selection)
//   - `column_pruning.cpp`     (Pass 6: top-down column pruning & covering)
//   - `optimizer.cpp`          (Declarative 6-pass pipeline driver)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/optimizer/optimizer.hpp` or any
//   file outside `src/optimizer/`. External modules depend solely on the public
//   API in `optimizer/optimizer.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <set>
#include <vector>

#include "optimizer/optimizer.hpp"

namespace rocksql::optimizer_detail {

// -----------------------------------------------------------------------------
// Expression Safety & Substitution Helpers
// -----------------------------------------------------------------------------

// Returns true if evaluating `expr` could raise a runtime SQL error (e.g.,
// numeric overflow 22003, division by zero 22012, invalid cast/regex 22P02).
// Used during boolean short-circuiting so `FALSE AND expr` / `TRUE OR expr`
// does not silently drop a peer expression that may fault at runtime.
[[nodiscard]] bool MayRaiseRuntimeError(const BoundExpr* expr) noexcept;

// Replaces every `BoundColumnRefExpr(col_idx)` in `expr` with a clone of
// `mapping[col_idx]` (when non-null), and lifts depth-1 `BoundOuterColRefExpr`
// entries inside correlated subqueries into matching outer scopes.
[[nodiscard]] std::unique_ptr<BoundExpr> SubstituteColumnRefs(
    std::unique_ptr<BoundExpr> expr,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping);

// -----------------------------------------------------------------------------
// Secondary Index Covering & Subtree Selection Helpers
// -----------------------------------------------------------------------------

// Returns true iff every table column index in `table_col_indices` is stored
// directly in `(index.key_columns ∪ table.pk_col_indices)`, enabling an
// index-only scan without primary-table row lookups.
[[nodiscard]] bool AreColumnsCoveredBySecondaryIndex(
    const TableCatalogEntry& table, const IndexCatalogEntry& index,
    const std::vector<uint32_t>& table_col_indices);

// Returns true iff `spec` targets a secondary index and covers all columns in
// `projected_col_indices`. Always returns `false` for Primary Key scans (which
// already read the clustered row directly).
[[nodiscard]] bool ComputeIsCovering(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices);

// Recursively selects the cheapest access path (`LogicalIndexScan` vs
// `LogicalGet`) for `Filter(Get)` subtrees while propagating `parent_needed`
// column positions down to accurately evaluate covering-index eligibility.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> SelectIndexesInSubtree(
    std::unique_ptr<LogicalPlanNode> node,
    const std::set<uint32_t>* parent_needed_positions,
    bool preserve_all_columns, const Catalog* catalog);

}  // namespace rocksql::optimizer_detail
