// =============================================================================
// optimizer/analysis/logical_properties_internal.hpp — Private Property Helpers
// =============================================================================
//
// Private implementation header shared exclusively by
// `src/optimizer/analysis/predicate_properties.cpp` and
// `src/optimizer/analysis/logical_properties.cpp`. Enforced by
// `scripts/check_layer_deps.py` Rule 2ac.
// =============================================================================

#pragma once

#include <cstdint>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/analysis/logical_properties.hpp"

namespace rocksql::logical_props_detail {

// Returns `true` iff `expr` is provably SQL `FALSE` or SQL `NULL` constant.
[[nodiscard]] bool IsConstFalseOrNull(const BoundExpr* expr) noexcept;

// Returns `true` iff `expr` is guaranteed to evaluate to a non-NULL value
// given `child_non_null`.
[[nodiscard]] bool IsNonNullExpr(
    const BoundExpr* expr,
    const ankerl::unordered_dense::set<ColumnBinding>& child_non_null) noexcept;

// Returns non-null pointer if `expr` is a direct `BoundColumnRefExpr` (no casts).
[[nodiscard]] const BoundColumnRefExpr* AsDirectColRef(
    const BoundExpr* expr) noexcept;

// Enforces all global output-scope & emptiness invariants on `props`.
void FinalizeProperties(LogicalProperties* props,
                        const std::vector<ColumnBinding>& output_bindings);

void ExtractNonNullsFromPredicate(
    const BoundExpr* pred,
    ankerl::unordered_dense::set<ColumnBinding>* non_nulls);

void ExtractFdsFromPredicate(const BoundExpr* pred,
                             std::vector<FunctionalDependency>* fds);

void AppendKeyDerivedFds(const LogicalProperties& src,
                         const std::vector<ColumnBinding>& src_bindings,
                         bool nullable_side,
                         std::vector<FunctionalDependency>* out_fds);

// Returns `true` iff every row from `other` matches AT MOST ONE row of `side`
// under `join_cond`.
[[nodiscard]] bool MatchesAtMostOneRow(
    const LogicalProperties& side_props,
    const ankerl::unordered_dense::set<ColumnBinding>& other_bindings,
    const BoundExpr* join_cond);

// Appends composite join keys `K_L U K_R` into `out_keys`, propagating
// `nulls_distinct = K_L.nulls_distinct || K_R.nulls_distinct`.
void AppendCompositeJoinKeys(const std::vector<UniqueKey>& left_keys,
                             const std::vector<UniqueKey>& right_keys,
                             std::vector<UniqueKey>* out_keys);

// Populates base-table `non_null_bindings` and `unique_keys` (respecting MVCC
// `snapshot_read_ts` on unique indexes).
void PopulateBaseTableConstraints(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    uint64_t snapshot_read_ts, LogicalProperties* props);

}  // namespace rocksql::logical_props_detail
