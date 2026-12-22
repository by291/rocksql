#pragma once

// =============================================================================
// execution/fk_enforcer_internal.hpp — Private FK Enforcer Shared Helpers
// =============================================================================
//
// Module-private declarations shared across the foreign-key enforcer
// translation units (`fk_enforcer.cpp`, `fk_enforcer_check.cpp`,
// `fk_enforcer_cascade.cpp`, and `fk_enforcer_cold.cpp`).
//
// Kept deliberately lean (zero `txn/txn.hpp`, `expression_executor.hpp`, or
// storage codec includes) so cold/check/cascade TUs only pull in the heavy
// runtime headers they actually call.
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

struct ExecContext;
struct PhysicalExpr;

namespace fk_detail {

// Encodes a unique token `(table_id_be32 || pk_key)` for global intra-statement
// delete deduplication and cycle termination.
[[nodiscard]] std::string MakeRowToken(uint32_t table_id,
                                       std::string_view pk_key);

// Estimates tracked heap footprint of a `Value` vector for `TrackedReservation`.
[[nodiscard]] uint64_t EstimateValueVecBytes(
    const std::vector<Value>& vals) noexcept;

// Estimates tracked footprint of a token stored in `std::unordered_set`.
// Accounts for `std::string` heap payload plus node linkage overhead.
[[nodiscard]] uint64_t EstimateHashTokenBytes(std::string_view tok) noexcept;

// Evaluates a physical expression on a single-row `DataChunk`.
[[nodiscard]] Result<Value> EvalOneRow(
    const PhysicalExpr& expr, std::span<const LogicalType> schema_types,
    std::span<const Value> row_vals, const ExecContext* exec_ctx);

// Compares two same-type SQL values for equality using canonical MemComparable
// encoding (returns `false` when either operand is SQL NULL).
[[nodiscard]] bool SameTypeNonNullEqual(const Value& a, const Value& b);

// Returns true iff any value in `vals` is SQL NULL.
[[nodiscard]] bool AnyNull(std::span<const Value> vals) noexcept;

// Checks whether a child row's `fk.col_ids` values match the pre-converted
// `expected_child_vals` (all non-NULL, already converted to child column types).
[[nodiscard]] bool ChildRowMatchesConvertedKey(
    const TableCatalogEntry& child_table, const ForeignKeyConstraintDef& fk,
    std::span<const Value> child_row,
    std::span<const Value> expected_child_vals);

}  // namespace fk_detail

}  // namespace rocksql
