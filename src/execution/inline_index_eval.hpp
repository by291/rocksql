#pragma once

// =============================================================================
// execution/inline_index_eval.hpp — Unified Synchronous Inline Index Evaluator
// =============================================================================
//
// Evaluates compiled synchronous inline indexes (`BTREE`, and `GIN` in Part 2B)
// over a full user table row for every write & maintenance path:
//   - `PhysicalInsert` (including `ON CONFLICT DO UPDATE`)
//   - `PhysicalUpdate` & `UpdatePlanBuffer`
//   - `PhysicalDelete`
//   - `PhysicalLockRows` / EPQ `RecordRowIndexConflictTs`
//   - `FkEnforcer` (`ON DELETE CASCADE` / `ON UPDATE CASCADE` / `SET NULL` /
//     `SET DEFAULT`)
//   - `CopyInSession`
//   - `ddl::BackfillInlineIndexInTxn` & `ddl::AlterTableRewrite`
//
// Plain B-Tree indexes bypass `DataChunk` / `ExpressionExecutor` completely;
// expression and partial (`WHERE`) indexes evaluate the predicate first (short-
// circuiting on `FALSE` or `NULL` so expression keys are never evaluated on
// excluded rows) and encode matching keys with `KeyCodec`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {

// Finds the `CompiledInlineIndex` matching `index_id` in `inline_indexes`, or
// returns `nullptr` if absent.
[[nodiscard]] const CompiledInlineIndex* FindCompiledInlineIndex(
    std::span<const CompiledInlineIndex> inline_indexes,
    uint32_t index_id) noexcept;

// Evaluates `idx` (plain, expression, and/or partial B-Tree index) against
// `row[0 .. user_schema_types.size() - 1]` and `pk_vals`.
//   - Returns `std::nullopt` when `idx.predicate != nullptr` evaluates to
//     `FALSE` or `NULL` (row excluded from the partial index).
//   - Returns the encoded `(key, val, is_unique_non_null)` record otherwise.
//   - When `reusable_row_chunk != nullptr` and expression/predicate evaluation
//     is needed, reuses its vector storage across rows to avoid per-row heap
//     allocations.
[[nodiscard]] Result<std::optional<detail::EncodedIndexRecord>>
EvalBtreeIndexRecord(const CompiledInlineIndex& idx, uint32_t write_storage_id,
                     std::span<const LogicalType> user_schema_types,
                     std::span<const Value> row,
                     std::span<const Value> pk_vals,
                     const ExecContext* exec_ctx,
                     DataChunk* reusable_row_chunk = nullptr);

}  // namespace rocksql
