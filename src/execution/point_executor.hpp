#pragma once

// =============================================================================
// execution/point_executor.hpp — Zero-Pipeline Single-Row Point SELECT Executor
// =============================================================================
//
// Executes a compiled `PointPlan` directly against `Transaction::Get` and
// `DecodeTableRow` without constructing `PipelineBuilder`, `PipelineDriver`,
// `QueryMemoryPool`, or `DataChunk` for standard OLTP point lookups.
//
// Layer Isolation:
//   - Lives in `rocksql_execution` (`PUBLIC rocksql_physical_plan rocksql_runtime`).
//   - Strictly FREE of `binder/`, `parser/`, `optimizer/`, and `server/` includes.
// =============================================================================

#include <vector>

#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "planner/point_plan.hpp"

namespace rocksql {

class Transaction;

// Executes `plan` directly against `txn` under `exec_ctx`.
//
// Outcome contract:
//   - Returns `true` and populates `*out_row` with `plan.output_schema.size()`
//     values when a single matching row survives `key_exprs`, `residual_filter`,
//     and `LIMIT`/`OFFSET`.
//   - Returns `false` and leaves `*out_row` empty when 0 rows match.
//   - Returns a non-OK `Status` on cancellation (`57014`/`57P01`), MVCC schema
//     snapshot incompatibility (`40001`), negative `LIMIT`/`OFFSET` (`22003`), or
//     runtime expression evaluation errors.
[[nodiscard]] Result<bool> ExecutePointSelect(const PointPlan& plan,
                                              Transaction* txn,
                                              const ExecContext& exec_ctx,
                                              std::vector<Value>* out_row);

}  // namespace rocksql
