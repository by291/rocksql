#pragma once

// =============================================================================
// execution/exec_context.hpp — Per-Execution Runtime Context
// =============================================================================
//
// Carries execution-scoped runtime state (positional query parameters `$1..$n`
// in Task 1, extended in Task 4 with correlated outer-row bindings and
// `SubqueryExecutor*`) down through `PipelineBuilder`, physical operators, and
// `ExpressionExecutor`.
//
// Kept as a lightweight non-owning struct so unparameterized statements can
// pass `nullptr` with zero allocation overhead.
// =============================================================================

#include <vector>

#include "common/value.hpp"

namespace rocksql {

// Per-execution runtime state threaded into `PipelineBuilder::BuildExecutor`
// and `ExpressionExecutor::{Evaluate, Select}`.
//
// Lifetime: the caller must keep `*params` alive for the entire duration of
// `Pipeline::Execute()` / `PipelineExecutor::Execute()`.
struct ExecContext {
  // 0-indexed array of bound parameter values (`(*params)[i]` corresponds to
  // 1-based positional SQL parameter `$(i + 1)`).
  const std::vector<Value>* params = nullptr;
};

}  // namespace rocksql
