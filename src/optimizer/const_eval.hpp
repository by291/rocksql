#pragma once

// =============================================================================
// optimizer/const_eval.hpp — Execution-Free Constant Evaluator Callback
// =============================================================================
//
// Decouples `src/optimizer/` from `src/execution/` (`ExpressionExecutor`) by
// routing compile-time scalar constant folding through a lightweight function
// pointer installed once by `execution::EnsureBuiltinFunctionKernelsRegistered`.
//
// Concurrency & Safety Invariants:
//   - The process-wide default callback is stored in a `std::atomic` with
//     `memory_order_release` / `memory_order_acquire` synchronization so
//     concurrent optimizer threads never race with lazy kernel initialization
//     under ThreadSanitizer.
//   - When no callback is installed (`DefaultConstEvalFn() == nullptr`),
//     constant folding gracefully leaves complex expressions unfolded for
//     runtime evaluation rather than crashing or failing optimization.
// =============================================================================

#include <vector>

#include "common/status.hpp"
#include "common/timezone.hpp"
#include "common/value.hpp"

namespace rocksql {

struct BoundExpr;

// Evaluates a single constant (or parameter-bound) `BoundExpr` against a
// zero-column single-row dummy chunk.
using ConstEvalFn = Result<Value> (*)(const BoundExpr& expr,
                                      const std::vector<Value>* params,
                                      const TimeZoneSpec* tz);

// Installs or replaces the process-wide default constant evaluator callback
// (thread-safe via atomic release store).
void SetDefaultConstEvalFn(ConstEvalFn fn) noexcept;

// Returns the currently installed process-wide default constant evaluator
// callback, or `nullptr` if none has been registered yet (atomic acquire load).
[[nodiscard]] ConstEvalFn DefaultConstEvalFn() noexcept;

}  // namespace rocksql
