// =============================================================================
// execution/functions/builtin_kernels.cpp — One-Time Execution Kernel Bootstrap
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <memory>
#include <mutex>
#include <vector>

#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "function/function_registry.hpp"
#include "planner/const_eval.hpp"
#include "planner/physical_expr.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/vector.hpp"

namespace rocksql::execution {

namespace {

// Bridges `optimizer/constant_folding.cpp` to `ExpressionExecutor::Evaluate`
// via `rocksql_physical_plan` without any `optimizer -> execution` or
// `execution -> optimizer` edge.
Result<Value> ExpressionExecutorConstEval(const PhysicalExpr& expr,
                                          const std::vector<Value>* params,
                                          const TimeZoneSpec* tz) {
  DataChunk one_row;
  one_row.Initialize(std::vector<LogicalType>{}, 1);
  one_row.SetCardinality(1);

  Vector out(expr.return_type, 1);
  ExecContext ctx;
  ctx.config.params = params;
  if (tz != nullptr) {
    ctx.config.timezone = std::make_shared<TimeZoneSpec>(*tz);
  }

  Status st = ExpressionExecutor::Evaluate(expr, one_row, &out, &ctx);
  if (!st.ok()) {
    return st;
  }
  return out.GetValue(0);
}

}  // namespace

void EnsureBuiltinFunctionKernelsRegistered() {
  static std::once_flag kKernelsOnce;
  std::call_once(kKernelsOnce, []() {
    FunctionRegistry& reg = FunctionRegistry::MutableInstance();

    exec_function_detail::AttachMathKernels(reg);
    exec_function_detail::AttachStringKernels(reg);
    exec_function_detail::AttachDateTimeKernels(reg);
    exec_function_detail::AttachJsonbKernels(reg);
    exec_function_detail::AttachArrayKernels(reg);
    exec_function_detail::AttachPgCatalogKernels(reg);
    exec_function_detail::AttachSequenceKernels(reg);
    exec_function_detail::AttachAggregateKernels(reg);
    exec_function_detail::AttachTableKernels(reg);

    // Abort immediately if any registered metadata entry lacks a kernel.
    // Reads strictly metadata + kernel fields (disjoint from `.bind`).
    reg.VerifyAllKernelsAttached();

    // Publish the constant-folding evaluator via atomic release store only
    // after all scalar kernels are attached so folding never sees null `.eval`.
    SetDefaultConstEvalFn(&ExpressionExecutorConstEval);
  });
}

}  // namespace rocksql::execution
