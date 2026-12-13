// =============================================================================
// execution/functions/builtin_kernels.cpp — One-Time Execution Kernel Bootstrap
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <mutex>

#include "execution/expression_executor.hpp"
#include "function/function_registry.hpp"

namespace rocksql::execution {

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
    EnsureConstEvalRegistered();
  });
}

}  // namespace rocksql::execution
