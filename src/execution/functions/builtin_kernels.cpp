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
    reg.VerifyAllKernelsAttached();
    EnsureConstEvalRegistered();
  });
}

}  // namespace rocksql::execution
