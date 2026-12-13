// =============================================================================
// binder/functions/builtin_binders.cpp — One-Time Built-In Binder Attachment
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <mutex>

#include "function/function_registry.hpp"

namespace rocksql::binder {

void EnsureBuiltinFunctionBindersRegistered() {
  static std::once_flag kBindersOnce;
  std::call_once(kBindersOnce, []() {
    FunctionRegistry& reg = FunctionRegistry::MutableInstance();
    reg.VerifyAllBindersAttached();
  });
}

}  // namespace rocksql::binder
