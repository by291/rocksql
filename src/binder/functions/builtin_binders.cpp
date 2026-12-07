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

    binder_function_detail::AttachMathBinders(reg);
    binder_function_detail::AttachStringBinders(reg);
    binder_function_detail::AttachDateTimeBinders(reg);
    binder_function_detail::AttachJsonbBinders(reg);
    binder_function_detail::AttachArrayBinders(reg);
    binder_function_detail::AttachPgCatalogBinders(reg);
    binder_function_detail::AttachSequenceBinders(reg);
    binder_function_detail::AttachAggregateBinders(reg);
    binder_function_detail::AttachTableBinders(reg);

    // Abort immediately if any registered metadata entry lacks a binder.
    // Reads strictly metadata + `.bind` (disjoint from execution kernel fields).
    reg.VerifyAllBindersAttached();
  });
}

}  // namespace rocksql::binder
