#pragma once

// =============================================================================
// binder/functions/builtin_binders.hpp — Built-In Function Binder Bootstrap
// =============================================================================
//
// Attaches all built-in scalar, aggregate, and table-valued function `.bind`
// callbacks to `FunctionRegistry::MutableInstance()` exactly once under a
// thread-safe `std::call_once` barrier.
// =============================================================================

namespace rocksql {

class FunctionRegistry;

namespace binder {

// Idempotent, thread-safe entry point invoked at every public `Binder::Bind*`
// entry point (and test bootstrap) to guarantee every built-in function
// descriptor has its `.bind` callback attached before binding begins.
void EnsureBuiltinFunctionBindersRegistered();

}  // namespace binder

namespace binder_function_detail {

void AttachMathBinders(FunctionRegistry& registry);
void AttachStringBinders(FunctionRegistry& registry);
void AttachDateTimeBinders(FunctionRegistry& registry);
void AttachJsonbBinders(FunctionRegistry& registry);
void AttachArrayBinders(FunctionRegistry& registry);
void AttachPgCatalogBinders(FunctionRegistry& registry);
void AttachSequenceBinders(FunctionRegistry& registry);
void AttachAggregateBinders(FunctionRegistry& registry);
void AttachTableBinders(FunctionRegistry& registry);

}  // namespace binder_function_detail

}  // namespace rocksql
