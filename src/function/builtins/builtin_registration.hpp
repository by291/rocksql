#pragma once

// =============================================================================
// function/builtins/builtin_registration.hpp — Built-In Category Registrars
// =============================================================================
//
// Private header invoked strictly by `src/function/function_registry.cpp`
// during single-shot `FunctionRegistry::Instance()` construction to register
// every self-contained built-in SQL function module (metadata + type
// resolution + vectorized evaluator).
// =============================================================================

namespace rocksql {

class FunctionRegistry;

namespace function_detail {

// Populated incrementally as built-in categories unify into `src/function/builtins/`.

}  // namespace function_detail
}  // namespace rocksql
