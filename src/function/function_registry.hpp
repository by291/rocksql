#pragma once

// =============================================================================
// function/function_registry.hpp — Central Built-In Scalar Function Registry
// =============================================================================
//
// Owns the immutable process-wide registry of built-in SQL scalar functions.
//
// Design:
//   - Functions are stored via `std::unique_ptr<ScalarFunction>` so every
//     returned `const ScalarFunction*` remains pointer-stable for the entire
//     process lifetime and can be stored directly inside `BoundScalarFuncExpr`.
//   - Category modules register explicitly inside `FunctionRegistry`'s private
//     constructor (no cross-TU static initialization order hazards).
// =============================================================================

#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "function/scalar_function.hpp"

namespace rocksql {

class FunctionRegistry {
 public:
  // Returns the process-wide singleton registry populated once on first access
  // (thread-safe under C++11/20 static local initialization guarantees).
  [[nodiscard]] static const FunctionRegistry& Instance();

  FunctionRegistry(const FunctionRegistry&) = delete;
  FunctionRegistry& operator=(const FunctionRegistry&) = delete;
  FunctionRegistry(FunctionRegistry&&) = delete;
  FunctionRegistry& operator=(FunctionRegistry&&) = delete;

  // Registers a built-in scalar function under its canonical `name` and every
  // entry in `aliases`. Asserts all descriptor invariants and uniqueness.
  void RegisterScalar(ScalarFunction fn);

  // Looks up a scalar function by canonical lowercase name or alias. Returns
  // `nullptr` if no scalar function is registered under `name`.
  [[nodiscard]] const ScalarFunction* LookupScalar(
      std::string_view name) const noexcept;

  // Returns all registered canonical scalar function descriptors in
  // deterministic registration order (primarily for unit tests and tooling).
  [[nodiscard]] const std::vector<std::unique_ptr<ScalarFunction>>& AllScalars()
      const noexcept {
    return scalars_;
  }

 private:
  FunctionRegistry();

  std::vector<std::unique_ptr<ScalarFunction>> scalars_;
  std::unordered_map<std::string_view, const ScalarFunction*> scalar_by_name_;
};

// -----------------------------------------------------------------------------
// Category Registrars (Called Explicitly by `FunctionRegistry` Constructor)
// -----------------------------------------------------------------------------

namespace function_detail {

void RegisterMathFunctions(FunctionRegistry& registry);
void RegisterStringFunctions(FunctionRegistry& registry);
void RegisterArrayFunctions(FunctionRegistry& registry);
void RegisterPgCatalogFunctions(FunctionRegistry& registry);

}  // namespace function_detail

}  // namespace rocksql
