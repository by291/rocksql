// =============================================================================
// function/function_registry.cpp — Central Scalar Function Registry Setup
// =============================================================================
//
// Populates `FunctionRegistry::Instance()` deterministically by calling each
// domain category registrar in order and validating descriptor invariants on
// every registration.
// =============================================================================

#include "function/function_registry.hpp"

#include <cassert>
#include <memory>
#include <string_view>
#include <utility>

namespace rocksql {

const FunctionRegistry& FunctionRegistry::Instance() {
  static const FunctionRegistry kInstance;
  return kInstance;
}

FunctionRegistry::FunctionRegistry() {
  // Explicitly register each domain module in deterministic order so adding a
  // new built-in function never relies on fragile cross-TU static constructors.
  function_detail::RegisterMathFunctions(*this);
  function_detail::RegisterStringFunctions(*this);
  function_detail::RegisterArrayFunctions(*this);
  function_detail::RegisterPgCatalogFunctions(*this);
}

void FunctionRegistry::RegisterScalar(ScalarFunction fn) {
  assert(!fn.name.empty() && "ScalarFunction::name must not be empty");
  assert(!fn.explain_name.empty() &&
         "ScalarFunction::explain_name must not be empty");
  assert(fn.min_args <= fn.max_args &&
         "ScalarFunction arity range [min_args, max_args] must be valid");
  assert(fn.bind != nullptr && "ScalarFunction::bind must not be null");
  assert(fn.eval != nullptr && "ScalarFunction::eval must not be null");

  auto owned = std::make_unique<ScalarFunction>(std::move(fn));
  const ScalarFunction* ptr = owned.get();

  // Index canonical lowercase name first, then every declared SQL alias.
  const auto [it, inserted] = scalar_by_name_.emplace(ptr->name, ptr);
  assert(inserted && "Duplicate canonical scalar function name registered");
  (void)it;
  (void)inserted;

  for (std::string_view alias : ptr->aliases) {
    assert(!alias.empty() && "ScalarFunction alias must not be empty");
    const auto [alias_it, alias_inserted] = scalar_by_name_.emplace(alias, ptr);
    assert(alias_inserted && "Duplicate scalar function alias registered");
    (void)alias_it;
    (void)alias_inserted;
  }

  scalars_.push_back(std::move(owned));
}

const ScalarFunction* FunctionRegistry::LookupScalar(
    std::string_view name) const noexcept {
  const auto it = scalar_by_name_.find(name);
  if (it == scalar_by_name_.end()) {
    return nullptr;
  }
  return it->second;
}

}  // namespace rocksql
