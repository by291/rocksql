// =============================================================================
// function/function_registry.cpp — Central Scalar Function Registry Setup
// =============================================================================
//
// Populates `FunctionRegistry::Instance()` deterministically by calling each
// domain category registrar in order and enforcing always-active (release-safe)
// descriptor validation and atomic name/alias uniqueness on every registration.
// =============================================================================

#include "function/function_registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace rocksql {

const FunctionRegistry& FunctionRegistry::Instance() {
  static const std::unique_ptr<FunctionRegistry> kInstance = []() {
    auto reg = std::make_unique<FunctionRegistry>();

    // Explicitly register each domain module in deterministic order so adding
    // a new built-in function never relies on fragile cross-TU static
    // constructors.
    function_detail::RegisterMathFunctions(*reg);
    function_detail::RegisterStringFunctions(*reg);
    function_detail::RegisterArrayFunctions(*reg);
    function_detail::RegisterPgCatalogFunctions(*reg);
    return reg;
  }();
  return *kInstance;
}

Status FunctionRegistry::TryRegisterScalar(ScalarFunction fn) {
  // Phase 1: Validate all descriptor invariants and uniqueness BEFORE mutating
  // `scalar_by_name_` or `scalars_` so failures are strictly atomic in all
  // build modes (including `-DNDEBUG` / `RelWithDebInfo`).
  if (fn.name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScalarFunction::name must not be empty");
  }
  if (fn.explain_name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScalarFunction::explain_name must not be empty for '" +
                             std::string(fn.name) + "'");
  }
  if (fn.min_args > fn.max_args) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScalarFunction arity range invalid for '" +
                             std::string(fn.name) + "'");
  }
  if (fn.bind == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScalarFunction::bind must not be null for '" +
                             std::string(fn.name) + "'");
  }
  if (fn.eval == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScalarFunction::eval must not be null for '" +
                             std::string(fn.name) + "'");
  }

  if (scalar_by_name_.find(fn.name) != scalar_by_name_.end()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Duplicate scalar function name '" +
                             std::string(fn.name) + "'");
  }

  std::unordered_set<std::string_view> pending_names;
  pending_names.insert(fn.name);

  for (std::string_view alias : fn.aliases) {
    if (alias.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ScalarFunction alias must not be empty for '" +
                               std::string(fn.name) + "'");
    }
    if (!pending_names.insert(alias).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Duplicate alias '" + std::string(alias) +
                               "' within scalar function '" +
                               std::string(fn.name) + "'");
    }
    if (scalar_by_name_.find(alias) != scalar_by_name_.end()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Scalar function alias '" + std::string(alias) +
                               "' collides with existing function");
    }
  }

  // Phase 2: Commit ownership and index canonical name + all aliases.
  auto owned = std::make_unique<ScalarFunction>(std::move(fn));
  const ScalarFunction* ptr = owned.get();

  scalar_by_name_.emplace(ptr->name, ptr);
  for (std::string_view alias : ptr->aliases) {
    scalar_by_name_.emplace(alias, ptr);
  }
  scalars_.push_back(std::move(owned));
  return Status::Ok();
}

void FunctionRegistry::RegisterScalar(ScalarFunction fn) {
  Status st = TryRegisterScalar(std::move(fn));
  if (!st.ok()) {
    std::fprintf(stderr, "Fatal FunctionRegistry error: %s\n",
                 st.message().c_str());
    std::abort();
  }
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
