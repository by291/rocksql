// =============================================================================
// function/function_registry.cpp — Central Built-In Function Registry Setup
// =============================================================================
//
// Populates `FunctionRegistry::Instance()` deterministically by calling each
// domain category registrar in order and enforcing always-active (release-safe)
// descriptor validation and atomic name/alias uniqueness across Scalar,
// Aggregate, and Table-Valued functions.
// =============================================================================

#include "function/function_registry.hpp"

#include <spdlog/spdlog.h>

#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace rocksql {
namespace {

bool IsPowerOfTwo(size_t n) noexcept { return n > 0 && (n & (n - 1)) == 0; }

[[noreturn]] void AbortOnRegistryError(const Status& st) {
  spdlog::error("function_registry_fatal msg=\"{}\"", st.message());
  if (auto logger = spdlog::default_logger()) {
    logger->flush();
  }
  std::abort();
}

}  // namespace

const FunctionRegistry& FunctionRegistry::Instance() {
  static const std::unique_ptr<FunctionRegistry> kInstance = []() {
    auto reg = std::make_unique<FunctionRegistry>();

    // Explicitly register each domain module in deterministic order so adding
    // a new built-in function never relies on fragile cross-TU static
    // constructors.
    function_detail::RegisterMathFunctions(*reg);
    function_detail::RegisterStringFunctions(*reg);
    function_detail::RegisterDateTimeFunctions(*reg);
    function_detail::RegisterJsonbFunctions(*reg);
    function_detail::RegisterArrayFunctions(*reg);
    function_detail::RegisterPgCatalogFunctions(*reg);
    function_detail::RegisterSequenceFunctions(*reg);
    function_detail::RegisterAggregateFunctions(*reg);
    function_detail::RegisterTableFunctions(*reg);
    return reg;
  }();
  return *kInstance;
}

// -----------------------------------------------------------------------------
// Scalar Function Registration & Lookup
// -----------------------------------------------------------------------------

Status FunctionRegistry::TryRegisterScalar(ScalarFunction fn) {
  // Phase 1: Validate all descriptor invariants and cross-category expression
  // uniqueness (`scalar_by_name_` U `aggregate_by_name_`) BEFORE mutating any
  // container so failures are strictly atomic in all build modes.
  if (fn.name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScalarFunction::name must not be empty");
  }
  if (fn.explain_name.empty()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ScalarFunction::explain_name must not be empty for '{}'", fn.name);
  }
  if (fn.min_args > fn.max_args) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ScalarFunction arity range invalid for '{}'",
                          fn.name);
  }
  if (fn.bind == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ScalarFunction::bind must not be null for '{}'",
                          fn.name);
  }
  if (fn.eval == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ScalarFunction::eval must not be null for '{}'",
                          fn.name);
  }

  if (scalar_by_name_.contains(fn.name)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Duplicate scalar function name '{}'", fn.name);
  }
  if (aggregate_by_name_.contains(fn.name)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "Scalar function name '{}' collides with existing aggregate function",
        fn.name);
  }

  std::unordered_set<std::string_view> pending_names;
  pending_names.insert(fn.name);

  for (std::string_view alias : fn.aliases) {
    if (alias.empty()) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "ScalarFunction alias must not be empty for '{}'",
                            fn.name);
    }
    if (!pending_names.insert(alias).second) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Duplicate alias '{}' within scalar function '{}'", alias, fn.name);
    }
    if (scalar_by_name_.contains(alias) || aggregate_by_name_.contains(alias)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Scalar function alias '{}' collides with existing function", alias);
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
  if (Status st = TryRegisterScalar(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

const ScalarFunction* FunctionRegistry::LookupScalar(
    std::string_view name) const noexcept {
  const auto it = scalar_by_name_.find(name);
  return (it == scalar_by_name_.end()) ? nullptr : it->second;
}

// -----------------------------------------------------------------------------
// Aggregate Function Registration & Lookup
// -----------------------------------------------------------------------------

Status FunctionRegistry::TryRegisterAggregate(AggregateFunction fn) {
  // Phase 1: Validate all descriptor invariants, state layout, lifecycle
  // callbacks, and cross-category uniqueness atomically before mutation.
  if (fn.name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AggregateFunction::name must not be empty");
  }
  if (fn.explain_name.empty()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AggregateFunction::explain_name must not be empty for '{}'", fn.name);
  }
  if (fn.min_args > fn.max_args) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AggregateFunction arity range invalid for '{}'",
                          fn.name);
  }
  if (fn.state_size == 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AggregateFunction::state_size must be > 0 for '{}'", fn.name);
  }
  if (!IsPowerOfTwo(fn.state_align)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AggregateFunction::state_align must be a power of two for '{}'",
        fn.name);
  }
  if (fn.bind == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AggregateFunction::bind must not be null for '{}'",
                          fn.name);
  }
  if (fn.init == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AggregateFunction::init must not be null for '{}'",
                          fn.name);
  }
  if (fn.update == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AggregateFunction::update must not be null for '{}'",
                          fn.name);
  }
  if (fn.combine == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AggregateFunction::combine must not be null for '{}'", fn.name);
  }
  if (fn.finalize == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AggregateFunction::finalize must not be null for '{}'", fn.name);
  }

  if (aggregate_by_name_.contains(fn.name)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Duplicate aggregate function name '{}'", fn.name);
  }
  if (scalar_by_name_.contains(fn.name)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "Aggregate function name '{}' collides with existing scalar function",
        fn.name);
  }

  std::unordered_set<std::string_view> pending_names;
  pending_names.insert(fn.name);

  for (std::string_view alias : fn.aliases) {
    if (alias.empty()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "AggregateFunction alias must not be empty for '{}'", fn.name);
    }
    if (!pending_names.insert(alias).second) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Duplicate alias '{}' within aggregate function '{}'", alias,
          fn.name);
    }
    if (aggregate_by_name_.contains(alias) || scalar_by_name_.contains(alias)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Aggregate function alias '{}' collides with existing function",
          alias);
    }
  }

  // Phase 2: Commit ownership and index canonical name + all aliases.
  auto owned = std::make_unique<AggregateFunction>(std::move(fn));
  const AggregateFunction* ptr = owned.get();

  aggregate_by_name_.emplace(ptr->name, ptr);
  for (std::string_view alias : ptr->aliases) {
    aggregate_by_name_.emplace(alias, ptr);
  }
  aggregates_.push_back(std::move(owned));
  return Status::Ok();
}

void FunctionRegistry::RegisterAggregate(AggregateFunction fn) {
  if (Status st = TryRegisterAggregate(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

const AggregateFunction* FunctionRegistry::LookupAggregate(
    std::string_view name) const noexcept {
  const auto it = aggregate_by_name_.find(name);
  return (it == aggregate_by_name_.end()) ? nullptr : it->second;
}

// -----------------------------------------------------------------------------
// Table-Valued Function Registration & Lookup
// -----------------------------------------------------------------------------

Status FunctionRegistry::TryRegisterTable(TableFunction fn) {
  // Phase 1: Validate descriptor invariants and name/alias uniqueness before
  // mutating `table_by_name_` or `tables_`.
  if (fn.name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TableFunction::name must not be empty");
  }
  if (fn.min_args > fn.max_args) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "TableFunction arity range invalid for '{}'",
                          fn.name);
  }
  if (fn.bind == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "TableFunction::bind must not be null for '{}'",
                          fn.name);
  }
  if (fn.init == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "TableFunction::init must not be null for '{}'",
                          fn.name);
  }
  if (fn.scan == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "TableFunction::scan must not be null for '{}'",
                          fn.name);
  }

  if (table_by_name_.contains(fn.name)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Duplicate table function name '{}'", fn.name);
  }

  std::unordered_set<std::string_view> pending_names;
  pending_names.insert(fn.name);

  for (std::string_view alias : fn.aliases) {
    if (alias.empty()) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "TableFunction alias must not be empty for '{}'",
                            fn.name);
    }
    if (!pending_names.insert(alias).second) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Duplicate alias '{}' within table function '{}'", alias, fn.name);
    }
    if (table_by_name_.contains(alias)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Table function alias '{}' collides with existing table function",
          alias);
    }
  }

  // Phase 2: Commit ownership and index canonical name + all aliases.
  auto owned = std::make_unique<TableFunction>(std::move(fn));
  const TableFunction* ptr = owned.get();

  table_by_name_.emplace(ptr->name, ptr);
  for (std::string_view alias : ptr->aliases) {
    table_by_name_.emplace(alias, ptr);
  }
  tables_.push_back(std::move(owned));
  return Status::Ok();
}

void FunctionRegistry::RegisterTable(TableFunction fn) {
  if (Status st = TryRegisterTable(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

const TableFunction* FunctionRegistry::LookupTable(
    std::string_view name) const noexcept {
  const auto it = table_by_name_.find(name);
  return (it == table_by_name_.end()) ? nullptr : it->second;
}

}  // namespace rocksql
