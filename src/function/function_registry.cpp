// =============================================================================
// function/function_registry.cpp — Central Built-In Function Registry Setup
// =============================================================================
//
// Populates `FunctionRegistry::Instance()` deterministically with pure built-in
// function metadata (names, aliases, arities, volatility, strictness, and
// internal flags) and implements always-active (release-safe) validation for
// both full registration and split binder/kernel attachment.
// =============================================================================

#include "function/function_registry.hpp"

#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "common/logging.hpp"
#include "function/builtins/builtin_registration.hpp"

namespace rocksql {
namespace {

bool IsPowerOfTwo(size_t n) noexcept { return n > 0 && (n & (n - 1)) == 0; }

[[noreturn]] void AbortOnRegistryError(const Status& st) {
  RSQL_LOG(OPS, CRITICAL, "function_registry_fatal", KV("msg", st.message()));
  std::abort();
}

}  // namespace

FunctionRegistry& FunctionRegistry::MutableInstance() {
  // Static local initialization in C++20 is guaranteed thread-safe and runs
  // exactly once. All descriptors and map entries are created before any caller
  // obtains a pointer, making lookup map topology immutable for the rest of the
  // process lifetime.
  static const std::unique_ptr<FunctionRegistry> kInstance = []() {
    auto reg = std::make_unique<FunctionRegistry>();
    function_detail::RegisterMathBuiltins(*reg);
    function_detail::RegisterStringBuiltins(*reg);
    function_detail::RegisterByteaUuidBuiltins(*reg);
    function_detail::RegisterDateTimeBuiltins(*reg);
    function_detail::RegisterDateTimeConstructBuiltins(*reg);
    function_detail::RegisterJsonbBuiltins(*reg);
    function_detail::RegisterPgCatalogBuiltins(*reg);
    function_detail::RegisterSequenceBuiltins(*reg);
    function_detail::RegisterStructBuiltins(*reg);
    function_detail::RegisterArrayOpsBuiltins(*reg);
    function_detail::RegisterArrayFuncsBuiltins(*reg);
    function_detail::RegisterTableBuiltins(*reg);
    function_detail::RegisterAggNumericBuiltins(*reg);
    function_detail::RegisterAggOrderedBuiltins(*reg);
    function_detail::RegisterAggCollectionBuiltins(*reg);
    return reg;
  }();
  return *kInstance;
}

const FunctionRegistry& FunctionRegistry::Instance() {
  return MutableInstance();
}

// -----------------------------------------------------------------------------
// Scalar Function Registration, Split Attachment & Lookup
// -----------------------------------------------------------------------------

Status FunctionRegistry::TryRegisterScalarImpl(ScalarFunction fn,
                                               bool require_callbacks) {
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
  if (require_callbacks && fn.bind == nullptr && fn.resolve == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ScalarFunction::resolve/bind must not both be null for '{}'", fn.name);
  }
  if (require_callbacks && fn.eval == nullptr) {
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
  ScalarFunction* ptr = owned.get();

  scalar_by_name_.emplace(ptr->name, ptr);
  for (std::string_view alias : ptr->aliases) {
    scalar_by_name_.emplace(alias, ptr);
  }
  scalars_.push_back(std::move(owned));
  return Status::Ok();
}

Status FunctionRegistry::TryRegisterScalar(ScalarFunction fn) {
  return TryRegisterScalarImpl(std::move(fn), /*require_callbacks=*/true);
}

void FunctionRegistry::RegisterScalar(ScalarFunction fn) {
  if (Status st = TryRegisterScalar(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryRegisterScalarMetadata(ScalarFunction fn) {
  return TryRegisterScalarImpl(std::move(fn), /*require_callbacks=*/false);
}

void FunctionRegistry::RegisterScalarMetadata(ScalarFunction fn) {
  if (Status st = TryRegisterScalarMetadata(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryAttachScalarBinder(std::string_view name,
                                               ScalarFuncBindFn bind) {
  if (bind == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AttachScalarBinder: bind must not be null for '{}'",
                          name);
  }

  const auto it = scalar_by_name_.find(name);
  if (it == scalar_by_name_.end() || it->second->name != name) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachScalarBinder: unknown canonical scalar function '{}'", name);
  }
  if (it->second->bind != nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachScalarBinder: binder already attached for '{}'", name);
  }

  it->second->bind = bind;
  return Status::Ok();
}

void FunctionRegistry::AttachScalarBinder(std::string_view name,
                                          ScalarFuncBindFn bind) {
  if (Status st = TryAttachScalarBinder(name, bind); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryAttachScalarKernel(std::string_view name,
                                               ScalarFuncEvalFn eval) {
  if (eval == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AttachScalarKernel: eval must not be null for '{}'",
                          name);
  }

  const auto it = scalar_by_name_.find(name);
  if (it == scalar_by_name_.end() || it->second->name != name) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachScalarKernel: unknown canonical scalar function '{}'", name);
  }
  if (it->second->eval != nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachScalarKernel: kernel already attached for '{}'", name);
  }

  it->second->eval = eval;
  return Status::Ok();
}

void FunctionRegistry::AttachScalarKernel(std::string_view name,
                                          ScalarFuncEvalFn eval) {
  if (Status st = TryAttachScalarKernel(name, eval); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

const ScalarFunction* FunctionRegistry::LookupScalar(
    std::string_view name) const noexcept {
  const auto it = scalar_by_name_.find(name);
  return (it == scalar_by_name_.end()) ? nullptr : it->second;
}

// -----------------------------------------------------------------------------
// Aggregate Function Registration, Split Attachment & Lookup
// -----------------------------------------------------------------------------

Status FunctionRegistry::TryRegisterAggregateImpl(AggregateFunction fn,
                                                  bool require_callbacks) {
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

  if (require_callbacks) {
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
    if (fn.bind == nullptr && fn.resolve == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "AggregateFunction::resolve/bind must not both be null for '{}'",
          fn.name);
    }
    if (fn.init == nullptr) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "AggregateFunction::init must not be null for '{}'",
                            fn.name);
    }
    if (fn.update == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "AggregateFunction::update must not be null for '{}'", fn.name);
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
  AggregateFunction* ptr = owned.get();

  aggregate_by_name_.emplace(ptr->name, ptr);
  for (std::string_view alias : ptr->aliases) {
    aggregate_by_name_.emplace(alias, ptr);
  }
  aggregates_.push_back(std::move(owned));
  return Status::Ok();
}

Status FunctionRegistry::TryRegisterAggregate(AggregateFunction fn) {
  return TryRegisterAggregateImpl(std::move(fn), /*require_callbacks=*/true);
}

void FunctionRegistry::RegisterAggregate(AggregateFunction fn) {
  if (Status st = TryRegisterAggregate(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryRegisterAggregateMetadata(AggregateFunction fn) {
  return TryRegisterAggregateImpl(std::move(fn), /*require_callbacks=*/false);
}

void FunctionRegistry::RegisterAggregateMetadata(AggregateFunction fn) {
  if (Status st = TryRegisterAggregateMetadata(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryAttachAggregateBinder(std::string_view name,
                                                  AggFuncBindFn bind) {
  if (bind == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateBinder: bind must not be null for '{}'", name);
  }

  const auto it = aggregate_by_name_.find(name);
  if (it == aggregate_by_name_.end() || it->second->name != name) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateBinder: unknown canonical aggregate function '{}'",
        name);
  }
  if (it->second->bind != nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateBinder: binder already attached for '{}'", name);
  }

  it->second->bind = bind;
  return Status::Ok();
}

void FunctionRegistry::AttachAggregateBinder(std::string_view name,
                                             AggFuncBindFn bind) {
  if (Status st = TryAttachAggregateBinder(name, bind); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryAttachAggregateKernel(
    std::string_view name, const AggregateKernelSpec& kernel) {
  if (kernel.state_size == 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateKernel: state_size must be > 0 for '{}'", name);
  }
  if (!IsPowerOfTwo(kernel.state_align)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateKernel: state_align must be a power of two for '{}'",
        name);
  }
  if (kernel.init == nullptr || kernel.update == nullptr ||
      kernel.combine == nullptr || kernel.finalize == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateKernel: required lifecycle callback is null for '{}'",
        name);
  }

  const auto it = aggregate_by_name_.find(name);
  if (it == aggregate_by_name_.end() || it->second->name != name) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateKernel: unknown canonical aggregate function '{}'",
        name);
  }
  if (it->second->init != nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachAggregateKernel: kernel already attached for '{}'", name);
  }

  // Mutate strictly the execution kernel fields — never `.bind` or metadata.
  AggregateFunction* dst = it->second;
  dst->state_size = kernel.state_size;
  dst->state_align = kernel.state_align;
  dst->init = kernel.init;
  dst->update = kernel.update;
  dst->combine = kernel.combine;
  dst->finalize = kernel.finalize;
  dst->destroy = kernel.destroy;
  dst->serialize = kernel.serialize;
  dst->deserialize = kernel.deserialize;
  dst->dynamic_bytes = kernel.dynamic_bytes;
  dst->dynamic_growth = kernel.dynamic_growth;
  dst->update_batch = kernel.update_batch;
  dst->combine_batch = kernel.combine_batch;
  return Status::Ok();
}

void FunctionRegistry::AttachAggregateKernel(
    std::string_view name, const AggregateKernelSpec& kernel) {
  if (Status st = TryAttachAggregateKernel(name, kernel); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

const AggregateFunction* FunctionRegistry::LookupAggregate(
    std::string_view name) const noexcept {
  const auto it = aggregate_by_name_.find(name);
  return (it == aggregate_by_name_.end()) ? nullptr : it->second;
}

// -----------------------------------------------------------------------------
// Table-Valued Function Registration, Split Attachment & Lookup
// -----------------------------------------------------------------------------

Status FunctionRegistry::TryRegisterTableImpl(TableFunction fn,
                                              bool require_callbacks) {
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

  if (require_callbacks) {
    if (fn.bind == nullptr && fn.resolve == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "TableFunction::resolve/bind must not both be null for '{}'",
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
  TableFunction* ptr = owned.get();

  table_by_name_.emplace(ptr->name, ptr);
  for (std::string_view alias : ptr->aliases) {
    table_by_name_.emplace(alias, ptr);
  }
  tables_.push_back(std::move(owned));
  return Status::Ok();
}

Status FunctionRegistry::TryRegisterTable(TableFunction fn) {
  return TryRegisterTableImpl(std::move(fn), /*require_callbacks=*/true);
}

void FunctionRegistry::RegisterTable(TableFunction fn) {
  if (Status st = TryRegisterTable(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryRegisterTableMetadata(TableFunction fn) {
  return TryRegisterTableImpl(std::move(fn), /*require_callbacks=*/false);
}

void FunctionRegistry::RegisterTableMetadata(TableFunction fn) {
  if (Status st = TryRegisterTableMetadata(std::move(fn)); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryAttachTableBinder(std::string_view name,
                                              TableFuncBindFn bind) {
  if (bind == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AttachTableBinder: bind must not be null for '{}'",
                          name);
  }

  const auto it = table_by_name_.find(name);
  if (it == table_by_name_.end() || it->second->name != name) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachTableBinder: unknown canonical table function '{}'", name);
  }
  if (it->second->bind != nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AttachTableBinder: binder already attached for '{}'",
                          name);
  }

  it->second->bind = bind;
  return Status::Ok();
}

void FunctionRegistry::AttachTableBinder(std::string_view name,
                                         TableFuncBindFn bind) {
  if (Status st = TryAttachTableBinder(name, bind); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

Status FunctionRegistry::TryAttachTableKernel(std::string_view name,
                                              TableFuncInitFn init,
                                              TableFuncScanFn scan) {
  if (init == nullptr || scan == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachTableKernel: init and scan must not be null for '{}'", name);
  }

  const auto it = table_by_name_.find(name);
  if (it == table_by_name_.end() || it->second->name != name) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "AttachTableKernel: unknown canonical table function '{}'", name);
  }
  if (it->second->init != nullptr || it->second->scan != nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "AttachTableKernel: kernel already attached for '{}'",
                          name);
  }

  // Mutate strictly `.init` and `.scan` — never `.bind` or metadata.
  it->second->init = init;
  it->second->scan = scan;
  return Status::Ok();
}

void FunctionRegistry::AttachTableKernel(std::string_view name,
                                         TableFuncInitFn init,
                                         TableFuncScanFn scan) {
  if (Status st = TryAttachTableKernel(name, init, scan); !st.ok()) {
    AbortOnRegistryError(st);
  }
}

const TableFunction* FunctionRegistry::LookupTable(
    std::string_view name) const noexcept {
  const auto it = table_by_name_.find(name);
  return (it == table_by_name_.end()) ? nullptr : it->second;
}

// -----------------------------------------------------------------------------
// Post-Attachment Completeness Verification (Disjoint Fields Only)
// -----------------------------------------------------------------------------

void FunctionRegistry::VerifyAllBindersAttached() const {
  for (const auto& fn : scalars_) {
    if (fn->bind == nullptr && fn->resolve == nullptr) {
      AbortOnRegistryError(Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Built-in scalar function '{}' is missing its binder/resolve callback",
          fn->name));
    }
  }
  for (const auto& fn : aggregates_) {
    if (fn->bind == nullptr && fn->resolve == nullptr) {
      AbortOnRegistryError(Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Built-in aggregate function '{}' is missing its binder/resolve callback",
          fn->name));
    }
  }
  for (const auto& fn : tables_) {
    if (fn->bind == nullptr && fn->resolve == nullptr) {
      AbortOnRegistryError(Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Built-in table function '{}' is missing its binder/resolve callback",
          fn->name));
    }
  }
}

void FunctionRegistry::VerifyAllKernelsAttached() const {
  for (const auto& fn : scalars_) {
    if (fn->eval == nullptr) {
      AbortOnRegistryError(Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Built-in scalar function '{}' is missing its execution kernel",
          fn->name));
    }
  }
  for (const auto& fn : aggregates_) {
    if (fn->state_size == 0 || !IsPowerOfTwo(fn->state_align) ||
        fn->init == nullptr || fn->update == nullptr ||
        fn->combine == nullptr || fn->finalize == nullptr) {
      AbortOnRegistryError(Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Built-in aggregate function '{}' is missing its execution kernel",
          fn->name));
    }
  }
  for (const auto& fn : tables_) {
    if (fn->init == nullptr || fn->scan == nullptr) {
      AbortOnRegistryError(Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Built-in table function '{}' is missing its execution kernel",
          fn->name));
    }
  }
}

}  // namespace rocksql
