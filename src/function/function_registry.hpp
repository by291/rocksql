#pragma once

// =============================================================================
// function/function_registry.hpp — Central Built-In SQL Function Registry
// =============================================================================
//
// Owns the immutable process-wide registry of built-in SQL functions across
// three symmetric categories:
//   - Scalar functions (`ScalarFunction`)
//   - Aggregate functions (`AggregateFunction`)
//   - Table-valued functions (`TableFunction`)
//
// Single-Shot Immutable Initialization:
//   - `FunctionRegistry::Instance()` constructs and populates every built-in
//     category (`src/function/builtins/*.cpp`) exactly once under C++20
//     thread-safe static initialization.
//   - Every descriptor is validated atomically (requiring non-null `resolve`
//     and non-null execution callbacks) BEFORE `Instance()` returns, so all
//     returned `const T*` pointers and lookup tables are 100% immutable and
//     lock-free for the lifetime of the process — no separate binder or kernel
//     bootstrap calls are required.
// =============================================================================

#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/base/status.hpp"
#include "function/aggregate_function.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"

namespace rocksql {

class FunctionRegistry {
 public:
  // Constructs an empty registry (used internally by `Instance()` and by unit
  // tests verifying registration validation invariants in isolation).
  FunctionRegistry() = default;

  // Returns the immutable process-wide singleton registry with every built-in
  // scalar, aggregate, and table-valued function fully registered and validated
  // on first access (thread-safe under C++20 static initialization).
  [[nodiscard]] static const FunctionRegistry& Instance();

  FunctionRegistry(const FunctionRegistry&) = delete;
  FunctionRegistry& operator=(const FunctionRegistry&) = delete;
  FunctionRegistry(FunctionRegistry&&) = delete;
  FunctionRegistry& operator=(FunctionRegistry&&) = delete;

  // ---------------------------------------------------------------------------
  // Scalar Functions
  // ---------------------------------------------------------------------------

  // Validates all descriptor invariants (including non-null `resolve` and
  // `eval`) and name/alias uniqueness across both scalar and aggregate
  // namespaces before mutating the registry. Runs in every build mode
  // (including `-DNDEBUG`). On error, leaves the registry untouched.
  [[nodiscard]] Status TryRegisterScalar(ScalarFunction fn);

  // Registers a scalar function via `TryRegisterScalar`, aborting on invariant
  // violation.
  void RegisterScalar(ScalarFunction fn);

  // Looks up a scalar function by canonical lowercase name or alias. Returns
  // `nullptr` if no scalar function is registered under `name`.
  [[nodiscard]] const ScalarFunction* LookupScalar(
      std::string_view name) const noexcept;

  // Returns all registered canonical scalar function descriptors in
  // deterministic registration order.
  [[nodiscard]] const std::vector<std::unique_ptr<ScalarFunction>>& AllScalars()
      const noexcept {
    return scalars_;
  }

  // ---------------------------------------------------------------------------
  // Aggregate Functions
  // ---------------------------------------------------------------------------

  // Validates all descriptor invariants (`state_size > 0`, power-of-two
  // `state_align`, non-null `resolve` and lifecycle callbacks) and name/alias
  // uniqueness across both aggregate and scalar namespaces before mutating the
  // registry.
  [[nodiscard]] Status TryRegisterAggregate(AggregateFunction fn);

  // Registers an aggregate function via `TryRegisterAggregate`, aborting on
  // invariant violation.
  void RegisterAggregate(AggregateFunction fn);

  // Looks up an aggregate function by canonical lowercase name or alias.
  // Returns `nullptr` if no aggregate function is registered under `name`.
  [[nodiscard]] const AggregateFunction* LookupAggregate(
      std::string_view name) const noexcept;

  // Returns all registered canonical aggregate function descriptors in
  // deterministic registration order.
  [[nodiscard]] const std::vector<std::unique_ptr<AggregateFunction>>&
  AllAggregates() const noexcept {
    return aggregates_;
  }

  // ---------------------------------------------------------------------------
  // Table-Valued Functions
  // ---------------------------------------------------------------------------

  // Validates all descriptor invariants (`resolve`/`init`/`scan` non-null,
  // `min_args <= max_args`) and table-function name/alias uniqueness before
  // mutating the registry.
  [[nodiscard]] Status TryRegisterTable(TableFunction fn);

  // Registers a table-valued function via `TryRegisterTable`, aborting on
  // invariant violation.
  void RegisterTable(TableFunction fn);

  // Looks up a table-valued function by canonical lowercase name or alias.
  // Returns `nullptr` if no table function is registered under `name`.
  [[nodiscard]] const TableFunction* LookupTable(
      std::string_view name) const noexcept;

  // Returns all registered canonical table-valued function descriptors in
  // deterministic registration order.
  [[nodiscard]] const std::vector<std::unique_ptr<TableFunction>>& AllTables()
      const noexcept {
    return tables_;
  }

 private:
  std::vector<std::unique_ptr<ScalarFunction>> scalars_;
  std::unordered_map<std::string_view, ScalarFunction*> scalar_by_name_;

  std::vector<std::unique_ptr<AggregateFunction>> aggregates_;
  std::unordered_map<std::string_view, AggregateFunction*> aggregate_by_name_;

  std::vector<std::unique_ptr<TableFunction>> tables_;
  std::unordered_map<std::string_view, TableFunction*> table_by_name_;
};

}  // namespace rocksql
