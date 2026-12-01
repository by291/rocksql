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
// Design:
//   - Descriptors are stored via `std::unique_ptr<T>` so every returned
//     `const T*` remains pointer-stable for the entire process lifetime and can
//     be stored directly inside Bound / Logical / Physical IR nodes.
//   - Scalar and Aggregate functions share the SQL expression call namespace
//     (`SELECT f(...)`), so `TryRegisterScalar` and `TryRegisterAggregate`
//     atomically reject any cross-category name or alias collision in every
//     build mode (including `-DNDEBUG`).
//   - Category modules register explicitly inside `FunctionRegistry::Instance`
//     (zero cross-TU static initialization order hazards).
// =============================================================================

#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/status.hpp"
#include "function/aggregate_function.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"

namespace rocksql {

class FunctionRegistry {
 public:
  // Constructs an empty registry (used internally by `Instance()` and by unit
  // tests verifying registration validation invariants in isolation).
  FunctionRegistry() = default;

  // Returns the process-wide singleton registry populated once on first access
  // (thread-safe under C++11/20 static local initialization guarantees).
  [[nodiscard]] static const FunctionRegistry& Instance();

  FunctionRegistry(const FunctionRegistry&) = delete;
  FunctionRegistry& operator=(const FunctionRegistry&) = delete;
  FunctionRegistry(FunctionRegistry&&) = delete;
  FunctionRegistry& operator=(FunctionRegistry&&) = delete;

  // ---------------------------------------------------------------------------
  // Scalar Functions
  // ---------------------------------------------------------------------------

  // Validates all descriptor invariants and name/alias uniqueness across both
  // scalar and aggregate namespaces before mutating the registry. Runs in every
  // build mode (including `-DNDEBUG`). On error, leaves the registry untouched.
  [[nodiscard]] Status TryRegisterScalar(ScalarFunction fn);

  // Registers a built-in scalar function via `TryRegisterScalar`, aborting
  // immediately with a diagnostic on stderr if any invariant is violated.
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
  // `state_align`, non-null lifecycle callbacks) and name/alias uniqueness
  // across both aggregate and scalar namespaces before mutating the registry.
  [[nodiscard]] Status TryRegisterAggregate(AggregateFunction fn);

  // Registers a built-in aggregate function via `TryRegisterAggregate`,
  // aborting immediately on stderr if any invariant is violated.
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

  // Validates all descriptor invariants (`bind`/`init`/`scan` non-null,
  // `min_args <= max_args`) and table-function name/alias uniqueness before
  // mutating the registry.
  [[nodiscard]] Status TryRegisterTable(TableFunction fn);

  // Registers a built-in table-valued function via `TryRegisterTable`, aborting
  // immediately on stderr if any invariant is violated.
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
  std::unordered_map<std::string_view, const ScalarFunction*> scalar_by_name_;

  std::vector<std::unique_ptr<AggregateFunction>> aggregates_;
  std::unordered_map<std::string_view, const AggregateFunction*>
      aggregate_by_name_;

  std::vector<std::unique_ptr<TableFunction>> tables_;
  std::unordered_map<std::string_view, const TableFunction*> table_by_name_;
};

// -----------------------------------------------------------------------------
// Category Registrars (Called Explicitly by `FunctionRegistry::Instance`)
// -----------------------------------------------------------------------------

namespace function_detail {

void RegisterMathFunctions(FunctionRegistry& registry);
void RegisterStringFunctions(FunctionRegistry& registry);
void RegisterDateTimeFunctions(FunctionRegistry& registry);
void RegisterJsonbFunctions(FunctionRegistry& registry);
void RegisterArrayFunctions(FunctionRegistry& registry);
void RegisterPgCatalogFunctions(FunctionRegistry& registry);
void RegisterSequenceFunctions(FunctionRegistry& registry);
void RegisterAggregateFunctions(FunctionRegistry& registry);
void RegisterTableFunctions(FunctionRegistry& registry);

}  // namespace function_detail

}  // namespace rocksql
