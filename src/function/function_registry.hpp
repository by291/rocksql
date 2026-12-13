#pragma once

// =============================================================================
// function/function_registry.hpp — Central Built-In SQL Function Registry
// =============================================================================
//
// Owns the process-wide registry of built-in SQL functions across three
// symmetric categories:
//   - Scalar functions (`ScalarFunction`)
//   - Aggregate functions (`AggregateFunction`)
//   - Table-valued functions (`TableFunction`)
//
// Split-Registration Architecture & Concurrency Invariants:
//   1. Metadata (`rocksql_function`, `FunctionRegistry::Instance()`):
//      Populated once during `MutableInstance()` static initialization via
//      `RegisterBuiltinFunctionMetadata(*reg)`. All descriptor heap objects
//      (`std::unique_ptr<T>`) and all lookup map nodes (`*_by_name_`) are
//      allocated and frozen BEFORE `Instance()` returns, so every returned
//      `const T*` is pointer-stable for the process lifetime and map lookups
//      are 100% read-only thereafter.
//   2. Binder attachment (`rocksql_binder`, `EnsureBuiltinFunctionBindersRegistered`):
//      Mutates strictly `.bind` under `std::call_once` before any `Binder`
//      entry point reads `.bind`.
//   3. Kernel attachment (`rocksql_core`, `EnsureBuiltinFunctionKernelsRegistered`):
//      Mutates strictly execution kernel fields (`.eval` for scalars; state
//      layout & lifecycle callbacks for aggregates; `.init`/`.scan` for table
//      functions) under a separate `std::call_once` before any execution
//      operator reads them. Because binder and kernel fields are disjoint
//      non-bitfield struct members, concurrent binder/kernel attachment never
//      races under C++20 / ThreadSanitizer.
//   4. Strict full registration (`TryRegisterScalar`/`Aggregate`/`Table`) is
//      preserved for isolated unit tests verifying descriptor invariants.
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

  // Returns the process-wide singleton registry with built-in function metadata
  // populated once on first access (thread-safe under C++20 static init).
  [[nodiscard]] static const FunctionRegistry& Instance();

  // Returns the mutable singleton handle for one-time split attachment of
  // binder callbacks (`rocksql_binder`) and execution kernels (`rocksql_core`)
  // under their respective `std::call_once` barriers.
  [[nodiscard]] static FunctionRegistry& MutableInstance();

  FunctionRegistry(const FunctionRegistry&) = delete;
  FunctionRegistry& operator=(const FunctionRegistry&) = delete;
  FunctionRegistry(FunctionRegistry&&) = delete;
  FunctionRegistry& operator=(FunctionRegistry&&) = delete;

  // ---------------------------------------------------------------------------
  // Scalar Functions
  // ---------------------------------------------------------------------------

  // Validates all descriptor invariants (including non-null `bind` and `eval`)
  // and name/alias uniqueness across both scalar and aggregate namespaces
  // before mutating the registry. Runs in every build mode (including
  // `-DNDEBUG`). On error, leaves the registry untouched.
  [[nodiscard]] Status TryRegisterScalar(ScalarFunction fn);

  // Registers a full scalar function via `TryRegisterScalar`, aborting on
  // invariant violation.
  void RegisterScalar(ScalarFunction fn);

  // Registers metadata-only built-in scalar descriptors (allows null `bind` and
  // `eval`, which are attached later by `rocksql_binder` and `rocksql_core`).
  [[nodiscard]] Status TryRegisterScalarMetadata(ScalarFunction fn);
  void RegisterScalarMetadata(ScalarFunction fn);

  // Attaches strictly `ScalarFunction::bind` to an already-registered canonical
  // scalar descriptor. Rejects unknown names, null callbacks, or duplicate
  // attachments.
  [[nodiscard]] Status TryAttachScalarBinder(std::string_view name,
                                             ScalarFuncBindFn bind);
  void AttachScalarBinder(std::string_view name, ScalarFuncBindFn bind);

  // Attaches strictly `ScalarFunction::eval` to an already-registered canonical
  // scalar descriptor. Rejects unknown names, null callbacks, or duplicate
  // attachments.
  [[nodiscard]] Status TryAttachScalarKernel(std::string_view name,
                                             ScalarFuncEvalFn eval);
  void AttachScalarKernel(std::string_view name, ScalarFuncEvalFn eval);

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

  // Registers a full aggregate function via `TryRegisterAggregate`, aborting on
  // invariant violation.
  void RegisterAggregate(AggregateFunction fn);

  // Registers metadata-only built-in aggregate descriptors (allows null `bind`
  // and zero/null kernel fields, attached later by `rocksql_binder` and
  // `rocksql_core`).
  [[nodiscard]] Status TryRegisterAggregateMetadata(AggregateFunction fn);
  void RegisterAggregateMetadata(AggregateFunction fn);

  // Attaches strictly `AggregateFunction::bind` to a registered canonical
  // aggregate descriptor.
  [[nodiscard]] Status TryAttachAggregateBinder(std::string_view name,
                                                AggFuncBindFn bind);
  void AttachAggregateBinder(std::string_view name, AggFuncBindFn bind);

  // Attaches strictly execution kernel fields (`state_size`, `state_align`,
  // `init`/`update`/`combine`/`finalize`/`destroy`/`serialize`/`deserialize`/
  // `dynamic_bytes`/`update_batch`/`combine_batch`) to a registered canonical
  // aggregate descriptor.
  [[nodiscard]] Status TryAttachAggregateKernel(
      std::string_view name, const AggregateKernelSpec& kernel);
  void AttachAggregateKernel(std::string_view name,
                             const AggregateKernelSpec& kernel);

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

  // Registers a full table-valued function via `TryRegisterTable`, aborting on
  // invariant violation.
  void RegisterTable(TableFunction fn);

  // Registers metadata-only built-in table function descriptors.
  [[nodiscard]] Status TryRegisterTableMetadata(TableFunction fn);
  void RegisterTableMetadata(TableFunction fn);

  // Attaches strictly `TableFunction::bind` to a registered canonical table
  // function descriptor.
  [[nodiscard]] Status TryAttachTableBinder(std::string_view name,
                                            TableFuncBindFn bind);
  void AttachTableBinder(std::string_view name, TableFuncBindFn bind);

  // Attaches strictly `TableFunction::init` and `TableFunction::scan` to a
  // registered canonical table function descriptor.
  [[nodiscard]] Status TryAttachTableKernel(std::string_view name,
                                            TableFuncInitFn init,
                                            TableFuncScanFn scan);
  void AttachTableKernel(std::string_view name, TableFuncInitFn init,
                         TableFuncScanFn scan);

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

  // ---------------------------------------------------------------------------
  // Post-Attachment Completeness Verification (Disjoint Field Checks)
  // ---------------------------------------------------------------------------

  // Verifies every registered scalar, aggregate, and table function has a
  // non-null `.bind` callback (reads strictly metadata + `.bind`, never kernel
  // fields, so safe concurrently with kernel attachment). Aborts on omission.
  void VerifyAllBindersAttached() const;

  // Verifies every registered scalar, aggregate, and table function has valid
  // non-null execution kernel callbacks (reads strictly metadata + kernel
  // fields, never `.bind`, so safe concurrently with binder attachment). Aborts
  // on omission.
  void VerifyAllKernelsAttached() const;

 private:
  [[nodiscard]] Status TryRegisterScalarImpl(ScalarFunction fn,
                                             bool require_callbacks);
  [[nodiscard]] Status TryRegisterAggregateImpl(AggregateFunction fn,
                                                bool require_callbacks);
  [[nodiscard]] Status TryRegisterTableImpl(TableFunction fn,
                                            bool require_callbacks);

  std::vector<std::unique_ptr<ScalarFunction>> scalars_;
  std::unordered_map<std::string_view, ScalarFunction*> scalar_by_name_;

  std::vector<std::unique_ptr<AggregateFunction>> aggregates_;
  std::unordered_map<std::string_view, AggregateFunction*> aggregate_by_name_;

  std::vector<std::unique_ptr<TableFunction>> tables_;
  std::unordered_map<std::string_view, TableFunction*> table_by_name_;
};

// -----------------------------------------------------------------------------
// Built-In Pure Metadata Registrar (Called Once by `MutableInstance`)
// -----------------------------------------------------------------------------

namespace function_detail {

void RegisterBuiltinFunctionMetadata(FunctionRegistry& registry);

}  // namespace function_detail

}  // namespace rocksql
