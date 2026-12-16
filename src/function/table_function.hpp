#pragma once

// =============================================================================
// function/table_function.hpp — Self-Contained Table-Valued Function Contract
// =============================================================================
//
// Defines the metadata, bind-data/state base classes, AST-free schema resolver,
// and streaming execution callbacks (`TableFunction`) describing every built-in
// SQL table-valued function in RockSQL (`FROM fn(args...) [AS alias[(c1, ...)]]`).
//
// Architecture:
//   - `BoundTableFuncRef`, `LogicalTableFunc`, and `PhysicalTableFuncNode`
//     store a non-owning `const TableFunction*` into the immutable
//     `FunctionRegistry`, eliminating hardcoded table-function name checks
//     across Parser, Binder, Planner, Explain, and `PhysicalTableFuncSource`.
//   - Zero `parser/`, `binder/`, or `execution/` dependencies.
// =============================================================================

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_bind.hpp"

namespace rocksql {

struct FunctionContext;
struct TableFunction;
class DataChunk;
class Value;

// -----------------------------------------------------------------------------
// Function-Specific Bind Metadata & Per-Scan Streaming State
// -----------------------------------------------------------------------------

// Optional immutable function-specific metadata produced during `resolve` and
// threaded cleanly from `BoundTableFuncRef` -> `LogicalTableFunc` ->
// `PhysicalTableFuncNode` -> `PhysicalTableFuncSource::GetData()`.
struct TableFuncBindData {
  virtual ~TableFuncBindData() = default;
};

// Polymorphic per-scan streaming cursor allocated by `TableFunction::init` and
// advanced batch-by-batch by `TableFunction::scan`.
struct TableFuncState {
  virtual ~TableFuncState() = default;

  // Optional structured telemetry summary appended to `EXPLAIN (ANALYZE,
  // BUFFERS)` output by `PhysicalTableFuncSource` on EOF or early close.
  [[nodiscard]] virtual std::string FormatTelemetry() const { return {}; }
};

// Single output column produced by a bound table-valued function.
struct TableFuncColumn {
  std::string name;
  LogicalType type;

  bool operator==(const TableFuncColumn&) const = default;
};

// AST-free resolution output returned by `TableFunction::resolve`.
struct TableFuncResolveResult {
  std::vector<TableFuncColumn> columns;
  std::vector<BoundArgAction> arg_actions;
  std::shared_ptr<const TableFuncBindData> bind_data;
  std::vector<uint32_t> referenced_table_ids;
};

// -----------------------------------------------------------------------------
// Resolve, Init & Batch-Scan Callback Signatures
// -----------------------------------------------------------------------------

// AST-free table function signature & output-schema resolver invoked by
// `Binder`.
using TableFuncResolveFn = Result<TableFuncResolveResult> (*)(
    const TableFunction& self, const FunctionBindInput& input);

// Initializes a streaming `TableFuncState` from once-evaluated argument values.
// Must return a non-null `TableFuncState` whenever `Status::Ok()` is returned;
// returning an error status latches failure inside `PhysicalTableFuncSource` so
// `scan` is never invoked.
using TableFuncInitFn = Result<std::unique_ptr<TableFuncState>> (*)(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& output_types, const FunctionContext* ctx);

// Populates the next batch (up to `kStandardVectorSize` rows) into `chunk`,
// returning `true` when `chunk->size() > 0` (more output produced) or `false`
// once exhausted. Decoupled from `execution/operator_base.hpp`'s `SourceResult`.
using TableFuncScanFn = Result<bool> (*)(TableFuncState* state,
                                         DataChunk* chunk);

// -----------------------------------------------------------------------------
// Table-Valued Function Descriptor
// -----------------------------------------------------------------------------

// Immutable descriptor pairing a built-in table-valued function's identity,
// aliases, arity bounds, AST-free schema resolver, and streaming execution
// callbacks.
struct TableFunction {
  // Canonical lowercase SQL name registered in `FunctionRegistry`
  // (e.g. "generate_series").
  std::string_view name;

  // Additional lowercase SQL aliases resolving to this exact descriptor.
  std::vector<std::string_view> aliases;

  // Inclusive allowed argument count bounds.
  size_t min_args = 0;
  size_t max_args = 0;

  // Optional pre-bind argument hint callback and non-null AST-free schema
  // resolver.
  FuncArgHintFn arg_hint = nullptr;
  TableFuncResolveFn resolve = nullptr;

  // Non-null init and batch-scan callbacks.
  TableFuncInitFn init = nullptr;
  TableFuncScanFn scan = nullptr;

  // True iff this table function accepts a PostgreSQL `AS alias(c1 t1, ...)`
  // column definition list (`coldeflist`, e.g., `jsonb_to_record(set)`).
  bool accepts_coldeflist = false;
};

}  // namespace rocksql
