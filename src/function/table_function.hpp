#pragma once

// =============================================================================
// function/table_function.hpp — Self-Contained Table-Valued Function Contract
// =============================================================================
//
// Defines the metadata, bind-data/state base classes, and streaming execution
// callbacks (`TableFunction`) describing every built-in SQL table-valued
// function in RockSQL (`FROM fn(args...) [AS alias[(c1, c2, ...)]]`).
//
// Architecture:
//   - `BoundTableFuncRef`, `LogicalTableFunc`, and `PhysicalTableFuncNode`
//     store a non-owning `const TableFunction*` into `FunctionRegistry`,
//     eliminating hardcoded `"generate_series"` checks across Parser, Binder,
//     Planner, Explain, and `PhysicalTableFuncSource`.
//   - Multi-column output schemas (`std::vector<TableFuncColumn>`) are first-
//     class from day one so future table functions (`unnest`, `pg_stat_*`,
//     etc.) plug in with zero core engine changes.
// =============================================================================

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"

namespace rocksql {

namespace ast {
struct TableFuncExpr;
}  // namespace ast

namespace binder_detail {
struct BindContext;
}  // namespace binder_detail

enum class SourceResult;
struct BoundExpr;
struct ExecContext;
struct TableFunction;
class DataChunk;
class Value;

// -----------------------------------------------------------------------------
// Function-Specific Bind Metadata & Per-Scan Streaming State
// -----------------------------------------------------------------------------

// Optional immutable function-specific metadata produced during `bind` and
// threaded cleanly from `BoundTableFuncRef` -> `LogicalTableFunc` ->
// `PhysicalTableFuncNode` -> `PhysicalTableFuncSource::GetData()`.
struct TableFuncBindData {
  virtual ~TableFuncBindData() = default;
};

// Polymorphic per-scan streaming cursor allocated by `TableFunction::init` and
// advanced batch-by-batch by `TableFunction::scan`.
struct TableFuncState {
  virtual ~TableFuncState() = default;
};

// Single output column produced by a bound table-valued function.
struct TableFuncColumn {
  std::string name;
  LogicalType type;

  bool operator==(const TableFuncColumn&) const = default;
};

// Result returned by `TableFunction::bind`: coerced argument expressions,
// resolved output column definitions, and optional immutable `bind_data`.
struct TableFuncBindResult {
  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  std::vector<TableFuncColumn> columns;
  std::shared_ptr<const TableFuncBindData> bind_data;
};

// -----------------------------------------------------------------------------
// Bind, Init & Batch-Scan Callback Signatures
// -----------------------------------------------------------------------------

// Validates and binds argument expressions in `tf.args`, resolves the output
// column schema, and optionally attaches immutable `bind_data`.
using TableFuncBindFn = Result<TableFuncBindResult> (*)(
    const TableFunction& self, const ast::TableFuncExpr& tf,
    const binder_detail::BindContext& ctx);

// Initializes a streaming `TableFuncState` from once-evaluated argument values.
// Must return a non-null `TableFuncState` whenever `Status::Ok()` is returned;
// returning an error status latches failure inside `PhysicalTableFuncSource` so
// `scan` is never invoked.
using TableFuncInitFn = Result<std::unique_ptr<TableFuncState>> (*)(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& output_types, const ExecContext* ctx);

// Populates the next batch (up to `kStandardVectorSize` rows) into `chunk`,
// returning `SourceResult::HAVE_MORE_OUTPUT` when `chunk->size() > 0` or
// `SourceResult::FINISHED` once exhausted.
using TableFuncScanFn = Result<SourceResult> (*)(TableFuncState* state,
                                                 DataChunk* chunk);

// -----------------------------------------------------------------------------
// Table-Valued Function Descriptor
// -----------------------------------------------------------------------------

// Immutable descriptor pairing a built-in table-valued function's identity,
// aliases, arity bounds, binder callback, and streaming execution callbacks.
//
// Lifetime requirement: `name` and every entry in `aliases` are non-owning
// `std::string_view`s and must refer to static / process-lifetime lowercase
// ASCII strings.
struct TableFunction {
  // Canonical lowercase SQL name registered in `FunctionRegistry`
  // (e.g. "generate_series").
  std::string_view name;

  // Additional lowercase SQL aliases resolving to this exact descriptor.
  std::vector<std::string_view> aliases;

  // Inclusive allowed argument count bounds.
  size_t min_args = 0;
  size_t max_args = 0;

  // Non-null bind, init, and batch-scan callbacks.
  TableFuncBindFn bind = nullptr;
  TableFuncInitFn init = nullptr;
  TableFuncScanFn scan = nullptr;
};

}  // namespace rocksql
