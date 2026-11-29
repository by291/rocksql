// =============================================================================
// function/table_functions.cpp — Built-In SQL Table-Valued Functions
// =============================================================================
//
// Implements and registers built-in SQL table-valued functions (`FROM fn(...)`)
// inside `FunctionRegistry`:
//   - `generate_series(start, stop[, step])`: streaming `INT4` / `INT8` integer
//     sequence generator supporting positive/negative steps, NULL-arg empty
//     result, signed overflow termination, and `step == 0` rejection (`22003`).
// =============================================================================

#include "function/function_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/operator_base.hpp"
#include "function/table_function.hpp"
#include "parser/ast.hpp"

namespace rocksql::function_detail {
namespace {

using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::EnsureCast;

// -----------------------------------------------------------------------------
// 1. generate_series(start, stop[, step])
// -----------------------------------------------------------------------------

struct GenerateSeriesState final : TableFuncState {
  int64_t current = 0;
  int64_t stop = 0;
  int64_t step = 1;
  bool want_int4 = true;
  bool empty = false;
};

Result<TableFuncBindResult> BindGenerateSeries(const TableFunction& self,
                                               const ast::TableFuncExpr& tf,
                                               const BindContext& ctx) {
  if (tf.args.size() < self.min_args || tf.args.size() > self.max_args) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function generate_series expects 2 or 3 arguments, got " +
            std::to_string(tf.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(tf.args.size());
  bool any_int8 = false;

  for (const auto& a : tf.args) {
    auto arg_res = BindExpr(*a, ctx, LogicalType{TypeId::INT4});
    if (!arg_res.ok()) {
      return arg_res.status();
    }
    const LogicalType t = arg_res.value()->return_type;
    if (t.id == TypeId::INT8) {
      any_int8 = true;
    } else if (t.id != TypeId::INT4 && t.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series expects integer arguments, got " +
              t.Name());
    }
    bound_args.push_back(std::move(arg_res.value()));
  }

  const LogicalType col_type =
      any_int8 ? LogicalType{TypeId::INT8} : LogicalType{TypeId::INT4};
  for (auto& ba : bound_args) {
    ba = EnsureCast(std::move(ba), col_type);
  }

  TableFuncBindResult res;
  res.bound_args = std::move(bound_args);
  res.columns.push_back(TableFuncColumn{std::string(self.name), col_type});
  return res;
}

Result<std::unique_ptr<TableFuncState>> InitGenerateSeries(
    const TableFunction& /*self*/, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& output_types,
    const ExecContext* /*ctx*/) {
  if (evaluated_args.size() < 2 || evaluated_args.size() > 3 ||
      output_types.size() != 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "generate_series: invalid argument or output column count");
  }

  auto state = std::make_unique<GenerateSeriesState>();
  state->want_int4 = (output_types[0].id == TypeId::INT4);

  auto extract_int64 = [](const Value& v) noexcept -> int64_t {
    return (v.Type().id == TypeId::INT4) ? static_cast<int64_t>(v.GetInt4())
                                         : v.GetInt8();
  };

  if (evaluated_args[0].IsNull() || evaluated_args[1].IsNull() ||
      (evaluated_args.size() == 3 && evaluated_args[2].IsNull())) {
    state->empty = true;
    return state;
  }

  state->current = extract_int64(evaluated_args[0]);
  state->stop = extract_int64(evaluated_args[1]);
  state->step =
      (evaluated_args.size() == 3) ? extract_int64(evaluated_args[2]) : 1;

  if (state->step == 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "step size cannot equal zero");
  }

  if ((state->step > 0 && state->current > state->stop) ||
      (state->step < 0 && state->current < state->stop)) {
    state->empty = true;
  }

  return state;
}

Result<SourceResult> ScanGenerateSeries(TableFuncState* base_state,
                                        DataChunk* chunk) {
  auto* state = static_cast<GenerateSeriesState*>(base_state);
  if (state == nullptr || state->empty) {
    return SourceResult::FINISHED;
  }

  size_t emitted = 0;
  while (emitted < kStandardVectorSize && !state->empty) {
    if (state->want_int4) {
      chunk->data(0).SetInt4(emitted, static_cast<int32_t>(state->current));
    } else {
      chunk->data(0).SetInt8(emitted, state->current);
    }
    ++emitted;

    int64_t next = 0;
    if (__builtin_add_overflow(state->current, state->step, &next) ||
        (state->step > 0 && next > state->stop) ||
        (state->step < 0 && next < state->stop)) {
      state->empty = true;
    } else {
      state->current = next;
    }
  }

  chunk->SetCardinality(emitted);
  return (emitted > 0) ? SourceResult::HAVE_MORE_OUTPUT
                       : SourceResult::FINISHED;
}

}  // namespace

// -----------------------------------------------------------------------------
// Table Function Registrar Entry Point
// -----------------------------------------------------------------------------

void RegisterTableFunctions(FunctionRegistry& registry) {
  registry.RegisterTable(TableFunction{
      .name = "generate_series",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .bind = &BindGenerateSeries,
      .init = &InitGenerateSeries,
      .scan = &ScanGenerateSeries,
  });
}

}  // namespace rocksql::function_detail
