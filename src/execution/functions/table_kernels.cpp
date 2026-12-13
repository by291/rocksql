// =============================================================================
// execution/functions/table_kernels.cpp — Built-In Table Function Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/operator_base.hpp"
#include "function/function_registry.hpp"
#include "function/table_function.hpp"
#include "runtime/vector/data_chunk.hpp"

namespace rocksql::exec_function_detail {
namespace {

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

// -----------------------------------------------------------------------------
// 2. unnest(array_expr)
// -----------------------------------------------------------------------------

struct UnnestState final : TableFuncState {
  std::vector<Value> elems;
  size_t cursor = 0;
};

Result<std::unique_ptr<TableFuncState>> InitUnnest(
    const TableFunction& /*self*/, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& output_types,
    const ExecContext* /*ctx*/) {
  if (evaluated_args.size() != 1 || output_types.size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "unnest: invalid argument or output column count");
  }

  auto state = std::make_unique<UnnestState>();
  if (!evaluated_args[0].IsNull()) {
    if (evaluated_args[0].Type().id != TypeId::ARRAY) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "unnest: expected ARRAY argument at runtime");
    }
    state->elems = evaluated_args[0].GetArray();
  }
  return state;
}

Result<SourceResult> ScanUnnest(TableFuncState* base_state, DataChunk* chunk) {
  auto* state = static_cast<UnnestState*>(base_state);
  if (state == nullptr || state->cursor >= state->elems.size()) {
    return SourceResult::FINISHED;
  }

  const size_t avail = state->elems.size() - state->cursor;
  const size_t take = std::min<size_t>(kStandardVectorSize, avail);
  Vector& dst = chunk->data(0);
  for (size_t i = 0; i < take; ++i) {
    dst.SetValue(i, state->elems[state->cursor + i]);
  }
  state->cursor += take;
  chunk->SetCardinality(take);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace

void AttachTableKernels(FunctionRegistry& registry) {
  registry.AttachTableKernel("generate_series", &InitGenerateSeries,
                             &ScanGenerateSeries);
  registry.AttachTableKernel("unnest", &InitUnnest, &ScanUnnest);
}

}  // namespace rocksql::exec_function_detail
