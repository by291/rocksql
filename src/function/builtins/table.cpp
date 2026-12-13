// =============================================================================
// function/builtins/table.cpp — Built-In Table-Valued Functions
// =============================================================================
//
// Self-contained metadata, type/schema resolution, and streaming execution for
// built-in SQL table-valued functions (`FROM fn(args...)`):
//   - `generate_series(start, stop[, step])`
//   - `unnest(array_expr)`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "common/notification_broker.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/table_function.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

// -----------------------------------------------------------------------------
// 1. generate_series(start, stop[, step])
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGenerateSeries(
    const TableFunction& self, const FunctionBindInput& input) {
  if (input.args.size() < self.min_args || input.args.size() > self.max_args) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function generate_series expects 2 or 3 arguments, got {}",
        input.args.size());
  }

  bool any_int8 = false;
  for (const BoundArgInfo& arg : input.args) {
    if (arg.type.id == TypeId::INT8) {
      any_int8 = true;
    } else if (arg.type.id != TypeId::INT4 && arg.type.id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series expects integer arguments, got {}",
          arg.type.Name());
    }
  }

  const LogicalType col_type =
      any_int8 ? LogicalType{TypeId::INT8} : LogicalType{TypeId::INT4};

  TableFuncResolveResult res;
  res.arg_actions.assign(input.args.size(), BoundArgAction::Cast(col_type));
  res.columns.push_back(TableFuncColumn{std::string(self.name), col_type});
  return res;
}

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
    const FunctionContext* /*ctx*/) {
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

Result<bool> ScanGenerateSeries(TableFuncState* base_state, DataChunk* chunk) {
  auto* state = static_cast<GenerateSeriesState*>(base_state);
  if (state == nullptr || state->empty) {
    return false;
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
  return emitted > 0;
}

// -----------------------------------------------------------------------------
// 2. unnest(array_expr) -> 1 column (unnest: elem_type)
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveUnnest(const TableFunction& self,
                                             const FunctionBindInput& input) {
  if (input.args.size() > 1) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "multi-argument unnest is not supported");
  }
  if (input.args.empty()) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function unnest() does not exist");
  }

  const LogicalType& arg_t = input.args[0].type;
  if (arg_t.id != TypeId::ARRAY && arg_t.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function unnest({}) does not exist", arg_t.Name());
  }

  const LogicalType elem_t = (arg_t.id == TypeId::ARRAY)
                                 ? arg_t.ArrayElemType()
                                 : LogicalType{TypeId::TEXT};

  TableFuncResolveResult res;
  if (arg_t.id == TypeId::SQL_NULL) {
    res.arg_actions.push_back(BoundArgAction::Cast(LogicalType::Array(elem_t)));
  } else {
    res.arg_actions.push_back(BoundArgAction::Keep());
  }
  res.columns.push_back(TableFuncColumn{std::string(self.name), elem_t});
  return res;
}

struct UnnestState final : TableFuncState {
  std::vector<Value> elems;
  size_t cursor = 0;
};

Result<std::unique_ptr<TableFuncState>> InitUnnest(
    const TableFunction& /*self*/, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& output_types,
    const FunctionContext* /*ctx*/) {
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

Result<bool> ScanUnnest(TableFuncState* base_state, DataChunk* chunk) {
  auto* state = static_cast<UnnestState*>(base_state);
  if (state == nullptr || state->cursor >= state->elems.size()) {
    return false;
  }

  const size_t avail = state->elems.size() - state->cursor;
  const size_t take = std::min<size_t>(kStandardVectorSize, avail);
  Vector& dst = chunk->data(0);
  for (size_t i = 0; i < take; ++i) {
    dst.SetValue(i, state->elems[state->cursor + i]);
  }
  state->cursor += take;
  chunk->SetCardinality(take);
  return true;
}

// -----------------------------------------------------------------------------
// 3. pg_listening_channels()
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolvePgListeningChannels(
    const TableFunction& self, const FunctionBindInput& input) {
  if (!input.args.empty()) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_listening_channels expects 0 arguments, got {}",
        input.args.size());
  }

  TableFuncResolveResult res;
  res.columns.push_back(
      TableFuncColumn{std::string(self.name), LogicalType{TypeId::TEXT}});
  return res;
}

struct PgListeningChannelsState final : TableFuncState {
  std::vector<std::string> channels;
  size_t cursor = 0;
};

Result<std::unique_ptr<TableFuncState>> InitPgListeningChannels(
    const TableFunction& /*self*/, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& output_types, const FunctionContext* ctx) {
  if (!evaluated_args.empty() || output_types.size() != 1u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_listening_channels: invalid argument or output column count");
  }

  auto state = std::make_unique<PgListeningChannelsState>();
  if (ctx != nullptr && ctx->notify_state != nullptr) {
    state->channels = ctx->notify_state->ListeningChannels();
  }
  return state;
}

Result<bool> ScanPgListeningChannels(TableFuncState* base_state,
                                     DataChunk* chunk) {
  auto* state = static_cast<PgListeningChannelsState*>(base_state);
  if (state == nullptr || state->cursor >= state->channels.size()) {
    return false;
  }

  const size_t avail = state->channels.size() - state->cursor;
  const size_t take = std::min<size_t>(kStandardVectorSize, avail);
  Vector& dst = chunk->data(0);
  for (size_t i = 0; i < take; ++i) {
    dst.SetText(i, state->channels[state->cursor + i]);
  }
  state->cursor += take;
  chunk->SetCardinality(take);
  return true;
}

}  // namespace

void RegisterTableBuiltins(FunctionRegistry& registry) {
  registry.RegisterTable(TableFunction{
      .name = "generate_series",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveGenerateSeries,
      .init = &InitGenerateSeries,
      .scan = &ScanGenerateSeries,
  });

  registry.RegisterTable(TableFunction{
      .name = "unnest",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .resolve = &ResolveUnnest,
      .init = &InitUnnest,
      .scan = &ScanUnnest,
  });

  registry.RegisterTable(TableFunction{
      .name = "pg_listening_channels",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .arg_hint = nullptr,
      .resolve = &ResolvePgListeningChannels,
      .init = &InitPgListeningChannels,
      .scan = &ScanPgListeningChannels,
  });
}

}  // namespace rocksql::function_detail
