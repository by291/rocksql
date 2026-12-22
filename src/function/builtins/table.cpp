// =============================================================================
// function/builtins/table.cpp — Built-In Table-Valued Functions
// =============================================================================
//
// Self-contained metadata, type/schema resolution, and streaming execution for
// built-in SQL table-valued functions (`FROM fn(args...)`):
//   - `generate_series(start, stop[, step])`
//   - `unnest(array_expr)`
//   - `pg_listening_channels()`
//   - `pg_partition_ancestors(rel_oid)`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/status.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/table_function.hpp"
#include "notify/notification_broker.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

// -----------------------------------------------------------------------------
// 1. generate_series(start, stop[, step])
// -----------------------------------------------------------------------------

bool IsTemporalSeriesType(TypeId id) noexcept {
  return id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ ||
         id == TypeId::DATE;
}

// Contextual argument type hints for `generate_series`:
//   - Arg 0: no hint (`INVALID`) so temporal literals or parameters are never
//     coerced prematurely to `INT4`.
//   - Arg 1: matches arg 0's concrete temporal or integer type so
//     `generate_series('2026-01-01'::timestamptz, '2026-01-05', '1 day')`
//     binds cleanly.
//   - Arg 2: `INTERVAL` whenever arg 0 or arg 1 is temporal; matches integer
//     width otherwise.
LogicalType HintGenerateSeries(size_t arg_idx, size_t /*total_args*/,
                               const std::vector<BoundArgInfo>& bound_so_far,
                               const LogicalType& /*expected_type*/) {
  if (arg_idx == 0 || bound_so_far.empty()) {
    return LogicalType{TypeId::INVALID};
  }

  const LogicalType& t0 = bound_so_far[0].type;
  if (arg_idx == 1) {
    if (IsTemporalSeriesType(t0.id) || t0.id == TypeId::INT4 ||
        t0.id == TypeId::INT8) {
      return t0;
    }
    return LogicalType{TypeId::INVALID};
  }

  if (arg_idx == 2) {
    const TypeId t1_id =
        (bound_so_far.size() > 1) ? bound_so_far[1].type.id : TypeId::INVALID;
    if (IsTemporalSeriesType(t0.id) || IsTemporalSeriesType(t1_id)) {
      return LogicalType{TypeId::INTERVAL};
    }
    if (t0.id == TypeId::INT8 || t1_id == TypeId::INT8) {
      return LogicalType{TypeId::INT8};
    }
    if (t0.id == TypeId::INT4 || t1_id == TypeId::INT4) {
      return LogicalType{TypeId::INT4};
    }
  }

  return LogicalType{TypeId::INVALID};
}

// Scales `iv` by an exact signed 64-bit integer factor `k` using checked
// multiplication (zero floating-point precision loss unlike `ScaleInterval`).
Result<PgInterval> ScaleIntervalExact(const PgInterval& iv, int64_t k) {
  int64_t months64 = 0;
  int64_t days64 = 0;
  int64_t usecs64 = 0;
  if (__builtin_mul_overflow(static_cast<int64_t>(iv.months), k, &months64) ||
      months64 < std::numeric_limits<int32_t>::min() ||
      months64 > std::numeric_limits<int32_t>::max() ||
      __builtin_mul_overflow(static_cast<int64_t>(iv.days), k, &days64) ||
      days64 < std::numeric_limits<int32_t>::min() ||
      days64 > std::numeric_limits<int32_t>::max() ||
      __builtin_mul_overflow(iv.usecs, k, &usecs64)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }

  PgInterval out;
  out.months = static_cast<int32_t>(months64);
  out.days = static_cast<int32_t>(days64);
  out.usecs = usecs64;
  return out;
}

Result<TableFuncResolveResult> ResolveGenerateSeries(
    const TableFunction& self, const FunctionBindInput& input) {
  if (input.args.size() < self.min_args || input.args.size() > self.max_args) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function generate_series expects 2 or 3 arguments, got {}",
        input.args.size());
  }

  const bool any_temporal =
      IsTemporalSeriesType(input.args[0].type.id) ||
      IsTemporalSeriesType(input.args[1].type.id) ||
      (input.args.size() == 3 && input.args[2].type.id == TypeId::INTERVAL);

  if (any_temporal) {
    if (input.args.size() != 3) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series(timestamp, timestamp) requires a step "
          "interval");
    }

    auto is_bound_temporal_arg = [](const BoundArgInfo& a) noexcept {
      return IsTemporalSeriesType(a.type.id) || a.type.id == TypeId::SQL_NULL ||
             (a.type.id == TypeId::TEXT && a.is_string_literal);
    };
    if (!is_bound_temporal_arg(input.args[0]) ||
        !is_bound_temporal_arg(input.args[1])) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series({}, {}, {}) does not exist",
          input.args[0].type.Name(), input.args[1].type.Name(),
          input.args[2].type.Name());
    }

    const BoundArgInfo& step_arg = input.args[2];
    if (step_arg.type.id != TypeId::INTERVAL &&
        step_arg.type.id != TypeId::SQL_NULL &&
        !(step_arg.type.id == TypeId::TEXT && step_arg.is_string_literal)) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series({}, {}, {}) does not exist",
          input.args[0].type.Name(), input.args[1].type.Name(),
          step_arg.type.Name());
    }

    const LogicalType col_type =
        (input.args[0].type.id == TypeId::TIMESTAMPTZ ||
         input.args[1].type.id == TypeId::TIMESTAMPTZ)
            ? LogicalType{TypeId::TIMESTAMPTZ}
            : LogicalType{TypeId::TIMESTAMP};

    TableFuncResolveResult res;
    res.arg_actions = {
        BoundArgAction::CastAndPropagate(col_type),
        BoundArgAction::CastAndPropagate(col_type),
        BoundArgAction::CastAndPropagate(LogicalType{TypeId::INTERVAL}),
    };
    res.columns.push_back(TableFuncColumn{std::string(self.name), col_type});
    return res;
  }

  bool any_int8 = false;
  for (const BoundArgInfo& arg : input.args) {
    if (arg.type.id == TypeId::INT8) {
      any_int8 = true;
    } else if (arg.type.id != TypeId::INT4 && arg.type.id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series expects integer or timestamp arguments, "
          "got {}",
          arg.type.Name());
    }
  }

  const LogicalType col_type =
      any_int8 ? LogicalType{TypeId::INT8} : LogicalType{TypeId::INT4};

  TableFuncResolveResult res;
  res.arg_actions.assign(input.args.size(),
                         BoundArgAction::CastAndPropagate(col_type));
  res.columns.push_back(TableFuncColumn{std::string(self.name), col_type});
  return res;
}

struct GenerateSeriesState final : TableFuncState {
  enum class Mode { INT4, INT8, TIMESTAMP, TIMESTAMPTZ };

  Mode mode = Mode::INT4;
  int64_t current = 0;
  int64_t stop = 0;
  int64_t step = 1;
  bool empty = false;

  // Temporal mode state: keep original start and integer step index so
  // calendar-month stepping computes `origin + (step_iv * step_index)`
  // without cumulative day-31 truncation drift.
  int64_t origin_start = 0;
  PgInterval step_iv{};
  int step_dir = 1;
  int64_t step_index = 0;
  bool is_fixed_temporal_step = false;
  int64_t fixed_step_usecs = 0;
  const TimeZoneSpec* tz = nullptr;
};

Result<std::unique_ptr<TableFuncState>> InitGenerateSeries(
    const TableFunction& /*self*/, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& output_types, const FunctionContext* ctx) {
  if (evaluated_args.size() < 2 || evaluated_args.size() > 3 ||
      output_types.size() != 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "generate_series: invalid argument or output column count");
  }

  auto state = std::make_unique<GenerateSeriesState>();
  const TypeId out_id = output_types[0].id;
  if (out_id == TypeId::INT4) {
    state->mode = GenerateSeriesState::Mode::INT4;
  } else if (out_id == TypeId::INT8) {
    state->mode = GenerateSeriesState::Mode::INT8;
  } else if (out_id == TypeId::TIMESTAMP) {
    state->mode = GenerateSeriesState::Mode::TIMESTAMP;
  } else if (out_id == TypeId::TIMESTAMPTZ) {
    state->mode = GenerateSeriesState::Mode::TIMESTAMPTZ;
  } else {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "generate_series: unexpected output column type");
  }

  if (evaluated_args[0].IsNull() || evaluated_args[1].IsNull() ||
      (evaluated_args.size() == 3 && evaluated_args[2].IsNull())) {
    state->empty = true;
    return state;
  }

  // Temporal `generate_series(start, stop, step_interval)`.
  if (state->mode == GenerateSeriesState::Mode::TIMESTAMP ||
      state->mode == GenerateSeriesState::Mode::TIMESTAMPTZ) {
    if (evaluated_args.size() != 3) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "generate_series: temporal mode requires 3 args");
    }

    const bool is_tz = (state->mode == GenerateSeriesState::Mode::TIMESTAMPTZ);
    state->tz = (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
    state->origin_start = is_tz ? evaluated_args[0].GetTimestampTz()
                                : evaluated_args[0].GetTimestamp();
    state->current = state->origin_start;
    state->stop = is_tz ? evaluated_args[1].GetTimestampTz()
                        : evaluated_args[1].GetTimestamp();
    state->step_iv = evaluated_args[2].GetInterval();

    auto probe_res = is_tz ? datetime_utils::AddIntervalToTimestampTz(
                                 state->origin_start, state->step_iv, state->tz)
                           : datetime_utils::AddIntervalToTimestamp(
                                 state->origin_start, state->step_iv);
    if (!probe_res.ok()) {
      return probe_res.status();
    }

    if (probe_res.value() == state->origin_start) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "step size cannot equal zero");
    }

    state->step_dir = (probe_res.value() > state->origin_start) ? 1 : -1;
    if ((state->step_dir > 0 && state->origin_start > state->stop) ||
        (state->step_dir < 0 && state->origin_start < state->stop)) {
      state->empty = true;
      return state;
    }

    // Fast path for pure fixed-width intervals (zero calendar months and
    // either TIMESTAMP or fixed-offset timezone).
    if (state->step_iv.months == 0 &&
        (!is_tz || state->tz == nullptr || state->tz->is_fixed())) {
      const Int128 total = static_cast<Int128>(state->step_iv.days) *
                               static_cast<Int128>(rocksql::kUsecsPerDay) +
                           static_cast<Int128>(state->step_iv.usecs);
      if (total >= std::numeric_limits<int64_t>::min() &&
          total <= std::numeric_limits<int64_t>::max()) {
        state->is_fixed_temporal_step = true;
        state->fixed_step_usecs = static_cast<int64_t>(total);
      }
    }

    return state;
  }

  auto extract_int64 = [](const Value& v) noexcept -> int64_t {
    return (v.Type().id == TypeId::INT4) ? static_cast<int64_t>(v.GetInt4())
                                         : v.GetInt8();
  };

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
  if (state->mode == GenerateSeriesState::Mode::TIMESTAMP ||
      state->mode == GenerateSeriesState::Mode::TIMESTAMPTZ) {
    const bool is_tz = (state->mode == GenerateSeriesState::Mode::TIMESTAMPTZ);
    while (emitted < kStandardVectorSize && !state->empty) {
      if (is_tz) {
        chunk->data(0).SetTimestampTz(emitted, state->current);
      } else {
        chunk->data(0).SetTimestamp(emitted, state->current);
      }
      ++emitted;

      if (state->current == state->stop) {
        state->empty = true;
        break;
      }

      if (state->is_fixed_temporal_step) {
        int64_t next = 0;
        if (__builtin_add_overflow(state->current, state->fixed_step_usecs,
                                   &next) ||
            (state->step_dir > 0 && next > state->stop) ||
            (state->step_dir < 0 && next < state->stop)) {
          state->empty = true;
        } else {
          state->current = next;
        }
      } else {
        ++state->step_index;
        auto scaled_res = ScaleIntervalExact(state->step_iv, state->step_index);
        if (!scaled_res.ok()) {
          state->empty = true;
          break;
        }
        auto next_res =
            is_tz ? datetime_utils::AddIntervalToTimestampTz(
                        state->origin_start, scaled_res.value(), state->tz)
                  : datetime_utils::AddIntervalToTimestamp(state->origin_start,
                                                           scaled_res.value());
        if (!next_res.ok() ||
            (state->step_dir > 0 && next_res.value() > state->stop) ||
            (state->step_dir < 0 && next_res.value() < state->stop)) {
          state->empty = true;
        } else {
          state->current = next_res.value();
        }
      }
    }

    chunk->SetCardinality(emitted);
    return emitted > 0;
  }

  const bool want_int4 = (state->mode == GenerateSeriesState::Mode::INT4);
  while (emitted < kStandardVectorSize && !state->empty) {
    if (want_int4) {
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

// -----------------------------------------------------------------------------
// 4. pg_partition_ancestors(rel_oid)
// -----------------------------------------------------------------------------

LogicalType HintPgPartitionAncestors(
    size_t /*arg_idx*/, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::INT8};
}

Result<TableFuncResolveResult> ResolvePgPartitionAncestors(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1u) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_partition_ancestors expects 1 argument, got {}",
        input.args.size());
  }

  const TypeId tid = input.args[0].type.id;
  BoundArgAction arg_action = BoundArgAction::Keep();
  if (tid == TypeId::INT4 || tid == TypeId::TEXT || tid == TypeId::SQL_NULL) {
    arg_action = BoundArgAction::Cast(LogicalType{TypeId::INT8});
  } else if (tid != TypeId::INT8) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_partition_ancestors argument 1 must be oid/regclass, not "
        "type {}",
        input.args[0].type.Name());
  }

  TableFuncResolveResult res;
  res.columns.push_back(TableFuncColumn{"relid", LogicalType{TypeId::INT8}});
  res.arg_actions.push_back(std::move(arg_action));
  return res;
}

struct PgPartitionAncestorsState final : TableFuncState {
  std::vector<int64_t> relids;
  size_t cursor = 0;
};

Result<std::unique_ptr<TableFuncState>> InitPgPartitionAncestors(
    const TableFunction& /*self*/, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& output_types, const FunctionContext* ctx) {
  if (evaluated_args.size() != 1u || output_types.size() != 1u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_partition_ancestors: invalid argument or output column count");
  }

  auto state = std::make_unique<PgPartitionAncestorsState>();
  if (evaluated_args[0].IsNull()) {
    return state;
  }

  int64_t cur_oid = evaluated_args[0].GetInt8();
  if (ctx == nullptr || ctx->catalog == nullptr) {
    state->relids.push_back(cur_oid);
    return state;
  }

  const CatalogView cat_view = ctx->CatalogView();
  constexpr size_t kMaxPartitionDepth = 64u;
  for (size_t depth = 0; depth < kMaxPartitionDepth; ++depth) {
    const auto tid_opt = DecodePgTableOid(cur_oid);
    if (!tid_opt.has_value()) {
      break;
    }
    auto tbl_res = cat_view.GetTableById(*tid_opt);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      break;
    }
    state->relids.push_back(cur_oid);
    const TableCatalogEntry& tbl = *tbl_res.value();
    if (!tbl.IsPartitionChild()) {
      break;
    }
    cur_oid = PgTableOid(tbl.parent_table_id);
  }
  return state;
}

Result<bool> ScanPgPartitionAncestors(TableFuncState* base_state,
                                      DataChunk* chunk) {
  auto* state = static_cast<PgPartitionAncestorsState*>(base_state);
  if (state == nullptr || state->cursor >= state->relids.size()) {
    return false;
  }

  const size_t avail = state->relids.size() - state->cursor;
  const size_t take = std::min<size_t>(kStandardVectorSize, avail);
  Vector& dst = chunk->data(0);
  for (size_t i = 0; i < take; ++i) {
    dst.SetInt8(i, state->relids[state->cursor + i]);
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
      .arg_hint = &HintGenerateSeries,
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

  registry.RegisterTable(TableFunction{
      .name = "pg_partition_ancestors",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintPgPartitionAncestors,
      .resolve = &ResolvePgPartitionAncestors,
      .init = &InitPgPartitionAncestors,
      .scan = &ScanPgPartitionAncestors,
  });
}

}  // namespace rocksql::function_detail
