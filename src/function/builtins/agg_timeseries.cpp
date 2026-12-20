// =============================================================================
// function/builtins/agg_timeseries.cpp — Native Time-Series Aggregate Functions
// =============================================================================
//
// Self-contained metadata, type resolution, scalar/batch state lifecycle, and
// spill serialization for RockSQL's native time-series aggregates:
//   - `FIRST(val, key)` (alias `ARG_MIN`) & `LAST(val, key)` (alias `ARG_MAX`)
//   - `COUNTER_DELTA(val, ts)` & `RATE(val, ts)` (automatic reset detection)
//   - `LTTB(ts, val, resolution)` (Largest-Triangle-Three-Buckets downsampling
//     returning a canonical binary `JSONB` array of `[ts, val]` pairs)
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/builtins/agg_internal.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

constexpr int32_t kMinLttbResolution = 2;
constexpr int32_t kMaxLttbResolution = 100'000;

bool IsTimeSeriesNumericArg(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::FLOAT8 ||
         id == TypeId::NUMERIC || id == TypeId::SQL_NULL;
}

bool IsTimeSeriesTimeArg(TypeId id) noexcept {
  return id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ ||
         id == TypeId::INT8 || id == TypeId::INT4 || id == TypeId::SQL_NULL;
}

int64_t ReadTimeKeyInt64(const Vector& vec, size_t row_idx) noexcept {
  switch (vec.type().id) {
    case TypeId::TIMESTAMP:
      return vec.GetTimestamp(row_idx);
    case TypeId::TIMESTAMPTZ:
      return vec.GetTimestampTz(row_idx);
    case TypeId::INT8:
      return vec.GetInt8(row_idx);
    default:
      return 0;
  }
}

// -----------------------------------------------------------------------------
// 1. FIRST / ARG_MIN & LAST / ARG_MAX (`BOUNDED_PER_GROUP`)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveFirstLastAgg(
    const AggregateFunction& /*self*/, const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  const LogicalType& val_t = input.args[0].type;
  const LogicalType& key_t = input.args[1].type;
  if (val_t.id == TypeId::INVALID) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}, {}) does not exist", input.func_name,
                          val_t.Name(), key_t.Name());
  }
  if (key_t.id == TypeId::INVALID ||
      (key_t.id != TypeId::SQL_NULL && !key_t.IsOrderable())) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}, {}) does not exist: key type {} is "
                          "not orderable",
                          input.func_name, val_t.Name(), key_t.Name(),
                          key_t.Name());
  }

  return FunctionBindResult{.return_type = val_t};
}

struct FirstLastState {
  bool has_value = false;
  Value best_key;  // Non-null whenever `has_value == true`.
  Value best_val;  // May be SQL NULL if the winning row had `val IS NULL`!
};

void InitFirstLastState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) FirstLastState{};
}

void DestroyFirstLastState(const AggregateExecSpec& /*spec*/,
                           uint8_t* state) noexcept {
  reinterpret_cast<FirstLastState*>(state)->~FirstLastState();
}

uint64_t DynamicBytesFirstLastState(const AggregateExecSpec& /*spec*/,
                                    const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const FirstLastState*>(state);
  if (!st->has_value) {
    return 0;
  }
  uint64_t bytes = EstimateValueHeapBytes(st->best_key);
  if (!st->best_val.IsNull()) {
    bytes += EstimateValueHeapBytes(st->best_val);
  }
  return bytes;
}

template <bool IsFirst>
Status UpdateFirstLastState(const AggregateExecSpec& /*spec*/,
                            const std::vector<const Vector*>& arg_vecs,
                            size_t row_idx, uint8_t* state) {
  if (arg_vecs.size() != 2 || arg_vecs[0] == nullptr ||
      arg_vecs[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "FIRST/LAST aggregate missing argument vectors");
  }

  // Rows with `key IS NULL` are ignored (matching TimescaleDB `first`/`last`).
  if (arg_vecs[1]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<FirstLastState*>(state);
  Value key_v = ReadNormalizedVectorValue(*arg_vecs[1], row_idx);

  bool take = false;
  if (!st->has_value) {
    take = true;
  } else {
    const int cmp = CompareNonNullPgValues(key_v, st->best_key);
    take = IsFirst ? (cmp < 0) : (cmp > 0);
  }

  if (take) {
    st->best_key = std::move(key_v);
    if (arg_vecs[0]->IsNull(row_idx)) {
      st->best_val = Value::Null(arg_vecs[0]->type());
    } else {
      st->best_val = ReadNormalizedVectorValue(*arg_vecs[0], row_idx);
    }
    st->has_value = true;
  }
  return Status::Ok();
}

template <bool IsFirst>
Status UpdateFirstLastBatch(const AggregateExecSpec& spec,
                            const std::vector<const Vector*>& arg_vecs,
                            size_t /*input_row_count*/,
                            const uint32_t* row_indices, size_t count,
                            uint8_t* const* group_states, uint8_t* single_state,
                            size_t state_offset,
                            int64_t* out_dynamic_bytes_delta) {
  if (arg_vecs.size() != 2 || arg_vecs[0] == nullptr ||
      arg_vecs[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "FIRST/LAST batch update missing argument vectors");
  }

  const Vector& val_vec = *arg_vecs[0];
  const Vector& key_vec = *arg_vecs[1];
  if (count == 0 || IsAllNullArgVector(key_vec)) {
    return Status::Ok();
  }

  const TypeId key_tid = key_vec.type().id;
  const TypeId val_tid = val_vec.type().id;

  // Fast primitive path for common time-series `(FLOAT8/INT8/INT4,
  // TIMESTAMP/TIMESTAMPTZ/INT8)` pairs: compares raw 64-bit keys directly and
  // only boxes `Value` on winning updates (zero dynamic heap bytes).
  const bool fast_key =
      (key_tid == TypeId::TIMESTAMP || key_tid == TypeId::TIMESTAMPTZ ||
       key_tid == TypeId::INT8);
  const bool fast_val =
      (val_tid == TypeId::FLOAT8 || val_tid == TypeId::INT8 ||
       val_tid == TypeId::INT4);

  if (fast_key && fast_val) {
    auto read_raw_key = [&](size_t idx) noexcept -> int64_t {
      return ReadTimeKeyInt64(key_vec, idx);
    };
    auto read_best_key = [&](const Value& v) noexcept -> int64_t {
      if (key_tid == TypeId::TIMESTAMP) {
        return v.GetTimestamp();
      }
      if (key_tid == TypeId::TIMESTAMPTZ) {
        return v.GetTimestampTz();
      }
      return v.GetInt8();
    };
    auto box_key = [&](int64_t k) -> Value {
      if (key_tid == TypeId::TIMESTAMP) {
        return Value::MakeTimestamp(k);
      }
      if (key_tid == TypeId::TIMESTAMPTZ) {
        return Value::MakeTimestampTz(k);
      }
      return Value::MakeInt8(k);
    };

    for (size_t i = 0; i < count; ++i) {
      const size_t row_idx =
          (row_indices != nullptr) ? static_cast<size_t>(row_indices[i]) : i;
      if (key_vec.IsNull(row_idx)) {
        continue;
      }

      uint8_t* raw_state =
          (single_state != nullptr) ? single_state : group_states[i];
      auto* st = reinterpret_cast<FirstLastState*>(raw_state + state_offset);
      const int64_t k = read_raw_key(row_idx);

      bool take = false;
      if (!st->has_value) {
        take = true;
      } else {
        const int64_t cur_k = read_best_key(st->best_key);
        take = IsFirst ? (k < cur_k) : (k > cur_k);
      }

      if (take) {
        st->best_key = box_key(k);
        if (val_vec.IsNull(row_idx)) {
          st->best_val = Value::Null(val_vec.type());
        } else if (val_tid == TypeId::FLOAT8) {
          st->best_val = Value::MakeFloat8(val_vec.GetFloat8(row_idx));
        } else if (val_tid == TypeId::INT8) {
          st->best_val = Value::MakeInt8(val_vec.GetInt8(row_idx));
        } else {
          st->best_val = Value::MakeInt4(val_vec.GetInt4(row_idx));
        }
        st->has_value = true;
      }
    }
    return Status::Ok();
  }

  // Generic path for arbitrary value/key types with exact dynamic-bytes delta.
  int64_t delta = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t row_idx =
        (row_indices != nullptr) ? static_cast<size_t>(row_indices[i]) : i;
    uint8_t* raw_state =
        (single_state != nullptr) ? single_state : group_states[i];
    uint8_t* st_ptr = raw_state + state_offset;

    const uint64_t before = (out_dynamic_bytes_delta != nullptr)
                                ? DynamicBytesFirstLastState(spec, st_ptr)
                                : 0;
    if (Status st = UpdateFirstLastState<IsFirst>(spec, arg_vecs, row_idx,
                                                  st_ptr);
        !st.ok()) {
      return st;
    }
    if (out_dynamic_bytes_delta != nullptr) {
      const uint64_t after = DynamicBytesFirstLastState(spec, st_ptr);
      delta += static_cast<int64_t>(after) - static_cast<int64_t>(before);
    }
  }
  if (out_dynamic_bytes_delta != nullptr) {
    *out_dynamic_bytes_delta += delta;
  }
  return Status::Ok();
}

template <bool IsFirst>
Status CombineFirstLastState(const AggregateExecSpec& /*spec*/,
                             const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const FirstLastState*>(src_state);
  auto* dst = reinterpret_cast<FirstLastState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }

  bool take = false;
  if (!dst->has_value) {
    take = true;
  } else {
    const int cmp = CompareNonNullPgValues(src->best_key, dst->best_key);
    take = IsFirst ? (cmp < 0) : (cmp > 0);
  }

  if (take) {
    dst->best_key = src->best_key;
    dst->best_val = src->best_val;
    dst->has_value = true;
  }
  return Status::Ok();
}

Result<Value> FinalizeFirstLastState(const AggregateExecSpec& spec,
                                     const uint8_t* state) {
  const auto* st = reinterpret_cast<const FirstLastState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return st->best_val;
}

Status SerializeFirstLastState(const AggregateExecSpec& /*spec*/,
                               const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const FirstLastState*>(state);
  const uint8_t has_val = st->has_value ? 1u : 0u;
  AppendPod(out, has_val);
  if (!st->has_value) {
    return Status::Ok();
  }

  if (Status s = SerializeNonNullValue(st->best_key, out); !s.ok()) {
    return s;
  }
  const uint8_t val_is_null = st->best_val.IsNull() ? 1u : 0u;
  AppendPod(out, val_is_null);
  if (!st->best_val.IsNull()) {
    if (Status s = SerializeNonNullValue(st->best_val, out); !s.ok()) {
      return s;
    }
  }
  return Status::Ok();
}

Status DeserializeFirstLastState(const AggregateExecSpec& spec,
                                 std::string_view bytes, uint8_t* state) {
  std::string_view sv = bytes;
  auto* st = reinterpret_cast<FirstLastState*>(state);
  uint8_t has_val = 0;
  if (!ReadPod(&sv, &has_val)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "FIRST/LAST state truncated");
  }
  if (has_val == 0) {
    st->has_value = false;
    return Status::Ok();
  }
  if (spec.arg_types.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "FIRST/LAST deserialize missing arg types");
  }

  auto key_res =
      DeserializeNonNullValue(&sv, NormalizeNumericSpec(spec.arg_types[1]));
  if (!key_res.ok()) {
    return key_res.status();
  }

  uint8_t val_is_null = 0;
  if (!ReadPod(&sv, &val_is_null)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "FIRST/LAST state missing value null marker");
  }

  Value val = Value::Null(spec.return_type);
  if (val_is_null == 0) {
    auto val_res =
        DeserializeNonNullValue(&sv, NormalizeNumericSpec(spec.return_type));
    if (!val_res.ok()) {
      return val_res.status();
    }
    val = std::move(val_res).value();
  }

  st->best_key = std::move(key_res).value();
  st->best_val = std::move(val);
  st->has_value = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. COUNTER_DELTA(val, ts) & RATE(val, ts) (`UNBOUNDED_PER_ROW`)
// -----------------------------------------------------------------------------

struct CounterPoint {
  int64_t ts = 0;
  double val = 0.0;
};

struct CounterState {
  std::vector<CounterPoint> points;
  bool saw_non_finite = false;
};

Result<FunctionBindResult> ResolveCounterAgg(const AggregateFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  const LogicalType& val_t = input.args[0].type;
  const LogicalType& ts_t = input.args[1].type;
  if (!IsTimeSeriesNumericArg(val_t.id) || !IsTimeSeriesTimeArg(ts_t.id)) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}, {}) does not exist", input.func_name,
                          val_t.Name(), ts_t.Name());
  }

  const LogicalType resolved_ts =
      (ts_t.id == TypeId::INT4 || ts_t.id == TypeId::SQL_NULL)
          ? LogicalType{TypeId::INT8}
          : ts_t;

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = {BoundArgAction::CastAndPropagate(
                          LogicalType{TypeId::FLOAT8}),
                      BoundArgAction::CastAndPropagate(resolved_ts)},
  };
}

void InitCounterState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) CounterState{};
}

void DestroyCounterState(const AggregateExecSpec& /*spec*/,
                         uint8_t* state) noexcept {
  reinterpret_cast<CounterState*>(state)->~CounterState();
}

uint64_t DynamicBytesCounterState(const AggregateExecSpec& /*spec*/,
                                  const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const CounterState*>(state);
  return static_cast<uint64_t>(st->points.capacity()) * sizeof(CounterPoint);
}

Status UpdateCounterState(const AggregateExecSpec& /*spec*/,
                          const std::vector<const Vector*>& arg_vecs,
                          size_t row_idx, uint8_t* state) {
  if (arg_vecs.size() != 2 || arg_vecs[0] == nullptr ||
      arg_vecs[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COUNTER_DELTA/RATE missing argument vectors");
  }
  if (arg_vecs[0]->IsNull(row_idx) || arg_vecs[1]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<CounterState*>(state);
  const double v = arg_vecs[0]->GetFloat8(row_idx);
  if (!std::isfinite(v)) {
    st->saw_non_finite = true;
    return Status::Ok();
  }

  st->points.push_back(CounterPoint{
      .ts = ReadTimeKeyInt64(*arg_vecs[1], row_idx),
      .val = v,
  });
  return Status::Ok();
}

Status CombineCounterState(const AggregateExecSpec& /*spec*/,
                           const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const CounterState*>(src_state);
  auto* dst = reinterpret_cast<CounterState*>(dst_state);
  dst->saw_non_finite = dst->saw_non_finite || src->saw_non_finite;
  if (!src->points.empty()) {
    dst->points.insert(dst->points.end(), src->points.begin(),
                       src->points.end());
  }
  return Status::Ok();
}

template <bool IsRate>
Result<Value> FinalizeCounterState(const AggregateExecSpec& spec,
                                   const uint8_t* state) {
  const auto* st = reinterpret_cast<const CounterState*>(state);
  if (st->saw_non_finite) {
    return Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN());
  }
  if (st->points.empty()) {
    return Value::Null(LogicalType{TypeId::FLOAT8});
  }

  // Copy `points` before sorting so `Finalize` never mutates `const state`
  // (required for rolling Window frames that finalize repeatedly!).
  // Tie-break deterministically by `(ts ASC, val ASC)` so parallel `Combine`
  // always yields the exact same result as serial execution.
  std::vector<CounterPoint> sorted = st->points;
  std::sort(sorted.begin(), sorted.end(),
            [](const CounterPoint& a, const CounterPoint& b) noexcept {
              if (a.ts != b.ts) {
                return a.ts < b.ts;
              }
              return a.val < b.val;
            });

  if constexpr (!IsRate) {
    if (sorted.size() == 1) {
      return Value::MakeFloat8(0.0);
    }
  } else {
    if (sorted.size() < 2) {
      return Value::Null(LogicalType{TypeId::FLOAT8});
    }
  }

  double total = 0.0;
  for (size_t i = 1; i < sorted.size(); ++i) {
    if (sorted[i].val >= sorted[i - 1].val) {
      total += (sorted[i].val - sorted[i - 1].val);
    } else {
      // Counter reset detected: accumulate increment from 0 to new reading.
      total += std::max(0.0, sorted[i].val);
    }
  }

  if constexpr (!IsRate) {
    return Value::MakeFloat8(total);
  } else {
    // Compute span in 128-bit space to avoid signed int64 overflow UB.
    const Int128 span = static_cast<Int128>(sorted.back().ts) -
                        static_cast<Int128>(sorted.front().ts);
    if (span <= 0) {
      return Value::Null(LogicalType{TypeId::FLOAT8});
    }

    const bool is_temporal =
        (spec.arg_types.size() >= 2 &&
         (spec.arg_types[1].id == TypeId::TIMESTAMP ||
          spec.arg_types[1].id == TypeId::TIMESTAMPTZ));
    const double denom = is_temporal
                             ? (static_cast<double>(span) / 1'000'000.0)
                             : static_cast<double>(span);
    return Value::MakeFloat8(total / denom);
  }
}

Status SerializeCounterState(const AggregateExecSpec& /*spec*/,
                             const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const CounterState*>(state);
  const uint8_t non_fin = st->saw_non_finite ? 1u : 0u;
  AppendPod(out, non_fin);
  const uint64_t count = static_cast<uint64_t>(st->points.size());
  AppendPod(out, count);
  for (const CounterPoint& pt : st->points) {
    AppendPod(out, pt.ts);
    AppendPod(out, pt.val);
  }
  return Status::Ok();
}

Status DeserializeCounterState(const AggregateExecSpec& /*spec*/,
                               std::string_view bytes, uint8_t* state) {
  std::string_view sv = bytes;
  auto* st = reinterpret_cast<CounterState*>(state);
  uint8_t non_fin = 0;
  uint64_t count = 0;
  if (!ReadPod(&sv, &non_fin) || !ReadPod(&sv, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COUNTER_DELTA/RATE state header truncated");
  }
  st->saw_non_finite = (non_fin != 0);
  st->points.clear();
  st->points.reserve(static_cast<size_t>(count));
  for (uint64_t i = 0; i < count; ++i) {
    CounterPoint pt;
    if (!ReadPod(&sv, &pt.ts) || !ReadPod(&sv, &pt.val)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COUNTER_DELTA/RATE state payload truncated");
    }
    st->points.push_back(pt);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. LTTB(ts, val, resolution) -> JSONB (`UNBOUNDED_PER_ROW`)
// -----------------------------------------------------------------------------

struct LttbState {
  bool has_resolution = false;
  int32_t resolution = 0;
  std::vector<CounterPoint> points;
};

Result<FunctionBindResult> ResolveLttbAgg(const AggregateFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function lttb(*) does not exist");
  }
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function lttb expects 3 arguments, got {}",
                          input.args.size());
  }

  const LogicalType& ts_t = input.args[0].type;
  const LogicalType& val_t = input.args[1].type;
  const LogicalType& res_t = input.args[2].type;

  const bool valid_res = (res_t.id == TypeId::INT4 || res_t.id == TypeId::INT8 ||
                          res_t.id == TypeId::SQL_NULL);
  if (!IsTimeSeriesTimeArg(ts_t.id) || !IsTimeSeriesNumericArg(val_t.id) ||
      !valid_res) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function lttb({}, {}, {}) does not exist",
                          ts_t.Name(), val_t.Name(), res_t.Name());
  }

  const LogicalType resolved_ts =
      (ts_t.id == TypeId::INT4 || ts_t.id == TypeId::SQL_NULL)
          ? LogicalType{TypeId::INT8}
          : ts_t;

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {BoundArgAction::CastAndPropagate(resolved_ts),
                      BoundArgAction::CastAndPropagate(
                          LogicalType{TypeId::FLOAT8}),
                      BoundArgAction::CastAndPropagate(
                          LogicalType{TypeId::INT4})},
  };
}

void InitLttbState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) LttbState{};
}

void DestroyLttbState(const AggregateExecSpec& /*spec*/,
                      uint8_t* state) noexcept {
  reinterpret_cast<LttbState*>(state)->~LttbState();
}

uint64_t DynamicBytesLttbState(const AggregateExecSpec& /*spec*/,
                               const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const LttbState*>(state);
  return static_cast<uint64_t>(st->points.capacity()) * sizeof(CounterPoint);
}

Status UpdateLttbState(const AggregateExecSpec& /*spec*/,
                       const std::vector<const Vector*>& arg_vecs,
                       size_t row_idx, uint8_t* state) {
  if (arg_vecs.size() != 3 || arg_vecs[0] == nullptr ||
      arg_vecs[1] == nullptr || arg_vecs[2] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "LTTB missing argument vectors");
  }

  if (arg_vecs[0]->IsNull(row_idx) || arg_vecs[1]->IsNull(row_idx) ||
      arg_vecs[2]->IsNull(row_idx)) {
    return Status::Ok();
  }

  const double val = arg_vecs[1]->GetFloat8(row_idx);
  if (!std::isfinite(val)) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "lttb does not accept NaN or Infinity values");
  }

  const int32_t res = arg_vecs[2]->GetInt4(row_idx);
  if (res < kMinLttbResolution || res > kMaxLttbResolution) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "lttb resolution {} must be between {} and {}", res, kMinLttbResolution,
        kMaxLttbResolution);
  }

  auto* st = reinterpret_cast<LttbState*>(state);
  if (!st->has_resolution) {
    st->has_resolution = true;
    st->resolution = res;
  } else if (st->resolution != res) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "lttb resolution must be constant within a group");
  }

  st->points.push_back(CounterPoint{
      .ts = ReadTimeKeyInt64(*arg_vecs[0], row_idx),
      .val = val,
  });
  return Status::Ok();
}

Status CombineLttbState(const AggregateExecSpec& /*spec*/,
                        const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const LttbState*>(src_state);
  auto* dst = reinterpret_cast<LttbState*>(dst_state);

  if (src->has_resolution) {
    if (!dst->has_resolution) {
      dst->has_resolution = true;
      dst->resolution = src->resolution;
    } else if (dst->resolution != src->resolution) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "lttb resolution must be constant within a group");
    }
  }

  if (!src->points.empty()) {
    dst->points.insert(dst->points.end(), src->points.begin(),
                       src->points.end());
  }
  return Status::Ok();
}

Result<Value> FinalizeLttbState(const AggregateExecSpec& spec,
                                const uint8_t* state) {
  const auto* st = reinterpret_cast<const LttbState*>(state);
  if (st->points.empty() || !st->has_resolution) {
    return Value::Null(LogicalType{TypeId::JSONB});
  }

  // Copy & sort deterministically without mutating `const state`.
  std::vector<CounterPoint> sorted = st->points;
  std::sort(sorted.begin(), sorted.end(),
            [](const CounterPoint& a, const CounterPoint& b) noexcept {
              if (a.ts != b.ts) {
                return a.ts < b.ts;
              }
              return a.val < b.val;
            });

  const size_t n = sorted.size();
  const size_t threshold = static_cast<size_t>(st->resolution);
  std::vector<CounterPoint> selected;

  if (n <= threshold) {
    selected = std::move(sorted);
  } else if (threshold == 2) {
    selected.push_back(sorted.front());
    selected.push_back(sorted.back());
  } else {
    // Sveinn Steinarsson's Largest-Triangle-Three-Buckets algorithm.
    selected.reserve(threshold);
    selected.push_back(sorted.front());

    const int64_t ts0 = sorted.front().ts;
    auto norm_x = [ts0](int64_t ts) noexcept -> double {
      return static_cast<double>(static_cast<Int128>(ts) -
                                 static_cast<Int128>(ts0));
    };

    const double every =
        static_cast<double>(n - 2) / static_cast<double>(threshold - 2);
    size_t a_idx = 0;

    for (size_t i = 0; i < threshold - 2; ++i) {
      // Average point of next bucket `i + 1` (or final point for last middle
      // bucket).
      size_t avg_start =
          static_cast<size_t>(std::floor(static_cast<double>(i + 1) * every)) +
          1;
      size_t avg_end =
          static_cast<size_t>(std::floor(static_cast<double>(i + 2) * every)) +
          1;
      avg_start = std::min(avg_start, n - 1);
      avg_end = std::min(avg_end, n);

      double avg_x = 0.0;
      double avg_y = 0.0;
      if (avg_end > avg_start) {
        for (size_t j = avg_start; j < avg_end; ++j) {
          avg_x += norm_x(sorted[j].ts);
          avg_y += sorted[j].val;
        }
        const double inv_len = 1.0 / static_cast<double>(avg_end - avg_start);
        avg_x *= inv_len;
        avg_y *= inv_len;
      } else {
        avg_x = norm_x(sorted.back().ts);
        avg_y = sorted.back().val;
      }

      // Range of current bucket `i` inside `[1, n - 1)`.
      size_t range_off =
          static_cast<size_t>(std::floor(static_cast<double>(i) * every)) + 1;
      size_t range_to =
          static_cast<size_t>(std::floor(static_cast<double>(i + 1) * every)) +
          1;
      range_off = std::min(range_off, n - 2);
      range_to = std::min(std::max(range_to, range_off + 1), n - 1);

      const double ax = norm_x(sorted[a_idx].ts);
      const double ay = sorted[a_idx].val;

      double max_area = -1.0;
      size_t best_idx = range_off;
      for (size_t j = range_off; j < range_to; ++j) {
        const double px = norm_x(sorted[j].ts);
        const double py = sorted[j].val;
        const double area =
            std::fabs((ax - avg_x) * (py - ay) - (ax - px) * (avg_y - ay));
        if (area > max_area) {
          max_area = area;
          best_idx = j;
        }
      }

      selected.push_back(sorted[best_idx]);
      a_idx = best_idx;
    }

    selected.push_back(sorted.back());
  }

  // Encode selected points as canonical Binary JSONB `[[ts, val], ...]`.
  const TypeId ts_tid =
      spec.arg_types.empty() ? TypeId::INT8 : spec.arg_types[0].id;
  std::vector<jsonb::JsonbNode> json_rows;
  json_rows.reserve(selected.size());

  for (const CounterPoint& pt : selected) {
    std::vector<jsonb::JsonbNode> pair;
    pair.reserve(2);

    if (ts_tid == TypeId::TIMESTAMP) {
      pair.push_back(
          jsonb::JsonbNode::MakeString(Value::MakeTimestamp(pt.ts).ToPgText()));
    } else if (ts_tid == TypeId::TIMESTAMPTZ) {
      pair.push_back(jsonb::JsonbNode::MakeString(
          Value::MakeTimestampTz(pt.ts).ToPgText(spec.timezone)));
    } else {
      auto ts_num = jsonb::ParseJsonbNumber(std::to_string(pt.ts));
      if (!ts_num.ok()) {
        return ts_num.status();
      }
      pair.push_back(jsonb::JsonbNode::MakeNumber(std::move(ts_num).value()));
    }

    const double clean_val = (pt.val == 0.0) ? 0.0 : pt.val;
    const std::string val_txt = Value::MakeFloat8(clean_val).ToPgText();
    auto val_num = jsonb::ParseJsonbNumber(val_txt);
    if (!val_num.ok()) {
      return val_num.status();
    }
    pair.push_back(jsonb::JsonbNode::MakeNumber(std::move(val_num).value()));

    json_rows.push_back(jsonb::JsonbNode::MakeArray(std::move(pair)));
  }

  std::string bin =
      jsonb::EncodeNodeToBinary(jsonb::JsonbNode::MakeArray(std::move(json_rows)));
  return Value::MakeJsonb(std::move(bin));
}

Status SerializeLttbState(const AggregateExecSpec& /*spec*/,
                          const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const LttbState*>(state);
  const uint8_t has_res = st->has_resolution ? 1u : 0u;
  AppendPod(out, has_res);
  AppendPod(out, st->resolution);
  const uint64_t count = static_cast<uint64_t>(st->points.size());
  AppendPod(out, count);
  for (const CounterPoint& pt : st->points) {
    AppendPod(out, pt.ts);
    AppendPod(out, pt.val);
  }
  return Status::Ok();
}

Status DeserializeLttbState(const AggregateExecSpec& /*spec*/,
                            std::string_view bytes, uint8_t* state) {
  std::string_view sv = bytes;
  auto* st = reinterpret_cast<LttbState*>(state);
  uint8_t has_res = 0;
  int32_t res = 0;
  uint64_t count = 0;
  if (!ReadPod(&sv, &has_res) || !ReadPod(&sv, &res) || !ReadPod(&sv, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "LTTB state header truncated");
  }
  st->has_resolution = (has_res != 0);
  st->resolution = res;
  st->points.clear();
  st->points.reserve(static_cast<size_t>(count));
  for (uint64_t i = 0; i < count; ++i) {
    CounterPoint pt;
    if (!ReadPod(&sv, &pt.ts) || !ReadPod(&sv, &pt.val)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "LTTB state payload truncated");
    }
    st->points.push_back(pt);
  }
  return Status::Ok();
}

}  // namespace

void RegisterAggTimeSeriesBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "first",
      .explain_name = "FIRST",
      .aliases = {"arg_min"},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(FirstLastState),
      .state_align = alignof(FirstLastState),
      .resolve = &ResolveFirstLastAgg,
      .init = &InitFirstLastState,
      .update = &UpdateFirstLastState<true>,
      .combine = &CombineFirstLastState<true>,
      .finalize = &FinalizeFirstLastState,
      .destroy = &DestroyFirstLastState,
      .serialize = &SerializeFirstLastState,
      .deserialize = &DeserializeFirstLastState,
      .dynamic_bytes = &DynamicBytesFirstLastState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateFirstLastBatch<true>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "last",
      .explain_name = "LAST",
      .aliases = {"arg_max"},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(FirstLastState),
      .state_align = alignof(FirstLastState),
      .resolve = &ResolveFirstLastAgg,
      .init = &InitFirstLastState,
      .update = &UpdateFirstLastState<false>,
      .combine = &CombineFirstLastState<false>,
      .finalize = &FinalizeFirstLastState,
      .destroy = &DestroyFirstLastState,
      .serialize = &SerializeFirstLastState,
      .deserialize = &DeserializeFirstLastState,
      .dynamic_bytes = &DynamicBytesFirstLastState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateFirstLastBatch<false>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "counter_delta",
      .explain_name = "COUNTER_DELTA",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(CounterState),
      .state_align = alignof(CounterState),
      .resolve = &ResolveCounterAgg,
      .init = &InitCounterState,
      .update = &UpdateCounterState,
      .combine = &CombineCounterState,
      .finalize = &FinalizeCounterState<false>,
      .destroy = &DestroyCounterState,
      .serialize = &SerializeCounterState,
      .deserialize = &DeserializeCounterState,
      .dynamic_bytes = &DynamicBytesCounterState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "rate",
      .explain_name = "RATE",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(CounterState),
      .state_align = alignof(CounterState),
      .resolve = &ResolveCounterAgg,
      .init = &InitCounterState,
      .update = &UpdateCounterState,
      .combine = &CombineCounterState,
      .finalize = &FinalizeCounterState<true>,
      .destroy = &DestroyCounterState,
      .serialize = &SerializeCounterState,
      .deserialize = &DeserializeCounterState,
      .dynamic_bytes = &DynamicBytesCounterState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "lttb",
      .explain_name = "LTTB",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .allow_star = false,
      .state_size = sizeof(LttbState),
      .state_align = alignof(LttbState),
      .resolve = &ResolveLttbAgg,
      .init = &InitLttbState,
      .update = &UpdateLttbState,
      .combine = &CombineLttbState,
      .finalize = &FinalizeLttbState,
      .destroy = &DestroyLttbState,
      .serialize = &SerializeLttbState,
      .deserialize = &DeserializeLttbState,
      .dynamic_bytes = &DynamicBytesLttbState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });
}

}  // namespace rocksql::function_detail
