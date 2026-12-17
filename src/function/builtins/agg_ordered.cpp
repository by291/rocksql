// =============================================================================
// function/builtins/agg_ordered.cpp — Ordered, Boolean & Selection Aggregates
// =============================================================================
//
// Self-contained metadata, type resolution, scalar/batch state lifecycle, and
// spill serialization for:
//   - `MIN` & `MAX` (all ordered SQL types, bounded per-group heap tracking)
//   - `BOOL_AND` (alias `EVERY`) & `BOOL_OR`
//   - `ANY_VALUE` (PostgreSQL 16 standard, O(1) first-non-NULL selection)
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/types/vector_codec.hpp"
#include "common/vector/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/builtins/agg_internal.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

// Unsigned byte comparison guarding `min_len > 0` before `std::memcmp` so
// empty `std::string_view`s with `data() == nullptr` never trigger UB.
[[nodiscard]] inline int CompareUnsignedBytesSafe(std::string_view a,
                                                  std::string_view b) noexcept {
  const size_t min_len = std::min(a.size(), b.size());
  if (min_len > 0) {
    const int cmp = std::memcmp(a.data(), b.data(), min_len);
    if (cmp != 0) {
      return (cmp < 0) ? -1 : 1;
    }
  }
  return (a.size() < b.size()) ? -1 : ((a.size() > b.size()) ? 1 : 0);
}

// -----------------------------------------------------------------------------
// 1. MIN & MAX (All Ordered SQL Scalar & Composite Types)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveMinMaxAgg(const AggregateFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const LogicalType& arg_type = input.args[0].type;
  if (arg_type.id == TypeId::INVALID ||
      (arg_type.id != TypeId::SQL_NULL && !arg_type.IsOrderable())) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + std::string(input.func_name) + "(" +
                             arg_type.Name() + ") does not exist");
  }
  return FunctionBindResult{.return_type = arg_type};
}

struct MinMaxState {
  std::optional<Value> val;
};

uint64_t DynamicBytesMinMaxState(const AggregateExecSpec& /*spec*/,
                                 const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const MinMaxState*>(state);
  if (!st->val.has_value()) {
    return 0;
  }
  return EstimateValueHeapBytes(*st->val);
}

void InitMinMaxState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) MinMaxState{};
}

void DestroyMinMaxState(const AggregateExecSpec& /*spec*/,
                        uint8_t* state) noexcept {
  reinterpret_cast<MinMaxState*>(state)->~MinMaxState();
}

template <bool IsMin>
Status UpdateMinMaxState(const AggregateExecSpec& /*spec*/,
                         const std::vector<const Vector*>& arg_vecs,
                         size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MIN/MAX aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<MinMaxState*>(state);
  Value v = ReadNormalizedVectorValue(*arg_vecs[0], row_idx);
  if (!st->val.has_value()) {
    st->val = std::move(v);
    return Status::Ok();
  }

  const int cmp = CompareNonNullPgValues(v, *st->val);
  if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
    st->val = std::move(v);
  }
  return Status::Ok();
}

template <bool IsMin>
Status CombineMinMaxState(const AggregateExecSpec& /*spec*/,
                          const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const MinMaxState*>(src_state);
  auto* dst = reinterpret_cast<MinMaxState*>(dst_state);
  if (!src->val.has_value()) {
    return Status::Ok();
  }
  if (!dst->val.has_value()) {
    dst->val = src->val;
    return Status::Ok();
  }

  const int cmp = CompareNonNullPgValues(*src->val, *dst->val);
  if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
    dst->val = src->val;
  }
  return Status::Ok();
}

Result<Value> FinalizeMinMaxState(const AggregateExecSpec& spec,
                                  const uint8_t* state) {
  const auto* st = reinterpret_cast<const MinMaxState*>(state);
  if (!st->val.has_value()) {
    return Value::Null(spec.return_type);
  }
  return *st->val;
}

Status SerializeMinMaxState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const MinMaxState*>(state);
  const uint8_t has_val = st->val.has_value() ? 1 : 0;
  AppendPod(out, has_val);
  if (st->val.has_value()) {
    return SerializeNonNullValue(*st->val, out);
  }
  return Status::Ok();
}

Status DeserializeMinMaxState(const AggregateExecSpec& spec,
                              std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<MinMaxState*>(state);
  uint8_t has_val = 0;
  if (!ReadPod(&data, &has_val)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeMinMaxState: truncated payload");
  }
  if (has_val == 0) {
    st->val.reset();
    return Status::Ok();
  }
  auto val_res = DeserializeNonNullValue(&data, spec.return_type);
  if (!val_res.ok()) {
    return val_res.status();
  }
  st->val = std::move(val_res).value();
  return Status::Ok();
}

template <bool IsMin>
Status UpdateMinMaxBatch(const AggregateExecSpec& /*spec*/,
                         const std::vector<const Vector*>& arg_vecs,
                         size_t input_row_count, const uint32_t* row_indices,
                         size_t count, uint8_t* const* group_states,
                         uint8_t* single_state, size_t state_offset,
                         int64_t* out_dynamic_bytes_delta) {
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MIN/MAX aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;

  auto is_better = [](int cmp) noexcept {
    return IsMin ? (cmp < 0) : (cmp > 0);
  };

  auto minmax_primitive =
      [&]<typename ElemT, bool TrackBytes = false, typename CmpFn,
          typename ExtractFn, typename MakeValFn>(
          CmpFn cmp_fn, ExtractFn extract_fn,
          const MakeValFn& make_val_fn) -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      bool found = false;
      ElemT best{};

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        const ElemT v = data[phys];
        if (!found || is_better(cmp_fn(v, best))) {
          best = v;
          found = true;
        }
      }

      if (found) {
        auto* st = reinterpret_cast<MinMaxState*>(single_state + state_offset);
        if (!st->val.has_value() ||
            is_better(cmp_fn(best, extract_fn(*st->val)))) {
          if constexpr (TrackBytes) {
            if (out_dynamic_bytes_delta != nullptr) {
              const uint64_t old_bytes =
                  st->val.has_value()
                      ? static_cast<uint64_t>(extract_fn(*st->val).size())
                      : 0;
              const uint64_t new_bytes = static_cast<uint64_t>(best.size());
              *out_dynamic_bytes_delta += static_cast<int64_t>(new_bytes) -
                                          static_cast<int64_t>(old_bytes);
            }
          }
          st->val = make_val_fn(best);
        }
      }
      return Status::Ok();
    }

    int64_t batch_delta = 0;
    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      auto* st = reinterpret_cast<MinMaxState*>(group_states[i] + state_offset);
      const ElemT v = data[phys];
      if (!st->val.has_value() || is_better(cmp_fn(v, extract_fn(*st->val)))) {
        if constexpr (TrackBytes) {
          if (out_dynamic_bytes_delta != nullptr) {
            const uint64_t old_bytes =
                st->val.has_value()
                    ? static_cast<uint64_t>(extract_fn(*st->val).size())
                    : 0;
            const uint64_t new_bytes = static_cast<uint64_t>(v.size());
            batch_delta += static_cast<int64_t>(new_bytes) -
                           static_cast<int64_t>(old_bytes);
          }
        }
        st->val = make_val_fn(v);
      }
    }
    if constexpr (TrackBytes) {
      if (out_dynamic_bytes_delta != nullptr && batch_delta != 0) {
        *out_dynamic_bytes_delta += batch_delta;
      }
    }
    return Status::Ok();
  };

  auto cmp_ordered = [](auto a, auto b) noexcept -> int {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  };

  switch (vec.type().id) {
    case TypeId::BOOLEAN:
      return minmax_primitive.template operator()<uint8_t>(
          [](uint8_t a, uint8_t b) noexcept {
            const int ba = (a != 0) ? 1 : 0;
            const int bb = (b != 0) ? 1 : 0;
            return ba - bb;
          },
          [](const Value& v) {
            return static_cast<uint8_t>(v.GetBool() ? 1 : 0);
          },
          [](uint8_t b) { return Value::MakeBool(b != 0); });

    case TypeId::INT4:
      return minmax_primitive.template operator()<int32_t>(
          cmp_ordered, [](const Value& v) { return v.GetInt4(); },
          [](int32_t x) { return Value::MakeInt4(x); });

    case TypeId::DATE:
      return minmax_primitive.template operator()<int32_t>(
          cmp_ordered, [](const Value& v) { return v.GetDate(); },
          [](int32_t x) { return Value::MakeDate(x); });

    case TypeId::INT8:
      return minmax_primitive.template operator()<int64_t>(
          cmp_ordered, [](const Value& v) { return v.GetInt8(); },
          [](int64_t x) { return Value::MakeInt8(x); });

    case TypeId::TIMESTAMP:
      return minmax_primitive.template operator()<int64_t>(
          cmp_ordered, [](const Value& v) { return v.GetTimestamp(); },
          [](int64_t x) { return Value::MakeTimestamp(x); });

    case TypeId::TIMESTAMPTZ:
      return minmax_primitive.template operator()<int64_t>(
          cmp_ordered, [](const Value& v) { return v.GetTimestampTz(); },
          [](int64_t x) { return Value::MakeTimestampTz(x); });

    case TypeId::FLOAT8:
      return minmax_primitive.template operator()<double>(
          CompareFloat8Pg, [](const Value& v) { return v.GetFloat8(); },
          [](double x) { return Value::MakeFloat8(x); });

    case TypeId::NUMERIC: {
      const LogicalType num_t = NormalizeNumericSpec(vec.type());
      return minmax_primitive.template operator()<Int128>(
          cmp_ordered, [](const Value& v) { return v.GetNumeric(); },
          [num_t](Int128 x) {
            return Value::MakeNumeric(x, num_t.precision, num_t.scale);
          });
    }

    case TypeId::INTERVAL:
      return minmax_primitive.template operator()<PgInterval>(
          ComparePgInterval, [](const Value& v) { return v.GetInterval(); },
          [](const PgInterval& x) { return Value::MakeInterval(x); });

    case TypeId::UUID:
      return minmax_primitive.template operator()<PgUuid>(
          ComparePgUuid, [](const Value& v) { return v.GetUuid(); },
          [](const PgUuid& x) { return Value::MakeUuid(x); });

    case TypeId::TEXT:
      return minmax_primitive.template operator()<std::string_view, true>(
          CompareUnsignedBytesSafe,
          [](const Value& v) -> std::string_view { return v.GetText(); },
          [](std::string_view sv) { return Value::MakeText(std::string(sv)); });

    case TypeId::BYTEA:
      return minmax_primitive.template operator()<std::string_view, true>(
          CompareUnsignedBytesSafe,
          [](const Value& v) -> std::string_view { return v.GetBytea(); },
          [](std::string_view sv) {
            return Value::MakeBytea(std::string(sv));
          });

    case TypeId::JSONB:
      return minmax_primitive.template operator()<std::string_view, true>(
          jsonb::CompareBinary,
          [](const Value& v) -> std::string_view { return v.GetJsonb(); },
          [](std::string_view sv) {
            return Value::MakeJsonb(std::string(sv));
          });

    case TypeId::VECTOR: {
      const uint16_t dim = arg_vecs[0]->type().vector_dim;
      return minmax_primitive.template operator()<std::string_view, true>(
          vector_codec::CompareVectorBytes,
          [](const Value& v) -> std::string_view { return v.GetVectorBytes(); },
          [dim](std::string_view sv) {
            return Value::MakeVector(std::string(sv), dim);
          });
    }

    case TypeId::GEOMETRY: {
      const GeometrySubtype sub = arg_vecs[0]->type().GeomSubtype();
      const int32_t srid = arg_vecs[0]->type().GeomSrid();
      return minmax_primitive.template operator()<std::string_view, true>(
          geometry_codec::CompareGeometryBytes,
          [](const Value& v) -> std::string_view {
            return v.GetGeometryBytes();
          },
          [sub, srid](std::string_view sv) {
            return Value::MakeGeometry(std::string(sv), sub, srid);
          });
    }

    case TypeId::JSONPATH:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "MIN/MAX does not exist for type JSONPATH");

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      const bool track_delta = (out_dynamic_bytes_delta != nullptr);
      int64_t batch_delta = 0;
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        if (!all_valid && !fmt.IsValid(sel[r])) {
          continue;
        }
        auto* st = reinterpret_cast<MinMaxState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        Value v = vec.GetValue(r);
        if (!st->val.has_value() ||
            is_better(CompareNonNullPgValues(v, *st->val))) {
          if (track_delta) {
            const uint64_t old_bytes =
                st->val.has_value() ? EstimateValueHeapBytes(*st->val) : 0;
            const uint64_t new_bytes = EstimateValueHeapBytes(v);
            batch_delta += static_cast<int64_t>(new_bytes) -
                           static_cast<int64_t>(old_bytes);
          }
          st->val = std::move(v);
        }
      }
      if (track_delta && batch_delta != 0) {
        *out_dynamic_bytes_delta += batch_delta;
      }
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Ok();
  }
  return Status::Ok();
}

template <bool IsMin>
Status CombineMinMaxBatch(const AggregateExecSpec& /*spec*/,
                          const uint8_t* const* src_group_states,
                          uint8_t* const* dst_group_states, size_t count,
                          size_t state_offset,
                          int64_t* out_dynamic_bytes_delta) {
  if (count == 0) {
    return Status::Ok();
  }
  const bool track_delta = (out_dynamic_bytes_delta != nullptr);
  int64_t batch_delta = 0;

  for (size_t i = 0; i < count; ++i) {
    const auto* src = reinterpret_cast<const MinMaxState*>(src_group_states[i] +
                                                           state_offset);
    if (!src->val.has_value()) {
      continue;
    }
    auto* dst =
        reinterpret_cast<MinMaxState*>(dst_group_states[i] + state_offset);
    if (!dst->val.has_value()) {
      if (track_delta) {
        batch_delta += static_cast<int64_t>(EstimateValueHeapBytes(*src->val));
      }
      dst->val = src->val;
      continue;
    }
    const int cmp = CompareNonNullPgValues(*src->val, *dst->val);
    if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
      if (track_delta) {
        const uint64_t old_bytes = EstimateValueHeapBytes(*dst->val);
        const uint64_t new_bytes = EstimateValueHeapBytes(*src->val);
        batch_delta +=
            static_cast<int64_t>(new_bytes) - static_cast<int64_t>(old_bytes);
      }
      dst->val = src->val;
    }
  }

  if (track_delta && batch_delta != 0) {
    *out_dynamic_bytes_delta += batch_delta;
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. BOOL_AND (alias EVERY) & BOOL_OR
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveBoolAgg(const AggregateFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const LogicalType& arg_type = input.args[0].type;
  if (arg_type.id == TypeId::SQL_NULL && input.args[0].has_unresolved_param) {
    return FunctionBindResult{.return_type = LogicalType{TypeId::SQL_NULL}};
  }
  if (arg_type.id != TypeId::BOOLEAN && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + std::string(input.func_name) + "(" +
                             arg_type.Name() + ") does not exist");
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {BoundArgAction::Cast(LogicalType{TypeId::BOOLEAN})},
  };
}

struct BoolAggState {
  bool has_value = false;
  bool acc = false;
};

void InitBoolAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) BoolAggState{};
}

template <bool IsAnd>
Status UpdateBoolAggState(const AggregateExecSpec& /*spec*/,
                          const std::vector<const Vector*>& arg_vecs,
                          size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BOOL_AND/BOOL_OR aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<BoolAggState*>(state);
  const bool v = arg_vecs[0]->GetBool(row_idx);
  if (!st->has_value) {
    st->acc = v;
    st->has_value = true;
  } else {
    st->acc = IsAnd ? (st->acc && v) : (st->acc || v);
  }
  return Status::Ok();
}

template <bool IsAnd>
Status CombineBoolAggState(const AggregateExecSpec& /*spec*/,
                           const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const BoolAggState*>(src_state);
  auto* dst = reinterpret_cast<BoolAggState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }
  if (!dst->has_value) {
    *dst = *src;
    return Status::Ok();
  }

  dst->acc = IsAnd ? (dst->acc && src->acc) : (dst->acc || src->acc);
  return Status::Ok();
}

Result<Value> FinalizeBoolAggState(const AggregateExecSpec& spec,
                                   const uint8_t* state) {
  const auto* st = reinterpret_cast<const BoolAggState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return Value::MakeBool(st->acc);
}

Status SerializeBoolAggState(const AggregateExecSpec& /*spec*/,
                             const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const BoolAggState*>(state);
  const uint8_t flags =
      static_cast<uint8_t>((st->has_value ? 1u : 0u) | (st->acc ? 2u : 0u));
  AppendPod(out, flags);
  return Status::Ok();
}

Status DeserializeBoolAggState(const AggregateExecSpec& /*spec*/,
                               std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<BoolAggState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &flags)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeBoolAggState: truncated payload");
  }
  st->has_value = (flags & 1u) != 0;
  st->acc = (flags & 2u) != 0;
  return Status::Ok();
}

template <bool IsAnd>
Status UpdateBoolAggBatch(const AggregateExecSpec& /*spec*/,
                          const std::vector<const Vector*>& arg_vecs,
                          size_t input_row_count, const uint32_t* row_indices,
                          size_t count, uint8_t* const* group_states,
                          uint8_t* single_state, size_t state_offset,
                          int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BOOL_AND/BOOL_OR aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const auto* data = fmt.GetData<uint8_t>();

  if (group_states == nullptr) {
    auto* st = reinterpret_cast<BoolAggState*>(single_state + state_offset);
    if (st->has_value && st->acc == !IsAnd) {
      return Status::Ok();
    }

    bool has_val = st->has_value;
    bool acc = has_val ? st->acc : IsAnd;

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      const bool v = (data[phys] != 0);
      has_val = true;
      if (v == !IsAnd) {
        acc = !IsAnd;
        break;
      }
    }

    st->has_value = has_val;
    st->acc = acc;
    return Status::Ok();
  }

  for (size_t i = 0; i < count; ++i) {
    const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
    const uint32_t phys = sel[r];
    if (!all_valid && !fmt.IsValid(phys)) {
      continue;
    }
    auto* st = reinterpret_cast<BoolAggState*>(group_states[i] + state_offset);
    const bool v = (data[phys] != 0);
    if (!st->has_value) {
      st->acc = v;
      st->has_value = true;
    } else {
      st->acc = IsAnd ? (st->acc && v) : (st->acc || v);
    }
  }
  return Status::Ok();
}

template <bool IsAnd>
Status CombineBoolAggBatch(const AggregateExecSpec& /*spec*/,
                           const uint8_t* const* src_group_states,
                           uint8_t* const* dst_group_states, size_t count,
                           size_t state_offset,
                           int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  for (size_t i = 0; i < count; ++i) {
    const auto* src = reinterpret_cast<const BoolAggState*>(
        src_group_states[i] + state_offset);
    if (!src->has_value) {
      continue;
    }
    auto* dst =
        reinterpret_cast<BoolAggState*>(dst_group_states[i] + state_offset);
    if (!dst->has_value) {
      *dst = *src;
    } else {
      dst->acc = IsAnd ? (dst->acc && src->acc) : (dst->acc || src->acc);
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. ANY_VALUE (`anyelement -> anyelement`, PostgreSQL 16 standard)
// -----------------------------------------------------------------------------

LogicalType HintForwardExpected(size_t /*arg_idx*/, size_t /*total_args*/,
                                const std::vector<BoundArgInfo>& /*bound*/,
                                const LogicalType& expected_type) noexcept {
  return expected_type;
}

Result<FunctionBindResult> ResolveAnyValueAgg(const AggregateFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  LogicalType ret_type = input.args[0].type;
  if (ret_type.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function any_value(" + ret_type.Name() + ") does not exist");
  }
  if (ret_type.id == TypeId::SQL_NULL && input.args[0].has_unresolved_param) {
    return FunctionBindResult{.return_type = LogicalType{TypeId::SQL_NULL}};
  }
  if (ret_type.id == TypeId::SQL_NULL) {
    ret_type = (input.expected_type.id != TypeId::INVALID &&
                input.expected_type.id != TypeId::SQL_NULL)
                   ? input.expected_type
                   : LogicalType{TypeId::TEXT};
    return FunctionBindResult{
        .return_type = ret_type,
        .arg_actions = {BoundArgAction::Cast(ret_type)},
    };
  }
  return FunctionBindResult{.return_type = ret_type};
}

struct AnyValueState {
  bool has_value = false;
  Value val;
  uint64_t payload_bytes = 0;
};

void InitAnyValueState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) AnyValueState{};
}

void DestroyAnyValueState(const AggregateExecSpec& /*spec*/,
                          uint8_t* state) noexcept {
  reinterpret_cast<AnyValueState*>(state)->~AnyValueState();
}

Status UpdateAnyValueState(const AggregateExecSpec& /*spec*/,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ANY_VALUE aggregate missing argument vector");
  }

  auto* st = reinterpret_cast<AnyValueState*>(state);
  const Vector& arg_vec = *arg_vecs[0];
  if (st->has_value || arg_vec.IsNull(row_idx)) {
    return Status::Ok();
  }

  st->val = ReadNormalizedVectorValue(arg_vec, row_idx);
  st->payload_bytes = EstimateValueHeapBytes(st->val);
  st->has_value = true;
  return Status::Ok();
}

Status CombineAnyValueState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const AnyValueState*>(src_state);
  auto* dst = reinterpret_cast<AnyValueState*>(dst_state);
  if (!dst->has_value && src->has_value) {
    dst->val = src->val;
    dst->payload_bytes = src->payload_bytes;
    dst->has_value = true;
  }
  return Status::Ok();
}

Result<Value> FinalizeAnyValueState(const AggregateExecSpec& spec,
                                    const uint8_t* state) {
  const auto* st = reinterpret_cast<const AnyValueState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return st->val;
}

Status SerializeAnyValueState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const AnyValueState*>(state);
  const uint8_t present = st->has_value ? 1u : 0u;
  AppendPod(out, present);
  if (st->has_value) {
    return SerializeNonNullValue(st->val, out);
  }
  return Status::Ok();
}

Status DeserializeAnyValueState(const AggregateExecSpec& spec,
                                std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<AnyValueState*>(state);
  uint8_t present = 0;
  if (!ReadPod(&data, &present)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeAnyValueState: truncated presence flag");
  }

  if (present == 0) {
    st->has_value = false;
    st->val = Value::Null(spec.return_type);
    st->payload_bytes = 0;
    return Status::Ok();
  }

  auto val_res = DeserializeNonNullValue(&data, spec.return_type);
  if (!val_res.ok()) {
    return val_res.status();
  }
  st->val = std::move(val_res).value();
  st->payload_bytes = EstimateValueHeapBytes(st->val);
  st->has_value = true;
  return Status::Ok();
}

uint64_t DynamicBytesAnyValueState(const AggregateExecSpec& /*spec*/,
                                   const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const AnyValueState*>(state);
  return st->has_value ? st->payload_bytes : 0;
}

Status UpdateAnyValueBatch(const AggregateExecSpec& /*spec*/,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t input_row_count, const uint32_t* row_indices,
                           size_t count, uint8_t* const* group_states,
                           uint8_t* single_state, size_t state_offset,
                           int64_t* out_dynamic_bytes_delta) {
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ANY_VALUE aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  if (group_states == nullptr) {
    auto* st = reinterpret_cast<AnyValueState*>(single_state + state_offset);
    if (st->has_value) {
      return Status::Ok();
    }

    UnifiedVectorFormat fmt;
    vec.ToUnifiedFormat(input_row_count, &fmt);
    const uint32_t* sel = fmt.sel;
    const bool all_valid = fmt.all_valid;

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      if (!all_valid && !fmt.IsValid(sel[r])) {
        continue;
      }
      st->val = ReadNormalizedVectorValue(vec, r);
      st->payload_bytes = EstimateValueHeapBytes(st->val);
      st->has_value = true;
      if (out_dynamic_bytes_delta != nullptr && st->payload_bytes > 0) {
        *out_dynamic_bytes_delta += static_cast<int64_t>(st->payload_bytes);
      }
      return Status::Ok();
    }
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;

  auto any_fixed = [&]<typename ElemT, typename MakeValFn>(
                       const MakeValFn& make_val_fn) -> Status {
    const auto* data = fmt.GetData<ElemT>();
    for (size_t i = 0; i < count; ++i) {
      auto* st =
          reinterpret_cast<AnyValueState*>(group_states[i] + state_offset);
      if (st->has_value) {
        continue;
      }
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      st->val = make_val_fn(data[phys]);
      st->payload_bytes = 0;
      st->has_value = true;
    }
    return Status::Ok();
  };

  auto any_varlen = [&]<typename MakeValFn>(MakeValFn make_val_fn) -> Status {
    const auto* data = fmt.GetData<std::string_view>();
    int64_t delta = 0;
    for (size_t i = 0; i < count; ++i) {
      auto* st =
          reinterpret_cast<AnyValueState*>(group_states[i] + state_offset);
      if (st->has_value) {
        continue;
      }
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      const std::string_view sv = data[phys];
      st->val = make_val_fn(sv);
      st->payload_bytes = static_cast<uint64_t>(sv.size());
      st->has_value = true;
      delta += static_cast<int64_t>(st->payload_bytes);
    }
    if (out_dynamic_bytes_delta != nullptr && delta != 0) {
      *out_dynamic_bytes_delta += delta;
    }
    return Status::Ok();
  };

  switch (vec.type().id) {
    case TypeId::BOOLEAN:
      return any_fixed.template operator()<uint8_t>(
          [](uint8_t b) { return Value::MakeBool(b != 0); });

    case TypeId::INT4:
      return any_fixed.template operator()<int32_t>(
          [](int32_t x) { return Value::MakeInt4(x); });

    case TypeId::DATE:
      return any_fixed.template operator()<int32_t>(
          [](int32_t x) { return Value::MakeDate(x); });

    case TypeId::INT8:
      return any_fixed.template operator()<int64_t>(
          [](int64_t x) { return Value::MakeInt8(x); });

    case TypeId::TIMESTAMP:
      return any_fixed.template operator()<int64_t>(
          [](int64_t x) { return Value::MakeTimestamp(x); });

    case TypeId::TIMESTAMPTZ:
      return any_fixed.template operator()<int64_t>(
          [](int64_t x) { return Value::MakeTimestampTz(x); });

    case TypeId::FLOAT8:
      return any_fixed.template operator()<double>(
          [](double x) { return Value::MakeFloat8(x); });

    case TypeId::NUMERIC: {
      const LogicalType num_t = NormalizeNumericSpec(vec.type());
      return any_fixed.template operator()<Int128>([num_t](Int128 x) {
        return Value::MakeNumeric(x, num_t.precision, num_t.scale);
      });
    }

    case TypeId::INTERVAL:
      return any_fixed.template operator()<PgInterval>(
          [](const PgInterval& x) { return Value::MakeInterval(x); });

    case TypeId::UUID:
      return any_fixed.template operator()<PgUuid>(
          [](const PgUuid& x) { return Value::MakeUuid(x); });

    case TypeId::TEXT:
      return any_varlen(
          [](std::string_view sv) { return Value::MakeText(std::string(sv)); });

    case TypeId::BYTEA:
      return any_varlen([](std::string_view sv) {
        return Value::MakeBytea(std::string(sv));
      });

    case TypeId::JSONB:
      return any_varlen([](std::string_view sv) {
        return Value::MakeJsonb(std::string(sv));
      });

    case TypeId::JSONPATH:
      return any_varlen([](std::string_view sv) {
        return Value::MakeJsonpath(std::string(sv));
      });

    case TypeId::VECTOR: {
      const uint16_t dim = arg_vecs[0]->type().vector_dim;
      return any_varlen([dim](std::string_view sv) {
        return Value::MakeVector(std::string(sv), dim);
      });
    }

    case TypeId::GEOMETRY: {
      const GeometrySubtype sub = arg_vecs[0]->type().GeomSubtype();
      const int32_t srid = arg_vecs[0]->type().GeomSrid();
      return any_varlen([sub, srid](std::string_view sv) {
        return Value::MakeGeometry(std::string(sv), sub, srid);
      });
    }

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      int64_t delta = 0;
      for (size_t i = 0; i < count; ++i) {
        auto* st =
            reinterpret_cast<AnyValueState*>(group_states[i] + state_offset);
        if (st->has_value) {
          continue;
        }
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        if (!all_valid && !fmt.IsValid(sel[r])) {
          continue;
        }
        st->val = vec.GetValue(r);
        st->payload_bytes = EstimateValueHeapBytes(st->val);
        st->has_value = true;
        delta += static_cast<int64_t>(st->payload_bytes);
      }
      if (out_dynamic_bytes_delta != nullptr && delta != 0) {
        *out_dynamic_bytes_delta += delta;
      }
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Ok();
  }
  return Status::Ok();
}

Status CombineAnyValueBatch(const AggregateExecSpec& /*spec*/,
                            const uint8_t* const* src_group_states,
                            uint8_t* const* dst_group_states, size_t count,
                            size_t state_offset,
                            int64_t* out_dynamic_bytes_delta) {
  if (count == 0) {
    return Status::Ok();
  }

  int64_t delta = 0;
  for (size_t i = 0; i < count; ++i) {
    auto* dst =
        reinterpret_cast<AnyValueState*>(dst_group_states[i] + state_offset);
    if (dst->has_value) {
      continue;
    }
    const auto* src = reinterpret_cast<const AnyValueState*>(
        src_group_states[i] + state_offset);
    if (!src->has_value) {
      continue;
    }
    dst->val = src->val;
    dst->payload_bytes = src->payload_bytes;
    dst->has_value = true;
    delta += static_cast<int64_t>(dst->payload_bytes);
  }
  if (out_dynamic_bytes_delta != nullptr && delta != 0) {
    *out_dynamic_bytes_delta += delta;
  }
  return Status::Ok();
}

}  // namespace

void RegisterAggOrderedBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "min",
      .explain_name = "MIN",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(MinMaxState),
      .state_align = alignof(MinMaxState),
      .resolve = &ResolveMinMaxAgg,
      .init = &InitMinMaxState,
      .update = &UpdateMinMaxState</*IsMin=*/true>,
      .combine = &CombineMinMaxState</*IsMin=*/true>,
      .finalize = &FinalizeMinMaxState,
      .destroy = &DestroyMinMaxState,
      .serialize = &SerializeMinMaxState,
      .deserialize = &DeserializeMinMaxState,
      .dynamic_bytes = &DynamicBytesMinMaxState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateMinMaxBatch</*IsMin=*/true>,
      .combine_batch = &CombineMinMaxBatch</*IsMin=*/true>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "max",
      .explain_name = "MAX",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(MinMaxState),
      .state_align = alignof(MinMaxState),
      .resolve = &ResolveMinMaxAgg,
      .init = &InitMinMaxState,
      .update = &UpdateMinMaxState</*IsMin=*/false>,
      .combine = &CombineMinMaxState</*IsMin=*/false>,
      .finalize = &FinalizeMinMaxState,
      .destroy = &DestroyMinMaxState,
      .serialize = &SerializeMinMaxState,
      .deserialize = &DeserializeMinMaxState,
      .dynamic_bytes = &DynamicBytesMinMaxState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateMinMaxBatch</*IsMin=*/false>,
      .combine_batch = &CombineMinMaxBatch</*IsMin=*/false>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "bool_and",
      .explain_name = "BOOL_AND",
      .aliases = {"every"},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(BoolAggState),
      .state_align = alignof(BoolAggState),
      .arg_hint = &HintAllBool,
      .resolve = &ResolveBoolAgg,
      .init = &InitBoolAggState,
      .update = &UpdateBoolAggState</*IsAnd=*/true>,
      .combine = &CombineBoolAggState</*IsAnd=*/true>,
      .finalize = &FinalizeBoolAggState,
      .destroy = nullptr,
      .serialize = &SerializeBoolAggState,
      .deserialize = &DeserializeBoolAggState,
      .dynamic_growth = AggDynamicGrowthKind::NONE,
      .update_batch = &UpdateBoolAggBatch</*IsAnd=*/true>,
      .combine_batch = &CombineBoolAggBatch</*IsAnd=*/true>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "bool_or",
      .explain_name = "BOOL_OR",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(BoolAggState),
      .state_align = alignof(BoolAggState),
      .arg_hint = &HintAllBool,
      .resolve = &ResolveBoolAgg,
      .init = &InitBoolAggState,
      .update = &UpdateBoolAggState</*IsAnd=*/false>,
      .combine = &CombineBoolAggState</*IsAnd=*/false>,
      .finalize = &FinalizeBoolAggState,
      .destroy = nullptr,
      .serialize = &SerializeBoolAggState,
      .deserialize = &DeserializeBoolAggState,
      .dynamic_growth = AggDynamicGrowthKind::NONE,
      .update_batch = &UpdateBoolAggBatch</*IsAnd=*/false>,
      .combine_batch = &CombineBoolAggBatch</*IsAnd=*/false>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "any_value",
      .explain_name = "ANY_VALUE",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(AnyValueState),
      .state_align = alignof(AnyValueState),
      .arg_hint = &HintForwardExpected,
      .resolve = &ResolveAnyValueAgg,
      .init = &InitAnyValueState,
      .update = &UpdateAnyValueState,
      .combine = &CombineAnyValueState,
      .finalize = &FinalizeAnyValueState,
      .destroy = &DestroyAnyValueState,
      .serialize = &SerializeAnyValueState,
      .deserialize = &DeserializeAnyValueState,
      .dynamic_bytes = &DynamicBytesAnyValueState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateAnyValueBatch,
      .combine_batch = &CombineAnyValueBatch,
  });
}

}  // namespace rocksql::function_detail
