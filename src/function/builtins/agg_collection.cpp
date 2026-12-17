// =============================================================================
// function/builtins/agg_collection.cpp — Collection Aggregates & Value Codec
// =============================================================================
//
// Self-contained metadata, type resolution, state lifecycle, dynamic memory
// accounting, and spill serialization for unbounded-per-row collection
// aggregates plus the shared non-NULL `Value` spill codec:
//   - `STRING_AGG(value, delimiter)`
//   - `ARRAY_AGG(expr)`
//   - Shared `EstimateValueHeapBytes`, `SerializeNonNullValue`, and
//     `DeserializeNonNullValue` (declared in `agg_internal.hpp`)
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/composite_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/builtins/agg_internal.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {

// -----------------------------------------------------------------------------
// Shared Heap-Byte Estimator & Non-NULL Value Binary Spill Codec
// -----------------------------------------------------------------------------

uint64_t EstimateValueHeapBytes(const Value& val) noexcept {
  if (val.IsNull()) {
    return 0;
  }
  switch (val.Type().id) {
    case TypeId::TEXT:
      return static_cast<uint64_t>(val.GetText().size());
    case TypeId::BYTEA:
      return static_cast<uint64_t>(val.GetBytea().size());
    case TypeId::JSONB:
      return static_cast<uint64_t>(val.GetJsonb().size());
    case TypeId::JSONPATH:
      return static_cast<uint64_t>(val.GetJsonpath().size());
    case TypeId::VECTOR:
      return static_cast<uint64_t>(val.GetVectorBytes().size());
    case TypeId::GEOMETRY:
      return static_cast<uint64_t>(val.GetGeometryBytes().size());
    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      uint64_t total = static_cast<uint64_t>(elems.capacity()) * sizeof(Value);
      for (const Value& e : elems) {
        total += EstimateValueHeapBytes(e);
      }
      return total;
    }
    case TypeId::STRUCT: {
      const auto& fields = val.GetStruct();
      uint64_t total = static_cast<uint64_t>(fields.capacity()) * sizeof(Value);
      for (const Value& f : fields) {
        total += EstimateValueHeapBytes(f);
      }
      return total;
    }
    default:
      return 0;
  }
}

Status SerializeNonNullValue(const Value& val, std::string* out) {
  const LogicalType t = val.Type();
  AppendPod(out, static_cast<uint8_t>(t.id));
  AppendPod(out, t.precision);
  AppendPod(out, t.scale);

  switch (t.id) {
    case TypeId::BOOLEAN: {
      const uint8_t b = val.GetBool() ? 1 : 0;
      AppendPod(out, b);
      return Status::Ok();
    }
    case TypeId::INT4:
      AppendPod(out, val.GetInt4());
      return Status::Ok();
    case TypeId::DATE:
      AppendPod(out, val.GetDate());
      return Status::Ok();
    case TypeId::INT8:
      AppendPod(out, val.GetInt8());
      return Status::Ok();
    case TypeId::TIMESTAMP:
      AppendPod(out, val.GetTimestamp());
      return Status::Ok();
    case TypeId::TIMESTAMPTZ:
      AppendPod(out, val.GetTimestampTz());
      return Status::Ok();
    case TypeId::FLOAT8:
      AppendPod(out, val.GetFloat8());
      return Status::Ok();
    case TypeId::NUMERIC:
      AppendPod(out, val.GetNumeric());
      return Status::Ok();
    case TypeId::INTERVAL:
      AppendPod(out, val.GetInterval());
      return Status::Ok();
    case TypeId::UUID:
      AppendPod(out, val.GetUuid());
      return Status::Ok();
    case TypeId::TEXT:
      AppendBytes(out, val.GetText());
      return Status::Ok();
    case TypeId::BYTEA:
      AppendBytes(out, val.GetBytea());
      return Status::Ok();
    case TypeId::JSONB:
      AppendBytes(out, val.GetJsonb());
      return Status::Ok();
    case TypeId::JSONPATH:
      AppendBytes(out, val.GetJsonpath());
      return Status::Ok();
    case TypeId::VECTOR:
      AppendBytes(out, val.GetVectorBytes());
      return Status::Ok();
    case TypeId::GEOMETRY:
      AppendBytes(out, val.GetGeometryBytes());
      return Status::Ok();
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string encoded;
      EncodeCompositeCell(val, &encoded);
      AppendBytes(out, encoded);
      return Status::Ok();
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SerializeNonNullValue: unsupported NULL/INVALID");
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "SerializeNonNullValue: unknown TypeId");
}

Result<Value> DeserializeNonNullValue(std::string_view* sv,
                                      const LogicalType& expected_type) {
  uint8_t tid_raw = 0;
  uint8_t prec = 0;
  uint8_t scale = 0;
  if (!ReadPod(sv, &tid_raw) || !ReadPod(sv, &prec) || !ReadPod(sv, &scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeNonNullValue: truncated header");
  }

  const TypeId tid = static_cast<TypeId>(tid_raw);
  switch (tid) {
    case TypeId::BOOLEAN: {
      uint8_t b = 0;
      if (!ReadPod(sv, &b)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated BOOLEAN");
      }
      return Value::MakeBool(b != 0);
    }
    case TypeId::INT4: {
      int32_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated INT4");
      }
      return Value::MakeInt4(v);
    }
    case TypeId::DATE: {
      int32_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated DATE");
      }
      return Value::MakeDate(v);
    }
    case TypeId::INT8: {
      int64_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated INT8");
      }
      return Value::MakeInt8(v);
    }
    case TypeId::TIMESTAMP: {
      int64_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated TIMESTAMP");
      }
      return Value::MakeTimestamp(v);
    }
    case TypeId::TIMESTAMPTZ: {
      int64_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated TIMESTAMPTZ");
      }
      return Value::MakeTimestampTz(v);
    }
    case TypeId::FLOAT8: {
      double v = 0.0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated FLOAT8");
      }
      return Value::MakeFloat8(v);
    }
    case TypeId::NUMERIC: {
      Int128 v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated NUMERIC");
      }
      const LogicalType num_t =
          NormalizeNumericSpec(LogicalType{TypeId::NUMERIC, prec, scale});
      return Value::MakeNumeric(v, num_t.precision, num_t.scale);
    }
    case TypeId::INTERVAL: {
      PgInterval v{};
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated INTERVAL");
      }
      return Value::MakeInterval(v);
    }
    case TypeId::UUID: {
      PgUuid v{};
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated UUID");
      }
      return Value::MakeUuid(v);
    }
    case TypeId::TEXT: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated TEXT");
      }
      return Value::MakeText(std::move(s));
    }
    case TypeId::BYTEA: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated BYTEA");
      }
      return Value::MakeBytea(std::move(s));
    }
    case TypeId::JSONB: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated JSONB");
      }
      return Value::MakeJsonb(std::move(s));
    }
    case TypeId::JSONPATH: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated JSONPATH");
      }
      return Value::MakeJsonpath(std::move(s));
    }
    case TypeId::VECTOR: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated VECTOR");
      }
      return Value::MakeVector(std::move(s), expected_type.vector_dim);
    }
    case TypeId::GEOMETRY: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated GEOMETRY");
      }
      return Value::MakeGeometry(std::move(s), expected_type.GeomSubtype(),
                                 expected_type.GeomSrid());
    }
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string encoded;
      if (!ReadBytes(sv, &encoded)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "DeserializeNonNullValue: truncated composite");
      }
      if (expected_type.id != tid) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "DeserializeNonNullValue: composite type mismatch");
      }
      return DecodeCompositeCell(expected_type, encoded);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeNonNullValue: unexpected NULL/INVALID");
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "DeserializeNonNullValue: unknown TypeId");
}

namespace {

// -----------------------------------------------------------------------------
// 1. STRING_AGG(value, delimiter)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveStringAgg(const AggregateFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function string_agg expects 2 arguments, got {}",
                          input.args.size());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {BoundArgAction::Cast(LogicalType{TypeId::TEXT}),
                      BoundArgAction::Cast(LogicalType{TypeId::TEXT})},
  };
}

struct StringAggState {
  bool has_value = false;
  bool has_first_delim = false;
  std::string first_delim;
  std::string acc;
};

void InitStringAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) StringAggState{};
}

void DestroyStringAggState(const AggregateExecSpec& /*spec*/,
                           uint8_t* state) noexcept {
  reinterpret_cast<StringAggState*>(state)->~StringAggState();
}

Status UpdateStringAggState(const AggregateExecSpec& /*spec*/,
                            const std::vector<const Vector*>& arg_vecs,
                            size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "STRING_AGG aggregate missing value vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<StringAggState*>(state);
  const std::string_view val = arg_vecs[0]->GetText(row_idx);
  const Vector* delim_vec = (arg_vecs.size() > 1) ? arg_vecs[1] : nullptr;
  const bool has_delim = (delim_vec != nullptr && !delim_vec->IsNull(row_idx));

  if (!st->has_value) {
    st->acc.assign(val.data(), val.size());
    st->has_value = true;
    // Capture the delimiter from the first non-NULL row of this partial state
    // so `Combine(src, dst)` joins partition boundaries with exact fidelity.
    if (has_delim) {
      const std::string_view d = delim_vec->GetText(row_idx);
      st->first_delim.assign(d.data(), d.size());
      st->has_first_delim = true;
    }
  } else {
    if (has_delim) {
      const std::string_view d = delim_vec->GetText(row_idx);
      st->acc.append(d.data(), d.size());
    }
    st->acc.append(val.data(), val.size());
  }

  return Status::Ok();
}

Status CombineStringAggState(const AggregateExecSpec& /*spec*/,
                             const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const StringAggState*>(src_state);
  auto* dst = reinterpret_cast<StringAggState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }
  if (!dst->has_value) {
    *dst = *src;
    return Status::Ok();
  }

  if (src->has_first_delim) {
    dst->acc.append(src->first_delim);
  }
  dst->acc.append(src->acc);
  return Status::Ok();
}

Result<Value> FinalizeStringAggState(const AggregateExecSpec& spec,
                                     const uint8_t* state) {
  const auto* st = reinterpret_cast<const StringAggState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return Value::MakeText(st->acc);
}

Status SerializeStringAggState(const AggregateExecSpec& /*spec*/,
                               const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const StringAggState*>(state);
  const uint8_t flags = static_cast<uint8_t>((st->has_value ? 1u : 0u) |
                                             (st->has_first_delim ? 2u : 0u));
  AppendPod(out, flags);
  if (st->has_value) {
    if (st->has_first_delim) {
      AppendBytes(out, st->first_delim);
    }
    AppendBytes(out, st->acc);
  }
  return Status::Ok();
}

Status DeserializeStringAggState(const AggregateExecSpec& /*spec*/,
                                 std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<StringAggState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &flags)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStringAggState: truncated flags");
  }
  st->has_value = (flags & 1u) != 0;
  st->has_first_delim = (flags & 2u) != 0;
  if (!st->has_value) {
    st->first_delim.clear();
    st->acc.clear();
    return Status::Ok();
  }
  if (st->has_first_delim) {
    if (!ReadBytes(&data, &st->first_delim)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeStringAggState: truncated first_delim");
    }
  } else {
    st->first_delim.clear();
  }
  if (!ReadBytes(&data, &st->acc)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStringAggState: truncated acc");
  }
  return Status::Ok();
}

uint64_t DynamicBytesStringAggState(const AggregateExecSpec& /*spec*/,
                                    const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const StringAggState*>(state);
  return static_cast<uint64_t>(st->acc.capacity() + st->first_delim.capacity());
}

// -----------------------------------------------------------------------------
// 2. ARRAY_AGG(expr) (Collects All Elements Including NULLs; Empty -> SQL NULL)
// -----------------------------------------------------------------------------

LogicalType HintArrayAgg(size_t /*arg_idx*/, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& expected_type) noexcept {
  return (expected_type.id == TypeId::ARRAY) ? expected_type.ArrayElemType()
                                             : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveArrayAgg(const AggregateFunction& /*self*/,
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

  LogicalType elem_type = input.args[0].type;
  if (elem_type.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_agg(" + elem_type.Name() + ") does not exist");
  }
  if (elem_type.id == TypeId::SQL_NULL && input.args[0].has_unresolved_param) {
    return FunctionBindResult{.return_type = LogicalType{TypeId::SQL_NULL}};
  }

  BoundArgAction action = BoundArgAction::Keep();
  if (elem_type.id == TypeId::SQL_NULL) {
    const LogicalType elem_hint = (input.expected_type.id == TypeId::ARRAY)
                                      ? input.expected_type.ArrayElemType()
                                      : LogicalType{TypeId::INVALID};
    elem_type =
        (elem_hint.id != TypeId::INVALID && elem_hint.id != TypeId::SQL_NULL)
            ? elem_hint
            : LogicalType{TypeId::TEXT};
    action = BoundArgAction::Cast(elem_type);
  }

  const LogicalType ret_type = LogicalType::Array(elem_type);
  if (ret_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array nesting depth {} exceeds maximum {}",
                          ret_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = {std::move(action)},
  };
}

struct ArrayAggState {
  std::vector<Value> elems;
  uint64_t payload_bytes = 0;
};

void InitArrayAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) ArrayAggState{};
}

void DestroyArrayAggState(const AggregateExecSpec& /*spec*/,
                          uint8_t* state) noexcept {
  reinterpret_cast<ArrayAggState*>(state)->~ArrayAggState();
}

Status UpdateArrayAggState(const AggregateExecSpec& spec,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ARRAY_AGG aggregate missing argument vector");
  }
  auto* st = reinterpret_cast<ArrayAggState*>(state);
  const LogicalType elem_type = (spec.return_type.id == TypeId::ARRAY)
                                    ? spec.return_type.ArrayElemType()
                                    : LogicalType{TypeId::TEXT};

  // PostgreSQL `array_agg` collects EVERY input row including SQL NULLs.
  if (arg_vecs[0]->IsNull(row_idx)) {
    st->elems.push_back(Value::Null(elem_type));
  } else {
    Value v = arg_vecs[0]->GetValue(row_idx);
    st->payload_bytes += EstimateValueHeapBytes(v);
    st->elems.push_back(std::move(v));
  }
  return Status::Ok();
}

Status CombineArrayAggState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const ArrayAggState*>(src_state);
  auto* dst = reinterpret_cast<ArrayAggState*>(dst_state);
  if (src->elems.empty()) {
    return Status::Ok();
  }
  dst->elems.reserve(dst->elems.size() + src->elems.size());
  dst->elems.insert(dst->elems.end(), src->elems.begin(), src->elems.end());
  dst->payload_bytes += src->payload_bytes;
  return Status::Ok();
}

Result<Value> FinalizeArrayAggState(const AggregateExecSpec& spec,
                                    const uint8_t* state) {
  const auto* st = reinterpret_cast<const ArrayAggState*>(state);
  if (st->elems.empty()) {
    return Value::Null(spec.return_type);
  }
  return Value::MakeArray(spec.return_type, st->elems);
}

Status SerializeArrayAggState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const ArrayAggState*>(state);
  const uint32_t count = static_cast<uint32_t>(st->elems.size());
  AppendPod(out, count);
  for (const Value& elem : st->elems) {
    const uint8_t is_null = elem.IsNull() ? 1u : 0u;
    AppendPod(out, is_null);
    if (!elem.IsNull()) {
      if (Status st_ser = SerializeNonNullValue(elem, out); !st_ser.ok()) {
        return st_ser;
      }
    }
  }
  return Status::Ok();
}

Status DeserializeArrayAggState(const AggregateExecSpec& spec,
                                std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<ArrayAggState*>(state);
  uint32_t count = 0;
  if (!ReadPod(&data, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeArrayAggState: truncated count");
  }
  const LogicalType elem_type = (spec.return_type.id == TypeId::ARRAY)
                                    ? spec.return_type.ArrayElemType()
                                    : LogicalType{TypeId::TEXT};

  st->elems.clear();
  st->elems.reserve(count);
  st->payload_bytes = 0;

  for (uint32_t i = 0; i < count; ++i) {
    uint8_t is_null = 0;
    if (!ReadPod(&data, &is_null)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeArrayAggState: truncated null flag");
    }
    if (is_null != 0) {
      st->elems.push_back(Value::Null(elem_type));
      continue;
    }
    auto elem_res = DeserializeNonNullValue(&data, elem_type);
    if (!elem_res.ok()) {
      return elem_res.status();
    }
    st->payload_bytes += EstimateValueHeapBytes(elem_res.value());
    st->elems.push_back(std::move(elem_res).value());
  }
  return Status::Ok();
}

uint64_t DynamicBytesArrayAggState(const AggregateExecSpec& /*spec*/,
                                   const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const ArrayAggState*>(state);
  return static_cast<uint64_t>(st->elems.capacity()) * sizeof(Value) +
         st->payload_bytes;
}

}  // namespace

void RegisterAggCollectionBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "string_agg",
      .explain_name = "STRING_AGG",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(StringAggState),
      .state_align = alignof(StringAggState),
      .arg_hint = &HintAllText,
      .resolve = &ResolveStringAgg,
      .init = &InitStringAggState,
      .update = &UpdateStringAggState,
      .combine = &CombineStringAggState,
      .finalize = &FinalizeStringAggState,
      .destroy = &DestroyStringAggState,
      .serialize = &SerializeStringAggState,
      .deserialize = &DeserializeStringAggState,
      .dynamic_bytes = &DynamicBytesStringAggState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "array_agg",
      .explain_name = "ARRAY_AGG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(ArrayAggState),
      .state_align = alignof(ArrayAggState),
      .arg_hint = &HintArrayAgg,
      .resolve = &ResolveArrayAgg,
      .init = &InitArrayAggState,
      .update = &UpdateArrayAggState,
      .combine = &CombineArrayAggState,
      .finalize = &FinalizeArrayAggState,
      .destroy = &DestroyArrayAggState,
      .serialize = &SerializeArrayAggState,
      .deserialize = &DeserializeArrayAggState,
      .dynamic_bytes = &DynamicBytesArrayAggState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });
}

}  // namespace rocksql::function_detail
