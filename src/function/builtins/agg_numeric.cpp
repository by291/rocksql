// =============================================================================
// function/builtins/agg_numeric.cpp — Numeric & Counting Aggregate Built-Ins
// =============================================================================
//
// Self-contained metadata, type resolution, scalar/batch state lifecycle, and
// spill serialization for:
//   - `COUNT` (`COUNT(*)` and `COUNT(expr)`)
//   - `SUM` (`INT4`/`INT8` -> `INT8`, `FLOAT8`, `NUMERIC`, `INTERVAL`)
//   - `AVG` (`INT4`/`INT8`/`FLOAT8` -> `FLOAT8`, exact 256-bit `NUMERIC`,
//     `INTERVAL`)
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/vector_codec.hpp"
#include "common/vector/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/builtins/agg_internal.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

constexpr std::array<UInt128, 39> BuildPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kPow10 = BuildPow10Table();

// Maximum valid absolute magnitude for `NUMERIC(38, s)`: `10^38 - 1 < 2^127`.
// Adding `kNumericMaxAbs` in unsigned 128-bit arithmetic never wraps for
// out-of-range `Int128` values, turning `|x| <= kNumericMaxAbs` into a single
// branchless unsigned comparison `(static_cast<UInt128>(x) + kNumericMaxAbs) <=
// kNumericTwoMaxAbs`.
inline constexpr UInt128 kNumericMaxAbs =
    kPow10[LogicalType::kMaxNumericPrecision] - UInt128{1};
inline constexpr UInt128 kNumericTwoMaxAbs = kNumericMaxAbs + kNumericMaxAbs;

constexpr Int128 JoinSignedNumeric(bool neg, UInt128 mag) noexcept {
  if (mag == 0) {
    return 0;
  }
  return neg ? -static_cast<Int128>(mag) : static_cast<Int128>(mag);
}

// Branchless two's-complement checked addition for `SUM(NUMERIC)`: returns
// `true` iff `a + b` fits in signed `Int128` AND `|a + b| <= 10^38 - 1`.
[[nodiscard]] inline bool CheckedAddNumeric128(Int128 a, Int128 b,
                                               Int128* out) noexcept {
  Int128 res = 0;
  const bool signed_ovf = __builtin_add_overflow(a, b, &res);
  const bool range_ovf =
      (static_cast<UInt128>(res) + kNumericMaxAbs) > kNumericTwoMaxAbs;
  *out = res;
  return !(signed_ovf || range_ovf);
}

// Branchless 256-bit two's-complement accumulation (`sum += sign_extend_256(v)`),
// representing signed `S = sum_hi * 2^128 + sum_lo`.
inline void AccumulateSigned256TwosComp(Int128 v, Int128* sum_hi,
                                        UInt128* sum_lo) noexcept {
  const UInt128 v_lo = static_cast<UInt128>(v);
  const UInt128 v_hi = (v < 0) ? ~UInt128{0} : UInt128{0};
  const UInt128 new_lo = *sum_lo + v_lo;
  const UInt128 carry = static_cast<UInt128>(new_lo < *sum_lo);
  *sum_lo = new_lo;
  *sum_hi = static_cast<Int128>(static_cast<UInt128>(*sum_hi) + v_hi + carry);
}

// Branchless 256-bit two's-complement combine (`dst += src`) for parallel
// `AVG(NUMERIC)` partial-state merges.
inline void CombineSigned256TwosComp(Int128 src_hi, UInt128 src_lo,
                                     Int128* dst_hi, UInt128* dst_lo) noexcept {
  const UInt128 new_lo = *dst_lo + src_lo;
  const UInt128 carry = static_cast<UInt128>(new_lo < *dst_lo);
  *dst_lo = new_lo;
  *dst_hi = static_cast<Int128>(static_cast<UInt128>(*dst_hi) +
                                static_cast<UInt128>(src_hi) + carry);
}

Status CheckedAddFloat8(double cur, double delta, double* out) {
  const double next = cur + delta;
  if (std::isfinite(cur) && std::isfinite(delta) && !std::isfinite(next)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "value out of range: overflow");
  }
  *out = next;
  return Status::Ok();
}

// Checked `int64_t` increment helper for `COUNT` and `AVG` batch counters.
[[nodiscard]] inline Status CheckedAddCount64(int64_t* dst,
                                              size_t delta) noexcept {
  if (delta > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      __builtin_add_overflow(*dst, static_cast<int64_t>(delta), dst)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  return Status::Ok();
}

// Element-wise `double` accumulator helpers shared by `SUM(VECTOR)` and
// `AVG(VECTOR)`. Allocates heap storage strictly for `TypeId::VECTOR` states so
// scalar numeric/interval aggregates incur zero heap overhead.
Status AccumulateVectorBytes(std::vector<double>** vec_sum,
                             std::string_view raw,
                             int64_t* out_dynamic_bytes_delta = nullptr) {
  const size_t dim = vector_codec::VectorDim(raw);
  if (dim == 0) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         "vector must have at least 1 dimension");
  }
  if (*vec_sum == nullptr) {
    auto* buf = new std::vector<double>(dim, 0.0);
    for (size_t i = 0; i < dim; ++i) {
      (*buf)[i] = static_cast<double>(vector_codec::ReadFloatAt(raw, i));
    }
    *vec_sum = buf;
    if (out_dynamic_bytes_delta != nullptr) {
      *out_dynamic_bytes_delta += static_cast<int64_t>(
          sizeof(std::vector<double>) + buf->capacity() * sizeof(double));
    }
    return Status::Ok();
  }

  std::vector<double>& acc = **vec_sum;
  if (acc.size() != dim) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "different vector dimensions {} and {}", acc.size(),
                          dim);
  }
  for (size_t i = 0; i < dim; ++i) {
    acc[i] += static_cast<double>(vector_codec::ReadFloatAt(raw, i));
  }
  return Status::Ok();
}

Status CombineVectorSums(const std::vector<double>* src,
                         std::vector<double>** dst,
                         int64_t* out_dynamic_bytes_delta = nullptr) {
  if (src == nullptr) {
    return Status::Ok();
  }
  if (*dst == nullptr) {
    auto* copy = new std::vector<double>(*src);
    *dst = copy;
    if (out_dynamic_bytes_delta != nullptr) {
      *out_dynamic_bytes_delta += static_cast<int64_t>(
          sizeof(std::vector<double>) + copy->capacity() * sizeof(double));
    }
    return Status::Ok();
  }
  if ((*dst)->size() != src->size()) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "different vector dimensions {} and {}",
                          (*dst)->size(), src->size());
  }
  for (size_t i = 0; i < src->size(); ++i) {
    (**dst)[i] += (*src)[i];
  }
  return Status::Ok();
}

Result<Value> FinalizeVectorAccumulator(const std::vector<double>* vec_sum,
                                        double divisor, uint16_t ret_dim) {
  if (vec_sum == nullptr || vec_sum->empty()) {
    return Value::Null(LogicalType::Vector(ret_dim));
  }
  std::vector<float> floats(vec_sum->size());
  for (size_t i = 0; i < vec_sum->size(); ++i) {
    const double v = (*vec_sum)[i] / divisor;
    const float f = static_cast<float>(v);
    if (!std::isfinite(f)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "value out of range: overflow");
    }
    floats[i] = f;
  }
  auto packed = vector_codec::EncodeFloats(floats, ret_dim);
  if (!packed.ok()) {
    return packed.status();
  }
  return Value::MakeVector(std::move(packed).value(), ret_dim);
}

void SerializeVectorSum(const std::vector<double>* vec_sum, std::string* out) {
  const uint32_t dim =
      (vec_sum != nullptr) ? static_cast<uint32_t>(vec_sum->size()) : 0u;
  AppendPod(out, dim);
  if (dim > 0) {
    out->append(reinterpret_cast<const char*>(vec_sum->data()),
                static_cast<size_t>(dim) * sizeof(double));
  }
}

Status DeserializeVectorSum(std::string_view* data,
                            std::vector<double>** vec_sum) {
  uint32_t dim = 0;
  if (!ReadPod(data, &dim)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeVectorSum: truncated dim");
  }
  if (dim == 0) {
    delete *vec_sum;
    *vec_sum = nullptr;
    return Status::Ok();
  }
  const size_t nbytes = static_cast<size_t>(dim) * sizeof(double);
  if (dim > LogicalType::kMaxVectorDim || data->size() < nbytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeVectorSum: corrupt payload");
  }
  delete *vec_sum;
  auto* buf = new std::vector<double>(dim);
  std::memcpy(buf->data(), data->data(), nbytes);
  data->remove_prefix(nbytes);
  *vec_sum = buf;
  return Status::Ok();
}

// Iterates valid rows in a batch (`[0 .. count)`), invoking `fn(batch_idx,
// phys_idx)` for each non-NULL entry.
template <typename Fn>
inline Status ForEachValidBatchRow(size_t count, const uint32_t* row_indices,
                                   const UnifiedVectorFormat& fmt, Fn&& fn) {
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  for (size_t i = 0; i < count; ++i) {
    const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
    const uint32_t phys = sel[r];
    if (!all_valid && !fmt.IsValid(phys)) {
      continue;
    }
    if (Status st = fn(i, phys); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 1. COUNT (`COUNT(*)` and `COUNT(expr)`)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveCountAgg(const AggregateFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.is_star) {
    if (!input.args.empty()) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function {}(*) does not exist", input.func_name);
    }
    return FunctionBindResult{.return_type = LogicalType{TypeId::INT8}};
  }
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }
  return FunctionBindResult{.return_type = LogicalType{TypeId::INT8}};
}

struct CountState {
  int64_t count = 0;
};

void InitCountState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) CountState{};
}

Status UpdateCountState(const AggregateExecSpec& spec,
                        const std::vector<const Vector*>& arg_vecs,
                        size_t row_idx, uint8_t* state) {
  auto* st = reinterpret_cast<CountState*>(state);
  if (spec.is_star) {
    ++st->count;
    return Status::Ok();
  }

  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COUNT aggregate missing argument vector");
  }
  if (!arg_vecs[0]->IsNull(row_idx)) {
    ++st->count;
  }
  return Status::Ok();
}

Status CombineCountState(const AggregateExecSpec& /*spec*/,
                         const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const CountState*>(src_state);
  auto* dst = reinterpret_cast<CountState*>(dst_state);
  if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  return Status::Ok();
}

Result<Value> FinalizeCountState(const AggregateExecSpec& /*spec*/,
                                 const uint8_t* state) {
  return Value::MakeInt8(reinterpret_cast<const CountState*>(state)->count);
}

Status SerializeCountState(const AggregateExecSpec& /*spec*/,
                           const uint8_t* state, std::string* out) {
  AppendPod(out, reinterpret_cast<const CountState*>(state)->count);
  return Status::Ok();
}

Status DeserializeCountState(const AggregateExecSpec& /*spec*/,
                             std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<CountState*>(state);
  if (!ReadPod(&data, &st->count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeCountState: truncated payload");
  }
  return Status::Ok();
}

Status UpdateCountBatch(const AggregateExecSpec& spec,
                        const std::vector<const Vector*>& arg_vecs,
                        size_t input_row_count, const uint32_t* row_indices,
                        size_t count, uint8_t* const* group_states,
                        uint8_t* single_state, size_t state_offset,
                        int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  if (count == 0) {
    return Status::Ok();
  }

  // Helper for `COUNT(*)` and `all_valid` `COUNT(x)` where every selected row
  // increments its target counter unconditionally.
  auto count_all_rows = [&]() -> Status {
    if (group_states == nullptr) {
      auto* st = reinterpret_cast<CountState*>(single_state + state_offset);
      return CheckedAddCount64(&st->count, count);
    }

    for (size_t i = 0; i < count; ++i) {
      auto* st = reinterpret_cast<CountState*>(group_states[i] + state_offset);
      if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
    }
    return Status::Ok();
  };

  if (spec.is_star) {
    return count_all_rows();
  }

  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COUNT aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  if (fmt.all_valid) {
    return count_all_rows();
  }

  if (group_states == nullptr) {
    size_t delta = 0;
    (void)ForEachValidBatchRow(count, row_indices, fmt,
                               [&](size_t /*i*/, uint32_t /*phys*/) {
                                 ++delta;
                                 return Status::Ok();
                               });
    auto* st = reinterpret_cast<CountState*>(single_state + state_offset);
    return CheckedAddCount64(&st->count, delta);
  }

  return ForEachValidBatchRow(
      count, row_indices, fmt, [&](size_t i, uint32_t /*phys*/) -> Status {
        auto* st =
            reinterpret_cast<CountState*>(group_states[i] + state_offset);
        if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Status::Ok();
      });
}

Status CombineCountBatch(const AggregateExecSpec& /*spec*/,
                         const uint8_t* const* src_group_states,
                         uint8_t* const* dst_group_states, size_t count,
                         size_t state_offset,
                         int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  for (size_t i = 0; i < count; ++i) {
    const auto* src =
        reinterpret_cast<const CountState*>(src_group_states[i] + state_offset);
    auto* dst =
        reinterpret_cast<CountState*>(dst_group_states[i] + state_offset);
    if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bigint out of range");
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. SUM (`INT4`/`INT8` -> `INT8`, `FLOAT8` -> `FLOAT8`, `NUMERIC` -> `NUMERIC`,
//    `INTERVAL` -> `INTERVAL`)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSumAgg(const AggregateFunction& /*self*/,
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

  // Defer final return-type validation when `$n` (or an expression wrapping
  // `$n`, e.g. `SUM(-$1)`) is still unresolved so the Binder's fixed-point
  // parameter inference loop can converge cleanly.
  if (arg_type.id == TypeId::SQL_NULL && input.args[0].has_unresolved_param) {
    return FunctionBindResult{.return_type = LogicalType{TypeId::SQL_NULL}};
  }

  LogicalType ret_type{TypeId::INVALID};
  if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8) {
    ret_type = LogicalType{TypeId::INT8};
  } else if (arg_type.id == TypeId::FLOAT8) {
    ret_type = LogicalType{TypeId::FLOAT8};
  } else if (arg_type.id == TypeId::NUMERIC) {
    const uint8_t s = (arg_type.precision == 0)
                          ? LogicalType::kDefaultNumericScale
                          : arg_type.scale;
    ret_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision, s);
  } else if (arg_type.id == TypeId::INTERVAL) {
    ret_type = LogicalType{TypeId::INTERVAL};
  } else if (arg_type.id == TypeId::VECTOR) {
    ret_type = arg_type;
  } else {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function sum(" + arg_type.Name() + ") does not exist");
  }

  return FunctionBindResult{.return_type = ret_type};
}

struct SumState {
  bool has_value = false;
  int64_t int_sum = 0;
  double float_sum = 0.0;
  Int128 num_sum = 0;
  PgInterval iv_sum{};
  std::vector<double>* vec_sum = nullptr;
};
static_assert(alignof(SumState) == 16,
              "SumState must preserve 16-byte Int128 alignment");

void InitSumState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) SumState{};
}

void DestroySumState(const AggregateExecSpec& /*spec*/,
                     uint8_t* state) noexcept {
  auto* st = reinterpret_cast<SumState*>(state);
  delete st->vec_sum;
  st->vec_sum = nullptr;
}

uint64_t DynamicBytesSumState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const SumState*>(state);
  if (st->vec_sum == nullptr) {
    return 0;
  }
  return static_cast<uint64_t>(sizeof(std::vector<double>) +
                               st->vec_sum->capacity() * sizeof(double));
}

// Inline two's-complement `NUMERIC` accumulator update for `SumState`.
[[nodiscard]] inline bool AddNumeric128ToSumState(Int128 v,
                                                  SumState* st) noexcept {
  if (!st->has_value) {
    st->num_sum = v;
    st->has_value = true;
    return true;
  }
  return CheckedAddNumeric128(st->num_sum, v, &st->num_sum);
}

Status UpdateSumState(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SUM aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<SumState*>(state);
  const LogicalType arg_type = spec.arg_types[0];

  switch (arg_type.id) {
    case TypeId::INT4:
    case TypeId::INT8: {
      const int64_t v =
          (arg_type.id == TypeId::INT4)
              ? static_cast<int64_t>(arg_vecs[0]->GetInt4(row_idx))
              : arg_vecs[0]->GetInt8(row_idx);
      if (!st->has_value) {
        st->int_sum = v;
        st->has_value = true;
      } else if (__builtin_add_overflow(st->int_sum, v, &st->int_sum)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      const double v = arg_vecs[0]->GetFloat8(row_idx);
      if (!st->has_value) {
        st->float_sum = v;
        st->has_value = true;
        return Status::Ok();
      }
      return CheckedAddFloat8(st->float_sum, v, &st->float_sum);
    }

    case TypeId::NUMERIC: {
      if (!AddNumeric128ToSumState(arg_vecs[0]->GetNumeric(row_idx), st)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const PgInterval v = arg_vecs[0]->GetInterval(row_idx);
      if (!st->has_value) {
        st->iv_sum = v;
        st->has_value = true;
        return Status::Ok();
      }
      auto added = datetime_utils::AddIntervals(st->iv_sum, v);
      if (!added.ok()) {
        return added.status();
      }
      st->iv_sum = added.value();
      return Status::Ok();
    }

    case TypeId::VECTOR: {
      Status err = AccumulateVectorBytes(&st->vec_sum,
                                         arg_vecs[0]->GetVectorBytes(row_idx));
      if (!err.ok()) {
        return err;
      }
      st->has_value = true;
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "SUM unsupported for type " + arg_type.Name());
  }
}

Status CombineSumState(const AggregateExecSpec& spec, const uint8_t* src_state,
                       uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const SumState*>(src_state);
  auto* dst = reinterpret_cast<SumState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }
  if (spec.return_type.id == TypeId::VECTOR) {
    Status err = CombineVectorSums(src->vec_sum, &dst->vec_sum);
    if (!err.ok()) {
      return err;
    }
    dst->has_value = true;
    return Status::Ok();
  }
  if (!dst->has_value) {
    *dst = *src;
    return Status::Ok();
  }

  switch (spec.return_type.id) {
    case TypeId::INT8:
      if (__builtin_add_overflow(dst->int_sum, src->int_sum, &dst->int_sum)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();

    case TypeId::FLOAT8:
      return CheckedAddFloat8(dst->float_sum, src->float_sum, &dst->float_sum);

    case TypeId::NUMERIC:
      if (!AddNumeric128ToSumState(src->num_sum, dst)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      return Status::Ok();

    case TypeId::INTERVAL: {
      auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
      if (!added.ok()) {
        return added.status();
      }
      dst->iv_sum = added.value();
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SUM::Combine unexpected return type");
  }
}

Result<Value> FinalizeSumState(const AggregateExecSpec& spec,
                               const uint8_t* state) {
  const auto* st = reinterpret_cast<const SumState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }

  if (spec.return_type.id == TypeId::INT8) {
    return Value::MakeInt8(st->int_sum);
  }
  if (spec.return_type.id == TypeId::FLOAT8) {
    return Value::MakeFloat8(st->float_sum);
  }
  if (spec.return_type.id == TypeId::NUMERIC) {
    const LogicalType out_type = NormalizeNumericSpec(spec.return_type);
    return Value::MakeNumeric(st->num_sum, out_type.precision, out_type.scale);
  }
  if (spec.return_type.id == TypeId::INTERVAL) {
    return Value::MakeInterval(st->iv_sum);
  }
  if (spec.return_type.id == TypeId::VECTOR) {
    return FinalizeVectorAccumulator(st->vec_sum, 1.0,
                                     spec.return_type.vector_dim);
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "SUM::Finalize unexpected return type");
}

Status SerializeSumState(const AggregateExecSpec& /*spec*/,
                         const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const SumState*>(state);
  const uint8_t has_val = st->has_value ? 1u : 0u;
  AppendPod(out, has_val);
  AppendPod(out, st->int_sum);
  AppendPod(out, st->float_sum);
  AppendPod(out, st->num_sum);
  AppendPod(out, st->iv_sum);
  SerializeVectorSum(st->vec_sum, out);
  return Status::Ok();
}

Status DeserializeSumState(const AggregateExecSpec& /*spec*/,
                           std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<SumState*>(state);
  uint8_t has_val = 0;
  if (!ReadPod(&data, &has_val) || !ReadPod(&data, &st->int_sum) ||
      !ReadPod(&data, &st->float_sum) || !ReadPod(&data, &st->num_sum) ||
      !ReadPod(&data, &st->iv_sum)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeSumState: truncated payload");
  }
  if (Status err = DeserializeVectorSum(&data, &st->vec_sum); !err.ok()) {
    return err;
  }
  st->has_value = (has_val != 0);
  return Status::Ok();
}

Status UpdateSumBatch(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t input_row_count, const uint32_t* row_indices,
                      size_t count, uint8_t* const* group_states,
                      uint8_t* single_state, size_t state_offset,
                      int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SUM aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const bool all_valid = fmt.all_valid;
  const LogicalType arg_type = spec.arg_types[0];

  auto sum_int_kernel = [&]<typename ElemT>() -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      auto* st = reinterpret_cast<SumState*>(single_state + state_offset);
      bool has_val = st->has_value;
      int64_t acc = st->int_sum;
      Status st_loop = ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t /*i*/, uint32_t phys) -> Status {
            const int64_t v = static_cast<int64_t>(data[phys]);
            if (!has_val) {
              acc = v;
              has_val = true;
            } else if (__builtin_add_overflow(acc, v, &acc)) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "bigint out of range");
            }
            return Status::Ok();
          });
      if (!st_loop.ok()) {
        return st_loop;
      }
      st->has_value = has_val;
      st->int_sum = acc;
      return Status::Ok();
    }

    return ForEachValidBatchRow(
        count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
          auto* st =
              reinterpret_cast<SumState*>(group_states[i] + state_offset);
          const int64_t v = static_cast<int64_t>(data[phys]);
          if (!st->has_value) {
            st->int_sum = v;
            st->has_value = true;
          } else if (__builtin_add_overflow(st->int_sum, v, &st->int_sum)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          return Status::Ok();
        });
  };

  switch (arg_type.id) {
    case TypeId::INT4:
      return sum_int_kernel.template operator()<int32_t>();

    case TypeId::INT8:
      return sum_int_kernel.template operator()<int64_t>();

    case TypeId::FLOAT8: {
      const auto* data = fmt.GetData<double>();
      if (group_states == nullptr) {
        auto* st = reinterpret_cast<SumState*>(single_state + state_offset);
        bool has_val = st->has_value;
        double acc = st->float_sum;
        Status st_loop =
            ForEachValidBatchRow(count, row_indices, fmt,
                                 [&](size_t /*i*/, uint32_t phys) -> Status {
                                   const double v = data[phys];
                                   if (!has_val) {
                                     acc = v;
                                     has_val = true;
                                     return Status::Ok();
                                   }
                                   return CheckedAddFloat8(acc, v, &acc);
                                 });
        if (!st_loop.ok()) {
          return st_loop;
        }
        st->has_value = has_val;
        st->float_sum = acc;
        return Status::Ok();
      }

      return ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
            auto* st =
                reinterpret_cast<SumState*>(group_states[i] + state_offset);
            const double v = data[phys];
            if (!st->has_value) {
              st->float_sum = v;
              st->has_value = true;
              return Status::Ok();
            }
            return CheckedAddFloat8(st->float_sum, v, &st->float_sum);
          });
    }

    case TypeId::NUMERIC: {
      const auto* data = fmt.GetData<Int128>();
      if (group_states == nullptr) {
        auto* st = reinterpret_cast<SumState*>(single_state + state_offset);
        Int128 acc = st->num_sum;
        bool has_val = st->has_value;
        uint8_t overflow = 0;

        if (row_indices == nullptr && fmt.vector_type == VectorType::FLAT &&
            all_valid) {
          size_t start = 0;
          if (!has_val) {
            acc = data[0];
            has_val = true;
            start = 1;
          }
          for (size_t i = start; i < count; ++i) {
            overflow |=
                static_cast<uint8_t>(!CheckedAddNumeric128(acc, data[i], &acc));
          }
        } else {
          (void)ForEachValidBatchRow(
              count, row_indices, fmt, [&](size_t /*i*/, uint32_t phys) {
                const Int128 v = data[phys];
                if (!has_val) {
                  acc = v;
                  has_val = true;
                } else {
                  overflow |=
                      static_cast<uint8_t>(!CheckedAddNumeric128(acc, v, &acc));
                }
                return Status::Ok();
              });
        }

        if (overflow != 0) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "numeric field overflow");
        }
        st->num_sum = acc;
        st->has_value = has_val;
        return Status::Ok();
      }

      uint8_t overflow = 0;
      if (row_indices == nullptr && fmt.vector_type == VectorType::FLAT &&
          all_valid) {
        for (size_t i = 0; i < count; ++i) {
          auto* st =
              reinterpret_cast<SumState*>(group_states[i] + state_offset);
          overflow |=
              static_cast<uint8_t>(!AddNumeric128ToSumState(data[i], st));
        }
      } else {
        (void)ForEachValidBatchRow(
            count, row_indices, fmt, [&](size_t i, uint32_t phys) {
              auto* st =
                  reinterpret_cast<SumState*>(group_states[i] + state_offset);
              overflow |= static_cast<uint8_t>(
                  !AddNumeric128ToSumState(data[phys], st));
              return Status::Ok();
            });
      }
      if (overflow != 0) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const auto* data = fmt.GetData<PgInterval>();
      return ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
            auto* st = reinterpret_cast<SumState*>(
                ((group_states != nullptr) ? group_states[i] : single_state) +
                state_offset);
            if (!st->has_value) {
              st->iv_sum = data[phys];
              st->has_value = true;
              return Status::Ok();
            }
            auto added = datetime_utils::AddIntervals(st->iv_sum, data[phys]);
            if (!added.ok()) {
              return added.status();
            }
            st->iv_sum = added.value();
            return Status::Ok();
          });
    }

    case TypeId::VECTOR: {
      const auto* data = fmt.GetData<std::string_view>();
      return ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
            auto* st = reinterpret_cast<SumState*>(
                ((group_states != nullptr) ? group_states[i] : single_state) +
                state_offset);
            Status err = AccumulateVectorBytes(&st->vec_sum, data[phys],
                                               out_dynamic_bytes_delta);
            if (!err.ok()) {
              return err;
            }
            st->has_value = true;
            return Status::Ok();
          });
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "SUM unsupported for type " + arg_type.Name());
  }
}

Status CombineSumBatch(const AggregateExecSpec& spec,
                       const uint8_t* const* src_group_states,
                       uint8_t* const* dst_group_states, size_t count,
                       size_t state_offset, int64_t* out_dynamic_bytes_delta) {
  if (count == 0) {
    return Status::Ok();
  }
  if (spec.return_type.id == TypeId::VECTOR) {
    for (size_t i = 0; i < count; ++i) {
      const auto* src =
          reinterpret_cast<const SumState*>(src_group_states[i] + state_offset);
      if (!src->has_value) {
        continue;
      }
      auto* dst =
          reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
      Status err = CombineVectorSums(src->vec_sum, &dst->vec_sum,
                                     out_dynamic_bytes_delta);
      if (!err.ok()) {
        return err;
      }
      dst->has_value = true;
    }
    return Status::Ok();
  }

  auto combine_loop = [&]<typename MergeFn>(MergeFn merge_fn) -> Status {
    for (size_t i = 0; i < count; ++i) {
      const auto* src =
          reinterpret_cast<const SumState*>(src_group_states[i] + state_offset);
      if (!src->has_value) {
        continue;
      }
      auto* dst =
          reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
      if (!dst->has_value) {
        *dst = *src;
      } else if (Status err = merge_fn(*src, dst); !err.ok()) {
        return err;
      }
    }
    return Status::Ok();
  };

  switch (spec.return_type.id) {
    case TypeId::INT8:
      return combine_loop([](const SumState& src, SumState* dst) -> Status {
        if (__builtin_add_overflow(dst->int_sum, src.int_sum, &dst->int_sum)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Status::Ok();
      });

    case TypeId::FLOAT8:
      return combine_loop([](const SumState& src, SumState* dst) -> Status {
        return CheckedAddFloat8(dst->float_sum, src.float_sum, &dst->float_sum);
      });

    case TypeId::NUMERIC:
      return combine_loop([](const SumState& src, SumState* dst) -> Status {
        if (!AddNumeric128ToSumState(src.num_sum, dst)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "numeric field overflow");
        }
        return Status::Ok();
      });

    case TypeId::INTERVAL:
      return combine_loop([](const SumState& src, SumState* dst) -> Status {
        auto added = datetime_utils::AddIntervals(dst->iv_sum, src.iv_sum);
        if (!added.ok()) {
          return added.status();
        }
        dst->iv_sum = added.value();
        return Status::Ok();
      });

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SUM::CombineBatch unexpected return type");
  }
}

// -----------------------------------------------------------------------------
// 3. AVG (`INT4`/`INT8`/`FLOAT8` -> `FLOAT8`, `NUMERIC` -> 256-bit exact,
//    `INTERVAL` -> `INTERVAL`)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveAvgAgg(const AggregateFunction& /*self*/,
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

  LogicalType ret_type{TypeId::INVALID};
  if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8 ||
      arg_type.id == TypeId::FLOAT8) {
    ret_type = LogicalType{TypeId::FLOAT8};
  } else if (arg_type.id == TypeId::NUMERIC) {
    const uint8_t in_s = (arg_type.precision == 0)
                             ? LogicalType::kDefaultNumericScale
                             : arg_type.scale;
    const uint8_t out_s =
        std::max<uint8_t>(LogicalType::kDefaultNumericScale, in_s);
    ret_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision, out_s);
  } else if (arg_type.id == TypeId::INTERVAL) {
    ret_type = LogicalType{TypeId::INTERVAL};
  } else if (arg_type.id == TypeId::VECTOR) {
    ret_type = arg_type;
  } else {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function avg(" + arg_type.Name() + ") does not exist");
  }

  return FunctionBindResult{.return_type = ret_type};
}

struct AvgState {
  int64_t count = 0;
  bool has_value =
      false;  // Used strictly by FLOAT8 (`NUMERIC` keys off `count`).
  Int128 int128_sum = 0;
  double float_sum = 0.0;
  Int128 num_sum_hi = 0;
  UInt128 num_sum_lo = 0;
  PgInterval iv_sum{};
  std::vector<double>* vec_sum = nullptr;
};
static_assert(alignof(AvgState) == 16,
              "AvgState must preserve 16-byte Int128 alignment");

void InitAvgState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) AvgState{};
}

void DestroyAvgState(const AggregateExecSpec& /*spec*/,
                     uint8_t* state) noexcept {
  auto* st = reinterpret_cast<AvgState*>(state);
  delete st->vec_sum;
  st->vec_sum = nullptr;
}

uint64_t DynamicBytesAvgState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const AvgState*>(state);
  if (st->vec_sum == nullptr) {
    return 0;
  }
  return static_cast<uint64_t>(sizeof(std::vector<double>) +
                               st->vec_sum->capacity() * sizeof(double));
}

Status UpdateAvgState(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<AvgState*>(state);
  const LogicalType arg_type = spec.arg_types[0];

  switch (arg_type.id) {
    case TypeId::INT4:
    case TypeId::INT8: {
      ++st->count;
      const int64_t v =
          (arg_type.id == TypeId::INT4)
              ? static_cast<int64_t>(arg_vecs[0]->GetInt4(row_idx))
              : arg_vecs[0]->GetInt8(row_idx);
      st->int128_sum += static_cast<Int128>(v);
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      ++st->count;
      const double v = arg_vecs[0]->GetFloat8(row_idx);
      if (!st->has_value) {
        st->float_sum = v;
        st->has_value = true;
        return Status::Ok();
      }
      return CheckedAddFloat8(st->float_sum, v, &st->float_sum);
    }

    case TypeId::NUMERIC: {
      if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      AccumulateSigned256TwosComp(arg_vecs[0]->GetNumeric(row_idx),
                                  &st->num_sum_hi, &st->num_sum_lo);
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const PgInterval v = arg_vecs[0]->GetInterval(row_idx);
      if (st->count == 0) {
        st->iv_sum = v;
        st->count = 1;
        return Status::Ok();
      }
      auto added = datetime_utils::AddIntervals(st->iv_sum, v);
      if (!added.ok()) {
        return added.status();
      }
      st->iv_sum = added.value();
      ++st->count;
      return Status::Ok();
    }

    case TypeId::VECTOR: {
      Status err = AccumulateVectorBytes(&st->vec_sum,
                                         arg_vecs[0]->GetVectorBytes(row_idx));
      if (!err.ok()) {
        return err;
      }
      if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "AVG unsupported for type " + arg_type.Name());
  }
}

Status CombineAvgState(const AggregateExecSpec& spec, const uint8_t* src_state,
                       uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const AvgState*>(src_state);
  auto* dst = reinterpret_cast<AvgState*>(dst_state);
  if (src->count == 0) {
    return Status::Ok();
  }
  if (!spec.arg_types.empty() && spec.arg_types[0].id == TypeId::VECTOR) {
    if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bigint out of range");
    }
    return CombineVectorSums(src->vec_sum, &dst->vec_sum);
  }
  if (dst->count == 0) {
    *dst = *src;
    return Status::Ok();
  }

  if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::Combine missing argument type");
  }

  const LogicalType arg_type = spec.arg_types[0];
  switch (arg_type.id) {
    case TypeId::INT4:
    case TypeId::INT8:
      dst->int128_sum += src->int128_sum;
      return Status::Ok();

    case TypeId::FLOAT8:
      return CheckedAddFloat8(dst->float_sum, src->float_sum, &dst->float_sum);

    case TypeId::NUMERIC:
      CombineSigned256TwosComp(src->num_sum_hi, src->num_sum_lo,
                               &dst->num_sum_hi, &dst->num_sum_lo);
      return Status::Ok();

    case TypeId::INTERVAL: {
      auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
      if (!added.ok()) {
        return added.status();
      }
      dst->iv_sum = added.value();
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AVG::Combine unexpected argument type");
  }
}

// Finalizes exact fixed-point `AVG(NUMERIC(p, in_s))` into `NUMERIC(38, out_s)`
// (`out_s = max(6, in_s)`) using 256-bit division by `count` and half-away-
// from-zero rounding.
Result<Value> FinalizeNumericAvg(const AvgState& acc,
                                 const AggregateExecSpec& spec) {
  const LogicalType in_type = NormalizeNumericSpec(spec.arg_types[0]);
  const LogicalType out_type = NormalizeNumericSpec(spec.return_type);
  if (out_type.scale < in_type.scale) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG: invalid NUMERIC target scale");
  }

  const bool neg = (acc.num_sum_hi < 0);
  UInt128 mag_hi = static_cast<UInt128>(acc.num_sum_hi);
  UInt128 mag_lo = acc.num_sum_lo;
  if (neg) {
    mag_lo = ~mag_lo + UInt128{1};
    mag_hi = ~mag_hi + static_cast<UInt128>(mag_lo == 0);
  }

  const uint64_t divisor = static_cast<uint64_t>(acc.count);
  const UInt128 div128 = static_cast<UInt128>(divisor);
  const UInt128 limit = kPow10[out_type.precision];
  const UInt128 pre_mul_limit = kPow10[out_type.precision - 1];

  const UInt128 q_hi = mag_hi / div128;
  if (q_hi != 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }
  uint64_t rem = static_cast<uint64_t>(mag_hi % div128);

  const UInt128 mid_num = (static_cast<UInt128>(rem) << 64) | (mag_lo >> 64);
  const UInt128 q1 = mid_num / div128;
  rem = static_cast<uint64_t>(mid_num % div128);

  const UInt128 low_num =
      (static_cast<UInt128>(rem) << 64) | static_cast<uint64_t>(mag_lo);
  const UInt128 q0 = low_num / div128;
  rem = static_cast<uint64_t>(low_num % div128);

  if ((q1 >> 64) != 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  UInt128 q = (q1 << 64) | q0;
  if (q >= limit) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  const uint32_t shift = static_cast<uint32_t>(out_type.scale - in_type.scale);
  for (uint32_t step = 0; step < shift; ++step) {
    if (q >= pre_mul_limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    const UInt128 ten_rem = static_cast<UInt128>(rem) * UInt128{10};
    const UInt128 digit = ten_rem / div128;
    rem = static_cast<uint64_t>(ten_rem % div128);
    q = q * UInt128{10} + digit;
  }

  if (q >= limit) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  if (static_cast<UInt128>(rem) * UInt128{2} >= div128) {
    q += UInt128{1};
    if (q >= limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
  }

  return Value::MakeNumeric(JoinSignedNumeric(neg, q), out_type.precision,
                            out_type.scale);
}

Result<Value> FinalizeAvgState(const AggregateExecSpec& spec,
                               const uint8_t* state) {
  const auto* st = reinterpret_cast<const AvgState*>(state);
  if (st->count == 0) {
    return Value::Null(spec.return_type);
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::Finalize missing argument type");
  }

  const LogicalType arg_type = spec.arg_types[0];
  if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8) {
    return Value::MakeFloat8(static_cast<double>(st->int128_sum) /
                             static_cast<double>(st->count));
  }
  if (arg_type.id == TypeId::FLOAT8) {
    return Value::MakeFloat8(st->float_sum / static_cast<double>(st->count));
  }
  if (arg_type.id == TypeId::NUMERIC) {
    return FinalizeNumericAvg(*st, spec);
  }
  if (arg_type.id == TypeId::INTERVAL) {
    auto avg_iv = datetime_utils::DivideInterval(
        st->iv_sum, static_cast<double>(st->count));
    if (!avg_iv.ok()) {
      return avg_iv.status();
    }
    return Value::MakeInterval(avg_iv.value());
  }
  if (arg_type.id == TypeId::VECTOR) {
    return FinalizeVectorAccumulator(st->vec_sum,
                                     static_cast<double>(st->count),
                                     spec.return_type.vector_dim);
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "AVG::Finalize unexpected argument type");
}

Status SerializeAvgState(const AggregateExecSpec& /*spec*/,
                         const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const AvgState*>(state);
  const uint8_t flags = st->has_value ? 1u : 0u;
  AppendPod(out, st->count);
  AppendPod(out, flags);
  AppendPod(out, st->int128_sum);
  AppendPod(out, st->float_sum);
  AppendPod(out, st->num_sum_hi);
  AppendPod(out, st->num_sum_lo);
  AppendPod(out, st->iv_sum);
  SerializeVectorSum(st->vec_sum, out);
  return Status::Ok();
}

Status DeserializeAvgState(const AggregateExecSpec& /*spec*/,
                           std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<AvgState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &st->count) || !ReadPod(&data, &flags) ||
      !ReadPod(&data, &st->int128_sum) || !ReadPod(&data, &st->float_sum) ||
      !ReadPod(&data, &st->num_sum_hi) || !ReadPod(&data, &st->num_sum_lo) ||
      !ReadPod(&data, &st->iv_sum)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeAvgState: truncated payload");
  }
  if (Status err = DeserializeVectorSum(&data, &st->vec_sum); !err.ok()) {
    return err;
  }
  st->has_value = (flags & 1u) != 0;
  return Status::Ok();
}

Status UpdateAvgBatch(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t input_row_count, const uint32_t* row_indices,
                      size_t count, uint8_t* const* group_states,
                      uint8_t* single_state, size_t state_offset,
                      int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const bool all_valid = fmt.all_valid;
  const LogicalType arg_type = spec.arg_types[0];

  auto avg_int_kernel = [&]<typename ElemT>() -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      Int128 local_sum = 0;
      size_t local_cnt = 0;
      (void)ForEachValidBatchRow(count, row_indices, fmt,
                                 [&](size_t /*i*/, uint32_t phys) {
                                   local_sum += static_cast<Int128>(data[phys]);
                                   ++local_cnt;
                                   return Status::Ok();
                                 });
      auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
      if (Status err = CheckedAddCount64(&st->count, local_cnt); !err.ok()) {
        return err;
      }
      st->int128_sum += local_sum;
      return Status::Ok();
    }

    return ForEachValidBatchRow(
        count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
          auto* st =
              reinterpret_cast<AvgState*>(group_states[i] + state_offset);
          if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          st->int128_sum += static_cast<Int128>(data[phys]);
          return Status::Ok();
        });
  };

  switch (arg_type.id) {
    case TypeId::INT4:
      return avg_int_kernel.template operator()<int32_t>();

    case TypeId::INT8:
      return avg_int_kernel.template operator()<int64_t>();

    case TypeId::FLOAT8: {
      const auto* data = fmt.GetData<double>();
      if (group_states == nullptr) {
        auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
        bool has_val = st->has_value;
        double acc = st->float_sum;
        int64_t cnt = st->count;
        Status st_loop = ForEachValidBatchRow(
            count, row_indices, fmt,
            [&](size_t /*i*/, uint32_t phys) -> Status {
              if (__builtin_add_overflow(cnt, int64_t{1}, &cnt)) {
                return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                     "bigint out of range");
              }
              const double v = data[phys];
              if (!has_val) {
                acc = v;
                has_val = true;
                return Status::Ok();
              }
              return CheckedAddFloat8(acc, v, &acc);
            });
        if (!st_loop.ok()) {
          return st_loop;
        }
        st->has_value = has_val;
        st->float_sum = acc;
        st->count = cnt;
        return Status::Ok();
      }

      return ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
            auto* st =
                reinterpret_cast<AvgState*>(group_states[i] + state_offset);
            if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "bigint out of range");
            }
            const double v = data[phys];
            if (!st->has_value) {
              st->float_sum = v;
              st->has_value = true;
              return Status::Ok();
            }
            return CheckedAddFloat8(st->float_sum, v, &st->float_sum);
          });
    }

    case TypeId::NUMERIC: {
      const auto* data = fmt.GetData<Int128>();
      if (group_states == nullptr) {
        auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
        Int128 sum_hi = st->num_sum_hi;
        UInt128 sum_lo = st->num_sum_lo;
        size_t valid_count = 0;

        if (row_indices == nullptr && fmt.vector_type == VectorType::FLAT &&
            all_valid) {
          for (size_t i = 0; i < count; ++i) {
            AccumulateSigned256TwosComp(data[i], &sum_hi, &sum_lo);
          }
          valid_count = count;
        } else {
          (void)ForEachValidBatchRow(
              count, row_indices, fmt, [&](size_t /*i*/, uint32_t phys) {
                AccumulateSigned256TwosComp(data[phys], &sum_hi, &sum_lo);
                ++valid_count;
                return Status::Ok();
              });
        }

        if (Status err = CheckedAddCount64(&st->count, valid_count);
            !err.ok()) {
          return err;
        }
        st->num_sum_hi = sum_hi;
        st->num_sum_lo = sum_lo;
        return Status::Ok();
      }

      uint8_t count_ovf = 0;
      if (row_indices == nullptr && fmt.vector_type == VectorType::FLAT &&
          all_valid) {
        for (size_t i = 0; i < count; ++i) {
          auto* st =
              reinterpret_cast<AvgState*>(group_states[i] + state_offset);
          count_ovf |= static_cast<uint8_t>(
              __builtin_add_overflow(st->count, int64_t{1}, &st->count));
          AccumulateSigned256TwosComp(data[i], &st->num_sum_hi,
                                      &st->num_sum_lo);
        }
      } else {
        (void)ForEachValidBatchRow(
            count, row_indices, fmt, [&](size_t i, uint32_t phys) {
              auto* st =
                  reinterpret_cast<AvgState*>(group_states[i] + state_offset);
              count_ovf |= static_cast<uint8_t>(
                  __builtin_add_overflow(st->count, int64_t{1}, &st->count));
              AccumulateSigned256TwosComp(data[phys], &st->num_sum_hi,
                                          &st->num_sum_lo);
              return Status::Ok();
            });
      }
      if (count_ovf != 0) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const auto* data = fmt.GetData<PgInterval>();
      return ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
            auto* st = reinterpret_cast<AvgState*>(
                ((group_states != nullptr) ? group_states[i] : single_state) +
                state_offset);
            if (st->count == 0) {
              st->iv_sum = data[phys];
              st->count = 1;
              return Status::Ok();
            }
            auto added = datetime_utils::AddIntervals(st->iv_sum, data[phys]);
            if (!added.ok()) {
              return added.status();
            }
            if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "bigint out of range");
            }
            st->iv_sum = added.value();
            return Status::Ok();
          });
    }

    case TypeId::VECTOR: {
      const auto* data = fmt.GetData<std::string_view>();
      return ForEachValidBatchRow(
          count, row_indices, fmt, [&](size_t i, uint32_t phys) -> Status {
            auto* st = reinterpret_cast<AvgState*>(
                ((group_states != nullptr) ? group_states[i] : single_state) +
                state_offset);
            Status err = AccumulateVectorBytes(&st->vec_sum, data[phys],
                                               out_dynamic_bytes_delta);
            if (!err.ok()) {
              return err;
            }
            if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "bigint out of range");
            }
            return Status::Ok();
          });
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "AVG unsupported for type " + arg_type.Name());
  }
}

Status CombineAvgBatch(const AggregateExecSpec& spec,
                       const uint8_t* const* src_group_states,
                       uint8_t* const* dst_group_states, size_t count,
                       size_t state_offset, int64_t* out_dynamic_bytes_delta) {
  if (count == 0) {
    return Status::Ok();
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::CombineBatch missing argument type");
  }
  if (spec.arg_types[0].id == TypeId::VECTOR) {
    for (size_t i = 0; i < count; ++i) {
      const auto* src =
          reinterpret_cast<const AvgState*>(src_group_states[i] + state_offset);
      if (src->count == 0) {
        continue;
      }
      auto* dst =
          reinterpret_cast<AvgState*>(dst_group_states[i] + state_offset);
      if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      Status err = CombineVectorSums(src->vec_sum, &dst->vec_sum,
                                     out_dynamic_bytes_delta);
      if (!err.ok()) {
        return err;
      }
    }
    return Status::Ok();
  }

  auto combine_loop = [&]<typename MergeFn>(MergeFn merge_fn) -> Status {
    for (size_t i = 0; i < count; ++i) {
      const auto* src =
          reinterpret_cast<const AvgState*>(src_group_states[i] + state_offset);
      if (src->count == 0) {
        continue;
      }
      auto* dst =
          reinterpret_cast<AvgState*>(dst_group_states[i] + state_offset);
      if (dst->count == 0) {
        *dst = *src;
      } else {
        if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        if (Status err = merge_fn(*src, dst); !err.ok()) {
          return err;
        }
      }
    }
    return Status::Ok();
  };

  switch (spec.arg_types[0].id) {
    case TypeId::INT4:
    case TypeId::INT8:
      return combine_loop([](const AvgState& src, AvgState* dst) -> Status {
        dst->int128_sum += src.int128_sum;
        return Status::Ok();
      });

    case TypeId::FLOAT8:
      return combine_loop([](const AvgState& src, AvgState* dst) -> Status {
        return CheckedAddFloat8(dst->float_sum, src.float_sum, &dst->float_sum);
      });

    case TypeId::NUMERIC:
      return combine_loop([](const AvgState& src, AvgState* dst) -> Status {
        CombineSigned256TwosComp(src.num_sum_hi, src.num_sum_lo,
                                 &dst->num_sum_hi, &dst->num_sum_lo);
        return Status::Ok();
      });

    case TypeId::INTERVAL:
      return combine_loop([](const AvgState& src, AvgState* dst) -> Status {
        auto added = datetime_utils::AddIntervals(dst->iv_sum, src.iv_sum);
        if (!added.ok()) {
          return added.status();
        }
        dst->iv_sum = added.value();
        return Status::Ok();
      });

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AVG::CombineBatch unexpected argument type");
  }
}

}  // namespace

void RegisterAggNumericBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "count",
      .explain_name = "COUNT",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .allow_star = true,
      .state_size = sizeof(CountState),
      .state_align = alignof(CountState),
      .resolve = &ResolveCountAgg,
      .init = &InitCountState,
      .update = &UpdateCountState,
      .combine = &CombineCountState,
      .finalize = &FinalizeCountState,
      .destroy = nullptr,
      .serialize = &SerializeCountState,
      .deserialize = &DeserializeCountState,
      .dynamic_growth = AggDynamicGrowthKind::NONE,
      .update_batch = &UpdateCountBatch,
      .combine_batch = &CombineCountBatch,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "sum",
      .explain_name = "SUM",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(SumState),
      .state_align = alignof(SumState),
      .resolve = &ResolveSumAgg,
      .init = &InitSumState,
      .update = &UpdateSumState,
      .combine = &CombineSumState,
      .finalize = &FinalizeSumState,
      .destroy = &DestroySumState,
      .serialize = &SerializeSumState,
      .deserialize = &DeserializeSumState,
      .dynamic_bytes = &DynamicBytesSumState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateSumBatch,
      .combine_batch = &CombineSumBatch,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "avg",
      .explain_name = "AVG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(AvgState),
      .state_align = alignof(AvgState),
      .resolve = &ResolveAvgAgg,
      .init = &InitAvgState,
      .update = &UpdateAvgState,
      .combine = &CombineAvgState,
      .finalize = &FinalizeAvgState,
      .destroy = &DestroyAvgState,
      .serialize = &SerializeAvgState,
      .deserialize = &DeserializeAvgState,
      .dynamic_bytes = &DynamicBytesAvgState,
      .dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP,
      .update_batch = &UpdateAvgBatch,
      .combine_batch = &CombineAvgBatch,
  });
}

}  // namespace rocksql::function_detail
