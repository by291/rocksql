// =============================================================================
// execution/functions/aggregate_kernels.cpp — Built-In Aggregate Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/composite_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "runtime/vector/vector.hpp"

namespace rocksql::exec_function_detail {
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
// Because `MAX_INT128 + (10^38 - 1) ≈ 2.7014e38 < 2^128` and
// `static_cast<UInt128>(MIN_INT128) + (10^38 - 1) ≈ 2.7014e38 < 2^128`, adding
// `kNumericMaxAbs` in unsigned 128-bit arithmetic never wraps for out-of-range
// `Int128` values, turning `|x| <= kNumericMaxAbs` into a single branchless
// unsigned comparison `(static_cast<UInt128>(x) + kNumericMaxAbs) <=
// kNumericTwoMaxAbs`.
inline constexpr UInt128 kNumericMaxAbs =
    kPow10[LogicalType::kMaxNumericPrecision] - UInt128{1};
inline constexpr UInt128 kNumericTwoMaxAbs = kNumericMaxAbs + kNumericMaxAbs;

LogicalType NormalizeNumericSpec(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

// Reads a non-NULL scalar/composite `Value` at logical row `row_idx`,
// normalizing unparameterized `NUMERIC(0, 0)` strictly before calling
// `Value::MakeNumeric` so Debug-build `precision >= 1` assertions hold.
Value ReadNormalizedVectorValue(const Vector& vec, size_t row_idx) {
  if (vec.type().id == TypeId::NUMERIC && vec.type().precision == 0) {
    const LogicalType num_t = NormalizeNumericSpec(vec.type());
    return Value::MakeNumeric(vec.GetNumeric(row_idx), num_t.precision,
                              num_t.scale);
  }
  return vec.GetValue(row_idx);
}

constexpr Int128 JoinSignedNumeric(bool neg, UInt128 mag) noexcept {
  if (mag == 0) {
    return 0;
  }
  return neg ? -static_cast<Int128>(mag) : static_cast<Int128>(mag);
}

// Branchless two's-complement checked addition for `SUM(NUMERIC)`: returns
// `true` iff `a + b` fits in signed `Int128` AND `|a + b| <= 10^38 - 1`.
// Always stores the wrapped result into `*out` so hot batch loops can latch an
// overflow flag without per-row branches or signed-overflow UB.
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
// All arithmetic runs in unsigned `UInt128` modular math (zero signed-overflow
// UB). Because `|S| <= INT64_MAX * (10^38 - 1) < 2^190 << 2^255`, the 256-bit
// accumulator can never overflow or reach `-2^255` before `FinalizeNumericAvg`.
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

// Returns true iff `vec` is unconditionally NULL across all rows (`SQL_NULL`
// type or broadcast `CONSTANT` NULL), enabling O(1) batch aggregate no-ops.
[[nodiscard]] inline bool IsAllNullArgVector(const Vector& vec) noexcept {
  return vec.type().id == TypeId::SQL_NULL ||
         (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0));
}

// Unsigned byte comparison guarding `min_len > 0` before `std::memcmp` so
// empty `std::string_view`s with `data() == nullptr` never trigger UB.
[[nodiscard]] inline int CompareUnsignedBytesSafe(
    std::string_view a, std::string_view b) noexcept {
  const size_t min_len = std::min(a.size(), b.size());
  if (min_len > 0) {
    const int cmp = std::memcmp(a.data(), b.data(), min_len);
    if (cmp != 0) {
      return (cmp < 0) ? -1 : 1;
    }
  }
  return (a.size() < b.size()) ? -1 : ((a.size() > b.size()) ? 1 : 0);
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

// -----------------------------------------------------------------------------
// Compact Binary Serialization Helpers for Spilled Parallel Aggregate States
// -----------------------------------------------------------------------------

template <typename T>
void AppendPod(std::string* out, const T& val) {
  const char* ptr = reinterpret_cast<const char*>(&val);
  out->append(ptr, sizeof(T));
}

template <typename T>
bool ReadPod(std::string_view* sv, T* out) noexcept {
  if (sv->size() < sizeof(T)) {
    return false;
  }
  std::memcpy(out, sv->data(), sizeof(T));
  sv->remove_prefix(sizeof(T));
  return true;
}

void AppendBytes(std::string* out, std::string_view bytes) {
  const uint32_t len = static_cast<uint32_t>(bytes.size());
  AppendPod(out, len);
  out->append(bytes.data(), bytes.size());
}

bool ReadBytes(std::string_view* sv, std::string* out) {
  uint32_t len = 0;
  if (!ReadPod(sv, &len) || sv->size() < len) {
    return false;
  }
  out->assign(sv->data(), len);
  sv->remove_prefix(len);
  return true;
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
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string encoded;
      if (!ReadBytes(sv, &encoded)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "DeserializeNonNullValue: truncated composite");
      }
      if (expected_type.id != tid) {
        return Status::Error(SqlState::INTERNAL_ERROR,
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

// -----------------------------------------------------------------------------
// 1. COUNT (`COUNT(*)` and `COUNT(expr)`)
// -----------------------------------------------------------------------------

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

  const uint32_t* sel = fmt.sel;
  if (group_states == nullptr) {
    size_t delta = 0;
    if (row_indices == nullptr) {
      for (size_t i = 0; i < count; ++i) {
        if (fmt.IsValid(sel[i])) {
          ++delta;
        }
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        if (fmt.IsValid(sel[row_indices[i]])) {
          ++delta;
        }
      }
    }
    auto* st = reinterpret_cast<CountState*>(single_state + state_offset);
    return CheckedAddCount64(&st->count, delta);
  }

  for (size_t i = 0; i < count; ++i) {
    const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
    if (!fmt.IsValid(sel[r])) {
      continue;
    }
    auto* st = reinterpret_cast<CountState*>(group_states[i] + state_offset);
    if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bigint out of range");
    }
  }
  return Status::Ok();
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

struct SumState {
  bool has_value = false;
  int64_t int_sum = 0;
  double float_sum = 0.0;
  Int128 num_sum = 0;
  PgInterval iv_sum{};
};
static_assert(alignof(SumState) == 16,
              "SumState must preserve 16-byte Int128 alignment");

void InitSumState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) SumState{};
}

// Inline two's-complement `NUMERIC` accumulator update for `SumState`.
// Seeds the first value directly (matching PG / scalar semantics), then adds
// subsequent values via branchless `CheckedAddNumeric128`.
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
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const LogicalType arg_type = spec.arg_types[0];

  // Single-target integer helper: initializes register state directly from
  // `*st` so left-to-right non-associative overflow semantics stay bit-exact
  // with scalar `UpdateSumState` across chunk boundaries.
  auto sum_int_kernel = [&]<typename ElemT>() -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      auto* st = reinterpret_cast<SumState*>(single_state + state_offset);
      bool has_val = st->has_value;
      int64_t acc = st->int_sum;

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        const int64_t v = static_cast<int64_t>(data[phys]);
        if (!has_val) {
          acc = v;
          has_val = true;
        } else if (__builtin_add_overflow(acc, v, &acc)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
      }

      st->has_value = has_val;
      st->int_sum = acc;
      return Status::Ok();
    }

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      auto* st = reinterpret_cast<SumState*>(group_states[i] + state_offset);
      const int64_t v = static_cast<int64_t>(data[phys]);
      if (!st->has_value) {
        st->int_sum = v;
        st->has_value = true;
      } else if (__builtin_add_overflow(st->int_sum, v, &st->int_sum)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
    }
    return Status::Ok();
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

        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          const double v = data[phys];
          if (!has_val) {
            // Assign directly so `-0.0` sign bit is preserved identically to
            // scalar `UpdateSumState`.
            acc = v;
            has_val = true;
          } else if (Status err = CheckedAddFloat8(acc, v, &acc); !err.ok()) {
            return err;
          }
        }

        st->has_value = has_val;
        st->float_sum = acc;
        return Status::Ok();
      }

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<SumState*>(group_states[i] + state_offset);
        const double v = data[phys];
        if (!st->has_value) {
          st->float_sum = v;
          st->has_value = true;
        } else if (Status err =
                       CheckedAddFloat8(st->float_sum, v, &st->float_sum);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();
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
          // Seed the first row directly when `!has_val` to preserve exact
          // first-row parity with `AddNumeric128ToSumState`, then accumulate
          // branchlessly in registers.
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
          for (size_t i = 0; i < count; ++i) {
            const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
            const uint32_t phys = sel[r];
            if (!all_valid && !fmt.IsValid(phys)) {
              continue;
            }
            const Int128 v = data[phys];
            if (!has_val) {
              acc = v;
              has_val = true;
            } else {
              overflow |=
                  static_cast<uint8_t>(!CheckedAddNumeric128(acc, v, &acc));
            }
          }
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
          overflow |= static_cast<uint8_t>(!AddNumeric128ToSumState(data[i], st));
        }
      } else {
        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          auto* st =
              reinterpret_cast<SumState*>(group_states[i] + state_offset);
          overflow |=
              static_cast<uint8_t>(!AddNumeric128ToSumState(data[phys], st));
        }
      }
      if (overflow != 0) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const auto* data = fmt.GetData<PgInterval>();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<SumState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        if (!st->has_value) {
          st->iv_sum = data[phys];
          st->has_value = true;
        } else {
          auto added = datetime_utils::AddIntervals(st->iv_sum, data[phys]);
          if (!added.ok()) {
            return added.status();
          }
          st->iv_sum = added.value();
        }
      }
      return Status::Ok();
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
  (void)out_dynamic_bytes_delta;
  if (count == 0) {
    return Status::Ok();
  }

  switch (spec.return_type.id) {
    case TypeId::INT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else if (__builtin_add_overflow(dst->int_sum, src->int_sum,
                                          &dst->int_sum)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
      }
      return Status::Ok();

    case TypeId::FLOAT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else if (Status err = CheckedAddFloat8(dst->float_sum, src->float_sum,
                                                 &dst->float_sum);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();

    case TypeId::NUMERIC:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else if (!AddNumeric128ToSumState(src->num_sum, dst)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "numeric field overflow");
        }
      }
      return Status::Ok();

    case TypeId::INTERVAL:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else {
          auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
          if (!added.ok()) {
            return added.status();
          }
          dst->iv_sum = added.value();
        }
      }
      return Status::Ok();

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SUM::CombineBatch unexpected return type");
  }
}

// -----------------------------------------------------------------------------
// 3. AVG (`INT4`/`INT8`/`FLOAT8` -> `FLOAT8`, `NUMERIC` -> 256-bit exact,
//    `INTERVAL` -> `INTERVAL`)
// -----------------------------------------------------------------------------

struct AvgState {
  int64_t count = 0;
  bool has_value = false;  // Used strictly by FLOAT8 (`NUMERIC` keys off `count`).
  Int128 int128_sum = 0;
  double float_sum = 0.0;
  Int128 num_sum_hi = 0;
  UInt128 num_sum_lo = 0;
  PgInterval iv_sum{};
};
static_assert(alignof(AvgState) == 16,
              "AvgState must preserve 16-byte Int128 alignment");

void InitAvgState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) AvgState{};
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

  // Convert 256-bit two's-complement sum `(num_sum_hi, num_sum_lo)` into
  // sign-magnitude ONCE at finalization: negate via `~x + 1` with carry from
  // the low 128-bit limb into the high limb iff `~mag_lo + 1 == 0`.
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

  const UInt128 mid_num =
      (static_cast<UInt128>(rem) << 64) | (mag_lo >> 64);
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

  const uint32_t shift =
      static_cast<uint32_t>(out_type.scale - in_type.scale);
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
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const LogicalType arg_type = spec.arg_types[0];

  auto avg_int_kernel = [&]<typename ElemT>() -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      // `Int128` addition is associative and cannot overflow for `INT4`/`INT8`
      // within `int64_t` count limits, so a pure register loop is exact.
      Int128 local_sum = 0;
      size_t local_cnt = 0;
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        local_sum += static_cast<Int128>(data[phys]);
        ++local_cnt;
      }

      auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
      if (Status err = CheckedAddCount64(&st->count, local_cnt); !err.ok()) {
        return err;
      }
      st->int128_sum += local_sum;
      return Status::Ok();
    }

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      auto* st = reinterpret_cast<AvgState*>(group_states[i] + state_offset);
      if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      st->int128_sum += static_cast<Int128>(data[phys]);
    }
    return Status::Ok();
  };

  switch (arg_type.id) {
    case TypeId::INT4:
      return avg_int_kernel.template operator()<int32_t>();

    case TypeId::INT8:
      return avg_int_kernel.template operator()<int64_t>();

    case TypeId::FLOAT8: {
      const auto* data = fmt.GetData<double>();
      if (group_states == nullptr) {
        // Initialize directly from `*st` to preserve left-to-right overflow
        // and `-0.0` semantics identically to scalar `UpdateAvgState`.
        auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
        bool has_val = st->has_value;
        double acc = st->float_sum;
        int64_t cnt = st->count;

        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          if (__builtin_add_overflow(cnt, int64_t{1}, &cnt)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          const double v = data[phys];
          if (!has_val) {
            acc = v;
            has_val = true;
          } else if (Status err = CheckedAddFloat8(acc, v, &acc); !err.ok()) {
            return err;
          }
        }

        st->has_value = has_val;
        st->float_sum = acc;
        st->count = cnt;
        return Status::Ok();
      }

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<AvgState*>(group_states[i] + state_offset);
        if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        const double v = data[phys];
        if (!st->has_value) {
          st->float_sum = v;
          st->has_value = true;
        } else if (Status err =
                       CheckedAddFloat8(st->float_sum, v, &st->float_sum);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();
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
          for (size_t i = 0; i < count; ++i) {
            const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
            const uint32_t phys = sel[r];
            if (!all_valid && !fmt.IsValid(phys)) {
              continue;
            }
            AccumulateSigned256TwosComp(data[phys], &sum_hi, &sum_lo);
            ++valid_count;
          }
        }

        // Validate 64-bit count overflow BEFORE committing the updated 256-bit
        // sum into `*st` (matching `avg_int_kernel`).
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
        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          auto* st =
              reinterpret_cast<AvgState*>(group_states[i] + state_offset);
          count_ovf |= static_cast<uint8_t>(
              __builtin_add_overflow(st->count, int64_t{1}, &st->count));
          AccumulateSigned256TwosComp(data[phys], &st->num_sum_hi,
                                      &st->num_sum_lo);
        }
      }
      if (count_ovf != 0) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const auto* data = fmt.GetData<PgInterval>();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<AvgState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        if (st->count == 0) {
          st->iv_sum = data[phys];
          st->count = 1;
        } else {
          auto added = datetime_utils::AddIntervals(st->iv_sum, data[phys]);
          if (!added.ok()) {
            return added.status();
          }
          if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          st->iv_sum = added.value();
        }
      }
      return Status::Ok();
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
  (void)out_dynamic_bytes_delta;
  if (count == 0) {
    return Status::Ok();
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::CombineBatch missing argument type");
  }

  switch (spec.arg_types[0].id) {
    case TypeId::INT4:
    case TypeId::INT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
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
          dst->int128_sum += src->int128_sum;
        }
      }
      return Status::Ok();

    case TypeId::FLOAT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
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
          if (Status err = CheckedAddFloat8(dst->float_sum, src->float_sum,
                                            &dst->float_sum);
              !err.ok()) {
            return err;
          }
        }
      }
      return Status::Ok();

    case TypeId::NUMERIC:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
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
          CombineSigned256TwosComp(src->num_sum_hi, src->num_sum_lo,
                                   &dst->num_sum_hi, &dst->num_sum_lo);
        }
      }
      return Status::Ok();

    case TypeId::INTERVAL:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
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
          auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
          if (!added.ok()) {
            return added.status();
          }
          dst->iv_sum = added.value();
        }
      }
      return Status::Ok();

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AVG::CombineBatch unexpected argument type");
  }
}

// -----------------------------------------------------------------------------
// 4. MIN & MAX (All Ordered SQL Scalar Types, Non-Trivial State with Destroy)
// -----------------------------------------------------------------------------

// Forward declaration (defined in §7 below) used by `DynamicBytesMinMaxState`
// so variable-length `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` values report
// accurate heap bytes for `HashAgg` and out-of-core `Window` segment-tree
// budgets.
uint64_t EstimateValueHeapBytes(const Value& val) noexcept;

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

  // Generic primitive kernel: scans single-target batches purely in registers
  // (constructing at most ONE `Value` per batch) and avoids constructing
  // `Value` on non-improving rows in grouped scatter mode. When `TrackBytes`
  // is true (`TEXT`, `BYTEA`, `JSONB`), accumulates the signed net byte delta
  // into `*out_dynamic_bytes_delta` without touching fixed-width paths.
  auto minmax_primitive = [&]<typename ElemT, bool TrackBytes = false,
                              typename CmpFn, typename ExtractFn,
                              typename MakeValFn>(
                              CmpFn cmp_fn, ExtractFn extract_fn,
                              MakeValFn make_val_fn) -> Status {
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
        auto* st =
            reinterpret_cast<MinMaxState*>(single_state + state_offset);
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
      auto* st =
          reinterpret_cast<MinMaxState*>(group_states[i] + state_offset);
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
      // Normalize unparameterized `NUMERIC(0, 0)` strictly before calling
      // `Value::MakeNumeric` so Debug-build `precision >= 1` assertions hold
      // identically to scalar `UpdateMinMaxState`.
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

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      // Composite `GetValue` takes the *logical* row index `r` (not `phys`) so
      // `DICTIONARY` selections apply once.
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
    const auto* src = reinterpret_cast<const MinMaxState*>(
        src_group_states[i] + state_offset);
    if (!src->val.has_value()) {
      continue;
    }
    auto* dst =
        reinterpret_cast<MinMaxState*>(dst_group_states[i] + state_offset);
    if (!dst->val.has_value()) {
      if (track_delta) {
        batch_delta +=
            static_cast<int64_t>(EstimateValueHeapBytes(*src->val));
      }
      dst->val = src->val;
      continue;
    }
    const int cmp = CompareNonNullPgValues(*src->val, *dst->val);
    if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
      if (track_delta) {
        const uint64_t old_bytes = EstimateValueHeapBytes(*dst->val);
        const uint64_t new_bytes = EstimateValueHeapBytes(*src->val);
        batch_delta += static_cast<int64_t>(new_bytes) -
                       static_cast<int64_t>(old_bytes);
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
// 5. STRING_AGG(value, delimiter) (Non-Trivial State with Associative Combine)
// -----------------------------------------------------------------------------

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
// 6. BOOL_AND (alias EVERY) & BOOL_OR
// -----------------------------------------------------------------------------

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
  const uint8_t flags = static_cast<uint8_t>((st->has_value ? 1u : 0u) |
                                             (st->acc ? 2u : 0u));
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
    // Only short-circuit upfront when the absorbing value (`false` for AND,
    // `true` for OR) has ALREADY been observed on a valid row!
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
    auto* st =
        reinterpret_cast<BoolAggState*>(group_states[i] + state_offset);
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
// 7. ARRAY_AGG(expr) (Collects All Elements Including NULLs; Empty -> SQL NULL)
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

// -----------------------------------------------------------------------------
// 9. ANY_VALUE (`anyelement -> anyelement`, PostgreSQL 16 standard)
// -----------------------------------------------------------------------------
//
// Captures the first non-NULL input value observed per group in O(1) with zero
// value comparisons, skipping all subsequent inputs once `has_value == true`.
// Supports every RockSQL `LogicalType` (scalars, `NUMERIC`, `TEXT`, `JSONB`,
// `ARRAY`, `STRUCT`), parallel `Combine`, and `work_mem` HashAgg spill.
// Also serves as the zero-comparison carrier for `GROUP BY`
// functional-dependency key pruning.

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

  // Single-target mode: O(1) short-circuit if already populated; otherwise scan
  // only up to the first non-NULL row without touching subsequent elements.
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

  // Fixed-width grouped scatter: check `st->has_value` strictly BEFORE
  // touching `sel[r]` / `IsValid` / `data[phys]` so duplicate rows per group
  // skip vector memory accesses entirely.
  auto any_fixed = [&]<typename ElemT, typename MakeValFn>(
                       MakeValFn make_val_fn) -> Status {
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
      return any_fixed.template operator()<Int128>(
          [num_t](Int128 x) {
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
      return any_varlen([](std::string_view sv) {
        return Value::MakeText(std::string(sv));
      });

    case TypeId::BYTEA:
      return any_varlen([](std::string_view sv) {
        return Value::MakeBytea(std::string(sv));
      });

    case TypeId::JSONB:
      return any_varlen([](std::string_view sv) {
        return Value::MakeJsonb(std::string(sv));
      });

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      // Composite `GetValue` takes the *logical* row index `r` (not `phys`) so
      // `DICTIONARY` selections apply once.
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

void AttachAggregateKernels(FunctionRegistry& registry) {
  registry.AttachAggregateKernel(
      "count", AggregateKernelSpec{
                   .state_size = sizeof(CountState),
                   .state_align = alignof(CountState),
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

  registry.AttachAggregateKernel(
      "sum", AggregateKernelSpec{
                 .state_size = sizeof(SumState),
                 .state_align = alignof(SumState),
                 .init = &InitSumState,
                 .update = &UpdateSumState,
                 .combine = &CombineSumState,
                 .finalize = &FinalizeSumState,
                 .destroy = nullptr,
                 .serialize = &SerializeSumState,
                 .deserialize = &DeserializeSumState,
                 .dynamic_growth = AggDynamicGrowthKind::NONE,
                 .update_batch = &UpdateSumBatch,
                 .combine_batch = &CombineSumBatch,
             });

  registry.AttachAggregateKernel(
      "avg", AggregateKernelSpec{
                 .state_size = sizeof(AvgState),
                 .state_align = alignof(AvgState),
                 .init = &InitAvgState,
                 .update = &UpdateAvgState,
                 .combine = &CombineAvgState,
                 .finalize = &FinalizeAvgState,
                 .destroy = nullptr,
                 .serialize = &SerializeAvgState,
                 .deserialize = &DeserializeAvgState,
                 .dynamic_growth = AggDynamicGrowthKind::NONE,
                 .update_batch = &UpdateAvgBatch,
                 .combine_batch = &CombineAvgBatch,
             });

  registry.AttachAggregateKernel(
      "min", AggregateKernelSpec{
                 .state_size = sizeof(MinMaxState),
                 .state_align = alignof(MinMaxState),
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

  registry.AttachAggregateKernel(
      "max", AggregateKernelSpec{
                 .state_size = sizeof(MinMaxState),
                 .state_align = alignof(MinMaxState),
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

  registry.AttachAggregateKernel(
      "string_agg", AggregateKernelSpec{
                        .state_size = sizeof(StringAggState),
                        .state_align = alignof(StringAggState),
                        .init = &InitStringAggState,
                        .update = &UpdateStringAggState,
                        .combine = &CombineStringAggState,
                        .finalize = &FinalizeStringAggState,
                        .destroy = &DestroyStringAggState,
                        .serialize = &SerializeStringAggState,
                        .deserialize = &DeserializeStringAggState,
                        .dynamic_bytes = &DynamicBytesStringAggState,
                        .dynamic_growth =
                            AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
                    });

  registry.AttachAggregateKernel(
      "bool_and", AggregateKernelSpec{
                      .state_size = sizeof(BoolAggState),
                      .state_align = alignof(BoolAggState),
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

  registry.AttachAggregateKernel(
      "bool_or", AggregateKernelSpec{
                     .state_size = sizeof(BoolAggState),
                     .state_align = alignof(BoolAggState),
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

  registry.AttachAggregateKernel(
      "array_agg", AggregateKernelSpec{
                       .state_size = sizeof(ArrayAggState),
                       .state_align = alignof(ArrayAggState),
                       .init = &InitArrayAggState,
                       .update = &UpdateArrayAggState,
                       .combine = &CombineArrayAggState,
                       .finalize = &FinalizeArrayAggState,
                       .destroy = &DestroyArrayAggState,
                       .serialize = &SerializeArrayAggState,
                       .deserialize = &DeserializeArrayAggState,
                       .dynamic_bytes = &DynamicBytesArrayAggState,
                       .dynamic_growth =
                           AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
                   });

  registry.AttachAggregateKernel(
      "any_value", AggregateKernelSpec{
                       .state_size = sizeof(AnyValueState),
                       .state_align = alignof(AnyValueState),
                       .init = &InitAnyValueState,
                       .update = &UpdateAnyValueState,
                       .combine = &CombineAnyValueState,
                       .finalize = &FinalizeAnyValueState,
                       .destroy = &DestroyAnyValueState,
                       .serialize = &SerializeAnyValueState,
                       .deserialize = &DeserializeAnyValueState,
                       .dynamic_bytes = &DynamicBytesAnyValueState,
                       .dynamic_growth =
                           AggDynamicGrowthKind::BOUNDED_PER_GROUP,
                       .update_batch = &UpdateAnyValueBatch,
                       .combine_batch = &CombineAnyValueBatch,
                   });
}

}  // namespace rocksql::exec_function_detail
