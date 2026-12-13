// =============================================================================
// execution/expr/vector_cast.cpp — Unboxed Vectorized `CAST` Engine
// =============================================================================
//
// Evaluates `CAST(src AS target)` across `count` rows without per-row `Value`
// boxing (`std::variant`) for all hot scalar pairs:
//   - Lossless & checked fixed-width numeric/boolean casts (`INT4`, `INT8`,
//     `FLOAT8`, `BOOLEAN`) with SIMD-friendly `FLAT && all_valid` loops
//   - Fixed-point `NUMERIC` conversions (`INT4`/`INT8`/`FLOAT8`/`NUMERIC` <->
//     `NUMERIC(p, s)`) delegating to single-source-of-truth `scalar_cast::*`
//   - Temporal casts (`DATE` <-> `TIMESTAMP` <-> `TIMESTAMPTZ`) hoisting
//     `tz` (defaulting to UTC) once per batch
//   - Hot scalar `-> TEXT` formatting directly via stack buffers into
//     `out->AddString()` and hot `TEXT ->` scalar parsing directly into typed
//     `out->GetData<OutT>()`
//   - Cold / composite casts (`ARRAY`, `STRUCT`, `JSONB`, `UUID`, `BYTEA`,
//     `INTERVAL`, and unsupported cast errors) fall back to `Value::CastTo`
//
// Invariants:
//   - Unparameterized `NUMERIC(0, 0)` is normalized to `NUMERIC(18, 6)` on both
//     `src_type` and `target`, and `out` is re-initialized with the normalized
//     `target` whenever `out->type() != target` so `GetValue()`/`SetValue()`
//     never observe unnormalized `(0, 0)` modifiers.
//   - NULL rows are skipped strictly BEFORE checked conversions, preserving
//     PostgreSQL NULL-before-error semantics (`NULL::INT4` never fails).
// =============================================================================

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/expr/expr_internal.hpp"
#include "runtime/vector/validity_mask.hpp"

namespace rocksql::expr_detail {
namespace {

constexpr std::array<UInt128, 39> BuildCastPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kCastPow10 = BuildCastPow10Table();
inline constexpr UInt128 kCastMaxUInt128 = ~UInt128{0};

// Normalizes unparameterized `NUMERIC(0, 0)` to default `NUMERIC(18, 6)`.
[[nodiscard]] LogicalType NormalizeNumericCastType(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

// Layout runner shared by `EvalNumericScaleUpCast` (`diff == 0` and `diff > 0`
// specializations) so `FLAT && all_valid` and `DICTIONARY && all_valid` paths
// accumulate overflow branchlessly while nullable batches preserve exact
// NULL-before-error semantics.
template <typename SrcT, typename ConvertFn>
Status RunNumericScaleUpLoop(const Vector& src, size_t count,
                             const UnifiedVectorFormat& fmt, Vector* out,
                             ConvertFn&& convert_one) {
  out->Reset(count);
  Int128* __restrict dst = out->GetData<Int128>();
  const SrcT* __restrict s = fmt.GetData<SrcT>();

  if (src.vector_type() == VectorType::FLAT && fmt.all_valid) {
    uint8_t overflow = 0;
    for (size_t i = 0; i < count; ++i) {
      overflow |= static_cast<uint8_t>(!convert_one(s[i], &dst[i]));
    }
    if (overflow != 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    return Status::Ok();
  }

  if (fmt.all_valid) {
    uint8_t overflow = 0;
    const uint32_t* sel = fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      overflow |= static_cast<uint8_t>(!convert_one(s[sel[i]], &dst[i]));
    }
    if (overflow != 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* sel = fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t idx = sel[i];
    if (!fmt.IsValid(idx)) {
      out_val.SetInvalid(i);
      continue;
    }
    if (!convert_one(s[idx], &dst[i])) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
  }
  return Status::Ok();
}

// Hoisted fast path for `INT4`/`INT8`/`NUMERIC -> NUMERIC` conversions when
// `target.scale >= src_scale`:
//   - `diff == 0` (same-scale narrowing `NUMERIC(p1, s) -> NUMERIC(p2, s)` or
//     `INT4`/`INT8` -> `NUMERIC(p, 0)`): skips `factor = 1` multiplication and
//     uses the exact branchless two's-complement range check
//     `(UInt128(v) + max_abs) <= two_max_abs` (safe across all `Int128` values
//     since `max_abs <= 10^38 - 1 < 2^127` and `(2^127 - 1) + max_abs < 2^128`).
//   - `diff > 0`: precomputes `factor = 10^diff`, `max_before_mul =
//     UINT128_MAX / factor`, and `limit = 10^p` once per batch.
template <typename SrcT>
Status EvalNumericScaleUpCast(const Vector& src, uint8_t src_scale,
                              LogicalType target, size_t count,
                              const UnifiedVectorFormat& fmt, Vector* out) {
  if (!LogicalType::IsValidNumericSpec(target.precision, target.scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "invalid NUMERIC precision/scale specification");
  }

  const uint8_t diff = static_cast<uint8_t>(target.scale - src_scale);
  const UInt128 limit = kCastPow10[target.precision];

  if (diff == 0) {
    const UInt128 max_abs = limit - UInt128{1};
    const UInt128 two_max_abs = max_abs + max_abs;
    return RunNumericScaleUpLoop<SrcT>(
        src, count, fmt, out,
        [max_abs, two_max_abs](SrcT raw, Int128* dst_val) noexcept -> bool {
          const Int128 v = static_cast<Int128>(raw);
          *dst_val = v;
          return (static_cast<UInt128>(v) + max_abs) <= two_max_abs;
        });
  }

  const UInt128 factor = kCastPow10[diff];
  const UInt128 max_before_mul = kCastMaxUInt128 / factor;
  return RunNumericScaleUpLoop<SrcT>(
      src, count, fmt, out,
      [factor, max_before_mul, limit](SrcT raw,
                                      Int128* dst_val) noexcept -> bool {
        const Int128 v = static_cast<Int128>(raw);
        const bool neg = (v < 0);
        UInt128 mag = neg ? (UInt128{0} - static_cast<UInt128>(v))
                          : static_cast<UInt128>(v);
        if (mag > max_before_mul) {
          return false;
        }
        mag *= factor;
        if (mag >= limit) {
          return false;
        }
        *dst_val = (neg && mag != 0) ? -static_cast<Int128>(mag)
                                     : static_cast<Int128>(mag);
        return true;
      });
}

// Evaluates an infallible fixed-width cast `SrcT -> DstT` with a tight
// auto-vectorizable `FLAT && all_valid` fast path and `UnifiedVectorFormat`
// general path for `DICTIONARY` and nullable batches.
template <typename SrcT, typename DstT, typename Fn>
Status EvalInfallibleFixedCast(const Vector& src, size_t count,
                               const UnifiedVectorFormat& fmt, Vector* out,
                               Fn&& fn) {
  out->Reset(count);
  DstT* __restrict dst = out->GetData<DstT>();
  const SrcT* __restrict s = fmt.GetData<SrcT>();

  if (src.vector_type() == VectorType::FLAT && fmt.all_valid) {
    for (size_t i = 0; i < count; ++i) {
      dst[i] = fn(s[i]);
    }
    return Status::Ok();
  }

  if (fmt.all_valid) {
    const uint32_t* sel = fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = fn(s[sel[i]]);
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* sel = fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t idx = sel[i];
    if (!fmt.IsValid(idx)) {
      out_val.SetInvalid(i);
      continue;
    }
    dst[i] = fn(s[idx]);
  }
  return Status::Ok();
}

// Evaluates a fallible fixed-width cast `SrcT -> Result<DstT>` preserving exact
// row-order errors and NULL-before-error semantics.
template <typename SrcT, typename DstT, typename Fn>
Status EvalFallibleFixedCast(const Vector& src, size_t count,
                             const UnifiedVectorFormat& fmt, Vector* out,
                             Fn&& fn) {
  out->Reset(count);
  DstT* __restrict dst = out->GetData<DstT>();
  const SrcT* __restrict s = fmt.GetData<SrcT>();

  if (src.vector_type() == VectorType::FLAT && fmt.all_valid) {
    for (size_t i = 0; i < count; ++i) {
      auto res = fn(s[i]);
      if (!res.ok()) {
        return res.status();
      }
      dst[i] = res.value();
    }
    return Status::Ok();
  }

  if (fmt.all_valid) {
    const uint32_t* sel = fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      auto res = fn(s[sel[i]]);
      if (!res.ok()) {
        return res.status();
      }
      dst[i] = res.value();
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* sel = fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t idx = sel[i];
    if (!fmt.IsValid(idx)) {
      out_val.SetInvalid(i);
      continue;
    }
    auto res = fn(s[idx]);
    if (!res.ok()) {
      return res.status();
    }
    dst[i] = res.value();
  }
  return Status::Ok();
}

// Evaluates `SrcT -> TEXT` directly into `out->GetData<std::string_view>()`
// using `out->AddString(...)`, completely eliminating per-row `Value` boxing.
template <typename SrcT, typename FormatFn>
Status EvalToTextCast(const Vector& src, size_t count,
                      const UnifiedVectorFormat& fmt, Vector* out,
                      FormatFn&& format_fn) {
  out->Reset(count);
  std::string_view* __restrict dst = out->GetData<std::string_view>();
  const SrcT* __restrict s = fmt.GetData<SrcT>();

  if (src.vector_type() == VectorType::FLAT && fmt.all_valid) {
    for (size_t i = 0; i < count; ++i) {
      dst[i] = format_fn(s[i], out);
    }
    return Status::Ok();
  }

  if (fmt.all_valid) {
    const uint32_t* sel = fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = format_fn(s[sel[i]], out);
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* sel = fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t idx = sel[i];
    if (!fmt.IsValid(idx)) {
      out_val.SetInvalid(i);
      continue;
    }
    dst[i] = format_fn(s[idx], out);
  }
  return Status::Ok();
}

// Evaluates `TEXT -> DstT` directly from `std::string_view` payload into
// `out->GetData<DstT>()`, bypassing `Value` boxing on every row.
template <typename DstT, typename ParseFn>
Status EvalFromTextCast(const Vector& src, size_t count,
                        const UnifiedVectorFormat& fmt, Vector* out,
                        ParseFn&& parse_fn) {
  out->Reset(count);
  DstT* __restrict dst = out->GetData<DstT>();
  const std::string_view* __restrict s = fmt.GetData<std::string_view>();

  if (src.vector_type() == VectorType::FLAT && fmt.all_valid) {
    for (size_t i = 0; i < count; ++i) {
      auto res = parse_fn(s[i]);
      if (!res.ok()) {
        return res.status();
      }
      dst[i] = static_cast<DstT>(res.value());
    }
    return Status::Ok();
  }

  if (fmt.all_valid) {
    const uint32_t* sel = fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      auto res = parse_fn(s[sel[i]]);
      if (!res.ok()) {
        return res.status();
      }
      dst[i] = static_cast<DstT>(res.value());
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* sel = fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t idx = sel[i];
    if (!fmt.IsValid(idx)) {
      out_val.SetInvalid(i);
      continue;
    }
    auto res = parse_fn(s[idx]);
    if (!res.ok()) {
      return res.status();
    }
    dst[i] = static_cast<DstT>(res.value());
  }
  return Status::Ok();
}

// Checked `INT8 -> INT4` narrowing with straight-line overflow accumulation on
// the `FLAT && all_valid` fast path so compilers can auto-vectorize range checks.
Status EvalInt8ToInt4Cast(const Vector& src, size_t count,
                          const UnifiedVectorFormat& fmt, Vector* out) {
  out->Reset(count);
  int32_t* __restrict dst = out->GetData<int32_t>();
  const int64_t* __restrict s = fmt.GetData<int64_t>();
  constexpr int64_t kMinI32 = std::numeric_limits<int32_t>::min();
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();

  if (src.vector_type() == VectorType::FLAT && fmt.all_valid) {
    uint8_t overflow = 0;
    for (size_t i = 0; i < count; ++i) {
      const int64_t v = s[i];
      overflow |= static_cast<uint8_t>(v < kMinI32 || v > kMaxI32);
      dst[i] = static_cast<int32_t>(v);
    }
    if (overflow != 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "integer out of range");
    }
    return Status::Ok();
  }

  return EvalFallibleFixedCast<int64_t, int32_t>(
      src, count, fmt, out, [](int64_t v) -> Result<int32_t> {
        if (v < kMinI32 || v > kMaxI32) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return static_cast<int32_t>(v);
      });
}

// Fallback row loop delegating cold/composite casts (`ARRAY`, `STRUCT`,
// `JSONB`, `UUID`, `BYTEA`, `INTERVAL`, unsupported pairs) to `Value::CastTo`.
Status EvalCastFallbackRowLoop(const Vector& src, LogicalType target,
                               size_t count, Vector* out,
                               const TimeZoneSpec* tz) {
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (src.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    auto casted = src.GetValue(i).CastTo(target, tz);
    if (!casted.ok()) {
      return casted.status();
    }
    out->SetValue(i, casted.value());
  }
  return Status::Ok();
}

}  // namespace

Status EvalCastVectorized(const Vector& src, LogicalType target, size_t count,
                          UnifiedVectorFormat* fmt, Vector* out,
                          const TimeZoneSpec* tz) {
  const TimeZoneSpec* active_tz = (tz != nullptr) ? tz : UtcTimeZone().get();
  if (fmt == nullptr || out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EvalCastVectorized requires non-null fmt and out");
  }

  if (target.id == TypeId::INVALID) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Cannot cast to INVALID type");
  }

  // Normalize unparameterized `NUMERIC(0, 0)` on both `target` and `src_type`
  // so `out->type_` ALWAYS carries valid `(18, 6)` modifiers on both `CONSTANT`
  // and `FLAT`/`DICTIONARY` outputs (preventing `Value::MakeNumeric` and
  // `Vector::SetValue` scale assertions).
  target = NormalizeNumericCastType(target);
  const LogicalType src_type = NormalizeNumericCastType(src.type());

  if (count == 0) {
    if (out->type() != target) {
      *out = Vector(target, 0);
    } else {
      out->Reset(0);
    }
    return Status::Ok();
  }

  // Untyped `SQL_NULL` input: every row is NULL regardless of layout.
  if (src_type.id == TypeId::SQL_NULL) {
    out->SetConstant(Value::Null(target));
    return Status::Ok();
  }

  // Constant input fast path: compute row 0 once and broadcast without
  // allocating a `count`-sized flat output buffer.
  if (src.vector_type() == VectorType::CONSTANT) {
    if (src.IsNull(0)) {
      out->SetConstant(Value::Null(target));
      return Status::Ok();
    }

    auto casted = src.GetValue(0).CastTo(target, active_tz);
    if (!casted.ok()) {
      return casted.status();
    }
    out->SetConstant(casted.value());
    return Status::Ok();
  }

  // Zero-copy identity fast path (only when underlying `src.type()` already
  // matches normalized `target`, preventing `Reference()` from regressing
  // normalized `NUMERIC(18, 6)` back to `NUMERIC(0, 0)`).
  if (src_type == target && src.type() == target) {
    out->Reference(src);
    return Status::Ok();
  }

  // Zero-copy same-scale widening `NUMERIC` fast path (e.g., `NUMERIC(4, 2) ->
  // NUMERIC(12, 2)` or `NUMERIC(0, 0) -> NUMERIC(18, 6)` / `NUMERIC(24, 6)`):
  // the underlying `Int128` payload is bit-identical and cannot overflow when
  // `target.precision >= src_type.precision`, so alias the backing buffer and
  // selection vector directly with zero allocation or row copies.
  if (src_type.id == TypeId::NUMERIC && target.id == TypeId::NUMERIC &&
      LogicalType::IsValidNumericSpec(src_type.precision, src_type.scale) &&
      LogicalType::IsValidNumericSpec(target.precision, target.scale) &&
      target.scale == src_type.scale &&
      target.precision >= src_type.precision) {
    out->ReferenceReinterpretingNumericPrecision(src, target);
    return Status::Ok();
  }

  if (out->type() != target) {
    *out = Vector(target, count);
  }

  src.ToUnifiedFormat(count, fmt);

  // Casting into untyped `SQL_NULL` succeeds only if every input row is NULL;
  // any non-NULL row raises `FEATURE_NOT_SUPPORTED` (`Value::CastTo` parity).
  if (target.id == TypeId::SQL_NULL) {
    if (fmt->all_valid) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "Cannot cast non-null value to untyped NULL");
    }
    for (size_t i = 0; i < count; ++i) {
      if (fmt->IsValid(fmt->get_index(i))) {
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "Cannot cast non-null value to untyped NULL");
      }
    }
    out->SetConstant(Value::Null(target));
    return Status::Ok();
  }

  // ---------------------------------------------------------------------------
  // Hot `-> TEXT` Unboxed Formatting (Zero `Value` Boxing)
  // ---------------------------------------------------------------------------
  if (target.id == TypeId::TEXT) {
    switch (src_type.id) {
      case TypeId::BOOLEAN:
        return EvalToTextCast<uint8_t>(
            src, count, *fmt, out, [](uint8_t b, Vector* dst_vec) {
              return dst_vec->AddString(b != 0 ? "t" : "f");
            });

      case TypeId::INT4:
        return EvalToTextCast<int32_t>(
            src, count, *fmt, out, [](int32_t v, Vector* dst_vec) {
              char buf[16];
              return dst_vec->AddString(scalar_cast::FormatInt4ToBuf(v, buf));
            });

      case TypeId::INT8:
        return EvalToTextCast<int64_t>(
            src, count, *fmt, out, [](int64_t v, Vector* dst_vec) {
              char buf[32];
              return dst_vec->AddString(scalar_cast::FormatInt8ToBuf(v, buf));
            });

      case TypeId::FLOAT8:
        return EvalToTextCast<double>(
            src, count, *fmt, out, [](double d, Vector* dst_vec) {
              char buf[64];
              return dst_vec->AddString(scalar_cast::FormatFloat8ToBuf(d, buf));
            });

      case TypeId::NUMERIC: {
        const uint8_t src_scale = src_type.scale;
        return EvalToTextCast<Int128>(
            src, count, *fmt, out, [src_scale](Int128 raw, Vector* dst_vec) {
              char buf[64];
              return dst_vec->AddString(
                  scalar_cast::FormatNumericToBuf(raw, src_scale, buf));
            });
      }

      case TypeId::DATE:
        return EvalToTextCast<int32_t>(
            src, count, *fmt, out, [](int32_t d, Vector* dst_vec) {
              return dst_vec->AddString(
                  datetime_utils::FormatIsoDate(static_cast<int64_t>(d)));
            });

      case TypeId::TIMESTAMP:
        return EvalToTextCast<int64_t>(
            src, count, *fmt, out, [](int64_t ts, Vector* dst_vec) {
              return dst_vec->AddString(scalar_cast::FormatTimestampRaw(ts));
            });

      case TypeId::TIMESTAMPTZ: {
        // Hoist thread-local session timezone lookup once per batch.
        const TimeZoneSpec* tz = active_tz;
        return EvalToTextCast<int64_t>(
            src, count, *fmt, out, [tz](int64_t ts, Vector* dst_vec) {
              return dst_vec->AddString(
                  scalar_cast::FormatTimestampTzRaw(ts, tz));
            });
      }

      default:
        return EvalCastFallbackRowLoop(src, target, count, out, active_tz);
    }
  }

  // ---------------------------------------------------------------------------
  // Hot `TEXT ->` Unboxed Parsing (Zero `Value` Boxing)
  // ---------------------------------------------------------------------------
  if (src_type.id == TypeId::TEXT) {
    switch (target.id) {
      case TypeId::BOOLEAN:
        return EvalFromTextCast<uint8_t>(
            src, count, *fmt, out,
            [](std::string_view sv) { return scalar_cast::ParseBoolRaw(sv); });

      case TypeId::INT4:
        return EvalFromTextCast<int32_t>(
            src, count, *fmt, out,
            [](std::string_view sv) { return scalar_cast::ParseInt4Raw(sv); });

      case TypeId::INT8:
        return EvalFromTextCast<int64_t>(
            src, count, *fmt, out,
            [](std::string_view sv) { return scalar_cast::ParseInt8Raw(sv); });

      case TypeId::FLOAT8:
        return EvalFromTextCast<double>(src, count, *fmt, out,
                                        [](std::string_view sv) {
                                          return scalar_cast::ParseFloat8Raw(
                                              sv);
                                        });

      case TypeId::NUMERIC:
        return EvalFromTextCast<Int128>(
            src, count, *fmt, out, [target](std::string_view sv) {
              return scalar_cast::ParseNumericRaw(target, sv);
            });

      case TypeId::DATE:
        return EvalFromTextCast<int32_t>(
            src, count, *fmt, out,
            [](std::string_view sv) { return scalar_cast::ParseDateRaw(sv); });

      case TypeId::TIMESTAMP:
        return EvalFromTextCast<int64_t>(
            src, count, *fmt, out, [](std::string_view sv) {
              return scalar_cast::ParseTimestampRaw(sv);
            });

      case TypeId::TIMESTAMPTZ: {
        // Hoist session timezone lookup once per batch.
        const TimeZoneSpec* tz = active_tz;
        return EvalFromTextCast<int64_t>(
            src, count, *fmt, out, [tz](std::string_view sv) {
              return scalar_cast::ParseTimestampTzRaw(sv, tz);
            });
      }

      default:
        return EvalCastFallbackRowLoop(src, target, count, out, active_tz);
    }
  }

  // ---------------------------------------------------------------------------
  // Hot Fixed-Width Scalar, NUMERIC & Temporal Casts
  // ---------------------------------------------------------------------------
  switch (src_type.id) {
    case TypeId::BOOLEAN:
      if (target.id == TypeId::INT4) {
        return EvalInfallibleFixedCast<uint8_t, int32_t>(
            src, count, *fmt, out,
            [](uint8_t b) noexcept { return b != 0 ? int32_t{1} : int32_t{0}; });
      }
      if (target.id == TypeId::INT8) {
        return EvalInfallibleFixedCast<uint8_t, int64_t>(
            src, count, *fmt, out,
            [](uint8_t b) noexcept { return b != 0 ? int64_t{1} : int64_t{0}; });
      }
      break;

    case TypeId::INT4:
      if (target.id == TypeId::INT8) {
        return EvalInfallibleFixedCast<int32_t, int64_t>(
            src, count, *fmt, out,
            [](int32_t v) noexcept { return static_cast<int64_t>(v); });
      }
      if (target.id == TypeId::FLOAT8) {
        return EvalInfallibleFixedCast<int32_t, double>(
            src, count, *fmt, out,
            [](int32_t v) noexcept { return static_cast<double>(v); });
      }
      if (target.id == TypeId::BOOLEAN) {
        return EvalInfallibleFixedCast<int32_t, uint8_t>(
            src, count, *fmt, out,
            [](int32_t v) noexcept { return static_cast<uint8_t>(v != 0); });
      }
      if (target.id == TypeId::NUMERIC) {
        return EvalNumericScaleUpCast<int32_t>(src, /*src_scale=*/0, target,
                                               count, *fmt, out);
      }
      break;

    case TypeId::INT8:
      if (target.id == TypeId::INT4) {
        return EvalInt8ToInt4Cast(src, count, *fmt, out);
      }
      if (target.id == TypeId::FLOAT8) {
        return EvalInfallibleFixedCast<int64_t, double>(
            src, count, *fmt, out,
            [](int64_t v) noexcept { return static_cast<double>(v); });
      }
      if (target.id == TypeId::BOOLEAN) {
        return EvalInfallibleFixedCast<int64_t, uint8_t>(
            src, count, *fmt, out,
            [](int64_t v) noexcept { return static_cast<uint8_t>(v != 0); });
      }
      if (target.id == TypeId::NUMERIC) {
        return EvalNumericScaleUpCast<int64_t>(src, /*src_scale=*/0, target,
                                               count, *fmt, out);
      }
      break;

    case TypeId::FLOAT8:
      if (target.id == TypeId::INT4) {
        return EvalFallibleFixedCast<double, int32_t>(
            src, count, *fmt, out,
            [](double d) { return scalar_cast::Float8ToInt4(d); });
      }
      if (target.id == TypeId::INT8) {
        return EvalFallibleFixedCast<double, int64_t>(
            src, count, *fmt, out,
            [](double d) { return scalar_cast::Float8ToInt8(d); });
      }
      if (target.id == TypeId::NUMERIC) {
        return EvalFallibleFixedCast<double, Int128>(
            src, count, *fmt, out, [target](double d) {
              return scalar_cast::Float8ToNumericRaw(d, target);
            });
      }
      break;

    case TypeId::NUMERIC: {
      const uint8_t src_scale = src_type.scale;
      if (target.id == TypeId::NUMERIC) {
        if (target.scale >= src_scale) {
          return EvalNumericScaleUpCast<Int128>(src, src_scale, target, count,
                                                *fmt, out);
        }
        return EvalFallibleFixedCast<Int128, Int128>(
            src, count, *fmt, out, [src_scale, target](Int128 raw) {
              return scalar_cast::RescaleNumericRaw(raw, src_scale, target);
            });
      }
      if (target.id == TypeId::INT4) {
        return EvalFallibleFixedCast<Int128, int32_t>(
            src, count, *fmt, out, [src_scale](Int128 raw) {
              return scalar_cast::NumericToInt4(raw, src_scale);
            });
      }
      if (target.id == TypeId::INT8) {
        return EvalFallibleFixedCast<Int128, int64_t>(
            src, count, *fmt, out, [src_scale](Int128 raw) {
              return scalar_cast::NumericToInt8(raw, src_scale);
            });
      }
      if (target.id == TypeId::FLOAT8) {
        return EvalFallibleFixedCast<Int128, double>(
            src, count, *fmt, out, [src_scale](Int128 raw) {
              return scalar_cast::NumericToFloat8(raw, src_scale);
            });
      }
      break;
    }

    case TypeId::DATE:
      if (target.id == TypeId::TIMESTAMP) {
        return EvalFallibleFixedCast<int32_t, int64_t>(
            src, count, *fmt, out, [](int32_t d) -> Result<int64_t> {
              int64_t usecs = 0;
              if (__builtin_mul_overflow(static_cast<int64_t>(d), kUsecsPerDay,
                                         &usecs)) {
                return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                     "timestamp out of range");
              }
              return usecs;
            });
      }
      if (target.id == TypeId::TIMESTAMPTZ) {
        const TimeZoneSpec* tz = active_tz;
        return EvalFallibleFixedCast<int32_t, int64_t>(
            src, count, *fmt, out, [tz](int32_t d) -> Result<int64_t> {
              int64_t local_usecs = 0;
              if (__builtin_mul_overflow(static_cast<int64_t>(d), kUsecsPerDay,
                                         &local_usecs)) {
                return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                     "timestamp out of range");
              }
              return tz->LocalToUtc(local_usecs);
            });
      }
      break;

    case TypeId::TIMESTAMP:
      if (target.id == TypeId::DATE) {
        return EvalFallibleFixedCast<int64_t, int32_t>(
            src, count, *fmt, out, [](int64_t ts) -> Result<int32_t> {
              const auto [pg_days, rem_usecs] =
                  datetime_utils::FloorDivTimestamp(ts);
              (void)rem_usecs;
              if (pg_days < std::numeric_limits<int32_t>::min() ||
                  pg_days > std::numeric_limits<int32_t>::max()) {
                return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                                     "date out of range");
              }
              return static_cast<int32_t>(pg_days);
            });
      }
      if (target.id == TypeId::TIMESTAMPTZ) {
        const TimeZoneSpec* tz = active_tz;
        return EvalInfallibleFixedCast<int64_t, int64_t>(
            src, count, *fmt, out,
            [tz](int64_t ts) noexcept { return tz->LocalToUtc(ts); });
      }
      break;

    case TypeId::TIMESTAMPTZ: {
      const TimeZoneSpec* tz = active_tz;
      if (target.id == TypeId::TIMESTAMP) {
        return EvalInfallibleFixedCast<int64_t, int64_t>(
            src, count, *fmt, out, [tz](int64_t utc_ts) noexcept {
              return tz->UtcToLocal(utc_ts).local_pg_usecs;
            });
      }
      if (target.id == TypeId::DATE) {
        return EvalFallibleFixedCast<int64_t, int32_t>(
            src, count, *fmt, out, [tz](int64_t utc_ts) -> Result<int32_t> {
              const LocalTimeInfo local = tz->UtcToLocal(utc_ts);
              const auto [pg_days, rem_usecs] =
                  datetime_utils::FloorDivTimestamp(local.local_pg_usecs);
              (void)rem_usecs;
              if (pg_days < std::numeric_limits<int32_t>::min() ||
                  pg_days > std::numeric_limits<int32_t>::max()) {
                return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                                     "date out of range");
              }
              return static_cast<int32_t>(pg_days);
            });
      }
      break;
    }

    default:
      break;
  }

  // Cold / composite / unsupported casts delegate to `Value::CastTo` for exact
  // error SQLSTATEs and nested `ARRAY`/`STRUCT`/`JSONB` conversion rules.
  return EvalCastFallbackRowLoop(src, target, count, out, active_tz);
}

}  // namespace rocksql::expr_detail
