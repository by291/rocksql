// =============================================================================
// execution/functions/math_kernels.cpp — Built-In Math Scalar Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common/value.hpp"
#include "common/value_compare.hpp"
#include "execution/functions/function_eval_helpers.hpp"
#include "function/function_registry.hpp"

namespace rocksql::exec_function_detail {
namespace {

using function_detail::RunScalarRowLoop;

constexpr std::array<UInt128, 39> BuildPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kPow10 = BuildPow10Table();

LogicalType NormalizeNumeric(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

constexpr void SplitSigned128(Int128 v, bool* neg, UInt128* mag) noexcept {
  *neg = (v < 0);
  *mag = *neg ? (UInt128{0} - static_cast<UInt128>(v))
              : static_cast<UInt128>(v);
}

constexpr Int128 JoinSigned128(bool neg, UInt128 mag) noexcept {
  if (mag == 0) {
    return 0;
  }
  return neg ? -static_cast<Int128>(mag) : static_cast<Int128>(mag);
}

// Rounds or truncates a fixed-point `NUMERIC(in_p, in_s)` value `raw` to
// decimal place `target_s` (supporting negative `target_s` for rounding to
// tens/hundreds/etc.), then rescales into `NUMERIC(out_p, out_s)`.
enum class DecimalRoundMode { ROUND_HALF_AWAY, TRUNC, CEIL, FLOOR };

Result<Int128> AdjustNumericDecimal(Int128 raw, uint8_t in_s, int32_t target_s,
                                    uint8_t out_p, uint8_t out_s,
                                    DecimalRoundMode mode) {
  bool neg = false;
  UInt128 mag = 0;
  SplitSigned128(raw, &neg, &mag);

  const UInt128 limit = kPow10[out_p];
  const int64_t drop_digits =
      static_cast<int64_t>(in_s) - static_cast<int64_t>(target_s);

  UInt128 adjusted = mag;
  int64_t cur_scale = static_cast<int64_t>(in_s);

  if (drop_digits > 0) {
    if (drop_digits >= static_cast<int64_t>(kPow10.size())) {
      const bool had_nonzero = (mag != 0);
      adjusted = 0;
      if (had_nonzero) {
        if (mode == DecimalRoundMode::CEIL && !neg) {
          adjusted = 1;
        } else if (mode == DecimalRoundMode::FLOOR && neg) {
          adjusted = 1;
        }
      }
      cur_scale = static_cast<int64_t>(target_s);
    } else {
      const UInt128 div = kPow10[static_cast<size_t>(drop_digits)];
      UInt128 q = mag / div;
      const UInt128 r = mag % div;

      bool bump = false;
      switch (mode) {
        case DecimalRoundMode::ROUND_HALF_AWAY:
          bump = (r * UInt128{2} >= div);
          break;
        case DecimalRoundMode::TRUNC:
          bump = false;
          break;
        case DecimalRoundMode::CEIL:
          bump = (!neg && r != 0);
          break;
        case DecimalRoundMode::FLOOR:
          bump = (neg && r != 0);
          break;
      }

      if (bump) {
        q += UInt128{1};
      }
      adjusted = q;
      cur_scale = static_cast<int64_t>(target_s);
    }
  }

  // Rescale from `cur_scale` to `out_s`.
  const int64_t scale_diff = static_cast<int64_t>(out_s) - cur_scale;
  if (scale_diff > 0) {
    if (adjusted != 0) {
      if (scale_diff >= static_cast<int64_t>(kPow10.size())) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      const UInt128 mul = kPow10[static_cast<size_t>(scale_diff)];
      if (adjusted >= limit || mul > (limit - 1) / adjusted) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      adjusted *= mul;
    }
  } else if (scale_diff < 0) {
    const int64_t shrink = -scale_diff;
    if (shrink >= static_cast<int64_t>(kPow10.size())) {
      adjusted = 0;
    } else {
      adjusted /= kPow10[static_cast<size_t>(shrink)];
    }
  }

  if (adjusted >= limit) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  return JoinSigned128(neg, adjusted);
}

// Extracts an integer constant value from a bound expression if it is a simple
Status EvalAbsRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  switch (arg_vec.type().id) {
    case TypeId::INT4: {
      const int32_t v = arg_vec.GetInt4(in_idx);
      if (v == std::numeric_limits<int32_t>::min()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "integer out of range");
      }
      dst->SetInt4(out_idx, v < 0 ? -v : v);
      return Status::Ok();
    }

    case TypeId::INT8: {
      const int64_t v = arg_vec.GetInt8(in_idx);
      if (v == std::numeric_limits<int64_t>::min()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      dst->SetInt8(out_idx, v < 0 ? -v : v);
      return Status::Ok();
    }

    case TypeId::FLOAT8:
      dst->SetFloat8(out_idx, std::abs(arg_vec.GetFloat8(in_idx)));
      return Status::Ok();

    case TypeId::NUMERIC: {
      constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
      const Int128 v = arg_vec.GetNumeric(in_idx);
      if (v == kMinInt128) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric out of range");
      }
      dst->SetNumeric(out_idx, v < 0 ? -v : v);
      return Status::Ok();
    }

    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "ABS requires numeric operand");
  }

  return Status::Error(SqlState::UNDEFINED_FUNCTION,
                       "ABS requires numeric operand");
}

// -----------------------------------------------------------------------------
// 2. ROUND(x [, s]), TRUNC(x [, s]), CEIL(x) / CEILING(x), FLOOR(x)
// -----------------------------------------------------------------------------
template <DecimalRoundMode Mode>
Status EvalRoundingRow(const BoundScalarFuncExpr& sf,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const LogicalType in_type = arg_vecs[0].type();
  if (in_type.id == TypeId::INT4) {
    dst->SetInt4(out_idx, arg_vecs[0].GetInt4(in_idx));
    return Status::Ok();
  }
  if (in_type.id == TypeId::INT8) {
    dst->SetInt8(out_idx, arg_vecs[0].GetInt8(in_idx));
    return Status::Ok();
  }
  if (in_type.id == TypeId::FLOAT8) {
    const double x = arg_vecs[0].GetFloat8(in_idx);
    double r = x;
    switch (Mode) {
      case DecimalRoundMode::ROUND_HALF_AWAY:
        r = std::round(x);
        break;
      case DecimalRoundMode::TRUNC:
        r = std::trunc(x);
        break;
      case DecimalRoundMode::CEIL:
        r = std::ceil(x);
        break;
      case DecimalRoundMode::FLOOR:
        r = std::floor(x);
        break;
    }
    dst->SetFloat8(out_idx, r);
    return Status::Ok();
  }
  if (in_type.id == TypeId::NUMERIC) {
    const LogicalType norm_in = NormalizeNumeric(in_type);
    const LogicalType norm_out = NormalizeNumeric(sf.return_type);
    const int32_t target_s =
        (arg_vecs.size() >= 2) ? arg_vecs[1].GetInt4(in_idx) : 0;
    auto res = AdjustNumericDecimal(arg_vecs[0].GetNumeric(in_idx),
                                    norm_in.scale, target_s, norm_out.precision,
                                    norm_out.scale, Mode);
    if (!res.ok()) {
      return res.status();
    }
    dst->SetNumeric(out_idx, res.value());
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "rounding function: unexpected operand type");
}

// -----------------------------------------------------------------------------
// 3. SIGN(x)
// -----------------------------------------------------------------------------
Status EvalSignRow(const BoundScalarFuncExpr& /*sf*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (arg_vecs[0].type().id == TypeId::NUMERIC) {
    const Int128 v = arg_vecs[0].GetNumeric(in_idx);
    dst->SetNumeric(out_idx, (v > 0) ? Int128{1} : ((v < 0) ? Int128{-1} : 0));
    return Status::Ok();
  }

  const double v = arg_vecs[0].GetFloat8(in_idx);
  if (std::isnan(v)) {
    dst->SetFloat8(out_idx, v);
  } else if (v > 0.0) {
    dst->SetFloat8(out_idx, 1.0);
  } else if (v < 0.0) {
    dst->SetFloat8(out_idx, -1.0);
  } else {
    dst->SetFloat8(out_idx, 0.0);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 4. MOD(y, x) (`INT4`, `INT8`, `NUMERIC`; `22012` on zero)
// -----------------------------------------------------------------------------
Status EvalModRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const TypeId tid = arg_vecs[0].type().id;
  if (tid == TypeId::INT4) {
    const int32_t y = arg_vecs[0].GetInt4(in_idx);
    const int32_t x = arg_vecs[1].GetInt4(in_idx);
    if (x == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    if (y == std::numeric_limits<int32_t>::min() && x == -1) {
      dst->SetInt4(out_idx, 0);
      return Status::Ok();
    }
    dst->SetInt4(out_idx, y % x);
    return Status::Ok();
  }

  if (tid == TypeId::INT8) {
    const int64_t y = arg_vecs[0].GetInt8(in_idx);
    const int64_t x = arg_vecs[1].GetInt8(in_idx);
    if (x == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    if (y == std::numeric_limits<int64_t>::min() && x == -1) {
      dst->SetInt8(out_idx, 0);
      return Status::Ok();
    }
    dst->SetInt8(out_idx, y % x);
    return Status::Ok();
  }

  if (tid == TypeId::NUMERIC) {
    // Both operands share the exact same scale after binding (`CommonSuperType`),
    // so `mod(y_scaled, x_scaled)` is exact in scaled 128-bit integer space!
    const Int128 y = arg_vecs[0].GetNumeric(in_idx);
    const Int128 x = arg_vecs[1].GetNumeric(in_idx);
    if (x == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    constexpr Int128 kMin128 = static_cast<Int128>(UInt128{1} << 127);
    if (y == kMin128 && x == -1) {
      dst->SetNumeric(out_idx, 0);
      return Status::Ok();
    }
    dst->SetNumeric(out_idx, y % x);
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "mod: unexpected operand type");
}

// -----------------------------------------------------------------------------
// 5. POWER / POW, SQRT, EXP, LN, LOG10, LOG(x) / LOG(base, x)
// -----------------------------------------------------------------------------
Status EvalPowerRow(const BoundScalarFuncExpr& /*sf*/,
                    const std::vector<Vector>& arg_vecs, size_t in_idx,
                    Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const double base = arg_vecs[0].GetFloat8(in_idx);
  const double exp = arg_vecs[1].GetFloat8(in_idx);

  if (base == 0.0 && exp < 0.0) {
    return Status::Error(SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION,
                         "zero raised to a negative power is undefined");
  }
  if (base < 0.0 && std::isfinite(exp) && std::floor(exp) != exp) {
    return Status::Error(
        SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION,
        "a negative number raised to a non-integer power yields a complex "
        "result");
  }

  const double res = std::pow(base, exp);
  if (std::isfinite(base) && std::isfinite(exp) && std::isinf(res)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "value out of range: overflow");
  }

  dst->SetFloat8(out_idx, res);
  return Status::Ok();
}

Status EvalSqrtRow(const BoundScalarFuncExpr& /*sf*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const double x = arg_vecs[0].GetFloat8(in_idx);
  if (x < 0.0) {
    return Status::Error(SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION,
                         "cannot take square root of a negative number");
  }

  dst->SetFloat8(out_idx, std::sqrt(x));
  return Status::Ok();
}

Status EvalExpRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const double x = arg_vecs[0].GetFloat8(in_idx);
  const double res = std::exp(x);
  if (std::isfinite(x) && std::isinf(res)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "value out of range: overflow");
  }

  dst->SetFloat8(out_idx, res);
  return Status::Ok();
}

Status EvalLnRow(const BoundScalarFuncExpr& /*sf*/,
                 const std::vector<Vector>& arg_vecs, size_t in_idx,
                 Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const double x = arg_vecs[0].GetFloat8(in_idx);
  if (x == 0.0) {
    return Status::Error(SqlState::INVALID_ARGUMENT_FOR_LOGARITHM,
                         "cannot take logarithm of zero");
  }
  if (x < 0.0) {
    return Status::Error(SqlState::INVALID_ARGUMENT_FOR_LOGARITHM,
                         "cannot take logarithm of a negative number");
  }

  dst->SetFloat8(out_idx, std::log(x));
  return Status::Ok();
}

Status EvalLogRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  if (arg_vecs.size() == 1) {
    const double x = arg_vecs[0].GetFloat8(in_idx);
    if (x == 0.0) {
      return Status::Error(SqlState::INVALID_ARGUMENT_FOR_LOGARITHM,
                           "cannot take logarithm of zero");
    }
    if (x < 0.0) {
      return Status::Error(SqlState::INVALID_ARGUMENT_FOR_LOGARITHM,
                           "cannot take logarithm of a negative number");
    }
    dst->SetFloat8(out_idx, std::log10(x));
    return Status::Ok();
  }

  // 2-argument `log(base, x)` -> `ln(x) / ln(base)`.
  const double base = arg_vecs[0].GetFloat8(in_idx);
  const double x = arg_vecs[1].GetFloat8(in_idx);
  if (base == 0.0 || x == 0.0) {
    return Status::Error(SqlState::INVALID_ARGUMENT_FOR_LOGARITHM,
                         "cannot take logarithm of zero");
  }
  if (base < 0.0 || x < 0.0) {
    return Status::Error(SqlState::INVALID_ARGUMENT_FOR_LOGARITHM,
                         "cannot take logarithm of a negative number");
  }
  if (base == 1.0) {
    return Status::Error(SqlState::DIVISION_BY_ZERO,
                         "division by zero in logarithm base 1");
  }

  dst->SetFloat8(out_idx, std::log(x) / std::log(base));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 6. GREATEST(a1, ...) & LEAST(a1, ...) (NULL-Ignoring Total Order)
// -----------------------------------------------------------------------------
template <bool IsGreatest>
Status EvalGreatestOrLeastRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* /*ctx*/) {
  std::optional<Value> best;
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      continue;
    }
    Value candidate = vec.GetValue(in_idx);
    if (!best.has_value()) {
      best = std::move(candidate);
      continue;
    }
    const int cmp = CompareNonNullPgValues(candidate, *best);
    if ((IsGreatest && cmp > 0) || (!IsGreatest && cmp < 0)) {
      best = std::move(candidate);
    }
  }

  if (!best.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetValue(out_idx, std::move(*best));
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. RANDOM() -> FLOAT8 in [0.0, 1.0) (`VOLATILE`)
// -----------------------------------------------------------------------------
Status EvalRandomRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& /*arg_vecs*/, size_t /*in_idx*/,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  thread_local std::mt19937_64 rng(std::random_device{}());
  thread_local std::uniform_real_distribution<double> dist(0.0, 1.0);
  dst->SetFloat8(out_idx, dist(rng));
  return Status::Ok();
}

}  // namespace

void AttachMathKernels(FunctionRegistry& registry) {
  registry.AttachScalarKernel("abs", &RunScalarRowLoop<&EvalAbsRow>);
  registry.AttachScalarKernel(
      "round",
      &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::ROUND_HALF_AWAY>>);
  registry.AttachScalarKernel(
      "trunc", &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::TRUNC>>);
  registry.AttachScalarKernel(
      "ceil", &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::CEIL>>);
  registry.AttachScalarKernel(
      "floor", &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::FLOOR>>);
  registry.AttachScalarKernel("sign", &RunScalarRowLoop<&EvalSignRow>);
  registry.AttachScalarKernel("mod", &RunScalarRowLoop<&EvalModRow>);
  registry.AttachScalarKernel("power", &RunScalarRowLoop<&EvalPowerRow>);
  registry.AttachScalarKernel("sqrt", &RunScalarRowLoop<&EvalSqrtRow>);
  registry.AttachScalarKernel("exp", &RunScalarRowLoop<&EvalExpRow>);
  registry.AttachScalarKernel("ln", &RunScalarRowLoop<&EvalLnRow>);
  registry.AttachScalarKernel("log10", &RunScalarRowLoop<&EvalLogRow>);
  registry.AttachScalarKernel("log", &RunScalarRowLoop<&EvalLogRow>);
  registry.AttachScalarKernel(
      "greatest", &RunScalarRowLoop<&EvalGreatestOrLeastRow<true>>);
  registry.AttachScalarKernel(
      "least", &RunScalarRowLoop<&EvalGreatestOrLeastRow<false>>);
  registry.AttachScalarKernel("random", &RunScalarRowLoop<&EvalRandomRow>);
}

}  // namespace rocksql::exec_function_detail
