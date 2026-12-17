// =============================================================================
// function/builtins/math.cpp — Built-In Math, Rounding & Ordering Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL math and variadic ordering functions:
//   - `abs`, `round`, `trunc`, `ceil`/`ceiling`, `floor`, `sign`, `mod`
//   - `power`/`pow`, `sqrt`, `exp`, `ln`, `log10`, `log`
//   - `greatest`, `least`, `random`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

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

std::optional<int32_t> TryGetConstInt4(const BoundArgInfo& arg) noexcept {
  if (!arg.const_value.has_value() || arg.const_value->IsNull()) {
    return std::nullopt;
  }
  if (arg.const_value->Type().id == TypeId::INT4) {
    return arg.const_value->GetInt4();
  }
  if (arg.const_value->Type().id == TypeId::INT8) {
    const int64_t v = arg.const_value->GetInt8();
    if (v >= std::numeric_limits<int32_t>::min() &&
        v <= std::numeric_limits<int32_t>::max()) {
      return static_cast<int32_t>(v);
    }
  }
  return std::nullopt;
}

constexpr void SplitSigned128(Int128 v, bool* neg, UInt128* mag) noexcept {
  *neg = (v < 0);
  *mag =
      *neg ? (UInt128{0} - static_cast<UInt128>(v)) : static_cast<UInt128>(v);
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

// -----------------------------------------------------------------------------
// 1. ABS(numeric) -> same numeric type
// -----------------------------------------------------------------------------

LogicalType HintNumericExpected(size_t /*arg_idx*/, size_t /*total_args*/,
                                const std::vector<BoundArgInfo>& /*bound*/,
                                const LogicalType& expected_type) noexcept {
  return expected_type.IsNumeric() ? expected_type
                                   : LogicalType{TypeId::SQL_NULL};
}

Result<FunctionBindResult> ResolveAbs(const ScalarFunction& /*self*/,
                                      const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const LogicalType& arg_type = input.args[0].type;
  if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function abs({}) does not exist", arg_type.Name());
  }

  return FunctionBindResult{
      .return_type = arg_type,
  };
}

Status EvalAbsRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* /*ctx*/) {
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
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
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

LogicalType HintRoundingArgs(size_t arg_idx, size_t total_args,
                             const std::vector<BoundArgInfo>& /*bound*/,
                             const LogicalType& expected_type) noexcept {
  if (total_args == 2) {
    if (arg_idx == 0) {
      return LogicalType::Numeric(LogicalType::kMaxNumericPrecision,
                                  LogicalType::kDefaultNumericScale);
    }
    return LogicalType{TypeId::INT4};
  }
  return expected_type.IsNumeric() ? expected_type
                                   : LogicalType{TypeId::SQL_NULL};
}

template <bool AllowTwoArgs>
Result<FunctionBindResult> ResolveRoundingFunc(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  const size_t max_a = AllowTwoArgs ? 2 : 1;
  if (input.args.empty() || input.args.size() > max_a) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} argument(s), got {}",
                          input.func_name, (AllowTwoArgs ? "1 or 2" : "1"),
                          input.args.size());
  }

  if (input.args.size() == 2) {
    const LogicalType& vt = input.args[0].type;
    if (!vt.IsNumeric() && vt.id != TypeId::SQL_NULL) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function {}({}, integer) does not exist",
                            input.func_name, vt.Name());
    }

    LogicalType num_in_type = vt;
    BoundArgAction v_act = BoundArgAction::Keep();
    if (num_in_type.id != TypeId::NUMERIC) {
      const uint8_t s =
          (num_in_type.id == TypeId::INT4 || num_in_type.id == TypeId::INT8)
              ? 0
              : LogicalType::kDefaultNumericScale;
      num_in_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision, s);
      v_act = BoundArgAction::Cast(num_in_type);
    } else {
      num_in_type = NormalizeNumeric(num_in_type);
    }

    auto s_res =
        CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
    if (!s_res.ok()) {
      return s_res.status();
    }

    uint8_t out_s = num_in_type.scale;
    if (auto lit_s = TryGetConstInt4(input.args[1]); lit_s.has_value()) {
      const int32_t clamped = std::clamp<int32_t>(
          *lit_s, 0, static_cast<int32_t>(LogicalType::kMaxNumericPrecision));
      out_s = static_cast<uint8_t>(clamped);
    }
    const uint8_t out_p = std::max<uint8_t>(
        std::max<uint8_t>(num_in_type.precision, out_s),
        static_cast<uint8_t>(std::min<int>(
            static_cast<int>(num_in_type.precision) + 1,
            static_cast<int>(LogicalType::kMaxNumericPrecision))));

    return FunctionBindResult{
        .return_type = LogicalType::Numeric(out_p, out_s),
        .arg_actions = {std::move(v_act), std::move(s_res.value())},
    };
  }

  const LogicalType& vt = input.args[0].type;
  if (!vt.IsNumeric() && vt.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}) does not exist", input.func_name,
                          vt.Name());
  }

  LogicalType ret_type = vt;
  BoundArgAction v_act = BoundArgAction::Keep();
  if (vt.id == TypeId::NUMERIC) {
    const LogicalType norm = NormalizeNumeric(vt);
    const uint8_t out_p = static_cast<uint8_t>(
        std::min<int>(static_cast<int>(norm.precision) + 1,
                      static_cast<int>(LogicalType::kMaxNumericPrecision)));
    ret_type = LogicalType::Numeric(out_p, 0);
  } else if (vt.id == TypeId::SQL_NULL) {
    ret_type = LogicalType{TypeId::FLOAT8};
    v_act = BoundArgAction::Cast(ret_type);
  }

  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = {std::move(v_act)},
  };
}

template <DecimalRoundMode Mode>
Status EvalRoundingRow(LogicalType return_type,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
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
    const LogicalType norm_out = NormalizeNumeric(std::move(return_type));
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

Result<FunctionBindResult> ResolveSign(const ScalarFunction& /*self*/,
                                       const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function sign expects 1 argument, got {}",
                          input.args.size());
  }

  const LogicalType& t = input.args[0].type;
  if (!t.IsNumeric() && t.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function sign({}) does not exist", t.Name());
  }

  const LogicalType ret_type = (t.id == TypeId::NUMERIC)
                                   ? LogicalType::Numeric(18, 0)
                                   : LogicalType{TypeId::FLOAT8};
  BoundArgAction act = (t.id != TypeId::NUMERIC)
                           ? BoundArgAction::Cast(LogicalType{TypeId::FLOAT8})
                           : BoundArgAction::Keep();

  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = {std::move(act)},
  };
}

Status EvalSignRow(const LogicalType& /*return_type*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx,
                   const FunctionContext* /*ctx*/) {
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

Result<FunctionBindResult> ResolveMod(const ScalarFunction& /*self*/,
                                      const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function mod expects 2 arguments, got {}",
                          input.args.size());
  }

  const LogicalType& ta = input.args[0].type;
  const LogicalType& tb = input.args[1].type;
  auto is_mod_type = [](TypeId id) {
    return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::NUMERIC ||
           id == TypeId::SQL_NULL;
  };
  if (!is_mod_type(ta.id) || !is_mod_type(tb.id)) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function mod({}, {}) does not exist", ta.Name(),
                          tb.Name());
  }

  LogicalType common = CommonSuperType(ta, tb);
  if (common.id == TypeId::SQL_NULL) {
    common = LogicalType{TypeId::INT8};
  }
  if (common.id == TypeId::NUMERIC) {
    common = NormalizeNumeric(common);
  }

  return FunctionBindResult{
      .return_type = common,
      .arg_actions = {BoundArgAction::Cast(common),
                      BoundArgAction::Cast(common)},
  };
}

Status EvalModRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* /*ctx*/) {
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

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "mod: unexpected operand type");
}

// -----------------------------------------------------------------------------
// 5. POWER / POW, SQRT, EXP, LN, LOG10, LOG(x) / LOG(base, x)
// -----------------------------------------------------------------------------

template <size_t MinA, size_t MaxA>
Result<FunctionBindResult> ResolveFloatMathFunc(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < MinA || input.args.size() > MaxA) {
    std::string expected =
        (MinA == MaxA) ? std::to_string(MinA)
                       : (std::to_string(MinA) + " or " + std::to_string(MaxA));
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} argument(s), got {}",
                          input.func_name, expected, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    auto act_res = CheckFloat8Arg(input.func_name, arg);
    if (!act_res.ok()) {
      return act_res.status();
    }
    actions.push_back(std::move(act_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = std::move(actions),
  };
}

Status EvalPowerRow(const LogicalType& /*return_type*/,
                    const std::vector<Vector>& arg_vecs, size_t in_idx,
                    Vector* dst, size_t out_idx,
                    const FunctionContext* /*ctx*/) {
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

Status EvalSqrtRow(const LogicalType& /*return_type*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx,
                   const FunctionContext* /*ctx*/) {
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

Status EvalExpRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* /*ctx*/) {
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

Status EvalLnRow(const LogicalType& /*return_type*/,
                 const std::vector<Vector>& arg_vecs, size_t in_idx,
                 Vector* dst, size_t out_idx, const FunctionContext* /*ctx*/) {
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

Status EvalLogRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* /*ctx*/) {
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

LogicalType HintForwardExpected(size_t /*arg_idx*/, size_t /*total_args*/,
                                const std::vector<BoundArgInfo>& /*bound*/,
                                const LogicalType& expected_type) noexcept {
  return expected_type;
}

Result<FunctionBindResult> ResolveGreatestOrLeast(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects at least 1 argument",
                          input.func_name);
  }

  auto common_res =
      ResolveCommonType(input.args, input.func_name, input.expected_type);
  if (!common_res.ok()) {
    return common_res.status();
  }
  const LogicalType& common = common_res.value();
  if (common.id != TypeId::SQL_NULL && !common.IsOrderable()) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "could not identify an ordering operator for type " +
                             common.Name());
  }

  std::vector<BoundArgAction> actions;
  if (common.id != TypeId::SQL_NULL) {
    actions.reserve(input.args.size());
    for (const BoundArgInfo& arg : input.args) {
      if (arg.is_string_literal) {
        actions.push_back(BoundArgAction::Cast(common));
      } else {
        actions.push_back(
            BoundArgAction::CastAndPropagate(common, /*allow_widen=*/true));
      }
    }
  }

  return FunctionBindResult{
      .return_type = common,
      .arg_actions = std::move(actions),
  };
}

template <bool IsGreatest>
Status EvalGreatestOrLeastRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* /*ctx*/) {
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
    dst->SetValue(out_idx, *best);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. RANDOM() -> FLOAT8 in [0.0, 1.0) (`VOLATILE`)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveRandom(const ScalarFunction& /*self*/,
                                         const FunctionBindInput& input) {
  if (!input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function random expects 0 arguments, got {}",
                          input.args.size());
  }
  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
  };
}

Status EvalRandomRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& /*arg_vecs*/, size_t /*in_idx*/,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
  thread_local std::mt19937_64 rng(std::random_device{}());
  thread_local std::uniform_real_distribution<double> dist(0.0, 1.0);
  dst->SetFloat8(out_idx, dist(rng));
  return Status::Ok();
}

}  // namespace

void RegisterMathBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "abs",
      .explain_name = "ABS",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintNumericExpected,
      .resolve = &ResolveAbs,
      .eval = &RunScalarRowLoop<&EvalAbsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "round",
      .explain_name = "round",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintRoundingArgs,
      .resolve = &ResolveRoundingFunc<true>,
      .eval = &RunScalarRowLoop<
          &EvalRoundingRow<DecimalRoundMode::ROUND_HALF_AWAY>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "trunc",
      .explain_name = "trunc",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintRoundingArgs,
      .resolve = &ResolveRoundingFunc<true>,
      .eval = &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::TRUNC>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "ceil",
      .explain_name = "ceil",
      .aliases = {"ceiling"},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintRoundingArgs,
      .resolve = &ResolveRoundingFunc<false>,
      .eval = &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::CEIL>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "floor",
      .explain_name = "floor",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintRoundingArgs,
      .resolve = &ResolveRoundingFunc<false>,
      .eval = &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::FLOOR>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "sign",
      .explain_name = "sign",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveSign,
      .eval = &RunScalarRowLoop<&EvalSignRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "mod",
      .explain_name = "mod",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveMod,
      .eval = &RunScalarRowLoop<&EvalModRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "power",
      .explain_name = "power",
      .aliases = {"pow"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveFloatMathFunc<2, 2>,
      .eval = &RunScalarRowLoop<&EvalPowerRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "sqrt",
      .explain_name = "sqrt",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveFloatMathFunc<1, 1>,
      .eval = &RunScalarRowLoop<&EvalSqrtRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "exp",
      .explain_name = "exp",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveFloatMathFunc<1, 1>,
      .eval = &RunScalarRowLoop<&EvalExpRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "ln",
      .explain_name = "ln",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveFloatMathFunc<1, 1>,
      .eval = &RunScalarRowLoop<&EvalLnRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "log10",
      .explain_name = "log10",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveFloatMathFunc<1, 1>,
      .eval = &RunScalarRowLoop<&EvalLogRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "log",
      .explain_name = "log",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveFloatMathFunc<1, 2>,
      .eval = &RunScalarRowLoop<&EvalLogRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "greatest",
      .explain_name = "GREATEST",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintForwardExpected,
      .resolve = &ResolveGreatestOrLeast,
      .eval = &RunScalarRowLoop<&EvalGreatestOrLeastRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "least",
      .explain_name = "LEAST",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintForwardExpected,
      .resolve = &ResolveGreatestOrLeast,
      .eval = &RunScalarRowLoop<&EvalGreatestOrLeastRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "random",
      .explain_name = "random",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .resolve = &ResolveRandom,
      .eval = &RunScalarRowLoop<&EvalRandomRow>,
  });
}

}  // namespace rocksql::function_detail
