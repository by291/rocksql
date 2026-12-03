// =============================================================================
// function/math_functions.cpp — Built-In Numeric & Math Scalar Functions
// =============================================================================
//
// Co-locates binding, volatility metadata, and vectorized execution for SQL
// math & comparison scalar functions:
//   - Magnitude & sign: `abs`, `sign`
//   - Rounding & truncation: `round(x [, s])`, `ceil`/`ceiling`, `floor`,
//     `trunc(x [, s])` (exact 128-bit decimal arithmetic for `NUMERIC`, IEEE
//     754 semantics for `FLOAT8`)
//   - Powers, roots & logs: `power`/`pow`, `sqrt`, `exp`, `ln`, `log`, `log10`
//     with exact PostgreSQL SQLSTATE domain checks (`2201E`, `2201F`, `22003`)
//   - Remainder: `mod(y, x)` (`INT4`, `INT8`, `NUMERIC`; `22012` on zero)
//   - Variadic extrema: `greatest(...)`, `least(...)` (NULL-ignoring across all
//     RockSQL scalar types via `CompareNonNullPgValues`)
//   - Randomness: `random()` (`VOLATILE` thread-local `mt19937_64` in `[0, 1)`)
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common/value.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared 128-Bit Decimal Scale & Float Argument Helpers
// -----------------------------------------------------------------------------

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
// constant `INT4` or `INT8` literal (including unary `-` on an integer literal).
std::optional<int32_t> TryExtractConstInt4(const BoundExpr& expr) noexcept {
  if (expr.kind == BoundExprKind::CONSTANT) {
    const auto& c = static_cast<const BoundConstantExpr&>(expr);
    if (c.value.IsNull()) {
      return std::nullopt;
    }
    if (c.value.Type().id == TypeId::INT4) {
      return c.value.GetInt4();
    }
    if (c.value.Type().id == TypeId::INT8) {
      const int64_t v = c.value.GetInt8();
      if (v >= std::numeric_limits<int32_t>::min() &&
          v <= std::numeric_limits<int32_t>::max()) {
        return static_cast<int32_t>(v);
      }
    }
  } else if (expr.kind == BoundExprKind::CAST) {
    return TryExtractConstInt4(*static_cast<const BoundCastExpr&>(expr).arg);
  } else if (expr.kind == BoundExprKind::UNARY) {
    const auto& u = static_cast<const BoundUnaryExpr&>(expr);
    if (auto inner = TryExtractConstInt4(*u.arg); inner.has_value()) {
      if (u.op == UnaryOp::PLUS) {
        return *inner;
      }
      if (u.op == UnaryOp::MINUS &&
          *inner != std::numeric_limits<int32_t>::min()) {
        return -(*inner);
      }
    }
  }
  return std::nullopt;
}

Result<std::unique_ptr<BoundExpr>> BindFloat8Arg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto res =
      binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::FLOAT8});
  if (!res.ok()) {
    return res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(res.value());
  const LogicalType t = arg->return_type;
  if (t.IsNumeric() || t.id == TypeId::SQL_NULL ||
      (t.id == TypeId::TEXT && binder_detail::IsStringLiteral(ast_arg))) {
    return binder_detail::EnsureCast(std::move(arg),
                                     LogicalType{TypeId::FLOAT8});
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "function " + std::string(func_name) + "(" + t.Name() +
          ") does not exist");
}

// -----------------------------------------------------------------------------
// 1. ABS(numeric) -> same numeric type
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindAbs(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  const LogicalType arg_expected = expected_type.IsNumeric()
                                       ? expected_type
                                       : LogicalType{TypeId::SQL_NULL};
  auto arg_res = binder_detail::BindExpr(*fc.args[0], ctx, arg_expected);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;
  if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function abs(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(self, arg_type, std::move(args));
}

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

template <bool AllowTwoArgs>
Result<std::unique_ptr<BoundExpr>> BindRoundingFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type) {
  const size_t max_a = AllowTwoArgs ? 2 : 1;
  if (fc.args.empty() || fc.args.size() > max_a) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects " +
            (AllowTwoArgs ? "1 or 2" : "1") + " argument(s), got " +
            std::to_string(fc.args.size()));
  }

  if (fc.args.size() == 2) {
    // 2-argument `round(v, s)` / `trunc(v, s)` operates in exact `NUMERIC`
    // arithmetic matching PostgreSQL.
    auto v_res = binder_detail::BindExpr(
        *fc.args[0], ctx,
        LogicalType::Numeric(LogicalType::kMaxNumericPrecision,
                             LogicalType::kDefaultNumericScale));
    if (!v_res.ok()) {
      return v_res.status();
    }
    std::unique_ptr<BoundExpr> v = std::move(v_res.value());
    if (!v->return_type.IsNumeric() && v->return_type.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "(" + v->return_type.Name() +
              ", integer) does not exist");
    }

    LogicalType num_in_type = v->return_type;
    if (num_in_type.id != TypeId::NUMERIC) {
      const uint8_t s = (num_in_type.id == TypeId::INT4 ||
                         num_in_type.id == TypeId::INT8)
                            ? 0
                            : LogicalType::kDefaultNumericScale;
      num_in_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision, s);
      v = binder_detail::EnsureCast(std::move(v), num_in_type);
    } else {
      num_in_type = NormalizeNumeric(num_in_type);
    }

    auto s_res =
        BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
    if (!s_res.ok()) {
      return s_res.status();
    }
    std::unique_ptr<BoundExpr> s_expr = std::move(s_res.value());

    uint8_t out_s = num_in_type.scale;
    if (auto lit_s = TryExtractConstInt4(*s_expr); lit_s.has_value()) {
      const int32_t clamped = std::clamp<int32_t>(
          *lit_s, 0, static_cast<int32_t>(LogicalType::kMaxNumericPrecision));
      out_s = static_cast<uint8_t>(clamped);
    }
    const uint8_t out_p = std::max<uint8_t>(
        std::max<uint8_t>(num_in_type.precision, out_s),
        static_cast<uint8_t>(std::min<int>(
            static_cast<int>(num_in_type.precision) + 1,
            static_cast<int>(LogicalType::kMaxNumericPrecision))));

    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(v));
    args.push_back(std::move(s_expr));
    return MakeScalarFunc(self, LogicalType::Numeric(out_p, out_s),
                          std::move(args));
  }

  // 1-argument `round`/`trunc`/`ceil`/`floor`.
  const LogicalType arg_hint = expected_type.IsNumeric()
                                   ? expected_type
                                   : LogicalType{TypeId::SQL_NULL};
  auto v_res = binder_detail::BindExpr(*fc.args[0], ctx, arg_hint);
  if (!v_res.ok()) {
    return v_res.status();
  }
  std::unique_ptr<BoundExpr> v = std::move(v_res.value());
  const LogicalType vt = v->return_type;
  if (!vt.IsNumeric() && vt.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(" + vt.Name() + ") does not exist");
  }

  LogicalType ret_type = vt;
  if (vt.id == TypeId::NUMERIC) {
    const LogicalType norm = NormalizeNumeric(vt);
    const uint8_t out_p = static_cast<uint8_t>(
        std::min<int>(static_cast<int>(norm.precision) + 1,
                      static_cast<int>(LogicalType::kMaxNumericPrecision)));
    ret_type = LogicalType::Numeric(out_p, 0);
  } else if (vt.id == TypeId::SQL_NULL) {
    ret_type = LogicalType{TypeId::FLOAT8};
    v = binder_detail::EnsureCast(std::move(v), ret_type);
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(v));
  return MakeScalarFunc(self, ret_type, std::move(args));
}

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

Result<std::unique_ptr<BoundExpr>> BindSign(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function sign expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!res.ok()) {
    return res.status();
  }
  std::unique_ptr<BoundExpr> arg = std::move(res.value());
  const LogicalType t = arg->return_type;
  if (!t.IsNumeric() && t.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function sign(" + t.Name() + ") does not exist");
  }

  LogicalType ret_type = (t.id == TypeId::NUMERIC)
                             ? LogicalType::Numeric(18, 0)
                             : LogicalType{TypeId::FLOAT8};
  if (t.id != TypeId::NUMERIC) {
    arg = binder_detail::EnsureCast(std::move(arg),
                                    LogicalType{TypeId::FLOAT8});
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(self, ret_type, std::move(args));
}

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

Result<std::unique_ptr<BoundExpr>> BindMod(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function mod expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto a_res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!a_res.ok()) return a_res.status();
  auto b_res = binder_detail::BindExpr(*fc.args[1], ctx);
  if (!b_res.ok()) return b_res.status();

  std::unique_ptr<BoundExpr> a = std::move(a_res.value());
  std::unique_ptr<BoundExpr> b = std::move(b_res.value());
  const LogicalType ta = a->return_type;
  const LogicalType tb = b->return_type;

  auto is_mod_type = [](TypeId id) {
    return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::NUMERIC ||
           id == TypeId::SQL_NULL;
  };
  if (!is_mod_type(ta.id) || !is_mod_type(tb.id)) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function mod(" + ta.Name() + ", " + tb.Name() + ") does not exist");
  }

  LogicalType common = CommonSuperType(ta, tb);
  if (common.id == TypeId::SQL_NULL) {
    common = LogicalType{TypeId::INT8};
  }
  if (common.id == TypeId::NUMERIC) {
    common = NormalizeNumeric(common);
  }

  a = binder_detail::EnsureCast(std::move(a), common);
  b = binder_detail::EnsureCast(std::move(b), common);

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(a));
  args.push_back(std::move(b));
  return MakeScalarFunc(self, common, std::move(args));
}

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

template <size_t MinA, size_t MaxA>
Result<std::unique_ptr<BoundExpr>> BindFloatMathFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < MinA || fc.args.size() > MaxA) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects " +
            (MinA == MaxA ? std::to_string(MinA)
                          : (std::to_string(MinA) + " or " +
                             std::to_string(MaxA))) +
            " argument(s), got " + std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  for (const auto& a : fc.args) {
    auto res = BindFloat8Arg(fc.func_name, *a, ctx);
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::FLOAT8}, std::move(args));
}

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

Result<std::unique_ptr<BoundExpr>> BindGreatestOrLeast(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type) {
  if (fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects at least 1 argument");
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  std::vector<const ast::Expr*> ast_ptrs;
  bound_args.reserve(fc.args.size());
  ast_ptrs.reserve(fc.args.size());

  for (const auto& ast_arg : fc.args) {
    auto res = binder_detail::BindExpr(*ast_arg, ctx, expected_type);
    if (!res.ok()) {
      return res.status();
    }
    bound_args.push_back(std::move(res.value()));
    ast_ptrs.push_back(ast_arg.get());
  }

  auto common_res = binder_detail::ResolveCommonBranchType(
      &bound_args, ast_ptrs, fc.func_name, ctx.params, expected_type);
  if (!common_res.ok()) {
    return common_res.status();
  }

  return MakeScalarFunc(self, common_res.value(), std::move(bound_args));
}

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

Result<std::unique_ptr<BoundExpr>> BindRandom(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function random expects 0 arguments, got " +
            std::to_string(fc.args.size()));
  }
  return MakeScalarFunc(self, LogicalType{TypeId::FLOAT8}, {});
}

Status EvalRandomRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& /*arg_vecs*/, size_t /*in_idx*/,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  thread_local std::mt19937_64 rng(std::random_device{}());
  thread_local std::uniform_real_distribution<double> dist(0.0, 1.0);
  dst->SetFloat8(out_idx, dist(rng));
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterMathFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "abs",
      .explain_name = "ABS",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindAbs,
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
      .bind = &BindRoundingFunc<true>,
      .eval = &RunScalarRowLoop<&EvalRoundingRow<DecimalRoundMode::ROUND_HALF_AWAY>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "trunc",
      .explain_name = "trunc",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindRoundingFunc<true>,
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
      .bind = &BindRoundingFunc<false>,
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
      .bind = &BindRoundingFunc<false>,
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
      .bind = &BindSign,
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
      .bind = &BindMod,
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
      .bind = &BindFloatMathFunc<2, 2>,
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
      .bind = &BindFloatMathFunc<1, 1>,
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
      .bind = &BindFloatMathFunc<1, 1>,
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
      .bind = &BindFloatMathFunc<1, 1>,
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
      .bind = &BindFloatMathFunc<1, 1>,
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
      .bind = &BindFloatMathFunc<1, 2>,
      .eval = &RunScalarRowLoop<&EvalLogRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "greatest",
      .explain_name = "GREATEST",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindGreatestOrLeast,
      .eval = &RunScalarRowLoop<&EvalGreatestOrLeastRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "least",
      .explain_name = "LEAST",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindGreatestOrLeast,
      .eval = &RunScalarRowLoop<&EvalGreatestOrLeastRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "random",
      .explain_name = "random",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindRandom,
      .eval = &RunScalarRowLoop<&EvalRandomRow>,
  });
}

}  // namespace rocksql::function_detail
