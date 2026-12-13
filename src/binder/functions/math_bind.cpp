// =============================================================================
// binder/functions/math_bind.cpp — Built-In Math Scalar Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/functions/function_bind_helpers.hpp"
#include "common/types/value.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_function_detail {
namespace {

using function_detail::BindIntArg;
using function_detail::MakeScalarFunc;

LogicalType NormalizeNumeric(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}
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

}  // namespace

void AttachMathBinders(FunctionRegistry& registry) {
  registry.AttachScalarBinder("abs", &BindAbs);
  registry.AttachScalarBinder("round", &BindRoundingFunc<true>);
  registry.AttachScalarBinder("trunc", &BindRoundingFunc<true>);
  registry.AttachScalarBinder("ceil", &BindRoundingFunc<false>);
  registry.AttachScalarBinder("floor", &BindRoundingFunc<false>);
  registry.AttachScalarBinder("sign", &BindSign);
  registry.AttachScalarBinder("mod", &BindMod);
  registry.AttachScalarBinder("power", &BindFloatMathFunc<2, 2>);
  registry.AttachScalarBinder("sqrt", &BindFloatMathFunc<1, 1>);
  registry.AttachScalarBinder("exp", &BindFloatMathFunc<1, 1>);
  registry.AttachScalarBinder("ln", &BindFloatMathFunc<1, 1>);
  registry.AttachScalarBinder("log10", &BindFloatMathFunc<1, 1>);
  registry.AttachScalarBinder("log", &BindFloatMathFunc<1, 2>);
  registry.AttachScalarBinder("greatest", &BindGreatestOrLeast);
  registry.AttachScalarBinder("least", &BindGreatestOrLeast);
  registry.AttachScalarBinder("random", &BindRandom);
}

}  // namespace rocksql::binder_function_detail
