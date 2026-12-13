// =============================================================================
// binder/functions/aggregate_bind.cpp — Built-In Aggregate Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_function_detail {
namespace {

using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::EnsureCast;

BindContext MakeAggArgContext(const BindContext& ctx) noexcept {
  BindContext arg_ctx = ctx;
  if (ctx.binding_window_agg) {
    arg_ctx.binding_window_agg = false;
    arg_ctx.inside_aggregate = false;
    arg_ctx.inside_window = true;
    arg_ctx.allow_windows = false;
  } else {
    arg_ctx.inside_aggregate = true;
    arg_ctx.collected_aggs = nullptr;
    arg_ctx.allow_windows = false;
  }
  return arg_ctx;
}

// Validates single-argument arity (rejecting `func(*)`) and binds `fc.args[0]`
// inside `MakeAggArgContext(ctx)`.
Result<std::unique_ptr<BoundExpr>> BindUnaryAggArg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType expected_type = LogicalType{TypeId::INVALID}) {
  if (fc.agg_star) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(*) does not exist");
  }

  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  BindContext arg_ctx = MakeAggArgContext(ctx);
  return BindExpr(*fc.args[0], arg_ctx, expected_type);
}

std::unique_ptr<BoundExpr> MakeBoundAgg(
    const AggregateFunction& self, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args, bool is_star = false) {
  return std::make_unique<BoundAggExpr>(&self, ret_type, std::move(args),
                                        is_star);
}
Result<std::unique_ptr<BoundExpr>> BindCountAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.agg_star) {
    if (!fc.args.empty()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "(*) does not exist");
    }
    return MakeBoundAgg(self, LogicalType{TypeId::INT8}, {}, /*is_star=*/true);
  }

  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeBoundAgg(self, LogicalType{TypeId::INT8}, std::move(args),
                      /*is_star=*/false);
}
Result<std::unique_ptr<BoundExpr>> BindSumAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  // Defer final return-type validation when `$n` (or an expression wrapping
  // `$n`, e.g. `SUM(-$1)`) is still unresolved so the Binder's fixed-point
  // parameter inference loop can converge cleanly.
  if (arg_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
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
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function sum(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindAvgAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  if (arg_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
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
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function avg(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindMinMaxAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;
  if (arg_type.id == TypeId::INVALID) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "(" + arg_type.Name() +
                             ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, arg_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindStringAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.agg_star) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(*) does not exist");
  }

  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function string_agg expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  BindContext arg_ctx = MakeAggArgContext(ctx);
  auto val_res = BindExpr(*fc.args[0], arg_ctx, LogicalType{TypeId::TEXT});
  if (!val_res.ok()) {
    return val_res.status();
  }
  auto sep_res = BindExpr(*fc.args[1], arg_ctx, LogicalType{TypeId::TEXT});
  if (!sep_res.ok()) {
    return sep_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(2);
  args.push_back(
      EnsureCast(std::move(val_res.value()), LogicalType{TypeId::TEXT}));
  args.push_back(
      EnsureCast(std::move(sep_res.value()), LogicalType{TypeId::TEXT}));
  return MakeBoundAgg(self, LogicalType{TypeId::TEXT}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindBoolAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx, LogicalType{TypeId::BOOLEAN});
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  if (arg_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  if (arg_type.id != TypeId::BOOLEAN && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arg), LogicalType{TypeId::BOOLEAN}));
  return MakeBoundAgg(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  const LogicalType elem_hint =
      (expected_type.id == TypeId::ARRAY) ? expected_type.ArrayElemType()
                                          : LogicalType{TypeId::INVALID};
  auto arg_res = BindUnaryAggArg(fc, ctx, elem_hint);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  LogicalType elem_type = arg->return_type;
  if (elem_type.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_agg(" + elem_type.Name() + ") does not exist");
  }

  if (elem_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  if (elem_type.id == TypeId::SQL_NULL) {
    elem_type = (elem_hint.id != TypeId::INVALID &&
                 elem_hint.id != TypeId::SQL_NULL)
                    ? elem_hint
                    : LogicalType{TypeId::TEXT};
    arg = EnsureCast(std::move(arg), elem_type);
  }

  const LogicalType ret_type = LogicalType::Array(elem_type);
  if (ret_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array nesting depth {} exceeds maximum {}",
                          ret_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindAnyValueAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  auto arg_res = BindUnaryAggArg(fc, ctx, expected_type);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  LogicalType ret_type = arg->return_type;
  if (ret_type.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function any_value(" + ret_type.Name() + ") does not exist");
  }

  if (ret_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  if (ret_type.id == TypeId::SQL_NULL) {
    ret_type = (expected_type.id != TypeId::INVALID &&
                expected_type.id != TypeId::SQL_NULL)
                   ? expected_type
                   : LogicalType{TypeId::TEXT};
    arg = EnsureCast(std::move(arg), ret_type);
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}

}  // namespace

void AttachAggregateBinders(FunctionRegistry& registry) {
  registry.AttachAggregateBinder("count", &BindCountAgg);
  registry.AttachAggregateBinder("sum", &BindSumAgg);
  registry.AttachAggregateBinder("avg", &BindAvgAgg);
  registry.AttachAggregateBinder("min", &BindMinMaxAgg);
  registry.AttachAggregateBinder("max", &BindMinMaxAgg);
  registry.AttachAggregateBinder("string_agg", &BindStringAgg);
  registry.AttachAggregateBinder("bool_and", &BindBoolAgg);
  registry.AttachAggregateBinder("bool_or", &BindBoolAgg);
  registry.AttachAggregateBinder("array_agg", &BindArrayAgg);
  registry.AttachAggregateBinder("any_value", &BindAnyValueAgg);
}

}  // namespace rocksql::binder_function_detail
