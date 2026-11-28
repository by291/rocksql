// =============================================================================
// binder/bind_functions.cpp — Aggregate, Special-Form & Scalar Function Binding
// =============================================================================
//
// Dispatches `ast::FuncCallExpr` nodes in three clean tiers:
//
//   1. Aggregate functions (`count`, `sum`, `avg`, `min`, `max`, `string_agg`)
//      — validated against `BindContext::allow_aggregates` and
//        `inside_aggregate` and deduplicated into `ctx.collected_aggs`.
//   2. Special SQL syntactic forms (`nullif`) — desugared directly at bind
//      time into a searched `BoundCaseExpr` (preserving the strong invariant
//      that every `ScalarFunction` in `FunctionRegistry` has `eval != null`).
//   3. Built-in scalar functions — looked up dynamically in
//      `FunctionRegistry::Instance().LookupScalar(fc.func_name)` so adding new
//      scalar built-ins requires zero edits to this file.
// =============================================================================

#include "binder/binder_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_detail {
namespace {

using AggBindHandler = Result<std::unique_ptr<BoundExpr>> (*)(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType expected_type);

// -----------------------------------------------------------------------------
// Shared Aggregate Registration & Context Helpers
// -----------------------------------------------------------------------------

void RecordUniqueAggregate(const BoundAggExpr& agg,
                           std::vector<std::unique_ptr<BoundAggExpr>>* out) {
  if (out == nullptr) {
    return;
  }

  for (const auto& existing : *out) {
    if (existing != nullptr && BoundExprEquals(*existing, agg)) {
      return;
    }
  }

  out->push_back(agg.CloneAgg());
}

// Builds a child `BindContext` for aggregate arguments that preserves active
// FROM/outer bindings while blocking nested aggregates (`SUM(COUNT(*))`).
BindContext MakeAggArgContext(const BindContext& ctx) noexcept {
  BindContext arg_ctx = ctx;
  arg_ctx.inside_aggregate = true;
  arg_ctx.collected_aggs = nullptr;
  return arg_ctx;
}

// Validates that an aggregate (other than `count(*)`) does not use `*`, checks
// single-argument arity, and binds `fc.args[0]` inside `MakeAggArgContext(ctx)`.
Result<std::unique_ptr<BoundExpr>> BindUnaryAggArg(const ast::FuncCallExpr& fc,
                                                   const BindContext& ctx) {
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
  return BindExpr(*fc.args[0], arg_ctx);
}

// -----------------------------------------------------------------------------
// Tier 1: Aggregate Functions
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindCountAgg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.agg_star) {
    if (!fc.args.empty()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "(*) does not exist");
    }

    auto agg = std::make_unique<BoundAggExpr>(
        AggFuncKind::COUNT_STAR, LogicalType{TypeId::INT8}, nullptr);
    RecordUniqueAggregate(*agg, ctx.collected_aggs);
    return agg;
  }

  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  auto agg = std::make_unique<BoundAggExpr>(
      AggFuncKind::COUNT, LogicalType{TypeId::INT8}, std::move(arg_res.value()));
  RecordUniqueAggregate(*agg, ctx.collected_aggs);
  return agg;
}

Result<std::unique_ptr<BoundExpr>> BindSumAgg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  // Defer aggregate recording when `$n` is still unresolved so the fixed-point
  // rebind loop (or final 42P18 check) handles its converged type cleanly.
  if (arg->kind == BoundExprKind::PARAM && arg_type.id == TypeId::SQL_NULL) {
    return std::make_unique<BoundAggExpr>(
        AggFuncKind::SUM, LogicalType{TypeId::SQL_NULL}, std::move(arg));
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
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function sum(" + arg_type.Name() + ") does not exist");
  }

  auto agg = std::make_unique<BoundAggExpr>(AggFuncKind::SUM, ret_type,
                                            std::move(arg));
  RecordUniqueAggregate(*agg, ctx.collected_aggs);
  return agg;
}

Result<std::unique_ptr<BoundExpr>> BindAvgAgg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  if (arg->kind == BoundExprKind::PARAM && arg_type.id == TypeId::SQL_NULL) {
    return std::make_unique<BoundAggExpr>(
        AggFuncKind::AVG, LogicalType{TypeId::SQL_NULL}, std::move(arg));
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
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function avg(" + arg_type.Name() + ") does not exist");
  }

  auto agg = std::make_unique<BoundAggExpr>(AggFuncKind::AVG, ret_type,
                                            std::move(arg));
  RecordUniqueAggregate(*agg, ctx.collected_aggs);
  return agg;
}

template <AggFuncKind Kind>
Result<std::unique_ptr<BoundExpr>> BindMinMaxAgg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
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

  auto agg = std::make_unique<BoundAggExpr>(Kind, arg_type, std::move(arg));
  RecordUniqueAggregate(*agg, ctx.collected_aggs);
  return agg;
}

Result<std::unique_ptr<BoundExpr>> BindStringAgg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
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

  std::unique_ptr<BoundExpr> val_expr =
      EnsureCast(std::move(val_res.value()), LogicalType{TypeId::TEXT});
  std::unique_ptr<BoundExpr> sep_expr =
      EnsureCast(std::move(sep_res.value()), LogicalType{TypeId::TEXT});

  auto agg = std::make_unique<BoundAggExpr>(
      AggFuncKind::STRING_AGG, LogicalType{TypeId::TEXT}, std::move(val_expr),
      std::move(sep_expr));
  RecordUniqueAggregate(*agg, ctx.collected_aggs);
  return agg;
}

const std::unordered_map<std::string_view, AggBindHandler>&
GetAggBindRegistry() {
  static const std::unordered_map<std::string_view, AggBindHandler> kRegistry =
      {
          {"count", &BindCountAgg},
          {"sum", &BindSumAgg},
          {"avg", &BindAvgAgg},
          {"min", &BindMinMaxAgg<AggFuncKind::MIN>},
          {"max", &BindMinMaxAgg<AggFuncKind::MAX>},
          {"string_agg", &BindStringAgg},
      };
  return kRegistry;
}

// -----------------------------------------------------------------------------
// Tier 2: Special Syntactic Form (`NULLIF` -> `CASE WHEN a = b THEN NULL ...`)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindNullIf(const ast::FuncCallExpr& fc,
                                              const BindContext& ctx) {
  if (fc.args.size() != 2) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function nullif requires exactly 2 arguments");
  }

  auto a_res = BindExpr(*fc.args[0], ctx);
  if (!a_res.ok()) {
    return a_res.status();
  }
  auto b_res = BindExpr(*fc.args[1], ctx);
  if (!b_res.ok()) {
    return b_res.status();
  }

  std::unique_ptr<BoundExpr> a_expr = std::move(a_res.value());
  std::unique_ptr<BoundExpr> b_expr = std::move(b_res.value());

  // Resolve NULLIF(a, b) result type: normally `a`'s type, except when `a` is
  // untyped NULL or a bare string literal paired with a concrete non-TEXT `b`.
  LogicalType result_type = a_expr->return_type;
  if (result_type.id == TypeId::SQL_NULL &&
      b_expr->return_type.id != TypeId::SQL_NULL) {
    result_type = b_expr->return_type;
  } else if (b_expr->return_type.id != TypeId::TEXT &&
             b_expr->return_type.id != TypeId::SQL_NULL &&
             IsStringLiteral(*fc.args[0])) {
    result_type = b_expr->return_type;
    a_expr = EnsureCast(std::move(a_expr), result_type);
  }

  auto cmp_res = BindComparisonPair(
      BinaryOp::EQ, "=", a_expr->Clone(), std::move(b_expr), fc.args[0].get(),
      fc.args[1].get(), ctx.params);
  if (!cmp_res.ok()) {
    return cmp_res.status();
  }

  a_expr = EnsureCast(std::move(a_expr), result_type);

  // Desugar NULLIF(a, b) cleanly to `CASE WHEN a = b THEN NULL ELSE a END`.
  std::vector<BoundCaseWhen> whens;
  whens.push_back(BoundCaseWhen{
      std::move(cmp_res.value()),
      std::make_unique<BoundConstantExpr>(Value::Null(result_type)),
  });
  return std::make_unique<BoundCaseExpr>(result_type, std::move(whens),
                                         std::move(a_expr));
}

}  // namespace

// -----------------------------------------------------------------------------
// Function Call Dispatch Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindFuncCall(const ast::FuncCallExpr& fc,
                                                const BindContext& ctx,
                                                LogicalType expected_type) {
  // Tier 1: Aggregate functions.
  const auto& agg_registry = GetAggBindRegistry();
  if (const auto it = agg_registry.find(fc.func_name);
      it != agg_registry.end()) {
    if (!ctx.allow_aggregates) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate functions are not allowed in this clause");
    }
    if (ctx.inside_aggregate) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate function calls cannot be nested");
    }
    return it->second(fc, ctx, expected_type);
  }

  // Non-aggregate calls never accept `func(*)`.
  if (fc.agg_star) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "(*) does not exist");
  }

  // Tier 2: Special syntactic SQL forms desugared at bind time.
  if (fc.func_name == "nullif") {
    return BindNullIf(fc, ctx);
  }

  // Tier 3: Built-in scalar functions from `FunctionRegistry`.
  if (const ScalarFunction* fn =
          FunctionRegistry::Instance().LookupScalar(fc.func_name);
      fn != nullptr) {
    if (fn->bind == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ScalarFunction '" + std::string(fn->name) + "' missing bind handler");
    }
    return fn->bind(*fn, fc, ctx, expected_type);
  }

  // Unknown function: preserve historical error diagnostics (bind single arg
  // first so undefined-column errors still surface before 42883).
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto arg_res = BindExpr(*fc.args[0], ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  return Status::Error(SqlState::UNDEFINED_FUNCTION,
                       "function " + fc.func_name + "() does not exist");
}

}  // namespace rocksql::binder_detail
