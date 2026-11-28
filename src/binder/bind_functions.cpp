// =============================================================================
// binder/bind_functions.cpp — Declarative SQL & Catalog Function Registry
// =============================================================================
//
// Binds `ast::FuncCallExpr` nodes via `GetFuncBindRegistry()`, a static
// lookup table mapping canonical lowercase function names to small, single-
// responsibility handler functions grouped into three categories:
//
//   1. Aggregate functions (`count`, `sum`, `avg`, `min`, `max`, `string_agg`)
//   2. General SQL built-ins & internal array operators (`nullif`, `abs`,
//      `lower`, `upper`, `length`/`char_length`/`character_length`,
//      `array_upper`, `array_to_string`, `__array_subscript`,
//      `__array_op_any`, `__array_op_all`)
//   3. `pg_catalog` metadata & session inspection functions (`current_schema`,
//      `current_database`, `version`, `pg_get_userbyid`,
//      `pg_table_is_visible`, `format_type`, `pg_get_expr`,
//      `pg_get_indexdef`, `pg_get_constraintdef`, `pg_partition_ancestors`,
//      `pg_get_statisticsobjdef_columns`, `pg_relation_is_publishable`)
//
// Adding a new built-in SQL function requires only writing one small handler
// and adding a single entry to `GetFuncBindRegistry()`.
// =============================================================================

#include "binder/binder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"

namespace rocksql::binder_detail {
namespace {

using FuncBindHandler = Result<std::unique_ptr<BoundExpr>> (*)(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType expected_type);

struct FuncRegistryEntry {
  bool is_aggregate = false;
  FuncBindHandler handler = nullptr;
};

// -----------------------------------------------------------------------------
// Shared Argument & Aggregate Registration Helpers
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

std::unique_ptr<BoundExpr> MakeScalarFunc(
    ScalarFuncKind kind, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args) {
  return std::make_unique<BoundScalarFuncExpr>(kind, ret_type, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindTextArg(std::string_view func_name,
                                               const ast::Expr& ast_arg,
                                               const BindContext& ctx) {
  auto r = BindExpr(ast_arg, ctx, LogicalType{TypeId::TEXT});
  if (!r.ok()) {
    return r.status();
  }
  std::unique_ptr<BoundExpr> b = std::move(r.value());
  if (b->return_type.id != TypeId::TEXT &&
      b->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) + " argument has incompatible type " +
            b->return_type.Name());
  }
  return EnsureCast(std::move(b), LogicalType{TypeId::TEXT});
}

Result<std::unique_ptr<BoundExpr>> BindIntArg(std::string_view func_name,
                                              const ast::Expr& ast_arg,
                                              const BindContext& ctx,
                                              LogicalType target) {
  auto r = BindExpr(ast_arg, ctx, target);
  if (!r.ok()) {
    return r.status();
  }
  std::unique_ptr<BoundExpr> b = std::move(r.value());
  if (b->return_type.id == TypeId::TEXT && IsStringLiteral(ast_arg)) {
    return EnsureCast(std::move(b), target);
  }
  if (b->return_type.id != TypeId::INT4 &&
      b->return_type.id != TypeId::INT8 &&
      b->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) + " argument has incompatible type " +
            b->return_type.Name());
  }
  return EnsureCast(std::move(b), target);
}

Result<std::unique_ptr<BoundExpr>> BindBoolArg(std::string_view func_name,
                                               const ast::Expr& ast_arg,
                                               const BindContext& ctx) {
  const LogicalType target{TypeId::BOOLEAN};
  auto r = BindExpr(ast_arg, ctx, target);
  if (!r.ok()) {
    return r.status();
  }
  std::unique_ptr<BoundExpr> b = std::move(r.value());
  if (b->return_type.id == TypeId::TEXT && IsStringLiteral(ast_arg)) {
    return EnsureCast(std::move(b), target);
  }
  if (b->return_type.id != TypeId::BOOLEAN &&
      b->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) + " argument has incompatible type " +
            b->return_type.Name());
  }
  return EnsureCast(std::move(b), target);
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
// Category 1: Aggregate Functions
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

// -----------------------------------------------------------------------------
// Category 2: General SQL Built-in Scalar Functions & Array Operators
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindNullIf(const ast::FuncCallExpr& fc,
                                              const BindContext& ctx,
                                              LogicalType /*expected_type*/) {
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

Result<std::unique_ptr<BoundExpr>> BindAbs(const ast::FuncCallExpr& fc,
                                           const BindContext& ctx,
                                           LogicalType expected_type) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  const LogicalType arg_expected = expected_type.IsNumeric()
                                       ? expected_type
                                       : LogicalType{TypeId::SQL_NULL};
  auto arg_res = BindExpr(*fc.args[0], ctx, arg_expected);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;
  if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function abs(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(ScalarFuncKind::ABS, arg_type, std::move(args));
}

template <ScalarFuncKind Kind, TypeId ReturnTypeId>
Result<std::unique_ptr<BoundExpr>> BindUnaryTextFunc(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto arg_res = BindExpr(*fc.args[0], ctx, LogicalType{TypeId::TEXT});
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;
  if (arg_type.id != TypeId::TEXT && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(" + arg_type.Name() +
            ") does not exist");
  }

  arg = EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(Kind, LogicalType{ReturnTypeId}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindArrayUpper(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_upper expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }
  auto arr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  auto dim_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!dim_res.ok()) {
    return dim_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr_res.value()));
  args.push_back(std::move(dim_res.value()));
  return MakeScalarFunc(ScalarFuncKind::ARRAY_UPPER, LogicalType{TypeId::INT4},
                        std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindArrayToString(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_to_string expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  for (const auto& a : fc.args) {
    auto res = BindTextArg(fc.func_name, *a, ctx);
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }
  return MakeScalarFunc(ScalarFuncKind::ARRAY_TO_STRING,
                        LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindArraySubscript(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType expected_type) {
  if (fc.args.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_subscript expects 2 arguments");
  }
  auto arr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  auto idx_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!idx_res.ok()) {
    return idx_res.status();
  }

  const LogicalType elem_type = (expected_type.id != TypeId::SQL_NULL &&
                                 expected_type.id != TypeId::INVALID)
                                    ? expected_type
                                    : LogicalType{TypeId::TEXT};
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr_res.value()));
  args.push_back(std::move(idx_res.value()));
  return MakeScalarFunc(ScalarFuncKind::ARRAY_SUBSCRIPT, elem_type,
                        std::move(args));
}

template <ScalarFuncKind Kind>
Result<std::unique_ptr<BoundExpr>> BindArrayQuantifiedOp(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_op_any/all expects 3 arguments");
  }
  auto op_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!op_res.ok()) {
    return op_res.status();
  }
  auto lhs_res = BindExpr(*fc.args[1], ctx);
  if (!lhs_res.ok()) {
    return lhs_res.status();
  }
  auto rhs_res = BindTextArg(fc.func_name, *fc.args[2], ctx);
  if (!rhs_res.ok()) {
    return rhs_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(op_res.value()));
  args.push_back(std::move(lhs_res.value()));
  args.push_back(std::move(rhs_res.value()));
  return MakeScalarFunc(Kind, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

// -----------------------------------------------------------------------------
// Category 3: pg_catalog Metadata & Session Inspection Functions
// -----------------------------------------------------------------------------

template <ScalarFuncKind Kind>
Result<std::unique_ptr<BoundExpr>> BindZeroArgTextFunc(
    const ast::FuncCallExpr& fc, const BindContext& /*ctx*/,
    LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "() expects 0 arguments, got " +
            std::to_string(fc.args.size()));
  }
  return MakeScalarFunc(Kind, LogicalType{TypeId::TEXT}, {});
}

template <ScalarFuncKind Kind, TypeId ReturnTypeId>
Result<std::unique_ptr<BoundExpr>> BindUnaryOidFunc(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }
  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  return MakeScalarFunc(Kind, LogicalType{ReturnTypeId}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindFormatType(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function format_type expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }
  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }
  auto mod_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!mod_res.ok()) {
    return mod_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  args.push_back(std::move(mod_res.value()));
  return MakeScalarFunc(ScalarFuncKind::FORMAT_TYPE, LogicalType{TypeId::TEXT},
                        std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetExpr(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_expr expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }
  auto expr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!expr_res.ok()) {
    return expr_res.status();
  }
  auto rel_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT8});
  if (!rel_res.ok()) {
    return rel_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(expr_res.value()));
  args.push_back(std::move(rel_res.value()));
  if (fc.args.size() == 3) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }
  return MakeScalarFunc(ScalarFuncKind::PG_GET_EXPR, LogicalType{TypeId::TEXT},
                        std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetIndexDef(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_indexdef expects 1 to 3 arguments, got " +
            std::to_string(fc.args.size()));
  }
  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  if (fc.args.size() >= 2) {
    auto col_res =
        BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
    if (!col_res.ok()) {
      return col_res.status();
    }
    args.push_back(std::move(col_res.value()));
  }
  if (fc.args.size() == 3) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }
  return MakeScalarFunc(ScalarFuncKind::PG_GET_INDEXDEF,
                        LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetConstraintDef(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_constraintdef expects 1 or 2 arguments, got " +
            std::to_string(fc.args.size()));
  }
  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  if (fc.args.size() == 2) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[1], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }
  return MakeScalarFunc(ScalarFuncKind::PG_GET_CONSTRAINTDEF,
                        LogicalType{TypeId::TEXT}, std::move(args));
}

// -----------------------------------------------------------------------------
// Declarative Function-Binding Dispatch Table
// -----------------------------------------------------------------------------

const std::unordered_map<std::string_view, FuncRegistryEntry>&
GetFuncBindRegistry() {
  static const std::unordered_map<std::string_view, FuncRegistryEntry>
      kRegistry = {
          // --- Aggregate Functions ---
          {"count", {true, &BindCountAgg}},
          {"sum", {true, &BindSumAgg}},
          {"avg", {true, &BindAvgAgg}},
          {"min", {true, &BindMinMaxAgg<AggFuncKind::MIN>}},
          {"max", {true, &BindMinMaxAgg<AggFuncKind::MAX>}},
          {"string_agg", {true, &BindStringAgg}},

          // --- General SQL Built-in Scalar Functions & Array Ops ---
          {"nullif", {false, &BindNullIf}},
          {"abs", {false, &BindAbs}},
          {"lower",
           {false, &BindUnaryTextFunc<ScalarFuncKind::LOWER, TypeId::TEXT>}},
          {"upper",
           {false, &BindUnaryTextFunc<ScalarFuncKind::UPPER, TypeId::TEXT>}},
          {"length",
           {false, &BindUnaryTextFunc<ScalarFuncKind::LENGTH, TypeId::INT4>}},
          {"char_length",
           {false, &BindUnaryTextFunc<ScalarFuncKind::LENGTH, TypeId::INT4>}},
          {"character_length",
           {false, &BindUnaryTextFunc<ScalarFuncKind::LENGTH, TypeId::INT4>}},
          {"array_upper", {false, &BindArrayUpper}},
          {"array_to_string", {false, &BindArrayToString}},
          {"__array_subscript", {false, &BindArraySubscript}},
          {"__array_op_any",
           {false, &BindArrayQuantifiedOp<ScalarFuncKind::ARRAY_OP_ANY>}},
          {"__array_op_all",
           {false, &BindArrayQuantifiedOp<ScalarFuncKind::ARRAY_OP_ALL>}},

          // --- pg_catalog Metadata & Session Inspection Functions ---
          {"current_schema",
           {false, &BindZeroArgTextFunc<ScalarFuncKind::CURRENT_SCHEMA>}},
          {"current_database",
           {false, &BindZeroArgTextFunc<ScalarFuncKind::CURRENT_DATABASE>}},
          {"version",
           {false, &BindZeroArgTextFunc<ScalarFuncKind::VERSION>}},
          {"pg_get_userbyid",
           {false, &BindUnaryOidFunc<ScalarFuncKind::PG_GET_USERBYID,
                                     TypeId::TEXT>}},
          {"pg_table_is_visible",
           {false, &BindUnaryOidFunc<ScalarFuncKind::PG_TABLE_IS_VISIBLE,
                                     TypeId::BOOLEAN>}},
          {"format_type", {false, &BindFormatType}},
          {"pg_get_expr", {false, &BindPgGetExpr}},
          {"pg_get_indexdef", {false, &BindPgGetIndexDef}},
          {"pg_get_constraintdef", {false, &BindPgGetConstraintDef}},
          {"pg_partition_ancestors",
           {false, &BindUnaryOidFunc<ScalarFuncKind::PG_PARTITION_ANCESTORS,
                                     TypeId::INT8>}},
          {"pg_get_statisticsobjdef_columns",
           {false,
            &BindUnaryOidFunc<ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS,
                              TypeId::TEXT>}},
          {"pg_relation_is_publishable",
           {false,
            &BindUnaryOidFunc<ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE,
                              TypeId::BOOLEAN>}},
      };
  return kRegistry;
}

}  // namespace

// -----------------------------------------------------------------------------
// Function Call Dispatch Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindFuncCall(const ast::FuncCallExpr& fc,
                                                const BindContext& ctx,
                                                LogicalType expected_type) {
  const auto& registry = GetFuncBindRegistry();
  const auto it = registry.find(fc.func_name);

  if (it == registry.end()) {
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
    auto arg_res = BindExpr(*fc.args[0], ctx);
    if (!arg_res.ok()) {
      return arg_res.status();
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "() does not exist");
  }

  const FuncRegistryEntry& entry = it->second;
  if (entry.is_aggregate) {
    if (!ctx.allow_aggregates) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate functions are not allowed in this clause");
    }
    if (ctx.inside_aggregate) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate function calls cannot be nested");
    }
    return entry.handler(fc, ctx, expected_type);
  }

  if (fc.agg_star) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "(*) does not exist");
  }
  return entry.handler(fc, ctx, expected_type);
}

}  // namespace rocksql::binder_detail
