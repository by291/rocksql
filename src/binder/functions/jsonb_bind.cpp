// =============================================================================
// binder/functions/jsonb_bind.cpp — Built-In PostgreSQL JSONB Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "binder/functions/function_bind_helpers.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::binder_function_detail {
namespace {

using function_detail::BindBoolArg;
using function_detail::BindTextArg;
using function_detail::MakeScalarFunc;

// Binds an argument expected to be `JSONB` (allowing string literals and
// untyped `SQL_NULL` to coerce implicitly to `JSONB` matching PostgreSQL
// unknown-literal resolution).
Result<std::unique_ptr<BoundExpr>> BindJsonbArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto bound_res =
      binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::JSONB});
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(bound_res.value());
  const LogicalType arg_type = arg->return_type;
  if (arg_type.id == TypeId::JSONB) {
    return arg;
  }
  if (arg_type.id == TypeId::SQL_NULL ||
      (arg_type.id == TypeId::TEXT && binder_detail::IsStringLiteral(ast_arg))) {
    return binder_detail::EnsureCast(std::move(arg),
                                     LogicalType{TypeId::JSONB});
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "function " + std::string(func_name) + "(" + arg_type.Name() +
          ") does not exist");
}

// Reusable binder for unary `JSONB` functions returning `ReturnTypeId`.
template <TypeId ReturnTypeId>
Result<std::unique_ptr<BoundExpr>> BindUnaryJsonbFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto arg_res = BindJsonbArg(fc.func_name, *fc.args[0], ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeScalarFunc(self, LogicalType{ReturnTypeId}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindToJsonb(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function to_jsonb expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto arg_res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::JSONB}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindJsonbBuildArray(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());

  for (const auto& ast_arg : fc.args) {
    auto bound_res = binder_detail::BindExpr(*ast_arg, ctx);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    args.push_back(std::move(bound_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::JSONB}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindJsonbBuildObject(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if ((fc.args.size() % 2) != 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "argument list must have even number of elements");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());

  for (const auto& ast_arg : fc.args) {
    auto bound_res = binder_detail::BindExpr(*ast_arg, ctx);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    args.push_back(std::move(bound_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::JSONB}, std::move(args));
}

template <TypeId ReturnTypeId>
Result<std::unique_ptr<BoundExpr>> BindJsonbExtractPath(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects at least 1 argument");
  }

  auto target_res = BindJsonbArg(fc.func_name, *fc.args[0], ctx);
  if (!target_res.ok()) {
    return target_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  args.push_back(std::move(target_res.value()));

  for (size_t i = 1; i < fc.args.size(); ++i) {
    auto seg_res = BindTextArg(fc.func_name, *fc.args[i], ctx);
    if (!seg_res.ok()) {
      return seg_res.status();
    }
    args.push_back(std::move(seg_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{ReturnTypeId}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindJsonbSet(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 3 || fc.args.size() > 4) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function jsonb_set expects 3 or 4 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto target_res = BindJsonbArg(fc.func_name, *fc.args[0], ctx);
  if (!target_res.ok()) {
    return target_res.status();
  }

  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
  auto path_res = binder_detail::BindExpr(*fc.args[1], ctx, text_arr_t);
  if (!path_res.ok()) {
    return path_res.status();
  }
  std::unique_ptr<BoundExpr> path_expr = std::move(path_res.value());
  if (path_expr->return_type.id == TypeId::SQL_NULL) {
    binder_detail::PropagateParamType(path_expr.get(), text_arr_t, ctx.params,
                                      /*allow_widen=*/false);
    path_expr = binder_detail::EnsureCast(std::move(path_expr), text_arr_t);
  } else if (path_expr->return_type.id == TypeId::ARRAY) {
    const LogicalType& elem_t = path_expr->return_type.ArrayElemType();
    if (elem_t.id != TypeId::TEXT && elem_t.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function jsonb_set(jsonb, " + path_expr->return_type.Name() +
              ", jsonb) does not exist");
    }
    path_expr = binder_detail::EnsureCast(std::move(path_expr), text_arr_t);
  } else if (path_expr->return_type.id != TypeId::TEXT) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function jsonb_set(jsonb, " + path_expr->return_type.Name() +
            ", jsonb) does not exist");
  }

  auto new_val_res = BindJsonbArg(fc.func_name, *fc.args[2], ctx);
  if (!new_val_res.ok()) {
    return new_val_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  args.push_back(std::move(target_res.value()));
  args.push_back(std::move(path_expr));
  args.push_back(std::move(new_val_res.value()));

  if (fc.args.size() == 4) {
    auto create_res = BindBoolArg(fc.func_name, *fc.args[3], ctx);
    if (!create_res.ok()) {
      return create_res.status();
    }
    args.push_back(std::move(create_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::JSONB}, std::move(args));
}

}  // namespace

void AttachJsonbBinders(FunctionRegistry& registry) {
  registry.AttachScalarBinder("jsonb_typeof",
                              &BindUnaryJsonbFunc<TypeId::TEXT>);
  registry.AttachScalarBinder("jsonb_array_length",
                              &BindUnaryJsonbFunc<TypeId::INT4>);
  registry.AttachScalarBinder("jsonb_build_object", &BindJsonbBuildObject);
  registry.AttachScalarBinder("jsonb_build_array", &BindJsonbBuildArray);
  registry.AttachScalarBinder("to_jsonb", &BindToJsonb);
  registry.AttachScalarBinder("jsonb_pretty",
                              &BindUnaryJsonbFunc<TypeId::TEXT>);
  registry.AttachScalarBinder("jsonb_extract_path",
                              &BindJsonbExtractPath<TypeId::JSONB>);
  registry.AttachScalarBinder("jsonb_extract_path_text",
                              &BindJsonbExtractPath<TypeId::TEXT>);
  registry.AttachScalarBinder("jsonb_set", &BindJsonbSet);
  registry.AttachScalarBinder("jsonb_strip_nulls",
                              &BindUnaryJsonbFunc<TypeId::JSONB>);
}

}  // namespace rocksql::binder_function_detail
