// =============================================================================
// function/function_helpers.cpp — Shared Bind & Row Evaluator Helper Bodies
// =============================================================================
//
// Implements the non-template argument-binding helpers and common row
// evaluators declared in `function/function_helpers.hpp`.
// =============================================================================

#include "function/function_helpers.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql::function_detail {

// -----------------------------------------------------------------------------
// Bind-Side Argument Coercion Helpers
// -----------------------------------------------------------------------------

std::unique_ptr<BoundExpr> MakeScalarFunc(
    const ScalarFunction& self, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args) {
  return std::make_unique<BoundScalarFuncExpr>(&self, ret_type,
                                               std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindTextArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto r = binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::TEXT});
  if (!r.ok()) {
    return r.status();
  }

  std::unique_ptr<BoundExpr> b = std::move(r.value());
  if (b->return_type.id != TypeId::TEXT &&
      b->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) +
            " argument has incompatible type " + b->return_type.Name());
  }

  return binder_detail::EnsureCast(std::move(b), LogicalType{TypeId::TEXT});
}

Result<std::unique_ptr<BoundExpr>> BindIntArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx, LogicalType target) {
  auto r = binder_detail::BindExpr(ast_arg, ctx, target);
  if (!r.ok()) {
    return r.status();
  }

  std::unique_ptr<BoundExpr> b = std::move(r.value());
  if (b->return_type.id == TypeId::TEXT &&
      binder_detail::IsStringLiteral(ast_arg)) {
    return binder_detail::EnsureCast(std::move(b), target);
  }

  if (b->return_type.id != TypeId::INT4 && b->return_type.id != TypeId::INT8 &&
      b->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) +
            " argument has incompatible type " + b->return_type.Name());
  }

  return binder_detail::EnsureCast(std::move(b), target);
}

Result<std::unique_ptr<BoundExpr>> BindBoolArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  const LogicalType target{TypeId::BOOLEAN};
  auto r = binder_detail::BindExpr(ast_arg, ctx, target);
  if (!r.ok()) {
    return r.status();
  }

  std::unique_ptr<BoundExpr> b = std::move(r.value());
  if (b->return_type.id == TypeId::TEXT &&
      binder_detail::IsStringLiteral(ast_arg)) {
    return binder_detail::EnsureCast(std::move(b), target);
  }

  if (b->return_type.id != TypeId::BOOLEAN &&
      b->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) +
            " argument has incompatible type " + b->return_type.Name());
  }

  return binder_detail::EnsureCast(std::move(b), target);
}

Result<std::unique_ptr<BoundExpr>> BindZeroArgTextFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "() expects 0 arguments, got " +
            std::to_string(fc.args.size()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, {});
}

// -----------------------------------------------------------------------------
// Common Row Evaluators
// -----------------------------------------------------------------------------

Status EvalAlwaysNullRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& /*arg_vecs*/,
                         size_t /*in_idx*/, Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  dst->SetNull(out_idx);
  return Status::Ok();
}

}  // namespace rocksql::function_detail
