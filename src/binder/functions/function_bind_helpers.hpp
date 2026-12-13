#pragma once

// =============================================================================
// binder/functions/function_bind_helpers.hpp — Shared Function Binding Helpers
// =============================================================================
//
// Private bind-side argument validation & coercion utilities shared across the
// category binder modules in `src/binder/functions/`:
//   - `MakeScalarFunc`, `BindTextArg`, `BindIntArg`, `BindBoolArg`
//   - Reusable bind templates for unary TEXT, zero-arg TEXT, and unary OID
//     functions.
//
// Layer Isolation:
//   - Depends ONLY on `binder/`, `common/`, `function/`, and `parser/`.
//   - Contains zero `runtime/` or `execution/` includes.
// =============================================================================

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {

// Constructs a `BoundScalarFuncExpr` referencing the registered descriptor
// `self` with resolved `ret_type` and bound operand list `args`.
[[nodiscard]] std::unique_ptr<BoundExpr> MakeScalarFunc(
    const ScalarFunction& self, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args);

// Binds an argument expected to be `TEXT` (or untyped `SQL_NULL`), inserting an
// explicit cast to `TEXT` when needed and rejecting non-text types with `42883`.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindTextArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx);

// Binds an integer argument (`INT4`, `INT8`, string literal, or `SQL_NULL`)
// coerced to `target` (`INT4` or `INT8`), rejecting other types with `42883`.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindIntArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx, LogicalType target);

// Binds a boolean argument (`BOOLEAN`, string literal, or `SQL_NULL`) coerced
// to `BOOLEAN`, rejecting other types with `42883`.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindBoolArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx);

// Reusable binder for unary `TEXT` functions returning `ReturnTypeId`
// (e.g. `LOWER`, `UPPER`, `LENGTH`).
template <TypeId ReturnTypeId>
Result<std::unique_ptr<BoundExpr>> BindUnaryTextFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto arg_res = binder_detail::BindExpr(*fc.args[0], ctx,
                                         LogicalType{TypeId::TEXT});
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

  arg = binder_detail::EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(self, LogicalType{ReturnTypeId}, std::move(args));
}

// Reusable binder for zero-argument session metadata functions returning `TEXT`
// (e.g. `current_schema()`, `current_database()`, `version()`).
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindZeroArgTextFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type);

// Reusable binder for unary `OID` (`INT8`) `pg_catalog` helper functions
// returning `ReturnTypeId`.
template <TypeId ReturnTypeId>
Result<std::unique_ptr<BoundExpr>> BindUnaryOidFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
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
  return MakeScalarFunc(self, LogicalType{ReturnTypeId}, std::move(args));
}

}  // namespace rocksql::function_detail
