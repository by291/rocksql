#pragma once

// =============================================================================
// function/function_helpers.hpp — Shared Bind & Vectorized Execution Helpers
// =============================================================================
//
// Private authoring utilities shared across the category modules in
// `src/function/` (`math_functions.cpp`, `string_functions.cpp`,
// `array_functions.cpp`, `pg_catalog_functions.cpp`):
//
//   1. Bind-side argument validation & coercion helpers (`MakeScalarFunc`,
//      `BindTextArg`, `BindIntArg`, `BindBoolArg`, plus concise reusable bind
//      templates for unary TEXT, zero-arg TEXT, and unary OID functions).
//   2. Execution-side compile-time vectorized loop driver (`RunScalarRowLoop`)
//      that preserves `VectorType::CONSTANT` folding with zero per-row virtual
//      dispatch, plus shared row evaluators for constant metadata and NULL stubs.
// =============================================================================

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/exec_context.hpp"
#include "execution/vector.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {

// -----------------------------------------------------------------------------
// Bind-Side Argument Coercion & Reusable Bind Templates
// -----------------------------------------------------------------------------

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

// -----------------------------------------------------------------------------
// Execution-Side Vectorized Loop Driver & Common Row Evaluators
// -----------------------------------------------------------------------------

// Compiles a flat, direct chunk loop for `RowFn` so `sf.func` is dispatched
// once per expression node while `RowFn` inlines cleanly inside the hot loop.
// When `all_const` is true, evaluates row 0 once and broadcasts a
// `VectorType::CONSTANT` output vector.
template <auto RowFn>
Status RunScalarRowLoop(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const ExecContext* ctx) {
  if (all_const) {
    Vector tmp(out->type(), 1);
    Status st = RowFn(sf, arg_vecs, 0, &tmp, 0, ctx);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(sf, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Row evaluator that unconditionally writes SQL `NULL` (used by compatibility
// `pg_catalog` stub functions whose features are absent in RockSQL).
[[nodiscard]] Status EvalAlwaysNullRow(const BoundScalarFuncExpr& sf,
                                       const std::vector<Vector>& arg_vecs,
                                       size_t in_idx, Vector* dst,
                                       size_t out_idx, const ExecContext* ctx);

// Row evaluator that writes a compile-time constant `TEXT` literal (used by
// zero-argument session metadata functions).
template <const std::string_view& Literal>
Status EvalConstMetadataRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  dst->SetText(out_idx, Literal);
  return Status::Ok();
}

}  // namespace rocksql::function_detail
