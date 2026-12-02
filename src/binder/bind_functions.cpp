// =============================================================================
// binder/bind_functions.cpp — Aggregate, Special-Form & Scalar Function Binding
// =============================================================================
//
// Dispatches `ast::FuncCallExpr` nodes in three clean tiers:
//
//   1. Aggregate functions — looked up dynamically in
//      `FunctionRegistry::Instance().LookupAggregate(fc.func_name)`, validated
//      against `BindContext::allow_aggregates` / `inside_aggregate` /
//      `allow_star`, and deduplicated automatically into `ctx.collected_aggs`.
//   2. Special SQL syntactic forms (`nullif`) — desugared directly at bind
//      time into a searched `BoundCaseExpr` (preserving the strong invariant
//      that every `ScalarFunction` in `FunctionRegistry` has `eval != null`).
//   3. Built-in scalar functions — looked up dynamically in
//      `FunctionRegistry::Instance().LookupScalar(fc.func_name)`.
//
// Adding new scalar or aggregate built-ins requires ZERO edits to this file.
// =============================================================================

#include "binder/binder_internal.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_detail {
namespace {

// -----------------------------------------------------------------------------
// Aggregate Deduplication & Unresolved-Parameter Guard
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

// Returns true when an aggregate returned `SQL_NULL` solely because one of its
// arguments contains a still-unresolved `BoundParamExpr` (e.g. `SUM($1)` or
// `SUM(-$1)` during pass 1 of `Binder::BindWithParams`). Recording is deferred
// so the fixed-point rebind loop populates `collected_aggs` once `$1`
// converges, while concrete `MIN(NULL)` / `MAX(NULL)` calls are still recorded
// immediately.
bool IsUnresolvedParamAggregate(const BoundAggExpr& agg) {
  if (agg.return_type.id != TypeId::SQL_NULL) {
    return false;
  }

  for (const auto& arg : agg.args) {
    if (arg != nullptr && arg->return_type.id == TypeId::SQL_NULL &&
        ContainsUnresolvedParam(*arg)) {
      return true;
    }
  }
  return false;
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
  const FunctionRegistry& registry = FunctionRegistry::Instance();

  // Tier 1: Built-in aggregate functions from `FunctionRegistry`.
  if (const AggregateFunction* agg_fn = registry.LookupAggregate(fc.func_name);
      agg_fn != nullptr) {
    if (!ctx.allow_aggregates) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate functions are not allowed in this clause");
    }
    if (ctx.inside_aggregate) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate function calls cannot be nested");
    }
    if (fc.agg_star && !agg_fn->allow_star) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "(*) does not exist");
    }
    if (fc.agg_star && fc.agg_distinct) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot use DISTINCT with '*' in aggregate");
    }
    if (agg_fn->bind == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AggregateFunction '" + std::string(agg_fn->name) +
                               "' missing bind handler");
    }

    auto bound_res = agg_fn->bind(*agg_fn, fc, ctx, expected_type);
    if (!bound_res.ok()) {
      return bound_res.status();
    }

    // Bind optional `FILTER (WHERE <bool_expr>)` in an inner-aggregate context
    // so nested aggregates inside `FILTER` are rejected with `42803`.
    std::unique_ptr<BoundExpr> bound_filter;
    if (fc.agg_filter != nullptr) {
      BindContext filter_ctx = ctx;
      filter_ctx.inside_aggregate = true;
      filter_ctx.collected_aggs = nullptr;

      auto filter_res = BindExpr(*fc.agg_filter, filter_ctx,
                                 LogicalType{TypeId::BOOLEAN});
      if (!filter_res.ok()) {
        return filter_res.status();
      }
      bound_filter = std::move(filter_res.value());

      if (bound_filter->return_type.id != TypeId::BOOLEAN &&
          bound_filter->return_type.id != TypeId::SQL_NULL) {
        return Status::Error(SqlState::DATATYPE_MISMATCH,
                             "argument of FILTER must be type boolean");
      }
      bound_filter =
          EnsureCast(std::move(bound_filter), LogicalType{TypeId::BOOLEAN});
    }

    if (bound_res.value()->kind == BoundExprKind::AGGREGATE) {
      auto& agg = static_cast<BoundAggExpr&>(*bound_res.value());
      agg.is_distinct = fc.agg_distinct;
      agg.filter_expr = std::move(bound_filter);
      if (!IsUnresolvedParamAggregate(agg)) {
        RecordUniqueAggregate(agg, ctx.collected_aggs);
      }
    }
    return bound_res;
  }

  // Non-aggregate calls never accept `func(*)`, `DISTINCT`, or `FILTER`.
  if (fc.agg_star) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "(*) does not exist");
  }
  if (fc.agg_filter != nullptr) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "FILTER specified, but " + fc.func_name +
                             " is not an aggregate function");
  }
  if (fc.agg_distinct) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "DISTINCT specified, but " + fc.func_name +
                             " is not an aggregate function");
  }

  // Tier 2: Special syntactic SQL forms desugared at bind time.
  if (fc.func_name == "nullif") {
    return BindNullIf(fc, ctx);
  }

  // Tier 3: Built-in scalar functions from `FunctionRegistry`.
  if (const ScalarFunction* fn = registry.LookupScalar(fc.func_name);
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
