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

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"
#include "function/window_function.hpp"

namespace rocksql::binder_detail {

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

namespace {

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
// Generic AST-Free Function Resolution Bridge
// -----------------------------------------------------------------------------

// Builds the inner `BindContext` used while binding aggregate argument
// expressions (preventing nested aggregates/windows while preserving outer
// window-aggregate rules).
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

// Extracts a compile-time constant `Value` from a bound expression (unwrapping
// casts and unary `+`/`-` around integer literals) so functions like
// `round(v, -2)` and `__struct_field_by_name(s, 'f')` can inspect constant
// arguments without depending on `ast::Expr` or `BoundExpr`.
std::optional<Value> TryExtractConstFromBound(const BoundExpr& expr) {
  if (expr.kind == BoundExprKind::CONSTANT) {
    const auto& c = static_cast<const BoundConstantExpr&>(expr);
    if (!c.value.IsNull()) {
      return c.value;
    }
    return std::nullopt;
  }

  if (expr.kind == BoundExprKind::CAST) {
    return TryExtractConstFromBound(
        *static_cast<const BoundCastExpr&>(expr).arg);
  }

  if (expr.kind == BoundExprKind::UNARY) {
    const auto& u = static_cast<const BoundUnaryExpr&>(expr);
    auto inner = TryExtractConstFromBound(*u.arg);
    if (!inner.has_value()) {
      return std::nullopt;
    }

    if (u.op == UnaryOp::PLUS) {
      return inner;
    }

    if (u.op == UnaryOp::MINUS) {
      if (inner->Type().id == TypeId::INT4 &&
          inner->GetInt4() != std::numeric_limits<int32_t>::min()) {
        return Value::MakeInt4(-inner->GetInt4());
      }
      if (inner->Type().id == TypeId::INT8 &&
          inner->GetInt8() != std::numeric_limits<int64_t>::min()) {
        return Value::MakeInt8(-inner->GetInt8());
      }
    }
  }

  return std::nullopt;
}

}  // namespace

// Builds an AST-free `BoundArgInfo` descriptor from a bound expression and its
// source AST node (shared by scalar, aggregate, and table-valued binding).
BoundArgInfo BuildBoundArgInfo(const ast::Expr& ast_arg, const BoundExpr& bound,
                               std::string_view arg_name) {
  BoundArgInfo info;
  info.type = bound.return_type;
  info.is_string_literal = IsStringLiteral(ast_arg);
  info.has_unresolved_param = ContainsUnresolvedParam(bound);

  if (ast_arg.kind == ast::ExprKind::LITERAL) {
    const auto& lit = static_cast<const ast::LiteralExpr&>(ast_arg);
    if (!lit.value.IsNull()) {
      info.const_value = lit.value;
    }
  } else {
    info.const_value = TryExtractConstFromBound(bound);
  }

  info.arg_name = arg_name;
  return info;
}

// Applies per-argument coercion, `$n` parameter propagation, and constant
// replacement directives returned by a function's `resolve` callback.
Status ApplyBoundArgActions(std::vector<std::unique_ptr<BoundExpr>>* bound_args,
                            const std::vector<BoundArgAction>& actions,
                            ParamBindState* params) {
  if (actions.empty()) {
    return Status::Ok();
  }

  if (actions.size() != bound_args->size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "FunctionBindResult::arg_actions size mismatch with bound arguments");
  }

  for (size_t i = 0; i < actions.size(); ++i) {
    const BoundArgAction& act = actions[i];
    if (act.replace_const.has_value()) {
      (*bound_args)[i] =
          std::make_unique<BoundConstantExpr>(*act.replace_const);
      continue;
    }

    if (act.target_type.id != TypeId::INVALID &&
        act.target_type.id != TypeId::SQL_NULL) {
      if (act.propagate_param) {
        PropagateParamType((*bound_args)[i].get(), act.target_type, params,
                           act.allow_param_widen);
      }
      (*bound_args)[i] =
          EnsureCast(std::move((*bound_args)[i]), act.target_type);
    }
  }

  return Status::Ok();
}

namespace {

// Generic binder driver for any `ScalarFunction` with an AST-free `resolve`
// callback (`src/function/builtins/`).
Result<std::unique_ptr<BoundExpr>> BindAndResolveScalar(
    const ScalarFunction& fn, const ast::FuncCallExpr& fc,
    const BindContext& ctx, const LogicalType& expected_type) {
  // Reject out-of-range non-empty argument lists BEFORE binding arguments so
  // arity errors surface ahead of bogus argument binding errors. Empty `()`
  // falls through to `resolve` with zero bound arguments so specialized forms
  // (`ROW()`, `struct_pack()`) retain their exact PostgreSQL diagnostics.
  if (!fc.arg_names.empty() && !fn.accepts_named_args) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "named arguments are not supported for function {}",
                          fc.func_name);
  }

  const size_t nargs = fc.args.size();
  if (nargs > 0 && (nargs < fn.min_args || nargs > fn.max_args)) {
    std::string expected_str = (fn.min_args == fn.max_args)
                                   ? std::to_string(fn.min_args)
                                   : (std::to_string(fn.min_args) + " to " +
                                      std::to_string(fn.max_args));
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} argument(s), got {}",
                          fc.func_name, expected_str, nargs);
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args(nargs);

  FunctionBindInput input;
  input.func_name = fc.func_name;
  input.expected_type = expected_type;
  input.catalog = &ctx.catalog;
  input.args.resize(nargs);
  for (size_t i = 0; i < nargs; ++i) {
    if (i < fc.arg_names.size()) {
      input.args[i].arg_name = fc.arg_names[i];
    }
  }

  for (size_t step = 0; step < nargs; ++step) {
    const size_t i = fn.bind_args_reverse ? (nargs - 1 - step) : step;
    const LogicalType hint =
        (fn.arg_hint != nullptr)
            ? fn.arg_hint(i, nargs, input.args, expected_type)
            : LogicalType{TypeId::INVALID};

    auto arg_res = BindExpr(*fc.args[i], ctx, hint);
    if (!arg_res.ok()) {
      return arg_res.status();
    }

    std::unique_ptr<BoundExpr> bound = std::move(arg_res.value());
    const std::string_view arg_name = (i < fc.arg_names.size())
                                          ? std::string_view{fc.arg_names[i]}
                                          : std::string_view{};
    input.args[i] = BuildBoundArgInfo(*fc.args[i], *bound, arg_name);
    bound_args[i] = std::move(bound);
  }

  auto resolved_res = fn.resolve(fn, input);
  if (!resolved_res.ok()) {
    return resolved_res.status();
  }
  FunctionBindResult resolved = std::move(resolved_res.value());

  if (Status st =
          ApplyBoundArgActions(&bound_args, resolved.arg_actions, ctx.params);
      !st.ok()) {
    return st;
  }

  // Canonicalize named/reordered arguments into positional evaluation slots
  // when the resolver returned an explicit permutation.
  if (!resolved.arg_permutation.empty()) {
    if (resolved.arg_permutation.size() != bound_args.size()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "ScalarFunction '{}' returned invalid arg_permutation length",
          fn.name);
    }

    std::vector<std::unique_ptr<BoundExpr>> reordered(bound_args.size());
    std::vector<bool> used(bound_args.size(), false);
    for (size_t i = 0; i < resolved.arg_permutation.size(); ++i) {
      const size_t src = resolved.arg_permutation[i];
      if (src >= bound_args.size() || used[src]) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "ScalarFunction '{}' returned out-of-range or duplicate "
            "arg_permutation index",
            fn.name);
      }
      used[src] = true;
      reordered[i] = std::move(bound_args[src]);
    }
    bound_args = std::move(reordered);
  }

  const ScalarFunction* target_fn = &fn;
  if (resolved.redirect_scalar.has_value()) {
    target_fn =
        FunctionRegistry::Instance().LookupScalar(*resolved.redirect_scalar);
    if (target_fn == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "ScalarFunction '{}' redirected to unknown function '{}'", fn.name,
          *resolved.redirect_scalar);
    }
  }

  if (ctx.view_expand_state != nullptr && ctx.view_expand_state->collect_deps &&
      ctx.view_expand_state->depth == 0) {
    for (uint32_t tid : resolved.referenced_table_ids) {
      if (tid != 0u) {
        ctx.view_expand_state->direct_dep_table_ids.push_back(tid);
      }
    }
  }

  return std::make_unique<BoundScalarFuncExpr>(
      target_fn, resolved.return_type, std::move(bound_args),
      std::move(resolved.referenced_table_ids));
}

// Generic binder driver for any `AggregateFunction` with an AST-free `resolve`
// callback (shared by both regular aggregates and window aggregates).
Result<std::unique_ptr<BoundExpr>> BindAndResolveAggregate(
    const AggregateFunction& agg_fn, const ast::FuncCallExpr& fc,
    const BindContext& ctx, const LogicalType& expected_type) {
  if (!fc.arg_names.empty()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "named arguments are not supported for aggregate function {}",
        fc.func_name);
  }

  if (fc.agg_star) {
    if (!agg_fn.allow_star || !fc.args.empty()) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function {}(*) does not exist", fc.func_name);
    }

    FunctionBindInput input;
    input.func_name = fc.func_name;
    input.expected_type = expected_type;
    input.is_star = true;

    auto resolved_res = agg_fn.resolve(agg_fn, input);
    if (!resolved_res.ok()) {
      return resolved_res.status();
    }
    return std::make_unique<BoundAggExpr>(
        &agg_fn, resolved_res.value().return_type,
        std::vector<std::unique_ptr<BoundExpr>>{},
        /*is_star=*/true);
  }

  const size_t nargs = fc.args.size();
  if (nargs < agg_fn.min_args || nargs > agg_fn.max_args) {
    std::string expected_str = (agg_fn.min_args == agg_fn.max_args)
                                   ? std::to_string(agg_fn.min_args)
                                   : (std::to_string(agg_fn.min_args) + " to " +
                                      std::to_string(agg_fn.max_args));
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} argument(s), got {}",
                          fc.func_name, expected_str, nargs);
  }

  BindContext arg_ctx = MakeAggArgContext(ctx);
  std::vector<std::unique_ptr<BoundExpr>> bound_args(nargs);

  FunctionBindInput input;
  input.func_name = fc.func_name;
  input.expected_type = expected_type;
  input.catalog = &ctx.catalog;
  input.args.resize(nargs);
  for (size_t i = 0; i < nargs; ++i) {
    if (i < fc.arg_names.size()) {
      input.args[i].arg_name = fc.arg_names[i];
    }
  }

  for (size_t i = 0; i < nargs; ++i) {
    const LogicalType hint =
        (agg_fn.arg_hint != nullptr)
            ? agg_fn.arg_hint(i, nargs, input.args, expected_type)
            : LogicalType{TypeId::INVALID};

    auto arg_res = BindExpr(*fc.args[i], arg_ctx, hint);
    if (!arg_res.ok()) {
      return arg_res.status();
    }

    std::unique_ptr<BoundExpr> bound = std::move(arg_res.value());
    const std::string_view arg_name = (i < fc.arg_names.size())
                                          ? std::string_view{fc.arg_names[i]}
                                          : std::string_view{};
    input.args[i] = BuildBoundArgInfo(*fc.args[i], *bound, arg_name);
    bound_args[i] = std::move(bound);
  }

  auto resolved_res = agg_fn.resolve(agg_fn, input);
  if (!resolved_res.ok()) {
    return resolved_res.status();
  }
  FunctionBindResult resolved = std::move(resolved_res.value());

  if (Status st =
          ApplyBoundArgActions(&bound_args, resolved.arg_actions, ctx.params);
      !st.ok()) {
    return st;
  }

  return std::make_unique<BoundAggExpr>(&agg_fn, resolved.return_type,
                                        std::move(bound_args),
                                        /*is_star=*/false);
}

// -----------------------------------------------------------------------------
// Tier 2b: Time-Series Gapfill Special Forms (`time_bucket_gapfill`, `locf`,
//          `interpolate`)
// -----------------------------------------------------------------------------

bool IsGapfillTimestampLike(const ast::Expr& raw,
                            const BoundExpr& bound) noexcept {
  const TypeId id = bound.return_type.id;
  return id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ ||
         id == TypeId::DATE || id == TypeId::SQL_NULL ||
         (id == TypeId::TEXT && raw.kind == ast::ExprKind::LITERAL);
}

bool IsGapfillIntervalLike(const ast::Expr& raw,
                           const BoundExpr& bound) noexcept {
  const TypeId id = bound.return_type.id;
  return id == TypeId::INTERVAL || id == TypeId::SQL_NULL ||
         (id == TypeId::TEXT && raw.kind == ast::ExprKind::LITERAL);
}

bool IsGapfillIntLike(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8;
}

bool IsGapfillInterpolateNumeric(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::FLOAT8 ||
         id == TypeId::NUMERIC;
}

Result<std::unique_ptr<BoundExpr>> BindTimeBucketGapfill(
    const ast::FuncCallExpr& fc, const BindContext& ctx) {
  if (!ctx.allow_gapfill || ctx.inside_aggregate || ctx.inside_window ||
      ctx.inside_gapfill || ctx.collected_gapfill == nullptr) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "time_bucket_gapfill is only allowed in SELECT, GROUP BY, HAVING, and "
        "ORDER BY clauses");
  }

  const size_t nargs = fc.args.size();
  if (nargs < 2 || nargs > 6) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function time_bucket_gapfill expects 2 to 6 arguments, got {}", nargs);
  }

  constexpr size_t kUnset = std::numeric_limits<size_t>::max();
  size_t idx_width = kUnset;
  size_t idx_ts = kUnset;
  size_t idx_start = kUnset;
  size_t idx_finish = kUnset;
  size_t idx_origin = kUnset;
  size_t idx_offset = kUnset;
  size_t idx_tz = kUnset;

  auto assign_slot = [&](size_t& slot, size_t arg_i,
                         std::string_view label) -> Status {
    if (slot != kUnset) {
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "argument \"{}\" specified more than once in time_bucket_gapfill",
          label);
    }
    slot = arg_i;
    return Status::Ok();
  };

  for (size_t i = 0; i < nargs; ++i) {
    const std::string_view name = (i < fc.arg_names.size())
                                      ? std::string_view{fc.arg_names[i]}
                                      : std::string_view{};
    Status st = Status::Ok();
    if (name.empty()) {
      if (i == 0) {
        st = assign_slot(idx_width, i, "bucket_width");
      } else if (i == 1) {
        st = assign_slot(idx_ts, i, "ts");
      } else if (i == 2) {
        st = assign_slot(idx_start, i, "start");
      } else if (i == 3) {
        st = assign_slot(idx_finish, i, "finish");
      } else if (i == 4) {
        st = assign_slot(idx_origin, i, "origin");
      } else {
        st = assign_slot(idx_offset, i, "offset");
      }
    } else if (name == "bucket_width") {
      st = assign_slot(idx_width, i, "bucket_width");
    } else if (name == "ts") {
      st = assign_slot(idx_ts, i, "ts");
    } else if (name == "start") {
      st = assign_slot(idx_start, i, "start");
    } else if (name == "finish") {
      st = assign_slot(idx_finish, i, "finish");
    } else if (name == "origin") {
      st = assign_slot(idx_origin, i, "origin");
    } else if (name == "offset" || name == "bucket_offset") {
      st = assign_slot(idx_offset, i, "offset");
    } else if (name == "timezone") {
      st = assign_slot(idx_tz, i, "timezone");
    } else {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "unknown named argument \"{}\" for function time_bucket_gapfill",
          name);
    }
    if (!st.ok()) {
      return st;
    }
  }

  if (idx_width == kUnset || idx_ts == kUnset) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function time_bucket_gapfill requires bucket_width and ts arguments");
  }
  if (idx_tz != kUnset && (idx_origin != kUnset || idx_offset != kUnset)) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "time_bucket_gapfill cannot combine timezone with origin or offset");
  }

  BindContext arg_ctx = ctx;
  arg_ctx.allow_aggregates = false;
  arg_ctx.allow_windows = false;
  arg_ctx.allow_gapfill = false;
  arg_ctx.allow_gapfill_funcs = false;
  arg_ctx.inside_gapfill = true;

  std::vector<std::unique_ptr<BoundExpr>> bound_args(nargs);
  // Bind `ts` first so `start`/`finish`/`origin` can inherit its type hint.
  {
    auto ts_res = BindExpr(*fc.args[idx_ts], arg_ctx);
    if (!ts_res.ok()) {
      return ts_res.status();
    }
    bound_args[idx_ts] = std::move(ts_res).value();
  }
  const LogicalType ts_hint = bound_args[idx_ts]->return_type;

  for (size_t i = 0; i < nargs; ++i) {
    if (i == idx_ts) {
      continue;
    }
    LogicalType hint{TypeId::INVALID};
    if (i == idx_start || i == idx_finish || i == idx_origin) {
      if (ts_hint.id == TypeId::TIMESTAMP ||
          ts_hint.id == TypeId::TIMESTAMPTZ || IsGapfillIntLike(ts_hint.id)) {
        hint = ts_hint;
      }
    } else if (i == idx_tz) {
      hint = LogicalType{TypeId::TEXT};
    } else if (i == idx_offset) {
      hint = IsGapfillIntLike(ts_hint.id) ? LogicalType{TypeId::INT8}
                                          : LogicalType{TypeId::INTERVAL};
    }

    auto res = BindExpr(*fc.args[i], arg_ctx, hint);
    if (!res.ok()) {
      return res.status();
    }
    bound_args[i] = std::move(res).value();
  }

  const bool is_int_family =
      IsGapfillIntLike(bound_args[idx_width]->return_type.id) ||
      IsGapfillIntLike(bound_args[idx_ts]->return_type.id);

  LogicalType bucket_type{TypeId::INVALID};
  LogicalType width_type{TypeId::INVALID};

  if (is_int_family) {
    if (idx_origin != kUnset || idx_tz != kUnset) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "integer time_bucket_gapfill does not support origin or timezone");
    }
    auto check_int = [&](size_t idx) -> bool {
      const TypeId tid = bound_args[idx]->return_type.id;
      return IsGapfillIntLike(tid) || tid == TypeId::SQL_NULL;
    };
    if (!check_int(idx_width) || !check_int(idx_ts) ||
        (idx_start != kUnset && !check_int(idx_start)) ||
        (idx_finish != kUnset && !check_int(idx_finish)) ||
        (idx_offset != kUnset && !check_int(idx_offset))) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "integer time_bucket_gapfill expects integer arguments");
    }
    bucket_type = LogicalType{TypeId::INT8};
    width_type = LogicalType{TypeId::INT8};
  } else {
    if (!IsGapfillIntervalLike(*fc.args[idx_width], *bound_args[idx_width]) ||
        !IsGapfillTimestampLike(*fc.args[idx_ts], *bound_args[idx_ts])) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function time_bucket_gapfill({}, {}) does not exist",
          bound_args[idx_width]->return_type.Name(),
          bound_args[idx_ts]->return_type.Name());
    }
    if (idx_tz != kUnset) {
      const TypeId ts_id = bound_args[idx_ts]->return_type.id;
      if (ts_id == TypeId::TIMESTAMP || ts_id == TypeId::DATE) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "time_bucket_gapfill with timezone requires TIMESTAMPTZ input");
      }
      const TypeId tz_id = bound_args[idx_tz]->return_type.id;
      if (tz_id != TypeId::TEXT && tz_id != TypeId::SQL_NULL) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "time_bucket_gapfill timezone argument must be TEXT");
      }
    }
    if (idx_start != kUnset &&
        !IsGapfillTimestampLike(*fc.args[idx_start], *bound_args[idx_start])) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "time_bucket_gapfill start argument must be TIMESTAMP or "
          "TIMESTAMPTZ");
    }
    if (idx_finish != kUnset &&
        !IsGapfillTimestampLike(*fc.args[idx_finish],
                                *bound_args[idx_finish])) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "time_bucket_gapfill finish argument must be TIMESTAMP or "
          "TIMESTAMPTZ");
    }
    if (idx_origin != kUnset &&
        !IsGapfillTimestampLike(*fc.args[idx_origin],
                                *bound_args[idx_origin])) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "time_bucket_gapfill origin argument must be TIMESTAMP or "
          "TIMESTAMPTZ");
    }
    if (idx_offset != kUnset &&
        !IsGapfillIntervalLike(*fc.args[idx_offset], *bound_args[idx_offset])) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "time_bucket_gapfill offset argument must be INTERVAL");
    }

    const bool is_tz =
        (bound_args[idx_ts]->return_type.id == TypeId::TIMESTAMPTZ ||
         idx_tz != kUnset ||
         (idx_start != kUnset &&
          bound_args[idx_start]->return_type.id == TypeId::TIMESTAMPTZ) ||
         (idx_finish != kUnset &&
          bound_args[idx_finish]->return_type.id == TypeId::TIMESTAMPTZ) ||
         (idx_origin != kUnset &&
          bound_args[idx_origin]->return_type.id == TypeId::TIMESTAMPTZ));
    bucket_type = is_tz ? LogicalType{TypeId::TIMESTAMPTZ}
                        : LogicalType{TypeId::TIMESTAMP};
    width_type = LogicalType{TypeId::INTERVAL};
  }

  auto coerce = [&](std::unique_ptr<BoundExpr>& expr,
                    const LogicalType& target) {
    PropagateParamType(expr.get(), target, ctx.params, /*allow_widen=*/false);
    expr = EnsureCast(std::move(expr), target);
  };

  coerce(bound_args[idx_width], width_type);
  coerce(bound_args[idx_ts], bucket_type);
  if (idx_start != kUnset) {
    coerce(bound_args[idx_start], bucket_type);
  }
  if (idx_finish != kUnset) {
    coerce(bound_args[idx_finish], bucket_type);
  }
  if (idx_origin != kUnset) {
    coerce(bound_args[idx_origin], bucket_type);
  }
  if (idx_offset != kUnset) {
    coerce(bound_args[idx_offset], width_type);
  }
  if (idx_tz != kUnset) {
    coerce(bound_args[idx_tz], LogicalType{TypeId::TEXT});
  }

  // Construct canonical `time_bucket(...)` expression used as the inner
  // `GROUP BY` key for `LogicalAggregate`.
  const ScalarFunction* tb_fn =
      FunctionRegistry::Instance().LookupScalar("time_bucket");
  if (tb_fn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "built-in scalar function time_bucket not registered");
  }

  std::vector<std::unique_ptr<BoundExpr>> tb_args;
  tb_args.push_back(bound_args[idx_width]->Clone());
  tb_args.push_back(bound_args[idx_ts]->Clone());
  if (idx_tz != kUnset) {
    tb_args.push_back(bound_args[idx_tz]->Clone());
  } else {
    if (idx_origin != kUnset) {
      tb_args.push_back(bound_args[idx_origin]->Clone());
    }
    if (idx_offset != kUnset) {
      tb_args.push_back(bound_args[idx_offset]->Clone());
    }
  }

  auto canonical_tb = std::make_unique<BoundScalarFuncExpr>(tb_fn, bucket_type,
                                                            std::move(tb_args));

  // Record or deduplicate `BoundGapfillSpec` on the enclosing `BoundSelect`.
  BoundGapfillSpec spec;
  spec.bucket_expr = canonical_tb->Clone();
  spec.ts_expr = bound_args[idx_ts]->Clone();
  spec.width_expr = std::move(bound_args[idx_width]);
  if (idx_start != kUnset) {
    spec.start_expr = std::move(bound_args[idx_start]);
  }
  if (idx_finish != kUnset) {
    spec.finish_expr = std::move(bound_args[idx_finish]);
  }
  if (idx_origin != kUnset) {
    spec.origin_expr = std::move(bound_args[idx_origin]);
  }
  if (idx_offset != kUnset) {
    spec.offset_expr = std::move(bound_args[idx_offset]);
  }
  if (idx_tz != kUnset) {
    spec.timezone_expr = std::move(bound_args[idx_tz]);
  }

  if (!ctx.collected_gapfill->has_value()) {
    *ctx.collected_gapfill = std::move(spec);
  } else {
    BoundGapfillSpec& existing = **ctx.collected_gapfill;
    if (!BoundExprEquals(*existing.bucket_expr, *spec.bucket_expr)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "only one time_bucket_gapfill specification is supported per SELECT "
          "query");
    }
    if (spec.start_expr != nullptr) {
      if (existing.start_expr == nullptr) {
        existing.start_expr = std::move(spec.start_expr);
      } else if (!BoundExprEquals(*existing.start_expr, *spec.start_expr)) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "conflicting start bounds in repeated time_bucket_gapfill calls");
      }
    }
    if (spec.finish_expr != nullptr) {
      if (existing.finish_expr == nullptr) {
        existing.finish_expr = std::move(spec.finish_expr);
      } else if (!BoundExprEquals(*existing.finish_expr, *spec.finish_expr)) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "conflicting finish bounds in repeated time_bucket_gapfill calls");
      }
    }
  }

  return canonical_tb;
}

Result<std::unique_ptr<BoundExpr>> BindGapfillFillFunc(
    const ast::FuncCallExpr& fc, const BindContext& ctx, GapfillFuncKind kind) {
  if (!ctx.allow_gapfill_funcs || ctx.inside_aggregate || ctx.inside_window ||
      ctx.inside_gapfill) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "{}() is only allowed as a top-level post-aggregation expression in "
        "SELECT, HAVING, or ORDER BY of a time_bucket_gapfill query",
        fc.func_name);
  }

  if (kind == GapfillFuncKind::INTERPOLATE) {
    if (!fc.arg_names.empty()) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "named arguments are not supported for function interpolate");
    }
    if (fc.args.size() != 1) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function interpolate expects 1 argument, got {}",
                            fc.args.size());
    }

    BindContext inner_ctx = ctx;
    inner_ctx.inside_gapfill = true;
    inner_ctx.allow_windows = false;
    inner_ctx.allow_gapfill = false;
    inner_ctx.allow_gapfill_funcs = false;

    auto arg_res = BindExpr(*fc.args[0], inner_ctx);
    if (!arg_res.ok()) {
      return arg_res.status();
    }
    std::unique_ptr<BoundExpr> arg = std::move(arg_res).value();

    if (!IsGapfillInterpolateNumeric(arg->return_type.id)) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function interpolate({}) does not exist: numeric input required",
          arg->return_type.Name());
    }

    LogicalType ret_type = arg->return_type;
    return std::make_unique<BoundGapfillExpr>(
        GapfillFuncKind::INTERPOLATE, std::move(arg), std::move(ret_type),
        /*treat_null=*/true);
  }

  // `locf(expr[, treat_null_as_missing := true])`.
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function locf expects 1 or 2 arguments, got {}",
                          fc.args.size());
  }

  size_t idx_val = 0;
  size_t idx_treat_null = std::numeric_limits<size_t>::max();
  if (!fc.arg_names.empty()) {
    idx_val = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < fc.args.size(); ++i) {
      const std::string_view name = (i < fc.arg_names.size())
                                        ? std::string_view{fc.arg_names[i]}
                                        : std::string_view{};
      if (name.empty()) {
        if (i == 0) {
          idx_val = 0;
        } else {
          idx_treat_null = 1;
        }
      } else if (name == "v" || name == "value") {
        if (idx_val != std::numeric_limits<size_t>::max()) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "argument specified more than once in locf");
        }
        idx_val = i;
      } else if (name == "treat_null_as_missing") {
        if (idx_treat_null != std::numeric_limits<size_t>::max()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "argument \"treat_null_as_missing\" specified more than once in "
              "locf");
        }
        idx_treat_null = i;
      } else {
        return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                              "unknown named argument \"{}\" for function locf",
                              name);
      }
    }
    if (idx_val == std::numeric_limits<size_t>::max()) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "function locf requires a value argument");
    }
  } else if (fc.args.size() == 2) {
    idx_treat_null = 1;
  }

  BindContext inner_ctx = ctx;
  inner_ctx.inside_gapfill = true;
  inner_ctx.allow_windows = false;
  inner_ctx.allow_gapfill = false;
  inner_ctx.allow_gapfill_funcs = false;

  auto val_res = BindExpr(*fc.args[idx_val], inner_ctx);
  if (!val_res.ok()) {
    return val_res.status();
  }
  std::unique_ptr<BoundExpr> val_expr = std::move(val_res).value();

  bool treat_null = true;
  if (idx_treat_null != std::numeric_limits<size_t>::max()) {
    BindContext flag_ctx = inner_ctx;
    flag_ctx.allow_aggregates = false;
    auto flag_res = BindExpr(*fc.args[idx_treat_null], flag_ctx,
                             LogicalType{TypeId::BOOLEAN});
    if (!flag_res.ok()) {
      return flag_res.status();
    }
    const BoundExpr& fe = *flag_res.value();
    if (fe.kind != BoundExprKind::CONSTANT ||
        fe.return_type.id != TypeId::BOOLEAN ||
        static_cast<const BoundConstantExpr&>(fe).value.IsNull()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "locf treat_null_as_missing argument must be a non-NULL boolean "
          "constant");
    }
    treat_null = static_cast<const BoundConstantExpr&>(fe).value.GetBool();
  }

  LogicalType ret_type = val_expr->return_type;
  return std::make_unique<BoundGapfillExpr>(GapfillFuncKind::LOCF,
                                            std::move(val_expr),
                                            std::move(ret_type), treat_null);
}

// -----------------------------------------------------------------------------
// Tier 2: Special Syntactic Form (`NULLIF` -> `CASE WHEN a = b THEN NULL ...`)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindNullIf(const ast::FuncCallExpr& fc,
                                              const BindContext& ctx) {
  if (!fc.arg_names.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "named arguments are not supported for function nullif");
  }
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

  auto cmp_res =
      BindComparisonPair(BinaryOp::EQ, "=", a_expr->Clone(), std::move(b_expr),
                         fc.args[0].get(), fc.args[1].get(), ctx.params);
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

void RecordUniqueWindow(const BoundWindowExpr& win,
                        std::vector<std::unique_ptr<BoundWindowExpr>>* out) {
  if (out == nullptr) {
    return;
  }
  for (const auto& existing : *out) {
    if (existing != nullptr && BoundExprEquals(*existing, win)) {
      return;
    }
  }
  out->push_back(win.CloneWindow());
}

[[nodiscard]] bool IsNumericTypeId(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::FLOAT8 ||
         id == TypeId::NUMERIC;
}

// Validates and binds one window frame offset expression (`ROWS` / `GROUPS` /
// `RANGE`).
Result<std::unique_ptr<BoundExpr>> BindWindowFrameOffset(
    const ast::Expr& offset_ast, WindowFrameMode mode,
    const std::vector<BoundOrderByItem>& order_by, const BindContext& ctx) {
  auto bound_res = BindExpr(offset_ast, ctx);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  std::unique_ptr<BoundExpr> expr = std::move(bound_res.value());
  const TypeId off_t = expr->return_type.id;

  if (mode == WindowFrameMode::ROWS || mode == WindowFrameMode::GROUPS) {
    if (off_t == TypeId::SQL_NULL) {
      return EnsureCast(std::move(expr), LogicalType{TypeId::INT8});
    }
    if (off_t != TypeId::INT4 && off_t != TypeId::INT8) {
      return Status::Error(
          SqlState::DATATYPE_MISMATCH,
          "argument of ROWS/GROUPS frame offset must be integer");
    }
    return EnsureCast(std::move(expr), LogicalType{TypeId::INT8});
  }

  // `RANGE` with offset requires exactly one `ORDER BY` column.
  if (order_by.size() != 1) {
    return Status::Error(
        SqlState::WINDOWING_ERROR,
        "RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY "
        "column");
  }

  if (off_t == TypeId::SQL_NULL) {
    return expr;
  }

  const TypeId ord_t = order_by[0].expr->return_type.id;
  if (IsNumericTypeId(ord_t) && IsNumericTypeId(off_t)) {
    return expr;
  }
  if (ord_t == TypeId::DATE &&
      (off_t == TypeId::INT4 || off_t == TypeId::INT8 ||
       off_t == TypeId::INTERVAL)) {
    return expr;
  }
  if ((ord_t == TypeId::TIMESTAMP || ord_t == TypeId::TIMESTAMPTZ) &&
      off_t == TypeId::INTERVAL) {
    return expr;
  }
  if (ord_t == TypeId::INTERVAL && off_t == TypeId::INTERVAL) {
    return expr;
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "RANGE with offset PRECEDING/FOLLOWING is not supported for this "
      "column/offset type combination");
}

// Binds any window function invocation (`func(...) [FILTER (...)] OVER (...)`).
Result<std::unique_ptr<BoundExpr>> BindWindowCall(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    const LogicalType& expected_type) {
  if (ctx.inside_window) {
    return Status::Error(SqlState::WINDOWING_ERROR,
                         "window function calls cannot be nested");
  }
  if (ctx.inside_aggregate) {
    return Status::Error(
        SqlState::WINDOWING_ERROR,
        "aggregate function calls cannot contain window function calls");
  }
  if (!ctx.allow_windows) {
    return Status::Error(SqlState::WINDOWING_ERROR,
                         "window functions are not allowed in this clause");
  }

  const FunctionRegistry& registry = FunctionRegistry::Instance();
  const std::optional<WindowFuncKind> dedicated_opt =
      LookupDedicatedWindowFunc(fc.func_name);
  const AggregateFunction* agg_fn =
      dedicated_opt.has_value() ? nullptr
                                : registry.LookupAggregate(fc.func_name);
  if (agg_fn != nullptr && agg_fn->is_internal && !fc.is_internal_op) {
    agg_fn = nullptr;
  }

  if (!dedicated_opt.has_value() && agg_fn == nullptr) {
    return Status::Error(
        SqlState::WRONG_OBJECT_TYPE,
        "function " + fc.func_name + " is not a window function");
  }

  const WindowFuncKind win_kind =
      dedicated_opt.has_value() ? *dedicated_opt : WindowFuncKind::AGGREGATE;

  if (win_kind != WindowFuncKind::AGGREGATE && fc.agg_filter != nullptr) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "FILTER specified, but " + fc.func_name +
                             " is not an aggregate function");
  }
  if (fc.agg_distinct) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "DISTINCT is not implemented for window functions");
  }
  if (fc.agg_star &&
      (win_kind != WindowFuncKind::AGGREGATE || !agg_fn->allow_star)) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "(*) does not exist");
  }

  // Merge inline `OVER (...)` with any referenced named `WINDOW` definition.
  // Note: `libpg_query` stores bare `OVER w` in `wd.name` (with `ref_name`
  // empty) and parenthesized `OVER (w ...)` in `wd.ref_name`.
  const ast::WindowDef& inline_over = *fc.over;
  const std::string& win_ref_name =
      !inline_over.ref_name.empty() ? inline_over.ref_name : inline_over.name;
  const ResolvedWindowSpec* base_win = nullptr;
  if (!win_ref_name.empty()) {
    if (ctx.named_windows == nullptr) {
      return Status::Error(SqlState::UNDEFINED_OBJECT,
                           "window \"" + win_ref_name + "\" does not exist");
    }
    auto it = ctx.named_windows->find(win_ref_name);
    if (it == ctx.named_windows->end()) {
      return Status::Error(SqlState::UNDEFINED_OBJECT,
                           "window \"" + win_ref_name + "\" does not exist");
    }
    base_win = &it->second;

    if (!inline_over.partition_by.empty()) {
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "cannot override PARTITION BY clause of window \"" +
                               win_ref_name + "\"");
    }
    const bool base_has_order =
        base_win->order_by != nullptr && !base_win->order_by->empty();
    if (base_has_order && !inline_over.order_by.empty()) {
      return Status::Error(
          SqlState::WINDOWING_ERROR,
          "cannot override ORDER BY clause of window \"" + win_ref_name + "\"");
    }
    const bool base_has_frame =
        base_win->frame != nullptr && !base_win->frame->is_default;
    // PostgreSQL rejects parenthesized `OVER (w ...)` (where `ref_name` is
    // populated) unconditionally whenever `w` has a frame clause (`42P20`),
    // even if no inline overrides are present; only bare `OVER w` (where
    // `name` is populated and `ref_name` is empty) may reference a framed `w`.
    if (base_has_frame && !inline_over.ref_name.empty()) {
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "cannot copy window \"" + win_ref_name +
                               "\" because it has a frame clause");
    }
  }

  const std::vector<std::unique_ptr<ast::Expr>>& eff_part_ast =
      (base_win != nullptr && base_win->partition_by != nullptr)
          ? *base_win->partition_by
          : inline_over.partition_by;
  const std::vector<ast::OrderByItem>& eff_order_ast =
      (base_win != nullptr && base_win->order_by != nullptr &&
       !base_win->order_by->empty())
          ? *base_win->order_by
          : inline_over.order_by;
  const ast::WindowFrame* eff_frame_ast =
      (inline_over.frame.has_value() && !inline_over.frame->is_default)
          ? &(*inline_over.frame)
          : (base_win != nullptr && base_win->frame != nullptr
                 ? base_win->frame
                 : (inline_over.frame.has_value() ? &(*inline_over.frame)
                                                  : nullptr));

  // Inner context for window arguments, PARTITION BY, ORDER BY, and frame
  // offsets: blocks nested windows while keeping outer query aggregates legal.
  BindContext win_ctx = ctx;
  win_ctx.inside_window = true;
  win_ctx.allow_windows = false;

  // 1. Bind window function arguments & resolve return type.
  LogicalType ret_type{TypeId::INVALID};
  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bool is_star = fc.agg_star;

  if (win_kind == WindowFuncKind::AGGREGATE) {
    if (!fc.agg_order.empty()) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "aggregate ORDER BY is not implemented for window functions");
    }
    if (agg_fn->resolve == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AggregateFunction '" + std::string(agg_fn->name) +
                               "' missing resolve handler");
    }
    BindContext win_agg_ctx = win_ctx;
    win_agg_ctx.binding_window_agg = true;
    auto agg_res =
        BindAndResolveAggregate(*agg_fn, fc, win_agg_ctx, expected_type);
    if (!agg_res.ok()) {
      return agg_res.status();
    }
    if (agg_res.value()->kind != BoundExprKind::AGGREGATE) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BindAndResolveAggregate returned non-aggregate");
    }
    auto& ba = static_cast<BoundAggExpr&>(*agg_res.value());
    ret_type = ba.return_type;
    is_star = ba.is_star;
    bound_args = std::move(ba.args);
  } else {
    switch (win_kind) {
      case WindowFuncKind::ROW_NUMBER:
      case WindowFuncKind::RANK:
      case WindowFuncKind::DENSE_RANK:
        if (!fc.args.empty()) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "window function " + fc.func_name + " takes 0 arguments");
        }
        ret_type = LogicalType{TypeId::INT8};
        break;

      case WindowFuncKind::PERCENT_RANK:
      case WindowFuncKind::CUME_DIST:
        if (!fc.args.empty()) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "window function " + fc.func_name + " takes 0 arguments");
        }
        ret_type = LogicalType{TypeId::FLOAT8};
        break;

      case WindowFuncKind::NTILE: {
        if (fc.args.size() != 1) {
          return Status::Error(SqlState::UNDEFINED_FUNCTION,
                               "window function ntile takes 1 argument");
        }
        auto a0 = BindExpr(*fc.args[0], win_ctx, LogicalType{TypeId::INT4});
        if (!a0.ok())
          return a0.status();
        const TypeId t0 = a0.value()->return_type.id;
        if (t0 != TypeId::INT4 && t0 != TypeId::INT8 &&
            t0 != TypeId::SQL_NULL) {
          return Status::Error(SqlState::DATATYPE_MISMATCH,
                               "argument of ntile must be integer");
        }
        bound_args.push_back(
            EnsureCast(std::move(a0.value()), LogicalType{TypeId::INT4}));
        ret_type = LogicalType{TypeId::INT4};
        break;
      }

      case WindowFuncKind::LAG:
      case WindowFuncKind::LEAD: {
        if (fc.args.empty() || fc.args.size() > 3) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "window function " + fc.func_name + " takes 1 to 3 arguments");
        }
        auto val_res = BindExpr(*fc.args[0], win_ctx, expected_type);
        if (!val_res.ok())
          return val_res.status();
        std::unique_ptr<BoundExpr> val_expr = std::move(val_res.value());

        std::unique_ptr<BoundExpr> off_expr;
        if (fc.args.size() >= 2) {
          auto o_res =
              BindExpr(*fc.args[1], win_ctx, LogicalType{TypeId::INT4});
          if (!o_res.ok())
            return o_res.status();
          const TypeId ot = o_res.value()->return_type.id;
          if (ot != TypeId::INT4 && ot != TypeId::INT8 &&
              ot != TypeId::SQL_NULL) {
            return Status::Error(
                SqlState::DATATYPE_MISMATCH,
                "offset argument of " + fc.func_name + " must be integer");
          }
          off_expr =
              EnsureCast(std::move(o_res.value()), LogicalType{TypeId::INT4});
        } else {
          off_expr = std::make_unique<BoundConstantExpr>(Value::MakeInt4(1));
        }

        std::unique_ptr<BoundExpr> def_expr;
        if (fc.args.size() == 3) {
          auto d_res = BindExpr(*fc.args[2], win_ctx, val_expr->return_type);
          if (!d_res.ok())
            return d_res.status();
          def_expr = std::move(d_res.value());
          const LogicalType common =
              CommonSuperType(val_expr->return_type, def_expr->return_type);
          if (common.id == TypeId::INVALID) {
            return Status::Error(SqlState::DATATYPE_MISMATCH,
                                 "default value type of " + fc.func_name +
                                     " is incompatible with value type");
          }
          ret_type = (common.id == TypeId::SQL_NULL) ? LogicalType{TypeId::TEXT}
                                                     : common;
          val_expr = EnsureCast(std::move(val_expr), ret_type);
          def_expr = EnsureCast(std::move(def_expr), ret_type);
        } else {
          ret_type = (val_expr->return_type.id == TypeId::SQL_NULL)
                         ? LogicalType{TypeId::TEXT}
                         : val_expr->return_type;
          val_expr = EnsureCast(std::move(val_expr), ret_type);
          def_expr = std::make_unique<BoundConstantExpr>(Value::Null(ret_type));
        }

        bound_args.push_back(std::move(val_expr));
        bound_args.push_back(std::move(off_expr));
        bound_args.push_back(std::move(def_expr));
        break;
      }

      case WindowFuncKind::FIRST_VALUE:
      case WindowFuncKind::LAST_VALUE: {
        if (fc.args.size() != 1) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "window function " + fc.func_name + " takes 1 argument");
        }
        auto a0 = BindExpr(*fc.args[0], win_ctx, expected_type);
        if (!a0.ok())
          return a0.status();
        ret_type = a0.value()->return_type;
        bound_args.push_back(std::move(a0.value()));
        break;
      }

      case WindowFuncKind::NTH_VALUE: {
        if (fc.args.size() != 2) {
          return Status::Error(SqlState::UNDEFINED_FUNCTION,
                               "window function nth_value takes 2 arguments");
        }
        auto a0 = BindExpr(*fc.args[0], win_ctx, expected_type);
        if (!a0.ok())
          return a0.status();
        auto a1 = BindExpr(*fc.args[1], win_ctx, LogicalType{TypeId::INT4});
        if (!a1.ok())
          return a1.status();
        const TypeId t1 = a1.value()->return_type.id;
        if (t1 != TypeId::INT4 && t1 != TypeId::INT8 &&
            t1 != TypeId::SQL_NULL) {
          return Status::Error(SqlState::DATATYPE_MISMATCH,
                               "second argument of nth_value must be integer");
        }
        ret_type = a0.value()->return_type;
        bound_args.push_back(std::move(a0.value()));
        bound_args.push_back(
            EnsureCast(std::move(a1.value()), LogicalType{TypeId::INT4}));
        break;
      }

      case WindowFuncKind::AGGREGATE:
        break;
    }
  }

  // 2. Bind optional `FILTER (WHERE ...)` for window aggregates.
  std::unique_ptr<BoundExpr> bound_filter;
  if (fc.agg_filter != nullptr) {
    auto f_res =
        BindExpr(*fc.agg_filter, win_ctx, LogicalType{TypeId::BOOLEAN});
    if (!f_res.ok())
      return f_res.status();
    bound_filter = std::move(f_res.value());
    if (bound_filter->return_type.id != TypeId::BOOLEAN &&
        bound_filter->return_type.id != TypeId::SQL_NULL) {
      return Status::Error(SqlState::DATATYPE_MISMATCH,
                           "argument of FILTER must be type boolean");
    }
    bound_filter =
        EnsureCast(std::move(bound_filter), LogicalType{TypeId::BOOLEAN});
  }

  // 3. Bind `PARTITION BY` and `ORDER BY`.
  std::vector<std::unique_ptr<BoundExpr>> bound_part;
  bound_part.reserve(eff_part_ast.size());
  for (const auto& p : eff_part_ast) {
    auto p_res = BindExpr(*p, win_ctx);
    if (!p_res.ok())
      return p_res.status();
    if (p_res.value()->return_type.id != TypeId::SQL_NULL &&
        !p_res.value()->return_type.IsHashable()) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "could not identify an equality operator for type " +
                               p_res.value()->return_type.Name());
    }
    bound_part.push_back(std::move(p_res.value()));
  }

  std::vector<BoundOrderByItem> bound_order;
  bound_order.reserve(eff_order_ast.size());
  for (const ast::OrderByItem& ob : eff_order_ast) {
    auto o_res = BindExpr(*ob.expr, win_ctx);
    if (!o_res.ok())
      return o_res.status();
    if (o_res.value()->return_type.id != TypeId::SQL_NULL &&
        !o_res.value()->return_type.IsOrderable()) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "could not identify an ordering operator for type " +
                               o_res.value()->return_type.Name());
    }
    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;
    bound_order.push_back(BoundOrderByItem{
        std::move(o_res.value()),
        ob.is_desc,
        nulls_first,
    });
  }

  // 4. Resolve and validate window frame specification.
  BoundWindowFrame bound_frame;
  if (eff_frame_ast == nullptr || eff_frame_ast->is_default) {
    bound_frame.mode = WindowFrameMode::RANGE;
    bound_frame.start.kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
    bound_frame.end.kind = bound_order.empty()
                               ? WindowFrameBoundKind::UNBOUNDED_FOLLOWING
                               : WindowFrameBoundKind::CURRENT_ROW;
    bound_frame.exclude = WindowFrameExclude::NO_OTHERS;
  } else {
    const ast::WindowFrame& wf = *eff_frame_ast;
    bound_frame.mode = wf.mode;
    bound_frame.start.kind = wf.start.kind;
    bound_frame.end.kind = wf.end.kind;
    bound_frame.exclude = wf.exclude;

    // Validate illegal frame start/end combinations (PG `42P20`).
    if (bound_frame.start.kind == WindowFrameBoundKind::UNBOUNDED_FOLLOWING) {
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "frame start cannot be UNBOUNDED FOLLOWING");
    }
    if (bound_frame.end.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING) {
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "frame end cannot be UNBOUNDED PRECEDING");
    }
    if (bound_frame.start.kind == WindowFrameBoundKind::CURRENT_ROW &&
        bound_frame.end.kind == WindowFrameBoundKind::OFFSET_PRECEDING) {
      return Status::Error(
          SqlState::WINDOWING_ERROR,
          "frame starting from current row cannot have preceding rows");
    }
    if (bound_frame.start.kind == WindowFrameBoundKind::OFFSET_FOLLOWING &&
        (bound_frame.end.kind == WindowFrameBoundKind::CURRENT_ROW ||
         bound_frame.end.kind == WindowFrameBoundKind::OFFSET_PRECEDING)) {
      return Status::Error(
          SqlState::WINDOWING_ERROR,
          "frame starting from following row cannot end with current or "
          "preceding row");
    }
    if (bound_frame.mode == WindowFrameMode::GROUPS && bound_order.empty()) {
      return Status::Error(SqlState::WINDOWING_ERROR,
                           "GROUPS mode requires an ORDER BY clause");
    }

    if (wf.start.offset != nullptr) {
      auto s_off = BindWindowFrameOffset(*wf.start.offset, bound_frame.mode,
                                         bound_order, win_ctx);
      if (!s_off.ok())
        return s_off.status();
      bound_frame.start.offset = std::move(s_off.value());
    }
    if (wf.end.offset != nullptr) {
      auto e_off = BindWindowFrameOffset(*wf.end.offset, bound_frame.mode,
                                         bound_order, win_ctx);
      if (!e_off.ok())
        return e_off.status();
      bound_frame.end.offset = std::move(e_off.value());
    }
  }

  auto win_expr = std::make_unique<BoundWindowExpr>(
      win_kind, agg_fn, ret_type, std::move(bound_args), is_star,
      std::move(bound_filter), std::move(bound_part), std::move(bound_order),
      std::move(bound_frame));

  RecordUniqueWindow(*win_expr, ctx.collected_windows);
  return win_expr;
}

// -----------------------------------------------------------------------------
// Function Call Dispatch Entry Point
// -----------------------------------------------------------------------------

Result<std::vector<BoundOrderByItem>> BindAggOrderBy(
    const std::vector<ast::OrderByItem>& order_ast,
    const std::vector<std::unique_ptr<BoundExpr>>& agg_args, bool is_distinct,
    const BindContext& ctx) {
  std::vector<BoundOrderByItem> out;
  if (order_ast.empty()) {
    return out;
  }

  BindContext order_ctx = MakeAggArgContext(ctx);
  out.reserve(order_ast.size());
  for (const ast::OrderByItem& ob : order_ast) {
    auto o_res = BindExpr(*ob.expr, order_ctx);
    if (!o_res.ok()) {
      return o_res.status();
    }
    std::unique_ptr<BoundExpr> bound_ob = std::move(o_res).value();
    if (bound_ob->return_type.id != TypeId::SQL_NULL &&
        !bound_ob->return_type.IsOrderable()) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "could not identify an ordering operator for type " +
                               bound_ob->return_type.Name());
    }

    if (is_distinct) {
      bool found = false;
      for (const auto& a : agg_args) {
        if (a != nullptr && BoundExprEquals(*bound_ob, *a)) {
          found = true;
          break;
        }
      }
      if (!found) {
        return Status::Error(
            SqlState::INVALID_COLUMN_REFERENCE,
            "in an aggregate with DISTINCT, ORDER BY expressions must appear "
            "in argument list");
      }
    }

    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;
    out.push_back(BoundOrderByItem{
        std::move(bound_ob),
        ob.is_desc,
        nulls_first,
    });
  }
  return out;
}

Result<std::unique_ptr<BoundExpr>> BindFuncCall(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    const LogicalType& expected_type) {
  // Tier 0: Window function calls (`func(...) OVER (...)`), plus dedicated
  // window functions called without `OVER` (`42P20`).
  if (fc.over != nullptr) {
    if (!fc.arg_names.empty()) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "named arguments are not supported for window function {}",
          fc.func_name);
    }
    return BindWindowCall(fc, ctx, expected_type);
  }
  if (LookupDedicatedWindowFunc(fc.func_name).has_value()) {
    return Status::Error(
        SqlState::WINDOWING_ERROR,
        "window function " + fc.func_name + " requires an OVER clause");
  }

  const FunctionRegistry& registry = FunctionRegistry::Instance();

  // Tier 1: Built-in aggregate functions from `FunctionRegistry`.
  if (const AggregateFunction* agg_fn = registry.LookupAggregate(fc.func_name);
      agg_fn != nullptr && (!agg_fn->is_internal || fc.is_internal_op)) {
    if (!ctx.allow_aggregates) {
      return Status::Error(
          SqlState::GROUPING_ERROR,
          "aggregate functions are not allowed in this clause");
    }
    if (ctx.inside_aggregate) {
      return Status::Error(SqlState::GROUPING_ERROR,
                           "aggregate function calls cannot be nested");
    }
    if (fc.agg_star && !agg_fn->allow_star) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "function " + fc.func_name + "(*) does not exist");
    }
    if (fc.agg_star && fc.agg_distinct) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot use DISTINCT with '*' in aggregate");
    }
    if (agg_fn->resolve == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AggregateFunction '" + std::string(agg_fn->name) +
                               "' missing resolve handler");
    }

    auto bound_res = BindAndResolveAggregate(*agg_fn, fc, ctx, expected_type);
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

      auto filter_res =
          BindExpr(*fc.agg_filter, filter_ctx, LogicalType{TypeId::BOOLEAN});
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
      if (fc.agg_distinct) {
        for (const auto& a : agg.args) {
          if (a->return_type.id != TypeId::SQL_NULL &&
              !a->return_type.IsHashable()) {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "could not identify an equality operator for type " +
                    a->return_type.Name());
          }
        }
      }
      auto ord_res =
          BindAggOrderBy(fc.agg_order, agg.args, fc.agg_distinct, ctx);
      if (!ord_res.ok()) {
        return ord_res.status();
      }
      agg.is_distinct = fc.agg_distinct;
      agg.order_by = std::move(ord_res).value();
      agg.filter_expr = std::move(bound_filter);
      if (!IsUnresolvedParamAggregate(agg)) {
        RecordUniqueAggregate(agg, ctx.collected_aggs);
      }
    }
    return bound_res;
  }

  // Non-aggregate calls never accept `func(*)`, `DISTINCT`, `ORDER BY`, or `FILTER`.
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
  if (!fc.agg_order.empty()) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "ORDER BY specified, but " + fc.func_name +
                             " is not an aggregate function");
  }

  // Tier 2: Special syntactic SQL forms desugared at bind time.
  if (fc.func_name == "nullif") {
    return BindNullIf(fc, ctx);
  }
  if (fc.func_name == "time_bucket_gapfill") {
    return BindTimeBucketGapfill(fc, ctx);
  }
  if (fc.func_name == "locf") {
    return BindGapfillFillFunc(fc, ctx, GapfillFuncKind::LOCF);
  }
  if (fc.func_name == "interpolate") {
    return BindGapfillFillFunc(fc, ctx, GapfillFuncKind::INTERPOLATE);
  }

  // Tier 3: Built-in scalar functions from `FunctionRegistry`.
  if (const ScalarFunction* fn = registry.LookupScalar(fc.func_name);
      fn != nullptr) {
    // Internal operator helpers (`__array_subscript`, `__make_array`, etc.)
    // are reachable strictly when synthesized by Parser (`is_internal_op ==
    // true`); reject direct user-written SQL calls as undefined functions.
    if (fn->is_internal && !fc.is_internal_op) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "function " + fc.func_name + "() does not exist");
    }
    if (fn->resolve == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ScalarFunction '" + std::string(fn->name) +
                               "' missing resolve handler");
    }
    return BindAndResolveScalar(*fn, fc, ctx, expected_type);
  }

  // Unknown function: preserve historical error diagnostics (bind single arg
  // first so undefined-column errors still surface before 42883).
  if (fc.args.size() != 1) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name +
                             " expects 1 argument, got " +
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
