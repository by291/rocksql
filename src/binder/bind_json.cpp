// =============================================================================
// binder/bind_json.cpp — Standard SQL/JSON Expression Binder
// =============================================================================
//
// Binds PostgreSQL 17/18 SQL/JSON constructor and predicate AST nodes:
//   - `IS [NOT] JSON` -> internal `__is_json`
//   - `JSON_OBJECT`   -> internal `__sql_json_object`
//   - `JSON_ARRAY`    -> internal `__sql_json_array` (and `SubqueryKind::JSON_ARRAY`)
//   - `JSON(...)`     -> internal `__sql_json_parse`
//   - `JSON_SCALAR`   -> internal `__sql_json_scalar`
//   - `JSON_SERIALIZE`-> internal `__sql_json_serialize`
//
// First-class query functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`) and
// SQL/JSON aggregates (`JSON_ARRAYAGG`, `JSON_OBJECTAGG`) will also live here.
// =============================================================================

#include "binder/binder_internal.hpp"
#include "binder/bound_expr_visitor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonpath.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_detail {
namespace {

constexpr int32_t kSqlJsonRetJsonb = 0;
constexpr int32_t kSqlJsonRetText = 1;
constexpr int32_t kSqlJsonRetBytea = 2;

int32_t EncodeReturningTypeCode(const LogicalType& t) noexcept {
  switch (t.id) {
    case TypeId::JSONB:
      return kSqlJsonRetJsonb;
    case TypeId::TEXT:
      return kSqlJsonRetText;
    case TypeId::BYTEA:
      return kSqlJsonRetBytea;
    default:
      return -1;
  }
}

// Resolves and constructs an internal `BoundScalarFuncExpr` from pre-bound
// argument expressions and their matching `BoundArgInfo` descriptors.
Result<std::unique_ptr<BoundExpr>> FinalizeInternalScalar(
    std::string_view fn_name,
    std::vector<std::unique_ptr<BoundExpr>> bound_args,
    std::vector<BoundArgInfo> arg_infos, const BindContext& ctx,
    const LogicalType& expected_type) {
  const ScalarFunction* fn = FunctionRegistry::Instance().LookupScalar(fn_name);
  if (fn == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Binder: built-in {} not registered", fn_name);
  }

  FunctionBindInput input;
  input.func_name = fn_name;
  input.expected_type = expected_type;
  input.catalog = &ctx.catalog;
  input.args = std::move(arg_infos);

  auto resolved = fn->resolve(*fn, input);
  if (!resolved.ok()) {
    return resolved.status();
  }

  if (Status st = ApplyBoundArgActions(
          &bound_args, resolved.value().arg_actions, ctx.params);
      !st.ok()) {
    return st;
  }

  return std::make_unique<BoundScalarFuncExpr>(fn, resolved.value().return_type,
                                               std::move(bound_args));
}

BoundArgInfo MakeConstArgInfo(const Value& val) {
  return BoundArgInfo{
      .type = val.Type(),
      .const_value = val,
  };
}

}  // namespace

Result<LogicalType> ResolveJsonConstructorReturningType(
    const std::optional<ast::TypeRef>& ret_type,
    const LogicalType& default_type, bool allow_jsonb,
    std::string_view context_name, const BindContext& ctx) {
  if (!ret_type.has_value()) {
    return default_type;
  }

  auto resolved = Binder::ResolveTypeRef(*ret_type, ctx.catalog);
  if (!resolved.ok()) {
    return resolved.status();
  }

  const LogicalType& t = resolved.value();
  if ((allow_jsonb && t.id == TypeId::JSONB) || t.id == TypeId::TEXT ||
      t.id == TypeId::BYTEA) {
    return t;
  }

  return Status::Errorf(
      SqlState::DATATYPE_MISMATCH,
      "cannot return type {} from {} (expected {})", t.Name(), context_name,
      allow_jsonb ? "jsonb, text, or bytea" : "text or bytea");
}

Result<std::unique_ptr<BoundExpr>> BindJsonIsPredicate(
    const ast::JsonIsPredicateExpr& pred, const BindContext& ctx,
    const LogicalType& expected_type) {
  auto bound_inner = BindExpr(*pred.expr, ctx);
  if (!bound_inner.ok()) {
    return bound_inner.status();
  }

  const Value item_val = Value::MakeInt4(pred.item_type);
  const Value uniq_val = Value::MakeBool(pred.unique_keys);

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(3u);
  bound_args.push_back(std::move(bound_inner.value()));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(item_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(uniq_val));

  std::vector<BoundArgInfo> infos;
  infos.reserve(3u);
  infos.push_back(BuildBoundArgInfo(*pred.expr, *bound_args[0]));
  infos.push_back(MakeConstArgInfo(item_val));
  infos.push_back(MakeConstArgInfo(uniq_val));

  return FinalizeInternalScalar("__is_json", std::move(bound_args),
                                std::move(infos), ctx, expected_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonObjectExpr(
    const ast::JsonObjectExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type) {
  auto ret_res = ResolveJsonConstructorReturningType(
      expr.returning_type, LogicalType{TypeId::JSONB},
      /*allow_jsonb=*/true, "JSON_OBJECT", ctx);
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  const Value absent_val = Value::MakeBool(expr.absent_on_null);
  const Value uniq_val = Value::MakeBool(expr.unique_keys);
  const Value ret_code =
      Value::MakeInt4(EncodeReturningTypeCode(ret_res.value()));

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  std::vector<BoundArgInfo> infos;
  bound_args.reserve(3u + expr.pairs.size() * 3u);
  infos.reserve(3u + expr.pairs.size() * 3u);

  bound_args.push_back(std::make_unique<BoundConstantExpr>(absent_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(uniq_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(ret_code));
  infos.push_back(MakeConstArgInfo(absent_val));
  infos.push_back(MakeConstArgInfo(uniq_val));
  infos.push_back(MakeConstArgInfo(ret_code));

  for (const auto& kv : expr.pairs) {
    auto key_res = BindExpr(*kv.key_expr, ctx, LogicalType{TypeId::TEXT});
    if (!key_res.ok()) {
      return key_res.status();
    }

    const LogicalType val_hint = (kv.val_format == JsonFormatKind::JSON)
                                     ? LogicalType{TypeId::TEXT}
                                     : LogicalType{TypeId::INVALID};
    auto val_res = BindExpr(*kv.val_expr, ctx, val_hint);
    if (!val_res.ok()) {
      return val_res.status();
    }

    const Value fmt_val = Value::MakeInt4(static_cast<int32_t>(kv.val_format));
    infos.push_back(BuildBoundArgInfo(*kv.key_expr, *key_res.value()));
    infos.push_back(BuildBoundArgInfo(*kv.val_expr, *val_res.value()));
    infos.push_back(MakeConstArgInfo(fmt_val));

    bound_args.push_back(std::move(key_res.value()));
    bound_args.push_back(std::move(val_res.value()));
    bound_args.push_back(std::make_unique<BoundConstantExpr>(fmt_val));
  }

  return FinalizeInternalScalar("__sql_json_object", std::move(bound_args),
                                std::move(infos), ctx, expected_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonArrayExpr(
    const ast::JsonArrayExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type) {
  auto ret_res = ResolveJsonConstructorReturningType(
      expr.returning_type, LogicalType{TypeId::JSONB},
      /*allow_jsonb=*/true, "JSON_ARRAY", ctx);
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  const Value absent_val = Value::MakeBool(expr.absent_on_null);
  const Value ret_code =
      Value::MakeInt4(EncodeReturningTypeCode(ret_res.value()));

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  std::vector<BoundArgInfo> infos;
  bound_args.reserve(2u + expr.elems.size() * 2u);
  infos.reserve(2u + expr.elems.size() * 2u);

  bound_args.push_back(std::make_unique<BoundConstantExpr>(absent_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(ret_code));
  infos.push_back(MakeConstArgInfo(absent_val));
  infos.push_back(MakeConstArgInfo(ret_code));

  for (const auto& elem : expr.elems) {
    const LogicalType elem_hint = (elem.format == JsonFormatKind::JSON)
                                      ? LogicalType{TypeId::TEXT}
                                      : LogicalType{TypeId::INVALID};
    auto val_res = BindExpr(*elem.expr, ctx, elem_hint);
    if (!val_res.ok()) {
      return val_res.status();
    }

    const Value fmt_val = Value::MakeInt4(static_cast<int32_t>(elem.format));
    infos.push_back(BuildBoundArgInfo(*elem.expr, *val_res.value()));
    infos.push_back(MakeConstArgInfo(fmt_val));

    bound_args.push_back(std::move(val_res.value()));
    bound_args.push_back(std::make_unique<BoundConstantExpr>(fmt_val));
  }

  return FinalizeInternalScalar("__sql_json_array", std::move(bound_args),
                                std::move(infos), ctx, expected_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonParseExpr(
    const ast::JsonParseExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type) {
  auto ret_res = ResolveJsonConstructorReturningType(
      expr.returning_type, LogicalType{TypeId::JSONB},
      /*allow_jsonb=*/true, "JSON()", ctx);
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  auto inner_res = BindExpr(*expr.expr, ctx, LogicalType{TypeId::TEXT});
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  const Value fmt_val = Value::MakeInt4(static_cast<int32_t>(expr.format));
  const Value uniq_val = Value::MakeBool(expr.unique_keys);
  const Value ret_code =
      Value::MakeInt4(EncodeReturningTypeCode(ret_res.value()));

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(4u);
  bound_args.push_back(std::move(inner_res.value()));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(fmt_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(uniq_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(ret_code));

  std::vector<BoundArgInfo> infos;
  infos.reserve(4u);
  infos.push_back(BuildBoundArgInfo(*expr.expr, *bound_args[0]));
  infos.push_back(MakeConstArgInfo(fmt_val));
  infos.push_back(MakeConstArgInfo(uniq_val));
  infos.push_back(MakeConstArgInfo(ret_code));

  return FinalizeInternalScalar("__sql_json_parse", std::move(bound_args),
                                std::move(infos), ctx, expected_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonScalarExpr(
    const ast::JsonScalarExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type) {
  auto inner_res = BindExpr(*expr.expr, ctx);
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.push_back(std::move(inner_res.value()));

  std::vector<BoundArgInfo> infos;
  infos.push_back(BuildBoundArgInfo(*expr.expr, *bound_args[0]));

  return FinalizeInternalScalar("__sql_json_scalar", std::move(bound_args),
                                std::move(infos), ctx, expected_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonSerializeExpr(
    const ast::JsonSerializeExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type) {
  auto ret_res = ResolveJsonConstructorReturningType(
      expr.returning_type, LogicalType{TypeId::TEXT},
      /*allow_jsonb=*/false, "JSON_SERIALIZE", ctx);
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  const LogicalType in_hint = (expr.format == JsonFormatKind::JSON)
                                  ? LogicalType{TypeId::TEXT}
                                  : LogicalType{TypeId::JSONB};
  auto inner_res = BindExpr(*expr.expr, ctx, in_hint);
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  const Value fmt_val = Value::MakeInt4(static_cast<int32_t>(expr.format));
  const Value ret_code =
      Value::MakeInt4(EncodeReturningTypeCode(ret_res.value()));

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(3u);
  bound_args.push_back(std::move(inner_res.value()));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(fmt_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(ret_code));

  std::vector<BoundArgInfo> infos;
  infos.reserve(3u);
  infos.push_back(BuildBoundArgInfo(*expr.expr, *bound_args[0]));
  infos.push_back(MakeConstArgInfo(fmt_val));
  infos.push_back(MakeConstArgInfo(ret_code));

  return FinalizeInternalScalar("__sql_json_serialize", std::move(bound_args),
                                std::move(infos), ctx, expected_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonContextExpr(
    const ast::Expr& context_ast, JsonFormatKind context_format,
    std::string_view fn_label, const BindContext& ctx) {
  const LogicalType ctx_hint = (context_format == JsonFormatKind::JSON)
                                   ? LogicalType{TypeId::TEXT}
                                   : LogicalType{TypeId::JSONB};
  auto ctx_res = BindExpr(context_ast, ctx, ctx_hint);
  if (!ctx_res.ok()) {
    return ctx_res.status();
  }
  std::unique_ptr<BoundExpr> bound_ctx = std::move(ctx_res).value();
  const TypeId ctx_tid = bound_ctx->return_type.id;

  if (context_format == JsonFormatKind::JSON) {
    if (ctx_tid == TypeId::SQL_NULL) {
      PropagateParamType(bound_ctx.get(), LogicalType{TypeId::TEXT}, ctx.params,
                         /*allow_widen=*/false);
      bound_ctx = EnsureCast(std::move(bound_ctx), LogicalType{TypeId::TEXT});
    } else if (ctx_tid != TypeId::JSONB && ctx_tid != TypeId::TEXT &&
               ctx_tid != TypeId::BYTEA) {
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "cannot use type {} with FORMAT JSON in {}",
                            bound_ctx->return_type.Name(), fn_label);
    }
  } else {
    if (ctx_tid == TypeId::SQL_NULL) {
      PropagateParamType(bound_ctx.get(), LogicalType{TypeId::JSONB},
                         ctx.params, /*allow_widen=*/false);
      bound_ctx = EnsureCast(std::move(bound_ctx), LogicalType{TypeId::JSONB});
    } else if (ctx_tid == TypeId::TEXT && IsStringLiteral(context_ast)) {
      bound_ctx = EnsureCast(std::move(bound_ctx), LogicalType{TypeId::JSONB});
    } else if (ctx_tid != TypeId::JSONB) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "context item for {} must be jsonb (or specify FORMAT JSON), got {}",
          fn_label, bound_ctx->return_type.Name());
    }
  }

  return bound_ctx;
}

Result<std::vector<BoundJsonPassingArg>> BindJsonPassingArgs(
    const std::vector<ast::JsonPassingArg>& passing_ast,
    std::string_view fn_label, const BindContext& ctx) {
  std::vector<BoundJsonPassingArg> bound_passing;
  bound_passing.reserve(passing_ast.size());
  std::unordered_set<std::string_view> seen_names;
  seen_names.reserve(passing_ast.size());

  for (const auto& p : passing_ast) {
    if (!seen_names.insert(p.name).second) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "duplicate {} PASSING variable \"{}\"", fn_label,
                            p.name);
    }

    const LogicalType p_hint = (p.format == JsonFormatKind::JSON)
                                   ? LogicalType{TypeId::TEXT}
                                   : LogicalType{TypeId::INVALID};
    auto p_res = BindExpr(*p.expr, ctx, p_hint);
    if (!p_res.ok()) {
      return p_res.status();
    }
    std::unique_ptr<BoundExpr> bound_p = std::move(p_res).value();
    const TypeId ptid = bound_p->return_type.id;

    if (p.format == JsonFormatKind::JSON) {
      if (ptid != TypeId::JSONB && ptid != TypeId::TEXT &&
          ptid != TypeId::BYTEA && ptid != TypeId::SQL_NULL) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "cannot use type {} with FORMAT JSON in {} PASSING",
            bound_p->return_type.Name(), fn_label);
      }
    } else if (ptid == TypeId::JSONPATH) {
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "cannot pass type jsonpath in {} PASSING",
                            fn_label);
    }

    bound_passing.push_back(BoundJsonPassingArg{
        .name = p.name,
        .expr = std::move(bound_p),
        .format = p.format,
    });
  }

  return bound_passing;
}

Status ValidateJsonQueryEmptyBehavior(JsonBehaviorKind beh,
                                      const LogicalType& target_type) {
  if (beh == JsonBehaviorKind::EMPTY_ARRAY && target_type.id != TypeId::JSONB &&
      target_type.id != TypeId::TEXT && target_type.id != TypeId::BYTEA &&
      target_type.id != TypeId::ARRAY) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot return EMPTY ARRAY for RETURNING {}",
                          target_type.Name());
  }
  if (beh == JsonBehaviorKind::EMPTY_OBJECT &&
      target_type.id != TypeId::JSONB && target_type.id != TypeId::TEXT &&
      target_type.id != TypeId::BYTEA && target_type.id != TypeId::STRUCT) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot return EMPTY OBJECT for RETURNING {}",
                          target_type.Name());
  }
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> BindJsonDefaultExpr(
    const ast::JsonBehaviorClause& clause, const LogicalType& target_type,
    const BindContext& ctx) {
  if (clause.kind != JsonBehaviorKind::DEFAULT_EXPR ||
      clause.default_expr == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }
  auto d_res = BindExpr(*clause.default_expr, ctx, target_type);
  if (!d_res.ok()) {
    return d_res.status();
  }
  std::unique_ptr<BoundExpr> bound_def = std::move(d_res).value();
  if (bound_def->return_type.id == TypeId::SQL_NULL) {
    PropagateParamType(bound_def.get(), target_type, ctx.params,
                       /*allow_widen=*/false);
    return EnsureCast(std::move(bound_def), target_type);
  }
  return CoerceForAssignment(std::move(bound_def), *clause.default_expr,
                             target_type);
}

Result<std::unique_ptr<BoundExpr>> BindJsonQueryExpr(
    const ast::JsonQueryExpr& expr, const BindContext& ctx,
    const LogicalType& /*expected_type*/) {
  const std::string_view fn_label =
      (expr.op == JsonQueryOp::EXISTS)
          ? "JSON_EXISTS"
          : ((expr.op == JsonQueryOp::VALUE) ? "JSON_VALUE" : "JSON_QUERY");

  // 1. Bind `context_expr`.
  auto ctx_res = BindJsonContextExpr(*expr.context_expr, expr.context_format,
                                     fn_label, ctx);
  if (!ctx_res.ok()) {
    return ctx_res.status();
  }
  std::unique_ptr<BoundExpr> bound_ctx = std::move(ctx_res).value();

  // 2. Bind `path_expr` (PG 17-compatible superset: string literals validated
  //    at bind time, `$n` inferred as `JSONPATH` OID 4072, and `JSONPATH` /
  //    `TEXT` expressions accepted).
  auto path_res = BindExpr(*expr.path_expr, ctx, LogicalType{TypeId::JSONPATH});
  if (!path_res.ok()) {
    return path_res.status();
  }
  std::unique_ptr<BoundExpr> bound_path = std::move(path_res).value();
  const TypeId path_tid = bound_path->return_type.id;

  if (path_tid == TypeId::TEXT && IsStringLiteral(*expr.path_expr) &&
      bound_path->kind == BoundExprKind::CONSTANT) {
    const Value& lit = static_cast<const BoundConstantExpr&>(*bound_path).value;
    if (lit.IsNull()) {
      bound_path = std::make_unique<BoundConstantExpr>(
          Value::Null(LogicalType{TypeId::JSONPATH}));
    } else {
      auto canon = jsonpath::ParseAndCanonicalizeJsonPath(lit.GetText());
      if (!canon.ok()) {
        return canon.status();
      }
      bound_path = std::make_unique<BoundConstantExpr>(
          Value::MakeJsonpath(std::move(canon).value()));
    }
  } else if (path_tid == TypeId::SQL_NULL) {
    PropagateParamType(bound_path.get(), LogicalType{TypeId::JSONPATH},
                       ctx.params, /*allow_widen=*/false);
    bound_path =
        EnsureCast(std::move(bound_path), LogicalType{TypeId::JSONPATH});
  } else if (path_tid == TypeId::TEXT) {
    bound_path =
        EnsureCast(std::move(bound_path), LogicalType{TypeId::JSONPATH});
  } else if (path_tid != TypeId::JSONPATH) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "path expression for {} must be jsonpath or text, "
                          "got {}",
                          fn_label, bound_path->return_type.Name());
  }

  // 3. Bind `PASSING` arguments.
  auto passing_res = BindJsonPassingArgs(expr.passing, fn_label, ctx);
  if (!passing_res.ok()) {
    return passing_res.status();
  }
  std::vector<BoundJsonPassingArg> bound_passing =
      std::move(passing_res).value();

  // 4. Resolve `RETURNING` type, `WRAPPER`, `QUOTES`, and default behaviors.
  LogicalType return_type{TypeId::BOOLEAN};
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::UNSPEC;
  JsonBehaviorKind on_error = JsonBehaviorKind::FALSE_VAL;

  if (expr.op == JsonQueryOp::EXISTS) {
    return_type = LogicalType{TypeId::BOOLEAN};
    on_empty = JsonBehaviorKind::UNSPEC;
    on_error = (expr.on_error.kind == JsonBehaviorKind::UNSPEC)
                   ? JsonBehaviorKind::FALSE_VAL
                   : expr.on_error.kind;
  } else if (expr.op == JsonQueryOp::VALUE) {
    if (expr.returning_type.has_value()) {
      auto rt = Binder::ResolveTypeRef(*expr.returning_type, ctx.catalog);
      if (!rt.ok()) {
        return rt.status();
      }
      return_type = std::move(rt).value();
      if (return_type.id == TypeId::ARRAY || return_type.id == TypeId::STRUCT) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "cannot return non-scalar type {} from JSON_VALUE",
            return_type.Name());
      }
    } else {
      return_type = LogicalType{TypeId::TEXT};
    }
    on_empty = (expr.on_empty.kind == JsonBehaviorKind::UNSPEC)
                   ? JsonBehaviorKind::NULL_VAL
                   : expr.on_empty.kind;
    on_error = (expr.on_error.kind == JsonBehaviorKind::UNSPEC)
                   ? JsonBehaviorKind::NULL_VAL
                   : expr.on_error.kind;
  } else {
    // `JSON_QUERY`
    if (expr.returning_type.has_value()) {
      auto rt = Binder::ResolveTypeRef(*expr.returning_type, ctx.catalog);
      if (!rt.ok()) {
        return rt.status();
      }
      return_type = std::move(rt).value();
    } else {
      return_type = LogicalType{TypeId::JSONB};
    }

    wrapper = (expr.wrapper == JsonWrapperKind::UNSPEC) ? JsonWrapperKind::NONE
                                                        : expr.wrapper;
    quotes = (expr.quotes == JsonQuotesKind::UNSPEC) ? JsonQuotesKind::KEEP
                                                     : expr.quotes;

    if ((expr.quotes == JsonQuotesKind::KEEP ||
         expr.quotes == JsonQuotesKind::OMIT) &&
        return_type.id == TypeId::JSONB) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "cannot specify QUOTES behavior for RETURNING jsonb");
    }

    on_empty = (expr.on_empty.kind == JsonBehaviorKind::UNSPEC)
                   ? JsonBehaviorKind::NULL_VAL
                   : expr.on_empty.kind;
    on_error = (expr.on_error.kind == JsonBehaviorKind::UNSPEC)
                   ? JsonBehaviorKind::NULL_VAL
                   : expr.on_error.kind;

    if (Status st = ValidateJsonQueryEmptyBehavior(on_empty, return_type);
        !st.ok()) {
      return st;
    }
    if (Status st = ValidateJsonQueryEmptyBehavior(on_error, return_type);
        !st.ok()) {
      return st;
    }
  }

  // 5. Bind optional `DEFAULT <expr>` clauses and coerce to `return_type`.
  auto empty_def_res = BindJsonDefaultExpr(expr.on_empty, return_type, ctx);
  if (!empty_def_res.ok()) {
    return empty_def_res.status();
  }
  auto err_def_res = BindJsonDefaultExpr(expr.on_error, return_type, ctx);
  if (!err_def_res.ok()) {
    return err_def_res.status();
  }

  return std::make_unique<BoundJsonExpr>(
      expr.op, std::move(return_type), std::move(bound_ctx),
      expr.context_format, std::move(bound_path), std::move(bound_passing),
      wrapper, quotes, on_empty, std::move(empty_def_res).value(), on_error,
      std::move(err_def_res).value());
}

namespace {

// Validates `FORMAT JSON` input type for `JSON_ARRAYAGG` / `JSON_OBJECTAGG`.
Status ValidateJsonAggFormatArg(const LogicalType& t,
                                std::string_view fn_label) {
  if (t.id == TypeId::JSONB || t.id == TypeId::TEXT || t.id == TypeId::BYTEA ||
      t.id == TypeId::SQL_NULL) {
    return Status::Ok();
  }
  return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                        "cannot use type {} with FORMAT JSON in {}", t.Name(),
                        fn_label);
}

// Binds optional `FILTER (WHERE <bool_expr>)` for SQL/JSON aggregates in an
// inner-aggregate context so nested aggregates inside `FILTER` are rejected
// with `42803`.
Result<std::unique_ptr<BoundExpr>> BindJsonAggFilter(
    const ast::Expr* filter_ast, const BindContext& ctx) {
  if (filter_ast == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }
  BindContext filter_ctx = ctx;
  filter_ctx.inside_aggregate = true;
  filter_ctx.collected_aggs = nullptr;

  auto filter_res =
      BindExpr(*filter_ast, filter_ctx, LogicalType{TypeId::BOOLEAN});
  if (!filter_res.ok()) {
    return filter_res.status();
  }
  std::unique_ptr<BoundExpr> bound_filter = std::move(filter_res).value();
  if (bound_filter->return_type.id != TypeId::BOOLEAN &&
      bound_filter->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "argument of FILTER must be type boolean");
  }
  return EnsureCast(std::move(bound_filter), LogicalType{TypeId::BOOLEAN});
}

}  // namespace

Result<std::unique_ptr<BoundExpr>> BindJsonArrayAggExpr(
    const ast::JsonArrayAggExpr& expr, const BindContext& ctx,
    const LogicalType& /*expected_type*/) {
  if (!ctx.allow_aggregates) {
    return Status::Error(SqlState::GROUPING_ERROR,
                         "aggregate functions are not allowed in this clause");
  }
  if (ctx.inside_aggregate) {
    return Status::Error(SqlState::GROUPING_ERROR,
                         "aggregate function calls cannot be nested");
  }

  auto ret_res = ResolveJsonConstructorReturningType(
      expr.returning_type, LogicalType{TypeId::JSONB},
      /*allow_jsonb=*/true, "JSON_ARRAYAGG", ctx);
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  const AggregateFunction* agg_fn =
      FunctionRegistry::Instance().LookupAggregate("__sql_json_arrayagg");
  if (agg_fn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: built-in __sql_json_arrayagg not registered");
  }

  BindContext inner_ctx = ctx;
  inner_ctx.inside_aggregate = true;
  inner_ctx.collected_aggs = nullptr;

  const LogicalType val_hint = (expr.arg_format == JsonFormatKind::JSON)
                                   ? LogicalType{TypeId::TEXT}
                                   : LogicalType{TypeId::INVALID};
  auto val_res = BindExpr(*expr.arg_expr, inner_ctx, val_hint);
  if (!val_res.ok()) {
    return val_res.status();
  }
  std::unique_ptr<BoundExpr> bound_val = std::move(val_res).value();
  if (expr.arg_format == JsonFormatKind::JSON) {
    if (Status st =
            ValidateJsonAggFormatArg(bound_val->return_type, "JSON_ARRAYAGG");
        !st.ok()) {
      return st;
    }
  }
  if (bound_val->return_type.id == TypeId::SQL_NULL &&
      !ContainsUnresolvedParam(*bound_val)) {
    bound_val = EnsureCast(std::move(bound_val), LogicalType{TypeId::TEXT});
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.push_back(std::move(bound_val));

  auto filter_res = BindJsonAggFilter(expr.agg_filter.get(), ctx);
  if (!filter_res.ok()) {
    return filter_res.status();
  }

  auto order_res =
      BindAggOrderBy(expr.agg_order, bound_args, /*is_distinct=*/false, ctx);
  if (!order_res.ok()) {
    return order_res.status();
  }

  uint32_t agg_flags = 0u;
  if (expr.absent_on_null) {
    agg_flags |= kAggFlagJsonAbsentOnNull;
  }
  if (expr.arg_format == JsonFormatKind::JSON) {
    agg_flags |= kAggFlagJsonValFormatJson;
  }

  auto agg_expr = std::make_unique<BoundAggExpr>(
      agg_fn, std::move(ret_res).value(), std::move(bound_args),
      /*is_distinct=*/false, /*is_star=*/false, std::move(filter_res).value(),
      std::move(order_res).value(), agg_flags);
  RecordUniqueAggregate(*agg_expr, ctx.collected_aggs);
  return agg_expr;
}

Result<std::unique_ptr<BoundExpr>> BindJsonObjectAggExpr(
    const ast::JsonObjectAggExpr& expr, const BindContext& ctx,
    const LogicalType& /*expected_type*/) {
  if (!ctx.allow_aggregates) {
    return Status::Error(SqlState::GROUPING_ERROR,
                         "aggregate functions are not allowed in this clause");
  }
  if (ctx.inside_aggregate) {
    return Status::Error(SqlState::GROUPING_ERROR,
                         "aggregate function calls cannot be nested");
  }

  auto ret_res = ResolveJsonConstructorReturningType(
      expr.returning_type, LogicalType{TypeId::JSONB},
      /*allow_jsonb=*/true, "JSON_OBJECTAGG", ctx);
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  const AggregateFunction* agg_fn =
      FunctionRegistry::Instance().LookupAggregate("__sql_json_objectagg");
  if (agg_fn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Binder: built-in __sql_json_objectagg not registered");
  }

  BindContext inner_ctx = ctx;
  inner_ctx.inside_aggregate = true;
  inner_ctx.collected_aggs = nullptr;

  auto key_res = BindExpr(*expr.key_expr, inner_ctx, LogicalType{TypeId::TEXT});
  if (!key_res.ok()) {
    return key_res.status();
  }
  std::unique_ptr<BoundExpr> bound_key = std::move(key_res).value();
  if (bound_key->return_type.id == TypeId::SQL_NULL &&
      !ContainsUnresolvedParam(*bound_key)) {
    bound_key = EnsureCast(std::move(bound_key), LogicalType{TypeId::TEXT});
  }

  const LogicalType val_hint = (expr.val_format == JsonFormatKind::JSON)
                                   ? LogicalType{TypeId::TEXT}
                                   : LogicalType{TypeId::INVALID};
  auto val_res = BindExpr(*expr.val_expr, inner_ctx, val_hint);
  if (!val_res.ok()) {
    return val_res.status();
  }
  std::unique_ptr<BoundExpr> bound_val = std::move(val_res).value();
  if (expr.val_format == JsonFormatKind::JSON) {
    if (Status st =
            ValidateJsonAggFormatArg(bound_val->return_type, "JSON_OBJECTAGG");
        !st.ok()) {
      return st;
    }
  }
  if (bound_val->return_type.id == TypeId::SQL_NULL &&
      !ContainsUnresolvedParam(*bound_val)) {
    bound_val = EnsureCast(std::move(bound_val), LogicalType{TypeId::TEXT});
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(2u);
  bound_args.push_back(std::move(bound_key));
  bound_args.push_back(std::move(bound_val));

  auto filter_res = BindJsonAggFilter(expr.agg_filter.get(), ctx);
  if (!filter_res.ok()) {
    return filter_res.status();
  }

  auto order_res =
      BindAggOrderBy(expr.agg_order, bound_args, /*is_distinct=*/false, ctx);
  if (!order_res.ok()) {
    return order_res.status();
  }

  uint32_t agg_flags = 0u;
  if (expr.absent_on_null) {
    agg_flags |= kAggFlagJsonAbsentOnNull;
  }
  if (expr.unique_keys) {
    agg_flags |= kAggFlagJsonUniqueKeys;
  }
  if (expr.val_format == JsonFormatKind::JSON) {
    agg_flags |= kAggFlagJsonValFormatJson;
  }

  auto agg_expr = std::make_unique<BoundAggExpr>(
      agg_fn, std::move(ret_res).value(), std::move(bound_args),
      /*is_distinct=*/false, /*is_star=*/false, std::move(filter_res).value(),
      std::move(order_res).value(), agg_flags);
  RecordUniqueAggregate(*agg_expr, ctx.collected_aggs);
  return agg_expr;
}

}  // namespace rocksql::binder_detail
