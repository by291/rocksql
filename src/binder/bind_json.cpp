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

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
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

  if (Status st = ApplyBoundArgActions(&bound_args,
                                       resolved.value().arg_actions, ctx.params);
      !st.ok()) {
    return st;
  }

  return std::make_unique<BoundScalarFuncExpr>(
      fn, resolved.value().return_type, std::move(bound_args));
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
  auto inner_res = BindExpr(*expr.expr, ctx, LogicalType{TypeId::TEXT});
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  const Value fmt_val = Value::MakeInt4(static_cast<int32_t>(expr.format));
  const Value uniq_val = Value::MakeBool(expr.unique_keys);

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(3u);
  bound_args.push_back(std::move(inner_res.value()));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(fmt_val));
  bound_args.push_back(std::make_unique<BoundConstantExpr>(uniq_val));

  std::vector<BoundArgInfo> infos;
  infos.reserve(3u);
  infos.push_back(BuildBoundArgInfo(*expr.expr, *bound_args[0]));
  infos.push_back(MakeConstArgInfo(fmt_val));
  infos.push_back(MakeConstArgInfo(uniq_val));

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

}  // namespace rocksql::binder_detail
