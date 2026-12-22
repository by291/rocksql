// =============================================================================
// function/builtins/sql_json.cpp — Standard SQL/JSON Constructor Builtins
// =============================================================================
//
// Self-contained internal scalar functions backing PostgreSQL 17/18 SQL/JSON
// constructor expressions lowered by `src/binder/bind_json.cpp`:
//   - `__sql_json_object`    (`JSON_OBJECT(...)`)
//   - `__sql_json_array`     (`JSON_ARRAY(...)`)
//   - `__sql_json_parse`     (`JSON(...)`)
//   - `__sql_json_scalar`    (`JSON_SCALAR(...)`)
//   - `__sql_json_serialize` (`JSON_SERIALIZE(...)`)
//
// All 5 functions are `is_internal = true` so user SQL cannot invoke them
// directly by internal name, and delegate format validation, UTF-8 checking,
// duplicate-key enforcement (`22030`), and `RETURNING` conversion to Tier-2
// `sql_json::*` helpers in `src/common/types/sql_json_convert.hpp`.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

// Encoded `RETURNING` target kind passed as a constant `INT4` flag argument.
constexpr int32_t kSqlJsonRetJsonb = 0;
constexpr int32_t kSqlJsonRetText = 1;
constexpr int32_t kSqlJsonRetBytea = 2;

Result<LogicalType> DecodeReturningType(int32_t code) {
  switch (code) {
    case kSqlJsonRetJsonb:
      return LogicalType{TypeId::JSONB};
    case kSqlJsonRetText:
      return LogicalType{TypeId::TEXT};
    case kSqlJsonRetBytea:
      return LogicalType{TypeId::BYTEA};
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SQL/JSON builtin received invalid returning code");
  }
}

Status ValidateFormatJsonArgType(const LogicalType& t,
                                 std::string_view context) {
  if (t.id == TypeId::TEXT || t.id == TypeId::BYTEA || t.id == TypeId::JSONB ||
      t.id == TypeId::SQL_NULL) {
    return Status::Ok();
  }
  return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                        "cannot use type {} with FORMAT JSON in {}", t.Name(),
                        context);
}

// -----------------------------------------------------------------------------
// `__sql_json_object(absent_on_null, unique_keys, ret_code, [k, v, fmt]...)`
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonObject(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 3u || ((input.args.size() - 3u) % 3u) != 0u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_object expects 3 + 3*N arguments");
  }
  if (!input.args[2].const_value.has_value() ||
      input.args[2].const_value->Type().id != TypeId::INT4) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_object missing constant returning code");
  }

  auto ret_res = DecodeReturningType(input.args[2].const_value->GetInt4());
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  std::vector<BoundArgAction> actions(input.args.size(),
                                      BoundArgAction::Keep());
  for (size_t i = 3u; i < input.args.size(); i += 3u) {
    const LogicalType& key_t = input.args[i].type;
    if (key_t.id != TypeId::TEXT && key_t.id != TypeId::SQL_NULL) {
      actions[i] = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                                    /*allow_widen=*/false);
    }

    const int32_t fmt_code =
        (input.args[i + 2u].const_value.has_value() &&
         input.args[i + 2u].const_value->Type().id == TypeId::INT4)
            ? input.args[i + 2u].const_value->GetInt4()
            : 0;
    if (fmt_code == static_cast<int32_t>(JsonFormatKind::JSON)) {
      Status st =
          ValidateFormatJsonArgType(input.args[i + 1u].type, "JSON_OBJECT");
      if (!st.ok()) {
        return st;
      }
    }
  }

  return FunctionBindResult{
      .return_type = std::move(ret_res).value(),
      .arg_actions = std::move(actions),
  };
}

Status EvalSqlJsonObjectRow(const LogicalType& return_type,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* ctx) {
  const bool absent_on_null = arg_vecs[0].GetBool(in_idx);
  const bool unique_keys = arg_vecs[1].GetBool(in_idx);
  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();

  const size_t pair_count = (arg_vecs.size() - 3u) / 3u;
  std::vector<std::pair<std::string, std::string>> owned_entries;
  owned_entries.reserve(pair_count);

  for (size_t p = 0; p < pair_count; ++p) {
    const size_t key_idx = 3u + p * 3u;
    const size_t val_idx = key_idx + 1u;
    const size_t fmt_idx = key_idx + 2u;

    if (arg_vecs[key_idx].IsNull(in_idx)) {
      return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                           "null value not allowed for object key");
    }

    std::string key(arg_vecs[key_idx].GetText(in_idx));

    if (arg_vecs[val_idx].IsNull(in_idx)) {
      if (absent_on_null) {
        continue;
      }
      auto null_bin = jsonb::ValueToJsonbBinary(Value::Null(), tz);
      if (!null_bin.ok()) {
        return null_bin.status();
      }
      owned_entries.emplace_back(std::move(key), std::move(null_bin).value());
      continue;
    }

    const auto fmt =
        static_cast<JsonFormatKind>(arg_vecs[fmt_idx].GetInt4(in_idx));
    auto bin_res = sql_json::CoerceJsonInputToBinary(
        arg_vecs[val_idx].GetValue(in_idx), fmt,
        /*check_unique_keys=*/false, /*is_context_item=*/false, tz);
    if (!bin_res.ok()) {
      return bin_res.status();
    }
    owned_entries.emplace_back(std::move(key), std::move(bin_res).value());
  }

  std::vector<std::pair<std::string_view, std::string_view>> entry_views;
  entry_views.reserve(owned_entries.size());
  for (const auto& [k, v] : owned_entries) {
    entry_views.emplace_back(k, v);
  }

  auto obj_res = jsonb::BuildBinaryJsonbObject(entry_views, unique_keys);
  if (!obj_res.ok()) {
    return obj_res.status();
  }

  auto out_res =
      sql_json::ConvertBinaryJsonbToReturning(obj_res.value(), return_type);
  if (!out_res.ok()) {
    return out_res.status();
  }

  dst->SetValue(out_idx, out_res.value());
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// `__sql_json_array(absent_on_null, ret_code, [v, fmt]...)`
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonArray(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() < 2u || ((input.args.size() - 2u) % 2u) != 0u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_array expects 2 + 2*N arguments");
  }
  if (!input.args[1].const_value.has_value() ||
      input.args[1].const_value->Type().id != TypeId::INT4) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_array missing constant returning code");
  }

  auto ret_res = DecodeReturningType(input.args[1].const_value->GetInt4());
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  for (size_t i = 2u; i < input.args.size(); i += 2u) {
    const int32_t fmt_code =
        (input.args[i + 1u].const_value.has_value() &&
         input.args[i + 1u].const_value->Type().id == TypeId::INT4)
            ? input.args[i + 1u].const_value->GetInt4()
            : 0;
    if (fmt_code == static_cast<int32_t>(JsonFormatKind::JSON)) {
      Status st = ValidateFormatJsonArgType(input.args[i].type, "JSON_ARRAY");
      if (!st.ok()) {
        return st;
      }
    }
  }

  return FunctionBindResult{
      .return_type = std::move(ret_res).value(),
      .arg_actions = std::vector<BoundArgAction>(input.args.size(),
                                                 BoundArgAction::Keep()),
  };
}

Status EvalSqlJsonArrayRow(const LogicalType& return_type,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* ctx) {
  const bool absent_on_null = arg_vecs[0].GetBool(in_idx);
  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();

  const size_t elem_count = (arg_vecs.size() - 2u) / 2u;
  std::vector<std::string> owned_elems;
  owned_elems.reserve(elem_count);

  for (size_t e = 0; e < elem_count; ++e) {
    const size_t val_idx = 2u + e * 2u;
    const size_t fmt_idx = val_idx + 1u;

    if (arg_vecs[val_idx].IsNull(in_idx)) {
      if (absent_on_null) {
        continue;
      }
      auto null_bin = jsonb::ValueToJsonbBinary(Value::Null(), tz);
      if (!null_bin.ok()) {
        return null_bin.status();
      }
      owned_elems.push_back(std::move(null_bin).value());
      continue;
    }

    const auto fmt =
        static_cast<JsonFormatKind>(arg_vecs[fmt_idx].GetInt4(in_idx));
    auto bin_res = sql_json::CoerceJsonInputToBinary(
        arg_vecs[val_idx].GetValue(in_idx), fmt,
        /*check_unique_keys=*/false, /*is_context_item=*/false, tz);
    if (!bin_res.ok()) {
      return bin_res.status();
    }
    owned_elems.push_back(std::move(bin_res).value());
  }

  std::vector<std::string_view> elem_views;
  elem_views.reserve(owned_elems.size());
  for (const auto& s : owned_elems) {
    elem_views.emplace_back(s);
  }

  auto arr_res = jsonb::BuildBinaryJsonbArray(elem_views);
  if (!arr_res.ok()) {
    return arr_res.status();
  }

  auto out_res =
      sql_json::ConvertBinaryJsonbToReturning(arr_res.value(), return_type);
  if (!out_res.ok()) {
    return out_res.status();
  }

  dst->SetValue(out_idx, out_res.value());
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// `__sql_json_parse(expr, format_code, unique_keys)` -> `JSONB`
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonParse(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() != 4u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_parse expects 4 arguments");
  }
  if (!input.args[3].const_value.has_value() ||
      input.args[3].const_value->Type().id != TypeId::INT4) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_parse missing constant returning code");
  }
  auto ret_res = DecodeReturningType(input.args[3].const_value->GetInt4());
  if (!ret_res.ok()) {
    return ret_res.status();
  }

  const LogicalType& expr_t = input.args[0].type;
  BoundArgAction expr_act = BoundArgAction::Keep();
  if (expr_t.id == TypeId::SQL_NULL) {
    expr_act = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                                /*allow_widen=*/false);
  } else if (expr_t.id != TypeId::TEXT && expr_t.id != TypeId::BYTEA &&
             expr_t.id != TypeId::JSONB) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot use type {} in JSON()", expr_t.Name());
  }

  return FunctionBindResult{
      .return_type = std::move(ret_res).value(),
      .arg_actions = {std::move(expr_act), BoundArgAction::Keep(),
                      BoundArgAction::Keep(), BoundArgAction::Keep()},
  };
}

Status EvalSqlJsonParseRow(const LogicalType& return_type,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const auto fmt = static_cast<JsonFormatKind>(arg_vecs[1].GetInt4(in_idx));
  const bool unique_keys = arg_vecs[2].GetBool(in_idx);
  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();

  auto bin_res = sql_json::CoerceJsonInputToBinary(
      arg_vecs[0].GetValue(in_idx), fmt, unique_keys,
      /*is_context_item=*/true, tz);
  if (!bin_res.ok()) {
    return bin_res.status();
  }

  auto out_res =
      sql_json::ConvertBinaryJsonbToReturning(bin_res.value(), return_type);
  if (!out_res.ok()) {
    return out_res.status();
  }
  dst->SetValue(out_idx, out_res.value());
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// `__sql_json_scalar(expr)` -> `JSONB`
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonScalar(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_scalar expects 1 argument");
  }
  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {BoundArgAction::Keep()},
  };
}

Status EvalSqlJsonScalarRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
  auto bin_res = jsonb::ValueToJsonbBinary(arg_vecs[0].GetValue(in_idx), tz);
  if (!bin_res.ok()) {
    return bin_res.status();
  }
  dst->SetJsonb(out_idx, bin_res.value());
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// `__sql_json_serialize(expr, format_code, ret_code)` -> `TEXT` | `BYTEA`
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonSerialize(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 3u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_serialize expects 3 arguments");
  }
  if (!input.args[2].const_value.has_value() ||
      input.args[2].const_value->Type().id != TypeId::INT4) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "__sql_json_serialize missing constant returning code");
  }

  auto ret_res = DecodeReturningType(input.args[2].const_value->GetInt4());
  if (!ret_res.ok()) {
    return ret_res.status();
  }
  if (ret_res.value().id != TypeId::TEXT &&
      ret_res.value().id != TypeId::BYTEA) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "JSON_SERIALIZE RETURNING type must be text or bytea, "
        "got {}",
        ret_res.value().Name());
  }

  const LogicalType& expr_t = input.args[0].type;
  BoundArgAction expr_act = BoundArgAction::Keep();
  if (expr_t.id == TypeId::SQL_NULL) {
    expr_act = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                                /*allow_widen=*/false);
  } else if (expr_t.id != TypeId::JSONB && expr_t.id != TypeId::TEXT &&
             expr_t.id != TypeId::BYTEA) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot serialize value of type {} in JSON_SERIALIZE",
                          expr_t.Name());
  }

  return FunctionBindResult{
      .return_type = std::move(ret_res).value(),
      .arg_actions = {std::move(expr_act), BoundArgAction::Keep(),
                      BoundArgAction::Keep()},
  };
}

Status EvalSqlJsonSerializeRow(const LogicalType& return_type,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const auto fmt = static_cast<JsonFormatKind>(arg_vecs[1].GetInt4(in_idx));
  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();

  auto bin_res = sql_json::CoerceJsonInputToBinary(
      arg_vecs[0].GetValue(in_idx), fmt,
      /*check_unique_keys=*/false, /*is_context_item=*/true, tz);
  if (!bin_res.ok()) {
    return bin_res.status();
  }

  auto out_res =
      sql_json::ConvertBinaryJsonbToReturning(bin_res.value(), return_type);
  if (!out_res.ok()) {
    return out_res.status();
  }

  dst->SetValue(out_idx, out_res.value());
  return Status::Ok();
}

}  // namespace

void RegisterSqlJsonBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "__sql_json_object",
      .explain_name = "json_object",
      .aliases = {},
      .min_args = 3,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonObject,
      .eval = &RunScalarRowLoop<&EvalSqlJsonObjectRow>,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__sql_json_array",
      .explain_name = "json_array",
      .aliases = {},
      .min_args = 2,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonArray,
      .eval = &RunScalarRowLoop<&EvalSqlJsonArrayRow>,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__sql_json_parse",
      .explain_name = "json",
      .aliases = {},
      .min_args = 4,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonParse,
      .eval = &RunScalarRowLoop<&EvalSqlJsonParseRow>,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__sql_json_scalar",
      .explain_name = "json_scalar",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonScalar,
      .eval = &RunScalarRowLoop<&EvalSqlJsonScalarRow>,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__sql_json_serialize",
      .explain_name = "json_serialize",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonSerialize,
      .eval = &RunScalarRowLoop<&EvalSqlJsonSerializeRow>,
      .is_internal = true,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
