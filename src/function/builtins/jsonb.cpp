// =============================================================================
// function/builtins/jsonb.cpp — Built-In PostgreSQL JSONB Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL JSONB scalar functions (`jsonb_typeof`, `jsonb_array_length`,
// `jsonb_build_object`, `jsonb_build_array`, `to_jsonb`, `jsonb_pretty`,
// `jsonb_extract_path`, `jsonb_extract_path_text`, `jsonb_set`,
// `jsonb_strip_nulls`).
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/jsonb_utils.hpp"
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

// -----------------------------------------------------------------------------
// Argument Hints & Signature Resolvers
// -----------------------------------------------------------------------------

// Hints `JSONB` for arg 0 and `TEXT` for path segments `1..N-1`.
LogicalType HintJsonbExtractPath(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::JSONB}
                        : LogicalType{TypeId::TEXT};
}

// Hints `(JSONB, TEXT[], JSONB, BOOLEAN)` for `jsonb_set`.
LogicalType HintJsonbSet(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0 || arg_idx == 2) {
    return LogicalType{TypeId::JSONB};
  }
  if (arg_idx == 1) {
    return LogicalType::Array(LogicalType{TypeId::TEXT});
  }
  if (arg_idx == 3) {
    return LogicalType{TypeId::BOOLEAN};
  }
  return LogicalType{TypeId::INVALID};
}

// Validates an argument expected to be `JSONB` (allowing bare string literals
// and untyped `SQL_NULL` to coerce implicitly to `JSONB`).
Result<BoundArgAction> CheckJsonbArg(std::string_view func_name,
                                     const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::JSONB) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL ||
      (arg.type.id == TypeId::TEXT && arg.is_string_literal)) {
    return BoundArgAction::Cast(LogicalType{TypeId::JSONB});
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

template <TypeId ReturnTypeId>
Result<FunctionBindResult> ResolveUnaryJsonb(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto arg_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{ReturnTypeId},
      .arg_actions = {std::move(arg_res.value())},
  };
}

Result<FunctionBindResult> ResolveToJsonb(const ScalarFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function to_jsonb expects 1 argument, got {}",
                          input.args.size());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
  };
}

Result<FunctionBindResult> ResolveJsonbBuildArray(
    const ScalarFunction& /*self*/, const FunctionBindInput& /*input*/) {
  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
  };
}

Result<FunctionBindResult> ResolveJsonbBuildObject(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if ((input.args.size() % 2) != 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "argument list must have even number of elements");
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
  };
}

template <TypeId ReturnTypeId>
Result<FunctionBindResult> ResolveJsonbExtractPath(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects at least 1 argument",
                          input.func_name);
  }

  auto target_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!target_res.ok()) {
    return target_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(target_res.value()));

  for (size_t i = 1; i < input.args.size(); ++i) {
    auto seg_res = CheckTextArg(input.func_name, input.args[i]);
    if (!seg_res.ok()) {
      return seg_res.status();
    }
    actions.push_back(std::move(seg_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{ReturnTypeId},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveJsonbSet(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() < 3 || input.args.size() > 4) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_set expects 3 or 4 arguments, got {}",
                          input.args.size());
  }

  auto target_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!target_res.ok()) {
    return target_res.status();
  }

  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
  const LogicalType& path_t = input.args[1].type;
  BoundArgAction path_action = BoundArgAction::Keep();

  if (path_t.id == TypeId::SQL_NULL) {
    path_action = BoundArgAction::CastAndPropagate(text_arr_t,
                                                   /*allow_widen=*/false);
  } else if (path_t.id == TypeId::ARRAY) {
    const LogicalType& elem_t = path_t.ArrayElemType();
    if (elem_t.id != TypeId::TEXT && elem_t.id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function jsonb_set(jsonb, {}, jsonb) does not exist", path_t.Name());
    }
    path_action = BoundArgAction::Cast(text_arr_t);
  } else if (path_t.id != TypeId::TEXT) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_set(jsonb, {}, jsonb) does not exist",
                          path_t.Name());
  }

  auto new_val_res = CheckJsonbArg(input.func_name, input.args[2]);
  if (!new_val_res.ok()) {
    return new_val_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(target_res.value()));
  actions.push_back(std::move(path_action));
  actions.push_back(std::move(new_val_res.value()));

  if (input.args.size() == 4) {
    auto create_res = CheckBoolArg(input.func_name, input.args[3]);
    if (!create_res.ok()) {
      return create_res.status();
    }
    actions.push_back(std::move(create_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = std::move(actions),
  };
}

// -----------------------------------------------------------------------------
// Vectorized Row Evaluators
// -----------------------------------------------------------------------------

// Parses a PostgreSQL text-array literal into path segments for `jsonb_set`,
// rejecting malformed (unbraced) array strings with `22P02` and any NULL path
// element with SQLSTATE `22004`.
Status ParseStrictJsonbPathArray(std::string_view raw_arr,
                                 std::vector<std::string>* out_path) {
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(raw_arr, &elems, &braced);
  if (!braced) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "malformed array literal: \"" + std::string(raw_arr) + "\"");
  }

  out_path->clear();
  out_path->reserve(elems.size());

  for (size_t i = 0; i < elems.size(); ++i) {
    if (!elems[i].has_value()) {
      return Status::Errorf(SqlState::NULL_VALUE_NOT_ALLOWED,
                            "path element at position {} is null", i + 1);
    }
    out_path->push_back(std::move(*elems[i]));
  }

  return Status::Ok();
}

Status EvalJsonbTypeOfRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, jsonb::BinaryTypeOf(arg_vecs[0].GetJsonb(in_idx)));
  return Status::Ok();
}

Status EvalJsonbArrayLengthRow(const LogicalType& /*return_type*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto len_res = jsonb::BinaryArrayLength(arg_vecs[0].GetJsonb(in_idx));
  if (!len_res.ok()) {
    return len_res.status();
  }

  dst->SetInt4(out_idx, len_res.value());
  return Status::Ok();
}

Status EvalJsonbPrettyRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx,
               jsonb::FormatBinaryPretty(arg_vecs[0].GetJsonb(in_idx)));
  return Status::Ok();
}

Status EvalJsonbStripNullsRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto node_res = jsonb::DecodeBinaryToNode(arg_vecs[0].GetJsonb(in_idx));
  if (!node_res.ok()) {
    return node_res.status();
  }

  const jsonb::JsonbNode stripped = jsonb::JsonbStripNulls(node_res.value());
  dst->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(stripped));
  return Status::Ok();
}

Status EvalToJsonbRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  // PostgreSQL `to_jsonb` is STRICT: SQL NULL input produces SQL NULL output,
  // unlike `jsonb_build_array(NULL)` which embeds JSON `null`.
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
  const Value val = arg_vecs[0].GetValue(in_idx);
  auto node_res = jsonb::ValueToJsonbNode(val, tz);
  if (!node_res.ok()) {
    return node_res.status();
  }

  dst->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(node_res.value()));
  return Status::Ok();
}

Status EvalJsonbBuildArrayRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* ctx) {
  std::vector<jsonb::JsonbNode> elems;
  elems.reserve(arg_vecs.size());
  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      elems.push_back(jsonb::JsonbNode::MakeNull());
      continue;
    }

    auto node_res = jsonb::ValueToJsonbNode(vec.GetValue(in_idx), tz);
    if (!node_res.ok()) {
      return node_res.status();
    }
    elems.push_back(std::move(node_res).value());
  }

  const jsonb::JsonbNode arr = jsonb::JsonbNode::MakeArray(std::move(elems));
  dst->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(arr));
  return Status::Ok();
}

Status EvalJsonbBuildObjectRow(const LogicalType& /*return_type*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* ctx) {
  std::vector<jsonb::JsonbNode::ObjectEntry> entries;
  entries.reserve(arg_vecs.size() / 2);

  for (size_t i = 0; i + 1 < arg_vecs.size(); i += 2) {
    if (arg_vecs[i].IsNull(in_idx)) {
      return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                           "key name must not be null");
    }

    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    std::string key = arg_vecs[i].GetValue(in_idx).ToPgText(tz);
    if (key.find('\0') != std::string::npos) {
      return Status::Error(
          SqlState::UNTRANSLATABLE_CHARACTER,
          "unsupported Unicode escape sequence: \\u0000 cannot be converted "
          "to text");
    }

    jsonb::JsonbNode val_node;
    if (arg_vecs[i + 1].IsNull(in_idx)) {
      val_node = jsonb::JsonbNode::MakeNull();
    } else {
      auto node_res =
          jsonb::ValueToJsonbNode(arg_vecs[i + 1].GetValue(in_idx), tz);
      if (!node_res.ok()) {
        return node_res.status();
      }
      val_node = std::move(node_res).value();
    }

    entries.emplace_back(std::move(key), std::move(val_node));
  }

  const jsonb::JsonbNode obj = jsonb::JsonbNode::MakeObject(std::move(entries));
  dst->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(obj));
  return Status::Ok();
}

template <bool AsText>
Status EvalJsonbExtractPathRow(const LogicalType& /*return_type*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* /*ctx*/) {
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  std::vector<std::string> path;
  path.reserve(arg_vecs.size() - 1);
  for (size_t i = 1; i < arg_vecs.size(); ++i) {
    path.emplace_back(arg_vecs[i].GetText(in_idx));
  }

  const auto found =
      jsonb::BinaryExtractPath(arg_vecs[0].GetJsonb(in_idx), path);
  if (!found.has_value()) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if constexpr (AsText) {
    auto text_opt = jsonb::BinaryToText(*found);
    if (!text_opt.has_value()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetText(out_idx, *text_opt);
    }
  } else {
    dst->SetJsonb(out_idx, *found);
  }

  return Status::Ok();
}

Status EvalJsonbSetRow(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  // PostgreSQL `jsonb_set` is STRICT across all supplied arguments.
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  auto target_res = jsonb::DecodeBinaryToNode(arg_vecs[0].GetJsonb(in_idx));
  if (!target_res.ok()) {
    return target_res.status();
  }

  std::vector<std::string> path;
  if (arg_vecs[1].type().id == TypeId::ARRAY) {
    const Value arr_val = arg_vecs[1].GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    path.reserve(elems.size());
    for (size_t i = 0; i < elems.size(); ++i) {
      if (elems[i].IsNull()) {
        return Status::Errorf(SqlState::NULL_VALUE_NOT_ALLOWED,
                              "path element at position {} is null", i + 1);
      }
      path.emplace_back(elems[i].GetText());
    }
  } else {
    Status path_st =
        ParseStrictJsonbPathArray(arg_vecs[1].GetText(in_idx), &path);
    if (!path_st.ok()) {
      return path_st;
    }
  }

  auto new_val_res = jsonb::DecodeBinaryToNode(arg_vecs[2].GetJsonb(in_idx));
  if (!new_val_res.ok()) {
    return new_val_res.status();
  }

  const bool create_if_missing =
      (arg_vecs.size() >= 4) ? arg_vecs[3].GetBool(in_idx) : true;

  const jsonb::JsonbNode updated = jsonb::JsonbSet(
      target_res.value(), path, new_val_res.value(), create_if_missing);
  dst->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(updated));
  return Status::Ok();
}

}  // namespace

void RegisterJsonbBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_typeof",
      .explain_name = "jsonb_typeof",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbArg0,
      .resolve = &ResolveUnaryJsonb<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalJsonbTypeOfRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_array_length",
      .explain_name = "jsonb_array_length",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbArg0,
      .resolve = &ResolveUnaryJsonb<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalJsonbArrayLengthRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_build_object",
      .explain_name = "jsonb_build_object",
      .aliases = {},
      .min_args = 0,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveJsonbBuildObject,
      .eval = &RunScalarRowLoop<&EvalJsonbBuildObjectRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_build_array",
      .explain_name = "jsonb_build_array",
      .aliases = {},
      .min_args = 0,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveJsonbBuildArray,
      .eval = &RunScalarRowLoop<&EvalJsonbBuildArrayRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "to_jsonb",
      .explain_name = "to_jsonb",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveToJsonb,
      .eval = &RunScalarRowLoop<&EvalToJsonbRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_pretty",
      .explain_name = "jsonb_pretty",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbArg0,
      .resolve = &ResolveUnaryJsonb<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalJsonbPrettyRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_extract_path",
      .explain_name = "jsonb_extract_path",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbExtractPath,
      .resolve = &ResolveJsonbExtractPath<TypeId::JSONB>,
      .eval = &RunScalarRowLoop<&EvalJsonbExtractPathRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_extract_path_text",
      .explain_name = "jsonb_extract_path_text",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbExtractPath,
      .resolve = &ResolveJsonbExtractPath<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalJsonbExtractPathRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_set",
      .explain_name = "jsonb_set",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbSet,
      .resolve = &ResolveJsonbSet,
      .eval = &RunScalarRowLoop<&EvalJsonbSetRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_strip_nulls",
      .explain_name = "jsonb_strip_nulls",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbArg0,
      .resolve = &ResolveUnaryJsonb<TypeId::JSONB>,
      .eval = &RunScalarRowLoop<&EvalJsonbStripNullsRow>,
  });
}

}  // namespace rocksql::function_detail
