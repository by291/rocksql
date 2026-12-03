// =============================================================================
// function/jsonb_functions.cpp — Built-In PostgreSQL JSONB Scalar Functions
// =============================================================================
//
// Co-locates binding, metadata, and vectorized execution for PostgreSQL JSONB
// built-in scalar functions:
//   - `jsonb_typeof(jsonb) -> TEXT`
//   - `jsonb_array_length(jsonb) -> INT4`
//   - `jsonb_build_object([k1, v1, ...]) -> JSONB`
//   - `jsonb_build_array([e1, ...]) -> JSONB`
//   - `to_jsonb(any) -> JSONB`
//   - `jsonb_pretty(jsonb) -> TEXT`
//   - `jsonb_extract_path(jsonb, path1, ...) -> JSONB`
//   - `jsonb_extract_path_text(jsonb, path1, ...) -> TEXT`
//   - `jsonb_set(jsonb, text[], jsonb [, bool]) -> JSONB`
//   - `jsonb_strip_nulls(jsonb) -> JSONB`
//
// Strictness & NULL Rules (PostgreSQL-exact):
//   - `to_jsonb(NULL)` is STRICT and returns SQL `NULL`.
//   - `jsonb_build_array(NULL)` returns `[null]`.
//   - `jsonb_build_object('k', NULL)` returns `{"k": null}`; a NULL key raises
//     SQLSTATE `22004` (`null value not allowed`).
//   - `jsonb_set(...)` is STRICT across all 3 or 4 arguments; a NULL element
//     inside the path array raises SQLSTATE `22004`.
//   - `jsonb_extract_path` / `jsonb_extract_path_text` return SQL `NULL` if
//     the target or any path argument is SQL `NULL`.
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/jsonb_utils.hpp"
#include "common/text_utils.hpp"
#include "common/value.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared JSONB Argument Binding & Path Array Helpers
// -----------------------------------------------------------------------------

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

// -----------------------------------------------------------------------------
// jsonb_typeof(jsonb) -> TEXT
// -----------------------------------------------------------------------------

Status EvalJsonbTypeOfRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto node_res = jsonb::ParseJsonb(arg_vecs[0].GetJsonb(in_idx));
  if (!node_res.ok()) {
    return node_res.status();
  }

  dst->SetText(out_idx, jsonb::JsonbTypeOf(node_res.value()));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_array_length(jsonb) -> INT4
// -----------------------------------------------------------------------------

Status EvalJsonbArrayLengthRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto node_res = jsonb::ParseJsonb(arg_vecs[0].GetJsonb(in_idx));
  if (!node_res.ok()) {
    return node_res.status();
  }

  const jsonb::JsonbNode& node = node_res.value();
  if (node.kind != jsonb::JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot get array length of a non-array");
  }

  if (node.array_elems.size() >
      static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonb array length exceeds int32 range");
  }

  dst->SetInt4(out_idx, static_cast<int32_t>(node.array_elems.size()));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_pretty(jsonb) -> TEXT
// -----------------------------------------------------------------------------

Status EvalJsonbPrettyRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto node_res = jsonb::ParseJsonb(arg_vecs[0].GetJsonb(in_idx));
  if (!node_res.ok()) {
    return node_res.status();
  }

  dst->SetText(out_idx, jsonb::FormatJsonbPretty(node_res.value()));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_strip_nulls(jsonb) -> JSONB
// -----------------------------------------------------------------------------

Status EvalJsonbStripNullsRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto node_res = jsonb::ParseJsonb(arg_vecs[0].GetJsonb(in_idx));
  if (!node_res.ok()) {
    return node_res.status();
  }

  const jsonb::JsonbNode stripped = jsonb::JsonbStripNulls(node_res.value());
  dst->SetJsonb(out_idx, jsonb::SerializeJsonb(stripped));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// to_jsonb(any) -> JSONB (STRICT: SQL NULL -> SQL NULL)
// -----------------------------------------------------------------------------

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

Status EvalToJsonbRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const ExecContext* /*ctx*/) {
  // PostgreSQL `to_jsonb` is STRICT: SQL NULL input produces SQL NULL output,
  // unlike `jsonb_build_array(NULL)` which embeds JSON `null`.
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value val = arg_vecs[0].GetValue(in_idx);
  auto node_res = jsonb::ValueToJsonbNode(val);
  if (!node_res.ok()) {
    return node_res.status();
  }

  dst->SetJsonb(out_idx, jsonb::SerializeJsonb(node_res.value()));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_build_array([e1, e2, ...]) -> JSONB (Non-STRICT: NULL -> JSON null)
// -----------------------------------------------------------------------------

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

Status EvalJsonbBuildArrayRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* /*ctx*/) {
  std::vector<jsonb::JsonbNode> elems;
  elems.reserve(arg_vecs.size());

  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      elems.push_back(jsonb::JsonbNode::MakeNull());
      continue;
    }

    auto node_res = jsonb::ValueToJsonbNode(vec.GetValue(in_idx));
    if (!node_res.ok()) {
      return node_res.status();
    }
    elems.push_back(std::move(node_res).value());
  }

  const jsonb::JsonbNode arr = jsonb::JsonbNode::MakeArray(std::move(elems));
  dst->SetJsonb(out_idx, jsonb::SerializeJsonb(arr));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_build_object([k1, v1, ...]) -> JSONB
// -----------------------------------------------------------------------------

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

Status EvalJsonbBuildObjectRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* /*ctx*/) {
  std::vector<jsonb::JsonbNode::ObjectEntry> entries;
  entries.reserve(arg_vecs.size() / 2);

  for (size_t i = 0; i + 1 < arg_vecs.size(); i += 2) {
    if (arg_vecs[i].IsNull(in_idx)) {
      return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                           "key name must not be null");
    }

    std::string key = arg_vecs[i].GetValue(in_idx).ToPgText();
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
      auto node_res = jsonb::ValueToJsonbNode(arg_vecs[i + 1].GetValue(in_idx));
      if (!node_res.ok()) {
        return node_res.status();
      }
      val_node = std::move(node_res).value();
    }

    entries.emplace_back(std::move(key), std::move(val_node));
  }

  const jsonb::JsonbNode obj = jsonb::JsonbNode::MakeObject(std::move(entries));
  dst->SetJsonb(out_idx, jsonb::SerializeJsonb(obj));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_extract_path(jsonb, p1, ...) -> JSONB
// jsonb_extract_path_text(jsonb, p1, ...) -> TEXT
// -----------------------------------------------------------------------------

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

template <bool AsText>
Status EvalJsonbExtractPathRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* /*ctx*/) {
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  auto root_res = jsonb::ParseJsonb(arg_vecs[0].GetJsonb(in_idx));
  if (!root_res.ok()) {
    return root_res.status();
  }

  std::vector<std::string> path;
  path.reserve(arg_vecs.size() - 1);
  for (size_t i = 1; i < arg_vecs.size(); ++i) {
    path.emplace_back(arg_vecs[i].GetText(in_idx));
  }

  const jsonb::JsonbNode* found =
      jsonb::JsonbExtractPath(root_res.value(), path);
  if (found == nullptr) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if constexpr (AsText) {
    auto text_opt = jsonb::JsonbNodeToText(*found);
    if (!text_opt.has_value()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetText(out_idx, *text_opt);
    }
  } else {
    dst->SetJsonb(out_idx, jsonb::SerializeJsonb(*found));
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// jsonb_set(target jsonb, path text[], new_val jsonb [, create_if_missing])
// -----------------------------------------------------------------------------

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

Status EvalJsonbSetRow(const BoundScalarFuncExpr& /*sf*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const ExecContext* /*ctx*/) {
  // PostgreSQL `jsonb_set` is STRICT across all supplied arguments.
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  auto target_res = jsonb::ParseJsonb(arg_vecs[0].GetJsonb(in_idx));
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

  auto new_val_res = jsonb::ParseJsonb(arg_vecs[2].GetJsonb(in_idx));
  if (!new_val_res.ok()) {
    return new_val_res.status();
  }

  const bool create_if_missing =
      (arg_vecs.size() >= 4) ? arg_vecs[3].GetBool(in_idx) : true;

  const jsonb::JsonbNode updated = jsonb::JsonbSet(
      target_res.value(), path, new_val_res.value(), create_if_missing);
  dst->SetJsonb(out_idx, jsonb::SerializeJsonb(updated));
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterJsonbFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_typeof",
      .explain_name = "jsonb_typeof",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryJsonbFunc<TypeId::TEXT>,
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
      .bind = &BindUnaryJsonbFunc<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalJsonbArrayLengthRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_build_object",
      .explain_name = "jsonb_build_object",
      .aliases = {},
      .min_args = 0,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindJsonbBuildObject,
      .eval = &RunScalarRowLoop<&EvalJsonbBuildObjectRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_build_array",
      .explain_name = "jsonb_build_array",
      .aliases = {},
      .min_args = 0,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindJsonbBuildArray,
      .eval = &RunScalarRowLoop<&EvalJsonbBuildArrayRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "to_jsonb",
      .explain_name = "to_jsonb",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindToJsonb,
      .eval = &RunScalarRowLoop<&EvalToJsonbRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_pretty",
      .explain_name = "jsonb_pretty",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryJsonbFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalJsonbPrettyRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_extract_path",
      .explain_name = "jsonb_extract_path",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindJsonbExtractPath<TypeId::JSONB>,
      .eval = &RunScalarRowLoop<&EvalJsonbExtractPathRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_extract_path_text",
      .explain_name = "jsonb_extract_path_text",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindJsonbExtractPath<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalJsonbExtractPathRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_set",
      .explain_name = "jsonb_set",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindJsonbSet,
      .eval = &RunScalarRowLoop<&EvalJsonbSetRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_strip_nulls",
      .explain_name = "jsonb_strip_nulls",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryJsonbFunc<TypeId::JSONB>,
      .eval = &RunScalarRowLoop<&EvalJsonbStripNullsRow>,
  });
}

}  // namespace rocksql::function_detail
