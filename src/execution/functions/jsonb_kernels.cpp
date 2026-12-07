// =============================================================================
// execution/functions/jsonb_kernels.cpp — Built-In PostgreSQL JSONB Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/jsonb_utils.hpp"
#include "common/text_utils.hpp"
#include "common/value.hpp"
#include "execution/functions/function_eval_helpers.hpp"
#include "function/function_registry.hpp"

namespace rocksql::exec_function_detail {
namespace {

using function_detail::RunScalarRowLoop;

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

Status EvalJsonbTypeOfRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, jsonb::BinaryTypeOf(arg_vecs[0].GetJsonb(in_idx)));
  return Status::Ok();
}

Status EvalJsonbArrayLengthRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* /*ctx*/) {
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

Status EvalJsonbPrettyRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, jsonb::FormatBinaryPretty(arg_vecs[0].GetJsonb(in_idx)));
  return Status::Ok();
}

Status EvalJsonbStripNullsRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* /*ctx*/) {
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

Status EvalToJsonbRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* ctx) {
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

Status EvalJsonbBuildArrayRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* ctx) {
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

Status EvalJsonbBuildObjectRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* ctx) {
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

void AttachJsonbKernels(FunctionRegistry& registry) {
  registry.AttachScalarKernel("jsonb_typeof",
                              &RunScalarRowLoop<&EvalJsonbTypeOfRow>);
  registry.AttachScalarKernel("jsonb_array_length",
                              &RunScalarRowLoop<&EvalJsonbArrayLengthRow>);
  registry.AttachScalarKernel("jsonb_build_object",
                              &RunScalarRowLoop<&EvalJsonbBuildObjectRow>);
  registry.AttachScalarKernel("jsonb_build_array",
                              &RunScalarRowLoop<&EvalJsonbBuildArrayRow>);
  registry.AttachScalarKernel("to_jsonb", &RunScalarRowLoop<&EvalToJsonbRow>);
  registry.AttachScalarKernel("jsonb_pretty",
                              &RunScalarRowLoop<&EvalJsonbPrettyRow>);
  registry.AttachScalarKernel(
      "jsonb_extract_path",
      &RunScalarRowLoop<&EvalJsonbExtractPathRow<false>>);
  registry.AttachScalarKernel(
      "jsonb_extract_path_text",
      &RunScalarRowLoop<&EvalJsonbExtractPathRow<true>>);
  registry.AttachScalarKernel("jsonb_set", &RunScalarRowLoop<&EvalJsonbSetRow>);
  registry.AttachScalarKernel("jsonb_strip_nulls",
                              &RunScalarRowLoop<&EvalJsonbStripNullsRow>);
}

}  // namespace rocksql::exec_function_detail
