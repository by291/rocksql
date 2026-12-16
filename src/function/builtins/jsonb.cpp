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

#include <charconv>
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

// Hints `(JSONB, TEXT[], JSONB, BOOLEAN, TEXT)` for `jsonb_set`,
// `jsonb_set_lax`, and `jsonb_insert`.
LogicalType HintJsonbSetLax(size_t arg_idx, size_t /*total_args*/,
                            const std::vector<BoundArgInfo>& /*bound_so_far*/,
                            const LogicalType& /*expected_type*/) noexcept {
  switch (arg_idx) {
    case 0:
    case 2:
      return LogicalType{TypeId::JSONB};
    case 1:
      return LogicalType::Array(LogicalType{TypeId::TEXT});
    case 3:
      return LogicalType{TypeId::BOOLEAN};
    case 4:
      return LogicalType{TypeId::TEXT};
    default:
      return LogicalType{TypeId::SQL_NULL};
  }
}

// Hints `(JSONB, JSONB)` for `jsonb_concat`.
LogicalType HintJsonbConcat(size_t arg_idx, size_t /*total_args*/,
                            const std::vector<BoundArgInfo>& /*bound_so_far*/,
                            const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0 || arg_idx == 1) {
    return LogicalType{TypeId::JSONB};
  }
  return LogicalType{TypeId::SQL_NULL};
}

// Hints `(JSONB, TEXT[])` for `jsonb_delete_path`.
LogicalType HintJsonbDeletePath(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0) {
    return LogicalType{TypeId::JSONB};
  }
  if (arg_idx == 1) {
    return LogicalType::Array(LogicalType{TypeId::TEXT});
  }
  return LogicalType{TypeId::SQL_NULL};
}

// Hints `(TEXT[], TEXT[])` for `jsonb_object`.
LogicalType HintJsonbObject(size_t arg_idx, size_t /*total_args*/,
                            const std::vector<BoundArgInfo>& /*bound_so_far*/,
                            const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0 || arg_idx == 1) {
    return LogicalType::Array(LogicalType{TypeId::TEXT});
  }
  return LogicalType{TypeId::SQL_NULL};
}

// Shared path-argument validation helper (`TEXT[]` or PostgreSQL array-literal
// `TEXT`, plus `SQL_NULL` propagation to `TEXT[]`).
Result<BoundArgAction> CheckTextArrayOrLiteralArg(std::string_view func_name,
                                                  const BoundArgInfo& arg) {
  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(text_arr_t, /*allow_widen=*/false);
  }
  if (arg.type.id == TypeId::ARRAY) {
    const LogicalType& elem_t = arg.type.ArrayElemType();
    if (elem_t.id != TypeId::TEXT && elem_t.id != TypeId::SQL_NULL) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function {} does not accept argument type {}",
                            func_name, arg.type.Name());
    }
    return BoundArgAction::Cast(text_arr_t);
  }
  if (arg.type.id == TypeId::TEXT) {
    return BoundArgAction::Keep();
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} does not accept argument type {}",
                        func_name, arg.type.Name());
}

Result<FunctionBindResult> ResolveJsonbSet(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() < 3 || input.args.size() > 4) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 3 or 4 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto target_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!target_res.ok()) {
    return target_res.status();
  }

  auto path_res = CheckTextArrayOrLiteralArg(input.func_name, input.args[1]);
  if (!path_res.ok()) {
    return path_res.status();
  }

  auto new_val_res = CheckJsonbArg(input.func_name, input.args[2]);
  if (!new_val_res.ok()) {
    return new_val_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(target_res.value()));
  actions.push_back(std::move(path_res.value()));
  actions.push_back(std::move(new_val_res.value()));

  if (input.args.size() == 4) {
    auto flag_res = CheckBoolArg(input.func_name, input.args[3]);
    if (!flag_res.ok()) {
      return flag_res.status();
    }
    actions.push_back(std::move(flag_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveJsonbSetLax(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() < 3 || input.args.size() > 5) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_set_lax expects 3 to 5 arguments, "
                          "got {}",
                          input.args.size());
  }

  auto target_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!target_res.ok()) {
    return target_res.status();
  }
  auto path_res = CheckTextArrayOrLiteralArg(input.func_name, input.args[1]);
  if (!path_res.ok()) {
    return path_res.status();
  }
  auto new_val_res = CheckJsonbArg(input.func_name, input.args[2]);
  if (!new_val_res.ok()) {
    return new_val_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(target_res.value()));
  actions.push_back(std::move(path_res.value()));
  actions.push_back(std::move(new_val_res.value()));

  if (input.args.size() >= 4) {
    auto create_res = CheckBoolArg(input.func_name, input.args[3]);
    if (!create_res.ok()) {
      return create_res.status();
    }
    actions.push_back(std::move(create_res.value()));
  }

  if (input.args.size() == 5) {
    const LogicalType& t = input.args[4].type;
    if (t.id == TypeId::SQL_NULL) {
      actions.push_back(BoundArgAction::CastAndPropagate(
          LogicalType{TypeId::TEXT}, /*allow_widen=*/false));
    } else if (t.id == TypeId::TEXT) {
      actions.push_back(BoundArgAction::Keep());
    } else {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function jsonb_set_lax null_value_treatment must be TEXT, got {}",
          t.Name());
    }
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveJsonbConcat(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_concat expects 2 arguments, got {}",
                          input.args.size());
  }

  auto lhs_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!lhs_res.ok()) {
    return lhs_res.status();
  }
  auto rhs_res = CheckJsonbArg(input.func_name, input.args[1]);
  if (!rhs_res.ok()) {
    return rhs_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {std::move(lhs_res.value()), std::move(rhs_res.value())},
  };
}

Result<FunctionBindResult> ResolveJsonbDelete(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_delete expects 2 arguments, got {}",
                          input.args.size());
  }

  auto lhs_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!lhs_res.ok()) {
    return lhs_res.status();
  }

  const LogicalType& rt = input.args[1].type;
  BoundArgAction rhs_action = BoundArgAction::Keep();
  if (rt.id == TypeId::SQL_NULL) {
    rhs_action = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                                  /*allow_widen=*/false);
  } else if (rt.id == TypeId::INT8) {
    rhs_action = BoundArgAction::Cast(LogicalType{TypeId::INT4});
  } else if (rt.id == TypeId::ARRAY &&
             rt.ArrayElemType().id == TypeId::SQL_NULL) {
    rhs_action =
        BoundArgAction::Cast(LogicalType::Array(LogicalType{TypeId::TEXT}));
  } else if (rt.id != TypeId::TEXT && rt.id != TypeId::INT4 &&
             !(rt.id == TypeId::ARRAY &&
               rt.ArrayElemType().id == TypeId::TEXT)) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_delete(jsonb, {}) does not exist",
                          rt.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {std::move(lhs_res.value()), std::move(rhs_action)},
  };
}

Result<FunctionBindResult> ResolveJsonbDeletePath(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function jsonb_delete_path expects 2 arguments, got {}",
        input.args.size());
  }

  auto lhs_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!lhs_res.ok()) {
    return lhs_res.status();
  }
  auto path_res = CheckTextArrayOrLiteralArg(input.func_name, input.args[1]);
  if (!path_res.ok()) {
    return path_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {std::move(lhs_res.value()), std::move(path_res.value())},
  };
}

// Hints `(any STRUCT, JSONB)` for scalar `jsonb_populate_record`.
LogicalType HintJsonbPopulateRecordScalar(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 1) {
    return LogicalType{TypeId::JSONB};
  }
  return LogicalType{TypeId::SQL_NULL};
}

Result<FunctionBindResult> ResolveJsonbPopulateRecordScalar(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function jsonb_populate_record expects 2 arguments, got {}",
        input.args.size());
  }

  const LogicalType& base_t = input.args[0].type;
  if (base_t.id != TypeId::STRUCT) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "first argument of jsonb_populate_record must be a row (STRUCT) type, "
        "got {}",
        base_t.Name());
  }

  auto jsonb_res = CheckJsonbArg(input.func_name, input.args[1]);
  if (!jsonb_res.ok()) {
    return jsonb_res.status();
  }

  return FunctionBindResult{
      .return_type = base_t,
      .arg_actions = {BoundArgAction::Keep(), std::move(jsonb_res.value())},
  };
}

Result<FunctionBindResult> ResolveJsonbSubscript(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__jsonb_subscript expects 2 arguments");
  }

  auto base_res = CheckJsonbArg(input.func_name, input.args[0]);
  if (!base_res.ok()) {
    return base_res.status();
  }

  const LogicalType& idx_t = input.args[1].type;
  BoundArgAction idx_act = BoundArgAction::Keep();
  if (idx_t.id == TypeId::SQL_NULL) {
    idx_act = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                               /*allow_widen=*/false);
  } else if (idx_t.id != TypeId::TEXT && idx_t.id != TypeId::INT4 &&
             idx_t.id != TypeId::INT8) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "jsonb subscript type {} is not supported",
                          idx_t.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {std::move(base_res.value()), std::move(idx_act)},
  };
}

// Internal batched DML subscript assignment:
//   `__jsonb_subscript_assign_batch(target_doc, len_1, k1_1, ..., v1, len_2, ...)`
// Built directly by `Binder::BindUpdateAssignments`; always returns `JSONB`.
Result<FunctionBindResult> ResolveJsonbSubscriptAssignBatch(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 4u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "__jsonb_subscript_assign_batch expects at least 4 arguments");
  }

  std::vector<BoundArgAction> actions(input.args.size(),
                                      BoundArgAction::Keep());
  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveIsJson(const ScalarFunction& /*self*/,
                                         const FunctionBindInput& input) {
  if (input.args.size() != 3u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__is_json expects 3 arguments");
  }

  const LogicalType& expr_t = input.args[0].type;
  BoundArgAction expr_act = BoundArgAction::Keep();
  if (expr_t.id == TypeId::SQL_NULL) {
    expr_act = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                                /*allow_widen=*/false);
  } else if (expr_t.id != TypeId::TEXT && expr_t.id != TypeId::JSONB &&
             expr_t.id != TypeId::BYTEA) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot test IS JSON on argument of type {}",
                          expr_t.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {std::move(expr_act), BoundArgAction::Keep(),
                      BoundArgAction::Keep()},
  };
}

Result<FunctionBindResult> ResolveJsonbObject(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() < 1 || input.args.size() > 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function jsonb_object expects 1 or 2 arguments, got {}",
        input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    auto a_res = CheckTextArrayOrLiteralArg(input.func_name, arg);
    if (!a_res.ok()) {
      return a_res.status();
    }
    actions.push_back(std::move(a_res.value()));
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

// Extracts a strict non-NULL `TEXT[]` path vector from either an `ARRAY<TEXT>`
// vector or a braced PostgreSQL array literal `TEXT` vector.
Status ExtractStrictPathArg(const Vector& path_vec, size_t in_idx,
                            std::vector<std::string>* out_path) {
  if (path_vec.type().id == TypeId::ARRAY) {
    const Value arr_val = path_vec.GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    out_path->clear();
    out_path->reserve(elems.size());
    for (size_t i = 0; i < elems.size(); ++i) {
      if (elems[i].IsNull()) {
        return Status::Errorf(SqlState::NULL_VALUE_NOT_ALLOWED,
                              "path element at position {} is null", i + 1);
      }
      out_path->emplace_back(elems[i].GetText());
    }
    return Status::Ok();
  }
  return ParseStrictJsonbPathArray(path_vec.GetText(in_idx), out_path);
}

// Extracts an optional-element `TEXT[]` vector (allowing NULL elements) from
// either an `ARRAY<TEXT>` vector or a braced PostgreSQL array literal `TEXT`.
Status ExtractOptionalTextArrayArg(
    const Vector& arr_vec, size_t in_idx,
    std::vector<std::optional<std::string>>* out_elems) {
  out_elems->clear();
  if (arr_vec.type().id == TypeId::ARRAY) {
    const Value arr_val = arr_vec.GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    out_elems->reserve(elems.size());
    for (const Value& e : elems) {
      if (e.IsNull()) {
        out_elems->push_back(std::nullopt);
      } else {
        out_elems->push_back(e.GetText());
      }
    }
    return Status::Ok();
  }

  bool braced = false;
  text_utils::ParsePgArrayText(arr_vec.GetText(in_idx), out_elems, &braced);
  if (!braced) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "malformed array literal: \"" + std::string(arr_vec.GetText(in_idx)) +
            "\"");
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

  std::vector<std::string> path;
  if (Status st = ExtractStrictPathArg(arg_vecs[1], in_idx, &path); !st.ok()) {
    return st;
  }

  const bool create_if_missing =
      (arg_vecs.size() >= 4) ? arg_vecs[3].GetBool(in_idx) : true;

  auto res = jsonb::BinaryJsonbSet(arg_vecs[0].GetJsonb(in_idx), path,
                                   arg_vecs[2].GetJsonb(in_idx),
                                   create_if_missing);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetJsonb(out_idx, res.value());
  return Status::Ok();
}

Status EvalJsonbSetLaxRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  // Per PostgreSQL `jsonb_set_lax`: args 0 (`target`), 1 (`path`), and 3
  // (`create_if_missing`) return SQL NULL on NULL input; arg 4
  // (`null_value_treatment`) raises `22023` when NULL (even if `new_val` is
  // non-NULL).
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      (arg_vecs.size() >= 4 && arg_vecs[3].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  std::vector<std::string> path;
  if (Status st = ExtractStrictPathArg(arg_vecs[1], in_idx, &path); !st.ok()) {
    return st;
  }

  const bool create_if_missing =
      (arg_vecs.size() >= 4) ? arg_vecs[3].GetBool(in_idx) : true;

  jsonb::JsonbNullTreatment treatment = jsonb::JsonbNullTreatment::kUseJsonNull;
  if (arg_vecs.size() == 5) {
    if (arg_vecs[4].IsNull(in_idx)) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "null_value_treatment must be \"delete_key\", \"return_target\", "
          "\"use_json_null\", or \"raise_exception\"");
    }
    const std::string_view mode_str = arg_vecs[4].GetText(in_idx);
    if (mode_str == "use_json_null") {
      treatment = jsonb::JsonbNullTreatment::kUseJsonNull;
    } else if (mode_str == "raise_exception") {
      treatment = jsonb::JsonbNullTreatment::kRaiseException;
    } else if (mode_str == "return_target") {
      treatment = jsonb::JsonbNullTreatment::kReturnTarget;
    } else if (mode_str == "delete_key") {
      treatment = jsonb::JsonbNullTreatment::kDeleteKey;
    } else {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "null_value_treatment must be \"delete_key\", \"return_target\", "
          "\"use_json_null\", or \"raise_exception\"");
    }
  }

  std::optional<std::string_view> new_val;
  if (!arg_vecs[2].IsNull(in_idx)) {
    new_val = arg_vecs[2].GetJsonb(in_idx);
  }

  auto res = jsonb::BinaryJsonbSetLax(arg_vecs[0].GetJsonb(in_idx), path,
                                      new_val, create_if_missing, treatment);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetJsonb(out_idx, res.value());
  return Status::Ok();
}

Status EvalJsonbInsertRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  std::vector<std::string> path;
  if (Status st = ExtractStrictPathArg(arg_vecs[1], in_idx, &path); !st.ok()) {
    return st;
  }

  const bool insert_after =
      (arg_vecs.size() >= 4) ? arg_vecs[3].GetBool(in_idx) : false;

  auto res = jsonb::BinaryJsonbInsert(arg_vecs[0].GetJsonb(in_idx), path,
                                      arg_vecs[2].GetJsonb(in_idx),
                                      insert_after);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetJsonb(out_idx, res.value());
  return Status::Ok();
}

Status EvalJsonbConcatRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res = jsonb::BinaryJsonbConcat(arg_vecs[0].GetJsonb(in_idx),
                                      arg_vecs[1].GetJsonb(in_idx));
  if (!res.ok()) {
    return res.status();
  }

  dst->SetJsonb(out_idx, res.value());
  return Status::Ok();
}

Status EvalJsonbDeleteRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view lhs_bin = arg_vecs[0].GetJsonb(in_idx);
  const TypeId rt = arg_vecs[1].type().id;

  if (rt == TypeId::TEXT) {
    auto res =
        jsonb::BinaryJsonbDeleteKey(lhs_bin, arg_vecs[1].GetText(in_idx));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetJsonb(out_idx, res.value());
    return Status::Ok();
  }

  if (rt == TypeId::INT4) {
    auto res =
        jsonb::BinaryJsonbDeleteIndex(lhs_bin, arg_vecs[1].GetInt4(in_idx));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetJsonb(out_idx, res.value());
    return Status::Ok();
  }

  std::vector<std::optional<std::string>> elems;
  if (Status st = ExtractOptionalTextArrayArg(arg_vecs[1], in_idx, &elems);
      !st.ok()) {
    return st;
  }

  std::vector<std::string_view> keys;
  keys.reserve(elems.size());
  for (const auto& e : elems) {
    if (e.has_value()) {
      keys.push_back(*e);
    }
  }

  auto res = jsonb::BinaryJsonbDeleteKeys(lhs_bin, keys);
  if (!res.ok()) {
    return res.status();
  }
  dst->SetJsonb(out_idx, res.value());
  return Status::Ok();
}

Status EvalJsonbDeletePathRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  std::vector<std::optional<std::string>> raw_elems;
  if (Status st = ExtractOptionalTextArrayArg(arg_vecs[1], in_idx, &raw_elems);
      !st.ok()) {
    return st;
  }

  std::vector<std::string> path;
  path.reserve(raw_elems.size());
  for (auto& e : raw_elems) {
    if (!e.has_value()) {
      // PG `jsonb_delete_path`: NULL path element makes it a no-op.
      dst->SetJsonb(out_idx, arg_vecs[0].GetJsonb(in_idx));
      return Status::Ok();
    }
    path.push_back(std::move(*e));
  }

  auto res = jsonb::BinaryJsonbDeletePath(arg_vecs[0].GetJsonb(in_idx), path);
  if (!res.ok()) {
    return res.status();
  }
  dst->SetJsonb(out_idx, res.value());
  return Status::Ok();
}

Status EvalJsonbPopulateRecordScalarRow(const LogicalType& return_type,
                                        const std::vector<Vector>& arg_vecs,
                                        size_t in_idx, Vector* dst,
                                        size_t out_idx,
                                        const FunctionContext* ctx) {
  const Value base_val = arg_vecs[0].IsNull(in_idx)
                             ? Value::Null(return_type)
                             : arg_vecs[0].GetValue(in_idx);
  const std::string_view obj_bin = arg_vecs[1].IsNull(in_idx)
                                       ? std::string_view{}
                                       : arg_vecs[1].GetJsonb(in_idx);
  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

  auto populated =
      jsonb::PopulateStructFromJsonb(base_val, return_type, obj_bin, tz);
  if (!populated.ok()) {
    return populated.status();
  }

  dst->SetValue(out_idx, populated.value());
  return Status::Ok();
}

// Zero-DOM PG 14+ JSONB subscript read:
//   - On `kObject`: looks up key as UTF-8 text (decimal-stringifying integer
//     subscripts so `'{"0":"a"}'::jsonb[0]` returns `"a"`).
//   - On `kArray`: resolves signed integer index (parsing `TEXT` subscripts as
//     strict signed int64 so `'[10,20]'::jsonb['0']` returns `10`, non-integer
//     text returns SQL NULL).
//   - On scalar/JSON-null/SQL-NULL: returns SQL NULL.
Status EvalJsonbSubscriptRow(const LogicalType& /*return_type*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view doc = arg_vecs[0].GetJsonb(in_idx);
  if (doc.empty()) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const auto tag = static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(doc[0]));
  const TypeId idx_tid = arg_vecs[1].type().id;
  std::optional<std::string_view> found;

  if (tag == jsonb::BinaryTag::kObject) {
    if (idx_tid == TypeId::TEXT) {
      found = jsonb::BinaryGetField(doc, arg_vecs[1].GetText(in_idx));
    } else if (idx_tid == TypeId::INT4) {
      const std::string key = std::to_string(arg_vecs[1].GetInt4(in_idx));
      found = jsonb::BinaryGetField(doc, key);
    } else if (idx_tid == TypeId::INT8) {
      const std::string key = std::to_string(arg_vecs[1].GetInt8(in_idx));
      found = jsonb::BinaryGetField(doc, key);
    }
  } else if (tag == jsonb::BinaryTag::kArray) {
    if (idx_tid == TypeId::INT4) {
      found = jsonb::BinaryGetIndex(doc, arg_vecs[1].GetInt4(in_idx));
    } else if (idx_tid == TypeId::INT8) {
      found = jsonb::BinaryGetIndex(doc, arg_vecs[1].GetInt8(in_idx));
    } else if (idx_tid == TypeId::TEXT) {
      const std::string_view sv = arg_vecs[1].GetText(in_idx);
      int64_t parsed = 0;
      auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
      if (ec == std::errc{} && ptr == sv.data() + sv.size() && !sv.empty()) {
        found = jsonb::BinaryGetIndex(doc, parsed);
      }
    }
  }

  if (!found.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetJsonb(out_idx, *found);
  }
  return Status::Ok();
}

// Zero-DOM batched PG 14+ subscript assignment evaluator lowered by
// `Binder::BindUpdateAssignments`.
Status EvalJsonbSubscriptAssignBatchRow(const LogicalType& /*return_type*/,
                                        const std::vector<Vector>& arg_vecs,
                                        size_t in_idx, Vector* dst,
                                        size_t out_idx,
                                        const FunctionContext* /*ctx*/) {
  std::optional<std::string_view> target_bin;
  if (!arg_vecs[0].IsNull(in_idx)) {
    target_bin = arg_vecs[0].GetJsonb(in_idx);
  }

  std::vector<jsonb::JsonbSubscriptPatch> patches;
  size_t pos = 1u;

  while (pos < arg_vecs.size()) {
    if (arg_vecs[pos].IsNull(in_idx) ||
        arg_vecs[pos].type().id != TypeId::INT4) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "__jsonb_subscript_assign_batch: invalid path length descriptor");
    }

    const int32_t path_len_i32 = arg_vecs[pos].GetInt4(in_idx);
    ++pos;
    if (path_len_i32 <= 0 ||
        pos + static_cast<size_t>(path_len_i32) >= arg_vecs.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "__jsonb_subscript_assign_batch: malformed argument tuple");
    }

    const auto path_len = static_cast<size_t>(path_len_i32);
    jsonb::JsonbSubscriptPatch patch;
    patch.path.reserve(path_len);

    for (size_t k = 0; k < path_len; ++k) {
      const Vector& kvec = arg_vecs[pos + k];
      if (kvec.IsNull(in_idx)) {
        patch.has_null_step = true;
        patch.path.push_back(jsonb::JsonbPathStep{});
        continue;
      }

      jsonb::JsonbPathStep step;
      if (kvec.type().id == TypeId::INT4) {
        step.is_int_typed = true;
        step.int_val = kvec.GetInt4(in_idx);
        step.key = std::to_string(step.int_val);
      } else if (kvec.type().id == TypeId::INT8) {
        step.is_int_typed = true;
        step.int_val = kvec.GetInt8(in_idx);
        step.key = std::to_string(step.int_val);
      } else {
        step.is_int_typed = false;
        step.key = std::string(kvec.GetText(in_idx));
      }
      patch.path.push_back(std::move(step));
    }
    pos += path_len;

    const Vector& val_vec = arg_vecs[pos];
    ++pos;
    if (val_vec.IsNull(in_idx)) {
      patch.val_is_sql_null = true;
    } else {
      patch.new_val_bin = val_vec.GetJsonb(in_idx);
    }

    patches.push_back(std::move(patch));
  }

  auto res = jsonb::BinaryJsonbSubscriptAssignBatch(target_bin, patches);
  if (!res.ok()) {
    return res.status();
  }

  if (!res.value().has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetJsonb(out_idx, *res.value());
  }
  return Status::Ok();
}

Status EvalIsJsonRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
  // Per SQL/JSON standard and PostgreSQL 16+, `NULL IS JSON` and `NULL IS NOT
  // JSON` both evaluate to SQL NULL.
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const auto item_type =
      static_cast<jsonb::JsonItemType>(arg_vecs[1].GetInt4(in_idx));
  const bool unique_keys = arg_vecs[2].GetBool(in_idx);

  if (arg_vecs[0].type().id == TypeId::JSONB) {
    // Binary JSONB values are guaranteed valid RFC 8259 JSON with deduplicated
    // keys, so `WITH UNIQUE KEYS` always holds and only the root tag matters.
    const std::string_view bin = arg_vecs[0].GetJsonb(in_idx);
    if (bin.empty()) {
      dst->SetBool(out_idx, false);
      return Status::Ok();
    }

    const auto tag =
        static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(bin[0]));
    bool matched = true;
    switch (item_type) {
      case jsonb::JsonItemType::kValue:
        matched = true;
        break;
      case jsonb::JsonItemType::kArray:
        matched = (tag == jsonb::BinaryTag::kArray);
        break;
      case jsonb::JsonItemType::kObject:
        matched = (tag == jsonb::BinaryTag::kObject);
        break;
      case jsonb::JsonItemType::kScalar:
        matched = (tag != jsonb::BinaryTag::kArray &&
                   tag != jsonb::BinaryTag::kObject);
        break;
    }
    dst->SetBool(out_idx, matched);
    return Status::Ok();
  }

  if (arg_vecs[0].type().id == TypeId::BYTEA) {
    const std::string_view bytes = arg_vecs[0].GetBytea(in_idx);
    const bool valid = jsonb::ValidateUtf8Bytes(bytes).ok() &&
                       jsonb::ValidateJsonText(bytes, item_type, unique_keys);
    dst->SetBool(out_idx, valid);
    return Status::Ok();
  }

  const bool valid = jsonb::ValidateJsonText(arg_vecs[0].GetText(in_idx),
                                             item_type, unique_keys);
  dst->SetBool(out_idx, valid);
  return Status::Ok();
}

Status EvalJsonbObjectRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  std::vector<jsonb::JsonbNode::ObjectEntry> entries;

  if (arg_vecs.size() == 1u) {
    std::vector<std::optional<std::string>> elems;
    if (Status st = ExtractOptionalTextArrayArg(arg_vecs[0], in_idx, &elems);
        !st.ok()) {
      return st;
    }

    if (elems.size() % 2u != 0u) {
      return Status::Error(
          SqlState::ARRAY_SUBSCRIPT_ERROR,
          "array must have even number of elements");
    }

    entries.reserve(elems.size() / 2u);
    for (size_t i = 0; i < elems.size(); i += 2u) {
      if (!elems[i].has_value()) {
        return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                             "field name must not be null");
      }
      if (elems[i]->find('\0') != std::string::npos) {
        return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                             "unsupported Unicode escape sequence: \\u0000 "
                             "cannot be converted to jsonb");
      }
      jsonb::JsonbNode val_node = jsonb::JsonbNode::MakeNull();
      if (elems[i + 1u].has_value()) {
        if (elems[i + 1u]->find('\0') != std::string::npos) {
          return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                               "unsupported Unicode escape sequence: \\u0000 "
                               "cannot be converted to jsonb");
        }
        val_node = jsonb::JsonbNode::MakeString(std::move(*elems[i + 1u]));
      }
      entries.emplace_back(std::move(*elems[i]), std::move(val_node));
    }
  } else {
    std::vector<std::optional<std::string>> keys;
    std::vector<std::optional<std::string>> vals;
    if (Status st = ExtractOptionalTextArrayArg(arg_vecs[0], in_idx, &keys);
        !st.ok()) {
      return st;
    }
    if (Status st = ExtractOptionalTextArrayArg(arg_vecs[1], in_idx, &vals);
        !st.ok()) {
      return st;
    }

    if (keys.size() != vals.size()) {
      return Status::Error(SqlState::ARRAY_SUBSCRIPT_ERROR,
                           "mismatched array dimensions");
    }

    entries.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!keys[i].has_value()) {
        return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                             "field name must not be null");
      }
      if (keys[i]->find('\0') != std::string::npos) {
        return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                             "unsupported Unicode escape sequence: \\u0000 "
                             "cannot be converted to jsonb");
      }
      jsonb::JsonbNode val_node = jsonb::JsonbNode::MakeNull();
      if (vals[i].has_value()) {
        if (vals[i]->find('\0') != std::string::npos) {
          return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                               "unsupported Unicode escape sequence: \\u0000 "
                               "cannot be converted to jsonb");
        }
        val_node = jsonb::JsonbNode::MakeString(std::move(*vals[i]));
      }
      entries.emplace_back(std::move(*keys[i]), std::move(val_node));
    }
  }

  const jsonb::JsonbNode obj = jsonb::JsonbNode::MakeObject(std::move(entries));
  dst->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(obj));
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
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_set_lax",
      .explain_name = "jsonb_set_lax",
      .aliases = {},
      .min_args = 3,
      .max_args = 5,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbSetLax,
      .resolve = &ResolveJsonbSetLax,
      .eval = &RunScalarRowLoop<&EvalJsonbSetLaxRow>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_insert",
      .explain_name = "jsonb_insert",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbSet,
      .resolve = &ResolveJsonbSet,
      .eval = &RunScalarRowLoop<&EvalJsonbInsertRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_concat",
      .explain_name = "jsonb_concat",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbConcat,
      .resolve = &ResolveJsonbConcat,
      .eval = &RunScalarRowLoop<&EvalJsonbConcatRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_delete",
      .explain_name = "jsonb_delete",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbArg0,
      .resolve = &ResolveJsonbDelete,
      .eval = &RunScalarRowLoop<&EvalJsonbDeleteRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_delete_path",
      .explain_name = "jsonb_delete_path",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbDeletePath,
      .resolve = &ResolveJsonbDeletePath,
      .eval = &RunScalarRowLoop<&EvalJsonbDeletePathRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_populate_record",
      .explain_name = "jsonb_populate_record",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintJsonbPopulateRecordScalar,
      .resolve = &ResolveJsonbPopulateRecordScalar,
      .eval = &RunScalarRowLoop<&EvalJsonbPopulateRecordScalarRow>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__jsonb_subscript",
      .explain_name = "jsonb_subscript",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveJsonbSubscript,
      .eval = &RunScalarRowLoop<&EvalJsonbSubscriptRow>,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__jsonb_subscript_assign_batch",
      .explain_name = "jsonb_subscript_assign",
      .aliases = {},
      .min_args = 4,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveJsonbSubscriptAssignBatch,
      .eval = &RunScalarRowLoop<&EvalJsonbSubscriptAssignBatchRow>,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__is_json",
      .explain_name = "is_json",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveIsJson,
      .eval = &RunScalarRowLoop<&EvalIsJsonRow>,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_object",
      .explain_name = "jsonb_object",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonbObject,
      .resolve = &ResolveJsonbObject,
      .eval = &RunScalarRowLoop<&EvalJsonbObjectRow>,
      .is_strict = true,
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
