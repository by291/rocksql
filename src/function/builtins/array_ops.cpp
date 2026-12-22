// =============================================================================
// function/builtins/array_ops.cpp — Core Array Operators & Predicates
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluators for core
// array operators and set predicates:
//   - Internal constructor & indexing: `__make_array`, `__array_subscript`,
//     `__array_slice`
//   - Quantified array comparisons: `__array_op_any`, `__array_op_all`
//   - Set predicates: `array_contains` (`@>`), `array_contained_by` (`<@`),
//     `array_overlap` (`&&`)
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/vector.hpp"
#include "function/builtins/array_internal.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

// -----------------------------------------------------------------------------
// Shared Array Element Comparison Helpers
// -----------------------------------------------------------------------------

bool ParseArrayElementOp(std::string_view op_sym, BinaryOp* out_op) noexcept {
  if (op_sym == "=") {
    *out_op = BinaryOp::EQ;
    return true;
  }
  if (op_sym == "<>" || op_sym == "!=") {
    *out_op = BinaryOp::NEQ;
    return true;
  }
  if (op_sym == "<") {
    *out_op = BinaryOp::LT;
    return true;
  }
  if (op_sym == "<=") {
    *out_op = BinaryOp::LTE;
    return true;
  }
  if (op_sym == ">") {
    *out_op = BinaryOp::GT;
    return true;
  }
  if (op_sym == ">=") {
    *out_op = BinaryOp::GTE;
    return true;
  }
  if (op_sym == "~") {
    *out_op = BinaryOp::REGEX_MATCH;
    return true;
  }
  if (op_sym == "!~") {
    *out_op = BinaryOp::REGEX_NOT_MATCH;
    return true;
  }
  if (op_sym == "~*") {
    *out_op = BinaryOp::REGEX_IMATCH;
    return true;
  }
  if (op_sym == "!~*") {
    *out_op = BinaryOp::REGEX_NOT_IMATCH;
    return true;
  }
  return false;
}

bool IsRegexArrayOp(BinaryOp op) noexcept {
  return op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
         op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH;
}

// Evaluates a single comparison or regex operator between two non-NULL values
// of identical type, delegating ordering to `CompareNonNullPgValues`.
Status CompareArrayElementValues(BinaryOp op, const Value& lhs,
                                 const Value& rhs, bool* out_bool) {
  if (lhs.Type().id == TypeId::TEXT && IsRegexArrayOp(op)) {
    const bool case_insensitive =
        (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
    const bool negated =
        (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);
    return text_utils::EvalPosixRegex(lhs.GetText(), rhs.GetText(),
                                      case_insensitive, negated, out_bool);
  }

  const bool is_ordering_op =
      (op == BinaryOp::EQ || op == BinaryOp::NEQ || op == BinaryOp::LT ||
       op == BinaryOp::LTE || op == BinaryOp::GT || op == BinaryOp::GTE);
  if (!is_ordering_op) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator unsupported in ANY/ALL array comparison");
  }

  if (lhs.Type().id == TypeId::SQL_NULL || lhs.Type().id == TypeId::INVALID) {
    *out_bool = false;
    return Status::Ok();
  }

  const int cmp = CompareNonNullPgValues(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      *out_bool = (cmp == 0);
      break;
    case BinaryOp::NEQ:
      *out_bool = (cmp != 0);
      break;
    case BinaryOp::LT:
      *out_bool = (cmp < 0);
      break;
    case BinaryOp::LTE:
      *out_bool = (cmp <= 0);
      break;
    case BinaryOp::GT:
      *out_bool = (cmp > 0);
      break;
    case BinaryOp::GTE:
      *out_bool = (cmp >= 0);
      break;
    default:
      *out_bool = false;
      break;
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 1. __make_array(e1, e2, ...) -> ARRAY<T>
// -----------------------------------------------------------------------------

LogicalType HintMakeArray(size_t /*arg_idx*/, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& /*bound_so_far*/,
                          const LogicalType& expected_type) noexcept {
  if (expected_type.id == TypeId::ARRAY &&
      expected_type.ArrayElemType().id != TypeId::INVALID &&
      expected_type.ArrayElemType().id != TypeId::SQL_NULL) {
    return expected_type.ArrayElemType();
  }
  return LogicalType{TypeId::SQL_NULL};
}

Result<FunctionBindResult> ResolveMakeArray(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  const LogicalType elem_expected =
      (input.expected_type.id == TypeId::ARRAY &&
       input.expected_type.ArrayElemType().id != TypeId::INVALID &&
       input.expected_type.ArrayElemType().id != TypeId::SQL_NULL)
          ? input.expected_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};

  if (input.args.empty()) {
    if (elem_expected.id != TypeId::SQL_NULL &&
        elem_expected.id != TypeId::INVALID) {
      return FunctionBindResult{
          .return_type = LogicalType::Array(elem_expected),
      };
    }
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "cannot determine type of empty array");
  }

  // Bare `ARRAY[$1]` with no contextual element type cannot infer `$1` safely.
  bool all_unresolved_params = true;
  for (const BoundArgInfo& arg : input.args) {
    if (arg.type.id != TypeId::SQL_NULL || !arg.has_unresolved_param) {
      all_unresolved_params = false;
      break;
    }
  }
  if (all_unresolved_params && elem_expected.id == TypeId::SQL_NULL) {
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "cannot determine type of array");
  }

  auto elem_res = ResolveCommonType(input.args, "ARRAY", elem_expected);
  if (!elem_res.ok()) {
    return elem_res.status();
  }

  LogicalType elem_type = elem_res.value();
  const bool was_untyped_null = (elem_type.id == TypeId::SQL_NULL);
  if (was_untyped_null) {
    elem_type = LogicalType{TypeId::TEXT};
  }

  const LogicalType arr_type = LogicalType::Array(elem_type);
  if (arr_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array nesting depth {} exceeds maximum {}",
                          arr_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i < input.args.size(); ++i) {
    if (was_untyped_null) {
      actions.push_back(BoundArgAction::Cast(elem_type));
    } else {
      actions.push_back(
          BoundArgAction::CastAndPropagate(elem_type, /*allow_widen=*/true));
    }
  }

  return FunctionBindResult{
      .return_type = arr_type,
      .arg_actions = std::move(actions),
  };
}

Status EvalMakeArray(const LogicalType& return_type,
                     const std::vector<Vector>& arg_vecs, bool all_const,
                     size_t count, Vector* out,
                     const FunctionContext* /*ctx*/) {
  const size_t n_elems = arg_vecs.size();
  if (all_const) {
    std::vector<Value> elems;
    elems.reserve(n_elems);
    for (size_t k = 0; k < n_elems; ++k) {
      elems.push_back(arg_vecs[k].GetValue(0));
    }
    out->SetConstant(Value::MakeArray(return_type, std::move(elems)));
    return Status::Ok();
  }

  out->Reset(count);
  std::vector<Value> elems;
  elems.reserve(n_elems);
  for (size_t i = 0; i < count; ++i) {
    elems.clear();
    for (size_t k = 0; k < n_elems; ++k) {
      elems.push_back(arg_vecs[k].GetValue(i));
    }
    out->SetArray(i, elems);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. __array_subscript(arr, idx) & __array_slice(arr, lo, hi)
// -----------------------------------------------------------------------------

LogicalType HintArraySubscript(size_t arg_idx, size_t /*total_args*/,
                               const std::vector<BoundArgInfo>& bound_so_far,
                               const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 1 && !bound_so_far.empty() &&
      bound_so_far[0].type.id == TypeId::JSONB) {
    // Do not force `INT4` on JSONB subscripts so both string keys (`doc['a']`)
    // and integer indices (`doc[0]`) keep their natural types.
    return LogicalType{TypeId::INVALID};
  }
  return (arg_idx >= 1) ? LogicalType{TypeId::INT4}
                        : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveArraySubscript(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_subscript expects 2 arguments");
  }

  const LogicalType& arr_type = input.args[0].type;

  // Type-dispatched PostgreSQL 14+ JSONB subscripting (`doc['k']`, `doc[0]`):
  // redirect cleanly to `__jsonb_subscript`.
  if (arr_type.id == TypeId::JSONB) {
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
        .arg_actions = {BoundArgAction::Keep(), std::move(idx_act)},
        .redirect_scalar = std::string_view{"__jsonb_subscript"},
    };
  }

  auto idx_act =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!idx_act.ok()) {
    return idx_act.status();
  }

  LogicalType elem_type{TypeId::TEXT};
  BoundArgAction arr_act = BoundArgAction::Keep();

  if (arr_type.id == TypeId::ARRAY) {
    elem_type = arr_type.ArrayElemType();
  } else if (arr_type.id == TypeId::TEXT || arr_type.id == TypeId::SQL_NULL) {
    // Legacy `TEXT`-encoded array / PG catalog vector (`indkey`, `oidvector`).
    arr_act = BoundArgAction::Cast(LogicalType{TypeId::TEXT});
    elem_type = (input.expected_type.id != TypeId::SQL_NULL &&
                 input.expected_type.id != TypeId::INVALID)
                    ? input.expected_type
                    : LogicalType{TypeId::TEXT};
  } else {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "cannot subscript type " + arr_type.Name() +
                             " because it is not an array");
  }

  return FunctionBindResult{
      .return_type = elem_type,
      .arg_actions = {std::move(arr_act), std::move(idx_act.value())},
  };
}

Status EvalArraySubscriptRow(const LogicalType& return_type,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t idx = arg_vecs[1].GetInt4(in_idx);

  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    // 1-based -> 0-based adjustment in `int64_t` prevents signed overflow UB on
    // `idx == INT32_MIN`.
    const int64_t zero_based = static_cast<int64_t>(idx) - 1;
    if (arg_vecs[0].vector_type() == VectorType::FLAT) {
      const ListEntry entry = arg_vecs[0].GetListEntry(in_idx);
      if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= entry.length) {
        dst->SetNull(out_idx);
      } else {
        dst->CopySlotFrom(out_idx, arg_vecs[0].ListChild(),
                          entry.offset + static_cast<size_t>(zero_based));
      }
      return Status::Ok();
    }

    const Value arr_val = arg_vecs[0].GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= elems.size()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetValue(out_idx, elems[static_cast<size_t>(zero_based)]);
    }
    return Status::Ok();
  }

  // Legacy `TEXT` PG array / vector fallback.
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems, &braced);

  const int64_t zero_based =
      braced ? (static_cast<int64_t>(idx) - 1) : static_cast<int64_t>(idx);
  if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= elems.size() ||
      !elems[static_cast<size_t>(zero_based)].has_value() ||
      return_type.id == TypeId::SQL_NULL) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
  auto parsed_res = Value::ParseFromText(
      return_type, *elems[static_cast<size_t>(zero_based)], tz);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }
  dst->SetValue(out_idx, std::move(parsed_res).value());
  return Status::Ok();
}

Result<FunctionBindResult> ResolveArraySlice(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_slice expects 3 arguments");
  }

  const LogicalType& arr_type = input.args[0].type;
  if (arr_type.id == TypeId::JSONB) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "jsonb subscripting does not support slices");
  }
  if (arr_type.id != TypeId::ARRAY && arr_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "cannot subscript type " + arr_type.Name() +
                             " because it is not an array");
  }

  auto lo_act =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!lo_act.ok()) {
    return lo_act.status();
  }
  auto hi_act =
      CheckIntArg(input.func_name, input.args[2], LogicalType{TypeId::INT4});
  if (!hi_act.ok()) {
    return hi_act.status();
  }

  const LogicalType ret_type =
      (arr_type.id == TypeId::ARRAY)
          ? arr_type
          : LogicalType::Array(LogicalType{TypeId::TEXT});
  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = {BoundArgAction::Cast(ret_type), std::move(lo_act.value()),
                      std::move(hi_act.value())},
  };
}

Status EvalArraySliceRow(LogicalType return_type,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();
  const int64_t len = static_cast<int64_t>(elems.size());

  // Compute clamped 1-based inclusive bounds in `int64_t` (immune to
  // `INT32_MIN`).
  const int64_t lo = arg_vecs[1].IsNull(in_idx)
                         ? 1
                         : static_cast<int64_t>(arg_vecs[1].GetInt4(in_idx));
  const int64_t hi = arg_vecs[2].IsNull(in_idx)
                         ? len
                         : static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx));

  const int64_t start = std::max<int64_t>(1, lo);
  const int64_t end = std::min<int64_t>(len, hi);

  std::vector<Value> sliced;
  if (start <= end && len > 0) {
    sliced.reserve(static_cast<size_t>(end - start + 1));
    for (int64_t k = start; k <= end; ++k) {
      sliced.push_back(elems[static_cast<size_t>(k - 1)]);
    }
  }

  dst->SetValue(out_idx,
                Value::MakeArray(std::move(return_type), std::move(sliced)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. __array_op_any / __array_op_all(op_sym, lhs, arr) -> BOOLEAN
// -----------------------------------------------------------------------------

LogicalType HintArrayQuantifiedOp(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0) {
    return LogicalType{TypeId::TEXT};
  }
  if (arg_idx == 2 && bound_so_far.size() >= 2 &&
      bound_so_far[1].type.id != TypeId::SQL_NULL &&
      bound_so_far[1].type.id != TypeId::INVALID) {
    return LogicalType::Array(bound_so_far[1].type);
  }
  return LogicalType{TypeId::SQL_NULL};
}

Result<FunctionBindResult> ResolveArrayQuantifiedOp(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_op_any/all expects 3 arguments");
  }

  auto op_act = CheckTextArg(input.func_name, input.args[0]);
  if (!op_act.ok()) {
    return op_act.status();
  }

  LogicalType lhs_t = input.args[1].type;
  LogicalType rhs_t = input.args[2].type;
  BoundArgAction lhs_act = BoundArgAction::Keep();
  BoundArgAction rhs_act = BoundArgAction::Keep();

  // Infer untyped `$1` on either side (`x = ANY($1)` or `$1 = ANY(arr_col)`).
  if (lhs_t.id == TypeId::SQL_NULL && rhs_t.id == TypeId::ARRAY) {
    const LogicalType& elem_t = rhs_t.ArrayElemType();
    lhs_act = BoundArgAction::CastAndPropagate(elem_t, /*allow_widen=*/false);
    lhs_t = elem_t;
  } else if (rhs_t.id == TypeId::SQL_NULL && lhs_t.id != TypeId::SQL_NULL) {
    const LogicalType arr_t = LogicalType::Array(lhs_t);
    rhs_act = BoundArgAction::CastAndPropagate(arr_t, /*allow_widen=*/false);
    rhs_t = arr_t;
  }

  LogicalType cmp_elem_t = lhs_t;
  if (rhs_t.id == TypeId::ARRAY) {
    const LogicalType& elem_t = rhs_t.ArrayElemType();
    cmp_elem_t = elem_t;
    if (lhs_t.id == TypeId::TEXT && input.args[1].is_string_literal &&
        elem_t.id != TypeId::TEXT) {
      lhs_act = BoundArgAction::Cast(elem_t);
    } else if (lhs_t != elem_t && lhs_t.id != TypeId::SQL_NULL &&
               elem_t.id != TypeId::SQL_NULL) {
      const LogicalType common = CommonSuperType(lhs_t, elem_t);
      if (common.id == TypeId::INVALID) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: " + lhs_t.Name() +
                                 " ANY(" + rhs_t.Name() + ")");
      }
      lhs_act.target_type = common;
      rhs_act.target_type = LogicalType::Array(common);
      cmp_elem_t = common;
    }
  } else if (rhs_t.id == TypeId::TEXT || rhs_t.id == TypeId::SQL_NULL) {
    // Legacy `TEXT`-encoded array fallback.
    rhs_act = BoundArgAction::Cast(LogicalType{TypeId::TEXT});
  } else {
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "op ANY/ALL (array) requires array on right side, got " + rhs_t.Name());
  }

  // Guard non-hashable / non-orderable element types (e.g. `JSONPATH`,
  // `JSONPATH[]`, or `STRUCT` containing `JSONPATH`) so runtime never calls
  // `CompareNonNullPgValues` on them.
  if (cmp_elem_t.id != TypeId::SQL_NULL && cmp_elem_t.id != TypeId::INVALID) {
    bool is_order_op = false;
    std::string op_sym = "=";
    if (input.args[0].const_value.has_value() &&
        !input.args[0].const_value->IsNull() &&
        input.args[0].const_value->Type().id == TypeId::TEXT) {
      op_sym = input.args[0].const_value->GetText();
      is_order_op =
          (op_sym == "<" || op_sym == "<=" || op_sym == ">" || op_sym == ">=");
    }
    if (!cmp_elem_t.IsHashable() ||
        (is_order_op && !cmp_elem_t.IsOrderable())) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator does not exist: " + lhs_t.Name() + " " +
                               op_sym + " ANY/ALL(" + rhs_t.Name() + ")");
    }
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {std::move(op_act.value()), std::move(lhs_act),
                      std::move(rhs_act)},
  };
}

template <bool IsAll>
Status EvalArrayQuantifiedRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  BinaryOp cmp_op = BinaryOp::EQ;
  if (!ParseArrayElementOp(arg_vecs[0].GetText(in_idx), &cmp_op)) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "unsupported operator '" +
                             std::string(arg_vecs[0].GetText(in_idx)) +
                             "' in ANY/ALL");
  }

  if (arg_vecs[2].type().id == TypeId::ARRAY) {
    const Value arr_val = arg_vecs[2].GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    if (elems.empty()) {
      // SQL semantics: empty array yields TRUE for ALL and FALSE for ANY even
      // when LHS is NULL.
      dst->SetBool(out_idx, IsAll);
      return Status::Ok();
    }
    if (arg_vecs[1].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }

    const Value lhs = arg_vecs[1].GetValue(in_idx);
    bool saw_null = false;
    for (const Value& elem : elems) {
      if (elem.IsNull()) {
        saw_null = true;
        continue;
      }
      bool matched = false;
      if (Status st = CompareArrayElementValues(cmp_op, lhs, elem, &matched);
          !st.ok()) {
        return st;
      }
      if (!IsAll && matched) {
        dst->SetBool(out_idx, true);
        return Status::Ok();
      }
      if (IsAll && !matched) {
        dst->SetBool(out_idx, false);
        return Status::Ok();
      }
    }

    if (saw_null) {
      dst->SetNull(out_idx);
    } else {
      dst->SetBool(out_idx, IsAll);
    }
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback.
  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[2].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetBool(out_idx, IsAll);
    return Status::Ok();
  }
  if (arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value lhs = arg_vecs[1].GetValue(in_idx);
  bool saw_null = false;
  for (const auto& elem_opt : elems) {
    if (!elem_opt.has_value()) {
      saw_null = true;
      continue;
    }
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    auto rhs_res = Value::ParseFromText(lhs.Type(), *elem_opt, tz);
    if (!rhs_res.ok()) {
      return rhs_res.status();
    }
    bool matched = false;
    if (Status st =
            CompareArrayElementValues(cmp_op, lhs, rhs_res.value(), &matched);
        !st.ok()) {
      return st;
    }
    if (!IsAll && matched) {
      dst->SetBool(out_idx, true);
      return Status::Ok();
    }
    if (IsAll && !matched) {
      dst->SetBool(out_idx, false);
      return Status::Ok();
    }
  }

  if (saw_null) {
    dst->SetNull(out_idx);
  } else {
    dst->SetBool(out_idx, IsAll);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 4. Set Predicates: array_contains (@>), array_contained_by (<@),
//    array_overlap (&&)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveArraySetPredicate(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }
  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[1]);
      !st.ok()) {
    return st;
  }

  const LogicalType ea = (input.args[0].type.id == TypeId::ARRAY)
                             ? input.args[0].type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  const LogicalType eb = (input.args[1].type.id == TypeId::ARRAY)
                             ? input.args[1].type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  auto unified_res = UnifyArrayElementType(input.func_name, ea, eb, false);
  if (!unified_res.ok()) {
    return unified_res.status();
  }
  if (unified_res.value().id != TypeId::SQL_NULL &&
      !unified_res.value().IsHashable()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "could not identify an equality operator for type {}",
                          unified_res.value().Name());
  }

  const LogicalType arr_t = LogicalType::Array(unified_res.value());
  const bool prop_a = (input.args[0].type.id == TypeId::SQL_NULL &&
                       input.args[1].type.id != TypeId::SQL_NULL);
  const bool prop_b = (input.args[1].type.id == TypeId::SQL_NULL &&
                       input.args[0].type.id != TypeId::SQL_NULL);

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {prop_a ? BoundArgAction::CastAndPropagate(arr_t, false)
                             : BoundArgAction::Cast(arr_t),
                      prop_b ? BoundArgAction::CastAndPropagate(arr_t, false)
                             : BoundArgAction::Cast(arr_t)},
  };
}

enum class ArraySetPredKind { CONTAINS, CONTAINED_BY, OVERLAP };

template <ArraySetPredKind Kind>
Status EvalArraySetPredRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value lv = arg_vecs[0].GetValue(in_idx);
  const Value rv = arg_vecs[1].GetValue(in_idx);

  if constexpr (Kind == ArraySetPredKind::OVERLAP) {
    // PG `&&`: TRUE iff there exists a non-NULL element present in both arrays.
    for (const Value& le : lv.GetArray()) {
      if (le.IsNull()) {
        continue;
      }
      for (const Value& re : rv.GetArray()) {
        if (!re.IsNull() && CompareNonNullPgValues(le, re) == 0) {
          dst->SetBool(out_idx, true);
          return Status::Ok();
        }
      }
    }
    dst->SetBool(out_idx, false);
    return Status::Ok();
  } else {
    const auto& container =
        (Kind == ArraySetPredKind::CONTAINS) ? lv.GetArray() : rv.GetArray();
    const auto& probe =
        (Kind == ArraySetPredKind::CONTAINS) ? rv.GetArray() : lv.GetArray();
    for (const Value& pe : probe) {
      if (pe.IsNull()) {
        dst->SetBool(out_idx, false);
        return Status::Ok();
      }
      bool found = false;
      for (const Value& ce : container) {
        if (!ce.IsNull() && CompareNonNullPgValues(ce, pe) == 0) {
          found = true;
          break;
        }
      }
      if (!found) {
        dst->SetBool(out_idx, false);
        return Status::Ok();
      }
    }
    dst->SetBool(out_idx, true);
    return Status::Ok();
  }
}

}  // namespace

void RegisterArrayOpsBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "__make_array",
      .explain_name = "ARRAY",
      .aliases = {},
      .min_args = 0,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintMakeArray,
      .resolve = &ResolveMakeArray,
      .eval = &EvalMakeArray,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_subscript",
      .explain_name = "array_subscript",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArraySubscript,
      .resolve = &ResolveArraySubscript,
      .eval = &RunScalarRowLoop<&EvalArraySubscriptRow>,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_slice",
      .explain_name = "array_slice",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArraySubscript,
      .resolve = &ResolveArraySlice,
      .eval = &RunScalarRowLoop<&EvalArraySliceRow>,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_op_any",
      .explain_name = "array_op_any",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayQuantifiedOp,
      .resolve = &ResolveArrayQuantifiedOp,
      .eval = &RunScalarRowLoop<&EvalArrayQuantifiedRow<false>>,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_op_all",
      .explain_name = "array_op_all",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayQuantifiedOp,
      .resolve = &ResolveArrayQuantifiedOp,
      .eval = &RunScalarRowLoop<&EvalArrayQuantifiedRow<true>>,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_contains",
      .explain_name = "array_contains",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayOfArg0,
      .resolve = &ResolveArraySetPredicate,
      .eval =
          &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::CONTAINS>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_contained_by",
      .explain_name = "array_contained_by",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayOfArg0,
      .resolve = &ResolveArraySetPredicate,
      .eval = &RunScalarRowLoop<
          &EvalArraySetPredRow<ArraySetPredKind::CONTAINED_BY>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_overlap",
      .explain_name = "array_overlap",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayOfArg0,
      .resolve = &ResolveArraySetPredicate,
      .eval =
          &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::OVERLAP>>,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
