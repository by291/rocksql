// =============================================================================
// function/array_functions.cpp — PostgreSQL Array Functions & Internal Ops
// =============================================================================
//
// Co-locates binding, metadata, and vectorized execution for SQL array
// built-ins (`array_upper`, `array_to_string`) and parser-desugared array
// operators (`__array_subscript`, `__array_op_any`, `__array_op_all`).
//
// Uses `common/text_utils.hpp` for PostgreSQL `{a,b,"c"}` / vector parsing and
// POSIX regex matching, and `execution/tuple_utils.hpp` (`CompareNonNullPgValues`)
// for total-order scalar comparisons across all RockSQL scalar types.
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

#include "common/text_utils.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Array Element Comparison Helpers (for `x op ANY/ALL(array)`)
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

// Evaluates a single comparison or regex operator between two non-NULL scalar
// `Value`s of identical `TypeId`, delegating ordering to `CompareNonNullPgValues`.
Status CompareArrayScalarValues(BinaryOp op, const Value& lhs, const Value& rhs,
                                bool* out_bool) {
  if (lhs.Type().id == TypeId::TEXT &&
      (op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
       op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH)) {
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
// array_upper(array_text, dim) -> INT4
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindArrayUpper(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_upper expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  auto dim_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!dim_res.ok()) {
    return dim_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr_res.value()));
  args.push_back(std::move(dim_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, std::move(args));
}

Status EvalArrayUpperRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // RockSQL arrays are 1-dimensional; any dimension != 1 yields NULL.
  if (arg_vecs[1].GetInt4(in_idx) != 1) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, static_cast<int32_t>(elems.size()));
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// array_to_string(array_text, delimiter [, null_str]) -> TEXT
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindArrayToString(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_to_string expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  for (const auto& a : fc.args) {
    auto res = BindTextArg(fc.func_name, *a, ctx);
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalArrayToStringRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view raw_arr = arg_vecs[0].GetText(in_idx);
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(raw_arr, &elems, &braced);
  if (!braced) {
    dst->SetText(out_idx, raw_arr);
    return Status::Ok();
  }

  const std::string_view delim = arg_vecs[1].GetText(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  std::string joined;
  bool first = true;
  for (const auto& elem : elems) {
    if (!elem.has_value() && !has_null_str) {
      continue;
    }
    if (!first) {
      joined.append(delim);
    }
    first = false;
    joined.append(elem.has_value() ? *elem : null_str);
  }

  dst->SetText(out_idx, joined);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// __array_subscript(array_text, idx) -> contextual element type (default TEXT)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindArraySubscript(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type) {
  if (fc.args.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_subscript expects 2 arguments");
  }

  auto arr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  auto idx_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!idx_res.ok()) {
    return idx_res.status();
  }

  const LogicalType elem_type = (expected_type.id != TypeId::SQL_NULL &&
                                 expected_type.id != TypeId::INVALID)
                                    ? expected_type
                                    : LogicalType{TypeId::TEXT};

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr_res.value()));
  args.push_back(std::move(idx_res.value()));
  return MakeScalarFunc(self, elem_type, std::move(args));
}

Status EvalArraySubscriptRow(const BoundScalarFuncExpr& sf,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t idx = arg_vecs[1].GetInt4(in_idx);
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems, &braced);

  // Perform 1-based -> 0-based index adjustment in `int64_t` so
  // `idx == INT32_MIN` cannot trigger signed 32-bit overflow UB.
  const int64_t zero_based =
      braced ? (static_cast<int64_t>(idx) - 1) : static_cast<int64_t>(idx);
  if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= elems.size() ||
      !elems[static_cast<size_t>(zero_based)].has_value() ||
      sf.return_type.id == TypeId::SQL_NULL) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto parsed_res = Value::ParseFromText(
      sf.return_type, *elems[static_cast<size_t>(zero_based)]);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }

  dst->SetValue(out_idx, std::move(parsed_res).value());
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// __array_op_any / __array_op_all(op_sym, lhs, array_text) -> BOOLEAN
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindArrayQuantifiedOp(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_op_any/all expects 3 arguments");
  }

  auto op_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!op_res.ok()) {
    return op_res.status();
  }
  auto lhs_res = binder_detail::BindExpr(*fc.args[1], ctx);
  if (!lhs_res.ok()) {
    return lhs_res.status();
  }
  auto rhs_res = BindTextArg(fc.func_name, *fc.args[2], ctx);
  if (!rhs_res.ok()) {
    return rhs_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(op_res.value()));
  args.push_back(std::move(lhs_res.value()));
  args.push_back(std::move(rhs_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

template <bool IsAll>
Status EvalArrayQuantifiedRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  BinaryOp cmp_op = BinaryOp::EQ;
  if (!ParseArrayElementOp(arg_vecs[0].GetText(in_idx), &cmp_op)) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "unsupported operator '" + std::string(arg_vecs[0].GetText(in_idx)) +
            "' in ANY/ALL");
  }

  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[2].GetText(in_idx), &elems);
  if (elems.empty()) {
    // SQL semantics: empty array yields TRUE for ALL and FALSE for ANY, even
    // when the left-hand scalar is NULL.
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

    auto rhs_res = Value::ParseFromText(lhs.Type(), *elem_opt);
    if (!rhs_res.ok()) {
      return rhs_res.status();
    }

    bool matched = false;
    Status st = CompareArrayScalarValues(cmp_op, lhs, rhs_res.value(), &matched);
    if (!st.ok()) {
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
// __make_pg_array(elem1, elem2, ...) -> TEXT (`{e1,e2,...}`)
// -----------------------------------------------------------------------------
// Parser desugaring target for PostgreSQL `ARRAY[e1, e2, ...]` expressions.
// Serializes each element into canonical PostgreSQL text-array syntax so
// `ARRAY['a', 'b']` composes seamlessly with JSONB path/key operators (`#>`,
// `#>>`, `?|`, `?&`, `#-`, `jsonb_set`), `array_to_string`, `array_upper`, and
// `= ANY(ARRAY[...])`.

Result<std::unique_ptr<BoundExpr>> BindMakePgArray(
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

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalMakePgArrayRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  std::string out;
  out.push_back('{');

  for (size_t i = 0; i < arg_vecs.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }

    if (arg_vecs[i].IsNull(in_idx)) {
      out.append("NULL");
      continue;
    }

    const Value val = arg_vecs[i].GetValue(in_idx);
    text_utils::FormatPgArrayElement(val.ToPgText(), &out);
  }

  out.push_back('}');
  dst->SetText(out_idx, out);
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterArrayFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "array_upper",
      .explain_name = "array_upper",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayUpper,
      .eval = &RunScalarRowLoop<&EvalArrayUpperRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_to_string",
      .explain_name = "array_to_string",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayToString,
      .eval = &RunScalarRowLoop<&EvalArrayToStringRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_subscript",
      .explain_name = "array_subscript",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArraySubscript,
      .eval = &RunScalarRowLoop<&EvalArraySubscriptRow>,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_op_any",
      .explain_name = "array_op_any",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayQuantifiedOp,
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
      .bind = &BindArrayQuantifiedOp,
      .eval = &RunScalarRowLoop<&EvalArrayQuantifiedRow<true>>,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__make_pg_array",
      .explain_name = "ARRAY",
      .aliases = {},
      .min_args = 0,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakePgArray,
      .eval = &RunScalarRowLoop<&EvalMakePgArrayRow>,
      .is_internal = true,
  });
}

}  // namespace rocksql::function_detail
