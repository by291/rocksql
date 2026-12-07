// =============================================================================
// execution/functions/array_kernels.cpp — Built-In Array & Struct Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/text_utils.hpp"
#include "common/value.hpp"
#include "common/value_compare.hpp"
#include "execution/functions/function_eval_helpers.hpp"
#include "function/function_registry.hpp"

namespace rocksql::exec_function_detail {
namespace {

using function_detail::RunScalarRowLoop;

constexpr int32_t kMaxArrayFillLength = 1000000;

// -----------------------------------------------------------------------------
// Shared Array Element Comparison & Typing Helpers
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

// PG `IS NOT DISTINCT FROM` equality between two possibly-NULL values of
// matching type (used by `array_position`, `array_positions`, `array_remove`,
// and `array_replace`).
bool ValuesNotDistinct(const Value& a, const Value& b) noexcept {
  if (a.IsNull() && b.IsNull()) {
    return true;
  }
  if (a.IsNull() || b.IsNull()) {
    return false;
  }
  return CompareNonNullPgValues(a, b) == 0;
}

// Resolves a unified element type across an array operand and an element
// operand (or two element operands), handling untyped `SQL_NULL` and bare
std::optional<int32_t> ComputeArrayDimLength(const Value& arr_val,
                                             int32_t dim) noexcept {
  if (dim < 1 || arr_val.IsNull() || arr_val.Type().id != TypeId::ARRAY) {
    return std::nullopt;
  }

  const Value* cur = &arr_val;
  for (int32_t d = 1; d < dim; ++d) {
    const auto& elems = cur->GetArray();
    if (elems.empty()) {
      return std::nullopt;
    }
    const Value* next = nullptr;
    for (const Value& e : elems) {
      if (!e.IsNull() && e.Type().id == TypeId::ARRAY) {
        next = &e;
        break;
      }
    }
    if (next == nullptr) {
      return std::nullopt;
    }
    cur = next;
  }

  const auto& elems = cur->GetArray();
  if (elems.empty()) {
    return std::nullopt;
  }
  return static_cast<int32_t>(elems.size());
}

// Counts total leaf elements recursively across nested `ARRAY<ARRAY<...>>`.
int64_t CountArrayCardinality(const Value& arr_val) noexcept {
  if (arr_val.IsNull() || arr_val.Type().id != TypeId::ARRAY) {
    return 0;
  }
  const auto& elems = arr_val.GetArray();
  if (arr_val.Type().ArrayElemType().id != TypeId::ARRAY) {
    return static_cast<int64_t>(elems.size());
  }
  int64_t total = 0;
  for (const Value& e : elems) {
    total += CountArrayCardinality(e);
  }
  return total;
}

// Appends flattened leaf elements of `arr_val` into `joined` separated by
// `delim` (PostgreSQL `array_to_string` semantics).
void FlattenArrayToString(const Value& arr_val, std::string_view delim,
                          bool has_null_str, std::string_view null_str,
                          const TimeZoneSpec* tz, bool* first,
                          std::string* joined) {
  const auto& elems = arr_val.GetArray();
  const bool nested_array =
      (arr_val.Type().ArrayElemType().id == TypeId::ARRAY);
  for (const Value& e : elems) {
    if (e.IsNull()) {
      if (!has_null_str) {
        continue;
      }
      if (!*first) {
        joined->append(delim);
      }
      *first = false;
      joined->append(null_str);
      continue;
    }
    if (nested_array) {
      FlattenArrayToString(e, delim, has_null_str, null_str, tz, first, joined);
    } else {
      if (!*first) {
        joined->append(delim);
      }
      *first = false;
      joined->append(e.ToPgText(tz));
    }
  }
}

// -----------------------------------------------------------------------------
// 1. Internal Constructor: __make_array(e1, e2, ...) -> ARRAY<T>
// -----------------------------------------------------------------------------
Status EvalMakeArray(const BoundScalarFuncExpr& sf,
                     const std::vector<Vector>& arg_vecs, bool all_const,
                     size_t count, Vector* out, const ExecContext* /*ctx*/) {
  const size_t n_elems = arg_vecs.size();
  if (all_const) {
    std::vector<Value> elems;
    elems.reserve(n_elems);
    for (size_t k = 0; k < n_elems; ++k) {
      elems.push_back(arg_vecs[k].GetValue(0));
    }
    out->SetConstant(Value::MakeArray(sf.return_type, std::move(elems)));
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
// 2. Internal Constructors: __row_expr / __make_struct & Public struct_pack
// -----------------------------------------------------------------------------

Status EvalMakeStruct(const BoundScalarFuncExpr& sf,
                      const std::vector<Vector>& arg_vecs, bool all_const,
                      size_t count, Vector* out, const ExecContext* /*ctx*/) {
  const size_t n_fields = arg_vecs.size();
  if (all_const) {
    std::vector<Value> fields;
    fields.reserve(n_fields);
    for (size_t f = 0; f < n_fields; ++f) {
      fields.push_back(arg_vecs[f].GetValue(0));
    }
    out->SetConstant(Value::MakeStruct(sf.return_type, std::move(fields)));
    return Status::Ok();
  }

  out->Reset(count);
  std::vector<Value> fields;
  fields.reserve(n_fields);
  for (size_t i = 0; i < count; ++i) {
    fields.clear();
    for (size_t f = 0; f < n_fields; ++f) {
      fields.push_back(arg_vecs[f].GetValue(i));
    }
    out->SetStruct(i, fields);
  }
  return Status::Ok();
}
Status EvalStructField(const BoundScalarFuncExpr& /*sf*/,
                       const std::vector<Vector>& arg_vecs, bool all_const,
                       size_t count, Vector* out, const ExecContext* /*ctx*/) {
  if (arg_vecs.size() != 2 || arg_vecs[1].IsNull(0)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field: invalid arguments");
  }
  const int32_t field_idx = arg_vecs[1].GetInt4(0);
  if (field_idx < 0 ||
      arg_vecs[0].type().id != TypeId::STRUCT ||
      static_cast<size_t>(field_idx) >= arg_vecs[0].type().StructFields().size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field: field index out of bounds");
  }

  if (all_const) {
    if (arg_vecs[0].IsNull(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }
    const Value sv = arg_vecs[0].GetValue(0);
    out->SetConstant(sv.GetStruct()[static_cast<size_t>(field_idx)]);
    return Status::Ok();
  }

  out->ProjectStructField(arg_vecs[0], static_cast<size_t>(field_idx), count);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 4. __array_subscript(arr, idx) & __array_slice(arr, lo, hi)
// -----------------------------------------------------------------------------
Status EvalArraySubscriptRow(const BoundScalarFuncExpr& sf,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* ctx) {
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
      sf.return_type.id == TypeId::SQL_NULL) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
  auto parsed_res = Value::ParseFromText(
      sf.return_type, *elems[static_cast<size_t>(zero_based)], tz);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }
  dst->SetValue(out_idx, std::move(parsed_res).value());
  return Status::Ok();
}
Status EvalArraySliceRow(const BoundScalarFuncExpr& sf,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();
  const int64_t len = static_cast<int64_t>(elems.size());

  // Compute clamped 1-based inclusive bounds in `int64_t` (immune to INT32_MIN).
  const int64_t lo =
      arg_vecs[1].IsNull(in_idx) ? 1 : static_cast<int64_t>(arg_vecs[1].GetInt4(in_idx));
  const int64_t hi =
      arg_vecs[2].IsNull(in_idx) ? len : static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx));

  const int64_t start = std::max<int64_t>(1, lo);
  const int64_t end = std::min<int64_t>(len, hi);

  std::vector<Value> sliced;
  if (start <= end && len > 0) {
    sliced.reserve(static_cast<size_t>(end - start + 1));
    for (int64_t k = start; k <= end; ++k) {
      sliced.push_back(elems[static_cast<size_t>(k - 1)]);
    }
  }

  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(sliced)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 5. __array_op_any / __array_op_all(op_sym, lhs, arr) -> BOOLEAN
// -----------------------------------------------------------------------------
template <bool IsAll>
Status EvalArrayQuantifiedRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* ctx) {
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
// 6. Introspection Functions: array_length, array_upper, array_lower,
//    cardinality, array_ndims, array_dims
// -----------------------------------------------------------------------------
template <bool ReturnLower>
Status EvalArrayDimLengthRow(const BoundScalarFuncExpr& /*sf*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t dim = arg_vecs[1].GetInt4(in_idx);
  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    auto len_opt = ComputeArrayDimLength(arg_vecs[0].GetValue(in_idx), dim);
    if (!len_opt.has_value()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetInt4(out_idx, ReturnLower ? 1 : *len_opt);
    }
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback (`array_upper`).
  if (dim != 1) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, ReturnLower ? 1 : static_cast<int32_t>(elems.size()));
  }
  return Status::Ok();
}
Status EvalCardinalityRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const int64_t total = CountArrayCardinality(arg_vecs[0].GetValue(in_idx));
  if (total > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "array cardinality exceeds int32 range");
  }
  dst->SetInt4(out_idx, static_cast<int32_t>(total));
  return Status::Ok();
}

Status EvalArrayNdimsRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const Value val = arg_vecs[0].GetValue(in_idx);
  int32_t ndims = 0;
  for (int32_t d = 1; d <= static_cast<int32_t>(LogicalType::kMaxNestingDepth);
       ++d) {
    if (!ComputeArrayDimLength(val, d).has_value()) {
      break;
    }
    ndims = d;
  }
  if (ndims == 0) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, ndims);
  }
  return Status::Ok();
}

Status EvalArrayDimsRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const Value val = arg_vecs[0].GetValue(in_idx);
  std::string out;
  for (int32_t d = 1; d <= static_cast<int32_t>(LogicalType::kMaxNestingDepth);
       ++d) {
    auto len_opt = ComputeArrayDimLength(val, d);
    if (!len_opt.has_value()) {
      break;
    }
    out.append("[1:");
    out.append(std::to_string(*len_opt));
    out.push_back(']');
  }
  if (out.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, out);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. String Conversion: array_to_string & string_to_array
// -----------------------------------------------------------------------------
Status EvalArrayToStringRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view delim = arg_vecs[1].GetText(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    std::string joined;
    bool first = true;
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    FlattenArrayToString(arg_vecs[0].GetValue(in_idx), delim, has_null_str,
                         null_str, tz, &first, &joined);
    dst->SetText(out_idx, joined);
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback.
  const std::string_view raw_arr = arg_vecs[0].GetText(in_idx);
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(raw_arr, &elems, &braced);
  if (!braced) {
    dst->SetText(out_idx, raw_arr);
    return Status::Ok();
  }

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
Status EvalStringToArrayRow(const BoundScalarFuncExpr& sf,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view str = arg_vecs[0].GetText(in_idx);
  const bool delim_is_null = arg_vecs[1].IsNull(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  std::vector<Value> elems;
  auto push_seg = [&](std::string_view seg) {
    if (has_null_str && seg == null_str) {
      elems.push_back(Value::Null(LogicalType{TypeId::TEXT}));
    } else {
      elems.push_back(Value::MakeText(std::string(seg)));
    }
  };

  if (str.empty()) {
    dst->SetValue(out_idx, Value::MakeArray(sf.return_type, {}));
    return Status::Ok();
  }

  if (delim_is_null) {
    // PG: NULL delimiter splits into individual UTF-8 characters.
    size_t i = 0;
    while (i < str.size()) {
      const unsigned char c = static_cast<unsigned char>(str[i]);
      size_t char_len = 1;
      if ((c & 0xE0) == 0xC0) {
        char_len = 2;
      } else if ((c & 0xF0) == 0xE0) {
        char_len = 3;
      } else if ((c & 0xF8) == 0xF0) {
        char_len = 4;
      }
      char_len = std::min(char_len, str.size() - i);
      push_seg(str.substr(i, char_len));
      i += char_len;
    }
  } else {
    const std::string_view delim = arg_vecs[1].GetText(in_idx);
    if (delim.empty()) {
      push_seg(str);
    } else {
      size_t pos = 0;
      while (true) {
        const size_t found = str.find(delim, pos);
        if (found == std::string_view::npos) {
          push_seg(str.substr(pos));
          break;
        }
        push_seg(str.substr(pos, found - pos));
        pos = found + delim.size();
      }
    }
  }

  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(elems)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 8. Concatenation & Mutation: array_append, array_prepend, array_cat,
//    array_remove, array_replace, array_fill, trim_array
// -----------------------------------------------------------------------------
template <bool IsPrepend>
Status EvalArrayAppendPrependRow(const BoundScalarFuncExpr& sf,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const ExecContext* /*ctx*/) {
  const size_t arr_idx = IsPrepend ? 1 : 0;
  const size_t elem_idx = IsPrepend ? 0 : 1;

  const Value elem_val = arg_vecs[elem_idx].GetValue(in_idx);
  if (arg_vecs[arr_idx].IsNull(in_idx)) {
    std::vector<Value> single;
    single.push_back(elem_val);
    dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(single)));
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[arr_idx].GetValue(in_idx);
  const auto& src = arr_val.GetArray();
  std::vector<Value> out_elems;
  out_elems.reserve(src.size() + 1);
  if constexpr (IsPrepend) {
    out_elems.push_back(elem_val);
    out_elems.insert(out_elems.end(), src.begin(), src.end());
  } else {
    out_elems.insert(out_elems.end(), src.begin(), src.end());
    out_elems.push_back(elem_val);
  }
  dst->SetValue(out_idx,
                Value::MakeArray(sf.return_type, std::move(out_elems)));
  return Status::Ok();
}
Status EvalArrayCatRow(const BoundScalarFuncExpr& sf,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const ExecContext* /*ctx*/) {
  const bool a_null = arg_vecs[0].IsNull(in_idx);
  const bool b_null = arg_vecs[1].IsNull(in_idx);
  if (a_null && b_null) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (a_null) {
    dst->SetValue(out_idx, arg_vecs[1].GetValue(in_idx));
    return Status::Ok();
  }
  if (b_null) {
    dst->SetValue(out_idx, arg_vecs[0].GetValue(in_idx));
    return Status::Ok();
  }

  const Value av = arg_vecs[0].GetValue(in_idx);
  const Value bv = arg_vecs[1].GetValue(in_idx);
  std::vector<Value> elems;
  elems.reserve(av.GetArray().size() + bv.GetArray().size());
  elems.insert(elems.end(), av.GetArray().begin(), av.GetArray().end());
  elems.insert(elems.end(), bv.GetArray().begin(), bv.GetArray().end());
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(elems)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 9. Search & Edit: array_position, array_positions, array_remove,
//    array_replace, array_fill, trim_array
// -----------------------------------------------------------------------------
Status EvalArrayPositionRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) ||
      (arg_vecs.size() == 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t start_1based =
      (arg_vecs.size() == 3)
          ? std::max<int64_t>(1, static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx)))
          : 1;
  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value needle = arg_vecs[1].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();

  for (size_t i = static_cast<size_t>(start_1based - 1); i < elems.size();
       ++i) {
    if (ValuesNotDistinct(elems[i], needle)) {
      dst->SetInt4(out_idx, static_cast<int32_t>(i + 1));
      return Status::Ok();
    }
  }

  dst->SetNull(out_idx);
  return Status::Ok();
}
Status EvalArrayPositionsRow(const BoundScalarFuncExpr& sf,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value needle = arg_vecs[1].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();

  std::vector<Value> positions;
  for (size_t i = 0; i < elems.size(); ++i) {
    if (ValuesNotDistinct(elems[i], needle)) {
      positions.push_back(Value::MakeInt4(static_cast<int32_t>(i + 1)));
    }
  }
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(positions)));
  return Status::Ok();
}
Status EvalArrayRemoveRow(const BoundScalarFuncExpr& sf,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value target = arg_vecs[1].GetValue(in_idx);
  std::vector<Value> kept;
  for (const Value& e : arr_val.GetArray()) {
    if (!ValuesNotDistinct(e, target)) {
      kept.push_back(e);
    }
  }
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(kept)));
  return Status::Ok();
}
Status EvalArrayReplaceRow(const BoundScalarFuncExpr& sf,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value from_val = arg_vecs[1].GetValue(in_idx);
  const Value to_val = arg_vecs[2].GetValue(in_idx);
  std::vector<Value> out_elems;
  out_elems.reserve(arr_val.GetArray().size());
  for (const Value& e : arr_val.GetArray()) {
    out_elems.push_back(ValuesNotDistinct(e, from_val) ? to_val : e);
  }
  dst->SetValue(out_idx,
                Value::MakeArray(sf.return_type, std::move(out_elems)));
  return Status::Ok();
}
Status EvalArrayFillRow(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[1].IsNull(in_idx)) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "dimension array must not be null");
  }

  const Value dims_val = arg_vecs[1].GetValue(in_idx);
  const auto& dims = dims_val.GetArray();
  if (dims.empty()) {
    dst->SetValue(out_idx, Value::MakeArray(sf.return_type, {}));
    return Status::Ok();
  }
  if (dims.size() > 1) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "multi-dimensional array_fill is not supported");
  }
  if (dims[0].IsNull()) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "dimension values cannot be null");
  }

  const int32_t len = dims[0].GetInt4();
  if (len < 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "array_fill dimension length cannot be negative");
  }
  if (len > kMaxArrayFillLength) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array_fill length {} exceeds maximum {}", len,
                          kMaxArrayFillLength);
  }

  const Value elem = arg_vecs[0].GetValue(in_idx);
  std::vector<Value> out_elems(static_cast<size_t>(len), elem);
  dst->SetValue(out_idx,
                Value::MakeArray(sf.return_type, std::move(out_elems)));
  return Status::Ok();
}
Status EvalTrimArrayRow(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const auto& src = arr_val.GetArray();
  const int32_t n = arg_vecs[1].GetInt4(in_idx);
  if (n < 0 || static_cast<size_t>(n) > src.size()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "number of elements to trim ({}) must be between 0 "
                          "and {}",
                          n, src.size());
  }

  const size_t keep = src.size() - static_cast<size_t>(n);
  std::vector<Value> trimmed(src.begin(), src.begin() + static_cast<ptrdiff_t>(keep));
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(trimmed)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 10. Set Predicates: array_contains (@>), array_contained_by (<@),
//     array_overlap (&&)
// -----------------------------------------------------------------------------
enum class ArraySetPredKind { CONTAINS, CONTAINED_BY, OVERLAP };

template <ArraySetPredKind Kind>
Status EvalArraySetPredRow(const BoundScalarFuncExpr& /*sf*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* /*ctx*/) {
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

void AttachArrayKernels(FunctionRegistry& registry) {
  registry.AttachScalarKernel("__make_array", &EvalMakeArray);
  registry.AttachScalarKernel("__row_expr", &EvalMakeStruct);
  registry.AttachScalarKernel("__make_struct", &EvalMakeStruct);
  registry.AttachScalarKernel("__struct_field_by_name", &EvalStructField);
  registry.AttachScalarKernel("__struct_field", &EvalStructField);
  registry.AttachScalarKernel("__array_subscript",
                              &RunScalarRowLoop<&EvalArraySubscriptRow>);
  registry.AttachScalarKernel("__array_slice",
                              &RunScalarRowLoop<&EvalArraySliceRow>);
  registry.AttachScalarKernel(
      "__array_op_any", &RunScalarRowLoop<&EvalArrayQuantifiedRow<false>>);
  registry.AttachScalarKernel(
      "__array_op_all", &RunScalarRowLoop<&EvalArrayQuantifiedRow<true>>);

  registry.AttachScalarKernel("struct_pack", &EvalMakeStruct);
  registry.AttachScalarKernel(
      "array_length", &RunScalarRowLoop<&EvalArrayDimLengthRow<false>>);
  registry.AttachScalarKernel(
      "array_upper", &RunScalarRowLoop<&EvalArrayDimLengthRow<false>>);
  registry.AttachScalarKernel(
      "array_lower", &RunScalarRowLoop<&EvalArrayDimLengthRow<true>>);
  registry.AttachScalarKernel("cardinality",
                              &RunScalarRowLoop<&EvalCardinalityRow>);
  registry.AttachScalarKernel("array_ndims",
                              &RunScalarRowLoop<&EvalArrayNdimsRow>);
  registry.AttachScalarKernel("array_dims",
                              &RunScalarRowLoop<&EvalArrayDimsRow>);
  registry.AttachScalarKernel("array_to_string",
                              &RunScalarRowLoop<&EvalArrayToStringRow>);
  registry.AttachScalarKernel("string_to_array",
                              &RunScalarRowLoop<&EvalStringToArrayRow>);
  registry.AttachScalarKernel(
      "array_append", &RunScalarRowLoop<&EvalArrayAppendPrependRow<false>>);
  registry.AttachScalarKernel(
      "array_prepend", &RunScalarRowLoop<&EvalArrayAppendPrependRow<true>>);
  registry.AttachScalarKernel("array_cat", &RunScalarRowLoop<&EvalArrayCatRow>);
  registry.AttachScalarKernel("array_position",
                              &RunScalarRowLoop<&EvalArrayPositionRow>);
  registry.AttachScalarKernel("array_positions",
                              &RunScalarRowLoop<&EvalArrayPositionsRow>);
  registry.AttachScalarKernel("array_remove",
                              &RunScalarRowLoop<&EvalArrayRemoveRow>);
  registry.AttachScalarKernel("array_replace",
                              &RunScalarRowLoop<&EvalArrayReplaceRow>);
  registry.AttachScalarKernel("array_fill",
                              &RunScalarRowLoop<&EvalArrayFillRow>);
  registry.AttachScalarKernel("trim_array",
                              &RunScalarRowLoop<&EvalTrimArrayRow>);
  registry.AttachScalarKernel(
      "array_contains",
      &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::CONTAINS>>);
  registry.AttachScalarKernel(
      "array_contained_by",
      &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::CONTAINED_BY>>);
  registry.AttachScalarKernel(
      "array_overlap",
      &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::OVERLAP>>);
}

}  // namespace rocksql::exec_function_detail
