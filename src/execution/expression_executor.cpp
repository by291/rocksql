// =============================================================================
// execution/expression_executor.cpp — Core Vectorized Expression Evaluation
// =============================================================================
//
// Dispatches `ExpressionExecutor::Evaluate` and `ExpressionExecutor::Select`
// across columnar `DataChunk` batches (`FLAT`, `CONSTANT`, and `DICTIONARY`
// vectors) with flat, direct per-row loops (no per-row virtual dispatch).
//
// Modular Layout (private helpers declared in `execution/expr/expr_internal.hpp`):
//   - `expression_executor.cpp`   (Core dispatch, `UNARY`, `BINARY`, `BOOL`,
//                                  `NULL_TEST`, `CAST`, `CASE`, `COALESCE`,
//                                  and `ScalarFunction` invocation)
//   - `expr/numeric_ops.cpp`      (128/256-bit fixed-point `NUMERIC` math)
//   - `expr/subquery_executor.cpp`(`OUTER_COLUMN_REF` and `SUBQUERY` eval)
// =============================================================================

#include "execution/expression_executor.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/jsonb_utils.hpp"
#include "common/text_utils.hpp"
#include "execution/expr/expr_internal.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Scalar Arithmetic & Vector Slot Copy Helpers
// -----------------------------------------------------------------------------

// Evaluates a single non-NULL integer arithmetic (`+`, `-`, `*`, `/`, `%`) or
// comparison operation with PostgreSQL overflow (`22003`) and division-by-zero
// (`22012`) guards.
template <typename IntT>
Status EvalIntBinaryScalar(BinaryOp op, IntT l, IntT r, bool* out_bool,
                           IntT* out_int) {
  const char* range_msg = std::is_same_v<IntT, int32_t>
                              ? "integer out of range"
                              : "bigint out of range";

  switch (op) {
    case BinaryOp::ADD: {
      IntT res = 0;
      if (__builtin_add_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = res;
      return Status::Ok();
    }

    case BinaryOp::SUB: {
      IntT res = 0;
      if (__builtin_sub_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = res;
      return Status::Ok();
    }

    case BinaryOp::MUL: {
      IntT res = 0;
      if (__builtin_mul_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = res;
      return Status::Ok();
    }

    case BinaryOp::DIV: {
      if (r == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = l / r;
      return Status::Ok();
    }

    case BinaryOp::MOD: {
      if (r == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      // Two's complement `INT_MIN % -1` is UB in C++ hardware instructions,
      // while mathematically and in PostgreSQL the remainder is `0`.
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        *out_int = 0;
      } else {
        *out_int = l % r;
      }
      return Status::Ok();
    }

    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      *out_bool = expr_detail::ApplyComparison(op, l, r);
      return Status::Ok();

    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected non-integer BinaryOp on integer type");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown BinaryOp");
}

Status EvalFloatBinaryScalar(BinaryOp op, double l, double r, bool* out_bool,
                             double* out_float) {
  switch (op) {
    case BinaryOp::ADD: {
      const double res = l + r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::SUB: {
      const double res = l - r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::MUL: {
      const double res = l * r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::DIV: {
      // IEEE-754 `r == 0.0` matches both +0.0 and -0.0, covering 1.0/0.0,
      // 1.0/-0.0, and 0.0/0.0 uniformly as PostgreSQL SQLSTATE 22012.
      if (r == 0.0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      const double res = l / r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::MOD:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator does not exist: FLOAT8 % FLOAT8");

    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      *out_bool = expr_detail::ApplyFloat8Comparison(op, l, r);
      return Status::Ok();

    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected non-float BinaryOp on FLOAT8");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown BinaryOp");
}

// Parses a PostgreSQL text-array string (`'{a,0,b}'`) into non-NULL path/key
// elements. Sets `*has_null_elem` if any element in the array is SQL `NULL`.
bool ExtractPgTextArrayStrings(std::string_view raw,
                               std::vector<std::string>* out,
                               bool* has_null_elem = nullptr) {
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(raw, &elems, &braced);
  if (!braced && raw != "{}") {
    // Allow plain `{...}` strictly for JSONB path/key arrays.
    return false;
  }
  if (has_null_elem != nullptr) {
    *has_null_elem = false;
  }
  out->clear();
  out->reserve(elems.size());
  for (auto& e : elems) {
    if (!e.has_value()) {
      if (has_null_elem != nullptr) {
        *has_null_elem = true;
      }
      continue;
    }
    out->push_back(std::move(*e));
  }
  return true;
}

// Extracts string elements from either a native `ARRAY<TEXT>` vector slot or a
// legacy `TEXT` PostgreSQL array literal (`'{a,b}'`) for JSONB path/key ops.
bool ExtractTextArrayStringsFromVec(const Vector& vec, size_t row_idx,
                                    std::vector<std::string>* out,
                                    bool* has_null) {
  out->clear();
  *has_null = false;
  if (vec.type().id == TypeId::ARRAY &&
      vec.type().ArrayElemType().id == TypeId::TEXT) {
    const ListEntry le = vec.GetListEntry(row_idx);
    const Vector& child = vec.ListChild();
    out->reserve(le.length);
    for (uint32_t k = 0; k < le.length; ++k) {
      if (child.IsNull(le.offset + k)) {
        *has_null = true;
      } else {
        out->emplace_back(child.GetText(le.offset + k));
      }
    }
    return true;
  }
  return ExtractPgTextArrayStrings(vec.GetText(row_idx), out, has_null);
}

// Returns true iff `src` and `dst` have identical structure up to `NUMERIC`
// precision/scale differences (recursing through `ARRAY` and `STRUCT`).
bool NeedsRecursiveNumericRescale(const LogicalType& src,
                                  const LogicalType& dst) noexcept {
  if (src == dst) {
    return false;
  }
  if (src.id == TypeId::NUMERIC && dst.id == TypeId::NUMERIC) {
    return true;
  }
  if (src.id == TypeId::ARRAY && dst.id == TypeId::ARRAY) {
    return NeedsRecursiveNumericRescale(src.ArrayElemType(),
                                        dst.ArrayElemType());
  }
  if (src.id == TypeId::STRUCT && dst.id == TypeId::STRUCT) {
    const auto* si = src.GetStructInfo();
    const auto* di = dst.GetStructInfo();
    if (si == nullptr || di == nullptr ||
        si->fields.size() != di->fields.size()) {
      return false;
    }
    if (si->type_oid != 0 && di->type_oid != 0 &&
        si->type_oid != di->type_oid) {
      return false;
    }
    bool any_diff = false;
    for (size_t i = 0; i < si->fields.size(); ++i) {
      if (si->fields[i].type == di->fields[i].type) {
        continue;
      }
      if (!NeedsRecursiveNumericRescale(si->fields[i].type,
                                        di->fields[i].type)) {
        return false;
      }
      any_diff = true;
    }
    return any_diff;
  }
  return false;
}

// Evaluates row `row_idx` of a binary expression once both inputs are known
// non-NULL, writing into `out` at `out_idx`.
Status EvalBinaryNonNullRow(BinaryOp op, const Vector& left_vec,
                            const Vector& right_vec, size_t row_idx,
                            Vector* out, size_t out_idx) {
  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;

  // 1. Dedicated JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`,
  //    `?|`, `?&`, `#-`) and `JSONB - TEXT/INT4`.
  if (l_tid == TypeId::JSONB &&
      (op == BinaryOp::JSON_GET || op == BinaryOp::JSON_GET_TEXT ||
       op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
       op == BinaryOp::JSON_CONTAINS || op == BinaryOp::JSON_CONTAINED_BY ||
       op == BinaryOp::JSON_EXISTS || op == BinaryOp::JSON_EXISTS_ANY ||
       op == BinaryOp::JSON_EXISTS_ALL || op == BinaryOp::JSON_DELETE_PATH ||
       op == BinaryOp::SUB)) {
    auto lhs_res = jsonb::ParseJsonb(left_vec.GetJsonb(row_idx));
    if (!lhs_res.ok()) {
      return lhs_res.status();
    }
    const jsonb::JsonbNode& lhs_node = lhs_res.value();

    if (op == BinaryOp::JSON_GET || op == BinaryOp::JSON_GET_TEXT) {
      const jsonb::JsonbNode* target = nullptr;
      if (r_tid == TypeId::TEXT) {
        target = jsonb::JsonbGetField(lhs_node, right_vec.GetText(row_idx));
      } else if (r_tid == TypeId::INT4) {
        target = jsonb::JsonbGetIndex(lhs_node, right_vec.GetInt4(row_idx));
      } else {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "ExpressionExecutor: unexpected JSONB -> RHS");
      }

      if (target == nullptr) {
        out->SetNull(out_idx);
        return Status::Ok();
      }
      if (op == BinaryOp::JSON_GET) {
        out->SetJsonb(out_idx, jsonb::SerializeJsonb(*target));
        return Status::Ok();
      }
      auto txt = jsonb::JsonbNodeToText(*target);
      if (!txt.has_value()) {
        out->SetNull(out_idx);
      } else {
        out->SetText(out_idx, *txt);
      }
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT) {
      std::vector<std::string> path;
      bool has_null = false;
      if (!ExtractTextArrayStringsFromVec(right_vec, row_idx, &path,
                                          &has_null)) {
        return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                             "malformed array literal for jsonb path");
      }
      if (has_null) {
        out->SetNull(out_idx);
        return Status::Ok();
      }
      const jsonb::JsonbNode* target = jsonb::JsonbExtractPath(lhs_node, path);
      if (target == nullptr) {
        out->SetNull(out_idx);
        return Status::Ok();
      }
      if (op == BinaryOp::JSON_PATH) {
        out->SetJsonb(out_idx, jsonb::SerializeJsonb(*target));
        return Status::Ok();
      }
      auto txt = jsonb::JsonbNodeToText(*target);
      if (!txt.has_value()) {
        out->SetNull(out_idx);
      } else {
        out->SetText(out_idx, *txt);
      }
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_CONTAINS || op == BinaryOp::JSON_CONTAINED_BY) {
      auto rhs_res = jsonb::ParseJsonb(right_vec.GetJsonb(row_idx));
      if (!rhs_res.ok()) {
        return rhs_res.status();
      }
      const bool res = (op == BinaryOp::JSON_CONTAINS)
                           ? jsonb::JsonbContains(lhs_node, rhs_res.value())
                           : jsonb::JsonbContains(rhs_res.value(), lhs_node);
      out->SetBool(out_idx, res);
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_EXISTS) {
      out->SetBool(out_idx,
                   jsonb::JsonbExists(lhs_node, right_vec.GetText(row_idx)));
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_EXISTS_ANY || op == BinaryOp::JSON_EXISTS_ALL) {
      std::vector<std::string> keys;
      bool has_null = false;
      if (!ExtractTextArrayStringsFromVec(right_vec, row_idx, &keys,
                                          &has_null)) {
        return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                             "malformed array literal for jsonb key list");
      }
      if (op == BinaryOp::JSON_EXISTS_ANY) {
        bool any = false;
        for (const std::string& k : keys) {
          if (jsonb::JsonbExists(lhs_node, k)) {
            any = true;
            break;
          }
        }
        out->SetBool(out_idx, any);
        return Status::Ok();
      }
      // `?&`: every key in array must exist (NULL element never matches).
      bool all = !has_null;
      for (size_t i = 0; all && i < keys.size(); ++i) {
        if (!jsonb::JsonbExists(lhs_node, keys[i])) {
          all = false;
        }
      }
      out->SetBool(out_idx, all);
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_DELETE_PATH) {
      std::vector<std::string> path;
      bool has_null = false;
      if (!ExtractTextArrayStringsFromVec(right_vec, row_idx, &path,
                                          &has_null)) {
        return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                             "malformed array literal for jsonb path");
      }
      if (has_null) {
        out->SetJsonb(out_idx, jsonb::SerializeJsonb(lhs_node));
        return Status::Ok();
      }
      jsonb::JsonbNode res = jsonb::JsonbDeletePath(lhs_node, path);
      out->SetJsonb(out_idx, jsonb::SerializeJsonb(res));
      return Status::Ok();
    }

    if (op == BinaryOp::SUB) {
      if (r_tid == TypeId::TEXT) {
        jsonb::JsonbNode res =
            jsonb::JsonbDeleteKey(lhs_node, right_vec.GetText(row_idx));
        out->SetJsonb(out_idx, jsonb::SerializeJsonb(res));
        return Status::Ok();
      }
      if (r_tid == TypeId::INT4) {
        auto res = jsonb::JsonbDeleteIndex(lhs_node, right_vec.GetInt4(row_idx));
        if (!res.ok()) {
          return res.status();
        }
        out->SetJsonb(out_idx, jsonb::SerializeJsonb(res.value()));
        return Status::Ok();
      }
    }
  }

  // 2. Mixed temporal arithmetic:
  //    - `(TIMESTAMP, INTERVAL)` / `(INTERVAL, TIMESTAMP)` (`+` / `-`)
  //    - `(TIMESTAMPTZ, INTERVAL)` / `(INTERVAL, TIMESTAMPTZ)` (`+` / `-`)
  //    - `(INTERVAL, FLOAT8)` / `(FLOAT8, INTERVAL)` (`*` / `/`)
  //    - `(DATE, INT4)` / `(INT4, DATE)` (`+` / `-`)
  if ((l_tid == TypeId::TIMESTAMP && r_tid == TypeId::INTERVAL) ||
      (l_tid == TypeId::INTERVAL && r_tid == TypeId::TIMESTAMP)) {
    const int64_t ts = (l_tid == TypeId::TIMESTAMP)
                           ? left_vec.GetTimestamp(row_idx)
                           : right_vec.GetTimestamp(row_idx);
    PgInterval iv = (l_tid == TypeId::INTERVAL) ? left_vec.GetInterval(row_idx)
                                                : right_vec.GetInterval(row_idx);
    if (op == BinaryOp::SUB) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return neg.status();
      }
      iv = neg.value();
    }
    auto res = datetime_utils::AddIntervalToTimestamp(ts, iv);
    if (!res.ok()) {
      return res.status();
    }
    out->SetTimestamp(out_idx, res.value());
    return Status::Ok();
  }

  if ((l_tid == TypeId::TIMESTAMPTZ && r_tid == TypeId::INTERVAL) ||
      (l_tid == TypeId::INTERVAL && r_tid == TypeId::TIMESTAMPTZ)) {
    const int64_t tz_us = (l_tid == TypeId::TIMESTAMPTZ)
                              ? left_vec.GetTimestampTz(row_idx)
                              : right_vec.GetTimestampTz(row_idx);
    PgInterval iv = (l_tid == TypeId::INTERVAL) ? left_vec.GetInterval(row_idx)
                                                : right_vec.GetInterval(row_idx);
    if (op == BinaryOp::SUB) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return neg.status();
      }
      iv = neg.value();
    }
    auto res = datetime_utils::AddIntervalToTimestampTz(tz_us, iv);
    if (!res.ok()) {
      return res.status();
    }
    out->SetTimestampTz(out_idx, res.value());
    return Status::Ok();
  }

  if ((l_tid == TypeId::INTERVAL && r_tid == TypeId::FLOAT8) ||
      (l_tid == TypeId::FLOAT8 && r_tid == TypeId::INTERVAL)) {
    const PgInterval iv = (l_tid == TypeId::INTERVAL)
                              ? left_vec.GetInterval(row_idx)
                              : right_vec.GetInterval(row_idx);
    const double factor = (l_tid == TypeId::FLOAT8)
                              ? left_vec.GetFloat8(row_idx)
                              : right_vec.GetFloat8(row_idx);
    auto res = (op == BinaryOp::DIV) ? datetime_utils::DivideInterval(iv, factor)
                                     : datetime_utils::ScaleInterval(iv, factor);
    if (!res.ok()) {
      return res.status();
    }
    out->SetInterval(out_idx, res.value());
    return Status::Ok();
  }

  if ((l_tid == TypeId::DATE && r_tid == TypeId::INT4) ||
      (l_tid == TypeId::INT4 && r_tid == TypeId::DATE)) {
    const int32_t d = (l_tid == TypeId::DATE) ? left_vec.GetDate(row_idx)
                                              : right_vec.GetDate(row_idx);
    const int32_t delta = (l_tid == TypeId::INT4) ? left_vec.GetInt4(row_idx)
                                                  : right_vec.GetInt4(row_idx);
    int32_t res = 0;
    if (op == BinaryOp::ADD) {
      if (__builtin_add_overflow(d, delta, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "date out of range");
      }
      out->SetDate(out_idx, res);
      return Status::Ok();
    }
    if (op == BinaryOp::SUB && l_tid == TypeId::DATE) {
      if (__builtin_sub_overflow(d, delta, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "date out of range");
      }
      out->SetDate(out_idx, res);
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "invalid DATE/INT4 operator");
  }

  if (l_tid != r_tid) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: binary operand type mismatch");
  }

  switch (l_tid) {
    case TypeId::INT4: {
      bool bool_res = false;
      int32_t int_res = 0;
      Status st = EvalIntBinaryScalar<int32_t>(
          op, left_vec.GetInt4(row_idx), right_vec.GetInt4(row_idx), &bool_res,
          &int_res);
      if (!st.ok()) {
        return st;
      }
      if (expr_detail::IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetInt4(out_idx, int_res);
      }
      return Status::Ok();
    }

    case TypeId::INT8: {
      bool bool_res = false;
      int64_t int_res = 0;
      Status st = EvalIntBinaryScalar<int64_t>(
          op, left_vec.GetInt8(row_idx), right_vec.GetInt8(row_idx), &bool_res,
          &int_res);
      if (!st.ok()) {
        return st;
      }
      if (expr_detail::IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetInt8(out_idx, int_res);
      }
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      bool bool_res = false;
      double float_res = 0.0;
      Status st = EvalFloatBinaryScalar(op, left_vec.GetFloat8(row_idx),
                                        right_vec.GetFloat8(row_idx),
                                        &bool_res, &float_res);
      if (!st.ok()) {
        return st;
      }
      if (expr_detail::IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetFloat8(out_idx, float_res);
      }
      return Status::Ok();
    }

    case TypeId::BOOLEAN: {
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for BOOLEAN");
      }
      out->SetBool(out_idx,
                   expr_detail::ApplyComparison(op, left_vec.GetBool(row_idx),
                                                right_vec.GetBool(row_idx)));
      return Status::Ok();
    }

    case TypeId::TEXT: {
      const std::string_view l_sv = left_vec.GetText(row_idx);
      const std::string_view r_sv = right_vec.GetText(row_idx);
      if (op == BinaryOp::CONCAT) {
        std::string joined;
        joined.reserve(l_sv.size() + r_sv.size());
        joined.append(l_sv);
        joined.append(r_sv);
        out->SetText(out_idx, joined);
        return Status::Ok();
      }
      if (op == BinaryOp::LIKE || op == BinaryOp::ILIKE) {
        out->SetBool(out_idx, text_utils::MatchLike(
                                  l_sv, r_sv,
                                  /*case_insensitive=*/op == BinaryOp::ILIKE));
        return Status::Ok();
      }
      if (op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
          op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH) {
        const bool case_insensitive =
            (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
        const bool negated =
            (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);
        bool matched = false;
        Status st = text_utils::EvalPosixRegex(l_sv, r_sv, case_insensitive,
                                               negated, &matched);
        if (!st.ok()) {
          return st;
        }
        out->SetBool(out_idx, matched);
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for TEXT");
      }
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, l_sv, r_sv));
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      bool bool_res = false;
      Int128 num_res = 0;
      Status st = expr_detail::EvalNumericBinaryOp(
          op, left_vec.type(), right_vec.type(), out->type(),
          left_vec.GetNumeric(row_idx), right_vec.GetNumeric(row_idx),
          &bool_res, &num_res);
      if (!st.ok()) {
        return st;
      }
      if (expr_detail::IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetNumeric(out_idx, num_res);
      }
      return Status::Ok();
    }

    case TypeId::DATE: {
      const int32_t l_d = left_vec.GetDate(row_idx);
      const int32_t r_d = right_vec.GetDate(row_idx);
      if (op == BinaryOp::SUB) {
        int32_t diff = 0;
        if (__builtin_sub_overflow(l_d, r_d, &diff)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        out->SetInt4(out_idx, diff);
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for DATE");
      }
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, l_d, r_d));
      return Status::Ok();
    }

    case TypeId::TIMESTAMP: {
      const int64_t l_ts = left_vec.GetTimestamp(row_idx);
      const int64_t r_ts = right_vec.GetTimestamp(row_idx);
      if (op == BinaryOp::SUB) {
        auto iv = datetime_utils::SubTimestampsToInterval(l_ts, r_ts);
        if (!iv.ok()) {
          return iv.status();
        }
        out->SetInterval(out_idx, iv.value());
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for TIMESTAMP");
      }
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, l_ts, r_ts));
      return Status::Ok();
    }

    case TypeId::TIMESTAMPTZ: {
      const int64_t l_ts = left_vec.GetTimestampTz(row_idx);
      const int64_t r_ts = right_vec.GetTimestampTz(row_idx);
      if (op == BinaryOp::SUB) {
        auto iv = datetime_utils::SubTimestampsToInterval(l_ts, r_ts);
        if (!iv.ok()) {
          return iv.status();
        }
        out->SetInterval(out_idx, iv.value());
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for TIMESTAMPTZ");
      }
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, l_ts, r_ts));
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const PgInterval l_iv = left_vec.GetInterval(row_idx);
      const PgInterval r_iv = right_vec.GetInterval(row_idx);
      if (op == BinaryOp::ADD) {
        auto sum = datetime_utils::AddIntervals(l_iv, r_iv);
        if (!sum.ok()) {
          return sum.status();
        }
        out->SetInterval(out_idx, sum.value());
        return Status::Ok();
      }
      if (op == BinaryOp::SUB) {
        auto diff = datetime_utils::SubIntervals(l_iv, r_iv);
        if (!diff.ok()) {
          return diff.status();
        }
        out->SetInterval(out_idx, diff.value());
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for INTERVAL");
      }
      out->SetBool(out_idx, expr_detail::ApplyComparison(
                                op, ComparePgInterval(l_iv, r_iv), 0));
      return Status::Ok();
    }

    case TypeId::UUID: {
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for UUID");
      }
      const int cmp =
          ComparePgUuid(left_vec.GetUuid(row_idx), right_vec.GetUuid(row_idx));
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, cmp, 0));
      return Status::Ok();
    }

    case TypeId::BYTEA: {
      const std::string_view l_sv = left_vec.GetBytea(row_idx);
      const std::string_view r_sv = right_vec.GetBytea(row_idx);
      if (op == BinaryOp::CONCAT) {
        std::string joined;
        joined.reserve(l_sv.size() + r_sv.size());
        joined.append(l_sv);
        joined.append(r_sv);
        out->SetBytea(out_idx, joined);
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for BYTEA");
      }
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, l_sv, r_sv));
      return Status::Ok();
    }

    case TypeId::JSONB: {
      const std::string_view l_sv = left_vec.GetJsonb(row_idx);
      const std::string_view r_sv = right_vec.GetJsonb(row_idx);
      if (op == BinaryOp::CONCAT) {
        auto ln = jsonb::ParseJsonb(l_sv);
        if (!ln.ok()) {
          return ln.status();
        }
        auto rn = jsonb::ParseJsonb(r_sv);
        if (!rn.ok()) {
          return rn.status();
        }
        jsonb::JsonbNode merged = jsonb::JsonbConcat(ln.value(), rn.value());
        out->SetJsonb(out_idx, jsonb::SerializeJsonb(merged));
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for JSONB");
      }
      const int cmp = jsonb::CompareJsonbText(l_sv, r_sv);
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, cmp, 0));
      return Status::Ok();
    }

    case TypeId::ARRAY: {
      const Value lv = left_vec.GetValue(row_idx);
      const Value rv = right_vec.GetValue(row_idx);
      if (op == BinaryOp::CONCAT) {
        const auto& le = lv.GetArray();
        const auto& re = rv.GetArray();
        std::vector<Value> combined;
        combined.reserve(le.size() + re.size());
        combined.insert(combined.end(), le.begin(), le.end());
        combined.insert(combined.end(), re.begin(), re.end());
        out->SetArray(out_idx, combined);
        return Status::Ok();
      }
      if (op == BinaryOp::JSON_CONTAINS || op == BinaryOp::JSON_CONTAINED_BY) {
        const auto& container =
            (op == BinaryOp::JSON_CONTAINS) ? lv.GetArray() : rv.GetArray();
        const auto& probe =
            (op == BinaryOp::JSON_CONTAINS) ? rv.GetArray() : lv.GetArray();
        bool contains_all = true;
        for (const Value& pe : probe) {
          if (pe.IsNull()) {
            // PG array_contain_compare: NULL elements never match in `@>`/`<@`.
            contains_all = false;
            break;
          }
          bool found = false;
          for (const Value& ce : container) {
            if (!ce.IsNull() && CompareNonNullPgValues(ce, pe) == 0) {
              found = true;
              break;
            }
          }
          if (!found) {
            contains_all = false;
            break;
          }
        }
        out->SetBool(out_idx, contains_all);
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator is not valid for ARRAY");
      }
      const int cmp = CompareNonNullPgValues(lv, rv);
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, cmp, 0));
      return Status::Ok();
    }

    case TypeId::STRUCT: {
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator is not valid for composite type");
      }
      const int cmp = CompareNonNullPgValues(left_vec.GetValue(row_idx),
                                             right_vec.GetValue(row_idx));
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, cmp, 0));
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected SQL_NULL/INVALID in non-NULL path");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown operand TypeId");
}

// Evaluates NULL-safe `IS DISTINCT FROM` / `IS NOT DISTINCT FROM` on `row_idx`,
// always returning a non-NULL boolean (`NULL` vs `NULL` is NOT distinct; `NULL`
// vs non-NULL is distinct; non-NULL `FLOAT8` uses PG equality `-0.0 == +0.0`
// and `NaN == NaN`).
Status EvalDistinctRow(bool want_distinct, const Vector& left_vec,
                       const Vector& right_vec, size_t row_idx,
                       bool* out_bool) {
  const bool l_null = left_vec.IsNull(row_idx);
  const bool r_null = right_vec.IsNull(row_idx);
  if (l_null && r_null) {
    *out_bool = !want_distinct;
    return Status::Ok();
  }
  if (l_null != r_null) {
    *out_bool = want_distinct;
    return Status::Ok();
  }

  if (left_vec.type() != right_vec.type()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: IS DISTINCT FROM operand type mismatch");
  }

  bool eq = false;
  switch (left_vec.type().id) {
    case TypeId::BOOLEAN:
      eq = left_vec.GetBool(row_idx) == right_vec.GetBool(row_idx);
      break;
    case TypeId::INT4:
      eq = left_vec.GetInt4(row_idx) == right_vec.GetInt4(row_idx);
      break;
    case TypeId::INT8:
      eq = left_vec.GetInt8(row_idx) == right_vec.GetInt8(row_idx);
      break;
    case TypeId::FLOAT8:
      eq = expr_detail::ApplyFloat8Comparison(
          BinaryOp::EQ, left_vec.GetFloat8(row_idx),
          right_vec.GetFloat8(row_idx));
      break;
    case TypeId::TEXT:
      eq = left_vec.GetText(row_idx) == right_vec.GetText(row_idx);
      break;
    case TypeId::NUMERIC:
      eq = left_vec.GetNumeric(row_idx) == right_vec.GetNumeric(row_idx);
      break;
    case TypeId::DATE:
      eq = left_vec.GetDate(row_idx) == right_vec.GetDate(row_idx);
      break;
    case TypeId::TIMESTAMP:
      eq = left_vec.GetTimestamp(row_idx) == right_vec.GetTimestamp(row_idx);
      break;
    case TypeId::TIMESTAMPTZ:
      eq =
          left_vec.GetTimestampTz(row_idx) == right_vec.GetTimestampTz(row_idx);
      break;
    case TypeId::INTERVAL:
      eq = ComparePgInterval(left_vec.GetInterval(row_idx),
                             right_vec.GetInterval(row_idx)) == 0;
      break;
    case TypeId::UUID:
      eq = left_vec.GetUuid(row_idx) == right_vec.GetUuid(row_idx);
      break;
    case TypeId::BYTEA:
      eq = left_vec.GetBytea(row_idx) == right_vec.GetBytea(row_idx);
      break;
    case TypeId::JSONB:
      eq = jsonb::CompareJsonbText(left_vec.GetJsonb(row_idx),
                                   right_vec.GetJsonb(row_idx)) == 0;
      break;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      eq = CompareNonNullPgValues(left_vec.GetValue(row_idx),
                                  right_vec.GetValue(row_idx)) == 0;
      break;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected SQL_NULL/INVALID in non-NULL distinct");
  }

  *out_bool = want_distinct ? !eq : eq;
  return Status::Ok();
}

// Copies a single logical slot `src[src_idx]` into `dst[dst_idx]`, deep-copying
// `TEXT` bytes into `dst`'s own `StringHeap` so temporary branch vectors can be
// freed safely right after scattering.
void CopyVectorElement(const Vector& src, size_t src_idx, Vector* dst,
                       size_t dst_idx) {
  if (src.IsNull(src_idx)) {
    dst->SetNull(dst_idx);
    return;
  }

  switch (dst->type().id) {
    case TypeId::BOOLEAN:
      dst->SetBool(dst_idx, src.GetBool(src_idx));
      return;
    case TypeId::INT4:
      dst->SetInt4(dst_idx, src.GetInt4(src_idx));
      return;
    case TypeId::INT8:
      dst->SetInt8(dst_idx, src.GetInt8(src_idx));
      return;
    case TypeId::FLOAT8:
      dst->SetFloat8(dst_idx, src.GetFloat8(src_idx));
      return;
    case TypeId::TEXT:
      dst->SetText(dst_idx, src.GetText(src_idx));
      return;
    case TypeId::NUMERIC:
      dst->SetNumeric(dst_idx, src.GetNumeric(src_idx));
      return;
    case TypeId::DATE:
      dst->SetDate(dst_idx, src.GetDate(src_idx));
      return;
    case TypeId::TIMESTAMP:
      dst->SetTimestamp(dst_idx, src.GetTimestamp(src_idx));
      return;
    case TypeId::TIMESTAMPTZ:
      dst->SetTimestampTz(dst_idx, src.GetTimestampTz(src_idx));
      return;
    case TypeId::INTERVAL:
      dst->SetInterval(dst_idx, src.GetInterval(src_idx));
      return;
    case TypeId::UUID:
      dst->SetUuid(dst_idx, src.GetUuid(src_idx));
      return;
    case TypeId::BYTEA:
      dst->SetBytea(dst_idx, src.GetBytea(src_idx));
      return;
    case TypeId::JSONB:
      dst->SetJsonb(dst_idx, src.GetJsonb(src_idx));
      return;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      dst->CopySlotFrom(dst_idx, src, src_idx);
      return;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      dst->SetNull(dst_idx);
      return;
  }
}

Status EvalUnaryRow(UnaryOp op, LogicalType return_type, const Vector& arg_vec,
                    size_t in_idx, Vector* dst, size_t out_idx) {
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (op == UnaryOp::PLUS) {
    switch (return_type.id) {
      case TypeId::INT4:
        dst->SetInt4(out_idx, arg_vec.GetInt4(in_idx));
        return Status::Ok();
      case TypeId::INT8:
        dst->SetInt8(out_idx, arg_vec.GetInt8(in_idx));
        return Status::Ok();
      case TypeId::FLOAT8:
        dst->SetFloat8(out_idx, arg_vec.GetFloat8(in_idx));
        return Status::Ok();
      case TypeId::NUMERIC:
        dst->SetNumeric(out_idx, arg_vec.GetNumeric(in_idx));
        return Status::Ok();
      case TypeId::INTERVAL:
        dst->SetInterval(out_idx, arg_vec.GetInterval(in_idx));
        return Status::Ok();
      case TypeId::BOOLEAN:
      case TypeId::TEXT:
      case TypeId::DATE:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
      case TypeId::UUID:
      case TypeId::BYTEA:
      case TypeId::JSONB:
      case TypeId::ARRAY:
      case TypeId::STRUCT:
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "unary '+' requires numeric or interval type");
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "unary '+' requires numeric or interval type");
  }

  switch (return_type.id) {
    case TypeId::INT4: {
      const int32_t v = arg_vec.GetInt4(in_idx);
      if (v == std::numeric_limits<int32_t>::min()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "integer out of range");
      }
      dst->SetInt4(out_idx, -v);
      return Status::Ok();
    }
    case TypeId::INT8: {
      const int64_t v = arg_vec.GetInt8(in_idx);
      if (v == std::numeric_limits<int64_t>::min()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      dst->SetInt8(out_idx, -v);
      return Status::Ok();
    }
    case TypeId::FLOAT8:
      dst->SetFloat8(out_idx, -arg_vec.GetFloat8(in_idx));
      return Status::Ok();
    case TypeId::NUMERIC: {
      // Valid NUMERIC(p, s) satisfies |scaled| < 10^38 < 2^127 - 1, so -v
      // cannot overflow Int128; guard kMinInt128 defensively anyway.
      constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
      const Int128 v = arg_vec.GetNumeric(in_idx);
      if (v == kMinInt128) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric out of range");
      }
      dst->SetNumeric(out_idx, -v);
      return Status::Ok();
    }
    case TypeId::INTERVAL: {
      auto neg = datetime_utils::NegateInterval(arg_vec.GetInterval(in_idx));
      if (!neg.ok()) {
        return neg.status();
      }
      dst->SetInterval(out_idx, neg.value());
      return Status::Ok();
    }
    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "unary '-' requires numeric or interval type");
  }
  return Status::Error(SqlState::UNDEFINED_FUNCTION,
                       "unary '-' requires numeric type");
}

// -----------------------------------------------------------------------------
// Per-Node Core Expression Evaluators
// -----------------------------------------------------------------------------

Status EvalParam(const BoundParamExpr& param, const DataChunk& chunk,
                 Vector* out, const ExecContext* ctx) {
  if (ctx == nullptr || ctx->params == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: missing ExecContext parameters for $" +
            std::to_string(param.param_idx));
  }
  if (param.param_idx == 0 || param.param_idx > ctx->params->size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: parameter $" + std::to_string(param.param_idx) +
            " index out of bounds");
  }

  const Value& val = (*ctx->params)[param.param_idx - 1];
  if (!val.IsNull() && val.Type() != param.return_type) {
    if (NeedsRecursiveNumericRescale(val.Type(), param.return_type)) {
      auto rescaled = val.CastTo(param.return_type);
      if (!rescaled.ok()) {
        return rescaled.status();
      }
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      out->SetConstant(std::move(rescaled.value()));
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "parameter $" + std::to_string(param.param_idx) + " expected type " +
            param.return_type.Name() + ", got " + val.Type().Name());
  }

  if (chunk.size() == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  expr_detail::SetConstantPreservingType(out, val);
  return Status::Ok();
}

Status EvalUnary(const BoundUnaryExpr& unary, const DataChunk& chunk,
                 Vector* out, const ExecContext* ctx) {
  if (unary.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundUnaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector arg_vec(unary.arg->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*unary.arg, chunk, &arg_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    Vector tmp(out->type(), 1);
    st = EvalUnaryRow(unary.op, unary.return_type, arg_vec, 0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    st = EvalUnaryRow(unary.op, unary.return_type, arg_vec, i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalBinary(const BoundBinaryExpr& bin, const DataChunk& chunk,
                  Vector* out, const ExecContext* ctx) {
  if (bin.left == nullptr || bin.right == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundBinaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector left_vec(bin.left->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*bin.left, chunk, &left_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  Vector right_vec(bin.right->return_type, count);
  st = ExpressionExecutor::Evaluate(*bin.right, chunk, &right_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  // Constant fast-path: compute row 0 once and emit a `CONSTANT` vector.
  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (expr_detail::IsDistinctOp(bin.op)) {
      bool distinct_res = false;
      st = EvalDistinctRow(bin.op == BinaryOp::IS_DISTINCT_FROM, left_vec,
                           right_vec, 0, &distinct_res);
      if (!st.ok()) {
        return st;
      }
      out->SetConstant(Value::MakeBool(distinct_res));
      return Status::Ok();
    }

    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }

    Vector tmp(out->type(), 1);
    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, 0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  if (expr_detail::IsDistinctOp(bin.op)) {
    const bool want_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM);
    for (size_t i = 0; i < count; ++i) {
      bool distinct_res = false;
      st = EvalDistinctRow(want_distinct, left_vec, right_vec, i,
                           &distinct_res);
      if (!st.ok()) {
        return st;
      }
      out->SetBool(i, distinct_res);
    }
    return Status::Ok();
  }

  for (size_t i = 0; i < count; ++i) {
    // Check NULL propagation before arithmetic so e.g. `1 / NULL -> NULL`
    // never triggers division by zero.
    if (left_vec.IsNull(i) || right_vec.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalBool(const BoundBoolExpr& bool_expr, const DataChunk& chunk,
                Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  if (bool_expr.op == BoolOp::NOT) {
    if (bool_expr.args.size() != 1 || bool_expr.args[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundBoolExpr(NOT) expects exactly 1 operand");
    }

    Vector arg_vec(bool_expr.args[0]->return_type, count);
    Status st =
        ExpressionExecutor::Evaluate(*bool_expr.args[0], chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    if (arg_vec.vector_type() == VectorType::CONSTANT) {
      if (arg_vec.IsNull(0)) {
        out->SetConstant(Value::Null(TypeId::BOOLEAN));
      } else {
        out->SetConstant(Value::MakeBool(!arg_vec.GetBool(0)));
      }
      return Status::Ok();
    }

    out->Reset(count);
    for (size_t i = 0; i < count; ++i) {
      if (arg_vec.IsNull(i)) {
        out->SetNull(i);
      } else {
        out->SetBool(i, !arg_vec.GetBool(i));
      }
    }
    return Status::Ok();
  }

  // N-ary `AND` and `OR` using SQL three-valued logic with lazy active-row
  // slicing (`DICTIONARY` wrap on a shallow `DataChunk` copy):
  //   - For `AND`: `FALSE` finalizes a row immediately (`FALSE AND NULL = FALSE`
  //     and short-circuits later operands like `1 / 0`); `TRUE` and `NULL`
  //     remain active because a subsequent `FALSE` flips `NULL` to `FALSE`.
  //   - For `OR`: `TRUE` finalizes a row immediately (`TRUE OR NULL = TRUE`);
  //     `FALSE` and `NULL` remain active because a subsequent `TRUE` flips
  //     `NULL` to `TRUE`.
  const bool is_and = (bool_expr.op == BoolOp::AND);
  if (bool_expr.args.empty()) {
    out->SetConstant(Value::MakeBool(is_and));
    return Status::Ok();
  }
  if (bool_expr.args.size() == 1) {
    if (bool_expr.args[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundBoolExpr missing operand");
    }
    return ExpressionExecutor::Evaluate(*bool_expr.args[0], chunk, out, ctx);
  }

  out->Reset(count);
  uint8_t* out_data = out->GetData<uint8_t>();
  const uint8_t identity_val = is_and ? 1 : 0;
  for (size_t i = 0; i < count; ++i) {
    out_data[i] = identity_val;
  }

  SelectionVector active_sel;
  std::vector<uint32_t> next_active;
  next_active.reserve(count);

  DataChunk working_chunk;
  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < bool_expr.args.size(); ++arg_idx) {
    const auto& arg_ptr = bool_expr.args[arg_idx];
    if (arg_ptr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundBoolExpr missing operand");
    }

    const size_t cur_count = cur_chunk->size();
    Vector arg_vec(arg_ptr->return_type, cur_count);
    Status st =
        ExpressionExecutor::Evaluate(*arg_ptr, *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i =
          using_selection ? active_sel.get_index(j) : static_cast<uint32_t>(j);

      if (arg_vec.IsNull(j)) {
        // Definitive absorbing values were already retired on prior iterations,
        // so `out[orig_i]` is currently either `identity_val` or `NULL`; in
        // both cases combining with `NULL` yields `NULL`.
        out->SetNull(orig_i);
        next_active.push_back(orig_i);
        continue;
      }

      const bool val = arg_vec.GetBool(j);
      if ((is_and && !val) || (!is_and && val)) {
        // Absorbing value (`FALSE` for `AND`, `TRUE` for `OR`): finalize row
        // and retire it from `next_active` so subsequent args skip it.
        out->SetBool(orig_i, val);
      } else {
        // Identity value (`TRUE` for `AND`, `FALSE` for `OR`): preserve
        // existing `out[orig_i]` (`identity_val` or `NULL`) and keep active.
        next_active.push_back(orig_i);
      }
    }

    if (next_active.empty()) {
      break;
    }

    if (arg_idx + 1 < bool_expr.args.size() &&
        next_active.size() < cur_count) {
      active_sel.indices.swap(next_active);
      working_chunk = chunk;
      working_chunk.Slice(active_sel, active_sel.size());
      cur_chunk = &working_chunk;
      using_selection = true;
    }
  }

  return Status::Ok();
}

Status EvalNullTest(const BoundNullTestExpr& nt, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx) {
  if (nt.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundNullTestExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector arg_vec(nt.arg->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*nt.arg, chunk, &arg_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  const bool want_null = (nt.op == NullTestOp::IS_NULL);

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    const bool is_null = arg_vec.IsNull(0);
    out->SetConstant(Value::MakeBool(want_null ? is_null : !is_null));
    return Status::Ok();
  }

  // Fast-path when `arg_vec` is typed and its ValidityMask guarantees no NULLs.
  if (arg_vec.type().id != TypeId::SQL_NULL && arg_vec.validity().AllValid()) {
    out->SetConstant(Value::MakeBool(!want_null));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    const bool is_null = arg_vec.IsNull(i);
    out->SetBool(i, want_null ? is_null : !is_null);
  }
  return Status::Ok();
}

Status EvalCast(const BoundCastExpr& cast, const DataChunk& chunk, Vector* out,
                const ExecContext* ctx) {
  if (cast.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundCastExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector arg_vec(cast.arg->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*cast.arg, chunk, &arg_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  if (arg_vec.type() == cast.return_type) {
    out->Reference(arg_vec);
    return Status::Ok();
  }

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    auto res = arg_vec.GetValue(0).CastTo(cast.return_type);
    if (!res.ok()) {
      return res.status();
    }
    out->SetConstant(res.value());
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (arg_vec.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    auto res = arg_vec.GetValue(i).CastTo(cast.return_type);
    if (!res.ok()) {
      return res.status();
    }
    out->SetValue(i, res.value());
  }
  return Status::Ok();
}

// Evaluates `CASE WHEN c_0 THEN r_0 ... [ELSE e] END` with strict per-row
// short-circuiting via `SelectionVector` + `DataChunk::Slice`:
//   - Each `WHEN` condition runs ONLY on still-undecided rows.
//   - Each `THEN` expression runs ONLY on rows where its `WHEN` evaluated to
//     non-NULL `TRUE` (so untaken branches like `CASE WHEN x = 0 THEN 0 ELSE
//     10 / x END` never trigger `22012` on rows where `x = 0`).
//   - `ELSE` runs ONLY on rows left undecided after all `WHEN`s (defaulting to
//     `NULL` when `else_expr == nullptr`).
Status EvalCase(const BoundCaseExpr& cs, const DataChunk& chunk, Vector* out,
                const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  out->Reset(count);

  SelectionVector remaining_sel;
  std::vector<uint32_t> next_remaining;
  std::vector<uint32_t> matched_orig;
  next_remaining.reserve(count);
  matched_orig.reserve(count);

  DataChunk working_chunk;
  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;
  bool all_decided = false;

  for (const BoundCaseWhen& w : cs.whens) {
    if (w.cond == nullptr || w.result == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundCaseExpr missing condition or result");
    }

    const size_t cur_count = cur_chunk->size();
    Vector cond_vec(w.cond->return_type, cur_count);
    Status st =
        ExpressionExecutor::Evaluate(*w.cond, *cur_chunk, &cond_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    matched_orig.clear();
    next_remaining.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (!cond_vec.IsNull(j) && cond_vec.GetBool(j)) {
        matched_orig.push_back(orig_i);
      } else {
        next_remaining.push_back(orig_i);
      }
    }

    if (!matched_orig.empty()) {
      if (matched_orig.size() == count) {
        Vector res_vec(cs.return_type, count);
        st = ExpressionExecutor::Evaluate(*w.result, chunk, &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < count; ++k) {
          CopyVectorElement(res_vec, k, out, k);
        }
      } else {
        SelectionVector match_sel;
        match_sel.indices = matched_orig;
        DataChunk match_chunk = chunk;
        match_chunk.Slice(match_sel, match_sel.size());

        Vector res_vec(cs.return_type, match_sel.size());
        st =
            ExpressionExecutor::Evaluate(*w.result, match_chunk, &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < matched_orig.size(); ++k) {
          CopyVectorElement(res_vec, k, out, matched_orig[k]);
        }
      }
    }

    if (next_remaining.empty()) {
      all_decided = true;
      break;
    }

    if (next_remaining.size() < cur_count) {
      remaining_sel.indices.swap(next_remaining);
      working_chunk = chunk;
      working_chunk.Slice(remaining_sel, remaining_sel.size());
      cur_chunk = &working_chunk;
      using_selection = true;
    }
  }

  if (all_decided) {
    return Status::Ok();
  }

  const size_t rem_count = cur_chunk->size();
  if (cs.else_expr == nullptr) {
    for (size_t j = 0; j < rem_count; ++j) {
      const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      out->SetNull(orig_i);
    }
    return Status::Ok();
  }

  Vector else_vec(cs.return_type, rem_count);
  Status st =
      ExpressionExecutor::Evaluate(*cs.else_expr, *cur_chunk, &else_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  for (size_t j = 0; j < rem_count; ++j) {
    const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                            : static_cast<uint32_t>(j);
    CopyVectorElement(else_vec, j, out, orig_i);
  }
  return Status::Ok();
}

// Evaluates `COALESCE(arg0, arg1, ...)` with per-row short-circuiting so
// remaining arguments are never evaluated on rows that already yielded non-NULL.
Status EvalCoalesce(const BoundCoalesceExpr& co, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  out->Reset(count);

  SelectionVector remaining_sel;
  std::vector<uint32_t> next_remaining;
  next_remaining.reserve(count);

  DataChunk working_chunk;
  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < co.args.size(); ++arg_idx) {
    const auto& arg_ptr = co.args[arg_idx];
    if (arg_ptr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundCoalesceExpr missing argument");
    }

    const size_t cur_count = cur_chunk->size();
    Vector arg_vec(co.return_type, cur_count);
    Status st =
        ExpressionExecutor::Evaluate(*arg_ptr, *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    next_remaining.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (arg_vec.IsNull(j)) {
        next_remaining.push_back(orig_i);
      } else {
        CopyVectorElement(arg_vec, j, out, orig_i);
      }
    }

    if (next_remaining.empty()) {
      break;
    }

    if (arg_idx + 1 < co.args.size() && next_remaining.size() < cur_count) {
      remaining_sel.indices.swap(next_remaining);
      working_chunk = chunk;
      working_chunk.Slice(remaining_sel, remaining_sel.size());
      cur_chunk = &working_chunk;
      using_selection = true;
    }
  }

  for (uint32_t orig_i : next_remaining) {
    out->SetNull(orig_i);
  }
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Public ExpressionExecutor Entry Points
// -----------------------------------------------------------------------------

Status ExpressionExecutor::Evaluate(const BoundExpr& expr,
                                    const DataChunk& chunk, Vector* out,
                                    const ExecContext* ctx) {
  if (out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Evaluate: out vector is null");
  }

  if (expr.return_type.id != TypeId::SQL_NULL &&
      out->type() != expr.return_type) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Evaluate: output vector type mismatch");
  }

  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      expr_detail::SetConstantPreservingType(out, c.value);
      return Status::Ok();
    }

    case BoundExprKind::PARAM:
      return EvalParam(static_cast<const BoundParamExpr&>(expr), chunk, out,
                       ctx);

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(expr);
      if (ref.col_idx >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: BoundColumnRefExpr col_idx out of bounds");
      }
      const Vector& src_col = chunk.data(ref.col_idx);
      if (src_col.type() != expr.return_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: BoundColumnRefExpr column type mismatch");
      }
      if (src_col.type().id == TypeId::SQL_NULL &&
          out->type().id != TypeId::SQL_NULL) {
        if (chunk.size() == 0) {
          out->Reset(0);
        } else {
          out->SetConstant(Value::Null(out->type()));
        }
        return Status::Ok();
      }
      out->Reference(src_col);
      return Status::Ok();
    }

    case BoundExprKind::OUTER_COLUMN_REF:
      return expr_detail::EvalOuterColumnRef(
          static_cast<const BoundOuterColRefExpr&>(expr), chunk, out, ctx);

    case BoundExprKind::UNARY:
      return EvalUnary(static_cast<const BoundUnaryExpr&>(expr), chunk, out,
                       ctx);

    case BoundExprKind::BINARY:
      return EvalBinary(static_cast<const BoundBinaryExpr&>(expr), chunk, out,
                        ctx);

    case BoundExprKind::BOOL:
      return EvalBool(static_cast<const BoundBoolExpr&>(expr), chunk, out,
                      ctx);

    case BoundExprKind::NULL_TEST:
      return EvalNullTest(static_cast<const BoundNullTestExpr&>(expr), chunk,
                          out, ctx);

    case BoundExprKind::CAST:
      return EvalCast(static_cast<const BoundCastExpr&>(expr), chunk, out,
                      ctx);

    case BoundExprKind::CASE:
      return EvalCase(static_cast<const BoundCaseExpr&>(expr), chunk, out,
                      ctx);

    case BoundExprKind::COALESCE:
      return EvalCoalesce(static_cast<const BoundCoalesceExpr&>(expr), chunk,
                          out, ctx);

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      if (sf.func == nullptr || sf.func->eval == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "BoundScalarFuncExpr missing ScalarFunction descriptor");
      }
      if (sf.args.size() < sf.func->min_args ||
          sf.args.size() > sf.func->max_args) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "BoundScalarFuncExpr argument count mismatch");
      }

      const size_t count = chunk.size();
      if (count == 0) {
        out->Reset(0);
        return Status::Ok();
      }

      std::vector<Vector> arg_vecs;
      arg_vecs.reserve(sf.args.size());
      bool all_const = true;
      for (const auto& arg_expr : sf.args) {
        if (arg_expr == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "BoundScalarFuncExpr encountered null argument");
        }
        arg_vecs.emplace_back(arg_expr->return_type, count);
        Status st =
            ExpressionExecutor::Evaluate(*arg_expr, chunk, &arg_vecs.back(), ctx);
        if (!st.ok()) {
          return st;
        }
        all_const &= (arg_vecs.back().vector_type() == VectorType::CONSTANT);
      }

      // Never allow `VOLATILE` scalar functions (e.g. `nextval`, `setval`,
      // `pg_sleep`) to collapse a multi-row chunk into a single
      // `VectorType::CONSTANT` result even when every argument is a constant
      // literal: each input row must invoke the function independently.
      if (sf.func->volatility == FunctionVolatility::VOLATILE) {
        all_const = false;
      }

      return sf.func->eval(sf, arg_vecs, all_const, count, out, ctx);
    }

    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::WINDOW:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: aggregate/GROUPING/window expression "
          "evaluation requires dedicated operator");

    case BoundExprKind::SUBQUERY:
      return expr_detail::EvalSubquery(
          static_cast<const BoundSubqueryExpr&>(expr), chunk, out, ctx);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown BoundExprKind");
}

Result<size_t> ExpressionExecutor::Select(const BoundExpr& predicate,
                                          const DataChunk& chunk,
                                          SelectionVector* sel,
                                          const ExecContext* ctx) {
  if (sel == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Select: sel is null");
  }

  if (predicate.return_type.id != TypeId::BOOLEAN &&
      predicate.return_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of WHERE must be type BOOLEAN, not type " +
                             predicate.return_type.Name());
  }

  sel->clear();
  const size_t count = chunk.size();
  if (count == 0) {
    return size_t{0};
  }

  Vector pred_vec(LogicalType{TypeId::BOOLEAN}, count);
  Status st = Evaluate(predicate, chunk, &pred_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  if (pred_vec.type().id == TypeId::SQL_NULL) {
    return size_t{0};
  }

  if (pred_vec.vector_type() == VectorType::CONSTANT) {
    if (pred_vec.IsNull(0) || !pred_vec.GetBool(0)) {
      return size_t{0};
    }
    sel->resize(count);
    for (size_t i = 0; i < count; ++i) {
      sel->indices[i] = static_cast<uint32_t>(i);
    }
    return count;
  }

  sel->reserve(count);
  if (pred_vec.vector_type() == VectorType::FLAT &&
      pred_vec.validity().AllValid()) {
    const uint8_t* flags = pred_vec.GetData<uint8_t>();
    for (size_t i = 0; i < count; ++i) {
      if (flags[i] != 0) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return sel->size();
  }

  for (size_t i = 0; i < count; ++i) {
    if (!pred_vec.IsNull(i) && pred_vec.GetBool(i)) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
  return sel->size();
}

}  // namespace rocksql
