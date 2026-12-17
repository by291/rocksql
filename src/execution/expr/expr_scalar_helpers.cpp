// =============================================================================
// execution/expr/expr_scalar_helpers.cpp — Row-Level Scalar Expression Helpers
// =============================================================================
//
// Implements fallback and cold-type row-level binary, distinct, and unary
// evaluation helpers (`EvalBinaryNonNullRow`, `EvalDistinctRow`,
// `EvalUnaryRow`) plus recursive `NUMERIC` rescale inspection
// (`NeedsRecursiveNumericRescale`).
// =============================================================================

#include "execution/expr/expr_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/vector_codec.hpp"
#include "common/types/vector_ops.hpp"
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
  const char* range_msg = std::is_same_v<IntT, int32_t> ? "integer out of range"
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
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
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
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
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

}  // namespace

namespace expr_detail {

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
                            Vector* out, size_t out_idx,
                            const TimeZoneSpec* tz) {
  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;

  // 1. Dedicated JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`,
  //    `?|`, `?&`, `#-`) and `JSONB - TEXT/INT4`.
  //    All read-only operators inspect Binary JSONB slices directly with zero
  //    DOM allocation; only mutating operators (`#-`, `-`) decode to `JsonbNode`.
  if (l_tid == TypeId::JSONB &&
      (op == BinaryOp::JSON_GET || op == BinaryOp::JSON_GET_TEXT ||
       op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
       op == BinaryOp::JSON_CONTAINS || op == BinaryOp::JSON_CONTAINED_BY ||
       op == BinaryOp::JSON_EXISTS || op == BinaryOp::JSON_EXISTS_ANY ||
       op == BinaryOp::JSON_EXISTS_ALL || op == BinaryOp::JSON_DELETE_PATH ||
       op == BinaryOp::JSON_PATH_EXISTS || op == BinaryOp::JSON_PATH_MATCH ||
       op == BinaryOp::SUB)) {
    const std::string_view lhs_bin = left_vec.GetJsonb(row_idx);

    if (op == BinaryOp::JSON_GET || op == BinaryOp::JSON_GET_TEXT) {
      std::optional<std::string_view> target;
      if (r_tid == TypeId::TEXT) {
        target = jsonb::BinaryGetField(lhs_bin, right_vec.GetText(row_idx));
      } else if (r_tid == TypeId::INT4) {
        target = jsonb::BinaryGetIndex(lhs_bin, right_vec.GetInt4(row_idx));
      } else {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "ExpressionExecutor: unexpected JSONB -> RHS");
      }

      if (!target.has_value()) {
        out->SetNull(out_idx);
        return Status::Ok();
      }
      if (op == BinaryOp::JSON_GET) {
        out->SetJsonb(out_idx, *target);
        return Status::Ok();
      }
      auto txt = jsonb::BinaryToText(*target);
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
      const auto target = jsonb::BinaryExtractPath(lhs_bin, path);
      if (!target.has_value()) {
        out->SetNull(out_idx);
        return Status::Ok();
      }
      if (op == BinaryOp::JSON_PATH) {
        out->SetJsonb(out_idx, *target);
        return Status::Ok();
      }
      auto txt = jsonb::BinaryToText(*target);
      if (!txt.has_value()) {
        out->SetNull(out_idx);
      } else {
        out->SetText(out_idx, *txt);
      }
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_CONTAINS || op == BinaryOp::JSON_CONTAINED_BY) {
      const std::string_view rhs_bin = right_vec.GetJsonb(row_idx);
      const bool res = (op == BinaryOp::JSON_CONTAINS)
                           ? jsonb::BinaryContains(lhs_bin, rhs_bin)
                           : jsonb::BinaryContains(rhs_bin, lhs_bin);
      out->SetBool(out_idx, res);
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_PATH_EXISTS || op == BinaryOp::JSON_PATH_MATCH) {
      auto compiled = jsonpath::ParseJsonPath(right_vec.GetJsonpath(row_idx));
      if (!compiled.ok()) {
        return compiled.status();
      }
      jsonpath::JsonPathEvalOptions opts;
      opts.silent = true;
      opts.use_tz = false;
      opts.tz = (tz != nullptr) ? tz : UtcTimeZone().get();
      if (op == BinaryOp::JSON_PATH_MATCH) {
        auto res = jsonpath::EvalJsonPathMatch(lhs_bin, *compiled.value(), opts);
        if (!res.ok()) {
          return res.status();
        }
        if (!res.value().has_value()) {
          out->SetNull(out_idx);
        } else {
          out->SetBool(out_idx, *res.value());
        }
      } else {
        auto res =
            jsonpath::EvalJsonPathExists(lhs_bin, *compiled.value(), opts);
        if (!res.ok()) {
          return res.status();
        }
        out->SetBool(out_idx, res.value());
      }
      return Status::Ok();
    }

    if (op == BinaryOp::JSON_EXISTS) {
      out->SetBool(out_idx,
                   jsonb::BinaryExists(lhs_bin, right_vec.GetText(row_idx)));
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
          if (jsonb::BinaryExists(lhs_bin, k)) {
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
        if (!jsonb::BinaryExists(lhs_bin, keys[i])) {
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
        out->SetJsonb(out_idx, lhs_bin);
        return Status::Ok();
      }
      auto res = jsonb::BinaryJsonbDeletePath(lhs_bin, path);
      if (!res.ok()) {
        return res.status();
      }
      out->SetJsonb(out_idx, res.value());
      return Status::Ok();
    }

    if (op == BinaryOp::SUB) {
      if (r_tid == TypeId::TEXT) {
        auto res =
            jsonb::BinaryJsonbDeleteKey(lhs_bin, right_vec.GetText(row_idx));
        if (!res.ok()) {
          return res.status();
        }
        out->SetJsonb(out_idx, res.value());
        return Status::Ok();
      }
      if (r_tid == TypeId::INT4) {
        auto res =
            jsonb::BinaryJsonbDeleteIndex(lhs_bin, right_vec.GetInt4(row_idx));
        if (!res.ok()) {
          return res.status();
        }
        out->SetJsonb(out_idx, res.value());
        return Status::Ok();
      }
      if (r_tid == TypeId::ARRAY) {
        std::vector<std::string> keys;
        bool has_null = false;
        if (!ExtractTextArrayStringsFromVec(right_vec, row_idx, &keys,
                                            &has_null)) {
          return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                               "malformed array literal for jsonb delete");
        }
        std::vector<std::string_view> key_views;
        key_views.reserve(keys.size());
        for (const std::string& k : keys) {
          key_views.push_back(k);
        }
        auto res = jsonb::BinaryJsonbDeleteKeys(lhs_bin, key_views);
        if (!res.ok()) {
          return res.status();
        }
        out->SetJsonb(out_idx, res.value());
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
    PgInterval iv = (l_tid == TypeId::INTERVAL)
                        ? left_vec.GetInterval(row_idx)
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
    PgInterval iv = (l_tid == TypeId::INTERVAL)
                        ? left_vec.GetInterval(row_idx)
                        : right_vec.GetInterval(row_idx);
    if (op == BinaryOp::SUB) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return neg.status();
      }
      iv = neg.value();
    }
    auto res = datetime_utils::AddIntervalToTimestampTz(tz_us, iv, tz);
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
    auto res = (op == BinaryOp::DIV)
                   ? datetime_utils::DivideInterval(iv, factor)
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
      Status st = EvalIntBinaryScalar<int32_t>(op, left_vec.GetInt4(row_idx),
                                               right_vec.GetInt4(row_idx),
                                               &bool_res, &int_res);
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
      Status st = EvalIntBinaryScalar<int64_t>(op, left_vec.GetInt8(row_idx),
                                               right_vec.GetInt8(row_idx),
                                               &bool_res, &int_res);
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
                                        right_vec.GetFloat8(row_idx), &bool_res,
                                        &float_res);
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
        const bool negated = (op == BinaryOp::REGEX_NOT_MATCH ||
                              op == BinaryOp::REGEX_NOT_IMATCH);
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
        auto merged = jsonb::BinaryJsonbConcat(l_sv, r_sv);
        if (!merged.ok()) {
          return merged.status();
        }
        out->SetJsonb(out_idx, merged.value());
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for JSONB");
      }
      const int cmp = jsonb::CompareBinary(l_sv, r_sv);
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, cmp, 0));
      return Status::Ok();
    }

    case TypeId::JSONPATH:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator not supported for type JSONPATH");

    case TypeId::VECTOR: {
      const std::string_view l_sv = left_vec.GetVectorBytes(row_idx);
      const std::string_view r_sv = right_vec.GetVectorBytes(row_idx);
      if (op == BinaryOp::ADD) {
        auto res = vector_ops::VectorAddBytes(l_sv, r_sv);
        if (!res.ok()) {
          return res.status();
        }
        out->SetVectorBytes(out_idx, res.value());
        return Status::Ok();
      }
      if (op == BinaryOp::SUB) {
        auto res = vector_ops::VectorSubBytes(l_sv, r_sv);
        if (!res.ok()) {
          return res.status();
        }
        out->SetVectorBytes(out_idx, res.value());
        return Status::Ok();
      }
      if (op == BinaryOp::MUL) {
        auto res = vector_ops::VectorMulBytes(l_sv, r_sv);
        if (!res.ok()) {
          return res.status();
        }
        out->SetVectorBytes(out_idx, res.value());
        return Status::Ok();
      }
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator invalid for VECTOR");
      }
      const int cmp = vector_codec::CompareVectorBytes(l_sv, r_sv);
      out->SetBool(out_idx, expr_detail::ApplyComparison(op, cmp, 0));
      return Status::Ok();
    }

    case TypeId::GEOMETRY: {
      if (!expr_detail::IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator invalid for GEOMETRY");
      }
      const int cmp = geometry_codec::CompareGeometryBytes(
          left_vec.GetGeometryBytes(row_idx),
          right_vec.GetGeometryBytes(row_idx));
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
      eq = expr_detail::ApplyFloat8Comparison(BinaryOp::EQ,
                                              left_vec.GetFloat8(row_idx),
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
      eq = jsonb::CompareBinary(left_vec.GetJsonb(row_idx),
                                right_vec.GetJsonb(row_idx)) == 0;
      break;
    case TypeId::JSONPATH:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "IS DISTINCT FROM not supported for type JSONPATH");
    case TypeId::VECTOR:
      eq =
          left_vec.GetVectorBytes(row_idx) == right_vec.GetVectorBytes(row_idx);
      break;
    case TypeId::GEOMETRY:
      eq = geometry_codec::CompareGeometryBytes(
               left_vec.GetGeometryBytes(row_idx),
               right_vec.GetGeometryBytes(row_idx)) == 0;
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

Status EvalUnaryRow(UnaryOp op, const LogicalType& return_type,
                    const Vector& arg_vec, size_t in_idx, Vector* dst,
                    size_t out_idx) {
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
      case TypeId::JSONPATH:
      case TypeId::VECTOR:
      case TypeId::GEOMETRY:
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
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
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

}  // namespace expr_detail
}  // namespace rocksql
