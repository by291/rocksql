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

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"
#include "common/types/jsonb_utils.hpp"
#include "execution/expr/expr_internal.hpp"
#include "execution/expr/vector_kernels.hpp"
#include "execution/functions/builtin_kernels.hpp"
#include "execution/tuple_utils.hpp"
#include "planner/const_eval.hpp"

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
      auto lhs_res = jsonb::DecodeBinaryToNode(lhs_bin);
      if (!lhs_res.ok()) {
        return lhs_res.status();
      }
      const jsonb::JsonbNode res = jsonb::JsonbDeletePath(lhs_res.value(), path);
      out->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(res));
      return Status::Ok();
    }

    if (op == BinaryOp::SUB) {
      auto lhs_res = jsonb::DecodeBinaryToNode(lhs_bin);
      if (!lhs_res.ok()) {
        return lhs_res.status();
      }
      if (r_tid == TypeId::TEXT) {
        const jsonb::JsonbNode res =
            jsonb::JsonbDeleteKey(lhs_res.value(), right_vec.GetText(row_idx));
        out->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(res));
        return Status::Ok();
      }
      if (r_tid == TypeId::INT4) {
        auto res =
            jsonb::JsonbDeleteIndex(lhs_res.value(), right_vec.GetInt4(row_idx));
        if (!res.ok()) {
          return res.status();
        }
        out->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(res.value()));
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
        auto ln = jsonb::DecodeBinaryToNode(l_sv);
        if (!ln.ok()) {
          return ln.status();
        }
        auto rn = jsonb::DecodeBinaryToNode(r_sv);
        if (!rn.ok()) {
          return rn.status();
        }
        const jsonb::JsonbNode merged = jsonb::JsonbConcat(ln.value(), rn.value());
        out->SetJsonb(out_idx, jsonb::EncodeNodeToBinary(merged));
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
      eq = jsonb::CompareBinary(left_vec.GetJsonb(row_idx),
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
// Persistent Per-Node Expression State (`ExpressionState`)
// -----------------------------------------------------------------------------

}  // namespace

// Mutable per-worker evaluation state mirroring one `PhysicalExpr` node.
// Pre-allocates reusable intermediate `Vector`s, control-flow `SelectionVector`
// and `DataChunk` scratch, `UnifiedVectorFormat` unpack slots, and lazy 1-slot
// `CompiledLikePattern` / Google `RE2` (`CompiledPosixRegex`) pattern caches.
struct ExpressionState {
  const PhysicalExpr* expr = nullptr;
  // Non-negative index into `CsePlan::slots` when this node references a shared
  // common subexpression slot (`-1` for normal inline evaluation).
  int32_t cse_slot_id = -1;
  std::vector<std::unique_ptr<ExpressionState>> children;
  std::vector<Vector> child_vecs;
  std::optional<Vector> const_scratch;

  // Reusable layout-unification views (`<= 1024` rows allocate zero memory).
  UnifiedVectorFormat left_fmt;
  UnifiedVectorFormat right_fmt;

  // Reusable control-flow scratch for `BOOL`, `CASE`, and `COALESCE`.
  // Always cleared via RAII `DataChunk::Clear()` before returning so shallow
  // column references never pin upstream `VectorBuffer`s across chunks.
  SelectionVector active_sel;
  SelectionVector match_sel;
  std::vector<uint32_t> next_active;
  std::vector<uint32_t> matched_orig;
  DataChunk working_chunk;
  DataChunk match_chunk;

  // Reusable boolean predicate buffer owned by root states for `Select()`.
  std::optional<Vector> select_pred_vec;

  // Lazy NULL-safe 1-slot pattern caches for `LIKE`/`ILIKE` and POSIX regex.
  bool has_like_cache = false;
  bool like_cache_icase = false;
  std::string like_cache_pat;
  text_utils::CompiledLikePattern compiled_like;

  bool has_regex_cache = false;
  bool regex_cache_icase = false;
  std::string regex_cache_pat;
  text_utils::CompiledPosixRegex compiled_regex;
};

// Materialized common subexpression slot owned by `CsePlan` (opaque pimpl).
// Holds the canonical `ExpressionState` subtree, a persistent reusable result
// `Vector` (allocated once and reused in-place across chunks when privately
// owned), the last evaluated batch epoch, and a `borrowed_from_input` flag
// recording whether `value` currently aliases an upstream `chunk` or nested
// `CseSlot` buffer that MUST be released on `BatchScope` exit.
struct CseSlot {
  const PhysicalExpr* expr = nullptr;
  std::unique_ptr<ExpressionState> state;
  Vector value{LogicalType{TypeId::INVALID}, 0u};
  uint64_t eval_epoch = 0;
  bool borrowed_from_input = false;
};

// Opaque per-`ExpressionExecutor` DAG CSE plan shared across all registered
// expressions in one epoch-scoped batch.
struct CsePlan {
  std::vector<CseSlot> slots;
  uint64_t current_epoch = 0;
  const DataChunk* batch_chunk = nullptr;
};

namespace {

[[nodiscard]] bool IsRegexBinaryOp(BinaryOp op) noexcept {
  return op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
         op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH;
}

// Builds an `ExpressionState` tree mirroring `expr` defensively (tolerating
// malformed null child pointers so runtime evaluation reports `INTERNAL_ERROR`
// cleanly without crashing in `AddExpression()`).
std::unique_ptr<ExpressionState> InitExpressionState(const PhysicalExpr& expr) {
  auto state = std::make_unique<ExpressionState>();
  state->expr = &expr;

  auto add_child = [&](const PhysicalExpr* child) {
    if (child == nullptr) {
      state->children.push_back(nullptr);
      state->child_vecs.emplace_back(LogicalType{TypeId::INVALID}, 0);
      return;
    }
    state->children.push_back(InitExpressionState(*child));
    // Lazy-size intermediate child vectors at capacity `0`: `EvaluateNode()`
    // calls `out->Reset(count)` / `SetConstant()` / `Reference()` on first
    // use, so 1-row OLTP expressions allocate 1-slot buffers while 1024-row
    // OLAP batches grow once to `1024` and reuse cleanly across all chunks.
    state->child_vecs.emplace_back(child->return_type, 0u);
  };

  switch (expr.kind) {
    case PhysicalExprKind::UNARY: {
      const auto& u = static_cast<const PhysicalUnaryExpr&>(expr);
      add_child(u.arg.get());
      break;
    }
    case PhysicalExprKind::BINARY: {
      const auto& b = static_cast<const PhysicalBinaryExpr&>(expr);
      add_child(b.left.get());
      add_child(b.right.get());
      break;
    }
    case PhysicalExprKind::BOOL: {
      const auto& bl = static_cast<const PhysicalBoolExpr&>(expr);
      state->children.reserve(bl.args.size());
      state->child_vecs.reserve(bl.args.size());
      for (const auto& arg : bl.args) {
        add_child(arg.get());
      }
      break;
    }
    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(expr);
      add_child(nt.arg.get());
      break;
    }
    case PhysicalExprKind::CAST: {
      const auto& c = static_cast<const PhysicalCastExpr&>(expr);
      add_child(c.arg.get());
      break;
    }
    case PhysicalExprKind::CASE: {
      const auto& cs = static_cast<const PhysicalCaseExpr&>(expr);
      const size_t n = cs.whens.size() * 2 + (cs.else_expr ? 1u : 0u);
      state->children.reserve(n);
      state->child_vecs.reserve(n);
      for (const PhysicalCaseWhen& w : cs.whens) {
        add_child(w.cond.get());
        add_child(w.result.get());
      }
      if (cs.else_expr != nullptr) {
        add_child(cs.else_expr.get());
      }
      break;
    }
    case PhysicalExprKind::COALESCE: {
      const auto& co = static_cast<const PhysicalCoalesceExpr&>(expr);
      state->children.reserve(co.args.size());
      state->child_vecs.reserve(co.args.size());
      for (const auto& arg : co.args) {
        add_child(arg.get());
      }
      break;
    }
    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(expr);
      state->children.reserve(sf.args.size());
      state->child_vecs.reserve(sf.args.size());
      for (const auto& arg : sf.args) {
        add_child(arg.get());
      }
      break;
    }
    case PhysicalExprKind::SUBQUERY: {
      const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
      if (sub.test_expr != nullptr) {
        add_child(sub.test_expr.get());
      }
      break;
    }
    case PhysicalExprKind::CONSTANT:
    case PhysicalExprKind::PARAM:
    case PhysicalExprKind::COLUMN_REF:
    case PhysicalExprKind::OUTER_COLUMN_REF:
      break;
  }

  return state;
}

// Ensures `state->const_scratch` is ready as a 1-row flat buffer of `type`.
Vector& GetConstScratch(ExpressionState* state, LogicalType type) {
  if (!state->const_scratch.has_value() ||
      state->const_scratch->type() != type) {
    state->const_scratch.emplace(type, 1);
  } else {
    state->const_scratch->Reset(1);
  }
  return *state->const_scratch;
}

// RAII guard releasing ONLY externally shared `VectorBuffer` references from
// `state->child_vecs` on exit so `COLUMN_REF` / identity `CAST` children never
// pin upstream `DataChunk` buffers across batches, while privately owned
// computed buffers stay resident for zero-allocation reuse.
struct ChildVecReleaseGuard {
  std::vector<Vector>* vecs = nullptr;
  ~ChildVecReleaseGuard() noexcept {
    if (vecs == nullptr) {
      return;
    }
    for (Vector& v : *vecs) {
      v.ReleaseSharedRef();
    }
  }
};

// RAII guard clearing `working_chunk` and `match_chunk` on every return path
// (including errors) so shallow column slices never pin upstream chunk buffers.
struct WorkingChunkClearGuard {
  ExpressionState* state = nullptr;
  ~WorkingChunkClearGuard() noexcept {
    if (state != nullptr) {
      state->working_chunk.Clear();
      state->match_chunk.Clear();
    }
  }
};

// -----------------------------------------------------------------------------
// Size-Ordered, Nested-Safe DAG CSE Collection Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] inline uint64_t HashCombine64(uint64_t seed,
                                            uint64_t value) noexcept {
  seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
  return seed;
}

[[nodiscard]] inline uint64_t HashLogicalTypeTag(const LogicalType& t) noexcept {
  uint64_t h = static_cast<uint64_t>(t.id);
  h = HashCombine64(h, static_cast<uint64_t>(t.precision));
  h = HashCombine64(h, static_cast<uint64_t>(t.scale));
  return h;
}

// Flat DFS pre-order record for one eligible pure non-leaf AST node.
// `owner_slot` points to the owning `std::unique_ptr<ExpressionState>` inside
// either `ExpressionExecutor::states_` or a parent `ExpressionState::children`
// vector. Moving an ancestor's `std::unique_ptr` into `CseSlot::state` keeps
// the heap-allocated `ExpressionState` (and its `children` buffer) at the exact
// same address, so descendant `owner_slot` pointers remain valid throughout
// `RebuildCse()` as long as they stay `active`.
struct CseNodeRecord {
  const PhysicalExpr* expr = nullptr;
  std::unique_ptr<ExpressionState>* owner_slot = nullptr;
  size_t subtree_size = 0;
  uint64_t structural_hash = 0;
  size_t enter = 0;
  size_t exit = 0;
  bool active = false;
};

struct CseWalkResult {
  bool pure = false;
  size_t subtree_size = 0;
  uint64_t hash = 0;
};

// Recursively walks an unconditional expression subtree, collecting pure
// non-leaf candidate nodes (`UNARY`, `BINARY`, `NULL_TEST`, `CAST`, non-
// volatile `SCALAR_FUNC`) in DFS pre-order so every subtree spans `[enter,
// exit)` in `*nodes`.
//
// Hard barriers (NEVER descend into or deduplicate across):
//   - `CASE`, `COALESCE`, `BOOL` (`AND`/`OR`/`NOT`): short-circuiting and
//     sliced `working_chunk` evaluation make hoisting unsafe.
//   - `SUBQUERY`: may invoke subplan execution / correlated outer frames.
//   - `SCALAR_FUNC` with `func == nullptr`, `eval == nullptr`, or
//     `FunctionVolatility::VOLATILE` (`random()`, `nextval()`, etc.).
//   - Any malformed null `PhysicalExpr*` or `ExpressionState*` child.
CseWalkResult CollectCseNodes(const PhysicalExpr* expr,
                              std::unique_ptr<ExpressionState>* owner_slot,
                              std::vector<CseNodeRecord>* nodes) {
  if (expr == nullptr || owner_slot == nullptr || *owner_slot == nullptr) {
    return CseWalkResult{false, 0, 0};
  }

  ExpressionState* state = owner_slot->get();
  uint64_t h = HashCombine64(static_cast<uint64_t>(expr->kind),
                             HashLogicalTypeTag(expr->return_type));

  switch (expr->kind) {
    // Leaves are O(1) zero-copy / constant and are never placed in CSE slots,
    // but contribute to parent `subtree_size` and `structural_hash`.
    case PhysicalExprKind::CONSTANT: {
      const auto& c = static_cast<const PhysicalConstantExpr&>(*expr);
      h = HashCombine64(h, c.value.IsNull() ? 1ULL : 2ULL);
      return CseWalkResult{true, 1, h};
    }
    case PhysicalExprKind::PARAM: {
      const auto& p = static_cast<const PhysicalParamExpr&>(*expr);
      h = HashCombine64(h, static_cast<uint64_t>(p.param_idx));
      return CseWalkResult{true, 1, h};
    }
    case PhysicalExprKind::COLUMN_REF: {
      const auto& col = static_cast<const PhysicalColumnRefExpr&>(*expr);
      h = HashCombine64(h, static_cast<uint64_t>(col.col_idx));
      return CseWalkResult{true, 1, h};
    }
    case PhysicalExprKind::OUTER_COLUMN_REF: {
      const auto& oc = static_cast<const PhysicalOuterColRefExpr&>(*expr);
      h = HashCombine64(h, static_cast<uint64_t>(oc.outer_depth));
      h = HashCombine64(h, static_cast<uint64_t>(oc.outer_col_idx));
      return CseWalkResult{true, 1, h};
    }

    // Hard descent barriers: never collect or descend into short-circuiting or
    // subquery expressions.
    case PhysicalExprKind::BOOL:
    case PhysicalExprKind::CASE:
    case PhysicalExprKind::COALESCE:
    case PhysicalExprKind::SUBQUERY:
      return CseWalkResult{false, 0, 0};

    case PhysicalExprKind::UNARY: {
      const auto& u = static_cast<const PhysicalUnaryExpr&>(*expr);
      if (u.arg == nullptr || state->children.size() < 1 ||
          state->children[0] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult child =
          CollectCseNodes(u.arg.get(), &state->children[0], nodes);
      const size_t exit = nodes->size();
      if (!child.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, static_cast<uint64_t>(u.op));
      h = HashCombine64(h, child.hash);
      const size_t sz = 1 + child.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] = CseNodeRecord{expr, owner_slot, sz, h, enter, exit,
                                      eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::BINARY: {
      const auto& b = static_cast<const PhysicalBinaryExpr&>(*expr);
      if (b.left == nullptr || b.right == nullptr ||
          state->children.size() < 2 || state->children[0] == nullptr ||
          state->children[1] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult lhs =
          CollectCseNodes(b.left.get(), &state->children[0], nodes);
      const CseWalkResult rhs =
          CollectCseNodes(b.right.get(), &state->children[1], nodes);
      const size_t exit = nodes->size();
      if (!lhs.pure || !rhs.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, static_cast<uint64_t>(b.op));
      h = HashCombine64(h, lhs.hash);
      h = HashCombine64(h, rhs.hash);
      const size_t sz = 1 + lhs.subtree_size + rhs.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] = CseNodeRecord{expr, owner_slot, sz, h, enter, exit,
                                      eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(*expr);
      if (nt.arg == nullptr || state->children.size() < 1 ||
          state->children[0] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult child =
          CollectCseNodes(nt.arg.get(), &state->children[0], nodes);
      const size_t exit = nodes->size();
      if (!child.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, static_cast<uint64_t>(nt.op));
      h = HashCombine64(h, child.hash);
      const size_t sz = 1 + child.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] = CseNodeRecord{expr, owner_slot, sz, h, enter, exit,
                                      eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::CAST: {
      const auto& c = static_cast<const PhysicalCastExpr&>(*expr);
      if (c.arg == nullptr || state->children.size() < 1 ||
          state->children[0] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult child =
          CollectCseNodes(c.arg.get(), &state->children[0], nodes);
      const size_t exit = nodes->size();
      if (!child.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, child.hash);
      const size_t sz = 1 + child.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] = CseNodeRecord{expr, owner_slot, sz, h, enter, exit,
                                      eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(*expr);
      if (sf.func == nullptr || sf.func->eval == nullptr ||
          sf.func->volatility == FunctionVolatility::VOLATILE ||
          state->children.size() < sf.args.size()) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      h = HashCombine64(h, reinterpret_cast<uintptr_t>(sf.func));
      size_t sz = 1;
      bool all_pure = true;
      for (size_t i = 0; i < sf.args.size(); ++i) {
        if (sf.args[i] == nullptr || state->children[i] == nullptr) {
          all_pure = false;
          continue;
        }
        const CseWalkResult arg =
            CollectCseNodes(sf.args[i].get(), &state->children[i], nodes);
        if (!arg.pure) {
          all_pure = false;
        } else {
          sz += arg.subtree_size;
          h = HashCombine64(h, arg.hash);
        }
      }
      const size_t exit = nodes->size();
      if (!all_pure) {
        return CseWalkResult{false, 0, 0};
      }
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] = CseNodeRecord{expr, owner_slot, sz, h, enter, exit,
                                      eligible};
      return CseWalkResult{true, sz, h};
    }
  }

  return CseWalkResult{false, 0, 0};
}

// Forward declaration for recursive stateful node dispatch.
Status EvaluateNode(const PhysicalExpr& expr, ExpressionState* state,
                    const DataChunk& chunk, Vector* out,
                    const ExecContext* ctx, CsePlan* cse = nullptr);

// -----------------------------------------------------------------------------
// Per-Node Core Expression Evaluators (Stateful)
// -----------------------------------------------------------------------------

Status EvalParam(const PhysicalParamExpr& param, const DataChunk& chunk,
                 Vector* out, const ExecContext* ctx) {
  if (ctx == nullptr || ctx->config.params == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: missing ExecContext parameters for $" +
            std::to_string(param.param_idx));
  }
  if (param.param_idx == 0 || param.param_idx > ctx->config.params->size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: parameter $" + std::to_string(param.param_idx) +
            " index out of bounds");
  }

  const Value& val = (*ctx->config.params)[param.param_idx - 1];
  if (!val.IsNull() && val.Type() != param.return_type) {
    if (NeedsRecursiveNumericRescale(val.Type(), param.return_type)) {
      auto rescaled = val.CastTo(
          param.return_type, ctx != nullptr ? ctx->TimeZone() : nullptr);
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

Status EvalUnary(const PhysicalUnaryExpr& unary, ExpressionState* state,
                 const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                 CsePlan* cse) {
  if (unary.arg == nullptr || state->children.empty() ||
      state->children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalUnaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& arg_vec = state->child_vecs[0];
  Status st = EvaluateNode(*unary.arg, state->children[0].get(), chunk,
                           &arg_vec, ctx, cse);
  if (!st.ok()) {
    return st;
  }

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL gate (strictly before any
  // typed payload access or `out->Reset(count)`).
  if (arg_vec.type().id == TypeId::SQL_NULL ||
      (arg_vec.vector_type() == VectorType::CONSTANT && arg_vec.IsNull(0))) {
    expr_detail::SetConstantPreservingType(out, Value::Null());
    return Status::Ok();
  }

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    Vector& tmp = GetConstScratch(state, out->type());
    st = EvalUnaryRow(unary.op, unary.return_type, arg_vec, 0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  // Hoisted vectorized kernels (`UnaryOp::PLUS` zero-copy and `INT4`/`INT8`/
  // `FLOAT8`/`NUMERIC` checked `UnaryOp::MINUS`).
  bool handled = false;
  st = expr_detail::TryEvalUnaryVectorized(unary.op, unary.return_type, arg_vec,
                                           count, &state->left_fmt, out,
                                           &handled);
  if (handled) {
    return st;
  }

  // Cold fallback (`INTERVAL` negation and unsupported-type errors).
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    st = EvalUnaryRow(unary.op, unary.return_type, arg_vec, i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Evaluates `LIKE` / `ILIKE` using `UnifiedVectorFormat` and `ExpressionState`'s
// 1-slot `CompiledLikePattern` cache (lazily compiled on the first non-NULL
// pair, zero recompilation for constant or repeated `$1` patterns).
Status EvalTextLikeBinary(BinaryOp op, const Vector& left_vec,
                          const Vector& right_vec, size_t count,
                          ExpressionState* state, Vector* out) {
  const bool icase = (op == BinaryOp::ILIKE);

  auto ensure_like = [&](std::string_view pat) {
    if (!state->has_like_cache || state->like_cache_icase != icase ||
        state->like_cache_pat != pat) {
      state->compiled_like = text_utils::CompiledLikePattern::Compile(pat, icase);
      state->like_cache_pat.assign(pat);
      state->like_cache_icase = icase;
      state->has_like_cache = true;
    }
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      out->SetConstant(Value::Null(TypeId::BOOLEAN));
      return Status::Ok();
    }
    ensure_like(right_vec.GetText(0));
    out->SetConstant(
        Value::MakeBool(state->compiled_like.Match(left_vec.GetText(0))));
    return Status::Ok();
  }

  if (right_vec.vector_type() == VectorType::CONSTANT && right_vec.IsNull(0)) {
    out->SetConstant(Value::Null(TypeId::BOOLEAN));
    return Status::Ok();
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();

  out->Reset(count);
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      out->SetNull(i);
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      ensure_like(r_svs[ri]);
      rhs_ready = true;
    }
    out->SetBool(i, state->compiled_like.Match(l_svs[li]));
  }
  return Status::Ok();
}

// Evaluates `~`, `!~`, `~*`, `!~*` using `UnifiedVectorFormat` and
// `ExpressionState`'s lazy NULL-safe 1-slot `CompiledPosixRegex` (RE2) cache.
// Invalid patterns return SQLSTATE `2201B` ONLY when a non-NULL pair is
// evaluated, and never poison the cache.
Status EvalTextRegexBinary(BinaryOp op, const Vector& left_vec,
                           const Vector& right_vec, size_t count,
                           ExpressionState* state, Vector* out) {
  const bool icase =
      (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
  const bool negated =
      (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);

  auto ensure_regex = [&](std::string_view pat) -> Status {
    if (!state->has_regex_cache || state->regex_cache_icase != icase ||
        state->regex_cache_pat != pat) {
      auto compiled = text_utils::CompiledPosixRegex::Compile(pat, icase);
      if (!compiled.ok()) {
        return compiled.status();
      }
      state->compiled_regex = std::move(compiled.value());
      state->regex_cache_pat.assign(pat);
      state->regex_cache_icase = icase;
      state->has_regex_cache = true;
    }
    return Status::Ok();
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      out->SetConstant(Value::Null(TypeId::BOOLEAN));
      return Status::Ok();
    }
    if (Status st = ensure_regex(right_vec.GetText(0)); !st.ok()) {
      return st;
    }
    const bool matched = state->compiled_regex.PartialMatch(left_vec.GetText(0));
    out->SetConstant(Value::MakeBool(negated ? !matched : matched));
    return Status::Ok();
  }

  if (right_vec.vector_type() == VectorType::CONSTANT && right_vec.IsNull(0)) {
    out->SetConstant(Value::Null(TypeId::BOOLEAN));
    return Status::Ok();
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();

  out->Reset(count);
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      out->SetNull(i);
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      if (Status st = ensure_regex(r_svs[ri]); !st.ok()) {
        return st;
      }
      rhs_ready = true;
    }

    const bool matched = state->compiled_regex.PartialMatch(l_svs[li]);
    out->SetBool(i, negated ? !matched : matched);
  }
  return Status::Ok();
}

Status EvalBinary(const PhysicalBinaryExpr& bin, ExpressionState* state,
                  const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                  CsePlan* cse) {
  if (bin.left == nullptr || bin.right == nullptr ||
      state->children.size() < 2 || state->children[0] == nullptr ||
      state->children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalBinaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& left_vec = state->child_vecs[0];
  Status st = EvaluateNode(*bin.left, state->children[0].get(), chunk,
                           &left_vec, ctx, cse);
  if (!st.ok()) {
    return st;
  }

  Vector& right_vec = state->child_vecs[1];
  st = EvaluateNode(*bin.right, state->children[1].get(), chunk, &right_vec,
                    ctx, cse);
  if (!st.ok()) {
    return st;
  }

  // Dedicated cached fast paths for `TEXT` `LIKE`/`ILIKE` and POSIX regex ops.
  if (left_vec.type().id == TypeId::TEXT &&
      right_vec.type().id == TypeId::TEXT) {
    if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
      return EvalTextLikeBinary(bin.op, left_vec, right_vec, count, state, out);
    }
    if (IsRegexBinaryOp(bin.op)) {
      return EvalTextRegexBinary(bin.op, left_vec, right_vec, count, state,
                                 out);
    }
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
      expr_detail::SetConstantPreservingType(out, Value::Null());
      return Status::Ok();
    }

    Vector& tmp = GetConstScratch(state, out->type());
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, 0, &tmp, 0, tz);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  // `IS [NOT] DISTINCT FROM`: hoisted vectorized kernel (handling `SQL_NULL`
  // operands upfront before any type checks) with fallback for composite/JSONB.
  if (expr_detail::IsDistinctOp(bin.op)) {
    const bool want_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM);
    bool handled = false;
    st = expr_detail::TryEvalDistinctVectorized(
        want_distinct, left_vec, right_vec, count, &state->left_fmt,
        &state->right_fmt, out, &handled);
    if (handled) {
      return st;
    }

    out->Reset(count);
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

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL gate for strict binary ops
  // (executed strictly before `out->Reset(count)` or typed buffer access).
  if (left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    expr_detail::SetConstantPreservingType(out, Value::Null());
    return Status::Ok();
  }

  // Hoisted SIMD-friendly scalar arithmetic, comparison, `CONCAT`, and batch
  // `NUMERIC` kernels.
  {
    bool handled = false;
    st = expr_detail::TryEvalBinaryVectorized(
        bin.op, left_vec, right_vec, count, &state->left_fmt,
        &state->right_fmt, out, &handled);
    if (handled) {
      return st;
    }
  }

  // Cold fallback (`JSONB`, `ARRAY`, `STRUCT`, `TIMESTAMP - TIMESTAMP`,
  // `INTERVAL` arithmetic, and unsupported-operator error parity).
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    // Check NULL propagation before arithmetic so e.g. `1 / NULL -> NULL`
    // never triggers division by zero.
    if (left_vec.IsNull(i) || right_vec.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, i, out, i, tz);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalBool(const PhysicalBoolExpr& bool_expr, ExpressionState* state,
                const DataChunk& chunk, Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};

  if (bool_expr.op == BoolOp::NOT) {
    if (bool_expr.args.size() != 1 || bool_expr.args[0] == nullptr ||
        state->children.empty() || state->children[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalBoolExpr(NOT) expects exactly 1 operand");
    }

    Vector& arg_vec = state->child_vecs[0];
    Status st = EvaluateNode(*bool_expr.args[0], state->children[0].get(),
                             chunk, &arg_vec, ctx);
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

    arg_vec.ToUnifiedFormat(count, &state->left_fmt);
    const uint8_t* flags = state->left_fmt.GetData<uint8_t>();

    out->Reset(count);
    uint8_t* out_data = out->GetData<uint8_t>();
    if (state->left_fmt.all_valid) {
      for (size_t i = 0; i < count; ++i) {
        out_data[i] = (flags[state->left_fmt.get_index(i)] == 0) ? 1u : 0u;
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        const uint32_t idx = state->left_fmt.get_index(i);
        if (!state->left_fmt.IsValid(idx)) {
          out->SetNull(i);
        } else {
          out_data[i] = (flags[idx] == 0) ? 1u : 0u;
        }
      }
    }
    return Status::Ok();
  }

  // N-ary `AND` and `OR` using SQL three-valued logic with lazy active-row
  // slicing (`DICTIONARY` wrap on a shallow `DataChunk` copy).
  const bool is_and = (bool_expr.op == BoolOp::AND);
  if (bool_expr.args.empty()) {
    out->SetConstant(Value::MakeBool(is_and));
    return Status::Ok();
  }
  if (bool_expr.args.size() == 1) {
    if (bool_expr.args[0] == nullptr || state->children.empty() ||
        state->children[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalBoolExpr missing operand");
    }
    return EvaluateNode(*bool_expr.args[0], state->children[0].get(), chunk,
                        out, ctx);
  }

  WorkingChunkClearGuard chunk_guard{state};

  out->Reset(count);
  uint8_t* out_data = out->GetData<uint8_t>();
  const uint8_t identity_val = is_and ? 1 : 0;
  for (size_t i = 0; i < count; ++i) {
    out_data[i] = identity_val;
  }

  state->active_sel.clear();
  state->next_active.clear();
  state->next_active.reserve(count);

  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < bool_expr.args.size(); ++arg_idx) {
    const auto& arg_ptr = bool_expr.args[arg_idx];
    if (arg_ptr == nullptr || arg_idx >= state->children.size() ||
        state->children[arg_idx] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalBoolExpr missing operand");
    }

    const size_t cur_count = cur_chunk->size();
    Vector& arg_vec = state->child_vecs[arg_idx];
    Status st = EvaluateNode(*arg_ptr, state->children[arg_idx].get(),
                             *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    arg_vec.ToUnifiedFormat(cur_count, &state->left_fmt);
    const uint8_t* flags = state->left_fmt.GetData<uint8_t>();

    state->next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      const uint32_t phys_j = state->left_fmt.get_index(j);

      if (!state->left_fmt.IsValid(phys_j)) {
        out->SetNull(orig_i);
        state->next_active.push_back(orig_i);
        continue;
      }

      const bool val = (flags[phys_j] != 0);
      if ((is_and && !val) || (!is_and && val)) {
        out->SetBool(orig_i, val);
      } else {
        state->next_active.push_back(orig_i);
      }
    }

    if (state->next_active.empty()) {
      break;
    }

    if (arg_idx + 1 < bool_expr.args.size() &&
        state->next_active.size() < cur_count) {
      state->active_sel.indices.swap(state->next_active);
      state->working_chunk = chunk;
      state->working_chunk.Slice(state->active_sel, state->active_sel.size());
      cur_chunk = &state->working_chunk;
      using_selection = true;
    }
  }

  return Status::Ok();
}

Status EvalNullTest(const PhysicalNullTestExpr& nt, ExpressionState* state,
                    const DataChunk& chunk, Vector* out,
                    const ExecContext* ctx, CsePlan* cse) {
  if (nt.arg == nullptr || state->children.empty() ||
      state->children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalNullTestExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& arg_vec = state->child_vecs[0];
  Status st = EvaluateNode(*nt.arg, state->children[0].get(), chunk, &arg_vec,
                           ctx, cse);
  if (!st.ok()) {
    return st;
  }

  const bool want_null = (nt.op == NullTestOp::IS_NULL);

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    const bool is_null = arg_vec.IsNull(0);
    out->SetConstant(Value::MakeBool(want_null ? is_null : !is_null));
    return Status::Ok();
  }

  arg_vec.ToUnifiedFormat(count, &state->left_fmt);
  if (state->left_fmt.all_valid) {
    out->SetConstant(Value::MakeBool(!want_null));
    return Status::Ok();
  }

  out->Reset(count);
  uint8_t* out_data = out->GetData<uint8_t>();
  for (size_t i = 0; i < count; ++i) {
    const bool is_null = !state->left_fmt.IsValid(state->left_fmt.get_index(i));
    out_data[i] = (want_null ? is_null : !is_null) ? 1u : 0u;
  }
  return Status::Ok();
}

Status EvalCast(const PhysicalCastExpr& cast, ExpressionState* state,
                const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                CsePlan* cse) {
  if (cast.arg == nullptr || state->children.empty() ||
      state->children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalCastExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& arg_vec = state->child_vecs[0];
  Status st = EvaluateNode(*cast.arg, state->children[0].get(), chunk, &arg_vec,
                           ctx, cse);
  if (!st.ok()) {
    return st;
  }

  // Delegate to the unboxed vectorized CAST engine (with `NUMERIC(0, 0)`
  // normalization, timezone hoisting, and `Value::CastTo` cold fallback).
  return expr_detail::EvalCastVectorized(
      arg_vec, cast.return_type, count, &state->left_fmt, out,
      ctx != nullptr ? ctx->TimeZone() : nullptr);
}

// Evaluates `CASE WHEN c_0 THEN r_0 ... [ELSE e] END` with strict per-row
// short-circuiting via reusable `SelectionVector` + `DataChunk::Slice`.
Status EvalCase(const PhysicalCaseExpr& cs, ExpressionState* state,
                const DataChunk& chunk, Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  WorkingChunkClearGuard chunk_guard{state};

  out->Reset(count);

  state->active_sel.clear();
  state->next_active.clear();
  state->matched_orig.clear();
  state->next_active.reserve(count);
  state->matched_orig.reserve(count);

  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;
  bool all_decided = false;

  for (size_t wi = 0; wi < cs.whens.size(); ++wi) {
    const PhysicalCaseWhen& w = cs.whens[wi];
    const size_t cond_slot = wi * 2;
    const size_t res_slot = wi * 2 + 1;
    if (w.cond == nullptr || w.result == nullptr ||
        res_slot >= state->children.size() ||
        state->children[cond_slot] == nullptr ||
        state->children[res_slot] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalCaseExpr missing condition or result");
    }

    const size_t cur_count = cur_chunk->size();
    Vector& cond_vec = state->child_vecs[cond_slot];
    Status st = EvaluateNode(*w.cond, state->children[cond_slot].get(),
                             *cur_chunk, &cond_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    state->matched_orig.clear();
    state->next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (!cond_vec.IsNull(j) && cond_vec.GetBool(j)) {
        state->matched_orig.push_back(orig_i);
      } else {
        state->next_active.push_back(orig_i);
      }
    }

    if (!state->matched_orig.empty()) {
      Vector& res_vec = state->child_vecs[res_slot];
      if (state->matched_orig.size() == count) {
        st = EvaluateNode(*w.result, state->children[res_slot].get(), chunk,
                          &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < count; ++k) {
          out->CopySlotFrom(k, res_vec, k);
        }
      } else {
        state->match_sel.indices = state->matched_orig;
        state->match_chunk = chunk;
        state->match_chunk.Slice(state->match_sel, state->match_sel.size());

        st = EvaluateNode(*w.result, state->children[res_slot].get(),
                          state->match_chunk, &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < state->matched_orig.size(); ++k) {
          out->CopySlotFrom(state->matched_orig[k], res_vec, k);
        }
        state->match_chunk.Clear();
      }
    }

    if (state->next_active.empty()) {
      all_decided = true;
      break;
    }

    if (state->next_active.size() < cur_count) {
      state->active_sel.indices.swap(state->next_active);
      state->working_chunk = chunk;
      state->working_chunk.Slice(state->active_sel, state->active_sel.size());
      cur_chunk = &state->working_chunk;
      using_selection = true;
    }
  }

  if (all_decided) {
    return Status::Ok();
  }

  const size_t rem_count = cur_chunk->size();
  if (cs.else_expr == nullptr) {
    for (size_t j = 0; j < rem_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      out->SetNull(orig_i);
    }
    return Status::Ok();
  }

  const size_t else_slot = cs.whens.size() * 2;
  if (else_slot >= state->children.size() ||
      state->children[else_slot] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalCaseExpr missing else state");
  }

  Vector& else_vec = state->child_vecs[else_slot];
  Status st = EvaluateNode(*cs.else_expr, state->children[else_slot].get(),
                           *cur_chunk, &else_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  for (size_t j = 0; j < rem_count; ++j) {
    const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                            : static_cast<uint32_t>(j);
    out->CopySlotFrom(orig_i, else_vec, j);
  }
  return Status::Ok();
}

// Evaluates `COALESCE(arg0, arg1, ...)` with per-row short-circuiting so
// remaining arguments are never evaluated on rows that already yielded non-NULL.
Status EvalCoalesce(const PhysicalCoalesceExpr& co, ExpressionState* state,
                    const DataChunk& chunk, Vector* out,
                    const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  WorkingChunkClearGuard chunk_guard{state};

  out->Reset(count);

  state->active_sel.clear();
  state->next_active.clear();
  state->next_active.reserve(count);

  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < co.args.size(); ++arg_idx) {
    const auto& arg_ptr = co.args[arg_idx];
    if (arg_ptr == nullptr || arg_idx >= state->children.size() ||
        state->children[arg_idx] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalCoalesceExpr missing argument");
    }

    const size_t cur_count = cur_chunk->size();
    Vector& arg_vec = state->child_vecs[arg_idx];
    Status st = EvaluateNode(*arg_ptr, state->children[arg_idx].get(),
                             *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    state->next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (arg_vec.IsNull(j)) {
        state->next_active.push_back(orig_i);
      } else {
        out->CopySlotFrom(orig_i, arg_vec, j);
      }
    }

    if (state->next_active.empty()) {
      break;
    }

    if (arg_idx + 1 < co.args.size() && state->next_active.size() < cur_count) {
      state->active_sel.indices.swap(state->next_active);
      state->working_chunk = chunk;
      state->working_chunk.Slice(state->active_sel, state->active_sel.size());
      cur_chunk = &state->working_chunk;
      using_selection = true;
    }
  }

  for (uint32_t orig_i : state->next_active) {
    out->SetNull(orig_i);
  }
  return Status::Ok();
}

Status EvaluateNode(const PhysicalExpr& expr, ExpressionState* state,
                    const DataChunk& chunk, Vector* out,
                    const ExecContext* ctx, CsePlan* cse) {
  if (out == nullptr || state == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Evaluate: null out or state");
  }

  auto normalize_num = [](LogicalType t) noexcept -> LogicalType {
    if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
      return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                  LogicalType::kDefaultNumericScale);
    }
    return t;
  };

  if (expr.return_type.id != TypeId::SQL_NULL &&
      normalize_num(out->type()) != normalize_num(expr.return_type)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Evaluate: output vector type mismatch");
  }

  // Lazy epoch-scoped CSE lookup: evaluate each deduplicated subexpression at
  // most once per `BatchScope` over the same `chunk` and zero-copy alias the
  // cached result vector into every consumer.
  if (state->cse_slot_id >= 0 && cse != nullptr) {
    const size_t slot_idx = static_cast<size_t>(state->cse_slot_id);
    if (slot_idx >= cse->slots.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExpressionExecutor: CSE slot index out of bounds");
    }
    if (cse->batch_chunk == nullptr) {
      cse->batch_chunk = &chunk;
    } else if (cse->batch_chunk != &chunk) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: CSE BatchScope reused across different "
          "DataChunk instances");
    }

    CseSlot& slot = cse->slots[slot_idx];
    if (slot.eval_epoch != cse->current_epoch) {
      // Restore `slot.value` type if a prior chunk left it `SQL_NULL`
      // (without discarding normalized `NUMERIC(18, 6)` buffers).
      if (slot.value.type().id == TypeId::SQL_NULL &&
          slot.expr->return_type.id != TypeId::SQL_NULL) {
        slot.value = Vector(slot.expr->return_type, 0u);
      }
      if (Status st = EvaluateNode(*slot.expr, slot.state.get(), chunk,
                                   &slot.value, ctx, cse);
          !st.ok()) {
        slot.value.ReleaseSharedRef();
        slot.borrowed_from_input = false;
        return st;
      }
      // Exact O(1) detection of input-borrowed buffers BEFORE any consumer
      // calls `out->Reference(slot.value)`: if `HasSharedBuffer()` is true
      // right now, `slot.value` aliases an upstream `chunk` buffer (e.g.
      // zero-copy widening `CAST` or `UNARY PLUS`) or an inner `CseSlot`
      // buffer and must be released on `BatchScope` exit.
      slot.borrowed_from_input = slot.value.HasSharedBuffer();
      slot.eval_epoch = cse->current_epoch;
    }
    out->Reference(slot.value);
    return Status::Ok();
  }

  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT: {
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      const auto& c = static_cast<const PhysicalConstantExpr&>(expr);
      expr_detail::SetConstantPreservingType(out, c.value);
      return Status::Ok();
    }

    case PhysicalExprKind::PARAM:
      return EvalParam(static_cast<const PhysicalParamExpr&>(expr), chunk, out,
                       ctx);

    case PhysicalExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const PhysicalColumnRefExpr&>(expr);
      if (ref.col_idx >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: PhysicalColumnRefExpr col_idx out of bounds");
      }
      const Vector& src_col = chunk.data(ref.col_idx);
      if (src_col.type() != expr.return_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: PhysicalColumnRefExpr column type mismatch");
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

    case PhysicalExprKind::OUTER_COLUMN_REF:
      return expr_detail::EvalOuterColumnRef(
          static_cast<const PhysicalOuterColRefExpr&>(expr), chunk, out, ctx);

    case PhysicalExprKind::UNARY:
      return EvalUnary(static_cast<const PhysicalUnaryExpr&>(expr), state, chunk,
                       out, ctx, cse);

    case PhysicalExprKind::BINARY:
      return EvalBinary(static_cast<const PhysicalBinaryExpr&>(expr), state, chunk,
                        out, ctx, cse);

    case PhysicalExprKind::BOOL:
      // Hard CSE barrier: `EvalBool` never propagates `cse` into children.
      return EvalBool(static_cast<const PhysicalBoolExpr&>(expr), state, chunk,
                      out, ctx);

    case PhysicalExprKind::NULL_TEST:
      return EvalNullTest(static_cast<const PhysicalNullTestExpr&>(expr), state,
                          chunk, out, ctx, cse);

    case PhysicalExprKind::CAST:
      return EvalCast(static_cast<const PhysicalCastExpr&>(expr), state, chunk,
                      out, ctx, cse);

    case PhysicalExprKind::CASE:
      // Hard CSE barrier: `EvalCase` never propagates `cse` into arms.
      return EvalCase(static_cast<const PhysicalCaseExpr&>(expr), state, chunk,
                      out, ctx);

    case PhysicalExprKind::COALESCE:
      // Hard CSE barrier: `EvalCoalesce` never propagates `cse` into arms.
      return EvalCoalesce(static_cast<const PhysicalCoalesceExpr&>(expr), state,
                          chunk, out, ctx);

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(expr);
      if (sf.func == nullptr || sf.func->eval == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalScalarFuncExpr missing ScalarFunction descriptor");
      }
      if (sf.args.size() < sf.func->min_args ||
          sf.args.size() > sf.func->max_args) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalScalarFuncExpr argument count mismatch");
      }

      const size_t count = chunk.size();
      if (count == 0) {
        out->Reset(0);
        return Status::Ok();
      }

      ChildVecReleaseGuard release_guard{&state->child_vecs};
      CsePlan* arg_cse =
          (sf.func->volatility == FunctionVolatility::VOLATILE) ? nullptr : cse;
      bool all_const = true;
      for (size_t i = 0; i < sf.args.size(); ++i) {
        const auto& arg_expr = sf.args[i];
        if (arg_expr == nullptr || i >= state->children.size() ||
            state->children[i] == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PhysicalScalarFuncExpr encountered null argument");
        }
        Status st = EvaluateNode(*arg_expr, state->children[i].get(), chunk,
                                 &state->child_vecs[i], ctx, arg_cse);
        if (!st.ok()) {
          return st;
        }
        all_const &=
            (state->child_vecs[i].vector_type() == VectorType::CONSTANT);
      }

      // Never allow `VOLATILE` scalar functions (`nextval`, `random`, etc.) to
      // collapse a multi-row chunk into a single `CONSTANT` result.
      if (sf.func->volatility == FunctionVolatility::VOLATILE) {
        all_const = false;
      }

      const FunctionContext fctx =
          (ctx != nullptr) ? ctx->AsFunctionContext() : FunctionContext{};
      return sf.func->eval(sf.return_type, state->child_vecs, all_const, count,
                           out, (ctx != nullptr) ? &fctx : nullptr);
    }

    case PhysicalExprKind::SUBQUERY: {
      const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
      const bool needs_test = (sub.sub_kind == SubqueryKind::IN_SUBQUERY ||
                               sub.sub_kind == SubqueryKind::ANY_SUBQUERY ||
                               sub.sub_kind == SubqueryKind::ALL_SUBQUERY);
      if (needs_test && chunk.size() > 0 && sub.test_expr != nullptr &&
          !state->children.empty() && state->children[0] != nullptr) {
        ChildVecReleaseGuard release_guard{&state->child_vecs};
        Vector& test_vec = state->child_vecs[0];
        // Hard CSE barrier: never propagate `cse` inside `SUBQUERY`.
        Status st = EvaluateNode(*sub.test_expr, state->children[0].get(),
                                 chunk, &test_vec, ctx, nullptr);
        if (!st.ok()) {
          return st;
        }
        return expr_detail::EvalSubquery(sub, chunk, out, ctx, &test_vec);
      }
      return expr_detail::EvalSubquery(sub, chunk, out, ctx);
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown PhysicalExprKind");
}

// Fills `sel` with contiguous indices `[0, count)`.
inline void FillAllSelectionRows(size_t count, SelectionVector* sel) {
  sel->resize(count);
  uint32_t* __restrict dst = sel->indices.data();
  for (size_t i = 0; i < count; ++i) {
    dst[i] = static_cast<uint32_t>(i);
  }
}

// Returns true iff `expr` is strictly guaranteed to never return a runtime
// error `Status` on valid input rows. Used by fused `SelectNode(AND)` so
// dropping `NULL` rows early can never swallow a runtime exception in a
// subsequent conjunct (preserving PostgreSQL 3VL `NULL AND (10 / 0 > 1)` ->
// `22012` while keeping 100% fused short-circuiting for error-free chains).
[[nodiscard]] bool ExprCannotFailAtRuntime(const PhysicalExpr& expr) noexcept {
  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT:
    case PhysicalExprKind::COLUMN_REF:
      return true;

    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(expr);
      return nt.arg != nullptr && ExprCannotFailAtRuntime(*nt.arg);
    }

    case PhysicalExprKind::BOOL: {
      const auto& b = static_cast<const PhysicalBoolExpr&>(expr);
      for (const auto& arg : b.args) {
        if (arg == nullptr || !ExprCannotFailAtRuntime(*arg)) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::BINARY: {
      const auto& bin = static_cast<const PhysicalBinaryExpr&>(expr);
      if (bin.left == nullptr || bin.right == nullptr ||
          !ExprCannotFailAtRuntime(*bin.left) ||
          !ExprCannotFailAtRuntime(*bin.right)) {
        return false;
      }

      const LogicalType lt = bin.left->return_type;
      const LogicalType rt = bin.right->return_type;
      if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
        return (lt.id == TypeId::TEXT || lt.id == TypeId::SQL_NULL) &&
               (rt.id == TypeId::TEXT || rt.id == TypeId::SQL_NULL);
      }

      if (expr_detail::IsComparisonOp(bin.op) ||
          expr_detail::IsDistinctOp(bin.op)) {
        if (lt.id == TypeId::SQL_NULL || rt.id == TypeId::SQL_NULL) {
          return true;
        }
        if (lt.id != rt.id ||
            !expr_detail::IsFusedSelectCoreScalarType(lt.id)) {
          return false;
        }
        if (lt.id == TypeId::NUMERIC) {
          auto norm = [](LogicalType t) noexcept {
            return (t.precision == 0 && t.scale == 0)
                       ? LogicalType::Numeric(
                             LogicalType::kDefaultNumericPrecision,
                             LogicalType::kDefaultNumericScale)
                       : t;
          };
          return norm(lt) == norm(rt);
        }
        return true;
      }
      return false;
    }

    default:
      // Conservative: arithmetic (`DIV`/`MOD`/overflow), `REGEX_*`, `CAST`,
      // `CASE`, `COALESCE`, `PARAM`, `OUTER_COLUMN_REF`, `SCALAR_FUNC`,
      // `SUBQUERY`, etc. may raise runtime errors and therefore preserve
      // strict 3VL `FALSE`-only short-circuiting inside `EvalBool(AND)`.
      return false;
  }
}

// Checks BEFORE evaluating children whether a `PhysicalBinaryExpr` is eligible for
// fused direct-to-`SelectionVector` evaluation so cold binary predicates
// (`JSONB @>`, `ARRAY @>`, `STRUCT` cmp, etc.) never evaluate children twice.
[[nodiscard]] bool CanFuseSelectBinary(const PhysicalBinaryExpr& bin) noexcept {
  if (bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  const TypeId l_tid = bin.left->return_type.id;
  const TypeId r_tid = bin.right->return_type.id;

  if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE ||
      IsRegexBinaryOp(bin.op)) {
    return (l_tid == TypeId::TEXT || l_tid == TypeId::SQL_NULL) &&
           (r_tid == TypeId::TEXT || r_tid == TypeId::SQL_NULL);
  }

  if (expr_detail::IsComparisonOp(bin.op) ||
      expr_detail::IsDistinctOp(bin.op)) {
    const bool l_ok = (l_tid == TypeId::SQL_NULL) ||
                      expr_detail::IsFusedSelectCoreScalarType(l_tid);
    const bool r_ok = (r_tid == TypeId::SQL_NULL) ||
                      expr_detail::IsFusedSelectCoreScalarType(r_tid);
    return l_ok && r_ok &&
           (l_tid == r_tid || l_tid == TypeId::SQL_NULL ||
            r_tid == TypeId::SQL_NULL);
  }

  return false;
}

// Evaluates `TEXT LIKE/ILIKE TEXT` directly into `sel`, reusing
// `ExpressionState`'s 1-slot `CompiledLikePattern` cache.
Result<size_t> SelectTextLikeBinary(BinaryOp op, const Vector& left_vec,
                                    const Vector& right_vec, size_t count,
                                    ExpressionState* state,
                                    SelectionVector* sel) {
  sel->clear();
  if (count == 0 || left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    return size_t{0};
  }

  const bool icase = (op == BinaryOp::ILIKE);
  auto ensure_like = [&](std::string_view pat) {
    if (!state->has_like_cache || state->like_cache_icase != icase ||
        state->like_cache_pat != pat) {
      state->compiled_like =
          text_utils::CompiledLikePattern::Compile(pat, icase);
      state->like_cache_pat.assign(pat);
      state->like_cache_icase = icase;
      state->has_like_cache = true;
    }
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    ensure_like(right_vec.GetText(0));
    if (state->compiled_like.Match(left_vec.GetText(0))) {
      FillAllSelectionRows(count, sel);
      return count;
    }
    return size_t{0};
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  sel->indices.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      ensure_like(r_svs[ri]);
      rhs_ready = true;
    }
    if (state->compiled_like.Match(l_svs[li])) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
  return sel->size();
}

// Evaluates `TEXT ~ / !~ / ~* / !~* TEXT` directly into `sel`, reusing
// `ExpressionState`'s lazy NULL-safe 1-slot `CompiledPosixRegex` (RE2) cache.
// Invalid patterns return SQLSTATE `2201B` ONLY when a non-NULL pair is
// evaluated (so `NULL ~ '['` returns 0 rows without error).
Result<size_t> SelectTextRegexBinary(BinaryOp op, const Vector& left_vec,
                                     const Vector& right_vec, size_t count,
                                     ExpressionState* state,
                                     SelectionVector* sel) {
  sel->clear();
  if (count == 0 || left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    return size_t{0};
  }

  const bool icase =
      (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
  const bool negated =
      (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);

  auto ensure_regex = [&](std::string_view pat) -> Status {
    if (!state->has_regex_cache || state->regex_cache_icase != icase ||
        state->regex_cache_pat != pat) {
      auto compiled = text_utils::CompiledPosixRegex::Compile(pat, icase);
      if (!compiled.ok()) {
        return compiled.status();
      }
      state->compiled_regex = std::move(compiled.value());
      state->regex_cache_pat.assign(pat);
      state->regex_cache_icase = icase;
      state->has_regex_cache = true;
    }
    return Status::Ok();
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (Status st = ensure_regex(right_vec.GetText(0)); !st.ok()) {
      return st;
    }
    const bool matched = state->compiled_regex.PartialMatch(left_vec.GetText(0));
    if (negated ? !matched : matched) {
      FillAllSelectionRows(count, sel);
      return count;
    }
    return size_t{0};
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  sel->indices.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      if (Status st = ensure_regex(r_svs[ri]); !st.ok()) {
        return st;
      }
      rhs_ready = true;
    }
    const bool matched = state->compiled_regex.PartialMatch(l_svs[li]);
    if (negated ? !matched : matched) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
  return sel->size();
}

Result<size_t> SelectNode(const PhysicalExpr& predicate, ExpressionState* state,
                          const DataChunk& chunk, SelectionVector* sel,
                          const ExecContext* ctx, CsePlan* cse = nullptr) {
  if (sel == nullptr || state == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Select: null sel or state");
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

  // ---------------------------------------------------------------------------
  // 1. Fused Conjunctive `AND` Short-Circuit (Zero Intermediate BOOLEAN Vector)
  // ---------------------------------------------------------------------------
  // Under SQL 3VL, a top-level conjunction `(p_0 AND p_1 AND ... AND p_{k-1})`
  // satisfies `WHERE` iff EVERY conjunct evaluates to non-NULL `TRUE`. When
  // every trailing conjunct `p_1 .. p_{k-1}` is guaranteed error-free
  // (`ExprCannotFailAtRuntime`), dropping both `FALSE` and `NULL` rows
  // immediately after each conjunct is 100% observationally equivalent to full
  // 3VL while eliminating intermediate `BOOLEAN` vector materialization. When
  // any trailing conjunct may raise a runtime error (e.g. `10 / v > 1` or
  // `s ~ pat`), fall through to `EvalBool(AND)` so `FALSE` short-circuits
  // while `NULL AND (10 / 0 > 1)` still raises `22012` per PostgreSQL 3VL.
  if (predicate.kind == PhysicalExprKind::BOOL) {
    const auto& bool_expr = static_cast<const PhysicalBoolExpr&>(predicate);
    if (bool_expr.op == BoolOp::AND) {
      if (bool_expr.args.empty()) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      if (bool_expr.args.size() != state->children.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalBoolExpr(AND) state child count mismatch");
      }
      if (bool_expr.args[0] == nullptr || state->children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalBoolExpr(AND) missing operand");
      }
      if (bool_expr.args.size() == 1) {
        // Hard CSE barrier: never propagate `cse` across `BOOL`.
        return SelectNode(*bool_expr.args[0], state->children[0].get(), chunk,
                          sel, ctx, nullptr);
      }

      bool trailing_error_free = true;
      for (size_t i = 1; i < bool_expr.args.size(); ++i) {
        if (bool_expr.args[i] == nullptr ||
            !ExprCannotFailAtRuntime(*bool_expr.args[i])) {
          trailing_error_free = false;
          break;
        }
      }

      if (trailing_error_free) {
        WorkingChunkClearGuard chunk_guard{state};
        // Hard CSE barrier: fused `AND` slices `chunk` into `working_chunk`,
        // so pass `cse = nullptr` to all conjuncts.
        auto r0 = SelectNode(*bool_expr.args[0], state->children[0].get(),
                             chunk, sel, ctx, nullptr);
        if (!r0.ok() || r0.value() == 0) {
          return r0;
        }

        for (size_t arg_idx = 1; arg_idx < bool_expr.args.size(); ++arg_idx) {
          if (bool_expr.args[arg_idx] == nullptr ||
              state->children[arg_idx] == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PhysicalBoolExpr(AND) missing operand");
          }

          // All rows survived so far: skip shallow chunk slicing and evaluate
          // directly against `chunk`.
          if (sel->size() == count) {
            auto rk = SelectNode(*bool_expr.args[arg_idx],
                                 state->children[arg_idx].get(), chunk,
                                 &state->match_sel, ctx, nullptr);
            if (!rk.ok()) {
              return rk.status();
            }
            sel->indices.swap(state->match_sel.indices);
            if (sel->empty()) {
              return size_t{0};
            }
            continue;
          }

          state->working_chunk.Reference(chunk);
          state->working_chunk.Slice(*sel, sel->size());
          auto rk = SelectNode(*bool_expr.args[arg_idx],
                               state->children[arg_idx].get(),
                               state->working_chunk, &state->match_sel, ctx,
                               nullptr);
          // Release shallow slices immediately so upstream buffers are never
          // pinned across iterations or on error.
          state->working_chunk.Clear();
          if (!rk.ok()) {
            return rk.status();
          }
          if (rk.value() == 0) {
            sel->clear();
            return size_t{0};
          }

          // Compose surviving subset indices in-place back to `chunk`
          // coordinates.
          const size_t m = state->match_sel.size();
          for (size_t k = 0; k < m; ++k) {
            sel->indices[k] = sel->indices[state->match_sel.indices[k]];
          }
          sel->indices.resize(m);
        }
        return sel->size();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Fused `IS [NOT] NULL` (`PhysicalNullTestExpr`)
  // ---------------------------------------------------------------------------
  if (predicate.kind == PhysicalExprKind::NULL_TEST) {
    const auto& nt = static_cast<const PhysicalNullTestExpr&>(predicate);
    if (nt.arg == nullptr || state->children.empty() ||
        state->children[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalNullTestExpr missing operand");
    }

    ChildVecReleaseGuard release_guard{&state->child_vecs};
    Vector& arg_vec = state->child_vecs[0];
    Status st = EvaluateNode(*nt.arg, state->children[0].get(), chunk, &arg_vec,
                             ctx, cse);
    if (!st.ok()) {
      return st;
    }

    const bool want_null = (nt.op == NullTestOp::IS_NULL);
    if (arg_vec.type().id == TypeId::SQL_NULL) {
      if (want_null) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      return size_t{0};
    }

    if (arg_vec.vector_type() == VectorType::CONSTANT) {
      const bool is_null = arg_vec.IsNull(0);
      if (want_null ? is_null : !is_null) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      return size_t{0};
    }

    arg_vec.ToUnifiedFormat(count, &state->left_fmt);
    if (state->left_fmt.all_valid) {
      if (!want_null) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      return size_t{0};
    }

    sel->indices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const bool is_valid = state->left_fmt.IsValid(state->left_fmt.get_index(i));
      if (want_null ? !is_valid : is_valid) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return sel->size();
  }

  // ---------------------------------------------------------------------------
  // 3. Fused Binary Predicates (Comparisons, `IS [NOT] DISTINCT FROM`,
  //    `LIKE`/`ILIKE`, and RE2 `REGEX_*`)
  // ---------------------------------------------------------------------------
  if (predicate.kind == PhysicalExprKind::BINARY) {
    const auto& bin = static_cast<const PhysicalBinaryExpr&>(predicate);
    if (CanFuseSelectBinary(bin)) {
      if (state->children.size() < 2 || state->children[0] == nullptr ||
          state->children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalBinaryExpr missing operand");
      }

      ChildVecReleaseGuard release_guard{&state->child_vecs};
      Vector& left_vec = state->child_vecs[0];
      Status st = EvaluateNode(*bin.left, state->children[0].get(), chunk,
                               &left_vec, ctx, cse);
      if (!st.ok()) {
        return st;
      }

      Vector& right_vec = state->child_vecs[1];
      st = EvaluateNode(*bin.right, state->children[1].get(), chunk, &right_vec,
                        ctx, cse);
      if (!st.ok()) {
        return st;
      }

      if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
        return SelectTextLikeBinary(bin.op, left_vec, right_vec, count, state,
                                    sel);
      }

      if (IsRegexBinaryOp(bin.op)) {
        return SelectTextRegexBinary(bin.op, left_vec, right_vec, count, state,
                                     sel);
      }

      if (expr_detail::IsDistinctOp(bin.op)) {
        const bool want_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM);
        bool handled = false;
        st = expr_detail::TrySelectDistinctVectorized(
            want_distinct, left_vec, right_vec, count, &state->left_fmt,
            &state->right_fmt, sel, &handled);
        if (!st.ok()) {
          return st;
        }
        if (handled) {
          return sel->size();
        }
      } else {
        // Constant+Constant fast path for scalar comparisons.
        if (left_vec.vector_type() == VectorType::CONSTANT &&
            right_vec.vector_type() == VectorType::CONSTANT) {
          if (left_vec.type().id == TypeId::SQL_NULL ||
              right_vec.type().id == TypeId::SQL_NULL || left_vec.IsNull(0) ||
              right_vec.IsNull(0)) {
            return size_t{0};
          }
          Vector& tmp = GetConstScratch(state, LogicalType{TypeId::BOOLEAN});
          const TimeZoneSpec* tz =
              (ctx != nullptr) ? ctx->TimeZone() : nullptr;
          st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, 0, &tmp, 0,
                                    tz);
          if (!st.ok()) {
            return st;
          }
          if (!tmp.IsNull(0) && tmp.GetBool(0)) {
            FillAllSelectionRows(count, sel);
            return count;
          }
          return size_t{0};
        }

        bool handled = false;
        st = expr_detail::TrySelectBinaryVectorized(
            bin.op, left_vec, right_vec, count, &state->left_fmt,
            &state->right_fmt, sel, &handled);
        if (!st.ok()) {
          return st;
        }
        if (handled) {
          return sel->size();
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 4. General Fallback (`OR`, `NOT`, `CASE`, `COALESCE`, `SCALAR_FUNC`,
  //    `SUBQUERY`, `COLUMN_REF`, `CONSTANT`, `PARAM`, `CAST`, cold `BINARY`)
  // ---------------------------------------------------------------------------
  if (!state->select_pred_vec.has_value()) {
    state->select_pred_vec.emplace(LogicalType{TypeId::BOOLEAN}, count);
  } else if (state->select_pred_vec->capacity() < count) {
    state->select_pred_vec->Reset(count);
  }

  // Always release any shared reference held by `select_pred_vec` (e.g. direct
  // `WHERE flag` `COLUMN_REF` or identity `CAST`) so upstream chunks are never
  // pinned across batches.
  struct PredReleaseGuard {
    Vector* v = nullptr;
    ~PredReleaseGuard() noexcept {
      if (v != nullptr) {
        v->ReleaseSharedRef();
      }
    }
  } pred_guard{&*state->select_pred_vec};

  Vector& pred_vec = *state->select_pred_vec;
  Status st = EvaluateNode(predicate, state, chunk, &pred_vec, ctx, cse);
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
    FillAllSelectionRows(count, sel);
    return count;
  }

  pred_vec.ToUnifiedFormat(count, &state->left_fmt);
  const uint8_t* flags = state->left_fmt.GetData<uint8_t>();
  sel->reserve(count);

  if (state->left_fmt.all_valid) {
    for (size_t i = 0; i < count; ++i) {
      if (flags[state->left_fmt.get_index(i)] != 0) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t idx = state->left_fmt.get_index(i);
      if (state->left_fmt.IsValid(idx) && flags[idx] != 0) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
  }
  return sel->size();
}

}  // namespace

// -----------------------------------------------------------------------------
// Public ExpressionExecutor Lifecycle & Entry Points
// -----------------------------------------------------------------------------

ExpressionExecutor::BatchScope::BatchScope(ExpressionExecutor* owner) noexcept
    : owner_(owner) {}

ExpressionExecutor::BatchScope::~BatchScope() noexcept {
  if (owner_ != nullptr) {
    owner_->EndBatch();
    owner_ = nullptr;
  }
}

ExpressionExecutor::BatchScope::BatchScope(BatchScope&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}

ExpressionExecutor::BatchScope& ExpressionExecutor::BatchScope::operator=(
    BatchScope&& other) noexcept {
  if (this != &other) {
    if (owner_ != nullptr) {
      owner_->EndBatch();
    }
    owner_ = std::exchange(other.owner_, nullptr);
  }
  return *this;
}

ExpressionExecutor::ExpressionExecutor(const ExecContext* ctx) : ctx_(ctx) {
  execution::EnsureConstEvalRegistered();
  execution::EnsureBuiltinFunctionKernelsRegistered();
}

ExpressionExecutor::ExpressionExecutor(const PhysicalExpr& expr,
                                       const ExecContext* ctx)
    : ctx_(ctx) {
  execution::EnsureConstEvalRegistered();
  execution::EnsureBuiltinFunctionKernelsRegistered();
  AddExpression(expr);
}

namespace execution {

namespace {

// Bridges `optimizer/constant_folding.cpp` to `ExpressionExecutor::Evaluate`
// via `rocksql_physical_plan` without any `optimizer -> execution` edge.
Result<Value> ExpressionExecutorConstEval(const PhysicalExpr& expr,
                                          const std::vector<Value>* params,
                                          const TimeZoneSpec* tz) {
  DataChunk one_row;
  one_row.Initialize(std::vector<LogicalType>{}, 1);
  one_row.SetCardinality(1);

  Vector out(expr.return_type, 1);
  ExecContext ctx;
  ctx.config.params = params;
  if (tz != nullptr) {
    ctx.config.timezone = std::make_shared<TimeZoneSpec>(*tz);
  }

  Status st = ExpressionExecutor::Evaluate(expr, one_row, &out, &ctx);
  if (!st.ok()) {
    return st;
  }
  return out.GetValue(0);
}

}  // namespace

void EnsureConstEvalRegistered() {
  static std::once_flag kConstEvalOnce;
  std::call_once(kConstEvalOnce, []() {
    SetDefaultConstEvalFn(&ExpressionExecutorConstEval);
  });
}

}  // namespace execution

ExpressionExecutor::~ExpressionExecutor() {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor destroyed while BatchScope is active");
}

ExpressionExecutor::ExpressionExecutor(ExpressionExecutor&& other) noexcept
    : ctx_(std::exchange(other.ctx_, nullptr)),
      expressions_(std::move(other.expressions_)),
      states_(std::move(other.states_)),
      cse_plan_(std::move(other.cse_plan_)),
      in_batch_scope_(std::exchange(other.in_batch_scope_, false)),
      cse_dirty_(std::exchange(other.cse_dirty_, false)),
      has_pruned_state_(std::exchange(other.has_pruned_state_, false)) {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor moved while BatchScope is active");
}

ExpressionExecutor& ExpressionExecutor::operator=(
    ExpressionExecutor&& other) noexcept {
  if (this != &other) {
    assert(!in_batch_scope_ &&
           "ExpressionExecutor move-assigned while BatchScope is active");
    assert(!other.in_batch_scope_ &&
           "ExpressionExecutor moved from while BatchScope is active");
    ctx_ = std::exchange(other.ctx_, nullptr);
    expressions_ = std::move(other.expressions_);
    states_ = std::move(other.states_);
    cse_plan_ = std::move(other.cse_plan_);
    in_batch_scope_ = std::exchange(other.in_batch_scope_, false);
    cse_dirty_ = std::exchange(other.cse_dirty_, false);
    has_pruned_state_ = std::exchange(other.has_pruned_state_, false);
  }
  return *this;
}

void ExpressionExecutor::AddExpression(const PhysicalExpr& expr) {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor::AddExpression called while BatchScope is active");
  expressions_.push_back(&expr);
  states_.push_back(InitExpressionState(expr));
  cse_dirty_ = true;
}

void ExpressionExecutor::ClearExpressions() noexcept {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor::ClearExpressions called while BatchScope is "
         "active");
  expressions_.clear();
  states_.clear();
  cse_plan_.reset();
  cse_dirty_ = false;
  has_pruned_state_ = false;
}

size_t ExpressionExecutor::cse_slot_count() const noexcept {
  return (cse_plan_ != nullptr) ? cse_plan_->slots.size() : 0u;
}

ExpressionExecutor::BatchScope ExpressionExecutor::BeginBatch() noexcept {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor::BeginBatch() must not be nested");
  if (in_batch_scope_) {
    return BatchScope{};
  }

  in_batch_scope_ = true;
  if (cse_plan_ != nullptr) {
    ++cse_plan_->current_epoch;
    if (cse_plan_->current_epoch == 0) {
      for (CseSlot& slot : cse_plan_->slots) {
        slot.eval_epoch = 0;
      }
      cse_plan_->current_epoch = 1;
    }
    cse_plan_->batch_chunk = nullptr;
  }
  return BatchScope{this};
}

void ExpressionExecutor::EndBatch() noexcept {
  if (cse_plan_ != nullptr) {
    for (CseSlot& slot : cse_plan_->slots) {
      if (slot.borrowed_from_input) {
        slot.value.ReleaseSharedRef();
        slot.borrowed_from_input = false;
      }
    }
    cse_plan_->batch_chunk = nullptr;
  }
  in_batch_scope_ = false;
}

void ExpressionExecutor::RebuildCse() {
  if (has_pruned_state_) {
    if (cse_plan_ != nullptr) {
      cse_plan_->slots.clear();
      cse_plan_->batch_chunk = nullptr;
    }
    for (size_t i = 0; i < expressions_.size(); ++i) {
      states_[i] =
          (expressions_[i] != nullptr) ? InitExpressionState(*expressions_[i])
                                       : nullptr;
    }
    has_pruned_state_ = false;
  }

  if (expressions_.empty()) {
    cse_plan_.reset();
    cse_dirty_ = false;
    return;
  }

  // 1. Walk all unconditional pure non-leaf nodes across `states_[0..N-1]`,
  //    computing `subtree_size`, bottom-up `structural_hash`, and flat DFS
  //    pre-order spans `[enter, exit)`.
  std::vector<CseNodeRecord> nodes;
  for (size_t i = 0; i < expressions_.size(); ++i) {
    if (expressions_[i] == nullptr || states_[i] == nullptr) {
      continue;
    }
    (void)CollectCseNodes(expressions_[i], &states_[i], &nodes);
  }

  // 2. Group structurally equivalent nodes (`PhysicalExprEquals`) into
  //    equivalence classes using bottom-up structural hashes as bucket keys.
  struct EquivClass {
    size_t subtree_size = 0;
    size_t first_enter = 0;
    const PhysicalExpr* rep = nullptr;
    std::vector<size_t> member_indices;
  };
  std::vector<EquivClass> classes;
  std::unordered_map<uint64_t, std::vector<size_t>> hash_buckets;
  hash_buckets.reserve(nodes.size());

  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    const CseNodeRecord& rec = nodes[idx];
    if (!rec.active || rec.expr == nullptr) {
      continue;
    }
    auto& bucket = hash_buckets[rec.structural_hash];
    bool matched = false;
    for (size_t cls_idx : bucket) {
      EquivClass& cls = classes[cls_idx];
      if (cls.subtree_size == rec.subtree_size &&
          PhysicalExprEquals(*cls.rep, *rec.expr)) {
        cls.member_indices.push_back(idx);
        matched = true;
        break;
      }
    }
    if (!matched) {
      const size_t new_cls_idx = classes.size();
      classes.push_back(EquivClass{rec.subtree_size, rec.enter, rec.expr,
                                   std::vector<size_t>{idx}});
      bucket.push_back(new_cls_idx);
    }
  }

  // 3. Process classes with >= 2 occurrences in strictly decreasing
  //    `subtree_size` order (tie-breaking by pre-order `first_enter`) so every
  //    ancestor class is decided strictly before all strict descendant classes.
  std::vector<size_t> class_order;
  class_order.reserve(classes.size());
  for (size_t i = 0; i < classes.size(); ++i) {
    if (classes[i].member_indices.size() >= 2) {
      class_order.push_back(i);
    }
  }
  std::sort(class_order.begin(), class_order.end(),
            [&](size_t a, size_t b) noexcept {
              if (classes[a].subtree_size != classes[b].subtree_size) {
                return classes[a].subtree_size > classes[b].subtree_size;
              }
              return classes[a].first_enter < classes[b].first_enter;
            });

  // 4. Materialize a `CseSlot` for each equivalence class with >= 2 still-
  //    active occurrences. Keep occurrence `0`'s strict descendants `active`
  //    inside `slot.state` so nested CSEs (e.g. `Expr0 = f(x)`, `Expr1 =
  //    f(x)+1`, `Expr2 = (f(x)+1)*2`, `Expr3 = (f(x)+1)*2+3` or
  //    `(f(x)+f(x))*(f(x)+f(x))`) are still discovered and deduplicated, while
  //    deactivating occurrences `1..K-1` and all their `[enter, exit)`
  //    descendants.
  std::vector<CseSlot> built_slots;
  std::vector<size_t> active_occ;
  for (size_t cls_idx : class_order) {
    const EquivClass& cls = classes[cls_idx];
    active_occ.clear();
    for (size_t node_idx : cls.member_indices) {
      if (nodes[node_idx].active) {
        active_occ.push_back(node_idx);
      }
    }
    if (active_occ.size() < 2) {
      continue;
    }

    const int32_t slot_id = static_cast<int32_t>(built_slots.size());
    CseNodeRecord& canon = nodes[active_occ[0]];

    CseSlot slot;
    slot.expr = canon.expr;
    slot.state = std::move(*canon.owner_slot);
    slot.value = Vector(canon.expr->return_type, 0u);
    slot.eval_epoch = 0;
    slot.borrowed_from_input = false;
    built_slots.push_back(std::move(slot));

    auto make_cse_ref_state = [slot_id](const PhysicalExpr* e) {
      auto ref = std::make_unique<ExpressionState>();
      ref->expr = e;
      ref->cse_slot_id = slot_id;
      return ref;
    };

    *canon.owner_slot = make_cse_ref_state(canon.expr);
    canon.active = false;

    for (size_t k = 1; k < active_occ.size(); ++k) {
      CseNodeRecord& dup = nodes[active_occ[k]];
      for (size_t sub_idx = dup.enter; sub_idx < dup.exit; ++sub_idx) {
        nodes[sub_idx].active = false;
      }
      *dup.owner_slot = make_cse_ref_state(dup.expr);
    }
  }

  if (built_slots.empty()) {
    cse_plan_.reset();
    has_pruned_state_ = false;
  } else {
    if (cse_plan_ == nullptr) {
      cse_plan_ = std::make_unique<CsePlan>();
    }
    cse_plan_->slots = std::move(built_slots);
    if (cse_plan_->current_epoch == 0) {
      cse_plan_->current_epoch = 1;
    }
    cse_plan_->batch_chunk = nullptr;
    has_pruned_state_ = true;
  }
  cse_dirty_ = false;
}

Status ExpressionExecutor::Evaluate(const DataChunk& chunk, DataChunk* result) {
  if (result == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Evaluate: result chunk is null");
  }
  if (result->column_count() != expressions_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Evaluate: result column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    result->Reset();
    result->SetCardinality(0);
    return Status::Ok();
  }

  // Release externally shared buffers on `result` columns BEFORE opening a
  // `BatchScope` so previous chunks' `CseSlot::value` buffers drop back to
  // `use_count == 1` for zero-alloc in-place reuse, without `result->Reset()`
  // eagerly CoW-allocating throwaway buffers on columns overwritten by
  // `Reference()`.
  for (size_t i = 0; i < expressions_.size(); ++i) {
    result->data(i).ReleaseSharedRef();
  }

  if (cse_dirty_) {
    RebuildCse();
  }

  BatchScope local_scope;
  if (!in_batch_scope_) {
    local_scope = BeginBatch();
  }

  for (size_t i = 0; i < expressions_.size(); ++i) {
    if (Status st = EvaluateExpression(i, chunk, &result->data(i)); !st.ok()) {
      return st;
    }
  }

  result->SetCardinality(row_count);
  return Status::Ok();
}

Status ExpressionExecutor::EvaluateExpression(size_t expr_idx,
                                              const DataChunk& chunk,
                                              Vector* out) {
  if (expr_idx >= expressions_.size() || expressions_[expr_idx] == nullptr ||
      states_[expr_idx] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::EvaluateExpression: expression index out of "
        "bounds");
  }

  if (cse_dirty_) {
    RebuildCse();
  }

  BatchScope local_scope;
  if (!in_batch_scope_) {
    local_scope = BeginBatch();
  }

  CsePlan* cse =
      (cse_plan_ != nullptr && !cse_plan_->slots.empty()) ? cse_plan_.get()
                                                          : nullptr;
  return EvaluateNode(*expressions_[expr_idx], states_[expr_idx].get(), chunk,
                      out, ctx_, cse);
}

Status ExpressionExecutor::EvaluateExpression(const DataChunk& chunk,
                                              Vector* out) {
  return EvaluateExpression(0, chunk, out);
}

Result<size_t> ExpressionExecutor::Select(const DataChunk& chunk,
                                          SelectionVector* sel) {
  if (expressions_.size() != 1 || expressions_[0] == nullptr ||
      states_[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Select requires exactly one registered predicate");
  }

  if (cse_dirty_) {
    RebuildCse();
  }

  BatchScope local_scope;
  if (!in_batch_scope_) {
    local_scope = BeginBatch();
  }

  CsePlan* cse =
      (cse_plan_ != nullptr && !cse_plan_->slots.empty()) ? cse_plan_.get()
                                                          : nullptr;
  return SelectNode(*expressions_[0], states_[0].get(), chunk, sel, ctx_, cse);
}

Status ExpressionExecutor::Evaluate(const PhysicalExpr& expr,
                                    const DataChunk& chunk, Vector* out,
                                    const ExecContext* ctx) {
  ExpressionExecutor exec(expr, ctx);
  return exec.EvaluateExpression(0, chunk, out);
}

Result<size_t> ExpressionExecutor::Select(const PhysicalExpr& predicate,
                                          const DataChunk& chunk,
                                          SelectionVector* sel,
                                          const ExecContext* ctx) {
  ExpressionExecutor exec(predicate, ctx);
  return exec.Select(chunk, sel);
}

}  // namespace rocksql
