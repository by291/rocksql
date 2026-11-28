// =============================================================================
// execution/expr/scalar_functions.cpp — Pattern, Array & Scalar Function Table
// =============================================================================
//
// Houses text/array matching utilities and the vectorized `BoundScalarFuncExpr`
// evaluator:
//   1. `MatchLike` & `EvalTextRegex` (`LIKE`/`ILIKE` linear-time matcher and
//      POSIX ERE regex evaluation with `std::regex_error` -> SQLSTATE `2201B`).
//   2. `ParsePgArrayText` & `FormatPgArrayElement` (PostgreSQL `{a,b,"c"}` and
//      space-delimited `int2vector`/`oidvector` parsing and quoting).
//   3. `EvalScalarFunc`: dispatches `ScalarFuncKind` ONCE per chunk through the
//      compile-time validated `kScalarFuncTable` lookup array, then drives flat
//      per-row loops (`RunScalarRowLoop`) with zero per-row virtual dispatch or
//      kind switching.
// =============================================================================

#include "execution/expr/expr_internal.hpp"
#include "execution/expression_executor.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"

namespace rocksql::expr_detail {
namespace {

// -----------------------------------------------------------------------------
// UTF-8 & PostgreSQL Array Text Utilities
// -----------------------------------------------------------------------------

// Returns the byte length (1..4) of the UTF-8 character starting at `pos`,
// falling back safely to 1 byte on malformed/truncated byte sequences.
size_t Utf8CharLen(std::string_view sv, size_t pos) noexcept {
  if (pos >= sv.size()) {
    return 0;
  }
  const unsigned char b0 = static_cast<unsigned char>(sv[pos]);
  if ((b0 & 0x80u) == 0) {
    return 1;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < sv.size() &&
      (static_cast<unsigned char>(sv[pos + 1]) & 0xC0u) == 0x80u) {
    return 2;
  }
  if ((b0 & 0xF0u) == 0xE0u && pos + 2 < sv.size() &&
      (static_cast<unsigned char>(sv[pos + 1]) & 0xC0u) == 0x80u &&
      (static_cast<unsigned char>(sv[pos + 2]) & 0xC0u) == 0x80u) {
    return 3;
  }
  if ((b0 & 0xF8u) == 0xF0u && pos + 3 < sv.size() &&
      (static_cast<unsigned char>(sv[pos + 1]) & 0xC0u) == 0x80u &&
      (static_cast<unsigned char>(sv[pos + 2]) & 0xC0u) == 0x80u &&
      (static_cast<unsigned char>(sv[pos + 3]) & 0xC0u) == 0x80u) {
    return 4;
  }
  return 1;
}

bool CharsEqualLike(std::string_view a, std::string_view b,
                    bool case_insensitive) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  if (case_insensitive && a.size() == 1) {
    return ToLowerAscii(a[0]) == ToLowerAscii(b[0]);
  }
  return a == b;
}

constexpr std::string_view TrimArrayWhitespace(std::string_view sv) noexcept {
  while (!sv.empty() &&
         (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
          sv.front() == '\r')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' ||
          sv.back() == '\r')) {
    sv.remove_suffix(1);
  }
  return sv;
}

constexpr bool IsAsciiNullKeyword(std::string_view token) noexcept {
  return token.size() == 4 && ToLowerAscii(token[0]) == 'n' &&
         ToLowerAscii(token[1]) == 'u' && ToLowerAscii(token[2]) == 'l' &&
         ToLowerAscii(token[3]) == 'l';
}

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

Status CompareArrayScalarValues(BinaryOp op, const Value& lhs, const Value& rhs,
                                bool* out_bool) {
  if (lhs.Type().id == TypeId::TEXT &&
      (op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
       op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH)) {
    return EvalTextRegex(op, lhs.GetText(), rhs.GetText(), out_bool);
  }
  if (!IsComparisonOp(op)) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator unsupported in ANY/ALL array comparison");
  }

  switch (lhs.Type().id) {
    case TypeId::BOOLEAN:
      *out_bool = ApplyComparison(op, lhs.GetBool(), rhs.GetBool());
      return Status::Ok();
    case TypeId::INT4:
      *out_bool = ApplyComparison(op, lhs.GetInt4(), rhs.GetInt4());
      return Status::Ok();
    case TypeId::INT8:
      *out_bool = ApplyComparison(op, lhs.GetInt8(), rhs.GetInt8());
      return Status::Ok();
    case TypeId::FLOAT8:
      *out_bool = ApplyFloat8Comparison(op, lhs.GetFloat8(), rhs.GetFloat8());
      return Status::Ok();
    case TypeId::TEXT:
      *out_bool = ApplyComparison(op, lhs.GetText(), rhs.GetText());
      return Status::Ok();
    case TypeId::NUMERIC:
      *out_bool = ApplyComparison(op, lhs.GetNumeric(), rhs.GetNumeric());
      return Status::Ok();
    case TypeId::DATE:
      *out_bool = ApplyComparison(op, lhs.GetDate(), rhs.GetDate());
      return Status::Ok();
    case TypeId::TIMESTAMP:
      *out_bool = ApplyComparison(op, lhs.GetTimestamp(), rhs.GetTimestamp());
      return Status::Ok();
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      *out_bool = false;
      return Status::Ok();
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Vectorized Scalar Function Loop & Individual Category Handlers
// -----------------------------------------------------------------------------

using ScalarFuncChunkFn = Status (*)(const BoundScalarFuncExpr& sf,
                                     const std::vector<Vector>& arg_vecs,
                                     bool all_const, size_t count, Vector* out,
                                     const ExecContext* ctx);

// Compiles a flat, direct chunk loop for `RowFn` so `sf.func` is dispatched
// once per expression node while `RowFn` inlines cleanly inside the loop.
template <auto RowFn>
Status RunScalarRowLoop(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const ExecContext* ctx) {
  if (all_const) {
    Vector tmp(out->type(), 1);
    Status st = RowFn(sf, arg_vecs, 0, &tmp, 0, ctx);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(sf, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// --- Numeric Math ---

Status EvalAbsRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  switch (arg_vec.type().id) {
    case TypeId::INT4: {
      const int32_t v = arg_vec.GetInt4(in_idx);
      if (v == std::numeric_limits<int32_t>::min()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "integer out of range");
      }
      dst->SetInt4(out_idx, v < 0 ? -v : v);
      return Status::Ok();
    }
    case TypeId::INT8: {
      const int64_t v = arg_vec.GetInt8(in_idx);
      if (v == std::numeric_limits<int64_t>::min()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      dst->SetInt8(out_idx, v < 0 ? -v : v);
      return Status::Ok();
    }
    case TypeId::FLOAT8:
      dst->SetFloat8(out_idx, std::abs(arg_vec.GetFloat8(in_idx)));
      return Status::Ok();
    case TypeId::NUMERIC: {
      constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
      const Int128 v = arg_vec.GetNumeric(in_idx);
      if (v == kMinInt128) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric out of range");
      }
      dst->SetNumeric(out_idx, v < 0 ? -v : v);
      return Status::Ok();
    }
    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "ABS requires numeric operand");
  }
  return Status::Error(SqlState::UNDEFINED_FUNCTION,
                       "ABS requires numeric operand");
}

// --- Unary Text Functions (`LOWER`, `UPPER`, `LENGTH`) ---

template <bool ToLower>
Status EvalTextCaseFoldRow(const BoundScalarFuncExpr& /*sf*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view sv = arg_vec.GetText(in_idx);
  std::string res;
  res.reserve(sv.size());
  for (char ch : sv) {
    res.push_back(ToLower ? ToLowerAscii(ch) : ToUpperAscii(ch));
  }
  dst->SetText(out_idx, res);
  return Status::Ok();
}

Status EvalTextLengthRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Count UTF-8 code points (skipping continuation bytes `10xxxxxx`),
  // matching PostgreSQL's character-count LENGTH(text) semantics.
  const std::string_view sv = arg_vec.GetText(in_idx);
  uint64_t cp_count = 0;
  for (unsigned char b : sv) {
    if ((b & 0xC0u) != 0x80u) {
      ++cp_count;
    }
  }
  if (cp_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "string length exceeds int32 range");
  }
  dst->SetInt4(out_idx, static_cast<int32_t>(cp_count));
  return Status::Ok();
}

// --- Array Inspection, Subscript & Quantified Comparison ---

Status EvalArrayUpperRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (arg_vecs[1].GetInt4(in_idx) != 1) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  std::vector<std::optional<std::string>> elems;
  ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, static_cast<int32_t>(elems.size()));
  }
  return Status::Ok();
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
  ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems, &braced);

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

  auto parsed_res = Value::ParseFromText(sf.return_type,
                                         *elems[static_cast<size_t>(zero_based)]);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }
  dst->SetValue(out_idx, std::move(parsed_res).value());
  return Status::Ok();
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
  ParsePgArrayText(arg_vecs[2].GetText(in_idx), &elems);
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
  ParsePgArrayText(raw_arr, &elems, &braced);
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

// --- Session & PostgreSQL Catalog Metadata Inspection ---

constexpr std::string_view kSchemaPublic = "public";
constexpr std::string_view kDbRockSql = "rocksql";
constexpr std::string_view kPgVersion = "PostgreSQL 16.0 (RockSQL)";

template <const std::string_view& Literal>
Status EvalConstMetadataRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  dst->SetText(out_idx, Literal);
  return Status::Ok();
}

Status EvalAlwaysNullRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& /*arg_vecs*/,
                         size_t /*in_idx*/, Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  dst->SetNull(out_idx);
  return Status::Ok();
}

Status EvalPgGetUserByIdRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  dst->SetText(out_idx, "rocksql");
  return Status::Ok();
}

Status EvalPgTableIsVisibleRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  dst->SetBool(out_idx, true);
  return Status::Ok();
}

Status EvalFormatTypeRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const int64_t type_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t typmod =
      arg_vecs[1].IsNull(in_idx) ? -1 : arg_vecs[1].GetInt4(in_idx);
  dst->SetText(out_idx, FormatPgTypeName(type_oid, typmod));
  return Status::Ok();
}

Status EvalPgGetExprRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  dst->SetText(out_idx, "");
  return Status::Ok();
}

Status EvalPgGetIndexDefRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_indexdef requires ExecContext::catalog");
  }
  const int64_t idx_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t colno =
      (arg_vecs.size() >= 2) ? arg_vecs[1].GetInt4(in_idx) : 0;
  const std::optional<std::string> def =
      FormatPgIndexDef(*ctx->catalog, idx_oid, colno);
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

Status EvalPgPartitionAncestorsRow(const BoundScalarFuncExpr& /*sf*/,
                                   const std::vector<Vector>& arg_vecs,
                                   size_t in_idx, Vector* dst, size_t out_idx,
                                   const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  // Tables in RockSQL are non-partitioned; `pg_partition_ancestors` yields the
  // table OID itself, matching non-partitioned PostgreSQL tables.
  dst->SetInt8(out_idx, arg_vecs[0].GetInt8(in_idx));
  return Status::Ok();
}

Status EvalPgRelationIsPublishableRow(const BoundScalarFuncExpr& /*sf*/,
                                      const std::vector<Vector>& arg_vecs,
                                      size_t in_idx, Vector* dst,
                                      size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_relation_is_publishable requires ExecContext::catalog");
  }
  dst->SetBool(out_idx,
               detail::IsPgRelationPublishable(*ctx->catalog,
                                               arg_vecs[0].GetInt8(in_idx)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Declarative Scalar Function Dispatch Table
// -----------------------------------------------------------------------------

struct ScalarFuncEntry {
  ScalarFuncKind kind;
  size_t min_args;
  size_t max_args;
  ScalarFuncChunkFn handler;
};

// Dispatch table pairing every `ScalarFuncKind` with its allowed `[min_args,
// max_args]` arity range and vectorized chunk evaluator. Ordered alongside
// `ScalarFuncIndex` below and validated in both directions at compile time.
constexpr auto kScalarFuncTable = std::to_array<ScalarFuncEntry>({
    {ScalarFuncKind::ABS, 1, 1, &RunScalarRowLoop<&EvalAbsRow>},
    {ScalarFuncKind::LOWER, 1, 1,
     &RunScalarRowLoop<&EvalTextCaseFoldRow<true>>},
    {ScalarFuncKind::UPPER, 1, 1,
     &RunScalarRowLoop<&EvalTextCaseFoldRow<false>>},
    {ScalarFuncKind::LENGTH, 1, 1, &RunScalarRowLoop<&EvalTextLengthRow>},
    {ScalarFuncKind::PG_GET_USERBYID, 1, 1,
     &RunScalarRowLoop<&EvalPgGetUserByIdRow>},
    {ScalarFuncKind::PG_TABLE_IS_VISIBLE, 1, 1,
     &RunScalarRowLoop<&EvalPgTableIsVisibleRow>},
    {ScalarFuncKind::FORMAT_TYPE, 2, 2,
     &RunScalarRowLoop<&EvalFormatTypeRow>},
    {ScalarFuncKind::PG_GET_EXPR, 2, 3,
     &RunScalarRowLoop<&EvalPgGetExprRow>},
    {ScalarFuncKind::PG_GET_INDEXDEF, 1, 3,
     &RunScalarRowLoop<&EvalPgGetIndexDefRow>},
    {ScalarFuncKind::PG_GET_CONSTRAINTDEF, 1, 2,
     &RunScalarRowLoop<&EvalAlwaysNullRow>},
    {ScalarFuncKind::PG_PARTITION_ANCESTORS, 1, 1,
     &RunScalarRowLoop<&EvalPgPartitionAncestorsRow>},
    {ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS, 1, 1,
     &RunScalarRowLoop<&EvalAlwaysNullRow>},
    {ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE, 1, 1,
     &RunScalarRowLoop<&EvalPgRelationIsPublishableRow>},
    {ScalarFuncKind::ARRAY_UPPER, 2, 2,
     &RunScalarRowLoop<&EvalArrayUpperRow>},
    {ScalarFuncKind::ARRAY_SUBSCRIPT, 2, 2,
     &RunScalarRowLoop<&EvalArraySubscriptRow>},
    {ScalarFuncKind::ARRAY_OP_ANY, 3, 3,
     &RunScalarRowLoop<&EvalArrayQuantifiedRow<false>>},
    {ScalarFuncKind::ARRAY_OP_ALL, 3, 3,
     &RunScalarRowLoop<&EvalArrayQuantifiedRow<true>>},
    {ScalarFuncKind::CURRENT_SCHEMA, 0, 0,
     &RunScalarRowLoop<&EvalConstMetadataRow<kSchemaPublic>>},
    {ScalarFuncKind::CURRENT_DATABASE, 0, 0,
     &RunScalarRowLoop<&EvalConstMetadataRow<kDbRockSql>>},
    {ScalarFuncKind::VERSION, 0, 0,
     &RunScalarRowLoop<&EvalConstMetadataRow<kPgVersion>>},
    {ScalarFuncKind::ARRAY_TO_STRING, 2, 3,
     &RunScalarRowLoop<&EvalArrayToStringRow>},
});

constexpr size_t kInvalidScalarFuncIndex = std::numeric_limits<size_t>::max();

template <ScalarFuncKind Kind, size_t Index>
constexpr size_t CheckedScalarFuncIndex() noexcept {
  static_assert(Index < kScalarFuncTable.size(),
                "kScalarFuncTable is missing an entry for ScalarFuncKind");
  static_assert(kScalarFuncTable[Index].kind == Kind,
                "kScalarFuncTable entry disagrees with ScalarFuncIndex");
  return Index;
}

// Exhaustively maps every `ScalarFuncKind` enumerator to its exact index in
// `kScalarFuncTable`. Intentionally omits `default:` inside the `switch` so
// `-Wswitch` (under `-Wall -Wextra -Wpedantic`) immediately flags any newly
// added `ScalarFuncKind` enumerator without updating `scalar_functions.cpp`,
// while `CheckedScalarFuncIndex` rejects missing or colliding table entries.
constexpr size_t ScalarFuncIndex(ScalarFuncKind kind) noexcept {
  switch (kind) {
    case ScalarFuncKind::ABS:
      return CheckedScalarFuncIndex<ScalarFuncKind::ABS, 0>();
    case ScalarFuncKind::LOWER:
      return CheckedScalarFuncIndex<ScalarFuncKind::LOWER, 1>();
    case ScalarFuncKind::UPPER:
      return CheckedScalarFuncIndex<ScalarFuncKind::UPPER, 2>();
    case ScalarFuncKind::LENGTH:
      return CheckedScalarFuncIndex<ScalarFuncKind::LENGTH, 3>();
    case ScalarFuncKind::PG_GET_USERBYID:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_GET_USERBYID, 4>();
    case ScalarFuncKind::PG_TABLE_IS_VISIBLE:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_TABLE_IS_VISIBLE, 5>();
    case ScalarFuncKind::FORMAT_TYPE:
      return CheckedScalarFuncIndex<ScalarFuncKind::FORMAT_TYPE, 6>();
    case ScalarFuncKind::PG_GET_EXPR:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_GET_EXPR, 7>();
    case ScalarFuncKind::PG_GET_INDEXDEF:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_GET_INDEXDEF, 8>();
    case ScalarFuncKind::PG_GET_CONSTRAINTDEF:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_GET_CONSTRAINTDEF, 9>();
    case ScalarFuncKind::PG_PARTITION_ANCESTORS:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_PARTITION_ANCESTORS,
                                    10>();
    case ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS:
      return CheckedScalarFuncIndex<
          ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS, 11>();
    case ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE:
      return CheckedScalarFuncIndex<ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE,
                                    12>();
    case ScalarFuncKind::ARRAY_UPPER:
      return CheckedScalarFuncIndex<ScalarFuncKind::ARRAY_UPPER, 13>();
    case ScalarFuncKind::ARRAY_SUBSCRIPT:
      return CheckedScalarFuncIndex<ScalarFuncKind::ARRAY_SUBSCRIPT, 14>();
    case ScalarFuncKind::ARRAY_OP_ANY:
      return CheckedScalarFuncIndex<ScalarFuncKind::ARRAY_OP_ANY, 15>();
    case ScalarFuncKind::ARRAY_OP_ALL:
      return CheckedScalarFuncIndex<ScalarFuncKind::ARRAY_OP_ALL, 16>();
    case ScalarFuncKind::CURRENT_SCHEMA:
      return CheckedScalarFuncIndex<ScalarFuncKind::CURRENT_SCHEMA, 17>();
    case ScalarFuncKind::CURRENT_DATABASE:
      return CheckedScalarFuncIndex<ScalarFuncKind::CURRENT_DATABASE, 18>();
    case ScalarFuncKind::VERSION:
      return CheckedScalarFuncIndex<ScalarFuncKind::VERSION, 19>();
    case ScalarFuncKind::ARRAY_TO_STRING:
      return CheckedScalarFuncIndex<ScalarFuncKind::ARRAY_TO_STRING, 20>();
  }
  return kInvalidScalarFuncIndex;
}

constexpr bool ValidateScalarFuncTable() noexcept {
  for (size_t i = 0; i < kScalarFuncTable.size(); ++i) {
    const ScalarFuncEntry& entry = kScalarFuncTable[i];
    if (ScalarFuncIndex(entry.kind) != i) {
      return false;
    }
    if (entry.min_args > entry.max_args) {
      return false;
    }
    if (entry.handler == nullptr) {
      return false;
    }
  }
  return true;
}

static_assert(ValidateScalarFuncTable(),
              "kScalarFuncTable must stay aligned with enum ScalarFuncKind");

const ScalarFuncEntry* LookupScalarFunc(ScalarFuncKind kind) noexcept {
  const size_t idx = ScalarFuncIndex(kind);
  if (idx >= kScalarFuncTable.size()) {
    return nullptr;
  }
  return &kScalarFuncTable[idx];
}

}  // namespace

// -----------------------------------------------------------------------------
// Cross-TU Pattern, Array & Scalar Function Entry Points
// -----------------------------------------------------------------------------

bool MatchLike(std::string_view text, std::string_view pattern,
               bool case_insensitive) noexcept {
  size_t ti = 0;
  size_t pi = 0;
  size_t star_pi = std::string_view::npos;
  size_t star_ti = 0;

  while (ti < text.size()) {
    if (pi < pattern.size() && pattern[pi] == '%') {
      // Collapse consecutive '%' wildcards and record the backtrack anchor
      // immediately after the '%' run so retries resume at the next token.
      while (pi < pattern.size() && pattern[pi] == '%') {
        ++pi;
      }
      star_pi = pi;
      star_ti = ti;
      if (pi == pattern.size()) {
        return true;
      }
      continue;
    }

    if (pi < pattern.size() && pattern[pi] == '_') {
      ti += Utf8CharLen(text, ti);
      ++pi;
      continue;
    }

    if (pi < pattern.size()) {
      const bool escaped = (pattern[pi] == '\\' && pi + 1 < pattern.size());
      const size_t lit_pi = escaped ? (pi + 1) : pi;
      const size_t plen = Utf8CharLen(pattern, lit_pi);
      const size_t step_pi = (escaped ? 1 : 0) + plen;
      const size_t tlen = Utf8CharLen(text, ti);

      if (tlen == plen &&
          CharsEqualLike(text.substr(ti, tlen), pattern.substr(lit_pi, plen),
                         case_insensitive)) {
        ti += tlen;
        pi += step_pi;
        continue;
      }
    }

    // Mismatch or exhausted pattern while text remains: advance the latest '%'
    // match by one UTF-8 character and retry.
    if (star_pi != std::string_view::npos) {
      star_ti += Utf8CharLen(text, star_ti);
      ti = star_ti;
      pi = star_pi;
      continue;
    }

    return false;
  }

  while (pi < pattern.size() && pattern[pi] == '%') {
    ++pi;
  }
  return pi == pattern.size();
}

Status EvalTextRegex(BinaryOp op, std::string_view text,
                     std::string_view pattern_sv, bool* out_matched) {
  bool matched = false;
  try {
    std::regex::flag_type flags = std::regex::extended | std::regex::nosubs;
    if (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH) {
      flags |= std::regex::icase;
    }
    std::regex pattern(pattern_sv.begin(), pattern_sv.end(), flags);
    matched = std::regex_search(text.begin(), text.end(), pattern);
  } catch (const std::regex_error& err) {
    return Status::Error(
        SqlState::INVALID_REGULAR_EXPRESSION,
        std::string("invalid regular expression: ") + err.what());
  }

  const bool negated =
      (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);
  *out_matched = negated ? !matched : matched;
  return Status::Ok();
}

void ParsePgArrayText(std::string_view raw,
                      std::vector<std::optional<std::string>>* out,
                      bool* out_braced) {
  out->clear();
  std::string_view sv = TrimArrayWhitespace(raw);
  const bool braced = (sv.size() >= 2 && sv.front() == '{' && sv.back() == '}');
  if (out_braced != nullptr) {
    *out_braced = braced;
  }

  if (braced) {
    sv = TrimArrayWhitespace(sv.substr(1, sv.size() - 2));
    if (sv.empty()) {
      return;
    }

    size_t pos = 0;
    while (pos <= sv.size()) {
      while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) {
        ++pos;
      }
      if (pos < sv.size() && sv[pos] == '"') {
        ++pos;
        std::string elem;
        while (pos < sv.size()) {
          if (sv[pos] == '\\' && pos + 1 < sv.size()) {
            elem.push_back(sv[pos + 1]);
            pos += 2;
          } else if (sv[pos] == '"') {
            if (pos + 1 < sv.size() && sv[pos + 1] == '"') {
              elem.push_back('"');
              pos += 2;
            } else {
              ++pos;
              break;
            }
          } else {
            elem.push_back(sv[pos++]);
          }
        }
        out->push_back(std::move(elem));
        while (pos < sv.size() && sv[pos] != ',') {
          ++pos;
        }
        if (pos < sv.size() && sv[pos] == ',') {
          ++pos;
          continue;
        }
        break;
      }

      const size_t comma = sv.find(',', pos);
      std::string_view token =
          (comma == std::string_view::npos) ? sv.substr(pos)
                                            : sv.substr(pos, comma - pos);
      token = TrimArrayWhitespace(token);
      if (IsAsciiNullKeyword(token)) {
        out->push_back(std::nullopt);
      } else {
        out->emplace_back(std::string(token));
      }
      if (comma == std::string_view::npos) {
        break;
      }
      pos = comma + 1;
    }
    return;
  }

  if (sv.empty()) {
    return;
  }

  // Space-delimited vector representation (`int2vector`, `oidvector`, etc.).
  size_t pos = 0;
  while (pos < sv.size()) {
    while (pos < sv.size() &&
           (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == '\n' ||
            sv[pos] == '\r')) {
      ++pos;
    }
    if (pos >= sv.size()) {
      break;
    }
    const size_t start = pos;
    while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '\t' &&
           sv[pos] != '\n' && sv[pos] != '\r') {
      ++pos;
    }
    out->emplace_back(std::string(sv.substr(start, pos - start)));
  }
}

void FormatPgArrayElement(std::string_view elem, std::string* out) {
  bool needs_quote = elem.empty() || IsAsciiNullKeyword(elem);
  if (!needs_quote) {
    for (char ch : elem) {
      if (ch == '{' || ch == '}' || ch == ',' || ch == '"' || ch == '\\' ||
          ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
        needs_quote = true;
        break;
      }
    }
  }

  if (!needs_quote) {
    out->append(elem);
    return;
  }

  out->push_back('"');
  for (char ch : elem) {
    if (ch == '"' || ch == '\\') {
      out->push_back('\\');
    }
    out->push_back(ch);
  }
  out->push_back('"');
}

Status EvalScalarFunc(const BoundScalarFuncExpr& sf, const DataChunk& chunk,
                      Vector* out, const ExecContext* ctx) {
  const ScalarFuncEntry* entry = LookupScalarFunc(sf.func);
  if (entry == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR, "Unknown ScalarFuncKind");
  }

  if (sf.args.size() < entry->min_args || sf.args.size() > entry->max_args) {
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

  return entry->handler(sf, arg_vecs, all_const, count, out, ctx);
}

}  // namespace rocksql::expr_detail
