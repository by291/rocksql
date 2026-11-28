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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"
#include "common/text_utils.hpp"

namespace rocksql::expr_detail {
namespace {

// -----------------------------------------------------------------------------
// Array Element Comparison Helpers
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
    res.push_back(ToLower ? text_utils::ToLowerAscii(ch)
                          : text_utils::ToUpperAscii(ch));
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
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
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

// Dispatch table pairing every `ScalarFuncKind` (in exact enum declaration
// order) with its allowed `[min_args, max_args]` arity range and vectorized
// chunk evaluator. Sized directly from `ScalarFuncKind::kCount` so appending a
// new enumerator without registering a row fails `static_assert` at compile
// time with zero duplicated index-mapping boilerplate.
constexpr size_t kNumScalarFuncs =
    static_cast<size_t>(ScalarFuncKind::kCount);

constexpr std::array<ScalarFuncEntry, kNumScalarFuncs> kScalarFuncTable{{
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
}};

constexpr bool ValidateScalarFuncTable() noexcept {
  for (size_t i = 0; i < kScalarFuncTable.size(); ++i) {
    const ScalarFuncEntry& entry = kScalarFuncTable[i];
    if (entry.kind != static_cast<ScalarFuncKind>(i)) {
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
  const size_t idx = static_cast<size_t>(kind);
  if (idx >= kScalarFuncTable.size()) {
    return nullptr;
  }
  return &kScalarFuncTable[idx];
}

}  // namespace

// -----------------------------------------------------------------------------
// Cross-TU Scalar Function Entry Point
// -----------------------------------------------------------------------------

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
