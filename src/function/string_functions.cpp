// =============================================================================
// function/string_functions.cpp — Built-In String & Text Scalar Functions
// =============================================================================
//
// Co-locates binding, metadata, and vectorized execution for SQL text scalar
// functions (`LOWER`, `UPPER`, `LENGTH` / `CHAR_LENGTH` / `CHARACTER_LENGTH`).
// Future text functions (`SUBSTR`, `TRIM`, `REPLACE`, `SPLIT_PART`, etc.)
// register directly in `RegisterStringFunctions`.
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "common/text_utils.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// LOWER(text) & UPPER(text)
// -----------------------------------------------------------------------------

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

// -----------------------------------------------------------------------------
// LENGTH(text) / CHAR_LENGTH(text) / CHARACTER_LENGTH(text)
// -----------------------------------------------------------------------------

Status EvalTextLengthRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Count UTF-8 code points by skipping continuation bytes (`10xxxxxx`),
  // matching PostgreSQL's character-count `LENGTH(text)` semantics.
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

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterStringFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "lower",
      .explain_name = "LOWER",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryTextFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalTextCaseFoldRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "upper",
      .explain_name = "UPPER",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryTextFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalTextCaseFoldRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "length",
      .explain_name = "LENGTH",
      .aliases = {"char_length", "character_length"},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryTextFunc<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalTextLengthRow>,
  });
}

}  // namespace rocksql::function_detail
