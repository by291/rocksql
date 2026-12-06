// =============================================================================
// function/string_functions.cpp — Built-In String, Bytea & UUID Scalar Functions
// =============================================================================
//
// Co-locates binding, volatility metadata, and vectorized execution for SQL
// text, binary (`BYTEA`), and UUID scalar built-ins:
//   - Case & inspection: `lower`, `upper`, `initcap`, `length` (text & bytea),
//     `char_length`/`character_length`, `octet_length` (text & bytea)
//   - Slicing & padding: `substr`, `substring` (text positional, text POSIX
//     regex, and bytea positional), `left`, `right`, `lpad`, `rpad`, `repeat`,
//     `reverse`
//   - Trimming, search & splitting: `btrim` (`trim`), `ltrim`, `rtrim`,
//     `replace`, `split_part`, `strpos`, `position`, `regexp_replace`
//   - Concatenation: `concat`, `concat_ws`
//   - Binary (`BYTEA`): `get_byte`, `set_byte`, `encode`, `decode`
//   - UUID: `gen_random_uuid` (RFC 4122 version 4)
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/text_utils.hpp"
#include "common/value.hpp"

namespace rocksql::function_detail {
namespace {

// Upper bound on output size produced by `repeat` / `lpad` / `rpad` to guard
// against adversarial allocations (`repeat('a', 2000000000)` -> SQLSTATE 54000).
constexpr size_t kMaxGeneratedTextBytes = 64ULL * 1024ULL * 1024ULL;

// -----------------------------------------------------------------------------
// UTF-8 Code-Point Iteration & Shared Argument Binding Helpers
// -----------------------------------------------------------------------------

// Splits `sv` into byte-offset boundaries of each UTF-8 code point, appending
// `sv.size()` as the final sentinel (`offsets.size() == cp_count + 1`).
std::vector<size_t> BuildUtf8Offsets(std::string_view sv) {
  std::vector<size_t> offsets;
  offsets.reserve(sv.size() + 1);
  size_t pos = 0;
  while (pos < sv.size()) {
    offsets.push_back(pos);
    const size_t step = text_utils::Utf8CharLen(sv, pos);
    pos += (step > 0) ? step : 1;
  }
  offsets.push_back(sv.size());
  return offsets;
}

Result<std::unique_ptr<BoundExpr>> BindByteaArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto res =
      binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::BYTEA});
  if (!res.ok()) {
    return res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(res.value());
  const LogicalType t = arg->return_type;
  if (t.id == TypeId::BYTEA) {
    return arg;
  }
  if (t.id == TypeId::SQL_NULL ||
      (t.id == TypeId::TEXT && binder_detail::IsStringLiteral(ast_arg))) {
    return binder_detail::EnsureCast(std::move(arg),
                                     LogicalType{TypeId::BYTEA});
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "function " + std::string(func_name) + "(" + t.Name() +
          ") does not exist");
}

Result<std::unique_ptr<BoundExpr>> BindTextOrByteaArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx, bool allow_bytea) {
  auto res = binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::TEXT});
  if (!res.ok()) {
    return res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(res.value());
  const LogicalType t = arg->return_type;
  if (t.id == TypeId::TEXT || t.id == TypeId::SQL_NULL) {
    return binder_detail::EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
  }
  if (allow_bytea && t.id == TypeId::BYTEA) {
    return arg;
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "function " + std::string(func_name) + "(" + t.Name() +
          ") does not exist");
}

// -----------------------------------------------------------------------------
// 1. LOWER(text), UPPER(text), INITCAP(text)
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

Status EvalInitcapRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view sv = arg_vecs[0].GetText(in_idx);
  std::string out;
  out.reserve(sv.size());

  bool start_of_word = true;
  for (char ch : sv) {
    const unsigned char u = static_cast<unsigned char>(ch);
    if (std::isalnum(u) != 0) {
      out.push_back(start_of_word ? text_utils::ToUpperAscii(ch)
                                  : text_utils::ToLowerAscii(ch));
      start_of_word = false;
    } else {
      out.push_back(ch);
      start_of_word = true;
    }
  }

  dst->SetText(out_idx, out);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. LENGTH(text | bytea), CHAR_LENGTH(text), OCTET_LENGTH(text | bytea)
// -----------------------------------------------------------------------------

template <bool ByteaAllowedForAllAliases>
Result<std::unique_ptr<BoundExpr>> BindLengthOrOctetLength(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  const bool allow_bytea =
      ByteaAllowedForAllAliases || (fc.func_name == "length");
  auto arg_res = BindTextOrByteaArg(fc.func_name, *fc.args[0], ctx, allow_bytea);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, std::move(args));
}

Status EvalLengthRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (arg_vec.type().id == TypeId::BYTEA) {
    const std::string_view bytes = arg_vec.GetBytea(in_idx);
    if (bytes.size() >
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bytea length exceeds int32 range");
    }
    dst->SetInt4(out_idx, static_cast<int32_t>(bytes.size()));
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

Status EvalOctetLengthRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view bytes = (arg_vec.type().id == TypeId::BYTEA)
                                     ? arg_vec.GetBytea(in_idx)
                                     : arg_vec.GetText(in_idx);
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "octet length exceeds int32 range");
  }

  dst->SetInt4(out_idx, static_cast<int32_t>(bytes.size()));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. SUBSTR / SUBSTRING (TEXT positional, TEXT POSIX regex, BYTEA positional)
// -----------------------------------------------------------------------------

template <bool AllowRegexOverload>
Result<std::unique_ptr<BoundExpr>> BindSubstrFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto src_res =
      BindTextOrByteaArg(fc.func_name, *fc.args[0], ctx, /*allow_bytea=*/true);
  if (!src_res.ok()) {
    return src_res.status();
  }
  std::unique_ptr<BoundExpr> src = std::move(src_res.value());
  const LogicalType ret_type = src->return_type;

  // Disambiguate 2-arg `substring(text, pattern_text)` (generated by SQL
  // `SUBSTRING(s FROM 'regex')`) from positional `substring(text, start_int)`.
  if constexpr (AllowRegexOverload) {
    if (fc.args.size() == 2 && ret_type.id == TypeId::TEXT) {
      auto second_res = binder_detail::BindExpr(*fc.args[1], ctx);
      if (!second_res.ok()) {
        return second_res.status();
      }
      std::unique_ptr<BoundExpr> second = std::move(second_res.value());
      const TypeId s_id = second->return_type.id;
      if (s_id == TypeId::TEXT || s_id == TypeId::SQL_NULL) {
        second = binder_detail::EnsureCast(std::move(second),
                                           LogicalType{TypeId::TEXT});
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(src));
        args.push_back(std::move(second));
        return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
      }
      if (s_id == TypeId::INT4 || s_id == TypeId::INT8) {
        second = binder_detail::EnsureCast(std::move(second),
                                           LogicalType{TypeId::INT4});
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(src));
        args.push_back(std::move(second));
        return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
      }
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function substring(text, " + second->return_type.Name() +
              ") does not exist");
    }
  }

  auto start_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!start_res.ok()) {
    return start_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  args.push_back(std::move(src));
  args.push_back(std::move(start_res.value()));

  if (fc.args.size() == 3) {
    auto len_res =
        BindIntArg(fc.func_name, *fc.args[2], ctx, LogicalType{TypeId::INT4});
    if (!len_res.ok()) {
      return len_res.status();
    }
    args.push_back(std::move(len_res.value()));
  }

  return MakeScalarFunc(self, ret_type, std::move(args));
}

// Computes PostgreSQL 1-based inclusive-start / exclusive-end slice bounds
// `[out_start0, out_end0)` in 0-based unit indices over a sequence of length
// `total_units`.
Status ComputePgSliceBounds(int64_t total_units, int32_t start1, bool has_len,
                            int32_t len, bool reject_negative_len,
                            size_t* out_start0, size_t* out_end0) {
  if (has_len && len < 0) {
    if (reject_negative_len) {
      return Status::Error(SqlState::SUBSTRING_ERROR,
                           "negative substring length not allowed");
    }
    *out_start0 = 0;
    *out_end0 = 0;
    return Status::Ok();
  }

  const int64_t s = static_cast<int64_t>(start1);
  int64_t e_excl = 0;
  if (has_len) {
    e_excl = s + static_cast<int64_t>(len);
  } else {
    e_excl = total_units + 1;
  }

  const int64_t clamped_s = std::max<int64_t>(1, s);
  const int64_t clamped_e = std::min<int64_t>(total_units + 1, e_excl);
  if (clamped_s >= clamped_e) {
    *out_start0 = 0;
    *out_end0 = 0;
    return Status::Ok();
  }

  *out_start0 = static_cast<size_t>(clamped_s - 1);
  *out_end0 = static_cast<size_t>(clamped_e - 1);
  return Status::Ok();
}

template <bool IsSubstringSql>
Status EvalSubstrRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  // 2-arg POSIX regex overload: `substring(text, pattern)`.
  // Handled at batch level by `EvalSubstringVec` (which caches `CONSTANT`
  // `CompiledPosixRegex` lazily on the first all-non-NULL row), with this
  // per-row fallback retained for safety.
  if constexpr (IsSubstringSql) {
    if (arg_vecs.size() == 2 && arg_vecs[1].type().id == TypeId::TEXT) {
      auto compiled = text_utils::CompiledPosixRegex::Compile(
          arg_vecs[1].GetText(in_idx), /*case_insensitive=*/false);
      if (!compiled.ok()) {
        return compiled.status();
      }
      auto extracted =
          compiled.value().ExtractSubstring(arg_vecs[0].GetText(in_idx));
      if (!extracted.has_value()) {
        dst->SetNull(out_idx);
      } else {
        dst->SetText(out_idx, *extracted);
      }
      return Status::Ok();
    }
  }

  const int32_t start1 = arg_vecs[1].GetInt4(in_idx);
  const bool has_len = (arg_vecs.size() >= 3);
  const int32_t len = has_len ? arg_vecs[2].GetInt4(in_idx) : 0;

  if (arg_vecs[0].type().id == TypeId::BYTEA) {
    const std::string_view bytes = arg_vecs[0].GetBytea(in_idx);
    size_t s0 = 0;
    size_t e0 = 0;
    Status st = ComputePgSliceBounds(
        static_cast<int64_t>(bytes.size()), start1, has_len, len,
        /*reject_negative_len=*/IsSubstringSql, &s0, &e0);
    if (!st.ok()) {
      return st;
    }
    dst->SetBytea(out_idx, bytes.substr(s0, e0 - s0));
    return Status::Ok();
  }

  const std::string_view text = arg_vecs[0].GetText(in_idx);
  const std::vector<size_t> offsets = BuildUtf8Offsets(text);
  const int64_t cp_count = static_cast<int64_t>(offsets.size() - 1);

  size_t s0 = 0;
  size_t e0 = 0;
  Status st = ComputePgSliceBounds(
      cp_count, start1, has_len, len,
      /*reject_negative_len=*/IsSubstringSql, &s0, &e0);
  if (!st.ok()) {
    return st;
  }

  const size_t byte_start = offsets[s0];
  const size_t byte_end = offsets[e0];
  dst->SetText(out_idx, text.substr(byte_start, byte_end - byte_start));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 4. BTRIM / TRIM / LTRIM / RTRIM (UTF-8 Code-Point Aware)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindTrimFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 or 2 arguments, got " +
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

bool ContainsUtf8Char(const std::vector<std::string_view>& char_set,
                      std::string_view cp) noexcept {
  for (std::string_view c : char_set) {
    if (c == cp) {
      return true;
    }
  }
  return false;
}

template <bool TrimLeft, bool TrimRight>
Status EvalTrimRow(const BoundScalarFuncExpr& /*sf*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const std::string_view chars =
      (arg_vecs.size() >= 2) ? arg_vecs[1].GetText(in_idx) : " ";

  std::vector<std::string_view> char_set;
  for (size_t p = 0; p < chars.size();) {
    const size_t step = std::max<size_t>(1, text_utils::Utf8CharLen(chars, p));
    char_set.push_back(chars.substr(p, step));
    p += step;
  }

  const std::vector<size_t> offsets = BuildUtf8Offsets(src);
  size_t lo = 0;
  size_t hi = offsets.size() - 1;

  if constexpr (TrimLeft) {
    while (lo < hi) {
      const std::string_view cp =
          src.substr(offsets[lo], offsets[lo + 1] - offsets[lo]);
      if (!ContainsUtf8Char(char_set, cp)) {
        break;
      }
      ++lo;
    }
  }

  if constexpr (TrimRight) {
    while (hi > lo) {
      const std::string_view cp =
          src.substr(offsets[hi - 1], offsets[hi] - offsets[hi - 1]);
      if (!ContainsUtf8Char(char_set, cp)) {
        break;
      }
      --hi;
    }
  }

  dst->SetText(out_idx, src.substr(offsets[lo], offsets[hi] - offsets[lo]));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 5. REPLACE(str, from, to) & SPLIT_PART(str, delim, field)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindReplaceFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function replace expects 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(3);
  for (const auto& a : fc.args) {
    auto res = BindTextArg(fc.func_name, *a, ctx);
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalReplaceRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const std::string_view from = arg_vecs[1].GetText(in_idx);
  const std::string_view to = arg_vecs[2].GetText(in_idx);

  if (from.empty()) {
    dst->SetText(out_idx, src);
    return Status::Ok();
  }

  std::string out;
  out.reserve(src.size());
  size_t pos = 0;
  while (pos <= src.size()) {
    const size_t found = src.find(from, pos);
    if (found == std::string_view::npos) {
      out.append(src.substr(pos));
      break;
    }
    out.append(src.substr(pos, found - pos));
    out.append(to);
    if (out.size() > kMaxGeneratedTextBytes) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "replace result exceeds maximum string size");
    }
    pos = found + from.size();
  }

  dst->SetText(out_idx, out);
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> BindSplitPartFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function split_part expects 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto src_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!src_res.ok()) {
    return src_res.status();
  }
  auto delim_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!delim_res.ok()) {
    return delim_res.status();
  }
  auto field_res =
      BindIntArg(fc.func_name, *fc.args[2], ctx, LogicalType{TypeId::INT4});
  if (!field_res.ok()) {
    return field_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(src_res.value()));
  args.push_back(std::move(delim_res.value()));
  args.push_back(std::move(field_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalSplitPartRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const std::string_view delim = arg_vecs[1].GetText(in_idx);
  const int32_t field = arg_vecs[2].GetInt4(in_idx);

  if (field == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "field position must not be zero");
  }

  if (delim.empty()) {
    dst->SetText(out_idx, (field == 1 || field == -1) ? src : "");
    return Status::Ok();
  }

  std::vector<std::string_view> parts;
  size_t pos = 0;
  while (true) {
    const size_t found = src.find(delim, pos);
    if (found == std::string_view::npos) {
      parts.push_back(src.substr(pos));
      break;
    }
    parts.push_back(src.substr(pos, found - pos));
    pos = found + delim.size();
  }

  const int64_t count = static_cast<int64_t>(parts.size());
  const int64_t idx =
      (field > 0) ? (static_cast<int64_t>(field) - 1)
                  : (count + static_cast<int64_t>(field));

  if (idx < 0 || idx >= count) {
    dst->SetText(out_idx, "");
  } else {
    dst->SetText(out_idx, parts[static_cast<size_t>(idx)]);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 6. LEFT(str, n), RIGHT(str, n), LPAD / RPAD, REPEAT, REVERSE
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindTextIntFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto s_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!s_res.ok()) {
    return s_res.status();
  }
  auto n_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!n_res.ok()) {
    return n_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(s_res.value()));
  args.push_back(std::move(n_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

template <bool FromLeft>
Status EvalLeftRightRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const int64_t n = static_cast<int64_t>(arg_vecs[1].GetInt4(in_idx));
  const std::vector<size_t> offsets = BuildUtf8Offsets(src);
  const int64_t total = static_cast<int64_t>(offsets.size() - 1);

  int64_t take = (n >= 0) ? std::min(n, total) : std::max<int64_t>(0, total + n);
  if (take <= 0) {
    dst->SetText(out_idx, "");
    return Status::Ok();
  }

  if constexpr (FromLeft) {
    dst->SetText(out_idx, src.substr(0, offsets[static_cast<size_t>(take)]));
  } else {
    const size_t start_cp = static_cast<size_t>(total - take);
    dst->SetText(out_idx, src.substr(offsets[start_cp]));
  }
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> BindPadFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto s_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!s_res.ok()) {
    return s_res.status();
  }
  auto len_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!len_res.ok()) {
    return len_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(s_res.value()));
  args.push_back(std::move(len_res.value()));

  if (fc.args.size() == 3) {
    auto fill_res = BindTextArg(fc.func_name, *fc.args[2], ctx);
    if (!fill_res.ok()) {
      return fill_res.status();
    }
    args.push_back(std::move(fill_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

template <bool PadLeft>
Status EvalPadRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const int32_t target_len = arg_vecs[1].GetInt4(in_idx);
  const std::string_view fill =
      (arg_vecs.size() >= 3) ? arg_vecs[2].GetText(in_idx) : " ";

  if (target_len <= 0) {
    dst->SetText(out_idx, "");
    return Status::Ok();
  }

  const std::vector<size_t> src_off = BuildUtf8Offsets(src);
  const size_t src_cps = src_off.size() - 1;
  const size_t want_cps = static_cast<size_t>(target_len);

  if (src_cps >= want_cps) {
    dst->SetText(out_idx, src.substr(0, src_off[want_cps]));
    return Status::Ok();
  }

  if (fill.empty()) {
    dst->SetText(out_idx, src);
    return Status::Ok();
  }

  const std::vector<size_t> fill_off = BuildUtf8Offsets(fill);
  const size_t fill_cps = fill_off.size() - 1;
  const size_t need_cps = want_cps - src_cps;

  // Estimate worst-case byte length before allocating.
  const size_t full_repeats = need_cps / fill_cps;
  const size_t rem_cps = need_cps % fill_cps;
  if (full_repeats > kMaxGeneratedTextBytes / std::max<size_t>(1, fill.size())) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "padded string exceeds maximum allowed length");
  }
  const size_t pad_bytes = full_repeats * fill.size() + fill_off[rem_cps];
  if (src.size() + pad_bytes > kMaxGeneratedTextBytes) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "padded string exceeds maximum allowed length");
  }

  std::string out;
  out.reserve(src.size() + pad_bytes);

  auto append_pad = [&]() {
    for (size_t i = 0; i < full_repeats; ++i) {
      out.append(fill);
    }
    if (rem_cps > 0) {
      out.append(fill.substr(0, fill_off[rem_cps]));
    }
  };

  if constexpr (PadLeft) {
    append_pad();
    out.append(src);
  } else {
    out.append(src);
    append_pad();
  }

  dst->SetText(out_idx, out);
  return Status::Ok();
}

Status EvalRepeatRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const int32_t count = arg_vecs[1].GetInt4(in_idx);
  if (count <= 0 || src.empty()) {
    dst->SetText(out_idx, "");
    return Status::Ok();
  }

  const size_t n = static_cast<size_t>(count);
  if (n > kMaxGeneratedTextBytes / src.size()) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "repeat result exceeds maximum allowed length");
  }

  std::string out;
  out.reserve(src.size() * n);
  for (size_t i = 0; i < n; ++i) {
    out.append(src);
  }
  dst->SetText(out_idx, out);
  return Status::Ok();
}

Status EvalReverseRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const std::vector<size_t> offsets = BuildUtf8Offsets(src);
  std::string out;
  out.reserve(src.size());

  for (size_t i = offsets.size() - 1; i > 0; --i) {
    out.append(src.substr(offsets[i - 1], offsets[i] - offsets[i - 1]));
  }

  dst->SetText(out_idx, out);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. STRPOS(str, sub) & POSITION(sub IN str -> position(str, sub))
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindStrposFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto haystack_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!haystack_res.ok()) {
    return haystack_res.status();
  }
  auto needle_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!needle_res.ok()) {
    return needle_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(haystack_res.value()));
  args.push_back(std::move(needle_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, std::move(args));
}

Status EvalStrposRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Note: `libpg-query` lowers `POSITION(sub IN str)` to
  // `pg_catalog.position(str, sub)` — identical argument order to `strpos`.
  const std::string_view haystack = arg_vecs[0].GetText(in_idx);
  const std::string_view needle = arg_vecs[1].GetText(in_idx);
  if (needle.empty()) {
    dst->SetInt4(out_idx, 1);
    return Status::Ok();
  }

  const size_t byte_pos = haystack.find(needle);
  if (byte_pos == std::string_view::npos) {
    dst->SetInt4(out_idx, 0);
    return Status::Ok();
  }

  // Convert byte offset to 1-based UTF-8 code-point index.
  uint64_t cp_idx = 1;
  for (size_t i = 0; i < byte_pos; ++i) {
    if ((static_cast<unsigned char>(haystack[i]) & 0xC0u) != 0x80u) {
      ++cp_idx;
    }
  }

  dst->SetInt4(out_idx, static_cast<int32_t>(cp_idx));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 8. CONCAT(...) & CONCAT_WS(sep, ...)
// -----------------------------------------------------------------------------

template <bool WithSeparator>
Result<std::unique_ptr<BoundExpr>> BindConcatFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if constexpr (WithSeparator) {
    if (fc.args.empty()) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "function concat_ws expects at least 1 argument");
    }
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());

  for (size_t i = 0; i < fc.args.size(); ++i) {
    if (WithSeparator && i == 0) {
      auto sep_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
      if (!sep_res.ok()) {
        return sep_res.status();
      }
      args.push_back(std::move(sep_res.value()));
      continue;
    }

    auto arg_res = binder_detail::BindExpr(*fc.args[i], ctx);
    if (!arg_res.ok()) {
      return arg_res.status();
    }
    args.push_back(std::move(arg_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

template <bool WithSeparator>
Status EvalConcatRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* ctx) {
  std::string_view sep;
  size_t start_arg = 0;

  if constexpr (WithSeparator) {
    if (arg_vecs[0].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    sep = arg_vecs[0].GetText(in_idx);
    start_arg = 1;
  }

  std::string out;
  bool first = true;
  for (size_t i = start_arg; i < arg_vecs.size(); ++i) {
    if (arg_vecs[i].IsNull(in_idx)) {
      continue;
    }
    if constexpr (WithSeparator) {
      if (!first) {
        out.append(sep);
      }
      first = false;
    }
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    out.append(arg_vecs[i].GetValue(in_idx).ToPgText(tz));
  }

  dst->SetText(out_idx, out);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 9. REGEXP_REPLACE(str, pattern, replacement [, flags])
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindRegexpReplace(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 3 || fc.args.size() > 4) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function regexp_replace expects 3 or 4 arguments, got " +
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

// Batch evaluator for `substring(...)` that compiles `CONSTANT` regex patterns
// lazily once on the first all-non-NULL row (preserving NULL-before-compile PG
// semantics and `all_const -> SetConstant()` folding) while delegating
// positional overloads to `RunScalarRowLoop<&EvalSubstrRow<true>>`.
Status EvalSubstringVec(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const ExecContext* ctx) {
  if (!(arg_vecs.size() == 2 && arg_vecs[1].type().id == TypeId::TEXT)) {
    return RunScalarRowLoop<&EvalSubstrRow<true>>(sf, arg_vecs, all_const,
                                                  count, out, ctx);
  }

  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  if (all_const) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[1].IsNull(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }
    auto compiled = text_utils::CompiledPosixRegex::Compile(
        arg_vecs[1].GetText(0), /*case_insensitive=*/false);
    if (!compiled.ok()) {
      return compiled.status();
    }
    auto extracted = compiled.value().ExtractSubstring(arg_vecs[0].GetText(0));
    if (!extracted.has_value()) {
      out->SetConstant(Value::Null(out->type()));
    } else {
      out->SetConstant(Value::MakeText(std::string(*extracted)));
    }
    return Status::Ok();
  }

  out->Reset(count);
  const bool pat_const = (arg_vecs[1].vector_type() == VectorType::CONSTANT);
  text_utils::CompiledPosixRegex cached_re;

  for (size_t i = 0; i < count; ++i) {
    if (arg_vecs[0].IsNull(i) || arg_vecs[1].IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    if (pat_const) {
      if (!cached_re.valid()) {
        auto compiled = text_utils::CompiledPosixRegex::Compile(
            arg_vecs[1].GetText(0), /*case_insensitive=*/false);
        if (!compiled.ok()) {
          return compiled.status();
        }
        cached_re = std::move(compiled.value());
      }
      auto extracted = cached_re.ExtractSubstring(arg_vecs[0].GetText(i));
      if (!extracted.has_value()) {
        out->SetNull(i);
      } else {
        out->SetText(i, *extracted);
      }
    } else {
      auto compiled = text_utils::CompiledPosixRegex::Compile(
          arg_vecs[1].GetText(i), /*case_insensitive=*/false);
      if (!compiled.ok()) {
        return compiled.status();
      }
      auto extracted =
          compiled.value().ExtractSubstring(arg_vecs[0].GetText(i));
      if (!extracted.has_value()) {
        out->SetNull(i);
      } else {
        out->SetText(i, *extracted);
      }
    }
  }
  return Status::Ok();
}

// Parses PostgreSQL `regexp_replace` option flags (`'g'`, `'i'`, `'c'` with
// last-wins semantics for `'i'`/`'c'`). Invalid flags return SQLSTATE `22023`.
Status ParseRegexpReplaceFlags(std::string_view flags, bool* out_global,
                               bool* out_icase) {
  bool global = false;
  bool icase = false;
  for (char f : flags) {
    if (f == 'g') {
      global = true;
    } else if (f == 'i') {
      icase = true;
    } else if (f == 'c') {
      icase = false;
    } else {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid regular expression option: \"{}\"", f);
    }
  }
  *out_global = global;
  *out_icase = icase;
  return Status::Ok();
}

// Batch evaluator for `regexp_replace(src, pat, repl [, flags])` backed by
// Google `RE2`, compiling `CONSTANT` `(pat, flags)` lazily on the first
// all-non-NULL row so NULL rows never trigger premature `2201B` / `22023`.
Status EvalRegexpReplaceVec(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, bool all_const,
                            size_t count, Vector* out,
                            const ExecContext* /*ctx*/) {
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  auto row_has_null = [&](size_t idx) noexcept -> bool {
    for (const Vector& v : arg_vecs) {
      if (v.IsNull(idx)) {
        return true;
      }
    }
    return false;
  };

  if (all_const) {
    if (row_has_null(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }
    bool global = false;
    bool icase = false;
    const std::string_view flags =
        (arg_vecs.size() >= 4) ? arg_vecs[3].GetText(0) : std::string_view{};
    if (Status st = ParseRegexpReplaceFlags(flags, &global, &icase); !st.ok()) {
      return st;
    }
    auto compiled =
        text_utils::CompiledPosixRegex::Compile(arg_vecs[1].GetText(0), icase);
    if (!compiled.ok()) {
      return compiled.status();
    }
    out->SetConstant(Value::MakeText(compiled.value().Replace(
        arg_vecs[0].GetText(0), arg_vecs[2].GetText(0), global)));
    return Status::Ok();
  }

  out->Reset(count);
  const bool pat_and_flags_const =
      (arg_vecs[1].vector_type() == VectorType::CONSTANT) &&
      (arg_vecs.size() < 4 ||
       arg_vecs[3].vector_type() == VectorType::CONSTANT);

  bool cached_global = false;
  text_utils::CompiledPosixRegex cached_re;

  for (size_t i = 0; i < count; ++i) {
    if (row_has_null(i)) {
      out->SetNull(i);
      continue;
    }

    if (pat_and_flags_const) {
      if (!cached_re.valid()) {
        bool icase = false;
        const std::string_view flags =
            (arg_vecs.size() >= 4) ? arg_vecs[3].GetText(0)
                                   : std::string_view{};
        if (Status st = ParseRegexpReplaceFlags(flags, &cached_global, &icase);
            !st.ok()) {
          return st;
        }
        auto compiled = text_utils::CompiledPosixRegex::Compile(
            arg_vecs[1].GetText(0), icase);
        if (!compiled.ok()) {
          return compiled.status();
        }
        cached_re = std::move(compiled.value());
      }
      out->SetText(i, cached_re.Replace(arg_vecs[0].GetText(i),
                                        arg_vecs[2].GetText(i), cached_global));
    } else {
      bool global = false;
      bool icase = false;
      const std::string_view flags =
          (arg_vecs.size() >= 4) ? arg_vecs[3].GetText(i) : std::string_view{};
      if (Status st = ParseRegexpReplaceFlags(flags, &global, &icase);
          !st.ok()) {
        return st;
      }
      auto compiled = text_utils::CompiledPosixRegex::Compile(
          arg_vecs[1].GetText(i), icase);
      if (!compiled.ok()) {
        return compiled.status();
      }
      out->SetText(i, compiled.value().Replace(arg_vecs[0].GetText(i),
                                               arg_vecs[2].GetText(i), global));
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 10. BYTEA Functions: GET_BYTE, SET_BYTE, ENCODE, DECODE
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindGetByte(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function get_byte expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto data_res = BindByteaArg(fc.func_name, *fc.args[0], ctx);
  if (!data_res.ok()) {
    return data_res.status();
  }
  auto off_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!off_res.ok()) {
    return off_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(data_res.value()));
  args.push_back(std::move(off_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, std::move(args));
}

Status EvalGetByteRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view bytes = arg_vecs[0].GetBytea(in_idx);
  const int32_t off = arg_vecs[1].GetInt4(in_idx);
  if (off < 0 || static_cast<size_t>(off) >= bytes.size()) {
    return Status::Errorf(SqlState::ARRAY_SUBSCRIPT_ERROR,
                          "index {} out of valid range, 0..{}", off,
                          static_cast<int64_t>(bytes.size()) - 1);
  }

  dst->SetInt4(out_idx,
               static_cast<int32_t>(static_cast<unsigned char>(bytes[off])));
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> BindSetByte(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function set_byte expects 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto data_res = BindByteaArg(fc.func_name, *fc.args[0], ctx);
  if (!data_res.ok()) {
    return data_res.status();
  }
  auto off_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!off_res.ok()) {
    return off_res.status();
  }
  auto val_res =
      BindIntArg(fc.func_name, *fc.args[2], ctx, LogicalType{TypeId::INT4});
  if (!val_res.ok()) {
    return val_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(data_res.value()));
  args.push_back(std::move(off_res.value()));
  args.push_back(std::move(val_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::BYTEA}, std::move(args));
}

Status EvalSetByteRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  std::string bytes(arg_vecs[0].GetBytea(in_idx));
  const int32_t off = arg_vecs[1].GetInt4(in_idx);
  const int32_t val = arg_vecs[2].GetInt4(in_idx);

  if (off < 0 || static_cast<size_t>(off) >= bytes.size()) {
    return Status::Errorf(SqlState::ARRAY_SUBSCRIPT_ERROR,
                          "index {} out of valid range, 0..{}", off,
                          static_cast<int64_t>(bytes.size()) - 1);
  }

  bytes[static_cast<size_t>(off)] = static_cast<char>(val & 0xFF);
  dst->SetBytea(out_idx, bytes);
  return Status::Ok();
}

std::string EncodeHex(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (unsigned char b : bytes) {
    out.push_back(kHex[(b >> 4) & 0x0F]);
    out.push_back(kHex[b & 0x0F]);
  }
  return out;
}

Result<std::string> DecodeHex(std::string_view text) {
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };

  std::string out;
  out.reserve(text.size() / 2);
  int hi = -1;
  for (char c : text) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      continue;
    }
    const int nibble = hex_val(c);
    if (nibble < 0) {
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "invalid hexadecimal digit: \"{}\"", c);
    }
    if (hi < 0) {
      hi = nibble;
    } else {
      out.push_back(static_cast<char>((hi << 4) | nibble));
      hi = -1;
    }
  }
  if (hi >= 0) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid hexadecimal data: odd number of digits");
  }
  return out;
}

std::string EncodeBase64(std::string_view bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2) / 3) * 4 + bytes.size() / 57);

  size_t line_len = 0;
  auto emit = [&](char c) {
    if (line_len == 76) {
      out.push_back('\n');
      line_len = 0;
    }
    out.push_back(c);
    ++line_len;
  };

  size_t i = 0;
  while (i + 3 <= bytes.size()) {
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8) |
        static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 2]));
    emit(kAlphabet[(v >> 18) & 0x3F]);
    emit(kAlphabet[(v >> 12) & 0x3F]);
    emit(kAlphabet[(v >> 6) & 0x3F]);
    emit(kAlphabet[v & 0x3F]);
    i += 3;
  }

  const size_t rem = bytes.size() - i;
  if (rem == 1) {
    const uint32_t v =
        static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16;
    emit(kAlphabet[(v >> 18) & 0x3F]);
    emit(kAlphabet[(v >> 12) & 0x3F]);
    emit('=');
    emit('=');
  } else if (rem == 2) {
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8);
    emit(kAlphabet[(v >> 18) & 0x3F]);
    emit(kAlphabet[(v >> 12) & 0x3F]);
    emit(kAlphabet[(v >> 6) & 0x3F]);
    emit('=');
  }

  return out;
}

Result<std::string> DecodeBase64(std::string_view text) {
  auto b64_val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };

  std::string cleaned;
  cleaned.reserve(text.size());
  for (char c : text) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      continue;
    }
    cleaned.push_back(c);
  }

  if ((cleaned.size() % 4) != 0) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid base64 end sequence");
  }

  std::string out;
  out.reserve((cleaned.size() / 4) * 3);

  for (size_t i = 0; i < cleaned.size(); i += 4) {
    const char c0 = cleaned[i];
    const char c1 = cleaned[i + 1];
    const char c2 = cleaned[i + 2];
    const char c3 = cleaned[i + 3];

    const int v0 = b64_val(static_cast<unsigned char>(c0));
    const int v1 = b64_val(static_cast<unsigned char>(c1));
    if (v0 < 0 || v1 < 0) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid symbol in base64 input");
    }

    const bool pad2 = (c2 == '=');
    const bool pad3 = (c3 == '=');
    if ((pad2 && !pad3) || ((pad2 || pad3) && (i + 4 != cleaned.size()))) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid base64 padding");
    }

    const int v2 = pad2 ? 0 : b64_val(static_cast<unsigned char>(c2));
    const int v3 = pad3 ? 0 : b64_val(static_cast<unsigned char>(c3));
    if (v2 < 0 || v3 < 0) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid symbol in base64 input");
    }

    const uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                            (static_cast<uint32_t>(v1) << 12) |
                            (static_cast<uint32_t>(v2) << 6) |
                            static_cast<uint32_t>(v3);
    out.push_back(static_cast<char>((triple >> 16) & 0xFF));
    if (!pad2) {
      out.push_back(static_cast<char>((triple >> 8) & 0xFF));
    }
    if (!pad3) {
      out.push_back(static_cast<char>(triple & 0xFF));
    }
  }

  return out;
}

std::string EncodeEscape(std::string_view bytes) {
  std::string out;
  out.reserve(bytes.size());
  for (unsigned char b : bytes) {
    if (b == '\\') {
      out.append("\\\\");
    } else if (b < 0x20 || b >= 0x7F) {
      out.push_back('\\');
      out.push_back(static_cast<char>('0' + ((b >> 6) & 0x07)));
      out.push_back(static_cast<char>('0' + ((b >> 3) & 0x07)));
      out.push_back(static_cast<char>('0' + (b & 0x07)));
    } else {
      out.push_back(static_cast<char>(b));
    }
  }
  return out;
}

Result<std::string> DecodeEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (size_t i = 0; i < text.size();) {
    if (text[i] != '\\') {
      out.push_back(text[i++]);
      continue;
    }
    if (i + 1 >= text.size()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type bytea");
    }
    if (text[i + 1] == '\\') {
      out.push_back('\\');
      i += 2;
      continue;
    }
    if (i + 3 < text.size() && text[i + 1] >= '0' && text[i + 1] <= '3' &&
        text[i + 2] >= '0' && text[i + 2] <= '7' && text[i + 3] >= '0' &&
        text[i + 3] <= '7') {
      const unsigned val =
          static_cast<unsigned>(text[i + 1] - '0') * 64U +
          static_cast<unsigned>(text[i + 2] - '0') * 8U +
          static_cast<unsigned>(text[i + 3] - '0');
      out.push_back(static_cast<char>(val));
      i += 4;
      continue;
    }
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type bytea");
  }
  return out;
}

std::string NormalizeFormatName(std::string_view fmt) {
  std::string out;
  out.reserve(fmt.size());
  for (char c : fmt) {
    out.push_back(text_utils::ToLowerAscii(c));
  }
  return out;
}

Result<std::unique_ptr<BoundExpr>> BindEncodeFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function encode expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto data_res = BindByteaArg(fc.func_name, *fc.args[0], ctx);
  if (!data_res.ok()) {
    return data_res.status();
  }
  auto fmt_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(data_res.value()));
  args.push_back(std::move(fmt_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalEncodeRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view bytes = arg_vecs[0].GetBytea(in_idx);
  const std::string fmt = NormalizeFormatName(arg_vecs[1].GetText(in_idx));

  if (fmt == "hex") {
    dst->SetText(out_idx, EncodeHex(bytes));
  } else if (fmt == "base64") {
    dst->SetText(out_idx, EncodeBase64(bytes));
  } else if (fmt == "escape") {
    dst->SetText(out_idx, EncodeEscape(bytes));
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unrecognized encoding: \"{}\"", fmt);
  }
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> BindDecodeFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function decode expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto text_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!text_res.ok()) {
    return text_res.status();
  }
  auto fmt_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(text_res.value()));
  args.push_back(std::move(fmt_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::BYTEA}, std::move(args));
}

Status EvalDecodeRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view text = arg_vecs[0].GetText(in_idx);
  const std::string fmt = NormalizeFormatName(arg_vecs[1].GetText(in_idx));

  if (fmt == "hex") {
    auto res = DecodeHex(text);
    if (!res.ok()) return res.status();
    dst->SetBytea(out_idx, res.value());
  } else if (fmt == "base64") {
    auto res = DecodeBase64(text);
    if (!res.ok()) return res.status();
    dst->SetBytea(out_idx, res.value());
  } else if (fmt == "escape") {
    auto res = DecodeEscape(text);
    if (!res.ok()) return res.status();
    dst->SetBytea(out_idx, res.value());
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unrecognized encoding: \"{}\"", fmt);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 11. GEN_RANDOM_UUID() -> UUID (RFC 4122 Version 4, VOLATILE)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindGenRandomUuid(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function gen_random_uuid expects 0 arguments, got " +
            std::to_string(fc.args.size()));
  }
  return MakeScalarFunc(self, LogicalType{TypeId::UUID}, {});
}

void FillCryptoRandomBytes(uint8_t* dst, size_t len) {
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
  arc4random_buf(dst, len);
#else
  std::ifstream urandom("/dev/urandom", std::ios::binary);
  if (urandom.read(reinterpret_cast<char*>(dst),
                   static_cast<std::streamsize>(len))) {
    return;
  }
  thread_local std::mt19937_64 rng(std::random_device{}());
  for (size_t i = 0; i < len; ++i) {
    dst[i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
#endif
}

Status EvalGenRandomUuidRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  PgUuid uuid{};
  FillCryptoRandomBytes(uuid.bytes.data(), uuid.bytes.size());

  // Set RFC 4122 version 4 (bits 4..7 of byte 6 = 0b0100) and RFC 4122
  // variant 1 (bits 6..7 of byte 8 = 0b10).
  uuid.bytes[6] = static_cast<uint8_t>((uuid.bytes[6] & 0x0Fu) | 0x40u);
  uuid.bytes[8] = static_cast<uint8_t>((uuid.bytes[8] & 0x3Fu) | 0x80u);

  dst->SetUuid(out_idx, uuid);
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
      .is_strict = true,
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
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "initcap",
      .explain_name = "initcap",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryTextFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalInitcapRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "length",
      .explain_name = "LENGTH",
      .aliases = {"char_length", "character_length"},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindLengthOrOctetLength<false>,
      .eval = &RunScalarRowLoop<&EvalLengthRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "octet_length",
      .explain_name = "octet_length",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindLengthOrOctetLength<true>,
      .eval = &RunScalarRowLoop<&EvalOctetLengthRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "substr",
      .explain_name = "substr",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindSubstrFunc<false>,
      .eval = &RunScalarRowLoop<&EvalSubstrRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "substring",
      .explain_name = "substring",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindSubstrFunc<true>,
      .eval = &EvalSubstringVec,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "btrim",
      .explain_name = "btrim",
      .aliases = {"trim"},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTrimFunc,
      .eval = &RunScalarRowLoop<&EvalTrimRow<true, true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "ltrim",
      .explain_name = "ltrim",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTrimFunc,
      .eval = &RunScalarRowLoop<&EvalTrimRow<true, false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rtrim",
      .explain_name = "rtrim",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTrimFunc,
      .eval = &RunScalarRowLoop<&EvalTrimRow<false, true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "replace",
      .explain_name = "replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindReplaceFunc,
      .eval = &RunScalarRowLoop<&EvalReplaceRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "split_part",
      .explain_name = "split_part",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindSplitPartFunc,
      .eval = &RunScalarRowLoop<&EvalSplitPartRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "left",
      .explain_name = "left",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTextIntFunc,
      .eval = &RunScalarRowLoop<&EvalLeftRightRow<true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "right",
      .explain_name = "right",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTextIntFunc,
      .eval = &RunScalarRowLoop<&EvalLeftRightRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "lpad",
      .explain_name = "lpad",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindPadFunc,
      .eval = &RunScalarRowLoop<&EvalPadRow<true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rpad",
      .explain_name = "rpad",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindPadFunc,
      .eval = &RunScalarRowLoop<&EvalPadRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "repeat",
      .explain_name = "repeat",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTextIntFunc,
      .eval = &RunScalarRowLoop<&EvalRepeatRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "reverse",
      .explain_name = "reverse",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryTextFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalReverseRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "strpos",
      .explain_name = "strpos",
      .aliases = {"position"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindStrposFunc,
      .eval = &RunScalarRowLoop<&EvalStrposRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "concat",
      .explain_name = "concat",
      .aliases = {},
      .min_args = 0,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindConcatFunc<false>,
      .eval = &RunScalarRowLoop<&EvalConcatRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "concat_ws",
      .explain_name = "concat_ws",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindConcatFunc<true>,
      .eval = &RunScalarRowLoop<&EvalConcatRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "regexp_replace",
      .explain_name = "regexp_replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindRegexpReplace,
      .eval = &EvalRegexpReplaceVec,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "get_byte",
      .explain_name = "get_byte",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindGetByte,
      .eval = &RunScalarRowLoop<&EvalGetByteRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "set_byte",
      .explain_name = "set_byte",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindSetByte,
      .eval = &RunScalarRowLoop<&EvalSetByteRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "encode",
      .explain_name = "encode",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindEncodeFunc,
      .eval = &RunScalarRowLoop<&EvalEncodeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "decode",
      .explain_name = "decode",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindDecodeFunc,
      .eval = &RunScalarRowLoop<&EvalDecodeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "gen_random_uuid",
      .explain_name = "gen_random_uuid",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindGenRandomUuid,
      .eval = &RunScalarRowLoop<&EvalGenRandomUuidRow>,
  });
}

}  // namespace rocksql::function_detail
