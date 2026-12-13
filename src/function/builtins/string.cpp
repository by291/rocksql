// =============================================================================
// function/builtins/string.cpp — Built-In UTF-8 Text Scalar Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL text scalar functions:
//   - Case folding: `lower`, `upper`, `initcap`
//   - Length & slicing: `length`/`char_length`/`character_length`,
//     `octet_length`, `substr`, `substring`, `left`, `right`
//   - Trimming, padding & rewriting: `btrim`/`trim`, `ltrim`, `rtrim`,
//     `replace`, `split_part`, `lpad`, `rpad`, `repeat`, `reverse`,
//     `quote_ident`
//   - Search & concatenation: `strpos`/`position`, `concat`, `concat_ws`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();
constexpr size_t kMaxGeneratedTextBytes = 64ULL * 1024ULL * 1024ULL;

// -----------------------------------------------------------------------------
// Shared UTF-8 & Argument Resolution Helpers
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

Result<BoundArgAction> CheckTextOrByteaArg(std::string_view func_name,
                                           const BoundArgInfo& arg,
                                           bool allow_bytea) {
  if (arg.type.id == TypeId::TEXT || arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(LogicalType{TypeId::TEXT});
  }
  if (allow_bytea && arg.type.id == TypeId::BYTEA) {
    return BoundArgAction::Keep();
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

// -----------------------------------------------------------------------------
// 1. LOWER(text), UPPER(text), INITCAP(text)
// -----------------------------------------------------------------------------

template <bool ToLower>
Status EvalTextCaseFoldRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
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

Status EvalInitcapRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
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
Result<FunctionBindResult> ResolveLengthOrOctetLength(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const bool allow_bytea =
      ByteaAllowedForAllAliases || (input.func_name == "length");
  auto act_res =
      CheckTextOrByteaArg(input.func_name, input.args[0], allow_bytea);
  if (!act_res.ok()) {
    return act_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT4},
      .arg_actions = {std::move(act_res.value())},
  };
}

Status EvalLengthRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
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

Status EvalOctetLengthRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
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
LogicalType HintSubstrArgs(size_t arg_idx, size_t total_args,
                           const std::vector<BoundArgInfo>& bound_so_far,
                           const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0) {
    return LogicalType{TypeId::TEXT};
  }
  if constexpr (AllowRegexOverload) {
    if (arg_idx == 1 && total_args == 2 && !bound_so_far.empty() &&
        bound_so_far[0].type.id != TypeId::BYTEA) {
      return LogicalType{TypeId::INVALID};
    }
  }
  return LogicalType{TypeId::INT4};
}

template <bool AllowRegexOverload>
Result<FunctionBindResult> ResolveSubstrFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 or 3 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto src_res =
      CheckTextOrByteaArg(input.func_name, input.args[0], /*allow_bytea=*/true);
  if (!src_res.ok()) {
    return src_res.status();
  }
  const LogicalType ret_type = (input.args[0].type.id == TypeId::BYTEA)
                                   ? LogicalType{TypeId::BYTEA}
                                   : LogicalType{TypeId::TEXT};

  // Disambiguate 2-arg `substring(text, pattern_text)` (generated by SQL
  // `SUBSTRING(s FROM 'regex')`) from positional `substring(text, start_int)`.
  if constexpr (AllowRegexOverload) {
    if (input.args.size() == 2 && ret_type.id == TypeId::TEXT) {
      const TypeId s_id = input.args[1].type.id;
      if (s_id == TypeId::TEXT || s_id == TypeId::SQL_NULL) {
        return FunctionBindResult{
            .return_type = LogicalType{TypeId::TEXT},
            .arg_actions = {std::move(src_res.value()),
                            BoundArgAction::Cast(LogicalType{TypeId::TEXT})},
        };
      }
      if (s_id == TypeId::INT4 || s_id == TypeId::INT8) {
        return FunctionBindResult{
            .return_type = LogicalType{TypeId::TEXT},
            .arg_actions = {std::move(src_res.value()),
                            BoundArgAction::Cast(LogicalType{TypeId::INT4})},
        };
      }
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function substring(text, {}) does not exist",
                            input.args[1].type.Name());
    }
  }

  auto start_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!start_res.ok()) {
    return start_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(src_res.value()));
  actions.push_back(std::move(start_res.value()));

  if (input.args.size() == 3) {
    auto len_res =
        CheckIntArg(input.func_name, input.args[2], LogicalType{TypeId::INT4});
    if (!len_res.ok()) {
      return len_res.status();
    }
    actions.push_back(std::move(len_res.value()));
  }

  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = std::move(actions),
  };
}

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
  const int64_t e_excl =
      has_len ? (s + static_cast<int64_t>(len)) : (total_units + 1);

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
Status EvalSubstrRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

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
  Status st =
      ComputePgSliceBounds(cp_count, start1, has_len, len,
                           /*reject_negative_len=*/IsSubstringSql, &s0, &e0);
  if (!st.ok()) {
    return st;
  }

  dst->SetText(out_idx, text.substr(offsets[s0], offsets[e0] - offsets[s0]));
  return Status::Ok();
}

Status EvalSubstringVec(const LogicalType& return_type,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const FunctionContext* ctx) {
  if (arg_vecs.size() != 2 || arg_vecs[1].type().id != TypeId::TEXT) {
    return RunScalarRowLoop<&EvalSubstrRow<true>>(return_type, arg_vecs,
                                                  all_const, count, out, ctx);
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

// -----------------------------------------------------------------------------
// 4. BTRIM / TRIM / LTRIM / RTRIM (UTF-8 Code-Point Aware)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveTrimFunc(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 or 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    auto res = CheckTextArg(input.func_name, arg);
    if (!res.ok()) {
      return res.status();
    }
    actions.push_back(std::move(res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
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
Status EvalTrimRow(const LogicalType& /*return_type*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx,
                   const FunctionContext* /*ctx*/) {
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

Result<FunctionBindResult> ResolveReplaceFunc(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function replace expects 3 arguments, got {}",
                          input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(3);
  for (const BoundArgInfo& arg : input.args) {
    auto res = CheckTextArg(input.func_name, arg);
    if (!res.ok()) {
      return res.status();
    }
    actions.push_back(std::move(res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Status EvalReplaceRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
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

LogicalType HintSplitPartArgs(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& /*bound*/,
                              const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 2) ? LogicalType{TypeId::INT4} : LogicalType{TypeId::TEXT};
}

Result<FunctionBindResult> ResolveSplitPartFunc(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function split_part expects 3 arguments, got {}",
                          input.args.size());
  }

  auto src_res = CheckTextArg(input.func_name, input.args[0]);
  if (!src_res.ok()) {
    return src_res.status();
  }
  auto delim_res = CheckTextArg(input.func_name, input.args[1]);
  if (!delim_res.ok()) {
    return delim_res.status();
  }
  auto field_res =
      CheckIntArg(input.func_name, input.args[2], LogicalType{TypeId::INT4});
  if (!field_res.ok()) {
    return field_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {std::move(src_res.value()), std::move(delim_res.value()),
                      std::move(field_res.value())},
  };
}

Status EvalSplitPartRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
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
  const int64_t idx = (field > 0) ? (static_cast<int64_t>(field) - 1)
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

LogicalType HintTextIntTextArgs(size_t arg_idx, size_t /*total_args*/,
                                const std::vector<BoundArgInfo>& /*bound*/,
                                const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 1) ? LogicalType{TypeId::INT4} : LogicalType{TypeId::TEXT};
}

Result<FunctionBindResult> ResolveTextIntFunc(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto s_res = CheckTextArg(input.func_name, input.args[0]);
  if (!s_res.ok()) {
    return s_res.status();
  }
  auto n_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!n_res.ok()) {
    return n_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {std::move(s_res.value()), std::move(n_res.value())},
  };
}

Result<FunctionBindResult> ResolvePadFunc(const ScalarFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 or 3 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto s_res = CheckTextArg(input.func_name, input.args[0]);
  if (!s_res.ok()) {
    return s_res.status();
  }
  auto len_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!len_res.ok()) {
    return len_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(s_res.value()));
  actions.push_back(std::move(len_res.value()));

  if (input.args.size() == 3) {
    auto fill_res = CheckTextArg(input.func_name, input.args[2]);
    if (!fill_res.ok()) {
      return fill_res.status();
    }
    actions.push_back(std::move(fill_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

template <bool FromLeft>
Status EvalLeftRightRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view src = arg_vecs[0].GetText(in_idx);
  const int64_t n = static_cast<int64_t>(arg_vecs[1].GetInt4(in_idx));
  const std::vector<size_t> offsets = BuildUtf8Offsets(src);
  const int64_t total = static_cast<int64_t>(offsets.size() - 1);

  const int64_t take =
      (n >= 0) ? std::min(n, total) : std::max<int64_t>(0, total + n);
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

template <bool PadLeft>
Status EvalPadRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* /*ctx*/) {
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

  const size_t full_repeats = need_cps / fill_cps;
  const size_t rem_cps = need_cps % fill_cps;
  if (full_repeats >
      kMaxGeneratedTextBytes / std::max<size_t>(1, fill.size())) {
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

Status EvalRepeatRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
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

Status EvalReverseRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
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

Result<FunctionBindResult> ResolveStrposFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto haystack_res = CheckTextArg(input.func_name, input.args[0]);
  if (!haystack_res.ok()) {
    return haystack_res.status();
  }
  auto needle_res = CheckTextArg(input.func_name, input.args[1]);
  if (!needle_res.ok()) {
    return needle_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT4},
      .arg_actions = {std::move(haystack_res.value()),
                      std::move(needle_res.value())},
  };
}

Status EvalStrposRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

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

LogicalType HintConcatWsArg0(size_t arg_idx, size_t /*total_args*/,
                             const std::vector<BoundArgInfo>& /*bound*/,
                             const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::TEXT}
                        : LogicalType{TypeId::INVALID};
}

template <bool WithSeparator>
Result<FunctionBindResult> ResolveConcatFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  std::vector<BoundArgAction> actions;
  if constexpr (WithSeparator) {
    if (input.args.empty()) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "function concat_ws expects at least 1 argument");
    }
    auto sep_res = CheckTextArg(input.func_name, input.args[0]);
    if (!sep_res.ok()) {
      return sep_res.status();
    }
    actions.assign(input.args.size(), BoundArgAction::Keep());
    actions[0] = std::move(sep_res.value());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

template <bool WithSeparator>
Status EvalConcatRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const FunctionContext* ctx) {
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
  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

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
    out.append(arg_vecs[i].GetValue(in_idx).ToPgText(tz));
  }

  dst->SetText(out_idx, out);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 13. QUOTE_IDENT(text)
// -----------------------------------------------------------------------------

Status EvalQuoteIdentRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view sv = arg_vecs[0].GetText(in_idx);
  bool needs_quote = sv.empty();
  if (!needs_quote) {
    const unsigned char first = static_cast<unsigned char>(sv[0]);
    const bool valid_first = (first >= 'a' && first <= 'z') || first == '_';
    if (!valid_first) {
      needs_quote = true;
    }
    for (size_t i = 1; !needs_quote && i < sv.size(); ++i) {
      const unsigned char ch = static_cast<unsigned char>(sv[i]);
      const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                      ch == '_' || ch == '$';
      if (!ok) {
        needs_quote = true;
      }
    }
  }

  if (!needs_quote) {
    dst->SetText(out_idx, sv);
    return Status::Ok();
  }

  std::string out;
  out.reserve(sv.size() + 2);
  out.push_back('"');
  for (char ch : sv) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  out.push_back('"');
  dst->SetText(out_idx, out);
  return Status::Ok();
}

}  // namespace

void RegisterStringBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "lower",
      .explain_name = "LOWER",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnaryText<TypeId::TEXT>,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnaryText<TypeId::TEXT>,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnaryText<TypeId::TEXT>,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveLengthOrOctetLength<false>,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveLengthOrOctetLength<true>,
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
      .arg_hint = &HintSubstrArgs<false>,
      .resolve = &ResolveSubstrFunc<false>,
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
      .arg_hint = &HintSubstrArgs<true>,
      .resolve = &ResolveSubstrFunc<true>,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveTrimFunc,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveTrimFunc,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveTrimFunc,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveReplaceFunc,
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
      .arg_hint = &HintSplitPartArgs,
      .resolve = &ResolveSplitPartFunc,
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
      .arg_hint = &HintTextIntTextArgs,
      .resolve = &ResolveTextIntFunc,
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
      .arg_hint = &HintTextIntTextArgs,
      .resolve = &ResolveTextIntFunc,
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
      .arg_hint = &HintTextIntTextArgs,
      .resolve = &ResolvePadFunc,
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
      .arg_hint = &HintTextIntTextArgs,
      .resolve = &ResolvePadFunc,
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
      .arg_hint = &HintTextIntTextArgs,
      .resolve = &ResolveTextIntFunc,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnaryText<TypeId::TEXT>,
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
      .arg_hint = &HintAllText,
      .resolve = &ResolveStrposFunc,
      .eval = &RunScalarRowLoop<&EvalStrposRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "concat",
      .explain_name = "concat",
      .aliases = {},
      .min_args = 0,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveConcatFunc<false>,
      .eval = &RunScalarRowLoop<&EvalConcatRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "concat_ws",
      .explain_name = "concat_ws",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintConcatWsArg0,
      .resolve = &ResolveConcatFunc<true>,
      .eval = &RunScalarRowLoop<&EvalConcatRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "quote_ident",
      .explain_name = "quote_ident",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnaryText<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalQuoteIdentRow>,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
