// =============================================================================
// execution/functions/string_kernels.cpp — Built-In String & Bytea Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/text_utils.hpp"
#include "common/value.hpp"
#include "execution/functions/function_eval_helpers.hpp"
#include "function/function_registry.hpp"

namespace rocksql::exec_function_detail {
namespace {

using function_detail::RunScalarRowLoop;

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

void AttachStringKernels(FunctionRegistry& registry) {
  registry.AttachScalarKernel("lower",
                              &RunScalarRowLoop<&EvalTextCaseFoldRow<true>>);
  registry.AttachScalarKernel("upper",
                              &RunScalarRowLoop<&EvalTextCaseFoldRow<false>>);
  registry.AttachScalarKernel("initcap", &RunScalarRowLoop<&EvalInitcapRow>);
  registry.AttachScalarKernel("length", &RunScalarRowLoop<&EvalLengthRow>);
  registry.AttachScalarKernel("octet_length",
                              &RunScalarRowLoop<&EvalOctetLengthRow>);
  registry.AttachScalarKernel("substr",
                              &RunScalarRowLoop<&EvalSubstrRow<false>>);
  registry.AttachScalarKernel("substring", &EvalSubstringVec);
  registry.AttachScalarKernel("btrim",
                              &RunScalarRowLoop<&EvalTrimRow<true, true>>);
  registry.AttachScalarKernel("ltrim",
                              &RunScalarRowLoop<&EvalTrimRow<true, false>>);
  registry.AttachScalarKernel("rtrim",
                              &RunScalarRowLoop<&EvalTrimRow<false, true>>);
  registry.AttachScalarKernel("replace", &RunScalarRowLoop<&EvalReplaceRow>);
  registry.AttachScalarKernel("split_part",
                              &RunScalarRowLoop<&EvalSplitPartRow>);
  registry.AttachScalarKernel("left",
                              &RunScalarRowLoop<&EvalLeftRightRow<true>>);
  registry.AttachScalarKernel("right",
                              &RunScalarRowLoop<&EvalLeftRightRow<false>>);
  registry.AttachScalarKernel("lpad", &RunScalarRowLoop<&EvalPadRow<true>>);
  registry.AttachScalarKernel("rpad", &RunScalarRowLoop<&EvalPadRow<false>>);
  registry.AttachScalarKernel("repeat", &RunScalarRowLoop<&EvalRepeatRow>);
  registry.AttachScalarKernel("reverse", &RunScalarRowLoop<&EvalReverseRow>);
  registry.AttachScalarKernel("strpos", &RunScalarRowLoop<&EvalStrposRow>);
  registry.AttachScalarKernel("concat",
                              &RunScalarRowLoop<&EvalConcatRow<false>>);
  registry.AttachScalarKernel("concat_ws",
                              &RunScalarRowLoop<&EvalConcatRow<true>>);
  registry.AttachScalarKernel("regexp_replace", &EvalRegexpReplaceVec);
  registry.AttachScalarKernel("get_byte", &RunScalarRowLoop<&EvalGetByteRow>);
  registry.AttachScalarKernel("set_byte", &RunScalarRowLoop<&EvalSetByteRow>);
  registry.AttachScalarKernel("encode", &RunScalarRowLoop<&EvalEncodeRow>);
  registry.AttachScalarKernel("decode", &RunScalarRowLoop<&EvalDecodeRow>);
  registry.AttachScalarKernel("gen_random_uuid",
                              &RunScalarRowLoop<&EvalGenRandomUuidRow>);
}

}  // namespace rocksql::exec_function_detail
