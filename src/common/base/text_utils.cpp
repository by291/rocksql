// =============================================================================
// common/base/text_utils.cpp — Stateless UTF-8, Pattern & PostgreSQL Array Utilities
// =============================================================================
//
// Implements the stateless text, SQL `LIKE`/`ILIKE`, POSIX ERE regex, and
// PostgreSQL text-array codecs declared in `common/base/text_utils.hpp`.
// =============================================================================

#include "common/base/text_utils.hpp"

#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <absl/strings/string_view.h>
#include <re2/re2.h>

namespace rocksql::text_utils {
namespace {

// Compares two single UTF-8 characters for `LIKE`/`ILIKE` equality (applying
// ASCII case folding when `case_insensitive` is enabled).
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

// Strips leading and trailing ASCII whitespace around PostgreSQL array text
// tokens and outer brace pairs.
constexpr std::string_view TrimArrayWhitespace(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\n' || sv.front() == '\r')) {
    sv.remove_prefix(1);
  }

  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\n' || sv.back() == '\r')) {
    sv.remove_suffix(1);
  }

  return sv;
}

// Returns true iff `token` is a case-insensitive ASCII `"null"` literal.
constexpr bool IsAsciiNullKeyword(std::string_view token) noexcept {
  return token.size() == 4 && ToLowerAscii(token[0]) == 'n' &&
         ToLowerAscii(token[1]) == 'u' && ToLowerAscii(token[2]) == 'l' &&
         ToLowerAscii(token[3]) == 'l';
}

}  // namespace

// -----------------------------------------------------------------------------
// UTF-8 Code-Point Helpers
// -----------------------------------------------------------------------------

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

  // Malformed or truncated multi-byte sequence: advance safely by 1 byte.
  return 1;
}

// -----------------------------------------------------------------------------
// SQL Pattern & Regular Expression Matching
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

  // Trailing '%' wildcards match the empty suffix at end-of-text.
  while (pi < pattern.size() && pattern[pi] == '%') {
    ++pi;
  }
  return pi == pattern.size();
}

namespace {

// Returns true iff `sv` ends with a truncated 1..3-byte prefix of a valid
// 2/3/4-byte UTF-8 sequence that could merge with a following continuation
// byte (`0x80..0xBF`) in stored text.
bool HasIncompleteTrailingUtf8(std::string_view sv) noexcept {
  if (sv.empty()) {
    return false;
  }

  // Walk backwards across up to 3 trailing continuation bytes (`10xxxxxx`).
  size_t cont = 0;
  while (cont < 3 && cont < sv.size()) {
    const unsigned char b =
        static_cast<unsigned char>(sv[sv.size() - 1 - cont]);
    if ((b & 0xC0u) == 0x80u) {
      ++cont;
    } else {
      break;
    }
  }

  if (cont == sv.size()) {
    // Only bare continuation bytes remain — not a valid UTF-8 lead prefix.
    return false;
  }

  const unsigned char lead =
      static_cast<unsigned char>(sv[sv.size() - 1 - cont]);
  size_t expected_len = 1;
  if ((lead & 0xE0u) == 0xC0u) {
    expected_len = 2;
  } else if ((lead & 0xF0u) == 0xE0u) {
    expected_len = 3;
  } else if ((lead & 0xF8u) == 0xF0u) {
    expected_len = 4;
  } else {
    return false;
  }

  return (1u + cont) < expected_len;
}

}  // namespace

LikePrefixAnalysis AnalyzeLikePrefix(std::string_view pattern) {
  LikePrefixAnalysis out;
  out.literal_prefix.reserve(pattern.size());

  size_t pi = 0;
  bool saw_wildcard = false;
  bool has_malformed_utf8_token = false;

  // Tokenize the leading literal segment using the exact `\` escape and UTF-8
  // code-point stepping rules of `MatchLike(..., false)`.
  while (pi < pattern.size()) {
    const char ch = pattern[pi];
    if (ch == '%' || ch == '_') {
      saw_wildcard = true;
      break;
    }

    const bool escaped = (ch == '\\' && pi + 1 < pattern.size());
    const size_t lit_pi = escaped ? (pi + 1) : pi;
    const size_t plen = Utf8CharLen(pattern, lit_pi);

    // If a non-ASCII byte decoded with length 1 (truncated/malformed UTF-8 or
    // a backslash splitting a multi-byte sequence), `MatchLike` compares
    // code-point lengths (`tlen == plen`) rather than raw byte prefixes. Mark
    // exactness unsafe so callers retain the residual `LIKE` filter.
    const unsigned char first_byte =
        static_cast<unsigned char>(pattern[lit_pi]);
    if ((first_byte & 0x80u) != 0 && plen == 1) {
      has_malformed_utf8_token = true;
    }

    out.literal_prefix.append(pattern.substr(lit_pi, plen));
    pi = lit_pi + plen;
  }

  // Case 1: No unescaped wildcards anywhere in the pattern.
  if (!saw_wildcard) {
    if (!has_malformed_utf8_token) {
      out.is_exact_equality = true;
      out.is_indexable = true;
    } else if (!out.literal_prefix.empty()) {
      out.is_indexable = true;
    }
    return out;
  }

  // Case 2: Pattern starts with `%` or `_` (empty literal prefix).
  if (out.literal_prefix.empty()) {
    return out;
  }

  // Case 3: Non-empty literal prefix followed by wildcards. Check whether
  // every remaining byte in `pattern` is an unescaped `%`.
  bool only_trailing_percent = true;
  while (pi < pattern.size()) {
    if (pattern[pi] != '%') {
      only_trailing_percent = false;
      break;
    }
    ++pi;
  }

  out.is_indexable = true;
  out.is_exact_prefix = only_trailing_percent && !has_malformed_utf8_token &&
                        !HasIncompleteTrailingUtf8(out.literal_prefix);
  return out;
}

// -----------------------------------------------------------------------------
// Compiled `LIKE` / `ILIKE` Pattern Matcher
// -----------------------------------------------------------------------------

namespace {

// Length-aware byte equality comparing raw `text` against pre-lowercased
// `lower_lit` (ASCII-only folding matching `CharsEqualLike`).
[[nodiscard]] bool BytesEqualAsciiIcase(std::string_view text,
                                        std::string_view lower_lit) noexcept {
  if (text.size() != lower_lit.size()) {
    return false;
  }
  for (size_t i = 0; i < text.size(); ++i) {
    if (ToLowerAscii(text[i]) != lower_lit[i]) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool SubstringAsciiIcase(std::string_view text,
                                       std::string_view lower_lit) noexcept {
  if (lower_lit.empty()) {
    return true;
  }
  if (text.size() < lower_lit.size()) {
    return false;
  }
  const size_t limit = text.size() - lower_lit.size();
  const char first = lower_lit[0];
  for (size_t i = 0; i <= limit; ++i) {
    if (ToLowerAscii(text[i]) != first) {
      continue;
    }
    bool match = true;
    for (size_t j = 1; j < lower_lit.size(); ++j) {
      if (ToLowerAscii(text[i + j]) != lower_lit[j]) {
        match = false;
        break;
      }
    }
    if (match) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] absl::string_view ToAbseilSv(std::string_view sv) noexcept {
  return sv.empty() ? absl::string_view{}
                    : absl::string_view(sv.data(), sv.size());
}

}  // namespace

CompiledLikePattern CompiledLikePattern::Compile(std::string_view pattern,
                                                 bool case_insensitive) {
  CompiledLikePattern out;
  out.case_insensitive_ = case_insensitive;

  bool leading_pct = false;
  bool trailing_pct = false;
  bool saw_literal = false;
  bool fallback_general = false;

  std::string lit;
  lit.reserve(pattern.size());

  // Scan raw `pattern` token-by-token BEFORE unescaping so backslash-split or
  // malformed UTF-8 sequences (e.g. `"\xC3\\\xA9%"`) fall back safely to
  // `GENERAL` (`MatchLike`), matching `AnalyzeLikePrefix` soundness rules.
  size_t pi = 0;
  while (pi < pattern.size()) {
    if (pattern[pi] == '%') {
      while (pi < pattern.size() && pattern[pi] == '%') {
        ++pi;
      }
      if (!saw_literal) {
        leading_pct = true;
      } else {
        trailing_pct = true;
      }
      continue;
    }

    if (pattern[pi] == '_') {
      fallback_general = true;
      break;
    }

    // A literal appearing after trailing `%` means a multi-segment pattern
    // (`a%b` or `%a%b%`), which requires the general two-pointer matcher.
    if (trailing_pct) {
      fallback_general = true;
      break;
    }

    const bool escaped = (pattern[pi] == '\\' && pi + 1 < pattern.size());
    const size_t lit_pi = escaped ? (pi + 1) : pi;
    const size_t plen = Utf8CharLen(pattern, lit_pi);

    // Reject malformed/truncated multi-byte UTF-8 lead/continuation bytes so
    // byte-aligned fast paths never disagree with `MatchLike`'s code-point
    // boundary checks.
    if ((static_cast<unsigned char>(pattern[lit_pi]) & 0x80u) != 0 &&
        plen == 1) {
      fallback_general = true;
      break;
    }

    if (case_insensitive && plen == 1) {
      lit.push_back(ToLowerAscii(pattern[lit_pi]));
    } else {
      lit.append(pattern.data() + lit_pi, plen);
    }

    saw_literal = true;
    pi = lit_pi + plen;
  }

  if (fallback_general) {
    out.kind_ = Kind::GENERAL;
    out.raw_pattern_.assign(pattern.data(), pattern.size());
    return out;
  }

  if (!saw_literal) {
    out.kind_ = leading_pct ? Kind::MATCH_ALL : Kind::EXACT;
    return out;
  }

  out.literal_ = std::move(lit);
  if (leading_pct && trailing_pct) {
    out.kind_ = Kind::SUBSTRING;
  } else if (leading_pct) {
    out.kind_ = Kind::SUFFIX;
  } else if (trailing_pct) {
    out.kind_ = Kind::PREFIX;
  } else {
    out.kind_ = Kind::EXACT;
  }
  return out;
}

bool CompiledLikePattern::Match(std::string_view text) const noexcept {
  switch (kind_) {
    case Kind::MATCH_ALL:
      return true;

    case Kind::EXACT:
      if (!case_insensitive_) {
        return text == literal_;
      }
      return BytesEqualAsciiIcase(text, literal_);

    case Kind::PREFIX:
      if (text.size() < literal_.size()) {
        return false;
      }
      if (!case_insensitive_) {
        return text.substr(0, literal_.size()) == literal_;
      }
      return BytesEqualAsciiIcase(text.substr(0, literal_.size()), literal_);

    case Kind::SUFFIX:
      if (text.size() < literal_.size()) {
        return false;
      }
      if (!case_insensitive_) {
        return text.substr(text.size() - literal_.size()) == literal_;
      }
      return BytesEqualAsciiIcase(text.substr(text.size() - literal_.size()),
                                  literal_);

    case Kind::SUBSTRING:
      if (!case_insensitive_) {
        return text.find(literal_) != std::string_view::npos;
      }
      return SubstringAsciiIcase(text, literal_);

    case Kind::GENERAL:
      return MatchLike(text, raw_pattern_, case_insensitive_);
  }

  return false;
}

// -----------------------------------------------------------------------------
// Google `RE2`-Backed POSIX ERE Regular Expressions (`CompiledPosixRegex`)
// -----------------------------------------------------------------------------

struct CompiledPosixRegex::Impl {
  re2::RE2 re;

  Impl(absl::string_view pattern, const re2::RE2::Options& opts)
      : re(pattern, opts) {}
};

CompiledPosixRegex::CompiledPosixRegex() = default;
CompiledPosixRegex::~CompiledPosixRegex() = default;
CompiledPosixRegex::CompiledPosixRegex(CompiledPosixRegex&&) noexcept = default;
CompiledPosixRegex& CompiledPosixRegex::operator=(
    CompiledPosixRegex&&) noexcept = default;

Result<CompiledPosixRegex> CompiledPosixRegex::Compile(std::string_view pattern,
                                                       bool case_insensitive) {
  re2::RE2::Options opts;
  opts.set_posix_syntax(true);
  opts.set_longest_match(true);
  opts.set_one_line(true);
  opts.set_dot_nl(true);
  opts.set_case_sensitive(!case_insensitive);
  opts.set_log_errors(false);

  auto impl = std::make_unique<Impl>(ToAbseilSv(pattern), opts);
  if (!impl->re.ok()) {
    return Status::Error(SqlState::INVALID_REGULAR_EXPRESSION,
                         "invalid regular expression: " + impl->re.error());
  }

  CompiledPosixRegex out;
  out.impl_ = std::move(impl);
  return out;
}

namespace {

// Strips unescaped ASCII whitespace and `#...\n` line comments outside `[...]`
// character classes for SQL/JSON `like_regex ... flag "x"` (free-spacing mode).
std::string PreprocessFreeSpacingRegex(std::string_view pattern) {
  std::string out;
  out.reserve(pattern.size());

  bool in_char_class = false;
  for (size_t i = 0; i < pattern.size(); ++i) {
    const char ch = pattern[i];

    // Preserve escaped characters verbatim (`\ `, `\#`, `\\`, `\]`, etc.).
    if (ch == '\\' && i + 1 < pattern.size()) {
      out.push_back(ch);
      out.push_back(pattern[++i]);
      continue;
    }

    if (in_char_class) {
      // Preserve nested POSIX bracket expressions (`[:alpha:]`, `[.ch.]`,
      // `[=a=]`) intact so their inner `]` does not prematurely close the
      // outer `[...]` character class.
      if (ch == '[' && i + 1 < pattern.size() &&
          (pattern[i + 1] == ':' || pattern[i + 1] == '.' ||
           pattern[i + 1] == '=')) {
        const char delim = pattern[i + 1];
        out.push_back(ch);
        out.push_back(delim);
        i += 2;
        while (i < pattern.size()) {
          out.push_back(pattern[i]);
          if (pattern[i] == delim && i + 1 < pattern.size() &&
              pattern[i + 1] == ']') {
            out.push_back(pattern[++i]);
            break;
          }
          ++i;
        }
        continue;
      }

      out.push_back(ch);
      if (ch == ']') {
        in_char_class = false;
      }
      continue;
    }

    if (ch == '[') {
      in_char_class = true;
      out.push_back(ch);
      // POSIX/RE2: a leading `]` (or `^]`) inside `[...]` is literal, not the
      // closing bracket of the character class.
      if (i + 1 < pattern.size() && pattern[i + 1] == '^') {
        out.push_back(pattern[++i]);
      }
      if (i + 1 < pattern.size() && pattern[i + 1] == ']') {
        out.push_back(pattern[++i]);
      }
      continue;
    }

    if (ch == '#') {
      while (i + 1 < pattern.size() && pattern[i + 1] != '\n') {
        ++i;
      }
      continue;
    }

    if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
        ch == '\v') {
      continue;
    }

    out.push_back(ch);
  }

  return out;
}

}  // namespace

Result<CompiledPosixRegex> CompiledPosixRegex::CompileJsonPathRegex(
    std::string_view pattern, uint32_t flags_mask) {
  const bool flag_i = (flags_mask & kJsonPathRegexI) != 0u;
  const bool flag_m = (flags_mask & kJsonPathRegexM) != 0u;
  const bool flag_s = (flags_mask & kJsonPathRegexS) != 0u;
  const bool flag_q = (flags_mask & kJsonPathRegexQ) != 0u;
  const bool flag_x = (flags_mask & kJsonPathRegexX) != 0u;

  std::string transformed;
  std::string_view effective_pattern = pattern;
  if (!flag_q && (flag_x || flag_m)) {
    // In RE2 non-POSIX (Perl) mode, `opts.set_one_line(false)` is ignored;
    // multiline `^`/`$` matching is enabled via the inline `(?m)` flag prefix.
    if (flag_m) {
      transformed = "(?m)";
    }
    if (flag_x) {
      transformed += PreprocessFreeSpacingRegex(pattern);
    } else {
      transformed.append(pattern.data(), pattern.size());
    }
    effective_pattern = transformed;
  }

  re2::RE2::Options opts;
  opts.set_posix_syntax(false);
  opts.set_longest_match(false);
  opts.set_dot_nl(flag_s);
  opts.set_case_sensitive(!flag_i);
  opts.set_literal(flag_q);
  opts.set_log_errors(false);

  auto impl = std::make_unique<Impl>(ToAbseilSv(effective_pattern), opts);
  if (!impl->re.ok()) {
    return Status::Error(SqlState::INVALID_REGULAR_EXPRESSION,
                         "invalid regular expression: " + impl->re.error());
  }

  CompiledPosixRegex out;
  out.impl_ = std::move(impl);
  return out;
}

bool CompiledPosixRegex::PartialMatch(std::string_view text) const noexcept {
  if (!impl_) {
    return false;
  }

  const absl::string_view sv = ToAbseilSv(text);
  return impl_->re.Match(sv, 0, sv.size(), re2::RE2::UNANCHORED, nullptr, 0);
}

std::optional<std::string_view> CompiledPosixRegex::ExtractSubstring(
    std::string_view text) const {
  if (!impl_) {
    return std::nullopt;
  }

  // Anchor empty `text` on a static non-null byte pointer before calling
  // `RE2::Match`: per `re2/re2.h`, passing `absl::string_view(nullptr, 0)`
  // makes RE2 set `submatch[i].data() = nullptr` even for valid zero-length
  // matches on `""`, making them indistinguishable from unmatched capturing
  // groups. With a non-null zero-length slice (`absl::string_view{""}`),
  // matched empty substrings yield a non-null `selected.data()` (returning
  // `""`), whereas non-participating capturing groups still yield
  // `selected.data() == nullptr` (returning `std::nullopt` / SQL NULL).
  const absl::string_view sv =
      text.empty() ? absl::string_view{""}
                   : absl::string_view(text.data(), text.size());
  const bool has_group = (impl_->re.NumberOfCapturingGroups() >= 1);
  absl::string_view groups[2];

  if (!impl_->re.Match(sv, 0, sv.size(), re2::RE2::UNANCHORED, groups,
                       has_group ? 2 : 1)) {
    return std::nullopt;
  }

  // Per PostgreSQL: if the pattern contains capturing parentheses, return the
  // first capturing group (or SQL NULL if group 1 did not participate in the
  // match); otherwise return the whole match. Valid zero-length matches return
  // an empty `string_view` (NOT `std::nullopt`).
  const absl::string_view& selected = has_group ? groups[1] : groups[0];
  if (selected.data() == nullptr) {
    return std::nullopt;
  }
  return selected.empty() ? std::string_view{""}
                          : std::string_view(selected.data(), selected.size());
}

std::string CompiledPosixRegex::Replace(std::string_view text,
                                        std::string_view pg_replacement,
                                        bool global) const {
  if (!impl_) {
    return std::string(text);
  }

  // Translate PostgreSQL replacement escapes into RE2 rewrite tokens once:
  //   - `\&`        -> `\0` (whole match)
  //   - `\1`..`\9`  -> `\k` if `k <= NumberOfCapturingGroups()`, else `""`
  //   - `\\`        -> `\\` (literal backslash)
  //   - `\0`, `\x`  -> literal `x` (NOT RE2 `\0`!)
  //   - trailing `\` -> `\\` (RE2 requires escaped literal backslash)
  const int num_groups = impl_->re.NumberOfCapturingGroups();
  std::string rewrite;
  rewrite.reserve(pg_replacement.size() + 4);

  for (size_t i = 0; i < pg_replacement.size(); ++i) {
    if (pg_replacement[i] == '\\') {
      if (i + 1 < pg_replacement.size()) {
        const char next = pg_replacement[++i];
        if (next == '&') {
          rewrite.append("\\0");
        } else if (next >= '1' && next <= '9') {
          const int grp = next - '0';
          if (grp <= num_groups) {
            rewrite.push_back('\\');
            rewrite.push_back(next);
          }
        } else if (next == '\\') {
          rewrite.append("\\\\");
        } else {
          rewrite.push_back(next);
        }
      } else {
        rewrite.append("\\\\");
      }
    } else {
      rewrite.push_back(pg_replacement[i]);
    }
  }

  std::string out(text);
  const absl::string_view rew_sv = ToAbseilSv(rewrite);
  if (global) {
    re2::RE2::GlobalReplace(&out, impl_->re, rew_sv);
  } else {
    re2::RE2::Replace(&out, impl_->re, rew_sv);
  }
  return out;
}

Status EvalPosixRegex(std::string_view text, std::string_view pattern_sv,
                      bool case_insensitive, bool negated, bool* out_matched) {
  auto compiled = CompiledPosixRegex::Compile(pattern_sv, case_insensitive);
  if (!compiled.ok()) {
    return compiled.status();
  }

  const bool matched = compiled.value().PartialMatch(text);
  *out_matched = negated ? !matched : matched;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// PostgreSQL Text Array Parsing & Formatting
// -----------------------------------------------------------------------------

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

      // Quoted array element (`"..."`) supports backslash escapes and doubled
      // quote escapes (`""`), and is never treated as SQL NULL.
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
        out->emplace_back(std::move(elem));

        while (pos < sv.size() && sv[pos] != ',') {
          ++pos;
        }
        if (pos < sv.size() && sv[pos] == ',') {
          ++pos;
          continue;
        }
        break;
      }

      // Unquoted element: bare case-insensitive `NULL` maps to `std::nullopt`.
      const size_t comma = sv.find(',', pos);
      std::string_view token = (comma == std::string_view::npos)
                                   ? sv.substr(pos)
                                   : sv.substr(pos, comma - pos);
      token = TrimArrayWhitespace(token);
      if (IsAsciiNullKeyword(token)) {
        out->emplace_back(std::nullopt);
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
    while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t' ||
                               sv[pos] == '\n' || sv[pos] == '\r')) {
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

}  // namespace rocksql::text_utils
