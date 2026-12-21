#pragma once

// =============================================================================
// common/base/text_utils.hpp — Stateless UTF-8, Pattern & PostgreSQL Array Utilities
// =============================================================================
//
// Houses self-contained text manipulation, SQL pattern matching (`LIKE`/`ILIKE`
// and POSIX ERE regex), and PostgreSQL text-array serialization utilities
// shared across `execution/` and `function/` without creating cross-module
// header dependencies.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql::text_utils {

// -----------------------------------------------------------------------------
// ASCII Case Folding & UTF-8 Code-Point Helpers
// -----------------------------------------------------------------------------

// Converts an ASCII uppercase character (`'A'..'Z'`) to lowercase, leaving all
// other bytes untouched (matches PostgreSQL C/ASCII locale fast path).
[[nodiscard]] constexpr char ToLowerAscii(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

// Converts an ASCII lowercase character (`'a'..'z'`) to uppercase, leaving all
// other bytes untouched.
[[nodiscard]] constexpr char ToUpperAscii(char ch) noexcept {
  return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - 'a' + 'A') : ch;
}

// Returns a copy of `sv` with ASCII uppercase characters (`'A'..'Z'`) folded to
// lowercase, leaving all other bytes untouched.
[[nodiscard]] inline std::string ToLowerAscii(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char ch : sv) {
    out.push_back(ToLowerAscii(ch));
  }
  return out;
}

// Strips leading and trailing ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`,
// `'\v'`, `'\f'`).
[[nodiscard]] constexpr std::string_view TrimAscii(
    std::string_view sv) noexcept {
  constexpr auto is_ws = [](char ch) constexpr noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' ||
           ch == '\f';
  };

  while (!sv.empty() && is_ws(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_ws(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

// Returns the byte length (1..4) of the UTF-8 character starting at `pos`,
// returning 0 when `pos >= sv.size()` and falling back safely to 1 byte on
// malformed or truncated multi-byte sequences.
[[nodiscard]] size_t Utf8CharLen(std::string_view sv, size_t pos) noexcept;

// -----------------------------------------------------------------------------
// SQL Pattern & Regular Expression Matching
// -----------------------------------------------------------------------------

// Iterative two-pointer SQL `LIKE` / `ILIKE` wildcard matcher supporting `%`
// (zero or more characters), `_` (one UTF-8 code point), and `\` literal
// escapes in O(|text| * |pattern|) worst-case time and O(1) space.
[[nodiscard]] bool MatchLike(std::string_view text, std::string_view pattern,
                             bool case_insensitive) noexcept;

// Result of statically analyzing a case-sensitive SQL `LIKE` pattern for
// index range scan eligibility.
//
// Soundness invariants relative to `MatchLike(..., /*case_insensitive=*/false)`:
//   - `is_exact_equality == true`: the pattern contains no unescaped `%` or `_`
//     wildcards and only well-formed UTF-8 literal tokens, so `col LIKE pat` is
//     100% equivalent to `col = literal_prefix` (even when `literal_prefix` is
//     empty for `LIKE ''`).
//   - `is_exact_prefix == true`: every character following `literal_prefix` is
//     an unescaped `%`, `literal_prefix` is non-empty, and all literal tokens
//     respect UTF-8 code-point boundaries, so `col LIKE pat` is 100% equivalent
//     to `[literal_prefix, PrefixUpperBound(literal_prefix))` (or
//     `col >= literal_prefix` if `PrefixUpperBound` is empty).
//   - `is_indexable == true` with both exact flags `false`: `literal_prefix` is
//     a sound byte-prefix superset (e.g., `LIKE 'abc_def'`, `LIKE 'abc%xyz'`,
//     or a truncated/malformed UTF-8 lead byte before `%`), so the index range
//     scan must retain the original `LIKE` predicate in a residual filter.
struct LikePrefixAnalysis {
  std::string literal_prefix;
  bool is_exact_equality = false;
  bool is_exact_prefix = false;
  bool is_indexable = false;
};

// Extracts the longest static literal prefix from a case-sensitive SQL `LIKE`
// pattern using the exact `\` escape semantics of `MatchLike`.
[[nodiscard]] LikePrefixAnalysis AnalyzeLikePrefix(std::string_view pattern);

// Precompiled SQL `LIKE` / `ILIKE` matcher dispatching common constant or
// repeated patterns onto O(|text|) zero-allocation byte/substring fast paths
// while falling back to `MatchLike` on general multi-segment, `_`-wildcard, or
// malformed UTF-8 patterns (100% bit-for-bit parity with `MatchLike`).
class CompiledLikePattern {
 public:
  enum class Kind : uint8_t {
    MATCH_ALL,  // 1+ unescaped `%` only (e.g. `%`, `%%`)
    EXACT,      // valid UTF-8 literal only, no unescaped `%` or `_`
    PREFIX,     // valid UTF-8 literal + 1+ trailing unescaped `%`
    SUFFIX,     // 1+ leading unescaped `%` + valid UTF-8 literal
    SUBSTRING,  // 1+ leading `%` + valid UTF-8 literal + 1+ trailing `%`
    GENERAL,    // arbitrary `%`, `_`, multi-segment, or malformed UTF-8
  };

  CompiledLikePattern() = default;

  [[nodiscard]] static CompiledLikePattern Compile(std::string_view pattern,
                                                   bool case_insensitive);

  [[nodiscard]] Kind kind() const noexcept { return kind_; }
  [[nodiscard]] bool Match(std::string_view text) const noexcept;

 private:
  Kind kind_ = Kind::GENERAL;
  bool case_insensitive_ = false;
  std::string literal_;
  std::string raw_pattern_;
};

// Bitmask flags for SQL/JSON `like_regex "pattern" [flag "imsxq"]`.
enum JsonPathRegexFlag : uint32_t {
  kJsonPathRegexNone = 0u,
  kJsonPathRegexI = 1u << 0,  // case-insensitive (`case_sensitive = false`)
  kJsonPathRegexM = 1u << 1,  // multiline `^`/`$` (`one_line = false`)
  kJsonPathRegexS = 1u << 2,  // dot matches `\n` (`dot_nl = true`)
  kJsonPathRegexQ = 1u << 3,  // quote / literal substring (`literal = true`)
  kJsonPathRegexX = 1u << 4,  // free-spacing (strip unescaped whitespace & `#`)
};

// Precompiled PostgreSQL-compatible POSIX ERE regular expression backed by
// Google `RE2` (linear-time O(n) DFA matching, zero ReDoS / stack-overflow
// hazard, zero-copy `string_view` matching). Encapsulated via pimpl so public
// headers do not pull in RE2/Abseil headers.
class CompiledPosixRegex {
 public:
  CompiledPosixRegex();
  ~CompiledPosixRegex();
  CompiledPosixRegex(CompiledPosixRegex&&) noexcept;
  CompiledPosixRegex& operator=(CompiledPosixRegex&&) noexcept;
  CompiledPosixRegex(const CompiledPosixRegex&) = delete;
  CompiledPosixRegex& operator=(const CompiledPosixRegex&) = delete;

  // Compiles `pattern` with PostgreSQL POSIX ERE options (`posix_syntax=true`,
  // `longest_match=true`, `one_line=true`, `dot_nl=true`,
  // `case_sensitive=!case_insensitive`, `log_errors=false`).
  // Invalid patterns map cleanly to `SqlState::INVALID_REGULAR_EXPRESSION`
  // (`2201B`).
  [[nodiscard]] static Result<CompiledPosixRegex> Compile(
      std::string_view pattern, bool case_insensitive);

  // Compiles an ISO SQL/JSON `like_regex` pattern backed by Google `RE2` with
  // full `\d`/`\s`/`\w`/`(?:...)` syntax (`posix_syntax=false`), default
  // `dot_nl=false` (enabled by `kJsonPathRegexS`), `one_line=true` (disabled
  // by `kJsonPathRegexM`), `literal` (`kJsonPathRegexQ`), and bracket-aware
  // free-spacing comment stripping (`kJsonPathRegexX` when `!q`).
  [[nodiscard]] static Result<CompiledPosixRegex> CompileJsonPathRegex(
      std::string_view pattern, uint32_t flags_mask);

  // Unanchored partial match (`~`, `!~`, `~*`, `!~*`), zero-copy.
  [[nodiscard]] bool PartialMatch(std::string_view text) const noexcept;

  // PostgreSQL `substring(text FROM pattern)`:
  //   - Returns `std::nullopt` if unmatched or if capturing group 1 did not
  //     participate in the match.
  //   - Returns capturing group 1 when capturing parentheses exist, else group
  //     0 (whole match). Valid zero-length matches return empty `string_view`
  //     (NOT `std::nullopt`).
  [[nodiscard]] std::optional<std::string_view> ExtractSubstring(
      std::string_view text) const;

  // PostgreSQL `regexp_replace(text, pattern, pg_replacement, global)`:
  // translates PG replacement escapes (`\&` -> `\0`, `\1`..`\9`, `\\`, `\0` ->
  // `'0'`, out-of-range `\k` -> `""`, trailing `\` -> `\\`) and applies single
  // or global replacement via RE2.
  [[nodiscard]] std::string Replace(std::string_view text,
                                    std::string_view pg_replacement,
                                    bool global) const;

  [[nodiscard]] bool valid() const noexcept { return impl_ != nullptr; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Evaluates PostgreSQL POSIX ERE text regular expression matching (`~`, `!~`,
// `~*`, `!~*`) via `CompiledPosixRegex` (Google `RE2`). Invalid regex patterns
// are mapped cleanly to `SqlState::INVALID_REGULAR_EXPRESSION` (`2201B`).
[[nodiscard]] Status EvalPosixRegex(std::string_view text,
                                    std::string_view pattern,
                                    bool case_insensitive, bool negated,
                                    bool* out_matched);

// -----------------------------------------------------------------------------
// PostgreSQL Text Array Parsing & Formatting
// -----------------------------------------------------------------------------

// Parses PostgreSQL text array literals (`{a,b,"c"}` or `{}`) as well as
// space-delimited `int2vector`/`oidvector` strings (`1 2`). Sets `*out_braced`
// (when non-null) to true if `raw` was enclosed in `{...}` (1-based SQL array
// indexing) and false for space-delimited vector representations (0-based).
void ParsePgArrayText(std::string_view raw,
                      std::vector<std::optional<std::string>>* out,
                      bool* out_braced = nullptr);

// Appends a single non-NULL scalar element formatted for PostgreSQL `{...}`
// array text output, quoting and escaping empty strings, case-insensitive
// `"null"`, and delimiter/whitespace/quote/backslash characters.
void FormatPgArrayElement(std::string_view elem, std::string* out);

}  // namespace rocksql::text_utils
