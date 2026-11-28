#pragma once

// =============================================================================
// common/text_utils.hpp — Stateless UTF-8, Pattern & PostgreSQL Array Utilities
// =============================================================================
//
// Houses self-contained text manipulation, SQL pattern matching (`LIKE`/`ILIKE`
// and POSIX ERE regex), and PostgreSQL text-array serialization utilities
// shared across `execution/` and `function/` without creating cross-module
// header dependencies.
// =============================================================================

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"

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

// Evaluates PostgreSQL POSIX ERE text regular expression matching (`~`, `!~`,
// `~*`, `!~*`). Invalid regex patterns (`std::regex_error`) are caught and
// mapped cleanly to `SqlState::INVALID_REGULAR_EXPRESSION` (`2201B`).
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
