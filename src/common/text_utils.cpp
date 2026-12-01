// =============================================================================
// common/text_utils.cpp — Stateless UTF-8, Pattern & PostgreSQL Array Utilities
// =============================================================================
//
// Implements the stateless text, SQL `LIKE`/`ILIKE`, POSIX ERE regex, and
// PostgreSQL text-array codecs declared in `common/text_utils.hpp`.
// =============================================================================

#include "common/text_utils.hpp"

#include <cstddef>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
    const unsigned char first_byte = static_cast<unsigned char>(pattern[lit_pi]);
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

Status EvalPosixRegex(std::string_view text, std::string_view pattern_sv,
                      bool case_insensitive, bool negated, bool* out_matched) {
  bool matched = false;

  try {
    std::regex::flag_type flags = std::regex::extended | std::regex::nosubs;
    if (case_insensitive) {
      flags |= std::regex::icase;
    }
    std::regex pattern(pattern_sv.begin(), pattern_sv.end(), flags);
    matched = std::regex_search(text.begin(), text.end(), pattern);
  } catch (const std::regex_error& err) {
    return Status::Error(
        SqlState::INVALID_REGULAR_EXPRESSION,
        std::string("invalid regular expression: ") + err.what());
  }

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

      // Unquoted element: bare case-insensitive `NULL` maps to `std::nullopt`.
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

}  // namespace rocksql::text_utils
