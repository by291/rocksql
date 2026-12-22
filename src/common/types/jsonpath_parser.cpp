// =============================================================================
// common/types/jsonpath_parser.cpp — SQL/JSON Path Lexer, Parser & Formatter
// =============================================================================
//
// Implements the PostgreSQL 16/17 SQL/JSON Path lexer, recursive-descent /
// Pratt parser, compile-time RE2 & datetime template precompilation, and
// canonical PostgreSQL `jsonpath_out` formatter.
// =============================================================================

#include "common/types/jsonpath.hpp"
#include "common/types/jsonpath_internal.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/datetime_format.hpp"

namespace rocksql::jsonpath {

CompiledJsonPath::CompiledJsonPath(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
CompiledJsonPath::~CompiledJsonPath() = default;
CompiledJsonPath::CompiledJsonPath(CompiledJsonPath&&) noexcept = default;
CompiledJsonPath& CompiledJsonPath::operator=(CompiledJsonPath&&) noexcept =
    default;

bool CompiledJsonPath::is_strict() const noexcept {
  return impl_ != nullptr && impl_->is_strict;
}

bool CompiledJsonPath::is_predicate_root() const noexcept {
  return impl_ != nullptr && impl_->is_predicate_root;
}

bool CompiledJsonPath::uses_datetime() const noexcept {
  return impl_ != nullptr && impl_->uses_datetime;
}

Result<std::shared_ptr<const CompiledJsonPath>>
JsonPathCompileCache::GetOrCompile(std::string_view path_text) {
  if (compiled != nullptr && cached_src == path_text) {
    return compiled;
  }
  auto res = ParseJsonPath(path_text);
  if (!res.ok()) {
    return res.status();
  }
  cached_src.assign(path_text.data(), path_text.size());
  compiled = std::move(res).value();
  return compiled;
}

namespace {

// -----------------------------------------------------------------------------
// UTF-8 & Escape Encoding Helpers
// -----------------------------------------------------------------------------

void AppendUtf8Codepoint(uint32_t cp, std::string* out) {
  if (cp <= 0x7Fu) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

int HexDigitVal(char c) noexcept {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return 10 + (c - 'a');
  }
  if (c >= 'A' && c <= 'F') {
    return 10 + (c - 'A');
  }
  return -1;
}

bool IsIdentStart(unsigned char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
         c >= 0x80u;
}

bool IsIdentContinue(unsigned char c) noexcept {
  return IsIdentStart(c) || (c >= '0' && c <= '9');
}

// Appends a JSON/JSONPath double-quoted string with canonical PG escapes.
void AppendQuotedJsonPathString(std::string_view s, std::string* out) {
  out->push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        *out += "\\\"";
        break;
      case '\\':
        *out += "\\\\";
        break;
      case '\b':
        *out += "\\b";
        break;
      case '\f':
        *out += "\\f";
        break;
      case '\n':
        *out += "\\n";
        break;
      case '\r':
        *out += "\\r";
        break;
      case '\t':
        *out += "\\t";
        break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          *out += buf;
        } else {
          out->push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out->push_back('"');
}

// Returns true iff `ident` can be printed bare after `.` or `$` in canonical
// PostgreSQL `jsonpath_out` (strict ASCII/UTF-8 identifier without quotes).
bool IsBareJsonPathIdent(std::string_view s) noexcept {
  if (s.empty() || !IsIdentStart(static_cast<unsigned char>(s[0]))) {
    return false;
  }
  for (size_t i = 1; i < s.size(); ++i) {
    if (!IsIdentContinue(static_cast<unsigned char>(s[i]))) {
      return false;
    }
  }
  return true;
}

// Converts an arbitrary-base positive integer literal (`0x...`, `0o...`, `0b...`)
// into base-10 decimal digits (supports arbitrary bit width without overflow).
std::string ConvertBaseToDecimal(std::string_view digits, uint32_t base) {
  std::vector<uint8_t> dec = {0};
  for (char c : digits) {
    if (c == '_') {
      continue;
    }
    const uint32_t dv = static_cast<uint32_t>(HexDigitVal(c));
    uint32_t carry = dv;
    for (uint8_t& slot : dec) {
      const uint32_t cur = static_cast<uint32_t>(slot) * base + carry;
      slot = static_cast<uint8_t>(cur % 10u);
      carry = cur / 10u;
    }
    while (carry > 0u) {
      dec.push_back(static_cast<uint8_t>(carry % 10u));
      carry /= 10u;
    }
  }
  std::string out;
  out.reserve(dec.size());
  for (auto it = dec.rbegin(); it != dec.rend(); ++it) {
    out.push_back(static_cast<char>('0' + *it));
  }
  return out;
}

// -----------------------------------------------------------------------------
// Lexer
// -----------------------------------------------------------------------------

enum class TokKind : uint8_t {
  END_OF_INPUT = 0,
  IDENT,
  STRING,
  NUMBER,
  VARIABLE,
  DOLLAR,     // `$`
  AT,         // `@`
  DOT,        // `.`
  DOT_STAR,   // `.*` (distinguished at parser level via DOT + STAR)
  STAR,       // `*`
  STAR_STAR,  // `**`
  LBRACKET,   // `[`
  RBRACKET,   // `]`
  LBRACE,     // `{`
  RBRACE,     // `}`
  LPAREN,     // `(`
  RPAREN,     // `)`
  COMMA,      // `,`
  QUESTION,   // `?`
  PLUS,       // `+`
  MINUS,      // `-`
  SLASH,      // `/`
  PERCENT,    // `%`
  BANG,       // `!`
  AND_AND,    // `&&`
  OR_OR,      // `||`
  EQ_EQ,      // `==`
  NOT_EQ,     // `!=` or `<>`
  LT,         // `<`
  LTE,        // `<=`
  GT,         // `>`
  GTE,        // `>=`
};

struct Token {
  TokKind kind = TokKind::END_OF_INPUT;
  std::string text;
  size_t pos = 0;
};

class JsonPathLexer {
 public:
  explicit JsonPathLexer(std::string_view input) : input_(input) {}

  [[nodiscard]] Result<std::vector<Token>> Tokenize() {
    std::vector<Token> tokens;
    while (pos_ < input_.size()) {
      if (Status st = SkipWhitespaceAndComments(); !st.ok()) {
        return st;
      }
      if (pos_ >= input_.size()) {
        break;
      }

      const size_t start = pos_;
      const char c = input_[pos_];

      // Embedded NUL byte is always rejected with 22P05.
      if (c == '\0') {
        return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                             "unsupported Unicode escape sequence \\u0000 in "
                             "jsonpath");
      }

      // Two-character operators first.
      if (pos_ + 1 < input_.size()) {
        const char c2 = input_[pos_ + 1];
        if (c == '&' && c2 == '&') {
          tokens.push_back(Token{TokKind::AND_AND, "&&", start});
          pos_ += 2;
          continue;
        }
        if (c == '|' && c2 == '|') {
          tokens.push_back(Token{TokKind::OR_OR, "||", start});
          pos_ += 2;
          continue;
        }
        if (c == '=' && c2 == '=') {
          tokens.push_back(Token{TokKind::EQ_EQ, "==", start});
          pos_ += 2;
          continue;
        }
        if ((c == '!' && c2 == '=') || (c == '<' && c2 == '>')) {
          tokens.push_back(Token{TokKind::NOT_EQ, "!=", start});
          pos_ += 2;
          continue;
        }
        if (c == '<' && c2 == '=') {
          tokens.push_back(Token{TokKind::LTE, "<=", start});
          pos_ += 2;
          continue;
        }
        if (c == '>' && c2 == '=') {
          tokens.push_back(Token{TokKind::GTE, ">=", start});
          pos_ += 2;
          continue;
        }
        if (c == '*' && c2 == '*') {
          tokens.push_back(Token{TokKind::STAR_STAR, "**", start});
          pos_ += 2;
          continue;
        }
      }

      // Single-character punctuation & operators.
      switch (c) {
        case '@':
          tokens.push_back(Token{TokKind::AT, "@", start});
          ++pos_;
          continue;
        case '.':
          // Check leading-dot fractional numeric literal `.5` (valid in PG!).
          if (pos_ + 1 < input_.size() &&
              std::isdigit(static_cast<unsigned char>(input_[pos_ + 1])) &&
              !PrevCanTakeMember(tokens)) {
            auto num = ScanNumber();
            if (!num.ok()) {
              return num.status();
            }
            tokens.push_back(std::move(num).value());
            continue;
          }
          tokens.push_back(Token{TokKind::DOT, ".", start});
          ++pos_;
          continue;
        case '*':
          tokens.push_back(Token{TokKind::STAR, "*", start});
          ++pos_;
          continue;
        case '[':
          tokens.push_back(Token{TokKind::LBRACKET, "[", start});
          ++pos_;
          continue;
        case ']':
          tokens.push_back(Token{TokKind::RBRACKET, "]", start});
          ++pos_;
          continue;
        case '{':
          tokens.push_back(Token{TokKind::LBRACE, "{", start});
          ++pos_;
          continue;
        case '}':
          tokens.push_back(Token{TokKind::RBRACE, "}", start});
          ++pos_;
          continue;
        case '(':
          tokens.push_back(Token{TokKind::LPAREN, "(", start});
          ++pos_;
          continue;
        case ')':
          tokens.push_back(Token{TokKind::RPAREN, ")", start});
          ++pos_;
          continue;
        case ',':
          tokens.push_back(Token{TokKind::COMMA, ",", start});
          ++pos_;
          continue;
        case '?':
          tokens.push_back(Token{TokKind::QUESTION, "?", start});
          ++pos_;
          continue;
        case '+':
          tokens.push_back(Token{TokKind::PLUS, "+", start});
          ++pos_;
          continue;
        case '-':
          tokens.push_back(Token{TokKind::MINUS, "-", start});
          ++pos_;
          continue;
        case '/':
          tokens.push_back(Token{TokKind::SLASH, "/", start});
          ++pos_;
          continue;
        case '%':
          tokens.push_back(Token{TokKind::PERCENT, "%", start});
          ++pos_;
          continue;
        case '!':
          tokens.push_back(Token{TokKind::BANG, "!", start});
          ++pos_;
          continue;
        case '<':
          tokens.push_back(Token{TokKind::LT, "<", start});
          ++pos_;
          continue;
        case '>':
          tokens.push_back(Token{TokKind::GT, ">", start});
          ++pos_;
          continue;
        case '$': {
          ++pos_;
          if (pos_ < input_.size() && input_[pos_] == '"') {
            auto s = ScanQuotedString();
            if (!s.ok()) {
              return s.status();
            }
            if (s.value().empty()) {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "syntax error in jsonpath: empty variable "
                                   "name");
            }
            tokens.push_back(
                Token{TokKind::VARIABLE, std::move(s).value(), start});
          } else if (pos_ < input_.size() &&
                     IsIdentStart(static_cast<unsigned char>(input_[pos_]))) {
            const size_t id_start = pos_;
            while (pos_ < input_.size() &&
                   IsIdentContinue(static_cast<unsigned char>(input_[pos_]))) {
              ++pos_;
            }
            tokens.push_back(Token{
                TokKind::VARIABLE,
                std::string(input_.substr(id_start, pos_ - id_start)), start});
          } else {
            tokens.push_back(Token{TokKind::DOLLAR, "$", start});
          }
          continue;
        }
        case '"': {
          auto s = ScanQuotedString();
          if (!s.ok()) {
            return s.status();
          }
          tokens.push_back(Token{TokKind::STRING, std::move(s).value(), start});
          continue;
        }
        default:
          break;
      }

      if (std::isdigit(static_cast<unsigned char>(c))) {
        auto num = ScanNumber();
        if (!num.ok()) {
          return num.status();
        }
        tokens.push_back(std::move(num).value());
        continue;
      }

      if (IsIdentStart(static_cast<unsigned char>(c))) {
        const size_t id_start = pos_;
        while (pos_ < input_.size() &&
               IsIdentContinue(static_cast<unsigned char>(input_[pos_]))) {
          ++pos_;
        }
        tokens.push_back(Token{
            TokKind::IDENT,
            std::string(input_.substr(id_start, pos_ - id_start)), start});
        continue;
      }

      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "syntax error in jsonpath near '" + std::string(1, c) + "'");
    }

    tokens.push_back(Token{TokKind::END_OF_INPUT, {}, pos_});
    return tokens;
  }

 private:
  static bool PrevCanTakeMember(const std::vector<Token>& tokens) noexcept {
    if (tokens.empty()) {
      return false;
    }
    switch (tokens.back().kind) {
      case TokKind::DOLLAR:
      case TokKind::AT:
      case TokKind::VARIABLE:
      case TokKind::IDENT:
      case TokKind::STRING:
      case TokKind::RBRACKET:
      case TokKind::RPAREN:
      case TokKind::STAR:
      case TokKind::STAR_STAR:
      case TokKind::RBRACE:
        return true;
      default:
        return false;
    }
  }

  Status SkipWhitespaceAndComments() {
    while (pos_ < input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
          c == '\v') {
        ++pos_;
        continue;
      }
      // PostgreSQL jsonpath supports C-style `/* ... */` block comments.
      if (c == '/' && pos_ + 1 < input_.size() && input_[pos_ + 1] == '*') {
        pos_ += 2;
        bool closed = false;
        while (pos_ + 1 < input_.size()) {
          if (input_[pos_] == '*' && input_[pos_ + 1] == '/') {
            pos_ += 2;
            closed = true;
            break;
          }
          ++pos_;
        }
        if (!closed) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "unterminated /* comment in jsonpath");
        }
        continue;
      }
      break;
    }
    return Status::Ok();
  }

  [[nodiscard]] Result<std::string> ScanQuotedString() {
    ++pos_;  // skip opening `"`
    std::string out;
    while (pos_ < input_.size()) {
      const char c = input_[pos_++];
      if (c == '"') {
        return out;
      }
      if (c == '\0') {
        return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                             "unsupported \\u0000 in jsonpath string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= input_.size()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "unterminated escape sequence in jsonpath string");
      }
      const char esc = input_[pos_++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'v':
          out.push_back('\v');
          break;
        case 'x': {
          if (pos_ + 2 > input_.size()) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "invalid \\x escape in jsonpath string");
          }
          const int h1 = HexDigitVal(input_[pos_]);
          const int h2 = HexDigitVal(input_[pos_ + 1]);
          if (h1 < 0 || h2 < 0) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "invalid \\x escape in jsonpath string");
          }
          pos_ += 2;
          const uint32_t cp = static_cast<uint32_t>((h1 << 4) | h2);
          if (cp == 0u) {
            return Status::Error(
                SqlState::UNTRANSLATABLE_CHARACTER,
                "\\x00 cannot be converted to text in jsonpath");
          }
          AppendUtf8Codepoint(cp, &out);
          break;
        }
        case 'u': {
          uint32_t cp = 0;
          if (pos_ < input_.size() && input_[pos_] == '{') {
            // PG 12+ `\u{X...}` variable-length Unicode scalar escape.
            ++pos_;
            size_t digits = 0;
            while (pos_ < input_.size() && input_[pos_] != '}') {
              const int hv = HexDigitVal(input_[pos_++]);
              if (hv < 0 || digits >= 6) {
                return Status::Error(SqlState::SYNTAX_ERROR,
                                     "invalid \\u{...} escape in jsonpath");
              }
              cp = (cp << 4) | static_cast<uint32_t>(hv);
              ++digits;
            }
            if (digits == 0 || pos_ >= input_.size() || input_[pos_] != '}') {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "unterminated \\u{...} escape in jsonpath");
            }
            ++pos_;  // skip `}`
            if (cp == 0u) {
              return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                                   "\\u0000 cannot be converted to text");
            }
            if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "invalid Unicode scalar value in jsonpath");
            }
            AppendUtf8Codepoint(cp, &out);
          } else {
            if (pos_ + 4 > input_.size()) {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "invalid \\uXXXX escape in jsonpath");
            }
            for (int k = 0; k < 4; ++k) {
              const int hv = HexDigitVal(input_[pos_++]);
              if (hv < 0) {
                return Status::Error(SqlState::SYNTAX_ERROR,
                                     "invalid \\uXXXX escape in jsonpath");
              }
              cp = (cp << 4) | static_cast<uint32_t>(hv);
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              // High surrogate must be followed by `\u` low surrogate.
              if (pos_ + 6 > input_.size() || input_[pos_] != '\\' ||
                  input_[pos_ + 1] != 'u') {
                return Status::Error(SqlState::SYNTAX_ERROR,
                                     "unpaired high surrogate in jsonpath");
              }
              pos_ += 2;
              uint32_t low = 0;
              for (int k = 0; k < 4; ++k) {
                const int hv = HexDigitVal(input_[pos_++]);
                if (hv < 0) {
                  return Status::Error(SqlState::SYNTAX_ERROR,
                                       "invalid low surrogate in jsonpath");
                }
                low = (low << 4) | static_cast<uint32_t>(hv);
              }
              if (low < 0xDC00u || low > 0xDFFFu) {
                return Status::Error(SqlState::SYNTAX_ERROR,
                                     "invalid low surrogate pair in jsonpath");
              }
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "unpaired low surrogate in jsonpath");
            }
            if (cp == 0u) {
              return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                                   "\\u0000 cannot be converted to text");
            }
            AppendUtf8Codepoint(cp, &out);
          }
          break;
        }
        default:
          // PostgreSQL jsonpath permits `\c` for any other char -> literal `c`.
          out.push_back(esc);
          break;
      }
    }
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "unterminated quoted string in jsonpath");
  }

  [[nodiscard]] Result<Token> ScanNumber() {
    const size_t start = pos_;

    // PG 16 non-decimal integer literals: `0x...`, `0o...`, `0b...`.
    if (input_[pos_] == '0' && pos_ + 1 < input_.size()) {
      const char p = input_[pos_ + 1];
      uint32_t base = 0;
      if (p == 'x' || p == 'X') {
        base = 16;
      } else if (p == 'o' || p == 'O') {
        base = 8;
      } else if (p == 'b' || p == 'B') {
        base = 2;
      }
      if (base > 0) {
        pos_ += 2;
        const size_t dstart = pos_;
        bool prev_underscore = false;
        size_t digit_count = 0;
        while (pos_ < input_.size()) {
          const char ch = input_[pos_];
          if (ch == '_') {
            if (digit_count == 0 || prev_underscore) {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "invalid '_' placement in jsonpath number");
            }
            prev_underscore = true;
            ++pos_;
            continue;
          }
          const int dv = HexDigitVal(ch);
          if (dv >= 0 && static_cast<uint32_t>(dv) < base) {
            prev_underscore = false;
            ++digit_count;
            ++pos_;
            continue;
          }
          break;
        }
        if (digit_count == 0 || prev_underscore ||
            (pos_ < input_.size() &&
             IsIdentContinue(static_cast<unsigned char>(input_[pos_])))) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "invalid non-decimal integer literal in jsonpath");
        }
        std::string dec =
            ConvertBaseToDecimal(input_.substr(dstart, pos_ - dstart), base);
        return Token{TokKind::NUMBER, std::move(dec), start};
      }
    }

    // Decimal integer / floating-point literal (supports PG 16 `_` separators).
    std::string clean;
    bool has_int = false;
    bool has_frac = false;
    bool prev_underscore = false;

    auto read_dec_digits = [&](bool* got_any) -> Status {
      *got_any = false;
      prev_underscore = false;
      while (pos_ < input_.size()) {
        const char ch = input_[pos_];
        if (ch == '_') {
          if (!*got_any || prev_underscore) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "invalid '_' placement in jsonpath number");
          }
          prev_underscore = true;
          ++pos_;
          continue;
        }
        if (ch >= '0' && ch <= '9') {
          clean.push_back(ch);
          *got_any = true;
          prev_underscore = false;
          ++pos_;
          continue;
        }
        break;
      }
      if (prev_underscore) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "trailing '_' in jsonpath number");
      }
      return Status::Ok();
    };

    if (input_[pos_] != '.') {
      if (Status st = read_dec_digits(&has_int); !st.ok()) {
        return st;
      }
    }

    if (pos_ < input_.size() && input_[pos_] == '.') {
      // Distinguish `1.5` / `1.e2` (float) from `1.type()` (method call on
      // literal).
      const bool next_is_digit =
          (pos_ + 1 < input_.size() &&
           std::isdigit(static_cast<unsigned char>(input_[pos_ + 1])));
      const bool next_is_exp =
          (pos_ + 1 < input_.size() &&
           (input_[pos_ + 1] == 'e' || input_[pos_ + 1] == 'E') &&
           ((pos_ + 2 < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[pos_ + 2]))) ||
            (pos_ + 3 < input_.size() &&
             (input_[pos_ + 2] == '+' || input_[pos_ + 2] == '-') &&
             std::isdigit(static_cast<unsigned char>(input_[pos_ + 3])))));
      const bool next_is_ident =
          (pos_ + 1 < input_.size() &&
           IsIdentStart(static_cast<unsigned char>(input_[pos_ + 1])));
      if (!has_int || next_is_digit || next_is_exp || !next_is_ident) {
        if (!has_int) {
          clean.push_back('0');
        }
        clean.push_back('.');
        ++pos_;
        if (Status st = read_dec_digits(&has_frac); !st.ok()) {
          return st;
        }
        if (!has_frac) {
          if (!has_int) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "invalid numeric literal in jsonpath");
          }
          // PG allows trailing dot like `1.` -> normalize to `1.0`.
          clean.push_back('0');
        }
      }
    }

    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      clean.push_back('e');
      ++pos_;
      if (pos_ < input_.size() &&
          (input_[pos_] == '+' || input_[pos_] == '-')) {
        clean.push_back(input_[pos_++]);
      }
      bool has_exp = false;
      if (Status st = read_dec_digits(&has_exp); !st.ok()) {
        return st;
      }
      if (!has_exp) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "missing exponent digits in jsonpath number");
      }
    }

    if (pos_ < input_.size() &&
        IsIdentStart(static_cast<unsigned char>(input_[pos_]))) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "trailing junk after numeric literal in jsonpath");
    }

    return Token{TokKind::NUMBER, std::move(clean), start};
  }

  std::string_view input_;
  size_t pos_ = 0;
};

// -----------------------------------------------------------------------------
// Recursive-Descent / Pratt Parser
// -----------------------------------------------------------------------------

class JsonPathParser {
 public:
  explicit JsonPathParser(std::vector<Token> tokens)
      : tokens_(std::move(tokens)),
        impl_(std::make_unique<CompiledJsonPath::Impl>()) {}

  [[nodiscard]] static bool EqualsAsciiIgnoreCase(std::string_view a,
                                                  std::string_view b) noexcept {
    if (a.size() != b.size()) {
      return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
      unsigned char ca = static_cast<unsigned char>(a[i]);
      unsigned char cb = static_cast<unsigned char>(b[i]);
      if (ca >= 'A' && ca <= 'Z') {
        ca = static_cast<unsigned char>(ca - 'A' + 'a');
      }
      if (cb >= 'A' && cb <= 'Z') {
        cb = static_cast<unsigned char>(cb - 'A' + 'a');
      }
      if (ca != cb) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] Result<std::shared_ptr<const CompiledJsonPath>> Parse() {
    // Optional leading mode (`lax` default | `strict`, ASCII case-insensitive).
    if (Peek().kind == TokKind::IDENT &&
        (EqualsAsciiIgnoreCase(Peek().text, "lax") ||
         EqualsAsciiIgnoreCase(Peek().text, "strict"))) {
      // Only treat as mode keyword when followed by another token (not EOF
      // bare identifier, which is a syntax error anyway).
      if (tokens_.size() > pos_ + 1 &&
          tokens_[pos_ + 1].kind != TokKind::END_OF_INPUT) {
        impl_->is_strict = EqualsAsciiIgnoreCase(Peek().text, "strict");
        ++pos_;
      }
    }

    auto root = ParseExprOrPredicate(/*allow_pred=*/true);
    if (!root.ok()) {
      return root.status();
    }
    if (Peek().kind != TokKind::END_OF_INPUT) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "syntax error in jsonpath: unexpected token '" + Peek().text + "'");
    }

    impl_->root_idx = root.value();
    impl_->is_predicate_root = IsPredicateOp(impl_->nodes[impl_->root_idx].op);
    return std::make_shared<const CompiledJsonPath>(std::move(impl_));
  }

 private:
  struct DepthGuard {
    uint32_t& depth;
    explicit DepthGuard(uint32_t& d) : depth(d) { ++depth; }
    ~DepthGuard() { --depth; }
  };

  const Token& Peek(size_t lookahead = 0) const noexcept {
    const size_t idx = std::min(pos_ + lookahead, tokens_.size() - 1);
    return tokens_[idx];
  }

  const Token& Advance() noexcept {
    const Token& tok = Peek();
    if (pos_ + 1 < tokens_.size()) {
      ++pos_;
    }
    return tok;
  }

  bool MatchKeyword(std::string_view kw) noexcept {
    if (Peek().kind == TokKind::IDENT &&
        EqualsAsciiIgnoreCase(Peek().text, kw)) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool Match(TokKind k) noexcept {
    if (Peek().kind == k) {
      ++pos_;
      return true;
    }
    return false;
  }

  Result<uint32_t> AddNode(JsonPathNode node) {
    if (impl_->nodes.size() >= kMaxJsonPathNodes) {
      return Status::Error(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "jsonpath expression exceeds maximum node count of 16384");
    }
    const uint32_t idx = static_cast<uint32_t>(impl_->nodes.size());
    impl_->nodes.push_back(std::move(node));
    return idx;
  }

  // Parses either a boolean predicate (when `allow_pred`) or a value expression.
  Result<uint32_t> ParseExprOrPredicate(bool allow_pred) {
    if (depth_ >= kMaxJsonPathNestingDepth) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "jsonpath nesting depth exceeds maximum of 256");
    }
    DepthGuard guard(depth_);
    return allow_pred ? ParseOr() : ParseAddSub();
  }

  // Level 1: `||`
  Result<uint32_t> ParseOr() {
    auto lhs = ParseAnd();
    if (!lhs.ok()) {
      return lhs.status();
    }
    uint32_t cur = lhs.value();
    while (Match(TokKind::OR_OR)) {
      if (!IsPredicateOp(impl_->nodes[cur].op)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: left operand of || "
                             "must be a predicate");
      }
      auto rhs = ParseAnd();
      if (!rhs.ok()) {
        return rhs.status();
      }
      if (!IsPredicateOp(impl_->nodes[rhs.value()].op)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: right operand of || "
                             "must be a predicate");
      }
      JsonPathNode n;
      n.op = JsonPathOp::OR;
      n.left = cur;
      n.right = rhs.value();
      auto added = AddNode(std::move(n));
      if (!added.ok()) {
        return added.status();
      }
      cur = added.value();
    }
    return cur;
  }

  // Level 2: `&&`
  Result<uint32_t> ParseAnd() {
    auto lhs = ParseNot();
    if (!lhs.ok()) {
      return lhs.status();
    }
    uint32_t cur = lhs.value();
    while (Match(TokKind::AND_AND)) {
      if (!IsPredicateOp(impl_->nodes[cur].op)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: left operand of && "
                             "must be a predicate");
      }
      auto rhs = ParseNot();
      if (!rhs.ok()) {
        return rhs.status();
      }
      if (!IsPredicateOp(impl_->nodes[rhs.value()].op)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: right operand of && "
                             "must be a predicate");
      }
      JsonPathNode n;
      n.op = JsonPathOp::AND;
      n.left = cur;
      n.right = rhs.value();
      auto added = AddNode(std::move(n));
      if (!added.ok()) {
        return added.status();
      }
      cur = added.value();
    }
    return cur;
  }

  // Level 3: `!`
  Result<uint32_t> ParseNot() {
    if (Match(TokKind::BANG)) {
      if (depth_ >= kMaxJsonPathNestingDepth) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "jsonpath nesting depth exceeds maximum of 256");
      }
      DepthGuard guard(depth_);
      auto sub = ParseNot();
      if (!sub.ok()) {
        return sub.status();
      }
      if (!IsPredicateOp(impl_->nodes[sub.value()].op)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: operand of ! must be "
                             "a predicate");
      }
      JsonPathNode n;
      n.op = JsonPathOp::NOT;
      n.left = sub.value();
      return AddNode(std::move(n));
    }
    return ParseComparisonOrDelimitedPred();
  }

  // Level 4: `exists(...)`, `(pred) is unknown`, or `<expr> <cmp|starts with|like_regex> <rhs>`.
  Result<uint32_t> ParseComparisonOrDelimitedPred() {
    if (Peek().kind == TokKind::IDENT &&
        EqualsAsciiIgnoreCase(Peek().text, "exists") &&
        Peek(1).kind == TokKind::LPAREN) {
      ++pos_;  // `exists`
      ++pos_;  // `(`
      auto inner = ParseExprOrPredicate(/*allow_pred=*/false);
      if (!inner.ok()) {
        return inner.status();
      }
      if (!Match(TokKind::RPAREN)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected ')' after "
                             "exists(...)");
      }
      JsonPathNode n;
      n.op = JsonPathOp::EXISTS;
      n.left = inner.value();
      auto added = AddNode(std::move(n));
      if (!added.ok()) {
        return added.status();
      }
      return MaybeParseIsUnknown(added.value());
    }

    // Parenthesized expression could be EITHER a delimited predicate
    // `((@.a == 1 || @.b == 2) is unknown)` OR a parenthesized value
    // `((@.a + 1) * 2 == 10)`! Handle cleanly by checking if `(...)` parses as
    // a predicate or value expression.
    if (Peek().kind == TokKind::LPAREN) {
      const size_t saved_pos = pos_;
      const size_t saved_nodes = impl_->nodes.size();
      const size_t saved_subs = impl_->subscripts.size();
      const size_t saved_regexes = impl_->regexes.size();
      const size_t saved_dts = impl_->datetime_templates.size();

      ++pos_;  // `(`
      auto maybe_pred = ParseExprOrPredicate(/*allow_pred=*/true);
      if (maybe_pred.ok() &&
          IsPredicateOp(impl_->nodes[maybe_pred.value()].op) &&
          Match(TokKind::RPAREN)) {
        return MaybeParseIsUnknown(maybe_pred.value());
      }
      // Propagate non-syntax semantic/limit errors (e.g. invalid regex `2201B`,
      // unknown regex flag `22023`, invalid datetime template `22031`, NUL
      // escape `22P05`, depth/node limit `54000`) immediately instead of
      // masking them as a `42601` syntax error on rollback.
      if (!maybe_pred.ok() &&
          maybe_pred.status().sql_state() != SqlState::SYNTAX_ERROR) {
        return maybe_pred.status();
      }

      // Roll back arena and parse as a normal value expression (which may still
      // have trailing arithmetic, accessors, or comparison operators!).
      pos_ = saved_pos;
      impl_->nodes.resize(saved_nodes);
      impl_->subscripts.resize(saved_subs);
      impl_->regexes.resize(saved_regexes);
      impl_->datetime_templates.resize(saved_dts);
    }

    auto lhs = ParseAddSub();
    if (!lhs.ok()) {
      return lhs.status();
    }
    const uint32_t lhs_idx = lhs.value();

    // Check binary comparison operators.
    std::optional<JsonPathOp> cmp_op;
    switch (Peek().kind) {
      case TokKind::EQ_EQ:
        cmp_op = JsonPathOp::EQ;
        ++pos_;
        break;
      case TokKind::NOT_EQ:
        cmp_op = JsonPathOp::NEQ;
        ++pos_;
        break;
      case TokKind::LT:
        cmp_op = JsonPathOp::LT;
        ++pos_;
        break;
      case TokKind::LTE:
        cmp_op = JsonPathOp::LTE;
        ++pos_;
        break;
      case TokKind::GT:
        cmp_op = JsonPathOp::GT;
        ++pos_;
        break;
      case TokKind::GTE:
        cmp_op = JsonPathOp::GTE;
        ++pos_;
        break;
      default:
        break;
    }

    if (cmp_op.has_value()) {
      auto rhs = ParseAddSub();
      if (!rhs.ok()) {
        return rhs.status();
      }
      JsonPathNode n;
      n.op = *cmp_op;
      n.left = lhs_idx;
      n.right = rhs.value();
      return AddNode(std::move(n));
    }

    // `starts with <string | $var>`
    if (Peek().kind == TokKind::IDENT &&
        EqualsAsciiIgnoreCase(Peek().text, "starts") &&
        Peek(1).kind == TokKind::IDENT &&
        EqualsAsciiIgnoreCase(Peek(1).text, "with")) {
      pos_ += 2;
      if (Peek().kind != TokKind::STRING && Peek().kind != TokKind::VARIABLE) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected string or "
                             "$var after 'starts with'");
      }
      auto rhs = ParsePrimary();
      if (!rhs.ok()) {
        return rhs.status();
      }
      JsonPathNode n;
      n.op = JsonPathOp::STARTS_WITH;
      n.left = lhs_idx;
      n.right = rhs.value();
      return AddNode(std::move(n));
    }

    // `like_regex "pattern" [flag "imsxq"]`
    if (MatchKeyword("like_regex")) {
      if (Peek().kind != TokKind::STRING) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected string "
                             "pattern after like_regex");
      }
      std::string pattern = Advance().text;
      std::string flags_text;
      uint32_t flags_mask = text_utils::kJsonPathRegexNone;

      if (MatchKeyword("flag")) {
        if (Peek().kind != TokKind::STRING) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "syntax error in jsonpath: expected string "
                               "after flag");
        }
        flags_text = Advance().text;
        for (char fc : flags_text) {
          switch (fc) {
            case 'i':
              flags_mask |= text_utils::kJsonPathRegexI;
              break;
            case 'm':
              flags_mask |= text_utils::kJsonPathRegexM;
              break;
            case 's':
              flags_mask |= text_utils::kJsonPathRegexS;
              break;
            case 'q':
              flags_mask |= text_utils::kJsonPathRegexQ;
              break;
            case 'x':
              flags_mask |= text_utils::kJsonPathRegexX;
              break;
            default:
              return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                                   "unrecognized flag character \"" +
                                       std::string(1, fc) +
                                       "\" in LIKE_REGEX predicate");
          }
        }
      }

      auto re_res = text_utils::CompiledPosixRegex::CompileJsonPathRegex(
          pattern, flags_mask);
      if (!re_res.ok()) {
        return re_res.status();
      }
      const uint32_t re_idx = static_cast<uint32_t>(impl_->regexes.size());
      impl_->regexes.push_back(
          CompiledRegexEntry{std::move(pattern), std::move(flags_text),
                             flags_mask, std::move(re_res).value()});

      JsonPathNode n;
      n.op = JsonPathOp::LIKE_REGEX;
      n.left = lhs_idx;
      n.aux_idx = re_idx;
      return AddNode(std::move(n));
    }

    return lhs_idx;
  }

  Result<uint32_t> MaybeParseIsUnknown(uint32_t pred_idx) {
    if (Peek().kind == TokKind::IDENT &&
        EqualsAsciiIgnoreCase(Peek().text, "is") &&
        Peek(1).kind == TokKind::IDENT &&
        EqualsAsciiIgnoreCase(Peek(1).text, "unknown")) {
      pos_ += 2;
      JsonPathNode n;
      n.op = JsonPathOp::IS_UNKNOWN;
      n.left = pred_idx;
      return AddNode(std::move(n));
    }
    return pred_idx;
  }

  // Arithmetic Level 1: `+`, `-`
  Result<uint32_t> ParseAddSub() {
    auto lhs = ParseMulDivMod();
    if (!lhs.ok()) {
      return lhs.status();
    }
    uint32_t cur = lhs.value();
    while (Peek().kind == TokKind::PLUS || Peek().kind == TokKind::MINUS) {
      const JsonPathOp op =
          (Advance().kind == TokKind::PLUS) ? JsonPathOp::ADD : JsonPathOp::SUB;
      auto rhs = ParseMulDivMod();
      if (!rhs.ok()) {
        return rhs.status();
      }
      JsonPathNode n;
      n.op = op;
      n.left = cur;
      n.right = rhs.value();
      auto added = AddNode(std::move(n));
      if (!added.ok()) {
        return added.status();
      }
      cur = added.value();
    }
    return cur;
  }

  // Arithmetic Level 2: `*`, `/`, `%`
  Result<uint32_t> ParseMulDivMod() {
    auto lhs = ParseUnary();
    if (!lhs.ok()) {
      return lhs.status();
    }
    uint32_t cur = lhs.value();
    while (Peek().kind == TokKind::STAR || Peek().kind == TokKind::SLASH ||
           Peek().kind == TokKind::PERCENT) {
      const TokKind k = Advance().kind;
      const JsonPathOp op =
          (k == TokKind::STAR)
              ? JsonPathOp::MUL
              : ((k == TokKind::SLASH) ? JsonPathOp::DIV : JsonPathOp::MOD);
      auto rhs = ParseUnary();
      if (!rhs.ok()) {
        return rhs.status();
      }
      JsonPathNode n;
      n.op = op;
      n.left = cur;
      n.right = rhs.value();
      auto added = AddNode(std::move(n));
      if (!added.ok()) {
        return added.status();
      }
      cur = added.value();
    }
    return cur;
  }

  // Arithmetic Level 3: unary `+`, `-`
  Result<uint32_t> ParseUnary() {
    if (Peek().kind == TokKind::PLUS || Peek().kind == TokKind::MINUS) {
      if (depth_ >= kMaxJsonPathNestingDepth) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "jsonpath nesting depth exceeds maximum of 256");
      }
      DepthGuard guard(depth_);
      const JsonPathOp op = (Advance().kind == TokKind::PLUS)
                                ? JsonPathOp::PLUS
                                : JsonPathOp::MINUS;
      auto sub = ParseUnary();
      if (!sub.ok()) {
        return sub.status();
      }
      JsonPathNode n;
      n.op = op;
      n.left = sub.value();
      return AddNode(std::move(n));
    }
    return ParseAccessorChain();
  }

  // Primary followed by zero or more postfix accessors (`.key`, `.*`, `.**`,
  // `[...]`, `? (...)`, `.method(...)`).
  Result<uint32_t> ParseAccessorChain() {
    auto base = ParsePrimary();
    if (!base.ok()) {
      return base.status();
    }
    uint32_t cur = base.value();

    while (true) {
      if (Match(TokKind::DOT)) {
        if (Match(TokKind::STAR)) {
          JsonPathNode n;
          n.op = JsonPathOp::ANY_KEY;
          n.left = cur;
          auto added = AddNode(std::move(n));
          if (!added.ok()) {
            return added.status();
          }
          cur = added.value();
          continue;
        }
        if (Match(TokKind::STAR_STAR)) {
          JsonPathNode n;
          n.op = JsonPathOp::ANY;
          n.left = cur;
          n.any_min_level = 0;
          n.any_max_level = std::numeric_limits<uint32_t>::max();
          n.any_min_is_last = false;
          n.any_max_is_last = true;
          if (Match(TokKind::LBRACE)) {
            auto st = ParseAnyLevelBounds(&n);
            if (!st.ok()) {
              return st;
            }
          }
          auto added = AddNode(std::move(n));
          if (!added.ok()) {
            return added.status();
          }
          cur = added.value();
          continue;
        }
        if (Peek().kind == TokKind::STRING) {
          JsonPathNode n;
          n.op = JsonPathOp::KEY;
          n.left = cur;
          n.string_val = Advance().text;
          auto added = AddNode(std::move(n));
          if (!added.ok()) {
            return added.status();
          }
          cur = added.value();
          continue;
        }
        if (Peek().kind == TokKind::IDENT) {
          std::string name = Advance().text;
          if (Match(TokKind::LPAREN)) {
            auto m = ParseMethodCall(cur, name);
            if (!m.ok()) {
              return m.status();
            }
            cur = m.value();
            continue;
          }
          JsonPathNode n;
          n.op = JsonPathOp::KEY;
          n.left = cur;
          n.string_val = std::move(name);
          auto added = AddNode(std::move(n));
          if (!added.ok()) {
            return added.status();
          }
          cur = added.value();
          continue;
        }
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected key, '*', "
                             "'**', or method after '.'");
      }

      if (Match(TokKind::LBRACKET)) {
        if (Match(TokKind::STAR)) {
          if (!Match(TokKind::RBRACKET)) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "syntax error in jsonpath: expected ']' after "
                                 "'[*'");
          }
          JsonPathNode n;
          n.op = JsonPathOp::ANY_ARRAY;
          n.left = cur;
          auto added = AddNode(std::move(n));
          if (!added.ok()) {
            return added.status();
          }
          cur = added.value();
          continue;
        }

        // Parse 1..N comma-separated subscripts (`expr` or `expr to expr`).
        ++subscript_depth_;
        std::vector<JsonPathSubscript> subs;
        while (true) {
          auto from_res = ParseExprOrPredicate(/*allow_pred=*/false);
          if (!from_res.ok()) {
            --subscript_depth_;
            return from_res.status();
          }
          JsonPathSubscript sub;
          sub.from_idx = from_res.value();
          if (MatchKeyword("to")) {
            auto to_res = ParseExprOrPredicate(/*allow_pred=*/false);
            if (!to_res.ok()) {
              --subscript_depth_;
              return to_res.status();
            }
            sub.to_idx = to_res.value();
          }
          subs.push_back(sub);
          if (!Match(TokKind::COMMA)) {
            break;
          }
        }
        --subscript_depth_;

        if (!Match(TokKind::RBRACKET)) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "syntax error in jsonpath: expected ']'");
        }

        const uint32_t begin = static_cast<uint32_t>(impl_->subscripts.size());
        impl_->subscripts.insert(impl_->subscripts.end(), subs.begin(),
                                 subs.end());
        JsonPathNode n;
        n.op = JsonPathOp::INDEX_ARRAY;
        n.left = cur;
        n.sub_begin = begin;
        n.sub_count = static_cast<uint32_t>(subs.size());
        auto added = AddNode(std::move(n));
        if (!added.ok()) {
          return added.status();
        }
        cur = added.value();
        continue;
      }

      if (Match(TokKind::QUESTION)) {
        if (!Match(TokKind::LPAREN)) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "syntax error in jsonpath: expected '(' after "
                               "'?'");
        }
        ++filter_depth_;
        auto pred = ParseExprOrPredicate(/*allow_pred=*/true);
        --filter_depth_;
        if (!pred.ok()) {
          return pred.status();
        }
        if (!IsPredicateOp(impl_->nodes[pred.value()].op)) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "syntax error in jsonpath: filter ?(...) "
                               "requires a boolean predicate");
        }
        if (!Match(TokKind::RPAREN)) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "syntax error in jsonpath: expected ')' after "
                               "filter predicate");
        }
        JsonPathNode n;
        n.op = JsonPathOp::FILTER;
        n.left = cur;
        n.right = pred.value();
        auto added = AddNode(std::move(n));
        if (!added.ok()) {
          return added.status();
        }
        cur = added.value();
        continue;
      }

      break;
    }

    return cur;
  }

  Status ParseAnyLevelBounds(JsonPathNode* node) {
    auto parse_nonneg_u32 = [&](uint32_t* out_val) -> Status {
      if (Peek().kind != TokKind::NUMBER) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected non-negative "
                             "integer level in .**{...}");
      }
      const std::string& txt = Advance().text;
      uint32_t v = 0;
      auto [ptr, ec] = std::from_chars(txt.data(), txt.data() + txt.size(), v);
      if (ec != std::errc{} || ptr != txt.data() + txt.size()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "invalid level integer in .**{...}");
      }
      *out_val = v;
      return Status::Ok();
    };

    if (MatchKeyword("last")) {
      node->any_min_level = std::numeric_limits<uint32_t>::max();
      node->any_min_is_last = true;
    } else {
      node->any_min_is_last = false;
      if (Status st = parse_nonneg_u32(&node->any_min_level); !st.ok()) {
        return st;
      }
    }

    if (MatchKeyword("to")) {
      if (MatchKeyword("last")) {
        node->any_max_level = std::numeric_limits<uint32_t>::max();
        node->any_max_is_last = true;
      } else {
        node->any_max_is_last = false;
        if (Status st = parse_nonneg_u32(&node->any_max_level); !st.ok()) {
          return st;
        }
      }
    } else {
      node->any_max_level = node->any_min_level;
      node->any_max_is_last = node->any_min_is_last;
    }

    if (!Match(TokKind::RBRACE)) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "syntax error in jsonpath: expected '}' after "
                           ".**{...}");
    }
    return Status::Ok();
  }

  Result<uint32_t> ParseMethodCall(uint32_t target, std::string_view name) {
    JsonPathNode n;
    n.left = target;

    if (name == "datetime") {
      n.op = JsonPathOp::METHOD_DATETIME;
      impl_->uses_datetime = true;
      if (Peek().kind == TokKind::STRING) {
        std::string tmpl_str = Advance().text;
        auto compiled_tmpl = datetime_fmt::ParseDatetimeTemplate(tmpl_str);
        if (!compiled_tmpl.ok()) {
          return compiled_tmpl.status();
        }
        const uint32_t dt_idx =
            static_cast<uint32_t>(impl_->datetime_templates.size());
        impl_->datetime_templates.push_back(CompiledDatetimeEntry{
            std::move(tmpl_str), std::move(compiled_tmpl).value()});
        n.aux_idx = dt_idx;
      }
      if (!Match(TokKind::RPAREN)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected ')' after "
                             ".datetime(...)");
      }
      return AddNode(std::move(n));
    }

    if (name == "decimal") {
      n.op = JsonPathOp::METHOD_DECIMAL;
      if (Peek().kind != TokKind::RPAREN) {
        auto parse_i32 = [&](int32_t* out_val) -> Status {
          bool neg = Match(TokKind::MINUS);
          if (!neg) {
            (void)Match(TokKind::PLUS);
          }
          if (Peek().kind != TokKind::NUMBER) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "expected integer argument to .decimal(...)");
          }
          const std::string& s = Advance().text;
          int32_t v = 0;
          auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
          if (ec != std::errc{} || ptr != s.data() + s.size()) {
            return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                                 "invalid integer argument to .decimal(...)");
          }
          *out_val = neg ? -v : v;
          return Status::Ok();
        };

        if (Status st = parse_i32(&n.dec_prec); !st.ok()) {
          return st;
        }
        n.has_dec_prec = true;
        if (n.dec_prec < 1 || n.dec_prec > 38) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "precision for .decimal() must be between 1 and "
                               "38");
        }
        if (Match(TokKind::COMMA)) {
          if (Status st = parse_i32(&n.dec_scale); !st.ok()) {
            return st;
          }
          n.has_dec_scale = true;
          if (n.dec_scale < 0 || n.dec_scale > n.dec_prec) {
            return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                                 "scale for .decimal() must be between 0 and "
                                 "precision");
          }
        }
      }
      if (!Match(TokKind::RPAREN)) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "syntax error in jsonpath: expected ')' after "
                             ".decimal(...)");
      }
      return AddNode(std::move(n));
    }

    // Zero-argument item methods.
    if (name == "type") {
      n.op = JsonPathOp::METHOD_TYPE;
    } else if (name == "size") {
      n.op = JsonPathOp::METHOD_SIZE;
    } else if (name == "double") {
      n.op = JsonPathOp::METHOD_DOUBLE;
    } else if (name == "ceiling") {
      n.op = JsonPathOp::METHOD_CEILING;
    } else if (name == "floor") {
      n.op = JsonPathOp::METHOD_FLOOR;
    } else if (name == "abs") {
      n.op = JsonPathOp::METHOD_ABS;
    } else if (name == "keyvalue") {
      n.op = JsonPathOp::METHOD_KEYVALUE;
    } else if (name == "string") {
      n.op = JsonPathOp::METHOD_STRING;
    } else if (name == "bigint") {
      n.op = JsonPathOp::METHOD_BIGINT;
    } else if (name == "integer") {
      n.op = JsonPathOp::METHOD_INTEGER;
    } else if (name == "number") {
      n.op = JsonPathOp::METHOD_NUMBER;
    } else if (name == "boolean") {
      n.op = JsonPathOp::METHOD_BOOLEAN;
    } else {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "syntax error in jsonpath: unrecognized method '." +
                               std::string(name) + "()'");
    }

    if (!Match(TokKind::RPAREN)) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "syntax error in jsonpath: method '." +
                               std::string(name) + "()' takes no arguments");
    }
    return AddNode(std::move(n));
  }

  Result<uint32_t> ParsePrimary() {
    const Token& tok = Peek();
    switch (tok.kind) {
      case TokKind::DOLLAR: {
        ++pos_;
        JsonPathNode n;
        n.op = JsonPathOp::ROOT;
        return AddNode(std::move(n));
      }
      case TokKind::AT: {
        if (filter_depth_ == 0) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "syntax error in jsonpath: '@' is not allowed outside filter "
              "expressions");
        }
        ++pos_;
        JsonPathNode n;
        n.op = JsonPathOp::CURRENT;
        return AddNode(std::move(n));
      }
      case TokKind::VARIABLE: {
        JsonPathNode n;
        n.op = JsonPathOp::VARIABLE;
        n.string_val = Advance().text;
        return AddNode(std::move(n));
      }
      case TokKind::STRING: {
        JsonPathNode n;
        n.op = JsonPathOp::LIT_STRING;
        n.string_val = Advance().text;
        return AddNode(std::move(n));
      }
      case TokKind::NUMBER: {
        JsonPathNode n;
        n.op = JsonPathOp::LIT_NUMBER;
        n.string_val = Advance().text;
        return AddNode(std::move(n));
      }
      case TokKind::IDENT: {
        if (tok.text == "null") {
          ++pos_;
          JsonPathNode n;
          n.op = JsonPathOp::LIT_NULL;
          return AddNode(std::move(n));
        }
        if (tok.text == "true" || tok.text == "false") {
          JsonPathNode n;
          n.op = JsonPathOp::LIT_BOOL;
          n.bool_val = (Advance().text == "true");
          return AddNode(std::move(n));
        }
        if (EqualsAsciiIgnoreCase(tok.text, "last")) {
          if (subscript_depth_ == 0) {
            return Status::Error(
                SqlState::SYNTAX_ERROR,
                "syntax error in jsonpath: LAST is allowed only in array "
                "subscripts");
          }
          ++pos_;
          JsonPathNode n;
          n.op = JsonPathOp::LAST;
          return AddNode(std::move(n));
        }
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "syntax error in jsonpath: unexpected identifier '" + tok.text +
                "'");
      }
      case TokKind::LPAREN: {
        ++pos_;
        auto inner = ParseExprOrPredicate(/*allow_pred=*/false);
        if (!inner.ok()) {
          return inner.status();
        }
        if (!Match(TokKind::RPAREN)) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "syntax error in jsonpath: expected ')'");
        }
        return inner.value();
      }
      default:
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "syntax error in jsonpath near '" + tok.text + "'");
    }
  }

  std::vector<Token> tokens_;
  size_t pos_ = 0;
  uint32_t depth_ = 0;
  uint32_t filter_depth_ = 0;
  uint32_t subscript_depth_ = 0;
  std::unique_ptr<CompiledJsonPath::Impl> impl_;
};

// -----------------------------------------------------------------------------
// Canonical PostgreSQL `jsonpath_out` Formatter
// -----------------------------------------------------------------------------

int NodePrecedence(JsonPathOp op) noexcept {
  switch (op) {
    case JsonPathOp::OR:
      return 1;
    case JsonPathOp::AND:
      return 2;
    case JsonPathOp::NOT:
      return 3;
    case JsonPathOp::IS_UNKNOWN:
      return 4;
    case JsonPathOp::EQ:
    case JsonPathOp::NEQ:
    case JsonPathOp::LT:
    case JsonPathOp::LTE:
    case JsonPathOp::GT:
    case JsonPathOp::GTE:
    case JsonPathOp::STARTS_WITH:
    case JsonPathOp::LIKE_REGEX:
      return 5;
    case JsonPathOp::ADD:
    case JsonPathOp::SUB:
      return 6;
    case JsonPathOp::MUL:
    case JsonPathOp::DIV:
    case JsonPathOp::MOD:
      return 7;
    case JsonPathOp::PLUS:
    case JsonPathOp::MINUS:
      return 8;
    default:
      return 9;
  }
}

// Iterative heap-stack formatter: guarantees O(1) C++ call-stack usage even
// on long left-leaning accessor chains (`$.a.a.a...`) without recursion risk.
struct FormatWorkItem {
  bool is_text = false;
  uint32_t node_idx = 0;
  int parent_prec = 0;
  std::string text;

  static FormatWorkItem MakeNode(uint32_t idx, int prec) noexcept {
    FormatWorkItem w;
    w.is_text = false;
    w.node_idx = idx;
    w.parent_prec = prec;
    return w;
  }

  static FormatWorkItem MakeText(std::string s) noexcept {
    FormatWorkItem w;
    w.is_text = true;
    w.text = std::move(s);
    return w;
  }
};

void FormatNodeIterative(const CompiledJsonPath::Impl& impl, uint32_t root_idx,
                         std::string* out) {
  std::vector<FormatWorkItem> stack;
  stack.reserve(32);
  stack.push_back(FormatWorkItem::MakeNode(root_idx, 0));

  while (!stack.empty()) {
    FormatWorkItem item = std::move(stack.back());
    stack.pop_back();

    if (item.is_text) {
      *out += item.text;
      continue;
    }

    const JsonPathNode& n = impl.nodes[item.node_idx];
    const int my_prec = NodePrecedence(n.op);
    const bool need_parens = (my_prec < item.parent_prec);

    // Push items in reverse emission order onto `stack`.
    if (need_parens) {
      stack.push_back(FormatWorkItem::MakeText(")"));
    }

    switch (n.op) {
      case JsonPathOp::ROOT:
        stack.push_back(FormatWorkItem::MakeText("$"));
        break;
      case JsonPathOp::CURRENT:
        stack.push_back(FormatWorkItem::MakeText("@"));
        break;
      case JsonPathOp::VARIABLE: {
        std::string s = "$";
        if (IsBareJsonPathIdent(n.string_val)) {
          s += n.string_val;
        } else {
          AppendQuotedJsonPathString(n.string_val, &s);
        }
        stack.push_back(FormatWorkItem::MakeText(std::move(s)));
        break;
      }
      case JsonPathOp::LAST:
        stack.push_back(FormatWorkItem::MakeText("last"));
        break;
      case JsonPathOp::LIT_NULL:
        stack.push_back(FormatWorkItem::MakeText("null"));
        break;
      case JsonPathOp::LIT_BOOL:
        stack.push_back(
            FormatWorkItem::MakeText(n.bool_val ? "true" : "false"));
        break;
      case JsonPathOp::LIT_NUMBER:
        stack.push_back(FormatWorkItem::MakeText(n.string_val));
        break;
      case JsonPathOp::LIT_STRING: {
        std::string s;
        AppendQuotedJsonPathString(n.string_val, &s);
        stack.push_back(FormatWorkItem::MakeText(std::move(s)));
        break;
      }

      case JsonPathOp::KEY: {
        std::string suffix = ".";
        if (IsBareJsonPathIdent(n.string_val)) {
          suffix += n.string_val;
        } else {
          AppendQuotedJsonPathString(n.string_val, &suffix);
        }
        stack.push_back(FormatWorkItem::MakeText(std::move(suffix)));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      }
      case JsonPathOp::ANY_KEY:
        stack.push_back(FormatWorkItem::MakeText(".*"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::ANY_ARRAY:
        stack.push_back(FormatWorkItem::MakeText("[*]"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::INDEX_ARRAY:
        stack.push_back(FormatWorkItem::MakeText("]"));
        for (uint32_t rev = n.sub_count; rev > 0; --rev) {
          const uint32_t i = rev - 1;
          const JsonPathSubscript& sub = impl.subscripts[n.sub_begin + i];
          if (sub.to_idx != kInvalidNodeIdx) {
            stack.push_back(FormatWorkItem::MakeNode(sub.to_idx, 0));
            stack.push_back(FormatWorkItem::MakeText(" to "));
          }
          stack.push_back(FormatWorkItem::MakeNode(sub.from_idx, 0));
          if (i > 0) {
            stack.push_back(FormatWorkItem::MakeText(","));
          }
        }
        stack.push_back(FormatWorkItem::MakeText("["));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::ANY: {
        std::string suffix = ".**";
        const bool is_default_all =
            (!n.any_min_is_last && n.any_min_level == 0 && n.any_max_is_last);
        if (!is_default_all) {
          suffix.push_back('{');
          suffix +=
              n.any_min_is_last ? "last" : std::to_string(n.any_min_level);
          const bool same_bounds = (n.any_min_is_last == n.any_max_is_last &&
                                    n.any_min_level == n.any_max_level);
          if (!same_bounds) {
            suffix += " to ";
            suffix +=
                n.any_max_is_last ? "last" : std::to_string(n.any_max_level);
          }
          suffix.push_back('}');
        }
        stack.push_back(FormatWorkItem::MakeText(std::move(suffix)));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      }
      case JsonPathOp::FILTER:
        stack.push_back(FormatWorkItem::MakeText(")"));
        stack.push_back(FormatWorkItem::MakeNode(n.right, 0));
        stack.push_back(FormatWorkItem::MakeText("?("));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;

      case JsonPathOp::METHOD_TYPE:
        stack.push_back(FormatWorkItem::MakeText(".type()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_SIZE:
        stack.push_back(FormatWorkItem::MakeText(".size()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_DOUBLE:
        stack.push_back(FormatWorkItem::MakeText(".double()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_CEILING:
        stack.push_back(FormatWorkItem::MakeText(".ceiling()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_FLOOR:
        stack.push_back(FormatWorkItem::MakeText(".floor()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_ABS:
        stack.push_back(FormatWorkItem::MakeText(".abs()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_KEYVALUE:
        stack.push_back(FormatWorkItem::MakeText(".keyvalue()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_DATETIME: {
        std::string suffix = ".datetime(";
        if (n.aux_idx != kInvalidNodeIdx) {
          AppendQuotedJsonPathString(
              impl.datetime_templates[n.aux_idx].template_text, &suffix);
        }
        suffix.push_back(')');
        stack.push_back(FormatWorkItem::MakeText(std::move(suffix)));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      }
      case JsonPathOp::METHOD_STRING:
        stack.push_back(FormatWorkItem::MakeText(".string()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_BIGINT:
        stack.push_back(FormatWorkItem::MakeText(".bigint()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_INTEGER:
        stack.push_back(FormatWorkItem::MakeText(".integer()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_NUMBER:
        stack.push_back(FormatWorkItem::MakeText(".number()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_BOOLEAN:
        stack.push_back(FormatWorkItem::MakeText(".boolean()"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      case JsonPathOp::METHOD_DECIMAL: {
        std::string suffix = ".decimal(";
        if (n.has_dec_prec) {
          suffix += std::to_string(n.dec_prec);
          if (n.has_dec_scale) {
            suffix.push_back(',');
            suffix += std::to_string(n.dec_scale);
          }
        }
        suffix.push_back(')');
        stack.push_back(FormatWorkItem::MakeText(std::move(suffix)));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 9));
        break;
      }

      case JsonPathOp::PLUS:
        stack.push_back(FormatWorkItem::MakeNode(n.left, 8));
        stack.push_back(FormatWorkItem::MakeText("+"));
        break;
      case JsonPathOp::MINUS:
        stack.push_back(FormatWorkItem::MakeNode(n.left, 8));
        stack.push_back(FormatWorkItem::MakeText("-"));
        break;
      case JsonPathOp::ADD:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 7));
        stack.push_back(FormatWorkItem::MakeText(" + "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 6));
        break;
      case JsonPathOp::SUB:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 7));
        stack.push_back(FormatWorkItem::MakeText(" - "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 6));
        break;
      case JsonPathOp::MUL:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 8));
        stack.push_back(FormatWorkItem::MakeText(" * "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 7));
        break;
      case JsonPathOp::DIV:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 8));
        stack.push_back(FormatWorkItem::MakeText(" / "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 7));
        break;
      case JsonPathOp::MOD:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 8));
        stack.push_back(FormatWorkItem::MakeText(" % "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 7));
        break;

      case JsonPathOp::AND:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 2));
        stack.push_back(FormatWorkItem::MakeText(" && "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 2));
        break;
      case JsonPathOp::OR:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 1));
        stack.push_back(FormatWorkItem::MakeText(" || "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 1));
        break;
      case JsonPathOp::NOT:
        stack.push_back(FormatWorkItem::MakeText(")"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 0));
        stack.push_back(FormatWorkItem::MakeText("!("));
        break;
      case JsonPathOp::IS_UNKNOWN:
        stack.push_back(FormatWorkItem::MakeText(") is unknown"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 0));
        stack.push_back(FormatWorkItem::MakeText("("));
        break;
      case JsonPathOp::EXISTS:
        stack.push_back(FormatWorkItem::MakeText(")"));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 0));
        stack.push_back(FormatWorkItem::MakeText("exists ("));
        break;
      case JsonPathOp::EQ:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" == "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::NEQ:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" != "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::LT:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" < "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::LTE:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" <= "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::GT:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" > "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::GTE:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" >= "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::STARTS_WITH:
        stack.push_back(FormatWorkItem::MakeNode(n.right, 6));
        stack.push_back(FormatWorkItem::MakeText(" starts with "));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      case JsonPathOp::LIKE_REGEX: {
        const CompiledRegexEntry& re = impl.regexes[n.aux_idx];
        std::string suffix = " like_regex ";
        AppendQuotedJsonPathString(re.pattern, &suffix);
        if (!re.flags_text.empty()) {
          suffix += " flag ";
          AppendQuotedJsonPathString(re.flags_text, &suffix);
        }
        stack.push_back(FormatWorkItem::MakeText(std::move(suffix)));
        stack.push_back(FormatWorkItem::MakeNode(n.left, 5));
        break;
      }
    }

    if (need_parens) {
      stack.push_back(FormatWorkItem::MakeText("("));
    }
  }
}

}  // namespace

Result<std::shared_ptr<const CompiledJsonPath>> ParseJsonPath(
    std::string_view raw) {
  JsonPathLexer lexer(raw);
  auto tokens_res = lexer.Tokenize();
  if (!tokens_res.ok()) {
    return tokens_res.status();
  }
  JsonPathParser parser(std::move(tokens_res).value());
  return parser.Parse();
}

std::string FormatCanonicalJsonPath(const CompiledJsonPath& path) {
  std::string out;
  if (path.is_strict()) {
    out += "strict ";
  }
  FormatNodeIterative(path.impl(), path.impl().root_idx, &out);
  return out;
}

Result<std::string> ParseAndCanonicalizeJsonPath(std::string_view raw) {
  auto parsed = ParseJsonPath(raw);
  if (!parsed.ok()) {
    return parsed.status();
  }
  return FormatCanonicalJsonPath(*parsed.value());
}

}  // namespace rocksql::jsonpath
