// =============================================================================
// common/types/value_composite.cpp — PostgreSQL `ARRAY` & `STRUCT` Text I/O
// =============================================================================
//
// Implements recursive PostgreSQL wire-text formatters (`{...}`, `(...)`) and
// depth-guarded parsers for nested `ARRAY<T>` and `STRUCT<...>` values.
// =============================================================================

#include "common/types/value_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

using value_detail::EqualsIgnoreCaseAscii;
using value_detail::IsAsciiWhitespace;
using value_detail::TrimAsciiWhitespace;

// Dispatches recursive text parsing to array, struct, or scalar `Value` I/O
// while threading the current nesting depth to guard against hostile inputs.
Result<Value> ParseCompositeTextRec(const LogicalType& type,
                                    std::string_view text, uint8_t depth,
                                    const TimeZoneSpec* tz) {
  if (type.id == TypeId::ARRAY) {
    return value_detail::ParseArrayTextRec(type, text, depth, tz);
  }
  if (type.id == TypeId::STRUCT) {
    return value_detail::ParseStructTextRec(type, text, depth, tz);
  }
  return Value::ParseFromText(type, text, tz);
}

}  // namespace

namespace value_detail {

// Formats a non-null `ARRAY<T>` value in PostgreSQL `{...}` wire text syntax.
std::string FormatArrayPgText(const std::vector<Value>& elems,
                              const TimeZoneSpec* tz) {
  std::string out;
  out.push_back('{');

  for (size_t i = 0; i < elems.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }

    const Value& elem = elems[i];
    if (elem.IsNull()) {
      out.append("NULL");
      continue;
    }

    if (elem.Type().id == TypeId::ARRAY) {
      // Nested sub-arrays emit unquoted `{...}` per PostgreSQL `array_out`.
      out.append(elem.ToPgText(tz));
      continue;
    }

    const std::string raw = elem.ToPgText(tz);
    bool needs_quote = raw.empty() || EqualsIgnoreCaseAscii(raw, "null");
    if (!needs_quote) {
      for (unsigned char ch : raw) {
        if (ch <= ' ' || ch == '{' || ch == '}' || ch == ',' || ch == '"' ||
            ch == '\\' || ch == '(' || ch == ')') {
          needs_quote = true;
          break;
        }
      }
    }

    if (!needs_quote) {
      out.append(raw);
    } else {
      out.push_back('"');
      for (char ch : raw) {
        if (ch == '"' || ch == '\\') {
          out.push_back('\\');
        }
        out.push_back(ch);
      }
      out.push_back('"');
    }
  }

  out.push_back('}');
  return out;
}

// Formats a non-null `STRUCT` (`RECORD`) value in PostgreSQL `(...)` syntax.
std::string FormatStructPgText(const std::vector<Value>& fields,
                               const TimeZoneSpec* tz) {
  std::string out;
  out.push_back('(');

  for (size_t i = 0; i < fields.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }

    const Value& f = fields[i];
    if (f.IsNull()) {
      // PostgreSQL `record_out` represents NULL fields as empty between commas.
      continue;
    }

    const std::string raw = f.ToPgText(tz);
    bool needs_quote = raw.empty();
    if (!needs_quote) {
      for (unsigned char ch : raw) {
        if (ch <= ' ' || ch == '(' || ch == ')' || ch == ',' || ch == '"' ||
            ch == '\\') {
          needs_quote = true;
          break;
        }
      }
    }

    if (!needs_quote) {
      out.append(raw);
    } else {
      out.push_back('"');
      for (char ch : raw) {
        if (ch == '"') {
          out.append("\"\"");
        } else if (ch == '\\') {
          out.append("\\\\");
        } else {
          out.push_back(ch);
        }
      }
      out.push_back('"');
    }
  }

  out.push_back(')');
  return out;
}

Result<Value> ParseArrayTextRec(const LogicalType& array_type,
                                std::string_view raw, uint8_t depth,
                                const TimeZoneSpec* tz) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "array literal exceeds maximum nesting depth");
  }

  std::string_view s = TrimAsciiWhitespace(raw);

  // Skip optional PostgreSQL explicit dimension header `[lo:hi]...=`.
  if (!s.empty() && s.front() == '[') {
    size_t pos = 0;
    while (pos < s.size() && s[pos] == '[') {
      const size_t close = s.find(']', pos + 1);
      if (close == std::string_view::npos) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }
      pos = close + 1;
    }
    if (pos >= s.size() || s[pos] != '=') {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed array literal: \"" + std::string(raw) + "\"");
    }
    s = TrimAsciiWhitespace(s.substr(pos + 1));
  }

  if (s.size() < 2 || s.front() != '{' || s.back() != '}') {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "malformed array literal: \"" + std::string(raw) + "\"");
  }

  const LogicalType& elem_type = array_type.ArrayElemType();
  const std::string_view inner = s.substr(1, s.size() - 2);
  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < inner.size() && IsAsciiWhitespace(inner[pos])) {
      ++pos;
    }
  };

  skip_ws();
  std::vector<Value> elems;
  if (pos == inner.size()) {
    return Value::MakeArray(array_type, std::move(elems));
  }

  while (true) {
    skip_ws();
    if (pos >= inner.size() || inner[pos] == ',') {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed array literal: \"" + std::string(raw) + "\"");
    }

    if (inner[pos] == '{') {
      if (elem_type.id != TypeId::ARRAY) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: unexpected nested '{' for " +
                array_type.Name());
      }

      const size_t start = pos;
      int brace_depth = 0;
      bool in_quotes = false;
      bool escaped = false;
      while (pos < inner.size()) {
        const char ch = inner[pos++];
        if (in_quotes) {
          if (escaped) {
            escaped = false;
          } else if (ch == '\\') {
            escaped = true;
          } else if (ch == '"') {
            in_quotes = false;
          }
          continue;
        }
        if (ch == '\\') {
          if (pos < inner.size()) {
            ++pos;
          }
          continue;
        }
        if (ch == '"') {
          in_quotes = true;
        } else if (ch == '{') {
          ++brace_depth;
        } else if (ch == '}') {
          --brace_depth;
          if (brace_depth == 0) {
            break;
          }
        }
      }

      if (brace_depth != 0 || in_quotes) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }

      auto sub = ParseArrayTextRec(elem_type, inner.substr(start, pos - start),
                                   static_cast<uint8_t>(depth + 1), tz);
      if (!sub.ok()) {
        return sub.status();
      }
      elems.push_back(std::move(sub).value());
    } else if (inner[pos] == '"') {
      ++pos;
      std::string unescaped;
      bool closed = false;
      while (pos < inner.size()) {
        const char ch = inner[pos++];
        if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed array literal: \"" + std::string(raw) + "\"");
          }
          unescaped.push_back(inner[pos++]);
        } else if (ch == '"') {
          closed = true;
          break;
        } else {
          unescaped.push_back(ch);
        }
      }

      if (!closed) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }

      auto parsed = ParseCompositeTextRec(elem_type, unescaped,
                                          static_cast<uint8_t>(depth + 1), tz);
      if (!parsed.ok()) {
        return parsed.status();
      }
      elems.push_back(std::move(parsed).value());
    } else {
      std::string token;
      size_t trimmed_len = 0;
      bool saw_escape = false;
      while (pos < inner.size() && inner[pos] != ',') {
        const char ch = inner[pos++];
        if (ch == '{' || ch == '}' || ch == '"') {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "malformed array literal: \"" + std::string(raw) + "\"");
        }
        if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed array literal: \"" + std::string(raw) + "\"");
          }
          token.push_back(inner[pos++]);
          trimmed_len = token.size();
          saw_escape = true;
        } else {
          token.push_back(ch);
          if (!IsAsciiWhitespace(ch)) {
            trimmed_len = token.size();
          }
        }
      }

      // Trim only trailing UNESCAPED ASCII whitespace so `'{a\ }'` preserves
      // its escaped space while `'{a  , b}'` strips delimiter padding.
      token.resize(trimmed_len);
      if (token.empty()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }

      if (!saw_escape && EqualsIgnoreCaseAscii(token, "null")) {
        elems.push_back(Value::Null(elem_type));
      } else {
        auto parsed = ParseCompositeTextRec(
            elem_type, token, static_cast<uint8_t>(depth + 1), tz);
        if (!parsed.ok()) {
          return parsed.status();
        }
        elems.push_back(std::move(parsed).value());
      }
    }

    skip_ws();
    if (pos == inner.size()) {
      break;
    }
    if (inner[pos] != ',') {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed array literal: \"" + std::string(raw) + "\"");
    }
    ++pos;
  }

  return Value::MakeArray(array_type, std::move(elems));
}

Result<Value> ParseStructTextRec(const LogicalType& struct_type,
                                 std::string_view raw, uint8_t depth,
                                 const TimeZoneSpec* tz) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "composite literal exceeds maximum nesting depth");
  }

  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.size() < 2 || s.front() != '(' || s.back() != ')') {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "malformed record literal: \"" + std::string(raw) + "\"");
  }

  const auto& field_defs = struct_type.StructFields();
  const std::string_view inner = s.substr(1, s.size() - 2);
  if (field_defs.empty()) {
    if (!inner.empty()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "malformed record literal: too many columns in \"" +
                               std::string(raw) + "\"");
    }
    return Value::MakeStruct(struct_type, {});
  }

  std::vector<Value> values;
  values.reserve(field_defs.size());
  size_t pos = 0;

  for (size_t idx = 0; idx < field_defs.size(); ++idx) {
    const LogicalType& ftype = field_defs[idx].type;

    if (pos == inner.size()) {
      // Trailing empty field after final comma, e.g. `(1,)` -> field 1 is NULL.
      values.push_back(Value::Null(ftype));
      if (idx + 1 != field_defs.size()) {
        return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                             "malformed record literal: too few columns in \"" +
                                 std::string(raw) + "\"");
      }
      break;
    }

    if (inner[pos] == ',') {
      // Unquoted empty token -> SQL NULL.
      values.push_back(Value::Null(ftype));
      if (idx + 1 == field_defs.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: too many columns in \"" +
                std::string(raw) + "\"");
      }
      ++pos;
      continue;
    }

    bool was_quoted = false;
    std::string token;
    if (inner[pos] == '"') {
      was_quoted = true;
      ++pos;
      bool closed = false;
      while (pos < inner.size()) {
        const char ch = inner[pos++];
        if (ch == '"') {
          if (pos < inner.size() && inner[pos] == '"') {
            token.push_back('"');
            ++pos;
          } else {
            closed = true;
            break;
          }
        } else if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed record literal: \"" + std::string(raw) + "\"");
          }
          token.push_back(inner[pos++]);
        } else {
          token.push_back(ch);
        }
      }
      if (!closed) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: \"" + std::string(raw) + "\"");
      }
    } else {
      while (pos < inner.size() && inner[pos] != ',') {
        const char ch = inner[pos++];
        if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed record literal: \"" + std::string(raw) + "\"");
          }
          token.push_back(inner[pos++]);
        } else {
          token.push_back(ch);
        }
      }
    }

    if (!was_quoted && token.empty()) {
      values.push_back(Value::Null(ftype));
    } else {
      auto parsed = ParseCompositeTextRec(ftype, token,
                                          static_cast<uint8_t>(depth + 1), tz);
      if (!parsed.ok()) {
        return parsed.status();
      }
      values.push_back(std::move(parsed).value());
    }

    if (idx + 1 < field_defs.size()) {
      if (pos >= inner.size() || inner[pos] != ',') {
        return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                             "malformed record literal: too few columns in \"" +
                                 std::string(raw) + "\"");
      }
      ++pos;
    } else {
      if (pos != inner.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: too many columns in \"" +
                std::string(raw) + "\"");
      }
    }
  }

  return Value::MakeStruct(struct_type, std::move(values));
}

}  // namespace value_detail

}  // namespace rocksql
