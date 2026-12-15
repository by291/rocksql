#pragma once

// =============================================================================
// common/base/sql_ident.hpp — PostgreSQL Qualified Identifier Parsing Helpers
// =============================================================================
//
// Centralizes PostgreSQL `[schema.]name` identifier parsing (ASCII whitespace
// trimming, `"..."` double-quote unescaping `""` -> `"`, and ASCII lowercase
// folding for unquoted segments) shared by `binder` (`regclass` literals) and
// `function` (`nextval` / `currval` / `setval` sequence resolution).
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <cstddef>
#include <string>
#include <string_view>

namespace rocksql {

// Splits an optional `[schema.]name` identifier string according to PostgreSQL
// quoting and case-folding rules:
//   - Trims leading/trailing ASCII whitespace around the full string and
//     around each dot-separated segment.
//   - Unquotes `"..."` segments (unescaping `""` -> `"`) without case folding.
//   - Folds unquoted ASCII letters `A..Z` to lowercase.
//   - Leaves `*schema_out` empty when no dot qualifier is present so callers
//     can resolve unqualified names through the active `search_path`.
//   - Returns `false` on empty input, unclosed double quotes, empty segments,
//     or more than one unquoted `.` separator (`a.b.c`).
[[nodiscard]] inline bool ParseQualifiedIdentifier(std::string_view raw,
                                                   std::string* schema_out,
                                                   std::string* name_out) {
  if (schema_out == nullptr || name_out == nullptr) {
    return false;
  }

  auto trim_ws = [](std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
      sv.remove_prefix(1);
    }

    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
      sv.remove_suffix(1);
    }

    return sv;
  };

  auto parse_segment = [](std::string_view seg) -> std::string {
    if (seg.size() >= 2 && seg.front() == '"' && seg.back() == '"') {
      seg.remove_prefix(1);
      seg.remove_suffix(1);

      std::string out;
      out.reserve(seg.size());
      for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '"' && i + 1 < seg.size() && seg[i + 1] == '"') {
          out.push_back('"');
          ++i;
        } else {
          out.push_back(seg[i]);
        }
      }

      return out;
    }

    std::string out;
    out.reserve(seg.size());
    for (char ch : seg) {
      out.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a')
                                             : ch);
    }

    return out;
  };

  raw = trim_ws(raw);
  if (raw.empty()) {
    return false;
  }

  bool in_quotes = false;
  size_t dot_pos = std::string_view::npos;
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '"') {
      if (in_quotes && i + 1 < raw.size() && raw[i + 1] == '"') {
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (raw[i] == '.' && !in_quotes) {
      if (dot_pos != std::string_view::npos) {
        return false;
      }
      dot_pos = i;
    }
  }

  if (in_quotes) {
    return false;
  }

  if (dot_pos == std::string_view::npos) {
    const std::string parsed_name = parse_segment(raw);
    if (parsed_name.empty()) {
      return false;
    }

    schema_out->clear();
    *name_out = parsed_name;
    return true;
  }

  const std::string_view schema_seg = trim_ws(raw.substr(0, dot_pos));
  const std::string_view name_seg = trim_ws(raw.substr(dot_pos + 1));
  if (schema_seg.empty() || name_seg.empty()) {
    return false;
  }

  const std::string parsed_schema = parse_segment(schema_seg);
  const std::string parsed_name = parse_segment(name_seg);
  if (parsed_schema.empty() || parsed_name.empty()) {
    return false;
  }

  *schema_out = parsed_schema;
  *name_out = parsed_name;
  return true;
}

}  // namespace rocksql
