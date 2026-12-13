// =============================================================================
// server/copy/copy_options.cpp — COPY Option Parsing & Canonical Path Sandbox
// =============================================================================

#include "server/copy/copy_options.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>

namespace rocksql::copy {
namespace {

namespace fs = std::filesystem;

std::string ToLowerAscii(std::string_view sv) {
  std::string out(sv);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return out;
}

// Parses a PostgreSQL `defGetBoolean`-compatible COPY boolean option:
//   - `NONE` (`WITH (HEADER)` or legacy `HEADER`) -> `true`
//   - `BOOL` -> `bool_val`
//   - `INT` (`0` / `1`) -> `int_val != 0`
//   - `STRING` (`true`/`false`/`on`/`off`/`1`/`0`, case-insensitive)
Result<bool> ParseCopyBool(const ast::CopyOption& opt) {
  using VK = ast::CopyOption::ValueKind;
  switch (opt.kind) {
    case VK::NONE:
      return true;
    case VK::BOOL:
      return opt.bool_val;
    case VK::INT:
      if (opt.int_val == 0) {
        return false;
      }
      if (opt.int_val == 1) {
        return true;
      }
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "{} requires a Boolean value", opt.name);
    case VK::STRING: {
      const std::string low = ToLowerAscii(opt.str_val);
      if (low == "true" || low == "t" || low == "on" || low == "1" ||
          low == "yes") {
        return true;
      }
      if (low == "false" || low == "f" || low == "off" || low == "0" ||
          low == "no") {
        return false;
      }
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "{} requires a Boolean value, got '{}'", opt.name,
                            opt.str_val);
    }
    case VK::STAR:
    case VK::IDENT_LIST:
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "{} requires a Boolean value", opt.name);
  }
  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "{} requires a Boolean value", opt.name);
}

// Validates an Excel worksheet name per ECMA-376 / Excel rules (1..31 chars,
// cannot contain `[ ] : * ? / \`, cannot start or end with `'`).
Status ValidateExcelSheetName(std::string_view name) {
  if (name.empty() || name.size() > 31u) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "XLSX SHEET name must be between 1 and 31 characters long");
  }
  if (name.front() == '\'' || name.back() == '\'') {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "XLSX SHEET name cannot start or end with apostrophe");
  }
  for (char ch : name) {
    if (ch == '[' || ch == ']' || ch == ':' || ch == '*' || ch == '?' ||
        ch == '/' || ch == '\\' || ch == '\0') {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "XLSX SHEET name '{}' contains disallowed character '{}'", name, ch);
    }
  }
  return Status::Ok();
}

// Returns true iff every path component of `canon_root` matches the leading
// components of `canon_candidate` (prevents `/data/imports_evil` from matching
// `/data/imports`).
bool IsPathWithinRoot(const fs::path& canon_root,
                      const fs::path& canon_candidate) {
  auto root_it = canon_root.begin();
  auto cand_it = canon_candidate.begin();
  for (; root_it != canon_root.end(); ++root_it, ++cand_it) {
    if (cand_it == canon_candidate.end() || *root_it != *cand_it) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool AsciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    if (std::tolower(ca) != std::tolower(cb)) {
      return false;
    }
  }
  return true;
}

std::string_view CopyFormatName(CopyFormat fmt) noexcept {
  switch (fmt) {
    case CopyFormat::TEXT:
      return "text";
    case CopyFormat::CSV:
      return "csv";
    case CopyFormat::JSONL:
      return "jsonl";
    case CopyFormat::XLSX:
      return "xlsx";
  }
  return "text";
}

std::optional<CopyFormat> InferCopyFormatFromFilename(
    std::string_view filename) noexcept {
  const fs::path p(filename);
  const std::string ext = ToLowerAscii(p.extension().string());
  if (ext == ".csv") {
    return CopyFormat::CSV;
  }
  if (ext == ".tsv" || ext == ".txt") {
    return CopyFormat::TEXT;
  }
  if (ext == ".jsonl" || ext == ".ndjson") {
    return CopyFormat::JSONL;
  }
  if (ext == ".xlsx") {
    return CopyFormat::XLSX;
  }
  return std::nullopt;
}

Result<CopyOptions> ParseCopyOptions(const ast::CopyStmt& stmt) {
  if (stmt.is_program) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "COPY ... PROGRAM is disabled in RockSQL for security");
  }

  CopyOptions out;
  bool format_specified = false;
  bool header_specified = false;
  bool delimiter_specified = false;
  bool null_specified = false;
  bool quote_specified = false;
  bool escape_specified = false;
  bool sheet_specified = false;
  bool on_error_specified = false;
  bool force_quote_specified = false;
  bool force_not_null_specified = false;
  bool force_null_specified = false;

  std::unordered_set<std::string> seen_opts;

  // Pass 1: resolve `FORMAT` first so defaults for `DELIMITER`, `NULL`, and
  // `HEADER` depend deterministically on the final format regardless of option
  // ordering in `WITH (...)`.
  for (const ast::CopyOption& opt : stmt.options) {
    if (opt.name == "format") {
      if (format_specified) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant COPY FORMAT options");
      }
      if (opt.kind != ast::CopyOption::ValueKind::STRING) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY FORMAT requires a format name");
      }
      const std::string fmt_low = ToLowerAscii(opt.str_val);
      if (fmt_low == "text") {
        out.format = CopyFormat::TEXT;
      } else if (fmt_low == "csv") {
        out.format = CopyFormat::CSV;
      } else if (fmt_low == "jsonl" || fmt_low == "ndjson") {
        out.format = CopyFormat::JSONL;
      } else if (fmt_low == "xlsx" || fmt_low == "excel") {
        out.format = CopyFormat::XLSX;
      } else if (fmt_low == "binary") {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "COPY FORMAT binary is not supported; use text, csv, jsonl, or "
            "xlsx");
      } else {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "COPY format '{}' not recognized", opt.str_val);
      }
      format_specified = true;
    }
  }

  // If `FORMAT` was omitted and a filename was supplied, infer format from
  // file extension (`.csv`, `.tsv`/`.txt`, `.jsonl`/`.ndjson`, `.xlsx`).
  if (!format_specified && stmt.filename.has_value()) {
    if (const auto inferred = InferCopyFormatFromFilename(*stmt.filename);
        inferred.has_value()) {
      out.format = *inferred;
    }
  }

  // Apply format-specific defaults before Pass 2 overrides.
  switch (out.format) {
    case CopyFormat::TEXT:
      out.header = CopyHeaderMode::NONE;
      out.delimiter = '\t';
      out.null_str = "\\N";
      break;
    case CopyFormat::CSV:
      out.header = CopyHeaderMode::NONE;
      out.delimiter = ',';
      out.null_str = "";
      out.quote = '"';
      out.escape = '"';
      break;
    case CopyFormat::JSONL:
      out.header = CopyHeaderMode::NONE;
      break;
    case CopyFormat::XLSX:
      // Spreadsheets conventionally include column names on row 1 for both
      // export and import unless the user explicitly specifies `HEADER false`.
      out.header = CopyHeaderMode::TRUE;
      break;
  }

  // Pass 2: parse and validate every remaining option.
  for (const ast::CopyOption& opt : stmt.options) {
    if (!seen_opts.insert(opt.name).second) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "conflicting or redundant COPY option '{}'",
                            opt.name);
    }

    if (opt.name == "format") {
      continue;
    }

    if (opt.name == "header") {
      header_specified = true;
      if (opt.kind == ast::CopyOption::ValueKind::STRING &&
          AsciiEqualsIgnoreCase(opt.str_val, "match")) {
        if (!stmt.is_from) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "COPY HEADER 'match' is only supported in COPY FROM");
        }
        out.header = CopyHeaderMode::MATCH;
      } else {
        auto b_res = ParseCopyBool(opt);
        if (!b_res.ok()) {
          return b_res.status();
        }
        out.header =
            b_res.value() ? CopyHeaderMode::TRUE : CopyHeaderMode::NONE;
      }
      continue;
    }

    if (opt.name == "delimiter") {
      delimiter_specified = true;
      if (opt.kind != ast::CopyOption::ValueKind::STRING ||
          opt.str_val.size() != 1u) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "COPY delimiter must be a single one-byte character");
      }
      const char d = opt.str_val[0];
      if (d == '\r' || d == '\n' || d == '\0' ||
          static_cast<unsigned char>(d) >= 0x80u) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY delimiter must be a single ASCII character "
                             "other than newline, carriage return, or NUL");
      }
      out.delimiter = d;
      continue;
    }

    if (opt.name == "null") {
      null_specified = true;
      if (opt.kind != ast::CopyOption::ValueKind::STRING) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY NULL requires a string argument");
      }
      if (opt.str_val.find('\r') != std::string::npos ||
          opt.str_val.find('\n') != std::string::npos) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "COPY NULL representation cannot use newline or carriage return");
      }
      out.null_str = opt.str_val;
      continue;
    }

    if (opt.name == "quote") {
      quote_specified = true;
      if (opt.kind != ast::CopyOption::ValueKind::STRING ||
          opt.str_val.size() != 1u) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY quote must be a single one-byte character");
      }
      const char q = opt.str_val[0];
      if (q == '\r' || q == '\n') {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY quote cannot be newline or carriage return");
      }
      out.quote = q;
      continue;
    }

    if (opt.name == "escape") {
      escape_specified = true;
      if (opt.kind != ast::CopyOption::ValueKind::STRING ||
          opt.str_val.size() != 1u) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY escape must be a single one-byte character");
      }
      const char e = opt.str_val[0];
      if (e == '\r' || e == '\n') {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "COPY escape cannot be newline or carriage return");
      }
      out.escape = e;
      continue;
    }

    if (opt.name == "force_quote") {
      force_quote_specified = true;
      if (stmt.is_from) {
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "COPY FORCE_QUOTE cannot be used with COPY FROM");
      }
      if (opt.kind == ast::CopyOption::ValueKind::STAR) {
        out.force_quote_all = true;
      } else if (opt.kind == ast::CopyOption::ValueKind::IDENT_LIST) {
        out.force_quote_cols = opt.ident_list;
      } else {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY FORCE_QUOTE requires * or a column list");
      }
      continue;
    }

    if (opt.name == "force_not_null") {
      force_not_null_specified = true;
      if (!stmt.is_from) {
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "COPY FORCE_NOT_NULL cannot be used with COPY TO");
      }
      if (opt.kind == ast::CopyOption::ValueKind::STAR) {
        out.force_not_null_all = true;
      } else if (opt.kind == ast::CopyOption::ValueKind::IDENT_LIST) {
        out.force_not_null_cols = opt.ident_list;
      } else {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY FORCE_NOT_NULL requires * or a column list");
      }
      continue;
    }

    if (opt.name == "force_null") {
      force_null_specified = true;
      if (!stmt.is_from) {
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "COPY FORCE_NULL cannot be used with COPY TO");
      }
      if (opt.kind == ast::CopyOption::ValueKind::STAR) {
        out.force_null_all = true;
      } else if (opt.kind == ast::CopyOption::ValueKind::IDENT_LIST) {
        out.force_null_cols = opt.ident_list;
      } else {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY FORCE_NULL requires * or a column list");
      }
      continue;
    }

    if (opt.name == "sheet") {
      sheet_specified = true;
      if (opt.kind == ast::CopyOption::ValueKind::STRING) {
        if (Status st = ValidateExcelSheetName(opt.str_val); !st.ok()) {
          return st;
        }
        out.sheet_name = opt.str_val;
      } else if (opt.kind == ast::CopyOption::ValueKind::INT) {
        if (!stmt.is_from) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "COPY TO FORMAT xlsx requires SHEET to be a sheet name string");
        }
        if (opt.int_val < 1) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "COPY XLSX SHEET index must be a positive 1-based integer");
        }
        out.sheet_index = opt.int_val;
      } else {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "COPY SHEET requires a worksheet name string or 1-based index");
      }
      continue;
    }

    if (opt.name == "on_error") {
      on_error_specified = true;
      if (!stmt.is_from) {
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "COPY ON_ERROR cannot be used with COPY TO");
      }
      if (opt.kind != ast::CopyOption::ValueKind::STRING) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY ON_ERROR requires 'stop' or 'ignore'");
      }
      const std::string mode = ToLowerAscii(opt.str_val);
      if (mode == "stop") {
        out.on_error = CopyOnError::STOP;
      } else if (mode == "ignore") {
        out.on_error = CopyOnError::IGNORE;
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "COPY ON_ERROR '{}' not recognized; expected 'stop' or 'ignore'",
            opt.str_val);
      }
      continue;
    }

    if (opt.name == "encoding") {
      if (opt.kind != ast::CopyOption::ValueKind::STRING) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "COPY ENCODING requires a string argument");
      }
      const std::string enc = ToLowerAscii(opt.str_val);
      if (enc != "utf8" && enc != "utf-8") {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "COPY ENCODING '{}' is not supported; RockSQL supports UTF8",
            opt.str_val);
      }
      continue;
    }

    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "COPY option '{}' not recognized", opt.name);
  }

  // Pass 3: cross-option format compatibility checks.
  if (out.format == CopyFormat::CSV && !escape_specified) {
    out.escape = out.quote;
  }

  if (out.format == CopyFormat::TEXT && out.delimiter == '\\') {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "COPY delimiter cannot be \"\\\"");
  }

  if (out.format != CopyFormat::CSV) {
    if (quote_specified || escape_specified || force_quote_specified ||
        force_not_null_specified || force_null_specified) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "COPY QUOTE, ESCAPE, FORCE_QUOTE, FORCE_NOT_NULL, and FORCE_NULL "
          "are only supported in CSV format");
    }
  } else {
    if (out.delimiter == out.quote) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "COPY delimiter and quote must be different");
    }
    if (out.delimiter == out.escape) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "COPY delimiter and escape must be different");
    }
  }

  if (out.format == CopyFormat::JSONL) {
    if (delimiter_specified || null_specified || header_specified ||
        sheet_specified) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "COPY FORMAT jsonl does not support DELIMITER, NULL, HEADER, or "
          "SHEET options");
    }
  }

  if (out.format == CopyFormat::XLSX) {
    if (delimiter_specified || null_specified) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "COPY FORMAT xlsx does not support DELIMITER or NULL options");
    }
  } else {
    if (sheet_specified) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "COPY SHEET is only supported in XLSX format");
    }
  }

  if (out.format == CopyFormat::TEXT && out.header == CopyHeaderMode::MATCH) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "COPY HEADER 'match' is only supported in CSV and XLSX formats");
  }

  (void)on_error_specified;
  return out;
}

Result<fs::path> ResolveAndValidateCopyPath(std::string_view allowed_dir,
                                            std::string_view requested_path,
                                            bool is_from) {
  if (allowed_dir.empty()) {
    return Status::Error(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "server-side COPY to/from file is disabled; use COPY ... FROM STDIN / "
        "TO STDOUT (e.g. psql \\copy) or start rocksql-server with "
        "--copy-dir <dir>");
  }

  if (requested_path.empty() ||
      requested_path.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "COPY filename cannot be empty or contain NUL bytes");
  }

  std::error_code ec;
  const fs::path canon_root = fs::canonical(fs::path(allowed_dir), ec);
  if (ec || !fs::is_directory(canon_root, ec)) {
    return Status::Errorf(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "configured COPY directory '{}' does not exist or is not accessible",
        allowed_dir);
  }

  fs::path raw_target(requested_path);
  if (raw_target.is_relative()) {
    raw_target = canon_root / raw_target;
  }

  if (is_from) {
    fs::path canon_target = fs::canonical(raw_target, ec);
    if (ec) {
      return Status::Errorf(SqlState::IO_ERROR,
                            "could not open COPY file '{}' for reading: {}",
                            requested_path, ec.message());
    }
    if (!IsPathWithinRoot(canon_root, canon_target)) {
      return Status::Errorf(
          SqlState::INSUFFICIENT_PRIVILEGE,
          "COPY file path '{}' escapes configured --copy-dir sandbox",
          requested_path);
    }
    if (!fs::is_regular_file(canon_target, ec)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "COPY source '{}' must be a regular file",
                            requested_path);
    }
    return canon_target;
  }

  // `COPY TO '<file>'`: canonicalize parent directory, validate leaf filename,
  // and guard against symlink escapes if the destination already exists.
  const fs::path leaf = raw_target.filename();
  if (leaf.empty() || leaf == "." || leaf == "..") {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "COPY destination '{}' must name a file",
                          requested_path);
  }

  const fs::path parent = raw_target.parent_path();
  const fs::path canon_parent = fs::canonical(parent, ec);
  if (ec || !fs::is_directory(canon_parent, ec)) {
    return Status::Errorf(
        SqlState::IO_ERROR,
        "COPY destination directory for '{}' does not exist: {}",
        requested_path, ec.message());
  }
  if (!IsPathWithinRoot(canon_root, canon_parent)) {
    return Status::Errorf(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "COPY file path '{}' escapes configured --copy-dir sandbox",
        requested_path);
  }

  fs::path final_path = canon_parent / leaf;
  const fs::file_status sym_st = fs::symlink_status(final_path, ec);
  if (!ec && fs::exists(sym_st)) {
    if (fs::is_symlink(sym_st)) {
      const fs::path link_target = fs::canonical(final_path, ec);
      if (ec || !IsPathWithinRoot(canon_root, link_target)) {
        return Status::Errorf(
            SqlState::INSUFFICIENT_PRIVILEGE,
            "COPY destination symlink '{}' escapes configured --copy-dir "
            "sandbox",
            requested_path);
      }
    }
    if (fs::is_directory(final_path, ec)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "COPY destination '{}' is a directory",
                            requested_path);
    }
  }

  return final_path;
}

Status ValidateMatchedHeader(std::span<const CopyColumnSpec> columns,
                             std::span<const std::string> header_fields) {
  if (header_fields.size() != columns.size()) {
    return Status::Errorf(
        SqlState::BAD_COPY_FILE_FORMAT,
        "COPY HEADER 'match' failed: header has {} columns, expected {}",
        header_fields.size(), columns.size());
  }
  for (size_t i = 0; i < columns.size(); ++i) {
    if (!AsciiEqualsIgnoreCase(header_fields[i], columns[i].name)) {
      return Status::Errorf(
          SqlState::BAD_COPY_FILE_FORMAT,
          "COPY HEADER 'match' failed at column {}: got '{}', expected '{}'",
          i + 1, header_fields[i], columns[i].name);
    }
  }
  return Status::Ok();
}

}  // namespace rocksql::copy
