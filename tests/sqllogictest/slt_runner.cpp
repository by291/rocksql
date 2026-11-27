// =============================================================================
// tests/sqllogictest/slt_runner.cpp — Embedded sqllogictest Runner
// =============================================================================

#include "slt_runner.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "common/config.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// RAII Isolated Database Directory
// -----------------------------------------------------------------------------

// Creates a unique temporary directory per `RunFile` invocation and removes it
// automatically on scope exit (both on suite success and early failure).
class ScopedTempDbDir {
 public:
  explicit ScopedTempDbDir(const std::filesystem::path& slt_path) {
    static std::atomic<uint64_t> seq{0};
    std::string stem = slt_path.stem().string();
    for (char& ch : stem) {
      const auto uch = static_cast<unsigned char>(ch);
      if (!std::isalnum(uch) && ch != '_' && ch != '-') {
        ch = '_';
      }
    }
    if (stem.empty()) {
      stem = "slt";
    }

    const std::string dir_name =
        "rocksql_slt_" + stem + "_" + std::to_string(::getpid()) + "_" +
        std::to_string(seq.fetch_add(1));

    std::error_code ec;
    std::filesystem::path base_tmp = std::filesystem::temp_directory_path(ec);
    if (ec || base_tmp.empty()) {
      base_tmp = std::filesystem::path("/tmp");
      ec.clear();
    }
    path_ = base_tmp / dir_name;

    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedTempDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ScopedTempDbDir(const ScopedTempDbDir&) = delete;
  ScopedTempDbDir& operator=(const ScopedTempDbDir&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

// -----------------------------------------------------------------------------
// Lexing, Formatting & Validation Helpers
// -----------------------------------------------------------------------------

std::string_view TrimAsciiSpacesAndTabs(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
    sv.remove_suffix(1);
  }
  return sv;
}

std::vector<std::string_view> SplitWhitespaceTokens(std::string_view sv) {
  std::vector<std::string_view> tokens;
  size_t pos = 0;
  while (pos < sv.size()) {
    while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) {
      ++pos;
    }
    if (pos >= sv.size()) {
      break;
    }
    const size_t start = pos;
    while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '\t') {
      ++pos;
    }
    tokens.push_back(sv.substr(start, pos - start));
  }
  return tokens;
}

bool IsBlankLine(std::string_view line) noexcept {
  return TrimAsciiSpacesAndTabs(line).empty();
}

// Terminates expected result blocks without treating a multi-column empty-string
// row such as "\t" as a blank separator line.
bool IsExpectedRowTerminator(std::string_view line) noexcept {
  return line.find_first_not_of(' ') == std::string_view::npos;
}

bool IsCommentLine(std::string_view line) noexcept {
  const std::string_view trimmed = TrimAsciiSpacesAndTabs(line);
  return !trimmed.empty() && trimmed.front() == '#';
}

bool IsValidSqlStateToken(std::string_view token) noexcept {
  if (token.size() != 5) {
    return false;
  }
  for (char ch : token) {
    const bool is_upper = (ch >= 'A' && ch <= 'Z');
    const bool is_digit = (ch >= '0' && ch <= '9');
    if (!is_upper && !is_digit) {
      return false;
    }
  }
  return true;
}

bool IsValidColTypes(std::string_view col_types) noexcept {
  if (col_types.empty()) {
    return false;
  }
  for (char ch : col_types) {
    if (ch != 'I' && ch != 'R' && ch != 'T') {
      return false;
    }
  }
  return true;
}

bool MatchesColTypeLetter(char letter, TypeId type_id) noexcept {
  switch (letter) {
    case 'I':
      return type_id == TypeId::INT4 || type_id == TypeId::INT8;
    case 'R':
      return type_id == TypeId::FLOAT8 || type_id == TypeId::NUMERIC;
    case 'T':
      return type_id == TypeId::TEXT || type_id == TypeId::BOOLEAN ||
             type_id == TypeId::DATE || type_id == TypeId::TIMESTAMP;
    default:
      return false;
  }
}

const char* ExpectedTypeDescription(char letter) noexcept {
  switch (letter) {
    case 'I':
      return "I (INT4/INT8)";
    case 'R':
      return "R (FLOAT8/NUMERIC)";
    case 'T':
      return "T (TEXT/BOOLEAN/DATE/TIMESTAMP)";
    default:
      return "<invalid>";
  }
}

std::string FormatLocation(const std::string& filename, size_t line_no) {
  return filename + ":" + std::to_string(line_no);
}

std::string FormatRowsBlock(const std::vector<std::string>& rows) {
  if (rows.empty()) {
    return "  <0 rows>\n";
  }
  std::ostringstream oss;
  for (size_t i = 0; i < rows.size(); ++i) {
    oss << "  [" << i << "] " << rows[i] << "\n";
  }
  return oss.str();
}

std::string FormatRowValues(const std::vector<Value>& row) {
  std::string out;
  for (size_t c = 0; c < row.size(); ++c) {
    if (c > 0) {
      out.push_back('\t');
    }
    const Value& val = row[c];
    out.append(val.IsNull() ? "NULL" : val.ToPgText());
  }
  return out;
}

Result<std::vector<std::string>> ReadLinesNormalized(
    const std::filesystem::path& slt_path) {
  std::ifstream ifs(slt_path, std::ios::binary);
  if (!ifs.is_open()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SltRunner: unable to open test file: " + slt_path.string());
  }

  std::vector<std::string> lines;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    lines.push_back(std::move(line));
  }
  return lines;
}

}  // namespace

Result<SltSummary> SltRunner::RunFile(const std::filesystem::path& slt_path) {
  auto lines_res = ReadLinesNormalized(slt_path);
  if (!lines_res.ok()) {
    return lines_res.status();
  }
  const std::vector<std::string>& lines = lines_res.value();
  const std::string file_label = slt_path.filename().empty()
                                     ? slt_path.string()
                                     : slt_path.filename().string();

  // Declaration order ensures `session` is destroyed before `db`, and `db` is
  // closed before `temp_dir` cleans up the temporary RocksDB data directory.
  ScopedTempDbDir temp_dir(slt_path);

  DbConfig cfg;
  cfg.data_dir = temp_dir.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  if (!db_res.ok()) {
    return db_res.status();
  }
  std::unique_ptr<Database> db = std::move(db_res).value();
  std::unique_ptr<Session> session = db->CreateSession();

  SltSummary summary;
  size_t line_idx = 0;

  while (line_idx < lines.size()) {
    // Skip blank separator lines and full-line `#` comments between records.
    if (IsBlankLine(lines[line_idx]) || IsCommentLine(lines[line_idx])) {
      ++line_idx;
      continue;
    }

    const size_t directive_line = line_idx + 1;
    const std::vector<std::string_view> tokens =
        SplitWhitespaceTokens(lines[line_idx]);
    ++line_idx;

    if (tokens.empty()) {
      continue;
    }

    // -------------------------------------------------------------------------
    // `halt`
    // -------------------------------------------------------------------------
    if (tokens[0] == "halt") {
      if (tokens.size() != 1) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": unexpected arguments after 'halt' directive");
      }
      return summary;
    }

    // -------------------------------------------------------------------------
    // `statement ok` | `statement error [SQLSTATE]`
    // -------------------------------------------------------------------------
    if (tokens[0] == "statement") {
      bool expect_ok = false;
      std::string expected_sqlstate;

      if (tokens.size() == 2 && tokens[1] == "ok") {
        expect_ok = true;
      } else if (tokens.size() == 2 && tokens[1] == "error") {
        expect_ok = false;
      } else if (tokens.size() == 3 && tokens[1] == "error") {
        expect_ok = false;
        if (!IsValidSqlStateToken(tokens[2])) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              FormatLocation(file_label, directive_line) +
                  ": invalid 5-character SQLSTATE token '" +
                  std::string(tokens[2]) + "'");
        }
        expected_sqlstate = std::string(tokens[2]);
      } else {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": malformed statement directive (expected 'statement ok' or "
                "'statement error [SQLSTATE]')");
      }

      std::string sql;
      while (line_idx < lines.size() && !IsBlankLine(lines[line_idx])) {
        if (!sql.empty()) {
          sql.push_back('\n');
        }
        sql.append(lines[line_idx]);
        ++line_idx;
      }

      if (sql.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": missing SQL body after statement directive");
      }

      auto exec_res = session->Execute(sql);
      ++summary.statements_executed;

      if (expect_ok) {
        if (!exec_res.ok()) {
          const std::string actual_state(
              SqlStateCode(exec_res.status().sql_state()));
          return Status::Error(
              exec_res.status().sql_state(),
              FormatLocation(file_label, directive_line) +
                  ": statement ok failed with SQLSTATE " + actual_state +
                  " (" + exec_res.status().message() + ")\nSQL:\n" + sql);
        }
      } else {
        if (exec_res.ok()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              FormatLocation(file_label, directive_line) +
                  ": expected statement error" +
                  (expected_sqlstate.empty()
                       ? ""
                       : (" [" + expected_sqlstate + "]")) +
                  ", but statement succeeded\nSQL:\n" + sql);
        }

        const std::string actual_state(
            SqlStateCode(exec_res.status().sql_state()));
        if (!expected_sqlstate.empty() && actual_state != expected_sqlstate) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              FormatLocation(file_label, directive_line) +
                  ": SQLSTATE mismatch\nExpected SQLSTATE: " +
                  expected_sqlstate + "\nActual SQLSTATE:   " + actual_state +
                  " (" + exec_res.status().message() + ")\nSQL:\n" + sql);
        }
        ++summary.expected_errors_verified;
      }
      continue;
    }

    // -------------------------------------------------------------------------
    // `query <col_types> [nosort|rowsort]`
    // -------------------------------------------------------------------------
    if (tokens[0] == "query") {
      if (tokens.size() < 2 || tokens.size() > 3) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": malformed query directive (expected 'query <col_types> "
                "[nosort|rowsort]')");
      }

      const std::string_view col_types = tokens[1];
      if (!IsValidColTypes(col_types)) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": invalid query column type specification '" +
                std::string(col_types) + "' (allowed characters: I, R, T)");
      }

      bool rowsort = false;
      if (tokens.size() == 3) {
        if (tokens[2] == "nosort") {
          rowsort = false;
        } else if (tokens[2] == "rowsort") {
          rowsort = true;
        } else {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              FormatLocation(file_label, directive_line) +
                  ": unknown query sort mode '" + std::string(tokens[2]) +
                  "' (expected 'nosort' or 'rowsort')");
        }
      }

      // Read multi-line SQL until `----`. Hitting blank line or EOF first is a
      // malformed query block.
      std::string sql;
      bool found_sep = false;
      while (line_idx < lines.size()) {
        if (TrimAsciiSpacesAndTabs(lines[line_idx]) == "----") {
          found_sep = true;
          ++line_idx;
          break;
        }
        if (IsBlankLine(lines[line_idx])) {
          break;
        }
        if (!sql.empty()) {
          sql.push_back('\n');
        }
        sql.append(lines[line_idx]);
        ++line_idx;
      }

      if (!found_sep) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": missing '----' separator in query record");
      }
      if (sql.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": missing SQL body before '----' in query record");
      }

      // Read zero or more expected rows up to blank separator line or EOF.
      std::vector<std::string> expected_rows;
      while (line_idx < lines.size() &&
             !IsExpectedRowTerminator(lines[line_idx])) {
        expected_rows.push_back(lines[line_idx]);
        ++line_idx;
      }

      auto exec_res = session->Execute(sql);
      if (!exec_res.ok()) {
        const std::string actual_state(
            SqlStateCode(exec_res.status().sql_state()));
        return Status::Error(
            exec_res.status().sql_state(),
            FormatLocation(file_label, directive_line) +
                ": query failed with SQLSTATE " + actual_state + " (" +
                exec_res.status().message() + ")\nSQL:\n" + sql);
      }

      const std::vector<QueryResult>& results = exec_res.value();
      if (results.size() != 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            FormatLocation(file_label, directive_line) +
                ": query must produce exactly 1 tabular QueryResult (got " +
                std::to_string(results.size()) + " statements)\nSQL:\n" + sql);
      }
      if (results[0].columns.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            FormatLocation(file_label, directive_line) +
                ": query produced a non-tabular QueryResult with 0 columns "
                "(command tag '" + results[0].command_tag + "')\nSQL:\n" + sql);
      }

      const QueryResult& qr = results[0];
      if (qr.columns.size() != col_types.size()) {
        std::ostringstream oss;
        oss << FormatLocation(file_label, directive_line)
            << ": query column count mismatch: expected " << col_types.size()
            << " ('" << col_types << "'), got " << qr.columns.size() << " [";
        for (size_t c = 0; c < qr.columns.size(); ++c) {
          if (c > 0) oss << ", ";
          oss << qr.columns[c].name << ":" << qr.columns[c].type.Name();
        }
        oss << "]\nSQL:\n" << sql;
        return Status::Error(SqlState::INTERNAL_ERROR, oss.str());
      }

      for (size_t c = 0; c < qr.columns.size(); ++c) {
        if (!MatchesColTypeLetter(col_types[c], qr.columns[c].type.id)) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              FormatLocation(file_label, directive_line) +
                  ": column " + std::to_string(c) + " ('" +
                  qr.columns[c].name + "') type mismatch: expected " +
                  ExpectedTypeDescription(col_types[c]) + ", actual " +
                  qr.columns[c].type.Name() + "\nSQL:\n" + sql);
        }
      }

      std::vector<std::string> actual_rows;
      actual_rows.reserve(qr.rows.size());
      for (const auto& row : qr.rows) {
        actual_rows.push_back(FormatRowValues(row));
      }

      if (rowsort) {
        std::sort(actual_rows.begin(), actual_rows.end());
        std::sort(expected_rows.begin(), expected_rows.end());
      }

      if (actual_rows != expected_rows) {
        std::ostringstream oss;
        oss << FormatLocation(file_label, directive_line)
            << ": query row mismatch (" << (rowsort ? "rowsort" : "nosort")
            << ")\nSQL:\n"
            << sql << "\nExpected (" << expected_rows.size() << " rows):\n"
            << FormatRowsBlock(expected_rows) << "Actual ("
            << actual_rows.size() << " rows):\n"
            << FormatRowsBlock(actual_rows);
        return Status::Error(SqlState::INTERNAL_ERROR, oss.str());
      }

      ++summary.queries_executed;
      summary.rows_verified += actual_rows.size();
      continue;
    }

    // -------------------------------------------------------------------------
    // Unknown directive
    // -------------------------------------------------------------------------
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        FormatLocation(file_label, directive_line) +
            ": unknown .test directive '" + std::string(tokens[0]) + "'");
  }

  return summary;
}

}  // namespace rocksql
