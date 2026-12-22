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
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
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

    const std::string dir_name = "rocksql_slt_" + stem + "_" +
                                 std::to_string(::getpid()) + "_" +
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

// Connection identifiers in `.test` scripts are non-empty single tokens made
// up of ASCII alphanumerics, '_', or '-' (e.g. `default`, `s1`, `writer_2`).
bool IsValidConnectionName(std::string_view name) noexcept {
  if (name.empty()) {
    return false;
  }
  for (char ch : name) {
    const auto uch = static_cast<unsigned char>(ch);
    if (!std::isalnum(uch) && ch != '_' && ch != '-') {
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
             type_id == TypeId::DATE || type_id == TypeId::TIMESTAMP ||
             type_id == TypeId::TIMESTAMPTZ || type_id == TypeId::INTERVAL ||
             type_id == TypeId::UUID || type_id == TypeId::BYTEA ||
             type_id == TypeId::JSONB || type_id == TypeId::ARRAY ||
             type_id == TypeId::STRUCT || type_id == TypeId::VECTOR ||
             type_id == TypeId::JSONPATH || type_id == TypeId::GEOMETRY;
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
      return "T (TEXT/BOOLEAN/DATE/TIMESTAMP/JSONB/ARRAY/STRUCT/VECTOR/"
             "JSONPATH/GEOMETRY)";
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

  // Declaration order encodes the strict teardown invariant across both normal
  // completion and early error returns:
  //   1. `sessions` is declared AFTER `db`, so C++ reverse destruction destroys
  //      every `Session` first — aborting any active explicit transaction and
  //      releasing `txn_schema_lock_` BEFORE `Database` tears down `Catalog`,
  //      `TxnManager`, and `RocksEngine`.
  //   2. `db` is declared AFTER `temp_dir`, so RocksDB closes cleanly before
  //      `ScopedTempDbDir` deletes the underlying directory.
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
  std::unordered_map<std::string, std::unique_ptr<Session>> sessions;
  std::string active_conn = "default";
  uint32_t next_conn_id = 1;

  // Lazily opens `active_conn` on demand instead of eagerly recreating
  // `"default"` inside `disconnect` or `restart`. Eager recreation inside
  // `disconnect default` would mask bugs where a script calls `disconnect
  // default` twice without opening a session in between, whereas lazy creation
  // keeps disconnected state observable while restoring `"default"` seamlessly
  // on the next statement, query, or `txn-state`.
  auto get_or_create_active_session = [&]() -> Session* {
    auto it = sessions.find(active_conn);
    if (it != sessions.end()) {
      return it->second.get();
    }
    auto [inserted_it, inserted] =
        sessions.emplace(active_conn, db->CreateSession(next_conn_id++));
    (void)inserted;
    return inserted_it->second.get();
  };

  SltSummary summary;
  size_t line_idx = 0;

  while (line_idx < lines.size()) {
    // Skip blank separator lines and full-line `#` comments between records.
    if (IsBlankLine(lines[line_idx]) || IsCommentLine(lines[line_idx])) {
      ++line_idx;
      continue;
    }

    const size_t directive_line = line_idx + 1;
    const std::string_view directive_line_sv = lines[line_idx];
    const std::vector<std::string_view> tokens =
        SplitWhitespaceTokens(directive_line_sv);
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
    // `connection <name>`
    // -------------------------------------------------------------------------
    if (tokens[0] == "connection") {
      if (tokens.size() != 2) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": malformed connection directive (expected "
                                 "'connection <name>')");
      }
      if (!IsValidConnectionName(tokens[1])) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": invalid connection name '" +
                                 std::string(tokens[1]) +
                                 "' (allowed: alphanumeric, '_', '-')");
      }

      active_conn = std::string(tokens[1]);
      (void)get_or_create_active_session();
      continue;
    }

    // -------------------------------------------------------------------------
    // `disconnect <name>`
    // -------------------------------------------------------------------------
    if (tokens[0] == "disconnect") {
      if (tokens.size() != 2) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": malformed disconnect directive (expected "
                                 "'disconnect <name>')");
      }
      if (!IsValidConnectionName(tokens[1])) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": invalid connection name '" +
                                 std::string(tokens[1]) + "'");
      }

      const std::string target(tokens[1]);
      auto it = sessions.find(target);
      if (it == sessions.end()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": disconnect target '" + target +
                                 "' is not an open connection");
      }

      // Erasing destroys the `Session` immediately, aborting any uncommitted
      // transaction and unlocking `txn_schema_lock_` so another connection can
      // execute DDL without blocking.
      sessions.erase(it);
      if (active_conn == target) {
        active_conn = "default";
      }
      continue;
    }

    // -------------------------------------------------------------------------
    // `txn-state <I|T|E>`
    // -------------------------------------------------------------------------
    if (tokens[0] == "txn-state") {
      if (tokens.size() != 2) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": malformed txn-state directive (expected "
                                 "'txn-state <I|T|E>')");
      }
      if (tokens[1] != "I" && tokens[1] != "T" && tokens[1] != "E") {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": invalid txn-state '" +
                                 std::string(tokens[1]) +
                                 "' (expected 'I', 'T', or 'E')");
      }

      const char expected_state = tokens[1][0];
      const char actual_state =
          get_or_create_active_session()->TransactionStatusChar();
      if (actual_state != expected_state) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            FormatLocation(file_label, directive_line) +
                ": txn-state mismatch on connection '" + active_conn +
                "': expected '" + std::string(1, expected_state) +
                "', actual '" + std::string(1, actual_state) + "'");
      }
      continue;
    }

    // -------------------------------------------------------------------------
    // `restart`
    // -------------------------------------------------------------------------
    if (tokens[0] == "restart") {
      if (tokens.size() != 1) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": unexpected arguments after 'restart' directive");
      }

      // Destroy all `Session` handles BEFORE resetting `db` so every active
      // `Transaction` is aborted and every `txn_schema_lock_` is released prior
      // to shutting down `Catalog`, `TxnManager`, and `RocksEngine`.
      sessions.clear();
      db.reset();

      auto reopen_res = Database::Open(cfg);
      if (!reopen_res.ok()) {
        return Status::Error(reopen_res.status().sql_state(),
                             FormatLocation(file_label, directive_line) +
                                 ": restart failed to reopen database: " +
                                 reopen_res.status().message());
      }
      db = std::move(reopen_res).value();
      active_conn = "default";
      ++summary.restarts_executed;
      continue;
    }

    // -------------------------------------------------------------------------
    // `statement ok [tag=<EXPECTED_TAG>]` | `statement error [SQLSTATE]`
    // -------------------------------------------------------------------------
    if (tokens[0] == "statement") {
      bool expect_ok = false;
      std::optional<std::string> expected_tag;
      std::string expected_sqlstate;

      if (tokens.size() >= 2 && tokens[1] == "ok") {
        expect_ok = true;
        if (tokens.size() > 2) {
          // Slice `directive_line_sv` directly after the `"ok"` token rather
          // than joining `SplitWhitespaceTokens` so internal spaces in
          // multi-word PostgreSQL tags (e.g., `"INSERT 0 2"`, `"CREATE TABLE"`)
          // are preserved verbatim while outer padding is trimmed.
          const size_t ok_end_offset = static_cast<size_t>(
              (tokens[1].data() + tokens[1].size()) - directive_line_sv.data());
          std::string_view rest =
              TrimAsciiSpacesAndTabs(directive_line_sv.substr(ok_end_offset));
          if (!rest.starts_with("tag=")) {
            return Status::Error(
                SqlState::SYNTAX_ERROR,
                FormatLocation(file_label, directive_line) +
                    ": malformed statement ok directive (expected 'statement "
                    "ok' or 'statement ok tag=<EXPECTED_TAG>')");
          }
          rest.remove_prefix(4);
          const std::string_view tag_sv = TrimAsciiSpacesAndTabs(rest);
          if (tag_sv.empty()) {
            return Status::Error(
                SqlState::SYNTAX_ERROR,
                FormatLocation(file_label, directive_line) +
                    ": empty command tag after 'tag=' in statement ok "
                    "directive");
          }
          expected_tag = std::string(tag_sv);
        }
      } else if (tokens.size() == 2 && tokens[1] == "error") {
        expect_ok = false;
      } else if (tokens.size() == 3 && tokens[1] == "error") {
        expect_ok = false;
        if (!IsValidSqlStateToken(tokens[2])) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               FormatLocation(file_label, directive_line) +
                                   ": invalid 5-character SQLSTATE token '" +
                                   std::string(tokens[2]) + "'");
        }
        expected_sqlstate = std::string(tokens[2]);
      } else {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            FormatLocation(file_label, directive_line) +
                ": malformed statement directive (expected 'statement ok "
                "[tag=<EXPECTED_TAG>]' or 'statement error [SQLSTATE]')");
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

      auto exec_res = get_or_create_active_session()->Execute(sql);
      ++summary.statements_executed;

      if (expect_ok) {
        if (!exec_res.ok()) {
          const std::string actual_state(
              SqlStateCode(exec_res.status().sql_state()));
          return Status::Error(
              exec_res.status().sql_state(),
              FormatLocation(file_label, directive_line) +
                  ": statement ok failed with SQLSTATE " + actual_state + " (" +
                  exec_res.status().message() + ")\nSQL:\n" + sql);
        }

        if (expected_tag.has_value()) {
          const std::vector<QueryResult>& results = exec_res.value();
          if (results.empty()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                FormatLocation(file_label, directive_line) +
                    ": statement ok command tag mismatch\nExpected tag: '" +
                    *expected_tag +
                    "'\nActual tag:   <0 QueryResults>\nSQL:\n" + sql);
          }
          const std::string& actual_tag = results.back().command_tag;
          if (actual_tag != *expected_tag) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                FormatLocation(file_label, directive_line) +
                    ": statement ok command tag mismatch\nExpected tag: '" +
                    *expected_tag + "'\nActual tag:   '" + actual_tag +
                    "'\nSQL:\n" + sql);
          }
        }
      } else {
        if (exec_res.ok()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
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
        return Status::Error(SqlState::SYNTAX_ERROR,
                             FormatLocation(file_label, directive_line) +
                                 ": invalid query column type specification '" +
                                 std::string(col_types) +
                                 "' (allowed characters: I, R, T)");
      }

      bool rowsort = false;
      if (tokens.size() == 3) {
        if (tokens[2] == "nosort") {
          rowsort = false;
        } else if (tokens[2] == "rowsort") {
          rowsort = true;
        } else {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               FormatLocation(file_label, directive_line) +
                                   ": unknown query sort mode '" +
                                   std::string(tokens[2]) +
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
        return Status::Error(SqlState::SYNTAX_ERROR,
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

      auto exec_res = get_or_create_active_session()->Execute(sql);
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
                "(command tag '" +
                results[0].command_tag + "')\nSQL:\n" + sql);
      }

      const QueryResult& qr = results[0];
      if (qr.columns.size() != col_types.size()) {
        std::ostringstream oss;
        oss << FormatLocation(file_label, directive_line)
            << ": query column count mismatch: expected " << col_types.size()
            << " ('" << col_types << "'), got " << qr.columns.size() << " [";
        for (size_t c = 0; c < qr.columns.size(); ++c) {
          if (c > 0)
            oss << ", ";
          oss << qr.columns[c].name << ":" << qr.columns[c].type.Name();
        }
        oss << "]\nSQL:\n" << sql;
        return Status::Error(SqlState::INTERNAL_ERROR, oss.str());
      }

      for (size_t c = 0; c < qr.columns.size(); ++c) {
        if (!MatchesColTypeLetter(col_types[c], qr.columns[c].type.id)) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              FormatLocation(file_label, directive_line) + ": column " +
                  std::to_string(c) + " ('" + qr.columns[c].name +
                  "') type mismatch: expected " +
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
    return Status::Error(SqlState::SYNTAX_ERROR,
                         FormatLocation(file_label, directive_line) +
                             ": unknown .test directive '" +
                             std::string(tokens[0]) + "'");
  }

  return summary;
}

}  // namespace rocksql
