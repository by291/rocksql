// =============================================================================
// tests/sqllogictest/slt_test.cpp — sqllogictest Runner & Curated Suite Tests
// =============================================================================
//
// Verifies both:
//   1. `SltRunner` positive and negative/diagnostic behavior (bad SQLSTATE
//      detection, row/column mismatches, malformed grammar, `halt`,
//      multi-connection interleaving, `disconnect`, `txn-state`, `statement ok
//      tag=...`, and `restart` durability) so the runner is proven not to
//      silently accept broken tests.
//   2. Auto-discovered SQL regression suites (`*.test`) under
//      `tests/sqllogictest/suites/`.
// =============================================================================

#include "slt_runner.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace rocksql {
namespace {

#ifndef ROCKSQL_SLT_SUITE_DIR
#error "ROCKSQL_SLT_SUITE_DIR must be defined by CMakeLists.txt"
#endif

// RAII helper creating a unique temporary `.test` script on disk for self-tests.
class TempSltScript {
 public:
  TempSltScript(std::string_view tag, std::string_view contents) {
    static std::atomic<uint64_t> seq{0};
    const std::string filename = "rocksql_slt_selftest_" + std::string(tag) +
                                 "_" + std::to_string(::getpid()) + "_" +
                                 std::to_string(seq.fetch_add(1)) + ".test";
    path_ = std::filesystem::temp_directory_path() / filename;

    std::ofstream ofs(path_, std::ios::binary | std::ios::trunc);
    ofs.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    ofs.close();
  }

  ~TempSltScript() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  TempSltScript(const TempSltScript&) = delete;
  TempSltScript& operator=(const TempSltScript&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

// Auto-discovers every `*.test` file in `ROCKSQL_SLT_SUITE_DIR` sorted by
// filename so adding a new SQL regression suite requires zero C++ edits and
// zero recompilation of `sqllogictest_suite`.
std::vector<std::filesystem::path> DiscoverSltSuites() {
  std::vector<std::filesystem::path> suites;
  const std::filesystem::path suite_dir(ROCKSQL_SLT_SUITE_DIR);

  std::error_code ec;
  if (!std::filesystem::exists(suite_dir, ec) ||
      !std::filesystem::is_directory(suite_dir, ec)) {
    return suites;
  }

  for (const auto& entry : std::filesystem::directory_iterator(suite_dir, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".test") {
      suites.push_back(entry.path());
    }
  }

  std::sort(
      suites.begin(), suites.end(),
      [](const std::filesystem::path& lhs, const std::filesystem::path& rhs) {
        return lhs.filename().string() < rhs.filename().string();
      });
  return suites;
}

// Sanitizes a `.test` file stem into valid GoogleTest identifier characters
// (`[A-Za-z0-9_]`), replacing hyphens, dots, or spaces with `_` so
// `INSTANTIATE_TEST_SUITE_P` produces clean, filterable test case names.
std::string SanitizeSltSuiteName(
    const testing::TestParamInfo<std::filesystem::path>& info) {
  std::string name = info.param.stem().string();
  for (char& ch : name) {
    const auto uch = static_cast<unsigned char>(ch);
    if (!std::isalnum(uch) && ch != '_') {
      ch = '_';
    }
  }
  if (name.empty()) {
    name = "suite_" + std::to_string(info.index);
  }
  return name;
}

}  // namespace

// -----------------------------------------------------------------------------
// SltRunner Self-Tests (Diagnostic & Validation Guarantees)
// -----------------------------------------------------------------------------

TEST(SltRunnerSelfTest, DetectsBadSqlStateAndUnexpectedSuccess) {
  {
    TempSltScript script("wrong_sqlstate",
                         "statement error 23505\n"
                         "SELECT 1 / 0\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("23505"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find("22012"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("unexpected_ok",
                         "statement error\n"
                         "SELECT 1 + 1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }
}

TEST(SltRunnerSelfTest, DetectsRowMismatchInNosortAndRowsort) {
  {
    TempSltScript script("row_val_mismatch",
                         "query I nosort\n"
                         "SELECT 42\n"
                         "----\n"
                         "99\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("42"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find("99"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("row_count_mismatch",
                         "statement ok\n"
                         "CREATE TABLE t (id INT PRIMARY KEY)\n"
                         "\n"
                         "statement ok\n"
                         "INSERT INTO t VALUES (1), (2)\n"
                         "\n"
                         "query I rowsort\n"
                         "SELECT id FROM t\n"
                         "----\n"
                         "1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find(":7"), std::string::npos)
        << res.status().message();
  }
}

TEST(SltRunnerSelfTest, DetectsColumnTypeAndCountMismatches) {
  {
    TempSltScript script("col_type_mismatch",
                         "query T nosort\n"
                         "SELECT 42\n"
                         "----\n"
                         "42\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("INT4"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("col_count_mismatch",
                         "query II nosort\n"
                         "SELECT 42\n"
                         "----\n"
                         "42\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }
}

TEST(SltRunnerSelfTest, RejectsMalformedGrammarAndRespectsHalt) {
  {
    TempSltScript script("missing_sep",
                         "query I nosort\n"
                         "SELECT 1\n"
                         "\n"
                         "1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("----"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("bad_sort_mode",
                         "query I valuesort\n"
                         "SELECT 1\n"
                         "----\n"
                         "1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
  }

  {
    TempSltScript script("bad_col_type_letter",
                         "query X nosort\n"
                         "SELECT 1\n"
                         "----\n"
                         "1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
  }

  {
    TempSltScript script("lowercase_sqlstate",
                         "statement error 22p02\n"
                         "SELECT 'bad'::INT4\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  {
    TempSltScript script("non_tabular_query",
                         "query I nosort\n"
                         "CREATE TABLE nt (id INT PRIMARY KEY)\n"
                         "----\n"
                         "0\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("0 columns"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("unknown_directive",
                         "bogus directive\n"
                         "SELECT 1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
  }

  {
    TempSltScript script("halt_stops_early",
                         "query I nosort\n"
                         "SELECT 7\n"
                         "----\n"
                         "7\n"
                         "\n"
                         "halt\n"
                         "\n"
                         "bogus directive after halt must never be parsed\n");
    auto res = SltRunner::RunFile(script.path());
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value().queries_executed, 1u);
    EXPECT_EQ(res.value().rows_verified, 1u);
  }
}

TEST(SltRunnerSelfTest, MultiConnectionDisconnectAndTxnState) {
  {
    TempSltScript script("multi_conn_disconnect",
                         "statement ok\n"
                         "CREATE TABLE items (id INT PRIMARY KEY, v INT)\n"
                         "\n"
                         "statement ok\n"
                         "INSERT INTO items VALUES (1, 10)\n"
                         "\n"
                         "txn-state I\n"
                         "\n"
                         "connection s1\n"
                         "\n"
                         "txn-state I\n"
                         "\n"
                         "statement ok\n"
                         "BEGIN\n"
                         "\n"
                         "txn-state T\n"
                         "\n"
                         "statement ok\n"
                         "INSERT INTO items VALUES (2, 20)\n"
                         "\n"
                         "connection s2\n"
                         "\n"
                         "txn-state I\n"
                         "\n"
                         "query I nosort\n"
                         "SELECT id FROM items ORDER BY id\n"
                         "----\n"
                         "1\n"
                         "\n"
                         "connection s1\n"
                         "\n"
                         "query I nosort\n"
                         "SELECT id FROM items ORDER BY id\n"
                         "----\n"
                         "1\n"
                         "2\n"
                         "\n"
                         "statement error 22012\n"
                         "SELECT 1 / 0\n"
                         "\n"
                         "txn-state E\n"
                         "\n"
                         "connection s2\n"
                         "\n"
                         "disconnect s1\n"
                         "\n"
                         "query I nosort\n"
                         "SELECT id FROM items ORDER BY id\n"
                         "----\n"
                         "1\n"
                         "\n"
                         "statement ok\n"
                         "CREATE INDEX idx_items_v ON items (v)\n"
                         "\n"
                         "connection default\n"
                         "\n"
                         "statement ok\n"
                         "BEGIN\n"
                         "\n"
                         "statement ok\n"
                         "INSERT INTO items VALUES (3, 30)\n"
                         "\n"
                         "txn-state T\n"
                         "\n"
                         "disconnect default\n"
                         "\n"
                         "txn-state I\n"
                         "\n"
                         "query I nosort\n"
                         "SELECT id FROM items ORDER BY id\n"
                         "----\n"
                         "1\n");
    auto res = SltRunner::RunFile(script.path());
    ASSERT_TRUE(res.ok()) << res.status().message();
  }

  {
    TempSltScript script("disconnect_active_falls_back_to_default",
                         "statement ok\n"
                         "CREATE TABLE t (id INT PRIMARY KEY)\n"
                         "\n"
                         "connection s3\n"
                         "\n"
                         "statement ok\n"
                         "BEGIN\n"
                         "\n"
                         "txn-state T\n"
                         "\n"
                         "disconnect s3\n"
                         "\n"
                         "txn-state I\n"
                         "\n"
                         "statement ok\n"
                         "INSERT INTO t VALUES (1)\n"
                         "\n"
                         "query I nosort\n"
                         "SELECT id FROM t\n"
                         "----\n"
                         "1\n");
    auto res = SltRunner::RunFile(script.path());
    ASSERT_TRUE(res.ok()) << res.status().message();
  }

  {
    TempSltScript script("disconnect_default_twice_fails",
                         "statement ok\n"
                         "SELECT 1\n"
                         "\n"
                         "disconnect default\n"
                         "\n"
                         "disconnect default\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR);
    EXPECT_NE(res.status().message().find(":6"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("disconnect_unknown", "disconnect unknown_conn\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR);
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("txn_state_mismatch", "txn-state T\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find("T"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find("I"), std::string::npos)
        << res.status().message();
  }
}

TEST(SltRunnerSelfTest, StatementOkTagMatching) {
  {
    TempSltScript script(
        "tag_ok_matches",
        "statement ok tag=CREATE TABLE\n"
        "CREATE TABLE tag_t (id INT PRIMARY KEY)\n"
        "\n"
        "statement ok tag=INSERT 0 2\n"
        "INSERT INTO tag_t VALUES (1), (2)\n"
        "\n"
        "statement ok tag=BEGIN\n"
        "BEGIN\n"
        "\n"
        "statement ok tag=SAVEPOINT\n"
        "SAVEPOINT sp1\n"
        "\n"
        "statement ok tag=ROLLBACK\n"
        "ROLLBACK TO SAVEPOINT sp1\n"
        "\n"
        "statement ok tag=COMMIT\n"
        "COMMIT\n"
        "\n"
        "statement ok tag=INSERT 0 1\n"
        "INSERT INTO tag_t VALUES (3); INSERT INTO tag_t VALUES (4)\n");
    auto res = SltRunner::RunFile(script.path());
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value().statements_executed, 7u);
  }

  {
    TempSltScript script("tag_empty_query_fails",
                         "statement ok tag=SELECT 1\n"
                         ";\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("<0 QueryResults>"),
              std::string::npos)
        << res.status().message();
  }

  {
    TempSltScript script("tag_mismatch",
                         "statement ok\n"
                         "BEGIN\n"
                         "\n"
                         "statement ok tag=COMMIT\n"
                         "ROLLBACK\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find(":4"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find("COMMIT"), std::string::npos)
        << res.status().message();
    EXPECT_NE(res.status().message().find("ROLLBACK"), std::string::npos)
        << res.status().message();
  }

  for (const char* bad_line : {
           "statement ok tag=\nSELECT 1\n",
           "statement ok tag=   \nSELECT 1\n",
           "statement ok bogus\nSELECT 1\n",
       }) {
    TempSltScript script("malformed_tag", bad_line);
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok()) << bad_line;
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR) << bad_line;
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
  }
}

TEST(SltRunnerSelfTest, RestartPersistsCommittedAndAbortsUncommitted) {
  TempSltScript script(
      "restart_durability",
      "statement ok\n"
      "CREATE TABLE durable (id INT PRIMARY KEY, label TEXT NOT NULL)\n"
      "\n"
      "statement ok\n"
      "INSERT INTO durable VALUES (1, 'persisted')\n"
      "\n"
      "connection s2\n"
      "\n"
      "statement ok\n"
      "BEGIN\n"
      "\n"
      "statement ok\n"
      "INSERT INTO durable VALUES (2, 'uncommitted')\n"
      "\n"
      "txn-state T\n"
      "\n"
      "query I nosort\n"
      "SELECT COUNT(*) FROM durable\n"
      "----\n"
      "2\n"
      "\n"
      "restart\n"
      "\n"
      "txn-state I\n"
      "\n"
      "query IT nosort\n"
      "SELECT id, label FROM durable ORDER BY id\n"
      "----\n"
      "1\tpersisted\n"
      "\n"
      "connection s2\n"
      "\n"
      "txn-state I\n");
  auto res = SltRunner::RunFile(script.path());
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_EQ(res.value().restarts_executed, 1u);
}

TEST(SltRunnerSelfTest, RejectsMalformedNewDirectives) {
  for (const char* bad_script : {
           "txn-state X\n",
           "txn-state\n",
           "txn-state I extra\n",
           "connection\n",
           "connection s1 s2\n",
           "connection bad/name\n",
           "disconnect\n",
           "disconnect s1 s2\n",
           "restart extra\n",
       }) {
    TempSltScript script("malformed_new_directive", bad_script);
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok()) << bad_script;
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR) << bad_script;
    EXPECT_NE(res.status().message().find(":1"), std::string::npos)
        << res.status().message();
    EXPECT_EQ(res.status().message().find("unknown .test directive"),
              std::string::npos)
        << res.status().message();
  }
}

TEST(SltRunnerSelfTest, DiscoversAllCuratedSuites) {
  const std::vector<std::filesystem::path> suites = DiscoverSltSuites();
  EXPECT_GE(suites.size(), 7u);

  bool found_txn_suite = false;
  for (const auto& path : suites) {
    if (path.filename() == "txn_savepoint_readonly.test") {
      found_txn_suite = true;
      break;
    }
  }
  EXPECT_TRUE(found_txn_suite);
}

// -----------------------------------------------------------------------------
// Auto-Discovered SQL Regression Suites (`tests/sqllogictest/suites/*.test`)
// -----------------------------------------------------------------------------
//
// Using `testing::TestWithParam<std::filesystem::path>` fed by
// `DiscoverSltSuites()` eliminates any hardcoded per-suite `TEST(...)` list in
// C++: dropping a new `.test` file into `tests/sqllogictest/suites/` makes it
// runnable immediately with zero C++ edits and zero recompilation.

class SqllogictestSuite : public testing::TestWithParam<std::filesystem::path> {
};

TEST_P(SqllogictestSuite, RunSuite) {
  const std::filesystem::path& suite_path = GetParam();
  auto res = SltRunner::RunFile(suite_path);
  ASSERT_TRUE(res.ok()) << suite_path << ": " << res.status().message();
  EXPECT_GT(res.value().statements_executed + res.value().queries_executed, 0u)
      << suite_path << " executed neither statements nor queries";
}

INSTANTIATE_TEST_SUITE_P(Suites, SqllogictestSuite,
                         testing::ValuesIn(DiscoverSltSuites()),
                         SanitizeSltSuiteName);

}  // namespace rocksql
