// =============================================================================
// tests/sqllogictest/slt_test.cpp — sqllogictest Runner & Curated Suite Tests
// =============================================================================
//
// Verifies both:
//   1. `SltRunner` negative/diagnostic behavior (bad SQLSTATE detection, row
//      mismatch detection, column-type / column-count mismatch detection, and
//      malformed grammar / `halt` handling) so the runner is proven not to
//      silently accept broken tests.
//   2. All six curated M1-M4 SQL regression suites under
//      `tests/sqllogictest/suites/`.
// =============================================================================

#include "slt_runner.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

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

std::filesystem::path SuitePath(std::string_view filename) {
  return std::filesystem::path(ROCKSQL_SLT_SUITE_DIR) / filename;
}

}  // namespace

// -----------------------------------------------------------------------------
// SltRunner Self-Tests (Diagnostic & Validation Guarantees)
// -----------------------------------------------------------------------------

TEST(SltRunnerSelfTest, DetectsBadSqlStateAndUnexpectedSuccess) {
  {
    TempSltScript script(
        "wrong_sqlstate",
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
    TempSltScript script(
        "unexpected_ok",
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
    TempSltScript script(
        "row_val_mismatch",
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
    TempSltScript script(
        "row_count_mismatch",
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
    TempSltScript script(
        "col_type_mismatch",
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
    TempSltScript script(
        "col_count_mismatch",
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
    TempSltScript script(
        "missing_sep",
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
    TempSltScript script(
        "bad_sort_mode",
        "query I valuesort\n"
        "SELECT 1\n"
        "----\n"
        "1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
  }

  {
    TempSltScript script(
        "bad_col_type_letter",
        "query X nosort\n"
        "SELECT 1\n"
        "----\n"
        "1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
  }

  {
    TempSltScript script(
        "lowercase_sqlstate",
        "statement error 22p02\n"
        "SELECT 'bad'::INT4\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  {
    TempSltScript script(
        "non_tabular_query",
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
    TempSltScript script(
        "unknown_directive",
        "bogus directive\n"
        "SELECT 1\n");
    auto res = SltRunner::RunFile(script.path());
    EXPECT_FALSE(res.ok());
  }

  {
    TempSltScript script(
        "halt_stops_early",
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

// -----------------------------------------------------------------------------
// Curated M1-M4 SQL Regression Suites
// -----------------------------------------------------------------------------

TEST(SqllogictestSuite, BasicTypesExpr) {
  auto res = SltRunner::RunFile(SuitePath("basic_types_expr.test"));
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_GT(res.value().statements_executed, 0u);
  EXPECT_GT(res.value().queries_executed, 0u);
  EXPECT_GT(res.value().expected_errors_verified, 0u);
}

TEST(SqllogictestSuite, Joins) {
  auto res = SltRunner::RunFile(SuitePath("joins.test"));
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_GT(res.value().statements_executed, 0u);
  EXPECT_GT(res.value().queries_executed, 0u);
}

TEST(SqllogictestSuite, AggSortLimit) {
  auto res = SltRunner::RunFile(SuitePath("agg_sort_limit.test"));
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_GT(res.value().statements_executed, 0u);
  EXPECT_GT(res.value().queries_executed, 0u);
}

TEST(SqllogictestSuite, MvccIndexesDml) {
  auto res = SltRunner::RunFile(SuitePath("mvcc_indexes_dml.test"));
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_GT(res.value().statements_executed, 0u);
  EXPECT_GT(res.value().queries_executed, 0u);
  EXPECT_GT(res.value().expected_errors_verified, 0u);
}

TEST(SqllogictestSuite, SubqueriesCtes) {
  auto res = SltRunner::RunFile(SuitePath("subqueries_ctes.test"));
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_GT(res.value().statements_executed, 0u);
  EXPECT_GT(res.value().queries_executed, 0u);
  EXPECT_GT(res.value().expected_errors_verified, 0u);
}

TEST(SqllogictestSuite, PgCatalog) {
  auto res = SltRunner::RunFile(SuitePath("pg_catalog.test"));
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_GT(res.value().statements_executed, 0u);
  EXPECT_GT(res.value().queries_executed, 0u);
  EXPECT_GT(res.value().expected_errors_verified, 0u);
}

}  // namespace rocksql
