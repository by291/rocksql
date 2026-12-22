#pragma once

// =============================================================================
// tests/common/test_db_fixture.hpp — Shared Embedded Database Test Helpers
// =============================================================================
//
// Header-only fixture providing common embedded-database lifecycle, SQL
// execution, scalar extraction, and `EXPLAIN` helpers reused across unit and
// integration tests:
//   - `OpenTestDb`      : opens a `Database` rooted at `ScopedTempDir` (GC off
//                         by default for deterministic tests)
//   - `OpenTestDbWith`  : opens a `Database` after mutating default `DbConfig`
//   - `ExecSql`         : raw `Session::Execute` wrapper for ok & error paths
//   - `ExecStatus`      : executes SQL and returns its `Status`
//   - `ExecOk`          : asserts SQL execution succeeded
//   - `ExecErr`         : asserts SQL execution failed and returns `Status`
//   - `MustExec`        : asserts success and returns the final `QueryResult`
//   - `MustExecOne`     : asserts success & non-empty result list, returns last
//   - `ExplainSql`      : runs `EXPLAIN <sql>` and joins plan lines with `\n`
//   - `ExplainText`     : alias for `ExplainSql`
//   - `ScalarText`      : asserts >=1 row & >=1 col, returns `row[0].GetText()`
//   - `QueryInt8Scalar` : asserts 1x1 `INT4`/`INT8` result and returns `int64_t`
//   - `EmbeddedDbTest`  : optional GTest fixture owning `ScopedTempDir`,
//                         `Database`, and default `Session` with a
//                         `ConfigureDb(DbConfig&)` customization hook
//
// Compile-Firewall Invariant:
//   Strictly free of `server/wire/` and `<asio/...>` includes so embedded unit
//   and integration tests stay decoupled from the wire protocol layer.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "tests/common/test_temp_dir.hpp"

namespace rocksql::test {

// Opens an embedded `Database` rooted at `dir` with the supplied `DbConfig`
// (overriding `cfg.data_dir` to `dir.string()`). Returns `nullptr` and records
// a GTest failure if opening fails.
[[nodiscard]] inline std::unique_ptr<Database> OpenTestDb(
    const ScopedTempDir& dir, const DbConfig& cfg) {
  DbConfig effective = cfg;
  effective.data_dir = dir.string();

  auto res = Database::Open(effective);
  EXPECT_TRUE(res.ok()) << "Database::Open failed for " << effective.data_dir
                        << ": " << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

// Convenience overload opening a deterministic embedded test database with
// background MVCC garbage collection disabled (`gc_interval_ms = 0`).
[[nodiscard]] inline std::unique_ptr<Database> OpenTestDb(
    const ScopedTempDir& dir) {
  DbConfig cfg;
  cfg.gc_interval_ms = 0;
  return OpenTestDb(dir, cfg);
}

// Opens an embedded `Database` rooted at `dir` after letting `customize_cfg`
// mutate a default `DbConfig` (`gc_interval_ms = 0`).
template <typename Fn>
[[nodiscard]] std::unique_ptr<Database> OpenTestDbWith(const ScopedTempDir& dir,
                                                       Fn&& customize_cfg) {
  DbConfig cfg;
  cfg.gc_interval_ms = 0;
  std::forward<Fn>(customize_cfg)(cfg);
  return OpenTestDb(dir, cfg);
}

// Executes one or more SQL statements without asserting success, allowing
// callers to inspect `Status` / `SqlState` for negative test cases.
[[nodiscard]] inline Result<std::vector<QueryResult>> ExecSql(
    Session& session, std::string_view sql) {
  return session.Execute(sql);
}

// Executes one or more SQL statements and returns the resulting `Status`
// without recording a GTest assertion.
[[nodiscard]] inline Status ExecStatus(Session& session, std::string_view sql) {
  return session.Execute(sql).status();
}

// Executes one or more SQL statements and records a GTest failure with the
// SQL text and error message if execution fails.
inline void ExecOk(Session& session, std::string_view sql) {
  const auto res = session.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                        << (res.ok() ? std::string{} : res.status().message());
}

// Executes one or more SQL statements, asserts failure, and returns the error
// `Status` (or `Status::Ok()` if execution unexpectedly succeeded).
inline Status ExecErr(Session& session, std::string_view sql) {
  const auto res = session.Execute(sql);
  EXPECT_FALSE(res.ok()) << "Expected SQL error but succeeded: " << sql;
  return res.ok() ? Status::Ok() : res.status();
}

// Executes one or more SQL statements, records a GTest failure on error, and
// returns the final statement's `QueryResult` (or an empty result on failure).
inline QueryResult MustExec(Session& session, std::string_view sql) {
  auto res = session.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                        << (res.ok() ? std::string{} : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

// Executes one or more SQL statements, asserts success and that at least one
// statement result was returned, and returns the final `QueryResult`.
inline QueryResult MustExecOne(Session& session, std::string_view sql) {
  auto res = session.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                        << (res.ok() ? std::string{} : res.status().message());
  if (!res.ok()) {
    return QueryResult{};
  }
  EXPECT_FALSE(res.value().empty()) << "SQL returned no results: " << sql;
  if (res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

// Runs `EXPLAIN <sql>` via `MustExec` and concatenates plan output lines with
// trailing newlines for readable substring assertions.
[[nodiscard]] inline std::string ExplainSql(Session& session,
                                            std::string_view sql) {
  std::string explain_query = "EXPLAIN ";
  explain_query.append(sql);

  const QueryResult plan = MustExec(session, explain_query);
  std::string text;
  for (const auto& row : plan.rows) {
    if (!row.empty()) {
      text.append(row[0].GetText());
      text.push_back('\n');
    }
  }
  return text;
}

// Alias for `ExplainSql` matching existing integration-test naming.
[[nodiscard]] inline std::string ExplainText(Session& session,
                                             std::string_view sql) {
  return ExplainSql(session, sql);
}

// Executes `sql`, asserts at least one row with at least one column, and
// returns `rows[0][0].GetText()` (or an empty string on failure).
[[nodiscard]] inline std::string ScalarText(Session& session,
                                            std::string_view sql) {
  const QueryResult qr = MustExecOne(session, sql);
  EXPECT_GE(qr.rows.size(), 1u) << "Expected >=1 row for SQL: " << sql;
  if (qr.rows.empty()) {
    return {};
  }
  EXPECT_GE(qr.rows[0].size(), 1u) << "Expected >=1 col for SQL: " << sql;
  if (qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
}

// Executes `sql`, asserts a 1x1 `INT4` or `INT8` non-NULL scalar result, and
// returns it widened to `int64_t` (or `0` on failure).
[[nodiscard]] inline int64_t QueryInt8Scalar(Session& session,
                                             std::string_view sql) {
  const QueryResult qr = MustExecOne(session, sql);
  EXPECT_EQ(qr.rows.size(), 1u) << "Expected 1 row for SQL: " << sql;
  if (qr.rows.size() != 1u) {
    return 0;
  }
  EXPECT_EQ(qr.rows[0].size(), 1u) << "Expected 1 col for SQL: " << sql;
  if (qr.rows[0].size() != 1u) {
    return 0;
  }

  const Value& val = qr.rows[0][0];
  EXPECT_FALSE(val.IsNull()) << "Expected non-NULL integer for SQL: " << sql;
  if (val.IsNull()) {
    return 0;
  }
  if (val.Type().id == TypeId::INT4) {
    return static_cast<int64_t>(val.GetInt4());
  }
  if (val.Type().id == TypeId::INT8) {
    return val.GetInt8();
  }
  ADD_FAILURE() << "Expected INT4 or INT8 scalar for SQL: " << sql;
  return 0;
}

// Reusable GTest fixture owning a `ScopedTempDir`, an embedded `Database`, and
// a default `Session`. Subclasses can override `ConfigureDb(DbConfig&)` to
// customize database configuration before `Database::Open()`.
class EmbeddedDbTest : public ::testing::Test {
 protected:
  explicit EmbeddedDbTest(std::string_view dir_prefix = "rocksql_test")
      : temp_dir_(dir_prefix) {}

  virtual void ConfigureDb(DbConfig& /*cfg*/) {}

  void SetUp() override {
    db_ =
        OpenTestDbWith(temp_dir_, [this](DbConfig& cfg) { ConfigureDb(cfg); });
    ASSERT_NE(db_, nullptr);
    session_ = db_->CreateSession();
    ASSERT_NE(session_, nullptr);
  }

  void TearDown() override {
    // Destroy session before database so active session state unwinds cleanly.
    session_.reset();
    db_.reset();
  }

  [[nodiscard]] const ScopedTempDir& temp_dir() const noexcept {
    return temp_dir_;
  }
  [[nodiscard]] Database* db() const noexcept { return db_.get(); }
  [[nodiscard]] Session* session() const noexcept { return session_.get(); }

  [[nodiscard]] Result<std::vector<QueryResult>> ExecSql(
      std::string_view sql) const {
    return rocksql::test::ExecSql(*session_, sql);
  }

  [[nodiscard]] Status ExecStatus(std::string_view sql) const {
    return rocksql::test::ExecStatus(*session_, sql);
  }

  void ExecOk(std::string_view sql) const {
    rocksql::test::ExecOk(*session_, sql);
  }

  Status ExecErr(std::string_view sql) const {
    return rocksql::test::ExecErr(*session_, sql);
  }

  QueryResult MustExec(std::string_view sql) const {
    return rocksql::test::MustExec(*session_, sql);
  }

  QueryResult MustExecOne(std::string_view sql) const {
    return rocksql::test::MustExecOne(*session_, sql);
  }

  [[nodiscard]] std::string ExplainSql(std::string_view sql) const {
    return rocksql::test::ExplainSql(*session_, sql);
  }

  [[nodiscard]] std::string ExplainText(std::string_view sql) const {
    return rocksql::test::ExplainText(*session_, sql);
  }

  [[nodiscard]] std::string ScalarText(std::string_view sql) const {
    return rocksql::test::ScalarText(*session_, sql);
  }

  [[nodiscard]] int64_t QueryInt8Scalar(std::string_view sql) const {
    return rocksql::test::QueryInt8Scalar(*session_, sql);
  }

  ScopedTempDir temp_dir_;
  std::unique_ptr<Database> db_;
  std::unique_ptr<Session> session_;
};

}  // namespace rocksql::test
