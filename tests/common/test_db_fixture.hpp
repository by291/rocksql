#pragma once

// =============================================================================
// tests/common/test_db_fixture.hpp — Shared Embedded Database Test Helpers
// =============================================================================
//
// Lightweight header-only fixture providing the common embedded-database setup
// and query helpers reused across unit and integration tests:
//   - `ScopedTempDir` : unique temp directory with non-throwing recursive cleanup
//   - `OpenTestDb`    : opens a `Database` rooted at `ScopedTempDir` (GC off by
//                       default for deterministic tests)
//   - `ExecSql`       : raw `Session::Execute` wrapper for success & error paths
//   - `MustExec`      : asserts success and returns the final statement result
//   - `ExplainSql`    : runs `EXPLAIN <sql>` and joins plan lines with `\n`
//
// Compile-Firewall Invariant:
//   Strictly free of `server/wire/` and `<asio/...>` includes so embedded unit
//   and integration tests stay decoupled from the wire protocol layer.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql::test {

// Creates a unique temporary directory path under `temp_directory_path()` and
// removes it on destruction using non-throwing `std::filesystem` APIs so test
// teardown never terminates due to transient cleanup errors.
class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view prefix = "rocksql_test") {
    static std::atomic<uint64_t> next_id{1};
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t seq = next_id.fetch_add(1, std::memory_order_relaxed);

    std::string name(prefix);
    if (const auto* info =
            ::testing::UnitTest::GetInstance()->current_test_info();
        info != nullptr) {
      name.push_back('_');
      name.append(info->name());
    }
    name.push_back('_');
    name.append(std::to_string(nonce));
    name.push_back('_');
    name.append(std::to_string(seq));

    path_ = std::filesystem::temp_directory_path() / name;

    // Guarantee a clean path before `Database::Open()` initializes RocksDB.
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
  ScopedTempDir(ScopedTempDir&&) = delete;
  ScopedTempDir& operator=(ScopedTempDir&&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

  [[nodiscard]] std::string string() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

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

// Executes one or more SQL statements without asserting success, allowing
// callers to inspect `Status` / `SqlState` for negative test cases.
[[nodiscard]] inline Result<std::vector<QueryResult>> ExecSql(
    Session& session, std::string_view sql) {
  return session.Execute(sql);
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

}  // namespace rocksql::test
