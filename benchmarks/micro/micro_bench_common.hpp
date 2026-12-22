#pragma once

// =============================================================================
// benchmarks/micro/micro_bench_common.hpp — Shared Micro-Benchmark DB Fixture
// =============================================================================
//
// Strictly GTest-free helper utilities reused by embedded RockSQL Layer 1
// Google Benchmark binaries under `benchmarks/micro/`:
//   - `EnsureErrorLoggingOnce()`: idempotently lowers log level to `"error"`.
//   - `MakeUniqueTempDir(tag)`: generates a collision-free temporary directory
//     path combining PID, `steady_clock` nonce, and atomic sequence counter.
//   - `ScopedBenchDb`: RAII owner for an isolated temporary `Database` with
//     deterministic quiet defaults and non-throwing directory teardown.
//   - `MustExec(Session&, std::string_view)`: executes setup/verification SQL
//     and aborts with SqlState + error text on failure.
// =============================================================================

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql::bench {

// Idempotently configures spdlog to `"error"` level so setup/teardown logs do
// not pollute Google Benchmark console or JSON output.
inline void EnsureErrorLoggingOnce() {
  static std::once_flag once;
  std::call_once(once, []() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);
  });
}

// Builds a unique temporary directory path immune to same-process or
// concurrent-PID collisions.
[[nodiscard]] inline std::filesystem::path MakeUniqueTempDir(
    std::string_view tag) {
  static std::atomic<uint64_t> seq{0};
  const auto pid = static_cast<uint64_t>(::getpid());
  const auto nonce = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t id = ++seq;
  std::string name = "rocksql_bench_";
  name.append(tag);
  name.push_back('_');
  name.append(std::to_string(pid));
  name.push_back('_');
  name.append(std::to_string(nonce));
  name.push_back('_');
  name.append(std::to_string(id));
  return std::filesystem::temp_directory_path() / name;
}

// Executes `sql` on `sess` and aborts with diagnostics if execution fails.
inline void MustExec(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  if (!res.ok()) {
    std::fprintf(stderr, "[rocksql_bench] SQL failed: %.*s\n  [%s] %s\n",
                 static_cast<int>(sql.size()), sql.data(),
                 std::string(SqlStateCode(res.status().sql_state())).c_str(),
                 std::string(res.status().message()).c_str());
    std::abort();
  }
}

// RAII owner for an isolated temporary embedded `Database` and its directory.
// Tears down the `Database` strictly before non-throwing directory cleanup.
class ScopedBenchDb {
 public:
  ScopedBenchDb() = default;
  ~ScopedBenchDb() { Reset(); }

  ScopedBenchDb(const ScopedBenchDb&) = delete;
  ScopedBenchDb& operator=(const ScopedBenchDb&) = delete;
  ScopedBenchDb(ScopedBenchDb&&) = delete;
  ScopedBenchDb& operator=(ScopedBenchDb&&) = delete;

  // Opens a fresh temporary database with quiet benchmark defaults:
  // `sync_wal = false`, `log_level = "error"`, background GC and AUTO-ANALYZE
  // disabled. Callers may override fields (except `data_dir` unless intended)
  // via `customize`.
  [[nodiscard]] Status Open(
      std::string_view tag,
      const std::function<void(DbConfig&)>& customize = {}) {
    Reset();
    EnsureErrorLoggingOnce();

    dir_ = MakeUniqueTempDir(tag);
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    cfg.sync_wal = false;
    cfg.log_level = "error";
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    if (customize) {
      customize(cfg);
    }

    auto open_res = Database::Open(cfg);
    if (!open_res.ok()) {
      std::error_code rm_ec;
      std::filesystem::remove_all(dir_, rm_ec);
      dir_.clear();
      return open_res.status();
    }
    db_ = std::move(open_res).value();
    return Status::Ok();
  }

  // Opens a fresh temporary database via `Open()`, aborting on failure.
  void OpenOrAbort(std::string_view tag,
                   const std::function<void(DbConfig&)>& customize = {}) {
    Status st = Open(tag, customize);
    if (!st.ok()) {
      std::fprintf(stderr,
                   "[rocksql_bench] Database::Open (%.*s) failed: [%s] %s\n",
                   static_cast<int>(tag.size()), tag.data(),
                   std::string(SqlStateCode(st.sql_state())).c_str(),
                   std::string(st.message()).c_str());
      std::abort();
    }
  }

  // Closes the database (if open) and removes its temp directory without
  // throwing. Safe to call repeatedly.
  void Reset() noexcept {
    db_.reset();
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir_, ec);
      dir_.clear();
    }
  }

  [[nodiscard]] Database* db() const noexcept { return db_.get(); }
  [[nodiscard]] bool is_open() const noexcept { return db_ != nullptr; }
  [[nodiscard]] const std::filesystem::path& dir() const noexcept {
    return dir_;
  }
  [[nodiscard]] std::unique_ptr<Session> NewSession() const {
    return db_->CreateSession();
  }

 private:
  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

}  // namespace rocksql::bench
