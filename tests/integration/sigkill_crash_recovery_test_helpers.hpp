#pragma once

// =============================================================================
// tests/integration/sigkill_crash_recovery_test_helpers.hpp — SIGKILL Harness
// =============================================================================
//
// Shared POSIX `fork()` + async-signal-safe `execve()` + `pipe()` + `SIGKILL`
// subprocess harness and embedded SQL / storage / spill inspection helpers
// shared across:
//   - `tests/integration/sigkill_crash_recovery_test.cpp`
//   - `tests/integration/sigkill_columnar_toast_recovery_test.cpp`
//   - `tests/integration/sigkill_sidecar_recovery_test.cpp`
//
// Why `fork()` + `execve()` self-re-exec instead of raw `fork()`?
//   `rocksql_integration_tests` links dozens of embedded suites into one binary,
//   so RocksDB's process-global `Env::Default()` background thread pool is
//   already running before later tests execute. Performing `fork()` followed
//   immediately by async-signal-safe `execve()` starts each child with a clean
//   process image, fresh RocksDB `Env::Default()` thread pool, and zero
//   inherited mutex/thread-pool state while preserving real `SIGKILL` delivery,
//   `--gtest_filter=SigkillCrashRecoveryTest.<test_name>`, and inherited POSIX
//   pipe file descriptors.
// =============================================================================

#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#else
extern char** environ;
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/test_db_fixture.hpp"

namespace rocksql::sigkill_test {

inline constexpr const char* kEnvChildFlag = "ROCKSQL_SIGKILL_CHILD";
inline constexpr const char* kEnvDataDir = "ROCKSQL_SIGKILL_DIR";
inline constexpr const char* kEnvPipeFd = "ROCKSQL_SIGKILL_PIPE_FD";
inline constexpr const char* kEnvStage = "ROCKSQL_SIGKILL_STAGE";

// =============================================================================
// Temporary Directory & POSIX Subprocess / Pipe Helpers
// =============================================================================

using test::ScopedTempDir;

struct ChildContext {
  bool is_child = false;
  std::filesystem::path data_dir;
  int pipe_fd = -1;
  std::string stage;
};

inline ChildContext GetChildContext() {
  ChildContext ctx;
  const char* flag = std::getenv(kEnvChildFlag);
  if (flag == nullptr || std::strcmp(flag, "1") != 0) {
    return ctx;
  }

  ctx.is_child = true;
  if (const char* dir = std::getenv(kEnvDataDir); dir != nullptr) {
    ctx.data_dir = dir;
  }
  if (const char* fd_str = std::getenv(kEnvPipeFd); fd_str != nullptr) {
    ctx.pipe_fd = std::atoi(fd_str);
  }
  if (const char* stage = std::getenv(kEnvStage); stage != nullptr) {
    ctx.stage = stage;
  }
  return ctx;
}

[[noreturn]] inline void ChildFail(const char* where,
                                   const std::string& detail) {
  std::fprintf(stderr, "[sigkill_child] %s: %s\n", where, detail.c_str());
  std::fflush(stderr);
  ::_exit(42);
}

inline bool WriteAll(int fd, const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t written = 0;
  while (written < len) {
    const ssize_t n = ::write(fd, ptr + written, len - written);
    if (n > 0) {
      written += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

enum class PipeReadStatus : uint8_t {
  OK = 0,
  END_OF_FILE = 1,
  TIMED_OUT = 2,
  ERROR = 3,
};

inline PipeReadStatus ReadExactWithTimeout(int fd, void* data, size_t len,
                                           int timeout_ms) {
  auto* ptr = static_cast<uint8_t*>(data);
  size_t total = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  while (total < len) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return PipeReadStatus::TIMED_OUT;
    }
    const auto rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count());

    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
    if (pr < 0) {
      if (errno == EINTR) {
        continue;
      }
      return PipeReadStatus::ERROR;
    }
    if (pr == 0) {
      return PipeReadStatus::TIMED_OUT;
    }

    const ssize_t n = ::read(fd, ptr + total, len - total);
    if (n > 0) {
      total += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      return (total == 0) ? PipeReadStatus::END_OF_FILE : PipeReadStatus::ERROR;
    }
    if (errno == EINTR) {
      continue;
    }
    return PipeReadStatus::ERROR;
  }

  return PipeReadStatus::OK;
}

inline std::string CurrentExecutablePath() {
#if defined(__APPLE__)
  uint32_t size = 0;
  (void)::_NSGetExecutablePath(nullptr, &size);
  std::string raw(size, '\0');
  if (::_NSGetExecutablePath(raw.data(), &size) != 0) {
    return {};
  }
  raw.resize(std::strlen(raw.c_str()));
  char resolved[PATH_MAX];
  if (::realpath(raw.c_str(), resolved) != nullptr) {
    return std::string(resolved);
  }
  return raw;
#else
  char buf[PATH_MAX];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) {
    return {};
  }
  buf[n] = '\0';
  return std::string(buf);
#endif
}

inline char** CurrentEnviron() {
#if defined(__APPLE__)
  return *::_NSGetEnviron();
#else
  return ::environ;
#endif
}

// RAII handle owning a spawned subprocess and its parent-side read pipe so any
// early `ASSERT_*` failure still sends `SIGKILL`, reaps the child, and closes
// the pipe cleanly with zero leaked orphan processes or file descriptors.
class SpawnedChild {
 public:
  SpawnedChild() = default;

  ~SpawnedChild() { Cleanup(); }

  SpawnedChild(const SpawnedChild&) = delete;
  SpawnedChild& operator=(const SpawnedChild&) = delete;

  bool Spawn(std::string_view test_name, const std::filesystem::path& data_dir,
             std::string_view stage) {
    Cleanup();

    const std::string exe_path = CurrentExecutablePath();
    if (exe_path.empty()) {
      return false;
    }

    int fds[2] = {-1, -1};
    if (::pipe(fds) != 0) {
      return false;
    }

    // Keep the child write end open across `execve()` and mark the parent read
    // end close-on-exec so only the intended pipe fd crosses into the child.
    (void)::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(fds[1], F_SETFD, 0);

    const int devnull_fd = ::open("/dev/null", O_WRONLY);
    if (devnull_fd < 0) {
      ::close(fds[0]);
      ::close(fds[1]);
      return false;
    }

    // Prepare immutable `argv` and `envp` buffers strictly BEFORE `fork()` so
    // the child executes only async-signal-safe syscalls between `fork()` and
    // `execve()`.
    std::vector<std::string> argv_storage;
    argv_storage.push_back(exe_path);
    argv_storage.push_back("--gtest_filter=SigkillCrashRecoveryTest." +
                           std::string(test_name));
    argv_storage.push_back("--gtest_brief=1");

    std::vector<char*> argv;
    argv.reserve(argv_storage.size() + 1);
    for (std::string& arg : argv_storage) {
      argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    std::vector<std::string> env_storage;
    if (char** env = CurrentEnviron(); env != nullptr) {
      for (char** p = env; *p != nullptr; ++p) {
        const std::string_view entry(*p);
        if (entry.starts_with(std::string(kEnvChildFlag) + "=") ||
            entry.starts_with(std::string(kEnvDataDir) + "=") ||
            entry.starts_with(std::string(kEnvPipeFd) + "=") ||
            entry.starts_with(std::string(kEnvStage) + "=")) {
          continue;
        }
        env_storage.emplace_back(entry);
      }
    }
    env_storage.push_back(std::string(kEnvChildFlag) + "=1");
    env_storage.push_back(std::string(kEnvDataDir) + "=" + data_dir.string());
    env_storage.push_back(std::string(kEnvPipeFd) + "=" +
                          std::to_string(fds[1]));
    env_storage.push_back(std::string(kEnvStage) + "=" + std::string(stage));

    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& kv : env_storage) {
      envp.push_back(kv.data());
    }
    envp.push_back(nullptr);

    const pid_t child_pid = ::fork();
    if (child_pid < 0) {
      ::close(fds[0]);
      ::close(fds[1]);
      ::close(devnull_fd);
      return false;
    }

    if (child_pid == 0) {
      ::close(fds[0]);
      if (devnull_fd != STDOUT_FILENO) {
        (void)::dup2(devnull_fd, STDOUT_FILENO);
        ::close(devnull_fd);
      }
      ::execve(exe_path.c_str(), argv.data(), envp.data());
      ::_exit(127);
    }

    ::close(fds[1]);
    ::close(devnull_fd);

    pid_ = child_pid;
    read_fd_ = fds[0];
    reaped_ = false;
    return true;
  }

  [[nodiscard]] pid_t pid() const noexcept { return pid_; }
  [[nodiscard]] int read_fd() const noexcept { return read_fd_; }

  void SendSigkill() {
    if (pid_ > 0 && !reaped_) {
      (void)::kill(pid_, SIGKILL);
    }
  }

  void ExpectDiedFromSigkill(int timeout_ms = 30000) {
    ASSERT_GT(pid_, 0);
    ASSERT_FALSE(reaped_);

    int status = 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    for (;;) {
      const pid_t rc = ::waitpid(pid_, &status, WNOHANG);
      if (rc == pid_) {
        reaped_ = true;
        break;
      }
      if (rc < 0) {
        if (errno == EINTR) {
          continue;
        }
        FAIL() << "waitpid failed with errno=" << errno;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        (void)::kill(pid_, SIGKILL);
        while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
        reaped_ = true;
        FAIL() << "Timed out waiting for child pid=" << pid_ << " to terminate";
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    if (WIFEXITED(status)) {
      FAIL() << "Expected child to die from SIGKILL, but it exited with code "
             << WEXITSTATUS(status);
    }
    ASSERT_TRUE(WIFSIGNALED(status))
        << "Expected child to be terminated by signal, raw status=" << status;
    ASSERT_EQ(WTERMSIG(status), SIGKILL)
        << "Expected SIGKILL (" << SIGKILL << "), got signal "
        << WTERMSIG(status);
  }

 private:
  void Cleanup() {
    if (read_fd_ >= 0) {
      ::close(read_fd_);
      read_fd_ = -1;
    }
    if (pid_ > 0 && !reaped_) {
      (void)::kill(pid_, SIGKILL);
      int st = 0;
      while (::waitpid(pid_, &st, 0) < 0 && errno == EINTR) {}
      reaped_ = true;
    }
    pid_ = -1;
  }

  pid_t pid_ = -1;
  int read_fd_ = -1;
  bool reaped_ = false;
};

// =============================================================================
// Embedded SQL, Storage & Spill Inspection Helpers
// =============================================================================

inline QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

inline int32_t QueryInt4Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt4();
}

inline int64_t QueryInt8Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt8();
}

inline std::string QueryTextScalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
}

inline void ChildMustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    ChildFail("ChildMustExec",
              std::string(sql) + " -> " + res.status().message());
  }
}

inline std::string MakePaddedTag(int id, size_t pad_len,
                                 std::string_view prefix) {
  std::string out(prefix);
  out += "_" + std::to_string(id) + "_";
  if (out.size() < pad_len) {
    out.append(pad_len - out.size(), static_cast<char>('a' + (id % 26)));
  }
  return out;
}

inline std::string BuildBulkIdGrpValInsertSql(std::string_view table,
                                              int start_id, int count,
                                              int grp_mod, size_t pad_len,
                                              std::string_view tag_prefix) {
  std::string sql = "INSERT INTO " + std::string(table) + " VALUES ";
  sql.reserve(static_cast<size_t>(count) * (pad_len + 32) + 64);
  for (int i = 0; i < count; ++i) {
    const int id = start_id + i;
    if (i > 0) {
      sql += ", ";
    }
    sql += "(" + std::to_string(id) + ", " + std::to_string(id % grp_mod) +
           ", '" + MakePaddedTag(id, pad_len, tag_prefix) + "')";
  }
  return sql;
}

inline size_t CountSysKeysWithPrefix(const RocksEngine* engine,
                                     std::string_view prefix) {
  auto it = engine->NewSysPrefixIterator(prefix);
  size_t count = 0;
  for (it->Seek(prefix); it->Valid(); it->Next()) {
    if (!it->Key().starts_with(prefix)) {
      break;
    }
    ++count;
  }
  EXPECT_TRUE(it->status().ok()) << it->status().message();
  return count;
}

inline size_t CountSpillFiles(const std::filesystem::path& tmp_dir) {
  if (!std::filesystem::exists(tmp_dir)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    if (entry.path().filename().string().ends_with(".spill")) {
      ++count;
    }
  }
  return count;
}

inline size_t CountTmpFilesRecursive(const std::filesystem::path& root) {
  std::error_code ec;
  if (!std::filesystem::exists(root, ec) ||
      !std::filesystem::is_directory(root, ec)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(root, ec)) {
    if (ec || !entry.is_regular_file(ec)) {
      continue;
    }
    const std::string name = entry.path().filename().string();
    if (name.find(".tmp") != std::string::npos) {
      ++count;
    }
  }
  return count;
}

}  // namespace rocksql::sigkill_test
