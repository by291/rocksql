// =============================================================================
// tests/integration/sigkill_crash_recovery_test.cpp — Real SIGKILL Crash Suite
// =============================================================================
//
// End-to-end crash-recovery integration suite spawning real OS subprocesses
// (`fork()` + async-signal-safe `execve()` + POSIX `pipe()` + `kill(SIGKILL)` /
// `raise(SIGKILL)` + `waitpid()`) against real `Database::Open()` instances on
// temporary disk directories.
//
// Why `fork()` + `execve()` self-re-exec instead of raw `fork()`?
//   `rocksql_integration_tests` links dozens of embedded suites into one binary,
//   so RocksDB's process-global `Env::Default()` background thread pool is
//   already running before later tests execute. Performing `fork()` followed
//   immediately by async-signal-safe `execve()` starts each child with a clean
//   process image, fresh RocksDB `Env::Default()` thread pool, and zero
//   inherited mutex/thread-pool state while preserving real `SIGKILL` delivery
//   and inherited POSIX pipe file descriptors.
//
// Scenarios:
//   1. SigkillMidGroupCommitSyncWalDurabilityAndAtomicity:
//      8 concurrent writers under `sync_wal = true` transferring balances and
//      logging committed sequence numbers; parent sends `SIGKILL` mid-flight
//      and verifies 100% durability of acknowledged commits, exact balance
//      conservation, and 1:1 PK/secondary-index parity.
//   2. SigkillMidLargeTxnChunkedPreWriteAndDoubleCrashIdempotentRecovery:
//      Multi-chunk DML pre-write (`UPDATE` + `DELETE` + `INSERT`) killed via
//      `raise(SIGKILL)` at Chunk 2, followed by a second `SIGKILL` mid-recovery
//      at recovery Chunk 1, verifying 100% idempotent restoration of all pre-crash
//      rows and secondary indexes and complete `pending_large_txn:*` cleanup.
//   3. SigkillMidTransactionalDdlAndO1TruncateConsistency:
//      Transactional `CREATE TABLE` + `CREATE INDEX`, O(1) `TRUNCATE TABLE`,
//      `ALTER TABLE ADD COLUMN` + `UPDATE`, and `DROP TABLE` interrupted mid-
//      stream by `SIGKILL`, verifying mutual consistency across `cf_meta`,
//      `cf_data`, `cf_index`, and `cf_sys["gc_drop:*"]` plus clean `VACUUM`
//      reclamation.
//   4. SigkillMismatchedFullHistoryTsLowHarmonizesAllThreeUdtCfs:
//      Advances `full_history_ts_low` on `cf_data` strictly ahead of `cf_index`
//      and `cf_meta` (and ahead of `meta:last_commit_ts`) then calls
//      `raise(SIGKILL)`, verifying `RocksEngine::Open()` harmonizes all three
//      UDT CFs and `TxnManager` recovers `CurrentTimestamp() >= target_ts`.
//   5. SigkillMidSequenceLeaseRolloverPreservesStrictMonotonicity:
//      Allocates user `SEQUENCE` values (`nextval`) and keyless table `_rowid`
//      values across lease boundaries (256 and 1,024) until `SIGKILL`, verifying
//      strict post-restart monotonicity and zero duplicate IDs or collisions.
//   6. SigkillOrphanedSpillFilesCleanedUpOnReopen:
//      Spills >= 2 `.spill` files under an active uncommitted transaction then
//      receives `SIGKILL`, verifying orphaned `.spill` files remain on disk
//      immediately after crash and are 100% removed on `Database::Open()`.
//   7. SigkillMidColumnarWritesAndFlushZeroWalRecovery:
//      Creates a columnar-replica table (`sync_wal = true`), flushes batch 1
//      via `VACUUM`, streams concurrent OLTP `INSERT`/`UPDATE`/`DELETE` commits
//      alongside concurrent `VACUUM` flushes, delivers `SIGKILL` mid-flight,
//      and verifies zero data loss, zero `.tmp` leftovers, clean Zero-WAL tail
//      replay, bit-for-bit RowStore vs `ColumnarScan` parity, and `READY` /
//      `lag_ts = 0` telemetry on reopen.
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
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "columnar/columnar_manager.hpp"
#include "columnar/columnar_manifest.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "graph_index/graph_format.hpp"
#include "graph_index/graph_index.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "runtime/spill_engine.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "text_index/bm25_format.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/hnsw_format.hpp"
#include "vector_index/vector_index_manager.hpp"

using namespace rocksql;

namespace {

constexpr const char* kEnvChildFlag = "ROCKSQL_SIGKILL_CHILD";
constexpr const char* kEnvDataDir = "ROCKSQL_SIGKILL_DIR";
constexpr const char* kEnvPipeFd = "ROCKSQL_SIGKILL_PIPE_FD";
constexpr const char* kEnvStage = "ROCKSQL_SIGKILL_STAGE";

// =============================================================================
// Temporary Directory & POSIX Subprocess / Pipe Helpers
// =============================================================================

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() /
             (name + "_" + std::to_string(static_cast<long>(::getpid())))) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct ChildContext {
  bool is_child = false;
  std::filesystem::path data_dir;
  int pipe_fd = -1;
  std::string stage;
};

ChildContext GetChildContext() {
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

[[noreturn]] void ChildFail(const char* where, const std::string& detail) {
  std::fprintf(stderr, "[sigkill_child] %s: %s\n", where, detail.c_str());
  std::fflush(stderr);
  ::_exit(42);
}

bool WriteAll(int fd, const void* data, size_t len) {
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

PipeReadStatus ReadExactWithTimeout(int fd, void* data, size_t len,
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

std::string CurrentExecutablePath() {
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

char** CurrentEnviron() {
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

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

int32_t QueryInt4Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt4();
}

int64_t QueryInt8Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt8();
}

std::string QueryTextScalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
}

void ChildMustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    ChildFail("ChildMustExec",
              std::string(sql) + " -> " + res.status().message());
  }
}

std::string MakePaddedTag(int id, size_t pad_len, std::string_view prefix) {
  std::string out(prefix);
  out += "_" + std::to_string(id) + "_";
  if (out.size() < pad_len) {
    out.append(pad_len - out.size(), static_cast<char>('a' + (id % 26)));
  }
  return out;
}

std::string BuildBulkIdGrpValInsertSql(std::string_view table, int start_id,
                                       int count, int grp_mod, size_t pad_len,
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

size_t CountSysKeysWithPrefix(const RocksEngine* engine,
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

size_t CountSpillFiles(const std::filesystem::path& tmp_dir) {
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

// =============================================================================
// Scenario 3 State Verification Helper
// =============================================================================

// Returns `true` iff table `ddl_t_<cycle>` and index `idx_ddl_<cycle>` match
// the exact atomic committed state for `step` across `cf_meta`, `cf_data`, and
// `cf_index` (0 = not yet created, 1 = created + indexed + 3 rows, 2 = O(1)
// truncated + 2 rows, 3 = altered + updated, 4 = dropped).
bool MatchesExactDdlStepState(Database* db, Session* sess, int cycle, int step,
                              std::string* mismatch_reason) {
  const std::string tbl = "ddl_t_" + std::to_string(cycle);
  const std::string idx = "idx_ddl_" + std::to_string(cycle);

  auto tbl_meta = db->catalog()->View().GetTable("public", tbl);
  auto idx_meta = db->catalog()->View().GetIndex("public", idx);

  if (step == 0 || step == 4) {
    if (tbl_meta.ok()) {
      *mismatch_reason =
          tbl + " still present in catalog for step " + std::to_string(step);
      return false;
    }
    if (idx_meta.ok()) {
      *mismatch_reason =
          idx + " still present in catalog for step " + std::to_string(step);
      return false;
    }
    auto q = sess->Execute("SELECT COUNT(*) FROM " + tbl);
    if (q.ok() || q.status().sql_state() != SqlState::UNDEFINED_TABLE) {
      *mismatch_reason = "expected UNDEFINED_TABLE for " + tbl + ", got " +
                         q.status().message();
      return false;
    }
    return true;
  }

  if (!tbl_meta.ok()) {
    *mismatch_reason =
        tbl + " missing from catalog for step " + std::to_string(step);
    return false;
  }
  if (!idx_meta.ok()) {
    *mismatch_reason =
        idx + " missing from catalog for step " + std::to_string(step);
    return false;
  }

  const auto& entry = *tbl_meta.value();
  if (step == 1) {
    if (entry.columns.size() != 3u) {
      *mismatch_reason = tbl + " step 1 column count mismatch";
      return false;
    }
    if (QueryInt8Scalar(sess, "SELECT COUNT(*) FROM " + tbl) != 3) {
      *mismatch_reason = tbl + " step 1 row count != 3";
      return false;
    }
    if (QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 10") != 2 ||
        QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 20") != 1) {
      *mismatch_reason = tbl + " step 1 index count mismatch";
      return false;
    }
    if (QueryTextScalar(sess, "SELECT val FROM " + tbl + " WHERE id = 1") !=
        "a1") {
      *mismatch_reason = tbl + " step 1 row payload mismatch";
      return false;
    }
    return true;
  }

  if (step == 2) {
    if (entry.columns.size() != 3u) {
      *mismatch_reason = tbl + " step 2 column count mismatch";
      return false;
    }
    if (entry.storage_id == 0 || entry.storage_id == entry.table_id) {
      *mismatch_reason = tbl + " step 2 missing O(1) swapped storage_id";
      return false;
    }
    if (QueryInt8Scalar(sess, "SELECT COUNT(*) FROM " + tbl) != 2) {
      *mismatch_reason = tbl + " step 2 row count != 2";
      return false;
    }
    if (QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 1") != 1 ||
        QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 2") != 1 ||
        QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 10") != 0) {
      *mismatch_reason = tbl + " step 2 index parity mismatch after TRUNCATE";
      return false;
    }
    if (QueryTextScalar(sess, "SELECT val FROM " + tbl + " WHERE id = 10") !=
        "b10") {
      *mismatch_reason = tbl + " step 2 row payload mismatch";
      return false;
    }
    return true;
  }

  if (step == 3) {
    if (entry.columns.size() != 4u) {
      *mismatch_reason =
          tbl + " step 3 expected 4 columns after ALTER ADD COLUMN";
      return false;
    }
    if (entry.storage_id == 0 || entry.storage_id == entry.table_id) {
      *mismatch_reason = tbl + " step 3 missing O(1) swapped storage_id";
      return false;
    }
    if (QueryInt8Scalar(sess, "SELECT COUNT(*) FROM " + tbl) != 2) {
      *mismatch_reason = tbl + " step 3 row count != 2";
      return false;
    }
    if (QueryTextScalar(sess, "SELECT tag FROM " + tbl + " WHERE id = 10") !=
            "v2" ||
        QueryTextScalar(sess, "SELECT tag FROM " + tbl + " WHERE id = 20") !=
            "v1") {
      *mismatch_reason = tbl + " step 3 altered column values mismatch";
      return false;
    }
    if (QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 11") != 1 ||
        QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 2") != 1 ||
        QueryInt8Scalar(
            sess, "SELECT COUNT(*) FROM " + tbl + " WHERE grp = 1") != 0) {
      *mismatch_reason = tbl + " step 3 index parity mismatch after UPDATE";
      return false;
    }
    return true;
  }

  *mismatch_reason = "invalid step";
  return false;
}

}  // namespace

// =============================================================================
// Scenario 1: Mid-Group-Commit `SIGKILL` (`sync_wal=true`, 8 Concurrent Writers)
// =============================================================================

TEST(SigkillCrashRecoveryTest,
     SigkillMidGroupCommitSyncWalDurabilityAndAtomicity) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.group_commit_delay_us = 1000;
    cfg.group_commit_max_batch_size = 64;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S1 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    {
      auto admin = db->CreateSession();
      ChildMustExec(admin.get(),
                    "CREATE TABLE accounts ("
                    "id INT PRIMARY KEY, "
                    "grp INT NOT NULL, "
                    "bal INT NOT NULL)");
      ChildMustExec(admin.get(), "CREATE INDEX idx_acc_grp ON accounts (grp)");
      ChildMustExec(admin.get(),
                    "CREATE TABLE committed_log (seq INT PRIMARY KEY)");

      std::string seed_sql = "INSERT INTO accounts VALUES ";
      for (int id = 1; id <= 20; ++id) {
        if (id > 1) {
          seed_sql += ", ";
        }
        seed_sql += "(" + std::to_string(id) + ", " + std::to_string(id % 5) +
                    ", 1000)";
      }
      ChildMustExec(admin.get(), seed_sql);
    }

    constexpr int kWriters = 8;
    std::atomic<int32_t> next_seq{1};
    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;

    std::vector<std::thread> workers;
    workers.reserve(kWriters);
    for (int w = 0; w < kWriters; ++w) {
      workers.emplace_back([&, w]() {
        auto sess = db->CreateSession();
        std::mt19937 rng(static_cast<uint32_t>(0x9E3779B9u * (w + 1)));
        std::uniform_int_distribution<int> acct_dist(1, 20);

        for (int iter = 0; !pipe_broken.load(std::memory_order_acquire);
             ++iter) {
          // Alternate disjoint thread-owned account pairs and overlapping
          // cross-thread pairs so writers maintain high pipelined group-commit
          // velocity while also exercising real concurrent row updates.
          int a = 0;
          int b = 0;
          if ((iter & 1) == 0) {
            a = w * 2 + 1;
            b = w * 2 + 2;
          } else {
            a = acct_dist(rng);
            b = acct_dist(rng);
            if (a == b) {
              b = (a % 20) + 1;
            }
            if (a > b) {
              std::swap(a, b);
            }
          }

          const int32_t seq = next_seq.fetch_add(1, std::memory_order_relaxed);
          auto r_begin = sess->Execute("BEGIN");
          if (!r_begin.ok()) {
            (void)sess->Execute("ROLLBACK");
            continue;
          }

          auto r1 = sess->Execute(
              "UPDATE accounts SET bal = bal - 10, grp = (grp + 1) % 5 "
              "WHERE id = " +
              std::to_string(a));
          if (!r1.ok()) {
            (void)sess->Execute("ROLLBACK");
            continue;
          }

          auto r2 =
              sess->Execute("UPDATE accounts SET bal = bal + 10 WHERE id = " +
                            std::to_string(b));
          if (!r2.ok()) {
            (void)sess->Execute("ROLLBACK");
            continue;
          }

          auto r3 = sess->Execute("INSERT INTO committed_log VALUES (" +
                                  std::to_string(seq) + ")");
          if (!r3.ok()) {
            (void)sess->Execute("ROLLBACK");
            continue;
          }

          auto r_commit = sess->Execute("COMMIT");
          if (!r_commit.ok()) {
            if (r_commit.status().sql_state() ==
                    SqlState::SERIALIZATION_FAILURE ||
                r_commit.status().sql_state() == SqlState::DEADLOCK_DETECTED) {
              continue;
            }
            ChildFail("S1 COMMIT", r_commit.status().message());
          }

          // Report `seq` strictly AFTER `COMMIT` returns `OK`.
          std::lock_guard<std::mutex> lk(pipe_mu);
          if (!WriteAll(child_ctx.pipe_fd, &seq, sizeof(seq))) {
            pipe_broken.store(true, std::memory_order_release);
            break;
          }
        }
      });
    }

    for (std::thread& t : workers) {
      t.join();
    }
    ::_exit(43);
  }

  ScopedTempDir tmp("rocksql_sigkill_s1_group_commit");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidGroupCommitSyncWalDurabilityAndAtomicity",
                          tmp.path, "run"));

  std::vector<int32_t> acked_seqs;
  constexpr size_t kMinAcksBeforeKill = 40;
  while (acked_seqs.size() < kMinAcksBeforeKill) {
    int32_t seq = 0;
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &seq, sizeof(seq), 30000);
    ASSERT_EQ(st, PipeReadStatus::OK)
        << "Failed reading committed seq #" << acked_seqs.size()
        << " from child pipe";
    acked_seqs.push_back(seq);
  }

  // Send real `SIGKILL` mid-flight while all 8 writers are actively committing.
  child.SendSigkill();

  // Drain any final acknowledged `seq`s already written to the kernel pipe
  // right before `SIGKILL` landed.
  for (;;) {
    int32_t seq = 0;
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &seq, sizeof(seq), 5000);
    if (st == PipeReadStatus::OK) {
      acked_seqs.push_back(seq);
      continue;
    }
    ASSERT_EQ(st, PipeReadStatus::END_OF_FILE);
    break;
  }

  child.ExpectDiedFromSigkill();
  ASSERT_GE(acked_seqs.size(), kMinAcksBeforeKill);

  // Reopen Database and verify 100% durability, 100% atomicity, and PK/index
  // parity.
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  QueryResult log_qr = MustExecOne(sess.get(), "SELECT seq FROM committed_log");
  std::unordered_set<int32_t> durable_seqs;
  durable_seqs.reserve(log_qr.rows.size());
  for (const auto& row : log_qr.rows) {
    ASSERT_EQ(row.size(), 1u);
    durable_seqs.insert(row[0].GetInt4());
  }

  for (int32_t ack_seq : acked_seqs) {
    EXPECT_TRUE(durable_seqs.contains(ack_seq))
        << "Acknowledged committed seq=" << ack_seq
        << " was lost after SIGKILL!";
  }

  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(bal) FROM accounts"),
            20000);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM accounts"), 20);
  EXPECT_EQ(QueryInt8Scalar(sess.get(),
                            "SELECT COUNT(*) FROM accounts WHERE grp >= 0"),
            20);

  int64_t idx_group_total = 0;
  for (int g = 0; g < 5; ++g) {
    idx_group_total += QueryInt8Scalar(
        sess.get(),
        "SELECT COUNT(*) FROM accounts WHERE grp = " + std::to_string(g));
  }
  EXPECT_EQ(idx_group_total, 20);
}

// =============================================================================
// Scenario 2: Mid-Large-Txn Chunked Pre-Write `SIGKILL` & Double-Crash Recovery
// =============================================================================

TEST(SigkillCrashRecoveryTest,
     SigkillMidLargeTxnChunkedPreWriteAndDoubleCrashIdempotentRecovery) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.txn_buffer_spill_bytes = 32768;
    cfg.txn_commit_chunk_bytes = 64ULL * 1024ULL;
    cfg.txn_max_write_bytes = 0;

    if (child_ctx.stage == "chunk_crash") {
      auto db_res = Database::Open(cfg);
      if (!db_res.ok()) {
        ChildFail("S2 chunk_crash Open", db_res.status().message());
      }
      auto db = std::move(db_res).value();
      auto sess = db->CreateSession();

      // Flush Chunks 0 and 1 (mixed UPDATE + DELETE + INSERT +
      // `pending_large_txn:<ts>:{0,1}` manifests) to disk, then `SIGKILL`
      // immediately before Chunk 2.
      db->txn_manager()->SetLargeTxnChunkHook([](size_t chunk_idx) -> Status {
        if (chunk_idx == 2) {
          std::raise(SIGKILL);
        }
        return Status::Ok();
      });

      ChildMustExec(sess.get(), "BEGIN");
      ChildMustExec(
          sess.get(),
          "UPDATE t SET grp = grp + 100, val = val || '_u' WHERE id <= 80");
      ChildMustExec(sess.get(), "DELETE FROM t WHERE id > 80 AND id <= 140");
      ChildMustExec(sess.get(),
                    BuildBulkIdGrpValInsertSql("t", 201, 200, 10, 600, "ins"));
      (void)sess->Execute("COMMIT");
      ChildFail("S2 chunk_crash",
                "COMMIT returned without triggering chunk_idx == 2 SIGKILL");
    }

    if (child_ctx.stage == "recovery_crash") {
      // Sub-scenario 2b: inject a second real `SIGKILL` during startup recovery
      // at recovery `chunk_idx == 1` (strictly AFTER recovery chunk 0 already
      // wrote partial restorations into RocksDB).
      TxnManager::SetStartupRecoveryChunkHookForTest(
          [](size_t chunk_idx) -> Status {
            if (chunk_idx == 1) {
              std::raise(SIGKILL);
            }
            return Status::Ok();
          });
      auto db_res = Database::Open(cfg);
      ChildFail("S2 recovery_crash",
                "Database::Open returned without triggering recovery "
                "chunk_idx == 1 SIGKILL (status=" +
                    db_res.status().message() + ")");
    }

    ChildFail("S2 unknown stage", child_ctx.stage);
  }

  ScopedTempDir tmp("rocksql_sigkill_s2_large_txn_double_crash");

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.txn_buffer_spill_bytes = 32768;
  cfg.txn_commit_chunk_bytes = 64ULL * 1024ULL;
  cfg.txn_max_write_bytes = 0;

  // Seed 200 initial rows (`v0`) + secondary index `idx_t_grp`, then close DB.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    MustExecOne(sess.get(),
                "CREATE TABLE t (id INT PRIMARY KEY, grp INT NOT NULL, val "
                "TEXT NOT NULL)");
    MustExecOne(sess.get(), "CREATE INDEX idx_t_grp ON t (grp)");
    MustExecOne(sess.get(),
                BuildBulkIdGrpValInsertSql("t", 1, 200, 10, 600, "v0"));
    ASSERT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 200);
  }

  // Child #1: crash via `SIGKILL` midway through multi-chunk pre-write.
  {
    SpawnedChild child1;
    ASSERT_TRUE(child1.Spawn(
        "SigkillMidLargeTxnChunkedPreWriteAndDoubleCrashIdempotentRecovery",
        tmp.path, "chunk_crash"));
    child1.ExpectDiedFromSigkill();
  }

  // Child #2: double-`SIGKILL` midway through startup recovery rollback.
  {
    SpawnedChild child2;
    ASSERT_TRUE(child2.Spawn(
        "SigkillMidLargeTxnChunkedPreWriteAndDoubleCrashIdempotentRecovery",
        tmp.path, "recovery_crash"));
    child2.ExpectDiedFromSigkill();
  }

  // Clean reopen: idempotent recovery MUST leave zero `pending_large_txn:*`
  // keys, exact 200 `v0` rows, exact secondary index counts, and working
  // subsequent commits.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    EXPECT_EQ(CountSysKeysWithPrefix(db->engine(), "pending_large_txn:"), 0u);
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 200);

    QueryResult rows_qr =
        MustExecOne(sess.get(), "SELECT id, grp, val FROM t ORDER BY id");
    ASSERT_EQ(rows_qr.rows.size(), 200u);
    for (int id = 1; id <= 200; ++id) {
      const auto& row = rows_qr.rows[static_cast<size_t>(id - 1)];
      ASSERT_EQ(row.size(), 3u);
      EXPECT_EQ(row[0].GetInt4(), id);
      EXPECT_EQ(row[1].GetInt4(), id % 10);
      EXPECT_EQ(row[2].GetText(), MakePaddedTag(id, 600, "v0"));
    }

    for (int g = 0; g < 10; ++g) {
      EXPECT_EQ(
          QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE grp = " +
                                          std::to_string(g)),
          20);
    }
    EXPECT_EQ(
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE grp >= 100"),
        0);

    // Subsequent writes commit cleanly after recovery.
    MustExecOne(sess.get(), "INSERT INTO t VALUES (999, 9, 'post_recovery')");
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 201);
    EXPECT_EQ(QueryTextScalar(sess.get(), "SELECT val FROM t WHERE id = 999"),
              "post_recovery");
  }
}

// =============================================================================
// Scenario 3: Mid-Transactional DDL & O(1) `TRUNCATE` `SIGKILL` Consistency
// =============================================================================

TEST(SigkillCrashRecoveryTest,
     SigkillMidTransactionalDdlAndO1TruncateConsistency) {
  struct DdlAck {
    int32_t cycle = 0;
    int32_t step = 0;
  };

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S3 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE t0 (id INT PRIMARY KEY, v INT NOT NULL)");
    ChildMustExec(sess.get(), "INSERT INTO t0 VALUES (1, 100)");

    for (int32_t cycle = 1; cycle <= 200; ++cycle) {
      const std::string tbl = "ddl_t_" + std::to_string(cycle);
      const std::string idx = "idx_ddl_" + std::to_string(cycle);

      // Step 1: CREATE TABLE + INSERT + CREATE INDEX in one transaction.
      ChildMustExec(sess.get(), "BEGIN");
      ChildMustExec(sess.get(), "CREATE TABLE " + tbl +
                                    " (id INT PRIMARY KEY, grp INT NOT NULL, "
                                    "val TEXT NOT NULL)");
      ChildMustExec(sess.get(),
                    "INSERT INTO " + tbl +
                        " VALUES (1, 10, 'a1'), (2, 20, 'a2'), (3, 10, 'a3')");
      ChildMustExec(sess.get(),
                    "CREATE INDEX " + idx + " ON " + tbl + " (grp)");
      ChildMustExec(sess.get(), "COMMIT");
      {
        const DdlAck ack{cycle, 1};
        if (!WriteAll(child_ctx.pipe_fd, &ack, sizeof(ack))) {
          ::_exit(43);
        }
      }

      // Step 2: O(1) `storage_id` swap TRUNCATE + re-INSERT.
      ChildMustExec(sess.get(), "BEGIN");
      ChildMustExec(sess.get(), "TRUNCATE TABLE " + tbl);
      ChildMustExec(sess.get(), "INSERT INTO " + tbl +
                                    " VALUES (10, 1, 'b10'), (20, 2, 'b20')");
      ChildMustExec(sess.get(), "COMMIT");
      {
        const DdlAck ack{cycle, 2};
        if (!WriteAll(child_ctx.pipe_fd, &ack, sizeof(ack))) {
          ::_exit(43);
        }
      }

      // Step 3: ALTER TABLE ADD COLUMN + UPDATE mutating indexed column.
      ChildMustExec(sess.get(), "BEGIN");
      ChildMustExec(sess.get(),
                    "ALTER TABLE " + tbl + " ADD COLUMN tag TEXT DEFAULT 'v1'");
      ChildMustExec(
          sess.get(),
          "UPDATE " + tbl + " SET tag = 'v2', grp = grp + 10 WHERE id = 10");
      ChildMustExec(sess.get(), "COMMIT");
      {
        const DdlAck ack{cycle, 3};
        if (!WriteAll(child_ctx.pipe_fd, &ack, sizeof(ack))) {
          ::_exit(43);
        }
      }

      // Step 4: DROP TABLE (enqueues deferred physical drop in `cf_sys`).
      ChildMustExec(sess.get(), "BEGIN");
      ChildMustExec(sess.get(), "DROP TABLE " + tbl);
      ChildMustExec(sess.get(), "COMMIT");
      {
        const DdlAck ack{cycle, 4};
        if (!WriteAll(child_ctx.pipe_fd, &ack, sizeof(ack))) {
          ::_exit(43);
        }
      }
    }
    ::_exit(44);
  }

  ScopedTempDir tmp("rocksql_sigkill_s3_transactional_ddl");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidTransactionalDdlAndO1TruncateConsistency",
                          tmp.path, "run"));

  DdlAck last_ack{0, 0};
  // Let >= 2 full 4-step cycles finish, then kill mid-cycle after Step 2
  // (`TRUNCATE` + re-`INSERT`) of cycle 3 so both deferred drops and active
  // swapped-`storage_id` tables exist at crash time.
  while (!(last_ack.cycle >= 3 && last_ack.step == 2)) {
    DdlAck ack{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &ack, sizeof(ack), 30000);
    ASSERT_EQ(st, PipeReadStatus::OK)
        << "Failed waiting for DDL ack (last cycle=" << last_ack.cycle
        << ", step=" << last_ack.step << ")";
    last_ack = ack;
  }

  child.SendSigkill();

  // Drain any acks written right before `SIGKILL` took effect.
  for (;;) {
    DdlAck ack{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &ack, sizeof(ack), 5000);
    if (st == PipeReadStatus::OK) {
      last_ack = ack;
      continue;
    }
    ASSERT_EQ(st, PipeReadStatus::END_OF_FILE);
    break;
  }

  child.ExpectDiedFromSigkill();
  ASSERT_GE(last_ack.cycle, 3);

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Base table `t0` must be intact.
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t0"), 1);
  EXPECT_EQ(QueryInt4Scalar(sess.get(), "SELECT v FROM t0 WHERE id = 1"), 100);

  // Every prior completed cycle (< `last_ack.cycle`) must be cleanly dropped.
  for (int c = 1; c < last_ack.cycle; ++c) {
    std::string reason;
    EXPECT_TRUE(MatchesExactDdlStepState(db.get(), sess.get(), c, 4, &reason))
        << "Cycle " << c << " failed dropped check: " << reason;
  }

  // The frontier cycle MUST match either its last acknowledged step `S` OR the
  // exact next step (which may have committed cleanly right before `SIGKILL`
  // prevented its pipe ack) — never a torn half-state across `cf_meta` /
  // `cf_data` / `cf_index`.
  if (last_ack.step < 4) {
    std::string reason_cur;
    std::string reason_next;
    const bool ok_cur = MatchesExactDdlStepState(
        db.get(), sess.get(), last_ack.cycle, last_ack.step, &reason_cur);
    const bool ok_next = MatchesExactDdlStepState(
        db.get(), sess.get(), last_ack.cycle, last_ack.step + 1, &reason_next);
    EXPECT_TRUE(ok_cur || ok_next)
        << "Torn DDL state on cycle " << last_ack.cycle << " (last ack step "
        << last_ack.step << "): cur=[" << reason_cur << "] next=["
        << reason_next << "]";
  } else {
    std::string reason_done;
    EXPECT_TRUE(MatchesExactDdlStepState(db.get(), sess.get(), last_ack.cycle,
                                         4, &reason_done))
        << reason_done;
    std::string reason_next0;
    std::string reason_next1;
    const bool ok_next0 = MatchesExactDdlStepState(
        db.get(), sess.get(), last_ack.cycle + 1, 0, &reason_next0);
    const bool ok_next1 = MatchesExactDdlStepState(
        db.get(), sess.get(), last_ack.cycle + 1, 1, &reason_next1);
    EXPECT_TRUE(ok_next0 || ok_next1)
        << "Torn DDL state on successor cycle " << (last_ack.cycle + 1)
        << ": step0=[" << reason_next0 << "] step1=[" << reason_next1 << "]";
  }

  // Verify zero unexpected orphan tables exist in `Catalog`.
  const std::string allowed_frontier_tbl =
      "ddl_t_" + std::to_string(last_ack.cycle);
  const std::string allowed_next_tbl =
      "ddl_t_" + std::to_string(last_ack.cycle + 1);
  for (const auto& t : db->catalog()->View().ListTables()) {
    EXPECT_TRUE(t->table_name == "t0" ||
                t->table_name == allowed_frontier_tbl ||
                t->table_name == allowed_next_tbl)
        << "Unexpected orphan table recovered after SIGKILL: " << t->table_name;
  }

  // Deferred drops persisted in `cf_sys["gc_drop:*"]` from O(1) TRUNCATEs and
  // DROP TABLEs must survive recovery and reclaim cleanly via `RunVacuum()`.
  EXPECT_GT(CountSysKeysWithPrefix(db->engine(), "gc_drop:"), 0u);
  auto vac_res = db->RunVacuum();
  ASSERT_TRUE(vac_res.ok()) << vac_res.status().message();
  EXPECT_EQ(CountSysKeysWithPrefix(db->engine(), "gc_drop:"), 0u);
  EXPECT_EQ(db->catalog()->deferred_drop_queue()->PendingCount(), 0u);

  // Post-VACUUM DDL & DML continue working cleanly.
  MustExecOne(sess.get(),
              "CREATE TABLE post_ddl_ok (id INT PRIMARY KEY, v INT)");
  MustExecOne(sess.get(), "INSERT INTO post_ddl_ok VALUES (7, 77)");
  EXPECT_EQ(
      QueryInt4Scalar(sess.get(), "SELECT v FROM post_ddl_ok WHERE id = 7"),
      77);
}

// =============================================================================
// Scenario 4: Mismatched `full_history_ts_low` Harmonizes All 3 UDT CFs
// =============================================================================

TEST(SigkillCrashRecoveryTest,
     SigkillMismatchedFullHistoryTsLowHarmonizesAllThreeUdtCfs) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S4 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE t (id INT PRIMARY KEY, v INT NOT NULL)");
    ChildMustExec(sess.get(), "CREATE INDEX idx_t_v ON t (v)");
    for (int i = 1; i <= 6; ++i) {
      ChildMustExec(sess.get(), "INSERT INTO t VALUES (" + std::to_string(i) +
                                    ", " + std::to_string(i * 10) + ")");
    }
    ChildMustExec(sess.get(), "UPDATE t SET v = 100 WHERE id = 1");

    // Advance `full_history_ts_low` strictly on `cf_data` above both `0` (left
    // on `cf_index` / `cf_meta`) AND `meta:last_commit_ts` (simulating an idle
    // GC bump interrupted by `SIGKILL` after updating only the first UDT CF).
    const uint64_t cur_ts = db->txn_manager()->CurrentTimestamp();
    const uint64_t target_ts = cur_ts + 2;

    if (Status st = RocksEngineTestAccess::IncreaseSingleCfFullHistoryTsLow(
            db->engine(), RocksEngine::kCfDataName, target_ts);
        !st.ok()) {
      ChildFail("S4 IncreaseSingleCfFullHistoryTsLow", st.message());
    }

    auto data_low = RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
        db->engine(), RocksEngine::kCfDataName);
    auto index_low = RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
        db->engine(), RocksEngine::kCfIndexName);
    auto meta_low = RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
        db->engine(), RocksEngine::kCfMetaName);
    if (!data_low.ok() || !index_low.ok() || !meta_low.ok()) {
      ChildFail("S4 GetSingleCfFullHistoryTsLow", "query failed");
    }
    if (data_low.value() != target_ts || index_low.value() != 0u ||
        meta_low.value() != 0u) {
      ChildFail("S4 mismatch verify",
                "expected cf_data=" + std::to_string(target_ts) +
                    ", cf_index=0, cf_meta=0; got " +
                    std::to_string(data_low.value()) + "/" +
                    std::to_string(index_low.value()) + "/" +
                    std::to_string(meta_low.value()));
    }

    if (!WriteAll(child_ctx.pipe_fd, &target_ts, sizeof(target_ts))) {
      ChildFail("S4 pipe write", "failed sending target_ts");
    }

    std::raise(SIGKILL);
    ::_exit(45);
  }

  ScopedTempDir tmp("rocksql_sigkill_s4_ts_low_harmonize");
  SpawnedChild child;
  ASSERT_TRUE(
      child.Spawn("SigkillMismatchedFullHistoryTsLowHarmonizesAllThreeUdtCfs",
                  tmp.path, "run"));

  uint64_t target_ts = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &target_ts, sizeof(target_ts),
                                 30000),
            PipeReadStatus::OK);
  ASSERT_GT(target_ts, 5u);
  child.ExpectDiedFromSigkill();

  // Reopen Database: `RocksEngine::Open()` MUST harmonize `cf_data`, `cf_index`,
  // and `cf_meta` identically to `target_ts`, and `TxnManager` MUST lift
  // `CurrentTimestamp()` to `>= target_ts`.
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto data_low = RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
      db->engine(), RocksEngine::kCfDataName);
  auto index_low = RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
      db->engine(), RocksEngine::kCfIndexName);
  auto meta_low = RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
      db->engine(), RocksEngine::kCfMetaName);
  ASSERT_TRUE(data_low.ok()) << data_low.status().message();
  ASSERT_TRUE(index_low.ok()) << index_low.status().message();
  ASSERT_TRUE(meta_low.ok()) << meta_low.status().message();

  EXPECT_EQ(data_low.value(), target_ts);
  EXPECT_EQ(index_low.value(), target_ts);
  EXPECT_EQ(meta_low.value(), target_ts);
  EXPECT_EQ(db->engine()->FullHistoryTsLow(), target_ts);
  EXPECT_GE(db->txn_manager()->CurrentTimestamp(), target_ts);

  // Verify table scan, secondary index scan, and a fresh INSERT + COMMIT all
  // succeed cleanly without RocksDB timestamp-floor `InvalidArgument`.
  auto sess = db->CreateSession();
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 6);
  EXPECT_EQ(QueryInt4Scalar(sess.get(), "SELECT v FROM t WHERE id = 1"), 100);
  EXPECT_EQ(QueryInt4Scalar(sess.get(), "SELECT id FROM t WHERE v = 100"), 1);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE v >= 20"),
            6);

  MustExecOne(sess.get(), "INSERT INTO t VALUES (7, 70)");
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 7);
  EXPECT_GT(db->txn_manager()->CurrentTimestamp(), target_ts);
}

// =============================================================================
// Scenario 5: Mid-Sequence Lease Rollover `SIGKILL` Strict Monotonicity
// =============================================================================

TEST(SigkillCrashRecoveryTest,
     SigkillMidSequenceLeaseRolloverPreservesStrictMonotonicity) {
  struct SeqAck {
    int64_t seq_val = 0;
    int64_t rowid_val = 0;
    int64_t committed_rows = 0;
  };

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S5 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(), "CREATE SEQUENCE crash_seq");
    ChildMustExec(sess.get(), "CREATE TABLE crash_keyless (v INT NOT NULL)");

    auto tbl_res = db->catalog()->View().GetTable("public", "crash_keyless");
    if (!tbl_res.ok()) {
      ChildFail("S5 GetTable", tbl_res.status().message());
    }
    const uint32_t keyless_tid = tbl_res.value()->table_id;

    int64_t committed_rows = 0;
    for (int iter = 0; iter < 5000; ++iter) {
      // Advance user sequence by 4 and keyless `_rowid` by 17 per iteration so
      // we cross both the 256 user-sequence lease and 1,024 `_rowid` lease
      // rapidly under `sync_wal = true`.
      auto seq_res = sess->Execute(
          "SELECT nextval('crash_seq') FROM generate_series(1, 4)");
      if (!seq_res.ok() || seq_res.value().empty() ||
          seq_res.value()[0].rows.size() != 4u) {
        ChildFail("S5 nextval",
                  seq_res.ok() ? "bad row count" : seq_res.status().message());
      }
      const int64_t seq_val = seq_res.value()[0].rows[3][0].GetInt8();

      const int64_t base_v = committed_rows + 1;
      std::string ins_sql = "INSERT INTO crash_keyless VALUES ";
      for (int k = 0; k < 16; ++k) {
        if (k > 0) {
          ins_sql += ", ";
        }
        ins_sql += "(" + std::to_string(base_v + k) + ")";
      }
      ChildMustExec(sess.get(), ins_sql);
      committed_rows += 16;

      auto rid_res = db->catalog()->AllocateRowId(keyless_tid);
      if (!rid_res.ok()) {
        ChildFail("S5 AllocateRowId", rid_res.status().message());
      }

      const SeqAck ack{seq_val, rid_res.value(), committed_rows};
      if (!WriteAll(child_ctx.pipe_fd, &ack, sizeof(ack))) {
        ::_exit(43);
      }
    }
    ::_exit(44);
  }

  ScopedTempDir tmp("rocksql_sigkill_s5_seq_lease");
  SpawnedChild child;
  ASSERT_TRUE(
      child.Spawn("SigkillMidSequenceLeaseRolloverPreservesStrictMonotonicity",
                  tmp.path, "run"));

  int64_t max_pre_seq = 0;
  int64_t max_pre_rowid = 0;
  int64_t max_committed_rows = 0;

  while (!(max_pre_seq > 300 && max_pre_rowid > 1100)) {
    SeqAck ack{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &ack, sizeof(ack), 30000);
    ASSERT_EQ(st, PipeReadStatus::OK)
        << "Failed waiting for sequence/rowid ack (max_seq=" << max_pre_seq
        << ", max_rowid=" << max_pre_rowid << ")";
    EXPECT_GT(ack.seq_val, max_pre_seq);
    EXPECT_GT(ack.rowid_val, max_pre_rowid);
    max_pre_seq = ack.seq_val;
    max_pre_rowid = ack.rowid_val;
    max_committed_rows = ack.committed_rows;
  }

  child.SendSigkill();

  // Drain any final pre-kill acks already buffered in the pipe.
  for (;;) {
    SeqAck ack{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &ack, sizeof(ack), 5000);
    if (st == PipeReadStatus::OK) {
      max_pre_seq = std::max(max_pre_seq, ack.seq_val);
      max_pre_rowid = std::max(max_pre_rowid, ack.rowid_val);
      max_committed_rows = std::max(max_committed_rows, ack.committed_rows);
      continue;
    }
    ASSERT_EQ(st, PipeReadStatus::END_OF_FILE);
    break;
  }

  child.ExpectDiedFromSigkill();
  ASSERT_GT(max_pre_seq, 300);
  ASSERT_GT(max_pre_rowid, 1100);

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  auto tbl_res = db->catalog()->View().GetTable("public", "crash_keyless");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  const uint32_t keyless_tid = tbl_res.value()->table_id;

  // User sequence must advance strictly past every pre-crash value with zero
  // duplicates.
  const int64_t post_seq =
      QueryInt8Scalar(sess.get(), "SELECT nextval('crash_seq')");
  EXPECT_GT(post_seq, max_pre_seq);

  int64_t prev_seq = post_seq;
  for (int i = 0; i < 20; ++i) {
    const int64_t next_val =
        QueryInt8Scalar(sess.get(), "SELECT nextval('crash_seq')");
    EXPECT_EQ(next_val, prev_seq + 1);
    prev_seq = next_val;
  }

  // Keyless `_rowid` allocator must advance strictly past every pre-crash
  // `_rowid`, and fresh inserts must commit with zero PK/duplicate collisions.
  auto post_rid = db->catalog()->AllocateRowId(keyless_tid);
  ASSERT_TRUE(post_rid.ok()) << post_rid.status().message();
  EXPECT_GT(post_rid.value(), max_pre_rowid);

  const int64_t pre_insert_count =
      QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM crash_keyless");
  EXPECT_GE(pre_insert_count, max_committed_rows);

  MustExecOne(sess.get(),
              "INSERT INTO crash_keyless VALUES (900001), (900002), (900003)");
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM crash_keyless"),
            pre_insert_count + 3);
  EXPECT_EQ(
      QueryInt8Scalar(sess.get(),
                      "SELECT COUNT(*) FROM crash_keyless WHERE v >= 900001"),
      3);
}

// =============================================================================
// Scenario 6: Orphaned `.spill` File Cleanup on Reopen After `SIGKILL`
// =============================================================================

TEST(SigkillCrashRecoveryTest, SigkillOrphanedSpillFilesCleanedUpOnReopen) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.txn_buffer_spill_bytes = 4096;
    cfg.txn_max_write_bytes = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S6 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    const std::filesystem::path tmp_dir = child_ctx.data_dir / "tmp";

    auto sess1 = db->CreateSession();
    ChildMustExec(sess1.get(),
                  "CREATE TABLE spill_t ("
                  "id INT PRIMARY KEY, "
                  "grp INT NOT NULL, "
                  "payload TEXT NOT NULL)");

    // Open uncommitted spilled transactions across `sess1` (with savepoint
    // undo spill) and `sess2` until >= 2 `.spill` files exist on disk in
    // `<data_dir>/tmp`.
    ChildMustExec(sess1.get(), "BEGIN");
    ChildMustExec(sess1.get(),
                  BuildBulkIdGrpValInsertSql("spill_t", 1, 60, 10, 400, "sp1"));
    ChildMustExec(sess1.get(), "SAVEPOINT sp_undo");
    ChildMustExec(sess1.get(), BuildBulkIdGrpValInsertSql("spill_t", 61, 60, 10,
                                                          400, "sp2"));

    auto sess2 = db->CreateSession();
    ChildMustExec(sess2.get(), "BEGIN");
    ChildMustExec(sess2.get(), BuildBulkIdGrpValInsertSql("spill_t", 1001, 60,
                                                          10, 400, "sp3"));

    const uint64_t spill_count =
        static_cast<uint64_t>(CountSpillFiles(tmp_dir));
    if (spill_count < 2u) {
      ChildFail("S6 spill file count", "expected >= 2 .spill files, got " +
                                           std::to_string(spill_count));
    }

    if (!WriteAll(child_ctx.pipe_fd, &spill_count, sizeof(spill_count))) {
      ChildFail("S6 pipe write", "failed notifying parent");
    }

    // Hold both spilled transactions open until parent delivers `SIGKILL`.
    for (;;) {
      ::pause();
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_s6_spill_cleanup");
  const std::filesystem::path tmp_dir = tmp.path / "tmp";

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillOrphanedSpillFilesCleanedUpOnReopen",
                          tmp.path, "run"));

  uint64_t child_reported_spills = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &child_reported_spills,
                                 sizeof(child_reported_spills), 30000),
            PipeReadStatus::OK);
  ASSERT_GE(child_reported_spills, 2u);
  ASSERT_GE(CountSpillFiles(tmp_dir), 2u);

  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  // Immediately after `SIGKILL`, the orphaned `.spill` files MUST still reside
  // on disk (proving no graceful destructors ran in the child).
  ASSERT_GE(CountSpillFiles(tmp_dir), 2u);

  // Reopen Database: boot-time cleanup MUST remove 100% of orphaned `.spill`
  // files and report zero active spill bytes or handles.
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.txn_buffer_spill_bytes = 4096;
  cfg.txn_max_write_bytes = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  EXPECT_EQ(CountSpillFiles(tmp_dir), 0u);
  const SpillEngineStats stats = db->spill_engine()->GetStats();
  EXPECT_EQ(stats.live_disk_bytes, 0u);
  EXPECT_EQ(stats.active_blocks, 0u);
  EXPECT_EQ(stats.active_stream_files, 0u);
  EXPECT_EQ(stats.active_sorted_files, 0u);

  auto sess = db->CreateSession();
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM spill_t"), 0);
}

// =============================================================================
// Scenario 7: Mid-OLTP-Write + Active Columnar Flush `SIGKILL` & Zero-WAL
//             Tail Replay Recovery (`manifest.pb` + RocksDB UDT Delta Replay)
// =============================================================================

namespace {

struct CommittedColumnarOp {
  // 0 = batch-1 flushed & ready, 1 = INSERT, 2 = UPDATE, 3 = DELETE
  int32_t kind = 0;
  int32_t target_id = 0;
  int64_t val = 0;
};

size_t CountTmpFilesRecursive(const std::filesystem::path& root) {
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

void ExpectColVsRowParity(Session* sess, std::string_view sql) {
  MustExecOne(sess, "SET enable_columnar_scan = on");
  QueryResult col_qr = MustExecOne(sess, sql);

  MustExecOne(sess, "SET enable_columnar_scan = off");
  QueryResult row_qr = MustExecOne(sess, sql);

  MustExecOne(sess, "SET enable_columnar_scan = on");

  ASSERT_EQ(col_qr.rows.size(), row_qr.rows.size()) << sql;
  for (size_t r = 0; r < col_qr.rows.size(); ++r) {
    ASSERT_EQ(col_qr.rows[r].size(), row_qr.rows[r].size()) << sql;
    for (size_t c = 0; c < col_qr.rows[r].size(); ++c) {
      EXPECT_EQ(col_qr.rows[r][c], row_qr.rows[r][c])
          << sql << " row=" << r << " col=" << c;
    }
  }
}

}  // namespace

TEST(SigkillCrashRecoveryTest,
     SigkillMidColumnarWritesAndFlushZeroWalRecovery) {
  constexpr int kBatch1Rows = 1200;

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S7 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    {
      auto admin = db->CreateSession();
      ChildMustExec(
          admin.get(),
          "CREATE TABLE col_crash ("
          "  id INT PRIMARY KEY,"
          "  grp INT NOT NULL,"
          "  val BIGINT NOT NULL,"
          "  p1 TEXT NOT NULL, p2 TEXT NOT NULL, p3 TEXT NOT NULL,"
          "  p4 TEXT NOT NULL, p5 TEXT NOT NULL, p6 TEXT NOT NULL"
          ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
          "        columnar_row_group_rows = 1024)");

      // Seed Batch 1 (`id = 1..1200`, `val = id * 10`) and flush to immutable
      // `.pax` + `manifest.pb` via `VACUUM` to establish a durable checkpoint.
      ChildMustExec(admin.get(),
                    "INSERT INTO col_crash "
                    "SELECT g, g % 16, CAST(g AS BIGINT) * 10, "
                    "  repeat('a', 80), repeat('b', 80), repeat('c', 80), "
                    "  repeat('d', 80), repeat('e', 80), repeat('f', 80) "
                    "FROM generate_series(1, " +
                        std::to_string(kBatch1Rows) + ") AS g");
      ChildMustExec(admin.get(), "ANALYZE col_crash");
      auto vac_st = db->RunVacuum();
      if (!vac_st.ok()) {
        ChildFail("S7 Batch1 RunVacuum", vac_st.status().message());
      }

      // Plant a stray `.tmp` artifact inside the replica directory so reopen
      // deterministically exercises crash-time `.tmp` cleanup in addition to
      // any live mid-flush temp files.
      auto tbl_res = db->catalog()->GetTable("public", "col_crash");
      if (!tbl_res.ok() || !tbl_res.value()->columnar_replica.has_value()) {
        ChildFail("S7 catalog lookup", "col_crash replica missing");
      }
      const std::filesystem::path stray_tmp =
          std::filesystem::path(db->columnar_manager()->ReplicaDirPath(
              tbl_res.value()->columnar_replica->replica_id)) /
          "interrupted_flush.tmp";
      {
        std::ofstream ofs(stray_tmp, std::ios::binary | std::ios::trunc);
        ofs << "partial-uncommitted-flush";
      }
    }

    // Notify parent that Batch 1 + initial `VACUUM` checkpoint is on disk.
    const CommittedColumnarOp ready_marker{0, kBatch1Rows, 0};
    if (!WriteAll(child_ctx.pipe_fd, &ready_marker, sizeof(ready_marker))) {
      ChildFail("S7 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;

    // Writer 0: Disjoint committed `INSERT`s (`id >= 2001`).
    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int id = 2001; !pipe_broken.load(std::memory_order_acquire); ++id) {
        const int64_t val = static_cast<int64_t>(id) * 100;
        auto res = sess->Execute(
            "INSERT INTO col_crash VALUES (" + std::to_string(id) + ", " +
            std::to_string(id % 16) + ", " + std::to_string(val) +
            ", repeat('i', 80), repeat('i', 80), repeat('i', 80), "
            "repeat('i', 80), repeat('i', 80), repeat('i', 80))");
        if (!res.ok()) {
          ChildFail("S7 INSERT", res.status().message());
        }
        const CommittedColumnarOp op{1, id, val};
        std::lock_guard<std::mutex> lk(pipe_mu);
        if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
          pipe_broken.store(true, std::memory_order_release);
          return;
        }
      }
    });

    // Writer 1: Disjoint monotonic `UPDATE`s (`id` in `[1, 200]`, adding `+10`
    // each commit so durability is strictly monotonic per PK).
    std::thread updater([&]() {
      auto sess = db->CreateSession();
      std::vector<int64_t> cur_vals(201, 0);
      for (int id = 1; id <= 200; ++id) {
        cur_vals[id] = static_cast<int64_t>(id) * 10;
      }
      for (int step = 0; !pipe_broken.load(std::memory_order_acquire); ++step) {
        const int id = 1 + (step % 200);
        const int64_t next_val = cur_vals[id] + 10;
        auto res = sess->Execute(
            "UPDATE col_crash SET val = " + std::to_string(next_val) +
            " WHERE id = " + std::to_string(id));
        if (!res.ok()) {
          ChildFail("S7 UPDATE", res.status().message());
        }
        cur_vals[id] = next_val;
        const CommittedColumnarOp op{2, id, next_val};
        std::lock_guard<std::mutex> lk(pipe_mu);
        if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
          pipe_broken.store(true, std::memory_order_release);
          return;
        }
      }
    });

    // Writer 2: Disjoint `DELETE`s (`id` in `[501, 900]`).
    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int id = 501;
           id <= 900 && !pipe_broken.load(std::memory_order_acquire); ++id) {
        auto res = sess->Execute("DELETE FROM col_crash WHERE id = " +
                                 std::to_string(id));
        if (!res.ok()) {
          ChildFail("S7 DELETE", res.status().message());
        }
        const CommittedColumnarOp op{3, id, 0};
        std::lock_guard<std::mutex> lk(pipe_mu);
        if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
          pipe_broken.store(true, std::memory_order_release);
          return;
        }
      }
      while (!pipe_broken.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });

    // Background `VACUUM` / columnar flush & compaction thread running
    // concurrently so `SIGKILL` hits active flush / manifest swap traffic.
    std::thread vacuum_flusher([&]() {
      while (!pipe_broken.load(std::memory_order_acquire)) {
        (void)db->RunVacuum();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    vacuum_flusher.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s7_columnar_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidColumnarWritesAndFlushZeroWalRecovery",
                          tmp.path, "run"));

  // Wait for Batch 1 + initial `VACUUM` flush ready marker.
  CommittedColumnarOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.target_id, kBatch1Rows);

  // Stream committed OLTP ops until all 3 DML kinds (`INSERT`, `UPDATE`,
  // `DELETE`) have logged meaningful committed traffic, then deliver `SIGKILL`
  // mid-flight!
  std::map<int32_t, int64_t> acked_inserts;
  std::map<int32_t, int64_t> acked_updates;
  std::set<int32_t> acked_deletes;
  size_t total_inserts = 0;
  size_t total_updates = 0;
  size_t total_deletes = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (total_inserts < 15u || total_updates < 15u || total_deletes < 15u) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent columnar OLTP ops: ins="
        << total_inserts << " upd=" << total_updates
        << " del=" << total_deletes;

    CommittedColumnarOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts[op.target_id] = op.val;
      ++total_inserts;
    } else if (op.kind == 2) {
      acked_updates[op.target_id] =
          std::max(acked_updates[op.target_id], op.val);
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
      ++total_deletes;
    }
  }

  // Deliver real `SIGKILL` mid-flight while writers + `VACUUM` flusher are live!
  child.SendSigkill();

  // Drain any remaining already-written records from the kernel pipe buffer.
  for (;;) {
    CommittedColumnarOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts[op.target_id] = op.val;
    } else if (op.kind == 2) {
      acked_updates[op.target_id] =
          std::max(acked_updates[op.target_id], op.val);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }

  child.ExpectDiedFromSigkill();

  // Verify `.tmp` file exists on disk right after `SIGKILL` (proving unclean
  // crash without destructors), and confirm durable `manifest.pb` survived
  // intact across `SIGKILL`.
  const std::filesystem::path columnar_dir = tmp.path / "columnar";
  ASSERT_GE(CountTmpFilesRecursive(columnar_dir), 1u);

  ColumnarManifest pre_open_manifest;
  const Status pre_load_st = ColumnarManifest::Load(
      (columnar_dir / "r_1").string(), &pre_open_manifest);
  ASSERT_TRUE(pre_load_st.ok()) << pre_load_st.message();
  ASSERT_GT(pre_open_manifest.applied_ts, 0u);
  ASSERT_FALSE(pre_open_manifest.segments.empty());

  // --- Restart Database on Same `data_dir` (Zero-WAL Recovery) ---------------
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Verify RocksDB's `full_history_ts_low` stayed <= `pre_open_manifest.applied_ts + 1`
  // so `RecoverOnOpen()` took the Zero-WAL `(applied_ts, recovered_ts]` tail
  // replay path rather than discarding durable segments!
  EXPECT_GE(pre_open_manifest.applied_ts + 1, db->engine()->FullHistoryTsLow());

  // 1. Zero leftover `.tmp` files after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(columnar_dir), 0u);

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_columnar_replicas` reports `READY` with
  //    `lag_ts == 0` immediately after Zero-WAL recovery!
  const int64_t row_count_rowstore = [&]() {
    MustExecOne(sess.get(), "SET enable_columnar_scan = off");
    const int64_t n =
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM col_crash");
    MustExecOne(sess.get(), "SET enable_columnar_scan = on");
    return n;
  }();

  QueryResult tel = MustExecOne(
      sess.get(),
      "SELECT state, applied_ts, visible_ts, lag_ts, live_rows, delta_rows "
      "FROM pg_catalog.rocksql_columnar_replicas "
      "WHERE table_name = 'col_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_GT(tel.rows[0][1].GetInt8(), 0);
  EXPECT_EQ(tel.rows[0][1].GetInt8(), tel.rows[0][2].GetInt8());
  EXPECT_EQ(tel.rows[0][3].GetInt8(), 0);  // lag_ts == 0
  EXPECT_EQ(tel.rows[0][4].GetInt8(), row_count_rowstore);
  EXPECT_EQ(tel.rows[0][5].GetInt8(),
            0);  // delta_rows == 0 after recovery flush

  // 3. Verify `EXPLAIN` selects `ColumnarScan` and bit-for-bit identical SQL
  //    results between `enable_columnar_scan = on` and `off`!
  QueryResult ex_qr =
      MustExecOne(sess.get(),
                  "EXPLAIN SELECT grp, COUNT(*), SUM(val) FROM col_crash "
                  "WHERE grp BETWEEN 2 AND 10 GROUP BY grp ORDER BY grp");
  std::string ex_text;
  for (const auto& row : ex_qr.rows) {
    ex_text += row[0].ToPgText() + "\n";
  }
  EXPECT_NE(ex_text.find("ColumnarScan on col_crash [columnar_replica]"),
            std::string::npos)
      << ex_text;

  ExpectColVsRowParity(sess.get(),
                       "SELECT id, grp, val FROM col_crash ORDER BY id");
  ExpectColVsRowParity(
      sess.get(),
      "SELECT COUNT(*), SUM(val), MIN(val), MAX(val) FROM col_crash");
  ExpectColVsRowParity(sess.get(),
                       "SELECT grp, COUNT(*), SUM(val) FROM col_crash "
                       "WHERE grp BETWEEN 2 AND 10 GROUP BY grp ORDER BY grp");

  // 4. Verify zero committed data loss across every acknowledged INSERT,
  //    UPDATE, DELETE, and untouched Batch-1 row!
  QueryResult all_rows =
      MustExecOne(sess.get(), "SELECT id, val FROM col_crash ORDER BY id");
  std::map<int32_t, int64_t> recovered_map;
  for (const auto& r : all_rows.rows) {
    recovered_map[r[0].GetInt4()] = r[1].GetInt8();
  }

  for (const auto& [id, val] : acked_inserts) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Lost acknowledged INSERT id=" << id;
    EXPECT_EQ(it->second, val) << "Value mismatch for INSERT id=" << id;
  }

  for (const auto& [id, min_val] : acked_updates) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Missing updated id=" << id;
    EXPECT_GE(it->second, min_val)
        << "Lost acknowledged UPDATE for id=" << id << " expected>=" << min_val
        << " actual=" << it->second;
  }

  for (int32_t id : acked_deletes) {
    EXPECT_EQ(recovered_map.find(id), recovered_map.end())
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // Untouched Batch-1 rows (`201..500` and `1001..1200`) must stay intact.
  for (int32_t id = 201; id <= 500; ++id) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Missing Batch-1 id=" << id;
    EXPECT_EQ(it->second, static_cast<int64_t>(id) * 10);
  }
  for (int32_t id = 1001; id <= 1200; ++id) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Missing Batch-1 id=" << id;
    EXPECT_EQ(it->second, static_cast<int64_t>(id) * 10);
  }

  // 5. Verify post-recovery live DML continues syncing with exact parity!
  MustExecOne(sess.get(),
              "INSERT INTO col_crash VALUES (999999, 5, 424242, "
              "repeat('p', 80), repeat('p', 80), repeat('p', 80), "
              "repeat('p', 80), repeat('p', 80), repeat('p', 80))");
  MustExecOne(sess.get(), "UPDATE col_crash SET val = val + 7 WHERE id = 201");
  MustExecOne(sess.get(), "DELETE FROM col_crash WHERE id = 202");
  ExpectColVsRowParity(sess.get(),
                       "SELECT grp, COUNT(*), SUM(val) FROM col_crash GROUP BY "
                       "grp ORDER BY grp");
  ExpectColVsRowParity(sess.get(),
                       "SELECT id, val FROM col_crash "
                       "WHERE id IN (201, 202, 999999) ORDER BY id");
}

// =============================================================================
// Scenario 8: Mid-flight SIGKILL during live HNSW vector DML + compaction ->
// Zero-WAL recovery (manifest.bin + graph_<gen>.hnsw + delta tail replay).
// =============================================================================
TEST(SigkillCrashRecoveryTest,
     SigkillMidVectorHnswWritesAndCompactionZeroWalRecovery) {
  struct CommittedVecOp {
    int32_t kind = 0;       // 0 = READY, 1 = INSERT, 2 = UPDATE, 3 = DELETE
    int32_t target_id = 0;  // Primary key id
  };

  auto format_vec = [](int32_t seed) -> std::string {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::array<float, 8> v{};
    float norm_sq = 0.0f;
    for (float& x : v) {
      x = dist(rng);
      norm_sq += x * x;
    }
    const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
      if (i > 0) {
        s.push_back(',');
      }
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.5f", static_cast<double>(v[i] * inv));
      s += buf;
    }
    s.push_back(']');
    return s;
  };

  constexpr int32_t kInitialRows = 240;
  constexpr int32_t kExactTargetId = 5000;

  // --- Child Process ---------------------------------------------------------
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S8 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    auto init_sess = db->CreateSession();
    ChildMustExec(init_sess.get(),
                  "CREATE TABLE vec_crash ("
                  "  id INT PRIMARY KEY,"
                  "  emb VECTOR(8) NOT NULL"
                  ")");

    std::string batch = "INSERT INTO vec_crash VALUES ";
    for (int32_t id = 1; id <= kInitialRows; ++id) {
      if (id > 1) {
        batch += ",";
      }
      batch +=
          "(" + std::to_string(id) + ", '" + format_vec(id * 17 + 3) + "')";
    }
    ChildMustExec(init_sess.get(), batch);

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_vec_crash ON vec_crash USING hnsw "
        "(emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)");
    ChildMustExec(init_sess.get(), "ANALYZE vec_crash");

    // Stage a synthetic stray `.tmp` file under `vector_index/` to verify
    // `RecoverOnOpen()` cleans up interrupted staging files after `SIGKILL`.
    {
      std::filesystem::path stray =
          child_ctx.data_dir / "vector_index" / "v_1" / "graph_999.hnsw.tmp";
      std::ofstream out(stray, std::ios::binary | std::ios::trunc);
      out << "partial_hnsw_staging_bytes";
      out.flush();
    }

    CommittedVecOp ready{0, kInitialRows};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S8 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedVecOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit exact-match target row `kExactTargetId` post-checkpoint!
    {
      ChildMustExec(init_sess.get(), "INSERT INTO vec_crash VALUES (" +
                                         std::to_string(kExactTargetId) +
                                         ", '[1,0,0,0,0,0,0,0]')");
      emit(CommittedVecOp{1, kExactTargetId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kExactTargetId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 8000; ++id) {
        auto r = sess->Execute("INSERT INTO vec_crash VALUES (" +
                               std::to_string(id) + ", '" +
                               format_vec(id * 31 + 7) + "')");
        if (r.ok()) {
          emit(CommittedVecOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 60);
        auto r = sess->Execute("UPDATE vec_crash SET emb = '" +
                               format_vec(90000 + iter * 13) +
                               "' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedVecOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 150;
           !pipe_broken.load(std::memory_order_acquire) && id <= 220; ++id) {
        auto r = sess->Execute("DELETE FROM vec_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedVecOp{3, id});
        }
      }
    });

    std::thread vacuum_flusher([&]() {
      while (!pipe_broken.load(std::memory_order_acquire)) {
        (void)db->RunVacuum();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    vacuum_flusher.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s8_vector_hnsw_recovery");

  SpawnedChild child;
  ASSERT_TRUE(
      child.Spawn("SigkillMidVectorHnswWritesAndCompactionZeroWalRecovery",
                  tmp.path, "run"));

  CommittedVecOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.target_id, kInitialRows);

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u ||
         !acked_inserts.contains(kExactTargetId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent vector DML ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size();

    CommittedVecOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedVecOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` file exists immediately post-crash and `manifest.bin`
  // survived intact.
  const std::filesystem::path vec_dir = tmp.path / "vector_index";
  ASSERT_GE(CountTmpFilesRecursive(vec_dir), 1u);

  auto pre_manifest_res = hnsw_format::LoadManifest(vec_dir / "v_1");
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL Vector Recovery) --------
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(vec_dir), 0u);

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_vector_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel =
      MustExecOne(sess.get(),
                  "SELECT state, lag_ts FROM pg_catalog.rocksql_vector_indexes "
                  "WHERE index_name = 'idx_vec_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify `EXPLAIN` uses `VectorIndexScan` and exact-match row
  //    `kExactTargetId` (inserted post-checkpoint before `SIGKILL`) is Top-1!
  QueryResult ex_qr =
      MustExecOne(sess.get(),
                  "EXPLAIN SELECT id FROM vec_crash "
                  "ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 5");
  std::string ex_text;
  for (const auto& row : ex_qr.rows) {
    ex_text += row[0].ToPgText() + "\n";
  }
  EXPECT_NE(ex_text.find("VectorIndexScan on vec_crash using idx_vec_crash"),
            std::string::npos)
      << ex_text;

  QueryResult top1 = MustExecOne(
      sess.get(),
      "SELECT id FROM vec_crash ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 1");
  ASSERT_EQ(top1.rows.size(), 1u);
  EXPECT_EQ(top1.rows[0][0].GetInt4(), kExactTargetId);

  // 4. Verify zero lost INSERTs and zero resurrected DELETEs in base table.
  QueryResult all_ids_qr = MustExecOne(sess.get(), "SELECT id FROM vec_crash");
  std::set<int32_t> live_ids;
  for (const auto& r : all_ids_qr.rows) {
    live_ids.insert(r[0].GetInt4());
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // 5. Verify Recall@10 >= 0.95 after recovery across 10 random queries.
  MustExecOne(sess.get(), "SET hnsw.ef_search = 64");
  int hits = 0;
  constexpr int kQueries = 10;
  constexpr int kTopK = 10;
  for (int q = 0; q < kQueries; ++q) {
    const std::string qv = format_vec(77777 + q * 19);
    const std::string sql =
        "SELECT id FROM vec_crash ORDER BY emb <=> '" + qv + "' LIMIT 10";

    MustExecOne(sess.get(), "SET enable_indexscan = on");
    QueryResult hnsw_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = off");
    QueryResult exact_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    std::set<int32_t> exact_set;
    for (const auto& r : exact_qr.rows) {
      exact_set.insert(r[0].GetInt4());
    }
    for (const auto& r : hnsw_qr.rows) {
      const int32_t id = r[0].GetInt4();
      EXPECT_FALSE(acked_deletes.contains(id));
      if (exact_set.contains(id)) {
        ++hits;
      }
    }
  }
  const double recall =
      static_cast<double>(hits) / static_cast<double>(kQueries * kTopK);
  EXPECT_GE(recall, 0.95) << "Post-SIGKILL Recall@10 too low: " << recall;

  // 6. Verify live post-recovery DML continues syncing cleanly into HNSW!
  MustExecOne(sess.get(),
              "INSERT INTO vec_crash VALUES (99999, '[0,1,0,0,0,0,0,0]')");
  QueryResult post_top1 = MustExecOne(
      sess.get(),
      "SELECT id FROM vec_crash ORDER BY emb <=> '[0,1,0,0,0,0,0,0]' LIMIT 1");
  ASSERT_EQ(post_top1.rows.size(), 1u);
  EXPECT_EQ(post_top1.rows[0][0].GetInt4(), 99999);
}

// =============================================================================
// Scenario 9: Mid-flight SIGKILL during live BM25 full-text DML + checkpoint ->
// Zero-WAL recovery (manifest.bin + seg_<gen>.bm25 + ChangeStream tail replay).
// =============================================================================
TEST(SigkillCrashRecoveryTest,
     SigkillMidBm25WritesAndCheckpointZeroWalRecovery) {
  struct CommittedTextOp {
    int32_t kind = 0;       // 0 = READY, 1 = INSERT, 2 = UPDATE, 3 = DELETE
    int32_t target_id = 0;  // Primary key id
  };

  constexpr int32_t kInitialRows = 220;
  constexpr int32_t kExactTargetId = 6000;

  // --- Child Process ---------------------------------------------------------
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S9 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    auto init_sess = db->CreateSession();
    ChildMustExec(init_sess.get(),
                  "CREATE TABLE txt_crash ("
                  "  id INT PRIMARY KEY,"
                  "  title TEXT NOT NULL,"
                  "  body TEXT NOT NULL"
                  ")");

    std::string batch = "INSERT INTO txt_crash VALUES ";
    for (int32_t id = 1; id <= kInitialRows; ++id) {
      if (id > 1) {
        batch += ",";
      }
      const std::string extra =
          (id % 10 == 0) ? " distributed consensus raft" : " telemetry log";
      batch += "(" + std::to_string(id) + ", 'Doc " + std::to_string(id) +
               "', 'rocksql baseline record " + std::to_string(id) + extra +
               "')";
    }
    ChildMustExec(init_sess.get(), batch);

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_txt_crash ON txt_crash USING bm25 (title, body) "
        "WITH (tokenizer = 'standard', weights = '2.0,1.0')");
    ChildMustExec(init_sess.get(), "ANALYZE txt_crash");

    // Stage a synthetic stray `.tmp` file under `text_index/` to verify
    // `RecoverOnOpen()` cleans up interrupted staging files after `SIGKILL`.
    {
      std::filesystem::path stray =
          child_ctx.data_dir / "text_index" / "t_1" / "seg_999.bm25.tmp";
      std::ofstream out(stray, std::ios::binary | std::ios::trunc);
      out << "partial_bm25_staging_bytes";
      out.flush();
    }

    CommittedTextOp ready{0, kInitialRows};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S9 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedTextOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit exact-match anchor row `kExactTargetId` post-checkpoint!
    {
      ChildMustExec(init_sess.get(),
                    "INSERT INTO txt_crash VALUES (" +
                        std::to_string(kExactTargetId) +
                        ", 'ZeroWal CrashBeacon Anchor', "
                        "'crashbeacon bm25 zero wal recovery exact hit')");
      emit(CommittedTextOp{1, kExactTargetId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kExactTargetId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 9000; ++id) {
        auto r = sess->Execute(
            "INSERT INTO txt_crash VALUES (" + std::to_string(id) +
            ", 'Stream " + std::to_string(id) + "', 'livewave distributed " +
            std::to_string(id) + "')");
        if (r.ok()) {
          emit(CommittedTextOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 50);
        auto r = sess->Execute("UPDATE txt_crash SET body = 'updated term " +
                               std::to_string(iter) +
                               " consensus' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedTextOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 140;
           !pipe_broken.load(std::memory_order_acquire) && id <= 200; ++id) {
        auto r = sess->Execute("DELETE FROM txt_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedTextOp{3, id});
        }
      }
    });

    std::thread vacuum_flusher([&]() {
      while (!pipe_broken.load(std::memory_order_acquire)) {
        (void)db->RunVacuum();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    vacuum_flusher.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s9_bm25_zero_wal_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidBm25WritesAndCheckpointZeroWalRecovery",
                          tmp.path, "run"));

  CommittedTextOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.target_id, kInitialRows);

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u ||
         !acked_inserts.contains(kExactTargetId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent BM25 DML ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size();

    CommittedTextOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedTextOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` file exists immediately post-crash and `manifest.bin`
  // survived intact.
  const std::filesystem::path text_dir = tmp.path / "text_index";
  ASSERT_GE(CountTmpFilesRecursive(text_dir), 1u);

  auto pre_manifest_res = bm25_format::LoadManifest(text_dir / "t_1");
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL BM25 Recovery) ----------
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(text_dir), 0u);

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_text_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel =
      MustExecOne(sess.get(),
                  "SELECT state, lag_ts FROM pg_catalog.rocksql_text_indexes "
                  "WHERE index_name = 'idx_txt_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify `EXPLAIN` uses `Bm25IndexScan` and post-checkpoint exact-match
  //    row `kExactTargetId` is Top-1!
  QueryResult ex_qr = MustExecOne(
      sess.get(),
      "EXPLAIN SELECT id FROM txt_crash "
      "WHERE bm25_match(title, body, 'crashbeacon') "
      "ORDER BY bm25_score(title, body, 'crashbeacon') DESC LIMIT 5");
  std::string ex_text;
  for (const auto& row : ex_qr.rows) {
    ex_text += row[0].ToPgText() + "\n";
  }
  EXPECT_NE(ex_text.find("Bm25IndexScan on txt_crash using idx_txt_crash"),
            std::string::npos)
      << ex_text;

  QueryResult top1 = MustExecOne(
      sess.get(),
      "SELECT id FROM txt_crash "
      "WHERE bm25_match(title, body, 'crashbeacon') "
      "ORDER BY bm25_score(title, body, 'crashbeacon') DESC LIMIT 5");
  ASSERT_EQ(top1.rows.size(), 1u);
  EXPECT_EQ(top1.rows[0][0].GetInt4(), kExactTargetId);

  // 4. Verify zero lost INSERTs and zero resurrected DELETEs in BOTH base table
  //    AND BM25 index (`Bm25IndexScan` vs `enable_indexscan = off` parity)!
  QueryResult all_ids_qr = MustExecOne(sess.get(), "SELECT id FROM txt_crash");
  std::set<int32_t> live_ids;
  for (const auto& r : all_ids_qr.rows) {
    live_ids.insert(r[0].GetInt4());
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  for (const std::string& q :
       {"distributed", "consensus", "livewave", "baseline"}) {
    const std::string sql =
        "SELECT id FROM txt_crash WHERE bm25_match(title, body, '" + q +
        "') ORDER BY id";
    MustExecOne(sess.get(), "SET enable_indexscan = on");
    QueryResult idx_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = off");
    QueryResult seq_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    ASSERT_EQ(idx_qr.rows.size(), seq_qr.rows.size()) << "query=" << q;
    for (size_t i = 0; i < idx_qr.rows.size(); ++i) {
      const int32_t id = idx_qr.rows[i][0].GetInt4();
      EXPECT_EQ(id, seq_qr.rows[i][0].GetInt4()) << "query=" << q;
      EXPECT_FALSE(acked_deletes.contains(id));
    }
  }

  // 5. Verify live post-recovery DML continues syncing cleanly into BM25!
  MustExecOne(sess.get(),
              "INSERT INTO txt_crash VALUES "
              "(99999, 'PostRecovery Title', 'postrecoveryfreshbm25hit')");
  QueryResult post_hit = MustExecOne(
      sess.get(),
      "SELECT id FROM txt_crash "
      "WHERE bm25_match(title, body, 'postrecoveryfreshbm25hit') "
      "ORDER BY bm25_score(title, body, 'postrecoveryfreshbm25hit') DESC "
      "LIMIT 1");
  ASSERT_EQ(post_hit.rows.size(), 1u);
  EXPECT_EQ(post_hit.rows[0][0].GetInt4(), 99999);
}

// =============================================================================
// Scenario 8: Mid-Graph-Index Writes & VACUUM Flush `SIGKILL` Zero-WAL Recovery
// =============================================================================

TEST(SigkillCrashRecoveryTest, SigkillMidGraphWritesAndFlushZeroWalRecovery) {
  struct CommittedGraphOp {
    int32_t kind = 0;  // 0=ready, 1=insert, 2=update, 3=delete
    int32_t edge_id = 0;
  };

  constexpr int32_t kInitialEdges = 150;
  constexpr int32_t kAnchorEdgeId = 5000;

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S8 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto init_sess = db->CreateSession();

    ChildMustExec(init_sess.get(),
                  "CREATE TABLE graph_crash ("
                  "  id INT PRIMARY KEY,"
                  "  src BIGINT,"
                  "  dst BIGINT,"
                  "  w FLOAT8,"
                  "  lbl TEXT)");

    for (int32_t i = 1; i <= kInitialEdges; ++i) {
      ChildMustExec(init_sess.get(), "INSERT INTO graph_crash VALUES (" +
                                         std::to_string(i) + ", " +
                                         std::to_string(i) + ", " +
                                         std::to_string((i % 40) + 1) + ", " +
                                         std::to_string(i) + ".5, 'base')");
    }

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_graph_crash ON graph_crash USING graph (src, dst) "
        "WITH (directed = true, weight_col = 'w', label_col = 'lbl')");
    if (Status vac_st = db->RunVacuum().status(); !vac_st.ok()) {
      ChildFail("S8 initial VACUUM", vac_st.message());
    }

    // Plant a stray `.tmp` file AND an orphan `g_999999` directory simulating
    // a crashed mid-build artifact that `RecoverOnOpen()` must sweep cleanly.
    {
      const std::filesystem::path g_root = child_ctx.data_dir / "graph_index";
      std::error_code ec;
      std::filesystem::create_directories(g_root / "g_999999", ec);
      std::ofstream out(g_root / "g_1" / "seg_999.graph.tmp.crash",
                        std::ios::binary);
      out << "partial_graph_staging_bytes";
      out.flush();
    }

    CommittedGraphOp ready{0, kInitialEdges};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S8 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedGraphOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit a deterministic post-checkpoint anchor edge!
    {
      ChildMustExec(init_sess.get(), "INSERT INTO graph_crash VALUES (" +
                                         std::to_string(kAnchorEdgeId) +
                                         ", 7777, 8888, 42.25, 'anchor')");
      emit(CommittedGraphOp{1, kAnchorEdgeId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kAnchorEdgeId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 9000; ++id) {
        auto r = sess->Execute(
            "INSERT INTO graph_crash VALUES (" + std::to_string(id) + ", " +
            std::to_string((id % 60) + 1) + ", " +
            std::to_string(((id * 7) % 60) + 1) + ", 2.5, 'stream')");
        if (r.ok()) {
          emit(CommittedGraphOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 40);
        auto r =
            sess->Execute("UPDATE graph_crash SET dst = " +
                          std::to_string(((iter * 3) % 50) + 1) +
                          ", w = " + std::to_string((iter % 10) + 1) +
                          ".75, lbl = 'upd' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedGraphOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 100;
           !pipe_broken.load(std::memory_order_acquire) && id <= 150; ++id) {
        auto r = sess->Execute("DELETE FROM graph_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedGraphOp{3, id});
        }
      }
    });

    std::thread vacuum_flusher([&]() {
      int32_t flush_seq = 0;
      while (!pipe_broken.load(std::memory_order_acquire)) {
        if (db->RunVacuum().ok()) {
          emit(CommittedGraphOp{4, ++flush_seq});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    vacuum_flusher.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s8_graph_zero_wal_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidGraphWritesAndFlushZeroWalRecovery",
                          tmp.path, "run"));

  CommittedGraphOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.edge_id, kInitialEdges);

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;
  size_t total_flushes = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u || total_flushes < 1u ||
         !acked_inserts.contains(kAnchorEdgeId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent graph DML/flush ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size() << " flushes=" << total_flushes;

    CommittedGraphOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.edge_id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.edge_id);
    } else if (op.kind == 4) {
      ++total_flushes;
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedGraphOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.edge_id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.edge_id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` and orphan `g_999999` exist immediately post-crash and
  // `manifest.bin` survived intact.
  const std::filesystem::path graph_dir = tmp.path / "graph_index";
  ASSERT_GE(CountTmpFilesRecursive(graph_dir), 1u);
  ASSERT_TRUE(std::filesystem::exists(graph_dir / "g_999999"));

  auto pre_manifest_res = graph_format::LoadManifest(graph_dir / "g_1");
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().durable_applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL Graph Recovery) ---------
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers and zero orphan `g_999999` after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(graph_dir), 0u);
  EXPECT_FALSE(std::filesystem::exists(graph_dir / "g_999999"));

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_graph_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel =
      MustExecOne(sess.get(),
                  "SELECT state, lag_ts FROM pg_catalog.rocksql_graph_indexes "
                  "WHERE index_name = 'idx_graph_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify zero lost INSERTs and zero resurrected DELETEs in RowStore.
  QueryResult all_rows = MustExecOne(
      sess.get(), "SELECT id, src, dst, w, lbl FROM graph_crash ORDER BY id");
  std::set<int32_t> live_ids;
  std::map<std::tuple<int64_t, int64_t, int64_t, std::string>, int>
      rowstore_edges;
  for (const auto& r : all_rows.rows) {
    live_ids.insert(r[0].GetInt4());
    const int64_t src = r[1].GetInt8();
    const int64_t dst = r[2].GetInt8();
    const auto w_c =
        static_cast<int64_t>(std::llround(r[3].GetFloat8() * 100.0));
    const std::string lbl = r[4].IsNull() ? "<NULL>" : r[4].GetText();
    ++rowstore_edges[std::make_tuple(src, dst, w_c, lbl)];
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // 4. Verify bit-for-bit `GraphReadView` vs RowStore parity across all edges!
  auto tbl = db->catalog()->GetTable("public", "graph_crash").value();
  uint32_t graph_idx_id = 0;
  for (const IndexCatalogEntry& idx : tbl->indexes) {
    if (idx.index_name == "idx_graph_crash") {
      graph_idx_id = idx.index_id;
      break;
    }
  }
  ASSERT_NE(graph_idx_id, 0u);
  auto gidx = db->graph_index_manager()->GetIndex(graph_idx_id);
  ASSERT_NE(gidx, nullptr);

  auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
  ASSERT_TRUE(view.has_value());
  std::map<std::tuple<int64_t, int64_t, int64_t, std::string>, int> graph_edges;
  (void)view->ForEachLiveEdge([&](const GraphLogicalEdge& e) {
    const int64_t src = view->ResolveNode(e.src).as_int64();
    const int64_t dst = view->ResolveNode(e.dst).as_int64();
    const auto w_c = static_cast<int64_t>(std::llround(e.weight * 100.0));
    const auto lbl = view->ResolveEdgeLabel(e.raw_label_tag);
    const std::string lbl_s = lbl.has_value() ? std::string(*lbl) : "<NULL>";
    ++graph_edges[std::make_tuple(src, dst, w_c, lbl_s)];
    return true;
  });
  EXPECT_EQ(graph_edges, rowstore_edges);

  // 5. Verify post-recovery live DML continues syncing cleanly into GraphIndex.
  MustExecOne(
      sess.get(),
      "INSERT INTO graph_crash VALUES (99999, 12345, 54321, 9.5, 'post')");
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());
  auto view_post = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
  ASSERT_TRUE(view_post.has_value());
  auto u = view_post->LookupNode(GraphNodeKeyView::Int64(12345));
  ASSERT_TRUE(u.has_value());
  EXPECT_EQ(view_post->Degree(*u, GraphDirection::OUT, GraphLabelFilter{}), 1u);
}

// =============================================================================
// Scenario 8b: Mid-Spatial-Index Writes & Flush `SIGKILL` Zero-WAL Recovery
// =============================================================================
//
// Exercises concurrent OLTP `INSERT`/`UPDATE`/`DELETE` DML and `VACUUM`
// checkpoints on a `USING gist` STR-Tree spatial index with `sync_wal = true`,
// plants a stray `.tmp` file inside the live `si_<aid>` directory plus an
// orphan `si_999999` directory under `<data_dir>/spatial_index/`, delivers a
// real `SIGKILL` mid-flight, and verifies on reopen:
//   1. Zero `.tmp` leftovers and complete `si_999999` orphan directory cleanup.
//   2. `pg_catalog.rocksql_spatial_indexes` reports `READY` with `lag_ts == 0`.
//   3. Zero lost acknowledged `INSERT`s and zero resurrected `DELETE`s.
//   4. Exact `ST_DWithin` and `<->` KNN SQL parity between `SpatialIndexScan`
//      and `SET enable_indexscan = off` (`SeqScan`).
//   5. Live post-recovery DML continues syncing cleanly into the spatial index.
// =============================================================================

TEST(SigkillCrashRecoveryTest, SigkillMidSpatialWritesAndFlushZeroWalRecovery) {
  struct CommittedSpatialOp {
    int32_t kind = 0;  // 0=ready(id=aid), 1=insert, 2=update, 3=delete, 4=flush
    int32_t id = 0;
  };

  constexpr int32_t kInitialPointRows = 180;
  constexpr int32_t kAnchorRowId = 5000;

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S8b Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto init_sess = db->CreateSession();

    ChildMustExec(init_sess.get(),
                  "CREATE TABLE spatial_crash ("
                  "  id INT PRIMARY KEY,"
                  "  tag TEXT,"
                  "  geom GEOMETRY)");

    for (int32_t i = 1; i <= kInitialPointRows; ++i) {
      const double x = static_cast<double>(i % 15) * 2.0;
      const double y = static_cast<double>(i / 15) * 2.0;
      ChildMustExec(init_sess.get(), "INSERT INTO spatial_crash VALUES (" +
                                         std::to_string(i) +
                                         ", 'base', 'SRID=4326;POINT(" +
                                         std::to_string(x) + " " +
                                         std::to_string(y) + ")')");
    }
    ChildMustExec(init_sess.get(),
                  "INSERT INTO spatial_crash VALUES "
                  "(181, 'empty', 'SRID=4326;POINT EMPTY'), "
                  "(182, 'null', NULL)");

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_spatial_crash ON spatial_crash USING gist (geom)");
    ChildMustExec(init_sess.get(), "ANALYZE spatial_crash");
    if (Status vac_st = db->RunVacuum().status(); !vac_st.ok()) {
      ChildFail("S8b initial VACUUM", vac_st.message());
    }

    // Look up the live `si_<artifact_id>` directory dynamically so the stray
    // staging file is planted directly inside the active artifact directory.
    auto tbl_res = db->catalog()->GetTable("public", "spatial_crash");
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      ChildFail("S8b GetTable", "failed locating spatial_crash catalog entry");
    }
    uint64_t artifact_id = 0;
    for (const IndexCatalogEntry& idx : tbl_res.value()->indexes) {
      if (idx.index_name == "idx_spatial_crash" && idx.IsGist()) {
        artifact_id = idx.sidecar_artifact_id;
        break;
      }
    }
    if (artifact_id == 0 ||
        artifact_id >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      ChildFail("S8b artifact_id", "invalid spatial sidecar_artifact_id");
    }

    // Plant a stray `.tmp` file inside `si_<aid>` AND an orphan `si_999999`
    // directory simulating interrupted staging/build files that
    // `RecoverOnOpen()` must sweep cleanly on restart.
    {
      const std::filesystem::path s_root = child_ctx.data_dir / "spatial_index";
      const std::filesystem::path live_dir =
          s_root / ("si_" + std::to_string(artifact_id));
      std::error_code ec;
      std::filesystem::create_directories(s_root / "si_999999", ec);
      {
        std::ofstream orphan_out(s_root / "si_999999" / "tree_1.rtree",
                                 std::ios::binary);
        orphan_out << "orphan_spatial_segment_bytes";
        orphan_out.flush();
      }
      {
        std::ofstream tmp_out(live_dir / "tree_999.rtree.tmp.crash",
                              std::ios::binary);
        tmp_out << "partial_spatial_staging_bytes";
        tmp_out.flush();
      }
    }

    CommittedSpatialOp ready{0, static_cast<int32_t>(artifact_id)};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S8b ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedSpatialOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit a deterministic post-checkpoint anchor point so recovery queries
    // assert an exact post-checkpoint row as KNN Top-1 and ST_DWithin hit.
    {
      ChildMustExec(init_sess.get(),
                    "INSERT INTO spatial_crash VALUES (" +
                        std::to_string(kAnchorRowId) +
                        ", 'anchor', 'SRID=4326;POINT(10.25 10.25)')");
      emit(CommittedSpatialOp{1, kAnchorRowId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kAnchorRowId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 9000; ++id) {
        const double x = static_cast<double>((id * 37) % 300) / 10.0;
        const double y = static_cast<double>((id * 53) % 240) / 10.0;
        auto r = sess->Execute(
            "INSERT INTO spatial_crash VALUES (" + std::to_string(id) +
            ", 'stream', 'SRID=4326;POINT(" + std::to_string(x) + " " +
            std::to_string(y) + ")')");
        if (r.ok()) {
          emit(CommittedSpatialOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 40);
        const double x = 5.0 + static_cast<double>((iter * 13) % 200) / 10.0;
        const double y = 4.0 + static_cast<double>((iter * 17) % 180) / 10.0;
        auto r = sess->Execute(
            "UPDATE spatial_crash SET tag = 'upd', geom = 'SRID=4326;POINT(" +
            std::to_string(x) + " " + std::to_string(y) +
            ")' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedSpatialOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 100;
           !pipe_broken.load(std::memory_order_acquire) && id <= 150; ++id) {
        auto r = sess->Execute("DELETE FROM spatial_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedSpatialOp{3, id});
        }
      }
    });

    std::thread vacuum_flusher([&]() {
      int32_t flush_seq = 0;
      while (!pipe_broken.load(std::memory_order_acquire)) {
        if (db->RunVacuum().ok()) {
          emit(CommittedSpatialOp{4, ++flush_seq});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    vacuum_flusher.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s8b_spatial_zero_wal_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidSpatialWritesAndFlushZeroWalRecovery",
                          tmp.path, "run"));

  CommittedSpatialOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_GT(ready.id, 0);
  const int32_t artifact_id = ready.id;

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;
  size_t total_flushes = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u || total_flushes < 1u ||
         !acked_inserts.contains(kAnchorRowId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent spatial DML/flush ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size() << " flushes=" << total_flushes;

    CommittedSpatialOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.id);
    } else if (op.kind == 4) {
      ++total_flushes;
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedSpatialOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` and orphan `si_999999` exist immediately post-crash and
  // `manifest.bin` survived intact inside `si_<aid>`.
  const std::filesystem::path spatial_dir = tmp.path / "spatial_index";
  const std::filesystem::path live_art_dir =
      spatial_dir / ("si_" + std::to_string(artifact_id));
  ASSERT_GE(CountTmpFilesRecursive(spatial_dir), 1u);
  ASSERT_TRUE(std::filesystem::exists(spatial_dir / "si_999999"));

  auto pre_manifest_res = LoadSpatialManifest(live_art_dir);
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL Spatial Recovery) -------
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers and zero orphan `si_999999` after
  //    `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(spatial_dir), 0u);
  EXPECT_FALSE(std::filesystem::exists(spatial_dir / "si_999999"));

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_spatial_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel = MustExecOne(
      sess.get(),
      "SELECT state, lag_ts FROM pg_catalog.rocksql_spatial_indexes "
      "WHERE index_name = 'idx_spatial_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify zero lost INSERTs and zero resurrected DELETEs in RowStore.
  QueryResult all_ids_qr =
      MustExecOne(sess.get(), "SELECT id FROM spatial_crash ORDER BY id");
  std::set<int32_t> live_ids;
  for (const auto& r : all_ids_qr.rows) {
    live_ids.insert(r[0].GetInt4());
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // 4. Verify `EXPLAIN` uses `SpatialIndexScan` when `enable_indexscan = on`
  //    and exact `ST_DWithin` parity against `SET enable_indexscan = off`.
  auto explain_text = [&](const std::string& sql) {
    QueryResult ex_qr = MustExecOne(sess.get(), "EXPLAIN " + sql);
    std::string text;
    for (const auto& row : ex_qr.rows) {
      text += row[0].ToPgText() + "\n";
    }
    return text;
  };

  const std::string dwithin_queries[] = {
      "SELECT id FROM spatial_crash "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(10.0 10.0)', 4.5) "
      "ORDER BY id",
      "SELECT id FROM spatial_crash "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(20.0 16.0)', 6.0) "
      "ORDER BY id",
  };
  for (size_t qi = 0; qi < std::size(dwithin_queries); ++qi) {
    const std::string& sql = dwithin_queries[qi];
    MustExecOne(sess.get(), "SET enable_indexscan = on");
    const std::string plan_on = explain_text(sql);
    EXPECT_NE(plan_on.find("SpatialIndexScan"), std::string::npos)
        << "sql=" << sql << "\n"
        << plan_on;
    QueryResult idx_qr = MustExecOne(sess.get(), sql);

    MustExecOne(sess.get(), "SET enable_indexscan = off");
    const std::string plan_off = explain_text(sql);
    EXPECT_EQ(plan_off.find("SpatialIndexScan"), std::string::npos)
        << "sql=" << sql << "\n"
        << plan_off;
    QueryResult seq_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    ASSERT_EQ(idx_qr.rows.size(), seq_qr.rows.size()) << "sql=" << sql;
    bool saw_anchor = false;
    for (size_t i = 0; i < idx_qr.rows.size(); ++i) {
      const int32_t id = idx_qr.rows[i][0].GetInt4();
      EXPECT_EQ(id, seq_qr.rows[i][0].GetInt4()) << "sql=" << sql;
      EXPECT_FALSE(acked_deletes.contains(id));
      if (id == kAnchorRowId) {
        saw_anchor = true;
      }
    }
    if (qi == 0) {
      EXPECT_TRUE(saw_anchor)
          << "Post-checkpoint anchor row missing from ST_DWithin results";
    }
  }

  // 5. Verify exact `<->` KNN parity (Top-1 anchor + Top-15 distance parity)
  //    against `SET enable_indexscan = off`.
  {
    const std::string top1_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(10.25 10.25)' AS dist "
        "FROM spatial_crash "
        "ORDER BY geom <-> 'SRID=4326;POINT(10.25 10.25)' LIMIT 1";
    MustExecOne(sess.get(), "SET enable_indexscan = on");
    const std::string top1_plan = explain_text(top1_sql);
    EXPECT_NE(top1_plan.find("SpatialIndexScan"), std::string::npos)
        << top1_plan;
    QueryResult top1_idx = MustExecOne(sess.get(), top1_sql);
    ASSERT_EQ(top1_idx.rows.size(), 1u);
    EXPECT_EQ(top1_idx.rows[0][0].GetInt4(), kAnchorRowId);
    EXPECT_NEAR(top1_idx.rows[0][1].GetFloat8(), 0.0, 1e-9);

    const std::string knn_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(10.13 10.37)' AS dist "
        "FROM spatial_crash "
        "ORDER BY geom <-> 'SRID=4326;POINT(10.13 10.37)' LIMIT 15";
    const std::string knn_plan_on = explain_text(knn_sql);
    EXPECT_NE(knn_plan_on.find("SpatialIndexScan"), std::string::npos)
        << knn_plan_on;
    EXPECT_NE(knn_plan_on.find("mode=knn"), std::string::npos) << knn_plan_on;
    QueryResult knn_idx = MustExecOne(sess.get(), knn_sql);

    MustExecOne(sess.get(), "SET enable_indexscan = off");
    const std::string knn_plan_off = explain_text(knn_sql);
    EXPECT_EQ(knn_plan_off.find("SpatialIndexScan"), std::string::npos)
        << knn_plan_off;
    QueryResult knn_seq = MustExecOne(sess.get(), knn_sql);

    // Full oracle handles arbitrary tie-breaking among equal-distance points.
    QueryResult knn_oracle = MustExecOne(
        sess.get(),
        "SELECT id, geom <-> 'SRID=4326;POINT(10.13 10.37)' AS dist "
        "FROM spatial_crash WHERE geom IS NOT NULL "
        "ORDER BY dist, id");
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    ASSERT_EQ(knn_idx.rows.size(), knn_seq.rows.size());
    ASSERT_EQ(knn_idx.rows.size(), 15u);
    std::map<int32_t, double> oracle_dist;
    for (const auto& r : knn_oracle.rows) {
      if (!r[1].IsNull()) {
        oracle_dist.emplace(r[0].GetInt4(), r[1].GetFloat8());
      }
    }
    double prev_dist = -1.0;
    std::unordered_set<int32_t> seen_ids;
    for (size_t i = 0; i < knn_idx.rows.size(); ++i) {
      const int32_t idx_id = knn_idx.rows[i][0].GetInt4();
      ASSERT_TRUE(seen_ids.insert(idx_id).second)
          << "Duplicate KNN row id=" << idx_id;
      const double idx_d = knn_idx.rows[i][1].GetFloat8();
      const double seq_d = knn_seq.rows[i][1].GetFloat8();
      EXPECT_FALSE(acked_deletes.contains(idx_id));
      EXPECT_GE(idx_d + 1e-12, prev_dist);
      prev_dist = idx_d;
      EXPECT_NEAR(idx_d, seq_d, 1e-9);
      auto it = oracle_dist.find(idx_id);
      ASSERT_NE(it, oracle_dist.end()) << "Unknown KNN row id=" << idx_id;
      EXPECT_NEAR(it->second, idx_d, 1e-9);
    }
  }

  // 6. Verify live post-recovery DML continues syncing cleanly into spatial
  //    index!
  MustExecOne(sess.get(),
              "INSERT INTO spatial_crash VALUES "
              "(99999, 'post', 'SRID=4326;POINT(500.0 500.0)')");
  const std::string post_sql =
      "SELECT id FROM spatial_crash "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(500.0 500.0)', 1.0)";
  const std::string post_plan = explain_text(post_sql);
  ASSERT_NE(post_plan.find("SpatialIndexScan"), std::string::npos) << post_plan;
  QueryResult post_hit = MustExecOne(sess.get(), post_sql);
  ASSERT_EQ(post_hit.rows.size(), 1u);
  EXPECT_EQ(post_hit.rows[0][0].GetInt4(), 99999);
}

// =============================================================================
// Scenario 9: Mid-TOAST-Write `SIGKILL` Durability & Monotonic `blob_id` Lease
// =============================================================================
//
// Exercises concurrent out-of-line TOAST `INSERT`, payload-replacing `UPDATE`,
// zero-amplification metadata-only `UPDATE`, and `DELETE` under `sync_wal=true`
// with incompressible 6 KiB payloads (`toast_threshold = 2048`), delivers a
// real `SIGKILL` mid-flight, and verifies on reopen:
//   1. 100% durability of every acknowledged `INSERT`, `UPDATE`, and `DELETE`.
//   2. Zero corrupt or dangling `cf_blob` pointers (every live row detoasts
//      bit-for-bit to its exact deterministic payload).
//   3. Strict post-crash monotonic `blob_id` lease resumption (every post-crash
//      `blob_id` is strictly greater than the maximum pre-crash `blob_id` in
//      `cf_blob`, preventing any silent overwrite of surviving blobs).
//   4. Clean post-crash `VACUUM` across all 4 UDT column families.

namespace {

std::string MakeDeterministicIncompressibleToastPayload(int32_t id,
                                                        int32_t ver,
                                                        size_t len = 6144) {
  static constexpr char kAlphabet[] =
      "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-";
  std::string out;
  out.reserve(len);
  out += "id=" + std::to_string(id) + ";v=" + std::to_string(ver) + ";";

  uint64_t s =
      (static_cast<uint64_t>(static_cast<uint32_t>(id)) * 0x9E3779B97F4A7C15ULL) ^
      (static_cast<uint64_t>(static_cast<uint32_t>(ver)) * 0xBF58476D1CE4E5B9ULL) ^
      0x94D049BB133111EBULL;
  if (s == 0) {
    s = 0xCAFEBABEDEADBEEFULL;
  }

  while (out.size() < len) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    out.push_back(kAlphabet[s & 63u]);
  }
  return out;
}

struct CommittedToastOp {
  int32_t kind;  // 0 = seed ready, 1 = insert, 2 = payload update, 3 = meta update, 4 = delete
  int32_t id;
  int32_t ver;
};

uint64_t DecodeBigEndianU64(std::string_view bytes) {
  uint64_t v = 0;
  for (size_t i = 0; i < 8; ++i) {
    v = (v << 8) | static_cast<uint8_t>(bytes[i]);
  }
  return v;
}

}  // namespace

TEST(SigkillCrashRecoveryTest, SigkillMidToastedWritesAndBlobIdMonotonicity) {
  constexpr int32_t kSeedRows = 24;
  const ChildContext child_ctx = GetChildContext();

  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S9 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    {
      auto init_sess = db->CreateSession();
      ChildMustExec(init_sess.get(),
                    "CREATE TABLE toast_crash ("
                    "id INT PRIMARY KEY, "
                    "ver INT NOT NULL, "
                    "hits INT NOT NULL, "
                    "payload TEXT NOT NULL"
                    ") WITH (toast_threshold = 2048, toast_compression = 'lz4')");

      for (int32_t id = 1; id <= kSeedRows; ++id) {
        const std::string p = MakeDeterministicIncompressibleToastPayload(id, 0);
        ChildMustExec(init_sess.get(),
                      "INSERT INTO toast_crash VALUES (" + std::to_string(id) +
                          ", 0, 0, '" + p + "')");
      }

      const CommittedToastOp ready{0, kSeedRows, 0};
      if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
        ::_exit(0);
      }
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedToastOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Thread 1: streams fresh toasted INSERTs allocating monotonic `blob_id`s.
    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 100;
           !pipe_broken.load(std::memory_order_acquire) && id < 2000; ++id) {
        const std::string p = MakeDeterministicIncompressibleToastPayload(id, 1);
        auto r = sess->Execute("INSERT INTO toast_crash VALUES (" +
                               std::to_string(id) + ", 1, 0, '" + p + "')");
        if (r.ok()) {
          emit(CommittedToastOp{1, id, 1});
        }
      }
    });

    // Thread 2: alternates payload-replacing UPDATEs (new blob_id + old blob
    // tombstone) on ids 1..8 and zero-amplification metadata-only UPDATEs
    // (preserving existing external pointer verbatim) on ids 9..16.
    std::thread updater([&]() {
      auto sess = db->CreateSession();
      std::vector<int32_t> versions(9, 0);
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 1000; ++iter) {
        if ((iter & 1) == 0) {
          const int32_t id = 1 + (iter / 2) % 8;
          const int32_t next_ver = versions[static_cast<size_t>(id)] + 1;
          const std::string p =
              MakeDeterministicIncompressibleToastPayload(id, next_ver);
          auto r = sess->Execute(
              "UPDATE toast_crash SET ver = " + std::to_string(next_ver) +
              ", payload = '" + p + "' WHERE id = " + std::to_string(id));
          if (r.ok()) {
            versions[static_cast<size_t>(id)] = next_ver;
            emit(CommittedToastOp{2, id, next_ver});
          }
        } else {
          const int32_t id = 9 + (iter / 2) % 8;
          auto r = sess->Execute(
              "UPDATE toast_crash SET hits = hits + 1 WHERE id = " +
              std::to_string(id));
          if (r.ok()) {
            emit(CommittedToastOp{3, id, 0});
          }
        }
      }
    });

    // Thread 3: deletes toasted rows 17..24 (tombstoning old external blobs).
    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 17;
           !pipe_broken.load(std::memory_order_acquire) && id <= 24; ++id) {
        auto r = sess->Execute("DELETE FROM toast_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedToastOp{4, id, 0});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s9_toast_blob_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidToastedWritesAndBlobIdMonotonicity",
                          tmp.path, "run"));

  CommittedToastOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.id, kSeedRows);

  std::set<int32_t> acked_inserts;
  std::map<int32_t, int32_t> acked_payload_ver;
  std::set<int32_t> acked_deletes;
  size_t acked_meta_updates = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 20u || acked_payload_ver.size() < 8u ||
         acked_meta_updates < 10u || acked_deletes.size() < 4u) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent TOAST writes: ins="
        << acked_inserts.size() << " upd=" << acked_payload_ver.size()
        << " meta_upd=" << acked_meta_updates
        << " del=" << acked_deletes.size();

    CommittedToastOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 2) {
      acked_payload_ver[op.id] = std::max(acked_payload_ver[op.id], op.ver);
    } else if (op.kind == 3) {
      ++acked_meta_updates;
    } else if (op.kind == 4) {
      acked_deletes.insert(op.id);
    }
  }

  // Deliver real `SIGKILL` mid-flight while TOAST writes are active!
  child.SendSigkill();

  for (;;) {
    CommittedToastOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 2) {
      acked_payload_ver[op.id] = std::max(acked_payload_ver[op.id], op.ver);
    } else if (op.kind == 4) {
      acked_deletes.insert(op.id);
    }
  }
  child.ExpectDiedFromSigkill();

  // --- Restart Database on Same `data_dir` -----------------------------------
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Scan EVERY live row and verify bit-for-bit detoasting and exact
  //    deterministic payload parity (catches any dangling or torn blob writes).
  QueryResult all_rows = MustExecOne(
      sess.get(),
      "SELECT id, ver, hits, payload FROM toast_crash ORDER BY id");
  ASSERT_FALSE(all_rows.rows.empty());

  std::map<int32_t, int32_t> recovered_ver;
  for (const auto& row : all_rows.rows) {
    const int32_t id = row[0].GetInt4();
    const int32_t ver = row[1].GetInt4();
    const std::string& payload = row[3].GetText();
    recovered_ver[id] = ver;

    const std::string expected =
        MakeDeterministicIncompressibleToastPayload(id, ver);
    EXPECT_EQ(payload, expected)
        << "Detoasted payload mismatch after SIGKILL for id=" << id
        << " ver=" << ver;
  }

  // 2. Verify 100% durability of acknowledged INSERTs, UPDATEs, and DELETEs.
  for (int32_t id : acked_inserts) {
    ASSERT_TRUE(recovered_ver.contains(id))
        << "Lost acknowledged toasted INSERT id=" << id;
    EXPECT_EQ(recovered_ver[id], 1);
  }
  for (const auto& [id, min_ver] : acked_payload_ver) {
    ASSERT_TRUE(recovered_ver.contains(id))
        << "Missing updated toasted row id=" << id;
    EXPECT_GE(recovered_ver[id], min_ver)
        << "Lost acknowledged toasted UPDATE for id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(recovered_ver.contains(id))
        << "Resurrected acknowledged toasted DELETE id=" << id;
  }

  // 3. Scan `cf_blob` for the table to find the maximum pre-crash `blob_id`,
  //    then verify post-crash `AllocateBlobId()` and new toasted INSERTs
  //    strictly exceed every pre-crash `blob_id` without overwriting anything.
  auto tbl_res = db->catalog()->GetTable("public", "toast_crash");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  const uint32_t storage_id = tbl_res.value()->effective_storage_id();
  const std::string blob_prefix = KeyCodec::EncodeBlobTablePrefix(storage_id);
  const std::string blob_upper = KeyCodec::PrefixUpperBound(blob_prefix);

  uint64_t max_pre_crash_blob_id = 0;
  size_t pre_crash_blob_count = 0;
  {
    auto it = db->engine()->NewStorageIterator(
        blob_prefix, db->txn_manager()->CurrentTimestamp(), blob_prefix,
        blob_upper);
    for (it->Seek(blob_prefix); it->Valid(); it->Next()) {
      const std::string_view k = it->Key();
      ASSERT_EQ(k.size(), 17u);
      const uint64_t bid = DecodeBigEndianU64(k.substr(9, 8));
      max_pre_crash_blob_id = std::max(max_pre_crash_blob_id, bid);
      ++pre_crash_blob_count;
    }
    ASSERT_TRUE(it->status().ok()) << it->status().message();
  }
  ASSERT_GT(pre_crash_blob_count, 0u);
  ASSERT_GT(max_pre_crash_blob_id, 0u);

  auto next_bid_res = db->engine()->AllocateBlobId();
  ASSERT_TRUE(next_bid_res.ok()) << next_bid_res.status().message();
  EXPECT_GT(next_bid_res.value(), max_pre_crash_blob_id)
      << "Post-crash AllocateBlobId() collided with pre-crash cf_blob keys!";

  // Insert post-crash toasted rows and verify both new and pre-crash rows read
  // back cleanly.
  for (int32_t id = 9000; id < 9005; ++id) {
    const std::string p = MakeDeterministicIncompressibleToastPayload(id, 7);
    MustExecOne(sess.get(), "INSERT INTO toast_crash VALUES (" +
                                std::to_string(id) + ", 7, 1, '" + p + "')");
  }
  for (int32_t id = 9000; id < 9005; ++id) {
    EXPECT_EQ(QueryTextScalar(sess.get(),
                              "SELECT payload FROM toast_crash WHERE id = " +
                                  std::to_string(id)),
              MakeDeterministicIncompressibleToastPayload(id, 7));
  }
  EXPECT_EQ(QueryTextScalar(sess.get(),
                            "SELECT payload FROM toast_crash WHERE id = 9"),
            MakeDeterministicIncompressibleToastPayload(9, 0));

  // 4. Verify post-crash `VACUUM` completes cleanly across all 4 UDT CFs.
  ASSERT_TRUE(db->RunVacuum().ok());
}

// =============================================================================
// Stage 3C Scenario A: `SIGKILL` After Source DML Commit Before CAGG Refresh
// =============================================================================
//
// Proves that `cf_sys["cagg_dirty:<cagg_id>:<commit_ts>"]` commits atomically
// in the exact same WAL WriteBatch as source DML (`sync_wal=true`), survives
// abrupt `SIGKILL` before any refresh runs, and drives exact incremental
// reconciliation on restart.
TEST(SigkillCrashRecoveryTest, SigkillCaggDirtyMarkersSurviveBeforeRefresh) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("CAGG-A Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE cagg_src ("
                  "  id INT PRIMARY KEY,"
                  "  ts TIMESTAMP NOT NULL,"
                  "  dev INT NOT NULL,"
                  "  v INT NOT NULL"
                  ")");
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_src VALUES "
                  "  (1, '2025-01-01 00:10:00', 1, 10),"
                  "  (2, '2025-01-01 01:10:00', 1, 20)");
    ChildMustExec(sess.get(),
                  "CREATE MATERIALIZED VIEW mv_cagg_a WITH ("
                  "  continuous = on, realtime = off, refresh_lag = '0 seconds'"
                  ") AS SELECT time_bucket('1 hour', ts) AS b, dev, "
                  "COUNT(*) AS cnt, SUM(v) AS s FROM cagg_src GROUP BY 1, 2");

    // Mutate historical already-materialized buckets (INSERT, UPDATE, DELETE)
    // WITHOUT running REFRESH, then signal parent to `SIGKILL` immediately!
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_src VALUES "
                  "(3, '2025-01-01 00:30:00', 1, 100)");
    ChildMustExec(sess.get(),
                  "UPDATE cagg_src SET v = 50 WHERE id = 2");
    ChildMustExec(sess.get(),
                  "DELETE FROM cagg_src WHERE id = 1");

    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));
    // Park until parent delivers `SIGKILL`.
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_cagg_dirty_before_refresh");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillCaggDirtyMarkersSurviveBeforeRefresh",
                          tmp.path, "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Dirty markers MUST have survived `SIGKILL`!
  EXPECT_GE(QueryInt8Scalar(
                sess.get(),
                "SELECT pending_dirty_ranges "
                "FROM pg_catalog.rocksql_continuous_aggregates "
                "WHERE view_name = 'mv_cagg_a'"),
            1);

  MustExecOne(sess.get(), "REFRESH MATERIALIZED VIEW mv_cagg_a");
  EXPECT_EQ(QueryInt8Scalar(
                sess.get(),
                "SELECT pending_dirty_ranges "
                "FROM pg_catalog.rocksql_continuous_aggregates "
                "WHERE view_name = 'mv_cagg_a'"),
            0);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_a"), 150);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(cnt) FROM mv_cagg_a"), 2);
}

// =============================================================================
// Stage 3C Scenario B: `SIGKILL` Mid-Multi-Chunk `REFRESH MATERIALIZED VIEW`
// =============================================================================
//
// Seeds >120 hourly buckets (5+ chunks of 24 buckets), triggers `REFRESH`, and
// delivers `SIGKILL` mid-refresh. After restart, verifies that:
//   1. `realtime = on` immediately returns 100% exact parity (no duplicate or
//      missing buckets despite partial chunk progress).
//   2. A follow-up `REFRESH MATERIALIZED VIEW` finishes cleanly with 100%
//      parity under `realtime = off`.
TEST(SigkillCrashRecoveryTest, SigkillCaggMidMultiChunkRefreshRecoversCleanly) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("CAGG-B Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE cagg_chunk_src ("
                  "  ts TIMESTAMP NOT NULL,"
                  "  dev INT NOT NULL,"
                  "  v INT NOT NULL"
                  ")");
    // Seed 144 hourly buckets (6 chunks of 24 buckets, 6 days).
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_chunk_src "
                  "SELECT '2025-01-01 00:15:00'::timestamp + "
                  "  (g::text || ' hours')::interval, (g % 3) + 1, (g + 1) * 10 "
                  "FROM generate_series(0, 143) AS g");
    ChildMustExec(sess.get(),
                  "CREATE MATERIALIZED VIEW mv_cagg_b WITH ("
                  "  continuous = on, realtime = on, refresh_lag = '0 seconds',"
                  "  partition_interval = '1 day'"
                  ") AS SELECT time_bucket('1 hour', ts) AS b, dev, "
                  "COUNT(*) AS cnt, SUM(v) AS s FROM cagg_chunk_src "
                  "GROUP BY 1, 2 WITH NO DATA");

    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));

    // Loop refreshes so `SIGKILL` can interrupt an active multi-chunk refresh.
    for (;;) {
      (void)sess->Execute("REFRESH MATERIALIZED VIEW mv_cagg_b");
      (void)sess->Execute("REFRESH MATERIALIZED VIEW mv_cagg_b WITH NO DATA");
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_cagg_mid_multichunk_refresh");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillCaggMidMultiChunkRefreshRecoversCleanly",
                          tmp.path, "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  const int64_t expected_sum =
      QueryInt8Scalar(sess.get(), "SELECT SUM(v) FROM cagg_chunk_src");
  const int64_t expected_cnt =
      QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM cagg_chunk_src");
  ASSERT_EQ(expected_cnt, 144);

  // Immediately after `SIGKILL` (even mid-chunk!), `realtime = on` MUST return
  // 100% exact parity with zero duplicates or gaps!
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_b"),
            expected_sum);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(cnt) FROM mv_cagg_b"),
            expected_cnt);

  // Finish refresh and confirm exact parity under `realtime = off`.
  MustExecOne(sess.get(), "REFRESH MATERIALIZED VIEW mv_cagg_b");
  MustExecOne(sess.get(),
              "ALTER MATERIALIZED VIEW mv_cagg_b SET (realtime = off)");
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_b"),
            expected_sum);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(cnt) FROM mv_cagg_b"),
            expected_cnt);
}

// =============================================================================
// Stage 3C Scenario C: `SIGKILL` Mid `CREATE MATERIALIZED VIEW ... WITH DATA`
// =============================================================================
//
// Proves crash-safe recovery when `SIGKILL` lands during initial `WITH DATA`
// population after metadata commit: on reopen, the database opens cleanly and
// `mv_cagg_c` (if committed) either serves exact `realtime = on` results and
// finishes cleanly via `REFRESH MATERIALIZED VIEW`, or was not yet committed.
TEST(SigkillCrashRecoveryTest, SigkillCaggMidCreateWithDataRecoversCleanly) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("CAGG-C Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE cagg_init_src ("
                  "  ts TIMESTAMP NOT NULL,"
                  "  v INT NOT NULL"
                  ")");
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_init_src "
                  "SELECT '2025-02-01 00:05:00'::timestamp + "
                  "  (g::text || ' hours')::interval, g + 1 "
                  "FROM generate_series(0, 119) AS g");

    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));

    (void)sess->Execute(
        "CREATE MATERIALIZED VIEW mv_cagg_c WITH ("
        "  continuous = on, realtime = on, refresh_lag = '0 seconds'"
        ") AS SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS cnt, "
        "SUM(v) AS s FROM cagg_init_src GROUP BY 1");
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_cagg_mid_create_with_data");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillCaggMidCreateWithDataRecoversCleanly",
                          tmp.path, "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  const int64_t expected_sum =
      QueryInt8Scalar(sess.get(), "SELECT SUM(v) FROM cagg_init_src");
  ASSERT_EQ(expected_sum, 120 * 121 / 2);

  // If `CREATE` committed metadata before `SIGKILL`, `realtime = on` and
  // follow-up `REFRESH` must recover 100% cleanly; otherwise creating it now
  // must succeed cleanly with zero orphaned internal state.
  if (db->catalog()->GetMaterializedView("public", "mv_cagg_c").ok()) {
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_c"),
              expected_sum);
    MustExecOne(sess.get(), "REFRESH MATERIALIZED VIEW mv_cagg_c");
    MustExecOne(sess.get(),
                "ALTER MATERIALIZED VIEW mv_cagg_c SET (realtime = off)");
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_c"),
              expected_sum);
  } else {
    MustExecOne(sess.get(),
                "CREATE MATERIALIZED VIEW mv_cagg_c WITH ("
                "  continuous = on, realtime = off, refresh_lag = '0 seconds'"
                ") AS SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS cnt, "
                "SUM(v) AS s FROM cagg_init_src GROUP BY 1");
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_c"),
              expected_sum);
  }
}

// =============================================================================
// 11. Low-Latency KV Engine (`cf_kv`) SIGKILL Crash-Recovery Durability Test
// =============================================================================
//
// Verifies that committed `Put`, `IncrBy`, `CompareAndSwap`, `DeletePrefix`,
// and live TTL deadlines survive an ungraceful `SIGKILL` when `kv_sync_wal =
// true`, while already-expired TTL entries remain invisible upon restart.
// =============================================================================
TEST(SigkillCrashRecoveryTest, SigkillKvSyncWalDurabilityAndTtlSurviveCrash) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.kv_sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("KV Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    // Commit durable KV mutations across namespaces + TTLs + DeletePrefix.
    ChildMustExec(sess.get(), "SELECT rocksql_kv_put('dur', 'k_keep', 'alive')");
    ChildMustExec(sess.get(),
                  "SELECT rocksql_kv_put('dur', 'k_ttl_long', 'long', 3600000)");
    ChildMustExec(sess.get(),
                  "SELECT rocksql_kv_put('dur', 'k_ttl_short', 'gone', 1)");
    ChildMustExec(sess.get(), "SELECT rocksql_kv_incr('dur', 'counter', 100)");
    ChildMustExec(
        sess.get(),
        "SELECT rocksql_kv_cas('dur', 'lock', NULL, 'owner1', 3600000)");
    ChildMustExec(sess.get(), "SELECT rocksql_kv_put('wipe', 'tmp:1', 'x')");
    ChildMustExec(sess.get(), "SELECT rocksql_kv_del_prefix('wipe', 'tmp:')");

    // Ensure the 1 ms TTL key has expired before signaling parent for SIGKILL.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_kv_durability");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillKvSyncWalDurabilityAndTtlSurviveCrash",
                          tmp.path, "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.kv_sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  EXPECT_EQ(
      MustExecOne(sess.get(), "SELECT rocksql_kv_get('dur', 'k_keep')")
          .rows[0][0]
          .GetText(),
      "alive");
  EXPECT_EQ(
      MustExecOne(sess.get(), "SELECT rocksql_kv_get('dur', 'k_ttl_long')")
          .rows[0][0]
          .GetText(),
      "long");
  EXPECT_GT(
      MustExecOne(sess.get(), "SELECT rocksql_kv_ttl('dur', 'k_ttl_long')")
          .rows[0][0]
          .GetInt8(),
      0);
  EXPECT_TRUE(
      MustExecOne(sess.get(), "SELECT rocksql_kv_get('dur', 'k_ttl_short')")
          .rows[0][0]
          .IsNull());
  EXPECT_EQ(
      MustExecOne(sess.get(), "SELECT rocksql_kv_get('dur', 'counter')")
          .rows[0][0]
          .GetText(),
      "100");
  EXPECT_EQ(
      MustExecOne(sess.get(), "SELECT rocksql_kv_get('dur', 'lock')")
          .rows[0][0]
          .GetText(),
      "owner1");
  EXPECT_TRUE(
      MustExecOne(sess.get(), "SELECT rocksql_kv_get('wipe', 'tmp:1')")
          .rows[0][0]
          .IsNull());
}
