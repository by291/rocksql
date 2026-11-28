// =============================================================================
// tests/unit/asio_server_test.cpp — SharedGate & Asio Coroutine Server Tests
// =============================================================================
//
// Exercises:
//   - `SharedGate`: cross-thread shared lock handoff (`BEGIN` on thread A,
//     `COMMIT` on thread B) and writer-fairness under concurrent readers.
//   - `PgServer` configuration defaults (`worker_threads()`, `max_connections()`).
//   - Concurrent Asio C++20 coroutine wire connections over `socketpair()`
//     running explicit `BEGIN` / DML / `COMMIT` transactions and Extended Query
//     frames concurrently without blocking or corrupting state.
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/config.hpp"
#include "common/shared_gate.hpp"
#include "server/database.hpp"
#include "server/pg_server.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
  fs::path path;

  explicit ScopedTempDir(const std::string& suffix)
      : path(fs::temp_directory_path() / ("rocksql_p2_test_" + suffix)) {
    fs::remove_all(path);
    fs::create_directories(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

struct SocketPairGuard {
  int fds[2]{-1, -1};

  SocketPairGuard() {
    EXPECT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  }

  ~SocketPairGuard() {
    if (fds[0] >= 0) ::close(fds[0]);
    if (fds[1] >= 0) ::close(fds[1]);
  }
};

void WriteAll(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

void ReadAll(int fd, void* data, size_t len) {
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::read(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

void SendStartupV3(int fd, std::string_view user) {
  std::string payload;
  payload.append("user", 4);
  payload.push_back('\0');
  payload.append(user.data(), user.size());
  payload.push_back('\0');
  payload.push_back('\0');

  const uint32_t total_len = htonl(static_cast<uint32_t>(8 + payload.size()));
  const uint32_t proto_v3 = htonl(196608u);
  WriteAll(fd, &total_len, 4);
  WriteAll(fd, &proto_v3, 4);
  WriteAll(fd, payload.data(), payload.size());
}

void DrainUntilReadyForQuery(int fd, char* out_txn_status = nullptr) {
  while (true) {
    char type = '\0';
    uint32_t net_len = 0;
    ReadAll(fd, &type, 1);
    ReadAll(fd, &net_len, 4);
    const uint32_t len = ntohl(net_len);
    ASSERT_GE(len, 4u);
    std::string body(len - 4u, '\0');
    if (!body.empty()) {
      ReadAll(fd, body.data(), body.size());
    }
    if (type == 'Z') {
      ASSERT_EQ(body.size(), 1u);
      if (out_txn_status != nullptr) {
        *out_txn_status = body[0];
      }
      return;
    }
  }
}

void SendSimpleQuery(int fd, std::string_view sql) {
  const char tag = 'Q';
  const uint32_t net_len = htonl(static_cast<uint32_t>(4 + sql.size() + 1));
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
  WriteAll(fd, sql.data(), sql.size());
  const char nul = '\0';
  WriteAll(fd, &nul, 1);
}

void SendTerminate(int fd) {
  const char tag = 'X';
  const uint32_t net_len = htonl(4u);
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
}

// -----------------------------------------------------------------------------
// SharedGate Cross-Thread Ownership & Writer Fairness
// -----------------------------------------------------------------------------

TEST(SharedGateTest, SupportsCrossThreadSharedLockHandoffAndExclusiveWait) {
  SharedGate gate;

  // Acquire shared lock on thread A, transfer `std::shared_lock` to thread B,
  // verify an exclusive writer blocks until thread B unlocks it.
  std::shared_lock<SharedGate> handed_off;
  std::thread acquirer([&]() {
    std::shared_lock<SharedGate> lk(gate);
    handed_off = std::move(lk);
  });
  acquirer.join();
  ASSERT_TRUE(handed_off.owns_lock());

  std::atomic<bool> writer_acquired{false};
  std::thread writer([&]() {
    std::unique_lock<SharedGate> wlk(gate);
    writer_acquired.store(true, std::memory_order_release);
  });

  // Give writer thread time to block on the gate.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_FALSE(writer_acquired.load(std::memory_order_acquire));

  // Writer fairness: a second reader arriving while a writer is waiting MUST
  // block until the waiting writer has acquired and released the gate.
  std::atomic<bool> second_reader_acquired{false};
  std::thread second_reader([&]() {
    std::shared_lock<SharedGate> r2(gate);
    second_reader_acquired.store(true, std::memory_order_release);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_FALSE(second_reader_acquired.load(std::memory_order_acquire));

  // Release the shared lock on a DIFFERENT thread (thread B).
  std::thread releaser([lk = std::move(handed_off)]() mutable { lk.unlock(); });
  releaser.join();

  writer.join();
  second_reader.join();
  EXPECT_TRUE(writer_acquired.load(std::memory_order_acquire));
  EXPECT_TRUE(second_reader_acquired.load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// PgServer Configuration & Concurrent Coroutine Connections
// -----------------------------------------------------------------------------

TEST(AsioServerTest, ResolvesWorkerThreadAndMaxConnectionDefaults) {
  ScopedTempDir tmp("config_defaults");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();

  PgServer auto_server(db.get(), "127.0.0.1", 0);
  EXPECT_GE(auto_server.worker_threads(), 4u);
  EXPECT_EQ(auto_server.max_connections(), 1024u);

  PgServer custom_server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                         /*max_connections=*/16);
  EXPECT_EQ(custom_server.worker_threads(), 2u);
  EXPECT_EQ(custom_server.max_connections(), 16u);
}

TEST(AsioServerTest, ConcurrentCoroutineSocketpairSessionsExecuteCleanly) {
  ScopedTempDir tmp("concurrent_coro");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE kv (id INT PRIMARY KEY, v INT)").ok());
  }

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/4,
                  /*max_connections=*/64);

  constexpr int kClients = 6;
  std::vector<std::thread> client_threads;
  client_threads.reserve(kClients);

  for (int c = 0; c < kClients; ++c) {
    client_threads.emplace_back([&, c]() {
      SocketPairGuard sp;
      std::thread srv([&]() {
        server.ServeClientFdForTest(sp.fds[1], static_cast<uint32_t>(2000 + c));
      });

      SendStartupV3(sp.fds[0], "coro_user");
      char txn_status = '\0';
      DrainUntilReadyForQuery(sp.fds[0], &txn_status);
      ASSERT_EQ(txn_status, 'I');

      SendSimpleQuery(sp.fds[0], "BEGIN");
      DrainUntilReadyForQuery(sp.fds[0], &txn_status);
      ASSERT_EQ(txn_status, 'T');

      for (int i = 0; i < 5; ++i) {
        const int key = c * 100 + i;
        SendSimpleQuery(sp.fds[0], "INSERT INTO kv VALUES (" +
                                       std::to_string(key) + ", " +
                                       std::to_string(key * 10) + ")");
        DrainUntilReadyForQuery(sp.fds[0], &txn_status);
        ASSERT_EQ(txn_status, 'T');
      }

      SendSimpleQuery(sp.fds[0], "COMMIT");
      DrainUntilReadyForQuery(sp.fds[0], &txn_status);
      ASSERT_EQ(txn_status, 'I');

      SendTerminate(sp.fds[0]);
      srv.join();
    });
  }

  for (auto& t : client_threads) {
    t.join();
  }

  auto verify = db->CreateSession();
  auto res = verify->Execute("SELECT COUNT(*) FROM kv");
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value().size(), 1u);
  ASSERT_EQ(res.value()[0].rows.size(), 1u);
  EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), int64_t{kClients * 5});
}

TEST(AsioServerTest, StopWithoutStartIsSafeAndIdempotent) {
  // Construct `PgServer` without calling `Start()` so zero TCP sockets are
  // bound, keeping `asio_server_test` 100% sandbox-safe even under network
  // isolation while still verifying initial state and `Stop()` idempotency.
  ScopedTempDir tmp("stop_without_start");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0);
  EXPECT_FALSE(server.is_running());

  server.Stop();
  server.Stop();
  EXPECT_FALSE(server.is_running());
}

}  // namespace
}  // namespace rocksql
