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
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/config.hpp"
#include "common/session_activity.hpp"
#include "common/shared_gate.hpp"
#include "server/database.hpp"
#include "server/pg_server.hpp"
#include "server/pg_wire.hpp"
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

struct WirePacket {
  char type = '\0';
  std::vector<uint8_t> body;
};

bool TryReadBackendPacket(int fd, WirePacket* out) {
  char type = '\0';
  const ssize_t first = ::read(fd, &type, 1);
  if (first == 0) {
    return false;
  }
  EXPECT_EQ(first, 1);
  if (first != 1) {
    return false;
  }

  uint32_t net_len = 0;
  ReadAll(fd, &net_len, 4);
  const uint32_t len = ntohl(net_len);
  EXPECT_GE(len, 4u);

  out->type = type;
  out->body.resize(len - 4u);
  if (!out->body.empty()) {
    ReadAll(fd, out->body.data(), out->body.size());
  }
  return true;
}

uint32_t ReadBeU32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return ntohl(v);
}

std::unordered_map<char, std::string> DecodeErrorFields(
    const std::vector<uint8_t>& body) {
  std::unordered_map<char, std::string> fields;
  size_t pos = 0;
  while (pos < body.size()) {
    const char code = static_cast<char>(body[pos++]);
    if (code == '\0') {
      break;
    }
    const size_t start = pos;
    while (pos < body.size() && body[pos] != 0) {
      ++pos;
    }
    fields.emplace(code,
                   std::string(reinterpret_cast<const char*>(body.data() + start),
                               pos - start));
    if (pos < body.size()) {
      ++pos;
    }
  }
  return fields;
}

void DrainHandshakeCaptureKey(int fd, uint32_t* out_pid, uint32_t* out_secret) {
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(fd, &pkt));
    if (pkt.type == 'K') {
      ASSERT_EQ(pkt.body.size(), 8u);
      if (out_pid != nullptr) {
        *out_pid = ReadBeU32(pkt.body.data());
      }
      if (out_secret != nullptr) {
        *out_secret = ReadBeU32(pkt.body.data() + 4);
      }
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
      return;
    }
  }
}

void SendCancelRequest(int fd, uint32_t backend_pid, uint32_t secret_key) {
  const uint32_t frame[4] = {
      htonl(16u),
      htonl(PgWire::kCancelRequestCode),
      htonl(backend_pid),
      htonl(secret_key),
  };
  WriteAll(fd, frame, sizeof(frame));
}

bool WaitForSessionState(Database* db, uint32_t target_pid,
                         std::string_view expected_state) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto& snap : db->session_registry()->Snapshot()) {
      if (snap.pid == target_pid && snap.state == expected_state) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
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

TEST(AsioServerTest, IdleInTransactionTimeoutEmitsFatal25P03AndUnlocksSchema) {
  ScopedTempDir tmp("wire_idle_in_txn");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(setup->Execute("CREATE TABLE t (id INT PRIMARY KEY)").ok());
  }

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 3010); });

  SendStartupV3(sp.fds[0], "idle_user");
  char txn_status = '\0';
  DrainUntilReadyForQuery(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  // Set an 80ms idle-in-transaction timeout and open an explicit transaction
  // holding `txn_schema_lock_`, then sit idle without sending another packet.
  SendSimpleQuery(sp.fds[0],
                  "SET idle_in_transaction_session_timeout = '80ms'; BEGIN;");
  DrainUntilReadyForQuery(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  WirePacket fatal_pkt;
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &fatal_pkt));
  EXPECT_EQ(fatal_pkt.type, 'E');
  auto fields = DecodeErrorFields(fatal_pkt.body);
  EXPECT_EQ(fields['S'], "FATAL");
  EXPECT_EQ(fields['V'], "FATAL");
  EXPECT_EQ(fields['C'], "25P03");

  // Server MUST close immediately after FATAL without emitting ReadyForQuery.
  WirePacket trailing;
  EXPECT_FALSE(TryReadBackendPacket(sp.fds[0], &trailing));
  srv.join();

  // Verify `txn_schema_lock_` was released on timeout unwind.
  auto verify = db->CreateSession();
  ASSERT_TRUE(
      verify->Execute("CREATE TABLE after_idle_timeout (id INT PRIMARY KEY)")
          .ok());
}

TEST(AsioServerTest, SelfTerminateBackendEmitsFatal57P01WithoutReadyForQuery) {
  ScopedTempDir tmp("wire_self_terminate");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 3020); });

  SendStartupV3(sp.fds[0], "term_self");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0], "BEGIN");
  char txn_status = '\0';
  DrainUntilReadyForQuery(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  SendSimpleQuery(sp.fds[0], "SELECT pg_terminate_backend(pg_backend_pid())");

  WirePacket fatal_pkt;
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &fatal_pkt));
  EXPECT_EQ(fatal_pkt.type, 'E');
  auto fields = DecodeErrorFields(fatal_pkt.body);
  EXPECT_EQ(fields['S'], "FATAL");
  EXPECT_EQ(fields['V'], "FATAL");
  EXPECT_EQ(fields['C'], "57P01");

  // NO RowDescription, NO DataRow, NO ReadyForQuery — immediate EOF.
  WirePacket trailing;
  EXPECT_FALSE(TryReadBackendPacket(sp.fds[0], &trailing));
  srv.join();

  auto verify = db->CreateSession();
  ASSERT_TRUE(
      verify->Execute("CREATE TABLE after_self_term (id INT PRIMARY KEY)").ok());
}

TEST(AsioServerTest, ExternalTerminateWakesIdleInTxnCoroutineImmediately) {
  ScopedTempDir tmp("wire_external_terminate");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 3030); });

  SendStartupV3(sp.fds[0], "idle_victim");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0], "BEGIN; SELECT 1;");
  char txn_status = '\0';
  DrainUntilReadyForQuery(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  // Trigger external termination while the coroutine is parked in `ReadMessage`.
  ASSERT_TRUE(db->session_registry()->TerminateByPid(3030));

  WirePacket fatal_pkt;
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &fatal_pkt));
  EXPECT_EQ(fatal_pkt.type, 'E');
  auto fields = DecodeErrorFields(fatal_pkt.body);
  EXPECT_EQ(fields['S'], "FATAL");
  EXPECT_EQ(fields['V'], "FATAL");
  EXPECT_EQ(fields['C'], "57P01");

  WirePacket trailing;
  EXPECT_FALSE(TryReadBackendPacket(sp.fds[0], &trailing));
  srv.join();

  auto verify = db->CreateSession();
  ASSERT_TRUE(
      verify->Execute("CREATE TABLE after_ext_term (id INT PRIMARY KEY)").ok());
}

TEST(AsioServerTest, WireCancelRequestIsSilentAndCancelsActiveQuery) {
  ScopedTempDir tmp("wire_cancel_request");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard sp1;
  std::thread srv1([&]() { server.ServeClientFdForTest(sp1.fds[1], 3040); });

  SendStartupV3(sp1.fds[0], "cancel_target");
  uint32_t target_pid = 0;
  uint32_t secret_key = 0;
  DrainHandshakeCaptureKey(sp1.fds[0], &target_pid, &secret_key);
  ASSERT_EQ(target_pid, 3040u);
  ASSERT_NE(secret_key, 0u);

  const auto started_at = std::chrono::steady_clock::now();
  SendSimpleQuery(sp1.fds[0], "SELECT pg_sleep(5)");
  ASSERT_TRUE(WaitForSessionState(db.get(), 3040u, "active"));

  // Mismatched secret_key must close silently (0 bytes + EOF) without
  // cancelling the running query.
  {
    SocketPairGuard sp_bad;
    std::thread srv_bad(
        [&]() { server.ServeClientFdForTest(sp_bad.fds[1], 3041); });
    SendCancelRequest(sp_bad.fds[0], 3040u, secret_key ^ 1u);
    uint8_t byte = 0;
    EXPECT_EQ(::read(sp_bad.fds[0], &byte, 1), 0);
    srv_bad.join();
  }

  // Matching CancelRequest must also write ZERO bytes + EOF on the cancel
  // socket and interrupt `SELECT pg_sleep(5)` with SQLSTATE `57014`.
  {
    SocketPairGuard sp_cancel;
    std::thread srv_cancel(
        [&]() { server.ServeClientFdForTest(sp_cancel.fds[1], 3042); });
    SendCancelRequest(sp_cancel.fds[0], 3040u, secret_key);
    uint8_t byte = 0;
    EXPECT_EQ(::read(sp_cancel.fds[0], &byte, 1), 0);
    srv_cancel.join();
  }

  bool saw_cancel_error = false;
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp1.fds[0], &pkt));
    if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      EXPECT_EQ(fields['S'], "ERROR");
      EXPECT_EQ(fields['C'], "57014");
      saw_cancel_error = true;
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
      break;
    }
  }
  EXPECT_TRUE(saw_cancel_error);
  EXPECT_LT(std::chrono::steady_clock::now() - started_at,
            std::chrono::seconds(2));

  // Connection remains healthy after cancellation.
  SendSimpleQuery(sp1.fds[0], "SELECT 1");
  bool saw_row = false;
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp1.fds[0], &pkt));
    if (pkt.type == 'D') {
      saw_row = true;
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
      break;
    }
  }
  EXPECT_TRUE(saw_row);

  SendTerminate(sp1.fds[0]);
  srv1.join();
}

}  // namespace
}  // namespace rocksql
