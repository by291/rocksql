// =============================================================================
// tests/unit/asio_server_test.cpp — Asio Coroutine Server Tests
// =============================================================================
//
// Exercises:
//   - `PgServer` configuration defaults (`worker_threads()`,
//     `max_worker_threads()`, `max_connections()`, `GetSchedulerStats()`).
//   - Concurrent Asio C++20 coroutine wire connections over `socketpair()`
//     running explicit `BEGIN` / DML / `COMMIT` transactions and Extended Query
//     frames concurrently without blocking or corrupting state.
//   - Small-pool lock-starvation protection (`CooperativeScheduler`
//     `WorkloadTier::L0_TXN_CONTROL` reserved lane keeping active and failed
//     transactions progressing under full `max_threads` `IDLE` saturation
//     across Simple and Extended Query).
//   - Streaming continuation tier dispatch (`ActiveStreamWorkloadTier()` /
//     `PortalWorkloadTier()`) with `bypass_queue_cap = true` preventing
//     mid-stream `53300` errors under tight `max_queued_tasks` and concurrent
//     `L0_OLTP` bursts.
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <asio/co_spawn.hpp>
#include <asio/detached.hpp>
#include <asio/executor_work_guard.hpp>
#include <asio/generic/stream_protocol.hpp>
#include <asio/io_context.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/scope_exit.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/concurrency_policy.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"
#include "server/wire/pg_connection.hpp"
#include "server/wire/pg_server.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/pg_wire_async.hpp"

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
    if (fds[0] >= 0)
      ::close(fds[0]);
    if (fds[1] >= 0)
      ::close(fds[1]);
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
    fields.emplace(
        code, std::string(reinterpret_cast<const char*>(body.data() + start),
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

template <typename Pred>
bool WaitUntil(Pred&& pred,
               std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return true;
}

void AppendBe16(std::string* out, int16_t v) {
  const uint16_t be = htons(static_cast<uint16_t>(v));
  out->append(reinterpret_cast<const char*>(&be), sizeof(be));
}

void AppendBe32(std::string* out, uint32_t v) {
  const uint32_t be = htonl(v);
  out->append(reinterpret_cast<const char*>(&be), sizeof(be));
}

void AppendBeI32(std::string* out, int32_t v) {
  AppendBe32(out, static_cast<uint32_t>(v));
}

void AppendCString(std::string* out, std::string_view sv) {
  out->append(sv.data(), sv.size());
  out->push_back('\0');
}

void SendFrontendPacket(int fd, char type, std::string_view body) {
  const uint32_t net_len = htonl(static_cast<uint32_t>(4 + body.size()));
  WriteAll(fd, &type, 1);
  WriteAll(fd, &net_len, 4);
  if (!body.empty()) {
    WriteAll(fd, body.data(), body.size());
  }
}

void SendParseFrame(int fd, std::string_view stmt_name, std::string_view sql,
                    const std::vector<uint32_t>& param_oids) {
  std::string body;
  AppendCString(&body, stmt_name);
  AppendCString(&body, sql);
  AppendBe16(&body, static_cast<int16_t>(param_oids.size()));
  for (uint32_t oid : param_oids) {
    AppendBe32(&body, oid);
  }
  SendFrontendPacket(fd, 'P', body);
}

void SendBindFrame(int fd, std::string_view portal_name,
                   std::string_view stmt_name,
                   const std::vector<int16_t>& param_formats,
                   const std::vector<std::optional<std::string>>& param_values,
                   const std::vector<int16_t>& result_formats) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendCString(&body, stmt_name);
  AppendBe16(&body, static_cast<int16_t>(param_formats.size()));
  for (int16_t fmt : param_formats) {
    AppendBe16(&body, fmt);
  }
  AppendBe16(&body, static_cast<int16_t>(param_values.size()));
  for (const auto& val : param_values) {
    if (!val.has_value()) {
      AppendBeI32(&body, -1);
    } else {
      AppendBeI32(&body, static_cast<int32_t>(val->size()));
      body.append(*val);
    }
  }
  AppendBe16(&body, static_cast<int16_t>(result_formats.size()));
  for (int16_t fmt : result_formats) {
    AppendBe16(&body, fmt);
  }
  SendFrontendPacket(fd, 'B', body);
}

void SendDescribeFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'D', body);
}

void SendExecuteFrame(int fd, std::string_view portal_name, int32_t max_rows) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendBeI32(&body, max_rows);
  SendFrontendPacket(fd, 'E', body);
}

void SendCloseFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'C', body);
}

void SendSyncFrame(int fd) {
  SendFrontendPacket(fd, 'S', "");
}

void DrainQueryCheckingNoError(int fd, char* out_txn_status = nullptr) {
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(fd, &pkt));
    if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      ADD_FAILURE() << "Unexpected ErrorResponse sqlstate=" << fields['C']
                    << " msg=" << fields['M'];
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      if (out_txn_status != nullptr) {
        *out_txn_status = static_cast<char>(pkt.body[0]);
      }
      return;
    }
  }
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

  // Seed a table first so the explicit transaction holds table-level MDL.
  SendSimpleQuery(sp.fds[0], "CREATE TABLE idle_mdl_t (id INT PRIMARY KEY);");
  DrainUntilReadyForQuery(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  // Set an 80ms idle-in-transaction timeout and open an explicit transaction
  // holding `AccessShareLock` MDL on `idle_mdl_t`, then sit idle without
  // sending another packet.
  SendSimpleQuery(sp.fds[0],
                  "SET idle_in_transaction_session_timeout = '80ms'; "
                  "BEGIN; SELECT * FROM idle_mdl_t;");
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

  // Verify `idle_mdl_t`'s MDL lock was released on timeout unwind.
  auto verify = db->CreateSession();
  ASSERT_TRUE(verify->Execute("DROP TABLE idle_mdl_t").ok());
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
      verify->Execute("CREATE TABLE after_self_term (id INT PRIMARY KEY)")
          .ok());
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

TEST(AsioServerTest, PgServerMaxWorkerThreadsAndStatsDefaults) {
  ScopedTempDir tmp("max_worker_threads_defaults");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();

  PgServer auto_server(db.get(), "127.0.0.1", 0);
  EXPECT_GE(auto_server.worker_threads(), 4u);
  EXPECT_EQ(auto_server.max_worker_threads(),
            std::max<uint32_t>(auto_server.worker_threads() * 8u, 64u));

  const CooperativeSchedulerStats initial_stats =
      auto_server.GetSchedulerStats();
  EXPECT_GE(initial_stats.compute_cores, 4u);
  EXPECT_GE(initial_stats.olap_max_cores, 1u);
  EXPECT_EQ(initial_stats.live_os_threads, 0u);
  EXPECT_EQ(initial_stats.active_compute_threads, 0u);
  EXPECT_EQ(initial_stats.blocked_threads, 0u);
  EXPECT_EQ(initial_stats.peak_os_threads, 0u);
  EXPECT_EQ(initial_stats.demotions_l0_to_l1, 0u);
  EXPECT_EQ(initial_stats.demotions_l1_to_l2, 0u);
  EXPECT_EQ(initial_stats.cooperative_yields, 0u);
  EXPECT_EQ(initial_stats.rejected_submissions, 0u);
  EXPECT_EQ(initial_stats.elastic_spawns, 0u);
  EXPECT_EQ(initial_stats.idle_retirements, 0u);

  PgServer small_auto(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                      /*max_connections=*/16, /*max_worker_threads=*/0);
  EXPECT_EQ(small_auto.worker_threads(), 2u);
  EXPECT_EQ(small_auto.max_worker_threads(), 64u);
  EXPECT_EQ(small_auto.GetSchedulerStats().live_os_threads, 0u);

  PgServer large_auto(db.get(), "127.0.0.1", 0, /*worker_threads=*/10,
                      /*max_connections=*/16, /*max_worker_threads=*/0);
  EXPECT_EQ(large_auto.worker_threads(), 10u);
  EXPECT_EQ(large_auto.max_worker_threads(), 80u);

  PgServer custom_cap(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                      /*max_connections=*/16, /*max_worker_threads=*/6);
  EXPECT_EQ(custom_cap.worker_threads(), 2u);
  EXPECT_EQ(custom_cap.max_worker_threads(), 6u);

  PgServer clamped_cap(db.get(), "127.0.0.1", 0, /*worker_threads=*/4,
                       /*max_connections=*/16, /*max_worker_threads=*/2);
  EXPECT_EQ(clamped_cap.worker_threads(), 4u);
  EXPECT_EQ(clamped_cap.max_worker_threads(), 4u);

  // Verify `core_threads * 8` saturates to `UINT32_MAX` without `uint32_t`
  // multiplication overflow.
  PgServer overflow_clamped(db.get(), "127.0.0.1", 0,
                            /*worker_threads=*/600000000u,
                            /*max_connections=*/16, /*max_worker_threads=*/0);
  EXPECT_EQ(overflow_clamped.max_worker_threads(), UINT32_MAX);
}

TEST(AsioServerTest,
     SocketPairConcurrentConnectionsWithSmallPoolSurviveLockStarvation) {
  ScopedTempDir tmp("small_pool_lock_starvation");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(setup->Execute("INSERT INTO t VALUES (1, 1)").ok());
  }

  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 2,
      .max_threads = 2,
      .olap_max_cores = 1,
      .interactive_max_cores = 2,
      .l0_control_reserved_threads = 2,
      .idle_shrink_timeout_ms = 30000,
      .lazy_start = false,
  });

  asio::io_context io(/*concurrency_hint=*/1);
  auto work_guard = asio::make_work_guard(io);
  std::atomic<bool> stop_requested{false};
  std::atomic<int> active_conns{3};
  std::thread io_thread;

  // Declared before `SocketPairGuard`s so any early assertion failure still
  // closes client fds first, wakes `io_thread`, joins it, and stops `pool`.
  struct TeardownGuard {
    Database* db;
    std::atomic<bool>& stop;
    std::thread& io_thread;
    CooperativeScheduler& pool;
    ~TeardownGuard() {
      stop.store(true, std::memory_order_release);
      if (db != nullptr && db->session_registry() != nullptr) {
        db->session_registry()->CancelAllForShutdown();
      }
      if (io_thread.joinable()) {
        io_thread.join();
      }
      pool.Stop();
    }
  } teardown_guard{db.get(), stop_requested, io_thread, pool};

  SocketPairGuard sp1;
  SocketPairGuard sp2;
  SocketPairGuard sp3;

  auto spawn_conn = [&](SocketPairGuard& sp, uint32_t backend_pid) -> bool {
    const int srv_fd = sp.fds[1];
    if (srv_fd < 0) {
      return false;
    }
    auto stream = std::make_shared<wire_async::AsyncStream>(io);
    asio::error_code ec;
    stream->assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM), srv_fd,
                   ec);
    if (ec) {
      ADD_FAILURE() << "AsyncStream assign failed: " << ec.message();
      return false;
    }
    sp.fds[1] = -1;

    asio::co_spawn(
        io,
        [&, stream, backend_pid]() -> asio::awaitable<void> {
          struct ConnGuard {
            std::shared_ptr<wire_async::AsyncStream> s;
            std::atomic<int>& active;
            asio::executor_work_guard<asio::io_context::executor_type>& guard;
            ~ConnGuard() {
              asio::error_code close_ec;
              if (s && s->is_open()) {
                s->shutdown(asio::socket_base::shutdown_both, close_ec);
                s->close(close_ec);
              }
              if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                guard.reset();
              }
            }
          } conn_guard{stream, active_conns, work_guard};

          co_await PgConnection::Serve(
              stream, backend_pid, /*secret_key=*/0x10000u + backend_pid,
              "socketpair", db.get(), pool, stop_requested);
        },
        asio::detached);
    return true;
  };

  ASSERT_TRUE(spawn_conn(sp1, 4001));
  ASSERT_TRUE(spawn_conn(sp2, 4002));
  ASSERT_TRUE(spawn_conn(sp3, 4003));
  io_thread = std::thread([&]() { io.run(); });

  for (int fd : {sp1.fds[0], sp2.fds[0], sp3.fds[0]}) {
    SendStartupV3(fd, "starve_test");
    char status = '\0';
    DrainQueryCheckingNoError(fd, &status);
    ASSERT_EQ(status, 'I');

    // RockSQL defaults to REPEATABLE READ (which raises 40001 on concurrent
    // write-write conflicts); use READ COMMITTED so Conns 2 & 3 serialize on
    // LockManager and apply `v = v + 1` sequentially via EvalPlanQual (EPQ).
    SendSimpleQuery(fd,
                    "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION "
                    "LEVEL READ COMMITTED;");
    DrainQueryCheckingNoError(fd, &status);
    ASSERT_EQ(status, 'I');
  }

  auto query_v = [&]() -> int32_t {
    auto obs = db->CreateSession();
    auto res = obs->Execute("SELECT v FROM t WHERE id = 1");
    EXPECT_TRUE(res.ok());
    return res.value()[0].rows[0][0].GetInt4();
  };

  auto count_waiting_locks = [&]() -> int64_t {
    auto obs = db->CreateSession();
    auto res = obs->Execute(
        "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE NOT granted");
    EXPECT_TRUE(res.ok());
    return res.value()[0].rows[0][0].GetInt8();
  };

  // Round 1: Simple Query mid-transaction UPDATE + COMMIT under full
  // max_threads = 2 saturation by IDLE peers.
  char txn_status = '\0';
  SendSimpleQuery(sp1.fds[0],
                  "BEGIN; SELECT v FROM t WHERE id = 1 FOR UPDATE;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  SendSimpleQuery(sp2.fds[0], "UPDATE t SET v = v + 1 WHERE id = 1;");
  SendSimpleQuery(sp3.fds[0], "UPDATE t SET v = v + 1 WHERE id = 1;");

  ASSERT_TRUE(WaitUntil([&]() {
    const CooperativeSchedulerStats s = pool.GetStats();
    return s.blocked_threads == 2 && s.active_compute_threads == 0;
  }));
  EXPECT_EQ(pool.GetStats().live_os_threads, 2u);
  EXPECT_EQ(count_waiting_locks(), 2);

  SendSimpleQuery(sp1.fds[0], "UPDATE t SET v = 10 WHERE id = 1;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  SendSimpleQuery(sp1.fds[0], "COMMIT;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  DrainQueryCheckingNoError(sp2.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');
  DrainQueryCheckingNoError(sp3.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  EXPECT_EQ(query_v(), 12);
  {
    const CooperativeSchedulerStats s = pool.GetStats();
    EXPECT_GE(s.peak_os_threads, 3u);
  }

  // Round 2: Extended Query (Parse / Describe / Bind / Execute / Close) under
  // full max_threads = 2 saturation by Extended Query IDLE peers.
  SendSimpleQuery(sp1.fds[0], "UPDATE t SET v = 1 WHERE id = 1;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  SendSimpleQuery(sp1.fds[0],
                  "BEGIN; SELECT v FROM t WHERE id = 1 FOR UPDATE;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  SendParseFrame(sp2.fds[0], "upd2", "UPDATE t SET v = v + 1 WHERE id = 1", {});
  SendBindFrame(sp2.fds[0], "", "upd2", {}, {}, {});
  SendExecuteFrame(sp2.fds[0], "", 0);
  SendSyncFrame(sp2.fds[0]);

  SendParseFrame(sp3.fds[0], "upd3", "UPDATE t SET v = v + 1 WHERE id = 1", {});
  SendBindFrame(sp3.fds[0], "", "upd3", {}, {}, {});
  SendExecuteFrame(sp3.fds[0], "", 0);
  SendSyncFrame(sp3.fds[0]);

  ASSERT_TRUE(WaitUntil([&]() {
    const CooperativeSchedulerStats s = pool.GetStats();
    return s.blocked_threads == 2 && s.active_compute_threads == 0;
  }));
  EXPECT_EQ(count_waiting_locks(), 2);

  SendParseFrame(sp1.fds[0], "c1_upd", "UPDATE t SET v = 10 WHERE id = 1", {});
  SendDescribeFrame(sp1.fds[0], 'S', "c1_upd");
  SendBindFrame(sp1.fds[0], "", "c1_upd", {}, {}, {});
  SendExecuteFrame(sp1.fds[0], "", 0);
  SendCloseFrame(sp1.fds[0], 'S', "c1_upd");
  SendSyncFrame(sp1.fds[0]);
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  SendParseFrame(sp1.fds[0], "c1_commit", "COMMIT", {});
  SendBindFrame(sp1.fds[0], "", "c1_commit", {}, {}, {});
  SendExecuteFrame(sp1.fds[0], "", 0);
  SendSyncFrame(sp1.fds[0]);
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  DrainQueryCheckingNoError(sp2.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');
  DrainQueryCheckingNoError(sp3.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  EXPECT_EQ(query_v(), 12);

  // Round 3: FAILED_TXN ('E') state also routes ROLLBACK through L0_TXN_CONTROL.
  SendSimpleQuery(sp1.fds[0],
                  "BEGIN; SELECT v FROM t WHERE id = 1 FOR UPDATE;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  SendSimpleQuery(sp1.fds[0], "SELECT 1 / 0;");
  {
    bool saw_err = false;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp1.fds[0], &pkt));
      if (pkt.type == 'E') {
        EXPECT_EQ(DecodeErrorFields(pkt.body)['C'], "22012");
        saw_err = true;
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    EXPECT_TRUE(saw_err);
    ASSERT_EQ(txn_status, 'E');
  }

  SendSimpleQuery(sp2.fds[0], "UPDATE t SET v = v + 1 WHERE id = 1;");
  SendSimpleQuery(sp3.fds[0], "UPDATE t SET v = v + 1 WHERE id = 1;");

  ASSERT_TRUE(WaitUntil([&]() {
    const CooperativeSchedulerStats s = pool.GetStats();
    return s.blocked_threads == 2 && s.active_compute_threads == 0;
  }));

  SendSimpleQuery(sp1.fds[0], "ROLLBACK;");
  DrainQueryCheckingNoError(sp1.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  DrainQueryCheckingNoError(sp2.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');
  DrainQueryCheckingNoError(sp3.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  EXPECT_EQ(query_v(), 14);

  SendTerminate(sp1.fds[0]);
  SendTerminate(sp2.fds[0]);
  SendTerminate(sp3.fds[0]);
  io_thread.join();
  pool.Stop();
  EXPECT_EQ(pool.GetStats().live_os_threads, 0u);
}

TEST(AsioServerTest, WorkerQueueBackpressureReturns53300WithoutDroppingClient) {
  ScopedTempDir tmp("worker_queue_backpressure");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  std::mutex latch_mu;
  std::condition_variable latch_cv;
  bool latch_released = false;
  std::atomic<bool> worker_blocked{false};
  std::atomic<int> filler_done{0};

  // Single core thread, no compensation growth, and a 1-slot queue cap.
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 1,
      .max_threads = 1,
      .olap_max_cores = 1,
      .interactive_max_cores = 1,
      .l0_control_reserved_threads = 1,
      .max_queued_tasks = 1,
      .idle_shrink_timeout_ms = 30000,
      .lazy_start = false,
  });

  // Always release the latch before `~CooperativeScheduler()` joins workers.
  ScopeExit release_latch([&]() noexcept {
    {
      std::lock_guard<std::mutex> lk(latch_mu);
      latch_released = true;
    }
    latch_cv.notify_all();
  });

  // Occupy the single general thread and fill the 1 queue slot so any new
  // `L0_OLTP` submission from `PgConnection` hits `SubmitStatus::QUEUE_FULL`.
  ASSERT_EQ(
      pool.TrySubmit(WorkloadTier::L0_OLTP,
                     [&]() {
                       worker_blocked.store(true, std::memory_order_release);
                       std::unique_lock<std::mutex> lk(latch_mu);
                       latch_cv.wait(lk, [&]() { return latch_released; });
                       filler_done.fetch_add(1, std::memory_order_release);
                     }),
      CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(WaitUntil(
      [&]() { return worker_blocked.load(std::memory_order_acquire); }));

  ASSERT_EQ(pool.TrySubmit(
                WorkloadTier::L0_OLTP,
                [&]() { filler_done.fetch_add(1, std::memory_order_release); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  SocketPairGuard sp;
  asio::io_context io(1);
  std::atomic<bool> stop{false};

  auto stream = std::make_shared<wire_async::AsyncStream>(io);
  const int dup_fd = ::dup(sp.fds[1]);
  ASSERT_GE(dup_fd, 0);
  stream->assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM), dup_fd);

  asio::co_spawn(
      io,
      [stream, &db, &pool, &stop]() -> asio::awaitable<void> {
        co_await PgConnection::Serve(stream, /*backend_pid=*/5101,
                                     /*secret_key=*/0x13572468u, "socketpair",
                                     db.get(), pool, stop);
      },
      asio::detached);

  std::thread io_thread([&io]() { io.run(); });

  // Handshake runs on io_thread_ and completes immediately even while the
  // worker queue is saturated.
  SendStartupV3(sp.fds[0], "busy_client");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  // 1. Simple Query under queue saturation -> 53300 ErrorResponse + Ready('I'),
  //    keeping the TCP/socketpair connection open.
  SendSimpleQuery(sp.fds[0], "SELECT 1;");
  {
    bool saw_53300 = false;
    char txn_status = '\0';
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == 'E') {
        auto fields = DecodeErrorFields(pkt.body);
        EXPECT_EQ(fields['S'], "ERROR");
        EXPECT_EQ(fields['C'], "53300");
        saw_53300 = true;
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    EXPECT_TRUE(saw_53300);
    EXPECT_EQ(txn_status, 'I');
  }

  // 2. Extended Query Parse + Sync under queue saturation -> 53300 + Ready('I').
  SendParseFrame(sp.fds[0], "s_busy", "SELECT 2", {});
  SendSyncFrame(sp.fds[0]);
  {
    bool saw_53300 = false;
    char txn_status = '\0';
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == 'E') {
        EXPECT_EQ(DecodeErrorFields(pkt.body)['C'], "53300");
        saw_53300 = true;
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    EXPECT_TRUE(saw_53300);
    EXPECT_EQ(txn_status, 'I');
  }

  EXPECT_GE(pool.GetStats().rejected_submissions, 2u);

  // 3. Release the latch; the SAME connection immediately recovers and serves
  //    normal queries cleanly.
  {
    std::lock_guard<std::mutex> lk(latch_mu);
    latch_released = true;
  }
  latch_cv.notify_all();
  ASSERT_TRUE(WaitUntil(
      [&]() { return filler_done.load(std::memory_order_acquire) == 2; }));

  SendSimpleQuery(sp.fds[0], "SELECT 42;");
  char txn_status = '\0';
  bool saw_row = false;
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'D') {
      saw_row = true;
    } else if (pkt.type == 'E') {
      ADD_FAILURE() << "unexpected error after recovery: "
                    << DecodeErrorFields(pkt.body)['M'];
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      txn_status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_TRUE(saw_row);
  EXPECT_EQ(txn_status, 'I');

  SendTerminate(sp.fds[0]);
  io_thread.join();
  pool.Stop();
}

TEST(AsioServerTest,
     StreamingContinuationDispatchesAtDemotedTierAndBypassesQueueCap) {
  ScopedTempDir tmp("streaming_continuation_demoted_bypass");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.worker_threads = 2;
  cfg.max_worker_threads = 4;
  cfg.olap_max_cores = 1;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  constexpr size_t kStreamRows = 16000;
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE stream_big (id INT PRIMARY KEY, pad TEXT)")
            .ok());
    ASSERT_TRUE(
        setup
            ->Execute(
                "INSERT INTO stream_big "
                "SELECT g, repeat('x', 48) FROM generate_series(1, 16000) AS g")
            .ok());
  }

  // Reconfigure the shared `Database` scheduler with a tight queue cap
  // (`max_queued_tasks = 2`) so concurrent `L0_OLTP` bursts deterministically
  // saturate the queue (`QUEUE_FULL`) while multi-batch Simple and Extended
  // streaming queries demote past 4,096 rows and continue streaming batches
  // `2..N` with zero `53300` errors.
  ConcurrencyPolicy tight = ConcurrencyPolicy::Resolve(cfg);
  tight.max_queued_tasks = 2;
  db->resource_scheduler()->ReconfigureLimits(tight);
  CooperativeScheduler* sched = db->scheduler();
  ASSERT_NE(sched, nullptr);
  sched->EnsureStarted();

  const CooperativeSchedulerStats before_all = sched->GetStats();

  asio::io_context io(/*concurrency_hint=*/1);
  auto work_guard = asio::make_work_guard(io);
  auto tracker = std::make_shared<InflightWireTaskTracker>();
  std::atomic<bool> stop_requested{false};

  SocketPairGuard sp;
  const int dup_fd = ::dup(sp.fds[1]);
  ASSERT_GE(dup_fd, 0);
  auto stream = std::make_shared<wire_async::AsyncStream>(io);
  stream->assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM), dup_fd);

  asio::co_spawn(
      io,
      [stream, &db, sched, &stop_requested, tracker,
       &work_guard]() -> asio::awaitable<void> {
        ScopeExit on_exit([stream, &work_guard]() noexcept {
          asio::error_code close_ec;
          if (stream->is_open()) {
            stream->shutdown(asio::socket_base::shutdown_both, close_ec);
            stream->close(close_ec);
          }
          work_guard.reset();
        });

        co_await PgConnection::Serve(stream, /*backend_pid=*/6101,
                                     /*secret_key=*/0x24681357u, "socketpair",
                                     db.get(), *sched, stop_requested, tracker);
      },
      asio::detached);

  std::thread io_thread([&io]() { io.run(); });

  // Heap-owned flood coordination state captured by value in every submitted
  // lambda so an early `ASSERT_*` failure can never cause stack-use-after-scope
  // while `db->scheduler()` still owns queued tasks.
  struct FloodState {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> active{false};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> completed{0};
    std::atomic<uint64_t> rejected{0};
  };
  auto flood = std::make_shared<FloodState>();

  auto start_flood = [&]() {
    {
      std::lock_guard<std::mutex> lk(flood->mu);
      flood->active.store(true, std::memory_order_release);
    }
    flood->cv.notify_all();
  };

  auto pause_and_drain_flood = [&]() {
    {
      std::lock_guard<std::mutex> lk(flood->mu);
      flood->active.store(false, std::memory_order_release);
    }
    ASSERT_TRUE(WaitUntil([&]() {
      const CooperativeSchedulerStats s = sched->GetStats();
      return s.l0_oltp_queued == 0 && s.active_compute_threads == 0;
    }));
  };

  // Gated `L0_OLTP` burst generator: sleeps until `start_flood()` is called
  // strictly AFTER Hop 1 of a streaming query is already admitted, then fires
  // 8-task bursts (`400 us` each) into `compute_cores = 2, max_queued_tasks = 2`
  // so excess `L0_OLTP` probes deterministically hit `QUEUE_FULL` while brief
  // 1 ms pauses let demoted `L1_INTERACTIVE`/`L2_OLAP` continuations drain.
  std::thread oltp_flooder([sched, flood]() {
    while (true) {
      {
        std::unique_lock<std::mutex> lk(flood->mu);
        flood->cv.wait(lk, [&]() {
          return flood->active.load(std::memory_order_acquire) ||
                 flood->stop.load(std::memory_order_acquire);
        });
        if (flood->stop.load(std::memory_order_acquire)) {
          break;
        }
      }

      for (int i = 0; i < 8; ++i) {
        if (flood->stop.load(std::memory_order_acquire) ||
            !flood->active.load(std::memory_order_acquire)) {
          break;
        }
        const auto st = sched->TrySubmit(WorkloadTier::L0_OLTP, [flood]() {
          std::this_thread::sleep_for(std::chrono::microseconds(400));
          flood->completed.fetch_add(1, std::memory_order_relaxed);
        });
        if (st == CooperativeScheduler::SubmitStatus::QUEUE_FULL) {
          flood->rejected.fetch_add(1, std::memory_order_relaxed);
        }
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });

  ScopeExit stop_all([&]() noexcept {
    {
      std::lock_guard<std::mutex> lk(flood->mu);
      flood->stop.store(true, std::memory_order_release);
      flood->active.store(false, std::memory_order_release);
    }
    flood->cv.notify_all();
    if (oltp_flooder.joinable()) {
      oltp_flooder.join();
    }
    stop_requested.store(true, std::memory_order_release);
    if (sp.fds[0] >= 0) {
      ::shutdown(sp.fds[0], SHUT_RDWR);
    }
    if (io_thread.joinable()) {
      io_thread.join();
    }
    tracker->WaitDrained();
  });

  SendStartupV3(sp.fds[0], "stream_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  // 1. Multi-batch Simple Query (16,000 rows, demotes past 4,096 rows).
  //    Hop 1 runs on an idle queue (zero flake risk); `start_flood()` triggers
  //    immediately on `RowDescription` ('T') so batches `2..N` stream under
  //    verified `QUEUE_FULL` saturation with zero `53300` errors.
  const uint64_t rejected_before_simple =
      sched->GetStats().rejected_submissions;
  SendSimpleQuery(sp.fds[0], "SELECT id, pad FROM stream_big;");
  size_t simple_rows = 0;
  bool simple_flood_started = false;
  char txn_status = '\0';
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'T' && !simple_flood_started) {
      simple_flood_started = true;
      start_flood();
    } else if (pkt.type == 'D') {
      ++simple_rows;
    } else if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      ADD_FAILURE() << "unexpected Simple Query stream error sqlstate="
                    << fields['C'] << " msg=" << fields['M'];
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      txn_status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  pause_and_drain_flood();
  EXPECT_TRUE(simple_flood_started);
  EXPECT_EQ(simple_rows, kStreamRows);
  EXPECT_EQ(txn_status, 'I');
  EXPECT_GT(sched->GetStats().rejected_submissions, rejected_before_simple);

  // 2. Multi-batch Extended Query (`Parse` / `Bind` / `Execute(max_rows=0)` /
  //    `Sync`) inside an explicit `BEGIN` transaction — verifies that even an
  //    `IN_TXN` streaming portal demotes and streams batches `2..N` via
  //    `PortalWorkloadTier()` with `bypass_queue_cap = true` and zero `53300`.
  SendSimpleQuery(sp.fds[0], "BEGIN;");
  DrainQueryCheckingNoError(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'T');

  const uint64_t rejected_before_ext = sched->GetStats().rejected_submissions;
  SendParseFrame(sp.fds[0], "s_big", "SELECT id, pad FROM stream_big", {});
  SendBindFrame(sp.fds[0], "p_big", "s_big", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "p_big", 0);
  SendCloseFrame(sp.fds[0], 'P', "p_big");
  SendCloseFrame(sp.fds[0], 'S', "s_big");
  SendSyncFrame(sp.fds[0]);

  size_t ext_rows = 0;
  bool ext_flood_started = false;
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'D') {
      if (!ext_flood_started) {
        ext_flood_started = true;
        start_flood();
      }
      ++ext_rows;
    } else if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      ADD_FAILURE() << "unexpected Extended Query stream error sqlstate="
                    << fields['C'] << " msg=" << fields['M'];
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      txn_status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  pause_and_drain_flood();
  EXPECT_TRUE(ext_flood_started);
  EXPECT_EQ(ext_rows, kStreamRows);
  EXPECT_EQ(txn_status, 'T');
  EXPECT_GT(sched->GetStats().rejected_submissions, rejected_before_ext);

  SendSimpleQuery(sp.fds[0], "COMMIT;");
  DrainQueryCheckingNoError(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  {
    std::lock_guard<std::mutex> lk(flood->mu);
    flood->stop.store(true, std::memory_order_release);
    flood->active.store(false, std::memory_order_release);
  }
  flood->cv.notify_all();
  oltp_flooder.join();

  SendTerminate(sp.fds[0]);
  io_thread.join();
  tracker->WaitDrained();

  const CooperativeSchedulerStats after = sched->GetStats();
  EXPECT_GT(after.demotions_l0_to_l1, before_all.demotions_l0_to_l1);
  EXPECT_GT(after.rejected_submissions, before_all.rejected_submissions);
  EXPECT_GT(flood->completed.load(std::memory_order_relaxed), 0u);
  EXPECT_GT(flood->rejected.load(std::memory_order_relaxed), 0u);
  EXPECT_FALSE(sched->IsStopping());
}

TEST(AsioServerTest,
     ServeClientFdForTestBorrowsDatabaseSchedulerWithoutStoppingIt) {
  ScopedTempDir tmp("borrow_shared_scheduler");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.worker_threads = 2;
  cfg.olap_max_cores = 1;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  PgServer server(db.get(), "127.0.0.1", 0);

  // Run two sequential socketpair sessions on the same `PgServer` + `Database`
  // and verify `Database`'s shared `CooperativeScheduler` stays running and
  // usable across both sessions and across `server.Stop()`.
  for (uint32_t round = 0; round < 2; ++round) {
    SocketPairGuard sp;
    std::thread srv(
        [&]() { server.ServeClientFdForTest(sp.fds[1], 7000 + round); });

    SendStartupV3(sp.fds[0], "borrow_user");
    DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

    SendSimpleQuery(sp.fds[0], "SHOW olap_max_cores;");
    char status = '\0';
    DrainQueryCheckingNoError(sp.fds[0], &status);
    EXPECT_EQ(status, 'I');

    SendTerminate(sp.fds[0]);
    srv.join();
    EXPECT_FALSE(db->scheduler()->IsStopping());
    EXPECT_GT(server.GetSchedulerStats().live_os_threads, 0u);
  }

  server.Stop();
  EXPECT_FALSE(db->scheduler()->IsStopping());

  // Embedded session continues executing cleanly on `Database` after `PgServer::Stop()`.
  auto sess = db->CreateSession();
  auto res = sess->Execute("SELECT 1 + 1");
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_EQ(res.value().back().rows[0][0].GetInt4(), 2);
}

TEST(AsioServerTest,
     SuspendedExtendedCursorResumesUnderQueueFullPreAndPostDemotion) {
  ScopedTempDir tmp("suspended_cursor_bypass_cap");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.worker_threads = 2;
  cfg.olap_max_cores = 1;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  constexpr size_t kCursorRows = 6000;
  constexpr uint32_t kPageRows = 100;
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE cursor_t (id INT PRIMARY KEY, pad TEXT)")
            .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO cursor_t "
                              "SELECT g, repeat('c', 64) "
                              "FROM generate_series(1, 6000) AS g")
                    .ok());
  }

  ConcurrencyPolicy tight = ConcurrencyPolicy::Resolve(cfg);
  tight.max_queued_tasks = 2;
  db->resource_scheduler()->ReconfigureLimits(tight);
  CooperativeScheduler* sched = db->scheduler();
  ASSERT_NE(sched, nullptr);
  sched->EnsureStarted();

  const CooperativeSchedulerStats before_all = sched->GetStats();

  asio::io_context io(/*concurrency_hint=*/1);
  auto work_guard = asio::make_work_guard(io);
  auto tracker = std::make_shared<InflightWireTaskTracker>();
  std::atomic<bool> stop_requested{false};

  SocketPairGuard sp;
  const int dup_fd = ::dup(sp.fds[1]);
  ASSERT_GE(dup_fd, 0);
  auto stream = std::make_shared<wire_async::AsyncStream>(io);
  stream->assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM), dup_fd);

  asio::co_spawn(
      io,
      [stream, &db, sched, &stop_requested, tracker,
       &work_guard]() -> asio::awaitable<void> {
        ScopeExit on_exit([stream, &work_guard]() noexcept {
          asio::error_code close_ec;
          if (stream->is_open()) {
            stream->shutdown(asio::socket_base::shutdown_both, close_ec);
            stream->close(close_ec);
          }
          work_guard.reset();
        });

        co_await PgConnection::Serve(stream, /*backend_pid=*/6102,
                                     /*secret_key=*/0x13572468u, "socketpair",
                                     db.get(), *sched, stop_requested, tracker);
      },
      asio::detached);

  std::thread io_thread([&io]() { io.run(); });

  struct FloodState {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> active{false};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> rejected{0};
    std::atomic<uint64_t> completed{0};
  };
  auto flood = std::make_shared<FloodState>();

  auto start_flood = [&]() {
    {
      std::lock_guard<std::mutex> lk(flood->mu);
      flood->active.store(true, std::memory_order_release);
    }
    flood->cv.notify_all();
  };

  auto pause_and_drain_flood = [&]() {
    {
      std::lock_guard<std::mutex> lk(flood->mu);
      flood->active.store(false, std::memory_order_release);
    }
    ASSERT_TRUE(WaitUntil([&]() {
      const CooperativeSchedulerStats s = sched->GetStats();
      return s.l0_oltp_queued == 0 && s.active_compute_threads == 0;
    }));
  };

  std::thread oltp_flooder([sched, flood]() {
    while (!flood->stop.load(std::memory_order_acquire)) {
      {
        std::unique_lock<std::mutex> lk(flood->mu);
        flood->cv.wait(lk, [&]() {
          return flood->stop.load(std::memory_order_acquire) ||
                 flood->active.load(std::memory_order_acquire);
        });
        if (flood->stop.load(std::memory_order_acquire)) {
          break;
        }
      }

      for (int i = 0; i < 8; ++i) {
        if (flood->stop.load(std::memory_order_acquire) ||
            !flood->active.load(std::memory_order_acquire)) {
          break;
        }
        const auto st = sched->TrySubmit(WorkloadTier::L0_OLTP, [flood]() {
          std::this_thread::sleep_for(std::chrono::microseconds(400));
          flood->completed.fetch_add(1, std::memory_order_relaxed);
        });
        if (st == CooperativeScheduler::SubmitStatus::QUEUE_FULL) {
          flood->rejected.fetch_add(1, std::memory_order_relaxed);
        }
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });

  ScopeExit stop_all([&]() noexcept {
    {
      std::lock_guard<std::mutex> lk(flood->mu);
      flood->stop.store(true, std::memory_order_release);
      flood->active.store(false, std::memory_order_release);
    }
    flood->cv.notify_all();
    if (oltp_flooder.joinable()) {
      oltp_flooder.join();
    }
    stop_requested.store(true, std::memory_order_release);
    if (sp.fds[0] >= 0) {
      ::shutdown(sp.fds[0], SHUT_RDWR);
    }
    if (io_thread.joinable()) {
      io_thread.join();
    }
    tracker->WaitDrained();
  });

  SendStartupV3(sp.fds[0], "cursor_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  // Open the streaming portal on an idle queue and suspend after 100 rows
  // (still firmly in `WorkloadTier::L0_OLTP`, well below 4,096 rows / 5ms).
  SendParseFrame(sp.fds[0], "s_cur", "SELECT id, pad FROM cursor_t", {});
  SendBindFrame(sp.fds[0], "p_cur", "s_cur", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "p_cur", kPageRows);
  SendSyncFrame(sp.fds[0]);

  size_t total_rows = 0;
  bool first_suspended = false;
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'D') {
      ++total_rows;
    } else if (pkt.type == 's') {
      first_suspended = true;
    } else if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      FAIL() << "unexpected initial cursor error sqlstate=" << fields['C']
             << " msg=" << fields['M'];
    } else if (pkt.type == 'Z') {
      break;
    }
  }
  ASSERT_TRUE(first_suspended);
  ASSERT_EQ(total_rows, kPageRows);

  // Saturate the queue until `QUEUE_FULL` rejections are actively occurring,
  // then resume `Execute("p_cur", max_rows = 100)` across BOTH pre-demotion
  // `L0_OLTP` pages (rows 101..4096) AND post-demotion `L1_INTERACTIVE` pages
  // (rows 4097..6000). Zero `53300` aborts may occur on any fetch.
  const uint64_t rejected_before_resume =
      sched->GetStats().rejected_submissions;
  start_flood();
  const auto wait_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (sched->GetStats().rejected_submissions == rejected_before_resume &&
         std::chrono::steady_clock::now() < wait_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_GT(sched->GetStats().rejected_submissions, rejected_before_resume);

  uint32_t resume_calls = 0;
  bool saw_command_complete = false;
  while (!saw_command_complete) {
    ++resume_calls;
    SendExecuteFrame(sp.fds[0], "p_cur", kPageRows);
    SendSyncFrame(sp.fds[0]);

    size_t page_rows = 0;
    bool page_suspended = false;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == 'D') {
        ++page_rows;
      } else if (pkt.type == 's') {
        page_suspended = true;
      } else if (pkt.type == 'C') {
        saw_command_complete = true;
      } else if (pkt.type == 'E') {
        auto fields = DecodeErrorFields(pkt.body);
        FAIL() << "unexpected cursor resume error on call " << resume_calls
               << " sqlstate=" << fields['C'] << " msg=" << fields['M'];
      } else if (pkt.type == 'Z') {
        break;
      }
    }
    total_rows += page_rows;
    if (!saw_command_complete) {
      ASSERT_TRUE(page_suspended);
      ASSERT_EQ(page_rows, kPageRows);
    }
  }

  pause_and_drain_flood();
  EXPECT_EQ(total_rows, kCursorRows);
  EXPECT_GE(resume_calls, 59u);

  const CooperativeSchedulerStats after = sched->GetStats();
  EXPECT_GT(after.demotions_l0_to_l1, before_all.demotions_l0_to_l1);
  EXPECT_GT(after.rejected_submissions, rejected_before_resume);

  SendCloseFrame(sp.fds[0], 'P', "p_cur");
  SendCloseFrame(sp.fds[0], 'S', "s_cur");
  SendSyncFrame(sp.fds[0]);
  char final_status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &final_status);
  EXPECT_EQ(final_status, 'I');

  {
    std::lock_guard<std::mutex> lk(flood->mu);
    flood->stop.store(true, std::memory_order_release);
    flood->active.store(false, std::memory_order_release);
  }
  flood->cv.notify_all();
  oltp_flooder.join();

  SendTerminate(sp.fds[0]);
  io_thread.join();
  tracker->WaitDrained();
}

// -----------------------------------------------------------------------------
// BufferedAsyncStream & Fused Bind + [Describe('P')] + Execute(0) + Sync Tests
// -----------------------------------------------------------------------------

namespace {

std::string EncodeFrontendPacketBytes(char type, std::string_view body) {
  std::string out;
  out.reserve(5u + body.size());
  out.push_back(type);
  AppendBe32(&out, static_cast<uint32_t>(4u + body.size()));
  out.append(body.data(), body.size());
  return out;
}

std::string EncodeBindFrameBytes(
    std::string_view portal_name, std::string_view stmt_name,
    const std::vector<int16_t>& param_formats,
    const std::vector<std::optional<std::string>>& param_values,
    const std::vector<int16_t>& result_formats) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendCString(&body, stmt_name);
  AppendBe16(&body, static_cast<int16_t>(param_formats.size()));
  for (int16_t fmt : param_formats) {
    AppendBe16(&body, fmt);
  }
  AppendBe16(&body, static_cast<int16_t>(param_values.size()));
  for (const auto& val : param_values) {
    if (!val.has_value()) {
      AppendBeI32(&body, -1);
    } else {
      AppendBeI32(&body, static_cast<int32_t>(val->size()));
      body.append(*val);
    }
  }
  AppendBe16(&body, static_cast<int16_t>(result_formats.size()));
  for (int16_t fmt : result_formats) {
    AppendBe16(&body, fmt);
  }
  return EncodeFrontendPacketBytes('B', body);
}

std::string EncodeDescribeFrameBytes(char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  return EncodeFrontendPacketBytes('D', body);
}

std::string EncodeExecuteFrameBytes(std::string_view portal_name,
                                    int32_t max_rows) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendBeI32(&body, max_rows);
  return EncodeFrontendPacketBytes('E', body);
}

std::string EncodeSyncFrameBytes() {
  return EncodeFrontendPacketBytes('S', "");
}

std::string EncodeFlushFrameBytes() {
  return EncodeFrontendPacketBytes('H', "");
}

std::string EncodeSimpleQueryBytes(std::string_view sql) {
  std::string body(sql);
  body.push_back('\0');
  return EncodeFrontendPacketBytes('Q', body);
}

std::vector<std::optional<std::string>> DecodeDataRowValues(
    const std::vector<uint8_t>& body) {
  std::vector<std::optional<std::string>> cols;
  if (body.size() < 2u) {
    return cols;
  }
  uint16_t net_cols = 0;
  std::memcpy(&net_cols, body.data(), 2);
  const uint16_t num_cols = ntohs(net_cols);
  cols.reserve(num_cols);
  size_t pos = 2;
  for (uint16_t i = 0; i < num_cols && pos + 4 <= body.size(); ++i) {
    const int32_t len = static_cast<int32_t>(ReadBeU32(body.data() + pos));
    pos += 4;
    if (len == -1) {
      cols.emplace_back(std::nullopt);
    } else if (len >= 0 && pos + static_cast<size_t>(len) <= body.size()) {
      cols.emplace_back(std::in_place,
                        reinterpret_cast<const char*>(body.data() + pos),
                        static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
    }
  }
  return cols;
}

std::string DecodeCommandTag(const std::vector<uint8_t>& body) {
  size_t len = body.size();
  while (len > 0 && body[len - 1] == 0) {
    --len;
  }
  return std::string(reinterpret_cast<const char*>(body.data()), len);
}

}  // namespace

TEST(AsioServerTest, BufferedWireFusesBindExecuteSyncIntoOneHopAndOneWrite) {
  ScopedTempDir tmp("buffered_wire_fusion_1hop");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE kv (id INT PRIMARY KEY, val TEXT)").ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO kv VALUES (1, 'alice'), (2, 'bob'), "
                              "(3, 'charlie')")
                    .ok());
  }

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 8101); });

  SendStartupV3(sp.fds[0], "fusion_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  // Prepare the point-lookup statement once.
  SendParseFrame(sp.fds[0], "s_pt", "SELECT id, val FROM kv WHERE id = $1",
                 {23u});
  SendSyncFrame(sp.fds[0]);
  char txn_status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  // 1. Pattern A: Pipelined `Bind + Execute(max_rows=0) + Sync` sent in a
  //    single write MUST fuse into 1 scheduler hop, 1 read, and 1 write.
  {
    const WireIoStats before = server.GetWireIoStats();

    std::string pipeline;
    pipeline += EncodeBindFrameBytes("", "s_pt", {0}, {"2"}, {0});
    pipeline += EncodeExecuteFrameBytes("", 0);
    pipeline += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], pipeline.data(), pipeline.size());

    std::vector<char> types;
    std::vector<std::optional<std::string>> row_vals;
    std::string cmd_tag;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      types.push_back(pkt.type);
      if (pkt.type == 'D') {
        row_vals = DecodeDataRowValues(pkt.body);
      } else if (pkt.type == 'C') {
        cmd_tag = DecodeCommandTag(pkt.body);
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }

    const WireIoStats after = server.GetWireIoStats();
    EXPECT_EQ(types, (std::vector<char>{'2', 'D', 'C', 'Z'}));
    ASSERT_EQ(row_vals.size(), 2u);
    EXPECT_EQ(row_vals[0], std::optional<std::string>("2"));
    EXPECT_EQ(row_vals[1], std::optional<std::string>("bob"));
    EXPECT_EQ(cmd_tag, "SELECT 1");
    EXPECT_EQ(txn_status, 'I');
    EXPECT_EQ(after.scheduler_hops - before.scheduler_hops, 1u);
    EXPECT_EQ(after.fused_pipeline_hops - before.fused_pipeline_hops, 1u);
    EXPECT_EQ(after.write_syscalls - before.write_syscalls, 1u);
    EXPECT_EQ(after.read_syscalls - before.read_syscalls, 1u);
  }

  // 2. Pattern B: Pipelined `Bind + Describe('P') + Execute(max_rows=0) + Sync`
  //    sent in a single write MUST ALSO fuse into 1 scheduler hop & 1 write.
  {
    const WireIoStats before = server.GetWireIoStats();

    std::string pipeline;
    pipeline += EncodeBindFrameBytes("", "s_pt", {0}, {"3"}, {0});
    pipeline += EncodeDescribeFrameBytes('P', "");
    pipeline += EncodeExecuteFrameBytes("", 0);
    pipeline += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], pipeline.data(), pipeline.size());

    std::vector<char> types;
    std::vector<std::optional<std::string>> row_vals;
    std::string cmd_tag;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      types.push_back(pkt.type);
      if (pkt.type == 'D') {
        row_vals = DecodeDataRowValues(pkt.body);
      } else if (pkt.type == 'C') {
        cmd_tag = DecodeCommandTag(pkt.body);
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }

    const WireIoStats after = server.GetWireIoStats();
    EXPECT_EQ(types, (std::vector<char>{'2', 'T', 'D', 'C', 'Z'}));
    ASSERT_EQ(row_vals.size(), 2u);
    EXPECT_EQ(row_vals[0], std::optional<std::string>("3"));
    EXPECT_EQ(row_vals[1], std::optional<std::string>("charlie"));
    EXPECT_EQ(cmd_tag, "SELECT 1");
    EXPECT_EQ(txn_status, 'I');
    EXPECT_EQ(after.scheduler_hops - before.scheduler_hops, 1u);
    EXPECT_EQ(after.fused_pipeline_hops - before.fused_pipeline_hops, 1u);
    EXPECT_EQ(after.write_syscalls - before.write_syscalls, 1u);
    EXPECT_EQ(after.read_syscalls - before.read_syscalls, 1u);
  }

  // 3. Single-statement Simple Query (`'Q'`) also coalesces `'T' + 'D' + 'C' +
  //    'Z'` into 1 scheduler hop and 1 `async_write` syscall.
  {
    const WireIoStats before = server.GetWireIoStats();

    const std::string q =
        EncodeSimpleQueryBytes("SELECT id, val FROM kv WHERE id = 1");
    WriteAll(sp.fds[0], q.data(), q.size());

    std::vector<char> types;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      types.push_back(pkt.type);
      if (pkt.type == 'Z') {
        break;
      }
    }

    const WireIoStats after = server.GetWireIoStats();
    EXPECT_EQ(types, (std::vector<char>{'T', 'D', 'C', 'Z'}));
    EXPECT_EQ(after.scheduler_hops - before.scheduler_hops, 1u);
    EXPECT_EQ(after.write_syscalls - before.write_syscalls, 1u);
  }

  SendTerminate(sp.fds[0]);
  srv.join();
}

TEST(AsioServerTest,
     FusedBindExecuteSyncHandlesErrorsFragmentedReadsAndStreamingFallback) {
  ScopedTempDir tmp("buffered_wire_fusion_edges");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  constexpr size_t kBigRows = 5000;
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE kv (id INT PRIMARY KEY, val TEXT)").ok());
    ASSERT_TRUE(
        setup->Execute("INSERT INTO kv VALUES (1, 'alice'), (2, 'bob')").ok());
    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE big_fused "
                              "(id INT PRIMARY KEY, pad TEXT)")
                    .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO big_fused "
                              "SELECT g, repeat('x', 32) "
                              "FROM generate_series(1, 5000) AS g")
                    .ok());
  }

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 8102); });

  SendStartupV3(sp.fds[0], "edge_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendParseFrame(sp.fds[0], "s_pt", "SELECT id, val FROM kv WHERE id = $1",
                 {23u});
  SendParseFrame(sp.fds[0], "s_div", "SELECT 100 / $1", {23u});
  SendParseFrame(sp.fds[0], "s_big",
                 "SELECT id, pad FROM big_fused WHERE id >= $1", {23u});
  SendSyncFrame(sp.fds[0]);
  char txn_status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &txn_status);
  ASSERT_EQ(txn_status, 'I');

  // 1. Fragmented 1-byte-at-a-time delivery of `Bind + Execute(0) + Sync`
  //    decodes cleanly without corruption.
  {
    std::string pipeline;
    pipeline += EncodeBindFrameBytes("", "s_pt", {0}, {"1"}, {0});
    pipeline += EncodeExecuteFrameBytes("", 0);
    pipeline += EncodeSyncFrameBytes();

    std::thread trickle([&]() {
      for (char ch : pipeline) {
        WriteAll(sp.fds[0], &ch, 1);
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    });

    std::vector<char> types;
    std::vector<std::optional<std::string>> row_vals;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      types.push_back(pkt.type);
      if (pkt.type == 'D') {
        row_vals = DecodeDataRowValues(pkt.body);
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    trickle.join();

    EXPECT_EQ(types, (std::vector<char>{'2', 'D', 'C', 'Z'}));
    ASSERT_EQ(row_vals.size(), 2u);
    EXPECT_EQ(row_vals[0], std::optional<std::string>("1"));
    EXPECT_EQ(row_vals[1], std::optional<std::string>("alice"));
    EXPECT_EQ(txn_status, 'I');
  }

  // 2. `Bind` error (`22P02`) inside fused `Bind + Execute(0) + Sync` emits
  //    `ErrorResponse` + `ReadyForQuery` and leaves the connection healthy.
  {
    const WireIoStats before = server.GetWireIoStats();
    std::string bad_bind;
    bad_bind += EncodeBindFrameBytes("", "s_pt", {0}, {"not_an_int"}, {0});
    bad_bind += EncodeExecuteFrameBytes("", 0);
    bad_bind += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], bad_bind.data(), bad_bind.size());

    std::vector<char> types;
    std::string sqlstate;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      types.push_back(pkt.type);
      if (pkt.type == 'E') {
        sqlstate = DecodeErrorFields(pkt.body)['C'];
      } else if (pkt.type == 'Z') {
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    const WireIoStats after = server.GetWireIoStats();
    EXPECT_EQ(types, (std::vector<char>{'E', 'Z'}));
    EXPECT_EQ(sqlstate, "22P02");
    EXPECT_EQ(txn_status, 'I');
    EXPECT_EQ(after.fused_pipeline_hops - before.fused_pipeline_hops, 1u);

    // Follow-up valid fused query succeeds immediately on the same connection.
    std::string good;
    good += EncodeBindFrameBytes("", "s_pt", {0}, {"2"}, {0});
    good += EncodeExecuteFrameBytes("", 0);
    good += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], good.data(), good.size());

    std::vector<std::optional<std::string>> row_vals;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == 'D') {
        row_vals = DecodeDataRowValues(pkt.body);
      } else if (pkt.type == 'E') {
        ADD_FAILURE() << "unexpected error after Bind failure recovery";
      } else if (pkt.type == 'Z') {
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    ASSERT_EQ(row_vals.size(), 2u);
    EXPECT_EQ(row_vals[1], std::optional<std::string>("bob"));
    EXPECT_EQ(txn_status, 'I');
  }

  // 3. `Execute` runtime error (`22012` div-by-zero) inside fused
  //    `Bind + Execute(0) + Sync` emits `BindComplete` + `ErrorResponse` +
  //    `ReadyForQuery` cleanly.
  {
    const WireIoStats before = server.GetWireIoStats();
    std::string div_zero;
    div_zero += EncodeBindFrameBytes("", "s_div", {0}, {"0"}, {0});
    div_zero += EncodeExecuteFrameBytes("", 0);
    div_zero += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], div_zero.data(), div_zero.size());

    std::vector<char> types;
    std::string sqlstate;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      types.push_back(pkt.type);
      if (pkt.type == 'E') {
        sqlstate = DecodeErrorFields(pkt.body)['C'];
      } else if (pkt.type == 'Z') {
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    const WireIoStats after = server.GetWireIoStats();
    EXPECT_EQ(types, (std::vector<char>{'2', 'E', 'Z'}));
    EXPECT_EQ(sqlstate, "22012");
    EXPECT_EQ(txn_status, 'I');
    EXPECT_EQ(after.fused_pipeline_hops - before.fused_pipeline_hops, 1u);

    // Follow-up division succeeds cleanly.
    std::string div_ok;
    div_ok += EncodeBindFrameBytes("", "s_div", {0}, {"5"}, {0});
    div_ok += EncodeExecuteFrameBytes("", 0);
    div_ok += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], div_ok.data(), div_ok.size());

    std::vector<std::optional<std::string>> row_vals;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == 'D') {
        row_vals = DecodeDataRowValues(pkt.body);
      } else if (pkt.type == 'Z') {
        break;
      }
    }
    ASSERT_EQ(row_vals.size(), 1u);
    EXPECT_EQ(row_vals[0], std::optional<std::string>("20"));
  }

  // 4. Multi-batch streaming `Execute` (> 4,096 rows) inside fused
  //    `Bind + Describe('P') + Execute(0) + Sync` flushes batch 1 immediately,
  //    streams batches 2..N, and emits `CommandComplete` + `ReadyForQuery`.
  {
    const WireIoStats before = server.GetWireIoStats();
    std::string big_pipe;
    big_pipe += EncodeBindFrameBytes("", "s_big", {0}, {"1"}, {0});
    big_pipe += EncodeDescribeFrameBytes('P', "");
    big_pipe += EncodeExecuteFrameBytes("", 0);
    big_pipe += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], big_pipe.data(), big_pipe.size());

    bool saw_bind = false;
    bool saw_row_desc = false;
    size_t row_count = 0;
    std::string cmd_tag;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == '2') {
        saw_bind = true;
      } else if (pkt.type == 'T') {
        saw_row_desc = true;
      } else if (pkt.type == 'D') {
        ++row_count;
      } else if (pkt.type == 'C') {
        cmd_tag = DecodeCommandTag(pkt.body);
      } else if (pkt.type == 'E') {
        auto fields = DecodeErrorFields(pkt.body);
        ADD_FAILURE() << "unexpected multi-batch error sqlstate=" << fields['C']
                      << " msg=" << fields['M'];
      } else if (pkt.type == 'Z') {
        txn_status = static_cast<char>(pkt.body[0]);
        break;
      }
    }
    const WireIoStats after = server.GetWireIoStats();
    EXPECT_TRUE(saw_bind);
    EXPECT_TRUE(saw_row_desc);
    EXPECT_EQ(row_count, kBigRows);
    EXPECT_EQ(cmd_tag, "SELECT 5000");
    EXPECT_EQ(txn_status, 'I');
    EXPECT_EQ(after.fused_pipeline_hops - before.fused_pipeline_hops, 1u);
    EXPECT_GE(after.scheduler_hops - before.scheduler_hops, 2u);
    EXPECT_GE(after.write_syscalls - before.write_syscalls, 2u);
  }

  // 5. `FlushMsg` ('H') flushes buffered Extended Query replies immediately
  //    without waiting for `SyncMsg`.
  {
    SendParseFrame(sp.fds[0], "s_flush", "SELECT 42", {});
    SendDescribeFrame(sp.fds[0], 'S', "s_flush");
    const std::string flush_pkt = EncodeFlushFrameBytes();
    WriteAll(sp.fds[0], flush_pkt.data(), flush_pkt.size());

    WirePacket p1, p2, p3;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &p1));
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &p2));
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &p3));
    EXPECT_EQ(p1.type, '1');
    EXPECT_EQ(p2.type, 't');
    EXPECT_EQ(p3.type, 'T');

    SendSyncFrame(sp.fds[0]);
    WirePacket pz;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pz));
    EXPECT_EQ(pz.type, 'Z');
    ASSERT_EQ(pz.body.size(), 1u);
    EXPECT_EQ(static_cast<char>(pz.body[0]), 'I');
  }

  // 6. `idle_in_transaction_session_timeout` fires cleanly with `FATAL 25P03`
  //    (and NO trailing `ReadyForQuery`) when sitting idle on
  //    `BufferedAsyncStream` after a fused Extended Query inside `BEGIN`.
  {
    SendSimpleQuery(sp.fds[0],
                    "SET idle_in_transaction_session_timeout = '80ms'; BEGIN;");
    DrainQueryCheckingNoError(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'T');

    std::string in_txn_pipe;
    in_txn_pipe += EncodeBindFrameBytes("", "s_pt", {0}, {"1"}, {0});
    in_txn_pipe += EncodeExecuteFrameBytes("", 0);
    in_txn_pipe += EncodeSyncFrameBytes();
    WriteAll(sp.fds[0], in_txn_pipe.data(), in_txn_pipe.size());
    DrainQueryCheckingNoError(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'T');

    WirePacket fatal_pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &fatal_pkt));
    EXPECT_EQ(fatal_pkt.type, 'E');
    auto fields = DecodeErrorFields(fatal_pkt.body);
    EXPECT_EQ(fields['S'], "FATAL");
    EXPECT_EQ(fields['V'], "FATAL");
    EXPECT_EQ(fields['C'], "25P03");

    WirePacket trailing;
    EXPECT_FALSE(TryReadBackendPacket(sp.fds[0], &trailing));
  }

  srv.join();
}

TEST(AsioServerTest, PgServerLazyIdleTimerShrinkAndSlide) {
  ScopedTempDir tmp("lazy_idle_timer_shrink_and_slide");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.idle_in_transaction_timeout_ms = 300000;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  // 1. Shrink re-arm: start with default 300s timeout (`BEGIN; SELECT 1;`),
  //    then shrink `idle_in_transaction_session_timeout` to 80ms (`desired <
  //    armed_deadline`), and verify `FATAL 25P03` arrives within < 1s.
  {
    SocketPairGuard sp;
    std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9101); });

    SendStartupV3(sp.fds[0], "shrink_user");
    char txn_status = '\0';
    DrainUntilReadyForQuery(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'I');

    SendSimpleQuery(sp.fds[0], "BEGIN; SELECT 1;");
    DrainQueryCheckingNoError(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'T');

    SendSimpleQuery(sp.fds[0],
                    "SET idle_in_transaction_session_timeout = '80ms'; "
                    "SELECT 2;");
    DrainQueryCheckingNoError(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'T');

    const auto shrunk_at = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    pollfd pfd{};
    pfd.fd = sp.fds[0];
    pfd.events = POLLIN;
    const auto deadline = shrunk_at + std::chrono::seconds(1);
    int poll_rc = 0;
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        break;
      }
      const int rem_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count());
      poll_rc = ::poll(&pfd, 1, std::max(1, rem_ms));
      if (poll_rc < 0 && errno == EINTR) {
        continue;
      }
      break;
    }
    ASSERT_GT(poll_rc, 0)
        << "expected FATAL 25P03 within 1s after shrinking timeout";
    EXPECT_LT(std::chrono::steady_clock::now() - shrunk_at,
              std::chrono::seconds(1));

    WirePacket fatal_pkt;
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &fatal_pkt));
    EXPECT_EQ(fatal_pkt.type, 'E');
    auto fields = DecodeErrorFields(fatal_pkt.body);
    EXPECT_EQ(fields['S'], "FATAL");
    EXPECT_EQ(fields['V'], "FATAL");
    EXPECT_EQ(fields['C'], "25P03");

    WirePacket trailing;
    EXPECT_FALSE(TryReadBackendPacket(sp.fds[0], &trailing));
    srv.join();
  }

  // 2. Sliding deadline: set 150ms timeout, open transaction, then issue 5
  //    queries spaced 60ms apart (300ms total > 150ms initial deadline). All 5
  //    queries and COMMIT must succeed without premature timeout.
  {
    SocketPairGuard sp;
    std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9102); });

    SendStartupV3(sp.fds[0], "slide_user");
    char txn_status = '\0';
    DrainUntilReadyForQuery(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'I');

    SendSimpleQuery(sp.fds[0],
                    "SET idle_in_transaction_session_timeout = '150ms'; "
                    "BEGIN;");
    DrainQueryCheckingNoError(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'T');

    for (int i = 0; i < 5; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      SendSimpleQuery(sp.fds[0], "SELECT 1;");
      DrainQueryCheckingNoError(sp.fds[0], &txn_status);
      ASSERT_EQ(txn_status, 'T') << "failed on sliding iteration " << i;
    }

    SendSimpleQuery(sp.fds[0], "COMMIT;");
    DrainQueryCheckingNoError(sp.fds[0], &txn_status);
    ASSERT_EQ(txn_status, 'I');

    SendTerminate(sp.fds[0]);
    srv.join();
  }
}

TEST(AsioServerTest, InflightWireTaskTrackerConcurrentStress) {
  InflightWireTaskTracker tracker;

  // 1. Direct concurrent WaitDrained() vs Leave() wakeup rounds.
  for (int round = 0; round < 200; ++round) {
    tracker.Enter();
    std::atomic<bool> waiter_entered{false};
    std::thread waiter([&]() {
      waiter_entered.store(true, std::memory_order_release);
      tracker.WaitDrained();
    });
    while (!waiter_entered.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    if ((round & 1) == 0) {
      std::this_thread::yield();
    }
    tracker.Leave();
    waiter.join();
  }

  // 2. 8 producer threads x 50,000 Enter/Leave pairs with concurrent waiter
  //    and post-join WaitDrained().
  constexpr int kThreads = 8;
  constexpr int kPairsPerThread = 50000;
  std::atomic<bool> producers_done{false};
  std::atomic<uint64_t> waiter_drains{0};

  std::vector<std::thread> producers;
  producers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    producers.emplace_back([&]() {
      for (int i = 0; i < kPairsPerThread; ++i) {
        tracker.Enter();
        if ((i & 63) == 0) {
          std::this_thread::yield();
        }
        tracker.Leave();
      }
    });
  }

  std::thread waiter([&]() {
    while (!producers_done.load(std::memory_order_acquire)) {
      tracker.WaitDrained();
      waiter_drains.fetch_add(1, std::memory_order_relaxed);
      std::this_thread::yield();
    }
    tracker.WaitDrained();
    waiter_drains.fetch_add(1, std::memory_order_relaxed);
  });

  for (auto& t : producers) {
    t.join();
  }
  producers_done.store(true, std::memory_order_release);
  waiter.join();

  EXPECT_GE(waiter_drains.load(std::memory_order_relaxed), 1u);
}

// -----------------------------------------------------------------------------
// Multi-Reactor PgServer (`--io-threads`) Tests
// -----------------------------------------------------------------------------

namespace {

struct FdGuard {
  int fd = -1;

  FdGuard() = default;
  explicit FdGuard(int f) : fd(f) {}
  ~FdGuard() { reset(); }

  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
  FdGuard(FdGuard&& other) noexcept : fd(other.fd) { other.fd = -1; }
  FdGuard& operator=(FdGuard&& other) noexcept {
    if (this != &other) {
      reset();
      fd = other.fd;
      other.fd = -1;
    }
    return *this;
  }

  void reset(int next = -1) noexcept {
    if (fd >= 0) {
      ::close(fd);
    }
    fd = next;
  }
};

int ConnectTcpLoopback(uint16_t port, std::chrono::milliseconds rcv_timeout =
                                          std::chrono::milliseconds{0}) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  if (rcv_timeout.count() > 0) {
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(rcv_timeout.count() / 1000);
    tv.tv_usec = static_cast<suseconds_t>((rcv_timeout.count() % 1000) * 1000);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    ::close(fd);
    return -1;
  }
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool TryWriteAll(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, p + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

bool TryReadAll(int fd, void* data, size_t len,
                const std::atomic<bool>* abort_flag = nullptr) {
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    if (abort_flag != nullptr && abort_flag->load(std::memory_order_acquire)) {
      return false;
    }
    const ssize_t n = ::recv(fd, p + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
        abort_flag != nullptr) {
      continue;
    }
    return false;
  }
  return true;
}

bool TrySendStartupV3(int fd, std::string_view user) {
  std::string payload;
  payload.append("user", 4);
  payload.push_back('\0');
  payload.append(user.data(), user.size());
  payload.push_back('\0');
  payload.push_back('\0');

  const uint32_t total_len = htonl(static_cast<uint32_t>(8 + payload.size()));
  const uint32_t proto_v3 = htonl(196608u);
  return TryWriteAll(fd, &total_len, 4) && TryWriteAll(fd, &proto_v3, 4) &&
         TryWriteAll(fd, payload.data(), payload.size());
}

bool TrySendSimpleQuery(int fd, std::string_view sql) {
  const std::string pkt = EncodeSimpleQueryBytes(sql);
  return TryWriteAll(fd, pkt.data(), pkt.size());
}

bool TrySendTerminate(int fd) {
  const std::string pkt = EncodeFrontendPacketBytes('X', "");
  return TryWriteAll(fd, pkt.data(), pkt.size());
}

bool TryDrainUntilReadyForQuery(int fd,
                                const std::atomic<bool>* abort_flag = nullptr) {
  while (true) {
    char type = '\0';
    uint32_t net_len = 0;
    if (!TryReadAll(fd, &type, 1, abort_flag) ||
        !TryReadAll(fd, &net_len, 4, abort_flag)) {
      return false;
    }
    const uint32_t len = ntohl(net_len);
    if (len < 4u) {
      return false;
    }
    std::string body(len - 4u, '\0');
    if (!body.empty() &&
        !TryReadAll(fd, body.data(), body.size(), abort_flag)) {
      return false;
    }
    if (type == 'Z') {
      return body.size() == 1u;
    }
  }
}

void CloseClientCleanlyAndWaitEof(FdGuard* client) {
  if (client == nullptr || client->fd < 0) {
    return;
  }
  SendTerminate(client->fd);
  WirePacket trailing;
  while (TryReadBackendPacket(client->fd, &trailing)) {}
  client->reset();
}

struct ScopedShortUnixDir {
  fs::path path;

  explicit ScopedShortUnixDir(const std::string& suffix)
      : path(fs::path("/tmp") /
             ("rsql_t_" + std::to_string(::getpid()) + "_" + suffix)) {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }

  ~ScopedShortUnixDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

uint16_t ReserveFreeLoopbackTcpPort() {
  FdGuard sock(::socket(AF_INET, SOCK_STREAM, 0));
  if (sock.fd < 0) {
    return 0;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    return 0;
  }
  if (::bind(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    return 0;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(sock.fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
    return 0;
  }
  return ntohs(addr.sin_port);
}

bool CanBindLoopbackTcpPort(uint16_t port) {
  FdGuard sock(::socket(AF_INET, SOCK_STREAM, 0));
  if (sock.fd < 0) {
    return false;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    return false;
  }
  return ::bind(sock.fd, reinterpret_cast<const sockaddr*>(&addr),
                sizeof(addr)) == 0;
}

int ConnectUnixDomainSocket(std::string_view sock_path) {
  sockaddr_un addr{};
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    return -1;
  }
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size() + 1);
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

FdGuard BindUnixSocket(std::string_view sock_path, bool listen_socket) {
  sockaddr_un addr{};
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    return FdGuard{};
  }
  FdGuard sock(::socket(AF_UNIX, SOCK_STREAM, 0));
  if (sock.fd < 0) {
    return FdGuard{};
  }
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size() + 1);
  if (::bind(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    return FdGuard{};
  }
  if (listen_socket && ::listen(sock.fd, 4) != 0) {
    return FdGuard{};
  }
  return sock;
}

}  // namespace

TEST(AsioServerTest, PgServerIoThreadsResolution) {
  ScopedTempDir tmp("io_threads_resolution");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  const uint32_t hw_raw = std::thread::hardware_concurrency();
  const uint32_t hw = (hw_raw > 0) ? hw_raw : 4u;
  const uint32_t expected_auto = std::clamp<uint32_t>(hw / 2u, 1u, 4u);

  PgServer auto_default(db.get(), "127.0.0.1", 0);
  EXPECT_EQ(auto_default.io_threads(), expected_auto);
  EXPECT_TRUE(auto_default.unix_socket_path().empty());

  PgServer auto_zero(db.get(), "127.0.0.1", 0, /*worker_threads=*/0,
                     /*max_connections=*/1024, /*max_worker_threads=*/0,
                     /*io_threads=*/0);
  EXPECT_EQ(auto_zero.io_threads(), expected_auto);

  PgServer one_io(db.get(), "127.0.0.1", 0, /*worker_threads=*/0,
                  /*max_connections=*/1024, /*max_worker_threads=*/0,
                  /*io_threads=*/1);
  EXPECT_EQ(one_io.io_threads(), 1u);

  PgServer four_io(db.get(), "127.0.0.1", 0, /*worker_threads=*/0,
                   /*max_connections=*/1024, /*max_worker_threads=*/0,
                   /*io_threads=*/4);
  EXPECT_EQ(four_io.io_threads(), 4u);

  PgServer clamped_io(db.get(), "127.0.0.1", 0, /*worker_threads=*/0,
                      /*max_connections=*/1024, /*max_worker_threads=*/0,
                      /*io_threads=*/999);
  EXPECT_EQ(clamped_io.io_threads(), kMaxIoThreads);
  EXPECT_EQ(clamped_io.io_threads(), 64u);
}

TEST(AsioServerTest, PgServerMultiReactorConcurrentQueriesAndStats) {
  ScopedTempDir tmp("multi_reactor_concurrent_stats");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/4,
                  /*max_connections=*/8, /*max_worker_threads=*/0,
                  /*io_threads=*/4);
  EXPECT_EQ(server.io_threads(), 4u);
  ASSERT_TRUE(server.Start().ok());
  EXPECT_TRUE(server.is_running());
  EXPECT_TRUE(server.unix_socket_path().empty());

  const uint16_t port = server.bound_port();
  ASSERT_GT(port, 0u);

  constexpr int kMaxClients = 8;
  std::vector<FdGuard> clients;
  clients.reserve(kMaxClients);
  for (int i = 0; i < kMaxClients; ++i) {
    FdGuard client(ConnectTcpLoopback(port));
    ASSERT_GE(client.fd, 0) << "client " << i << " failed to connect";
    clients.push_back(std::move(client));
  }

  // Run 20 queries per client (10 Simple + 10 Extended) concurrently across
  // all 4 reactor shards while keeping all 8 connections open.
  std::vector<std::thread> workers;
  workers.reserve(kMaxClients);
  for (int c = 0; c < kMaxClients; ++c) {
    workers.emplace_back([&, c]() {
      const int fd = clients[c].fd;
      SendStartupV3(fd, "mr_user_" + std::to_string(c));
      DrainHandshakeCaptureKey(fd, nullptr, nullptr);

      SendParseFrame(fd, "s_echo", "SELECT $1::INT + 10", {23u});
      SendSyncFrame(fd);
      char txn_status = '\0';
      DrainQueryCheckingNoError(fd, &txn_status);
      ASSERT_EQ(txn_status, 'I');

      for (int i = 0; i < 10; ++i) {
        SendSimpleQuery(fd, "SELECT " + std::to_string(c * 100 + i));
        bool saw_row = false;
        while (true) {
          WirePacket pkt;
          ASSERT_TRUE(TryReadBackendPacket(fd, &pkt));
          if (pkt.type == 'D') {
            auto vals = DecodeDataRowValues(pkt.body);
            ASSERT_EQ(vals.size(), 1u);
            EXPECT_EQ(vals[0],
                      std::optional<std::string>(std::to_string(c * 100 + i)));
            saw_row = true;
          } else if (pkt.type == 'E') {
            auto fields = DecodeErrorFields(pkt.body);
            FAIL() << "unexpected Simple error sqlstate=" << fields['C']
                   << " msg=" << fields['M'];
          } else if (pkt.type == 'Z') {
            ASSERT_EQ(pkt.body.size(), 1u);
            EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
            break;
          }
        }
        EXPECT_TRUE(saw_row);
      }

      for (int i = 0; i < 10; ++i) {
        const std::string arg = std::to_string(c * 100 + i);
        std::string pipe;
        pipe += EncodeBindFrameBytes("", "s_echo", {0}, {arg}, {0});
        pipe += EncodeExecuteFrameBytes("", 0);
        pipe += EncodeSyncFrameBytes();
        WriteAll(fd, pipe.data(), pipe.size());

        bool saw_row = false;
        while (true) {
          WirePacket pkt;
          ASSERT_TRUE(TryReadBackendPacket(fd, &pkt));
          if (pkt.type == 'D') {
            auto vals = DecodeDataRowValues(pkt.body);
            ASSERT_EQ(vals.size(), 1u);
            EXPECT_EQ(vals[0], std::optional<std::string>(
                                   std::to_string(c * 100 + i + 10)));
            saw_row = true;
          } else if (pkt.type == 'E') {
            auto fields = DecodeErrorFields(pkt.body);
            FAIL() << "unexpected Extended error sqlstate=" << fields['C']
                   << " msg=" << fields['M'];
          } else if (pkt.type == 'Z') {
            ASSERT_EQ(pkt.body.size(), 1u);
            EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
            break;
          }
        }
        EXPECT_TRUE(saw_row);
      }
    });
  }
  for (auto& t : workers) {
    t.join();
  }

  const WireIoStats stats_mid = server.GetWireIoStats();
  EXPECT_GE(stats_mid.read_syscalls, 160u);
  EXPECT_GE(stats_mid.write_syscalls, 160u);
  EXPECT_GE(stats_mid.scheduler_hops, 160u);

  // While 8 clients remain connected (`max_connections = 8`), a 9th client
  // must be rejected cleanly across the 4-shard pool.
  {
    FdGuard rejected(ConnectTcpLoopback(port));
    ASSERT_GE(rejected.fd, 0);
    pollfd pfd{};
    pfd.fd = rejected.fd;
    pfd.events = POLLIN;
    int poll_rc = 0;
    do {
      poll_rc = ::poll(&pfd, 1, 3000);
    } while (poll_rc < 0 && errno == EINTR);
    ASSERT_GT(poll_rc, 0) << "expected 9th connection rejection within 3s";

    uint8_t byte = 0;
    const ssize_t n = ::recv(rejected.fd, &byte, 1, 0);
    EXPECT_TRUE(n == 0 || (n < 0 && errno == ECONNRESET))
        << "expected EOF/ECONNRESET for rejected 9th client, got n=" << n
        << " errno=" << errno;
  }

  // Close 1 client cleanly and verify a replacement client connects and queries.
  CloseClientCleanlyAndWaitEof(&clients[0]);
  {
    FdGuard replacement(ConnectTcpLoopback(port));
    ASSERT_GE(replacement.fd, 0);
    SendStartupV3(replacement.fd, "replacement_user");
    DrainHandshakeCaptureKey(replacement.fd, nullptr, nullptr);
    SendSimpleQuery(replacement.fd, "SELECT 777");
    char txn_status = '\0';
    DrainQueryCheckingNoError(replacement.fd, &txn_status);
    EXPECT_EQ(txn_status, 'I');
    CloseClientCleanlyAndWaitEof(&replacement);
  }

  for (int i = 1; i < kMaxClients; ++i) {
    CloseClientCleanlyAndWaitEof(&clients[i]);
  }

  // Verify CancelRequest from a separate connection (routed round-robin onto a
  // different reactor shard) cancels a sleeping query (`pg_sleep(5)`).
  {
    FdGuard target(ConnectTcpLoopback(port));
    ASSERT_GE(target.fd, 0);
    SendStartupV3(target.fd, "cancel_target_tcp");
    uint32_t target_pid = 0;
    uint32_t secret_key = 0;
    DrainHandshakeCaptureKey(target.fd, &target_pid, &secret_key);
    ASSERT_GT(target_pid, 0u);
    ASSERT_NE(secret_key, 0u);

    const auto started_at = std::chrono::steady_clock::now();
    SendSimpleQuery(target.fd, "SELECT pg_sleep(5)");
    ASSERT_TRUE(WaitForSessionState(db.get(), target_pid, "active"));

    {
      FdGuard cancel_conn(ConnectTcpLoopback(port));
      ASSERT_GE(cancel_conn.fd, 0);
      SendCancelRequest(cancel_conn.fd, target_pid, secret_key);
      uint8_t byte = 0;
      EXPECT_EQ(::recv(cancel_conn.fd, &byte, 1, 0), 0);
    }

    bool saw_cancel_error = false;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(target.fd, &pkt));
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

    SendSimpleQuery(target.fd, "SELECT 1");
    char txn_status = '\0';
    DrainQueryCheckingNoError(target.fd, &txn_status);
    EXPECT_EQ(txn_status, 'I');
    CloseClientCleanlyAndWaitEof(&target);
  }

  server.Stop();
  EXPECT_FALSE(server.is_running());

  // Stats remain readable after Stop().
  const WireIoStats stats_after_stop = server.GetWireIoStats();
  EXPECT_GE(stats_after_stop.read_syscalls, stats_mid.read_syscalls);
  EXPECT_GE(stats_after_stop.write_syscalls, stats_mid.write_syscalls);
  EXPECT_GE(stats_after_stop.scheduler_hops, stats_mid.scheduler_hops);

  // Restart cleanly on the same Database.
  ASSERT_TRUE(server.Start().ok());
  EXPECT_TRUE(server.is_running());
  {
    FdGuard restarted_client(ConnectTcpLoopback(server.bound_port()));
    ASSERT_GE(restarted_client.fd, 0);
    SendStartupV3(restarted_client.fd, "restarted_user");
    DrainHandshakeCaptureKey(restarted_client.fd, nullptr, nullptr);
    SendSimpleQuery(restarted_client.fd, "SELECT 42");
    char txn_status = '\0';
    DrainQueryCheckingNoError(restarted_client.fd, &txn_status);
    EXPECT_EQ(txn_status, 'I');
    CloseClientCleanlyAndWaitEof(&restarted_client);
  }
  server.Stop();
  EXPECT_FALSE(server.is_running());

  const WireIoStats stats_after_restart = server.GetWireIoStats();
  EXPECT_GT(stats_after_restart.scheduler_hops,
            stats_after_stop.scheduler_hops);
}

TEST(AsioServerTest, PgServerMultiReactorStopRaceChurn) {
  ScopedTempDir tmp("multi_reactor_stop_race_churn");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/4,
                  /*max_connections=*/64, /*max_worker_threads=*/0,
                  /*io_threads=*/4);

  for (int cycle = 0; cycle < 5; ++cycle) {
    ASSERT_TRUE(server.Start().ok()) << "cycle " << cycle;
    ASSERT_TRUE(server.is_running());
    const uint16_t port = server.bound_port();
    ASSERT_GT(port, 0u);

    std::atomic<bool> stop_churn{false};
    std::atomic<uint64_t> completed_queries{0};
    std::thread churn([port, &stop_churn, &completed_queries]() {
      while (!stop_churn.load(std::memory_order_acquire)) {
        FdGuard fd(ConnectTcpLoopback(port, std::chrono::milliseconds{200}));
        if (fd.fd < 0) {
          std::this_thread::yield();
          continue;
        }
        if (TrySendStartupV3(fd.fd, "churn_user") &&
            TryDrainUntilReadyForQuery(fd.fd, &stop_churn) &&
            TrySendSimpleQuery(fd.fd, "SELECT 1") &&
            TryDrainUntilReadyForQuery(fd.fd, &stop_churn)) {
          completed_queries.fetch_add(1, std::memory_order_relaxed);
          (void)TrySendTerminate(fd.fd);
        }
      }
    });

    const auto wait_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (completed_queries.load(std::memory_order_relaxed) == 0 &&
           std::chrono::steady_clock::now() < wait_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    server.Stop();
    EXPECT_FALSE(server.is_running());

    stop_churn.store(true, std::memory_order_release);
    churn.join();
    EXPECT_GT(completed_queries.load(std::memory_order_relaxed), 0u)
        << "cycle " << cycle;
  }

  auto verify = db->CreateSession();
  auto res = verify->Execute("SELECT 123");
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_EQ(res.value().back().rows[0][0].GetInt4(), 123);
}

TEST(AsioServerTest, PgServerUnixSocketQueriesAndCleanup) {
  ScopedTempDir tmp("uds_queries_cleanup");
  ScopedShortUnixDir short_dir("uds_q");
  ASSERT_LT(short_dir.path.string().size() + 20u,
            sizeof(sockaddr_un::sun_path));

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16, /*max_worker_threads=*/0,
                  /*io_threads=*/2, short_dir.path.string());
  ASSERT_TRUE(server.Start().ok());
  ASSERT_TRUE(server.is_running());

  const uint16_t port = server.bound_port();
  ASSERT_GT(port, 0u);
  const std::string expected_sock =
      short_dir.path.string() + "/.s.PGSQL." + std::to_string(port);
  EXPECT_EQ(server.unix_socket_path(), expected_sock);

  struct stat st{};
  ASSERT_EQ(::lstat(expected_sock.c_str(), &st), 0);
  EXPECT_TRUE(S_ISSOCK(st.st_mode));
  EXPECT_EQ(st.st_mode & 0777, 0700);

  // Exercise Simple Query and Extended Query over AF_UNIX across 2 clients.
  for (int c = 0; c < 2; ++c) {
    FdGuard client(ConnectUnixDomainSocket(expected_sock));
    ASSERT_GE(client.fd, 0) << "failed to connect to UDS " << expected_sock;

    SendStartupV3(client.fd, "uds_user_" + std::to_string(c));
    DrainHandshakeCaptureKey(client.fd, nullptr, nullptr);

    // 1. Simple Query: SELECT 42
    SendSimpleQuery(client.fd, "SELECT 42");
    bool saw_simple_row = false;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(client.fd, &pkt));
      if (pkt.type == 'D') {
        auto vals = DecodeDataRowValues(pkt.body);
        ASSERT_EQ(vals.size(), 1u);
        EXPECT_EQ(vals[0], std::optional<std::string>("42"));
        saw_simple_row = true;
      } else if (pkt.type == 'E') {
        auto fields = DecodeErrorFields(pkt.body);
        FAIL() << "unexpected Simple UDS error sqlstate=" << fields['C']
               << " msg=" << fields['M'];
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
        break;
      }
    }
    EXPECT_TRUE(saw_simple_row);

    // 2. Extended Query: Parse + Bind + Execute + Sync
    SendParseFrame(client.fd, "s_uds_add", "SELECT $1::INT + 8", {23u});
    SendBindFrame(client.fd, "", "s_uds_add", {0}, {"34"}, {0});
    SendExecuteFrame(client.fd, "", 0);
    SendSyncFrame(client.fd);

    bool saw_ext_row = false;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(client.fd, &pkt));
      if (pkt.type == 'D') {
        auto vals = DecodeDataRowValues(pkt.body);
        ASSERT_EQ(vals.size(), 1u);
        EXPECT_EQ(vals[0], std::optional<std::string>("42"));
        saw_ext_row = true;
      } else if (pkt.type == 'E') {
        auto fields = DecodeErrorFields(pkt.body);
        FAIL() << "unexpected Extended UDS error sqlstate=" << fields['C']
               << " msg=" << fields['M'];
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
        break;
      }
    }
    EXPECT_TRUE(saw_ext_row);

    CloseClientCleanlyAndWaitEof(&client);
  }

  server.Stop();
  EXPECT_FALSE(server.is_running());
  EXPECT_TRUE(server.unix_socket_path().empty());
  EXPECT_FALSE(fs::exists(expected_sock));
}

TEST(AsioServerTest, PgServerUnixSocketStaleLiveAndNonSocketSafety) {
  ScopedTempDir tmp("uds_safety");
  ScopedShortUnixDir short_dir("uds_safe");

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Stale dead socket recovery: bind and close an AF_UNIX socket inode,
  //    then verify PgServer unlinks it, rebinds, and serves clients cleanly.
  {
    const uint16_t port = ReserveFreeLoopbackTcpPort();
    ASSERT_GT(port, 0u);
    const std::string sock_path =
        short_dir.path.string() + "/.s.PGSQL." + std::to_string(port);

    {
      FdGuard stale = BindUnixSocket(sock_path, /*listen_socket=*/false);
      ASSERT_GE(stale.fd, 0);
    }
    struct stat st{};
    ASSERT_EQ(::lstat(sock_path.c_str(), &st), 0);
    ASSERT_TRUE(S_ISSOCK(st.st_mode));

    PgServer server(db.get(), "127.0.0.1", port, /*worker_threads=*/2,
                    /*max_connections=*/16, /*max_worker_threads=*/0,
                    /*io_threads=*/2, short_dir.path.string());
    const Status start_st = server.Start();
    ASSERT_TRUE(start_st.ok()) << start_st.message();
    EXPECT_EQ(server.unix_socket_path(), sock_path);

    FdGuard client(ConnectUnixDomainSocket(sock_path));
    ASSERT_GE(client.fd, 0);
    SendStartupV3(client.fd, "stale_recovery_user");
    DrainHandshakeCaptureKey(client.fd, nullptr, nullptr);
    SendSimpleQuery(client.fd, "SELECT 99");
    char txn_status = '\0';
    DrainQueryCheckingNoError(client.fd, &txn_status);
    EXPECT_EQ(txn_status, 'I');
    CloseClientCleanlyAndWaitEof(&client);

    server.Stop();
    EXPECT_FALSE(fs::exists(sock_path));
  }

  // 2. Live socket collision: bind and listen on a raw AF_UNIX socket at
  //    `<short_dir>/.s.PGSQL.<free_tcp_port>`, assert PgServer::Start() fails
  //    AND leaves the live socket intact and accepting connections.
  {
    const uint16_t port = ReserveFreeLoopbackTcpPort();
    ASSERT_GT(port, 0u);
    const std::string sock_path =
        short_dir.path.string() + "/.s.PGSQL." + std::to_string(port);

    FdGuard live_listener = BindUnixSocket(sock_path, /*listen_socket=*/true);
    ASSERT_GE(live_listener.fd, 0);

    PgServer server(db.get(), "127.0.0.1", port, /*worker_threads=*/2,
                    /*max_connections=*/16, /*max_worker_threads=*/0,
                    /*io_threads=*/2, short_dir.path.string());
    const Status start_st = server.Start();
    EXPECT_FALSE(start_st.ok());
    EXPECT_FALSE(server.is_running());
    EXPECT_EQ(server.bound_port(), 0u);
    EXPECT_TRUE(server.unix_socket_path().empty());

    // Live socket file must still exist and accept incoming connections.
    struct stat st{};
    ASSERT_EQ(::lstat(sock_path.c_str(), &st), 0);
    EXPECT_TRUE(S_ISSOCK(st.st_mode));
    FdGuard probe_client(ConnectUnixDomainSocket(sock_path));
    ASSERT_GE(probe_client.fd, 0);
    const char ping = 'Z';
    ASSERT_EQ(::send(probe_client.fd, &ping, 1, 0), 1);
    bool received_ping = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
      FdGuard accepted(::accept(live_listener.fd, nullptr, nullptr));
      ASSERT_GE(accepted.fd, 0);
      char ch = '\0';
      const ssize_t n = ::recv(accepted.fd, &ch, 1, 0);
      if (n == 1 && ch == ping) {
        received_ping = true;
        break;
      }
    }
    EXPECT_TRUE(received_ping);

    // TCP port bound before UDS failed must have been rolled back cleanly.
    EXPECT_TRUE(CanBindLoopbackTcpPort(port));
  }

  // 3. Non-socket regular file safety: create a regular file at
  //    `<short_dir>/.s.PGSQL.<free_tcp_port>`, assert Start() fails AND the
  //    file is NOT deleted and its content remains intact.
  {
    const uint16_t port = ReserveFreeLoopbackTcpPort();
    ASSERT_GT(port, 0u);
    const std::string file_path =
        short_dir.path.string() + "/.s.PGSQL." + std::to_string(port);
    const std::string sentinel = "keep-regular-file-intact\n";
    {
      std::ofstream ofs(file_path, std::ios::binary);
      ASSERT_TRUE(ofs.is_open());
      ofs << sentinel;
    }

    PgServer server(db.get(), "127.0.0.1", port, /*worker_threads=*/2,
                    /*max_connections=*/16, /*max_worker_threads=*/0,
                    /*io_threads=*/2, short_dir.path.string());
    const Status start_st = server.Start();
    EXPECT_FALSE(start_st.ok());
    EXPECT_FALSE(server.is_running());
    EXPECT_EQ(server.bound_port(), 0u);
    EXPECT_TRUE(server.unix_socket_path().empty());

    ASSERT_TRUE(fs::is_regular_file(file_path));
    std::ifstream ifs(file_path, std::ios::binary);
    std::string actual((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
    EXPECT_EQ(actual, sentinel);
    EXPECT_TRUE(CanBindLoopbackTcpPort(port));
  }
}

TEST(AsioServerTest, PgServerUnixSocketSunPathOverflowRollback) {
  ScopedTempDir tmp("uds_sun_path_overflow");
  const fs::path long_dir = tmp.path / std::string(110, 'u');
  ASSERT_TRUE(fs::create_directories(long_dir));
  ASSERT_GT(long_dir.string().size(), 110u);

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  const uint16_t free_port = ReserveFreeLoopbackTcpPort();
  ASSERT_GT(free_port, 0u);

  PgServer server(db.get(), "127.0.0.1", free_port, /*worker_threads=*/2,
                  /*max_connections=*/16, /*max_worker_threads=*/0,
                  /*io_threads=*/2, long_dir.string());
  const Status st = server.Start();
  EXPECT_FALSE(st.ok());
  EXPECT_FALSE(server.is_running());
  EXPECT_EQ(server.bound_port(), 0u);
  EXPECT_TRUE(server.unix_socket_path().empty());

  // TCP port opened prior to UDS path validation must be released on rollback.
  EXPECT_TRUE(CanBindLoopbackTcpPort(free_port));
}

// -----------------------------------------------------------------------------
// Native Transactional LISTEN / NOTIFY Wire Push Tests
// -----------------------------------------------------------------------------

namespace {

struct DecodedNotificationFrame {
  uint32_t sender_pid = 0;
  std::string channel;
  std::string payload;
};

DecodedNotificationFrame DecodeNotificationBody(
    const std::vector<uint8_t>& body) {
  DecodedNotificationFrame out;
  if (body.size() < 6u) {
    return out;
  }
  out.sender_pid = ReadBeU32(body.data());
  const auto* ch_start = reinterpret_cast<const char*>(body.data() + 4u);
  const auto* end = reinterpret_cast<const char*>(body.data() + body.size());
  const auto* ch_nul = std::find(ch_start, end, '\0');
  if (ch_nul == end) {
    return out;
  }
  out.channel.assign(ch_start, ch_nul);

  const auto* pay_start = ch_nul + 1;
  const auto* pay_nul = std::find(pay_start, end, '\0');
  out.payload.assign(pay_start, pay_nul);
  return out;
}

bool WaitReadableWithinMs(int fd, int timeout_ms) {
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, timeout_ms);
  return rc > 0 && (pfd.revents & POLLIN) != 0;
}

}  // namespace

TEST(AsioServerTest, ListenNotifyIdleAsyncPushWithoutClientTraffic) {
  ScopedTempDir tmp("listen_notify_idle_push");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard listener_sp;
  std::thread listener_srv([&]() {
    server.ServeClientFdForTest(listener_sp.fds[1], /*backend_pid=*/9101);
  });

  SendStartupV3(listener_sp.fds[0], "listener_user");
  DrainHandshakeCaptureKey(listener_sp.fds[0], nullptr, nullptr);

  // Subscribe and return to IDLE.
  SendSimpleQuery(listener_sp.fds[0], "LISTEN orders");
  char txn_status = '\0';
  DrainQueryCheckingNoError(listener_sp.fds[0], &txn_status);
  EXPECT_EQ(txn_status, 'I');

  // Give the listener coroutine a brief moment to enter `WaitReadable()`, then
  // publish from an independent session WITHOUT sending any client traffic on
  // `listener_sp`.
  auto publisher = db->CreateSession(
      SessionInitInfo{/*conn_id=*/9102, /*secret_key=*/0, "pub", "rocksql",
                      "pub_app", "127.0.0.1", "UTC"});
  ASSERT_TRUE(publisher->Execute("NOTIFY orders, 'order-42'").ok());

  ASSERT_TRUE(WaitReadableWithinMs(listener_sp.fds[0], /*timeout_ms=*/2000))
      << "idle listener did not receive async NotificationResponse ('A') frame";

  WirePacket pkt;
  ASSERT_TRUE(TryReadBackendPacket(listener_sp.fds[0], &pkt));
  EXPECT_EQ(pkt.type, 'A');
  const DecodedNotificationFrame notif = DecodeNotificationBody(pkt.body);
  EXPECT_EQ(notif.sender_pid, 9102u);
  EXPECT_EQ(notif.channel, "orders");
  EXPECT_EQ(notif.payload, "order-42");

  // Confirm connection remains fully healthy after async push.
  SendSimpleQuery(listener_sp.fds[0], "SELECT 7");
  DrainQueryCheckingNoError(listener_sp.fds[0], &txn_status);
  EXPECT_EQ(txn_status, 'I');

  SendTerminate(listener_sp.fds[0]);
  listener_srv.join();
}

TEST(AsioServerTest,
     ListenNotifyInTransactionDefersUntilCommitBeforeReadyForQuery) {
  ScopedTempDir tmp("listen_notify_in_txn_defer");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard listener_sp;
  std::thread listener_srv([&]() {
    server.ServeClientFdForTest(listener_sp.fds[1], /*backend_pid=*/9201);
  });

  SendStartupV3(listener_sp.fds[0], "listener_user");
  DrainHandshakeCaptureKey(listener_sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(listener_sp.fds[0], "LISTEN events");
  char txn_status = '\0';
  DrainQueryCheckingNoError(listener_sp.fds[0], &txn_status);
  EXPECT_EQ(txn_status, 'I');

  // Enter an explicit transaction.
  SendSimpleQuery(listener_sp.fds[0], "BEGIN");
  DrainQueryCheckingNoError(listener_sp.fds[0], &txn_status);
  EXPECT_EQ(txn_status, 'T');

  // Publish while listener is in-transaction: NO `'A'` frame may arrive yet.
  auto publisher = db->CreateSession(
      SessionInitInfo{/*conn_id=*/9202, /*secret_key=*/0, "pub", "rocksql",
                      "pub_app", "127.0.0.1", "UTC"});
  ASSERT_TRUE(publisher->Execute("NOTIFY events, 'while-in-txn'").ok());
  EXPECT_FALSE(WaitReadableWithinMs(listener_sp.fds[0], /*timeout_ms=*/60))
      << "server must NOT emit 'A' frames while listener is in-transaction";

  // Commit must emit 'C' (COMMIT), then 'A' (NotificationResponse), then
  // 'Z' ('I') in strict PostgreSQL wire order.
  SendSimpleQuery(listener_sp.fds[0], "COMMIT");
  std::vector<char> frame_types;
  DecodedNotificationFrame received;
  char commit_ready_status = '\0';
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(listener_sp.fds[0], &pkt));
    frame_types.push_back(pkt.type);
    if (pkt.type == 'A') {
      received = DecodeNotificationBody(pkt.body);
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      commit_ready_status = static_cast<char>(pkt.body[0]);
      break;
    }
  }

  ASSERT_EQ(frame_types, (std::vector<char>{'C', 'A', 'Z'}));
  EXPECT_EQ(commit_ready_status, 'I');
  EXPECT_EQ(received.sender_pid, 9202u);
  EXPECT_EQ(received.channel, "events");
  EXPECT_EQ(received.payload, "while-in-txn");

  SendTerminate(listener_sp.fds[0]);
  listener_srv.join();
}

TEST(AsioServerTest, ListenNotifyConcurrentOversizedQueryNoWireDesync) {
  ScopedTempDir tmp("listen_notify_oversized_concurrent");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  SocketPairGuard listener_sp;
  std::thread listener_srv([&]() {
    server.ServeClientFdForTest(listener_sp.fds[1], /*backend_pid=*/9301);
  });

  SendStartupV3(listener_sp.fds[0], "oversized_user");
  DrainHandshakeCaptureKey(listener_sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(listener_sp.fds[0], "LISTEN burst");
  char txn_status = '\0';
  DrainQueryCheckingNoError(listener_sp.fds[0], &txn_status);
  EXPECT_EQ(txn_status, 'I');

  // Fire continuous notifications from a background publisher thread while the
  // listener sends oversized `> 12 KiB` Simple Queries (exceeding `8 KiB`
  // `BufferedAsyncStream::kReadBufferBytes`) to prove `WaitReadable()` wakeups
  // NEVER cancel `ReadMessage()` mid-frame.
  constexpr int kTotalNotifs = 60;
  std::atomic<bool> start_burst{false};
  std::thread pub_thread([&]() {
    auto pub = db->CreateSession(
        SessionInitInfo{/*conn_id=*/9302, /*secret_key=*/0, "pub", "rocksql",
                        "burst_pub", "127.0.0.1", "UTC"});
    while (!start_burst.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (int i = 0; i < kTotalNotifs; ++i) {
      const auto res =
          pub->Execute("NOTIFY burst, 'msg-" + std::to_string(i) + "'");
      EXPECT_TRUE(res.ok()) << res.status().message();
      if (i % 5 == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
  });

  const std::string big_literal(12000, 'X');
  const std::string oversized_sql = "SELECT '" + big_literal + "'";

  start_burst.store(true, std::memory_order_release);

  int notifs_seen = 0;
  for (int q = 0; q < 6; ++q) {
    SendSimpleQuery(listener_sp.fds[0], oversized_sql);
    std::string returned_val;
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(listener_sp.fds[0], &pkt));
      if (pkt.type == 'A') {
        const DecodedNotificationFrame nf = DecodeNotificationBody(pkt.body);
        EXPECT_EQ(nf.sender_pid, 9302u);
        EXPECT_EQ(nf.channel, "burst");
        ++notifs_seen;
      } else if (pkt.type == 'D') {
        auto vals = DecodeDataRowValues(pkt.body);
        ASSERT_EQ(vals.size(), 1u);
        ASSERT_TRUE(vals[0].has_value());
        returned_val = *vals[0];
      } else if (pkt.type == 'E') {
        auto fields = DecodeErrorFields(pkt.body);
        FAIL() << "unexpected wire error during oversized query #" << q << ": ["
               << fields['C'] << "] " << fields['M'];
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
        break;
      }
    }
    EXPECT_EQ(returned_val, big_literal);
  }

  pub_thread.join();

  // Drain any remaining asynchronous `'A'` frames pushed after the last query.
  while (notifs_seen < kTotalNotifs &&
         WaitReadableWithinMs(listener_sp.fds[0], /*timeout_ms=*/2000)) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(listener_sp.fds[0], &pkt));
    ASSERT_EQ(pkt.type, 'A');
    const DecodedNotificationFrame nf = DecodeNotificationBody(pkt.body);
    EXPECT_EQ(nf.sender_pid, 9302u);
    EXPECT_EQ(nf.channel, "burst");
    ++notifs_seen;
  }
  EXPECT_EQ(notifs_seen, kTotalNotifs);

  SendTerminate(listener_sp.fds[0]);
  listener_srv.join();
}

TEST(AsioServerTest, ListenNotifyConcurrentPublishDuringDisconnectDoesNotUaf) {
  ScopedTempDir tmp("listen_notify_disconnect_gate");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/16);

  // Continuous embedded publisher hammering `NOTIFY churn` while wire
  // listeners connect, subscribe, and abruptly disconnect across destroyed
  // per-connection `io_context` instances (`ServeClientFdForTest`), exercising
  // `NotifyWakeupGate` teardown safety.
  std::atomic<bool> stop_pub{false};
  std::thread pub_thread([&]() {
    auto pub = db->CreateSession(
        SessionInitInfo{/*conn_id=*/9400, /*secret_key=*/0, "pub", "rocksql",
                        "churn_pub", "127.0.0.1", "UTC"});
    int seq = 0;
    while (!stop_pub.load(std::memory_order_acquire)) {
      (void)pub->Execute("NOTIFY churn, 'p" + std::to_string(++seq) + "'");
    }
  });

  for (int i = 0; i < 16; ++i) {
    SocketPairGuard sp;
    const uint32_t pid = static_cast<uint32_t>(9401 + i);
    std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], pid); });

    SendStartupV3(sp.fds[0], "churn_listener");
    DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);
    SendSimpleQuery(sp.fds[0], "LISTEN churn");

    // Drain until `ReadyForQuery` (tolerating any interleaved `'A'` frames).
    while (true) {
      WirePacket pkt;
      ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
      if (pkt.type == 'Z') {
        break;
      }
    }

    // Half of the iterations exercise `UNLISTEN churn` under sustained
    // publisher flood (proving inbound client traffic is never starved by `'A'`
    // pushes); the other half abruptly disconnect with `Terminate` + socket
    // close while `pub_thread` is actively invoking `wakeup_cb`.
    if (i % 2 == 0) {
      SendSimpleQuery(sp.fds[0], "UNLISTEN churn");
      while (true) {
        WirePacket pkt;
        ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
        if (pkt.type == 'Z') {
          break;
        }
      }
      SendTerminate(sp.fds[0]);
    } else {
      SendTerminate(sp.fds[0]);
      ::close(sp.fds[0]);
      sp.fds[0] = -1;
    }
    srv.join();
  }

  stop_pub.store(true, std::memory_order_release);
  pub_thread.join();

  const NotifyStatsSnapshot stats = db->GetNotifyStats();
  EXPECT_EQ(stats.active_channels, 0u);
  EXPECT_EQ(stats.active_listeners, 0u);
  EXPECT_EQ(stats.pending_notifications, 0u);
  EXPECT_EQ(stats.pending_bytes, 0u);
}

void SendCopyDataFrame(int fd, std::string_view payload) {
  const char tag = 'd';
  const uint32_t net_len = htonl(static_cast<uint32_t>(4u + payload.size()));
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
  if (!payload.empty()) {
    WriteAll(fd, payload.data(), payload.size());
  }
}

void SendCopyDoneFrame(int fd) {
  const char tag = 'c';
  const uint32_t net_len = htonl(4u);
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
}

void SendCopyFailFrame(int fd, std::string_view reason) {
  const char tag = 'f';
  const uint32_t net_len =
      htonl(static_cast<uint32_t>(4u + reason.size() + 1u));
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
  if (!reason.empty()) {
    WriteAll(fd, reason.data(), reason.size());
  }
  const char nul = '\0';
  WriteAll(fd, &nul, 1);
}

void SendFlushFrame(int fd) {
  const char tag = 'H';
  const uint32_t net_len = htonl(4u);
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
}

TEST(AsioServerTest,
     CopyWireTextCsvJsonlAndBinaryXlsxRoundTripWithOversizedFrames) {
  ScopedTempDir tmp("copy_wire_roundtrip");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/8);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9501); });

  SendStartupV3(sp.fds[0], "copy_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0],
                  "CREATE TABLE items (id INT4 PRIMARY KEY, name TEXT);");
  char status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &status);
  ASSERT_EQ(status, 'I');

  // 1. COPY IN CSV with an oversized (> 16 KiB) single CopyData frame to
  //    exercise `ReadOversizedMessageBody('d')`.
  SendSimpleQuery(sp.fds[0],
                  "COPY items FROM STDIN WITH (FORMAT csv, HEADER true);");
  WirePacket pkt;
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'G');
  ASSERT_EQ(pkt.body.size(), 1u + 2u + 2u * 2u);
  EXPECT_EQ(pkt.body[0], 0u);  // overall text format
  EXPECT_EQ(pkt.body[2], 2u);  // 2 columns

  std::string big_csv = "id,name\n";
  for (int i = 1; i <= 400; ++i) {
    big_csv += std::to_string(i) + ",item_" + std::string(40, 'x') + "_" +
               std::to_string(i) + "\n";
  }
  ASSERT_GT(big_csv.size(), 16384u);
  SendCopyDataFrame(sp.fds[0], big_csv);
  SendCopyDoneFrame(sp.fds[0]);

  std::string cmd_tag;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'C') {
      cmd_tag.assign(reinterpret_cast<const char*>(pkt.body.data()),
                     pkt.body.size() - 1u);
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    } else {
      ADD_FAILURE() << "Unexpected packet type: " << pkt.type;
    }
  }
  EXPECT_EQ(cmd_tag, "COPY 400");
  EXPECT_EQ(status, 'I');

  // 2. COPY OUT binary XLSX (`overall_format = 1` + all per-col codes = 1).
  SendSimpleQuery(
      sp.fds[0],
      "COPY (SELECT id, name FROM items WHERE id <= 5 ORDER BY id) TO STDOUT "
      "WITH (FORMAT xlsx, SHEET 'Top5');");
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'H');
  ASSERT_EQ(pkt.body.size(), 1u + 2u + 2u * 2u);
  EXPECT_EQ(pkt.body[0], 1u);  // binary wire format
  EXPECT_EQ(pkt.body[4], 1u);  // col 0 binary
  EXPECT_EQ(pkt.body[6], 1u);  // col 1 binary

  std::string xlsx_bytes;
  bool saw_copy_done = false;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'd') {
      xlsx_bytes.append(reinterpret_cast<const char*>(pkt.body.data()),
                        pkt.body.size());
    } else if (pkt.type == 'c') {
      saw_copy_done = true;
    } else if (pkt.type == 'C') {
      cmd_tag.assign(reinterpret_cast<const char*>(pkt.body.data()),
                     pkt.body.size() - 1u);
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_TRUE(saw_copy_done);
  EXPECT_EQ(cmd_tag, "COPY 5");
  EXPECT_EQ(status, 'I');
  ASSERT_GE(xlsx_bytes.size(), 4u);
  EXPECT_EQ(xlsx_bytes.substr(0, 2), "PK");  // valid ZIP/XLSX magic

  // 3. Re-import the exact binary XLSX bytes into a second table via STDIN.
  SendSimpleQuery(sp.fds[0],
                  "CREATE TABLE items2 (id INT4 PRIMARY KEY, name TEXT);");
  DrainQueryCheckingNoError(sp.fds[0], &status);

  SendSimpleQuery(sp.fds[0],
                  "COPY items2 FROM STDIN WITH (FORMAT xlsx, SHEET 'Top5');");
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'G');
  EXPECT_EQ(pkt.body[0], 1u);
  SendCopyDataFrame(sp.fds[0], xlsx_bytes);
  SendCopyDoneFrame(sp.fds[0]);
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'C') {
      cmd_tag.assign(reinterpret_cast<const char*>(pkt.body.data()),
                     pkt.body.size() - 1u);
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_EQ(cmd_tag, "COPY 5");
  EXPECT_EQ(status, 'I');

  SendTerminate(sp.fds[0]);
  srv.join();

  auto check = db->CreateSession()->Execute("SELECT count(*) FROM items2;");
  ASSERT_TRUE(check.ok());
  EXPECT_EQ(check.value().back().rows[0][0].GetInt8(), 5);
}

TEST(AsioServerTest, CopyWireInErrorDrainsRemainingDataAndCopyFailRollbacks) {
  ScopedTempDir tmp("copy_wire_error_drain");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/8);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9502); });

  SendStartupV3(sp.fds[0], "copy_err_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0], "CREATE TABLE t (id INT4 PRIMARY KEY, v INT4);");
  char status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &status);

  // 1. Mid-stream parse error in chunk 1; client still sends chunk 2 + CopyDone
  //    before reading the error. Server must drain chunk 2 without desync.
  SendSimpleQuery(sp.fds[0], "COPY t FROM STDIN WITH (FORMAT csv);");
  WirePacket pkt;
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'G');

  SendCopyDataFrame(sp.fds[0], "1,not_an_int\n");
  SendCopyDataFrame(sp.fds[0], "2,200\n3,300\n");
  SendCopyDoneFrame(sp.fds[0]);

  std::string sqlstate;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      sqlstate = fields['C'];
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_EQ(sqlstate, "22P02");
  EXPECT_EQ(status, 'I');

  // Connection remains cleanly synchronized for follow-up queries.
  SendSimpleQuery(sp.fds[0], "SELECT count(*) FROM t;");
  DrainQueryCheckingNoError(sp.fds[0], &status);
  EXPECT_EQ(status, 'I');

  // 2. Client `CopyFail` ('f') inside explicit `BEGIN` aborts the COPY and
  //    transitions the transaction to `FAILED_TXN` ('E').
  SendSimpleQuery(sp.fds[0], "BEGIN;");
  DrainQueryCheckingNoError(sp.fds[0], &status);
  ASSERT_EQ(status, 'T');

  SendSimpleQuery(sp.fds[0], "COPY t FROM STDIN WITH (FORMAT csv);");
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'G');
  SendCopyDataFrame(sp.fds[0], "1,10\n");
  SendCopyFailFrame(sp.fds[0], "client canceled upload");

  sqlstate.clear();
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      sqlstate = fields['C'];
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_EQ(sqlstate, "57014");
  EXPECT_EQ(status, 'E');

  SendSimpleQuery(sp.fds[0], "ROLLBACK;");
  DrainQueryCheckingNoError(sp.fds[0], &status);
  EXPECT_EQ(status, 'I');

  SendTerminate(sp.fds[0]);
  srv.join();

  auto check = db->CreateSession()->Execute("SELECT count(*) FROM t;");
  ASSERT_TRUE(check.ok());
  EXPECT_EQ(check.value().back().rows[0][0].GetInt8(), 0);
}

TEST(AsioServerTest,
     CopyWireOutStreamingMidStreamErrorAndMultiStmtSimpleQuery) {
  ScopedTempDir tmp("copy_wire_multistmt");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/8);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9503); });

  SendStartupV3(sp.fds[0], "copy_multi_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0], "CREATE TABLE m (id INT4 PRIMARY KEY);");
  char status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &status);

  // 1. Multi-statement Simple Query script with COPY IN in the middle must NOT
  //    emit an intermediate `ReadyForQuery` ('Z') before trailing statements!
  SendSimpleQuery(
      sp.fds[0],
      "BEGIN; COPY m FROM STDIN WITH (FORMAT csv); SELECT count(*) FROM m; "
      "COMMIT;");
  WirePacket pkt;
  std::vector<std::string> tags;
  int ready_count = 0;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'G') {
      SendCopyDataFrame(sp.fds[0], "1\n2\n3\n");
      SendCopyDoneFrame(sp.fds[0]);
    } else if (pkt.type == 'C') {
      tags.emplace_back(reinterpret_cast<const char*>(pkt.body.data()),
                        pkt.body.size() - 1u);
    } else if (pkt.type == 'Z') {
      ++ready_count;
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_EQ(ready_count, 1);
  EXPECT_EQ(status, 'I');
  ASSERT_EQ(tags.size(), 4u);
  EXPECT_EQ(tags[0], "BEGIN");
  EXPECT_EQ(tags[1], "COPY 3");
  EXPECT_EQ(tags[2], "SELECT 1");
  EXPECT_EQ(tags[3], "COMMIT");

  // 2. Mid-stream COPY OUT runtime error (`1 / 0` on row 2): emits `'H'`,
  //    then `'E'` (`22012`) WITHOUT `'c'`, followed by `'Z'`.
  SendSimpleQuery(
      sp.fds[0],
      "COPY (SELECT id, 1 / (id - 2) FROM m ORDER BY id) TO STDOUT;");
  bool saw_h = false;
  bool saw_c = false;
  std::string err_code;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'H') {
      saw_h = true;
    } else if (pkt.type == 'c') {
      saw_c = true;
    } else if (pkt.type == 'E') {
      err_code = DecodeErrorFields(pkt.body)['C'];
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_TRUE(saw_h);
  EXPECT_FALSE(saw_c);
  EXPECT_EQ(err_code, "22012");
  EXPECT_EQ(status, 'I');

  SendTerminate(sp.fds[0]);
  srv.join();
}

TEST(AsioServerTest, CopyWireExtendedQueryWithPipelinedFlushAndSync) {
  ScopedTempDir tmp("copy_wire_extended");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/8);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9504); });

  SendStartupV3(sp.fds[0], "copy_ext_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0],
                  "CREATE TABLE ext_t (id INT4 PRIMARY KEY, v TEXT);");
  char status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &status);

  // 1. Extended Query COPY IN: `Parse + Bind + Execute + Flush`, then
  //    `CopyData + CopyDone + Sync`.
  SendParseFrame(sp.fds[0], "", "COPY ext_t FROM STDIN WITH (FORMAT jsonl)",
                 {});
  SendBindFrame(sp.fds[0], "", "", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFlushFrame(sp.fds[0]);

  WirePacket pkt;
  bool saw_1 = false;
  bool saw_2 = false;
  bool saw_g = false;
  while (!saw_g) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == '1') {
      saw_1 = true;
    } else if (pkt.type == '2') {
      saw_2 = true;
    } else if (pkt.type == 'G') {
      saw_g = true;
    } else {
      ADD_FAILURE() << "Unexpected frame before 'G': " << pkt.type;
      break;
    }
  }
  EXPECT_TRUE(saw_1);
  EXPECT_TRUE(saw_2);
  EXPECT_TRUE(saw_g);

  SendCopyDataFrame(sp.fds[0],
                    "{\"id\":1,\"v\":\"a\"}\n{\"id\":2,\"v\":\"b\"}\n");
  SendCopyDoneFrame(sp.fds[0]);
  SendSyncFrame(sp.fds[0]);

  std::string cmd_tag;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'C') {
      cmd_tag.assign(reinterpret_cast<const char*>(pkt.body.data()),
                     pkt.body.size() - 1u);
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_EQ(cmd_tag, "COPY 2");
  EXPECT_EQ(status, 'I');

  // 2. Extended Query COPY OUT: pipelined `Parse + Bind + Execute + Sync`
  //    (verifies `Handle(BindMsg)` skips `ExecuteFusedBindExecuteSync`!).
  SendParseFrame(sp.fds[0], "s_out",
                 "COPY (SELECT id, v FROM ext_t ORDER BY id) TO STDOUT WITH "
                 "(FORMAT csv)",
                 {});
  SendBindFrame(sp.fds[0], "p_out", "s_out", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "p_out", 0);
  SendSyncFrame(sp.fds[0]);

  bool saw_h = false;
  bool saw_c = false;
  std::string out_csv;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'H') {
      saw_h = true;
    } else if (pkt.type == 'd') {
      out_csv.append(reinterpret_cast<const char*>(pkt.body.data()),
                     pkt.body.size());
    } else if (pkt.type == 'c') {
      saw_c = true;
    } else if (pkt.type == 'C') {
      cmd_tag.assign(reinterpret_cast<const char*>(pkt.body.data()),
                     pkt.body.size() - 1u);
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_TRUE(saw_h);
  EXPECT_TRUE(saw_c);
  EXPECT_EQ(out_csv, "1,a\n2,b\n");
  EXPECT_EQ(cmd_tag, "COPY 2");
  EXPECT_EQ(status, 'I');

  SendTerminate(sp.fds[0]);
  srv.join();
}

TEST(AsioServerTest,
     CopyWireEdgeCasesSyncInCopyStrayFramesExtendedErrorAndWideRowSplit) {
  ScopedTempDir tmp("copy_wire_edges");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
                  /*max_connections=*/8);

  SocketPairGuard sp;
  std::thread srv([&]() { server.ServeClientFdForTest(sp.fds[1], 9505); });

  SendStartupV3(sp.fds[0], "copy_edge_user");
  DrainHandshakeCaptureKey(sp.fds[0], nullptr, nullptr);

  SendSimpleQuery(sp.fds[0],
                  "CREATE TABLE wide_t (id INT4 PRIMARY KEY, body TEXT);");
  char status = '\0';
  DrainQueryCheckingNoError(sp.fds[0], &status);

  // 1. Stray CopyData ('d') outside COPY mode returns 08P01 + ReadyForQuery.
  SendCopyDataFrame(sp.fds[0], "stray");
  WirePacket pkt;
  std::string err_code;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'E') {
      err_code = DecodeErrorFields(pkt.body)['C'];
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_EQ(err_code, "08P01");
  EXPECT_EQ(status, 'I');

  // 2. `SyncMsg` ('S') arriving inside COPY IN is ignored cleanly per PG
  //    `copyfromparse.c`, and wide row (> 64 KiB) imports & exports in
  //    bounded `<= 64 KiB` `CopyData` ('d') frames.
  SendSimpleQuery(sp.fds[0], "COPY wide_t FROM STDIN WITH (FORMAT csv);");
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'G');
  const std::string huge_body(150000u, 'W');
  SendSyncFrame(sp.fds[0]);
  SendCopyDataFrame(sp.fds[0], "1," + huge_body + "\n");
  SendCopyDoneFrame(sp.fds[0]);
  DrainQueryCheckingNoError(sp.fds[0], &status);
  EXPECT_EQ(status, 'I');

  // Export wide row and verify EVERY `'d'` frame is `<= 65536` bytes.
  SendSimpleQuery(sp.fds[0], "COPY wide_t TO STDOUT WITH (FORMAT csv);");
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'H');
  size_t copy_data_frames = 0;
  size_t total_out_bytes = 0;
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'd') {
      ++copy_data_frames;
      EXPECT_LE(pkt.body.size(), 65536u);
      total_out_bytes += pkt.body.size();
    } else if (pkt.type == 'Z') {
      status = static_cast<char>(pkt.body[0]);
      break;
    }
  }
  EXPECT_GE(copy_data_frames, 3u);
  EXPECT_EQ(total_out_bytes, huge_body.size() + 3u);
  EXPECT_EQ(status, 'I');

  // 3. Extended Query COPY IN error emits `ErrorResponse` WITHOUT `'Z'`,
  //    and subsequent `Sync` emits `'Z'`.
  SendParseFrame(sp.fds[0], "s_bad", "COPY wide_t FROM STDIN WITH (FORMAT csv)",
                 {});
  SendBindFrame(sp.fds[0], "p_bad", "s_bad", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "p_bad", 0);
  SendFlushFrame(sp.fds[0]);
  while (true) {
    ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
    if (pkt.type == 'G') {
      break;
    }
  }
  SendCopyDataFrame(sp.fds[0], "not_an_int,abc\n");
  SendCopyDoneFrame(sp.fds[0]);
  SendFlushFrame(sp.fds[0]);
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'E');
  EXPECT_EQ(DecodeErrorFields(pkt.body)['C'], "22P02");

  // Only AFTER sending `Sync` does `ReadyForQuery` arrive!
  SendSyncFrame(sp.fds[0]);
  ASSERT_TRUE(TryReadBackendPacket(sp.fds[0], &pkt));
  ASSERT_EQ(pkt.type, 'Z');
  EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');

  SendTerminate(sp.fds[0]);
  srv.join();
}

}  // namespace
}  // namespace rocksql
