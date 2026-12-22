// =============================================================================
// tests/unit/asio_server_reactor_uds_test.cpp — Reactor, Timer & UDS Tests
// =============================================================================
//
// Exercises:
//   - Lazy idle-in-transaction timer shrink re-arm and sliding deadline.
//   - `InflightWireTaskTracker` concurrent stress synchronization.
//   - Multi-reactor `PgServer` (`--io-threads`) resolution, concurrent TCP
//     query stats, and stop-race churn.
//   - Unix domain socket query execution, cleanup, stale/live/non-socket
//     safety, and `sun_path` overflow rollback.
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/scope_exit.hpp"
#include "server/database.hpp"
#include "server/wire/pg_connection.hpp"
#include "server/wire/pg_server.hpp"
#include "tests/unit/asio_server_test_helpers.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;
using namespace asio_test;

// -----------------------------------------------------------------------------
// Lazy Idle Timer & Inflight Wire Task Tracker Tests
// -----------------------------------------------------------------------------

TEST(AsioServerTest, PgServerLazyIdleTimerShrinkAndSlide) {
  ScopedTempDir tmp("lazy_idle_timer_shrink_and_slide");
  DbConfig cfg;
  cfg.data_dir = tmp.dir.string();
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

TEST(AsioServerTest, PgServerIoThreadsResolution) {
  ScopedTempDir tmp("io_threads_resolution");
  DbConfig cfg;
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  const fs::path long_dir = tmp.dir.path() / std::string(110, 'u');
  ASSERT_TRUE(fs::create_directories(long_dir));
  ASSERT_GT(long_dir.string().size(), 110u);

  DbConfig cfg;
  cfg.data_dir = tmp.dir.string();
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

}  // namespace
}  // namespace rocksql
