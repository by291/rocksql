// =============================================================================
// tests/unit/asio_server_wire_protocol_test.cpp — Wire Protocol Streaming Tests
// =============================================================================
//
// Exercises:
//   - `BufferedAsyncStream` fused `Bind + [Describe('P')] + Execute(0) + Sync`
//     single-hop / single-write execution, error handling, fragmented reads,
//     and streaming fallback.
//   - Native transactional `LISTEN` / `NOTIFY` async push without client
//     traffic, oversized query interleaving, and disconnect races.
//   - `COPY` wire protocol (text/CSV/JSONL/binary XLSX round-trips, error
//     draining, `CopyFail` rollback, and extended query pipelined Flush/Sync).
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "server/database.hpp"
#include "server/wire/pg_server.hpp"
#include "server/wire/pg_wire_async.hpp"
#include "tests/unit/asio_server_test_helpers.hpp"

namespace rocksql {
namespace {

using namespace asio_test;

// -----------------------------------------------------------------------------
// BufferedAsyncStream & Fused Bind + [Describe('P')] + Execute(0) + Sync Tests
// -----------------------------------------------------------------------------

TEST(AsioServerTest, BufferedWireFusesBindExecuteSyncIntoOneHopAndOneWrite) {
  ScopedTempDir tmp("buffered_wire_fusion_1hop");
  DbConfig cfg;
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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

// -----------------------------------------------------------------------------
// Native Transactional LISTEN / NOTIFY Wire Push Tests
// -----------------------------------------------------------------------------

TEST(AsioServerTest, ListenNotifyIdleAsyncPushWithoutClientTraffic) {
  ScopedTempDir tmp("listen_notify_idle_push");
  DbConfig cfg;
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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

// -----------------------------------------------------------------------------
// COPY Wire Protocol Tests
// -----------------------------------------------------------------------------

TEST(AsioServerTest,
     CopyWireTextCsvJsonlAndBinaryXlsxRoundTripWithOversizedFrames) {
  ScopedTempDir tmp("copy_wire_roundtrip");
  DbConfig cfg;
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
  cfg.data_dir = tmp.dir.string();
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
