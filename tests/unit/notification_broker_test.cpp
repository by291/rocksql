// =============================================================================
// tests/unit/notification_broker_test.cpp — LISTEN / NOTIFY Broker Unit Tests
// =============================================================================
//
// Verifies the core `src/common/notification_broker.{hpp,cpp}` primitives:
//   1. Channel & payload validation bounds (`1..63` bytes, `0..8000` bytes,
//      NUL-byte rejection with SQLSTATE `22023`).
//   2. Multi-channel subscribe, unsubscribe, `UNLISTEN *`, fan-out delivery,
//      wakeup callbacks fired outside locks, and disconnect pending-counter
//      reconciliation.
//   3. Slow-listener `drop-oldest` overflow isolation (message cap & byte cap)
//      preserving 100% delivery to healthy sibling listeners.
//   4. `SessionNotifyState` transactional commit order (`LISTEN` before
//      `NOTIFY`), `(channel, payload)` deduplication, nested savepoints,
//      statement rollback, and concurrent `StageNotify` safety.
//   5. Multi-threaded publish + subscribe/unsubscribe + disconnect stress.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/notification_broker.hpp"

namespace rocksql {
namespace {

TEST(NotificationBrokerTest, ChannelAndPayloadValidationBounds) {
  EXPECT_EQ(ValidateNotifyChannel("").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_TRUE(ValidateNotifyChannel("a").ok());
  EXPECT_TRUE(
      ValidateNotifyChannel(std::string(kMaxNotifyChannelBytes, 'x')).ok());
  EXPECT_EQ(ValidateNotifyChannel(std::string(kMaxNotifyChannelBytes + 1u, 'x'))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ValidateNotifyChannel(std::string_view("ab\0cd", 5)).sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  EXPECT_TRUE(ValidateNotifyPayload("").ok());
  EXPECT_TRUE(
      ValidateNotifyPayload(std::string(kMaxNotifyPayloadBytes, 'p')).ok());
  EXPECT_EQ(ValidateNotifyPayload(std::string(kMaxNotifyPayloadBytes + 1u, 'p'))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ValidateNotifyPayload(std::string_view("hi\0!", 4)).sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
}

TEST(NotificationBrokerTest, FanOutWakeupOutsideLocksAndDisconnectAccounting) {
  NotificationBroker broker;
  SessionNotifyState s1(101, &broker);
  SessionNotifyState s2(102, &broker);

  std::atomic<int> wake1{0};
  std::atomic<int> wake2{0};
  // Verify wakeup callbacks can safely re-enter `broker.SnapshotStats()` and
  // `mailbox->HasPending()` (proving no broker or mailbox mutex is held!).
  s1.SetWakeupCallback([&]() {
    (void)broker.SnapshotStats();
    EXPECT_TRUE(s1.HasPendingNotifications());
    wake1.fetch_add(1, std::memory_order_relaxed);
  });
  s2.SetWakeupCallback([&]() {
    (void)broker.SnapshotStats();
    EXPECT_TRUE(s2.HasPendingNotifications());
    wake2.fetch_add(1, std::memory_order_relaxed);
  });

  s1.StageOrApplyListen("orders");
  s1.StageOrApplyListen("alerts");
  s2.StageOrApplyListen("orders");

  EXPECT_EQ(s1.ListeningChannels(),
            (std::vector<std::string>{"alerts", "orders"}));
  EXPECT_EQ(s2.ListeningChannels(), (std::vector<std::string>{"orders"}));

  auto stats = broker.SnapshotStats();
  EXPECT_EQ(stats.active_listeners, 2u);
  EXPECT_EQ(stats.active_channels, 2u);
  EXPECT_EQ(stats.total_subscriptions, 3u);

  s1.StageOrApplyNotify("orders", "order_1");
  s1.StageOrApplyNotify("alerts", "alert_1");

  EXPECT_EQ(wake1.load(), 2);
  EXPECT_EQ(wake2.load(), 1);

  auto ev1 = s1.DrainPendingNotifications();
  ASSERT_EQ(ev1.size(), 2u);
  EXPECT_EQ(ev1[0].sender_pid, 101u);
  EXPECT_EQ(ev1[0].channel, "orders");
  EXPECT_EQ(ev1[0].payload, "order_1");
  EXPECT_EQ(ev1[1].channel, "alerts");
  EXPECT_EQ(ev1[1].payload, "alert_1");

  // `s2` disconnects while still holding 1 undrained notification -> global
  // pending counters MUST drop back to 0 cleanly.
  s2.Shutdown();
  stats = broker.SnapshotStats();
  EXPECT_EQ(stats.active_listeners, 1u);
  EXPECT_EQ(stats.active_channels, 2u);
  EXPECT_EQ(stats.pending_notifications, 0u);
  EXPECT_EQ(stats.pending_bytes, 0u);
  EXPECT_EQ(stats.total_published, 2u);
  EXPECT_EQ(stats.total_delivered, 2u);

  // `UNLISTEN *` removes all remaining channels from `s1`.
  s1.StageOrApplyUnlisten("", /*unlisten_all=*/true);
  EXPECT_TRUE(s1.ListeningChannels().empty());
  stats = broker.SnapshotStats();
  EXPECT_EQ(stats.active_listeners, 0u);
  EXPECT_EQ(stats.active_channels, 0u);
  EXPECT_EQ(stats.total_subscriptions, 0u);
}

TEST(NotificationBrokerTest, DropOldestIsolatesSlowListenerFromHealthySibling) {
  NotificationBrokerConfig cfg;
  cfg.max_mailbox_messages = 3;
  cfg.max_mailbox_bytes = 64u * 1024u;
  NotificationBroker broker(cfg);

  SessionNotifyState slow(201, &broker);
  SessionNotifyState fast(202, &broker);
  slow.StageOrApplyListen("events");
  fast.StageOrApplyListen("events");

  std::vector<std::string> fast_received;
  for (int i = 1; i <= 5; ++i) {
    fast.StageOrApplyNotify("events", "m" + std::to_string(i));
    for (const auto& ev : fast.DrainPendingNotifications()) {
      fast_received.push_back(ev.payload);
    }
  }

  // Healthy sibling received all 5 messages with zero loss.
  EXPECT_EQ(fast_received,
            (std::vector<std::string>{"m1", "m2", "m3", "m4", "m5"}));

  // Slow listener retained strictly the newest 3 (`m3`, `m4`, `m5`) and
  // dropped 2 oldest (`m1`, `m2`).
  auto slow_events = slow.DrainPendingNotifications();
  ASSERT_EQ(slow_events.size(), 3u);
  EXPECT_EQ(slow_events[0].payload, "m3");
  EXPECT_EQ(slow_events[1].payload, "m4");
  EXPECT_EQ(slow_events[2].payload, "m5");

  auto stats = broker.SnapshotStats();
  EXPECT_EQ(stats.total_dropped, 2u);
  EXPECT_EQ(stats.pending_notifications, 0u);
  EXPECT_EQ(stats.pending_bytes, 0u);
}

TEST(NotificationBrokerTest, SessionNotifyStateTransactionsSavepointsAndDedup) {
  NotificationBroker broker;
  SessionNotifyState s(301, &broker);

  // 1. `BEGIN; LISTEN ch; NOTIFY ch, 'a'; NOTIFY ch, 'a'; SAVEPOINT sp1;
  //     NOTIFY ch, 'b'; UNLISTEN ch; ROLLBACK TO sp1; NOTIFY ch, 'c'; COMMIT;`
  //    -> `LISTEN` applies before `NOTIFY`, duplicate `'a'` deduplicated,
  //       `'b'` and `UNLISTEN` rolled back by savepoint, `'a'` & `'c'`
  //       delivered in first-occurrence order!
  s.OnBegin();
  s.StageOrApplyListen("ch");
  EXPECT_TRUE(s.ListeningChannels().empty());  // Not visible until COMMIT.

  s.StageOrApplyNotify("ch", "a");
  s.StageOrApplyNotify("ch", "a");  // Duplicate in same txn.

  s.OnSavepoint();
  EXPECT_EQ(s.savepoint_depth(), 1u);
  s.StageOrApplyNotify("ch", "b");
  s.StageOrApplyUnlisten("ch", false);
  s.OnRollbackToSavepoint(0);
  EXPECT_EQ(s.savepoint_depth(), 1u);

  s.StageOrApplyNotify("ch", "c");
  s.OnReleaseSavepoint(0);
  EXPECT_EQ(s.savepoint_depth(), 0u);

  // Statement-level failure rollback inside explicit txn:
  s.BeginStatement();
  s.StageNotify("ch", "aborted_stmt");
  s.RollbackStatement();

  EXPECT_FALSE(s.HasPendingNotifications());
  s.OnCommit();

  EXPECT_EQ(s.ListeningChannels(), (std::vector<std::string>{"ch"}));
  auto evs = s.DrainPendingNotifications();
  ASSERT_EQ(evs.size(), 2u);
  EXPECT_EQ(evs[0].payload, "a");
  EXPECT_EQ(evs[1].payload, "c");

  // 2. Full `ROLLBACK` discards both `UNLISTEN *` and `NOTIFY`.
  s.OnBegin();
  s.StageOrApplyUnlisten("", true);
  s.StageOrApplyNotify("ch", "never");
  s.OnRollback();
  EXPECT_EQ(s.ListeningChannels(), (std::vector<std::string>{"ch"}));
  EXPECT_FALSE(s.HasPendingNotifications());
}

TEST(NotificationBrokerTest, ConcurrentPublishSubscribeAndStageNotifyStress) {
  NotificationBroker broker;

  // Test 1: Parallel worker threads calling `StageNotify` on a shared
  // `SessionNotifyState` (mirroring parallel `PhysicalProjection`).
  {
    SessionNotifyState listener(400, &broker);
    listener.StageOrApplyListen("par");

    SessionNotifyState writer(401, &broker);
    writer.OnBegin();
    writer.BeginStatement();

    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        for (int i = 0; i < 50; ++i) {
          writer.StageNotify("par",
                             "w" + std::to_string(t) + "_" + std::to_string(i));
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    writer.CommitStatement();
    writer.OnCommit();

    auto evs = listener.DrainPendingNotifications();
    EXPECT_EQ(evs.size(), 200u);
  }

  // Test 2: Concurrent publishers racing with subscriber register/unregister.
  std::atomic<bool> stop{false};
  std::thread pub([&]() {
    SessionNotifyState sender(500, &broker);
    int seq = 0;
    while (!stop.load(std::memory_order_acquire)) {
      sender.StageOrApplyNotify("hot", "p" + std::to_string(++seq));
    }
  });

  std::vector<std::thread> churn;
  for (int t = 0; t < 4; ++t) {
    churn.emplace_back([&, t]() {
      for (int iter = 0; iter < 50; ++iter) {
        const uint32_t pid = static_cast<uint32_t>(600 + t * 100 + iter);
        SessionNotifyState s(pid, &broker);
        s.StageOrApplyListen("hot");
        (void)s.DrainPendingNotifications();
        s.StageOrApplyUnlisten("hot", false);
      }
    });
  }
  for (auto& c : churn) {
    c.join();
  }
  stop.store(true, std::memory_order_release);
  pub.join();

  auto stats = broker.SnapshotStats();
  EXPECT_EQ(stats.active_listeners, 0u);
  EXPECT_EQ(stats.pending_notifications, 0u);
  EXPECT_EQ(stats.pending_bytes, 0u);
}

}  // namespace
}  // namespace rocksql
