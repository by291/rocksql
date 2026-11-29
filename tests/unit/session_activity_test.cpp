// =============================================================================
// tests/unit/session_activity_test.cpp — SessionActivity, Registry & SharedGate
// =============================================================================
//
// Verifies PostgreSQL timeout parsing/formatting, 2000-01-01 epoch timestamps,
// `SessionActivity` atomic cancel/timeout/terminate and zero-polling
// `SleepUntilInterruptible`, `SessionRegistry` dispatch outside internal locks,
// zero-polling interruptible `SharedGate` shared/exclusive waits, and
// `Catalog::TryAcquireSchema*Lock`.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/blocking_wait_scope.hpp"
#include "common/session_activity.hpp"
#include "common/shared_gate.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "planner/physical_plan.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"

namespace {

using namespace rocksql;

std::filesystem::path FreshTestDir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

// -----------------------------------------------------------------------------
// Timeout Parsing / Formatting & PostgreSQL Epoch Timestamp Tests
// -----------------------------------------------------------------------------

TEST(SessionActivityTest, ParsesAndFormatsPgTimeouts) {
  // Zero & bare integer milliseconds.
  EXPECT_EQ(ParsePgTimeoutMs("0").value(), 0ULL);
  EXPECT_EQ(ParsePgTimeoutMs(" 0 ").value(), 0ULL);
  EXPECT_EQ(ParsePgTimeoutMs("250").value(), 250ULL);
  EXPECT_EQ(ParsePgTimeoutMs("  1500  ").value(), 1500ULL);

  // Case-insensitive units and optional internal whitespace.
  EXPECT_EQ(ParsePgTimeoutMs("42ms").value(), 42ULL);
  EXPECT_EQ(ParsePgTimeoutMs("42 MS").value(), 42ULL);
  EXPECT_EQ(ParsePgTimeoutMs("5s").value(), 5'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs(" 5 S ").value(), 5'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs("2min").value(), 120'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs("2 MIN").value(), 120'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs("3h").value(), 10'800'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs("3 H").value(), 10'800'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs("1d").value(), 86'400'000ULL);
  EXPECT_EQ(ParsePgTimeoutMs("24 D").value(), 2'073'600'000ULL);

  // Exact upper bound (`INT32_MAX` ms).
  EXPECT_EQ(ParsePgTimeoutMs("2147483647").value(), kMaxPgTimeoutMs);
  EXPECT_EQ(ParsePgTimeoutMs("2147483647ms").value(), kMaxPgTimeoutMs);

  // Reject empty, negative, fractional, unknown unit, and overflow (`22023`).
  for (const char* bad : {"", "   ", "-1", "-5s", "+10ms", "1.5s", "abc",
                          "10us", "10m", "2147483648", "2147483648ms",
                          "2147484s", "25d", "99999999999999999999ms"}) {
    auto res = ParsePgTimeoutMs(bad);
    EXPECT_FALSE(res.ok()) << "Expected rejection for: " << bad;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << "Bad input: " << bad;
  }

  // Canonical formatting.
  EXPECT_EQ(FormatPgTimeoutMs(0), "0");
  EXPECT_EQ(FormatPgTimeoutMs(86'400'000ULL), "1d");
  EXPECT_EQ(FormatPgTimeoutMs(3'600'000ULL), "1h");
  EXPECT_EQ(FormatPgTimeoutMs(60'000ULL), "1min");
  EXPECT_EQ(FormatPgTimeoutMs(5'000ULL), "5s");
  EXPECT_EQ(FormatPgTimeoutMs(1'500ULL), "1500ms");
  EXPECT_EQ(FormatPgTimeoutMs(50ULL), "50ms");
}

TEST(SessionActivityTest, CurrentPgTimestampMatches2000Epoch) {
  const int64_t pg_usecs = CurrentPgTimestampUsecs();
  const int64_t sys_usecs =
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count();
  // Sanity: difference between `sys_usecs` and `pg_usecs` is ~30 years in us.
  const int64_t delta = sys_usecs - pg_usecs;
  EXPECT_GE(delta, kPgUnixEpochOffsetUsecs - 5'000'000LL);
  EXPECT_LE(delta, kPgUnixEpochOffsetUsecs + 5'000'000LL);
}

// -----------------------------------------------------------------------------
// SessionActivity Lifecycle & Zero-Polling Sleep Tests
// -----------------------------------------------------------------------------

TEST(SessionActivityTest, CancelTimeoutTerminateAndIdleCancelIgnored) {
  SessionActivity activity(42, 0x12345678u, "alice", "appdb", "psql",
                           "127.0.0.1");
  EXPECT_EQ(activity.pid(), 42u);
  EXPECT_EQ(activity.secret_key(), 0x12345678u);
  EXPECT_FALSE(activity.IsTerminated());
  EXPECT_TRUE(activity.CheckCancelled().ok());

  // Idle `RequestCancel()` MUST be ignored cleanly.
  activity.RequestCancel();
  EXPECT_TRUE(activity.CheckCancelled().ok());

  // Active statement cancel -> SQLSTATE 57014 (`QUERY_CANCELED`).
  activity.BeginStatementExecution(0);
  EXPECT_EQ(activity.StatementDeadlineNs(), 0);
  EXPECT_TRUE(activity.CheckCancelled().ok());
  activity.RequestCancel();
  Status cancel_st = activity.CheckCancelled();
  EXPECT_FALSE(cancel_st.ok());
  EXPECT_EQ(cancel_st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_NE(cancel_st.message().find("user request"), std::string::npos);

  activity.EndStatementExecution();
  EXPECT_TRUE(activity.CheckCancelled().ok());

  // Active statement timeout -> SQLSTATE 57014 (`QUERY_CANCELED`).
  activity.BeginStatementExecution(25);
  EXPECT_GT(activity.StatementDeadlineNs(), 0);
  Status timeout_st = activity.SleepUntilInterruptible(
      std::chrono::steady_clock::now() + std::chrono::seconds(5));
  EXPECT_FALSE(timeout_st.ok());
  EXPECT_EQ(timeout_st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_NE(timeout_st.message().find("statement timeout"), std::string::npos);
  activity.EndStatementExecution();

  // Normal short `SleepUntilInterruptible` completes cleanly.
  activity.BeginStatementExecution(5'000);
  Status ok_sleep = activity.SleepUntilInterruptible(
      std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
  EXPECT_TRUE(ok_sleep.ok());
  activity.EndStatementExecution();

  // Termination persists across `EndStatementExecution` and `BeginStatementExecution`,
  // and `RequestCancel()` never downgrades `TERMINATE`.
  std::atomic<int> terminate_cb_count{0};
  activity.SetTerminateCallback(
      [&]() { terminate_cb_count.fetch_add(1, std::memory_order_relaxed); });
  activity.BeginStatementExecution(0);
  activity.RequestTerminate();
  EXPECT_TRUE(activity.IsTerminated());
  EXPECT_EQ(terminate_cb_count.load(), 1);
  EXPECT_EQ(activity.CheckCancelled().sql_state(), SqlState::ADMIN_SHUTDOWN);

  activity.EndStatementExecution();
  EXPECT_EQ(activity.CheckCancelled().sql_state(), SqlState::ADMIN_SHUTDOWN);
  activity.BeginStatementExecution(0);
  activity.RequestCancel();
  EXPECT_EQ(activity.CheckCancelled().sql_state(), SqlState::ADMIN_SHUTDOWN);
  activity.ClearTerminateCallback();
}

TEST(SessionActivityTest, SleepUntilInterruptibleWakesImmediatelyOnCancel) {
  SessionActivity activity(7, 99);
  activity.BeginStatementExecution(0);

  std::thread canceller([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    activity.RequestCancel();
  });

  const auto start = std::chrono::steady_clock::now();
  Status st = activity.SleepUntilInterruptible(start + std::chrono::seconds(5));
  const auto elapsed = std::chrono::steady_clock::now() - start;
  canceller.join();
  activity.EndStatementExecution();

  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_LT(elapsed, std::chrono::milliseconds(500));
}

// -----------------------------------------------------------------------------
// SessionRegistry Dispatch, Non-Nested Callback Safety & Snapshot Ordering
// -----------------------------------------------------------------------------

TEST(SessionActivityTest, RegistrySecretValidationSortedSnapshotAndSafeCallbacks) {
  SessionRegistry registry;
  EXPECT_EQ(registry.AllocateEmbeddedPid(), 1'000'000u);
  EXPECT_EQ(registry.AllocateEmbeddedPid(), 1'000'001u);

  auto s20 = std::make_shared<SessionActivity>(20, 0xABCDu, "bob", "db2",
                                               "app2", "10.0.0.2");
  auto s10 = std::make_shared<SessionActivity>(10, 0x1111u, "alice", "db1",
                                               "app1", "");
  auto s_embedded = std::make_shared<SessionActivity>(1'000'002u, 0u);

  s10->UpdateStateAndQuery("active", "SELECT 1");
  s10->OnTransactionStart(77);
  s20->SetApplicationName("updated_app2");
  s20->UpdateStateAndQuery("idle in transaction", "BEGIN");

  registry.Register(s20);
  registry.Register(s10);
  registry.Register(s_embedded);
  EXPECT_EQ(registry.Count(), 3u);

  // Snapshots MUST be sorted by `pid` ascending.
  auto snaps = registry.Snapshot();
  ASSERT_EQ(snaps.size(), 3u);
  EXPECT_EQ(snaps[0].pid, 10u);
  EXPECT_EQ(snaps[0].user, "alice");
  EXPECT_EQ(snaps[0].database, "db1");
  EXPECT_EQ(snaps[0].state, "active");
  EXPECT_EQ(snaps[0].query, "SELECT 1");
  EXPECT_TRUE(snaps[0].xact_start_pg_usecs.has_value());
  EXPECT_TRUE(snaps[0].query_start_pg_usecs.has_value());
  ASSERT_TRUE(snaps[0].backend_xid.has_value());
  EXPECT_EQ(*snaps[0].backend_xid, 77);

  EXPECT_EQ(snaps[1].pid, 20u);
  EXPECT_EQ(snaps[1].application_name, "updated_app2");
  EXPECT_EQ(snaps[1].client_addr, "10.0.0.2");
  EXPECT_FALSE(snaps[1].backend_xid.has_value());

  EXPECT_EQ(snaps[2].pid, 1'000'002u);

  s10->OnTransactionEnd();
  EXPECT_FALSE(s10->Snapshot().xact_start_pg_usecs.has_value());
  EXPECT_FALSE(s10->Snapshot().backend_xid.has_value());

  // `CancelBySecret` rejects zero secrets, wrong secrets, and unknown PIDs.
  s10->BeginStatementExecution(0);
  EXPECT_FALSE(registry.CancelBySecret(1'000'002u, 0u));
  EXPECT_FALSE(registry.CancelBySecret(10u, 0x9999u));
  EXPECT_FALSE(registry.CancelBySecret(999u, 0x1111u));
  EXPECT_TRUE(s10->CheckCancelled().ok());

  // Valid secret cancels `s10`.
  EXPECT_TRUE(registry.CancelBySecret(10u, 0x1111u));
  EXPECT_EQ(s10->CheckCancelled().sql_state(), SqlState::QUERY_CANCELED);
  s10->EndStatementExecution();

  // `TerminateByPid` invokes `on_terminate` strictly OUTSIDE `registry.mu_`
  // and `activity.mu_` (verified by calling `registry.Count()` and
  // `s20->Snapshot()` inside the callback without deadlocking).
  bool callback_safe = false;
  s20->SetTerminateCallback([&]() {
    EXPECT_EQ(registry.Count(), 3u);
    EXPECT_EQ(s20->Snapshot().pid, 20u);
    callback_safe = true;
  });
  EXPECT_TRUE(registry.TerminateByPid(20u));
  EXPECT_TRUE(callback_safe);
  EXPECT_TRUE(s20->IsTerminated());
  EXPECT_FALSE(registry.TerminateByPid(999u));
  EXPECT_FALSE(registry.CancelByPid(999u));

  // `CancelAllForShutdown` terminates remaining sessions.
  registry.CancelAllForShutdown();
  EXPECT_TRUE(s10->IsTerminated());
  EXPECT_TRUE(s_embedded->IsTerminated());

  registry.Unregister(10u);
  EXPECT_EQ(registry.Count(), 2u);
}

// -----------------------------------------------------------------------------
// Zero-Polling Interruptible SharedGate & Catalog Schema Lock Tests
// -----------------------------------------------------------------------------

TEST(SharedGateInterruptibleTest, SharedWaiterWakesInstantlyOnCancel) {
  SharedGate gate;
  std::unique_lock<SharedGate> writer_lock(gate);

  SessionActivity reader_activity(101);
  reader_activity.BeginStatementExecution(0);

  std::atomic<bool> started{false};
  Status waiter_status = Status::Ok();
  std::chrono::steady_clock::duration waiter_elapsed{};

  std::thread reader([&]() {
    started.store(true, std::memory_order_release);
    const auto t0 = std::chrono::steady_clock::now();
    waiter_status = gate.LockSharedInterruptible(&reader_activity);
    waiter_elapsed = std::chrono::steady_clock::now() - t0;
  });

  while (!started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  reader_activity.RequestCancel();
  reader.join();
  reader_activity.EndStatementExecution();

  EXPECT_FALSE(waiter_status.ok());
  EXPECT_EQ(waiter_status.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_LT(waiter_elapsed, std::chrono::milliseconds(500));

  writer_lock.unlock();
}

TEST(SharedGateInterruptibleTest, SharedWaiterTimesOutAtStatementDeadline) {
  SharedGate gate;
  std::unique_lock<SharedGate> writer_lock(gate);

  SessionActivity reader_activity(102);
  reader_activity.BeginStatementExecution(30);

  const auto t0 = std::chrono::steady_clock::now();
  Status st = gate.LockSharedInterruptible(&reader_activity);
  const auto elapsed = std::chrono::steady_clock::now() - t0;
  reader_activity.EndStatementExecution();

  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_NE(st.message().find("statement timeout"), std::string::npos);
  EXPECT_GE(elapsed, std::chrono::milliseconds(20));
  EXPECT_LT(elapsed, std::chrono::milliseconds(500));

  writer_lock.unlock();
}

TEST(SharedGateInterruptibleTest,
     CancelledExclusiveWaiterDoesNotStarveQueuedReaders) {
  SharedGate gate;
  std::shared_lock<SharedGate> holder_reader(gate);

  SessionActivity writer_activity(201);
  writer_activity.BeginStatementExecution(0);

  std::atomic<bool> writer_waiting{false};
  Status writer_status = Status::Ok();
  std::thread blocked_writer([&]() {
    writer_waiting.store(true, std::memory_order_release);
    writer_status = gate.LockExclusiveInterruptible(&writer_activity);
  });

  while (!writer_waiting.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  // Second reader arrives while `blocked_writer` is waiting; writer fairness
  // blocks this reader until the waiting writer either acquires or cancels.
  std::atomic<bool> second_reader_acquired{false};
  std::thread queued_reader([&]() {
    std::shared_lock<SharedGate> lk(gate);
    second_reader_acquired.store(true, std::memory_order_release);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_FALSE(second_reader_acquired.load(std::memory_order_acquire));

  // Cancelling `blocked_writer` MUST decrement `waiting_writers` and notify
  // `queued_reader` immediately — even before `holder_reader` unlocks!
  writer_activity.RequestCancel();
  blocked_writer.join();
  writer_activity.EndStatementExecution();
  EXPECT_FALSE(writer_status.ok());
  EXPECT_EQ(writer_status.sql_state(), SqlState::QUERY_CANCELED);

  queued_reader.join();
  EXPECT_TRUE(second_reader_acquired.load(std::memory_order_acquire));

  holder_reader.unlock();
}

TEST(SharedGateInterruptibleTest,
     ExclusiveWaiterTimesOutAndUnblocksQueuedReaders) {
  SharedGate gate;
  std::shared_lock<SharedGate> holder_reader(gate);

  SessionActivity writer_activity(202);
  writer_activity.BeginStatementExecution(30);

  Status writer_status = gate.LockExclusiveInterruptible(&writer_activity);
  writer_activity.EndStatementExecution();
  EXPECT_FALSE(writer_status.ok());
  EXPECT_EQ(writer_status.sql_state(), SqlState::QUERY_CANCELED);

  // Subsequent reader must acquire immediately (no leaked `waiting_writers`).
  std::shared_lock<SharedGate> second_reader(gate);
  EXPECT_TRUE(second_reader.owns_lock());
}

TEST(SharedGateInterruptibleTest, CatalogTryAcquireSchemaLocksAndRegistry) {
  auto tmp = FreshTestDir("rocksql_catalog_interruptible_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  SessionRegistry registry;
  EXPECT_EQ(cat->session_registry(), nullptr);
  cat->SetSessionRegistry(&registry);
  EXPECT_EQ(cat->session_registry(), &registry);

  SessionActivity s1(1);
  SessionActivity s2(2);

  // Acquire exclusive schema lock via `TryAcquireSchemaExclusiveLock`.
  s1.BeginStatementExecution(0);
  auto excl_res = cat->TryAcquireSchemaExclusiveLock(&s1);
  ASSERT_TRUE(excl_res.ok());
  auto excl_lock = std::move(excl_res).value();
  EXPECT_TRUE(excl_lock.owns_lock());

  // Blocked shared lock attempt times out cleanly with `57014`.
  s2.BeginStatementExecution(25);
  auto blocked_shared = cat->TryAcquireSchemaSharedLock(&s2);
  EXPECT_FALSE(blocked_shared.ok());
  EXPECT_EQ(blocked_shared.status().sql_state(), SqlState::QUERY_CANCELED);
  s2.EndStatementExecution();

  excl_lock.unlock();
  s1.EndStatementExecution();

  // After release, `TryAcquireSchemaSharedLock` succeeds immediately and owns
  // the adopted lock.
  s2.BeginStatementExecution(0);
  auto ok_shared = cat->TryAcquireSchemaSharedLock(&s2);
  ASSERT_TRUE(ok_shared.ok());
  auto shared_lock = std::move(ok_shared).value();
  EXPECT_TRUE(shared_lock.owns_lock());
  shared_lock.unlock();
  s2.EndStatementExecution();

  std::filesystem::remove_all(tmp);
}

TEST(SharedGateInterruptibleTest, UpgradeSoloAndReaderDrainAndPriority) {
  // 1. Solo reader upgrades instantaneously without blocking.
  {
    SharedGate gate;
    std::shared_lock<SharedGate> reader(gate);
    SessionActivity act(501);
    act.BeginStatementExecution(0);

    ASSERT_TRUE(gate.UpgradeSharedToExclusiveInterruptible(&act).ok());
    reader.release();
    std::unique_lock<SharedGate> writer(gate, std::adopt_lock);
    EXPECT_TRUE(writer.owns_lock());

    // Exclusive ownership blocks other shared readers until unlocked.
    SessionActivity probe(502);
    probe.BeginStatementExecution(0);
    EXPECT_EQ(gate.LockSharedInterruptible(&probe, 15).sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    probe.EndStatementExecution();

    writer.unlock();
    act.EndStatementExecution();
  }

  // 2. Reader-drain `2 -> 1` wakeup and external writer priority yield.
  {
    SharedGate gate;
    std::shared_lock<SharedGate> r1(gate);
    std::shared_lock<SharedGate> r2(gate);

    SessionActivity upg_act(503);
    upg_act.BeginStatementExecution(0);

    std::mutex order_mu;
    std::vector<int> acquisition_order;
    std::atomic<bool> upg_done{false};
    Status upg_status = Status::Ok();

    std::thread upgrader([&]() {
      upg_status = gate.UpgradeSharedToExclusiveInterruptible(&upg_act);
      if (upg_status.ok()) {
        r1.release();
        std::unique_lock<SharedGate> excl(gate, std::adopt_lock);
        {
          std::lock_guard<std::mutex> g(order_mu);
          acquisition_order.push_back(1);
        }
        upg_done.store(true, std::memory_order_release);
      }
    });

    while (!gate.HasActiveUpgrader()) {
      std::this_thread::yield();
    }

    // Launch a fresh external exclusive writer AFTER the upgrader is waiting;
    // the upgrader MUST acquire exclusive access strictly before the external
    // writer.
    SessionActivity ext_act(504);
    ext_act.BeginStatementExecution(0);
    std::atomic<bool> ext_entered{false};
    std::thread ext_writer([&]() {
      ext_entered.store(true, std::memory_order_release);
      Status st = gate.LockExclusiveInterruptible(&ext_act);
      EXPECT_TRUE(st.ok()) << st.message();
      if (st.ok()) {
        {
          std::lock_guard<std::mutex> g(order_mu);
          acquisition_order.push_back(2);
        }
        gate.unlock();
      }
    });

    while (!ext_entered.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_FALSE(upg_done.load(std::memory_order_acquire));

    // Draining `r2` drops `active_readers` from 2 -> 1 and wakes `upgrader`
    // immediately; `ext_writer` runs only after `upgrader` unlocks.
    r2.unlock();
    upgrader.join();
    ext_writer.join();
    upg_act.EndStatementExecution();
    ext_act.EndStatementExecution();

    EXPECT_TRUE(upg_status.ok()) << upg_status.message();
    ASSERT_EQ(acquisition_order.size(), 2u);
    EXPECT_EQ(acquisition_order[0], 1);
    EXPECT_EQ(acquisition_order[1], 2);
  }
}

TEST(SharedGateInterruptibleTest,
     UpgradeErrorsPreserveSharedHoldAndWakeOnDeadlockNotify) {
  // 1. Dual-upgrader rejects the second upgrader immediately with `40P01`
  //    while preserving its shared hold intact.
  {
    SharedGate gate;
    std::shared_lock<SharedGate> r1(gate);
    std::shared_lock<SharedGate> r2(gate);

    SessionActivity a1(601);
    SessionActivity a2(602);
    a1.BeginStatementExecution(0);
    a2.BeginStatementExecution(0);

    std::atomic<bool> r1_upgraded{false};
    std::thread t1([&]() {
      Status st = gate.UpgradeSharedToExclusiveInterruptible(&a1);
      EXPECT_TRUE(st.ok()) << st.message();
      if (st.ok()) {
        r1.release();
        r1_upgraded.store(true, std::memory_order_release);
        gate.unlock();
      }
    });

    while (!gate.HasActiveUpgrader()) {
      std::this_thread::yield();
    }

    Status r2_st = gate.UpgradeSharedToExclusiveInterruptible(&a2);
    EXPECT_FALSE(r2_st.ok());
    EXPECT_EQ(r2_st.sql_state(), SqlState::DEADLOCK_DETECTED);

    // `r2`'s shared hold MUST remain intact (`t1` cannot upgrade yet).
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_FALSE(r1_upgraded.load(std::memory_order_acquire));

    // Releasing `r2`'s preserved shared lock lets `t1` complete its upgrade.
    r2.unlock();
    t1.join();
    EXPECT_TRUE(r1_upgraded.load(std::memory_order_acquire));
    a1.EndStatementExecution();
    a2.EndStatementExecution();
  }

  // 2. `lock_timeout` (`55P03`), `RequestCancel` (`57014`), and
  //    `RequestTerminate` (`57P01`) all preserve the caller's shared hold and
  //    unblock queued readers.
  for (int mode = 0; mode < 3; ++mode) {
    SharedGate gate;
    std::shared_lock<SharedGate> r1(gate);
    std::shared_lock<SharedGate> r2(gate);

    SessionActivity act(610 + mode);
    act.BeginStatementExecution(0);

    std::thread trigger;
    if (mode > 0) {
      trigger = std::thread([&]() {
        while (!gate.HasActiveUpgrader()) {
          std::this_thread::yield();
        }
        if (mode == 1) {
          act.RequestCancel();
        } else {
          act.RequestTerminate();
        }
      });
    }

    const uint64_t lock_timeout = (mode == 0) ? 25ULL : 10'000ULL;
    Status st = gate.UpgradeSharedToExclusiveInterruptible(&act, lock_timeout);
    if (trigger.joinable()) {
      trigger.join();
    }
    act.EndStatementExecution();

    if (mode == 0) {
      EXPECT_EQ(st.sql_state(), SqlState::LOCK_NOT_AVAILABLE);
    } else if (mode == 1) {
      EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    } else {
      EXPECT_EQ(st.sql_state(), SqlState::ADMIN_SHUTDOWN);
    }

    // Both `r1` and `r2` still hold shared locks: a queued reader acquires
    // alongside them immediately, and an exclusive writer still blocks until
    // both `r1` and `r2` unlock.
    {
      std::shared_lock<SharedGate> r3(gate);
      EXPECT_TRUE(r3.owns_lock());
    }
    SessionActivity probe(620 + mode);
    probe.BeginStatementExecution(0);
    EXPECT_EQ(gate.LockExclusiveInterruptible(&probe, 15).sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    probe.EndStatementExecution();

    r2.unlock();
    r1.unlock();
    // After both shared locks unlock, exclusive acquisition succeeds.
    std::unique_lock<SharedGate> excl(gate);
    EXPECT_TRUE(excl.owns_lock());
  }

  // 3. `deadlock_check` + `NotifyWaiters()` wakes a sleeping upgrader
  //    immediately with `40P01` and preserves its shared hold, and
  //    `Catalog::TryUpgradeSchemaLockToExclusive` transfers/preserves locks.
  {
    auto tmp = FreshTestDir("rocksql_catalog_upgrade_test");
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    SessionActivity a1(630);
    SessionActivity a2(631);
    a1.BeginStatementExecution(0);
    a2.BeginStatementExecution(0);

    auto s1 = cat->TryAcquireSchemaSharedLock(&a1).value();
    auto s2 = cat->TryAcquireSchemaSharedLock(&a2).value();

    std::atomic<bool> deadlock_flag{false};
    std::atomic<int> checks{0};
    std::unique_lock<SharedGate> excl1;
    Status upg_st = Status::Ok();

    std::thread upgrader([&]() {
      const auto t0 = std::chrono::steady_clock::now();
      upg_st = cat->TryUpgradeSchemaLockToExclusive(
          s1, &a1, 10'000,
          [&]() {
            const bool deadlocked =
                deadlock_flag.load(std::memory_order_acquire);
            checks.fetch_add(1, std::memory_order_release);
            return deadlocked;
          },
          &excl1);
      EXPECT_LT(std::chrono::steady_clock::now() - t0,
                std::chrono::milliseconds(1000));
    });

    while (checks.load(std::memory_order_acquire) < 1) {
      std::this_thread::yield();
    }

    // Keep `deadlock_flag` false so `RequestCancel()` deterministically wins
    // with `57014` and preserves `s1` while leaving `excl1` unowned.
    a1.RequestCancel();
    upgrader.join();
    EXPECT_EQ(upg_st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_TRUE(s1.owns_lock());
    EXPECT_FALSE(excl1.owns_lock());
    a1.EndStatementExecution();

    // Release `s2`, then `TryUpgradeSchemaLockToExclusive` succeeds on `s1`.
    s2.unlock();
    a1.BeginStatementExecution(0);
    ASSERT_TRUE(
        cat->TryUpgradeSchemaLockToExclusive(s1, &a1, 0, {}, &excl1).ok());
    EXPECT_FALSE(s1.owns_lock());
    EXPECT_TRUE(excl1.owns_lock());
    excl1.unlock();
    a1.EndStatementExecution();
    a2.EndStatementExecution();

    // Direct `SharedGate::NotifyWaiters()` + `deadlock_check` -> `40P01`.
    SharedGate gate;
    std::shared_lock<SharedGate> g1(gate);
    std::shared_lock<SharedGate> g2(gate);
    std::atomic<bool> cross_deadlocked{false};
    std::atomic<int> gate_checks{0};
    Status gate_st = Status::Ok();
    std::chrono::steady_clock::duration gate_elapsed{};

    std::thread g_upgrader([&]() {
      const auto t0 = std::chrono::steady_clock::now();
      gate_st = gate.UpgradeSharedToExclusiveInterruptible(
          nullptr, 10'000, [&]() {
            const bool deadlocked =
                cross_deadlocked.load(std::memory_order_acquire);
            gate_checks.fetch_add(1, std::memory_order_release);
            return deadlocked;
          });
      gate_elapsed = std::chrono::steady_clock::now() - t0;
    });

    while (!gate.HasActiveUpgrader() ||
           gate_checks.load(std::memory_order_acquire) < 1) {
      std::this_thread::yield();
    }

    cross_deadlocked.store(true, std::memory_order_release);
    gate.NotifyWaiters();
    g_upgrader.join();

    EXPECT_EQ(gate_st.sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_LT(gate_elapsed, std::chrono::milliseconds(1000));
    EXPECT_TRUE(g1.owns_lock());

    std::filesystem::remove_all(tmp);
  }
}

// -----------------------------------------------------------------------------
// Pipeline & Nested-Loop Join Cooperative Cancellation Tests
// -----------------------------------------------------------------------------

namespace {

std::unique_ptr<PhysicalTableFuncNode> MakeGenerateSeriesNode(int64_t stop) {
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt8(1)));
  args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt8(stop)));
  std::vector<ColumnSchema> schema{
      ColumnSchema{"v", LogicalType{TypeId::INT8}}};
  return std::make_unique<PhysicalTableFuncNode>(
      "generate_series", std::move(args), std::move(schema));
}

}  // namespace

TEST(PipelineCancellationTest,
     NestedLoopProbeOpAndSinkAbortPromptlyOnTimeoutAndCancel) {
  // Helper building a 5000 x 5000 (25M pairs) nested-loop join with a constant
  // FALSE predicate so `NestedLoopProbeOp` / `NestedLoopProbeSink` spins through
  // candidate rounds without emitting early rows.
  auto make_nlj_plan = [](JoinType jt) {
    return std::make_unique<PhysicalNestedLoopJoinNode>(
        jt, std::make_unique<BoundConstantExpr>(Value::MakeBool(false)),
        MakeGenerateSeriesNode(5000), MakeGenerateSeriesNode(5000));
  };

  // 1. INNER join (`NestedLoopProbeOp::Execute`) times out at 25ms -> 57014.
  {
    SessionActivity activity(301);
    ExecContext ctx;
    ctx.activity = &activity;

    auto plan = make_nlj_plan(JoinType::INNER);
    auto exec_res = PipelineBuilder::BuildExecutor(
        *plan, /*txn=*/nullptr, /*catalog=*/nullptr,
        /*collect_telemetry=*/false, &ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();

    activity.BeginStatementExecution(25);
    const auto t0 = std::chrono::steady_clock::now();
    Status st = exec_res.value()->Execute();
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    activity.EndStatementExecution();

    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_NE(st.message().find("statement timeout"), std::string::npos);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
  }

  // 2. SEMI join (`NestedLoopProbeOp::ExecuteSemiAnti`) aborts immediately on
  //    concurrent `RequestCancel()` -> 57014.
  {
    SessionActivity activity(302);
    ExecContext ctx;
    ctx.activity = &activity;

    auto plan = make_nlj_plan(JoinType::SEMI);
    auto exec_res = PipelineBuilder::BuildExecutor(
        *plan, /*txn=*/nullptr, /*catalog=*/nullptr,
        /*collect_telemetry=*/false, &ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();

    activity.BeginStatementExecution(0);
    std::thread canceller([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      activity.RequestCancel();
    });

    const auto t0 = std::chrono::steady_clock::now();
    Status st = exec_res.value()->Execute();
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    canceller.join();
    activity.EndStatementExecution();

    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_NE(st.message().find("user request"), std::string::npos);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
  }

  // 3. RIGHT join (`NestedLoopProbeSink::Consume`) times out at 25ms -> 57014.
  {
    SessionActivity activity(303);
    ExecContext ctx;
    ctx.activity = &activity;

    auto plan = make_nlj_plan(JoinType::RIGHT);
    auto exec_res = PipelineBuilder::BuildExecutor(
        *plan, /*txn=*/nullptr, /*catalog=*/nullptr,
        /*collect_telemetry=*/false, &ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();

    activity.BeginStatementExecution(25);
    const auto t0 = std::chrono::steady_clock::now();
    Status st = exec_res.value()->Execute();
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    activity.EndStatementExecution();

    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
  }

  // 4. Standalone `PipelineBuilder::Build` respects pre-cancelled `ExecContext`.
  {
    SessionActivity activity(304);
    ExecContext ctx;
    ctx.activity = &activity;

    auto plan = MakeGenerateSeriesNode(1'000'000);
    auto pipe_res = PipelineBuilder::Build(*plan, /*txn=*/nullptr,
                                           /*catalog=*/nullptr, &ctx);
    ASSERT_TRUE(pipe_res.ok()) << pipe_res.status().message();

    activity.BeginStatementExecution(0);
    activity.RequestCancel();
    Status st = pipe_res.value()->Execute();
    activity.EndStatementExecution();

    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
  }
}

// -----------------------------------------------------------------------------
// BlockingWaitScope & Engine Wait-Site Instrumentation Tests
// -----------------------------------------------------------------------------

namespace {

struct BlockingHookCounter {
  std::atomic<int> enters{0};
  std::atomic<int> exits{0};

  static void OnEnter(void* ctx) noexcept {
    static_cast<BlockingHookCounter*>(ctx)->enters.fetch_add(
        1, std::memory_order_release);
  }

  static void OnExit(void* ctx) noexcept {
    static_cast<BlockingHookCounter*>(ctx)->exits.fetch_add(
        1, std::memory_order_release);
  }

  [[nodiscard]] BlockingWaitHooks Hooks() noexcept {
    return BlockingWaitHooks{&OnEnter, &OnExit, this};
  }

  void Reset() noexcept {
    enters.store(0, std::memory_order_relaxed);
    exits.store(0, std::memory_order_relaxed);
  }

  // Waits until `enters > 0` (instant on instrumented waits) or falls back
  // after `max_wait` so an uninstrumented wait site fails an assertion
  // promptly instead of hanging the test runner.
  void WaitForEnterOrTimeout(
      std::chrono::milliseconds max_wait = std::chrono::milliseconds(500))
      const {
    const auto deadline = std::chrono::steady_clock::now() + max_wait;
    while (enters.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
  }
};

// Joins a `std::thread` on scope exit so an early `ASSERT_TRUE` failure never
// destroys a joinable thread handle and triggers `std::terminate()`.
class ScopedThreadJoin {
 public:
  explicit ScopedThreadJoin(std::thread* thread) noexcept : thread_(thread) {}
  ~ScopedThreadJoin() {
    if (thread_ != nullptr && thread_->joinable()) {
      thread_->join();
    }
  }

  ScopedThreadJoin(const ScopedThreadJoin&) = delete;
  ScopedThreadJoin& operator=(const ScopedThreadJoin&) = delete;

 private:
  std::thread* thread_;
};

}  // namespace

TEST(SessionActivityTest, BlockingWaitScopeReentrantNestingAndNoOpWithoutHooks) {
  // 1. No-op when executed on a thread with no installed hooks.
  {
    ScopedBlockingWait outer;
    ScopedBlockingWait inner;
  }

  // 2. Re-entrant nesting fires `on_enter` strictly on `0 -> 1` and `on_exit`
  //    strictly on `1 -> 0`.
  BlockingHookCounter outer_counter;
  BlockingHookCounter inner_counter;
  {
    ScopedBlockingWaitHooks outer_hooks(outer_counter.Hooks());
    EXPECT_EQ(outer_counter.enters.load(), 0);
    EXPECT_EQ(outer_counter.exits.load(), 0);

    {
      ScopedBlockingWait level1;
      EXPECT_EQ(outer_counter.enters.load(), 1);
      EXPECT_EQ(outer_counter.exits.load(), 0);

      {
        ScopedBlockingWait level2;
        ScopedBlockingWait level3;
        EXPECT_EQ(outer_counter.enters.load(), 1);
        EXPECT_EQ(outer_counter.exits.load(), 0);
      }

      EXPECT_EQ(outer_counter.enters.load(), 1);
      EXPECT_EQ(outer_counter.exits.load(), 0);
    }

    EXPECT_EQ(outer_counter.enters.load(), 1);
    EXPECT_EQ(outer_counter.exits.load(), 1);

    // 3. Hooks are strictly thread-local: another thread runs as a no-op.
    std::thread child([]() {
      ScopedBlockingWait w1;
      ScopedBlockingWait w2;
    });
    child.join();
    EXPECT_EQ(outer_counter.enters.load(), 1);
    EXPECT_EQ(outer_counter.exits.load(), 1);

    // 4. Nested `ScopedBlockingWaitHooks` swaps and restores prior hooks cleanly.
    {
      ScopedBlockingWaitHooks inner_hooks(inner_counter.Hooks());
      {
        ScopedBlockingWait w;
        EXPECT_EQ(inner_counter.enters.load(), 1);
        EXPECT_EQ(inner_counter.exits.load(), 0);
      }
      EXPECT_EQ(inner_counter.enters.load(), 1);
      EXPECT_EQ(inner_counter.exits.load(), 1);
      EXPECT_EQ(outer_counter.enters.load(), 1);
      EXPECT_EQ(outer_counter.exits.load(), 1);
    }

    // Prior `outer_hooks` restored.
    {
      ScopedBlockingWait w;
    }
    EXPECT_EQ(outer_counter.enters.load(), 2);
    EXPECT_EQ(outer_counter.exits.load(), 2);

    // Nested empty hooks temporarily disable callbacks, then restore `outer_hooks`.
    {
      ScopedBlockingWaitHooks disabled_hooks(BlockingWaitHooks{});
      ScopedBlockingWait w;
      EXPECT_EQ(outer_counter.enters.load(), 2);
      EXPECT_EQ(outer_counter.exits.load(), 2);
    }

    {
      ScopedBlockingWait w;
    }
    EXPECT_EQ(outer_counter.enters.load(), 3);
    EXPECT_EQ(outer_counter.exits.load(), 3);
  }

  // Exiting `outer_hooks` restores default null hooks -> back to no-op.
  {
    ScopedBlockingWait w;
  }
  EXPECT_EQ(outer_counter.enters.load(), 3);
  EXPECT_EQ(outer_counter.exits.load(), 3);
  EXPECT_EQ(inner_counter.enters.load(), 1);
  EXPECT_EQ(inner_counter.exits.load(), 1);
}

TEST(SessionActivityTest, EngineWaitSitesFireBlockingHooksOnlyWhenContended) {
  BlockingHookCounter counter;
  ScopedBlockingWaitHooks hooks(counter.Hooks());

  SharedGate gate;
  LockManager lm;
  SsiManager ssi;
  const std::string k1 = KeyCodec::EncodeTableLogicalKey(
      10, std::vector<Value>{Value::MakeInt4(1)});
  const std::string k2 = KeyCodec::EncodeTableLogicalKey(
      10, std::vector<Value>{Value::MakeInt4(2)});

  // ---------------------------------------------------------------------------
  // Part 1: Uncontended fast paths & zero-duration sleeps fire ZERO hooks.
  // ---------------------------------------------------------------------------
  {
    SessionActivity act(701);
    act.BeginStatementExecution(0);

    gate.lock_shared();
    gate.unlock_shared();
    gate.lock();
    gate.unlock();

    ASSERT_TRUE(gate.LockSharedInterruptible(&act).ok());
    ASSERT_TRUE(gate.UpgradeSharedToExclusiveInterruptible(&act).ok());
    gate.unlock();
    ASSERT_TRUE(gate.LockExclusiveInterruptible(&act).ok());
    gate.unlock();

    ASSERT_TRUE(
        lm.Acquire(1, 101, 10, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(1, 101, 10, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    lm.ReleaseAll(1);

    // NOWAIT and SKIP_LOCKED on a held row never enter blocking waits.
    ASSERT_TRUE(lm.Acquire(2, 102, 10, k2, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK)
                    .ok());
    EXPECT_FALSE(lm.Acquire(3, 103, 10, k2, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::NOWAIT)
                     .ok());
    auto skip_res = lm.Acquire(3, 103, 10, k2, RowLockMode::EXCLUSIVE,
                               LockWaitPolicy::SKIP_LOCKED);
    ASSERT_TRUE(skip_res.ok());
    EXPECT_EQ(skip_res.value(), LockAcquireOutcome::SKIPPED);
    lm.ReleaseAll(2);

    ssi.RegisterTxn(1, 101, 1, /*declared_read_only=*/true,
                    /*deferrable=*/true);
    ASSERT_TRUE(
        ssi.AcquireSafeSnapshot(1, &act, []() { return uint64_t{1}; }).ok());

    const auto now = std::chrono::steady_clock::now();
    ASSERT_TRUE(act.SleepUntilInterruptible(now).ok());
    ASSERT_TRUE(
        act.SleepUntilInterruptible(now - std::chrono::milliseconds(10)).ok());
    act.EndStatementExecution();

    EXPECT_EQ(counter.enters.load(), 0);
    EXPECT_EQ(counter.exits.load(), 0);
  }

  // ---------------------------------------------------------------------------
  // Part 2: Contended waits fire balanced `enter >= 1` and `exit == enter`.
  // ---------------------------------------------------------------------------

  // 2a. SharedGate::lock_shared (contended).
  {
    counter.Reset();
    gate.lock();
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      gate.unlock();
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    gate.lock_shared();
    gate.unlock_shared();
    unlocker.join();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2b. SharedGate::LockSharedInterruptible (contended).
  {
    counter.Reset();
    gate.lock();
    SessionActivity act(702);
    act.BeginStatementExecution(0);
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      gate.unlock();
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    ASSERT_TRUE(gate.LockSharedInterruptible(&act).ok());
    gate.unlock_shared();
    unlocker.join();
    act.EndStatementExecution();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2c. SharedGate::lock (contended).
  {
    counter.Reset();
    gate.lock_shared();
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      gate.unlock_shared();
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    gate.lock();
    gate.unlock();
    unlocker.join();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2d. SharedGate::LockExclusiveInterruptible (contended).
  {
    counter.Reset();
    gate.lock_shared();
    SessionActivity act(703);
    act.BeginStatementExecution(0);
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      gate.unlock_shared();
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    ASSERT_TRUE(gate.LockExclusiveInterruptible(&act).ok());
    gate.unlock();
    unlocker.join();
    act.EndStatementExecution();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2e. SharedGate::UpgradeSharedToExclusiveInterruptible (contended).
  {
    counter.Reset();
    std::shared_lock<SharedGate> r1(gate);
    gate.lock_shared();
    SessionActivity act(704);
    act.BeginStatementExecution(0);
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      gate.unlock_shared();
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    ASSERT_TRUE(gate.UpgradeSharedToExclusiveInterruptible(&act).ok());
    r1.release();
    gate.unlock();
    unlocker.join();
    act.EndStatementExecution();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2f. LockManager::Acquire (contended).
  {
    counter.Reset();
    ASSERT_TRUE(lm.Acquire(10, 201, 10, k1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK)
                    .ok());
    SessionActivity act(705);
    act.BeginStatementExecution(0);
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      lm.ReleaseAll(10);
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    auto res = lm.Acquire(11, 202, 10, k1, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, &act);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value(), LockAcquireOutcome::ACQUIRED);
    unlocker.join();
    lm.ReleaseAll(11);
    act.EndStatementExecution();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2g. SsiManager::AcquireSafeSnapshot (contended).
  {
    counter.Reset();
    SsiManager ssi_wait;
    ssi_wait.RegisterTxn(10, 301, 1, /*declared_read_only=*/false, false);
    ssi_wait.RegisterTxn(20, 302, 1, /*declared_read_only=*/true, true);
    SessionActivity act(706);
    act.BeginStatementExecution(0);
    std::thread unlocker([&]() {
      counter.WaitForEnterOrTimeout();
      ssi_wait.OnAbort(10);
    });
    ScopedThreadJoin join_unlocker(&unlocker);
    ASSERT_TRUE(
        ssi_wait
            .AcquireSafeSnapshot(20, &act, []() { return uint64_t{1}; })
            .ok());
    unlocker.join();
    act.EndStatementExecution();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }

  // 2h. SessionActivity::SleepUntilInterruptible (cancelled & timed sleep).
  {
    counter.Reset();
    SessionActivity act(707);
    act.BeginStatementExecution(0);
    std::thread canceller([&]() {
      counter.WaitForEnterOrTimeout();
      act.RequestCancel();
    });
    ScopedThreadJoin join_canceller(&canceller);
    Status cancel_st = act.SleepUntilInterruptible(
        std::chrono::steady_clock::now() + std::chrono::seconds(5));
    canceller.join();
    act.EndStatementExecution();
    EXPECT_EQ(cancel_st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());

    // Use a 50ms sleep window so brief OS scheduler preemptions cannot expire
    // the deadline before `SleepUntilInterruptible` enters `ScopedBlockingWait`.
    counter.Reset();
    act.BeginStatementExecution(0);
    ASSERT_TRUE(act.SleepUntilInterruptible(std::chrono::steady_clock::now() +
                                            std::chrono::milliseconds(50))
                    .ok());
    act.EndStatementExecution();
    EXPECT_GE(counter.enters.load(), 1);
    EXPECT_EQ(counter.exits.load(), counter.enters.load());
  }
}

}  // namespace
