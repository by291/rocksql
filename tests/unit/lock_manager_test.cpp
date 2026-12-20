// =============================================================================
// tests/unit/lock_manager_test.cpp — LockManager, Deadlock, MDL & Txn Tests
// =============================================================================
//
// Exercises:
//   - RowLockMode SHARE/EXCLUSIVE compatibility, re-entrancy, writer-fairness,
//     and solo / contended SHARE -> EXCLUSIVE lock upgrades.
//   - NOWAIT (55P03) and SKIP_LOCKED policies.
//   - Immediate Wait-For-Graph deadlock detection (40P01): 2-txn AB-BA, 3-txn
//     cycle, dual upgrade deadlock, and dynamic blocker recomputation.
//   - Zero-polling lock_timeout (55P03), statement_timeout (57014),
//     RequestCancel (57014), RequestTerminate (57P01), error precedence, and
//     cancelled writer unblocking queued SHARE waiters.
//   - Statement rollback, savepoint rollback/release, RollbackUncommittedLock,
//     and deterministic Snapshot() ordering.
//   - MDL & Catalog lock_timeout (55P03) and queued-reader unblocking.
//   - TxnManager publish-before-unlock invariant, GetLatestCommittedRow,
//     HasLocalWrite, RecordReadCommittedConflictTs, and Transaction savepoint
//     / RAII lock release hooks.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn_manager.hpp"

namespace {

using namespace rocksql;

std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

std::string MakeRowValue(int32_t val) {
  return RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(val)});
}

std::filesystem::path FreshTestDir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

TEST(LockManagerTest, CompatibilityReentrancyUpgradeNowaitSkipLocked) {
  LockManager lm;
  const std::string k1 = MakeRowKey(10, 1);
  const std::string k2 = MakeRowKey(10, 2);

  // Two transactions coexist in SHARE mode.
  auto r1 =
      lm.Acquire(1, 101, 10, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK);
  ASSERT_TRUE(r1.ok());
  EXPECT_EQ(r1.value(), LockAcquireOutcome::ACQUIRED);

  auto r2 =
      lm.Acquire(2, 102, 10, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK);
  ASSERT_TRUE(r2.ok());
  EXPECT_EQ(r2.value(), LockAcquireOutcome::ACQUIRED);

  // Re-entrant SHARE and conflicting NOWAIT / SKIP_LOCKED checks.
  auto r1_again =
      lm.Acquire(1, 101, 10, k1, RowLockMode::SHARE, LockWaitPolicy::NOWAIT);
  ASSERT_TRUE(r1_again.ok());
  EXPECT_EQ(r1_again.value(), LockAcquireOutcome::ACQUIRED);

  // T1 cannot upgrade while T2 still holds SHARE -> NOWAIT fails 55P03,
  // SKIP_LOCKED skips cleanly.
  auto upg_nowait = lm.Acquire(1, 101, 10, k1, RowLockMode::EXCLUSIVE,
                               LockWaitPolicy::NOWAIT);
  EXPECT_FALSE(upg_nowait.ok());
  EXPECT_EQ(upg_nowait.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  auto upg_skip = lm.Acquire(1, 101, 10, k1, RowLockMode::EXCLUSIVE,
                             LockWaitPolicy::SKIP_LOCKED);
  ASSERT_TRUE(upg_skip.ok());
  EXPECT_EQ(upg_skip.value(), LockAcquireOutcome::SKIPPED);

  // Non-holder T3 fails NOWAIT and skips on SHARE-held k1 when asking X.
  auto t3_nowait = lm.Acquire(3, 103, 10, k1, RowLockMode::EXCLUSIVE,
                              LockWaitPolicy::NOWAIT);
  EXPECT_EQ(t3_nowait.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  auto t3_skip = lm.Acquire(3, 103, 10, k1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::SKIP_LOCKED);
  ASSERT_TRUE(t3_skip.ok());
  EXPECT_EQ(t3_skip.value(), LockAcquireOutcome::SKIPPED);

  // T2 releases SHARE -> T1 becomes the sole holder and upgrades solo!
  lm.ReleaseAll(2);
  auto solo_upg = lm.Acquire(1, 101, 10, k1, RowLockMode::EXCLUSIVE,
                             LockWaitPolicy::NOWAIT);
  ASSERT_TRUE(solo_upg.ok());
  EXPECT_EQ(solo_upg.value(), LockAcquireOutcome::ACQUIRED);

  // Re-entrant SHARE when holding EXCLUSIVE stays EXCLUSIVE and succeeds.
  auto weaker =
      lm.Acquire(1, 101, 10, k1, RowLockMode::SHARE, LockWaitPolicy::NOWAIT);
  ASSERT_TRUE(weaker.ok());
  EXPECT_EQ(weaker.value(), LockAcquireOutcome::ACQUIRED);

  // T3 requesting SHARE against T1's EXCLUSIVE fails NOWAIT and skips.
  auto s_nowait =
      lm.Acquire(3, 103, 10, k1, RowLockMode::SHARE, LockWaitPolicy::NOWAIT);
  EXPECT_EQ(s_nowait.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  auto s_skip = lm.Acquire(3, 103, 10, k1, RowLockMode::SHARE,
                           LockWaitPolicy::SKIP_LOCKED);
  ASSERT_TRUE(s_skip.ok());
  EXPECT_EQ(s_skip.value(), LockAcquireOutcome::SKIPPED);

  // Acquire on a distinct row k2 in EXCLUSIVE mode succeeds immediately.
  auto k2_acq = lm.Acquire(3, 103, 10, k2, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::NOWAIT);
  ASSERT_TRUE(k2_acq.ok());
  EXPECT_EQ(k2_acq.value(), LockAcquireOutcome::ACQUIRED);

  lm.ReleaseAll(1);
  lm.ReleaseAll(3);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, ContendedUpgradeTakesPriorityOverQueuedNonHolders) {
  LockManager lm;
  const std::string k1 = MakeRowKey(1, 1);

  ASSERT_TRUE(
      lm.Acquire(1, 11, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK).ok());
  ASSERT_TRUE(
      lm.Acquire(2, 12, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK).ok());

  // T3 (non-holder) queues for EXCLUSIVE behind T1 and T2.
  std::atomic<bool> t3_entered{false};
  std::atomic<bool> t3_acquired{false};
  std::thread t3([&]() {
    t3_entered.store(true, std::memory_order_release);
    auto res =
        lm.Acquire(3, 13, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    ASSERT_TRUE(res.ok());
    t3_acquired.store(true, std::memory_order_release);
  });

  while (!t3_entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  while (lm.Snapshot().size() < 3u) {
    std::this_thread::yield();
  }

  // T1 (existing SHARE holder) requests upgrade to EXCLUSIVE. Must NOT falsely
  // deadlock with T3 even though T3 arrived earlier in bucket.waiters!
  std::atomic<bool> t1_upgraded{false};
  std::thread t1_upg([&]() {
    auto res =
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    ASSERT_TRUE(res.ok()) << res.status().message();
    t1_upgraded.store(true, std::memory_order_release);
  });

  while (lm.Snapshot().size() < 4u) {
    std::this_thread::yield();
  }

  // Releasing T2 must allow T1 to upgrade immediately ahead of T3.
  lm.ReleaseAll(2);
  t1_upg.join();
  EXPECT_TRUE(t1_upgraded.load(std::memory_order_acquire));
  EXPECT_FALSE(t3_acquired.load(std::memory_order_acquire));

  // Writer-fairness: incoming T4 requesting SHARE sees queued T3(X) / holder
  // T1(X) and skips under SKIP_LOCKED.
  auto t4_skip =
      lm.Acquire(4, 14, 1, k1, RowLockMode::SHARE, LockWaitPolicy::SKIP_LOCKED);
  ASSERT_TRUE(t4_skip.ok());
  EXPECT_EQ(t4_skip.value(), LockAcquireOutcome::SKIPPED);

  lm.ReleaseAll(1);
  t3.join();
  EXPECT_TRUE(t3_acquired.load(std::memory_order_acquire));

  lm.ReleaseAll(3);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, TwoTxnThreeTxnAndDualUpgradeDeadlocks) {
  // 1. Classic 2-txn AB-BA cycle -> immediate 40P01.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    const std::string k2 = MakeRowKey(1, 2);

    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(2, 12, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    std::thread t1([&]() {
      auto res = lm.Acquire(1, 11, 1, k2, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK);
      EXPECT_TRUE(res.ok());
    });

    while (lm.Snapshot().size() < 3u) {
      std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto r2 =
        lm.Acquire(2, 12, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(r2.ok());
    EXPECT_EQ(r2.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(1000));

    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. 3-txn cycle (T1 -> T2 -> T3 -> T1) -> immediate 40P01.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    const std::string k2 = MakeRowKey(1, 2);
    const std::string k3 = MakeRowKey(1, 3);

    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(2, 12, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(3, 13, 1, k3, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    std::thread t1([&]() {
      auto res = lm.Acquire(1, 11, 1, k2, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK);
      EXPECT_TRUE(res.ok());
    });
    std::thread t2([&]() {
      auto res = lm.Acquire(2, 12, 1, k3, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK);
      EXPECT_TRUE(res.ok());
    });

    // Wait until both T1 and T2 are visibly waiting in Snapshot().
    while (true) {
      auto snap = lm.Snapshot();
      size_t waiters = 0;
      for (const auto& e : snap) {
        if (!e.granted) {
          ++waiters;
        }
      }
      if (waiters == 2u) {
        break;
      }
      std::this_thread::yield();
    }

    auto r3 =
        lm.Acquire(3, 13, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    EXPECT_FALSE(r3.ok());
    EXPECT_EQ(r3.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    lm.ReleaseAll(3);
    t2.join();
    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 3. Dual SHARE -> EXCLUSIVE upgrade deadlock on the same row.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);

    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(2, 12, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());

    std::thread t1([&]() {
      auto res = lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK);
      EXPECT_TRUE(res.ok());
    });

    while (lm.Snapshot().size() < 3u) {
      std::this_thread::yield();
    }

    auto r2 =
        lm.Acquire(2, 12, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    EXPECT_FALSE(r2.ok());
    EXPECT_EQ(r2.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    // T2 releases its SHARE lock so T1 completes its upgrade cleanly.
    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }
}

TEST(LockManagerTest,
     ZeroPollingTimeoutsCancellationPrecedenceAndWaiterUnblocking) {
  // 1. lock_timeout with activity == nullptr -> 55P03.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    const auto t0 = std::chrono::steady_clock::now();
    auto res = lm.Acquire(2, 12, 1, k1, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                          /*lock_timeout_ms=*/25);
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_NE(res.status().message().find("lock timeout"), std::string::npos);
    EXPECT_GE(elapsed, std::chrono::milliseconds(15));
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));

    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. statement_timeout -> 57014 wins when shorter than lock_timeout.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    SessionActivity act(202);
    act.BeginStatementExecution(/*statement_timeout_ms=*/25);
    auto res = lm.Acquire(2, 202, 1, k1, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, &act,
                          /*lock_timeout_ms=*/5'000);
    act.EndStatementExecution();

    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_NE(res.status().message().find("statement timeout"),
              std::string::npos);

    lm.ReleaseAll(1);
  }

  // 3. RequestCancel wakes blocked waiter instantaneously (57014).
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    SessionActivity act(203);
    act.BeginStatementExecution(0);

    std::atomic<bool> started{false};
    std::thread canceller([&]() {
      while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      act.RequestCancel();
    });

    started.store(true, std::memory_order_release);
    const auto t0 = std::chrono::steady_clock::now();
    auto res = lm.Acquire(2, 203, 1, k1, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, &act, 10'000);
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    canceller.join();
    act.EndStatementExecution();

    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));

    lm.ReleaseAll(1);
  }

  // 4. RequestTerminate -> 57P01 takes precedence even when lock_timeout also
  //    armed.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    SessionActivity act(204);
    act.BeginStatementExecution(0);
    std::thread terminator([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      act.RequestTerminate();
    });

    auto res = lm.Acquire(2, 204, 1, k1, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, &act, 10'000);
    terminator.join();
    act.EndStatementExecution();

    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::ADMIN_SHUTDOWN);
    lm.ReleaseAll(1);
  }

  // 5. Cancelled EXCLUSIVE waiter MUST wake queued SHARE waiters immediately
  //    without starvation (even before the SHARE holder releases!).
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());

    SessionActivity excl_act(205);
    excl_act.BeginStatementExecution(0);
    std::thread excl_waiter([&]() {
      auto res = lm.Acquire(2, 205, 1, k1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, &excl_act);
      EXPECT_FALSE(res.ok());
      EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
    });

    while (lm.Snapshot().size() < 2u) {
      std::this_thread::yield();
    }

    // Queue T3 as a SHARE waiter behind T2(EXCLUSIVE).
    std::atomic<bool> t3_acquired{false};
    std::thread share_waiter([&]() {
      auto res =
          lm.Acquire(3, 206, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK);
      ASSERT_TRUE(res.ok());
      t3_acquired.store(true, std::memory_order_release);
    });

    while (lm.Snapshot().size() < 3u) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_FALSE(t3_acquired.load(std::memory_order_acquire));

    // Cancelling T2 must immediately wake T3 so it coexists with T1 in SHARE!
    excl_act.RequestCancel();
    excl_waiter.join();
    excl_act.EndStatementExecution();

    share_waiter.join();
    EXPECT_TRUE(t3_acquired.load(std::memory_order_acquire));

    lm.ReleaseAll(1);
    lm.ReleaseAll(3);
    EXPECT_TRUE(lm.Snapshot().empty());
  }
}

TEST(LockManagerTest, StatementSavepointsRollbackUncommittedAndSnapshot) {
  LockManager lm;
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(2, 2);
  const std::string k3 = MakeRowKey(3, 3);

  // Stmt 1: acquire k1(S) and commit statement.
  ASSERT_TRUE(
      lm.Acquire(1, 301, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
          .ok());
  lm.CommitStatement(1);

  // Stmt 2: re-entrant k1(S) + new k2(X), then RollbackUncommittedLock(k2) and
  // RollbackUncommittedLock(k1) (must NOT drop committed k1!).
  ASSERT_TRUE(
      lm.Acquire(1, 301, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
          .ok());
  ASSERT_TRUE(
      lm.Acquire(1, 301, 2, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  lm.RollbackUncommittedLock(1, k1);  // Mismatch with top (k2) -> no-op.
  EXPECT_EQ(
      lm.Acquire(2, 302, 2, k2, RowLockMode::SHARE, LockWaitPolicy::NOWAIT)
          .status()
          .sql_state(),
      SqlState::LOCK_NOT_AVAILABLE);

  lm.RollbackUncommittedLock(1, k2);  // Matches top -> releases k2.
  auto k2_now_free =
      lm.Acquire(2, 302, 2, k2, RowLockMode::SHARE, LockWaitPolicy::NOWAIT);
  ASSERT_TRUE(k2_now_free.ok());
  lm.ReleaseAll(2);

  // Re-entrant k1 cannot be popped because no undo entry was added.
  lm.RollbackUncommittedLock(1, k1);
  EXPECT_EQ(
      lm.Acquire(2, 302, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
          .status()
          .sql_state(),
      SqlState::LOCK_NOT_AVAILABLE);
  lm.CommitStatement(1);

  // Stmt 3: acquire k2(X) and fail -> RollbackStatement releases k2, keeps k1.
  ASSERT_TRUE(
      lm.Acquire(1, 301, 2, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  lm.RollbackStatement(1);
  EXPECT_TRUE(
      lm.Acquire(2, 302, 2, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
          .ok());
  lm.ReleaseAll(2);

  // Savepoint sp0 (depth 0): upgrade k1(S->X) + acquire k2(X), then commit stmt.
  lm.Savepoint(1);
  ASSERT_TRUE(
      lm.Acquire(1, 301, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  ASSERT_TRUE(
      lm.Acquire(1, 301, 2, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  lm.CommitStatement(1);

  // Inner savepoint sp1 (depth 1): acquire k3(X).
  lm.Savepoint(1);
  ASSERT_TRUE(
      lm.Acquire(1, 301, 3, k3, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  lm.CommitStatement(1);

  // While holding k1(X), T2 queues on k1(SHARE) so Snapshot() shows both
  // granted holders and a waiter sorted by (txn_id, table_id, !granted).
  std::thread t2_waiter([&]() {
    auto res =
        lm.Acquire(2, 302, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK);
    ASSERT_TRUE(res.ok());
  });
  while (lm.Snapshot().size() < 4u) {
    std::this_thread::yield();
  }

  auto snap = lm.Snapshot();
  ASSERT_EQ(snap.size(), 4u);
  EXPECT_EQ(snap[0].txn_id, 1u);
  EXPECT_EQ(snap[0].table_id, 1u);
  EXPECT_TRUE(snap[0].granted);
  EXPECT_EQ(snap[0].mode, RowLockMode::EXCLUSIVE);
  EXPECT_FALSE(snap[0].wait_start_pg_usecs.has_value());

  EXPECT_EQ(snap[1].txn_id, 1u);
  EXPECT_EQ(snap[1].table_id, 2u);
  EXPECT_TRUE(snap[1].granted);

  EXPECT_EQ(snap[2].txn_id, 1u);
  EXPECT_EQ(snap[2].table_id, 3u);
  EXPECT_TRUE(snap[2].granted);

  EXPECT_EQ(snap[3].txn_id, 2u);
  EXPECT_EQ(snap[3].table_id, 1u);
  EXPECT_EQ(snap[3].session_pid, 302u);
  EXPECT_FALSE(snap[3].granted);
  EXPECT_EQ(snap[3].mode, RowLockMode::SHARE);
  EXPECT_TRUE(snap[3].wait_start_pg_usecs.has_value());

  // Rollback to sp0 (depth 0): releases k2 & k3, downgrades k1 from X -> S,
  // and immediately wakes T2 to acquire SHARE on k1!
  lm.RollbackToSavepoint(1, 0);
  t2_waiter.join();
  lm.ReleaseAll(2);

  // sp0 remains active for repeated rollbacks: acquire k2 again, roll back to
  // sp0 again, then acquire k3 and ReleaseSavepoint(0) retaining k1(S) & k3(X).
  ASSERT_TRUE(
      lm.Acquire(1, 301, 2, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  lm.CommitStatement(1);
  lm.RollbackToSavepoint(1, 0);
  EXPECT_TRUE(
      lm.Acquire(2, 302, 2, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
          .ok());
  lm.ReleaseAll(2);

  ASSERT_TRUE(
      lm.Acquire(1, 301, 3, k3, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  lm.CommitStatement(1);
  lm.ReleaseSavepoint(1, 0);

  EXPECT_EQ(
      lm.Acquire(2, 302, 3, k3, RowLockMode::SHARE, LockWaitPolicy::NOWAIT)
          .status()
          .sql_state(),
      SqlState::LOCK_NOT_AVAILABLE);
  EXPECT_TRUE(
      lm.Acquire(2, 302, 1, k1, RowLockMode::SHARE, LockWaitPolicy::NOWAIT)
          .ok());

  lm.ReleaseAll(1);
  lm.ReleaseAll(2);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, CatalogLockTimeout55P03) {
  // Catalog SetLockManager / lock_manager wiring and LockManager RELATION
  // MDL lock_timeout (55P03) enforcement.
  {
    auto tmp = FreshTestDir("rocksql_catalog_lock_timeout_test");
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    LockManager lm;
    EXPECT_EQ(cat->lock_manager(), nullptr);
    cat->SetLockManager(&lm);
    EXPECT_EQ(cat->lock_manager(), &lm);

    const std::string mdl_key = LockManager::EncodeTableMdlKey("public", "t1");
    SessionActivity s1(1);
    SessionActivity s2(2);
    s1.BeginStatementExecution(0);
    ASSERT_TRUE(lm.Acquire(/*txn_id=*/10, /*session_pid=*/1, /*table_id=*/1,
                           mdl_key, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, &s1, 0,
                           LockResourceKind::RELATION)
                    .ok());

    s2.BeginStatementExecution(0);
    auto shared_timeout = lm.Acquire(
        /*txn_id=*/11, /*session_pid=*/2, /*table_id=*/1, mdl_key,
        RowLockMode::SHARE, LockWaitPolicy::BLOCK, &s2, /*lock_timeout_ms=*/25,
        LockResourceKind::RELATION);
    EXPECT_FALSE(shared_timeout.ok());
    EXPECT_EQ(shared_timeout.status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    s2.EndStatementExecution();

    lm.ReleaseAll(10);
    s1.EndStatementExecution();

    s1.BeginStatementExecution(0);
    ASSERT_TRUE(lm.Acquire(/*txn_id=*/12, /*session_pid=*/1, /*table_id=*/1,
                           mdl_key, RowLockMode::SHARE, LockWaitPolicy::BLOCK,
                           &s1, 0, LockResourceKind::RELATION)
                    .ok());

    s2.BeginStatementExecution(0);
    auto excl_timeout = lm.Acquire(
        /*txn_id=*/13, /*session_pid=*/2, /*table_id=*/1, mdl_key,
        RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK, &s2,
        /*lock_timeout_ms=*/25, LockResourceKind::RELATION);
    EXPECT_FALSE(excl_timeout.ok());
    EXPECT_EQ(excl_timeout.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);
    s2.EndStatementExecution();

    lm.ReleaseAll(12);
    s1.EndStatementExecution();
    std::filesystem::remove_all(tmp);
  }
}

TEST(LockManagerTest, TxnManagerPublishBeforeUnlockAndEpqHelpers) {
  auto tmp = FreshTestDir("rocksql_txn_lock_integration_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  ASSERT_NE(mgr.lock_manager(), nullptr);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);

  // Seed k1 = 100 at ts = 1.
  {
    auto init = mgr.Begin();
    ASSERT_TRUE(
        init->BufferPut(k1, MakeRowValue(100), WriteIntent::INSERT).ok());
    ASSERT_TRUE(init->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(init.get()).ok());
  }

  // 1. Publish-before-unlock invariant + READ COMMITTED EPQ floor:
  //    T1 locks k1 and updates 100 -> 110. T2 (READ_COMMITTED) blocks on k1.
  //    When T1 commits, T2 wakes up and MUST immediately observe T1's commit_ts
  //    via GetLatestCommittedRow() and commit 110 -> 120 cleanly via
  //    RecordReadCommittedConflictTs().
  {
    auto t1 = mgr.Begin(IsolationLevel::READ_COMMITTED);
    auto t2 = mgr.Begin(IsolationLevel::READ_COMMITTED);

    ASSERT_TRUE(
        t1->AcquireRowLock(k1, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    EXPECT_FALSE(t1->HasLocalWrite(k1).value());
    ASSERT_TRUE(
        t1->BufferPut(k1, MakeRowValue(110), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    EXPECT_TRUE(t1->HasLocalWrite(k1).value());

    Transaction::LatestCommittedRow t2_seen{};
    Status t2_commit_st = Status::Ok();
    std::atomic<bool> t2_waiting{false};

    std::thread t2_thread([&]() {
      t2_waiting.store(true, std::memory_order_release);
      auto lock_res = t2->AcquireRowLock(k1, 1, RowLockMode::EXCLUSIVE,
                                         LockWaitPolicy::BLOCK);
      ASSERT_TRUE(lock_res.ok());

      auto latest_res = t2->GetLatestCommittedRow(k1);
      ASSERT_TRUE(latest_res.ok());
      t2_seen = std::move(latest_res).value();

      ASSERT_TRUE(
          t2->RecordReadCommittedConflictTs(k1, t2_seen.commit_ts).ok());
      ASSERT_TRUE(
          t2->BufferPut(k1, MakeRowValue(120), WriteIntent::UPDATE_OR_DELETE)
              .ok());
      ASSERT_TRUE(t2->CommitStatement().ok());
      t2_commit_st = mgr.Commit(t2.get());
    });

    while (!t2_waiting.load(std::memory_order_acquire) ||
           mgr.lock_manager()->Snapshot().size() < 2u) {
      std::this_thread::yield();
    }

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
    t2_thread.join();

    EXPECT_TRUE(t2_seen.exists);
    EXPECT_FALSE(t2_seen.is_tombstone);
    EXPECT_EQ(t2_seen.commit_ts, 2u);
    EXPECT_EQ(t2_seen.value, MakeRowValue(110));
    EXPECT_TRUE(t2_commit_st.ok()) << t2_commit_st.message();

    auto verify = mgr.Begin();
    EXPECT_EQ(verify->Get(k1).value().value(), MakeRowValue(120));
    mgr.Abort(verify.get());
  }

  // 2. GetLatestCommittedRow detects post-snapshot tombstones and missing keys
  //    accurately (`probe` holds snapshot at ts=3 before `del` commits at ts=4).
  {
    auto probe = mgr.Begin();

    auto del = mgr.Begin();
    ASSERT_TRUE(del->BufferDelete(k1).ok());
    ASSERT_TRUE(del->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(del.get()).ok());

    auto latest_k1 = probe->GetLatestCommittedRow(k1);
    ASSERT_TRUE(latest_k1.ok());
    EXPECT_TRUE(latest_k1.value().exists);
    EXPECT_TRUE(latest_k1.value().is_tombstone);
    EXPECT_EQ(latest_k1.value().commit_ts, 4u);

    auto latest_k2 = probe->GetLatestCommittedRow(k2);
    ASSERT_TRUE(latest_k2.ok());
    EXPECT_FALSE(latest_k2.value().exists);
    mgr.Abort(probe.get());
  }

  // 3. Transaction Savepoint taken BEFORE any row lock keeps savepoint indices
  //    in lockstep with TxnWriteBuffer and releases post-savepoint locks cleanly;
  //    ~Transaction() RAII releases locks on un-committed transactions.
  {
    auto t = mgr.Begin();
    t->Savepoint("sp0");  // Created before any row lock!
    ASSERT_TRUE(
        t->AcquireRowLock(k1, 1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_EQ(mgr.lock_manager()->Snapshot().size(), 1u);

    ASSERT_TRUE(t->RollbackToSavepoint("sp0").ok());
    EXPECT_TRUE(mgr.lock_manager()->Snapshot().empty());

    ASSERT_TRUE(
        t->AcquireRowLock(k2, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 1u);

    // Read-only commit fast path (empty write_buffer_) still releases row locks!
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
    EXPECT_TRUE(mgr.lock_manager()->Snapshot().empty());
  }

  // 4. Write-free statement with RecordReadCommittedConflictTs does NOT leak
  //    overrides into subsequent statements, and RAII ~Transaction releases locks.
  {
    auto t1 = mgr.Begin(IsolationLevel::READ_COMMITTED);
    ASSERT_TRUE(t1->RecordReadCommittedConflictTs(k1, 999).ok());
    ASSERT_TRUE(
        t1->CommitStatement().ok());  // write_set empty -> clears override.

    // Concurrent writer commits k1 = 500 at commit_ts = 5.
    {
      auto w = mgr.Begin();
      ASSERT_TRUE(
          w->BufferPut(k1, MakeRowValue(500), WriteIntent::UPDATE_OR_DELETE)
              .ok());
      ASSERT_TRUE(w->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(w.get()).ok());
    }

    // Stmt 2 writes k1 without EPQ override -> uses t1's read_ts (4 < 5) -> 40001.
    ASSERT_TRUE(
        t1->BufferPut(k1, MakeRowValue(600), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    Status st = mgr.Commit(t1.get());
    EXPECT_EQ(st.sql_state(), SqlState::SERIALIZATION_FAILURE);

    ASSERT_TRUE(
        t1->AcquireRowLock(k2, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 1u);
  }
  // `t1` destroyed by RAII -> lock on k2 must be released immediately.
  EXPECT_TRUE(mgr.lock_manager()->Snapshot().empty());

  // 5. Transaction::RollbackStatement, ReleaseLastRowLockIfNew,
  //    ReleaseSavepoint, and TxnManager::Abort release locks appropriately.
  {
    auto t1 = mgr.Begin();
    ASSERT_TRUE(
        t1->AcquireRowLock(k1, 1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());

    // Uncommitted lock released via ReleaseLastRowLockIfNew.
    ASSERT_TRUE(
        t1->AcquireRowLock(k2, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 2u);
    t1->ReleaseLastRowLockIfNew(k2);
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 1u);

    // Uncommitted upgrade released via RollbackStatement.
    ASSERT_TRUE(
        t1->AcquireRowLock(k1, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        t1->AcquireRowLock(k2, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    t1->RollbackStatement();
    auto snap = mgr.lock_manager()->Snapshot();
    ASSERT_EQ(snap.size(), 1u);
    EXPECT_EQ(snap[0].mode, RowLockMode::SHARE);

    // Savepoint + upgrade + ReleaseSavepoint keeps upgraded lock until Abort.
    t1->Savepoint("s1");
    ASSERT_TRUE(
        t1->AcquireRowLock(k1, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(t1->ReleaseSavepoint("s1").ok());
    snap = mgr.lock_manager()->Snapshot();
    ASSERT_EQ(snap.size(), 1u);
    EXPECT_EQ(snap[0].mode, RowLockMode::EXCLUSIVE);

    mgr.Abort(t1.get());
    EXPECT_TRUE(mgr.lock_manager()->Snapshot().empty());
  }

  // 6. Dynamic blocker recomputation on wakeup: T1 holds k1(S) & T2 holds
  //    k1(S), T3 holds k2(X) and queues on k1(X) waiting on {T1, T2}. When
  //    T1 releases k1(S), T3 recomputes blockers -> {T2}; if T2 upgrades
  //    k1(S->X) and then requests k2(X), deadlock detection catches the cycle
  //    cleanly with 40P01 without hanging.
  {
    LockManager lm;
    ASSERT_TRUE(
        lm.Acquire(1, 11, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(2, 12, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(3, 13, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    std::atomic<bool> t3_deadlocked{false};
    std::thread t3([&]() {
      auto res = lm.Acquire(3, 13, 1, k1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK);
      if (!res.ok() &&
          res.status().sql_state() == SqlState::DEADLOCK_DETECTED) {
        t3_deadlocked.store(true, std::memory_order_release);
      } else {
        EXPECT_TRUE(res.ok()) << res.status().message();
      }
      lm.ReleaseAll(3);
    });

    while (lm.Snapshot().size() < 4u) {
      std::this_thread::yield();
    }

    // T1 releases k1(S), leaving T2 as sole holder; T3 wakes & updates its
    // wait_for[3] from {1, 2} to {2}.
    lm.ReleaseAll(1);
    ASSERT_TRUE(
        lm.Acquire(2, 12, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    auto r2_k2 =
        lm.Acquire(2, 12, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    if (!r2_k2.ok()) {
      EXPECT_EQ(r2_k2.status().sql_state(), SqlState::DEADLOCK_DETECTED);
      EXPECT_FALSE(t3_deadlocked.load(std::memory_order_acquire));
    } else {
      EXPECT_TRUE(t3_deadlocked.load(std::memory_order_acquire));
    }

    lm.ReleaseAll(2);
    t3.join();
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 7. CaptureUndoMark / RollbackToUndoMark self-join SKIP LOCKED safety:
  //    Row 1 locks (k1, k2). Row 2 captures mark, re-entrantly acquires k1 (no
  //    new undo entry), acquires k3, then rolls back to row 2's mark (releasing
  //    k3 while preserving row 1's k1 & k2, even with clamp at stmt_undo_mark).
  {
    auto t1 = mgr.Begin();
    ASSERT_TRUE(
        t1->AcquireRowLock(k1, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());

    // Row 1 inside stmt 2 locks k2(X).
    ASSERT_TRUE(
        t1->AcquireRowLock(k2, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    // Row 2 captures mark, re-entrantly locks k1(X) & k2(X), locks new k3(X),
    // then simulates SKIP LOCKED failure by rolling back to `row2_mark`.
    const size_t row2_mark = t1->CaptureLockUndoMark();
    ASSERT_TRUE(
        t1->AcquireRowLock(k1, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        t1->AcquireRowLock(k2, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    const std::string k3 = MakeRowKey(1, 3);
    ASSERT_TRUE(
        t1->AcquireRowLock(k3, 1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 3u);

    t1->RollbackLocksToMark(row2_mark);
    // k3 was released, while row 1's k2 and stmt 1's k1 stay locked!
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 2u);

    // Clamping at stmt_undo_mark: passing 0 never pops stmt 1's k1!
    t1->RollbackLocksToMark(0);
    EXPECT_EQ(mgr.lock_manager()->Snapshot().size(), 1u);

    auto t2 = mgr.Begin();
    EXPECT_EQ(
        t2->AcquireRowLock(k1, 1, RowLockMode::SHARE, LockWaitPolicy::NOWAIT)
            .status()
            .sql_state(),
        SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_TRUE(t2->AcquireRowLock(k3, 1, RowLockMode::EXCLUSIVE,
                                   LockWaitPolicy::NOWAIT)
                    .ok());
    mgr.Abort(t2.get());
    mgr.Abort(t1.get());
    EXPECT_TRUE(mgr.lock_manager()->Snapshot().empty());
  }

  std::filesystem::remove_all(tmp);
}

TEST(LockManagerTest, HasWaiterForHolderDirectTransitiveAndCleanup) {
  LockManager lm;
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);

  // T1 holds k1(SHARE) and k2(EXCLUSIVE).
  ASSERT_TRUE(
      lm.Acquire(1, 11, 1, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK).ok());
  ASSERT_TRUE(
      lm.Acquire(1, 11, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  EXPECT_FALSE(lm.HasWaiterForHolder(1));

  // T2 blocks on k1(EXCLUSIVE) waiting for T1.
  SessionActivity act2(12);
  act2.BeginStatementExecution(0);
  Status t2_st = Status::Ok();
  std::thread t2([&]() {
    auto res = lm.Acquire(2, 12, 1, k1, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, &act2);
    if (!res.ok()) {
      t2_st = res.status();
    }
  });

  while (lm.Snapshot().size() < 3u) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(lm.HasWaiterForHolder(1));
  EXPECT_FALSE(lm.HasWaiterForHolder(2));

  // T3 requests k1(SHARE): writer-fairness queues T3 behind T2(EXCLUSIVE), so
  // T3 is blocked directly by T2 (NOT T1), forming a 2-hop transitive path
  // `T3 -> T2 -> T1`!
  SessionActivity act3(13);
  act3.BeginStatementExecution(0);
  Status t3_st = Status::Ok();
  std::thread t3([&]() {
    auto res = lm.Acquire(3, 13, 1, k1, RowLockMode::SHARE,
                          LockWaitPolicy::BLOCK, &act3);
    if (!res.ok()) {
      t3_st = res.status();
    }
  });

  while (lm.Snapshot().size() < 4u) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(lm.HasWaiterForHolder(2));
  EXPECT_TRUE(lm.HasWaiterForHolder(1));

  // Cancelling T2 unblocks T3 into SHARE alongside T1; neither T2 nor T3 waits
  // on T1 anymore!
  act2.RequestCancel();
  t2.join();
  t3.join();
  act2.EndStatementExecution();
  act3.EndStatementExecution();
  EXPECT_EQ(t2_st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_TRUE(t3_st.ok()) << t3_st.message();
  EXPECT_FALSE(lm.HasWaiterForHolder(1));
  EXPECT_FALSE(lm.HasWaiterForHolder(2));
  lm.ReleaseAll(3);

  // Separate 2-hop chain across two distinct rows (`T3 -> T2 -> T1` via
  // `k2` and `k1`), verifying cleanup after `ReleaseAll(T1)`.
  lm.ReleaseAll(1);
  ASSERT_TRUE(
      lm.Acquire(1, 11, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  ASSERT_TRUE(
      lm.Acquire(2, 12, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());

  std::thread t2_wait([&]() {
    auto res =
        lm.Acquire(2, 12, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    EXPECT_TRUE(res.ok()) << res.status().message();
  });
  while (lm.Snapshot().size() < 3u) {
    std::this_thread::yield();
  }

  std::thread t3_wait([&]() {
    auto res =
        lm.Acquire(3, 13, 1, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
    EXPECT_TRUE(res.ok()) << res.status().message();
  });
  while (lm.Snapshot().size() < 4u) {
    std::this_thread::yield();
  }

  EXPECT_TRUE(lm.HasWaiterForHolder(1));
  EXPECT_TRUE(lm.HasWaiterForHolder(2));
  EXPECT_FALSE(lm.HasWaiterForHolder(3));

  lm.ReleaseAll(1);
  t2_wait.join();
  lm.ReleaseAll(2);
  t3_wait.join();
  lm.ReleaseAll(3);
  EXPECT_FALSE(lm.HasWaiterForHolder(1));
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, CrossLockRowVsMdlDeadlockAndCatalogRebindSafety) {
  auto tmp = FreshTestDir("rocksql_cross_lock_deadlock_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  const std::string tbl_key = LockManager::EncodeTableMdlKey("public", "t1");

  // Order 1: Waiter T2 holds RELATION SHARE and blocks on T1's row lock BEFORE
  // T1 requests RELATION EXCLUSIVE upgrade -> T1 immediately gets 40P01.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 1);
    constexpr uint64_t kT1 = 101;
    constexpr uint64_t kT2 = 102;

    SessionActivity a1(1);
    SessionActivity a2(2);
    a1.BeginStatementExecution(0);
    a2.BeginStatementExecution(0);

    ASSERT_TRUE(lm.Acquire(kT1, 1, 1, tbl_key, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, &a1, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(kT2, 2, 1, tbl_key, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, &a2, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(
        lm.Acquire(kT1, 1, 1, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
            .ok());

    std::atomic<bool> t2_acquired{false};
    std::thread t2([&]() {
      auto res = lm.Acquire(kT2, 2, 1, k1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, &a2);
      EXPECT_TRUE(res.ok()) << res.status().message();
      t2_acquired.store(res.ok(), std::memory_order_release);
      lm.ReleaseAll(kT2);
    });

    while (!lm.HasWaiterOnKey(k1)) {
      std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto upg_res = lm.Acquire(kT1, 1, 1, tbl_key, RowLockMode::EXCLUSIVE,
                              LockWaitPolicy::BLOCK, &a1, 10'000,
                              LockResourceKind::RELATION);
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(upg_res.ok());
    EXPECT_EQ(upg_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(1000));

    // Simulate T1 rolling back after 40P01: release all locks so T2 unblocks.
    lm.ReleaseAll(kT1);
    t2.join();
    EXPECT_TRUE(t2_acquired.load(std::memory_order_acquire));
    EXPECT_TRUE(lm.Snapshot().empty());

    a1.EndStatementExecution();
    a2.EndStatementExecution();
  }

  // Order 2: T1 requests RELATION EXCLUSIVE FIRST (blocking on T2's RELATION
  // SHARE); T2 THEN requests TUPLE EXCLUSIVE on T1's row lock -> T2 detects the
  // unified WFG cycle immediately with 40P01, releases RELATION SHARE, and T1
  // acquires RELATION EXCLUSIVE cleanly.
  {
    LockManager lm;
    const std::string k1 = MakeRowKey(1, 2);
    constexpr uint64_t kT1 = 201;
    constexpr uint64_t kT2 = 202;

    SessionActivity a1(11);
    SessionActivity a2(12);
    a1.BeginStatementExecution(0);
    a2.BeginStatementExecution(0);

    ASSERT_TRUE(lm.Acquire(kT1, 11, 1, tbl_key, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, &a1, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(kT2, 12, 1, tbl_key, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, &a2, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(kT1, 11, 1, k1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK)
                    .ok());

    Status t1_upg_st = Status::Ok();
    std::thread t1([&]() {
      auto res = lm.Acquire(kT1, 11, 1, tbl_key, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, &a1, 10'000,
                            LockResourceKind::RELATION);
      if (!res.ok()) {
        t1_upg_st = res.status();
      }
    });

    while (!lm.HasWaiterOnKey(tbl_key)) {
      std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto t2_res = lm.Acquire(kT2, 12, 1, k1, RowLockMode::EXCLUSIVE,
                             LockWaitPolicy::BLOCK, &a2);
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(t2_res.ok());
    EXPECT_EQ(t2_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(1000));

    lm.ReleaseAll(kT2);
    t1.join();
    EXPECT_TRUE(t1_upg_st.ok()) << t1_upg_st.message();
    lm.ReleaseAll(kT1);
    EXPECT_TRUE(lm.Snapshot().empty());

    a1.EndStatementExecution();
    a2.EndStatementExecution();
  }

  // Out-of-order destruction & rebinding safety: destroying an attached
  // `LockManager` BEFORE `Catalog`, rebinding via `SetLockManager(&lm2)`, and
  // clearing via `SetLockManager(nullptr)` (or leaving `lm2` destroyed first)
  // must never dereference a dangling `LockManager*`.
  {
    auto cat = Catalog::Load(eng.get(), false).value();
    auto lm1 = std::make_unique<LockManager>();
    cat->SetLockManager(lm1.get());
    EXPECT_EQ(cat->lock_manager(), lm1.get());
    lm1.reset();  // Destroy `lm1` while `cat` still points to it.

    auto lm2 = std::make_unique<LockManager>();
    cat->SetLockManager(lm2.get());
    EXPECT_EQ(cat->lock_manager(), lm2.get());
    cat->SetLockManager(nullptr);
    EXPECT_EQ(cat->lock_manager(), nullptr);

    cat->SetLockManager(lm2.get());
    lm2.reset();  // Destroy `lm2` before `cat` tears down.
  }

  std::filesystem::remove_all(tmp);
}

TEST(LockManagerTest,
     MdlKeysAreDisjointFromTupleKeysAndUpgradeTableIdInSnapshot) {
  LockManager lm;

  const std::string tbl_key = LockManager::EncodeTableMdlKey("public", "t1");
  const std::string idx_key = LockManager::EncodeIndexMdlKey("public", "t1");
  const std::string row_key = MakeRowKey(1, 1);
  const std::string idx_data_prefix = KeyCodec::EncodeIndexPrefix(1, 1);

  // Leading '\0' keeps MDL keys disjoint from 0x01 table keys and 0x02 index
  // keys, while distinct prefixes and NUL delimiter avoid table/index and
  // schema/name boundary collisions.
  ASSERT_FALSE(tbl_key.empty());
  ASSERT_FALSE(idx_key.empty());
  EXPECT_EQ(tbl_key[0], '\0');
  EXPECT_EQ(idx_key[0], '\0');
  EXPECT_NE(tbl_key, idx_key);
  EXPECT_NE(tbl_key, row_key);
  EXPECT_NE(tbl_key, idx_data_prefix);
  EXPECT_NE(LockManager::EncodeTableMdlKey("a:b", "c"),
            LockManager::EncodeTableMdlKey("a", "b:c"));

  // Holding an EXCLUSIVE row lock on `row_key` must never block an EXCLUSIVE
  // RELATION MDL lock (or vice versa) across different transactions.
  ASSERT_TRUE(lm.Acquire(1, 101, 1, row_key, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 1, tbl_key, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  lm.ReleaseAll(1);
  lm.ReleaseAll(2);

  // `table_id` upgrades `0 -> non-zero` when a subsequent holder grants with a
  // known `table_id` (and also on re-entrant acquisition).
  ASSERT_TRUE(lm.Acquire(1, 101, /*table_id=*/0, tbl_key, RowLockMode::SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 1u);
    EXPECT_EQ(snap[0].kind, LockResourceKind::RELATION);
    EXPECT_EQ(snap[0].table_id, 0u);
    EXPECT_EQ(snap[0].txn_id, 1u);
    EXPECT_EQ(snap[0].mode, RowLockMode::SHARE);
    EXPECT_TRUE(snap[0].granted);
  }

  ASSERT_TRUE(lm.Acquire(2, 102, /*table_id=*/42, tbl_key, RowLockMode::SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 2u);
    EXPECT_EQ(snap[0].table_id, 42u);
    EXPECT_EQ(snap[1].table_id, 42u);
  }

  // Test HasWaiterOnKey and deterministic Snapshot() ordering by
  // `(txn_id, kind, table_id, !granted)`.
  EXPECT_FALSE(lm.HasWaiterOnKey(tbl_key));
  lm.ReleaseAll(2);

  const std::string tbl_key2 = LockManager::EncodeTableMdlKey("public", "t2");
  const std::string idx_key2 = LockManager::EncodeIndexMdlKey("public", "idx2");
  const std::string row_key2 = MakeRowKey(9, 1);

  // Acquire locks in scrambled order across txn_id 1 & 2 and all 3 resource
  // kinds. Note txn 2 holds RELATION(table_id=42) on `tbl_key2` and waits on
  // RELATION(table_id=42) on `tbl_key` (held by txn 1) so both granted=true and
  // granted=false share `(txn_id=2, kind=RELATION, table_id=42)`.
  ASSERT_TRUE(lm.Acquire(1, 101, 10, idx_key2, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(1, 101, 5, row_key2, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::TUPLE)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 20, idx_key, RowLockMode::SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 42, tbl_key2, RowLockMode::SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 3, row_key, RowLockMode::SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::TUPLE)
                  .ok());

  std::thread t2_waiter([&]() {
    auto res = lm.Acquire(2, 102, 42, tbl_key, RowLockMode::EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 0,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok()) << res.status().message();
  });

  while (!lm.HasWaiterOnKey(tbl_key)) {
    std::this_thread::yield();
  }

  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 7u);

    // txn_id = 1: TUPLE(5), RELATION(42), OBJECT(10)
    EXPECT_EQ(snap[0].txn_id, 1u);
    EXPECT_EQ(snap[0].kind, LockResourceKind::TUPLE);
    EXPECT_EQ(snap[0].table_id, 5u);
    EXPECT_TRUE(snap[0].granted);

    EXPECT_EQ(snap[1].txn_id, 1u);
    EXPECT_EQ(snap[1].kind, LockResourceKind::RELATION);
    EXPECT_EQ(snap[1].table_id, 42u);
    EXPECT_TRUE(snap[1].granted);

    EXPECT_EQ(snap[2].txn_id, 1u);
    EXPECT_EQ(snap[2].kind, LockResourceKind::OBJECT);
    EXPECT_EQ(snap[2].table_id, 10u);
    EXPECT_TRUE(snap[2].granted);

    // txn_id = 2: TUPLE(3), RELATION(42, granted=true), RELATION(42, granted=false), OBJECT(20)
    EXPECT_EQ(snap[3].txn_id, 2u);
    EXPECT_EQ(snap[3].kind, LockResourceKind::TUPLE);
    EXPECT_EQ(snap[3].table_id, 3u);
    EXPECT_TRUE(snap[3].granted);

    EXPECT_EQ(snap[4].txn_id, 2u);
    EXPECT_EQ(snap[4].kind, LockResourceKind::RELATION);
    EXPECT_EQ(snap[4].table_id, 42u);
    EXPECT_TRUE(snap[4].granted);

    EXPECT_EQ(snap[5].txn_id, 2u);
    EXPECT_EQ(snap[5].kind, LockResourceKind::RELATION);
    EXPECT_EQ(snap[5].table_id, 42u);
    EXPECT_FALSE(snap[5].granted);

    EXPECT_EQ(snap[6].txn_id, 2u);
    EXPECT_EQ(snap[6].kind, LockResourceKind::OBJECT);
    EXPECT_EQ(snap[6].table_id, 20u);
    EXPECT_TRUE(snap[6].granted);
  }

  lm.ReleaseAll(1);
  t2_waiter.join();
  EXPECT_FALSE(lm.HasWaiterOnKey(tbl_key));
  lm.ReleaseAll(2);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, MdlAbBaCrossTableAndDualUpgradeDeadlocks) {
  const std::string k_t1 = LockManager::EncodeTableMdlKey("public", "t1");
  const std::string k_t2 = LockManager::EncodeTableMdlKey("public", "t2");
  const std::string k_idx = LockManager::EncodeIndexMdlKey("public", "idx1");
  const std::string row1 = MakeRowKey(1, 1);

  // 1. Classic AB-BA cross-table MDL cycle (40P01).
  {
    LockManager lm;
    ASSERT_TRUE(lm.Acquire(1, 11, 1, k_t1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(2, 12, 2, k_t2, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());

    std::thread t1([&]() {
      auto res =
          lm.Acquire(1, 11, 2, k_t2, RowLockMode::SHARE, LockWaitPolicy::BLOCK,
                     nullptr, 0, LockResourceKind::RELATION);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });

    while (!lm.HasWaiterOnKey(k_t2)) {
      std::this_thread::yield();
    }

    auto r2 =
        lm.Acquire(2, 12, 1, k_t1, RowLockMode::SHARE, LockWaitPolicy::BLOCK,
                   nullptr, 0, LockResourceKind::RELATION);
    EXPECT_FALSE(r2.ok());
    EXPECT_EQ(r2.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. Same-table dual SHARE -> EXCLUSIVE MDL upgrade deadlock (40P01).
  {
    LockManager lm;
    ASSERT_TRUE(lm.Acquire(1, 11, 1, k_t1, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(2, 12, 1, k_t1, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());

    std::thread t1([&]() {
      auto res = lm.Acquire(1, 11, 1, k_t1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, nullptr, 0,
                            LockResourceKind::RELATION);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });

    while (!lm.HasWaiterOnKey(k_t1)) {
      std::this_thread::yield();
    }

    auto r2 = lm.Acquire(2, 12, 1, k_t1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION);
    EXPECT_FALSE(r2.ok());
    EXPECT_EQ(r2.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 3. 2-hop MDL <-> RowLock mixed cycle (40P01):
  //    T1 holds k_t1(SHARE) & waits on row1(X) held by T2;
  //    T2 requests k_t1(EXCLUSIVE) -> 40P01.
  {
    LockManager lm;
    ASSERT_TRUE(lm.Acquire(1, 11, 1, k_t1, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(2, 12, 1, row1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::TUPLE)
                    .ok());

    std::thread t1([&]() {
      auto res = lm.Acquire(1, 11, 1, row1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, nullptr, 0,
                            LockResourceKind::TUPLE);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });

    while (!lm.HasWaiterOnKey(row1)) {
      std::this_thread::yield();
    }

    auto r2 = lm.Acquire(2, 12, 1, k_t1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION);
    EXPECT_FALSE(r2.ok());
    EXPECT_EQ(r2.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 4. 3-hop MDL <-> RowLock <-> OBJECT mixed cycle (40P01):
  //    T1 holds k_t1(S) -> waits on row1(X) held by T2;
  //    T2 holds row1(X) -> waits on k_idx(X) held by T3;
  //    T3 holds k_idx(X) -> requests k_t1(X) -> 40P01.
  {
    LockManager lm;
    ASSERT_TRUE(lm.Acquire(1, 11, 1, k_t1, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(2, 12, 1, row1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::TUPLE)
                    .ok());
    ASSERT_TRUE(lm.Acquire(3, 13, 1, k_idx, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::OBJECT)
                    .ok());

    std::thread t1([&]() {
      auto res = lm.Acquire(1, 11, 1, row1, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, nullptr, 0,
                            LockResourceKind::TUPLE);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });
    std::thread t2([&]() {
      auto res = lm.Acquire(2, 12, 1, k_idx, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, nullptr, 0,
                            LockResourceKind::OBJECT);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });

    while (!lm.HasWaiterOnKey(row1) || !lm.HasWaiterOnKey(k_idx)) {
      std::this_thread::yield();
    }

    auto r3 = lm.Acquire(3, 13, 1, k_t1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION);
    EXPECT_FALSE(r3.ok());
    EXPECT_EQ(r3.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    lm.ReleaseAll(3);
    t2.join();
    lm.ReleaseAll(2);
    t1.join();
    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }
}

TEST(
    LockManagerTest,
    MdlSavepointRollbackReleasesPostSavepointMdlAndPgLocksRendersRelationModes) {
  const std::string k_t1 = LockManager::EncodeTableMdlKey("public", "t1");
  const std::string k_t2 = LockManager::EncodeTableMdlKey("public", "t2");
  const std::string k_idx = LockManager::EncodeIndexMdlKey("public", "idx1");

  // 1. Savepoint / RollbackToSavepoint releases post-savepoint
  //    AccessExclusiveLock while retaining pre-savepoint AccessShareLock.
  {
    LockManager lm;
    ASSERT_TRUE(lm.Acquire(1, 101, 1, k_t1, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    lm.CommitStatement(1);

    lm.Savepoint(1);
    ASSERT_TRUE(lm.Acquire(1, 101, 1, k_t1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(1, 101, 2, k_t2, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(1, 101, 1, k_idx, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::OBJECT)
                    .ok());
    lm.CommitStatement(1);

    EXPECT_EQ(
        lm.Acquire(2, 102, 1, k_t1, RowLockMode::SHARE, LockWaitPolicy::NOWAIT,
                   nullptr, 0, LockResourceKind::RELATION)
            .status()
            .sql_state(),
        SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_EQ(
        lm.Acquire(2, 102, 2, k_t2, RowLockMode::SHARE, LockWaitPolicy::NOWAIT,
                   nullptr, 0, LockResourceKind::RELATION)
            .status()
            .sql_state(),
        SqlState::LOCK_NOT_AVAILABLE);

    lm.RollbackToSavepoint(1, 0);

    // Post-savepoint locks (`k_t2`, `k_idx`) are completely released.
    ASSERT_TRUE(lm.Acquire(2, 102, 2, k_t2, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::NOWAIT, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(2, 102, 1, k_idx, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::NOWAIT, nullptr, 0,
                           LockResourceKind::OBJECT)
                    .ok());
    lm.ReleaseAll(2);

    // Pre-savepoint `k_t1` downgraded to SHARE: T2 can SHARE, cannot EXCLUSIVE.
    ASSERT_TRUE(lm.Acquire(2, 102, 1, k_t1, RowLockMode::SHARE,
                           LockWaitPolicy::NOWAIT, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    lm.ReleaseAll(2);
    EXPECT_EQ(lm.Acquire(2, 102, 1, k_t1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT, nullptr, 0,
                         LockResourceKind::RELATION)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. MaterializeVirtualTableRows on `pg_locks` renders TUPLE, RELATION
  //    (including NULL relation when table_id == 0), and OBJECT locks.
  {
    auto tmp = FreshTestDir("rocksql_pg_locks_mdl_render_test");
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();
    LockManager lm;
    cat->SetLockManager(&lm);

    const std::string row_key = MakeRowKey(3, 1);
    const std::string k_pending =
        LockManager::EncodeTableMdlKey("public", "pending_tbl");
    const std::string k_live =
        LockManager::EncodeTableMdlKey("public", "live_tbl");

    ASSERT_TRUE(lm.Acquire(10, 101, 3, row_key, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::TUPLE)
                    .ok());
    ASSERT_TRUE(lm.Acquire(11, 102, 0, k_pending, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(12, 103, 7, k_live, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    ASSERT_TRUE(lm.Acquire(13, 0, 7, k_idx, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::OBJECT)
                    .ok());

    std::thread waiter([&]() {
      auto res = lm.Acquire(14, 105, 7, k_live, RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK, nullptr, 0,
                            LockResourceKind::RELATION);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });

    while (!lm.HasWaiterOnKey(k_live)) {
      std::this_thread::yield();
    }

    const VirtualTable* pg_locks = LookupVirtualCatalogTable("pg_locks");
    ASSERT_NE(pg_locks, nullptr);
    std::vector<uint32_t> full_proj(pg_locks->columns.size());
    std::iota(full_proj.begin(), full_proj.end(), 0u);

    auto rows = MaterializeVirtualTableRows(pg_locks, cat->View(), full_proj);
    ASSERT_EQ(rows.size(), 5u);

    // txn 10: TUPLE
    EXPECT_EQ(rows[0][0].GetText(), "tuple");
    EXPECT_EQ(rows[0][2].GetInt8(), PgTableOid(3));
    EXPECT_EQ(rows[0][3].GetInt8(), 10);
    EXPECT_EQ(rows[0][5].GetText(), "ExclusiveLock");
    EXPECT_TRUE(rows[0][6].GetBool());

    // txn 11: RELATION with table_id == 0 -> relation is NULL
    EXPECT_EQ(rows[1][0].GetText(), "relation");
    EXPECT_TRUE(rows[1][2].IsNull());
    EXPECT_EQ(rows[1][3].GetInt8(), 11);
    EXPECT_EQ(rows[1][5].GetText(), "AccessExclusiveLock");
    EXPECT_TRUE(rows[1][6].GetBool());

    // txn 12: RELATION with table_id == 7 -> AccessShareLock
    EXPECT_EQ(rows[2][0].GetText(), "relation");
    EXPECT_EQ(rows[2][2].GetInt8(), PgTableOid(7));
    EXPECT_EQ(rows[2][3].GetInt8(), 12);
    EXPECT_EQ(rows[2][5].GetText(), "AccessShareLock");
    EXPECT_TRUE(rows[2][6].GetBool());

    // txn 13: OBJECT with table_id == 7 -> AccessExclusiveLock
    EXPECT_EQ(rows[3][0].GetText(), "object");
    EXPECT_EQ(rows[3][2].GetInt8(), PgTableOid(7));
    EXPECT_EQ(rows[3][3].GetInt8(), 13);
    EXPECT_TRUE(rows[3][4].IsNull());
    EXPECT_EQ(rows[3][5].GetText(), "AccessExclusiveLock");
    EXPECT_TRUE(rows[3][6].GetBool());

    // txn 14: waiting RELATION -> AccessExclusiveLock, granted = false
    EXPECT_EQ(rows[4][0].GetText(), "relation");
    EXPECT_EQ(rows[4][2].GetInt8(), PgTableOid(7));
    EXPECT_EQ(rows[4][3].GetInt8(), 14);
    EXPECT_EQ(rows[4][5].GetText(), "AccessExclusiveLock");
    EXPECT_FALSE(rows[4][6].GetBool());
    EXPECT_FALSE(rows[4][7].IsNull());

    lm.ReleaseAll(12);
    waiter.join();
    lm.ReleaseAll(10);
    lm.ReleaseAll(11);
    lm.ReleaseAll(13);
    lm.ReleaseAll(14);
    std::filesystem::remove_all(tmp);
  }
}

TEST(LockManagerTest, PerShardSnapshotConcurrentWithMultiThreadedLockChurn) {
  LockManager lm;
  std::atomic<bool> stop{false};

  // Spawn 4 worker threads rapidly acquiring/releasing disjoint locks across
  // all 64 shards while a reader thread repeatedly invokes `Snapshot()`.
  std::vector<std::thread> workers;
  for (int w = 0; w < 4; ++w) {
    workers.emplace_back([&, w]() {
      const uint64_t base_txn = static_cast<uint64_t>(w + 1) * 10000ULL;
      for (int iter = 0; iter < 400; ++iter) {
        const uint64_t tid = base_txn + static_cast<uint64_t>(iter);
        const std::string k1 = MakeRowKey(1, w * 1000 + (iter % 128));
        const std::string k2 = MakeRowKey(2, w * 1000 + ((iter + 37) % 128));
        ASSERT_TRUE(lm.Acquire(tid, static_cast<uint32_t>(w + 1), 1, k1,
                               RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
                        .ok());
        ASSERT_TRUE(lm.Acquire(tid, static_cast<uint32_t>(w + 1), 2, k2,
                               RowLockMode::SHARE, LockWaitPolicy::NOWAIT)
                        .ok());
        lm.ReleaseAll(tid);
      }
    });
  }

  size_t snapshots_taken = 0;
  std::thread reader([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      auto snap = lm.Snapshot();
      for (const auto& entry : snap) {
        EXPECT_TRUE(entry.granted);
        EXPECT_TRUE(entry.table_id == 1u || entry.table_id == 2u);
      }
      ++snapshots_taken;
    }
  });

  for (auto& t : workers) {
    t.join();
  }
  stop.store(true, std::memory_order_release);
  reader.join();

  EXPECT_GT(snapshots_taken, 0u);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, FastPathWeakMdlAcquireSnapshotReleaseAndSlotOverflow) {
  LockManager lm;

  // Verify `EncodeTableDataLockKey` / `IsTableDataLockKey` namespace
  // disjointness from KV row/index keys and `"\x00mdl:..."` keys.
  const std::string data_key = LockManager::EncodeTableDataLockKey(42);
  const std::string mdl_key = LockManager::EncodeTableMdlKey("public", "t42");
  const std::string row_key = MakeRowKey(42, 1);
  EXPECT_TRUE(LockManager::IsTableDataLockKey(data_key));
  EXPECT_FALSE(LockManager::IsTableDataLockKey(mdl_key));
  EXPECT_FALSE(LockManager::IsTableDataLockKey(row_key));
  EXPECT_NE(data_key, mdl_key);
  EXPECT_NE(data_key, row_key);
  EXPECT_NE(LockManager::EncodeTableDataLockKey(1),
            LockManager::EncodeTableDataLockKey(2));

  // Weak RELATION MDLs (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) hit the fast path
  // with zero `KeyShard` transfers and still surface accurately in Snapshot().
  ASSERT_TRUE(lm.Acquire(1, 101, 10, mdl_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 10, mdl_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  auto st = lm.GetStats();
  EXPECT_EQ(st.fast_path_acquires, 2u);
  EXPECT_EQ(st.fast_path_transfers, 0u);

  // Re-entrant upgrade `ACCESS_SHARE -> ROW_EXCLUSIVE` inside fast path and
  // savepoint downgrade back to `ACCESS_SHARE`.
  lm.CommitStatement(1);
  lm.Savepoint(1);
  ASSERT_TRUE(lm.Acquire(1, 101, 10, mdl_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, 3u);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 0u);

  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 2u);
    EXPECT_EQ(snap[0].txn_id, 1u);
    EXPECT_EQ(snap[0].mode, RowLockMode::ROW_EXCLUSIVE);
    EXPECT_EQ(snap[0].kind, LockResourceKind::RELATION);
    EXPECT_TRUE(snap[0].granted);
    EXPECT_EQ(snap[1].txn_id, 2u);
    EXPECT_EQ(snap[1].mode, RowLockMode::ROW_EXCLUSIVE);
    EXPECT_TRUE(snap[1].granted);
  }

  lm.RollbackToSavepoint(1, 0);
  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 2u);
    EXPECT_EQ(snap[0].txn_id, 1u);
    EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_SHARE);
  }

  // Overflow past `kFastPathSlots` (16): tables 1..16 use fast path, tables
  // 17..20 overflow cleanly to `KeyShard` and all 20 appear in Snapshot().
  const uint64_t fp_before = lm.GetStats().fast_path_acquires;
  for (uint32_t i = 1; i <= 20; ++i) {
    const std::string k =
        LockManager::EncodeTableMdlKey("public", "fp_tbl_" + std::to_string(i));
    ASSERT_TRUE(lm.Acquire(3, 103, 100 + i, k, RowLockMode::ACCESS_SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
  }
  EXPECT_EQ(lm.GetStats().fast_path_acquires - fp_before,
            LockManager::kFastPathSlots);
  EXPECT_EQ(lm.Snapshot().size(), 22u);

  lm.ReleaseAll(1);
  lm.ReleaseAll(2);
  lm.ReleaseAll(3);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest,
     StrongMdlLazyTransfersFastPathBlocksAndDetectsCrossLayerDeadlocks) {
  LockManager lm;
  const std::string k_t1 = LockManager::EncodeTableMdlKey("public", "t1");
  const std::string k_t2 = LockManager::EncodeTableMdlKey("public", "t2");
  const std::string row1 = MakeRowKey(1, 1);

  // 1. T1 acquires weak ROW_EXCLUSIVE on fast path. T2 requests SHARE_LOCK
  //    (strong) -> transfers T1's fast-path lock to KeyShard and blocks.
  ASSERT_TRUE(lm.Acquire(1, 101, 1, k_t1, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, 1u);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 0u);

  // NOWAIT SHARE_LOCK fails 55P03 after transferring T1, and restores
  // `strong_lock_counts_` so subsequent weak MDLs still use the fast path!
  auto nowait_share = lm.Acquire(2, 102, 1, k_t1, RowLockMode::SHARE_LOCK,
                                 LockWaitPolicy::NOWAIT, nullptr, 0,
                                 LockResourceKind::RELATION);
  EXPECT_FALSE(nowait_share.ok());
  EXPECT_EQ(nowait_share.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 1u);

  // Another weak locker T3 on `k_t1` takes the fast path again once T2's
  // failed strong attempt decremented `strong_lock_counts_`.
  ASSERT_TRUE(lm.Acquire(3, 103, 1, k_t1, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, 2u);

  // SHARE_ROW_EXCLUSIVE blocks behind T1(ROW_EXCLUSIVE) and transfers T3.
  std::atomic<bool> t2_done{false};
  std::thread t2_sre([&]() {
    auto res = lm.Acquire(2, 102, 1, k_t1, RowLockMode::SHARE_ROW_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 0,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok()) << res.status().message();
    t2_done.store(true, std::memory_order_release);
  });

  while (!lm.HasWaiterOnKey(k_t1)) {
    std::this_thread::yield();
  }
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 2u);
  EXPECT_FALSE(t2_done.load(std::memory_order_acquire));

  // Release T1: SHARE_ROW_EXCLUSIVE is compatible with T3's ACCESS_SHARE, so
  // T2 grants immediately!
  lm.ReleaseAll(1);
  t2_sre.join();
  EXPECT_TRUE(t2_done.load(std::memory_order_acquire));

  // Savepoint downgrade of strong ACCESS_EXCLUSIVE -> weak ACCESS_SHARE must
  // decrement `strong_lock_counts_` so fast path resumes afterward.
  lm.ReleaseAll(2);
  lm.ReleaseAll(3);
  ASSERT_TRUE(lm.Acquire(4, 104, 2, k_t2, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  lm.CommitStatement(4);
  lm.Savepoint(4);
  ASSERT_TRUE(lm.Acquire(4, 104, 2, k_t2, RowLockMode::ACCESS_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  lm.RollbackToSavepoint(4, 0);

  const uint64_t fp_before_t5 = lm.GetStats().fast_path_acquires;
  ASSERT_TRUE(lm.Acquire(5, 105, 2, k_t2, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, fp_before_t5 + 1);
  lm.ReleaseAll(4);
  lm.ReleaseAll(5);

  // 2. Cross-layer deadlock: T1 holds fast-path ACCESS_SHARE on `k_t1`, T2
  //    holds EXCLUSIVE on `row1`; T1 waits on `row1`, then T2 requests strong
  //    ACCESS_EXCLUSIVE on `k_t1` -> transfers T1's fast-path lock -> 40P01!
  ASSERT_TRUE(lm.Acquire(10, 210, 1, k_t1, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(11, 211, 1, row1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::TUPLE)
                  .ok());

  std::thread t10([&]() {
    auto res =
        lm.Acquire(10, 210, 1, row1, RowLockMode::EXCLUSIVE,
                   LockWaitPolicy::BLOCK, nullptr, 0, LockResourceKind::TUPLE);
    EXPECT_TRUE(res.ok()) << res.status().message();
  });

  while (!lm.HasWaiterOnKey(row1)) {
    std::this_thread::yield();
  }

  auto dead =
      lm.Acquire(11, 211, 1, k_t1, RowLockMode::ACCESS_EXCLUSIVE,
                 LockWaitPolicy::BLOCK, nullptr, 0, LockResourceKind::RELATION);
  EXPECT_FALSE(dead.ok());
  EXPECT_EQ(dead.status().sql_state(), SqlState::DEADLOCK_DETECTED);

  lm.ReleaseAll(11);
  t10.join();
  lm.ReleaseAll(10);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest,
     RowLockMemoryAccountingReturnsToZeroAcrossAllReleaseAndRollbackPaths) {
  LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 100});
  const std::string k1 = MakeRowKey(10, 1);
  const std::string k2 = MakeRowKey(10, 2);
  const std::string k3 = MakeRowKey(10, 3);
  const std::string k4 = MakeRowKey(10, 4);

  // Acquire k1 (SHARE), upgrade k1 (EXCLUSIVE) -> count stays 1!
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
          .ok());
  const auto s1 = lm.GetStats();
  EXPECT_EQ(s1.row_lock_count, 1u);
  EXPECT_GT(s1.row_lock_memory_bytes, 0u);

  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  EXPECT_EQ(lm.GetStats().row_lock_count, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, s1.row_lock_memory_bytes);
  lm.CommitStatement(1);

  // RollbackStatement unwinds k2 cleanly.
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k2, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  EXPECT_EQ(lm.GetStats().row_lock_count, 2u);
  lm.RollbackStatement(1);
  EXPECT_EQ(lm.GetStats().row_lock_count, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, s1.row_lock_memory_bytes);

  // Savepoint + RollbackToSavepoint unwinds k2 & k3 cleanly.
  lm.Savepoint(1);
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k2, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
          .ok());
  lm.CommitStatement(1);
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k3, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  EXPECT_EQ(lm.GetStats().row_lock_count, 3u);
  lm.RollbackToSavepoint(1, 0);
  EXPECT_EQ(lm.GetStats().row_lock_count, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, s1.row_lock_memory_bytes);

  // CaptureUndoMark + RollbackToUndoMark unwinds k3 & k4 cleanly.
  const size_t mark = lm.CaptureUndoMark(1);
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k3, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k4, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
          .ok());
  EXPECT_EQ(lm.GetStats().row_lock_count, 3u);
  lm.RollbackToUndoMark(1, mark);
  EXPECT_EQ(lm.GetStats().row_lock_count, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, s1.row_lock_memory_bytes);

  // RollbackUncommittedLock unwinds k4 cleanly.
  ASSERT_TRUE(
      lm.Acquire(1, 101, 10, k4, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
          .ok());
  EXPECT_EQ(lm.GetStats().row_lock_count, 2u);
  lm.RollbackUncommittedLock(1, k4);
  EXPECT_EQ(lm.GetStats().row_lock_count, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, s1.row_lock_memory_bytes);

  // Contended NOWAIT & SKIP_LOCKED from T2 must not leak row_lock_count.
  EXPECT_EQ(
      lm.Acquire(2, 102, 10, k1, RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
          .status()
          .sql_state(),
      SqlState::LOCK_NOT_AVAILABLE);
  EXPECT_EQ(lm.Acquire(2, 102, 10, k1, RowLockMode::EXCLUSIVE,
                       LockWaitPolicy::SKIP_LOCKED)
                .value(),
            LockAcquireOutcome::SKIPPED);
  EXPECT_EQ(lm.GetStats().row_lock_count, 1u);

  lm.ReleaseAll(1);
  EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest,
     UncontendedWriteAndReadEscalationFreesMemoryServesO1AndDetectsDeadlocks) {
  // 1. Write row-lock escalation -> ACCESS_EXCLUSIVE on table data lock.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 8});
    for (int i = 1; i <= 7; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_count, 7u);
    EXPECT_GT(lm.GetStats().row_lock_memory_bytes, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 0u);
    // Un-escalated internal intent lock MUST stay hidden from Snapshot().
    EXPECT_EQ(lm.Snapshot().size(), 7u);

    // 8th tuple triggers uncontended escalation -> frees all 8 tuple locks!
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 8),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    const auto st = lm.GetStats();
    EXPECT_EQ(st.row_lock_escalations, 1u);
    EXPECT_EQ(st.row_lock_escalation_skips, 0u);
    EXPECT_EQ(st.row_lock_count, 0u);
    EXPECT_EQ(st.row_lock_memory_bytes, 0u);

    // Escalated table data lock surfaces cleanly in Snapshot().
    {
      auto snap = lm.Snapshot();
      ASSERT_EQ(snap.size(), 1u);
      EXPECT_EQ(snap[0].txn_id, 1u);
      EXPECT_EQ(snap[0].table_id, 10u);
      EXPECT_EQ(snap[0].kind, LockResourceKind::RELATION);
      EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_EXCLUSIVE);
      EXPECT_TRUE(snap[0].granted);
    }

    // Subsequent 100 row locks (both EXCLUSIVE and SHARE) serve in O(1) with
    // zero additional tuple memory!
    for (int i = 9; i <= 108; ++i) {
      ASSERT_TRUE(
          lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                     (i % 2 == 0) ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE,
                     LockWaitPolicy::BLOCK)
              .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);

    // Incoming conflicting row-lock writer/reader T2 respects NOWAIT &
    // SKIP_LOCKED against T1's escalated lock.
    EXPECT_EQ(lm.Acquire(2, 102, 10, MakeRowKey(10, 999),
                         RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_EQ(lm.Acquire(2, 102, 10, MakeRowKey(10, 999), RowLockMode::SHARE,
                         LockWaitPolicy::SKIP_LOCKED)
                  .value(),
              LockAcquireOutcome::SKIPPED);

    // Full WFG deadlock detection against escalated table holder:
    //   T2 holds EXCLUSIVE on table 20 row 1, waits on table 10 (T1 escalated);
    //   T1 requests EXCLUSIVE on table 20 row 1 -> 40P01!
    const std::string t20_r1 = MakeRowKey(20, 1);
    ASSERT_TRUE(lm.Acquire(2, 102, 20, t20_r1, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK)
                    .ok());

    const std::string tbl10_data_key = LockManager::EncodeTableDataLockKey(10);
    std::thread t2_wait([&]() {
      auto res = lm.Acquire(2, 102, 10, MakeRowKey(10, 999),
                            RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
      EXPECT_TRUE(res.ok()) << res.status().message();
    });

    while (!lm.HasWaiterOnKey(tbl10_data_key)) {
      std::this_thread::yield();
    }

    // Blocked waiter on internal table data lock MUST surface in Snapshot()!
    {
      auto snap = lm.Snapshot();
      bool saw_waiter = false;
      for (const auto& e : snap) {
        if (e.txn_id == 2u && e.table_id == 10u && !e.granted &&
            e.kind == LockResourceKind::RELATION &&
            e.mode == RowLockMode::ROW_EXCLUSIVE) {
          saw_waiter = true;
        }
      }
      EXPECT_TRUE(saw_waiter);
    }

    auto dl = lm.Acquire(1, 101, 20, t20_r1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK);
    EXPECT_FALSE(dl.ok());
    EXPECT_EQ(dl.status().sql_state(), SqlState::DEADLOCK_DETECTED);

    lm.ReleaseAll(1);
    t2_wait.join();
    lm.ReleaseAll(2);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. Read row-lock escalation -> SHARE_LOCK (compatible with concurrent
  //    SHARE row lockers, blocks EXCLUSIVE writers).
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 8});
    for (int i = 1; i <= 8; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 11, MakeRowKey(11, i), RowLockMode::SHARE,
                             LockWaitPolicy::BLOCK)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);

    {
      auto snap = lm.Snapshot();
      ASSERT_EQ(snap.size(), 1u);
      EXPECT_EQ(snap[0].mode, RowLockMode::SHARE_LOCK);
      EXPECT_EQ(snap[0].kind, LockResourceKind::RELATION);
      EXPECT_TRUE(snap[0].granted);
    }

    // Concurrent SHARE row lock from T2 succeeds!
    ASSERT_TRUE(lm.Acquire(2, 102, 11, MakeRowKey(11, 50), RowLockMode::SHARE,
                           LockWaitPolicy::NOWAIT)
                    .ok());
    // Concurrent EXCLUSIVE row lock from T3 fails NOWAIT!
    EXPECT_EQ(lm.Acquire(3, 103, 11, MakeRowKey(11, 51), RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    lm.ReleaseAll(2);
    // T1 can still acquire EXCLUSIVE row locks after SHARE_LOCK escalation and
    // escalate again to ACCESS_EXCLUSIVE once it hits threshold!
    for (int i = 100; i < 108; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 11, MakeRowKey(11, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 2u);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    {
      auto snap = lm.Snapshot();
      ASSERT_EQ(snap.size(), 1u);
      EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_EXCLUSIVE);
    }

    lm.ReleaseAll(1);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 3. `threshold == 0` disables escalation completely while preserving
  //    accurate row-lock memory telemetry.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 0});
    for (int i = 1; i <= 50; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 12, MakeRowKey(12, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_escalation_skips, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_count, 50u);
    EXPECT_GT(lm.GetStats().row_lock_memory_bytes, 0u);
    lm.ReleaseAll(1);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
  }
}

TEST(LockManagerTest,
     ContendedEscalationSkipsWithoutDeadlockAndRetriesAtNextInterval) {
  LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 8});

  // T2 holds one EXCLUSIVE row lock on table 10 -> holds ROW_EXCLUSIVE intent.
  ASSERT_TRUE(lm.Acquire(2, 102, 10, MakeRowKey(10, 1000),
                         RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                  .ok());

  // T1 acquires 8 disjoint rows on table 10 -> escalation sees T2's intent,
  // skips cleanly with ZERO deadlock/wait, and sets next retry to 16.
  for (int i = 1; i <= 8; ++i) {
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
  }
  EXPECT_EQ(lm.GetStats().row_lock_escalations, 0u);
  EXPECT_EQ(lm.GetStats().row_lock_escalation_skips, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_count, 9u);

  // Rows 9..15 do not retry early.
  for (int i = 9; i <= 15; ++i) {
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
  }
  EXPECT_EQ(lm.GetStats().row_lock_escalation_skips, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_count, 16u);

  // T2 releases its row lock & intent; 16th row in T1 triggers retry ->
  // succeeds!
  lm.ReleaseAll(2);
  ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 16), RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);
  EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);

  lm.ReleaseAll(1);
  EXPECT_TRUE(lm.Snapshot().empty());

  // Concurrent multi-thread escalation contention on the same table must never
  // deadlock or leak row-lock memory.
  std::vector<std::thread> threads;
  for (int w = 0; w < 4; ++w) {
    threads.emplace_back([&, w]() {
      const uint64_t tid = 100 + static_cast<uint64_t>(w);
      for (int i = 0; i < 32; ++i) {
        const std::string k = MakeRowKey(30, w * 1000 + i);
        ASSERT_TRUE(lm.Acquire(tid, static_cast<uint32_t>(w + 1), 30, k,
                               RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                        .ok());
      }
      lm.ReleaseAll(tid);
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
  EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(
    LockManagerTest,
    EscalationAndIntentRollbackSemanticsSavepointsStatementsAndUncommittedLocks) {
  // 1. Failed NOWAIT / RollbackUncommittedLock / RollbackToSavepoint unwinds
  //    table data-lock intent cleanly so zero leaked ROW_EXCLUSIVE intent
  //    blocks a concurrent transaction's SHARE_LOCK escalation.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 4});
    const std::string r1 = MakeRowKey(10, 1);
    const std::string r2 = MakeRowKey(10, 2);
    const std::string r3 = MakeRowKey(10, 3);

    // T2 holds SHARE on r1..r3 (3 rows; 1 away from SHARE_LOCK escalation).
    ASSERT_TRUE(
        lm.Acquire(2, 102, 10, r1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(2, 102, 10, r2, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    ASSERT_TRUE(
        lm.Acquire(2, 102, 10, r3, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());

    // T1 holds SHARE on r1, tries EXCLUSIVE on r1 with NOWAIT -> fails!
    // Must unwind T1's ROW_EXCLUSIVE intent back to ACCESS_SHARE.
    ASSERT_TRUE(
        lm.Acquire(1, 101, 10, r1, RowLockMode::SHARE, LockWaitPolicy::BLOCK)
            .ok());
    EXPECT_EQ(lm.Acquire(1, 101, 10, r1, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    // T1 acquires EXCLUSIVE on disjoint row r10 then calls
    // RollbackUncommittedLock -> must ALSO unwind ROW_EXCLUSIVE back to
    // ACCESS_SHARE!
    const std::string r10 = MakeRowKey(10, 10);
    ASSERT_TRUE(lm.Acquire(1, 101, 10, r10, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK)
                    .ok());
    lm.RollbackUncommittedLock(1, r10);

    // T1 creates a savepoint, acquires EXCLUSIVE on r11, then rolls back to
    // savepoint -> must ALSO unwind ROW_EXCLUSIVE back to ACCESS_SHARE!
    lm.CommitStatement(1);
    lm.Savepoint(1);
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 11),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    lm.RollbackToSavepoint(1, 0);

    // Now T2 acquires 4th SHARE row -> because T1 only holds ACCESS_SHARE
    // intent (zero leaked ROW_EXCLUSIVE!), T2's SHARE_LOCK escalation SUCCEEDS!
    ASSERT_TRUE(lm.Acquire(2, 102, 10, MakeRowKey(10, 4), RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK)
                    .ok());
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);
    EXPECT_EQ(lm.GetStats().row_lock_escalation_skips, 0u);

    lm.ReleaseAll(1);
    lm.ReleaseAll(2);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. Single-statement escalation (`committed_stmt_count == 0 &&
  //    savepoint_undo_marks.empty()`) releases cleanly on `RollbackStatement`.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 4});
    for (int i = 1; i <= 4; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);
    EXPECT_EQ(lm.Snapshot().size(), 1u);

    lm.RollbackStatement(1);
    EXPECT_TRUE(lm.Snapshot().empty());
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);

    // T2 can immediately lock rows on table 10 with NOWAIT.
    ASSERT_TRUE(lm.Acquire(2, 102, 10, MakeRowKey(10, 1),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
                    .ok());
    lm.ReleaseAll(2);
  }

  // 3. Conservative retention when `committed_stmt_count > 0`: escalation in
  //    Stmt 2 replaces Stmt 1's committed row locks, so `RollbackStatement`
  //    retains the escalated table lock until `ReleaseAll`.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 4});
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 1),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 2),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    lm.CommitStatement(1);

    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 3),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 4),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);

    lm.RollbackStatement(1);
    EXPECT_EQ(lm.Acquire(2, 102, 10, MakeRowKey(10, 99), RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    lm.ReleaseAll(1);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 4. Non-destructive undo across SAVEPOINT: escalation marks replaced tuple
  //    entries `skipped = true` in-place so `savepoint_undo_marks` and
  //    `CaptureUndoMark` offsets never shift; `RollbackToSavepoint` unwinds
  //    post-savepoint MDLs accurately while retaining escalated table 10 lock.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 4});
    const std::string mdl_t20 = LockManager::EncodeTableMdlKey("public", "t20");
    const std::string mdl_t30 = LockManager::EncodeTableMdlKey("public", "t30");

    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, 1),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    lm.CommitStatement(1);
    lm.Savepoint(1);

    ASSERT_TRUE(lm.Acquire(1, 101, 20, mdl_t20, RowLockMode::ACCESS_EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    for (int i = 2; i <= 4; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);

    const size_t mark_before_t30 = lm.CaptureUndoMark(1);
    ASSERT_TRUE(lm.Acquire(1, 101, 30, mdl_t30, RowLockMode::ACCESS_EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());

    // `RollbackToUndoMark` unwinds only `mdl_t30`.
    lm.RollbackToUndoMark(1, mark_before_t30);
    ASSERT_TRUE(lm.Acquire(2, 102, 30, mdl_t30, RowLockMode::ACCESS_EXCLUSIVE,
                           LockWaitPolicy::NOWAIT, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    lm.ReleaseAll(2);
    EXPECT_EQ(lm.Acquire(2, 102, 20, mdl_t20, RowLockMode::ACCESS_EXCLUSIVE,
                         LockWaitPolicy::NOWAIT, nullptr, 0,
                         LockResourceKind::RELATION)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    // `RollbackToSavepoint` unwinds `mdl_t20` while conservatively retaining
    // the escalated table 10 lock.
    lm.RollbackToSavepoint(1, 0);
    ASSERT_TRUE(lm.Acquire(2, 102, 20, mdl_t20, RowLockMode::ACCESS_EXCLUSIVE,
                           LockWaitPolicy::NOWAIT, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    lm.ReleaseAll(2);
    EXPECT_EQ(lm.Acquire(2, 102, 10, MakeRowKey(10, 50), RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    lm.ReleaseAll(1);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }
}

TEST(LockManagerTest,
     PartialRollbackToUndoMarkPreservesEscalatedLockWhileFullMarkReleasesIt) {
  // Case 1: Single statement locks rows `1 .. threshold - 1` on table 10,
  // captures `mark`, locks row `threshold` (triggering escalation), and calls
  // `RollbackToUndoMark(mark)`. Because rows `1 .. threshold - 1` remain
  // accepted by the statement without individual tuple locks, the escalated
  // table lock MUST remain held until full `RollbackStatement()` runs.
  {
    constexpr int kThreshold = 4;
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold =
                                         static_cast<size_t>(kThreshold)});

    for (int i = 1; i < kThreshold; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                      .ok());
    }
    const size_t mark_before_last = lm.CaptureUndoMark(1);

    ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, kThreshold),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                    .ok());
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);

    // Partial rollback to `mark_before_last` (> first superseded index 0) MUST
    // keep table 10's escalated lock intact, blocking a concurrent writer on
    // row 1!
    lm.RollbackToUndoMark(1, mark_before_last);
    {
      auto snap = lm.Snapshot();
      ASSERT_EQ(snap.size(), 1u);
      EXPECT_EQ(snap[0].txn_id, 1u);
      EXPECT_EQ(snap[0].table_id, 10u);
      EXPECT_EQ(snap[0].kind, LockResourceKind::RELATION);
      EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_EXCLUSIVE);
      EXPECT_TRUE(snap[0].granted);
    }
    EXPECT_EQ(lm.Acquire(2, 102, 10, MakeRowKey(10, 1), RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::NOWAIT)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    // Full `RollbackStatement()` unwinds to `0 <= stmt_escalation_base_mark`
    // and MUST release the escalated table lock and decrement
    // `strong_lock_counts_` cleanly.
    lm.RollbackStatement(1);
    EXPECT_TRUE(lm.Snapshot().empty());
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);

    // Concurrent writer T2 now acquires row 1 via fast-path intent cleanly.
    const uint64_t fp_before = lm.GetStats().fast_path_acquires;
    ASSERT_TRUE(lm.Acquire(2, 102, 10, MakeRowKey(10, 1),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
                    .ok());
    EXPECT_EQ(lm.GetStats().fast_path_acquires, fp_before + 1);
    lm.ReleaseAll(2);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // Case 2: Single statement acquires `mdl_other`, captures `mark`, then locks
  // rows `1 .. threshold` on table 10 (triggering escalation), and calls
  // `RollbackToUndoMark(mark)`. Because `mark <= first_superseded_idx`, table
  // 10's escalated lock IS released while `mdl_other` remains held.
  {
    constexpr int kThreshold = 4;
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold =
                                         static_cast<size_t>(kThreshold)});
    const std::string mdl_other =
        LockManager::EncodeTableMdlKey("public", "other_tbl");

    ASSERT_TRUE(lm.Acquire(1, 101, 20, mdl_other, RowLockMode::ACCESS_EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    const size_t mark_after_mdl = lm.CaptureUndoMark(1);

    for (int i = 1; i <= kThreshold; ++i) {
      ASSERT_TRUE(lm.Acquire(1, 101, 10, MakeRowKey(10, i),
                             RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                      .ok());
    }
    EXPECT_EQ(lm.GetStats().row_lock_escalations, 1u);
    EXPECT_EQ(lm.Snapshot().size(), 2u);

    lm.RollbackToUndoMark(1, mark_after_mdl);

    // Only `mdl_other` remains in `Snapshot()`; table 10's escalated lock was
    // released completely.
    {
      auto snap = lm.Snapshot();
      ASSERT_EQ(snap.size(), 1u);
      EXPECT_EQ(snap[0].txn_id, 1u);
      EXPECT_EQ(snap[0].table_id, 20u);
      EXPECT_EQ(snap[0].kind, LockResourceKind::RELATION);
      EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_EXCLUSIVE);
      EXPECT_TRUE(snap[0].granted);
    }

    // T2 can immediately lock rows on table 10 (with fast-path intent active)
    // while `mdl_other` still blocks T2.
    const uint64_t fp_before = lm.GetStats().fast_path_acquires;
    ASSERT_TRUE(lm.Acquire(2, 102, 10, MakeRowKey(10, 1),
                           RowLockMode::EXCLUSIVE, LockWaitPolicy::NOWAIT)
                    .ok());
    EXPECT_EQ(lm.GetStats().fast_path_acquires, fp_before + 1);
    EXPECT_EQ(lm.Acquire(2, 102, 20, mdl_other, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::NOWAIT, nullptr, 0,
                         LockResourceKind::RELATION)
                  .status()
                  .sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    lm.ReleaseAll(2);
    lm.ReleaseAll(1);
    EXPECT_EQ(lm.GetStats().row_lock_count, 0u);
    EXPECT_EQ(lm.GetStats().row_lock_memory_bytes, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }
}

TEST(LockManagerTest, ObjectMdlWeakFastPathAndStrongTransfer) {
  LockManager lm;
  const std::string sch_key = LockManager::EncodeSchemaMdlKey("public");
  const std::string type_key =
      LockManager::EncodeTypeMdlKey("public", "order_status");
  const std::string seq_key =
      LockManager::EncodeSequenceMdlKey("public", "orders_id_seq");
  const std::string stat_key =
      LockManager::EncodeStatisticMdlKey("public", "orders_stats");

  // Weak OBJECT MDLs (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) hit Phase 0 fast path
  // with zero KeyShard transfers and surface accurately as `OBJECT`.
  ASSERT_TRUE(lm.Acquire(1, 101, 0, sch_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(1, 101, 77, type_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 77, type_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 102, 88, seq_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());

  EXPECT_EQ(lm.GetStats().fast_path_acquires, 4u);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 0u);
  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 4u);
    for (const auto& entry : snap) {
      EXPECT_EQ(entry.kind, LockResourceKind::OBJECT);
      EXPECT_TRUE(entry.granted);
    }
    EXPECT_EQ(snap[0].txn_id, 1u);
    EXPECT_EQ(snap[0].table_id, 0u);
    EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_SHARE);
    EXPECT_EQ(snap[1].txn_id, 1u);
    EXPECT_EQ(snap[1].table_id, 77u);
    EXPECT_EQ(snap[2].txn_id, 2u);
    EXPECT_EQ(snap[2].table_id, 77u);
    EXPECT_EQ(snap[2].mode, RowLockMode::ROW_EXCLUSIVE);
    EXPECT_EQ(snap[3].txn_id, 2u);
    EXPECT_EQ(snap[3].table_id, 88u);
  }

  // `CaptureUndoMark` + `RollbackToUndoMark` unwinds fast-path OBJECT acquire
  // and fast-path upgrade completely under `TxnShard::mu` (zero transfers).
  const size_t undo_mark = lm.CaptureUndoMark(1);
  ASSERT_TRUE(lm.Acquire(1, 101, 99, stat_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  ASSERT_TRUE(lm.Acquire(1, 101, 0, sch_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, 6u);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 0u);
  EXPECT_EQ(lm.Snapshot().size(), 5u);

  lm.RollbackToUndoMark(1, undo_mark);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 0u);
  {
    auto snap = lm.Snapshot();
    ASSERT_EQ(snap.size(), 4u);
    EXPECT_EQ(snap[0].txn_id, 1u);
    EXPECT_EQ(snap[0].table_id, 0u);
    EXPECT_EQ(snap[0].kind, LockResourceKind::OBJECT);
    EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_SHARE);
  }

  // Strong `ACCESS_EXCLUSIVE` OBJECT lock (`NOWAIT`) transfers T1's fast-path
  // slot, returns 55P03, and restores `strong_lock_counts_` so T4 still hits
  // Phase 0 fast path.
  auto nowait_excl =
      lm.Acquire(3, 103, 0, sch_key, RowLockMode::ACCESS_EXCLUSIVE,
                 LockWaitPolicy::NOWAIT, nullptr, 0, LockResourceKind::OBJECT);
  EXPECT_FALSE(nowait_excl.ok());
  EXPECT_EQ(nowait_excl.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 1u);

  ASSERT_TRUE(lm.Acquire(4, 104, 0, sch_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, 7u);

  // Blocking strong `ACCESS_EXCLUSIVE` OBJECT lock transfers T4, waits behind
  // T1 and T4 in `KeyShard`, and grants immediately once both release.
  std::atomic<bool> t3_acquired{false};
  std::thread t3([&]() {
    auto res =
        lm.Acquire(3, 103, 0, sch_key, RowLockMode::ACCESS_EXCLUSIVE,
                   LockWaitPolicy::BLOCK, nullptr, 0, LockResourceKind::OBJECT);
    EXPECT_TRUE(res.ok()) << res.status().message();
    t3_acquired.store(res.ok(), std::memory_order_release);
  });

  while (!lm.HasWaiterOnKey(sch_key)) {
    std::this_thread::yield();
  }
  EXPECT_EQ(lm.GetStats().fast_path_transfers, 2u);
  EXPECT_FALSE(t3_acquired.load(std::memory_order_acquire));

  {
    auto snap = lm.Snapshot();
    bool saw_t1 = false;
    bool saw_t4 = false;
    bool saw_t3_waiter = false;
    for (const auto& entry : snap) {
      if (entry.txn_id == 1u && entry.table_id == 0u &&
          entry.kind == LockResourceKind::OBJECT &&
          entry.mode == RowLockMode::ACCESS_SHARE && entry.granted) {
        saw_t1 = true;
      } else if (entry.txn_id == 4u && entry.table_id == 0u &&
                 entry.kind == LockResourceKind::OBJECT &&
                 entry.mode == RowLockMode::ACCESS_SHARE && entry.granted) {
        saw_t4 = true;
      } else if (entry.txn_id == 3u && entry.table_id == 0u &&
                 entry.kind == LockResourceKind::OBJECT &&
                 entry.mode == RowLockMode::ACCESS_EXCLUSIVE &&
                 !entry.granted) {
        saw_t3_waiter = true;
      }
    }
    EXPECT_TRUE(saw_t1);
    EXPECT_TRUE(saw_t4);
    EXPECT_TRUE(saw_t3_waiter);
  }

  lm.ReleaseAll(1);
  lm.ReleaseAll(4);
  t3.join();
  EXPECT_TRUE(t3_acquired.load(std::memory_order_acquire));

  // While T3 holds strong `ACCESS_EXCLUSIVE`, weak `OBJECT` `NOWAIT` skips
  // Phase 0 and observes 55P03.
  auto t5_blocked =
      lm.Acquire(5, 105, 0, sch_key, RowLockMode::ACCESS_SHARE,
                 LockWaitPolicy::NOWAIT, nullptr, 0, LockResourceKind::OBJECT);
  EXPECT_FALSE(t5_blocked.ok());
  EXPECT_EQ(t5_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  lm.ReleaseAll(3);
  lm.ReleaseAll(2);
  EXPECT_TRUE(lm.Snapshot().empty());

  // After T3 releases, Phase 0 fast path resumes cleanly for `OBJECT`.
  ASSERT_TRUE(lm.Acquire(6, 106, 0, sch_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::OBJECT)
                  .ok());
  EXPECT_EQ(lm.GetStats().fast_path_acquires, 8u);
  lm.ReleaseAll(6);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, ShardedStatsExactUnderMultiThreadContention) {
  constexpr int kThreads = 8;
  constexpr int kIters = 1000;

  // 1. 8 concurrent threads acquiring/releasing fast-path OBJECT + RELATION +
  //    TUPLE locks across all 64 TxnShards while a reader continuously calls
  //    lock-free `GetStats()`.
  {
    LockManager lm(LockManagerConfig{.row_lock_escalation_threshold = 64});
    const std::string sch_key = LockManager::EncodeSchemaMdlKey("public");
    const std::string tbl_key =
        LockManager::EncodeTableMdlKey("public", "bench_tbl");

    std::atomic<bool> stop_reader{false};
    std::thread reader([&]() {
      while (!stop_reader.load(std::memory_order_acquire)) {
        const LockManagerStats s = lm.GetStats();
        EXPECT_EQ(s.fast_path_transfers, 0u);
        EXPECT_EQ(s.row_lock_escalations, 0u);
        EXPECT_EQ(s.row_lock_escalation_skips, 0u);
      }
    });

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int w = 0; w < kThreads; ++w) {
      workers.emplace_back([&, w]() {
        const uint32_t pid = static_cast<uint32_t>(w + 1);
        for (int iter = 0; iter < kIters; ++iter) {
          const uint64_t txn_id = (static_cast<uint64_t>(iter) << 6u) |
                                  static_cast<uint64_t>(w + 1);
          ASSERT_TRUE(lm.Acquire(txn_id, pid, 0, sch_key,
                                 RowLockMode::ACCESS_SHARE,
                                 LockWaitPolicy::BLOCK, nullptr, 0,
                                 LockResourceKind::OBJECT)
                          .ok());
          ASSERT_TRUE(lm.Acquire(txn_id, pid, 100, tbl_key,
                                 RowLockMode::ROW_EXCLUSIVE,
                                 LockWaitPolicy::BLOCK, nullptr, 0,
                                 LockResourceKind::RELATION)
                          .ok());
          ASSERT_TRUE(lm.Acquire(txn_id, pid, 100,
                                 MakeRowKey(100, w * 10000 + iter),
                                 RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                          .ok());
          lm.ReleaseAll(txn_id);
        }
      });
    }

    for (auto& t : workers) {
      t.join();
    }
    stop_reader.store(true, std::memory_order_release);
    reader.join();

    const LockManagerStats final_stats = lm.GetStats();
    EXPECT_EQ(
        final_stats.fast_path_acquires,
        static_cast<uint64_t>(kThreads) * static_cast<uint64_t>(kIters) * 3u);
    EXPECT_EQ(final_stats.fast_path_transfers, 0u);
    EXPECT_EQ(final_stats.row_lock_count, 0u);
    EXPECT_EQ(final_stats.row_lock_memory_bytes, 0u);
    EXPECT_EQ(final_stats.row_lock_escalations, 0u);
    EXPECT_EQ(final_stats.row_lock_escalation_skips, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }

  // 2. Concurrent per-thread escalation accounting across 8 threads remains
  //    exact (`fast_path_acquires`, `fast_path_transfers`,
  //    `row_lock_escalations`, `row_lock_count == 0`,
  //    `row_lock_memory_bytes == 0`).
  {
    constexpr int kThreshold = 4;
    LockManager lm(
        LockManagerConfig{.row_lock_escalation_threshold = kThreshold});
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int w = 0; w < kThreads; ++w) {
      workers.emplace_back([&, w]() {
        const uint32_t table_id = static_cast<uint32_t>(200 + w);
        const uint64_t txn_id = static_cast<uint64_t>(1000 + w);
        const uint32_t pid = static_cast<uint32_t>(w + 1);
        for (int i = 0; i < kThreshold; ++i) {
          ASSERT_TRUE(lm.Acquire(txn_id, pid, table_id, MakeRowKey(table_id, i),
                                 RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                          .ok());
        }
        lm.ReleaseAll(txn_id);
      });
    }
    for (auto& t : workers) {
      t.join();
    }

    const LockManagerStats stats = lm.GetStats();
    EXPECT_EQ(stats.fast_path_acquires, static_cast<uint64_t>(kThreads));
    EXPECT_EQ(stats.fast_path_transfers, static_cast<uint64_t>(kThreads));
    EXPECT_EQ(stats.row_lock_escalations, static_cast<uint64_t>(kThreads));
    EXPECT_EQ(stats.row_lock_escalation_skips, 0u);
    EXPECT_EQ(stats.row_lock_count, 0u);
    EXPECT_EQ(stats.row_lock_memory_bytes, 0u);
    EXPECT_TRUE(lm.Snapshot().empty());
  }
}

TEST(LockManagerTest, OwnerHoldsConflictingModeCoversFastPathAndHeldLocks) {
  LockManager lm;
  const std::string parent_key = LockManager::EncodeTableMdlKey("public", "p");
  const std::string strong_key = LockManager::EncodeTableMdlKey("public", "s");
  constexpr uint64_t kTxnA = 5001;

  // Fast-path weak lock (`ROW_EXCLUSIVE` lives in `fp_slots_`).
  ASSERT_TRUE(lm.Acquire(kTxnA, 1, 10, parent_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  EXPECT_FALSE(lm.OwnerHoldsConflictingMode(kTxnA, LockResourceKind::RELATION,
                                            parent_key,
                                            RowLockMode::SHARE_UPDATE_EXCLUSIVE));
  EXPECT_TRUE(lm.OwnerHoldsConflictingMode(kTxnA, LockResourceKind::RELATION,
                                           parent_key,
                                           RowLockMode::ACCESS_EXCLUSIVE));

  // Strong lock (`SHARE_ROW_EXCLUSIVE` lives in `held_locks`).
  ASSERT_TRUE(lm.Acquire(kTxnA, 1, 11, strong_key,
                         RowLockMode::SHARE_ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  EXPECT_TRUE(lm.OwnerHoldsConflictingMode(kTxnA, LockResourceKind::RELATION,
                                           strong_key,
                                           RowLockMode::SHARE_UPDATE_EXCLUSIVE));
  EXPECT_FALSE(lm.OwnerHoldsConflictingMode(kTxnA, LockResourceKind::RELATION,
                                            strong_key,
                                            RowLockMode::ACCESS_SHARE));

  lm.ReleaseAll(kTxnA);
  EXPECT_FALSE(lm.OwnerHoldsConflictingMode(kTxnA, LockResourceKind::RELATION,
                                            parent_key,
                                            RowLockMode::ACCESS_EXCLUSIVE));
}

TEST(LockManagerTest, DelegatedWfgDetectsCrossOwnerFifoDeadlock) {
  LockManager lm;
  const std::string parent_key =
      LockManager::EncodeTableMdlKey("public", "events");
  constexpr uint64_t kTxnA = 6001;
  constexpr uint64_t kTxnB = 6002;
  constexpr uint64_t kAutoOwner = 6003;

  // Txn A holds weak `ROW_EXCLUSIVE(parent)` (fast-path).
  ASSERT_TRUE(lm.Acquire(kTxnA, 1, 10, parent_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  // Txn B (`DROP/ALTER TABLE parent`) queues for `ACCESS_EXCLUSIVE(parent)`.
  std::atomic<bool> b_acquired{false};
  std::thread t_b([&]() {
    auto res = lm.Acquire(kTxnB, 2, 10, parent_key,
                          RowLockMode::ACCESS_EXCLUSIVE, LockWaitPolicy::BLOCK,
                          nullptr, 5000, LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok()) << res.status().message();
    b_acquired.store(res.ok(), std::memory_order_release);
    lm.ReleaseAll(kTxnB);
  });

  while (!lm.HasWaiterOnKey(parent_key)) {
    std::this_thread::yield();
  }

  // Autonomous DDL owner delegated by Txn A requests `SUE(parent)`: under FIFO
  // fairness it must queue behind Txn B (`auto -> B -> A`), which completes a
  // cross-owner cycle (`A -> auto -> B -> A`) and fails immediately (`40P01`)!
  const auto t0 = std::chrono::steady_clock::now();
  auto auto_res = lm.Acquire(kAutoOwner, 1, 10, parent_key,
                             RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                             LockWaitPolicy::BLOCK, nullptr, 5000,
                             LockResourceKind::RELATION, kTxnA);
  const auto elapsed = std::chrono::steady_clock::now() - t0;

  EXPECT_FALSE(auto_res.ok());
  EXPECT_EQ(auto_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
  EXPECT_LT(elapsed, std::chrono::milliseconds(1000));

  // Releasing Txn A unblocks Txn B cleanly.
  lm.ReleaseAll(kTxnA);
  t_b.join();
  EXPECT_TRUE(b_acquired.load(std::memory_order_acquire));
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(LockManagerTest, DowngradeAndCoGrantPinsChildAcrossReleaseAndRollback) {
  LockManager lm;
  const std::string child_key =
      LockManager::EncodeTableMdlKey("public", "events__p_20260315");
  constexpr uint64_t kAutoOwner = 7001;
  constexpr uint64_t kCallerTxn = 7002;
  constexpr uint64_t kDropperTxn = 7003;

  // Autonomous owner creates child under `ACCESS_EXCLUSIVE`.
  ASSERT_TRUE(lm.Acquire(kAutoOwner, 1, 42, child_key,
                         RowLockMode::ACCESS_EXCLUSIVE, LockWaitPolicy::BLOCK,
                         nullptr, 0, LockResourceKind::RELATION)
                  .ok());

  const size_t caller_mark = lm.CaptureUndoMark(kCallerTxn);
  ASSERT_TRUE(lm.DowngradeAndCoGrant(kAutoOwner, kCallerTxn, 1, 42,
                                     LockResourceKind::RELATION, child_key,
                                     RowLockMode::ROW_EXCLUSIVE)
                  .ok());

  // Releasing `kAutoOwner` must leave `kCallerTxn` holding `ROW_EXCLUSIVE`,
  // blocking a concurrent `NOWAIT` `ACCESS_EXCLUSIVE` (`DROP TABLE`).
  lm.ReleaseAll(kAutoOwner);
  auto drop_blocked = lm.Acquire(kDropperTxn, 2, 42, child_key,
                                 RowLockMode::ACCESS_EXCLUSIVE,
                                 LockWaitPolicy::NOWAIT, nullptr, 0,
                                 LockResourceKind::RELATION);
  EXPECT_FALSE(drop_blocked.ok());
  EXPECT_EQ(drop_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  // Rolling back `kCallerTxn` to `caller_mark` releases the co-granted lock so
  // `kDropperTxn` immediately succeeds.
  lm.RollbackToUndoMark(kCallerTxn, caller_mark);
  auto drop_ok = lm.Acquire(kDropperTxn, 2, 42, child_key,
                            RowLockMode::ACCESS_EXCLUSIVE,
                            LockWaitPolicy::NOWAIT, nullptr, 0,
                            LockResourceKind::RELATION);
  EXPECT_TRUE(drop_ok.ok()) << drop_ok.status().message();
  lm.ReleaseAll(kDropperTxn);
  EXPECT_TRUE(lm.Snapshot().empty());
}

}  // namespace
