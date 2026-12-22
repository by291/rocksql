// =============================================================================
// tests/unit/lock_manager_fastpath_escalation_test.cpp — Fast-Path & Escalation
// =============================================================================
//
// Exercises:
//   - Per-shard Snapshot() concurrency under multi-threaded lock churn
//   - Fast-path weak RELATION and OBJECT MDL acquire/snapshot/release, slot
//     overflow, lazy strong transfer, and cross-layer deadlock detection
//   - Row-lock memory accounting returning to zero across all release paths
//   - Uncontended/contended write & read escalation, savepoint/statement/undo-
//     mark rollback semantics, and conservative retention
//   - Exact sharded stats under contention, OwnerHoldsConflictingMode,
//     delegated WFG cross-owner FIFO deadlocks, and downgrade/co-grant pinning
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "common/base/status.hpp"
#include "tests/unit/lock_manager_test_helpers.hpp"
#include "txn/lock_manager.hpp"

using namespace rocksql;
using rocksql::test_helpers::MakeRowKey;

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
  EXPECT_FALSE(lm.OwnerHoldsConflictingMode(
      kTxnA, LockResourceKind::RELATION, parent_key,
      RowLockMode::SHARE_UPDATE_EXCLUSIVE));
  EXPECT_TRUE(lm.OwnerHoldsConflictingMode(kTxnA, LockResourceKind::RELATION,
                                           parent_key,
                                           RowLockMode::ACCESS_EXCLUSIVE));

  // Strong lock (`SHARE_ROW_EXCLUSIVE` lives in `held_locks`).
  ASSERT_TRUE(
      lm.Acquire(kTxnA, 1, 11, strong_key, RowLockMode::SHARE_ROW_EXCLUSIVE,
                 LockWaitPolicy::BLOCK, nullptr, 0, LockResourceKind::RELATION)
          .ok());
  EXPECT_TRUE(lm.OwnerHoldsConflictingMode(
      kTxnA, LockResourceKind::RELATION, strong_key,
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
  auto auto_res = lm.Acquire(
      kAutoOwner, 1, 10, parent_key, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
      LockWaitPolicy::BLOCK, nullptr, 5000, LockResourceKind::RELATION, kTxnA);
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
  auto drop_blocked = lm.Acquire(
      kDropperTxn, 2, 42, child_key, RowLockMode::ACCESS_EXCLUSIVE,
      LockWaitPolicy::NOWAIT, nullptr, 0, LockResourceKind::RELATION);
  EXPECT_FALSE(drop_blocked.ok());
  EXPECT_EQ(drop_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  // Rolling back `kCallerTxn` to `caller_mark` releases the co-granted lock so
  // `kDropperTxn` immediately succeeds.
  lm.RollbackToUndoMark(kCallerTxn, caller_mark);
  auto drop_ok = lm.Acquire(
      kDropperTxn, 2, 42, child_key, RowLockMode::ACCESS_EXCLUSIVE,
      LockWaitPolicy::NOWAIT, nullptr, 0, LockResourceKind::RELATION);
  EXPECT_TRUE(drop_ok.ok()) << drop_ok.status().message();
  lm.ReleaseAll(kDropperTxn);
  EXPECT_TRUE(lm.Snapshot().empty());
}
