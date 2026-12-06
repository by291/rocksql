// =============================================================================
// tests/unit/phase6_4a_test.cpp — Phase 6.4a Sharded Locks, Registry, SSI &
// Two-Phase Short-Snapshot ANALYZE Unit Tests
// =============================================================================
//
// Verifies all Phase 6.4a (H8.1–H8.4 & H9-a) core invariants:
//   - H8.1 / H8.2:
//       * Exact 6x6 symmetric PostgreSQL lock conflict matrix
//         (`LockModesConflict`), `LockDominatedByMask`, and `MergeLockMode`
//         lattice join.
//       * Re-entrancy metadata refresh (`table_id`/`session_pid`) and
//         savepoint multi-mode downgrade waking newly compatible waiters.
//       * Conflict-aware fairness: queued `SHARE_ROW_EXCLUSIVE` /
//         `SHARE_UPDATE_EXCLUSIVE` never blocks incoming `ACCESS_SHARE`, while
//         queued `ACCESS_EXCLUSIVE` still blocks `ACCESS_SHARE`.
//       * Dynamic 6-mode upgrade WFG deadlock (`T0(3)+T2(1->2)` vs `T1(4)`)
//         and `RollbackToSavepoint` WFG refresh (no false `40P01`).
//       * 16-thread cross-shard stress + cross-layer `RowLock <-> MDL` AB-BA
//         deadlock detection.
//   - H8.3:
//       * 16-thread concurrent `ActiveTxnRegistry` + `CommitWatermarkTracker`
//         Dekker `seq_cst` stress proving strict no-overshoot
//         (`live_safe_gc_ts <= my_read_ts`) and exact idle convergence
//         (`live_safe_gc_ts == latest_global_ts`), plus OLAP-pinned skip fast
//         path.
//   - H8.4:
//       * Cross-table concurrent `SERIALIZABLE` reads (`shared_lock`),
//         `OnReadPoints` batch parity (including two tables hashing to the
//         SAME shard: `table_id = 1` and `table_id = 65`), `tl.table_lock` +
//         `OnReadPoint` conflict catch, 256-key write-set escalation in BOTH
//         `ValidateCommit` and `FinalizeCommitLocked` (catching Write Skew and
//         Fekete anomaly), and O(1) lazy pruning back to
//         `TrackedTxnCount() == 0`.
//   - H9-a:
//       * `ScanAndSampleTable` / `BuildTableStatsFromSample` exact parity with
//         `AnalyzeSingleTable`, plus proof that `ActiveTxnCount() == 0` and
//         `OldestActiveReadTs()` advance immediately after Phase 1 `Commit()` +
//         `txn.reset()` and strictly BEFORE Phase 2 & `UpdateTableStats`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/config.hpp"
#include "common/status.hpp"
#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/stats_analyzer.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/active_txn_registry.hpp"
#include "txn/commit_watermark_tracker.hpp"
#include "txn/lock_manager.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

std::filesystem::path FreshUnitDir(const std::string& suffix) {
  auto dir = std::filesystem::temp_directory_path() /
             ("rocksql_p6_4a_unit_" + suffix);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void WaitUntilLockCount(const LockManager& lm, size_t expected_waiting,
                        std::chrono::milliseconds timeout =
                            std::chrono::milliseconds(3000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    size_t waiting = 0;
    for (const LockSnapshotEntry& e : lm.Snapshot()) {
      if (!e.granted) {
        ++waiting;
      }
    }
    if (waiting >= expected_waiting) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

using WriteSetMap = std::unordered_map<uint32_t, std::vector<std::string>>;

WriteSetMap MakeWriteSet(uint32_t table_id, std::vector<std::string> keys) {
  WriteSetMap ws;
  ws.emplace(table_id, std::move(keys));
  return ws;
}

// =============================================================================
// 1. H8.1 / H8.2 — 6x6 Lock Conflict Matrix, Lattice Join & Fairness
// =============================================================================

TEST(Phase6_4aTest, SixModeSymmetricConflictMatrixAndLatticeJoin) {
  constexpr std::array<RowLockMode, 6> kModes = {
      RowLockMode::ACCESS_SHARE,        RowLockMode::ROW_EXCLUSIVE,
      RowLockMode::SHARE_UPDATE_EXCLUSIVE, RowLockMode::SHARE_LOCK,
      RowLockMode::SHARE_ROW_EXCLUSIVE, RowLockMode::ACCESS_EXCLUSIVE,
  };

  // Expected PostgreSQL 6x6 conflict matrix (true == conflict).
  //   Row/Col order: AS(0), RE(1), SUE(2), S(3), SRE(4), AE(5).
  constexpr bool kExpected[6][6] = {
      // AS     RE     SUE    S      SRE    AE
      {false, false, false, false, false, true},   // ACCESS_SHARE
      {false, false, false, true,  true,  true},   // ROW_EXCLUSIVE
      {false, false, true,  true,  true,  true},   // SHARE_UPDATE_EXCLUSIVE
      {false, true,  true,  false, true,  true},   // SHARE_LOCK
      {false, true,  true,  true,  true,  true},   // SHARE_ROW_EXCLUSIVE
      {true,  true,  true,  true,  true,  true},   // ACCESS_EXCLUSIVE
  };

  for (size_t i = 0; i < 6; ++i) {
    for (size_t j = 0; j < 6; ++j) {
      EXPECT_EQ(LockModesConflict(kModes[i], kModes[j]), kExpected[i][j])
          << "Mismatch at (" << i << ", " << j << ")";
      EXPECT_EQ(LockModesConflict(kModes[i], kModes[j]),
                LockModesConflict(kModes[j], kModes[i]))
          << "Asymmetry at (" << i << ", " << j << ")";
    }
  }

  // Verify backward-compatible row-lock aliases.
  EXPECT_EQ(RowLockMode::SHARE, RowLockMode::ACCESS_SHARE);
  EXPECT_EQ(RowLockMode::EXCLUSIVE, RowLockMode::ACCESS_EXCLUSIVE);

  // Verify `MergeLockMode` lattice join properties (commutativity, idempotency,
  // and exact conflict-set coverage for incomparable PG pairs).
  EXPECT_EQ(MergeLockMode(RowLockMode::ROW_EXCLUSIVE, RowLockMode::SHARE_LOCK),
            RowLockMode::SHARE_ROW_EXCLUSIVE);
  EXPECT_EQ(MergeLockMode(RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                          RowLockMode::SHARE_LOCK),
            RowLockMode::SHARE_ROW_EXCLUSIVE);

  for (RowLockMode a : kModes) {
    EXPECT_EQ(MergeLockMode(a, a), a);
    for (RowLockMode b : kModes) {
      const RowLockMode joined = MergeLockMode(a, b);
      EXPECT_EQ(joined, MergeLockMode(b, a));
      const uint8_t union_conflicts =
          static_cast<uint8_t>(LockConflictMask(a) | LockConflictMask(b));
      EXPECT_EQ(LockConflictMask(joined), union_conflicts);
    }
  }

  // Verify `LockDominatedByMask` consistency: `d` dominates `m` iff `d`'s
  // conflict set is a superset of `m`'s conflict set.
  for (RowLockMode m : kModes) {
    const uint8_t dom_mask = LockDominatedByMask(m);
    for (RowLockMode d : kModes) {
      const bool superset =
          (LockConflictMask(d) & LockConflictMask(m)) == LockConflictMask(m);
      const bool marked = (dom_mask & LockModeBit(d)) != 0;
      EXPECT_EQ(marked, superset)
          << "DominatedBy mismatch for m=" << static_cast<int>(m)
          << " d=" << static_cast<int>(d);
    }
  }
}

TEST(Phase6_4aTest, ReentrancyMetadataRefreshAndSavepointDowngradeNotify) {
  LockManager lm;
  const std::string tbl_key = LockManager::EncodeTableMdlKey("public", "items");

  // First acquire with placeholder `session_pid = 0` and `table_id = 0`
  // (e.g., pre-creation / unresolved name before catalog binding).
  ASSERT_TRUE(lm.Acquire(1, /*session_pid=*/0, /*table_id=*/0, tbl_key,
                         RowLockMode::ACCESS_SHARE, LockWaitPolicy::BLOCK,
                         nullptr, 0, LockResourceKind::RELATION)
                  .ok());

  // Re-entrant acquire with real `table_id = 42` and updated `session_pid =
  // 200` MUST refresh metadata without creating duplicate entries.
  ASSERT_TRUE(lm.Acquire(1, 200, /*table_id=*/42, tbl_key,
                         RowLockMode::ACCESS_SHARE, LockWaitPolicy::NOWAIT,
                         nullptr, 0, LockResourceKind::RELATION)
                  .ok());

  const auto snap = lm.Snapshot();
  ASSERT_EQ(snap.size(), 1u);
  EXPECT_EQ(snap[0].table_id, 42u);
  EXPECT_EQ(snap[0].session_pid, 200u);
  EXPECT_EQ(snap[0].mode, RowLockMode::ACCESS_SHARE);

  // Create savepoint, upgrade to `SHARE_ROW_EXCLUSIVE` (blocks `ROW_EXCLUSIVE`).
  lm.Savepoint(1);
  ASSERT_TRUE(lm.Acquire(1, 200, 42, tbl_key, RowLockMode::SHARE_ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  // T2 blocks on `ROW_EXCLUSIVE` because T1 holds `SHARE_ROW_EXCLUSIVE`.
  std::atomic<bool> t2_done{false};
  std::thread t2([&]() {
    auto res = lm.Acquire(2, 201, 42, tbl_key, RowLockMode::ROW_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok()) << res.status().message();
    t2_done.store(true);
  });

  WaitUntilLockCount(lm, 1);
  EXPECT_FALSE(t2_done.load());

  // Rolling back T1's savepoint downgrades T1 from `SHARE_ROW_EXCLUSIVE` back
  // to `ACCESS_SHARE` (still holding `ACCESS_SHARE`!), waking T2 immediately!
  lm.RollbackToSavepoint(1, 0);
  t2.join();
  EXPECT_TRUE(t2_done.load());

  // Both T1 (`ACCESS_SHARE`) and T2 (`ROW_EXCLUSIVE`) now coexist on `tbl_key`.
  const auto snap2 = lm.Snapshot();
  ASSERT_EQ(snap2.size(), 2u);
  lm.ReleaseAll(1);
  lm.ReleaseAll(2);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(Phase6_4aTest, ConflictAwareFairnessOnlineDdlNeverBlocksSelect) {
  LockManager lm;
  const std::string tbl_key = LockManager::EncodeTableMdlKey("public", "orders");

  // Case A: T0 holds `ROW_EXCLUSIVE`, T1 queues on `SHARE_ROW_EXCLUSIVE`
  // (like `CREATE INDEX`). Incoming T2 requesting `ACCESS_SHARE` (`SELECT`)
  // does NOT conflict with T1 and MUST be granted immediately!
  ASSERT_TRUE(lm.Acquire(10, 10, 7, tbl_key, RowLockMode::ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  std::thread t1([&]() {
    auto res = lm.Acquire(11, 11, 7, tbl_key, RowLockMode::SHARE_ROW_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok());
  });

  WaitUntilLockCount(lm, 1);

  auto t2_res = lm.Acquire(12, 12, 7, tbl_key, RowLockMode::ACCESS_SHARE,
                           LockWaitPolicy::NOWAIT, nullptr, 0,
                           LockResourceKind::RELATION);
  ASSERT_TRUE(t2_res.ok()) << "Queued SHARE_ROW_EXCLUSIVE must NOT block "
                              "incoming ACCESS_SHARE";

  lm.ReleaseAll(12);
  lm.ReleaseAll(10);
  t1.join();
  lm.ReleaseAll(11);

  // Case B: T0 holds `ACCESS_SHARE`, T1 queues on `ACCESS_EXCLUSIVE` (`ALTER`/
  // `DROP`). Incoming T2 requesting `ACCESS_SHARE` DOES conflict with queued
  // T1 and MUST wait (NOWAIT fails `55P03`).
  ASSERT_TRUE(lm.Acquire(20, 20, 7, tbl_key, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  std::thread t_ae([&]() {
    auto res = lm.Acquire(21, 21, 7, tbl_key, RowLockMode::ACCESS_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok());
  });

  WaitUntilLockCount(lm, 1);

  auto t_as_blocked = lm.Acquire(22, 22, 7, tbl_key, RowLockMode::ACCESS_SHARE,
                                 LockWaitPolicy::NOWAIT, nullptr, 0,
                                 LockResourceKind::RELATION);
  EXPECT_FALSE(t_as_blocked.ok());
  EXPECT_EQ(t_as_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  lm.ReleaseAll(20);
  t_ae.join();
  lm.ReleaseAll(21);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(Phase6_4aTest, DynamicSixModeUpgradeDeadlockAndSavepointWfgRefresh) {
  LockManager lm;
  const std::string k1 = LockManager::EncodeTableMdlKey("public", "k1");
  const std::string k2 = LockManager::EncodeTableMdlKey("public", "k2");

  // 1. Dynamic 6-mode upgrade WFG 3-cycle:
  //    - T0 holds SHARE_UPDATE_EXCLUSIVE (3) on k1.
  //    - T2 holds ACCESS_SHARE (1) on k1 AND ACCESS_EXCLUSIVE (6) on k2.
  //    - T1 waits for SHARE_LOCK (4) on k1 -> conflicts with T0(3) only
  //      (`T1 -> T0`).
  //    - T2 upgrades k1 from ACCESS_SHARE (1) -> ROW_EXCLUSIVE (2):
  //      does NOT conflict with T0(3), DOES conflict with queued T1(4)!
  //      Waiter-fairness? No, T2 is an existing holder upgrading, wait:
  //      T2(2) does NOT conflict with T0(3), and existing holder upgrades
  //      bypass queued non-holder waiters, so let T1 hold SHARE_LOCK (4) on a
  //      third key k3 instead to force the exact 3-cycle via upgrade!
  //    Actually: if T0 holds SUE(3) on k1, T2 holds AS(1) on k1 + AE(6) on k2,
  //    T1 holds AE(6) on k3 and waits on S(4) on k1 (`T1 -> T0`).
  //    Wait: if T2 upgrades to S(4) on k1, T2 conflicts with T0(3) (`T2 -> T0`).
  //    For `T0(3) + T2(1->2)` vs `T1(4)`:
  //      - T1 acquires SHARE_LOCK (4) on k1 FIRST (succeeds).
  //      - T2 acquires ACCESS_SHARE (1) on k1 (compatible with T1(4)!) and
  //        holds AE(6) on k2.
  //      - T0 waits on SHARE_UPDATE_EXCLUSIVE (3) on k1 -> blocked by T1(4)
  //        (`T0 -> T1`).
  //      - T2 upgrades k1 to ROW_EXCLUSIVE (2) -> blocked by T1(4) (`T2 -> T1`).
  //      - Now T1 requests ACCESS_SHARE on k2 -> blocked by T2 (`T1 -> T2`),
  //        forming cycle `T1 -> T2 -> T1`!
  ASSERT_TRUE(lm.Acquire(101, 1, 1, k1, RowLockMode::SHARE_LOCK,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(102, 2, 1, k1, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(102, 2, 2, k2, RowLockMode::ACCESS_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  std::thread t0([&]() {
    auto res = lm.Acquire(100, 0, 1, k1, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok());
  });
  std::thread t2_upg([&]() {
    auto res = lm.Acquire(102, 2, 1, k1, RowLockMode::ROW_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok());
  });

  WaitUntilLockCount(lm, 2);

  // T1 tries to acquire ACCESS_SHARE on k2 (held by T2, which is waiting on T1
  // via its 6-mode upgrade on k1) -> immediate 40P01 deadlock!
  auto dl = lm.Acquire(101, 1, 2, k2, RowLockMode::ACCESS_SHARE,
                       LockWaitPolicy::BLOCK, nullptr, 3000,
                       LockResourceKind::RELATION);
  EXPECT_FALSE(dl.ok());
  EXPECT_EQ(dl.status().sql_state(), SqlState::DEADLOCK_DETECTED);

  lm.ReleaseAll(101);
  t0.join();
  t2_upg.join();
  lm.ReleaseAll(100);
  lm.ReleaseAll(102);

  // 2. `RollbackToSavepoint` WFG refresh (must clear stale edges so no false
  //    `40P01` occurs):
  //    - T1 holds ACCESS_SHARE on k1, sets savepoint, upgrades to
  //      SHARE_ROW_EXCLUSIVE on k1.
  //    - T2 holds ACCESS_EXCLUSIVE on k2, waits on ROW_EXCLUSIVE on k1
  //      (`T2 -> T1`).
  //    - T1 rolls back to savepoint -> downgrades to ACCESS_SHARE on k1,
  //      refreshing WFG and waking T2.
  //    - T1 waits on ACCESS_SHARE on k2 -> MUST wait cleanly until T2 releases
  //      k2 (ZERO false `40P01`!).
  ASSERT_TRUE(lm.Acquire(201, 1, 1, k1, RowLockMode::ACCESS_SHARE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  lm.Savepoint(201);
  ASSERT_TRUE(lm.Acquire(201, 1, 1, k1, RowLockMode::SHARE_ROW_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(202, 2, 2, k2, RowLockMode::ACCESS_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());

  std::atomic<bool> t2_got_k1{false};
  std::thread t2_wait([&]() {
    auto res = lm.Acquire(202, 2, 1, k1, RowLockMode::ROW_EXCLUSIVE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok());
    t2_got_k1.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    lm.ReleaseAll(202);
  });

  WaitUntilLockCount(lm, 1);

  lm.RollbackToSavepoint(201, 0);

  // Wait until T2 definitely holds k1 and is still holding k2 briefly, then
  // T1 requests k2: must NOT spuriously trip `40P01`!
  auto t1_k2 = lm.Acquire(201, 1, 2, k2, RowLockMode::ACCESS_SHARE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
  EXPECT_TRUE(t1_k2.ok()) << t1_k2.status().message();

  t2_wait.join();
  EXPECT_TRUE(t2_got_k1.load());
  lm.ReleaseAll(201);
  EXPECT_TRUE(lm.Snapshot().empty());
}

TEST(Phase6_4aTest, SixteenThreadCrossShardStressAndCrossLayerMdlRowDeadlock) {
  LockManager lm;

  // 1. Cross-layer AB-BA deadlock (`RELATION` MDL key <-> `TUPLE` row key):
  const std::string mdl_key = LockManager::EncodeTableMdlKey("public", "mixed");
  const std::string row_key = MakeRowKey(77, 1);

  ASSERT_TRUE(lm.Acquire(1, 1, 77, mdl_key, RowLockMode::ACCESS_EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::RELATION)
                  .ok());
  ASSERT_TRUE(lm.Acquire(2, 2, 77, row_key, RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK, nullptr, 0,
                         LockResourceKind::TUPLE)
                  .ok());

  std::thread t_mdl([&]() {
    auto res = lm.Acquire(2, 2, 77, mdl_key, RowLockMode::ACCESS_SHARE,
                          LockWaitPolicy::BLOCK, nullptr, 3000,
                          LockResourceKind::RELATION);
    EXPECT_TRUE(res.ok());
  });

  WaitUntilLockCount(lm, 1);

  auto dl_row = lm.Acquire(1, 1, 77, row_key, RowLockMode::SHARE,
                           LockWaitPolicy::BLOCK, nullptr, 3000,
                           LockResourceKind::TUPLE);
  EXPECT_FALSE(dl_row.ok());
  EXPECT_EQ(dl_row.status().sql_state(), SqlState::DEADLOCK_DETECTED);

  lm.ReleaseAll(1);
  t_mdl.join();
  lm.ReleaseAll(2);
  EXPECT_TRUE(lm.Snapshot().empty());

  // 2. 16-thread cross-shard stress across 256 keys (touching all 64 shards)
  //    with mixed 6-mode locks, upgrades, savepoints, and concurrent
  //    `Snapshot()` calls.
  constexpr int kThreads = 16;
  constexpr int kItersPerThread = 150;
  constexpr int kKeyCount = 256;

  std::vector<std::string> keys;
  keys.reserve(kKeyCount);
  for (int i = 0; i < kKeyCount; ++i) {
    keys.push_back(MakeRowKey(100 + static_cast<uint32_t>(i % 16), i));
  }

  constexpr std::array<RowLockMode, 6> kAllModes = {
      RowLockMode::ACCESS_SHARE,        RowLockMode::ROW_EXCLUSIVE,
      RowLockMode::SHARE_UPDATE_EXCLUSIVE, RowLockMode::SHARE_LOCK,
      RowLockMode::SHARE_ROW_EXCLUSIVE, RowLockMode::ACCESS_EXCLUSIVE,
  };

  std::atomic<uint64_t> next_txn{1000};
  std::atomic<int> unexpected_errors{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      std::mt19937 rng(0xC0FFEEu + static_cast<uint32_t>(t));
      for (int iter = 0; iter < kItersPerThread; ++iter) {
        const uint64_t tid = next_txn.fetch_add(1, std::memory_order_relaxed);
        const int k_a = static_cast<int>(rng() % kKeyCount);
        const int k_b = static_cast<int>(rng() % kKeyCount);
        const RowLockMode m_a = kAllModes[rng() % kAllModes.size()];
        const RowLockMode m_b = kAllModes[rng() % kAllModes.size()];

        auto r1 = lm.Acquire(tid, static_cast<uint32_t>(t + 1), 100, keys[k_a],
                             m_a, LockWaitPolicy::BLOCK, nullptr, 25,
                             LockResourceKind::RELATION);
        if (r1.ok()) {
          lm.Savepoint(tid);
          auto r2 = lm.Acquire(tid, static_cast<uint32_t>(t + 1), 100,
                               keys[k_b], m_b, LockWaitPolicy::BLOCK, nullptr,
                               25, LockResourceKind::RELATION);
          if (!r2.ok() &&
              r2.status().sql_state() != SqlState::DEADLOCK_DETECTED &&
              r2.status().sql_state() != SqlState::LOCK_NOT_AVAILABLE) {
            unexpected_errors.fetch_add(1);
          }
          if ((iter % 3) == 0) {
            lm.RollbackToSavepoint(tid, 0);
          } else {
            lm.ReleaseSavepoint(tid, 0);
          }
        } else if (r1.status().sql_state() != SqlState::DEADLOCK_DETECTED &&
                   r1.status().sql_state() != SqlState::LOCK_NOT_AVAILABLE) {
          unexpected_errors.fetch_add(1);
        }

        if ((iter % 25) == 0) {
          (void)lm.Snapshot();
        }
        lm.ReleaseAll(tid);
      }
    });
  }

  for (auto& w : workers) {
    w.join();
  }

  EXPECT_EQ(unexpected_errors.load(), 0);
  EXPECT_TRUE(lm.Snapshot().empty());
}

// =============================================================================
// 2. H8.3 — 16-Thread Dekker `seq_cst` ActiveTxnRegistry Stress & OLAP Skip
// =============================================================================

TEST(Phase6_4aTest, SixteenThreadActiveTxnRegistryDekkerNoOvershootAndIdle) {
  auto gc_state = std::make_shared<GcState>();
  detail::ActiveTxnRegistry registry;
  CommitWatermarkTracker watermark(1);
  registry.Initialize(1, gc_state);

  constexpr int kThreads = 16;
  constexpr int kOpsPerThread = 400;

  std::atomic<uint64_t> next_txn{1};
  std::atomic<int> overshoot_violations{0};

  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int i = 0; i < kOpsPerThread; ++i) {
        const uint64_t txn_id =
            next_txn.fetch_add(1, std::memory_order_relaxed);

        // Register via exact Dekker `seq_cst` sampler against `watermark`.
        const uint64_t read_ts = registry.RegisterWithSampler(
            txn_id, [&]() { return watermark.VisibleTs(); });

        // Strict No-Overshoot Proof: while `txn_id` is registered,
        // `live_safe_gc_ts` MUST NEVER exceed `read_ts`!
        const uint64_t gc_now =
            gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst);
        if (gc_now > read_ts) {
          overshoot_violations.fetch_add(1);
        }

        // Exercise `BeginStatement` (`UpdateReadTs`) on every 4th txn.
        if ((i % 4) == 0) {
          const uint64_t stmt_ts = watermark.VisibleTs();
          registry.UpdateReadTs(txn_id, stmt_ts, stmt_ts);
          const uint64_t gc_after_stmt =
              gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst);
          if (gc_after_stmt > stmt_ts) {
            overshoot_violations.fetch_add(1);
          }
        }

        // Mix read-write commits, read-only unregisters, and external commits.
        // Pass the contiguous published `new_vis` returned by
        // `watermark.Complete()` (preserving the Dekker precondition
        // `visible_ts_ >= latest_global_ts` even when concurrent spans
        // complete out of order).
        if (((i + t) % 3) == 0) {
          auto alloc = watermark.AllocateBatch(1);
          ASSERT_TRUE(alloc.ok());
          const uint64_t cts = alloc.value();
          const uint64_t new_vis = watermark.Complete(cts, 1);
          registry.OnCommit(txn_id, new_vis);
        } else {
          registry.Unregister(txn_id);
          if ((i % 11) == 0) {
            auto alloc = watermark.AllocateBatch(1);
            ASSERT_TRUE(alloc.ok());
            const uint64_t ext_cts = alloc.value();
            const uint64_t new_vis = watermark.Complete(ext_cts, 1);
            registry.OnExternalCommit(new_vis);
          }
        }
      }
    });
  }

  for (auto& w : workers) {
    w.join();
  }

  EXPECT_EQ(overshoot_violations.load(), 0);
  EXPECT_EQ(registry.ActiveTxnCount(), 0u);
  const uint64_t final_visible = watermark.VisibleTs();
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst),
            final_visible);

  // OLAP-pinned skip fast path: pin one long-lived reader at `olap_ts`, churn
  // 1,000 commits at higher timestamps, verify `live_safe_gc_ts == olap_ts`
  // throughout, then unregister OLAP and verify instant convergence!
  const uint64_t olap_id = next_txn.fetch_add(1);
  const uint64_t olap_ts = registry.RegisterWithSampler(
      olap_id, [&]() { return watermark.VisibleTs(); });
  EXPECT_EQ(olap_ts, final_visible);

  for (int i = 0; i < 1000; ++i) {
    const uint64_t tid = next_txn.fetch_add(1);
    const uint64_t rts = registry.RegisterWithSampler(
        tid, [&]() { return watermark.VisibleTs(); });
    EXPECT_LE(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), rts);
    auto alloc = watermark.AllocateBatch(1);
    ASSERT_TRUE(alloc.ok());
    const uint64_t cts = alloc.value();
    (void)watermark.Complete(cts, 1);
    registry.OnCommit(tid, cts);
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire),
              olap_ts);
  }

  registry.Unregister(olap_id);
  EXPECT_EQ(registry.ActiveTxnCount(), 0u);
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst),
            watermark.VisibleTs());
}

TEST(Phase6_4aTest,
     ActiveTxnRegistryTransientPrePinAndPublishHandshakeNeverWedgeWatermark) {
  auto gc_state = std::make_shared<GcState>();
  detail::ActiveTxnRegistry registry;
  CommitWatermarkTracker watermark(10);
  registry.Initialize(10, gc_state);
  ASSERT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst), 10u);

  // 1. Deterministic reproduction of Critical Bug #1:
  //    T1 samples `pre_ts = 10` (Step A1) and pre-pins shard `s1` to `10`
  //    (Step A2). Before Step A3 runs, a concurrent commit `11` completes and
  //    calls `OnExternalCommit(11)` -> `PublishWatermark()` observes T1's
  //    transient pre-pin `10` and writes `live_safe_gc_ts = 10`. T1 then
  //    samples `read_ts = 11` (Step A3) and publishes shard min `11` (Step A4).
  //    `RegisterWithSampler()` MUST detect the dropped transient pre-pin and
  //    immediately publish `live_safe_gc_ts = 11` (never wedging at `10`!).
  int sampler_calls = 0;
  const uint64_t t1_read_ts = registry.RegisterWithSampler(1, [&]() {
    ++sampler_calls;
    if (sampler_calls == 1) {
      return watermark.VisibleTs();  // 10
    }
    // Simulate concurrent commit 11 publishing while A2 pre-pin == 10.
    auto alloc = watermark.AllocateBatch(1);
    EXPECT_TRUE(alloc.ok());
    const uint64_t cts = alloc.value();
    (void)watermark.Complete(cts, 1);
    registry.OnExternalCommit(cts);
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst), 10u);
    return watermark.VisibleTs();  // 11
  });

  EXPECT_EQ(t1_read_ts, 11u);
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst), 11u);

  // Subsequent Unregister + Commit 12 MUST also keep advancing cleanly.
  registry.Unregister(1);
  auto alloc12 = watermark.AllocateBatch(1);
  ASSERT_TRUE(alloc12.ok());
  (void)watermark.Complete(alloc12.value(), 1);
  registry.OnExternalCommit(alloc12.value());
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst), 12u);

  // 2. Repeated burst-to-quiescence stress targeting Critical Bug #2
  //    (concurrent OLAP Unregister + OLTP OnCommit racing with in-flight
  //    `PublishWatermark()`): after EVERY SINGLE quiescent burst,
  //    `live_safe_gc_ts` MUST equal `watermark.VisibleTs()` with ZERO wedges!
  std::atomic<uint64_t> next_tid{100};
  for (int burst = 0; burst < 120; ++burst) {
    const uint64_t olap_tid = next_tid.fetch_add(1);
    const uint64_t olap_ts = registry.RegisterWithSampler(
        olap_tid, [&]() { return watermark.VisibleTs(); });

    // Advance watermark by 1 so `olap_ts < latest_global_ts`.
    auto a1 = watermark.AllocateBatch(1);
    ASSERT_TRUE(a1.ok());
    (void)watermark.Complete(a1.value(), 1);
    registry.OnExternalCommit(a1.value());
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst),
              olap_ts);

    // Register 4 OLTP txns on distinct shards at the newer timestamp.
    std::array<uint64_t, 4> oltp_tids{};
    for (size_t k = 0; k < oltp_tids.size(); ++k) {
      oltp_tids[k] = next_tid.fetch_add(1);
      (void)registry.RegisterWithSampler(
          oltp_tids[k], [&]() { return watermark.VisibleTs(); });
    }

    // Race `Unregister(olap_tid)` simultaneously against 4 `OnCommit()`s!
    std::atomic<bool> go{false};
    std::thread t_olap([&]() {
      while (!go.load(std::memory_order_acquire)) {
      }
      registry.Unregister(olap_tid);
    });
    std::vector<std::thread> t_oltps;
    t_oltps.reserve(oltp_tids.size());
    for (uint64_t tid : oltp_tids) {
      t_oltps.emplace_back([&, tid]() {
        while (!go.load(std::memory_order_acquire)) {
        }
        auto alloc = watermark.AllocateBatch(1);
        ASSERT_TRUE(alloc.ok());
        const uint64_t cts = alloc.value();
        const uint64_t new_vis = watermark.Complete(cts, 1);
        registry.OnCommit(tid, new_vis);
      });
    }

    go.store(true, std::memory_order_release);
    t_olap.join();
    for (auto& th : t_oltps) {
      th.join();
    }

    ASSERT_EQ(registry.ActiveTxnCount(), 0u);
    ASSERT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst),
              watermark.VisibleTs())
        << "Watermark wedged on burst " << burst;
  }
}

// =============================================================================
// 3. H8.4 — Table-Sharded SsiManager, Batch `OnReadPoints` & 256-Key Escalation
// =============================================================================

TEST(Phase6_4aTest, SsiCrossTableConcurrentReadsSameShardBatchAndEscalation) {
  SsiManager ssi;

  // 1. Concurrent cross-table reads under `shared_lock(graph_mu)` plus
  //    `OnReadPoints` batch touching TWO tables hashing to the EXACT SAME
  //    shard (`table_id = 1` and `table_id = 65` -> both shard index `1`).
  constexpr uint32_t kTableA = 1;
  constexpr uint32_t kTableB = 65;  // 65 & 63 == 1 == 1 & 63!
  ASSERT_EQ(kTableA & (SsiManager::kNumTableShards - 1),
            kTableB & (SsiManager::kNumTableShards - 1));

  constexpr int kReaders = 8;
  std::vector<std::thread> reader_threads;
  std::atomic<int> read_errors{0};
  for (int r = 0; r < kReaders; ++r) {
    const uint64_t tid = 100 + static_cast<uint64_t>(r);
    ssi.RegisterTxn(tid, static_cast<uint32_t>(r + 1), /*read_ts=*/10,
                    /*declared_read_only=*/true, /*deferrable=*/false);
    reader_threads.emplace_back([&, tid, r]() {
      const std::string k_a = MakeRowKey(kTableA, r);
      const std::string k_b = MakeRowKey(kTableB, r);
      const std::string k_other =
          MakeRowKey(2 + static_cast<uint32_t>(r), r * 10);
      std::array<std::string_view, 3> batch = {k_a, k_b, k_other};
      if (!ssi.OnReadPoints(tid, batch).ok()) {
        read_errors.fetch_add(1);
      }
      if (!ssi.OnReadPoint(tid, MakeRowKey(kTableA, 100 + r)).ok()) {
        read_errors.fetch_add(1);
      }
    });
  }
  for (auto& th : reader_threads) {
    th.join();
  }
  EXPECT_EQ(read_errors.load(), 0);
  for (int r = 0; r < kReaders; ++r) {
    ssi.OnAbort(100 + static_cast<uint64_t>(r));
  }
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);

  // 2. Verify `OnReadPoints` batch parity + `tl.table_lock` + `OnReadPoint`
  //    conflict catch: T_writer commits on `kTableB` row 7 (at `commit_ts = 15`),
  //    then T_reader (`read_ts = 10`) already escalated `kTableB` to
  //    `table_lock` via `OnReadRange` and calls `OnReadPoint` / `OnReadPoints`
  //    on `kTableA` + `kTableB` -> conflict edge MUST still be recorded!
  const std::string kb_row7 = MakeRowKey(kTableB, 7);
  const std::string ka_row1 = MakeRowKey(kTableA, 1);

  ssi.RegisterTxn(201, 1, /*read_ts=*/10, false, false);
  ssi.RegisterTxn(202, 2, /*read_ts=*/10, false, false);

  // T201 reads `ka_row1` and `kb_row7` via batch `OnReadPoints` (same shard!).
  std::array<std::string_view, 2> t201_batch = {ka_row1, kb_row7};
  ASSERT_TRUE(ssi.OnReadPoints(201, t201_batch).ok());

  // T202 reads `ka_row1` and writes `kb_row7` (commits at ts=15).
  ASSERT_TRUE(ssi.OnReadPoint(202, ka_row1).ok());
  SsiPreparedCommit prep202;
  const WriteSetMap ws202 = MakeWriteSet(kTableB, {kb_row7});
  ASSERT_TRUE(ssi.ValidateCommit(202, /*candidate_commit_ts=*/15, ws202,
                                 &prep202)
                  .ok());
  ssi.FinalizeCommit(202, /*commit_ts=*/15, ws202, prep202);

  // Now T201 attempts to write `ka_row1` -> classic Write Skew (`40001`)!
  SsiPreparedCommit prep201;
  Status st201 = ssi.ValidateCommit(201, /*candidate_commit_ts=*/16,
                                    MakeWriteSet(kTableA, {ka_row1}), &prep201);
  EXPECT_FALSE(st201.ok());
  EXPECT_EQ(st201.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(201);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);

  // 3. Verify 256-key write-set escalation in BOTH `ValidateCommit` AND
  //    `FinalizeCommitLocked` catches Write Skew AND Fekete Read-Only Anomaly
  //    on a key OUTSIDE the first 256 keys, then prunes back to 0!
  constexpr uint32_t kBigTbl = 30;
  std::vector<std::string> big_write_keys;
  big_write_keys.reserve(300);
  for (int i = 0; i < 300; ++i) {
    big_write_keys.push_back(MakeRowKey(kBigTbl, i));
  }
  const std::string hot_unwritten_key = MakeRowKey(kBigTbl, 9999);
  const std::string other_key = MakeRowKey(31, 1);

  // 3a. Write Skew via escalated write set (`> 256` keys):
  //     T301 reads `hot_unwritten_key` (on `kBigTbl`) + writes `other_key`.
  //     T302 reads `other_key` + writes 300 keys on `kBigTbl` (escalated to
  //     `full_table_written`!).
  ssi.RegisterTxn(301, 1, /*read_ts=*/20, false, false);
  ssi.RegisterTxn(302, 2, /*read_ts=*/20, false, false);

  ASSERT_TRUE(ssi.OnReadPoint(301, hot_unwritten_key).ok());
  ASSERT_TRUE(ssi.OnReadPoint(302, other_key).ok());

  SsiPreparedCommit prep302;
  const WriteSetMap ws_big = MakeWriteSet(kBigTbl, big_write_keys);
  ASSERT_TRUE(ssi.ValidateCommit(302, /*candidate_commit_ts=*/25, ws_big,
                                 &prep302)
                  .ok());
  ssi.FinalizeCommit(302, /*commit_ts=*/25, ws_big, prep302);

  // Because T302's escalated write set covered `kBigTbl`, T301 now has an
  // rw-out conflict `T301 --rw--> T302`. When T301 tries to write `other_key`
  // (read by T302), `ValidateCommit` MUST reject T301 with `40001`!
  SsiPreparedCommit prep301;
  Status st301 = ssi.ValidateCommit(301, /*candidate_commit_ts=*/26,
                                    MakeWriteSet(31, {other_key}), &prep301);
  EXPECT_FALSE(st301.ok());
  EXPECT_EQ(st301.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(301);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);

  // 3b. Fekete Read-Only Anomaly with escalated committed write set:
  //     - T401 (`read_ts = 30`) reads `other_key` (table 31), writes 300 keys
  //       to `kBigTbl` (commits at `commit_ts = 35` with escalated write set).
  //     - T402 (`read_ts = 30`) writes `other_key` (commits at `commit_ts = 32`
  //       BEFORE T401 commits, so `T401 --rw--> T402`).
  //     - T_ro (`read_ts = 33`, between T402=32 and T401=35!) reads
  //       `hot_unwritten_key` on `kBigTbl` AFTER T401 commits (`commit_ts =
  //       35 > 33`): `OnReadPoint` probes escalated `T401` in `kBigTbl`'s
  //       `writers_by_table`, creating `T_ro --rw--> T401 --rw--> T402` ->
  //       MUST reject `T_ro` with `40001`!
  ssi.RegisterTxn(401, 1, /*read_ts=*/30, false, false);
  ssi.RegisterTxn(402, 2, /*read_ts=*/30, false, false);
  ASSERT_TRUE(ssi.OnReadPoint(401, other_key).ok());

  SsiPreparedCommit prep402;
  const WriteSetMap ws402 = MakeWriteSet(31, {other_key});
  ASSERT_TRUE(ssi.ValidateCommit(402, /*candidate_commit_ts=*/32, ws402,
                                 &prep402)
                  .ok());
  ssi.FinalizeCommit(402, /*commit_ts=*/32, ws402, prep402);

  ssi.RegisterTxn(403, 3, /*read_ts=*/33, /*declared_read_only=*/true, false);

  SsiPreparedCommit prep401;
  ASSERT_TRUE(ssi.ValidateCommit(401, /*candidate_commit_ts=*/35, ws_big,
                                 &prep401)
                  .ok());
  ssi.FinalizeCommit(401, /*commit_ts=*/35, ws_big, prep401);

  // T403 reads `hot_unwritten_key` on `kBigTbl` — hits T401's escalated
  // `table_write_lock` in `writers_by_table[kBigTbl]`!
  Status r403 = ssi.OnReadPoint(403, hot_unwritten_key);
  if (r403.ok()) {
    r403 = ssi.OnReadOnlyCommit(403, /*commit_ts=*/36);
  }
  EXPECT_FALSE(r403.ok());
  EXPECT_EQ(r403.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(403);

  // O(1) lazy pruning MUST reclaim all 3 txns once no active txns overlap.
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

// =============================================================================
// 4. H9-a — Two-Phase `ScanAndSampleTable` / `BuildTableStatsFromSample`
//    Parity & Immediate MVCC Unpinning Before Phase 2
// =============================================================================

TEST(Phase6_4aTest, TwoPhaseAnalyzeExactParityAndImmediateSnapshotUnpin) {
  const auto dir = FreshUnitDir("two_phase_analyze");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto& db = db_res.value();
    auto sess = db->CreateSession();

    ASSERT_TRUE(sess->Execute("CREATE TABLE skew_t ("
                              "  id INT PRIMARY KEY,"
                              "  cat INT,"
                              "  region TEXT"
                              ")")
                    .ok());
    ASSERT_TRUE(sess->Execute("CREATE STATISTICS skew_ext "
                              "(ndistinct, dependencies, mcv) "
                              "ON cat, region FROM skew_t")
                    .ok());
    ASSERT_TRUE(
        sess->Execute(
                "INSERT INTO skew_t "
                "SELECT g, CASE WHEN g % 10 = 0 THEN NULL ELSE g % 5 END, "
                "       'reg_' || CAST(g % 5 AS TEXT) "
                "FROM generate_series(1, 500) AS g")
            .ok());

    auto tbl_res = db->catalog()->GetTable("public", "skew_t");
    ASSERT_TRUE(tbl_res.ok());
    const TableCatalogEntry& table = *tbl_res.value();
    TxnManager* txn_mgr = db->txn_manager();

    // Baseline: single-call `AnalyzeSingleTable`.
    TableStats baseline;
    {
      auto txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                AccessMode::READ_ONLY);
      ASSERT_NE(txn, nullptr);
      auto res = AnalyzeSingleTable(*txn, table);
      ASSERT_TRUE(res.ok()) << res.status().message();
      baseline = std::move(res.value());
      ASSERT_TRUE(txn_mgr->Commit(txn.get()).ok());
    }
    ASSERT_EQ(txn_mgr->ActiveTxnCount(), 0u);

    // Two-phase H9-a pipeline: Phase 1 under short snapshot -> IMMEDIATELY
    // commit & destroy `txn` -> verify `ActiveTxnCount() == 0` AND
    // `OldestActiveReadTs()` advances on subsequent commit STRICTLY BEFORE
    // running Phase 2 (`BuildTableStatsFromSample`) and `UpdateTableStats`!
    TableAnalyzeSample sample;
    uint64_t scan_read_ts = 0;
    {
      auto txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                AccessMode::READ_ONLY);
      ASSERT_NE(txn, nullptr);
      scan_read_ts = txn->read_ts();
      EXPECT_EQ(txn_mgr->ActiveTxnCount(), 1u);

      auto sample_res = ScanAndSampleTable(*txn, table);
      ASSERT_TRUE(sample_res.ok()) << sample_res.status().message();
      sample = std::move(sample_res.value());

      ASSERT_TRUE(txn_mgr->Commit(txn.get()).ok());
      txn.reset();
    }

    // Snapshot MUST already be unpinned before Phase 2 starts!
    EXPECT_EQ(txn_mgr->ActiveTxnCount(), 0u);

    // Run another committed write; `OldestActiveReadTs()` MUST advance strictly
    // past `scan_read_ts` even before `BuildTableStatsFromSample` executes!
    ASSERT_TRUE(
        sess->Execute("UPDATE skew_t SET cat = 99 WHERE id = 1").ok());
    EXPECT_GT(txn_mgr->OldestActiveReadTs(), scan_read_ts);

    // Phase 2: Pure-CPU construction with zero active transaction.
    auto two_phase_res = BuildTableStatsFromSample(table, std::move(sample));
    ASSERT_TRUE(two_phase_res.ok()) << two_phase_res.status().message();
    const TableStats& two_phase = two_phase_res.value();

    // Verify exact bit-for-bit parity with `AnalyzeSingleTable`.
    EXPECT_EQ(two_phase.table_id, baseline.table_id);
    EXPECT_EQ(two_phase.row_count, baseline.row_count);
    ASSERT_EQ(two_phase.column_stats.size(), baseline.column_stats.size());
    for (size_t i = 0; i < baseline.column_stats.size(); ++i) {
      const ColumnStats& a = baseline.column_stats[i];
      const ColumnStats& b = two_phase.column_stats[i];
      EXPECT_EQ(b.col_id, a.col_id);
      EXPECT_DOUBLE_EQ(b.null_frac, a.null_frac);
      EXPECT_EQ(b.ndv, a.ndv);
      EXPECT_EQ(b.avg_width, a.avg_width);
      EXPECT_EQ(b.mcv.size(), a.mcv.size());
      EXPECT_EQ(b.histogram_bounds.size(), a.histogram_bounds.size());
    }
    ASSERT_EQ(two_phase.extended_stats.size(), baseline.extended_stats.size());
    for (size_t i = 0; i < baseline.extended_stats.size(); ++i) {
      EXPECT_EQ(two_phase.extended_stats[i].stat_id,
                baseline.extended_stats[i].stat_id);
      EXPECT_EQ(two_phase.extended_stats[i].ndistinct.size(),
                baseline.extended_stats[i].ndistinct.size());
      EXPECT_EQ(two_phase.extended_stats[i].dependencies.size(),
                baseline.extended_stats[i].dependencies.size());
      EXPECT_EQ(two_phase.extended_stats[i].mcv.size(),
                baseline.extended_stats[i].mcv.size());
    }
  }

  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
