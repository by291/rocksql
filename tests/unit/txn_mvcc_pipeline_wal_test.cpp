// =============================================================================
// tests/unit/txn_mvcc_pipeline_wal_test.cpp — Pipeline, WAL & Streaming Tests
// =============================================================================
//
// Exercises:
//   - 3-stage pipelined commit overlap, WAL sync coalescing, Stage 1 vs
//     in-flight Stage 2 conflict checks, and Stage 2 fail-stop poisoning
//   - Decoupled WAL sync convoy elimination and out-of-order fail-stop safety
//   - Change stream commit integration, resync on concurrent subscribe, and
//     full-table rewrite change-capture suppression
//   - Chunked pre-write isolation, SSI escalation, tombstone-heavy iterator
//     cancellation, and committed-data spill iteration
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/obs/session_activity.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "tests/unit/txn_mvcc_test_helpers.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_commit_participant.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;
using rocksql::test_helpers::MakeRowKey;
using rocksql::test_helpers::MakeRowValue;

TEST(TxnMvccTest, PipelinedThreeStageCommitOverlapsAndCoalescesSyncWal) {
  test::ScopedTempDir tmp("rocksql_txn_pipelined_sync_wal_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 0;
  gc_cfg.max_batch_size = 64;
  gc_cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
  TxnManager mgr(eng.get(), /*sync_wal=*/true, gc_cfg);

  // Deterministic overlap test:
  //   1. Batch 1 (`t1`) completes Stage 1 (`WriteBatch(sync=false)`) and enters
  //      Stage 2 `BeforeWalSyncHook`, pausing right before `SyncWAL()`.
  //   2. Because Batch 1 already handed off Stage 1 leadership, Batch 2 (`t2`)
  //      runs Stage 1 (`BeforeWriteBatchHook` + `WriteBatch(sync=false)`)
  //      CONCURRENTLY while Batch 1 is still paused in Stage 2!
  //   3. Releasing Batch 1 triggers ONE `SyncWAL()` covering BOTH batches so
  //      Batch 2 skips `SyncWAL()` (`coalesced_wal_syncs == 1`).
  std::mutex sync_mu;
  std::condition_variable sync_cv;
  bool batch1_in_wal_sync = false;
  bool batch2_passed_stage1_hook = false;
  bool release_batch1_wal_sync = false;
  int wb_hook_calls = 0;
  int wal_sync_hook_calls = 0;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t) -> Status {
    std::lock_guard<std::mutex> lock(sync_mu);
    ++wb_hook_calls;
    if (wb_hook_calls == 2) {
      batch2_passed_stage1_hook = true;
      sync_cv.notify_all();
    }
    return Status::Ok();
  });

  mgr.SetBeforeWalSyncHookForTest([&](uint64_t max_ts) -> Status {
    std::unique_lock<std::mutex> lock(sync_mu);
    ++wal_sync_hook_calls;
    if (max_ts == 1) {
      batch1_in_wal_sync = true;
      sync_cv.notify_all();
      sync_cv.wait(lock, [&]() { return release_batch1_wal_sync; });
    }
    return Status::Ok();
  });

  auto t1 = mgr.Begin();
  ASSERT_TRUE(
      t1->BufferPut(MakeRowKey(1, 1), MakeRowValue(101), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(
      t2->BufferPut(MakeRowKey(1, 2), MakeRowValue(202), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });

  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch1_in_wal_sync; }));
  }

  // While Batch 1 is still parked in Stage 2, VisibleTs() MUST remain 0.
  EXPECT_EQ(mgr.CurrentTimestamp(), 0u);

  // Batch 2 must enter and complete Stage 1 WITHOUT waiting for Batch 1's
  // Stage 2 `SyncWAL()`.
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch2_passed_stage1_hook; }));
  }

  // Wait deterministically for Batch 2's Stage 1 to publish `written_to_wal_ts_
  // >= 2` (exact happens-before signal proving Batch 2's `WriteBatch(sync=false)`
  // completed before Batch 1 starts `SyncWAL()`).
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (mgr.WrittenToWalTsForTest() < 2u &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_GE(mgr.WrittenToWalTsForTest(), 2u);

  {
    std::lock_guard<std::mutex> lock(sync_mu);
    release_batch1_wal_sync = true;
  }
  sync_cv.notify_all();

  th1.join();
  th2.join();

  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st2.ok()) << st2.message();
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);

  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 2u);
  EXPECT_EQ(stats.committed_txns, 2u);
  EXPECT_EQ(stats.wal_sync_calls, 1u);
  EXPECT_EQ(stats.coalesced_wal_syncs, 1u);
  EXPECT_EQ(wal_sync_hook_calls, 1);

  // Clear hooks and run concurrent multi-thread stress pass under `sync_wal=true`.
  mgr.SetBeforeWriteBatchHookForTest(nullptr);
  mgr.SetBeforeWalSyncHookForTest(nullptr);

  constexpr int kThreads = 6;
  constexpr int kTxnsPerThread = 10;
  std::vector<std::thread> workers;
  std::atomic<int> failures{0};
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int i = 0; i < kTxnsPerThread; ++i) {
        auto tx = mgr.Begin();
        const int32_t pk = 1000 + t * 100 + i;
        if (!tx->BufferPut(MakeRowKey(1, pk), MakeRowValue(pk),
                           WriteIntent::INSERT)
                 .ok() ||
            !tx->CommitStatement().ok() || !mgr.Commit(tx.get()).ok()) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(mgr.CurrentTimestamp(),
            static_cast<uint64_t>(2 + kThreads * kTxnsPerThread));

  const CommitPipelineStats after = mgr.GetCommitPipelineStats();
  EXPECT_EQ(after.wal_sync_calls + after.coalesced_wal_syncs,
            after.total_batches);

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(MakeRowKey(1, 1)).value().value(), MakeRowValue(101));
  EXPECT_EQ(reader->Get(MakeRowKey(1, 2)).value().value(), MakeRowValue(202));
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest, Stage1ConflictCheckSeesInFlightStage2MemTableWrites) {
  test::ScopedTempDir tmp("rocksql_txn_stage1_inflight_conflict_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/true);

  const std::string k_dup = MakeRowKey(1, 1);
  const std::string k_upd = MakeRowKey(1, 2);
  const std::string k_ins_del = MakeRowKey(1, 3);
  const std::string k_ssi_a = MakeRowKey(2, 1);
  const std::string k_ssi_b = MakeRowKey(2, 2);

  // Seed `k_upd`, `k_ssi_a`, `k_ssi_b` at ts=1.
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_upd, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(
        seed->BufferPut(k_ssi_a, MakeRowValue(1), WriteIntent::INSERT).ok());
    ASSERT_TRUE(
        seed->BufferPut(k_ssi_b, MakeRowValue(1), WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }
  ASSERT_EQ(mgr.CurrentTimestamp(), 1u);

  // Take `t_snap` at ts=1 (before `k_ins_del` exists) and `t_upd_conflict` at ts=1.
  auto t_snap_ins_del = mgr.Begin();
  auto t_upd_conflict = mgr.Begin();
  auto t_dup_conflict = mgr.Begin();
  ASSERT_EQ(t_snap_ins_del->read_ts(), 1u);

  // Insert `k_ins_del` at ts=2 so it can be deleted in Batch A (ts=3) while
  // Batch A is held in Stage 2.
  {
    auto t_ins = mgr.Begin();
    ASSERT_TRUE(
        t_ins->BufferPut(k_ins_del, MakeRowValue(55), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t_ins->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_ins.get()).ok());
  }
  ASSERT_EQ(mgr.CurrentTimestamp(), 2u);

  // Batch A (`ts = 3`): inserts `k_dup`, updates `k_upd`, deletes `k_ins_del`.
  // Hold Batch A inside Stage 2 (`VisibleTs()` stays 2, `AllocatedTs()` == 3).
  std::mutex sync_mu;
  std::condition_variable sync_cv;
  bool batch_a_in_stage2 = false;
  bool release_batch_a = false;
  uint64_t hold_target_ts = 3;

  mgr.SetBeforeWalSyncHookForTest([&](uint64_t max_ts) -> Status {
    std::unique_lock<std::mutex> lock(sync_mu);
    if (max_ts == hold_target_ts) {
      batch_a_in_stage2 = true;
      sync_cv.notify_all();
      sync_cv.wait(lock, [&]() { return release_batch_a; });
    }
    return Status::Ok();
  });

  auto batch_a = mgr.Begin();
  ASSERT_TRUE(
      batch_a->BufferPut(k_dup, MakeRowValue(11), WriteIntent::INSERT).ok());
  ASSERT_TRUE(
      batch_a->BufferPut(k_upd, MakeRowValue(22), WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(batch_a->BufferDelete(k_ins_del).ok());
  ASSERT_TRUE(batch_a->CommitStatement().ok());

  Status st_a = Status::Ok();
  std::thread th_a([&]() { st_a = mgr.Commit(batch_a.get()); });
  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch_a_in_stage2; }));
  }

  // `VisibleTs()` is still 2 while Batch A's ts=3 mutations reside in MemTable!
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);

  // 1. Concurrent INSERT on `k_dup` MUST see Batch A's in-flight MemTable write
  //    in Stage 1 and fail immediately with 23505 (WITHOUT waiting for Stage 2).
  ASSERT_TRUE(
      t_dup_conflict->BufferPut(k_dup, MakeRowValue(99), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_dup_conflict->CommitStatement().ok());
  Status st_dup = mgr.Commit(t_dup_conflict.get());
  EXPECT_EQ(st_dup.sql_state(), SqlState::UNIQUE_VIOLATION);
  mgr.Abort(t_dup_conflict.get());

  // 2. Concurrent UPDATE on `k_upd` MUST see Batch A's ts=3 MemTable write and
  //    fail immediately with 40001.
  ASSERT_TRUE(
      t_upd_conflict
          ->BufferPut(k_upd, MakeRowValue(88), WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(t_upd_conflict->CommitStatement().ok());
  Status st_upd = mgr.Commit(t_upd_conflict.get());
  EXPECT_EQ(st_upd.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t_upd_conflict.get());

  // 3. Concurrent UPDATE on `k_ins_del` (absent at read_ts=1, inserted@2,
  //    deleted@3 in-flight!) MUST probe `[2, base_ts=3]` using
  //    `in_flight_table_write_ts_` + `BatchHasPutInTimestampRange` and fail
  //    immediately with 40001!
  ASSERT_TRUE(t_snap_ins_del
                  ->BufferPut(k_ins_del, MakeRowValue(77),
                              WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(t_snap_ins_del->CommitStatement().ok());
  Status st_ins_del = mgr.Commit(t_snap_ins_del.get());
  EXPECT_EQ(st_ins_del.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t_snap_ins_del.get());

  // Release Batch A.
  {
    std::lock_guard<std::mutex> lock(sync_mu);
    release_batch_a = true;
  }
  sync_cv.notify_all();
  th_a.join();
  ASSERT_TRUE(st_a.ok()) << st_a.message();
  EXPECT_EQ(mgr.CurrentTimestamp(), 3u);

  // 4. SSI Pipeline Gate: hold `SERIALIZABLE` S1 in Stage 2 (`ts = 4`);
  //    `SERIALIZABLE` S2 (forming a write-skew cycle with S1) MUST wait for
  //    S1's Stage 3 `FinalizeCommitBatch()` before validating and fail 40001!
  {
    std::lock_guard<std::mutex> lock(sync_mu);
    batch_a_in_stage2 = false;
    release_batch_a = false;
    hold_target_ts = 4;
  }

  auto s1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  auto s2 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  EXPECT_EQ(s1->Get(k_ssi_a).value().value(), MakeRowValue(1));
  EXPECT_EQ(s2->Get(k_ssi_b).value().value(), MakeRowValue(1));
  ASSERT_TRUE(
      s1->BufferPut(k_ssi_b, MakeRowValue(10), WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(s1->CommitStatement().ok());
  ASSERT_TRUE(
      s2->BufferPut(k_ssi_a, MakeRowValue(20), WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(s2->CommitStatement().ok());

  Status st_s1 = Status::Ok();
  Status st_s2 = Status::Ok();
  std::atomic<bool> s2_finished{false};

  std::thread th_s1([&]() { st_s1 = mgr.Commit(s1.get()); });
  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch_a_in_stage2; }));
  }

  std::thread th_s2([&]() {
    st_s2 = mgr.Commit(s2.get());
    s2_finished.store(true, std::memory_order_release);
  });

  // S2 must remain blocked on `in_flight_ssi_batches_ == 0` until S1 finishes.
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  EXPECT_FALSE(s2_finished.load(std::memory_order_acquire));

  {
    std::lock_guard<std::mutex> lock(sync_mu);
    release_batch_a = true;
  }
  sync_cv.notify_all();

  th_s1.join();
  th_s2.join();
  ASSERT_TRUE(st_s1.ok()) << st_s1.message();
  EXPECT_EQ(st_s2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(s2.get());
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
}

TEST(TxnMvccTest,
     Stage2SyncWalFailurePoisonsFailStopFreezesVisibleTsAndWakesBarrier) {
  test::ScopedTempDir tmp("rocksql_txn_stage2_poison_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/true);
  auto cat = Catalog::Load(eng.get(), /*sync_wal=*/true).value();

  // Seed one committed row at ts=1 so `VisibleTs()` starts at 1.
  const std::string k_seed = MakeRowKey(1, 1);
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_seed, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }
  ASSERT_EQ(mgr.CurrentTimestamp(), 1u);

  // Attach a subscriber to verify ZERO events are published for poisoned
  // batches.
  auto sub = mgr.change_stream()->Subscribe();

  std::mutex sync_mu;
  std::condition_variable sync_cv;
  bool batch1_in_wal_sync = false;
  bool batch2_stage1_done = false;
  bool release_batch1_fail = false;
  int wb_calls = 0;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t) -> Status {
    std::lock_guard<std::mutex> lock(sync_mu);
    ++wb_calls;
    if (wb_calls == 2) {
      batch2_stage1_done = true;
      sync_cv.notify_all();
    }
    return Status::Ok();
  });

  mgr.SetBeforeWalSyncHookForTest([&](uint64_t max_ts) -> Status {
    std::unique_lock<std::mutex> lock(sync_mu);
    if (max_ts == 2) {
      batch1_in_wal_sync = true;
      sync_cv.notify_all();
      sync_cv.wait(lock, [&]() { return release_batch1_fail; });
      return Status::Error(SqlState::INTERNAL_ERROR, "injected SyncWAL EIO");
    }
    return Status::Ok();
  });

  // Batch 1 (`ts=2`, SERIALIZABLE) enters Stage 2 and pauses before failing.
  auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  ASSERT_TRUE(
      t1->BufferPut(MakeRowKey(1, 2), MakeRowValue(20), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  // Batch 2 (`ts=3`, non-SSI) overlaps in Stage 1 and queues behind Batch 1.
  auto t2 = mgr.Begin();
  ASSERT_TRUE(
      t2->BufferPut(MakeRowKey(1, 3), MakeRowValue(30), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  // Batch 3 (DDL barrier) queues behind Batch 2 and blocks in barrier drain.
  auto ddl_txn = mgr.Begin();
  {
    CreateTableRequest req;
    req.table_name = "poison_barrier_tbl";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"id"};
    ASSERT_TRUE(cat->CreateTableInTxn(req, ddl_txn.get()).ok());
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  Status st_ddl = Status::Ok();

  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch1_in_wal_sync; }));
  }

  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch2_stage1_done; }));
  }
  // Wait for `t2` to enter MemTable (finishing Stage 1) before starting DDL
  // barrier so `ddl_txn` becomes Stage 1 Leader and blocks in barrier drain.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = eng->GetAtTimestamp(MakeRowKey(1, 3), 3, nullptr);
    if (res.ok() && res.value()) {
      break;
    }
    std::this_thread::yield();
  }
  std::thread th_ddl([&]() { st_ddl = mgr.Commit(ddl_txn.get(), cat.get()); });
  std::this_thread::sleep_for(std::chrono::milliseconds(15));

  // Inject the Stage 2 `SyncWAL()` failure on Batch 1.
  {
    std::lock_guard<std::mutex> lock(sync_mu);
    release_batch1_fail = true;
  }
  sync_cv.notify_all();

  th1.join();
  th2.join();
  th_ddl.join();

  // All three in-flight commits MUST fail cleanly with the latched WAL error.
  EXPECT_EQ(st1.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_NE(st1.message().find("injected SyncWAL EIO"), std::string::npos);
  EXPECT_EQ(st2.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_NE(st2.message().find("injected SyncWAL EIO"), std::string::npos);
  EXPECT_EQ(st_ddl.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_NE(st_ddl.message().find("injected SyncWAL EIO"), std::string::npos);

  // `VisibleTs()` MUST remain strictly frozen at 1 (neither ts=2 nor ts=3
  // became visible to readers!).
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  // `ChangeStream` MUST NOT have published any poisoned writes.
  std::vector<ChangeBatch> polled;
  EXPECT_EQ(mgr.change_stream()->Poll(&sub, /*timeout_ms=*/0, &polled),
            ChangePollStatus::TIMEOUT);
  EXPECT_TRUE(polled.empty());

  // Clean up aborted transactions; SSI must have unwound cleanly.
  mgr.Abort(t1.get());
  mgr.Abort(t2.get());
  mgr.Abort(ddl_txn.get());
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

  // Any subsequent `Commit()` MUST fail immediately with the latched error,
  // while readers pinned at `VisibleTs() == 1` only see `k_seed`.
  auto t_after = mgr.Begin();
  EXPECT_EQ(t_after->read_ts(), 1u);
  EXPECT_EQ(t_after->Get(k_seed).value().value(), MakeRowValue(10));
  EXPECT_FALSE(t_after->Get(MakeRowKey(1, 2)).value().has_value());
  EXPECT_FALSE(t_after->Get(MakeRowKey(1, 3)).value().has_value());
  ASSERT_TRUE(
      t_after
          ->BufferPut(MakeRowKey(1, 99), MakeRowValue(99), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_after->CommitStatement().ok());
  Status st_after = mgr.Commit(t_after.get());
  EXPECT_EQ(st_after.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_NE(st_after.message().find("injected SyncWAL EIO"), std::string::npos);
  mgr.Abort(t_after.get());
}

TEST(TxnMvccTest, ChangeStreamIntegrationWithCommittedTransactions) {
  test::ScopedTempDir tmp("rocksql_txn_change_stream_integration_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k_t1_1 = MakeRowKey(1, 1);
  const std::string k_t1_2 = MakeRowKey(1, 2);
  const std::string k_t2_1 = MakeRowKey(2, 1);
  const std::string v_ins = MakeRowValue(100);
  const std::string v_upd = MakeRowValue(200);

  // Zero-subscriber fast path before subscribing.
  ASSERT_NE(mgr.change_stream(), nullptr);
  EXPECT_FALSE(mgr.change_stream()->HasAnySubscriber());
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(seed->BufferPut(k_t1_1, v_ins, WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  // Subscribe strictly to table 1 (`attached_visible_ts == 1`).
  auto sub = mgr.change_stream()->Subscribe({1});
  EXPECT_TRUE(mgr.change_stream()->HasAnySubscriber());
  EXPECT_EQ(sub.attached_visible_ts(), 1u);

  // Commit 1: PUT on table 1 + PUT on unsubscribed table 2.
  {
    auto t = mgr.Begin();
    ASSERT_TRUE(t->BufferPut(k_t1_2, v_ins, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->BufferPut(k_t2_1, v_ins, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }

  // Conflicted/aborted transaction on table 1 MUST NOT appear on ChangeStream.
  {
    auto t_dup = mgr.Begin();
    ASSERT_TRUE(t_dup->BufferPut(k_t1_1, v_upd, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t_dup->CommitStatement().ok());
    EXPECT_EQ(mgr.Commit(t_dup.get()).sql_state(), SqlState::UNIQUE_VIOLATION);
    mgr.Abort(t_dup.get());
  }

  // Commit 2: UPDATE on `k_t1_1` + DELETE on `k_t1_2`.
  {
    auto t = mgr.Begin();
    ASSERT_TRUE(
        t->BufferPut(k_t1_1, v_upd, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->BufferDelete(k_t1_2).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }

  std::vector<ChangeBatch> batches;
  ASSERT_EQ(mgr.change_stream()->Poll(&sub, /*timeout_ms=*/0, &batches),
            ChangePollStatus::OK);
  ASSERT_EQ(batches.size(), 2u);

  // Batch 1: only `k_t1_2` PUT (table 2 filtered out).
  EXPECT_EQ(batches[0].seq_no, 1u);
  EXPECT_EQ(batches[0].min_commit_ts, 2u);
  EXPECT_EQ(batches[0].max_commit_ts, 2u);
  ASSERT_EQ(batches[0].events.size(), 1u);
  EXPECT_EQ(batches[0].events[0].table_id, 1u);
  EXPECT_EQ(batches[0].events[0].commit_ts, 2u);
  EXPECT_EQ(batches[0].events[0].op, ChangeOp::PUT);
  EXPECT_EQ(batches[0].events[0].logical_pk, k_t1_2.substr(6));
  EXPECT_EQ(batches[0].events[0].row_payload, v_ins);

  // Batch 2: `k_t1_1` PUT + `k_t1_2` DELETE (empty row_payload).
  EXPECT_EQ(batches[1].seq_no, 2u);
  EXPECT_EQ(batches[1].min_commit_ts, 3u);
  EXPECT_EQ(batches[1].max_commit_ts, 3u);
  ASSERT_EQ(batches[1].events.size(), 2u);
  EXPECT_EQ(batches[1].events[0].op, ChangeOp::PUT);
  EXPECT_EQ(batches[1].events[0].logical_pk, k_t1_1.substr(6));
  EXPECT_EQ(batches[1].events[0].row_payload, v_upd);
  EXPECT_EQ(batches[1].events[1].op, ChangeOp::DELETE);
  EXPECT_EQ(batches[1].events[1].logical_pk, k_t1_2.substr(6));
  EXPECT_TRUE(batches[1].events[1].row_payload.empty());

  sub.Close();
  EXPECT_FALSE(mgr.change_stream()->HasAnySubscriber());
}

TEST(TxnMvccTest, ChangeStreamSubscribeVsInFlightCommitTriggersResync) {
  test::ScopedTempDir tmp("rocksql_txn_change_stream_sub_race_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/true);

  std::mutex sync_mu;
  std::condition_variable sync_cv;
  bool batch1_in_stage2 = false;
  bool release_batch1 = false;

  mgr.SetBeforeWalSyncHookForTest([&](uint64_t max_ts) -> Status {
    std::unique_lock<std::mutex> lock(sync_mu);
    if (max_ts == 1) {
      batch1_in_stage2 = true;
      sync_cv.notify_all();
      sync_cv.wait(lock, [&]() { return release_batch1; });
    }
    return Status::Ok();
  });

  // Batch 1 writes table 1 while ZERO subscribers are attached in Stage 1,
  // then pauses in Stage 2 strictly before `SyncWAL()`.
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferPut(k1, MakeRowValue(111), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  Status st1 = Status::Ok();
  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });

  {
    std::unique_lock<std::mutex> lock(sync_mu);
    ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch1_in_stage2; }));
  }

  // Consumer subscribes to table 1 while Batch 1 is in flight between Stage 1
  // and Stage 3: `attached_visible_ts` is still 0, and Batch 1 did not capture
  // `k1` during Stage 1.
  auto sub = mgr.change_stream()->Subscribe({1});
  EXPECT_EQ(sub.attached_visible_ts(), 0u);

  // Release Batch 1 to complete Stage 2 `SyncWAL()` and Stage 3 publication.
  {
    std::lock_guard<std::mutex> lock(sync_mu);
    release_batch1 = true;
  }
  sync_cv.notify_all();
  th1.join();
  ASSERT_TRUE(st1.ok()) << st1.message();
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  // Stage 3's Dekker `SubscriptionEpoch()` check MUST emit `PublishOversized`,
  // forcing `sub` cleanly through `RESYNC_REQUIRED` (zero silent gap!).
  std::vector<ChangeBatch> batches;
  uint64_t resync_through_ts = 0;
  EXPECT_EQ(mgr.change_stream()->Poll(&sub, /*timeout_ms=*/0, &batches,
                                      &resync_through_ts),
            ChangePollStatus::RESYNC_REQUIRED);
  EXPECT_GE(resync_through_ts, 1u);
  EXPECT_TRUE(batches.empty());

  // Consumer resets cursor BEFORE scanning RocksDB up to `catchup_ts`, then
  // resumes live streaming cleanly for subsequent commits.
  const uint64_t catchup_ts = mgr.change_stream()->ResetCursorToLatest(&sub);
  EXPECT_GE(catchup_ts, 1u);

  auto t2 = mgr.Begin();
  ASSERT_TRUE(t2->BufferPut(k2, MakeRowValue(222), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t2.get()).ok());

  ASSERT_EQ(mgr.change_stream()->Poll(&sub, /*timeout_ms=*/0, &batches),
            ChangePollStatus::OK);
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches[0].events.size(), 1u);
  EXPECT_EQ(batches[0].events[0].table_id, 1u);
  EXPECT_EQ(batches[0].events[0].commit_ts, 2u);
  EXPECT_EQ(batches[0].events[0].op, ChangeOp::PUT);
  EXPECT_EQ(batches[0].events[0].logical_pk, k2.substr(6));
}

TEST(
    TxnMvccTest,
    ChunkedPreWriteHidesUncommittedChunksFromReadersAndSignalsOversizedChangeStream) {
  test::ScopedTempDir tmp("rocksql_txn_chunked_reader_oversized_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 4ULL * 1024ULL;
  buf_cfg.max_write_bytes = 0;
  buf_cfg.commit_chunk_bytes = 4ULL * 1024ULL;

  ChangeStreamConfig cs_cfg;
  cs_cfg.max_ring_bytes = 2ULL * 1024ULL;

  TxnManager mgr(eng.get(), /*sync_wal=*/true, GroupCommitConfig{}, buf_cfg,
                 /*memory_pool=*/nullptr, /*spill_engine=*/nullptr, cs_cfg);

  // Seed initial row at ts=1.
  const std::string k_seed = MakeRowKey(1, 0);
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_seed, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }
  ASSERT_EQ(mgr.CurrentTimestamp(), 1u);

  auto sub = mgr.change_stream()->Subscribe({1});

  // Pause Pass 2 right before Chunk 1 (after Chunk 0 already entered RocksDB
  // MemTable at `commit_ts = 2`, while `VisibleTs()` is still `1`).
  std::mutex mu;
  std::condition_variable cv;
  bool chunk1_reached = false;
  bool release_chunk1 = false;
  size_t total_chunks = 0;

  mgr.SetLargeTxnChunkHook([&](size_t chunk_idx) -> Status {
    std::unique_lock<std::mutex> lock(mu);
    ++total_chunks;
    if (chunk_idx == 1) {
      chunk1_reached = true;
      cv.notify_all();
      cv.wait(lock, [&]() { return release_chunk1; });
    }
    return Status::Ok();
  });

  // Build a multi-chunk transaction (~16 KiB across 32 rows of 512 B each).
  const std::string payload(512, 'x');
  auto writer = mgr.Begin();
  for (int i = 1; i <= 32; ++i) {
    ASSERT_TRUE(
        writer->BufferPut(MakeRowKey(1, i), payload, WriteIntent::INSERT).ok());
  }
  ASSERT_TRUE(writer->CommitStatement().ok());

  Status commit_st = Status::Ok();
  std::thread writer_th([&]() { commit_st = mgr.Commit(writer.get()); });

  {
    std::unique_lock<std::mutex> lock(mu);
    ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                            [&]() { return chunk1_reached; }));
  }

  // Concurrent MVCC reader is 100% non-blocking and MUST NOT observe any
  // pre-written Chunk-0 key (`ts = 2`) while `VisibleTs() == 1`.
  {
    auto reader = mgr.Begin();
    EXPECT_EQ(reader->read_ts(), 1u);
    auto seed_res = reader->Get(k_seed);
    ASSERT_TRUE(seed_res.ok());
    ASSERT_TRUE(seed_res.value().has_value());
    EXPECT_EQ(*seed_res.value(), MakeRowValue(10));

    auto chunk0_key_res = reader->Get(MakeRowKey(1, 1));
    ASSERT_TRUE(chunk0_key_res.ok());
    EXPECT_FALSE(chunk0_key_res.value().has_value());
    ASSERT_TRUE(mgr.Commit(reader.get()).ok());
  }

  {
    std::lock_guard<std::mutex> lock(mu);
    release_chunk1 = true;
  }
  cv.notify_all();
  writer_th.join();

  ASSERT_TRUE(commit_st.ok()) << commit_st.message();
  EXPECT_GE(total_chunks, 3u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);

  // Oversized commit (> 2 KiB `max_ring_bytes`) MUST signal `RESYNC_REQUIRED`.
  std::vector<ChangeBatch> batches;
  uint64_t resync_through_ts = 0;
  EXPECT_EQ(mgr.change_stream()->Poll(&sub, /*timeout_ms=*/0, &batches,
                                      &resync_through_ts),
            ChangePollStatus::RESYNC_REQUIRED);
  EXPECT_EQ(resync_through_ts, 2u);
  EXPECT_TRUE(batches.empty());
}

TEST(TxnMvccTest,
     ChunkedPreWriteEscalatesSerializableWriteSetAndDetectsWriteSkew) {
  test::ScopedTempDir tmp("rocksql_txn_chunked_ssi_escalation_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 8ULL * 1024ULL;
  buf_cfg.max_write_bytes = 0;
  buf_cfg.commit_chunk_bytes = 8ULL * 1024ULL;

  TxnManager mgr(eng.get(), /*sync_wal=*/false, GroupCommitConfig{}, buf_cfg);

  // Seed table 1 (row 1) and table 2 (row 1) at ts=1.
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(MakeRowKey(1, 1), MakeRowValue(1), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(
        seed->BufferPut(MakeRowKey(2, 1), MakeRowValue(1), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }

  // Classic write skew where T1 performs > 256 writes on table 2 (triggering
  // BOTH Pass 1 O(1)-RAM SSI write-set escalation AND chunked pre-write).
  auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE);

  // T1 reads table 1; T2 reads table 2.
  ASSERT_TRUE(t1->Get(MakeRowKey(1, 1)).ok());
  ASSERT_TRUE(t2->Get(MakeRowKey(2, 1)).ok());

  // T1 writes 300 rows (> 256 `max_write_locks_per_table`) into table 2.
  const std::string val(128, 's');
  for (int i = 2; i <= 301; ++i) {
    ASSERT_TRUE(t1->BufferPut(MakeRowKey(2, i), val, WriteIntent::INSERT).ok());
  }
  ASSERT_TRUE(t1->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t1.get()).ok());

  // T2 writes row `(1, 1)` (read by T1) -> completes dangerous structure
  // `T2 ->rw T1 ->rw T2` because T1's 300 writes on table 2 escalated to a
  // table-level write lock in Pass 1 (conflicting with T2's point read on
  // `(2, 1)`)!
  ASSERT_TRUE(t2->BufferPut(MakeRowKey(1, 1), MakeRowValue(99),
                            WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(t2->CommitStatement().ok());
  const Status st2 = mgr.Commit(t2.get());
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t2.get());
}

TEST(TxnMvccTest, TombstoneHeavyTxnIteratorAndPrefixScanHonorCancellation) {
  test::ScopedTempDir tmp("rocksql_txn_iter_tombstone_cancel_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  // Seed 3,000 live rows into table 1.
  constexpr int kRows = 3000;
  {
    auto seed = mgr.Begin();
    for (int i = 1; i <= kRows; ++i) {
      ASSERT_TRUE(seed->BufferPut(MakeRowKey(1, i), MakeRowValue(i),
                                  WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }

  const std::string pfx = KeyCodec::EncodeTablePrefix(1);
  const std::string end = KeyCodec::PrefixUpperBound(pfx);

  // 1. Tombstone-heavy `TxnIterator`: delete all 3,000 keys in the active
  //    transaction's write buffer, request cancellation, and verify that
  //    `ScanRange` cancels cleanly inside the 1,024-tombstone skip loop with
  //    `SqlState::QUERY_CANCELED`.
  {
    auto txn = mgr.Begin();
    for (int i = 1; i <= kRows; ++i) {
      ASSERT_TRUE(txn->BufferDelete(MakeRowKey(1, i)).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());

    SessionActivity activity(/*pid=*/42);
    activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
    activity.RequestCancel();

    auto iter = txn->ScanRange(pfx, end, ScanDirection::FORWARD,
                               kOltpScanReadOptions, &activity);
    ASSERT_NE(iter, nullptr);
    EXPECT_FALSE(iter->Valid());
    EXPECT_EQ(iter->status().sql_state(), SqlState::QUERY_CANCELED);

    // `ForEachPrefixIncludingLatest` also aborts cleanly while skipping local
    // tombstones without invoking the callback.
    int cb_calls = 0;
    Status st = txn->ForEachPrefixIncludingLatest(
        pfx,
        [&](const Transaction::LatestMergedEntryView&) -> Result<bool> {
          ++cb_calls;
          return true;
        },
        kOltpScanReadOptions, &activity);
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_EQ(cb_calls, 0);

    activity.EndStatementExecution();
    mgr.Abort(txn.get());
  }

  // 2. Mid-scan cancellation over live storage entries via `Next()` stops
  //    well before scanning all 3,000 rows.
  {
    auto txn = mgr.Begin();
    SessionActivity activity(/*pid=*/43);
    activity.BeginStatementExecution(/*statement_timeout_ms=*/0);

    auto iter = txn->ScanRange(pfx, end, ScanDirection::FORWARD,
                               kOltpScanReadOptions, &activity);
    ASSERT_NE(iter, nullptr);
    ASSERT_TRUE(iter->Valid());

    int seen = 0;
    for (; iter->Valid(); iter->Next()) {
      ++seen;
      if (seen == 50) {
        activity.RequestCancel();
      }
    }
    EXPECT_EQ(iter->status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_GE(seen, 50);
    EXPECT_LT(seen, kRows);

    activity.EndStatementExecution();
    mgr.Abort(txn.get());
  }
}

TEST(TxnMvccTest,
     HasCommittedDataWritesAndCommittedDataIteratorSpillAndHalloween) {
  test::ScopedTempDir tmp("rocksql_txn_committed_data_iter_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 1024;
  buf_cfg.max_write_bytes = 4ULL * 1024ULL * 1024ULL;
  buf_cfg.spill_dir = (tmp.path() / "spill").string();

  TxnManager mgr(eng.get(), /*sync_wal=*/false, GroupCommitConfig{}, buf_cfg);
  auto txn = mgr.Begin();

  // 1. Fresh transaction has neither meta writes nor data writes.
  EXPECT_FALSE(txn->HasMetaWrites());
  EXPECT_FALSE(txn->HasCommittedDataWrites());

  // 2. `0x03`-only DDL transaction (`ApplyMetaPut`): `HasMetaWrites()` is true
  //    and `write_count() == 1`, while `HasCommittedDataWrites()` MUST remain
  //    `false` so pure DDL transactions do not trigger RYOW data scans.
  ASSERT_TRUE(
      txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(1), "meta_v1").ok());
  EXPECT_TRUE(txn->HasMetaWrites());
  EXPECT_EQ(txn->write_count(), 1u);
  EXPECT_FALSE(txn->HasCommittedDataWrites());

  // 3. Push a savepoint, stage in-flight `stmt_` data writes (before
  //    `CommitStatement()`): `HasCommittedDataWrites()` stays `false` and
  //    `NewCommittedDataIterator` MUST NOT expose `stmt_` writes (Halloween
  //    immunity).
  txn->Savepoint("sp_data");
  const std::string big_val = RowCodec::EncodeLiveRow(
      1, std::vector<Value>{Value::MakeText(std::string(200, 'X'))});
  for (int i = 1; i <= 25; ++i) {
    ASSERT_TRUE(
        txn->BufferPut(MakeRowKey(1, i), big_val, WriteIntent::INSERT).ok());
  }
  EXPECT_FALSE(txn->HasCommittedDataWrites());
  {
    const std::string pfx = KeyCodec::EncodeTablePrefix(1);
    const std::string end = KeyCodec::PrefixUpperBound(pfx);
    auto it = txn->NewCommittedDataIterator(pfx, end);
    ASSERT_NE(it, nullptr);
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
  }

  // 4. Promote statement 1 -> spills into `committed_spill_`; then stage and
  //    commit statement 2 deleting key 5 and updating key 10 in `committed_mem_`
  //    plus an uncommitted in-flight statement 3 writing key 99.
  ASSERT_TRUE(txn->CommitStatement().ok());
  EXPECT_TRUE(txn->HasCommittedDataWrites());
  EXPECT_TRUE(txn->write_buffer_stats().has_spilled);

  const std::string updated_v10 = MakeRowValue(1010);
  ASSERT_TRUE(txn->BufferDelete(MakeRowKey(1, 5)).ok());
  ASSERT_TRUE(txn->BufferPut(MakeRowKey(1, 10), updated_v10,
                             WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(txn->CommitStatement().ok());

  // In-flight statement 3 (must stay hidden from `NewCommittedDataIterator`).
  ASSERT_TRUE(
      txn->BufferPut(MakeRowKey(1, 99), MakeRowValue(99), WriteIntent::INSERT)
          .ok());

  {
    const std::string pfx = KeyCodec::EncodeTablePrefix(1);
    const std::string end = KeyCodec::PrefixUpperBound(pfx);
    auto it = txn->NewCommittedDataIterator(pfx, end);
    ASSERT_NE(it, nullptr);

    size_t seen = 0;
    bool saw_k5_delete = false;
    bool saw_k10_updated = false;
    bool saw_k99_stmt = false;
    for (; it->Valid(); it->Next()) {
      ++seen;
      const std::string_view k = it->Key();
      const WriteEntry& e = it->Entry();
      if (k == MakeRowKey(1, 5)) {
        saw_k5_delete = e.is_delete;
      } else if (k == MakeRowKey(1, 10)) {
        saw_k10_updated = (!e.is_delete && e.value == updated_v10);
      } else if (k == MakeRowKey(1, 99)) {
        saw_k99_stmt = true;
      }
    }
    EXPECT_TRUE(it->status().ok()) << it->status().message();
    EXPECT_EQ(seen, 25u);
    EXPECT_TRUE(saw_k5_delete);
    EXPECT_TRUE(saw_k10_updated);
    EXPECT_FALSE(saw_k99_stmt);
  }

  // 5. Roll back to `sp_data`: discards all 25 data writes (writing `ERASED`
  //    markers over spilled runs) while preserving the `0x03` meta write.
  //    `HasCommittedDataWrites()` returns `false` and `NewCommittedDataIterator`
  //    yields 0 entries!
  ASSERT_TRUE(txn->RollbackToSavepoint("sp_data").ok());
  EXPECT_TRUE(txn->HasMetaWrites());
  EXPECT_FALSE(txn->HasCommittedDataWrites());
  {
    const std::string pfx = KeyCodec::EncodeTablePrefix(1);
    const std::string end = KeyCodec::PrefixUpperBound(pfx);
    auto it = txn->NewCommittedDataIterator(pfx, end);
    ASSERT_NE(it, nullptr);
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
  }

  mgr.Abort(txn.get());
}

TEST(TxnMvccTest, SuppressChangeCaptureOnFullTableRewrite) {
  test::ScopedTempDir tmp("rocksql_txn_suppress_rewrite_change_capture_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  // Minimal `TxnCommitParticipant` invoking `write_and_publish_fn` directly so
  // `TxnManager::Commit()` exercises `ExecuteBarrierDdlCommit` without pulling
  // `rocksql_catalog` into `rocksql_storage_txn_tests`.
  class MinimalDdlParticipant final : public TxnCommitParticipant {
   public:
    Status ValidateStageAndCommitDdl(
        uint64_t /*txn_id*/, uint64_t /*base_read_ts*/,
        bool /*is_snapshot_isolated*/, uint64_t effective_commit_ts,
        const std::vector<StagedMetaWrite>& meta_writes,
        const TxnDdlJournal& /*ddl_journal*/, StorageWriteBatch* batch,
        bool* has_surviving_ddl_writes_out,
        const std::function<Status(bool)>& write_and_publish_fn) override {
      for (const StagedMetaWrite& mw : meta_writes) {
        if (mw.is_delete) {
          batch->DeleteUdt(mw.key, effective_commit_ts);
        } else {
          batch->PutUdt(mw.key, effective_commit_ts, mw.value);
        }
      }
      *has_surviving_ddl_writes_out = !meta_writes.empty();
      return write_and_publish_fn(*has_surviving_ddl_writes_out);
    }
  };
  MinimalDdlParticipant participant;

  constexpr uint32_t kRewrittenTid = 7;
  constexpr uint32_t kNormalTid = 8;

  // Subscribe BEFORE the rewrite transaction commits.
  auto sub_before = mgr.change_stream()->Subscribe({kRewrittenTid, kNormalTid});

  // Pause after Stage 1 (right before `WriteBatch`) so a second subscriber
  // attaches mid-commit (`SubscriptionEpoch` changes between Stage 1 and
  // Stage 3) to verify `has_uncaptured_table_writes` is ALSO suppressed for
  // full-table rewrites!
  std::optional<ChangeStream::Subscription> sub_mid;
  mgr.SetBeforeWriteBatchHookForTest([&](size_t) -> Status {
    if (!sub_mid.has_value()) {
      sub_mid.emplace(mgr.change_stream()->Subscribe({kRewrittenTid}));
    }
    return Status::Ok();
  });

  {
    auto ddl_txn = mgr.Begin();
    ASSERT_TRUE(ddl_txn
                    ->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(kRewrittenTid),
                                   "rewritten_meta")
                    .ok());
    for (int i = 1; i <= 20; ++i) {
      ASSERT_TRUE(ddl_txn
                      ->BufferPut(MakeRowKey(kRewrittenTid, i), MakeRowValue(i),
                                  WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(ddl_txn->CommitStatement().ok());
    ddl_txn->ddl_journal().RecordTableWriteEffect(
        kRewrittenTid, /*clear_stats=*/true, /*mark_rewritten=*/true);

    Status st = mgr.Commit(ddl_txn.get(), &participant);
    ASSERT_TRUE(st.ok()) << st.message();
  }
  mgr.SetBeforeWriteBatchHookForTest(nullptr);

  // Neither `sub_before` nor `sub_mid` should receive any rewritten row events
  // OR a spurious `RESYNC_REQUIRED`.
  {
    std::vector<ChangeBatch> batches;
    EXPECT_EQ(
        mgr.change_stream()->Poll(&sub_before, /*timeout_ms=*/0, &batches),
        ChangePollStatus::TIMEOUT);
    EXPECT_TRUE(batches.empty());
  }
  ASSERT_TRUE(sub_mid.has_value());
  {
    std::vector<ChangeBatch> batches;
    EXPECT_EQ(
        mgr.change_stream()->Poll(&(*sub_mid), /*timeout_ms=*/0, &batches),
        ChangePollStatus::TIMEOUT);
    EXPECT_TRUE(batches.empty());
  }

  // Subsequent normal DML on `kNormalTid` and `kRewrittenTid` still streams
  // cleanly to both subscribers.
  {
    auto dml = mgr.Begin();
    ASSERT_TRUE(dml->BufferPut(MakeRowKey(kNormalTid, 1), MakeRowValue(101),
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(dml->BufferPut(MakeRowKey(kRewrittenTid, 99), MakeRowValue(99),
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(dml->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(dml.get()).ok());
  }

  {
    std::vector<ChangeBatch> batches;
    ASSERT_EQ(
        mgr.change_stream()->Poll(&sub_before, /*timeout_ms=*/0, &batches),
        ChangePollStatus::OK);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].events.size(), 2u);
  }
  {
    std::vector<ChangeBatch> batches;
    ASSERT_EQ(
        mgr.change_stream()->Poll(&(*sub_mid), /*timeout_ms=*/0, &batches),
        ChangePollStatus::OK);
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches[0].events.size(), 1u);
    EXPECT_EQ(batches[0].events[0].table_id, kRewrittenTid);
  }
}

TEST(TxnMvccTest,
     DecoupledWalSyncEliminatesConvoyAndPreservesOutOfOrderFailStop) {
  // Helper polling `SessionActivity::wait_event()` until it equals `expected`
  // or a bounded timeout elapses (deterministic happens-before observation of
  // `ScopedWaitEvent` transitions without fixed sleeps).
  auto wait_for_event = [](const SessionActivity& act,
                           std::string_view expected) -> bool {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      const char* ev = act.wait_event();
      if (ev != nullptr && std::string_view(ev) == expected) {
        return true;
      }
      std::this_thread::yield();
    }
    return false;
  };

  // ===========================================================================
  // Subtest 1: Lock-free bypass + zero-convoy Stage-2 wait (`wal_sync_mu_` is
  // NEVER held across `engine_->SyncWAL()`).
  // ===========================================================================
  {
    test::ScopedTempDir tmp("rocksql_txn_decoupled_wal_sync_bypass_test");
    auto eng = RocksEngine::Open(tmp.string()).value();

    GroupCommitConfig gc_cfg;
    gc_cfg.delay_us = 0;
    gc_cfg.max_batch_size = 64;
    gc_cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
    TxnManager mgr(eng.get(), /*sync_wal=*/true, gc_cfg);

    std::mutex mu;
    std::condition_variable cv;
    bool pause_sync_1_entered = false;
    bool release_sync_1 = false;
    bool pause_stage2_5_entered = false;
    bool release_stage2_5 = false;
    bool pause_sync_4_entered = false;
    bool release_sync_4 = false;
    bool pause_sync_6_entered = false;
    bool release_sync_6 = false;
    int wal_sync_hook_calls = 0;

    mgr.SetBeforeStage2HookForTest([&](uint64_t max_ts) {
      std::unique_lock<std::mutex> lock(mu);
      if (max_ts == 5) {
        pause_stage2_5_entered = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_stage2_5; });
      }
    });

    mgr.SetBeforeWalSyncHookForTest([&](uint64_t max_ts) -> Status {
      std::unique_lock<std::mutex> lock(mu);
      ++wal_sync_hook_calls;
      if (max_ts == 1) {
        pause_sync_1_entered = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_sync_1; });
      } else if (max_ts == 4) {
        pause_sync_4_entered = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_sync_4; });
      } else if (max_ts == 6) {
        pause_sync_6_entered = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_sync_6; });
      }
      return Status::Ok();
    });

    // Part 1a: Batch 1 (`ts=1`) holds `wal_sync_in_progress_ = true` inside
    // `BeforeWalSyncHook(1)` with `wal_sync_mu_` UNLOCKED. Batch 2 (`ts=2`) and
    // Batch 3 (`ts=3`) complete Stage 1 and immediately enter
    // `ScopedWaitEvent("WAL", "WalSyncWait")` on `wal_sync_cv_` (impossible if
    // `wal_sync_mu_` were still held across `SyncWAL()`), then all three
    // complete with ONE `SyncWAL()`.
    auto make_insert_txn = [&](int32_t pk) {
      auto t = mgr.Begin();
      EXPECT_TRUE(
          t->BufferPut(MakeRowKey(1, pk), MakeRowValue(pk), WriteIntent::INSERT)
              .ok());
      EXPECT_TRUE(t->CommitStatement().ok());
      return t;
    };

    auto t1 = make_insert_txn(1);
    auto t2 = make_insert_txn(2);
    auto t3 = make_insert_txn(3);
    SessionActivity act1(/*pid=*/101);
    SessionActivity act2(/*pid=*/102);
    SessionActivity act3(/*pid=*/103);

    Status st1 = Status::Ok();
    Status st2 = Status::Ok();
    Status st3 = Status::Ok();
    std::thread th1([&]() { st1 = mgr.Commit(t1.get(), nullptr, &act1); });
    {
      std::unique_lock<std::mutex> lock(mu);
      ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                              [&]() { return pause_sync_1_entered; }));
    }
    EXPECT_TRUE(wait_for_event(act1, "WalSync"));

    std::thread th2([&]() { st2 = mgr.Commit(t2.get(), nullptr, &act2); });
    ASSERT_TRUE(wait_for_event(act2, "WalSyncWait"));

    std::thread th3([&]() { st3 = mgr.Commit(t3.get(), nullptr, &act3); });
    ASSERT_TRUE(wait_for_event(act3, "WalSyncWait"));
    ASSERT_GE(mgr.WrittenToWalTsForTest(), 3u);

    {
      std::lock_guard<std::mutex> lock(mu);
      release_sync_1 = true;
    }
    cv.notify_all();
    th1.join();
    th2.join();
    th3.join();

    ASSERT_TRUE(st1.ok()) << st1.message();
    ASSERT_TRUE(st2.ok()) << st2.message();
    ASSERT_TRUE(st3.ok()) << st3.message();
    EXPECT_EQ(mgr.CurrentTimestamp(), 3u);
    {
      const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
      EXPECT_EQ(stats.wal_sync_calls, 1u);
      EXPECT_EQ(stats.coalesced_wal_syncs, 2u);
      EXPECT_EQ(wal_sync_hook_calls, 1);
    }

    // Part 1b: Lock-free fast-path bypass while a LATER `SyncWAL()` is paused.
    // Batch 4 (`ts=4`) syncs both Batch 4 and Batch 5 (`ts=5`, paused before
    // Stage 2 so `synced_ts_` advances to `5`). Batch 6 (`ts=6`) then enters
    // `BeforeWalSyncHook(6)` and pauses (`wal_sync_in_progress_ == true`).
    // Releasing Batch 5 MUST complete IMMEDIATELY via `synced_ts_ >= 5` while
    // Batch 6 is STILL paused in `BeforeWalSyncHook(6)`!
    auto t4 = make_insert_txn(4);
    auto t5 = make_insert_txn(5);
    auto t6 = make_insert_txn(6);

    Status st4 = Status::Ok();
    Status st5 = Status::Ok();
    Status st6 = Status::Ok();
    std::thread th4([&]() { st4 = mgr.Commit(t4.get()); });
    {
      std::unique_lock<std::mutex> lock(mu);
      ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                              [&]() { return pause_sync_4_entered; }));
    }

    std::thread th5([&]() { st5 = mgr.Commit(t5.get()); });
    {
      std::unique_lock<std::mutex> lock(mu);
      ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                              [&]() { return pause_stage2_5_entered; }));
    }
    ASSERT_GE(mgr.WrittenToWalTsForTest(), 5u);

    // Release Batch 4 so its `SyncWAL()` covers `ts=4` and `ts=5` (`synced_ts_
    // == 5`) and finishes Stage 3 (`next_publish_ts_ == 5`).
    {
      std::lock_guard<std::mutex> lock(mu);
      release_sync_4 = true;
    }
    cv.notify_all();
    th4.join();
    ASSERT_TRUE(st4.ok()) << st4.message();
    EXPECT_EQ(mgr.CurrentTimestamp(), 4u);

    // Batch 6 enters `BeforeWalSyncHook(6)` and pauses (`wal_sync_in_progress_
    // == true`).
    std::thread th6([&]() { st6 = mgr.Commit(t6.get()); });
    {
      std::unique_lock<std::mutex> lock(mu);
      ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                              [&]() { return pause_sync_6_entered; }));
    }

    // Release Batch 5: MUST bypass `wal_sync_mu_` lock-free and finish while
    // Batch 6 is STILL blocked inside `BeforeWalSyncHook(6)`.
    {
      std::lock_guard<std::mutex> lock(mu);
      release_stage2_5 = true;
    }
    cv.notify_all();
    th5.join();
    ASSERT_TRUE(st5.ok()) << st5.message();
    EXPECT_EQ(mgr.CurrentTimestamp(), 5u);

    // Release Batch 6 and verify final counters.
    {
      std::lock_guard<std::mutex> lock(mu);
      release_sync_6 = true;
    }
    cv.notify_all();
    th6.join();
    ASSERT_TRUE(st6.ok()) << st6.message();
    EXPECT_EQ(mgr.CurrentTimestamp(), 6u);

    const CommitPipelineStats final_stats = mgr.GetCommitPipelineStats();
    EXPECT_EQ(final_stats.wal_sync_calls, 3u);
    EXPECT_EQ(final_stats.coalesced_wal_syncs, 3u);
    EXPECT_EQ(final_stats.total_batches, 6u);
    EXPECT_EQ(wal_sync_hook_calls, 3);

    mgr.SetBeforeStage2HookForTest(nullptr);
    mgr.SetBeforeWalSyncHookForTest(nullptr);
  }

  // ===========================================================================
  // Subtest 2: Out-of-order Stage-2 failure propagation.
  // Batch 2 (`max_ts == 2`) reaches `BeforeWalSyncHook` BEFORE Batch 1
  // (`max_ts == 1`) enters Stage 2 and fails `SyncWAL()`. Batch 1 MUST inherit
  // `wal_sync_fail_status_`, MUST NOT publish unsynced data (`VisibleTs == 0`),
  // MUST NOT issue a duplicate `SyncWAL()`, and subsequent commits MUST reject
  // cleanly as poisoned.
  // ===========================================================================
  {
    test::ScopedTempDir tmp("rocksql_txn_out_of_order_stage2_fail_test");
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/true);

    std::mutex mu;
    std::condition_variable cv;
    bool batch1_paused_before_stage2 = false;
    bool release_batch1_to_stage2 = false;
    std::atomic<int> wal_sync_hook_calls{0};

    mgr.SetBeforeStage2HookForTest([&](uint64_t max_ts) {
      std::unique_lock<std::mutex> lock(mu);
      if (max_ts == 1) {
        batch1_paused_before_stage2 = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_batch1_to_stage2; });
      }
    });

    mgr.SetBeforeWalSyncHookForTest([&](uint64_t /*max_ts*/) -> Status {
      wal_sync_hook_calls.fetch_add(1, std::memory_order_relaxed);
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "injected out-of-order SyncWAL EIO");
    });

    auto t1 = mgr.Begin();
    ASSERT_TRUE(
        t1->BufferPut(MakeRowKey(1, 1), MakeRowValue(11), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());

    auto t2 = mgr.Begin();
    ASSERT_TRUE(
        t2->BufferPut(MakeRowKey(1, 2), MakeRowValue(22), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t2->CommitStatement().ok());

    SessionActivity act2(/*pid=*/202);
    Status st1 = Status::Ok();
    Status st2 = Status::Ok();

    // Start Batch 1 and pause it strictly between Stage 1 handoff and Stage 2.
    std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
    {
      std::unique_lock<std::mutex> lock(mu);
      ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                              [&]() { return batch1_paused_before_stage2; }));
    }

    // Batch 2 completes Stage 1, enters Stage 2 AHEAD of Batch 1, fails
    // `BeforeWalSyncHook(2)`, sets `wal_sync_failed_ = true`, and blocks in
    // Stage 3 (`CommitPublishOrder`) waiting for `next_publish_ts_ == 2`.
    std::thread th2([&]() { st2 = mgr.Commit(t2.get(), nullptr, &act2); });
    ASSERT_TRUE(wait_for_event(act2, "CommitPublishOrder"));
    EXPECT_EQ(wal_sync_hook_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(mgr.CurrentTimestamp(), 0u);

    // Release Batch 1: it MUST observe `wal_sync_failed_`, propagate
    // `wal_sync_fail_status_` into Stage 3, poison `publish_mu_`, keep
    // `VisibleTs() == 0`, and wake Batch 2 without invoking `SyncWAL()` again.
    {
      std::lock_guard<std::mutex> lock(mu);
      release_batch1_to_stage2 = true;
    }
    cv.notify_all();

    th1.join();
    th2.join();

    EXPECT_FALSE(st1.ok());
    EXPECT_NE(st1.message().find("injected out-of-order SyncWAL EIO"),
              std::string::npos)
        << st1.message();
    EXPECT_FALSE(st2.ok());
    EXPECT_NE(st2.message().find("injected out-of-order SyncWAL EIO"),
              std::string::npos)
        << st2.message();
    EXPECT_EQ(mgr.CurrentTimestamp(), 0u);
    EXPECT_EQ(wal_sync_hook_calls.load(std::memory_order_acquire), 1);

    mgr.Abort(t1.get());
    mgr.Abort(t2.get());

    // Subsequent commits MUST immediately reject as poisoned.
    auto t3 = mgr.Begin();
    ASSERT_TRUE(
        t3->BufferPut(MakeRowKey(1, 3), MakeRowValue(33), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    const Status st3 = mgr.Commit(t3.get());
    EXPECT_FALSE(st3.ok());
    EXPECT_NE(st3.message().find("injected out-of-order SyncWAL EIO"),
              std::string::npos)
        << st3.message();
    EXPECT_EQ(mgr.CurrentTimestamp(), 0u);
    mgr.Abort(t3.get());

    mgr.SetBeforeStage2HookForTest(nullptr);
    mgr.SetBeforeWalSyncHookForTest(nullptr);
  }

  // ===========================================================================
  // Subtest 3: `max_batch_size == 1` UBSan safety + hookless multi-thread
  // `sync_wal=true` adaptive coalescing stress.
  // ===========================================================================
  {
    test::ScopedTempDir tmp("rocksql_txn_max_batch_1_sync_wal_test");
    auto eng = RocksEngine::Open(tmp.string()).value();

    GroupCommitConfig gc_cfg;
    gc_cfg.delay_us = 0;
    gc_cfg.max_batch_size = 1;
    gc_cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
    TxnManager mgr(eng.get(), /*sync_wal=*/true, gc_cfg);

    constexpr int kThreads = 4;
    constexpr int kTxnsPerThread = 8;
    std::vector<std::thread> workers;
    std::atomic<int> failures{0};
    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&, t]() {
        for (int i = 0; i < kTxnsPerThread; ++i) {
          auto tx = mgr.Begin();
          const int32_t pk = t * 100 + i;
          if (!tx->BufferPut(MakeRowKey(1, pk), MakeRowValue(pk),
                             WriteIntent::INSERT)
                   .ok() ||
              !tx->CommitStatement().ok() || !mgr.Commit(tx.get()).ok()) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(mgr.CurrentTimestamp(),
              static_cast<uint64_t>(kThreads * kTxnsPerThread));
    const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
    EXPECT_EQ(stats.committed_txns,
              static_cast<uint64_t>(kThreads * kTxnsPerThread));
    EXPECT_EQ(stats.max_batch_size, 1u);
    EXPECT_EQ(stats.wal_sync_calls + stats.coalesced_wal_syncs,
              stats.total_batches);
  }

  {
    test::ScopedTempDir tmp("rocksql_txn_adaptive_coalesce_stress_test");
    auto eng = RocksEngine::Open(tmp.string()).value();

    GroupCommitConfig gc_cfg;
    gc_cfg.delay_us = 0;
    gc_cfg.max_batch_size = 64;
    gc_cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
    TxnManager mgr(eng.get(), /*sync_wal=*/true, gc_cfg);

    constexpr int kThreads = 8;
    constexpr int kTxnsPerThread = 15;
    std::vector<std::thread> workers;
    std::atomic<int> failures{0};
    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&, t]() {
        for (int i = 0; i < kTxnsPerThread; ++i) {
          auto tx = mgr.Begin();
          const int32_t pk = 10000 + t * 100 + i;
          if (!tx->BufferPut(MakeRowKey(1, pk), MakeRowValue(pk),
                             WriteIntent::INSERT)
                   .ok() ||
              !tx->CommitStatement().ok() || !mgr.Commit(tx.get()).ok()) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(mgr.CurrentTimestamp(),
              static_cast<uint64_t>(kThreads * kTxnsPerThread));
    const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
    EXPECT_EQ(stats.committed_txns,
              static_cast<uint64_t>(kThreads * kTxnsPerThread));
    EXPECT_EQ(stats.wal_sync_calls + stats.coalesced_wal_syncs,
              stats.total_batches);
    EXPECT_LT(stats.wal_sync_calls, stats.committed_txns);
  }
}
