// =============================================================================
// tests/unit/txn_mvcc_group_commit_test.cpp — Group Commit & Spill Unit Tests
// =============================================================================
//
// Exercises:
//   - Deterministic group-commit coalescing, max_batch_size/max_batch_bytes,
//     oversized solo commits, and group_commit_delay_us batching
//   - Same-batch conflict isolation (23505 / 40001), delete-then-insert,
//     all-rejected batch handoff, and WriteBatch failure watermark rewind
//   - Group-commit barriers interleaved with transactional DDL
//   - GetLatestCommittedRow visible-ts bounding, spilled solo commit cleanup,
//     post-snapshot insert-then-delete tombstones, and timestamp-range parity
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "tests/unit/txn_mvcc_test_helpers.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;
using rocksql::test_helpers::MakeRowKey;
using rocksql::test_helpers::MakeRowValue;

namespace {

bool WaitUntilQueueSize(const TxnManager& mgr, size_t expected_size) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (mgr.PendingCommitQueueSizeForTest() >= expected_size) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return false;
}

}  // namespace

TEST(TxnMvccTest, GroupCommitCoalescesConcurrentWritesDeterministically) {
  test::ScopedTempDir tmp("rocksql_txn_gc_coalesce_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/true);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool batch1_entered = false;
  bool release_batch1 = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      batch1_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_batch1; });
    }
    return Status::Ok();
  });

  auto t0 = mgr.Begin();
  ASSERT_TRUE(
      t0->BufferPut(MakeRowKey(1, 0), MakeRowValue(1000), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t0->CommitStatement().ok());

  std::vector<std::unique_ptr<Transaction>> followers;
  for (int i = 1; i <= 4; ++i) {
    auto t = mgr.Begin();
    ASSERT_TRUE(t->BufferPut(MakeRowKey(1, i), MakeRowValue(1000 + i),
                             WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    followers.push_back(std::move(t));
  }

  Status st0 = Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread th0([&]() { st0 = mgr.Commit(t0.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch1_entered; }));
  }

  std::vector<Status> follower_statuses(4, Status::Ok());
  std::vector<std::thread> follower_threads;
  for (int i = 0; i < 4; ++i) {
    follower_threads.emplace_back(
        [&, i]() { follower_statuses[i] = mgr.Commit(followers[i].get()); });
  }

  ASSERT_TRUE(WaitUntilQueueSize(mgr, 4));
  EXPECT_EQ(mgr.PendingCommitQueueSizeForTest(), 4u);

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_batch1 = true;
  }
  hook_cv.notify_all();

  th0.join();
  for (auto& th : follower_threads) {
    th.join();
  }

  ASSERT_TRUE(st0.ok()) << st0.message();
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(follower_statuses[i].ok()) << follower_statuses[i].message();
  }

  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 4}));
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_GE(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.max_batch_size, 4u);
  EXPECT_EQ(stats.total_batches, 2u);
  EXPECT_EQ(stats.committed_txns, 5u);
  EXPECT_EQ(stats.failed_batches, 0u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 5u);

  auto reader = mgr.Begin();
  for (int i = 0; i <= 4; ++i) {
    auto row = reader->Get(MakeRowKey(1, i));
    ASSERT_TRUE(row.ok());
    ASSERT_TRUE(row.value().has_value());
    EXPECT_EQ(row.value().value(), MakeRowValue(1000 + i));
  }
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest, GroupCommitIsolatesSameBatchConflicts23505And40001) {
  test::ScopedTempDir tmp("rocksql_txn_gc_conflicts_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k_hold = MakeRowKey(1, 0);
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k4 = MakeRowKey(1, 4);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(0), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  // T1 inserts k1; T2 inserts duplicate k1 (23505); T3 updates k1 conflicting
  // with T1 in the same batch (40001); T4 inserts disjoint k4.
  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferPut(k1, MakeRowValue(11), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(t2->BufferPut(k1, MakeRowValue(22), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  auto t3 = mgr.Begin();
  ASSERT_TRUE(
      t3->BufferPut(k1, MakeRowValue(33), WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(t3->CommitStatement().ok());

  auto t4 = mgr.Begin();
  ASSERT_TRUE(t4->BufferPut(k4, MakeRowValue(44), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t4->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  Status st3 = Status::Ok();
  Status st4 = Status::Ok();

  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));
  std::thread th3([&]() { st3 = mgr.Commit(t3.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));
  std::thread th4([&]() { st4 = mgr.Commit(t4.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 4));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th2.join();
  th3.join();
  th4.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st1.ok()) << st1.message();
  EXPECT_EQ(st2.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(st3.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(st4.ok()) << st4.message();

  mgr.Abort(t2.get());
  mgr.Abort(t3.get());

  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 2}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 3u);
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 2u);
  EXPECT_EQ(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.committed_txns, 3u);

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(k_hold).value().value(), MakeRowValue(0));
  EXPECT_EQ(reader->Get(k1).value().value(), MakeRowValue(11));
  EXPECT_EQ(reader->Get(k4).value().value(), MakeRowValue(44));
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest, GroupCommitSameBatchDeleteThenInsertSucceeds) {
  test::ScopedTempDir tmp("rocksql_txn_gc_del_ins_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k_hold = MakeRowKey(1, 99);

  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(
        setup->BufferPut(k1, MakeRowValue(100), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(999), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferDelete(k1).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(t2->BufferPut(k1, MakeRowValue(200), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th2.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st2.ok()) << st2.message();
  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 2}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 4u);

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(k1).value().value(), MakeRowValue(200));
  auto latest = reader->GetLatestCommittedRow(k1).value();
  EXPECT_TRUE(latest.exists);
  EXPECT_FALSE(latest.is_tombstone);
  EXPECT_EQ(latest.commit_ts, 4u);
  EXPECT_EQ(latest.value, MakeRowValue(200));
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest, GroupCommitAllRejectedBatchSkipsWriteBatchAndHandsOffLeader) {
  test::ScopedTempDir tmp("rocksql_txn_gc_all_rejected_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  // Prepare T1 (INSERT k1) and T2 (UPDATE k1) before setup commits k1, then
  // hold setup in Batch 1 so T1 & T2 coalesce into Batch 2 and both fail.
  auto setup = mgr.Begin();
  ASSERT_TRUE(setup->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
  ASSERT_TRUE(setup->CommitStatement().ok());

  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferPut(k1, MakeRowValue(20), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(
      t2->BufferPut(k1, MakeRowValue(30), WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  Status st_setup = Status::Ok();
  std::thread th_setup([&]() { st_setup = mgr.Commit(setup.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_setup.join();
  th1.join();
  th2.join();

  ASSERT_TRUE(st_setup.ok());
  EXPECT_EQ(st1.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t1.get());
  mgr.Abort(t2.get());

  // Rejected batch must NOT invoke WriteBatch hook or advance CurrentTimestamp.
  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);
  EXPECT_EQ(mgr.GetCommitPipelineStats().total_batches, 1u);

  // Leadership was cleanly released/handed off so a subsequent commit succeeds.
  auto t3 = mgr.Begin();
  ASSERT_TRUE(t3->BufferPut(k2, MakeRowValue(40), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t3->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t3.get()).ok());
  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 1}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);
}

TEST(TxnMvccTest, GroupCommitWriteBatchFailureRewindsWatermarkAndCleansSsi) {
  test::ScopedTempDir tmp("rocksql_txn_gc_wb_fail_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k_seed = MakeRowKey(1, 1);
  const std::string k_hold = MakeRowKey(1, 2);
  const std::string k_s1 = MakeRowKey(1, 3);
  const std::string k_s2 = MakeRowKey(1, 4);
  const std::string k_next = MakeRowKey(1, 5);

  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_seed, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  int hook_calls = 0;
  size_t failed_batch_txn_count = 0;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    ++hook_calls;
    if (hook_calls == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
      return Status::Ok();
    }
    if (hook_calls == 2) {
      failed_batch_txn_count = batch_txn_count;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "injected write_batch failure");
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(20), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto s1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  EXPECT_EQ(s1->Get(k_seed).value().value(), MakeRowValue(10));
  ASSERT_TRUE(s1->BufferPut(k_s1, MakeRowValue(30), WriteIntent::INSERT).ok());
  ASSERT_TRUE(s1->CommitStatement().ok());

  auto s_rej = mgr.Begin(IsolationLevel::SERIALIZABLE);
  ASSERT_TRUE(
      s_rej->BufferPut(k_seed, MakeRowValue(99), WriteIntent::INSERT).ok());
  ASSERT_TRUE(s_rej->CommitStatement().ok());

  auto s2 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  EXPECT_FALSE(s2->Get(k_s2).value().has_value());
  ASSERT_TRUE(s2->BufferPut(k_s2, MakeRowValue(40), WriteIntent::INSERT).ok());
  ASSERT_TRUE(s2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st_s1 = Status::Ok();
  Status st_rej = Status::Ok();
  Status st_s2 = Status::Ok();

  std::thread th1([&]() { st_s1 = mgr.Commit(s1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th_rej([&]() { st_rej = mgr.Commit(s_rej.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));
  std::thread th2([&]() { st_s2 = mgr.Commit(s2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th_rej.join();
  th2.join();

  ASSERT_TRUE(st_hold.ok());
  EXPECT_EQ(failed_batch_txn_count, 2u);
  EXPECT_EQ(st_rej.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(st_s1.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(st_s2.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);
  EXPECT_EQ(mgr.GetCommitPipelineStats().failed_batches, 1u);

  mgr.Abort(s1.get());
  mgr.Abort(s_rej.get());
  mgr.Abort(s2.get());
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

  // Reclaimed timestamp (3) is assigned to the next successful commit.
  auto t_next = mgr.Begin(IsolationLevel::SERIALIZABLE);
  ASSERT_TRUE(
      t_next->BufferPut(k_next, MakeRowValue(50), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_next->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t_next.get()).ok());
  EXPECT_EQ(mgr.CurrentTimestamp(), 3u);
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

  auto reader = mgr.Begin();
  EXPECT_FALSE(reader->Get(k_s1).value().has_value());
  EXPECT_FALSE(reader->Get(k_s2).value().has_value());
  EXPECT_EQ(reader->Get(k_next).value().value(), MakeRowValue(50));
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest,
     GroupCommitRespectsMaxBatchSizeMaxBatchBytesAndOversizedSoloTxn) {
  // 1. max_batch_size = 2 splits 5 queued transactions into batches of 2, 2, 1.
  {
    test::ScopedTempDir tmp("rocksql_txn_gc_max_size_test");
    auto eng = RocksEngine::Open(tmp.string()).value();
    GroupCommitConfig cfg;
    cfg.delay_us = 0;
    cfg.max_batch_size = 2;
    cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
    TxnManager mgr(eng.get(), /*sync_wal=*/false, cfg);

    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool hold_entered = false;
    bool release_hold = false;
    std::vector<size_t> batch_sizes;

    mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
      std::unique_lock<std::mutex> lock(hook_mu);
      batch_sizes.push_back(batch_txn_count);
      if (batch_sizes.size() == 1) {
        hold_entered = true;
        hook_cv.notify_all();
        hook_cv.wait(lock, [&]() { return release_hold; });
      }
      return Status::Ok();
    });

    auto t_hold = mgr.Begin();
    ASSERT_TRUE(
        t_hold
            ->BufferPut(MakeRowKey(1, 0), MakeRowValue(0), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t_hold->CommitStatement().ok());

    std::vector<std::unique_ptr<Transaction>> txns;
    for (int i = 1; i <= 5; ++i) {
      auto t = mgr.Begin();
      ASSERT_TRUE(
          t->BufferPut(MakeRowKey(1, i), MakeRowValue(i), WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      txns.push_back(std::move(t));
    }

    Status st_hold = Status::Ok();
    std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
    {
      std::unique_lock<std::mutex> lock(hook_mu);
      ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                   [&]() { return hold_entered; }));
    }

    std::vector<Status> statuses(5, Status::Ok());
    std::vector<std::thread> threads;
    for (int i = 0; i < 5; ++i) {
      threads.emplace_back(
          [&, i]() { statuses[i] = mgr.Commit(txns[i].get()); });
      ASSERT_TRUE(WaitUntilQueueSize(mgr, static_cast<size_t>(i + 1)));
    }

    {
      std::lock_guard<std::mutex> lock(hook_mu);
      release_hold = true;
    }
    hook_cv.notify_all();

    th_hold.join();
    for (auto& th : threads) {
      th.join();
    }

    ASSERT_TRUE(st_hold.ok());
    for (const Status& st : statuses) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 2, 2, 1}));
    EXPECT_EQ(mgr.CurrentTimestamp(), 6u);
    EXPECT_EQ(mgr.GetCommitPipelineStats().max_batch_size, 2u);
  }

  // 2. max_batch_bytes splits batches cleanly AND oversized single txn commits
  // solo without stalling subsequent transactions.
  {
    test::ScopedTempDir tmp("rocksql_txn_gc_max_bytes_test");
    auto eng = RocksEngine::Open(tmp.string()).value();

    // Measure exact EstimatedWriteBytes() of a standard single-row transaction.
    size_t normal_bytes = 0;
    {
      TxnWriteBuffer probe_buf;
      ASSERT_TRUE(
          probe_buf
              .BufferPut(MakeRowKey(1, 1), MakeRowValue(1), WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(
          probe_buf.CommitStatement(0, IsolationLevel::REPEATABLE_READ).ok());
      normal_bytes = probe_buf.EstimatedWriteBytes();
    }
    ASSERT_GT(normal_bytes, 0u);

    GroupCommitConfig cfg;
    cfg.delay_us = 0;
    cfg.max_batch_size = 64;
    cfg.max_batch_bytes = normal_bytes * 2 + 1;  // Fits 2 normal txns, not 3.
    TxnManager mgr(eng.get(), /*sync_wal=*/false, cfg);

    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool hold_entered = false;
    bool release_hold = false;
    std::vector<size_t> batch_sizes;

    mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
      std::unique_lock<std::mutex> lock(hook_mu);
      batch_sizes.push_back(batch_txn_count);
      if (batch_sizes.size() == 1) {
        hold_entered = true;
        hook_cv.notify_all();
        hook_cv.wait(lock, [&]() { return release_hold; });
      }
      return Status::Ok();
    });

    auto t_hold = mgr.Begin();
    ASSERT_TRUE(
        t_hold
            ->BufferPut(MakeRowKey(1, 0), MakeRowValue(0), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t_hold->CommitStatement().ok());

    // Queue [N1, N2, N3, Oversized, N4, N5]:
    //   - N1 + N2 fit within 2*normal_bytes + 1 (batch of 2).
    //   - N3 cannot coalesce with Oversized (batch of 1).
    //   - Oversized exceeds max_batch_bytes and commits solo (batch of 1).
    //   - N4 + N5 coalesce cleanly after Oversized (batch of 2).
    auto make_normal = [&](int pk) {
      auto t = mgr.Begin();
      EXPECT_TRUE(
          t->BufferPut(MakeRowKey(1, pk), MakeRowValue(pk), WriteIntent::INSERT)
              .ok());
      EXPECT_TRUE(t->CommitStatement().ok());
      return t;
    };
    auto n1 = make_normal(1);
    auto n2 = make_normal(2);
    auto n3 = make_normal(3);

    auto oversized = mgr.Begin();
    const std::string big_text(cfg.max_batch_bytes + 64, 'X');
    ASSERT_TRUE(
        oversized
            ->BufferPut(MakeRowKey(1, 100),
                        RowCodec::EncodeLiveRow(
                            1, std::vector<Value>{Value::MakeText(big_text)}),
                        WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(oversized->CommitStatement().ok());
    ASSERT_GT(oversized->write_count(), 0u);

    auto n4 = make_normal(4);
    auto n5 = make_normal(5);

    Status st_hold = Status::Ok();
    std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
    {
      std::unique_lock<std::mutex> lock(hook_mu);
      ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                   [&]() { return hold_entered; }));
    }

    std::vector<Transaction*> ordered = {n1.get(),        n2.get(), n3.get(),
                                         oversized.get(), n4.get(), n5.get()};
    std::vector<Status> statuses(ordered.size(), Status::Ok());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < ordered.size(); ++i) {
      threads.emplace_back([&, i]() { statuses[i] = mgr.Commit(ordered[i]); });
      ASSERT_TRUE(WaitUntilQueueSize(mgr, i + 1));
    }

    {
      std::lock_guard<std::mutex> lock(hook_mu);
      release_hold = true;
    }
    hook_cv.notify_all();

    th_hold.join();
    for (auto& th : threads) {
      th.join();
    }

    ASSERT_TRUE(st_hold.ok());
    for (const Status& st : statuses) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 2, 1, 1, 2}));
    EXPECT_EQ(mgr.CurrentTimestamp(), 7u);
  }
}

TEST(TxnMvccTest, GroupCommitDelayUsAccumulatesConcurrentWriters) {
  test::ScopedTempDir tmp("rocksql_txn_gc_delay_us_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  GroupCommitConfig cfg;
  cfg.delay_us = 20000;  // 20 ms
  cfg.max_batch_size = 64;
  cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
  TxnManager mgr(eng.get(), /*sync_wal=*/false, cfg);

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

  std::atomic<bool> t1_started{false};
  Status st1 = Status::Ok();
  Status st2 = Status::Ok();

  std::thread th1([&]() {
    t1_started.store(true, std::memory_order_release);
    st1 = mgr.Commit(t1.get());
  });

  while (!t1_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1));

  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });

  th1.join();
  th2.join();

  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st2.ok()) << st2.message();
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 1u);
  EXPECT_EQ(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.committed_txns, 2u);
  EXPECT_EQ(stats.max_batch_size, 2u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);
}

TEST(TxnMvccTest, GroupCommitBarrierInterleavesTransactionalDdlCleanly) {
  test::ScopedTempDir tmp("rocksql_txn_gc_barrier_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);
  auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

  const std::string k_hold = MakeRowKey(1, 0);
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k_ddl_data = MakeRowKey(1, 2);
  const std::string k2 = MakeRowKey(1, 3);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    batch_sizes.push_back(batch_txn_count);
    if (batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(0), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto dml1 = mgr.Begin();
  ASSERT_TRUE(dml1->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
  ASSERT_TRUE(dml1->CommitStatement().ok());

  auto ddl_txn = mgr.Begin();
  {
    CreateTableRequest req;
    req.table_name = "barrier_tbl";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"id"};
    ASSERT_TRUE(cat->CreateTableInTxn(req, ddl_txn.get()).ok());
  }
  ASSERT_TRUE(
      ddl_txn->BufferPut(k_ddl_data, MakeRowValue(20), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(ddl_txn->CommitStatement().ok());

  auto dml2 = mgr.Begin();
  ASSERT_TRUE(dml2->BufferPut(k2, MakeRowValue(30), WriteIntent::INSERT).ok());
  ASSERT_TRUE(dml2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st_ddl = Status::Ok();
  Status st2 = Status::Ok();

  std::thread th1([&]() { st1 = mgr.Commit(dml1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));

  std::thread th_ddl([&]() { st_ddl = mgr.Commit(ddl_txn.get(), cat.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  std::thread th2([&]() { st2 = mgr.Commit(dml2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th_ddl.join();
  th2.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st_ddl.ok()) << st_ddl.message();
  ASSERT_TRUE(st2.ok()) << st2.message();

  EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 1, 1, 1}));

  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_GE(stats.barrier_batches, 1u);
  EXPECT_EQ(stats.total_batches, 4u);
  EXPECT_EQ(stats.committed_txns, 4u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 4u);
  EXPECT_TRUE(cat->GetTable("public", "barrier_tbl").ok());

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(k_hold).value().value(), MakeRowValue(0));
  EXPECT_EQ(reader->Get(k1).value().value(), MakeRowValue(10));
  EXPECT_EQ(reader->Get(k_ddl_data).value().value(), MakeRowValue(20));
  EXPECT_EQ(reader->Get(k2).value().value(), MakeRowValue(30));
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest, GetLatestCommittedRowBoundedByVisibleTs) {
  test::ScopedTempDir tmp("rocksql_txn_latest_row_watermark_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  const std::string k3 = MakeRowKey(1, 3);

  // Write synthetic unpublished MVCC key at ts=10 while CurrentTimestamp() == 0.
  {
    StorageWriteBatch raw = eng->NewWriteBatch();
    raw.PutUdt(k1, /*ts=*/10, MakeRowValue(999));
    ASSERT_TRUE(eng->WriteBatch(&raw, false).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 0u);
  {
    auto probe = mgr.Begin();
    auto res = probe->GetLatestCommittedRow(k1);
    ASSERT_TRUE(res.ok());
    EXPECT_FALSE(res.value().exists);
    mgr.Abort(probe.get());
  }

  // Commit k2 at ts=1 via TxnManager, then write synthetic unpublished ts=100
  // versions for k2 (live) and k3 (tombstone) without advancing watermark_.
  {
    auto t1 = mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(k2, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  {
    StorageWriteBatch raw = eng->NewWriteBatch();
    raw.PutUdt(k2, /*ts=*/100, MakeRowValue(777));
    raw.DeleteUdt(k3, /*ts=*/100);
    ASSERT_TRUE(eng->WriteBatch(&raw, false).ok());
  }

  {
    auto probe = mgr.Begin();
    auto res2 = probe->GetLatestCommittedRow(k2);
    ASSERT_TRUE(res2.ok());
    EXPECT_TRUE(res2.value().exists);
    EXPECT_FALSE(res2.value().is_tombstone);
    EXPECT_EQ(res2.value().commit_ts, 1u);
    EXPECT_EQ(res2.value().value, MakeRowValue(10));

    auto res3 = probe->GetLatestCommittedRow(k3);
    ASSERT_TRUE(res3.ok());
    EXPECT_FALSE(res3.value().exists);
    mgr.Abort(probe.get());
  }
}

TEST(TxnMvccTest, SpilledTxnCommitsSoloWithoutCoalescingAndUnlinksTempFiles) {
  test::ScopedTempDir tmp("rocksql_txn_spilled_solo_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 0;
  gc_cfg.max_batch_size = 64;
  gc_cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 2048;
  buf_cfg.max_write_bytes = 10ULL * 1024ULL * 1024ULL;
  buf_cfg.spill_dir = (tmp.path() / "tmp").string();

  TxnManager mgr(eng.get(), /*sync_wal=*/false, gc_cfg, buf_cfg);

  auto count_spill_files = [&]() -> size_t {
    const auto spill_path = tmp.path() / "tmp";
    if (!std::filesystem::exists(spill_path)) {
      return 0;
    }
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(spill_path)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++count;
      }
    }
    return count;
  };

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    batch_sizes.push_back(batch_txn_count);
    if (batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  // Hold the commit pipeline on `t_hold` while queuing:
  //   [t_spilled, t_small1, t_small2]
  // Verify `t_spilled` runs solo (batch_size == 1) and does NOT coalesce with
  // `t_small1`/`t_small2`, while `t_small1` & `t_small2` still coalesce (2).
  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(MakeRowKey(1, 0), MakeRowValue(0), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto t_spilled = mgr.Begin();
  const std::string big_row = RowCodec::EncodeLiveRow(
      1, std::vector<Value>{Value::MakeText(std::string(256, 'S'))});
  for (int i = 1; i <= 60; ++i) {
    ASSERT_TRUE(
        t_spilled->BufferPut(MakeRowKey(1, i), big_row, WriteIntent::INSERT)
            .ok());
  }
  ASSERT_TRUE(t_spilled->CommitStatement().ok());
  EXPECT_TRUE(t_spilled->write_buffer_stats().has_spilled);
  EXPECT_GT(t_spilled->write_buffer_stats().spilled_disk_bytes, 0u);
  EXPECT_GT(count_spill_files(), 0u);

  auto t_small1 = mgr.Begin();
  ASSERT_TRUE(t_small1
                  ->BufferPut(MakeRowKey(1, 1001), MakeRowValue(1001),
                              WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t_small1->CommitStatement().ok());

  auto t_small2 = mgr.Begin();
  ASSERT_TRUE(t_small2
                  ->BufferPut(MakeRowKey(1, 1002), MakeRowValue(1002),
                              WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t_small2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st_spilled = Status::Ok();
  Status st_small1 = Status::Ok();
  Status st_small2 = Status::Ok();

  std::thread th_spilled([&]() { st_spilled = mgr.Commit(t_spilled.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th_s1([&]() { st_small1 = mgr.Commit(t_small1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));
  std::thread th_s2([&]() { st_small2 = mgr.Commit(t_small2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th_spilled.join();
  th_s1.join();
  th_s2.join();

  ASSERT_TRUE(st_hold.ok()) << st_hold.message();
  ASSERT_TRUE(st_spilled.ok()) << st_spilled.message();
  ASSERT_TRUE(st_small1.ok()) << st_small1.message();
  ASSERT_TRUE(st_small2.ok()) << st_small2.message();

  // Immediately after Commit() (BEFORE t_spilled.reset()), temp spill files
  // must already be closed and unlinked.
  EXPECT_EQ(count_spill_files(), 0u);
  EXPECT_EQ(t_spilled->write_buffer_stats().spilled_disk_bytes, 0u);
  EXPECT_FALSE(t_spilled->write_buffer_stats().has_spilled);
  t_spilled.reset();

  // Batches: [1 (t_hold), 1 (t_spilled solo), 2 (t_small1 + t_small2)].
  EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 1, 2}));
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 3u);
  EXPECT_EQ(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.committed_txns, 4u);
  EXPECT_EQ(stats.max_batch_size, 2u);

  auto reader = mgr.Begin();
  for (int i = 1; i <= 60; ++i) {
    auto got = reader->Get(MakeRowKey(1, i));
    ASSERT_TRUE(got.ok());
    ASSERT_TRUE(got.value().has_value());
    EXPECT_EQ(got.value().value(), big_row);
  }
  EXPECT_EQ(reader->Get(MakeRowKey(1, 1001)).value().value(),
            MakeRowValue(1001));
  EXPECT_EQ(reader->Get(MakeRowKey(1, 1002)).value().value(),
            MakeRowValue(1002));
  mgr.Abort(reader.get());
}

TEST(TxnMvccTest, PostSnapshotInsertThenDeleteAndSameBatchTombstoneConflict) {
  test::ScopedTempDir tmp("rocksql_txn_post_snap_del_conflict_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 0;
  gc_cfg.max_batch_size = 64;
  TxnManager mgr(eng.get(), /*sync_wal=*/false, gc_cfg);

  const std::string k_ins_del = MakeRowKey(1, 10);
  const std::string k_batch_del = MakeRowKey(1, 20);

  // Seed k_batch_del at ts=1; k_ins_del does NOT exist yet at ts=1.
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_batch_del, MakeRowValue(20), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }

  // 1. Reader takes snapshot at ts=1 (k_ins_del absent).
  //    Concurrent txn inserts k_ins_del at ts=2, then another deletes it at ts=3.
  //    `GetLatestCommittedRow(k_ins_del)` MUST report `{exists=true,
  //    is_tombstone=true, commit_ts=3}` via `HasPutInTimestampRange`, and an
  //    UPDATE_OR_DELETE from the ts=1 snapshot MUST fail with 40001!
  auto t_snap = mgr.Begin();
  ASSERT_EQ(t_snap->read_ts(), 1u);

  {
    auto t_ins = mgr.Begin();
    ASSERT_TRUE(
        t_ins->BufferPut(k_ins_del, MakeRowValue(100), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t_ins->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_ins.get()).ok());
  }
  {
    auto t_del = mgr.Begin();
    ASSERT_TRUE(t_del->BufferDelete(k_ins_del).ok());
    ASSERT_TRUE(t_del->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_del.get()).ok());
  }

  auto latest = t_snap->GetLatestCommittedRow(k_ins_del);
  ASSERT_TRUE(latest.ok()) << latest.status().message();
  EXPECT_TRUE(latest.value().exists);
  EXPECT_TRUE(latest.value().is_tombstone);
  EXPECT_GT(latest.value().commit_ts, t_snap->read_ts());

  ASSERT_TRUE(t_snap
                  ->BufferPut(k_ins_del, MakeRowValue(999),
                              WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(t_snap->CommitStatement().ok());
  Status st_snap = mgr.Commit(t_snap.get());
  EXPECT_FALSE(st_snap.ok());
  EXPECT_EQ(st_snap.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t_snap.get());

  // 2. Same-batch tombstone 40001: T_del deletes `k_batch_del` while T_upd
  //    updates `k_batch_del` in the EXACT SAME coalesced Group Commit batch.
  //    T_del commits first, and T_upd MUST fail with 40001 via `in_batch_writes`!
  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold
          ->BufferPut(MakeRowKey(1, 99), MakeRowValue(99), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto t_del2 = mgr.Begin();
  ASSERT_TRUE(t_del2->BufferDelete(k_batch_del).ok());
  ASSERT_TRUE(t_del2->CommitStatement().ok());

  auto t_upd2 = mgr.Begin();
  ASSERT_TRUE(t_upd2
                  ->BufferPut(k_batch_del, MakeRowValue(202),
                              WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(t_upd2->CommitStatement().ok());

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  mgr.SetBeforeWriteBatchHookForTest([&](size_t) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    if (!hold_entered) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  Status st_hold = Status::Ok();
  Status st_del2 = Status::Ok();
  Status st_upd2 = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
  {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_cv.wait(lock, [&]() { return hold_entered; });
  }

  std::thread th_del2([&]() { st_del2 = mgr.Commit(t_del2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th_upd2([&]() { st_upd2 = mgr.Commit(t_upd2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th_del2.join();
  th_upd2.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st_del2.ok()) << st_del2.message();
  EXPECT_FALSE(st_upd2.ok());
  EXPECT_EQ(st_upd2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t_upd2.get());
}

TEST(TxnMvccTest, RocksEngineBatchHasPutInTimestampRangeParityAcrossCfs) {
  test::ScopedTempDir tmp("rocksql_rocks_batch_range_probe_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  // Construct keys spanning all 3 UDT column families (`cf_data` 0x01,
  // `cf_index` 0x02, `cf_meta` 0x03) plus multi-table prefixes in `cf_data`.
  const std::string d_t1_k1 = MakeRowKey(1, 1);  // Put@2, Del@4
  const std::string d_t1_k2 = MakeRowKey(1, 2);  // Put@3, Put@7, Del@8
  const std::string d_t1_k3 = MakeRowKey(1, 3);  // Never written
  const std::string d_t2_k1 = MakeRowKey(2, 1);  // Put@5, Del@6
  const std::vector<bool> asc_order{false};
  const std::string idx_k1 = KeyCodec::EncodeNonUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeInt4(100)}, asc_order,
      std::vector<Value>{Value::MakeInt4(1)});  // Put@4, Del@7
  const std::string idx_k2 = KeyCodec::EncodeNonUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeInt4(200)}, asc_order,
      std::vector<Value>{Value::MakeInt4(2)});  // Never written
  const std::string meta_k1 = KeyCodec::EncodeMetaTableKey(42);  // Put@6

  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    wb.PutUdt(d_t1_k1, 2, MakeRowValue(10));
    wb.PutUdt(d_t1_k2, 3, MakeRowValue(20));
    wb.DeleteUdt(d_t1_k1, 4);
    wb.PutUdt(idx_k1, 4, "idx");
    wb.PutUdt(d_t2_k1, 5, MakeRowValue(50));
    wb.DeleteUdt(d_t2_k1, 6);
    wb.PutUdt(meta_k1, 6, "meta");
    wb.PutUdt(d_t1_k2, 7, MakeRowValue(21));
    wb.DeleteUdt(idx_k1, 7);
    wb.DeleteUdt(d_t1_k2, 8);
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
    ASSERT_TRUE(eng->SyncWAL().ok());
  }

  // Empty input fast path.
  {
    std::vector<bool> out;
    ASSERT_TRUE(eng->BatchHasPutInTimestampRange({}, {}, 10, &out).ok());
    EXPECT_TRUE(out.empty());
  }

  std::vector<std::string> owned_keys = {d_t1_k1, d_t1_k2, d_t1_k3, d_t2_k1,
                                         idx_k1,  idx_k2,  meta_k1};
  std::sort(owned_keys.begin(), owned_keys.end());
  std::vector<std::string_view> sorted_keys(owned_keys.begin(),
                                            owned_keys.end());

  auto verify_parity = [&](const std::vector<uint64_t>& start_ts,
                           uint64_t end_ts) {
    std::vector<bool> batch_out;
    ASSERT_TRUE(eng->BatchHasPutInTimestampRange(sorted_keys, start_ts, end_ts,
                                                 &batch_out)
                    .ok());
    ASSERT_EQ(batch_out.size(), sorted_keys.size());
    for (size_t i = 0; i < sorted_keys.size(); ++i) {
      auto single_res =
          eng->HasPutInTimestampRange(sorted_keys[i], start_ts[i], end_ts);
      ASSERT_TRUE(single_res.ok()) << single_res.status().message();
      EXPECT_EQ(batch_out[i], single_res.value())
          << "Mismatch at key index " << i << " start_ts=" << start_ts[i]
          << " end_ts=" << end_ts;
    }
  };

  // Mixed per-key start timestamps including `start_ts > end_ts`, exact
  // boundary hits, and keys whose highest version lies below their start_ts.
  verify_parity({1, 5, 1, 6, 4, 1, 7}, /*end_ts=*/10);
  verify_parity({5, 9, 12, 7, 8, 2, 6}, /*end_ts=*/10);
  verify_parity({11, 11, 11, 11, 11, 11, 11}, /*end_ts=*/10);
  verify_parity({1, 1, 1, 1, 1, 1, 1}, /*end_ts=*/3);

  // Flush & compact MemTables into on-disk SSTs to exercise SST prefix-bloom
  // seeks across all 3 UDT column families as well as MemTable seeks.
  ASSERT_TRUE(eng->CompactData().ok());
  verify_parity({1, 5, 1, 6, 4, 1, 7}, /*end_ts=*/10);
  verify_parity({5, 9, 12, 7, 8, 2, 6}, /*end_ts=*/10);
  verify_parity({1, 1, 1, 1, 1, 1, 1}, /*end_ts=*/3);

  // Advance `FullHistoryTsLow()` to 6 and verify clamping parity (both
  // `eff_start_ts <= end_ts` and `eff_start_ts > end_ts`).
  ASSERT_TRUE(eng->AdvanceFullHistoryTsLow(6).ok());
  verify_parity({1, 2, 3, 4, 5, 6, 7}, /*end_ts=*/10);
  verify_parity({1, 2, 3, 4, 5, 6, 7}, /*end_ts=*/5);
}
