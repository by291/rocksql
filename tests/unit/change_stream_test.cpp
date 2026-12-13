// Unit tests for RockSQL async post-commit ChangeStream:
//   - Zero-subscriber relaxed atomic fast path & 64-bit bloom table filtering
//   - Multi-subscriber ordering, per-table filtering, and blocking Poll wakeup
//   - Bounded ring eviction (batch-count & byte caps) -> RESYNC_REQUIRED ->
//     ResetCursorToLatest
//   - PublishOversized signaling & single oversized Publish auto-degradation
//   - Close draining unread batches before returning CLOSED & safe teardown

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "txn/change_stream.hpp"

using namespace rocksql;

namespace {

ChangeBatch MakeSingleEventBatch(uint32_t table_id, uint64_t commit_ts,
                                 ChangeOp op, std::string pk,
                                 std::string payload) {
  ChangeBatch batch;
  batch.min_commit_ts = commit_ts;
  batch.max_commit_ts = commit_ts;
  ChangeEvent ev;
  ev.table_id = table_id;
  ev.commit_ts = commit_ts;
  ev.op = op;
  ev.logical_pk = std::move(pk);
  ev.row_payload = std::move(payload);
  batch.approx_bytes = ChangeStream::EstimateEventBytes(ev);
  batch.events.push_back(std::move(ev));
  return batch;
}

}  // namespace

TEST(ChangeStreamTest, ZeroSubscriberFastPathAndBloomTableFilter) {
  std::atomic<uint64_t> visible_ts{42};
  ChangeStream stream(ChangeStreamConfig{}, [&]() {
    return visible_ts.load(std::memory_order_acquire);
  });

  EXPECT_FALSE(stream.HasAnySubscriber());
  EXPECT_FALSE(stream.IsTableSubscribed(1));
  EXPECT_FALSE(stream.IsTableSubscribed(65));

  {
    auto sub_t1 = stream.Subscribe({1, 1});
    EXPECT_TRUE(sub_t1.is_open());
    EXPECT_EQ(sub_t1.attached_visible_ts(), 42u);
    EXPECT_EQ(sub_t1.table_ids(), (std::vector<uint32_t>{1}));
    EXPECT_TRUE(stream.HasAnySubscriber());
    EXPECT_TRUE(stream.IsTableSubscribed(1));
    // Bloom collision (`65 & 63 == 1 & 63`) conservatively returns true.
    EXPECT_TRUE(stream.IsTableSubscribed(65));
    EXPECT_FALSE(stream.IsTableSubscribed(2));

    {
      auto sub_all = stream.Subscribe();
      EXPECT_TRUE(stream.HasAnySubscriber());
      EXPECT_TRUE(stream.IsTableSubscribed(2));
      EXPECT_TRUE(stream.IsTableSubscribed(9999));
    }

    // After `sub_all` RAII destructs, mask restores cleanly to `{1}` only.
    EXPECT_TRUE(stream.HasAnySubscriber());
    EXPECT_TRUE(stream.IsTableSubscribed(1));
    EXPECT_FALSE(stream.IsTableSubscribed(2));
    EXPECT_FALSE(stream.IsTableSubscribed(9999));
  }

  // After all subscriptions RAII destruct, zero-subscriber fast path resumes.
  EXPECT_FALSE(stream.HasAnySubscriber());
  EXPECT_FALSE(stream.IsTableSubscribed(1));
}

TEST(ChangeStreamTest, TableFilteringMultiSubscriberOrderingAndBlockingPoll) {
  ChangeStream stream;

  auto sub_t1 = stream.Subscribe({1});
  auto sub_t2 = stream.Subscribe({2});
  auto sub_all = stream.Subscribe();

  // Non-blocking poll on empty stream returns TIMEOUT.
  std::vector<ChangeBatch> out;
  EXPECT_EQ(stream.Poll(&sub_t1, /*timeout_ms=*/0, &out),
            ChangePollStatus::TIMEOUT);
  EXPECT_TRUE(out.empty());

  // Publish mixed batch (tables 1 & 2), table-2-only batch, and table-1
  // TRUNCATE batch.
  {
    ChangeBatch mixed;
    mixed.min_commit_ts = 10;
    mixed.max_commit_ts = 11;
    mixed.events.push_back(ChangeEvent{1, 10, ChangeOp::PUT, "pk1", "val1"});
    mixed.events.push_back(ChangeEvent{2, 11, ChangeOp::PUT, "pk2", "val2"});
    stream.Publish(std::move(mixed));
  }
  stream.Publish(MakeSingleEventBatch(2, 12, ChangeOp::DELETE, "pk2", ""));
  stream.Publish(MakeSingleEventBatch(1, 13, ChangeOp::TRUNCATE, "", ""));

  // `sub_t1` sees only table-1 events from seq 1 and seq 3 (skipping seq 2).
  ASSERT_EQ(stream.Poll(&sub_t1, 0, &out), ChangePollStatus::OK);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].seq_no, 1u);
  ASSERT_EQ(out[0].events.size(), 1u);
  EXPECT_EQ(out[0].events[0].table_id, 1u);
  EXPECT_EQ(out[0].events[0].op, ChangeOp::PUT);
  EXPECT_EQ(out[0].events[0].logical_pk, "pk1");
  EXPECT_EQ(out[0].events[0].row_payload, "val1");

  EXPECT_EQ(out[1].seq_no, 3u);
  ASSERT_EQ(out[1].events.size(), 1u);
  EXPECT_EQ(out[1].events[0].table_id, 1u);
  EXPECT_EQ(out[1].events[0].op, ChangeOp::TRUNCATE);

  // `sub_t2` sees seq 1 (PUT) and seq 2 (DELETE), skipping seq 3.
  ASSERT_EQ(stream.Poll(&sub_t2, 0, &out), ChangePollStatus::OK);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].seq_no, 1u);
  EXPECT_EQ(out[0].events[0].table_id, 2u);
  EXPECT_EQ(out[1].seq_no, 2u);
  EXPECT_EQ(out[1].events[0].op, ChangeOp::DELETE);

  // `sub_all` sees all 3 batches in strictly ascending seq_no order.
  ASSERT_EQ(stream.Poll(&sub_all, 0, &out), ChangePollStatus::OK);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_EQ(out[0].seq_no, 1u);
  EXPECT_EQ(out[0].events.size(), 2u);
  EXPECT_EQ(out[1].seq_no, 2u);
  EXPECT_EQ(out[2].seq_no, 3u);

  // Blocking poll on `sub_t1`: unrelated table-2 publish must NOT return empty
  // OK; subsequent table-1 publish wakes it immediately with OK.
  std::vector<ChangeBatch> woken_out;
  ChangePollStatus woken_status = ChangePollStatus::TIMEOUT;
  std::thread consumer([&]() {
    woken_status = stream.Poll(&sub_t1, /*timeout_ms=*/5000, &woken_out);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  stream.Publish(MakeSingleEventBatch(2, 14, ChangeOp::PUT, "pk2b", "v2b"));
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  stream.Publish(MakeSingleEventBatch(1, 15, ChangeOp::PUT, "pk1b", "v1b"));

  consumer.join();
  ASSERT_EQ(woken_status, ChangePollStatus::OK);
  ASSERT_EQ(woken_out.size(), 1u);
  EXPECT_EQ(woken_out[0].events.size(), 1u);
  EXPECT_EQ(woken_out[0].events[0].logical_pk, "pk1b");
  EXPECT_EQ(woken_out[0].events[0].commit_ts, 15u);

  // `Poll()` with `out == nullptr` MUST NOT spuriously return OK on a
  // bloom-colliding non-matching table (`65 & 63 == 1 & 63`).
  stream.Publish(MakeSingleEventBatch(65, 16, ChangeOp::PUT, "pk65", "v65"));
  EXPECT_EQ(stream.Poll(&sub_t1, /*timeout_ms=*/0, /*out=*/nullptr),
            ChangePollStatus::TIMEOUT);
  stream.Publish(MakeSingleEventBatch(1, 17, ChangeOp::PUT, "pk1c", "v1c"));
  EXPECT_EQ(stream.Poll(&sub_t1, /*timeout_ms=*/0, /*out=*/nullptr),
            ChangePollStatus::OK);
}

TEST(ChangeStreamTest, BoundedRingEvictionTriggersResyncAndResetCursor) {
  // 1. Eviction by `max_ring_batches`.
  {
    ChangeStreamConfig cfg;
    cfg.max_ring_bytes = 1024 * 1024;
    cfg.max_ring_batches = 2;
    ChangeStream stream(cfg);

    auto slow_sub = stream.Subscribe();
    for (uint64_t ts = 1; ts <= 5; ++ts) {
      stream.Publish(
          MakeSingleEventBatch(1, ts, ChangeOp::PUT, "k", "payload"));
    }

    std::vector<ChangeBatch> out;
    uint64_t resync_ts = 0;
    EXPECT_EQ(stream.Poll(&slow_sub, 0, &out, &resync_ts),
              ChangePollStatus::RESYNC_REQUIRED);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(resync_ts, 5u);

    // After catching up from RocksDB, `ResetCursorToLatest` returns the
    // catch-up timestamp ceiling and resumes live tail streaming.
    EXPECT_EQ(stream.ResetCursorToLatest(&slow_sub), 5u);
    EXPECT_EQ(stream.Poll(&slow_sub, 0, &out), ChangePollStatus::TIMEOUT);

    stream.Publish(MakeSingleEventBatch(1, 6, ChangeOp::PUT, "k6", "v6"));
    ASSERT_EQ(stream.Poll(&slow_sub, 0, &out), ChangePollStatus::OK);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].max_commit_ts, 6u);
    EXPECT_EQ(out[0].events[0].logical_pk, "k6");
  }

  // 2. Eviction by `max_ring_bytes`.
  {
    const std::string big_payload(256, 'A');
    const size_t one_batch_bytes = ChangeStream::EstimateEventBytes(
        ChangeEvent{1, 1, ChangeOp::PUT, "k", big_payload});
    ChangeStreamConfig cfg;
    cfg.max_ring_bytes = one_batch_bytes * 2 + 16;  // Holds at most 2 batches.
    cfg.max_ring_batches = 100;
    ChangeStream stream(cfg);

    auto slow_sub = stream.Subscribe();
    stream.Publish(
        MakeSingleEventBatch(1, 10, ChangeOp::PUT, "k", big_payload));
    stream.Publish(
        MakeSingleEventBatch(1, 11, ChangeOp::PUT, "k", big_payload));
    stream.Publish(
        MakeSingleEventBatch(1, 12, ChangeOp::PUT, "k", big_payload));

    std::vector<ChangeBatch> out;
    uint64_t resync_ts = 0;
    EXPECT_EQ(stream.Poll(&slow_sub, 0, &out, &resync_ts),
              ChangePollStatus::RESYNC_REQUIRED);
    EXPECT_EQ(resync_ts, 12u);
  }
}

TEST(ChangeStreamTest, PublishOversizedWakesWaitingConsumersWithResync) {
  ChangeStreamConfig cfg;
  cfg.max_ring_bytes = 512;
  cfg.max_ring_batches = 64;
  ChangeStream stream(cfg);

  auto sub = stream.Subscribe({1});

  std::vector<ChangeBatch> out;
  uint64_t resync_ts = 0;
  ChangePollStatus st = ChangePollStatus::TIMEOUT;
  std::thread waiter(
      [&]() { st = stream.Poll(&sub, /*timeout_ms=*/5000, &out, &resync_ts); });

  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  stream.PublishOversized(/*min_commit_ts=*/20, /*max_commit_ts=*/25);

  waiter.join();
  EXPECT_EQ(st, ChangePollStatus::RESYNC_REQUIRED);
  EXPECT_EQ(resync_ts, 25u);

  stream.ResetCursorToLatest(&sub);

  // Single `Publish()` exceeding `max_ring_bytes` also auto-degrades cleanly.
  stream.Publish(
      MakeSingleEventBatch(1, 30, ChangeOp::PUT, "k", std::string(1024, 'Z')));
  EXPECT_EQ(stream.Poll(&sub, 0, &out, &resync_ts),
            ChangePollStatus::RESYNC_REQUIRED);
  EXPECT_EQ(resync_ts, 30u);
}

TEST(ChangeStreamTest, CloseDrainsUnreadWakesWaitersAndOutlivesSafe) {
  ChangeStream::Subscription surviving_sub;

  {
    ChangeStream stream;
    auto sub1 = stream.Subscribe();
    auto sub2 = stream.Subscribe();

    stream.Publish(MakeSingleEventBatch(1, 7, ChangeOp::PUT, "k7", "v7"));
    // `sub2` drains batch 1 so it blocks on the next poll.
    std::vector<ChangeBatch> drained;
    ASSERT_EQ(stream.Poll(&sub2, 0, &drained), ChangePollStatus::OK);
    ASSERT_EQ(drained.size(), 1u);

    ChangePollStatus sub2_st = ChangePollStatus::TIMEOUT;
    std::thread waiter([&]() {
      std::vector<ChangeBatch> ignored;
      sub2_st = stream.Poll(&sub2, /*timeout_ms=*/5000, &ignored);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    stream.Close();
    waiter.join();
    EXPECT_EQ(sub2_st, ChangePollStatus::CLOSED);

    // `sub1` still drains unread batch 1 BEFORE receiving CLOSED.
    std::vector<ChangeBatch> out;
    ASSERT_EQ(stream.Poll(&sub1, 0, &out), ChangePollStatus::OK);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].max_commit_ts, 7u);
    EXPECT_EQ(stream.Poll(&sub1, 0, &out), ChangePollStatus::CLOSED);

    // Subscribing after `Close()` returns an already-closed handle.
    auto late_sub = stream.Subscribe();
    EXPECT_FALSE(late_sub.is_open());
    EXPECT_EQ(stream.Poll(&late_sub, 0, &out), ChangePollStatus::CLOSED);

    // Move `sub1` out so it destructs AFTER `stream` is destroyed.
    surviving_sub = std::move(sub1);
  }

  // Destroying/closing `surviving_sub` after `stream` teardown is a safe no-op.
  surviving_sub.Close();
  EXPECT_FALSE(surviving_sub.is_open());
}
