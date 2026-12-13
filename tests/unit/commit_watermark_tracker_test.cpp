// =============================================================================
// tests/unit/commit_watermark_tracker_test.cpp — Unit Tests for CommitWatermarkTracker
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "txn/commit_watermark_tracker.hpp"

namespace rocksql {
namespace {

TEST(CommitWatermarkTrackerTest, InitialStateAndSequentialAllocation) {
  CommitWatermarkTracker tracker;
  EXPECT_EQ(tracker.VisibleTs(), 0u);
  EXPECT_EQ(tracker.AllocatedTs(), 0u);

  const Result<uint64_t> first = tracker.AllocateBatch(1);
  ASSERT_TRUE(first.ok()) << first.status().message();
  EXPECT_EQ(first.value(), 1u);
  EXPECT_EQ(tracker.AllocatedTs(), 1u);
  EXPECT_EQ(tracker.VisibleTs(), 0u);

  const Result<uint64_t> second = tracker.AllocateBatch(3);
  ASSERT_TRUE(second.ok()) << second.status().message();
  EXPECT_EQ(second.value(), 2u);
  EXPECT_EQ(tracker.AllocatedTs(), 4u);
  EXPECT_EQ(tracker.VisibleTs(), 0u);

  EXPECT_EQ(tracker.Complete(1, 1), 1u);
  EXPECT_EQ(tracker.VisibleTs(), 1u);
  EXPECT_EQ(tracker.AllocatedTs(), 4u);

  EXPECT_EQ(tracker.Complete(2, 3), 4u);
  EXPECT_EQ(tracker.VisibleTs(), 4u);
  EXPECT_EQ(tracker.AllocatedTs(), 4u);

  CommitWatermarkTracker seeded(42);
  EXPECT_EQ(seeded.VisibleTs(), 42u);
  EXPECT_EQ(seeded.AllocatedTs(), 42u);

  const Result<uint64_t> seeded_batch = seeded.AllocateBatch(3);
  ASSERT_TRUE(seeded_batch.ok()) << seeded_batch.status().message();
  EXPECT_EQ(seeded_batch.value(), 43u);
  EXPECT_EQ(seeded.AllocatedTs(), 45u);
  EXPECT_EQ(seeded.VisibleTs(), 42u);

  EXPECT_EQ(seeded.Complete(43, 3), 45u);
  EXPECT_EQ(seeded.VisibleTs(), 45u);
}

TEST(CommitWatermarkTrackerTest,
     OutOfOrderCompletionHoldsWatermarkUntilGapCloses) {
  CommitWatermarkTracker tracker(0);

  const Result<uint64_t> s1 = tracker.AllocateBatch(1);  // [1, 1]
  const Result<uint64_t> s2 = tracker.AllocateBatch(2);  // [2, 3]
  const Result<uint64_t> s3 = tracker.AllocateBatch(1);  // [4, 4]
  ASSERT_TRUE(s1.ok() && s2.ok() && s3.ok());
  EXPECT_EQ(s1.value(), 1u);
  EXPECT_EQ(s2.value(), 2u);
  EXPECT_EQ(s3.value(), 4u);
  EXPECT_EQ(tracker.AllocatedTs(), 4u);
  EXPECT_EQ(tracker.VisibleTs(), 0u);

  // Completing [4, 4] and [2, 3] out of order must keep VisibleTs() at 0
  // because [1, 1] is still in flight.
  EXPECT_EQ(tracker.Complete(4, 1), 0u);
  EXPECT_EQ(tracker.VisibleTs(), 0u);

  EXPECT_EQ(tracker.Complete(2, 2), 0u);
  EXPECT_EQ(tracker.VisibleTs(), 0u);

  // Closing the [1, 1] gap must jump VisibleTs() directly across [1..4].
  EXPECT_EQ(tracker.Complete(1, 1), 4u);
  EXPECT_EQ(tracker.VisibleTs(), 4u);
  EXPECT_EQ(tracker.AllocatedTs(), 4u);
}

TEST(CommitWatermarkTrackerTest,
     RollbackOrSettleRewindsTailWithoutAdvancingVisibleTs) {
  CommitWatermarkTracker tracker(10);

  const Result<uint64_t> tail = tracker.AllocateBatch(3);  // [11, 13]
  ASSERT_TRUE(tail.ok()) << tail.status().message();
  EXPECT_EQ(tail.value(), 11u);
  EXPECT_EQ(tracker.AllocatedTs(), 13u);
  EXPECT_EQ(tracker.VisibleTs(), 10u);

  tracker.RollbackOrSettle(11, 3);
  EXPECT_EQ(tracker.AllocatedTs(), 10u);
  EXPECT_EQ(tracker.VisibleTs(), 10u);

  const Result<uint64_t> reallocated = tracker.AllocateBatch(1);
  ASSERT_TRUE(reallocated.ok()) << reallocated.status().message();
  EXPECT_EQ(reallocated.value(), 11u);
  EXPECT_EQ(tracker.AllocatedTs(), 11u);
  EXPECT_EQ(tracker.VisibleTs(), 10u);

  EXPECT_EQ(tracker.Complete(11, 1), 11u);
  EXPECT_EQ(tracker.VisibleTs(), 11u);

  // Tail rewind also preserves earlier out-of-order watermark blocks.
  const Result<uint64_t> blocker = tracker.AllocateBatch(1);   // [12, 12]
  const Result<uint64_t> middle = tracker.AllocateBatch(2);    // [13, 14]
  const Result<uint64_t> new_tail = tracker.AllocateBatch(2);  // [15, 16]
  ASSERT_TRUE(blocker.ok() && middle.ok() && new_tail.ok());

  EXPECT_EQ(tracker.Complete(middle.value(), 2), 11u);
  tracker.RollbackOrSettle(new_tail.value(), 2);
  EXPECT_EQ(tracker.AllocatedTs(), 14u);
  EXPECT_EQ(tracker.VisibleTs(), 11u);

  EXPECT_EQ(tracker.Complete(blocker.value(), 1), 14u);
  EXPECT_EQ(tracker.VisibleTs(), 14u);
}

TEST(CommitWatermarkTrackerTest, RollbackOrSettleSettlesNonTailHole) {
  CommitWatermarkTracker tracker(10);

  const Result<uint64_t> hole = tracker.AllocateBatch(2);   // [11, 12]
  const Result<uint64_t> after = tracker.AllocateBatch(1);  // [13, 13]
  ASSERT_TRUE(hole.ok() && after.ok());
  EXPECT_EQ(hole.value(), 11u);
  EXPECT_EQ(after.value(), 13u);

  EXPECT_EQ(tracker.Complete(13, 1), 10u);
  EXPECT_EQ(tracker.VisibleTs(), 10u);

  // [11, 12] is not at the tail because [13, 13] was already allocated beyond
  // it, so RollbackOrSettle must settle the hole and advance VisibleTs() to 13.
  tracker.RollbackOrSettle(11, 2);
  EXPECT_EQ(tracker.VisibleTs(), 13u);
  EXPECT_EQ(tracker.AllocatedTs(), 13u);

  const Result<uint64_t> next = tracker.AllocateBatch(1);
  ASSERT_TRUE(next.ok());
  EXPECT_EQ(next.value(), 14u);
}

TEST(CommitWatermarkTrackerTest, RejectsZeroCountAndOverflow) {
  CommitWatermarkTracker tracker(0);

  const Result<uint64_t> zero = tracker.AllocateBatch(0);
  EXPECT_FALSE(zero.ok());
  EXPECT_EQ(zero.status().sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(tracker.AllocatedTs(), 0u);
  EXPECT_EQ(tracker.VisibleTs(), 0u);

  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  CommitWatermarkTracker near_max(kMax - 2);

  const Result<uint64_t> zero_near_max = near_max.AllocateBatch(0);
  EXPECT_FALSE(zero_near_max.ok());
  EXPECT_EQ(zero_near_max.status().sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(near_max.AllocatedTs(), kMax - 2);

  const Result<uint64_t> overflow = near_max.AllocateBatch(3);
  EXPECT_FALSE(overflow.ok());
  EXPECT_EQ(overflow.status().sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(near_max.AllocatedTs(), kMax - 2);
  EXPECT_EQ(near_max.VisibleTs(), kMax - 2);

  // Exact boundary fit up to UINT64_MAX succeeds and completes cleanly without
  // wraparound.
  const Result<uint64_t> exact = near_max.AllocateBatch(2);
  ASSERT_TRUE(exact.ok()) << exact.status().message();
  EXPECT_EQ(exact.value(), kMax - 1);
  EXPECT_EQ(near_max.AllocatedTs(), kMax);
  EXPECT_EQ(near_max.VisibleTs(), kMax - 2);

  const Result<uint64_t> post_max = near_max.AllocateBatch(1);
  EXPECT_FALSE(post_max.ok());
  EXPECT_EQ(post_max.status().sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(near_max.AllocatedTs(), kMax);
  EXPECT_EQ(near_max.VisibleTs(), kMax - 2);

  EXPECT_EQ(near_max.Complete(kMax - 1, 2), kMax);
  EXPECT_EQ(near_max.VisibleTs(), kMax);
}

TEST(CommitWatermarkTrackerTest, MultiThreadedOutOfOrderStress) {
  constexpr size_t kThreads = 8;
  constexpr size_t kSpansPerThread = 200;

  CommitWatermarkTracker tracker(0);
  std::atomic<uint64_t> expected_total{0};
  std::atomic<bool> workers_done{false};
  std::atomic<bool> invariant_ok{true};

  // Observer thread continuously checks monotonicity of VisibleTs() and that
  // VisibleTs() <= AllocatedTs() throughout concurrent allocations/completions.
  std::thread observer([&]() {
    uint64_t prev_visible = 0;
    while (!workers_done.load(std::memory_order_acquire)) {
      const uint64_t vis = tracker.VisibleTs();
      const uint64_t alloc = tracker.AllocatedTs();
      if (vis < prev_visible || vis > alloc) {
        invariant_ok.store(false, std::memory_order_release);
        break;
      }
      prev_visible = vis;
      std::this_thread::yield();
    }
  });

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (size_t t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      std::vector<std::pair<uint64_t, uint64_t>> spans;
      spans.reserve(kSpansPerThread);
      uint64_t local_ts_sum = 0;

      for (size_t i = 0; i < kSpansPerThread; ++i) {
        const uint64_t count = 1 + ((t + i) % 3);
        const Result<uint64_t> res = tracker.AllocateBatch(count);
        if (!res.ok()) {
          invariant_ok.store(false, std::memory_order_release);
          return;
        }
        spans.emplace_back(res.value(), count);
        local_ts_sum += count;

        const uint64_t vis = tracker.VisibleTs();
        const uint64_t alloc = tracker.AllocatedTs();
        if (vis > alloc) {
          invariant_ok.store(false, std::memory_order_release);
        }
      }

      expected_total.fetch_add(local_ts_sum, std::memory_order_relaxed);

      std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^ (t + 1));
      std::shuffle(spans.begin(), spans.end(), rng);

      for (const auto& [first_ts, count] : spans) {
        const uint64_t new_vis = tracker.Complete(first_ts, count);
        const uint64_t alloc = tracker.AllocatedTs();
        if (new_vis > alloc) {
          invariant_ok.store(false, std::memory_order_release);
        }
      }
    });
  }

  for (std::thread& w : workers) {
    w.join();
  }
  workers_done.store(true, std::memory_order_release);
  observer.join();

  ASSERT_TRUE(invariant_ok.load(std::memory_order_acquire));
  const uint64_t expected = expected_total.load(std::memory_order_relaxed);
  EXPECT_EQ(tracker.AllocatedTs(), expected);
  EXPECT_EQ(tracker.VisibleTs(), expected);
}

TEST(CommitWatermarkTrackerTest,
     CompleteContiguousAdvancesAtomicallyOverBothSpans) {
  CommitWatermarkTracker tracker(10);

  // Allocate adjacent spans [11, 11] (aborted commit_ts) and [12, 12]
  // (restore_ts), then spin a reader sampling `VisibleTs()` continuously while
  // settling both via `CompleteContiguous(11, 1, 1)`: reader MUST NEVER observe
  // 11 (must jump directly from 10 to 12).
  auto s1 = tracker.AllocateBatch(1);
  auto s2 = tracker.AllocateBatch(1);
  ASSERT_TRUE(s1.ok() && s2.ok());
  EXPECT_EQ(s1.value(), 11u);
  EXPECT_EQ(s2.value(), 12u);
  EXPECT_EQ(tracker.VisibleTs(), 10u);

  std::atomic<bool> stop{false};
  std::atomic<bool> saw_intermediate{false};
  std::thread reader([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      if (tracker.VisibleTs() == 11u) {
        saw_intermediate.store(true, std::memory_order_release);
      }
    }
  });

  EXPECT_EQ(tracker.CompleteContiguous(11, 1, 1), 12u);
  EXPECT_EQ(tracker.VisibleTs(), 12u);

  stop.store(true, std::memory_order_release);
  reader.join();
  EXPECT_FALSE(saw_intermediate.load(std::memory_order_acquire));

  // Also verify multi-span drainage when a later span [16, 17] already
  // completed ahead of contiguous spans [13, 14] and [15, 15].
  auto a = tracker.AllocateBatch(2);  // [13, 14]
  auto b = tracker.AllocateBatch(1);  // [15, 15]
  auto c = tracker.AllocateBatch(2);  // [16, 17]
  ASSERT_TRUE(a.ok() && b.ok() && c.ok());
  EXPECT_EQ(tracker.Complete(16, 2), 12u);
  EXPECT_EQ(tracker.CompleteContiguous(13, 2, 1), 17u);
  EXPECT_EQ(tracker.VisibleTs(), 17u);
}

}  // namespace
}  // namespace rocksql
