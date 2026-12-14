// =============================================================================
// tests/unit/sidecar_sync_driver_test.cpp — SidecarSyncDriver Concurrency Tests
// =============================================================================
//
// Validates the shared cooperative sidecar background-task driver
// (`src/runtime/sidecar_sync_driver.{hpp,cpp}`):
//   - Dekker total-order `WakeSync()` stress: rapid multi-producer wakeups
//     against a slow consumer never lose the final pending update.
//   - `WakeSync(false)` no-op behavior and post-`StopAndDrain()` suppression.
//   - Coalesced `ScheduleCompactionIfIdle()` scheduling (`L2_OLAP`) while one
//     compaction pass is in flight and re-enablement once it completes.
//   - Ad-hoc `TrySubmitBackgroundTask()` execution and deterministic
//     `StopAndDrain()` barrier synchronization across in-flight tasks.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "runtime/cooperative_scheduler.hpp"
#include "runtime/sidecar_sync_driver.hpp"

namespace rocksql {
namespace {

TEST(SidecarSyncDriverTest, DekkerWakeSyncNeverLosesRapidConcurrentWakeups) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.lazy_start = false;
  CooperativeScheduler sched(cfg);

  std::atomic<uint64_t> produced_seq{0};
  std::atomic<uint64_t> observed_seq{0};
  std::atomic<uint64_t> sync_invocations{0};

  std::mutex done_mu;
  std::condition_variable done_cv;

  constexpr uint64_t kTargetSeq = 4000;

  SidecarSyncDriver driver(
      &sched, /*sync_fair_key=*/0x1111ULL, /*compaction_fair_key=*/0x2222ULL,
      [&]() {
        sync_invocations.fetch_add(1, std::memory_order_relaxed);
        const uint64_t snap = produced_seq.load(std::memory_order_seq_cst);
        observed_seq.store(snap, std::memory_order_seq_cst);
        if (snap >= kTargetSeq) {
          std::lock_guard<std::mutex> lk(done_mu);
          done_cv.notify_all();
        }
      },
      [](uint64_t) {});

  // Inactive wakeups must be a zero-cost no-op.
  driver.WakeSync(/*has_active_work=*/false);
  EXPECT_EQ(sync_invocations.load(std::memory_order_relaxed), 0u);

  // Hammer `WakeSync(true)` from 4 concurrent producer threads to exercise
  // the `sync_requested_` / `sync_scheduled_` Dekker boundary repeatedly.
  constexpr int kThreads = 4;
  constexpr uint64_t kPerThread = kTargetSeq / kThreads;
  std::vector<std::thread> producers;
  producers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    producers.emplace_back([&]() {
      for (uint64_t i = 0; i < kPerThread; ++i) {
        produced_seq.fetch_add(1, std::memory_order_seq_cst);
        driver.WakeSync(/*has_active_work=*/true);
      }
    });
  }
  for (std::thread& th : producers) {
    th.join();
  }

  {
    std::unique_lock<std::mutex> lk(done_mu);
    const bool caught_up = done_cv.wait_for(lk, std::chrono::seconds(5), [&]() {
      return observed_seq.load(std::memory_order_seq_cst) >= kTargetSeq;
    });
    ASSERT_TRUE(caught_up) << "lost wakeup: observed=" << observed_seq.load()
                           << " expected=" << kTargetSeq;
  }

  EXPECT_EQ(observed_seq.load(std::memory_order_seq_cst), kTargetSeq);
  EXPECT_GT(sync_invocations.load(std::memory_order_relaxed), 0u);

  driver.StopAndDrain();
  EXPECT_TRUE(driver.IsStopped());
  EXPECT_TRUE(driver.stopped_flag().load(std::memory_order_acquire));

  // Wakeups after `StopAndDrain()` must not execute `sync_fn`.
  const uint64_t invocations_after_stop =
      sync_invocations.load(std::memory_order_relaxed);
  driver.WakeSync(/*has_active_work=*/true);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(sync_invocations.load(std::memory_order_relaxed),
            invocations_after_stop);

  sched.Stop();
}

TEST(SidecarSyncDriverTest, CompactionCoalescesAndReEnablesAfterCompletion) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.lazy_start = false;
  CooperativeScheduler sched(cfg);

  std::mutex mu;
  std::condition_variable cv;
  bool compact_entered = false;
  bool allow_compact_finish = false;
  std::atomic<int> compact_runs{0};
  std::atomic<uint64_t> last_gc_ts{0};

  SidecarSyncDriver driver(
      &sched, /*sync_fair_key=*/0x3333ULL, /*compaction_fair_key=*/0x4444ULL,
      []() {},
      [&](uint64_t safe_gc_ts) {
        last_gc_ts.store(safe_gc_ts, std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lk(mu);
          compact_entered = true;
          cv.notify_all();
        }
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&]() { return allow_compact_finish; });
        }
        compact_runs.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        cv.notify_all();
      });

  ASSERT_TRUE(driver.ScheduleCompactionIfIdle(/*safe_gc_ts=*/100));

  // Wait until the first compaction pass is actively executing.
  {
    std::unique_lock<std::mutex> lk(mu);
    ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(5),
                            [&]() { return compact_entered; }));
  }

  // Concurrent compaction requests while one is in-flight must coalesce.
  EXPECT_FALSE(driver.ScheduleCompactionIfIdle(/*safe_gc_ts=*/200));
  EXPECT_FALSE(driver.ScheduleCompactionIfIdle(/*safe_gc_ts=*/300));

  // Allow the first pass to complete and verify a follow-up pass is accepted.
  {
    std::lock_guard<std::mutex> lk(mu);
    allow_compact_finish = true;
    cv.notify_all();
  }
  {
    std::unique_lock<std::mutex> lk(mu);
    ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(5),
                            [&]() { return compact_runs.load() == 1; }));
  }

  // Wait briefly for `TaskGuard` to clear `compaction_scheduled_` then schedule
  // a second pass.
  bool second_scheduled = false;
  for (int attempt = 0; attempt < 200; ++attempt) {
    if (driver.ScheduleCompactionIfIdle(/*safe_gc_ts=*/400)) {
      second_scheduled = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(second_scheduled);

  {
    std::unique_lock<std::mutex> lk(mu);
    ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(5),
                            [&]() { return compact_runs.load() == 2; }));
  }

  driver.StopAndDrain();
  EXPECT_EQ(compact_runs.load(), 2);
  EXPECT_EQ(last_gc_ts.load(), 400u);
  EXPECT_FALSE(driver.ScheduleCompactionIfIdle(/*safe_gc_ts=*/500));

  sched.Stop();
}

TEST(SidecarSyncDriverTest, AdHocBackgroundTaskDrainsBeforeStopReturns) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.lazy_start = false;
  CooperativeScheduler sched(cfg);

  SidecarSyncDriver driver(
      &sched, 0x5555ULL, 0x6666ULL, []() {}, [](uint64_t) {});

  std::mutex mu;
  std::condition_variable cv;
  bool task_started = false;
  std::atomic<bool> task_finished{false};

  const bool submitted = driver.TrySubmitBackgroundTask(
      WorkloadTier::L1_INTERACTIVE,
      [&]() {
        {
          std::lock_guard<std::mutex> lk(mu);
          task_started = true;
          cv.notify_all();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        task_finished.store(true, std::memory_order_release);
      },
      /*fair_key=*/0x7777ULL);
  ASSERT_TRUE(submitted);

  {
    std::unique_lock<std::mutex> lk(mu);
    ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(5),
                            [&]() { return task_started; }));
  }

  // `StopAndDrain()` MUST block until the in-flight ad-hoc task completes.
  driver.StopAndDrain();
  EXPECT_TRUE(task_finished.load(std::memory_order_acquire));

  // Idempotent second call and post-stop submission rejection.
  driver.StopAndDrain();
  EXPECT_FALSE(driver.TrySubmitBackgroundTask(
      WorkloadTier::L1_INTERACTIVE, []() {}, /*fair_key=*/0x7777ULL));

  sched.Stop();
}

}  // namespace
}  // namespace rocksql
