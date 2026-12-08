// =============================================================================
// tests/unit/worker_pool_test.cpp — Adaptive Blocking-Aware WorkerPool Tests
// =============================================================================
//
// Verifies the core concurrency, starvation-protection, lifecycle, and
// exception-safety guarantees of `rocksql::WorkerPool`:
//   1. Elastic compensation threads spawn when core threads enter
//      `ScopedBlockingWait`, unblocking lock holders cleanly.
//   2. `ScopedBlockingWait` is re-entrant per thread and a no-op outside pool
//      worker threads.
//   3. Reserved `Priority::HIGH` lane survives complete `Priority::NORMAL`
//      saturation up to `max_threads` without starvation.
//   4. Idle compensation and reserved threads shrink back to `core_threads`
//      after `idle_shrink_timeout_ms` and are reaped cleanly.
//   5. `Stop()` drains all queued `NORMAL` and `HIGH` work, joins every worker
//      thread, rejects subsequent submissions, and is idempotent.
//   6. Uncaught exceptions inside tasks never leak worker slots or crash
//      pool threads on either lane.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "common/blocking_wait_scope.hpp"
#include "common/config.hpp"
#include "common/cooperative_scheduler.hpp"
#include "server/concurrency_policy.hpp"
#include "server/resource_scheduler.hpp"
#include "server/worker_pool.hpp"

namespace rocksql {
namespace {

// Reusable one-shot latch that enters `ScopedBlockingWait` strictly around its
// sleeping `condition_variable::wait`, mirroring RockSQL engine wait sites.
class BlockingLatch {
 public:
  void Wait() {
    std::unique_lock<std::mutex> lk(mu_);
    if (released_) {
      return;
    }
    ScopedBlockingWait blocking_wait;
    cv_.wait(lk, [this]() { return released_; });
  }

  void Release() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      released_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool released_ = false;
};

// Declared immediately AFTER `WorkerPool` so C++ reverse destruction releases
// `BlockingLatch` first, unblocking any waiting workers before `~WorkerPool()`
// joins them and before task-captured atomics / `BlockingLatch` are destroyed.
class ScopedLatchRelease {
 public:
  explicit ScopedLatchRelease(BlockingLatch* latch) noexcept
      : latch_(latch) {}
  ~ScopedLatchRelease() {
    if (latch_ != nullptr) {
      latch_->Release();
    }
  }

  ScopedLatchRelease(const ScopedLatchRelease&) = delete;
  ScopedLatchRelease& operator=(const ScopedLatchRelease&) = delete;

 private:
  BlockingLatch* latch_;
};

template <typename Pred>
bool WaitUntil(Pred&& pred,
               std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return true;
}

}  // namespace

TEST(WorkerPoolTest, CompensationThreadUnblocksHolderWhenAllCoreThreadsBlocked) {
  BlockingLatch latch;
  std::atomic<int> completed{0};
  std::atomic<bool> task3_saw_compensation{false};
  std::atomic<bool> task3_saw_peak{false};

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 2,
      .max_threads = 6,
      .reserved_high_threads = 2,
      .idle_shrink_timeout_ms = 30000,
  });
  ScopedLatchRelease release_guard(&latch);

  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      latch.Wait();
      completed.fetch_add(1, std::memory_order_release);
    }));
  }

  ASSERT_TRUE(WaitUntil([&]() {
    return pool.GetStats().blocked_threads == 2;
  }));
  EXPECT_EQ(pool.GetStats().active_running_threads, 0u);

  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
    const WorkerPoolStats stats = pool.GetStats();
    task3_saw_compensation.store(stats.compensation_spawns >= 1,
                                 std::memory_order_release);
    task3_saw_peak.store(stats.peak_threads >= 3, std::memory_order_release);
    latch.Release();
    completed.fetch_add(1, std::memory_order_release);
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return completed.load(std::memory_order_acquire) == 3 &&
           s.blocked_threads == 0 && s.active_running_threads == 0;
  }));

  EXPECT_TRUE(task3_saw_compensation.load(std::memory_order_acquire));
  EXPECT_TRUE(task3_saw_peak.load(std::memory_order_acquire));

  const WorkerPoolStats stats = pool.GetStats();
  EXPECT_GE(stats.compensation_spawns, 1u);
  EXPECT_GE(stats.peak_threads, 3u);
  EXPECT_EQ(stats.normal_dispatches, 3u);
  EXPECT_EQ(stats.blocked_threads, 0u);
  EXPECT_EQ(stats.active_running_threads, 0u);
}

TEST(WorkerPoolTest, NestedScopedBlockingWaitIsReentrantAndNoOpOutsidePool) {
  std::atomic<bool> done{false};
  uint32_t observed_outer = 99;
  uint32_t observed_inner = 99;
  uint32_t observed_after_inner = 99;
  uint32_t observed_after_outer = 99;

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 2,
      .max_threads = 4,
  });

  // Outside any WorkerPool thread, ScopedBlockingWait must be a clean no-op.
  {
    ScopedBlockingWait outer_non_pool;
    ScopedBlockingWait inner_non_pool;
    EXPECT_EQ(pool.GetStats().blocked_threads, 0u);
  }
  EXPECT_EQ(pool.GetStats().blocked_threads, 0u);

  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
    {
      ScopedBlockingWait outer;
      observed_outer = pool.GetStats().blocked_threads;
      {
        ScopedBlockingWait inner;
        observed_inner = pool.GetStats().blocked_threads;
      }
      observed_after_inner = pool.GetStats().blocked_threads;
    }
    observed_after_outer = pool.GetStats().blocked_threads;
    done.store(true, std::memory_order_release);
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    return done.load(std::memory_order_acquire);
  }));

  EXPECT_EQ(observed_outer, 1u);
  EXPECT_EQ(observed_inner, 1u);
  EXPECT_EQ(observed_after_inner, 1u);
  EXPECT_EQ(observed_after_outer, 0u);
  EXPECT_EQ(pool.GetStats().blocked_threads, 0u);
}

TEST(WorkerPoolTest, HighPriorityReservedLaneSurvivesFullNormalSaturation) {
  BlockingLatch latch;
  std::atomic<int> normal_completed{0};
  std::atomic<bool> high_executed{false};
  std::atomic<bool> high_ran_while_normals_blocked{false};

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 2,
      .max_threads = 2,
      .reserved_high_threads = 2,
      .idle_shrink_timeout_ms = 30000,
  });
  ScopedLatchRelease release_guard(&latch);

  // Saturate both general threads with blocked NORMAL tasks.
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      latch.Wait();
      normal_completed.fetch_add(1, std::memory_order_release);
    }));
  }

  ASSERT_TRUE(WaitUntil([&]() {
    return pool.GetStats().blocked_threads == 2;
  }));

  // Queue 4 more NORMAL tasks behind the blocked general threads.
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      normal_completed.fetch_add(1, std::memory_order_release);
    }));
  }

  // Give the pool a brief window to confirm no extra general or reserved threads
  // spawn while only NORMAL tasks exist at max_threads = 2.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  {
    const WorkerPoolStats saturated_stats = pool.GetStats();
    EXPECT_EQ(saturated_stats.current_threads, 2u);
    EXPECT_EQ(saturated_stats.peak_threads, 2u);
    EXPECT_EQ(saturated_stats.compensation_spawns, 0u);
    EXPECT_EQ(saturated_stats.reserved_spawns, 0u);
    EXPECT_EQ(normal_completed.load(std::memory_order_acquire), 0);
  }

  // Submit HIGH priority task that unblocks the NORMAL tasks via reserved lane.
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::HIGH, [&]() {
    high_ran_while_normals_blocked.store(
        pool.GetStats().blocked_threads == 2 &&
            normal_completed.load(std::memory_order_acquire) == 0,
        std::memory_order_release);
    high_executed.store(true, std::memory_order_release);
    latch.Release();
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return high_executed.load(std::memory_order_acquire) &&
           normal_completed.load(std::memory_order_acquire) == 6 &&
           s.blocked_threads == 0 && s.active_running_threads == 0;
  }));

  EXPECT_TRUE(high_ran_while_normals_blocked.load(std::memory_order_acquire));

  const WorkerPoolStats final_stats = pool.GetStats();
  EXPECT_GE(final_stats.reserved_spawns, 1u);
  EXPECT_GE(final_stats.high_dispatches, 1u);
  EXPECT_EQ(final_stats.normal_dispatches, 6u);
  EXPECT_LE(final_stats.peak_threads, 4u);
  EXPECT_EQ(final_stats.blocked_threads, 0u);
  EXPECT_EQ(final_stats.active_running_threads, 0u);
}

TEST(WorkerPoolTest, IdleCompensationAndReservedThreadsShrinkBackToCore) {
  BlockingLatch latch;
  std::atomic<int> completed{0};
  std::atomic<int> post_shrink_done{0};

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 2,
      .max_threads = 6,
      .reserved_high_threads = 2,
      .idle_shrink_timeout_ms = 50,
  });
  ScopedLatchRelease release_guard(&latch);

  // Spike general pool all the way to max_threads = 6 with blocked NORMAL tasks.
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      latch.Wait();
      completed.fetch_add(1, std::memory_order_release);
    }));
  }

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return s.blocked_threads == 6 && s.current_threads == 6 &&
           s.compensation_spawns >= 4;
  }));

  // Now spike the reserved HIGH lane as well while general threads are capped.
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::HIGH, [&]() {
    latch.Wait();
    completed.fetch_add(1, std::memory_order_release);
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return s.blocked_threads == 7 && s.current_threads == 7 &&
           s.reserved_spawns >= 1;
  }));

  latch.Release();
  ASSERT_TRUE(WaitUntil([&]() {
    return completed.load(std::memory_order_acquire) == 7;
  }));

  // Both compensation and reserved threads must retire after idle timeout.
  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return s.current_threads == 2 && s.idle_retirements >= 2;
  }));

  const WorkerPoolStats shrunk_stats = pool.GetStats();
  EXPECT_EQ(shrunk_stats.current_threads, 2u);
  EXPECT_GE(shrunk_stats.idle_retirements, 5u);

  // Verify the shrunk pool still executes fresh NORMAL and HIGH tasks cleanly.
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
    post_shrink_done.fetch_add(1, std::memory_order_release);
  }));
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::HIGH, [&]() {
    post_shrink_done.fetch_add(1, std::memory_order_release);
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    return post_shrink_done.load(std::memory_order_acquire) == 2;
  }));
}

TEST(WorkerPoolTest, StopDrainsQueuedWorkAndJoinsAllThreads) {
  std::atomic<int> executed{0};
  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 2,
      .max_threads = 4,
  });

  for (int i = 0; i < 32; ++i) {
    const auto prio = (i % 2 == 0) ? WorkerPool::Priority::NORMAL
                                   : WorkerPool::Priority::HIGH;
    ASSERT_TRUE(pool.Submit(prio, [&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      executed.fetch_add(1, std::memory_order_release);
    }));
  }

  pool.Stop();

  EXPECT_EQ(executed.load(std::memory_order_acquire), 32);
  EXPECT_EQ(pool.GetStats().current_threads, 0u);
  EXPECT_FALSE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
    executed.fetch_add(1, std::memory_order_release);
  }));
  EXPECT_FALSE(pool.Submit(WorkerPool::Priority::HIGH, [&]() {
    executed.fetch_add(1, std::memory_order_release);
  }));

  // Second Stop() must be an idempotent no-op.
  pool.Stop();
  EXPECT_EQ(executed.load(std::memory_order_acquire), 32);
}

TEST(WorkerPoolTest, ExceptionInsideTaskDoesNotLeakWorkerOrSlot) {
  BlockingLatch latch;
  std::atomic<int> blocked_completed{0};
  std::atomic<int> followup_done{0};

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 2,
      .max_threads = 2,
      .reserved_high_threads = 2,
      .idle_shrink_timeout_ms = 30000,
  });
  ScopedLatchRelease release_guard(&latch);

  // 1. Throw inside a NORMAL task on a general thread.
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, []() {
    throw std::runtime_error("intentional normal task failure");
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return s.normal_dispatches == 1 && s.active_running_threads == 0;
  }));

  // 2. Saturate both general threads and throw inside a HIGH task on the
  //    reserved lane, verifying reserved running slots also remain balanced.
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      latch.Wait();
      blocked_completed.fetch_add(1, std::memory_order_release);
    }));
  }

  ASSERT_TRUE(WaitUntil([&]() {
    return pool.GetStats().blocked_threads == 2;
  }));

  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::HIGH, []() {
    throw std::runtime_error("intentional high reserved task failure");
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return s.reserved_spawns >= 1 && s.high_dispatches == 1 &&
           s.active_running_threads == 0;
  }));

  latch.Release();
  ASSERT_TRUE(WaitUntil([&]() {
    return blocked_completed.load(std::memory_order_acquire) == 2 &&
           pool.GetStats().blocked_threads == 0 &&
           pool.GetStats().active_running_threads == 0;
  }));

  // 3. Verify subsequent NORMAL and HIGH tasks still execute cleanly.
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
    followup_done.fetch_add(1, std::memory_order_release);
  }));
  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::HIGH, [&]() {
    followup_done.fetch_add(1, std::memory_order_release);
  }));

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return followup_done.load(std::memory_order_acquire) == 2 &&
           s.active_running_threads == 0 && s.blocked_threads == 0;
  }));
  EXPECT_EQ(pool.GetStats().active_running_threads, 0u);
  EXPECT_EQ(pool.GetStats().blocked_threads, 0u);
}

TEST(WorkerPoolTest, BoundedQueueRejectsNormalExcessAndAllowsHighBypass) {
  BlockingLatch latch;
  std::atomic<int> normal_done{0};
  std::atomic<bool> high_done{false};

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 1,
      .max_threads = 1,
      .reserved_high_threads = 1,
      .idle_shrink_timeout_ms = 30000,
      .max_queued_tasks = 2,
  });
  ScopedLatchRelease release_guard(&latch);

  EXPECT_EQ(pool.max_queued_tasks(), 2u);

  // Occupy the lone general thread so subsequent NORMAL submissions queue up.
  ASSERT_EQ(pool.TrySubmit(WorkerPool::Priority::NORMAL,
                           [&]() {
                             latch.Wait();
                             normal_done.fetch_add(1,
                                                   std::memory_order_release);
                           }),
            WorkerPool::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(
      WaitUntil([&]() { return pool.GetStats().blocked_threads == 1; }));

  // Fill the bounded queue to capacity (2 queued NORMAL tasks).
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(pool.TrySubmit(WorkerPool::Priority::NORMAL,
                             [&]() {
                               normal_done.fetch_add(
                                   1, std::memory_order_release);
                             }),
              WorkerPool::SubmitStatus::ACCEPTED);
  }

  // Additional NORMAL submissions must be rejected immediately with QUEUE_FULL.
  EXPECT_EQ(pool.TrySubmit(WorkerPool::Priority::NORMAL, []() {}),
            WorkerPool::SubmitStatus::QUEUE_FULL);
  EXPECT_FALSE(pool.Submit(WorkerPool::Priority::NORMAL, []() {}));
  EXPECT_EQ(pool.GetStats().rejected_submissions, 2u);

  // Priority::HIGH must bypass `max_queued_tasks` so active transactions and
  // teardown cleanups never deadlock when the NORMAL queue is full.
  ASSERT_EQ(pool.TrySubmit(WorkerPool::Priority::HIGH,
                           [&]() {
                             high_done.store(true, std::memory_order_release);
                             latch.Release();
                           }),
            WorkerPool::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return high_done.load(std::memory_order_acquire) &&
           normal_done.load(std::memory_order_acquire) == 3 &&
           s.active_running_threads == 0 && s.blocked_threads == 0;
  }));

  EXPECT_EQ(pool.GetStats().rejected_submissions, 2u);

  pool.Stop();
  EXPECT_EQ(pool.TrySubmit(WorkerPool::Priority::NORMAL, []() {}),
            WorkerPool::SubmitStatus::STOPPING);
  EXPECT_EQ(pool.TrySubmit(WorkerPool::Priority::HIGH, []() {}),
            WorkerPool::SubmitStatus::STOPPING);
}

TEST(WorkerPoolTest, ReapsRetiredThreadsOnWorkersWithoutBlockingSubmit) {
  BlockingLatch latch;
  std::atomic<int> completed{0};
  std::atomic<int> post_retire_done{0};

  WorkerPool pool(WorkerPoolConfig{
      .core_threads = 1,
      .max_threads = 4,
      .reserved_high_threads = 2,
      .idle_shrink_timeout_ms = 30,
  });
  ScopedLatchRelease release_guard(&latch);

  // Spike both general compensation and reserved HIGH threads.
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      latch.Wait();
      completed.fetch_add(1, std::memory_order_release);
    }));
  }
  ASSERT_TRUE(WaitUntil([&]() {
    return pool.GetStats().blocked_threads == 4;
  }));

  ASSERT_TRUE(pool.Submit(WorkerPool::Priority::HIGH, [&]() {
    latch.Wait();
    completed.fetch_add(1, std::memory_order_release);
  }));
  ASSERT_TRUE(WaitUntil([&]() {
    return pool.GetStats().blocked_threads == 5;
  }));

  latch.Release();
  ASSERT_TRUE(WaitUntil([&]() {
    return completed.load(std::memory_order_acquire) == 5;
  }));

  // Wait for all 4 elastic threads to retire after idle timeout.
  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return s.current_threads == 1 && s.idle_retirements >= 4;
  }));

  // Submit follow-up tasks; peer workers reap retired handles between tasks.
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(pool.Submit(WorkerPool::Priority::NORMAL, [&]() {
      post_retire_done.fetch_add(1, std::memory_order_release);
    }));
  }

  ASSERT_TRUE(WaitUntil([&]() {
    const WorkerPoolStats s = pool.GetStats();
    return post_retire_done.load(std::memory_order_acquire) == 8 &&
           s.active_running_threads == 0;
  }));

  pool.Stop();
  EXPECT_EQ(pool.GetStats().current_threads, 0u);
}

TEST(WorkerPoolTest, ConcurrencyPolicyResolveDefaultsOverridesOverflowAndOlap) {
  DbConfig cfg;
  cfg.worker_threads = 0;
  cfg.max_worker_threads = 0;
  cfg.parallel_query_threads = 0;
  cfg.max_concurrent_olap_queries = 0;
  cfg.gc_interval_ms = 15000;
  cfg.auto_analyze_interval_ms = 5000;

  // Low hardware concurrency floors core workers at 4 and max workers at 64.
  const ConcurrencyPolicy low_hw =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/2);
  EXPECT_EQ(low_hw.core_worker_threads, 4u);
  EXPECT_EQ(low_hw.max_worker_threads, 64u);
  EXPECT_EQ(low_hw.reserved_high_threads, 2u);
  EXPECT_EQ(low_hw.parallel_query_threads, 2u);
  EXPECT_EQ(low_hw.max_concurrent_olap, 2u);
  EXPECT_EQ(low_hw.max_olap_waiters, 16u);
  EXPECT_EQ(low_hw.gc_interval_ms, 15000u);
  EXPECT_EQ(low_hw.auto_analyze_interval_ms, 5000u);

  // High hardware concurrency scales core workers and caps parallel_query at 8.
  const ConcurrencyPolicy high_hw =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/16);
  EXPECT_EQ(high_hw.core_worker_threads, 16u);
  EXPECT_EQ(high_hw.max_worker_threads, 128u);
  EXPECT_EQ(high_hw.reserved_high_threads, 8u);
  EXPECT_EQ(high_hw.parallel_query_threads, 8u);
  EXPECT_EQ(high_hw.max_concurrent_olap, 8u);
  EXPECT_EQ(high_hw.max_olap_waiters, 32u);

  // Explicit overrides take precedence over DbConfig, and max < core clamps up.
  cfg.worker_threads = 10;
  cfg.max_worker_threads = 50;
  cfg.max_concurrent_olap_queries = 5;
  cfg.parallel_query_threads = 99;
  const ConcurrencyPolicy overridden = ConcurrencyPolicy::Resolve(
      cfg, /*hw_threads=*/8, /*worker_threads_override=*/6,
      /*max_worker_threads_override=*/3);
  EXPECT_EQ(overridden.core_worker_threads, 6u);
  EXPECT_EQ(overridden.max_worker_threads, 6u);
  EXPECT_EQ(overridden.reserved_high_threads, 3u);
  EXPECT_EQ(overridden.parallel_query_threads, 64u);
  EXPECT_EQ(overridden.max_concurrent_olap, 5u);
  EXPECT_EQ(overridden.max_olap_waiters, 4u);

  // Overflow guard: `core_worker_threads * 8` saturates at UINT32_MAX without
  // 32-bit wraparound (regression for former database.cpp multiplication).
  DbConfig overflow_cfg;
  overflow_cfg.worker_threads = 600'000'000u;
  overflow_cfg.max_worker_threads = 0;
  const ConcurrencyPolicy overflow =
      ConcurrencyPolicy::Resolve(overflow_cfg, /*hw_threads=*/8);
  EXPECT_EQ(overflow.core_worker_threads, 600'000'000u);
  EXPECT_EQ(overflow.max_worker_threads, std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(overflow.max_olap_waiters,
            std::numeric_limits<uint32_t>::max() / 4u);
}

TEST(WorkerPoolTest, ResourceSchedulerLifecycleMaintenanceAndLazyWorkerPool) {
  DbConfig cfg;
  cfg.worker_threads = 2;
  cfg.max_worker_threads = 8;
  cfg.parallel_query_threads = 2;
  cfg.max_concurrent_olap_queries = 1;
  cfg.gc_interval_ms = 20;
  cfg.auto_analyze_interval_ms = 20;

  const ConcurrencyPolicy policy = ConcurrencyPolicy::Resolve(cfg, 4);
  ResourceScheduler scheduler(cfg, policy);

  ASSERT_NE(scheduler.scheduler(), nullptr);
  EXPECT_EQ(scheduler.scheduler()->GetStats().compute_cores, 2u);
  EXPECT_EQ(scheduler.scheduler()->GetStats().olap_max_cores, 1u);

  // Before StartMaintenance(), no background maintenance threads are running,
  // and `CooperativeScheduler` starts lazily with zero live OS threads.
  const ResourceSchedulerSnapshot before_snap = scheduler.GetSnapshot();
  EXPECT_FALSE(before_snap.gc_thread_running);
  EXPECT_FALSE(before_snap.auto_analyze_thread_running);
  EXPECT_EQ(before_snap.scheduler_stats.compute_cores, 2u);
  EXPECT_EQ(before_snap.scheduler_stats.olap_max_cores, 1u);
  EXPECT_EQ(before_snap.scheduler_stats.live_os_threads, 0u);

  std::atomic<int> gc_ticks{0};
  std::atomic<int> analyze_ticks{0};
  scheduler.StartMaintenance(
      [&]() { gc_ticks.fetch_add(1, std::memory_order_release); },
      [&]() { analyze_ticks.fetch_add(1, std::memory_order_release); });

  ASSERT_TRUE(WaitUntil([&]() {
    return gc_ticks.load(std::memory_order_acquire) >= 1 &&
           analyze_ticks.load(std::memory_order_acquire) >= 1;
  }));

  const ResourceSchedulerSnapshot running_snap = scheduler.GetSnapshot();
  EXPECT_TRUE(running_snap.gc_thread_running);
  EXPECT_TRUE(running_snap.auto_analyze_thread_running);

  // Manual triggers run serialized against periodic ticks.
  const int gc_before = gc_ticks.load(std::memory_order_acquire);
  const int analyze_before = analyze_ticks.load(std::memory_order_acquire);
  scheduler.RunGcNow();
  scheduler.RunAutoAnalyzeNow();
  EXPECT_GT(gc_ticks.load(std::memory_order_acquire), gc_before);
  EXPECT_GT(analyze_ticks.load(std::memory_order_acquire), analyze_before);

  // Lazy WorkerPool creation honors overrides via ConcurrencyPolicy.
  auto pool = scheduler.CreateWorkerPool(/*override_core=*/2,
                                         /*override_max=*/6);
  ASSERT_NE(pool, nullptr);
  EXPECT_EQ(pool->core_threads(), 2u);
  EXPECT_EQ(pool->max_threads(), 6u);
  pool->Stop();

  // Stop() sets cooperative flags, joins threads, and is idempotent.
  scheduler.Stop();
  scheduler.Stop();
  EXPECT_TRUE(scheduler.gc_cancel_flag()->load(std::memory_order_acquire));
  EXPECT_TRUE(
      scheduler.auto_analyze_stop_flag()->load(std::memory_order_acquire));

  const ResourceSchedulerSnapshot stopped_snap = scheduler.GetSnapshot();
  EXPECT_FALSE(stopped_snap.gc_thread_running);
  EXPECT_FALSE(stopped_snap.auto_analyze_thread_running);
}

}  // namespace rocksql
