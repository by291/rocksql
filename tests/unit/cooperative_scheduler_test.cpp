// =============================================================================
// tests/unit/cooperative_scheduler_test.cpp — CooperativeScheduler & Budget Tests
// =============================================================================
//
// Verifies the core unified scheduling, runtime workload demotion, and atomic
// wait-event primitives in `rocksql_common`:
//   1. Strict 4-tier MLFQ priority order (`L0_TXN_CONTROL > L0_OLTP >
//      L1_INTERACTIVE > L2_OLAP`) and `compute_cores` runnable cap.
//   2. `olap_max_cores` cap enforcement and per-`fair_key` DRR fairness.
//   3. Cooperative yield preempting `L2_OLAP` for waiting `L0_OLTP` with
//      `("CPU", "OlapThrottle")` wait-event observability and seamless resume.
//   4. Non-blocking `OnExitBlocking` lock-order safety + post-wait yield.
//   5. Mid-flight demotion enforcing `olap_max_cores` via `ShouldYieldFast`
//      even when `l0_waiting_count == 0`.
//   6. `L0_TXN_CONTROL` elastic blocking compensation under full saturation.
//   7. Nested `RunParallel` inline fallback and clean `Stop()` waking yielded
//      workers with zero detached threads.
//   8. Prompt cancellation wakeup (`< 50ms`) of yielded `L2_OLAP` workers under
//      continuous `L0_OLTP` pressure.
//   9. Queue backpressure (`QUEUE_FULL`), `L0_TXN_CONTROL` / `bypass_queue_cap`
//      bypass, and live `ReconfigureLimits`.
//  10. Lazy startup, zero-wait elastic thread reaping on workers, and exception
//      token safety.
//  11. `QueryExecutionBudget` runtime demotion (`L0 -> L1 -> L2`),
//      `QueryMemoryPool::ReparentToOlap()`, `MarkSpilled()`, `SessionActivity`
//      tier/wait-event/xmin updates, and off-pool safety.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/resource/cooperative_scheduler.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/observability/session_activity.hpp"
#include "common/base/status.hpp"
#include "runtime/resource/workload_budget.hpp"

namespace {

using namespace rocksql;

// Simple reusable latch for deterministic thread synchronization in tests.
class TestLatch {
 public:
  explicit TestLatch(uint32_t expected) : remaining_(expected) {}

  void CountDown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (remaining_ > 0) {
      --remaining_;
      if (remaining_ == 0) {
        cv_.notify_all();
      }
    }
  }

  bool WaitFor(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, timeout, [this]() { return remaining_ == 0; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  uint32_t remaining_ = 0;
};

// Simple manual-reset gate for releasing parked tasks cleanly.
class TestGate {
 public:
  void Open() {
    std::lock_guard<std::mutex> lk(mu_);
    open_ = true;
    cv_.notify_all();
  }

  void Wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this]() { return open_; });
  }

  void WaitBlocking() {
    std::unique_lock<std::mutex> lk(mu_);
    if (!open_) {
      ScopedBlockingWait blocking_wait;
      cv_.wait(lk, [this]() { return open_; });
    }
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool open_ = false;
};

// Polls `predicate` until true or `timeout` elapses.
template <typename Pred>
bool WaitUntil(Pred&& predicate, std::chrono::milliseconds timeout =
                                     std::chrono::milliseconds(3000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return predicate();
}

// -----------------------------------------------------------------------------
// 1. Priority Order & Compute Cores Cap
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, PriorityOrderAndComputeCoresCap) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 2;
  cfg.interactive_max_cores = 2;
  cfg.l0_control_reserved_threads = 2;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  // Part A: Saturate compute_cores = 2 with 2 non-blocking tasks, enqueue
  // tasks across all 4 tiers while saturated, and verify strict dequeue order.
  // Use a separate single-core scheduler so dequeue order is 100% deterministic.
  {
    CooperativeSchedulerConfig seq_cfg;
    seq_cfg.compute_cores = 1;
    seq_cfg.max_threads = 4;
    seq_cfg.olap_max_cores = 1;
    seq_cfg.interactive_max_cores = 1;
    seq_cfg.l0_control_reserved_threads = 1;
    seq_cfg.lazy_start = false;

    CooperativeScheduler seq_sched(seq_cfg);

    TestLatch blocker_started(1);
    TestGate blocker_release;
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_OLTP,
                                  [&]() {
                                    blocker_started.CountDown();
                                    blocker_release.Wait();
                                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(blocker_started.WaitFor(std::chrono::seconds(2)));

    std::mutex order_mu;
    std::vector<WorkloadTier> order;
    TestLatch all_done(3);

    auto record_task = [&](WorkloadTier t) {
      return [&, t]() {
        {
          std::lock_guard<std::mutex> lk(order_mu);
          order.push_back(t);
        }
        all_done.CountDown();
      };
    };

    // Enqueue in reverse priority order: L2 -> L1 -> L0_OLTP.
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L2_OLAP,
                                  record_task(WorkloadTier::L2_OLAP), 1),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L1_INTERACTIVE,
                                  record_task(WorkloadTier::L1_INTERACTIVE), 2),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_OLTP,
                                  record_task(WorkloadTier::L0_OLTP)),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    // Enqueue L0_TXN_CONTROL: even while general core is busy, control lane
    // runs immediately (higher priority than queued L0_OLTP / L1 / L2).
    TestLatch ctrl_done(1);
    std::atomic<bool> ctrl_ran_before_release{false};
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                                  [&]() {
                                    ctrl_ran_before_release.store(
                                        true, std::memory_order_release);
                                    ctrl_done.CountDown();
                                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(2)));
    EXPECT_TRUE(ctrl_ran_before_release.load(std::memory_order_acquire));

    blocker_release.Open();
    ASSERT_TRUE(all_done.WaitFor(std::chrono::seconds(2)));

    ASSERT_EQ(order.size(), 3u);
    EXPECT_EQ(order[0], WorkloadTier::L0_OLTP);
    EXPECT_EQ(order[1], WorkloadTier::L1_INTERACTIVE);
    EXPECT_EQ(order[2], WorkloadTier::L2_OLAP);

    seq_sched.Stop();
  }

  // Part B: Verify `active_compute <= compute_cores` across concurrent L0_OLTP
  // tasks on a 2-core scheduler.
  std::atomic<uint32_t> running_now{0};
  std::atomic<uint32_t> max_concurrent{0};
  constexpr uint32_t kTasks = 24;
  TestLatch done(kTasks);

  for (uint32_t i = 0; i < kTasks; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                const uint32_t cur = running_now.fetch_add(
                                                         1, std::memory_order_acq_rel) +
                                                     1;
                                uint32_t prev =
                                    max_concurrent.load(std::memory_order_relaxed);
                                while (cur > prev &&
                                       !max_concurrent.compare_exchange_weak(
                                           prev, cur, std::memory_order_relaxed)) {
                                }
                                std::this_thread::sleep_for(
                                    std::chrono::milliseconds(3));
                                running_now.fetch_sub(1,
                                                      std::memory_order_acq_rel);
                                done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }

  ASSERT_TRUE(done.WaitFor(std::chrono::seconds(5)));
  EXPECT_LE(max_concurrent.load(), 2u);
  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().active_compute_threads == 0u; }));
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 2. OLAP Max Cores Cap & Per-Fair-Key DRR Fairness
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, OlapMaxCoresAndDrrFairness) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 16;
  cfg.olap_max_cores = 2;
  cfg.interactive_max_cores = 3;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  // RecommendedParallelWorkers caps at olap_max_cores across all tiers.
  EXPECT_EQ(sched.RecommendedParallelWorkers(WorkloadTier::L0_OLTP, 8), 2u);
  EXPECT_EQ(sched.RecommendedParallelWorkers(WorkloadTier::L2_OLAP, 8), 2u);
  EXPECT_EQ(sched.RecommendedParallelWorkers(WorkloadTier::L2_OLAP, 1), 1u);

  // Verify `active_l2 <= olap_max_cores` (2) even though `compute_cores == 4`.
  std::atomic<uint32_t> l2_running{0};
  std::atomic<uint32_t> l2_max_concurrent{0};
  constexpr uint32_t kL2Tasks = 16;
  TestLatch l2_done(kL2Tasks);

  for (uint32_t i = 0; i < kL2Tasks; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() {
                                const uint32_t cur = l2_running.fetch_add(
                                                         1, std::memory_order_acq_rel) +
                                                     1;
                                uint32_t prev = l2_max_concurrent.load(
                                    std::memory_order_relaxed);
                                while (cur > prev &&
                                       !l2_max_concurrent.compare_exchange_weak(
                                           prev, cur, std::memory_order_relaxed)) {
                                }
                                std::this_thread::sleep_for(
                                    std::chrono::milliseconds(4));
                                l2_running.fetch_sub(1,
                                                     std::memory_order_acq_rel);
                                l2_done.CountDown();
                              },
                              /*fair_key=*/(i % 2) + 1),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(l2_done.WaitFor(std::chrono::seconds(5)));
  EXPECT_LE(l2_max_concurrent.load(), 2u);

  // Verify strict DRR round-robin interleaving across 2 fair_keys on 1 OLAP core.
  CooperativeSchedulerConfig drr_cfg;
  drr_cfg.compute_cores = 2;
  drr_cfg.max_threads = 8;
  drr_cfg.olap_max_cores = 1;
  drr_cfg.lazy_start = false;
  CooperativeScheduler drr_sched(drr_cfg);

  TestLatch gate_started(1);
  TestGate gate_open;
  ASSERT_EQ(drr_sched.TrySubmit(WorkloadTier::L2_OLAP,
                                [&]() {
                                  gate_started.CountDown();
                                  gate_open.Wait();
                                },
                                /*fair_key=*/999),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(gate_started.WaitFor(std::chrono::seconds(2)));

  std::mutex seq_mu;
  std::vector<uint64_t> key_sequence;
  TestLatch drr_done(8);
  const uint64_t key_a = drr_sched.NextFairKey();
  const uint64_t key_b = drr_sched.NextFairKey();

  // Submit 4 tasks for key_a first, then 4 tasks for key_b.
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(drr_sched.TrySubmit(WorkloadTier::L2_OLAP,
                                  [&, key_a]() {
                                    {
                                      std::lock_guard<std::mutex> lk(seq_mu);
                                      key_sequence.push_back(key_a);
                                    }
                                    drr_done.CountDown();
                                  },
                                  key_a),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(drr_sched.TrySubmit(WorkloadTier::L2_OLAP,
                                  [&, key_b]() {
                                    {
                                      std::lock_guard<std::mutex> lk(seq_mu);
                                      key_sequence.push_back(key_b);
                                    }
                                    drr_done.CountDown();
                                  },
                                  key_b),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }

  gate_open.Open();
  ASSERT_TRUE(drr_done.WaitFor(std::chrono::seconds(5)));

  ASSERT_EQ(key_sequence.size(), 8u);
  // Strict alternation: A, B, A, B, A, B, A, B (zero FIFO head-of-line blocking).
  for (size_t i = 0; i < key_sequence.size(); ++i) {
    EXPECT_EQ(key_sequence[i], (i % 2 == 0) ? key_a : key_b);
  }

  drr_sched.Stop();
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 3. Cooperative Yield Preempts L2_OLAP for Waiting L0_OLTP
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, CooperativeYieldPreemptsL2ForWaitingL0) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 1;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 1;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);
  SessionActivity activity(101, 0xBEEFu);
  activity.BeginStatementExecution(0);
  activity.SetWorkloadTier(WorkloadTierName(WorkloadTier::L2_OLAP));

  TestLatch l2_started(1);
  TestLatch l0_started(1);
  TestGate l0_release;
  TestLatch l2_finished(1);
  std::atomic<bool> l2_saw_should_yield{false};
  std::atomic<bool> l0_completed_before_l2_resumed{false};
  std::atomic<bool> l0_done_flag{false};

  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              l2_started.CountDown();
                              // Spin briefly until L0 arrives and ShouldYieldFast flips true.
                              const auto deadline =
                                  std::chrono::steady_clock::now() +
                                  std::chrono::seconds(2);
                              while (std::chrono::steady_clock::now() <
                                     deadline) {
                                if (sched.ShouldYieldFast(
                                        WorkloadTier::L2_OLAP)) {
                                  l2_saw_should_yield.store(
                                      true, std::memory_order_release);
                                  sched.YieldIfHigherPriorityWaiting(
                                      WorkloadTier::L2_OLAP, &activity);
                                  break;
                                }
                                std::this_thread::yield();
                              }
                              l0_completed_before_l2_resumed.store(
                                  l0_done_flag.load(std::memory_order_acquire),
                                  std::memory_order_release);
                              l2_finished.CountDown();
                            },
                            /*fair_key=*/1),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(l2_started.WaitFor(std::chrono::seconds(2)));

  // Submit an L0_OLTP task while L2_OLAP occupies the sole compute core.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              l0_started.CountDown();
                              l0_release.Wait();
                              l0_done_flag.store(true,
                                                 std::memory_order_release);
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  // L2_OLAP must yield so L0_OLTP starts immediately!
  ASSERT_TRUE(l0_started.WaitFor(std::chrono::seconds(2)));

  // While L0_OLTP holds the compute core, L2_OLAP is parked on resume_cv_ and
  // MUST expose wait event `("CPU", "OlapThrottle")` on `SessionActivity`.
  ASSERT_TRUE(WaitUntil([&]() {
    auto snap = activity.Snapshot();
    return snap.wait_event_type.has_value() && snap.wait_event.has_value() &&
           *snap.wait_event_type == "CPU" && *snap.wait_event == "OlapThrottle";
  }));

  // Let L0_OLTP finish; L2_OLAP must resume seamlessly and clear wait event.
  l0_release.Open();
  ASSERT_TRUE(l2_finished.WaitFor(std::chrono::seconds(2)));

  EXPECT_TRUE(l2_saw_should_yield.load());
  EXPECT_TRUE(l0_completed_before_l2_resumed.load());

  auto final_snap = activity.Snapshot();
  EXPECT_FALSE(final_snap.wait_event_type.has_value());
  EXPECT_FALSE(final_snap.wait_event.has_value());

  const auto stats = sched.GetStats();
  EXPECT_GE(stats.cooperative_yields, 1u);

  activity.EndStatementExecution();
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 4. OnExitBlocking Is Strictly Non-Blocking & Post-Wait Yield Enforces Cap
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     OnExitBlockingIsNonBlockingAndPostWaitYieldEnforcesCap) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 1;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 1;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  // External wait mutex simulating `LockManager` / `SsiManager` / `SessionActivity`
  // where `ScopedBlockingWait` is constructed AND destroyed while holding `ext_mu`.
  std::mutex ext_mu;
  std::condition_variable ext_cv;
  bool ext_ready = false;

  TestLatch l2_blocked(1);
  TestLatch l0_acquired_ext_mu(1);
  TestLatch l2_dropped_ext_mu(1);
  TestLatch l2_finished(1);
  TestGate l0_release_core;
  std::atomic<bool> l0_done_flag{false};
  std::atomic<bool> l2_resumed_after_l0{false};

  // L2_OLAP acquires `ext_mu` and blocks inside `ScopedBlockingWait`.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              {
                                std::unique_lock<std::mutex> lk(ext_mu);
                                l2_blocked.CountDown();
                                {
                                  ScopedBlockingWait blocking_wait;
                                  ext_cv.wait(lk, [&]() { return ext_ready; });
                                  // `~ScopedBlockingWait()` -> `OnExitBlocking`
                                  // runs RIGHT HERE while `ext_mu` is STILL HELD!
                                  // It MUST NOT park on `resume_cv_` or we
                                  // would AB-BA deadlock with the L0 task
                                  // trying to lock `ext_mu`!
                                }
                              }
                              l2_dropped_ext_mu.CountDown();

                              // Now outside `ext_mu`: because `active_compute >
                              // compute_cores` (brief overcommit) or L0 is
                              // active, post-wait yield parks cleanly until L0
                              // finishes.
                              if (sched.ShouldYieldFast(
                                      WorkloadTier::L2_OLAP)) {
                                sched.YieldIfHigherPriorityWaiting(
                                    WorkloadTier::L2_OLAP);
                              }
                              l2_resumed_after_l0.store(
                                  l0_done_flag.load(std::memory_order_acquire),
                                  std::memory_order_release);
                              l2_finished.CountDown();
                            },
                            /*fair_key=*/1),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(l2_blocked.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().blocked_threads == 1u; }));

  // Submit an L0_OLTP task that wakes L2 (while holding the sole compute core)
  // AND THEN tries to acquire `ext_mu`! If `OnExitBlocking` had blocked on
  // `resume_cv_` waiting for L0 to finish, L0 would deadlock waiting for `ext_mu`!
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              {
                                std::lock_guard<std::mutex> lk(ext_mu);
                                ext_ready = true;
                              }
                              ext_cv.notify_one();

                              // Wait for L2 to exit `ScopedBlockingWait` and
                              // drop `ext_mu`, proving zero AB-BA deadlock!
                              ASSERT_TRUE(l2_dropped_ext_mu.WaitFor(
                                  std::chrono::seconds(2)));
                              {
                                std::lock_guard<std::mutex> lk(ext_mu);
                                l0_acquired_ext_mu.CountDown();
                              }

                              l0_release_core.Wait();
                              l0_done_flag.store(true,
                                                 std::memory_order_release);
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(l0_acquired_ext_mu.WaitFor(std::chrono::seconds(2)));

  // While L0 holds the sole compute core, L2 must have yielded cleanly after
  // dropping `ext_mu`.
  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().cooperative_yields >= 1u; }));

  l0_release_core.Open();
  ASSERT_TRUE(l2_finished.WaitFor(std::chrono::seconds(2)));
  EXPECT_TRUE(l2_resumed_after_l0.load());

  sched.Stop();
}

// -----------------------------------------------------------------------------
// 5. Mid-Flight Demotion Enforces `olap_max_cores` Without L0 Waiters
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     MidFlightDemotionEnforcesOlapMaxCoresWithoutL0Waiters) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 16;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 3;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  TestLatch all_started(3);
  TestLatch all_demoted(3);
  TestGate proceed_to_yield;
  TestLatch all_finished(3);

  std::atomic<uint32_t> active_after_yield{0};
  std::atomic<uint32_t> max_active_after_yield{0};

  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(
        sched.TrySubmit(WorkloadTier::L0_OLTP,
                        [&]() {
                          all_started.CountDown();
                          // Demote mid-flight directly from L0_OLTP -> L2_OLAP
                          // with zero L0 tasks queued (`l0_waiting_count == 0`).
                          sched.OnThreadTierDemoted(WorkloadTier::L0_OLTP,
                                                    WorkloadTier::L2_OLAP);
                          all_demoted.CountDown();
                          proceed_to_yield.Wait();

                          // Excess workers MUST observe `ShouldYieldFast == true`
                          // and park until `active_l2 <= 1`.
                          if (sched.ShouldYieldFast(WorkloadTier::L2_OLAP)) {
                            sched.YieldIfHigherPriorityWaiting(
                                WorkloadTier::L2_OLAP);
                          }

                          const uint32_t cur =
                              active_after_yield.fetch_add(
                                  1, std::memory_order_acq_rel) +
                              1;
                          uint32_t prev = max_active_after_yield.load(
                              std::memory_order_relaxed);
                          while (cur > prev &&
                                 !max_active_after_yield.compare_exchange_weak(
                                     prev, cur, std::memory_order_relaxed)) {
                          }
                          std::this_thread::sleep_for(
                              std::chrono::milliseconds(15));
                          active_after_yield.fetch_sub(
                              1, std::memory_order_acq_rel);
                          all_finished.CountDown();
                        }),
        CooperativeScheduler::SubmitStatus::ACCEPTED);
  }

  ASSERT_TRUE(all_started.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(all_demoted.WaitFor(std::chrono::seconds(2)));

  // All 3 workers demoted to L2_OLAP while `l0_waiting_count == 0`.
  EXPECT_EQ(sched.GetStats().active_l2_threads, 3u);
  EXPECT_TRUE(sched.ShouldYieldFast(WorkloadTier::L2_OLAP));

  proceed_to_yield.Open();
  ASSERT_TRUE(all_finished.WaitFor(std::chrono::seconds(5)));

  // Only 1 L2_OLAP worker at a time could proceed past the yield checkpoint!
  EXPECT_EQ(max_active_after_yield.load(), 1u);
  EXPECT_GE(sched.GetStats().cooperative_yields, 2u);
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().active_l2_threads == 0u; }));

  sched.Stop();
}

// -----------------------------------------------------------------------------
// 6. L0_TXN_CONTROL Elastic Compensation Under Full Saturation
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     L0TxnControlElasticCompensationUnderOlapSaturation) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 2;  // Tight ceiling: ALL general threads will be blocked!
  cfg.olap_max_cores = 2;
  cfg.interactive_max_cores = 2;
  cfg.l0_control_reserved_threads = 2;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  TestLatch general_blocked(2);
  TestGate release_general;
  TestLatch general_done(2);

  // Saturate ALL `max_threads = 2` general threads in `ScopedBlockingWait`.
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() {
                                general_blocked.CountDown();
                                release_general.WaitBlocking();
                                general_done.CountDown();
                              },
                              static_cast<uint64_t>(i + 1)),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(general_blocked.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().blocked_threads == 2u; }));

  // Now submit 2 `L0_TXN_CONTROL` tasks that ALSO block in `ScopedBlockingWait`
  // (occupying all `l0_control_reserved_threads = 2` baseline control slots).
  TestLatch ctrl_blocked(2);
  TestGate release_ctrl;
  TestLatch ctrl_done(2);
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                              [&]() {
                                ctrl_blocked.CountDown();
                                release_ctrl.WaitBlocking();
                                ctrl_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(ctrl_blocked.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().blocked_threads == 4u; }));

  // Submit a 3rd `L0_TXN_CONTROL` task: control lane MUST elastically
  // compensate past `l0_control_reserved_threads = 2` (up to `2 * 4 = 8`) and
  // execute immediately to release all blocked threads (zero deadlock!).
  TestLatch rescue_done(1);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                            [&]() {
                              release_ctrl.Open();
                              release_general.Open();
                              rescue_done.CountDown();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(rescue_done.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(general_done.WaitFor(std::chrono::seconds(2)));

  sched.Stop();
}

// -----------------------------------------------------------------------------
// 7. Nested RunParallel Falls Back Inline & Stop() Wakes Yielded Workers
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     NestedRunParallelFallsBackInlineAndStopWakesYieldedWorkers) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 2;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  // Outer RunParallel runs across workers; nested RunParallel inside worker
  // sees `InParallelWorker() == true` and runs inline (`wid == 0`) with zero
  // deadlock.
  std::atomic<uint32_t> outer_ran{0};
  std::atomic<uint32_t> inner_inline_ran{0};
  std::atomic<bool> saw_in_parallel{false};

  Status st = sched.RunParallel(
      2, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
      [&](uint32_t /*wid*/) -> Status {
        outer_ran.fetch_add(1, std::memory_order_relaxed);
        if (CooperativeScheduler::InParallelWorker()) {
          saw_in_parallel.store(true, std::memory_order_relaxed);
        }
        return sched.RunParallel(
            4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
            [&](uint32_t inner_wid) -> Status {
              EXPECT_EQ(inner_wid, 0u);
              inner_inline_ran.fetch_add(1, std::memory_order_relaxed);
              return Status::Ok();
            });
      });

  EXPECT_TRUE(st.ok());
  EXPECT_EQ(outer_ran.load(), 2u);
  EXPECT_EQ(inner_inline_ran.load(), 2u);
  EXPECT_TRUE(saw_in_parallel.load());
  EXPECT_FALSE(CooperativeScheduler::InParallelWorker());

  // Now park an L2_OLAP worker in `YieldIfHigherPriorityWaiting` under L0
  // pressure, then call `Stop()` — `Stop()` MUST wake the yielded worker and
  // join every thread cleanly.
  CooperativeSchedulerConfig stop_cfg;
  stop_cfg.compute_cores = 1;
  stop_cfg.max_threads = 4;
  stop_cfg.olap_max_cores = 1;
  stop_cfg.lazy_start = false;

  CooperativeScheduler stop_sched(stop_cfg);

  TestLatch l2_ready(1);
  TestLatch l0_running(1);
  TestGate l0_release;
  std::atomic<bool> l2_exited_yield{false};

  ASSERT_EQ(stop_sched.TrySubmit(WorkloadTier::L2_OLAP,
                                 [&]() {
                                   l2_ready.CountDown();
                                   while (!stop_sched.ShouldYieldFast(
                                              WorkloadTier::L2_OLAP) &&
                                          !stop_sched.IsStopping()) {
                                     std::this_thread::yield();
                                   }
                                   stop_sched.YieldIfHigherPriorityWaiting(
                                       WorkloadTier::L2_OLAP);
                                   l2_exited_yield.store(
                                       true, std::memory_order_release);
                                 }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l2_ready.WaitFor(std::chrono::seconds(2)));

  ASSERT_EQ(stop_sched.TrySubmit(WorkloadTier::L0_OLTP,
                                 [&]() {
                                   l0_running.CountDown();
                                   l0_release.Wait();
                                 }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l0_running.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(WaitUntil(
      [&]() { return stop_sched.GetStats().cooperative_yields >= 1u; }));

  // Release L0 slightly after Stop() starts so Stop() must wake the yielded L2
  // worker directly while stopping.
  std::thread releaser([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    l0_release.Open();
  });

  stop_sched.Stop();
  releaser.join();

  EXPECT_TRUE(stop_sched.IsStopping());
  EXPECT_TRUE(l2_exited_yield.load());
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 8. Yielded L2 Worker Wakes Promptly on Cancel (< 50ms)
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, YieldedL2WorkerWakesPromptlyOnCancel) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 1;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  std::atomic<bool> cancel_flag{false};
  TestLatch l2_started(1);
  TestLatch l0_running(1);
  TestGate l0_release;
  TestLatch l2_woke(1);

  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              l2_started.CountDown();
                              while (!sched.ShouldYieldFast(
                                         WorkloadTier::L2_OLAP) &&
                                     !cancel_flag.load(
                                         std::memory_order_acquire)) {
                                std::this_thread::yield();
                              }
                              sched.YieldIfHigherPriorityWaiting(
                                  WorkloadTier::L2_OLAP, nullptr, &cancel_flag);
                              l2_woke.CountDown();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l2_started.WaitFor(std::chrono::seconds(2)));

  // Continuous L0_OLTP pressure keeping the sole compute core occupied.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              l0_running.CountDown();
                              l0_release.Wait();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l0_running.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().cooperative_yields >= 1u; }));

  // Flip `cancel_flag = true` while L0 is STILL occupying the core!
  const auto cancel_start = std::chrono::steady_clock::now();
  cancel_flag.store(true, std::memory_order_release);

  ASSERT_TRUE(l2_woke.WaitFor(std::chrono::milliseconds(50)));
  const auto wake_latency =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - cancel_start);
  EXPECT_LT(wake_latency.count(), 50);

  l0_release.Open();
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 9. Queue Backpressure, Bypass & ReconfigureLimits
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, QueueBackpressureBypassAndReconfigureLimits) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 1;
  cfg.max_threads = 4;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 1;
  cfg.l0_control_reserved_threads = 1;
  cfg.max_queued_tasks = 2;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  TestLatch blocker_started(1);
  TestGate blocker_release;
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              blocker_started.CountDown();
                              blocker_release.Wait();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(blocker_started.WaitFor(std::chrono::seconds(2)));

  // Fill the queue up to `max_queued_tasks = 2`.
  TestLatch queued_done(3);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() { queued_done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() { queued_done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  // 3rd regular submission MUST be rejected with QUEUE_FULL.
  EXPECT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP, []() {}),
            CooperativeScheduler::SubmitStatus::QUEUE_FULL);
  EXPECT_GE(sched.GetStats().rejected_submissions, 1u);

  // `bypass_queue_cap = true` MUST still be ACCEPTED.
  EXPECT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() { queued_done.CountDown(); }, 0,
                            /*bypass_queue_cap=*/true),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  // `L0_TXN_CONTROL` ALWAYS bypasses the queue cap and runs on control lane.
  TestLatch ctrl_done(1);
  EXPECT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                            [&]() { ctrl_done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(2)));

  blocker_release.Open();
  ASSERT_TRUE(queued_done.WaitFor(std::chrono::seconds(2)));

  // ReconfigureLimits safely updates compute_cores & olap_max_cores live.
  CooperativeSchedulerConfig new_cfg;
  new_cfg.compute_cores = 4;
  new_cfg.max_threads = 12;
  new_cfg.olap_max_cores = 3;
  new_cfg.interactive_max_cores = 4;
  new_cfg.max_queued_tasks = 64;
  sched.ReconfigureLimits(new_cfg);

  const auto updated = sched.GetStats();
  EXPECT_EQ(updated.compute_cores, 4u);
  EXPECT_EQ(updated.olap_max_cores, 3u);
  EXPECT_EQ(updated.interactive_max_cores, 4u);
  EXPECT_EQ(updated.max_threads, 12u);
  EXPECT_EQ(sched.RecommendedParallelWorkers(WorkloadTier::L2_OLAP, 8), 3u);

  // Verify 4 tasks can run concurrently after raising compute_cores to 4.
  TestLatch four_started(4);
  TestGate four_release;
  TestLatch four_done(4);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                four_started.CountDown();
                                four_release.Wait();
                                four_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(four_started.WaitFor(std::chrono::seconds(2)));
  four_release.Open();
  ASSERT_TRUE(four_done.WaitFor(std::chrono::seconds(2)));

  sched.Stop();
  EXPECT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP, []() {}),
            CooperativeScheduler::SubmitStatus::STOPPING);
}

// -----------------------------------------------------------------------------
// 10. Lazy Start, Zero-Wait Reaping & Exception Safety
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, LazyStartZeroWaitReapingAndExceptionSafety) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.idle_shrink_timeout_ms = 30;
  cfg.lazy_start = true;

  CooperativeScheduler sched(cfg);

  // Lazy start spawns 0 OS threads before first submit.
  EXPECT_EQ(sched.GetStats().live_os_threads, 0u);

  // First submit lazily starts permanent core threads.
  TestLatch first_done(1);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() { first_done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(first_done.WaitFor(std::chrono::seconds(2)));
  EXPECT_EQ(sched.GetStats().live_os_threads, 2u);

  // Force 2 elastic compensation threads by blocking both core threads.
  TestLatch core_blocked(2);
  TestGate release_cores;
  TestLatch elastic_done(2);
  TestLatch core_done(2);

  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                core_blocked.CountDown();
                                release_cores.WaitBlocking();
                                core_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(core_blocked.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().blocked_threads == 2u; }));

  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() { elastic_done.CountDown(); }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(elastic_done.WaitFor(std::chrono::seconds(2)));
  EXPECT_GE(sched.GetStats().peak_os_threads, 3u);

  release_cores.Open();
  ASSERT_TRUE(core_done.WaitFor(std::chrono::seconds(2)));

  // Wait for elastic threads to retire past `idle_shrink_timeout_ms = 30ms`.
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().live_os_threads == 2u; }));
  EXPECT_GE(sched.GetStats().idle_retirements, 1u);

  // Submit a throwing task to verify worker-side reaping and zero leaked tokens.
  TestLatch throw_ran(1);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              throw_ran.CountDown();
                              throw std::runtime_error("simulated task error");
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(throw_ran.WaitFor(std::chrono::seconds(2)));

  // Subsequent task must run cleanly with zero leaked compute/L2 tokens.
  TestLatch post_throw(1);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() { post_throw.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(post_throw.WaitFor(std::chrono::seconds(2)));

  ASSERT_TRUE(WaitUntil([&]() {
    const auto s = sched.GetStats();
    return s.active_compute_threads == 0u && s.active_l2_threads == 0u;
  }));

  sched.Stop();
}

// -----------------------------------------------------------------------------
// 11. QueryExecutionBudget Demotion, Memory Reparenting & SessionActivity State
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     QueryExecutionBudgetDemotionReparentsMemoryAndSetsActivityTier) {
  // Part A: Off-pool execution demotes cleanly, reparents QueryMemoryPool from
  // OLTP_SHIELDED to STANDARD, updates SessionActivity::workload_tier, and
  // leaves scheduler active counters untouched.
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.lazy_start = true;
  CooperativeScheduler sched(cfg);

  RootMemoryPool root_pool(/*max_query_memory_bytes=*/64ULL << 20,
                           /*oltp_shield_bytes=*/8ULL << 20);
  auto qpool =
      std::make_shared<QueryMemoryPool>(&root_pool, MemoryClass::OLTP_SHIELDED);
  OperatorMemoryPool op_pool(qpool, /*work_mem_bytes=*/4ULL << 20,
                             /*is_spillable=*/true);
  ASSERT_TRUE(op_pool.TryReserve(1ULL << 20));
  EXPECT_EQ(root_pool.OltpShieldedBytes(), 1ULL << 20);
  EXPECT_EQ(root_pool.OlapSpillableBytes(), 0u);

  SessionActivity activity(202, 0xCAFEu);
  activity.BeginStatementExecution(0);
  activity.OnTransactionStart(/*backend_xid=*/55, /*backend_xmin=*/12345);
  {
    auto snap = activity.Snapshot();
    ASSERT_TRUE(snap.backend_xid.has_value());
    EXPECT_EQ(*snap.backend_xid, 55);
    ASSERT_TRUE(snap.backend_xmin.has_value());
    EXPECT_EQ(*snap.backend_xmin, 12345);
  }

  // Verify nested ScopedWaitEvent save/restore.
  {
    ScopedWaitEvent outer(&activity, "Lock", "relation");
    auto s1 = activity.Snapshot();
    ASSERT_TRUE(s1.wait_event_type.has_value());
    EXPECT_EQ(*s1.wait_event_type, "Lock");
    EXPECT_EQ(*s1.wait_event, "relation");
    {
      ScopedWaitEvent inner(&activity, "CPU", "OlapThrottle");
      auto s2 = activity.Snapshot();
      ASSERT_TRUE(s2.wait_event_type.has_value());
      EXPECT_EQ(*s2.wait_event_type, "CPU");
      EXPECT_EQ(*s2.wait_event, "OlapThrottle");
    }
    auto s3 = activity.Snapshot();
    ASSERT_TRUE(s3.wait_event_type.has_value());
    EXPECT_EQ(*s3.wait_event_type, "Lock");
    EXPECT_EQ(*s3.wait_event, "relation");
  }
  EXPECT_FALSE(activity.Snapshot().wait_event_type.has_value());

  QueryExecutionBudget budget(&sched, qpool, &activity, WorkloadTier::L0_OLTP);
  EXPECT_EQ(budget.tier(), WorkloadTier::L0_OLTP);
  EXPECT_FALSE(budget.IsDemoted());
  ASSERT_TRUE(activity.Snapshot().workload_tier.has_value());
  EXPECT_EQ(*activity.Snapshot().workload_tier, "L0_OLTP");

  int64_t last_clock_ns = NowSteadyNs();
  uint32_t chunk_counter = 0;

  // Below 4096 rows -> stays L0_OLTP.
  budget.OnBatchCheckpoint(/*rows_delta=*/100, /*spilled_now=*/false,
                           &last_clock_ns, &chunk_counter);
  EXPECT_EQ(budget.tier(), WorkloadTier::L0_OLTP);
  EXPECT_EQ(root_pool.OltpShieldedBytes(), 1ULL << 20);

  // Crossing 4096 rows triggers L0_OLTP -> L1_INTERACTIVE + ReparentToOlap()
  // + SessionActivity::workload_tier == "L1_INTERACTIVE".
  budget.OnBatchCheckpoint(/*rows_delta=*/4000, /*spilled_now=*/false,
                           &last_clock_ns, &chunk_counter);
  EXPECT_EQ(budget.tier(), WorkloadTier::L1_INTERACTIVE);
  EXPECT_TRUE(budget.IsDemoted());
  EXPECT_EQ(qpool->mem_class(), MemoryClass::STANDARD);
  EXPECT_EQ(root_pool.OltpShieldedBytes(), 0u);
  EXPECT_EQ(root_pool.OlapSpillableBytes(), 1ULL << 20);
  ASSERT_TRUE(activity.Snapshot().workload_tier.has_value());
  EXPECT_EQ(*activity.Snapshot().workload_tier, "L1_INTERACTIVE");

  // Off-pool execution MUST NOT touch scheduler active counters or spawn threads.
  EXPECT_EQ(sched.GetStats().live_os_threads, 0u);
  EXPECT_EQ(sched.GetStats().active_compute_threads, 0u);
  EXPECT_EQ(sched.GetStats().active_l1_threads, 0u);
  EXPECT_EQ(sched.GetStats().demotions_l0_to_l1, 1u);

  // `QueryMemoryPool::MarkSpilled()` triggers L1_INTERACTIVE -> L2_OLAP on the
  // next checkpoint!
  EXPECT_FALSE(qpool->HasSpilled());
  qpool->MarkSpilled();
  EXPECT_TRUE(qpool->HasSpilled());
  budget.OnBatchCheckpoint(/*rows_delta=*/1, /*spilled_now=*/false,
                           &last_clock_ns, &chunk_counter);
  EXPECT_EQ(budget.tier(), WorkloadTier::L2_OLAP);
  ASSERT_TRUE(activity.Snapshot().workload_tier.has_value());
  EXPECT_EQ(*activity.Snapshot().workload_tier, "L2_OLAP");
  EXPECT_EQ(sched.GetStats().demotions_l1_to_l2, 1u);

  // Part B: Verify 5ms CPU threshold triggers L0 -> L1 and 65536 rows triggers
  // L1 -> L2 independently.
  SessionActivity activity2(203, 0xDEADu);
  activity2.BeginStatementExecution(0);
  auto qpool2 =
      std::make_shared<QueryMemoryPool>(&root_pool, MemoryClass::OLTP_SHIELDED);
  QueryExecutionBudget cpu_budget(&sched, qpool2, &activity2,
                                  WorkloadTier::L0_OLTP);
  int64_t cpu_last_ns = NowSteadyNs() - 6'000'000LL;  // 6ms ago
  uint32_t cpu_chunks = WorkloadDemotionThresholds::kPollChunkStride - 1u;
  cpu_budget.OnBatchCheckpoint(/*rows_delta=*/1, /*spilled_now=*/false,
                               &cpu_last_ns, &cpu_chunks);
  EXPECT_EQ(cpu_budget.tier(), WorkloadTier::L1_INTERACTIVE);
  EXPECT_EQ(qpool2->mem_class(), MemoryClass::STANDARD);

  cpu_budget.OnBatchCheckpoint(/*rows_delta=*/65'536, /*spilled_now=*/false,
                               &cpu_last_ns, &cpu_chunks);
  EXPECT_EQ(cpu_budget.tier(), WorkloadTier::L2_OLAP);

  // EndStatementExecution clears workload_tier and wait events; OnTransactionEnd
  // clears xact_start, backend_xid, and backend_xmin.
  activity.EndStatementExecution();
  activity.OnTransactionEnd();
  auto idle_snap = activity.Snapshot();
  EXPECT_FALSE(idle_snap.workload_tier.has_value());
  EXPECT_FALSE(idle_snap.wait_event_type.has_value());
  EXPECT_FALSE(idle_snap.wait_event.has_value());
  EXPECT_FALSE(idle_snap.xact_start_pg_usecs.has_value());
  EXPECT_FALSE(idle_snap.backend_xid.has_value());
  EXPECT_FALSE(idle_snap.backend_xmin.has_value());

  activity2.EndStatementExecution();
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 12. RunParallel Never Deadlocks Under Tight `max_threads` Ceilings
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, RunParallelNeverDeadlocksUnderTightMaxThreads) {
  // Sub-case A: `compute_cores = 1, max_threads = 1` on-pool `RunParallel`.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 1;
    cfg.max_threads = 1;
    cfg.olap_max_cores = 1;
    cfg.interactive_max_cores = 1;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);
    TestLatch done(1);
    std::atomic<uint32_t> mask{0};
    Status result = Status::Ok();

    ASSERT_EQ(sched.TrySubmit(
                  WorkloadTier::L2_OLAP,
                  [&]() {
                    result = sched.RunParallel(
                        4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
                        [&](uint32_t wid) -> Status {
                          mask.fetch_or(1u << wid, std::memory_order_acq_rel);
                          return Status::Ok();
                        });
                    done.CountDown();
                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    ASSERT_TRUE(done.WaitFor(std::chrono::seconds(2)));
    EXPECT_TRUE(result.ok());
    EXPECT_EQ(mask.load(), 0xFu);
    sched.Stop();
  }

  // Sub-case B: `compute_cores = 2, max_threads = 2` with 1 thread blocked in
  // `ScopedBlockingWait` while the sole remaining thread runs `RunParallel`.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 2;
    cfg.max_threads = 2;
    cfg.olap_max_cores = 2;
    cfg.interactive_max_cores = 2;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);
    TestLatch blocker_ready(1);
    TestGate blocker_release;
    TestLatch blocker_done(1);
    TestLatch parallel_done(1);
    std::atomic<uint32_t> mask{0};
    Status result = Status::Ok();

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                blocker_ready.CountDown();
                                blocker_release.WaitBlocking();
                                blocker_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(blocker_ready.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(
        WaitUntil([&]() { return sched.GetStats().blocked_threads == 1u; }));

    ASSERT_EQ(sched.TrySubmit(
                  WorkloadTier::L2_OLAP,
                  [&]() {
                    result = sched.RunParallel(
                        4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
                        [&](uint32_t wid) -> Status {
                          mask.fetch_or(1u << wid, std::memory_order_acq_rel);
                          return Status::Ok();
                        });
                    blocker_release.Open();
                    parallel_done.CountDown();
                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    ASSERT_TRUE(parallel_done.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(blocker_done.WaitFor(std::chrono::seconds(2)));
    EXPECT_TRUE(result.ok());
    EXPECT_EQ(mask.load(), 0xFu);
    sched.Stop();
  }

  // Sub-case C: `compute_cores = 2, max_threads = 2` with TWO concurrent
  // `RunParallel` callers occupying both threads simultaneously.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 2;
    cfg.max_threads = 2;
    cfg.olap_max_cores = 2;
    cfg.interactive_max_cores = 2;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);
    TestLatch both_entered(2);
    TestGate start_parallel;
    TestLatch both_done(2);
    std::atomic<uint32_t> mask_a{0};
    std::atomic<uint32_t> mask_b{0};

    auto submit_caller = [&](std::atomic<uint32_t>* mask_out) {
      ASSERT_EQ(
          sched.TrySubmit(WorkloadTier::L2_OLAP,
                          [&, mask_out]() {
                            both_entered.CountDown();
                            start_parallel.Wait();
                            Status st = sched.RunParallel(
                                4, WorkloadTier::L2_OLAP,
                                []() { return Status::Ok(); },
                                [mask_out](uint32_t wid) -> Status {
                                  mask_out->fetch_or(1u << wid,
                                                     std::memory_order_acq_rel);
                                  return Status::Ok();
                                });
                            EXPECT_TRUE(st.ok());
                            both_done.CountDown();
                          }),
          CooperativeScheduler::SubmitStatus::ACCEPTED);
    };

    submit_caller(&mask_a);
    submit_caller(&mask_b);

    ASSERT_TRUE(both_entered.WaitFor(std::chrono::seconds(2)));
    start_parallel.Open();
    ASSERT_TRUE(both_done.WaitFor(std::chrono::seconds(2)));
    EXPECT_EQ(mask_a.load(), 0xFu);
    EXPECT_EQ(mask_b.load(), 0xFu);
    sched.Stop();
  }
}

// -----------------------------------------------------------------------------
// 13. HandleEnterBlocking Wakes Yielded Worker to Prevent Stranding
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     HandleEnterBlockingWakesYieldedWorkerToPreventStranding) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 2;  // Tight ceiling: zero elastic spawn headroom.
  cfg.olap_max_cores = 2;
  cfg.interactive_max_cores = 2;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  TestLatch both_running(2);
  TestGate allow_g1_yield;
  TestGate g2_wait_for_g1;
  TestLatch g1_done(1);
  TestLatch g2_done(1);
  TestLatch queued_l0_done(1);

  // Worker G1 (L2_OLAP): yields with unbounded `resume_cv_.wait` (null
  // activity and null cancel_flag) while G2 is still running, then opens
  // `g2_wait_for_g1` once woken.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              both_running.CountDown();
                              allow_g1_yield.Wait();
                              sched.YieldIfHigherPriorityWaiting(
                                  WorkloadTier::L2_OLAP);
                              g2_wait_for_g1.Open();
                              g1_done.CountDown();
                            },
                            /*fair_key=*/1),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  // Worker G2 (L0_OLTP): waits until G1 has actually parked on `resume_cv_`,
  // then enters `ScopedBlockingWait` on `g2_wait_for_g1`. `HandleEnterBlocking`
  // MUST wake G1 to prevent permanent stranding when `!l0_oltp_queue_.empty()`.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              both_running.CountDown();
                              ASSERT_TRUE(WaitUntil([&]() {
                                return sched.GetStats().cooperative_yields >=
                                       1u;
                              }));
                              g2_wait_for_g1.WaitBlocking();
                              g2_done.CountDown();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(both_running.WaitFor(std::chrono::seconds(2)));

  // Enqueue an L0_OLTP task while both threads are busy so `!l0_oltp_queue_.empty()`.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() { queued_l0_done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  // Let G1 yield while G2 is running (`general_running_` drops 2 -> 1); then
  // G2 enters `ScopedBlockingWait` (`general_running_` drops 1 -> 0).
  allow_g1_yield.Open();

  ASSERT_TRUE(g1_done.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(g2_done.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(queued_l0_done.WaitFor(std::chrono::seconds(2)));

  sched.Stop();
}

// -----------------------------------------------------------------------------
// 14. Shared QueryExecutionBudget Syncs Sibling Workers & Enforces olap_max_cores
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     SharedBudgetSiblingWorkersSyncTierAndObeyOlapMaxCores) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 16;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 3;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);

  RootMemoryPool root_pool(/*max_query_memory_bytes=*/64ULL << 20,
                           /*oltp_shield_bytes=*/8ULL << 20);
  auto qpool =
      std::make_shared<QueryMemoryPool>(&root_pool, MemoryClass::OLTP_SHIELDED);
  SessionActivity activity(303, 0xFACEu);
  activity.BeginStatementExecution(0);

  auto budget = std::make_shared<QueryExecutionBudget>(
      &sched, qpool, &activity, WorkloadTier::L0_OLTP);

  TestLatch all_started(3);
  TestLatch worker0_demoted(1);
  TestGate siblings_proceed;
  TestLatch all_finished(3);

  std::atomic<uint32_t> active_post_checkpoint{0};
  std::atomic<uint32_t> max_post_checkpoint{0};

  // Worker 0 wins the demotion CAS `L0_OLTP -> L2_OLAP`.
  ASSERT_EQ(
      sched.TrySubmit(WorkloadTier::L0_OLTP,
                      [&]() {
                        all_started.CountDown();
                        int64_t last_ns = NowSteadyNs();
                        uint32_t chunks = 0;
                        budget->OnBatchCheckpoint(
                            WorkloadDemotionThresholds::kL1ToL2ScanRows,
                            /*spilled_now=*/false, &last_ns, &chunks);
                        worker0_demoted.CountDown();
                        siblings_proceed.Wait();

                        // Re-enter checkpoint while siblings are also active.
                        budget->OnBatchCheckpoint(1, false, &last_ns, &chunks);

                        const uint32_t cur =
                            active_post_checkpoint.fetch_add(
                                1, std::memory_order_acq_rel) +
                            1;
                        uint32_t prev = max_post_checkpoint.load(
                            std::memory_order_relaxed);
                        while (cur > prev &&
                               !max_post_checkpoint.compare_exchange_weak(
                                   prev, cur, std::memory_order_relaxed)) {
                        }
                        std::this_thread::sleep_for(
                            std::chrono::milliseconds(15));
                        active_post_checkpoint.fetch_sub(
                            1, std::memory_order_acq_rel);
                        all_finished.CountDown();
                      }),
      CooperativeScheduler::SubmitStatus::ACCEPTED);

  // Workers 1 & 2 start at L0_OLTP sharing `budget` and never win the CAS.
  // On their very next 1-row checkpoint, they MUST sync their thread-local
  // tier to `L2_OLAP` and obey `olap_max_cores == 1`.
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(
        sched.TrySubmit(WorkloadTier::L0_OLTP,
                        [&]() {
                          all_started.CountDown();
                          ASSERT_TRUE(
                              worker0_demoted.WaitFor(std::chrono::seconds(2)));
                          siblings_proceed.Wait();

                          int64_t last_ns = NowSteadyNs();
                          uint32_t chunks = 0;
                          budget->OnBatchCheckpoint(1, false, &last_ns,
                                                    &chunks);

                          const uint32_t cur =
                              active_post_checkpoint.fetch_add(
                                  1, std::memory_order_acq_rel) +
                              1;
                          uint32_t prev = max_post_checkpoint.load(
                              std::memory_order_relaxed);
                          while (cur > prev &&
                                 !max_post_checkpoint.compare_exchange_weak(
                                     prev, cur, std::memory_order_relaxed)) {
                          }
                          std::this_thread::sleep_for(
                              std::chrono::milliseconds(15));
                          active_post_checkpoint.fetch_sub(
                              1, std::memory_order_acq_rel);
                          all_finished.CountDown();
                        }),
        CooperativeScheduler::SubmitStatus::ACCEPTED);
  }

  ASSERT_TRUE(all_started.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(worker0_demoted.WaitFor(std::chrono::seconds(2)));
  siblings_proceed.Open();
  ASSERT_TRUE(all_finished.WaitFor(std::chrono::seconds(5)));

  // Only 1 L2_OLAP worker at a time could proceed past `OnBatchCheckpoint`,
  // and query-level demotion stats were NOT double-counted across siblings.
  EXPECT_EQ(max_post_checkpoint.load(), 1u);
  const auto stats = sched.GetStats();
  EXPECT_EQ(stats.demotions_l0_to_l1, 1u);
  EXPECT_EQ(stats.demotions_l1_to_l2, 1u);
  EXPECT_GE(stats.cooperative_yields, 2u);

  // Verify monotonic `SessionActivity::workload_tier` publication under
  // concurrent `L0->L1` and `L1->L2` transitions across threads.
  for (int iter = 0; iter < 50; ++iter) {
    SessionActivity race_activity(400 + static_cast<uint32_t>(iter), 0x1234u);
    race_activity.BeginStatementExecution(0);
    auto race_qpool = std::make_shared<QueryMemoryPool>(
        &root_pool, MemoryClass::OLTP_SHIELDED);
    auto race_budget = std::make_shared<QueryExecutionBudget>(
        &sched, race_qpool, &race_activity, WorkloadTier::L0_OLTP);

    TestGate go;
    std::thread t_l1([&]() {
      go.Wait();
      int64_t t_ns = NowSteadyNs();
      uint32_t c = 0;
      race_budget->OnBatchCheckpoint(
          WorkloadDemotionThresholds::kL0ToL1ScanRows, false, &t_ns, &c);
    });
    std::thread t_l2([&]() {
      go.Wait();
      int64_t t_ns = NowSteadyNs();
      uint32_t c = 0;
      race_budget->OnBatchCheckpoint(
          WorkloadDemotionThresholds::kL1ToL2ScanRows, false, &t_ns, &c);
    });
    go.Open();
    t_l1.join();
    t_l2.join();

    EXPECT_EQ(race_budget->tier(), WorkloadTier::L2_OLAP);
    auto snap = race_activity.Snapshot();
    ASSERT_TRUE(snap.workload_tier.has_value());
    EXPECT_EQ(*snap.workload_tier, "L2_OLAP");
    race_activity.EndStatementExecution();
  }

  activity.EndStatementExecution();
  sched.Stop();
}

// -----------------------------------------------------------------------------
// 13. Control-Lane Block Entry & Exit Never Strand Queued L0_OLTP Tasks
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     ControlWorkerBlockAndExitNeverStrandQueuedL0Oltp) {
  // Subcase A1: Control worker enters `ScopedBlockingWait` while
  // `l0_control_queue_` is empty, a general worker is sleeping, and an
  // `L0_OLTP` task was queued while `active_compute_ >= compute_cores_`.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 1;
    cfg.max_threads = 4;
    cfg.olap_max_cores = 1;
    cfg.interactive_max_cores = 1;
    cfg.l0_control_reserved_threads = 1;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);

    TestLatch general_started(1);
    TestGate release_general;
    TestLatch ctrl_started(1);
    TestGate ctrl_enter_block;
    TestGate release_ctrl;
    TestLatch ctrl_done(1);
    TestLatch oltp_done(1);

    // Occupy the single compute core on the general lane so the subsequent
    // `L0_TXN_CONTROL` task spills onto the control-reserved lane.
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() {
                                general_started.CountDown();
                                release_general.Wait();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(general_started.WaitFor(std::chrono::seconds(2)));

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                              [&]() {
                                ctrl_started.CountDown();
                                ctrl_enter_block.Wait();
                                release_ctrl.WaitBlocking();
                                ctrl_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(ctrl_started.WaitFor(std::chrono::seconds(2)));

    // Finish the general task so the general worker goes to sleep while the
    // control worker still holds `active_compute_ == 1 == compute_cores_`.
    release_general.Open();
    ASSERT_TRUE(WaitUntil([&]() {
      const auto st = sched.GetStats();
      return st.active_compute_threads == 1u && st.active_l2_threads == 0u;
    }));

    // Enqueue `L0_OLTP`: suppressed from waking the sleeping general worker
    // because `active_compute_ == compute_cores_`.
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                release_ctrl.Open();
                                oltp_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    // Block the control worker in `ScopedBlockingWait` with empty
    // `l0_control_queue_`: MUST wake the sleeping general worker immediately.
    ctrl_enter_block.Open();
    ASSERT_TRUE(oltp_done.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(2)));

    sched.Stop();
  }

  // Subcase A2: Control worker enters `ScopedBlockingWait` while ALL existing
  // general workers are blocked in `ScopedBlockingWait`
  // (`sleeping_general_workers_ == 0`, `general_threads_ < max_threads_`) and
  // `L0_OLTP` is queued — MUST elastically spawn a general worker immediately.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 1;
    cfg.max_threads = 4;
    cfg.olap_max_cores = 1;
    cfg.interactive_max_cores = 1;
    cfg.l0_control_reserved_threads = 1;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);

    TestLatch general_started(1);
    TestGate general_enter_block;
    TestGate release_general;
    TestLatch general_done(1);
    TestLatch ctrl_started(1);
    TestGate ctrl_enter_block;
    TestGate release_ctrl;
    TestLatch ctrl_done(1);
    TestLatch oltp_done(1);

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() {
                                general_started.CountDown();
                                general_enter_block.Wait();
                                release_general.WaitBlocking();
                                general_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(general_started.WaitFor(std::chrono::seconds(2)));

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                              [&]() {
                                ctrl_started.CountDown();
                                ctrl_enter_block.Wait();
                                release_ctrl.WaitBlocking();
                                ctrl_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(ctrl_started.WaitFor(std::chrono::seconds(2)));

    // Move the sole general worker into `ScopedBlockingWait` while the control
    // worker continues holding `active_compute_ == 1 == compute_cores_`.
    general_enter_block.Open();
    ASSERT_TRUE(WaitUntil([&]() {
      const auto st = sched.GetStats();
      return st.blocked_threads == 1u && st.active_compute_threads == 1u;
    }));

    // Queue `L0_OLTP` while `active_compute_ == compute_cores_`.
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                release_ctrl.Open();
                                release_general.Open();
                                oltp_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    // Block the control worker: MUST elastically spawn a general worker so
    // `L0_OLTP` executes without waiting for either blocked thread.
    ctrl_enter_block.Open();
    ASSERT_TRUE(oltp_done.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(general_done.WaitFor(std::chrono::seconds(2)));

    sched.Stop();
  }

  // Subcase B: Control worker EXITS normally while ALL existing general
  // workers are blocked in `ScopedBlockingWait` (`sleeping_general_workers_ ==
  // 0`, `general_threads_ < max_threads_`) and `L0_OLTP` is queued — MUST
  // elastically spawn a general worker on exit without stranding `L0_OLTP`.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 1;
    cfg.max_threads = 4;
    cfg.olap_max_cores = 1;
    cfg.interactive_max_cores = 1;
    cfg.l0_control_reserved_threads = 1;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);

    TestLatch general_started(1);
    TestGate general_enter_block;
    TestGate release_general;
    TestLatch general_done(1);
    TestLatch ctrl_started(1);
    TestGate ctrl_exit_gate;
    TestLatch ctrl_done(1);
    TestLatch oltp_done(1);

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() {
                                general_started.CountDown();
                                general_enter_block.Wait();
                                release_general.WaitBlocking();
                                general_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(general_started.WaitFor(std::chrono::seconds(2)));

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                              [&]() {
                                ctrl_started.CountDown();
                                ctrl_exit_gate.Wait();
                                ctrl_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(ctrl_started.WaitFor(std::chrono::seconds(2)));

    general_enter_block.Open();
    ASSERT_TRUE(WaitUntil([&]() {
      const auto st = sched.GetStats();
      return st.blocked_threads == 1u && st.active_compute_threads == 1u;
    }));

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                release_general.Open();
                                oltp_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    // Let the control worker complete normally: MUST spawn an elastic general
    // worker so `L0_OLTP` runs and releases the blocked general worker.
    ctrl_exit_gate.Open();
    ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(oltp_done.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(general_done.WaitFor(std::chrono::seconds(2)));

    sched.Stop();
  }
}

// -----------------------------------------------------------------------------
// 15. Config Clamping, Parked Reconfigure Shrink & Cancel-Flag Token Accounting
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest,
     ConfigClampsSpinBeforeParkAndExposesZeroDefaultHandoffStats) {
  CooperativeScheduler sched(
      CooperativeSchedulerConfig{.spin_before_park_us = 5000});

  const CooperativeSchedulerStats initial = sched.GetStats();
  EXPECT_EQ(initial.direct_handoffs, 0u);
  EXPECT_EQ(initial.wakeup_suppressions, 0u);

  sched.ReconfigureLimits(CooperativeSchedulerConfig{.spin_before_park_us = 0});

  TestLatch done(1);
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP, [&]() { done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(done.WaitFor(std::chrono::seconds(2)));
  EXPECT_EQ(sched.GetStats().direct_handoffs, 0u);

  sched.Stop();
}

TEST(CooperativeSchedulerTest, ReconfigureShrinkRetiresParkedCoreWorkers) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 2;
  cfg.interactive_max_cores = 3;
  cfg.idle_shrink_timeout_ms = 30;
  cfg.spin_before_park_us = 0;
  cfg.lazy_start = false;

  CooperativeScheduler sched(cfg);
  ASSERT_EQ(sched.GetStats().live_os_threads, 4u);

  // Give the 4 permanent core workers a brief moment to settle into
  // `general_cv_.wait(lk, pred)` so shrink specifically tests epoch wakeup.
  std::this_thread::sleep_for(std::chrono::milliseconds(15));

  CooperativeSchedulerConfig shrink_cfg = cfg;
  shrink_cfg.compute_cores = 2;
  shrink_cfg.olap_max_cores = 1;
  shrink_cfg.interactive_max_cores = 2;
  sched.ReconfigureLimits(shrink_cfg);

  ASSERT_TRUE(WaitUntil(
      [&]() {
        const auto s = sched.GetStats();
        return s.live_os_threads == 2u && s.idle_retirements == 2u;
      },
      std::chrono::milliseconds(500)));

  const auto final_stats = sched.GetStats();
  EXPECT_EQ(final_stats.live_os_threads, 2u);
  EXPECT_EQ(final_stats.idle_retirements, 2u);

  sched.Stop();
}

TEST(CooperativeSchedulerTest, YieldWithCancelFlagDoesNotLeakComputeToken) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 2;
  cfg.max_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 2;
  cfg.spin_before_park_us = 0;
  cfg.lazy_start = false;

  TestGate l0_release;
  std::atomic<bool> cancel_flag{false};
  CooperativeScheduler sched(cfg);
  struct GateOpenGuard {
    TestGate& gate;
    ~GateOpenGuard() { gate.Open(); }
  } release_guard{l0_release};

  TestLatch l2_started(1);
  TestLatch l0_a_started(1);
  TestLatch l0_b_started(1);
  TestLatch l2_finished(1);
  TestLatch l0_finished(2);

  // Start L0_OLTP task A first and wait until it is running (queue empty) so
  // `L2_OLAP` never observes task A's transient `l0_waiting_count` before B.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              l0_a_started.CountDown();
                              l0_release.Wait();
                              l0_finished.CountDown();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l0_a_started.WaitFor(std::chrono::seconds(2)));

  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              l2_started.CountDown();
                              while (!sched.ShouldYieldFast(
                                  WorkloadTier::L2_OLAP)) {
                                std::this_thread::yield();
                              }
                              sched.YieldIfHigherPriorityWaiting(
                                  WorkloadTier::L2_OLAP, nullptr, &cancel_flag);
                              l2_finished.CountDown();
                            },
                            /*fair_key=*/1),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l2_started.WaitFor(std::chrono::seconds(2)));

  // Both compute cores are now held by task A and L2_OLAP; submitting task B
  // keeps `l0_oltp_queue_` non-empty until L2_OLAP yields on `wait_for(2ms)`.
  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() {
                              l0_b_started.CountDown();
                              l0_release.Wait();
                              l0_finished.CountDown();
                            }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);

  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().cooperative_yields >= 1u; }));
  ASSERT_TRUE(l0_b_started.WaitFor(std::chrono::seconds(2)));

  // Let `YieldIfHigherPriorityWaiting` cycle through `wait_for(2ms)` while
  // `cancel_flag` remains false before releasing the blocking L0 tasks.
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  l0_release.Open();

  ASSERT_TRUE(l0_finished.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(l2_finished.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().active_compute_threads == 0u; }));
  EXPECT_EQ(sched.GetStats().active_compute_threads, 0u);

  sched.Stop();
}

// -----------------------------------------------------------------------------
// 16. Lock-Free L0_OLTP Direct Handoff, Spin-Park & Wake Suppression
// -----------------------------------------------------------------------------

TEST(CooperativeSchedulerTest, DirectHandoffL0OltpAndCorePacking) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 8;
  cfg.max_threads = 16;
  cfg.olap_max_cores = 4;
  cfg.interactive_max_cores = 6;
  cfg.spin_before_park_us = 200;
  cfg.lazy_start = false;

  constexpr uint32_t kProducers = 4;
  constexpr uint32_t kTasksPerProducer = 2000;
  constexpr uint32_t kTotalTasks = kProducers * kTasksPerProducer;

  std::vector<std::atomic<uint32_t>> task_runs(kTotalTasks);
  for (auto& c : task_runs) {
    c.store(0u, std::memory_order_relaxed);
  }
  std::atomic<uint64_t> total_executed{0};

  CooperativeScheduler sched(cfg);

  std::vector<std::thread> producers;
  struct ThreadsJoinGuard {
    std::vector<std::thread>& threads;
    ~ThreadsJoinGuard() {
      for (std::thread& t : threads) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
  } join_guard{producers};

  producers.reserve(kProducers);
  for (uint32_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      for (uint32_t i = 0; i < kTasksPerProducer; ++i) {
        std::atomic<bool> done{false};
        const uint32_t idx = p * kTasksPerProducer + i;
        const auto status = sched.TrySubmit(
            WorkloadTier::L0_OLTP,
            [&task_runs, &total_executed, &done, idx]() {
              task_runs[idx].fetch_add(1, std::memory_order_relaxed);
              total_executed.fetch_add(1, std::memory_order_relaxed);
              done.store(true, std::memory_order_release);
            });
        EXPECT_EQ(status, CooperativeScheduler::SubmitStatus::ACCEPTED);
        if (status != CooperativeScheduler::SubmitStatus::ACCEPTED) {
          return;
        }
        while (!done.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
      }
    });
  }

  for (std::thread& t : producers) {
    t.join();
  }

  EXPECT_EQ(total_executed.load(std::memory_order_acquire), kTotalTasks);
  for (uint32_t i = 0; i < kTotalTasks; ++i) {
    EXPECT_EQ(task_runs[i].load(std::memory_order_relaxed), 1u);
  }

  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().active_compute_threads == 0u; }));
  const auto stats = sched.GetStats();
  EXPECT_GT(stats.direct_handoffs, 0u);
  EXPECT_EQ(stats.active_compute_threads, 0u);

  sched.Stop();
}

TEST(CooperativeSchedulerTest, SpinBeforeParkZeroDisablesDirectHandoff) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 8;
  cfg.spin_before_park_us = 0;
  cfg.lazy_start = false;

  constexpr uint32_t kTasks = 500;
  std::atomic<uint32_t> executed{0};

  CooperativeScheduler sched(cfg);

  for (uint32_t i = 0; i < kTasks; ++i) {
    std::atomic<bool> done{false};
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                executed.fetch_add(1,
                                                   std::memory_order_relaxed);
                                done.store(true, std::memory_order_release);
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    while (!done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }

  EXPECT_EQ(executed.load(std::memory_order_acquire), kTasks);
  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().active_compute_threads == 0u; }));
  EXPECT_EQ(sched.GetStats().direct_handoffs, 0u);

  sched.Stop();
}

TEST(CooperativeSchedulerTest,
     LazyStartFalseAndReconfigureDoNotSpinIdleCores) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 8;
  cfg.spin_before_park_us = 1000;
  cfg.lazy_start = false;

  TestLatch first_done(1);
  TestLatch post_reconfig_done(1);
  CooperativeScheduler sched(cfg);

  // Idle cores start parked (`spun_this_idle_cycle == true`) and do not spin.
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  ASSERT_EQ(
      sched.TrySubmit(WorkloadTier::L0_OLTP, [&]() { first_done.CountDown(); }),
      CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(first_done.WaitFor(std::chrono::seconds(2)));
  EXPECT_EQ(sched.GetStats().direct_handoffs, 0u);

  // Rapid follow-up sequential tasks hit the now-spinning core worker.
  for (int i = 0; i < 32; ++i) {
    std::atomic<bool> done{false};
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                done.store(true, std::memory_order_release);
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    while (!done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }
  EXPECT_GE(sched.GetStats().direct_handoffs, 1u);

  // Let spin windows expire so all 4 cores return to parked sleep.
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const uint64_t before_reconfig = sched.GetStats().direct_handoffs;

  // `ReconfigureLimits()` wakes parked cores via `reconfigure_epoch`, which
  // must re-park immediately without spinning.
  sched.ReconfigureLimits(cfg);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                            [&]() { post_reconfig_done.CountDown(); }),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(post_reconfig_done.WaitFor(std::chrono::seconds(2)));
  EXPECT_EQ(sched.GetStats().direct_handoffs, before_reconfig);

  sched.Stop();
}

TEST(CooperativeSchedulerTest, HtapOlapBacklogPreservesL0OltpDirectHandoff) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 4;
  cfg.max_threads = 16;
  cfg.olap_max_cores = 1;
  cfg.interactive_max_cores = 3;
  cfg.spin_before_park_us = 200;
  cfg.lazy_start = false;

  TestLatch l2_started(1);
  TestGate l2_gate;
  TestLatch l2_done(9);
  std::atomic<uint32_t> oltp_executed{0};

  CooperativeScheduler sched(cfg);
  struct GateOpenGuard {
    TestGate& gate;
    ~GateOpenGuard() { gate.Open(); }
  } release_guard{l2_gate};

  ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                            [&]() {
                              l2_started.CountDown();
                              l2_gate.Wait();
                              l2_done.CountDown();
                            },
                            /*fair_key=*/1),
            CooperativeScheduler::SubmitStatus::ACCEPTED);
  ASSERT_TRUE(l2_started.WaitFor(std::chrono::seconds(2)));
  ASSERT_TRUE(
      WaitUntil([&]() { return sched.GetStats().active_l2_threads == 1u; }));

  for (uint32_t i = 0; i < 8; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() { l2_done.CountDown(); },
                              /*fair_key=*/10u + i),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  EXPECT_EQ(sched.GetStats().l2_queued, 8u);

  for (uint32_t i = 0; i < 200; ++i) {
    std::atomic<bool> done{false};
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                oltp_executed.fetch_add(
                                    1, std::memory_order_relaxed);
                                done.store(true, std::memory_order_release);
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    while (!done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }

  const auto mid_stats = sched.GetStats();
  EXPECT_EQ(oltp_executed.load(std::memory_order_acquire), 200u);
  EXPECT_GT(mid_stats.direct_handoffs, 0u);
  EXPECT_EQ(mid_stats.l2_queued, 8u);

  l2_gate.Open();
  ASSERT_TRUE(l2_done.WaitFor(std::chrono::seconds(5)));
  ASSERT_TRUE(WaitUntil([&]() {
    const auto s = sched.GetStats();
    return s.active_compute_threads == 0u && s.l2_queued == 0u;
  }));

  sched.Stop();
}

TEST(CooperativeSchedulerTest,
     DirectHandoffL0TxnControlPriorityAndQueueBackpressure) {
  // Part 1: `max_queued_tasks` backpressure applies even while a core worker
  // is actively spinning for direct handoffs.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 2;
    cfg.max_threads = 8;
    cfg.olap_max_cores = 1;
    cfg.interactive_max_cores = 1;
    cfg.max_queued_tasks = 4;
    cfg.spin_before_park_us = 1000;
    cfg.lazy_start = false;

    TestLatch l2_started(1);
    TestGate l2_gate;
    TestLatch l2_done(5);
    TestLatch bypass_done(1);

    CooperativeScheduler sched(cfg);
    struct GateOpenGuard {
      TestGate& gate;
      ~GateOpenGuard() { gate.Open(); }
    } release_guard{l2_gate};

    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                              [&]() {
                                l2_started.CountDown();
                                l2_gate.Wait();
                                l2_done.CountDown();
                              },
                              /*fair_key=*/1),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(l2_started.WaitFor(std::chrono::seconds(2)));
    ASSERT_TRUE(
        WaitUntil([&]() { return sched.GetStats().active_l2_threads == 1u; }));

    for (uint32_t i = 0; i < 4; ++i) {
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                                [&]() { l2_done.CountDown(); },
                                /*fair_key=*/10u + i),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
    EXPECT_EQ(sched.GetStats().l2_queued, 4u);

    // Warm the remaining core worker with a bypass L0_OLTP task so it is
    // spinning in `SpinForHandoff` when the non-bypass submit arrives.
    {
      std::atomic<bool> warm_done{false};
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                [&]() {
                                  warm_done.store(true,
                                                  std::memory_order_release);
                                },
                                /*fair_key=*/0, /*bypass_queue_cap=*/true),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
      while (!warm_done.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }

    EXPECT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP, []() {}),
              CooperativeScheduler::SubmitStatus::QUEUE_FULL);
    EXPECT_GE(sched.GetStats().rejected_submissions, 1u);

    EXPECT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() { bypass_done.CountDown(); },
                              /*fair_key=*/0, /*bypass_queue_cap=*/true),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(bypass_done.WaitFor(std::chrono::seconds(2)));

    l2_gate.Open();
    ASSERT_TRUE(l2_done.WaitFor(std::chrono::seconds(5)));
    sched.Stop();
  }

  // Part 2: `L0_TXN_CONTROL` strictly preempts queued `L0_OLTP` and never
  // starves or deadlocks under mixed saturation load.
  {
    CooperativeSchedulerConfig seq_cfg;
    seq_cfg.compute_cores = 2;
    seq_cfg.max_threads = 4;
    seq_cfg.olap_max_cores = 1;
    seq_cfg.interactive_max_cores = 2;
    seq_cfg.l0_control_reserved_threads = 1;
    seq_cfg.spin_before_park_us = 200;
    seq_cfg.lazy_start = false;

    TestLatch general_blockers_started(2);
    TestLatch ctrl_blocker_started(1);
    TestGate release_general_blockers;
    TestGate release_ctrl_blocker;
    TestLatch both_queued_done(2);
    std::mutex order_mu;
    std::vector<WorkloadTier> order;

    CooperativeScheduler seq_sched(seq_cfg);
    struct GateOpenGuard {
      TestGate& g1;
      TestGate& g2;
      ~GateOpenGuard() {
        g1.Open();
        g2.Open();
      }
    } release_guard{release_general_blockers, release_ctrl_blocker};

    for (int i = 0; i < 2; ++i) {
      ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_OLTP,
                                    [&]() {
                                      general_blockers_started.CountDown();
                                      release_general_blockers.Wait();
                                    }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
    ASSERT_TRUE(general_blockers_started.WaitFor(std::chrono::seconds(2)));

    // Control task spills to the isolated control-reserved lane (`control_running_ == 1`).
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                                  [&]() {
                                    ctrl_blocker_started.CountDown();
                                    release_ctrl_blocker.Wait();
                                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(ctrl_blocker_started.WaitFor(std::chrono::seconds(2)));

    // Both general cores (`2/2`) and the control lane (`1/1`) are busy.
    // Enqueue `L0_OLTP` first and `L0_TXN_CONTROL` second; releasing general
    // blockers leaves exactly 1 compute token (`compute_cores(2) - ctrl(1) = 1`),
    // forcing `L0_TXN_CONTROL` to execute strictly before `L0_OLTP`.
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_OLTP,
                                  [&]() {
                                    {
                                      std::lock_guard<std::mutex> lk(order_mu);
                                      order.push_back(WorkloadTier::L0_OLTP);
                                    }
                                    both_queued_done.CountDown();
                                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_EQ(seq_sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                                  [&]() {
                                    {
                                      std::lock_guard<std::mutex> lk(order_mu);
                                      order.push_back(
                                          WorkloadTier::L0_TXN_CONTROL);
                                    }
                                    both_queued_done.CountDown();
                                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    release_general_blockers.Open();
    ASSERT_TRUE(both_queued_done.WaitFor(std::chrono::seconds(2)));
    release_ctrl_blocker.Open();

    ASSERT_EQ(order.size(), 2u);
    EXPECT_EQ(order[0], WorkloadTier::L0_TXN_CONTROL);
    EXPECT_EQ(order[1], WorkloadTier::L0_OLTP);
    seq_sched.Stop();
  }

  {
    CooperativeSchedulerConfig stress_cfg;
    stress_cfg.compute_cores = 4;
    stress_cfg.max_threads = 16;
    stress_cfg.l0_control_reserved_threads = 2;
    stress_cfg.max_queued_tasks = 4096;
    stress_cfg.spin_before_park_us = 200;
    stress_cfg.lazy_start = false;

    constexpr uint32_t kOltpProducers = 3;
    constexpr uint32_t kOltpPerProducer = 500;
    constexpr uint32_t kControlTasks = 300;
    TestLatch oltp_done(kOltpProducers * kOltpPerProducer);
    TestLatch ctrl_done(kControlTasks);

    CooperativeScheduler sched(stress_cfg);
    std::vector<std::thread> threads;
    struct ThreadsJoinGuard {
      std::vector<std::thread>& list;
      ~ThreadsJoinGuard() {
        for (std::thread& t : list) {
          if (t.joinable()) {
            t.join();
          }
        }
      }
    } join_guard{threads};

    for (uint32_t p = 0; p < kOltpProducers; ++p) {
      threads.emplace_back([&, p]() {
        for (uint32_t i = 0; i < kOltpPerProducer; ++i) {
          std::atomic<bool> single_done{false};
          const bool sync_round = ((p + i) % 3u) == 0u;
          std::atomic<bool>* done_ptr = sync_round ? &single_done : nullptr;
          for (;;) {
            const auto st = sched.TrySubmit(
                WorkloadTier::L0_OLTP, [&oltp_done, done_ptr]() {
                  if (done_ptr != nullptr) {
                    done_ptr->store(true, std::memory_order_release);
                  }
                  oltp_done.CountDown();
                });
            if (st == CooperativeScheduler::SubmitStatus::ACCEPTED) {
              break;
            }
            EXPECT_EQ(st, CooperativeScheduler::SubmitStatus::QUEUE_FULL);
            std::this_thread::yield();
          }
          if (sync_round) {
            while (!single_done.load(std::memory_order_acquire)) {
              std::this_thread::yield();
            }
          }
        }
      });
    }

    threads.emplace_back([&]() {
      for (uint32_t i = 0; i < kControlTasks; ++i) {
        ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                                  [&ctrl_done]() { ctrl_done.CountDown(); }),
                  CooperativeScheduler::SubmitStatus::ACCEPTED);
        if ((i % 25u) == 0u) {
          std::this_thread::yield();
        }
      }
    });

    for (std::thread& t : threads) {
      t.join();
    }

    ASSERT_TRUE(ctrl_done.WaitFor(std::chrono::seconds(10)));
    ASSERT_TRUE(oltp_done.WaitFor(std::chrono::seconds(10)));
    ASSERT_TRUE(WaitUntil(
        [&]() { return sched.GetStats().active_compute_threads == 0u; }));

    sched.Stop();
  }
}

TEST(CooperativeSchedulerTest,
     SpinnerAwareWakeSuppressionAndDekkerNoLostWakeups) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 6;
  cfg.max_threads = 24;
  cfg.olap_max_cores = 2;
  cfg.interactive_max_cores = 4;
  cfg.l0_control_reserved_threads = 3;
  cfg.max_queued_tasks = 8192;
  cfg.spin_before_park_us = 150;
  cfg.lazy_start = false;

  constexpr uint32_t kOltpProducers = 2;
  constexpr uint32_t kOltpPerProducer = 1500;
  constexpr uint32_t kControlTasks = 400;
  constexpr uint32_t kL1Tasks = 400;
  constexpr uint32_t kL2Tasks = 250;
  constexpr uint32_t kTotalTasks = kOltpProducers * kOltpPerProducer +
                                   kControlTasks + kL1Tasks + kL2Tasks;

  TestLatch all_done(kTotalTasks);
  CooperativeScheduler sched(cfg);

  // Sub-phase 1: With parked cores (`sleeping_general_workers_ > 0`) and an
  // active spinner (`spinners >= 1`), submitting 1 L1_INTERACTIVE slow-path
  // task exercises spinner-aware wake suppression.
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  for (int round = 0; round < 16; ++round) {
    std::atomic<bool> warm_done{false};
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                warm_done.store(true,
                                                std::memory_order_release);
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    while (!warm_done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    TestLatch l1_probe(1);
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L1_INTERACTIVE,
                              [&]() { l1_probe.CountDown(); },
                              /*fair_key=*/static_cast<uint64_t>(round + 1)),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(l1_probe.WaitFor(std::chrono::seconds(2)));
    if (sched.GetStats().wakeup_suppressions > 0u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }

  // Sub-phase 2: Concurrent stress mixing all 4 tiers, RunParallel(3),
  // ScopedBlockingWait, and YieldIfHigherPriorityWaiting.
  std::vector<std::thread> producers;
  struct ThreadsJoinGuard {
    std::vector<std::thread>& list;
    ~ThreadsJoinGuard() {
      for (std::thread& t : list) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
  } join_guard{producers};

  for (uint32_t p = 0; p < kOltpProducers; ++p) {
    producers.emplace_back([&, p]() {
      for (uint32_t i = 0; i < kOltpPerProducer; ++i) {
        std::atomic<bool> single_done{false};
        const bool wait_inline = ((p + i) % 2u) == 0u;
        std::atomic<bool>* done_ptr = wait_inline ? &single_done : nullptr;
        ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                  [&all_done, done_ptr]() {
                                    if (done_ptr != nullptr) {
                                      done_ptr->store(
                                          true, std::memory_order_release);
                                    }
                                    all_done.CountDown();
                                  }),
                  CooperativeScheduler::SubmitStatus::ACCEPTED);
        if (wait_inline) {
          while (!single_done.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
        }
      }
    });
  }

  producers.emplace_back([&]() {
    for (uint32_t i = 0; i < kControlTasks; ++i) {
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_TXN_CONTROL,
                                [&all_done, i]() {
                                  if ((i % 10u) == 0u) {
                                    ScopedBlockingWait wait;
                                    std::this_thread::sleep_for(
                                        std::chrono::microseconds(50));
                                  }
                                  all_done.CountDown();
                                }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
  });

  producers.emplace_back([&]() {
    for (uint32_t i = 0; i < kL1Tasks; ++i) {
      const uint64_t fkey = (i % 4u) + 1u;
      ASSERT_EQ(sched.TrySubmit(
                    WorkloadTier::L1_INTERACTIVE,
                    [&sched, &all_done, i]() {
                      if ((i % 8u) == 0u) {
                        ScopedBlockingWait wait;
                        std::this_thread::sleep_for(
                            std::chrono::microseconds(50));
                      }
                      if (sched.ShouldYieldFast(WorkloadTier::L1_INTERACTIVE)) {
                        sched.YieldIfHigherPriorityWaiting(
                            WorkloadTier::L1_INTERACTIVE);
                      }
                      all_done.CountDown();
                    },
                    fkey),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
  });

  producers.emplace_back([&]() {
    for (uint32_t i = 0; i < kL2Tasks; ++i) {
      const uint64_t fkey = (i % 3u) + 100u;
      ASSERT_EQ(sched.TrySubmit(
                    WorkloadTier::L2_OLAP,
                    [&sched, &all_done, i]() {
                      if (sched.ShouldYieldFast(WorkloadTier::L2_OLAP)) {
                        sched.YieldIfHigherPriorityWaiting(
                            WorkloadTier::L2_OLAP);
                      }
                      if ((i % 5u) == 0u) {
                        std::atomic<uint32_t> ran{0};
                        Status st = sched.RunParallel(
                            3, WorkloadTier::L2_OLAP,
                            []() { return Status::Ok(); },
                            [&ran](uint32_t /*wid*/) {
                              ran.fetch_add(1, std::memory_order_relaxed);
                              return Status::Ok();
                            });
                        EXPECT_TRUE(st.ok());
                        EXPECT_EQ(ran.load(std::memory_order_relaxed), 3u);
                      }
                      all_done.CountDown();
                    },
                    fkey),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
  });

  for (std::thread& t : producers) {
    t.join();
  }

  ASSERT_TRUE(all_done.WaitFor(std::chrono::seconds(20)));
  ASSERT_TRUE(WaitUntil([&]() {
    const auto s = sched.GetStats();
    return s.active_compute_threads == 0u && s.l0_control_queued == 0u &&
           s.l0_oltp_queued == 0u && s.l1_queued == 0u && s.l2_queued == 0u;
  }));

  const auto final_stats = sched.GetStats();
  EXPECT_GT(final_stats.direct_handoffs, 0u);
  EXPECT_GT(final_stats.wakeup_suppressions, 0u);

  sched.Stop();
}

TEST(CooperativeSchedulerTest, DirectHandoffStopDrainsAllAcceptedTasks) {
  constexpr int kRounds = 20;
  constexpr uint32_t kProducers = 4;
  uint64_t total_direct_handoffs = 0;
  uint64_t total_accepted = 0;

  for (int round = 0; round < kRounds; ++round) {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 4;
    cfg.max_threads = 12;
    cfg.max_queued_tasks = 4096;
    cfg.spin_before_park_us = 200;
    cfg.lazy_start = false;

    std::atomic<uint64_t> accepted_count{0};
    std::atomic<uint64_t> executed_count{0};
    std::atomic<bool> stop_producers{false};

    CooperativeScheduler sched(cfg);
    std::vector<std::thread> producers;
    struct ThreadsJoinGuard {
      std::atomic<bool>& stop_flag;
      std::vector<std::thread>& list;
      ~ThreadsJoinGuard() {
        stop_flag.store(true, std::memory_order_release);
        for (std::thread& t : list) {
          if (t.joinable()) {
            t.join();
          }
        }
      }
    } join_guard{stop_producers, producers};

    producers.reserve(kProducers);
    for (uint32_t p = 0; p < kProducers; ++p) {
      producers.emplace_back([&]() {
        while (!stop_producers.load(std::memory_order_acquire)) {
          const auto st =
              sched.TrySubmit(WorkloadTier::L0_OLTP, [&executed_count]() {
                executed_count.fetch_add(1, std::memory_order_relaxed);
              });
          if (st == CooperativeScheduler::SubmitStatus::ACCEPTED) {
            accepted_count.fetch_add(1, std::memory_order_relaxed);
          } else if (st == CooperativeScheduler::SubmitStatus::STOPPING) {
            break;
          } else {
            std::this_thread::yield();
          }
        }
      });
    }

    ASSERT_TRUE(WaitUntil([&]() {
      return accepted_count.load(std::memory_order_acquire) >= 150u;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    sched.Stop();
    stop_producers.store(true, std::memory_order_release);
    for (std::thread& t : producers) {
      t.join();
    }

    EXPECT_EQ(executed_count.load(std::memory_order_acquire),
              accepted_count.load(std::memory_order_acquire))
        << "round=" << round;
    total_accepted += accepted_count.load(std::memory_order_acquire);
    total_direct_handoffs += sched.GetStats().direct_handoffs;
  }

  EXPECT_GT(total_accepted, 0u);
  EXPECT_GT(total_direct_handoffs, 0u);
}

TEST(CooperativeSchedulerTest, DirectHandoffReconfigureShrinkRetiresExcessCore) {
  CooperativeSchedulerConfig cfg;
  cfg.compute_cores = 6;
  cfg.max_threads = 16;
  cfg.olap_max_cores = 6;
  cfg.interactive_max_cores = 6;
  cfg.idle_shrink_timeout_ms = 30;
  cfg.spin_before_park_us = 200;
  cfg.lazy_start = false;

  TestLatch warm6_started(6);
  TestGate warm6_release;
  TestLatch warm6_done(6);
  TestLatch warm4_started(4);
  TestGate warm4_release;
  TestLatch warm4_done(4);

  CooperativeScheduler sched(cfg);
  struct GateOpenGuard {
    TestGate& g6;
    TestGate& g4;
    ~GateOpenGuard() {
      g6.Open();
      g4.Open();
    }
  } release_guard{warm6_release, warm4_release};

  // Warm all 6 cores simultaneously so every core finishes L0_OLTP and enters
  // `SpinForHandoff`.
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                warm6_started.CountDown();
                                warm6_release.Wait();
                                warm6_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(warm6_started.WaitFor(std::chrono::seconds(2)));
  warm6_release.Open();
  ASSERT_TRUE(warm6_done.WaitFor(std::chrono::seconds(2)));

  // Immediately shrink `compute_cores` to 2 while spinners are active.
  CooperativeSchedulerConfig shrink_cfg = cfg;
  shrink_cfg.compute_cores = 2;
  shrink_cfg.olap_max_cores = 2;
  shrink_cfg.interactive_max_cores = 2;
  sched.ReconfigureLimits(shrink_cfg);

  ASSERT_TRUE(WaitUntil(
      [&]() { return sched.GetStats().live_os_threads == 2u; },
      std::chrono::milliseconds(500)));
  EXPECT_EQ(sched.GetStats().live_os_threads, 2u);
  EXPECT_EQ(sched.GetStats().idle_retirements, 4u);

  const uint64_t handoffs_before_regrow = sched.GetStats().direct_handoffs;

  // Re-grow to 4 cores: 2 new cores must acquire recycled handoff slots.
  CooperativeSchedulerConfig regrow_cfg = cfg;
  regrow_cfg.compute_cores = 4;
  regrow_cfg.olap_max_cores = 4;
  regrow_cfg.interactive_max_cores = 4;
  sched.ReconfigureLimits(regrow_cfg);
  EXPECT_EQ(sched.GetStats().live_os_threads, 4u);

  // Warm all 4 cores so the 2 newly spawned cores enter spin cycles too.
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                warm4_started.CountDown();
                                warm4_release.Wait();
                                warm4_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }
  ASSERT_TRUE(warm4_started.WaitFor(std::chrono::seconds(2)));
  warm4_release.Open();
  ASSERT_TRUE(warm4_done.WaitFor(std::chrono::seconds(2)));

  // Run 4 concurrent sequential L0_OLTP producers across the 4 cores.
  constexpr uint32_t kProducers = 4;
  constexpr uint32_t kPerProducer = 200;
  std::atomic<uint32_t> executed{0};
  std::vector<std::thread> producers;
  struct ThreadsJoinGuard {
    std::vector<std::thread>& list;
    ~ThreadsJoinGuard() {
      for (std::thread& t : list) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
  } join_guard{producers};

  for (uint32_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&]() {
      for (uint32_t i = 0; i < kPerProducer; ++i) {
        std::atomic<bool> done{false};
        EXPECT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                  [&]() {
                                    executed.fetch_add(
                                        1, std::memory_order_relaxed);
                                    done.store(true, std::memory_order_release);
                                  }),
                  CooperativeScheduler::SubmitStatus::ACCEPTED);
        while (!done.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
      }
    });
  }
  for (std::thread& t : producers) {
    t.join();
  }

  EXPECT_EQ(executed.load(std::memory_order_acquire),
            kProducers * kPerProducer);
  EXPECT_GT(sched.GetStats().direct_handoffs, handoffs_before_regrow);
  EXPECT_EQ(sched.GetStats().live_os_threads, 4u);

  sched.Stop();
}

TEST(CooperativeSchedulerTest,
     OlapTasksDoNotSpinAndConcurrentSpinnersAreBounded) {
  // Subtest 1: Pure `L2_OLAP`, `L1_INTERACTIVE`, `RunParallel`, and mid-flight
  // demoted tasks do NOT arm `SpinForHandoff`; workers park immediately at 0%
  // CPU (`direct_handoffs == 0`, `SpinningWorkersForTest() == 0`), whereas a
  // subsequent sequential `L0_OLTP` burst still hits direct handoffs.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 4;
    cfg.max_threads = 16;
    cfg.olap_max_cores = 4;
    cfg.interactive_max_cores = 4;
    cfg.spin_before_park_us = 1000;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);

    constexpr uint32_t kOlapTasks = 8;
    constexpr uint32_t kInteractiveTasks = 8;
    TestLatch non_oltp_done(kOlapTasks + kInteractiveTasks);

    for (uint32_t i = 0; i < kOlapTasks; ++i) {
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L2_OLAP,
                                [&]() { non_oltp_done.CountDown(); },
                                /*fair_key=*/100u + i),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
    for (uint32_t i = 0; i < kInteractiveTasks; ++i) {
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L1_INTERACTIVE,
                                [&]() { non_oltp_done.CountDown(); },
                                /*fair_key=*/200u + i),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
    ASSERT_TRUE(non_oltp_done.WaitFor(std::chrono::seconds(2)));

    std::atomic<uint32_t> parallel_ran{0};
    Status par_st = sched.RunParallel(
        4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
        [&parallel_ran](uint32_t /*wid*/) {
          parallel_ran.fetch_add(1, std::memory_order_relaxed);
          return Status::Ok();
        });
    ASSERT_TRUE(par_st.ok());
    EXPECT_EQ(parallel_ran.load(std::memory_order_acquire), 4u);

    // Also verify a task that enters as `L0_OLTP` and demotes mid-flight to
    // `L2_OLAP` leaves `spun_this_idle_cycle = true` and parks without spinning.
    TestLatch demoted_done(1);
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() {
                                sched.OnThreadTierDemoted(
                                    WorkloadTier::L0_OLTP,
                                    WorkloadTier::L2_OLAP);
                                demoted_done.CountDown();
                              }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(demoted_done.WaitFor(std::chrono::seconds(2)));

    ASSERT_TRUE(WaitUntil([&]() {
      const auto s = sched.GetStats();
      return s.active_compute_threads == 0u && s.l1_queued == 0u &&
             s.l2_queued == 0u;
    }));
    EXPECT_EQ(sched.SpinningWorkersForTest(), 0u);
    EXPECT_EQ(sched.GetStats().direct_handoffs, 0u);

    // Immediately submit a follow-up `L0_OLTP` task without sleeping: because
    // zero workers armed `SpinForHandoff`, this first `L0_OLTP` task MUST go
    // through the slow path (`direct_handoffs == 0`).
    TestLatch first_oltp_done(1);
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() { first_oltp_done.CountDown(); }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(first_oltp_done.WaitFor(std::chrono::seconds(2)));
    EXPECT_EQ(sched.GetStats().direct_handoffs, 0u);

    // Contrast: follow-up sequential `L0_OLTP` tasks right after the first
    // `L0_OLTP` task hit the now-armed spinner and observe `direct_handoffs`.
    for (int i = 0; i < 32; ++i) {
      std::atomic<bool> done{false};
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                [&]() {
                                  done.store(true, std::memory_order_release);
                                }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
      while (!done.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
    EXPECT_GE(sched.GetStats().direct_handoffs, 1u);

    sched.Stop();
  }

  // Subtest 2: High `compute_cores = 12` caps simultaneous spinners cleanly
  // (`MaxConcurrentSpinners(12) == 4`), parking excess cores while preserving
  // `L0_OLTP` direct handoffs.
  {
    constexpr uint32_t kCores = 12;
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = kCores;
    cfg.max_threads = 24;
    cfg.olap_max_cores = 6;
    cfg.interactive_max_cores = 9;
    cfg.spin_before_park_us = 1000;
    cfg.lazy_start = false;

    std::array<TestGate, kCores> gates;
    TestLatch all_started(kCores);
    std::array<std::atomic<bool>, kCores> task_done{};
    for (auto& d : task_done) {
      d.store(false, std::memory_order_relaxed);
    }

    TestLatch barrier_started(kCores);
    TestGate barrier_release;
    TestLatch barrier_done(kCores);

    CooperativeScheduler sched(cfg);
    struct AllGatesOpenGuard {
      std::array<TestGate, kCores>& list;
      TestGate& barrier;
      ~AllGatesOpenGuard() {
        for (TestGate& g : list) {
          g.Open();
        }
        barrier.Open();
      }
    } gate_guard{gates, barrier_release};

    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // Phase 2A: Release workers one-by-one after occupying all 12 cores so the
    // first 8 occupy the spinner slots and the remaining 4 are bounded cleanly.
    for (uint32_t i = 0; i < kCores; ++i) {
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                [&, i]() {
                                  all_started.CountDown();
                                  gates[i].Wait();
                                  task_done[i].store(true,
                                                     std::memory_order_release);
                                }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
    ASSERT_TRUE(all_started.WaitFor(std::chrono::seconds(5)));

    uint32_t max_spinners_observed = 0;
    for (uint32_t i = 0; i < kCores; ++i) {
      gates[i].Open();
      while (!task_done[i].load(std::memory_order_acquire)) {
        max_spinners_observed =
            std::max(max_spinners_observed, sched.SpinningWorkersForTest());
        std::this_thread::yield();
      }
      // Wait briefly for the released worker to release its compute token so
      // `spinning_mask` reflects its spin/park decision before releasing next.
      const uint32_t expected_remaining = kCores - i - 1u;
      const auto poll_deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
      while (sched.GetStats().active_compute_threads > expected_remaining &&
             std::chrono::steady_clock::now() < poll_deadline) {
        max_spinners_observed =
            std::max(max_spinners_observed, sched.SpinningWorkersForTest());
        std::this_thread::yield();
      }
      max_spinners_observed =
          std::max(max_spinners_observed, sched.SpinningWorkersForTest());
    }

    // Soft cap `MaxConcurrentSpinners(12) == 8`; allow minimal benign soft-cap
    // race slack (+2) while strictly proving excess cores do not spin.
    EXPECT_LE(max_spinners_observed, 10u);
    EXPECT_LT(max_spinners_observed, kCores);

    // Phase 2B: Simultaneous 12-worker barrier release to stress concurrent
    // `HasSpinnerSlotAvailable()` / `SpinForHandoff()` under TSan, followed by
    // verifying `direct_handoffs > 0` on subsequent `L0_OLTP` traffic.
    for (uint32_t i = 0; i < kCores; ++i) {
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                [&]() {
                                  barrier_started.CountDown();
                                  barrier_release.Wait();
                                  barrier_done.CountDown();
                                }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
    }
    ASSERT_TRUE(barrier_started.WaitFor(std::chrono::seconds(5)));
    barrier_release.Open();
    ASSERT_TRUE(barrier_done.WaitFor(std::chrono::seconds(5)));

    for (int i = 0; i < 64; ++i) {
      std::atomic<bool> done{false};
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                [&]() {
                                  done.store(true, std::memory_order_release);
                                }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
      while (!done.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
    EXPECT_GT(sched.GetStats().direct_handoffs, 0u);
    ASSERT_TRUE(WaitUntil([&]() {
      return sched.GetStats().active_compute_threads == 0u &&
             sched.SpinningWorkersForTest() == 0u;
    }));

    sched.Stop();
  }

  // Subtest 3: `SpinTimer` enforces `spin_before_park_us` deadline cleanly:
  // workers time out and park (`SpinningWorkersForTest() == 0`), the next
  // `L0_OLTP` wakes via slow path without hanging, and rapid follow-ups still
  // achieve direct handoffs before expiry.
  {
    CooperativeSchedulerConfig cfg;
    cfg.compute_cores = 2;
    cfg.max_threads = 8;
    cfg.spin_before_park_us = 200;
    cfg.lazy_start = false;

    CooperativeScheduler sched(cfg);

    TestLatch arm_done(1);
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() { arm_done.CountDown(); }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(arm_done.WaitFor(std::chrono::seconds(2)));

    // Sleep well past `spin_before_park_us = 200us` so `SpinTimer::Expired()`
    // transitions the worker back to parked sleep.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_EQ(sched.SpinningWorkersForTest(), 0u);
    const uint64_t handoffs_after_park = sched.GetStats().direct_handoffs;

    // Next `L0_OLTP` must wake via slow path cleanly without hanging.
    TestLatch wake_done(1);
    ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                              [&]() { wake_done.CountDown(); }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    ASSERT_TRUE(wake_done.WaitFor(std::chrono::seconds(2)));
    EXPECT_EQ(sched.GetStats().direct_handoffs, handoffs_after_park);

    // Rapid sequential `L0_OLTP` tasks right after waking must still hit
    // direct handoffs within the 200us `SpinTimer` window.
    for (int i = 0; i < 32; ++i) {
      std::atomic<bool> done{false};
      ASSERT_EQ(sched.TrySubmit(WorkloadTier::L0_OLTP,
                                [&]() {
                                  done.store(true, std::memory_order_release);
                                }),
                CooperativeScheduler::SubmitStatus::ACCEPTED);
      while (!done.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
    EXPECT_GT(sched.GetStats().direct_handoffs, handoffs_after_park);

    sched.Stop();
  }
}

}  // namespace
