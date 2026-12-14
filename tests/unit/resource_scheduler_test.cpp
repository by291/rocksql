// =============================================================================
// tests/unit/resource_scheduler_test.cpp — ConcurrencyPolicy, ResourceScheduler
//                                          & Scheduler GUC Unit Tests
// =============================================================================
//
// Exercises:
//   - `ConcurrencyPolicy::Resolve` defaults, `olap_max_cores` clamping,
//     `interactive_max_cores` budget, override precedence, and 64-bit overflow
//     saturation.
//   - `ResourceScheduler` lazy `CooperativeScheduler` startup, maintenance
//     threads (`gc_thread_`, `auto_analyze_thread_`), `ReconfigureLimits()`,
//     `GetSnapshot()`, and idempotent `Stop()`.
//   - `ResourceScheduler::Stop()` shutdown ordering under an actively running
//     `L2_OLAP` `AUTO-ANALYZE` task dispatched onto `CooperativeScheduler`.
//   - Read-only `POSTMASTER_RO` `SHOW olap_max_cores` and `SHOW worker_threads`
//     reflecting the resolved `ConcurrencyPolicy` and rejecting `SET`/`RESET`
//     with SQLSTATE `55P02`.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>

#include "common/base/config.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/concurrency_policy.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
  fs::path path;

  explicit ScopedTempDir(const std::string& suffix)
      : path(fs::temp_directory_path() / ("rocksql_rs_test_" + suffix)) {
    fs::remove_all(path);
    fs::create_directories(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

template <typename Pred>
bool WaitUntil(Pred&& pred,
               std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return pred();
}

TEST(ResourceSchedulerTest,
     ConcurrencyPolicyResolveOlapMaxCoresAndInteractiveBudget) {
  DbConfig cfg;
  cfg.worker_threads = 0;
  cfg.max_worker_threads = 0;
  cfg.olap_max_cores = 0;
  cfg.gc_interval_ms = 15000;
  cfg.auto_analyze_interval_ms = 5000;

  // Low hardware concurrency floors `compute_cores` at 4, `max_threads` at 64,
  // `olap_max_cores` at `max(1, 4 / 2) = 2`, and `interactive_max_cores` at
  // `max(2, ceil(4 * 3 / 4)) = 3`.
  const ConcurrencyPolicy low_hw =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/2);
  EXPECT_EQ(low_hw.compute_cores, 4u);
  EXPECT_EQ(low_hw.max_threads, 64u);
  EXPECT_EQ(low_hw.olap_max_cores, 2u);
  EXPECT_EQ(low_hw.interactive_max_cores, 3u);
  EXPECT_EQ(low_hw.l0_control_reserved_threads, 2u);
  EXPECT_EQ(low_hw.gc_interval_ms, 15000u);
  EXPECT_EQ(low_hw.auto_analyze_interval_ms, 5000u);

  // High hardware concurrency scales `compute_cores`, `olap_max_cores = 8`,
  // and `interactive_max_cores = ceil(16 * 3 / 4) = 12`.
  const ConcurrencyPolicy high_hw =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/16);
  EXPECT_EQ(high_hw.compute_cores, 16u);
  EXPECT_EQ(high_hw.max_threads, 128u);
  EXPECT_EQ(high_hw.olap_max_cores, 8u);
  EXPECT_EQ(high_hw.interactive_max_cores, 12u);
  EXPECT_EQ(high_hw.l0_control_reserved_threads, 8u);

  // Odd core count (`5`): `olap_max_cores = 2`, `ceil(5 * 3 / 4) = 4`.
  cfg.worker_threads = 5;
  const ConcurrencyPolicy odd_cores =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/8);
  EXPECT_EQ(odd_cores.compute_cores, 5u);
  EXPECT_EQ(odd_cores.olap_max_cores, 2u);
  EXPECT_EQ(odd_cores.interactive_max_cores, 4u);

  // Single core (`1`): `olap_max_cores = 1`, `interactive_max_cores = 1`.
  cfg.worker_threads = 1;
  const ConcurrencyPolicy single_core =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/8);
  EXPECT_EQ(single_core.compute_cores, 1u);
  EXPECT_EQ(single_core.olap_max_cores, 1u);
  EXPECT_EQ(single_core.interactive_max_cores, 1u);
  EXPECT_EQ(single_core.l0_control_reserved_threads, 2u);

  // Explicit `olap_max_cores` clamps to `[1, compute_cores]`, and
  // `interactive_max_cores = max(olap_max_cores, ceil(compute_cores * 3 / 4))`.
  cfg.worker_threads = 10;
  cfg.max_worker_threads = 50;
  cfg.olap_max_cores = 99;  // Clamped down to `min(64, compute_cores=6) = 6`.
  const ConcurrencyPolicy overridden = ConcurrencyPolicy::Resolve(
      cfg, /*hw_threads=*/8, /*worker_threads_override=*/6,
      /*max_worker_threads_override=*/3);
  EXPECT_EQ(overridden.compute_cores, 6u);
  EXPECT_EQ(overridden.max_threads, 6u);
  EXPECT_EQ(overridden.olap_max_cores, 6u);
  EXPECT_EQ(overridden.interactive_max_cores, 6u);
  EXPECT_EQ(overridden.l0_control_reserved_threads, 3u);

  // Explicit `olap_max_cores = 1` on 8 cores leaves `interactive_max_cores = 6`.
  cfg.worker_threads = 8;
  cfg.max_worker_threads = 0;
  cfg.olap_max_cores = 1;
  const ConcurrencyPolicy strict_olap =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/8);
  EXPECT_EQ(strict_olap.compute_cores, 8u);
  EXPECT_EQ(strict_olap.olap_max_cores, 1u);
  EXPECT_EQ(strict_olap.interactive_max_cores, 6u);

  // Overflow guard: `compute_cores * 8` and `compute_cores * 3 + 3` use 64-bit
  // arithmetic and saturate cleanly without 32-bit wraparound.
  DbConfig overflow_cfg;
  overflow_cfg.worker_threads = 600'000'000u;
  overflow_cfg.max_worker_threads = 0;
  overflow_cfg.olap_max_cores = 0;
  const ConcurrencyPolicy overflow =
      ConcurrencyPolicy::Resolve(overflow_cfg, /*hw_threads=*/8);
  EXPECT_EQ(overflow.compute_cores, 600'000'000u);
  EXPECT_EQ(overflow.max_threads, std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(overflow.olap_max_cores, 300'000'000u);
  EXPECT_EQ(overflow.interactive_max_cores, 450'000'000u);
}

TEST(ResourceSchedulerTest,
     ResourceSchedulerLifecycleMaintenanceAndReconfigureLimits) {
  DbConfig cfg;
  cfg.worker_threads = 2;
  cfg.max_worker_threads = 8;
  cfg.olap_max_cores = 1;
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
  EXPECT_EQ(before_snap.policy.compute_cores, 2u);
  EXPECT_EQ(before_snap.policy.olap_max_cores, 1u);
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
  EXPECT_GT(running_snap.scheduler_stats.live_os_threads, 0u);

  // Manual triggers run serialized against periodic ticks.
  const int gc_before = gc_ticks.load(std::memory_order_acquire);
  const int analyze_before = analyze_ticks.load(std::memory_order_acquire);
  scheduler.RunGcNow();
  scheduler.RunAutoAnalyzeNow();
  EXPECT_GT(gc_ticks.load(std::memory_order_acquire), gc_before);
  EXPECT_GT(analyze_ticks.load(std::memory_order_acquire), analyze_before);

  // Live reconfiguration updates both `ResourceScheduler::policy()` and the
  // underlying `CooperativeScheduler` limits without creating a second pool.
  const ConcurrencyPolicy reconfigured =
      ConcurrencyPolicy::Resolve(cfg, /*hw_threads=*/4,
                                 /*worker_threads_override=*/4,
                                 /*max_worker_threads_override=*/12);
  scheduler.ReconfigureLimits(reconfigured);
  const ResourceSchedulerSnapshot reconf_snap = scheduler.GetSnapshot();
  EXPECT_EQ(reconf_snap.policy.compute_cores, 4u);
  EXPECT_EQ(reconf_snap.policy.max_threads, 12u);
  EXPECT_EQ(reconf_snap.scheduler_stats.compute_cores, 4u);
  EXPECT_EQ(reconf_snap.scheduler_stats.max_threads, 12u);

  // Stop() sets cooperative flags, joins maintenance & scheduler threads, and
  // is safely idempotent.
  scheduler.Stop();
  scheduler.Stop();
  EXPECT_TRUE(scheduler.gc_cancel_flag()->load(std::memory_order_acquire));
  EXPECT_TRUE(
      scheduler.auto_analyze_stop_flag()->load(std::memory_order_acquire));

  const ResourceSchedulerSnapshot stopped_snap = scheduler.GetSnapshot();
  EXPECT_FALSE(stopped_snap.gc_thread_running);
  EXPECT_FALSE(stopped_snap.auto_analyze_thread_running);
  EXPECT_EQ(stopped_snap.scheduler_stats.live_os_threads, 0u);
}

TEST(ResourceSchedulerTest,
     ResourceSchedulerStopDrainsActiveAutoAnalyzeCleanly) {
  DbConfig cfg;
  cfg.worker_threads = 2;
  cfg.max_worker_threads = 8;
  cfg.olap_max_cores = 1;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 5;

  const ConcurrencyPolicy policy = ConcurrencyPolicy::Resolve(cfg, 4);
  ResourceScheduler scheduler(cfg, policy);

  std::atomic<bool> analyze_entered{false};
  std::atomic<bool> analyze_saw_stop{false};

  // Simulate an active `AUTO-ANALYZE` task running on `CooperativeScheduler`
  // at `WorkloadTier::L2_OLAP` that loops until `auto_analyze_stop_flag()` is
  // signaled. Because `ResourceScheduler::Stop()` MUST set the stop flag and
  // join `auto_analyze_thread_` strictly BEFORE stopping `scheduler_`, this
  // task must observe `auto_analyze_stop_flag() == true`, exit promptly, and
  // let `Stop()` return with zero hang or deadlock.
  scheduler.StartMaintenance(nullptr, [&]() {
    analyze_entered.store(true, std::memory_order_release);
    while (
        !scheduler.auto_analyze_stop_flag()->load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    analyze_saw_stop.store(true, std::memory_order_release);
  });

  ASSERT_TRUE(WaitUntil(
      [&]() { return analyze_entered.load(std::memory_order_acquire); }));
  EXPECT_GE(scheduler.scheduler()->GetStats().active_l2_threads, 1u);

  const auto stop_begin = std::chrono::steady_clock::now();
  scheduler.Stop();
  const auto stop_elapsed = std::chrono::steady_clock::now() - stop_begin;

  EXPECT_TRUE(analyze_saw_stop.load(std::memory_order_acquire));
  EXPECT_LT(stop_elapsed, std::chrono::seconds(2));

  const ResourceSchedulerSnapshot snap = scheduler.GetSnapshot();
  EXPECT_FALSE(snap.auto_analyze_thread_running);
  EXPECT_EQ(snap.scheduler_stats.live_os_threads, 0u);
}

TEST(ResourceSchedulerTest,
     ShowOlapMaxCoresAndWorkerThreadsReflectResolvedPolicy) {
  ScopedTempDir tmp("show_gucs_policy");

  // 1. Explicit `worker_threads` and `olap_max_cores`.
  {
    DbConfig cfg;
    cfg.data_dir = (tmp.path / "explicit").string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.worker_threads = 6;
    cfg.olap_max_cores = 2;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    auto show_wt = sess->Execute("SHOW worker_threads");
    ASSERT_TRUE(show_wt.ok()) << show_wt.status().message();
    EXPECT_EQ(show_wt.value().back().rows[0][0].GetText(), "6");

    auto show_olap = sess->Execute("SHOW olap_max_cores");
    ASSERT_TRUE(show_olap.ok()) << show_olap.status().message();
    EXPECT_EQ(show_olap.value().back().rows[0][0].GetText(), "2");

    // Both are `POSTMASTER_RO` and MUST reject `SET` and `RESET` with `55P02`.
    auto set_olap = sess->Execute("SET olap_max_cores = 4");
    ASSERT_FALSE(set_olap.ok());
    EXPECT_EQ(set_olap.status().sql_state(),
              SqlState::CANT_CHANGE_RUNTIME_PARAM);

    auto reset_olap = sess->Execute("RESET olap_max_cores");
    ASSERT_FALSE(reset_olap.ok());
    EXPECT_EQ(reset_olap.status().sql_state(),
              SqlState::CANT_CHANGE_RUNTIME_PARAM);

    auto set_wt = sess->Execute("SET worker_threads = 8");
    ASSERT_FALSE(set_wt.ok());
    EXPECT_EQ(set_wt.status().sql_state(), SqlState::CANT_CHANGE_RUNTIME_PARAM);

    auto reset_wt = sess->Execute("RESET worker_threads");
    ASSERT_FALSE(reset_wt.ok());
    EXPECT_EQ(reset_wt.status().sql_state(),
              SqlState::CANT_CHANGE_RUNTIME_PARAM);
  }

  // 2. Default (`0`) auto-resolved `olap_max_cores` and `worker_threads`.
  {
    DbConfig cfg;
    cfg.data_dir = (tmp.path / "auto").string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.worker_threads = 8;
    cfg.olap_max_cores = 0;  // Auto => max(1, 8 / 2) = 4.

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    auto show_wt = sess->Execute("SHOW worker_threads");
    ASSERT_TRUE(show_wt.ok()) << show_wt.status().message();
    EXPECT_EQ(show_wt.value().back().rows[0][0].GetText(), "8");

    auto show_olap = sess->Execute("SHOW olap_max_cores");
    ASSERT_TRUE(show_olap.ok()) << show_olap.status().message();
    EXPECT_EQ(show_olap.value().back().rows[0][0].GetText(), "4");
  }
}

}  // namespace
}  // namespace rocksql
