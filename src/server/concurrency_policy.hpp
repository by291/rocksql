#pragma once

// =============================================================================
// server/concurrency_policy.hpp — Single Source of Truth for Concurrency Sizing
// =============================================================================
//
// Consolidates every worker-pool, intra-query parallel executor, OLAP admission
// gate, and background maintenance sizing formula into one deterministic,
// overflow-safe policy struct shared across:
//   - `Database` / `ResourceScheduler` (pool sizing + OLAP gate + maintenance)
//   - `WorkerPool` (core, max, and reserved-high thread ceilings)
//   - `PgServer` (per-server worker-thread overrides + pre-Start reporting)
//
// Sizing Rules:
//   1. `core_worker_threads`: explicit override > `cfg.worker_threads` >
//      `max(4, hw_threads)`.
//   2. `max_worker_threads`: explicit override > `cfg.max_worker_threads`
//      (clamped `>= core_worker_threads`) > `min(max(core * 8, 64), UINT32_MAX)`.
//      Multiplication uses `uint64_t` so large `core_worker_threads` values
//      saturate cleanly to `UINT32_MAX` without `uint32_t` wraparound.
//   3. `reserved_high_threads`: `max(2, core_worker_threads / 2)`.
//   4. `parallel_query_threads`: `clamp(cfg.parallel_query_threads, 1, 64)`
//      when non-zero, else `clamp(hw_threads == 0 ? 4 : hw_threads, 2, 8)`.
//   5. `max_concurrent_olap`: `cfg.max_concurrent_olap_queries` when non-zero,
//      else `max(1, core_worker_threads / 2)` so at least half of core compute
//      threads stay immediately available for OLTP.
//   6. `max_olap_waiters`: `max(4, max_worker_threads / 4)` so OLAP bursts
//      fail fast with `53300` instead of saturating all `max_worker_threads`.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <limits>
#include <thread>

#include "common/config.hpp"

namespace rocksql {

struct ConcurrencyPolicy {
  uint32_t core_worker_threads = 4;
  uint32_t max_worker_threads = 64;
  uint32_t reserved_high_threads = 2;
  uint32_t max_queued_tasks = 4096;
  uint64_t worker_idle_shrink_ms = 30'000;

  uint32_t parallel_query_threads = 4;
  uint32_t max_concurrent_olap = 2;
  uint32_t max_olap_waiters = 16;

  uint64_t gc_interval_ms = 30'000;
  uint64_t auto_analyze_interval_ms = 0;

  // Resolves baseline compute threads (`0` => `max(4, hw_threads)`).
  [[nodiscard]] static uint32_t ResolveCoreWorkerThreads(
      uint32_t requested, uint32_t hw_threads = 0) noexcept {
    if (requested > 0) {
      return requested;
    }
    const uint32_t eff_hw =
        (hw_threads > 0) ? hw_threads : std::thread::hardware_concurrency();
    return std::max<uint32_t>(4u, eff_hw);
  }

  // Resolves hard ceiling on general worker threads (`core + compensation`).
  // Clamps explicit values to `>= core_threads` and saturates auto-scaled
  // `core_threads * 8` to `UINT32_MAX` using 64-bit arithmetic.
  [[nodiscard]] static uint32_t ResolveMaxWorkerThreads(
      uint32_t requested, uint32_t core_threads) noexcept {
    if (requested > 0) {
      return std::max(requested, core_threads);
    }
    const uint64_t scaled = uint64_t{core_threads} * 8u;
    return static_cast<uint32_t>(std::min<uint64_t>(
        std::max<uint64_t>(scaled, 64u), std::numeric_limits<uint32_t>::max()));
  }

  // Resolves lazily spawned `Priority::HIGH` reserved threads
  // (`0` => `max(2, core_threads / 2)`).
  [[nodiscard]] static uint32_t ResolveReservedHighThreads(
      uint32_t requested, uint32_t core_threads) noexcept {
    if (requested > 0) {
      return requested;
    }
    return std::max<uint32_t>(2u, core_threads / 2u);
  }

  // Resolves all effective concurrency and maintenance parameters from
  // `DbConfig` plus optional `PgServer` worker-thread overrides (`0` = inherit
  // from `cfg` or hardware default).
  [[nodiscard]] static ConcurrencyPolicy Resolve(
      const DbConfig& cfg, uint32_t hw_threads = 0,
      uint32_t worker_threads_override = 0,
      uint32_t max_worker_threads_override = 0) noexcept {
    const uint32_t eff_hw =
        (hw_threads > 0) ? hw_threads : std::thread::hardware_concurrency();

    ConcurrencyPolicy policy;

    const uint32_t req_core = (worker_threads_override > 0)
                                  ? worker_threads_override
                                  : cfg.worker_threads;
    policy.core_worker_threads = ResolveCoreWorkerThreads(req_core, eff_hw);

    const uint32_t req_max = (max_worker_threads_override > 0)
                                 ? max_worker_threads_override
                                 : cfg.max_worker_threads;
    policy.max_worker_threads =
        ResolveMaxWorkerThreads(req_max, policy.core_worker_threads);

    policy.reserved_high_threads =
        ResolveReservedHighThreads(0, policy.core_worker_threads);

    if (cfg.parallel_query_threads > 0) {
      policy.parallel_query_threads =
          std::clamp<uint32_t>(cfg.parallel_query_threads, 1u, 64u);
    } else {
      policy.parallel_query_threads =
          std::clamp<uint32_t>(eff_hw == 0 ? 4u : eff_hw, 2u, 8u);
    }

    policy.max_concurrent_olap =
        (cfg.max_concurrent_olap_queries > 0)
            ? std::min(cfg.max_concurrent_olap_queries,
                       kMaxConcurrentOlapQueriesCeiling)
            : std::max<uint32_t>(1u, policy.core_worker_threads / 2u);

    policy.max_olap_waiters =
        std::max<uint32_t>(4u, policy.max_worker_threads / 4u);

    policy.gc_interval_ms = cfg.gc_interval_ms;
    policy.auto_analyze_interval_ms = cfg.auto_analyze_interval_ms;

    return policy;
  }
};

}  // namespace rocksql
