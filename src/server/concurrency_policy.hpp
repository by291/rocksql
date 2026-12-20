#pragma once

// =============================================================================
// server/concurrency_policy.hpp — Single Source of Truth for Concurrency Sizing
// =============================================================================
//
// Consolidates every `CooperativeScheduler` core budget, elastic thread cap,
// MLFQ tier ceiling, and background maintenance interval into one
// deterministic, overflow-safe policy struct shared across:
//   - `Database` / `ResourceScheduler` (unified `CooperativeScheduler` sizing
//     + periodic MVCC GC & `AUTO-ANALYZE` loops)
//   - `PgServer` (per-server worker-thread overrides + pre-Start reporting)
//   - `GucRegistry` (`POSTMASTER_RO` `SHOW worker_threads` / `SHOW olap_max_cores`)
//
// Sizing Rules:
//   1. `compute_cores`: explicit override > `cfg.worker_threads` >
//      `max(4, hw_threads)`.
//   2. `max_threads`: explicit override > `cfg.max_worker_threads`
//      (clamped `>= compute_cores`) > `min(max(compute_cores * 8, 64), UINT32_MAX)`.
//      Multiplication uses `uint64_t` so large `compute_cores` values saturate
//      cleanly to `UINT32_MAX` without `uint32_t` wraparound.
//   3. `olap_max_cores`: `clamp(cfg.olap_max_cores, 1, compute_cores)` when
//      non-zero (capped by `kMaxOlapMaxCoresCeiling`), else
//      `max(1, compute_cores / 2)` so at least 50% of `compute_cores` stay
//      immediately available for `L0_OLTP` / `L0_TXN_CONTROL`.
//   4. `interactive_max_cores`: `clamp(max(olap_max_cores, ceil(compute_cores * 3 / 4)),
//      olap_max_cores, compute_cores)` using 64-bit arithmetic.
//   5. `l0_control_reserved_threads`: `max(2, compute_cores / 2)` isolated
//      headroom slots for `WorkloadTier::L0_TXN_CONTROL` when general workers
//      are saturated.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <limits>
#include <thread>

#include "common/base/config.hpp"

namespace rocksql {

struct ConcurrencyPolicy {
  uint32_t compute_cores = 4;
  uint32_t max_threads = 64;
  uint32_t olap_max_cores = 2;
  uint32_t interactive_max_cores = 3;
  uint32_t l0_control_reserved_threads = 2;
  uint32_t max_queued_tasks = 4096;
  uint64_t worker_idle_shrink_ms = 30'000;

  uint64_t gc_interval_ms = 30'000;
  uint64_t auto_analyze_interval_ms = 0;
  uint64_t partition_maintenance_interval_ms = 0;
  uint64_t append_only_maintenance_interval_ms = 0;
  uint64_t cagg_refresh_interval_ms = 0;

  // Resolves baseline concurrent compute cores (`0` => `max(4, hw_threads)`).
  [[nodiscard]] static uint32_t ResolveComputeCores(
      uint32_t requested, uint32_t hw_threads = 0) noexcept {
    if (requested > 0) {
      return requested;
    }
    const uint32_t eff_hw =
        (hw_threads > 0) ? hw_threads : std::thread::hardware_concurrency();
    return std::max<uint32_t>(4u, eff_hw);
  }

  // Resolves hard ceiling on general OS threads (`compute_cores + compensation`).
  // Clamps explicit values to `>= compute_cores` and saturates auto-scaled
  // `compute_cores * 8` to `UINT32_MAX` using 64-bit arithmetic.
  [[nodiscard]] static uint32_t ResolveMaxThreads(
      uint32_t requested, uint32_t compute_cores) noexcept {
    if (requested > 0) {
      return std::max(requested, compute_cores);
    }
    const uint64_t scaled = uint64_t{compute_cores} * 8u;
    return static_cast<uint32_t>(std::min<uint64_t>(
        std::max<uint64_t>(scaled, 64u), std::numeric_limits<uint32_t>::max()));
  }

  // Resolves hard `WorkloadTier::L2_OLAP` core budget:
  //   - `requested == 0`: `max(1, compute_cores / 2)`
  //   - `requested > 0`: `clamp(min(requested, kMaxOlapMaxCoresCeiling), 1, compute_cores)`
  [[nodiscard]] static uint32_t ResolveOlapMaxCores(
      uint32_t requested, uint32_t compute_cores) noexcept {
    const uint32_t eff_cores = std::max<uint32_t>(1u, compute_cores);
    if (requested > 0) {
      const uint32_t bounded = std::min(requested, kMaxOlapMaxCoresCeiling);
      return std::clamp<uint32_t>(bounded, 1u, eff_cores);
    }
    return std::max<uint32_t>(1u, eff_cores / 2u);
  }

  // Resolves combined `L1_INTERACTIVE + L2_OLAP` core ceiling:
  // `clamp(max(olap_max_cores, ceil(compute_cores * 3 / 4)), olap_max_cores, compute_cores)`.
  [[nodiscard]] static uint32_t ResolveInteractiveMaxCores(
      uint32_t olap_max_cores, uint32_t compute_cores) noexcept {
    const uint32_t eff_cores = std::max<uint32_t>(1u, compute_cores);
    const uint32_t eff_olap =
        std::clamp<uint32_t>(olap_max_cores, 1u, eff_cores);
    const uint64_t three_quarters = (uint64_t{eff_cores} * 3u + 3u) / 4u;
    const uint32_t target =
        static_cast<uint32_t>(std::min<uint64_t>(three_quarters, eff_cores));
    return std::clamp<uint32_t>(std::max(eff_olap, target), eff_olap,
                                eff_cores);
  }

  // Resolves lazily spawned `L0_TXN_CONTROL` reserved headroom slots
  // (`0` => `max(2, compute_cores / 2)`).
  [[nodiscard]] static uint32_t ResolveL0ControlReservedThreads(
      uint32_t requested, uint32_t compute_cores) noexcept {
    if (requested > 0) {
      return requested;
    }
    return std::max<uint32_t>(2u, compute_cores / 2u);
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

    const uint32_t req_cores = (worker_threads_override > 0)
                                   ? worker_threads_override
                                   : cfg.worker_threads;
    policy.compute_cores = ResolveComputeCores(req_cores, eff_hw);

    const uint32_t req_max = (max_worker_threads_override > 0)
                                 ? max_worker_threads_override
                                 : cfg.max_worker_threads;
    policy.max_threads = ResolveMaxThreads(req_max, policy.compute_cores);

    policy.olap_max_cores =
        ResolveOlapMaxCores(cfg.olap_max_cores, policy.compute_cores);
    policy.interactive_max_cores =
        ResolveInteractiveMaxCores(policy.olap_max_cores, policy.compute_cores);
    policy.l0_control_reserved_threads =
        ResolveL0ControlReservedThreads(0, policy.compute_cores);

    policy.gc_interval_ms = cfg.gc_interval_ms;
    policy.auto_analyze_interval_ms = cfg.auto_analyze_interval_ms;
    policy.partition_maintenance_interval_ms =
        cfg.partition_maintenance_interval_ms;
    policy.append_only_maintenance_interval_ms =
        cfg.append_only_maintenance_interval_ms;
    policy.cagg_refresh_interval_ms =
        (cfg.cagg_refresh_interval_ms > 0)
            ? static_cast<uint64_t>(cfg.cagg_refresh_interval_ms)
            : 0u;

    return policy;
  }
};

}  // namespace rocksql
