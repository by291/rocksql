#pragma once

// =============================================================================
// server/global_runtime_config.hpp — Process-Global Live Runtime Knobs
// =============================================================================
//
// Centralizes the 8 process-global `GLOBAL_ADMIN` runtime tuning knobs shared
// across `Database`, `GucRegistry`, `Session`, `TieredStorageManager`, and
// `AppendOnlyStorageManager`:
//   - Tiered cold-partition `S_patch` re-compaction thresholds
//   - Stage 2C `APPEND_ONLY` (`USING pax`) staging-flush & compaction knobs
//   - Stage 3B PAX time-series codec toggle (with live observer)
//   - Stage 3C Continuous Aggregate refresh cadence (with live observer)
//
// Thread-Safety & Shutdown Invariant:
//   - All knob reads/writes are lock-free `std::atomic` relaxed operations.
//   - `observer_mu_` is a strict leaf mutex guarding only the two observer
//     `std::function` slots; setters copy the callback under `observer_mu_`,
//     release the lock, and invoke the observer strictly OUTSIDE
//     `observer_mu_` to prevent lock-order inversions under TSan.
//   - `Database::~Database()` calls `ClearObservers()` right after
//     `resource_scheduler_->Stop()` and before tearing down `sidecars_` or
//     `resource_scheduler_`.
// =============================================================================

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

#include "common/base/config.hpp"

namespace rocksql {

class GlobalRuntimeConfig {
 public:
  GlobalRuntimeConfig() = default;

  explicit GlobalRuntimeConfig(const DbConfig& cfg) noexcept
      : tiered_patch_compact_rows_(cfg.tiered_patch_compact_rows),
        tiered_patch_compact_bytes_(cfg.tiered_patch_compact_bytes),
        pax_staging_flush_rows_(cfg.pax_staging_flush_rows),
        pax_staging_flush_bytes_(cfg.pax_staging_flush_bytes),
        pax_staging_flush_interval_ms_(cfg.pax_staging_flush_interval_ms),
        pax_compaction_min_segments_(cfg.pax_compaction_min_segments),
        pax_enable_ts_codecs_(cfg.pax_enable_ts_codecs),
        cagg_refresh_interval_ms_(std::clamp<int64_t>(
            cfg.cagg_refresh_interval_ms, 0, kMaxCaggRefreshIntervalMs)) {}

  GlobalRuntimeConfig(const GlobalRuntimeConfig&) = delete;
  GlobalRuntimeConfig& operator=(const GlobalRuntimeConfig&) = delete;
  GlobalRuntimeConfig(GlobalRuntimeConfig&&) = delete;
  GlobalRuntimeConfig& operator=(GlobalRuntimeConfig&&) = delete;

  // --- Observer Registration & Teardown ------------------------------------

  void SetPaxEnableTsCodecsObserver(std::function<void(bool)> fn) {
    std::lock_guard<std::mutex> lk(observer_mu_);
    on_pax_enable_ts_codecs_changed_ = std::move(fn);
  }

  void SetCaggRefreshIntervalObserver(std::function<void(uint64_t)> fn) {
    std::lock_guard<std::mutex> lk(observer_mu_);
    on_cagg_refresh_interval_changed_ = std::move(fn);
  }

  void ClearObservers() {
    std::lock_guard<std::mutex> lk(observer_mu_);
    on_pax_enable_ts_codecs_changed_ = nullptr;
    on_cagg_refresh_interval_changed_ = nullptr;
  }

  // --- Tiered Cold-Partition `S_patch` Compaction Thresholds ---------------

  [[nodiscard]] uint64_t tiered_patch_compact_rows() const noexcept {
    return tiered_patch_compact_rows_.load(std::memory_order_relaxed);
  }
  void SetTieredPatchCompactRows(uint64_t rows) noexcept {
    tiered_patch_compact_rows_.store(rows, std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t tiered_patch_compact_bytes() const noexcept {
    return tiered_patch_compact_bytes_.load(std::memory_order_relaxed);
  }
  void SetTieredPatchCompactBytes(uint64_t bytes) noexcept {
    tiered_patch_compact_bytes_.store(bytes, std::memory_order_relaxed);
  }

  // --- Stage 2C `APPEND_ONLY` (`USING pax`) Thresholds ---------------------

  [[nodiscard]] uint64_t pax_staging_flush_rows() const noexcept {
    return pax_staging_flush_rows_.load(std::memory_order_relaxed);
  }
  void SetPaxStagingFlushRows(uint64_t rows) noexcept {
    pax_staging_flush_rows_.store(rows, std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t pax_staging_flush_bytes() const noexcept {
    return pax_staging_flush_bytes_.load(std::memory_order_relaxed);
  }
  void SetPaxStagingFlushBytes(uint64_t bytes) noexcept {
    pax_staging_flush_bytes_.store(bytes, std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t pax_staging_flush_interval_ms() const noexcept {
    return pax_staging_flush_interval_ms_.load(std::memory_order_relaxed);
  }
  void SetPaxStagingFlushIntervalMs(uint64_t ms) noexcept {
    pax_staging_flush_interval_ms_.store(ms, std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t pax_compaction_min_segments() const noexcept {
    return pax_compaction_min_segments_.load(std::memory_order_relaxed);
  }
  void SetPaxCompactionMinSegments(uint64_t min_segs) noexcept {
    pax_compaction_min_segments_.store(min_segs, std::memory_order_relaxed);
  }

  // --- Stage 3B PAX Time-Series Codec Toggle -------------------------------

  [[nodiscard]] bool pax_enable_ts_codecs() const noexcept {
    return pax_enable_ts_codecs_.load(std::memory_order_relaxed);
  }
  void SetPaxEnableTsCodecs(bool enabled) {
    pax_enable_ts_codecs_.store(enabled, std::memory_order_relaxed);

    // Copy and invoke observer strictly outside `observer_mu_`.
    std::function<void(bool)> obs;
    {
      std::lock_guard<std::mutex> lk(observer_mu_);
      obs = on_pax_enable_ts_codecs_changed_;
    }
    if (obs) {
      obs(enabled);
    }
  }

  // --- Stage 3C Continuous Aggregate Refresh Interval ----------------------

  [[nodiscard]] int64_t cagg_refresh_interval_ms() const noexcept {
    return cagg_refresh_interval_ms_.load(std::memory_order_relaxed);
  }
  void SetCaggRefreshIntervalMs(int64_t interval_ms) {
    const int64_t clamped =
        std::clamp<int64_t>(interval_ms, 0, kMaxCaggRefreshIntervalMs);
    cagg_refresh_interval_ms_.store(clamped, std::memory_order_relaxed);

    // Copy and invoke observer strictly outside `observer_mu_`.
    std::function<void(uint64_t)> obs;
    {
      std::lock_guard<std::mutex> lk(observer_mu_);
      obs = on_cagg_refresh_interval_changed_;
    }
    if (obs) {
      obs(static_cast<uint64_t>(clamped));
    }
  }

 private:
  std::atomic<uint64_t> tiered_patch_compact_rows_{
      kDefaultTieredPatchCompactRows};
  std::atomic<uint64_t> tiered_patch_compact_bytes_{
      kDefaultTieredPatchCompactBytes};
  std::atomic<uint64_t> pax_staging_flush_rows_{kDefaultPaxStagingFlushRows};
  std::atomic<uint64_t> pax_staging_flush_bytes_{kDefaultPaxStagingFlushBytes};
  std::atomic<uint64_t> pax_staging_flush_interval_ms_{
      kDefaultPaxStagingFlushIntervalMs};
  std::atomic<uint64_t> pax_compaction_min_segments_{
      kDefaultPaxCompactionMinSegments};
  std::atomic<bool> pax_enable_ts_codecs_{kDefaultPaxEnableTsCodecs};
  std::atomic<int64_t> cagg_refresh_interval_ms_{0};

  // Strict leaf mutex protecting observer slots only (never held across
  // observer invocation).
  mutable std::mutex observer_mu_;
  std::function<void(bool)> on_pax_enable_ts_codecs_changed_;
  std::function<void(uint64_t)> on_cagg_refresh_interval_changed_;
};

}  // namespace rocksql
