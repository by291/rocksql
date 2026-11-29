#pragma once

// =============================================================================
// txn/active_txn_registry.hpp — Active Snapshot Registry & GC Watermark Bridge
// =============================================================================
//
// Shared internal state tracking active transactions' `read_ts` values safely
// across `TxnManager` and `Transaction` lifetimes and continuously publishing
// `GcState::live_safe_gc_ts` under `mu`.
// =============================================================================

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "txn/mvcc_gc.hpp"

namespace rocksql::detail {

// Tracks active transactions' `read_ts` values safely across `TxnManager` and
// `Transaction` lifetimes, and continuously publishes `GcState::live_safe_gc_ts`
// under `mu`.
//
// Concurrency Proof (No Overshoot):
//   Every `TxnManager::Begin()` acquires `mu`, loads `watermark_->VisibleTs()`,
//   inserts `(txn_id, read_ts)` into `active_read_ts`, and updates
//   `latest_global_ts`. Every watermark publication (`PublishWatermarkLocked()`)
//   runs under the exact same `mu` using `min(latest_global_ts,
//   active_read_ts...)` where `latest_global_ts <= watermark_->VisibleTs()` by
//   invariant:
//     1. Any active reader that entered `mu` before `PublishWatermarkLocked()`
//        is already present in `active_read_ts`, so `live_safe_gc_ts <= read_ts`.
//     2. Any future `Begin()` entering `mu` after `PublishWatermarkLocked()`
//        releases `mu` observes `VisibleTs() >= latest_global_ts >=
//        live_safe_gc_ts` (mutex unlock->lock happens-before).
//   Consequently, `live_safe_gc_ts` can never overshoot any active or future
//   snapshot, and `ActiveTxnRegistry` holds only `std::shared_ptr<GcState>`
//   (no raw pointer back to `TxnManager`) so `~Transaction()` remains safe
//   regardless of destruction order.
struct ActiveTxnRegistry {
  std::mutex mu;
  std::unordered_map<uint64_t, uint64_t> active_read_ts;
  uint64_t latest_global_ts = 0;
  std::shared_ptr<GcState> gc_state;

  // Computes `min(latest_global_ts, active_read_ts...)` and publishes it to
  // `gc_state->live_safe_gc_ts` with `release` semantics while `mu` is held.
  // Pairs with `acquire` loads in `GcState::EffectiveSafeGcTs()`.
  void PublishWatermarkLocked() noexcept {
    if (!gc_state) {
      return;
    }

    uint64_t oldest = latest_global_ts;
    for (const auto& [txn_id, read_ts] : active_read_ts) {
      (void)txn_id;
      oldest = std::min(oldest, read_ts);
    }

    gc_state->live_safe_gc_ts.store(oldest, std::memory_order_release);
  }

  void Initialize(uint64_t recovered_ts, std::shared_ptr<GcState> state) {
    std::lock_guard<std::mutex> lock(mu);
    gc_state = std::move(state);
    latest_global_ts = recovered_ts;
    PublishWatermarkLocked();
  }

  void Unregister(uint64_t txn_id) {
    std::lock_guard<std::mutex> lock(mu);
    active_read_ts.erase(txn_id);
    PublishWatermarkLocked();
  }

  void OnCommit(uint64_t txn_id, uint64_t commit_ts) {
    std::lock_guard<std::mutex> lock(mu);
    latest_global_ts = std::max(latest_global_ts, commit_ts);
    active_read_ts.erase(txn_id);
    PublishWatermarkLocked();
  }

  void OnExternalCommit(uint64_t commit_ts) {
    std::lock_guard<std::mutex> lock(mu);
    latest_global_ts = std::max(latest_global_ts, commit_ts);
    PublishWatermarkLocked();
  }
};

}  // namespace rocksql::detail
