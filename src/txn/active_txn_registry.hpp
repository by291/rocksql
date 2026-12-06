#pragma once

// =============================================================================
// txn/active_txn_registry.hpp — 64-Shard Active Snapshot Registry & GC Bridge
// =============================================================================
//
// Tracks active transactions' `read_ts` values across 64 cache-line-aligned
// shards (`txn_id` hashed) and maintains `GcState::live_safe_gc_ts` in O(1)
// (`64` atomic loads) with zero global mutex contention on OLTP hot paths.
//
// Concurrency Proof 1 — Strict No-Overshoot (Dekker `seq_cst` Total Order):
//   Let `CommitWatermarkTracker::CompleteLocked()` publish `visible_ts_` with
//   `seq_cst` (`B1`) BEFORE `OnCommit()` / `OnExternalCommit()` advances
//   `latest_global_ts` with `seq_cst` (`B2`), and let `PublishWatermark()`
//   load `cap_ts = latest_global_ts.load(seq_cst)` (`B2'`) STRICTLY BEFORE
//   scanning all 64 `shards[i].min_read_ts.load(seq_cst)` (`B3`) and storing
//   `live_safe_gc_ts.store(oldest, release)` (`B4`).
//
//   In `RegisterWithSampler(txn_id, sample_visible_ts)`:
//     - Step A1: Sample lower-bound `pre_ts = sample_visible_ts()` (`seq_cst`).
//     - Step A2: Pre-pin `s.min_read_ts.store(min(prev_min, pre_ts), seq_cst)`.
//     - Step A3: Sample final `read_ts = sample_visible_ts()` (`seq_cst`).
//     - Step A4: Insert `(txn_id, read_ts)` into `s.active_read_ts` /
//                `s.read_ts_counts` and store exact `s.min_read_ts` (`seq_cst`).
//
//   By total order `S` of `seq_cst` operations:
//     - Case 1 (`A2 < B3`): Publisher observes `shards[s].min_read_ts <= pre_ts`
//       (or `<= read_ts` if `A4` ran). Because `VisibleTs()` is monotonic,
//       `pre_ts <= read_ts`, so `oldest <= read_ts`.
//     - Case 2 (`B3 < A2`): Then `B1 <= B2 <= B2' < B3 < A2 < A3`, so `A3`
//       observes `read_ts >= cap_ts >= oldest`.
//   In BOTH cases, `live_safe_gc_ts <= read_ts` holds unconditionally on both
//   ARM64 and x86-64.
//
// Concurrency Proof 2 — Zero Permanently Stuck Watermark (Dirty Handshake):
//   Under a steady OLAP query pinning `live_safe_gc_ts`, concurrent OLTP
//   `BeginStatement` / `OnCommit` / `Unregister` calls whose shard minimum
//   cannot affect `live_safe_gc_ts` skip `publish_mu` after a single `seq_cst`
//   check (`publish_in_flight == 0`). If a publisher IS mid-flight
//   (`publish_in_flight > 0`), the skipper sets `publish_dirty = true`
//   (`seq_cst`) and re-checks `publish_in_flight == 0` so either the in-flight
//   publisher re-scans or the skipper publishes once it drains — guaranteeing
//   `live_safe_gc_ts` can never remain permanently stale when idle.
//
// Lock Hierarchy:
//   `Shard[i].mu` and `publish_mu` are NEVER nested with each other; both are
//   strict leaf locks below `SsiManager::graph_mu_`.
// =============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "txn/mvcc_gc.hpp"

namespace rocksql::detail {

struct ActiveTxnRegistry {
  static constexpr size_t kNumShards = 64;
  static constexpr uint64_t kMaxTs = std::numeric_limits<uint64_t>::max();

  struct alignas(64) Shard {
    mutable std::mutex mu;
    std::unordered_map<uint64_t, uint64_t> active_read_ts;
    // Ordered multiset (`pin_ts -> count`) for O(1) per-shard minimum via
    // `begin()->first` without scanning `active_read_ts`.
    std::map<uint64_t, uint32_t> read_ts_counts;
    alignas(64) std::atomic<uint64_t> min_read_ts{kMaxTs};
  };

  std::array<Shard, kNumShards> shards;
  alignas(64) std::atomic<uint64_t> latest_global_ts{0};
  alignas(64) std::atomic<size_t> active_count{0};
  alignas(64) std::atomic<uint32_t> publish_in_flight{0};
  alignas(64) std::atomic<bool> publish_dirty{false};
  std::mutex publish_mu;
  std::shared_ptr<GcState> gc_state;

  [[nodiscard]] static size_t ShardIndex(uint64_t txn_id) noexcept {
    return static_cast<size_t>((txn_id ^ (txn_id >> 6)) & (kNumShards - 1));
  }

  // Monotonically advances `latest_global_ts` to `max(cur, ts)` with `seq_cst`
  // ordering, returning `{advanced, old_value}`.
  std::pair<bool, uint64_t> AdvanceLatestGlobalTs(uint64_t ts) noexcept {
    uint64_t cur = latest_global_ts.load(std::memory_order_seq_cst);
    while (ts > cur) {
      if (latest_global_ts.compare_exchange_weak(
              cur, ts, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
        return {true, cur};
      }
    }
    return {false, cur};
  }

  // Computes `min(latest_global_ts, shards[0..63].min_read_ts)` under
  // `publish_mu` using `seq_cst` loads and publishes it into
  // `gc_state->live_safe_gc_ts`. Loops while `publish_dirty` is raised by
  // concurrent fast-path skippers so no watermark advance can ever be lost.
  void PublishWatermark() noexcept {
    if (!gc_state) {
      return;
    }

    std::lock_guard<std::mutex> pub_lock(publish_mu);
    publish_in_flight.fetch_add(1, std::memory_order_seq_cst);

    while (true) {
      publish_dirty.store(false, std::memory_order_seq_cst);

      // Step B2 -> B3: Load `latest_global_ts` STRICTLY BEFORE scanning the 64
      // shard minimums (`seq_cst` total order paired with `RegisterWithSampler`
      // Steps A2 -> A3).
      uint64_t oldest = latest_global_ts.load(std::memory_order_seq_cst);
      for (const Shard& s : shards) {
        oldest = std::min(oldest, s.min_read_ts.load(std::memory_order_seq_cst));
      }

      gc_state->live_safe_gc_ts.store(oldest, std::memory_order_seq_cst);

      if (publish_dirty.load(std::memory_order_seq_cst)) {
        continue;
      }

      publish_in_flight.fetch_sub(1, std::memory_order_seq_cst);
      if (publish_dirty.exchange(false, std::memory_order_seq_cst)) {
        publish_in_flight.fetch_add(1, std::memory_order_seq_cst);
        continue;
      }
      break;
    }
  }

  // Fast-path watermark publication gate: checks `publish_in_flight` (`seq_cst`)
  // STRICTLY BEFORE loading `live_safe_gc_ts`.
  //
  // Why this order is mandatory (Zero Permanently Stuck Watermark Proof):
  //   - If a publisher IS in flight (`publish_in_flight != 0`), `live_safe_gc_ts`
  //     may still reflect a pre-publish value while the publisher has already
  //     scanned an older state. Raising `publish_dirty = true` (`seq_cst`) and
  //     re-checking `publish_in_flight == 0` guarantees either the in-flight
  //     publisher loops and re-scans our `seq_cst` state updates or this caller
  //     publishes after the in-flight publisher exits.
  //   - If `publish_in_flight == 0` (`seq_cst`), every completed publisher has
  //     already stored `live_safe_gc_ts` (`seq_cst`) before decrementing
  //     `publish_in_flight`, and any publisher starting later is guaranteed to
  //     observe our prior `seq_cst` updates to `latest_global_ts` and
  //     `shards[i].min_read_ts`. Thus `needs_publish_fn(cur_gc_ts)` evaluates
  //     against an exact, non-stale watermark while keeping the OLAP-pinned
  //     fast path lock-free (zero `publish_mu` / `publish_dirty` writes).
  template <typename NeedsPublishFn>
  void MaybePublishWatermark(const NeedsPublishFn& needs_publish_fn) noexcept {
    if (!gc_state) {
      return;
    }

    if (publish_in_flight.load(std::memory_order_seq_cst) != 0) {
      publish_dirty.store(true, std::memory_order_seq_cst);
      if (publish_in_flight.load(std::memory_order_seq_cst) == 0 &&
          publish_dirty.exchange(false, std::memory_order_seq_cst)) {
        PublishWatermark();
      }
      return;
    }

    const uint64_t cur_gc_ts =
        gc_state->live_safe_gc_ts.load(std::memory_order_seq_cst);
    if (needs_publish_fn(cur_gc_ts)) {
      PublishWatermark();
    }
  }

  void Initialize(uint64_t recovered_ts, std::shared_ptr<GcState> state) {
    gc_state = std::move(state);
    latest_global_ts.store(recovered_ts, std::memory_order_seq_cst);
    PublishWatermark();
  }

  // Registers a brand-new transaction on its shard using the 2-step Dekker
  // `seq_cst` pre-pin (`A1..A4`) without acquiring `publish_mu` on the common
  // path. If Step A2's transient `pre_ts` lowered `s.min_read_ts` below Step
  // A4's final shard minimum (because a concurrent commit advanced `VisibleTs`
  // between A1 and A3) or `AdvanceLatestGlobalTs(read_ts)` advanced the global
  // watermark, runs `MaybePublishWatermark` so a concurrent publisher that
  // observed the transient pre-pin can never leave `live_safe_gc_ts` wedged.
  template <typename SamplerFn>
  [[nodiscard]] uint64_t RegisterWithSampler(
      uint64_t txn_id, const SamplerFn& sample_visible_ts) {
    Shard& s = shards[ShardIndex(txn_id)];
    uint64_t read_ts = 0;
    uint64_t pinned_pre = kMaxTs;
    bool dropped_transient_pin = false;
    {
      std::lock_guard<std::mutex> lock(s.mu);
      const uint64_t prev_min = s.min_read_ts.load(std::memory_order_relaxed);

      // Dekker A1 -> A2: Pre-pin a conservative lower bound (`<= read_ts`)
      // with `seq_cst` BEFORE sampling the final snapshot timestamp.
      const uint64_t pre_ts = sample_visible_ts();
      pinned_pre = std::min(prev_min, pre_ts);
      s.min_read_ts.store(pinned_pre, std::memory_order_seq_cst);

      // Dekker A3: Sample actual snapshot timestamp (`seq_cst`).
      read_ts = sample_visible_ts();

      const auto [it, inserted] = s.active_read_ts.emplace(txn_id, read_ts);
      if (inserted) {
        ++s.read_ts_counts[read_ts];
        active_count.fetch_add(1, std::memory_order_seq_cst);
      } else {
        if (it->second != read_ts) {
          if (const auto c_it = s.read_ts_counts.find(it->second);
              c_it != s.read_ts_counts.end()) {
            if (--c_it->second == 0) {
              s.read_ts_counts.erase(c_it);
            }
          }
          it->second = read_ts;
          ++s.read_ts_counts[read_ts];
        }
      }

      // Dekker A4: Publish exact shard minimum (`seq_cst`).
      const uint64_t new_shard_min = s.read_ts_counts.begin()->first;
      s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
      dropped_transient_pin =
          (pinned_pre < prev_min && pinned_pre < new_shard_min);
    }

    const auto [latest_advanced, old_latest] = AdvanceLatestGlobalTs(read_ts);
    if (dropped_transient_pin || latest_advanced) {
      MaybePublishWatermark([&](uint64_t cur_gc_ts) noexcept {
        const bool pin_affected =
            dropped_transient_pin && (pinned_pre <= cur_gc_ts);
        const bool latest_affected =
            latest_advanced && (cur_gc_ts == old_latest);
        return pin_affected || latest_affected;
      });
    }
    return read_ts;
  }

  // Updates an active transaction's pinned read timestamp (called on
  // `BeginStatement` in `READ COMMITTED`, `SetTransactionCharacteristics`, and
  // `AcquireSafeSnapshot`), touching only its single shard and skipping
  // `publish_mu` when another shard holds a strictly older snapshot.
  void UpdateReadTs(uint64_t txn_id, uint64_t new_read_ts,
                    uint64_t effective_pin_ts) {
    Shard& s = shards[ShardIndex(txn_id)];
    uint64_t old_shard_min = kMaxTs;
    uint64_t new_shard_min = kMaxTs;
    {
      std::lock_guard<std::mutex> lock(s.mu);
      old_shard_min = s.min_read_ts.load(std::memory_order_relaxed);

      const auto it = s.active_read_ts.find(txn_id);
      if (it == s.active_read_ts.end()) {
        s.active_read_ts.emplace(txn_id, effective_pin_ts);
        ++s.read_ts_counts[effective_pin_ts];
        active_count.fetch_add(1, std::memory_order_seq_cst);
      } else if (it->second != effective_pin_ts) {
        if (const auto c_it = s.read_ts_counts.find(it->second);
            c_it != s.read_ts_counts.end()) {
          if (--c_it->second == 0) {
            s.read_ts_counts.erase(c_it);
          }
        }
        it->second = effective_pin_ts;
        ++s.read_ts_counts[effective_pin_ts];
      }

      new_shard_min = s.read_ts_counts.begin()->first;
      s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
    }

    const auto [latest_advanced, old_latest] =
        AdvanceLatestGlobalTs(new_read_ts);
    MaybePublishWatermark([&](uint64_t cur_gc_ts) noexcept {
      const bool min_affected =
          (new_shard_min != old_shard_min) &&
          (old_shard_min <= cur_gc_ts || new_shard_min < cur_gc_ts);
      const bool latest_affected = latest_advanced && (cur_gc_ts == old_latest);
      return min_affected || latest_affected;
    });
  }

  void Unregister(uint64_t txn_id) {
    Shard& s = shards[ShardIndex(txn_id)];
    uint64_t old_shard_min = kMaxTs;
    uint64_t new_shard_min = kMaxTs;
    bool removed = false;
    {
      std::lock_guard<std::mutex> lock(s.mu);
      old_shard_min = s.min_read_ts.load(std::memory_order_relaxed);
      if (const auto it = s.active_read_ts.find(txn_id);
          it != s.active_read_ts.end()) {
        if (const auto c_it = s.read_ts_counts.find(it->second);
            c_it != s.read_ts_counts.end()) {
          if (--c_it->second == 0) {
            s.read_ts_counts.erase(c_it);
          }
        }
        s.active_read_ts.erase(it);
        active_count.fetch_sub(1, std::memory_order_seq_cst);
        removed = true;
      }
      new_shard_min =
          s.read_ts_counts.empty() ? kMaxTs : s.read_ts_counts.begin()->first;
      s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
    }

    if (!removed) {
      return;
    }

    MaybePublishWatermark([&](uint64_t cur_gc_ts) noexcept {
      return (new_shard_min != old_shard_min) && (old_shard_min <= cur_gc_ts);
    });
  }

  void OnCommit(uint64_t txn_id, uint64_t commit_ts) {
    const auto [latest_advanced, old_latest] = AdvanceLatestGlobalTs(commit_ts);

    Shard& s = shards[ShardIndex(txn_id)];
    uint64_t old_shard_min = kMaxTs;
    uint64_t new_shard_min = kMaxTs;
    {
      std::lock_guard<std::mutex> lock(s.mu);
      old_shard_min = s.min_read_ts.load(std::memory_order_relaxed);
      if (const auto it = s.active_read_ts.find(txn_id);
          it != s.active_read_ts.end()) {
        if (const auto c_it = s.read_ts_counts.find(it->second);
            c_it != s.read_ts_counts.end()) {
          if (--c_it->second == 0) {
            s.read_ts_counts.erase(c_it);
          }
        }
        s.active_read_ts.erase(it);
        active_count.fetch_sub(1, std::memory_order_seq_cst);
      }
      new_shard_min =
          s.read_ts_counts.empty() ? kMaxTs : s.read_ts_counts.begin()->first;
      s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
    }

    MaybePublishWatermark([&](uint64_t cur_gc_ts) noexcept {
      const bool min_affected =
          (new_shard_min != old_shard_min) && (old_shard_min <= cur_gc_ts);
      const bool latest_affected = latest_advanced && (cur_gc_ts == old_latest);
      return min_affected || latest_affected;
    });
  }

  void OnExternalCommit(uint64_t commit_ts) {
    const auto [latest_advanced, old_latest] = AdvanceLatestGlobalTs(commit_ts);
    if (!latest_advanced) {
      return;
    }

    MaybePublishWatermark(
        [&](uint64_t cur_gc_ts) noexcept { return cur_gc_ts == old_latest; });
  }

  [[nodiscard]] size_t ActiveTxnCount() const noexcept {
    return active_count.load(std::memory_order_seq_cst);
  }

  // O(1) lock-free scan across the 64 shard minimum atomics (`seq_cst`).
  [[nodiscard]] uint64_t OldestActiveReadTs(
      uint64_t current_visible_ts) const noexcept {
    uint64_t oldest = current_visible_ts;
    for (const Shard& s : shards) {
      oldest = std::min(oldest, s.min_read_ts.load(std::memory_order_seq_cst));
    }
    return oldest;
  }
};

}  // namespace rocksql::detail
