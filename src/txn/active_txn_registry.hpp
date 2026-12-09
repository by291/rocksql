#pragma once

// =============================================================================
// txn/active_txn_registry.hpp — 64-Shard Active Snapshot Registry
// =============================================================================
//
// Tracks active transactions' `read_ts` values across 64 cache-line-aligned
// shards (`txn_id` hashed) and computes `OldestActiveReadTs()` in O(1)
// (`64` `seq_cst` atomic loads) with zero global mutex contention on OLTP hot
// paths.
//
// Concurrency Proof — Strict No-Overshoot (Dekker `seq_cst` Total Order):
//   Let `CommitWatermarkTracker::CompleteLocked()` / `TryAdvanceIdleTs()`
//   publish `visible_ts_` with `seq_cst` (`B1`) BEFORE `OldestActiveReadTs()`
//   scans all 64 `shards[i].min_read_ts.load(seq_cst)` (`B3`).
//
//   In `RegisterWithSampler(txn_id, sample_visible_ts)`:
//     - Step A1: Sample lower-bound `pre_ts = sample_visible_ts()` (`seq_cst`).
//     - Step A2: Pre-pin `s.min_read_ts.store(min(prev_min, pre_ts), seq_cst)`.
//     - Step A3: Sample final `read_ts = sample_visible_ts()` (`seq_cst`).
//     - Step A4: Insert `(txn_id, read_ts)` into `s.active_read_ts` /
//                `s.read_ts_counts` and store exact `s.min_read_ts` (`seq_cst`).
//
//   By total order `S` of `seq_cst` operations:
//     - Case 1 (`A2 < B3`): `OldestActiveReadTs` observes
//       `shards[s].min_read_ts <= pre_ts <= read_ts`, so `oldest <= read_ts`.
//     - Case 2 (`B3 < A2`): Then `B1 < B3 < A2 < A3`, so `A3` observes
//       `read_ts >= visible_ts_ >= oldest`.
//   In BOTH cases, `oldest <= read_ts` holds unconditionally on ARM64 and
//   x86-64, guaranteeing `AdvanceFullHistoryTsLow(oldest)` never invalidates
//   any active or concurrent snapshot.
//
// Lock Hierarchy:
//   `Shard[i].mu` is a strict leaf mutex below `SsiManager::graph_mu_`.
// =============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <unordered_map>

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
  alignas(64) std::atomic<size_t> active_count{0};

  [[nodiscard]] static size_t ShardIndex(uint64_t txn_id) noexcept {
    return static_cast<size_t>((txn_id ^ (txn_id >> 6)) & (kNumShards - 1));
  }

  // Registers a brand-new transaction on its shard using the 2-step Dekker
  // `seq_cst` pre-pin (`A1..A4`) so concurrent `OldestActiveReadTs()` calls
  // can never overshoot `read_ts`.
  template <typename SamplerFn>
  [[nodiscard]] uint64_t RegisterWithSampler(
      uint64_t txn_id, const SamplerFn& sample_visible_ts) {
    Shard& s = shards[ShardIndex(txn_id)];
    std::lock_guard<std::mutex> lock(s.mu);

    const uint64_t prev_min = s.min_read_ts.load(std::memory_order_relaxed);

    // Dekker A1 -> A2: Pre-pin a conservative lower bound (`<= read_ts`)
    // with `seq_cst` BEFORE sampling the final snapshot timestamp.
    const uint64_t pre_ts = sample_visible_ts();
    const uint64_t pinned_pre = std::min(prev_min, pre_ts);
    s.min_read_ts.store(pinned_pre, std::memory_order_seq_cst);

    // Dekker A3: Sample actual snapshot timestamp (`seq_cst`).
    const uint64_t read_ts = sample_visible_ts();

    const auto [it, inserted] = s.active_read_ts.emplace(txn_id, read_ts);
    if (inserted) {
      ++s.read_ts_counts[read_ts];
      active_count.fetch_add(1, std::memory_order_seq_cst);
    } else if (it->second != read_ts) {
      if (const auto c_it = s.read_ts_counts.find(it->second);
          c_it != s.read_ts_counts.end()) {
        if (--c_it->second == 0) {
          s.read_ts_counts.erase(c_it);
        }
      }
      it->second = read_ts;
      ++s.read_ts_counts[read_ts];
    }

    // Dekker A4: Publish exact shard minimum (`seq_cst`).
    const uint64_t new_shard_min = s.read_ts_counts.begin()->first;
    s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
    return read_ts;
  }

  // Updates an active transaction's pinned read timestamp (called on
  // `BeginStatement` in `READ COMMITTED`, `SetTransactionCharacteristics`, and
  // `AcquireSafeSnapshot`), touching only its single shard.
  void UpdateReadTs(uint64_t txn_id, uint64_t effective_pin_ts) {
    Shard& s = shards[ShardIndex(txn_id)];
    std::lock_guard<std::mutex> lock(s.mu);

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

    const uint64_t new_shard_min = s.read_ts_counts.begin()->first;
    s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
  }

  void Unregister(uint64_t txn_id) {
    Shard& s = shards[ShardIndex(txn_id)];
    std::lock_guard<std::mutex> lock(s.mu);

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

    const uint64_t new_shard_min =
        s.read_ts_counts.empty() ? kMaxTs : s.read_ts_counts.begin()->first;
    s.min_read_ts.store(new_shard_min, std::memory_order_seq_cst);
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

  // Computes `OldestActiveReadTs` while ignoring a single transaction
  // (`exclude_txn_id`, typically the DDL transaction currently finalizing its
  // commit after `watermark_->Complete()`). Touches only the excluded
  // transaction's single leaf shard mutex while scanning the remaining 63
  // shards lock-free.
  [[nodiscard]] uint64_t OldestActiveReadTsExcluding(
      uint64_t exclude_txn_id, uint64_t current_visible_ts) const noexcept {
    if (exclude_txn_id == 0) {
      return OldestActiveReadTs(current_visible_ts);
    }

    uint64_t oldest = current_visible_ts;
    const size_t excluded_idx = ShardIndex(exclude_txn_id);
    for (size_t i = 0; i < kNumShards; ++i) {
      if (i != excluded_idx) {
        oldest = std::min(oldest,
                          shards[i].min_read_ts.load(std::memory_order_seq_cst));
        continue;
      }

      const Shard& s = shards[i];
      std::lock_guard<std::mutex> lock(s.mu);
      const auto ex_it = s.active_read_ts.find(exclude_txn_id);
      if (ex_it == s.active_read_ts.end()) {
        oldest = std::min(oldest, s.min_read_ts.load(std::memory_order_seq_cst));
        continue;
      }

      const uint64_t ex_ts = ex_it->second;
      if (s.read_ts_counts.empty()) {
        continue;
      }
      const auto first_it = s.read_ts_counts.begin();
      if (first_it->first != ex_ts || first_it->second > 1) {
        oldest = std::min(oldest, first_it->first);
      } else {
        const auto next_it = std::next(first_it);
        if (next_it != s.read_ts_counts.end()) {
          oldest = std::min(oldest, next_it->first);
        }
      }
    }
    return oldest;
  }
};

}  // namespace rocksql::detail
