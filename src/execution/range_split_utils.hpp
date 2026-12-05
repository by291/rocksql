#pragma once

// =============================================================================
// execution/range_split_utils.hpp — Prefix-Free Midpoint & Work-Stealing Ranges
// =============================================================================
//
// Provides skew-resilient dynamic key-range splitting shared by parallel Mode A
// `PhysicalSeqScan` and wide-range `PhysicalIndexScan`:
//
//   1. `ComputeMidpointKey(lo, hi)`:
//      Computes a prefix-free separator `mid` strictly satisfying `lo < mid < hi`
//      such that EVERY proper prefix of `mid` is already a proper prefix of
//      either `lo` or `hi`. This preserves `TxnIterator`'s `iterate_upper_bound`
//      prefix-free keyspace invariant unconditionally with zero storage-layer
//      changes and zero silent data loss on adjacent keys.
//
//   2. `DynamicRangeQueue`:
//      Coordinates `[start_key, end_key)` morsels across parallel scan workers
//      with:
//        - Optional prefix-free initial over-partitioning (`4 * W` morsels).
//        - Wait-free proactive midpoint splitting at chunk boundaries whenever
//          `pending_count < effective_workers` and a worker has scanned at
//          least `kMinRowsBeforeSteal` rows in its current range.
//        - Zero-overlap 2-step victim-owned split handshake when
//          `allow_wait == true` (blocking `ExecuteParallel` stages), and
//          strictly non-blocking immediate exhaustion when `allow_wait == false`
//          (Yield-on-Full streaming `ParallelGatherState` portals so suspended
//          cursors hold 0 pool threads).
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocksql {

struct ExecContext;

// Half-open logical key range `[start_key, end_key)` scanned via
// `Transaction::ScanRangeNoSsi`.
struct KeyRange {
  std::string start_key;
  std::string end_key;
};

// Computes a prefix-free separator key `mid` strictly satisfying `lo < mid < hi`
// in unsigned lexicographical byte order such that EVERY proper prefix of `mid`
// is a proper prefix of either `lo` or `hi`, or `std::nullopt` if no such
// separator exists (e.g. `lo >= hi` or adjacent fixed-width keys).
[[nodiscard]] std::optional<std::string> ComputeMidpointKey(
    std::string_view lo, std::string_view hi);

// Skew-resilient dynamic range morsel queue with zero-overlap victim-owned
// midpoint splitting.
class DynamicRangeQueue {
 public:
  static constexpr uint64_t kMinRowsBeforeSteal = 2048;
  static constexpr uint32_t kMaxDynamicSplitsPerWorker = 8;

  DynamicRangeQueue() = default;
  ~DynamicRangeQueue() noexcept { Close(); }

  DynamicRangeQueue(const DynamicRangeQueue&) = delete;
  DynamicRangeQueue& operator=(const DynamicRangeQueue&) = delete;

  // Initializes the queue with `initial_ranges` for up to `effective_workers`
  // workers. Pass `allow_wait = false` for Yield-on-Full streaming Gather so
  // idle workers never block on `cv_` across suspended portals.
  void Init(std::vector<KeyRange> initial_ranges, uint32_t effective_workers,
            bool allow_wait, const ExecContext* exec_ctx = nullptr);

  // Sub-splits initial ranges using prefix-free `ComputeMidpointKey` until the
  // pending count reaches `target_morsels` or no range can be split further
  // within `max_depth` bisection rounds.
  void OverPartitionInitial(size_t target_morsels, uint32_t max_depth = 4);

  // Returns the current number of pending ranges (primarily for sizing
  // `EffectiveWorkers` before worker dispatch begins).
  [[nodiscard]] size_t PendingSize() const noexcept {
    return pending_count_.load(std::memory_order_acquire);
  }

  // Claims the next `[start_key, end_key)` range for `worker_id` and marks
  // `worker_id` active. Returns `false` when no work remains (or cancelled).
  [[nodiscard]] bool ClaimRange(uint32_t worker_id, KeyRange* out_range);

  // Called by `worker_id` at a clean chunk boundary while paused at unconsumed
  // `next_key` (`next_key < *local_end`). If either a peer requested a steal
  // OR the shared queue is running low (`pending_count < effective_workers`)
  // and `rows_in_range >= kMinRowsBeforeSteal`, splits `[next_key, *local_end)`
  // via `ComputeMidpointKey`, shrinks `*local_end` in place to `mid`, and
  // enqueues `{mid, old_end}` for peers.
  void MaybeSplitActive(uint32_t worker_id, std::string_view next_key,
                        std::string* local_end, uint64_t rows_in_range);

  // Marks `worker_id` inactive (called via RAII on range completion, `Close()`,
  // or error) and wakes any waiting thieves so they never stall.
  void MarkWorkerInactive(uint32_t worker_id) noexcept;

  // Idempotently marks the queue closed and wakes any waiting thieves.
  void Close() noexcept;

 private:
  struct ActiveSlot {
    std::atomic<bool> active{false};
    std::atomic<uint64_t> rows_scanned{0};
    std::atomic<bool> steal_requested{false};
    std::atomic<uint32_t> splits_done{0};
  };

  [[nodiscard]] bool HasSplittableActiveVictimLocked(
      uint32_t self_worker_id, uint32_t* out_victim) const noexcept;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<KeyRange> pending_;
  std::atomic<size_t> pending_count_{0};

  // Fixed-size array allocated once in `Init()` so worker slot pointers stay
  // stable without locking during relaxed chunk-boundary probes.
  std::unique_ptr<ActiveSlot[]> slots_;
  size_t slot_count_ = 0;
  uint32_t effective_workers_ = 1;
  bool allow_wait_ = false;
  bool closed_ = false;
  const ExecContext* exec_ctx_ = nullptr;
};

}  // namespace rocksql
