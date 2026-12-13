#pragma once

// =============================================================================
// txn/commit_watermark_tracker.hpp — Contiguous Commit Visibility Watermark
// =============================================================================
//
// Decouples MVCC commit-timestamp allocation (`alloc_ts_`) from the largest
// contiguous durably published timestamp (`visible_ts_`), enabling pipelined or
// batched callers to allocate timestamp spans upfront while holding back reader
// visibility until every preceding span has settled.
//
// Key Architectural Properties:
//   1. Lock-Free Reader Fast Path (`VisibleTs()`):
//        - `visible_ts_` is published with `std::memory_order_release` only
//          after all contiguous spans up to that timestamp have either durably
//          committed or been explicitly settled as empty aborted holes.
//        - Concurrent `Begin()`, `GetLatestCommittedRow()`, and snapshot readers
//          perform a single `std::memory_order_acquire` load with zero mutex
//          contention, never observing a visibility gap (`N + 1` visible while
//          `N` is still in flight).
//   2. Monotonic Gap-Free Advancement (`Complete()`):
//        - Out-of-order completions record `completed = true` inside
//          `in_flight_` (ordered by `first_ts`) without moving `visible_ts_`.
//        - Once the lowest-numbered gap closes, `Complete()` drains all
//          contiguous settled prefix spans in one pass and advances
//          `visible_ts_` monotonically.
//   3. Failure Recovery (`RollbackOrSettle()`):
//        - Tail failures (no newer span allocated beyond `[first_ts, first_ts
//          + count - 1]`) rewind `alloc_ts_` cleanly so aborted batches never
//          burn persistent timestamps.
//        - Non-tail failures (a pipelined caller already allocated beyond this
//          span) settle the span as an empty hole so later commits are never
//          permanently stalled behind a failed gap.
//
// Lock Hierarchy:
//   `CommitWatermarkTracker::mu_` is a strict leaf mutex — never held across
//   RocksDB I/O, condition-variable waits, `SsiManager::State::mu`, or
//   `TxnManager::commit_queue_mu_`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>

#include "common/base/status.hpp"

namespace rocksql {

// Tracks in-flight allocated MVCC timestamp spans and publishes the highest
// contiguous settled commit watermark (`visible_ts_`) lock-free.
class CommitWatermarkTracker {
 public:
  explicit CommitWatermarkTracker(uint64_t initial_ts = 0) noexcept;
  ~CommitWatermarkTracker() = default;

  CommitWatermarkTracker(const CommitWatermarkTracker&) = delete;
  CommitWatermarkTracker& operator=(const CommitWatermarkTracker&) = delete;
  CommitWatermarkTracker(CommitWatermarkTracker&&) = delete;
  CommitWatermarkTracker& operator=(CommitWatermarkTracker&&) = delete;

  // Lock-free `seq_cst` read of the largest contiguous committed timestamp.
  // Participates in the `seq_cst` total order paired with `CompleteLocked()`
  // and `ActiveTxnRegistry`'s Dekker pre-pin to guarantee zero GC overshoot.
  [[nodiscard]] uint64_t VisibleTs() const noexcept {
    return visible_ts_.load(std::memory_order_seq_cst);
  }

  // Returns the highest timestamp allocated so far (for diagnostics/tests).
  [[nodiscard]] uint64_t AllocatedTs() const noexcept;

  // Atomically allocates `count` contiguous timestamps
  // `[first_ts, first_ts + count - 1]` (`count >= 1`), recording the span as
  // in-flight. Fails with `INTERNAL_ERROR` if `count == 0` or allocation would
  // overflow `uint64_t` without mutating internal state.
  [[nodiscard]] Result<uint64_t> AllocateBatch(uint64_t count = 1);

  // Marks `[first_ts, first_ts + count - 1]` settled (either durably committed
  // or settled as an empty aborted hole) and advances `visible_ts_` across all
  // contiguous settled spans starting at `visible_ts_ + 1`. Returns the new
  // `visible_ts_`.
  uint64_t Complete(uint64_t first_ts, uint64_t count = 1);

  // Atomically marks TWO adjacent in-flight spans
  // `[first_ts, first_ts + count1 - 1]` and
  // `[first_ts + count1, first_ts + count1 + count2 - 1]` settled under a
  // single `mu_` lock and advances `visible_ts_` in ONE `seq_cst` store. Used
  // by runtime large-txn mid-chunk rollback so readers jump atomically from
  // `base_ts` to `restore_ts` without ever observing the aborted `commit_ts`.
  uint64_t CompleteContiguous(uint64_t first_ts, uint64_t count1,
                              uint64_t count2);

  // Rewinds `[first_ts, first_ts + count - 1]` when a tail allocation failed
  // before writing anything to RocksDB (`first_ts - 1 + count == alloc_ts_`),
  // reclaiming those timestamps without advancing `visible_ts_`. If another
  // span was already allocated beyond it (non-tail in pipelined callers),
  // settles the span as an empty hole via `CompleteLocked()` so later commits
  // are never permanently stalled.
  void RollbackOrSettle(uint64_t first_ts, uint64_t count = 1);

  // Atomically advances both `alloc_ts_` and `visible_ts_` from `expected_ts`
  // to `expected_ts + 1` (with `seq_cst` visibility) iff `expected_ts > 0`,
  // `expected_ts < UINT64_MAX`, `in_flight_.empty()`, and both watermarks equal
  // `expected_ts`. Used by `TxnManager::TryAdvanceIdleWatermarkForGc()` so
  // RocksDB's strict-`<` `full_history_ts_low` boundary reclaims tombstones
  // written at `ts == expected_ts` on an idle database immediately.
  [[nodiscard]] bool TryAdvanceIdleTs(uint64_t expected_ts) noexcept;

 private:
  struct SpanState {
    uint64_t count = 0;
    bool completed = false;
  };

  // Shared implementation for `Complete()` and non-tail `RollbackOrSettle()`;
  // requires `mu_` to be held by the caller.
  uint64_t CompleteLocked(uint64_t first_ts, uint64_t count);

  std::atomic<uint64_t> visible_ts_{0};
  mutable std::mutex mu_;
  uint64_t alloc_ts_ = 0;
  std::map<uint64_t, SpanState> in_flight_;
};

}  // namespace rocksql
