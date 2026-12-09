// =============================================================================
// txn/commit_watermark_tracker.cpp — Contiguous Commit Visibility Watermark
// =============================================================================

#include "txn/commit_watermark_tracker.hpp"

#include <cassert>
#include <limits>

namespace rocksql {

CommitWatermarkTracker::CommitWatermarkTracker(uint64_t initial_ts) noexcept
    : visible_ts_(initial_ts), alloc_ts_(initial_ts) {}

uint64_t CommitWatermarkTracker::AllocatedTs() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return alloc_ts_;
}

Result<uint64_t> CommitWatermarkTracker::AllocateBatch(uint64_t count) {
  if (count == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CommitWatermarkTracker::AllocateBatch requires count >= 1");
  }

  std::lock_guard<std::mutex> lock(mu_);

  // Check overflow before advancing `alloc_ts_`: the allocated span covers
  // `[alloc_ts_ + 1, alloc_ts_ + count]`, which fits in `uint64_t` iff
  // `count <= UINT64_MAX - alloc_ts_`. Failing here leaves `alloc_ts_` and
  // `in_flight_` completely untouched.
  const uint64_t remaining = std::numeric_limits<uint64_t>::max() - alloc_ts_;
  if (count > remaining) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "MVCC timestamp allocation overflow (alloc_ts={}, count={})",
        alloc_ts_, count);
  }

  const uint64_t first_ts = alloc_ts_ + 1;
  alloc_ts_ += count;

  // Every newly allocated span starts strictly above all existing keys in
  // `in_flight_`, so `emplace_hint(end())` inserts in amortized O(1).
  in_flight_.emplace_hint(in_flight_.end(), first_ts,
                          SpanState{count, /*completed=*/false});
  return first_ts;
}

uint64_t CommitWatermarkTracker::Complete(uint64_t first_ts, uint64_t count) {
  std::lock_guard<std::mutex> lock(mu_);
  return CompleteLocked(first_ts, count);
}

uint64_t CommitWatermarkTracker::CompleteContiguous(uint64_t first_ts,
                                                    uint64_t count1,
                                                    uint64_t count2) {
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t cur_visible = visible_ts_.load(std::memory_order_relaxed);

  const uint64_t second_ts =
      (count1 <= std::numeric_limits<uint64_t>::max() - first_ts)
          ? (first_ts + count1)
          : 0;
  const auto it1 = in_flight_.find(first_ts);
  const auto it2 =
      (second_ts > 0) ? in_flight_.find(second_ts) : in_flight_.end();
  assert(count1 > 0 && count2 > 0 && it1 != in_flight_.end() &&
         it1->second.count == count1 && it2 != in_flight_.end() &&
         it2->second.count == count2 &&
         "CompleteContiguous called for unknown or mismatched adjacent spans");
  if (count1 == 0 || count2 == 0 || it1 == in_flight_.end() ||
      it1->second.count != count1 || it2 == in_flight_.end() ||
      it2->second.count != count2) {
    return cur_visible;
  }

  // Mark BOTH adjacent spans completed before draining so `visible_ts_` jumps
  // past both spans in ONE `seq_cst` publication without exposing the first
  // span's intermediate timestamp to any concurrent reader.
  it1->second.completed = true;
  it2->second.completed = true;

  bool advanced = false;
  while (!in_flight_.empty()) {
    const auto head = in_flight_.begin();
    if (!head->second.completed || head->first == 0 ||
        head->first - 1 != cur_visible) {
      break;
    }

    cur_visible += head->second.count;
    in_flight_.erase(head);
    advanced = true;
  }

  assert(cur_visible <= alloc_ts_ &&
         "visible_ts_ advanced past alloc_ts_");
  if (advanced) {
    visible_ts_.store(cur_visible, std::memory_order_seq_cst);
  }

  return cur_visible;
}

void CommitWatermarkTracker::RollbackOrSettle(uint64_t first_ts,
                                              uint64_t count) {
  std::lock_guard<std::mutex> lock(mu_);

  const auto it = in_flight_.find(first_ts);
  assert(count > 0 && it != in_flight_.end() && it->second.count == count &&
         !it->second.completed &&
         "RollbackOrSettle called for unknown, mismatched, or completed span");
  if (count == 0 || it == in_flight_.end() || it->second.count != count ||
      it->second.completed) {
    return;
  }

  // Tail rewind: when no newer span was allocated beyond this one
  // (`(first_ts - 1) + count == alloc_ts_`, written to avoid `first_ts + count`
  // overflow near `UINT64_MAX`), erase the span and reclaim `alloc_ts_`.
  // Because this tail span was uncompleted, `visible_ts_` cannot have passed
  // `first_ts - 1`, preserving `visible_ts_ <= alloc_ts_`.
  if (first_ts > 0 && (first_ts - 1) + count == alloc_ts_) {
    in_flight_.erase(it);
    alloc_ts_ = first_ts - 1;
    assert(visible_ts_.load(std::memory_order_relaxed) <= alloc_ts_ &&
           "visible_ts_ exceeded alloc_ts_ after tail rewind");
    return;
  }

  // Non-tail rollback: a newer span already exists beyond us, so we cannot
  // reclaim `alloc_ts_`. Settle this span as an empty hole instead so closing
  // the gap can advance `visible_ts_` across later completed spans.
  (void)CompleteLocked(first_ts, count);
}

bool CommitWatermarkTracker::TryAdvanceIdleTs(uint64_t expected_ts) noexcept {
  if (expected_ts == 0 ||
      expected_ts == std::numeric_limits<uint64_t>::max()) {
    return false;
  }

  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t cur_visible = visible_ts_.load(std::memory_order_relaxed);
  if (!in_flight_.empty() || alloc_ts_ != expected_ts ||
      cur_visible != expected_ts) {
    return false;
  }

  const uint64_t next_ts = expected_ts + 1;
  alloc_ts_ = next_ts;
  // `seq_cst` store pairs with `ActiveTxnRegistry::RegisterWithSampler` (Dekker
  // A1..A3) and `OldestActiveReadTs()` so no newly beginning transaction can
  // observe `read_ts == expected_ts` after `OldestActiveReadTs()` observes
  // `next_ts`.
  visible_ts_.store(next_ts, std::memory_order_seq_cst);
  return true;
}

uint64_t CommitWatermarkTracker::CompleteLocked(uint64_t first_ts,
                                                uint64_t count) {
  // Only `CompleteLocked()` under `mu_` mutates `visible_ts_`, so a relaxed
  // load inside the critical section observes the exact latest watermark.
  uint64_t cur_visible = visible_ts_.load(std::memory_order_relaxed);

  const auto it = in_flight_.find(first_ts);
  assert(count > 0 && it != in_flight_.end() && it->second.count == count &&
         "Complete called for unknown or mismatched in-flight span");
  if (count == 0 || it == in_flight_.end() || it->second.count != count) {
    return cur_visible;
  }

  it->second.completed = true;

  // Drain all contiguous completed prefix spans immediately following
  // `cur_visible`. Checking `head->first - 1 == cur_visible` (with
  // `head->first > 0`) prevents `cur_visible + 1` wraparound when
  // `cur_visible` reaches `UINT64_MAX`.
  bool advanced = false;
  while (!in_flight_.empty()) {
    const auto head = in_flight_.begin();
    if (!head->second.completed || head->first == 0 ||
        head->first - 1 != cur_visible) {
      break;
    }

    cur_visible += head->second.count;
    in_flight_.erase(head);
    advanced = true;
  }

  assert(cur_visible <= alloc_ts_ &&
         "visible_ts_ advanced past alloc_ts_");
  if (advanced) {
    // `seq_cst` store pairs with `VisibleTs()` (`seq_cst`) and
    // `ActiveTxnRegistry`'s Dekker pre-pin / `full_history_ts_low` publisher so
    // no reader can ever observe a snapshot below a published GC floor.
    visible_ts_.store(cur_visible, std::memory_order_seq_cst);
  }

  return cur_visible;
}

}  // namespace rocksql
