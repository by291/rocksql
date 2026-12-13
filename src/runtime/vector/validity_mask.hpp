#pragma once

// =============================================================================
// runtime/vector/validity_mask.hpp — Columnar NULL Bitmask with All-Valid Fast Path
// =============================================================================
//
// Each columnar `Vector` tracks row nullability in a `ValidityMask` storing 1
// bit per row inside packed 64-bit words (`1` = valid / non-NULL, `0` = NULL).
//
// Fast Path (`all_valid_`):
//   Most intermediate and scanned batches contain zero NULLs. Until the first
//   `SetInvalid(idx)` call occurs, `all_valid_` stays `true` and `words_` is
//   not allocated or scanned — `RowIsValid(idx)` returns `true` in O(1) with a
//   single predictable branch.
//
// Reset & Stale-Bit Safety:
//   `Reset()` flips `all_valid_` back to `true` in O(1) without touching
//   `words_`. When the *next* `SetInvalid(idx)` triggers transition out of the
//   fast path, `words_` is lazily re-initialized to `~0ULL` (all-valid), which
//   guarantees no stale `0` bits from a previous batch can leak through.
// =============================================================================

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rocksql {

// Standard vectorized batch size shared across all scan, filter, and execution
// operators in RockSQL.
inline constexpr size_t kStandardVectorSize = 1024;

class ValidityMask {
 public:
  explicit ValidityMask(size_t capacity = kStandardVectorSize) noexcept
      : capacity_(capacity), all_valid_(true) {}

  // Marks all rows up to the current `capacity_` as valid (non-NULL).
  void Reset() noexcept { all_valid_ = true; }

  // Updates `capacity_` and marks all rows as valid (non-NULL).
  void Reset(size_t new_capacity) noexcept {
    capacity_ = new_capacity;
    all_valid_ = true;
  }

  // Resizes the mask to `new_capacity` while preserving existing validity bits
  // in `[0, min(capacity_, new_capacity))` and setting any newly added bits to
  // valid (`1`).
  void Resize(size_t new_capacity) {
    if (all_valid_) {
      capacity_ = new_capacity;
      return;
    }

    const size_t old_capacity = capacity_;
    const size_t new_words = WordCount(new_capacity);
    words_.resize(new_words, ~uint64_t{0});

    // If we shrank inside a partial trailing word and later grow again, ensure
    // bits at or above `new_capacity` in that trailing word are restored to `1`
    // so future growth does not inherit stale `0` bits.
    if (new_capacity < old_capacity && (new_capacity & 63U) != 0) {
      const size_t last_word = new_capacity >> 6U;
      const uint64_t keep_mask = (uint64_t{1} << (new_capacity & 63U)) - 1ULL;
      words_[last_word] |= ~keep_mask;
    }

    capacity_ = new_capacity;
  }

  // Returns `true` when every row is guaranteed non-NULL without inspecting
  // individual bits.
  [[nodiscard]] bool AllValid() const noexcept { return all_valid_; }

  [[nodiscard]] size_t capacity() const noexcept { return capacity_; }

  // Returns `true` if row `idx` is non-NULL, or `false` if NULL.
  [[nodiscard]] bool RowIsValid(size_t idx) const noexcept {
    assert(idx < capacity_);
    if (all_valid_) {
      return true;
    }
    return ((words_[idx >> 6U] >> (idx & 63U)) & uint64_t{1}) != 0;
  }

  // Marks row `idx` as NULL (`0`), lazily materializing `words_` on the first
  // invalid row since construction or `Reset()`.
  void SetInvalid(size_t idx) {
    assert(idx < capacity_);
    if (all_valid_) {
      words_.assign(WordCount(capacity_), ~uint64_t{0});
      all_valid_ = false;
    }
    words_[idx >> 6U] &= ~(uint64_t{1} << (idx & 63U));
  }

  // Marks row `idx` as valid / non-NULL (`1`).
  void SetValid(size_t idx) noexcept {
    assert(idx < capacity_);
    if (all_valid_) {
      return;
    }
    words_[idx >> 6U] |= (uint64_t{1} << (idx & 63U));
  }

  // Sets row `idx` valid when `valid == true`, or NULL when `valid == false`.
  void Set(size_t idx, bool valid) {
    if (valid) {
      SetValid(idx);
    } else {
      SetInvalid(idx);
    }
  }

 private:
  [[nodiscard]] static constexpr size_t WordCount(size_t bits) noexcept {
    return (bits + 63U) / 64U;
  }

  size_t capacity_ = kStandardVectorSize;
  bool all_valid_ = true;
  std::vector<uint64_t> words_;
};

}  // namespace rocksql
